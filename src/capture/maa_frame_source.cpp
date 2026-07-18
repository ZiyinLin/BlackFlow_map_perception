#include "blackflow_edge/capture/maa_frame_source.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <utility>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

namespace blackflow {
namespace {

std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

}

MaaFrameSource::MaaFrameSource(MaaConnectionOptions options)
    : options_(std::move(options)) {}

MaaFrameSource::~MaaFrameSource() {
    if (handle_) {
        AsstDestroy(handle_);
        handle_ = nullptr;
    }
}

void ASST_CALL MaaFrameSource::callback(std::int32_t msg, const char* details_json, void* custom_arg) {
    if (custom_arg) static_cast<MaaFrameSource*>(custom_arg)->on_callback(msg, details_json ? details_json : "{}");
}

void MaaFrameSource::on_callback(std::int32_t msg, const char* details_json) {
    std::lock_guard lock(callback_mutex_);
    callback_events_.emplace_back(details_json);
    if (callback_events_.size() > 512) callback_events_.erase(callback_events_.begin());
    if (msg != 2) return;
    try {
        const auto details = nlohmann::json::parse(details_json);
        if (details.value("what", std::string {}) == "FastestWayToScreencap") {
            selected_method_ = details.at("details").value("method", std::string {});
        }
    }
    catch (...) {
    }
}

bool MaaFrameSource::connect(std::string& error) {
    const std::string mode = lower_copy(options_.mode);
    if (mode != "auto" && mode != "mumu" && mode != "adb") {
        error = "Connection mode must be auto, mumu or adb";
        return false;
    }
    if (!std::filesystem::exists(options_.resource_root / "resource" / "config.json")) {
        error = "MAA resource root does not contain resource/config.json: " + options_.resource_root.string();
        return false;
    }
    if (!AsstLoadResource(options_.resource_root.string().c_str())) {
        error = "AsstLoadResource failed: " + options_.resource_root.string();
        return false;
    }

    const bool explicit_adb = !options_.adb_path.empty() && !options_.address.empty();
    uses_mumu_discovery_ = mode == "mumu" || (mode == "auto" && !explicit_adb);
    if (uses_mumu_discovery_) {
        if (!MumuDiscovery::discover(discovery_, error)) return false;
        resolved_adb_path_ = discovery_.adb_path;
        resolved_address_ = discovery_.serial;
        connection_config_ = "MuMuEmulator12";
        const nlohmann::json extras { { "path", discovery_.install_root.string() } };
        const std::string extras_text = extras.dump();
        AsstSetConnectionExtras(connection_config_.c_str(), extras_text.c_str());
    }
    else {
        if (!explicit_adb) {
            error = "Generic ADB mode requires both adb_path and address";
            return false;
        }
        if (!std::filesystem::is_regular_file(options_.adb_path)) {
            error = "ADB executable does not exist: " + options_.adb_path.string();
            return false;
        }
        resolved_adb_path_ = options_.adb_path;
        resolved_address_ = options_.address;
        connection_config_ = options_.connection_config.empty() ? "General" : options_.connection_config;
    }

    if (options_.encoded_image_buffer_bytes < 1024ULL * 1024ULL) {
        error = "encoded_image_buffer_bytes must be at least 1048576";
        return false;
    }

    handle_ = AsstCreateEx(&MaaFrameSource::callback, this);
    if (!handle_) {
        error = "AsstCreateEx returned null";
        return false;
    }

    const auto call_id = AsstAsyncConnect(
        handle_, resolved_adb_path_.string().c_str(), resolved_address_.c_str(), connection_config_.c_str(), 1);
    if (call_id <= 0 || !AsstConnected(handle_)) {
        error = "AsstAsyncConnect failed for connection config " + connection_config_;
        return false;
    }

    const auto screencap_id = AsstAsyncScreencap(handle_, 1);
    if (screencap_id <= 0) {
        error = "Initial AsstAsyncScreencap returned an invalid call id";
        return false;
    }
    cv::Mat initial;
    if (!retrieve_encoded_current(initial, error)) {
        error = "Initial MAA screenshot failed: " + error;
        return false;
    }
    calibrated_size_ = initial.size();

    const std::string method = selected_method();
    if (!options_.required_screencap_method.empty() && method != options_.required_screencap_method) {
        error = "Required screencap method is " + options_.required_screencap_method +
            ", selected method is " + (method.empty() ? "unknown" : method);
        return false;
    }
    return true;
}

bool MaaFrameSource::retrieve_encoded_current(cv::Mat& destination, std::string& error) {
    if (encoded_buffer_.size() != options_.encoded_image_buffer_bytes) {
        encoded_buffer_.resize(options_.encoded_image_buffer_bytes);
    }
    const AsstSize copied = AsstGetImage(
        handle_, encoded_buffer_.data(), static_cast<AsstSize>(encoded_buffer_.size()));
    if (copied == 0 || copied > encoded_buffer_.size()) {
        error = "AsstGetImage could not copy the encoded screenshot";
        return false;
    }

    const cv::Mat encoded_view(
        1, static_cast<int>(copied), CV_8UC1, encoded_buffer_.data());
    cv::Mat decoded = cv::imdecode(encoded_view, cv::IMREAD_COLOR, &destination);
    if (decoded.empty()) {
        error = "MAA encoded screenshot could not be decoded";
        return false;
    }
    destination = std::move(decoded);
    calibrated_size_ = destination.size();
    return true;
}

CapturedFrame MaaFrameSource::capture_into(cv::Mat& destination) {
    CapturedFrame output;
    output.sequence = ++sequence_;
    if (!handle_) {
        output.error = "Maa handle is null";
        return output;
    }
    if (calibrated_size_.width <= 0 || calibrated_size_.height <= 0) {
        output.error = "Screenshot dimensions have not been calibrated";
        return output;
    }

    const auto start = std::chrono::steady_clock::now();
    const auto call_id = AsstAsyncScreencap(handle_, 1);
    if (call_id <= 0) {
        output.capture_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - start).count();
        output.error = "AsstAsyncScreencap returned an invalid call id";
        return output;
    }

    destination.create(calibrated_size_, CV_8UC3);
    const std::size_t expected = destination.total() * destination.elemSize();
    const AsstSize copied = AsstGetImageBgr(
        handle_, destination.data, static_cast<AsstSize>(expected));
    if (copied != expected) {
        std::string fallback_error;
        if (!retrieve_encoded_current(destination, fallback_error)) {
            output.capture_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - start).count();
            output.error = "AsstGetImageBgr returned " + std::to_string(copied) +
                " bytes; encoded fallback failed: " + fallback_error;
            return output;
        }
    }

    output.capture_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
    output.bgr = destination;
    output.ok = !destination.empty();
    if (!output.ok) output.error = "Captured BGR image is empty";
    return output;
}

CapturedFrame MaaFrameSource::capture() {
    cv::Mat destination;
    return capture_into(destination);
}

std::string MaaFrameSource::source_name() const {
    const std::string method = selected_method();
    return "MAA " + connection_config_ + " / " + (method.empty() ? "auto" : method);
}

std::string MaaFrameSource::selected_method() const {
    std::lock_guard lock(callback_mutex_);
    return selected_method_;
}

std::vector<std::string> MaaFrameSource::callback_events() const {
    std::lock_guard lock(callback_mutex_);
    return callback_events_;
}

}

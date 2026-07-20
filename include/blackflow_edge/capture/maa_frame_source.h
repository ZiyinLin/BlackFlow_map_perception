#pragma once

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include "AsstCaller.h"
#include "blackflow_edge/capture/frame_source.h"
#include "blackflow_edge/capture/mumu_discovery.h"

namespace blackflow {

struct MaaConnectionOptions {
    std::filesystem::path resource_root;
    std::string mode = "auto";
    std::filesystem::path adb_path;
    std::string address;
    std::string connection_config = "General";
    std::string required_screencap_method;
    std::size_t encoded_image_buffer_bytes = 64ULL * 1024ULL * 1024ULL;
};

class MaaFrameSource final : public FrameSource {
public:
    explicit MaaFrameSource(MaaConnectionOptions options);
    ~MaaFrameSource() override;

    bool connect(std::string& error) override;
    CapturedFrame capture() override;
    CapturedFrame capture_into(cv::Mat& destination);
    std::string source_name() const override;

    const MumuDiscoveryResult& discovery() const noexcept { return discovery_; }
    bool uses_mumu_discovery() const noexcept { return uses_mumu_discovery_; }
    const std::filesystem::path& resolved_adb_path() const noexcept { return resolved_adb_path_; }
    const std::string& resolved_address() const noexcept { return resolved_address_; }
    const std::string& connection_config() const noexcept { return connection_config_; }
    cv::Size frame_size() const noexcept { return calibrated_size_; }
    std::string selected_method() const;
    std::vector<std::string> callback_events() const;

private:
    static void ASST_CALL callback(std::int32_t msg, const char* details_json, void* custom_arg);
    void on_callback(std::int32_t msg, const char* details_json);
    bool retrieve_encoded_current(cv::Mat& destination, std::string& error);

    MaaConnectionOptions options_;
    MumuDiscoveryResult discovery_;
    bool uses_mumu_discovery_ = false;
    std::filesystem::path resolved_adb_path_;
    std::string resolved_address_;
    std::string connection_config_;
    AsstHandle handle_ = nullptr;
    std::atomic<std::uint64_t> sequence_ { 0 };
    cv::Size calibrated_size_;
    std::vector<std::uint8_t> encoded_buffer_;
    mutable std::mutex callback_mutex_;
    std::string selected_method_;
    std::vector<std::string> callback_events_;
};

}

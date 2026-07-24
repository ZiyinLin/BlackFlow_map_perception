#include "blackflow_edge/perception_engine.h"

#include <Windows.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "blackflow_edge/capture/frame_normalizer.h"
#include "blackflow_edge/maarin/recognition_bridge.h"
#include "blackflow_edge/model/run_manifest_writer.h"
#include "blackflow_edge/render/result_renderer.h"
#include "blackflow_edge/vision/edge_detector.h"

namespace blackflow {
namespace {

std::filesystem::path absolute_from(
    const std::filesystem::path& root,
    const std::filesystem::path& configured,
    const std::filesystem::path& fallback) {
    const std::filesystem::path value = configured.empty() ? fallback : configured;
    return std::filesystem::absolute(value.is_absolute() ? value : root / value);
}

nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open JSON: " + path.string());
    nlohmann::json output;
    input >> output;
    return output;
}

NodeDetectorConfig parse_node_config(const nlohmann::json& json) {
    NodeDetectorConfig config;
    const auto roi = json.at("map_roi");
    config.map_roi = cv::Rect(roi.at(0).get<int>(), roi.at(1).get<int>(), roi.at(2).get<int>(), roi.at(3).get<int>());
    config.grid.spacing_min = json.value("spacing_min", config.grid.spacing_min);
    config.grid.spacing_max = json.value("spacing_max", config.grid.spacing_max);
    config.grid.spacing_step = json.value("spacing_step", config.grid.spacing_step);
    config.grid.spacing_hint = json.value("spacing_hint", config.grid.spacing_hint);
    config.seed_empty_threshold = json.value("seed_empty_threshold", config.seed_empty_threshold);
    config.cell_empty_threshold = json.value("cell_empty_threshold", config.cell_empty_threshold);
    config.large_type_threshold = json.value("large_type_threshold", config.large_type_threshold);
    config.large_center_tolerance = json.value("large_center_tolerance", config.large_center_tolerance);
    config.cell_roi_size = json.value("cell_roi_size", config.cell_roi_size);
    config.large_roi_offset_x = json.value("large_roi_offset_x", config.large_roi_offset_x);
    config.large_roi_offset_y = json.value("large_roi_offset_y", config.large_roi_offset_y);
    config.large_roi_width = json.value("large_roi_width", config.large_roi_width);
    config.large_roi_height = json.value("large_roi_height", config.large_roi_height);
    config.bright_delta_threshold = json.value("bright_delta_threshold", config.bright_delta_threshold);
    config.current_marker_threshold = json.value("current_marker_threshold", config.current_marker_threshold);
    config.current_marker_grid_tolerance = json.value("current_marker_grid_tolerance", config.current_marker_grid_tolerance);
    config.minimum_anchor_count = json.value("minimum_anchor_count", config.minimum_anchor_count);
    config.maximum_grid_residual = json.value("maximum_grid_residual", config.maximum_grid_residual);
    config.refinement_mode = GridRefinementMode::FixedGrid;
    config.guard_ring_shift_radius = json.value("guard_ring_shift_radius", config.guard_ring_shift_radius);
    config.guard_ring_outside_weight = json.value("guard_ring_outside_weight", config.guard_ring_outside_weight);
    config.guard_ring_min_score_gain = json.value("guard_ring_min_score_gain", config.guard_ring_min_score_gain);
    config.guard_ring_minimum_anchor_count = json.value("guard_ring_minimum_anchor_count", config.guard_ring_minimum_anchor_count);
    config.fixed_grid_translation_limit = json.value("fixed_grid_translation_limit", config.fixed_grid_translation_limit);
    config.empty_multi_suppression_radius = json.value("empty_multi_suppression_radius", config.empty_multi_suppression_radius);
    config.fixed_grid_hit_tolerance = json.value("fixed_grid_hit_tolerance", config.fixed_grid_hit_tolerance);
    config.ocr_column_width = json.value("ocr_column_width", config.ocr_column_width);
    config.ocr_row_center_offset_y = json.value("ocr_row_center_offset_y", config.ocr_row_center_offset_y);
    config.ocr_row_height = json.value("ocr_row_height", config.ocr_row_height);
    config.ocr_grid_tolerance = json.value("ocr_grid_tolerance", config.ocr_grid_tolerance);
    config.ocr_merge_max_gap = json.value("ocr_merge_max_gap", config.ocr_merge_max_gap);
    config.ocr_merge_min_vertical_overlap = json.value("ocr_merge_min_vertical_overlap", config.ocr_merge_min_vertical_overlap);
    config.ocr_merge_max_center_y_delta = json.value("ocr_merge_max_center_y_delta", config.ocr_merge_max_center_y_delta);
    config.ocr_similarity_threshold = json.value("ocr_similarity_threshold", config.ocr_similarity_threshold);
    config.ocr_similarity_margin = json.value("ocr_similarity_margin", config.ocr_similarity_margin);
    config.ocr_short_exact_length = json.value("ocr_short_exact_length", config.ocr_short_exact_length);
    return config;
}

std::string make_run_id() {
    SYSTEMTIME time {};
    GetLocalTime(&time);
    char buffer[96] {};
    std::snprintf(
        buffer,
        sizeof(buffer),
        "%04u%02u%02u_%02u%02u%02u_%03u_%lu",
        time.wYear,
        time.wMonth,
        time.wDay,
        time.wHour,
        time.wMinute,
        time.wSecond,
        time.wMilliseconds,
        GetCurrentProcessId());
    return buffer;
}

void write_result_summary(const std::filesystem::path& path, const RecognitionResult& result) {
    int connected = 0;
    int forced = 0;
    for (const Edge& edge : result.edge_detection.edges) {
        if (edge.connected) ++connected;
        if (edge.forced_by_connectivity_constraint) ++forced;
    }
    const nlohmann::json output {
        { "schema_version", 2 },
        { "status", result.ok ? "completed" : "failed" },
        { "error", result.error },
        { "floor", result.floor },
        { "grid", { { "rows", result.rows }, { "columns", result.columns } } },
        { "attempts", {
            { "maximum", result.max_attempts },
            { "actual", result.attempt_count },
            { "retries", result.retry_count }
        } },
        { "timings_us", {
            { "screenshot", result.timings.screenshot_us },
            { "recognition", result.timings.recognition_us },
            { "artifact_io", result.timings.artifact_io_us }
        } },
        { "nodes", {
            { "existing", result.edge_detection.existing_node_count },
            { "edge_inferred", result.edge_detection.inferred_existing_node_ids },
            { "total_grid_cells", result.node_detection.nodes.size() },
            { "current_marker_node_id", result.node_detection.current_marker_node_id }
        } },
        { "edges", {
            { "candidates", result.edge_detection.edges.size() },
            { "connected", connected },
            { "forced", forced },
            { "components_before_constraint", result.edge_detection.connected_components_before_constraint },
            { "components_after_constraint", result.edge_detection.connected_components_after_constraint },
            { "graph_connected", result.edge_detection.graph_connected }
        } },
        { "artifacts", {
            { "captured", "captured_original.png" },
            { "normalized", "normalized_source.png" },
            { "mask", "recognition_mask.png" },
            { "composite", "recognition_composite.png" },
            { "nodes", "nodes.json" },
            { "edges", "edges.json" }
        } }
    };
    RunManifestWriter::write_manifest(path, output);
}

void recognize_normalized_frames(
    NodeDetector& node_detector,
    EdgeDetector& edge_detector,
    ResultRenderer& renderer,
    const std::vector<cv::Mat>& frames,
    const FloorProfile& profile,
    RecognitionResult& result) {
    if (frames.empty()) throw std::runtime_error("Recognition requires at least one normalized frame");
    result.normalized_bgr = frames.front().clone();
    const auto recognition_start = std::chrono::steady_clock::now();
    try {
        result.node_detection = node_detector.detect(frames.front(), profile.rows, profile.columns);
        if (!result.node_detection.map_valid) {
            throw std::runtime_error("Node map rejected: " + result.node_detection.rejection_reason);
        }
        result.edge_detection = edge_detector.detect(
            frames,
            result.node_detection.nodes,
            profile.rows,
            profile.columns);
        if (!result.edge_detection.error.empty()) throw std::runtime_error(result.edge_detection.error);
        const RenderedRecognition rendered = renderer.render(
            result.normalized_bgr,
            result.node_detection.nodes,
            result.edge_detection.edges);
        result.mask_bgra = rendered.mask_bgra;
        result.composite_bgr = rendered.composite_bgr;
    }
    catch (...) {
        result.timings.recognition_us += std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - recognition_start).count();
        throw;
    }
    result.timings.recognition_us += std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - recognition_start).count();
}

void persist_recognition_result(
    const std::filesystem::path& temporary_root,
    std::filesystem::path& last_temporary_directory,
    RecognitionResult& result) {
    const auto artifact_start = std::chrono::steady_clock::now();
    result.temporary_directory = temporary_root / make_run_id();
    std::filesystem::create_directories(result.temporary_directory);
    if (!cv::imwrite((result.temporary_directory / "captured_original.png").string(), result.captured_bgr)) {
        throw std::runtime_error("Cannot write captured_original.png");
    }
    if (!cv::imwrite((result.temporary_directory / "normalized_source.png").string(), result.normalized_bgr)) {
        throw std::runtime_error("Cannot write normalized_source.png");
    }
    if (!cv::imwrite((result.temporary_directory / "recognition_mask.png").string(), result.mask_bgra)) {
        throw std::runtime_error("Cannot write recognition_mask.png");
    }
    if (!cv::imwrite((result.temporary_directory / "recognition_composite.png").string(), result.composite_bgr)) {
        throw std::runtime_error("Cannot write recognition_composite.png");
    }
    RunManifestWriter::write_nodes(
        result.temporary_directory / "nodes.json",
        result.node_detection.grid,
        result.node_detection.nodes,
        true,
        {});
    RunManifestWriter::write_edges(result.temporary_directory / "edges.json", result.edge_detection.edges, true);
    result.ok = true;
    result.timings.artifact_io_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - artifact_start).count();
    write_result_summary(result.temporary_directory / "result.json", result);
    last_temporary_directory = result.temporary_directory;
}

}

FloorProfile floor_profile(int floor) {
    switch (floor) {
    case 1: return { 1, 3, 5 };
    case 2: return { 2, 4, 5 };
    case 3: return { 3, 5, 7 };
    case 4: return { 4, 5, 8 };
    case 5: return { 5, 5, 10 };
    default: throw std::runtime_error("floor must be an integer from 1 to 5");
    }
}

struct BlackflowPerceptionEngine::Impl {
    explicit Impl(PerceptionEngineOptions value)
        : options(std::move(value)), normalizer(options.normalized_width, options.normalized_height, options.aspect_tolerance) {}

    PerceptionEngineOptions options;
    RecognitionBridge bridge;
    std::unique_ptr<NodeDetector> node_detector;
    EdgeDetector edge_detector;
    FrameNormalizer normalizer;
    ResultRenderer renderer;
    std::unique_ptr<MaaFrameSource> source;
    std::filesystem::path template_root;
    std::filesystem::path vision_config_path;
    std::filesystem::path model_manifest_path;
    std::filesystem::path temporary_root;
    std::filesystem::path last_temporary_directory;
    bool is_initialized = false;
};

BlackflowPerceptionEngine::BlackflowPerceptionEngine(PerceptionEngineOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

BlackflowPerceptionEngine::~BlackflowPerceptionEngine() = default;

bool BlackflowPerceptionEngine::initialize(std::string& error) {
    try {
        if (impl_->options.project_root.empty()) {
            error = "Perception engine project_root is empty";
            return false;
        }
        impl_->options.project_root = std::filesystem::absolute(impl_->options.project_root);
        impl_->template_root = absolute_from(
            impl_->options.project_root,
            impl_->options.template_root,
            "resources/blackflow/templates_1");
        impl_->vision_config_path = absolute_from(
            impl_->options.project_root,
            impl_->options.vision_config_path,
            "config/edge.default.json");
        impl_->model_manifest_path = absolute_from(
            impl_->options.project_root,
            impl_->options.model_manifest_path,
            "resources/blackflow/models/corridor_net.runtime.json");
        impl_->temporary_root = impl_->options.temporary_root.empty()
            ? std::filesystem::temp_directory_path() / "BlackFlow_map_perception"
            : std::filesystem::absolute(impl_->options.temporary_root);

        if (impl_->options.frames_per_recognition <= 0) {
            error = "frames_per_recognition must be positive";
            return false;
        }
        if (impl_->options.max_recognition_attempts <= 0) {
            error = "max_recognition_attempts must be positive";
            return false;
        }
        if (impl_->options.cadence_ms < 0) {
            error = "cadence_ms must be non-negative";
            return false;
        }
        if (!std::filesystem::is_directory(impl_->template_root)) {
            error = "Template root does not exist: " + impl_->template_root.string();
            return false;
        }
        if (!std::filesystem::is_regular_file(impl_->vision_config_path)) {
            error = "Vision config does not exist: " + impl_->vision_config_path.string();
            return false;
        }
        std::filesystem::create_directories(impl_->temporary_root);

        if (!impl_->bridge.load(impl_->template_root, error)) return false;
        const NodeDetectorConfig node_config = parse_node_config(read_json(impl_->vision_config_path));
        impl_->node_detector = std::make_unique<NodeDetector>(impl_->bridge, node_config);
        if (!impl_->edge_detector.load(impl_->model_manifest_path, error)) return false;
        impl_->is_initialized = true;
        return true;
    }
    catch (const std::exception& exception) {
        error = "Perception engine initialization failed: " + std::string(exception.what());
        return false;
    }
}

bool BlackflowPerceptionEngine::connect(MaaConnectionOptions options, std::string& error) {
    if (!impl_->is_initialized) {
        error = "Perception engine is not initialized";
        return false;
    }
    if (options.resource_root.empty()) options.resource_root = impl_->options.project_root / "runtime";
    else if (options.resource_root.is_relative()) options.resource_root = impl_->options.project_root / options.resource_root;
    auto source = std::make_unique<MaaFrameSource>(std::move(options));
    if (!source->connect(error)) return false;
    impl_->source = std::move(source);
    return true;
}

RecognitionResult BlackflowPerceptionEngine::recognize(const RecognitionRequest& request) {
    RecognitionResult result;
    result.floor = request.floor;
    result.max_attempts = impl_->options.max_recognition_attempts;
    try {
        if (!impl_->is_initialized || !impl_->node_detector) throw std::runtime_error("Perception engine is not initialized");
        if (!impl_->source) throw std::runtime_error("MAA capture source is not connected");
        const FloorProfile profile = floor_profile(request.floor);
        result.rows = profile.rows;
        result.columns = profile.columns;

        const int frame_count = impl_->options.frames_per_recognition;
        std::vector<cv::Mat> capture_buffers(static_cast<std::size_t>(frame_count));
        bool recognition_succeeded = false;
        std::string last_attempt_error;

        for (int attempt = 1; attempt <= result.max_attempts; ++attempt) {
            result.attempt_count = attempt;
            result.retry_count = attempt - 1;
            result.node_detection = NodeDetectionResult {};
            result.edge_detection = EdgeDetectionResult {};
            result.captured_bgr.release();
            result.normalized_bgr.release();
            result.mask_bgra.release();
            result.composite_bgr.release();

            try {
                std::vector<cv::Mat> frames;
                frames.reserve(static_cast<std::size_t>(frame_count));
                const auto screenshot_start = std::chrono::steady_clock::now();
                try {
                    for (int index = 0; index < frame_count; ++index) {
                        CapturedFrame captured = impl_->source->capture_into(capture_buffers[static_cast<std::size_t>(index)]);
                        if (!captured.ok) throw std::runtime_error("Screenshot failed: " + captured.error);
                        if (index == 0) result.captured_bgr = capture_buffers[0].clone();
                        cv::Mat normalized;
                        FrameNormalizationInfo normalization;
                        std::string error;
                        if (!impl_->normalizer.normalize(capture_buffers[static_cast<std::size_t>(index)], normalized, normalization, error)) {
                            throw std::runtime_error("Screenshot normalization failed: " + error);
                        }
                        frames.push_back(normalized.data == capture_buffers[static_cast<std::size_t>(index)].data
                            ? capture_buffers[static_cast<std::size_t>(index)].clone()
                            : std::move(normalized));
                        if (index + 1 < frame_count && impl_->options.cadence_ms > 0) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(impl_->options.cadence_ms));
                        }
                    }
                }
                catch (...) {
                    result.timings.screenshot_us += std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - screenshot_start).count();
                    throw;
                }
                result.timings.screenshot_us += std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - screenshot_start).count();
                recognize_normalized_frames(
                    *impl_->node_detector,
                    impl_->edge_detector,
                    impl_->renderer,
                    frames,
                    profile,
                    result);
                recognition_succeeded = true;
                break;
            }
            catch (const std::exception& attempt_exception) {
                last_attempt_error = attempt_exception.what();
                if (attempt == result.max_attempts) throw std::runtime_error(last_attempt_error);
            }
        }

        if (!recognition_succeeded) throw std::runtime_error(last_attempt_error.empty() ? "Recognition failed" : last_attempt_error);

        persist_recognition_result(impl_->temporary_root, impl_->last_temporary_directory, result);
        return result;
    }
    catch (const std::exception& exception) {
        result.ok = false;
        result.error = exception.what();
        return result;
    }
}

RecognitionResult BlackflowPerceptionEngine::recognize_image(
    const cv::Mat& image,
    const RecognitionRequest& request) {
    RecognitionResult result;
    result.floor = request.floor;
    result.max_attempts = 1;
    result.attempt_count = 1;
    result.retry_count = 0;
    try {
        if (!impl_->is_initialized || !impl_->node_detector) {
            throw std::runtime_error("Perception engine is not initialized");
        }
        if (image.empty() || image.type() != CV_8UC3) {
            throw std::runtime_error("Local image recognition requires a non-empty BGR8 image");
        }
        const FloorProfile profile = floor_profile(request.floor);
        result.rows = profile.rows;
        result.columns = profile.columns;
        result.captured_bgr = image.clone();

        const auto input_start = std::chrono::steady_clock::now();
        cv::Mat normalized;
        FrameNormalizationInfo normalization;
        std::string normalization_error;
        if (!impl_->normalizer.normalize(image, normalized, normalization, normalization_error)) {
            throw std::runtime_error("Image normalization failed: " + normalization_error);
        }
        result.timings.screenshot_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - input_start).count();

        std::vector<cv::Mat> frames;
        frames.push_back(normalized.data == image.data ? image.clone() : std::move(normalized));
        recognize_normalized_frames(
            *impl_->node_detector,
            impl_->edge_detector,
            impl_->renderer,
            frames,
            profile,
            result);
        persist_recognition_result(impl_->temporary_root, impl_->last_temporary_directory, result);
        return result;
    }
    catch (const std::exception& exception) {
        result.ok = false;
        result.error = exception.what();
        return result;
    }
}

bool BlackflowPerceptionEngine::export_last(const std::filesystem::path& destination, std::string& error) const {
    try {
        if (impl_->last_temporary_directory.empty() || !std::filesystem::is_directory(impl_->last_temporary_directory)) {
            error = "There is no completed recognition result to export";
            return false;
        }
        const std::filesystem::path target = std::filesystem::absolute(destination) / impl_->last_temporary_directory.filename();
        if (std::filesystem::exists(target)) {
            error = "Export target already exists: " + target.string();
            return false;
        }
        std::filesystem::create_directories(target);
        for (const auto& entry : std::filesystem::recursive_directory_iterator(impl_->last_temporary_directory)) {
            const std::filesystem::path relative = std::filesystem::relative(entry.path(), impl_->last_temporary_directory);
            const std::filesystem::path output = target / relative;
            if (entry.is_directory()) std::filesystem::create_directories(output);
            else if (entry.is_regular_file()) {
                std::filesystem::create_directories(output.parent_path());
                std::filesystem::copy_file(entry.path(), output);
            }
        }
        return true;
    }
    catch (const std::exception& exception) {
        error = "Result export failed: " + std::string(exception.what());
        return false;
    }
}

bool BlackflowPerceptionEngine::initialized() const noexcept {
    return impl_->is_initialized;
}

bool BlackflowPerceptionEngine::connected() const noexcept {
    return impl_->source != nullptr;
}

std::string BlackflowPerceptionEngine::capture_source_name() const {
    return impl_->source ? impl_->source->source_name() : std::string();
}

std::string BlackflowPerceptionEngine::selected_screencap_method() const {
    return impl_->source ? impl_->source->selected_method() : std::string();
}

std::filesystem::path BlackflowPerceptionEngine::connected_adb_path() const {
    return impl_->source ? impl_->source->resolved_adb_path() : std::filesystem::path();
}

std::string BlackflowPerceptionEngine::connected_address() const {
    return impl_->source ? impl_->source->resolved_address() : std::string();
}
const std::filesystem::path& BlackflowPerceptionEngine::model_path() const noexcept {
    return impl_->edge_detector.model_path();
}

const std::filesystem::path& BlackflowPerceptionEngine::last_temporary_directory() const noexcept {
    return impl_->last_temporary_directory;
}

}

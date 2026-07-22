#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "blackflow_edge/capture/maa_frame_source.h"
#include "blackflow_edge/model/edge.h"
#include "blackflow_edge/model/node.h"
#include "blackflow_edge/nodes/node_detector.h"
#include "blackflow_edge/vision/edge_detector.h"

namespace blackflow {

struct FloorProfile {
    int floor = 5;
    int rows = 5;
    int columns = 10;
};

FloorProfile floor_profile(int floor);

struct PerceptionEngineOptions {
    std::filesystem::path project_root;
    std::filesystem::path template_root;
    std::filesystem::path vision_config_path;
    std::filesystem::path model_manifest_path;
    std::filesystem::path temporary_root;
    int frames_per_recognition = 1;
    int max_recognition_attempts = 2;
    int cadence_ms = 40;
    int normalized_width = 1280;
    int normalized_height = 720;
    double aspect_tolerance = 0.0025;
};

struct RecognitionTimings {
    std::int64_t screenshot_us = 0;
    std::int64_t recognition_us = 0;
    std::int64_t artifact_io_us = 0;
};

struct RecognitionRequest {
    int floor = 5;
};

struct RecognitionResult {
    bool ok = false;
    std::string error;
    int floor = 5;
    int rows = 0;
    int columns = 0;
    int max_attempts = 2;
    int attempt_count = 0;
    int retry_count = 0;
    cv::Mat captured_bgr;
    cv::Mat normalized_bgr;
    cv::Mat mask_bgra;
    cv::Mat composite_bgr;
    NodeDetectionResult node_detection;
    EdgeDetectionResult edge_detection;
    RecognitionTimings timings;
    std::filesystem::path temporary_directory;
};

class BlackflowPerceptionEngine {
public:
    explicit BlackflowPerceptionEngine(PerceptionEngineOptions options);
    ~BlackflowPerceptionEngine();

    BlackflowPerceptionEngine(const BlackflowPerceptionEngine&) = delete;
    BlackflowPerceptionEngine& operator=(const BlackflowPerceptionEngine&) = delete;

    bool initialize(std::string& error);
    bool connect(MaaConnectionOptions options, std::string& error);
    RecognitionResult recognize(const RecognitionRequest& request);
    RecognitionResult recognize_image(const cv::Mat& image, const RecognitionRequest& request);
    bool export_last(const std::filesystem::path& destination, std::string& error) const;

    bool initialized() const noexcept;
    bool connected() const noexcept;
    std::string capture_source_name() const;
    std::string selected_screencap_method() const;
    std::filesystem::path connected_adb_path() const;
    std::string connected_address() const;
    const std::filesystem::path& model_path() const noexcept;
    const std::filesystem::path& last_temporary_directory() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}

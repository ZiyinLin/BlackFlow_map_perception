#include "blackflow_edge/capture/frame_normalizer.h"

#include <cmath>
#include <opencv2/imgproc.hpp>

namespace blackflow {

FrameNormalizer::FrameNormalizer(int width, int height, double aspect_tolerance)
    : width_(width), height_(height), aspect_tolerance_(aspect_tolerance) {}

bool FrameNormalizer::normalize(
    const cv::Mat& source,
    cv::Mat& output,
    FrameNormalizationInfo& info,
    std::string& error) const {
    if (source.empty() || source.type() != CV_8UC3) {
        error = "Screenshot must be a non-empty BGR8 image";
        return false;
    }
    if (width_ <= 0 || height_ <= 0 || aspect_tolerance_ < 0.0) {
        error = "Invalid normalization configuration";
        return false;
    }

    const double source_aspect = static_cast<double>(source.cols) / source.rows;
    const double target_aspect = static_cast<double>(width_) / height_;
    const double relative_error = std::abs(source_aspect - target_aspect) / target_aspect;
    if (relative_error > aspect_tolerance_) {
        error = "Screenshot aspect ratio is not compatible with the configured 16:9 logical canvas";
        return false;
    }

    info.source_width = source.cols;
    info.source_height = source.rows;
    info.normalized_width = width_;
    info.normalized_height = height_;
    info.scale_x = static_cast<double>(width_) / source.cols;
    info.scale_y = static_cast<double>(height_) / source.rows;
    if (source.cols == width_ && source.rows == height_) {
        output = source;
        info.interpolation = "none";
        return true;
    }

    const int interpolation = source.cols > width_ || source.rows > height_ ? cv::INTER_AREA : cv::INTER_CUBIC;
    cv::resize(source, output, cv::Size(width_, height_), 0.0, 0.0, interpolation);
    info.interpolation = interpolation == cv::INTER_AREA ? "area" : "cubic";
    return !output.empty();
}

}


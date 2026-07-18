#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>
#include <opencv2/core.hpp>
#include "blackflow_edge/model/edge.h"
#include "blackflow_edge/model/node.h"

namespace blackflow {

struct EdgeDetectorConfig {
    double corridor_width = 30.0;
    int canonical_width = 160;
    int canonical_height = 40;
    double response_threshold = 5.0;
    double coverage_threshold = 0.55;
    double middle_coverage_threshold = 0.55;
    double endpoint_coverage_threshold = 0.0;
    double score_threshold = 6.5;
    double side_margin_threshold = 0.75;
    double maximum_gap_fraction = 0.30;
    double endpoint_fraction = 0.15;
    int endpoint_band = 5;
    int side_offset = 10;
    double temporal_coverage_threshold = 0.38;
    double temporal_score_threshold = 5.5;
    double boundary_margin = 1.5;
    int paired_half_width_min = 1;
    int paired_half_width_max = 6;
    int max_step = 2;
    double smooth_penalty = 1.5;
    double center_penalty = 0.08;
    double small_connection_radius = 9.0;
    double regular_connection_radius = 24.0;
    double enlarged_connection_radius = 31.0;
    int segment_count = 3;
    double segment_min_coverage_threshold = 0.20;
    double contact_fraction = 0.15;
    double contact_coverage_threshold = 0.10;
    double tube_half_width_min = 2.0;
    double tube_half_width_mad_max = 2.0;
    int temporal_path_band = 3;
    double temporal_segment_coverage_threshold = 0.30;
    double coherent_coverage_threshold = 0.40;
    double coherent_segment_coverage_threshold = 0.10;
    double coherent_contact_threshold = 0.05;
    double coherent_maximum_gap_fraction = 0.40;
};

struct EdgeDetectionResult {
    std::vector<Edge> edges;
    std::vector<int> isolated_recognized_nodes;
    int recognized_node_count = 0;
    bool connectivity_constraint_applied = false;
};

class EdgeDetector {
public:
    explicit EdgeDetector(EdgeDetectorConfig config);
    EdgeDetectionResult detect(const std::vector<cv::Mat>& frames, const std::vector<Node>& nodes, int rows, int columns) const;
    cv::Mat draw_overlay(const cv::Mat& image, const std::vector<Node>& nodes, const EdgeDetectionResult& result) const;
    void write_diagnostics(const std::filesystem::path& directory, const cv::Mat& frame, const std::vector<Node>& nodes, int rows, int columns) const;

private:
    struct Corridor {
        cv::Mat image;
        cv::Mat map_x;
        cv::Mat map_y;
        cv::Point2f start;
        cv::Point2f end;
        cv::Point2f normal;
        double normal_scale = 1.0;
        std::vector<std::uint8_t> valid_columns;
    };

    struct TubeResponse {
        cv::Mat response;
        cv::Mat half_width;
    };

    struct PathMetrics {
        double score = 0.0;
        double coverage = 0.0;
        double start_coverage = 0.0;
        double middle_coverage = 0.0;
        double end_coverage = 0.0;
        double longest_gap_fraction = 1.0;
        double side_margin = 0.0;
        double segment_min_coverage = 0.0;
        double start_contact = 0.0;
        double end_contact = 0.0;
        double tube_half_width_median = 0.0;
        double tube_half_width_mad = 0.0;
        double masked_fraction = 0.0;
    };

    static double connection_radius(const Node& node, const EdgeDetectorConfig& config);
    Corridor sample_corridor(const cv::Mat& frame, const Node& a, const Node& b) const;
    TubeResponse tube_response(const cv::Mat& corridor) const;
    std::vector<int> solve_path(const cv::Mat& response, const cv::Mat& half_width, const std::vector<std::uint8_t>& valid_columns, PathMetrics& metrics) const;
    void measure_path(const cv::Mat& response, const cv::Mat& half_width, const std::vector<int>& path, const std::vector<std::uint8_t>& valid_columns, PathMetrics& metrics) const;
    PathMetrics measure_temporal_path(const TubeResponse& frame, const std::vector<int>& aggregate_path, const std::vector<std::uint8_t>& valid_columns) const;
    std::vector<cv::Point2f> restore_path(const Corridor& corridor, const std::vector<int>& path) const;

    EdgeDetectorConfig config_;
};

}

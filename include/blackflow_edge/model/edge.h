#pragma once

#include <vector>
#include <opencv2/core.hpp>

namespace blackflow {

struct Edge {
    int id = -1;
    int node_a = -1;
    int node_b = -1;
    bool connected = false;
    double confidence = 0.0;
    double path_score = 0.0;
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
    int temporal_support_frames = 0;
    int coherent_support_frames = 0;
    int observed_frames = 0;
    std::vector<cv::Point2f> path;
};

}


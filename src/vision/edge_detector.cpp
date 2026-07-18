#include "blackflow_edge/vision/edge_detector.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace blackflow {
namespace {

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    const std::size_t middle = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle), values.end());
    const double upper = values[middle];
    if (values.size() % 2 != 0) return upper;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(middle - 1), values.end());
    return 0.5 * (upper + values[middle - 1]);
}

bool enlarged_node(const Node& node) {
    return node.type == "final" || node.type == "dangerous_enemy" || node.type == "battle_mid_boss";
}

}

EdgeDetector::EdgeDetector(EdgeDetectorConfig config) : config_(std::move(config)) {}

double EdgeDetector::connection_radius(const Node& node, const EdgeDetectorConfig& config) {
    if (node.kind == NodeKind::Small) return config.small_connection_radius;
    if (node.kind == NodeKind::Large) {
        return enlarged_node(node) ? config.enlarged_connection_radius : config.regular_connection_radius;
    }
    return config.small_connection_radius;
}

EdgeDetector::Corridor EdgeDetector::sample_corridor(const cv::Mat& frame, const Node& a, const Node& b) const {
    Corridor corridor;
    cv::Point2f direction = b.center - a.center;
    const double distance = cv::norm(direction);
    if (distance < 1.0) return corridor;
    direction *= static_cast<float>(1.0 / distance);
    corridor.normal = { -direction.y, direction.x };
    const double radius_a = connection_radius(a, config_);
    const double radius_b = connection_radius(b, config_);
    corridor.start = a.center + direction * static_cast<float>(radius_a + config_.boundary_margin);
    corridor.end = b.center - direction * static_cast<float>(radius_b + config_.boundary_margin);
    if (cv::norm(corridor.end - corridor.start) < 3.0) return corridor;

    corridor.valid_columns.assign(static_cast<std::size_t>(config_.canonical_width), 1);
    if (direction.y > 0.70F && a.kind == NodeKind::Large) {
        const double corridor_length = cv::norm(corridor.end - corridor.start);
        const double label_occlusion_length = 0.5 * radius_a;
        const double masked_ratio = corridor_length > 1e-6 ? label_occlusion_length / corridor_length : 0.0;
        const int masked_columns = std::clamp(
            static_cast<int>(std::lround(config_.canonical_width * masked_ratio)),
            0,
            config_.canonical_width - 1);
        std::fill(corridor.valid_columns.begin(), corridor.valid_columns.begin() + masked_columns, static_cast<std::uint8_t>(0));
    }

    corridor.normal_scale = config_.corridor_width / static_cast<double>(std::max(1, config_.canonical_height - 1));
    corridor.map_x.create(config_.canonical_height, config_.canonical_width, CV_32FC1);
    corridor.map_y.create(config_.canonical_height, config_.canonical_width, CV_32FC1);
    const double center_y = 0.5 * static_cast<double>(config_.canonical_height - 1);
    for (int y = 0; y < config_.canonical_height; ++y) {
        const double offset = (y - center_y) * corridor.normal_scale;
        for (int x = 0; x < config_.canonical_width; ++x) {
            const double t = config_.canonical_width == 1 ? 0.0 : static_cast<double>(x) / (config_.canonical_width - 1);
            const cv::Point2f base = corridor.start * static_cast<float>(1.0 - t) + corridor.end * static_cast<float>(t);
            corridor.map_x.at<float>(y, x) = base.x + corridor.normal.x * static_cast<float>(offset);
            corridor.map_y.at<float>(y, x) = base.y + corridor.normal.y * static_cast<float>(offset);
        }
    }
    cv::remap(frame, corridor.image, corridor.map_x, corridor.map_y, cv::INTER_LINEAR, cv::BORDER_REFLECT101);
    return corridor;
}

EdgeDetector::TubeResponse EdgeDetector::tube_response(const cv::Mat& corridor) const {
    TubeResponse output;
    cv::Mat gray;
    cv::cvtColor(corridor, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(3, 3), 0.8);

    cv::Mat hsv;
    cv::cvtColor(corridor, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> hsv_channels;
    cv::split(hsv, hsv_channels);

    cv::Mat signed_gradient;
    cv::Sobel(gray, signed_gradient, CV_32F, 0, 1, 3);
    output.response = cv::Mat::zeros(gray.size(), CV_32FC1);
    output.half_width = cv::Mat::zeros(gray.size(), CV_32FC1);
    const int min_half = std::max(1, config_.paired_half_width_min);
    const int max_half = std::max(min_half, config_.paired_half_width_max);
    for (int y = max_half; y < gray.rows - max_half; ++y) {
        auto* response_row = output.response.ptr<float>(y);
        auto* width_row = output.half_width.ptr<float>(y);
        for (int x = 0; x < gray.cols; ++x) {
            float best_pair = 0.0F;
            int best_half = 0;
            for (int half = min_half; half <= max_half; ++half) {
                const float top = signed_gradient.at<float>(y - half, x);
                const float bottom = signed_gradient.at<float>(y + half, x);
                if (top * bottom >= 0.0F) continue;
                const float balanced_pair = std::min(std::abs(top), std::abs(bottom));
                if (balanced_pair > best_pair) {
                    best_pair = balanced_pair;
                    best_half = half;
                }
            }
            const float low_saturation = 1.0F - hsv_channels[1].at<std::uint8_t>(y, x) / 255.0F;
            const float gray_weight = 0.02F + 0.98F * low_saturation * low_saturation;
            response_row[x] = best_pair * gray_weight;
            width_row[x] = static_cast<float>(best_half);
        }
    }
    cv::GaussianBlur(output.response, output.response, cv::Size(5, 3), 0.9);
    return output;
}

void EdgeDetector::measure_path(
    const cv::Mat& response,
    const cv::Mat& half_width,
    const std::vector<int>& path,
    const std::vector<std::uint8_t>& valid_columns,
    PathMetrics& metrics) const {
    const int width = response.cols;
    if (width <= 0 || path.size() != static_cast<std::size_t>(width) ||
        valid_columns.size() != static_cast<std::size_t>(width)) return;

    const int endpoint_columns = std::clamp(
        static_cast<int>(std::lround(width * config_.endpoint_fraction)), 1, std::max(1, width / 2));
    const int contact_columns = std::clamp(
        static_cast<int>(std::lround(width * config_.contact_fraction)), 1, std::max(1, width / 2));
    const int segment_count = std::max(1, config_.segment_count);
    std::vector<int> segment_valid(static_cast<std::size_t>(segment_count), 0);
    std::vector<int> segment_covered(static_cast<std::size_t>(segment_count), 0);
    std::vector<double> measured_widths;

    double response_sum = 0.0;
    double side_sum = 0.0;
    int valid_count = 0;
    int covered = 0;
    int start_covered = 0;
    int start_total = 0;
    int middle_covered = 0;
    int middle_total = 0;
    int end_covered = 0;
    int end_total = 0;
    int start_contact_covered = 0;
    int end_contact_covered = 0;
    int current_gap = 0;
    int longest_gap = 0;
    const int segment_begin = contact_columns;
    const int segment_end = std::max(segment_begin + 1, width - contact_columns);
    const int segment_span = std::max(1, segment_end - segment_begin);

    for (int x = 0; x < width; ++x) {
        const int y = std::clamp(path[static_cast<std::size_t>(x)], 0, response.rows - 1);
        const double value = response.at<float>(y, x);
        const bool response_present = value >= config_.response_threshold;
        if (x < contact_columns && response_present) ++start_contact_covered;
        if (x >= width - contact_columns && response_present) ++end_contact_covered;

        if (!valid_columns[static_cast<std::size_t>(x)]) {
            current_gap = 0;
            continue;
        }

        ++valid_count;
        const int upper_y = std::max(0, y - config_.side_offset);
        const int lower_y = std::min(response.rows - 1, y + config_.side_offset);
        const double side_value = std::max(
            static_cast<double>(response.at<float>(upper_y, x)),
            static_cast<double>(response.at<float>(lower_y, x)));
        response_sum += value;
        side_sum += side_value;

        if (x < endpoint_columns) {
            ++start_total;
            if (response_present) ++start_covered;
        }
        else if (x >= width - endpoint_columns) {
            ++end_total;
            if (response_present) ++end_covered;
        }
        else {
            ++middle_total;
            if (response_present) ++middle_covered;
        }

        if (x >= segment_begin && x < segment_end) {
            const int segment = std::min(segment_count - 1, (x - segment_begin) * segment_count / segment_span);
            ++segment_valid[static_cast<std::size_t>(segment)];
            if (response_present) ++segment_covered[static_cast<std::size_t>(segment)];
        }

        if (response_present) {
            ++covered;
            current_gap = 0;
            const double value_width = half_width.at<float>(y, x);
            if (value_width > 0.0) measured_widths.push_back(value_width);
        }
        else {
            ++current_gap;
            longest_gap = std::max(longest_gap, current_gap);
        }
    }

    metrics.masked_fraction = 1.0 - static_cast<double>(valid_count) / width;
    if (valid_count <= 0) return;
    metrics.score = response_sum / valid_count;
    metrics.coverage = static_cast<double>(covered) / valid_count;
    metrics.start_coverage = start_total ? static_cast<double>(start_covered) / start_total : 0.0;
    metrics.middle_coverage = middle_total ? static_cast<double>(middle_covered) / middle_total : 0.0;
    metrics.end_coverage = end_total ? static_cast<double>(end_covered) / end_total : 0.0;
    metrics.longest_gap_fraction = static_cast<double>(longest_gap) / valid_count;
    metrics.side_margin = (response_sum - side_sum) / valid_count;
    metrics.start_contact = static_cast<double>(start_contact_covered) / contact_columns;
    metrics.end_contact = static_cast<double>(end_contact_covered) / contact_columns;

    metrics.segment_min_coverage = 1.0;
    bool measured_segment = false;
    for (int segment = 0; segment < segment_count; ++segment) {
        const int count = segment_valid[static_cast<std::size_t>(segment)];
        if (count <= 0) continue;
        measured_segment = true;
        metrics.segment_min_coverage = std::min(
            metrics.segment_min_coverage,
            static_cast<double>(segment_covered[static_cast<std::size_t>(segment)]) / count);
    }
    if (!measured_segment) metrics.segment_min_coverage = 0.0;

    metrics.tube_half_width_median = median(measured_widths);
    if (!measured_widths.empty()) {
        std::vector<double> deviations;
        deviations.reserve(measured_widths.size());
        for (const double value_width : measured_widths) {
            deviations.push_back(std::abs(value_width - metrics.tube_half_width_median));
        }
        metrics.tube_half_width_mad = median(std::move(deviations));
    }
}

std::vector<int> EdgeDetector::solve_path(
    const cv::Mat& response,
    const cv::Mat& half_width,
    const std::vector<std::uint8_t>& valid_columns,
    PathMetrics& metrics) const {
    const int height = response.rows;
    const int width = response.cols;
    const double negative = -1e18;
    const double center = 0.5 * static_cast<double>(height - 1);
    std::vector<double> previous(static_cast<std::size_t>(height), negative);
    std::vector<double> current(static_cast<std::size_t>(height), negative);
    std::vector<int> parents(static_cast<std::size_t>(width * height), -1);
    for (int y = 0; y < height; ++y) {
        if (std::abs(y - center) <= config_.endpoint_band) {
            const double evidence = valid_columns.front() ? response.at<float>(y, 0) : 0.0;
            previous[static_cast<std::size_t>(y)] = evidence - config_.center_penalty * std::abs(y - center);
        }
    }

    for (int x = 1; x < width; ++x) {
        std::fill(current.begin(), current.end(), negative);
        for (int y = 0; y < height; ++y) {
            double best = negative;
            int best_parent = y;
            for (int dy = -config_.max_step; dy <= config_.max_step; ++dy) {
                const int parent_y = y + dy;
                if (parent_y < 0 || parent_y >= height) continue;
                const double candidate = previous[static_cast<std::size_t>(parent_y)] - config_.smooth_penalty * std::abs(dy);
                if (candidate > best) {
                    best = candidate;
                    best_parent = parent_y;
                }
            }
            const double evidence = valid_columns[static_cast<std::size_t>(x)] ? response.at<float>(y, x) : 0.0;
            current[static_cast<std::size_t>(y)] = best + evidence - config_.center_penalty * std::abs(y - center);
            parents[static_cast<std::size_t>(x * height + y)] = best_parent;
        }
        previous.swap(current);
    }

    int end_y = std::clamp(static_cast<int>(std::lround(center)), 0, height - 1);
    double end_score = negative;
    for (int y = 0; y < height; ++y) {
        if (std::abs(y - center) <= config_.endpoint_band && previous[static_cast<std::size_t>(y)] > end_score) {
            end_score = previous[static_cast<std::size_t>(y)];
            end_y = y;
        }
    }
    std::vector<int> path(static_cast<std::size_t>(width), end_y);
    for (int x = width - 1; x > 0; --x) {
        path[static_cast<std::size_t>(x - 1)] = parents[static_cast<std::size_t>(x * height + path[static_cast<std::size_t>(x)])];
    }
    measure_path(response, half_width, path, valid_columns, metrics);
    return path;
}

EdgeDetector::PathMetrics EdgeDetector::measure_temporal_path(
    const TubeResponse& frame,
    const std::vector<int>& aggregate_path,
    const std::vector<std::uint8_t>& valid_columns) const {
    std::vector<int> adjusted = aggregate_path;
    for (int x = 0; x < frame.response.cols; ++x) {
        const int center_y = aggregate_path[static_cast<std::size_t>(x)];
        int best_y = center_y;
        float best_response = -1.0F;
        for (int dy = -config_.temporal_path_band; dy <= config_.temporal_path_band; ++dy) {
            const int y = center_y + dy;
            if (y < 0 || y >= frame.response.rows) continue;
            const float value = frame.response.at<float>(y, x);
            if (value > best_response) {
                best_response = value;
                best_y = y;
            }
        }
        adjusted[static_cast<std::size_t>(x)] = best_y;
    }
    PathMetrics metrics;
    measure_path(frame.response, frame.half_width, adjusted, valid_columns, metrics);
    return metrics;
}

std::vector<cv::Point2f> EdgeDetector::restore_path(const Corridor& corridor, const std::vector<int>& path) const {
    std::vector<cv::Point2f> restored;
    restored.reserve(path.size());
    for (std::size_t x = 0; x < path.size(); ++x) {
        const double t = path.size() == 1 ? 0.0 : static_cast<double>(x) / static_cast<double>(path.size() - 1);
        const cv::Point2f base = corridor.start * static_cast<float>(1.0 - t) + corridor.end * static_cast<float>(t);
        const double offset = (path[x] - 0.5 * (config_.canonical_height - 1)) * corridor.normal_scale;
        restored.push_back(base + corridor.normal * static_cast<float>(offset));
    }
    return restored;
}

EdgeDetectionResult EdgeDetector::detect(const std::vector<cv::Mat>& frames, const std::vector<Node>& nodes, int rows, int columns) const {
    EdgeDetectionResult output;
    if (frames.empty() || nodes.size() < static_cast<std::size_t>(rows * columns)) return output;

    int edge_id = 0;
    auto analyze_pair = [&](const Node& a, const Node& b) {
        std::vector<TubeResponse> responses;
        std::vector<Corridor> corridors;
        responses.reserve(frames.size());
        corridors.reserve(frames.size());
        for (const auto& frame : frames) {
            Corridor corridor = sample_corridor(frame, a, b);
            if (corridor.image.empty()) continue;
            responses.push_back(tube_response(corridor.image));
            corridors.push_back(std::move(corridor));
        }
        if (responses.empty()) return;

        cv::Mat aggregate_sum = cv::Mat::zeros(responses.front().response.size(), CV_32FC1);
        cv::Mat aggregate_minimum(responses.front().response.size(), CV_32FC1, cv::Scalar(std::numeric_limits<float>::max()));
        cv::Mat aggregate_maximum = cv::Mat::zeros(responses.front().response.size(), CV_32FC1);
        cv::Mat weighted_width = cv::Mat::zeros(responses.front().response.size(), CV_32FC1);
        cv::Mat response_weight = cv::Mat::zeros(responses.front().response.size(), CV_32FC1);
        for (const auto& frame_response : responses) {
            aggregate_sum += frame_response.response;
            cv::min(aggregate_minimum, frame_response.response, aggregate_minimum);
            cv::max(aggregate_maximum, frame_response.response, aggregate_maximum);
            weighted_width += frame_response.half_width.mul(frame_response.response);
            response_weight += frame_response.response;
        }
        cv::Mat aggregate;
        if (responses.size() > 2) {
            aggregate = (aggregate_sum - aggregate_minimum - aggregate_maximum) *
                static_cast<float>(1.0 / (responses.size() - 2));
        }
        else {
            aggregate = aggregate_sum * static_cast<float>(1.0 / responses.size());
        }

        cv::Mat aggregate_width;
        cv::divide(weighted_width, response_weight + 1e-6, aggregate_width);

        PathMetrics metrics;
        const std::vector<int> path = solve_path(
            aggregate,
            aggregate_width,
            corridors.front().valid_columns,
            metrics);

        int temporal_support = 0;
        int coherent_support = 0;
        for (const auto& frame_response : responses) {
            const PathMetrics frame_metrics = measure_temporal_path(
                frame_response,
                path,
                corridors.front().valid_columns);
            if (frame_metrics.coverage >= config_.temporal_coverage_threshold &&
                frame_metrics.score >= config_.temporal_score_threshold &&
                frame_metrics.segment_min_coverage >= config_.temporal_segment_coverage_threshold &&
                frame_metrics.tube_half_width_median >= config_.tube_half_width_min) {
                ++temporal_support;
            }
            if (frame_metrics.coverage >= config_.coherent_coverage_threshold &&
                frame_metrics.score >= config_.temporal_score_threshold &&
                frame_metrics.segment_min_coverage >= config_.coherent_segment_coverage_threshold &&
                frame_metrics.start_contact >= config_.coherent_contact_threshold &&
                frame_metrics.end_contact >= config_.coherent_contact_threshold &&
                frame_metrics.longest_gap_fraction <= config_.coherent_maximum_gap_fraction &&
                frame_metrics.tube_half_width_median >= config_.tube_half_width_min) {
                ++coherent_support;
            }
        }

        const bool label_masked_corridor = metrics.masked_fraction > 0.0;
        const int required_coherent_frames = label_masked_corridor
            ? static_cast<int>(responses.size() / 2 + 1)
            : 0;

        const bool connected =
            metrics.coverage >= config_.coverage_threshold &&
            metrics.middle_coverage >= config_.middle_coverage_threshold &&
            metrics.score >= config_.score_threshold &&
            metrics.side_margin >= config_.side_margin_threshold &&
            metrics.longest_gap_fraction <= config_.maximum_gap_fraction &&
            metrics.segment_min_coverage >= config_.segment_min_coverage_threshold &&
            metrics.start_contact >= config_.contact_coverage_threshold &&
            metrics.end_contact >= config_.contact_coverage_threshold &&
            metrics.tube_half_width_median >= config_.tube_half_width_min &&
            metrics.tube_half_width_mad <= config_.tube_half_width_mad_max &&
            coherent_support >= required_coherent_frames;
        const double coverage_ratio = metrics.coverage / std::max(1e-6, config_.coverage_threshold);
        const double middle_ratio = metrics.middle_coverage / std::max(1e-6, config_.middle_coverage_threshold);
        const double score_ratio = metrics.score / std::max(1e-6, config_.score_threshold);
        const double margin_ratio = metrics.side_margin / std::max(1e-6, config_.side_margin_threshold);
        const double segment_ratio = metrics.segment_min_coverage / std::max(1e-6, config_.segment_min_coverage_threshold);
        const double contact_ratio = std::min(metrics.start_contact, metrics.end_contact) /
            std::max(1e-6, config_.contact_coverage_threshold);
        const double width_ratio = metrics.tube_half_width_median / std::max(1e-6, config_.tube_half_width_min);
        const double coherent_ratio = required_coherent_frames > 0
            ? static_cast<double>(coherent_support) / required_coherent_frames
            : 1.0;
        const double strength = std::min({
            coverage_ratio,
            middle_ratio,
            score_ratio,
            margin_ratio,
            segment_ratio,
            contact_ratio,
            width_ratio,
            coherent_ratio
        });

        Edge edge;
        edge.id = edge_id++;
        edge.node_a = a.id;
        edge.node_b = b.id;
        edge.connected = connected;
        edge.path_score = metrics.score;
        edge.coverage = metrics.coverage;
        edge.start_coverage = metrics.start_coverage;
        edge.middle_coverage = metrics.middle_coverage;
        edge.end_coverage = metrics.end_coverage;
        edge.longest_gap_fraction = metrics.longest_gap_fraction;
        edge.side_margin = metrics.side_margin;
        edge.segment_min_coverage = metrics.segment_min_coverage;
        edge.start_contact = metrics.start_contact;
        edge.end_contact = metrics.end_contact;
        edge.tube_half_width_median = metrics.tube_half_width_median;
        edge.tube_half_width_mad = metrics.tube_half_width_mad;
        edge.masked_fraction = metrics.masked_fraction;
        edge.temporal_support_frames = temporal_support;
        edge.coherent_support_frames = coherent_support;
        edge.observed_frames = static_cast<int>(responses.size());
        edge.confidence = connected
            ? std::clamp(0.5 + 0.25 * std::min(2.0, strength - 1.0), 0.5, 1.0)
            : std::clamp(0.5 * std::max(0.0, std::min(1.0, strength)), 0.0, 0.49);
        edge.path = restore_path(corridors.front(), path);
        output.edges.push_back(std::move(edge));
    };

    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const Node& node = nodes[static_cast<std::size_t>(row * columns + column)];
            if (column + 1 < columns) analyze_pair(node, nodes[static_cast<std::size_t>(row * columns + column + 1)]);
            if (row + 1 < rows) analyze_pair(node, nodes[static_cast<std::size_t>((row + 1) * columns + column)]);
        }
    }

    std::vector<int> degree(nodes.size(), 0);
    for (const auto& edge : output.edges) {
        if (!edge.connected) continue;
        if (edge.node_a >= 0 && edge.node_a < static_cast<int>(degree.size())) ++degree[static_cast<std::size_t>(edge.node_a)];
        if (edge.node_b >= 0 && edge.node_b < static_cast<int>(degree.size())) ++degree[static_cast<std::size_t>(edge.node_b)];
    }
    for (const auto& node : nodes) {
        if (node.kind == NodeKind::Unknown) continue;
        ++output.recognized_node_count;
        if (node.id >= 0 && node.id < static_cast<int>(degree.size()) && degree[static_cast<std::size_t>(node.id)] == 0) {
            output.isolated_recognized_nodes.push_back(node.id);
        }
    }
    return output;
}

cv::Mat EdgeDetector::draw_overlay(const cv::Mat& image, const std::vector<Node>& nodes, const EdgeDetectionResult& result) const {
    cv::Mat overlay = image.clone();
    for (const auto& edge : result.edges) {
        if (edge.path.size() < 2) continue;
        const cv::Scalar color = edge.connected ? cv::Scalar(0, 255, 255) : cv::Scalar(70, 70, 70);
        for (std::size_t index = 1; index < edge.path.size(); ++index) {
            cv::line(overlay, edge.path[index - 1], edge.path[index], color, edge.connected ? 2 : 1, cv::LINE_AA);
        }
    }
    for (const auto& node : nodes) {
        const double radius = connection_radius(node, config_);
        cv::circle(overlay, node.center, static_cast<int>(std::lround(radius)), cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
        cv::circle(overlay, node.center, 3, cv::Scalar(0, 255, 0), cv::FILLED, cv::LINE_AA);
    }
    return overlay;
}

void EdgeDetector::write_diagnostics(
    const std::filesystem::path& directory,
    const cv::Mat& frame,
    const std::vector<Node>& nodes,
    int rows,
    int columns) const {
    std::filesystem::create_directories(directory);
    if (nodes.size() < static_cast<std::size_t>(rows * columns)) return;
    int index = 0;
    auto write_pair = [&](const Node& a, const Node& b) {
        const Corridor corridor = sample_corridor(frame, a, b);
        if (corridor.image.empty()) return;
        const TubeResponse response = tube_response(corridor.image);
        cv::Mat response_image;
        cv::Mat width_image;
        cv::normalize(response.response, response_image, 0, 255, cv::NORM_MINMAX, CV_8UC1);
        cv::normalize(response.half_width, width_image, 0, 255, cv::NORM_MINMAX, CV_8UC1);
        cv::Mat valid_image(config_.canonical_height, config_.canonical_width, CV_8UC1, cv::Scalar(255));
        for (int x = 0; x < config_.canonical_width; ++x) {
            if (!corridor.valid_columns[static_cast<std::size_t>(x)]) valid_image.col(x).setTo(0);
        }
        std::ostringstream stem;
        stem << "edge_" << std::setw(3) << std::setfill('0') << index++ << "_n" << a.id << "_n" << b.id;
        cv::imwrite((directory / (stem.str() + "_corridor.png")).string(), corridor.image);
        cv::imwrite((directory / (stem.str() + "_response.png")).string(), response_image);
        cv::imwrite((directory / (stem.str() + "_width.png")).string(), width_image);
        cv::imwrite((directory / (stem.str() + "_valid.png")).string(), valid_image);
    };
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const Node& node = nodes[static_cast<std::size_t>(row * columns + column)];
            if (column + 1 < columns) write_pair(node, nodes[static_cast<std::size_t>(row * columns + column + 1)]);
            if (row + 1 < rows) write_pair(node, nodes[static_cast<std::size_t>((row + 1) * columns + column)]);
        }
    }
}

}










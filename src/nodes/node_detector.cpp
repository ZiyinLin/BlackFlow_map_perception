#include "blackflow_edge/nodes/node_detector.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <opencv2/imgproc.hpp>

namespace blackflow {
namespace {

void add_anchor(std::vector<cv::Point2f>& anchors, cv::Point2f candidate) {
    for (const auto& existing : anchors) {
        if (cv::norm(existing - candidate) < 18.0) return;
    }
    anchors.push_back(candidate);
}

double mean_annulus(const cv::Mat& gray, cv::Point2f center, double min_radius, double max_radius) {
    double sum = 0.0;
    std::size_t count = 0;
    const int min_x = std::max(0, static_cast<int>(std::floor(center.x - max_radius)));
    const int max_x = std::min(gray.cols - 1, static_cast<int>(std::ceil(center.x + max_radius)));
    const int min_y = std::max(0, static_cast<int>(std::floor(center.y - max_radius)));
    const int max_y = std::min(gray.rows - 1, static_cast<int>(std::ceil(center.y + max_radius)));
    const double min2 = min_radius * min_radius;
    const double max2 = max_radius * max_radius;
    for (int y = min_y; y <= max_y; ++y) {
        for (int x = min_x; x <= max_x; ++x) {
            const double dx = x - center.x;
            const double dy = y - center.y;
            const double radius2 = dx * dx + dy * dy;
            if (radius2 >= min2 && radius2 <= max2) {
                sum += gray.at<std::uint8_t>(y, x);
                ++count;
            }
        }
    }
    return count ? sum / static_cast<double>(count) : 0.0;
}

bool grid_within_roi(const GridGeometry& grid, const cv::Rect& roi) {
    if (grid.rows <= 0 || grid.columns <= 0) return false;
    const double first_x = grid.origin_x;
    const double first_y = grid.origin_y;
    const double last_x = grid.origin_x + (grid.columns - 1) * grid.spacing_x;
    const double last_y = grid.origin_y + (grid.rows - 1) * grid.spacing_y;
    const double right = roi.x + roi.width;
    const double bottom = roi.y + roi.height;
    return first_x >= roi.x && first_y >= roi.y && last_x <= right && last_y <= bottom;
}

}

NodeDetector::NodeDetector(const RecognitionBridge& bridge, NodeDetectorConfig config)
    : bridge_(bridge), config_(std::move(config)) {}

cv::Rect NodeDetector::centered_roi(cv::Point2f center, int width, int height, const cv::Size& bounds) {
    const int x = static_cast<int>(std::lround(center.x)) - width / 2;
    const int y = static_cast<int>(std::lround(center.y)) - height / 2;
    return cv::Rect(x, y, width, height) & cv::Rect(0, 0, bounds.width, bounds.height);
}

double NodeDetector::radial_ring_score(
    const cv::Mat& gray,
    cv::Point2f center,
    double inner_radius,
    double ring_min,
    double ring_max) {
    return mean_annulus(gray, center, ring_min, ring_max) - mean_annulus(gray, center, 0.0, inner_radius);
}

double NodeDetector::brightness_delta(const cv::Mat& gray, cv::Point2f center, NodeKind kind) {
    if (kind == NodeKind::Large) {
        return mean_annulus(gray, center, 27.0, 37.0) - mean_annulus(gray, center, 41.0, 49.0);
    }
    return mean_annulus(gray, center, 6.0, 10.0) - mean_annulus(gray, center, 14.0, 21.0);
}

double NodeDetector::large_energy(const cv::Mat& magnitude, cv::Point2f center) {
    const cv::Rect roi = centered_roi(center, 96, 96, magnitude.size());
    if (roi.width < 3 || roi.height < 3) return 0.0;
    const cv::Point2f local_center = center - cv::Point2f(static_cast<float>(roi.x), static_cast<float>(roi.y));
    const cv::Mat local = magnitude(roi);
    double inner = 0.0;
    double outer = 0.0;
    std::size_t inner_count = 0;
    std::size_t outer_count = 0;
    for (int y = 0; y < local.rows; ++y) {
        for (int x = 0; x < local.cols; ++x) {
            const double dx = x - local_center.x;
            const double dy = y - local_center.y;
            const double radius = std::sqrt(dx * dx + dy * dy);
            if (radius <= 31.0) {
                inner += local.at<float>(y, x);
                ++inner_count;
            }
            else if (radius >= 38.0 && radius <= 47.0) {
                outer += local.at<float>(y, x);
                ++outer_count;
            }
        }
    }
    if (!inner_count || !outer_count) return 0.0;
    return inner / inner_count - outer / outer_count;
}

GridGeometry NodeDetector::shifted_grid(const GridGeometry& seed, int shift_row, int shift_column) {
    GridGeometry shifted = seed;
    shifted.origin_x = seed.origin_x + static_cast<double>(shift_column) * seed.spacing_x;
    shifted.origin_y = seed.origin_y + static_cast<double>(shift_row) * seed.spacing_y;
    shifted.centers.clear();
    shifted.centers.reserve(static_cast<std::size_t>(shifted.rows * shifted.columns));
    for (int row = 0; row < shifted.rows; ++row) {
        for (int column = 0; column < shifted.columns; ++column) {
            shifted.centers.emplace_back(
                static_cast<float>(shifted.origin_x + column * shifted.spacing_x),
                static_cast<float>(shifted.origin_y + row * shifted.spacing_y));
        }
    }
    return shifted;
}

NodeDetector::CellEvaluation NodeDetector::evaluate_cell(
    const RecognitionScoreAtlas& atlas,
    const cv::Mat& gray,
    const cv::Mat& magnitude,
    cv::Point2f predicted,
    int row,
    int column,
    int id) const {
    CellEvaluation result;
    Node& node = result.node;
    node.id = id;
    node.row = row;
    node.column = column;
    node.center = predicted;
    node.visual_center = predicted;

    const cv::Rect small_roi = centered_roi(predicted, config_.cell_roi_size, config_.cell_roi_size, gray.size());
    const TemplateHit empty = bridge_.query_best(atlas, small_roi, bridge_.empty_template());
    node.empty_score = empty.score;
    if (empty.rect.area() > 0) {
        const cv::Point2f offset = empty.center() - predicted;
        node.empty_offset_x = offset.x;
        node.empty_offset_y = offset.y;
    }
    node.ring_score = radial_ring_score(gray, predicted, 3.5, 6.0, 10.0);

    TemplateHit best_large;
    const cv::Rect large_roi(
        static_cast<int>(std::lround(predicted.x)) + config_.large_roi_offset_x,
        static_cast<int>(std::lround(predicted.y)) + config_.large_roi_offset_y,
        config_.large_roi_width,
        config_.large_roi_height);
    const cv::Rect bounded_large_roi = large_roi & cv::Rect(0, 0, gray.cols, gray.rows);
    for (const auto& spec : bridge_.large_templates()) {
        const TemplateHit hit = bridge_.query_best_near(
            atlas, bounded_large_roi, spec, predicted, config_.large_center_tolerance);
        if (hit.score > best_large.score) best_large = hit;
    }
    node.large_score = best_large.score;
    if (best_large.rect.area() > 0) {
        const cv::Point2f offset = best_large.center() - predicted;
        node.large_offset_x = offset.x;
        node.large_offset_y = offset.y;
    }
    const double energy = large_energy(magnitude, predicted);

    const bool typed_large = best_large.score >= config_.large_type_threshold;
    const bool empty_node = empty.score >= config_.cell_empty_threshold;
    const bool empty_template_wins = empty_node && (!typed_large || empty.score >= best_large.score);
    const bool large_template_wins = typed_large && (!empty_node || best_large.score > empty.score);
    const bool generic_large = energy >= 18.0 && !empty_node && !typed_large;

    if (large_template_wins) {
        node.kind = NodeKind::Large;
        node.type = best_large.node_type;
        node.confidence = best_large.score;
        if (best_large.rect.area() > 0) {
            node.visual_center = best_large.center();
            node.visual_half_width = 0.5F * static_cast<float>(best_large.rect.width);
            node.visual_half_height = 0.5F * static_cast<float>(best_large.rect.height);
            node.visual_geometry_from_template = true;
        }
        node.evidence.push_back("maa_large_template_score_atlas");
    }
    else if (empty_template_wins || node.ring_score >= 5.0) {
        node.kind = NodeKind::Small;
        node.type = "empty";
        node.confidence = empty_node ? empty.score : std::clamp(0.5 + node.ring_score / 40.0, 0.0, 0.79);
        if (empty_node && empty.rect.area() > 0) {
            node.visual_center = empty.center();
            node.visual_half_width = 0.5F * static_cast<float>(empty.rect.width);
            node.visual_half_height = 0.5F * static_cast<float>(empty.rect.height);
            node.visual_geometry_from_template = true;
        }
        else {
            node.visual_half_width = 10.0F;
            node.visual_half_height = 10.0F;
        }
        node.evidence.push_back(empty_node ? "maa_empty_template_full_cell_roi" : "small_radial_ring");
    }
    else if (generic_large) {
        node.kind = NodeKind::Large;
        node.type = "unknown";
        node.confidence = std::clamp(0.5 + energy / 100.0, 0.0, 0.89);
        node.visual_half_width = 31.0F;
        node.visual_half_height = 31.0F;
        node.evidence.push_back("large_radial_energy_without_template_hit");
    }
    else {
        node.kind = NodeKind::Unknown;
        node.type = "unknown";
        node.confidence = 0.0;
        node.visual_half_width = 10.0F;
        node.visual_half_height = 10.0F;
        node.evidence.push_back("grid_forced_unknown");
    }

    node.brightness_delta = brightness_delta(gray, predicted, node.kind);
    if (std::abs(node.brightness_delta) < 2.0) node.state = VisualState::Unknown;
    else node.state = node.brightness_delta >= config_.bright_delta_threshold ? VisualState::Bright : VisualState::Dim;
    node.presence_frame_hits = node.kind == NodeKind::Unknown ? 0 : 1;
    node.empty_frame_hits = node.kind == NodeKind::Small ? 1 : 0;
    node.large_frame_hits = node.kind == NodeKind::Large ? 1 : 0;
    result.presence_score = node.kind == NodeKind::Unknown ? 0.0 : node.confidence;
    return result;
}

double NodeDetector::evaluate_presence(
    const RecognitionScoreAtlas& atlas,
    const cv::Mat& gray,
    const cv::Mat& magnitude,
    cv::Point2f predicted) const {
    const cv::Rect small_roi = centered_roi(predicted, config_.cell_roi_size, config_.cell_roi_size, gray.size());
    const TemplateHit empty = bridge_.query_best(atlas, small_roi, bridge_.empty_template());
    const bool empty_node = empty.score >= config_.cell_empty_threshold;
    const double ring_score = radial_ring_score(gray, predicted, 3.5, 6.0, 10.0);
    const double energy = large_energy(magnitude, predicted);
    if (empty_node) return empty.score;
    if (energy >= 18.0) return std::clamp(0.5 + energy / 100.0, 0.0, 0.89);
    if (ring_score >= 5.0) return std::clamp(0.5 + ring_score / 40.0, 0.0, 0.79);
    return 0.0;
}

GridCandidateDiagnostic NodeDetector::score_grid(
    const GridGeometry& grid,
    int shift_row,
    int shift_column,
    const std::map<std::pair<int, int>, double>& presence_cache) const {
    GridCandidateDiagnostic diagnostic;
    diagnostic.shift_row = shift_row;
    diagnostic.shift_column = shift_column;
    diagnostic.origin_x = grid.origin_x;
    diagnostic.origin_y = grid.origin_y;

    for (int row = -1; row <= grid.rows; ++row) {
        for (int column = -1; column <= grid.columns; ++column) {
            const bool inside = row >= 0 && row < grid.rows && column >= 0 && column < grid.columns;
            if (!inside && row != -1 && row != grid.rows && column != -1 && column != grid.columns) continue;
            const auto found = presence_cache.find({ row + shift_row, column + shift_column });
            const double presence_score = found == presence_cache.end() ? 0.0 : found->second;
            if (inside) {
                diagnostic.inside_score += presence_score;
                if (presence_score > 0.0) ++diagnostic.inside_present;
            }
            else {
                diagnostic.guard_score += presence_score;
                if (presence_score > 0.0) ++diagnostic.guard_present;
            }
        }
    }
    diagnostic.score = diagnostic.inside_score - config_.guard_ring_outside_weight * diagnostic.guard_score;
    return diagnostic;
}

NodeDetectionResult NodeDetector::detect(const cv::Mat& image, int rows, int columns) const {
    NodeDetectionResult output;
    output.refinement_mode = config_.refinement_mode;
    if (image.empty()) {
        output.rejection_reason = "Node detection input is empty";
        return output;
    }
    const cv::Rect map_roi = config_.map_roi & cv::Rect(0, 0, image.cols, image.rows);
    const RecognitionScoreAtlas atlas = bridge_.build_score_atlas(image, map_roi);

    for (const auto& hit : bridge_.query_multi(
        atlas, map_roi, bridge_.empty_template(), config_.seed_empty_threshold, 12)) {
        add_anchor(output.anchors, hit.center());
    }
    for (const auto& spec : bridge_.large_templates()) {
        if (!spec.seed_anchor) continue;
        for (const auto& hit : bridge_.query_multi(atlas, map_roi, spec, spec.threshold, 36)) {
            add_anchor(output.anchors, hit.center());
        }
    }

    output.seed_grid = GridReconstructor::recover(rows, columns, output.anchors, map_roi, config_.grid);
    output.grid = output.seed_grid;
    const std::size_t required_anchor_count = config_.refinement_mode == GridRefinementMode::GuardRing
        ? config_.guard_ring_minimum_anchor_count : config_.minimum_anchor_count;
    if (output.anchors.size() < required_anchor_count) {
        output.rejection_reason = "Insufficient high-confidence map anchors: " + std::to_string(output.anchors.size());
        output.grid.centers.clear();
        return output;
    }
    if (!std::isfinite(output.grid.residual_x) || !std::isfinite(output.grid.residual_y) ||
        output.grid.residual_x > config_.maximum_grid_residual || output.grid.residual_y > config_.maximum_grid_residual) {
        output.rejection_reason = "Grid residual exceeds the accepted limit";
        output.grid.centers.clear();
        return output;
    }

    cv::Mat gray;
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat magnitude;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::Sobel(gray, gx, CV_32F, 1, 0, 3);
    cv::Sobel(gray, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, magnitude);

    if (config_.refinement_mode == GridRefinementMode::GuardRing) {
        std::map<std::pair<int, int>, double> presence_cache;
        const int radius = config_.guard_ring_shift_radius;
        for (int grid_row = -radius - 1; grid_row <= rows + radius; ++grid_row) {
            for (int grid_column = -radius - 1; grid_column <= columns + radius; ++grid_column) {
                const cv::Point2f center(
                    static_cast<float>(output.seed_grid.origin_x + grid_column * output.seed_grid.spacing_x),
                    static_cast<float>(output.seed_grid.origin_y + grid_row * output.seed_grid.spacing_y));
                presence_cache.emplace(
                    std::make_pair(grid_row, grid_column),
                    evaluate_presence(atlas, gray, magnitude, center));
            }
        }

        const GridCandidateDiagnostic legacy = score_grid(output.seed_grid, 0, 0, presence_cache);
        output.grid_candidates.push_back(legacy);
        GridCandidateDiagnostic selected = legacy;
        GridGeometry selected_grid = output.seed_grid;
        for (int shift_row = -radius; shift_row <= radius; ++shift_row) {
            for (int shift_column = -radius; shift_column <= radius; ++shift_column) {
                if (shift_row == 0 && shift_column == 0) continue;
                const GridGeometry candidate_grid = shifted_grid(output.seed_grid, shift_row, shift_column);
                if (!grid_within_roi(candidate_grid, map_roi)) continue;
                const GridCandidateDiagnostic candidate = score_grid(candidate_grid, shift_row, shift_column, presence_cache);
                output.grid_candidates.push_back(candidate);
                const int candidate_distance = std::abs(candidate.shift_row) + std::abs(candidate.shift_column);
                const int selected_distance = std::abs(selected.shift_row) + std::abs(selected.shift_column);
                const bool higher_score = candidate.score > selected.score + 1e-6;
                const bool equal_but_closer = std::abs(candidate.score - selected.score) <= 1e-6 && candidate_distance < selected_distance;
                if (higher_score || equal_but_closer) {
                    selected = candidate;
                    selected_grid = candidate_grid;
                }
            }
        }
        if ((selected.shift_row != 0 || selected.shift_column != 0) &&
            selected.score < legacy.score + config_.guard_ring_min_score_gain) {
            selected = legacy;
            selected_grid = output.seed_grid;
        }
        output.grid = std::move(selected_grid);
        output.selected_shift_row = selected.shift_row;
        output.selected_shift_column = selected.shift_column;
        output.selected_grid_score = selected.score;
    }

    output.map_valid = true;
    output.nodes.reserve(output.grid.centers.size());
    int id = 0;
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            const cv::Point2f predicted = output.grid.centers[static_cast<std::size_t>(row * columns + column)];
            output.nodes.push_back(evaluate_cell(atlas, gray, magnitude, predicted, row, column, id++).node);
        }
    }

    const TemplateHit marker_hit = bridge_.query_best(atlas, map_roi, bridge_.current_marker_template());
    if (marker_hit.score >= config_.current_marker_threshold && marker_hit.rect.area() > 0) {
        double best_distance = std::numeric_limits<double>::infinity();
        std::size_t best_index = 0;
        for (std::size_t index = 0; index < output.grid.centers.size(); ++index) {
            const double distance = cv::norm(marker_hit.center() - output.grid.centers[index]);
            if (distance < best_distance) {
                best_distance = distance;
                best_index = index;
            }
        }
        if (best_distance <= config_.current_marker_grid_tolerance) {
            Node& node = output.nodes[best_index];
            node.current_marker = true;
            node.current_marker_score = marker_hit.score;
            node.evidence.push_back("maa_current_marker_score_atlas");
            if (node.kind == NodeKind::Unknown) {
                node.kind = NodeKind::Small;
                node.type = "empty";
                node.confidence = marker_hit.score;
                node.presence_frame_hits = 1;
                node.empty_frame_hits = 1;
            }
            output.current_marker_node_id = node.id;
            output.current_marker_score = marker_hit.score;
        }
    }
    return output;
}

void NodeDetector::apply_temporal_brightness(
    NodeDetectionResult& result,
    const std::vector<cv::Mat>& frames) const {
    if (frames.empty() || result.nodes.empty()) return;
    std::vector<cv::Mat> grays(frames.size());
    for (std::size_t index = 0; index < frames.size(); ++index) {
        cv::cvtColor(frames[index], grays[index], cv::COLOR_BGR2GRAY);
    }
    result.observed_frames = static_cast<int>(frames.size());
    for (auto& node : result.nodes) {
        std::vector<double> values;
        values.reserve(grays.size());
        for (const auto& gray : grays) values.push_back(brightness_delta(gray, node.center, node.kind));
        std::sort(values.begin(), values.end());
        node.observed_frames = static_cast<int>(frames.size());
        node.brightness_delta = values[values.size() / 2];
        if (std::abs(node.brightness_delta) < 2.0) node.state = VisualState::Unknown;
        else node.state = node.brightness_delta >= config_.bright_delta_threshold ? VisualState::Bright : VisualState::Dim;
        node.evidence.push_back("six_frame_brightness_only");
    }
}

cv::Mat NodeDetector::draw_overlay(const cv::Mat& image, const NodeDetectionResult& result) const {
    cv::Mat overlay = image.clone();
    if (!result.map_valid) {
        cv::putText(overlay, "MAP REJECTED: " + result.rejection_reason, cv::Point(40, 60),
            cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        return overlay;
    }
    for (const auto& node : result.nodes) {
        const cv::Scalar color = node.current_marker ? cv::Scalar(255, 0, 255)
            : node.kind == NodeKind::Large ? cv::Scalar(255, 180, 0)
            : node.kind == NodeKind::Small ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 140, 255);
        cv::ellipse(overlay, node.visual_center,
            cv::Size(static_cast<int>(std::lround(node.visual_half_width)), static_cast<int>(std::lround(node.visual_half_height))),
            0.0, 0.0, 360.0, color, 2, cv::LINE_AA);
        cv::circle(overlay, node.visual_center, 2, color, cv::FILLED, cv::LINE_AA);
        std::ostringstream label;
        label << node.row << ',' << node.column << ' ' << node.type << ' ' << to_string(node.state);
        if (node.current_marker) label << " current";
        cv::putText(overlay, label.str(), node.center + cv::Point2f(8.0F, -10.0F), cv::FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv::LINE_AA);
    }
    std::ostringstream refinement;
    refinement << to_string(result.refinement_mode) << " shift=" << result.selected_shift_column << ',' << result.selected_shift_row;
    cv::putText(overlay, refinement.str(), cv::Point(40, 70), cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    return overlay;
}

}

#include "blackflow_edge/maarin/recognition_bridge.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <nlohmann/json.hpp>

#include "Vision/Matcher.h"

namespace blackflow {
namespace {

cv::Rect clamp_roi(const cv::Rect& roi, const cv::Size& size) {
    return roi & cv::Rect(0, 0, size.width, size.height);
}

asst::Matcher::RawResult run_match(const cv::Mat& source, const cv::Mat& templ) {
    asst::MatcherConfig::Params params;
    params.templs.emplace_back(templ);
    params.templ_thres.emplace_back(0.0);
    params.methods.emplace_back(asst::MatchMethod::Ccoeff);
    auto raw = asst::Matcher::preproc_and_match(source, params);
    if (raw.empty()) throw std::runtime_error("Maa Matcher::preproc_and_match returned no result");
    return std::move(raw.front());
}

cv::Rect score_search_rect(
    const RecognitionScoreAtlas& atlas,
    const cv::Rect& requested_roi,
    const cv::Size& template_size) {
    if (atlas.source_roi.empty() || requested_roi.empty()) return {};
    const int atlas_right = atlas.source_roi.x + atlas.source_roi.width - template_size.width;
    const int atlas_bottom = atlas.source_roi.y + atlas.source_roi.height - template_size.height;
    const int request_right = requested_roi.x + requested_roi.width - template_size.width;
    const int request_bottom = requested_roi.y + requested_roi.height - template_size.height;
    const int left = std::max(atlas.source_roi.x, requested_roi.x);
    const int top = std::max(atlas.source_roi.y, requested_roi.y);
    const int right = std::min(atlas_right, request_right);
    const int bottom = std::min(atlas_bottom, request_bottom);
    if (right < left || bottom < top) return {};
    return {
        left - atlas.source_roi.x,
        top - atlas.source_roi.y,
        right - left + 1,
        bottom - top + 1
    };
}

}

bool RecognitionBridge::load(const std::filesystem::path& template_root, std::string& error) {
    try {
        const std::filesystem::path manifest_path = template_root / "manifest.json";
        if (!std::filesystem::is_regular_file(manifest_path)) {
            error = "Template manifest is missing: " + manifest_path.string();
            return false;
        }

        std::ifstream input(manifest_path, std::ios::binary);
        if (!input) {
            error = "Template manifest cannot be opened: " + manifest_path.string();
            return false;
        }
        nlohmann::json manifest;
        input >> manifest;
        if (manifest.value("schema_version", 0) != 1 || !manifest.contains("templates") || !manifest["templates"].is_array()) {
            error = "Unsupported template manifest schema: " + manifest_path.string();
            return false;
        }

        empty_template_ = {};
        current_marker_template_ = {};
        large_templates_.clear();
        for (const auto& entry : manifest["templates"]) {
            const std::string relative_file = entry.at("file").get<std::string>();
            const std::string node_type = entry.at("node_type").get<std::string>();
            TemplateSpec spec {
                std::filesystem::path(relative_file).filename().string(),
                node_type,
                template_root / std::filesystem::path(relative_file),
                0.8,
                true
            };
            if (node_type == "empty") {
                empty_template_ = std::move(spec);
            }
            else if (node_type == "current_marker") {
                spec.seed_anchor = false;
                current_marker_template_ = std::move(spec);
            }
            else {
                large_templates_.push_back(std::move(spec));
            }
        }

        if (empty_template_.path.empty()) {
            error = "Template manifest does not define an empty node template";
            return false;
        }
        if (current_marker_template_.path.empty()) {
            error = "Template manifest does not define a current marker template";
            return false;
        }
        if (large_templates_.empty()) {
            error = "Template manifest does not define any large node templates";
            return false;
        }

        std::vector<TemplateSpec> all { empty_template_, current_marker_template_ };
        all.insert(all.end(), large_templates_.begin(), large_templates_.end());
        templates_.clear();
        for (const auto& spec : all) {
            if (!std::filesystem::is_regular_file(spec.path)) {
                error = "Template is missing: " + spec.path.string();
                return false;
            }
            cv::Mat image = cv::imread(spec.path.string(), cv::IMREAD_COLOR);
            if (image.empty()) {
                error = "Template cannot be decoded: " + spec.path.string();
                return false;
            }
            templates_.emplace(spec.name, std::move(image));
        }
        return true;
    }
    catch (const std::exception& exception) {
        error = "Template manifest cannot be loaded: " + std::string(exception.what());
        return false;
    }
}

const cv::Mat& RecognitionBridge::image_for(const TemplateSpec& spec) const {
    const auto found = templates_.find(spec.name);
    if (found == templates_.end()) throw std::runtime_error("Template was not loaded: " + spec.name);
    return found->second;
}

const TemplateScoreMap* RecognitionBridge::score_map_for(
    const RecognitionScoreAtlas& atlas,
    const TemplateSpec& spec) const {
    const auto found = atlas.maps.find(spec.name);
    return found == atlas.maps.end() ? nullptr : &found->second;
}

RecognitionScoreAtlas RecognitionBridge::build_score_atlas(
    const cv::Mat& image,
    const cv::Rect& requested_roi) const {
    RecognitionScoreAtlas atlas;
    if (image.empty()) return atlas;
    atlas.source_roi = clamp_roi(requested_roi, image.size());
    if (atlas.source_roi.empty()) return atlas;

    std::vector<TemplateSpec> all { empty_template_, current_marker_template_ };
    all.insert(all.end(), large_templates_.begin(), large_templates_.end());
    for (const auto& spec : all) {
        const cv::Mat& templ = image_for(spec);
        if (atlas.source_roi.width < templ.cols || atlas.source_roi.height < templ.rows) continue;
        auto raw = run_match(image(atlas.source_roi), templ);
        if (raw.matched.empty()) continue;
        cv::Mat scores;
        if (raw.matched.type() == CV_32FC1) scores = std::move(raw.matched);
        else raw.matched.convertTo(scores, CV_32FC1);
        atlas.maps.emplace(spec.name, TemplateScoreMap { std::move(scores), templ.size() });
    }
    return atlas;
}

TemplateHit RecognitionBridge::query_best(
    const RecognitionScoreAtlas& atlas,
    const cv::Rect& requested_roi,
    const TemplateSpec& spec) const {
    TemplateHit hit;
    hit.template_name = spec.name;
    hit.node_type = spec.node_type;
    const TemplateScoreMap* map = score_map_for(atlas, spec);
    if (!map) return hit;
    const cv::Rect search = score_search_rect(atlas, requested_roi, map->template_size);
    if (search.empty()) return hit;

    double min_value = 0.0;
    double max_value = 0.0;
    cv::Point min_location;
    cv::Point max_location;
    cv::minMaxLoc(map->scores(search), &min_value, &max_value, &min_location, &max_location);
    const cv::Point top_left = max_location + search.tl() + atlas.source_roi.tl();
    hit.rect = cv::Rect(top_left, map->template_size);
    hit.score = max_value;
    return hit;
}

TemplateHit RecognitionBridge::query_best_near(
    const RecognitionScoreAtlas& atlas,
    const cv::Rect& requested_roi,
    const TemplateSpec& spec,
    cv::Point2f expected_center,
    double center_tolerance) const {
    TemplateHit hit;
    hit.template_name = spec.name;
    hit.node_type = spec.node_type;
    if (center_tolerance < 0.0) return hit;
    const TemplateScoreMap* map = score_map_for(atlas, spec);
    if (!map) return hit;
    const cv::Rect search = score_search_rect(atlas, requested_roi, map->template_size);
    if (search.empty()) return hit;

    const double tolerance_squared = center_tolerance * center_tolerance;
    double best_score = -std::numeric_limits<double>::infinity();
    cv::Point best_location;
    bool found = false;
    for (int y = search.y; y < search.y + search.height; ++y) {
        for (int x = search.x; x < search.x + search.width; ++x) {
            const cv::Point2f candidate_center(
                atlas.source_roi.x + x + map->template_size.width * 0.5F,
                atlas.source_roi.y + y + map->template_size.height * 0.5F);
            const cv::Point2f delta = candidate_center - expected_center;
            if (delta.dot(delta) > tolerance_squared) continue;
            const double score = map->scores.at<float>(y, x);
            if (!found || score > best_score) {
                found = true;
                best_score = score;
                best_location = { x, y };
            }
        }
    }
    if (!found) return hit;
    hit.rect = cv::Rect(atlas.source_roi.tl() + best_location, map->template_size);
    hit.score = best_score;
    return hit;
}

std::vector<TemplateHit> RecognitionBridge::query_multi(
    const RecognitionScoreAtlas& atlas,
    const cv::Rect& requested_roi,
    const TemplateSpec& spec,
    double threshold,
    int suppression_radius) const {
    std::vector<TemplateHit> hits;
    const TemplateScoreMap* map = score_map_for(atlas, spec);
    if (!map) return hits;
    const cv::Rect search = score_search_rect(atlas, requested_roi, map->template_size);
    if (search.empty()) return hits;
    cv::Mat scores = map->scores(search).clone();
    const int radius = suppression_radius > 0
        ? suppression_radius : std::max(map->template_size.width, map->template_size.height) / 2;

    while (true) {
        double min_value = 0.0;
        double max_value = 0.0;
        cv::Point min_location;
        cv::Point max_location;
        cv::minMaxLoc(scores, &min_value, &max_value, &min_location, &max_location);
        if (max_value < threshold) break;
        const cv::Point atlas_location = max_location + search.tl();
        hits.push_back({
            spec.name,
            spec.node_type,
            cv::Rect(atlas.source_roi.tl() + atlas_location, map->template_size),
            max_value
        });
        const cv::Rect suppress(
            std::max(0, max_location.x - radius),
            std::max(0, max_location.y - radius),
            std::min(scores.cols - std::max(0, max_location.x - radius), radius * 2 + 1),
            std::min(scores.rows - std::max(0, max_location.y - radius), radius * 2 + 1));
        scores(suppress).setTo(-1.0F);
    }
    return hits;
}

std::vector<TemplateHit> RecognitionBridge::match_multi(
    const cv::Mat& image,
    const cv::Rect& roi,
    const TemplateSpec& spec,
    double threshold,
    int suppression_radius) const {
    const RecognitionScoreAtlas atlas = build_score_atlas(image, roi);
    return query_multi(atlas, roi, spec, threshold, suppression_radius);
}

TemplateHit RecognitionBridge::match_best(
    const cv::Mat& image,
    const cv::Rect& roi,
    const TemplateSpec& spec) const {
    const RecognitionScoreAtlas atlas = build_score_atlas(image, roi);
    return query_best(atlas, roi, spec);
}

TemplateHit RecognitionBridge::match_best_near(
    const cv::Mat& image,
    const cv::Rect& roi,
    const TemplateSpec& spec,
    cv::Point2f expected_center,
    double center_tolerance) const {
    const RecognitionScoreAtlas atlas = build_score_atlas(image, roi);
    return query_best_near(atlas, roi, spec, expected_center, center_tolerance);
}

}

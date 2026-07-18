#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>
#include <opencv2/core.hpp>

namespace blackflow {

struct TemplateSpec {
    std::string name;
    std::string node_type;
    std::filesystem::path path;
    double threshold = 0.8;
    bool seed_anchor = true;
};

struct TemplateHit {
    std::string template_name;
    std::string node_type;
    cv::Rect rect;
    double score = 0.0;

    cv::Point2f center() const {
        return { rect.x + rect.width * 0.5F, rect.y + rect.height * 0.5F };
    }
};

struct TemplateScoreMap {
    cv::Mat scores;
    cv::Size template_size;
};

struct RecognitionScoreAtlas {
    cv::Rect source_roi;
    std::unordered_map<std::string, TemplateScoreMap> maps;
};

class RecognitionBridge {
public:
    bool load(const std::filesystem::path& template_root, std::string& error);
    const TemplateSpec& empty_template() const { return empty_template_; }
    const TemplateSpec& current_marker_template() const { return current_marker_template_; }
    const std::vector<TemplateSpec>& large_templates() const { return large_templates_; }

    RecognitionScoreAtlas build_score_atlas(const cv::Mat& image, const cv::Rect& roi) const;
    TemplateHit query_best(
        const RecognitionScoreAtlas& atlas,
        const cv::Rect& roi,
        const TemplateSpec& spec) const;
    TemplateHit query_best_near(
        const RecognitionScoreAtlas& atlas,
        const cv::Rect& roi,
        const TemplateSpec& spec,
        cv::Point2f expected_center,
        double center_tolerance) const;
    std::vector<TemplateHit> query_multi(
        const RecognitionScoreAtlas& atlas,
        const cv::Rect& roi,
        const TemplateSpec& spec,
        double threshold,
        int suppression_radius) const;

    std::vector<TemplateHit> match_multi(
        const cv::Mat& image,
        const cv::Rect& roi,
        const TemplateSpec& spec,
        double threshold,
        int suppression_radius) const;
    TemplateHit match_best(
        const cv::Mat& image,
        const cv::Rect& roi,
        const TemplateSpec& spec) const;
    TemplateHit match_best_near(
        const cv::Mat& image,
        const cv::Rect& roi,
        const TemplateSpec& spec,
        cv::Point2f expected_center,
        double center_tolerance) const;

private:
    const cv::Mat& image_for(const TemplateSpec& spec) const;
    const TemplateScoreMap* score_map_for(const RecognitionScoreAtlas& atlas, const TemplateSpec& spec) const;

    TemplateSpec empty_template_;
    TemplateSpec current_marker_template_;
    std::vector<TemplateSpec> large_templates_;
    std::unordered_map<std::string, cv::Mat> templates_;
};

}

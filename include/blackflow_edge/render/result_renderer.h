#pragma once

#include <opencv2/core.hpp>

#include "blackflow_edge/model/edge.h"
#include "blackflow_edge/model/node.h"

namespace blackflow {

struct RenderedRecognition {
    cv::Mat mask_bgra;
    cv::Mat composite_bgr;
};

class ResultRenderer {
public:
    RenderedRecognition render(
        const cv::Mat& normalized_bgr,
        const std::vector<Node>& nodes,
        const std::vector<Edge>& edges) const;
};

}

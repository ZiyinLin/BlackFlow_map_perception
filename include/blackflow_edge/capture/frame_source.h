#pragma once

#include <cstdint>
#include <string>
#include <opencv2/core.hpp>

namespace blackflow {

struct CapturedFrame {
    cv::Mat bgr;
    std::int64_t capture_us = 0;
    std::uint64_t sequence = 0;
    bool ok = false;
    std::string error;
};

class FrameSource {
public:
    virtual ~FrameSource() = default;
    virtual bool connect(std::string& error) = 0;
    virtual CapturedFrame capture() = 0;
    virtual std::string source_name() const = 0;
};

}

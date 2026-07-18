#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace blackflow {

struct LatencySummary {
    std::size_t count = 0;
    double minimum_us = 0.0;
    double p50_us = 0.0;
    double p90_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double maximum_us = 0.0;
    double mean_us = 0.0;
    double stddev_us = 0.0;
};

class LatencyRecorder {
public:
    void add(const std::string& stage, std::int64_t microseconds, bool success = true, std::string error = {});
    LatencySummary summarize(const std::string& stage) const;
    nlohmann::json summaries_json() const;
    void write_jsonl(const std::string& path) const;

private:
    struct Sample {
        std::uint64_t index = 0;
        std::string stage;
        std::int64_t microseconds = 0;
        bool success = true;
        std::string error;
    };
    std::vector<Sample> samples_;
    std::uint64_t next_index_ = 0;
};

}

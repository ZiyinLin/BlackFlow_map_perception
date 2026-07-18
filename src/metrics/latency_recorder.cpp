#include "blackflow_edge/metrics/latency_recorder.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <set>

namespace blackflow {
namespace {

double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const std::size_t rank = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(p * sorted.size())));
    return sorted[std::min(sorted.size() - 1, rank - 1)];
}

nlohmann::json summary_json(const LatencySummary& value, std::size_t failures) {
    return {
        { "count", value.count },
        { "failures", failures },
        { "min_us", value.minimum_us },
        { "p50_us", value.p50_us },
        { "p90_us", value.p90_us },
        { "p95_us", value.p95_us },
        { "p99_us", value.p99_us },
        { "max_us", value.maximum_us },
        { "mean_us", value.mean_us },
        { "stddev_us", value.stddev_us }
    };
}

}

void LatencyRecorder::add(const std::string& stage, std::int64_t microseconds, bool success, std::string error) {
    samples_.push_back({ next_index_++, stage, microseconds, success, std::move(error) });
}

LatencySummary LatencyRecorder::summarize(const std::string& stage) const {
    std::vector<double> values;
    for (const auto& sample : samples_) {
        if (sample.stage == stage && sample.success) values.push_back(static_cast<double>(sample.microseconds));
    }
    std::sort(values.begin(), values.end());
    LatencySummary summary;
    summary.count = values.size();
    if (values.empty()) return summary;
    summary.minimum_us = values.front();
    summary.maximum_us = values.back();
    summary.p50_us = percentile(values, 0.50);
    summary.p90_us = percentile(values, 0.90);
    summary.p95_us = percentile(values, 0.95);
    summary.p99_us = percentile(values, 0.99);
    summary.mean_us = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    double variance = 0.0;
    for (double value : values) variance += (value - summary.mean_us) * (value - summary.mean_us);
    summary.stddev_us = std::sqrt(variance / values.size());
    return summary;
}

nlohmann::json LatencyRecorder::summaries_json() const {
    std::set<std::string> stages;
    for (const auto& sample : samples_) stages.insert(sample.stage);
    nlohmann::json result = nlohmann::json::object();
    for (const auto& stage : stages) {
        std::size_t failures = 0;
        for (const auto& sample : samples_) if (sample.stage == stage && !sample.success) ++failures;
        result[stage] = summary_json(summarize(stage), failures);
    }
    return result;
}

void LatencyRecorder::write_jsonl(const std::string& path) const {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot create latency JSONL: " + path);
    for (const auto& sample : samples_) {
        output << nlohmann::json {
            { "index", sample.index },
            { "stage", sample.stage },
            { "microseconds", sample.microseconds },
            { "success", sample.success },
            { "error", sample.error }
        }.dump() << '\n';
    }
}

}


#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "blackflow_edge/capture/frame_normalizer.h"
#include "blackflow_edge/model/node.h"
#include "blackflow_edge/nodes/node_detector.h"
#include "blackflow_edge/vision/edge_detector.h"

namespace fs = std::filesystem;
using namespace blackflow;

namespace {

struct Arguments {
    fs::path model_manifest = "resources/blackflow/models/corridor_net.runtime.json";
    fs::path predictions;
    fs::path output = "build/parity/report.json";
};

std::string next_value(int& index, int argc, char** argv, const std::string& key) {
    if (index + 1 >= argc) throw std::runtime_error("Missing value for " + key);
    return argv[++index];
}

Arguments parse_arguments(int argc, char** argv) {
    Arguments args;
    for (int index = 1; index < argc; ++index) {
        const std::string key = argv[index];
        if (key == "--model-manifest") args.model_manifest = fs::path(next_value(index, argc, argv, key));
        else if (key == "--predictions") args.predictions = fs::path(next_value(index, argc, argv, key));
        else if (key == "--output") args.output = fs::path(next_value(index, argc, argv, key));
        else throw std::runtime_error("Unknown argument: " + key);
    }
    if (args.predictions.empty()) throw std::runtime_error("--predictions is required");
    return args;
}

fs::path utf8_path(const std::string& value) {
    return fs::path(std::u8string(value.begin(), value.end()));
}

nlohmann::json read_json(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open JSON: " + path.string());
    nlohmann::json value;
    input >> value;
    return value;
}

cv::Mat read_image(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open image: " + path.string());
    std::vector<std::uint8_t> bytes(
        (std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    cv::Mat image = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("Cannot decode image: " + path.string());
    return image;
}

std::pair<int, int> floor_grid(const std::string& floor) {
    if (floor == "I") return { 3, 5 };
    if (floor == "II") return { 4, 5 };
    if (floor == "III") return { 5, 7 };
    if (floor == "IV") return { 5, 8 };
    if (floor == "V") return { 5, 10 };
    throw std::runtime_error("Unknown floor label: " + floor);
}

std::string edge_key(int row_a, int column_a, int row_b, int column_b) {
    return "r" + std::to_string(row_a) + "c" + std::to_string(column_a) +
        "__r" + std::to_string(row_b) + "c" + std::to_string(column_b);
}

struct DeltaStats {
    double max_logit = 0.0;
    double sum_logit = 0.0;
    double max_prob = 0.0;
    double sum_prob = 0.0;
    std::size_t count = 0;

    void add(double delta_logit, double delta_prob) {
        max_logit = std::max(max_logit, delta_logit);
        max_prob = std::max(max_prob, delta_prob);
        sum_logit += delta_logit;
        sum_prob += delta_prob;
        ++count;
    }

    nlohmann::json to_json() const {
        return {
            { "edges", count },
            { "max_abs_delta_logit", max_logit },
            { "mean_abs_delta_logit", count ? sum_logit / static_cast<double>(count) : 0.0 },
            { "max_abs_delta_probability", max_prob },
            { "mean_abs_delta_probability", count ? sum_prob / static_cast<double>(count) : 0.0 }
        };
    }
};

}

int main(int argc, char** argv) {
    try {
        const Arguments args = parse_arguments(argc, argv);
        const nlohmann::json predictions = read_json(args.predictions);
        if (!predictions.contains("cases") || !predictions["cases"].is_array()) {
            throw std::runtime_error("Predictions file does not contain cases");
        }

        EdgeDetector detector;
        std::string error;
        if (!detector.load(args.model_manifest, error)) throw std::runtime_error(error);
        const nlohmann::json manifest = read_json(args.model_manifest);
        const double probability_threshold = manifest.at("decision").at("probability_threshold").get<double>();

        DeltaStats overall;
        nlohmann::json case_reports = nlohmann::json::array();
        nlohmann::json flips = nlohmann::json::array();
        std::size_t missing_edges = 0;

        for (const auto& item : predictions["cases"]) {
            const std::string floor = item.at("floor").get<std::string>();
            const auto [rows, columns] = floor_grid(floor);
            const fs::path source_path = utf8_path(item.at("source_path").get<std::string>());
            const cv::Mat raw_image = read_image(source_path);
            const FrameNormalizer normalizer;
            cv::Mat image;
            FrameNormalizationInfo normalization;
            std::string normalize_error;
            if (!normalizer.normalize(raw_image, image, normalization, normalize_error)) {
                throw std::runtime_error("Normalization failed for floor " + floor + ": " + normalize_error);
            }

            const auto grid = NodeDetector::fixed_grid(rows, columns);
            if (!grid) throw std::runtime_error("No fixed grid for floor " + floor);

            std::vector<Node> nodes;
            nodes.reserve(grid->centers.size());
            for (int row = 0; row < rows; ++row) {
                for (int column = 0; column < columns; ++column) {
                    Node node;
                    node.id = row * columns + column;
                    node.row = row;
                    node.column = column;
                    node.center = grid->centers[static_cast<std::size_t>(node.id)];
                    node.exists = true;
                    node.existence_confidence = 1.0;
                    node.existence_source = "parity_fixture";
                    node.kind = NodeKind::Small;
                    node.type = "empty";
                    nodes.push_back(node);
                }
            }

            const EdgeDetectionResult result = detector.detect({ image }, nodes, rows, columns);
            if (!result.error.empty()) throw std::runtime_error(result.error);

            std::map<std::string, const Edge*> cpp_edges;
            for (const Edge& edge : result.edges) {
                const Node& a = nodes[static_cast<std::size_t>(edge.node_a)];
                const Node& b = nodes[static_cast<std::size_t>(edge.node_b)];
                cpp_edges.emplace(edge_key(a.row, a.column, b.row, b.column), &edge);
            }

            DeltaStats stats;
            for (const auto& py_edge : item.at("edges")) {
                const int row_a = py_edge.at("a").at("row").get<int>();
                const int column_a = py_edge.at("a").at("column").get<int>();
                const int row_b = py_edge.at("b").at("row").get<int>();
                const int column_b = py_edge.at("b").at("column").get<int>();
                const std::string key = edge_key(row_a, column_a, row_b, column_b);
                const auto found = cpp_edges.find(key);
                if (found == cpp_edges.end()) {
                    ++missing_edges;
                    continue;
                }
                const Edge& cpp_edge = *found->second;
                const double py_logit = py_edge.at("raw_logit").get<double>();
                const double py_prob = py_edge.at("calibrated_probability").get<double>();
                const bool py_connected = py_edge.at("connected").get<bool>();
                const double delta_logit = std::abs(py_logit - cpp_edge.raw_logit);
                const double delta_prob = std::abs(py_prob - cpp_edge.calibrated_probability);
                stats.add(delta_logit, delta_prob);
                overall.add(delta_logit, delta_prob);
                if (py_connected != cpp_edge.cnn_connected) {
                    flips.push_back({
                        { "floor", floor },
                        { "edge_id", key },
                        { "python", { { "raw_logit", py_logit }, { "probability", py_prob }, { "connected", py_connected } } },
                        { "cpp", {
                            { "raw_logit", cpp_edge.raw_logit },
                            { "probability", cpp_edge.calibrated_probability },
                            { "connected", cpp_edge.cnn_connected }
                        } }
                    });
                }
            }

            nlohmann::json case_report = stats.to_json();
            case_report["floor"] = floor;
            case_report["python_candidate_edges"] = item.at("edges").size();
            case_reports.push_back(std::move(case_report));
        }

        const nlohmann::json report = {
            { "schema_version", 1 },
            { "predictions", args.predictions.generic_string() },
            { "model_manifest", args.model_manifest.generic_string() },
            { "probability_threshold", probability_threshold },
            { "overall", overall.to_json() },
            { "cases", case_reports },
            { "decision_flips", flips },
            { "decision_flip_count", flips.size() },
            { "python_edges_without_cpp_match", missing_edges }
        };
        fs::create_directories(fs::absolute(args.output).parent_path());
        std::ofstream output(args.output, std::ios::binary);
        if (!output) throw std::runtime_error("Cannot create report: " + args.output.string());
        output << report.dump(2);

        std::cout << "edges compared: " << overall.count << "\n";
        std::cout << "max |delta logit|: " << overall.max_logit << "\n";
        std::cout << "mean |delta logit|: " << (overall.count ? overall.sum_logit / static_cast<double>(overall.count) : 0.0) << "\n";
        std::cout << "max |delta probability|: " << overall.max_prob << "\n";
        std::cout << "mean |delta probability|: " << (overall.count ? overall.sum_prob / static_cast<double>(overall.count) : 0.0) << "\n";
        std::cout << "decision flips: " << flips.size() << "\n";
        std::cout << "unmatched python edges: " << missing_edges << "\n";
        std::cout << "report: " << args.output.generic_string() << "\n";
        return flips.empty() && missing_edges == 0 ? 0 : 2;
    }
    catch (const std::exception& exception) {
        std::cerr << "corridor_parity_cli error: " << exception.what() << '\n';
        return 1;
    }
}

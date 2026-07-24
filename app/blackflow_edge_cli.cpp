#include <Windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "blackflow_edge/capture/frame_normalizer.h"
#include "blackflow_edge/capture/maa_frame_source.h"
#include "blackflow_edge/maarin/recognition_bridge.h"
#include "blackflow_edge/metrics/latency_recorder.h"
#include "blackflow_edge/model/run_manifest_writer.h"
#include "blackflow_edge/nodes/node_detector.h"
#include "blackflow_edge/vision/edge_detector.h"

namespace fs = std::filesystem;
using namespace blackflow;

namespace {

enum class LogLevel { Error = 0, Warn = 1, Info = 2, Debug = 3, Trace = 4 };
enum class Retention { Minimal, Standard, Endpoints, Diagnostic, Full };

struct FloorProfile {
    int floor = 5;
    int rows = 5;
    int columns = 10;
};

FloorProfile floor_profile(int floor) {
    switch (floor) {
    case 1: return { 1, 3, 5 };
    case 2: return { 2, 4, 5 };
    case 3: return { 3, 5, 7 };
    case 4: return { 4, 5, 8 };
    case 5: return { 5, 5, 10 };
    default: throw std::runtime_error("floor must be an integer from 1 to 5");
    }
}

struct Arguments {
    fs::path project_root;
    fs::path config_path;
    fs::path output_root;
    std::optional<int> runs;
    std::optional<int> floor;
    std::optional<int> rows;
    std::optional<int> columns;
    std::optional<std::string> retention;
    std::optional<std::string> log_level;
    std::optional<std::string> connection_mode;
    std::optional<fs::path> maa_resource_root;
    std::optional<fs::path> adb_path;
    std::optional<std::string> address;
    std::optional<std::string> connection_config;
};

std::string next_value(int& index, int argc, char** argv, const std::string& key) {
    if (index + 1 >= argc) throw std::runtime_error("Missing value for " + key);
    return argv[++index];
}

fs::path executable_path() {
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) throw std::runtime_error("GetModuleFileNameW failed");
    buffer.resize(length);
    return fs::path(buffer);
}

fs::path infer_project_root() {
    const fs::path exe_dir = executable_path().parent_path();
    for (const fs::path& candidate : { exe_dir, exe_dir.parent_path(), exe_dir.parent_path().parent_path() }) {
        if (fs::is_regular_file(candidate / "config" / "tester.default.json")) return candidate;
    }
    return exe_dir;
}

Arguments parse_arguments(int argc, char** argv) {
    Arguments args;
    for (int index = 1; index < argc; ++index) {
        const std::string key = argv[index];
        if (key == "--project-root") args.project_root = fs::path(next_value(index, argc, argv, key));
        else if (key == "--config") args.config_path = fs::path(next_value(index, argc, argv, key));
        else if (key == "--output-root") args.output_root = fs::path(next_value(index, argc, argv, key));
        else if (key == "--runs") args.runs = std::stoi(next_value(index, argc, argv, key));
        else if (key == "--floor") args.floor = std::stoi(next_value(index, argc, argv, key));
        else if (key == "--rows") args.rows = std::stoi(next_value(index, argc, argv, key));
        else if (key == "--columns") args.columns = std::stoi(next_value(index, argc, argv, key));
        else if (key == "--retain") args.retention = next_value(index, argc, argv, key);
        else if (key == "--log-level") args.log_level = next_value(index, argc, argv, key);
        else if (key == "--connection-mode") args.connection_mode = next_value(index, argc, argv, key);
        else if (key == "--maa-resource-root") args.maa_resource_root = fs::path(next_value(index, argc, argv, key));
        else if (key == "--adb-path") args.adb_path = fs::path(next_value(index, argc, argv, key));
        else if (key == "--address") args.address = next_value(index, argc, argv, key);
        else if (key == "--connection-config") args.connection_config = next_value(index, argc, argv, key);
        else throw std::runtime_error("Unknown argument: " + key);
    }
    if (args.project_root.empty()) args.project_root = infer_project_root();
    args.project_root = fs::absolute(args.project_root);
    if (!fs::is_directory(args.project_root)) throw std::runtime_error("Project root does not exist: " + args.project_root.string());
    if (args.config_path.empty()) args.config_path = args.project_root / "config" / "tester.default.json";
    else if (args.config_path.is_relative()) args.config_path = args.project_root / args.config_path;
    args.config_path = fs::absolute(args.config_path);
    if (!fs::is_regular_file(args.config_path)) throw std::runtime_error("Tester config does not exist: " + args.config_path.string());
    return args;
}

nlohmann::json read_json(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open JSON: " + path.string());
    nlohmann::json value;
    input >> value;
    return value;
}

void write_json(const fs::path& path, const nlohmann::json& value) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("Cannot create JSON: " + path.string());
    output << value.dump(2);
}

void append_jsonl(const fs::path& path, const nlohmann::json& value) {
    std::ofstream output(path, std::ios::binary | std::ios::app);
    if (!output) throw std::runtime_error("Cannot append JSONL: " + path.string());
    output << value.dump() << '\n';
}

std::string make_run_id() {
    SYSTEMTIME time {};
    GetLocalTime(&time);
    char buffer[96] {};
    std::snprintf(buffer, sizeof(buffer), "%04u%02u%02u_%02u%02u%02u_%03u_%lu",
        time.wYear, time.wMonth, time.wDay, time.wHour, time.wMinute, time.wSecond,
        time.wMilliseconds, GetCurrentProcessId());
    return buffer;
}

std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

std::string redact_absolute_paths(const std::string& value) {
    static const std::regex absolute_path(R"([A-Za-z]:\\[^\s\"']+)");
    return std::regex_replace(value, absolute_path, "<path>");
}

LogLevel parse_log_level(const std::string& text) {
    const std::string value = lower_copy(text);
    if (value == "error") return LogLevel::Error;
    if (value == "warn") return LogLevel::Warn;
    if (value == "info") return LogLevel::Info;
    if (value == "debug") return LogLevel::Debug;
    if (value == "trace") return LogLevel::Trace;
    throw std::runtime_error("log_level must be error, warn, info, debug or trace");
}

const char* to_string(LogLevel value) {
    switch (value) {
    case LogLevel::Error: return "error";
    case LogLevel::Warn: return "warn";
    case LogLevel::Info: return "info";
    case LogLevel::Debug: return "debug";
    default: return "trace";
    }
}

Retention parse_retention(const std::string& text) {
    const std::string value = lower_copy(text);
    if (value == "minimal") return Retention::Minimal;
    if (value == "standard") return Retention::Standard;
    if (value == "endpoints") return Retention::Endpoints;
    if (value == "diagnostic") return Retention::Diagnostic;
    if (value == "full") return Retention::Full;
    throw std::runtime_error("retention must be minimal, standard, endpoints, diagnostic or full");
}

const char* to_string(Retention value) {
    switch (value) {
    case Retention::Minimal: return "minimal";
    case Retention::Standard: return "standard";
    case Retention::Endpoints: return "endpoints";
    case Retention::Diagnostic: return "diagnostic";
    default: return "full";
    }
}

class Logger {
public:
    Logger(fs::path path, LogLevel threshold)
        : output_(std::move(path), std::ios::binary), threshold_(threshold) {
        if (!output_) throw std::runtime_error("Cannot create run log");
    }

    void write(LogLevel level, const std::string& message) {
        if (static_cast<int>(level) > static_cast<int>(threshold_)) return;
        SYSTEMTIME time {};
        GetLocalTime(&time);
        char timestamp[32] {};
        std::snprintf(timestamp, sizeof(timestamp), "%02u:%02u:%02u.%03u", time.wHour, time.wMinute, time.wSecond, time.wMilliseconds);
        const std::string line = std::string(timestamp) + " [" + to_string(level) + "] " + redact_absolute_paths(message);
        output_ << line << '\n';
        output_.flush();
        std::cout << line << '\n';
    }

private:
    std::ofstream output_;
    LogLevel threshold_;
};

fs::path resolve_path(const fs::path& root, const fs::path& configured) {
    if (configured.empty()) return {};
    return fs::absolute(configured.is_absolute() ? configured : root / configured);
}

NodeDetectorConfig node_config_from(const nlohmann::json& json) {
    NodeDetectorConfig config;
    const auto roi = json.at("map_roi");
    config.map_roi = cv::Rect(roi[0].get<int>(), roi[1].get<int>(), roi[2].get<int>(), roi[3].get<int>());
    config.grid.spacing_min = json.at("spacing_min").get<double>();
    config.grid.spacing_max = json.at("spacing_max").get<double>();
    config.grid.spacing_step = json.at("spacing_step").get<double>();
    config.grid.spacing_hint = json.at("spacing_hint").get<double>();
    config.seed_empty_threshold = json.at("seed_empty_threshold").get<double>();
    config.cell_empty_threshold = json.at("cell_empty_threshold").get<double>();
    config.large_type_threshold = json.at("large_type_threshold").get<double>();
    config.large_center_tolerance = json.at("large_center_tolerance").get<double>();
    config.cell_roi_size = json.at("cell_roi_size").get<int>();
    config.large_roi_offset_x = json.at("large_roi_offset_x").get<int>();
    config.large_roi_offset_y = json.at("large_roi_offset_y").get<int>();
    config.large_roi_width = json.at("large_roi_width").get<int>();
    config.large_roi_height = json.at("large_roi_height").get<int>();
    config.bright_delta_threshold = json.at("bright_delta_threshold").get<double>();
    config.current_marker_threshold = json.value("current_marker_threshold", 0.60);
    config.current_marker_grid_tolerance = json.value("current_marker_grid_tolerance", 58.0);
    config.minimum_anchor_count = json.at("minimum_anchor_count").get<std::size_t>();
    config.maximum_grid_residual = json.at("maximum_grid_residual").get<double>();
    config.refinement_mode = GridRefinementMode::GuardRing;
    config.guard_ring_shift_radius = json.at("guard_ring_shift_radius").get<int>();
    config.guard_ring_outside_weight = json.at("guard_ring_outside_weight").get<double>();
    config.guard_ring_min_score_gain = json.at("guard_ring_min_score_gain").get<double>();
    config.guard_ring_minimum_anchor_count = json.at("guard_ring_minimum_anchor_count").get<std::size_t>();
    config.refinement_mode = GridRefinementMode::FixedGrid;
    config.fixed_grid_translation_limit = json.value("fixed_grid_translation_limit", 4);
    config.empty_multi_suppression_radius = json.value("empty_multi_suppression_radius", 12);
    config.fixed_grid_hit_tolerance = json.value("fixed_grid_hit_tolerance", 25.0);
    config.ocr_column_width = json.value("ocr_column_width", 77);
    config.ocr_row_center_offset_y = json.value("ocr_row_center_offset_y", 29);
    config.ocr_row_height = json.value("ocr_row_height", 40);
    config.ocr_grid_tolerance = json.value("ocr_grid_tolerance", 25.0);
    config.ocr_merge_max_gap = json.value("ocr_merge_max_gap", 16);
    config.ocr_merge_min_vertical_overlap = json.value("ocr_merge_min_vertical_overlap", 0.50);
    config.ocr_merge_max_center_y_delta = json.value("ocr_merge_max_center_y_delta", 8.0);
    config.ocr_similarity_threshold = json.value("ocr_similarity_threshold", 0.72);
    config.ocr_similarity_margin = json.value("ocr_similarity_margin", 0.12);
    config.ocr_short_exact_length = json.value("ocr_short_exact_length", 2);
    return config;
}

nlohmann::json template_manifest(const fs::path& template_root) {
    nlohmann::json result = nlohmann::json::array();
    for (const auto& entry : fs::recursive_directory_iterator(template_root)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".png") continue;
        result.push_back({
            { "file", fs::relative(entry.path(), template_root).generic_string() },
            { "size", entry.file_size() },
            { "sha256", RunManifestWriter::sha256(entry.path()) }
        });
    }
    return result;
}

nlohmann::json node_counts(const NodeDetectionResult& result) {
    int small = 0;
    int large = 0;
    int unknown = 0;
    int bright = 0;
    int dim = 0;
    int existing = 0;
    int absent = 0;
    int unclassified = 0;
    for (const auto& node : result.nodes) {
        if (node.kind == NodeKind::Small) ++small;
        else if (node.kind == NodeKind::Large) ++large;
        else ++unknown;
        if (node.state == VisualState::Bright) ++bright;
        else if (node.state == VisualState::Dim) ++dim;
        if (node.exists) ++existing;
        else ++absent;
        if (node.exists && node.type == "unclassified") ++unclassified;
    }
    return {
        { "total", result.nodes.size() }, { "small", small }, { "large", large },
        { "unknown", unknown }, { "existing", existing }, { "absent", absent },
        { "unclassified", unclassified }, { "bright", bright }, { "dim", dim },
        { "current_marker_node_id", result.current_marker_node_id },
        { "current_marker_score", result.current_marker_score }
    };
}

nlohmann::json edge_counts(const EdgeDetectionResult& result) {
    int connected = 0;
    for (const auto& edge : result.edges) if (edge.connected) ++connected;
    return {
        { "candidates", result.edges.size() }, { "connected", connected },
        { "existing_nodes", result.existing_node_count },
        { "edge_inferred_nodes", result.inferred_existing_node_ids },
        { "components_before_constraint", result.connected_components_before_constraint },
        { "components_after_constraint", result.connected_components_after_constraint },
        { "connectivity_constraint_applied", result.connectivity_constraint_applied },
        { "graph_connected", result.graph_connected }
    };
}

bool save_standard(Retention retention) {
    return retention != Retention::Minimal;
}

bool save_all_normalized_frames(Retention retention, int index, int run_count) {
    if (retention == Retention::Diagnostic || retention == Retention::Full) return true;
    return retention == Retention::Endpoints && (index == 0 || index == run_count - 1);
}

bool save_raw_frames(Retention retention) {
    return retention == Retention::Full;
}

bool include_edge_paths(Retention retention) {
    return retention == Retention::Diagnostic || retention == Retention::Full;
}

nlohmann::json normalization_json(const std::vector<FrameNormalizationInfo>& values) {
    nlohmann::json result = nlohmann::json::array();
    for (const auto& info : values) {
        result.push_back({
            { "source", { info.source_width, info.source_height } },
            { "logical", { info.normalized_width, info.normalized_height } },
            { "scale", { info.scale_x, info.scale_y } },
            { "interpolation", info.interpolation }
        });
    }
    return result;
}

} // namespace

int main(int argc, char** argv) {
    fs::path batch_dir;
    nlohmann::json manifest;
    std::unique_ptr<Logger> logger;
    try {
        const Arguments args = parse_arguments(argc, argv);
        const nlohmann::json tester = read_json(args.config_path);
        if (tester.value("schema_version", 0) != 1) throw std::runtime_error("Unsupported tester config schema");

        const int run_count = args.runs.value_or(tester.value("run_count", 1));
        const int selected_floor = args.floor.value_or(tester.value("default_floor", 5));
        const FloorProfile selected_profile = floor_profile(selected_floor);
        const bool has_manual_rows = args.rows.has_value();
        const bool has_manual_columns = args.columns.has_value();
        if (has_manual_rows != has_manual_columns) {
            throw std::runtime_error("--rows and --columns must be provided together");
        }
        const bool manual_grid = has_manual_rows && has_manual_columns;
        const int rows = manual_grid ? *args.rows : selected_profile.rows;
        const int columns = manual_grid ? *args.columns : selected_profile.columns;
        const int frames_per_run = tester.value("frames_per_run", 1);
        const int max_attempts_per_run = tester.value("max_attempts_per_run", 2);
        const int cadence_ms = tester.value("cadence_ms", 40);
        if (run_count <= 0 || rows <= 0 || columns <= 0 || cadence_ms < 0) {
            throw std::runtime_error("Run and grid counts must be positive; cadence must be non-negative");
        }
        if (frames_per_run <= 0) throw std::runtime_error("frames_per_run must be positive");
        if (max_attempts_per_run <= 0) throw std::runtime_error("max_attempts_per_run must be positive");

        const Retention retention = parse_retention(args.retention.value_or(tester.value("retention", std::string("standard"))));
        const LogLevel log_level = parse_log_level(args.log_level.value_or(tester.value("log_level", std::string("info"))));
        const fs::path output_root = args.output_root.empty()
            ? resolve_path(args.project_root, fs::path(tester.value("output_root", std::string("runs"))))
            : resolve_path(args.project_root, args.output_root);
        const fs::path template_root = resolve_path(args.project_root, fs::path(tester.value("template_root", std::string("resources/blackflow/templates_1"))));
        const fs::path vision_config_path = resolve_path(args.project_root, fs::path(tester.value("vision_config", std::string("config/edge.default.json"))));
        const fs::path model_manifest_path = resolve_path(args.project_root, fs::path(tester.value("model_manifest", std::string("resources/blackflow/models/corridor_net.runtime.json"))));
        if (!fs::is_directory(template_root)) throw std::runtime_error("Template root does not exist: " + template_root.string());
        if (!fs::is_regular_file(vision_config_path)) throw std::runtime_error("Vision config does not exist: " + vision_config_path.string());
        if (!fs::is_regular_file(model_manifest_path)) throw std::runtime_error("CorridorNet runtime manifest does not exist: " + model_manifest_path.string());

        const std::string batch_id = make_run_id();
        batch_dir = output_root / batch_id;
        fs::create_directories(batch_dir / "sessions");
        logger = std::make_unique<Logger>(batch_dir / "run.log", log_level);
        logger->write(LogLevel::Info, "BlackFlow map perception batch started");
        logger->write(LogLevel::Info, "floor=" + std::to_string(selected_floor) + ", grid=" + std::to_string(rows) + "x" + std::to_string(columns) + ", runs=" + std::to_string(run_count) + ", frames_per_run=" + std::to_string(frames_per_run) + ", max_attempts_per_run=" + std::to_string(max_attempts_per_run) + ", retention=" + to_string(retention));

        const nlohmann::json vision_json = read_json(vision_config_path);
        const NodeDetectorConfig node_config = node_config_from(vision_json);
        const auto connection_json = tester.at("connection");

        MaaConnectionOptions connection;
        connection.resource_root = resolve_path(args.project_root,
            args.maa_resource_root.value_or(fs::path(connection_json.value("maa_resource_root", std::string("runtime")))));
        connection.mode = args.connection_mode.value_or(connection_json.value("mode", std::string("auto")));
        const fs::path configured_adb = args.adb_path.value_or(fs::path(connection_json.value("adb_path", std::string())));
        connection.adb_path = configured_adb.empty() ? fs::path() : resolve_path(args.project_root, configured_adb);
        connection.address = args.address.value_or(connection_json.value("address", std::string()));
        connection.connection_config = args.connection_config.value_or(connection_json.value("connection_config", std::string("General")));
        connection.required_screencap_method = connection_json.value("required_screencap_method", std::string());
        connection.encoded_image_buffer_bytes = connection_json.value("encoded_image_buffer_bytes", 67108864ULL);

        manifest = {
            { "schema_version", 4 },
            { "batch_id", batch_id },
            { "status", "running" },
            { "tester_version", "BlackFlow_map_perception_MVP_v2_floor_selector" },
            { "run_count_requested", run_count },
            { "frames_per_run", frames_per_run },
            { "max_attempts_per_run", max_attempts_per_run },
            { "cadence_ms", cadence_ms },
            { "retention", to_string(retention) },
            { "log_level", to_string(log_level) },
            { "floor_selected", selected_floor },
            { "grid_source", manual_grid ? "manual_override" : "floor_profile" },
            { "grid_requested", { { "rows", rows }, { "columns", columns } } },
            { "connection", {
                { "mode", connection.mode },
                { "connection_config", connection.connection_config },
                { "required_screencap_method", connection.required_screencap_method.empty() ? "auto" : connection.required_screencap_method }
            } },
            { "config_hashes", {
                { "tester", RunManifestWriter::sha256(args.config_path) },
                { "vision", RunManifestWriter::sha256(vision_config_path) },
                { "corridor_net_runtime", RunManifestWriter::sha256(model_manifest_path) },
                { "corridor_net_onnx", RunManifestWriter::sha256(model_manifest_path.parent_path() / "corridor_net.onnx") }
            } },
            { "templates", template_manifest(template_root) },
            { "privacy", {
                { "absolute_paths_recorded", false },
                { "adb_address_recorded", false },
                { "raw_maa_callbacks_recorded", false }
            } }
        };
        write_json(batch_dir / "manifest.json", manifest);

        RecognitionBridge bridge;
        std::string error;
        if (!bridge.load(template_root, error)) throw std::runtime_error(error);
        NodeDetector node_detector(bridge, node_config);
        EdgeDetector edge_detector;
        if (!edge_detector.load(model_manifest_path, error)) throw std::runtime_error(error);
        FrameNormalizer normalizer(
            tester.at("normalization").value("width", 1280),
            tester.at("normalization").value("height", 720),
            tester.at("normalization").value("aspect_tolerance", 0.0025));
        LatencyRecorder latency;

        MaaFrameSource source(std::move(connection));
        const auto connect_start = std::chrono::steady_clock::now();
        const bool connected = source.connect(error);
        const auto connect_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - connect_start).count();
        latency.add("connect", connect_us, connected, redact_absolute_paths(error));
        if (!connected) throw std::runtime_error(error);
        logger->write(LogLevel::Info, "MAA connected with " + source.connection_config() + ", screencap=" + source.selected_method());

        manifest["capture_source"] = {
            { "name", source.source_name() },
            { "connection_config", source.connection_config() },
            { "mumu_auto_discovery", source.uses_mumu_discovery() },
            { "selected_screencap_method", source.selected_method() },
            { "calibrated_size", { source.frame_size().width, source.frame_size().height } },
            { "frame_retrieval", "direct_bgr_after_encoded_calibration" },
            { "encoded_fallback_buffer_bytes", connection_json.value("encoded_image_buffer_bytes", 67108864ULL) }
        };
        write_json(batch_dir / "manifest.json", manifest);

        nlohmann::json session_summaries = nlohmann::json::array();
        FrameNormalizationInfo first_normalization;
        bool have_normalization = false;
        int completed_runs = 0;
        int failed_runs = 0;
        std::vector<cv::Mat> capture_buffers(static_cast<std::size_t>(frames_per_run));

        for (int run_index = 0; run_index < run_count; ++run_index) {
            const auto end_to_end_start = std::chrono::steady_clock::now();
            std::ostringstream session_name_stream;
            session_name_stream << "session_" << std::setw(3) << std::setfill('0') << run_index;
            const std::string session_name = session_name_stream.str();
            const fs::path session_dir = batch_dir / "sessions" / session_name;
            fs::create_directories(session_dir);
            logger->write(LogLevel::Info, "Starting " + session_name);

            int attempt_count = 0;
            int retry_count = 0;
            try {
                std::vector<cv::Mat> raw_frames;
                std::vector<cv::Mat> frames;
                std::vector<FrameNormalizationInfo> normalization_info;
                NodeDetectionResult node_result;
                EdgeDetectionResult edge_result;
                std::int64_t perception_us = 0;
                bool attempt_succeeded = false;
                std::string last_attempt_error;

                for (int attempt = 1; attempt <= max_attempts_per_run; ++attempt) {
                    attempt_count = attempt;
                    retry_count = attempt - 1;
                    raw_frames.clear();
                    frames.clear();
                    normalization_info.clear();
                    node_result = NodeDetectionResult {};
                    edge_result = EdgeDetectionResult {};
                    if (save_raw_frames(retention)) raw_frames.reserve(static_cast<std::size_t>(frames_per_run));
                    frames.reserve(static_cast<std::size_t>(frames_per_run));
                    normalization_info.reserve(static_cast<std::size_t>(frames_per_run));

                    try {
                        for (int frame_index = 0; frame_index < frames_per_run; ++frame_index) {
                            cv::Mat& captured_storage = capture_buffers[static_cast<std::size_t>(frame_index)];
                            CapturedFrame captured = source.capture_into(captured_storage);
                            latency.add("capture", captured.capture_us, captured.ok, redact_absolute_paths(captured.error));
                            if (!captured.ok) throw std::runtime_error("Capture failed in " + session_name + ": " + captured.error);

                            cv::Mat normalized;
                            FrameNormalizationInfo info;
                            const auto normalize_start = std::chrono::steady_clock::now();
                            const bool normalized_ok = normalizer.normalize(captured_storage, normalized, info, error);
                            latency.add("normalize", std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - normalize_start).count(), normalized_ok, redact_absolute_paths(error));
                            if (!normalized_ok) throw std::runtime_error("Normalization failed in " + session_name + ": " + error);
                            if (!have_normalization) {
                                first_normalization = info;
                                have_normalization = true;
                            }

                            if (save_raw_frames(retention)) raw_frames.push_back(captured_storage);
                            if (normalized.data == captured_storage.data) frames.push_back(captured_storage);
                            else frames.push_back(std::move(normalized));
                            normalization_info.push_back(info);
                            if (frame_index + 1 < frames_per_run && cadence_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(cadence_ms));
                        }

                        const auto perception_start = std::chrono::steady_clock::now();
                        try {
                            const auto node_start = std::chrono::steady_clock::now();
                            node_result = node_detector.detect(frames.front(), rows, columns);
                            latency.add("node_detect_first_frame", std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - node_start).count(), node_result.map_valid, redact_absolute_paths(node_result.rejection_reason));
                            if (!node_result.map_valid) throw std::runtime_error("Node map rejected in " + session_name + ": " + node_result.rejection_reason);

                            const auto edge_start = std::chrono::steady_clock::now();
                            edge_result = edge_detector.detect(frames, node_result.nodes, rows, columns);
                            const auto edge_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - edge_start).count();
                            latency.add("edge_detect_first_frame_cnn", edge_us, edge_result.error.empty(), redact_absolute_paths(edge_result.error));
                            if (!edge_result.error.empty()) throw std::runtime_error(edge_result.error);
                        }
                        catch (...) {
                            const auto failed_perception_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - perception_start).count();
                            perception_us += failed_perception_us;
                            latency.add("perception_run", failed_perception_us, false);
                            throw;
                        }
                        const auto successful_perception_us = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - perception_start).count();
                        perception_us += successful_perception_us;
                        latency.add("perception_run", successful_perception_us);
                        attempt_succeeded = true;
                        break;
                    }
                    catch (const std::exception& attempt_exception) {
                        last_attempt_error = attempt_exception.what();
                        logger->write(LogLevel::Warn,
                            session_name + " attempt " + std::to_string(attempt) + " failed: " + last_attempt_error);
                        if (attempt == max_attempts_per_run) throw std::runtime_error(last_attempt_error);
                    }
                }

                if (!attempt_succeeded) throw std::runtime_error(last_attempt_error.empty() ? "Recognition failed" : last_attempt_error);

                const auto artifact_start = std::chrono::steady_clock::now();
                RunManifestWriter::write_nodes(session_dir / "nodes.json", node_result.grid, node_result.nodes, true, "");
                RunManifestWriter::write_edges(session_dir / "edges.json", edge_result.edges, include_edge_paths(retention));
                if (save_standard(retention)) {
                    cv::imwrite((session_dir / "frame_00.png").string(), frames.front());
                    cv::imwrite((session_dir / "nodes_overlay.png").string(), node_detector.draw_overlay(frames.front(), node_result));
                    cv::imwrite((session_dir / "overlay.png").string(), edge_detector.draw_overlay(frames.front(), node_result.nodes, edge_result));
                }
                if (save_all_normalized_frames(retention, run_index, run_count)) {
                    const fs::path frame_dir = session_dir / "frames";
                    fs::create_directories(frame_dir);
                    for (int frame_index = 0; frame_index < frames_per_run; ++frame_index) {
                        char name[32] {};
                        std::snprintf(name, sizeof(name), "frame_%02d.png", frame_index);
                        cv::imwrite((frame_dir / name).string(), frames[static_cast<std::size_t>(frame_index)]);
                    }
                }
                if (save_raw_frames(retention)) {
                    const fs::path raw_dir = session_dir / "raw_frames";
                    fs::create_directories(raw_dir);
                    for (int frame_index = 0; frame_index < frames_per_run; ++frame_index) {
                        char name[32] {};
                        std::snprintf(name, sizeof(name), "frame_%02d.png", frame_index);
                        cv::imwrite((raw_dir / name).string(), raw_frames[static_cast<std::size_t>(frame_index)]);
                    }
                    edge_detector.write_diagnostics(session_dir / "corridors", frames.front(), node_result.nodes, rows, columns);
                }

                const auto artifact_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - artifact_start).count();
                latency.add("artifact_io", artifact_us);
                const auto end_to_end_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - end_to_end_start).count();
                latency.add("end_to_end_run", end_to_end_us);

                const nlohmann::json session_summary = {
                    { "index", run_index },
                    { "status", "completed" },
                    { "directory", (fs::path("sessions") / session_name).generic_string() },
                    { "attempts", { { "maximum", max_attempts_per_run }, { "actual", attempt_count }, { "retries", retry_count } } },
                    { "perception_us", perception_us },
                    { "artifact_io_us", artifact_us },
                    { "end_to_end_us", end_to_end_us },
                    { "node_counts", node_counts(node_result) },
                    { "edge_counts", edge_counts(edge_result) },
                    { "normalization", normalization_json(normalization_info) }
                };
                write_json(session_dir / "summary.json", session_summary);
                append_jsonl(batch_dir / "session_results.jsonl", session_summary);
                session_summaries.push_back(session_summary);
                ++completed_runs;
                logger->write(LogLevel::Info, "Completed " + session_name + " after " +
                    std::to_string(retry_count) + " retries in " + std::to_string(end_to_end_us) + " us");
            }
            catch (const std::exception& session_exception) {
                const auto end_to_end_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - end_to_end_start).count();
                latency.add("end_to_end_run", end_to_end_us, false, redact_absolute_paths(session_exception.what()));
                const nlohmann::json session_summary = {
                    { "index", run_index },
                    { "status", "failed" },
                    { "directory", (fs::path("sessions") / session_name).generic_string() },
                    { "attempts", { { "maximum", max_attempts_per_run }, { "actual", attempt_count }, { "retries", retry_count } } },
                    { "end_to_end_us", end_to_end_us },
                    { "error", redact_absolute_paths(session_exception.what()) }
                };
                write_json(session_dir / "summary.json", session_summary);
                append_jsonl(batch_dir / "session_results.jsonl", session_summary);
                session_summaries.push_back(session_summary);
                ++failed_runs;
                logger->write(LogLevel::Error, "Failed " + session_name + " after " + std::to_string(retry_count) + " retries: " + session_exception.what());
            }
        }

        latency.write_jsonl((batch_dir / "latency_samples.jsonl").string());
        const bool batch_succeeded = completed_runs > 0;
        manifest["status"] = batch_succeeded ? "completed" : "failed";
        manifest["run_count_completed"] = completed_runs;
        manifest["run_count_failed"] = failed_runs;
        manifest["latency"] = latency.summaries_json();
        manifest["maa_callback_event_count"] = source.callback_events().size();
        if (have_normalization) {
            manifest["normalization"] = {
                { "source", { first_normalization.source_width, first_normalization.source_height } },
                { "logical", { first_normalization.normalized_width, first_normalization.normalized_height } },
                { "scale", { first_normalization.scale_x, first_normalization.scale_y } },
                { "interpolation", first_normalization.interpolation }
            };
        }
        manifest["algorithms"] = {
            { "nodes", "fixed_grid_special_templates_and_chinese_ocr_similarity" },
            { "empty_node_matching", "global_score_atlas_with_fixed_grid_assignment" },
            { "large_node_center_tolerance_px", node_config.large_center_tolerance },
            { "ordinary_large_recognition", "ocr_only" },
            { "current_marker", "single_global_template_match_to_nearest_grid_cell" },
            { "node_brightness_frames", 1 },
            { "edges", "CorridorNet_ONNX_first_frame_with_connectivity_constraint" },
            { "edge_frames", 1 },
            { "edge_brightness_classification", false }
        };
        manifest["artifacts"] = {
            { "session_results", "session_results.jsonl" },
            { "latency_samples", "latency_samples.jsonl" },
            { "run_log", "run.log" },
            { "sessions", "sessions" },
            { "edge_paths_retained", include_edge_paths(retention) }
        };
        write_json(batch_dir / "manifest.json", manifest);

        const nlohmann::json summary = {
            { "batch_id", batch_id },
            { "status", batch_succeeded ? "completed" : "failed" },
            { "run_count_requested", run_count },
            { "run_count_completed", completed_runs },
            { "run_count_failed", failed_runs },
            { "floor_selected", selected_floor },
            { "grid", { { "rows", rows }, { "columns", columns } } },
            { "frames_per_run", frames_per_run },
            { "max_attempts_per_run", max_attempts_per_run },
            { "retention", to_string(retention) },
            { "latency", latency.summaries_json() },
            { "sessions", session_summaries }
        };
        write_json(batch_dir / "summary.json", summary);
        logger->write(batch_succeeded ? LogLevel::Info : LogLevel::Error,
            std::string("Batch ") + (batch_succeeded ? "completed" : "failed") + "; manifest=manifest.json");
        std::cout << "manifest.json\n";
        return batch_succeeded ? 0 : 1;
    }
    catch (const std::exception& exception) {
        const std::string sanitized = redact_absolute_paths(exception.what());
        if (logger) logger->write(LogLevel::Error, sanitized);
        else std::cerr << "blackflow_map_perception_mvp_cli error: " << sanitized << '\n';
        if (!batch_dir.empty()) {
            try {
                manifest["status"] = "failed";
                manifest["error"] = sanitized;
                write_json(batch_dir / "manifest.json", manifest);
            }
            catch (...) {
            }
        }
        return 1;
    }
}





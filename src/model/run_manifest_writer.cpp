#include "blackflow_edge/model/run_manifest_writer.h"

#include <Windows.h>
#include <bcrypt.h>

#include <array>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace blackflow {

void RunManifestWriter::write_nodes(
    const std::filesystem::path& path,
    const GridGeometry& grid,
    const std::vector<Node>& nodes,
    bool map_valid,
    const std::string& rejection_reason) {
    nlohmann::json node_array = nlohmann::json::array();
    for (const Node& node : nodes) {
        node_array.push_back({
            { "id", node.id }, { "row", node.row }, { "column", node.column },
            { "center", { node.center.x, node.center.y } },
            { "visual_center", { node.visual_center.x, node.visual_center.y } },
            { "visual_half_extents", { node.visual_half_width, node.visual_half_height } },
            { "visual_geometry_from_template", node.visual_geometry_from_template },
            { "exists", node.exists },
            { "existence_confidence", node.existence_confidence },
            { "existence_source", node.existence_source },
            { "kind", to_string(node.kind) }, { "type", node.type }, { "display_name", node.display_name },
            { "state", to_string(node.state) }, { "confidence", node.confidence },
            { "empty_score", node.empty_score }, { "large_score", node.large_score },
            { "ring_score", node.ring_score }, { "brightness_delta", node.brightness_delta },
            { "empty_offset", { node.empty_offset_x, node.empty_offset_y } },
            { "large_offset", { node.large_offset_x, node.large_offset_y } },
            { "ocr", {
                { "raw_text", node.ocr_raw_text },
                { "normalized_chinese", node.ocr_normalized_text },
                { "score", node.ocr_score },
                { "similarity", node.ocr_similarity },
                { "runner_up", node.ocr_runner_up },
                { "runner_up_similarity", node.ocr_runner_up_similarity },
                { "exact_match", node.ocr_exact_match }
            } },
            { "current_marker", node.current_marker },
            { "current_marker_score", node.current_marker_score },
            { "observed_frames", node.observed_frames },
            { "presence_frame_hits", node.presence_frame_hits },
            { "empty_frame_hits", node.empty_frame_hits },
            { "large_frame_hits", node.large_frame_hits },
            { "evidence", node.evidence }
        });
    }
    const nlohmann::json output {
        { "schema_version", 4 },
        { "map_valid", map_valid },
        { "rejection_reason", rejection_reason },
        { "grid", {
            { "rows", grid.rows }, { "columns", grid.columns },
            { "origin", { grid.origin_x, grid.origin_y } },
            { "spacing", { grid.spacing_x, grid.spacing_y } },
            { "residual", { grid.residual_x, grid.residual_y } }
        } },
        { "nodes", node_array }
    };
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot create nodes JSON: " + path.string());
    file << output.dump(2);
}

void RunManifestWriter::write_edges(
    const std::filesystem::path& path,
    const std::vector<Edge>& edges,
    bool include_paths) {
    nlohmann::json edge_array = nlohmann::json::array();
    for (const Edge& edge : edges) {
        nlohmann::json item {
            { "id", edge.id },
            { "node_a", edge.node_a },
            { "node_b", edge.node_b },
            { "connected", edge.connected },
            { "cnn_connected", edge.cnn_connected },
            { "forced_by_connectivity_constraint", edge.forced_by_connectivity_constraint },
            { "raw_logit", edge.raw_logit },
            { "calibrated_probability", edge.calibrated_probability },
            { "confidence", edge.confidence },
            { "decision_source", edge.decision_source }
        };
        if (include_paths) {
            nlohmann::json path_array = nlohmann::json::array();
            for (const cv::Point2f& point : edge.path) path_array.push_back({ point.x, point.y });
            item["path"] = std::move(path_array);
        }
        edge_array.push_back(std::move(item));
    }
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot create edges JSON: " + path.string());
    file << nlohmann::json {
        { "schema_version", 6 },
        { "detector", "CorridorNet_ONNX" },
        { "paths_included", include_paths },
        { "edges", edge_array }
    }.dump(2);
}

void RunManifestWriter::write_manifest(const std::filesystem::path& path, const nlohmann::json& manifest) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot create manifest: " + path.string());
    file << manifest.dump(2);
}

std::string RunManifestWriter::sha256(const std::filesystem::path& path) {
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    DWORD object_length = 0;
    DWORD result_length = 0;
    if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) throw std::runtime_error("BCryptOpenAlgorithmProvider failed");
    if (BCryptGetProperty(algorithm, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&object_length), sizeof(object_length), &result_length, 0) != 0) {
        BCryptCloseAlgorithmProvider(algorithm, 0);
        throw std::runtime_error("BCryptGetProperty failed");
    }
    std::vector<std::uint8_t> object(object_length);
    if (BCryptCreateHash(algorithm, &hash, object.data(), object_length, nullptr, 0, 0) != 0) {
        BCryptCloseAlgorithmProvider(algorithm, 0);
        throw std::runtime_error("BCryptCreateHash failed");
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        BCryptDestroyHash(hash);
        BCryptCloseAlgorithmProvider(algorithm, 0);
        throw std::runtime_error("Cannot open file for SHA-256: " + path.string());
    }
    std::array<std::uint8_t, 1 << 16> buffer {};
    while (input) {
        input.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        const auto count = static_cast<ULONG>(input.gcount());
        if (count && BCryptHashData(hash, buffer.data(), count, 0) != 0) {
            BCryptDestroyHash(hash);
            BCryptCloseAlgorithmProvider(algorithm, 0);
            throw std::runtime_error("BCryptHashData failed");
        }
    }
    std::array<std::uint8_t, 32> digest {};
    if (BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0) != 0) {
        BCryptDestroyHash(hash);
        BCryptCloseAlgorithmProvider(algorithm, 0);
        throw std::runtime_error("BCryptFinishHash failed");
    }
    BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algorithm, 0);
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const auto byte : digest) output << std::setw(2) << static_cast<int>(byte);
    return output.str();
}

}

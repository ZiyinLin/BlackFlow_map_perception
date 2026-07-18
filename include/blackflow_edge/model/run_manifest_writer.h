#pragma once

#include <filesystem>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include "blackflow_edge/model/edge.h"
#include "blackflow_edge/model/node.h"
#include "blackflow_edge/nodes/grid_reconstructor.h"

namespace blackflow {

class RunManifestWriter {
public:
    static void write_nodes(const std::filesystem::path& path, const GridGeometry& grid, const std::vector<Node>& nodes, bool map_valid, const std::string& rejection_reason);
    static void write_edges(const std::filesystem::path& path, const std::vector<Edge>& edges, bool include_paths = true);
    static void write_manifest(const std::filesystem::path& path, const nlohmann::json& manifest);
    static std::string sha256(const std::filesystem::path& path);
};

}



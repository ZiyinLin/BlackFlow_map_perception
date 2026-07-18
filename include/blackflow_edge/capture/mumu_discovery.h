#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace blackflow {

struct MumuDiscoveryResult {
    std::filesystem::path process_path;
    std::filesystem::path install_root;
    std::filesystem::path adb_path;
    std::string serial;
    unsigned long process_id = 0;
};

class MumuDiscovery {
public:
    static bool discover(MumuDiscoveryResult& result, std::string& error);
};

}

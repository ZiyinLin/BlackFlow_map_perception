#include "blackflow_edge/capture/mumu_discovery.h"

#include <Windows.h>
#include <TlHelp32.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <sstream>
#include <unordered_set>

namespace blackflow {
namespace {

std::string utf8(const std::wstring& value) {
    if (value.empty()) return {};
    const int size = WideCharToMultiByte(CP_UTF8, 0, value.c_str(), static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    std::string result(static_cast<std::size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, value.c_str(), static_cast<int>(value.size()), result.data(), size, nullptr, nullptr);
    return result;
}

std::string run_capture(const std::filesystem::path& executable, const std::wstring& arguments, std::string& error) {
    SECURITY_ATTRIBUTES security { sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE };
    HANDLE read_pipe = nullptr;
    HANDLE write_pipe = nullptr;
    if (!CreatePipe(&read_pipe, &write_pipe, &security, 0)) {
        error = "CreatePipe failed";
        return {};
    }
    SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW startup {};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdOutput = write_pipe;
    startup.hStdError = write_pipe;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION process {};

    std::wstring command = L"\"" + executable.wstring() + L"\" " + arguments;
    std::vector<wchar_t> command_buffer(command.begin(), command.end());
    command_buffer.push_back(L'\0');
    const BOOL started = CreateProcessW(
        executable.c_str(), command_buffer.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW, nullptr, executable.parent_path().c_str(), &startup, &process);
    CloseHandle(write_pipe);
    if (!started) {
        CloseHandle(read_pipe);
        error = "CreateProcessW failed for " + executable.string() + ", code=" + std::to_string(GetLastError());
        return {};
    }

    std::string output;
    std::array<char, 4096> buffer {};
    DWORD read = 0;
    while (ReadFile(read_pipe, buffer.data(), static_cast<DWORD>(buffer.size()), &read, nullptr) && read > 0) {
        output.append(buffer.data(), buffer.data() + read);
    }
    WaitForSingleObject(process.hProcess, 15000);
    DWORD exit_code = 0;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    CloseHandle(read_pipe);
    if (exit_code != 0) {
        error = "ADB exited with code " + std::to_string(exit_code) + ": " + output;
        return {};
    }
    return output;
}

std::filesystem::path install_root_from_process(const std::filesystem::path& process_path) {
    auto current = process_path.parent_path();
    while (!current.empty()) {
        const auto name = current.filename().wstring();
        if (_wcsicmp(name.c_str(), L"nx_device") == 0 || _wcsicmp(name.c_str(), L"nx_main") == 0) {
            return current.parent_path();
        }
        const auto parent = current.parent_path();
        if (parent == current) break;
        current = parent;
    }
    return process_path.parent_path();
}

std::vector<std::filesystem::path> adb_candidates(const std::filesystem::path& process_path, const std::filesystem::path& install_root) {
    const auto dir = process_path.parent_path();
    return {
        install_root / "nx_main" / "adb.exe",
        dir / ".." / ".." / ".." / "nx_main" / "adb.exe",
        dir / ".." / "vmonitor" / "bin" / "adb_server.exe",
        dir / ".." / ".." / "MuMu" / "emulator" / "nemu" / "vmonitor" / "bin" / "adb_server.exe",
        dir / "adb.exe"
    };
}

std::string first_device_serial(const std::string& devices_output) {
    std::istringstream stream(devices_output);
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        const std::string state = line.substr(tab + 1);
        if (state == "device") return line.substr(0, tab);
    }
    return {};
}

}

bool MumuDiscovery::discover(MumuDiscoveryResult& result, std::string& error) {
    const std::unordered_set<std::wstring> accepted { L"MuMuPlayer.exe", L"MuMuNxDevice.exe" };
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot == INVALID_HANDLE_VALUE) {
        error = "CreateToolhelp32Snapshot failed";
        return false;
    }

    PROCESSENTRY32W entry {};
    entry.dwSize = sizeof(entry);
    std::vector<std::pair<DWORD, std::filesystem::path>> processes;
    if (Process32FirstW(snapshot, &entry)) {
        do {
            if (!accepted.contains(std::wstring(entry.szExeFile))) continue;
            HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ProcessID);
            if (!process) continue;
            std::array<wchar_t, 32768> path_buffer {};
            DWORD length = static_cast<DWORD>(path_buffer.size());
            if (QueryFullProcessImageNameW(process, 0, path_buffer.data(), &length)) {
                processes.emplace_back(entry.th32ProcessID, std::filesystem::path(std::wstring(path_buffer.data(), length)));
            }
            CloseHandle(process);
        } while (Process32NextW(snapshot, &entry));
    }
    CloseHandle(snapshot);

    if (processes.empty()) {
        error = "No running MuMuPlayer.exe or MuMuNxDevice.exe process was found";
        return false;
    }

    std::string last_error;
    MumuDiscoveryResult fallback;
    for (const auto& [pid, process_path] : processes) {
        const auto install_root = install_root_from_process(process_path);
        std::unordered_set<std::wstring> seen;
        for (const auto& candidate_raw : adb_candidates(process_path, install_root)) {
            std::error_code ec;
            const auto candidate = std::filesystem::weakly_canonical(candidate_raw, ec);
            if (ec || !std::filesystem::is_regular_file(candidate) || !seen.insert(candidate.wstring()).second) continue;
            if (fallback.adb_path.empty()) {
                fallback.process_path = process_path;
                fallback.install_root = install_root;
                fallback.adb_path = candidate;
                fallback.process_id = pid;
            }
            std::string command_error;
            const std::string output = run_capture(candidate, L"devices", command_error);
            const std::string serial = first_device_serial(output);
            if (!serial.empty()) {
                result.process_path = process_path;
                result.install_root = install_root;
                result.adb_path = candidate;
                result.serial = serial;
                result.process_id = pid;
                return true;
            }
            if (!command_error.empty()) last_error = command_error;
        }
    }

    if (!fallback.adb_path.empty()) {
        fallback.serial = "127.0.0.1:16384";
        result = std::move(fallback);
        return true;
    }

    error = "MuMu process was found, but no MAA-compatible ADB executable was available";
    if (!last_error.empty()) error += ": " + last_error;
    return false;
}

}



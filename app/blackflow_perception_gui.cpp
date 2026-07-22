#include <Windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <shlobj.h>

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <functional>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "blackflow_edge/perception_engine.h"

namespace fs = std::filesystem;
using namespace blackflow;

namespace {

constexpr UINT OperationCompleted = WM_APP + 1;
constexpr int IdTarget = 1001;
constexpr int IdAddress = 1002;
constexpr int IdAdbPath = 1003;
constexpr int IdFloor = 1004;
constexpr int IdConnect = 1005;
constexpr int IdRecognize = 1006;
constexpr int IdExport = 1007;
constexpr int IdStatus = 1008;
constexpr int IdTiming = 1009;
constexpr int IdChooseImage = 1010;

struct AppState {
    fs::path project_root;
    std::unique_ptr<BlackflowPerceptionEngine> engine;
    std::jthread worker;
    std::mutex mutex;
    cv::Mat preview;
    cv::Mat selected_image;
    fs::path selected_image_path;
    std::wstring status = L"正在初始化连接与神经网络……";
    std::wstring timing;
    std::wstring resolved_address;
    std::wstring resolved_adb_path;
    bool busy = false;
    HWND target = nullptr;
    HWND address = nullptr;
    HWND adb_path = nullptr;
    HWND floor = nullptr;
    HWND connect_button = nullptr;
    HWND recognize_button = nullptr;
    HWND choose_image_button = nullptr;
    HWND export_button = nullptr;
    HWND status_label = nullptr;
    HWND timing_label = nullptr;
};

std::wstring utf8_to_wide(const std::string& value) {
    if (value.empty()) return {};
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()), nullptr, 0);
    if (length <= 0) return L"无法解码错误信息";
    std::wstring output(static_cast<std::size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()), output.data(), length);
    return output;
}

std::string wide_to_utf8(const std::wstring& value) {
    if (value.empty()) return {};
    const int length = WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()), nullptr, 0, nullptr, nullptr);
    std::string output(static_cast<std::size_t>(length), '\0');
    WideCharToMultiByte(CP_UTF8, 0, value.data(), static_cast<int>(value.size()), output.data(), length, nullptr, nullptr);
    return output;
}

std::wstring window_text(HWND handle) {
    const int length = GetWindowTextLengthW(handle);
    std::wstring output(static_cast<std::size_t>(length + 1), L'\0');
    if (length > 0) GetWindowTextW(handle, output.data(), length + 1);
    output.resize(static_cast<std::size_t>(length));
    return output;
}

fs::path executable_path() {
    std::wstring buffer(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) throw std::runtime_error("GetModuleFileNameW failed");
    buffer.resize(length);
    return fs::path(buffer);
}

fs::path infer_project_root() {
    fs::path candidate = executable_path().parent_path();
    for (int index = 0; index < 5; ++index) {
        if (fs::is_regular_file(candidate / "config" / "tester.default.json")) return candidate;
        if (!candidate.has_parent_path()) break;
        candidate = candidate.parent_path();
    }
    throw std::runtime_error("Cannot locate the project root from the GUI executable");
}

fs::path choose_image_file(HWND owner) {
    std::wstring buffer(32768, L'\0');
    OPENFILENAMEW info {};
    info.lStructSize = sizeof(info);
    info.hwndOwner = owner;
    info.lpstrFilter = L"图像文件 (*.png;*.jpg;*.jpeg;*.bmp)\0*.png;*.jpg;*.jpeg;*.bmp\0所有文件 (*.*)\0*.*\0\0";
    info.lpstrFile = buffer.data();
    info.nMaxFile = static_cast<DWORD>(buffer.size());
    info.nFilterIndex = 1;
    info.lpstrTitle = L"选择地图截图";
    info.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&info)) return {};
    buffer.resize(std::wcslen(buffer.c_str()));
    return fs::path(buffer);
}

cv::Mat load_image_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open the selected image");
    const std::vector<unsigned char> bytes{
        std::istreambuf_iterator<char>(input),
        std::istreambuf_iterator<char>() };
    if (bytes.empty()) throw std::runtime_error("The selected image is empty");
    cv::Mat image = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("The selected file is not a supported image");
    return image;
}

void set_controls_enabled(AppState& state, bool enabled) {
    EnableWindow(state.target, enabled);
    EnableWindow(state.address, enabled);
    EnableWindow(state.adb_path, enabled);
    EnableWindow(state.floor, enabled);
    EnableWindow(state.connect_button, enabled);
    EnableWindow(state.choose_image_button, enabled && state.engine && state.engine->initialized());
    EnableWindow(
        state.recognize_button,
        enabled && state.engine && state.engine->initialized() &&
            (!state.selected_image.empty() || state.engine->connected()));
    EnableWindow(state.export_button, enabled && state.engine && !state.engine->last_temporary_directory().empty());
}

MaaConnectionOptions connection_options(const AppState& state) {
    MaaConnectionOptions options;
    const int selected = static_cast<int>(SendMessageW(state.target, CB_GETCURSEL, 0, 0));
    if (selected <= 0) {
        options.mode = "auto";
        options.connection_config = "General";
    }
    else if (selected == 1) {
        options.mode = "mumu";
        options.connection_config = "MuMuEmulator12";
    }
    else {
        options.mode = "adb";
        options.connection_config = selected == 2 ? "General" : selected == 3 ? "BlueStacks" : "LDPlayer";
        options.address = wide_to_utf8(window_text(state.address));
        options.adb_path = fs::path(window_text(state.adb_path));
    }
    return options;
}

void start_operation(HWND window, AppState& state, std::function<void()> operation) {
    if (state.busy) return;
    if (state.worker.joinable()) state.worker.join();
    state.busy = true;
    set_controls_enabled(state, false);
    state.worker = std::jthread([window, &state, operation = std::move(operation)]() mutable {
        try {
            operation();
        }
        catch (const std::exception& exception) {
            std::lock_guard lock(state.mutex);
            state.status = L"后台操作失败：" + utf8_to_wide(exception.what());
        }
        PostMessageW(window, OperationCompleted, 0, 0);
    });
}

void update_labels(AppState& state) {
    std::lock_guard lock(state.mutex);
    SetWindowTextW(state.status_label, state.status.c_str());
    SetWindowTextW(state.timing_label, state.timing.c_str());
    if (!state.resolved_address.empty()) SetWindowTextW(state.address, state.resolved_address.c_str());
    if (!state.resolved_adb_path.empty()) SetWindowTextW(state.adb_path, state.resolved_adb_path.c_str());
}

void choose_input_image(HWND window, AppState& state) {
    const fs::path selected = choose_image_file(window);
    if (selected.empty()) return;
    try {
        cv::Mat image = load_image_file(selected);
        {
            std::lock_guard lock(state.mutex);
            state.selected_image_path = std::filesystem::absolute(selected);
            state.selected_image = image;
            state.preview = image.clone();
            state.status = L"已选择图片：" + state.selected_image_path.wstring();
            state.timing.clear();
        }
        update_labels(state);
        set_controls_enabled(state, true);
        InvalidateRect(window, nullptr, FALSE);
    }
    catch (const std::exception& exception) {
        const std::wstring message = L"图片加载失败：" + utf8_to_wide(exception.what());
        MessageBoxW(window, message.c_str(), L"BlackFlow 地图识别", MB_OK | MB_ICONERROR);
    }
}

void begin_initialize(HWND window, AppState& state) {
    MaaConnectionOptions options = connection_options(state);
    start_operation(window, state, [&state, options = std::move(options)]() mutable {
        std::string error;
        bool initialized = state.engine->initialize(error);
        bool connected = false;
        if (initialized) connected = state.engine->connect(std::move(options), error);
        std::lock_guard lock(state.mutex);
        if (!initialized) state.status = L"初始化失败：" + utf8_to_wide(error);
        else if (!connected) state.status = L"神经网络已加载，自动连接失败：" + utf8_to_wide(error);
        else {
            state.resolved_address = utf8_to_wide(state.engine->connected_address());
            state.resolved_adb_path = state.engine->connected_adb_path().wstring();
            state.status = L"已自动初始化并连接：" + utf8_to_wide(state.engine->capture_source_name());
        }
    });
}

void begin_connect(HWND window, AppState& state) {
    MaaConnectionOptions options = connection_options(state);
    start_operation(window, state, [&state, options = std::move(options)]() mutable {
        std::string error;
        const bool connected = state.engine->connect(std::move(options), error);
        std::lock_guard lock(state.mutex);
        if (connected) {
            state.selected_image.release();
            state.selected_image_path.clear();
            state.resolved_address = utf8_to_wide(state.engine->connected_address());
            state.resolved_adb_path = state.engine->connected_adb_path().wstring();
            state.status = L"连接成功：" + utf8_to_wide(state.engine->capture_source_name());
        }
        else {
            state.status = L"连接失败：" + utf8_to_wide(error);
        }
    });
}

void begin_recognize(HWND window, AppState& state) {
    const int floor_index = static_cast<int>(SendMessageW(state.floor, CB_GETCURSEL, 0, 0));
    RecognitionRequest request;
    request.floor = std::clamp(floor_index + 1, 1, 5);
    cv::Mat selected_image;
    fs::path selected_image_path;
    {
        std::lock_guard lock(state.mutex);
        selected_image = state.selected_image.clone();
        selected_image_path = state.selected_image_path;
    }
    start_operation(window, state, [&state, request, selected_image = std::move(selected_image),
                                      selected_image_path = std::move(selected_image_path)]() mutable {
        const bool use_local_image = !selected_image.empty();
        RecognitionResult result = use_local_image
            ? state.engine->recognize_image(selected_image, request)
            : state.engine->recognize(request);
        std::lock_guard lock(state.mutex);
        const std::wstring retry_text = L"，重试了 " + std::to_wstring(result.retry_count) + L" 次";
        state.timing = (use_local_image ? L"图片准备：" : L"截图：") +
            std::to_wstring(result.timings.screenshot_us / 1000.0) +
            L" ms    后续识别：" + std::to_wstring(result.timings.recognition_us / 1000.0) + L" ms";
        if (!result.ok) {
            state.status = L"识别失败" + retry_text + L"：" + utf8_to_wide(result.error);
            return;
        }
        state.preview = result.composite_bgr.clone();
        const std::wstring source_text = use_local_image
            ? L"，图片：" + selected_image_path.wstring()
            : L"";
        state.status = L"识别完成" + retry_text + source_text +
            L"，临时结果：" + result.temporary_directory.wstring();
    });
}

fs::path choose_export_directory(HWND owner) {
    BROWSEINFOW info {};
    info.hwndOwner = owner;
    info.lpszTitle = L"选择识别结果导出目录";
    info.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    PIDLIST_ABSOLUTE item = SHBrowseForFolderW(&info);
    if (!item) return {};
    std::wstring path(MAX_PATH, L'\0');
    const BOOL converted = SHGetPathFromIDListW(item, path.data());
    CoTaskMemFree(item);
    if (!converted) return {};
    path.resize(std::wcslen(path.c_str()));
    return fs::path(path);
}

void export_result(HWND window, AppState& state) {
    const fs::path destination = choose_export_directory(window);
    if (destination.empty()) return;
    std::string error;
    if (state.engine->export_last(destination, error)) {
        MessageBoxW(window, L"识别结果已导出。", L"BlackFlow 地图识别", MB_OK | MB_ICONINFORMATION);
    }
    else {
        const std::wstring message = L"导出失败：" + utf8_to_wide(error);
        MessageBoxW(window, message.c_str(), L"BlackFlow 地图识别", MB_OK | MB_ICONERROR);
    }
}

void create_label(HWND parent, const wchar_t* text, int x, int y, int width, int height) {
    CreateWindowExW(0, L"STATIC", text, WS_CHILD | WS_VISIBLE, x, y, width, height, parent, nullptr, nullptr, nullptr);
}

LRESULT CALLBACK window_proc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
    AppState* state = reinterpret_cast<AppState*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    if (message == WM_NCCREATE) {
        const auto* create = reinterpret_cast<CREATESTRUCTW*>(lparam);
        state = static_cast<AppState*>(create->lpCreateParams);
        SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(state));
    }
    if (!state) return DefWindowProcW(window, message, wparam, lparam);

    switch (message) {
    case WM_CREATE: {
        HFONT font = reinterpret_cast<HFONT>(GetStockObject(DEFAULT_GUI_FONT));
        create_label(window, L"连接目标", 20, 18, 80, 24);
        state->target = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST,
            100, 14, 190, 160, window, reinterpret_cast<HMENU>(IdTarget), nullptr, nullptr);
        for (const wchar_t* item : { L"自动检测 MuMu", L"MuMuEmulator12", L"通用 ADB", L"BlueStacks", L"LDPlayer" }) {
            SendMessageW(state->target, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(item));
        }
        SendMessageW(state->target, CB_SETCURSEL, 0, 0);

        create_label(window, L"地址", 310, 18, 45, 24);
        state->address = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
            355, 14, 190, 26, window, reinterpret_cast<HMENU>(IdAddress), nullptr, nullptr);
        create_label(window, L"ADB 路径", 565, 18, 70, 24);
        state->adb_path = CreateWindowExW(WS_EX_CLIENTEDGE, L"EDIT", L"", WS_CHILD | WS_VISIBLE | ES_AUTOHSCROLL,
            635, 14, 330, 26, window, reinterpret_cast<HMENU>(IdAdbPath), nullptr, nullptr);
        create_label(window, L"层数", 985, 18, 45, 24);
        state->floor = CreateWindowExW(0, WC_COMBOBOXW, L"", WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST,
            1030, 14, 75, 150, window, reinterpret_cast<HMENU>(IdFloor), nullptr, nullptr);
        for (const wchar_t* item : { L"1", L"2", L"3", L"4", L"5" }) {
            SendMessageW(state->floor, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(item));
        }
        SendMessageW(state->floor, CB_SETCURSEL, 4, 0);

        state->connect_button = CreateWindowExW(0, L"BUTTON", L"连接", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
            1125, 13, 75, 28, window, reinterpret_cast<HMENU>(IdConnect), nullptr, nullptr);
        state->recognize_button = CreateWindowExW(0, L"BUTTON", L"识别", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON,
            1210, 13, 75, 28, window, reinterpret_cast<HMENU>(IdRecognize), nullptr, nullptr);
        state->choose_image_button = CreateWindowExW(0, L"BUTTON", L"选择图片", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
            1000, 51, 100, 28, window, reinterpret_cast<HMENU>(IdChooseImage), nullptr, nullptr);
        state->export_button = CreateWindowExW(0, L"BUTTON", L"导出", WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
            1210, 51, 75, 28, window, reinterpret_cast<HMENU>(IdExport), nullptr, nullptr);
        state->status_label = CreateWindowExW(0, L"STATIC", state->status.c_str(), WS_CHILD | WS_VISIBLE | SS_LEFT,
            20, 55, 930, 42, window, reinterpret_cast<HMENU>(IdStatus), nullptr, nullptr);
        state->timing_label = CreateWindowExW(0, L"STATIC", L"", WS_CHILD | WS_VISIBLE | SS_LEFT,
            20, 100, 930, 28, window, reinterpret_cast<HMENU>(IdTiming), nullptr, nullptr);

        for (HWND control : { state->target, state->address, state->adb_path, state->floor, state->connect_button,
            state->recognize_button, state->choose_image_button, state->export_button, state->status_label,
            state->timing_label }) {
            SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
        }
        EnableWindow(state->recognize_button, FALSE);
        EnableWindow(state->choose_image_button, FALSE);
        EnableWindow(state->export_button, FALSE);
        PostMessageW(window, WM_APP + 2, 0, 0);
        return 0;
    }
    case WM_APP + 2:
        begin_initialize(window, *state);
        return 0;
    case WM_COMMAND:
        switch (LOWORD(wparam)) {
        case IdConnect: begin_connect(window, *state); return 0;
        case IdRecognize: begin_recognize(window, *state); return 0;
        case IdChooseImage: choose_input_image(window, *state); return 0;
        case IdExport: export_result(window, *state); return 0;
        default: break;
        }
        break;
    case OperationCompleted:
        if (state->worker.joinable()) state->worker.join();
        state->busy = false;
        update_labels(*state);
        set_controls_enabled(*state, true);
        InvalidateRect(window, nullptr, FALSE);
        return 0;
    case WM_PAINT: {
        PAINTSTRUCT paint {};
        HDC device = BeginPaint(window, &paint);
        RECT client {};
        GetClientRect(window, &client);
        RECT preview_area { 20, 140, client.right - 20, client.bottom - 20 };
        FillRect(device, &preview_area, reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
        std::lock_guard lock(state->mutex);
        if (!state->preview.empty()) {
            const int available_width = preview_area.right - preview_area.left;
            const int available_height = preview_area.bottom - preview_area.top;
            const double scale = std::min(
                static_cast<double>(available_width) / state->preview.cols,
                static_cast<double>(available_height) / state->preview.rows);
            const int width = static_cast<int>(std::lround(state->preview.cols * scale));
            const int height = static_cast<int>(std::lround(state->preview.rows * scale));
            const int x = preview_area.left + (available_width - width) / 2;
            const int y = preview_area.top + (available_height - height) / 2;
            BITMAPINFO bitmap {};
            bitmap.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bitmap.bmiHeader.biWidth = state->preview.cols;
            bitmap.bmiHeader.biHeight = -state->preview.rows;
            bitmap.bmiHeader.biPlanes = 1;
            bitmap.bmiHeader.biBitCount = 24;
            bitmap.bmiHeader.biCompression = BI_RGB;
            SetStretchBltMode(device, HALFTONE);
            SetBrushOrgEx(device, 0, 0, nullptr);
            StretchDIBits(
                device, x, y, width, height,
                0, 0, state->preview.cols, state->preview.rows,
                state->preview.data, &bitmap, DIB_RGB_COLORS, SRCCOPY);
        }
        EndPaint(window, &paint);
        return 0;
    }
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    default:
        break;
    }
    return DefWindowProcW(window, message, wparam, lparam);
}

}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show_command) {
    try {
        SetProcessDPIAware();
        CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        INITCOMMONCONTROLSEX controls { sizeof(INITCOMMONCONTROLSEX), ICC_STANDARD_CLASSES };
        InitCommonControlsEx(&controls);

        AppState state;
        state.project_root = infer_project_root();
        PerceptionEngineOptions options;
        options.project_root = state.project_root;
        state.engine = std::make_unique<BlackflowPerceptionEngine>(std::move(options));

        WNDCLASSEXW window_class { sizeof(WNDCLASSEXW) };
        window_class.lpfnWndProc = window_proc;
        window_class.hInstance = instance;
        window_class.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        window_class.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        window_class.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
        window_class.lpszClassName = L"BlackflowPerceptionGuiWindow";
        if (!RegisterClassExW(&window_class)) throw std::runtime_error("RegisterClassExW failed");

        HWND window = CreateWindowExW(
            0,
            window_class.lpszClassName,
            L"BlackFlow 地图识别测试",
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            1340,
            860,
            nullptr,
            nullptr,
            instance,
            &state);
        if (!window) throw std::runtime_error("CreateWindowExW failed");
        ShowWindow(window, show_command);
        UpdateWindow(window);

        MSG message {};
        while (GetMessageW(&message, nullptr, 0, 0) > 0) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        CoUninitialize();
        return static_cast<int>(message.wParam);
    }
    catch (const std::exception& exception) {
        const std::wstring message = L"GUI 启动失败：" + utf8_to_wide(exception.what());
        MessageBoxW(nullptr, message.c_str(), L"BlackFlow 地图识别", MB_OK | MB_ICONERROR);
        return 1;
    }
}

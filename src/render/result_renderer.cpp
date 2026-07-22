#include "blackflow_edge/render/result_renderer.h"

#include <Windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

namespace blackflow {
namespace {

const cv::Scalar GreenBgra(64, 255, 64, 255);
const cv::Scalar CurrentMarkerBgra(255, 64, 255, 255);

std::wstring utf8_to_wide(const std::string& value) {
    if (value.empty()) return {};
    const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()), nullptr, 0);
    if (length <= 0) return {};
    std::wstring output(static_cast<std::size_t>(length), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()), output.data(), length);
    return output;
}

void draw_dashed_line(cv::Mat& image, cv::Point2f start, cv::Point2f end) {
    const cv::Point2f delta = end - start;
    const double length = cv::norm(delta);
    if (length <= 0.0) return;
    const cv::Point2f direction = delta * static_cast<float>(1.0 / length);
    constexpr double Dash = 6.0;
    constexpr double Gap = 4.0;
    for (double offset = 0.0; offset < length; offset += Dash + Gap) {
        const double finish = std::min(length, offset + Dash);
        cv::line(
            image,
            start + direction * static_cast<float>(offset),
            start + direction * static_cast<float>(finish),
            GreenBgra,
            2,
            cv::LINE_AA);
    }
}

void draw_labels(cv::Mat& mask, const std::vector<Node>& nodes) {
    BITMAPINFO info {};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = mask.cols;
    info.bmiHeader.biHeight = -mask.rows;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;

    HDC screen = GetDC(nullptr);
    HDC memory = CreateCompatibleDC(screen);
    void* pixels = nullptr;
    HBITMAP bitmap = CreateDIBSection(screen, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
    ReleaseDC(nullptr, screen);
    if (!memory || !bitmap || !pixels) {
        if (bitmap) DeleteObject(bitmap);
        if (memory) DeleteDC(memory);
        throw std::runtime_error("Cannot create the label rendering surface");
    }

    std::memcpy(pixels, mask.data, mask.total() * mask.elemSize());
    const HGDIOBJ old_bitmap = SelectObject(memory, bitmap);
    SetBkMode(memory, TRANSPARENT);
    SetTextColor(memory, RGB(64, 255, 64));
    HFONT font = CreateFontW(
        -17, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
        GB2312_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Microsoft YaHei UI");
    const HGDIOBJ old_font = SelectObject(memory, font);

    for (const Node& node : nodes) {
        if (node.display_name.empty() || node.type == "empty" || node.type == "null") continue;
        const std::wstring label = utf8_to_wide(node.display_name);
        if (label.empty()) continue;
        SIZE extent {};
        GetTextExtentPoint32W(memory, label.c_str(), static_cast<int>(label.size()), &extent);
        const int offset = node.type == "final" || node.type == "battle_boss" || node.type == "evacuate" ? 45 : 30;
        const int x = static_cast<int>(std::lround(node.center.x)) - extent.cx / 2;
        const int y = static_cast<int>(std::lround(node.center.y)) - offset - extent.cy / 2;
        TextOutW(memory, x, y, label.c_str(), static_cast<int>(label.size()));
    }

    GdiFlush();
    std::memcpy(mask.data, pixels, mask.total() * mask.elemSize());
    SelectObject(memory, old_font);
    SelectObject(memory, old_bitmap);
    DeleteObject(font);
    DeleteObject(bitmap);
    DeleteDC(memory);

    for (int y = 0; y < mask.rows; ++y) {
        auto* row = mask.ptr<cv::Vec4b>(y);
        for (int x = 0; x < mask.cols; ++x) {
            cv::Vec4b& pixel = row[x];
            if (pixel[3] == 0 && (pixel[0] != 0 || pixel[1] != 0 || pixel[2] != 0)) pixel[3] = 255;
        }
    }
}

}

RenderedRecognition ResultRenderer::render(
    const cv::Mat& normalized_bgr,
    const std::vector<Node>& nodes,
    const std::vector<Edge>& edges) const {
    if (normalized_bgr.empty() || normalized_bgr.type() != CV_8UC3) {
        throw std::runtime_error("Result rendering requires a non-empty BGR8 image");
    }

    RenderedRecognition output;
    output.mask_bgra = cv::Mat::zeros(normalized_bgr.size(), CV_8UC4);
    for (const Edge& edge : edges) {
        if (!edge.connected || edge.node_a < 0 || edge.node_b < 0 ||
            edge.node_a >= static_cast<int>(nodes.size()) || edge.node_b >= static_cast<int>(nodes.size())) continue;
        const Node& node_a = nodes[static_cast<std::size_t>(edge.node_a)];
        const Node& node_b = nodes[static_cast<std::size_t>(edge.node_b)];
        if (!node_a.exists || !node_b.exists) continue;
        draw_dashed_line(output.mask_bgra, node_a.center, node_b.center);
    }
    for (const Node& node : nodes) {
        if (!node.exists) continue;
        cv::circle(output.mask_bgra, node.center, 3, GreenBgra, cv::FILLED, cv::LINE_AA);
        if (node.current_marker) {
            cv::circle(output.mask_bgra, node.center, 8, CurrentMarkerBgra, 2, cv::LINE_AA);
        }
    }
    draw_labels(output.mask_bgra, nodes);

    output.composite_bgr = normalized_bgr.clone();
    for (int y = 0; y < output.composite_bgr.rows; ++y) {
        auto* destination = output.composite_bgr.ptr<cv::Vec3b>(y);
        const auto* overlay = output.mask_bgra.ptr<cv::Vec4b>(y);
        for (int x = 0; x < output.composite_bgr.cols; ++x) {
            const double alpha = overlay[x][3] / 255.0;
            if (alpha <= 0.0) continue;
            for (int channel = 0; channel < 3; ++channel) {
                destination[x][channel] = cv::saturate_cast<std::uint8_t>(
                    destination[x][channel] * (1.0 - alpha) + overlay[x][channel] * alpha);
            }
        }
    }
    return output;
}

}

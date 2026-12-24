#include "text_smoother.h"

#include <algorithm>
#include <utility>

namespace ppocr {
namespace {

constexpr int64_t kMaxAgeMs = 1000;
constexpr float kMinIou     = 0.5f;

struct Rect {
    float x1, y1, x2, y2;
};

Rect bounds(const SmootherLine& line) {
    const auto& p = line.points;
    return {std::min({p[0][0], p[1][0], p[2][0], p[3][0]}), std::min({p[0][1], p[1][1], p[2][1], p[3][1]}),
            std::max({p[0][0], p[1][0], p[2][0], p[3][0]}), std::max({p[0][1], p[1][1], p[2][1], p[3][1]})};
}

float iou(const SmootherLine& a, const SmootherLine& b) {
    const Rect r = bounds(a), s = bounds(b);
    const float inter = std::max(0.0f, std::min(r.x2, s.x2) - std::max(r.x1, s.x1)) *
                        std::max(0.0f, std::min(r.y2, s.y2) - std::max(r.y1, s.y1));
    const float total = (r.x2 - r.x1) * (r.y2 - r.y1) + (s.x2 - s.x1) * (s.y2 - s.y1) - inter;
    return total > 0.0f ? inter / total : 0.0f;
}

std::vector<std::string> characters(const std::string& utf8) {
    std::vector<std::string> out;
    for (char c : utf8) {
        const bool continuation = (static_cast<unsigned char>(c) & 0xC0) == 0x80;
        if (continuation && !out.empty()) {
            out.back() += c;
        } else {
            out.emplace_back(1, c);
        }
    }
    return out;
}

size_t edit_distance(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    std::vector<size_t> row(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) row[j] = j;
    for (size_t i = 1; i <= a.size(); ++i) {
        size_t diagonal = row[0];
        row[0]          = i;
        for (size_t j = 1; j <= b.size(); ++j) {
            const size_t above = row[j];
            row[j]             = std::min({above + 1, row[j - 1] + 1, diagonal + (a[i - 1] != b[j - 1] ? 1 : 0)});
            diagonal           = above;
        }
    }
    return row.back();
}

std::string digits(const std::string& text) {
    std::string out;
    for (char c : text) {
        if (c >= '0' && c <= '9') out += c;
    }
    return out;
}

bool is_misreading(const SmootherLine& line, const SmootherLine& shown) {
    if (line.text.empty()) return true;
    if (line.confidence >= shown.confidence || digits(line.text) != digits(shown.text)) return false;
    const auto a = characters(line.text), b = characters(shown.text);
    return edit_distance(a, b) <= std::max(a.size(), b.size()) / 5;
}

}  // namespace

void TextSmoother::apply(std::vector<SmootherLine>& lines, int64_t now_ms) {
    if (now_ms < last_ms_ || now_ms - last_ms_ > kMaxAgeMs) shown_.clear();

    std::vector<Shown> shown;
    for (auto& line : lines) {
        const Shown* before = nullptr;
        float overlap       = kMinIou;
        for (const auto& candidate : shown_) {
            const float value = iou(line, candidate.line);
            if (value >= overlap) {
                overlap = value;
                before  = &candidate;
            }
        }
        Shown now{line, false};
        if (before && !before->held && !before->line.text.empty() && line.text != before->line.text &&
            is_misreading(line, before->line)) {
            line.text           = before->line.text;
            now.line.text       = before->line.text;
            now.line.confidence = before->line.confidence;
            now.held            = true;
        }
        shown.push_back(std::move(now));
    }
    shown_   = std::move(shown);
    last_ms_ = now_ms;
}

}  // namespace ppocr

#ifndef _TEXT_SMOOTHER_H_
#define _TEXT_SMOOTHER_H_

#include <cstdint>
#include <string>
#include <vector>

namespace ppocr {

struct SmootherLine {
    float points[4][2];
    std::string text;  // UTF-8
    float confidence;  // of this frame's reading
};

// Hides single-frame misreadings without reporting text that is gone.
//
// The previous text is kept only for a line in the same place, for one frame,
// and only if that frame is recent. It is kept when the line could not be read,
// or when the new reading is less certain and differs by a few characters other
// than digits. A changed digit is always published at once: a serial number
// that flickers is better than one that is wrong.
class TextSmoother {
public:
    // Replaces the text of misread lines. Confidence stays that of this frame.
    void apply(std::vector<SmootherLine>& lines, int64_t now_ms);

private:
    struct Shown {
        SmootherLine line;  // confidence of the reading that produced the text
        bool held;
    };

    std::vector<Shown> shown_;
    int64_t last_ms_ = 0;
};

}  // namespace ppocr

#endif  // _TEXT_SMOOTHER_H_

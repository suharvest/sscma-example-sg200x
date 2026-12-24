// Text that changes on screen has to change in the output.
#include "text_smoother.h"

#include <cstdio>

using ppocr::SmootherLine;
using Texts = std::vector<std::string>;

static const float kTop = 100, kMiddle = 200, kBottom = 300;
static int failures = 0;

struct Line {
    float y;
    const char* text;
    float confidence;
};

struct Screen {
    ppocr::TextSmoother smoother;
    int64_t now = 10000;
    std::vector<SmootherLine> last;

    Texts show(const std::vector<Line>& input, int64_t after_ms = 500) {
        now += after_ms;
        last.clear();
        for (const auto& l : input) {
            last.push_back({{{50, l.y}, {350, l.y}, {350, l.y + 30}, {50, l.y + 30}}, l.text, l.confidence});
        }
        smoother.apply(last, now);
        Texts out;
        for (const auto& l : last) out.push_back(l.text);
        return out;
    }
};

static void check(const char* name, const Texts& got, const Texts& want) {
    if (got == want) return;
    ++failures;
    std::printf("FAIL %s\n", name);
    for (size_t i = 0; i < got.size() || i < want.size(); ++i) {
        std::printf("  got '%s' want '%s'\n", i < got.size() ? got[i].c_str() : "-", i < want.size() ? want[i].c_str() : "-");
    }
}

int main() {
    {
        Screen s;
        s.show({{kTop, "ORDER-88412-REV", 0.95f}, {kMiddle, "检验合格", 0.95f}});
        check("new screen, same number of lines", s.show({{kTop, "VIN LSVAA4182E", 0.8f}, {kMiddle, "高压危险", 0.8f}}),
              {"VIN LSVAA4182E", "高压危险"});
    }
    {
        Screen s;
        s.show({{kTop, "CONVEYOR STOPPED", 0.95f}});
        check("text stays with its position", s.show({{kBottom, "CONVEYOR STOPPEO", 0.6f}}), {"CONVEYOR STOPPEO"});
    }
    {
        Screen s;
        s.show({{kTop, "SN20261224-0031", 0.95f}});
        check("changed digit at once", s.show({{kTop, "SN20261224-0032", 0.7f}}), {"SN20261224-0032"});
    }
    {
        Screen s;
        s.show({{kTop, "BATCH CODE ABCDEF", 0.95f}});
        s.show({{kTop, "BATCH CODE ABCDEG", 0.7f}});
        check("changed letter by the second frame", s.show({{kTop, "BATCH CODE ABCDEG", 0.7f}}), {"BATCH CODE ABCDEG"});
    }
    {
        Screen s;
        s.show({{kTop, "仓库三号货架检验合格", 0.95f}});
        check("single misread frame", s.show({{kTop, "仓库三号货架检验台格", 0.6f}}), {"仓库三号货架检验合格"});
        if (s.last[0].confidence != 0.6f) {
            ++failures;
            std::printf("FAIL confidence has to be that of the frame\n");
        }
        check("readings that keep changing", s.show({{kTop, "仓库三号货架检验含格", 0.6f}}), {"仓库三号货架检验含格"});
    }
    {
        Screen s;
        s.show({{kTop, "CONVEYOR RUNNING", 0.95f}});
        check("unreadable once", s.show({{kTop, "", 0.1f}}), {"CONVEYOR RUNNING"});
        check("unreadable twice", s.show({{kTop, "", 0.1f}}), {""});
        check("unreadable three times", s.show({{kTop, "", 0.1f}}), {""});
    }
    {
        Screen s;
        s.show({{kTop, "CONVEYOR RUNNING", 0.95f}});
        check("nothing is kept across a gap", s.show({{kTop, "", 0.1f}}, 30000), {""});
    }
    {
        Screen s;
        s.show({{kTop, "CONVEYOR RUNNING", 0.95f}, {kMiddle, "LINE A", 0.95f}});
        check("line disappears", s.show({{kMiddle, "LINE A", 0.95f}}), {"LINE A"});
        s.show({});
        check("nothing is kept after an empty frame", s.show({{kMiddle, "", 0.1f}}), {""});
    }
    std::printf(failures ? "%d failed\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}

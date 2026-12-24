// A person walking at a constant speed must read the same speed when the
// detector misses some frames.
#include "person_tracker.h"

#include <cstdio>

using namespace TRACKER_NAMESPACE;

namespace {

constexpr float kFps = 15.0f;
constexpr float kStep = 0.006f;                  // of the frame width, per frame
constexpr float kWalkPxS = kStep * 640 * kFps;   // 57.6 px/s

template <typename Seen>
bool walk(const char* name, int frames, float min_final_speed, Seen seen) {
    PersonTracker tracker;
    float top = 0.0f, last = 0.0f;
    int last_id = 0;
    for (int i = 0; i < frames; ++i) {
        decltype(TrackedPerson::detection) person{0.1f + kStep * i, 0.5f, 0.12f, 0.4f, 0.9f, 0};
        if (!seen(i)) {
            tracker.update({}, (i + 1) / kFps);
            continue;
        }
        for (const auto& p : tracker.update({person}, (i + 1) / kFps)) {
            last = p.speed_px_s;
            top = last > top ? last : top;
            last_id = p.track_id;
        }
    }
    const bool ok = top <= kWalkPxS * 1.001f && last >= min_final_speed && last_id == 0;
    std::printf("%s  %s: top %.1f, final %.1f px/s, walking at %.1f, id %d\n",
                ok ? "PASS" : "FAIL", name, top, last, kWalkPxS, last_id);
    return ok;
}

}  // namespace

int main() {
    // The yolo-detector tracker has no sudden-start boost, so it approaches the
    // real speed more slowly; the lower bounds allow for that.
    bool ok = walk("one gap of 5 frames", 60, 0.9f * kWalkPxS,
                   [](int i) { return i < 30 || i >= 35; });
    ok &= walk("every third frame detected", 121, 0.9f * kWalkPxS,
               [](int i) { return i % 3 == 0; });
    return ok ? 0 : 1;
}

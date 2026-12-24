// Host-only tests for the liveness v2 temporal core and the calibration writer.
//
// No SSCMA, no CVI, no OpenCV, no camera. Build and run with:
//   cmake -S tests -B tests/build && cmake --build tests/build && ctest --test-dir tests/build

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "liveness_capture_writer.h"
#include "json.hpp"
#include "liveness_temporal.h"

using namespace face_recognition;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_failures;                                                      \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond   \
                      << std::endl;                                            \
        }                                                                      \
    } while (0)

#define CHECK_EQ_STR(a, b)                                                     \
    do {                                                                       \
        ++g_checks;                                                            \
        const std::string _a = (a);                                            \
        const std::string _b = (b);                                            \
        if (_a != _b) {                                                        \
            ++g_failures;                                                      \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  got '"    \
                      << _a << "' want '" << _b << "'" << std::endl;           \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                  \
    do {                                                                       \
        ++g_checks;                                                            \
        const double _a = (a), _b = (b);                                       \
        if (!(std::fabs(_a - _b) <= (eps))) {                                  \
            ++g_failures;                                                      \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  got "     \
                      << _a << " want " << _b << " +/- " << (eps) << std::endl; \
        }                                                                      \
    } while (0)

static void run(const char* name, void (*fn)()) {
    const int before = g_failures;
    fn();
    std::cout << (g_failures == before ? "ok   " : "FAIL ") << name << std::endl;
}

// A neutral five-point face: eyes, nose, mouth corners, roughly to scale for a
// 100 px face.
static Landmarks5 baseFace() {
    Landmarks5 k;
    k[0] = {130.f, 130.f};  // left eye
    k[1] = {170.f, 130.f};  // right eye
    k[2] = {150.f, 155.f};  // nose
    k[3] = {135.f, 175.f};  // left mouth
    k[4] = {165.f, 175.f};  // right mouth
    return k;
}

static Landmarks5 transform(const Landmarks5& in, float scale, float deg, float tx, float ty) {
    const float rad = deg * 3.14159265358979f / 180.f;
    const float c = std::cos(rad) * scale, s = std::sin(rad) * scale;
    Landmarks5 out;
    for (int i = 0; i < 5; ++i) {
        const float x = in[i].x - 150.f, y = in[i].y - 150.f;
        out[i] = {150.f + c * x - s * y + tx, 150.f + s * x + c * y + ty};
    }
    return out;
}

// ---------------------------------------------------------------------------
// Motion
// ---------------------------------------------------------------------------

// A rigid translate/rotate/scale sequence is exactly what the similarity fit
// removes. A face merely walking toward the camera must not read as "motion".
static void test_motion_rigid_is_removed() {
    LivenessConfig cfg;
    LivenessState st;
    const Landmarks5 base = baseFace();
    MotionFeatures m;
    for (int i = 0; i < 12; ++i) {
        const Landmarks5 k = transform(base, 1.f + 0.02f * i, 3.f * i, 5.f * i, -2.f * i);
        m = updateMotion(st, 100ull * i, k, 100.f, cfg);
    }
    CHECK(m.valid);
    CHECK(m.residual < 1e-4f);
    CHECK_NEAR(m.score, 0.0, 1e-6);
}

// Fewer than kMinMotionSamples observations yields no verdict at all.
static void test_motion_needs_window() {
    LivenessConfig cfg;
    LivenessState st;
    const Landmarks5 base = baseFace();
    for (int i = 0; i < kMinMotionSamples - 1; ++i) {
        const MotionFeatures m = updateMotion(st, 100ull * i, base, 100.f, cfg);
        CHECK(!m.valid);
    }
    const MotionFeatures m = updateMotion(st, 100ull * (kMinMotionSamples - 1), base, 100.f, cfg);
    CHECK(m.valid);
}

// Independent per-point jitter produces residual but near-zero correlation, and
// the structure gate must keep the score at the floor. This is pitfall 1: a
// residual-only threshold would call detector noise "motion".
static void test_motion_uncorrelated_jitter_scores_low() {
    LivenessConfig cfg;
    // The synthetic +-0.8 px jitter sits just above the pre-calibration floor;
    // pin it so the calibrated default (0.006) does not swallow the case.
    cfg.motion_noise_floor = 0.003f;
    LivenessState st;
    const Landmarks5 base = baseFace();
    unsigned seed = 12345u;
    auto rnd = [&]() {
        seed = seed * 1103515245u + 12345u;
        return static_cast<float>((seed >> 16) % 2000) / 1000.f - 1.f;  // -1..1
    };
    MotionFeatures m;
    for (int i = 0; i < 16; ++i) {
        Landmarks5 k = base;
        for (int p = 0; p < 5; ++p) {
            k[p].x += rnd() * 0.8f;
            k[p].y += rnd() * 0.8f;
        }
        m = updateMotion(st, 100ull * i, k, 100.f, cfg);
    }
    CHECK(m.valid);
    CHECK(m.residual > cfg.motion_noise_floor);   // there IS displacement
    CHECK(m.correlation < cfg.correlation_high);  // but it is not structured
    CHECK(m.score < 0.5f);
}

// A localized deformation of the mouth points whose direction PERSISTS across
// frames is structured: consecutive residual vectors agree, correlation goes to
// ~1 and the score saturates. The amplitude here is exaggerated so the residual
// also clears the (uncalibrated) motion_high default in one test.
static void test_motion_structured_deformation_scores_high() {
    LivenessConfig cfg;
    LivenessState st;
    const Landmarks5 base = baseFace();
    MotionFeatures m;
    for (int i = 0; i < 16; ++i) {
        Landmarks5 k = base;
        k[3].y += 20.0f * i;
        k[4].y += 20.0f * i;
        m = updateMotion(st, 100ull * i, k, 100.f, cfg);
    }
    CHECK(m.valid);
    CHECK(m.residual > cfg.motion_high);
    CHECK(m.correlation > cfg.correlation_high);
    CHECK(m.score > 0.9f);
}

// Samples older than the window are evicted, and a backwards timestamp (clock
// reset) discards the window instead of fabricating a huge residual.
static void test_motion_window_eviction_and_time_gap() {
    LivenessConfig cfg;
    cfg.motion_window_sec = 1.0f;
    LivenessState st;
    const Landmarks5 base = baseFace();
    for (int i = 0; i < 20; ++i) updateMotion(st, 100ull * i, base, 100.f, cfg);
    CHECK(st.keypoints.size() <= 11);   // 1.0 s at 10 Hz, inclusive of both ends

    updateMotion(st, 10ull, base, 100.f, cfg);  // clock went backwards
    CHECK(st.keypoints.size() == 1);
}

// ---------------------------------------------------------------------------
// Blink
// ---------------------------------------------------------------------------

static void feedEar(LivenessState& st, const LivenessConfig& cfg, const std::vector<float>& ears,
                    std::vector<bool>* blinks = nullptr) {
    for (float e : ears) {
        const bool b = updateBlink(st, true, e, cfg);
        if (blinks) blinks->push_back(b);
    }
}

static const std::vector<float> kOpen{0.30f, 0.30f, 0.30f, 0.30f};

// open -> 1..3 closed -> open is a blink; the latch survives.
static void test_blink_short_closures() {
    LivenessConfig cfg;
    for (int n = 1; n <= 3; ++n) {
        LivenessState st;
        feedEar(st, cfg, kOpen);
        feedEar(st, cfg, std::vector<float>(n, 0.10f));
        CHECK(!st.blink_seen);
        std::vector<bool> blinks;
        feedEar(st, cfg, {0.30f}, &blinks);
        CHECK(st.blink_seen);
        CHECK(blinks.back());
    }
}

// Eyes that are narrow all the time still blink, and their jitter does not.
static void test_blink_is_relative_to_the_person() {
    LivenessConfig cfg;
    LivenessState st;
    feedEar(st, cfg, {0.22f, 0.21f, 0.22f, 0.20f, 0.22f, 0.21f, 0.23f, 0.20f, 0.22f});
    CHECK(!st.blink_seen);
    feedEar(st, cfg, {0.13f, 0.22f});
    CHECK(st.blink_seen);
}

// Eyes first seen closed, or only half open afterwards, have not blinked.
static void test_blink_needs_open_eyes_on_both_sides() {
    LivenessConfig cfg;
    LivenessState st;
    feedEar(st, cfg, kOpen);
    feedEar(st, cfg, {0.10f, 0.25f});
    CHECK(!st.blink_seen);
    feedEar(st, cfg, {0.30f});
    CHECK(st.blink_seen);
}

// A closure longer than blink_max_samples is not a blink, and reopening must
// not retroactively make it one.
static void test_blink_overlong_closure_is_not_a_blink() {
    LivenessConfig cfg;
    LivenessState st;
    feedEar(st, cfg, kOpen);
    feedEar(st, cfg, {0.10f, 0.10f, 0.10f, 0.10f, 0.30f});
    CHECK(!st.blink_seen);
    CHECK(st.closed_samples == 0);
    // A proper blink afterwards still registers.
    feedEar(st, cfg, {0.30f, 0.30f, 0.10f, 0.30f});
    CHECK(st.blink_seen);
}

// A skipped FaceMesh sample is not an open eye: it must not close out a dip.
static void test_blink_missing_samples_do_not_advance() {
    LivenessConfig cfg;
    LivenessState st;
    feedEar(st, cfg, kOpen);
    CHECK(!updateBlink(st, true, 0.10f, cfg));
    CHECK(st.closed_samples == 1);
    CHECK(!updateBlink(st, false, 0.f, cfg));   // FaceMesh skipped this frame
    CHECK(st.closed_samples == 1);
    CHECK(updateBlink(st, true, 0.30f, cfg));
    CHECK(st.blink_seen);
}

// ---------------------------------------------------------------------------
// Fusion
// ---------------------------------------------------------------------------

// Production arms the track on its first visible frame (main.cpp's
// sample_liveness), so first_seen_ms is set before any fusion happens. Tests
// that reason about the timeout have to do the same or elapsed is always 0.
static void arm(LivenessState& st) {
    st.started = true;
    st.first_seen_ms = 0;
}

static void moveFace(LivenessState& st, const LivenessConfig& cfg, bool moving = true) {
    st.motion.valid = true;
    st.motion.residual = moving ? cfg.motion_high : cfg.motion_noise_floor;
    st.motion.score = moving ? 1.f : 0.f;
}

static void test_fuse_pending_until_three_samples() {
    LivenessConfig cfg;
    LivenessState st;
    arm(st);
    for (int i = 0; i < 2; ++i) {
        updateTexture(st, 0.95f, cfg);
        const LivenessResult r = fuseLiveness(st, 100ull * i, cfg);
        CHECK_EQ_STR(r.decision, "pending");
        CHECK_EQ_STR(r.reason, "insufficient_samples");
        CHECK(!r.has_score);
    }
    updateTexture(st, 0.95f, cfg);
    const LivenessResult r = fuseLiveness(st, 5000ull, cfg);
    CHECK(r.reason != "insufficient_samples");
    CHECK(r.has_score);
}

static void test_fuse_ema() {
    LivenessConfig cfg;
    cfg.texture_ema_alpha = 0.5f;
    LivenessState st;
    updateTexture(st, 1.0f, cfg);
    CHECK_NEAR(st.texture_ema, 1.0, 1e-6);   // first sample seeds, not blends
    updateTexture(st, 0.0f, cfg);
    CHECK_NEAR(st.texture_ema, 0.5, 1e-6);
    updateTexture(st, 0.0f, cfg);
    CHECK_NEAR(st.texture_ema, 0.25, 1e-6);
    CHECK(st.texture_samples == 3);
}

// Texture the head rejects stays rejected, whatever the face does.
static void test_fuse_texture_veto_beats_blink_and_motion() {
    LivenessConfig cfg;
    LivenessState st;
    for (int i = 0; i < 3; ++i) updateTexture(st, 0.20f, cfg);
    st.blink_seen = true;
    moveFace(st, cfg);
    for (int i = 0; i < 10; ++i) {
        const LivenessResult r = fuseLiveness(st, 1000ull + 100ull * i, cfg);
        CHECK_EQ_STR(r.decision, "spoof");
        CHECK_EQ_STR(r.reason, "texture_spoof");
    }
}

// Good texture alone is never live, not even after the timeout, and it is not
// a spoof either: the verdict waits for movement or a blink.
static void test_fuse_texture_alone_is_never_live() {
    LivenessConfig cfg;
    LivenessState st;
    arm(st);
    for (int i = 0; i < 3; ++i) updateTexture(st, 0.99f, cfg);
    LivenessResult r = fuseLiveness(st, 500ull, cfg);
    CHECK_EQ_STR(r.decision, "pending");
    CHECK_EQ_STR(r.reason, "awaiting_motion");
    for (uint64_t t = 2500; t < 60000; t += 100) {
        r = fuseLiveness(st, t, cfg);
        CHECK_EQ_STR(r.decision, "pending");
        CHECK_EQ_STR(r.reason, "no_motion");
    }
    st.blink_seen = true;
    r = fuseLiveness(st, 60000ull, cfg);
    CHECK_EQ_STR(r.decision, "live");
}

// Two moving frames, a still one, two more: not consecutive, so no activity.
static void test_fuse_activity_needs_consecutive_frames() {
    LivenessConfig cfg;
    LivenessState st;
    arm(st);
    for (int i = 0; i < 3; ++i) updateTexture(st, 0.99f, cfg);
    uint64_t t = 3000;
    for (bool moving : {true, true, false, true, true}) {
        moveFace(st, cfg, moving);
        CHECK_EQ_STR(fuseLiveness(st, t += 100, cfg).decision, "pending");
    }
    CHECK_EQ_STR(fuseLiveness(st, t + 100, cfg).decision, "live");
}

// T_live / T_spoof hysteresis: once live, a score in the band stays live; only a
// drop below T_spoof flips it, and only a rise above T_live flips it back.
static void test_fuse_hysteresis() {
    LivenessConfig cfg;
    LivenessState st;
    arm(st);
    for (int i = 0; i < 3; ++i) updateTexture(st, 0.90f, cfg);
    st.has_activity = true;
    st.activity_ms = 3000;
    LivenessResult r = fuseLiveness(st, 3000ull, cfg);
    CHECK_EQ_STR(r.decision, "live");

    // Drift into the band (0.45 .. 0.65): stays live.
    st.texture_ema = 0.55f;
    r = fuseLiveness(st, 3100ull, cfg);
    CHECK_EQ_STR(r.decision, "live");

    // Below T_spoof: flips.
    st.texture_ema = 0.30f;
    r = fuseLiveness(st, 3200ull, cfg);
    CHECK_EQ_STR(r.decision, "spoof");

    // Back into the band: stays spoof.
    st.texture_ema = 0.50f;
    r = fuseLiveness(st, 3300ull, cfg);
    CHECK_EQ_STR(r.decision, "spoof");

    // Above T_live: flips back.
    st.texture_ema = 0.80f;
    r = fuseLiveness(st, 3400ull, cfg);
    CHECK_EQ_STR(r.decision, "live");
}

// Motion below the noise floor is ignored rather than dragging the score down.
static void test_fuse_motion_below_floor_is_ignored() {
    LivenessConfig cfg;
    LivenessState st;
    arm(st);
    for (int i = 0; i < 3; ++i) updateTexture(st, 0.90f, cfg);
    st.motion.valid = true;
    st.motion.residual = cfg.motion_noise_floor * 0.5f;
    st.motion.score = 0.f;
    const LivenessResult r = fuseLiveness(st, 3000ull, cfg);
    CHECK_EQ_STR(r.decision, "pending");
    CHECK_NEAR(r.score, 0.90, 1e-5);   // motion contributed no weight at all
}

// Usable motion participates with its configured weight.
static void test_fuse_motion_weighted() {
    LivenessConfig cfg;
    LivenessState st;
    for (int i = 0; i < 3; ++i) updateTexture(st, 0.80f, cfg);
    st.motion.valid = true;
    st.motion.residual = cfg.motion_high;
    st.motion.score = 1.0f;
    fuseLiveness(st, 300ull, cfg);
    fuseLiveness(st, 400ull, cfg);
    const LivenessResult r = fuseLiveness(st, 500ull, cfg);
    CHECK_EQ_STR(r.decision, "live");
    CHECK_EQ_STR(r.reason, "fused");
    CHECK_NEAR(r.score, 0.70 * 0.80 + 0.30 * 1.0, 1e-5);
    CHECK(r.has_motion);
}

// A truncated track is simply a fresh state: nothing leaks across.
static void test_track_retirement_is_a_fresh_state() {
    LivenessConfig cfg;
    LivenessState st;
    for (int i = 0; i < 3; ++i) updateTexture(st, 0.95f, cfg);
    st.blink_seen = true;
    CHECK_EQ_STR(fuseLiveness(st, 3000ull, cfg).decision, "live");

    st = LivenessState{};   // what erasing the map entry does
    const LivenessResult r = fuseLiveness(st, 4000ull, cfg);
    CHECK_EQ_STR(r.decision, "pending");
    CHECK(!r.blink);
    CHECK(!r.has_texture);
}

// The same sequences run against the Python implementation of this rule; both
// must give the listed verdict on every frame.
static void test_shared_door_samples() {
    std::ifstream f(DOOR_SAMPLES);
    const nlohmann::json doc = nlohmann::json::parse(f);
    const LivenessConfig cfg;
    for (const auto& c : doc["cases"]) {
        std::vector<std::string> want;
        for (const auto& run : c["expect"]) want.insert(want.end(), run[1].get<int>(), run[0]);
        CHECK(want.size() == c["frames"].size());
        LivenessState st;
        arm(st);
        for (size_t i = 0; i < want.size(); ++i) {
            const auto& fr = c["frames"][i];
            const uint64_t now = fr[0];
            Landmarks5 k;
            for (int p = 0; p < 5; ++p) k[p] = {fr[1][2 * p], fr[1][2 * p + 1]};
            updateMotion(st, now, k, doc["face_px"], cfg);
            updateBlink(st, !fr[3].is_null(), fr[3].is_null() ? 0.f : fr[3].get<float>(), cfg);
            updateTexture(st, fr[2], cfg);
            const std::string got = fuseLiveness(st, now, cfg).decision;
            CHECK_EQ_STR(got, want[i]);
            if (got != want[i]) {
                std::cerr << "  in: " << c["name"] << " frame " << i << std::endl;
                break;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Capture writer
// ---------------------------------------------------------------------------

static void test_capture_label_and_bounds() {
    LivenessCaptureWriter w;
    std::string err;
    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") +
                             "/liveness_capture_test.jsonl";
    std::remove(path.c_str());

    CHECK(!w.start(path, "hologram", 5, 60, 0, &err));   // bad label
    CHECK(!w.active());
    CHECK(w.start(path, "real", 999, 60, 0, &err));      // clamped to the maximum
    CHECK(w.seconds() == 60);
    CHECK(!w.start(path, "real", 5, 60, 0, &err));       // already running
    w.stop();

    CHECK(w.start(path, "print", 0, 60, 0, &err));       // clamped up to 1
    CHECK(w.seconds() == 1);
    w.stop();
}

static void test_capture_row_nulls_and_append() {
    CaptureRow row;
    row.has_v2 = true;
    row.p_tex_v2 = 0.73f;
    row.has_v1se = false;      // single-model fallback
    row.has_motion = false;    // window not filled yet
    row.has_ear = false;       // FaceMesh skipped this frame
    row.blink = false;
    row.face_px_size = 118.f;
    row.track_id = 7;
    row.ts = 1788680000.125;
    const std::string s = LivenessCaptureWriter::formatRow(row, "real");
    CHECK(s.find("\"P_tex_v1se\":null") != std::string::npos);
    CHECK(s.find("\"motion_residual\":null") != std::string::npos);
    CHECK(s.find("\"correlation\":null") != std::string::npos);
    CHECK(s.find("\"EAR\":null") != std::string::npos);
    CHECK(s.find("\"track_id\":7") != std::string::npos);
    CHECK(s.find("\"label\":\"real\"") != std::string::npos);
    CHECK(s.find("\"ts\":1788680000.125") != std::string::npos);
    CHECK(s.back() == '\n');
    // Never records pixels, embeddings or names.
    CHECK(s.find("name") == std::string::npos);

    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") +
                             "/liveness_capture_rows.jsonl";
    std::remove(path.c_str());
    LivenessCaptureWriter w;
    std::string err;
    CHECK(!w.append(row, &err));   // appending while stopped is an error
    CHECK(w.start(path, "real", 2, 60, 1000, &err));
    for (int i = 0; i < 3; ++i) CHECK(w.append(row, &err));
    CHECK(w.rows() == 3);
    CHECK(!w.expired(2000));
    CHECK(w.expired(3000));
    w.stop();

    std::ifstream in(path);
    int lines = 0;
    std::string line;
    while (std::getline(in, line)) ++lines;
    CHECK(lines == 3);

    // Append, never truncate: a second session adds to the same file.
    CHECK(w.start(path, "screen", 2, 60, 0, &err));
    CHECK(w.append(row, &err));
    w.stop();
    std::ifstream in2(path);
    lines = 0;
    std::string last;
    while (std::getline(in2, line)) {
        if (!line.empty()) last = line;
        ++lines;
    }
    CHECK(lines == 4);
    CHECK(last.find("\"label\":\"screen\"") != std::string::npos);
    std::remove(path.c_str());
}

int main() {
    run("motion_rigid_is_removed", test_motion_rigid_is_removed);
    run("motion_needs_window", test_motion_needs_window);
    run("motion_uncorrelated_jitter_scores_low", test_motion_uncorrelated_jitter_scores_low);
    run("motion_structured_deformation_scores_high",
        test_motion_structured_deformation_scores_high);
    run("motion_window_eviction_and_time_gap", test_motion_window_eviction_and_time_gap);
    run("blink_short_closures", test_blink_short_closures);
    run("blink_is_relative_to_the_person", test_blink_is_relative_to_the_person);
    run("blink_needs_open_eyes_on_both_sides", test_blink_needs_open_eyes_on_both_sides);
    run("blink_overlong_closure_is_not_a_blink", test_blink_overlong_closure_is_not_a_blink);
    run("blink_missing_samples_do_not_advance", test_blink_missing_samples_do_not_advance);
    run("fuse_pending_until_three_samples", test_fuse_pending_until_three_samples);
    run("fuse_ema", test_fuse_ema);
    run("fuse_texture_veto_beats_blink_and_motion", test_fuse_texture_veto_beats_blink_and_motion);
    run("fuse_texture_alone_is_never_live", test_fuse_texture_alone_is_never_live);
    run("fuse_activity_needs_consecutive_frames", test_fuse_activity_needs_consecutive_frames);
    run("shared_door_samples", test_shared_door_samples);
    run("fuse_hysteresis", test_fuse_hysteresis);
    run("fuse_motion_below_floor_is_ignored", test_fuse_motion_below_floor_is_ignored);
    run("fuse_motion_weighted", test_fuse_motion_weighted);
    run("track_retirement_is_a_fresh_state", test_track_retirement_is_a_fresh_state);
    run("capture_label_and_bounds", test_capture_label_and_bounds);
    run("capture_row_nulls_and_append", test_capture_row_nulls_and_append);

    std::cout << (g_failures ? "FAILED " : "PASSED ") << (g_checks - g_failures) << "/"
              << g_checks << " checks" << std::endl;
    return g_failures ? 1 : 0;
}

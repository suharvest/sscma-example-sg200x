#include "parking_profiles.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "vb/json.h"

namespace vision_edge {

using vb::Json;

bool parse_parking_output_json(const std::string& output_json, OutputCfg& out, std::string& err) {
    Json o;
    try { o = Json::parse(output_json); } catch (const std::exception& e) {
        err = std::string("output JSON error: ") + e.what(); return false;
    }
    static const std::set<std::string> kCountKeys = {
        "site_id", "camera_id", "entrance_id", "in_direction", "capacity",
        "initial_occupancy", "count_directions", "state_file"
    };
    static const std::set<std::string> kSlotKeys = {
        "site_id", "camera_id", "state_file", "publish_on_change", "heartbeat_s", "unknown_after_s"
    };
    static const std::set<std::string> kAllParkingKeys = {
        "site_id", "camera_id", "entrance_id", "in_direction", "capacity",
        "initial_occupancy", "count_directions", "state_file",
        "publish_on_change", "heartbeat_s", "unknown_after_s"
    };
    static const std::set<std::string> kNonParkingOnlyKeys = {"publish_hz", "topic_template"};
    const bool is_cnt = out.profile == OutputProfile::ParkingCountingV1;
    const bool is_slt = out.profile == OutputProfile::ParkingSlotsV1;
    for (auto it = o.begin(); it != o.end(); ++it) {
        if ((is_cnt || is_slt) && kNonParkingOnlyKeys.count(it.key())) {
            err = "app.options.output." + it.key() + ": not supported for parking profiles"; return false;
        }
        if (!kAllParkingKeys.count(it.key())) continue;
        if (!is_cnt && !is_slt) {
            err = "app.options.output." + it.key() + ": only valid for parking profiles"; return false;
        }
        if (is_cnt && !kCountKeys.count(it.key())) {
            err = "app.options.output." + it.key() + ": invalid for parking_counting_v1"; return false;
        }
        if (is_slt && !kSlotKeys.count(it.key())) {
            err = "app.options.output." + it.key() + ": invalid for parking_slots_v1"; return false;
        }
    }
    if (!is_cnt && !is_slt) return true;
    auto req_str = [&](const char* k, std::string& dst) {
        if (!o.contains(k)) return true;
        if (!o.at(k).is_string()) { err = std::string("output.") + k + ": must be a string"; return false; }
        dst = o.at(k).get<std::string>(); return true;
    };
    auto req_int = [&](const char* k, int lo, int hi, int& dst) {
        if (!o.contains(k)) return true;
        if (!o.at(k).is_number_integer()) { err = std::string("output.") + k + ": must be an integer"; return false; }
        const long long v = o.at(k).get<long long>();
        if (v < lo || v > hi) { err = std::string("output.") + k + ": out of range"; return false; }
        dst = static_cast<int>(v); return true;
    };
    auto req_dbl = [&](const char* k, double lo, double hi, double& dst) {
        if (!o.contains(k)) return true;
        if (!o.at(k).is_number()) { err = std::string("output.") + k + ": must be a number"; return false; }
        const double v = o.at(k).get<double>();
        if (!std::isfinite(v) || v < lo || v > hi) { err = std::string("output.") + k + ": out of range"; return false; }
        dst = v; return true;
    };
    auto& p = out.parking;
    if (!req_str("site_id", p.site_id) || !req_str("camera_id", p.camera_id) ||
        !req_str("entrance_id", p.entrance_id) || !req_str("in_direction", p.in_direction) ||
        !req_str("state_file", p.state_file) || !req_int("capacity", 0, 1000000, p.capacity) ||
        !req_int("initial_occupancy", 0, 1000000, p.initial_occupancy) ||
        !req_dbl("heartbeat_s", 1.0, 3600.0, p.heartbeat_s) ||
        !req_dbl("unknown_after_s", 1.0, 600.0, p.unknown_after_s)) return false;
    if (p.in_direction != "forward" && p.in_direction != "backward") {
        err = "output.in_direction: must be 'forward' or 'backward'"; return false;
    }
    if (o.contains("publish_on_change")) {
        if (!o.at("publish_on_change").is_boolean()) { err = "output.publish_on_change: must be a boolean"; return false; }
        p.publish_on_change = o.at("publish_on_change").get<bool>();
    }
    if (o.contains("count_directions")) {
        const auto& cd = o.at("count_directions");
        if (!cd.is_array() || cd.empty()) { err = "output.count_directions: non-empty array required"; return false; }
        p.count_directions.clear();
        for (const auto& el : cd) {
            if (!el.is_string()) { err = "output.count_directions: strings only"; return false; }
            const std::string d = el.get<std::string>();
            if (d != "in" && d != "out") { err = "output.count_directions: only 'in' or 'out'"; return false; }
            if (std::find(p.count_directions.begin(), p.count_directions.end(), d) == p.count_directions.end()) {
                p.count_directions.push_back(d);
            }
        }
    }
    return true;
}

bool validate_parking_cross_fields(AppConfig& cfg, std::string& err) {
    const auto prof = cfg.app.output.profile;
    if (prof != OutputProfile::ParkingCountingV1 && prof != OutputProfile::ParkingSlotsV1) return true;
    auto& p = cfg.app.output.parking;
    if (!is_valid_parking_id(p.site_id)) {
        err = "parking profile: output.site_id must match ^[a-z0-9-]{1,32}$"; return false;
    }
    if (p.state_file.empty()) {
        err = "parking profile: output.state_file is required for monotonic seq persistence"; return false;
    }
    if (!cfg.mqtt.enabled) {
        err = "parking profile requires mqtt.enabled=true"; return false;
    }
    if (cfg.mqtt.queue_limit < 16) {
        err = "parking profile requires mqtt.queue_limit >= 16 so status cannot evict retained state"; return false;
    }
    if (!cfg.mqtt.password_file.empty() && p.state_file == cfg.mqtt.password_file) {
        err = "parking profile: output.state_file must not alias mqtt.password_file"; return false;
    }
    std::string dir, base;
    if (!split_state_dir_base(p.state_file, dir, base)) {
        err = "parking profile: output.state_file must be a valid file path"; return false;
    }
    if (prof == OutputProfile::ParkingSlotsV1) {
        if (!p.camera_id.empty() && p.camera_id != cfg.stream.stream_id) {
            err = "parking_slots_v1: camera_id must equal stream_id per slots.schema.json"; return false;
        }
        p.camera_id = cfg.stream.stream_id;
        if (!is_valid_parking_id(p.camera_id)) {
            err = "parking_slots_v1: stream_id must match ^[a-z0-9-]{1,32}$"; return false;
        }
        int sc_count = 0;
        for (const auto& a : cfg.stream.analyzers) if (a.name == "slot_coverage") ++sc_count;
        if (sc_count != 1) {
            err = "parking_slots_v1 requires exactly one 'slot_coverage' analyzer"; return false;
        }
    } else {
        if (p.camera_id.empty()) p.camera_id = !p.entrance_id.empty() ? p.entrance_id : cfg.device_id;
        if (!is_valid_parking_id(p.camera_id)) {
            err = "parking_counting_v1: camera_id/entrance_id/device_id must match ^[a-z0-9-]{1,32}$"; return false;
        }
        if (!cfg.tracker.enabled) { err = "parking_counting_v1 requires tracker.enabled=true"; return false; }
        int lc_count = 0;
        std::string lc_json;
        for (const auto& a : cfg.stream.analyzers) {
            if (a.name == "line_cross") { ++lc_count; lc_json = a.config_json; }
        }
        if (lc_count != 1) {
            err = "parking_counting_v1 requires exactly one 'line_cross' analyzer"; return false;
        }
        try {
            Json lj = Json::parse(lc_json);
            if (!lj.is_object() || !lj.contains("lines") || !lj.at("lines").is_array()) {
                err = "parking_counting_v1: line_cross requires a 'lines' array"; return false;
            }
            const auto& lines = lj.at("lines");
            if (lines.empty() || lines.size() > 64) {
                err = "parking_counting_v1: line_cross lines count must be in [1, 64]"; return false;
            }
            struct Seg { float ax, ay, bx, by; };
            std::vector<Seg> seen;
            for (const auto& l : lines) {
                if (!l.is_object() || !l.contains("a") || !l.contains("b")) {
                    err = "parking_counting_v1: invalid line_cross line object"; return false;
                }
                if (l.contains("id") && !l.at("id").is_string()) {
                    err = "parking_counting_v1: line_cross line id must be a string"; return false;
                }
                const auto& pa = l.at("a"); const auto& pb = l.at("b");
                if (!pa.is_array() || pa.size() != 2 || !pb.is_array() || pb.size() != 2 ||
                    !pa[0].is_number() || !pa[1].is_number() || !pb[0].is_number() || !pb[1].is_number()) {
                    err = "parking_counting_v1: line_cross endpoints must be 2-number arrays"; return false;
                }
                Seg s{static_cast<float>(pa[0].get<double>()), static_cast<float>(pa[1].get<double>()),
                      static_cast<float>(pb[0].get<double>()), static_cast<float>(pb[1].get<double>())};
                if (!std::isfinite(s.ax) || !std::isfinite(s.ay) || !std::isfinite(s.bx) || !std::isfinite(s.by)) {
                    err = "parking_counting_v1: line_cross endpoints must be finite float values"; return false;
                }
                // Compare both orientations directly within tolerance (avoids ordering-boundary discontinuity).
                auto near = [](float a, float b) { return std::fabs(a - b) < 1e-6f; };
                for (const auto& prev : seen) {
                    const bool fwd = near(s.ax, prev.ax) && near(s.ay, prev.ay) && near(s.bx, prev.bx) && near(s.by, prev.by);
                    const bool rev = near(s.ax, prev.bx) && near(s.ay, prev.by) && near(s.bx, prev.ax) && near(s.by, prev.ay);
                    if (fwd || rev) {
                        err = "parking_counting_v1: duplicate line_cross segment geometry"; return false;
                    }
                }
                seen.push_back(s);
            }
        } catch (...) {
            err = "parking_counting_v1: invalid line_cross config JSON"; return false;
        }
    }
    if (cfg.mqtt.topic_root.empty()) cfg.mqtt.topic_root = p.site_id + "/parking/" + p.camera_id;
    return true;
}

}  // namespace vision_edge

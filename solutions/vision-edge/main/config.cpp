#include "config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <set>

#include "parking_profiles.h"
#include "vb/json.h"

namespace vision_edge {
namespace {

using vb::Json;

bool has_only_keys(const Json& obj, const std::set<std::string>& allowed,
                   const char* ctx, std::string& err) {
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        if (!allowed.count(it.key())) {
            err = std::string(ctx) + ": unknown key '" + it.key() + "'";
            return false;
        }
    }
    return true;
}

bool read_str(const Json& obj, const char* key, std::string& out, bool required,
              const char* ctx, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) {
        if (required) {
            err = std::string(ctx) + ": missing required string '" + key + "'";
            return false;
        }
        return true;
    }
    if (!it->is_string()) {
        err = std::string(ctx) + "." + key + ": must be a string";
        return false;
    }
    out = it->get<std::string>();
    return true;
}

bool read_bool(const Json& obj, const char* key, bool& out,
               const char* ctx, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end()) return true;
    if (!it->is_boolean()) {
        err = std::string(ctx) + "." + key + ": must be a boolean";
        return false;
    }
    out = it->get<bool>();
    return true;
}

bool read_int(const Json& obj, const char* key, int& out, int lo, int hi,
              const char* ctx, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return true;
    if (!it->is_number_integer()) {
        err = std::string(ctx) + "." + key + ": must be an integer";
        return false;
    }
    long long v = it->get<long long>();
    if (v < lo || v > hi) {
        err = std::string(ctx) + "." + key + ": out of range [" +
              std::to_string(lo) + ", " + std::to_string(hi) + "]";
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool read_double(const Json& obj, const char* key, double& out, double lo,
                 double hi, const char* ctx, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return true;
    if (!it->is_number()) {
        err = std::string(ctx) + "." + key + ": must be a number";
        return false;
    }
    double v = it->get<double>();
    if (!std::isfinite(v) || v < lo || v > hi) {
        err = std::string(ctx) + "." + key + ": out of range";
        return false;
    }
    out = v;
    return true;
}

bool read_int_array(const Json& obj, const char* key, std::vector<int>& out,
                    int lo, int hi, const char* ctx, std::string& err) {
    auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return true;
    if (!it->is_array()) {
        err = std::string(ctx) + "." + key + ": must be an array of integers";
        return false;
    }
    out.clear();
    for (const auto& el : *it) {
        if (!el.is_number_integer()) {
            err = std::string(ctx) + "." + key + ": elements must be integers";
            return false;
        }
        long long v = el.get<long long>();
        if (v < lo || v > hi) {
            err = std::string(ctx) + "." + key + ": element out of range";
            return false;
        }
        out.push_back(static_cast<int>(v));
    }
    return true;
}

bool parse_output_profile(const std::string& name, OutputProfile& out, std::string& err) {
    if (name == "vb_default") { out = OutputProfile::VbDefault; return true; }
    if (name == "fire_smoke_v1") { out = OutputProfile::FireSmokeV1; return true; }
    if (name == "esk_hub_v1") { out = OutputProfile::EskHubV1; return true; }
    if (name == "esk_device_v1") { out = OutputProfile::EskDeviceV1; return true; }
    if (name == "parking_counting_v1") { out = OutputProfile::ParkingCountingV1; return true; }
    if (name == "parking_slots_v1") { out = OutputProfile::ParkingSlotsV1; return true; }
    err = "app.options.output.profile: unknown profile '" + name + "'";
    return false;
}

bool parse_backend(const Json& j, BackendConfig& b, std::string& err) {
    if (!j.is_object()) { err = "backend: must be an object"; return false; }
    if (!has_only_keys(j, {"name", "model_path", "model_sha256", "input_size",
                           "align", "score_threshold", "nms_threshold", "decoder"},
                       "backend", err)) return false;
    if (!read_str(j, "name", b.name, false, "backend", err)) return false;
    if (b.name != "cvi") {
        err = "backend.name: vision-edge (SG2002) only supports 'cvi', got '" + b.name + "'";
        return false;
    }
    if (!read_str(j, "model_path", b.model_path, true, "backend", err) || b.model_path.empty()) {
        if (err.empty()) err = "backend.model_path: must be non-empty";
        return false;
    }
    if (!read_str(j, "model_sha256", b.model_sha256, true, "backend", err)) return false;
    b.model_sha256 = to_lower_ascii(b.model_sha256);
    if (!is_valid_hex_sha256(b.model_sha256)) {
        err = "backend.model_sha256: required 64-char hex digest (fail-closed)";
        return false;
    }
    if (auto it = j.find("input_size"); it != j.end()) {
        if (!it->is_array() || it->size() != 2 || !(*it)[0].is_number_integer() ||
            !(*it)[1].is_number_integer()) {
            err = "backend.input_size: must be [width, height]";
            return false;
        }
        long long w = (*it)[0].get<long long>(), h = (*it)[1].get<long long>();
        if (w < 32 || w > 4096 || h < 32 || h > 4096) {
            err = "backend.input_size: dimensions out of range [32, 4096]";
            return false;
        }
        b.has_input_size = true;
        b.input_w = static_cast<int>(w);
        b.input_h = static_cast<int>(h);
    }
    std::string align_s = "center";
    if (!read_str(j, "align", align_s, false, "backend", err)) return false;
    if (align_s != "center") {
        err = "backend.align: SG2002 VPSS ASPECT_RATIO_AUTO only supports 'center'";
        return false;
    }
    b.align = 0;

    double st = b.score_threshold, nt = b.nms_threshold;
    if (!read_double(j, "score_threshold", st, 0.0, 1.0, "backend", err) ||
        !read_double(j, "nms_threshold", nt, 0.0, 1.0, "backend", err)) return false;
    b.score_threshold = static_cast<float>(st);
    b.nms_threshold = static_cast<float>(nt);
    if (auto it = j.find("decoder"); it != j.end()) {
        if (!it->is_object()) { err = "backend.decoder: must be an object"; return false; }
        if (!has_only_keys(*it, {"type", "num_classes", "reg_max", "strides"},
                           "backend.decoder", err)) return false;
        if (it->contains("type") && it->at("type").is_null()) {
            err = "backend.decoder.type: null not allowed";
            return false;
        }
        if (!read_str(*it, "type", b.decoder_type, false, "backend.decoder", err)) return false;
        static const std::set<std::string> kDec = {"auto", "yolov8_dfl", "yolov8", "yolo11", "yolo26"};
        if (!kDec.count(b.decoder_type)) {
            err = "backend.decoder.type: unsupported SSCMA detector decoder '" + b.decoder_type + "'";
            return false;
        }
        auto req_int = [&](const char* k, int lo, int hi, bool& has, int& val) {
            if (!it->contains(k)) return true;
            if (it->at(k).is_null()) { err = std::string("backend.decoder.") + k + ": null"; return false; }
            if (!read_int(*it, k, val, lo, hi, "backend.decoder", err)) return false;
            has = true; return true;
        };
        if (!req_int("num_classes", 1, 10000, b.has_num_classes, b.num_classes) ||
            !req_int("reg_max", 1, 64, b.has_reg_max, b.reg_max)) return false;
        if (it->contains("strides")) {
            if (it->at("strides").is_null() ||
                !read_int_array(*it, "strides", b.decoder_strides, 1, 128, "backend.decoder", err) ||
                b.decoder_strides.empty()) {
                if (err.empty()) err = "backend.decoder.strides: must be a non-empty integer array";
                return false;
            }
        }
    }
    return true;
}

bool parse_tracker(const Json& j, TrackerCfg& t, std::string& err) {
    if (!j.is_object()) { err = "tracker: must be an object"; return false; }
    if (!has_only_keys(j, {"enabled", "iou_threshold", "dist_threshold", "max_misses",
                           "max_lost_s", "min_hits", "class_aware", "anchor"}, "tracker", err)) {
        return false;
    }
    double iou = t.iou_threshold, dist = t.dist_threshold, lost = t.max_lost_s;
    if (!read_bool(j, "enabled", t.enabled, "tracker", err) ||
        !read_double(j, "iou_threshold", iou, 0.0, 1.0, "tracker", err) ||
        !read_double(j, "dist_threshold", dist, 1e-6, 10.0, "tracker", err) ||
        !read_int(j, "max_misses", t.max_misses, 0, 10000, "tracker", err) ||
        !read_double(j, "max_lost_s", lost, 0.0, 3600.0, "tracker", err) ||
        !read_int(j, "min_hits", t.min_hits, 1, 1000, "tracker", err) ||
        !read_bool(j, "class_aware", t.class_aware, "tracker", err) ||
        !read_str(j, "anchor", t.anchor, false, "tracker", err)) return false;
    if (t.anchor != "center" && t.anchor != "bottom_center") {
        err = "tracker.anchor: must be 'center' or 'bottom_center'";
        return false;
    }
    t.iou_threshold = static_cast<float>(iou);
    t.dist_threshold = static_cast<float>(dist);
    t.max_lost_s = static_cast<float>(lost);
    return true;
}

bool parse_mqtt(const Json& j, MqttCfg& m, std::string& err) {
    if (!j.is_object()) { err = "mqtt: must be an object"; return false; }
    if (!has_only_keys(j, {"enabled", "host", "port", "username", "password", "password_file",
                           "client_id", "topic_root", "status_interval_s",
                           "keepalive_s", "queue_limit"}, "mqtt", err)) return false;
    int qlim = static_cast<int>(m.queue_limit);
    if (!read_bool(j, "enabled", m.enabled, "mqtt", err) ||
        !read_str(j, "host", m.host, false, "mqtt", err) ||
        !read_int(j, "port", m.port, 1, 65535, "mqtt", err) ||
        !read_str(j, "username", m.username, false, "mqtt", err) ||
        !read_str(j, "password", m.password, false, "mqtt", err) ||
        !read_str(j, "password_file", m.password_file, false, "mqtt", err) ||
        !read_str(j, "client_id", m.client_id, false, "mqtt", err) ||
        !read_str(j, "topic_root", m.topic_root, false, "mqtt", err) ||
        !read_int(j, "status_interval_s", m.status_interval_s, 1, 3600, "mqtt", err) ||
        !read_int(j, "keepalive_s", m.keepalive_s, 1, 600, "mqtt", err) ||
        !read_int(j, "queue_limit", qlim, 1, 1024, "mqtt", err)) return false;
    if (!m.password.empty()) {
        err = "mqtt.password: inline password forbidden (exposed via supervisor getConfig); use mqtt.password_file or VE_MQTT_PASSWORD";
        return false;
    }
    m.queue_limit = static_cast<size_t>(qlim);
    return true;
}

bool parse_stream(const Json& j, StreamCfg& s, std::string& err) {
    if (!j.is_array() || j.size() != 1 || !j[0].is_object()) {
        err = "streams: vision-edge (SG2002) requires exactly 1 stream object";
        return false;
    }
    const Json& st = j[0];
    if (!has_only_keys(st, {"stream_id", "url", "options"}, "streams[0]", err)) return false;
    if (!read_str(st, "stream_id", s.stream_id, true, "streams[0]", err) ||
        !is_safe_mqtt_segment(s.stream_id)) {
        if (err.empty()) err = "streams[0].stream_id: invalid MQTT topic segment";
        return false;
    }
    if (!read_str(st, "url", s.url, true, "streams[0]", err) || s.url != "camera://vpss0") {
        if (err.empty()) err = "streams[0].url: only local 'camera://vpss0' is supported";
        return false;
    }
    auto opt_it = st.find("options");
    if (opt_it == st.end()) return true;
    if (!opt_it->is_object()) { err = "streams[0].options: must be an object"; return false; }
    if (!has_only_keys(*opt_it, {"max_fps", "classes_filter", "analyzers"},
                       "streams[0].options", err)) return false;
    if (!read_int(*opt_it, "max_fps", s.max_fps, 1, 30, "streams[0].options", err) ||
        !read_int_array(*opt_it, "classes_filter", s.classes_filter, 0, 10000,
                        "streams[0].options", err)) return false;
    if (auto anz = opt_it->find("analyzers"); anz != opt_it->end() && !anz->is_null()) {
        if (!anz->is_array()) { err = "streams[0].options.analyzers: must be an array"; return false; }
        for (const auto& item : *anz) {
            if (!item.is_object() || !has_only_keys(item, {"name", "config"}, "analyzer", err)) {
                if (err.empty()) err = "analyzer entry must be an object";
                return false;
            }
            AnalyzerCfg ac;
            if (!read_str(item, "name", ac.name, true, "analyzer", err) || ac.name.empty()) {
                if (err.empty()) err = "analyzer.name: must be non-empty";
                return false;
            }
            if (auto cit = item.find("config"); cit != item.end() && !cit->is_null()) {
                if (!cit->is_object()) { err = "analyzer.config: must be an object"; return false; }
                ac.config_json = cit->dump();
            }
            s.analyzers.push_back(std::move(ac));
        }
    }
    return true;
}

bool parse_app(const Json& j, AppSectionCfg& a, std::string& err) {
    if (!j.is_object() || !has_only_keys(j, {"name", "module", "options"}, "app", err)) {
        if (err.empty()) err = "app: must be an object";
        return false;
    }
    if (!read_str(j, "name", a.name, false, "app", err) ||
        !read_str(j, "module", a.module, false, "app", err)) return false;
    auto opt_it = j.find("options");
    if (opt_it == j.end()) return true;
    if (!opt_it->is_object() || !has_only_keys(*opt_it, {"labels", "privacy_blur", "output"},
                                               "app.options", err)) {
        if (err.empty()) err = "app.options: must be an object";
        return false;
    }
    if (auto lit = opt_it->find("labels"); lit != opt_it->end()) {
        if (!lit->is_object()) { err = "app.options.labels: must be an object"; return false; }
        for (auto it = lit->begin(); it != lit->end(); ++it) {
            char* end = nullptr;
            long id = std::strtol(it.key().c_str(), &end, 10);
            if (it.key().empty() || end == nullptr || *end != '\0' || id < 0 || id > 10000 ||
                !it->is_string() || it->get<std::string>().empty()) {
                err = "app.options.labels: invalid entry '" + it.key() + "'";
                return false;
            }
            a.labels[static_cast<int>(id)] = it->get<std::string>();
        }
    }
    if (auto bit = opt_it->find("privacy_blur"); bit != opt_it->end()) {
        if (!bit->is_object() || !has_only_keys(*bit, {"enabled", "classes", "max_regions", "backend"},
                                                "privacy_blur", err)) {
            if (err.empty()) err = "app.options.privacy_blur: must be an object";
            return false;
        }
        for (const char* nk : {"classes", "max_regions", "backend"}) {
            if (bit->contains(nk) && bit->at(nk).is_null()) {
                err = std::string("privacy_blur.") + nk + ": null not allowed";
                return false;
            }
        }
        if (!read_bool(*bit, "enabled", a.privacy_blur.enabled, "privacy_blur", err) ||
            !read_int_array(*bit, "classes", a.privacy_blur.classes, 0, 10000, "privacy_blur", err) ||
            !read_int(*bit, "max_regions", a.privacy_blur.max_regions, 1, 8, "privacy_blur", err) ||
            !read_str(*bit, "backend", a.privacy_blur.backend, false, "privacy_blur", err)) return false;
        if (a.privacy_blur.backend != "coverex" && a.privacy_blur.backend != "pixelate") {
            err = "privacy_blur.backend: must be 'coverex' or 'pixelate'";
            return false;
        }
    }
    if (auto oit = opt_it->find("output"); oit != opt_it->end()) {
        if (!oit->is_object() || !has_only_keys(*oit,
                {"profile", "publish_hz", "topic_template", "preview_port", "preview_bind_host",
                 "preview_advertise_host", "preview_cors_origin", "snapshot_max_kb", "control_commands",
                 "site_id", "camera_id", "entrance_id", "in_direction", "capacity",
                 "initial_occupancy", "count_directions", "state_file", "publish_on_change",
                 "heartbeat_s", "unknown_after_s"},
                "app.options.output", err)) {
            if (err.empty()) err = "app.options.output: must be an object";
            return false;
        }
        int snap_kb = static_cast<int>(a.output.snapshot_max_kb);
        if (oit->contains("profile") && oit->at("profile").is_null()) { err = "output.profile: null not allowed"; return false; }
        if (!read_str(*oit, "profile", a.output.profile_name, false, "output", err) ||
            !parse_output_profile(a.output.profile_name, a.output.profile, err) ||
            !read_double(*oit, "publish_hz", a.output.publish_hz, 0.1, 30.0, "output", err) ||
            !read_str(*oit, "topic_template", a.output.topic_template, false, "output", err) ||
            !read_int(*oit, "preview_port", a.output.preview_port, 0, 65535, "output", err) ||
            !read_str(*oit, "preview_bind_host", a.output.preview_bind_host, false, "output", err) ||
            !read_str(*oit, "preview_advertise_host", a.output.preview_advertise_host, false, "output", err) ||
            !read_str(*oit, "preview_cors_origin", a.output.preview_cors_origin, false, "output", err) ||
            !read_int(*oit, "snapshot_max_kb", snap_kb, 16, 200, "output", err)) return false;
        if (!a.output.preview_cors_origin.empty()) {
            for (unsigned char ch : a.output.preview_cors_origin) {
                if (ch <= 0x1f || ch == 0x7f) {
                    err = "output.preview_cors_origin: control characters forbidden";
                    return false;
                }
            }
        }
        a.output.snapshot_max_kb = static_cast<size_t>(snap_kb);
        if (auto cc = oit->find("control_commands"); cc != oit->end()) {
            if (!cc->is_array()) { err = "output.control_commands: must be an array"; return false; }
            a.output.control_commands_set = true;
            for (const auto& c : *cc) {
                if (!c.is_string()) { err = "output.control_commands: strings only"; return false; }
                a.output.control_commands.push_back(c.get<std::string>());
            }
        }
        if (!parse_parking_output_json(oit->dump(), a.output, err)) return false;
    }
    return true;
}

bool validate_cross_fields(AppConfig& cfg, std::string& err) {
    if (!validate_parking_cross_fields(cfg, err)) return false;
    if (cfg.mqtt.topic_root.empty()) {
        if (cfg.app.output.profile == OutputProfile::FireSmokeV1) {
            cfg.mqtt.topic_root = "vision/fire-smoke/" + cfg.device_id;
        } else if (cfg.app.output.profile == OutputProfile::EskHubV1 ||
                   cfg.app.output.profile == OutputProfile::EskDeviceV1) {
            cfg.mqtt.topic_root = "sensecraft/security/" + cfg.device_id;
        } else {
            cfg.mqtt.topic_root = "vision/vb/" + cfg.device_id;
        }
    }
    while (cfg.mqtt.topic_root.size() > 1 && cfg.mqtt.topic_root.back() == '/') cfg.mqtt.topic_root.pop_back();
    if (!is_safe_mqtt_topic(cfg.mqtt.topic_root)) {
        err = "mqtt.topic_root: invalid MQTT topic (wildcards/control/empty segment forbidden)";
        return false;
    }
    if (!cfg.app.output.topic_template.empty()) {
        std::string exp = expand_topic_template(cfg.app.output.topic_template,
                                                cfg.device_id, cfg.stream.stream_id);
        if (!is_safe_mqtt_topic(exp)) {
            err = "app.options.output.topic_template: expanded topic is invalid";
            return false;
        }
    }
    if (cfg.app.output.profile == OutputProfile::FireSmokeV1) {
        bool has_fs = false;
        for (const auto& kv : cfg.app.labels) {
            if (kv.second == "fire" || kv.second == "smoke") has_fs = true;
            else { err = "fire_smoke_v1: labels values must be 'fire' or 'smoke'"; return false; }
        }
        if (!has_fs) {
            err = "fire_smoke_v1: app.options.labels must map at least one class to 'fire' or 'smoke'";
            return false;
        }
    }
    if (cfg.mqtt.enabled && cfg.mqtt.host.empty()) {
        err = "mqtt.host: must be non-empty when mqtt.enabled=true";
        return false;
    }
    if (cfg.app.output.profile == OutputProfile::EskDeviceV1 && cfg.mqtt.queue_limit < 2) {
        err = "esk_device_v1 requires mqtt.queue_limit >= 2 for correlated snapshot+event pairs"; return false;
    }
    return true;
}

}  // namespace

bool parse_config_json(const std::string& json_text, AppConfig& out, std::string& err) {
    Json root;
    try { root = Json::parse(json_text); } catch (const std::exception& e) {
        err = std::string("config JSON parse error: ") + e.what();
        return false;
    }
    if (!root.is_object()) { err = "config root: must be an object"; return false; }
    static const std::set<std::string> kTopKeys = {
        "schema", "device_id", "backend", "tracker", "mqtt", "streams", "app", "analyzers", "hooks"
    };
    if (!has_only_keys(root, kTopKeys, "config", err)) return false;
    if (root.contains("analyzers")) {
        const auto& a = root.at("analyzers");
        if (!a.is_null() && !(a.is_object() && (a.empty() || (a.size() == 1 && a.contains("plugins") &&
                                                              a["plugins"].is_array() && a["plugins"].empty())))) {
            err = "config.analyzers: root-level plugins/analyzers are unsupported on vision-edge";
            return false;
        }
    }
    if (root.contains("hooks") && !root.at("hooks").is_null() &&
        !(root.at("hooks").is_array() && root.at("hooks").empty()) &&
        !(root.at("hooks").is_object() && root.at("hooks").empty())) {
        err = "config.hooks: hooks are unsupported on vision-edge";
        return false;
    }

    AppConfig cfg;
    if (!read_str(root, "schema", cfg.schema, true, "config", err) || cfg.schema != "vb.config/1") {
        if (err.empty()) err = "config.schema: must be 'vb.config/1'";
        return false;
    }
    if (!read_str(root, "device_id", cfg.device_id, true, "config", err) ||
        !is_safe_mqtt_segment(cfg.device_id)) {
        if (err.empty()) err = "config.device_id: invalid MQTT topic segment";
        return false;
    }
    for (const char* req : {"backend", "mqtt", "streams", "app"}) {
        if (!root.contains(req)) {
            err = std::string("config: missing required field '") + req + "'";
            return false;
        }
    }
    if (!parse_backend(root.at("backend"), cfg.backend, err)) return false;
    if (root.contains("tracker") && !parse_tracker(root.at("tracker"), cfg.tracker, err)) return false;
    if (!parse_mqtt(root.at("mqtt"), cfg.mqtt, err)) return false;
    if (!parse_stream(root.at("streams"), cfg.stream, err)) return false;
    if (!parse_app(root.at("app"), cfg.app, err)) return false;
    if (cfg.mqtt.client_id.empty()) cfg.mqtt.client_id = "vision-edge-" + cfg.device_id;
    if (!validate_cross_fields(cfg, err)) return false;

    out = std::move(cfg);
    return true;
}

}  // namespace vision_edge

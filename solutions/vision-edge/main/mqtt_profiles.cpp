#include "mqtt_profiles.h"

#include <algorithm>
#include <cmath>

#include "vb/json.h"

namespace vision_edge {
namespace {

using vb::Json;

constexpr const char* kAppVersion = "0.2.0";
constexpr size_t kMaxCachedAcks = 256;
constexpr size_t kMaxPendingControl = 16;
constexpr size_t kMaxReqIdBytes = 128;
constexpr size_t kMaxFpBytes = 512;

double round_to(double v, int places) {
    if (!std::isfinite(v)) return 0.0;
    double scale = std::pow(10.0, places);
    return std::round(v * scale) / scale;
}

double clamp_d(double v, double lo, double hi) {
    if (!std::isfinite(v)) return lo;
    return std::max(lo, std::min(hi, v));
}

std::string file_stem(const std::string& path) {
    size_t slash = path.find_last_of('/');
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    return (dot == std::string::npos) ? base : base.substr(0, dot);
}

Json norm_bbox_array(const NormBox& b) {
    return Json::array({
        round_to(clamp_d(b.cx, 0.0, 1.0), 6),
        round_to(clamp_d(b.cy, 0.0, 1.0), 6),
        round_to(clamp_d(b.w, 0.0, 1.0), 6),
        round_to(clamp_d(b.h, 0.0, 1.0), 6),
    });
}

bool get_str(const Json& obj, const char* key, std::string& out) {
    auto it = obj.find(key);
    if (it == obj.end() || !it->is_string()) return false;
    out = it->get<std::string>();
    return true;
}

}  // namespace

std::string make_session_id(uint64_t wall_ms) { return std::to_string(wall_ms); }

std::string resolve_fire_smoke_topic(const AppConfig& cfg) {
    if (!cfg.app.output.topic_template.empty()) {
        return expand_topic_template(cfg.app.output.topic_template, cfg.device_id, cfg.stream.stream_id);
    }
    return cfg.mqtt.topic_root + "/" + cfg.stream.stream_id;
}

std::string resolve_status_topic(const AppConfig& cfg) { return cfg.mqtt.topic_root + "/status"; }

std::string model_version_tag(const AppConfig& cfg) {
    const std::string stem = file_stem(cfg.backend.model_path);
    return (cfg.backend.resolved_model_sha256.size() >= 12)
               ? stem + "@" + cfg.backend.resolved_model_sha256.substr(0, 12)
               : stem;
}

std::string build_fire_smoke_payload(const AppConfig& cfg, const PipelineOutput& out,
                                     uint64_t wall_ms, int src_w, int src_h) {
    int fire_n = 0, smoke_n = 0;
    double max_conf = 0.0;
    Json dets = Json::array();
    int slot = 0;
    for (const auto& item : out.items) {
        if (item.label != "fire" && item.label != "smoke") continue;
        if (item.label == "fire") ++fire_n;
        else ++smoke_n;
        double conf = clamp_d(item.score, 0.0, 1.0);
        max_conf = std::max(max_conf, conf);
        dets.push_back(Json{
            {"slot", slot++}, {"label", item.label}, {"class_id", item.class_id},
            {"confidence", round_to(conf, 4)},
            {"cx_pct", round_to(clamp_d(item.cx * 100.0, 0.0, 100.0), 2)},
            {"cy_pct", round_to(clamp_d(item.cy * 100.0, 0.0, 100.0), 2)},
            {"bbox", Json{{"x", round_to(clamp_d(item.cx - item.w * 0.5, 0.0, 1.0) * src_w, 1)},
                          {"y", round_to(clamp_d(item.cy - item.h * 0.5, 0.0, 1.0) * src_h, 1)},
                          {"w", round_to(clamp_d(item.w, 0.0, 1.0) * src_w, 1)},
                          {"h", round_to(clamp_d(item.h, 0.0, 1.0) * src_h, 1)}}},
        });
    }
    const bool has_valid = (fire_n + smoke_n) > 0;
    return Json{
        {"schema", "fire_smoke.alert/1"}, {"device_id", cfg.device_id},
        {"stream_id", cfg.stream.stream_id}, {"timestamp", static_cast<int64_t>(wall_ms)},
        {"frame_width", std::max(1, src_w)}, {"frame_height", std::max(1, src_h)},
        {"alarm", Json{
            {"active", out.debounce.present ? out.debounce.active : has_valid},
            {"fire_count", fire_n}, {"smoke_count", smoke_n},
            {"max_confidence", round_to(max_conf, 4)},
            {"consecutive_hits", out.debounce.present ? out.debounce.consecutive_hits : (has_valid ? 1u : 0u)},
        }},
        {"detections", std::move(dets)},
    }.dump();
}

std::string build_esk_detection_payload(const AppConfig& cfg, const std::string& session_id,
                                        uint64_t frame_id, const PipelineOutput& out,
                                        uint64_t wall_ms, int src_w, int src_h,
                                        double fps, double infer_ms, double pipeline_ms,
                                        bool fallback_active) {
    Json dets = Json::array();
    for (const auto& item : out.items) {
        dets.push_back(Json{{"track_id", item.track_id}, {"class", item.label},
                            {"score", round_to(clamp_d(item.score, 0.0, 1.0), 4)},
                            {"bbox", norm_bbox_array(item)}});
    }
    return Json{
        {"schema", "sensecraft.detection/1"}, {"timestamp", static_cast<int64_t>(wall_ms)},
        {"session_id", session_id}, {"frame_id", frame_id},
        {"device_id", cfg.device_id}, {"stream_id", cfg.stream.stream_id},
        {"coordinate_space", "frame_norm"},
        {"frame", Json{{"w", std::max(1, src_w)}, {"h", std::max(1, src_h)}}},
        {"inference_time_ms", round_to(std::max(0.0, infer_ms), 3)},
        {"pipeline_ms", round_to(std::max(0.0, pipeline_ms), 3)},
        {"detections", std::move(dets)},
        {"health", Json{{"fps", round_to(std::max(0.0, fps), 2)}, {"decode", "hw"},
                        {"backend", "cvimodel"}, {"fallback_active", fallback_active}}},
    }.dump();
}

std::string build_esk_status_payload(const AppConfig& cfg, const std::string& session_id,
                                     uint64_t wall_ms, bool online, double fps,
                                     double uptime_s, const std::string& preview_url,
                                     const std::string& live_url, bool fallback_active) {
    Json j{{"schema", "sensecraft.status/1"}, {"timestamp", static_cast<int64_t>(wall_ms)},
           {"session_id", session_id}, {"device_id", cfg.device_id}, {"online", online}};
    if (!online) return j.dump();
    Json st{{"stream_id", cfg.stream.stream_id}, {"state", "running"},
            {"fps", round_to(std::max(0.0, fps), 2)}, {"decode", "hw"}};
    if (!preview_url.empty()) st["preview_url"] = preview_url;
    if (!live_url.empty()) st["live_url"] = live_url;
    j["streams"] = Json::array({std::move(st)});
    j["health"] = Json{{"fps", round_to(std::max(0.0, fps), 2)}, {"decode", "hw"},
                       {"backend", "cvimodel"}, {"fallback_active", fallback_active}};
    j["versions"] = Json{{"app", kAppVersion}, {"model", model_version_tag(cfg)}};
    j["uptime_s"] = round_to(std::max(0.0, uptime_s), 1);
    return j.dump();
}

std::vector<EskEventMsg> build_esk_event_payloads(const AppConfig& cfg,
                                                  const std::string& session_id,
                                                  const PipelineOutput& out,
                                                  uint64_t wall_ms, uint64_t& next_seq,
                                                  bool has_snapshot) {
    std::vector<EskEventMsg> msgs;
    for (const auto& ev : out.events) {
        std::string event_type;
        if (ev.type == "zone_enter") event_type = "zone_enter";
        else if (ev.type == "zone_dwell" || ev.type == "dwell_start") event_type = "loitering";
        else if (ev.type == "line_cross") event_type = "line_cross";
        else continue;
        Json fields = Json::object();
        try { if (!ev.fields_json.empty()) fields = Json::parse(ev.fields_json); } catch (...) {}
        if (!fields.is_object()) fields = Json::object();
        std::string rule_name = ev.analyzer;
        if (!get_str(fields, "zone_id", rule_name) && !get_str(fields, "line_id", rule_name)) rule_name = ev.analyzer;
        if (!ev.has_box) continue;  // never emit fabricated [0,0,0,0] bbox (M10)
        const std::string eid = cfg.device_id + "-" + cfg.stream.stream_id + "-" +
                                session_id + "-" + std::to_string(++next_seq);
        Json msg{{"schema", "sensecraft.event/1"}, {"origin", "device"},
                 {"timestamp", static_cast<int64_t>(wall_ms)}, {"session_id", session_id},
                 {"event_id", eid}, {"device_id", cfg.device_id},
                 {"stream_id", cfg.stream.stream_id}, {"event_type", event_type},
                 {"rule_name", rule_name}, {"track_id", ev.track_id},
                 {"bbox", norm_bbox_array(ev.box)}};
        if (event_type == "line_cross") {
            std::string dir;
            msg["direction"] = (get_str(fields, "direction", dir) && dir == "backward") ? "backward" : "forward";
        }
        if (event_type == "loitering") {
            double ds = (fields.contains("dwell_s") && fields["dwell_s"].is_number())
                            ? fields["dwell_s"].get<double>() : 0.0;
            msg["dwell_s"] = round_to(std::max(0.0, ds), 2);
        }
        if (has_snapshot) msg["snapshot_ref"] = "snapshot/" + eid;
        if (ev.has_box && !ev.box.label.empty()) msg["class"] = ev.box.label;
        if (fields.contains("score") && fields["score"].is_number()) {
            msg["score"] = round_to(clamp_d(fields["score"].get<double>(), 0.0, 1.0), 4);
        } else if (ev.has_box) {
            msg["score"] = round_to(clamp_d(ev.box.score, 0.0, 1.0), 4);
        }
        msgs.push_back(EskEventMsg{eid, msg.dump()});
    }
    return msgs;
}

std::string build_esk_ack_payload(const AppConfig& cfg, const std::string& session_id,
                                  uint64_t wall_ms, const std::string& request_id,
                                  const std::string& command, bool ok,
                                  const std::string& error_msg,
                                  const std::string& applied_json) {
    Json j{{"schema", "sensecraft.ack/1"}, {"timestamp", static_cast<int64_t>(wall_ms)},
           {"session_id", session_id}, {"device_id", cfg.device_id},
           {"request_id", request_id}, {"command", command}, {"ok", ok}};
    if (!ok) j["error"] = error_msg.empty() ? "command rejected" : error_msg;
    else if (!applied_json.empty()) { try { j["applied"] = Json::parse(applied_json); } catch (...) {} }
    return j.dump();
}

std::string build_vb_frame_payload(const AppConfig& cfg, const std::string& session_id,
                                   uint64_t frame_id, const PipelineOutput& out,
                                   uint64_t wall_ms, int src_w, int src_h, double infer_ms) {
    Json dets = Json::array();
    for (const auto& item : out.items) {
        dets.push_back(Json{{"track_id", item.track_id}, {"class_id", item.class_id},
                            {"label", item.label}, {"score", round_to(clamp_d(item.score, 0.0, 1.0), 4)},
                            {"bbox", norm_bbox_array(item)}});
    }
    Json j{{"schema", "vb.frame/1"}, {"device_id", cfg.device_id},
           {"stream_id", cfg.stream.stream_id}, {"session_id", session_id},
           {"seq", frame_id}, {"ts_ms", static_cast<int64_t>(wall_ms)},
           {"frame", Json{{"w", std::max(1, src_w)}, {"h", std::max(1, src_h)}}},
           {"infer_ms", round_to(std::max(0.0, infer_ms), 3)}, {"detections", std::move(dets)}};
    if (out.debounce.present) {
        j["debounce"] = Json{{"active", out.debounce.active},
                             {"consecutive_hits", out.debounce.consecutive_hits},
                             {"hits_in_window", out.debounce.hits_in_window}};
    }
    return j.dump();
}

std::string build_vb_status_payload(const AppConfig& cfg, const std::string& session_id,
                                    uint64_t wall_ms, bool online, double fps, double uptime_s,
                                    bool degraded, bool frame_stale) {
    Json j{{"schema", "vb.status/1"}, {"device_id", cfg.device_id},
           {"session_id", session_id}, {"ts_ms", static_cast<int64_t>(wall_ms)}, {"online", online}};
    if (online) {
        j["status"] = degraded ? "degraded" : "ok";
        j["frame_stale"] = frame_stale;
        j["stream_id"] = cfg.stream.stream_id;
        j["fps"] = round_to(std::max(0.0, frame_stale ? 0.0 : fps), 2);
        j["uptime_s"] = round_to(std::max(0.0, uptime_s), 1);
        j["model"] = model_version_tag(cfg);
    }
    return j.dump();
}

std::vector<std::string> build_vb_event_payloads(const AppConfig& cfg,
                                                 const std::string& session_id,
                                                 const PipelineOutput& out,
                                                 uint64_t wall_ms) {
    std::vector<std::string> msgs;
    for (const auto& ev : out.events) {
        Json fields = Json::object();
        try { if (!ev.fields_json.empty()) fields = Json::parse(ev.fields_json); } catch (...) {}
        msgs.push_back(Json{{"schema", "vb.event/1"}, {"device_id", cfg.device_id},
                            {"stream_id", cfg.stream.stream_id}, {"session_id", session_id},
                            {"seq", out.seq}, {"ts_ms", static_cast<int64_t>(wall_ms)},
                            {"analyzer", ev.analyzer}, {"type", ev.type},
                            {"track_id", ev.track_id}, {"fields", std::move(fields)}}.dump());
    }
    return msgs;
}

std::string build_offline_status_payload(const AppConfig& cfg, const std::string& session_id,
                                         uint64_t wall_ms) {
    if (cfg.app.output.profile == OutputProfile::EskHubV1 ||
        cfg.app.output.profile == OutputProfile::EskDeviceV1) {
        return build_esk_status_payload(cfg, session_id, wall_ms, false, 0.0, 0.0, "", "");
    }
    return build_vb_status_payload(cfg, session_id, wall_ms, false, 0.0, 0.0);
}

bool parse_snapshot_cmd(const std::string& raw, const std::string& expected_device,
                        const std::string& expected_stream, SnapshotCmd& out, std::string& err) {
    try {
        Json j = Json::parse(raw);
        if (!j.is_object()) { err = "snapshot cmd must be object"; return false; }
        std::string dev;
        if (j.contains("device_id")) {
            if (!get_str(j, "device_id", dev) || dev != expected_device) {
                err = "device_id mismatch";
                return false;
            }
        }
        if (!get_str(j, "event_id", out.event_id) || !is_safe_mqtt_segment(out.event_id)) {
            err = "invalid or unsafe event_id";
            return false;
        }
        out.stream_id = expected_stream;
        if (j.contains("stream_id") && !get_str(j, "stream_id", out.stream_id)) {
            err = "stream_id must be a string";
            return false;
        }
        if (out.stream_id != expected_stream) { err = "stream_id mismatch"; return false; }
        return true;
    } catch (const std::exception& e) {
        err = std::string("snapshot cmd JSON error: ") + e.what();
        return false;
    }
}

ControlCommandHandler::ControlCommandHandler(const AppConfig& cfg, std::string session_id)
    : cfg_(cfg), session_id_(std::move(session_id)) {}

bool ControlCommandHandler::command_allowed(const std::string& cmd) const {
    if (!cfg_.app.output.control_commands_set) return cmd == "set_conf_threshold";
    return std::find(cfg_.app.output.control_commands.begin(),
                     cfg_.app.output.control_commands.end(), cmd) !=
           cfg_.app.output.control_commands.end();
}

void ControlCommandHandler::cache_ack_locked(const std::string& req_id,
                                             const std::string& fingerprint,
                                             const std::string& ack) {
    if (seen_order_.size() >= kMaxCachedAcks) {
        cached_acks_.erase(seen_order_.front());
        seen_order_.pop_front();
    }
    seen_order_.push_back(req_id);
    cached_acks_[req_id] = CachedAck{fingerprint, ack};
}

ControlDecision ControlCommandHandler::handle(const std::string& raw_json, uint64_t wall_ms) {
    ControlDecision dec;
    try {
        Json j = Json::parse(raw_json);
        if (!j.is_object()) return dec;
        std::string schema, dev, req_id, cmd;
        if (!get_str(j, "schema", schema) || schema != "sensecraft.command/1") return dec;
        if (!get_str(j, "device_id", dev) || dev != cfg_.device_id) return dec;
        if (!get_str(j, "request_id", req_id) || req_id.empty() || req_id.size() > kMaxReqIdBytes) return dec;
        if (!get_str(j, "command", cmd) || cmd.empty() || cmd.size() > 64) return dec;

        const std::string fp = cmd + "|" + (j.contains("params") ? j["params"].dump() : "{}");
        if (fp.size() > kMaxFpBytes) {
            dec.immediate_ack = build_esk_ack_payload(
                cfg_, session_id_, wall_ms, req_id, cmd, false, "command params exceed size limit");
            return dec;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = cached_acks_.find(req_id);
            if (it != cached_acks_.end()) {
                if (it->second.fingerprint == fp) dec.immediate_ack = it->second.ack;
                else dec.immediate_ack = build_esk_ack_payload(
                    cfg_, session_id_, wall_ms, req_id, cmd, false,
                    "request_id reused with different parameters");
                return dec;
            }
            auto pit = pending_fp_.find(req_id);
            if (pit != pending_fp_.end()) {
                if (pit->second != fp) {
                    dec.immediate_ack = build_esk_ack_payload(
                        cfg_, session_id_, wall_ms, req_id, cmd, false,
                        "request_id reused with different parameters");
                }
                return dec;  // identical in-flight retry: wait for deferred live ack
            }
        }

        if (cmd == "set_conf_threshold") {
            if (!command_allowed(cmd)) {
                dec.immediate_ack = build_esk_ack_payload(
                    cfg_, session_id_, wall_ms, req_id, cmd, false, "command disabled by policy");
            } else if (!j.contains("params") || !j["params"].is_object()) {
                dec.immediate_ack = build_esk_ack_payload(
                    cfg_, session_id_, wall_ms, req_id, cmd, false, "params must be an object");
            } else {
                const Json& params = j["params"];
                std::string sid;
                if (!get_str(params, "stream_id", sid) || sid != cfg_.stream.stream_id) {
                    dec.immediate_ack = build_esk_ack_payload(
                        cfg_, session_id_, wall_ms, req_id, cmd, false, "unknown stream_id");
                } else if (!params.contains("conf_threshold") || !params["conf_threshold"].is_number()) {
                    dec.immediate_ack = build_esk_ack_payload(
                        cfg_, session_id_, wall_ms, req_id, cmd, false, "conf_threshold must be number");
                } else {
                    double v = params["conf_threshold"].get<double>();
                    if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                        dec.immediate_ack = build_esk_ack_payload(
                            cfg_, session_id_, wall_ms, req_id, cmd, false, "conf_threshold out of [0,1]");
                    } else {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (pending_fp_.size() >= kMaxPendingControl) {
                            dec.immediate_ack = build_esk_ack_payload(
                                cfg_, session_id_, wall_ms, req_id, cmd, false,
                                "too many pending control commands");
                            return dec;
                        }
                        pending_fp_[req_id] = fp;
                        dec.defer_set_conf = true;
                        dec.request_id = req_id;
                        dec.stream_id = sid;
                        dec.conf_threshold = static_cast<float>(v);
                        return dec;
                    }
                }
            }
        } else if (cmd == "add_stream" || cmd == "remove_stream") {
            dec.immediate_ack = build_esk_ack_payload(
                cfg_, session_id_, wall_ms, req_id, cmd, false, "single-stream device");
        } else {
            dec.immediate_ack = build_esk_ack_payload(
                cfg_, session_id_, wall_ms, req_id, cmd, false, "unsupported command: " + cmd);
        }
        std::lock_guard<std::mutex> lk(mu_);
        cache_ack_locked(req_id, fp, dec.immediate_ack);
    } catch (...) {
        return ControlDecision{};
    }
    return dec;
}

std::string ControlCommandHandler::finalize_deferred_ack(
    const std::string& request_id, const std::string& stream_id,
    float applied_conf, bool ok, const std::string& error_msg, uint64_t wall_ms) {
    const std::string applied = Json{{"stream_id", stream_id},
                                     {"conf_threshold", round_to(applied_conf, 4)},
                                     {"persisted", false}}.dump();
    const std::string ack = build_esk_ack_payload(
        cfg_, session_id_, wall_ms, request_id, "set_conf_threshold", ok, error_msg, applied);
    std::lock_guard<std::mutex> lk(mu_);
    std::string fp;
    auto it = pending_fp_.find(request_id);
    if (it != pending_fp_.end()) { fp = std::move(it->second); pending_fp_.erase(it); }
    cache_ack_locked(request_id, fp, ack);
    return ack;
}

}  // namespace vision_edge

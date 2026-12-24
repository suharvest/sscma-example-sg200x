#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <debug_stream.h>
#include <ha_mqtt.h>
#include <onvif_meta.h>
#include <onvif_meta_gate.h>
#include <privacy_blur.h>
#include <sscma.h>

#include "af/app.h"
#include "af/ma_image.h"
#include "config.h"
#include "detector.h"
#include "http_preview.h"
#include "mqtt_profiles.h"
#include "norm_box.h"
#include "parking_profiles.h"
#include "vb/json.h"
#include "vb/letterbox.h"
#include "vb_pipeline.h"

#define TAG "vision-edge"

namespace {
using namespace vision_edge;
struct PendingConfCmd { std::string request_id, stream_id; float conf_threshold = 0.35f; };
struct RuntimeState {
    AppConfig cfg;
    privacy_blur::PrivacyBlurConfig effective_blur;
    bool blur_required = false;
    std::string session_id;
    std::chrono::steady_clock::time_point start_time;
    std::chrono::steady_clock::time_point fps_window_start;
    int fps_count = 0;
    std::atomic<double> fps{0.0};
    std::atomic<double> last_infer_ms{0.0};
    std::atomic<uint64_t> frames{0};
    std::atomic<uint64_t> last_frame_mono_ms{0};
    std::atomic<uint64_t> last_ok_infer_mono_ms{0};
    std::atomic<uint64_t> event_seq{0};
    std::atomic<bool> infer_failed{false};
    std::atomic<bool> mqtt_degraded{false}, persist_degraded{false};
    uint64_t last_fire_smoke_ms = 0;

    Detector detector;
    VbPipeline pipeline;
    ParkingState parking;
    std::unique_ptr<MqttTransport> mqtt;
    std::atomic<const MqttTransport*> mqtt_atomic{nullptr};
    HttpPreview preview;
    std::unique_ptr<ControlCommandHandler> control;
    OnvifMetaGate onvif_meta;

    std::vector<RawDet> last_blur_infer;
    bool last_infer_valid = false;
    std::vector<af::Box> debug_boxes;
    std::vector<std::string> debug_labels;

    std::mutex cmd_mu;
    std::deque<SnapshotCmd> pending_snap_cmds;
    std::deque<PendingConfCmd> pending_conf_cmds;

    std::mutex status_mu;
    std::condition_variable status_cv;
    std::atomic<bool> status_stop{false};
    std::thread status_thread;

    std::string preview_url;
    std::string live_url;
};

uint64_t now_wall_ms() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

double now_mono_s(const RuntimeState& st) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - st.start_time).count();
}

void print_usage(const char* prog) {
    printf("vision-edge - Config-driven SG2002 vision runtime (vb.config/1 + libvb_algo)\n"
           "Usage: %s [--config PATH] [-m MODEL] [--mqtt-host HOST] [--mqtt-port PORT]\n"
           "       [--mqtt-topic ROOT] [--stream-mode none|ws|rtsp|both] [--stream-fps N]\n"
           "       [--preview-port PORT] [--debug-port PORT] [--no-mqtt] [--no-debug]\n"
           "       [--no-preview] [--allow-unauth-rtsp] [-v] [-h]\n", prog);
}

bool is_frame_stale(const RuntimeState& st, double up_s) {
    const uint64_t ref_ms = (st.cfg.app.output.profile == OutputProfile::ParkingSlotsV1)
        ? st.last_ok_infer_mono_ms.load(std::memory_order_relaxed)
        : st.last_frame_mono_ms.load(std::memory_order_relaxed);
    const uint64_t now_ms = static_cast<uint64_t>(up_s * 1000.0);
    const double lim_s = (st.cfg.app.output.profile == OutputProfile::ParkingSlotsV1)
        ? st.cfg.app.output.parking.unknown_after_s : 5.0;
    return (ref_ms == 0) ? (up_s > lim_s) : (now_ms > ref_ms && now_ms - ref_ms > static_cast<uint64_t>(lim_s * 1000.0));
}

std::string make_online_status(const RuntimeState& st, uint64_t wall_ms) {
    const MqttTransport* mq = st.mqtt_atomic.load(std::memory_order_acquire);
    const double up = now_mono_s(st), cur_fps = st.fps.load(std::memory_order_relaxed);
    const bool stale = is_frame_stale(st, up), infer_bad = st.infer_failed.load();
    const double eff_fps = (stale || infer_bad) ? 0.0 : cur_fps;
    const bool degraded = infer_bad || st.mqtt_degraded.load() || st.persist_degraded.load() || stale || (mq && mq->degraded());
    if (st.cfg.app.output.profile == OutputProfile::EskHubV1 ||
        st.cfg.app.output.profile == OutputProfile::EskDeviceV1) {
        return build_esk_status_payload(st.cfg, st.session_id, wall_ms, true, eff_fps,
                                        up, st.preview_url, st.live_url, degraded);
    }
    return build_vb_status_payload(st.cfg, st.session_id, wall_ms, true, eff_fps, up, degraded, stale);
}

std::string make_health_json(const RuntimeState& st) {
    const MqttTransport* mq = st.mqtt_atomic.load(std::memory_order_acquire);
    const double up = now_mono_s(st);
    const bool stale = is_frame_stale(st, up), infer_bad = st.infer_failed.load();
    const bool mqtt_conn = mq ? mq->connected() : false;
    const uint64_t dropped = mq ? mq->dropped() : uint64_t{0};
    const bool degraded = infer_bad || st.mqtt_degraded.load() || st.persist_degraded.load() || stale || (mq && mq->degraded());
    return vb::Json{
        {"status", degraded ? "degraded" : "ok"}, {"device_id", st.cfg.device_id},
        {"stream_id", st.cfg.stream.stream_id}, {"profile", st.cfg.app.output.profile_name},
        {"session_id", st.session_id}, {"uptime_s", up},
        {"fps", (stale || infer_bad) ? 0.0 : st.fps.load(std::memory_order_relaxed)}, {"frames", st.frames.load()},
        {"inference_ms", st.last_infer_ms.load()}, {"infer_failed", st.infer_failed.load()},
        {"frame_stale", stale}, {"mqtt_connected", mqtt_conn}, {"mqtt_dropped", dropped},
        {"persist_degraded", st.persist_degraded.load()}, {"privacy_required", st.blur_required}, {"model_sha256", st.cfg.backend.resolved_model_sha256},
    }.dump();
}

void resolve_effective_blur(RuntimeState& st) {
    privacy_blur::loadPrivacyBlurConfig(privacy_blur::PRIVACY_BLUR_CONFIG_PATH, st.effective_blur, nullptr);
    if (st.cfg.app.privacy_blur.enabled && !st.effective_blur.present) {
        st.effective_blur.enabled = true;
        st.effective_blur.backend = st.cfg.app.privacy_blur.backend;
        st.effective_blur.max_regions = st.cfg.app.privacy_blur.max_regions;
    } else if (st.cfg.app.privacy_blur.enabled) {
        st.effective_blur.enabled = true;
    }
    if (st.effective_blur.block_px <= 0) st.effective_blur.block_px = 16;
    st.blur_required = st.effective_blur.enabled;
}

void stop_status_thread(RuntimeState& st) {
    { std::lock_guard<std::mutex> lk(st.status_mu); st.status_stop.store(true); }
    st.status_cv.notify_all();
    if (st.status_thread.joinable()) st.status_thread.join();
}

void start_status_thread(RuntimeState& st) {
    if (!st.mqtt) return;
    st.status_stop.store(false);
    st.status_thread = std::thread([&st]() {
        uint64_t last_pub_ms = 0;
        bool last_deg = false;
        while (!st.status_stop.load()) {
            const double up = now_mono_s(st);
            const uint64_t mono_ms = static_cast<uint64_t>(up * 1000.0);
            const uint64_t wms = now_wall_ms();
            const bool stale = is_frame_stale(st, up), infer_bad = st.infer_failed.load();
            const bool deg = infer_bad || stale || st.mqtt_degraded.load() || st.persist_degraded.load();
            const uint64_t interval_ms = static_cast<uint64_t>(st.cfg.mqtt.status_interval_s) * 1000u;
            if (last_pub_ms == 0 || deg != last_deg || mono_ms - last_pub_ms >= interval_ms) {
                last_pub_ms = mono_ms;
                last_deg = deg;
                st.mqtt->flush_queue();
                st.mqtt->publish_text(resolve_status_topic(st.cfg), make_online_status(st, wms), 1, true);
            }
            std::string perr;
            const bool pok = st.parking.on_tick_publish(wms, mono_ms, [&st](const ParkingMqttMsg& pm) {
                st.mqtt->publish_text(pm.topic, pm.payload, pm.qos, pm.retain, true);
            }, &perr);
            st.persist_degraded.store(st.parking.degraded());
            if (!pok) MA_LOGE(TAG, "parking tick persist failed: %s", perr.c_str());
            std::unique_lock<std::mutex> lk(st.status_mu);
            st.status_cv.wait_for(lk, std::chrono::seconds(1), [&st]() { return st.status_stop.load(); });
        }
    });
}

void apply_pending_conf_cmds(RuntimeState& st, uint64_t wall_ms) {
    std::vector<PendingConfCmd> cmds;
    {
        std::lock_guard<std::mutex> lk(st.cmd_mu);
        while (!st.pending_conf_cmds.empty()) {
            cmds.push_back(std::move(st.pending_conf_cmds.front()));
            st.pending_conf_cmds.pop_front();
        }
    }
    for (const auto& c : cmds) {
        // M05: never allow MQTT control commands to raise threshold when privacy_blur is required.
        const bool privacy_blocked = st.blur_required && c.conf_threshold > st.cfg.backend.score_threshold;
        const bool det_ok = !privacy_blocked && st.detector.set_threshold(c.conf_threshold);
        if (det_ok) st.pipeline.set_conf_threshold(c.conf_threshold);
        const float applied = st.pipeline.conf_threshold();
        if (st.control && st.mqtt) {
            const std::string errmsg = privacy_blocked
                ? "cannot raise conf_threshold while privacy_blur is required"
                : "detector rejected threshold update";
            const std::string ack = st.control->finalize_deferred_ack(
                c.request_id, c.stream_id, applied, det_ok, det_ok ? "" : errmsg, wall_ms);
            st.mqtt->publish_text(st.cfg.mqtt.topic_root + "/cmd/ack", ack, 1, false);
        }
        MA_LOGI(TAG, "Threshold req=%s ok=%d applied=%.3f", c.request_id.c_str(), (int)det_ok, applied);
    }
}

void apply_snapshot_mask(uint8_t* rgb, int w, int h, const std::vector<RawDet>& dets,
                         bool infer_valid, int block_px) {
    if (!rgb || (infer_valid && dets.empty())) return;
    std::vector<geometry::InferBox> boxes;
    if (!infer_valid) boxes.push_back(geometry::InferBox::fromCenter(0.5f, 0.5f, 1.0f, 1.0f, 1.0f));
    else for (const auto& b : dets) boxes.push_back(geometry::InferBox::fromCenter(b.cx, b.cy, b.w, b.h, b.score));
    privacy_blur::pixelateRgb888(rgb, w, h, boxes, block_px);
}

bool make_frame_jpeg(const RuntimeState& st, const ma_img_t& img,
                     const std::vector<RawDet>& blur_infer, bool infer_valid,
                     std::vector<uint8_t>& jpeg) {
    const uint8_t* src = img.data;
    std::vector<uint8_t> masked;
    if (st.blur_required && img.data && (!infer_valid || !blur_infer.empty())) {
        masked.assign(img.data, img.data + static_cast<size_t>(img.width) * img.height * 3u);
        apply_snapshot_mask(masked.data(), img.width, img.height, blur_infer, infer_valid,
                            st.effective_blur.block_px);
        src = masked.data();
    }
    return encode_jpeg_cropped_capped(src, img.width, img.height, st.cfg.media.stream_width,
                                      st.cfg.media.stream_height,
                                      st.cfg.app.output.snapshot_max_kb * 1024u, jpeg);
}

void publish_outputs(RuntimeState& st, const PipelineOutput& out, uint64_t wall_ms,
                     int src_w, int src_h, float infer_ms, float pipe_ms,
                     const std::vector<uint8_t>* shared_jpeg, bool have_jpeg) {
    if (!st.mqtt) return;
    st.mqtt->flush_queue();

    const uint64_t mono_ms = static_cast<uint64_t>(now_mono_s(st) * 1000.0);
    const auto profile = st.cfg.app.output.profile;
    const double cur_fps = st.fps.load(std::memory_order_relaxed);
    const bool degraded = st.infer_failed.load() || st.mqtt_degraded.load() || st.persist_degraded.load();

    if (profile == OutputProfile::FireSmokeV1) {
        const uint64_t min_gap = static_cast<uint64_t>(1000.0 / st.cfg.app.output.publish_hz);
        if (st.last_fire_smoke_ms == 0 || mono_ms - st.last_fire_smoke_ms >= min_gap) {
            st.last_fire_smoke_ms = mono_ms;
            st.mqtt->publish_text(resolve_fire_smoke_topic(st.cfg),
                                  build_fire_smoke_payload(st.cfg, out, wall_ms, src_w, src_h), 1, false);
        }
    } else if (profile == OutputProfile::EskHubV1) {
        st.mqtt->publish_text(st.cfg.mqtt.topic_root + "/detections/" + st.cfg.stream.stream_id,
                              build_esk_detection_payload(st.cfg, st.session_id, out.seq, out, wall_ms,
                                                          src_w, src_h, cur_fps, infer_ms, pipe_ms, degraded),
                              0, false);
    } else if (profile == OutputProfile::EskDeviceV1) {
        uint64_t seq_ref = st.event_seq.load();
        auto msgs = build_esk_event_payloads(st.cfg, st.session_id, out, wall_ms, seq_ref, have_jpeg);
        st.event_seq.store(seq_ref);
        for (const auto& m : msgs) {
            std::vector<OutboundMqttMsg> grp;
            if (have_jpeg && shared_jpeg) {
                std::string bytes(reinterpret_cast<const char*>(shared_jpeg->data()), shared_jpeg->size());
                grp.push_back(OutboundMqttMsg{st.cfg.mqtt.topic_root + "/snapshot/" + m.event_id,
                                              std::move(bytes), 1, false, true, 0});
            }
            grp.push_back(OutboundMqttMsg{st.cfg.mqtt.topic_root + "/events/" + st.cfg.stream.stream_id,
                                          m.payload, 1, false, false, 0});
            st.mqtt->publish_group(std::move(grp));
        }
    } else if (profile == OutputProfile::ParkingCountingV1 || profile == OutputProfile::ParkingSlotsV1) {
        std::string perr;
        const bool pok = st.parking.on_frame_publish(out, wall_ms, mono_ms, [&st](const ParkingMqttMsg& pm) {
            st.mqtt->publish_text(pm.topic, pm.payload, pm.qos, pm.retain, true);
        }, &perr);
        st.persist_degraded.store(st.parking.degraded());
        if (!pok) MA_LOGE(TAG, "parking frame persist failed: %s", perr.c_str());
    } else {
        st.mqtt->publish_text(st.cfg.mqtt.topic_root + "/frames/" + st.cfg.stream.stream_id,
                              build_vb_frame_payload(st.cfg, st.session_id, out.seq, out, wall_ms,
                                                     src_w, src_h, infer_ms), 0, false);
        for (const auto& ev : build_vb_event_payloads(st.cfg, st.session_id, out, wall_ms)) {
            st.mqtt->publish_text(st.cfg.mqtt.topic_root + "/events/" + st.cfg.stream.stream_id, ev, 1, false);
        }
    }
}

void on_frame(RuntimeState& st, const af::VideoFrame& frame, af::Result& r) {
    st.last_frame_mono_ms.store(static_cast<uint64_t>(now_mono_s(st) * 1000.0), std::memory_order_relaxed);
    apply_pending_conf_cmds(st, r.wall_ms);
    const auto t_pipe0 = std::chrono::steady_clock::now();
    ma_img_t img = af::to_ma_img(frame);

    std::vector<RawDet> raw_dets;
    float infer_ms = 0.0f;
    const bool det_ok = st.detector.detect(&img, raw_dets, infer_ms);
    st.infer_failed.store(!det_ok);
    st.last_infer_ms.store(infer_ms);
    if (!det_ok) {
        st.fps.store(0.0, std::memory_order_relaxed);
        st.last_infer_valid = false;
        st.last_blur_infer.clear();
        if (st.blur_required) st.preview.clear_snapshot();
        MA_LOGE(TAG, "Inference failed; privacy fails closed across snapshot sinks");
        return;
    }

    st.last_ok_infer_mono_ms.store(static_cast<uint64_t>(now_mono_s(st) * 1000.0), std::memory_order_relaxed);
    PipelineInput pin{st.frames.fetch_add(1), static_cast<double>(r.wall_ms), now_mono_s(st),
                      st.cfg.media.stream_width, st.cfg.media.stream_height,
                      st.detector.input_width(), st.detector.input_height(), std::move(raw_dets)};
    PipelineOutput out = st.pipeline.step(pin);
    st.last_blur_infer = out.blur_infer;
    st.last_infer_valid = true;

    st.fps_count++;
    const auto now = std::chrono::steady_clock::now();
    const double win_ms = std::chrono::duration<double, std::milli>(now - st.fps_window_start).count();
    if (win_ms >= 1000.0) {
        st.fps.store(st.fps_count * 1000.0 / win_ms, std::memory_order_relaxed);
        st.fps_count = 0;
        st.fps_window_start = now;
    }

    std::vector<SnapshotCmd> snap_cmds;
    {
        std::lock_guard<std::mutex> lk(st.cmd_mu);
        while (!st.pending_snap_cmds.empty()) {
            snap_cmds.push_back(std::move(st.pending_snap_cmds.front()));
            st.pending_snap_cmds.pop_front();
        }
    }
    const bool need_http = st.cfg.media.enable_preview && st.preview.snapshot_armed();
    const bool need_ev = (st.cfg.app.output.profile == OutputProfile::EskDeviceV1) && !out.events.empty();
    std::vector<uint8_t> shared_jpeg;
    bool have_jpeg = false;
    if (need_http || !snap_cmds.empty() || need_ev) {
        have_jpeg = make_frame_jpeg(st, img, out.blur_infer, st.last_infer_valid, shared_jpeg);
        if (have_jpeg && need_http) st.preview.update_snapshot(shared_jpeg);
        if (have_jpeg && st.mqtt) {
            for (const auto& cmd : snap_cmds) {
                st.mqtt->publish_binary(st.cfg.mqtt.topic_root + "/snapshot/" + cmd.event_id,
                                        shared_jpeg, 1, false);
            }
        }
    }

    const float pipe_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t_pipe0).count();
    publish_outputs(st, out, r.wall_ms, pin.src_w, pin.src_h, infer_ms, pipe_ms, &shared_jpeg, have_jpeg);

    r.seq = static_cast<uint32_t>(pin.seq);
    r.inference_ms = infer_ms;
    if (st.cfg.media.enable_debug && debug_stream_results_client_count() > 0) {
        const vb::LetterboxGeom geom = vb::letterbox_fit(pin.src_w, pin.src_h, pin.model_w, pin.model_h, vb::Align::Center);
        st.debug_boxes.resize(out.items.size());
        st.debug_labels.resize(out.items.size());
        for (size_t i = 0; i < out.items.size(); ++i) {
            const auto& item = out.items[i];
            float mx = 0, my = 0, mx2 = 0, my2 = 0;
            geom.to_model_norm(item.cx - item.w * 0.5f, item.cy - item.h * 0.5f, mx, my);
            geom.to_model_norm(item.cx + item.w * 0.5f, item.cy + item.h * 0.5f, mx2, my2);
            st.debug_labels[i] = item.track_id ? ("T" + std::to_string(item.track_id) + " " + item.label) : item.label;
            st.debug_boxes[i] = af::Box{(mx + mx2) * 0.5f * pin.model_w, (my + my2) * 0.5f * pin.model_h,
                                        (mx2 - mx) * pin.model_w, (my2 - my) * pin.model_h,
                                        item.score, 0, st.debug_labels[i].c_str(), nullptr};
        }
        r.set_boxes(st.debug_boxes.data(), st.debug_boxes.size());
    }
    if (st.cfg.media.verbose) {
        MA_LOGI(TAG, "F%llu: %zu items, %zu events, %.1fms, %.1ffps",
                static_cast<unsigned long long>(pin.seq), out.items.size(),
                out.events.size(), infer_ms, st.fps.load(std::memory_order_relaxed));
    }
}

void on_snapshot_mask(RuntimeState& st, const af::VideoFrame& frame) {
    if (!st.blur_required) return;
    apply_snapshot_mask(frame.planes[0].vir, frame.width, frame.height, st.last_blur_infer,
                        st.last_infer_valid, st.effective_blur.block_px);
}

}  // namespace

int main(int argc, char** argv) {
    CliOptions cli;
    std::string err;
    if (!parse_cli_args(argc, argv, cli, err)) { fprintf(stderr, "E [%s] %s\n", TAG, err.c_str()); return 1; }
    if (cli.show_help) { print_usage(argv[0]); return 0; }

    RuntimeState st;
    std::vector<uint8_t> model_bytes;
    if (!load_config_file(cli.config_path, st.cfg, err) ||
        !apply_cli_overrides(cli, st.cfg, err) ||
        !load_mqtt_secret(st.cfg, err) ||
        !load_and_verify_model(st.cfg, model_bytes, err)) {
        fprintf(stderr, "E [%s] fail-closed config/model error: %s\n", TAG, err.c_str());
        return 1;
    }
    resolve_effective_blur(st);
    af::StreamMode mode = af::StreamMode::Both;
    af::parse_stream_mode(st.cfg.media.stream_mode.c_str(), mode);
    if (!st.cfg.media.enable_debug && mode == af::StreamMode::Both) mode = af::StreamMode::RtspOnly;
    if (!st.cfg.media.enable_debug && mode == af::StreamMode::WsOnly) mode = af::StreamMode::None;
    // B01/B02/B03/M04/M06: shared app_framework/privacy_blur cannot yet guarantee fail-closed live video.
    if (st.blur_required && mode != af::StreamMode::None) {
        fprintf(stderr, "E [%s] privacy_blur on live streams requires shared app_framework/privacy_blur "
                "hardening; fail-closed abort (use --stream-mode none for pixelated snapshots)\n", TAG);
        return 1;
    }
    const bool rtsp_on = (mode == af::StreamMode::RtspOnly || mode == af::StreamMode::Both);
    const char* rtsp_u = std::getenv("VE_RTSP_USER");
    const char* rtsp_p = std::getenv("VE_RTSP_PASS");
    const bool have_rtsp_auth = (rtsp_u && *rtsp_u && rtsp_p && *rtsp_p);
    if (rtsp_on && !have_rtsp_auth && !st.cfg.media.allow_unauth_rtsp) {
        fprintf(stderr, "E [%s] RTSP enabled without credentials; set VE_RTSP_USER/VE_RTSP_PASS, "
                "pass --allow-unauth-rtsp, or use --stream-mode ws|none\n", TAG);
        return 1;
    }
    const auto prof = st.cfg.app.output.profile;
    const bool is_parking = (prof == OutputProfile::ParkingCountingV1 || prof == OutputProfile::ParkingSlotsV1);
    if (!st.pipeline.init(st.cfg, st.blur_required, err) ||
        (is_parking && !st.parking.init(st.cfg, now_wall_ms(), 0, err)) ||
        !st.detector.init_from_buffer(model_bytes.data(), model_bytes.size(), st.cfg.backend.score_threshold, st.cfg.backend.nms_threshold) ||
        !st.detector.validate_decoder(st.cfg.backend, err)) {
        fprintf(stderr, "E [%s] init error: %s\n", TAG, err.c_str()); return 1;
    }
    model_bytes.clear(); model_bytes.shrink_to_fit();
    if (st.cfg.backend.has_input_size && (st.detector.input_width() != st.cfg.backend.input_w || st.detector.input_height() != st.cfg.backend.input_h)) {
        fprintf(stderr, "E [%s] model input size mismatch: model=%dx%d config=%dx%d\n", TAG, st.detector.input_width(), st.detector.input_height(), st.cfg.backend.input_w, st.cfg.backend.input_h); return 1;
    }
    st.start_time = std::chrono::steady_clock::now(); st.fps_window_start = st.start_time;
    st.session_id = make_session_id(now_wall_ms()); st.onvif_meta.reload(ha_mqtt::readDeviceIdentifier(), "vision-edge");
    const auto& oc = st.onvif_meta.config();
    if (st.cfg.media.enable_preview && st.cfg.app.output.preview_port > 0) {
        if (st.preview.start(st.cfg.app.output.preview_bind_host, st.cfg.app.output.preview_port,
                             st.cfg.stream.stream_id, st.cfg.app.output.snapshot_max_kb * 1024u,
                             st.cfg.app.output.preview_cors_origin, [&st]() { return make_health_json(st); })) {
            if (!st.cfg.app.output.preview_advertise_host.empty())
                st.preview_url = "http://" + st.cfg.app.output.preview_advertise_host + ":" + std::to_string(st.preview.port()) + "/preview/" + st.cfg.stream.stream_id + ".jpg";
        } else { MA_LOGW(TAG, "Preview HTTP %s:%d unavailable", st.cfg.app.output.preview_bind_host.c_str(), st.cfg.app.output.preview_port); }
    }
    if (!st.cfg.app.output.preview_advertise_host.empty() && rtsp_on)
        st.live_url = "rtsp://" + st.cfg.app.output.preview_advertise_host + ":" +
                      std::to_string(st.cfg.media.rtsp_port) + "/" + st.cfg.media.rtsp_session_prefix + "0";
    if (st.cfg.mqtt.enabled) {
        st.control = std::make_unique<ControlCommandHandler>(st.cfg, st.session_id);
        st.mqtt = std::make_unique<MqttTransport>(st.cfg, st.session_id);
        st.mqtt_atomic.store(st.mqtt.get(), std::memory_order_release);
        auto on_cmd = [&st](const std::string& topic, const std::string& payload) {
            const std::string root = st.cfg.mqtt.topic_root;
            if (topic == root + "/cmd/control") {
                auto dec = st.control->handle(payload, now_wall_ms());
                if (!dec.immediate_ack.empty()) st.mqtt->publish_text(root + "/cmd/ack", dec.immediate_ack, 1, false);
                else if (dec.defer_set_conf) {
                    std::lock_guard<std::mutex> lk(st.cmd_mu);
                    st.pending_conf_cmds.push_back(PendingConfCmd{dec.request_id, dec.stream_id, dec.conf_threshold});
                }
            } else if (topic == root + "/cmd/snapshot") {
                SnapshotCmd cmd; std::string serr;
                if (parse_snapshot_cmd(payload, st.cfg.device_id, st.cfg.stream.stream_id, cmd, serr)) {
                    std::lock_guard<std::mutex> lk(st.cmd_mu);
                    if (st.pending_snap_cmds.size() < 8) st.pending_snap_cmds.push_back(std::move(cmd));
                    st.preview.arm_snapshot(5000);
                }
            }
        };
        if (!st.mqtt->start([&st](uint64_t ms) { return make_online_status(st, ms); }, on_cmd)) {
            if (is_parking) { st.preview.stop(); fprintf(stderr, "E [%s] parking MQTT startup failed\n", TAG); return 1; }
            st.mqtt_degraded.store(true);
            fprintf(stderr, "E [%s] MQTT transport failed to start (degraded)\n", TAG);
        }
    }
    af::CameraOptions cam{static_cast<uint16_t>(st.detector.input_width()), static_cast<uint16_t>(st.detector.input_height()), static_cast<uint8_t>(st.cfg.stream.max_fps), false};
    af::StreamOptions sopts{static_cast<uint16_t>(st.cfg.media.stream_width), static_cast<uint16_t>(st.cfg.media.stream_height), static_cast<uint8_t>(st.cfg.media.stream_fps)};
    af::App app("vision-edge");
    if (rtsp_on && have_rtsp_auth) {
        af::RtspOptions ro; ro.port = st.cfg.media.rtsp_port; ro.session_prefix = st.cfg.media.rtsp_session_prefix;
        ro.username = rtsp_u; ro.password = rtsp_p; app.with_rtsp(ro);
    }
    app.with_camera(cam).with_stream_mode(mode, sopts, st.cfg.media.debug_port, st.cfg.media.rtsp_port);
    if (oc.service_enabled && rtsp_on)
        app.with_onvif(af::OnvifOptions{oc.service_port, ha_mqtt::readDeviceIdentifier(), "reCamera", oc.username, oc.password, oc.location});
    app.on_started([&st]() { start_status_thread(st); })
       .on_stopping([&st]() { stop_status_thread(st); st.preview.stop(); if (st.mqtt) st.mqtt->shutdown(); })
       .on_snapshot([&st](const af::VideoFrame& f) { on_snapshot_mask(st, f); })
       .on_frame([&st](const af::VideoFrame& f, af::Result& r) { on_frame(st, f, r); });

    const int rc = app.run();
    stop_status_thread(st); st.preview.stop(); if (st.mqtt) st.mqtt->shutdown();
    return rc;
}

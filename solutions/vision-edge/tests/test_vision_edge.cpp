#include <arpa/inet.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifdef VISION_EDGE_WITH_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif

#include "config.h"
#include "http_preview.h"
#include "mqtt_profiles.h"
#include "parking_profiles.h"
#include "vb/json.h"
#include "vb_pipeline.h"

using vb::Json;
using namespace vision_edge;

namespace {

const std::string kDummySha(64, 'a');
int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

std::string write_temp_file(const std::string& data) {
    char tmpl[] = "/tmp/ve_test_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return {};
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = write(fd, data.data() + off, data.size() - off);
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
    close(fd);
    return std::string(tmpl);
}

std::string http_req(int port, const std::string& raw_req) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return {};
    }
    size_t mid = raw_req.size() / 2;
    (void)send(fd, raw_req.data(), mid, 0);
    usleep(5000);
    (void)send(fd, raw_req.data() + mid, raw_req.size() - mid, 0);
    std::string resp;
    char buf[1024];
    ssize_t n;
    while ((n = recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, static_cast<size_t>(n));
    close(fd);
    return resp;
}

std::string base_fs_json(const std::string& model_path, const std::string& sha256) {
    return Json{
        {"schema", "vb.config/1"},
        {"device_id", "recamera-test-01"},
        {"backend", Json{
            {"name", "cvi"}, {"model_path", model_path}, {"model_sha256", sha256},
            {"input_size", Json::array({640, 640})}, {"align", "center"},
            {"score_threshold", 0.35}, {"nms_threshold", 0.45},
            {"decoder", Json{{"type", "yolov8_dfl"}, {"num_classes", 2}}},
        }},
        {"tracker", Json{{"enabled", false}}},
        {"mqtt", Json{{"host", "127.0.0.1"}, {"port", 1883}}},
        {"streams", Json::array({Json{
            {"stream_id", "cam-01"}, {"url", "camera://vpss0"},
            {"options", Json{{"max_fps", 8}, {"analyzers", Json::array({Json{
                {"name", "temporal_debounce"},
                {"config", Json{{"window_size", 4}, {"min_hits", 3}, {"min_confidence", 0.35},
                                {"cooldown_s", 2.0}, {"classes", Json::array({0, 1})}}},
            }})}}},
        }})},
        {"app", Json{
            {"name", "fire-smoke-vision"},
            {"options", Json{
                {"labels", Json{{"0", "smoke"}, {"1", "fire"}}},
                {"privacy_blur", Json{{"enabled", false}}},
                {"output", Json{{"profile", "fire_smoke_v1"}, {"publish_hz", 1.0},
                                {"topic_template", "vision/fire-smoke/{device_id}/{stream_id}"}}},
            }},
        }},
    }.dump();
}

void test_config_and_sha256() {
    const std::string model = write_temp_file("recamera-vision-edge-test");
    CHECK(!model.empty());
    std::string sha, err;
    CHECK(compute_file_sha256(model, sha, err));
    AppConfig cfg;
    CHECK(parse_config_json(base_fs_json(model, sha), cfg, err));
    std::vector<uint8_t> bytes;
    CHECK(load_and_verify_model(cfg, bytes, err));
    CHECK(bytes.size() == 25 && cfg.backend.resolved_model_sha256 == sha);

    // Fail-closed: empty/missing/bad SHA-256, mismatch, missing file.
    CHECK(!parse_config_json(base_fs_json(model, ""), cfg, err));
    CHECK(!parse_config_json(base_fs_json(model, "not-hex"), cfg, err));
    AppConfig bad_sha;
    CHECK(parse_config_json(base_fs_json(model, std::string(64, '0')), bad_sha, err));
    CHECK(!load_and_verify_model(bad_sha, bytes, err));
    AppConfig missing;
    CHECK(parse_config_json(base_fs_json("/tmp/no_such_ve.cvimodel", sha), missing, err));
    CHECK(!load_and_verify_model(missing, bytes, err));

    // Isolated negative config tests.
    auto j = Json::parse(base_fs_json(model, sha));
    auto bad = j; bad["schema"] = "vb.config/2"; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["extra"] = 1; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["backend"]["align"] = "top_left"; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["backend"]["decoder"] = "bad"; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["streams"][0]["url"] = "rtsp://other/live"; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["streams"][0]["options"]["typo"] = 1; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["privacy_blur"]["enabld"] = true; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["output"]["profile"] = "parking_slots_v1";
    CHECK(!parse_config_json(bad.dump(), cfg, err) && err.find("publish_hz") != std::string::npos);
    bad["app"]["options"]["output"].erase("publish_hz");
    CHECK(!parse_config_json(bad.dump(), cfg, err) && err.find("topic_template") != std::string::npos);
    bad["app"]["options"]["output"].erase("topic_template");
    CHECK(!parse_config_json(bad.dump(), cfg, err) && err.find("state_file") != std::string::npos);
    bad = j; bad["mqtt"]["topic_root"] = "bad/+/topic"; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["mqtt"]["queue_limit"] = 4096; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["output"]["snapshot_max_kb"] = 512; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["labels"] = Json{{"0", "person"}}; CHECK(!parse_config_json(bad.dump(), cfg, err));
    // R2-M07, R3-M07, m01, m02, m03 isolated negative tests.
    bad = j; bad["app"]["options"]["privacy_blur"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["privacy_blur"]["enabled"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["output"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["output"]["control_commands"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["backend"]["decoder"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["backend"]["input_size"] = Json::array({4294967936LL, 640}); CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["backend"]["decoder"]["num_classes"] = "invalid"; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["backend"]["decoder"]["num_classes"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["backend"]["decoder"]["strides"] = false; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["backend"]["decoder"]["type"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["privacy_blur"]["backend"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["privacy_blur"]["backend"] = "blur"; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["privacy_blur"]["max_regions"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["privacy_blur"]["classes"] = nullptr; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["mqtt"]["password"] = "inline-secret"; CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["output"]["profile"] = "esk_device_v1";
    bad["app"]["options"]["labels"] = Json{{"0", "person"}};
    bad["mqtt"]["queue_limit"] = 1;
    CHECK(!parse_config_json(bad.dump(), cfg, err));
    bad = j; bad["app"]["options"]["output"]["preview_cors_origin"] = "https://x\r\nX-Inject: 1"; CHECK(!parse_config_json(bad.dump(), cfg, err));

    // m01 / B04 decoder contract + full 6-head shape validation.
    CHECK(cfg.backend.has_num_classes && cfg.backend.num_classes == 2);
    CHECK(check_decoder_contract(cfg.backend, "Yolo11", 2, 16, {8, 16, 32}, err));
    CHECK(check_decoder_contract(cfg.backend, "YoloV8", 2, 16, {8, 16, 32}, err));
    CHECK(!check_decoder_contract(cfg.backend, "Yolo26", 2, 1, {8, 16, 32}, err));
    CHECK(!check_decoder_contract(cfg.backend, "Yolo11", 80, 16, {8, 16, 32}, err));
    auto full_dec = j;
    full_dec["backend"]["decoder"]["reg_max"] = 16;
    full_dec["backend"]["decoder"]["strides"] = Json::array({8, 16, 32});
    AppConfig dec_cfg;
    CHECK(parse_config_json(full_dec.dump(), dec_cfg, err));
    CHECK(check_decoder_contract(dec_cfg.backend, "Yolo11", 2, 16, {8, 16, 32}, err));
    CHECK(!check_decoder_contract(dec_cfg.backend, "Yolo11", 2, 8, {8, 16, 32}, err));
    CHECK(!check_decoder_contract(dec_cfg.backend, "Yolo11", 2, 16, {4, 8, 16}, err));
    int nc = 0, rm = 0; std::vector<int> st_out;
    std::vector<TensorShape4> y11_ok = {
        {4,{1,64,80,80}},{4,{1,2,80,80}},{4,{1,64,40,40}},{4,{1,2,40,40}},{4,{1,64,20,20}},{4,{1,2,20,20}}};
    CHECK(validate_yolo_head_shapes("Yolo11", 640, 640, y11_ok, nc, rm, st_out, err) && nc == 2 && rm == 16);
    auto y11_bad = y11_ok; y11_bad[3].dims[1] = 1;
    CHECK(!validate_yolo_head_shapes("Yolo11", 640, 640, y11_bad, nc, rm, st_out, err));
    std::vector<TensorShape4> y26_amb = {
        {4,{1,4,80,80}},{4,{1,4,80,80}},{4,{1,4,40,40}},{4,{1,4,40,40}},{4,{1,4,20,20}},{4,{1,4,20,20}}};
    CHECK(!validate_yolo_head_shapes("Yolo26", 640, 640, y26_amb, nc, rm, st_out, err));

    // N03: mqtt.password_file fail-closed (open perms, empty, valid 0600).
    std::string pw_open = write_temp_file("secret123\n");
    chmod(pw_open.c_str(), 0644);
    AppConfig pw_cfg; pw_cfg.mqtt.password_file = pw_open;
    CHECK(!load_mqtt_secret(pw_cfg, err));
    chmod(pw_open.c_str(), 0600);
    CHECK(load_mqtt_secret(pw_cfg, err) && pw_cfg.mqtt.password == "secret123");
    unlink(pw_open.c_str());
    std::string pw_empty = write_temp_file("\n");
    chmod(pw_empty.c_str(), 0600);
    pw_cfg.mqtt.password_file = pw_empty; pw_cfg.mqtt.password.clear();
    CHECK(!load_mqtt_secret(pw_cfg, err));
    unlink(pw_empty.c_str());

    // M11: vb.status/1 propagates degraded and stale FPS.
    auto j_vb = Json::parse(build_vb_status_payload(cfg, "s1", 1000ULL, true, 7.5, 10.0, true, true));
    CHECK(j_vb["online"] == true && j_vb["status"] == "degraded" && j_vb["frame_stale"] == true && j_vb["fps"] == 0.0);

    // CLI strict int & positional args rejected.
    CliOptions cli;
    char* a1[] = {const_cast<char*>("ve"), const_cast<char*>("--mqtt-port"), const_cast<char*>("1883xyz")};
    CHECK(!parse_cli_args(3, a1, cli, err));
    char* a2[] = {const_cast<char*>("ve"), const_cast<char*>("extra")};
    CHECK(!parse_cli_args(2, a2, cli, err));
    unlink(model.c_str());
}

void test_privacy_independent_of_class_filter() {
    auto j = Json::parse(base_fs_json("/tmp/d.cvimodel", kDummySha));
    j["app"]["options"]["output"]["profile"] = "esk_hub_v1";
    j["app"]["options"]["labels"] = Json{{"0", "person"}, {"1", "car"}};
    j["app"]["options"]["privacy_blur"] = Json{{"enabled", true}, {"classes", Json::array({0})}};
    j["streams"][0]["options"]["classes_filter"] = Json::array({1});
    j["streams"][0]["options"]["analyzers"] = Json::array();
    j["tracker"] = Json{{"enabled", true}, {"min_hits", 1}};
    AppConfig cfg; std::string err;
    CHECK(parse_config_json(j.dump(), cfg, err));
    VbPipeline pipe;
    CHECK(pipe.init(cfg, true, err));
    PipelineInput in{0, 1000.0, 0.0, 1280, 720, 640, 640,
                     {RawDet{0.5f, 0.5f, 0.1f, 0.2f, 0.9f, 0}, RawDet{0.3f, 0.5f, 0.1f, 0.1f, 0.9f, 1}}};
    auto out = pipe.step(in);
    CHECK(out.items.size() == 1 && out.items[0].class_id == 1);
    CHECK(out.blur_infer.size() == 1 && out.blur_infer[0].class_id == 0);
    CHECK(out.blur_stream.size() == 1 && out.blur_stream[0].class_id == 0);
}

void test_debounce_and_esk_and_malformed_cmds(const std::string& dump_dir) {
    AppConfig fs_cfg; std::string err;
    CHECK(parse_config_json(base_fs_json("/tmp/d.cvimodel", kDummySha), fs_cfg, err));
    VbPipeline fs_pipe; CHECK(fs_pipe.init(fs_cfg, false, err));
    RawDet fire{0.5f, 0.5f, 0.2f, 0.2f, 0.88f, 1}, smoke{0.3f, 0.4f, 0.15f, 0.2f, 0.61f, 0};
    PipelineInput in{0, 0.0, 0.0, 1280, 720, 640, 640, {fire}};
    CHECK(!fs_pipe.step(in).debounce.active);
    in = {1, 0.0, 0.2, 1280, 720, 640, 640, {}};
    auto idle = fs_pipe.step(in);
    in = {2, 0.0, 0.4, 1280, 720, 640, 640, {fire}}; (void)fs_pipe.step(in);
    in = {3, 0.0, 0.6, 1280, 720, 640, 640, {smoke}}; (void)fs_pipe.step(in);
    in = {4, 0.0, 0.8, 1280, 720, 640, 640, {fire, smoke}};
    auto active = fs_pipe.step(in); CHECK(active.debounce.active);
    in = {5, 0.0, 1.8, 1280, 720, 640, 640, {}}; CHECK(fs_pipe.step(in).debounce.active);
    in = {6, 0.0, 4.0, 1280, 720, 640, 640, {}}; CHECK(!fs_pipe.step(in).debounce.active);
    const std::string fs_msg = build_fire_smoke_payload(fs_cfg, active, 1733480001000ULL, 1280, 720);

    // Malformed MQTT command types must never throw (B04).
    Json esk = {
        {"schema", "vb.config/1"}, {"device_id", "recamera-sg2002-01"},
        {"backend", Json{{"name", "cvi"}, {"model_path", "/m.cvimodel"}, {"model_sha256", kDummySha}}},
        {"tracker", Json{{"enabled", true}, {"min_hits", 1}, {"anchor", "bottom_center"}}},
        {"mqtt", Json{{"host", "192.0.2.50"}, {"port", 1883}}},
        {"streams", Json::array({Json{{"stream_id", "cam-0"}, {"url", "camera://vpss0"},
            {"options", Json{{"max_fps", 8}, {"analyzers", Json::array({
                Json{{"name", "zone"}, {"config", Json{{"zones", Json::array({Json{
                    {"id", "bay-a"}, {"polygon", Json::array({Json::array({0.52,0.2}),Json::array({0.9,0.2}),
                    Json::array({0.9,0.9}),Json::array({0.52,0.9})})}}})}, {"min_dwell_s", 0.5}}}},
                Json{{"name", "line_cross"}, {"config", Json{{"lines", Json::array({Json{
                    {"id", "gate-1"}, {"a", Json::array({0.5,0.0})}, {"b", Json::array({0.5,1.0})}}})},
                    {"min_track_frames", 1}, {"min_travel", 0.01}}}},
            })}}}}})},
        {"app", Json{{"name", "esk"}, {"options", Json{{"labels", Json{{"0", "person"}}},
            {"output", Json{{"profile", "esk_device_v1"},
                            {"control_commands", Json::array({"set_conf_threshold"})}}}}}}},
    };
    AppConfig cfg; CHECK(parse_config_json(esk.dump(), cfg, err));
    VbPipeline pipe; CHECK(pipe.init(cfg, false, err));
    in = {1, 0, 0.0, 1280, 720, 640, 640, {RawDet{0.42f, 0.50f, 0.14f, 0.24f, 0.90f, 0}}}; (void)pipe.step(in);
    in = {2, 0, 0.2, 1280, 720, 640, 640, {RawDet{0.50f, 0.50f, 0.14f, 0.24f, 0.90f, 0}}};
    auto mid = pipe.step(in);
    bool line_mid = false; for (auto& e : mid.events) if (e.type == "line_cross") line_mid = true;
    CHECK(!line_mid);
    in = {3, 0, 0.4, 1280, 720, 640, 640, {RawDet{0.58f, 0.50f, 0.14f, 0.24f, 0.91f, 0}}};
    auto out3 = pipe.step(in); CHECK(out3.events.size() == 2);
    in = {4, 0, 1.2, 1280, 720, 640, 640, {RawDet{0.58f, 0.50f, 0.14f, 0.24f, 0.91f, 0}}};
    auto out4 = pipe.step(in); CHECK(!out4.events.empty());

    SnapshotCmd scmd;
    CHECK(!parse_snapshot_cmd("{\"stream_id\":123,\"event_id\":\"e1\"}", cfg.device_id, "cam-0", scmd, err));
    CHECK(!parse_snapshot_cmd("{\"device_id\":\"other\",\"event_id\":\"e1\"}", cfg.device_id, "cam-0", scmd, err));
    ControlCommandHandler ctl(cfg, "s1");
    CHECK(ctl.handle("{\"schema\":\"sensecraft.command/1\",\"device_id\":\"recamera-sg2002-01\",\"request_id\":99,\"command\":\"set_conf_threshold\"}", 1).immediate_ack.empty());

    // Deferred live ack + idempotent replay + conflict rejection (M14/M15).
    std::string c1 = Json{{"schema","sensecraft.command/1"},{"timestamp",1000},{"request_id","r1"},
                          {"device_id",cfg.device_id},{"command","set_conf_threshold"},
                          {"params",Json{{"stream_id","cam-0"},{"conf_threshold",0.52}}}}.dump();
    auto d1 = ctl.handle(c1, 1001); CHECK(d1.defer_set_conf && d1.immediate_ack.empty());
    auto ack1 = ctl.finalize_deferred_ack(d1.request_id, d1.stream_id, 0.52f, true, "", 1005);
    CHECK(ctl.handle(c1, 1006).immediate_ack == ack1);
    std::string c1_conflict = Json{{"schema","sensecraft.command/1"},{"timestamp",1000},{"request_id","r1"},
                                   {"device_id",cfg.device_id},{"command","set_conf_threshold"},
                                   {"params",Json{{"stream_id","cam-0"},{"conf_threshold",0.77}}}}.dump();
    CHECK(Json::parse(ctl.handle(c1_conflict, 1007).immediate_ack)["ok"] == false);

    // Explicit empty control_commands policy rejects set_conf_threshold (M13).
    esk["app"]["options"]["output"]["control_commands"] = Json::array();
    AppConfig deny_cfg; CHECK(parse_config_json(esk.dump(), deny_cfg, err));
    ControlCommandHandler deny_ctl(deny_cfg, "s1");
    CHECK(Json::parse(deny_ctl.handle(c1, 1008).immediate_ack)["ok"] == false);

    // Tracker prerequisite + offline payload omits streams[] + pending control cap (M04/m05).
    auto no_trk = esk; no_trk["tracker"]["enabled"] = false;
    AppConfig no_trk_cfg; CHECK(parse_config_json(no_trk.dump(), no_trk_cfg, err));
    VbPipeline bad_pipe; CHECK(!bad_pipe.init(no_trk_cfg, false, err));
    auto j_off = Json::parse(build_offline_status_payload(cfg, "s1", 1786992530000ULL));
    CHECK(j_off["online"] == false && !j_off.contains("streams"));
    ControlCommandHandler cap_ctl(cfg, "s1");
    for (int i = 0; i < 16; ++i) {
        std::string ci = Json{{"schema","sensecraft.command/1"},{"timestamp",1000},{"request_id","cap-" + std::to_string(i)},
                              {"device_id",cfg.device_id},{"command","set_conf_threshold"},
                              {"params",Json{{"stream_id","cam-0"},{"conf_threshold",0.4}}}}.dump();
        CHECK(cap_ctl.handle(ci, 2000 + i).defer_set_conf);
    }
    std::string c17 = Json{{"schema","sensecraft.command/1"},{"timestamp",1000},{"request_id","cap-17"},
                           {"device_id",cfg.device_id},{"command","set_conf_threshold"},
                           {"params",Json{{"stream_id","cam-0"},{"conf_threshold",0.4}}}}.dump();
    auto d17 = cap_ctl.handle(c17, 2017);
    CHECK(!d17.defer_set_conf && Json::parse(d17.immediate_ack)["ok"] == false);
    std::string c_big = Json{{"schema","sensecraft.command/1"},{"timestamp",1000},{"request_id",std::string(200, 'x')},
                             {"device_id",cfg.device_id},{"command","set_conf_threshold"},
                             {"params",Json{{"stream_id","cam-0"},{"conf_threshold",0.4}}}}.dump();
    CHECK(!cap_ctl.handle(c_big, 2018).defer_set_conf);

    if (!dump_dir.empty()) {
        std::ofstream(dump_dir + "/fire_smoke_alert.json") << fs_msg << "\n";
        std::ofstream(dump_dir + "/fire_smoke_idle.json")
            << build_fire_smoke_payload(fs_cfg, idle, 1733480000000ULL, 1280, 720) << "\n";
        std::ofstream(dump_dir + "/esk_detection.json")
            << build_esk_detection_payload(cfg, "s1", 3, out3, 1786992528500ULL, 1280, 720, 6.0, 52.0, 55.0) << "\n";
        std::ofstream(dump_dir + "/esk_status_offline.json")
            << build_offline_status_payload(cfg, "s1", 1786992530000ULL) << "\n";
        uint64_t es = 0;
        auto evs = build_esk_event_payloads(cfg, "s1", out3, 1786992528500ULL, es, true);
        for (size_t i = 0; i < evs.size(); ++i) std::ofstream(dump_dir + "/esk_event_" + std::to_string(i) + ".json") << evs[i].payload << "\n";
    }
}

void test_queue_groups_bytes_and_http_preview() {
    // Correlated group eviction + byte budget + retained status coalescing (M10-M12).
    BoundedMqttQueue q(4, 1200);
    CHECK(q.push_group({OutboundMqttMsg{"snap/1", std::string(400, 'J'), 1, false, true, 0},
                        OutboundMqttMsg{"evt/1", "e1", 1, false, false, 0}}));
    CHECK(q.push_group({OutboundMqttMsg{"snap/2", std::string(400, 'K'), 1, false, true, 0},
                        OutboundMqttMsg{"evt/2", "e2", 1, false, false, 0}}));
    // Push 3rd group -> evicts BOTH snap/1 and evt/1 atomically!
    CHECK(!q.push_group({OutboundMqttMsg{"snap/3", std::string(400, 'L'), 1, false, true, 0},
                         OutboundMqttMsg{"evt/3", "e3", 1, false, false, 0}}));
    OutboundMqttMsg m;
    CHECK(q.pop(m) && m.topic == "snap/2");
    CHECK(q.pop(m) && m.topic == "evt/2");
    q.upsert_retained(OutboundMqttMsg{"s", "old", 1, true, false, 0});
    q.upsert_retained(OutboundMqttMsg{"s", "new", 1, true, false, 0});
    CHECK(q.pop(m) && (m.payload == "e3" || m.topic == "snap/3"));
    BoundedMqttQueue q2(8, 1024);
    q2.upsert_retained(OutboundMqttMsg{"s", "old", 1, true, false, 0});
    q2.upsert_retained(OutboundMqttMsg{"s", "new", 1, true, false, 0});
    CHECK(q2.size() == 1 && q2.pop(m) && m.payload == "new");

    // Byte-budget-only eviction (entry count 100 >> 2) + pop_group replay integrity (M03/M10/m05).
    BoundedMqttQueue qb(100, 1024);
    CHECK(qb.push_group({OutboundMqttMsg{"s/1", std::string(400, 'a'), 1, false, true, 0},
                         OutboundMqttMsg{"e/1", "1", 1, false, false, 0}}));
    CHECK(!qb.push_group({OutboundMqttMsg{"s/2", std::string(700, 'b'), 1, false, true, 0},
                          OutboundMqttMsg{"e/2", "2", 1, false, false, 0}}));
    std::vector<OutboundMqttMsg> grp;
    CHECK(qb.pop_group(grp) && grp.size() == 2 && grp[0].topic == "s/2" && grp[1].topic == "e/2");
    CHECK(qb.size() == 0);

    // M03: partial group send failure (1st succeeds, 2nd fails) requeues ENTIRE group!
    int call_n = 0;
    auto fail_second = [&](const OutboundMqttMsg&) { return (++call_n == 1); };
    std::vector<OutboundMqttMsg> gdir = {
        OutboundMqttMsg{"snap/d", "JPEG", 1, false, true, 0},
        OutboundMqttMsg{"evt/d", "EV", 1, false, false, 0}};
    CHECK(!submit_group_atomic(qb, std::move(gdir), fail_second, false));
    CHECK(qb.pop_group(grp) && grp.size() == 2 && grp[0].topic == "snap/d" && grp[1].topic == "evt/d");
    call_n = 0;
    CHECK(!submit_group_atomic(qb, std::move(grp), fail_second, true));
    CHECK(qb.pop_group(grp) && grp.size() == 2 && grp[0].topic == "snap/d" && grp[1].topic == "evt/d");
    size_t sent_ok = 0;
    CHECK(submit_group_atomic(qb, std::move(grp), [](const OutboundMqttMsg&) { return true; }, true, &sent_ok));
    CHECK(sent_ok == 2);

    // N02: historical MID outside shutdown window must NOT confirm offline delivery.
    OfflineAckTracker ack;
    std::atomic<bool> conn{true};
    ack.on_publish_ack(42);  // unrelated historical publish
    ack.begin_wait();
    CHECK(!ack.wait_for_mid(42, conn, std::chrono::milliseconds(30)));
    ack.begin_wait();
    ack.on_publish_ack(99);  // early in-window PUBACK before wait_for_mid()
    CHECK(ack.wait_for_mid(99, conn, std::chrono::milliseconds(50)));
    ack.begin_wait();
    std::thread disc_t([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        conn.store(false);
        ack.notify_disconnect();
    });
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(!ack.wait_for_mid(100, conn, std::chrono::milliseconds(2000)));
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    disc_t.join();
    CHECK(elapsed_ms < 500);

#ifdef VISION_EDGE_WITH_OPENCV
    // Paint red top/bottom letterbox bars and green center 16:9 content (640x360 at y=[140,500)).
    std::vector<uint8_t> rgb(640 * 640 * 3, 0);
    for (int y = 0; y < 640; ++y) {
        for (int x = 0; x < 640; ++x) {
            size_t i = static_cast<size_t>((y * 640 + x) * 3);
            if (y >= 140 && y < 500) { rgb[i] = 0; rgb[i + 1] = 240; rgb[i + 2] = 0; }
            else { rgb[i] = 240; rgb[i + 1] = 0; rgb[i + 2] = 0; }
        }
    }
    std::vector<uint8_t> jpg;
    CHECK(encode_jpeg_cropped_capped(rgb.data(), 640, 640, 1280, 720, 200 * 1024, jpg));
    CHECK(jpg.size() >= 4 && jpg[0] == 0xFF && jpg[1] == 0xD8 && jpg.size() <= 200 * 1024);
    cv::Mat dec = cv::imdecode(jpg, cv::IMREAD_COLOR);
    CHECK(!dec.empty() && dec.cols == 640 && dec.rows == 360);
    if (!dec.empty()) {
        cv::Vec3b top = dec.at<cv::Vec3b>(2, 320); // BGR: green content, NOT red bar
        CHECK(top[1] > 180 && top[2] < 60);
    }
#endif

    // Split HTTP request line + CORS opt-in + real TTL snapshot expiration (M17/M19/M22/m05/m07).
    HttpPreview srv;
    CHECK(srv.start("127.0.0.1", 0, "cam-0", 4096, "", []() { return "{\"status\":\"ok\"}"; }));
    const int p = srv.port();
    CHECK(http_req(p, "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n").find("200 OK") != std::string::npos);
    srv.update_snapshot({0xFF, 0xD8, 0xFF, 0xE0});
    std::string r = http_req(p, "GET /preview/cam-0.jpg HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r.find("200 OK") != std::string::npos && r.find("Access-Control-Allow-Origin") == std::string::npos);
    std::vector<uint8_t> snap_out;
    usleep(5000);
    CHECK(!srv.get_snapshot(snap_out, 1));
    srv.clear_snapshot();
    CHECK(http_req(p, "GET /snapshot.jpg HTTP/1.1\r\nHost: localhost\r\n\r\n").find("503 Service Unavailable") != std::string::npos);
    srv.stop();
}

void test_parking_profiles(const std::string& dump_dir) {
    const std::string state_path = write_temp_file("");
    const std::string slot_state_path = write_temp_file("");
    unlink(state_path.c_str());
    unlink(slot_state_path.c_str());
    std::string err;

    // 1. parking_counting_v1 validation & negative cases (incl. M01/M11).
    Json cnt = {
        {"schema", "vb.config/1"}, {"device_id", "gate-north-01"},
        {"backend", Json{{"name", "cvi"}, {"model_path", "/m.cvimodel"}, {"model_sha256", kDummySha},
                         {"decoder", Json{{"type", "yolov8_dfl"}, {"num_classes", 80}, {"reg_max", 16}}}}},
        {"tracker", Json{{"enabled", true}, {"min_hits", 1}, {"anchor", "bottom_center"}}},
        {"mqtt", Json{{"host", "127.0.0.1"}, {"port", 1883}}},
        {"streams", Json::array({Json{{"stream_id", "entrance-1"}, {"url", "camera://vpss0"},
            {"options", Json{{"max_fps", 10}, {"analyzers", Json::array({
                Json{{"name", "line_cross"}, {"config", Json{{"lines", Json::array({Json{
                    {"id", "gate-line"}, {"a", Json::array({0.5, 0.0})}, {"b", Json::array({0.5, 1.0})}}})},
                    {"band", 0.01}, {"min_track_frames", 1}, {"min_travel", 0.01},
                    {"classes", Json::array({2, 3, 5, 7})}}}}})}}}}})},
        {"app", Json{{"name", "parking-counting"}, {"options", Json{
            {"output", Json{{"profile", "parking_counting_v1"}, {"site_id", "lot-a"},
                            {"entrance_id", "gate-north-01"}, {"in_direction", "forward"},
                            {"capacity", 120}, {"initial_occupancy", 0}, {"state_file", state_path}}}}}}},
    };
    AppConfig ccfg;
    CHECK(parse_config_json(cnt.dump(), ccfg, err));
    CHECK(ccfg.mqtt.topic_root == "lot-a/parking/gate-north-01");
    auto bad = cnt; bad["tracker"]["enabled"] = false; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["site_id"] = "BAD_SITE"; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["in_direction"] = "sideways"; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["capacity"] = nullptr; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["state_file"] = ""; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["state_file"] = std::string("/tmp/a\0b.json", 13); CHECK(!parse_config_json(bad.dump(), ccfg, err));  // N12
    bad = cnt; bad["mqtt"]["queue_limit"] = 1; CHECK(!parse_config_json(bad.dump(), ccfg, err));  // M25
    bad = cnt; bad["app"]["options"]["output"]["profile"] = nullptr; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["profile"] = "vb_default"; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["heartbeat_s"] = 30.0; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["publish_hz"] = 2.0; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["app"]["options"]["output"]["topic_template"] = "a/b"; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["mqtt"]["enabled"] = false; CHECK(!parse_config_json(bad.dump(), ccfg, err));
    bad = cnt; bad["streams"][0]["options"]["analyzers"].push_back(cnt["streams"][0]["options"]["analyzers"][0]);
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("exactly one") != std::string::npos);  // M33
    // M34/M35: duplicate segment geometry (reversed/float-colliding) and malformed endpoints must be rejected.
    bad = cnt;
    bad["streams"][0]["options"]["analyzers"][0]["config"]["lines"].push_back(
        Json{{"id", "gate-line-rev"}, {"a", Json::array({0.5, 1.0})}, {"b", Json::array({0.5, 0.0})}});
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("duplicate") != std::string::npos);
    bad = cnt;
    bad["streams"][0]["options"]["analyzers"][0]["config"]["lines"].push_back(
        Json{{"id", "gate-line-f32"}, {"a", Json::array({0.50000001, 0.0})}, {"b", Json::array({0.5, 1.0})}});
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("duplicate") != std::string::npos);
    // Near-vertical orientation boundary: (0.5000001,0)->(0.5,1) vs (0.5,0)->(0.5,1) must also be rejected.
    bad = cnt;
    bad["streams"][0]["options"]["analyzers"][0]["config"]["lines"].push_back(
        Json{{"id", "gate-line-nv"}, {"a", Json::array({0.5000001, 0.0})}, {"b", Json::array({0.5, 1.0})}});
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("duplicate") != std::string::npos);
    bad = cnt;
    bad["streams"][0]["options"]["analyzers"][0]["config"]["lines"][0]["a"] = Json::array({0.5});
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("2-number") != std::string::npos);
    bad = cnt;
    bad["streams"][0]["options"]["analyzers"][0]["config"]["lines"][0]["a"] = Json::array({0.5, 0.0, 1.0});
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("2-number") != std::string::npos);
    // M35/M37/N19: float overflow (1e40), non-string id, and >64 lines must be rejected before analyzer init.
    bad = cnt;
    bad["streams"][0]["options"]["analyzers"][0]["config"]["lines"][0]["a"] = Json::array({1e40, 0.0});
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("finite float") != std::string::npos);
    bad = cnt;
    bad["streams"][0]["options"]["analyzers"][0]["config"]["lines"][0]["id"] = 123;
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("string") != std::string::npos);
    bad = cnt;
    auto& lines65 = bad["streams"][0]["options"]["analyzers"][0]["config"]["lines"];
    for (int i = 0; i < 64; ++i) {
        lines65.push_back(Json{{"id", "l" + std::to_string(i)}, {"a", Json::array({0.0, 0.01 * i})}, {"b", Json::array({1.0, 0.01 * i})}});
    }
    CHECK(!parse_config_json(bad.dump(), ccfg, err) && err.find("[1, 64]") != std::string::npos);
    CHECK(parse_config_json(cnt.dump(), ccfg, err));
    CliOptions cli; cli.disable_mqtt = true;
    AppConfig c_nomq = ccfg; CHECK(!apply_cli_overrides(cli, c_nomq, err));  // M15
    CHECK(!is_valid_day_key("9999-99-99") && !is_valid_day_key("2025-02-29") && !is_valid_day_key("2025-13-01"));
    CHECK(is_valid_day_key("2024-02-29") && is_valid_day_key("2026-12-23"));  // N05

    // Pipeline + ParkingState crossing (boot -> in -> reload -> corrupt reject -> rollover -> symlink reject).
    std::vector<ParkingMqttMsg> boot, m_in, roll, roll2;
    auto collect = [](std::vector<ParkingMqttMsg>& dst) {
        return [&dst](const ParkingMqttMsg& m) { dst.push_back(m); };
    };
    VbPipeline cpipe; CHECK(cpipe.init(ccfg, false, err));
    ParkingState pst; CHECK(pst.init(ccfg, 1735689600000ULL, 0, err));
    CHECK(pst.on_tick_publish(1735689600000ULL, 0, collect(boot), &err));
    CHECK(boot.size() == 1 && boot[0].topic == "lot-a/parking/gate-north-01/occupancy" && boot[0].retain);
    auto step_car = [&](uint64_t seq, double t, float cx, int cls) {
        return cpipe.step(PipelineInput{seq, 1735689601000.0, t, 1280, 720, 640, 640,
                                        {RawDet{cx, 0.50f, 0.14f, 0.16f, 0.88f, cls}}});
    };
    CHECK(pst.on_frame_publish(step_car(1, 0.0, 0.42f, 2), 1735689601000ULL, 100, collect(m_in), &err));
    CHECK(pst.on_frame_publish(step_car(2, 0.2, 0.50f, 2), 1735689601200ULL, 300, collect(m_in), &err));
    CHECK(pst.on_frame_publish(step_car(3, 0.4, 0.58f, 2), 1735689601400ULL, 500, collect(m_in), &err));
    CHECK(m_in.size() == 2 && m_in[0].topic == "lot-a/parking/gate-north-01/crossing" && !m_in[0].retain);
    auto jcr = Json::parse(m_in[0].payload);
    auto joc = Json::parse(m_in[1].payload);
    CHECK(jcr["direction"] == "in" && jcr["vehicle_class"] == "car" && jcr["occupancy_after"] == 1);
    CHECK(joc["occupancy"] == 1 && joc["free"] == 119 && joc["in_today"] == 1 && joc["out_today"] == 0);

    // M10: mark_replayed_json sets replayed=true without altering event_id or seq.
    std::string replayed = m_in[0].payload;
    CHECK(mark_replayed_json(replayed));
    auto jr = Json::parse(replayed);
    CHECK(jr["replayed"] == true && jr["event_id"] == jcr["event_id"] && jr["seq"] == jcr["seq"]);

    // Reload preserves occupancy, in_today, and monotonic seq; forward-only local rollover.
    ParkingState pst2; CHECK(pst2.init(ccfg, 1735689602000ULL, 0, err));
    CHECK(pst2.on_tick_publish(1735689602000ULL, 10000, collect(roll), &err));  // boot (same local day)
    CHECK(roll.size() == 1 && Json::parse(roll[0].payload)["reason"] == "boot");
    CHECK(pst2.on_tick_publish(1735862406000ULL, 11000, collect(roll2), &err));  // +2 days guarantees local rollover in any TZ
    CHECK(roll2.size() == 1);
    auto jrl = Json::parse(roll2[0].payload);
    CHECK(jrl["reason"] == "daily_rollover" && jrl["occupancy"] == 1 && jrl["in_today"] == 0 && jrl["seq"] > joc["seq"]);
    // Backwards pre-midnight tick must NOT roll back!
    std::vector<ParkingMqttMsg> back;
    CHECK(pst2.on_tick_publish(1735689603000ULL, 12000, collect(back), &err) && back.empty());
    unlink(state_path.c_str());

    // M02/N05/N06: empty JSON, impossible day_key, UINT64_MAX counter, and symlink must fail closed.
    const std::string bad_st_p = write_temp_file("{}");
    AppConfig bad_st_cfg = ccfg; bad_st_cfg.app.output.parking.state_file = bad_st_p;
    ParkingState bad_st; CHECK(!bad_st.init(bad_st_cfg, 1735689600000ULL, 0, err));
    unlink(bad_st_p.c_str());
    const std::string bad_day_p = write_temp_file(R"({"profile":"parking_counting_v1","site_id":"lot-a","camera_id":"gate-north-01","seq":1,"day_key":"9999-99-99","occupancy":0,"in_today":0,"out_today":0})");
    bad_st_cfg.app.output.parking.state_file = bad_day_p;
    CHECK(!bad_st.init(bad_st_cfg, 1735689600000ULL, 0, err) && err.find("day_key") != std::string::npos);
    unlink(bad_day_p.c_str());
    const std::string max_occ_p = write_temp_file(R"({"profile":"parking_counting_v1","site_id":"lot-a","camera_id":"gate-north-01","seq":1,"day_key":"2025-01-01","occupancy":18446744073709551615,"in_today":0,"out_today":0})");
    bad_st_cfg.app.output.parking.state_file = max_occ_p;
    CHECK(!bad_st.init(bad_st_cfg, 1735689600000ULL, 0, err) && err.find("occupancy") != std::string::npos);
    unlink(max_occ_p.c_str());
    // M36: state_file from a different site_id must fail closed.
    const std::string wrong_site_p = write_temp_file(R"({"profile":"parking_counting_v1","site_id":"lot-other","camera_id":"gate-north-01","seq":1,"day_key":"2025-01-01","occupancy":5,"in_today":5,"out_today":0})");
    bad_st_cfg.app.output.parking.state_file = wrong_site_p;
    CHECK(!bad_st.init(bad_st_cfg, 1735689600000ULL, 0, err) && err.find("site_id") != std::string::npos);
    unlink(wrong_site_p.c_str());
    // M29/N15: lexical & hardlink alias checks (with valid JSON) + sanitized JSON parse errors.
    {
        auto lex_bad = cnt;
        lex_bad["mqtt"]["password_file"] = state_path;
        AppConfig lex_cfg;
        CHECK(!parse_config_json(lex_bad.dump(), lex_cfg, err) && err.find("alias") != std::string::npos);
        const std::string valid_hl = write_temp_file(R"({"profile":"parking_counting_v1","site_id":"lot-a","camera_id":"gate-north-01","seq":1,"day_key":"2025-01-01","occupancy":0,"in_today":0,"out_today":0})");
        const std::string link_p = valid_hl + ".hl";
        CHECK(link(valid_hl.c_str(), link_p.c_str()) == 0);
        AppConfig alias_cfg = ccfg;
        alias_cfg.mqtt.password_file = valid_hl;
        alias_cfg.app.output.parking.state_file = link_p;
        ParkingState alias_st;
        CHECK(!alias_st.init(alias_cfg, 1735689600000ULL, 0, err) && err.find("alias") != std::string::npos);
        unlink(link_p.c_str());
        unlink(valid_hl.c_str());
        const std::string secret_tok = "TOP_SECRET_TOK_9981";
        const std::string sec_p = write_temp_file(secret_tok);
        AppConfig bad_json_cfg = ccfg;
        bad_json_cfg.app.output.parking.state_file = sec_p;
        ParkingState bj_st;
        CHECK(!bj_st.init(bad_json_cfg, 1735689600000ULL, 0, err) && err.find(secret_tok) == std::string::npos);
        // N14: failed re-init clears initialized_ so subsequent ticks are no-ops.
        CHECK(bj_st.init(ccfg, 1735689600000ULL, 0, err) && bj_st.initialized());
        CHECK(!bj_st.init(bad_json_cfg, 1735689600000ULL, 0, err) && !bj_st.initialized());
        unlink(sec_p.c_str());
        // M30: trailing NUL byte + garbage after valid JSON must fail closed.
        std::string nul_raw = R"({"profile":"parking_counting_v1","site_id":"lot-a","camera_id":"gate-north-01","seq":1,"day_key":"2025-01-01","occupancy":0,"in_today":0,"out_today":0})";
        nul_raw.push_back('\0');
        nul_raw += "garbage";
        const std::string nul_p = write_temp_file(nul_raw);
        AppConfig nul_cfg = ccfg; nul_cfg.app.output.parking.state_file = nul_p;
        ParkingState nul_st;
        CHECK(!nul_st.init(nul_cfg, 1735689600000ULL, 0, err) && err.find("NUL") != std::string::npos);
        unlink(nul_p.c_str());
    }
    // M32: local_day_key must stay inside [1970-01-01, 2100-12-31] even at epoch in negative UTC offset.
    {
        const char* prev_tz = getenv("TZ");
        std::string saved_tz = prev_tz ? prev_tz : "";
        setenv("TZ", "UTC+5", 1);  // POSIX sign: UTC+5 == UTC-05:00
        CHECK(is_valid_day_key(local_day_key(0)));
        if (prev_tz) setenv("TZ", saved_tz.c_str(), 1);
        else unsetenv("TZ");
        tzset();
    }
    // M31/N17: parking_slots_v1 must independently reject missing day_key, occupancy, in_today, or out_today.
    {
        Json slt_min = {
            {"schema", "vb.config/1"}, {"device_id", "bay-cam-b1"},
            {"backend", Json{{"name", "cvi"}, {"model_path", "/m.cvimodel"}, {"model_sha256", kDummySha}}},
            {"tracker", Json{{"enabled", false}}}, {"mqtt", Json{{"host", "127.0.0.1"}, {"port", 1883}}},
            {"streams", Json::array({Json{{"stream_id", "b1-row-a"}, {"url", "camera://vpss0"},
                {"options", Json{{"analyzers", Json::array({Json{{"name", "slot_coverage"}, {"config", Json{
                    {"slots", Json::array({Json{{"id", "B1-023"},
                        {"polygon", Json::array({Json::array({0.2, 0.5}), Json::array({0.8, 0.5}),
                                                 Json::array({0.8, 0.9}), Json::array({0.2, 0.9})})}}})}}}}})}}}}})},
            {"app", Json{{"name", "parking-slots"}, {"options", Json{
                {"output", Json{{"profile", "parking_slots_v1"}, {"site_id", "lot-a"}, {"state_file", ""}}}}}}},
        };
        const Json full = {{"profile", "parking_slots_v1"}, {"site_id", "lot-a"}, {"camera_id", "b1-row-a"}, {"seq", 1},
                           {"day_key", "2025-01-01"}, {"occupancy", 0}, {"in_today", 0}, {"out_today", 0}};
        for (const char* k : {"day_key", "occupancy", "in_today", "out_today"}) {
            Json missing = full;
            missing.erase(k);
            const std::string partial_p = write_temp_file(missing.dump());
            slt_min["app"]["options"]["output"]["state_file"] = partial_p;
            AppConfig sp_cfg; CHECK(parse_config_json(slt_min.dump(), sp_cfg, err));
            ParkingState sp_st;
            CHECK(!sp_st.init(sp_cfg, 1735689600000ULL, 0, err) && err.find(k) != std::string::npos);
            unlink(partial_p.c_str());
        }
    }
    const std::string sym_p = state_path + ".lnk";
    CHECK(symlink("/etc/hosts", sym_p.c_str()) == 0);
    AppConfig sym_cfg = ccfg; sym_cfg.app.output.parking.state_file = sym_p;
    ParkingState sym_st; CHECK(!sym_st.init(sym_cfg, 1735689600000ULL, 0, err));
    unlink(sym_p.c_str());

    // M13/M14/M16/M18/N04/N09: deterministic fault injection (disk readback, midnight rollover, drain-before-admit).
    char retry_dir_tmpl[] = "/tmp/ve_pk_retry_XXXXXX";
    CHECK(mkdtemp(retry_dir_tmpl) != nullptr);
    const std::string retry_dir(retry_dir_tmpl);
    AppConfig rcfg = ccfg;
    rcfg.app.output.parking.state_file = retry_dir + "/state.json";
    ParkingState rst;
    CHECK(rst.init(rcfg, 1735689600000ULL, 0, err));
    std::vector<ParkingMqttMsg> rout;
    CHECK(rst.on_tick_publish(1735689600000ULL, 0, collect(rout), &err) && rout.size() == 1);
    PipelineOutput cross_ev;
    cross_ev.events.push_back(PipelineEvent{"line_cross", "line_cross", 7, R"({"class_id":2,"direction":"forward","score":0.9})", {}, false});
    auto read_json_file = [](const std::string& p) {
        std::ifstream ifs(p);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return Json::parse(txt);
    };
    // M13: post-rename fsync(dir_fd) failure holds MQTT, commits disk seq=3/occ=1, reconciles before seq=4/5.
    bool fail_sync = true;
    rst.set_dir_sync_fn([&fail_sync](int fd) { return fail_sync ? (errno = EIO, -1) : fsync(fd); });
    CHECK(!rst.on_frame_publish(cross_ev, 1735689601000ULL, 1000, collect(rout), &err));
    CHECK(rst.degraded() && rout.size() == 1);
    auto disk_mid = read_json_file(rcfg.app.output.parking.state_file);
    CHECK(disk_mid["seq"] == 3 && disk_mid["occupancy"] == 1);
    CHECK(!rst.on_frame_publish(cross_ev, 1735689602000ULL, 2000, collect(rout), &err));
    CHECK(rst.degraded() && rout.size() == 1);
    disk_mid = read_json_file(rcfg.app.output.parking.state_file);
    CHECK(disk_mid["seq"] == 3 && disk_mid["occupancy"] == 1);
    fail_sync = false;
    CHECK(rst.on_tick_publish(1735689603000ULL, 3000, collect(rout), &err));
    CHECK(!rst.degraded() && rout.size() == 5);
    CHECK(Json::parse(rout[1].payload)["seq"] == 2 && Json::parse(rout[2].payload)["seq"] == 3);
    CHECK(Json::parse(rout[3].payload)["seq"] == 4 && Json::parse(rout[4].payload)["seq"] == 5);
    CHECK(Json::parse(rout[4].payload)["occupancy"] == 2);
    // B02: failed file write must NOT invoke rename and must leave previous valid state intact on disk.
    bool fail_write = true, rename_called_on_bad_write = false;
    rst.set_write_fn([&fail_write](int, const std::string&) { return !fail_write; });
    rst.set_rename_fn([&rename_called_on_bad_write](int dfd, const char* tmp, const char* base) {
        rename_called_on_bad_write = true;
        return renameat(dfd, tmp, dfd, base);
    });
    CHECK(!rst.on_frame_publish(cross_ev, 1735689603500ULL, 3500, collect(rout), &err));
    CHECK(!rename_called_on_bad_write && rst.degraded() && rout.size() == 5);
    CHECK(read_json_file(rcfg.app.output.parking.state_file)["seq"] == 5);
    fail_write = false;
    rst.set_write_fn(nullptr);
    // M14/N09: deterministic pre-rename failure (works as root too).
    bool fail_ren = true;
    rst.set_rename_fn([&fail_ren](int dfd, const char* tmp, const char* base) {
        return fail_ren ? (errno = ENOSPC, -1) : renameat(dfd, tmp, dfd, base);
    });
    CHECK(!rst.on_frame_publish(cross_ev, 1735689604000ULL, 4000, collect(rout), &err));
    CHECK(rst.degraded() && rout.size() == 5);
    CHECK(read_json_file(rcfg.app.output.parking.state_file)["seq"] == 5);
    fail_ren = false;
    CHECK(rst.on_tick_publish(1735689605000ULL, 5000, collect(rout), &err));
    CHECK(!rst.degraded() && rout.size() == 9 && Json::parse(rout[8].payload)["occupancy"] == 4);
    // M16: first crossing after local midnight rolls over BEFORE incrementing today's counters.
    std::vector<ParkingMqttMsg> mid_out;
    CHECK(rst.on_frame_publish(cross_ev, 1735862406000ULL, 6000, collect(mid_out), &err));
    CHECK(mid_out.size() == 3);
    CHECK(Json::parse(mid_out[0].payload)["reason"] == "daily_rollover" &&
          Json::parse(mid_out[0].payload)["in_today"] == 0 && Json::parse(mid_out[0].payload)["occupancy"] == 4);
    CHECK(Json::parse(mid_out[1].payload)["schema"] == "parking.crossing/1");
    CHECK(Json::parse(mid_out[2].payload)["reason"] == "crossing" &&
          Json::parse(mid_out[2].payload)["in_today"] == 1 && Json::parse(mid_out[2].payload)["occupancy"] == 5);
    // M20: delayed pre-midnight frame after rollover increments occupancy WITHOUT charging today's in_today.
    std::vector<ParkingMqttMsg> late_out;
    CHECK(rst.on_frame_publish(cross_ev, 1735689606000ULL, 6500, collect(late_out), &err));
    CHECK(late_out.size() == 2 && Json::parse(late_out[1].payload)["occupancy"] == 6 &&
          Json::parse(late_out[1].payload)["in_today"] == 1);
    // M18: queue at 256 drains BEFORE admitting 257th (no loss); overflow during outage latches degraded.
    std::vector<ParkingMqttMsg> q_out;
    fail_ren = true;
    for (int i = 0; i < 256; ++i) {
        CHECK(!rst.on_frame_publish(cross_ev, 1735862407000ULL + i, 7000 + i, collect(q_out), &err));
    }
    fail_ren = false;
    CHECK(rst.on_frame_publish(cross_ev, 1735862408000ULL, 8000, collect(q_out), &err));
    CHECK(!rst.degraded() && q_out.size() == 257u * 2u && Json::parse(q_out.back().payload)["occupancy"] == 6 + 257);
    // M26: single frame containing 257 crossings while storage is healthy emits all 514 messages with zero loss.
    PipelineOutput burst_ev;
    for (int i = 0; i < 257; ++i) {
        burst_ev.events.push_back(PipelineEvent{"line_cross", "line_cross", static_cast<uint32_t>(100 + i),
                                                R"({"class_id":2,"direction":"forward","score":0.9})", {}, false});
    }
    std::vector<ParkingMqttMsg> b_out;
    CHECK(rst.on_frame_publish(burst_ev, 1735862408500ULL, 8500, collect(b_out), &err));
    CHECK(!rst.degraded() && b_out.size() == 514u &&
          Json::parse(b_out.back().payload)["occupancy"] == 6 + 257 + 257);
    q_out.clear();
    fail_ren = true;
    for (int i = 0; i < 257; ++i) {
        CHECK(!rst.on_frame_publish(cross_ev, 1735862409000ULL + i, 9000 + i, collect(q_out), &err));
    }
    fail_ren = false;
    CHECK(rst.on_tick_publish(1735862410000ULL, 10000, collect(q_out), &err));
    CHECK(rst.degraded());  // event_loss_occurred_ remains latched even after storage recovers!
    unlink(rcfg.app.output.parking.state_file.c_str());
    rmdir(retry_dir.c_str());

    // 2. parking_slots_v1 with slot_coverage (tracker=false, camera_id==stream_id, changed=[] on outage/recovery).
    Json slt = {
        {"schema", "vb.config/1"}, {"device_id", "bay-cam-b1"},
        {"backend", Json{{"name", "cvi"}, {"model_path", "/m.cvimodel"}, {"model_sha256", kDummySha}}},
        {"tracker", Json{{"enabled", false}}},
        {"mqtt", Json{{"host", "127.0.0.1"}, {"port", 1883}}},
        {"streams", Json::array({Json{{"stream_id", "b1-row-a"}, {"url", "camera://vpss0"},
            {"options", Json{{"max_fps", 2}, {"analyzers", Json::array({
                Json{{"name", "slot_coverage"}, {"config", Json{
                    {"occupied_ratio", 0.30}, {"free_ratio", 0.15}, {"hold_s", 1.0}, {"free_hold_s", 1.0},
                    {"classes", Json::array({2, 5, 7})},
                    {"slots", Json::array({Json{{"id", "B1-023"},
                        {"polygon", Json::array({Json::array({0.2, 0.5}), Json::array({0.8, 0.5}),
                                                 Json::array({0.8, 0.9}), Json::array({0.2, 0.9})})}}})}}}}})}}}}})},
        {"app", Json{{"name", "parking-slots"}, {"options", Json{
            {"output", Json{{"profile", "parking_slots_v1"}, {"site_id", "lot-a"},
                            {"state_file", slot_state_path}, {"heartbeat_s", 60.0}, {"unknown_after_s", 10.0}}}}}}},
    };
    auto bad_s = slt; bad_s["app"]["options"]["output"]["camera_id"] = "other-cam";
    AppConfig scfg; CHECK(!parse_config_json(bad_s.dump(), scfg, err));  // M08
    bad_s = slt; bad_s["streams"][0]["options"]["analyzers"].push_back(slt["streams"][0]["options"]["analyzers"][0]);
    CHECK(!parse_config_json(bad_s.dump(), scfg, err));  // M09
    CHECK(parse_config_json(slt.dump(), scfg, err));
    CHECK(scfg.mqtt.topic_root == "lot-a/parking/b1-row-a");
    // Extraneous line_cross with invalid id=123 on parking_slots_v1 must fail cleanly without uncaught exception.
    {
        auto slt_lc = slt;
        slt_lc["tracker"]["enabled"] = true;
        slt_lc["streams"][0]["options"]["analyzers"].push_back(Json{
            {"name", "line_cross"}, {"config", Json{{"lines", Json::array({Json{
                {"id", 123}, {"a", Json::array({0.1, 0.5})}, {"b", Json::array({0.9, 0.5})}}})}}}});
        AppConfig lc_cfg;
        CHECK(parse_config_json(slt_lc.dump(), lc_cfg, err));
        VbPipeline lc_pipe;
        CHECK(!lc_pipe.init(lc_cfg, false, err));
    }

    std::vector<ParkingMqttMsg> sboot, sboot_dup, sm1, sm_empty, sm2, sm_down, sm_rec;
    VbPipeline spipe; CHECK(spipe.init(scfg, false, err));
    ParkingState sst; CHECK(sst.init(scfg, 1735689600000ULL, 0, err));
    CHECK(sst.on_tick_publish(1735689600000ULL, 0, collect(sboot), &err));
    CHECK(sboot.size() == 1 && Json::parse(sboot[0].payload)["unknown"] == 1);
    // N10: boot at mono_ms==0 must NOT trigger an immediate duplicate heartbeat before heartbeat_s.
    CHECK(sst.on_tick_publish(1735689605000ULL, 5000, collect(sboot_dup), &err) && sboot_dup.empty());
    auto s_empty = spipe.step(PipelineInput{1, 1735689601000.0, 0.0, 640, 640, 640, 640, {}});
    CHECK(sst.on_frame_publish(s_empty, 1735689601000ULL, 1000, collect(sm1), &err));
    CHECK(sm1.size() == 1 && Json::parse(sm1[0].payload)["free"] == 1);
    auto s_car0 = spipe.step(PipelineInput{2, 1735689602000.0, 1.0, 640, 640, 640, 640,
                                           {RawDet{0.5f, 0.65f, 0.6f, 0.5f, 0.9f, 2}}});
    CHECK(sst.on_frame_publish(s_car0, 1735689602000ULL, 2000, collect(sm_empty), &err) && sm_empty.empty());
    auto s_car1 = spipe.step(PipelineInput{3, 1735689603200.0, 2.2, 640, 640, 640, 640,
                                           {RawDet{0.5f, 0.65f, 0.6f, 0.5f, 0.9f, 2}}});
    CHECK(sst.on_frame_publish(s_car1, 1735689603200ULL, 3200, collect(sm2), &err));
    CHECK(sm2.size() == 1);
    auto jsm2 = Json::parse(sm2[0].payload);
    CHECK(jsm2["occupied"] == 1 && jsm2["free"] == 0 && jsm2["stream_ok"] == true && jsm2["changed"][0] == "B1-023");
    // M12/M17/N03/N04/N09: deterministic pre-rename outage + frame-preserved slot transitions + degraded clear.
    char slt_dir_tmpl[] = "/tmp/ve_slt_retry_XXXXXX";
    CHECK(mkdtemp(slt_dir_tmpl) != nullptr);
    const std::string slt_dir(slt_dir_tmpl);
    scfg.app.output.parking.state_file = slt_dir + "/slots.state.json";
    ParkingState sst_r; CHECK(sst_r.init(scfg, 1735689600000ULL, 0, err));
    bool s_fail_ren = false;
    sst_r.set_rename_fn([&s_fail_ren](int dfd, const char* tmp, const char* base) {
        return s_fail_ren ? (errno = ENOSPC, -1) : renameat(dfd, tmp, dfd, base);
    });
    std::vector<ParkingMqttMsg> sr_out;
    PipelineOutput ch_free, ch_occ;
    ch_free.events.push_back(PipelineEvent{"slot_coverage", "slot_change", 0, R"({"slot_id":"B1-023","state":"free","coverage":0.0})", {}, false});
    ch_occ.events.push_back(PipelineEvent{"slot_coverage", "slot_change", 0, R"({"slot_id":"B1-023","state":"occupied","coverage":0.8})", {}, false});
    CHECK(sst_r.on_frame_publish(ch_free, 1735689601000ULL, 1000, collect(sr_out), &err) && sr_out.size() == 1);
    // M17 + N04: failed free->occupied followed by occupied->free must emit BOTH transitions and clear degraded!
    s_fail_ren = true;
    CHECK(!sst_r.on_frame_publish(ch_occ, 1735689602000ULL, 2000, collect(sr_out), &err));
    CHECK(!sst_r.on_frame_publish(ch_free, 1735689603000ULL, 3000, collect(sr_out), &err));
    CHECK(sst_r.degraded() && sr_out.size() == 1);
    s_fail_ren = false;
    sr_out.clear();
    CHECK(sst_r.on_tick_publish(1735689604000ULL, 4000, collect(sr_out), &err));
    CHECK(!sst_r.degraded() && sr_out.size() == 2);
    CHECK(Json::parse(sr_out[0].payload)["occupied"] == 1 && Json::parse(sr_out[0].payload)["changed"][0] == "B1-023");
    CHECK(Json::parse(sr_out[1].payload)["free"] == 1 && Json::parse(sr_out[1].payload)["changed"][0] == "B1-023");
    // M12: outage retry works deterministically via rename_fn_.
    sr_out.clear();
    s_fail_ren = true;
    CHECK(!sst_r.on_tick_publish(1735689615000ULL, 15000, collect(sr_out), &err));
    CHECK(sst_r.degraded() && sr_out.empty());
    s_fail_ren = false;
    CHECK(sst_r.on_tick_publish(1735689616000ULL, 16000, collect(sr_out), &err));
    CHECK(!sst_r.degraded() && sr_out.size() == 1 && Json::parse(sr_out[0].payload)["stream_ok"] == false);
    // N03: recovery frame carrying a real slot_change emits recovery (changed=[]) THEN transition (changed=["B1-023"]).
    sr_out.clear();
    CHECK(sst_r.on_frame_publish(ch_occ, 1735689617000ULL, 17000, collect(sr_out), &err));
    CHECK(sr_out.size() == 2);
    CHECK(Json::parse(sr_out[0].payload)["stream_ok"] == true && Json::parse(sr_out[0].payload)["changed"].empty() &&
          Json::parse(sr_out[0].payload)["free"] == 1);
    CHECK(Json::parse(sr_out[1].payload)["stream_ok"] == true && Json::parse(sr_out[1].payload)["changed"][0] == "B1-023" &&
          Json::parse(sr_out[1].payload)["occupied"] == 1);
    // M25: BoundedMqttQueue must never let non-parking/status traffic evict retained parking state.
    {
        BoundedMqttQueue pq(2, 4096);
        pq.push(OutboundMqttMsg{"lot-a/parking/gate-north-01/occupancy", R"({"seq":1,"replayed":false})", 1, true, false, 0, true});
        pq.push(OutboundMqttMsg{"lot-a/parking/gate-north-01/crossing", R"({"seq":2,"replayed":false})", 1, false, false, 0, true});
        pq.upsert_retained(OutboundMqttMsg{"lot-a/parking/gate-north-01/status", R"({"online":true})", 1, true, false, 0, false});
        OutboundMqttMsg m;
        bool saw_occ = false;
        while (pq.pop(m)) if (m.topic == "lot-a/parking/gate-north-01/occupancy") saw_occ = true;
        CHECK(saw_occ);
        // N18: failed flush requeue must set offline_queued=true on parking events so retry marks replayed=true.
        std::vector<OutboundMqttMsg> fl_grp{
            OutboundMqttMsg{"lot-a/parking/gate-north-01/crossing", R"({"seq":3,"replayed":false})", 1, false, false, 0, true, false}};
        CHECK(!submit_group_atomic(pq, std::move(fl_grp), [](const OutboundMqttMsg&) { return false; }, true));
        CHECK(pq.pop(m) && m.offline_queued);
    }
    // M23/N11: slot overflow converges latest state AND updates `since` even on occupied->free->occupied roundtrip.
    s_fail_ren = true;
    for (int i = 0; i < 128; ++i) {
        CHECK(!sst_r.on_frame_publish(ch_free, 1735689618000ULL + i * 2, 18000 + i * 2, collect(sr_out), &err));
        CHECK(!sst_r.on_frame_publish(ch_occ, 1735689618001ULL + i * 2, 18001 + i * 2, collect(sr_out), &err));
    }
    CHECK(!sst_r.on_frame_publish(ch_free, 1735689620000ULL, 20000, collect(sr_out), &err));  // overflow -> free
    s_fail_ren = false;
    sr_out.clear();
    CHECK(sst_r.on_tick_publish(1735689621000ULL, 21000, collect(sr_out), &err));
    CHECK(sst_r.degraded() && !sr_out.empty() && Json::parse(sr_out.back().payload)["free"] == 1 &&
          Json::parse(sr_out.back().payload)["occupied"] == 0);
    // N11 roundtrip: free(20000) -> occupied -> free(25000) across overflow updates `since` to 25000!
    s_fail_ren = true;
    for (int i = 0; i < 128; ++i) {
        CHECK(!sst_r.on_frame_publish(ch_occ, 1735689622000ULL + i * 2, 22000 + i * 2, collect(sr_out), &err));
        CHECK(!sst_r.on_frame_publish(ch_free, 1735689622001ULL + i * 2, 22001 + i * 2, collect(sr_out), &err));
    }
    CHECK(!sst_r.on_frame_publish(ch_occ, 1735689624000ULL, 24000, collect(sr_out), &err));
    CHECK(!sst_r.on_frame_publish(ch_free, 1735689625000ULL, 25000, collect(sr_out), &err));
    s_fail_ren = false;
    sr_out.clear();
    CHECK(sst_r.on_tick_publish(1735689626000ULL, 26000, collect(sr_out), &err));
    CHECK(Json::parse(sr_out.back().payload)["slots"][0]["since"] == 1735689625000LL);
    // N11 backward-clock roundtrip: free(25000) -> occupied(23000) -> free(24000) updates `since` to 24000.
    s_fail_ren = true;
    for (int i = 0; i < 128; ++i) {
        CHECK(!sst_r.on_frame_publish(ch_occ, 1735689627000ULL + i * 2, 27000 + i * 2, collect(sr_out), &err));
        CHECK(!sst_r.on_frame_publish(ch_free, 1735689627001ULL + i * 2, 27001 + i * 2, collect(sr_out), &err));
    }
    CHECK(!sst_r.on_frame_publish(ch_occ, 1735689623000ULL, 28000, collect(sr_out), &err));
    CHECK(!sst_r.on_frame_publish(ch_free, 1735689624000ULL, 28100, collect(sr_out), &err));
    s_fail_ren = false;
    sr_out.clear();
    CHECK(sst_r.on_tick_publish(1735689629000ULL, 29000, collect(sr_out), &err));
    CHECK(Json::parse(sr_out.back().payload)["slots"][0]["since"] == 1735689624000LL);
    // M24: pre-outage queued batch folded into recovery snapshot BEFORE recovery publishes (no stale overwrite).
    ParkingState sst_m24; CHECK(sst_m24.init(scfg, 1735689600000ULL, 0, err));
    bool m24_fail = false;
    sst_m24.set_rename_fn([&m24_fail](int dfd, const char* tmp, const char* base) {
        return m24_fail ? (errno = ENOSPC, -1) : renameat(dfd, tmp, dfd, base);
    });
    std::vector<ParkingMqttMsg> m24_out;
    CHECK(sst_m24.on_frame_publish(ch_occ, 1735689601000ULL, 1000, collect(m24_out), &err));
    m24_fail = true;
    CHECK(!sst_m24.on_frame_publish(ch_free, 1735689602000ULL, 2000, collect(m24_out), &err));  // queued pre-outage -> free
    m24_fail = false;
    m24_out.clear();
    CHECK(sst_m24.on_tick_publish(1735689615000ULL, 15000, collect(m24_out), &err));  // outage while queued free exists
    CHECK(m24_out.size() == 1 && Json::parse(m24_out[0].payload)["stream_ok"] == false);
    m24_out.clear();
    CHECK(sst_m24.on_frame_publish(PipelineOutput{}, 1735689616000ULL, 16000, collect(m24_out), &err));
    CHECK(m24_out.size() == 1 && Json::parse(m24_out[0].payload)["stream_ok"] == true &&
          Json::parse(m24_out[0].payload)["free"] == 1 && Json::parse(m24_out[0].payload)["changed"].empty());
    // M27: recovery frame carrying free->occupied fails rename, then retries -> recovery (changed=[]) THEN occupied (changed=["B1-023"]).
    m24_out.clear();
    CHECK(sst_m24.on_tick_publish(1735689630000ULL, 30000, collect(m24_out), &err));
    CHECK(m24_out.size() == 1 && Json::parse(m24_out[0].payload)["stream_ok"] == false);
    m24_fail = true;
    m24_out.clear();
    CHECK(!sst_m24.on_frame_publish(ch_occ, 1735689631000ULL, 31000, collect(m24_out), &err));
    CHECK(!sst_m24.on_frame_publish(ch_free, 1735689632000ULL, 32000, collect(m24_out), &err));
    CHECK(sst_m24.degraded() && m24_out.empty());
    m24_fail = false;
    CHECK(sst_m24.on_tick_publish(1735689633000ULL, 33000, collect(m24_out), &err));
    CHECK(!sst_m24.degraded() && m24_out.size() == 3);
    CHECK(Json::parse(m24_out[0].payload)["stream_ok"] == true && Json::parse(m24_out[0].payload)["changed"].empty() &&
          Json::parse(m24_out[0].payload)["free"] == 1);
    CHECK(Json::parse(m24_out[1].payload)["occupied"] == 1 && Json::parse(m24_out[1].payload)["changed"][0] == "B1-023");
    CHECK(Json::parse(m24_out[2].payload)["free"] == 1 && Json::parse(m24_out[2].payload)["changed"][0] == "B1-023");
    // M27 overflow + multi-transition case: pre-outage 256 batches + overflow folded on outage commit;
    // two subsequent failed recovery frames keep full independent capacity and emit in order after recovery.
    ParkingState sst_ov; CHECK(sst_ov.init(scfg, 1735689600000ULL, 0, err));
    bool ov_fail = false;
    sst_ov.set_rename_fn([&ov_fail](int dfd, const char* tmp, const char* base) {
        return ov_fail ? (errno = ENOSPC, -1) : renameat(dfd, tmp, dfd, base);
    });
    std::vector<ParkingMqttMsg> ov_out;
    CHECK(sst_ov.on_frame_publish(ch_free, 1735689640000ULL, 1000, collect(ov_out), &err));
    ov_fail = true;
    for (int i = 0; i < 128; ++i) {
        CHECK(!sst_ov.on_frame_publish(ch_occ, 1735689641000ULL + i * 2, 2000 + i * 2, collect(ov_out), &err));
        CHECK(!sst_ov.on_frame_publish(ch_free, 1735689641001ULL + i * 2, 2001 + i * 2, collect(ov_out), &err));
    }
    CHECK(!sst_ov.on_frame_publish(ch_occ, 1735689642000ULL, 3000, collect(ov_out), &err));  // pre-outage overflow -> occupied
    ov_fail = false;
    ov_out.clear();
    CHECK(sst_ov.on_tick_publish(1735689655000ULL, 16000, collect(ov_out), &err));  // commit outage (freezes pre-outage snapshot)
    CHECK(ov_out.size() == 1 && Json::parse(ov_out[0].payload)["stream_ok"] == false);
    ov_fail = true;
    ov_out.clear();
    CHECK(!sst_ov.on_frame_publish(ch_free, 1735689656000ULL, 17000, collect(ov_out), &err));  // post-outage #1 -> free
    CHECK(!sst_ov.on_frame_publish(ch_occ, 1735689657000ULL, 18000, collect(ov_out), &err));   // post-outage #2 -> occupied
    ov_fail = false;
    CHECK(sst_ov.on_tick_publish(1735689658000ULL, 19000, collect(ov_out), &err));
    CHECK(sst_ov.degraded() && ov_out.size() == 3);
    CHECK(Json::parse(ov_out[0].payload)["stream_ok"] == true && Json::parse(ov_out[0].payload)["occupied"] == 1 &&
          Json::parse(ov_out[0].payload)["changed"].empty());
    CHECK(Json::parse(ov_out[1].payload)["free"] == 1 && Json::parse(ov_out[1].payload)["changed"][0] == "B1-023");
    CHECK(Json::parse(ov_out[2].payload)["occupied"] == 1 && Json::parse(ov_out[2].payload)["changed"][0] == "B1-023");
    // Cross-profile state file rejection: counting must reject slots state file!
    {
        AppConfig cross_cfg = ccfg;
        cross_cfg.app.output.parking.state_file = scfg.app.output.parking.state_file;
        ParkingState cross_st;
        CHECK(!cross_st.init(cross_cfg, 1735689659000ULL, 0, err) && err.find("profile") != std::string::npos);
    }
    // publish_on_change=false must suppress overflow convergence after boot commits (latest state kept for heartbeat).
    {
        AppConfig hb_cfg = scfg;
        hb_cfg.app.output.parking.publish_on_change = false;
        hb_cfg.app.output.parking.state_file = slt_dir + "/hb.state.json";
        ParkingState hb_st; CHECK(hb_st.init(hb_cfg, 1735689600000ULL, 0, err));
        bool hb_fail = true;
        hb_st.set_rename_fn([&hb_fail](int dfd, const char* tmp, const char* base) {
            return hb_fail ? (errno = ENOSPC, -1) : renameat(dfd, tmp, dfd, base);
        });
        std::vector<ParkingMqttMsg> hb_out;
        for (int i = 0; i < 258; ++i) {
            CHECK(!hb_st.on_frame_publish((i % 2 == 0) ? ch_free : ch_occ, 1735689601000ULL + i, 1000 + i, collect(hb_out), &err));
        }
        hb_fail = false;
        CHECK(hb_st.on_tick_publish(1735689602000ULL, 2000, collect(hb_out), &err));
        // First queued was free, last (overflow i=257) was occupied: single boot snapshot must carry latest (since=1735689601257)!
        CHECK(hb_out.size() == 1 && Json::parse(hb_out[0].payload)["occupied"] == 1 &&
              Json::parse(hb_out[0].payload)["free"] == 0 &&
              Json::parse(hb_out[0].payload)["slots"][0]["since"] == 1735689601257LL);
        // Frame-triggered recovery: free fails rename, storage recovers on occupied frame -> single boot snapshot publishes occupied!
        ParkingState hb_fr; CHECK(hb_fr.init(hb_cfg, 1735689600000ULL, 0, err));
        bool hf_fail = true;
        hb_fr.set_rename_fn([&hf_fail](int dfd, const char* tmp, const char* base) {
            return hf_fail ? (errno = ENOSPC, -1) : renameat(dfd, tmp, dfd, base);
        });
        std::vector<ParkingMqttMsg> hf_out;
        CHECK(!hb_fr.on_frame_publish(ch_free, 1735689603000ULL, 3000, collect(hf_out), &err));
        hf_fail = false;
        CHECK(hb_fr.on_frame_publish(ch_occ, 1735689604000ULL, 4000, collect(hf_out), &err));
        CHECK(hf_out.size() == 1 && Json::parse(hf_out[0].payload)["occupied"] == 1 &&
              Json::parse(hf_out[0].payload)["free"] == 0 &&
              Json::parse(hf_out[0].payload)["slots"][0]["since"] == 1735689604000LL);
        unlink(hb_cfg.app.output.parking.state_file.c_str());
    }
    unlink(scfg.app.output.parking.state_file.c_str());
    rmdir(slt_dir.c_str());

    CHECK(sst.on_tick_publish(1735689615000ULL, 15000, collect(sm_down), &err));
    CHECK(sm_down.size() == 1);
    auto jdown = Json::parse(sm_down[0].payload);
    CHECK(jdown["stream_ok"] == false && jdown["unknown"] == 1 && jdown["changed"].empty());
    // Recovery reports stream_ok=true, occupied=1, changed=[] (N01).
    CHECK(sst.on_frame_publish(spipe.step(PipelineInput{4, 1735689616000.0, 16.0, 640, 640, 640, 640,
                                                        {RawDet{0.5f, 0.65f, 0.6f, 0.5f, 0.9f, 2}}}),
                               1735689616000ULL, 16000, collect(sm_rec), &err));
    auto jrec = Json::parse(sm_rec[0].payload);
    CHECK(sm_rec.size() == 1 && jrec["occupied"] == 1 && jrec["stream_ok"] == true && jrec["changed"].empty());
    unlink(slot_state_path.c_str());

    if (!dump_dir.empty()) {
        std::ofstream(dump_dir + "/parking_boot_occ.json") << boot[0].payload << "\n";
        std::ofstream(dump_dir + "/parking_crossing_in.json") << m_in[0].payload << "\n";
        std::ofstream(dump_dir + "/parking_occ_after.json") << m_in[1].payload << "\n";
        std::ofstream(dump_dir + "/parking_slots.json") << sm2[0].payload << "\n";
        std::ofstream(dump_dir + "/parking_slots_unhealthy.json") << sm_down[0].payload << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string dump_dir = (argc >= 3 && std::strcmp(argv[1], "--dump-dir") == 0) ? argv[2] : "";
    test_config_and_sha256();
    test_privacy_independent_of_class_filter();
    test_debounce_and_esk_and_malformed_cmds(dump_dir);
    test_queue_groups_bytes_and_http_preview();
    test_parking_profiles(dump_dir);
    if (g_failures > 0) { fprintf(stderr, "FAILED with %d errors\n", g_failures); return 1; }
    printf("ALL vision-edge host tests PASSED\n");
    return 0;
}

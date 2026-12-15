#include <getopt.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <debug_stream.h>
#include <ha_mqtt.h>
#include <sscma.h>

#include "af/app.h"
#include "af/ma_image.h"
#include "pose_detector.h"
#include "result_payload.h"

#define TAG "rehab-posture-analysis"

static struct {
    std::string model_path = "/userdata/local/models/blazepose_33kpt_cv181x_int8.cvimodel";
    std::string mqtt_host = "localhost";
    int mqtt_port = 1883;
    std::string mqtt_topic = "recamera/rehab-posture-analysis/results";

    int inference_width = 640;
    int inference_height = 640;
    int inference_fps = 15;
    int stream_width = 1280;
    int stream_height = 720;
    int stream_fps = 15;

    bool enable_debug = true;
    int debug_port = 8001;
    bool enable_rtsp = true;
    bool enable_mqtt = true;
    bool verbose = false;
} g_config;

static rehab::PoseDetector* g_detector = nullptr;
static uint32_t g_frame_id = 0;

static void print_usage(const char* prog) {
    printf("Rehab Posture Analysis for reCamera\n\n");
    printf("Usage: %s [options]\n\n", prog);
    printf("Options:\n");
    printf("  -m, --model PATH        Pose model (default: %s)\n", g_config.model_path.c_str());
    printf("  --mqtt-host HOST        MQTT broker host (default: %s)\n", g_config.mqtt_host.c_str());
    printf("  --mqtt-port PORT        MQTT broker port (default: %d)\n", g_config.mqtt_port);
    printf("  --mqtt-topic TOPIC      MQTT topic (default: %s)\n", g_config.mqtt_topic.c_str());
    printf("  --no-rtsp               Disable RTSP streaming\n");
    printf("  --no-mqtt               Disable MQTT publishing\n");
    printf("  --no-debug              Disable debug WebSocket stream\n");
    printf("  --debug-port PORT       Debug WebSocket port (default: %d)\n", g_config.debug_port);
    printf("  -v, --verbose           Verbose logging\n");
    printf("  -h, --help              This message\n");
}

static bool parse_args(int argc, char** argv) {
    static struct option long_options[] = {
        {"model", required_argument, 0, 'm'},
        {"mqtt-host", required_argument, 0, 1},
        {"mqtt-port", required_argument, 0, 2},
        {"mqtt-topic", required_argument, 0, 3},
        {"no-rtsp", no_argument, 0, 4},
        {"no-mqtt", no_argument, 0, 5},
        {"no-debug", no_argument, 0, 6},
        {"debug-port", required_argument, 0, 7},
        {"verbose", no_argument, 0, 'v'},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "m:vh", long_options, nullptr)) != -1) {
        switch (opt) {
            case 'm': g_config.model_path = optarg; break;
            case 1: g_config.mqtt_host = optarg; break;
            case 2: g_config.mqtt_port = std::stoi(optarg); break;
            case 3: g_config.mqtt_topic = optarg; break;
            case 4: g_config.enable_rtsp = false; break;
            case 5: g_config.enable_mqtt = false; break;
            case 6: g_config.enable_debug = false; break;
            case 7: g_config.debug_port = std::stoi(optarg); break;
            case 'v': g_config.verbose = true; break;
            case 'h': print_usage(argv[0]); std::exit(0);
            default: print_usage(argv[0]); return false;
        }
    }
    return true;
}

static ha_mqtt::ClientOptions mqtt_options() {
    ha_mqtt::ClientOptions opts;
    opts.app_id = "rehab-posture-analysis";
    opts.client_id = "recamera-rehab-posture";
    opts.results_topic = g_config.mqtt_topic;
    opts.legacy_host = g_config.mqtt_host;
    opts.legacy_port = static_cast<uint16_t>(g_config.mqtt_port);
    return opts;
}

static void on_frame(af::App& app, const af::VideoFrame& f, af::Result& r) {
    static std::string s_payload;
    static std::string s_debug_extra;

    ma_img_t frame = af::to_ma_img(f);
    const auto t0 = std::chrono::high_resolution_clock::now();
    const auto ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();

    const auto& subjects = g_detector->detectAll(&frame);
    const auto infer_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::high_resolution_clock::now() - t0).count();

    rehab::PayloadContext ctx;
    ctx.timestamp_ms = static_cast<uint64_t>(ts_ms);
    ctx.frame_id = g_frame_id++;
    ctx.inference_time_ms = static_cast<float>(infer_ms);
    ctx.infer_w = g_detector->inputWidth();
    ctx.infer_h = g_detector->inputHeight();
    ctx.stream_w = g_config.stream_width;
    ctx.stream_h = g_config.stream_height;
    ctx.kpt_threshold = g_detector->keypointThreshold();
    ctx.num_keypoints = g_detector->keypointCount();
    ctx.subjects = subjects;

    r.wall_ms = ctx.timestamp_ms;
    r.seq = ctx.frame_id;
    r.inference_ms = ctx.inference_time_ms;
    r.set_boxes(nullptr, 0);

    if (g_config.enable_debug && debug_stream_results_client_count() > 0) {
        s_debug_extra = rehab::buildDebugExtraJson(ctx);
        r.debug_extra = s_debug_extra;
    }

    ha_mqtt::MqttPublisher* mqtt = app.mqtt();
    if (g_config.enable_mqtt && mqtt != nullptr && mqtt->isConnected()) {
        s_payload = rehab::buildResultJson(ctx);
        r.json = s_payload;
    }

    if (g_config.verbose && (ctx.frame_id % 30 == 0)) {
        MA_LOGI(TAG, "Frame %u: subjects=%zu kpts=%d infer=%lldms",
                ctx.frame_id, subjects.size(), ctx.num_keypoints,
                static_cast<long long>(infer_ms));
    }
}

int main(int argc, char** argv) {
    if (!parse_args(argc, argv)) return 1;

    MA_LOGI(TAG, "Starting Rehab Posture Analysis (model: %s)", g_config.model_path.c_str());

    g_detector = new rehab::PoseDetector();
    if (!g_detector->init(g_config.model_path)) {
        delete g_detector;
        return 1;
    }

    af::CameraOptions cam;
    cam.width = static_cast<uint16_t>(g_detector->inputWidth());
    cam.height = static_cast<uint16_t>(g_detector->inputHeight());
    cam.fps = static_cast<uint8_t>(g_config.inference_fps);

    af::RtspOptions stream;
    stream.width = static_cast<uint16_t>(g_config.stream_width);
    stream.height = static_cast<uint16_t>(g_config.stream_height);
    stream.fps = static_cast<uint8_t>(g_config.stream_fps);

    af::App app("rehab-posture-analysis");
    app.with_camera(cam).with_stream(stream);
    if (g_config.enable_rtsp) app.with_rtsp(stream);
    if (g_config.enable_debug) app.with_debug_ws(g_config.debug_port);
    if (g_config.enable_mqtt) app.with_mqtt(mqtt_options());

    app.on_frame([&app](const af::VideoFrame& f, af::Result& r) { on_frame(app, f, r); });
    const int rc = app.run();

    delete g_detector;
    return rc;
}

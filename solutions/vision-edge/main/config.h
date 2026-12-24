#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace vision_edge {

enum class OutputProfile {
    VbDefault,
    FireSmokeV1,
    EskHubV1,
    EskDeviceV1,
    ParkingCountingV1,
    ParkingSlotsV1,
};

struct BackendConfig {
    std::string name = "cvi";
    std::string model_path;
    std::string model_sha256;          // REQUIRED: 64 lowercase hex chars
    std::string resolved_model_sha256; // computed from loaded model buffer
    bool has_input_size = false;
    int input_w = 640;
    int input_h = 640;
    int align = 0;                     // SG2002 VPSS ASPECT_RATIO_AUTO = 0 (center)
    float score_threshold = 0.35f;
    float nms_threshold = 0.45f;
    std::string decoder_type = "yolov8_dfl";
    bool has_num_classes = false;
    int num_classes = 0;
    bool has_reg_max = false;
    int reg_max = 0;
    std::vector<int> decoder_strides;
};

struct TrackerCfg {
    bool enabled = false;
    float iou_threshold = 0.2f;
    float dist_threshold = 0.15f;
    int max_misses = 15;
    float max_lost_s = 0.0f;
    int min_hits = 1;
    bool class_aware = true;
    std::string anchor = "center";
};

struct MqttCfg {
    bool enabled = true;
    std::string host = "localhost";
    int port = 1883;
    std::string username;
    std::string password;
    std::string password_file;
    std::string client_id;
    std::string topic_root;
    int status_interval_s = 30;
    int keepalive_s = 60;
    size_t queue_limit = 1024;
    size_t queue_max_bytes = 4 * 1024 * 1024;  // 4 MiB RAM ceiling for 180 MB SG2002
};

struct AnalyzerCfg {
    std::string name;
    std::string config_json = "{}";
};

struct StreamCfg {
    std::string stream_id = "cam-01";
    std::string url = "camera://vpss0";
    int max_fps = 8;
    std::vector<int> classes_filter;
    std::vector<AnalyzerCfg> analyzers;
};

struct PrivacyBlurCfg {
    bool enabled = false;
    std::vector<int> classes;
    int max_regions = 4;
    std::string backend = "coverex";
};

struct ParkingOutputCfg {
    std::string site_id = "default";
    std::string camera_id;
    std::string entrance_id;
    std::string in_direction = "forward";
    int capacity = 0;
    int initial_occupancy = 0;
    std::vector<std::string> count_directions = {"in", "out"};
    std::string state_file;
    bool publish_on_change = true;
    double heartbeat_s = 60.0;
    double unknown_after_s = 10.0;
};

struct OutputCfg {
    OutputProfile profile = OutputProfile::VbDefault;
    std::string profile_name = "vb_default";
    double publish_hz = 1.0;
    std::string topic_template;
    int preview_port = 8099;
    std::string preview_bind_host = "127.0.0.1";
    std::string preview_advertise_host;
    std::string preview_cors_origin;   // empty = omit CORS header unless explicitly configured
    size_t snapshot_max_kb = 200;
    bool control_commands_set = false;
    std::vector<std::string> control_commands;
    ParkingOutputCfg parking;
};

struct AppSectionCfg {
    std::string name = "vision-edge";
    std::string module;
    std::map<int, std::string> labels;
    PrivacyBlurCfg privacy_blur;
    OutputCfg output;
};

struct MediaCfg {
    int stream_width = 1280;
    int stream_height = 720;
    int stream_fps = 15;
    std::string stream_mode = "both";
    int rtsp_port = 8554;
    std::string rtsp_session_prefix = "live";
    std::string rtsp_user;
    std::string rtsp_pass;
    bool enable_debug = true;
    int debug_port = 8001;
    bool enable_preview = true;
    bool allow_unauth_rtsp = false;
    bool verbose = false;
};

struct AppConfig {
    std::string schema = "vb.config/1";
    std::string device_id;
    BackendConfig backend;
    TrackerCfg tracker;
    MqttCfg mqtt;
    StreamCfg stream;
    AppSectionCfg app;
    MediaCfg media;
};

struct CliOptions {
    std::string config_path = "/userdata/local/apps/vision-edge.config.json";
    bool has_model = false;
    std::string model_path;
    bool has_mqtt_host = false;
    std::string mqtt_host;
    bool has_mqtt_port = false;
    int mqtt_port = 1883;
    bool has_mqtt_topic = false;
    std::string mqtt_topic;
    bool has_stream_mode = false;
    std::string stream_mode;
    bool has_stream_fps = false;
    int stream_fps = 15;
    bool has_preview_port = false;
    int preview_port = 8099;
    bool has_debug_port = false;
    int debug_port = 8001;
    bool disable_mqtt = false;
    bool disable_debug = false;
    bool disable_preview = false;
    bool allow_unauth_rtsp = false;
    bool verbose = false;
    bool show_help = false;
};

struct TensorShape4 {
    int size = 0;
    int dims[4] = {0, 0, 0, 0};
};

const char* output_profile_name(OutputProfile p);
bool is_reserved_profile(const std::string& name);
bool is_safe_mqtt_segment(const std::string& s);
bool is_safe_mqtt_topic(const std::string& topic);
bool is_valid_hex_sha256(const std::string& s);
std::string to_lower_ascii(std::string s);
std::string expand_topic_template(const std::string& tpl, const std::string& device_id,
                                  const std::string& stream_id);

bool parse_config_json(const std::string& json_text, AppConfig& out, std::string& err);
bool check_decoder_contract(const BackendConfig& cfg, const std::string& model_name,
                            int model_num_classes, int model_reg_max,
                            const std::vector<int>& model_strides, std::string& err);
bool validate_yolo_head_shapes(const std::string& model_name, int input_w, int input_h,
                               const std::vector<TensorShape4>& out_shapes,
                               int& num_classes_out, int& reg_max_out,
                               std::vector<int>& strides_out, std::string& err);
bool load_mqtt_secret(AppConfig& cfg, std::string& err);
bool load_config_file(const std::string& path, AppConfig& out, std::string& err);
bool apply_cli_overrides(const CliOptions& cli, AppConfig& cfg, std::string& err);
bool parse_cli_args(int argc, char** argv, CliOptions& out, std::string& err);

bool compute_buffer_sha256(const void* data, size_t len, std::string& hex_out, std::string& err);
bool compute_file_sha256(const std::string& path, std::string& hex_out, std::string& err);
bool load_and_verify_model(AppConfig& cfg, std::vector<uint8_t>& bytes_out, std::string& err);

}  // namespace vision_edge

#include "config.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <getopt.h>
#include <limits>
#include <sstream>

#include <openssl/evp.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vision_edge {
namespace {

constexpr size_t kMaxModelBytes = 64u * 1024u * 1024u;

bool parse_strict_int(const char* s, int& out) {
    if (!s || *s == '\0') return false;
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' ||
        v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

}  // namespace

const char* output_profile_name(OutputProfile p) {
    switch (p) {
        case OutputProfile::VbDefault: return "vb_default";
        case OutputProfile::FireSmokeV1: return "fire_smoke_v1";
        case OutputProfile::EskHubV1: return "esk_hub_v1";
        case OutputProfile::EskDeviceV1: return "esk_device_v1";
        case OutputProfile::ParkingCountingV1: return "parking_counting_v1";
        case OutputProfile::ParkingSlotsV1: return "parking_slots_v1";
    }
    return "unknown";
}

bool is_reserved_profile(const std::string&) { return false; }

bool is_safe_mqtt_segment(const std::string& s) {
    if (s.empty() || s.size() > 128) return false;
    for (unsigned char c : s) {
        if (c <= 0x20 || c == 0x7f || c == '/' || c == '+' || c == '#') return false;
    }
    return true;
}

bool is_safe_mqtt_topic(const std::string& topic) {
    if (topic.empty() || topic.size() > 256 || topic.front() == '/' || topic.back() == '/') return false;
    size_t start = 0;
    while (start < topic.size()) {
        size_t slash = topic.find('/', start);
        size_t len = (slash == std::string::npos) ? topic.size() - start : slash - start;
        if (!is_safe_mqtt_segment(topic.substr(start, len))) return false;
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    return true;
}

std::string expand_topic_template(const std::string& tpl, const std::string& device_id,
                                  const std::string& stream_id) {
    std::string out = tpl;
    for (const auto& pair : {std::pair<std::string, std::string>{"{device_id}", device_id},
                             std::pair<std::string, std::string>{"{stream_id}", stream_id}}) {
        size_t pos = 0;
        while ((pos = out.find(pair.first, pos)) != std::string::npos) {
            out.replace(pos, pair.first.size(), pair.second);
            pos += pair.second.size();
        }
    }
    return out;
}

std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool is_valid_hex_sha256(const std::string& s) {
    if (s.size() != 64) return false;
    for (unsigned char c : s) if (!std::isxdigit(c)) return false;
    return true;
}

bool load_config_file(const std::string& path, AppConfig& out, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "failed to open config file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return parse_config_json(ss.str(), out, err);
}

bool parse_cli_args(int argc, char** argv, CliOptions& out, std::string& err) {
    static struct option long_opts[] = {
        {"config",       required_argument, 0, 'C'},
        {"model",        required_argument, 0, 'm'},
        {"mqtt-host",    required_argument, 0, 1},
        {"mqtt-port",    required_argument, 0, 2},
        {"mqtt-topic",   required_argument, 0, 3},
        {"stream-mode",  required_argument, 0, 4},
        {"stream-fps",   required_argument, 0, 5},
        {"preview-port", required_argument, 0, 6},
        {"debug-port",   required_argument, 0, 7},
        {"no-mqtt",      no_argument,       0, 8},
        {"no-debug",     no_argument,       0, 9},
        {"no-preview",       no_argument,       0, 10},
        {"allow-unauth-rtsp", no_argument,      0, 11},
        {"verbose",          no_argument,       0, 'v'},
        {"help",         no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };
    optind = 1;
    int opt = 0;
    while ((opt = getopt_long(argc, argv, "C:m:vh", long_opts, nullptr)) != -1) {
        switch (opt) {
            case 'C': out.config_path = optarg; break;
            case 'm': out.has_model = true; out.model_path = optarg; break;
            case 1: out.has_mqtt_host = true; out.mqtt_host = optarg; break;
            case 2:
                out.has_mqtt_port = true;
                if (!parse_strict_int(optarg, out.mqtt_port)) {
                    err = "--mqtt-port: invalid integer";
                    return false;
                }
                break;
            case 3: out.has_mqtt_topic = true; out.mqtt_topic = optarg; break;
            case 4: out.has_stream_mode = true; out.stream_mode = optarg; break;
            case 5:
                out.has_stream_fps = true;
                if (!parse_strict_int(optarg, out.stream_fps)) {
                    err = "--stream-fps: invalid integer";
                    return false;
                }
                break;
            case 6:
                out.has_preview_port = true;
                if (!parse_strict_int(optarg, out.preview_port)) {
                    err = "--preview-port: invalid integer";
                    return false;
                }
                break;
            case 7:
                out.has_debug_port = true;
                if (!parse_strict_int(optarg, out.debug_port)) {
                    err = "--debug-port: invalid integer";
                    return false;
                }
                break;
            case 8: out.disable_mqtt = true; break;
            case 9: out.disable_debug = true; break;
            case 10: out.disable_preview = true; break;
            case 11: out.allow_unauth_rtsp = true; break;
            case 'v': out.verbose = true; break;
            case 'h': out.show_help = true; return true;
            default: err = "invalid command-line argument"; return false;
        }
    }
    if (optind < argc) {
        err = std::string("unexpected positional argument: ") + argv[optind];
        return false;
    }
    return true;
}

bool apply_cli_overrides(const CliOptions& cli, AppConfig& cfg, std::string& err) {
    if (cli.has_model) {
        if (cli.model_path.empty()) { err = "--model must be non-empty"; return false; }
        cfg.backend.model_path = cli.model_path;
    }
    if (cli.has_mqtt_host) cfg.mqtt.host = cli.mqtt_host;
    if (cli.has_mqtt_port) {
        if (cli.mqtt_port < 1 || cli.mqtt_port > 65535) { err = "--mqtt-port out of range"; return false; }
        cfg.mqtt.port = cli.mqtt_port;
    }
    if (cli.has_mqtt_topic) {
        std::string t = cli.mqtt_topic;
        while (t.size() > 1 && t.back() == '/') t.pop_back();
        if (!is_safe_mqtt_topic(t)) {
            err = "--mqtt-topic: invalid MQTT topic";
            return false;
        }
        cfg.mqtt.topic_root = t;
    }
    if (cli.disable_mqtt) cfg.mqtt.enabled = false;
    if (!cfg.mqtt.enabled &&
        (cfg.app.output.profile == OutputProfile::ParkingCountingV1 ||
         cfg.app.output.profile == OutputProfile::ParkingSlotsV1)) {
        err = "parking profiles require MQTT enabled (--no-mqtt is not supported)";
        return false;
    }
    if (cli.has_stream_mode) {
        if (cli.stream_mode != "none" && cli.stream_mode != "ws" &&
            cli.stream_mode != "rtsp" && cli.stream_mode != "both") {
            err = "--stream-mode must be none|ws|rtsp|both";
            return false;
        }
        cfg.media.stream_mode = cli.stream_mode;
    }
    if (cli.has_stream_fps) {
        if (cli.stream_fps < 1 || cli.stream_fps > 30) { err = "--stream-fps out of range [1, 30]"; return false; }
        cfg.media.stream_fps = cli.stream_fps;
    }
    if (cli.has_preview_port) {
        if (cli.preview_port < 0 || cli.preview_port > 65535) { err = "--preview-port out of range"; return false; }
        cfg.app.output.preview_port = cli.preview_port;
    }
    if (cli.has_debug_port) {
        if (cli.debug_port < 1 || cli.debug_port > 65535) { err = "--debug-port out of range"; return false; }
        cfg.media.debug_port = cli.debug_port;
    }
    if (cli.disable_debug) cfg.media.enable_debug = false;
    if (cli.disable_preview) cfg.media.enable_preview = false;
    if (cli.allow_unauth_rtsp) cfg.media.allow_unauth_rtsp = true;
    if (cli.verbose) cfg.media.verbose = true;
    if (cfg.mqtt.enabled && cfg.mqtt.host.empty()) {
        err = "mqtt.host must be non-empty when mqtt is enabled";
        return false;
    }
    return true;
}

bool compute_buffer_sha256(const void* data, size_t len, std::string& hex_out, std::string& err) {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) { err = "EVP_MD_CTX_new failed"; return false; }
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int dlen = 0;
    const bool ok = EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
                    (len == 0 || EVP_DigestUpdate(ctx, data, len) == 1) &&
                    EVP_DigestFinal_ex(ctx, digest, &dlen) == 1;
    EVP_MD_CTX_free(ctx);
    if (!ok) { err = "SHA-256 digest failed"; return false; }
    static const char kHex[] = "0123456789abcdef";
    hex_out.resize(dlen * 2);
    for (unsigned int i = 0; i < dlen; ++i) {
        hex_out[i * 2] = kHex[(digest[i] >> 4) & 0xf];
        hex_out[i * 2 + 1] = kHex[digest[i] & 0xf];
    }
    return true;
}

bool compute_file_sha256(const std::string& path, std::string& hex_out, std::string& err) {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        err = "model file missing or not a regular file: " + path;
        return false;
    }
    if (st.st_size < 0 || static_cast<size_t>(st.st_size) > kMaxModelBytes) {
        err = "model file size exceeds safety limit: " + path;
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) { err = "failed to open model file: " + path; return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
    if (!buf.empty()) ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ifs) { err = "failed to read model file: " + path; return false; }
    return compute_buffer_sha256(buf.data(), buf.size(), hex_out, err);
}

bool load_and_verify_model(AppConfig& cfg, std::vector<uint8_t>& bytes_out, std::string& err) {
    bytes_out.clear();
    if (!is_valid_hex_sha256(cfg.backend.model_sha256)) {
        err = "model_sha256 is required (64 lowercase hex chars)";
        return false;
    }
    struct stat st{};
    if (stat(cfg.backend.model_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        err = "model file missing or not a regular file: " + cfg.backend.model_path;
        return false;
    }
    if (st.st_size <= 0 || static_cast<size_t>(st.st_size) > kMaxModelBytes) {
        err = "model file empty or exceeds 64 MiB limit: " + cfg.backend.model_path;
        return false;
    }
    std::ifstream ifs(cfg.backend.model_path, std::ios::binary);
    if (!ifs.is_open()) { err = "failed to open model file: " + cfg.backend.model_path; return false; }
    bytes_out.resize(static_cast<size_t>(st.st_size));
    ifs.read(reinterpret_cast<char*>(bytes_out.data()), static_cast<std::streamsize>(bytes_out.size()));
    if (!ifs) {
        bytes_out.clear();
        err = "failed to read model bytes: " + cfg.backend.model_path;
        return false;
    }
    std::string actual;
    if (!compute_buffer_sha256(bytes_out.data(), bytes_out.size(), actual, err)) {
        bytes_out.clear();
        return false;
    }
    if (actual != cfg.backend.model_sha256) {
        bytes_out.clear();
        err = "model_sha256 mismatch for " + cfg.backend.model_path +
              ": expected " + cfg.backend.model_sha256 + ", got " + actual;
        return false;
    }
    cfg.backend.resolved_model_sha256 = actual;
    return true;
}

bool check_decoder_contract(const BackendConfig& cfg, const std::string& model_name,
                            int model_num_classes, int model_reg_max,
                            const std::vector<int>& model_strides, std::string& err) {
    const std::string m = to_lower_ascii(model_name);
    const std::string& d = cfg.decoder_type;
    const bool fam_ok = (d == "auto") || (d == "yolov8_dfl" && (m == "yolov8" || m == "yolo11")) ||
                        (d == m);
    if (!fam_ok) {
        err = "backend.decoder.type '" + d + "' incompatible with loaded model '" + model_name + "'";
        return false;
    }
    if (cfg.has_num_classes && model_num_classes != cfg.num_classes) {
        err = "backend.decoder.num_classes mismatch: declared " + std::to_string(cfg.num_classes) +
              ", model has " + std::to_string(model_num_classes);
        return false;
    }
    if (cfg.has_reg_max && model_reg_max != cfg.reg_max) {
        err = "backend.decoder.reg_max mismatch: declared " + std::to_string(cfg.reg_max) +
              ", model has " + std::to_string(model_reg_max);
        return false;
    }
    if (!cfg.decoder_strides.empty() && model_strides != cfg.decoder_strides) {
        err = "backend.decoder.strides mismatch against loaded model output grids";
        return false;
    }
    return true;
}

bool validate_yolo_head_shapes(const std::string& model_name, int input_w, int input_h,
                               const std::vector<TensorShape4>& out_shapes,
                               int& num_classes_out, int& reg_max_out,
                               std::vector<int>& strides_out, std::string& err) {
    num_classes_out = 0; reg_max_out = 0; strides_out.clear();
    const std::string m = to_lower_ascii(model_name);
    if (m != "yolo11" && m != "yolov8" && m != "yolo26") return true;
    if (out_shapes.size() < 6 || input_w <= 0 || input_h <= 0) {
        err = model_name + ": expected at least 6 output tensors and positive input dimensions";
        return false;
    }
    int b_idx[3] = {0, 2, 4}, c_idx[3] = {1, 3, 5};
    if (m == "yolov8") {
        b_idx[0] = 0; b_idx[1] = 1; b_idx[2] = 2; c_idx[0] = 3; c_idx[1] = 4; c_idx[2] = 5;
    } else if (m == "yolo26") {
        const auto& o1 = out_shapes[1]; const auto& o3 = out_shapes[3];
        if (o1.size != 4 || o3.size != 4) { err = "yolo26: output rank must be 4"; return false; }
        if (o1.dims[1] == 4 && o3.dims[1] == 4) {
            err = "yolo26: ambiguous 4-channel layout unsupported by pinned SSCMA decoder";
            return false;
        }
        if (o1.dims[1] == 4) {
            b_idx[0] = 0; b_idx[1] = 1; b_idx[2] = 2; c_idx[0] = 3; c_idx[1] = 4; c_idx[2] = 5;
        }
    }
    int exp_box_ch = 0, exp_cls_ch = 0;
    static const int kExpStrides[3] = {8, 16, 32};
    for (int i = 0; i < 3; ++i) {
        const auto& bs = out_shapes[static_cast<size_t>(b_idx[i])];
        const auto& cs = out_shapes[static_cast<size_t>(c_idx[i])];
        if (bs.size != 4 || cs.size != 4 || bs.dims[0] != 1 || cs.dims[0] != 1) {
            err = model_name + ": head tensors must be NCHW with batch=1";
            return false;
        }
        if (bs.dims[1] != 64 && !(m == "yolo26" && bs.dims[1] == 4)) {
            err = model_name + ": unexpected box channels " + std::to_string(bs.dims[1]);
            return false;
        }
        if (cs.dims[1] <= 0) { err = model_name + ": non-positive class count"; return false; }
        if (i == 0) { exp_box_ch = bs.dims[1]; exp_cls_ch = cs.dims[1]; }
        else if (bs.dims[1] != exp_box_ch || cs.dims[1] != exp_cls_ch) {
            err = model_name + ": inconsistent box/class channels across pyramid heads";
            return false;
        }
        const int gw = input_w / kExpStrides[i], gh = input_h / kExpStrides[i];
        if (bs.dims[2] != gh || bs.dims[3] != gw || cs.dims[2] != gh || cs.dims[3] != gw) {
            err = model_name + ": output grid mismatch at stride " + std::to_string(kExpStrides[i]);
            return false;
        }
        strides_out.push_back(kExpStrides[i]);
    }
    reg_max_out = (exp_box_ch == 4) ? 1 : (exp_box_ch / 4);
    num_classes_out = exp_cls_ch;
    return true;
}

bool load_mqtt_secret(AppConfig& cfg, std::string& err) {
    if (!cfg.mqtt.password_file.empty()) {
        const int fd = open(cfg.mqtt.password_file.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) {
            err = "failed to open mqtt.password_file safely";
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            close(fd);
            err = "mqtt.password_file is not a regular file";
            return false;
        }
        if ((st.st_mode & 0077) != 0) {
            close(fd);
            err = "mqtt.password_file permissions too open (must not allow group/other access)";
            return false;
        }
        if (st.st_size <= 0 || st.st_size > 4096) {
            close(fd);
            err = "mqtt.password_file empty or exceeds 4096 bytes";
            return false;
        }
        std::string pw(static_cast<size_t>(st.st_size), '\0');
        size_t off = 0;
        while (off < pw.size()) {
            const ssize_t n = read(fd, pw.data() + off, pw.size() - off);
            if (n <= 0) {
                close(fd);
                err = "failed to read mqtt.password_file";
                return false;
            }
            off += static_cast<size_t>(n);
        }
        close(fd);
        const size_t nl = pw.find_first_of("\r\n");
        if (nl != std::string::npos) pw.resize(nl);
        if (pw.empty()) {
            err = "mqtt.password_file contains empty password";
            return false;
        }
        cfg.mqtt.password = std::move(pw);
        return true;
    }
    if (const char* env_pw = std::getenv("VE_MQTT_PASSWORD")) {
        cfg.mqtt.password = env_pw;
    }
    return true;
}

}  // namespace vision_edge

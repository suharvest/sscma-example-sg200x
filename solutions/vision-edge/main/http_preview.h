#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace vision_edge {

// Crop centered letterbox padding to match src_w:src_h and encode RGB888 to JPEG <= max_bytes.
bool encode_jpeg_cropped_capped(const uint8_t* rgb888, int width, int height,
                                int src_w, int src_h, size_t max_bytes,
                                std::vector<uint8_t>& out_jpeg);

class HttpPreview {
public:
    using HealthFn = std::function<std::string()>;

    HttpPreview() = default;
    ~HttpPreview();

    HttpPreview(const HttpPreview&) = delete;
    HttpPreview& operator=(const HttpPreview&) = delete;

    bool start(const std::string& bind_host, int port, std::string stream_id,
               size_t max_bytes, std::string cors_origin, HealthFn health_fn);
    void stop();

    void update_snapshot(std::vector<uint8_t> jpeg);
    void clear_snapshot();
    bool get_snapshot(std::vector<uint8_t>& out, uint64_t max_age_ms = 10000) const;

    void arm_snapshot(uint64_t duration_ms = 5000);
    bool snapshot_armed() const;

    int port() const noexcept { return port_; }

private:
    void serve_loop();
    void handle_client(int fd);
    void send_http(int fd, int status, const char* reason, const char* content_type,
                   const void* body, size_t len) const;

    int port_ = 0;
    int listen_fd_ = -1;
    int wake_fds_[2] = {-1, -1};
    std::string stream_id_;
    std::string cors_origin_;
    size_t max_bytes_ = 200 * 1024;
    HealthFn health_fn_;

    std::atomic<bool> running_{false};
    std::atomic<uint64_t> armed_until_ms_{0};
    std::thread thread_;

    mutable std::mutex snap_mu_;
    std::vector<uint8_t> latest_jpeg_;
    uint64_t snap_ts_ms_ = 0;
};

}  // namespace vision_edge

#include "http_preview.h"

#include <arpa/inet.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#ifdef VISION_EDGE_WITH_OPENCV
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#endif

namespace vision_edge {
namespace {

uint64_t steady_ms() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

bool send_all(int fd, int wake_fd, const void* data, size_t len, uint64_t deadline_ms) {
    const char* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
        const uint64_t now = steady_ms();
        if (now >= deadline_ms) return false;
        pollfd pfds[2] = {{fd, POLLOUT, 0}, {wake_fd, POLLIN, 0}};
        const int nfds = (wake_fd >= 0) ? 2 : 1;
        int rc = poll(pfds, nfds, static_cast<int>(deadline_ms - now));
        if (rc <= 0 || (nfds == 2 && (pfds[1].revents & POLLIN))) return false;
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool recv_request_line(int fd, int wake_fd, std::string& out) {
    out.clear();
    out.reserve(512);
    const uint64_t deadline = steady_ms() + 1000;
    char buf[512];
    while (out.size() < 4096) {
        const uint64_t now = steady_ms();
        if (now >= deadline) return false;
        pollfd pfds[2] = {{fd, POLLIN, 0}, {wake_fd, POLLIN, 0}};
        const int nfds = (wake_fd >= 0) ? 2 : 1;
        if (poll(pfds, nfds, static_cast<int>(deadline - now)) <= 0) return false;
        if (nfds == 2 && (pfds[1].revents & POLLIN)) return false;
        ssize_t n = recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
        if (n <= 0) return false;
        out.append(buf, static_cast<size_t>(n));
        if (out.find("\r\n") != std::string::npos) return true;
    }
    return false;
}

}  // namespace

bool encode_jpeg_cropped_capped(const uint8_t* rgb888, int width, int height,
                                int src_w, int src_h, size_t max_bytes,
                                std::vector<uint8_t>& out_jpeg) {
    out_jpeg.clear();
#ifdef VISION_EDGE_WITH_OPENCV
    if (!rgb888 || width <= 0 || height <= 0 || src_w <= 0 || src_h <= 0 || max_bytes < 1024) {
        return false;
    }
    cv::Mat rgb(height, width, CV_8UC3, const_cast<uint8_t*>(rgb888));
    // Remove centered letterbox bars so JPEG coordinate space matches frame_norm (src_w:src_h).
    const double s = std::min(static_cast<double>(width) / src_w,
                              static_cast<double>(height) / src_h);
    const int content_w = std::max(1, std::min(width, static_cast<int>(std::lround(src_w * s))));
    const int content_h = std::max(1, std::min(height, static_cast<int>(std::lround(src_h * s))));
    const int pad_x = (width - content_w) / 2;
    const int pad_y = (height - content_h) / 2;
    cv::Mat roi = rgb(cv::Rect(pad_x, pad_y, content_w, content_h));
    cv::Mat bgr;
    cv::cvtColor(roi, bgr, cv::COLOR_RGB2BGR);

    static const double kScales[] = {1.0, 0.75, 0.5};
    static const int kQualities[] = {85, 70, 55, 40, 28};
    std::vector<int> params(2);
    params[0] = cv::IMWRITE_JPEG_QUALITY;
    for (double scale : kScales) {
        cv::Mat cur = bgr;
        if (scale < 0.999) {
            int nw = std::max(64, static_cast<int>(bgr.cols * scale));
            int nh = std::max(64, static_cast<int>(bgr.rows * scale));
            cv::resize(bgr, cur, cv::Size(nw, nh), 0, 0, cv::INTER_AREA);
        }
        for (int q : kQualities) {
            params[1] = q;
            std::vector<uint8_t> buf;
            if (cv::imencode(".jpg", cur, buf, params) &&
                buf.size() >= 2 && buf[0] == 0xFF && buf[1] == 0xD8 &&
                buf.size() <= max_bytes) {
                out_jpeg.swap(buf);
                return true;
            }
        }
    }
    return false;
#else
    (void)rgb888; (void)width; (void)height; (void)src_w; (void)src_h; (void)max_bytes;
    return false;
#endif
}

HttpPreview::~HttpPreview() { stop(); }

bool HttpPreview::start(const std::string& bind_host, int port, std::string stream_id,
                        size_t max_bytes, std::string cors_origin, HealthFn health_fn) {
    if (port < 0 || running_.load()) return false;
    for (unsigned char ch : cors_origin) {
        if (ch <= 0x1f || ch == 0x7f) return false;
    }
    stream_id_ = std::move(stream_id);
    cors_origin_ = std::move(cors_origin);
    max_bytes_ = max_bytes;
    health_fn_ = std::move(health_fn);
    in_addr ip{};
    const std::string host = bind_host.empty() ? "127.0.0.1" : bind_host;
    if (inet_pton(AF_INET, host.c_str(), &ip) != 1) return false;

    if (pipe(wake_fds_) != 0) return false;
    fcntl(wake_fds_[0], F_SETFL, O_NONBLOCK);
    fcntl(wake_fds_[1], F_SETFL, O_NONBLOCK);

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        close(wake_fds_[0]); close(wake_fds_[1]); wake_fds_[0] = wake_fds_[1] = -1;
        return false;
    }
    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr = ip;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        close(fd);
        close(wake_fds_[0]); close(wake_fds_[1]); wake_fds_[0] = wake_fds_[1] = -1;
        return false;
    }
    socklen_t alen = sizeof(addr);
    port_ = (getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0)
                ? ntohs(addr.sin_port) : port;
    listen_fd_ = fd;
    running_.store(true);
    thread_ = std::thread(&HttpPreview::serve_loop, this);
    return true;
}

void HttpPreview::stop() {
    if (!running_.exchange(false)) return;
    if (wake_fds_[1] >= 0) {
        char b = 1;
        ssize_t wr = write(wake_fds_[1], &b, 1);
        (void)wr;
    }
    if (thread_.joinable()) thread_.join();
    if (listen_fd_ >= 0) { close(listen_fd_); listen_fd_ = -1; }
    if (wake_fds_[0] >= 0) { close(wake_fds_[0]); wake_fds_[0] = -1; }
    if (wake_fds_[1] >= 0) { close(wake_fds_[1]); wake_fds_[1] = -1; }
}

void HttpPreview::update_snapshot(std::vector<uint8_t> jpeg) {
    if (jpeg.size() > max_bytes_) return;
    std::lock_guard<std::mutex> lk(snap_mu_);
    latest_jpeg_.swap(jpeg);
    snap_ts_ms_ = steady_ms();
}

void HttpPreview::clear_snapshot() {
    std::lock_guard<std::mutex> lk(snap_mu_);
    latest_jpeg_.clear();
    snap_ts_ms_ = 0;
}

bool HttpPreview::get_snapshot(std::vector<uint8_t>& out, uint64_t max_age_ms) const {
    std::lock_guard<std::mutex> lk(snap_mu_);
    if (latest_jpeg_.empty() || (max_age_ms > 0 && steady_ms() - snap_ts_ms_ > max_age_ms)) {
        return false;
    }
    out = latest_jpeg_;
    return true;
}

void HttpPreview::arm_snapshot(uint64_t duration_ms) {
    const uint64_t target = steady_ms() + duration_ms;
    uint64_t prev = armed_until_ms_.load(std::memory_order_relaxed);
    while (prev < target &&
           !armed_until_ms_.compare_exchange_weak(prev, target, std::memory_order_relaxed)) {}
}

bool HttpPreview::snapshot_armed() const {
    return steady_ms() <= armed_until_ms_.load(std::memory_order_relaxed);
}

void HttpPreview::serve_loop() {
    while (running_.load()) {
        pollfd pfds[2] = {{listen_fd_, POLLIN, 0}, {wake_fds_[0], POLLIN, 0}};
        int rc = poll(pfds, 2, 200);
        if (rc <= 0 || !running_.load()) continue;
        if (pfds[1].revents & POLLIN) break;
        if (!(pfds[0].revents & POLLIN)) continue;
        int cfd = accept(listen_fd_, nullptr, nullptr);
        if (cfd < 0) continue;
        timeval tv{1, 0};
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        handle_client(cfd);
        close(cfd);
    }
}

void HttpPreview::handle_client(int fd) {
    std::string req;
    if (!recv_request_line(fd, wake_fds_[0], req)) {
        send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"bad request\"}", 23);
        return;
    }
    char method[16] = {};
    char raw_path[256] = {};
    if (sscanf(req.c_str(), "%15s %255s", method, raw_path) != 2) {
        send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"bad request\"}", 23);
        return;
    }
    std::string path(raw_path);
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    if (std::strcmp(method, "OPTIONS") == 0) {
        send_http(fd, 204, "No Content", "text/plain", "", 0);
        return;
    }
    if (std::strcmp(method, "GET") != 0) {
        send_http(fd, 405, "Method Not Allowed", "application/json", "{\"error\":\"method\"}", 18);
        return;
    }
    if (path == "/healthz") {
        std::string body = health_fn_ ? health_fn_() : "{\"status\":\"ok\"}";
        send_http(fd, 200, "OK", "application/json", body.data(), body.size());
        return;
    }
    const std::string preview_path = "/preview/" + stream_id_ + ".jpg";
    if (path == "/snapshot.jpg" || path == preview_path) {
        arm_snapshot(10000);
        std::vector<uint8_t> jpg;
        if (!get_snapshot(jpg, 10000)) {
            static const char kRetry[] = "{\"error\":\"snapshot warming up\"}";
            send_http(fd, 503, "Service Unavailable", "application/json", kRetry, sizeof(kRetry) - 1);
            return;
        }
        send_http(fd, 200, "OK", "image/jpeg", jpg.data(), jpg.size());
        return;
    }
    static const char kNotFound[] = "{\"error\":\"not found\"}";
    send_http(fd, 404, "Not Found", "application/json", kNotFound, sizeof(kNotFound) - 1);
}

void HttpPreview::send_http(int fd, int status, const char* reason, const char* content_type,
                            const void* body, size_t len) const {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << len << "\r\n"
        << "Cache-Control: no-store\r\n"
        << "Connection: close\r\n";
    if (!cors_origin_.empty()) {
        hdr << "Access-Control-Allow-Origin: " << cors_origin_ << "\r\n"
            << "Access-Control-Allow-Methods: GET, OPTIONS\r\n"
            << "Access-Control-Allow-Headers: Content-Type\r\n";
    }
    if (status == 503) hdr << "Retry-After: 1\r\n";
    hdr << "\r\n";
    const std::string h = hdr.str();
    const uint64_t deadline = steady_ms() + 2000;
    if (!send_all(fd, wake_fds_[0], h.data(), h.size(), deadline)) return;
    if (len > 0) send_all(fd, wake_fds_[0], body, len, deadline);
}

}  // namespace vision_edge

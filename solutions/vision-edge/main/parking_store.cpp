#include "parking_profiles.h"

#include <array>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <limits>
#include <random>
#include <sys/stat.h>
#include <unistd.h>

#include "vb/json.h"

namespace vision_edge {
namespace {

using vb::Json;

constexpr uint64_t kMaxSafeValue = std::numeric_limits<uint64_t>::max() - 1024u;

bool is_leap_year(int y) {
    return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}

int days_in_month(int y, int m) {
    static const int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m == 2 && is_leap_year(y)) return 29;
    return (m >= 1 && m <= 12) ? kDays[m - 1] : 0;
}

bool write_all_fd(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = write(fd, data.data() + off, data.size() - off);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    struct stat st{};
    return fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) == data.size() && fsync(fd) == 0;
}

bool req_safe_u64(const Json& j, const char* key, uint64_t& out, std::string& err) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) {
        err = std::string("state file missing/invalid integer '") + key + "'";
        return false;
    }
    uint64_t val = 0;
    if (it->is_number_unsigned()) {
        val = it->get<uint64_t>();
    } else {
        const long long v = it->get<long long>();
        if (v < 0) { err = std::string("state file negative '") + key + "'"; return false; }
        val = static_cast<uint64_t>(v);
    }
    if (val > kMaxSafeValue) {
        err = std::string("state file '") + key + "' exceeds safe bound";
        return false;
    }
    out = val;
    return true;
}

}  // namespace

bool is_valid_parking_id(const std::string& s) {
    if (s.empty() || s.size() > 32) return false;
    for (unsigned char c : s) {
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-')) return false;
    }
    return true;
}

bool is_valid_day_key(const std::string& s) {
    if (s.size() != 10 || s[4] != '-' || s[7] != '-') return false;
    for (size_t i = 0; i < 10; ++i) {
        if (i != 4 && i != 7 && !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    const int y = (s[0] - '0') * 1000 + (s[1] - '0') * 100 + (s[2] - '0') * 10 + (s[3] - '0');
    const int m = (s[5] - '0') * 10 + (s[6] - '0');
    const int d = (s[8] - '0') * 10 + (s[9] - '0');
    return y >= 1970 && y <= 2100 && m >= 1 && m <= 12 && d >= 1 && d <= days_in_month(y, m);
}

bool split_state_dir_base(const std::string& path, std::string& dir, std::string& base) {
    if (path.empty() || path.back() == '/' || path.find('\0') != std::string::npos) return false;
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) { dir = "."; base = path; }
    else { dir = (slash == 0) ? "/" : path.substr(0, slash); base = path.substr(slash + 1); }
    return !base.empty() && base != "." && base != "..";
}

std::string make_uuid_v4() {
    std::array<uint8_t, 16> b{};
    std::random_device rd;
    for (size_t i = 0; i < b.size(); i += 4) {
        const uint32_t r = rd();
        b[i] = static_cast<uint8_t>(r & 0xff); b[i + 1] = static_cast<uint8_t>((r >> 8) & 0xff);
        b[i + 2] = static_cast<uint8_t>((r >> 16) & 0xff); b[i + 3] = static_cast<uint8_t>((r >> 24) & 0xff);
    }
    b[6] = static_cast<uint8_t>((b[6] & 0x0f) | 0x40);
    b[8] = static_cast<uint8_t>((b[8] & 0x3f) | 0x80);
    char buf[37];
    std::snprintf(buf, sizeof(buf),
                  "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                  b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                  b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    return std::string(buf);
}

std::string local_day_key(uint64_t wall_ms) {
    tzset();
    const time_t sec = static_cast<time_t>(wall_ms / 1000u);
    struct tm tm_buf{};
    localtime_r(&sec, &tm_buf);
    const int y = tm_buf.tm_year + 1900;
    if (y < 1970) return "1970-01-01";
    if (y > 2100) return "2100-12-31";
    char out[40];
    std::snprintf(out, sizeof(out), "%04d-%02d-%02d", y, tm_buf.tm_mon + 1, tm_buf.tm_mday);
    return std::string(out);
}

const char* coco_vehicle_label(int class_id, const AppConfig& cfg) {
    if (auto it = cfg.app.labels.find(class_id); it != cfg.app.labels.end()) {
        const auto& lbl = it->second;
        return (lbl == "car" || lbl == "motorcycle" || lbl == "bus" || lbl == "truck") ? lbl.c_str() : nullptr;
    }
    switch (class_id) {
        case 2: return "car";
        case 3: return "motorcycle";
        case 5: return "bus";
        case 7: return "truck";
        default: return nullptr;
    }
}

bool mark_replayed_json(std::string& payload) {
    try {
        Json j = Json::parse(payload);
        if (!j.is_object() || !j.contains("replayed")) return false;
        j["replayed"] = true;
        payload = j.dump();
        return true;
    } catch (...) {
        return false;
    }
}

void ParkingState::set_dir_sync_fn(ParkingDirSyncFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    dir_sync_fn_ = std::move(fn);
}

void ParkingState::set_rename_fn(ParkingRenameFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    rename_fn_ = std::move(fn);
}

void ParkingState::set_write_fn(ParkingWriteFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    write_fn_ = std::move(fn);
}

bool ParkingState::load_state_file(std::string& err) {
    std::string dir, base;
    if (!split_state_dir_base(cfg_.app.output.parking.state_file, dir, base)) {
        err = "invalid state_file path"; return false;
    }
    const int dir_fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) { err = "cannot open state_file directory: " + dir; return false; }
    const int fd = openat(dir_fd, base.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    const int open_err = errno;
    close(dir_fd);
    if (fd < 0) {
        if (open_err == ENOENT) return true;
        err = "cannot open state_file safely (errno=" + std::to_string(open_err) + ")";
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > 65536) {
        close(fd); err = "state_file is not a valid regular file within 64 KiB"; return false;
    }
    if (!cfg_.mqtt.password_file.empty()) {
        struct stat pst{};
        if (stat(cfg_.mqtt.password_file.c_str(), &pst) == 0 &&
            pst.st_dev == st.st_dev && pst.st_ino == st.st_ino) {
            close(fd); err = "state_file must not alias mqtt.password_file"; return false;
        }
    }
    std::string raw(static_cast<size_t>(st.st_size), '\0');
    size_t off = 0;
    while (off < raw.size()) {
        const ssize_t n = read(fd, raw.data() + off, raw.size() - off);
        if (n <= 0) { close(fd); err = "short read on state_file"; return false; }
        off += static_cast<size_t>(n);
    }
    close(fd);
    if (raw.find('\0') != std::string::npos) {
        err = "corrupt state_file: embedded NUL byte"; return false;
    }
    try {
        Json j = Json::parse(raw);
        if (!j.is_object()) { err = "state_file must be a JSON object"; return false; }
        auto pf = j.find("profile");
        if (pf == j.end() || !pf->is_string() || pf->get<std::string>() != cfg_.app.output.profile_name) {
            err = "state_file profile missing or mismatched"; return false;
        }
        auto sid = j.find("site_id");
        if (sid == j.end() || !sid->is_string() || sid->get<std::string>() != site_id_) {
            err = "state_file site_id missing or mismatched"; return false;
        }
        auto cid = j.find("camera_id");
        if (cid == j.end() || !cid->is_string() || cid->get<std::string>() != camera_id_) {
            err = "state_file camera_id missing or mismatched"; return false;
        }
        uint64_t saved_seq = 0;
        if (!req_safe_u64(j, "seq", saved_seq, err)) return false;
        seq_ = saved_seq;
        auto dk = j.find("day_key");
        if (dk == j.end() || !dk->is_string() || !is_valid_day_key(dk->get<std::string>())) {
            err = "state_file missing/invalid calendar day_key"; return false;
        }
        uint64_t occ = 0, ind = 0, outd = 0;
        if (!req_safe_u64(j, "occupancy", occ, err) || !req_safe_u64(j, "in_today", ind, err) ||
            !req_safe_u64(j, "out_today", outd, err)) return false;
        if (cfg_.app.output.profile == OutputProfile::ParkingCountingV1) {
            occupancy_ = occ;
            const std::string saved_day = dk->get<std::string>();
            if (saved_day > day_key_) day_key_ = saved_day;
            if (saved_day == day_key_) { in_today_ = ind; out_today_ = outd; }
        }
        return true;
    } catch (const std::exception&) { err = "corrupt state_file: invalid JSON"; return false; }
}

PersistStatus ParkingState::persist_locked(uint64_t seq, const std::string& day_key,
                                           uint64_t occ, uint64_t in_d, uint64_t out_d, std::string& err) const {
    if (seq > kMaxSafeValue || occ > kMaxSafeValue || in_d > kMaxSafeValue || out_d > kMaxSafeValue) {
        err = "parking counter/seq overflow limit reached";
        return PersistStatus::FailedPreRename;
    }
    std::string dir, base;
    if (!split_state_dir_base(cfg_.app.output.parking.state_file, dir, base)) {
        err = "invalid state_file path";
        return PersistStatus::FailedPreRename;
    }
    const int dir_fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) {
        err = "cannot open state dir: " + dir;
        return PersistStatus::FailedPreRename;
    }
    const std::string tmp = ".ve_pk_" + make_uuid_v4().substr(0, 12);
    const int fd = openat(dir_fd, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        close(dir_fd);
        err = "cannot create temp state file";
        return PersistStatus::FailedPreRename;
    }
    const std::string body = Json{{"profile", cfg_.app.output.profile_name}, {"site_id", site_id_}, {"camera_id", camera_id_},
                                  {"seq", seq}, {"day_key", day_key}, {"occupancy", occ},
                                  {"in_today", in_d}, {"out_today", out_d}}.dump() + "\n";
    const bool wok = write_fn_ ? write_fn_(fd, body) : write_all_fd(fd, body);
    const bool cok = (close(fd) == 0);
    if (!wok || !cok) {
        unlinkat(dir_fd, tmp.c_str(), 0);
        close(dir_fd);
        err = "durable atomic state save failed during write/close";
        return PersistStatus::FailedPreRename;
    }
    const int ren_rc = rename_fn_ ? rename_fn_(dir_fd, tmp.c_str(), base.c_str())
                                  : renameat(dir_fd, tmp.c_str(), dir_fd, base.c_str());
    if (ren_rc != 0) {
        unlinkat(dir_fd, tmp.c_str(), 0);
        close(dir_fd);
        err = "durable atomic state save failed before rename";
        return PersistStatus::FailedPreRename;
    }
    const int sync_rc = dir_sync_fn_ ? dir_sync_fn_(dir_fd) : fsync(dir_fd);
    const int dclose_rc = close(dir_fd);
    if (sync_rc != 0 || dclose_rc != 0) {
        err = "state directory fsync/close failed after rename";
        return PersistStatus::FailedPostRename;
    }
    return PersistStatus::Ok;
}

bool ParkingState::flush_dir_sync_locked(const ParkingPublishFn& pub, std::string& err) {
    if (!dir_sync_pending_) return true;
    std::string dir, base;
    if (!split_state_dir_base(cfg_.app.output.parking.state_file, dir, base)) {
        err = "invalid state_file path";
        degraded_.store(true, std::memory_order_relaxed);
        return false;
    }
    const int dir_fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) {
        err = "cannot reopen state dir for fsync";
        degraded_.store(true, std::memory_order_relaxed);
        return false;
    }
    const int sync_rc = dir_sync_fn_ ? dir_sync_fn_(dir_fd) : fsync(dir_fd);
    const int close_rc = close(dir_fd);
    if (sync_rc != 0 || close_rc != 0) {
        err = "retry state dir fsync/close failed";
        degraded_.store(true, std::memory_order_relaxed);
        return false;
    }
    dir_sync_pending_ = false;
    while (!pending_msgs_.empty()) {
        ParkingMqttMsg m = std::move(pending_msgs_.front());
        pending_msgs_.pop_front();
        if (pub) pub(m);
    }
    clear_degraded_if_clean_locked();
    return true;
}

}  // namespace vision_edge

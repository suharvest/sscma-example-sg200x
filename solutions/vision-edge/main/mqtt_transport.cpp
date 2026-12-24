#include "mqtt_profiles.h"
#include "parking_profiles.h"

#include <algorithm>

namespace vision_edge {
namespace {
size_t msg_bytes(const OutboundMqttMsg& m) { return m.topic.size() + m.payload.size(); }
}  // namespace

BoundedMqttQueue::BoundedMqttQueue(size_t capacity, size_t max_bytes)
    : cap_(std::max<size_t>(1, capacity)), max_bytes_(std::max<size_t>(1024, max_bytes)) {}

void BoundedMqttQueue::evict_oldest_locked() {
    if (q_.empty()) return;
    auto victim = q_.begin();
    // M25: prefer evicting non-retained or non-parking entries so status/crossings never displace latest retained parking state.
    for (auto it = q_.begin(); it != q_.end(); ++it) {
        if (!(it->retain && it->is_parking_event)) { victim = it; break; }
    }
    const uint64_t gid = victim->group_id;
    bytes_ -= msg_bytes(*victim);
    victim = q_.erase(victim);
    dropped_.fetch_add(1, std::memory_order_relaxed);
    while (gid != 0 && victim != q_.end() && victim->group_id == gid) {
        bytes_ -= msg_bytes(*victim);
        victim = q_.erase(victim);
        dropped_.fetch_add(1, std::memory_order_relaxed);
    }
}

bool BoundedMqttQueue::push(OutboundMqttMsg msg) {
    const size_t sz = msg_bytes(msg);
    if (sz > max_bytes_) { dropped_.fetch_add(1, std::memory_order_relaxed); return false; }
    bool kept_all = true;
    std::lock_guard<std::mutex> lk(mu_);
    while (!q_.empty() && (q_.size() >= cap_ || bytes_ + sz > max_bytes_)) {
        evict_oldest_locked();
        kept_all = false;
    }
    bytes_ += sz;
    q_.push_back(std::move(msg));
    return kept_all;
}

bool BoundedMqttQueue::push_group(std::vector<OutboundMqttMsg> msgs) {
    if (msgs.empty()) return true;
    size_t total = 0;
    for (const auto& m : msgs) total += msg_bytes(m);
    std::lock_guard<std::mutex> lk(mu_);
    if (msgs.size() > cap_ || total > max_bytes_) {
        dropped_.fetch_add(msgs.size(), std::memory_order_relaxed);
        return false;
    }
    bool kept_all = true;
    while (!q_.empty() && (q_.size() + msgs.size() > cap_ || bytes_ + total > max_bytes_)) {
        evict_oldest_locked();
        kept_all = false;
    }
    const uint64_t gid = next_group_++;
    for (auto& m : msgs) {
        m.group_id = gid;
        bytes_ += msg_bytes(m);
        q_.push_back(std::move(m));
    }
    return kept_all;
}

void BoundedMqttQueue::upsert_retained(OutboundMqttMsg msg) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = q_.begin(); it != q_.end();) {
        if (it->retain && it->topic == msg.topic) {
            bytes_ -= msg_bytes(*it);
            it = q_.erase(it);
        } else {
            ++it;
        }
    }
    const size_t sz = msg_bytes(msg);
    if (sz > max_bytes_) { dropped_.fetch_add(1, std::memory_order_relaxed); return; }
    while (!q_.empty() && (q_.size() >= cap_ || bytes_ + sz > max_bytes_)) evict_oldest_locked();
    bytes_ += sz;
    q_.push_back(std::move(msg));
}

void BoundedMqttQueue::drop_retained_for_topic(const std::string& topic) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = q_.begin(); it != q_.end();) {
        if (it->retain && it->topic == topic) {
            bytes_ -= msg_bytes(*it);
            it = q_.erase(it);
        } else {
            ++it;
        }
    }
}

bool BoundedMqttQueue::pop(OutboundMqttMsg& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.empty()) return false;
    out = std::move(q_.front());
    bytes_ -= msg_bytes(out);
    q_.pop_front();
    return true;
}

bool BoundedMqttQueue::pop_group(std::vector<OutboundMqttMsg>& out) {
    out.clear();
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.empty()) return false;
    const uint64_t gid = q_.front().group_id;
    do {
        OutboundMqttMsg m = std::move(q_.front());
        bytes_ -= msg_bytes(m);
        q_.pop_front();
        out.push_back(std::move(m));
    } while (!q_.empty() && gid != 0 && q_.front().group_id == gid);
    return true;
}

void BoundedMqttQueue::push_group_front_if_room(std::vector<OutboundMqttMsg> msgs) {
    if (msgs.empty()) return;
    size_t total = 0;
    for (const auto& m : msgs) total += msg_bytes(m);
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.size() + msgs.size() > cap_ || bytes_ + total > max_bytes_) {
        dropped_.fetch_add(msgs.size(), std::memory_order_relaxed);
        return;
    }
    for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
        bytes_ += msg_bytes(*it);
        q_.push_front(std::move(*it));
    }
}

void BoundedMqttQueue::push_front_if_room(OutboundMqttMsg msg) {
    const size_t sz = msg_bytes(msg);
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.size() < cap_ && bytes_ + sz <= max_bytes_) {
        bytes_ += sz;
        q_.push_front(std::move(msg));
    } else {
        dropped_.fetch_add(1, std::memory_order_relaxed);
    }
}

size_t BoundedMqttQueue::size() const { std::lock_guard<std::mutex> lk(mu_); return q_.size(); }
size_t BoundedMqttQueue::bytes() const { std::lock_guard<std::mutex> lk(mu_); return bytes_; }

bool submit_group_atomic(BoundedMqttQueue& queue, std::vector<OutboundMqttMsg> grp,
                         const std::function<bool(const OutboundMqttMsg&)>& send_fn,
                         bool requeue_front, size_t* sent_out) {
    if (grp.empty()) return true;
    size_t sent = 0;
    for (const auto& m : grp) {
        if (!send_fn(m)) {
            // Requeue the ENTIRE group (QoS 1 duplicates are deduped by event_id); mark parking offline provenance (N18).
            for (auto& g : grp) if (g.is_parking_event) g.offline_queued = true;
            if (requeue_front) queue.push_group_front_if_room(std::move(grp));
            else queue.push_group(std::move(grp));
            return false;
        }
        ++sent;
    }
    if (sent_out) *sent_out += sent;
    return true;
}

void OfflineAckTracker::begin_wait() {
    std::lock_guard<std::mutex> lk(mu_);
    waiting_ = true;
    offline_mid_ = -1;
    acked_ = false;
    early_acks_.clear();
}

void OfflineAckTracker::cancel_wait() {
    std::lock_guard<std::mutex> lk(mu_);
    waiting_ = false;
    offline_mid_ = -1;
    acked_ = false;
    early_acks_.clear();
}

void OfflineAckTracker::on_publish_ack(int mid) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!waiting_) return;
    if (offline_mid_ >= 0) {
        if (mid == offline_mid_) {
            acked_ = true;
            cv_.notify_all();
        }
        return;
    }
    if (early_acks_.size() >= 16) early_acks_.pop_front();
    early_acks_.push_back(mid);
}

void OfflineAckTracker::notify_disconnect() {
    {
        std::lock_guard<std::mutex> lk(mu_);
    }
    cv_.notify_all();
}

bool OfflineAckTracker::wait_for_mid(int mid, const std::atomic<bool>& connected,
                                     std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    offline_mid_ = mid;
    if (std::find(early_acks_.begin(), early_acks_.end(), mid) != early_acks_.end()) {
        acked_ = true;
    }
    early_acks_.clear();
    const bool ok = cv_.wait_for(lk, timeout, [&] { return acked_ || !connected.load(); }) && acked_;
    waiting_ = false;
    offline_mid_ = -1;
    return ok;
}

}  // namespace vision_edge

#ifdef VISION_EDGE_WITH_MOSQUITTO

#include <chrono>
#include <cstdio>
#include <mosquitto.h>

namespace vision_edge {

MqttTransport::MqttTransport(const AppConfig& cfg, std::string session_id)
    : cfg_(cfg),
      session_id_(std::move(session_id)),
      status_topic_(resolve_status_topic(cfg)),
      cmd_snapshot_topic_(cfg.mqtt.topic_root + "/cmd/snapshot"),
      cmd_control_topic_(cfg.mqtt.topic_root + "/cmd/control"),
      queue_(cfg.mqtt.queue_limit, cfg.mqtt.queue_max_bytes) {}

MqttTransport::~MqttTransport() { shutdown(); }

bool MqttTransport::start(StatusFn on_online_status, MessageFn on_cmd_msg) {
    if (!cfg_.mqtt.enabled) return true;
    on_online_status_ = std::move(on_online_status);
    on_cmd_msg_ = std::move(on_cmd_msg);
    stopping_.store(false);
    degraded_.store(false);

    mosquitto_lib_init();
    client_ = mosquitto_new(cfg_.mqtt.client_id.c_str(), true, this);
    if (!client_) { degraded_.store(true); mosquitto_lib_cleanup(); return false; }

    mosquitto_connect_callback_set(client_, on_connect_cb);
    mosquitto_disconnect_callback_set(client_, on_disconnect_cb);
    mosquitto_publish_callback_set(client_, on_publish_cb);
    mosquitto_message_callback_set(client_, on_message_cb);

    if (!cfg_.mqtt.username.empty()) {
        if (mosquitto_username_pw_set(client_, cfg_.mqtt.username.c_str(),
                                      cfg_.mqtt.password.empty() ? nullptr : cfg_.mqtt.password.c_str())
            != MOSQ_ERR_SUCCESS) {
            degraded_.store(true);
            mosquitto_destroy(client_); client_ = nullptr; mosquitto_lib_cleanup();
            return false;
        }
    }
    const uint64_t now_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    const std::string lwt = build_offline_status_payload(cfg_, session_id_, now_ms);
    if (mosquitto_will_set(client_, status_topic_.c_str(), static_cast<int>(lwt.size()),
                           lwt.data(), 1, true) != MOSQ_ERR_SUCCESS) {
        degraded_.store(true);
        mosquitto_destroy(client_); client_ = nullptr; mosquitto_lib_cleanup();
        return false;
    }
    mosquitto_reconnect_delay_set(client_, 1, 60, true);
    if (mosquitto_loop_start(client_) != MOSQ_ERR_SUCCESS) {
        degraded_.store(true);
        mosquitto_destroy(client_); client_ = nullptr; mosquitto_lib_cleanup();
        return false;
    }
    const int crc = mosquitto_connect_async(client_, cfg_.mqtt.host.c_str(), cfg_.mqtt.port,
                                            cfg_.mqtt.keepalive_s);
    if (crc != MOSQ_ERR_SUCCESS) {
        degraded_.store(true);
        const bool is_parking = (cfg_.app.output.profile == OutputProfile::ParkingCountingV1 ||
                                 cfg_.app.output.profile == OutputProfile::ParkingSlotsV1);
        if (is_parking && crc != MOSQ_ERR_ERRNO) {
            mosquitto_loop_stop(client_, true);
            mosquitto_destroy(client_); client_ = nullptr; mosquitto_lib_cleanup();
            return false;
        }
        fprintf(stderr, "W [vision-edge.mqtt] initial connect_async failed rc=%d (retrying)\n", crc);
    }
    started_.store(true);
    return true;
}

void MqttTransport::shutdown() {
    bool clean_offline_confirmed = false;
    {
        std::lock_guard<std::mutex> lc(lifecycle_mu_);
        stopping_.store(true);
        if (!started_.exchange(false) || !client_) return;

        if (connected_.load()) {
            const uint64_t now_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
            const std::string off = build_offline_status_payload(cfg_, session_id_, now_ms);
            int mid = -1;
            offline_ack_.begin_wait();
            if (mosquitto_publish(client_, &mid, status_topic_.c_str(),
                                  static_cast<int>(off.size()), off.data(), 1, true) == MOSQ_ERR_SUCCESS) {
                clean_offline_confirmed = offline_ack_.wait_for_mid(
                    mid, connected_, std::chrono::milliseconds(1000));
            } else {
                offline_ack_.cancel_wait();
            }
        }
    }
    // Only send graceful DISCONNECT when retained offline PUBACK was confirmed;
    // otherwise force-close without DISCONNECT so the broker fires the registered LWT online:false.
    if (clean_offline_confirmed) {
        mosquitto_disconnect(client_);
        mosquitto_loop_stop(client_, false);
    } else {
        mosquitto_loop_stop(client_, true);
    }
    mosquitto_destroy(client_);
    client_ = nullptr;
    connected_.store(false);
    mosquitto_lib_cleanup();
}

bool MqttTransport::publish_now(const OutboundMqttMsg& m, int* mid_out) {
    if (!client_ || stopping_.load() || !connected_.load()) return false;
    return mosquitto_publish(client_, mid_out, m.topic.c_str(),
                             static_cast<int>(m.payload.size()), m.payload.data(),
                             m.qos, m.retain) == MOSQ_ERR_SUCCESS;
}

void MqttTransport::send_or_queue(OutboundMqttMsg m) {
    if (!started_.load() || stopping_.load()) return;
    if (m.retain && m.topic == status_topic_) {
        std::lock_guard<std::mutex> lk(flush_mu_);
        if (!connected_.load() || !publish_now(m)) queue_.upsert_retained(std::move(m));
        return;
    }
    std::lock_guard<std::mutex> lk(flush_mu_);
    const bool conn = connected_.load();
    if (!conn || queue_.size() > 0 || !publish_now(m)) {
        // N18: only mark replayed when disconnected or after an actual publish failure, not behind a live backlog.
        m.offline_queued = !conn || (queue_.size() == 0);
        if (m.retain && m.is_parking_event) queue_.upsert_retained(std::move(m));
        else queue_.push(std::move(m));
    }
}

bool MqttTransport::publish_group(std::vector<OutboundMqttMsg> msgs) {
    if (!started_.load() || stopping_.load() || msgs.empty()) return false;
    std::lock_guard<std::mutex> lk(flush_mu_);
    if (connected_.load() && queue_.size() == 0) {
        return submit_group_atomic(queue_, std::move(msgs),
                                   [this](const OutboundMqttMsg& m) { return publish_now(m); }, false);
    }
    return queue_.push_group(std::move(msgs));
}

void MqttTransport::publish_text(const std::string& topic, const std::string& payload,
                                 int qos, bool retain, bool is_parking_event) {
    send_or_queue(OutboundMqttMsg{topic, payload, qos, retain, false, 0, is_parking_event});
}

void MqttTransport::publish_binary(const std::string& topic, const std::vector<uint8_t>& bytes,
                                   int qos, bool retain) {
    std::string data(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    send_or_queue(OutboundMqttMsg{topic, std::move(data), qos, retain, true, 0, false});
}

void MqttTransport::flush_queue() {
    if (stopping_.load() || !connected_.load()) return;
    std::lock_guard<std::mutex> lk(flush_mu_);
    std::vector<OutboundMqttMsg> grp;
    size_t sent = 0;
    while (sent < 64 && !stopping_.load() && queue_.pop_group(grp)) {
        for (auto& m : grp) {
            if (m.is_parking_event && m.offline_queued) (void)mark_replayed_json(m.payload);
        }
        if (!submit_group_atomic(queue_, std::move(grp),
                                 [this](const OutboundMqttMsg& m) { return publish_now(m); },
                                 true, &sent)) {
            break;
        }
    }
}

void MqttTransport::on_connect_cb(struct mosquitto*, void* obj, int rc) {
    if (obj) static_cast<MqttTransport*>(obj)->on_connect(rc);
}
void MqttTransport::on_disconnect_cb(struct mosquitto*, void* obj, int rc) {
    if (obj) static_cast<MqttTransport*>(obj)->on_disconnect(rc);
}
void MqttTransport::on_publish_cb(struct mosquitto*, void* obj, int mid) {
    if (obj) static_cast<MqttTransport*>(obj)->on_publish(mid);
}
void MqttTransport::on_message_cb(struct mosquitto*, void* obj, const struct mosquitto_message* msg) {
    try {
        if (!obj || !msg || !msg->topic) return;
        auto* self = static_cast<MqttTransport*>(obj);
        if (self->stopping_.load() || !self->on_cmd_msg_) return;
        const std::string topic(msg->topic);
        if (topic != self->cmd_snapshot_topic_ && topic != self->cmd_control_topic_) return;
        std::string p;
        if (msg->payload && msg->payloadlen > 0) {
            p.assign(static_cast<const char*>(msg->payload), static_cast<size_t>(msg->payloadlen));
        }
        self->on_cmd_msg_(topic, p);
    } catch (...) {
        fprintf(stderr, "E [vision-edge.mqtt] swallowed exception in on_message callback\n");
    }
}

void MqttTransport::on_connect(int rc) {
    {
        std::lock_guard<std::mutex> lc(lifecycle_mu_);
        if (stopping_.load() || rc != 0) { if (rc != 0) degraded_.store(true); return; }
        connected_.store(true);
        degraded_.store(false);
        queue_.drop_retained_for_topic(status_topic_);
        if (on_online_status_) {
            const uint64_t now_ms = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
            const std::string st = on_online_status_(now_ms);
            if (mosquitto_publish(client_, nullptr, status_topic_.c_str(),
                                  static_cast<int>(st.size()), st.data(), 1, true) != MOSQ_ERR_SUCCESS) {
                degraded_.store(true);
            }
        }
        if (cfg_.app.output.profile == OutputProfile::EskHubV1 ||
            cfg_.app.output.profile == OutputProfile::EskDeviceV1) {
            if (mosquitto_subscribe(client_, nullptr, cmd_snapshot_topic_.c_str(), 1) != MOSQ_ERR_SUCCESS ||
                mosquitto_subscribe(client_, nullptr, cmd_control_topic_.c_str(), 1) != MOSQ_ERR_SUCCESS) {
                degraded_.store(true);
                fprintf(stderr, "W [vision-edge.mqtt] failed to subscribe command topics\n");
            }
        }
    }
    flush_queue();
}

void MqttTransport::on_disconnect(int) {
    connected_.store(false);
    offline_ack_.notify_disconnect();
}

void MqttTransport::on_publish(int mid) {
    offline_ack_.on_publish_ack(mid);
}

}  // namespace vision_edge

#endif

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "config.h"
#include "vb_pipeline.h"

struct mosquitto;
struct mosquitto_message;

namespace vision_edge {

struct OutboundMqttMsg {
    std::string topic;
    std::string payload;
    int qos = 0;
    bool retain = false;
    bool binary = false;
    uint64_t group_id = 0;   // >0 keeps correlated snapshot + event together
    bool is_parking_event = false;
    bool offline_queued = false;
};

class BoundedMqttQueue {
public:
    explicit BoundedMqttQueue(size_t capacity = 1024, size_t max_bytes = 4 * 1024 * 1024);

    bool push(OutboundMqttMsg msg);
    // Atomically push correlated messages (e.g. snapshot + event); drops oldest whole groups.
    bool push_group(std::vector<OutboundMqttMsg> msgs);
    // Keep only the latest retained message for a topic (status coalescing).
    void upsert_retained(OutboundMqttMsg msg);
    void drop_retained_for_topic(const std::string& topic);
    bool pop(OutboundMqttMsg& out);
    bool pop_group(std::vector<OutboundMqttMsg>& out);
    void push_front_if_room(OutboundMqttMsg msg);
    void push_group_front_if_room(std::vector<OutboundMqttMsg> msgs);
    size_t size() const;
    size_t bytes() const;
    uint64_t dropped() const noexcept { return dropped_.load(std::memory_order_relaxed); }

private:
    void evict_oldest_locked();
    size_t cap_;
    size_t max_bytes_;
    size_t bytes_ = 0;
    uint64_t next_group_ = 1;
    mutable std::mutex mu_;
    std::deque<OutboundMqttMsg> q_;
    std::atomic<uint64_t> dropped_{0};
};

// Atomically submits a correlated group (e.g. snapshot + event); on any member failure,
// requeues the entire group so snapshots never detach from events under eviction.
bool submit_group_atomic(BoundedMqttQueue& queue, std::vector<OutboundMqttMsg> grp,
                         const std::function<bool(const OutboundMqttMsg&)>& send_fn,
                         bool requeue_front, size_t* sent_out = nullptr);

// Tracks shutdown offline PUBACK strictly within an active shutdown window so
// historical MIDs from unrelated publishes can never falsely satisfy confirmation.
class OfflineAckTracker {
public:
    void begin_wait();
    void cancel_wait();
    void on_publish_ack(int mid);
    void notify_disconnect();
    bool wait_for_mid(int mid, const std::atomic<bool>& connected,
                      std::chrono::milliseconds timeout);

private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool waiting_ = false;
    int offline_mid_ = -1;
    bool acked_ = false;
    std::deque<int> early_acks_;
};

struct EskEventMsg {
    std::string event_id;
    std::string payload;
};

std::string make_session_id(uint64_t wall_ms);
std::string resolve_fire_smoke_topic(const AppConfig& cfg);
std::string resolve_status_topic(const AppConfig& cfg);
std::string model_version_tag(const AppConfig& cfg);

std::string build_fire_smoke_payload(const AppConfig& cfg, const PipelineOutput& out,
                                     uint64_t wall_ms, int src_w, int src_h);
std::string build_esk_detection_payload(const AppConfig& cfg, const std::string& session_id,
                                        uint64_t frame_id, const PipelineOutput& out,
                                        uint64_t wall_ms, int src_w, int src_h,
                                        double fps, double infer_ms, double pipeline_ms,
                                        bool fallback_active = false);
std::string build_esk_status_payload(const AppConfig& cfg, const std::string& session_id,
                                     uint64_t wall_ms, bool online, double fps,
                                     double uptime_s, const std::string& preview_url,
                                     const std::string& live_url,
                                     bool fallback_active = false);
std::vector<EskEventMsg> build_esk_event_payloads(const AppConfig& cfg,
                                                  const std::string& session_id,
                                                  const PipelineOutput& out,
                                                  uint64_t wall_ms,
                                                  uint64_t& next_seq,
                                                  bool has_snapshot);
std::string build_esk_ack_payload(const AppConfig& cfg, const std::string& session_id,
                                  uint64_t wall_ms, const std::string& request_id,
                                  const std::string& command, bool ok,
                                  const std::string& error_msg,
                                  const std::string& applied_json = "{}");
std::string build_vb_frame_payload(const AppConfig& cfg, const std::string& session_id,
                                   uint64_t frame_id, const PipelineOutput& out,
                                   uint64_t wall_ms, int src_w, int src_h, double infer_ms);
std::string build_vb_status_payload(const AppConfig& cfg, const std::string& session_id,
                                    uint64_t wall_ms, bool online, double fps, double uptime_s,
                                    bool degraded = false, bool frame_stale = false);
std::vector<std::string> build_vb_event_payloads(const AppConfig& cfg,
                                                 const std::string& session_id,
                                                 const PipelineOutput& out,
                                                 uint64_t wall_ms);
std::string build_offline_status_payload(const AppConfig& cfg, const std::string& session_id,
                                         uint64_t wall_ms);

struct SnapshotCmd {
    std::string stream_id;
    std::string event_id;
};

bool parse_snapshot_cmd(const std::string& raw, const std::string& expected_device,
                        const std::string& expected_stream, SnapshotCmd& out, std::string& err);

struct ControlDecision {
    std::string immediate_ack;   // non-empty -> publish immediately on cmd/ack
    bool defer_set_conf = false; // true -> apply on frame thread, then finalize_deferred_ack()
    std::string request_id;
    std::string stream_id;
    float conf_threshold = 0.35f;
};

class ControlCommandHandler {
public:
    ControlCommandHandler(const AppConfig& cfg, std::string session_id);

    ControlDecision handle(const std::string& raw_json, uint64_t wall_ms);
    std::string finalize_deferred_ack(const std::string& request_id,
                                      const std::string& stream_id,
                                      float applied_conf, bool ok,
                                      const std::string& error_msg, uint64_t wall_ms);

private:
    bool command_allowed(const std::string& cmd) const;
    void cache_ack_locked(const std::string& req_id, const std::string& fingerprint,
                          const std::string& ack);

    struct CachedAck {
        std::string fingerprint;
        std::string ack;
    };

    AppConfig cfg_;
    std::string session_id_;
    std::mutex mu_;
    std::deque<std::string> seen_order_;
    std::map<std::string, CachedAck> cached_acks_;
    std::map<std::string, std::string> pending_fp_;
};

#ifdef VISION_EDGE_WITH_MOSQUITTO
class MqttTransport {
public:
    using MessageFn = std::function<void(const std::string& topic, const std::string& payload)>;
    using StatusFn = std::function<std::string(uint64_t wall_ms)>;

    MqttTransport(const AppConfig& cfg, std::string session_id);
    ~MqttTransport();

    MqttTransport(const MqttTransport&) = delete;
    MqttTransport& operator=(const MqttTransport&) = delete;

    bool start(StatusFn on_online_status, MessageFn on_cmd_msg);
    void shutdown();

    void publish_text(const std::string& topic, const std::string& payload,
                      int qos = 0, bool retain = false, bool is_parking_event = false);
    void publish_binary(const std::string& topic, const std::vector<uint8_t>& bytes,
                        int qos = 1, bool retain = false);
    bool publish_group(std::vector<OutboundMqttMsg> msgs);
    void flush_queue();

    bool connected() const noexcept { return connected_.load(std::memory_order_relaxed); }
    bool degraded() const noexcept { return degraded_.load(std::memory_order_relaxed); }
    uint64_t dropped() const noexcept { return queue_.dropped(); }

private:
    static void on_connect_cb(struct mosquitto*, void* obj, int rc);
    static void on_disconnect_cb(struct mosquitto*, void* obj, int rc);
    static void on_publish_cb(struct mosquitto*, void* obj, int mid);
    static void on_message_cb(struct mosquitto*, void* obj,
                              const struct mosquitto_message* msg);

    void on_connect(int rc);
    void on_disconnect(int rc);
    void on_publish(int mid);
    void send_or_queue(OutboundMqttMsg msg);
    bool publish_now(const OutboundMqttMsg& msg, int* mid_out = nullptr);

    AppConfig cfg_;
    std::string session_id_;
    std::string status_topic_;
    std::string cmd_snapshot_topic_;
    std::string cmd_control_topic_;
    BoundedMqttQueue queue_;
    StatusFn on_online_status_;
    MessageFn on_cmd_msg_;
    struct mosquitto* client_ = nullptr;
    std::atomic<bool> started_{false};
    std::atomic<bool> stopping_{false};
    std::atomic<bool> connected_{false};
    std::atomic<bool> degraded_{false};
    std::mutex flush_mu_;
    std::mutex lifecycle_mu_;
    OfflineAckTracker offline_ack_;
};
#endif

}  // namespace vision_edge

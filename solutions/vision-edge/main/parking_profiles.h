#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "config.h"
#include "vb_pipeline.h"

namespace vision_edge {

struct ParkingMqttMsg {
    std::string topic;
    std::string payload;
    int qos = 1;
    bool retain = false;
};

using ParkingPublishFn = std::function<void(const ParkingMqttMsg&)>;
using ParkingDirSyncFn = std::function<int(int)>;
using ParkingRenameFn = std::function<int(int, const char*, const char*)>;
using ParkingWriteFn = std::function<bool(int, const std::string&)>;

enum class PersistStatus { Ok, FailedPreRename, FailedPostRename };

bool is_valid_parking_id(const std::string& s);
bool is_valid_day_key(const std::string& s);
std::string make_uuid_v4();
std::string local_day_key(uint64_t wall_ms);
const char* coco_vehicle_label(int class_id, const AppConfig& cfg);
bool mark_replayed_json(std::string& payload);
bool split_state_dir_base(const std::string& path, std::string& dir, std::string& base);

// Profile-specific parking output parsing & cross-field validation (keeps config.cpp <= 500 lines).
bool parse_parking_output_json(const std::string& output_json, OutputCfg& out, std::string& err);
bool validate_parking_cross_fields(AppConfig& cfg, std::string& err);

class ParkingState {
public:
    ParkingState() = default;

    bool init(const AppConfig& cfg, uint64_t wall_ms, uint64_t mono_ms, std::string& err);
    bool initialized() const noexcept { return initialized_; }
    bool degraded() const noexcept { return degraded_.load(std::memory_order_relaxed); }

    // Holds mu_ across state staging, durable persist, and ordered MQTT enqueue (M01/M04/M05/M12-M14).
    bool on_frame_publish(const PipelineOutput& out, uint64_t wall_ms, uint64_t mono_ms,
                          const ParkingPublishFn& pub, std::string* err = nullptr);
    bool on_tick_publish(uint64_t wall_ms, uint64_t mono_ms,
                         const ParkingPublishFn& pub, std::string* err = nullptr);

    void set_dir_sync_fn(ParkingDirSyncFn fn);
    void set_rename_fn(ParkingRenameFn fn);
    void set_write_fn(ParkingWriteFn fn);

private:
    struct SlotEntry {
        std::string id;
        std::string known_state = "unknown";
        std::string pub_state = "unknown";
        uint64_t since_ms = 0;
        uint64_t pub_since_ms = 0;
        double cover = 0.0;
    };
    struct PendingCrossing {
        uint64_t wall_ms = 0;
        uint32_t track_id = 0;
        std::string dir;
        std::string vcls;
        double conf = 0.0;
    };
    struct PendingSlotChange {
        std::string slot_id;
        std::string state;
        double cover = 0.0;
    };
    struct PendingSlotBatch {
        uint64_t wall_ms = 0;
        std::vector<PendingSlotChange> changes;
    };
    struct OverflowSlot {
        uint64_t wall_ms = 0;
        std::string state;
        double cover = 0.0;
    };

    bool load_state_file(std::string& err);
    PersistStatus persist_locked(uint64_t seq, const std::string& day_key,
                                 uint64_t occ, uint64_t in_d, uint64_t out_d, std::string& err) const;
    bool flush_dir_sync_locked(const ParkingPublishFn& pub, std::string& err);
    PersistStatus emit_occupancy_locked(uint64_t wall_ms, const char* reason,
                                        const ParkingPublishFn& pub, std::string& err);
    PersistStatus emit_slots_locked(std::vector<SlotEntry>& candidate, uint64_t wall_ms,
                                    const std::vector<std::string>& changed, bool stream_ok,
                                    uint64_t mono_ms, const ParkingPublishFn& pub, std::string& err);
    bool rollover_locked(uint64_t wall_ms, const ParkingPublishFn& pub, std::string& err);
    bool drain_crossings_locked(const ParkingPublishFn& pub, std::string& err);
    bool drain_slots_locked(uint64_t wall_ms, uint64_t mono_ms, bool allow_boot,
                            const ParkingPublishFn& pub, std::string& err);
    void clear_degraded_if_clean_locked();

    AppConfig cfg_;
    std::string site_id_;
    std::string camera_id_;
    bool initialized_ = false;
    std::atomic<bool> degraded_{false};
    mutable std::mutex mu_;

    uint64_t seq_ = 0;
    uint64_t occupancy_ = 0;
    uint64_t in_today_ = 0;
    uint64_t out_today_ = 0;
    std::string day_key_;
    std::vector<SlotEntry> slots_;
    bool stream_ok_ = true;
    bool boot_sent_ = false;
    bool has_ok_frame_ = false;
    bool dir_sync_pending_ = false;
    bool event_loss_occurred_ = false;
    uint64_t start_mono_ms_ = 0;
    uint64_t last_ok_mono_ms_ = 0;
    uint64_t last_slots_pub_ms_ = 0;
    std::deque<PendingCrossing> pending_crossings_;
    std::deque<PendingSlotBatch> pending_slot_batches_;
    std::map<std::string, OverflowSlot> pre_outage_slots_;
    std::map<std::string, OverflowSlot> overflow_latest_;
    std::deque<ParkingMqttMsg> pending_msgs_;
    ParkingDirSyncFn dir_sync_fn_;
    ParkingRenameFn rename_fn_;
    ParkingWriteFn write_fn_;
};

}  // namespace vision_edge

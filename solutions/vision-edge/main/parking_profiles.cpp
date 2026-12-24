#include "parking_profiles.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

#include "vb/json.h"

namespace vision_edge {
namespace {

using vb::Json;

constexpr uint64_t kMaxSafeValue = std::numeric_limits<uint64_t>::max() - 1024u;
constexpr size_t kMaxPendingEvents = 256u;

double round_to(double v, int places) {
    if (!std::isfinite(v)) return 0.0;
    const double s = std::pow(10.0, places);
    return std::round(v * s) / s;
}

}  // namespace

void ParkingState::clear_degraded_if_clean_locked() {
    if (!event_loss_occurred_ && !dir_sync_pending_ && pending_crossings_.empty() &&
        pending_slot_batches_.empty() && pre_outage_slots_.empty() &&
        overflow_latest_.empty() && pending_msgs_.empty()) {
        degraded_.store(false, std::memory_order_relaxed);
    }
}

bool ParkingState::init(const AppConfig& cfg, uint64_t wall_ms, uint64_t mono_ms, std::string& err) {
    std::lock_guard<std::mutex> lk(mu_);
    initialized_ = false;
    cfg_ = cfg;
    site_id_ = cfg.app.output.parking.site_id;
    camera_id_ = (cfg.app.output.profile == OutputProfile::ParkingSlotsV1)
                     ? cfg.stream.stream_id
                     : (cfg.app.output.parking.camera_id.empty()
                            ? (!cfg.app.output.parking.entrance_id.empty()
                                   ? cfg.app.output.parking.entrance_id : cfg.device_id)
                            : cfg.app.output.parking.camera_id);
    seq_ = 0;
    occupancy_ = static_cast<uint64_t>(std::max(0, cfg.app.output.parking.initial_occupancy));
    in_today_ = 0;
    out_today_ = 0;
    day_key_ = local_day_key(wall_ms);
    slots_.clear();
    stream_ok_ = true;
    boot_sent_ = false;
    has_ok_frame_ = false;
    dir_sync_pending_ = false;
    event_loss_occurred_ = false;
    start_mono_ms_ = mono_ms;
    last_ok_mono_ms_ = mono_ms;
    last_slots_pub_ms_ = 0;
    pending_crossings_.clear();
    pending_slot_batches_.clear();
    pre_outage_slots_.clear();
    overflow_latest_.clear();
    pending_msgs_.clear();
    degraded_.store(false, std::memory_order_relaxed);

    if (cfg.app.output.profile == OutputProfile::ParkingSlotsV1) {
        std::set<std::string> seen;
        for (const auto& a : cfg.stream.analyzers) {
            if (a.name != "slot_coverage") continue;
            try {
                Json sj = Json::parse(a.config_json);
                for (const auto& sl : sj.at("slots")) {
                    const std::string sid = sl.at("id").get<std::string>();
                    if (!seen.insert(sid).second) { err = "duplicate slot id: " + sid; return false; }
                    slots_.push_back(SlotEntry{sid, "unknown", "unknown", wall_ms, wall_ms, 0.0});
                }
            } catch (const std::exception& e) { err = std::string("slot extract error: ") + e.what(); return false; }
        }
        if (slots_.empty()) { err = "parking_slots_v1 found no configured slots"; return false; }
    }
    if (!load_state_file(err)) return false;
    initialized_ = true;
    return true;
}

PersistStatus ParkingState::emit_occupancy_locked(uint64_t wall_ms, const char* reason,
                                                  const ParkingPublishFn& pub, std::string& err) {
    const uint64_t nseq = seq_ + 1u;
    const PersistStatus ps = persist_locked(nseq, day_key_, occupancy_, in_today_, out_today_, err);
    if (ps == PersistStatus::FailedPreRename) {
        degraded_.store(true, std::memory_order_relaxed);
        return ps;
    }
    seq_ = nseq;
    boot_sent_ = true;
    const uint64_t cap = static_cast<uint64_t>(std::max(0, cfg_.app.output.parking.capacity));
    const uint64_t free_n = (cap > occupancy_) ? (cap - occupancy_) : 0u;
    Json j{{"schema", "parking.occupancy/1"}, {"event_id", make_uuid_v4()},
           {"site_id", site_id_}, {"camera_id", camera_id_},
           {"ts", static_cast<int64_t>(wall_ms)}, {"seq", seq_}, {"replayed", false},
           {"occupancy", occupancy_}, {"capacity", cap}, {"free", free_n},
           {"in_today", in_today_}, {"out_today", out_today_}, {"reason", reason}};
    ParkingMqttMsg msg{cfg_.mqtt.topic_root + "/occupancy", j.dump(), 1, true};
    if (ps == PersistStatus::FailedPostRename) {
        dir_sync_pending_ = true;
        pending_msgs_.push_back(std::move(msg));
        degraded_.store(true, std::memory_order_relaxed);
        return ps;
    }
    if (pub) pub(msg);
    clear_degraded_if_clean_locked();
    return PersistStatus::Ok;
}

PersistStatus ParkingState::emit_slots_locked(std::vector<SlotEntry>& candidate, uint64_t wall_ms,
                                              const std::vector<std::string>& changed, bool stream_ok,
                                              uint64_t mono_ms, const ParkingPublishFn& pub, std::string& err) {
    const uint64_t nseq = seq_ + 1u;
    const PersistStatus ps = persist_locked(nseq, day_key_, occupancy_, in_today_, out_today_, err);
    if (ps == PersistStatus::FailedPreRename) {
        degraded_.store(true, std::memory_order_relaxed);
        return ps;
    }
    seq_ = nseq;
    slots_ = candidate;
    stream_ok_ = stream_ok;
    boot_sent_ = true;
    last_slots_pub_ms_ = mono_ms;
    uint64_t occ = 0, fr = 0, unk = 0;
    Json arr = Json::array();
    for (const auto& s : slots_) {
        if (s.pub_state == "occupied") ++occ;
        else if (s.pub_state == "free") ++fr;
        else ++unk;
        arr.push_back(Json{{"id", s.id}, {"state", s.pub_state},
                           {"since", static_cast<int64_t>(s.pub_since_ms)},
                           {"cover", round_to(std::clamp(s.cover, 0.0, 1.0), 4)}});
    }
    Json ch = Json::array();
    for (const auto& id : changed) ch.push_back(id);
    Json j{{"schema", "parking.slots/1"}, {"event_id", make_uuid_v4()},
           {"site_id", site_id_}, {"camera_id", camera_id_},
           {"ts", static_cast<int64_t>(wall_ms)}, {"seq", seq_}, {"replayed", false},
           {"changed", std::move(ch)}, {"slots", std::move(arr)},
           {"occupied", occ}, {"free", fr}, {"unknown", unk}, {"stream_ok", stream_ok}};
    ParkingMqttMsg msg{cfg_.mqtt.topic_root + "/slots", j.dump(), 1, true};
    if (ps == PersistStatus::FailedPostRename) {
        dir_sync_pending_ = true;
        pending_msgs_.push_back(std::move(msg));
        degraded_.store(true, std::memory_order_relaxed);
        return ps;
    }
    if (pub) pub(msg);
    clear_degraded_if_clean_locked();
    return PersistStatus::Ok;
}

bool ParkingState::rollover_locked(uint64_t wall_ms, const ParkingPublishFn& pub, std::string& err) {
    if (cfg_.app.output.profile != OutputProfile::ParkingCountingV1) return true;
    const std::string today = local_day_key(wall_ms);
    if (today <= day_key_) return true;
    const std::string old_day = day_key_;
    const uint64_t old_in = in_today_, old_out = out_today_;
    day_key_ = today; in_today_ = 0; out_today_ = 0;
    const PersistStatus ps = emit_occupancy_locked(wall_ms, "daily_rollover", pub, err);
    if (ps == PersistStatus::FailedPreRename) {
        day_key_ = old_day; in_today_ = old_in; out_today_ = old_out;
        return false;
    }
    return ps == PersistStatus::Ok;
}

bool ParkingState::drain_crossings_locked(const ParkingPublishFn& pub, std::string& err) {
    const uint64_t cap = static_cast<uint64_t>(std::max(0, cfg_.app.output.parking.capacity));
    while (!pending_crossings_.empty()) {
        // M16/M20: roll forward if crossing is on a newer day; do not charge delayed pre-midnight crossings to today.
        const std::string ev_day = local_day_key(pending_crossings_.front().wall_ms);
        if (ev_day > day_key_ && !rollover_locked(pending_crossings_.front().wall_ms, pub, err)) return false;
        const bool same_day = (ev_day == day_key_);
        const auto& pc = pending_crossings_.front();
        const uint64_t nocc = (pc.dir == "in") ? (occupancy_ + 1u) : (occupancy_ > 0 ? occupancy_ - 1u : 0u);
        const uint64_t nin = in_today_ + ((same_day && pc.dir == "in") ? 1u : 0u);
        const uint64_t nout = out_today_ + ((same_day && pc.dir == "out") ? 1u : 0u);
        if (nocc > kMaxSafeValue || nin > kMaxSafeValue || nout > kMaxSafeValue || seq_ >= kMaxSafeValue - 2u) {
            err = "parking counter/seq overflow bound reached";
            degraded_.store(true, std::memory_order_relaxed);
            return false;
        }
        const uint64_t cseq = seq_ + 1u, oseq = seq_ + 2u;
        const PersistStatus ps = persist_locked(oseq, day_key_, nocc, nin, nout, err);
        if (ps == PersistStatus::FailedPreRename) {
            degraded_.store(true, std::memory_order_relaxed);
            return false;
        }
        const PendingCrossing done = std::move(pending_crossings_.front());
        pending_crossings_.pop_front();
        occupancy_ = nocc; in_today_ = nin; out_today_ = nout; seq_ = oseq;
        const uint64_t free_n = (cap > occupancy_) ? (cap - occupancy_) : 0u;
        Json cr{{"schema", "parking.crossing/1"}, {"event_id", make_uuid_v4()},
                {"site_id", site_id_}, {"camera_id", camera_id_},
                {"ts", static_cast<int64_t>(done.wall_ms)}, {"seq", cseq}, {"replayed", false},
                {"direction", done.dir}, {"track_id", done.track_id}, {"vehicle_class", done.vcls},
                {"confidence", round_to(done.conf, 4)}, {"occupancy_after", occupancy_}, {"free_after", free_n}};
        Json oc{{"schema", "parking.occupancy/1"}, {"event_id", make_uuid_v4()},
                {"site_id", site_id_}, {"camera_id", camera_id_},
                {"ts", static_cast<int64_t>(done.wall_ms)}, {"seq", oseq}, {"replayed", false},
                {"occupancy", occupancy_}, {"capacity", cap}, {"free", free_n},
                {"in_today", in_today_}, {"out_today", out_today_}, {"reason", "crossing"}};
        ParkingMqttMsg mcr{cfg_.mqtt.topic_root + "/crossing", cr.dump(), 1, false};
        ParkingMqttMsg moc{cfg_.mqtt.topic_root + "/occupancy", oc.dump(), 1, true};
        if (ps == PersistStatus::FailedPostRename) {
            dir_sync_pending_ = true;
            pending_msgs_.push_back(std::move(mcr));
            pending_msgs_.push_back(std::move(moc));
            degraded_.store(true, std::memory_order_relaxed);
            return false;
        }
        if (pub) { pub(mcr); pub(moc); }
    }
    clear_degraded_if_clean_locked();
    return true;
}

bool ParkingState::drain_slots_locked(uint64_t wall_ms, uint64_t mono_ms, bool allow_boot,
                                      const ParkingPublishFn& pub, std::string& err) {
    if (!stream_ok_) {
        std::vector<SlotEntry> rec = slots_;
        // M24/M27: apply immutable pre-outage snapshot before recovery; post-outage queues are strictly separate.
        for (const auto& kv : pre_outage_slots_) {
            for (auto& s : rec) {
                if (s.id != kv.first) continue;
                s.cover = kv.second.cover;
                s.known_state = kv.second.state; s.since_ms = kv.second.wall_ms;
                break;
            }
        }
        for (auto& s : rec) {
            if (s.pub_state != s.known_state) { s.pub_state = s.known_state; s.pub_since_ms = s.since_ms; }
        }
        const PersistStatus ps = emit_slots_locked(rec, wall_ms, {}, true, mono_ms, pub, err);
        if (ps == PersistStatus::FailedPreRename) return false;
        pre_outage_slots_.clear();
        if (ps == PersistStatus::FailedPostRename) return false;
        clear_degraded_if_clean_locked();
        if (pending_slot_batches_.empty() && overflow_latest_.empty()) return true;
    }
    if (!boot_sent_ && !cfg_.app.output.parking.publish_on_change &&
        (!pending_slot_batches_.empty() || !overflow_latest_.empty())) {
        std::vector<SlotEntry> snap = slots_;
        std::vector<std::string> changed;
        uint64_t ts_ms = wall_ms;
        auto fold = [&](const std::string& id, const std::string& st, double cov, uint64_t wms, bool force_ts) {
            ts_ms = std::max(ts_ms, wms);
            for (auto& s : snap) {
                if (s.id != id) continue;
                s.cover = cov;
                if (force_ts || s.known_state != st) { s.known_state = st; s.since_ms = wms; }
                s.pub_state = s.known_state; s.pub_since_ms = s.since_ms;
                if (std::find(changed.begin(), changed.end(), id) == changed.end()) changed.push_back(id);
                break;
            }
        };
        for (const auto& b : pending_slot_batches_) for (const auto& ch : b.changes) fold(ch.slot_id, ch.state, ch.cover, b.wall_ms, false);
        for (const auto& kv : overflow_latest_) fold(kv.first, kv.second.state, kv.second.cover, kv.second.wall_ms, true);
        const PersistStatus ps = emit_slots_locked(snap, ts_ms, changed, true, mono_ms, pub, err);
        if (ps == PersistStatus::FailedPreRename) return false;
        pending_slot_batches_.clear(); overflow_latest_.clear();
        if (ps == PersistStatus::FailedPostRename) return false;
        clear_degraded_if_clean_locked(); return true;
    }
    while (!pending_slot_batches_.empty()) {
        const auto& batch = pending_slot_batches_.front();
        std::vector<SlotEntry> next = slots_;
        std::vector<std::string> changed;
        for (const auto& ch : batch.changes) {
            for (auto& s : next) {
                if (s.id != ch.slot_id) continue;
                s.cover = ch.cover;
                if (s.known_state != ch.state) { s.known_state = ch.state; s.since_ms = batch.wall_ms; }
                if (s.pub_state != ch.state) {
                    s.pub_state = ch.state; s.pub_since_ms = s.since_ms;
                    if (std::find(changed.begin(), changed.end(), ch.slot_id) == changed.end()) {
                        changed.push_back(ch.slot_id);
                    }
                }
                break;
            }
        }
        const bool need_pub = !boot_sent_ || (!changed.empty() && cfg_.app.output.parking.publish_on_change);
        if (!need_pub) {
            slots_ = std::move(next);
            pending_slot_batches_.pop_front();
            clear_degraded_if_clean_locked();
            continue;
        }
        const PersistStatus ps = emit_slots_locked(next, batch.wall_ms, changed, true, mono_ms, pub, err);
        if (ps == PersistStatus::FailedPreRename) return false;
        pending_slot_batches_.pop_front();
        if (ps == PersistStatus::FailedPostRename) return false;
        clear_degraded_if_clean_locked();
    }
    if (!overflow_latest_.empty()) {
        std::vector<SlotEntry> conv = slots_;
        std::vector<std::string> changed;
        bool any_since_updated = false;
        uint64_t ts_ms = wall_ms;
        for (const auto& kv : overflow_latest_) {
            ts_ms = std::max(ts_ms, kv.second.wall_ms);
            for (auto& s : conv) {
                if (s.id != kv.first) continue;
                s.cover = kv.second.cover;
                // N11: apply arrival-order overflow transition timestamp even across roundtrips or backward clock skew.
                s.known_state = kv.second.state; s.since_ms = kv.second.wall_ms;
                if (s.pub_state != kv.second.state) {
                    s.pub_state = kv.second.state; s.pub_since_ms = s.since_ms;
                    changed.push_back(kv.first);
                } else if (s.pub_since_ms != kv.second.wall_ms) {
                    s.pub_since_ms = kv.second.wall_ms;
                    any_since_updated = true;
                }
                break;
            }
        }
        const bool need_pub = !boot_sent_ ||
                              ((!changed.empty() || any_since_updated) && cfg_.app.output.parking.publish_on_change);
        if (need_pub) {
            const PersistStatus ps = emit_slots_locked(conv, ts_ms, changed, true, mono_ms, pub, err);
            if (ps == PersistStatus::FailedPreRename) return false;
            overflow_latest_.clear();
            if (ps == PersistStatus::FailedPostRename) return false;
        } else {
            slots_ = std::move(conv);
            overflow_latest_.clear();
        }
    }
    if (allow_boot && !boot_sent_) {
        std::vector<SlotEntry> cur = slots_;
        if (emit_slots_locked(cur, wall_ms, {}, true, mono_ms, pub, err) != PersistStatus::Ok) return false;
    }
    return true;
}

bool ParkingState::on_frame_publish(const PipelineOutput& out, uint64_t wall_ms, uint64_t mono_ms,
                                    const ParkingPublishFn& pub, std::string* err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string err;
    if (!initialized_) return true;
    has_ok_frame_ = true;
    last_ok_mono_ms_ = mono_ms;
    bool ok = true;
    const auto prof = cfg_.app.output.profile;
    if (prof == OutputProfile::ParkingCountingV1) {
        const auto& p = cfg_.app.output.parking;
        std::vector<PendingCrossing> incoming;
        for (const auto& ev : out.events) {
            if (ev.type != "line_cross") continue;
            Json f;
            try { f = Json::parse(ev.fields_json); } catch (...) { continue; }
            const int cid = f.value("class_id", ev.has_box ? ev.box.class_id : -1);
            const char* vcls = coco_vehicle_label(cid, cfg_);
            if (!vcls) continue;
            const std::string raw_dir = f.value("direction", "");
            if (raw_dir != "forward" && raw_dir != "backward") continue;
            const std::string dir = (raw_dir == p.in_direction) ? "in" : "out";
            if (std::find(p.count_directions.begin(), p.count_directions.end(), dir) ==
                p.count_directions.end()) continue;
            const double conf = std::clamp(f.value("score", ev.has_box ? static_cast<double>(ev.box.score) : 0.0), 0.0, 1.0);
            incoming.push_back(PendingCrossing{wall_ms, ev.track_id, dir, vcls, conf});
        }
        // M18: drain recoverable queued work BEFORE checking admission limit for incoming events.
        bool can_drain = flush_dir_sync_locked(pub, err);
        if (can_drain && !boot_sent_) {
            can_drain = (emit_occupancy_locked(wall_ms, "boot", pub, err) == PersistStatus::Ok);
        }
        if (can_drain) can_drain = drain_crossings_locked(pub, err);
        if (!can_drain) ok = false;
        for (auto& c : incoming) {
            // M26: drain admitted crossings at capacity while storage is healthy so large single-frame batches do not lose events.
            if (can_drain && pending_crossings_.size() >= kMaxPendingEvents) {
                can_drain = drain_crossings_locked(pub, err);
                if (!can_drain) ok = false;
            }
            if (pending_crossings_.size() >= kMaxPendingEvents) {
                event_loss_occurred_ = true;
                degraded_.store(true, std::memory_order_relaxed);
                err = "pending parking crossing queue full (event loss latched)";
                ok = false; break;
            }
            pending_crossings_.push_back(std::move(c));
        }
        if (can_drain) {
            if (!drain_crossings_locked(pub, err)) ok = false;
            else if (!rollover_locked(wall_ms, pub, err)) ok = false;
        }
    } else if (prof == OutputProfile::ParkingSlotsV1) {
        PendingSlotBatch batch{wall_ms, {}};
        for (const auto& ev : out.events) {
            if (ev.type != "slot_change") continue;
            Json f;
            try { f = Json::parse(ev.fields_json); } catch (...) { continue; }
            batch.changes.push_back(PendingSlotChange{
                f.value("slot_id", ""), f.value("state", "unknown"),
                std::clamp(f.value("coverage", 0.0), 0.0, 1.0)});
        }
        bool can_drain = flush_dir_sync_locked(pub, err);
        if (can_drain && (boot_sent_ || cfg_.app.output.parking.publish_on_change)) can_drain = drain_slots_locked(wall_ms, mono_ms, false, pub, err);
        if (!can_drain) ok = false;
        if (!batch.changes.empty()) {
            if (!overflow_latest_.empty() || pending_slot_batches_.size() >= kMaxPendingEvents) {
                event_loss_occurred_ = true;
                degraded_.store(true, std::memory_order_relaxed);
                // M23: track latest observed state per configured slot so retained availability converges on recovery.
                for (const auto& ch : batch.changes) {
                    for (const auto& s : slots_) {
                        if (s.id == ch.slot_id) {
                            overflow_latest_[ch.slot_id] = OverflowSlot{batch.wall_ms, ch.state, ch.cover};
                            break;
                        }
                    }
                }
                err = "pending parking slot queue full (event loss latched)";
                ok = false;
            } else {
                pending_slot_batches_.push_back(std::move(batch));
            }
        }
        if (can_drain && !drain_slots_locked(wall_ms, mono_ms, true, pub, err)) ok = false;
    }
    if (!ok && err_out) *err_out = err;
    return ok;
}

bool ParkingState::on_tick_publish(uint64_t wall_ms, uint64_t mono_ms,
                                   const ParkingPublishFn& pub, std::string* err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string err;
    if (!initialized_) return true;
    if (!flush_dir_sync_locked(pub, err)) { if (err_out) *err_out = err; return false; }
    const auto prof = cfg_.app.output.profile;
    if (prof == OutputProfile::ParkingCountingV1) {
        if (!boot_sent_ && emit_occupancy_locked(wall_ms, "boot", pub, err) != PersistStatus::Ok) {
            if (err_out) *err_out = err;
            return false;
        }
        if (!drain_crossings_locked(pub, err)) { if (err_out) *err_out = err; return false; }
        if (!rollover_locked(wall_ms, pub, err)) { if (err_out) *err_out = err; return false; }
    } else if (prof == OutputProfile::ParkingSlotsV1) {
        const uint64_t ref_ms = has_ok_frame_ ? last_ok_mono_ms_ : start_mono_ms_;
        const uint64_t timeout_ms = static_cast<uint64_t>(cfg_.app.output.parking.unknown_after_s * 1000.0);
        const bool healthy = (mono_ms <= ref_ms) || (mono_ms - ref_ms <= timeout_ms);
        if (!healthy && stream_ok_) {
            std::vector<SlotEntry> down = slots_;
            for (auto& s : down) {
                if (s.pub_state != "unknown") { s.pub_state = "unknown"; s.pub_since_ms = wall_ms; }
            }
            const PersistStatus ps = emit_slots_locked(down, wall_ms, {}, false, mono_ms, pub, err);
            if (ps == PersistStatus::FailedPreRename) {
                if (err_out) *err_out = err;
                return false;
            }
            // Freeze pre-outage queues into pre_outage_slots_ so post-outage frames have full independent capacity.
            for (const auto& batch : pending_slot_batches_) {
                for (const auto& ch : batch.changes) {
                    auto it = pre_outage_slots_.find(ch.slot_id);
                    if (it == pre_outage_slots_.end() || it->second.state != ch.state) {
                        pre_outage_slots_[ch.slot_id] = OverflowSlot{batch.wall_ms, ch.state, ch.cover};
                    } else {
                        it->second.cover = ch.cover;
                    }
                }
            }
            for (const auto& kv : overflow_latest_) pre_outage_slots_[kv.first] = kv.second;
            pending_slot_batches_.clear();
            overflow_latest_.clear();
            if (ps != PersistStatus::Ok) {
                if (err_out) *err_out = err;
                return false;
            }
            return true;
        }
        if (healthy && (!stream_ok_ || !pending_slot_batches_.empty() || !overflow_latest_.empty())) {
            if (!drain_slots_locked(wall_ms, mono_ms, false, pub, err)) {
                if (err_out) *err_out = err;
                return false;
            }
        }
        const uint64_t hb_ms = static_cast<uint64_t>(cfg_.app.output.parking.heartbeat_s * 1000.0);
        // N10: use boot_sent_ (not last_slots_pub_ms_ == 0) so boot at mono_ms==0 does not trigger duplicate heartbeat.
        if (!boot_sent_ || (mono_ms >= last_slots_pub_ms_ && mono_ms - last_slots_pub_ms_ >= hb_ms)) {
            std::vector<SlotEntry> cur = slots_;
            if (emit_slots_locked(cur, wall_ms, {}, stream_ok_, mono_ms, pub, err) != PersistStatus::Ok) {
                if (err_out) *err_out = err;
                return false;
            }
        }
    }
    return true;
}

}  // namespace vision_edge

#include "vb_pipeline.h"

#include <algorithm>
#include <cmath>
#include <map>

#include "vb/json.h"
#include "vb/letterbox.h"

namespace vision_edge {
namespace {

float clamp01(float v) {
    if (!std::isfinite(v)) return 0.0f;
    return std::max(0.0f, std::min(1.0f, v));
}

void clamp_norm_box(NormBox& b) {
    float x1 = clamp01(b.cx - b.w * 0.5f);
    float y1 = clamp01(b.cy - b.h * 0.5f);
    float x2 = clamp01(b.cx + b.w * 0.5f);
    float y2 = clamp01(b.cy + b.h * 0.5f);
    b.w = std::max(0.0f, x2 - x1);
    b.h = std::max(0.0f, y2 - y1);
    b.cx = x1 + b.w * 0.5f;
    b.cy = y1 + b.h * 0.5f;
    b.score = clamp01(b.score);
}

}  // namespace

bool VbPipeline::init(const AppConfig& cfg, bool effective_blur_enabled, std::string& err) {
    cfg_ = cfg;
    blur_enabled_ = effective_blur_enabled;
    conf_threshold_.store(cfg.backend.score_threshold);
    class_filter_.clear();
    for (int c : cfg.stream.classes_filter) class_filter_.insert(c);
    blur_filter_.clear();
    for (int c : cfg.app.privacy_blur.classes) blur_filter_.insert(c);

    tracker_.reset();
    analyzers_.clear();

    if (cfg.tracker.enabled) {
        vb::TrackerConfig tc;
        tc.iou_threshold = cfg.tracker.iou_threshold;
        tc.dist_threshold = cfg.tracker.dist_threshold;
        tc.max_misses = cfg.tracker.max_misses;
        tc.max_lost_s = cfg.tracker.max_lost_s;
        tc.min_hits = cfg.tracker.min_hits;
        tc.class_aware = cfg.tracker.class_aware;
        tc.anchor = (cfg.tracker.anchor == "bottom_center")
                        ? vb::TrackerConfig::BottomCenter
                        : vb::TrackerConfig::Center;
        tracker_ = std::make_unique<vb::Tracker>(tc);
    }

    for (const auto& ac : cfg.stream.analyzers) {
        std::string aerr;
        auto anz = vb::create_analyzer(ac.name, aerr);
        if (!anz) {
            err = "failed to create analyzer '" + ac.name + "': " + aerr;
            return false;
        }
        if (!cfg.tracker.enabled && anz->needs_tracks()) {
            err = "analyzer '" + ac.name + "' requires tracker.enabled=true";
            return false;
        }
        bool ok = false;
        try {
            ok = anz->configure(ac.config_json, aerr);
        } catch (const std::exception& e) {
            err = "analyzer '" + ac.name + "' configure threw: " + e.what();
            return false;
        }
        if (!ok) {
            err = "analyzer '" + ac.name + "' configure failed: " + aerr;
            return false;
        }
        analyzers_.push_back(std::move(anz));
    }
    return true;
}

bool VbPipeline::class_allowed(int class_id) const {
    return class_filter_.empty() || class_filter_.count(class_id) > 0;
}

bool VbPipeline::blur_class_allowed(int class_id) const {
    return blur_filter_.empty() || blur_filter_.count(class_id) > 0;
}

std::string VbPipeline::label_for(int class_id) const {
    auto it = cfg_.app.labels.find(class_id);
    if (it != cfg_.app.labels.end()) return it->second;
    if (class_id == 0 && cfg_.app.labels.empty() &&
        (cfg_.app.output.profile == OutputProfile::EskHubV1 ||
         cfg_.app.output.profile == OutputProfile::EskDeviceV1)) {
        return "person";
    }
    return "class_" + std::to_string(class_id);
}

NormBox VbPipeline::to_norm_box(const vb::LetterboxGeom& geom, const vb::Detection& d,
                                uint32_t track_id, const std::string& label) {
    NormBox b;
    geom.box_to_source_norm(d.cx, d.cy, d.w, d.h, b.cx, b.cy, b.w, b.h);
    b.score = d.score;
    b.class_id = d.class_id;
    b.track_id = track_id;
    b.label = label;
    clamp_norm_box(b);
    return b;
}

void VbPipeline::set_conf_threshold(float thr) {
    conf_threshold_.store(clamp01(thr));
}

float VbPipeline::conf_threshold() const noexcept {
    return conf_threshold_.load();
}

bool VbPipeline::reconfigure_analyzer(const std::string& name,
                                      const std::string& config_json,
                                      std::string& err) {
    for (auto& anz : analyzers_) {
        if (name == anz->name()) {
            return anz->configure(config_json, err);
        }
    }
    err = "analyzer not found: " + name;
    return false;
}

PipelineOutput VbPipeline::step(const PipelineInput& in) {
    PipelineOutput out;
    out.seq = in.seq;
    const vb::Align align = vb::align_from_int(cfg_.backend.align);
    const vb::LetterboxGeom geom =
        vb::letterbox_fit(in.src_w, in.src_h, in.model_w, in.model_h, align);
    const float thr = conf_threshold_.load();

    std::vector<vb::Detection> dets;
    dets.reserve(in.detections.size());
    for (const auto& rd : in.detections) {
        if (!std::isfinite(rd.score) || rd.score < thr) continue;
        if (!std::isfinite(rd.cx) || !std::isfinite(rd.cy) ||
            !std::isfinite(rd.w) || !std::isfinite(rd.h) || rd.w < 0.0f || rd.h < 0.0f) {
            continue;
        }
        vb::Detection d;
        d.cx = rd.cx;
        d.cy = rd.cy;
        d.w = rd.w;
        d.h = rd.h;
        d.score = clamp01(rd.score);
        d.class_id = rd.class_id;

        // Privacy selection runs BEFORE analytics classes_filter (prevents B03 leak).
        if (blur_enabled_ && blur_class_allowed(rd.class_id)) {
            out.blur_infer.push_back(rd);
            out.blur_stream.push_back(to_norm_box(geom, d, 0, label_for(rd.class_id)));
        }
        if (!class_allowed(rd.class_id)) continue;
        dets.push_back(d);
    }

    const std::vector<vb::Track>* active_tracks = nullptr;
    removed_ids_.clear();
    if (tracker_) {
        static const std::vector<vb::Keypoint> kNoKpts;
        active_tracks = &tracker_->update(dets, kNoKpts, in.t_mono_s, removed_ids_);
    } else {
        synth_tracks_.clear();
        synth_tracks_.reserve(dets.size());
        for (const auto& d : dets) {
            vb::Track tr;
            tr.track_id = 0;
            tr.det = d;
            tr.hits = 1;
            tr.misses = 0;
            tr.first_seen_s = in.t_mono_s;
            tr.last_seen_s = in.t_mono_s;
            synth_tracks_.push_back(tr);
        }
        active_tracks = &synth_tracks_;
    }

    std::map<uint32_t, NormBox> box_by_tid;
    out.items.reserve(active_tracks->size());
    for (const auto& tr : *active_tracks) {
        if (tr.misses != 0) continue;  // do not emit coasting boxes as live detections
        NormBox nb = to_norm_box(geom, tr.det, tr.track_id, label_for(tr.det.class_id));
        if (tr.track_id != 0) {
            box_by_tid[tr.track_id] = nb;
            last_box_by_tid_[tr.track_id] = nb;
        }
        out.items.push_back(std::move(nb));
    }

    vb::FrameMeta meta;
    meta.stream_index = 0;
    meta.seq = in.seq;
    meta.wall_ms = in.wall_ms;
    meta.t_mono_s = in.t_mono_s;
    meta.geom = geom;

    for (auto& anz : analyzers_) {
        ev_scratch_.clear();
        for (uint32_t tid : removed_ids_) {
            anz->on_track_removed(tid, in.t_mono_s, ev_scratch_);
        }
        const uint32_t acount = anz->attr_count();
        float* attrs_ptr = nullptr;
        if (acount > 0 && !active_tracks->empty()) {
            attrs_scratch_.assign(active_tracks->size() * acount, 0.0f);
            attrs_ptr = attrs_scratch_.data();
        }
        anz->on_frame(meta, *active_tracks, attrs_ptr, ev_scratch_);

        for (const auto& ev : ev_scratch_) {
            PipelineEvent pe;
            pe.analyzer = anz->name();
            pe.type = ev.type;
            pe.track_id = ev.track_id;
            pe.fields_json = ev.fields_json;
            auto bit = box_by_tid.find(ev.track_id);
            if (bit != box_by_tid.end()) {
                pe.box = bit->second;
                pe.has_box = true;
            } else if (auto lit = last_box_by_tid_.find(ev.track_id); lit != last_box_by_tid_.end()) {
                pe.box = lit->second;
                pe.has_box = true;
            }
            out.events.push_back(std::move(pe));
        }

        if (std::string(anz->name()) == "temporal_debounce") {
            std::string sj = anz->state_json();
            if (!sj.empty()) {
                try {
                    auto j = vb::Json::parse(sj);
                    out.debounce.present = true;
                    out.debounce.active = j.value("active", false);
                    out.debounce.consecutive_hits = j.value("consecutive_hits", uint64_t{0});
                    out.debounce.hits_in_window = j.value("hits_in_window", 0);
                } catch (...) {
                    // keep previous false default
                }
            }
        }
    }
    for (uint32_t tid : removed_ids_) last_box_by_tid_.erase(tid);
    return out;
}

}  // namespace vision_edge

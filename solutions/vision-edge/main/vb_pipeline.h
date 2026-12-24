#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "config.h"
#include "vb/analyzer.h"
#include "vb/tracker.h"
#include "vb/types.h"

namespace vision_edge {

struct NormBox {
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float score = 0.0f;
    int32_t class_id = 0;
    uint32_t track_id = 0;
    std::string label;
};

struct RawDet {
    float cx = 0.0f;     // model_norm [0, 1] center
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float score = 0.0f;
    int32_t class_id = 0;
};

struct PipelineEvent {
    std::string analyzer;
    std::string type;
    uint32_t track_id = 0;
    std::string fields_json;
    NormBox box;         // source_norm box for track_id if known
    bool has_box = false;
};

struct DebounceState {
    bool present = false;
    bool active = false;
    uint64_t consecutive_hits = 0;
    int hits_in_window = 0;
};

struct PipelineInput {
    uint64_t seq = 0;
    double wall_ms = 0.0;
    double t_mono_s = 0.0;
    int src_w = 1280;
    int src_h = 720;
    int model_w = 640;
    int model_h = 640;
    std::vector<RawDet> detections;
};

struct PipelineOutput {
    uint64_t seq = 0;
    std::vector<NormBox> items;           // active detections/tracks in frame_norm [0,1]
    std::vector<NormBox> blur_stream;     // frame_norm [0,1] boxes for RGN privacy blur
    std::vector<RawDet> blur_infer;       // model_norm [0,1] boxes for snapshot pixelate
    std::vector<PipelineEvent> events;
    DebounceState debounce;
};

class VbPipeline {
public:
    VbPipeline() = default;
    ~VbPipeline() = default;

    VbPipeline(const VbPipeline&) = delete;
    VbPipeline& operator=(const VbPipeline&) = delete;

    bool init(const AppConfig& cfg, bool effective_blur_enabled, std::string& err);
    PipelineOutput step(const PipelineInput& in);
    bool reconfigure_analyzer(const std::string& name, const std::string& config_json,
                              std::string& err);

    void set_conf_threshold(float thr);
    float conf_threshold() const noexcept;
    std::string label_for(int class_id) const;
    size_t analyzer_count() const noexcept { return analyzers_.size(); }

private:
    bool class_allowed(int class_id) const;
    bool blur_class_allowed(int class_id) const;
    static NormBox to_norm_box(const vb::LetterboxGeom& geom, const vb::Detection& d,
                               uint32_t track_id, const std::string& label);

    AppConfig cfg_;
    bool blur_enabled_ = false;
    std::atomic<float> conf_threshold_{0.35f};
    std::unordered_set<int> class_filter_;
    std::unordered_set<int> blur_filter_;
    std::unique_ptr<vb::Tracker> tracker_;
    std::vector<std::unique_ptr<vb::Analyzer>> analyzers_;
    std::vector<uint32_t> removed_ids_;
    std::unordered_map<uint32_t, NormBox> last_box_by_tid_;
    std::vector<vb::Track> synth_tracks_;
    std::vector<float> attrs_scratch_;
    std::vector<vb::AnalyzerEvent> ev_scratch_;
};

}  // namespace vision_edge

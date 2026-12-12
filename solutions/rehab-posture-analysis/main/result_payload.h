#ifndef _REHAB_RESULT_PAYLOAD_H_
#define _REHAB_RESULT_PAYLOAD_H_

#include <cstdint>
#include <string>
#include <vector>

#include "pose_detector.h"

namespace rehab {

struct PayloadContext {
    uint64_t timestamp_ms = 0;
    uint32_t frame_id = 0;
    float inference_time_ms = 0.0f;
    int infer_w = 640;
    int infer_h = 640;
    int stream_w = 1280;
    int stream_h = 720;
    float kpt_threshold = 0.35f;
    int num_keypoints = 33;
    std::vector<Subject> subjects;
};

std::string buildResultJson(const PayloadContext& ctx);
std::string buildDebugExtraJson(const PayloadContext& ctx);

}  // namespace rehab

#endif  // _REHAB_RESULT_PAYLOAD_H_

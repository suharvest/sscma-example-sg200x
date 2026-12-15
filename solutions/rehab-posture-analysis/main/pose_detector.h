#ifndef _REHAB_POSE_DETECTOR_H_
#define _REHAB_POSE_DETECTOR_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <sscma.h>

#include "norm_box.h"

namespace rehab {

struct Keypoint {
    float x = 0.0f;    // inference-frame pixels
    float y = 0.0f;    // inference-frame pixels
    float conf = 0.0f; // [0, 1]
};

struct Subject {
    geometry::InferBox box; // normalized center (cx, cy, w, h)
    float score = 0.0f;
    std::vector<Keypoint> keypoints;
};

/**
 * @brief YOLO11/BlazePose-33 & COCO-17 pose detector on EngineCVI.
 *
 * Supports both single-tensor fused heads ([1, 5+3K, N] or [1, N, 5+3K]) and
 * 9-tensor raw heads (3 FPN scales x {DFL box[64], cls[1], kpt[3K]}), in F32
 * or S8, with NHWC or NCHW inputs.
 */
class PoseDetector {
public:
    PoseDetector() = default;
    ~PoseDetector() = default;

    bool init(const std::string& model_path);
    void setThreshold(float person_score);
    void setKeypointThreshold(float kpt_score);

    const std::vector<Subject>& detectAll(ma_img_t* img);

    int inputWidth() const { return input_width_; }
    int inputHeight() const { return input_height_; }
    int keypointCount() const { return num_keypoints_; }
    float keypointThreshold() const { return kpt_threshold_; }
    bool initialized() const { return initialized_; }

private:
    bool decodeFused(std::vector<Subject>& out);
    bool decodeRawHead9(std::vector<Subject>& out);

    std::unique_ptr<ma::engine::EngineCVI> engine_;
    std::vector<Subject> subjects_;

    int input_width_ = 640;
    int input_height_ = 640;
    int input_channels_ = 3;
    bool is_nchw_ = false;
    ma_tensor_type_t input_type_ = MA_TENSOR_TYPE_U8;

    int output_count_ = 0;
    int num_keypoints_ = 33;
    float threshold_ = 0.35f;
    float threshold_nms_ = 0.45f;
    float kpt_threshold_ = 0.35f;
    bool initialized_ = false;
};

}  // namespace rehab

#endif  // _REHAB_POSE_DETECTOR_H_

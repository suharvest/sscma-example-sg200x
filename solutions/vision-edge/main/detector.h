#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <sscma.h>

#include "config.h"
#include "vb_pipeline.h"

namespace vision_edge {

class Detector {
public:
    Detector();
    ~Detector();

    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    // Loads from the exact SHA-256-verified memory buffer (eliminates TOCTOU).
    bool init_from_buffer(const void* data, size_t size, float threshold, float nms_threshold);
    bool set_threshold(float threshold);

    // Returns false on TPU inference failure (distinguished from 0 detections).
    bool detect(ma_img_t* img, std::vector<RawDet>& out, float& inference_ms);
    bool validate_decoder(const BackendConfig& cfg, std::string& err) const;

    int input_width() const noexcept { return input_width_; }
    int input_height() const noexcept { return input_height_; }
    int num_classes() const noexcept { return num_classes_; }
    int reg_max() const noexcept { return reg_max_; }
    const std::string& model_name() const noexcept { return model_name_; }

private:
    std::unique_ptr<ma::engine::EngineCVI> engine_;
    ma::model::Detector* model_ = nullptr;
    float threshold_ = 0.35f;
    float nms_threshold_ = 0.45f;
    int input_width_ = 640;
    int input_height_ = 640;
    int num_classes_ = 0;
    int reg_max_ = 0;
    std::vector<int> strides_;
    std::string model_name_;
    bool initialized_ = false;
};

}  // namespace vision_edge

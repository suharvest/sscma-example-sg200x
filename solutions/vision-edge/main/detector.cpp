#include "detector.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#define TAG "vision-edge.det"

namespace vision_edge {

Detector::Detector() = default;

Detector::~Detector() {
    if (model_) {
        ma::ModelFactory::remove(model_);
        model_ = nullptr;
    }
}

bool Detector::init_from_buffer(const void* data, size_t size, float threshold, float nms_threshold) {
    if (!data || size == 0) {
        MA_LOGE(TAG, "Empty model buffer");
        return false;
    }
    threshold_ = std::max(0.0f, std::min(1.0f, threshold));
    nms_threshold_ = std::max(0.0f, std::min(1.0f, nms_threshold));

    engine_ = std::make_unique<ma::engine::EngineCVI>();
    if (engine_->init() != MA_OK) {
        MA_LOGE(TAG, "Failed to initialize EngineCVI");
        return false;
    }
    if (engine_->load(data, size) != MA_OK) {
        MA_LOGE(TAG, "Failed to load cvimodel from verified buffer (%zu bytes)", size);
        return false;
    }
    ma::Model* m = ma::ModelFactory::create(engine_.get());
    if (!m) {
        MA_LOGE(TAG, "ModelFactory::create failed (unrecognized model format)");
        return false;
    }
    if (m->getOutputType() != MA_OUTPUT_TYPE_BBOX) {
        MA_LOGE(TAG, "Model output type is not BBOX: %d", m->getOutputType());
        ma::ModelFactory::remove(m);
        return false;
    }

    model_ = static_cast<ma::model::Detector*>(m);
    model_name_ = m->getName() ? m->getName() : "cvimodel";
    model_->setConfig(MA_MODEL_CFG_OPT_THRESHOLD, threshold_);
    model_->setConfig(MA_MODEL_CFG_OPT_NMS, nms_threshold_);

    const auto* inp = static_cast<const ma_img_t*>(model_->getInput());
    if (inp && inp->width > 0 && inp->height > 0) {
        input_width_ = inp->width;
        input_height_ = inp->height;
    }
    num_classes_ = 0;
    reg_max_ = 0;
    strides_.clear();
    const int32_t out_n = engine_->getOutputSize();
    std::vector<TensorShape4> shapes;
    shapes.reserve(static_cast<size_t>(std::max<int32_t>(0, out_n)));
    for (int32_t i = 0; i < out_n; ++i) {
        const auto s = engine_->getOutputShape(i);
        TensorShape4 ts;
        ts.size = s.size;
        for (int k = 0; k < 4 && k < s.size; ++k) ts.dims[k] = s.dims[k];
        shapes.push_back(ts);
    }
    std::string shape_err;
    if (!validate_yolo_head_shapes(model_name_, input_width_, input_height_, shapes,
                                   num_classes_, reg_max_, strides_, shape_err)) {
        MA_LOGE(TAG, "Invalid decoder head layout: %s", shape_err.c_str());
        ma::ModelFactory::remove(model_);
        model_ = nullptr;
        return false;
    }
    initialized_ = true;
    MA_LOGI(TAG, "Loaded %s (%dx%d, cls=%d, reg_max=%d, thr=%.2f, nms=%.2f)",
            model_name_.c_str(), input_width_, input_height_, num_classes_, reg_max_,
            threshold_, nms_threshold_);
    return true;
}

bool Detector::validate_decoder(const BackendConfig& cfg, std::string& err) const {
    if (!initialized_) { err = "detector not initialized"; return false; }
    return check_decoder_contract(cfg, model_name_, num_classes_, reg_max_, strides_, err);
}

bool Detector::set_threshold(float threshold) {
    if (!initialized_ || !model_ || !std::isfinite(threshold)) return false;
    const float next = std::max(0.0f, std::min(1.0f, threshold));
    if (model_->setConfig(MA_MODEL_CFG_OPT_THRESHOLD, next) != MA_OK) {
        MA_LOGE(TAG, "model->setConfig(threshold=%.3f) failed", next);
        return false;
    }
    threshold_ = next;
    return true;
}

bool Detector::detect(ma_img_t* img, std::vector<RawDet>& out, float& inference_ms) {
    out.clear();
    inference_ms = 0.0f;
    if (!initialized_ || !model_ || !img) return false;

    const auto t0 = std::chrono::steady_clock::now();
    const ma_err_t rc = model_->run(img);
    const auto t1 = std::chrono::steady_clock::now();
    inference_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    if (rc != MA_OK) {
        MA_LOGE(TAG, "model->run failed: %d", rc);
        return false;
    }

    const auto bboxes = model_->getResults();
    for (const auto& b : bboxes) {
        if (!std::isfinite(b.score) || b.score < threshold_) continue;
        RawDet rd;
        rd.cx = b.x;
        rd.cy = b.y;
        rd.w = b.w;
        rd.h = b.h;
        rd.score = b.score;
        rd.class_id = b.target;
        out.push_back(rd);
    }
    return true;
}

}  // namespace vision_edge

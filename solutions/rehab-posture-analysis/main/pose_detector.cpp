#include "pose_detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <forward_list>

#include <core/math/ma_math.h>
#include <core/utils/ma_nms.h>

#define TAG "RehabPose"

namespace rehab {
namespace {

inline float sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float readTensorElem(const ma_tensor_t& t, int idx) {
    if (t.type == MA_TENSOR_TYPE_F32) {
        return t.data.f32[idx];
    }
    if (t.type == MA_TENSOR_TYPE_S8) {
        return (static_cast<float>(t.data.s8[idx]) - static_cast<float>(t.quant_param.zero_point)) *
               t.quant_param.scale;
    }
    if (t.type == MA_TENSOR_TYPE_U8) {
        return (static_cast<float>(t.data.u8[idx]) - static_cast<float>(t.quant_param.zero_point)) *
               t.quant_param.scale;
    }
    return 0.0f;
}

}  // namespace

bool PoseDetector::init(const std::string& model_path) {
    MA_LOGI(TAG, "Loading pose model: %s", model_path.c_str());

    engine_ = std::make_unique<ma::engine::EngineCVI>();
    if (engine_->init() != MA_OK) {
        MA_LOGE(TAG, "Failed to initialize CVI engine");
        return false;
    }
    if (engine_->load(model_path.c_str()) != MA_OK) {
        MA_LOGE(TAG, "Failed to load model: %s", model_path.c_str());
        return false;
    }

    ma_tensor_t in = engine_->getInput(0);
    if (in.shape.size != 4) {
        MA_LOGE(TAG, "Unsupported input tensor rank: %d", in.shape.size);
        return false;
    }
    input_type_ = in.type;
    if (in.shape.dims[1] == 3) {
        is_nchw_ = true;
        input_channels_ = 3;
        input_height_ = in.shape.dims[2];
        input_width_ = in.shape.dims[3];
    } else if (in.shape.dims[3] == 3) {
        is_nchw_ = false;
        input_height_ = in.shape.dims[1];
        input_width_ = in.shape.dims[2];
        input_channels_ = 3;
    } else {
        MA_LOGE(TAG, "Unsupported input shape [%d,%d,%d,%d]",
                in.shape.dims[0], in.shape.dims[1], in.shape.dims[2], in.shape.dims[3]);
        return false;
    }

    output_count_ = engine_->getOutputSize();
    if (output_count_ == 1) {
        ma_tensor_t out = engine_->getOutput(0);
        if (out.shape.size != 3 || out.shape.dims[0] != 1) {
            MA_LOGE(TAG, "Unsupported fused output shape");
            return false;
        }
        const int c = (out.shape.dims[1] == 56 || out.shape.dims[1] == 104)
                          ? out.shape.dims[1]
                          : out.shape.dims[2];
        if (c < 8 || (c - 5) % 3 != 0) {
            MA_LOGE(TAG, "Unsupported fused output channel count: %d", c);
            return false;
        }
        num_keypoints_ = (c - 5) / 3;
    } else if (output_count_ == 9) {
        int kpt_ch = 0;
        for (int i = 0; i < 9; ++i) {
            ma_tensor_t o = engine_->getOutput(i);
            const int c = (o.shape.size == 4) ? o.shape.dims[1] : o.shape.dims[2];
            if (c != 1 && c != 64 && c % 3 == 0) {
                kpt_ch = c;
                break;
            }
        }
        if (kpt_ch <= 0) {
            MA_LOGE(TAG, "Could not determine keypoint channel count from 9-head model");
            return false;
        }
        num_keypoints_ = kpt_ch / 3;
    } else {
        MA_LOGE(TAG, "Unsupported output tensor count: %d (expected 1 or 9)", output_count_);
        return false;
    }

    MA_LOGI(TAG, "Pose model ready: in=%dx%dx%d (%s, type=%d, scale=%.6f, zp=%d), outputs=%d, keypoints=%d",
            input_channels_, input_height_, input_width_,
            is_nchw_ ? "NCHW" : "NHWC", input_type_,
            in.quant_param.scale, in.quant_param.zero_point,
            output_count_, num_keypoints_);
    initialized_ = true;
    return true;
}

void PoseDetector::setThreshold(float person_score) {
    threshold_ = std::max(0.0f, std::min(1.0f, person_score));
}

void PoseDetector::setKeypointThreshold(float kpt_score) {
    kpt_threshold_ = std::max(0.0f, std::min(1.0f, kpt_score));
}

const std::vector<Subject>& PoseDetector::detectAll(ma_img_t* img) {
    subjects_.clear();
    if (!initialized_ || engine_ == nullptr || img == nullptr || img->data == nullptr) {
        return subjects_;
    }
    if (img->width != input_width_ || img->height != input_height_) {
        MA_LOGE(TAG, "Input frame %dx%d != model %dx%d", img->width, img->height, input_width_, input_height_);
        return subjects_;
    }

    ma_tensor_t in = engine_->getInput(0);
    if (in.data.data == nullptr) return subjects_;

    const int plane_size = input_width_ * input_height_;
    const uint8_t* src = img->data;

    if (in.type == MA_TENSOR_TYPE_F32) {
        float* dst = in.data.f32;
        if (is_nchw_) {
            float* r = dst;
            float* g = dst + plane_size;
            float* b = dst + 2 * plane_size;
            for (int i = 0; i < plane_size; ++i) {
                r[i] = static_cast<float>(src[3 * i + 0]);
                g[i] = static_cast<float>(src[3 * i + 1]);
                b[i] = static_cast<float>(src[3 * i + 2]);
            }
        } else {
            for (int i = 0; i < plane_size * 3; ++i) {
                dst[i] = static_cast<float>(src[i]);
            }
        }
    } else if (in.type == MA_TENSOR_TYPE_U8) {
        uint8_t* dst = in.data.u8;
        if (is_nchw_) {
            uint8_t* r = dst;
            uint8_t* g = dst + plane_size;
            uint8_t* b = dst + 2 * plane_size;
            for (int i = 0; i < plane_size; ++i) {
                r[i] = src[3 * i + 0];
                g[i] = src[3 * i + 1];
                b[i] = src[3 * i + 2];
            }
        } else {
            std::memcpy(dst, src, static_cast<size_t>(plane_size) * 3);
        }
    } else if (in.type == MA_TENSOR_TYPE_S8) {
        int8_t lut[256];
        if (in.quant_param.zero_point == 0) {
            // TPU-MLIR symmetric INT8 input without --fuse_preprocess: [0, 255] -> [0, 127]
            for (int i = 0; i < 256; ++i) {
                const int v = static_cast<int>(std::lround((static_cast<float>(i) / 255.0f) * 127.0f));
                lut[i] = static_cast<int8_t>(std::clamp(v, -128, 127));
            }
        } else {
            for (int i = 0; i < 256; ++i) {
                lut[i] = static_cast<int8_t>(i - 128);
            }
        }
        int8_t* dst = in.data.s8;
        if (is_nchw_) {
            int8_t* r = dst;
            int8_t* g = dst + plane_size;
            int8_t* b = dst + 2 * plane_size;
            for (int i = 0; i < plane_size; ++i) {
                r[i] = lut[src[3 * i + 0]];
                g[i] = lut[src[3 * i + 1]];
                b[i] = lut[src[3 * i + 2]];
            }
        } else {
            for (int i = 0; i < plane_size * 3; ++i) {
                dst[i] = lut[src[i]];
            }
        }
    } else {
        MA_LOGE(TAG, "Unsupported input tensor type: %d", in.type);
        return subjects_;
    }

    if (engine_->run() != MA_OK) {
        MA_LOGE(TAG, "Engine run failed");
        return subjects_;
    }

    if (output_count_ == 1) {
        decodeFused(subjects_);
    } else {
        decodeRawHead9(subjects_);
    }

    std::sort(subjects_.begin(), subjects_.end(),
              [](const Subject& a, const Subject& b) { return a.score > b.score; });
    return subjects_;
}

bool PoseDetector::decodeFused(std::vector<Subject>& out) {
    ma_tensor_t t = engine_->getOutput(0);
    if (t.data.data == nullptr) return false;

    const int d1 = t.shape.dims[1];
    const int d2 = t.shape.dims[2];
    const bool channels_first = (d1 == 5 + num_keypoints_ * 3);
    const int num_ch = channels_first ? d1 : d2;
    const int num_records = channels_first ? d2 : d1;

    auto at = [&](int ch, int rec) -> float {
        const int idx = channels_first ? (ch * num_records + rec) : (rec * num_ch + ch);
        return readTensorElem(t, idx);
    };

    const float inv_w = 1.0f / static_cast<float>(input_width_);
    const float inv_h = 1.0f / static_cast<float>(input_height_);

    std::forward_list<ma_bbox_ext_t> bboxes;
    for (int i = 0; i < num_records; ++i) {
        const float score = at(4, i);
        if (score <= threshold_) continue;

        const float cx = at(0, i) * inv_w;
        const float cy = at(1, i) * inv_h;
        const float w  = at(2, i) * inv_w;
        const float h  = at(3, i) * inv_h;

        ma_bbox_ext_t b{};
        b.index = i;
        b.x = cx - w * 0.5f;
        b.y = cy - h * 0.5f;
        b.w = w;
        b.h = h;
        b.score = score;
        b.target = 0;
        bboxes.emplace_front(b);
    }

    ma::utils::nms(bboxes, threshold_nms_, threshold_, false, true);

    for (const auto& b : bboxes) {
        Subject s;
        s.box = geometry::InferBox::fromCenter(b.x + b.w * 0.5f, b.y + b.h * 0.5f, b.w, b.h, b.score);
        s.score = b.score;
        s.keypoints.resize(static_cast<size_t>(num_keypoints_));
        for (int k = 0; k < num_keypoints_; ++k) {
            const int base = 5 + k * 3;
            s.keypoints[k].x = at(base + 0, b.index);
            s.keypoints[k].y = at(base + 1, b.index);
            s.keypoints[k].conf = at(base + 2, b.index);
        }
        out.push_back(std::move(s));
    }
    return true;
}

bool PoseDetector::decodeRawHead9(std::vector<Subject>& out) {
    struct ScaleBranch {
        int gh = 0;
        int gw = 0;
        ma_tensor_t box{};
        ma_tensor_t cls{};
        ma_tensor_t kpt{};
        bool has_box = false;
        bool has_cls = false;
        bool has_kpt = false;
    };

    std::vector<ScaleBranch> scales;
    auto find_or_add = [&](int gh, int gw) -> ScaleBranch& {
        for (auto& s : scales) {
            if (s.gh == gh && s.gw == gw) return s;
        }
        scales.push_back(ScaleBranch{gh, gw});
        return scales.back();
    };

    for (int i = 0; i < 9; ++i) {
        ma_tensor_t t = engine_->getOutput(i);
        if (t.data.data == nullptr || t.shape.size != 4) return false;
        const int c = t.shape.dims[1];
        const int gh = t.shape.dims[2];
        const int gw = t.shape.dims[3];
        ScaleBranch& sb = find_or_add(gh, gw);
        if (c == 64) {
            sb.box = t;
            sb.has_box = true;
        } else if (c == 1) {
            sb.cls = t;
            sb.has_cls = true;
        } else if (c == num_keypoints_ * 3) {
            sb.kpt = t;
            sb.has_kpt = true;
        }
    }

    std::sort(scales.begin(), scales.end(),
              [](const ScaleBranch& a, const ScaleBranch& b) { return a.gh > b.gh; });

    struct RawCandidate {
        ma_bbox_ext_t bbox;
        std::vector<Keypoint> kpts;
    };
    std::vector<RawCandidate> candidates;
    std::forward_list<ma_bbox_ext_t> nms_boxes;

    constexpr int kRegMax = 16;
    const float inv_w = 1.0f / static_cast<float>(input_width_);
    const float inv_h = 1.0f / static_cast<float>(input_height_);

    for (const auto& sb : scales) {
        if (!sb.has_box || !sb.has_cls || !sb.has_kpt) continue;
        const int n = sb.gh * sb.gw;
        const float stride = static_cast<float>(input_height_) / static_cast<float>(sb.gh);

        for (int idx = 0; idx < n; ++idx) {
            const float raw_cls = readTensorElem(sb.cls, idx);
            const float score = (raw_cls < 0.0f || raw_cls > 1.0f) ? sigmoidf(raw_cls) : raw_cls;
            if (score < threshold_) continue;

            const float gx = static_cast<float>(idx % sb.gw);
            const float gy = static_cast<float>(idx / sb.gw);

            float dist[4] = {0, 0, 0, 0};
            for (int side = 0; side < 4; ++side) {
                std::array<float, kRegMax> logits{};
                float max_l = -1e30f;
                for (int r = 0; r < kRegMax; ++r) {
                    const float v = readTensorElem(sb.box, (side * kRegMax + r) * n + idx);
                    logits[r] = v;
                    if (v > max_l) max_l = v;
                }
                float sum_e = 0.0f;
                float weighted = 0.0f;
                for (int r = 0; r < kRegMax; ++r) {
                    const float e = std::exp(logits[r] - max_l);
                    sum_e += e;
                    weighted += e * static_cast<float>(r);
                }
                dist[side] = (sum_e > 0.0f) ? (weighted / sum_e) : 0.0f;
            }

            const float x1 = (gx + 0.5f - dist[0]) * stride;
            const float y1 = (gy + 0.5f - dist[1]) * stride;
            const float x2 = (gx + 0.5f + dist[2]) * stride;
            const float y2 = (gy + 0.5f + dist[3]) * stride;

            RawCandidate cand;
            cand.bbox.index = static_cast<int>(candidates.size());
            cand.bbox.x = x1 * inv_w;
            cand.bbox.y = y1 * inv_h;
            cand.bbox.w = std::max(0.0f, x2 - x1) * inv_w;
            cand.bbox.h = std::max(0.0f, y2 - y1) * inv_h;
            cand.bbox.score = score;
            cand.bbox.target = 0;

            cand.kpts.resize(static_cast<size_t>(num_keypoints_));
            for (int k = 0; k < num_keypoints_; ++k) {
                const float rx = readTensorElem(sb.kpt, (k * 3 + 0) * n + idx);
                const float ry = readTensorElem(sb.kpt, (k * 3 + 1) * n + idx);
                const float rc = readTensorElem(sb.kpt, (k * 3 + 2) * n + idx);
                cand.kpts[k].x = (rx * 2.0f + gx) * stride;
                cand.kpts[k].y = (ry * 2.0f + gy) * stride;
                cand.kpts[k].conf = sigmoidf(rc);
            }
            nms_boxes.emplace_front(cand.bbox);
            candidates.push_back(std::move(cand));
        }
    }

    ma::utils::nms(nms_boxes, threshold_nms_, threshold_, false, true);

    for (const auto& b : nms_boxes) {
        const RawCandidate& c = candidates[static_cast<size_t>(b.index)];
        Subject s;
        s.box = geometry::InferBox::fromCenter(b.x + b.w * 0.5f, b.y + b.h * 0.5f, b.w, b.h, b.score);
        s.score = b.score;
        s.keypoints = c.kpts;
        out.push_back(std::move(s));
    }
    return true;
}

}  // namespace rehab

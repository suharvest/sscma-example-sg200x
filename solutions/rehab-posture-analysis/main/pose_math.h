#ifndef _REHAB_POSE_MATH_H_
#define _REHAB_POSE_MATH_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace rehab {
namespace math {

inline float sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float decodeRawClsScore(float raw_logit) {
    return sigmoidf(raw_logit);
}

inline uint16_t floatToBf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    // Round-to-nearest-even for IEEE754 float -> bfloat16
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16ToFloat(uint16_t v) {
    const uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void normalizeRgbToF32(const uint8_t* src, float* dst, int width, int height, bool is_nchw) {
    constexpr float kInv255 = 1.0f / 255.0f;
    const int plane_size = width * height;
    if (is_nchw) {
        float* r = dst;
        float* g = dst + plane_size;
        float* b = dst + 2 * plane_size;
        for (int i = 0; i < plane_size; ++i) {
            r[i] = static_cast<float>(src[3 * i + 0]) * kInv255;
            g[i] = static_cast<float>(src[3 * i + 1]) * kInv255;
            b[i] = static_cast<float>(src[3 * i + 2]) * kInv255;
        }
    } else {
        for (int i = 0; i < plane_size * 3; ++i) {
            dst[i] = static_cast<float>(src[i]) * kInv255;
        }
    }
}

inline void normalizeRgbToBf16(const uint8_t* src, uint16_t* dst, int width, int height, bool is_nchw) {
    constexpr float kInv255 = 1.0f / 255.0f;
    const int plane_size = width * height;
    if (is_nchw) {
        uint16_t* r = dst;
        uint16_t* g = dst + plane_size;
        uint16_t* b = dst + 2 * plane_size;
        for (int i = 0; i < plane_size; ++i) {
            r[i] = floatToBf16(static_cast<float>(src[3 * i + 0]) * kInv255);
            g[i] = floatToBf16(static_cast<float>(src[3 * i + 1]) * kInv255);
            b[i] = floatToBf16(static_cast<float>(src[3 * i + 2]) * kInv255);
        }
    } else {
        for (int i = 0; i < plane_size * 3; ++i) {
            dst[i] = floatToBf16(static_cast<float>(src[i]) * kInv255);
        }
    }
}

inline void buildS8Lut(int32_t zero_point, float scale, int8_t* lut256) {
    if (zero_point == 0) {
        // TPU-MLIR symmetric INT8 input without --fuse_preprocess: [0, 255] -> [0, 1] / scale
        const float inv_scale = (scale > 0.0f && scale < 0.5f) ? (1.0f / scale) : 127.0f;
        for (int i = 0; i < 256; ++i) {
            const int v = static_cast<int>(std::lround((static_cast<float>(i) / 255.0f) * inv_scale));
            lut256[i] = static_cast<int8_t>(std::clamp(v, -128, 127));
        }
    } else {
        for (int i = 0; i < 256; ++i) {
            lut256[i] = static_cast<int8_t>(std::clamp(i + zero_point, -128, 127));
        }
    }
}

}  // namespace math
}  // namespace rehab

#endif  // _REHAB_POSE_MATH_H_

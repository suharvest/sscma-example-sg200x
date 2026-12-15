#include "../main/pose_math.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

bool approx(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

void test_f32_nchw_normalization() {
    // 2x1 RGB image: pixel0=(0, 128, 255), pixel1=(51, 102, 204)
    const uint8_t src[6] = {0, 128, 255, 51, 102, 204};
    float dst[6] = {};
    rehab::math::normalizeRgbToF32(src, dst, 2, 1, /*is_nchw=*/true);

    // R plane: [0, 51/255]
    assert(approx(dst[0], 0.0f));
    assert(approx(dst[1], 51.0f / 255.0f));
    // G plane: [128/255, 102/255]
    assert(approx(dst[2], 128.0f / 255.0f));
    assert(approx(dst[3], 102.0f / 255.0f));
    // B plane: [1.0, 204/255]
    assert(approx(dst[4], 1.0f));
    assert(approx(dst[5], 204.0f / 255.0f));

    for (float v : dst) {
        assert(v >= 0.0f && v <= 1.0f);
    }
}

void test_f32_nhwc_normalization() {
    const uint8_t src[6] = {0, 255, 127, 64, 192, 10};
    float dst[6] = {};
    rehab::math::normalizeRgbToF32(src, dst, 2, 1, /*is_nchw=*/false);

    for (int i = 0; i < 6; ++i) {
        assert(approx(dst[i], static_cast<float>(src[i]) / 255.0f));
        assert(dst[i] >= 0.0f && dst[i] <= 1.0f);
    }
}

void test_bf16_normalization() {
    const uint8_t src[3] = {0, 128, 255};
    uint16_t dst[3] = {};
    rehab::math::normalizeRgbToBf16(src, dst, 1, 1, /*is_nchw=*/true);
    assert(approx(rehab::math::bf16ToFloat(dst[0]), 0.0f, 1e-3f));
    assert(approx(rehab::math::bf16ToFloat(dst[1]), 128.0f / 255.0f, 5e-3f));
    assert(approx(rehab::math::bf16ToFloat(dst[2]), 1.0f, 1e-3f));
}

void test_s8_lut() {
    int8_t lut_sym[256];
    rehab::math::buildS8Lut(0, 1.0f / 127.0f, lut_sym);
    assert(lut_sym[0] == 0);
    assert(lut_sym[255] == 127);
    assert(lut_sym[128] == 64);

    int8_t lut_asym[256];
    rehab::math::buildS8Lut(-128, 1.0f, lut_asym);
    assert(lut_asym[0] == -128);
    assert(lut_asym[128] == 0);
    assert(lut_asym[255] == 127);
}

void test_raw_cls_sigmoid() {
    // Regression check: raw logits inside [0, 1] MUST still go through sigmoidf!
    assert(approx(rehab::math::decodeRawClsScore(0.0f), 0.5f));
    assert(approx(rehab::math::decodeRawClsScore(0.5f), 1.0f / (1.0f + std::exp(-0.5f))));
    assert(approx(rehab::math::decodeRawClsScore(1.0f), 1.0f / (1.0f + std::exp(-1.0f))));
    assert(approx(rehab::math::decodeRawClsScore(-2.0f), 1.0f / (1.0f + std::exp(2.0f))));
    assert(approx(rehab::math::decodeRawClsScore(2.0f), 1.0f / (1.0f + std::exp(-2.0f))));
}

}  // namespace

int main() {
    test_f32_nchw_normalization();
    test_f32_nhwc_normalization();
    test_bf16_normalization();
    test_s8_lut();
    test_raw_cls_sigmoid();
    std::cout << "pose_math_test: all assertions passed\n";
    return 0;
}

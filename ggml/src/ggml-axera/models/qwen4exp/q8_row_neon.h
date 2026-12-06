#pragma once

#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

// Round four fp32 lanes to bf16 bits exactly like ggml_compute_fp32_to_bf16():
// NaNs keep the payload but get the quiet bit, everything else rounds to
// nearest-even at bit 16.  The scalar helper has the same integer operations.
static inline uint16x4_t q8_bf16_from_f32x4(float32x4_t f) {
    const uint32x4_t u = vreinterpretq_u32_f32(f);
    const uint32x4_t abs = vandq_u32(u, vdupq_n_u32(0x7fffffffu));
    const uint32x4_t nan_mask = vcgtq_u32(abs, vdupq_n_u32(0x7f800000u));
    const uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
    const uint32x4_t rounded = vshrq_n_u32(
        vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7fffu), lsb)), 16);
    const uint32x4_t quiet_nan = vorrq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(64u));
    return vmovn_u32(vbslq_u32(nan_mask, quiet_nan, rounded));
}

static inline void q8_row_neon_32(const int8_t * q, float d, uint16_t * dst) {
    const int8x16_t lo8 = vld1q_s8(q);
    const int8x16_t hi8 = vld1q_s8(q + 16);
    const int16x8_t lo16 = vmovl_s8(vget_low_s8(lo8));
    const int16x8_t hi16 = vmovl_s8(vget_high_s8(lo8));
    const int16x8_t lo16b = vmovl_s8(vget_low_s8(hi8));
    const int16x8_t hi16b = vmovl_s8(vget_high_s8(hi8));
    const float32x4_t scale = vdupq_n_f32(d);
    const int16x8_t parts[4] = { lo16, hi16, lo16b, hi16b };
    for (int i = 0; i < 4; ++i) {
        const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(parts[i]))), scale);
        const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(parts[i]))), scale);
        vst1_u16(dst + i * 8, q8_bf16_from_f32x4(f0));
        vst1_u16(dst + i * 8 + 4, q8_bf16_from_f32x4(f1));
    }
}
#endif

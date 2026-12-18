#pragma once

// MXFP8 (OCP MX, E4M3 elements with one E8M0 scale per 32 consecutive inputs) quantization of BF16 weight rows.
// Scale exponent e = ceil(log2(amax / 448)), so no element saturates; elements are rounded to nearest even.

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define AXERA_MX_GROUP 32

static inline float axera_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float    f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// |x| <= 448 (finite); returns the E4M3FN bit pattern, round to nearest even.
// Uses exact IEEE-754 bit manipulation in the normal range (bit-identical to frexp/nearbyint).
static inline uint8_t axera_f32_to_e4m3(float x) {
    uint32_t ux;
    memcpy(&ux, &x, sizeof(ux));
    const uint8_t  sign  = (uint8_t) ((ux >> 24) & 0x80u);
    const uint32_t abits = ux & 0x7fffffffu;
    if (abits < 0x3c800000u) {  // |x| < 2^-6: subnormal, steps of 2^-9, 8 reaches smallest normal (0x08)
        float a;
        memcpy(&a, &abits, sizeof(a));
        const int q = (int) std::nearbyint(a * 512.0f);
        return sign | (uint8_t) q;
    }
    const uint32_t m = abits & 0x7fffffu;
    uint32_t       q = (m + 0x7ffffu + ((m >> 20) & 1u)) >> 20;  // RNE: 23 -> 3 mantissa bits
    int            E = (int) ((abits >> 23) & 0xffu) - 120;
    if (q == 8u) {
        q = 0u;
        ++E;
    }
    uint32_t code = ((uint32_t) E << 3) | q;
    if (code > 0x7eu) {  // saturate to 448 (E=15, q=6)
        code = 0x7eu;
    }
    return sign | (uint8_t) code;
}

// Exact bit-level e = clamp(ceil(log2(max(amax, 2^-126) / 448)), -127, 127) and inv = 2^-e.
// Since 448 = 1.75 * 2^8 (mantissa 0x600000), (1 + m/2^23) / 1.75 <= 1 iff m <= 0x600000.
static inline int axera_mxfp8_scale_exp(float amax, float * inv_out) {
    uint32_t abits;
    memcpy(&abits, &amax, sizeof(abits));
    abits &= 0x7fffffffu;
    int e;
    if (abits < 0x00800000u) {
        e = -127;
    } else {
        e = (int) ((abits >> 23) & 0xffu) - 135 + ((abits & 0x7fffffu) > 0x600000u ? 1 : 0);
        if (e < -127) {
            e = -127;
        } else if (e > 127) {
            e = 127;
        }
    }
    const uint32_t inv_bits = (e == 127) ? 0x00400000u : ((uint32_t) (127 - e) << 23);
    memcpy(inv_out, &inv_bits, sizeof(inv_bits));
    return e;
}

#if defined(__aarch64__)
static inline uint32x4_t axera_f32x4_to_e4m3_u32(float32x4_t x) {
    const uint32x4_t ux    = vreinterpretq_u32_f32(x);
    const uint32x4_t sign  = vshrq_n_u32(vandq_u32(ux, vdupq_n_u32(0x80000000u)), 24);
    const uint32x4_t abits = vandq_u32(ux, vdupq_n_u32(0x7fffffffu));
    const uint32x4_t issub = vcltq_u32(abits, vdupq_n_u32(0x3c800000u));

    const float32x4_t a    = vreinterpretq_f32_u32(abits);
    const uint32x4_t  qsub = vcvtnq_u32_f32(vmulq_f32(a, vdupq_n_f32(512.0f)));

    const uint32x4_t m  = vandq_u32(abits, vdupq_n_u32(0x7fffffu));
    uint32x4_t       q  = vshrq_n_u32(vaddq_u32(vaddq_u32(m, vdupq_n_u32(0x7ffffu)),
                                                vandq_u32(vshrq_n_u32(m, 20), vdupq_n_u32(1u))), 20);
    int32x4_t        E  = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(abits, 23)), vdupq_n_s32(120));
    const uint32x4_t ov = vceqq_u32(q, vdupq_n_u32(8u));
    q                   = vbicq_u32(q, ov);
    E                   = vsubq_s32(E, vreinterpretq_s32_u32(ov));  // ov == -1 when true => E + 1
    const uint32x4_t cn = vminq_u32(vorrq_u32(vshlq_n_u32(vreinterpretq_u32_s32(E), 3), q), vdupq_n_u32(0x7eu));

    return vorrq_u32(sign, vbslq_u32(issub, qsub, cn));
}

static inline uint8x16_t axera_pack_e4m3_16(uint32x4_t a, uint32x4_t b, uint32x4_t c, uint32x4_t d) {
    const uint16x8_t ab = vcombine_u16(vmovn_u32(a), vmovn_u32(b));
    const uint16x8_t cd = vcombine_u16(vmovn_u32(c), vmovn_u32(d));
    return vcombine_u8(vmovn_u16(ab), vmovn_u16(cd));
}
#endif

// one row of K float values -> K e4m3 bytes and K / 32 e8m0 scales
static inline void axera_quantize_row_mxfp8_f32(const float * src, uint8_t * q, uint8_t * scale, int64_t K) {
    for (int64_t g = 0; g < K / AXERA_MX_GROUP; ++g) {
        const float * s = src + g * AXERA_MX_GROUP;
        uint8_t *     o = q + g * AXERA_MX_GROUP;
#if defined(__aarch64__)
        float32x4_t v0 = vld1q_f32(s + 0),  v1 = vld1q_f32(s + 4);
        float32x4_t v2 = vld1q_f32(s + 8),  v3 = vld1q_f32(s + 12);
        float32x4_t v4 = vld1q_f32(s + 16), v5 = vld1q_f32(s + 20);
        float32x4_t v6 = vld1q_f32(s + 24), v7 = vld1q_f32(s + 28);
        float32x4_t mx = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                                   vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
        mx             = vmaxq_f32(mx, vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                                                 vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7))));
        const float amax = vmaxvq_f32(mx);
        float       inv;
        const int   e = axera_mxfp8_scale_exp(amax, &inv);
        scale[g]      = (uint8_t) (e + 127);
        const float32x4_t vinv = vdupq_n_f32(inv);
        vst1q_u8(o + 0, axera_pack_e4m3_16(axera_f32x4_to_e4m3_u32(vmulq_f32(v0, vinv)),
                                           axera_f32x4_to_e4m3_u32(vmulq_f32(v1, vinv)),
                                           axera_f32x4_to_e4m3_u32(vmulq_f32(v2, vinv)),
                                           axera_f32x4_to_e4m3_u32(vmulq_f32(v3, vinv))));
        vst1q_u8(o + 16, axera_pack_e4m3_16(axera_f32x4_to_e4m3_u32(vmulq_f32(v4, vinv)),
                                            axera_f32x4_to_e4m3_u32(vmulq_f32(v5, vinv)),
                                            axera_f32x4_to_e4m3_u32(vmulq_f32(v6, vinv)),
                                            axera_f32x4_to_e4m3_u32(vmulq_f32(v7, vinv))));
#else
        float amax = 0.0f;
        for (int i = 0; i < AXERA_MX_GROUP; ++i) {
            amax = std::fmax(amax, std::fabs(s[i]));
        }
        float     inv;
        const int e = axera_mxfp8_scale_exp(amax, &inv);
        scale[g]    = (uint8_t) (e + 127);
        for (int i = 0; i < AXERA_MX_GROUP; ++i) {
            o[i] = axera_f32_to_e4m3(s[i] * inv);
        }
#endif
    }
}

// one row of K bf16 values -> K e4m3 bytes and K / 32 e8m0 scales (direct register conversion, no f32 buffer)
static inline void axera_quantize_row_mxfp8_bf16(const uint16_t * src, uint8_t * q, uint8_t * scale, int64_t K) {
    for (int64_t g = 0; g < K / AXERA_MX_GROUP; ++g) {
        const uint16_t * s = src + g * AXERA_MX_GROUP;
        uint8_t *        o = q + g * AXERA_MX_GROUP;
#if defined(__aarch64__)
        const uint16x8_t h0 = vld1q_u16(s + 0),  h1 = vld1q_u16(s + 8);
        const uint16x8_t h2 = vld1q_u16(s + 16), h3 = vld1q_u16(s + 24);
        const uint16x8_t mask = vdupq_n_u16(0x7fffu);
        const uint16x8_t am0  = vmaxq_u16(vandq_u16(h0, mask), vandq_u16(h1, mask));
        const uint16x8_t am1  = vmaxq_u16(vandq_u16(h2, mask), vandq_u16(h3, mask));
        const uint16_t   m16  = vmaxvq_u16(vmaxq_u16(am0, am1));
        const float      amax = axera_bf16_to_f32(m16);
        float            inv;
        const int        e    = axera_mxfp8_scale_exp(amax, &inv);
        scale[g]              = (uint8_t) (e + 127);
        const float32x4_t vinv = vdupq_n_f32(inv);
        const float32x4_t v0   = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h0)), 16));
        const float32x4_t v1   = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h0)), 16));
        const float32x4_t v2   = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h1)), 16));
        const float32x4_t v3   = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h1)), 16));
        const float32x4_t v4   = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h2)), 16));
        const float32x4_t v5   = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h2)), 16));
        const float32x4_t v6   = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h3)), 16));
        const float32x4_t v7   = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h3)), 16));
        vst1q_u8(o + 0, axera_pack_e4m3_16(axera_f32x4_to_e4m3_u32(vmulq_f32(v0, vinv)),
                                           axera_f32x4_to_e4m3_u32(vmulq_f32(v1, vinv)),
                                           axera_f32x4_to_e4m3_u32(vmulq_f32(v2, vinv)),
                                           axera_f32x4_to_e4m3_u32(vmulq_f32(v3, vinv))));
        vst1q_u8(o + 16, axera_pack_e4m3_16(axera_f32x4_to_e4m3_u32(vmulq_f32(v4, vinv)),
                                            axera_f32x4_to_e4m3_u32(vmulq_f32(v5, vinv)),
                                            axera_f32x4_to_e4m3_u32(vmulq_f32(v6, vinv)),
                                            axera_f32x4_to_e4m3_u32(vmulq_f32(v7, vinv))));
#else
        uint16_t m16 = 0;
        for (int i = 0; i < AXERA_MX_GROUP; ++i) {
            const uint16_t a = s[i] & 0x7fffu;
            if (a > m16) {
                m16 = a;
            }
        }
        float     inv;
        const int e = axera_mxfp8_scale_exp(axera_bf16_to_f32(m16), &inv);
        scale[g]    = (uint8_t) (e + 127);
        for (int i = 0; i < AXERA_MX_GROUP; ++i) {
            o[i] = axera_f32_to_e4m3(axera_bf16_to_f32(s[i]) * inv);
        }
#endif
    }
}

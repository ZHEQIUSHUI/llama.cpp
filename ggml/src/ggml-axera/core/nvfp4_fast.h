// Header-only, BSP-free fast NVFP4 unpack and BF16 -> NVFP4 quantization primitives (scalar + ARM64 NEON).
// Shared by core/quant.cpp and models/qwen4exp/qwen4exp_gguf_banks.cpp (including standalone host verification).
#pragma once

#include "mx.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline float axera_e4m3_to_f32_fast(uint8_t b) {
    static const std::array<float, 128> lut = [] {
        std::array<float, 128> t{};
        for (int i = 0; i < 128; ++i) {
            const int e = (i >> 3) & 15;
            const int m = i & 7;
            t[i] = (e == 0) ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
        }
        return t;
    }();
    return (b & 0x80u) ? -lut[b & 0x7fu] : lut[b & 0x7fu];
}

// Branchless nearest-even E2M1 code (thresholds midway between {0, 0.5, 1, 1.5, 2, 3, 4, 6}; ties to even index).
static inline uint8_t axera_f32_to_e2m1_fast(float x) {
    const float a    = std::fabs(x);
    const int   best = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) +
                       (a > 5.0f);
    return (uint8_t) (best | (x < 0.0f ? 8 : 0));
}

#if defined(__aarch64__)
static inline void axera_e2m1_16_fast(const float * b, float ds, uint8_t * qr) {
    const float32x4_t vds   = vdupq_n_f32(ds);
    const float32x4_t zero  = vdupq_n_f32(0.0f);
    const float32x4_t t025  = vdupq_n_f32(0.25f);
    const float32x4_t t075  = vdupq_n_f32(0.75f);
    const float32x4_t t125  = vdupq_n_f32(1.25f);
    const float32x4_t t175  = vdupq_n_f32(1.75f);
    const float32x4_t t250  = vdupq_n_f32(2.5f);
    const float32x4_t t350  = vdupq_n_f32(3.5f);
    const float32x4_t t500  = vdupq_n_f32(5.0f);
    const uint32x4_t  eight = vdupq_n_u32(8);
    for (int j = 0; j < 4; ++j) {
        const float32x4_t x = vdivq_f32(vld1q_f32(b + 4 * j), vds);
        const float32x4_t a = vabsq_f32(x);
        uint32x4_t        m = vcgtq_f32(a, t025);
        m                   = vaddq_u32(m, vcgeq_f32(a, t075));
        m                   = vaddq_u32(m, vcgtq_f32(a, t125));
        m                   = vaddq_u32(m, vcgeq_f32(a, t175));
        m                   = vaddq_u32(m, vcgtq_f32(a, t250));
        m                   = vaddq_u32(m, vcgeq_f32(a, t350));
        m                   = vaddq_u32(m, vcgtq_f32(a, t500));
        uint32x4_t idx      = vsubq_u32(vdupq_n_u32(0), m);
        idx                 = vaddq_u32(idx, vandq_u32(vcltq_f32(x, zero), eight));
        uint32_t v[4];
        vst1q_u32(v, idx);
        qr[2 * j]     = (uint8_t) (v[0] | (v[1] << 4));
        qr[2 * j + 1] = (uint8_t) (v[2] | (v[3] << 4));
    }
}
#endif

// 16 floats -> 8 pair-major NVFP4 code bytes + 1 E4M3 block scale, given tensor global scale2.
static inline void axera_nvfp4_block16_fast(const float * b, float scale2, uint8_t * qr, uint8_t * sr) {
#if defined(__aarch64__)
    float32x4_t bm4 = vabsq_f32(vld1q_f32(b));
    bm4             = vmaxq_f32(bm4, vabsq_f32(vld1q_f32(b + 4)));
    bm4             = vmaxq_f32(bm4, vabsq_f32(vld1q_f32(b + 8)));
    bm4             = vmaxq_f32(bm4, vabsq_f32(vld1q_f32(b + 12)));
    const float bm  = vmaxvq_f32(bm4);
#else
    float bm = 0.0f;
    for (int i = 0; i < 16; ++i) {
        bm = std::fmax(bm, std::fabs(b[i]));
    }
#endif
    const uint8_t sb = axera_f32_to_e4m3(bm / (6.0f * scale2));
    *sr              = sb;
    const float ds   = axera_e4m3_to_f32_fast(sb) * scale2;
    if (!ds) {
        memset(qr, 0, 8);
        return;
    }
#if defined(__aarch64__)
    axera_e2m1_16_fast(b, ds, qr);
#else
    for (int i = 0; i < 16; i += 2) {
        const uint8_t a = axera_f32_to_e2m1_fast(b[i] / ds);
        const uint8_t c = axera_f32_to_e2m1_fast(b[i + 1] / ds);
        qr[i / 2]       = (uint8_t) (a | (c << 4));
    }
#endif
}

// Unpack one GGML NVFP4 row (K/64 super-blocks of 36 B: 4 E4M3 scales + 32 nibble bytes)
// into pair-major codes [K/2] and E4M3 scales [K/16].
static inline void axera_unpack_nvfp4_row_fast(const uint8_t * src, int64_t K, uint8_t * dq, uint8_t * ds) {
    const int64_t nsb = K / 64;
#if defined(__aarch64__)
    const uint8x8_t mask0f = vdup_n_u8(0x0fu);
    for (int64_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = src + (size_t) sb * 36;
        uint32_t        sc4;
        memcpy(&sc4, blk, 4);
        memcpy(ds + (size_t) sb * 4, &sc4, 4);
        uint8_t * out = dq + (size_t) sb * 32;
        for (int h = 0; h < 2; ++h) {
            const uint8x8x2_t p   = vld2_u8(blk + 4 + h * 16);
            const uint8x8_t   lo  = vbsl_u8(mask0f, p.val[0], vshl_n_u8(p.val[1], 4));
            const uint8x8_t   hi  = vbsl_u8(mask0f, vshr_n_u8(p.val[0], 4), p.val[1]);
            const uint32x2_t  l32 = vreinterpret_u32_u8(lo);
            const uint32x2_t  h32 = vreinterpret_u32_u8(hi);
            const uint8x8_t   o0  = vreinterpret_u8_u32(vzip1_u32(l32, h32));
            const uint8x8_t   o1  = vreinterpret_u8_u32(vzip2_u32(l32, h32));
            vst1q_u8(out + h * 16, vcombine_u8(o0, o1));
        }
    }
#else
    for (int64_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * blk = src + (size_t) sb * 36;
        memcpy(ds + (size_t) sb * 4, blk, 4);
        uint8_t * out = dq + (size_t) sb * 32;
        for (int sub = 0; sub < 4; ++sub) {
            const uint8_t * b = blk + 4 + sub * 8;
            uint8_t *       o = out + sub * 8;
            for (int j = 0; j < 4; ++j) {
                o[j]     = (uint8_t) ((b[2 * j] & 0x0f) | ((b[2 * j + 1] & 0x0f) << 4));
                o[4 + j] = (uint8_t) ((b[2 * j] >> 4) | (b[2 * j + 1] & 0xf0));
            }
        }
    }
#endif
}

// Exact bit-level max(|x|) over n BF16 elements (assumes finite values).
static inline float axera_bf16_amax_fast(const uint16_t * src, int64_t n) {
    uint16_t m16 = 0;
    int64_t  i   = 0;
#if defined(__aarch64__)
    const uint16x8_t mask = vdupq_n_u16(0x7fffu);
    uint16x8_t       acc0 = vdupq_n_u16(0);
    uint16x8_t       acc1 = vdupq_n_u16(0);
    for (; i + 16 <= n; i += 16) {
        acc0 = vmaxq_u16(acc0, vandq_u16(vld1q_u16(src + i), mask));
        acc1 = vmaxq_u16(acc1, vandq_u16(vld1q_u16(src + i + 8), mask));
    }
    m16 = vmaxvq_u16(vmaxq_u16(acc0, acc1));
#endif
    for (; i < n; ++i) {
        const uint16_t a = src[i] & 0x7fffu;
        if (a > m16) {
            m16 = a;
        }
    }
    return axera_bf16_to_f32(m16);
}

// Direct BF16 row -> NVFP4 codes [K/2] & E4M3 scales [K/16] with optional 16-col block permutation.
static inline void axera_quantize_nvfp4_bf16_row_fast(const uint16_t * src, int64_t K, float scale2, uint8_t * dq,
                                                      uint8_t * ds, const int64_t * blk_src = nullptr) {
    for (int64_t g = 0; g < K / 16; ++g) {
        const int64_t    sg = blk_src ? blk_src[g] : g;
        const uint16_t * p  = src + (size_t) sg * 16;
        float            b[16];
#if defined(__aarch64__)
        const uint16x8_t h0 = vld1q_u16(p);
        const uint16x8_t h1 = vld1q_u16(p + 8);
        vst1q_f32(b + 0,  vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h0)), 16)));
        vst1q_f32(b + 4,  vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h0)), 16)));
        vst1q_f32(b + 8,  vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(h1)), 16)));
        vst1q_f32(b + 12, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(h1)), 16)));
#else
        for (int i = 0; i < 16; ++i) {
            b[i] = axera_bf16_to_f32(p[i]);
        }
#endif
        axera_nvfp4_block16_fast(b, scale2, dq + g * 8, ds + g);
    }
}

// Round-to-nearest-even F32 -> BF16 (matches ggml_fp32_to_bf16_row / PyTorch BF16 cast bit-for-bit).
static inline uint16_t axera_f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

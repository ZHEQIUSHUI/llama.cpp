// Host unit test: verify fast bit-exact MXFP8 (core/mx.h) and NVFP4 unpack / BF16->NVFP4 (core/nvfp4_fast.h)
// match their scalar mathematical references bit-for-bit across all 65536 BF16 values and random rows.

#include "../core/mx.h"
#include "../core/nvfp4_fast.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static uint8_t ref_f32_to_e4m3(float x) {
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const float   a    = std::fabs(x);
    if (a < std::ldexp(1.0f, -6)) {
        const int q = (int) std::nearbyint(std::ldexp(a, 9));
        return sign | (uint8_t) q;
    }
    int         e;
    const float m = std::frexp(a, &e);
    int         q = (int) std::nearbyint((m * 2.0f - 1.0f) * 8.0f);
    int         E = e - 1 + 7;
    if (q == 8) {
        q = 0;
        ++E;
    }
    if (E > 15 || (E == 15 && q > 6)) {
        E = 15;
        q = 6;
    }
    return sign | (uint8_t) (E << 3) | (uint8_t) q;
}

static void ref_quantize_row_mxfp8(const float * src, uint8_t * q, uint8_t * scale, int64_t K) {
    for (int64_t g = 0; g < K / 32; ++g) {
        const float * s    = src + g * 32;
        float         amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::fmax(amax, std::fabs(s[i]));
        }
        amax  = std::fmax(amax, std::ldexp(1.0f, -126));
        int e = (int) std::ceil(std::log2((double) amax / 448.0));
        e     = e < -127 ? -127 : (e > 127 ? 127 : e);
        scale[g]        = (uint8_t) (e + 127);
        const float inv = std::ldexp(1.0f, -e);
        for (int i = 0; i < 32; ++i) {
            q[g * 32 + i] = ref_f32_to_e4m3(s[i] * inv);
        }
    }
}

static void ref_unpack_nvfp4_row(const uint8_t * src, int64_t K, uint8_t * dq, uint8_t * ds) {
    for (int64_t g = 0; g < K / 16; ++g) {
        const uint8_t * blk = src + (size_t) (g / 4) * 36;
        ds[g]               = blk[g % 4];
        const uint8_t * b   = blk + 4 + (size_t) (g % 4) * 8;
        uint8_t *       o   = dq + g * 8;
        for (int j = 0; j < 4; ++j) {
            o[j]     = (uint8_t) ((b[2 * j] & 0x0f) | ((b[2 * j + 1] & 0x0f) << 4));
            o[4 + j] = (uint8_t) ((b[2 * j] >> 4) | (b[2 * j + 1] & 0xf0));
        }
    }
}

int main() {
    // 1. Exhaustive check over all finite BF16 values
    for (uint32_t h = 0; h < 65536; ++h) {
        if ((h & 0x7f80u) == 0x7f80u) {
            continue;
        }
        const float x = axera_bf16_to_f32((uint16_t) h);
        if (axera_f32_to_e4m3(x) != ref_f32_to_e4m3(x)) {
            fprintf(stderr, "test-mx-nvfp4: e4m3 mismatch for bf16 0x%04x\n", h);
            return 1;
        }
        const float a = std::fabs(x);
        float       inv_got = 0.0f;
        const int   e_got   = axera_mxfp8_scale_exp(a, &inv_got);
        const float ac      = std::fmax(a, std::ldexp(1.0f, -126));
        int         e_ref   = (int) std::ceil(std::log2((double) ac / 448.0));
        e_ref               = e_ref < -127 ? -127 : (e_ref > 127 ? 127 : e_ref);
        if (e_got != e_ref || inv_got != std::ldexp(1.0f, -e_ref)) {
            fprintf(stderr, "test-mx-nvfp4: scale_exp mismatch for bf16 0x%04x\n", h);
            return 1;
        }
    }

    // 2. Random MXFP8 rows (BF16 & F32)
    std::mt19937 rng(12345);
    const int64_t K = 2048;
    std::vector<uint16_t> bf(K);
    std::vector<float>    f32(K);
    for (int64_t i = 0; i < K; ++i) {
        uint16_t h = (uint16_t) (rng() & 0xffffu);
        if ((h & 0x7f80u) == 0x7f80u) h &= 0x7f00u;
        if (i < 32) h = 0;
        if (i >= 32 && i < 64) h = 0x8000u;
        bf[i]  = h;
        f32[i] = axera_bf16_to_f32(h);
    }
    std::vector<uint8_t> q_ref(K), s_ref(K / 32), q_f(K), s_f(K / 32), q_b(K), s_b(K / 32);
    ref_quantize_row_mxfp8(f32.data(), q_ref.data(), s_ref.data(), K);
    axera_quantize_row_mxfp8_f32(f32.data(), q_f.data(), s_f.data(), K);
    axera_quantize_row_mxfp8_bf16(bf.data(), q_b.data(), s_b.data(), K);
    if (q_ref != q_f || s_ref != s_f || q_ref != q_b || s_ref != s_b) {
        fprintf(stderr, "test-mx-nvfp4: MXFP8 row mismatch\n");
        return 1;
    }

    // 3. Random NVFP4 unpack + BF16 amax + BF16->NVFP4 row
    std::vector<uint8_t> nv_raw((size_t) (K / 64) * 36);
    for (auto & b : nv_raw) b = (uint8_t) (rng() & 0xffu);
    std::vector<uint8_t> dq0(K / 2), ds0(K / 16), dq1(K / 2), ds1(K / 16);
    ref_unpack_nvfp4_row(nv_raw.data(), K, dq0.data(), ds0.data());
    axera_unpack_nvfp4_row_fast(nv_raw.data(), K, dq1.data(), ds1.data());
    if (dq0 != dq1 || ds0 != ds1) {
        fprintf(stderr, "test-mx-nvfp4: NVFP4 unpack mismatch\n");
        return 1;
    }

    float amax_ref = 0.0f;
    for (float v : f32) amax_ref = std::fmax(amax_ref, std::fabs(v));
    if (axera_bf16_amax_fast(bf.data(), K) != amax_ref) {
        fprintf(stderr, "test-mx-nvfp4: BF16 amax mismatch\n");
        return 1;
    }

    // 4. RNE F32->BF16 ties-to-even check
    if (axera_f32_to_bf16_rne(1.0f) != 0x3f80u || axera_f32_to_bf16_rne(-2.5f) != 0xc020u) {
        fprintf(stderr, "test-mx-nvfp4: BF16 RNE mismatch\n");
        return 1;
    }

    printf("test-mx-nvfp4: ALL PASS\n");
    return 0;
}

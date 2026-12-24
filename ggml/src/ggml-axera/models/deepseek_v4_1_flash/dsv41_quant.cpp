#include "dsv41_plan.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace axera {

namespace {

inline float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    float val = 0.0f;
    if (e == 0) {
        val = std::ldexp(static_cast<float>(m), -9);
    } else if (e == 15 && m == 7) {
        return 0.0f;
    } else {
        val = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
    }
    return s ? -val : val;
}

inline uint8_t encode_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float   av   = std::fabs(v);
    uint8_t       c    = 0;
    if (av > 5.00f) c = 7;
    else if (av >= 3.50f) c = 6;
    else if (av > 2.50f) c = 5;
    else if (av >= 1.75f) c = 4;
    else if (av > 1.25f) c = 3;
    else if (av >= 0.75f) c = 2;
    else if (av > 0.25f) c = 1;
    return static_cast<uint8_t>(sign | c);
}

}  // namespace

namespace {

constexpr float kE2M1Mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

struct pack_luts {
    std::array<float, 256> fp8_f32{};
    std::array<float, 256> byte_max_e2m1{};

    pack_luts() {
        for (int b = 0; b < 256; ++b) {
            fp8_f32[(size_t) b]       = fp8_e4m3_to_f32(static_cast<uint8_t>(b));
            const float m0            = kE2M1Mag[b & 0x07];
            const float m1            = kE2M1Mag[(b >> 4) & 0x07];
            byte_max_e2m1[(size_t) b] = (m0 > m1) ? m0 : m1;
        }
    }
};

inline const pack_luts & get_pack_luts() {
    static const pack_luts kLuts;
    return kLuts;
}

inline uint8_t encode_e2m1_mag(float av) {
    return static_cast<uint8_t>((av > 0.25f) + (av >= 0.75f) + (av > 1.25f) + (av >= 1.75f) +
                                (av > 2.50f) + (av >= 3.50f) + (av > 5.00f));
}

// Bit-exact IEEE-754 replacement for ceil(log2(double(amax / max_repr))) + ldexp(1.0f, -exp_i).
inline uint8_t compute_e8m0_scale_fast(float amax, float max_repr, float & inv_scale_out) {
    if (amax == 0.0f) {
        inv_scale_out = 1.0f;
        return 127u;
    }
    const double ratio = static_cast<double>(amax / max_repr);
    uint64_t     bits  = 0;
    std::memcpy(&bits, &ratio, sizeof(bits));
    int exp_i = static_cast<int>((bits >> 52) & 0x7FFu) - 1023;
    if ((bits & 0x000FFFFFFFFFFFFFULL) != 0ULL) {
        ++exp_i;
    }
    if (exp_i < -127) exp_i = -127;
    if (exp_i > 127) exp_i = 127;
    const uint32_t inv_bits = (exp_i == 127) ? 0x00400000u : (static_cast<uint32_t>(127 - exp_i) << 23);
    std::memcpy(&inv_scale_out, &inv_bits, sizeof(inv_scale_out));
    return static_cast<uint8_t>(exp_i + 127);
}

inline void build_e2m1_nibble_map(float scale, uint8_t map[16]) {
    map[0] = 0u;
    map[8] = 0u;
    const float af = std::fabs(scale);
    if (af == 0.0f) {
        std::memset(map, 0, 16);
        return;
    }
    const uint8_t sgn = (scale < 0.0f) ? 8u : 0u;
    for (int m = 1; m < 8; ++m) {
        const uint8_t c = encode_e2m1_mag(kE2M1Mag[m] * af);
        map[m]          = static_cast<uint8_t>(c | sgn);
        map[m + 8]      = static_cast<uint8_t>(c | (sgn ^ 8u));
    }
}

template <typename Fn>
inline void parallel_for_rows(int64_t rows, int64_t work_elems, Fn && fn) {
    const int nt = dsv41_load_threads();
    if (nt <= 1 || rows < 64 || work_elems < (1LL << 20)) {
        fn(0, rows);
        return;
    }
    const int n_workers = static_cast<int>(std::min<int64_t>(nt, rows));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_workers - 1));
    for (int t = 1; t < n_workers; ++t) {
        const int64_t r0 = (rows * t) / n_workers;
        const int64_t r1 = (rows * (t + 1)) / n_workers;
        threads.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    fn(0, rows / n_workers);
    for (auto & th : threads) th.join();
}

}  // namespace

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static void nvfp4_g16_to_mxfp4_g32_avx2(const uint8_t *   packed_in,
                                        const uint8_t *   scale_fp8,
                                        float             scale2,
                                        uint8_t *         packed_out,
                                        uint8_t *         scale_e8m0_out,
                                        int64_t           rows,
                                        int64_t           half_cols,
                                        int64_t           scale_cols,
                                        const pack_luts & luts) {
    const int64_t g32    = (half_cols * 2) / 32;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i mask07 = _mm_set1_epi8(0x07);
    const __m256  vmag   = _mm256_loadu_ps(kE2M1Mag);
    const __m256  vt1 = _mm256_set1_ps(0.25f), vt2 = _mm256_set1_ps(0.75f);
    const __m256  vt3 = _mm256_set1_ps(1.25f), vt4 = _mm256_set1_ps(1.75f);
    const __m256  vt5 = _mm256_set1_ps(2.50f), vt6 = _mm256_set1_ps(3.50f);
    const __m256  vt7 = _mm256_set1_ps(5.00f);

    auto build_map = [&](float s) __attribute__((target("avx2"))) -> __m128i {
        const float af = std::fabs(s);
        if (af == 0.0f) return _mm_setzero_si128();
        const __m256 v = _mm256_mul_ps(vmag, _mm256_set1_ps(af));
        __m256i      c = _mm256_setzero_si256();
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt1, _CMP_GT_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt2, _CMP_GE_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt3, _CMP_GT_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt4, _CMP_GE_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt5, _CMP_GT_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt6, _CMP_GE_OQ)));
        c = _mm256_sub_epi32(c, _mm256_castps_si256(_mm256_cmp_ps(v, vt7, _CMP_GT_OQ)));
        const __m128i lo4 = _mm256_castsi256_si128(c);
        const __m128i hi4 = _mm256_extracti128_si256(c, 1);
        const __m128i p16 = _mm_packus_epi32(lo4, hi4);
        const __m128i p8  = _mm_packus_epi16(p16, p16);
        const char    sp  = (s < 0.0f) ? static_cast<char>(8) : static_cast<char>(0);
        const char    sn  = static_cast<char>(sp ^ 8);
        const __m128i sm  = _mm_setr_epi8(0, sp, sp, sp, sp, sp, sp, sp, 0, sn, sn, sn, sn, sn, sn, sn);
        return _mm_or_si128(p8, sm);
    };

    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * pin  = packed_in + r * half_cols;
        const uint8_t * sin  = scale_fp8 + r * scale_cols;
        uint8_t *       pout = packed_out + r * half_cols;
        uint8_t *       sout = scale_e8m0_out + r * g32;
        for (int64_t g = 0; g < g32; ++g) {
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(pin + g * 16));
            const __m128i lo  = _mm_and_si128(v16, mask0f);
            const __m128i hi  = _mm_and_si128(_mm_srli_epi16(v16, 4), mask0f);
            __m128i       m   = _mm_max_epu8(_mm_and_si128(lo, mask07), _mm_and_si128(hi, mask07));
            m                 = _mm_max_epu8(m, _mm_srli_epi64(m, 32));
            m                 = _mm_max_epu8(m, _mm_srli_epi64(m, 16));
            m                 = _mm_max_epu8(m, _mm_srli_epi64(m, 8));
            const int idx0    = _mm_extract_epi8(m, 0);
            const int idx1    = _mm_extract_epi8(m, 8);

            const uint8_t sc0_b = sin[g * 2];
            const uint8_t sc1_b = sin[g * 2 + 1];
            const float   s0    = luts.fp8_f32[sc0_b] * scale2;
            const float   s1    = luts.fp8_f32[sc1_b] * scale2;
            const float   a0    = kE2M1Mag[idx0] * std::fabs(s0);
            const float   a1    = kE2M1Mag[idx1] * std::fabs(s1);
            const float   amax  = (a0 > a1) ? a0 : a1;

            float inv_s = 1.0f;
            sout[g]     = compute_e8m0_scale_fast(amax, 6.0f, inv_s);

            const __m128i vmap0 = build_map(s0 * inv_s);
            __m128i       qlo, qhi;
            if (sc0_b == sc1_b) {
                qlo = _mm_shuffle_epi8(vmap0, lo);
                qhi = _mm_shuffle_epi8(vmap0, hi);
            } else {
                const __m128i vmap1 = build_map(s1 * inv_s);
                qlo = _mm_blend_epi32(_mm_shuffle_epi8(vmap0, lo), _mm_shuffle_epi8(vmap1, lo), 0x0C);
                qhi = _mm_blend_epi32(_mm_shuffle_epi8(vmap0, hi), _mm_shuffle_epi8(vmap1, hi), 0x0C);
            }
            const __m128i res = _mm_or_si128(qlo, _mm_slli_epi16(qhi, 4));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(pout + g * 16), res);
        }
    }
}
#endif

void dsv41_nvfp4_g16_to_mxfp4_g32(const uint8_t * packed_in,
                                  const uint8_t * scale_fp8,
                                  float           scale2,
                                  uint8_t *       packed_out,
                                  uint8_t *       scale_e8m0_out,
                                  int64_t         rows,
                                  int64_t         half_cols,
                                  int64_t         scale_cols) {
    if (!packed_in || !scale_fp8 || !packed_out || !scale_e8m0_out || rows <= 0 || half_cols <= 0 || scale_cols <= 0) {
        return;
    }
    const int64_t width  = half_cols * 2;
    const int64_t g32    = width / 32;
    const int64_t grp_in = width / scale_cols;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (grp_in == 16 && __builtin_cpu_supports("avx2")) {
        nvfp4_g16_to_mxfp4_g32_avx2(packed_in, scale_fp8, scale2, packed_out, scale_e8m0_out,
                                    rows, half_cols, scale_cols, get_pack_luts());
        return;
    }
#endif
    const auto & luts = get_pack_luts();
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t * pin  = packed_in + r * half_cols;
        const uint8_t * sin  = scale_fp8 + r * scale_cols;
        uint8_t *       pout = packed_out + r * half_cols;
        uint8_t *       sout = scale_e8m0_out + r * g32;

        if (grp_in == 16) {
            for (int64_t g = 0; g < g32; ++g) {
                const uint8_t * p0 = pin + g * 16;
                uint8_t *       q0 = pout + g * 16;
                const float     s0 = luts.fp8_f32[sin[g * 2]] * scale2;
                const float     s1 = luts.fp8_f32[sin[g * 2 + 1]] * scale2;

                float max_m0 = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    const float m = luts.byte_max_e2m1[p0[i]];
                    if (m > max_m0) max_m0 = m;
                }
                float max_m1 = 0.0f;
                for (int i = 8; i < 16; ++i) {
                    const float m = luts.byte_max_e2m1[p0[i]];
                    if (m > max_m1) max_m1 = m;
                }
                const float a0   = max_m0 * std::fabs(s0);
                const float a1   = max_m1 * std::fabs(s1);
                const float amax = (a0 > a1) ? a0 : a1;

                float inv_s = 1.0f;
                sout[g]     = compute_e8m0_scale_fast(amax, 6.0f, inv_s);

                uint8_t map0[16];
                uint8_t map1[16];
                build_e2m1_nibble_map(s0 * inv_s, map0);
                build_e2m1_nibble_map(s1 * inv_s, map1);
                for (int i = 0; i < 8; ++i) {
                    const uint8_t b = p0[i];
                    q0[i]           = static_cast<uint8_t>((map0[b >> 4] << 4) | map0[b & 0x0Fu]);
                }
                for (int i = 8; i < 16; ++i) {
                    const uint8_t b = p0[i];
                    q0[i]           = static_cast<uint8_t>((map1[b >> 4] << 4) | map1[b & 0x0Fu]);
                }
            }
        } else {
            for (int64_t g = 0; g < g32; ++g) {
                const uint8_t * p0 = pin + g * 16;
                uint8_t *       q0 = pout + g * 16;
                const float     s0 = luts.fp8_f32[sin[g]] * scale2;
                float           max_m = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const float m = luts.byte_max_e2m1[p0[i]];
                    if (m > max_m) max_m = m;
                }
                float inv_s = 1.0f;
                sout[g]     = compute_e8m0_scale_fast(max_m * std::fabs(s0), 6.0f, inv_s);
                uint8_t map0[16];
                build_e2m1_nibble_map(s0 * inv_s, map0);
                for (int i = 0; i < 16; ++i) {
                    const uint8_t b = p0[i];
                    q0[i]           = static_cast<uint8_t>((map0[b >> 4] << 4) | map0[b & 0x0Fu]);
                }
            }
        }
    }
}


namespace {

inline float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float    f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint8_t encode_fp8_e4m3fn(float v) {
    const uint8_t sign = (v < 0.0f) ? 0x80u : 0x00u;
    float av = std::fabs(v);
    if (!(av > 0.0f)) return sign;
    if (av > 448.0f) av = 448.0f;
    int exp2 = 0;
    float m = std::frexp(av, &exp2);  // av = m * 2^exp2, m in [0.5, 1)
    int e = exp2 - 1 + 7;             // unbiased exp = exp2 - 1, bias = 7
    if (e <= 0) {
        int q = static_cast<int>(std::nearbyint(std::ldexp(av, 9)));
        if (q <= 0) return sign;
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    int mant = static_cast<int>(std::nearbyint((m * 2.0f - 1.0f) * 8.0f));
    if (mant >= 8) {
        mant = 0;
        ++e;
    }
    if (e >= 15) {
        if (e > 15 || mant >= 7) {
            return static_cast<uint8_t>(sign | 0x7Eu);  // max finite E4M3FN = 448.0
        }
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(mant & 7));
}

inline uint8_t encode_fp8_e4m3fn_fast(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint8_t  sign = (v < 0.0f) ? 0x80u : 0x00u;
    const uint32_t au   = u & 0x7FFFFFFFu;
    if (au == 0u || au > 0x7F800000u) return sign;       // zero or NaN
    if (au >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);  // >= 448.0f
    int e = static_cast<int>(au >> 23) - 127 + 7;
    if (e > 0) {
        const uint32_t m23        = au & 0x7FFFFFu;
        const uint32_t round_bias = 0x7FFFFu + ((m23 >> 20) & 1u);
        uint32_t       mant       = (m23 + round_bias) >> 20;
        if (mant >= 8u) {
            mant = 0u;
            ++e;
        }
        if (e >= 15 && (e > 15 || mant >= 7u)) {
            return static_cast<uint8_t>(sign | 0x7Eu);
        }
        return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(mant));
    }
    // Subnormal E4M3FN (< 2^-6): round-to-nearest-even of |v| * 2^9
    float av = 0.0f;
    std::memcpy(&av, &au, sizeof(av));
    const float scaled = av * 512.0f;
    const float fl     = std::floor(scaled);
    const float frac   = scaled - fl;
    int         q      = static_cast<int>(fl);
    if (frac > 0.5f || (frac == 0.5f && (q & 1))) ++q;
    if (q <= 0) return sign;
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
}

}  // namespace

void dsv41_pack_bf16_to_mxfp8_g32(const uint16_t * src_bf16,
                                  uint8_t *        dst_fp8,
                                  uint8_t *        dst_e8m0,
                                  int64_t          rows,
                                  int64_t          cols) {
    if (!src_bf16 || !dst_fp8 || !dst_e8m0 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const int64_t g32 = cols / 32;
    parallel_for_rows(rows, rows * cols, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const uint16_t * srow = src_bf16 + r * cols;
            uint8_t *        qrow = dst_fp8 + r * cols;
            uint8_t *        erow = dst_e8m0 + r * g32;
            for (int64_t g = 0; g < g32; ++g) {
                const uint16_t * sg = srow + g * 32;
                uint8_t *        qg = qrow + g * 32;
                float            vals[32];
                float            amax = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const float v = bf16_u16_to_f32(sg[k]);
                    vals[k]       = v;
                    const float a = std::fabs(v);
                    if (a > amax) amax = a;
                }
                float inv = 1.0f;
                erow[g]   = compute_e8m0_scale_fast(amax, 448.0f, inv);
                for (int k = 0; k < 32; ++k) {
                    qg[k] = encode_fp8_e4m3fn_fast(vals[k] * inv);
                }
            }
        }
    });
}


namespace {

inline void pack_f32_group16_to_nvfp4(const float * vals, uint8_t * pout8, uint8_t & sout_e4m3) {
    float amax = 0.0f;
    for (int k = 0; k < 16; ++k) {
        const float a = std::fabs(vals[k]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        sout_e4m3 = 0u;
        std::memset(pout8, 0, 8);
        return;
    }
    // Hardware multiplies by w_scale2 = 1/64 = 0.015625f, so store s_e4m3 ~= (amax / 6.0f) * 64.0f.
    uint8_t sc = encode_fp8_e4m3fn((amax / 6.0f) * 64.0f);
    if ((sc & 0x7Fu) == 0u) sc = 0x01u;  // minimum positive subnormal (2^-9)
    const float real_s = fp8_e4m3_to_f32(sc) * 0.015625f;
    const float inv_s  = (real_s > 0.0f) ? (1.0f / real_s) : 0.0f;
    sout_e4m3 = sc;
    for (int b = 0; b < 8; ++b) {
        const uint8_t lo = encode_e2m1(vals[b * 2] * inv_s);
        const uint8_t hi = encode_e2m1(vals[b * 2 + 1] * inv_s);
        pout8[b]         = static_cast<uint8_t>((hi << 4) | (lo & 0x0Fu));
    }
}

}  // namespace

void dsv41_mxfp4_g32_to_nvfp4_g16_scales(const uint8_t * src_e8m0,
                                         uint8_t *       dst_e4m3,
                                         int64_t         rows,
                                         int64_t         g32) {
    if (!src_e8m0 || !dst_e4m3 || rows <= 0 || g32 <= 0) return;
    uint8_t lut[256];
    for (int b = 0; b < 255; ++b) {
        const float s_mx = std::ldexp(1.0f, b - 127);
        uint8_t sc = encode_fp8_e4m3fn(s_mx * 64.0f);
        if ((sc & 0x7Fu) == 0u && s_mx > 0.0f) sc = 0x01u;
        lut[b] = sc;
    }
    lut[255] = 0u;
    const size_t n = (size_t) rows * (size_t) g32;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t v      = lut[src_e8m0[i]];
        dst_e4m3[i * 2u]     = v;
        dst_e4m3[i * 2u + 1] = v;
    }
}

void dsv41_nvfp4_rescale_s2_to_fixed64(const uint8_t * scale_fp8_in,
                                       float           scale2,
                                       uint8_t *       scale_fp8_out,
                                       int64_t         rows,
                                       int64_t         scale_cols) {
    if (!scale_fp8_in || !scale_fp8_out || rows <= 0 || scale_cols <= 0) return;
    uint8_t lut[256];
    const float factor = scale2 * 64.0f;
    for (int b = 0; b < 256; ++b) {
        const float v = fp8_e4m3_to_f32(static_cast<uint8_t>(b)) * factor;
        lut[b]        = encode_fp8_e4m3fn(v);
    }
    const size_t n = (size_t) rows * (size_t) scale_cols;
    for (size_t i = 0; i < n; ++i) {
        scale_fp8_out[i] = lut[scale_fp8_in[i]];
    }
}

void dsv41_pack_bf16_to_nvfp4_g16(const uint16_t * src_bf16,
                                  uint8_t *        dst_packed,
                                  uint8_t *        dst_e4m3,
                                  int64_t          rows,
                                  int64_t          cols) {
    if (!src_bf16 || !dst_packed || !dst_e4m3 || rows <= 0 || cols <= 0 || (cols % 16) != 0) return;
    const int64_t g16       = cols / 16;
    const int64_t half_cols = cols / 2;
    parallel_for_rows(rows, rows * cols, [&](int64_t r0, int64_t r1) {
        float vals[16];
        for (int64_t r = r0; r < r1; ++r) {
            const uint16_t * srow = src_bf16 + r * cols;
            uint8_t *        prow = dst_packed + r * half_cols;
            uint8_t *        erow = dst_e4m3 + r * g16;
            for (int64_t g = 0; g < g16; ++g) {
                const uint16_t * sg = srow + g * 16;
                for (int k = 0; k < 16; ++k) vals[k] = bf16_u16_to_f32(sg[k]);
                pack_f32_group16_to_nvfp4(vals, prow + g * 8, erow[g]);
            }
        }
    });
}

void dsv41_mxfp8_g32_to_nvfp4_g16(const uint8_t * src_fp8,
                                  const uint8_t * src_e8m0,
                                  uint8_t *       dst_packed,
                                  uint8_t *       dst_e4m3,
                                  int64_t         rows,
                                  int64_t         cols) {
    if (!src_fp8 || !src_e8m0 || !dst_packed || !dst_e4m3 || rows <= 0 || cols <= 0 || (cols % 32) != 0) return;
    const int64_t g32       = cols / 32;
    const int64_t g16       = cols / 16;
    const int64_t half_cols = cols / 2;
    const auto &  luts      = get_pack_luts();
    parallel_for_rows(rows, rows * cols, [&](int64_t r0, int64_t r1) {
        float vals[16];
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t * srow = src_fp8 + r * cols;
            const uint8_t * mrow = src_e8m0 + r * g32;
            uint8_t *       prow = dst_packed + r * half_cols;
            uint8_t *       erow = dst_e4m3 + r * g16;
            for (int64_t g = 0; g < g16; ++g) {
                const float     ms = std::ldexp(1.0f, static_cast<int>(mrow[g >> 1]) - 127);
                const uint8_t * sg = srow + g * 16;
                for (int k = 0; k < 16; ++k) vals[k] = luts.fp8_f32[sg[k]] * ms;
                pack_f32_group16_to_nvfp4(vals, prow + g * 8, erow[g]);
            }
        }
    });
}

}  // namespace axera

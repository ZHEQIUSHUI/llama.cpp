// Host-side pure C++ / ARM64 NEON building blocks for Qwen3.8-Flash-Next Direct NPU DFlash2.
//
// Zero AX SDK dependency:
//   - dflash2_selector_walk: exact RadixArk DFlash2 greedy bigram+unary candidate lattice walk
//   - dflash2_kv_ring: 2048-slot Draft KV ring buffer with rollback/invalidation tracking
//   - dflash2_commit_ple_state: 9-row BF16 PLE dilated-conv history shift ([9, 4, 2560])
//   - dflash2_materialize_gdn_layer: exact pure-FP32 GDN rank-1 delta replay into GST + GQ/GK/GV (36L, 48 Hv)
//   - dflash2_fill_rope_128: exact NeoX RoPE (head_dim=128, theta=10000.0) for Draft & ctx/tap prefill
//   - dflash2_hc_mean_4x2560: fast ARM64 NEON mean over 4 HC branches for prefill tap capture
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace q38fn_dflash2 {

inline constexpr int DF2_HIDDEN       = 2560;
inline constexpr int DF2_BRANCHES     = 4;
inline constexpr int DF2_BLOCK_SIZE   = 8;
inline constexpr int DF2_DRAFT_MAX    = 7;
inline constexpr int DF2_KV_SLOTS     = 2048;
inline constexpr int DF2_KV_TILE      = 256;
inline constexpr int DF2_KV_TILES_MAX = DF2_KV_SLOTS / DF2_KV_TILE;  // 8
inline constexpr int DF2_SEL_RANK     = 256;
inline constexpr int DF2_SEL_TOPK     = 16;
inline constexpr int DF2_HEAD_DIM     = 128;
inline constexpr int DF2_PLE_HIST     = 9;
inline constexpr int DF2_PLE_WIDTH    = DF2_BRANCHES * DF2_HIDDEN;   // 10240
inline constexpr int DF2_GDN_LAYERS   = 36;
inline constexpr int DF2_GDN_HV       = 48;
inline constexpr int DF2_GDN_D        = 128;
inline constexpr int DF2_GDN_Q_W      = 2048;
inline constexpr int DF2_GDN_V_W      = 6144;
inline constexpr int DF2_GDN_CONV_W   = DF2_GDN_Q_W * 2 + DF2_GDN_V_W;  // 10240
inline constexpr int DF2_QSA_LAYERS   = 12;
inline constexpr int DF2_QSA_PAGES    = 1024;
inline constexpr int DF2_QSA_TAIL_W   = 4 * 128;  // 512 BF16 per layer per page

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t rounding = 0x7FFFU + ((u >> 16) & 1U);
    return (uint16_t) ((u + rounding) >> 16);
}

inline float dot_bf16_f32_256(const uint16_t * bf16_row, const float * f32_vec) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < 256; i += 16) {
        const uint16x8_t b_lo = vld1q_u16(bf16_row + i);
        const uint16x8_t b_hi = vld1q_u16(bf16_row + i + 8);
        const float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b_lo), 16));
        const float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b_lo), 16));
        const float32x4_t f2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b_hi), 16));
        const float32x4_t f3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b_hi), 16));
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(f32_vec + i));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(f32_vec + i + 4));
        acc2 = vfmaq_f32(acc2, f2, vld1q_f32(f32_vec + i + 8));
        acc3 = vfmaq_f32(acc3, f3, vld1q_f32(f32_vec + i + 12));
    }
    const float32x4_t s = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    return vaddvq_f32(s);
#else
    float sum = 0.0f;
    for (int i = 0; i < 256; ++i) {
        sum += bf16_to_f32(bf16_row[i]) * f32_vec[i];
    }
    return sum;
#endif
}

inline void mul_bf16_f32_256(const uint16_t * pred_row, const float * gate_row, float * out_cond) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (int i = 0; i < 256; i += 8) {
        const uint16x8_t b = vld1q_u16(pred_row + i);
        const float32x4_t p0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
        const float32x4_t p1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
        vst1q_f32(out_cond + i,     vmulq_f32(p0, vld1q_f32(gate_row + i)));
        vst1q_f32(out_cond + i + 4, vmulq_f32(p1, vld1q_f32(gate_row + i + 4)));
    }
#else
    for (int i = 0; i < 256; ++i) {
        out_cond[i] = bf16_to_f32(pred_row[i]) * gate_row[i];
    }
#endif
}

// Compute mean over 4 HC branches: dst[0..2559] = 0.25 * (src[0*H..] + src[1*H..] + src[2*H..] + src[3*H..]) BF16
inline void hc_mean_4x2560_bf16(const uint16_t * src_4x2560, uint16_t * dst_2560) {
    const uint16_t * b0 = src_4x2560;
    const uint16_t * b1 = src_4x2560 + DF2_HIDDEN;
    const uint16_t * b2 = src_4x2560 + 2 * DF2_HIDDEN;
    const uint16_t * b3 = src_4x2560 + 3 * DF2_HIDDEN;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t v025 = vdupq_n_f32(0.25f);
    const uint32x4_t v7fff = vdupq_n_u32(0x7FFFU);
    const uint32x4_t v1u   = vdupq_n_u32(1U);
    for (int i = 0; i < DF2_HIDDEN; i += 8) {
        auto ld_f32 = [](const uint16_t * p, float32x4_t & lo, float32x4_t & hi) {
            uint16x8_t v = vld1q_u16(p);
            lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16));
            hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16));
        };
        float32x4_t a0, a1, c0, c1, d0, d1, e0, e1;
        ld_f32(b0 + i, a0, a1);
        ld_f32(b1 + i, c0, c1);
        ld_f32(b2 + i, d0, d1);
        ld_f32(b3 + i, e0, e1);
        const float32x4_t s0 = vmulq_f32(vaddq_f32(vaddq_f32(a0, c0), vaddq_f32(d0, e0)), v025);
        const float32x4_t s1 = vmulq_f32(vaddq_f32(vaddq_f32(a1, c1), vaddq_f32(d1, e1)), v025);
        uint32x4_t u0 = vreinterpretq_u32_f32(s0);
        uint32x4_t u1 = vreinterpretq_u32_f32(s1);
        u0 = vaddq_u32(u0, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u0, 16), v1u)));
        u1 = vaddq_u32(u1, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u1, 16), v1u)));
        const uint16x8_t out = vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16));
        vst1q_u16(dst_2560 + i, out);
    }
#else
    for (int i = 0; i < DF2_HIDDEN; ++i) {
        const float m = 0.25f * (bf16_to_f32(b0[i]) + bf16_to_f32(b1[i]) + bf16_to_f32(b2[i]) + bf16_to_f32(b3[i]));
        dst_2560[i] = f32_to_bf16(m);
    }
#endif
}

inline int dflash2_selector_walk(
    int32_t anchor_id,
    int vocab_size,
    int n_draft,
    const float * top16_vals,       // [7, 16] FP32
    const int32_t * top16_ids,      // [7, 16] INT32
    const float * sel_hidden,       // [7, 256] FP32
    const uint16_t * pred_codebook, // [vocab_size, 256] BF16
    const uint16_t * succ_codebook, // [vocab_size, 256] BF16
    int32_t * out_ids,
    float p_min = 0.0f,
    float * out_probs = nullptr
) {
    const int steps = std::min(std::max(0, n_draft), DF2_DRAFT_MAX);
    if (steps == 0 || !top16_vals || !top16_ids || !sel_hidden || !pred_codebook || !succ_codebook) {
        return 0;
    }

    int32_t prev_tok = (anchor_id >= 0 && anchor_id < vocab_size) ? anchor_id : 0;
    alignas(16) float cond[DF2_SEL_RANK];
    float scores[DF2_SEL_TOPK];

    __builtin_prefetch(pred_codebook + (size_t) prev_tok * DF2_SEL_RANK, 0, 1);
    __builtin_prefetch(pred_codebook + (size_t) prev_tok * DF2_SEL_RANK + 128, 0, 1);

    int drafted = 0;
    for (int i = 0; i < steps; ++i) {
        const float * unary = top16_vals + (size_t) i * DF2_SEL_TOPK;
        const int32_t * cands = top16_ids + (size_t) i * DF2_SEL_TOPK;
        const float * gate = sel_hidden + (size_t) i * DF2_SEL_RANK;
        const uint16_t * pred_row = pred_codebook + (size_t) prev_tok * DF2_SEL_RANK;

        mul_bf16_f32_256(pred_row, gate, cond);

        int best_k = 0;
        float best_s = -1.0e38f;
        for (int k = 0; k < DF2_SEL_TOPK; ++k) {
            if (k + 2 < DF2_SEL_TOPK) {
                const int32_t pcid = cands[k + 2];
                if (pcid >= 0 && pcid < vocab_size) {
                    __builtin_prefetch(succ_codebook + (size_t) pcid * DF2_SEL_RANK, 0, 1);
                    __builtin_prefetch(succ_codebook + (size_t) pcid * DF2_SEL_RANK + 128, 0, 1);
                }
            }
            const int32_t cid = cands[k];
            float s = unary[k];
            if (cid >= 0 && cid < vocab_size) {
                s += dot_bf16_f32_256(succ_codebook + (size_t) cid * DF2_SEL_RANK, cond);
            }
            scores[k] = s;
            if (s > best_s) {
                best_s = s;
                best_k = k;
            }
        }

        if (p_min > 0.0f || out_probs != nullptr) {
            float sum_exp = 0.0f;
            for (int k = 0; k < DF2_SEL_TOPK; ++k) {
                sum_exp += std::exp(scores[k] - best_s);
            }
            const float prob = 1.0f / sum_exp;
            if (out_probs) {
                out_probs[i] = prob;
            }
            if (p_min > 0.0f && prob < p_min) {
                break;
            }
        }

        const int32_t picked = cands[best_k];
        out_ids[drafted++] = picked;
        prev_tok = (picked >= 0 && picked < vocab_size) ? picked : 0;
    }
    return drafted;
}

struct dflash2_kv_ring {
    std::array<int32_t, DF2_KV_SLOTS> pos{};
    int32_t highest_slot = -1;

    dflash2_kv_ring() { reset(); }

    void reset() {
        pos.fill(-1);
        highest_slot = -1;
    }

    static int32_t slot_of(int32_t p) {
        const int32_t m = p % DF2_KV_SLOTS;
        return m < 0 ? m + DF2_KV_SLOTS : m;
    }

    void record(int32_t slot, int32_t p) {
        if (slot >= 0 && slot < DF2_KV_SLOTS) {
            pos[(size_t) slot] = p;
            if (p >= 0 && slot > highest_slot) {
                highest_slot = slot;
            }
        }
    }

    void invalidate_from(int32_t pos_from) {
        int32_t new_hi = -1;
        for (int s = 0; s < DF2_KV_SLOTS; ++s) {
            if (pos[(size_t) s] >= pos_from) {
                pos[(size_t) s] = -1;
            } else if (pos[(size_t) s] >= 0) {
                new_hi = s;
            }
        }
        highest_slot = new_hi;
    }

    int32_t active_tiles() const {
        if (highest_slot < 0) {
            return 0;
        }
        return std::min(DF2_KV_TILES_MAX, (highest_slot + DF2_KV_TILE) / DF2_KV_TILE);
    }
};

// Shift 9-row BF16 PLE dilated-conv history ([9, 4, 2560]) left by n_acc (1..8)
inline void dflash2_commit_ple_state(
    uint16_t * ple_state_9x10240,
    const uint16_t * ple_norm_out_8x10240,
    int n_acc
) {
    if (n_acc <= 0 || n_acc > DF2_BLOCK_SIZE) {
        return;
    }
    constexpr size_t ROW_BYTES = (size_t) DF2_PLE_WIDTH * sizeof(uint16_t);
    const int keep = DF2_PLE_HIST - n_acc;
    std::memmove(ple_state_9x10240,
                 ple_state_9x10240 + (size_t) n_acc * DF2_PLE_WIDTH,
                 (size_t) keep * ROW_BYTES);
    std::memcpy(ple_state_9x10240 + (size_t) keep * DF2_PLE_WIDTH,
                ple_norm_out_8x10240,
                (size_t) n_acc * ROW_BYTES);
}

// Materialize one GDN layer's buffered rank-1 deltas (nprev in 1..8) into GST + GQ/GK/GV.
inline void dflash2_materialize_gdn_layer(
    int gi,
    int nprev,
    bool state_active,
    float * gdn_state_36x48x128x128,
    uint16_t * gq_conv_36x3x2048,
    uint16_t * gk_conv_36x3x2048,
    uint16_t * gv_conv_36x3x6144,
    const uint16_t * delta_k_36x48x8x128,
    const float * delta_u_36x48x8x128,
    const float * delta_g_36x48x8,
    const uint16_t * delta_conv_36x8x10240
) {
    if (nprev <= 0 || nprev > DF2_BLOCK_SIZE) {
        return;
    }

    // 1) Commit 3 separate 3-row conv histories (GQ, GK, GV) from interleaved [8, 10240] = [Q(2048), K(2048), V(6144)]
    auto commit_conv = [&](uint16_t * hist_base, int ch_off, int ch_w) {
        uint16_t * hist = hist_base + (size_t) gi * 3 * (size_t) ch_w;
        const uint16_t * dconv = delta_conv_36x8x10240 + (size_t) gi * DF2_BLOCK_SIZE * DF2_GDN_CONV_W;
        const size_t row_b = (size_t) ch_w * sizeof(uint16_t);
        if (!state_active) {
            std::memset(hist, 0, 3 * row_b);
        }
        if (nprev >= 3) {
            for (int r = 0; r < 3; ++r) {
                std::memcpy(hist + (size_t) r * (size_t) ch_w,
                            dconv + (size_t) (nprev - 3 + r) * DF2_GDN_CONV_W + (size_t) ch_off,
                            row_b);
            }
        } else {
            const int keep = 3 - nprev;
            std::memmove(hist, hist + (size_t) nprev * (size_t) ch_w, (size_t) keep * row_b);
            for (int r = 0; r < nprev; ++r) {
                std::memcpy(hist + (size_t) (keep + r) * (size_t) ch_w,
                            dconv + (size_t) r * DF2_GDN_CONV_W + (size_t) ch_off,
                            row_b);
            }
        }
    };
    commit_conv(gq_conv_36x3x2048, 0, DF2_GDN_Q_W);
    commit_conv(gk_conv_36x3x2048, DF2_GDN_Q_W, DF2_GDN_Q_W);
    commit_conv(gv_conv_36x3x6144, 2 * DF2_GDN_Q_W, DF2_GDN_V_W);

    // 2) Commit FP32 recurrent state S[h, d_k, d_v]:
    //    S = exp(G_tot) * (state_active ? S : 0) + sum_{j=0}^{nprev-1} exp(G_tot - G_j) * outer(k_j, u_j)
    float * S_layer = gdn_state_36x48x128x128 + (size_t) gi * DF2_GDN_HV * DF2_GDN_D * DF2_GDN_D;
    for (int h = 0; h < DF2_GDN_HV; ++h) {
        float * S_h = S_layer + (size_t) h * DF2_GDN_D * DF2_GDN_D;
        const float * g_h = delta_g_36x48x8 + ((size_t) gi * DF2_GDN_HV + (size_t) h) * DF2_BLOCK_SIZE;
        const uint16_t * k_h = delta_k_36x48x8x128 + ((size_t) gi * DF2_GDN_HV + (size_t) h) * DF2_BLOCK_SIZE * DF2_GDN_D;
        const float * u_h = delta_u_36x48x8x128 + ((size_t) gi * DF2_GDN_HV + (size_t) h) * DF2_BLOCK_SIZE * DF2_GDN_D;

        float g_pref[DF2_BLOCK_SIZE];
        float g_acc = 0.0f;
        for (int j = 0; j < nprev; ++j) {
            g_acc += g_h[j];
            g_pref[j] = g_acc;
        }
        const float decay = state_active ? std::exp(g_acc) : 0.0f;
        float suf[DF2_BLOCK_SIZE];
        for (int j = 0; j < nprev; ++j) {
            suf[j] = std::exp(g_acc - g_pref[j]);
        }

        // Pre-scale u_j by suf[j] (with BF16 rounding matching NPU matmul(pk^T, u_w_bf16))
        alignas(16) float u_w[DF2_BLOCK_SIZE][DF2_GDN_D];
        alignas(16) float k_f[DF2_BLOCK_SIZE][DF2_GDN_D];
        for (int j = 0; j < nprev; ++j) {
            const float sj = suf[j];
            for (int d = 0; d < DF2_GDN_D; ++d) {
                u_w[j][d] = bf16_to_f32(f32_to_bf16(u_h[(size_t) j * DF2_GDN_D + (size_t) d] * sj));
                k_f[j][d] = bf16_to_f32(k_h[(size_t) j * DF2_GDN_D + (size_t) d]);
            }
        }

        for (int dk = 0; dk < DF2_GDN_D; ++dk) {
            float * row = S_h + (size_t) dk * DF2_GDN_D;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float32x4_t vd = vdupq_n_f32(decay);
            for (int dv = 0; dv < DF2_GDN_D; dv += 4) {
                float32x4_t acc = state_active ? vmulq_f32(vld1q_f32(row + dv), vd) : vdupq_n_f32(0.0f);
                for (int j = 0; j < nprev; ++j) {
                    acc = vfmaq_n_f32(acc, vld1q_f32(&u_w[j][dv]), k_f[j][dk]);
                }
                vst1q_f32(row + dv, acc);
            }
#else
            for (int dv = 0; dv < DF2_GDN_D; ++dv) {
                float acc = state_active ? (row[dv] * decay) : 0.0f;
                for (int j = 0; j < nprev; ++j) {
                    acc += k_f[j][dk] * u_w[j][dv];
                }
                row[dv] = acc;
            }
#endif
        }
    }
}

// Fill NeoX RoPE cos/sin [n, 128] BF16 for Draft / ctx_prefill / tap_prefill (Flash-Next Draft theta = 10000.0!)
inline void dflash2_fill_rope_128(
    const int32_t * positions,
    int n,
    double rope_theta,
    uint16_t * cos_out,
    uint16_t * sin_out
) {
    constexpr int HALF = DF2_HEAD_DIM / 2;  // 64
    double inv_freq[HALF];
    for (int i = 0; i < HALF; ++i) {
        inv_freq[i] = std::pow(rope_theta, -2.0 * (double) i / (double) DF2_HEAD_DIM);
    }
    for (int r = 0; r < n; ++r) {
        const double p = (double) positions[r];
        uint16_t * cr = cos_out + (size_t) r * DF2_HEAD_DIM;
        uint16_t * sr = sin_out + (size_t) r * DF2_HEAD_DIM;
        for (int i = 0; i < HALF; ++i) {
            const double ang = p * inv_freq[i];
            const uint16_t c16 = f32_to_bf16((float) std::cos(ang));
            const uint16_t s16 = f32_to_bf16((float) std::sin(ang));
            cr[i]        = c16;
            cr[HALF + i] = c16;
            sr[i]        = s16;
            sr[HALF + i] = s16;
        }
    }
}

}  // namespace q38fn_dflash2

// Host-side pure C++ / ARM64 NEON building blocks for Qwen4-35B-A3B Direct NPU DFlash2.
//
// Zero AX SDK dependency so every function is unit-tested directly on x86_64 and aarch64:
//   - dflash2_selector_walk: exact RadixArk DFlash2 greedy bigram+unary candidate lattice walk
//   - dflash2_kv_ring: 2048-slot Draft KV ring buffer with rollback/invalidation tracking
//   - dflash2_commit_ple_state: 9-row BF16 PLE dilated-conv history shift
//   - dflash2_materialize_gdn_deltas: exact pure-FP32 GDN rank-1 delta replay into gdn_state/gdn_conv
//   - dflash2_fill_rope_128: exact NeoX RoPE (head_dim=128, theta=1e7) for Draft & ctx_prefill
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace qwen4exp_dflash2 {

inline constexpr int DF2_BLOCK_SIZE   = 8;
inline constexpr int DF2_DRAFT_MAX    = 7;
inline constexpr int DF2_KV_SLOTS     = 2048;
inline constexpr int DF2_KV_TILE      = 256;
inline constexpr int DF2_KV_TILES_MAX = DF2_KV_SLOTS / DF2_KV_TILE;  // 8
inline constexpr int DF2_SEL_RANK     = 256;
inline constexpr int DF2_SEL_TOPK     = 16;
inline constexpr int DF2_HEAD_DIM     = 128;
inline constexpr int DF2_PLE_HIST     = 9;
inline constexpr int DF2_PLE_WIDTH    = 8192;
inline constexpr int DF2_GDN_LAYERS   = 30;
inline constexpr int DF2_GDN_HV       = 32;
inline constexpr int DF2_GDN_D        = 128;
inline constexpr int DF2_GDN_CONV_W   = 8192;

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

// Compute dot(bf16_vec[0..255], f32_vec[0..255]) in FP32 (ARM64 NEON accelerated).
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

// Compute cond[0..255] = bf16_to_f32(pred_row[i]) * gate_row[i] (ARM64 NEON accelerated).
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

// Exact RadixArk DFlash2 greedy candidate lattice walk:
//   For step i = 0 .. n_draft-1 (block positions 1 .. n_draft):
//     cond = pred_codebook[prev_tok] * sel_hidden[i]
//     score[k] = top16_vals[i][k] + dot(succ_codebook[top16_ids[i][k]], cond)
//     pick argmax_k score[k]
//   If p_min > 0: early-stop if softmax(score)[best] < p_min (matching upstream speculative.cpp).
// Returns number of drafted tokens written to out_ids[0..ret-1].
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

    // Early prefetch of anchor pred_codebook row + step-0 top candidates
    __builtin_prefetch(pred_codebook + (size_t) prev_tok * DF2_SEL_RANK, 0, 1);
    __builtin_prefetch(pred_codebook + (size_t) prev_tok * DF2_SEL_RANK + 128, 0, 1);
    for (int k = 0; k < 4 && k < DF2_SEL_TOPK; ++k) {
        const int32_t pcid = top16_ids[k];
        if (pcid >= 0 && pcid < vocab_size) {
            __builtin_prefetch(succ_codebook + (size_t) pcid * DF2_SEL_RANK, 0, 1);
            __builtin_prefetch(succ_codebook + (size_t) pcid * DF2_SEL_RANK + 128, 0, 1);
        }
    }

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

// 2048-slot Draft KV ring buffer position tracker.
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

    // Clear any slot with stored position >= pos_from (safe on pause / rewind / seq_rm).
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

    // Active 256-slot tiles needed by Draft kernel (0..8).
    int32_t active_tiles() const {
        if (highest_slot < 0) {
            return 0;
        }
        return std::min(DF2_KV_TILES_MAX, (highest_slot + DF2_KV_TILE) / DF2_KV_TILE);
    }
};

// Shift 9-row BF16 PLE dilated-conv history left by n_acc (1..8) using ple_norm_out[0..n_acc-1].
inline void dflash2_commit_ple_state(
    uint16_t * ple_state_9x8192,
    const uint16_t * ple_norm_out_8x8192,
    int n_acc
) {
    if (n_acc <= 0 || n_acc > DF2_BLOCK_SIZE) {
        return;
    }
    constexpr size_t ROW_BYTES = (size_t) DF2_PLE_WIDTH * sizeof(uint16_t);
    const int keep = DF2_PLE_HIST - n_acc;  // 1..8
    std::memmove(ple_state_9x8192,
                 ple_state_9x8192 + (size_t) n_acc * DF2_PLE_WIDTH,
                 (size_t) keep * ROW_BYTES);
    std::memcpy(ple_state_9x8192 + (size_t) keep * DF2_PLE_WIDTH,
                ple_norm_out_8x8192,
                (size_t) n_acc * ROW_BYTES);
}

// Materialize one GDN layer's buffered rank-1 deltas (nprev in 1..8) into persistent gdn_state & gdn_conv.
// Matches gdn_verify8_layer's prologue commit formula identically!
inline void dflash2_materialize_gdn_layer(
    int gi,
    int nprev,
    bool state_active,
    float * gdn_state_30x32x128x128,
    uint16_t * gdn_conv_30x3x8192,
    const uint16_t * delta_k_30x32x8x128,
    const float * delta_u_30x32x8x128,
    const float * delta_g_30x32x8,
    const uint16_t * delta_conv_30x8x8192
) {
    if (nprev <= 0 || nprev > DF2_BLOCK_SIZE) {
        return;
    }

    // 1) Commit 3-row conv history: old_hist [3, 8192] + delta_conv [nprev, 8192] -> last 3 rows
    {
        uint16_t * hist = gdn_conv_30x3x8192 + (size_t) gi * 3 * DF2_GDN_CONV_W;
        const uint16_t * dconv = delta_conv_30x8x8192 + (size_t) gi * DF2_BLOCK_SIZE * DF2_GDN_CONV_W;
        constexpr size_t ROW_B = (size_t) DF2_GDN_CONV_W * sizeof(uint16_t);
        if (!state_active) {
            std::memset(hist, 0, 3 * ROW_B);
        }
        if (nprev >= 3) {
            std::memcpy(hist, dconv + (size_t) (nprev - 3) * DF2_GDN_CONV_W, 3 * ROW_B);
        } else {
            const int keep = 3 - nprev;
            std::memmove(hist, hist + (size_t) nprev * DF2_GDN_CONV_W, (size_t) keep * ROW_B);
            std::memcpy(hist + (size_t) keep * DF2_GDN_CONV_W, dconv, (size_t) nprev * ROW_B);
        }
    }

    // 2) Commit FP32 recurrent state S[h, d_k, d_v]:
    //    S = exp(G_tot) * (state_active ? S : 0) + sum_{j=0}^{nprev-1} exp(G_tot - G_j) * outer(k_j, u_j)
    float * S_layer = gdn_state_30x32x128x128 + (size_t) gi * DF2_GDN_HV * DF2_GDN_D * DF2_GDN_D;
    for (int h = 0; h < DF2_GDN_HV; ++h) {
        float * S_h = S_layer + (size_t) h * DF2_GDN_D * DF2_GDN_D;
        const float * g_h = delta_g_30x32x8 + ((size_t) gi * DF2_GDN_HV + (size_t) h) * DF2_BLOCK_SIZE;
        const uint16_t * k_h = delta_k_30x32x8x128 + ((size_t) gi * DF2_GDN_HV + (size_t) h) * DF2_BLOCK_SIZE * DF2_GDN_D;
        const float * u_h = delta_u_30x32x8x128 + ((size_t) gi * DF2_GDN_HV + (size_t) h) * DF2_BLOCK_SIZE * DF2_GDN_D;

        float g_pref[DF2_BLOCK_SIZE];
        float g_tot = 0.0f;
        for (int j = 0; j < nprev; ++j) {
            g_tot += g_h[j];
            g_pref[j] = g_tot;
        }
        const float decay_s0 = state_active ? std::exp(g_tot) : 0.0f;

        // Precompute weighted u_w[j, v] = exp(g_tot - g_pref[j]) * u[j, v] and k_f[j, d]
        float uw[DF2_BLOCK_SIZE][DF2_GDN_D];
        float kf[DF2_BLOCK_SIZE][DF2_GDN_D];
        for (int j = 0; j < nprev; ++j) {
            const float suf = std::exp(g_tot - g_pref[j]);
            const float * uj = u_h + (size_t) j * DF2_GDN_D;
            const uint16_t * kj = k_h + (size_t) j * DF2_GDN_D;
            for (int d = 0; d < DF2_GDN_D; ++d) {
                // Match kernel BF16 rounding of u_w_bf16 = bf16(pu_c * suf)
                uw[j][d] = bf16_to_f32(f32_to_bf16(uj[d] * suf));
                kf[j][d] = bf16_to_f32(kj[d]);
            }
        }

        for (int dk = 0; dk < DF2_GDN_D; ++dk) {
            float * row = S_h + (size_t) dk * DF2_GDN_D;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float32x4_t v_dec = vdupq_n_f32(decay_s0);
            if (decay_s0 == 0.0f) {
                const float32x4_t vz = vdupq_n_f32(0.0f);
                for (int dv = 0; dv < DF2_GDN_D; dv += 4) {
                    vst1q_f32(row + dv, vz);
                }
            } else {
                for (int dv = 0; dv < DF2_GDN_D; dv += 4) {
                    vst1q_f32(row + dv, vmulq_f32(vld1q_f32(row + dv), v_dec));
                }
            }
            for (int j = 0; j < nprev; ++j) {
                const float32x4_t vk = vdupq_n_f32(kf[j][dk]);
                const float * uj = uw[j];
                for (int dv = 0; dv < DF2_GDN_D; dv += 4) {
                    vst1q_f32(row + dv, vfmaq_f32(vld1q_f32(row + dv), vk, vld1q_f32(uj + dv)));
                }
            }
#else
            for (int dv = 0; dv < DF2_GDN_D; ++dv) {
                float acc = decay_s0 == 0.0f ? 0.0f : row[dv] * decay_s0;
                for (int j = 0; j < nprev; ++j) {
                    acc += kf[j][dk] * uw[j][dv];
                }
                row[dv] = acc;
            }
#endif
        }
    }
}

// Fill Draft NeoX RoPE cos/sin [n_rows, 128] BF16 (half=64 repeated to [0..63] and [64..127]).
// Caches inv_freq + unit step (cos/sin of 1*inv_freq) per thread and uses exact FP64 rotation
// recurrence across consecutive positions (8x fewer trig calls on Draft/prefill hot paths).
inline void dflash2_fill_rope_128(
    const int32_t * positions,
    int n_rows,
    double rope_theta,
    uint16_t * cos_out,
    uint16_t * sin_out
) {
    constexpr int HALF = DF2_HEAD_DIM / 2;  // 64
    thread_local double cached_theta = -1.0;
    thread_local double inv_freq[HALF];
    thread_local double step_c[HALF];
    thread_local double step_s[HALF];
    if (cached_theta != rope_theta) {
        cached_theta = rope_theta;
        for (int j = 0; j < HALF; ++j) {
            const double f = 1.0 / std::pow(rope_theta, (2.0 * j) / (double) DF2_HEAD_DIM);
            inv_freq[j] = f;
            step_c[j]   = std::cos(f);
            step_s[j]   = std::sin(f);
        }
    }
    double cur_c[HALF];
    double cur_s[HALF];
    int32_t prev_p = -999999;
    int run_len = 0;
    for (int r = 0; r < n_rows; ++r) {
        const int32_t p_i = std::max<int32_t>(0, positions[r]);
        uint16_t * c_row = cos_out + (size_t) r * DF2_HEAD_DIM;
        uint16_t * s_row = sin_out + (size_t) r * DF2_HEAD_DIM;
        if (r > 0 && p_i == prev_p + 1 && run_len < 32) {
            ++run_len;
            for (int j = 0; j < HALF; ++j) {
                const double nc = cur_c[j] * step_c[j] - cur_s[j] * step_s[j];
                const double ns = cur_s[j] * step_c[j] + cur_c[j] * step_s[j];
                cur_c[j] = nc;
                cur_s[j] = ns;
                const uint16_t cv = f32_to_bf16((float) nc);
                const uint16_t sv = f32_to_bf16((float) ns);
                c_row[j]        = cv;
                c_row[j + HALF] = cv;
                s_row[j]        = sv;
                s_row[j + HALF] = sv;
            }
        } else {
            run_len = 0;
            const double p = (double) p_i;
            for (int j = 0; j < HALF; ++j) {
                const double ang = p * inv_freq[j];
                const double nc = std::cos(ang);
                const double ns = std::sin(ang);
                cur_c[j] = nc;
                cur_s[j] = ns;
                const uint16_t cv = f32_to_bf16((float) nc);
                const uint16_t sv = f32_to_bf16((float) ns);
                c_row[j]        = cv;
                c_row[j + HALF] = cv;
                s_row[j]        = sv;
                s_row[j + HALF] = sv;
            }
        }
        prev_p = p_i;
    }
}

}  // namespace qwen4exp_dflash2

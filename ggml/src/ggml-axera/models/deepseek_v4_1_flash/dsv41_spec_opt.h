#pragma once

// Pure 3L DSpark MTP speculative decoding optimizations for DeepSeek-V4.1-Flash (mirrors sglang_axera aot_spec.py):
//   1. Expected-Prefix-Length Markov Beam decoding (B=4) over 4x256 on-chip Top-256 candidates.
//   2. Per-step Cumulative-Survival Expected-Throughput optimal verify bucket gate (k* in {3, 5, 7}).

#include "dsv41_plan.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace axera {

static constexpr int DSV41_MTP_BEAM_WIDTH = 4;
static constexpr int DSV41_SPEC_MAX_K     = 7;

// Fixed-size per-rank per-beam reduction payload stored in double-buffered dsv41_mp_shm.
struct dsv41_mtp_beam_rank_slot {
    vocab_shard_top1 top[DSV41_MTP_BEAM_WIDTH] = {};
    float            sum_e                     = 0.0f;
    float            pad                       = 0.0f;
};

struct dsv41_mtp_beam_path {
    int32_t prev_tok                = 0;
    float   surv                    = 1.0f;
    float   exp_hits                = 0.0f;
    int32_t toks[DSV41_SPEC_MAX_K]  = {};
    float   probs[DSV41_SPEC_MAX_K] = {};
};

struct dsv41_mtp_beam_state {
    int                                                   n_beams = 1;
    std::array<dsv41_mtp_beam_path, DSV41_MTP_BEAM_WIDTH> beams{};

    void init(int32_t anchor_tok) {
        n_beams = 1;
        for (auto & b : beams) b = {};
        beams[0].prev_tok = anchor_tok;
        beams[0].surv     = 1.0f;
        beams[0].exp_hits = 0.0f;
    }
};

// Select local top-B (B <= 4) Markov-scored candidates from 256 on-chip MTP logits + shifted exp sum.
inline void dsv41_beam_local_topk(const float *              scores,
                                  const int32_t *            gids_i32,
                                  int                        n_cand,
                                  int                        beam_width,
                                  int                        vocab_offset,
                                  dsv41_mtp_beam_rank_slot & out_slot) {
    const int n_use = std::min(n_cand, 256);
    const int b_lim = std::clamp(beam_width, 1, DSV41_MTP_BEAM_WIDTH);
    for (int k = 0; k < DSV41_MTP_BEAM_WIDTH; ++k) {
        out_slot.top[k].val = -1e38f;
        out_slot.top[k].id  = vocab_offset;
    }
    out_slot.sum_e = 0.0f;
    if (!scores || !gids_i32 || n_use <= 0) return;

    for (int i = 0; i < n_use; ++i) {
        const float   sc  = std::isfinite(scores[i]) ? scores[i] : -1e38f;
        const int32_t gid = gids_i32[i];
        if (sc < out_slot.top[b_lim - 1].val) continue;
        if (sc == out_slot.top[b_lim - 1].val && gid >= out_slot.top[b_lim - 1].id) continue;
        int pos = b_lim - 1;
        while (pos > 0 && (sc > out_slot.top[pos - 1].val ||
                           (sc == out_slot.top[pos - 1].val && gid < out_slot.top[pos - 1].id))) {
            out_slot.top[pos] = out_slot.top[pos - 1];
            --pos;
        }
        out_slot.top[pos].val = sc;
        out_slot.top[pos].id  = gid;
    }

    const float vmax = out_slot.top[0].val;
    if (vmax <= -1e30f) return;
    float sum_e = 0.0f;
    for (int i = 0; i < n_use; ++i) {
        const float sc = std::isfinite(scores[i]) ? scores[i] : -1e38f;
        const float d  = sc - vmax;
        if (d > -20.0f) sum_e += std::exp(d);
    }
    out_slot.sum_e = sum_e;
}

// Deterministic cross-rank beam expansion maximizing Bayes-optimal Expected Accepted Prefix Length:
//   E[hits'] = E[hits] + surv * p(tok | parent),  surv' = surv * p(tok | parent).
inline void dsv41_beam_step_reduce(dsv41_mtp_beam_state &         state,
                                   int                            step_idx,
                                   int                            beam_width,
                                   int                            world,
                                   int                            vocab_size,
                                   const dsv41_mtp_beam_rank_slot shm_slots[4][DSV41_MTP_BEAM_WIDTH]) {
    if (step_idx < 0 || step_idx >= DSV41_SPEC_MAX_K) return;
    const int b_lim = std::clamp(beam_width, 1, DSV41_MTP_BEAM_WIDTH);
    const int n_par = std::clamp(state.n_beams, 1, b_lim);
    const int sh_w  = std::clamp(world, 1, 4);

    struct cand_t {
        float   exp_hits;
        float   surv;
        float   step_prob;
        int     parent;
        int32_t tok;
    };
    std::array<cand_t, DSV41_MTP_BEAM_WIDTH * 4 * DSV41_MTP_BEAM_WIDTH> cands{};
    int n_cands = 0;

    for (int pb = 0; pb < n_par; ++pb) {
        float max_v = -1e38f;
        for (int r = 0; r < sh_w; ++r) {
            if (shm_slots[r][pb].top[0].val > max_v) max_v = shm_slots[r][pb].top[0].val;
        }
        float z_tot = 0.0f;
        for (int r = 0; r < sh_w; ++r) {
            const float d = shm_slots[r][pb].top[0].val - max_v;
            if (d > -20.0f) z_tot += shm_slots[r][pb].sum_e * std::exp(d);
        }
        for (int r = 0; r < sh_w; ++r) {
            for (int c = 0; c < b_lim; ++c) {
                const float   v = shm_slots[r][pb].top[c].val;
                const int32_t t = shm_slots[r][pb].top[c].id;
                if (v <= -1e30f) continue;
                const float d  = v - max_v;
                const float p  = (z_tot > 0.0f && d > -20.0f) ? (std::exp(d) / z_tot) : 0.0f;
                const float ns = state.beams[(size_t) pb].surv * p;
                cands[(size_t) n_cands++] = { state.beams[(size_t) pb].exp_hits + ns, ns, p, pb, t };
            }
        }
    }

    auto better = [](const cand_t & a, const cand_t & b) {
        if (a.exp_hits != b.exp_hits) return a.exp_hits > b.exp_hits;
        if (a.surv != b.surv) return a.surv > b.surv;
        return a.tok < b.tok;
    };
    const int n_keep = std::min(b_lim, n_cands);
    std::partial_sort(cands.begin(), cands.begin() + n_keep, cands.begin() + n_cands, better);

    dsv41_mtp_beam_state next{};
    next.n_beams = std::max(1, n_keep);
    for (int k = 0; k < n_keep; ++k) {
        const auto & cd   = cands[(size_t) k];
        auto         path = state.beams[(size_t) cd.parent];
        path.toks[(size_t) step_idx]  = cd.tok;
        path.probs[(size_t) step_idx] = cd.step_prob;
        path.surv                     = cd.surv;
        path.exp_hits                 = cd.exp_hits;
        path.prev_tok                 = std::clamp(cd.tok, 0, std::max(0, vocab_size - 1));
        next.beams[(size_t) k]        = path;
    }
    state = next;
}

// Per-step Expected-Throughput optimal verify bucket gate:
//   k* = argmax_{k in legal_buckets} (1 + sum_{m=1..k} prod_{j<m} p_j) / relative_bucket_cost(k+1).
// Calibrated on 4xAX8860 NVFP4 384E MoE verify+draft step times: T=4 -> 1.00, T=6 -> 1.14, T=8 -> 1.28.
inline int dsv41_select_optimal_draft_k(const float * probs, int n_got, bool allow_t6) {
    if (!probs || n_got <= 0) return 0;
    const int lim = std::min(n_got, DSV41_SPEC_MAX_K);
    if (lim <= 3) return lim;

    float cum_e[DSV41_SPEC_MAX_K + 1]{};
    cum_e[0]   = 1.0f;
    float surv = 1.0f;
    for (int i = 0; i < lim; ++i) {
        surv *= std::clamp(probs[i], 0.0f, 1.0f);
        cum_e[i + 1] = cum_e[i] + surv;
    }

    int   best_k     = 3;
    float best_score = cum_e[3] / 1.00f;
    if (allow_t6 && lim >= 5 && (cum_e[5] / 1.14f) > best_score) {
        best_score = cum_e[5] / 1.14f;
        best_k     = 5;
    }
    if (lim >= 7 && (cum_e[7] / 1.28f) > best_score) return 7;
    if (!allow_t6 && lim >= 5 && (cum_e[lim] / 1.28f) > best_score) return lim;
    return best_k;
}

}  // namespace axera

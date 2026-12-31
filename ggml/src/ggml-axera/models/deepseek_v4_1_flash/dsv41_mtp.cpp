// DSpark 3-Layer MTP Super-Graph + AVX2 Markov Top-K speculative drafter (T=5 / T=20 / T=40).
#include "dsv41_internal.h"
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace axera {

namespace {

inline float dsv41_dot_f32_scalar(const float * a, const float * b, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int   i  = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static float dsv41_dot_f32_avx2(const float * a, const float * b, int n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int    i    = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc0);
    float s = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

__attribute__((target("avx2,fma")))
static void dsv41_dot4_f32_avx2(const float * x0, const float * x1, const float * x2, const float * x3,
                                const float * w, int n, float out[4]) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 w0 = _mm256_loadu_ps(w + i);
        const __m256 w1 = _mm256_loadu_ps(w + i + 8);
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i), w0, a00);
        a01 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i + 8), w1, a01);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i), w0, a10);
        a11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i + 8), w1, a11);
        a20 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i), w0, a20);
        a21 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i + 8), w1, a21);
        a30 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i), w0, a30);
        a31 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i + 8), w1, a31);
    }
    a00 = _mm256_add_ps(a00, a01);
    a10 = _mm256_add_ps(a10, a11);
    a20 = _mm256_add_ps(a20, a21);
    a30 = _mm256_add_ps(a30, a31);
    for (; i + 8 <= n; i += 8) {
        const __m256 w0 = _mm256_loadu_ps(w + i);
        a00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + i), w0, a00);
        a10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + i), w0, a10);
        a20 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + i), w0, a20);
        a30 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + i), w0, a30);
    }
    alignas(32) float t0[8], t1[8], t2[8], t3[8];
    _mm256_store_ps(t0, a00);
    _mm256_store_ps(t1, a10);
    _mm256_store_ps(t2, a20);
    _mm256_store_ps(t3, a30);
    float s0 = (t0[0] + t0[1]) + (t0[2] + t0[3]) + (t0[4] + t0[5]) + (t0[6] + t0[7]);
    float s1 = (t1[0] + t1[1]) + (t1[2] + t1[3]) + (t1[4] + t1[5]) + (t1[6] + t1[7]);
    float s2 = (t2[0] + t2[1]) + (t2[2] + t2[3]) + (t2[4] + t2[5]) + (t2[6] + t2[7]);
    float s3 = (t3[0] + t3[1]) + (t3[2] + t3[3]) + (t3[4] + t3[5]) + (t3[6] + t3[7]);
    for (; i < n; ++i) {
        const float wi = w[i];
        s0 += x0[i] * wi;
        s1 += x1[i] * wi;
        s2 += x2[i] * wi;
        s3 += x3[i] * wi;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
}
#endif

inline float dsv41_dot_f32(const float * a, const float * b, int n) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (has_avx2) return dsv41_dot_f32_avx2(a, b, n);
#endif
    return dsv41_dot_f32_scalar(a, b, n);
}

inline void dsv41_dot4_f32(const float * x0, const float * x1, const float * x2, const float * x3,
                           const float * w, int n, float out[4]) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (has_avx2) { dsv41_dot4_f32_avx2(x0, x1, x2, x3, w, n, out); return; }
#endif
    out[0] = dsv41_dot_f32_scalar(x0, w, n);
    out[1] = dsv41_dot_f32_scalar(x1, w, n);
    out[2] = dsv41_dot_f32_scalar(x2, w, n);
    out[3] = dsv41_dot_f32_scalar(x3, w, n);
}

}  // namespace

// Unified 3L MTP Super-Graph builder for max_seqs in {1 (T=5/7), 4 (T=20), 8 (T=40)}.

bool dsv41_rank_engine::build_mtp_batched_plan_impl(int                                   max_seqs,
                                                    std::vector<dsv41_mtp_rank_buffers> & bufs_vec,
                                                    std::vector<dsv41_mtp_exec_plan> &    plans_vec,
                                                    std::vector<std::vector<uint16_t>> &  logits_host_vec,
                                                    int                                   rps_override) {
    if (!ready_ || !mtp_aux_.loaded || (max_seqs != 1 && max_seqs != 4 && max_seqs != 8)) return false;
    if (!rt_.shmem_active() || shard_world() <= 1 || !rt_.shmem_attn_partial() || !rt_.shmem_moe_partial()) return false;

    const int    rps        = (rps_override > 0) ? rps_override : DSV41_DSPARK_BLOCK_SIZE;
    const int    rows       = max_seqs * rps;
    const size_t h_bytes    = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t res_bytes  = (size_t) rows * DSV41_HC_STREAMS * h_bytes;
    const size_t full_bytes = (size_t) rows * h_bytes;
    const size_t pre_bytes  = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
    const size_t comb_bytes = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t rot_bytes  = (size_t) rows * 32u * sizeof(float);
    const size_t wkv_bytes  = (size_t) max_seqs * (size_t) DSV41_DSPARK_WIN_SIZE * 512u * sizeof(uint16_t);
    const size_t wval_bytes = (size_t) max_seqs * (size_t) DSV41_DSPARK_WIN_SIZE;
    const size_t log_bytes  = (size_t) rows * (size_t) mtp_aux_.vocab_shard * sizeof(uint16_t);
    if (full_bytes > rt_.shmem_partial_bytes()) return false;

    for (int r = 0; r < cfg_.world; ++r) {
        const auto & rw     = weights_[(size_t) r];
        const auto & rk     = resolved_[(size_t) r];
        const mc_kernel_handle * ksuper =
            (rows == 5)  ? rk.dspark_mtp_3l_super_t5  :
            (rows == 7)  ? rk.dspark_mtp_3l_super_t7  :
            (rows == 20) ? rk.dspark_mtp_3l_super_t20 : rk.dspark_mtp_3l_super_t40;
        if (!ksuper || !rw.mtp_loaded || rw.mtp_super_banks.empty() || !using_mxfp8_lm_head(r)) return false;

        bool has_top256 = false;
        for (const auto & on : ksuper->output_names) {
            if (on == "out_top256_val") { has_top256 = true; break; }
        }

        auto &     mb = bufs_vec[(size_t) r];
        const auto il = dsv41_mtp_input_slab_layout::make(rows, max_seqs, cfg_.hidden);
        if (!mb.allocated) {
            mb.residual     = rt_.alloc(r, res_bytes);
            mb.residual_alt = rt_.alloc(r, res_bytes);
            mb.attn_full    = { r, rt_.shmem_attn_partial(), rt_.shmem_partial_bytes() };
            mb.ar_recv      = { r, rt_.shmem_moe_partial(),  rt_.shmem_partial_bytes() };
            mb.mhc_pre_a    = rt_.alloc(r, pre_bytes);
            mb.mhc_pre_b    = rt_.alloc(r, pre_bytes);
            mb.mhc_post_a   = rt_.alloc(r, pre_bytes);
            mb.mhc_post_b   = rt_.alloc(r, pre_bytes);
            mb.mhc_comb_a   = rt_.alloc(r, comb_bytes);
            mb.mhc_comb_b   = rt_.alloc(r, comb_bytes);
            mb.valid_mask   = rt_.alloc(r, (size_t) rows);
            mb.init_branch  = rt_.alloc(r, full_bytes);
            mb.init_pre     = rt_.alloc(r, pre_bytes);
            mb.init_post    = rt_.alloc(r, pre_bytes);
            mb.init_comb    = rt_.alloc(r, comb_bytes);
            std::vector<uint16_t> z_br((size_t) rows * (size_t) cfg_.hidden, 0);
            std::vector<float>    z_post((size_t) rows * DSV41_HC_STREAMS, 0.0f);
            std::vector<float>    i_pre((size_t) rows * DSV41_HC_STREAMS, 0.0f);
            std::vector<float>    i_comb((size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
            std::vector<uint8_t>  v_ones((size_t) rows, 1u);
            for (int t = 0; t < rows; ++t) {
                i_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
                for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
                    i_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
                }
            }
            if (rt_.kind() == mc_backend_kind::AXCL) {
                rt_.memcpy_h2d(r, mb.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t), false);
                rt_.memcpy_h2d(r, mb.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float), false);
                rt_.memcpy_h2d(r, mb.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float), false);
                rt_.memcpy_h2d(r, mb.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float), false);
                rt_.memcpy_h2d(r, mb.valid_mask.ptr,  v_ones.data(), v_ones.size(), false);
            } else {
                if (mb.init_branch.ptr) std::memcpy(mb.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t));
                if (mb.init_pre.ptr)    std::memcpy(mb.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float));
                if (mb.init_post.ptr)   std::memcpy(mb.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float));
                if (mb.init_comb.ptr)   std::memcpy(mb.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float));
                if (mb.valid_mask.ptr)  std::memcpy(mb.valid_mask.ptr,  v_ones.data(), v_ones.size());
            }
            mb.input_slab         = rt_.alloc(r, il.total_bytes);
            mb.pinned_input       = rt_.alloc_pinned_host(il.total_bytes);
            mb.pinned_input_bytes = il.total_bytes;
            mb.uses_top256        = has_top256;
            if (has_top256) {
                mb.top256_val = rt_.alloc(r, (size_t) rows * 256u * sizeof(uint16_t));
                mb.top256_idx = rt_.alloc(r, (size_t) rows * 256u * sizeof(int32_t));
                mb.allocated  = (mb.input_slab.ptr != nullptr && mb.top256_val.ptr != nullptr && mb.top256_idx.ptr != nullptr);
            } else {
                mb.logits_out = rt_.alloc(r, log_bytes);
                mb.allocated  = (mb.input_slab.ptr != nullptr && mb.logits_out.ptr != nullptr);
                logits_host_vec[(size_t) r].resize((size_t) rows * (size_t) mtp_aux_.vocab_shard, 0);
            }
            if (!mb.allocated) return false;
        }

        void * p_vm = slab_ptr_off(mb.input_slab.ptr, il.valid_mask);
        std::map<std::string, mc_io_tensor> in_sg = {
            { "residual",       { slab_ptr_off(mb.input_slab.ptr, il.residual), res_bytes } },
            { "incoming_pre",   { mb.init_pre.ptr, pre_bytes } },
            { "prev_branch",    { mb.init_branch.ptr, full_bytes } },
            { "prev_post",      { mb.init_post.ptr, pre_bytes } },
            { "prev_comb",      { mb.init_comb.ptr, comb_bytes } },
            { "mid_residual",   { mb.residual_alt.ptr, res_bytes } },
            { "mid_pre",        { mb.mhc_pre_b.ptr, pre_bytes } },
            { "mid_post",       { mb.mhc_post_b.ptr, pre_bytes } },
            { "mid_comb",       { mb.mhc_comb_b.ptr, comb_bytes } },
            { "partial_attn",   { mb.attn_full.ptr, full_bytes } },
            { "residual_out",   { mb.residual.ptr, res_bytes } },
            { "next_pre",       { mb.mhc_pre_a.ptr, pre_bytes } },
            { "post",           { mb.mhc_post_a.ptr, pre_bytes } },
            { "comb",           { mb.mhc_comb_a.ptr, comb_bytes } },
            { "partial_moe",    { mb.ar_recv.ptr, full_bytes } },
            { "cos",            { slab_ptr_off(mb.input_slab.ptr, il.cos), rot_bytes } },
            { "sin",            { slab_ptr_off(mb.input_slab.ptr, il.sin), rot_bytes } },
            { "valid",          { p_vm, (size_t) rows } },
            { "window_kv_b",    { slab_ptr_off(mb.input_slab.ptr, il.window_kv[0]), 3u * wkv_bytes } },
            { "window_valid_b", { slab_ptr_off(mb.input_slab.ptr, il.window_valid[0]), 3u * wval_bytes } },
            { "head_norm",      { rw.mtp_norm.ptr, rw.mtp_norm.bytes } },
        };
        for (const auto & [bk, wb] : rw.mtp_super_banks) {
            if (wb.ptr) in_sg[bk] = { wb.ptr, wb.bytes };
        }
        if (auto it = rw.lm_head.find("head_weight"); it != rw.lm_head.end() && it->second.ptr)
            in_sg["head_weight"] = { it->second.ptr, it->second.bytes };
        if (auto it = rw.lm_head.find("head_scale"); it != rw.lm_head.end() && it->second.ptr)
            in_sg["head_scale"] = { it->second.ptr, it->second.bytes };
        std::map<std::string, mc_io_tensor> out_sg;
        if (mb.uses_top256) {
            out_sg["out_top256_val"] = { mb.top256_val.ptr, (size_t) rows * 256u * sizeof(uint16_t) };
            out_sg["out_top256_idx"] = { mb.top256_idx.ptr, (size_t) rows * 256u * sizeof(int32_t) };
        } else {
            out_sg["out_logits"] = { mb.logits_out.ptr, log_bytes };
        }

        auto & plan           = plans_vec[(size_t) r];
        plan                  = {};
        plan.stages.resize(1);
        if (!dsv41_bind_named_io(*ksuper, in_sg, out_sg, plan.stages[0].fused_layer, 0)) {
            std::fprintf(stderr, "[dsv41] ERROR: mtp_3l_super_t%d bind failed rank=%d\n", rows, r);
            std::fflush(stderr);
            return false;
        }
        plan.ready = true;
        if (r == 0) {
            std::fprintf(stderr, "[dsv41] Super-Graph MTP ACTIVE (B=%d, T=%d, top256=%d)\n",
                         max_seqs, rows, mb.uses_top256 ? 1 : 0);
            std::fflush(stderr);
        }
    }
    return true;
}

bool dsv41_rank_engine::build_mtp_exec_plan() {
    return build_mtp_batched_plan_impl(1, mtp_bufs_, mtp_plans_, mtp_logits_host_, DSV41_DSPARK_BLOCK_SIZE);
}

bool dsv41_rank_engine::build_mtp_t7_exec_plan() {
    return build_mtp_batched_plan_impl(1, mtp_t7_bufs_, mtp_t7_plans_, mtp_t7_logits_host_, 7);
}

bool dsv41_rank_engine::build_mtp_batched_exec_plan() {
    return build_mtp_batched_plan_impl(DSV41_DSPARK_MTP_BATCH_SEQS, mtp_bat_bufs_, mtp_bat_plans_, mtp_bat_logits_host_);
}

bool dsv41_rank_engine::build_mtp_batched8_exec_plan() {
    return build_mtp_batched_plan_impl(DSV41_DSPARK_MTP_BATCH8_SEQS, mtp_bat8_bufs_, mtp_bat8_plans_, mtp_bat8_logits_host_);
}

bool dsv41_rank_engine::dspark_mtp_ready() const {
    if (mp_active()) return mp_->caps().dspark_mtp_ready != 0;
    return ready_ && mtp_aux_.loaded && !mtp_plans_.empty() && mtp_plans_[0].ready;
}

bool dsv41_rank_engine::dspark_mtp_t7_ready() const {
    return ready_ && mtp_aux_.loaded && !mtp_t7_plans_.empty() && mtp_t7_plans_[0].ready;
}

bool dsv41_rank_engine::dspark_mtp_batched_ready() const {
    if (mp_active()) return mp_->caps().dspark_mtp_batched_ready != 0;
    return ready_ && mtp_aux_.loaded && !mtp_bat_plans_.empty() && mtp_bat_plans_[0].ready;
}

bool dsv41_rank_engine::dspark_mtp_batched8_ready() const {
    if (mp_active()) return mp_->caps().dspark_mtp_batched8_ready != 0;
    return ready_ && mtp_aux_.loaded && !mtp_bat8_plans_.empty() && mtp_bat8_plans_[0].ready;
}

void dsv41_rank_engine::reset_dspark_window_kv(int slot_id, int pos_from) {
    if (mp_active()) { mp_->reset_slot(slot_id, pos_from, false); return; }
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    if (pos_from <= 0) {
        mtp_win_pos_host_[(size_t) sl].fill(-1);
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            std::fill(mtp_win_kv_host_[(size_t) sl][(size_t) st].begin(),
                      mtp_win_kv_host_[(size_t) sl][(size_t) st].end(), 0);
            std::fill(mtp_win_val_host_[(size_t) sl][(size_t) st].begin(),
                      mtp_win_val_host_[(size_t) sl][(size_t) st].end(), 0);
        }
        return;
    }
    auto & wpos = mtp_win_pos_host_[(size_t) sl];
    for (int w = 0; w < DSV41_DSPARK_WIN_SIZE; ++w) {
        if (wpos[(size_t) w] >= pos_from) {
            wpos[(size_t) w] = -1;
            for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
                mtp_win_val_host_[(size_t) sl][(size_t) st][(size_t) w] = 0u;
            }
        }
    }
}

int dsv41_rank_engine::dspark_window_valid_count(int slot_id) const {
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    int cnt = 0;
    for (uint8_t v : mtp_win_val_host_[(size_t) sl][0]) {
        if (v != 0u) ++cnt;
    }
    return cnt;
}

vocab_shard_top1 dsv41_markov_shard_argmax_topk(const uint16_t * base_bf16,
                                                const float *    head_f32,
                                                const float *    prev_emb_f32,
                                                int              v_shard,
                                                int              mrank,
                                                int              vocab_offset,
                                                int              k_cand) {
    vocab_shard_top1 res;
    if (!base_bf16 || !head_f32 || !prev_emb_f32 || v_shard <= 0 || mrank <= 0) return res;
    const int K = std::clamp(k_cand, 1, v_shard);
    struct cand_t { float b; int j; };
    std::vector<cand_t> heap;
    heap.reserve((size_t) K);
    auto sift_down = [&](int idx) {
        const int n = (int) heap.size();
        while (true) {
            int l = idx * 2 + 1, r = l + 1, m = idx;
            if (l < n && heap[(size_t) l].b < heap[(size_t) m].b) m = l;
            if (r < n && heap[(size_t) r].b < heap[(size_t) m].b) m = r;
            if (m == idx) break;
            std::swap(heap[(size_t) idx], heap[(size_t) m]);
            idx = m;
        }
    };
    for (int j = 0; j < K; ++j) heap.push_back({ bf16_to_f32(base_bf16[j]), j });
    for (int i = K / 2 - 1; i >= 0; --i) sift_down(i);
    float min_b = heap[0].b;
    for (int j = K; j < v_shard; ++j) {
        const float b = bf16_to_f32(base_bf16[j]);
        if (b > min_b) {
            heap[0] = { b, j };
            sift_down(0);
            min_b = heap[0].b;
        }
    }
    float bv = -1e38f;
    int   bj = heap[0].j;
    for (const auto & c : heap) {
        const float sc = c.b + dsv41_dot_f32(head_f32 + (size_t) c.j * (size_t) mrank, prev_emb_f32, mrank);
        if (sc > bv) { bv = sc; bj = c.j; }
    }
    res.val = bv;
    res.id  = vocab_offset + bj;
    return res;
}

bool dsv41_rank_engine::dspark_proj_outputs_kv(int rank) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return false;
    for (const auto * k : resolved_[(size_t) rank].dspark_main_proj) {
        if (!k) continue;
        for (const auto & on : k->output_names) {
            if (on == "out_mtp_kv") return true;
        }
        return false;
    }
    return false;
}

bool dsv41_rank_engine::dspark_proj_has_rope(int rank) const {
    if (!dspark_proj_outputs_kv(rank)) return false;
    for (const auto * k : resolved_[(size_t) rank].dspark_main_proj) {
        if (!k) continue;
        for (const auto & in_n : k->input_names) {
            if (in_n == "cos0") return true;
        }
        return false;
    }
    return false;
}

static constexpr float kMtpConfExitThresh = 0.32f;

// Solo (n_batch==1) Expected-Prefix-Length Markov Beam-4 + Cumulative-Survival Optimal Bucket Gate.
// Double-buffered on (di & 1) so each slot requires only 1 barrier across the 4 ranks.
static int run_mtp_beam_top256_solo(const uint16_t *              vals_bf16,
                                    const int32_t *               gids_i32,
                                    int                           bsz,
                                    int32_t                       anchor_token,
                                    int                           rank,
                                    int                           world,
                                    int                           vocab_size,
                                    int                           vocab_shard,
                                    int                           mrank,
                                    const float *                 emb_tb,
                                    const float *                 head_w,
                                    bool                          allow_t6,
                                    dsv41_mtp_beam_rank_slot      shm_beam[2][4][DSV41_MTP_BEAM_WIDTH],
                                    const std::function<void()> & barrier,
                                    int32_t *                     out_drafts,
                                    bool *                        out_early_stopped) {
    const int v_off   = rank * vocab_shard;
    const int n_steps = std::clamp(bsz, 1, DSV41_SPEC_MAX_K);

    dsv41_mtp_beam_state state;
    state.init(std::clamp(anchor_token, 0, std::max(0, vocab_size - 1)));
    float scores[256]{};

    for (int di = 0; di < n_steps; ++di) {
        const uint16_t * row_v  = vals_bf16 + (size_t) di * 256u;
        const int32_t *  row_g  = gids_i32 + (size_t) di * 256u;
        const int        slot_i = di & 1;

        for (int b = 0; b < state.n_beams; ++b) {
            const float * prev_emb = emb_tb + (size_t) state.beams[(size_t) b].prev_tok * (size_t) mrank;
            for (int i = 0; i < 256; ++i) {
                const int loc = std::clamp(row_g[i] - v_off, 0, vocab_shard - 1);
                scores[i] = bf16_to_f32(row_v[i]) +
                            dsv41_dot_f32(head_w + (size_t) loc * (size_t) mrank, prev_emb, mrank);
            }
            dsv41_beam_local_topk(scores, row_g, 256, DSV41_MTP_BEAM_WIDTH, v_off, shm_beam[slot_i][rank][b]);
        }
        barrier();
        dsv41_beam_step_reduce(state, di, DSV41_MTP_BEAM_WIDTH, world, vocab_size, shm_beam[slot_i]);
    }

    const int fixed_k = dsv41_fixed_draft_k_env();
    const int final_k = (fixed_k > 0)
        ? std::min(fixed_k, n_steps)
        : dsv41_select_optimal_draft_k(state.beams[0].probs, n_steps, allow_t6);
    if (out_early_stopped && final_k < n_steps) *out_early_stopped = true;
    if (rank == 0 && out_drafts) {
        for (int i = 0; i < final_k; ++i) out_drafts[i] = state.beams[0].toks[(size_t) i];
    }
    return final_k;
}

static vocab_shard_top1 dsv41_markov_shard_argmax_from_top256(const uint16_t * vals_bf16,
                                                              const int32_t *  gids_i32,
                                                              const float *    head_f32,
                                                              const float *    prev_emb_f32,
                                                              int              n_cand,
                                                              int              v_shard,
                                                              int              mrank,
                                                              int              vocab_offset,
                                                              float *          out_shard_sum_exp = nullptr) {
    vocab_shard_top1 res;
    if (!vals_bf16 || !gids_i32 || !head_f32 || !prev_emb_f32 || n_cand <= 0 || v_shard <= 0 || mrank <= 0) {
        if (out_shard_sum_exp) *out_shard_sum_exp = 0.0f;
        return res;
    }
    float   scores[256];
    const int n_use = std::min(n_cand, 256);
    float   bv = -1e38f;
    int32_t bi = vocab_offset;
    for (int i = 0; i < n_use; ++i) {
        const int32_t gid = gids_i32[i];
        const int     loc = std::clamp(gid - vocab_offset, 0, v_shard - 1);
        const float   sc  = bf16_to_f32(vals_bf16[i]) +
                            dsv41_dot_f32(head_f32 + (size_t) loc * (size_t) mrank, prev_emb_f32, mrank);
        scores[i] = sc;
        if (sc > bv) { bv = sc; bi = gid; }
    }
    if (out_shard_sum_exp) {
        float sum_e = 0.0f;
        for (int i = 0; i < n_use; ++i) {
            const float d = scores[i] - bv;
            if (d > -20.0f) sum_e += std::exp(d);
        }
        *out_shard_sum_exp = sum_e;
    }
    res.val = bv;
    res.id  = bi;
    return res;
}

// Direct BF16 scatter + 32-dim RoPE from NPU-normalized out_mtp_kv [3, stride_rows, 512]
// (0 CPU GEMM, 0 RMSNorm, 0 SHM, 0 cross-rank barrier).
static void scatter_mtp_window_kv_bf16(int                                          nr,
                                       int                                          apos,
                                       int                                          r0,
                                       int                                          stride_rows,
                                       const uint16_t *                             kv_bf16,
                                       const std::vector<float> &                   rope_cos0,
                                       const std::vector<float> &                   rope_sin0,
                                       int                                          rope_max_pos,
                                       std::array<std::vector<uint16_t>, 3> &       win_kv,
                                       std::array<std::vector<uint8_t>, 3> &        win_val,
                                       std::array<int32_t, DSV41_DSPARK_WIN_SIZE> & win_pos,
                                       bool                                         skip_rope = false) {
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        auto & wk = win_kv[(size_t) st];
        auto & wv = win_val[(size_t) st];
        for (int i = 0; i < nr; ++i) {
            const uint16_t * src   = kv_bf16 + ((size_t) st * (size_t) stride_rows + (size_t) (r0 + i)) * 512u;
            const int        wslot = (apos + i) % DSV41_DSPARK_WIN_SIZE;
            uint16_t *       dst   = wk.data() + (size_t) wslot * 512u;
            if (skip_rope) {
                std::memcpy(dst, src, 512u * sizeof(uint16_t));
            } else {
                const int     pos_i = std::clamp(apos + i, 0, rope_max_pos - 1);
                std::memcpy(dst, src, 448u * sizeof(uint16_t));
                const float * cos_r = rope_cos0.data() + (size_t) pos_i * 32u;
                const float * sin_r = rope_sin0.data() + (size_t) pos_i * 32u;
                for (int d = 0; d < 32; ++d) {
                    const float x0       = bf16_to_f32(src[448 + 2 * d]);
                    const float x1       = bf16_to_f32(src[448 + 2 * d + 1]);
                    dst[448 + 2 * d]     = f32_to_bf16(x0 * cos_r[d] - x1 * sin_r[d]);
                    dst[448 + 2 * d + 1] = f32_to_bf16(x0 * sin_r[d] + x1 * cos_r[d]);
                }
            }
            wv[(size_t) wslot] = 1u;
            if (st == 0) win_pos[(size_t) wslot] = apos + i;
        }
    }
}

bool dsv41_rank_engine::stage_dspark_mtp_kv_local(int bank, int rows, int n_stages,
                                                  const dsv41_mp_seed_stage_desc * stages) {
    if (!ready_ || rows <= 0 || n_stages <= 0 || !stages) return false;
    const int bk = std::clamp(bank, 0, DSV41_SHARED_BANK);
    if (bufs_[(size_t) bk].empty()) return false;
    auto & b0 = bufs_[(size_t) bk][0];
    if (!b0.dspark_mtp_kv.ptr || rows > b0.cap_rows) return false;

    const size_t elems  = (size_t) DSV41_DSPARK_MTP_STAGES * (size_t) rows * 512u;
    const size_t nbytes = elems * sizeof(uint16_t);
    mtp_commit_bf16_.resize(elems);
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(mtp_commit_bf16_.data(), b0.dspark_mtp_kv.ptr, nbytes);
    } else if (!rt_.memcpy_d2h(0, mtp_commit_bf16_.data(), b0.dspark_mtp_kv.ptr, nbytes, false)) {
        return false;
    }
    for (int si = 0; si < n_stages; ++si) {
        const auto & ss = stages[si];
        const int sl = std::clamp(ss.slot_id, 0, DSV41_MAX_SLOTS - 1);
        const int nr = std::clamp(ss.n_rows, 0, DSV41_DSPARK_MTP_ROWS);
        const int ro = std::max(0, ss.src_row_off);
        if (nr <= 0 || ro + nr > rows) continue;
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const uint16_t * src = mtp_commit_bf16_.data() + ((size_t) st * (size_t) rows + (size_t) ro) * 512u;
            std::memcpy(staged_mtp_kv_[(size_t) sl][(size_t) st][0].data(), src, (size_t) nr * 512u * sizeof(uint16_t));
        }
    }
    return true;
}

bool dsv41_rank_engine::commit_dspark_mtp_kv_batch_local(int n_commits, const dsv41_mp_commit_desc * commits) {
    if (!ready_ || !mtp_aux_.loaded || !commits || n_commits <= 0) return false;
    const int  nc        = std::min<int>(n_commits, DSV41_MAX_SLOTS);
    const bool skip_rope = dspark_proj_has_rope(0);
    int        max_pos   = 4096;
    for (int ci = 0; ci < nc; ++ci) {
        const int nr = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
        max_pos = std::max(max_pos, commits[ci].accept_start_pos + nr + 64);
    }
    if (!skip_rope) ensure_rope_tables(max_pos);
    for (int ci = 0; ci < nc; ++ci) {
        const int sl = std::clamp(commits[ci].slot_id, 0, DSV41_MAX_SLOTS - 1);
        const int nr = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
        if (nr <= 0) continue;
        scatter_mtp_window_kv_bf16(nr, commits[ci].accept_start_pos, 0, DSV41_DSPARK_MTP_ROWS,
                                   staged_mtp_kv_[(size_t) sl][0][0].data(),
                                   rope_cos_tbl_[0], rope_sin_tbl_[0], rope_max_pos_,
                                   mtp_win_kv_host_[(size_t) sl], mtp_win_val_host_[(size_t) sl],
                                   mtp_win_pos_host_[(size_t) sl], skip_rope);
    }
    return true;
}

bool dsv41_rank_engine::commit_dspark_mtp_kv_dev_local(int slot_id, int src_bank, int row_start,
                                                       int n_acc, int accept_start_pos) {
    if (!dspark_mtp_ready() || n_acc <= 0) return false;
    const int bank = std::clamp(src_bank, 0, DSV41_SHARED_BANK);
    auto &    b0   = bufs_[(size_t) bank][0];
    const int stride_rows = (b0.last_dspark_rows > 0) ? b0.last_dspark_rows : b0.cap_rows;
    if (!b0.dspark_mtp_kv.ptr || row_start < 0 || row_start + n_acc > stride_rows) return false;
    const int  sl        = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const bool skip_rope = dspark_proj_has_rope(0);

    const size_t elems  = (size_t) DSV41_DSPARK_MTP_STAGES * (size_t) stride_rows * 512u;
    const size_t nbytes = elems * sizeof(uint16_t);
    mtp_commit_bf16_.resize(elems);
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(mtp_commit_bf16_.data(), b0.dspark_mtp_kv.ptr, nbytes);
    } else if (!rt_.memcpy_d2h(0, mtp_commit_bf16_.data(), b0.dspark_mtp_kv.ptr, nbytes, false)) {
        return false;
    }
    if (!skip_rope) ensure_rope_tables(std::max(4096, accept_start_pos + n_acc + 64));
    scatter_mtp_window_kv_bf16(n_acc, accept_start_pos, row_start, stride_rows, mtp_commit_bf16_.data(),
                               rope_cos_tbl_[0], rope_sin_tbl_[0], rope_max_pos_,
                               mtp_win_kv_host_[(size_t) sl], mtp_win_val_host_[(size_t) sl],
                               mtp_win_pos_host_[(size_t) sl], skip_rope);
    return true;
}

bool dsv41_rank_engine::snapshot_dspark_main_x(int src_bank, int rows, std::vector<uint16_t> & out_bf16) {
    if (!ready_ || rows <= 0) return false;
    const int bank = std::clamp(src_bank, 0, DSV41_SHARED_BANK);
    if (bufs_[(size_t) bank].empty()) return false;
    auto & b0 = bufs_[(size_t) bank][0];
    if (!b0.dspark_seed.ptr || rows > b0.cap_rows) return false;
    const size_t elems  = (size_t) rows * (size_t) cfg_.hidden;
    const size_t nbytes = elems * sizeof(uint16_t);
    out_bf16.resize(elems);
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(out_bf16.data(), b0.dspark_seed.ptr, nbytes);
        return true;
    }
    return rt_.memcpy_d2h(0, out_bf16.data(), b0.dspark_seed.ptr, nbytes, false);
}

bool dsv41_rank_engine::commit_dspark_main_x(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos,
                                             multichip_scheduler * sched) {
    (void) sched;
    return mp_active() ? mp_->commit_dspark_main_x(slot_id, src_bank, row_start, n_acc, accept_start_pos) : false;
}

bool dsv41_rank_engine::commit_and_propose_dspark_mp(const std::vector<dsv41_mp_commit_desc> & commits,
                                                     int                                       n_propose,
                                                     const int *                               slot_ids,
                                                     const int32_t *                           anchor_tokens,
                                                     const int32_t *                           anchor_pos,
                                                     const int *                               n_max_per_seq,
                                                     int32_t * const *                         out_drafts,
                                                     int32_t *                                 out_n_drafts,
                                                     bool                                      allow_t6) {
    if (!mp_active()) return false;
    return mp_->commit_and_propose_dspark(commits, n_propose, slot_ids, anchor_tokens, anchor_pos,
                                          n_max_per_seq, out_drafts, out_n_drafts, allow_t6);
}

// Shared RMSNorm + RoPE scatter into one slot's 128-entry MTP sliding window KV ring.
static void scatter_mtp_window_kv_rows(int                                                 nr,
                                       int                                                 apos,
                                       int                                                 r0,
                                       int                                                 total_rows,
                                       const float *                                       shm_commit_kv,
                                       const std::array<std::vector<float>, 3> &           stage_kvn_f32,
                                       const std::vector<float> &                          rope_cos0,
                                       const std::vector<float> &                          rope_sin0,
                                       int                                                 rope_max_pos,
                                       std::array<std::vector<uint16_t>, 3> &              win_kv,
                                       std::array<std::vector<uint8_t>, 3> &               win_val,
                                       std::array<int32_t, DSV41_DSPARK_WIN_SIZE> &        win_pos) {
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const float * kvn = stage_kvn_f32[(size_t) st].data();
        auto &        wk  = win_kv[(size_t) st];
        auto &        wv  = win_val[(size_t) st];
        for (int i = 0; i < nr; ++i) {
            const float * kv  = shm_commit_kv + ((size_t) st * (size_t) total_rows + (size_t) (r0 + i)) * 512u;
            double        ssq = 0.0;
            for (int c = 0; c < 512; ++c) ssq += (double) kv[c] * (double) kv[c];
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ssq / 512.0) + 1e-20f);
            const int   pos_i   = std::clamp(apos + i, 0, rope_max_pos - 1);
            const int   wslot   = (apos + i) % DSV41_DSPARK_WIN_SIZE;
            uint16_t *  dst     = wk.data() + (size_t) wslot * 512u;
            for (int c = 0; c < 448; ++c) {
                dst[c] = f32_to_bf16(kv[c] * inv_rms * kvn[c]);
            }
            const float * cos_r = rope_cos0.data() + (size_t) pos_i * 32u;
            const float * sin_r = rope_sin0.data() + (size_t) pos_i * 32u;
            for (int d = 0; d < 32; ++d) {
                const float x0       = bf16_to_f32(f32_to_bf16(kv[448 + 2 * d]     * inv_rms * kvn[448 + 2 * d]));
                const float x1       = bf16_to_f32(f32_to_bf16(kv[448 + 2 * d + 1] * inv_rms * kvn[448 + 2 * d + 1]));
                dst[448 + 2 * d]     = f32_to_bf16(x0 * cos_r[d] - x1 * sin_r[d]);
                dst[448 + 2 * d + 1] = f32_to_bf16(x0 * sin_r[d] + x1 * cos_r[d]);
            }
            wv[(size_t) wslot] = 1u;
            if (st == 0) win_pos[(size_t) wslot] = apos + i;
        }
    }
}

bool dsv41_rank_engine::commit_dspark_main_x_batch_mp_worker(int                          n_commits,
                                                             const dsv41_mp_commit_desc * commits,
                                                             const uint16_t               staged_seed[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS][DSV41_HIDDEN],
                                                             float *                      shm_commit_kv,
                                                             const std::function<void()> & barrier) {
    if (!ready_ || !mtp_aux_.loaded || !commits || n_commits <= 0 || !shm_commit_kv) return false;
    const size_t h    = (size_t) cfg_.hidden;
    const int    gr   = shard_rank(0);
    const int    sh_w = shard_world();

    int total_rows = 0, max_pos = 4096;
    std::array<int, DSV41_MAX_SLOTS> row_base{};
    const int nc = std::min<int>(n_commits, DSV41_MAX_SLOTS);
    for (int ci = 0; ci < nc; ++ci) {
        row_base[(size_t) ci] = total_rows;
        const int nr = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
        total_rows += nr;
        max_pos = std::max(max_pos, commits[ci].accept_start_pos + nr + 64);
    }
    if (total_rows <= 0) return true;
    if (total_rows > DSV41_MP_MAX_SEED_ROWS) {
        for (int ci = 0; ci < nc; ++ci) {
            const int sl = std::clamp(commits[ci].slot_id, 0, DSV41_MAX_SLOTS - 1);
            const int nr = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
            if (nr > 0 && !commit_dspark_main_x_host_mp_worker(sl, staged_seed[sl][0], nr,
                                                               commits[ci].accept_start_pos, shm_commit_kv, barrier)) {
                return false;
            }
        }
        return true;
    }

    ensure_rope_tables(max_pos);
    mtp_commit_f32_.resize((size_t) total_rows * h);
    for (int ci = 0; ci < nc; ++ci) {
        const int        sl  = std::clamp(commits[ci].slot_id, 0, DSV41_MAX_SLOTS - 1);
        const int        nr  = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
        const uint16_t * src = staged_seed[sl][0];
        float *          dst = mtp_commit_f32_.data() + (size_t) row_base[(size_t) ci] * h;
        for (size_t i = 0; i < (size_t) nr * h; ++i) dst[i] = bf16_to_f32(src[i]);
    }

    const int chunk = 512 / std::max(1, sh_w);
    const int c_beg = gr * chunk;
    const int c_end = (gr + 1 == sh_w) ? 512 : c_beg + chunk;
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const float * wkv   = mtp_aux_.stage_wkv_f32[(size_t) st].data();
        float *       kv_st = shm_commit_kv + (size_t) st * (size_t) total_rows * 512u;
        for (int c = c_beg; c < c_end; ++c) {
            const float * w_c = wkv + (size_t) c * h;
            int r = 0;
            for (; r + 4 <= total_rows; r += 4) {
                float out4[4];
                dsv41_dot4_f32(mtp_commit_f32_.data() + (size_t) (r + 0) * h,
                               mtp_commit_f32_.data() + (size_t) (r + 1) * h,
                               mtp_commit_f32_.data() + (size_t) (r + 2) * h,
                               mtp_commit_f32_.data() + (size_t) (r + 3) * h,
                               w_c, (int) h, out4);
                kv_st[(size_t) (r + 0) * 512u + (size_t) c] = out4[0];
                kv_st[(size_t) (r + 1) * 512u + (size_t) c] = out4[1];
                kv_st[(size_t) (r + 2) * 512u + (size_t) c] = out4[2];
                kv_st[(size_t) (r + 3) * 512u + (size_t) c] = out4[3];
            }
            for (; r < total_rows; ++r) {
                kv_st[(size_t) r * 512u + (size_t) c] = dsv41_dot_f32(mtp_commit_f32_.data() + (size_t) r * h, w_c, (int) h);
            }
        }
    }
    if (barrier) barrier();

    for (int ci = 0; ci < nc; ++ci) {
        const int sl = std::clamp(commits[ci].slot_id, 0, DSV41_MAX_SLOTS - 1);
        const int nr = std::clamp(commits[ci].n_acc, 0, DSV41_DSPARK_MTP_ROWS);
        scatter_mtp_window_kv_rows(nr, commits[ci].accept_start_pos, row_base[(size_t) ci], total_rows,
                                   shm_commit_kv, mtp_aux_.stage_kvn_f32, rope_cos_tbl_[0], rope_sin_tbl_[0],
                                   rope_max_pos_, mtp_win_kv_host_[(size_t) sl], mtp_win_val_host_[(size_t) sl],
                                   mtp_win_pos_host_[(size_t) sl]);
    }
    return true;
}

bool dsv41_rank_engine::commit_dspark_main_x_host_mp_worker(int                           slot_id,
                                                            const uint16_t *              main_x_bf16,
                                                            int                           n_acc,
                                                            int                           accept_start_pos,
                                                            float *                       shm_commit_kv,
                                                            const std::function<void()> & barrier) {
    if (!ready_ || !mtp_aux_.loaded || !main_x_bf16 || n_acc <= 0 || !shm_commit_kv) return false;
    if (n_acc > DSV41_MP_MAX_SEED_ROWS) {
        for (int off = 0; off < n_acc; off += DSV41_MP_MAX_SEED_ROWS) {
            const int cnt = std::min(DSV41_MP_MAX_SEED_ROWS, n_acc - off);
            if (!commit_dspark_main_x_host_mp_worker(slot_id, main_x_bf16 + (size_t) off * (size_t) cfg_.hidden,
                                                     cnt, accept_start_pos + off, shm_commit_kv, barrier)) return false;
        }
        return true;
    }
    const int    sl   = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const size_t h    = (size_t) cfg_.hidden;
    const int    gr   = shard_rank(0);
    const int    sh_w = shard_world();

    mtp_commit_f32_.resize((size_t) n_acc * h);
    for (size_t i = 0; i < mtp_commit_f32_.size(); ++i) mtp_commit_f32_[i] = bf16_to_f32(main_x_bf16[i]);
    ensure_rope_tables(std::max(4096, accept_start_pos + n_acc + 64));

    const int chunk = 512 / std::max(1, sh_w);
    const int c_beg = gr * chunk;
    const int c_end = (gr + 1 == sh_w) ? 512 : c_beg + chunk;
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        const float * wkv = mtp_aux_.stage_wkv_f32[(size_t) st].data();
        for (int i = 0; i < n_acc; ++i) {
            const float * xrow = mtp_commit_f32_.data() + (size_t) i * h;
            float *       kv   = shm_commit_kv + ((size_t) st * (size_t) n_acc + (size_t) i) * 512u;
            for (int c = c_beg; c < c_end; ++c) kv[c] = dsv41_dot_f32(xrow, wkv + (size_t) c * h, (int) h);
        }
    }
    if (barrier) barrier();

    scatter_mtp_window_kv_rows(n_acc, accept_start_pos, 0, n_acc, shm_commit_kv, mtp_aux_.stage_kvn_f32,
                               rope_cos_tbl_[0], rope_sin_tbl_[0], rope_max_pos_,
                               mtp_win_kv_host_[(size_t) sl], mtp_win_val_host_[(size_t) sl],
                               mtp_win_pos_host_[(size_t) sl]);
    return true;
}

bool dsv41_rank_engine::commit_dspark_main_x_mp_worker(int                           slot_id,
                                                       int                           src_bank,
                                                       int                           row_start,
                                                       int                           n_acc,
                                                       int                           accept_start_pos,
                                                       float *                       shm_commit_kv,
                                                       const std::function<void()> & barrier) {
    if (!dspark_mtp_ready() || n_acc <= 0) return false;
    const int bank = std::clamp(src_bank, 0, DSV41_SHARED_BANK);
    auto &    b0   = bufs_[(size_t) bank][0];
    if (!b0.dspark_seed.ptr || row_start < 0 || row_start + n_acc > b0.cap_rows) return false;
    const size_t h      = (size_t) cfg_.hidden;
    const size_t nbytes = (size_t) n_acc * h * sizeof(uint16_t);
    mtp_commit_bf16_.resize((size_t) n_acc * h);
    const uint8_t * src = static_cast<const uint8_t *>(b0.dspark_seed.ptr) + (size_t) row_start * h * sizeof(uint16_t);
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(mtp_commit_bf16_.data(), src, nbytes);
    } else if (!rt_.memcpy_d2h(0, mtp_commit_bf16_.data(), src, nbytes, false)) {
        return false;
    }
    return commit_dspark_main_x_host_mp_worker(slot_id, mtp_commit_bf16_.data(), n_acc, accept_start_pos, shm_commit_kv, barrier);
}

int dsv41_rank_engine::propose_dspark_draft_mp_worker(int                             slot_id,
                                                      const dsv41_safetensors_index & idx,
                                                      int32_t                         anchor_token,
                                                      int32_t                         anchor_pos,
                                                      int                             n_max,
                                                      comm_group &                    comm,
                                                      multichip_scheduler &           sched,
                                                      float *                         shm_lb_row,
                                                      vocab_shard_top1 *              shm_best_row,
                                                      const std::function<void()> &   barrier,
                                                      int32_t *                       out_drafts,
                                                      dsv41_mtp_beam_rank_slot        shm_beam[2][4][DSV41_MTP_BEAM_WIDTH],
                                                      bool                            allow_t6) {
    if (!out_drafts || n_max <= 0) return 0;
    float   local_lb[DSV41_MAX_SLOTS][4]{};
    float (*lb_ptr)[4]  = shm_lb_row ? reinterpret_cast<float (*)[4]>(shm_lb_row) : local_lb;
    int32_t drafts_buf[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS]{};
    // Native 1-Pass T=7 MTP Super-Graph when K > 5 (default optimal path).
    if (n_max > DSV41_DSPARK_BLOCK_SIZE && dspark_mtp_t7_ready()) {
        const int t7_lim = std::min(n_max, 7);
        int32_t   n_out  = 0;
        bool      early  = false;
        if (!propose_dspark_draft_batch_mp_worker(1, &slot_id, idx, &anchor_token, &anchor_pos, &t7_lim,
                                                  comm, sched, lb_ptr,
                                                  reinterpret_cast<vocab_shard_top1 (*)[4]>(shm_best_row),
                                                  barrier, drafts_buf, &n_out, &early, /*use_t7_solo=*/true,
                                                  shm_beam, allow_t6)) {
            return 0;
        }
        if (shard_rank(0) == 0 && n_out > 0) {
            std::memcpy(out_drafts, drafts_buf[0], (size_t) n_out * sizeof(int32_t));
        }
        return n_out;
    }

    const int pass1_lim = std::min(n_max, DSV41_DSPARK_BLOCK_SIZE);
    int32_t   n_out     = 0;
    bool      early_p1  = false;
    // Both shm_lb_row and shm_best_row are shared across MP ranks for cross-rank top-1 + confidence reduction.
    if (!propose_dspark_draft_batch_mp_worker(1, &slot_id, idx, &anchor_token, &anchor_pos, &pass1_lim,
                                              comm, sched, lb_ptr,
                                              reinterpret_cast<vocab_shard_top1 (*)[4]>(shm_best_row),
                                              barrier, drafts_buf, &n_out, &early_p1, /*use_t7_solo=*/false,
                                              shm_beam, allow_t6)) {
        return 0;
    }
    if (shard_rank(0) == 0 && n_out > 0) {
        std::memcpy(out_drafts, drafts_buf[0], (size_t) n_out * sizeof(int32_t));
    }
    // Skip Pass 2 whenever Pass 1 triggered low-confidence early-exit (unless GGML_AXERA_DSV41_FIXED_DRAFT_K > 5).
    const bool force_p2 = (dsv41_fixed_draft_k_env() > DSV41_DSPARK_BLOCK_SIZE);
    if (n_max > DSV41_DSPARK_BLOCK_SIZE && n_out == pass1_lim && (!early_p1 || force_p2)) {
        // 2-pass 3L MTP (K=7 -> T=8): entered only when Pass 1 stayed high-confidence across all 5 steps.
        if (shard_rank(0) == 0) shm_best_row[0].id = drafts_buf[0][pass1_lim - 1];
        if (barrier) barrier();
        const int32_t anch2  = shm_best_row[0].id;
        if (barrier) barrier();
        const int32_t pos2   = anchor_pos + pass1_lim;
        const int     lim2   = std::min(n_max - pass1_lim, DSV41_DSPARK_BLOCK_SIZE);
        int32_t       n_out2 = 0;
        int32_t       drafts_buf2[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS]{};
        if (propose_dspark_draft_batch_mp_worker(1, &slot_id, idx, &anch2, &pos2, &lim2,
                                                 comm, sched, lb_ptr,
                                                 reinterpret_cast<vocab_shard_top1 (*)[4]>(shm_best_row),
                                                 barrier, drafts_buf2, &n_out2)) {
            if (shard_rank(0) == 0 && n_out2 > 0) {
                const int take2 = std::min<int>(n_out2, DSV41_DSPARK_MTP_ROWS - n_out);
                if (take2 > 0) std::memcpy(out_drafts + n_out, drafts_buf2[0], (size_t) take2 * sizeof(int32_t));
                n_out += take2;
            }
        }
    }
    return n_out;
}

bool dsv41_rank_engine::propose_dspark_draft_batch_2pass_mp_worker(int                             n_batch,
                                                                   const int *                     slot_ids,
                                                                   const dsv41_safetensors_index & idx,
                                                                   const int32_t *                 anchor_tokens,
                                                                   const int32_t *                 anchor_pos,
                                                                   const int *                     n_max_per_seq,
                                                                   comm_group &                    comm,
                                                                   multichip_scheduler &           sched,
                                                                   float                           shm_lb[DSV41_MAX_SLOTS][4],
                                                                   vocab_shard_top1                shm_best[DSV41_MAX_SLOTS][4],
                                                                   const std::function<void()> &   barrier,
                                                                   int32_t                         out_drafts[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS],
                                                                   int32_t *                       out_n_drafts) {
    if (n_batch <= 0 || n_batch > DSV41_MAX_SLOTS || !slot_ids || !anchor_tokens || !anchor_pos || !n_max_per_seq) {
        return false;
    }
    // Pass 1: draft up to 5 tokens/seq on existing mtp_3l_super_t20/t40 kernels.
    std::array<int, DSV41_MAX_SLOTS> p1_lim{};
    const bool need_p2 = dsv41_mtp_2pass_plan_p1(n_batch, n_max_per_seq, p1_lim.data());
    if (!propose_dspark_draft_batch_mp_worker(n_batch, slot_ids, idx, anchor_tokens, anchor_pos, p1_lim.data(),
                                              comm, sched, shm_lb, shm_best, barrier, out_drafts, out_n_drafts)) {
        return false;
    }
    if (!need_p2) return true;

    // Broadcast rank-0 Pass-1 last draft token via shm_best[bi][0].id so all 4 workers share identical Pass-2 anchors.
    const int gr = shard_rank(0);
    if (gr == 0) {
        for (int bi = 0; bi < n_batch; ++bi) {
            const int n1 = (out_n_drafts && out_n_drafts[bi] > 0) ? out_n_drafts[bi] : 0;
            shm_best[bi][0].id = (n1 == p1_lim[(size_t) bi]) ? out_drafts[bi][n1 - 1] : -1;
        }
    }
    if (barrier) barrier();

    std::array<int32_t, DSV41_MAX_SLOTS> p1_last{};
    for (int bi = 0; bi < n_batch; ++bi) p1_last[(size_t) bi] = shm_best[bi][0].id;
    const dsv41_mtp_2pass_batch_plan pl =
        dsv41_mtp_2pass_plan_p2(n_batch, slot_ids, anchor_pos, n_max_per_seq, p1_lim.data(), p1_last.data());
    if (barrier) barrier();
    if (pl.p2_cnt == 0) return true;

    int32_t p2_drafts[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS]{};
    int32_t p2_got[DSV41_MAX_SLOTS]{};
    if (!propose_dspark_draft_batch_mp_worker(pl.p2_cnt, pl.p2_slots.data(), idx, pl.p2_anch.data(), pl.p2_pos.data(),
                                              pl.p2_lim.data(), comm, sched, /*shm_lb=*/nullptr, shm_best, barrier,
                                              p2_drafts, p2_got)) {
        return true;  // Keep valid Pass-1 drafts if Pass 2 unavailable.
    }
    if (gr == 0 && out_n_drafts) {
        dsv41_mtp_2pass_merge<DSV41_DSPARK_MTP_ROWS>(pl, p2_drafts, p2_got, out_drafts, out_n_drafts);
    }
    return true;
}

bool dsv41_rank_engine::propose_dspark_draft_batch_mp_worker(int                             n_batch,
                                                             const int *                     slot_ids,
                                                             const dsv41_safetensors_index & idx,
                                                             const int32_t *                 anchor_tokens,
                                                             const int32_t *                 anchor_pos,
                                                             const int *                     n_max_per_seq,
                                                             comm_group &                    comm,
                                                             multichip_scheduler &           sched,
                                                             float                           shm_lb[DSV41_MAX_SLOTS][4],
                                                             vocab_shard_top1                shm_best[DSV41_MAX_SLOTS][4],
                                                             const std::function<void()> &   barrier,
                                                             int32_t                         out_drafts[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS],
                                                             int32_t *                       out_n_drafts,
                                                             bool *                          out_early_stopped,
                                                             bool                            use_t7_solo,
                                                             dsv41_mtp_beam_rank_slot        shm_beam[2][4][DSV41_MTP_BEAM_WIDTH],
                                                             bool                            allow_t6) {
    (void) comm;
    (void) sched;
    if (out_early_stopped) *out_early_stopped = false;
    if (n_batch <= 0 || !idx.loaded()) return false;

    const bool use_t7   = (use_t7_solo && n_batch == 1 && dspark_mtp_t7_ready());
    const bool use1     = (!use_t7 && n_batch == 1 && dspark_mtp_ready());
    const bool use8     = (!use_t7 && !use1 && n_batch > DSV41_DSPARK_MTP_BATCH_SEQS && dspark_mtp_batched8_ready());
    const int  max_seqs = (use_t7 || use1) ? 1 : (use8 ? DSV41_DSPARK_MTP_BATCH8_SEQS : DSV41_DSPARK_MTP_BATCH_SEQS);
    auto &     bufs_vec        = use_t7 ? mtp_t7_bufs_        : (use1 ? mtp_bufs_        : (use8 ? mtp_bat8_bufs_        : mtp_bat_bufs_));
    auto &     plans_vec       = use_t7 ? mtp_t7_plans_       : (use1 ? mtp_plans_       : (use8 ? mtp_bat8_plans_       : mtp_bat_plans_));
    auto &     logits_host_vec = use_t7 ? mtp_t7_logits_host_ : (use1 ? mtp_logits_host_ : (use8 ? mtp_bat8_logits_host_ : mtp_bat_logits_host_));
    if (n_batch > max_seqs || plans_vec.empty() || !plans_vec[0].ready) return false;

    const int rps      = use_t7 ? 7 : DSV41_DSPARK_BLOCK_SIZE;
    const int rows_tot = max_seqs * rps;
    const int gr       = shard_rank(0);
    const int sh_w     = shard_world();

    if (mtp_noise_emb_bf16_.size() != (size_t) DSV41_HIDDEN) {
        int32_t nid = DSV41_DSPARK_NOISE_ID;
        mtp_noise_emb_bf16_.assign((size_t) DSV41_HIDDEN, 0);
        if (!idx.pread_embedding_rows_bf16("embed.weight", &nid, 1, cfg_.hidden, mtp_noise_emb_bf16_.data()) &&
            !idx.pread_embedding_rows_bf16("model.embed_tokens.weight", &nid, 1, cfg_.hidden, mtp_noise_emb_bf16_.data())) {
            mtp_noise_emb_bf16_.clear();
            return false;
        }
    }

    std::array<int, DSV41_MAX_SLOTS>     slots{}, block_sizes{};
    std::array<int32_t, DSV41_MAX_SLOTS> anch_ids{};
    int max_p = 16;
    for (int bi = 0; bi < n_batch; ++bi) {
        slots[(size_t) bi]       = std::clamp(slot_ids[bi], 0, DSV41_MAX_SLOTS - 1);
        block_sizes[(size_t) bi] = std::clamp(n_max_per_seq[bi], 1, rps);
        anch_ids[(size_t) bi]    = std::max(0, anchor_tokens[bi]);
        max_p = std::max(max_p, std::max(0, anchor_pos[bi]) + rps + 16);
    }

    mtp_anch_emb_buf_.resize((size_t) n_batch * DSV41_HIDDEN);
    if (!idx.pread_embedding_rows_bf16("embed.weight", anch_ids.data(), n_batch, cfg_.hidden, mtp_anch_emb_buf_.data()) &&
        !idx.pread_embedding_rows_bf16("model.embed_tokens.weight", anch_ids.data(), n_batch, cfg_.hidden, mtp_anch_emb_buf_.data())) {
        return false;
    }
    auto & anch_embs = mtp_anch_emb_buf_;

    auto & mb = bufs_vec[0];
    const auto il = dsv41_mtp_input_slab_layout::make(rows_tot, max_seqs, cfg_.hidden);
    if (!mb.input_slab.ptr || !mb.pinned_input || mb.pinned_input_bytes < il.total_bytes) return false;
    uint8_t *  sh     = static_cast<uint8_t *>(mb.pinned_input);
    uint16_t * res4_p = reinterpret_cast<uint16_t *>(sh + il.residual);
    uint8_t *  vm_p   = sh + il.valid_mask;
    float *    cos_p  = reinterpret_cast<float *>(sh + il.cos);
    float *    sin_p  = reinterpret_cast<float *>(sh + il.sin);

    std::memset(vm_p, 0, (size_t) rows_tot);
    std::memset(cos_p, 0, (size_t) rows_tot * 32u * sizeof(float));
    std::memset(sin_p, 0, (size_t) rows_tot * 32u * sizeof(float));
    ensure_rope_tables(max_p);

    for (int bi = 0; bi < max_seqs; ++bi) {
        for (int t = 0; t < rps; ++t) {
            const int        row = bi * rps + t;
            const uint16_t * src = (bi < n_batch && t == 0)
                ? (anch_embs.data() + (size_t) bi * DSV41_HIDDEN) : mtp_noise_emb_bf16_.data();
            for (int s = 0; s < DSV41_HC_STREAMS; ++s) {
                std::memcpy(res4_p + ((size_t) row * DSV41_HC_STREAMS + (size_t) s) * DSV41_HIDDEN,
                            src, (size_t) DSV41_HIDDEN * sizeof(uint16_t));
            }
        }
    }
    for (int bi = 0; bi < n_batch; ++bi) {
        for (int t = 0; t < block_sizes[(size_t) bi]; ++t) vm_p[bi * rps + t] = 1u;
        for (int t = 0; t < rps; ++t) {
            const int row = bi * rps + t;
            const int p   = std::clamp(std::max(0, anchor_pos[bi]) + t, 0, rope_max_pos_ - 1);
            std::memcpy(cos_p + (size_t) row * 32u, rope_cos_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
            std::memcpy(sin_p + (size_t) row * 32u, rope_sin_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
        }
    }
    const size_t wkv_seq_b  = (size_t) DSV41_DSPARK_WIN_SIZE * 512u * sizeof(uint16_t);
    const size_t wval_seq_b = (size_t) DSV41_DSPARK_WIN_SIZE;
    for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
        uint8_t * dst_kv  = sh + il.window_kv[st];
        uint8_t * dst_val = sh + il.window_valid[st];
        if (n_batch < max_seqs) {
            std::memset(dst_kv  + (size_t) n_batch * wkv_seq_b,  0, (size_t) (max_seqs - n_batch) * wkv_seq_b);
            std::memset(dst_val + (size_t) n_batch * wval_seq_b, 0, (size_t) (max_seqs - n_batch) * wval_seq_b);
        }
        for (int bi = 0; bi < n_batch; ++bi) {
            const int sl = slots[(size_t) bi];
            std::memcpy(dst_kv  + (size_t) bi * wkv_seq_b,  mtp_win_kv_host_[(size_t) sl][(size_t) st].data(),  wkv_seq_b);
            std::memcpy(dst_val + (size_t) bi * wval_seq_b, mtp_win_val_host_[(size_t) sl][(size_t) st].data(), wval_seq_b);
        }
    }

    rt_.bind_thread(0);
    if (!rt_.memcpy_h2d(0, mb.input_slab.ptr, sh, il.total_bytes, false)) return false;

    const auto & sg = plans_vec[0].stages[0].fused_layer;
    if (!rt_.execute_raw(*sg.handle, sg.group, sg.inputs.data(), sg.inputs.size(),
                         sg.outputs.data(), sg.outputs.size(), cfg_.async_stream)) {
        return false;
    }
    rt_.sync(0);
    const size_t n_active_rows = (size_t) n_batch * (size_t) rps;
    if (mb.uses_top256) {
        // On-chip Top-256 D2H reduces candidate transfer per row (7.7 KB at T=5 vs 323 KB).
        const size_t n_c = n_active_rows * 256u;
        mtp_top256_val_host_.resize(n_c);
        mtp_top256_idx_host_.resize(n_c);
        if (!rt_.memcpy_d2h(0, mtp_top256_val_host_.data(), mb.top256_val.ptr, n_c * sizeof(uint16_t), false) ||
            !rt_.memcpy_d2h(0, mtp_top256_idx_host_.data(), mb.top256_idx.ptr, n_c * sizeof(int32_t), false)) {
            return false;
        }
    } else {
        const size_t copy_elems = n_active_rows * (size_t) mtp_aux_.vocab_shard;
        if (!rt_.memcpy_d2h(0, logits_host_vec[0].data(), mb.logits_out.ptr, copy_elems * sizeof(uint16_t), false)) {
            return false;
        }
    }

    const int     v_sh      = mtp_aux_.vocab_shard;
    const int     mrank     = mtp_aux_.markov_rank;
    const float * emb_tb    = mtp_aux_.markov_embed_f32.data();
    const float * head_w    = mtp_aux_.markov_head_shard_f32[0].data();
    const int     topk_rank = std::max(32, (1024 + sh_w - 1) / std::max(1, sh_w));

    static const bool spec_trace = []() {
        const char * v = std::getenv("GGML_AXERA_DSV41_SPEC_TRACE");
        return v && v[0] && std::atoi(v) != 0;
    }();
    if (n_batch == 1 && mb.uses_top256 && shm_beam != nullptr && barrier) {
        out_n_drafts[0] = run_mtp_beam_top256_solo(
            mtp_top256_val_host_.data(), mtp_top256_idx_host_.data(), block_sizes[0], anchor_tokens[0],
            gr, sh_w, mtp_aux_.vocab_size, v_sh, mrank, emb_tb, head_w,
            allow_t6, shm_beam, barrier, out_drafts[0], out_early_stopped);
        if (spec_trace && gr == 0) {
            std::fprintf(stderr, "[dsv41-spec] mtp_solo sl=%d use_t7=%d pos=%d anch=%d bsz=%d got=%d win_val=%d\n",
                         slots[0], use_t7 ? 1 : 0, anchor_pos[0], anchor_tokens[0], block_sizes[0],
                         out_n_drafts[0], dspark_window_valid_count(slots[0]));
        }
        return true;
    }
    const float conf_exit = (n_batch == 1 && mb.uses_top256 && shm_lb != nullptr)
        ? kMtpConfExitThresh : 0.0f;
    int max_bsz = 0;
    std::array<int32_t, DSV41_MAX_SLOTS> prev_t{};
    std::array<int, DSV41_MAX_SLOTS>     emitted{};
    for (int bi = 0; bi < n_batch; ++bi) {
        max_bsz = std::max(max_bsz, block_sizes[(size_t) bi]);
        prev_t[(size_t) bi] = std::clamp(anchor_tokens[bi], 0, std::max(0, mtp_aux_.vocab_size - 1));
    }
    bool low_conf_tail = false;
    for (int di = 0; di < max_bsz; ++di) {
        for (int bi = 0; bi < n_batch; ++bi) {
            if (di >= block_sizes[(size_t) bi]) continue;
            const float * prev_emb = emb_tb + (size_t) prev_t[(size_t) bi] * (size_t) mrank;
            const size_t  row_i    = (size_t) (bi * rps + di);
            if (mb.uses_top256) {
                float sum_e = 0.0f;
                shm_best[bi][gr] = dsv41_markov_shard_argmax_from_top256(
                    mtp_top256_val_host_.data() + row_i * 256u,
                    mtp_top256_idx_host_.data() + row_i * 256u,
                    head_w, prev_emb, 256, v_sh, mrank, gr * v_sh,
                    conf_exit > 0.0f ? &sum_e : nullptr);
                if (conf_exit > 0.0f) shm_lb[bi][gr] = sum_e;
            } else {
                const uint16_t * br = logits_host_vec[0].data() + row_i * (size_t) v_sh;
                shm_best[bi][gr] = dsv41_markov_shard_argmax_topk(br, head_w, prev_emb, v_sh, mrank, gr * v_sh, topk_rank);
            }
        }
        barrier();
        bool early_stop = false;
        for (int bi = 0; bi < n_batch; ++bi) {
            if (di >= block_sizes[(size_t) bi]) continue;
            const vocab_shard_top1 best = dsv41_reduce_vocab_top1(shm_best[bi], sh_w);
            if (gr == 0) out_drafts[bi][di] = best.id;
            prev_t[(size_t) bi] = std::clamp(best.id, 0, std::max(0, mtp_aux_.vocab_size - 1));
            emitted[(size_t) bi] = di + 1;
            // Verify-bucket-aligned confidence early-exit:
            //   - di==2 (3 tokens -> T=4): stop immediately on low conf to drop into T=4 & skip Pass 2.
            //   - di==3 (4 tokens -> still T=6!): keep free 5th slot; mark low_conf_tail and emit token 5.
            //   - di==4 (5 tokens -> T=6): if low_conf_tail or p1 < conf_exit, stop at 5 (T=6) & skip Pass 2.
            if (conf_exit > 0.0f && di >= 2 && di <= 4) {
                float denom = 0.0f;
                for (int r = 0; r < sh_w; ++r) {
                    const float d = shm_best[bi][r].val - best.val;
                    if (d > -20.0f) denom += shm_lb[bi][r] * std::exp(d);
                }
                const float p1 = (denom > 0.0f) ? (1.0f / denom) : 1.0f;
                if (di == 2 && p1 < conf_exit) {
                    early_stop = true;
                } else if (di == 3 && p1 < conf_exit) {
                    low_conf_tail = true;
                } else if (di == 4 && (low_conf_tail || p1 < conf_exit)) {
                    early_stop = true;
                }
            }
        }
        if (early_stop) {
            if (out_early_stopped) *out_early_stopped = true;
            break;
        }
        if (di + 1 < max_bsz) barrier();
    }
    for (int bi = 0; bi < n_batch; ++bi) {
        out_n_drafts[bi] = emitted[(size_t) bi];
        if (spec_trace && gr == 0) {
            std::fprintf(stderr, "[dsv41-spec] mtp_bat  sl=%d n_batch=%d bi=%d pos=%d anch=%d bsz=%d got=%d win_val=%d\n",
                         slots[(size_t) bi], n_batch, bi, anchor_pos[bi], anchor_tokens[bi],
                         block_sizes[(size_t) bi], out_n_drafts[bi], dspark_window_valid_count(slots[(size_t) bi]));
        }
    }
    return true;
}

}  // namespace axera

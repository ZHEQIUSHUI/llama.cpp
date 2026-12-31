#include "dsv41_internal.h"

namespace axera {

namespace {

size_t kernel_input_bytes(const mc_kernel_handle * kh, const char * name) {
    if (!kh) return 0;
    for (size_t i = 0; i < kh->input_names.size() && i < kh->input_bytes.size(); ++i) {
        if (kh->input_names[i] == name) return kh->input_bytes[i];
    }
    return 0;
}

}  // namespace

bool dsv41_rank_engine::sp4_prefill_2048_ready() const {
    if (const char * sp4_env = std::getenv("GGML_AXERA_DSV41_SP4_PREFILL"); sp4_env && sp4_env[0] == '0') {
        return false;
    }
    if (!ready_ || resolved_.empty() || !rt_.shmem_active() || shard_world() != 4) return false;
    const auto & rk = resolved_[0];
    if (!rk.moe_macro_2048_sp4 || !rk.neulink_add_even_2048 ||
        !rk.sp4_kv_append_swa || !rk.sp4_kv_append_full || !rk.sp4_kv_append_publish ||
        !rk.sp4_c2c_shift || !rk.sp4_c2c_ag_320k) {
        return false;
    }
    // Auto-disable static SP4 prefill when the dynamic KV pool is smaller than compiled SP4 KV tensor sizes.
    if (!kv_all_.empty() && kv_all_[0].allocated && kv_all_[0].uses_kv_descriptors) {
        const size_t need_swa  = kernel_input_bytes(rk.sp4_attn_rep[0], "swa");
        const size_t need_main = kernel_input_bytes(rk.sp4_kv_append_full, "main");
        const size_t need_idx  = kernel_input_bytes(rk.sp4_kv_append_full, "index");
        if ((need_swa  > 0 && kv_all_[0].layers[0].swa.bytes   < need_swa) ||
            (need_main > 0 && kv_all_[0].layers[2].main.bytes  < need_main) ||
            (need_idx  > 0 && kv_all_[0].layers[2].index.bytes < need_idx)) {
            return false;
        }
    }
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        const mc_kernel_handle * k_at = rk.sp4_attn_rep[(size_t) l];
        if (!k_at) return false;
        if (std::find(k_at->input_names.begin(), k_at->input_names.end(), "m_hc") == k_at->input_names.end()) {
            return false;
        }
    }
    return true;
}

bool dsv41_rank_engine::sp4_prefill_1024_ready() const {
    if (!sp4_prefill_2048_ready()) return false;
    const auto & rk = resolved_[0];
    return rk.moe_macro_1024_sp4 != nullptr && rk.neulink_add_even_1024 != nullptr;
}

bool dsv41_rank_engine::macro_prefill_2048_ready() const {
    if (mp_active()) return mp_->caps().macro_prefill_2048_ready != 0;
    const bool want_ced = dsv41_ced_env_enabled();
    return mega_prefill_ready(/*ced_only=*/want_ced) || sp4_prefill_2048_ready();
}

bool dsv41_rank_engine::ced_macro_prefill_2048_ready() const {
    if (!dsv41_ced_env_enabled()) return false;
    if (mp_active()) return mp_->caps().ced_macro_prefill_2048_ready != 0;
    return mega_prefill_ready(/*ced_only=*/true) || sp4_prefill_2048_ready();
}

int dsv41_rank_engine::macro_prefill_max_pos(bool ced_only) const {
    if (mega_prefill_ready(ced_only)) {
        const int lim = mega_prefill_max_pos(ced_only);
        return (lim > 0) ? lim : INT32_MAX;
    }
    return INT32_MAX;
}

bool dsv41_rank_engine::ensure_macro_2048_resources() {
    if (!macro_prefill_2048_ready()) return false;
    constexpr int    kMacroRows = 2048;
    constexpr int    kChunkRows = 256;
    const size_t     full_bytes = (size_t) kMacroRows * (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t     res_bytes  = (size_t) DSV41_HC_STREAMS * full_bytes;
    const size_t     pre_bytes  = (size_t) kMacroRows * DSV41_HC_STREAMS * sizeof(float);
    const size_t     comb_bytes = (size_t) kMacroRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t     c_i32      = (size_t) kChunkRows * sizeof(int32_t);
    const size_t     c_rot      = (size_t) kChunkRows * 32u * sizeof(float);

    if ((int) macro_2048_bufs_.size() < cfg_.world) {
        macro_2048_bufs_.resize((size_t) cfg_.world);
    }
    const std::vector<uint8_t> ones_2048((size_t) kMacroRows, 1u);
    for (int r = 0; r < cfg_.world; ++r) {
        ensure_ar_host_ptr(r, (size_t) kMacroRows * (size_t) cfg_.hidden);
        auto & mb = macro_2048_bufs_[(size_t) r];
        if (mb.allocated) continue;
        mb.residual     = rt_.alloc(r, res_bytes);
        mb.residual_alt = rt_.alloc(r, res_bytes);
        if (rt_.shmem_active() && rt_.shmem_attn_partial() && rt_.shmem_moe_partial() &&
            full_bytes <= rt_.shmem_partial_bytes()) {
            mb.attn_full = { r, rt_.shmem_attn_partial(), rt_.shmem_partial_bytes() };
            mb.ar_recv   = { r, rt_.shmem_moe_partial(),  rt_.shmem_partial_bytes() };
        } else {
            mb.attn_full = rt_.alloc(r, full_bytes);
            mb.ar_recv   = rt_.alloc(r, full_bytes);
        }
        mb.moe_partial  = rt_.alloc(r, full_bytes);
        mb.tmp_x        = rt_.alloc(r, full_bytes);
        const size_t macro_q_cols = (macro_attn_tp4_ && shard_world() > 1) ? 8192u : 32768u;
        mb.tmp_q        = rt_.alloc(r, (size_t) kChunkRows * macro_q_cols * sizeof(uint16_t));
        mb.mhc_pre_a    = rt_.alloc(r, pre_bytes);
        mb.mhc_pre_b    = rt_.alloc(r, pre_bytes);
        mb.mhc_post_a   = rt_.alloc(r, pre_bytes);
        mb.mhc_post_b   = rt_.alloc(r, pre_bytes);
        mb.mhc_comb_a   = rt_.alloc(r, comb_bytes);
        mb.mhc_comb_b   = rt_.alloc(r, comb_bytes);
        mb.valid_mask   = rt_.alloc(r, (size_t) kMacroRows);
        mb.selected     = rt_.alloc(r, (size_t) kMacroRows * 512u * sizeof(int32_t));
        mb.blocks       = rt_.alloc(r, (size_t) kMacroRows * 2048u * sizeof(int32_t));
        if (!mb.residual.ptr || !mb.residual_alt.ptr || !mb.attn_full.ptr || !mb.moe_partial.ptr ||
            !mb.ar_recv.ptr || !mb.tmp_x.ptr || !mb.tmp_q.ptr || !mb.selected.ptr || !mb.blocks.ptr) {
            return false;
        }
        if (rt_.kind() == mc_backend_kind::HOST_SIM) {
            std::memset(mb.valid_mask.ptr, 1, (size_t) kMacroRows);
        } else {
            rt_.memcpy_h2d(r, mb.valid_mask.ptr, ones_2048.data(), ones_2048.size(), false);
        }
        for (int fi = 0; fi < 3; ++fi) {
            mb.verify_carry[(size_t) fi] = rt_.alloc(r, (size_t) kChunkRows * DSV41_CARRY_ROW_BYTES);
            if (!mb.verify_carry[(size_t) fi].ptr) return false;
        }
        constexpr size_t kI32Aln = 4096u;
        const size_t     kRotAln = (c_rot + 4095u) & ~4095u;
        const size_t     kSlotB  = 9u * kI32Aln + 4u * kRotAln;
        mb.meta_slot_bytes       = kSlotB;
        mb.meta_slab             = rt_.alloc(r, 24u * kSlotB);
        if (!mb.meta_slab.ptr) return false;
        for (int c = 0; c < 8; ++c) {
            for (int ratio = 0; ratio <= 2; ++ratio) {
                auto &    mr   = mb.meta_chunks[(size_t) c][(size_t) ratio];
                uint8_t * base = static_cast<uint8_t *>(mb.meta_slab.ptr) + (size_t) (c * 3 + ratio) * kSlotB;
                size_t    off  = 0;
                auto      mk   = [&](size_t bytes, size_t stride) -> mc_buffer {
                    mc_buffer b{ r, base + off, bytes };
                    off += stride;
                    return b;
                };
                mr.positions       = mk(c_i32, kI32Aln);
                mr.valid_lengths   = mk(c_i32, kI32Aln);
                mr.block_counts    = mk(c_i32, kI32Aln);
                mr.swa_base        = mk(c_i32, kI32Aln);
                mr.swa_write_dest  = mk(c_i32, kI32Aln);
                mr.main_base       = mk(c_i32, kI32Aln);
                mr.pair_a_idx      = mk(c_i32, kI32Aln);
                mr.pair_b_idx      = mk(c_i32, kI32Aln);
                mr.main_write_dest = mk(c_i32, kI32Aln);
                mr.cos             = mk(c_rot, kRotAln);
                mr.sin             = mk(c_rot, kRotAln);
                mr.ccos            = mk(c_rot, kRotAln);
                mr.csin            = mk(c_rot, kRotAln);
            }
        }
        const size_t ar_tile_bytes = (size_t) kChunkRows * (size_t) cfg_.hidden * sizeof(uint16_t);
        mb.ar_pinned       = rt_.alloc_pinned_host(ar_tile_bytes);
        mb.ar_pinned_bytes = mb.ar_pinned ? ar_tile_bytes : 0;
        mb.allocated = true;
    }
    return true;
}

bool dsv41_rank_engine::run_macro_prefill_2048_all_ranks_slot(int                   slot_id,
                                                              int                   start_pos,
                                                              const uint16_t *      emb_2048_bf16,
                                                              int                   context_len,
                                                              comm_group &          comm,
                                                              multichip_scheduler & sched,
                                                              bool                  in_graph_comm,
                                                              bool                  ced_enc_only,
                                                              int                   sp4_flags) {
    (void) comm;
    (void) sched;
    if (!mp_active() || !emb_2048_bf16) return false;
    return mp_->run_macro_prefill_2048_all_ranks_slot(slot_id, start_pos, emb_2048_bf16, context_len,
                                                      in_graph_comm, ced_enc_only, sp4_flags);
}

// SP4 (2x256 / 1x256 tokens/chip) Replicated 64-Head Prefill + Pure-EP4 MoE
// ============================================================================

bool dsv41_rank_engine::ensure_sp4_2048_resources() {
    if (!sp4_prefill_2048_ready() || !ensure_macro_2048_resources()) return false;
    constexpr size_t kChunkRows = 256u;
    const size_t     h_b        = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t     swa_b      = kv_all_[0].layers[0].swa.bytes;
    const size_t     swas_b     = kv_all_[0].layers[0].swa_scale.bytes;
    if ((int) sp4_2048_bufs_.size() < cfg_.world) sp4_2048_bufs_.resize((size_t) cfg_.world);
    if ((int) sp4_2048_plans_.size() < cfg_.world) sp4_2048_plans_.resize((size_t) cfg_.world);
    if ((int) sp4_1024_plans_.size() < cfg_.world) sp4_1024_plans_.resize((size_t) cfg_.world);
    std::vector<uint8_t> zeros_512(512u * h_b, 0u);
    for (int r = 0; r < cfg_.world; ++r) {
        auto & sb = sp4_2048_bufs_[(size_t) r];
        if (sb.allocated) continue;
        sb.swa_scratch       = rt_.alloc(r, swa_b);
        sb.swa_scale_scratch = rt_.alloc(r, swas_b);
        sb.zero_512          = rt_.alloc(r, 512u * h_b);
        sb.dummy_res         = rt_.alloc(r, kChunkRows * DSV41_HC_STREAMS * h_b);
        sb.dummy_pre         = rt_.alloc(r, kChunkRows * DSV41_HC_STREAMS * sizeof(float));
        sb.dummy_post        = rt_.alloc(r, kChunkRows * DSV41_HC_STREAMS * sizeof(float));
        sb.dummy_comb        = rt_.alloc(r, kChunkRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float));
        sb.tmp_q_rep         = rt_.alloc(r, kChunkRows * 32768u * sizeof(uint16_t));
        const size_t init_pre_b  = 512u * DSV41_HC_STREAMS * sizeof(float);
        const size_t init_comb_b = 512u * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
        sb.init_mhc_post     = rt_.alloc(r, init_pre_b);
        sb.init_mhc_pre      = rt_.alloc(r, init_pre_b);
        sb.init_mhc_comb     = rt_.alloc(r, init_comb_b);
        if (!sb.swa_scratch.ptr || !sb.swa_scale_scratch.ptr || !sb.zero_512.ptr || !sb.dummy_res.ptr || !sb.tmp_q_rep.ptr ||
            !sb.init_mhc_post.ptr || !sb.init_mhc_pre.ptr || !sb.init_mhc_comb.ptr) {
            return false;
        }
        std::vector<float> z_post(512u * DSV41_HC_STREAMS, 0.0f);
        std::vector<float> i_pre(512u * DSV41_HC_STREAMS, 0.0f);
        std::vector<float> i_comb(512u * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
        for (size_t t = 0; t < 512u; ++t) {
            i_pre[t * DSV41_HC_STREAMS] = 1.0f;
            for (size_t d = 0; d < DSV41_HC_STREAMS; ++d) {
                i_comb[(t * DSV41_HC_STREAMS + d) * DSV41_HC_STREAMS + d] = 1.0f;
            }
        }
        if (rt_.kind() == mc_backend_kind::HOST_SIM) {
            std::memset(sb.zero_512.ptr, 0, zeros_512.size());
            std::memcpy(sb.init_mhc_post.ptr, z_post.data(), init_pre_b);
            std::memcpy(sb.init_mhc_pre.ptr,  i_pre.data(),  init_pre_b);
            std::memcpy(sb.init_mhc_comb.ptr, i_comb.data(), init_comb_b);
        } else {
            rt_.memcpy_h2d(r, sb.zero_512.ptr,      zeros_512.data(), zeros_512.size(), false);
            rt_.memcpy_h2d(r, sb.init_mhc_post.ptr, z_post.data(),    init_pre_b,       false);
            rt_.memcpy_h2d(r, sb.init_mhc_pre.ptr,  i_pre.data(),     init_pre_b,       false);
            rt_.memcpy_h2d(r, sb.init_mhc_comb.ptr, i_comb.data(),    init_comb_b,      false);
        }
        sb.allocated = true;
    }
    return true;
}

bool dsv41_rank_engine::build_sp4_2048_exec_plan() {
    return build_sp4_exec_plan_impl(2048, sp4_2048_plans_);
}

bool dsv41_rank_engine::build_sp4_1024_exec_plan() {
    if (!sp4_prefill_1024_ready()) return false;
    return build_sp4_exec_plan_impl(1024, sp4_1024_plans_);
}

bool dsv41_rank_engine::build_sp4_exec_plan_impl(int macro_rows, std::vector<sp4_2048_rank_plan> & plans) {
    if (!ensure_sp4_2048_resources()) return false;
    if (macro_rows != 2048 && macro_rows != 1024) return false;
    constexpr size_t kChunk = 256u;
    const size_t kMacro   = (size_t) macro_rows;
    const size_t kLocal   = kMacro / 4u;
    const int    n_ci     = (int) (kLocal / kChunk);
    const size_t h_b      = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t c_full_b = kChunk * h_b, c_res_b = DSV41_HC_STREAMS * c_full_b;
    const size_t c_pre_b  = kChunk * DSV41_HC_STREAMS * sizeof(float);
    const size_t c_comb_b = kChunk * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t c_i32_b  = kChunk * sizeof(int32_t), c_rot_b = kChunk * 32u * sizeof(float);
    const size_t c_sel_b  = kChunk * 512u * sizeof(int32_t), c_blk_b = kChunk * 2048u * sizeof(int32_t);
    const size_t m_full_b = kMacro * h_b;
    auto offp = [](void * p, size_t off) -> void * { return static_cast<uint8_t *>(p) + off; };

    const int    gr   = shard_rank(0);
    auto &       plan = plans[0];
    auto &       mb   = macro_2048_bufs_[0];
    auto &       sb   = sp4_2048_bufs_[0];
    auto &       ka_p = kv_all_[0];
    const auto & rk   = resolved_[0];
    const auto * rw   = (!weights_.empty() && weights_[0].loaded) ? &weights_[0] : nullptr;

    for (int l = 0; l < DSV41_LAYERS; ++l) {
        auto &                 ls    = plan.layers[(size_t) l];
        const dsv41_layer_spec lspec = dsv41_describe_layer(l);
        const int              fi    = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));
        const bool             is_src = (lspec.mode == dsv41_layer_mode::FULL || lspec.mode == dsv41_layer_mode::PUBLISH);
        const mc_kernel_handle * k_kv = (lspec.mode == dsv41_layer_mode::FULL) ? rk.sp4_kv_append_full
                                      : (lspec.mode == dsv41_layer_mode::PUBLISH ? rk.sp4_kv_append_publish : rk.sp4_kv_append_swa);
        const mc_kernel_handle * k_at = rk.sp4_attn_rep[(size_t) l];
        const bool   pp_odd  = ((l & 1) != 0);
        void *       res_in  = pp_odd ? mb.residual_alt.ptr : mb.residual.ptr;
        void *       pre_in  = pp_odd ? mb.mhc_pre_b.ptr    : mb.mhc_pre_a.ptr;
        void *       post_in = pp_odd ? mb.mhc_post_b.ptr   : mb.mhc_post_a.ptr;
        void *       comb_in = pp_odd ? mb.mhc_comb_b.ptr   : mb.mhc_comb_a.ptr;
        void *       res_out = pp_odd ? mb.residual.ptr     : mb.residual_alt.ptr;
        void *       pre_out = pp_odd ? mb.mhc_pre_a.ptr    : mb.mhc_pre_b.ptr;
        void *       post_out= pp_odd ? mb.mhc_post_a.ptr   : mb.mhc_post_b.ptr;
        void *       comb_out= pp_odd ? mb.mhc_comb_a.ptr   : mb.mhc_comb_b.ptr;

        for (int ci = 0; ci < n_ci; ++ci) {
            const int    gc = n_ci * gr + ci;
            const auto & mr = mb.meta_chunks[(size_t) gc][(size_t) std::clamp(lspec.ratio, 0, 2)];
            std::map<std::string, mc_io_tensor> in_base = {
                { "residual",       { offp(res_in,            (size_t) ci * c_res_b),  c_res_b  } },
                { "incoming_pre",   { offp(pre_in,            (size_t) ci * c_pre_b),  c_pre_b  } },
                { "prev_branch",    { offp(mb.ar_recv.ptr,    (size_t) gc * c_full_b), c_full_b } },
                { "prev_post",      { offp(post_in,           (size_t) ci * c_pre_b),  c_pre_b  } },
                { "prev_comb",      { offp(comb_in,           (size_t) ci * c_comb_b), c_comb_b } },
                { "positions",      { mr.positions.ptr, c_i32_b } },
                { "cos",            { mr.cos.ptr, c_rot_b } },
                { "sin",            { mr.sin.ptr, c_rot_b } },
                { "swa_base",       { mr.swa_base.ptr, c_i32_b } },
                { "swa_write_dest", { mr.swa_write_dest.ptr, c_i32_b } },
                { "main_base",      { mr.main_base.ptr, c_i32_b } },
                { "pair_a_idx",     { mr.pair_a_idx.ptr, c_i32_b } },
                { "pair_b_idx",     { mr.pair_b_idx.ptr, c_i32_b } },
                { "main_write_dest",{ mr.main_write_dest.ptr, c_i32_b } },
                { "ccos",           { mr.ccos.ptr, c_rot_b } },
                { "csin",           { mr.csin.ptr, c_rot_b } },
            };
            if (ka_p.layers[l].main.ptr) {
                in_base["main"]          = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                in_base["main_scale"]    = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                in_base["valid_lengths"] = { mr.valid_lengths.ptr, c_i32_b };
                in_base["selected"]      = { offp(mb.selected.ptr, (size_t) ci * c_sel_b), c_sel_b };
                in_base["blocks"]        = { offp(mb.blocks.ptr,   (size_t) ci * c_blk_b), c_blk_b };
            }
            if (ka_p.layers[l].index.ptr) {
                in_base["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                in_base["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
            }
            if (fi >= 0 && ka_p.layers[l].carry_pool.ptr) {
                const mc_buffer & cp_b = ka_p.layers[l].sb_carry_scratch.ptr
                    ? ka_p.layers[l].sb_carry_scratch : ka_p.layers[l].carry_pool;
                in_base["carry_pool"]   = { cp_b.ptr, cp_b.bytes };
                in_base["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, kChunk * DSV41_CARRY_ROW_BYTES };
            }
            if (rw) {
                for (const auto & [wn, wb] : rw->attn[l]) if (wb.ptr) in_base[wn] = { wb.ptr, wb.bytes };
            }

            // 1. sp4_kv_append (writes into swa_scratch + source main/index; dummy mHC outputs)
            if (is_src || (ci == (n_ci - 1) && gr < 3)) {
                auto in_kv = in_base;
                in_kv["swa"]       = { sb.swa_scratch.ptr,       sb.swa_scratch.bytes };
                in_kv["swa_scale"] = { sb.swa_scale_scratch.ptr, sb.swa_scale_scratch.bytes };
                std::map<std::string, mc_io_tensor> out_kv = {
                    { "residual_out", { sb.dummy_res.ptr,  c_res_b  } },
                    { "next_pre",     { sb.dummy_pre.ptr,  c_pre_b  } },
                    { "post",         { sb.dummy_post.ptr, c_pre_b  } },
                    { "comb",         { sb.dummy_comb.ptr, c_comb_b } },
                    { "swa",          { sb.swa_scratch.ptr,       sb.swa_scratch.bytes } },
                    { "swa_scale",    { sb.swa_scale_scratch.ptr, sb.swa_scale_scratch.bytes } },
                };
                if (is_src && ka_p.layers[l].main.ptr) {
                    out_kv["main"]        = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                    out_kv["main_scale"]  = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                    out_kv["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                    out_kv["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
                }
                if (fi >= 0) out_kv["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, kChunk * DSV41_CARRY_ROW_BYTES };
                if (!dsv41_bind_named_io(*k_kv, in_kv, out_kv, ls.kv_append[ci], 0)) return false;
            }

            // 2. sp4_attn_rep (2x256 Full 64-Head Replicated Attention + optional fused FFN mHC prep)
            const size_t tq_b  = kChunk * 32768u * sizeof(uint16_t);
            auto         in_at = in_base;
            in_at["swa"]       = { ka_p.layers[l].swa.ptr,       ka_p.layers[l].swa.bytes };
            in_at["swa_scale"] = { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes };
            in_at["tmp_q"]     = { sb.tmp_q_rep.ptr,             tq_b };
            if (rw) {
                const char * m_keys[4] = { "hc", "base", "gain", "norm" };
                const char * m_dsts[4] = { "m_hc", "m_base", "m_gain", "m_norm" };
                for (int mi = 0; mi < 4; ++mi) {
                    if (auto it = rw->moe[l].find(m_keys[mi]); it != rw->moe[l].end() && it->second.ptr) {
                        in_at[m_dsts[mi]] = { it->second.ptr, it->second.bytes };
                    }
                }
            }
            const size_t row_off = (size_t) ci;
            void * mid_x_slice = offp(mb.attn_full.ptr, ((size_t) gr * (size_t) kLocal + row_off * (size_t) kChunk) * h_b);
            std::map<std::string, mc_io_tensor> out_at = {
                { "residual_out",     { sb.dummy_res.ptr,  c_res_b  } },
                { "next_pre",         { sb.dummy_pre.ptr,  c_pre_b  } },
                { "post",             { sb.dummy_post.ptr, c_pre_b  } },
                { "comb",             { sb.dummy_comb.ptr, c_comb_b } },
                { "partial",          { offp(mb.moe_partial.ptr, row_off * c_full_b), c_full_b } },
                { "mid_x_out",        { mid_x_slice, c_full_b } },
                { "ffn_residual_out", { offp(res_out,  row_off * c_res_b),  c_res_b  } },
                { "ffn_next_pre",     { offp(pre_out,  row_off * c_pre_b),  c_pre_b  } },
                { "ffn_post",         { offp(post_out, row_off * c_pre_b),  c_pre_b  } },
                { "ffn_comb",         { offp(comb_out, row_off * c_comb_b), c_comb_b } },
                { "swa",              { ka_p.layers[l].swa.ptr,       ka_p.layers[l].swa.bytes } },
                { "swa_scale",        { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                { "tmp_q",            { sb.tmp_q_rep.ptr,             tq_b } },
            };
            if (ka_p.layers[l].main.ptr) {
                out_at["selected"] = { offp(mb.selected.ptr, row_off * c_sel_b), c_sel_b };
                out_at["blocks"]   = { offp(mb.blocks.ptr,   row_off * c_blk_b), c_blk_b };
            }
            if (fi >= 0) out_at["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, kChunk * DSV41_CARRY_ROW_BYTES };
            if (!dsv41_bind_named_io(*k_at, in_at, out_at, ls.attn_rep[ci], 0)) return false;
        }

        // 3. Hardware NeuLink AllGather of mid_x (kLocal -> kMacro)
        const mc_kernel_handle * k_ag_sp4 = (kMacro == 1024u) ? rk.neulink_add_even_1024 : rk.neulink_add_even_2048;
        if (!k_ag_sp4 || !bind_neulink_add_call(0, k_ag_sp4, mb.attn_full.ptr, m_full_b, ls.mid_x_ag)) return false;

        // 4. SP4 T=2048 or T=1024 Pure-EP4 MoE + fused NeuLink ReduceScatter (odd parity)
        std::map<std::string, mc_io_tensor> in_m = {
            { "tmp_x", { mb.attn_full.ptr, m_full_b } },
            { "valid", { mb.valid_mask.ptr, kMacro  } },
        };
        const mc_kernel_handle * k_moe_sp4 = (kMacro == 1024u) ? rk.moe_macro_1024_sp4 : rk.moe_macro_2048_sp4;
        if (!k_moe_sp4) return false;
        if (rw) {
            for (const auto & [wn, wb] : rw->moe[l]) if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
        }
        const std::map<std::string, mc_io_tensor> out_m = {
            { "partial", { mb.ar_recv.ptr, m_full_b } },
        };
        if (!dsv41_bind_named_io(*k_moe_sp4, in_m, out_m, ls.moe_sp4, 0)) return false;
    }
    if (rk.sp4_c2c_shift) {
        bind_neulink_add_call(0, rk.sp4_c2c_shift, mb.attn_full.ptr, 56u * h_b, plan.c2c_shift);
    }
    if (rk.sp4_c2c_shift_32) {
        bind_neulink_add_call(0, rk.sp4_c2c_shift_32, mb.attn_full.ptr, 32u * h_b, plan.c2c_shift_32);
    }
    if (rk.sp4_c2c_ag_320k) {
        bind_neulink_add_call(0, rk.sp4_c2c_ag_320k, mb.attn_full.ptr, 128u * h_b, plan.c2c_ag_320k);
    }
    if (rk.sp4_c2c_r3_to_r0) {
        bind_neulink_add_call(0, rk.sp4_c2c_r3_to_r0, mb.attn_full.ptr, 280u * h_b, plan.c2c_r3_to_r0);
    }
    if (rk.sp4_c2c_r3_to_all) {
        bind_neulink_add_call(0, rk.sp4_c2c_r3_to_all, mb.attn_full.ptr, 280u * h_b, plan.c2c_r3_to_all);
    }
    const mc_kernel_handle * k_eb = (kMacro == 1024u) ? rk.sp4_emb_bcast4_256 : rk.sp4_emb_bcast4_512;
    if (k_eb) {
        const std::map<std::string, mc_io_tensor> in_eb  = { { "emb_in",       { mb.tmp_x.ptr,    kLocal * h_b } } };
        const std::map<std::string, mc_io_tensor> out_eb = { { "residual_out", { mb.residual.ptr, kLocal * DSV41_HC_STREAMS * h_b } } };
        dsv41_bind_named_io(*k_eb, in_eb, out_eb, plan.emb_bcast4, 0);
    }
    plan.ready = true;
    if (gr == 0) {
        std::fprintf(stderr, "[dsv41] SP4 Prefill (T=%zu, %dx256 Replicated 64-Head + EP4 MoE, c2c_r3r0=%d, sh32=%d) ACTIVE\n",
                     kMacro, n_ci, plan.c2c_r3_to_r0.handle ? 1 : 0, plan.c2c_shift_32.handle ? 1 : 0);
        std::fflush(stderr);
    }
    return true;
}

bool dsv41_rank_engine::run_macro_prefill_2048_sp4_mp_worker(int                           slot_id,
                                                             int                           start_pos,
                                                             uint16_t *                    shm_emb_2048,
                                                             int                           context_len,
                                                             bool                          ced_enc_only,
                                                             const std::function<void()> & barrier,
                                                             int                           sp4_flags) {
    if (!sp4_prefill_2048_ready() || !shm_emb_2048) return false;
    const bool use_t1024 = ((sp4_flags & (1 << 28)) != 0) && sp4_prefill_1024_ready();
    if (use_t1024) {
        if (sp4_1024_plans_.empty() || !sp4_1024_plans_[0].ready) {
            if (!build_sp4_1024_exec_plan()) return false;
        }
    } else {
        if (sp4_2048_plans_.empty() || !sp4_2048_plans_[0].ready) {
            if (!build_sp4_2048_exec_plan()) return false;
        }
    }
    constexpr int kChunk   = 256;
    const int     kMacro   = use_t1024 ? 1024 : 2048;
    const int     kLocal   = kMacro / 4;
    const int     n_ci     = kLocal / kChunk;
    const int     gr       = shard_rank(0);
    const int     sl       = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const int     kv_max_b = (!kv_all_.empty() && kv_all_[0].max_bucket > 0) ? kv_all_[0].max_bucket : 256;
    const size_t  h        = (size_t) cfg_.hidden;
    const size_t  h_b      = h * sizeof(uint16_t);
    auto &        mb       = macro_2048_bufs_[0];
    auto &        sb       = sp4_2048_bufs_[0];
    const auto &  plan     = use_t1024 ? sp4_1024_plans_[0] : sp4_2048_plans_[0];
    auto &        ka_p     = kv_all_[0];
    auto *        shm_u8   = reinterpret_cast<uint8_t *>(shm_emb_2048);

    rt_.bind_thread(0);
    ensure_rope_tables(std::max(context_len, start_pos + kMacro) + 64);

    // 1. Upload ONLY this rank's 512-row embeddings + L00 mHC + 2x256 chunk metadata (0 hot-path heap allocs!)
    thread_local std::vector<uint16_t> tl_res4;
    thread_local std::vector<float>    tl_z_post, tl_i_pre, tl_i_comb;
    // Allocate once at max SP4 local width (512 rows) so T=1024/T=2048 switches never reallocate tl_res4.
    constexpr int kMaxLocal = 512;
    if (tl_res4.size() != (size_t) kMaxLocal * DSV41_HC_STREAMS * h) {
        tl_res4.resize((size_t) kMaxLocal * DSV41_HC_STREAMS * h);
        tl_z_post.assign((size_t) kMaxLocal * DSV41_HC_STREAMS, 0.0f);
        tl_i_pre.assign((size_t) kMaxLocal * DSV41_HC_STREAMS, 0.0f);
        tl_i_comb.assign((size_t) kMaxLocal * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
        for (int t = 0; t < kMaxLocal; ++t) {
            tl_i_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
            for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
                tl_i_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
            }
        }
    }
    const bool use_emb_bcast4 = (plan.emb_bcast4.handle != nullptr);
    if (!use_emb_bcast4) {
        for (int t = 0; t < kLocal; ++t) {
            const uint16_t * src = shm_emb_2048 + (size_t) (gr * kLocal + t) * h;
            uint16_t *       dst = tl_res4.data() + (size_t) t * DSV41_HC_STREAMS * h;
            for (int s = 0; s < DSV41_HC_STREAMS; ++s) {
                std::memcpy(dst + (size_t) s * h, src, h_b);
            }
        }
    }
    const bool sp4_is_first = ((sp4_flags & 1) != 0);
    const bool sp4_is_last  = ((sp4_flags & 2) != 0);
    const int  raw_nv       = (sp4_flags >> 8) & 0xFFF;
    const int  dec_tail_req = (sp4_flags >> 20) & 0xFF;
    const int  n_valid      = (raw_nv > 0) ? std::clamp(raw_nv, 1, kMacro) : kMacro;
    const int  last_gr      = std::clamp((n_valid - 1) / kLocal, 0, 3);
    const bool step1_async  = cfg_.async_stream;

    const int vm_tag = (kMacro << 16) | n_valid;
    if (vm_tag != sp4_last_valid_mask_) {
        std::vector<uint8_t> vm((size_t) kMacro, 0u);
        std::fill(vm.begin(), vm.begin() + n_valid, 1u);
        rt_.memcpy_h2d(0, mb.valid_mask.ptr, vm.data(), vm.size(), /*async=*/false);
        sp4_last_valid_mask_ = vm_tag;
    }

    if (use_emb_bcast4) {
        rt_.memcpy_h2d(0, mb.tmp_x.ptr, shm_emb_2048 + (size_t) (gr * kLocal) * h, (size_t) kLocal * h_b, step1_async);
        if (!rt_.execute_raw(*plan.emb_bcast4.handle, plan.emb_bcast4.group,
                             plan.emb_bcast4.inputs.data(), plan.emb_bcast4.inputs.size(),
                             plan.emb_bcast4.outputs.data(), plan.emb_bcast4.outputs.size(), cfg_.async_stream)) {
            return false;
        }
    } else {
        rt_.memcpy_h2d(0, mb.residual.ptr, tl_res4.data(), (size_t) kLocal * DSV41_HC_STREAMS * h_b, /*async=*/false);
    }
    rt_.memcpy_d2d(0, static_cast<uint8_t *>(mb.ar_recv.ptr) + (size_t) gr * (size_t) kLocal * h_b, sb.zero_512.ptr, (size_t) kLocal * h_b, step1_async);
    rt_.memcpy_d2d(0, mb.mhc_post_a.ptr, sb.init_mhc_post.ptr, sb.init_mhc_post.bytes, step1_async);
    rt_.memcpy_d2d(0, mb.mhc_pre_a.ptr,  sb.init_mhc_pre.ptr,  sb.init_mhc_pre.bytes,  step1_async);
    rt_.memcpy_d2d(0, mb.mhc_comb_a.ptr, sb.init_mhc_comb.ptr, sb.init_mhc_comb.bytes, step1_async);

    int c_valid[2] = {
        std::clamp(n_valid - (n_ci * gr + 0) * kChunk, 0, kChunk),
        (n_ci > 1) ? std::clamp(n_valid - (n_ci * gr + 1) * kChunk, 0, kChunk) : 0,
    };
    const size_t kSlotB  = mb.meta_slot_bytes;
    thread_local std::vector<uint8_t> tl_meta_slab_host;
    if (tl_meta_slab_host.size() != 6u * kSlotB) tl_meta_slab_host.assign(6u * kSlotB, 0u);
    const size_t my_slab_off = (size_t) (n_ci * gr) * 3u * kSlotB;
    uint8_t *    dev_slab0   = static_cast<uint8_t *>(mb.meta_slab.ptr) + my_slab_off;
    for (int ci = 0; ci < n_ci; ++ci) {
        const int gc = n_ci * gr + ci;
        const std::vector<dsv41_batched_seq_item> it = { { sl, start_pos + gc * kChunk, c_valid[ci], 0 } };
        const auto meta = dsv41_build_batched_attn_meta(it, kChunk, context_len, kv_max_b, true,
                                                        ka_p.total_slots, compiled_sb_carry_slots(0));
        for (int ratio = 0; ratio <= 2; ++ratio) {
            const auto & mr = mb.meta_chunks[(size_t) gc][(size_t) ratio];
            auto put_f = [&](const mc_buffer & dst_b, const void * src, size_t nbytes) {
                const size_t rel = (size_t) (static_cast<const uint8_t *>(dst_b.ptr) - dev_slab0);
                std::memcpy(tl_meta_slab_host.data() + rel, src, nbytes);
            };
            put_f(mr.positions,      meta.positions.data(),      meta.positions.size() * sizeof(int32_t));
            put_f(mr.swa_base,       meta.swa_base.data(),       meta.swa_base.size() * sizeof(int32_t));
            put_f(mr.swa_write_dest, meta.swa_write_dest.data(), meta.swa_write_dest.size() * sizeof(int32_t));
            float * hcos_p = reinterpret_cast<float *>(tl_meta_slab_host.data() + (size_t) (static_cast<const uint8_t *>(mr.cos.ptr) - dev_slab0));
            float * hsin_p = reinterpret_cast<float *>(tl_meta_slab_host.data() + (size_t) (static_cast<const uint8_t *>(mr.sin.ptr) - dev_slab0));
            for (int t = 0; t < kChunk; ++t) {
                const int p = std::clamp(meta.positions[(size_t) t], 0, rope_max_pos_ - 1);
                std::memcpy(hcos_p + (size_t) t * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) p * 32u, 32u * sizeof(float));
                std::memcpy(hsin_p + (size_t) t * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) p * 32u, 32u * sizeof(float));
            }
            if (ratio > 0) {
                const auto & rm = meta.ratio_meta[(size_t) ratio];
                put_f(mr.main_base,       rm.main_base.data(),       rm.main_base.size() * sizeof(int32_t));
                put_f(mr.valid_lengths,   rm.valid_lengths.data(),   rm.valid_lengths.size() * sizeof(int32_t));
                if (!ced_enc_only) put_f(mr.block_counts, rm.block_counts.data(), rm.block_counts.size() * sizeof(int32_t));
                put_f(mr.pair_a_idx,      rm.pair_a_idx.data(),      rm.pair_a_idx.size() * sizeof(int32_t));
                put_f(mr.pair_b_idx,      rm.pair_b_idx.data(),      rm.pair_b_idx.size() * sizeof(int32_t));
                put_f(mr.main_write_dest, rm.main_write_dest.data(), rm.main_write_dest.size() * sizeof(int32_t));
                float * hcc_p = reinterpret_cast<float *>(tl_meta_slab_host.data() + (size_t) (static_cast<const uint8_t *>(mr.ccos.ptr) - dev_slab0));
                float * hcs_p = reinterpret_cast<float *>(tl_meta_slab_host.data() + (size_t) (static_cast<const uint8_t *>(mr.csin.ptr) - dev_slab0));
                for (int m = 0; m < rm.n_pairs; ++m) {
                    const int cp = std::clamp(rm.pair_rope_pos[(size_t) m], 0, rope_max_pos_ - 1);
                    std::memcpy(hcc_p + (size_t) m * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
                    std::memcpy(hcs_p + (size_t) m * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
                }
            }
        }
    }
    rt_.memcpy_h2d(0, dev_slab0, tl_meta_slab_host.data(), (size_t) (n_ci * 3) * kSlotB, step1_async);
    const bool will_use_c2c_last_all =
        sp4_is_last && (last_gr == 3) && ced_enc_only && (plan.c2c_r3_to_all.handle != nullptr);
    // Wait until all 4 ranks finish reading shm_emb_2048 when shm_u8 will be reused as Host scratch.
    if ((sp4_is_last && !will_use_c2c_last_all) || !ced_enc_only) barrier();

    auto sync_swa_shadow = [&](bool to_shadow, int n_layers) {
        if (!ka_p.allocated || !ka_p.sb_swa_scale[0].ptr) return;
        const bool a_sh = cfg_.async_stream;
        for (int li = 0; li < n_layers; ++li) {
            int idx_in = 0;
            const int g = dsv41_find_sb_group(li, idx_in);
            if (g < 0 || idx_in == 0) continue;
            auto & e = ka_p.layers[li];
            uint8_t * pp = static_cast<uint8_t *>(ka_p.sb_swa_scale[(size_t) g].ptr) + (size_t) idx_in * e.swa_scale.bytes;
            if (e.swa_scale.ptr && e.swa_scale.ptr != pp) {
                rt_.memcpy_d2d(0, to_shadow ? e.swa_scale.ptr : pp, to_shadow ? pp : e.swa_scale.ptr, e.swa_scale.bytes, a_sh);
            }
        }
        if (a_sh) rt_.sync(0);
    };
    if (sp4_is_first && start_pos > 0) sync_swa_shadow(true, DSV41_LAYERS);

    auto run_k = [&](const dsv41_kernel_call & kc) -> bool {
        return rt_.execute_raw(*kc.handle, kc.group, kc.inputs.data(), kc.inputs.size(),
                               kc.outputs.data(), kc.outputs.size(), cfg_.async_stream);
    };
    const size_t swa_slot_off = (size_t) sl * 256u;
    // Copy full 256-row SWA ring from rank r's cB -> rank r+1 so ANY even start_pos (e.g. prefix cache hit) wraps cleanly!
    const size_t halo_kv_b    = 256u * 512u, halo_sc_b = 256u * 16u;
    const int    n_run_l      = ced_enc_only ? 21 : DSV41_LAYERS;
    for (int l = 0; l < n_run_l; ++l) {
        const auto &           ls     = plan.layers[(size_t) l];
        const dsv41_layer_spec lspec  = dsv41_describe_layer(l);
        const bool             is_src = (lspec.mode == dsv41_layer_mode::FULL || lspec.mode == dsv41_layer_mode::PUBLISH);
        const bool             ced_l20 = (ced_enc_only && l == 20);

        // 2a. KV Pre-Pass + NeuLink C2C (zero PCIe, zero CPU barrier)
        constexpr size_t kShiftHalfB = 14u * 5120u * 2u;  // 143,360 B (>= 135,168 B)
        constexpr size_t kAgRankB    = 32u * 5120u * 2u;  // 327,680 B (>= 317,440 B)
        uint8_t * sym_u8 = static_cast<uint8_t *>(mb.attn_full.ptr);
        const bool a_d2d = cfg_.async_stream;
        if (is_src) {
            if (c_valid[0] > 0 && !run_k(ls.kv_append[0])) return false;
            if (n_ci > 1 && c_valid[1] > 0 && !run_k(ls.kv_append[1])) return false;
            const int    cap_seq  = dsv41_kv_pool_capacity(context_len, kv_max_b, lspec.ratio);
            const int    nr_full  = kLocal / lspec.ratio;
            const size_t m_b = (size_t) nr_full * 256u, ms_b = (size_t) nr_full * 32u;
            const size_t i_b = (size_t) nr_full * 64u,  is_b = (size_t) nr_full * 4u;
            const int    my_valid = c_valid[0] + c_valid[1];
            uint8_t *    my_s     = sym_u8 + (size_t) gr * kAgRankB;
            if (my_valid > 0) {
                const int    nr_my = my_valid / lspec.ratio;
                const size_t r0    = (size_t) sl * (size_t) cap_seq + (size_t) ((start_pos + gr * kLocal) / lspec.ratio);
                rt_.memcpy_d2d(0, my_s,                    static_cast<uint8_t *>(ka_p.layers[l].main.ptr)        + r0 * 256u, (size_t) nr_my * 256u, a_d2d);
                rt_.memcpy_d2d(0, my_s + m_b,              static_cast<uint8_t *>(ka_p.layers[l].main_scale.ptr)  + r0 * 32u,  (size_t) nr_my * 32u,  a_d2d);
                rt_.memcpy_d2d(0, my_s + m_b + ms_b,       static_cast<uint8_t *>(ka_p.layers[l].index.ptr)       + r0 * 64u,  (size_t) nr_my * 64u,  a_d2d);
                rt_.memcpy_d2d(0, my_s + m_b + ms_b + i_b, static_cast<uint8_t *>(ka_p.layers[l].index_scale.ptr) + r0 * 4u,   (size_t) nr_my * 4u,   a_d2d);
            }
            if (!ced_l20 && gr < last_gr) {
                uint8_t * hs = my_s + m_b + ms_b + i_b + is_b;
                rt_.memcpy_d2d(0, hs,             static_cast<uint8_t *>(sb.swa_scratch.ptr)       + swa_slot_off * 512u, halo_kv_b, a_d2d);
                rt_.memcpy_d2d(0, hs + halo_kv_b, static_cast<uint8_t *>(sb.swa_scale_scratch.ptr) + swa_slot_off * 16u,  halo_sc_b, a_d2d);
            }
            if (!run_k(plan.c2c_ag_320k)) return false;
            for (int pr = 0; pr < 4; ++pr) {
                if (pr == gr) continue;
                const int pr_valid = std::clamp(n_valid - pr * kLocal, 0, kLocal);
                if (pr_valid <= 0) continue;
                const int    nr_pr = pr_valid / lspec.ratio;
                const size_t pr0   = (size_t) sl * (size_t) cap_seq + (size_t) ((start_pos + pr * kLocal) / lspec.ratio);
                const uint8_t * ps = sym_u8 + (size_t) pr * kAgRankB;
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].main.ptr)        + pr0 * 256u, ps,                    (size_t) nr_pr * 256u, a_d2d);
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].main_scale.ptr)  + pr0 * 32u,  ps + m_b,              (size_t) nr_pr * 32u,  a_d2d);
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].index.ptr)       + pr0 * 64u,  ps + m_b + ms_b,       (size_t) nr_pr * 64u,  a_d2d);
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].index_scale.ptr) + pr0 * 4u,   ps + m_b + ms_b + i_b, (size_t) nr_pr * 4u,   a_d2d);
            }
            if (!ced_l20 && gr > 0 && gr <= last_gr) {
                const uint8_t * hs = sym_u8 + (size_t) (gr - 1) * kAgRankB + m_b + ms_b + i_b + is_b;
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa.ptr)       + swa_slot_off * 512u, hs,             halo_kv_b, a_d2d);
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u,  hs + halo_kv_b, halo_sc_b, a_d2d);
            }
            if (ced_l20) break;
        } else {
            const bool use_half_shift =
                !use_t1024 && ((start_pos % 256) == 0) && (n_valid >= 1536) && (plan.c2c_shift_32.handle != nullptr);
            const size_t sh_stride = use_half_shift ? (8u * h_b) : kShiftHalfB;
            const size_t sh_row0   = swa_slot_off + (use_half_shift ? 128u : 0u);
            const size_t sh_kv_b   = use_half_shift ? (128u * 512u) : halo_kv_b;
            const size_t sh_sc_b   = use_half_shift ? (128u * 16u)  : halo_sc_b;
            if (gr < last_gr) {
                if (!run_k(ls.kv_append[n_ci - 1])) return false;
                uint8_t * tx = sym_u8 + (size_t) gr * sh_stride;
                rt_.memcpy_d2d(0, tx,           static_cast<uint8_t *>(sb.swa_scratch.ptr)       + sh_row0 * 512u, sh_kv_b, a_d2d);
                rt_.memcpy_d2d(0, tx + sh_kv_b, static_cast<uint8_t *>(sb.swa_scale_scratch.ptr) + sh_row0 * 16u,  sh_sc_b, a_d2d);
            }
            if (!run_k(use_half_shift ? plan.c2c_shift_32 : plan.c2c_shift)) return false;
            if (gr > 0 && gr <= last_gr) {
                const uint8_t * rx = sym_u8 + (size_t) (gr - 1) * sh_stride;
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa.ptr)       + sh_row0 * 512u, rx,           sh_kv_b, a_d2d);
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + sh_row0 * 16u,  rx + sh_kv_b, sh_sc_b, a_d2d);
            }
        }

        // 2b/2c. Fused Replicated Attn + NeuLink mid_x AllGather + Pure-EP4 MoE
        if (!run_k(ls.attn_rep[0])) return false;
        if (n_ci > 1 && !run_k(ls.attn_rep[1])) return false;
        if (!run_k(ls.mid_x_ag)) return false;
        if (!run_k(ls.moe_sp4)) return false;
    }

    // 3. End-of-chunk SWA halo transfer: pure NeuLink C2C 3->0 on non-last 20L chunks, else Host SHM broadcast
    const int    n_bcast_l = ced_enc_only ? 20 : DSV41_LAYERS;
    const size_t full_swa  = 256u * 512u, full_sc = 256u * 16u, per_l = full_swa + full_sc;
    const size_t carry_off = (size_t) n_bcast_l * per_l;
    const bool   use_c2c_end      = !sp4_is_last && ced_enc_only && (plan.c2c_r3_to_r0.handle != nullptr);
    const bool   use_c2c_last_all = sp4_is_last && (last_gr == 3) && ced_enc_only && (plan.c2c_r3_to_all.handle != nullptr);
    if (use_c2c_end || use_c2c_last_all) {
        constexpr size_t kLayerStrideB = 14u * 5120u * 2u;  // 143,360 B per layer (8,192 B slack >= 4,096 B carry!)
        uint8_t * sym_u8 = static_cast<uint8_t *>(mb.attn_full.ptr);
        const bool a_d2d = cfg_.async_stream;
        if (gr == 3) {
            for (int l = 0; l < 20; ++l) {
                uint8_t * dst = sym_u8 + (size_t) l * kLayerStrideB;
                rt_.memcpy_d2d(0, dst,            static_cast<uint8_t *>(ka_p.layers[l].swa.ptr)       + swa_slot_off * 512u, full_swa, a_d2d);
                rt_.memcpy_d2d(0, dst + full_swa, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u,  full_sc,  a_d2d);
            }
            if (use_c2c_last_all) {
                const size_t last_c_row = (size_t) std::max(0, (c_valid[1] > 0 ? c_valid[1] : c_valid[0]) - 1);
                for (int fi = 0; fi < 3; ++fi) {
                    const uint8_t * src = static_cast<const uint8_t *>(mb.verify_carry[(size_t) fi].ptr) + last_c_row * DSV41_CARRY_ROW_BYTES;
                    rt_.memcpy_d2d(0, sym_u8 + (size_t) fi * kLayerStrideB + per_l, src, DSV41_CARRY_ROW_BYTES, a_d2d);
                }
            }
        }
        if (!run_k(use_c2c_last_all ? plan.c2c_r3_to_all : plan.c2c_r3_to_r0)) return false;
        if (use_c2c_last_all ? (gr != 3) : (gr == 0)) {
            for (int l = 0; l < 20; ++l) {
                const uint8_t * src = sym_u8 + (size_t) l * kLayerStrideB;
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa.ptr)       + swa_slot_off * 512u, src,            full_swa, a_d2d);
                rt_.memcpy_d2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u,  src + full_swa, full_sc,  a_d2d);
            }
        }
        if (use_c2c_last_all && !slot_verify_carry_.empty()) {
            for (int fi = 0; fi < 3; ++fi) {
                rt_.memcpy_d2d(0, slot_verify_carry_[0][(size_t) sl][(size_t) fi].ptr,
                               sym_u8 + (size_t) fi * kLayerStrideB + per_l, DSV41_CARRY_ROW_BYTES, a_d2d);
            }
        }
        if (use_c2c_last_all) sync_swa_shadow(false, 20);
        if (cfg_.async_stream && !rt_.sync(0)) return false;
    } else {
        if (cfg_.async_stream && !rt_.sync(0)) return false;
        barrier();
        const bool async_end = cfg_.async_stream;
        if (gr == last_gr) {
            for (int l = 0; l < n_bcast_l; ++l) {
                uint8_t * dst = shm_u8 + (size_t) l * per_l;
                rt_.memcpy_d2h(0, dst,            static_cast<uint8_t *>(ka_p.layers[l].swa.ptr)       + swa_slot_off * 512u, full_swa, async_end);
                rt_.memcpy_d2h(0, dst + full_swa, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u,  full_sc,  async_end);
            }
            if (sp4_is_last) {
                const size_t last_c_row = (size_t) std::max(0, (c_valid[1] > 0 ? c_valid[1] : c_valid[0]) - 1);
                for (int fi = 0; fi < 3; ++fi) {
                    const uint8_t * src = static_cast<const uint8_t *>(mb.verify_carry[(size_t) fi].ptr) + last_c_row * DSV41_CARRY_ROW_BYTES;
                    rt_.memcpy_d2h(0, shm_u8 + carry_off + (size_t) fi * DSV41_CARRY_ROW_BYTES, src, DSV41_CARRY_ROW_BYTES, async_end);
                }
            }
            if (async_end && !rt_.sync(0)) return false;
        }
        barrier();
        if (sp4_is_last ? (gr != last_gr) : (gr == 0)) {
            for (int l = 0; l < n_bcast_l; ++l) {
                const uint8_t * src = shm_u8 + (size_t) l * per_l;
                rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa.ptr)       + swa_slot_off * 512u, src,            full_swa, async_end);
                rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u,  src + full_swa, full_sc,  async_end);
            }
        }
        if (sp4_is_last && !slot_verify_carry_.empty()) {
            for (int fi = 0; fi < 3; ++fi) {
                rt_.memcpy_h2d(0, slot_verify_carry_[0][(size_t) sl][(size_t) fi].ptr,
                               shm_u8 + carry_off + (size_t) fi * DSV41_CARRY_ROW_BYTES, DSV41_CARRY_ROW_BYTES, async_end);
            }
        }
        if (async_end && !rt_.sync(0)) return false;
        if (sp4_is_last) sync_swa_shadow(false, n_bcast_l);
        barrier();
    }
    // 4. CED Decoder-Only Tail: stage last K rows of L19 output (L20 input) across all 4 ranks via SHM.
    if (sp4_is_last && ced_enc_only && dec_tail_req > 0) {
        if (!stage_sp4_ced_dec_tail(gr, n_valid, dec_tail_req, shm_u8, barrier, kLocal)) return false;
    }
    slot_carry_state_[(size_t) sl] = { start_pos + n_valid - 1, 1, -1, true };
    return true;
}

bool dsv41_rank_engine::stage_sp4_ced_dec_tail(int gr, int n_valid, int dec_tail_req,
                                               uint8_t * shm_u8, const std::function<void()> & barrier,
                                               int kLocal) {
    const size_t  h       = (size_t) cfg_.hidden;
    const size_t  h_b     = h * sizeof(uint16_t);
    const auto &  mb      = macro_2048_bufs_[0];
    const int     k_tail  = std::min(dec_tail_req, std::min(n_valid, 128));
    const int     t0      = n_valid - k_tail;
    const size_t  res_rb  = (size_t) DSV41_HC_STREAMS * h_b;
    const size_t  pre_rb  = (size_t) DSV41_HC_STREAMS * sizeof(float);
    const size_t  cmb_rb  = (size_t) DSV41_HC_STREAMS * (size_t) DSV41_HC_STREAMS * sizeof(float);
    const size_t  off_ar   = (size_t) k_tail * res_rb;
    const size_t  off_pre  = off_ar + (size_t) k_tail * h_b;
    const size_t  off_post = off_pre + (size_t) k_tail * pre_rb;
    const size_t  off_comb = off_post + (size_t) k_tail * pre_rb;
    const int     lo = std::max(t0, gr * kLocal);
    const int     hi = std::min(n_valid, (gr + 1) * kLocal);
    if (lo < hi) {
        const size_t cnt   = (size_t) (hi - lo);
        const size_t l_off = (size_t) (lo - gr * kLocal);
        const size_t d_off = (size_t) (lo - t0);
        const bool   a_dt  = cfg_.async_stream;
        rt_.memcpy_d2h(0, shm_u8 + d_off * res_rb,            static_cast<uint8_t *>(mb.residual.ptr)   + l_off * res_rb, cnt * res_rb, a_dt);
        rt_.memcpy_d2h(0, shm_u8 + off_ar + d_off * h_b,      static_cast<uint8_t *>(mb.ar_recv.ptr)    + ((size_t) gr * kLocal + l_off) * h_b, cnt * h_b, a_dt);
        rt_.memcpy_d2h(0, shm_u8 + off_pre + d_off * pre_rb,  static_cast<uint8_t *>(mb.mhc_pre_a.ptr)  + l_off * pre_rb, cnt * pre_rb, a_dt);
        rt_.memcpy_d2h(0, shm_u8 + off_post + d_off * pre_rb, static_cast<uint8_t *>(mb.mhc_post_a.ptr) + l_off * pre_rb, cnt * pre_rb, a_dt);
        rt_.memcpy_d2h(0, shm_u8 + off_comb + d_off * cmb_rb, static_cast<uint8_t *>(mb.mhc_comb_a.ptr) + l_off * cmb_rb, cnt * cmb_rb, a_dt);
        if (a_dt && !rt_.sync(0)) return false;
    }
    barrier();
    ced_dec_tail_.n_rows = k_tail;
    ced_dec_tail_.residual.resize((size_t) k_tail * DSV41_HC_STREAMS * h);
    ced_dec_tail_.ar_recv.resize((size_t) k_tail * h);
    ced_dec_tail_.pre.resize((size_t) k_tail * DSV41_HC_STREAMS);
    ced_dec_tail_.post.resize((size_t) k_tail * DSV41_HC_STREAMS);
    ced_dec_tail_.comb.resize((size_t) k_tail * DSV41_HC_STREAMS * DSV41_HC_STREAMS);
    std::memcpy(ced_dec_tail_.residual.data(), shm_u8,            (size_t) k_tail * res_rb);
    std::memcpy(ced_dec_tail_.ar_recv.data(),  shm_u8 + off_ar,   (size_t) k_tail * h_b);
    std::memcpy(ced_dec_tail_.pre.data(),      shm_u8 + off_pre,  (size_t) k_tail * pre_rb);
    std::memcpy(ced_dec_tail_.post.data(),     shm_u8 + off_post, (size_t) k_tail * pre_rb);
    std::memcpy(ced_dec_tail_.comb.data(),     shm_u8 + off_comb, (size_t) k_tail * cmb_rb);
    barrier();
    return true;
}

}  // namespace axera

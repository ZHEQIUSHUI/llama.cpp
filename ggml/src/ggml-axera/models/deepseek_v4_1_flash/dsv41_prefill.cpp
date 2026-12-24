#include "dsv41_internal.h"

namespace axera {

bool dsv41_rank_engine::sp4_prefill_2048_ready() const {
    if (!ready_ || resolved_.empty() || !rt_.shmem_active() || shard_world() != 4) return false;
    const auto & rk = resolved_[0];
    if (!rk.moe_macro_2048_sp4 || !rk.sp4_mhc_ffn_prep_512 || !rk.neulink_add_even_2048 ||
        !rk.sp4_kv_append_swa || !rk.sp4_kv_append_full || !rk.sp4_kv_append_publish) {
        return false;
    }
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        if (!rk.sp4_attn_rep[(size_t) l]) return false;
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
    if (!ready_ || (int) resolved_.size() < cfg_.world) return false;
    if (sp4_prefill_2048_ready()) return true;
    if (!batched_attn_carry_ready(5)) return false;  // T=256 attention_prefill_v2_opt must be ready
    for (int r = 0; r < cfg_.world; ++r) {
        if (!resolved_[(size_t) r].moe_macro_2048) return false;
    }
    return true;
}

bool dsv41_rank_engine::ced_macro_prefill_2048_ready() const {
    if (mp_active()) return mp_->caps().ced_macro_prefill_2048_ready != 0;
    if (!macro_prefill_2048_ready()) return false;
    if (sp4_prefill_2048_ready()) return true;
    for (int r = 0; r < cfg_.world; ++r) {
        if (!resolved_[(size_t) r].ced_l20_kv_write) return false;
    }
    return true;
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
    if ((int) macro_2048_plans_.size() < cfg_.world) {
        macro_2048_plans_.resize((size_t) cfg_.world);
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

bool dsv41_rank_engine::build_macro_2048_exec_plan() {
    if (!ensure_macro_2048_resources()) return false;
    constexpr int kMacroRows = 2048;
    constexpr int kChunkRows = 256;
    const size_t  m_full_b   = (size_t) kMacroRows * (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t  m_res_b    = (size_t) DSV41_HC_STREAMS * m_full_b;
    const size_t  m_pre_b    = (size_t) kMacroRows * DSV41_HC_STREAMS * sizeof(float);
    const size_t  m_comb_b   = (size_t) kMacroRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);

    const size_t  c_full_b   = (size_t) kChunkRows * (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t  c_res_b    = (size_t) DSV41_HC_STREAMS * c_full_b;
    const size_t  c_pre_b    = (size_t) kChunkRows * DSV41_HC_STREAMS * sizeof(float);
    const size_t  c_comb_b   = (size_t) kChunkRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t  c_sel_b    = (size_t) kChunkRows * 512u * sizeof(int32_t);
    const size_t  c_blk_b    = (size_t) kChunkRows * 2048u * sizeof(int32_t);
    const size_t  c_i32_b    = (size_t) kChunkRows * sizeof(int32_t);
    const size_t  c_rot_b    = (size_t) kChunkRows * 32u * sizeof(float);

    auto ptr_off = [](void * base, size_t off) -> void * {
        return static_cast<uint8_t *>(base) + off;
    };

    for (int r = 0; r < cfg_.world; ++r) {
        auto &       plan = macro_2048_plans_[(size_t) r];
        auto &       mb   = macro_2048_bufs_[(size_t) r];
        auto &       ka_p = kv_all_[(size_t) r];
        const auto * rw   = (r < (int) weights_.size() && weights_[(size_t) r].loaded) ? &weights_[(size_t) r] : nullptr;
        const mc_kernel_handle * km = resolved_[(size_t) r].moe_macro_2048;
        if (!km) return false;

        for (int l = 0; l < DSV41_LAYERS; ++l) {
            auto &                 ls    = plan.layers[(size_t) l];
            const dsv41_layer_spec lspec = dsv41_describe_layer(l);
            const bool             is_cf = (lspec.mode == dsv41_layer_mode::FULL);
            const mc_kernel_handle * ka  = is_cf ? resolve_bucket_attn_batched_carry(r, kChunkRows)
                                                 : resolve_bucket_attn_batched(r, kChunkRows, l);
            if (!ka) return false;
            const int fi = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));

            for (int c = 0; c < 8; ++c) {
                const auto & mr = mb.meta_chunks[(size_t) c][(size_t) std::clamp(lspec.ratio, 0, 2)];
                std::map<std::string, mc_io_tensor> in_a = {
                    { "residual",       { ptr_off(mb.residual.ptr,   (size_t) c * c_res_b),  c_res_b  } },
                    { "incoming_pre",   { ptr_off(mb.mhc_pre_a.ptr,  (size_t) c * c_pre_b),  c_pre_b  } },
                    { "prev_branch",    { ptr_off(mb.ar_recv.ptr,    (size_t) c * c_full_b), c_full_b } },
                    { "prev_post",      { ptr_off(mb.mhc_post_a.ptr, (size_t) c * c_pre_b),  c_pre_b  } },
                    { "prev_comb",      { ptr_off(mb.mhc_comb_a.ptr, (size_t) c * c_comb_b), c_comb_b } },
                    { "positions",      { mr.positions.ptr, c_i32_b } },
                    { "cos",            { mr.cos.ptr, c_rot_b } },
                    { "sin",            { mr.sin.ptr, c_rot_b } },
                    { "swa_base",       { mr.swa_base.ptr, c_i32_b } },
                    { "swa_write_dest", { mr.swa_write_dest.ptr, c_i32_b } },
                    { "swa",            { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                    { "swa_scale",      { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                    { "main_base",      { mr.main_base.ptr, c_i32_b } },
                    { "pair_a_idx",     { mr.pair_a_idx.ptr, c_i32_b } },
                    { "pair_b_idx",     { mr.pair_b_idx.ptr, c_i32_b } },
                    { "main_write_dest",{ mr.main_write_dest.ptr, c_i32_b } },
                    { "ccos",           { mr.ccos.ptr, c_rot_b } },
                    { "csin",           { mr.csin.ptr, c_rot_b } },
                    { "tmp_q",          { mb.tmp_q.ptr, mb.tmp_q.bytes } },
                };
                if (ka_p.layers[l].main.ptr) {
                    in_a["main"]          = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                    in_a["main_scale"]    = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                    in_a["valid_lengths"] = { mr.valid_lengths.ptr, c_i32_b };
                    in_a["selected"]      = { ptr_off(mb.selected.ptr, (size_t) c * c_sel_b), c_sel_b };
                    in_a["blocks"]        = { ptr_off(mb.blocks.ptr,   (size_t) c * c_blk_b), c_blk_b };
                    in_a["block_counts"]  = { mr.block_counts.ptr, c_i32_b };
                }
                if (ka_p.layers[l].index.ptr) {
                    in_a["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                    in_a["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
                }
                if (is_cf && fi >= 0 && ka_p.layers[l].carry_pool.ptr) {
                    in_a["carry_pool"]   = { ka_p.layers[l].carry_pool.ptr, ka_p.layers[l].carry_pool.bytes };
                    in_a["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, (size_t) kChunkRows * DSV41_CARRY_ROW_BYTES };
                }
                if (rw) {
                    for (const auto & [wn, wb] : rw->attn[l]) {
                        if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                    }
                    if (macro_attn_tp4_ && shard_world() > 1) {
                        for (const auto & [wn, wb] : rw->attn_tp4[l]) {
                            if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                        }
                    }
                }
                std::map<std::string, mc_io_tensor> out_a = {
                    { "residual_out", { ptr_off(mb.residual_alt.ptr, (size_t) c * c_res_b),  c_res_b  } },
                    { "next_pre",     { ptr_off(mb.mhc_pre_b.ptr,    (size_t) c * c_pre_b),  c_pre_b  } },
                    { "partial",      { ptr_off(mb.attn_full.ptr,    (size_t) c * c_full_b), c_full_b } },
                    { "post",         { ptr_off(mb.mhc_post_b.ptr,   (size_t) c * c_pre_b),  c_pre_b  } },
                    { "comb",         { ptr_off(mb.mhc_comb_b.ptr,   (size_t) c * c_comb_b), c_comb_b } },
                    { "swa",          { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                    { "swa_scale",    { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                    { "tmp_q",        { mb.tmp_q.ptr, mb.tmp_q.bytes } },
                };
                if (ka_p.layers[l].main.ptr) {
                    out_a["main"]       = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                    out_a["main_scale"] = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                    out_a["selected"]   = { ptr_off(mb.selected.ptr, (size_t) c * c_sel_b), c_sel_b };
                    out_a["blocks"]     = { ptr_off(mb.blocks.ptr,   (size_t) c * c_blk_b), c_blk_b };
                }
                if (ka_p.layers[l].index.ptr) {
                    out_a["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                    out_a["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
                }
                if (is_cf && fi >= 0) {
                    out_a["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, (size_t) kChunkRows * DSV41_CARRY_ROW_BYTES };
                }
                if (!dsv41_bind_named_io(*ka, in_a, out_a, ls.attn_chunks[(size_t) c], 0)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 attn bind failed rank=%d layer=%d chunk=%d\n", r, l, c);
                    std::fflush(stderr);
                    return false;
                }
            }

            std::map<std::string, mc_io_tensor> in_m = {
                { "residual",     { mb.residual_alt.ptr, m_res_b  } },
                { "incoming_pre", { mb.mhc_pre_b.ptr,    m_pre_b  } },
                { "prev_branch",  { mb.attn_full.ptr,    m_full_b } },
                { "prev_post",    { mb.mhc_post_b.ptr,   m_pre_b  } },
                { "prev_comb",    { mb.mhc_comb_b.ptr,   m_comb_b } },
                { "valid",        { mb.valid_mask.ptr,   (size_t) kMacroRows } },
                { "tmp_x",        { mb.tmp_x.ptr,        m_full_b } },
            };
            if (rw) {
                for (const auto & [wn, wb] : rw->moe[l]) {
                    if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
                }
            }
            const std::map<std::string, mc_io_tensor> out_m = {
                { "residual_out", { mb.residual.ptr,  m_res_b  } },
                { "next_pre",     { mb.mhc_pre_a.ptr, m_pre_b  } },
                { "partial",      { mb.ar_recv.ptr,   m_full_b } },
                { "post",         { mb.mhc_post_a.ptr, m_pre_b } },
                { "comb",         { mb.mhc_comb_a.ptr, m_comb_b } },
                { "tmp_x",        { mb.tmp_x.ptr,     m_full_b } },
            };
            if (!dsv41_bind_named_io(*km, in_m, out_m, ls.moe, 0)) {
                std::fprintf(stderr, "[dsv41] ERROR: macro2048 moe bind failed rank=%d layer=%d\n", r, l);
                std::fflush(stderr);
                return false;
            }
            if (macro_attn_tp4_ && shard_world() > 1) {
                ls.attn_ar_send  = mb.attn_full.ptr;
                ls.attn_ar_recv  = mb.attn_full.ptr;
                ls.attn_ar_count = (size_t) kMacroRows * (size_t) cfg_.hidden;
            }
            const bool moe_nl_fused = km->neulink_fused && rt_.shmem_active() && shard_world() > 1;
            ls.ar_send  = moe_nl_fused ? nullptr : mb.ar_recv.ptr;
            ls.ar_recv  = moe_nl_fused ? nullptr : mb.ar_recv.ptr;
            ls.ar_count = moe_nl_fused ? 0u : ((size_t) kMacroRows * (size_t) cfg_.hidden);
            if (rt_.shmem_active() && shard_world() > 1 && macro_attn_tp4_) {
                const mc_kernel_handle * k_even = resolve_neulink_add(r, kMacroRows, false);
                const mc_kernel_handle * k_odd  = moe_nl_fused ? nullptr : resolve_neulink_add(r, kMacroRows, true);
                if (k_even && (moe_nl_fused || k_odd)) {
                    if (!bind_neulink_add_call(r, k_even, mb.attn_full.ptr, m_full_b, ls.neulink_attn_ar) ||
                        (k_odd && !bind_neulink_add_call(r, k_odd, mb.ar_recv.ptr, m_full_b, ls.neulink_moe_ar))) {
                        std::fprintf(stderr, "[dsv41] ERROR: macro2048 neulink_add bind failed rank=%d layer=%d\n", r, l);
                        return false;
                    }
                }
            }
        }
        plan.ced_ready = false;
        if (const mc_kernel_handle * k_ced = resolved_[(size_t) r].ced_l20_kv_write) {
            bool ced_ok = (ka_p.layers[20].main.ptr != nullptr && ka_p.layers[20].index.ptr != nullptr);
            for (int c = 0; c < 8 && ced_ok; ++c) {
                const auto & mr = mb.meta_chunks[(size_t) c][1]; // Layer 20 ratio=1
                std::map<std::string, mc_io_tensor> in_c = {
                    { "residual",        { ptr_off(mb.residual.ptr,   (size_t) c * c_res_b),  c_res_b  } },
                    { "incoming_pre",    { ptr_off(mb.mhc_pre_a.ptr,  (size_t) c * c_pre_b),  c_pre_b  } },
                    { "prev_branch",     { ptr_off(mb.ar_recv.ptr,    (size_t) c * c_full_b), c_full_b } },
                    { "prev_post",       { ptr_off(mb.mhc_post_a.ptr, (size_t) c * c_pre_b),  c_pre_b  } },
                    { "prev_comb",       { ptr_off(mb.mhc_comb_a.ptr, (size_t) c * c_comb_b), c_comb_b } },
                    { "pair_a_idx",      { mr.pair_a_idx.ptr, c_i32_b } },
                    { "pair_b_idx",      { mr.pair_b_idx.ptr, c_i32_b } },
                    { "main_write_dest", { mr.main_write_dest.ptr, c_i32_b } },
                    { "ccos",            { mr.ccos.ptr, c_rot_b } },
                    { "csin",            { mr.csin.ptr, c_rot_b } },
                    { "main",            { ka_p.layers[20].main.ptr, ka_p.layers[20].main.bytes } },
                    { "main_scale",      { ka_p.layers[20].main_scale.ptr, ka_p.layers[20].main_scale.bytes } },
                    { "index",           { ka_p.layers[20].index.ptr, ka_p.layers[20].index.bytes } },
                    { "index_scale",     { ka_p.layers[20].index_scale.ptr, ka_p.layers[20].index_scale.bytes } },
                };
                if (rw) {
                    for (const auto & [wn, wb] : rw->attn[20]) {
                        if (wb.ptr) in_c[wn] = { wb.ptr, wb.bytes };
                    }
                }
                const std::map<std::string, mc_io_tensor> out_c = {
                    { "residual_out", { ptr_off(mb.residual_alt.ptr, (size_t) c * c_res_b),  c_res_b  } },
                    { "next_pre",     { ptr_off(mb.mhc_pre_b.ptr,    (size_t) c * c_pre_b),  c_pre_b  } },
                    { "post",         { ptr_off(mb.mhc_post_b.ptr,   (size_t) c * c_pre_b),  c_pre_b  } },
                    { "comb",         { ptr_off(mb.mhc_comb_b.ptr,   (size_t) c * c_comb_b), c_comb_b } },
                    { "main",         { ka_p.layers[20].main.ptr, ka_p.layers[20].main.bytes } },
                    { "main_scale",   { ka_p.layers[20].main_scale.ptr, ka_p.layers[20].main_scale.bytes } },
                    { "index",        { ka_p.layers[20].index.ptr, ka_p.layers[20].index.bytes } },
                    { "index_scale",  { ka_p.layers[20].index_scale.ptr, ka_p.layers[20].index_scale.bytes } },
                };
                if (!dsv41_bind_named_io(*k_ced, in_c, out_c, plan.ced_l20_chunks[(size_t) c], 0)) {
                    std::fprintf(stderr, "[dsv41] WARN: macro2048 ced_l20 bind failed rank=%d chunk=%d (disabling CED 20L)\n", r, c);
                    std::fflush(stderr);
                    ced_ok = false;
                }
            }
            plan.ced_ready = ced_ok;
        }
        plan.ready = true;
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
                                                              bool                  ced_enc_only, int sp4_flags) {
    if (mp_active()) return mp_->run_macro_prefill_2048_all_ranks_slot(slot_id, start_pos, emb_2048_bf16, context_len, in_graph_comm, ced_enc_only, sp4_flags);
    if (!macro_prefill_2048_ready() || !emb_2048_bf16) return false;
    if (macro_2048_plans_.empty() || !macro_2048_plans_[0].ready) {
        if (!build_macro_2048_exec_plan()) return false;
    }
    constexpr int kMacroRows = 2048;
    constexpr int kChunkRows = 256;
    const int     sl         = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const int     kv_max_b   = (!kv_all_.empty() && kv_all_[0].max_bucket > 0) ? kv_all_[0].max_bucket : 256;

    ensure_rope_tables(std::max(context_len, start_pos + kMacroRows) + 64);

    // Prepare 2048-row Layer-0 mHC inputs + 8x256 chunk metadata on host
    const size_t          h         = (size_t) cfg_.hidden;
    const size_t          row_bytes = h * sizeof(uint16_t);
    std::vector<uint16_t> res4((size_t) kMacroRows * DSV41_HC_STREAMS * h);
    for (int t = 0; t < kMacroRows; ++t) {
        const uint16_t * src = emb_2048_bf16 + (size_t) t * h;
        for (int s = 0; s < DSV41_HC_STREAMS; ++s) {
            std::memcpy(res4.data() + ((size_t) t * DSV41_HC_STREAMS + (size_t) s) * h, src, row_bytes);
        }
    }
    std::vector<uint16_t> l00_branch((size_t) kMacroRows * h, 0);
    std::vector<float>    l00_post((size_t) kMacroRows * DSV41_HC_STREAMS, 0.0f);
    std::vector<float>    l00_pre((size_t) kMacroRows * DSV41_HC_STREAMS, 0.0f);
    std::vector<float>    l00_comb((size_t) kMacroRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
    for (int t = 0; t < kMacroRows; ++t) {
        l00_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
        for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
            l00_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
        }
    }

    struct chunk_host_meta {
        dsv41_batched_attn_meta           meta;
        std::array<std::vector<float>, 3> hcos, hsin, hccos, hcsin;
    };
    std::array<chunk_host_meta, 8> cmeta;
    for (int c = 0; c < 8; ++c) {
        const std::vector<dsv41_batched_seq_item> it = { { sl, start_pos + c * kChunkRows, kChunkRows, 0 } };
        cmeta[(size_t) c].meta = dsv41_build_batched_attn_meta(it, kChunkRows, context_len, kv_max_b, true, kv_all_[0].total_slots);
        for (int ratio = 0; ratio <= 2; ++ratio) {
            auto & hc = cmeta[(size_t) c].hcos[(size_t) ratio];
            auto & hs = cmeta[(size_t) c].hsin[(size_t) ratio];
            hc.resize((size_t) kChunkRows * 32u);
            hs.resize((size_t) kChunkRows * 32u);
            for (int t = 0; t < kChunkRows; ++t) {
                const int p = std::clamp(cmeta[(size_t) c].meta.positions[(size_t) t], 0, rope_max_pos_ - 1);
                std::memcpy(hc.data() + (size_t) t * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) p * 32u, 32u * sizeof(float));
                std::memcpy(hs.data() + (size_t) t * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) p * 32u, 32u * sizeof(float));
            }
            if (ratio > 0) {
                const auto & rm = cmeta[(size_t) c].meta.ratio_meta[(size_t) ratio];
                auto & hcc = cmeta[(size_t) c].hccos[(size_t) ratio];
                auto & hcs = cmeta[(size_t) c].hcsin[(size_t) ratio];
                hcc.resize((size_t) rm.n_pairs * 32u);
                hcs.resize((size_t) rm.n_pairs * 32u);
                for (int m = 0; m < rm.n_pairs; ++m) {
                    const int cp = std::clamp(rm.pair_rope_pos[(size_t) m], 0, rope_max_pos_ - 1);
                    std::memcpy(hcc.data() + (size_t) m * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
                    std::memcpy(hcs.data() + (size_t) m * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
                }
            }
        }
    }

    std::atomic<bool> all_ok{ true };
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        comm.reset_step_counters(rank);
        auto &       mb   = macro_2048_bufs_[(size_t) rank];
        const auto & plan = macro_2048_plans_[(size_t) rank];
        uint16_t *   ar_h = ar_host_ptr(rank);

        // Parallel H2D upload of 2048-row embeddings + L00 mHC + 8x256 chunk metadata
        rt_.memcpy_h2d(rank, mb.residual.ptr,   res4.data(),       res4.size() * sizeof(uint16_t), false);
        rt_.memcpy_h2d(rank, mb.ar_recv.ptr,    l00_branch.data(), l00_branch.size() * sizeof(uint16_t), false);
        rt_.memcpy_h2d(rank, mb.mhc_post_a.ptr, l00_post.data(),   l00_post.size() * sizeof(float), false);
        rt_.memcpy_h2d(rank, mb.mhc_pre_a.ptr,  l00_pre.data(),    l00_pre.size() * sizeof(float), false);
        rt_.memcpy_h2d(rank, mb.mhc_comb_a.ptr, l00_comb.data(),   l00_comb.size() * sizeof(float), false);
        for (int c = 0; c < 8; ++c) {
            const auto & cm = cmeta[(size_t) c];
            for (int ratio = 0; ratio <= 2; ++ratio) {
                auto & mr = mb.meta_chunks[(size_t) c][(size_t) ratio];
                rt_.memcpy_h2d(rank, mr.positions.ptr,      cm.meta.positions.data(),      cm.meta.positions.size() * sizeof(int32_t), false);
                rt_.memcpy_h2d(rank, mr.swa_base.ptr,       cm.meta.swa_base.data(),       cm.meta.swa_base.size() * sizeof(int32_t), false);
                rt_.memcpy_h2d(rank, mr.swa_write_dest.ptr, cm.meta.swa_write_dest.data(), cm.meta.swa_write_dest.size() * sizeof(int32_t), false);
                rt_.memcpy_h2d(rank, mr.cos.ptr,            cm.hcos[(size_t) ratio].data(), cm.hcos[(size_t) ratio].size() * sizeof(float), false);
                rt_.memcpy_h2d(rank, mr.sin.ptr,            cm.hsin[(size_t) ratio].data(), cm.hsin[(size_t) ratio].size() * sizeof(float), false);
                if (ratio > 0) {
                    const auto & rm = cm.meta.ratio_meta[(size_t) ratio];
                    rt_.memcpy_h2d(rank, mr.main_base.ptr,       rm.main_base.data(),       rm.main_base.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.valid_lengths.ptr,   rm.valid_lengths.data(),   rm.valid_lengths.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.block_counts.ptr,    rm.block_counts.data(),    rm.block_counts.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.pair_a_idx.ptr,      rm.pair_a_idx.data(),      rm.pair_a_idx.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.pair_b_idx.ptr,      rm.pair_b_idx.data(),      rm.pair_b_idx.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.main_write_dest.ptr, rm.main_write_dest.data(), rm.main_write_dest.size() * sizeof(int32_t), false);
                    rt_.memcpy_h2d(rank, mr.ccos.ptr,            cm.hccos[(size_t) ratio].data(), cm.hccos[(size_t) ratio].size() * sizeof(float), false);
                    rt_.memcpy_h2d(rank, mr.csin.ptr,            cm.hcsin[(size_t) ratio].data(), cm.hcsin[(size_t) ratio].size() * sizeof(float), false);
                }
            }
        }

        // Layer-by-layer decoupled Macro-Prefill:
        //   8x256 Attention (TP=4 or Replicated) -> 1x2048 MoE (EP=4) -> C2C or L3-hot pinned 8x2.6MB AllReduce
        if (kv_all_[(size_t) rank].allocated && kv_all_[(size_t) rank].sb_swa_scale[0].ptr) {
            auto & ka_s = kv_all_[(size_t) rank];
            for (int sl_i = 0; sl_i < DSV41_LAYERS; ++sl_i) {
                int idx_in = 0;
                const int g = dsv41_find_sb_group(sl_i, idx_in);
                if (g < 0 || idx_in == 0) continue;
                auto & e = ka_s.layers[sl_i];
                uint8_t * packed_p = static_cast<uint8_t *>(ka_s.sb_swa_scale[(size_t) g].ptr) + (size_t) idx_in * e.swa_scale.bytes;
                if (e.swa_scale.ptr && e.swa_scale.ptr != packed_p) {
                    rt_.memcpy_d2d(rank, e.swa_scale.ptr, packed_p, e.swa_scale.bytes, cfg_.async_stream);
                }
            }
        }
        uint16_t * const ar_tile = mb.ar_pinned ? static_cast<uint16_t *>(mb.ar_pinned) : ar_h;
        const bool do_ced_20l = ced_enc_only && plan.ced_ready;
        const int  n_run_l    = do_ced_20l ? 20 : DSV41_LAYERS;
        for (int l = 0; l < n_run_l; ++l) {
            const auto & ls = plan.layers[(size_t) l];
            auto do_macro_ar = [&](const void * s_buf, void * r_buf, size_t cnt) {
                if (rt_.kind() == mc_backend_kind::AXCL &&
                    rt_.ccl_allreduce_bf16(rank, s_buf, r_buf, cnt, false)) {
                    return;
                }
                const size_t tile_elems = cnt / 8u;
                const size_t tile_bytes = tile_elems * sizeof(uint16_t);
                rt_.sync(rank);
                for (size_t ci = 0; ci < 8u; ++ci) {
                    const void * s_ptr = static_cast<const uint8_t *>(s_buf) + ci * tile_bytes;
                    void *       r_ptr = static_cast<uint8_t *>(r_buf) + ci * tile_bytes;
                    rt_.memcpy_d2h(rank, ar_tile, s_ptr, tile_bytes, false);
                    comm.all_reduce_sum_bf16(rank, ar_tile, tile_elems);
                    rt_.memcpy_h2d(rank, r_ptr, ar_tile, tile_bytes, false);
                }
            };
            for (int c = 0; c < 8; ++c) {
                const auto & ac = ls.attn_chunks[(size_t) c];
                if (!rt_.execute_raw(*ac.handle, ac.group, ac.inputs.data(), ac.inputs.size(),
                                     ac.outputs.data(), ac.outputs.size(), cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 attn failed rank=%d layer=%d chunk=%d\n", rank, l, c);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (!in_graph_comm && (comm.world() > 1 || shard_world() > 1) && ls.attn_ar_count > 0 && ls.attn_ar_send && ls.attn_ar_recv) {
                if (ls.neulink_attn_ar.handle) {
                    if (!rt_.execute_raw(*ls.neulink_attn_ar.handle, ls.neulink_attn_ar.group,
                                         ls.neulink_attn_ar.inputs.data(), ls.neulink_attn_ar.inputs.size(),
                                         ls.neulink_attn_ar.outputs.data(), ls.neulink_attn_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: macro2048 neulink_add_even failed rank=%d layer=%d\n", rank, l);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    do_macro_ar(ls.attn_ar_send, ls.attn_ar_recv, ls.attn_ar_count);
                }
            }
            if (!rt_.execute_raw(*ls.moe.handle, ls.moe.group, ls.moe.inputs.data(), ls.moe.inputs.size(),
                                 ls.moe.outputs.data(), ls.moe.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41] ERROR: macro2048 moe failed rank=%d layer=%d\n", rank, l);
                std::fflush(stderr);
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if (!in_graph_comm && (comm.world() > 1 || shard_world() > 1) && ls.ar_count > 0 && ls.ar_send && ls.ar_recv) {
                if (ls.neulink_moe_ar.handle) {
                    if (!rt_.execute_raw(*ls.neulink_moe_ar.handle, ls.neulink_moe_ar.group,
                                         ls.neulink_moe_ar.inputs.data(), ls.neulink_moe_ar.inputs.size(),
                                         ls.neulink_moe_ar.outputs.data(), ls.neulink_moe_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: macro2048 neulink_add_odd failed rank=%d layer=%d\n", rank, l);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    do_macro_ar(ls.ar_send, ls.ar_recv, ls.ar_count);
                }
            }
            // Fence per layer in macro2048 so long-context (128K/256K) chunks never backlog >10 tasks or trigger AXCCL peer timeout (0x80315b20).
            if (cfg_.async_stream) {
                if (!rt_.sync(rank)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 layer sync failed rank=%d layer=%d\n", rank, l);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
        if (do_ced_20l) {
            for (int c = 0; c < 8; ++c) {
                const auto & cc = plan.ced_l20_chunks[(size_t) c];
                if (!rt_.execute_raw(*cc.handle, cc.group, cc.inputs.data(), cc.inputs.size(),
                                     cc.outputs.data(), cc.outputs.size(), cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 ced_l20 failed rank=%d chunk=%d\n", rank, c);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (cfg_.async_stream) {
                if (!rt_.sync(rank)) {
                    std::fprintf(stderr, "[dsv41] ERROR: macro2048 ced_l20 sync failed rank=%d\n", rank);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
        if (kv_all_[(size_t) rank].allocated && kv_all_[(size_t) rank].sb_swa_scale[0].ptr) {
            auto & ka_s = kv_all_[(size_t) rank];
            for (int sl_i = 0; sl_i < DSV41_LAYERS; ++sl_i) {
                int idx_in = 0;
                const int g = dsv41_find_sb_group(sl_i, idx_in);
                if (g < 0 || idx_in == 0) continue;
                auto & e = ka_s.layers[sl_i];
                uint8_t * packed_p = static_cast<uint8_t *>(ka_s.sb_swa_scale[(size_t) g].ptr) + (size_t) idx_in * e.swa_scale.bytes;
                if (e.swa_scale.ptr && e.swa_scale.ptr != packed_p) {
                    rt_.memcpy_d2d(rank, packed_p, e.swa_scale.ptr, e.swa_scale.bytes, cfg_.async_stream);
                }
            }
        }
        // Fence NPU compute stream before staging chunk-7 last row (255) verify_carry -> slot_verify_carry_
        rt_.sync(rank);
        if (!slot_verify_carry_.empty()) {
            for (int fi = 0; fi < 3; ++fi) {
                const uint8_t * src = static_cast<const uint8_t *>(mb.verify_carry[(size_t) fi].ptr) +
                                      (size_t) (kChunkRows - 1) * DSV41_CARRY_ROW_BYTES;
                uint8_t * dst = static_cast<uint8_t *>(slot_verify_carry_[(size_t) rank][(size_t) sl][(size_t) fi].ptr);
                rt_.memcpy_d2d(rank, dst, src, DSV41_CARRY_ROW_BYTES, /*async=*/false);
            }
        }
    });
    if (!all_ok.load(std::memory_order_acquire)) return false;

    slot_carry_state_[(size_t) sl].valid         = true;
    slot_carry_state_[(size_t) sl].base_pos      = start_pos + kMacroRows - 1;
    slot_carry_state_[(size_t) sl].n_rows        = 1;
    slot_carry_state_[(size_t) sl].committed_pos = -1;

    return true;
}

// ============================================================================
// Wave-8 P0: SP4 (2x256 tokens/chip) Replicated 64-Head Prefill + P1 Cross-Expert MoE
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
        ls.fused_ffn = (std::find(k_at->input_names.begin(), k_at->input_names.end(), "m_hc") != k_at->input_names.end());
        const bool   pp_odd  = ls.fused_ffn && ((l & 1) != 0);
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
                in_base["carry_pool"]   = { ka_p.layers[l].carry_pool.ptr, ka_p.layers[l].carry_pool.bytes };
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
            if (ls.fused_ffn && rw) {
                const char * m_keys[4] = { "hc", "base", "gain", "norm" };
                const char * m_dsts[4] = { "m_hc", "m_base", "m_gain", "m_norm" };
                for (int mi = 0; mi < 4; ++mi) {
                    if (auto it = rw->moe[l].find(m_keys[mi]); it != rw->moe[l].end() && it->second.ptr) {
                        in_at[m_dsts[mi]] = { it->second.ptr, it->second.bytes };
                    }
                }
            }
            const size_t row_off = (size_t) ci;
            std::map<std::string, mc_io_tensor> out_at;
            if (ls.fused_ffn) {
                void * mid_x_slice = offp(mb.attn_full.ptr, ((size_t) gr * (size_t) kLocal + row_off * (size_t) kChunk) * h_b);
                out_at = {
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
            } else {
                out_at = {
                    { "residual_out", { offp(mb.residual_alt.ptr, row_off * c_res_b),  c_res_b  } },
                    { "next_pre",     { offp(mb.mhc_pre_b.ptr,    row_off * c_pre_b),  c_pre_b  } },
                    { "partial",      { offp(mb.moe_partial.ptr,  row_off * c_full_b), c_full_b } },
                    { "post",         { offp(mb.mhc_post_b.ptr,   row_off * c_pre_b),  c_pre_b  } },
                    { "comb",         { offp(mb.mhc_comb_b.ptr,   row_off * c_comb_b), c_comb_b } },
                    { "swa",          { ka_p.layers[l].swa.ptr,       ka_p.layers[l].swa.bytes } },
                    { "swa_scale",    { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                    { "tmp_q",        { sb.tmp_q_rep.ptr,             tq_b } },
                };
            }
            if (ka_p.layers[l].main.ptr) {
                out_at["selected"] = { offp(mb.selected.ptr, row_off * c_sel_b), c_sel_b };
                out_at["blocks"]   = { offp(mb.blocks.ptr,   row_off * c_blk_b), c_blk_b };
            }
            if (fi >= 0) out_at["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, kChunk * DSV41_CARRY_ROW_BYTES };
            if (!dsv41_bind_named_io(*k_at, in_at, out_at, ls.attn_rep[ci], 0)) return false;
        }

        // 3. sp4_mhc_ffn_prep_t512 (skipped when ls.fused_ffn is active!)
        std::map<std::string, mc_io_tensor> in_fp = {
            { "residual",     { mb.residual_alt.ptr, kLocal * DSV41_HC_STREAMS * h_b } },
            { "incoming_pre", { mb.mhc_pre_b.ptr,    kLocal * DSV41_HC_STREAMS * sizeof(float) } },
            { "prev_branch",  { mb.moe_partial.ptr,  kLocal * h_b } },
            { "prev_post",    { mb.mhc_post_b.ptr,   kLocal * DSV41_HC_STREAMS * sizeof(float) } },
            { "prev_comb",    { mb.mhc_comb_b.ptr,   kLocal * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float) } },
        };
        if (rw) {
            for (const char * wn : { "hc", "base", "gain", "norm" }) {
                if (auto it = rw->moe[l].find(wn); it != rw->moe[l].end() && it->second.ptr) in_fp[wn] = { it->second.ptr, it->second.bytes };
            }
        }
        const bool fast_ag = (rk.sp4_c2c_shift != nullptr);
        void * mid_x_dst = fast_ag ? offp(mb.attn_full.ptr, (size_t) gr * (size_t) kLocal * h_b) : mb.tmp_x.ptr;
        const std::map<std::string, mc_io_tensor> out_fp = {
            { "residual_out", { mb.residual.ptr,   kLocal * DSV41_HC_STREAMS * h_b } },
            { "mid_x_out",    { mid_x_dst,         kLocal * h_b } },
            { "next_pre",     { mb.mhc_pre_a.ptr,  kLocal * DSV41_HC_STREAMS * sizeof(float) } },
            { "post",         { mb.mhc_post_a.ptr, kLocal * DSV41_HC_STREAMS * sizeof(float) } },
            { "comb",         { mb.mhc_comb_a.ptr, kLocal * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float) } },
        };
        if (!ls.fused_ffn) {
            if (!dsv41_bind_named_io(*rk.sp4_mhc_ffn_prep_512, in_fp, out_fp, ls.ffn_prep, 0)) return false;
        }

        // 4. Hardware NeuLink AllGather of mid_x (kLocal -> kMacro)
        const mc_kernel_handle * k_ag_sp4 = (kMacro == 1024u) ? rk.neulink_add_even_1024 : rk.neulink_add_even_2048;
        if (!k_ag_sp4 || !bind_neulink_add_call(0, k_ag_sp4, mb.attn_full.ptr, m_full_b, ls.mid_x_ag)) return false;

        // 5. SP4 T=2048 or T=1024 MoE + fused NeuLink ReduceScatter (odd parity)
        std::map<std::string, mc_io_tensor> in_m = {
            { "tmp_x", { mb.attn_full.ptr, m_full_b } },
            { "valid", { mb.valid_mask.ptr, kMacro  } },
        };
        const bool use_sp4_tp4 = (kMacro == 2048u && moe_tp4_primary_ && rk.moe_macro_2048_sp4_tp4 != nullptr);
        const mc_kernel_handle * k_moe_sp4 = (kMacro == 1024u) ? rk.moe_macro_1024_sp4
                                           : (use_sp4_tp4 ? rk.moe_macro_2048_sp4_tp4 : rk.moe_macro_2048_sp4);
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
        std::fprintf(stderr, "[dsv41] SP4 Prefill (2x256 Replicated 64-Head + %s MoE, fused_ffn=%d, c2c_kv=%d, c2c_r3r0=%d, sh32=%d) ACTIVE\n",
                     moe_tp4_primary_ ? "TP4" : "EP4",
                     plan.layers[0].fused_ffn ? 1 : 0,
                     (plan.c2c_shift.handle && plan.c2c_ag_320k.handle) ? 1 : 0,
                     plan.c2c_r3_to_r0.handle ? 1 : 0,
                     plan.c2c_shift_32.handle ? 1 : 0);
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
    const bool fast_ag_run  = (plan.c2c_shift.handle != nullptr);
    const bool use_c2c_kv   = fast_ag_run && plan.c2c_shift.handle && plan.c2c_ag_320k.handle;
    const bool sp4_is_first = ((sp4_flags & 1) != 0);
    const bool sp4_is_last  = ((sp4_flags & 2) != 0);
    const int  raw_nv       = (sp4_flags >> 8) & 0xFFF;
    const int  dec_tail_req = (sp4_flags >> 20) & 0xFF;
    const int  n_valid      = (raw_nv > 0) ? std::clamp(raw_nv, 1, kMacro) : kMacro;
    const int  last_gr      = std::clamp((n_valid - 1) / kLocal, 0, 3);
    const bool step1_async  = use_c2c_kv && cfg_.async_stream;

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
        const auto meta = dsv41_build_batched_attn_meta(it, kChunk, context_len, kv_max_b, true, ka_p.total_slots);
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
        use_c2c_kv && sp4_is_last && (last_gr == 3) && ced_enc_only && (plan.c2c_r3_to_all.handle != nullptr);
    // Wait until all 4 ranks finish reading shm_emb_2048 ONLY if shm_u8 will be reused as Host scratch!
    if (!use_c2c_kv || (sp4_is_last && !will_use_c2c_last_all) || !ced_enc_only) barrier();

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
    const size_t halo_kv_b    = 256u * 512u, halo_sc_b = 256u * 16u, halo_tot = halo_kv_b + halo_sc_b;
    const int    n_run_l      = ced_enc_only ? 21 : DSV41_LAYERS;
    for (int l = 0; l < n_run_l; ++l) {
        const auto &           ls     = plan.layers[(size_t) l];
        const dsv41_layer_spec lspec  = dsv41_describe_layer(l);
        const bool             is_src = (lspec.mode == dsv41_layer_mode::FULL || lspec.mode == dsv41_layer_mode::PUBLISH);
        const bool             ced_l20 = (ced_enc_only && l == 20);

        // 2a. KV Pre-Pass + NeuLink C2C (0 PCIe, 0 CPU sync/barrier!) or Host SHM fallback
        if (use_c2c_kv) {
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
        } else {
            constexpr bool async_shm = false;
            if (is_src) {
                if (!run_k(ls.kv_append[0]) || !run_k(ls.kv_append[1])) return false;
                if (!async_shm && !rt_.sync(0)) return false;
                const int    cap_seq = dsv41_kv_pool_capacity(context_len, kv_max_b, lspec.ratio);
                const int    nr_rank = kLocal / lspec.ratio;
                const size_t m_b = (size_t) nr_rank * 256u, ms_b = (size_t) nr_rank * 32u;
                const size_t i_b = (size_t) nr_rank * 64u,  is_b = (size_t) nr_rank * 4u;
                const size_t per_r = m_b + ms_b + i_b + is_b + halo_tot;
                const size_t r0 = (size_t) sl * (size_t) cap_seq + (size_t) ((start_pos + gr * kLocal) / lspec.ratio);
                uint8_t * my_s = shm_u8 + (size_t) gr * per_r;
                rt_.memcpy_d2h(0, my_s,                       static_cast<uint8_t *>(ka_p.layers[l].main.ptr)        + r0 * 256u, m_b,  async_shm);
                rt_.memcpy_d2h(0, my_s + m_b,                 static_cast<uint8_t *>(ka_p.layers[l].main_scale.ptr)  + r0 * 32u,  ms_b, async_shm);
                rt_.memcpy_d2h(0, my_s + m_b + ms_b,          static_cast<uint8_t *>(ka_p.layers[l].index.ptr)       + r0 * 64u,  i_b,  async_shm);
                rt_.memcpy_d2h(0, my_s + m_b + ms_b + i_b,    static_cast<uint8_t *>(ka_p.layers[l].index_scale.ptr) + r0 * 4u,   is_b, async_shm);
                if (!ced_l20 && gr < 3) {
                    uint8_t * hs = my_s + m_b + ms_b + i_b + is_b;
                    rt_.memcpy_d2h(0, hs,             static_cast<uint8_t *>(sb.swa_scratch.ptr)       + swa_slot_off * 512u, halo_kv_b, async_shm);
                    rt_.memcpy_d2h(0, hs + halo_kv_b, static_cast<uint8_t *>(sb.swa_scale_scratch.ptr) + swa_slot_off * 16u,  halo_sc_b, async_shm);
                }
                if (async_shm && !rt_.sync(0)) return false;
                barrier();
                for (int pr = 0; pr < 4; ++pr) {
                    if (pr == gr) continue;
                    const size_t pr0 = (size_t) sl * (size_t) cap_seq + (size_t) ((start_pos + pr * kLocal) / lspec.ratio);
                    const uint8_t * ps = shm_u8 + (size_t) pr * per_r;
                    rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].main.ptr)        + pr0 * 256u, ps,                    m_b,  async_shm);
                    rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].main_scale.ptr)  + pr0 * 32u,  ps + m_b,              ms_b, async_shm);
                    rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].index.ptr)       + pr0 * 64u,  ps + m_b + ms_b,       i_b,  async_shm);
                    rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].index_scale.ptr) + pr0 * 4u,   ps + m_b + ms_b + i_b, is_b, async_shm);
                }
                if (!ced_l20 && gr > 0) {
                    const uint8_t * hs = shm_u8 + (size_t) (gr - 1) * per_r + m_b + ms_b + i_b + is_b;
                    rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa.ptr)       + swa_slot_off * 512u, hs,             halo_kv_b, async_shm);
                    rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u,  hs + halo_kv_b, halo_sc_b, async_shm);
                }
                if (async_shm && ced_l20 && !rt_.sync(0)) return false;
                if (ced_l20) break;
            } else {
                if (gr < 3) {
                    if (!run_k(ls.kv_append[1])) return false;
                    if (!async_shm && !rt_.sync(0)) return false;
                    uint8_t * hs = shm_u8 + (size_t) gr * halo_tot;
                    rt_.memcpy_d2h(0, hs,             static_cast<uint8_t *>(sb.swa_scratch.ptr)       + swa_slot_off * 512u, halo_kv_b, async_shm);
                    rt_.memcpy_d2h(0, hs + halo_kv_b, static_cast<uint8_t *>(sb.swa_scale_scratch.ptr) + swa_slot_off * 16u,  halo_sc_b, async_shm);
                    if (async_shm && !rt_.sync(0)) return false;
                }
                barrier();
                if (gr > 0) {
                    const uint8_t * hs = shm_u8 + (size_t) (gr - 1) * halo_tot;
                    rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa.ptr)       + swa_slot_off * 512u, hs,             halo_kv_b, async_shm);
                    rt_.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u,  hs + halo_kv_b, halo_sc_b, async_shm);
                }
            }
        }

        // 2b/2c. 2x256 Replicated Attn + mid_x AllGather + EP4/TP4 MoE
        if (!run_k(ls.attn_rep[0])) return false;
        if (n_ci > 1 && !run_k(ls.attn_rep[1])) return false;
        if (!ls.fused_ffn && !run_k(ls.ffn_prep)) return false;
        if (!use_c2c_kv) {
            if (cfg_.async_stream && !rt_.sync(0)) return false;
            barrier();
        }
        if (!fast_ag_run) {
            const size_t slice_b = (size_t) kLocal * h_b;
            for (int s = 0; s < 4; ++s) {
                void * dst = static_cast<uint8_t *>(mb.attn_full.ptr) + (size_t) s * slice_b;
                const void * src = (s == gr) ? mb.tmp_x.ptr : sb.zero_512.ptr;
                if (!rt_.memcpy_d2d(0, dst, src, slice_b, /*async=*/false)) return false;
            }
            barrier();
        }
        if (!run_k(ls.mid_x_ag)) return false;
        if (!run_k(ls.moe_sp4)) return false;
        if (!use_c2c_kv && cfg_.async_stream && !rt_.sync(0)) return false;
    }

    // 3. End-of-chunk SWA halo transfer: pure NeuLink C2C 3->0 on non-last 20L chunks, else Host SHM broadcast
    const int    n_bcast_l = ced_enc_only ? 20 : DSV41_LAYERS;
    const size_t full_swa  = 256u * 512u, full_sc = 256u * 16u, per_l = full_swa + full_sc;
    const size_t carry_off = (size_t) n_bcast_l * per_l;
    const bool   use_c2c_end      = use_c2c_kv && !sp4_is_last && ced_enc_only && (plan.c2c_r3_to_r0.handle != nullptr);
    const bool   use_c2c_last_all = use_c2c_kv && sp4_is_last && (last_gr == 3) && ced_enc_only && (plan.c2c_r3_to_all.handle != nullptr);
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
        if (use_c2c_kv && cfg_.async_stream && !rt_.sync(0)) return false;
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
    // 4. Wave-10 CED Decoder-Only Tail: stage last K rows of L19 output (L20 input) across all 4 ranks via SHM.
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

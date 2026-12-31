// Mega-NVFP4 origin/master Unified 20L CED & Full-40L Mega-Prefill (GGML_AXERA_DSV41_MEGA_PREFILL=1).
//
// Dataflow (2048 tokens/chunk = 2 x 1024-tok Attn [256 local/rank] + 1 x 2048-tok MoE [512 local/rank]):
//   emb_2048 [2048, 5120] -> 5.24 MB H2D -> on-chip sp4_emb_bcast4_512 -> res_a[0..1] (20.97 MB, 0 host 4x copy)
//     -> double-buffered [2] async metadata H2D (cached SWA pages, 1x rt.sync(0) per chunk)
//     -> 1x barrier + clear_neulink_mega_signals(slots 8..17) + 1x barrier
//     -> For layer l in 0..19 (CED=1: 60 launches + 2 L20 publish_kv) OR 0..39 (CED=0: 120 launches):
//        1. attn_mega_prefill(l, step=0, sig=1+2*l+0) -> writes directly into sym moe_x/moe_i32[r, half 0]
//        2. attn_mega_prefill(l, step=1, sig=1+2*l+1) -> writes directly into sym moe_x/moe_i32[r, half 1]
//        3. moe_mega_prefill(l, sig_base=1+2*l)       -> AG2 -> EP4/TP4 MoE -> RS2 into moe_partial[r*512..]
//     -> 0 explicit D2D copies, 0 Host SHM SWA halo broadcast, 100% U32[2] KV descriptors!
#include "dsv41_mega_prefill.h"
#include "dsv41_mega_common.h"
#include "dsv41_internal.h"

namespace axera {

namespace {

const char * mega_prefill_arch_for_layer(int layer, bool has_swa_l0) {
    if (layer == 0) return has_swa_l0 ? "swa_l0" : "swa";
    if (layer == 1) return "swa";
    switch (dsv41_describe_layer(layer).mode) {
        case dsv41_layer_mode::SWA:      return "swa";
        case dsv41_layer_mode::FULL:     return "full";
        case dsv41_layer_mode::REUSE_R2: return "reuse_r2";
        case dsv41_layer_mode::PUBLISH:  return "publish";
        case dsv41_layer_mode::REINDEX:  return "reindex";
        case dsv41_layer_mode::REUSE_R1: return "reuse_r1";
    }
    return "reuse_r1";
}

// Match exchange.py:moe_exchange_stride_elems(512, 5120) -> 5,267,456 B/rank (32B-aligned).
size_t mega_prefill_moe_rank_stride_bytes() {
    const size_t raw_i32 = (static_cast<size_t>(DSV41_MEGA_PF_LOCAL_MOE) * DSV41_HIDDEN) / 2u +
                           2u * static_cast<size_t>(DSV41_MEGA_PF_LOCAL_MOE) * 6u;
    return (((raw_i32 + 15u) / 16u) * 16u) * sizeof(int32_t);
}

void free_mega_prefill_bufs(mc_device_runtime & rt, dsv41_mega_prefill_bufs & pf) {
    if (!pf.allocated) return;
    for (int s = DSV41_MEGA_PF_SUB_STEPS - 1; s >= 0; --s) {
        mc_buffer * sub[] = {
            &pf.blocks[s], &pf.selected[s], &pf.block_counts_r1[s], &pf.comp_write_valid_r1[s],
            &pf.comp_write_slots_r1[s], &pf.extra_topk_lengths_r1[s], &pf.valid_lengths_r1[s], &pf.slots_r1[s],
            &pf.tail_peer[s], &pf.tail_row[s], &pf.comp_write_valid_r2[s], &pf.comp_write_slots_r2[s],
            &pf.csin_r2[s], &pf.ccos_r2[s], &pf.extra_topk_lengths_r2[s], &pf.valid_lengths_r2[s], &pf.slots_r2[s],
            &pf.swa_topk_lengths[s], &pf.swa_page_indices[s], &pf.swa_write_slots[s], &pf.sin12[s], &pf.cos12[s],
            &pf.sin0[s], &pf.cos0[s], &pf.valid[s], &pf.positions[s], &pf.m_comb[1][s], &pf.m_comb[0][s],
            &pf.m_post[1][s], &pf.m_post[0][s], &pf.m_next_pre[1][s], &pf.m_next_pre[0][s], &pf.res_b[s],
        };
        for (mc_buffer * bp : sub) rt.free(*bp);
        pf.res_a[s] = {};
    }
    mc_buffer * shared[] = {
        &pf.carry[2], &pf.carry[1], &pf.carry[0], &pf.iw, &pf.iq, &pf.latent,
        &pf.a_comb, &pf.a_post, &pf.a_next_pre, &pf.prep_res, &pf.emb_in, &pf.res_a_slab,
    };
    for (mc_buffer * bp : shared) rt.free(*bp);
    pf.dev_r2_slot = { -1, -1 }; pf.dev_r2_live = { 0, 0 }; pf.dev_r2_trash = { -1, -1 };
    pf.dev_r1_slot = { -1, -1 }; pf.dev_r1_live = { 0, 0 }; pf.dev_r1_trash = { -1, -1 };
    pf.dev_swa_key = {};
    pf.allocated   = false;
}

void resize_mega_prefill_host_scratch(dsv41_mega_prefill_bufs & pf, bool need_host_res_fallback) {
    const size_t sub = DSV41_MEGA_PF_SUB_ROWS, loc = DSV41_MEGA_PF_LOCAL_ATTN;
    pf.h_emb_local.assign(static_cast<size_t>(DSV41_MEGA_PF_LOCAL_MOE) * DSV41_HIDDEN, 0);
    for (int s = 0; s < DSV41_MEGA_PF_SUB_STEPS; ++s) {
        if (need_host_res_fallback) pf.h_res_local[s].assign(loc * DSV41_HC_STREAMS * DSV41_HIDDEN, 0);
        else pf.h_res_local[s].clear();
        pf.h_positions[s].assign(sub, 0);         pf.h_valid[s].assign(sub, 0u);
        pf.h_cos0[s].assign(sub * 32u, 0.0f);     pf.h_sin0[s].assign(sub * 32u, 0.0f);
        pf.h_cos12[s].assign(sub * 32u, 0.0f);    pf.h_sin12[s].assign(sub * 32u, 0.0f);
        pf.h_swa_write[s].assign(sub, 0);         pf.h_swa_lens[s].assign(sub, 1);
        pf.h_swa_pages_local[s].assign(loc * DSV41_SWA_WINDOW, -1);
        pf.h_slots_r2[s].assign(static_cast<size_t>(pf.slot_cap_r2), 0);
        pf.h_vlen_r2[s].assign(sub, 0);           pf.h_extra_r2[s].assign(sub, 0);
        pf.h_ccos_r2[s].assign((sub / 2u) * 32u, 0.0f); pf.h_csin_r2[s].assign((sub / 2u) * 32u, 0.0f);
        pf.h_cw_slots_r2[s].assign(sub, 0);       pf.h_cw_valid_r2[s].assign(sub, 0u);
        pf.h_slots_r1[s].assign(static_cast<size_t>(pf.slot_cap_r1), 0);
        pf.h_vlen_r1[s].assign(sub, 0);           pf.h_extra_r1[s].assign(sub, 0);
        pf.h_cw_slots_r1[s].assign(sub, 0);       pf.h_cw_valid_r1[s].assign(sub, 0u);
        pf.h_bcnt_r1[s].assign(sub, 1);
    }
}

bool alloc_mega_prefill_bufs(mc_device_runtime & rt, int rank, int slot_cap_r2, int slot_cap_r1,
                             bool has_emb_bcast4, dsv41_mega_prefill_bufs & pf) {
    free_mega_prefill_bufs(rt, pf);
    const size_t loc   = DSV41_MEGA_PF_LOCAL_ATTN, sub = DSV41_MEGA_PF_SUB_ROWS;
    const size_t res_b = loc * DSV41_HC_STREAMS * DSV41_HIDDEN * sizeof(uint16_t);
    const size_t pre_b = loc * DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_b = loc * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t s_i32 = sub * sizeof(int32_t), s_rot = sub * 32u * sizeof(float);

    pf.slot_cap_r2 = slot_cap_r2; pf.slot_cap_r1 = slot_cap_r1;
    pf.res_a_slab  = rt.alloc(rank, static_cast<size_t>(DSV41_MEGA_PF_SUB_STEPS) * res_b);
    pf.emb_in      = has_emb_bcast4 ? rt.alloc(rank, static_cast<size_t>(DSV41_MEGA_PF_LOCAL_MOE) * DSV41_HIDDEN * sizeof(uint16_t)) : mc_buffer{};
    pf.prep_res    = rt.alloc(rank, res_b);  pf.a_next_pre = rt.alloc(rank, pre_b);
    pf.a_post      = rt.alloc(rank, pre_b);  pf.a_comb     = rt.alloc(rank, cmb_b);
    pf.latent      = rt.alloc(rank, loc * 1280u * sizeof(uint16_t));
    pf.iq          = rt.alloc(rank, loc * 32u * 128u * sizeof(uint16_t));
    pf.iw          = rt.alloc(rank, loc * 32u * sizeof(float));
    for (int fi = 0; fi < 3; ++fi) pf.carry[fi] = rt.alloc(rank, DSV41_CARRY_ROW_BYTES);

    for (int s = 0; s < DSV41_MEGA_PF_SUB_STEPS; ++s) {
        if (pf.res_a_slab.ptr) pf.res_a[s] = { rank, static_cast<uint8_t *>(pf.res_a_slab.ptr) + (size_t) s * res_b, res_b };
        pf.res_b[s] = rt.alloc(rank, res_b);
        for (int p = 0; p < 2; ++p) {
            pf.m_next_pre[p][s] = rt.alloc(rank, pre_b);
            pf.m_post[p][s]     = rt.alloc(rank, pre_b);
            pf.m_comb[p][s]     = rt.alloc(rank, cmb_b);
        }
        pf.positions[s]             = rt.alloc(rank, s_i32);  pf.valid[s]                 = rt.alloc(rank, sub);
        pf.cos0[s]                  = rt.alloc(rank, s_rot);  pf.sin0[s]                  = rt.alloc(rank, s_rot);
        pf.cos12[s]                 = rt.alloc(rank, s_rot);  pf.sin12[s]                 = rt.alloc(rank, s_rot);
        pf.swa_write_slots[s]       = rt.alloc(rank, s_i32);  pf.swa_topk_lengths[s]      = rt.alloc(rank, s_i32);
        pf.swa_page_indices[s]      = rt.alloc(rank, sub * DSV41_SWA_WINDOW * sizeof(int32_t));
        pf.slots_r2[s]              = rt.alloc(rank, static_cast<size_t>(slot_cap_r2) * sizeof(int32_t));
        pf.valid_lengths_r2[s]      = rt.alloc(rank, s_i32);  pf.extra_topk_lengths_r2[s] = rt.alloc(rank, s_i32);
        pf.ccos_r2[s]               = rt.alloc(rank, s_rot / 2u); pf.csin_r2[s]           = rt.alloc(rank, s_rot / 2u);
        pf.comp_write_slots_r2[s]   = rt.alloc(rank, s_i32);  pf.comp_write_valid_r2[s]   = rt.alloc(rank, sub);
        pf.tail_row[s]              = rt.alloc(rank, sizeof(int32_t)); pf.tail_peer[s]    = rt.alloc(rank, sizeof(int32_t));
        pf.slots_r1[s]              = rt.alloc(rank, static_cast<size_t>(slot_cap_r1) * sizeof(int32_t));
        pf.valid_lengths_r1[s]      = rt.alloc(rank, s_i32);  pf.extra_topk_lengths_r1[s] = rt.alloc(rank, s_i32);
        pf.comp_write_slots_r1[s]   = rt.alloc(rank, s_i32);  pf.comp_write_valid_r1[s]   = rt.alloc(rank, sub);
        pf.block_counts_r1[s]       = rt.alloc(rank, s_i32);
        pf.selected[s]              = rt.alloc(rank, loc * 512u * sizeof(int32_t));
        pf.blocks[s]                = rt.alloc(rank, loc * 2048u * sizeof(int32_t));
    }
    resize_mega_prefill_host_scratch(pf, /*need_host_res_fallback=*/!has_emb_bcast4);
    pf.allocated = (pf.res_a_slab.ptr != nullptr && (!has_emb_bcast4 || pf.emb_in.ptr != nullptr) &&
                    pf.prep_res.ptr != nullptr && pf.blocks[1].ptr != nullptr && pf.carry[2].ptr != nullptr);
    if (!pf.allocated) free_mega_prefill_bufs(rt, pf);
    return pf.allocated;
}

void bind_mega_pf_csa_io(const dsv41_layer_spec & spec, int layer, int step, const dsv41_mega_prefill_bufs & pf,
                         std::map<std::string, mc_io_tensor> & in_m, std::map<std::string, mc_io_tensor> & out_m) {
    if (spec.ratio == 2) {
        in_m["slots"]              = { pf.slots_r2[step].ptr, pf.slots_r2[step].bytes };
        in_m["valid_lengths"]      = { pf.valid_lengths_r2[step].ptr, pf.valid_lengths_r2[step].bytes };
        in_m["extra_topk_lengths"] = { pf.extra_topk_lengths_r2[step].ptr, pf.extra_topk_lengths_r2[step].bytes };
        in_m["selected"]           = { pf.selected[step].ptr, pf.selected[step].bytes };
        if (spec.mode != dsv41_layer_mode::FULL) return;
        const int fi = (layer == 2) ? 0 : (layer == 8 ? 1 : 2);
        in_m["ccos"]                   = { pf.ccos_r2[step].ptr, pf.ccos_r2[step].bytes };
        in_m["csin"]                   = { pf.csin_r2[step].ptr, pf.csin_r2[step].bytes };
        in_m["compressed_write_slots"] = { pf.comp_write_slots_r2[step].ptr, pf.comp_write_slots_r2[step].bytes };
        in_m["compressed_write_valid"] = { pf.comp_write_valid_r2[step].ptr, pf.comp_write_valid_r2[step].bytes };
        in_m["carry"]  = out_m["carry"]= { pf.carry[fi].ptr, pf.carry[fi].bytes };
        in_m["tail_row"]               = { pf.tail_row[step].ptr, pf.tail_row[step].bytes };
        in_m["tail_peer"]              = { pf.tail_peer[step].ptr, pf.tail_peer[step].bytes };
        in_m["iq"]     = out_m["iq"]   = { pf.iq.ptr, pf.iq.bytes };
        in_m["iw"]     = out_m["iw"]   = { pf.iw.ptr, pf.iw.bytes };
        out_m["selected"]              = { pf.selected[step].ptr, pf.selected[step].bytes };
        return;
    }
    if (spec.ratio != 1) return;
    in_m["slots"]              = { pf.slots_r1[step].ptr, pf.slots_r1[step].bytes };
    in_m["valid_lengths"]      = { pf.valid_lengths_r1[step].ptr, pf.valid_lengths_r1[step].bytes };
    in_m["extra_topk_lengths"] = { pf.extra_topk_lengths_r1[step].ptr, pf.extra_topk_lengths_r1[step].bytes };
    in_m["selected"]           = { pf.selected[step].ptr, pf.selected[step].bytes };
    in_m["blocks"]             = { pf.blocks[step].ptr, pf.blocks[step].bytes };
    if (spec.mode == dsv41_layer_mode::PUBLISH) {
        // Ratio-1 ccos/csin are identical to token cos12/sin12 -> zero redundant CMM & H2D.
        in_m["ccos"]                   = { pf.cos12[step].ptr, pf.cos12[step].bytes };
        in_m["csin"]                   = { pf.sin12[step].ptr, pf.sin12[step].bytes };
        in_m["compressed_write_slots"] = { pf.comp_write_slots_r1[step].ptr, pf.comp_write_slots_r1[step].bytes };
        in_m["compressed_write_valid"] = { pf.comp_write_valid_r1[step].ptr, pf.comp_write_valid_r1[step].bytes };
        in_m["iq"]     = out_m["iq"]   = { pf.iq.ptr, pf.iq.bytes };
        in_m["iw"]     = out_m["iw"]   = { pf.iw.ptr, pf.iw.bytes };
        out_m["selected"]              = { pf.selected[step].ptr, pf.selected[step].bytes };
        out_m["blocks"]                = { pf.blocks[step].ptr, pf.blocks[step].bytes };
    } else if (spec.mode == dsv41_layer_mode::REINDEX) {
        in_m["block_counts"]           = { pf.block_counts_r1[step].ptr, pf.block_counts_r1[step].bytes };
        in_m["iq"]     = out_m["iq"]   = { pf.iq.ptr, pf.iq.bytes };
        in_m["iw"]     = out_m["iw"]   = { pf.iw.ptr, pf.iw.bytes };
        out_m["selected"]              = { pf.selected[step].ptr, pf.selected[step].bytes };
    }
}

bool upload_bytes_async(mc_device_runtime & rt, void * dst, const void * src, size_t nbytes) {
    if (nbytes == 0) return true;
    if (rt.kind() == mc_backend_kind::HOST_SIM) { std::memcpy(dst, src, nbytes); return true; }
    return rt.memcpy_h2d(0, dst, src, nbytes, /*async=*/true);
}

// Upload only the changed slice of slots_r2/r1 on steady-state sequential chunks (<= 4 KiB vs 512 KiB).
bool sync_mega_pf_slots_async(mc_device_runtime & rt, const mc_buffer & dev_buf, std::vector<int32_t> & h_slots,
                              int & dev_slot, int & dev_live, int & dev_trash,
                              int sl, int main_base, int trash_val, int new_live, bool full_scan) {
    new_live = std::clamp(new_live, 0, static_cast<int>(h_slots.size()));
    auto up_slice = [&](size_t off_elems, size_t cnt_elems) -> bool {
        return upload_bytes_async(rt, static_cast<uint8_t *>(dev_buf.ptr) + off_elems * sizeof(int32_t),
                                  h_slots.data() + off_elems, cnt_elems * sizeof(int32_t));
    };
    if (!full_scan) {
        if (dev_slot == -2 && dev_trash == trash_val) return true;
        const size_t n_fill = std::min(h_slots.size(), static_cast<size_t>(512u));
        std::fill(h_slots.begin(), h_slots.begin() + (ptrdiff_t) n_fill, trash_val);
        if (!up_slice(0u, n_fill)) return false;
        dev_slot = -2; dev_live = 0; dev_trash = trash_val;
        return true;
    }
    if (dev_slot != sl || dev_trash != trash_val) {
        std::fill(h_slots.begin(), h_slots.end(), trash_val);
        for (int c = 0; c < new_live; ++c) h_slots[(size_t) c] = main_base + c;
        if (!up_slice(0u, h_slots.size())) return false;
        dev_slot = sl; dev_live = new_live; dev_trash = trash_val;
        return true;
    }
    if (new_live > dev_live) {
        for (int c = dev_live; c < new_live; ++c) h_slots[(size_t) c] = main_base + c;
        if (!up_slice((size_t) dev_live, (size_t) (new_live - dev_live))) return false;
    } else if (new_live < dev_live) {
        std::fill(h_slots.begin() + new_live, h_slots.begin() + dev_live, trash_val);
        if (!up_slice((size_t) new_live, (size_t) (dev_live - new_live))) return false;
    }
    dev_live = new_live;
    return true;
}

bool fill_mega_pf_swa_if_needed(dsv41_mega_prefill_bufs & pf, int step, int gr, int sl,
                                int start_pos, int sub_base, int sub_valid, int swa_base, int swa_trash) {
    const int    pos0   = start_pos + sub_base;
    const bool   all_ge = (pos0 >= DSV41_SWA_WINDOW - 1);
    const int    p0_mod = pos0 & (DSV41_SWA_RING_SLOTS - 1);
    const auto & prev   = pf.dev_swa_key[(size_t) step];
    if (all_ge && prev.all_ge_127 && prev.slot_id == sl && prev.swa_trash == swa_trash &&
        prev.sub_valid == sub_valid && prev.pos0_mod256 == p0_mod) {
        return false;  // steady-state chunks 2..N: 0 CPU fill, 0 H2D!
    }
    auto & sw_w = pf.h_swa_write[(size_t) step];
    auto & sw_l = pf.h_swa_lens[(size_t) step];
    for (int i = 0; i < DSV41_MEGA_PF_SUB_ROWS; ++i) {
        const bool live     = (i < sub_valid);
        const int  pos      = pos0 + i;
        const bool keep_swa = live && (i >= sub_valid - DSV41_SWA_RING_SLOTS);
        sw_w[(size_t) i]    = keep_swa ? (swa_base + (pos & (DSV41_SWA_RING_SLOTS - 1))) : swa_trash;
        sw_l[(size_t) i]    = live ? std::min(DSV41_SWA_WINDOW, pos + 1) : 1;
    }
    int32_t ring_desc[512];
    for (int k = 0; k < 512; ++k) ring_desc[k] = swa_base + ((511 - k) & (DSV41_SWA_RING_SLOTS - 1));
    auto &    pg_loc = pf.h_swa_pages_local[(size_t) step];
    const int row0   = gr * DSV41_MEGA_PF_LOCAL_ATTN;
    for (int lr = 0; lr < DSV41_MEGA_PF_LOCAL_ATTN; ++lr) {
        const int i   = row0 + lr, pos = pos0 + i;
        int32_t * dst = pg_loc.data() + (size_t) lr * DSV41_SWA_WINDOW;
        if (i < sub_valid && pos >= DSV41_SWA_WINDOW - 1) {
            std::memcpy(dst, ring_desc + (255 - (pos & 255)), DSV41_SWA_WINDOW * sizeof(int32_t));
        } else {
            std::fill(dst, dst + DSV41_SWA_WINDOW, -1);
            dst[0] = swa_trash;
            for (int j = 0; i < sub_valid && j < DSV41_SWA_WINDOW && (pos - j) >= 0; ++j) {
                dst[j] = swa_base + ((pos - j) & (DSV41_SWA_RING_SLOTS - 1));
            }
        }
    }
    pf.dev_swa_key[(size_t) step] = { sl, swa_trash, sub_valid, p0_mod, all_ge };
    return true;
}

void fill_mega_pf_subchunk_rows(dsv41_mega_prefill_bufs & pf, int step, int start_pos, int sub_base, int sub_valid,
                                int main_base2, int main_base1, int trash_r2, int trash_r1,
                                bool need_r1_scan, int rope_max_pos,
                                const std::array<std::vector<float>, 3> & rope_cos,
                                const std::array<std::vector<float>, 3> & rope_sin) {
    const int pos0 = start_pos + sub_base;
    for (int i = 0; i < DSV41_MEGA_PF_SUB_ROWS; ++i) {
        const bool live      = (i < sub_valid);
        const int  pos       = pos0 + i;
        const int  p_clamped = std::clamp(pos, 0, rope_max_pos - 1);
        pf.h_positions[step][(size_t) i] = pos;
        pf.h_valid[step][(size_t) i]     = live ? 1u : 0u;
        std::memcpy(pf.h_cos0[step].data()  + (size_t) i * 32u, rope_cos[0].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(pf.h_sin0[step].data()  + (size_t) i * 32u, rope_sin[0].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(pf.h_cos12[step].data() + (size_t) i * 32u, rope_cos[1].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(pf.h_sin12[step].data() + (size_t) i * 32u, rope_sin[1].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        const int  vl2    = live ? ((pos + 1) / 2) : 0;
        const bool end_r2 = live && (((pos + 1) & 1) == 0);
        pf.h_vlen_r2[step][(size_t) i]     = vl2;
        pf.h_extra_r2[step][(size_t) i]    = std::min(512, vl2);
        pf.h_cw_slots_r2[step][(size_t) i] = end_r2 ? (main_base2 + (pos / 2)) : trash_r2;
        pf.h_cw_valid_r2[step][(size_t) i] = end_r2 ? 1u : 0u;
        pf.h_cw_slots_r1[step][(size_t) i] = live ? (main_base1 + pos) : trash_r1;
        pf.h_cw_valid_r1[step][(size_t) i] = live ? 1u : 0u;
        if (need_r1_scan) {
            const int vl1 = live ? (pos + 1) : 0;
            pf.h_vlen_r1[step][(size_t) i]  = vl1;
            pf.h_extra_r1[step][(size_t) i] = std::min(512, vl1);
            pf.h_bcnt_r1[step][(size_t) i]  = std::max(1, std::min(2048, (vl1 + 7) / 8));
        }
        if (((pos + 1) & 1) == 0) {
            const int pair_idx = i / 2, cp = std::clamp(std::max(0, pos - 1), 0, rope_max_pos - 1);
            std::memcpy(pf.h_ccos_r2[step].data() + (size_t) pair_idx * 32u, rope_cos[2].data() + (size_t) cp * 32u, 32u * sizeof(float));
            std::memcpy(pf.h_csin_r2[step].data() + (size_t) pair_idx * 32u, rope_sin[2].data() + (size_t) cp * 32u, 32u * sizeof(float));
        }
    }
}

bool upload_mega_pf_subchunk_async(mc_device_runtime & rt, int step, int gr, dsv41_mega_prefill_bufs & pf,
                                   int sl, int main_base2, int main_base1, int trash_r2, int trash_r1,
                                   int sub_live_r2, int sub_live_r1,
                                   bool swa_dirty, bool need_r1_scan, bool skip_r1_scan_upload) {
    auto up = [&](const mc_buffer & dst, const void * src) { return upload_bytes_async(rt, dst.ptr, src, dst.bytes); };
    const size_t swa_loc_b   = static_cast<size_t>(DSV41_MEGA_PF_LOCAL_ATTN) * DSV41_SWA_WINDOW * sizeof(int32_t);
    const size_t swa_loc_off = static_cast<size_t>(gr) * swa_loc_b;
    const bool   ok_common =
        up(pf.positions[step], pf.h_positions[step].data()) && up(pf.valid[step], pf.h_valid[step].data()) &&
        up(pf.cos0[step], pf.h_cos0[step].data()) && up(pf.sin0[step], pf.h_sin0[step].data()) &&
        up(pf.cos12[step], pf.h_cos12[step].data()) && up(pf.sin12[step], pf.h_sin12[step].data()) &&
        (!swa_dirty || (up(pf.swa_write_slots[step], pf.h_swa_write[step].data()) &&
                        up(pf.swa_topk_lengths[step], pf.h_swa_lens[step].data()) &&
                        upload_bytes_async(rt, static_cast<uint8_t *>(pf.swa_page_indices[step].ptr) + swa_loc_off,
                                           pf.h_swa_pages_local[step].data(), swa_loc_b))) &&
        sync_mega_pf_slots_async(rt, pf.slots_r2[step], pf.h_slots_r2[step],
                                 pf.dev_r2_slot[(size_t) step], pf.dev_r2_live[(size_t) step], pf.dev_r2_trash[(size_t) step],
                                 sl, main_base2, trash_r2, sub_live_r2, /*full_scan=*/true) &&
        up(pf.valid_lengths_r2[step], pf.h_vlen_r2[step].data()) && up(pf.extra_topk_lengths_r2[step], pf.h_extra_r2[step].data()) &&
        up(pf.ccos_r2[step], pf.h_ccos_r2[step].data()) && up(pf.csin_r2[step], pf.h_csin_r2[step].data()) &&
        up(pf.comp_write_slots_r2[step], pf.h_cw_slots_r2[step].data()) && up(pf.comp_write_valid_r2[step], pf.h_cw_valid_r2[step].data()) &&
        up(pf.tail_row[step], &pf.h_tail_row[(size_t) step]) && up(pf.tail_peer[step], &pf.h_tail_peer[(size_t) step]) &&
        up(pf.comp_write_slots_r1[step], pf.h_cw_slots_r1[step].data()) && up(pf.comp_write_valid_r1[step], pf.h_cw_valid_r1[step].data());
    if (!ok_common || skip_r1_scan_upload) return ok_common;
    return sync_mega_pf_slots_async(rt, pf.slots_r1[step], pf.h_slots_r1[step],
                                    pf.dev_r1_slot[(size_t) step], pf.dev_r1_live[(size_t) step], pf.dev_r1_trash[(size_t) step],
                                    sl, main_base1, trash_r1, sub_live_r1, need_r1_scan) &&
           up(pf.valid_lengths_r1[step], pf.h_vlen_r1[step].data()) &&
           up(pf.extra_topk_lengths_r1[step], pf.h_extra_r1[step].data()) &&
           up(pf.block_counts_r1[step], pf.h_bcnt_r1[step].data());
}

bool load_mega_pf_l20_pub_kv(mc_device_runtime & rt, int gr, const std::string & base_dir,
                             const std::map<std::string, std::string> & rmap,
                             const std::map<std::string, dsv41_neulink_patch_meta> & mmap,
                             bool is_sim, dsv41_mega_prefill_state & st) {
    const auto it = rmap.find("mega_prefill_attn_publish_kv");
    if (it == rmap.end()) return true;
    const auto mi = mmap.find(it->first);
    const std::string pt = (mi != mmap.end() && !mi->second.patch_table.empty()) ? mi->second.patch_table : (it->second + ".patch_table.txt");
    std::vector<uint8_t> blob;
    std::string          tbl;
    if (!dsv41_mega_read_template_pair(base_dir, it->second, pt, is_sim, blob, tbl)) return false;
    const int         sites = (mi != mmap.end()) ? mi->second.patch_sites : 0;
    const std::string lbl   = join_path(base_dir, it->second);
    for (int step = 0; step < DSV41_MEGA_PF_SUB_STEPS; ++step) {
        if (!dsv41_mega_instantiate_handle(rt, 0, gr, "mega_prefill_attn_publish_kv_l20_s" + std::to_string(step),
                                           lbl, blob, tbl, sites, static_cast<uint16_t>(1 + 2 * 20 + step),
                                           st.l20_pub_kv_handles[(size_t) step])) return false;
    }
    st.has_l20_pub_kv = true;
    return true;
}

bool bind_mega_prefill_attn_call(mc_device_runtime & rt, const dsv41_persistent_kv_pool & ka,
                                 const dsv41_rank_weights * rw, void * dummy_p, int gr, int layer, int step,
                                 const mc_kernel_handle & kh, dsv41_mega_prefill_bufs & pf, dsv41_kernel_call & out_call) {
    const dsv41_layer_spec spec       = dsv41_describe_layer(layer);
    const int              in_p       = (layer & 1), out_p = 1 - in_p;
    mc_buffer &            res_in     = (in_p == 0) ? pf.res_a[step] : pf.res_b[step];
    mc_buffer &            res_out    = (in_p == 0) ? pf.res_b[step] : pf.res_a[step];
    uint8_t *              moe_rbase  = static_cast<uint8_t *>(rt.shmem_mega_moe_pkt()) + (size_t) gr * mega_prefill_moe_rank_stride_bytes();
    const size_t           x_half_b   = (size_t) DSV41_MEGA_PF_LOCAL_ATTN * DSV41_HIDDEN * sizeof(uint16_t);
    const size_t           id_half_b  = (size_t) DSV41_MEGA_PF_LOCAL_ATTN * 6u * sizeof(int32_t);
    void *                 prev_br    = static_cast<uint8_t *>(rt.shmem_moe_partial()) +
                                        ((size_t) gr * DSV41_MEGA_PF_LOCAL_MOE + (size_t) step * DSV41_MEGA_PF_LOCAL_ATTN) * DSV41_HIDDEN * sizeof(uint16_t);
    std::map<std::string, mc_io_tensor> in_m, out_m;
    dsv41_mega_attach_layer_weights(in_m, rw, layer, /*use_tp4_attn=*/false);
    dsv41_mega_attach_sym_and_kv_io(kh, rt, ka, layer, dummy_p, in_m, out_m);
    auto bind_io = [&](const char * nm, void * ptr, size_t nb) { in_m[nm] = out_m[nm] = { ptr, nb }; };
    in_m["residual"] = { res_in.ptr, res_in.bytes };
    bind_io("residual_out", res_out.ptr, res_out.bytes);
    bind_io("prepared_out", pf.prep_res.ptr, pf.prep_res.bytes);
    bind_io("latent",       pf.latent.ptr, pf.latent.bytes);
    if (layer > 0) {
        in_m["incoming_pre"] = { pf.m_next_pre[in_p][step].ptr, pf.m_next_pre[in_p][step].bytes };
        in_m["prev_branch"]  = { prev_br, x_half_b };
        in_m["prev_post"]    = { pf.m_post[in_p][step].ptr, pf.m_post[in_p][step].bytes };
        in_m["prev_comb"]    = { pf.m_comb[in_p][step].ptr, pf.m_comb[in_p][step].bytes };
    }
    bind_io("a_next_pre", pf.a_next_pre.ptr, pf.a_next_pre.bytes);
    bind_io("a_post",     pf.a_post.ptr, pf.a_post.bytes);
    bind_io("a_comb",     pf.a_comb.ptr, pf.a_comb.bytes);
    bind_io("m_next_pre", pf.m_next_pre[out_p][step].ptr, pf.m_next_pre[out_p][step].bytes);
    bind_io("m_post",     pf.m_post[out_p][step].ptr, pf.m_post[out_p][step].bytes);
    bind_io("m_comb",     pf.m_comb[out_p][step].ptr, pf.m_comb[out_p][step].bytes);
    bind_io("x_out",      moe_rbase + (size_t) step * x_half_b, x_half_b);
    bind_io("ids_out",    moe_rbase + 2u * x_half_b + (size_t) step * id_half_b, id_half_b);
    bind_io("probs_out",  moe_rbase + 2u * x_half_b + 2u * id_half_b + (size_t) step * id_half_b, id_half_b);
    in_m["positions"]        = { pf.positions[step].ptr, pf.positions[step].bytes };
    in_m["valid"]            = { pf.valid[step].ptr, pf.valid[step].bytes };
    in_m["cos"]              = (spec.ratio == 0) ? mc_io_tensor{ pf.cos0[step].ptr, pf.cos0[step].bytes } : mc_io_tensor{ pf.cos12[step].ptr, pf.cos12[step].bytes };
    in_m["sin"]              = (spec.ratio == 0) ? mc_io_tensor{ pf.sin0[step].ptr, pf.sin0[step].bytes } : mc_io_tensor{ pf.sin12[step].ptr, pf.sin12[step].bytes };
    in_m["swa_write_slots"]  = { pf.swa_write_slots[step].ptr, pf.swa_write_slots[step].bytes };
    in_m["swa_page_indices"] = { pf.swa_page_indices[step].ptr, pf.swa_page_indices[step].bytes };
    in_m["swa_topk_lengths"] = { pf.swa_topk_lengths[step].ptr, pf.swa_topk_lengths[step].bytes };
    bind_mega_pf_csa_io(spec, layer, step, pf, in_m, out_m);
    if (dsv41_bind_named_io(kh, in_m, out_m, out_call, 0)) return true;
    if (rt.kind() == mc_backend_kind::AXCL) return false;
    out_call.handle = &kh; out_call.inputs = { { res_in.ptr, res_in.bytes } }; out_call.outputs = { { res_out.ptr, res_out.bytes } };
    return true;
}

bool stage_mega_pf_odd_carry_async(
    mc_device_runtime & rt, const dsv41_persistent_kv_pool & ka, const dsv41_mega_prefill_bufs & pf, int sl, int start_pos,
    const std::vector<std::array<std::array<mc_buffer, 3>, DSV41_MAX_SLOTS>> & slot_carry,
    const std::array<dsv41_slot_carry_state, DSV41_MAX_SLOTS> & carry_state, bool async_stream) {
    if ((start_pos & 1) == 0) return true;
    const auto & st = carry_state[(size_t) sl];
    const int pos = start_pos - 1, off = pos - st.base_pos;
    const bool from_staged = !slot_carry.empty() && st.valid && st.committed_pos != pos && off >= 0 && off < st.n_rows;
    for (int fi = 0; fi < 3; ++fi) {
        const int fl = DSV41_FULL_LAYERS[fi];
        const uint8_t * src = from_staged
            ? static_cast<const uint8_t *>(slot_carry[0][(size_t) sl][(size_t) fi].ptr) + (size_t) off * DSV41_CARRY_ROW_BYTES
            : (ka.layers[fl].carry_pool.ptr ? static_cast<const uint8_t *>(ka.layers[fl].carry_pool.ptr) + (size_t) sl * DSV41_CARRY_ROW_BYTES : nullptr);
        if (src && !rt.memcpy_d2d(0, pf.carry[fi].ptr, src, DSV41_CARRY_ROW_BYTES, async_stream)) return false;
    }
    return true;
}

bool stage_mega_pf_embeddings_async(mc_device_runtime & rt, int gr, int n_valid, const uint16_t * emb_2048_bf16,
                                    const dsv41_kernel_call & emb_bcast4_call, dsv41_mega_prefill_bufs & pf) {
    const size_t h = DSV41_HIDDEN, h_b = h * sizeof(uint16_t), loc = DSV41_MEGA_PF_LOCAL_ATTN, half_b = loc * h_b;
    if (emb_bcast4_call.handle != nullptr) {
        if (emb_2048_bf16 && n_valid == DSV41_MEGA_PF_CHUNK_ROWS) {
            const uint16_t * s0 = emb_2048_bf16 + static_cast<size_t>(gr) * loc * h;
            const uint16_t * s1 = emb_2048_bf16 + static_cast<size_t>(DSV41_MEGA_PF_SUB_ROWS + gr * (int) loc) * h;
            if (!upload_bytes_async(rt, pf.emb_in.ptr, s0, half_b) ||
                !upload_bytes_async(rt, static_cast<uint8_t *>(pf.emb_in.ptr) + half_b, s1, half_b)) return false;
        } else {
            std::fill(pf.h_emb_local.begin(), pf.h_emb_local.end(), 0);
            for (int step = 0; emb_2048_bf16 && step < DSV41_MEGA_PF_SUB_STEPS; ++step) {
                const int rank_base = step * DSV41_MEGA_PF_SUB_ROWS + gr * (int) loc;
                const int cnt       = std::clamp(n_valid - rank_base, 0, (int) loc);
                if (cnt > 0) std::memcpy(pf.h_emb_local.data() + (size_t) step * loc * h, emb_2048_bf16 + (size_t) rank_base * h, (size_t) cnt * h_b);
            }
            if (!upload_bytes_async(rt, pf.emb_in.ptr, pf.h_emb_local.data(), 2u * half_b)) return false;
        }
        return rt.execute_raw(*emb_bcast4_call.handle, emb_bcast4_call.group, emb_bcast4_call.inputs.data(),
                              emb_bcast4_call.inputs.size(), emb_bcast4_call.outputs.data(), emb_bcast4_call.outputs.size(), /*async=*/true);
    }
    for (int step = 0; step < DSV41_MEGA_PF_SUB_STEPS; ++step) {
        auto & h_res = pf.h_res_local[(size_t) step];
        std::fill(h_res.begin(), h_res.end(), 0);
        const int rank_base = step * DSV41_MEGA_PF_SUB_ROWS + gr * (int) loc;
        for (int lr = 0; emb_2048_bf16 && lr < (int) loc && (rank_base + lr) < n_valid; ++lr) {
            const uint16_t * src  = emb_2048_bf16 + (size_t) (rank_base + lr) * h;
            uint16_t *       dst0 = h_res.data() + (size_t) lr * DSV41_HC_STREAMS * h;
            for (int st = 0; st < DSV41_HC_STREAMS; ++st) std::memcpy(dst0 + (size_t) st * h, src, h_b);
        }
        if (!upload_bytes_async(rt, pf.res_a[step].ptr, h_res.data(), pf.res_a[step].bytes)) return false;
    }
    return true;
}

}  // namespace

bool dsv41_rank_engine::load_mega_prefill_kernels() {
    if (!dsv41_mega_prefill_env_enabled() || !rt_.shmem_active() || shard_world() != 4) return true;
    if (cfg_.mega_rank_roles.empty() || cfg_.mega_rank_roles[0].empty()) return true;
    const auto & rmap = cfg_.mega_rank_roles[0];
    const auto & mmap = cfg_.mega_rank_neulink_meta.empty() ? std::map<std::string, dsv41_neulink_patch_meta>{} : cfg_.mega_rank_neulink_meta[0];
    auto has_role = [&](const char * r) { return rmap.find(r) != rmap.end(); };
    if (!has_role("mega_prefill_moe") || !has_role("mega_prefill_attn_swa") ||
        !has_role("mega_prefill_attn_full") || !has_role("mega_prefill_attn_reuse_r2")) return true;

    const bool        has_swa_l0 = has_role("mega_prefill_attn_swa_l0");
    const bool        has_pub    = has_role("mega_prefill_attn_publish");
    const bool        has_40l    = has_pub && has_role("mega_prefill_attn_reindex") && has_role("mega_prefill_attn_reuse_r1");
    const int         n_layers   = has_40l ? DSV41_LAYERS : (has_pub ? 21 : 20);
    const bool        is_sim     = (rt_.kind() == mc_backend_kind::HOST_SIM);
    const std::string base_dir   = !cfg_.mega_dir.empty() ? cfg_.mega_dir : cfg_.dir;
    release_mega_prefill();
    mega_prefill_ = std::make_unique<dsv41_mega_prefill_state>();

    std::map<std::string, std::pair<std::vector<uint8_t>, std::string>> tmpl_cache;
    std::map<std::string, int>                                          sites_cache;
    std::map<std::string, std::string>                                  label_cache;
    auto ensure_tmpl = [&](const std::string & role) -> bool {
        if (tmpl_cache.count(role)) return true;
        const std::string & fn = rmap.at(role);
        const auto          mi = mmap.find(role);
        const std::string   pt = (mi != mmap.end() && !mi->second.patch_table.empty()) ? mi->second.patch_table : (fn + ".patch_table.txt");
        std::vector<uint8_t> blob;
        std::string          tbl;
        if (!dsv41_mega_read_template_pair(base_dir, fn, pt, is_sim, blob, tbl)) return false;
        tmpl_cache[role]  = { std::move(blob), std::move(tbl) };
        sites_cache[role] = (mi != mmap.end()) ? mi->second.patch_sites : 0;
        label_cache[role] = join_path(base_dir, fn);
        return true;
    };
    if (!ensure_tmpl("mega_prefill_moe")) { release_mega_prefill(); return true; }
    auto inst_role = [&](const std::string & role, const std::string & nm, uint16_t sb, mc_kernel_handle & dst) {
        const auto & pr = tmpl_cache.at(role);
        return dsv41_mega_instantiate_handle(rt_, 0, shard_rank(0), nm, label_cache.at(role), pr.first, pr.second, sites_cache.at(role), sb, dst);
    };
    for (int l = 0; l < n_layers; ++l) {
        const std::string arole = std::string("mega_prefill_attn_") + mega_prefill_arch_for_layer(l, has_swa_l0);
        if (!ensure_tmpl(arole)) { release_mega_prefill(); return true; }
        for (int step = 0; step < DSV41_MEGA_PF_SUB_STEPS; ++step) {
            if (!inst_role(arole, arole + "_l" + std::to_string(l) + "_s" + std::to_string(step),
                           static_cast<uint16_t>(1 + 2 * l + step), mega_prefill_->attn_handles[(size_t) l][(size_t) step])) {
                release_mega_prefill(); return true;
            }
        }
        if ((l < 20 || has_40l) &&
            !inst_role("mega_prefill_moe", "mega_prefill_moe_l" + std::to_string(l),
                       static_cast<uint16_t>(1 + 2 * l), mega_prefill_->moe_handles[(size_t) l])) {
            release_mega_prefill(); return true;
        }
    }
    if (!load_mega_pf_l20_pub_kv(rt_, shard_rank(0), base_dir, rmap, mmap, is_sim, *mega_prefill_)) { release_mega_prefill(); return true; }
    const size_t sb_r2 = dsv41_mega_kernel_input_bytes(&mega_prefill_->attn_handles[2][0], "slots");
    const size_t sb_r1 = has_pub ? dsv41_mega_kernel_input_bytes(&mega_prefill_->attn_handles[20][0], "slots") : 0u;
    mega_prefill_->slot_cap_r2     = (sb_r2 >= 4u) ? static_cast<int>(sb_r2 / 4u) : 131072;
    mega_prefill_->slot_cap_r1     = (sb_r1 >= 4u) ? static_cast<int>(sb_r1 / 4u) : 131072;
    mega_prefill_->loaded_20l      = true;      mega_prefill_->has_l20_pub    = has_pub;
    mega_prefill_->loaded_40l      = has_40l;   mega_prefill_->rep_weights_2d = cfg_.mega_rep_weights_2d;
    mega_prefill_->n_layers_loaded = n_layers;
    if (shard_rank(0) == 0) {
        std::fprintf(stderr, "[dsv41-mega] Loaded Mega-Prefill (%dL, ced20=%d, full40=%d, pub_kv=%d, rep2d=%d, cap_r2=%d, cap_r1=%d)\n",
                     n_layers, 1, has_40l ? 1 : 0, mega_prefill_->has_l20_pub_kv ? 1 : 0,
                     mega_prefill_->rep_weights_2d ? 1 : 0, mega_prefill_->slot_cap_r2, mega_prefill_->slot_cap_r1);
    }
    return true;
}

void dsv41_rank_engine::release_mega_prefill() {
    if (!mega_prefill_) return;
    free_mega_prefill_bufs(rt_, mega_prefill_->bufs);
    for (int s = DSV41_MEGA_PF_SUB_STEPS - 1; s >= 0; --s) rt_.unload_kernel(mega_prefill_->l20_pub_kv_handles[(size_t) s]);
    for (int l = DSV41_LAYERS - 1; l >= 0; --l) {
        rt_.unload_kernel(mega_prefill_->moe_handles[(size_t) l]);
        for (int s = DSV41_MEGA_PF_SUB_STEPS - 1; s >= 0; --s) rt_.unload_kernel(mega_prefill_->attn_handles[(size_t) l][(size_t) s]);
    }
    mega_prefill_.reset();
}

bool dsv41_rank_engine::mega_prefill_ready(bool ced_only) const {
    if (mp_active()) return ced_only ? (mp_->caps().mega_prefill_20l_ready != 0) : (mp_->caps().mega_prefill_40l_ready != 0);
    if (!mega_prefill_) return false;
    return ced_only ? mega_prefill_->loaded_20l : mega_prefill_->loaded_40l;
}

int dsv41_rank_engine::mega_prefill_max_pos(bool ced_only) const {
    if (mp_active()) return ced_only ? mp_->caps().mega_prefill_max_pos_ced : mp_->caps().mega_prefill_max_pos_40l;
    if (!mega_prefill_ || !(ced_only ? mega_prefill_->loaded_20l : mega_prefill_->loaded_40l)) return 0;
    const int cap_r2_tok = mega_prefill_->slot_cap_r2 * 2;
    return ced_only ? cap_r2_tok : std::min(cap_r2_tok, mega_prefill_->slot_cap_r1);
}

bool dsv41_rank_engine::mega_prefill_uses_2d_rep_weights() const {
    return mega_prefill_ != nullptr && mega_prefill_->loaded_20l && mega_prefill_->rep_weights_2d;
}

bool dsv41_rank_engine::build_mega_prefill_plan() {
    if (!mega_prefill_ || !mega_prefill_->loaded_20l) return false;
    if (mega_prefill_->plan_ready) return true;
    if (kv_all_.empty() || !kv_all_[0].allocated) return false;

    const mc_kernel_handle * k_eb = (!resolved_.empty()) ? resolved_[0].sp4_emb_bcast4_512 : nullptr;
    auto & pf = mega_prefill_->bufs;
    if (!alloc_mega_prefill_bufs(rt_, 0, mega_prefill_->slot_cap_r2, mega_prefill_->slot_cap_r1, k_eb != nullptr, pf)) return false;
    mega_prefill_->emb_bcast4_call = {};
    if (k_eb) {
        const std::map<std::string, mc_io_tensor> in_eb  = { { "emb_in",       { pf.emb_in.ptr,     pf.emb_in.bytes     } } };
        const std::map<std::string, mc_io_tensor> out_eb = { { "residual_out", { pf.res_a_slab.ptr, pf.res_a_slab.bytes } } };
        if (!dsv41_bind_named_io(*k_eb, in_eb, out_eb, mega_prefill_->emb_bcast4_call, 0)) {
            mega_prefill_->emb_bcast4_call = {};
            resize_mega_prefill_host_scratch(pf, /*need_host_res_fallback=*/true);
        }
    }
    if (!neulink_dummy_io_.empty() && !neulink_dummy_io_[0].ptr) neulink_dummy_io_[0] = rt_.alloc(0, 256u);
    void *                     dummy_p = (!neulink_dummy_io_.empty()) ? neulink_dummy_io_[0].ptr : nullptr;
    const dsv41_rank_weights * rw      = weights_.empty() ? nullptr : &weights_[0];
    const int                  gr      = shard_rank(0);

    for (int l = 0; l < mega_prefill_->n_layers_loaded; ++l) {
        for (int step = 0; step < DSV41_MEGA_PF_SUB_STEPS; ++step) {
            if (!bind_mega_prefill_attn_call(rt_, kv_all_[0], rw, dummy_p, gr, l, step,
                                             mega_prefill_->attn_handles[(size_t) l][(size_t) step], pf,
                                             mega_prefill_->attn_calls[(size_t) l][(size_t) step])) return false;
        }
        const auto & mkh = mega_prefill_->moe_handles[(size_t) l];
        if (!mkh.loaded) continue;
        std::map<std::string, mc_io_tensor> min_m, mout_m;
        dsv41_mega_attach_layer_weights(min_m, rw, l, /*use_tp4_attn=*/false);
        dsv41_mega_attach_sym_and_kv_io(mkh, rt_, kv_all_[0], l, dummy_p, min_m, mout_m);
        auto & mcall = mega_prefill_->moe_calls[(size_t) l];
        if (!dsv41_bind_named_io(mkh, min_m, mout_m, mcall, 0)) {
            if (rt_.kind() == mc_backend_kind::AXCL) return false;
            mcall.handle  = &mkh;
            mcall.inputs  = { { rt_.shmem_mega_moe_pkt(), rt_.shmem_mega_moe_pkt_bytes() } };
            mcall.outputs = { { rt_.shmem_moe_partial(), rt_.shmem_partial_bytes() } };
        }
    }
    for (int step = 0; mega_prefill_->has_l20_pub_kv && step < DSV41_MEGA_PF_SUB_STEPS; ++step) {
        if (!bind_mega_prefill_attn_call(rt_, kv_all_[0], rw, dummy_p, gr, 20, step,
                                         mega_prefill_->l20_pub_kv_handles[(size_t) step], pf,
                                         mega_prefill_->l20_pub_kv_calls[(size_t) step])) return false;
    }
    mega_prefill_->plan_ready = true;
    return true;
}

bool dsv41_rank_engine::eager_prepare_prefill_plans() {
    if (kv_all_.empty() || !kv_all_[0].allocated) return true;
    if (rt_.kind() == mc_backend_kind::AXCL && (weights_.empty() || !weights_[0].loaded)) return true;
    rt_.bind_thread(0);
    ensure_rope_tables(kv_all_[0].context_len + 64);

    if (mega_prefill_ready(/*ced_only=*/true)) {
        if (!build_mega_prefill_plan()) return false;
        auto &       pf       = mega_prefill_->bufs;
        const auto & ka       = kv_all_[0];
        const int    trash_r2 = ka.total_slots * dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, 2);
        const int    trash_r1 = ka.total_slots * dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, 1);
        for (int s = 0; s < DSV41_MEGA_PF_SUB_STEPS; ++s) {
            if (!sync_mega_pf_slots_async(rt_, pf.slots_r2[s], pf.h_slots_r2[s],
                                          pf.dev_r2_slot[(size_t) s], pf.dev_r2_live[(size_t) s], pf.dev_r2_trash[(size_t) s],
                                          0, 0, trash_r2, 0, true)) return false;
            if (mega_prefill_->loaded_40l &&
                !sync_mega_pf_slots_async(rt_, pf.slots_r1[s], pf.h_slots_r1[s],
                                          pf.dev_r1_slot[(size_t) s], pf.dev_r1_live[(size_t) s], pf.dev_r1_trash[(size_t) s],
                                          0, 0, trash_r1, 0, true)) return false;
        }
        if (rt_.kind() != mc_backend_kind::HOST_SIM && !rt_.sync(0)) return false;
        if (shard_rank(0) == 0) {
            std::fprintf(stderr, "[dsv41-mega] Eager prefill plan ready (emb_bcast4=%d, pub_kv=%d)\n",
                         mega_prefill_->emb_bcast4_call.handle ? 1 : 0, mega_prefill_->has_l20_pub_kv ? 1 : 0);
        }
        return true;
    }
    if (sp4_prefill_2048_ready()) {
        if (!build_sp4_2048_exec_plan()) return false;
        if (sp4_prefill_1024_ready() && !build_sp4_1024_exec_plan()) return false;
    }
    return true;
}

bool dsv41_rank_engine::prepare_mega_prefill_chunk(int slot_id, int start_pos, const uint16_t * emb_2048_bf16,
                                                   int n_valid, int context_len, bool ced_enc_only) {
    auto &       pf = mega_prefill_->bufs;
    const auto & ka = kv_all_[0];
    const int    sl = std::clamp(slot_id, 0, ka.total_slots - 1), gr = shard_rank(0);
    ensure_rope_tables(std::max(context_len + 64, start_pos + DSV41_MEGA_PF_CHUNK_ROWS + 64));

    const int swa_base   = sl * DSV41_SWA_RING_SLOTS, swa_trash = ka.total_slots * DSV41_SWA_RING_SLOTS;
    const int cap_r2     = dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, 2);
    const int cap_r1     = dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, 1);
    const int main_base2 = sl * cap_r2, main_base1 = sl * cap_r1;
    const int trash_r2   = ka.total_slots * cap_r2, trash_r1 = ka.total_slots * cap_r1;
    if ((start_pos + n_valid) / 2 > pf.slot_cap_r2) return false;
    if (!ced_enc_only && (start_pos + n_valid) > pf.slot_cap_r1) return false;
    if (!stage_mega_pf_embeddings_async(rt_, gr, n_valid, emb_2048_bf16, mega_prefill_->emb_bcast4_call, pf)) return false;

    const bool skip_r1_scan_upload = ced_enc_only && mega_prefill_->has_l20_pub_kv;
    const bool need_r1_scan        = !ced_enc_only;
    for (int step = 0; step < DSV41_MEGA_PF_SUB_STEPS; ++step) {
        const int  sub_base     = step * DSV41_MEGA_PF_SUB_ROWS;
        const int  sub_valid    = std::clamp(n_valid - sub_base, 0, DSV41_MEGA_PF_SUB_ROWS);
        const int  covered_rows = std::min(n_valid, sub_base + sub_valid);
        const bool swa_dirty    = fill_mega_pf_swa_if_needed(pf, step, gr, sl, start_pos, sub_base, sub_valid, swa_base, swa_trash);
        fill_mega_pf_subchunk_rows(pf, step, start_pos, sub_base, sub_valid, main_base2, main_base1, trash_r2, trash_r1,
                                   need_r1_scan, rope_max_pos_, rope_cos_tbl_, rope_sin_tbl_);
        if (!need_r1_scan && !skip_r1_scan_upload) {
            std::fill(pf.h_vlen_r1[step].begin(), pf.h_vlen_r1[step].end(), 0);
            std::fill(pf.h_extra_r1[step].begin(), pf.h_extra_r1[step].end(), 0);
        }
        const int last_i = std::max(0, sub_valid - 1);
        pf.h_tail_row[(size_t) step]  = last_i % DSV41_MEGA_PF_LOCAL_ATTN;
        pf.h_tail_peer[(size_t) step] = last_i / DSV41_MEGA_PF_LOCAL_ATTN;
        if (!upload_mega_pf_subchunk_async(rt_, step, gr, pf, sl, main_base2, main_base1, trash_r2, trash_r1,
                                           (start_pos + covered_rows) / 2, start_pos + covered_rows,
                                           swa_dirty, need_r1_scan, skip_r1_scan_upload)) return false;
    }
    if (!stage_mega_pf_odd_carry_async(rt_, ka, pf, sl, start_pos, slot_verify_carry_, slot_carry_state_, /*async=*/true)) return false;
    return rt_.kind() == mc_backend_kind::HOST_SIM || rt_.sync(0);
}

bool dsv41_rank_engine::stage_mega_prefill_ced_dec_tail(int gr, int n_valid, int dec_tail_req, uint8_t * shm_u8,
                                                        const std::function<void()> & barrier) {
    const auto & pf = mega_prefill_->bufs;
    const size_t h = static_cast<size_t>(cfg_.hidden), h_b = h * sizeof(uint16_t);
    const int k_tail = std::min(dec_tail_req, std::min(n_valid, 128)), t0 = n_valid - k_tail;
    const size_t res_rb = DSV41_HC_STREAMS * h_b, pre_rb = DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_rb = DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t off_ar = (size_t) k_tail * res_rb, off_pre = off_ar + (size_t) k_tail * h_b;
    const size_t off_pst = off_pre + (size_t) k_tail * pre_rb, off_cmb = off_pst + (size_t) k_tail * pre_rb;
    auto d2h_async = [&](void * dst, const void * src, size_t nb) -> bool {
        if (nb == 0) return true;
        if (rt_.kind() == mc_backend_kind::HOST_SIM) { std::memcpy(dst, src, nb); return true; }
        return rt_.memcpy_d2h(0, dst, src, nb, /*async=*/true);
    };
    bool any_d2h = false;
    for (int half = 0; half < DSV41_MEGA_PF_SUB_STEPS; ++half) {
        const int rank_beg = half * DSV41_MEGA_PF_SUB_ROWS + gr * DSV41_MEGA_PF_LOCAL_ATTN;
        const int seg_beg  = std::max(t0, rank_beg), seg_end = std::min(n_valid, rank_beg + DSV41_MEGA_PF_LOCAL_ATTN);
        if (seg_beg >= seg_end) continue;
        const size_t cnt = static_cast<size_t>(seg_end - seg_beg), lr0 = static_cast<size_t>(seg_beg - rank_beg);
        const size_t d_off = static_cast<size_t>(seg_beg - t0);
        const size_t m_row = static_cast<size_t>(gr) * DSV41_MEGA_PF_LOCAL_MOE + static_cast<size_t>(half) * DSV41_MEGA_PF_LOCAL_ATTN + lr0;
        if (!d2h_async(shm_u8 + d_off * res_rb,           static_cast<uint8_t *>(pf.res_a[half].ptr)         + lr0 * res_rb, cnt * res_rb) ||
            !d2h_async(shm_u8 + off_ar  + d_off * h_b,    static_cast<uint8_t *>(rt_.shmem_moe_partial())    + m_row * h_b,  cnt * h_b) ||
            !d2h_async(shm_u8 + off_pre + d_off * pre_rb, static_cast<uint8_t *>(pf.m_next_pre[0][half].ptr) + lr0 * pre_rb, cnt * pre_rb) ||
            !d2h_async(shm_u8 + off_pst + d_off * pre_rb, static_cast<uint8_t *>(pf.m_post[0][half].ptr)     + lr0 * pre_rb, cnt * pre_rb) ||
            !d2h_async(shm_u8 + off_cmb + d_off * cmb_rb, static_cast<uint8_t *>(pf.m_comb[0][half].ptr)     + lr0 * cmb_rb, cnt * cmb_rb)) return false;
        any_d2h = true;
    }
    if (any_d2h && rt_.kind() != mc_backend_kind::HOST_SIM && !rt_.sync(0)) return false;
    if (barrier) barrier();
    ced_dec_tail_.n_rows = k_tail;
    ced_dec_tail_.residual.resize((size_t) k_tail * DSV41_HC_STREAMS * h);
    ced_dec_tail_.ar_recv.resize((size_t) k_tail * h);
    ced_dec_tail_.pre.resize((size_t) k_tail * DSV41_HC_STREAMS);
    ced_dec_tail_.post.resize((size_t) k_tail * DSV41_HC_STREAMS);
    ced_dec_tail_.comb.resize((size_t) k_tail * DSV41_HC_STREAMS * DSV41_HC_STREAMS);
    std::memcpy(ced_dec_tail_.residual.data(), shm_u8,            (size_t) k_tail * res_rb);
    std::memcpy(ced_dec_tail_.ar_recv.data(),  shm_u8 + off_ar,   (size_t) k_tail * h_b);
    std::memcpy(ced_dec_tail_.pre.data(),      shm_u8 + off_pre,  (size_t) k_tail * pre_rb);
    std::memcpy(ced_dec_tail_.post.data(),     shm_u8 + off_pst,  (size_t) k_tail * pre_rb);
    std::memcpy(ced_dec_tail_.comb.data(),     shm_u8 + off_cmb,  (size_t) k_tail * cmb_rb);
    if (barrier) barrier();
    return true;
}

bool dsv41_rank_engine::run_mega_prefill_2048_mp_worker(int slot_id, int start_pos, uint16_t * shm_emb_2048,
                                                        int context_len, bool ced_enc_only,
                                                        const std::function<void()> & barrier, int sp4_flags) {
    if (!mega_prefill_ready(ced_enc_only) || !build_mega_prefill_plan()) return false;
    const bool sp4_is_last  = (sp4_flags & 2) != 0;
    const int  n_valid_req  = (sp4_flags >> 8) & 0xFFF, dec_tail_req = (sp4_flags >> 20) & 0xFF;
    const int  n_valid      = (n_valid_req > 0 && n_valid_req <= DSV41_MEGA_PF_CHUNK_ROWS) ? n_valid_req : DSV41_MEGA_PF_CHUNK_ROWS;
    const bool has_l20      = mega_prefill_->has_l20_pub_kv || mega_prefill_->has_l20_pub;
    const int  n_run_l      = ced_enc_only ? (has_l20 ? 21 : 20) : DSV41_LAYERS;

    rt_.bind_thread(0);
    if (!prepare_mega_prefill_chunk(slot_id, start_pos, shm_emb_2048, n_valid, context_len, ced_enc_only)) return false;
    if (barrier) barrier();
    if (!rt_.clear_neulink_mega_signals()) return false;
    if (barrier) barrier();

    const int  sl               = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const bool carry_from_step0 = (n_valid <= DSV41_MEGA_PF_SUB_ROWS);
    auto save_carry_fi = [&](int fi) -> bool {
        const int fl = DSV41_FULL_LAYERS[fi];
        if (!kv_all_.empty() && kv_all_[0].layers[fl].carry_pool.ptr) {
            uint8_t * dst_p = static_cast<uint8_t *>(kv_all_[0].layers[fl].carry_pool.ptr) + (size_t) sl * DSV41_CARRY_ROW_BYTES;
            if (!rt_.memcpy_d2d(0, dst_p, mega_prefill_->bufs.carry[fi].ptr, DSV41_CARRY_ROW_BYTES, cfg_.async_stream)) return false;
        }
        return !(sp4_is_last && !slot_verify_carry_.empty()) ||
               rt_.memcpy_d2d(0, slot_verify_carry_[0][(size_t) sl][(size_t) fi].ptr,
                              mega_prefill_->bufs.carry[fi].ptr, DSV41_CARRY_ROW_BYTES, cfg_.async_stream);
    };

    for (int l = 0; l < n_run_l; ++l) {
        const bool is_ced_l20 = (ced_enc_only && l == 20);
        const int  full_fi    = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));
        for (int step = 0; step < DSV41_MEGA_PF_SUB_STEPS; ++step) {
            const auto & ac = (is_ced_l20 && mega_prefill_->has_l20_pub_kv)
                ? mega_prefill_->l20_pub_kv_calls[(size_t) step] : mega_prefill_->attn_calls[(size_t) l][(size_t) step];
            if (!ac.handle || !rt_.execute_raw(*ac.handle, ac.group, ac.inputs.data(), ac.inputs.size(),
                                               ac.outputs.data(), ac.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41-mega] ERROR: Mega-Prefill Attn failed rank=%d L=%d step=%d\n", shard_rank(0), l, step);
                rt_.shmem_dump_signals(shard_rank(0), "mega_pf_attn_fail");
                return false;
            }
            if (carry_from_step0 && step == 0 && full_fi >= 0 && !save_carry_fi(full_fi)) return false;
        }
        if (is_ced_l20) continue;
        const auto & mc = mega_prefill_->moe_calls[(size_t) l];
        if (!mc.handle || !rt_.execute_raw(*mc.handle, mc.group, mc.inputs.data(), mc.inputs.size(),
                                           mc.outputs.data(), mc.outputs.size(), cfg_.async_stream)) {
            std::fprintf(stderr, "[dsv41-mega] ERROR: Mega-Prefill MoE failed rank=%d L=%d\n", shard_rank(0), l);
            rt_.shmem_dump_signals(shard_rank(0), "mega_pf_moe_fail");
            return false;
        }
    }
    if (!rt_.sync(0)) { rt_.shmem_dump_signals(shard_rank(0), "mega_pf_sync_fail"); return false; }
    if (!carry_from_step0) {
        for (int fi = 0; fi < 3; ++fi) { if (!save_carry_fi(fi)) return false; }
        if (cfg_.async_stream && !rt_.sync(0)) return false;
    }
    if (sp4_is_last && ced_enc_only && dec_tail_req > 0) {
        if (!stage_mega_prefill_ced_dec_tail(shard_rank(0), n_valid, dec_tail_req,
                                             reinterpret_cast<uint8_t *>(shm_emb_2048), barrier)) return false;
    }
    const int last_pos = start_pos + n_valid - 1;
    slot_carry_state_[(size_t) sl] = { last_pos, 1, last_pos, true };
    return true;
}

}  // namespace axera

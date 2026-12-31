// Mega-NVFP4 Unified 20L CED & Full-40L Prefill kernel loading, CMM allocation, and plan binding.
//
// Supports T=2048 (2 x 1024 Attn + 1 x 2048 MoE), T=4096 (4 x 1024 Attn + 1 x 4096 MoE v2),
// opt-in T=8192 (8 x 1024 Attn + 1 x 8192 MoE v2), and opt-in T=16384 (16 x 1024 Attn + 1 x 16384 MoE v2)
// sharing the exact same Attn handles with monotonically increasing NeuLink sig_base = 1 + sig_stride*l + step.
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

// Match exchange.py:moe_exchange_stride_elems(local_moe, 5120) (32B-aligned per rank).
// local_moe=512 -> 5,267,456 B; 1024 -> 10,534,912 B; 2048 -> 21,069,824 B; 4096 (T=16384) -> 42,139,648 B.
size_t mega_prefill_moe_rank_stride_bytes(int local_moe) {
    const size_t raw_i32 = (static_cast<size_t>(local_moe) * DSV41_HIDDEN) / 2u +
                           2u * static_cast<size_t>(local_moe) * 6u;
    return (((raw_i32 + 15u) / 16u) * 16u) * sizeof(int32_t);
}

void free_mega_prefill_bufs(mc_device_runtime & rt, dsv41_mega_prefill_bufs & pf) {
    if (!pf.allocated) return;
    for (int s = pf.allocated_steps - 1; s >= 0; --s) {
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
    pf.dev_r2_slot.fill(-1); pf.dev_r2_live.fill(0); pf.dev_r2_trash.fill(-1);
    pf.dev_r1_slot.fill(-1); pf.dev_r1_live.fill(0); pf.dev_r1_trash.fill(-1);
    pf.dev_swa_key     = {};
    pf.allocated_steps = 0;
    pf.allocated       = false;
}

void resize_mega_prefill_host_scratch(dsv41_mega_prefill_bufs & pf, int n_steps, bool need_host_res_fallback) {
    const size_t sub = DSV41_MEGA_PF_SUB_ROWS, loc = DSV41_MEGA_PF_LOCAL_ATTN;
    pf.h_emb_local.assign(static_cast<size_t>(n_steps) * loc * DSV41_HIDDEN, 0);
    for (int s = 0; s < n_steps; ++s) {
        if (need_host_res_fallback) pf.h_res_local[s].assign(loc * DSV41_HC_STREAMS * DSV41_HIDDEN, 0);
        else pf.h_res_local[s].clear();
        pf.h_positions[s].assign(sub, 0);              pf.h_valid[s].assign(sub, 0u);
        pf.h_cos0[s].assign(sub * 32u, 0.0f);          pf.h_sin0[s].assign(sub * 32u, 0.0f);
        pf.h_cos12[s].assign(sub * 32u, 0.0f);         pf.h_sin12[s].assign(sub * 32u, 0.0f);
        pf.h_swa_write[s].assign(sub, 0);              pf.h_swa_lens[s].assign(sub, 1);
        pf.h_swa_pages_local[s].assign(loc * DSV41_SWA_WINDOW, -1);
        pf.h_slots_r2[s].assign(static_cast<size_t>(pf.slot_cap_r2), 0);
        pf.h_vlen_r2[s].assign(sub, 0);                pf.h_extra_r2[s].assign(sub, 0);
        pf.h_ccos_r2[s].assign((sub / 2u) * 32u, 0.0f); pf.h_csin_r2[s].assign((sub / 2u) * 32u, 0.0f);
        pf.h_cw_slots_r2[s].assign(sub, 0);            pf.h_cw_valid_r2[s].assign(sub, 0u);
        pf.h_slots_r1[s].assign(static_cast<size_t>(pf.slot_cap_r1), 0);
        pf.h_vlen_r1[s].assign(sub, 0);                pf.h_extra_r1[s].assign(sub, 0);
        pf.h_cw_slots_r1[s].assign(sub, 0);            pf.h_cw_valid_r1[s].assign(sub, 0u);
        pf.h_bcnt_r1[s].assign(sub, 1);
    }
}

bool alloc_mega_prefill_bufs(mc_device_runtime & rt, int rank, int n_steps, int slot_cap_r2, int slot_cap_r1,
                             bool has_emb_bcast4, dsv41_mega_prefill_bufs & pf) {
    free_mega_prefill_bufs(rt, pf);
    const size_t loc   = DSV41_MEGA_PF_LOCAL_ATTN, sub = DSV41_MEGA_PF_SUB_ROWS;
    const size_t res_b = loc * DSV41_HC_STREAMS * DSV41_HIDDEN * sizeof(uint16_t);
    const size_t pre_b = loc * DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_b = loc * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t s_i32 = sub * sizeof(int32_t), s_rot = sub * 32u * sizeof(float);

    pf.dev_r2_slot.fill(-1); pf.dev_r2_live.fill(0); pf.dev_r2_trash.fill(-1);
    pf.dev_r1_slot.fill(-1); pf.dev_r1_live.fill(0); pf.dev_r1_trash.fill(-1);
    pf.dev_swa_key     = {};
    pf.allocated_steps = n_steps; pf.slot_cap_r2 = slot_cap_r2; pf.slot_cap_r1 = slot_cap_r1;
    pf.res_a_slab      = rt.alloc(rank, static_cast<size_t>(n_steps) * res_b);
    pf.emb_in          = has_emb_bcast4 ? rt.alloc(rank, static_cast<size_t>(n_steps) * loc * DSV41_HIDDEN * sizeof(uint16_t)) : mc_buffer{};
    pf.prep_res        = rt.alloc(rank, res_b);  pf.a_next_pre = rt.alloc(rank, pre_b);
    pf.a_post          = rt.alloc(rank, pre_b);  pf.a_comb     = rt.alloc(rank, cmb_b);
    pf.latent          = rt.alloc(rank, loc * 1280u * sizeof(uint16_t));
    pf.iq              = rt.alloc(rank, loc * 32u * 128u * sizeof(uint16_t));
    pf.iw              = rt.alloc(rank, loc * 32u * sizeof(float));
    for (int fi = 0; fi < 3; ++fi) pf.carry[fi] = rt.alloc(rank, DSV41_CARRY_ROW_BYTES);

    for (int s = 0; s < n_steps; ++s) {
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
    resize_mega_prefill_host_scratch(pf, n_steps, /*need_host_res_fallback=*/!has_emb_bcast4);
    pf.allocated = (pf.res_a_slab.ptr != nullptr && (!has_emb_bcast4 || pf.emb_in.ptr != nullptr) &&
                    pf.prep_res.ptr != nullptr && pf.blocks[n_steps - 1].ptr != nullptr && pf.carry[2].ptr != nullptr);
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

bool load_mega_pf_l20_pub_kv(mc_device_runtime & rt, int gr, int max_steps, int sig_stride, const std::string & base_dir,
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
    for (int step = 0; step < max_steps; ++step) {
        if (!dsv41_mega_instantiate_handle(rt, 0, gr, "mega_prefill_attn_publish_kv_l20_s" + std::to_string(step),
                                           lbl, blob, tbl, sites, static_cast<uint16_t>(1 + sig_stride * 20 + step),
                                           st.l20_pub_kv_handles[(size_t) step])) return false;
    }
    st.has_l20_pub_kv = true;
    return true;
}

bool bind_mega_prefill_attn_call(mc_device_runtime & rt, const dsv41_persistent_kv_pool & ka,
                                 const dsv41_rank_weights * rw, void * dummy_p, int gr, int layer,
                                 int step, int n_steps, const mc_kernel_handle & kh,
                                 dsv41_mega_prefill_bufs & pf, dsv41_kernel_call & out_call) {
    const dsv41_layer_spec spec      = dsv41_describe_layer(layer);
    const int              in_p      = (layer & 1), out_p = 1 - in_p;
    const int              local_moe = n_steps * DSV41_MEGA_PF_LOCAL_ATTN;
    const size_t           n_st_u    = static_cast<size_t>(n_steps);
    mc_buffer &            res_in    = (in_p == 0) ? pf.res_a[step] : pf.res_b[step];
    mc_buffer &            res_out   = (in_p == 0) ? pf.res_b[step] : pf.res_a[step];
    uint8_t *              moe_rbase = static_cast<uint8_t *>(rt.shmem_mega_moe_pkt()) +
                                       (size_t) gr * mega_prefill_moe_rank_stride_bytes(local_moe);
    const size_t           x_half_b  = (size_t) DSV41_MEGA_PF_LOCAL_ATTN * DSV41_HIDDEN * sizeof(uint16_t);
    const size_t           id_half_b = (size_t) DSV41_MEGA_PF_LOCAL_ATTN * 6u * sizeof(int32_t);
    void *                 prev_br   = static_cast<uint8_t *>(rt.shmem_moe_partial()) +
                                       ((size_t) gr * (size_t) local_moe + (size_t) step * DSV41_MEGA_PF_LOCAL_ATTN) * DSV41_HIDDEN * sizeof(uint16_t);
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
    bind_io("ids_out",    moe_rbase + n_st_u * x_half_b + (size_t) step * id_half_b, id_half_b);
    bind_io("probs_out",  moe_rbase + n_st_u * x_half_b + n_st_u * id_half_b + (size_t) step * id_half_b, id_half_b);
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

bool bind_mega_prefill_moe_call(mc_device_runtime & rt, const dsv41_persistent_kv_pool & ka,
                                const dsv41_rank_weights * rw, void * dummy_p, int layer,
                                const mc_kernel_handle & mkh, dsv41_kernel_call & mcall) {
    if (!mkh.loaded) return true;
    std::map<std::string, mc_io_tensor> min_m, mout_m;
    dsv41_mega_attach_layer_weights(min_m, rw, layer, /*use_tp4_attn=*/false);
    dsv41_mega_attach_sym_and_kv_io(mkh, rt, ka, layer, dummy_p, min_m, mout_m);
    if (dsv41_bind_named_io(mkh, min_m, mout_m, mcall, 0)) return true;
    if (rt.kind() == mc_backend_kind::AXCL) return false;
    mcall.handle  = &mkh;
    mcall.inputs  = { { rt.shmem_mega_moe_pkt(), rt.shmem_mega_moe_pkt_bytes() } };
    mcall.outputs = { { rt.shmem_moe_partial(), rt.shmem_moe_partial_bytes() } };
    return true;
}

bool bind_mega_pf_emb_bcast4_calls(const mc_kernel_handle * k_eb, dsv41_mega_prefill_bufs & pf,
                                   int max_steps,
                                   std::array<dsv41_kernel_call, DSV41_MEGA_PF_MAX_BCAST_SLABS> & out_calls) {
    out_calls = {};
    if (!k_eb) return false;
    const size_t emb_slab_b = (size_t) DSV41_MEGA_PF_LOCAL_MOE * DSV41_HIDDEN * sizeof(uint16_t);
    const size_t res_slab_b = (size_t) DSV41_MEGA_PF_LOCAL_MOE * DSV41_HC_STREAMS * DSV41_HIDDEN * sizeof(uint16_t);
    const int    n_slabs    = std::clamp(max_steps / DSV41_MEGA_PF_SUB_STEPS, 1, DSV41_MEGA_PF_MAX_BCAST_SLABS);
    for (int i = 0; i < n_slabs; ++i) {
        const std::map<std::string, mc_io_tensor> in_eb  = {
            { "emb_in",       { static_cast<uint8_t *>(pf.emb_in.ptr)     + (size_t) i * emb_slab_b, emb_slab_b } },
        };
        const std::map<std::string, mc_io_tensor> out_eb = {
            { "residual_out", { static_cast<uint8_t *>(pf.res_a_slab.ptr) + (size_t) i * res_slab_b, res_slab_b } },
        };
        if (!dsv41_bind_named_io(*k_eb, in_eb, out_eb, out_calls[(size_t) i], 0)) {
            out_calls = {};
            return false;
        }
    }
    return true;
}

bool bind_mega_pf_attn_steps(mc_device_runtime & rt, const dsv41_persistent_kv_pool & ka,
                             const dsv41_rank_weights * rw, void * dummy_p, int gr, int layer,
                             int n_steps, const mc_kernel_handle * handles,
                             dsv41_mega_prefill_bufs & pf, dsv41_kernel_call * out_calls) {
    for (int step = 0; step < n_steps; ++step) {
        if (!bind_mega_prefill_attn_call(rt, ka, rw, dummy_p, gr, layer, step, n_steps,
                                         handles[step], pf, out_calls[step])) return false;
    }
    return true;
}

bool instantiate_mega_pf_layers(mc_device_runtime & rt, int gr, int n_layers, bool has_swa_l0, bool has_40l,
                                bool has_moe_4096, bool has_moe_8192, bool has_moe_16384, const std::string & base_dir,
                                const std::map<std::string, std::string> & rmap,
                                const std::map<std::string, dsv41_neulink_patch_meta> & mmap,
                                bool is_sim, dsv41_mega_prefill_state & st) {
    const int max_steps  = has_moe_16384 ? DSV41_MEGA_PF_SUB_STEPS_16384
                         : (has_moe_8192 ? DSV41_MEGA_PF_SUB_STEPS_8192
                         : (has_moe_4096 ? DSV41_MEGA_PF_SUB_STEPS_4096 : DSV41_MEGA_PF_SUB_STEPS));
    const int sig_stride = max_steps;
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
    auto inst_role = [&](const std::string & role, const std::string & nm, uint16_t sb, mc_kernel_handle & dst) {
        const auto & pr = tmpl_cache.at(role);
        return dsv41_mega_instantiate_handle(rt, 0, gr, nm, label_cache.at(role), pr.first, pr.second, sites_cache.at(role), sb, dst);
    };
    if (!ensure_tmpl("mega_prefill_moe")) return false;
    if (has_moe_4096 && !ensure_tmpl("mega_prefill_moe_4096")) return false;
    if (has_moe_8192 && !ensure_tmpl("mega_prefill_moe_8192")) return false;
    if (has_moe_16384 && !ensure_tmpl("mega_prefill_moe_16384")) return false;

    for (int l = 0; l < n_layers; ++l) {
        const std::string arole = std::string("mega_prefill_attn_") + mega_prefill_arch_for_layer(l, has_swa_l0);
        if (!ensure_tmpl(arole)) return false;
        for (int step = 0; step < max_steps; ++step) {
            if (!inst_role(arole, arole + "_l" + std::to_string(l) + "_s" + std::to_string(step),
                           static_cast<uint16_t>(1 + sig_stride * l + step), st.attn_handles[(size_t) l][(size_t) step])) return false;
        }
        if (l >= 20 && !has_40l) continue;
        const uint16_t moe_sb = static_cast<uint16_t>(1 + 2 * l);
        if (!inst_role("mega_prefill_moe", "mega_prefill_moe_l" + std::to_string(l), moe_sb, st.moe_handles[(size_t) l])) return false;
        if (has_moe_4096 &&
            !inst_role("mega_prefill_moe_4096", "mega_prefill_moe_4096_l" + std::to_string(l), moe_sb, st.moe_4096_handles[(size_t) l])) {
            return false;
        }
        if (has_moe_8192 &&
            !inst_role("mega_prefill_moe_8192", "mega_prefill_moe_8192_l" + std::to_string(l), moe_sb, st.moe_8192_handles[(size_t) l])) {
            return false;
        }
        if (has_moe_16384 &&
            !inst_role("mega_prefill_moe_16384", "mega_prefill_moe_16384_l" + std::to_string(l), moe_sb, st.moe_16384_handles[(size_t) l])) {
            return false;
        }
    }
    return load_mega_pf_l20_pub_kv(rt, gr, max_steps, sig_stride, base_dir, rmap, mmap, is_sim, st);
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

    const bool   has_swa_l0       = has_role("mega_prefill_attn_swa_l0");
    const bool   has_pub          = has_role("mega_prefill_attn_publish");
    const bool   has_40l          = has_pub && has_role("mega_prefill_attn_reindex") && has_role("mega_prefill_attn_reuse_r1");
    const bool   t16384_env       = dsv41_mega_prefill_t16384_env_enabled();
    const bool   t8192_env        = dsv41_mega_prefill_t8192_env_enabled();
    const bool   has_moe_4096     = has_role("mega_prefill_moe_4096") && dsv41_mega_prefill_t4096_env_enabled();
    const size_t need_partial_8k  = static_cast<size_t>(DSV41_MEGA_PF_CHUNK_ROWS_8192 + 1) * DSV41_HIDDEN * sizeof(uint16_t);
    const size_t need_pkt_8k      = 4u * mega_prefill_moe_rank_stride_bytes(DSV41_MEGA_PF_LOCAL_MOE_8192);
    const bool   shmem_fits_8192  = (rt_.shmem_moe_partial_bytes() >= need_partial_8k) &&
                                    (rt_.shmem_mega_moe_pkt_bytes() >= need_pkt_8k);
    // T16384=1 automatically enables T=8192 fallback for 8192..16383 remainders when present in manifest.
    const bool   has_moe_8192     = has_role("mega_prefill_moe_8192") && (t8192_env || t16384_env) && shmem_fits_8192;
    const size_t need_partial_16k = static_cast<size_t>(DSV41_MEGA_PF_CHUNK_ROWS_16384 + 1) * DSV41_HIDDEN * sizeof(uint16_t);
    const size_t need_pkt_16k     = 4u * mega_prefill_moe_rank_stride_bytes(DSV41_MEGA_PF_LOCAL_MOE_16384);
    const bool   shmem_fits_16384 = (rt_.shmem_moe_partial_bytes() >= need_partial_16k) &&
                                    (rt_.shmem_mega_moe_pkt_bytes() >= need_pkt_16k);
    const bool   has_moe_16384    = has_role("mega_prefill_moe_16384") && t16384_env && shmem_fits_16384;
    const int    n_layers         = has_40l ? DSV41_LAYERS : (has_pub ? 21 : 20);
    const bool   is_sim           = (rt_.kind() == mc_backend_kind::HOST_SIM);
    const std::string base_dir    = !cfg_.mega_dir.empty() ? cfg_.mega_dir : cfg_.dir;
    release_mega_prefill();
    mega_prefill_ = std::make_unique<dsv41_mega_prefill_state>();

    if (!instantiate_mega_pf_layers(rt_, shard_rank(0), n_layers, has_swa_l0, has_40l,
                                    has_moe_4096, has_moe_8192, has_moe_16384,
                                    base_dir, rmap, mmap, is_sim, *mega_prefill_)) {
        release_mega_prefill();
        return true;
    }
    const size_t sb_r2 = dsv41_mega_kernel_input_bytes(&mega_prefill_->attn_handles[2][0], "slots");
    const size_t sb_r1 = has_pub ? dsv41_mega_kernel_input_bytes(&mega_prefill_->attn_handles[20][0], "slots") : 0u;
    mega_prefill_->slot_cap_r2     = (sb_r2 >= 4u) ? static_cast<int>(sb_r2 / 4u) : 131072;
    mega_prefill_->slot_cap_r1     = (sb_r1 >= 4u) ? static_cast<int>(sb_r1 / 4u) : 131072;
    mega_prefill_->loaded_20l      = true;         mega_prefill_->has_l20_pub    = has_pub;
    mega_prefill_->loaded_40l      = has_40l;      mega_prefill_->has_moe_4096   = has_moe_4096;
    mega_prefill_->has_moe_8192    = has_moe_8192; mega_prefill_->has_moe_16384  = has_moe_16384;
    mega_prefill_->max_sub_steps   = has_moe_16384 ? DSV41_MEGA_PF_SUB_STEPS_16384
                                   : (has_moe_8192 ? DSV41_MEGA_PF_SUB_STEPS_8192
                                   : (has_moe_4096 ? DSV41_MEGA_PF_SUB_STEPS_4096 : DSV41_MEGA_PF_SUB_STEPS));
    mega_prefill_->rep_weights_2d  = cfg_.mega_rep_weights_2d;
    mega_prefill_->n_layers_loaded = n_layers;
    if (shard_rank(0) == 0) {
        std::fprintf(stderr,
                     "[dsv41-mega] Loaded Mega-Prefill (%dL, ced20=%d, full40=%d, t4096=%d, t8192=%d, t16384=%d, "
                     "pub_kv=%d, rep2d=%d, cap_r2=%d, cap_r1=%d)\n",
                     n_layers, 1, has_40l ? 1 : 0, has_moe_4096 ? 1 : 0, has_moe_8192 ? 1 : 0, has_moe_16384 ? 1 : 0,
                     mega_prefill_->has_l20_pub_kv ? 1 : 0, mega_prefill_->rep_weights_2d ? 1 : 0,
                     mega_prefill_->slot_cap_r2, mega_prefill_->slot_cap_r1);
    }
    return true;
}

void dsv41_rank_engine::release_mega_prefill() {
    if (!mega_prefill_) return;
    free_mega_prefill_bufs(rt_, mega_prefill_->bufs);
    for (int s = DSV41_MEGA_PF_MAX_SUB_STEPS - 1; s >= 0; --s) rt_.unload_kernel(mega_prefill_->l20_pub_kv_handles[(size_t) s]);
    for (int l = DSV41_LAYERS - 1; l >= 0; --l) {
        rt_.unload_kernel(mega_prefill_->moe_16384_handles[(size_t) l]);
        rt_.unload_kernel(mega_prefill_->moe_8192_handles[(size_t) l]);
        rt_.unload_kernel(mega_prefill_->moe_4096_handles[(size_t) l]);
        rt_.unload_kernel(mega_prefill_->moe_handles[(size_t) l]);
        for (int s = DSV41_MEGA_PF_MAX_SUB_STEPS - 1; s >= 0; --s) rt_.unload_kernel(mega_prefill_->attn_handles[(size_t) l][(size_t) s]);
    }
    mega_prefill_.reset();
}

bool dsv41_rank_engine::mega_prefill_ready(bool ced_only) const {
    if (mp_active()) return ced_only ? (mp_->caps().mega_prefill_20l_ready != 0) : (mp_->caps().mega_prefill_40l_ready != 0);
    if (!mega_prefill_) return false;
    return ced_only ? mega_prefill_->loaded_20l : mega_prefill_->loaded_40l;
}

bool dsv41_rank_engine::mega_prefill_4096_ready(bool ced_only) const {
    if (mp_active()) return ced_only ? (mp_->caps().mega_prefill_4096_20l_ready != 0) : (mp_->caps().mega_prefill_4096_40l_ready != 0);
    if (!mega_prefill_ || !mega_prefill_->has_moe_4096) return false;
    return ced_only ? mega_prefill_->loaded_20l : mega_prefill_->loaded_40l;
}

bool dsv41_rank_engine::mega_prefill_8192_ready(bool ced_only) const {
    if (mp_active()) return ced_only ? (mp_->caps().mega_prefill_8192_20l_ready != 0) : (mp_->caps().mega_prefill_8192_40l_ready != 0);
    if (!mega_prefill_ || !mega_prefill_->has_moe_8192) return false;
    return ced_only ? mega_prefill_->loaded_20l : mega_prefill_->loaded_40l;
}

bool dsv41_rank_engine::mega_prefill_16384_ready(bool ced_only) const {
    if (mp_active()) return ced_only ? (mp_->caps().mega_prefill_16384_20l_ready != 0) : (mp_->caps().mega_prefill_16384_40l_ready != 0);
    if (!mega_prefill_ || !mega_prefill_->has_moe_16384) return false;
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

    const mc_kernel_handle * k_eb      = (!resolved_.empty()) ? resolved_[0].sp4_emb_bcast4_512 : nullptr;
    const int                max_steps = mega_prefill_->max_sub_steps;
    auto &                   pf        = mega_prefill_->bufs;
    if (!alloc_mega_prefill_bufs(rt_, 0, max_steps, mega_prefill_->slot_cap_r2, mega_prefill_->slot_cap_r1, k_eb != nullptr, pf)) return false;
    if (k_eb && !bind_mega_pf_emb_bcast4_calls(k_eb, pf, max_steps, mega_prefill_->emb_bcast4_calls)) {
        resize_mega_prefill_host_scratch(pf, max_steps, /*need_host_res_fallback=*/true);
    }
    if (!neulink_dummy_io_.empty() && !neulink_dummy_io_[0].ptr) neulink_dummy_io_[0] = rt_.alloc(0, 256u);
    void *                     dummy_p = (!neulink_dummy_io_.empty()) ? neulink_dummy_io_[0].ptr : nullptr;
    const dsv41_rank_weights * rw      = weights_.empty() ? nullptr : &weights_[0];
    const int                  gr      = shard_rank(0);

    for (int l = 0; l < mega_prefill_->n_layers_loaded; ++l) {
        const auto * ah = mega_prefill_->attn_handles[(size_t) l].data();
        if (!bind_mega_pf_attn_steps(rt_, kv_all_[0], rw, dummy_p, gr, l, DSV41_MEGA_PF_SUB_STEPS, ah, pf,
                                     mega_prefill_->attn_calls[(size_t) l].data()) ||
            !bind_mega_prefill_moe_call(rt_, kv_all_[0], rw, dummy_p, l, mega_prefill_->moe_handles[(size_t) l],
                                        mega_prefill_->moe_calls[(size_t) l])) return false;
        if (mega_prefill_->has_moe_4096 &&
            (!bind_mega_pf_attn_steps(rt_, kv_all_[0], rw, dummy_p, gr, l, DSV41_MEGA_PF_SUB_STEPS_4096, ah, pf,
                                      mega_prefill_->attn_4096_calls[(size_t) l].data()) ||
             !bind_mega_prefill_moe_call(rt_, kv_all_[0], rw, dummy_p, l, mega_prefill_->moe_4096_handles[(size_t) l],
                                         mega_prefill_->moe_4096_calls[(size_t) l]))) return false;
        if (mega_prefill_->has_moe_8192 &&
            (!bind_mega_pf_attn_steps(rt_, kv_all_[0], rw, dummy_p, gr, l, DSV41_MEGA_PF_SUB_STEPS_8192, ah, pf,
                                      mega_prefill_->attn_8192_calls[(size_t) l].data()) ||
             !bind_mega_prefill_moe_call(rt_, kv_all_[0], rw, dummy_p, l, mega_prefill_->moe_8192_handles[(size_t) l],
                                         mega_prefill_->moe_8192_calls[(size_t) l]))) return false;
        if (mega_prefill_->has_moe_16384 &&
            (!bind_mega_pf_attn_steps(rt_, kv_all_[0], rw, dummy_p, gr, l, DSV41_MEGA_PF_SUB_STEPS_16384, ah, pf,
                                      mega_prefill_->attn_16384_calls[(size_t) l].data()) ||
             !bind_mega_prefill_moe_call(rt_, kv_all_[0], rw, dummy_p, l, mega_prefill_->moe_16384_handles[(size_t) l],
                                         mega_prefill_->moe_16384_calls[(size_t) l]))) return false;
    }
    if (mega_prefill_->has_l20_pub_kv) {
        const auto * lh = mega_prefill_->l20_pub_kv_handles.data();
        if (!bind_mega_pf_attn_steps(rt_, kv_all_[0], rw, dummy_p, gr, 20, DSV41_MEGA_PF_SUB_STEPS, lh, pf,
                                     mega_prefill_->l20_pub_kv_calls.data())) return false;
        if (mega_prefill_->has_moe_4096 &&
            !bind_mega_pf_attn_steps(rt_, kv_all_[0], rw, dummy_p, gr, 20, DSV41_MEGA_PF_SUB_STEPS_4096, lh, pf,
                                     mega_prefill_->l20_pub_kv_4096_calls.data())) return false;
        if (mega_prefill_->has_moe_8192 &&
            !bind_mega_pf_attn_steps(rt_, kv_all_[0], rw, dummy_p, gr, 20, DSV41_MEGA_PF_SUB_STEPS_8192, lh, pf,
                                     mega_prefill_->l20_pub_kv_8192_calls.data())) return false;
        if (mega_prefill_->has_moe_16384 &&
            !bind_mega_pf_attn_steps(rt_, kv_all_[0], rw, dummy_p, gr, 20, DSV41_MEGA_PF_SUB_STEPS_16384, lh, pf,
                                     mega_prefill_->l20_pub_kv_16384_calls.data())) return false;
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
        for (int s = 0; s < mega_prefill_->max_sub_steps; ++s) {
            if (!dsv41_mega_pf_sync_slots_async(rt_, pf.slots_r2[s], pf.h_slots_r2[s],
                                                pf.dev_r2_slot[(size_t) s], pf.dev_r2_live[(size_t) s], pf.dev_r2_trash[(size_t) s],
                                                0, 0, trash_r2, 0, true)) return false;
            if (mega_prefill_->loaded_40l &&
                !dsv41_mega_pf_sync_slots_async(rt_, pf.slots_r1[s], pf.h_slots_r1[s],
                                                pf.dev_r1_slot[(size_t) s], pf.dev_r1_live[(size_t) s], pf.dev_r1_trash[(size_t) s],
                                                0, 0, trash_r1, 0, true)) return false;
        }
        if (rt_.kind() != mc_backend_kind::HOST_SIM && !rt_.sync(0)) return false;
        if (shard_rank(0) == 0) {
            std::fprintf(stderr, "[dsv41-mega] Eager prefill plan ready (emb_bcast4=%d, pub_kv=%d, t4096=%d, t8192=%d, t16384=%d)\n",
                         mega_prefill_->emb_bcast4_calls[0].handle ? 1 : 0,
                         mega_prefill_->has_l20_pub_kv ? 1 : 0,
                         mega_prefill_->has_moe_4096 ? 1 : 0,
                         mega_prefill_->has_moe_8192 ? 1 : 0,
                         mega_prefill_->has_moe_16384 ? 1 : 0);
        }
        return true;
    }
    if (sp4_prefill_2048_ready()) {
        if (!build_sp4_2048_exec_plan()) return false;
        if (sp4_prefill_1024_ready() && !build_sp4_1024_exec_plan()) return false;
    }
    return true;
}

}  // namespace axera

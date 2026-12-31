// Mega-NVFP4 Multibatch Verify runtime (GGML_AXERA_DSV41_MB_MEGA=1).
//
// Dataflow (B in {2,4,8,16} users x req_rows in {4,8} -> T = B*req_rows, m_req = req_rows/4, m = B*m_req rows/rank):
//   req-major emb [B, req_rows, 5120] (in dsv41_mp_shm->emb_bf16)
//     -> rank r extracts local rows li=0..m-1 via rank_to_req_row(r, li, req_rows) -> CMM res_a [m, 4, 5120]
//     -> 1x barrier + clear_neulink_mega_signals(slots 8..17) + 1x barrier
//     -> 40x async single-kernel layer (L0..L39, sig_base=1+4*L, P-02 event fences, 0 host sync)
//        * L37/L38/L39 prepared_out -> tap_res[0..2] (exact DSpark L37/38/39 attention-input taps)
//        * L2/L8/L14 verify_carry   -> verify_carry_out[0..2] (rank-major [T, 2, 512])
//     -> 1x rt_.sync(0) + batched verify_carry D2D commit into slot_verify_carry_[sl]
//     -> 4-rank SHM gather/unpermute (rank-major -> req-major [T]) into shm->emb_bf16:
//        * T <= 64: single-pass SHM gather (<=10.6 MiB) + 1x lm_head + 1x dspark_main_proj
//        * T >  64 (e.g. B=16 V8 T=128): 2-stage SHM gather (Stage 1: L39 6.3 MiB -> 2x lm_head_t64;
//          Stage 2: 3x taps 15.0 MiB -> 2x dspark_main_proj_t64), zero SHM resize, zero tail kernel recompile.
#include "dsv41_mega_verify.h"
#include "dsv41_internal.h"

namespace axera {

namespace {

int mb_mode_to_idx(int req_rows) {
    for (int i = 0; i < DSV41_MB_MEGA_NUM_MODES; ++i) {
        if (DSV41_MB_MEGA_REQ_MODES[i] == req_rows) return i;
    }
    return -1;
}

int mb_batch_to_idx(int batch_b) {
    for (int i = 0; i < DSV41_MB_MEGA_NUM_BUCKETS; ++i) {
        if (DSV41_MB_MEGA_BATCHES[i] == batch_b) return i;
    }
    return -1;
}

std::string mb_role_suffix(int batch_b, int req_rows) {
    return "_b" + std::to_string(batch_b) + (req_rows == 8 ? "_v8" : "");
}

const char * mega_verify_arch_for_layer(int layer, bool has_swa_l0, bool has_l39_finish) {
    if (layer == 0) return has_swa_l0 ? "swa_l0" : "swa";
    if (layer == 1) return "swa";
    const dsv41_layer_spec spec = dsv41_describe_layer(layer);
    switch (spec.mode) {
        case dsv41_layer_mode::SWA:      return "swa";
        case dsv41_layer_mode::FULL:     return "full";
        case dsv41_layer_mode::REUSE_R2: return "reuse_r2";
        case dsv41_layer_mode::PUBLISH:  return "publish";
        case dsv41_layer_mode::REINDEX:  return "reindex";
        case dsv41_layer_mode::REUSE_R1: return (layer == 39 && has_l39_finish) ? "reuse_r1_finish" : "reuse_r1";
    }
    return "reuse_r1";
}

bool kernel_has_output(const mc_kernel_handle & kh, const char * name) {
    for (const auto & on : kh.output_names) {
        if (on == name) return true;
    }
    return false;
}

void free_mb_bucket_bufs(mc_device_runtime & rt, dsv41_mb_mega_bucket_bufs & mb) {
    if (!mb.allocated) return;
    mc_buffer * all[] = {
        &mb.blocks, &mb.selected_slots, &mb.selected,
        &mb.block_counts_r1, &mb.csin_r1, &mb.ccos_r1, &mb.extra_topk_lengths_r1, &mb.valid_lengths_r1, &mb.slots_r1,
        &mb.verify_carry_out[2], &mb.verify_carry_out[1], &mb.verify_carry_out[0],
        &mb.carry_in[2], &mb.carry_in[1], &mb.carry_in[0],
        &mb.pair_indices, &mb.csin_r2, &mb.ccos_r2, &mb.extra_topk_lengths_r2, &mb.valid_lengths_r2, &mb.slots_r2,
        &mb.swa_out_cache_loc, &mb.swa_topk_lengths, &mb.swa_page_indices,
        &mb.sin12, &mb.cos12, &mb.sin0, &mb.cos0, &mb.valid, &mb.positions,
        &mb.m_comb[1], &mb.m_comb[0], &mb.m_post[1], &mb.m_post[0], &mb.m_next_pre[1], &mb.m_next_pre[0],
        &mb.a_comb, &mb.a_post, &mb.a_next_pre,
        &mb.tap_res[2], &mb.tap_res[1], &mb.tap_res[0],
        &mb.finish_res, &mb.prep_res, &mb.res_b, &mb.res_a,
    };
    for (mc_buffer * bp : all) rt.free(*bp);
    mb.allocated = false;
}

void resize_mb_host_scratch(dsv41_mb_mega_bucket_bufs & mb) {
    const size_t B  = static_cast<size_t>(mb.batch_b);
    const size_t T  = static_cast<size_t>(mb.total_rows);
    const size_t m  = static_cast<size_t>(mb.local_m);
    const size_t pc = static_cast<size_t>(mb.pair_count);
    const size_t s2 = static_cast<size_t>(mb.slot_cap_r2);
    const size_t s1 = static_cast<size_t>(mb.slot_cap_r1);

    mb.h_res_local.assign(m * DSV41_HC_STREAMS * DSV41_HIDDEN, 0);
    mb.h_positions.assign(T, 0);          mb.h_valid.assign(T, 0u);
    mb.h_cos0.assign(T * 32u, 0.0f);      mb.h_sin0.assign(T * 32u, 0.0f);
    mb.h_cos12.assign(T * 32u, 0.0f);     mb.h_sin12.assign(T * 32u, 0.0f);
    mb.h_swa_pages.assign(T * DSV41_SWA_WINDOW, -1);
    mb.h_swa_lens.assign(T, 1);           mb.h_swa_out.assign(T, 0);
    mb.h_slots_r2.assign(B * s2, 0);      mb.h_vlen_r2.assign(T, 0);   mb.h_extra_r2.assign(T, 0);
    mb.h_ccos_r2.assign(B * pc * 32u, 0.0f);
    mb.h_csin_r2.assign(B * pc * 32u, 0.0f);
    mb.h_pair_idx.assign(B * pc * 2u, 0);
    mb.h_slots_r1.assign(B * s1, 0);      mb.h_vlen_r1.assign(T, 0);   mb.h_extra_r1.assign(T, 0);
    mb.h_ccos_r1.assign(T * 32u, 0.0f);   mb.h_csin_r1.assign(T * 32u, 0.0f); mb.h_bcnt_r1.assign(T, 0);
    mb.h_local_l39_res.assign(m * DSV41_HC_STREAMS * DSV41_HIDDEN, 0);
    mb.h_local_l39_br.assign(m * DSV41_HIDDEN, 0);
    mb.h_local_l39_pre.assign(m * DSV41_HC_STREAMS, 0.0f);
    mb.h_local_l39_post.assign(m * DSV41_HC_STREAMS, 0.0f);
    mb.h_local_l39_comb.assign(m * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
    mb.h_local_taps.assign(3u * m * DSV41_HC_STREAMS * DSV41_HIDDEN, 0);
    mb.h_req_cos0.assign(T * 32u, 0.0f);  mb.h_req_sin0.assign(T * 32u, 0.0f);
}

bool alloc_mb_bucket_bufs(mc_device_runtime & rt, int rank, int batch_b, int req_rows,
                          int slot_cap_r2, int slot_cap_r1, dsv41_mb_mega_bucket_bufs & mb) {
    free_mb_bucket_bufs(rt, mb);
    const int    m_req      = req_rows / 4;
    const int    pair_count = req_rows / 2;
    const int    T          = batch_b * req_rows;
    const int    m          = batch_b * m_req;
    const size_t h_bytes    = static_cast<size_t>(DSV41_HIDDEN) * sizeof(uint16_t);
    const size_t m_res_b    = static_cast<size_t>(m) * DSV41_HC_STREAMS * h_bytes;
    const size_t m_pre_b    = static_cast<size_t>(m) * DSV41_HC_STREAMS * sizeof(float);
    const size_t m_comb_b   = static_cast<size_t>(m) * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t t_i32_b    = static_cast<size_t>(T) * sizeof(int32_t);
    const size_t t_rot_b    = static_cast<size_t>(T) * 32u * sizeof(float);
    const size_t b_pair_rot = static_cast<size_t>(batch_b) * static_cast<size_t>(pair_count) * 32u * sizeof(float);

    mb.batch_b     = batch_b;
    mb.req_rows    = req_rows;
    mb.m_req       = m_req;
    mb.pair_count  = pair_count;
    mb.total_rows  = T;
    mb.local_m     = m;
    mb.slot_cap_r2 = slot_cap_r2;
    mb.slot_cap_r1 = slot_cap_r1;

    mb.res_a = rt.alloc(rank, m_res_b);      mb.res_b = rt.alloc(rank, m_res_b);
    mb.prep_res = rt.alloc(rank, m_res_b);   mb.finish_res = rt.alloc(rank, m_res_b);
    for (int i = 0; i < 3; ++i) mb.tap_res[i] = rt.alloc(rank, m_res_b);
    mb.a_next_pre = rt.alloc(rank, m_pre_b); mb.a_post = rt.alloc(rank, m_pre_b); mb.a_comb = rt.alloc(rank, m_comb_b);
    for (int i = 0; i < 2; ++i) {
        mb.m_next_pre[i] = rt.alloc(rank, m_pre_b);
        mb.m_post[i]     = rt.alloc(rank, m_pre_b);
        mb.m_comb[i]     = rt.alloc(rank, m_comb_b);
    }

    mb.positions = rt.alloc(rank, t_i32_b);  mb.valid = rt.alloc(rank, static_cast<size_t>(T));
    mb.cos0 = rt.alloc(rank, t_rot_b);       mb.sin0 = rt.alloc(rank, t_rot_b);
    mb.cos12 = rt.alloc(rank, t_rot_b);      mb.sin12 = rt.alloc(rank, t_rot_b);
    mb.swa_page_indices = rt.alloc(rank, static_cast<size_t>(T) * DSV41_SWA_WINDOW * sizeof(int32_t));
    mb.swa_topk_lengths = rt.alloc(rank, t_i32_b); mb.swa_out_cache_loc = rt.alloc(rank, t_i32_b);
    mb.slots_r2 = rt.alloc(rank, static_cast<size_t>(batch_b) * static_cast<size_t>(slot_cap_r2) * sizeof(int32_t));
    mb.valid_lengths_r2 = rt.alloc(rank, t_i32_b); mb.extra_topk_lengths_r2 = rt.alloc(rank, t_i32_b);
    mb.ccos_r2 = rt.alloc(rank, b_pair_rot);       mb.csin_r2 = rt.alloc(rank, b_pair_rot);
    mb.pair_indices = rt.alloc(rank, static_cast<size_t>(batch_b) * static_cast<size_t>(pair_count) * 2u * sizeof(int32_t));
    for (int fi = 0; fi < 3; ++fi) {
        mb.carry_in[fi]         = rt.alloc(rank, static_cast<size_t>(batch_b) * DSV41_CARRY_ROW_BYTES);
        mb.verify_carry_out[fi] = rt.alloc(rank, static_cast<size_t>(T) * DSV41_CARRY_ROW_BYTES);
    }
    mb.slots_r1 = rt.alloc(rank, static_cast<size_t>(batch_b) * static_cast<size_t>(slot_cap_r1) * sizeof(int32_t));
    mb.valid_lengths_r1 = rt.alloc(rank, t_i32_b); mb.extra_topk_lengths_r1 = rt.alloc(rank, t_i32_b);
    mb.ccos_r1 = rt.alloc(rank, t_rot_b);          mb.csin_r1 = rt.alloc(rank, t_rot_b);
    mb.block_counts_r1 = rt.alloc(rank, t_i32_b);
    mb.selected = rt.alloc(rank, static_cast<size_t>(T) * 512u * sizeof(int32_t));
    mb.selected_slots = rt.alloc(rank, static_cast<size_t>(T) * 512u * sizeof(int32_t));
    mb.blocks = rt.alloc(rank, static_cast<size_t>(T) * 2048u * sizeof(int32_t));

    resize_mb_host_scratch(mb);
    mb.allocated = (mb.res_a.ptr != nullptr && mb.blocks.ptr != nullptr && mb.verify_carry_out[2].ptr != nullptr);
    if (!mb.allocated) free_mb_bucket_bufs(rt, mb);
    return mb.allocated;
}

void bind_mb_layer_csa_io(const dsv41_layer_spec & spec, int layer, const dsv41_mb_mega_bucket_bufs & mb,
                          std::map<std::string, mc_io_tensor> & in_m, std::map<std::string, mc_io_tensor> & out_m) {
    if (spec.ratio == 2) {
        in_m["slots"]              = { mb.slots_r2.ptr, mb.slots_r2.bytes };
        in_m["valid_lengths"]      = { mb.valid_lengths_r2.ptr, mb.valid_lengths_r2.bytes };
        in_m["extra_topk_lengths"] = { mb.extra_topk_lengths_r2.ptr, mb.extra_topk_lengths_r2.bytes };
        in_m["selected"]           = { mb.selected.ptr, mb.selected.bytes };
        in_m["selected_slots"]     = { mb.selected_slots.ptr, mb.selected_slots.bytes };
        if (spec.mode != dsv41_layer_mode::FULL) return;
        const int fi = (layer == 2) ? 0 : (layer == 8 ? 1 : 2);
        in_m["ccos"]            = { mb.ccos_r2.ptr, mb.ccos_r2.bytes };
        in_m["csin"]            = { mb.csin_r2.ptr, mb.csin_r2.bytes };
        in_m["pair_indices"]    = { mb.pair_indices.ptr, mb.pair_indices.bytes };
        in_m["carry"]           = { mb.carry_in[fi].ptr, mb.carry_in[fi].bytes };
        in_m["verify_carry"]    = { mb.verify_carry_out[fi].ptr, mb.verify_carry_out[fi].bytes };
        out_m["verify_carry"]   = { mb.verify_carry_out[fi].ptr, mb.verify_carry_out[fi].bytes };
        out_m["selected"]       = { mb.selected.ptr, mb.selected.bytes };
        out_m["selected_slots"] = { mb.selected_slots.ptr, mb.selected_slots.bytes };
        return;
    }
    if (spec.ratio != 1) return;
    in_m["slots"]              = { mb.slots_r1.ptr, mb.slots_r1.bytes };
    in_m["valid_lengths"]      = { mb.valid_lengths_r1.ptr, mb.valid_lengths_r1.bytes };
    in_m["extra_topk_lengths"] = { mb.extra_topk_lengths_r1.ptr, mb.extra_topk_lengths_r1.bytes };
    in_m["selected"]           = { mb.selected.ptr, mb.selected.bytes };
    in_m["selected_slots"]     = { mb.selected_slots.ptr, mb.selected_slots.bytes };
    in_m["blocks"]             = { mb.blocks.ptr, mb.blocks.bytes };
    if (spec.mode == dsv41_layer_mode::PUBLISH) {
        in_m["ccos"]            = { mb.ccos_r1.ptr, mb.ccos_r1.bytes };
        in_m["csin"]            = { mb.csin_r1.ptr, mb.csin_r1.bytes };
        out_m["selected"]       = { mb.selected.ptr, mb.selected.bytes };
        out_m["selected_slots"] = { mb.selected_slots.ptr, mb.selected_slots.bytes };
        out_m["blocks"]         = { mb.blocks.ptr, mb.blocks.bytes };
    } else if (spec.mode == dsv41_layer_mode::REINDEX) {
        in_m["block_counts"]    = { mb.block_counts_r1.ptr, mb.block_counts_r1.bytes };
        out_m["selected"]       = { mb.selected.ptr, mb.selected.bytes };
        out_m["selected_slots"] = { mb.selected_slots.ptr, mb.selected_slots.bytes };
    }
}

bool upload_mb_meta_bufs(mc_device_runtime & rt, const dsv41_mb_mega_bucket_bufs & mb) {
    auto up = [&](const mc_buffer & dst, const void * src) -> bool {
        if (rt.kind() == mc_backend_kind::HOST_SIM) {
            std::memcpy(dst.ptr, src, dst.bytes);
            return true;
        }
        return rt.memcpy_h2d(0, dst.ptr, src, dst.bytes, /*async=*/true);
    };
    const bool ok =
        up(mb.res_a, mb.h_res_local.data()) &&
        up(mb.positions, mb.h_positions.data()) && up(mb.valid, mb.h_valid.data()) &&
        up(mb.cos0, mb.h_cos0.data()) && up(mb.sin0, mb.h_sin0.data()) &&
        up(mb.cos12, mb.h_cos12.data()) && up(mb.sin12, mb.h_sin12.data()) &&
        up(mb.swa_page_indices, mb.h_swa_pages.data()) &&
        up(mb.swa_topk_lengths, mb.h_swa_lens.data()) && up(mb.swa_out_cache_loc, mb.h_swa_out.data()) &&
        up(mb.slots_r2, mb.h_slots_r2.data()) &&
        up(mb.valid_lengths_r2, mb.h_vlen_r2.data()) && up(mb.extra_topk_lengths_r2, mb.h_extra_r2.data()) &&
        up(mb.ccos_r2, mb.h_ccos_r2.data()) && up(mb.csin_r2, mb.h_csin_r2.data()) &&
        up(mb.pair_indices, mb.h_pair_idx.data()) &&
        up(mb.slots_r1, mb.h_slots_r1.data()) &&
        up(mb.valid_lengths_r1, mb.h_vlen_r1.data()) && up(mb.extra_topk_lengths_r1, mb.h_extra_r1.data()) &&
        up(mb.ccos_r1, mb.h_ccos_r1.data()) && up(mb.csin_r1, mb.h_csin_r1.data()) &&
        up(mb.block_counts_r1, mb.h_bcnt_r1.data());
    return ok && (rt.kind() == mc_backend_kind::HOST_SIM || rt.sync(0));
}

void fill_mb_verify_user_rows(dsv41_mb_mega_bucket_bufs & mb, int b, bool user_active, int sl,
                              int start_pos, int n_valid, int swa_trash, int rope_max_pos,
                              const std::array<std::vector<float>, 3> & rope_cos,
                              const std::array<std::vector<float>, 3> & rope_sin) {
    const int B        = mb.batch_b;
    const int req_rows = mb.req_rows;
    const int pc       = mb.pair_count;
    const int swa_base = sl * DSV41_SWA_RING_SLOTS;
    const int base_pos = user_active ? start_pos : 2;
    std::array<int32_t, 4> pair_rpos{};
    const int n_pairs = dsv41_mb_fill_user_pair_indices(
        base_pos, req_rows, mb.h_pair_idx.data() + (size_t) b * (size_t) pc * 2u, pair_rpos.data());
    for (int k = 0; k < n_pairs; ++k) {
        const int cp = std::clamp(pair_rpos[(size_t) k], 0, rope_max_pos - 1);
        std::memcpy(mb.h_ccos_r2.data() + ((size_t) b * (size_t) pc + (size_t) k) * 32u,
                    rope_cos[2].data() + (size_t) cp * 32u, 32u * sizeof(float));
        std::memcpy(mb.h_csin_r2.data() + ((size_t) b * (size_t) pc + (size_t) k) * 32u,
                    rope_sin[2].data() + (size_t) cp * 32u, 32u * sizeof(float));
    }
    for (int s = 0; s < req_rows; ++s) {
        const bool row_live  = user_active && (s < n_valid);
        // Inactive users use pos=2+s so first_pos//2 >= 1 (avoids 0-trip ax.dsl.range in L2/L8/L14/L20).
        const int  pos       = user_active ? (start_pos + s) : (2 + s);
        const int  rr        = dsv41_mb_req_to_rank_row(b, s, B, req_rows);
        const int  req_row   = b * req_rows + s;
        const int  p_clamped = std::clamp(pos, 0, rope_max_pos - 1);

        mb.h_positions[(size_t) rr] = pos;
        mb.h_valid[(size_t) rr]     = row_live ? 1u : 0u;
        std::memcpy(mb.h_cos0.data()     + (size_t) rr * 32u,      rope_cos[0].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(mb.h_sin0.data()     + (size_t) rr * 32u,      rope_sin[0].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(mb.h_cos12.data()    + (size_t) rr * 32u,      rope_cos[1].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(mb.h_sin12.data()    + (size_t) rr * 32u,      rope_sin[1].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(mb.h_ccos_r1.data()  + (size_t) rr * 32u,      rope_cos[1].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(mb.h_csin_r1.data()  + (size_t) rr * 32u,      rope_sin[1].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(mb.h_req_cos0.data() + (size_t) req_row * 32u, rope_cos[0].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));
        std::memcpy(mb.h_req_sin0.data() + (size_t) req_row * 32u, rope_sin[0].data() + (size_t) p_clamped * 32u, 32u * sizeof(float));

        mb.h_swa_out[(size_t) rr]  = row_live ? (swa_base + (pos % DSV41_SWA_RING_SLOTS)) : swa_trash;
        mb.h_swa_lens[(size_t) rr] = row_live ? std::min(DSV41_SWA_WINDOW, pos + 1) : 1;
        int32_t * swa_pg           = mb.h_swa_pages.data() + (size_t) rr * DSV41_SWA_WINDOW;
        swa_pg[0]                  = swa_trash;
        for (int j = 0; row_live && j < DSV41_SWA_WINDOW && (pos - j) >= 0; ++j) {
            swa_pg[j] = swa_base + ((pos - j) % DSV41_SWA_RING_SLOTS);
        }

        const int vl2              = row_live ? ((pos + 1) / 2) : 0;
        const int vl1              = row_live ? (pos + 1) : 0;
        // Clamp valid_lengths & block_counts >= 1 so L2/L8/L14/L20/L24+ ax.dsl.range never hits 0-trip;
        // extra_topk_lengths stays 0 on inactive rows so main attention stays 100% masked out.
        const int vl2_safe         = std::max(1, vl2);
        const int vl1_safe         = std::max(1, vl1);
        mb.h_vlen_r2[(size_t) rr]  = vl2_safe;
        mb.h_extra_r2[(size_t) rr] = row_live ? std::min(512, vl2) : 0;
        mb.h_vlen_r1[(size_t) rr]  = vl1_safe;
        mb.h_extra_r1[(size_t) rr] = row_live ? std::min(512, vl1) : 0;
        mb.h_bcnt_r1[(size_t) rr]  = std::max(1, std::min(2048, (vl1_safe + 7) / 8));
    }
}

using slot_carry_vec_t = std::vector<std::array<std::array<mc_buffer, 3>, DSV41_MAX_SLOTS>>;

bool stage_mb_verify_odd_carry(mc_device_runtime & rt, const dsv41_persistent_kv_pool & ka,
                               const dsv41_mb_mega_bucket_bufs & mb, const std::vector<dsv41_batched_seq_item> & items,
                               const slot_carry_vec_t & slot_carry,
                               std::array<dsv41_slot_carry_state, DSV41_MAX_SLOTS> & carry_state, bool async_stream) {
    if (slot_carry.empty()) return true;
    bool any_d2d = false;
    for (int b = 0; b < (int) items.size() && b < mb.batch_b; ++b) {
        if (items[(size_t) b].active_rows <= 0 || (items[(size_t) b].start_pos & 1) == 0) continue;
        const int  sl          = std::clamp(items[(size_t) b].slot_id, 0, DSV41_MAX_SLOTS - 1);
        auto &     st          = carry_state[(size_t) sl];
        const int  pos         = items[(size_t) b].start_pos - 1;
        const int  off         = pos - st.base_pos;
        const bool from_staged = st.valid && st.committed_pos != pos && off >= 0 && off < st.n_rows;
        for (int fi = 0; fi < 3; ++fi) {
            const int       fl  = DSV41_FULL_LAYERS[fi];
            const uint8_t * src = from_staged
                ? static_cast<const uint8_t *>(slot_carry[0][(size_t) sl][(size_t) fi].ptr) + (size_t) off * DSV41_CARRY_ROW_BYTES
                : static_cast<const uint8_t *>(ka.layers[fl].carry_pool.ptr) + (size_t) sl * DSV41_CARRY_ROW_BYTES;
            uint8_t * dst_in = static_cast<uint8_t *>(mb.carry_in[fi].ptr) + (size_t) b * DSV41_CARRY_ROW_BYTES;
            if (!rt.memcpy_d2d(0, dst_in, src, DSV41_CARRY_ROW_BYTES, async_stream)) return false;
            if (from_staged && ka.layers[fl].carry_pool.ptr) {
                uint8_t * dst_p = static_cast<uint8_t *>(ka.layers[fl].carry_pool.ptr) + (size_t) sl * DSV41_CARRY_ROW_BYTES;
                if (!rt.memcpy_d2d(0, dst_p, src, DSV41_CARRY_ROW_BYTES, async_stream)) return false;
            }
            any_d2d = true;
        }
        if (from_staged) st.committed_pos = pos;
    }
    return (!any_d2d || !async_stream) ? true : rt.sync(0);
}

bool commit_mb_verify_carry(mc_device_runtime & rt, const dsv41_mb_mega_bucket_bufs & mb,
                            const std::vector<dsv41_batched_seq_item> & items, const slot_carry_vec_t & slot_carry,
                            std::array<dsv41_slot_carry_state, DSV41_MAX_SLOTS> & carry_state, bool async_stream) {
    if (slot_carry.empty()) return true;
    bool any_copy = false;
    for (int b = 0; b < (int) items.size() && b < mb.batch_b; ++b) {
        const int n_act = std::clamp(items[(size_t) b].active_rows, 0, std::min(mb.req_rows, DSV41_SLOT_CARRY_CAP));
        if (n_act <= 0) continue;
        const int sl = std::clamp(items[(size_t) b].slot_id, 0, DSV41_MAX_SLOTS - 1);
        for (int fi = 0; fi < 3; ++fi) {
            for (int s = 0; s < n_act; ++s) {
                const int       rr  = dsv41_mb_req_to_rank_row(b, s, mb.batch_b, mb.req_rows);
                const uint8_t * src = static_cast<const uint8_t *>(mb.verify_carry_out[fi].ptr) + (size_t) rr * DSV41_CARRY_ROW_BYTES;
                uint8_t *       dst = static_cast<uint8_t *>(slot_carry[0][(size_t) sl][(size_t) fi].ptr) + (size_t) s * DSV41_CARRY_ROW_BYTES;
                if (!rt.memcpy_d2d(0, dst, src, DSV41_CARRY_ROW_BYTES, async_stream)) return false;
                any_copy = true;
            }
        }
        carry_state[(size_t) sl] = { items[(size_t) b].start_pos, n_act, -1, true };
    }
    return (!any_copy || !async_stream) ? true : rt.sync(0);
}

bool run_mb_lm_head_kernel(mc_device_runtime & rt, const mc_kernel_handle * lm, const dsv41_rank_weights * rw,
                           const dsv41_rank_buffers & b0, int lm_rows, bool async_stream) {
    if (!lm) return true;
    const size_t res_rowb = DSV41_HC_STREAMS * (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t br_rowb  = (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t pre_rowb = DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_rowb = DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    std::map<std::string, mc_io_tensor> in_lm = {
        { "residual",     { b0.residual.ptr,   (size_t) lm_rows * res_rowb } },
        { "incoming_pre", { b0.mhc_pre_a.ptr,  (size_t) lm_rows * pre_rowb } },
        { "prev_branch",  { b0.ar_recv.ptr,    (size_t) lm_rows * br_rowb } },
        { "prev_post",    { b0.mhc_post_a.ptr, (size_t) lm_rows * pre_rowb } },
        { "prev_comb",    { b0.mhc_comb_a.ptr, (size_t) lm_rows * cmb_rowb } },
    };
    if (rw) {
        for (const auto & [wn, wb] : rw->lm_head) {
            if (wb.ptr) in_lm[wn] = { wb.ptr, wb.bytes };
        }
    }
    std::map<std::string, mc_io_tensor> out_lm = {
        { "local_argmax",  { b0.lm_argmax.ptr,  (size_t) lm_rows * 4u * sizeof(int32_t) } },
        { "local_max_val", { b0.lm_max_val.ptr, (size_t) lm_rows * 4u * sizeof(float) } },
    };
    if (b0.lm_topk_val.ptr && b0.lm_topk_idx.ptr) {
        out_lm["local_topk_val"] = { b0.lm_topk_val.ptr, (size_t) lm_rows * DSV41_LM_TOPK_PER_RANK * sizeof(uint16_t) };
        out_lm["local_topk_idx"] = { b0.lm_topk_idx.ptr, (size_t) lm_rows * DSV41_LM_TOPK_PER_RANK * sizeof(int32_t) };
    }
    dsv41_kernel_call tc_lm;
    if (!dsv41_bind_named_io(*lm, in_lm, out_lm, tc_lm, 0) && rt.kind() == mc_backend_kind::AXCL) return false;
    if (!tc_lm.handle) return true;
    return rt.execute_raw(*tc_lm.handle, tc_lm.group, tc_lm.inputs.data(), tc_lm.inputs.size(),
                          tc_lm.outputs.data(), tc_lm.outputs.size(), async_stream);
}

bool run_mb_dspark_proj_kernel(mc_device_runtime & rt, const mc_kernel_handle * mp, const dsv41_rank_weights * rw,
                               dsv41_rank_buffers & b0, int mp_rows, bool async_stream) {
    if (!mp || !b0.dspark_taps.ptr) return true;
    const size_t res_rowb  = DSV41_HC_STREAMS * (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t br_rowb   = (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t mp_res_b  = (size_t) mp_rows * res_rowb;
    const auto   ml_mp     = dsv41_meta_slab_layout::make(mp_rows);
    const bool   mp_has_kv = kernel_has_output(*mp, "out_mtp_kv");
    uint8_t *    tb        = static_cast<uint8_t *>(b0.dspark_taps.ptr);

    std::map<std::string, mc_io_tensor> in_mp = {
        { "tap0", { tb, mp_res_b } },
        { "tap1", { tb + mp_res_b, mp_res_b } },
        { "tap2", { tb + 2u * mp_res_b, mp_res_b } },
    };
    if (b0.meta_slab.ptr) {
        in_mp["cos0"] = { slab_ptr_off(b0.meta_slab.ptr, ml_mp.cos0), (size_t) mp_rows * 32u * sizeof(float) };
        in_mp["sin0"] = { slab_ptr_off(b0.meta_slab.ptr, ml_mp.sin0), (size_t) mp_rows * 32u * sizeof(float) };
    }
    if (rw) {
        for (const auto & [wn, wb] : rw->dspark_proj) {
            if (wb.ptr) in_mp[wn] = { wb.ptr, wb.bytes };
        }
    }
    if (rw && mp_has_kv) {
        for (const char * bk : { "wkv_b", "skv_b", "nkv_b" }) {
            const auto it = rw->mtp_super_banks.find(bk);
            if (it != rw->mtp_super_banks.end() && it->second.ptr) in_mp[bk] = { it->second.ptr, it->second.bytes };
        }
    }
    std::map<std::string, mc_io_tensor> out_mp;
    if (mp_has_kv) {
        out_mp["out_mtp_kv"] = { b0.dspark_mtp_kv.ptr, (size_t) DSV41_DSPARK_MTP_STAGES * (size_t) mp_rows * 512u * sizeof(uint16_t) };
    } else {
        out_mp["out_main_x"] = { b0.dspark_seed.ptr, (size_t) mp_rows * br_rowb };
    }
    dsv41_kernel_call tc_mp;
    if (!dsv41_bind_named_io(*mp, in_mp, out_mp, tc_mp, 0) && rt.kind() == mc_backend_kind::AXCL) return false;
    if (tc_mp.handle && !rt.execute_raw(*tc_mp.handle, tc_mp.group, tc_mp.inputs.data(), tc_mp.inputs.size(),
                                        tc_mp.outputs.data(), tc_mp.outputs.size(), async_stream)) {
        return false;
    }
    b0.last_dspark_rows = mp_rows;
    return true;
}

bool read_mb_lm_slice(mc_device_runtime & rt, const dsv41_rank_buffers & b0,
                      bool has_topk, int slice_rows, int row_off,
                      const dsv41_rank_engine::mb_tail_io * tail_io) {
    if (!tail_io || !tail_io->want_top1 || slice_rows <= 0) return true;
    const size_t n4 = (size_t) slice_rows * 4u;
    std::vector<float>   vals(n4, -1e30f);
    std::vector<int32_t> ids(n4, 0);
    if (!rt.memcpy_d2h(0, vals.data(), b0.lm_max_val.ptr, n4 * sizeof(float), false) ||
        !rt.memcpy_d2h(0, ids.data(),  b0.lm_argmax.ptr,  n4 * sizeof(int32_t), false)) {
        return false;
    }
    if (tail_io->out_top1) {
        for (int r = 0; r < slice_rows; ++r) {
            vocab_shard_top1 best;
            for (int c = 0; c < 4; ++c) {
                const float v = vals[(size_t) r * 4u + (size_t) c];
                if (v > best.val) {
                    best.val = v;
                    best.id  = ids[(size_t) r * 4u + (size_t) c];
                }
            }
            tail_io->out_top1[row_off + r] = best;
        }
    }
    if (tail_io->want_topk && tail_io->out_topk_val && tail_io->out_topk_idx && tail_io->out_topk_ok) {
        if (!has_topk || !b0.lm_topk_val.ptr || !b0.lm_topk_idx.ptr) {
            *tail_io->out_topk_ok = 0u;
        } else {
            const size_t off_el = (size_t) row_off * (size_t) DSV41_LM_TOPK_PER_RANK;
            const size_t n_el   = (size_t) slice_rows * (size_t) DSV41_LM_TOPK_PER_RANK;
            if (!rt.memcpy_d2h(0, tail_io->out_topk_val + off_el, b0.lm_topk_val.ptr, n_el * sizeof(uint16_t), false) ||
                !rt.memcpy_d2h(0, tail_io->out_topk_idx + off_el, b0.lm_topk_idx.ptr, n_el * sizeof(int32_t),  false)) {
                *tail_io->out_topk_ok = 0u;
            }
        }
    }
    return true;
}

bool mb_memcpy_d2h(mc_device_runtime & rt, void * dst, const void * src, size_t nbytes) {
    if (rt.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(dst, src, nbytes);
        return true;
    }
    return rt.memcpy_d2h(0, dst, src, nbytes, /*async=*/false);
}

bool mb_memcpy_h2d(mc_device_runtime & rt, void * dst, const void * src, size_t nbytes) {
    if (rt.kind() == mc_backend_kind::HOST_SIM) {
        std::memcpy(dst, src, nbytes);
        return true;
    }
    return rt.memcpy_h2d(0, dst, src, nbytes, /*async=*/false);
}

int find_mb_manifest_slot_cap(const std::map<std::string, dsv41_neulink_patch_meta> & mmap,
                              const std::string & r1, const std::string & r2) {
    if (auto it = mmap.find(r1); it != mmap.end() && it->second.slot_cap > 0) return it->second.slot_cap;
    if (auto it = mmap.find(r2); it != mmap.end() && it->second.slot_cap > 0) return it->second.slot_cap;
    return 0;
}

bool load_mb_verify_bucket_layers(mc_device_runtime &                                     rt,
                                  int                                                     global_rank,
                                  const std::string &                                     base_dir,
                                  const std::map<std::string, std::string> &              rmap,
                                  const std::map<std::string, dsv41_neulink_patch_meta> & mmap,
                                  bool                                                    is_sim,
                                  int                                                     B,
                                  int                                                     req_rows,
                                  std::array<mc_kernel_handle, DSV41_LAYERS> &            out_handles,
                                  int &                                                   out_cap_r2,
                                  int &                                                   out_cap_r1) {
    static constexpr const char * kReqArchs[6] = { "swa", "full", "reuse_r2", "publish", "reindex", "reuse_r1" };
    const std::string bsfx = mb_role_suffix(B, req_rows);
    for (const char * arch : kReqArchs) {
        if (rmap.find(std::string("mega_verify_") + arch + bsfx) == rmap.end()) return false;
    }

    const bool has_swa_l0     = (rmap.find("mega_verify_swa_l0" + bsfx) != rmap.end());
    const bool has_l39_finish = (rmap.find("mega_verify_reuse_r1_finish" + bsfx) != rmap.end());
    std::map<std::string, std::pair<std::vector<uint8_t>, std::string>> tmpl_cache;
    std::map<std::string, int>                                          sites_cache;
    std::map<std::string, std::string>                                  label_cache;

    bool bucket_ok = true;
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        const std::string role = std::string("mega_verify_") +
                                 mega_verify_arch_for_layer(l, has_swa_l0, has_l39_finish) + bsfx;
        if (tmpl_cache.find(role) == tmpl_cache.end()) {
            const std::string & fn    = rmap.at(role);
            const auto          mi_it = mmap.find(role);
            const std::string   pt    = (mi_it != mmap.end() && !mi_it->second.patch_table.empty())
                ? mi_it->second.patch_table : (fn + ".patch_table.txt");
            std::vector<uint8_t> blob;
            std::string          tbl;
            if (!dsv41_mega_read_template_pair(base_dir, fn, pt, is_sim, blob, tbl)) { bucket_ok = false; break; }
            tmpl_cache[role]  = { std::move(blob), std::move(tbl) };
            sites_cache[role] = (mi_it != mmap.end()) ? mi_it->second.patch_sites : 0;
            label_cache[role] = join_path(base_dir, fn);
        }
        const auto &   pair     = tmpl_cache.at(role);
        const uint16_t sig_base = static_cast<uint16_t>(1 + 4 * l);
        if (!dsv41_mega_instantiate_handle(rt, 0, global_rank, role + "_l" + std::to_string(l),
                                           label_cache.at(role), pair.first, pair.second, sites_cache.at(role),
                                           sig_base, out_handles[(size_t) l])) {
            bucket_ok = false;
            break;
        }
    }
    if (!bucket_ok) {
        for (int l = 0; l < DSV41_LAYERS; ++l) rt.unload_kernel(out_handles[(size_t) l]);
        return false;
    }
    out_cap_r2 = find_mb_manifest_slot_cap(mmap, "mega_verify_full" + bsfx, "mega_verify_reuse_r2" + bsfx);
    out_cap_r1 = find_mb_manifest_slot_cap(mmap, "mega_verify_publish" + bsfx, "mega_verify_reuse_r1" + bsfx);
    return true;
}

void resolve_mb_verify_slot_caps(const std::array<mc_kernel_handle, DSV41_LAYERS> & h_arr,
                                 int B, int req_rows, int global_rank,
                                 int man_cap_r2, int man_cap_r1,
                                 int & out_slot_cap_r2, int & out_slot_cap_r1) {
    const size_t sb_r2     = dsv41_mega_kernel_input_bytes(&h_arr[2], "slots");
    const size_t sb_r1     = dsv41_mega_kernel_input_bytes(&h_arr[20], "slots");
    const int    ax_cap_r2 = (sb_r2 >= static_cast<size_t>(B) * 4u) ? static_cast<int>(sb_r2 / (static_cast<size_t>(B) * 4u)) : 0;
    const int    ax_cap_r1 = (sb_r1 >= static_cast<size_t>(B) * 4u) ? static_cast<int>(sb_r1 / (static_cast<size_t>(B) * 4u)) : 0;
    out_slot_cap_r2        = (ax_cap_r2 > 0) ? ax_cap_r2 : ((man_cap_r2 > 0) ? man_cap_r2 : 4160);
    out_slot_cap_r1        = (ax_cap_r1 > 0) ? ax_cap_r1 : ((man_cap_r1 > 0) ? man_cap_r1 : 4160);
    if (global_rank == 0 && ((ax_cap_r2 > 0 && man_cap_r2 > 0 && ax_cap_r2 != man_cap_r2) ||
                             (ax_cap_r1 > 0 && man_cap_r1 > 0 && ax_cap_r1 != man_cap_r1))) {
        std::fprintf(stderr, "[dsv41-mega] WARN: B=%d V%d slot_cap mismatch (ax=%d/%d vs manifest=%d/%d); using axmodel\n",
                     B, req_rows, ax_cap_r2, ax_cap_r1, man_cap_r2, man_cap_r1);
    }
}

bool bind_mb_verify_layer_call(mc_device_runtime &              rt,
                               const mc_kernel_handle &         kh,
                               const dsv41_rank_weights *       rw,
                               const dsv41_persistent_kv_pool & kv_pool,
                               dsv41_mb_mega_bucket_bufs &      mb,
                               int                              l,
                               bool                             l39_has_finish,
                               void *                           dummy_p,
                               void *                           prev_br_ptr,
                               size_t                           m_br_bytes,
                               dsv41_kernel_call &              out_call) {
    const dsv41_layer_spec spec    = dsv41_describe_layer(l);
    const int              in_p    = (l & 1);
    const int              out_p   = 1 - in_p;
    mc_buffer &            res_in  = (in_p == 0) ? mb.res_a : mb.res_b;
    mc_buffer &            res_out = (in_p == 0) ? mb.res_b : mb.res_a;
    mc_buffer &            prep    = (l >= 37 && l <= 39) ? mb.tap_res[l - 37] : mb.prep_res;

    std::map<std::string, mc_io_tensor> in_m;
    std::map<std::string, mc_io_tensor> out_m;
    dsv41_mega_attach_layer_weights(in_m, rw, l, /*use_tp4_attn=*/true);
    dsv41_mega_attach_sym_and_kv_io(kh, rt, kv_pool, l, dummy_p, in_m, out_m);

    auto bind_io = [&](const char * nm, const mc_buffer & buf) {
        in_m[nm] = { buf.ptr, buf.bytes }; out_m[nm] = { buf.ptr, buf.bytes };
    };
    in_m["residual"] = { res_in.ptr, res_in.bytes };
    bind_io("residual_out", res_out);
    bind_io("prepared_out", prep);
    if (l == 39 && l39_has_finish) bind_io("finish_out", mb.finish_res);
    if (l > 0) {
        in_m["incoming_pre"] = { mb.m_next_pre[in_p].ptr, mb.m_next_pre[in_p].bytes };
        in_m["prev_branch"]  = { prev_br_ptr, m_br_bytes };
        in_m["prev_post"]    = { mb.m_post[in_p].ptr, mb.m_post[in_p].bytes };
        in_m["prev_comb"]    = { mb.m_comb[in_p].ptr, mb.m_comb[in_p].bytes };
    }
    bind_io("a_next_pre", mb.a_next_pre); bind_io("a_post", mb.a_post); bind_io("a_comb", mb.a_comb);
    bind_io("m_next_pre", mb.m_next_pre[out_p]); bind_io("m_post", mb.m_post[out_p]); bind_io("m_comb", mb.m_comb[out_p]);
    in_m["positions"]         = { mb.positions.ptr, mb.positions.bytes };
    in_m["valid"]             = { mb.valid.ptr, mb.valid.bytes };
    in_m["cos"]               = (spec.ratio == 0) ? mc_io_tensor{ mb.cos0.ptr, mb.cos0.bytes }
                                                  : mc_io_tensor{ mb.cos12.ptr, mb.cos12.bytes };
    in_m["sin"]               = (spec.ratio == 0) ? mc_io_tensor{ mb.sin0.ptr, mb.sin0.bytes }
                                                  : mc_io_tensor{ mb.sin12.ptr, mb.sin12.bytes };
    in_m["swa_page_indices"]  = { mb.swa_page_indices.ptr, mb.swa_page_indices.bytes };
    in_m["swa_topk_lengths"]  = { mb.swa_topk_lengths.ptr, mb.swa_topk_lengths.bytes };
    in_m["swa_out_cache_loc"] = { mb.swa_out_cache_loc.ptr, mb.swa_out_cache_loc.bytes };
    bind_mb_layer_csa_io(spec, l, mb, in_m, out_m);

    if (!dsv41_bind_named_io(kh, in_m, out_m, out_call, 0)) {
        if (rt.kind() == mc_backend_kind::AXCL) return false;
        out_call.handle  = &kh;
        out_call.inputs  = { { res_in.ptr, res_in.bytes } };
        out_call.outputs = { { res_out.ptr, res_out.bytes } };
    }
    return true;
}

bool gather_mb_l39_to_shm(mc_device_runtime &         rt,
                          dsv41_mb_mega_bucket_bufs & mb,
                          int                         gr,
                          void *                      l39_br,
                          uint8_t *                   shm_u8,
                          size_t                      off_br,
                          size_t                      off_pre,
                          size_t                      off_pst,
                          size_t                      off_cmb) {
    const int    m        = mb.local_m;
    const size_t res_rowb = DSV41_HC_STREAMS * (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t br_rowb  = (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t pre_rowb = DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_rowb = DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);

    if (!mb_memcpy_d2h(rt, mb.h_local_l39_res.data(),  mb.res_a.ptr,        (size_t) m * res_rowb) ||
        !mb_memcpy_d2h(rt, mb.h_local_l39_br.data(),   l39_br,              (size_t) m * br_rowb) ||
        !mb_memcpy_d2h(rt, mb.h_local_l39_pre.data(),  mb.m_next_pre[0].ptr,(size_t) m * pre_rowb) ||
        !mb_memcpy_d2h(rt, mb.h_local_l39_post.data(), mb.m_post[0].ptr,    (size_t) m * pre_rowb) ||
        !mb_memcpy_d2h(rt, mb.h_local_l39_comb.data(), mb.m_comb[0].ptr,    (size_t) m * cmb_rowb)) {
        return false;
    }
    for (int li = 0; li < m; ++li) {
        const size_t req_row = static_cast<size_t>(dsv41_mb_rank_to_req_row(gr, li, mb.req_rows));
        std::memcpy(shm_u8 + req_row * res_rowb,           reinterpret_cast<const uint8_t *>(mb.h_local_l39_res.data())  + (size_t) li * res_rowb, res_rowb);
        std::memcpy(shm_u8 + off_br  + req_row * br_rowb,  reinterpret_cast<const uint8_t *>(mb.h_local_l39_br.data())   + (size_t) li * br_rowb,  br_rowb);
        std::memcpy(shm_u8 + off_pre + req_row * pre_rowb, reinterpret_cast<const uint8_t *>(mb.h_local_l39_pre.data())  + (size_t) li * pre_rowb, pre_rowb);
        std::memcpy(shm_u8 + off_pst + req_row * pre_rowb, reinterpret_cast<const uint8_t *>(mb.h_local_l39_post.data()) + (size_t) li * pre_rowb, pre_rowb);
        std::memcpy(shm_u8 + off_cmb + req_row * cmb_rowb, reinterpret_cast<const uint8_t *>(mb.h_local_l39_comb.data()) + (size_t) li * cmb_rowb, cmb_rowb);
    }
    return true;
}

bool gather_mb_taps_to_shm(mc_device_runtime &         rt,
                           dsv41_mb_mega_bucket_bufs & mb,
                           int                         gr,
                           uint8_t *                   shm_u8,
                           size_t                      off_tap) {
    const int    T        = mb.total_rows;
    const int    m        = mb.local_m;
    const size_t res_rowb = DSV41_HC_STREAMS * (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    for (int ti = 0; ti < 3; ++ti) {
        uint8_t * dst = reinterpret_cast<uint8_t *>(mb.h_local_taps.data()) + (size_t) ti * (size_t) m * res_rowb;
        if (!mb_memcpy_d2h(rt, dst, mb.tap_res[ti].ptr, (size_t) m * res_rowb)) return false;
    }
    for (int li = 0; li < m; ++li) {
        const size_t req_row = static_cast<size_t>(dsv41_mb_rank_to_req_row(gr, li, mb.req_rows));
        for (int ti = 0; ti < 3; ++ti) {
            const uint8_t * tsrc = reinterpret_cast<const uint8_t *>(mb.h_local_taps.data()) + ((size_t) ti * (size_t) m + (size_t) li) * res_rowb;
            std::memcpy(shm_u8 + off_tap + ((size_t) ti * (size_t) T + req_row) * res_rowb, tsrc, res_rowb);
        }
    }
    return true;
}

}  // namespace

// -----------------------------------------------------------------------------
// dsv41_rank_engine Multibatch Mega-Verify Lifecycle & Execution
// -----------------------------------------------------------------------------

bool dsv41_rank_engine::load_mega_verify_kernels() {
    if (!dsv41_mb_mega_env_enabled() || !rt_.shmem_active() || shard_world() != 4) return true;
    if (cfg_.mega_rank_roles.empty() || cfg_.mega_rank_roles[0].empty()) return true;

    if (!mega_verify_) mega_verify_ = std::make_unique<dsv41_mega_verify_state>();
    const std::string base_dir = cfg_.mega_dir.empty() ? cfg_.dir : cfg_.mega_dir;
    const auto &      rmap     = cfg_.mega_rank_roles[0];
    const auto &      mmap     = cfg_.mega_rank_neulink_meta.empty()
        ? std::map<std::string, dsv41_neulink_patch_meta>{}
        : cfg_.mega_rank_neulink_meta[0];
    const bool        is_sim   = (rt_.kind() == mc_backend_kind::HOST_SIM);
    const int         req_env  = dsv41_mb_mega_req_rows_env();  // 0=auto, 4=V4 only, 8=V8 only
    int               slot_lim = (cfg_.max_slots > 0) ? cfg_.max_slots : 8;
    if (const char * es = std::getenv("GGML_AXERA_MAX_SLOTS"); es && es[0]) {
        slot_lim = std::max(slot_lim, std::atoi(es));
    }

    for (int mi = 0; mi < DSV41_MB_MEGA_NUM_MODES; ++mi) {
        const int req_rows = DSV41_MB_MEGA_REQ_MODES[mi];
        if (req_env != 0 && req_env != req_rows) continue;
        for (int bi = 0; bi < DSV41_MB_MEGA_NUM_BUCKETS; ++bi) {
            const int B = DSV41_MB_MEGA_BATCHES[bi];
            // Keep B=2/4/8 always loadable for backward compat; skip B=16 when max_slots <= 8.
            if (B > 8 && slot_lim < B) continue;
            int cap_r2 = 0, cap_r1 = 0;
            auto & handles = mega_verify_->handles[(size_t) mi][(size_t) bi];
            if (!load_mb_verify_bucket_layers(rt_, shard_rank(0), base_dir, rmap, mmap, is_sim,
                                              B, req_rows, handles, cap_r2, cap_r1)) {
                continue;
            }
            mega_verify_->manifest_slot_cap_r2[(size_t) mi][(size_t) bi] = cap_r2;
            mega_verify_->manifest_slot_cap_r1[(size_t) mi][(size_t) bi] = cap_r1;
            mega_verify_->loaded[(size_t) mi][(size_t) bi]               = true;
            mega_verify_->l39_has_finish[(size_t) mi][(size_t) bi]       = kernel_has_output(handles[39], "finish_out");
            if (shard_rank(0) == 0) {
                std::fprintf(stderr,
                             "[dsv41-mega] Loaded Multibatch Mega-Verify B=%d V%d (T=%d, 40L SIG_IMM, finish_out=%d, cap_r2=%d, cap_r1=%d)\n",
                             B, req_rows, B * req_rows,
                             mega_verify_->l39_has_finish[(size_t) mi][(size_t) bi] ? 1 : 0, cap_r2, cap_r1);
            }
        }
    }
    return true;
}

void dsv41_rank_engine::release_mega_verify() {
    if (!mega_verify_) return;
    for (int mi = DSV41_MB_MEGA_NUM_MODES - 1; mi >= 0; --mi) {
        for (int bi = DSV41_MB_MEGA_NUM_BUCKETS - 1; bi >= 0; --bi) {
            free_mb_bucket_bufs(rt_, mega_verify_->bufs[(size_t) mi][(size_t) bi]);
            for (int l = DSV41_LAYERS - 1; l >= 0; --l) {
                rt_.unload_kernel(mega_verify_->handles[(size_t) mi][(size_t) bi][(size_t) l]);
            }
            mega_verify_->loaded[(size_t) mi][(size_t) bi]     = false;
            mega_verify_->plan_ready[(size_t) mi][(size_t) bi] = false;
        }
    }
    mega_verify_.reset();
}

bool dsv41_rank_engine::mb_mega_verify_ready(int batch_b, int req_rows) const {
    const int mi = mb_mode_to_idx(req_rows);
    const int bi = mb_batch_to_idx(batch_b);
    if (mi < 0 || bi < 0) return false;
    if (mp_active()) return mp_->caps().mb_mega_ready[mi][bi] != 0;
    return mega_verify_ != nullptr && mega_verify_->loaded[(size_t) mi][(size_t) bi];
}

int dsv41_rank_engine::select_mb_mega_batch(int active_seqs, int req_rows) const {
    if (active_seqs < 2 || active_seqs > 16) return 0;
    for (int i = 0; i < DSV41_MB_MEGA_NUM_BUCKETS; ++i) {
        const int B = DSV41_MB_MEGA_BATCHES[i];
        if (B >= active_seqs && mb_mega_verify_ready(B, req_rows)) return B;
    }
    return 0;
}

bool dsv41_rank_engine::mb_mega_verify_any_ready(int req_rows) const {
    if (req_rows == 4 || req_rows == 8) {
        for (int B : DSV41_MB_MEGA_BATCHES) {
            if (mb_mega_verify_ready(B, req_rows)) return true;
        }
        return false;
    }
    return mb_mega_verify_any_ready(4) || mb_mega_verify_any_ready(8);
}

int dsv41_rank_engine::mb_mega_active_req_rows() const {
    const int env_rr = dsv41_mb_mega_req_rows_env();
    if (env_rr == 8 && mb_mega_verify_any_ready(8)) return 8;
    if (env_rr == 4 && mb_mega_verify_any_ready(4)) return 4;
    if (mb_mega_verify_any_ready(4)) return 4;
    if (mb_mega_verify_any_ready(8)) return 8;
    return 4;
}

int dsv41_rank_engine::mb_mega_max_seqs(int req_rows) const {
    for (int i = DSV41_MB_MEGA_NUM_BUCKETS - 1; i >= 0; --i) {
        const int B = DSV41_MB_MEGA_BATCHES[i];
        if (req_rows == 4 || req_rows == 8) {
            if (mb_mega_verify_ready(B, req_rows)) return B;
        } else if (mb_mega_verify_ready(B, 4) || mb_mega_verify_ready(B, 8)) {
            return B;
        }
    }
    return 0;
}

int dsv41_rank_engine::mb_mega_verify_max_rows() const {
    int best = 0;
    for (int rr : DSV41_MB_MEGA_REQ_MODES) {
        for (int B : DSV41_MB_MEGA_BATCHES) {
            if (mb_mega_verify_ready(B, rr)) best = std::max(best, B * rr);
        }
    }
    return best;
}

bool dsv41_rank_engine::build_mb_mega_verify_plan(int mode_idx, int b_idx) {
    if (!mega_verify_ || mode_idx < 0 || mode_idx >= DSV41_MB_MEGA_NUM_MODES ||
        b_idx < 0 || b_idx >= DSV41_MB_MEGA_NUM_BUCKETS ||
        !mega_verify_->loaded[(size_t) mode_idx][(size_t) b_idx]) {
        return false;
    }
    if (mega_verify_->plan_ready[(size_t) mode_idx][(size_t) b_idx]) return true;
    if (kv_all_.empty() || !kv_all_[0].allocated) return false;

    const int    req_rows = DSV41_MB_MEGA_REQ_MODES[mode_idx];
    const int    B        = DSV41_MB_MEGA_BATCHES[b_idx];
    const int    m        = B * (req_rows / 4);
    const auto & h_arr    = mega_verify_->handles[(size_t) mode_idx][(size_t) b_idx];
    int slot_cap_r2 = 0, slot_cap_r1 = 0;
    resolve_mb_verify_slot_caps(h_arr, B, req_rows, shard_rank(0),
                                mega_verify_->manifest_slot_cap_r2[(size_t) mode_idx][(size_t) b_idx],
                                mega_verify_->manifest_slot_cap_r1[(size_t) mode_idx][(size_t) b_idx],
                                slot_cap_r2, slot_cap_r1);

    auto & mb = mega_verify_->bufs[(size_t) mode_idx][(size_t) b_idx];
    if (!alloc_mb_bucket_bufs(rt_, 0, B, req_rows, slot_cap_r2, slot_cap_r1, mb)) return false;

    if (!neulink_dummy_io_.empty() && !neulink_dummy_io_[0].ptr) neulink_dummy_io_[0] = rt_.alloc(0, 256u);
    void *                     dummy_p     = (!neulink_dummy_io_.empty()) ? neulink_dummy_io_[0].ptr : nullptr;
    const dsv41_rank_weights * rw          = weights_.empty() ? nullptr : &weights_[0];
    // Per-rank reduced MoE branch slice has m = B * (req_rows / 4) rows (B for V4, 2*B for V8).
    const size_t               m_br_bytes  = static_cast<size_t>(m) * DSV41_HIDDEN * sizeof(uint16_t);
    void *                     prev_br_ptr = static_cast<uint8_t *>(rt_.shmem_moe_partial()) + static_cast<size_t>(shard_rank(0)) * m_br_bytes;
    const bool                 l39_finish  = mega_verify_->l39_has_finish[(size_t) mode_idx][(size_t) b_idx];

    for (int l = 0; l < DSV41_LAYERS; ++l) {
        auto & call = mega_verify_->layer_calls[(size_t) mode_idx][(size_t) b_idx][(size_t) l];
        if (!bind_mb_verify_layer_call(rt_, h_arr[(size_t) l], rw, kv_all_[0], mb, l, l39_finish,
                                       dummy_p, prev_br_ptr, m_br_bytes, call)) {
            return false;
        }
    }
    mega_verify_->plan_ready[(size_t) mode_idx][(size_t) b_idx] = true;
    return true;
}

bool dsv41_rank_engine::prepare_mb_mega_verify_step(int mode_idx, int b_idx, const uint16_t * req_major_emb_bf16,
                                                    const std::vector<dsv41_batched_seq_item> & items, int context_len) {
    auto &       mb       = mega_verify_->bufs[(size_t) mode_idx][(size_t) b_idx];
    const auto & ka       = kv_all_[0];
    const int    B        = mb.batch_b;
    const int    req_rows = mb.req_rows;
    const int    m        = mb.local_m;
    const int    gr       = shard_rank(0);

    int max_p = context_len + req_rows + 64;
    for (const auto & it : items) max_p = std::max(max_p, it.start_pos + req_rows + 16);
    ensure_rope_tables(max_p);

    std::fill(mb.h_res_local.begin(), mb.h_res_local.end(), 0);
    for (int li = 0; req_major_emb_bf16 && li < m; ++li) {
        const int        req_row = dsv41_mb_rank_to_req_row(gr, li, req_rows);
        const uint16_t * src     = req_major_emb_bf16 + static_cast<size_t>(req_row) * DSV41_HIDDEN;
        uint16_t *       dst0    = mb.h_res_local.data() + static_cast<size_t>(li) * DSV41_HC_STREAMS * DSV41_HIDDEN;
        for (int st = 0; st < DSV41_HC_STREAMS; ++st) {
            std::memcpy(dst0 + static_cast<size_t>(st) * DSV41_HIDDEN, src, DSV41_HIDDEN * sizeof(uint16_t));
        }
    }

    const int swa_trash = ka.total_slots * DSV41_SWA_RING_SLOTS;
    const int cap_r2    = dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, 2);
    const int cap_r1    = dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, 1);
    const int trash_r2  = ka.total_slots * cap_r2;
    const int trash_r1  = ka.total_slots * cap_r1;

    std::fill(mb.h_swa_pages.begin(), mb.h_swa_pages.end(), -1);
    std::fill(mb.h_slots_r2.begin(), mb.h_slots_r2.end(), trash_r2);
    std::fill(mb.h_slots_r1.begin(), mb.h_slots_r1.end(), trash_r1);

    for (int b = 0; b < B; ++b) {
        const bool user_active = (b < (int) items.size() && items[(size_t) b].active_rows > 0);
        const int  sl          = user_active ? std::clamp(items[(size_t) b].slot_id, 0, ka.total_slots - 1) : 0;
        const int  start_pos   = user_active ? std::max(0, items[(size_t) b].start_pos) : 0;
        const int  n_valid     = user_active ? std::clamp(items[(size_t) b].active_rows, 0, req_rows) : 0;
        const int  live_r2     = user_active ? (start_pos + n_valid) / 2 : 0;
        const int  live_r1     = user_active ? (start_pos + n_valid) : 0;
        if (live_r2 > mb.slot_cap_r2 || live_r1 > mb.slot_cap_r1) return false;

        const size_t s2_off = static_cast<size_t>(b) * static_cast<size_t>(mb.slot_cap_r2);
        const size_t s1_off = static_cast<size_t>(b) * static_cast<size_t>(mb.slot_cap_r1);
        for (int c = 0; c < live_r2; ++c) mb.h_slots_r2[s2_off + (size_t) c] = sl * cap_r2 + c;
        for (int c = 0; c < live_r1; ++c) mb.h_slots_r1[s1_off + (size_t) c] = sl * cap_r1 + c;
        fill_mb_verify_user_rows(mb, b, user_active, sl, start_pos, n_valid, swa_trash,
                                 rope_max_pos_, rope_cos_tbl_, rope_sin_tbl_);
    }
    if (!upload_mb_meta_bufs(rt_, mb)) return false;
    return stage_mb_verify_odd_carry(rt_, ka, mb, items, slot_verify_carry_, slot_carry_state_, cfg_.async_stream);
}

bool dsv41_rank_engine::run_mb_mega_lm_and_dspark_tails(int mode_idx, int b_idx, int bank, const uint8_t * shm_u8,
                                                        size_t off_tap, bool run_dspark_tail, int lm_rows, int mp_rows) {
    auto &       mb       = mega_verify_->bufs[(size_t) mode_idx][(size_t) b_idx];
    const int    T        = mb.total_rows;
    const size_t res_rowb = DSV41_HC_STREAMS * (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    auto &       b0       = bufs_[(size_t) bank][0];
    const auto * rw       = weights_.empty() ? nullptr : &weights_[0];

    auto h2d = [&](void * dst, const void * src, size_t nb) -> bool {
        if (rt_.kind() == mc_backend_kind::HOST_SIM) { std::memcpy(dst, src, nb); return true; }
        return rt_.memcpy_h2d(0, dst, src, nb, /*async=*/false);
    };

    if (!run_mb_lm_head_kernel(rt_, resolve_bucket_lm_head(0, lm_rows), rw, b0, lm_rows, cfg_.async_stream)) {
        return false;
    }
    if (!run_dspark_tail) return true;
    const mc_kernel_handle * mp = resolve_bucket_dspark_main_proj(0, mp_rows);
    if (!mp || !b0.dspark_taps.ptr) return true;

    const size_t mp_res_b = (size_t) mp_rows * res_rowb;
    for (int ti = 0; ti < 3; ++ti) {
        uint8_t *       dst = static_cast<uint8_t *>(b0.dspark_taps.ptr) + (size_t) ti * mp_res_b;
        const uint8_t * src = shm_u8 + off_tap + (size_t) ti * (size_t) T * res_rowb;
        if (!h2d(dst, src, (size_t) T * res_rowb)) return false;
    }
    const auto ml_mp = dsv41_meta_slab_layout::make(mp_rows);
    if (b0.meta_slab.ptr) {
        if (!h2d(slab_ptr_off(b0.meta_slab.ptr, ml_mp.cos0), mb.h_req_cos0.data(), (size_t) T * 32u * sizeof(float)) ||
            !h2d(slab_ptr_off(b0.meta_slab.ptr, ml_mp.sin0), mb.h_req_sin0.data(), (size_t) T * 32u * sizeof(float))) {
            return false;
        }
    }
    return run_mb_dspark_proj_kernel(rt_, mp, rw, b0, mp_rows, cfg_.async_stream);
}

void dsv41_rank_engine::stage_mb_mega_dspark_seeds(int                              bank,
                                                   int                              mp_rows,
                                                   int                              n_stages,
                                                   const dsv41_mp_seed_stage_desc * stages,
                                                   const mb_tail_io *               tail_io) {
    if (!tail_io || !tail_io->want_stage || n_stages <= 0 || !stages) return;
    if (dspark_proj_outputs_kv()) {
        stage_dspark_mtp_kv_local(bank, mp_rows, n_stages, stages);
        return;
    }
    if (shard_rank(0) != 0 || !tail_io->out_staged_seed) return;
    std::vector<uint16_t> snap;
    if (!snapshot_dspark_main_x(bank, mp_rows, snap)) return;
    const size_t h = (size_t) DSV41_HIDDEN;
    for (int ci = 0; ci < n_stages; ++ci) {
        const auto & cs = stages[ci];
        const int    sl = std::clamp(cs.slot_id, 0, DSV41_MAX_SLOTS - 1);
        const int    nr = std::clamp(cs.n_rows, 0, DSV41_DSPARK_MTP_ROWS);
        const int    ro = std::max(0, cs.src_row_off);
        if (nr > 0 && (size_t) (ro + nr) * h <= snap.size()) {
            std::memcpy(tail_io->out_staged_seed[sl], snap.data() + (size_t) ro * h,
                        (size_t) nr * h * sizeof(uint16_t));
        }
    }
}

bool dsv41_rank_engine::run_mb_mega_dspark_tail_chunks(int                           mode_idx,
                                                       int                           b_idx,
                                                       int                           bank,
                                                       uint8_t *                     shm_u8,
                                                       int                           chunk_mp,
                                                       const std::function<void()> & barrier,
                                                       const mb_tail_io *            tail_io) {
    auto &                   mb = mega_verify_->bufs[(size_t) mode_idx][(size_t) b_idx];
    auto &                   b0 = bufs_[(size_t) bank][0];
    const mc_kernel_handle * mp = resolve_bucket_dspark_main_proj(0, chunk_mp);
    if (!mp || !b0.dspark_taps.ptr) return true;

    const int    T        = mb.total_rows;
    const size_t res_rowb = DSV41_HC_STREAMS * (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const auto * rw       = weights_.empty() ? nullptr : &weights_[0];
    if (!gather_mb_taps_to_shm(rt_, mb, shard_rank(0), shm_u8, /*off_tap=*/0u)) return false;
    if (barrier) barrier();

    const size_t mp_res_b = (size_t) chunk_mp * res_rowb;
    const auto   ml_mp    = dsv41_meta_slab_layout::make(chunk_mp);
    std::array<dsv41_mp_seed_stage_desc, DSV41_MAX_SLOTS> chunk_stages{};
    for (int row_off = 0; row_off < T; row_off += chunk_mp) {
        const int slice = std::min(chunk_mp, T - row_off);
        for (int ti = 0; ti < 3; ++ti) {
            uint8_t *       dst = static_cast<uint8_t *>(b0.dspark_taps.ptr) + (size_t) ti * mp_res_b;
            const uint8_t * src = shm_u8 + ((size_t) ti * (size_t) T + (size_t) row_off) * res_rowb;
            if (!mb_memcpy_h2d(rt_, dst, src, (size_t) slice * res_rowb)) return false;
        }
        if (b0.meta_slab.ptr &&
            (!mb_memcpy_h2d(rt_, slab_ptr_off(b0.meta_slab.ptr, ml_mp.cos0), mb.h_req_cos0.data() + (size_t) row_off * 32u, (size_t) slice * 32u * sizeof(float)) ||
             !mb_memcpy_h2d(rt_, slab_ptr_off(b0.meta_slab.ptr, ml_mp.sin0), mb.h_req_sin0.data() + (size_t) row_off * 32u, (size_t) slice * 32u * sizeof(float)))) {
            return false;
        }
        if (!run_mb_dspark_proj_kernel(rt_, mp, rw, b0, chunk_mp, cfg_.async_stream)) return false;
        if (cfg_.async_stream && !rt_.sync(0)) return false;
        if (!tail_io || !tail_io->want_stage || tail_io->n_seed_stages <= 0 || !tail_io->seed_stages) continue;

        int n_cs = 0;
        for (int si = 0; si < tail_io->n_seed_stages && n_cs < DSV41_MAX_SLOTS; ++si) {
            const auto & ss = tail_io->seed_stages[si];
            if (ss.src_row_off >= row_off && ss.src_row_off + ss.n_rows <= row_off + slice) {
                chunk_stages[(size_t) n_cs++] = { ss.slot_id, ss.src_row_off - row_off, ss.n_rows };
            }
        }
        stage_mb_mega_dspark_seeds(bank, chunk_mp, n_cs, chunk_stages.data(), tail_io);
    }
    if (barrier) barrier();
    return true;
}

bool dsv41_rank_engine::gather_and_run_mb_mega_tails_chunked(int mode_idx, int b_idx, int bank, uint16_t * shm_scratch_bf16,
                                                             bool run_dspark_tail, const std::function<void()> & barrier,
                                                             const mb_tail_io * tail_io, int & out_lm_rows, int & out_mp_rows) {
    auto &       mb       = mega_verify_->bufs[(size_t) mode_idx][(size_t) b_idx];
    const int    T        = mb.total_rows;
    const int    gr       = shard_rank(0);
    const size_t res_rowb = DSV41_HC_STREAMS * (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t br_rowb  = (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t pre_rowb = DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_rowb = DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    void *       l39_br   = static_cast<uint8_t *>(rt_.shmem_moe_partial()) + (size_t) gr * (size_t) mb.local_m * br_rowb;
    const auto * rw       = weights_.empty() ? nullptr : &weights_[0];

    auto pick_chunk_rows = [&](bool is_dspark) -> int {
        for (int cand : { 64, 32, 16, 8 }) {
            if (is_dspark ? resolve_bucket_dspark_main_proj(0, cand) : resolve_bucket_lm_head(0, cand)) return cand;
        }
        return 64;
    };

    // Stage 1: gather L39 (res + br + mHC) into shm_u8 (6.26 MiB @ T=128 <= 20 MiB), run ceil(T/chunk_lm) lm_head passes.
    uint8_t *    shm_u8  = reinterpret_cast<uint8_t *>(shm_scratch_bf16);
    const size_t off_br  = (size_t) T * res_rowb;
    const size_t off_pre = off_br  + (size_t) T * br_rowb;
    const size_t off_pst = off_pre + (size_t) T * pre_rowb;
    const size_t off_cmb = off_pst + (size_t) T * pre_rowb;
    if (!gather_mb_l39_to_shm(rt_, mb, gr, l39_br, shm_u8, off_br, off_pre, off_pst, off_cmb)) return false;
    if (barrier) barrier();

    const int chunk_lm = pick_chunk_rows(false);
    const int chunk_mp = run_dspark_tail ? pick_chunk_rows(true) : chunk_lm;
    out_lm_rows = chunk_lm;
    out_mp_rows = chunk_mp;
    ensure_buffers_for_bank(bank, std::max(std::max(chunk_lm, chunk_mp), max_loaded_bucket_rows(0)));
    auto & b0 = bufs_[(size_t) bank][0];

    const mc_kernel_handle * lm       = resolve_bucket_lm_head(0, chunk_lm);
    const bool               has_topk = lm_head_has_topk(0, chunk_lm);
    if (tail_io && tail_io->out_topk_ok) *tail_io->out_topk_ok = (tail_io->want_topk && has_topk) ? 1u : 0u;
    for (int row_off = 0; row_off < T; row_off += chunk_lm) {
        const int slice = std::min(chunk_lm, T - row_off);
        if (!mb_memcpy_h2d(rt_, b0.residual.ptr,   shm_u8           + (size_t) row_off * res_rowb, (size_t) slice * res_rowb) ||
            !mb_memcpy_h2d(rt_, b0.ar_recv.ptr,    shm_u8 + off_br  + (size_t) row_off * br_rowb,  (size_t) slice * br_rowb) ||
            !mb_memcpy_h2d(rt_, b0.mhc_pre_a.ptr,  shm_u8 + off_pre + (size_t) row_off * pre_rowb, (size_t) slice * pre_rowb) ||
            !mb_memcpy_h2d(rt_, b0.mhc_post_a.ptr, shm_u8 + off_pst + (size_t) row_off * pre_rowb, (size_t) slice * pre_rowb) ||
            !mb_memcpy_h2d(rt_, b0.mhc_comb_a.ptr, shm_u8 + off_cmb + (size_t) row_off * cmb_rowb, (size_t) slice * cmb_rowb)) {
            return false;
        }
        if (!run_mb_lm_head_kernel(rt_, lm, rw, b0, chunk_lm, cfg_.async_stream)) return false;
        if (cfg_.async_stream && !rt_.sync(0)) return false;
        if (!read_mb_lm_slice(rt_, b0, has_topk, slice, row_off, tail_io)) return false;
    }
    if (barrier) barrier();

    // Stage 2: gather 3x DSpark taps into shm_u8 (15.0 MiB @ T=128 <= 20 MiB), run ceil(T/chunk_mp) dspark_main_proj passes.
    if (!run_dspark_tail) return true;
    return run_mb_mega_dspark_tail_chunks(mode_idx, b_idx, bank, shm_u8, chunk_mp, barrier, tail_io);
}

bool dsv41_rank_engine::gather_and_run_mb_mega_tails(int mode_idx, int b_idx, int bank, uint16_t * shm_scratch_bf16,
                                                     bool run_dspark_tail, const std::function<void()> & barrier,
                                                     const mb_tail_io * tail_io, int & out_lm_rows, int & out_mp_rows) {
    auto &    mb = mega_verify_->bufs[(size_t) mode_idx][(size_t) b_idx];
    const int T  = mb.total_rows;
    auto pick_tail_rows = [&](bool is_dspark) -> int {
        for (int cand : { T, 8, 16, 32, 64 }) {
            if (cand < T || cand > 64) continue;
            if (is_dspark ? resolve_bucket_dspark_main_proj(0, cand) : resolve_bucket_lm_head(0, cand)) return cand;
        }
        return 0;
    };
    const int cand_lm = pick_tail_rows(false);
    const int cand_mp = run_dspark_tail ? pick_tail_rows(true) : cand_lm;
    // T > 64 (e.g. B=16 V8 T=128) or missing single-pass tail bucket -> 2-stage SHM + ceil(T/64) tail slicing.
    if (T > 64 || (cand_lm == 0 && resolve_bucket_lm_head(0, 64) != nullptr) ||
        (run_dspark_tail && cand_mp == 0 && resolve_bucket_dspark_main_proj(0, 64) != nullptr)) {
        return gather_and_run_mb_mega_tails_chunked(
            mode_idx, b_idx, bank, shm_scratch_bf16, run_dspark_tail, barrier, tail_io, out_lm_rows, out_mp_rows);
    }

    const int    gr       = shard_rank(0);
    const size_t res_rowb = DSV41_HC_STREAMS * (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t br_rowb  = (size_t) DSV41_HIDDEN * sizeof(uint16_t);
    const size_t pre_rowb = DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_rowb = DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    void *       l39_br   = static_cast<uint8_t *>(rt_.shmem_moe_partial()) + (size_t) gr * (size_t) mb.local_m * br_rowb;
    uint8_t *    shm_u8   = reinterpret_cast<uint8_t *>(shm_scratch_bf16);
    const size_t off_br   = (size_t) T * res_rowb;
    const size_t off_pre  = off_br  + (size_t) T * br_rowb;
    const size_t off_pst  = off_pre + (size_t) T * pre_rowb;
    const size_t off_cmb  = off_pst + (size_t) T * pre_rowb;
    const size_t off_tap  = off_cmb + (size_t) T * cmb_rowb;

    if (!gather_mb_l39_to_shm(rt_, mb, gr, l39_br, shm_u8, off_br, off_pre, off_pst, off_cmb)) return false;
    if (run_dspark_tail && !gather_mb_taps_to_shm(rt_, mb, gr, shm_u8, off_tap)) return false;
    if (barrier) barrier();

    out_lm_rows = (cand_lm > 0) ? cand_lm : T;
    out_mp_rows = (cand_mp > 0) ? cand_mp : out_lm_rows;
    ensure_buffers_for_bank(bank, std::max(std::max(out_lm_rows, out_mp_rows), max_loaded_bucket_rows(0)));

    auto & b0 = bufs_[(size_t) bank][0];
    if (!mb_memcpy_h2d(rt_, b0.residual.ptr,   shm_u8,           (size_t) T * res_rowb) ||
        !mb_memcpy_h2d(rt_, b0.ar_recv.ptr,    shm_u8 + off_br,  (size_t) T * br_rowb) ||
        !mb_memcpy_h2d(rt_, b0.mhc_pre_a.ptr,  shm_u8 + off_pre, (size_t) T * pre_rowb) ||
        !mb_memcpy_h2d(rt_, b0.mhc_post_a.ptr, shm_u8 + off_pst, (size_t) T * pre_rowb) ||
        !mb_memcpy_h2d(rt_, b0.mhc_comb_a.ptr, shm_u8 + off_cmb, (size_t) T * cmb_rowb)) {
        return false;
    }
    if (!run_mb_mega_lm_and_dspark_tails(mode_idx, b_idx, bank, shm_u8, off_tap, run_dspark_tail, out_lm_rows, out_mp_rows)) {
        return false;
    }
    if (cfg_.async_stream && !rt_.sync(0)) return false;

    if (tail_io) {
        const bool has_topk = lm_head_has_topk(0, out_lm_rows);
        if (tail_io->out_topk_ok) *tail_io->out_topk_ok = (tail_io->want_topk && has_topk) ? 1u : 0u;
        if (!read_mb_lm_slice(rt_, b0, has_topk, T, /*row_off=*/0, tail_io)) return false;
        if (run_dspark_tail) {
            stage_mb_mega_dspark_seeds(bank, out_mp_rows, tail_io->n_seed_stages, tail_io->seed_stages, tail_io);
        }
    }
    if (barrier) barrier();
    return true;
}

bool dsv41_rank_engine::run_mb_mega_verify_mp_worker(int bank, int batch_b, int req_rows, uint16_t * shm_emb_bf16,
                                                     const std::vector<dsv41_batched_seq_item> & items, int context_len,
                                                     bool run_tails, bool run_dspark_tail,
                                                     const std::function<void()> & barrier,
                                                     int & out_lm_rows, int & out_mp_rows,
                                                     const mb_tail_io * tail_io) {
    const int mi = mb_mode_to_idx(req_rows);
    const int bi = mb_batch_to_idx(batch_b);
    if (mi < 0 || bi < 0 || !mega_verify_ || !mega_verify_->loaded[(size_t) mi][(size_t) bi]) return false;
    if (!build_mb_mega_verify_plan(mi, bi)) return false;

    rt_.bind_thread(0);
    if (!prepare_mb_mega_verify_step(mi, bi, shm_emb_bf16, items, context_len)) return false;

    // 1x barrier + clear Mega-Kernel HW signal slots 8..17 + 1x barrier before firing 40L async.
    if (barrier) barrier();
    if (!rt_.clear_neulink_mega_signals()) return false;
    if (barrier) barrier();

    // Fire all 40 layers asynchronously (0 host sync; P-02 RecordEvent/StreamWaitEvent handled in execute_raw).
    const auto & calls = mega_verify_->layer_calls[(size_t) mi][(size_t) bi];
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        const auto & c = calls[(size_t) l];
        if (!c.handle || !rt_.execute_raw(*c.handle, c.group, c.inputs.data(), c.inputs.size(),
                                          c.outputs.data(), c.outputs.size(), cfg_.async_stream)) {
            std::fprintf(stderr, "[dsv41-mega] ERROR: Mega-Verify execute_raw failed rank=%d B=%d V%d layer=%d\n",
                         shard_rank(0), batch_b, req_rows, l);
            rt_.shmem_dump_signals(shard_rank(0), "mb_mega_exec_fail");
            return false;
        }
    }
    if (!rt_.sync(0)) {
        rt_.shmem_dump_signals(shard_rank(0), "mb_mega_sync_fail");
        return false;
    }

    const auto & mb = mega_verify_->bufs[(size_t) mi][(size_t) bi];
    if (!commit_mb_verify_carry(rt_, mb, items, slot_verify_carry_, slot_carry_state_, cfg_.async_stream)) {
        return false;
    }

    out_lm_rows = mb.total_rows;
    out_mp_rows = mb.total_rows;
    return run_tails
        ? gather_and_run_mb_mega_tails(mi, bi, bank, shm_emb_bf16, run_dspark_tail, barrier, tail_io, out_lm_rows, out_mp_rows)
        : true;
}

}  // namespace axera

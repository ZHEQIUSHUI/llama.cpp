// Mega-NVFP4 Prefill wave staging & execution (T=2048, T=4096, opt-in T=8192 & T=16384 [16x1024 Attn -> 1x16384 MoE v2]).
#include "dsv41_mega_prefill.h"
#include "dsv41_internal.h"

namespace axera {

bool dsv41_mega_pf_upload_async(mc_device_runtime & rt, void * dst, const void * src, size_t nbytes) {
    if (nbytes == 0) return true;
    if (rt.kind() == mc_backend_kind::HOST_SIM) { std::memcpy(dst, src, nbytes); return true; }
    return rt.memcpy_h2d(0, dst, src, nbytes, /*async=*/true);
}

// Upload only the changed slice of slots_r2/r1 on steady-state sequential chunks (<= 4 KiB vs 512 KiB).
bool dsv41_mega_pf_sync_slots_async(mc_device_runtime & rt, const mc_buffer & dev_buf, std::vector<int32_t> & h_slots,
                                    int & dev_slot, int & dev_live, int & dev_trash,
                                    int sl, int main_base, int trash_val, int new_live, bool full_scan) {
    new_live = std::clamp(new_live, 0, static_cast<int>(h_slots.size()));
    auto up_slice = [&](size_t off_elems, size_t cnt_elems) -> bool {
        return dsv41_mega_pf_upload_async(rt, static_cast<uint8_t *>(dev_buf.ptr) + off_elems * sizeof(int32_t),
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

namespace {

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
    auto up = [&](const mc_buffer & dst, const void * src) { return dsv41_mega_pf_upload_async(rt, dst.ptr, src, dst.bytes); };
    const size_t swa_loc_b   = static_cast<size_t>(DSV41_MEGA_PF_LOCAL_ATTN) * DSV41_SWA_WINDOW * sizeof(int32_t);
    const size_t swa_loc_off = static_cast<size_t>(gr) * swa_loc_b;
    const bool   ok_common   =
        up(pf.positions[step], pf.h_positions[step].data()) && up(pf.valid[step], pf.h_valid[step].data()) &&
        up(pf.cos0[step], pf.h_cos0[step].data()) && up(pf.sin0[step], pf.h_sin0[step].data()) &&
        up(pf.cos12[step], pf.h_cos12[step].data()) && up(pf.sin12[step], pf.h_sin12[step].data()) &&
        (!swa_dirty || (up(pf.swa_write_slots[step], pf.h_swa_write[step].data()) &&
                        up(pf.swa_topk_lengths[step], pf.h_swa_lens[step].data()) &&
                        dsv41_mega_pf_upload_async(rt, static_cast<uint8_t *>(pf.swa_page_indices[step].ptr) + swa_loc_off,
                                                   pf.h_swa_pages_local[step].data(), swa_loc_b))) &&
        dsv41_mega_pf_sync_slots_async(rt, pf.slots_r2[step], pf.h_slots_r2[step],
                                       pf.dev_r2_slot[(size_t) step], pf.dev_r2_live[(size_t) step], pf.dev_r2_trash[(size_t) step],
                                       sl, main_base2, trash_r2, sub_live_r2, /*full_scan=*/true) &&
        up(pf.valid_lengths_r2[step], pf.h_vlen_r2[step].data()) && up(pf.extra_topk_lengths_r2[step], pf.h_extra_r2[step].data()) &&
        up(pf.ccos_r2[step], pf.h_ccos_r2[step].data()) && up(pf.csin_r2[step], pf.h_csin_r2[step].data()) &&
        up(pf.comp_write_slots_r2[step], pf.h_cw_slots_r2[step].data()) && up(pf.comp_write_valid_r2[step], pf.h_cw_valid_r2[step].data()) &&
        up(pf.tail_row[step], &pf.h_tail_row[(size_t) step]) && up(pf.tail_peer[step], &pf.h_tail_peer[(size_t) step]) &&
        up(pf.comp_write_slots_r1[step], pf.h_cw_slots_r1[step].data()) && up(pf.comp_write_valid_r1[step], pf.h_cw_valid_r1[step].data());
    if (!ok_common || skip_r1_scan_upload) return ok_common;
    return dsv41_mega_pf_sync_slots_async(rt, pf.slots_r1[step], pf.h_slots_r1[step],
                                          pf.dev_r1_slot[(size_t) step], pf.dev_r1_live[(size_t) step], pf.dev_r1_trash[(size_t) step],
                                          sl, main_base1, trash_r1, sub_live_r1, need_r1_scan) &&
           up(pf.valid_lengths_r1[step], pf.h_vlen_r1[step].data()) &&
           up(pf.extra_topk_lengths_r1[step], pf.h_extra_r1[step].data()) &&
           up(pf.block_counts_r1[step], pf.h_bcnt_r1[step].data());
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

bool stage_mega_pf_embeddings_async(mc_device_runtime & rt, int gr, int n_valid, int n_steps,
                                    const uint16_t * emb_bf16,
                                    const std::array<dsv41_kernel_call, DSV41_MEGA_PF_MAX_BCAST_SLABS> & emb_bcast4_calls,
                                    dsv41_mega_prefill_bufs & pf) {
    const size_t h = DSV41_HIDDEN, h_b = h * sizeof(uint16_t), loc = DSV41_MEGA_PF_LOCAL_ATTN, sub_b = loc * h_b;
    const int    n_slabs = std::clamp(n_steps / DSV41_MEGA_PF_SUB_STEPS, 1, DSV41_MEGA_PF_MAX_BCAST_SLABS);
    bool         use_bcast = true;
    for (int i = 0; i < n_slabs; ++i) {
        if (emb_bcast4_calls[(size_t) i].handle == nullptr) { use_bcast = false; break; }
    }
    if (use_bcast) {
        if (emb_bf16 && n_valid == n_steps * DSV41_MEGA_PF_SUB_ROWS) {
            for (int s = 0; s < n_steps; ++s) {
                const uint16_t * src = emb_bf16 + static_cast<size_t>(s * DSV41_MEGA_PF_SUB_ROWS + gr * (int) loc) * h;
                if (!dsv41_mega_pf_upload_async(rt, static_cast<uint8_t *>(pf.emb_in.ptr) + (size_t) s * sub_b, src, sub_b)) return false;
            }
        } else {
            const size_t need_el = static_cast<size_t>(n_steps) * loc * h;
            std::fill(pf.h_emb_local.begin(), pf.h_emb_local.begin() + (ptrdiff_t) need_el, 0);
            for (int s = 0; emb_bf16 && s < n_steps; ++s) {
                const int rank_base = s * DSV41_MEGA_PF_SUB_ROWS + gr * (int) loc;
                const int cnt       = std::clamp(n_valid - rank_base, 0, (int) loc);
                if (cnt > 0) std::memcpy(pf.h_emb_local.data() + (size_t) s * loc * h, emb_bf16 + (size_t) rank_base * h, (size_t) cnt * h_b);
            }
            if (!dsv41_mega_pf_upload_async(rt, pf.emb_in.ptr, pf.h_emb_local.data(), (size_t) n_steps * sub_b)) return false;
        }
        for (int i = 0; i < n_slabs; ++i) {
            const auto & ec = emb_bcast4_calls[(size_t) i];
            if (!rt.execute_raw(*ec.handle, ec.group, ec.inputs.data(), ec.inputs.size(),
                                ec.outputs.data(), ec.outputs.size(), /*async=*/true)) return false;
        }
        return true;
    }
    for (int s = 0; s < n_steps; ++s) {
        auto & h_res = pf.h_res_local[(size_t) s];
        std::fill(h_res.begin(), h_res.end(), 0);
        const int rank_base = s * DSV41_MEGA_PF_SUB_ROWS + gr * (int) loc;
        for (int lr = 0; emb_bf16 && lr < (int) loc && (rank_base + lr) < n_valid; ++lr) {
            const uint16_t * src  = emb_bf16 + (size_t) (rank_base + lr) * h;
            uint16_t *       dst0 = h_res.data() + (size_t) lr * DSV41_HC_STREAMS * h;
            for (int st = 0; st < DSV41_HC_STREAMS; ++st) std::memcpy(dst0 + (size_t) st * h, src, h_b);
        }
        if (!dsv41_mega_pf_upload_async(rt, pf.res_a[s].ptr, h_res.data(), pf.res_a[s].bytes)) return false;
    }
    return true;
}

const dsv41_kernel_call & select_mega_pf_attn_call(
    const dsv41_mega_prefill_state & st, int layer, int step, int n_steps, bool is_ced_l20) {
    if (is_ced_l20 && st.has_l20_pub_kv) {
        if (n_steps == DSV41_MEGA_PF_SUB_STEPS_16384) return st.l20_pub_kv_16384_calls[(size_t) step];
        if (n_steps == DSV41_MEGA_PF_SUB_STEPS_8192)  return st.l20_pub_kv_8192_calls[(size_t) step];
        if (n_steps == DSV41_MEGA_PF_SUB_STEPS_4096)  return st.l20_pub_kv_4096_calls[(size_t) step];
        return st.l20_pub_kv_calls[(size_t) step];
    }
    if (n_steps == DSV41_MEGA_PF_SUB_STEPS_16384) return st.attn_16384_calls[(size_t) layer][(size_t) step];
    if (n_steps == DSV41_MEGA_PF_SUB_STEPS_8192)  return st.attn_8192_calls[(size_t) layer][(size_t) step];
    if (n_steps == DSV41_MEGA_PF_SUB_STEPS_4096)  return st.attn_4096_calls[(size_t) layer][(size_t) step];
    return st.attn_calls[(size_t) layer][(size_t) step];
}

const dsv41_kernel_call & select_mega_pf_moe_call(
    const dsv41_mega_prefill_state & st, int layer, int n_steps) {
    if (n_steps == DSV41_MEGA_PF_SUB_STEPS_16384) return st.moe_16384_calls[(size_t) layer];
    if (n_steps == DSV41_MEGA_PF_SUB_STEPS_8192)  return st.moe_8192_calls[(size_t) layer];
    if (n_steps == DSV41_MEGA_PF_SUB_STEPS_4096)  return st.moe_4096_calls[(size_t) layer];
    return st.moe_calls[(size_t) layer];
}

}  // namespace

bool dsv41_rank_engine::prepare_mega_prefill_chunk(int slot_id, int start_pos, const uint16_t * emb_bf16,
                                                   int n_valid, int n_steps, int context_len, bool ced_enc_only) {
    auto &       pf         = mega_prefill_->bufs;
    const auto & ka         = kv_all_[0];
    const int    sl         = std::clamp(slot_id, 0, ka.total_slots - 1), gr = shard_rank(0);
    const int    chunk_rows = n_steps * DSV41_MEGA_PF_SUB_ROWS;
    ensure_rope_tables(std::max(context_len + 64, start_pos + chunk_rows + 64));

    const int swa_base   = sl * DSV41_SWA_RING_SLOTS, swa_trash = ka.total_slots * DSV41_SWA_RING_SLOTS;
    const int cap_r2     = dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, 2);
    const int cap_r1     = dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, 1);
    const int main_base2 = sl * cap_r2, main_base1 = sl * cap_r1;
    const int trash_r2   = ka.total_slots * cap_r2, trash_r1 = ka.total_slots * cap_r1;
    if ((start_pos + n_valid) / 2 > pf.slot_cap_r2) return false;
    if (!ced_enc_only && (start_pos + n_valid) > pf.slot_cap_r1) return false;
    if (!stage_mega_pf_embeddings_async(rt_, gr, n_valid, n_steps, emb_bf16, mega_prefill_->emb_bcast4_calls, pf)) return false;

    const bool skip_r1_scan_upload = ced_enc_only && mega_prefill_->has_l20_pub_kv;
    const bool need_r1_scan        = !ced_enc_only;
    for (int step = 0; step < n_steps; ++step) {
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

bool dsv41_rank_engine::stage_mega_prefill_ced_dec_tail(int gr, int n_valid, int dec_tail_req, int n_steps,
                                                        uint8_t * shm_u8, const std::function<void()> & barrier) {
    const auto & pf        = mega_prefill_->bufs;
    const size_t h         = static_cast<size_t>(cfg_.hidden), h_b = h * sizeof(uint16_t);
    const int    local_moe = n_steps * DSV41_MEGA_PF_LOCAL_ATTN;
    const int    k_tail    = std::min(dec_tail_req, std::min(n_valid, 128)), t0 = n_valid - k_tail;
    const size_t res_rb    = DSV41_HC_STREAMS * h_b, pre_rb = DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_rb    = DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t off_ar    = (size_t) k_tail * res_rb, off_pre = off_ar + (size_t) k_tail * h_b;
    const size_t off_pst   = off_pre + (size_t) k_tail * pre_rb, off_cmb = off_pst + (size_t) k_tail * pre_rb;
    auto d2h_async = [&](void * dst, const void * src, size_t nb) -> bool {
        if (nb == 0) return true;
        if (rt_.kind() == mc_backend_kind::HOST_SIM) { std::memcpy(dst, src, nb); return true; }
        return rt_.memcpy_d2h(0, dst, src, nb, /*async=*/true);
    };
    bool any_d2h = false;
    for (int step = 0; step < n_steps; ++step) {
        const int rank_beg = step * DSV41_MEGA_PF_SUB_ROWS + gr * DSV41_MEGA_PF_LOCAL_ATTN;
        const int seg_beg  = std::max(t0, rank_beg), seg_end = std::min(n_valid, rank_beg + DSV41_MEGA_PF_LOCAL_ATTN);
        if (seg_beg >= seg_end) continue;
        const size_t cnt   = static_cast<size_t>(seg_end - seg_beg), lr0 = static_cast<size_t>(seg_beg - rank_beg);
        const size_t d_off = static_cast<size_t>(seg_beg - t0);
        const size_t m_row = static_cast<size_t>(gr) * (size_t) local_moe + static_cast<size_t>(step) * DSV41_MEGA_PF_LOCAL_ATTN + lr0;
        if (!d2h_async(shm_u8 + d_off * res_rb,           static_cast<uint8_t *>(pf.res_a[step].ptr)         + lr0 * res_rb, cnt * res_rb) ||
            !d2h_async(shm_u8 + off_ar  + d_off * h_b,    static_cast<uint8_t *>(rt_.shmem_moe_partial())    + m_row * h_b,  cnt * h_b) ||
            !d2h_async(shm_u8 + off_pre + d_off * pre_rb, static_cast<uint8_t *>(pf.m_next_pre[0][step].ptr) + lr0 * pre_rb, cnt * pre_rb) ||
            !d2h_async(shm_u8 + off_pst + d_off * pre_rb, static_cast<uint8_t *>(pf.m_post[0][step].ptr)     + lr0 * pre_rb, cnt * pre_rb) ||
            !d2h_async(shm_u8 + off_cmb + d_off * cmb_rb, static_cast<uint8_t *>(pf.m_comb[0][step].ptr)     + lr0 * cmb_rb, cnt * cmb_rb)) return false;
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

bool dsv41_rank_engine::run_mega_prefill_2048_mp_worker(int slot_id, int start_pos, uint16_t * shm_emb_bf16,
                                                        int context_len, bool ced_enc_only,
                                                        const std::function<void()> & barrier, int sp4_flags) {
    const bool use_t16384 = (sp4_flags & DSV41_SP4_FLAG_MEGA_T16384) != 0;
    const bool use_t8192  = !use_t16384 && ((sp4_flags & DSV41_SP4_FLAG_MEGA_T8192) != 0);
    const bool use_t4096  = !use_t16384 && !use_t8192 && ((sp4_flags & DSV41_SP4_FLAG_MEGA_T4096) != 0);
    const bool mode_ready = use_t16384 ? mega_prefill_16384_ready(ced_enc_only)
                          : (use_t8192 ? mega_prefill_8192_ready(ced_enc_only)
                          : (use_t4096 ? mega_prefill_4096_ready(ced_enc_only) : mega_prefill_ready(ced_enc_only)));
    if (!mode_ready || !build_mega_prefill_plan()) return false;
    const bool sp4_is_last = (sp4_flags & 2) != 0;
    const int  n_steps     = use_t16384 ? DSV41_MEGA_PF_SUB_STEPS_16384
                           : (use_t8192 ? DSV41_MEGA_PF_SUB_STEPS_8192
                           : (use_t4096 ? DSV41_MEGA_PF_SUB_STEPS_4096 : DSV41_MEGA_PF_SUB_STEPS));
    const int  chunk_rows   = n_steps * DSV41_MEGA_PF_SUB_ROWS;
    const int  n_valid_req  = (sp4_flags >> 8) & 0xFFF, dec_tail_req = (sp4_flags >> 20) & 0xFF;
    const int  n_valid      = (n_valid_req > 0 && n_valid_req <= chunk_rows) ? n_valid_req : chunk_rows;
    const bool has_l20      = mega_prefill_->has_l20_pub_kv || mega_prefill_->has_l20_pub;
    const int  n_run_l      = ced_enc_only ? (has_l20 ? 21 : 20) : DSV41_LAYERS;

    rt_.bind_thread(0);
    if (!prepare_mega_prefill_chunk(slot_id, start_pos, shm_emb_bf16, n_valid, n_steps, context_len, ced_enc_only)) return false;
    if (barrier) barrier();
    if (!rt_.clear_neulink_mega_signals()) return false;
    if (barrier) barrier();

    const int  sl             = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const int  last_live_step = std::clamp((n_valid - 1) / DSV41_MEGA_PF_SUB_ROWS, 0, n_steps - 1);
    const bool carry_mid_step = (last_live_step < n_steps - 1);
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
        for (int step = 0; step < n_steps; ++step) {
            const auto & ac = select_mega_pf_attn_call(*mega_prefill_, l, step, n_steps, is_ced_l20);
            if (!ac.handle || !rt_.execute_raw(*ac.handle, ac.group, ac.inputs.data(), ac.inputs.size(),
                                               ac.outputs.data(), ac.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41-mega] ERROR: Mega-Prefill Attn failed rank=%d T=%d L=%d step=%d\n",
                             shard_rank(0), chunk_rows, l, step);
                rt_.shmem_dump_signals(shard_rank(0), "mega_pf_attn_fail");
                return false;
            }
            if (carry_mid_step && step == last_live_step && full_fi >= 0 && !save_carry_fi(full_fi)) return false;
        }
        if (is_ced_l20) continue;
        const auto & mc = select_mega_pf_moe_call(*mega_prefill_, l, n_steps);
        if (!mc.handle || !rt_.execute_raw(*mc.handle, mc.group, mc.inputs.data(), mc.inputs.size(),
                                           mc.outputs.data(), mc.outputs.size(), cfg_.async_stream)) {
            std::fprintf(stderr, "[dsv41-mega] ERROR: Mega-Prefill MoE failed rank=%d T=%d L=%d\n", shard_rank(0), chunk_rows, l);
            rt_.shmem_dump_signals(shard_rank(0), "mega_pf_moe_fail");
            return false;
        }
    }
    if (!rt_.sync(0)) { rt_.shmem_dump_signals(shard_rank(0), "mega_pf_sync_fail"); return false; }
    if (!carry_mid_step) {
        for (int fi = 0; fi < 3; ++fi) { if (!save_carry_fi(fi)) return false; }
        if (cfg_.async_stream && !rt_.sync(0)) return false;
    }
    if (sp4_is_last && ced_enc_only && dec_tail_req > 0) {
        if (!stage_mega_prefill_ced_dec_tail(shard_rank(0), n_valid, dec_tail_req, n_steps,
                                             reinterpret_cast<uint8_t *>(shm_emb_bf16), barrier)) return false;
    }
    const int last_pos = start_pos + n_valid - 1;
    slot_carry_state_[(size_t) sl] = { last_pos, 1, last_pos, true };
    return true;
}

}  // namespace axera

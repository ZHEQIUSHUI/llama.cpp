#include "dsv41_internal.h"

namespace axera {

namespace {

constexpr size_t kSp4ChunkRows     = 256u;
constexpr size_t kSp4FullSwaBytes  = 256u * 512u;
constexpr size_t kSp4FullScBytes   = 256u * 16u;
constexpr size_t kSp4PerLayerSwaB  = kSp4FullSwaBytes + kSp4FullScBytes;
constexpr size_t kSp4C2cLayerStepB = 14u * 5120u * 2u;  // 143,360 B/layer (8 KiB slack >= 4 KiB carry)
constexpr size_t kSp4ShiftHalfB    = 14u * 5120u * 2u;
constexpr size_t kSp4AgRankB       = 32u * 5120u * 2u;

inline void * byte_off(void * p, size_t off) {
    return static_cast<uint8_t *>(p) + off;
}

size_t kernel_input_bytes(const mc_kernel_handle * kh, const char * name) {
    if (!kh) return 0;
    for (size_t i = 0; i < kh->input_names.size() && i < kh->input_bytes.size(); ++i) {
        if (kh->input_names[i] == name) return kh->input_bytes[i];
    }
    return 0;
}

bool exec_sp4_call(mc_device_runtime & rt, const dsv41_kernel_call & kc, bool async_stream) {
    return kc.handle != nullptr &&
           rt.execute_raw(*kc.handle, kc.group, kc.inputs.data(), kc.inputs.size(),
                          kc.outputs.data(), kc.outputs.size(), async_stream);
}

void sync_sp4_swa_shadow(mc_device_runtime & rt, dsv41_persistent_kv_pool & ka_p,
                         bool to_shadow, int n_layers, bool async_stream) {
    if (!ka_p.allocated || !ka_p.sb_swa_scale[0].ptr) return;
    for (int li = 0; li < n_layers; ++li) {
        int idx_in = 0;
        const int g = dsv41_find_sb_group(li, idx_in);
        if (g < 0 || idx_in == 0) continue;
        auto &    e  = ka_p.layers[li];
        uint8_t * pp = static_cast<uint8_t *>(ka_p.sb_swa_scale[(size_t) g].ptr) + (size_t) idx_in * e.swa_scale.bytes;
        if (e.swa_scale.ptr && e.swa_scale.ptr != pp) {
            rt.memcpy_d2d(0, to_shadow ? e.swa_scale.ptr : pp, to_shadow ? pp : e.swa_scale.ptr,
                          e.swa_scale.bytes, async_stream);
        }
    }
    if (async_stream) rt.sync(0);
}

void copy_sp4_src_kv_planes(mc_device_runtime & rt, const dsv41_layer_kv_entry & ly,
                            uint8_t * sym_slice, size_t m_b, size_t ms_b, size_t i_b,
                            size_t row0, size_t n_rows, bool to_sym, bool async_stream) {
    auto xfer = [&](void * kv_base, size_t row_bytes, size_t sym_off) {
        uint8_t * kv_p = static_cast<uint8_t *>(kv_base) + row0 * row_bytes;
        uint8_t * sy_p = sym_slice + sym_off;
        rt.memcpy_d2d(0, to_sym ? sy_p : kv_p, to_sym ? kv_p : sy_p, n_rows * row_bytes, async_stream);
    };
    xfer(ly.main.ptr,        256u, 0u);
    xfer(ly.main_scale.ptr,   32u, m_b);
    xfer(ly.index.ptr,        64u, m_b + ms_b);
    xfer(ly.index_scale.ptr,   4u, m_b + ms_b + i_b);
}

// Transfer 20L (1 pass) or 40L (2 passes x 20L) chunk-end SWA halo over pure 2-stream NeuLink C2C.
// On final chunks (to_all=true), packs verify_carry[0..2] in the 8 KiB slack of layers 0..2 on pass 0.
bool transfer_sp4_end_swa_c2c(
    mc_device_runtime & rt, dsv41_persistent_kv_pool & ka_p, uint8_t * sym_u8,
    const dsv41_kernel_call & c2c_call, const std::array<mc_buffer, 3> & verify_carry,
    const std::vector<std::array<std::array<mc_buffer, 3>, DSV41_MAX_SLOTS>> & slot_carry,
    int gr, int sl, int n_bcast_l, size_t last_c_row, bool to_all, bool async_stream) {
    const size_t swa_slot_off = (size_t) sl * 256u;
    for (int l0 = 0; l0 < n_bcast_l; l0 += 20) {
        const int  cnt        = std::min(20, n_bcast_l - l0);
        const bool pack_carry = to_all && (l0 == 0);
        if (gr == 3) {
            for (int i = 0; i < cnt; ++i) {
                const auto & ly  = ka_p.layers[l0 + i];
                uint8_t *    dst = sym_u8 + (size_t) i * kSp4C2cLayerStepB;
                rt.memcpy_d2d(0, dst, static_cast<uint8_t *>(ly.swa.ptr) + swa_slot_off * 512u, kSp4FullSwaBytes, async_stream);
                rt.memcpy_d2d(0, dst + kSp4FullSwaBytes, static_cast<uint8_t *>(ly.swa_scale.ptr) + swa_slot_off * 16u, kSp4FullScBytes, async_stream);
            }
            for (int fi = 0; pack_carry && fi < 3; ++fi) {
                const uint8_t * src = static_cast<const uint8_t *>(verify_carry[(size_t) fi].ptr) + last_c_row * DSV41_CARRY_ROW_BYTES;
                rt.memcpy_d2d(0, sym_u8 + (size_t) fi * kSp4C2cLayerStepB + kSp4PerLayerSwaB, src, DSV41_CARRY_ROW_BYTES, async_stream);
            }
        }
        if (!exec_sp4_call(rt, c2c_call, async_stream)) return false;
        if (to_all ? (gr != 3) : (gr == 0)) {
            for (int i = 0; i < cnt; ++i) {
                const auto &    ly  = ka_p.layers[l0 + i];
                const uint8_t * src = sym_u8 + (size_t) i * kSp4C2cLayerStepB;
                rt.memcpy_d2d(0, static_cast<uint8_t *>(ly.swa.ptr) + swa_slot_off * 512u, src, kSp4FullSwaBytes, async_stream);
                rt.memcpy_d2d(0, static_cast<uint8_t *>(ly.swa_scale.ptr) + swa_slot_off * 16u, src + kSp4FullSwaBytes, kSp4FullScBytes, async_stream);
            }
        }
        for (int fi = 0; pack_carry && !slot_carry.empty() && fi < 3; ++fi) {
            rt.memcpy_d2d(0, slot_carry[0][(size_t) sl][(size_t) fi].ptr,
                          sym_u8 + (size_t) fi * kSp4C2cLayerStepB + kSp4PerLayerSwaB, DSV41_CARRY_ROW_BYTES, async_stream);
        }
    }
    if (to_all) sync_sp4_swa_shadow(rt, ka_p, false, n_bcast_l, async_stream);
    return !async_stream || rt.sync(0);
}

// Broadcast final SWA ring + verify_carry when a single final partial chunk ends on rank last_gr < 3.
bool broadcast_sp4_partial_last_gr_swa(
    mc_device_runtime & rt, dsv41_persistent_kv_pool & ka_p, uint8_t * shm_u8,
    const std::array<mc_buffer, 3> & verify_carry,
    const std::vector<std::array<std::array<mc_buffer, 3>, DSV41_MAX_SLOTS>> & slot_carry,
    int gr, int last_gr, int sl, int n_bcast_l, size_t last_c_row,
    bool async_stream, const std::function<void()> & barrier) {
    const size_t swa_slot_off = (size_t) sl * 256u;
    const size_t carry_off    = (size_t) n_bcast_l * kSp4PerLayerSwaB;
    if (async_stream && !rt.sync(0)) return false;
    barrier();
    if (gr == last_gr) {
        for (int l = 0; l < n_bcast_l; ++l) {
            uint8_t * dst = shm_u8 + (size_t) l * kSp4PerLayerSwaB;
            rt.memcpy_d2h(0, dst, static_cast<uint8_t *>(ka_p.layers[l].swa.ptr) + swa_slot_off * 512u, kSp4FullSwaBytes, async_stream);
            rt.memcpy_d2h(0, dst + kSp4FullSwaBytes, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u, kSp4FullScBytes, async_stream);
        }
        for (int fi = 0; fi < 3; ++fi) {
            const uint8_t * src = static_cast<const uint8_t *>(verify_carry[(size_t) fi].ptr) + last_c_row * DSV41_CARRY_ROW_BYTES;
            rt.memcpy_d2h(0, shm_u8 + carry_off + (size_t) fi * DSV41_CARRY_ROW_BYTES, src, DSV41_CARRY_ROW_BYTES, async_stream);
        }
        if (async_stream && !rt.sync(0)) return false;
    }
    barrier();
    if (gr != last_gr) {
        for (int l = 0; l < n_bcast_l; ++l) {
            const uint8_t * src = shm_u8 + (size_t) l * kSp4PerLayerSwaB;
            rt.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa.ptr) + swa_slot_off * 512u, src, kSp4FullSwaBytes, async_stream);
            rt.memcpy_h2d(0, static_cast<uint8_t *>(ka_p.layers[l].swa_scale.ptr) + swa_slot_off * 16u, src + kSp4FullSwaBytes, kSp4FullScBytes, async_stream);
        }
    }
    for (int fi = 0; !slot_carry.empty() && fi < 3; ++fi) {
        rt.memcpy_h2d(0, slot_carry[0][(size_t) sl][(size_t) fi].ptr,
                      shm_u8 + carry_off + (size_t) fi * DSV41_CARRY_ROW_BYTES, DSV41_CARRY_ROW_BYTES, async_stream);
    }
    if (async_stream && !rt.sync(0)) return false;
    sync_sp4_swa_shadow(rt, ka_p, false, n_bcast_l, async_stream);
    barrier();
    return true;
}

}  // namespace

bool dsv41_rank_engine::sp4_prefill_2048_ready() const {
    if (const char * sp4_env = std::getenv("GGML_AXERA_DSV41_SP4_PREFILL"); sp4_env && sp4_env[0] == 0) return false;
    if (!ready_ || resolved_.empty() || !rt_.shmem_active() || shard_world() != 4) return false;
    const auto & rk = resolved_[0];
    if (!rk.moe_macro_2048_sp4 || !rk.neulink_add_even_2048 ||
        !rk.sp4_kv_append_swa || !rk.sp4_kv_append_full || !rk.sp4_kv_append_publish ||
        !rk.sp4_c2c_shift || !rk.sp4_c2c_ag_320k || !rk.sp4_c2c_r3_to_r0 || !rk.sp4_c2c_r3_to_all) {
        return false;
    }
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
        if (!k_at || std::find(k_at->input_names.begin(), k_at->input_names.end(), "m_hc") == k_at->input_names.end()) {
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
    return mega_prefill_ready(/*ced_only=*/dsv41_ced_env_enabled()) || sp4_prefill_2048_ready();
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
    constexpr int kMacroRows = 2048;
    constexpr int kChunkRows = (int) kSp4ChunkRows;
    const size_t  full_bytes = (size_t) kMacroRows * (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t  res_bytes  = (size_t) DSV41_HC_STREAMS * full_bytes;
    const size_t  pre_bytes  = (size_t) kMacroRows * DSV41_HC_STREAMS * sizeof(float);
    const size_t  comb_bytes = (size_t) kMacroRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t  c_i32      = (size_t) kChunkRows * sizeof(int32_t);
    const size_t  c_rot      = (size_t) kChunkRows * 32u * sizeof(float);
    if ((int) macro_2048_bufs_.size() < cfg_.world) macro_2048_bufs_.resize((size_t) cfg_.world);
    const std::vector<uint8_t> ones_2048((size_t) kMacroRows, 1u);
    for (int r = 0; r < cfg_.world; ++r) {
        ensure_ar_host_ptr(r, (size_t) kMacroRows * (size_t) cfg_.hidden);
        auto & mb = macro_2048_bufs_[(size_t) r];
        if (mb.allocated) continue;
        mb.residual     = rt_.alloc(r, res_bytes);
        mb.residual_alt = rt_.alloc(r, res_bytes);
        if (rt_.shmem_active() && rt_.shmem_attn_partial() && rt_.shmem_moe_partial() && full_bytes <= rt_.shmem_partial_bytes()) {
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
        mb.mhc_pre_a    = rt_.alloc(r, pre_bytes);  mb.mhc_pre_b  = rt_.alloc(r, pre_bytes);
        mb.mhc_post_a   = rt_.alloc(r, pre_bytes);  mb.mhc_post_b = rt_.alloc(r, pre_bytes);
        mb.mhc_comb_a   = rt_.alloc(r, comb_bytes); mb.mhc_comb_b = rt_.alloc(r, comb_bytes);
        mb.valid_mask   = rt_.alloc(r, (size_t) kMacroRows);
        mb.selected     = rt_.alloc(r, (size_t) kMacroRows * 512u * sizeof(int32_t));
        mb.blocks       = rt_.alloc(r, (size_t) kMacroRows * 2048u * sizeof(int32_t));
        if (!mb.residual.ptr || !mb.residual_alt.ptr || !mb.attn_full.ptr || !mb.moe_partial.ptr ||
            !mb.ar_recv.ptr || !mb.tmp_x.ptr || !mb.tmp_q.ptr || !mb.selected.ptr || !mb.blocks.ptr) return false;
        if (rt_.kind() == mc_backend_kind::HOST_SIM) std::memset(mb.valid_mask.ptr, 1, (size_t) kMacroRows);
        else rt_.memcpy_h2d(r, mb.valid_mask.ptr, ones_2048.data(), ones_2048.size(), false);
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
                mr.positions       = mk(c_i32, kI32Aln); mr.valid_lengths   = mk(c_i32, kI32Aln);
                mr.block_counts    = mk(c_i32, kI32Aln); mr.swa_base        = mk(c_i32, kI32Aln);
                mr.swa_write_dest  = mk(c_i32, kI32Aln); mr.main_base       = mk(c_i32, kI32Aln);
                mr.pair_a_idx      = mk(c_i32, kI32Aln); mr.pair_b_idx      = mk(c_i32, kI32Aln);
                mr.main_write_dest = mk(c_i32, kI32Aln); mr.cos             = mk(c_rot, kRotAln);
                mr.sin             = mk(c_rot, kRotAln); mr.ccos            = mk(c_rot, kRotAln);
                mr.csin            = mk(c_rot, kRotAln);
            }
        }
        mb.allocated = true;
    }
    return true;
}

bool dsv41_rank_engine::run_macro_prefill_2048_all_ranks_slot(int slot_id, int start_pos,
                                                              const uint16_t * emb_2048_bf16, int context_len,
                                                              comm_group & comm, multichip_scheduler & sched,
                                                              bool in_graph_comm, bool ced_enc_only, int sp4_flags) {
    (void) comm; (void) sched;
    if (!mp_active() || !emb_2048_bf16) return false;
    return mp_->run_macro_prefill_2048_all_ranks_slot(slot_id, start_pos, emb_2048_bf16, context_len,
                                                      in_graph_comm, ced_enc_only, sp4_flags);
}

bool dsv41_rank_engine::ensure_sp4_2048_resources() {
    if (!sp4_prefill_2048_ready() || !ensure_macro_2048_resources()) return false;
    const size_t h_b    = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t swa_b  = kv_all_[0].layers[0].swa.bytes;
    const size_t swas_b = kv_all_[0].layers[0].swa_scale.bytes;
    if ((int) sp4_2048_bufs_.size() < cfg_.world)  sp4_2048_bufs_.resize((size_t) cfg_.world);
    if ((int) sp4_2048_plans_.size() < cfg_.world) sp4_2048_plans_.resize((size_t) cfg_.world);
    if ((int) sp4_1024_plans_.size() < cfg_.world) sp4_1024_plans_.resize((size_t) cfg_.world);
    const std::vector<uint8_t> zeros_512(512u * h_b, 0u);
    const size_t init_pre_b  = 512u * DSV41_HC_STREAMS * sizeof(float);
    const size_t init_comb_b = 512u * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    std::vector<float> z_post(512u * DSV41_HC_STREAMS, 0.0f);
    std::vector<float> i_pre(512u * DSV41_HC_STREAMS, 0.0f);
    std::vector<float> i_comb(512u * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
    for (size_t t = 0; t < 512u; ++t) {
        i_pre[t * DSV41_HC_STREAMS] = 1.0f;
        for (size_t d = 0; d < DSV41_HC_STREAMS; ++d) {
            i_comb[(t * DSV41_HC_STREAMS + d) * DSV41_HC_STREAMS + d] = 1.0f;
        }
    }
    for (int r = 0; r < cfg_.world; ++r) {
        auto & sb = sp4_2048_bufs_[(size_t) r];
        if (sb.allocated) continue;
        sb.swa_scratch       = rt_.alloc(r, swa_b);
        sb.swa_scale_scratch = rt_.alloc(r, swas_b);
        sb.zero_512          = rt_.alloc(r, 512u * h_b);
        sb.dummy_res         = rt_.alloc(r, kSp4ChunkRows * DSV41_HC_STREAMS * h_b);
        sb.dummy_pre         = rt_.alloc(r, kSp4ChunkRows * DSV41_HC_STREAMS * sizeof(float));
        sb.dummy_post        = rt_.alloc(r, kSp4ChunkRows * DSV41_HC_STREAMS * sizeof(float));
        sb.dummy_comb        = rt_.alloc(r, kSp4ChunkRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float));
        sb.tmp_q_rep         = rt_.alloc(r, kSp4ChunkRows * 32768u * sizeof(uint16_t));
        sb.init_mhc_post     = rt_.alloc(r, init_pre_b);
        sb.init_mhc_pre      = rt_.alloc(r, init_pre_b);
        sb.init_mhc_comb     = rt_.alloc(r, init_comb_b);
        if (!sb.swa_scratch.ptr || !sb.swa_scale_scratch.ptr || !sb.zero_512.ptr || !sb.dummy_res.ptr || !sb.tmp_q_rep.ptr ||
            !sb.init_mhc_post.ptr || !sb.init_mhc_pre.ptr || !sb.init_mhc_comb.ptr) return false;
        auto init_up = [&](const mc_buffer & dst, const void * src, size_t nbytes) {
            if (rt_.kind() == mc_backend_kind::HOST_SIM) std::memcpy(dst.ptr, src, nbytes);
            else rt_.memcpy_h2d(r, dst.ptr, src, nbytes, false);
        };
        init_up(sb.zero_512, zeros_512.data(), zeros_512.size());
        init_up(sb.init_mhc_post, z_post.data(), init_pre_b);
        init_up(sb.init_mhc_pre,  i_pre.data(),  init_pre_b);
        init_up(sb.init_mhc_comb, i_comb.data(), init_comb_b);
        sb.allocated = true;
    }
    return true;
}

bool dsv41_rank_engine::bind_sp4_layer_chunk_io(
    int l, int gr, int ci, int n_ci, size_t kLocal, size_t h_b,
    const dsv41_layer_spec & lspec, const mc_kernel_handle * k_kv, const mc_kernel_handle * k_at,
    bool pp_odd, dsv41_kernel_call & out_kv, dsv41_kernel_call & out_at) {
    const auto & mb       = macro_2048_bufs_[0];
    const auto & sb       = sp4_2048_bufs_[0];
    const auto & ly       = kv_all_[0].layers[l];
    const auto * rw       = (!weights_.empty() && weights_[0].loaded) ? &weights_[0] : nullptr;
    const int    gc       = n_ci * gr + ci;
    const auto & mr       = mb.meta_chunks[(size_t) gc][(size_t) std::clamp(lspec.ratio, 0, 2)];
    const size_t c_full_b = kSp4ChunkRows * h_b, c_res_b = DSV41_HC_STREAMS * c_full_b;
    const size_t c_pre_b  = kSp4ChunkRows * DSV41_HC_STREAMS * sizeof(float);
    const size_t c_comb_b = kSp4ChunkRows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t c_i32_b  = kSp4ChunkRows * sizeof(int32_t), c_rot_b = kSp4ChunkRows * 32u * sizeof(float);
    const size_t c_sel_b  = kSp4ChunkRows * 512u * sizeof(int32_t), c_blk_b = kSp4ChunkRows * 2048u * sizeof(int32_t);
    const int    fi       = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));
    const bool   is_src   = (lspec.mode == dsv41_layer_mode::FULL || lspec.mode == dsv41_layer_mode::PUBLISH);
    const size_t row_off  = (size_t) ci;
    void * res_in  = pp_odd ? mb.residual_alt.ptr : mb.residual.ptr;
    void * pre_in  = pp_odd ? mb.mhc_pre_b.ptr    : mb.mhc_pre_a.ptr;
    void * post_in = pp_odd ? mb.mhc_post_b.ptr   : mb.mhc_post_a.ptr;
    void * comb_in = pp_odd ? mb.mhc_comb_b.ptr   : mb.mhc_comb_a.ptr;
    void * res_out = pp_odd ? mb.residual.ptr     : mb.residual_alt.ptr;
    void * pre_out = pp_odd ? mb.mhc_pre_a.ptr    : mb.mhc_pre_b.ptr;
    void * post_out= pp_odd ? mb.mhc_post_a.ptr   : mb.mhc_post_b.ptr;
    void * comb_out= pp_odd ? mb.mhc_comb_a.ptr   : mb.mhc_comb_b.ptr;

    std::map<std::string, mc_io_tensor> in_base = {
        { "residual",       { byte_off(res_in,        row_off * c_res_b),  c_res_b  } },
        { "incoming_pre",   { byte_off(pre_in,        row_off * c_pre_b),  c_pre_b  } },
        { "prev_branch",    { byte_off(mb.ar_recv.ptr,(size_t) gc * c_full_b), c_full_b } },
        { "prev_post",      { byte_off(post_in,       row_off * c_pre_b),  c_pre_b  } },
        { "prev_comb",      { byte_off(comb_in,       row_off * c_comb_b), c_comb_b } },
        { "positions",      { mr.positions.ptr, c_i32_b } }, { "cos",            { mr.cos.ptr, c_rot_b } },
        { "sin",            { mr.sin.ptr, c_rot_b } },       { "swa_base",       { mr.swa_base.ptr, c_i32_b } },
        { "swa_write_dest", { mr.swa_write_dest.ptr, c_i32_b } }, { "main_base", { mr.main_base.ptr, c_i32_b } },
        { "pair_a_idx",     { mr.pair_a_idx.ptr, c_i32_b } },     { "pair_b_idx",{ mr.pair_b_idx.ptr, c_i32_b } },
        { "main_write_dest",{ mr.main_write_dest.ptr, c_i32_b } },
        { "ccos",           { mr.ccos.ptr, c_rot_b } },      { "csin",           { mr.csin.ptr, c_rot_b } },
    };
    if (ly.main.ptr) {
        in_base["main"]          = { ly.main.ptr, ly.main.bytes };
        in_base["main_scale"]    = { ly.main_scale.ptr, ly.main_scale.bytes };
        in_base["valid_lengths"] = { mr.valid_lengths.ptr, c_i32_b };
        in_base["selected"]      = { byte_off(mb.selected.ptr, row_off * c_sel_b), c_sel_b };
        in_base["blocks"]        = { byte_off(mb.blocks.ptr,   row_off * c_blk_b), c_blk_b };
    }
    if (ly.index.ptr) {
        in_base["index"]       = { ly.index.ptr, ly.index.bytes };
        in_base["index_scale"] = { ly.index_scale.ptr, ly.index_scale.bytes };
    }
    if (fi >= 0 && ly.carry_pool.ptr) {
        const mc_buffer & cp_b = ly.sb_carry_scratch.ptr ? ly.sb_carry_scratch : ly.carry_pool;
        in_base["carry_pool"]   = { cp_b.ptr, cp_b.bytes };
        in_base["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, kSp4ChunkRows * DSV41_CARRY_ROW_BYTES };
    }
    if (rw) {
        for (const auto & [wn, wb] : rw->attn[l]) if (wb.ptr) in_base[wn] = { wb.ptr, wb.bytes };
    }
    if (is_src || (ci == (n_ci - 1) && gr < 3)) {
        auto in_kv = in_base;
        in_kv["swa"] = { sb.swa_scratch.ptr, sb.swa_scratch.bytes };
        in_kv["swa_scale"] = { sb.swa_scale_scratch.ptr, sb.swa_scale_scratch.bytes };
        std::map<std::string, mc_io_tensor> out_kv_m = {
            { "residual_out", { sb.dummy_res.ptr,  c_res_b  } }, { "next_pre", { sb.dummy_pre.ptr,  c_pre_b  } },
            { "post",         { sb.dummy_post.ptr, c_pre_b  } }, { "comb",     { sb.dummy_comb.ptr, c_comb_b } },
            { "swa",          { sb.swa_scratch.ptr, sb.swa_scratch.bytes } },
            { "swa_scale",    { sb.swa_scale_scratch.ptr, sb.swa_scale_scratch.bytes } },
        };
        if (is_src && ly.main.ptr) {
            out_kv_m["main"] = { ly.main.ptr, ly.main.bytes }; out_kv_m["main_scale"] = { ly.main_scale.ptr, ly.main_scale.bytes };
            out_kv_m["index"] = { ly.index.ptr, ly.index.bytes }; out_kv_m["index_scale"] = { ly.index_scale.ptr, ly.index_scale.bytes };
        }
        if (fi >= 0) out_kv_m["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, kSp4ChunkRows * DSV41_CARRY_ROW_BYTES };
        if (!dsv41_bind_named_io(*k_kv, in_kv, out_kv_m, out_kv, 0)) return false;
    }
    const size_t tq_b  = kSp4ChunkRows * 32768u * sizeof(uint16_t);
    auto         in_at = in_base;
    in_at["swa"] = { ly.swa.ptr, ly.swa.bytes }; in_at["swa_scale"] = { ly.swa_scale.ptr, ly.swa_scale.bytes };
    in_at["tmp_q"] = { sb.tmp_q_rep.ptr, tq_b };
    if (rw) {
        static constexpr const char * kMKeys[4] = { "hc", "base", "gain", "norm" };
        static constexpr const char * kMDsts[4] = { "m_hc", "m_base", "m_gain", "m_norm" };
        for (int mi = 0; mi < 4; ++mi) {
            if (auto it = rw->moe[l].find(kMKeys[mi]); it != rw->moe[l].end() && it->second.ptr) {
                in_at[kMDsts[mi]] = { it->second.ptr, it->second.bytes };
            }
        }
    }
    void * mid_x_slice = byte_off(mb.attn_full.ptr, ((size_t) gr * kLocal + row_off * kSp4ChunkRows) * h_b);
    std::map<std::string, mc_io_tensor> out_at_m = {
        { "residual_out",     { sb.dummy_res.ptr,  c_res_b  } }, { "next_pre", { sb.dummy_pre.ptr,  c_pre_b  } },
        { "post",             { sb.dummy_post.ptr, c_pre_b  } }, { "comb",     { sb.dummy_comb.ptr, c_comb_b } },
        { "partial",          { byte_off(mb.moe_partial.ptr, row_off * c_full_b), c_full_b } },
        { "mid_x_out",        { mid_x_slice, c_full_b } },
        { "ffn_residual_out", { byte_off(res_out,  row_off * c_res_b),  c_res_b  } },
        { "ffn_next_pre",     { byte_off(pre_out,  row_off * c_pre_b),  c_pre_b  } },
        { "ffn_post",         { byte_off(post_out, row_off * c_pre_b),  c_pre_b  } },
        { "ffn_comb",         { byte_off(comb_out, row_off * c_comb_b), c_comb_b } },
        { "swa",              { ly.swa.ptr, ly.swa.bytes } },
        { "swa_scale",        { ly.swa_scale.ptr, ly.swa_scale.bytes } },
        { "tmp_q",            { sb.tmp_q_rep.ptr, tq_b } },
    };
    if (ly.main.ptr) {
        out_at_m["selected"] = { byte_off(mb.selected.ptr, row_off * c_sel_b), c_sel_b };
        out_at_m["blocks"]   = { byte_off(mb.blocks.ptr,   row_off * c_blk_b), c_blk_b };
    }
    if (fi >= 0) out_at_m["verify_carry"] = { mb.verify_carry[(size_t) fi].ptr, kSp4ChunkRows * DSV41_CARRY_ROW_BYTES };
    return dsv41_bind_named_io(*k_at, in_at, out_at_m, out_at, 0);
}

bool dsv41_rank_engine::build_sp4_2048_exec_plan() { return build_sp4_exec_plan_impl(2048, sp4_2048_plans_); }

bool dsv41_rank_engine::build_sp4_1024_exec_plan() {
    if (!sp4_prefill_1024_ready()) return false;
    return build_sp4_exec_plan_impl(1024, sp4_1024_plans_);
}

bool dsv41_rank_engine::build_sp4_exec_plan_impl(int macro_rows, std::vector<sp4_2048_rank_plan> & plans) {
    if (!ensure_sp4_2048_resources() || (macro_rows != 2048 && macro_rows != 1024)) return false;
    const size_t kMacro   = (size_t) macro_rows, kLocal = kMacro / 4u;
    const int    n_ci     = (int) (kLocal / kSp4ChunkRows);
    const size_t h_b      = (size_t) cfg_.hidden * sizeof(uint16_t), m_full_b = kMacro * h_b;
    const int    gr       = shard_rank(0);
    auto &       plan     = plans[0];
    auto &       mb       = macro_2048_bufs_[0];
    const auto & rk       = resolved_[0];
    const auto * rw       = (!weights_.empty() && weights_[0].loaded) ? &weights_[0] : nullptr;

    for (int l = 0; l < DSV41_LAYERS; ++l) {
        auto &                 ls    = plan.layers[(size_t) l];
        const dsv41_layer_spec lspec = dsv41_describe_layer(l);
        const mc_kernel_handle * k_kv = (lspec.mode == dsv41_layer_mode::FULL) ? rk.sp4_kv_append_full
                                      : (lspec.mode == dsv41_layer_mode::PUBLISH ? rk.sp4_kv_append_publish : rk.sp4_kv_append_swa);
        for (int ci = 0; ci < n_ci; ++ci) {
            if (!bind_sp4_layer_chunk_io(l, gr, ci, n_ci, kLocal, h_b, lspec, k_kv, rk.sp4_attn_rep[(size_t) l],
                                         (l & 1) != 0, ls.kv_append[ci], ls.attn_rep[ci])) return false;
        }
        const mc_kernel_handle * k_ag  = (kMacro == 1024u) ? rk.neulink_add_even_1024 : rk.neulink_add_even_2048;
        const mc_kernel_handle * k_moe = (kMacro == 1024u) ? rk.moe_macro_1024_sp4 : rk.moe_macro_2048_sp4;
        if (!k_ag || !k_moe || !bind_neulink_add_call(0, k_ag, mb.attn_full.ptr, m_full_b, ls.mid_x_ag)) return false;
        std::map<std::string, mc_io_tensor> in_m = { { "tmp_x", { mb.attn_full.ptr, m_full_b } }, { "valid", { mb.valid_mask.ptr, kMacro } } };
        if (rw) {
            for (const auto & [wn, wb] : rw->moe[l]) if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
        }
        const std::map<std::string, mc_io_tensor> out_m = { { "partial", { mb.ar_recv.ptr, m_full_b } } };
        if (!dsv41_bind_named_io(*k_moe, in_m, out_m, ls.moe_sp4, 0)) return false;
    }
    if (rk.sp4_c2c_shift)     bind_neulink_add_call(0, rk.sp4_c2c_shift,     mb.attn_full.ptr,  56u * h_b, plan.c2c_shift);
    if (rk.sp4_c2c_shift_32)  bind_neulink_add_call(0, rk.sp4_c2c_shift_32,  mb.attn_full.ptr,  32u * h_b, plan.c2c_shift_32);
    if (rk.sp4_c2c_ag_320k)   bind_neulink_add_call(0, rk.sp4_c2c_ag_320k,   mb.attn_full.ptr, 128u * h_b, plan.c2c_ag_320k);
    if (rk.sp4_c2c_r3_to_r0)  bind_neulink_add_call(0, rk.sp4_c2c_r3_to_r0,  mb.attn_full.ptr, 280u * h_b, plan.c2c_r3_to_r0);
    if (rk.sp4_c2c_r3_to_all) bind_neulink_add_call(0, rk.sp4_c2c_r3_to_all, mb.attn_full.ptr, 280u * h_b, plan.c2c_r3_to_all);
    if (const mc_kernel_handle * k_eb = (kMacro == 1024u) ? rk.sp4_emb_bcast4_256 : rk.sp4_emb_bcast4_512) {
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

void dsv41_rank_engine::stage_sp4_meta_slab(int sl, int start_pos, int n_ci, int gr, const int c_valid[2],
                                            int context_len, int kv_max_b, bool ced_enc_only, bool async_stream) {
    constexpr int kChunk = (int) kSp4ChunkRows;
    const auto &  mb     = macro_2048_bufs_[0];
    const size_t  kSlotB = mb.meta_slot_bytes;
    thread_local std::vector<uint8_t> tl_meta_slab_host;
    if (tl_meta_slab_host.size() != 6u * kSlotB) tl_meta_slab_host.assign(6u * kSlotB, 0u);
    uint8_t * dev_slab0 = static_cast<uint8_t *>(mb.meta_slab.ptr) + (size_t) (n_ci * gr) * 3u * kSlotB;
    auto put_f = [&](const mc_buffer & dst_b, const void * src, size_t nbytes) {
        std::memcpy(tl_meta_slab_host.data() + (size_t) (static_cast<const uint8_t *>(dst_b.ptr) - dev_slab0), src, nbytes);
    };
    for (int ci = 0; ci < n_ci; ++ci) {
        const int gc = n_ci * gr + ci;
        const std::vector<dsv41_batched_seq_item> it = { { sl, start_pos + gc * kChunk, c_valid[ci], 0 } };
        const auto meta = dsv41_build_batched_attn_meta(it, kChunk, context_len, kv_max_b, true,
                                                        kv_all_[0].total_slots, compiled_sb_carry_slots(0));
        for (int ratio = 0; ratio <= 2; ++ratio) {
            const auto & mr = mb.meta_chunks[(size_t) gc][(size_t) ratio];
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
            if (ratio == 0) continue;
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
    rt_.memcpy_h2d(0, dev_slab0, tl_meta_slab_host.data(), (size_t) (n_ci * 3) * kSlotB, async_stream);
}

bool dsv41_rank_engine::run_sp4_layer_kv_prepass(
    const sp4_2048_rank_plan & plan, uint8_t * sym_u8, int l, const dsv41_layer_spec & lspec,
    int gr, int last_gr, int sl, int start_pos, int n_valid, int kLocal, int n_ci,
    const int c_valid[2], int context_len, int kv_max_b, size_t h_b,
    bool use_t1024, bool ced_l20, bool async_stream) {
    const auto & ls           = plan.layers[(size_t) l];
    const auto & sb           = sp4_2048_bufs_[0];
    const auto & ly           = kv_all_[0].layers[l];
    const size_t swa_slot_off = (size_t) sl * 256u;
    const bool   is_src       = (lspec.mode == dsv41_layer_mode::FULL || lspec.mode == dsv41_layer_mode::PUBLISH);
    if (is_src) {
        if (c_valid[0] > 0 && !exec_sp4_call(rt_, ls.kv_append[0], async_stream)) return false;
        if (n_ci > 1 && c_valid[1] > 0 && !exec_sp4_call(rt_, ls.kv_append[1], async_stream)) return false;
        const int    cap_seq  = dsv41_kv_pool_capacity(context_len, kv_max_b, lspec.ratio);
        const int    nr_full  = kLocal / lspec.ratio;
        const size_t m_b = (size_t) nr_full * 256u, ms_b = (size_t) nr_full * 32u;
        const size_t i_b = (size_t) nr_full * 64u,  is_b = (size_t) nr_full * 4u;
        const int    my_valid = c_valid[0] + c_valid[1];
        uint8_t *    my_s     = sym_u8 + (size_t) gr * kSp4AgRankB;
        if (my_valid > 0) {
            const size_t r0 = (size_t) sl * (size_t) cap_seq + (size_t) ((start_pos + gr * kLocal) / lspec.ratio);
            copy_sp4_src_kv_planes(rt_, ly, my_s, m_b, ms_b, i_b, r0, (size_t) (my_valid / lspec.ratio), true, async_stream);
        }
        if (!ced_l20 && gr < last_gr) {
            uint8_t * hs = my_s + m_b + ms_b + i_b + is_b;
            rt_.memcpy_d2d(0, hs, static_cast<uint8_t *>(sb.swa_scratch.ptr) + swa_slot_off * 512u, kSp4FullSwaBytes, async_stream);
            rt_.memcpy_d2d(0, hs + kSp4FullSwaBytes, static_cast<uint8_t *>(sb.swa_scale_scratch.ptr) + swa_slot_off * 16u, kSp4FullScBytes, async_stream);
        }
        if (!exec_sp4_call(rt_, plan.c2c_ag_320k, async_stream)) return false;
        for (int pr = 0; pr < 4; ++pr) {
            if (pr == gr) continue;
            const int pr_valid = std::clamp(n_valid - pr * kLocal, 0, kLocal);
            if (pr_valid <= 0) continue;
            const size_t pr0 = (size_t) sl * (size_t) cap_seq + (size_t) ((start_pos + pr * kLocal) / lspec.ratio);
            copy_sp4_src_kv_planes(rt_, ly, sym_u8 + (size_t) pr * kSp4AgRankB, m_b, ms_b, i_b, pr0,
                                   (size_t) (pr_valid / lspec.ratio), false, async_stream);
        }
        if (!ced_l20 && gr > 0 && gr <= last_gr) {
            const uint8_t * hs = sym_u8 + (size_t) (gr - 1) * kSp4AgRankB + m_b + ms_b + i_b + is_b;
            rt_.memcpy_d2d(0, static_cast<uint8_t *>(ly.swa.ptr) + swa_slot_off * 512u, hs, kSp4FullSwaBytes, async_stream);
            rt_.memcpy_d2d(0, static_cast<uint8_t *>(ly.swa_scale.ptr) + swa_slot_off * 16u, hs + kSp4FullSwaBytes, kSp4FullScBytes, async_stream);
        }
        return true;
    }
    const bool   use_half_sh = !use_t1024 && ((start_pos % 256) == 0) && (n_valid >= 1536) && (plan.c2c_shift_32.handle != nullptr);
    const size_t sh_stride   = use_half_sh ? (8u * h_b) : kSp4ShiftHalfB;
    const size_t sh_row0     = swa_slot_off + (use_half_sh ? 128u : 0u);
    const size_t sh_kv_b     = use_half_sh ? (128u * 512u) : kSp4FullSwaBytes;
    const size_t sh_sc_b     = use_half_sh ? (128u * 16u)  : kSp4FullScBytes;
    if (gr < last_gr) {
        if (!exec_sp4_call(rt_, ls.kv_append[n_ci - 1], async_stream)) return false;
        uint8_t * tx = sym_u8 + (size_t) gr * sh_stride;
        rt_.memcpy_d2d(0, tx, static_cast<uint8_t *>(sb.swa_scratch.ptr) + sh_row0 * 512u, sh_kv_b, async_stream);
        rt_.memcpy_d2d(0, tx + sh_kv_b, static_cast<uint8_t *>(sb.swa_scale_scratch.ptr) + sh_row0 * 16u, sh_sc_b, async_stream);
    }
    if (!exec_sp4_call(rt_, use_half_sh ? plan.c2c_shift_32 : plan.c2c_shift, async_stream)) return false;
    if (gr > 0 && gr <= last_gr) {
        const uint8_t * rx = sym_u8 + (size_t) (gr - 1) * sh_stride;
        rt_.memcpy_d2d(0, static_cast<uint8_t *>(ly.swa.ptr) + sh_row0 * 512u, rx, sh_kv_b, async_stream);
        rt_.memcpy_d2d(0, static_cast<uint8_t *>(ly.swa_scale.ptr) + sh_row0 * 16u, rx + sh_kv_b, sh_sc_b, async_stream);
    }
    return true;
}

bool dsv41_rank_engine::stage_sp4_chunk_embeddings(const sp4_2048_rank_plan & plan, const uint16_t * shm_emb,
                                                   int gr, int kMacro, int kLocal, int n_valid, bool async_stream) {
    const size_t h = (size_t) cfg_.hidden, h_b = h * sizeof(uint16_t);
    auto & mb = macro_2048_bufs_[0];
    auto & sb = sp4_2048_bufs_[0];
    const int vm_tag = (kMacro << 16) | n_valid;
    if (vm_tag != sp4_last_valid_mask_) {
        std::vector<uint8_t> vm((size_t) kMacro, 0u);
        std::fill(vm.begin(), vm.begin() + n_valid, 1u);
        rt_.memcpy_h2d(0, mb.valid_mask.ptr, vm.data(), vm.size(), /*async=*/false);
        sp4_last_valid_mask_ = vm_tag;
    }
    if (plan.emb_bcast4.handle) {
        rt_.memcpy_h2d(0, mb.tmp_x.ptr, shm_emb + (size_t) (gr * kLocal) * h, (size_t) kLocal * h_b, async_stream);
        if (!exec_sp4_call(rt_, plan.emb_bcast4, async_stream)) return false;
    } else {
        thread_local std::vector<uint16_t> tl_res4;
        if (tl_res4.size() != 512u * DSV41_HC_STREAMS * h) tl_res4.resize(512u * DSV41_HC_STREAMS * h);
        for (int t = 0; t < kLocal; ++t) {
            const uint16_t * src = shm_emb + (size_t) (gr * kLocal + t) * h;
            uint16_t *       dst = tl_res4.data() + (size_t) t * DSV41_HC_STREAMS * h;
            for (int s = 0; s < DSV41_HC_STREAMS; ++s) std::memcpy(dst + (size_t) s * h, src, h_b);
        }
        rt_.memcpy_h2d(0, mb.residual.ptr, tl_res4.data(), (size_t) kLocal * DSV41_HC_STREAMS * h_b, /*async=*/false);
    }
    rt_.memcpy_d2d(0, byte_off(mb.ar_recv.ptr, (size_t) gr * (size_t) kLocal * h_b), sb.zero_512.ptr, (size_t) kLocal * h_b, async_stream);
    rt_.memcpy_d2d(0, mb.mhc_post_a.ptr, sb.init_mhc_post.ptr, sb.init_mhc_post.bytes, async_stream);
    rt_.memcpy_d2d(0, mb.mhc_pre_a.ptr,  sb.init_mhc_pre.ptr,  sb.init_mhc_pre.bytes,  async_stream);
    rt_.memcpy_d2d(0, mb.mhc_comb_a.ptr, sb.init_mhc_comb.ptr, sb.init_mhc_comb.bytes, async_stream);
    return true;
}

bool dsv41_rank_engine::run_macro_prefill_2048_sp4_mp_worker(int slot_id, int start_pos, uint16_t * shm_emb_2048,
                                                             int context_len, bool ced_enc_only,
                                                             const std::function<void()> & barrier, int sp4_flags) {
    if (!sp4_prefill_2048_ready() || !shm_emb_2048) return false;
    const bool use_t1024 = ((sp4_flags & (1 << 28)) != 0) && sp4_prefill_1024_ready();
    auto &     plans_ref = use_t1024 ? sp4_1024_plans_ : sp4_2048_plans_;
    if (plans_ref.empty() || !plans_ref[0].ready) {
        if (!(use_t1024 ? build_sp4_1024_exec_plan() : build_sp4_2048_exec_plan())) return false;
    }
    constexpr int kChunk      = (int) kSp4ChunkRows;
    const int     kMacro      = use_t1024 ? 1024 : 2048;
    const int     kLocal      = kMacro / 4;
    const int     n_ci        = kLocal / kChunk;
    const int     gr          = shard_rank(0);
    const int     sl          = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    const int     kv_max_b    = (!kv_all_.empty() && kv_all_[0].max_bucket > 0) ? kv_all_[0].max_bucket : 256;
    const size_t  h           = (size_t) cfg_.hidden, h_b = h * sizeof(uint16_t);
    auto &        mb          = macro_2048_bufs_[0];
    auto &        sb          = sp4_2048_bufs_[0];
    const auto &  plan        = plans_ref[0];
    auto &        ka_p        = kv_all_[0];
    auto *        shm_u8      = reinterpret_cast<uint8_t *>(shm_emb_2048);
    const bool    sp4_is_first= ((sp4_flags & 1) != 0);
    const bool    sp4_is_last = ((sp4_flags & 2) != 0);
    const int     raw_nv      = (sp4_flags >> 8) & 0xFFF;
    const int     dec_tail_req= (sp4_flags >> 20) & 0xFF;
    const int     n_valid     = (raw_nv > 0) ? std::clamp(raw_nv, 1, kMacro) : kMacro;
    const int     last_gr     = std::clamp((n_valid - 1) / kLocal, 0, 3);
    const bool    a_stream    = cfg_.async_stream;

    rt_.bind_thread(0);
    ensure_rope_tables(std::max(context_len, start_pos + kMacro) + 64);

    if (!stage_sp4_chunk_embeddings(plan, shm_emb_2048, gr, kMacro, kLocal, n_valid, a_stream)) return false;

    const int c_valid[2] = {
        std::clamp(n_valid - (n_ci * gr + 0) * kChunk, 0, kChunk),
        (n_ci > 1) ? std::clamp(n_valid - (n_ci * gr + 1) * kChunk, 0, kChunk) : 0,
    };
    stage_sp4_meta_slab(sl, start_pos, n_ci, gr, c_valid, context_len, kv_max_b, ced_enc_only, a_stream);
    const bool use_c2c_end = !sp4_is_last || (last_gr == 3);
    if (!use_c2c_end || (sp4_is_last && ced_enc_only && dec_tail_req > 0)) barrier();
    if (sp4_is_first && start_pos > 0) sync_sp4_swa_shadow(rt_, ka_p, true, DSV41_LAYERS, a_stream);

    uint8_t * sym_u8  = static_cast<uint8_t *>(mb.attn_full.ptr);
    const int n_run_l = ced_enc_only ? 21 : DSV41_LAYERS;
    for (int l = 0; l < n_run_l; ++l) {
        const auto &           ls      = plan.layers[(size_t) l];
        const dsv41_layer_spec lspec   = dsv41_describe_layer(l);
        const bool             ced_l20 = (ced_enc_only && l == 20);
        if (!run_sp4_layer_kv_prepass(plan, sym_u8, l, lspec, gr, last_gr, sl, start_pos, n_valid, kLocal, n_ci,
                                      c_valid, context_len, kv_max_b, h_b, use_t1024, ced_l20, a_stream)) return false;
        if (ced_l20) break;
        for (int ci = 0; ci < n_ci; ++ci) {
            if (c_valid[ci] > 0) {
                if (!exec_sp4_call(rt_, ls.attn_rep[ci], a_stream)) return false;
            } else {
                void * dst = byte_off(mb.attn_full.ptr, ((size_t) gr * (size_t) kLocal + (size_t) ci * (size_t) kChunk) * h_b);
                rt_.memcpy_d2d(0, dst, sb.zero_512.ptr, (size_t) kChunk * h_b, a_stream);
            }
        }
        if (!exec_sp4_call(rt_, ls.mid_x_ag, a_stream) || !exec_sp4_call(rt_, ls.moe_sp4, a_stream)) return false;
    }

    const int    n_bcast_l  = ced_enc_only ? 20 : DSV41_LAYERS;
    const size_t last_c_row = (size_t) std::max(0, (c_valid[1] > 0 ? c_valid[1] : c_valid[0]) - 1);
    if (use_c2c_end) {
        const auto & c2c_k = sp4_is_last ? plan.c2c_r3_to_all : plan.c2c_r3_to_r0;
        if (!transfer_sp4_end_swa_c2c(rt_, ka_p, sym_u8, c2c_k, mb.verify_carry, slot_verify_carry_,
                                      gr, sl, n_bcast_l, last_c_row, sp4_is_last, a_stream)) return false;
    } else if (!broadcast_sp4_partial_last_gr_swa(rt_, ka_p, shm_u8, mb.verify_carry, slot_verify_carry_,
                                                  gr, last_gr, sl, n_bcast_l, last_c_row, a_stream, barrier)) {
        return false;
    }
    if (sp4_is_last && ced_enc_only && dec_tail_req > 0) {
        if (!stage_sp4_ced_dec_tail(gr, n_valid, dec_tail_req, shm_u8, barrier, kLocal)) return false;
    }
    slot_carry_state_[(size_t) sl] = { start_pos + n_valid - 1, 1, -1, true };
    return true;
}

bool dsv41_rank_engine::stage_sp4_ced_dec_tail(int gr, int n_valid, int dec_tail_req,
                                               uint8_t * shm_u8, const std::function<void()> & barrier, int kLocal) {
    const size_t h        = (size_t) cfg_.hidden, h_b = h * sizeof(uint16_t);
    const auto & mb       = macro_2048_bufs_[0];
    const int    k_tail   = std::min(dec_tail_req, std::min(n_valid, 128));
    const int    t0       = n_valid - k_tail;
    const size_t res_rb   = (size_t) DSV41_HC_STREAMS * h_b;
    const size_t pre_rb   = (size_t) DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_rb   = (size_t) DSV41_HC_STREAMS * (size_t) DSV41_HC_STREAMS * sizeof(float);
    const size_t off_ar   = (size_t) k_tail * res_rb;
    const size_t off_pre  = off_ar + (size_t) k_tail * h_b;
    const size_t off_post = off_pre + (size_t) k_tail * pre_rb;
    const size_t off_comb = off_post + (size_t) k_tail * pre_rb;
    const int    lo       = std::max(t0, gr * kLocal), hi = std::min(n_valid, (gr + 1) * kLocal);
    if (lo < hi) {
        const size_t cnt = (size_t) (hi - lo), l_off = (size_t) (lo - gr * kLocal), d_off = (size_t) (lo - t0);
        const bool   a_dt = cfg_.async_stream;
        rt_.memcpy_d2h(0, shm_u8 + d_off * res_rb,            byte_off(mb.residual.ptr,   l_off * res_rb), cnt * res_rb, a_dt);
        rt_.memcpy_d2h(0, shm_u8 + off_ar + d_off * h_b,      byte_off(mb.ar_recv.ptr,    ((size_t) gr * kLocal + l_off) * h_b), cnt * h_b, a_dt);
        rt_.memcpy_d2h(0, shm_u8 + off_pre + d_off * pre_rb,  byte_off(mb.mhc_pre_a.ptr,  l_off * pre_rb), cnt * pre_rb, a_dt);
        rt_.memcpy_d2h(0, shm_u8 + off_post + d_off * pre_rb, byte_off(mb.mhc_post_a.ptr, l_off * pre_rb), cnt * pre_rb, a_dt);
        rt_.memcpy_d2h(0, shm_u8 + off_comb + d_off * cmb_rb, byte_off(mb.mhc_comb_a.ptr, l_off * cmb_rb), cnt * cmb_rb, a_dt);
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

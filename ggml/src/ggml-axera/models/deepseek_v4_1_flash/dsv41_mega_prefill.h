// Mega-NVFP4 Unified 20L CED & Full-40L Prefill state (T=2048, T=4096, T=8192 & T=16384 DDR-Accumulate).
#pragma once

#include "dsv41_engine.h"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace axera {

constexpr int DSV41_MEGA_PF_CHUNK_ROWS       = 2048;
constexpr int DSV41_MEGA_PF_CHUNK_ROWS_4096  = 4096;
constexpr int DSV41_MEGA_PF_CHUNK_ROWS_8192  = 8192;
constexpr int DSV41_MEGA_PF_CHUNK_ROWS_16384 = 16384;
constexpr int DSV41_MEGA_PF_SUB_ROWS         = 1024;
constexpr int DSV41_MEGA_PF_LOCAL_ATTN       = 256;
constexpr int DSV41_MEGA_PF_LOCAL_MOE        = 512;
constexpr int DSV41_MEGA_PF_LOCAL_MOE_4096   = 1024;
constexpr int DSV41_MEGA_PF_LOCAL_MOE_8192   = 2048;
constexpr int DSV41_MEGA_PF_LOCAL_MOE_16384  = 4096;
constexpr int DSV41_MEGA_PF_SUB_STEPS        = 2;
constexpr int DSV41_MEGA_PF_SUB_STEPS_4096   = 4;
constexpr int DSV41_MEGA_PF_SUB_STEPS_8192   = 8;
constexpr int DSV41_MEGA_PF_SUB_STEPS_16384  = 16;
constexpr int DSV41_MEGA_PF_MAX_SUB_STEPS    = DSV41_MEGA_PF_SUB_STEPS_16384;
constexpr int DSV41_MEGA_PF_MAX_BCAST_SLABS  = DSV41_MEGA_PF_MAX_SUB_STEPS / DSV41_MEGA_PF_SUB_STEPS;

struct mega_pf_swa_cache_key {
    int  slot_id     = -1;
    int  swa_trash   = -1;
    int  sub_valid   = -1;
    int  pos0_mod256 = -1;
    bool all_ge_127  = false;
};

// Pre-allocated CMM & multi-buffered host staging for zero-alloc, zero-D2D Mega-Prefill.
// Allocates 2 (T=2048), 4 (T=4096), 8 (T=8192), or 16 (T=16384) sub-steps based on loaded kernels and toggles.
struct dsv41_mega_prefill_bufs {
    bool allocated       = false;
    int  allocated_steps = 0;
    int  slot_cap_r2     = 0;
    int  slot_cap_r1     = 0;

    // Contiguous [allocated_steps x 256 x 4 x 5120] res_a_slab + emb_in for on-chip sp4_emb_bcast4_512.
    mc_buffer res_a_slab;
    mc_buffer emb_in;
    mc_buffer res_a[DSV41_MEGA_PF_MAX_SUB_STEPS];  // non-owning views into res_a_slab
    mc_buffer res_b[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer prep_res;
    mc_buffer a_next_pre;
    mc_buffer a_post;
    mc_buffer a_comb;
    mc_buffer m_next_pre[2][DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer m_post[2][DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer m_comb[2][DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer latent;
    mc_buffer iq;
    mc_buffer iw;

    // Per-subchunk [2, 4, 8, or 16] metadata (1024 global rows/subchunk); ccos_r1/csin_r1 alias cos12/sin12.
    mc_buffer positions[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer valid[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer cos0[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer sin0[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer cos12[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer sin12[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer swa_write_slots[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer swa_page_indices[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer swa_topk_lengths[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer slots_r2[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer valid_lengths_r2[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer extra_topk_lengths_r2[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer ccos_r2[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer csin_r2[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer comp_write_slots_r2[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer comp_write_valid_r2[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer tail_row[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer tail_peer[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer carry[3];  // FP32[2, 512] in-place carry for L2, L8, L14
    mc_buffer slots_r1[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer valid_lengths_r1[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer extra_topk_lengths_r1[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer comp_write_slots_r1[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer comp_write_valid_r1[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer block_counts_r1[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer selected[DSV41_MEGA_PF_MAX_SUB_STEPS];
    mc_buffer blocks[DSV41_MEGA_PF_MAX_SUB_STEPS];

    // Pre-allocated host staging vectors (0 per-chunk malloc, 1 sync per chunk).
    std::vector<uint16_t>                                          h_emb_local;
    std::array<std::vector<uint16_t>, DSV41_MEGA_PF_MAX_SUB_STEPS> h_res_local;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_positions;
    std::array<std::vector<uint8_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_valid;
    std::array<std::vector<float>,    DSV41_MEGA_PF_MAX_SUB_STEPS> h_cos0;
    std::array<std::vector<float>,    DSV41_MEGA_PF_MAX_SUB_STEPS> h_sin0;
    std::array<std::vector<float>,    DSV41_MEGA_PF_MAX_SUB_STEPS> h_cos12;
    std::array<std::vector<float>,    DSV41_MEGA_PF_MAX_SUB_STEPS> h_sin12;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_swa_write;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_swa_pages_local;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_swa_lens;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_slots_r2;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_vlen_r2;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_extra_r2;
    std::array<std::vector<float>,    DSV41_MEGA_PF_MAX_SUB_STEPS> h_ccos_r2;
    std::array<std::vector<float>,    DSV41_MEGA_PF_MAX_SUB_STEPS> h_csin_r2;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_cw_slots_r2;
    std::array<std::vector<uint8_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_cw_valid_r2;
    std::array<int32_t,               DSV41_MEGA_PF_MAX_SUB_STEPS> h_tail_row{};
    std::array<int32_t,               DSV41_MEGA_PF_MAX_SUB_STEPS> h_tail_peer{};
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_slots_r1;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_vlen_r1;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_extra_r1;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_cw_slots_r1;
    std::array<std::vector<uint8_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_cw_valid_r1;
    std::array<std::vector<int32_t>,  DSV41_MEGA_PF_MAX_SUB_STEPS> h_bcnt_r1;

    // Per-subchunk incremental slots_r2/r1 & SWA steady-state cache state (all 16 entries must start at -1).
    static_assert(DSV41_MEGA_PF_MAX_SUB_STEPS == 16, "Update -1 initializers when changing DSV41_MEGA_PF_MAX_SUB_STEPS");
    std::array<int, DSV41_MEGA_PF_MAX_SUB_STEPS>                   dev_r2_slot{
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    std::array<int, DSV41_MEGA_PF_MAX_SUB_STEPS>                   dev_r2_live{};
    std::array<int, DSV41_MEGA_PF_MAX_SUB_STEPS>                   dev_r2_trash{
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    std::array<int, DSV41_MEGA_PF_MAX_SUB_STEPS>                   dev_r1_slot{
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    std::array<int, DSV41_MEGA_PF_MAX_SUB_STEPS>                   dev_r1_live{};
    std::array<int, DSV41_MEGA_PF_MAX_SUB_STEPS>                   dev_r1_trash{
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    std::array<mega_pf_swa_cache_key, DSV41_MEGA_PF_MAX_SUB_STEPS> dev_swa_key{};
};

struct dsv41_mega_prefill_state {
    bool                                                                                  loaded_20l      = false;
    bool                                                                                  loaded_40l      = false;
    bool                                                                                  has_l20_pub     = false;
    bool                                                                                  has_l20_pub_kv  = false;
    bool                                                                                   has_moe_4096    = false;
    bool                                                                                   has_moe_8192    = false;
    bool                                                                                   has_moe_16384   = false;
    bool                                                                                   rep_weights_2d  = false;
    bool                                                                                   plan_ready      = false;
    int                                                                                    n_layers_loaded = 0;
    int                                                                                    max_sub_steps   = DSV41_MEGA_PF_SUB_STEPS;
    int                                                                                    slot_cap_r2     = 131072;
    int                                                                                    slot_cap_r1     = 131072;
    std::array<std::array<mc_kernel_handle, DSV41_MEGA_PF_MAX_SUB_STEPS>, DSV41_LAYERS>    attn_handles{};
    std::array<mc_kernel_handle, DSV41_MEGA_PF_MAX_SUB_STEPS>                              l20_pub_kv_handles{};
    std::array<mc_kernel_handle, DSV41_LAYERS>                                             moe_handles{};
    std::array<mc_kernel_handle, DSV41_LAYERS>                                             moe_4096_handles{};
    std::array<mc_kernel_handle, DSV41_LAYERS>                                             moe_8192_handles{};
    std::array<mc_kernel_handle, DSV41_LAYERS>                                             moe_16384_handles{};
    dsv41_mega_prefill_bufs                                                                bufs{};
    std::array<dsv41_kernel_call, DSV41_MEGA_PF_MAX_BCAST_SLABS>                           emb_bcast4_calls{};
    std::array<std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS>, DSV41_LAYERS>       attn_calls{};
    std::array<std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS_4096>, DSV41_LAYERS>  attn_4096_calls{};
    std::array<std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS_8192>, DSV41_LAYERS>  attn_8192_calls{};
    std::array<std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS_16384>, DSV41_LAYERS> attn_16384_calls{};
    std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS>                                 l20_pub_kv_calls{};
    std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS_4096>                            l20_pub_kv_4096_calls{};
    std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS_8192>                            l20_pub_kv_8192_calls{};
    std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS_16384>                           l20_pub_kv_16384_calls{};
    std::array<dsv41_kernel_call, DSV41_LAYERS>                                            moe_calls{};
    std::array<dsv41_kernel_call, DSV41_LAYERS>                                            moe_4096_calls{};
    std::array<dsv41_kernel_call, DSV41_LAYERS>                                            moe_8192_calls{};
    std::array<dsv41_kernel_call, DSV41_LAYERS>                                            moe_16384_calls{};
};

// Shared async H2D & incremental CSA slot-table sync helpers (defined in dsv41_mega_prefill_wave.cpp).
bool dsv41_mega_pf_upload_async(mc_device_runtime & rt, void * dst, const void * src, size_t nbytes);
bool dsv41_mega_pf_sync_slots_async(mc_device_runtime & rt, const mc_buffer & dev_buf, std::vector<int32_t> & h_slots,
                                    int & dev_slot, int & dev_live, int & dev_trash,
                                    int sl, int main_base, int trash_val, int new_live, bool full_scan);

}  // namespace axera

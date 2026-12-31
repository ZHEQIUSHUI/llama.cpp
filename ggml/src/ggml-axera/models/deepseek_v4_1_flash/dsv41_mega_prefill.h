// Mega-NVFP4 origin/master Unified 20L CED & Full-40L Mega-Prefill state (GGML_AXERA_DSV41_MEGA_PREFILL=1).
#pragma once

#include "dsv41_engine.h"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace axera {

constexpr int DSV41_MEGA_PF_CHUNK_ROWS  = 2048;
constexpr int DSV41_MEGA_PF_SUB_ROWS    = 1024;
constexpr int DSV41_MEGA_PF_LOCAL_ATTN  = 256;
constexpr int DSV41_MEGA_PF_LOCAL_MOE   = 512;
constexpr int DSV41_MEGA_PF_SUB_STEPS   = 2;

// Pre-allocated CMM & host staging buffers for zero-alloc, zero-D2D, zero-SHM Mega-Prefill.
struct dsv41_mega_prefill_bufs {
    bool allocated   = false;
    int  slot_cap_r2 = 0;
    int  slot_cap_r1 = 0;

    // Per-subchunk [2] local activations (256 rows/rank each)
    mc_buffer res_a[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer res_b[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer prep_res;
    mc_buffer a_next_pre;
    mc_buffer a_post;
    mc_buffer a_comb;
    mc_buffer m_next_pre[2][DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer m_post[2][DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer m_comb[2][DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer latent;
    mc_buffer iq;
    mc_buffer iw;

    // Per-subchunk [2] metadata (1024 global rows/subchunk)
    mc_buffer positions[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer valid[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer cos0[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer sin0[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer cos12[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer sin12[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer swa_write_slots[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer swa_page_indices[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer swa_topk_lengths[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer slots_r2[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer valid_lengths_r2[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer extra_topk_lengths_r2[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer ccos_r2[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer csin_r2[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer comp_write_slots_r2[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer comp_write_valid_r2[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer tail_row[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer tail_peer[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer carry[3];  // FP32[2, 512] in-place carry for L2, L8, L14
    mc_buffer slots_r1[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer valid_lengths_r1[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer extra_topk_lengths_r1[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer ccos_r1[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer csin_r1[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer comp_write_slots_r1[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer comp_write_valid_r1[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer block_counts_r1[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer selected[DSV41_MEGA_PF_SUB_STEPS];
    mc_buffer blocks[DSV41_MEGA_PF_SUB_STEPS];

    // Reusable host staging vectors (0 per-chunk malloc)
    std::vector<uint16_t> h_res_local;
    std::vector<int32_t>  h_positions;
    std::vector<uint8_t>  h_valid;
    std::vector<float>    h_cos0;
    std::vector<float>    h_sin0;
    std::vector<float>    h_cos12;
    std::vector<float>    h_sin12;
    std::vector<int32_t>  h_swa_write;
    std::vector<int32_t>  h_swa_pages;
    std::vector<int32_t>  h_swa_lens;
    std::vector<int32_t>  h_slots_r2;
    std::vector<int32_t>  h_vlen_r2;
    std::vector<int32_t>  h_extra_r2;
    std::vector<float>    h_ccos_r2;
    std::vector<float>    h_csin_r2;
    std::vector<int32_t>  h_cw_slots_r2;
    std::vector<uint8_t>  h_cw_valid_r2;
    std::vector<int32_t>  h_slots_r1;
    std::vector<int32_t>  h_vlen_r1;
    std::vector<int32_t>  h_extra_r1;
    std::vector<float>    h_ccos_r1;
    std::vector<float>    h_csin_r1;
    std::vector<int32_t>  h_cw_slots_r1;
    std::vector<uint8_t>  h_cw_valid_r1;
    std::vector<int32_t>  h_bcnt_r1;

    // Per-subchunk incremental slots_r2/r1 upload state (avoids 512 KiB full H2D each chunk).
    std::array<int, DSV41_MEGA_PF_SUB_STEPS> dev_r2_slot{ -1, -1 };
    std::array<int, DSV41_MEGA_PF_SUB_STEPS> dev_r2_live{ 0, 0 };
    std::array<int, DSV41_MEGA_PF_SUB_STEPS> dev_r2_trash{ -1, -1 };
    std::array<int, DSV41_MEGA_PF_SUB_STEPS> dev_r1_slot{ -1, -1 };
    std::array<int, DSV41_MEGA_PF_SUB_STEPS> dev_r1_live{ 0, 0 };
    std::array<int, DSV41_MEGA_PF_SUB_STEPS> dev_r1_trash{ -1, -1 };
};

struct dsv41_mega_prefill_state {
    bool                                                                              loaded_20l      = false;
    bool                                                                              loaded_40l      = false;
    bool                                                                              has_l20_pub     = false;
    bool                                                                              has_l20_pub_kv  = false;
    bool                                                                              rep_weights_2d  = false;
    bool                                                                              plan_ready      = false;
    int                                                                               n_layers_loaded = 0;
    int                                                                               slot_cap_r2     = 131072;
    int                                                                               slot_cap_r1     = 131072;
    std::array<std::array<mc_kernel_handle, DSV41_MEGA_PF_SUB_STEPS>, DSV41_LAYERS>   attn_handles{};
    std::array<mc_kernel_handle, DSV41_MEGA_PF_SUB_STEPS>                             l20_pub_kv_handles{};
    std::array<mc_kernel_handle, DSV41_LAYERS>                                        moe_handles{};
    dsv41_mega_prefill_bufs                                                           bufs{};
    std::array<std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS>, DSV41_LAYERS>  attn_calls{};
    std::array<dsv41_kernel_call, DSV41_MEGA_PF_SUB_STEPS>                            l20_pub_kv_calls{};
    std::array<dsv41_kernel_call, DSV41_LAYERS>                                       moe_calls{};
};

}  // namespace axera

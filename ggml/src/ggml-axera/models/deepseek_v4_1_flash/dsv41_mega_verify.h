// Mega-NVFP4 Multibatch Verify state & helpers.
// Supports V4 (req_rows=4, B in {2,4,8,16} -> T=8/16/32/64) and V8 (req_rows=8, B in {2,4,8,16} -> T=16/32/64/128).
#pragma once

#include "dsv41_engine.h"
#include "dsv41_mega_common.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace axera {

constexpr int DSV41_MB_MEGA_NUM_MODES                           = 2;
constexpr int DSV41_MB_MEGA_REQ_MODES[DSV41_MB_MEGA_NUM_MODES]  = { 4, 8 };
constexpr int DSV41_MB_MEGA_NUM_BUCKETS                         = 4;
constexpr int DSV41_MB_MEGA_BATCHES[DSV41_MB_MEGA_NUM_BUCKETS]  = { 2, 4, 8, 16 };
constexpr int DSV41_MB_MEGA_REQ_ROWS                            = 4;

// Per-(mode, B) pre-allocated CMM & host staging buffers (0 hot-path allocations).
struct dsv41_mb_mega_bucket_bufs {
    bool      allocated   = false;
    int       batch_b     = 0;
    int       req_rows    = 4;  // 4 (V4) or 8 (V8)
    int       m_req       = 1;  // req_rows / 4 (1 for V4, 2 for V8)
    int       pair_count  = 2;  // req_rows / 2 (2 for V4, 4 for V8)
    int       total_rows  = 0;  // B * req_rows
    int       local_m     = 0;  // B * m_req = total_rows / 4 rows/rank
    int       slot_cap_r2 = 0;  // compiled I32[B, slot_cap_r2] width
    int       slot_cap_r1 = 0;  // compiled I32[B, slot_cap_r1] width

    // Rank-local activations (BF16[m, 4, 5120] & FP32 mHC vectors)
    mc_buffer res_a;
    mc_buffer res_b;
    mc_buffer prep_res;
    mc_buffer finish_res;
    mc_buffer tap_res[3];   // L37, L38, L39 prepared_out -> tap0, tap1, tap2
    mc_buffer a_next_pre;
    mc_buffer a_post;
    mc_buffer a_comb;
    mc_buffer m_next_pre[2];
    mc_buffer m_post[2];
    mc_buffer m_comb[2];

    // Step metadata buffers (rank-major T = B*req_rows, plus per-req [B, ...] tensors)
    mc_buffer positions;
    mc_buffer valid;
    mc_buffer cos0;
    mc_buffer sin0;
    mc_buffer cos12;
    mc_buffer sin12;
    mc_buffer swa_page_indices;
    mc_buffer swa_topk_lengths;
    mc_buffer swa_out_cache_loc;
    mc_buffer slots_r2;
    mc_buffer valid_lengths_r2;
    mc_buffer extra_topk_lengths_r2;
    mc_buffer ccos_r2;
    mc_buffer csin_r2;
    mc_buffer pair_indices;
    mc_buffer carry_in[3];          // FP32[B, 2, 512] for L2, L8, L14
    mc_buffer verify_carry_out[3];  // FP32[T, 2, 512] for L2, L8, L14
    mc_buffer slots_r1;
    mc_buffer valid_lengths_r1;
    mc_buffer extra_topk_lengths_r1;
    mc_buffer ccos_r1;
    mc_buffer csin_r1;
    mc_buffer block_counts_r1;
    mc_buffer selected;
    mc_buffer selected_slots;
    mc_buffer blocks;

    // Reusable host staging vectors (allocated once at init, 0 per-step malloc)
    std::vector<uint16_t> h_res_local;
    std::vector<int32_t>  h_positions;
    std::vector<uint8_t>  h_valid;
    std::vector<float>    h_cos0;
    std::vector<float>    h_sin0;
    std::vector<float>    h_cos12;
    std::vector<float>    h_sin12;
    std::vector<int32_t>  h_swa_pages;
    std::vector<int32_t>  h_swa_lens;
    std::vector<int32_t>  h_swa_out;
    std::vector<int32_t>  h_slots_r2;
    std::vector<int32_t>  h_vlen_r2;
    std::vector<int32_t>  h_extra_r2;
    std::vector<float>    h_ccos_r2;
    std::vector<float>    h_csin_r2;
    std::vector<int32_t>  h_pair_idx;
    std::vector<int32_t>  h_slots_r1;
    std::vector<int32_t>  h_vlen_r1;
    std::vector<int32_t>  h_extra_r1;
    std::vector<float>    h_ccos_r1;
    std::vector<float>    h_csin_r1;
    std::vector<int32_t>  h_bcnt_r1;
    // Reusable host scratch for L39 rank-major -> req-major SHM gather
    std::vector<uint16_t> h_local_l39_res;
    std::vector<uint16_t> h_local_l39_br;
    std::vector<float>    h_local_l39_pre;
    std::vector<float>    h_local_l39_post;
    std::vector<float>    h_local_l39_comb;
    std::vector<uint16_t> h_local_taps;
    std::vector<float>    h_req_cos0;
    std::vector<float>    h_req_sin0;
};

struct dsv41_mega_verify_state {
    template <typename T>
    using mode_bucket_arr = std::array<std::array<T, DSV41_MB_MEGA_NUM_BUCKETS>, DSV41_MB_MEGA_NUM_MODES>;

    mode_bucket_arr<bool>                                       loaded{};
    mode_bucket_arr<std::array<mc_kernel_handle, DSV41_LAYERS>> handles{};
    mode_bucket_arr<dsv41_mb_mega_bucket_bufs>                  bufs{};
    mode_bucket_arr<std::array<dsv41_kernel_call, DSV41_LAYERS>> layer_calls{};
    mode_bucket_arr<bool>                                       plan_ready{};
    mode_bucket_arr<bool>                                       l39_has_finish{};
    mode_bucket_arr<int>                                        manifest_slot_cap_r2{};
    mode_bucket_arr<int>                                        manifest_slot_cap_r1{};
};

// Pure host-testable general rank-major bijection:
//   Logical (B, req_rows) -> reshape (B, 4, m_req) -> transpose (4, B, m_req) -> flatten (T,)
//   where m_req = req_rows / 4 (1 for V4, 2 for V8), m = B * m_req.
inline int dsv41_mb_req_to_rank_row(int user_b, int step_s, int batch_b, int req_rows = DSV41_MB_MEGA_REQ_ROWS) {
    const int m_req = (req_rows >= 8) ? 2 : 1;
    const int m     = batch_b * m_req;
    return (step_s / m_req) * m + user_b * m_req + (step_s % m_req);
}

// Inverse mapping for rank r local row local_idx in [0, B * m_req) -> request-major flat row b * req_rows + t.
inline int dsv41_mb_rank_to_req_row(int rank_r, int local_idx, int req_rows = DSV41_MB_MEGA_REQ_ROWS) {
    const int m_req = (req_rows >= 8) ? 2 : 1;
    const int b     = local_idx / m_req;
    const int t     = rank_r * m_req + (local_idx % m_req);
    return b * req_rows + t;
}

// Pure host-testable ratio-2 pair_indices & RoPE pos generator for one user row (csa_full V4/V8).
// Indexes into [carry[b], tok0..tok_{req_rows-1}]; returns pair_count = req_rows / 2 pairs.
inline int dsv41_mb_fill_user_pair_indices(int       start_pos,
                                           int       req_rows,
                                           int32_t * out_pair_idx,
                                           int32_t * out_rope_pos) {
    const int pc      = req_rows / 2;
    int       end_cnt = 0;
    for (int s = 0; s < req_rows && end_cnt < pc; ++s) {
        const int pos = start_pos + s;
        if (((pos + 1) & 1) == 0) {
            if (out_pair_idx) {
                out_pair_idx[end_cnt * 2]     = s;
                out_pair_idx[end_cnt * 2 + 1] = s + 1;
            }
            if (out_rope_pos) {
                out_rope_pos[end_cnt] = (pos > 0) ? (pos - 1) : 0;
            }
            ++end_cnt;
        }
    }
    return end_cnt;
}

}  // namespace axera

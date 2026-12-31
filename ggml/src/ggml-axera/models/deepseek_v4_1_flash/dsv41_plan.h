// Axera NPU backend: DeepSeek-V4.1-Flash planner, AOT manifest parser, KV metadata & quant packers.
#pragma once

#include "../../core/comm.h"
#include "../../core/dflash_bridge.h"
#include "../../core/multichip_sched.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace axera {

constexpr int DSV41_LAYERS            = 40;
constexpr int DSV41_HIDDEN            = 5120;
constexpr int DSV41_HC_STREAMS        = 4;
constexpr int DSV41_SWA_WINDOW        = 128;
constexpr int DSV41_SWA_RING_SLOTS    = 256;
constexpr int DSV41_PREFILL_WAVE_ROWS = 2048;
constexpr int DSV41_CED_REPLAY_ROWS   = 2560;
constexpr int DSV41_DSPARK_LAYERS     = 3;
constexpr int DSV41_DSPARK_BLOCK_SIZE = 5;
constexpr int DSV41_DSPARK_NOISE_ID   = 128799;
constexpr int DSV41_MAX_SLOTS         = 32;

constexpr int DSV41_NUM_BUCKETS                  = 9;
constexpr int DSV41_BUCKET_ROWS[DSV41_NUM_BUCKETS] = { 8, 16, 32, 64, 128, 256, 1, 6, 4 };
constexpr int DSV41_BUCKET_IDX_T1                = 6;
constexpr int DSV41_BUCKET_IDX_T6                = 7;
constexpr int DSV41_BUCKET_IDX_T4                = 8;

enum class dsv41_layer_mode : uint8_t {
    SWA      = 0,  // layers 0, 1 (ratio 0)
    FULL     = 1,  // layers 2, 8, 14 (ratio 2, write main KV + full Top-512)
    REUSE_R2 = 2,  // layers 3-7, 9-13, 15-19 (ratio 2, reuse KV & Top-512)
    PUBLISH  = 3,  // layer 20 (ratio 1, write main KV + Top-512 + publish 2048 candidate blocks)
    REINDEX  = 4,  // layers 24, 28, 32, 36 (ratio 1, rescore layer-20 candidate blocks)
    REUSE_R1 = 5,  // layers 21-23, 25-27, 29-31, 33-35, 37-39 (ratio 1, reuse L20 KV & latest Top-512)
};

struct dsv41_layer_spec {
    int              layer            = 0;
    dsv41_layer_mode mode             = dsv41_layer_mode::SWA;
    int              ratio            = 0;
    int              kv_source        = -1;
    int              selection_source = -1;
    bool             is_dspark_tap    = false;  // layers 37, 38, 39
};

dsv41_layer_spec dsv41_describe_layer(int layer);
const char *     dsv41_layer_role_prefix(dsv41_layer_mode mode);

struct dsv41_dspark_state {
    int64_t committed_pos = 0;
    bool    carry_pending = false;
    bool    dspark_active = true;
};

struct vocab_shard_top1 {
    float   val = -1e30f;
    int32_t id  = 0;
};

vocab_shard_top1 dsv41_reduce_vocab_top1(const vocab_shard_top1 * rank_top1, int world);

enum class dsv41_lm_head_fmt {
    AUTO  = 0,
    MXFP8 = 1,
    BF16  = 2,
};

enum class dsv41_weight_precision {
    NATIVE  = 0,
    MXFP4   = 1,
    HYBRID4 = 2,
    NVFP4   = 3,
};

int                    dsv41_load_threads();
int                    dsv41_bucket_index(int rows);
int                    dsv41_exact_bucket_index(int rows);
dsv41_lm_head_fmt      dsv41_resolve_lm_head_fmt_from_env();
dsv41_weight_precision dsv41_resolve_precision_from_env();
bool                   dsv41_mb_mega_env_enabled();
int                    dsv41_mb_mega_req_rows_env();
int                    dsv41_fixed_draft_k_env();
// sp4_flags bit layout (signed 32-bit int; bit 31 avoided for shift-UB safety):
//   bits 0..2: first/last/sp4 | bit 7: T16384 | bits 8..19: raw_nv | bits 20..27: dec_tail
//   bit 28: T1024 | bit 29: T4096 | bit 30: T8192
constexpr int DSV41_SP4_FLAG_MEGA_T16384 = (1 << 7);
constexpr int DSV41_SP4_FLAG_MEGA_T4096  = (1 << 29);
constexpr int DSV41_SP4_FLAG_MEGA_T8192  = (1 << 30);

bool                   dsv41_mega_prefill_env_enabled();
bool                   dsv41_mega_prefill_t4096_env_enabled();
bool                   dsv41_mega_prefill_t8192_env_enabled();
bool                   dsv41_mega_prefill_t16384_env_enabled();
bool                   dsv41_ced_env_enabled();
std::string            dsv41_resolve_mega_dir(const std::string & base_dir);
int                    dsv41_adaptive_draft_k(int  active_seqs,
                                              int  user_n_max,
                                              bool mb_mega_active = false,
                                              int  mb_req_rows    = 4,
                                              int  mb_max_seqs    = 8);

struct dsv41_mtp_2pass_batch_plan {
    int                                  p2_cnt = 0;
    std::array<int, DSV41_MAX_SLOTS>     p2_orig{};
    std::array<int, DSV41_MAX_SLOTS>     p2_slots{};
    std::array<int32_t, DSV41_MAX_SLOTS> p2_anch{};
    std::array<int32_t, DSV41_MAX_SLOTS> p2_pos{};
    std::array<int, DSV41_MAX_SLOTS>     p2_lim{};
};

inline bool dsv41_mtp_2pass_plan_p1(int n_batch, const int * n_max_per_seq, int * out_p1_lim) {
    bool need_p2 = false;
    for (int bi = 0; bi < n_batch; ++bi) {
        const int lim = (n_max_per_seq[bi] < 1) ? 1
            : (n_max_per_seq[bi] > DSV41_DSPARK_BLOCK_SIZE ? DSV41_DSPARK_BLOCK_SIZE : n_max_per_seq[bi]);
        out_p1_lim[bi] = lim;
        if (n_max_per_seq[bi] > DSV41_DSPARK_BLOCK_SIZE) need_p2 = true;
    }
    return need_p2;
}

inline dsv41_mtp_2pass_batch_plan dsv41_mtp_2pass_plan_p2(int             n_batch,
                                                          const int *     slot_ids,
                                                          const int32_t * anchor_pos,
                                                          const int *     n_max_per_seq,
                                                          const int *     p1_lim,
                                                          const int32_t * p1_last_tok) {
    dsv41_mtp_2pass_batch_plan pl;
    for (int bi = 0; bi < n_batch; ++bi) {
        if (n_max_per_seq[bi] <= DSV41_DSPARK_BLOCK_SIZE || p1_last_tok[bi] < 0) continue;
        const int rem  = n_max_per_seq[bi] - p1_lim[bi];
        const int lim2 = (rem < 1) ? 1 : (rem > DSV41_DSPARK_BLOCK_SIZE ? DSV41_DSPARK_BLOCK_SIZE : rem);
        const int j    = pl.p2_cnt++;
        pl.p2_orig[(size_t) j]  = bi;
        pl.p2_slots[(size_t) j] = slot_ids[bi];
        pl.p2_anch[(size_t) j]  = p1_last_tok[bi];
        pl.p2_pos[(size_t) j]   = anchor_pos[bi] + p1_lim[bi];
        pl.p2_lim[(size_t) j]   = lim2;
    }
    return pl;
}

template <int MaxDraftCols>
inline void dsv41_mtp_2pass_merge(const dsv41_mtp_2pass_batch_plan & pl,
                                  const int32_t                      p2_drafts[][MaxDraftCols],
                                  const int32_t *                    p2_got,
                                  int32_t                            out_drafts[][MaxDraftCols],
                                  int32_t *                          out_n_drafts) {
    for (int j = 0; j < pl.p2_cnt; ++j) {
        const int bi    = pl.p2_orig[(size_t) j];
        const int n1    = (out_n_drafts[bi] < 0) ? 0 : (out_n_drafts[bi] > MaxDraftCols ? MaxDraftCols : out_n_drafts[bi]);
        const int room  = MaxDraftCols - n1;
        const int take2 = (p2_got[j] < room) ? p2_got[j] : room;
        for (int k = 0; k < take2; ++k) out_drafts[bi][n1 + k] = p2_drafts[j][k];
        if (take2 > 0) out_n_drafts[bi] = n1 + take2;
    }
}

struct dsv41_tribucket_step {
    int  start_pos      = 0;
    int  valid_tokens   = 0;
    int  replay_tokens  = 0;
    int  bucket_rows    = 8;
    int  bucket_idx     = 0;
};

struct dsv41_tribucket_plan {
    bool                              ok                = false;
    int                               start_pos         = 0;
    int                               n_tokens          = 0;
    int                               context_len       = 0;
    int                               end_pos           = 0;
    bool                              end_carry_pending = false;
    std::vector<dsv41_tribucket_step> steps;
};

dsv41_tribucket_plan dsv41_plan_tribucket_steps(int  start_pos,
                                                int  n_tokens,
                                                int  context_len,
                                                int  max_bucket        = 32,
                                                bool zero_replay_carry = false,
                                                int  max_final_bucket  = 0);

struct dsv41_dspark_draft_callbacks {
    int  (*available)(void *) = nullptr;
    int  (*draft)(void *, int32_t seq_id, const int32_t * prompt_tokens, int32_t n_prompt,
                  int32_t anchor_token, int32_t anchor_pos, int32_t n_max, int32_t * out_drafts) = nullptr;
    void (*on_accept)(void *, int32_t seq_id, int32_t n_accepted) = nullptr;
    void (*on_reset)(void *, int32_t seq_id, int32_t pos_from) = nullptr;
    void (*draft_batch)(void *, int32_t n_seqs,
                        const int32_t * seq_ids,
                        const int32_t * const * prompt_tokens,
                        const int32_t * n_prompts,
                        const int32_t * anchor_tokens,
                        const int32_t * anchor_pos,
                        const int32_t * n_max_per_seq,
                        int32_t * const * out_drafts,
                        int32_t * out_n_drafts) = nullptr;
    void * user_data = nullptr;
};

void         dsv41_register_dspark_draft_callbacks(const dsv41_dspark_draft_callbacks & cbs);
void         dsv41_unregister_dspark_draft_callbacks(void * user_data);
const void * dsv41_dspark_draft_c_api();

struct dsv41_neulink_patch_meta {
    bool        neulink_fused = false;
    std::string parity;       // "even", "odd", "both", or "mega"
    std::string sym_slot;     // "attn", "moe", "both", or "mega"
    std::string patch_table;  // filename relative to cache_dir
    int         patch_sites   = -1;  // >=0 overrides hardcoded 36/56 check (0 = allow any >0)
    int         slot_cap      = 0;   // manifest-declared per-request slot_cap (0 = infer from .axmodel)
};

struct dsv41_aot_manifest {
    int                                                          schema_version         = 0;
    int                                                          mapped_entries         = 0;
    int                                                          context_len            = 4096;
    int                                                          max_bucket_rows        = 32;
    bool                                                         dspark_v2              = false;
    bool                                                         has_mxfp8_lm_head      = false;
    bool                                                         has_batched_attn       = false;
    bool                                                         has_batched_attn_carry = false;
    bool                                                         has_neulink_fused      = false;
    std::map<std::string, std::string>                           shared_roles;
    std::vector<std::map<std::string, std::string>>              rank_roles;
    std::map<std::string, dsv41_neulink_patch_meta>              shared_neulink_meta;
    std::vector<std::map<std::string, dsv41_neulink_patch_meta>> rank_neulink_meta;
    // Mega-NVFP4 kernel templates (Verify B={2,4,8,16} & Prefill T=1024/2048/4096).
    bool                                                         has_mega_verify        = false;
    bool                                                         has_mega_prefill       = false;
    bool                                                         mega_rep_weights_2d    = false;
    std::string                                                  mega_dir;
    std::vector<std::map<std::string, std::string>>              mega_rank_roles;
    std::vector<std::map<std::string, dsv41_neulink_patch_meta>> mega_rank_neulink_meta;
};

struct dsv41_batched_seq_item {
    int slot_id     = 0;
    int start_pos   = 0;
    int active_rows = 1;
    int dst_row_off = 0;
};

struct dsv41_batched_ratio_meta {
    int                  n_pairs     = 0;
    std::vector<int32_t> main_base;
    std::vector<int32_t> valid_lengths;
    std::vector<int32_t> block_counts;
    std::vector<int32_t> pair_a_idx;
    std::vector<int32_t> pair_b_idx;
    std::vector<int32_t> main_write_dest;
    std::vector<int32_t> pair_rope_pos;
};

struct dsv41_batched_attn_meta {
    int                                     bucket_rows = 8;
    std::vector<int32_t>                    positions;
    std::vector<int32_t>                    swa_base;
    std::vector<int32_t>                    swa_write_dest;
    std::vector<uint8_t>                    valid_mask;
    std::array<dsv41_batched_ratio_meta, 3> ratio_meta;
};

dsv41_batched_attn_meta dsv41_build_batched_attn_meta(const std::vector<dsv41_batched_seq_item> & items,
                                                      int                                         bucket_rows,
                                                      int                                         context_len,
                                                      int                                         max_bucket       = 32,
                                                      bool                                        use_carry_pool   = false,
                                                      int                                         pool_slots       = 8,
                                                      int                                         carry_pool_slots = 0);

struct dsv41_ready_step_desc {
    int  valid_tokens  = 0;
    int  start_pos     = 0;
    bool mega_eligible = false;
};

struct dsv41_ready_step_group {
    std::vector<int> indices;
    int              span_rows = 0;
    bool             use_mega  = false;
};

// Pack final ready steps into Mega-Verify groups (size >= 2, <= max_mega_seqs) and
// legacy Super-Block groups (sum(valid_tokens) <= max_sb_rows, size <= max_sb_slots).
std::vector<dsv41_ready_step_group> dsv41_pack_ready_step_groups(
    const std::vector<dsv41_ready_step_desc> & steps,
    int                                        max_sb_rows,
    int                                        max_mega_seqs,
    int                                        max_sb_slots = 8);

struct dsv41_mega_wave_caps {
    bool ready_16384_ced  = false;
    bool ready_16384_full = false;
    bool ready_8192_ced   = false;
    bool ready_8192_full  = false;
    bool ready_4096_ced   = false;
    bool ready_4096_full  = false;
};

struct dsv41_mega_wave_choice {
    int  wave_rows     = 0;  // 16384, 8192, 4096, 2048, or 0 (none fits)
    bool ced_enc_only  = false;
    int  sp4_size_flag = 0;  // DSV41_SP4_FLAG_MEGA_T16384/T8192/T4096, or 0
};

// Greedy Mega-Prefill wave selector: prefers T=16384 -> T=8192 -> T=4096 -> T=2048 subject to
// remaining tokens, position caps, CED replay margin, and pipelined embedding chunk boundaries.
dsv41_mega_wave_choice dsv41_select_mega_prefill_wave(
    int                          pos_now,
    int                          rem_now,
    int                          reserve_tail,
    bool                         need_logits,
    bool                         use_ced_macro,
    bool                         can_dec_tail,
    int                          ced_margin,
    int                          pos_lim_ced,
    int                          pos_lim_full,
    const dsv41_mega_wave_caps & caps,
    int                          max_pipe_wave = 16384);

struct dsv41_macro_tail_plan {
    int  partial_n     = 0;
    bool ced_enc_only  = false;
    bool is_dec_tail   = false;
    int  dec_tail_rows = 0;
};

// Plan the final partial (< 2048) Macro-Prefill chunk for 20L CED=1 or Full-40L CED=0.
// In Full-40L (both Mega-Prefill and SP4), align to even tokens (leaving k_ced_dec_tail_rows for
// 12-SB + DSpark) instead of 256-row truncation, eliminating up to 255 rows of T=8 tail latency.
dsv41_macro_tail_plan dsv41_plan_macro_partial_tail(
    int  start_pos,
    int  n_tok,
    int  consumed,
    int  reserve_tail,
    bool need_logits,
    bool use_ced_macro,
    bool can_dec_tail,
    bool mega_full40_ready,
    bool dspark_ready,
    int  pos_lim_ced,
    int  pos_lim_full,
    int  k_sp4_partial_min   = 96,
    int  k_ced_dec_tail_rows = 8);

int  dsv41_kv_pool_capacity(int context_len, int max_bucket, int ratio);
bool dsv41_parse_aot_manifest_json(const std::string & json_text, int world, dsv41_aot_manifest & out);
bool dsv41_load_aot_manifest_file(const std::string & path, int world, dsv41_aot_manifest & out);
bool dsv41_merge_mega_manifest_file(const std::string & mega_dir, int world, dsv41_aot_manifest & inout);

constexpr int DSV41_LM_TOPK_PER_RANK = 256;

struct dsv41_row_topk {
    bool     valid   = false;
    int32_t  n_ranks = 0;
    uint16_t val[4][DSV41_LM_TOPK_PER_RANK]{};
    int32_t  idx[4][DSV41_LM_TOPK_PER_RANK]{};
};

void dsv41_write_output_logits_row(float * row_logits, int32_t vocab_size,
                                   int32_t best_id, float best_val, bool clear_background = true);
void dsv41_write_output_logits_row_topk(float * row_logits, int32_t vocab_size,
                                        const dsv41_row_topk & topk,
                                        int32_t best_id, float best_val, bool clear_background = true);

// Quantization & weight packing kernels (implemented in dsv41_quant.cpp).
void dsv41_nvfp4_g16_to_mxfp4_g32(const uint8_t * packed_in, const uint8_t * scale_fp8, float scale2,
                                  uint8_t * packed_out, uint8_t * scale_e8m0_out,
                                  int64_t rows, int64_t half_cols, int64_t scale_cols);
void dsv41_pack_bf16_to_mxfp8_g32(const uint16_t * src_bf16, uint8_t * dst_fp8, uint8_t * dst_e8m0,
                                  int64_t rows, int64_t cols);
void dsv41_mxfp4_g32_to_nvfp4_g16_scales(const uint8_t * src_e8m0, uint8_t * dst_e4m3,
                                         int64_t rows, int64_t g32);
void dsv41_nvfp4_rescale_s2_to_fixed64(const uint8_t * scale_fp8_in, float scale2,
                                       uint8_t * scale_fp8_out, int64_t rows, int64_t scale_cols);
void dsv41_pack_bf16_to_nvfp4_g16(const uint16_t * src_bf16, uint8_t * dst_packed, uint8_t * dst_e4m3,
                                  int64_t rows, int64_t cols);
void dsv41_mxfp8_g32_to_nvfp4_g16(const uint8_t * src_fp8, const uint8_t * src_e8m0,
                                  uint8_t * dst_packed, uint8_t * dst_e4m3,
                                  int64_t rows, int64_t cols);

}  // namespace axera

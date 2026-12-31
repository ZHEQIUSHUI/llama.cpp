#pragma once

#include <cstdint>
#include <functional>
#include <vector>

namespace axera {

// Zero-copy CMM descriptor for Target dflash_taps ([tap_slots, rows_stride, hidden] BF16).
struct dflash_tap_cmm {
    const void * cmm_ctx = nullptr;  // opaque ggml_backend_axera_buffer_context*
    void *   vir         = nullptr;
    uint64_t phy         = 0;
    uint32_t bytes       = 0;
    int32_t  tap_slots   = 0;  // e.g. 9 (slots 0..7 + sentinel 8)
    int32_t  rows_stride = 0;  // row pitch per tap slot (e.g. 8 for verify, 256 for prefill)
    int32_t  valid_rows  = 0;  // live rows in this batch
    int32_t  row0        = 0;  // starting row index in llama batch_in
    int32_t  hidden      = 0;  // hidden dimension (e.g. 2048)
};

using dflash_commit_fn = std::function<bool(int32_t                seq_id,
                                            const dflash_tap_cmm * vtaps,
                                            const uint16_t *       staged_ctx_raw,
                                            int32_t                staged_rows,
                                            int32_t                hidden,
                                            int32_t                row_beg,
                                            int32_t                n_rows,
                                            const int32_t *        pos)>;

using dflash_project_chunk_fn = std::function<bool(const dflash_tap_cmm &  chunk_taps,
                                                   int32_t                 live_rows,
                                                   std::vector<uint16_t> & out_bf16)>;

using dflash_seq_rm_fn = std::function<void(int32_t seq_id, int32_t pos_from)>;

using dflash_draft_dflash2_fn = std::function<bool(int32_t         n_slots,
                                                   const int32_t * seq_ids,
                                                   const int32_t * anchor_ids,
                                                   const int32_t * anchor_pos,
                                                   int32_t         block_tokens,
                                                   int32_t         mask_token_id,
                                                   float *         out_lattice,
                                                   int32_t         out_stride)>;

void dflash_bridge_register_draft(dflash_commit_fn        commit_cb,
                                  dflash_project_chunk_fn project_chunk_cb,
                                  dflash_seq_rm_fn        seq_rm_cb);
void dflash_bridge_register_draft_dflash2(dflash_draft_dflash2_fn draft_dflash2_cb);
bool dflash_bridge_draft_dflash2(int32_t         n_slots,
                                 const int32_t * seq_ids,
                                 const int32_t * anchor_ids,
                                 const int32_t * anchor_pos,
                                 int32_t         block_tokens,
                                 int32_t         mask_token_id,
                                 float *         out_lattice,
                                 int32_t         out_stride);
void dflash_bridge_unregister_draft();
bool dflash_bridge_draft_registered();

struct dflash_fc_banks_cmm {
    const void * w_cmm    = nullptr;
    void *       w_vir    = nullptr;
    uint32_t     w_bytes  = 0;
    const void * s_cmm    = nullptr;
    void *       s_vir    = nullptr;
    uint32_t     s_bytes  = 0;
    const void * z_cmm    = nullptr;
    void *       z_vir    = nullptr;
    uint32_t     z_bytes  = 0;
    int32_t      num_taps = 0;
};

void dflash_bridge_set_fc_ready(bool ready);
bool dflash_bridge_fc_ready();
void dflash_bridge_set_fc_banks(const dflash_fc_banks_cmm & banks);
bool dflash_bridge_get_fc_banks(dflash_fc_banks_cmm * out);
void dflash_bridge_set_target_8x4(bool ready);
void dflash_bridge_set_draft_8x4(bool ready);
bool dflash_bridge_has_8x4();
// Multi-slot 8x8 DFlash2 mode: 0=off/absent, 1=auto (adaptive 8x4<->8x8<->batch8), 2=forced 8x8.
void dflash_bridge_set_target_8x8_mode(int mode);
void dflash_bridge_set_draft_8x8(bool ready);
int  dflash_bridge_has_8x8();
// Multi-slot 16x4 / 16x8 DFlash2 mode (NP=9..16, s16 pools): 0=off/absent, 1=auto (16x4<->16x8<->batch16), 2=forced 16x8.
void dflash_bridge_set_target_16x4(bool ready);
void dflash_bridge_set_draft_16x4(bool ready);
bool dflash_bridge_has_16x4();
void dflash_bridge_set_target_16x8_mode(int mode);
void dflash_bridge_set_draft_16x8(bool ready);
int  dflash_bridge_has_16x8();

void dflash_bridge_register_target(bool on);
bool dflash_bridge_target_registered();

void dflash_bridge_configure(const int32_t * target_layer_ids, uint32_t n_layers, int32_t block_size);
std::vector<int32_t> dflash_bridge_target_layer_ids();
int32_t dflash_bridge_block_size();
void    dflash_bridge_set_max_ctx_rows(int32_t max_rows);
int32_t dflash_bridge_max_ctx_rows();
void    dflash_bridge_set_skip_prefill_taps(bool skip);
bool    dflash_bridge_skip_prefill_taps();
void    dflash_bridge_set_slot_rem_after(int32_t seq_id, int32_t rem_after);
void    dflash_bridge_clear_slot_rem_after();
int32_t dflash_bridge_slot_rem_after(int32_t seq_id);

// True when Target -> Draft zero-copy CMM handoff is active and ready.
bool dflash_bridge_zero_copy_taps();

// Target-side lifecycle hooks (called by qwen35_moe_sgl).
void dflash_bridge_begin_target_batch();
void dflash_bridge_begin_slot(int32_t seq_id);
void dflash_bridge_publish_vtaps(const dflash_tap_cmm & vtaps, int32_t seq_id = 0);
void dflash_bridge_publish_ctx_raw(const uint16_t * ctx_raw_bf16, int32_t n_rows, int32_t hidden, int32_t seq_id = 0);
bool dflash_bridge_stage_prefill_chunk(const dflash_tap_cmm & chunk_taps, int32_t live_rows, int32_t seq_id = 0);
bool dflash_bridge_stage_prefill_mixed(const dflash_tap_cmm & chunk_taps, int32_t total_rows,
                                       const int32_t * seq_ids, const int32_t * row_begs,
                                       const int32_t * row_lens, int32_t n_reqs);

// Speculative-runtime hooks (called via ggml_axera_dflash).
bool dflash_bridge_commit_context(int32_t row_beg, int32_t n_rows, const int32_t * pos, int32_t seq_id = 0);
void dflash_bridge_seq_rm(int32_t pos_from, int32_t seq_id = 0);

// Greedy NPU draft-ID fast path.
void    dflash_bridge_set_greedy_draft(bool enabled);
bool    dflash_bridge_greedy_draft();
void    dflash_bridge_publish_draft_ids(const int32_t * ids, int32_t n);
int32_t dflash_bridge_take_draft_ids(int32_t * ids, int32_t max_n);

// DSpark speculative helper: truncate a draft block [anchor, d1..d_{B-1}] at the first position
// whose prefix confidence falls below `threshold` (returns accepted draft count in [0, n_draft]).
int32_t dspark_truncate_by_confidence(const float * conf, int32_t n_draft, float threshold);

// Reset all bridge state (for unit tests).
void dflash_bridge_reset_for_test();

}  // namespace axera

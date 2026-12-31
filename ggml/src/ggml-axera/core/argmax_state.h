// The host side of the combined final-RMSNorm + lm-head + greedy-argmax kernel.
//
// The adapter publishes one (id, logit) per output row after the combined head has run. common/sampling.cpp enables
// this only for a pure greedy chain and takes the row belonging to the host logits buffer it is about to sample;
// every other chain reads the full logits that the same kernel wrote. The state is process-wide, matching the
// adapter's single sequence.
#pragma once

#include <cstddef>
#include <cstdint>

namespace axera {

// Returns the combined head's row count (0 when disabled or no combined lm_head role is loaded). `ids` are the
// model's suppress tokens (all -INFINITY logit biases); a suppressed winner forces the full-logits fallback.
int  argmax_configure(bool enabled, const int32_t * ids, int32_t n);
void argmax_reset();
void argmax_set_direct_ok(bool ok);
void argmax_set_batch_mode(int mode);
void argmax_set_batch_suppress(const int32_t * ids, int32_t n);
bool argmax_has_suppress();
bool argmax_wanted();
bool argmax_can_publish(const int32_t * ids, int32_t rows);
bool argmax_publish(const int32_t * ids, const float * logits, int32_t rows, const void * rows_base, size_t row_stride);
int  argmax_published();
int  argmax_take(int idx, const void * row_logits, int32_t * id, float * logit);
// the caller is sampling a speculative draft row: its graph publishes one row and consumes it immediately, but the
// adapter hands the sampler a copy of a row the fused draft head does not write (so the row cannot identify it)
void argmax_draft_scope(bool on);
void argmax_chain_set_n(int n);
// the fused draft chain: the adapter computes all of a round's draft tokens in one graph and leaves them here
void argmax_chain_set_available(bool on);
bool argmax_chain_available();
int  argmax_chain_n();
void argmax_chain_publish(const int32_t * ids, const float * logits, int n);
int  argmax_chain_take(int32_t * ids, float * logits, int max_n);
using argmax_chain_direct_fn = bool (*)(int32_t first_id, int32_t pos0, const float * h_in,
                                        int n_chain, int32_t * out_ids, void * user);
void argmax_chain_set_direct(argmax_chain_direct_fn fn, void * user);
bool argmax_chain_direct_available();
bool argmax_chain_run_direct(int32_t first_id, int32_t pos0, const float * h_in,
                             int n_chain, int32_t * out_ids);
// largest chain the model's verify kernel can consume (rows - 1); 0 = unknown
void argmax_chain_set_max(int n);
int  argmax_chain_max();

// Direct NPU DFlash2 hooks (registered by qwen4exp when dflash2-banks.json is present)
using dflash2_set_active_fn        = void (*)(bool active, void * user);
using dflash2_draft_direct_fn      = int  (*)(int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min,
                                              int32_t * out_ids, void * user);
using dflash2_draft_direct_batch_fn = int (*)(int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                              const int32_t * anchor_pos, const int * n_max, float p_min,
                                              int32_t * out_ids, int * out_got, void * user);
using dflash2_notify_accept_fn     = void (*)(int n_accepted_total, int32_t next_pos, void * user);
using dflash2_notify_accept_seq_fn = void (*)(int32_t seq_id, int n_accepted_total, int32_t next_pos, void * user);
using dflash2_notify_reset_fn      = void (*)(int32_t pos_from, void * user);
using dflash2_notify_reset_seq_fn  = void (*)(int32_t seq_id, int32_t pos_from, void * user);
using dflash2_set_prefill_rem_fn   = void (*)(int64_t rem_after, void * user);
using dflash2_set_prefill_rem_seq_fn = void (*)(int32_t seq_id, int64_t rem_after, void * user);
// Returns 0=off, 1=8x4 for np>=5 (Qwen4), 2=8x4 for np>=2 (Q38FN)
using dflash2_has_8x4_fn             = int  (*)(void * user);
// Returns 0=off/absent, 1=auto (adaptive 8x8<->8x4<->batch8), 2=forced 8x8
using dflash2_has_8x8_fn             = int  (*)(void * user);
// Returns 0=off/absent, 1=ready (NP=9..16)
using dflash2_has_16x4_fn            = int  (*)(void * user);
// Returns 0=off/absent, 1=auto (adaptive 16x4<->16x8<->batch16), 2=forced 16x8 (NP=9..16)
using dflash2_has_16x8_fn            = int  (*)(void * user);
using dflash2_set_bypass_t1_fn       = void (*)(bool bypass, void * user);

struct dflash2_hooks {
    dflash2_set_active_fn          set_active          = nullptr;
    dflash2_draft_direct_fn        draft_direct        = nullptr;
    dflash2_draft_direct_batch_fn  draft_direct_batch  = nullptr;
    dflash2_notify_accept_fn       notify_accept       = nullptr;
    dflash2_notify_accept_seq_fn   notify_accept_seq   = nullptr;
    dflash2_notify_reset_fn        notify_reset        = nullptr;
    dflash2_notify_reset_seq_fn    notify_reset_seq    = nullptr;
    dflash2_set_prefill_rem_fn     set_prefill_rem     = nullptr;
    dflash2_set_prefill_rem_seq_fn set_prefill_rem_seq = nullptr;
    dflash2_has_8x4_fn             has_8x4             = nullptr;
    dflash2_has_8x8_fn             has_8x8             = nullptr;
    dflash2_has_16x4_fn            has_16x4            = nullptr;
    dflash2_has_16x8_fn            has_16x8            = nullptr;
    dflash2_set_bypass_t1_fn       set_bypass_t1       = nullptr;
    void *                         user                = nullptr;
};

void dflash2_register(const dflash2_hooks & hooks);
void dflash2_unregister(void * user);
bool dflash2_available();
void dflash2_set_active(bool active);
int  dflash2_draft_direct(int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min, int32_t * out_ids);
int  dflash2_draft_direct_batch(int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                const int32_t * anchor_pos, const int * n_max, float p_min,
                                int32_t * out_ids, int * out_got);
void dflash2_notify_accept(int n_accepted_total, int32_t next_pos);
void dflash2_notify_accept_seq(int32_t seq_id, int n_accepted_total, int32_t next_pos);
void dflash2_notify_reset(int32_t pos_from);
void dflash2_notify_reset_seq(int32_t seq_id, int32_t pos_from);
void dflash2_set_prefill_rem(int64_t rem_after);
void dflash2_set_prefill_rem_seq(int32_t seq_id, int64_t rem_after);
int  dflash2_has_8x4();
int  dflash2_has_8x8();
int  dflash2_has_16x4();
int  dflash2_has_16x8();
void dflash2_set_bypass_t1(bool bypass);

}  // namespace axera

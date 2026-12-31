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
bool argmax_wanted();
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
void argmax_set_batch_all_greedy(bool all_greedy);
bool argmax_batch_all_greedy();
void argmax_set_batch_greedy_mask(uint64_t mask, int n_rows);
void argmax_set_batch_greedy_mask128(uint64_t mask_lo, uint64_t mask_hi, int n_rows);
bool argmax_row_is_greedy(int row, int total_rows);
void argmax_set_ubatch_mode(bool publish_ok, bool direct_alias_ok);
bool argmax_direct_alias_ok();
// Per-batch -INFINITY suppress token IDs (e.g. ignore_eos EOG bias). n < 0 clears the per-batch override.
void argmax_set_batch_suppress(const int32_t * ids, int32_t n);
bool argmax_has_suppress();
bool argmax_can_publish(const int32_t * ids, int32_t rows);

}  // namespace axera

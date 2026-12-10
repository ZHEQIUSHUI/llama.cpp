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

using dflash_direct_available_fn = bool (*)(void * user);
using dflash_direct_n_max_fn = int (*)(void * user);
using dflash_direct_layers_fn = int (*)(int32_t * out, int max_n, void * user);
using dflash_direct_reset_fn = bool (*)(void * user);
using dflash_direct_context_fn = bool (*)(const float * taps, const int32_t * positions,
                                          int n, void * user);
using dflash_direct_draft_fn = bool (*)(int32_t first_id, int32_t pos0, int n,
                                        int32_t * out_ids, void * user);

void argmax_dflash_set_direct(
        dflash_direct_available_fn available,
        dflash_direct_n_max_fn     n_max,
        dflash_direct_layers_fn    target_layers,
        dflash_direct_reset_fn     reset,
        dflash_direct_context_fn   context,
        dflash_direct_draft_fn     draft,
        void *                     user);
bool argmax_dflash_available();
int  argmax_dflash_n_max();
int  argmax_dflash_target_layers(int32_t * out, int max_n);
bool argmax_dflash_reset();
bool argmax_dflash_context(const float * taps, const int32_t * positions, int n);
bool argmax_dflash_draft(int32_t first_id, int32_t pos0, int n, int32_t * out_ids);

}  // namespace axera

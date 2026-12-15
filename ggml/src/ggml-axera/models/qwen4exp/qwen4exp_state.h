// Axera NPU backend: Qwen3.8-Flash-Next's host-side sequence state transitions.
//
// The decode and prefill kernels keep their mutable state in six CMM tensors:
// qsa_cache/qsa_raw/qsa_pooled/gdn_state/gdn_conv/ple_state.  This file has no
// Axera dependency so the reset and prefill-to-decode copy can be tested on
// x86 with plain malloc'ed buffers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace axera {
namespace qwen4exp_state {

struct extent {
    std::string name;
    int         layers    = 0;
    size_t      pre_bytes = 0;
    size_t      dec_bytes = 0;
};

struct range_ops {
    std::function<void(void *, size_t)> invalidate;
    std::function<void(void *, size_t)> flush;
};

// True when prefill and decode expose exactly the same mutable state banks.
// Equal total bytes alone are not enough: a view is only safe when every bank
// in either side has a same-sized counterpart in the other side.
bool shareable_state(const std::map<std::string, size_t> & prefill,
                     const std::map<std::string, size_t> & decode);

// The GDN/QSA layer counts of one model.  The PLE state is always one row.
struct layout {
    int gdn = 0;
    int qsa = 0;
};

// The number of layer rows in one state tensor; 0 for an unknown name.
int layers(const std::string & name, const layout & model);

// Bytes of one QSA layer that a sequence of ``cells`` tokens can read.  The
// three state banks have different padding: cache pages hold 256 cells, raw
// rows are four-cell blocks plus four look-ahead rows, and pooled rows are one
// four-cell block each.  ``pages`` is the bank's compiled page count and
// ``bank_bytes`` its full tensor size.  The result is at most one layer's
// bytes and is meant to be applied at every layer's stride.
size_t qsa_prefix_bytes(const std::string & name, size_t bank_bytes, int layers, int pages,
                        int64_t cells);

// Bytes of one QSA layer that reset must clear before a new sequence.  The
// indexer scores the entire compiled pooled table and masks invisible blocks
// afterwards, so a non-finite stale pooled block can still leak into softmax.
// Cache and raw only need the written prefix.
size_t qsa_reset_bytes(const std::string & name, size_t bank_bytes, int layers, int pages,
                       int64_t cells);

// Bytes of a page-major QSA pool ([alloc_pages * n_qsa, ...]) touched by
// ``cells`` tokens.  All layers of each page are contiguous, so the dirty
// prefix is a single span from byte 0.
size_t qsa_paged_prefix_bytes(size_t bank_bytes, int pages, int64_t cells);

// Byte offset and byte length of the single active page of a paged QSA bank
// (such as ``qsa_raw_tail``) at ``cell``.  Returns used_bytes = 0 when
// ``cell == pages * 256`` (full context).
void qsa_paged_active_tail_slice(size_t bank_bytes, int pages, int64_t cell,
                                 size_t & byte_offset, size_t & used_bytes);

// memset to zero followed by a cache flush.  When invalidate is false, the
// caller promises that the whole range is overwritten by the memset, so stale
// cache lines cannot survive.  That saves the invalidate pass on a large CMM
// memset.  The flush is still required before the NPU reads the zeroes.
void reset(void * p, size_t bytes, const range_ops & ops, bool invalidate = true);

// Copy every layer a fresh prefill page wrote into the decode state.  The copy
// is min(prefill layer bytes, decode layer bytes); a decode layer wider than the
// prefill layer gets a zeroed tail, so the result does not depend on the previous
// sequence having been decoded or on how a partial layer was left before.
void copy_prefill_to_decode(const extent & e, void * pre, void * dec, bool invalidate_prefill,
                            const range_ops & ops);

// The reverse transition: a batch may resume at a non-zero cell after a decode
// tail, then cross a page boundary and use prefill again.  Copy the decode
// state back into the prefill buffers using the same layer-wise min/zero-tail
// rule.
void copy_decode_to_prefill(const extent & e, void * dec, void * pre, bool invalidate_decode,
                            const range_ops & ops);

enum class batch_part_kind {
    prefill,
    decode,
};

struct batch_part {
    batch_part_kind kind = batch_part_kind::decode;
    int64_t         start = 0;
    int             rows  = 0;
};

// Split one host batch into page-aligned prefill stretches and the decode rows
// needed to reach the first page boundary.  With ``tail_prefill`` the last
// short page also stays on the prefill path; without it the old schedule sends
// that tail through T=1 decode.  ``leading_partial_prefill`` additionally keeps
// the first short page of a mid-page batch on the prefill path: the recurrent
// state and the KV cache already sit at ``c0``, so the kernels can consume the
// remainder of that page directly.  The result is fully determined by its
// inputs; it is independent of runtime state.
std::vector<batch_part> plan_batch(int64_t c0, int rows, bool tail_prefill = false,
                                  bool leading_partial_prefill = false);

struct decode_scalars {
    int32_t prefix         = 0;
    int32_t kv_length      = 0;
    int32_t query_count    = 0;
    int32_t cache_location[2] = { 0, 0 };
    int32_t cos_block_base = 0;
};

// The scalar decode inputs for a batch of T cells at c0.  The indexer's
// compressed cache block holds ``index_compress`` cells (4 for both Qwen4
// sizes).
decode_scalars scalars(int64_t c0, int T, int index_compress = 4);

// GDN's prior-state scale: a fresh prefill page does not read an old state.
float state_active(int64_t c0);

uint64_t fnv1a(const void * p, size_t bytes);

}  // namespace qwen4exp_state
}  // namespace axera

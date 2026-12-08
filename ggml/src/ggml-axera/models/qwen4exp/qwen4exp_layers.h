// Axera NPU backend: Qwen3.8-Flash-Next's host-scheduled layered plans.
//
// The manifest's top-level prefill_layers and decode_layers objects are the
// contracts between the one-layer kernels and this adapter.  This file
// contains only the plans and residual ping-pong; tests can use it without the
// Axera runtime.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace axera {
namespace qwen4exp_layers {

enum class kind {
    gdn,
    qsa,
    ple,
    head,
};

struct tensor {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    size_t               bytes = 0;
};

struct call {
    kind kernel = kind::gdn;
    int  layer  = -1;
    int  index  = -1;
};

struct moe_tier {
    int         rows = 0;   // pages * page_rows
    std::string role;       // pre_moe_256/1024/2048/4096
    double      cost_ms = 0.0;  // measured board time for one call; 0 selects a row-based default
    // Optional valid-row whitelist for kernels that are only correct when the
    // capacity is filled.  Empty means every row count up to ``rows`` is valid.
    std::vector<int> allowed_rows;
};

// The model dimensions shared by every scheduled kernel.  A manifest may
// carry them in its top-level model_config object; when it does not, the
// parser derives them from the residual, scratch, state and head descriptors
// so the older Flash-Next manifests remain valid.
struct model_config {
    int                      hidden    = 0;
    int                      branches  = 0;
    int                      vocab     = 0;
    int                      rotary    = 0;
    int                      index_compress_ratio = 4;
    int                      ngram_row_elems = 0;  // PLE embedding width per n-gram head
    int                      ple_vocab = 0;        // PLE n-gram table rows
    int                      n_layers  = 0;
    int                      n_gdn     = 0;
    int                      n_qsa     = 0;
    std::vector<std::string> layer_types;
    // Zero-based layer indices before which the PLE call runs.  HF's
    // ple_layer_ids are one-based, so [2] becomes {1}.
    std::vector<int>         ple_layers;
};

struct plan {
    int                                   version = 0;
    bool                                  decode  = false;
    bool                                  verify  = false;
    int                                   rows    = 0;
    int                                   cores   = 0;
    std::string                           residual_dtype;
    std::vector<int64_t>                  residual_shape;
    std::vector<std::string>              residual_buffers;
    std::string                           residual_mid;
    size_t                                residual_bytes = 0;
    model_config                          model;

    // ABI v2 layer-first prefill.  ``page_rows`` is the mixer page (256); the
    // residual ping-pong buffers hold ``max_pages`` contiguous pages so one
    // MoE call can consume a whole group.  v1 prefill/decode leave
    // ``layer_first`` false.
    bool                                  layer_first = false;
    int                                   page_rows   = 0;
    int                                   max_pages   = 0;
    std::string                           head_pages  = "last";
    std::vector<moe_tier>                 moe_tiers;
    // The kernels named by pre_gdn/pre_qsa/ple are allowed to receive a final
    // page with fewer than page_rows valid rows.  This is an explicit manifest
    // contract: QSA's indexer and PLE's conv state are not covered by the
    // generic valid_tokens input in older packages.
    bool                                  tail_prefill = false;

    std::vector<tensor>                   scratch;
    std::vector<call>                     calls;
};

// One step of the layer-first schedule.  ``step == nullptr && moe`` is a
// trailing MoE call for ``layer``; otherwise it is the mixer/PLE/head ``step``
// for page ``page``.  Mixer steps read the residual page ``res_in`` and write
// res_mid; PLE steps read ``res_in`` and write ``res_out``; a MoE step writes
// the whole ``res_out`` buffer.  Head steps only read ``res_in``.
struct group_visit {
    const call * step    = nullptr;
    bool         moe     = false;
    int          layer   = -1;
    int          page    = -1;
    int          res_in  = 0;
    int          res_out = 1;
};

// One scheduled kernel and the residual buffers it reads/writes.  A head call
// has residual=false and does not swap the buffers.
struct visit {
    const call * step      = nullptr;
    int          res_in    = -1;
    int          res_out   = -1;
    bool         residual  = false;
};

// Parse and fully validate one manifest.json section.  Throws
// std::invalid_argument with the offending field when the section is present
// but incomplete.  parse_prefill requires prefill_layers; parse_decode
// requires decode_layers.
plan parse_prefill(const std::string & manifest_json);
plan parse_decode(const std::string & manifest_json);
plan parse_verify(const std::string & manifest_json);

// The host exchange order derived from the validated call list.
std::vector<visit> execution_path(const plan & p);

// ABI v2 layer-first order for one MoE group of ``pages`` 256-row pages.  For
// every layer it emits the P mixer calls in page order, then one MoE call.
// PLE is emitted for every page between layer 0 and layer 1.  Head is emitted
// for the last page (``head_pages == "last"``) or every page ("all").
std::vector<group_visit> layer_first_path(const plan & p, int pages);

// One MoE group chosen by plan_prefill_groups().  ``tier`` indexes moe_tiers.
struct prefill_group {
    int    pages = 0;
    int    tier  = -1;
    double cost_ms = 0.0;
};

// One contiguous layer-first prefill run.  ``rows`` is the number of valid
// rows in the run; the final page may have fewer than page_rows rows.
struct prefill_run {
    int first_page = 0;
    int pages      = 0;
    int rows       = 0;
    int valid_last = 0;
    int tier       = -1;
};

// Split ``total_pages`` full pages into MoE groups.  Every tier is
// capacity-based, subject to its optional ``allowed_rows`` contract.  The split
// minimizes the sum of the tier costs (manifest ``cost_ms``), then the number
// of calls, then prefers larger groups.
std::vector<prefill_group> plan_prefill_groups(const plan & p, int total_pages);

// The same split when the final page may be partially filled.  A tier with a
// non-empty ``allowed_rows`` list is considered only for exactly those valid
// row counts.
std::vector<prefill_group> plan_prefill_groups(const plan & p, int total_pages, int64_t total_rows);

// The same split for a batch of valid rows whose first row is page-aligned.
std::vector<prefill_run> plan_prefill_runs(const plan & p, int64_t total_rows);

// The cheapest MoE tier that can hold ``pages`` pages.  Throws when no tier is
// large enough; an undersized group must never be silently padded.
const moe_tier & moe_tier_for(const plan & p, int pages);

// The cheapest tier that can hold ``pages`` rows and accepts ``valid_rows``.
const moe_tier & moe_tier_for(const plan & p, int pages, int valid_rows);

// The MoE role selected by moe_tier_for(), or "" when no tier is large enough.
std::string moe_role_for(const plan & p, int pages);
std::string moe_role_for(const plan & p, int pages, int valid_rows);

// Whether a tier's exact-fill contract permits ``valid_rows``.
bool tier_allows_rows(const moe_tier & tier, int valid_rows);

// Pages whose rows contain at least one requested logits row.  ``out_rows``
// maps every row of the ``pages``-page group to its caller output row, or to
// -1 when the caller does not need logits for that row.  A null map means
// every row is requested.  Layer-first prefill runs the 256-row ``head`` kernel
// on exactly these pages; the caller publishes the page before the next one
// runs, because one page of logits (about 254 MiB) is reused in place.
std::vector<int> logit_pages(const plan & p, int pages, const int32_t * out_rows, int rows);

size_t dtype_bytes(const std::string & dtype);

}  // namespace qwen4exp_layers
}  // namespace axera

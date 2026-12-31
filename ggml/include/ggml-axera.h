#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_AXERA_NAME "AXERA"

// Optional synchronous Omni callback. BF16 rows are valid only during the call.
// Register on the calling thread and clear after the packed prefill completes.
typedef void (*ggml_axera_omni_cb)(void * user, int64_t first, int rows, const uint16_t * data);
GGML_BACKEND_API void ggml_backend_axera_set_omni_cb(ggml_axera_omni_cb callback, void * user);

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_axera_init(void);

GGML_BACKEND_API bool ggml_backend_is_axera(ggml_backend_t backend);

// device memory (CMM): host-visible, usable by the CPU backend as well
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_axera_buffer_type(void);
// the llama.cpp KV / recurrent-state caches: lazily-backed host memory for the adapters that keep the state in their
// own pools (nothing reads them), else CMM; llama.cpp asks for it through the registry ("ggml_backend_axera_kv_buffer_type")
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_axera_kv_buffer_type(void);
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_axera_lazy_buffer_type(void);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_axera_reg(void);

// the host sampler's side of the fused lm_head.topk kernel (common/sampling.cpp), fetched through the registry's
// proc address ("ggml_backend_axera_npu_sampling"); NULL when the manifest has no such kernel
typedef struct ggml_axera_npu_sampling {
    // the chain the host will run; returns the kernel's candidate count K, 0 when the chain is unsupported
    int (*configure)(int enabled, int32_t top_k, float top_p, float min_p, float temp_sumexp, float temp_minp,
                     int32_t penalty_last_n, float repeat, float freq, float present);
    void (*reset)(void);
    void (*accept)(int32_t token);
    // the adapter's next row of candidates (verification rows are taken in order): sorted by logit, the penalised
    // logits and their token ids, max and the full-vocabulary sum(exp((l - max) / temp)).
    // 1: candidates, 0: none (the full logits are already the path), -1: this row needs its full logits
    int (*take)(float * values, int32_t * ids, int32_t max_k, int32_t * n, float * vmax, float * sumexp);
    // compute the full logits row requested by take() == -1 (the adapter's regular head), for graph logits index idx,
    // into out[0..n); 1 on success
    int (*full_row)(int32_t idx, float * out, int32_t n);
    // the penalty state, for a sampler checkpoint: restore bumps the generation and republishes the restored rows
    void * (*save)(void);
    void   (*restore)(void * state);
    void   (*free_state)(void * state);
    // the configuration's id: a sampler that is freed disables the path only when it still owns it
    int64_t (*config_id)(void);
} ggml_axera_npu_sampling;

// The combined final-RMSNorm + lm-head + greedy-argmax head: common/sampling.cpp uses the NPU's (id, logit) for a
// pure greedy chain instead of reading the full logits. Fetched through the registry proc address
// "ggml_backend_axera_argmax"; NULL when the loaded manifest has no combined lm_head role.
typedef struct ggml_axera_argmax {
    // 1: enable for this pure greedy chain (ids: the model's suppress tokens), returns the head's row count; 0: off
    int  (*configure)(int enabled, const int32_t * ids, int32_t n);
    void (*reset)(void);
    // the published row for logits index idx whose host row is row_logits (the buffer identifies the graph, so a
    // draft/catch-up graph publishing between a target verify and host sampling cannot replace the target's row);
    // 0: no fused row (read the full logits instead)
    int  (*take)(int idx, const void * row_logits, int32_t * id, float * logit);
    // sampling a speculative draft row: its own graph published the row just consumed (see argmax_take)
    void (*draft_scope)(int on);
    // the fused draft chain: the adapter computes a whole round's draft ids in one graph
    void (*chain_set_n)(int n);
    int  (*chain_available)(void);
    int  (*chain_take)(int32_t * ids, float * logits, int max_n);
    // direct draft chain: runs n_chain MTP steps on the adapter without a ctx_dft graph
    int  (*chain_direct_available)(void);
    int  (*chain_run_direct)(int32_t first_id, int32_t pos0, const float * h_in, int n_chain, int32_t * out_ids);
    // qwen4exp: largest draft chain the target verify kernel can consume, i.e. ver4_rows - 1; 0 if unknown
    int  (*chain_max_n)(void);
    // multi-slot server hint: 1 iff every output row in the upcoming target batch uses a pure NPU-argmax greedy sampler
    void (*set_batch_all_greedy)(int all_greedy);
    // per-output-row greedy bitmask for mixed batches (bit r = 1 iff output row r uses a pure NPU-argmax greedy sampler, r < 64)
    void (*set_batch_greedy_mask)(uint64_t mask, int n_rows);
    // per-ubatch hint from llama_context::decode:
    //   publish_ok      = 1 iff this is the sole ubatch of the logical batch and output rows need no reorder swaps
    //   direct_alias_ok = 1 iff publish_ok and llama_context aliases logits.data = t_logits->data (no host copy)
    void (*set_ubatch_mode)(int publish_ok, int direct_alias_ok);
    // per-batch -INFINITY suppress token IDs for multi-slot greedy batches (n < 0 clears per-batch override)
    void (*set_batch_suppress)(const int32_t * ids, int32_t n);
    // per-output-row 128-bit greedy bitmask for mixed batches up to NP=16 (16x8 = 128 rows)
    void (*set_batch_greedy_mask128)(uint64_t mask_lo, uint64_t mask_hi, int n_rows);
} ggml_axera_argmax;

// Zero-copy Target <-> Draft DFlash speculative decoding bridge, fetched through the registry proc address
// "ggml_backend_axera_dflash"; NULL when not supported.
typedef struct ggml_axera_dflash {
    // 1 when a DFlash draft kernel (role dflash.draft) is active in the loaded manifest.
    int  (*active)(void);
    // Register target extracted layer IDs (llama.cpp 1-based layer_inp indices) and block size B.
    void (*configure)(const int32_t * target_layer_ids, uint32_t n_layers, int32_t block_size);
    // 1 when Target -> Draft CMM zero-copy tap handoff is active (skips host FP32 copies + batch_inject graph).
    int  (*zero_copy_taps)(void);
    // Commit n_rows accepted Target positions from the just-executed batch [row_beg, row_beg + n_rows) into
    // Draft context via NPU dflash.fc (+ dflash.ctx_prefill if > B). Returns 1 on success, 0 to fall back.
    int  (*commit_context)(int32_t seq_id, int32_t row_beg, int32_t n_rows, const int32_t * pos);
    // Synchronize Draft KV cache reset/truncation when a sequence is cleared or rewound.
    void (*seq_rm)(int32_t seq_id, int32_t pos_from);
    // Enable/disable greedy NPU draft-ID fast path (skips full draft_logits host copy + CPU sampling).
    void (*set_greedy_draft)(int enabled);
    // Take the B-1 greedy draft token IDs published by the immediately preceding dflash.draft NPU run.
    int  (*take_draft_ids)(int32_t * ids, int32_t max_n);
    // Configured DFlash Draft KV sliding-window capacity in rows (0 if unlimited).
    int32_t (*max_ctx_rows)(void);
    // Runtime flag (zero graph topology change) to skip non-tail prefill tap copies/projections.
    void (*set_skip_prefill_taps)(int skip);
    // Per-slot remaining prompt tokens after the current sub-batch (for exact tail-only tap routing).
    void (*set_slot_rem_after)(int32_t seq_id, int32_t rem_after);
    void (*clear_slot_rem_after)(void);
    // Direct NPU DFlash2 lattice drafting (bypasses llama_process(ctx_dft) graph/KV/sched/get_tensor overhead).
    // Writes [n_slots * block_tokens, out_stride] FP32 rows (row r in [1..block_tokens-1] has [top_k cand_ids, top_k*top_k scores]).
    // Returns 1 on success, 0 to fall back to llama_process(ctx_dft).
    int  (*draft_dflash2)(int32_t n_slots,
                          const int32_t * seq_ids,
                          const int32_t * anchor_ids,
                          const int32_t * anchor_pos,
                          int32_t block_tokens,
                          int32_t mask_token_id,
                          float * out_lattice,
                          int32_t out_stride);
    // 1 when BOTH target decode.verify.batch8x4/dflash8x4 and draft dflash.draft8x4 are loaded (NP=5..8 native 8x4 mode).
    int  (*has_8x4)(void);
    // Multi-slot 8x8 DFlash2 mode (NP=5..8): 0=off/absent, 1=auto (adaptive 8x4<->8x8<->batch8), 2=forced 8x8.
    int  (*has_8x8)(void);
    // 1 when BOTH target decode.verify.dflash16x4 and draft dflash.draft16x4 are loaded (NP=9..16 native 16x4 mode).
    int  (*has_16x4)(void);
    // Multi-slot 16x8 DFlash2 mode (NP=9..16): 0=off/absent, 1=auto (adaptive 16x4<->16x8<->batch16), 2=forced 16x8.
    int  (*has_16x8)(void);
} ggml_axera_dflash;

// Native in-process DSpark 3L MTP + AVX2 Markov + P0 N-Gram drafter (DeepSeek-V4.1-Flash),
// fetched through the registry proc address "ggml_backend_axera_dspark_draft"; NULL when unavailable.
typedef struct ggml_axera_dspark_draft {
    int  (*available)(void);
    int  (*draft)(int32_t seq_id, const int32_t * prompt_tokens, int32_t n_prompt,
                  int32_t anchor_token, int32_t anchor_pos, int32_t n_max,
                  int32_t * out_drafts);
    void (*on_accept)(int32_t seq_id, int32_t n_accepted);
    void (*on_reset)(int32_t seq_id, int32_t pos_from);
    void (*draft_batch)(int32_t n_seqs,
                        const int32_t * seq_ids,
                        const int32_t * const * prompt_tokens,
                        const int32_t * n_prompts,
                        const int32_t * anchor_tokens,
                        const int32_t * anchor_pos,
                        const int32_t * n_max_per_seq,
                        int32_t * const * out_drafts,
                        int32_t * out_n_drafts);
} ggml_axera_dspark_draft;

// One RGB HWC frame supplied by the host without a normalized F32 copy.  A vision kernel whose manifest input is
// U8 `frames` [2, H, W, 3] consumes these directly; other adapters ignore them.
typedef struct ggml_axera_raw_frame {
    const uint8_t * data;
    int32_t         width;
    int32_t         height;
} ggml_axera_raw_frame;

// 1 when the loaded manifest's ViT role can consume the raw RGB frames: either U8 `frames` directly, or the F32
// `pixel` kernel whose adapter normalizes while packing.  Other adapters still use the normalized graph input.
GGML_BACKEND_API bool ggml_backend_axera_vit_raw_u8(void);
// The fixed input geometry of the loaded one-kernel pulsar ViT, derived from its IO shape, or 0 when the manifest's
// ViT has no such fixed tubelet.  mtmd uses this to resize arbitrary still images before the adapter sees them.
GGML_BACKEND_API bool ggml_backend_axera_vit_fixed_geometry(int32_t * width, int32_t * height, int32_t * frames);
// The frames of the next vision compute (thread-local; the caller clears with n = 0).
GGML_BACKEND_API void ggml_backend_axera_set_raw_frames(const ggml_axera_raw_frame * frames, int32_t n);
GGML_BACKEND_API const ggml_axera_raw_frame * ggml_backend_axera_raw_frames(int32_t * n);

#ifdef  __cplusplus
}
#endif

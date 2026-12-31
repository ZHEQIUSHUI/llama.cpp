#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define GGML_AXERA_NAME "AXERA"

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
    // Direct NPU DFlash2 (fused 2-kernel-per-step speculative decoding without a draft GGUF context)
    int  (*dflash2_available)(void);
    void (*dflash2_set_active)(int active);
    int  (*dflash2_draft_direct)(int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min, int32_t * out_ids);
    void (*dflash2_notify_accept)(int n_accepted_total, int32_t next_pos);
    void (*dflash2_notify_reset)(int32_t pos_from);
    // Optional hint before a prefill sub-batch: how many prompt tokens remain after this sub-batch.
    // Allows skipping DFlash2 tap capture on chunks completely outside the final 2048-token Draft KV window.
    void (*dflash2_set_prefill_rem)(int64_t rem_after);
    // Multi-slot direct NPU DFlash2 extensions (seq_id-aware & batched drafting across up to 8 slots)
    int  (*dflash2_draft_direct_batch)(int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                       const int32_t * anchor_pos, const int * n_max, float p_min,
                                       int32_t * out_ids, int * out_got);
    void (*dflash2_notify_accept_seq)(int32_t seq_id, int n_accepted_total, int32_t next_pos);
    void (*dflash2_notify_reset_seq)(int32_t seq_id, int32_t pos_from);
    void (*dflash2_set_prefill_rem_seq)(int32_t seq_id, int64_t rem_after);
    int  (*dflash2_has_8x4)(void);
    // Optional hint for T=1 single-slot decode while DFlash2 is active: route directly to native dec_loop40
    // (avoiding Verify8 T=1 overhead during low-acceptance adaptive fallback).
    void (*dflash2_set_bypass_t1)(int bypass);
    // Multi-slot 8x8 direct NPU DFlash2 mode: 0=off/absent, 1=auto (adaptive 8x8<->8x4<->batch8), 2=forced 8x8.
    int  (*dflash2_has_8x8)(void);
    // Multi-slot 16x4 direct NPU DFlash2 mode (NP=9..16): 0=off/absent, 1=ready.
    int  (*dflash2_has_16x4)(void);
    // Multi-slot 16x8 direct NPU DFlash2 mode (NP=9..16): 0=off/absent, 1=auto (adaptive 16x4<->16x8<->batch16), 2=forced 16x8.
    int  (*dflash2_has_16x8)(void);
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
} ggml_axera_dflash;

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

// Release backend-owned per-sequence resources (e.g. multi-slot paged QSA physical pages and transient DFlash2 state)
// when a sequence slot is cleared (safe no-op if no multi-slot adapter is active).
GGML_BACKEND_API void ggml_backend_axera_release_seq(int32_t seq_id);

#ifdef  __cplusplus
}
#endif

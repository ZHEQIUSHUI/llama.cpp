// Axera NPU backend: the model adapters. A kernel directory's manifest names its model; that model's adapter runs
// every graph of the process with the directory's kernels (models/<model>/). Adapters depend on core/ and ops/ only,
// never on each other.
#pragma once

#include "../core/manifest.h"

#include "ggml-backend.h"

#include <cstddef>
#include <memory>

namespace axera {

// llama.cpp's LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY. ggml does not include llama.h, so the value is repeated here.
constexpr uint32_t state_flags_partial_only = 1;
// llama.cpp's LLAMA_STATE_SEQ_FLAGS_DEFERRED: state_write may leave parts of dst to be filled until state_flush()
constexpr uint32_t state_flags_deferred = 4;

struct model {
    virtual ~model() = default;
    // llama.cpp's sequence state (context checkpoints / prompt cache). An adapter whose caches are private CMM pools
    // overrides these: the backend appends the blob to the state stream, so a checkpoint restore puts the state the
    // kernels actually read back. The default is no state, which is also the CPU-backend behaviour.
    virtual size_t state_size(uint32_t flags) const { (void) flags; return 0; }
    virtual size_t state_write(void * dst, size_t size, uint32_t flags) { (void) dst; (void) size; (void) flags; return 0; }
    virtual size_t state_read(const void * src, size_t size, uint32_t flags) { (void) src; (void) size; (void) flags; return 0; }
    virtual void state_flush() {}  // every deferred state_write is complete on return (any thread)
    virtual void state_commit(int64_t n_cells) { (void) n_cells; }
    // Release backend-owned per-sequence resources (e.g. paged QSA physical pages) when a slot is cleared.
    virtual void release_seq(int32_t seq_id) { (void) seq_id; }
    // The state machine's result for the graph that just failed (axera::seq_status; 0: no miss). llama.cpp turns a
    // seq miss into a retryable decode result so the server can discard the stale prompt and replay from cell 0.
    virtual int last_state_status() const { return 0; }
    // the whole graph (llama.cpp's model graph: up to the logits); a graph the model does not run fails
    virtual ggml_status compute(ggml_cgraph * g) = 0;
    // one-time host work for a graph that a later compute will run (llama.cpp can hand the next graph over before
    // its first token, e.g. a decode graph built while the prompt's call is still open: no output is produced here)
    virtual void prewarm(ggml_cgraph * g) { GGML_UNUSED(g); }
};

// the adapter of the manifest's model; aborts for a model this backend has no adapter for
std::shared_ptr<model> make_model(const manifest & m);
// Notify all currently instantiated adapters that sequence `seq_id` has been cleared (no-op if none exist).
void release_seq_all(int32_t seq_id);
// What llama.cpp may assume about the manifest's language-model adapter, known without making it (an adapter's
// constructor may allocate CMM):
//   owns_kv_cache  it keeps the KV cache in its own CMM pools, llama.cpp's cache tensors are unused (lazy host memory)
//   sched_io_only  of a language-model graph it reads the inputs and writes the outputs only; every other tensor the
//                  scheduler plans is unused and can live in lazy host memory instead of CMM
//   causal_cells   every sequence it runs fills its cells in order from cell 0 (core/seqstate): a token sees exactly
//                  the cells up to its own, so llama.cpp need not fill the KQ mask (n_kv x n_ubatch values per batch,
//                  and that much scheduler memory). GGML_AXERA_KQ_MASK_CHECK=1 keeps the mask and compares every row.
//   host_visible_output  the adapter writes logits into host-visible CMM, so llama.cpp reads them in place
struct model_caps {
    bool owns_kv_cache = false;
    bool sched_io_only = false;
    bool causal_cells  = false;
    bool host_visible_output = false;
};
model_caps model_caps_of(const manifest & m);
// GGML_AXERA_KQ_MASK_CHECK=1: llama.cpp fills the KQ mask also for a causal_cells adapter, and every row taken from it
// is compared with the row derived from the token's cell (aborts on a difference)
bool kq_mask_check();
// the manifest's vision adapter copies the mmproj weights its kernel reads into its own CMM (one kernel for the whole
// encoder): mtmd may then keep the mmproj as a file mapping. Adapters that bind weight tensors in place need CMM.
bool mmproj_host_weights(const manifest & m);
// a graph of the llama.cpp language model (not mtmd's vision, audio or generation graphs)
bool scheduler_llm_graph(const ggml_cgraph * g);

std::shared_ptr<model> make_qwen35_fused(const manifest & m);  // Qwen3.5 2B / 4B on the upstream fused kernels
std::shared_ptr<model> make_qwen38_27b(const manifest & m);  // Qwen3.8-27B: the whole-model prefill kernel
// Qwen3.8-Flash-Next on the upstream Flash entries: fused decode, 4096 / 256-row prefill rounds
std::shared_ptr<model> make_qwen38_flash(const manifest & m);
// Qwen4 text tower (Flash-Next qwen4_exp and 35B-A3B qwen4_moe): host-scheduled layers.
std::shared_ptr<model> make_qwen4exp(const manifest & m);
// True once qwen4exp has bound weights for anchor_data (blk.0.hc_attn_norm.weight->data) and stub graphs are enabled.
bool qwen4exp_stub_ok(const void * anchor_data);
// MiniCPM5-15B-A2.5B: host-scheduled gated attention, dense layer 0, SPMD MoE and head.
std::shared_ptr<model> make_minicpm5_moe(const manifest & m);
std::shared_ptr<model> make_qwen35_whole(const manifest & m);  // Qwen3.5 dense (and MiniCPM-OCR's text decoder)
std::shared_ptr<model> make_qwen35_moe_sgl(const manifest & m);  // Qwen3.5/3.6-35B-A3B with the sgl NVFP4 kernels
std::shared_ptr<model> make_dflash(const manifest & m);        // DFlash non-causal block-diffusion draft
bool dflash_graph(const ggml_cgraph * g);
std::shared_ptr<model> make_moe_gqa(const manifest & m);  // the 48-layer GQA MoE models (hy_mt2, q3vl30): one prefill page and one decode row
std::shared_ptr<model> make_lightnav(const manifest & m);  // LightNav-0 / Qwen3-VL-4B dense text tower: six NVFP4 groups over shared KV
std::shared_ptr<model> make_qwen3vl4b(const manifest & m);  // Qwen3-VL-2B/4B/8B dense text tower: NVFP4 groups over shared KV
std::shared_ptr<model> make_qwen3(const manifest & m);  // Qwen3 text decoders (Embedding, ASR text, TTS talker)
// the plain dense Llama-family decoders, one whole-backbone prefill and decode kernel (models/llama_dense)
std::shared_ptr<model> make_cpm5(const manifest & m);  // MiniCPM5-2B
std::shared_ptr<model> make_hymt(const manifest & m);  // Hy-MT2-1.8B (HunYuan dense)
std::shared_ptr<model> make_qwen35_vit(const manifest & m);  // the mmproj vision encoder (roles vit.*)
std::shared_ptr<model> make_qwen35_vit_full(const manifest & m);  // the same in one call (role vit)
std::shared_ptr<model> make_q3vl30_vit_full(const manifest & m);  // Qwen3-VL vision encoder with three deepstack mergers (role vit)
std::shared_ptr<model> make_lightnav_vit_full(const manifest & m);  // LightNav-0 Qwen3-VL-4B vision tower (NVFP4, deepstack 5/11/17)
std::shared_ptr<model> make_qwen3vl4b_vit_full(const manifest & m);  // Qwen3-VL-2B/4B/8B vision tower (deepstack 5/11/17 or 8/16/24)
std::shared_ptr<model> make_minicpm_ocr_vit_full(const manifest & m);  // MiniCPM-OCR SigLIP tower (role vit)
std::shared_ptr<model> make_minicpmv4_7_vit_full(const manifest & m);  // MiniCPM-V 4.7 SigLIP + window merger (role vit)
bool minicpm_ocr_vit_graph(const ggml_cgraph * g);
std::shared_ptr<model> make_qwen3_asr(const manifest & m);  // the Qwen3-ASR audio encoder (roles audio.*)
// the Qwen3-TTS generation graphs: code predictor frames, codec decoder, speaker encoder (roles cp.*, gen.*)
std::shared_ptr<model> make_qwen3_tts(const manifest & m);
// the phase-banked dense TTS language models (voxcpm2_base, cosyvoice3_llm): one 256-row prefill and one decode
// AXModel over a paged BF16 KV cache under core/seqstate
std::shared_ptr<model> make_phase_dense(const manifest & m);
// a graph is the Qwen3-ASR audio encoder's: it reads the conv front-end's output projection and the layers (the
// Qwen3-TTS speaker encoder has a conv_out too)
bool qwen3_asr_graph(const ggml_cgraph * g);

}  // namespace axera

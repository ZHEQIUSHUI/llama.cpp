// Axera NPU backend: DFlash non-causal block-diffusion draft adapter (Qwen3.6-35B-A3B-DFlash, 6 Dense SwiGLU layers).
//
// Runs both graph kinds emitted by llama.cpp's src/models/dflash.cpp (llama_model_dflash::graph<false>):
//   1. Context KV injection ("inp_target_features"):
//        CPU/host fc projection [n_tok, K*H] -> [n_tok, H] BF16, then:
//        - small batches (<= B, typical after each verify round): buffered and fused zero-overhead into the
//          immediately following dflash.draft NPU call (ctx_valid = pending_n);
//        - large batches (> B, prompt prefill) or overflow: flushed via dflash.ctx_prefill (C=256) into the
//          6-layer paged BF16 Draft KV pool.
//   2. Non-causal block diffusion ("inp_noise_embd" / "inp_tokens"):
//        Embeds B noise tokens [id_last, <mask>...] from the shared token_embd table, executes 6-layer fused
//        dflash.draft (incremental context KV append + non-causal FlashAttention over [Draft KV | ephemeral noise]
//        + Dense NVFP4 SwiGLU + final RMSNorm + NVFP4 LM Head + 4-core ArgMax), and writes result_output logits
//        (scattering through d2t when a reduced draft vocabulary such as 65,536 is used).

#include "../model.h"
#include "../../core/argmax_state.h"
#include "../../core/quant.h"
#include "../../core/runtime.h"
#include "../../core/dflash_bridge.h"
#include "../../core/dflash_tier8.h"
#include "../../ops/llm.h"
#include "../../ops/ops.h"
#include "../../ggml-axera-impl.h"

#include <algorithm>
#include <cmath>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace axera {
namespace {

constexpr int DF_PG = 256;  // paged Draft KV page size (matches dflash_draft.py)

struct dflash_model final : model {
    const manifest & man;
    graph_names      names;

    // Kernels & bound IO tables.
    npu_call draft_call;
    npu_call prefill_call;

    // Architecture / kernel compile-time geometry (queried from dflash.draft IO descriptors).
    int L       = 0;     // draft layers (6)
    int H       = 0;     // hidden size (2048)
    int B       = 0;     // draft block size (8 or 16)
    int C_PRE   = 0;     // ctx_prefill chunk size (256, 0 if absent)
    int PAGES   = 0;     // paged Draft KV pages per layer (64 -> 16384 tokens)
    int HD      = 128;   // attention head_dim
    int ROT     = 128;   // rotary dim
    int V_KERN  = 0;     // LM head vocab compiled into dflash.draft (248320 or 65536)

    // Lazy init guards (ctx injection graph runs first, then noise draft graph).
    const void * ctx_bound   = nullptr;
    const void * draft_bound = nullptr;
    const void * head_bound  = nullptr;

    // Shared CMM weight banks & Draft KV pool.
    std::map<std::string, axera_cmm> banks;
    std::map<std::string, size_t>    bank_n;
    axera_cmm                        KV_POOL;

    // Runtime IO buffers for dflash.draft.
    axera_cmm NOISE_EMB, CTX_RAW, CTX_VALID, CTX_POS, CTX_LOC;
    axera_cmm NOISE_POS, INDPTR, INDICES, VALID_KV;
    axera_cmm COS_CTX, SIN_CTX, COS_NOISE, SIN_NOISE;
    axera_cmm DRAFT_OUT, DRAFT_LOGITS, DRAFT_IDS, DRAFT_TOPK_VALS, DRAFT_TOPK_IDS, HEAD_X, SEL_HIDDEN_OUT;
    bool      has_draft_logits = false;
    bool      has_draft_topk   = false;
    bool      draft_is_opt     = false;
    int       TOPK_K           = 0;

    struct multi_draft_call {
        int                  S      = 0;
        int                  B_slot = 0;
        bool                 is_opt = false;
        npu_call             call;
        axera_cmm            NOISE_EMB, CTX_RAW, CTX_VALID, CTX_POS, CTX_LOC;
        axera_cmm            NOISE_POS, INDPTR, INDICES, VALID_KV;
        axera_cmm            COS_CTX, SIN_CTX, COS_NOISE, SIN_NOISE;
        axera_cmm            OUT, IDS, TOPK_VALS, TOPK_IDS, HEAD_X, SEL_HIDDEN_OUT;
        std::vector<int32_t> cached_noise_ids;
        const void *         cached_tok_embd = nullptr;
    };
    multi_draft_call draft4, draft8, draft8x4, draft16x4, draft16x8;

    // Runtime IO buffers for dflash.ctx_prefill (shares KV_POOL + hidden_norm_w + K/V banks).
    axera_cmm PRE_CTX_RAW, PRE_CTX_VALID, PRE_CTX_POS, PRE_CTX_LOC;
    axera_cmm PRE_COS_CTX, PRE_SIN_CTX, PRE_DONE;

    // Cached RoPE frequencies (extracted from the graph's ROPE node) + step table for contiguous block positions.
    bool               rope_ready = false;
    float              freq_scale = 1.0f;
    std::vector<float> inv_freq;
    std::vector<float> rope_step_cos;  // [16, ROT/2]
    std::vector<float> rope_step_sin;  // [16, ROT/2]

    // Draft KV sequence tracking (ring-buffer wrap when cell >= PAGES * DF_PG).
    int64_t kv_valid_len = 0;

    // Optional NPU FC projection kernels (dflash.fc for T=8 verify, dflash.fc_prefill for T=256 prefill).
    int                  FC_ROWS     = 0;
    int                  FC_PRE_ROWS = 0;
    int                  FC_TAPS     = 0;
    npu_call             fc_call;
    npu_call             fc_pre_call;
    axera_cmm            FC_W, FC_SCALE, FC_SCALE2;
    axera_cmm            FC_OUT_T8, FC_PRE_TAPS, FC_OUT_T256;
    axera_cmm FC_TAPS_STAGE;
    const ggml_tensor *  fc_w_tensor = nullptr;  // cached pointer for CPU fallback if dflash.fc absent
    // Cached DFlash2 selector weights for zero-copy 7-thread C++ lattice path (replaces ~10 ms ggml cpu_compute).
    const ggml_tensor *  sel_prev_t  = nullptr;
    const ggml_tensor *  sel_next_t  = nullptr;
    std::vector<float>   sel_hidden_f32;  // [rank, H] row-major F32
    int                  sel_rank    = 0;

    struct df_slot {
        int64_t                  kv_valid_len   = 0;
        int                      pending_n      = 0;
        bool                     pending_in_cmm = false;
        std::vector<ggml_bf16_t> pending_raw;
        std::vector<int32_t>     pending_pos;
        std::vector<int32_t>     pending_loc;
    };
    std::vector<df_slot> slots;

    int64_t slot_pages() const {
        const int64_t base = std::max<int64_t>(1, (PAGES - 1) / std::max<int64_t>(1, (int64_t) axera_n_seq_max()));
        static const int64_t cap = []() -> int64_t {
            const char * v = std::getenv("GGML_AXERA_DFLASH_CTX_PAGES");
            if (v && v[0]) {
                const int64_t x = std::atoll(v);
                return x > 0 ? x : 0;
            }
            return 8;
        }();
        return cap > 0 ? std::min<int64_t>(base, cap) : base;
    }
    int64_t slot_pbase(int32_t seq_id) const { return (int64_t) seq_id * slot_pages(); }

    df_slot & slot_of(int32_t seq_id) {
        if ((int32_t) slots.size() <= seq_id) {
            slots.resize((size_t) seq_id + 1);
        }
        auto & sl = slots[(size_t) seq_id];
        if (sl.pending_raw.empty()) {
            sl.pending_raw.resize((size_t) B * H);
            sl.pending_pos.resize((size_t) B, 0);
            sl.pending_loc.resize((size_t) B * 2, 0);
        }
        return sl;
    }

    // Slot 0 state (kept as direct members for zero overhead on single-slot path).
    int                        pending_n      = 0;
    bool                       pending_in_cmm = false;
    std::vector<ggml_bf16_t>   pending_raw;
    std::vector<int32_t>       pending_pos;
    std::vector<int32_t>       pending_loc;

    // Pre-allocated hot-path scratch buffers and NOISE_EMB cache (zero per-round heap allocs).
    std::vector<int32_t>       scratch_ids;
    std::vector<int32_t>       scratch_pos;
    std::vector<float>         scratch_emb_tmp;
    std::vector<float>         scratch_hx_all;
    std::vector<float>         scratch_grv_all;
    std::vector<int32_t>       cached_noise_ids;
    int                        cached_noise_cnt = -1;
    const void *               cached_tok_embd  = nullptr;
    const ggml_tensor *        cached_tok_embd_t = nullptr;

    int64_t &                  s_kv_len(int32_t s) { return s == 0 ? kv_valid_len : slot_of(s).kv_valid_len; }
    int &                      s_pend_n(int32_t s) { return s == 0 ? pending_n : slot_of(s).pending_n; }
    bool &                     s_pend_cmm(int32_t s) { return s == 0 ? pending_in_cmm : slot_of(s).pending_in_cmm; }
    std::vector<ggml_bf16_t> & s_pend_raw(int32_t s) { return s == 0 ? pending_raw : slot_of(s).pending_raw; }
    std::vector<int32_t> &     s_pend_pos(int32_t s) { return s == 0 ? pending_pos : slot_of(s).pending_pos; }
    std::vector<int32_t> &     s_pend_loc(int32_t s) { return s == 0 ? pending_loc : slot_of(s).pending_loc; }

    explicit dflash_model(const manifest & m) : man(m) {
        dflash_bridge_register_draft(
            [this](int32_t seq_id, const dflash_tap_cmm * vtaps, const uint16_t * staged_ctx_raw, int32_t staged_rows,
                   int32_t hidden, int32_t row_beg, int32_t n_rows, const int32_t * pos) -> bool {
                return this->bridge_commit_context(seq_id, vtaps, staged_ctx_raw, staged_rows, hidden, row_beg, n_rows, pos);
            },
            [this](const dflash_tap_cmm & chunk_taps, int32_t live_rows, std::vector<uint16_t> & out_bf16) -> bool {
                return this->bridge_project_prefill_chunk(chunk_taps, live_rows, out_bf16);
            },
            [this](int32_t seq_id, int32_t pos_from) {
                this->bridge_seq_rm(seq_id, pos_from);
            });
        dflash_bridge_register_draft_dflash2(
            [this](int32_t n_slots, const int32_t * seq_ids, const int32_t * anchor_ids, const int32_t * anchor_pos,
                   int32_t block_tokens, int32_t mask_token_id, float * out_lattice, int32_t out_stride) -> bool {
                return this->bridge_draft_dflash2(n_slots, seq_ids, anchor_ids, anchor_pos,
                                                  block_tokens, mask_token_id, out_lattice, out_stride);
            });
    }

    ~dflash_model() override {
        dflash_bridge_unregister_draft();
    }

    axera_cmm & bank(const std::string & name, size_t bytes) {
        auto it = banks.find(name);
        if (it == banks.end()) {
            banks[name]  = axera_cmm_alloc(bytes);
            bank_n[name] = bytes;
            memset(banks[name]->vir, 0, bytes);
        } else {
            GGML_ASSERT(bank_n[name] == bytes);
        }
        return banks[name];
    }

    static const ggml_tensor * nv_scale_of(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * w) {
        std::string n = w->name;
        const std::string suf = ".weight";
        if (n.size() >= suf.size() && n.compare(n.size() - suf.size(), suf.size(), suf) == 0) {
            n.resize(n.size() - suf.size());
        }
        n += ".scale";
        auto it = t.find(n);
        if (it == t.end()) {
            return nullptr;
        }
        GGML_ASSERT(it->second->type == GGML_TYPE_F32);
        return it->second;
    }

    // Pack one layer's [N, K] weight into stacked [L, ...] NVFP4 code / scale / scale2 CMM banks.
    void pack_nvfp4_layer(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * w, int li,
                          const std::string & qn, const std::string & sn, const std::string & zn,
                          size_t q_total, size_t s_total, size_t z_total) {
        const int64_t K  = w->ne[0];
        const int64_t N  = ggml_nrows(w);
        const size_t  ql = q_total / (size_t) L;
        const size_t  sl = s_total / (size_t) L;
        const size_t  zl = z_total / (size_t) L;
        GGML_ASSERT((size_t) N * (size_t) (K / 2) == ql);
        GGML_ASSERT((size_t) N * (size_t) (K / 16) == sl);
        GGML_ASSERT(zl >= sizeof(float) && zl % sizeof(float) == 0);

        axera_cmm & cq = bank(qn, q_total);
        axera_cmm & cs = bank(sn, s_total);
        axera_cmm & cz = bank(zn, z_total);
        uint8_t *   dq = (uint8_t *) cq->vir + (size_t) li * ql;
        uint8_t *   ds = (uint8_t *) cs->vir + (size_t) li * sl;

        float s2 = 1.0f;
        if (w->type == GGML_TYPE_NVFP4) {
            axera_copy_nvfp4_slice(w, 0, N, dq, K / 2, ds, K / 16);
            const ggml_tensor * ws = nv_scale_of(t, w);
            if (!ws) {
                GGML_ABORT("axera dflash: NVFP4 tensor %s missing .scale sidecar\n", w->name);
            }
            s2 = ((const float *) ws->data)[0];
        } else {
            s2 = axera_quantize_nvfp4_slice(w, 0, N, dq, K / 2, ds, K / 16);
        }
        auto * zf = (float *) ((char *) cz->vir + (size_t) li * zl);
        const size_t n_floats = zl / sizeof(float);
        for (size_t i = 0; i < n_floats; ++i) {
            zf[i] = s2;
        }
    }


    // Pack one DFlash2 layer conv projection [4*G, H] with (core=4, side=2, tap=2, g=G/4) row permutation -> NVFP4.
    void pack_dflash2_conv_proj(const ggml_tensor * w, int li, const std::string & qn, const std::string & sn,
                                const std::string & zn, size_t q_bytes, size_t s_bytes, size_t z_bytes) {
        const int64_t K = w->ne[0];
        const int64_t N = ggml_nrows(w);
        GGML_ASSERT(K == H && N > 0 && N % 16 == 0);
        const int    G   = (int) (N / 4);
        const int    GPC = G / 4;
        const size_t ql  = q_bytes / (size_t) L;
        const size_t sl  = s_bytes / (size_t) L;
        const size_t zl  = z_bytes / (size_t) L;
        GGML_ASSERT((size_t) N * (size_t) (K / 2) == ql);
        GGML_ASSERT((size_t) N * (size_t) (K / 16) == sl);

        std::vector<float> orig = f32_of(w);
        std::vector<float> perm((size_t) N * (size_t) K);
        for (int c = 0; c < 4; ++c) {
            for (int sd = 0; sd < 2; ++sd) {
                for (int tp = 0; tp < 2; ++tp) {
                    for (int g = 0; g < GPC; ++g) {
                        const int src_r = (sd * 2 + tp) * G + c * GPC + g;
                        const int dst_r = c * G + sd * (2 * GPC) + tp * GPC + g;
                        memcpy(perm.data() + (size_t) dst_r * K, orig.data() + (size_t) src_r * K,
                               (size_t) K * sizeof(float));
                    }
                }
            }
        }
        ggml_tensor tmp = {};
        tmp.type  = GGML_TYPE_F32;
        tmp.ne[0] = K;
        tmp.ne[1] = N;
        tmp.ne[2] = 1;
        tmp.ne[3] = 1;
        tmp.nb[0] = sizeof(float);
        tmp.nb[1] = (size_t) K * sizeof(float);
        tmp.nb[2] = tmp.nb[1] * (size_t) N;
        tmp.nb[3] = tmp.nb[2];
        tmp.data  = perm.data();

        axera_cmm & cq = bank(qn, q_bytes);
        axera_cmm & cs = bank(sn, s_bytes);
        axera_cmm & cz = bank(zn, z_bytes);
        uint8_t *   dq = (uint8_t *) cq->vir + (size_t) li * ql;
        uint8_t *   ds = (uint8_t *) cs->vir + (size_t) li * sl;
        const float s2 = axera_quantize_nvfp4_slice(&tmp, 0, N, dq, K / 2, ds, K / 16);
        auto *      zf = (float *) ((char *) cz->vir + (size_t) li * zl);
        for (size_t i = 0; i < zl / sizeof(float); ++i) {
            zf[i] = s2;
        }
    }

    // Pack one DFlash2 layer conv base [4, H] F32 -> stacked [L, 4, H] BF16 CMM bank.
    void pack_dflash2_conv_base(const ggml_tensor * w, int li, const std::string & bn, size_t total_bytes) {
        const size_t lb = total_bytes / (size_t) L;
        std::vector<float> v = f32_of(w);
        GGML_ASSERT(v.size() == (size_t) 4 * (size_t) H);
        GGML_ASSERT(v.size() * sizeof(ggml_bf16_t) == lb);
        axera_cmm & c = bank(bn, total_bytes);
        ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t *) ((char *) c->vir + (size_t) li * lb), v.size());
    }

    // Pack one layer's 1-D F32 norm weight into stacked [L, W] CMM bank (with optional scalar multiplier).
    void pack_f32_layer(const ggml_tensor * w, int li, const std::string & bn, size_t total_bytes, float scale = 1.0f) {
        const size_t lb = total_bytes / (size_t) L;
        std::vector<float> v = f32_of(w);
        GGML_ASSERT(v.size() * sizeof(float) == lb);
        if (scale != 1.0f) {
            for (float & x : v) {
                x *= scale;
            }
        }
        axera_cmm & c = bank(bn, total_bytes);
        memcpy((char *) c->vir + (size_t) li * lb, v.data(), lb);
    }

    // Pack a single 2-D [N, K] NVFP4 matrix (e.g. LM head) into dedicated CMM buffers.
    void pack_nvfp4_matrix(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * w,
                           const std::string & qn, const std::string & sn, const std::string & zn,
                           size_t q_bytes, size_t s_bytes, size_t z_bytes) {
        const int64_t K = w->ne[0];
        const int64_t N = ggml_nrows(w);
        GGML_ASSERT((size_t) N * (size_t) (K / 2) == q_bytes);
        GGML_ASSERT((size_t) N * (size_t) (K / 16) == s_bytes);
        GGML_ASSERT(z_bytes >= sizeof(float));

        axera_cmm & cq = bank(qn, q_bytes);
        axera_cmm & cs = bank(sn, s_bytes);
        axera_cmm & cz = bank(zn, z_bytes);
        float s2 = 1.0f;
        if (w->type == GGML_TYPE_NVFP4) {
            axera_copy_nvfp4_slice(w, 0, N, (uint8_t *) cq->vir, K / 2, (uint8_t *) cs->vir, K / 16);
            const ggml_tensor * ws = nv_scale_of(t, w);
            if (!ws) {
                GGML_ABORT("axera dflash: NVFP4 tensor %s missing .scale sidecar\n", w->name);
            }
            s2 = ((const float *) ws->data)[0];
        } else {
            s2 = axera_quantize_nvfp4_slice(w, 0, N, (uint8_t *) cq->vir, K / 2, (uint8_t *) cs->vir, K / 16);
        }
        auto * zf = (float *) cz->vir;
        for (size_t i = 0; i < z_bytes / sizeof(float); ++i) {
            zf[i] = s2;
        }
        cq->flush();
        cs->flush();
        cz->flush();
    }

    void ensure_geometry() {
        if (L > 0) {
            return;
        }
        const kernel & dk = man.get("dflash.draft");
        const auto &   sh_noise = dk.desc->in[dk.input("noise_embedding")].shape;
        const auto &   sh_kv    = dk.desc->in[dk.input("kv_pool")].shape;
        const auto &   sh_cos   = dk.desc->in[dk.input("cos_noise")].shape;
        GGML_ASSERT(sh_noise.size() == 2 && sh_kv.size() == 6 && sh_cos.size() == 2);
        has_draft_logits = false;
        has_draft_topk   = false;
        draft_is_opt     = (dk.find_output("sel_hidden_out") >= 0 || dk.find_input("sel_hidden_out") >= 0);
        TOPK_K           = 0;
        auto scan_io = [&](const std::vector<io_desc> & ios) {
            for (const auto & d : ios) {
                if (d.name == "draft_logits") {
                    has_draft_logits = true;
                    GGML_ASSERT(d.shape.size() == 2);
                    V_KERN = (int) d.shape[1];
                } else if (d.name == "draft_topk_vals") {
                    has_draft_topk = true;
                    GGML_ASSERT(d.shape.size() == 2);
                    TOPK_K = (int) d.shape[1];
                }
            }
        };
        scan_io(dk.desc->in);
        scan_io(dk.desc->out);
        if (!has_draft_logits) {
            const auto & sh_lm = dk.desc->in[dk.input("lm_head_weight")].shape;
            GGML_ASSERT(sh_lm.size() == 2);
            V_KERN = (int) sh_lm[0];
        }
        B      = (int) sh_noise[0];
        H      = (int) sh_noise[1];
        L      = (int) sh_kv[0];
        PAGES  = (int) sh_kv[1];
        HD     = (int) sh_kv[5];
        ROT    = (int) sh_cos[1] * 2;
        GGML_ASSERT(B >= 4 && B <= 16 && L >= 1 && H > 0 && PAGES >= 1 && sh_kv[4] == DF_PG);

        KV_POOL = axera_cmm_alloc(dk.in_bytes("kv_pool"));
        memset(KV_POOL->vir, 0, KV_POOL->size);
        KV_POOL->flush();

        pending_raw.resize((size_t) B * H);
        pending_pos.resize((size_t) B, 0);
        pending_loc.resize((size_t) B * 2, 0);

        if (man.has("dflash.ctx_prefill")) {
            const kernel & pk = man.get("dflash.ctx_prefill");
            const auto &   sh_c = pk.desc->in[pk.input("ctx_raw")].shape;
            GGML_ASSERT(sh_c.size() == 2 && sh_c[1] == H);
            GGML_ASSERT(pk.in_bytes("kv_pool") == dk.in_bytes("kv_pool"));
            C_PRE = (int) sh_c[0];
        }
        const int32_t ctx_win = (int32_t) (slot_pages() * DF_PG);
        dflash_bridge_set_max_ctx_rows(ctx_win);
        GGML_LOG_INFO("axera dflash: L=%d H=%d B=%d C_pre=%d PAGES=%d (%d tokens, ctx_win=%d/slot) V_kern=%d HD=%d KV=%.1f MiB\n",
                      L, H, B, C_PRE, PAGES, PAGES * DF_PG, ctx_win, V_KERN, HD, KV_POOL->size / 1048576.0);
    }

    void build_rope_step_table() {
        const int half = ROT / 2;
        rope_step_cos.resize((size_t) 16 * (size_t) half);
        rope_step_sin.resize((size_t) 16 * (size_t) half);
        for (int r = 0; r < 16; ++r) {
            const float dr = (float) r * freq_scale;
            for (int i = 0; i < half; ++i) {
                const float th = dr * inv_freq[(size_t) i];
                rope_step_cos[(size_t) r * half + i] = cosf(th);
                rope_step_sin[(size_t) r * half + i] = sinf(th);
            }
        }
    }

    void ensure_rope(const ggml_cgraph * g, const ggml_tensor * inp_pos, int n_tok) {
        if (rope_ready) {
            return;
        }
        const ggml_tensor * rn = llm_rope_node(g);
        if (rn) {
            rope rq(rn, inp_pos, n_tok);
            freq_scale = rq.freq_scale;
            inv_freq   = rq.inv_freq;
            if ((int) inv_freq.size() >= ROT / 2) {
                inv_freq.resize((size_t) ROT / 2);
                build_rope_step_table();
                rope_ready = true;
                return;
            }
        }
        // Fallback: standard RoPE with theta = 1e6 (Qwen3/Qwen3.6 default).
        inv_freq.resize((size_t) ROT / 2);
        freq_scale = 1.0f;
        for (int i = 0; i < ROT / 2; ++i) {
            inv_freq[(size_t) i] = powf(10000000.0f, -2.0f * (float) i / (float) ROT);
        }
        build_rope_step_table();
        rope_ready = true;
    }

    void fill_rope_f32_at(const int32_t * pos, int n_valid, int rows, float * c, float * s) const {
        const int half = ROT / 2;
        bool contig = n_valid >= 2 && n_valid <= 16 && !rope_step_cos.empty();
        if (contig) {
            const int32_t p0 = pos[0];
            for (int r = 1; r < n_valid; ++r) {
                if (pos[r] != p0 + r) {
                    contig = false;
                    break;
                }
            }
        }
        if (contig) {
            const float p0 = (float) pos[0] * freq_scale;
            float c0_buf[128], s0_buf[128];
            for (int i = 0; i < half; ++i) {
                const float th = p0 * inv_freq[(size_t) i];
                const float cv = cosf(th);
                const float sv = sinf(th);
                c0_buf[i] = cv;
                s0_buf[i] = sv;
                c[i] = cv;
                s[i] = sv;
            }
            for (int r = 1; r < n_valid; ++r) {
                const float * rc = rope_step_cos.data() + (size_t) r * half;
                const float * rs = rope_step_sin.data() + (size_t) r * half;
                float *       dc = c + (size_t) r * half;
                float *       ds = s + (size_t) r * half;
                for (int i = 0; i < half; ++i) {
                    const float c0 = c0_buf[i], s0 = s0_buf[i];
                    dc[i] = c0 * rc[i] - s0 * rs[i];
                    ds[i] = s0 * rc[i] + c0 * rs[i];
                }
            }
            for (int r = n_valid; r < rows; ++r) {
                memcpy(c + (size_t) r * half, c + (size_t) (n_valid - 1) * half, (size_t) half * sizeof(float));
                memcpy(s + (size_t) r * half, s + (size_t) (n_valid - 1) * half, (size_t) half * sizeof(float));
            }
            return;
        }
        for (int r = 0; r < rows; ++r) {
            const float p = (float) pos[r < n_valid ? r : (n_valid > 0 ? n_valid - 1 : 0)] * freq_scale;
            for (int i = 0; i < half; ++i) {
                const float th = p * inv_freq[(size_t) i];
                c[(size_t) r * half + i] = cosf(th);
                s[(size_t) r * half + i] = sinf(th);
            }
        }
    }

    void fill_rope_f32(const int32_t * pos, int n_valid, int rows, axera_cmm & cos_b, axera_cmm & sin_b) const {
        fill_rope_f32_at(pos, n_valid, rows, (float *) cos_b->vir, (float *) sin_b->vir);
        if (!cos_b->nc) cos_b->flush();
        if (!sin_b->nc) sin_b->flush();
    }

    // Bind K/V banks + hidden_norm_w + dflash.ctx_prefill (shared by both branches).
    void init_ctx_banks(const std::map<std::string, ggml_tensor *> & t) {
        ensure_geometry();
        const kernel & dk = man.get("dflash.draft");
        auto it_enc = t.find("enc.output_norm.weight");
        if (it_enc == t.end()) {
            it_enc = t.find("output_norm_enc.weight");
        }
        if (it_enc != t.end()) {
            auto it = it_enc;
            std::vector<float> hn = f32_of(it->second);
            GGML_ASSERT((int) hn.size() == H);
            axera_cmm & c = bank("hidden_norm_w", dk.in_bytes("hidden_norm_w"));
            memcpy(c->vir, hn.data(), hn.size() * sizeof(float));
            c->flush();
        } else {
            bank("hidden_norm_w", dk.in_bytes("hidden_norm_w"));
        }

        for (int li = 0; li < L; ++li) {
            const std::string p = "blk." + std::to_string(li) + ".";
            if (auto it = t.find(p + "attn_k.weight"); it != t.end()) {
                pack_nvfp4_layer(t, it->second, li, "b0_attn_w_k", "b0_attn_w_scale_k", "b0_attn_w_scale2_k",
                                 dk.in_bytes("b0_attn_w_k"), dk.in_bytes("b0_attn_w_scale_k"),
                                 dk.in_bytes("b0_attn_w_scale2_k"));
            }
            if (auto it = t.find(p + "attn_v.weight"); it != t.end()) {
                pack_nvfp4_layer(t, it->second, li, "b0_attn_w_v", "b0_attn_w_scale_v", "b0_attn_w_scale2_v",
                                 dk.in_bytes("b0_attn_w_v"), dk.in_bytes("b0_attn_w_scale_v"),
                                 dk.in_bytes("b0_attn_w_scale2_v"));
            }
            if (auto it = t.find(p + "attn_k_norm.weight"); it != t.end()) {
                pack_f32_layer(it->second, li, "b0_attn_w_norm_k", dk.in_bytes("b0_attn_w_norm_k"));
            }
        }
        for (const char * n : { "b0_attn_w_k", "b0_attn_w_scale_k", "b0_attn_w_scale2_k", "b0_attn_w_norm_k",
                                "b0_attn_w_v", "b0_attn_w_scale_v", "b0_attn_w_scale2_v" }) {
            if (banks.count(n)) {
                banks[n]->flush();
            }
        }

        if (man.has("dflash.ctx_prefill") && !prefill_call.k) {
            const kernel & pk = man.get("dflash.ctx_prefill");
            PRE_CTX_RAW   = axera_cmm_alloc(pk.in_bytes("ctx_raw"));
            PRE_CTX_VALID = axera_cmm_alloc(pk.in_bytes("ctx_valid"));
            PRE_CTX_POS   = axera_cmm_alloc(pk.in_bytes("ctx_position_ids"));
            PRE_CTX_LOC   = axera_cmm_alloc(pk.in_bytes("ctx_cache_location"));
            PRE_COS_CTX   = axera_cmm_alloc(pk.in_bytes("cos_ctx"));
            PRE_SIN_CTX   = axera_cmm_alloc(pk.in_bytes("sin_ctx"));
            PRE_DONE      = axera_cmm_alloc(pk.out_bytes("done_out"));
            for (int i = 0; i < C_PRE; ++i) {
                ((int32_t *) PRE_CTX_POS->vir)[i] = i;
            }
            PRE_CTX_POS->flush();

            prefill_call   = {};
            prefill_call.k = &pk;
            for (const auto & d : pk.desc->in) {
                const std::string & n = d.name;
                const axera_cmm *   b =
                    n == "ctx_raw" ? &PRE_CTX_RAW : n == "ctx_valid" ? &PRE_CTX_VALID :
                    n == "ctx_position_ids" ? &PRE_CTX_POS : n == "ctx_cache_location" ? &PRE_CTX_LOC :
                    n == "kv_pool" ? &KV_POOL : n == "cos_ctx" ? &PRE_COS_CTX : n == "sin_ctx" ? &PRE_SIN_CTX : nullptr;
                if (b) {
                    prefill_call.in.push_back(axera_io(*b, d.bytes));
                } else if (banks.count(n)) {
                    prefill_call.in.push_back(axera_io(banks[n], d.bytes));
                } else {
                    GGML_ABORT("axera dflash: dflash.ctx_prefill: unexpected input %s\n", n.c_str());
                }
            }
            for (const auto & d : pk.desc->out) {
                GGML_ASSERT(d.name == "done_out");
                prefill_call.out.push_back(axera_io(PRE_DONE, d.bytes));
            }
        }
    }

    // Bind remaining Q/O/MLP/head banks & dflash.draft IO buffers.
    void init_draft_banks(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * out_w,
                          const ggml_tensor * out_norm_w) {
        ensure_geometry();
        const kernel & dk = man.get("dflash.draft");
        if (!ctx_bound) {
            init_ctx_banks(t);
        }
        auto need = [&](const std::string & name) -> const ggml_tensor * {
            auto it = t.find(name);
            if (it == t.end()) {
                GGML_ABORT("axera dflash: missing weight tensor %s\n", name.c_str());
            }
            return it->second;
        };

        for (int li = 0; li < L; ++li) {
            const std::string p = "blk." + std::to_string(li) + ".";
            pack_f32_layer(need(p + "attn_norm.weight"), li, "b0_attn_w_norm_attn", dk.in_bytes("b0_attn_w_norm_attn"));
            pack_nvfp4_layer(t, need(p + "attn_q.weight"), li, "b0_attn_w_q", "b0_attn_w_scale_q", "b0_attn_w_scale2_q",
                             dk.in_bytes("b0_attn_w_q"), dk.in_bytes("b0_attn_w_scale_q"), dk.in_bytes("b0_attn_w_scale2_q"));
            pack_f32_layer(need(p + "attn_q_norm.weight"), li, "b0_attn_w_norm_q", dk.in_bytes("b0_attn_w_norm_q"),
                           1.0f / sqrtf((float) HD));
            pack_nvfp4_layer(t, need(p + "attn_output.weight"), li, "b0_attn_w_o", "b0_attn_w_scale_o", "b0_attn_w_scale2_o",
                             dk.in_bytes("b0_attn_w_o"), dk.in_bytes("b0_attn_w_scale_o"), dk.in_bytes("b0_attn_w_scale2_o"));
            pack_f32_layer(need(p + "ffn_norm.weight"), li, "b0_mlp_w_norm", dk.in_bytes("b0_mlp_w_norm"));
            pack_nvfp4_layer(t, need(p + "ffn_gate.weight"), li, "b0_mlp_w1", "b0_mlp_w_scale1", "b0_mlp_w_scale2_1",
                             dk.in_bytes("b0_mlp_w1"), dk.in_bytes("b0_mlp_w_scale1"), dk.in_bytes("b0_mlp_w_scale2_1"));
            pack_nvfp4_layer(t, need(p + "ffn_up.weight"), li, "b0_mlp_w2", "b0_mlp_w_scale2", "b0_mlp_w_scale2_2",
                             dk.in_bytes("b0_mlp_w2"), dk.in_bytes("b0_mlp_w_scale2"), dk.in_bytes("b0_mlp_w_scale2_2"));
            pack_nvfp4_layer(t, need(p + "ffn_down.weight"), li, "b0_mlp_w3", "b0_mlp_w_scale3", "b0_mlp_w_scale2_3",
                             dk.in_bytes("b0_mlp_w3"), dk.in_bytes("b0_mlp_w_scale3"), dk.in_bytes("b0_mlp_w_scale2_3"));
            if (dk.find_input("df2_attn_conv_w") >= 0) {
                pack_dflash2_conv_proj(need(p + "attn_conv_proj.weight"), li, "df2_attn_conv_w",
                                       "df2_attn_conv_scale", "df2_attn_conv_scale2",
                                       dk.in_bytes("df2_attn_conv_w"), dk.in_bytes("df2_attn_conv_scale"),
                                       dk.in_bytes("df2_attn_conv_scale2"));
                pack_dflash2_conv_base(need(p + "attn_conv_base"), li, "df2_attn_conv_base",
                                       dk.in_bytes("df2_attn_conv_base"));
                pack_dflash2_conv_proj(need(p + "ffn_conv_proj.weight"), li, "df2_ffn_conv_w",
                                       "df2_ffn_conv_scale", "df2_ffn_conv_scale2",
                                       dk.in_bytes("df2_ffn_conv_w"), dk.in_bytes("df2_ffn_conv_scale"),
                                       dk.in_bytes("df2_ffn_conv_scale2"));
                pack_dflash2_conv_base(need(p + "ffn_conv_base"), li, "df2_ffn_conv_base",
                                       dk.in_bytes("df2_ffn_conv_base"));
            }
        }

        // Zero-initialized optional symmetric-NVFP4 zero-point / permutation banks.
        for (const char * zn : { "b0_attn_w_zeropoint_q", "b0_attn_w_zeropoint_k", "b0_attn_w_zeropoint_v",
                                 "b0_attn_w_zeropoint_o", "b0_mlp_input_permutation", "b0_mlp_w_zp_scale1",
                                 "b0_mlp_w_zp_scale2", "b0_mlp_w_zp_scale3" }) {
            if (dk.find_input(zn) >= 0) {
                bank(zn, dk.in_bytes(zn))->flush();
            }
        }
        // Final RMSNorm + LM Head (may be shared from Target model or draft-local).
        {
            std::vector<float> ln = f32_of(out_norm_w);
            GGML_ASSERT((int) ln.size() == H);
            axera_cmm & c = bank("lm_norm_weight", dk.in_bytes("lm_norm_weight"));
            memcpy(c->vir, ln.data(), ln.size() * sizeof(float));
            c->flush();
        }
        if (head_bound != out_w->data) {
            pack_nvfp4_matrix(t, out_w, "lm_head_weight", "lm_head_scale", "lm_head_scale2",
                              dk.in_bytes("lm_head_weight"), dk.in_bytes("lm_head_scale"), dk.in_bytes("lm_head_scale2"));
            head_bound = out_w->data;
        }
        if (auto it_h = t.find("selector_hidden.weight"); it_h != t.end()) {
            const ggml_tensor * sh = it_h->second;
            sel_prev_t = t.count("selector_predecessor.weight") ? t.at("selector_predecessor.weight") : nullptr;
            sel_next_t = t.count("selector_successor.weight")   ? t.at("selector_successor.weight")   : nullptr;
            if (sel_prev_t && sel_next_t && sh->ne[0] == H) {
                sel_rank       = (int) ggml_nrows(sh);
                sel_hidden_f32 = f32_of(sh);
                // Pack BF16 sel_hidden_w [sel_rank, H] for fused-selector dflash_draft_opt kernels.
                {
                    axera_cmm & sw = bank("sel_hidden_w", (size_t) sel_rank * (size_t) H * sizeof(ggml_bf16_t));
                    ggml_fp32_to_bf16_row(sel_hidden_f32.data(), (ggml_bf16_t *) sw->vir, (size_t) sel_rank * (size_t) H);
                    sw->flush();
                }
                // Warm selector codebooks into page cache once at load (avoids 1.8s cold SSD page-fault on req #1).
                volatile uint8_t sink = 0;
                for (const ggml_tensor * cb : { sel_prev_t, sel_next_t }) {
                    const auto * base = (const uint8_t *) cb->data;
                    const size_t nb   = ggml_nbytes(cb);
                    for (size_t off = 0; off < nb; off += 4096) {
                        sink ^= base[off];
                    }
                }
                (void) sink;
                GGML_LOG_INFO("axera dflash2: fast C++ selector enabled (rank=%d, V=%lld)\n", sel_rank, (long long) sel_prev_t->ne[1]);
            }
        }
        for (auto & [n, c] : banks) {
            c->flush();
        }

        // Allocate runtime IO buffers for dflash.draft (cached CMM with targeted range flushes for strict ARM64 coherency).
        auto io_bytes_any = [](const kernel & k, const std::string & name) -> size_t {
            if (k.find_output(name) >= 0) return k.out_bytes(name);
            if (k.find_input(name) >= 0)  return k.in_bytes(name);
            return 0;
        };
        NOISE_EMB    = axera_cmm_alloc(dk.in_bytes("noise_embedding"));
        CTX_RAW      = axera_cmm_alloc(dk.in_bytes("ctx_raw"));
        CTX_VALID    = axera_cmm_alloc(dk.in_bytes("ctx_valid"));
        if (dk.find_input("ctx_position_ids") >= 0) {
            CTX_POS = axera_cmm_alloc(dk.in_bytes("ctx_position_ids"));
        }
        CTX_LOC      = axera_cmm_alloc(dk.in_bytes("ctx_cache_location"));
        if (dk.find_input("noise_position_ids") >= 0) {
            NOISE_POS = axera_cmm_alloc(dk.in_bytes("noise_position_ids"));
        }
        INDPTR       = axera_cmm_alloc(dk.in_bytes("indptr"));
        INDICES      = axera_cmm_alloc(dk.in_bytes("indices"));
        VALID_KV     = axera_cmm_alloc(dk.in_bytes("valid_kv_len"));
        COS_CTX      = axera_cmm_alloc(dk.in_bytes("cos_ctx"));
        SIN_CTX      = axera_cmm_alloc(dk.in_bytes("sin_ctx"));
        COS_NOISE    = axera_cmm_alloc(dk.in_bytes("cos_noise"));
        SIN_NOISE    = axera_cmm_alloc(dk.in_bytes("sin_noise"));
        if (dk.find_output("output") >= 0) {
            DRAFT_OUT = axera_cmm_alloc(dk.out_bytes("output"));
        }
        if (has_draft_logits) {
            DRAFT_LOGITS = axera_cmm_alloc(io_bytes_any(dk, "draft_logits"));
        }
        if (has_draft_topk) {
            DRAFT_TOPK_VALS = axera_cmm_alloc(io_bytes_any(dk, "draft_topk_vals"));
            DRAFT_TOPK_IDS  = axera_cmm_alloc(io_bytes_any(dk, "draft_topk_ids"));
        }
        if (size_t nb = io_bytes_any(dk, "draft_ids")) {
            DRAFT_IDS = axera_cmm_alloc(nb);
        }
        if (size_t nb = io_bytes_any(dk, "head_x")) {
            HEAD_X = axera_cmm_alloc(nb);
        }
        if (size_t nb = io_bytes_any(dk, "sel_hidden_out")) {
            SEL_HIDDEN_OUT = axera_cmm_alloc(nb);
        }

        if (CTX_POS) {
            for (int i = 0; i < B; ++i) ((int32_t *) CTX_POS->vir)[i] = i;
            CTX_POS->flush();
        }
        if (NOISE_POS) {
            for (int i = 0; i < B; ++i) ((int32_t *) NOISE_POS->vir)[i] = i;
            NOISE_POS->flush();
        }
        for (int i = 0; i < PAGES; ++i) {
            ((int32_t *) INDICES->vir)[i] = i;
        }
        INDICES->flush();

        draft_call   = {};
        draft_call.k = &dk;
        auto resolve_draft_buf = [&](const std::string & n) -> const axera_cmm * {
            if (n == "noise_embedding") return &NOISE_EMB;
            if (n == "ctx_raw") return &CTX_RAW;
            if (n == "ctx_valid") return &CTX_VALID;
            if (n == "ctx_position_ids") return &CTX_POS;
            if (n == "ctx_cache_location") return &CTX_LOC;
            if (n == "noise_position_ids") return &NOISE_POS;
            if (n == "indptr") return &INDPTR;
            if (n == "indices") return &INDICES;
            if (n == "valid_kv_len") return &VALID_KV;
            if (n == "kv_pool") return &KV_POOL;
            if (n == "cos_ctx") return &COS_CTX;
            if (n == "sin_ctx") return &SIN_CTX;
            if (n == "cos_noise") return &COS_NOISE;
            if (n == "sin_noise") return &SIN_NOISE;
            if (n == "draft_logits") return &DRAFT_LOGITS;
            if (n == "draft_ids") return &DRAFT_IDS;
            if (n == "draft_topk_vals") return &DRAFT_TOPK_VALS;
            if (n == "draft_topk_ids") return &DRAFT_TOPK_IDS;
            if (n == "head_x") return &HEAD_X;
            if (n == "sel_hidden_out") return &SEL_HIDDEN_OUT;
            if (n == "output") return &DRAFT_OUT;
            return nullptr;
        };
        for (const auto & d : dk.desc->in) {
            const std::string & n = d.name;
            if (const axera_cmm * b = resolve_draft_buf(n); b && *b) {
                draft_call.in.push_back(axera_io(*b, d.bytes));
            } else if (banks.count(n)) {
                draft_call.in.push_back(axera_io(banks[n], d.bytes));
            } else {
                GGML_ABORT("axera dflash: dflash.draft: unexpected input %s\n", n.c_str());
            }
        }
        for (const auto & d : dk.desc->out) {
            const axera_cmm * b = resolve_draft_buf(d.name);
            GGML_ASSERT(b && *b && "axera dflash: dflash.draft: unexpected output");
            draft_call.out.push_back(axera_io(*b, d.bytes));
        }
        if (draft_is_opt) {
            GGML_LOG_INFO("axera dflash: bound optimized dflash.draft (1x%d, fused sel_hidden + draft-only head)\n", B);
        }
        auto alloc_nc_zero = [](size_t bytes) -> axera_cmm {
            axera_cmm c = axera_cmm_alloc_nc(bytes);
            memset(c->vir, 0, c->size);
            return c;
        };
        auto bind_multi = [&](const char * role, int S, multi_draft_call & md) {
            if (!man.has(role)) {
                return;
            }
            const kernel & mk = man.get(role);
            md.S              = S;
            md.B_slot         = (int) (mk.in_bytes("noise_embedding") / ((size_t) S * (size_t) H * sizeof(ggml_bf16_t)));
            md.is_opt         = (mk.find_output("sel_hidden_out") >= 0 || mk.find_input("sel_hidden_out") >= 0);
            md.NOISE_EMB      = axera_cmm_alloc(mk.in_bytes("noise_embedding"));
            md.CTX_RAW        = axera_cmm_alloc(mk.in_bytes("ctx_raw"));
            md.CTX_VALID      = alloc_nc_zero(mk.in_bytes("ctx_valid"));
            if (mk.find_input("ctx_position_ids") >= 0) {
                md.CTX_POS = axera_cmm_alloc(mk.in_bytes("ctx_position_ids"));
            }
            md.CTX_LOC        = alloc_nc_zero(mk.in_bytes("ctx_cache_location"));
            if (mk.find_input("noise_position_ids") >= 0) {
                md.NOISE_POS = axera_cmm_alloc(mk.in_bytes("noise_position_ids"));
            }
            md.INDPTR         = alloc_nc_zero(mk.in_bytes("indptr"));
            md.INDICES        = alloc_nc_zero(mk.in_bytes("indices"));
            md.VALID_KV       = alloc_nc_zero(mk.in_bytes("valid_kv_len"));
            md.COS_CTX        = axera_cmm_alloc(mk.in_bytes("cos_ctx"));
            md.SIN_CTX        = axera_cmm_alloc(mk.in_bytes("sin_ctx"));
            md.COS_NOISE      = axera_cmm_alloc(mk.in_bytes("cos_noise"));
            md.SIN_NOISE      = axera_cmm_alloc(mk.in_bytes("sin_noise"));
            if (mk.find_output("output") >= 0) {
                md.OUT = axera_cmm_alloc(mk.out_bytes("output"));
            }
            if (size_t nb = io_bytes_any(mk, "draft_ids")) {
                md.IDS = axera_cmm_alloc(nb);
            }
            if (size_t nb = io_bytes_any(mk, "draft_topk_vals")) {
                md.TOPK_VALS = axera_cmm_alloc(nb);
            }
            if (size_t nb = io_bytes_any(mk, "draft_topk_ids")) {
                md.TOPK_IDS = axera_cmm_alloc(nb);
            }
            if (size_t nb = io_bytes_any(mk, "head_x")) {
                md.HEAD_X = axera_cmm_alloc(nb);
            }
            if (size_t nb = io_bytes_any(mk, "sel_hidden_out")) {
                md.SEL_HIDDEN_OUT = axera_cmm_alloc(nb);
            }
            if (md.CTX_POS) {
                for (int i = 0; i < S * md.B_slot; ++i) ((int32_t *) md.CTX_POS->vir)[i] = i;
                md.CTX_POS->flush();
            }
            if (md.NOISE_POS) {
                for (int i = 0; i < S * md.B_slot; ++i) ((int32_t *) md.NOISE_POS->vir)[i] = i;
                md.NOISE_POS->flush();
            }
            md.call   = {};
            md.call.k = &mk;
            auto resolve_md_buf = [&](const std::string & n) -> const axera_cmm * {
                if (n == "noise_embedding") return &md.NOISE_EMB;
                if (n == "ctx_raw") return &md.CTX_RAW;
                if (n == "ctx_valid") return &md.CTX_VALID;
                if (n == "ctx_position_ids") return &md.CTX_POS;
                if (n == "ctx_cache_location") return &md.CTX_LOC;
                if (n == "noise_position_ids") return &md.NOISE_POS;
                if (n == "indptr") return &md.INDPTR;
                if (n == "indices") return &md.INDICES;
                if (n == "valid_kv_len") return &md.VALID_KV;
                if (n == "cos_ctx") return &md.COS_CTX;
                if (n == "sin_ctx") return &md.SIN_CTX;
                if (n == "cos_noise") return &md.COS_NOISE;
                if (n == "sin_noise") return &md.SIN_NOISE;
                if (n == "draft_ids") return &md.IDS;
                if (n == "draft_topk_vals") return &md.TOPK_VALS;
                if (n == "draft_topk_ids") return &md.TOPK_IDS;
                if (n == "head_x") return &md.HEAD_X;
                if (n == "sel_hidden_out") return &md.SEL_HIDDEN_OUT;
                if (n == "output") return &md.OUT;
                return nullptr;
            };
            for (size_t ii = 0; ii < mk.desc->in.size(); ++ii) {
                const auto &        d = mk.desc->in[ii];
                const std::string & n = d.name;
                if (n == "kv_pool") {
                    GGML_ASSERT(d.bytes == KV_POOL->size || d.bytes == dk.in_bytes("kv_pool"));
                    md.call.in.push_back(axera_io(KV_POOL, d.bytes));
                    continue;
                }
                if (const axera_cmm * b = resolve_md_buf(n); b && *b) {
                    md.call.in.push_back(axera_io(*b, d.bytes));
                } else if (banks.count(n)) {
                    md.call.in.push_back(axera_io(banks[n], d.bytes));
                } else {
                    GGML_ABORT("axera dflash: %s: unexpected input %s\n", role, n.c_str());
                }
            }
            for (const auto & d : mk.desc->out) {
                const axera_cmm * b = resolve_md_buf(d.name);
                GGML_ASSERT(b && *b && "axera dflash: multi-slot draft: unexpected output");
                md.call.out.push_back(axera_io(*b, d.bytes));
            }
            GGML_LOG_INFO("axera dflash: bound multi-slot draft %s (S=%d, B=%d, rows=%d%s)\n",
                          role, S, md.B_slot, S * md.B_slot, md.is_opt ? ", opt+fused-sel" : "");
        };
        const int max_s = std::max(1, (int) axera_n_seq_max());
        if (max_s >= 2) {
            bind_multi("dflash.draft4", 4, draft4);
        }
        if (max_s >= 5) {
            const char * d8_role = man.has("dflash.draft8x8") ? "dflash.draft8x8" :
                                   man.has("dflash.draft8")   ? "dflash.draft8"   : nullptr;
            if (d8_role && (dflash_tier8::env_8x8_mode() != 0 || !man.has("dflash.draft8x4"))) {
                bind_multi(d8_role, 8, draft8);
            }
            bind_multi("dflash.draft8x4", 8, draft8x4);
        }
        if (max_s >= 9) {
            bind_multi("dflash.draft16x4", 16, draft16x4);
            const char * d16_role = man.has("dflash.draft16x8") ? "dflash.draft16x8" :
                                    man.has("dflash.draft16")   ? "dflash.draft16"   : nullptr;
            if (d16_role && (dflash_tier8::env_16x8_mode() != 0 || !man.has("dflash.draft16x4"))) {
                bind_multi(d16_role, 16, draft16x8);
            }
        }
        dflash_bridge_set_draft_8x4(draft8x4.call.k != nullptr && draft8x4.B_slot == 4);
        dflash_bridge_set_draft_8x8(draft8.call.k != nullptr && draft8.B_slot == 8);
        dflash_bridge_set_draft_16x4(draft16x4.call.k != nullptr && draft16x4.B_slot == 4);
        dflash_bridge_set_draft_16x8(draft16x8.call.k != nullptr && draft16x8.B_slot == 8);
        axera_bank_sum("dflash", banks);
#ifdef __GLIBC__
        malloc_trim(0);
#endif
    }

    // Quantize fc.weight [H, K_taps * H] once into per-tap NVFP4 CMM banks and bind optional dflash.fc / dflash.fc_prefill.
    void init_fc_banks(const ggml_tensor * fc_w) {
        fc_w_tensor = fc_w;
        const int64_t K_enc = fc_w->ne[0];
        if (K_enc % H != 0) {
            return;
        }
        const int num_taps = (int) (K_enc / H);
        const bool has_fc8   = man.has("dflash.fc");
        const bool has_fc256 = man.has("dflash.fc_prefill");
        if (!has_fc8 && !has_fc256) {
            return;
        }
        const kernel & ref_k = has_fc8 ? man.get("dflash.fc") : man.get("dflash.fc_prefill");
        const size_t   exp_w = (size_t) num_taps * (size_t) H * (size_t) (H / 2);
        const size_t   exp_s = (size_t) num_taps * (size_t) H * (size_t) (H / 16);
        const size_t   exp_z = (size_t) num_taps * sizeof(float);
        if (ref_k.in_bytes("fc_w") != exp_w || ref_k.in_bytes("fc_scale") != exp_s ||
            ref_k.in_bytes("fc_scale2") != exp_z) {
            GGML_LOG_WARN("axera dflash: dflash.fc IO mismatch (taps=%d H=%d), falling back to CPU fc\n", num_taps, H);
            return;
        }
        FC_TAPS   = num_taps;
        FC_W      = axera_cmm_alloc(exp_w);
        FC_SCALE  = axera_cmm_alloc(exp_s);
        FC_SCALE2 = axera_cmm_alloc(exp_z);

        // Extract each tap's [H, H] sub-matrix from fc.weight [H, num_taps*H] and NVFP4-quantize per tap.
        const auto * traits = ggml_get_type_traits(fc_w->type);
        GGML_ASSERT(fc_w->type == GGML_TYPE_F32 || traits->to_float != nullptr);
        std::vector<float> full_f32((size_t) H * (size_t) K_enc);
        axera_host_pool().run(H, [&](int64_t r) {
            const void * wsrc = (const char *) fc_w->data + (size_t) r * fc_w->nb[1];
            float *      wdst = full_f32.data() + (size_t) r * (size_t) K_enc;
            if (fc_w->type == GGML_TYPE_F32) {
                memcpy(wdst, wsrc, (size_t) K_enc * sizeof(float));
            } else {
                traits->to_float(wsrc, wdst, K_enc);
            }
        });
        std::vector<float> tap_f32((size_t) H * (size_t) H);
        auto *             s2_out = (float *) FC_SCALE2->vir;
        for (int tap = 0; tap < num_taps; ++tap) {
            for (int r = 0; r < H; ++r) {
                memcpy(tap_f32.data() + (size_t) r * H,
                       full_f32.data() + (size_t) r * (size_t) K_enc + (size_t) tap * H,
                       (size_t) H * sizeof(float));
            }
            ggml_tensor view{};
            view.type  = GGML_TYPE_F32;
            view.ne[0] = H;
            view.ne[1] = H;
            view.ne[2] = 1;
            view.ne[3] = 1;
            view.nb[0] = sizeof(float);
            view.nb[1] = (size_t) H * sizeof(float);
            view.nb[2] = view.nb[1] * H;
            view.nb[3] = view.nb[2];
            view.data  = tap_f32.data();
            uint8_t * dq = (uint8_t *) FC_W->vir + (size_t) tap * (size_t) H * (size_t) (H / 2);
            uint8_t * ds = (uint8_t *) FC_SCALE->vir + (size_t) tap * (size_t) H * (size_t) (H / 16);
            s2_out[tap]  = axera_quantize_nvfp4_slice(&view, 0, H, dq, H / 2, ds, H / 16);
        }
        FC_W->flush();
        FC_SCALE->flush();
        FC_SCALE2->flush();
        {
            dflash_fc_banks_cmm fcb{};
            fcb.w_cmm    = FC_W.get();
            fcb.w_vir    = FC_W->vir;
            fcb.w_bytes  = (uint32_t) exp_w;
            fcb.s_cmm    = FC_SCALE.get();
            fcb.s_vir    = FC_SCALE->vir;
            fcb.s_bytes  = (uint32_t) exp_s;
            fcb.z_cmm    = FC_SCALE2.get();
            fcb.z_vir    = FC_SCALE2->vir;
            fcb.z_bytes  = (uint32_t) exp_z;
            fcb.num_taps = num_taps;
            dflash_bridge_set_fc_banks(fcb);
        }

        if (has_fc8) {
            const kernel & fk = man.get("dflash.fc");
            FC_ROWS   = (int) (fk.out_bytes("ctx_raw") / ((size_t) H * sizeof(ggml_bf16_t)));
            FC_OUT_T8 = axera_cmm_alloc(fk.out_bytes("ctx_raw"));
            fc_call   = {};
            fc_call.k = &fk;
            fc_call.in.assign(fk.info->nInputSize, AX_ENGINE_IO_BUFFER_T{});
            fc_call.out.assign(fk.info->nOutputSize, AX_ENGINE_IO_BUFFER_T{});
            fc_call.in[fk.input("fc_w")]      = axera_io(FC_W, exp_w);
            fc_call.in[fk.input("fc_scale")]  = axera_io(FC_SCALE, exp_s);
            fc_call.in[fk.input("fc_scale2")] = axera_io(FC_SCALE2, exp_z);
            fc_call.out[fk.output("ctx_raw")] = axera_io(FC_OUT_T8, fk.out_bytes("ctx_raw"));
        }
        if (has_fc256) {
            const kernel & fpk = man.get("dflash.fc_prefill");
            FC_PRE_ROWS = (int) (fpk.out_bytes("ctx_raw") / ((size_t) H * sizeof(ggml_bf16_t)));
            FC_PRE_TAPS = axera_cmm_alloc(fpk.in_bytes("dflash_taps"));
            memset(FC_PRE_TAPS->vir, 0, FC_PRE_TAPS->size);
            FC_PRE_TAPS->flush();
            FC_OUT_T256 = axera_cmm_alloc(fpk.out_bytes("ctx_raw"));
            fc_pre_call   = {};
            fc_pre_call.k = &fpk;
            fc_pre_call.in.assign(fpk.info->nInputSize, AX_ENGINE_IO_BUFFER_T{});
            fc_pre_call.out.assign(fpk.info->nOutputSize, AX_ENGINE_IO_BUFFER_T{});
            fc_pre_call.in[fpk.input("dflash_taps")] = axera_io(FC_PRE_TAPS, fpk.in_bytes("dflash_taps"));
            fc_pre_call.in[fpk.input("fc_w")]        = axera_io(FC_W, exp_w);
            fc_pre_call.in[fpk.input("fc_scale")]    = axera_io(FC_SCALE, exp_s);
            fc_pre_call.in[fpk.input("fc_scale2")]   = axera_io(FC_SCALE2, exp_z);
            fc_pre_call.out[fpk.output("ctx_raw")]   = axera_io(FC_OUT_T256, fpk.out_bytes("ctx_raw"));
        }
        GGML_LOG_INFO("axera dflash: NPU fc bound (taps=%d, fc_rows=%d, fc_pre_rows=%d, %.1f MiB NVFP4)\n",
                      FC_TAPS, FC_ROWS, FC_PRE_ROWS, (exp_w + exp_s) / 1048576.0);
    }

    void update_bridge_ready() {
        const bool ready = (ctx_bound != nullptr && draft_bound != nullptr && CTX_RAW != nullptr &&
                            (fc_call.k != nullptr || fc_w_tensor != nullptr));
        dflash_bridge_set_fc_ready(ready);
    }

    void cpu_fc_from_taps_bf16(const dflash_tap_cmm & taps, int row_off, int n_rows, ggml_bf16_t * dst_bf16) {
        GGML_ASSERT(fc_w_tensor != nullptr && taps.vir != nullptr);
        const int64_t K_enc    = fc_w_tensor->ne[0];
        const int     num_taps = (int) (K_enc / H);
        auto *        cmm_ctx  = (const ggml_backend_axera_buffer_context *) taps.cmm_ctx;
        if (cmm_ctx) {
            for (int tap = 0; tap < num_taps; ++tap) {
                auto * p = (ggml_bf16_t *) taps.vir + ((size_t) tap * (size_t) taps.rows_stride + (size_t) row_off) * H;
                cmm_ctx->invalidate(p, (size_t) n_rows * H * sizeof(ggml_bf16_t));
            }
        }
        std::vector<float> x_f32((size_t) n_rows * (size_t) K_enc);
        for (int tap = 0; tap < num_taps; ++tap) {
            const auto * src_slot = (const ggml_bf16_t *) taps.vir +
                                    ((size_t) tap * (size_t) taps.rows_stride + (size_t) row_off) * H;
            for (int r = 0; r < n_rows; ++r) {
                ggml_bf16_to_fp32_row(src_slot + (size_t) r * H, x_f32.data() + (size_t) r * (size_t) K_enc + (size_t) tap * H, H);
            }
        }
        std::vector<float> out_f32((size_t) n_rows * H);
        const auto *       traits = ggml_get_type_traits(fc_w_tensor->type);
        axera_host_pool().run(H, [&](int64_t col) {
            std::vector<float> wrow((size_t) K_enc);
            const void *       wsrc = (const char *) fc_w_tensor->data + (size_t) col * fc_w_tensor->nb[1];
            if (fc_w_tensor->type == GGML_TYPE_F32) {
                memcpy(wrow.data(), wsrc, (size_t) K_enc * sizeof(float));
            } else {
                traits->to_float(wsrc, wrow.data(), K_enc);
            }
            for (int r = 0; r < n_rows; ++r) {
                const float * x   = x_f32.data() + (size_t) r * (size_t) K_enc;
                double        acc = 0.0;
                for (int64_t k = 0; k < K_enc; ++k) {
                    acc += (double) x[k] * (double) wrow[(size_t) k];
                }
                out_f32[(size_t) r * H + col] = (float) acc;
            }
        });
        for (int r = 0; r < n_rows; ++r) {
            ggml_fp32_to_bf16_row(out_f32.data() + (size_t) r * H, dst_bf16 + (size_t) r * H, H);
        }
    }

    void bridge_seq_rm(int32_t seq_id, int32_t pos_from) {
        if (seq_id < 0) {
            bridge_seq_rm(0, pos_from);
            for (int32_t s = 1; s < (int32_t) slots.size(); ++s) {
                bridge_seq_rm(s, pos_from);
            }
            return;
        }
        auto & kvl  = s_kv_len(seq_id);
        auto & pn   = s_pend_n(seq_id);
        auto & pcmm = s_pend_cmm(seq_id);
        if (pos_from <= 0) {
            kvl  = 0;
            pn   = 0;
            pcmm = false;
            return;
        }
        if ((int64_t) pos_from < kvl) {
            kvl = pos_from;
        }
        if (pn > 0) {
            const auto & ppos = s_pend_pos(seq_id);
            int          keep = 0;
            while (keep < pn && keep < (int) ppos.size() && ppos[(size_t) keep] < pos_from) {
                ++keep;
            }
            pn = keep;
            if (pn == 0) {
                pcmm = false;
            }
        }
    }

    bool bridge_project_prefill_chunk(const dflash_tap_cmm & chunk_taps, int32_t live_rows,
                                      std::vector<uint16_t> & out_bf16) {
        if (live_rows <= 0 || chunk_taps.hidden != H || !chunk_taps.vir) {
            return false;
        }
        out_bf16.resize((size_t) live_rows * H);
        if (fc_pre_call.k && chunk_taps.rows_stride == FC_PRE_ROWS && live_rows <= FC_PRE_ROWS &&
            chunk_taps.bytes == fc_pre_call.k->in_bytes("dflash_taps") && chunk_taps.cmm_ctx != nullptr) {
            axera_timer tfc("dflash: npu fc prefill (zero-copy)");
            auto * cmm = (const ggml_backend_axera_buffer_context *) chunk_taps.cmm_ctx;
            fc_pre_call.in[fc_pre_call.k->input("dflash_taps")] = axera_io(cmm, chunk_taps.vir, chunk_taps.bytes);
            fc_pre_call.k->run(fc_pre_call.in, fc_pre_call.out, "dflash fc prefill");
            FC_OUT_T256->invalidate(FC_OUT_T256->vir, (size_t) live_rows * H * sizeof(ggml_bf16_t));
            memcpy(out_bf16.data(), FC_OUT_T256->vir, (size_t) live_rows * H * sizeof(ggml_bf16_t));
            return true;
        }
        if (fc_pre_call.k && FC_TAPS > 0 && chunk_taps.tap_slots >= FC_TAPS) {
            axera_timer tfc("dflash: npu fc prefill (tiled)");
            fc_pre_call.in[fc_pre_call.k->input("dflash_taps")] =
                axera_io(FC_PRE_TAPS, fc_pre_call.k->in_bytes("dflash_taps"));
            for (int off = 0; off < live_rows; off += FC_PRE_ROWS) {
                const int sub = std::min(FC_PRE_ROWS, live_rows - off);
                const size_t sub_bytes = (size_t) sub * H * sizeof(ggml_bf16_t);
                auto * src_cmm = (const ggml_backend_axera_buffer_context *) chunk_taps.cmm_ctx;
                if (src_cmm) {
                    for (int tap = 0; tap < FC_TAPS; ++tap) {
                        const auto * src = (const ggml_bf16_t *) chunk_taps.vir +
                                           ((size_t) tap * (size_t) chunk_taps.rows_stride + (size_t) off) * H;
                        src_cmm->invalidate(const_cast<ggml_bf16_t *>(src), sub_bytes);
                    }
                }
                axera_host_pool().run(FC_TAPS, [&](int64_t tap) {
                    const auto * src = (const ggml_bf16_t *) chunk_taps.vir +
                                       ((size_t) tap * (size_t) chunk_taps.rows_stride + (size_t) off) * H;
                    auto *       dst = (ggml_bf16_t *) FC_PRE_TAPS->vir + (size_t) tap * (size_t) FC_PRE_ROWS * H;
                    memcpy(dst, src, sub_bytes);
                });
                if (sub == FC_PRE_ROWS) {
                    FC_PRE_TAPS->flush();
                } else {
                    for (int tap = 0; tap < FC_TAPS; ++tap) {
                        auto * dst = (ggml_bf16_t *) FC_PRE_TAPS->vir + (size_t) tap * (size_t) FC_PRE_ROWS * H;
                        FC_PRE_TAPS->flush(dst, sub_bytes);
                    }
                }
                fc_pre_call.k->run(fc_pre_call.in, fc_pre_call.out, "dflash fc prefill");
                FC_OUT_T256->invalidate(FC_OUT_T256->vir, (size_t) sub * H * sizeof(ggml_bf16_t));
                memcpy(out_bf16.data() + (size_t) off * H, FC_OUT_T256->vir, (size_t) sub * H * sizeof(ggml_bf16_t));
            }
            return true;
        }
        if (fc_w_tensor) {
            cpu_fc_from_taps_bf16(chunk_taps, 0, live_rows, (ggml_bf16_t *) out_bf16.data());
            return true;
        }
        return false;
    }

    bool bridge_commit_context(int32_t seq_id, const dflash_tap_cmm * vtaps, const uint16_t * staged_ctx_raw,
                               int32_t staged_rows, int32_t hidden, int32_t /*row_beg*/, int32_t n_rows, const int32_t * pos) {
        if (n_rows <= 0 || !pos || hidden != H || !CTX_RAW) {
            return false;
        }
        const bool           single_slot = axera_n_seq_max() <= 1;
        auto &               kvl         = s_kv_len(seq_id);
        auto &               pn          = s_pend_n(seq_id);
        auto &               pcmm        = s_pend_cmm(seq_id);
        auto &               praw        = s_pend_raw(seq_id);
        auto &               ppos        = s_pend_pos(seq_id);
        auto &               ploc        = s_pend_loc(seq_id);
        const int64_t        pps         = slot_pages();
        const int64_t        pbase       = slot_pbase(seq_id);
        const int64_t        max_cells   = pps * DF_PG;
        std::vector<int32_t> loc2((size_t) n_rows * 2);
        if (pos[0] == 0) {
            kvl  = 0;
            pn   = 0;
            pcmm = false;
        }
        for (int i = 0; i < n_rows; ++i) {
            const int64_t raw_c = (int64_t) pos[i];
            const int64_t c     = ((raw_c % max_cells) + max_cells) % max_cells;
            loc2[2 * i]         = (int32_t) (pbase + c / DF_PG);
            loc2[2 * i + 1]     = (int32_t) (c % DF_PG);
            kvl                 = std::max<int64_t>(kvl, raw_c + 1);
        }

        // Fast path A: Verify VTAPS zero-copy CMM -> NPU dflash.fc (T=8).
        if (vtaps != nullptr) {
            const int32_t local_row0 = 0;
            if (local_row0 < 0 || local_row0 + n_rows > vtaps->valid_rows) {
                return false;
            }
            if (fc_call.k && local_row0 == 0 && n_rows <= B && vtaps->rows_stride == FC_ROWS &&
                vtaps->bytes == fc_call.k->in_bytes("dflash_taps") && vtaps->cmm_ctx != nullptr) {
                auto * cmm = (const ggml_backend_axera_buffer_context *) vtaps->cmm_ctx;
                fc_call.in[fc_call.k->input("dflash_taps")] = axera_io(cmm, vtaps->vir, vtaps->bytes);
                if (single_slot && pn == 0 && CTX_RAW->size == fc_call.k->out_bytes("ctx_raw")) {
                    fc_call.out[fc_call.k->output("ctx_raw")] = axera_io(CTX_RAW, CTX_RAW->size);
                    {
                        axera_timer tfc("dflash: npu fc (zero-copy)");
                        fc_call.k->run(fc_call.in, fc_call.out, "dflash fc");
                    }
                    for (int i = 0; i < n_rows; ++i) {
                        ppos[(size_t) i]         = pos[i];
                        ploc[(size_t) i * 2]     = loc2[2 * i];
                        ploc[(size_t) i * 2 + 1] = loc2[2 * i + 1];
                    }
                    pn   = n_rows;
                    pcmm = true;
                    return true;
                }
                fc_call.out[fc_call.k->output("ctx_raw")] = axera_io(FC_OUT_T8, fc_call.k->out_bytes("ctx_raw"));
                {
                    axera_timer tfc("dflash: npu fc");
                    fc_call.k->run(fc_call.in, fc_call.out, "dflash fc");
                }
                FC_OUT_T8->invalidate(FC_OUT_T8->vir, (size_t) n_rows * H * sizeof(ggml_bf16_t));
                if (pcmm) {
                    flush_pending_ctx(seq_id);
                }
                if (pn + n_rows <= B) {
                    memcpy(praw.data() + (size_t) pn * H, FC_OUT_T8->vir, (size_t) n_rows * H * sizeof(ggml_bf16_t));
                    for (int i = 0; i < n_rows; ++i) {
                        ppos[(size_t) (pn + i)]         = pos[i];
                        ploc[(size_t) (pn + i) * 2]     = loc2[2 * i];
                        ploc[(size_t) (pn + i) * 2 + 1] = loc2[2 * i + 1];
                    }
                    pn += n_rows;
                } else {
                    flush_pending_ctx(seq_id);
                    commit_ctx_rows((const ggml_bf16_t *) FC_OUT_T8->vir, pos, loc2.data(), n_rows, seq_id);
                }
                return true;
            }
            // Chunked NPU FC path for rows_stride != FC_ROWS (e.g. T=16 verify taps with rows_stride=16).
            if (fc_call.k && FC_TAPS > 0 && vtaps->tap_slots >= FC_TAPS && vtaps->cmm_ctx != nullptr) {
                if (!FC_TAPS_STAGE) {
                    FC_TAPS_STAGE = axera_cmm_alloc(fc_call.k->in_bytes("dflash_taps"));
                }
                auto * src_cmm = (const ggml_backend_axera_buffer_context *) vtaps->cmm_ctx;
                fc_call.in[fc_call.k->input("dflash_taps")] = axera_io(FC_TAPS_STAGE, fc_call.k->in_bytes("dflash_taps"));
                fc_call.out[fc_call.k->output("ctx_raw")]    = axera_io(FC_OUT_T8, fc_call.k->out_bytes("ctx_raw"));
                if (pcmm) {
                    flush_pending_ctx(seq_id);
                }
                for (int off = 0; off < n_rows; off += FC_ROWS) {
                    const int chunk = std::min(FC_ROWS, n_rows - off);
                    for (int tap = 0; tap < FC_TAPS; ++tap) {
                        const auto * src = (const ggml_bf16_t *) vtaps->vir +
                                           ((size_t) tap * (size_t) vtaps->rows_stride + (size_t) (local_row0 + off)) * H;
                        auto *       dst = (ggml_bf16_t *) FC_TAPS_STAGE->vir + (size_t) tap * (size_t) FC_ROWS * H;
                        src_cmm->invalidate(const_cast<ggml_bf16_t *>(src), (size_t) chunk * H * sizeof(ggml_bf16_t));
                        memcpy(dst, src, (size_t) chunk * H * sizeof(ggml_bf16_t));
                        if (chunk < FC_ROWS) {
                            memset(dst + (size_t) chunk * H, 0, (size_t) (FC_ROWS - chunk) * H * sizeof(ggml_bf16_t));
                        }
                    }
                    FC_TAPS_STAGE->flush();
                    {
                        axera_timer tfc("dflash: npu fc (chunked t16)");
                        fc_call.k->run(fc_call.in, fc_call.out, "dflash fc chunked");
                    }
                    FC_OUT_T8->invalidate(FC_OUT_T8->vir, (size_t) chunk * H * sizeof(ggml_bf16_t));
                    if (pn + chunk > B) {
                        flush_pending_ctx(seq_id);
                    }
                    if (pn + chunk <= B) {
                        memcpy(praw.data() + (size_t) pn * H, FC_OUT_T8->vir, (size_t) chunk * H * sizeof(ggml_bf16_t));
                        for (int i = 0; i < chunk; ++i) {
                            ppos[(size_t) (pn + i)]         = pos[off + i];
                            ploc[(size_t) (pn + i) * 2]     = loc2[2 * (off + i)];
                            ploc[(size_t) (pn + i) * 2 + 1] = loc2[2 * (off + i) + 1];
                        }
                        pn += chunk;
                    } else {
                        commit_ctx_rows((const ggml_bf16_t *) FC_OUT_T8->vir, pos + off, loc2.data() + 2 * off, chunk, seq_id);
                    }
                }
                return true;
            }
            if (!fc_w_tensor) {
                return false;
            }
            std::vector<ggml_bf16_t> ctx_bf16((size_t) n_rows * H);
            cpu_fc_from_taps_bf16(*vtaps, local_row0, n_rows, ctx_bf16.data());
            if (pcmm) {
                flush_pending_ctx(seq_id);
            }
            if (n_rows <= B && pn + n_rows <= B) {
                memcpy(praw.data() + (size_t) pn * H, ctx_bf16.data(), (size_t) n_rows * H * sizeof(ggml_bf16_t));
                for (int i = 0; i < n_rows; ++i) {
                    ppos[(size_t) (pn + i)]         = pos[i];
                    ploc[(size_t) (pn + i) * 2]     = loc2[2 * i];
                    ploc[(size_t) (pn + i) * 2 + 1] = loc2[2 * i + 1];
                }
                pn += n_rows;
            } else {
                flush_pending_ctx(seq_id);
                commit_ctx_rows(ctx_bf16.data(), pos, loc2.data(), n_rows, seq_id);
            }
            return true;
        }

        // Fast path B: Staged BF16 ctx_raw from Target prefill chunks -> pending or dflash.ctx_prefill.
        if (staged_ctx_raw != nullptr && staged_rows > 0) {
            const int32_t   m_rows   = std::min(n_rows, staged_rows);
            const int32_t   skip     = n_rows - m_rows;
            const auto *    src_bf16 = (const ggml_bf16_t *) staged_ctx_raw;
            const int32_t * p_tail   = pos + skip;
            const int32_t * l_tail   = loc2.data() + (size_t) skip * 2;
            if (pcmm) {
                flush_pending_ctx(seq_id);
            }
            if (m_rows <= B && pn + m_rows <= B) {
                memcpy(praw.data() + (size_t) pn * H, src_bf16, (size_t) m_rows * H * sizeof(ggml_bf16_t));
                for (int i = 0; i < m_rows; ++i) {
                    ppos[(size_t) (pn + i)]         = p_tail[i];
                    ploc[(size_t) (pn + i) * 2]     = l_tail[2 * i];
                    ploc[(size_t) (pn + i) * 2 + 1] = l_tail[2 * i + 1];
                }
                pn += m_rows;
            } else {
                flush_pending_ctx(seq_id);
                commit_ctx_rows(src_bf16, p_tail, l_tail, m_rows, seq_id);
            }
            return true;
        }
        return false;
    }

    // Run dflash.ctx_prefill (or chunked fallback) to commit [n_rows] context features into slot seq_id's KV_POOL.
    void commit_ctx_rows(const ggml_bf16_t * raw_bf16, const int32_t * pos, const int32_t * loc2, int n_rows, int32_t /*seq_id*/ = 0) {
        if (n_rows <= 0) {
            return;
        }
        GGML_ASSERT(prefill_call.k && C_PRE > 0 && "axera dflash: dflash.ctx_prefill kernel required for >B context rows");
        for (int off = 0; off < n_rows; off += C_PRE) {
            const int chunk = std::min(C_PRE, n_rows - off);
            const size_t live_bytes = (size_t) chunk * H * sizeof(ggml_bf16_t);
            memcpy(PRE_CTX_RAW->vir, raw_bf16 + (size_t) off * H, live_bytes);
            if (live_bytes < PRE_CTX_RAW->size) {
                memset((char *) PRE_CTX_RAW->vir + live_bytes, 0, PRE_CTX_RAW->size - live_bytes);
            }
            *(int32_t *) PRE_CTX_VALID->vir = chunk;
            auto * lp = (int32_t *) PRE_CTX_LOC->vir;
            for (int i = 0; i < C_PRE; ++i) {
                if (i < chunk) {
                    lp[2 * i]     = loc2[2 * (off + i)];
                    lp[2 * i + 1] = loc2[2 * (off + i) + 1];
                } else {
                    lp[2 * i]     = PAGES - 1;
                    lp[2 * i + 1] = 0;
                }
            }
            fill_rope_f32(pos + off, chunk, C_PRE, PRE_COS_CTX, PRE_SIN_CTX);
            PRE_CTX_RAW->flush();
            PRE_CTX_VALID->flush();
            PRE_CTX_LOC->flush();
            axera_timer tp("dflash: ctx_prefill");
            prefill_call.k->run(prefill_call.in, prefill_call.out, "dflash ctx_prefill");
        }
    }

    void flush_pending_ctx(int32_t seq_id = 0) {
        auto & pn   = s_pend_n(seq_id);
        auto & pcmm = s_pend_cmm(seq_id);
        if (pn <= 0) {
            pcmm = false;
            return;
        }
        if (pcmm) {
            CTX_RAW->invalidate(CTX_RAW->vir, (size_t) pn * H * sizeof(ggml_bf16_t));
            commit_ctx_rows((const ggml_bf16_t *) CTX_RAW->vir, s_pend_pos(seq_id).data(), s_pend_loc(seq_id).data(), pn, seq_id);
            pcmm = false;
        } else {
            commit_ctx_rows(s_pend_raw(seq_id).data(), s_pend_pos(seq_id).data(), s_pend_loc(seq_id).data(), pn, seq_id);
        }
        pn = 0;
    }

    // Branch 1: Context KV Injection graph ("inp_target_features").
    ggml_status compute_ctx_inject(ggml_cgraph * g, const std::map<std::string, ggml_tensor *> & t,
                                   ggml_tensor * inp_target) {
        axera_timer tall("dflash: ctx_inject");
        const int64_t K_enc   = inp_target->ne[0];
        const int     n_tok   = (int) inp_target->ne[1];
        ggml_tensor * inp_pos = names.at("inp_pos");
        ggml_tensor * fc_w    = t.at("fc.weight");
        ggml_tensor * k_idxs  = names.find("k_idxs");
        if (!k_idxs) {
            // Fallback: locate the I64 cell index tensor feeding the first SET_ROWS / CPY KV write.
            for (int i = 0; i < g->n_nodes; ++i) {
                ggml_tensor * node = g->nodes[i];
                if (node->op == GGML_OP_SET_ROWS && node->src[1] && node->src[1]->type == GGML_TYPE_I64 &&
                    node->src[1]->ne[0] == n_tok) {
                    k_idxs = node->src[1];
                    break;
                }
            }
        }
        GGML_ASSERT(inp_target->type == GGML_TYPE_F32 && fc_w->ne[0] == K_enc);
        ensure_geometry();
        GGML_ASSERT(fc_w->ne[1] == H);
        ensure_rope(g, inp_pos, n_tok);
        if (ctx_bound != fc_w->data) {
            init_ctx_banks(t);
            init_fc_banks(fc_w);
            ctx_bound = fc_w->data;
            update_bridge_ready();
        }

        ggml_tensor * inp_g_check = names.find("inp_g_embeddings");
        const bool    need_f32_g  = inp_g_check && (inp_g_check->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 &&
                                    inp_g_check->type == GGML_TYPE_F32;

        // Compute ctx_raw = inp_target @ fc.weight^T -> [n_tok, H] BF16 (NPU dflash.fc_prefill when available!).
        std::vector<float>       ctx_f32;
        std::vector<ggml_bf16_t> ctx_bf16((size_t) n_tok * H);
        if (fc_pre_call.k && FC_TAPS > 0 && K_enc == (int64_t) FC_TAPS * H) {
            axera_timer tfc("dflash: npu fc (ctx_inject)");
            fc_pre_call.in[fc_pre_call.k->input("dflash_taps")] =
                axera_io(FC_PRE_TAPS, fc_pre_call.k->in_bytes("dflash_taps"));
            for (int off = 0; off < n_tok; off += FC_PRE_ROWS) {
                const int chunk = std::min(FC_PRE_ROWS, n_tok - off);
                axera_host_pool().run(chunk, [&](int64_t r) {
                    const float * x = (const float *) ((const char *) inp_target->data + (size_t) (off + r) * inp_target->nb[1]);
                    for (int tap = 0; tap < FC_TAPS; ++tap) {
                        auto * dst = (ggml_bf16_t *) FC_PRE_TAPS->vir + ((size_t) tap * (size_t) FC_PRE_ROWS + (size_t) r) * H;
                        ggml_fp32_to_bf16_row(x + (size_t) tap * H, dst, H);
                    }
                });
                FC_PRE_TAPS->flush();
                fc_pre_call.k->run(fc_pre_call.in, fc_pre_call.out, "dflash fc prefill");
                FC_OUT_T256->invalidate(FC_OUT_T256->vir, (size_t) chunk * H * sizeof(ggml_bf16_t));
                memcpy(ctx_bf16.data() + (size_t) off * H, FC_OUT_T256->vir, (size_t) chunk * H * sizeof(ggml_bf16_t));
            }
            if (need_f32_g) {
                ctx_f32.resize((size_t) n_tok * H);
                axera_host_pool().run(n_tok, [&](int64_t tok) {
                    ggml_bf16_to_fp32_row(ctx_bf16.data() + (size_t) tok * H, ctx_f32.data() + (size_t) tok * H, H);
                });
            }
        } else {
            ctx_f32.resize((size_t) n_tok * H);
            axera_timer tfc("dflash: fc proj (cpu)");
            const auto * traits = ggml_get_type_traits(fc_w->type);
            GGML_ASSERT(fc_w->type == GGML_TYPE_F32 || traits->to_float != nullptr);
            axera_host_pool().run(H, [&](int64_t r) {
                std::vector<float> wrow((size_t) K_enc);
                const void *       wsrc = (const char *) fc_w->data + (size_t) r * fc_w->nb[1];
                if (fc_w->type == GGML_TYPE_F32) {
                    memcpy(wrow.data(), wsrc, (size_t) K_enc * sizeof(float));
                } else {
                    traits->to_float(wsrc, wrow.data(), K_enc);
                }
                for (int tok = 0; tok < n_tok; ++tok) {
                    const float * x = (const float *) ((const char *) inp_target->data + (size_t) tok * inp_target->nb[1]);
                    double        acc = 0.0;
                    for (int64_t k = 0; k < K_enc; ++k) {
                        acc += (double) x[k] * (double) wrow[(size_t) k];
                    }
                    ctx_f32[(size_t) tok * H + r] = (float) acc;
                }
            });
            axera_host_pool().run(n_tok, [&](int64_t tok) {
                ggml_fp32_to_bf16_row(ctx_f32.data() + (size_t) tok * H, ctx_bf16.data() + (size_t) tok * H, H);
            });
        }

        // Optional output: inp_g_embeddings = rmsnorm(ctx_raw) * output_norm_enc (LiliCorr).
        if (ggml_tensor * inp_g = names.find("inp_g_embeddings");
            inp_g && (inp_g->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 && inp_g->type == GGML_TYPE_F32) {
            const float * hnw = (const float *) banks.at("hidden_norm_w")->vir;
            axera_host_pool().run(n_tok, [&](int64_t tok) {
                const float * x = ctx_f32.data() + (size_t) tok * H;
                float *       y = (float *) ((char *) inp_g->data + (size_t) tok * inp_g->nb[1]);
                double        ss = 0.0;
                for (int i = 0; i < H; ++i) {
                    ss += (double) x[i] * x[i];
                }
                const float sc = 1.0f / sqrtf((float) (ss / H) + 1e-6f);
                for (int i = 0; i < H; ++i) {
                    y[i] = x[i] * sc * hnw[i];
                }
            });
            if (ggml_backend_buffer_is_axera(inp_g->buffer)) {
                ((ggml_backend_axera_buffer_context *) inp_g->buffer->context)->flush(inp_g->data, ggml_nbytes(inp_g));
            }
        }

        // Build per-token positions and paged [page, slot] locations (with ring-buffer wrap at PAGES*DF_PG).
        const int32_t *      sids      = axera_ubatch_seq_ids(n_tok);
        const int32_t        seq_id    = sids ? sids[0] : 0;
        const int64_t        pps       = slot_pages();
        const int64_t        pbase     = slot_pbase(seq_id);
        const int64_t        max_cells = pps * DF_PG;
        const int32_t *      pos_raw   = (const int32_t *) inp_pos->data;
        std::vector<int32_t> pos(n_tok);
        std::vector<int32_t> loc2((size_t) n_tok * 2);
        auto &          kvl    = s_kv_len(seq_id);
        auto &          pn     = s_pend_n(seq_id);
        auto &          pcmm   = s_pend_cmm(seq_id);
        auto &          praw   = s_pend_raw(seq_id);
        auto &          ppos   = s_pend_pos(seq_id);
        auto &          ploc   = s_pend_loc(seq_id);
        if (n_tok > 0) {
            const int64_t first_c = (int64_t) pos_raw[0];
            if (first_c == 0) {
                kvl  = 0;
                pn   = 0;
                pcmm = false;
            }
        }
        for (int i = 0; i < n_tok; ++i) {
            pos[i]              = pos_raw[i];
            const int64_t raw_c = (int64_t) pos[i];
            const int64_t c     = ((raw_c % max_cells) + max_cells) % max_cells;
            loc2[2 * i]         = (int32_t) (pbase + c / DF_PG);
            loc2[2 * i + 1]     = (int32_t) (c % DF_PG);
            if (!warmup_active()) {
                kvl = std::max<int64_t>(kvl, raw_c + 1);
            }
        }

        if (warmup_active()) {
            return GGML_STATUS_SUCCESS;
        }

        if (pcmm) {
            flush_pending_ctx(seq_id);
        }
        if (n_tok <= B && pn + n_tok <= B) {
            memcpy(praw.data() + (size_t) pn * H, ctx_bf16.data(), (size_t) n_tok * H * sizeof(ggml_bf16_t));
            for (int i = 0; i < n_tok; ++i) {
                ppos[(size_t) (pn + i)]         = pos[i];
                ploc[(size_t) (pn + i) * 2]     = loc2[2 * i];
                ploc[(size_t) (pn + i) * 2 + 1] = loc2[2 * i + 1];
            }
            pn += n_tok;
            return GGML_STATUS_SUCCESS;
        }

        flush_pending_ctx(seq_id);
        commit_ctx_rows(ctx_bf16.data(), pos.data(), loc2.data(), n_tok, seq_id);
        return GGML_STATUS_SUCCESS;
    }

    // Locate output.weight and optional d2t [V_draft] I64 scatter map starting from result_output.
    static void inspect_head(ggml_tensor * logits, const ggml_tensor *& out_w, const ggml_tensor *& d2t_t) {
        out_w = nullptr;
        d2t_t = nullptr;
        ggml_tensor * cur = logits;
        for (int depth = 0; depth < 12 && cur; ++depth) {
            if (cur->op == GGML_OP_SET_ROWS) {
                if (cur->src[1] && cur->src[1]->type == GGML_TYPE_I64) {
                    d2t_t = cur->src[1];
                }
                cur = cur->src[0];
                continue;
            }
            if (cur->op == GGML_OP_MUL_MAT) {
                out_w = cur->src[0];
                return;
            }
            cur = cur->src[0];
        }
    }

    static float dot_f32_neon_s(const float * a, const float * b, int n) {
#if defined(__ARM_NEON)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
            s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
            s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
            s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        }
        float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        float acc = vaddvq_f32(s);
        for (; i < n; ++i) acc += a[i] * b[i];
        return acc;
#else
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) acc += a[i] * b[i];
        return acc;
#endif
    }

    static void dot4_f32_neon_s(const float * a, const float * b0, const float * b1,
                                const float * b2, const float * b3, int n, float * out4) {
#if defined(__ARM_NEON)
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
        float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
        float32x4_t a20 = a00, a21 = a00, a22 = a00, a23 = a00;
        float32x4_t a30 = a00, a31 = a00, a32 = a00, a33 = a00;
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            const float32x4_t x0 = vld1q_f32(a + i);
            const float32x4_t x1 = vld1q_f32(a + i + 4);
            const float32x4_t x2 = vld1q_f32(a + i + 8);
            const float32x4_t x3 = vld1q_f32(a + i + 12);
            a00 = vfmaq_f32(a00, x0, vld1q_f32(b0 + i));
            a01 = vfmaq_f32(a01, x1, vld1q_f32(b0 + i + 4));
            a02 = vfmaq_f32(a02, x2, vld1q_f32(b0 + i + 8));
            a03 = vfmaq_f32(a03, x3, vld1q_f32(b0 + i + 12));
            a10 = vfmaq_f32(a10, x0, vld1q_f32(b1 + i));
            a11 = vfmaq_f32(a11, x1, vld1q_f32(b1 + i + 4));
            a12 = vfmaq_f32(a12, x2, vld1q_f32(b1 + i + 8));
            a13 = vfmaq_f32(a13, x3, vld1q_f32(b1 + i + 12));
            a20 = vfmaq_f32(a20, x0, vld1q_f32(b2 + i));
            a21 = vfmaq_f32(a21, x1, vld1q_f32(b2 + i + 4));
            a22 = vfmaq_f32(a22, x2, vld1q_f32(b2 + i + 8));
            a23 = vfmaq_f32(a23, x3, vld1q_f32(b2 + i + 12));
            a30 = vfmaq_f32(a30, x0, vld1q_f32(b3 + i));
            a31 = vfmaq_f32(a31, x1, vld1q_f32(b3 + i + 4));
            a32 = vfmaq_f32(a32, x2, vld1q_f32(b3 + i + 8));
            a33 = vfmaq_f32(a33, x3, vld1q_f32(b3 + i + 12));
        }
        float r0 = vaddvq_f32(vaddq_f32(vaddq_f32(a00, a01), vaddq_f32(a02, a03)));
        float r1 = vaddvq_f32(vaddq_f32(vaddq_f32(a10, a11), vaddq_f32(a12, a13)));
        float r2 = vaddvq_f32(vaddq_f32(vaddq_f32(a20, a21), vaddq_f32(a22, a23)));
        float r3 = vaddvq_f32(vaddq_f32(vaddq_f32(a30, a31), vaddq_f32(a32, a33)));
        for (; i < n; ++i) {
            const float x = a[i];
            r0 += x * b0[i];
            r1 += x * b1[i];
            r2 += x * b2[i];
            r3 += x * b3[i];
        }
        out4[0] = r0;
        out4[1] = r1;
        out4[2] = r2;
        out4[3] = r3;
#else
        out4[0] = dot_f32_neon_s(a, b0, n);
        out4[1] = dot_f32_neon_s(a, b1, n);
        out4[2] = dot_f32_neon_s(a, b2, n);
        out4[3] = dot_f32_neon_s(a, b3, n);
#endif
    }

    void project_sel_hidden_batch_m(int M, const float * hx_all, float * grv_all) const {
        const int R = sel_rank;
        axera_host_pool().run((R + 3) / 4, [&](int64_t bg) {
            const int d0 = (int) (bg * 4);
            const int d1 = std::min(R, d0 + 4);
            const float * w0 = sel_hidden_f32.data() + (size_t) d0 * H;
            const float * w1 = (d0 + 1 < d1) ? sel_hidden_f32.data() + (size_t) (d0 + 1) * H : w0;
            const float * w2 = (d0 + 2 < d1) ? sel_hidden_f32.data() + (size_t) (d0 + 2) * H : w0;
            const float * w3 = (d0 + 3 < d1) ? sel_hidden_f32.data() + (size_t) (d0 + 3) * H : w0;
            for (int m = 0; m < M; ++m) {
                const float * hx = hx_all + (size_t) m * H;
                float * dst = grv_all + (size_t) m * R + d0;
                dst[0] = dot_f32_neon_s(w0, hx, H);
                if (d0 + 1 < d1) dst[1] = dot_f32_neon_s(w1, hx, H);
                if (d0 + 2 < d1) dst[2] = dot_f32_neon_s(w2, hx, H);
                if (d0 + 3 < d1) dst[3] = dot_f32_neon_s(w3, hx, H);
            }
        });
    }

    void read_sel_cb_row(const ggml_tensor * cb, int32_t tok, float * dst) const {
        const void * src = (const char *) cb->data + (size_t) tok * cb->nb[1];
        if (cb->type == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, sel_rank);
        } else if (cb->type == GGML_TYPE_F32) {
            memcpy(dst, src, (size_t) sel_rank * sizeof(float));
        } else {
            ggml_get_type_traits(cb->type)->to_float(src, dst, sel_rank);
        }
    }

    void embed_token_bf16(const ggml_tensor * tok_embd, const ggml_type_traits * traits, int32_t tok_id,
                          ggml_bf16_t * dst) {
        const void * src = (const char *) tok_embd->data + (size_t) tok_id * tok_embd->nb[1];
        if (tok_embd->type == GGML_TYPE_BF16) {
            memcpy(dst, src, (size_t) H * sizeof(ggml_bf16_t));
        } else if (tok_embd->type == GGML_TYPE_F32) {
            ggml_fp32_to_bf16_row((const float *) src, dst, H);
        } else {
            if ((int) scratch_emb_tmp.size() < H) {
                scratch_emb_tmp.resize((size_t) H);
            }
            traits->to_float(src, scratch_emb_tmp.data(), H);
            ggml_fp32_to_bf16_row(scratch_emb_tmp.data(), dst, H);
        }
    }

    // Direct NPU DFlash2 lattice drafting (bypasses llama_process(ctx_dft) + get_tensor completely).
    bool bridge_draft_dflash2(int32_t n_slots, const int32_t * seq_ids, const int32_t * anchor_ids,
                              const int32_t * anchor_pos, int32_t block_tokens, int32_t mask_token_id,
                              float * out_lattice, int32_t out_stride) {
        constexpr int TOP_K = 16;
        const bool have_4_kern = (draft16x4.call.k != nullptr && draft16x4.B_slot == 4) ||
                                 (draft8x4.call.k != nullptr && draft8x4.B_slot == 4);
        const bool want_4      = (block_tokens == 4 && have_4_kern);
        if (!draft_bound || !cached_tok_embd_t || !sel_prev_t || !sel_next_t || sel_rank <= 0 ||
            !has_draft_topk || TOPK_K != TOP_K || !rope_ready || (!want_4 && block_tokens != B) ||
            out_stride < TOP_K + TOP_K * TOP_K) {
            return false;
        }
        axera_timer tall("dflash: draft (direct)");
        const ggml_tensor *      tok_embd  = cached_tok_embd_t;
        const auto *             traits    = ggml_get_type_traits(tok_embd->type);
        const size_t             row_bytes = (size_t) H * sizeof(ggml_bf16_t);
        const int                R         = sel_rank;
        const int                half      = ROT / 2;
        const int64_t            pps       = slot_pages();
        const int64_t            max_cells = pps * DF_PG;

        auto run_selector_group = [&](int n_act, int s_off, int B_s, bool is_opt,
                                      const ggml_bf16_t * all_hx, const float * npu_sel_grv,
                                      const float * npu_tv, const int32_t * npu_ti) {
            const int n_pos_per_slot = B_s - 1;
            const int M              = n_act * n_pos_per_slot;
            const float * grv_base   = npu_sel_grv;
            if (!grv_base) {
                scratch_hx_all.resize((size_t) M * (size_t) H);
                scratch_grv_all.resize((size_t) M * (size_t) R);
                if (M >= 14) {
                    axera_host_pool().run(M, [&](int64_t gi) {
                        const int s  = (int) (gi / n_pos_per_slot);
                        const int r  = (int) (gi % n_pos_per_slot) + 1;
                        const int gr = s * B_s + r;
                        ggml_bf16_to_fp32_row(all_hx + (size_t) gr * (size_t) H,
                                              scratch_hx_all.data() + (size_t) gi * (size_t) H, H);
                    });
                } else {
                    for (int gi = 0; gi < M; ++gi) {
                        const int s  = gi / n_pos_per_slot;
                        const int r  = (gi % n_pos_per_slot) + 1;
                        const int gr = s * B_s + r;
                        ggml_bf16_to_fp32_row(all_hx + (size_t) gr * (size_t) H,
                                              scratch_hx_all.data() + (size_t) gi * (size_t) H, H);
                    }
                }
                project_sel_hidden_batch_m(M, scratch_hx_all.data(), scratch_grv_all.data());
                grv_base = scratch_grv_all.data();
            }
            axera_host_pool().run(M, [&](int64_t gi) {
                const int       s      = (int) (gi / n_pos_per_slot);
                const int       r      = (int) (gi % n_pos_per_slot) + 1;
                const int       row_i  = is_opt ? (int) gi : (s * B_s + r);
                const int       prev_i = is_opt ? (int) (gi - 1) : (s * B_s + r - 1);
                float *         dst    = out_lattice + (size_t) ((s_off + s) * B_s + r) * (size_t) out_stride;
                const float *   ur     = npu_tv + (size_t) row_i * TOP_K;
                const int32_t * cr     = npu_ti + (size_t) row_i * TOP_K;
                const float *   grv    = grv_base + (size_t) gi * (size_t) R;

                thread_local std::vector<float> next_e, cond;
                next_e.resize((size_t) TOP_K * (size_t) R);
                cond.resize((size_t) R);

                for (int k = 0; k < TOP_K; ++k) {
                    dst[k] = (float) cr[k];
                    read_sel_cb_row(sel_next_t, cr[k], next_e.data() + (size_t) k * (size_t) R);
                }
                const bool prev_fixed = (r == 1);
                const int  n_pred     = prev_fixed ? 1 : TOP_K;
                for (int p = 0; p < n_pred; ++p) {
                    const int32_t pid = prev_fixed ? anchor_ids[s_off + s] : npu_ti[(size_t) prev_i * TOP_K + p];
                    read_sel_cb_row(sel_prev_t, pid, cond.data());
                    int d = 0;
#if defined(__ARM_NEON)
                    for (; d + 4 <= R; d += 4) {
                        vst1q_f32(cond.data() + d, vmulq_f32(vld1q_f32(cond.data() + d), vld1q_f32(grv + d)));
                    }
#endif
                    for (; d < R; ++d) {
                        cond[(size_t) d] *= grv[(size_t) d];
                    }
                    float * sc_row = dst + TOP_K + (size_t) p * TOP_K;
                    for (int k = 0; k < TOP_K; k += 4) {
                        float d4[4];
                        dot4_f32_neon_s(cond.data(),
                                        next_e.data() + (size_t) (k + 0) * (size_t) R,
                                        next_e.data() + (size_t) (k + 1) * (size_t) R,
                                        next_e.data() + (size_t) (k + 2) * (size_t) R,
                                        next_e.data() + (size_t) (k + 3) * (size_t) R,
                                        R, d4);
                        sc_row[k + 0] = d4[0] + ur[k + 0];
                        sc_row[k + 1] = d4[1] + ur[k + 1];
                        sc_row[k + 2] = d4[2] + ur[k + 2];
                        sc_row[k + 3] = d4[3] + ur[k + 3];
                    }
                }
                if (n_pred == 1) {
                    for (int p = 1; p < TOP_K; ++p) {
                        memcpy(dst + TOP_K + (size_t) p * TOP_K, dst + TOP_K, (size_t) TOP_K * sizeof(float));
                    }
                }
            });
        };

        auto run_multi_direct = [&](multi_draft_call & md, int s_off, int n_active) {
            const int S   = md.S;
            const int B_s = md.B_slot;
            auto * nemb   = (ggml_bf16_t *) md.NOISE_EMB->vir;
            auto * craw   = (ggml_bf16_t *) md.CTX_RAW->vir;
            auto * cval   = (int32_t *) md.CTX_VALID->vir;
            auto * cloc   = (int32_t *) md.CTX_LOC->vir;
            auto * ip     = (int32_t *) md.INDPTR->vir;
            auto * idx    = (int32_t *) md.INDICES->vir;
            auto * vlen   = (int32_t *) md.VALID_KV->vir;
            auto * cos_c  = (float *) md.COS_CTX->vir;
            auto * sin_c  = (float *) md.SIN_CTX->vir;
            auto * cos_n  = (float *) md.COS_NOISE->vir;
            auto * sin_n  = (float *) md.SIN_NOISE->vir;

            const bool cache_hit = md.cached_tok_embd == tok_embd->data && (int) md.cached_noise_ids.size() == S * B_s;
            if (!cache_hit) {
                memset(nemb, 0, md.NOISE_EMB->size);
                md.cached_noise_ids.assign((size_t) (S * B_s), -1);
                md.cached_tok_embd = tok_embd->data;
            }
            int32_t pos_seq[16];
            int     page_cursor = 0;
            bool    any_ctx     = false;
            ip[0]               = 0;
            for (int s = 0; s < S; ++s) {
                ggml_bf16_t * nemb_s = nemb + (size_t) (s * B_s) * H;
                ggml_bf16_t * craw_s = craw + (size_t) (s * B_s) * H;
                int32_t *     cloc_s = cloc + (size_t) (s * B_s) * 2;
                if (s >= n_active) {
                    if (md.cached_noise_ids[(size_t) (s * B_s)] != -2) {
                        memset(nemb_s, 0, (size_t) B_s * row_bytes);
                        for (int r = 0; r < B_s; ++r) md.cached_noise_ids[(size_t) (s * B_s + r)] = -2;
                        if (cache_hit) md.NOISE_EMB->flush(nemb_s, (size_t) B_s * row_bytes);
                    }
                    cval[s] = 0;
                    for (int i = 0; i < B_s; ++i) {
                        cloc_s[2 * i]     = PAGES - 1;
                        cloc_s[2 * i + 1] = (s * B_s + i) % DF_PG;
                    }
                    ip[s + 1] = page_cursor;
                    vlen[s]   = 0;
                    continue;
                }
                const int32_t seq_id = seq_ids[s_off + s];
                const int32_t aid    = anchor_ids[s_off + s];
                const int32_t apos   = anchor_pos[s_off + s];
                for (int r = 0; r < B_s; ++r) {
                    const int32_t tid = (r == 0) ? aid : mask_token_id;
                    const size_t  ci  = (size_t) (s * B_s + r);
                    if (!cache_hit || md.cached_noise_ids[ci] != tid) {
                        embed_token_bf16(tok_embd, traits, tid, nemb_s + (size_t) r * H);
                        md.cached_noise_ids[ci] = tid;
                        if (cache_hit) {
                            md.NOISE_EMB->flush(nemb_s + (size_t) r * H, row_bytes);
                        }
                    }
                    pos_seq[r] = apos + r;
                }
                auto & pn   = s_pend_n(seq_id);
                auto & pcmm = s_pend_cmm(seq_id);
                auto & praw = s_pend_raw(seq_id);
                auto & ppos = s_pend_pos(seq_id);
                auto & ploc = s_pend_loc(seq_id);
                auto & kvl  = s_kv_len(seq_id);
                int64_t abs_len = std::max<int64_t>(0, std::min<int64_t>(kvl, (int64_t) apos));
                kvl = abs_len;
                if (pn > 0) {
                    int keep = 0;
                    while (keep < pn && (int64_t) ppos[(size_t) keep] < abs_len) {
                        ++keep;
                    }
                    pn = keep;
                    if (pn == 0) {
                        pcmm = false;
                    }
                }
                if (pn > B_s) {
                    flush_pending_ctx(seq_id);
                }
                cval[s]     = pn;
                if (pn > 0) {
                    any_ctx = true;
                    if (pcmm) {
                        CTX_RAW->invalidate(CTX_RAW->vir, (size_t) pn * row_bytes);
                        memcpy(craw_s, CTX_RAW->vir, (size_t) pn * row_bytes);
                    } else {
                        memcpy(craw_s, praw.data(), (size_t) pn * row_bytes);
                    }
                    for (int i = 0; i < B_s; ++i) {
                        cloc_s[2 * i]     = i < pn ? ploc[(size_t) (2 * i)] : (PAGES - 1);
                        cloc_s[2 * i + 1] = i < pn ? ploc[(size_t) (2 * i + 1)] : ((s * B_s + i) % DF_PG);
                    }
                    fill_rope_f32_at(ppos.data(), pn, B_s, cos_c + (size_t) (s * B_s) * half,
                                     sin_c + (size_t) (s * B_s) * half);
                } else {
                    for (int i = 0; i < B_s; ++i) {
                        cloc_s[2 * i]     = PAGES - 1;
                        cloc_s[2 * i + 1] = (s * B_s + i) % DF_PG;
                    }
                }
                fill_rope_f32_at(pos_seq, B_s, B_s, cos_n + (size_t) (s * B_s) * half, sin_n + (size_t) (s * B_s) * half);

                const int64_t hist_abs = (md.is_opt && pn > 0)
                    ? std::max<int64_t>(0, std::min<int64_t>(abs_len, (int64_t) ppos[0]))
                    : abs_len;
                int64_t hist_pages = 0, hist_len = 0;
                const int64_t pbase = slot_pbase(seq_id);
                const int max_md_idx = (int) (md.INDICES->size / sizeof(int32_t));
                if (hist_abs <= max_cells) {
                    hist_len   = hist_abs;
                    hist_pages = (hist_len + DF_PG - 1) / DF_PG;
                    GGML_ASSERT(page_cursor + (int) hist_pages <= max_md_idx);
                    for (int i = 0; i < hist_pages; ++i) idx[page_cursor++] = (int32_t) (pbase + i);
                } else {
                    const int64_t total_pages = (hist_abs + DF_PG - 1) / DF_PG;
                    const int64_t rem         = ((hist_abs - 1) % DF_PG) + 1;
                    const int64_t oldest_pg   = (total_pages - pps) % pps;
                    hist_pages                = pps;
                    hist_len                  = (pps - 1) * DF_PG + rem;
                    GGML_ASSERT(page_cursor + (int) pps <= max_md_idx);
                    for (int i = 0; i < pps; ++i) idx[page_cursor++] = (int32_t) (pbase + (oldest_pg + i) % pps);
                }
                ip[s + 1] = page_cursor;
                vlen[s]   = (int32_t) hist_len;
                pn        = 0;
                pcmm      = false;
            }
            if (!cache_hit) {
                md.NOISE_EMB->flush();
            }
            if (any_ctx) {
                md.CTX_RAW->flush(md.CTX_RAW->vir, (size_t) (n_active * B_s) * row_bytes);
                md.COS_CTX->flush(md.COS_CTX->vir, (size_t) (n_active * B_s) * half * sizeof(float));
                md.SIN_CTX->flush(md.SIN_CTX->vir, (size_t) (n_active * B_s) * half * sizeof(float));
            }
            md.CTX_VALID->flush();
            md.CTX_LOC->flush();
            md.INDPTR->flush();
            if (page_cursor > 0) {
                md.INDICES->flush(md.INDICES->vir, std::min<size_t>(md.INDICES->size, std::max<size_t>(64, (size_t) page_cursor * sizeof(int32_t))));
            }
            md.VALID_KV->flush();
            md.COS_NOISE->flush(md.COS_NOISE->vir, (size_t) (n_active * B_s) * half * sizeof(float));
            md.SIN_NOISE->flush(md.SIN_NOISE->vir, (size_t) (n_active * B_s) * half * sizeof(float));
            {
                const char * tag = (S == 16 && B_s == 4) ? "dflash: npu draft 16x4"
                                 : (S == 16)             ? "dflash: npu draft 16x8"
                                 : (S == 8 && B_s == 4)  ? "dflash: npu draft 8x4"
                                 : (S == 8)              ? "dflash: npu draft 8x8"
                                                         : "dflash: npu draft 4x8";
                axera_timer tn(tag);
                md.call.k->run(md.call.in, md.call.out, tag);
            }
            const char * sel_tag = (S == 16 && B_s == 4) ? "dflash2: fast selector 16x4 (cpu)"
                                 : (S == 16)             ? "dflash2: fast selector 16x8 (cpu)"
                                 : (S == 8 && B_s == 4)  ? "dflash2: fast selector 8x4 (cpu)"
                                 : (S == 8)              ? "dflash2: fast selector 8x8 (cpu)"
                                                         : "dflash2: fast selector 4x8 (cpu)";
            axera_timer tsel(sel_tag);
            if (md.is_opt) {
                const int active_draft_rows = n_active * (B_s - 1);
                md.SEL_HIDDEN_OUT->invalidate(md.SEL_HIDDEN_OUT->vir, (size_t) active_draft_rows * (size_t) R * sizeof(float));
                md.TOPK_VALS->invalidate(md.TOPK_VALS->vir, (size_t) active_draft_rows * TOP_K * sizeof(float));
                md.TOPK_IDS->invalidate(md.TOPK_IDS->vir, (size_t) active_draft_rows * TOP_K * sizeof(int32_t));
                run_selector_group(n_active, s_off, B_s, true, nullptr, (const float *) md.SEL_HIDDEN_OUT->vir,
                                   (const float *) md.TOPK_VALS->vir, (const int32_t *) md.TOPK_IDS->vir);
            } else {
                const int active_rows = n_active * B_s;
                md.HEAD_X->invalidate(md.HEAD_X->vir, (size_t) active_rows * row_bytes);
                md.TOPK_VALS->invalidate(md.TOPK_VALS->vir, (size_t) active_rows * TOP_K * sizeof(float));
                md.TOPK_IDS->invalidate(md.TOPK_IDS->vir, (size_t) active_rows * TOP_K * sizeof(int32_t));
                run_selector_group(n_active, s_off, B_s, false, (const ggml_bf16_t *) md.HEAD_X->vir, nullptr,
                                   (const float *) md.TOPK_VALS->vir, (const int32_t *) md.TOPK_IDS->vir);
            }
        };

        int si = 0;
        while (si < n_slots) {
            const int rem = n_slots - si;
            if (want_4) {
                if (draft16x4.S == 16 && (rem >= 9 || draft8x4.S != 8)) {
                    const int take = std::min(rem, 16);
                    run_multi_direct(draft16x4, si, take);
                    si += take;
                } else {
                    const int take = std::min(rem, 8);
                    run_multi_direct(draft8x4, si, take);
                    si += take;
                }
            } else if (draft16x8.S == 16 && rem >= 9) {
                const int take = std::min(rem, 16);
                run_multi_direct(draft16x8, si, take);
                si += take;
            } else if (draft8.S == 8 && rem >= 5) {
                const int take = std::min(rem, 8);
                run_multi_direct(draft8, si, take);
                si += take;
            } else if (draft4.S == 4 && rem >= 2) {
                const int take = std::min(rem, 4);
                run_multi_direct(draft4, si, take);
                si += take;
            } else {
                const int32_t seq_id = seq_ids[si];
                const int32_t aid    = anchor_ids[si];
                const int32_t apos   = anchor_pos[si];
                const bool cache_hit = cached_tok_embd == tok_embd->data && cached_noise_cnt == B &&
                                       (int) cached_noise_ids.size() == B;
                if (!cache_hit) {
                    memset(NOISE_EMB->vir, 0, NOISE_EMB->size);
                    cached_noise_ids.assign((size_t) B, -1);
                    cached_noise_cnt = B;
                    cached_tok_embd  = tok_embd->data;
                }
                int dirty_lo = B, dirty_hi = -1;
                int32_t pos_seq[16];
                for (int r = 0; r < B; ++r) {
                    const int32_t tid = (r == 0) ? aid : mask_token_id;
                    pos_seq[r] = apos + r;
                    if (!cache_hit || cached_noise_ids[(size_t) r] != tid) {
                        embed_token_bf16(tok_embd, traits, tid, (ggml_bf16_t *) NOISE_EMB->vir + (size_t) r * H);
                        cached_noise_ids[(size_t) r] = tid;
                        if (r < dirty_lo) dirty_lo = r;
                        if (r > dirty_hi) dirty_hi = r;
                    }
                }
                if (!cache_hit) {
                    NOISE_EMB->flush();
                } else if (dirty_hi >= dirty_lo) {
                    NOISE_EMB->flush((char *) NOISE_EMB->vir + (size_t) dirty_lo * row_bytes,
                                     (size_t) (dirty_hi - dirty_lo + 1) * row_bytes);
                }
                auto & pn   = s_pend_n(seq_id);
                auto & pcmm = s_pend_cmm(seq_id);
                auto & praw = s_pend_raw(seq_id);
                auto & ppos = s_pend_pos(seq_id);
                auto & ploc = s_pend_loc(seq_id);
                const int64_t pbase   = slot_pbase(seq_id);
                auto &        kvl     = s_kv_len(seq_id);
                int64_t       abs_len = std::max<int64_t>(0, std::min<int64_t>(kvl, (int64_t) apos));
                kvl = abs_len;
                // Trim rejected verify rows from pending context BEFORE setting CTX_VALID / cloc!
                if (pn > 0) {
                    int keep = 0;
                    while (keep < pn && (int64_t) ppos[(size_t) keep] < abs_len) {
                        ++keep;
                    }
                    pn = keep;
                    if (pn == 0) {
                        pcmm = false;
                    }
                }
                *(int32_t *) CTX_VALID->vir = pn;
                auto * cloc = (int32_t *) CTX_LOC->vir;
                if (pn > 0) {
                    if (!pcmm) {
                        if (pn < B) {
                            memset((char *) CTX_RAW->vir + (size_t) pn * row_bytes, 0, (size_t) (B - pn) * row_bytes);
                        }
                        memcpy(CTX_RAW->vir, praw.data(), (size_t) pn * row_bytes);
                        CTX_RAW->flush();
                    }
                    for (int i = 0; i < B; ++i) {
                        if (i < pn) {
                            cloc[2 * i]     = ploc[(size_t) (2 * i)];
                            cloc[2 * i + 1] = ploc[(size_t) (2 * i + 1)];
                        } else if (draft_is_opt) {
                            cloc[2 * i]     = PAGES - 1;
                            cloc[2 * i + 1] = i % DF_PG;
                        } else {
                            cloc[2 * i]     = ploc[(size_t) (2 * (pn - 1))];
                            cloc[2 * i + 1] = ploc[(size_t) (2 * (pn - 1) + 1)];
                        }
                    }
                    fill_rope_f32(ppos.data(), pn, B, COS_CTX, SIN_CTX);
                } else if (draft_is_opt) {
                    for (int i = 0; i < B; ++i) {
                        cloc[2 * i]     = PAGES - 1;
                        cloc[2 * i + 1] = i % DF_PG;
                    }
                } else {
                    memset(cloc, 0, CTX_LOC->size);
                }
                CTX_VALID->flush();
                CTX_LOC->flush();
                fill_rope_f32(pos_seq, B, B, COS_NOISE, SIN_NOISE);

                const int64_t hist_abs = (draft_is_opt && pn > 0)
                    ? std::max<int64_t>(0, std::min<int64_t>(abs_len, (int64_t) ppos[0]))
                    : abs_len;
                int64_t hist_pages = 0, hist_len = 0;
                auto *  idx_ptr = (int32_t *) INDICES->vir;
                if (hist_abs <= max_cells) {
                    hist_len   = hist_abs;
                    hist_pages = (hist_len + DF_PG - 1) / DF_PG;
                    for (int i = 0; i < hist_pages; ++i) idx_ptr[i] = (int32_t) (pbase + i);
                } else {
                    const int64_t total_pages = (hist_abs + DF_PG - 1) / DF_PG;
                    const int64_t rem_p       = ((hist_abs - 1) % DF_PG) + 1;
                    const int64_t oldest_pg   = (total_pages - pps) % pps;
                    hist_pages                = pps;
                    hist_len                  = (pps - 1) * DF_PG + rem_p;
                    for (int i = 0; i < pps; ++i) idx_ptr[i] = (int32_t) (pbase + (oldest_pg + i) % pps);
                }
                ((int32_t *) INDPTR->vir)[0] = 0;
                ((int32_t *) INDPTR->vir)[1] = (int32_t) hist_pages;
                *(int32_t *) VALID_KV->vir   = (int32_t) hist_len;
                INDICES->flush(INDICES->vir, std::min<size_t>(INDICES->size, std::max<size_t>(64, (size_t) hist_pages * sizeof(int32_t))));
                INDPTR->flush();
                VALID_KV->flush();
                {
                    axera_timer tn("dflash: npu draft");
                    draft_call.k->run(draft_call.in, draft_call.out, "dflash draft");
                }
                pn   = 0;
                pcmm = false;

                axera_timer tsel("dflash2: fast selector (cpu)");
                if (draft_is_opt) {
                    const int draft_rows = B - 1;
                    SEL_HIDDEN_OUT->invalidate(SEL_HIDDEN_OUT->vir, (size_t) draft_rows * (size_t) R * sizeof(float));
                    DRAFT_TOPK_VALS->invalidate(DRAFT_TOPK_VALS->vir, (size_t) draft_rows * TOP_K * sizeof(float));
                    DRAFT_TOPK_IDS->invalidate(DRAFT_TOPK_IDS->vir, (size_t) draft_rows * TOP_K * sizeof(int32_t));
                    run_selector_group(1, si, B, true, nullptr, (const float *) SEL_HIDDEN_OUT->vir,
                                       (const float *) DRAFT_TOPK_VALS->vir, (const int32_t *) DRAFT_TOPK_IDS->vir);
                } else {
                    HEAD_X->invalidate((char *) HEAD_X->vir + row_bytes, (size_t) (B - 1) * row_bytes);
                    DRAFT_TOPK_VALS->invalidate(DRAFT_TOPK_VALS->vir, (size_t) B * TOP_K * sizeof(float));
                    DRAFT_TOPK_IDS->invalidate(DRAFT_TOPK_IDS->vir, (size_t) B * TOP_K * sizeof(int32_t));
                    run_selector_group(1, si, B, false, (const ggml_bf16_t *) HEAD_X->vir, nullptr,
                                       (const float *) DRAFT_TOPK_VALS->vir, (const int32_t *) DRAFT_TOPK_IDS->vir);
                }
                ++si;
            }
        }
        return true;
    }

    // Branch 2: Non-causal Block Diffusion Draft graph ("inp_noise_embd").
    ggml_status compute_draft(ggml_cgraph * g, const std::map<std::string, ggml_tensor *> & t,
                              ggml_tensor * inp_noise) {
        axera_timer tall("dflash: draft");
        ggml_tensor * get_rows   = (inp_noise->op == GGML_OP_SCALE) ? inp_noise->src[0] : inp_noise;
        ggml_tensor * inp_tokens = names.find("inp_tokens");
        if (!inp_tokens && get_rows && get_rows->op == GGML_OP_GET_ROWS) {
            inp_tokens = get_rows->src[1];
        }
        ggml_tensor * inp_pos    = names.at("inp_pos");
        ggml_tensor * logits     = names.at("result_output");
        ggml_tensor * norm_out   = names.find("result_norm");
        GGML_ASSERT(inp_tokens && inp_tokens->type == GGML_TYPE_I32);

        const int n_tok = (int) inp_tokens->ne[0];
        ensure_geometry();
        GGML_ASSERT(n_tok >= 1);
        ensure_rope(g, inp_pos, n_tok);

        const ggml_tensor * out_w = nullptr;
        const ggml_tensor * d2t_t = nullptr;
        inspect_head(logits, out_w, d2t_t);
        GGML_ASSERT(out_w != nullptr && "axera dflash: could not find LM head weight behind result_output");
        GGML_ASSERT(out_w->ne[1] == V_KERN && "axera dflash: LM head vocab mismatch with dflash.draft kernel");

        const ggml_tensor * out_norm_w = t.at("output_norm.weight");
        const ggml_tensor * w0         = t.at("blk.0.attn_norm.weight");
        if (draft_bound != w0->data || head_bound != out_w->data) {
            init_draft_banks(t, out_w, out_norm_w);
            draft_bound = w0->data;
            update_bridge_ready();
        }

        const ggml_tensor * tok_embd = get_rows->src[0];
        GGML_ASSERT(tok_embd && tok_embd->ne[0] == H);
        cached_tok_embd_t = tok_embd;
        scratch_ids.assign((const int32_t *) inp_tokens->data, (const int32_t *) inp_tokens->data + n_tok);
        scratch_pos.assign((const int32_t *) inp_pos->data, (const int32_t *) inp_pos->data + n_tok);
        const int32_t * ids       = scratch_ids.data();
        const int32_t * noise_pos = scratch_pos.data();
        const auto *    traits    = ggml_get_type_traits(tok_embd->type);
        const int32_t * sids      = axera_ubatch_seq_ids(n_tok);

        struct draft_run { int32_t seq_id; int beg; int cnt; };
        std::vector<draft_run> runs;
        for (int i = 0; i < n_tok; ) {
            const int32_t sid = sids ? sids[i] : 0;
            int           j   = i + 1;
            while (j < n_tok && (sids ? sids[j] : 0) == sid && (j - i) < B) {
                ++j;
            }
            runs.push_back({ sid, i, j - i });
            i = j;
        }

        ggml_tensor * lattice = names.find("dflash2_lattice");
        const bool    fast_dflash2 =
            lattice && sel_prev_t && sel_next_t && sel_rank > 0 && V_KERN == sel_prev_t->ne[1] && !d2t_t &&
            lattice->type == GGML_TYPE_F32 && lattice->ne[0] == H && lattice->ne[1] == n_tok;
        const bool need_norm_out = !fast_dflash2 && norm_out && norm_out->type == GGML_TYPE_F32 &&
                                   ((norm_out->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || lattice != nullptr);

        auto dot_f32_neon = [](const float * a, const float * b, int n) -> float {
#if defined(__ARM_NEON)
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
            float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
            int i = 0;
            for (; i + 16 <= n; i += 16) {
                s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
                s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
                s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
                s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
            }
            float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            float acc = vaddvq_f32(s);
            for (; i < n; ++i) acc += a[i] * b[i];
            return acc;
#else
            float acc = 0.0f;
            for (int i = 0; i < n; ++i) acc += a[i] * b[i];
            return acc;
#endif
        };

        auto project_sel_hidden_batch = [&](int M, const float * hx_all, float * grv_all) {
            const int R = sel_rank;
            axera_host_pool().run((R + 3) / 4, [&](int64_t bg) {
                const int d0 = (int) (bg * 4);
                const int d1 = std::min(R, d0 + 4);
                const float * w0 = sel_hidden_f32.data() + (size_t) d0 * H;
                const float * w1 = (d0 + 1 < d1) ? sel_hidden_f32.data() + (size_t) (d0 + 1) * H : w0;
                const float * w2 = (d0 + 2 < d1) ? sel_hidden_f32.data() + (size_t) (d0 + 2) * H : w0;
                const float * w3 = (d0 + 3 < d1) ? sel_hidden_f32.data() + (size_t) (d0 + 3) * H : w0;
                for (int m = 0; m < M; ++m) {
                    const float * hx = hx_all + (size_t) m * H;
                    float * dst = grv_all + (size_t) m * R + d0;
                    dst[0] = dot_f32_neon(w0, hx, H);
                    if (d0 + 1 < d1) dst[1] = dot_f32_neon(w1, hx, H);
                    if (d0 + 2 < d1) dst[2] = dot_f32_neon(w2, hx, H);
                    if (d0 + 3 < d1) dst[3] = dot_f32_neon(w3, hx, H);
                }
            });
        };

        auto run_multi_draft = [&](multi_draft_call & md, size_t ri0, int n_active) {
            const int     S         = md.S;
            const int     half      = ROT / 2;
            const int64_t pps       = slot_pages();
            const int64_t max_cells = pps * DF_PG;

            auto * nemb   = (ggml_bf16_t *) md.NOISE_EMB->vir;
            auto * craw   = (ggml_bf16_t *) md.CTX_RAW->vir;
            auto * cval   = (int32_t *) md.CTX_VALID->vir;
            auto * cloc   = (int32_t *) md.CTX_LOC->vir;
            auto * ip     = (int32_t *) md.INDPTR->vir;
            auto * idx    = (int32_t *) md.INDICES->vir;
            auto * vlen   = (int32_t *) md.VALID_KV->vir;
            auto * cos_c  = (float *) md.COS_CTX->vir;
            auto * sin_c  = (float *) md.SIN_CTX->vir;
            auto * cos_n  = (float *) md.COS_NOISE->vir;
            auto * sin_n  = (float *) md.SIN_NOISE->vir;

            int page_cursor = 0;
            ip[0]           = 0;
            std::vector<float> tmp((size_t) H);
            for (int s = 0; s < S; ++s) {
                ggml_bf16_t * nemb_s = nemb + (size_t) (s * B) * H;
                ggml_bf16_t * craw_s = craw + (size_t) (s * B) * H;
                int32_t *     cloc_s = cloc + (size_t) (s * B) * 2;
                if (s >= n_active) {
                    memset(nemb_s, 0, (size_t) B * H * sizeof(ggml_bf16_t));
                    memset(craw_s, 0, (size_t) B * H * sizeof(ggml_bf16_t));
                    cval[s] = 0;
                    for (int i = 0; i < B; ++i) {
                        cloc_s[2 * i]     = PAGES - 1;
                        cloc_s[2 * i + 1] = (s * B + i) % DF_PG;
                    }
                    memset(cos_c + (size_t) (s * B) * half, 0, (size_t) B * half * sizeof(float));
                    memset(sin_c + (size_t) (s * B) * half, 0, (size_t) B * half * sizeof(float));
                    memset(cos_n + (size_t) (s * B) * half, 0, (size_t) B * half * sizeof(float));
                    memset(sin_n + (size_t) (s * B) * half, 0, (size_t) B * half * sizeof(float));
                    ip[s + 1] = page_cursor;
                    vlen[s]   = 0;
                    continue;
                }
                const auto &    run    = runs[ri0 + (size_t) s];
                const int32_t   seq_id = run.seq_id;
                const int       cnt    = run.cnt;
                const int32_t * r_ids  = ids + run.beg;
                const int32_t * r_pos  = noise_pos + run.beg;

                for (int r = 0; r < cnt; ++r) {
                    const void *  src = (const char *) tok_embd->data + (size_t) r_ids[r] * tok_embd->nb[1];
                    ggml_bf16_t * dst = nemb_s + (size_t) r * H;
                    if (tok_embd->type == GGML_TYPE_BF16) {
                        memcpy(dst, src, (size_t) H * sizeof(ggml_bf16_t));
                    } else if (tok_embd->type == GGML_TYPE_F32) {
                        ggml_fp32_to_bf16_row((const float *) src, dst, H);
                    } else {
                        traits->to_float(src, tmp.data(), H);
                        ggml_fp32_to_bf16_row(tmp.data(), dst, H);
                    }
                }
                if (cnt < B) {
                    memset(nemb_s + (size_t) cnt * H, 0, (size_t) (B - cnt) * H * sizeof(ggml_bf16_t));
                }

                auto & pn   = s_pend_n(seq_id);
                auto & pcmm = s_pend_cmm(seq_id);
                auto & praw = s_pend_raw(seq_id);
                auto & ppos = s_pend_pos(seq_id);
                auto & ploc = s_pend_loc(seq_id);
                auto & kvl  = s_kv_len(seq_id);
                int64_t abs_len = std::max<int64_t>(0, std::min<int64_t>(kvl, (int64_t) r_pos[0]));
                kvl = abs_len;
                if (pn > 0) {
                    int keep = 0;
                    while (keep < pn && (int64_t) ppos[(size_t) keep] < abs_len) {
                        ++keep;
                    }
                    pn = keep;
                    if (pn == 0) {
                        pcmm = false;
                    }
                }
                cval[s]     = pn;
                if (pn > 0) {
                    if (pcmm) {
                        CTX_RAW->invalidate(CTX_RAW->vir, (size_t) pn * H * sizeof(ggml_bf16_t));
                        memcpy(craw_s, CTX_RAW->vir, (size_t) pn * H * sizeof(ggml_bf16_t));
                    } else {
                        memcpy(craw_s, praw.data(), (size_t) pn * H * sizeof(ggml_bf16_t));
                    }
                    if (pn < B) {
                        memset(craw_s + (size_t) pn * H, 0, (size_t) (B - pn) * H * sizeof(ggml_bf16_t));
                    }
                    for (int i = 0; i < B; ++i) {
                        cloc_s[2 * i]     = i < pn ? ploc[(size_t) (2 * i)] : (PAGES - 1);
                        cloc_s[2 * i + 1] = i < pn ? ploc[(size_t) (2 * i + 1)] : ((s * B + i) % DF_PG);
                    }
                    fill_rope_f32_at(ppos.data(), pn, B, cos_c + (size_t) (s * B) * half,
                                     sin_c + (size_t) (s * B) * half);
                } else {
                    memset(craw_s, 0, (size_t) B * H * sizeof(ggml_bf16_t));
                    for (int i = 0; i < B; ++i) {
                        cloc_s[2 * i]     = PAGES - 1;
                        cloc_s[2 * i + 1] = (s * B + i) % DF_PG;
                    }
                }
                fill_rope_f32_at(r_pos, cnt, B, cos_n + (size_t) (s * B) * half, sin_n + (size_t) (s * B) * half);

                const int64_t hist_abs = (md.is_opt && pn > 0)
                    ? std::max<int64_t>(0, std::min<int64_t>(abs_len, (int64_t) ppos[0]))
                    : abs_len;
                int64_t hist_pages = 0, hist_len = 0;
                const int64_t pbase = slot_pbase(seq_id);
                if (hist_abs <= max_cells) {
                    hist_len   = hist_abs;
                    hist_pages = (hist_len + DF_PG - 1) / DF_PG;
                    for (int i = 0; i < hist_pages; ++i) {
                        idx[page_cursor++] = (int32_t) (pbase + i);
                    }
                } else {
                    const int64_t total_pages = (hist_abs + DF_PG - 1) / DF_PG;
                    const int64_t rem         = ((hist_abs - 1) % DF_PG) + 1;
                    const int64_t oldest_pg   = (total_pages - pps) % pps;
                    hist_pages                = pps;
                    hist_len                  = (pps - 1) * DF_PG + rem;
                    for (int i = 0; i < pps; ++i) {
                        idx[page_cursor++] = (int32_t) (pbase + (oldest_pg + i) % pps);
                    }
                }
                ip[s + 1] = page_cursor;
                vlen[s]   = (int32_t) hist_len;
                pn        = 0;
                pcmm      = false;
            }
            for (axera_cmm * b : { &md.NOISE_EMB, &md.CTX_RAW, &md.CTX_VALID, &md.CTX_LOC, &md.INDPTR, &md.INDICES,
                                   &md.VALID_KV, &md.COS_CTX, &md.SIN_CTX, &md.COS_NOISE, &md.SIN_NOISE }) {
                (*b)->flush();
            }
            {
                const char * tag = S == 8 ? "dflash: npu draft 8x8" : "dflash: npu draft 4x8";
                axera_timer tn(tag);
                md.call.k->run(md.call.in, md.call.out, tag);
            }
            const char * sel_tag = S == 8 ? "dflash2: fast selector 8x8 (cpu)" : "dflash2: fast selector 4x8 (cpu)";
            axera_timer   tsel(sel_tag);
            constexpr int TOP_K       = 16;
            const int     R           = sel_rank;
            const int     n_pos_per_slot = B - 1;
            const int     M              = n_active * n_pos_per_slot;
            const int     active_rows    = md.is_opt ? M : (n_active * B);
            if (md.is_opt) {
                md.SEL_HIDDEN_OUT->invalidate(md.SEL_HIDDEN_OUT->vir, (size_t) M * (size_t) R * sizeof(float));
            } else {
                md.HEAD_X->invalidate(md.HEAD_X->vir, (size_t) active_rows * (size_t) H * sizeof(ggml_bf16_t));
            }
            md.TOPK_VALS->invalidate(md.TOPK_VALS->vir, (size_t) active_rows * TOP_K * sizeof(float));
            md.TOPK_IDS->invalidate(md.TOPK_IDS->vir, (size_t) active_rows * TOP_K * sizeof(int32_t));
            const auto * all_hx = md.is_opt ? nullptr : (const ggml_bf16_t *) md.HEAD_X->vir;
            const auto * npu_tv = (const float *) md.TOPK_VALS->vir;
            const auto * npu_ti = (const int32_t *) md.TOPK_IDS->vir;

            auto read_cb_row = [&](const ggml_tensor * cb, int32_t tok, float * dst) {
                const void * src = (const char *) cb->data + (size_t) tok * cb->nb[1];
                if (cb->type == GGML_TYPE_BF16) {
                    ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, R);
                } else if (cb->type == GGML_TYPE_F32) {
                    memcpy(dst, src, (size_t) R * sizeof(float));
                } else {
                    ggml_get_type_traits(cb->type)->to_float(src, dst, R);
                }
            };
            for (int s = 0; s < n_active; ++s) {
                memset((char *) lattice->data + (size_t) runs[ri0 + (size_t) s].beg * lattice->nb[1], 0,
                       (size_t) H * sizeof(float));
            }
            std::vector<float> hx_all, grv_all;
            const float * grv_base = md.is_opt ? (const float *) md.SEL_HIDDEN_OUT->vir : nullptr;
            if (!grv_base) {
                hx_all.resize((size_t) M * (size_t) H);
                grv_all.resize((size_t) M * (size_t) R);
                axera_host_pool().run(M, [&](int64_t gi) {
                    const int s  = (int) (gi / n_pos_per_slot);
                    const int r  = (int) (gi % n_pos_per_slot) + 1;
                    const int gr = s * B + r;
                    ggml_bf16_to_fp32_row(all_hx + (size_t) gr * (size_t) H, hx_all.data() + (size_t) gi * (size_t) H, H);
                });
                project_sel_hidden_batch(M, hx_all.data(), grv_all.data());
                grv_base = grv_all.data();
            }
            axera_host_pool().run(M, [&](int64_t gi) {
                const int       s      = (int) (gi / n_pos_per_slot);
                const int       r      = (int) (gi % n_pos_per_slot) + 1;
                const auto &    run    = runs[ri0 + (size_t) s];
                const int       row_i  = md.is_opt ? (int) gi : (s * B + r);
                const int       prev_i = md.is_opt ? (int) (gi - 1) : (s * B + r - 1);
                float *         dst    = (float *) ((char *) lattice->data + (size_t) (run.beg + r) * lattice->nb[1]);
                const float *   ur     = npu_tv + (size_t) row_i * TOP_K;
                const int32_t * cr     = npu_ti + (size_t) row_i * TOP_K;
                const float *   grv    = grv_base + (size_t) gi * (size_t) R;

                thread_local std::vector<float> next_e, cond;
                next_e.resize((size_t) TOP_K * (size_t) R);
                cond.resize((size_t) R);

                for (int k = 0; k < TOP_K; ++k) {
                    dst[k] = (float) cr[k];
                    read_cb_row(sel_next_t, cr[k], next_e.data() + (size_t) k * (size_t) R);
                }
                const bool prev_fixed = (r == 1) || (ids[run.beg + r - 1] != ids[run.beg + B - 1]);
                const int  n_pred     = prev_fixed ? 1 : TOP_K;
                for (int p = 0; p < n_pred; ++p) {
                    const int32_t pid = prev_fixed ? ids[run.beg + r - 1] : npu_ti[(size_t) prev_i * TOP_K + p];
                    read_cb_row(sel_prev_t, pid, cond.data());
                    for (int d = 0; d < R; ++d) {
                        cond[(size_t) d] *= grv[d];
                    }
                    float * sc_row = dst + TOP_K + (size_t) p * TOP_K;
                    for (int k = 0; k < TOP_K; ++k) {
                        sc_row[k] = dot_f32_neon(cond.data(), next_e.data() + (size_t) k * (size_t) R, R) + ur[k];
                    }
                }
                if (n_pred == 1) {
                    for (int p = 1; p < TOP_K; ++p) {
                        memcpy(dst + TOP_K + (size_t) p * TOP_K, dst + TOP_K, (size_t) TOP_K * sizeof(float));
                    }
                }
                memset(dst + TOP_K + TOP_K * TOP_K, 0, (size_t) (H - TOP_K - TOP_K * TOP_K) * sizeof(float));
            });
        };

        size_t ri = 0;
        if (fast_dflash2) {
            auto group_ready = [&](size_t idx0, int n) {
                if (idx0 + (size_t) n > runs.size()) {
                    return false;
                }
                for (int s = 0; s < n; ++s) {
                    if (runs[idx0 + (size_t) s].cnt != B) {
                        return false;
                    }
                }
                return true;
            };
            while (ri < runs.size()) {
                const int rem = (int) (runs.size() - ri);
                if (draft8.S == 8 && rem >= 5 && group_ready(ri, std::min(rem, 8))) {
                    const int take = std::min(rem, 8);
                    run_multi_draft(draft8, ri, take);
                    ri += (size_t) take;
                } else if (draft4.S == 4 && rem >= 2 && group_ready(ri, std::min(rem, 4))) {
                    const int take = std::min(rem, 4);
                    run_multi_draft(draft4, ri, take);
                    ri += (size_t) take;
                } else {
                    break;
                }
            }
        }
        for (; ri < runs.size(); ++ri) {
            const auto & run = runs[ri];
            const int32_t seq_id  = run.seq_id;
            const int     beg     = run.beg;
            const int     cnt     = run.cnt;
            const int32_t * r_ids = ids + beg;
            const int32_t * r_pos = noise_pos + beg;

            static const bool fast_cpu = [] {
                const char * e = std::getenv("GGML_AXERA_DFLASH_FAST_CPU");
                return !e || std::atoi(e) != 0;
            }();
            const size_t row_bytes = (size_t) H * sizeof(ggml_bf16_t);
            const bool cache_hit = fast_cpu && cached_tok_embd == tok_embd->data &&
                                   cached_noise_cnt == cnt && (int) cached_noise_ids.size() == B;
            if (!cache_hit) {
                memset(NOISE_EMB->vir, 0, NOISE_EMB->size);
                cached_noise_ids.assign((size_t) B, -1);
                cached_noise_cnt = cnt;
                cached_tok_embd  = tok_embd->data;
            }
            if ((int) scratch_emb_tmp.size() < H) {
                scratch_emb_tmp.resize((size_t) H);
            }
            int dirty_lo = cnt;
            int dirty_hi = -1;
            for (int r = 0; r < cnt; ++r) {
                const int32_t id = r_ids[r];
                if (cache_hit && cached_noise_ids[(size_t) r] == id) {
                    continue;
                }
                const void *  src = (const char *) tok_embd->data + (size_t) id * tok_embd->nb[1];
                ggml_bf16_t * dst = (ggml_bf16_t *) NOISE_EMB->vir + (size_t) r * H;
                if (tok_embd->type == GGML_TYPE_BF16) {
                    memcpy(dst, src, row_bytes);
                } else if (tok_embd->type == GGML_TYPE_F32) {
                    ggml_fp32_to_bf16_row((const float *) src, dst, H);
                } else {
                    traits->to_float(src, scratch_emb_tmp.data(), H);
                    ggml_fp32_to_bf16_row(scratch_emb_tmp.data(), dst, H);
                }
                cached_noise_ids[(size_t) r] = id;
                if (r < dirty_lo) dirty_lo = r;
                if (r > dirty_hi) dirty_hi = r;
            }
            if (!cache_hit) {
                NOISE_EMB->flush();
            } else if (dirty_hi >= dirty_lo) {
                NOISE_EMB->flush((char *) NOISE_EMB->vir + (size_t) dirty_lo * row_bytes,
                                 (size_t) (dirty_hi - dirty_lo + 1) * row_bytes);
            }

            auto & pn   = s_pend_n(seq_id);
            auto & pcmm = s_pend_cmm(seq_id);
            auto & praw = s_pend_raw(seq_id);
            auto & ppos = s_pend_pos(seq_id);
            auto & ploc = s_pend_loc(seq_id);
            const int64_t pps       = slot_pages();
            const int64_t pbase     = slot_pbase(seq_id);
            const int64_t max_cells = pps * DF_PG;
            auto &        kvl       = s_kv_len(seq_id);
            int64_t       abs_len   = std::max<int64_t>(0, std::min<int64_t>(kvl, (int64_t) r_pos[0]));
            kvl                     = abs_len;
            if (pn > 0) {
                int keep = 0;
                while (keep < pn && (int64_t) ppos[(size_t) keep] < abs_len) {
                    ++keep;
                }
                pn = keep;
                if (pn == 0) {
                    pcmm = false;
                }
            }
            *(int32_t *) CTX_VALID->vir = pn;
            auto * cloc = (int32_t *) CTX_LOC->vir;
            if (pn > 0) {
                if (!pcmm) {
                    memset(CTX_RAW->vir, 0, CTX_RAW->size);
                    memcpy(CTX_RAW->vir, praw.data(), (size_t) pn * H * sizeof(ggml_bf16_t));
                    CTX_RAW->flush();
                }
                for (int i = 0; i < B; ++i) {
                    if (i < pn) {
                        cloc[2 * i]     = ploc[2 * i];
                        cloc[2 * i + 1] = ploc[2 * i + 1];
                    } else if (draft_is_opt) {
                        cloc[2 * i]     = PAGES - 1;
                        cloc[2 * i + 1] = i % DF_PG;
                    } else {
                        cloc[2 * i]     = ploc[2 * (pn - 1)];
                        cloc[2 * i + 1] = ploc[2 * (pn - 1) + 1];
                    }
                }
                fill_rope_f32(ppos.data(), pn, B, COS_CTX, SIN_CTX);
            } else if (draft_is_opt) {
                for (int i = 0; i < B; ++i) {
                    cloc[2 * i]     = PAGES - 1;
                    cloc[2 * i + 1] = i % DF_PG;
                }
            } else {
                memset(cloc, 0, CTX_LOC->size);
            }
            CTX_VALID->flush();
            CTX_LOC->flush();

            fill_rope_f32(r_pos, cnt, B, COS_NOISE, SIN_NOISE);

            const int64_t hist_abs  = (draft_is_opt && pn > 0)
                ? std::max<int64_t>(0, std::min<int64_t>(abs_len, (int64_t) ppos[0]))
                : abs_len;
            int64_t hist_pages = 0;
            int64_t hist_len   = 0;
            auto *  idx_ptr    = (int32_t *) INDICES->vir;
            if (hist_abs <= max_cells) {
                hist_len   = hist_abs;
                hist_pages = (hist_len + DF_PG - 1) / DF_PG;
                for (int i = 0; i < hist_pages; ++i) {
                    idx_ptr[i] = (int32_t) (pbase + i);
                }
            } else {
                const int64_t total_pages = (hist_abs + DF_PG - 1) / DF_PG;
                const int64_t rem         = ((hist_abs - 1) % DF_PG) + 1;
                const int64_t oldest_pg   = (total_pages - pps) % pps;
                hist_pages                = pps;
                hist_len                  = (pps - 1) * DF_PG + rem;
                for (int i = 0; i < pps; ++i) {
                    idx_ptr[i] = (int32_t) (pbase + (oldest_pg + i) % pps);
                }
            }
            ((int32_t *) INDPTR->vir)[0] = 0;
            ((int32_t *) INDPTR->vir)[1] = (int32_t) hist_pages;
            *(int32_t *) VALID_KV->vir   = (int32_t) hist_len;
            if (fast_cpu) {
                const size_t idx_bytes = std::min<size_t>(
                    INDICES->size, std::max<size_t>(64, (size_t) hist_pages * sizeof(int32_t)));
                INDICES->flush(INDICES->vir, idx_bytes);
            } else {
                INDICES->flush();
            }
            INDPTR->flush();
            VALID_KV->flush();

            {
                axera_timer tn("dflash: npu draft");
                draft_call.k->run(draft_call.in, draft_call.out, "dflash draft");
            }
            pn   = 0;
            pcmm = false;

            if (runs.size() == 1 && dflash_bridge_greedy_draft() && cnt > 1) {
                const int id_n = draft_is_opt ? (cnt - 1) : cnt;
                DRAFT_IDS->invalidate(DRAFT_IDS->vir, (size_t) id_n * sizeof(int32_t));
                const auto *         raw_ids = (const int32_t *) DRAFT_IDS->vir;
                const int64_t        V_out   = logits->ne[0];
                std::vector<int32_t> out_ids((size_t) (cnt - 1));
                const int64_t *      map_ids = (d2t_t && V_KERN < V_out) ? (const int64_t *) d2t_t->data : nullptr;
                for (int r = 1; r < cnt; ++r) {
                    int32_t tid = raw_ids[draft_is_opt ? (r - 1) : r];
                    if (map_ids && tid >= 0 && tid < V_KERN) {
                        tid = (int32_t) map_ids[tid];
                    }
                    out_ids[(size_t) (r - 1)] = tid;
                }
                dflash_bridge_publish_draft_ids(out_ids.data(), cnt - 1);
                return GGML_STATUS_SUCCESS;
            }

            if (fast_dflash2 && cnt > 1) {
                axera_timer   tsel("dflash2: fast selector (cpu)");
                constexpr int TOP_K = 16;
                const int     R     = sel_rank;
                const int     n_pos = cnt - 1;
                const bool use_npu_topk = has_draft_topk && (TOPK_K == TOP_K);
                if (draft_is_opt) {
                    SEL_HIDDEN_OUT->invalidate(SEL_HIDDEN_OUT->vir, (size_t) n_pos * (size_t) R * sizeof(float));
                    DRAFT_TOPK_VALS->invalidate(DRAFT_TOPK_VALS->vir, (size_t) n_pos * TOP_K * sizeof(float));
                    DRAFT_TOPK_IDS->invalidate(DRAFT_TOPK_IDS->vir, (size_t) n_pos * TOP_K * sizeof(int32_t));
                } else {
                    HEAD_X->invalidate((char *) HEAD_X->vir + (size_t) H * sizeof(ggml_bf16_t),
                                       (size_t) n_pos * (size_t) H * sizeof(ggml_bf16_t));
                    if (use_npu_topk) {
                        DRAFT_TOPK_VALS->invalidate(DRAFT_TOPK_VALS->vir, (size_t) cnt * TOP_K * sizeof(float));
                        DRAFT_TOPK_IDS->invalidate(DRAFT_TOPK_IDS->vir, (size_t) cnt * TOP_K * sizeof(int32_t));
                    } else {
                        const size_t row_b = (size_t) V_KERN * sizeof(float);
                        DRAFT_LOGITS->invalidate((char *) DRAFT_LOGITS->vir + row_b, (size_t) n_pos * row_b);
                    }
                }
                const float *       all_logits = has_draft_logits ? (const float *) DRAFT_LOGITS->vir : nullptr;
                const float *       npu_tv     = use_npu_topk ? (const float *) DRAFT_TOPK_VALS->vir : nullptr;
                const int32_t *     npu_ti     = use_npu_topk ? (const int32_t *) DRAFT_TOPK_IDS->vir : nullptr;
                const ggml_bf16_t * all_hx     = draft_is_opt ? nullptr : (const ggml_bf16_t *) HEAD_X->vir;

                auto dot_f32 = [](const float * a, const float * b, int n) -> float {
#if defined(__ARM_NEON)
                    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
                    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
                    int i = 0;
                    for (; i + 16 <= n; i += 16) {
                        s0 = vfmaq_f32(s0, vld1q_f32(a + i),      vld1q_f32(b + i));
                        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
                        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
                        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
                    }
                    float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
                    float acc = vaddvq_f32(s);
                    for (; i < n; ++i) acc += a[i] * b[i];
                    return acc;
#else
                    float acc = 0.0f;
                    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
                    return acc;
#endif
                };
                auto read_cb_row = [&](const ggml_tensor * cb, int32_t tok, float * dst) {
                    const void * src = (const char *) cb->data + (size_t) tok * cb->nb[1];
                    if (cb->type == GGML_TYPE_BF16) {
                        ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, dst, R);
                    } else if (cb->type == GGML_TYPE_F32) {
                        memcpy(dst, src, (size_t) R * sizeof(float));
                    } else {
                        ggml_get_type_traits(cb->type)->to_float(src, dst, R);
                    }
                };
                std::vector<int32_t> cand_buf;
                std::vector<float>   unary_buf;
                const int32_t *      cand_ptr  = npu_ti;
                const float *        unary_ptr = npu_tv;
                if (!use_npu_topk) {
                    cand_buf.assign((size_t) cnt * TOP_K, 0);
                    unary_buf.assign((size_t) cnt * TOP_K, -1e30f);
                    axera_host_pool().run(n_pos, [&](int64_t pi) {
                        const int     r  = (int) pi + 1;
                        const float * lg = all_logits + (size_t) r * (size_t) V_KERN;
                        float         tv[TOP_K];
                        int32_t       ti[TOP_K];
                        for (int k = 0; k < TOP_K; ++k) {
                            tv[k] = -std::numeric_limits<float>::infinity();
                            ti[k] = 0;
                        }
                        float min_v = -std::numeric_limits<float>::infinity();
                        int   min_k = 0;
                        for (int j = 0; j < V_KERN; ++j) {
                            const float v = lg[j];
                            if (v > min_v) {
                                tv[min_k] = v;
                                ti[min_k] = j;
                                min_v     = tv[0];
                                min_k     = 0;
                                for (int k = 1; k < TOP_K; ++k) {
                                    if (tv[k] < min_v) {
                                        min_v = tv[k];
                                        min_k = k;
                                    }
                                }
                            }
                        }
                        for (int a = 0; a < TOP_K; ++a) {
                            int best = a;
                            for (int b = a + 1; b < TOP_K; ++b) {
                                if (tv[b] > tv[best] || (tv[b] == tv[best] && ti[b] < ti[best])) {
                                    best = b;
                                }
                            }
                            if (best != a) {
                                std::swap(tv[a], tv[best]);
                                std::swap(ti[a], ti[best]);
                            }
                            cand_buf[(size_t) r * TOP_K + a]  = ti[a];
                            unary_buf[(size_t) r * TOP_K + a] = tv[a];
                        }
                    });
                    cand_ptr  = cand_buf.data();
                    unary_ptr = unary_buf.data();
                }
                memset((char *) lattice->data + (size_t) beg * lattice->nb[1], 0, (size_t) H * sizeof(float));
                static const bool fast_sel_n1 = []() {
                    const char * e = std::getenv("LLAMA_DFLASH_FAST_SEL_N1");
                    return !e || std::atoi(e) != 0;
                }();
                const float * grv_n1_base = draft_is_opt ? (const float *) SEL_HIDDEN_OUT->vir : nullptr;
                if (!grv_n1_base && fast_sel_n1) {
                    scratch_hx_all.resize((size_t) n_pos * (size_t) H);
                    scratch_grv_all.resize((size_t) n_pos * (size_t) R);
                    for (int pi = 0; pi < n_pos; ++pi) {
                        ggml_bf16_to_fp32_row(all_hx + (size_t) (pi + 1) * (size_t) H,
                                              scratch_hx_all.data() + (size_t) pi * (size_t) H, H);
                    }
                    project_sel_hidden_batch(n_pos, scratch_hx_all.data(), scratch_grv_all.data());
                    grv_n1_base = scratch_grv_all.data();
                }
                auto dot4_f32 = [&](const float * a, const float * b0, const float * b1,
                                    const float * b2, const float * b3, int n, float * out4) {
#if defined(__ARM_NEON)
                    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
                    float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
                    float32x4_t a20 = a00, a21 = a00, a22 = a00, a23 = a00;
                    float32x4_t a30 = a00, a31 = a00, a32 = a00, a33 = a00;
                    int i = 0;
                    for (; i + 16 <= n; i += 16) {
                        const float32x4_t x0 = vld1q_f32(a + i);
                        const float32x4_t x1 = vld1q_f32(a + i + 4);
                        const float32x4_t x2 = vld1q_f32(a + i + 8);
                        const float32x4_t x3 = vld1q_f32(a + i + 12);
                        a00 = vfmaq_f32(a00, x0, vld1q_f32(b0 + i));
                        a01 = vfmaq_f32(a01, x1, vld1q_f32(b0 + i + 4));
                        a02 = vfmaq_f32(a02, x2, vld1q_f32(b0 + i + 8));
                        a03 = vfmaq_f32(a03, x3, vld1q_f32(b0 + i + 12));
                        a10 = vfmaq_f32(a10, x0, vld1q_f32(b1 + i));
                        a11 = vfmaq_f32(a11, x1, vld1q_f32(b1 + i + 4));
                        a12 = vfmaq_f32(a12, x2, vld1q_f32(b1 + i + 8));
                        a13 = vfmaq_f32(a13, x3, vld1q_f32(b1 + i + 12));
                        a20 = vfmaq_f32(a20, x0, vld1q_f32(b2 + i));
                        a21 = vfmaq_f32(a21, x1, vld1q_f32(b2 + i + 4));
                        a22 = vfmaq_f32(a22, x2, vld1q_f32(b2 + i + 8));
                        a23 = vfmaq_f32(a23, x3, vld1q_f32(b2 + i + 12));
                        a30 = vfmaq_f32(a30, x0, vld1q_f32(b3 + i));
                        a31 = vfmaq_f32(a31, x1, vld1q_f32(b3 + i + 4));
                        a32 = vfmaq_f32(a32, x2, vld1q_f32(b3 + i + 8));
                        a33 = vfmaq_f32(a33, x3, vld1q_f32(b3 + i + 12));
                    }
                    float r0 = vaddvq_f32(vaddq_f32(vaddq_f32(a00, a01), vaddq_f32(a02, a03)));
                    float r1 = vaddvq_f32(vaddq_f32(vaddq_f32(a10, a11), vaddq_f32(a12, a13)));
                    float r2 = vaddvq_f32(vaddq_f32(vaddq_f32(a20, a21), vaddq_f32(a22, a23)));
                    float r3 = vaddvq_f32(vaddq_f32(vaddq_f32(a30, a31), vaddq_f32(a32, a33)));
                    for (; i < n; ++i) {
                        const float x = a[i];
                        r0 += x * b0[i];
                        r1 += x * b1[i];
                        r2 += x * b2[i];
                        r3 += x * b3[i];
                    }
                    out4[0] = r0;
                    out4[1] = r1;
                    out4[2] = r2;
                    out4[3] = r3;
#else
                    out4[0] = dot_f32(a, b0, n);
                    out4[1] = dot_f32(a, b1, n);
                    out4[2] = dot_f32(a, b2, n);
                    out4[3] = dot_f32(a, b3, n);
#endif
                };
                if (draft_is_opt || (fast_cpu && fast_sel_n1)) {
                    axera_host_pool().run(n_pos, [&](int64_t pi) {
                        const int       r      = (int) pi + 1;
                        const int       row_i  = draft_is_opt ? (int) pi : r;
                        const int       prev_i = draft_is_opt ? (int) (pi - 1) : (r - 1);
                        float *         dst    = (float *) ((char *) lattice->data + (size_t) (beg + r) * lattice->nb[1]);
                        const float *   ur     = unary_ptr + (size_t) row_i * TOP_K;
                        const int32_t * cr     = cand_ptr + (size_t) row_i * TOP_K;
                        const float *   gr     = grv_n1_base + (size_t) pi * (size_t) R;
                        thread_local std::vector<float> next_e, cond;
                        next_e.resize((size_t) TOP_K * (size_t) R);
                        cond.resize((size_t) R);
                        for (int s = 0; s < TOP_K; ++s) {
                            dst[s] = (float) cr[s];
                            read_cb_row(sel_next_t, cr[s], next_e.data() + (size_t) s * (size_t) R);
                        }
                        const bool prev_fixed = (r == 1) || (r_ids[r - 1] != r_ids[cnt - 1]);
                        const int  n_pred     = prev_fixed ? 1 : TOP_K;
                        for (int p = 0; p < n_pred; ++p) {
                            const int32_t pid = prev_fixed ? r_ids[r - 1] : cand_ptr[(size_t) prev_i * TOP_K + p];
                            read_cb_row(sel_prev_t, pid, cond.data());
                            int d = 0;
#if defined(__ARM_NEON)
                            for (; d + 4 <= R; d += 4) {
                                vst1q_f32(cond.data() + d, vmulq_f32(vld1q_f32(cond.data() + d), vld1q_f32(gr + d)));
                            }
#endif
                            for (; d < R; ++d) {
                                cond[(size_t) d] *= gr[(size_t) d];
                            }
                            float * sc_row = dst + TOP_K + (size_t) p * TOP_K;
                            for (int s = 0; s < TOP_K; s += 4) {
                                float d4[4];
                                dot4_f32(cond.data(),
                                         next_e.data() + (size_t) (s + 0) * (size_t) R,
                                         next_e.data() + (size_t) (s + 1) * (size_t) R,
                                         next_e.data() + (size_t) (s + 2) * (size_t) R,
                                         next_e.data() + (size_t) (s + 3) * (size_t) R,
                                         R, d4);
                                sc_row[s + 0] = d4[0] + ur[s + 0];
                                sc_row[s + 1] = d4[1] + ur[s + 1];
                                sc_row[s + 2] = d4[2] + ur[s + 2];
                                sc_row[s + 3] = d4[3] + ur[s + 3];
                            }
                        }
                        if (n_pred == 1) {
                            for (int p = 1; p < TOP_K; ++p) {
                                memcpy(dst + TOP_K + (size_t) p * TOP_K, dst + TOP_K, (size_t) TOP_K * sizeof(float));
                            }
                        }
                        memset(dst + TOP_K + TOP_K * TOP_K, 0, (size_t) (H - TOP_K - TOP_K * TOP_K) * sizeof(float));
                    });
                } else {
                    axera_host_pool().run(n_pos, [&](int64_t pi) {
                        const int       r   = (int) pi + 1;
                        float *         dst = (float *) ((char *) lattice->data + (size_t) (beg + r) * lattice->nb[1]);
                        const float *   ur  = unary_ptr + (size_t) r * TOP_K;
                        const int32_t * cr  = cand_ptr + (size_t) r * TOP_K;

                        thread_local std::vector<float> hx, gr_buf, next_e, cond;
                        next_e.resize((size_t) TOP_K * (size_t) R);
                        cond.resize((size_t) R);
                        const float * gr = nullptr;
                        if (fast_sel_n1) {
                            gr = scratch_grv_all.data() + (size_t) pi * (size_t) R;
                        } else {
                            hx.resize((size_t) H);
                            gr_buf.resize((size_t) R);
                            ggml_bf16_to_fp32_row(all_hx + (size_t) r * (size_t) H, hx.data(), H);
                            for (int d = 0; d < R; ++d) {
                                gr_buf[(size_t) d] = dot_f32(sel_hidden_f32.data() + (size_t) d * (size_t) H, hx.data(), H);
                            }
                            gr = gr_buf.data();
                        }
                        for (int s = 0; s < TOP_K; ++s) {
                            dst[s] = (float) cr[s];
                            read_cb_row(sel_next_t, cr[s], next_e.data() + (size_t) s * (size_t) R);
                        }
                        const bool prev_fixed = (r == 1) || (r_ids[r - 1] != r_ids[cnt - 1]);
                        const int  n_pred     = prev_fixed ? 1 : TOP_K;
                        for (int p = 0; p < n_pred; ++p) {
                            const int32_t pid = prev_fixed ? r_ids[r - 1] : cand_ptr[(size_t) (r - 1) * TOP_K + p];
                            read_cb_row(sel_prev_t, pid, cond.data());
                            for (int d = 0; d < R; ++d) {
                                cond[(size_t) d] *= gr[(size_t) d];
                            }
                            float * sc_row = dst + TOP_K + (size_t) p * TOP_K;
                            for (int s = 0; s < TOP_K; ++s) {
                                sc_row[s] = dot_f32(cond.data(), next_e.data() + (size_t) s * (size_t) R, R) + ur[s];
                            }
                        }
                        if (n_pred == 1) {
                            for (int p = 1; p < TOP_K; ++p) {
                                memcpy(dst + TOP_K + (size_t) p * TOP_K, dst + TOP_K, (size_t) TOP_K * sizeof(float));
                            }
                        }
                        memset(dst + TOP_K + TOP_K * TOP_K, 0, (size_t) (H - TOP_K - TOP_K * TOP_K) * sizeof(float));
                    });
                }
                continue;
            }

            if (need_norm_out) {
                HEAD_X->invalidate(HEAD_X->vir, (size_t) cnt * H * sizeof(ggml_bf16_t));
                for (int r = 0; r < cnt; ++r) {
                    ggml_bf16_to_fp32_row((const ggml_bf16_t *) HEAD_X->vir + (size_t) r * H,
                                          (float *) ((char *) norm_out->data + (size_t) (beg + r) * norm_out->nb[1]), H);
                }
            }

            const int64_t V_out = logits->ne[0];
            GGML_ASSERT(logits->type == GGML_TYPE_F32 && logits->ne[1] == n_tok);
            DRAFT_LOGITS->invalidate(DRAFT_LOGITS->vir, (size_t) cnt * (size_t) V_KERN * sizeof(float));
            const float * src_logits = (const float *) DRAFT_LOGITS->vir;
            if (V_out == V_KERN && !d2t_t) {
                axera_host_pool().run(cnt, [&](int64_t r) {
                    memcpy((char *) logits->data + (size_t) (beg + r) * logits->nb[1],
                           src_logits + (size_t) r * (size_t) V_KERN, (size_t) V_KERN * sizeof(float));
                });
            } else {
                const int64_t * map_ids = (const int64_t *) d2t_t->data;
                const float     neg_inf = -std::numeric_limits<float>::infinity();
                axera_host_pool().run(cnt, [&](int64_t r) {
                    float *       dst = (float *) ((char *) logits->data + (size_t) (beg + r) * logits->nb[1]);
                    const float * src = src_logits + (size_t) r * (size_t) V_KERN;
                    std::fill(dst, dst + V_out, neg_inf);
                    for (int64_t j = 0; j < V_KERN; ++j) {
                        const int64_t tid = map_ids[j];
                        if (tid >= 0 && tid < V_out) {
                            dst[tid] = src[j];
                        }
                    }
                });
            }
        }

        if (fast_dflash2) {
            if (ggml_backend_buffer_is_axera(lattice->buffer)) {
                ((ggml_backend_axera_buffer_context *) lattice->buffer->context)->flush(
                    lattice->data, ggml_nbytes(lattice));
            }
            return GGML_STATUS_SUCCESS;
        }
        if (need_norm_out && ggml_backend_buffer_is_axera(norm_out->buffer)) {
            ((ggml_backend_axera_buffer_context *) norm_out->buffer->context)->flush(
                norm_out->data, ggml_nbytes(norm_out));
        }
        if (ggml_backend_buffer_is_axera(logits->buffer)) {
            ((ggml_backend_axera_buffer_context *) logits->buffer->context)->flush(logits->data, ggml_nbytes(logits));
        }
        int logits_idx = -1;
        for (int i = 0; i < g->n_nodes; ++i) {
            if (g->nodes[i] == logits) {
                logits_idx = i;
                break;
            }
        }
        if (logits_idx >= 0 && logits_idx + 1 < g->n_nodes) {
            cpu_compute(g, g->nodes + logits_idx + 1, g->n_nodes - logits_idx - 1, "dflash post (cpu)");
        }
        return GGML_STATUS_SUCCESS;
    }

    ggml_status compute(ggml_cgraph * g) override {
        const auto & t = names.of(g);
        if (ggml_tensor * inp_target = names.find("inp_target_features")) {
            return compute_ctx_inject(g, t, inp_target);
        }
        if (ggml_tensor * inp_noise = names.find("inp_noise_embd")) {
            return compute_draft(g, t, inp_noise);
        }
        GGML_LOG_ERROR("axera dflash: unrecognized graph of %d nodes\n", g->n_nodes);
        return GGML_STATUS_FAILED;
    }

    static constexpr char     DF_STATE_MAGIC[] = "AXDF01";
    static constexpr size_t   DF_MAGIC_LEN     = 6;
    static constexpr uint32_t DF_STATE_VERSION = 1;

    struct df_state_header {
        char     magic[8];
        uint32_t version;
        int32_t  L;
        int32_t  H;
        int32_t  B;
        int32_t  PAGES;
        int32_t  n_pages;
        int32_t  pending_n;
        int64_t  kv_valid_len;
        uint64_t page_b;
        uint64_t kv_bytes;
    };

    struct df_state_layout {
        bool    valid              = false;
        int64_t n_pages            = 0;
        int     n_pending          = 0;
        size_t  layer_stride_bytes = 0;
        size_t  page_bytes         = 0;
        size_t  kv_bytes           = 0;
        size_t  total_bytes        = 0;
    };

    bool state_supported(uint32_t flags) const {
        return !(flags & state_flags_partial_only) && axera_n_seq_max() <= 1 &&
               KV_POOL && L > 0 && H > 0 && B > 0 && PAGES > 0;
    }

    df_state_layout compute_state_layout(uint32_t flags) const {
        df_state_layout lo{};
        if (!state_supported(flags)) {
            return lo;
        }
        const int64_t max_pages   = slot_pages();
        const int64_t used_pages  = (kv_valid_len + DF_PG - 1) / DF_PG;
        lo.n_pages                = kv_valid_len > 0 ? std::min<int64_t>(max_pages, used_pages) : 0;
        lo.layer_stride_bytes     = KV_POOL->size / (size_t) L;
        lo.page_bytes             = lo.layer_stride_bytes / (size_t) PAGES;
        lo.kv_bytes               = (size_t) L * (size_t) lo.n_pages * lo.page_bytes;
        lo.n_pending              = std::max(0, std::min(pending_n, B));
        const size_t pend_bytes   = (size_t) lo.n_pending * ((size_t) H * sizeof(ggml_bf16_t) + 3 * sizeof(int32_t));
        lo.total_bytes            = sizeof(df_state_header) + pend_bytes + lo.kv_bytes;
        lo.valid                  = true;
        return lo;
    }

    void memory_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) override {
        if (p1 < 0) {
            bridge_seq_rm(seq_id, p0 < 0 ? 0 : p0);
        }
    }

    void state_commit(int64_t n_cells) override {
        state_seq_commit(0, n_cells);
    }

    void state_seq_commit(int32_t seq_id, int64_t n_cells) override {
        if (n_cells >= 0) {
            bridge_seq_rm(seq_id < 0 ? 0 : seq_id, (int32_t) n_cells);
        }
    }

    size_t state_size(uint32_t flags) const override {
        const df_state_layout lo = compute_state_layout(flags);
        return lo.valid ? lo.total_bytes : 0;
    }

    size_t state_write(void * dst, size_t size_bytes, uint32_t flags) override {
        const df_state_layout lo = compute_state_layout(flags);
        if (!lo.valid || size_bytes < lo.total_bytes) {
            return 0;
        }
        df_state_header h{};
        memcpy(h.magic, DF_STATE_MAGIC, DF_MAGIC_LEN);
        h.version      = DF_STATE_VERSION;
        h.L            = L;
        h.H            = H;
        h.B            = B;
        h.PAGES        = PAGES;
        h.n_pages      = (int32_t) lo.n_pages;
        h.pending_n    = lo.n_pending;
        h.kv_valid_len = kv_valid_len;
        h.page_b       = (uint64_t) lo.page_bytes;
        h.kv_bytes     = (uint64_t) lo.kv_bytes;

        char * p = (char *) dst;
        memcpy(p, &h, sizeof(h));
        p += sizeof(h);
        if (lo.n_pending > 0) {
            const size_t raw_bytes = (size_t) lo.n_pending * (size_t) H * sizeof(ggml_bf16_t);
            const size_t pos_bytes = (size_t) lo.n_pending * sizeof(int32_t);
            const size_t loc_bytes = (size_t) lo.n_pending * 2 * sizeof(int32_t);
            if (pending_in_cmm && CTX_RAW) {
                CTX_RAW->invalidate(CTX_RAW->vir, raw_bytes);
                memcpy(p, CTX_RAW->vir, raw_bytes);
            } else {
                memcpy(p, pending_raw.data(), raw_bytes);
            }
            p += raw_bytes;
            memcpy(p, pending_pos.data(), pos_bytes);
            p += pos_bytes;
            memcpy(p, pending_loc.data(), loc_bytes);
            p += loc_bytes;
        }
        if (lo.n_pages > 0) {
            const size_t layer_copy_bytes = (size_t) lo.n_pages * lo.page_bytes;
            for (int li = 0; li < L; ++li) {
                char * layer_src = (char *) KV_POOL->vir + (size_t) li * lo.layer_stride_bytes;
                KV_POOL->invalidate(layer_src, layer_copy_bytes);
                memcpy(p, layer_src, layer_copy_bytes);
                p += layer_copy_bytes;
            }
        }
        return (size_t) (p - (char *) dst);
    }

    size_t state_read(const void * src, size_t size_bytes, uint32_t flags) override {
        if (!state_supported(flags) || size_bytes < sizeof(df_state_header)) {
            return 0;
        }
        df_state_header h{};
        memcpy(&h, src, sizeof(h));
        const size_t  layer_stride_bytes = KV_POOL->size / (size_t) L;
        const size_t  page_bytes         = layer_stride_bytes / (size_t) PAGES;
        const int64_t max_pages          = slot_pages();
        if (memcmp(h.magic, DF_STATE_MAGIC, DF_MAGIC_LEN) != 0 || h.version != DF_STATE_VERSION ||
            h.L != L || h.H != H || h.B != B || h.PAGES != PAGES || h.page_b != (uint64_t) page_bytes ||
            h.n_pages < 0 || (int64_t) h.n_pages > max_pages || h.pending_n < 0 || h.pending_n > B ||
            h.kv_valid_len < 0 || h.kv_bytes != (uint64_t) L * (uint64_t) h.n_pages * h.page_b) {
            return 0;
        }
        const size_t raw_bytes  = (size_t) h.pending_n * (size_t) H * sizeof(ggml_bf16_t);
        const size_t pos_bytes  = (size_t) h.pending_n * sizeof(int32_t);
        const size_t loc_bytes  = (size_t) h.pending_n * 2 * sizeof(int32_t);
        const size_t need_bytes = sizeof(h) + raw_bytes + pos_bytes + loc_bytes + (size_t) h.kv_bytes;
        if (size_bytes < need_bytes) {
            return 0;
        }
        if ((int) pending_raw.size() < B * H) {
            pending_raw.resize((size_t) B * H);
        }
        if ((int) pending_pos.size() < B) {
            pending_pos.resize((size_t) B, 0);
        }
        if ((int) pending_loc.size() < B * 2) {
            pending_loc.resize((size_t) B * 2, 0);
        }
        const char * p = (const char *) src + sizeof(h);
        if (h.pending_n > 0) {
            memcpy(pending_raw.data(), p, raw_bytes);
            p += raw_bytes;
            memcpy(pending_pos.data(), p, pos_bytes);
            p += pos_bytes;
            memcpy(pending_loc.data(), p, loc_bytes);
            p += loc_bytes;
        }
        if (h.n_pages > 0) {
            const size_t layer_copy_bytes = (size_t) h.n_pages * page_bytes;
            for (int li = 0; li < L; ++li) {
                char * layer_dst = (char *) KV_POOL->vir + (size_t) li * layer_stride_bytes;
                memcpy(layer_dst, p, layer_copy_bytes);
                KV_POOL->flush(layer_dst, layer_copy_bytes);
                p += layer_copy_bytes;
            }
        }
        kv_valid_len     = h.kv_valid_len;
        pending_n        = h.pending_n;
        pending_in_cmm   = false;
        cached_noise_cnt = -1;
        return need_bytes;
    }

    void prewarm(ggml_cgraph * g) override {
        names.of(g);
    }
};

}  // namespace

bool dflash_graph(const ggml_cgraph * g) {
    for (int i = 0; i < g->n_nodes; ++i) {
        const char * s = g->nodes[i]->name;
        if (strcmp(s, "inp_target_features") == 0 || strcmp(s, "inp_noise_embd") == 0 ||
            strcmp(s, "inp_g_embeddings") == 0 || strcmp(s, "Kcur_injected-0") == 0) {
            return true;
        }
    }
    for (int i = 0; i < g->n_leafs; ++i) {
        const char * s = g->leafs[i]->name;
        if (strcmp(s, "inp_target_features") == 0 || strcmp(s, "inp_noise_embd") == 0) {
            return true;
        }
    }
    return false;
}

std::shared_ptr<model> make_dflash(const manifest & m) {
    return std::make_shared<dflash_model>(m);
}

}  // namespace axera

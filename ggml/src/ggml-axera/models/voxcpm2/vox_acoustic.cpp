// Axera NPU backend: VoxCPM2 acoustic stages.
//
// The three acoustic modules are whole-model AXModels built by ax-dsl-kernels
// (models/voxcpm2/{dit,locenc,vae}) with the layer loop in the runtime and
// MXFP8 weight banks.  The host side here only binds the GGUF weights, carries
// the AudioVAE causal state between patches and keeps the Euler loop outside.

#include "vox_acoustic.h"

#include "../../core/manifest.h"
#include "../../core/mx.h"
#include "../../core/quant.h"
#include "../../core/runtime.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

namespace axera {
namespace {

constexpr int64_t kPatch = 4;
constexpr int64_t kFeat = 64;
constexpr int64_t kHidden = 1024;
constexpr int64_t kVaeSamples = 7680;
constexpr int64_t kVaeEncSamples = 2560;
constexpr int64_t kRopeDim = 128;

struct role {
    kernel *                              k = nullptr;
    std::vector<axera_cmm>                bufs;
    std::vector<axera_io_buffer>    in, out;
    std::map<std::string, int>            idx;

    bool bind(kernel * kk) {
        k = kk;
        idx.clear();
        bufs.resize(k->info->nInputSize);
        in.resize(k->info->nInputSize);
        for (uint32_t i = 0; i < k->info->nInputSize; ++i) {
            bufs[i] = axera_cmm_alloc(k->info->pInputs[i].nSize);
            in[i]   = axera_io(bufs[i], k->info->pInputs[i].nSize);
            idx[k->info->pInputs[i].pName] = (int) i;
        }
        out.resize(k->info->nOutputSize);
        for (uint32_t i = 0; i < k->info->nOutputSize; ++i) {
            outputs.emplace_back(axera_cmm_alloc(k->info->pOutputs[i].nSize));
            out[i] = axera_io(outputs.back(), k->info->pOutputs[i].nSize);
        }
        return true;
    }
    std::vector<axera_cmm> outputs;

    int find(const std::string & name) const {
        auto it = idx.find(name);
        return it == idx.end() ? -1 : it->second;
    }
    int find_out(const std::string & name) const {
        for (uint32_t i = 0; i < k->info->nOutputSize; ++i) {
            if (name == k->info->pOutputs[i].pName) return (int) i;
        }
        return -1;
    }
    axera_cmm & buf(const std::string & name) { return bufs[find(name)]; }
};

std::vector<float> flat_f32(const ggml_tensor * t) {
    std::vector<float> out((size_t) ggml_nelements(t));
    const auto *       tr = ggml_get_type_traits(t->type);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), t->data, out.size() * sizeof(float));
    } else {
        GGML_ASSERT(tr->to_float);
        tr->to_float(t->data, out.data(), (int64_t) out.size());
    }
    return out;
}

void put_bf16(axera_cmm & b, const float * src, size_t n) {
    GGML_ASSERT(n * 2 <= b->size);
    auto * dst = (ggml_bf16_t *) b->map();
    for (size_t i = 0; i < n; ++i) {
        dst[i] = ggml_fp32_to_bf16(src[i]);
    }
    b->sync_to_device(b->map(), n * 2);
}

void put_f16(axera_cmm & b, const float * src, size_t n) {
    GGML_ASSERT(n * 2 <= b->size);
    auto * dst = (ggml_fp16_t *) b->map();
    for (size_t i = 0; i < n; ++i) {
        dst[i] = ggml_fp32_to_fp16(src[i]);
    }
    b->sync_to_device(b->map(), n * 2);
}

void put_mxfp8(axera_cmm & q, axera_cmm & s, const float * src, int64_t rows, int64_t cols) {
    GGML_ASSERT(cols % AXERA_MX_GROUP == 0);
    GGML_ASSERT((size_t) rows * cols <= q->size);
    GGML_ASSERT((size_t) rows * (cols / AXERA_MX_GROUP) <= s->size);
    auto * qd = (uint8_t *) q->map();
    auto * sd = (uint8_t *) s->map();
    for (int64_t r = 0; r < rows; ++r) {
        axera_quantize_row_mxfp8_f32(src + r * cols, qd + r * cols, sd + r * (cols / AXERA_MX_GROUP), cols);
    }
    q->sync_to_device(q->map(), (size_t) rows * cols);
    s->sync_to_device(s->map(), (size_t) rows * (cols / AXERA_MX_GROUP));
}

float bf16_to_f32(uint16_t v) { return axera_bf16_to_f32(v); }

struct acoustic final : vox_acoustic {
    role dit, dit_loop, locenc, vae, vae_enc, res, post, prefill_tail, vae_batch;

    // DiT runtime inputs and output
    axera_cmm dit_x, dit_lm, dit_res, dit_cond, dit_t, dit_vel, dit_cos, dit_sin, dit_inv_freq;
    axera_cmm dl_x, dl_lm, dl_res, dl_cond, dl_ts, dl_dts, dl_ns, dl_velhist, dl_out;
    bool      dit_loop_ok = false;
    // LocEnc runtime inputs and output
    axera_cmm le_x, le_cos, le_sin, le_out;
    // VAE runtime input, output and the 15 state pairs
    axera_cmm vae_x, vae_out;
    std::vector<std::pair<axera_cmm, axera_cmm>> vae_state;  // (a, b), roles swap each call
    std::vector<std::string>                     vae_state_in, vae_state_out;
    bool                                         vae_first = true;

    axera_cmm vae_enc_x, vae_enc_out;
    std::vector<std::pair<axera_cmm, axera_cmm>> vae_enc_state;
    std::vector<std::string>                     vae_enc_state_in, vae_enc_state_out;
    bool                                         vae_enc_first = true;
    bool                                         vae_enc_ok    = false;

    // ResidualLM: one decode graph, paged BF16 KV bound as the four b*_kv banks.
    axera_cmm res_x, res_out, res_indptr, res_indices, res_lastlen, res_cloc;
    axera_cmm res_base, res_feat, res_prev, res_blend, res_lm, res_fusion, res_stop;
    axera_cmm res_fusion_in, res_use_precomputed;
    axera_cmm res_kv;
    int       res_pos = 0;
    bool      res_ok  = false;
    bool      res_post_ok = false;

    // Merged FSQ + residual fusion + stop head.
    axera_cmm po_base, po_feat, po_prev, po_lm, po_fusion, po_stop;
    bool      post_ok = false;

    // Batched prompt FSQ + fusion.
    axera_cmm pf_base, pf_feat, pf_mask, pf_lm, pf_fusion;
    bool      prefill_tail_ok = false;

    // Sixteen-frame (four-patch) AudioVAE decode.
    axera_cmm vae_batch_x, vae_batch_out;
    std::vector<std::pair<axera_cmm, axera_cmm>> vae_batch_state;
    std::vector<std::string>                     vae_batch_state_in, vae_batch_state_out;
    bool                                         vae_batch_first = true;
    bool                                         vae_batch_ok    = false;
    int                                          vae_batch_frames = 0;

    std::string err;

    bool fail(const std::string & msg) {
        err = msg;
        return false;
    }

    const ggml_tensor * need(const std::map<std::string, ggml_tensor *> & t, const std::string & n) {
        auto it = t.find(n);
        if (it == t.end()) {
            fail("missing GGUF tensor " + n);
            return nullptr;
        }
        return it->second;
    }

    // [N, K] matrix (ggml ne0 = K, ne1 = N) -> one mxfp8 pair input.
    bool mxfp8_mat(const std::map<std::string, ggml_tensor *> & t, role & r, const std::string & wn,
                   const std::string & sn, const std::string & src) {
        const ggml_tensor * w = need(t, src);
        if (!w) return false;
        if (r.find(wn) < 0 || r.find(sn) < 0) return fail("kernel has no mxfp8 input " + wn);
        const int64_t N = ggml_nrows(w), K = w->ne[0];
        auto          f = flat_f32(w);
        put_mxfp8(r.buf(wn), r.buf(sn), f.data(), N, K);
        return true;
    }

    bool bf16_vec(const std::map<std::string, ggml_tensor *> & t, role & r, const std::string & dst,
                  const std::string & src) {
        const ggml_tensor * w = need(t, src);
        if (!w) return false;
        auto f = flat_f32(w);
        put_bf16(r.buf(dst), f.data(), f.size());
        return true;
    }

    // Banked transformer weights: b<phase>_<kind>_<field> holds three blocks,
    // row b of phase p is layer 4*b + p of the GGUF.
    bool bank(const std::map<std::string, ggml_tensor *> & t, role & r, const std::string & prefix,
              const std::string & kind, const std::string & field, const std::string & gguf_field,
              int nblocks = 3) {
        const int64_t N = ggml_nrows(need(t, prefix + "0." + gguf_field));
        int64_t       K = 0;
        for (int p = 0; p < 4; ++p) {
            for (int b = 0; b < nblocks; ++b) {
                const ggml_tensor * w = need(t, prefix + std::to_string(4 * b + p) + "." + gguf_field);
                if (!w) return false;
                if (K == 0) {
                    K = w->ne[0];
                } else if (K != w->ne[0] || N != ggml_nrows(w)) {
                    return fail("bank shape mismatch in " + std::string(w->name));
                }
            }
        }
        if (K == 0) return fail("empty bank");
        std::vector<float> all((size_t) nblocks * N * K);
        for (int p = 0; p < 4; ++p) {
            const std::string wn = "b" + std::to_string(p) + "_" + kind + "_" + field;
            const std::string sn = "b" + std::to_string(p) + "_" + kind + "_w_scale" +
                                   (field == "w_q" ? "_q" : field == "w_k" ? "_k" : field == "w_v" ? "_v" :
                                    field == "w_o" ? "_o" : field == "w1" ? "1" : field == "w2" ? "2" : "3");
            for (int b = 0; b < nblocks; ++b) {
                const ggml_tensor * w = t.at(prefix + std::to_string(4 * b + p) + "." + gguf_field);
                auto                f = flat_f32(w);
                memcpy(all.data() + (size_t) (b * N) * K, f.data(), (size_t) N * K * sizeof(float));
            }
            if (r.find(wn) < 0 || r.find(sn) < 0) return fail("kernel has no bank input " + wn);
            put_mxfp8(r.buf(wn), r.buf(sn), all.data(), nblocks * N, K);
        }
        return true;
    }

    bool bank_vec(const std::map<std::string, ggml_tensor *> & t, role & r, const std::string & prefix,
                  const std::string & kind, const std::string & field, const std::string & gguf_field,
                  int nblocks = 3) {
        // Bank width follows the tensor, not kHidden: DiT/LocEnc are 1024 wide
        // but ResidualLM is 2048.
        int64_t             width = 0;
        std::vector<float> all;
        for (int p = 0; p < 4; ++p) {
            for (int b = 0; b < nblocks; ++b) {
                const ggml_tensor * w = need(t, prefix + std::to_string(4 * b + p) + "." + gguf_field);
                if (!w) return false;
                const int64_t n = (int64_t) ggml_nelements(w);
                if (width == 0) {
                    width = n;
                    all.resize((size_t) nblocks * width);
                } else if (n != width) {
                    return fail("bank vector shape mismatch in " + std::string(w->name));
                }
                auto f = flat_f32(w);
                memcpy(all.data() + (size_t) b * width, f.data(), (size_t) width * sizeof(float));
            }
            const std::string wn = "b" + std::to_string(p) + "_" + kind + "_" + field;
            if (r.find(wn) < 0) return fail("kernel has no bank vector " + wn);
            if ((size_t) all.size() * 2 != r.buf(wn)->size) {
                return fail("bank vector " + wn + " size mismatch");
            }
            put_bf16(r.buf(wn), all.data(), all.size());
        }
        return true;
    }

    bool dit_weights(const std::map<std::string, ggml_tensor *> & t, role & r,
                     const std::vector<float> & factors);
    bool locenc_weights(const std::map<std::string, ggml_tensor *> & t, const std::vector<float> & factors);
    bool vae_weights(const std::map<std::string, ggml_tensor *> & t, role & r);
    bool vae_states();
    bool vae_encoder_weights(const std::map<std::string, ggml_tensor *> & t);
    bool vae_encoder_states();
    bool res_weights(const std::map<std::string, ggml_tensor *> & t);
    bool post_weights(const std::map<std::string, ggml_tensor *> & t, role & r, bool with_stop = true);
    bool vae_pairs(role & r, std::vector<std::pair<axera_cmm, axera_cmm>> & state,
                   std::vector<std::string> & ins, std::vector<std::string> & outs, int expected, const char * what);
};

void rope_tables(int rows, const std::vector<float> & factors, float * cos, float * sin) {
    GGML_ASSERT((int) factors.size() == kRopeDim / 2);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < kRopeDim / 2; ++i) {
            const float inv = 1.0f / std::pow(10000.0f, (float) (2 * i) / (float) kRopeDim) / factors[i];
            const float a   = (float) r * inv;
            cos[r * (kRopeDim / 2) + i] = std::cos(a);
            sin[r * (kRopeDim / 2) + i] = std::sin(a);
        }
    }
}

bool acoustic::dit_weights(const std::map<std::string, ggml_tensor *> & t, role & r, const std::vector<float> & factors) {
    struct g {
        const char * name, * tensor;
    };
    const g globals[] = {
        { "lm_w", "projections.lm_to_dit_proj.weight" },
        { "res_w", "projections.res_to_dit_proj.weight" },
        { "time_w1", "locdit.time_mlp.linear_1.weight" },
        { "time_w2", "locdit.time_mlp.linear_2.weight" },
        { "dtime_w1", "locdit.delta_time_mlp.linear_1.weight" },
        { "dtime_w2", "locdit.delta_time_mlp.linear_2.weight" },
        { "in_w", "locdit.in_proj.weight" },
        { "cond_w", "locdit.cond_proj.weight" },
        { "out_w", "locdit.out_proj.weight" },
    };
    for (const auto & e : globals) {
        const std::string w = e.name;
        const size_t      p = w.rfind("_w");
        const std::string s = p == std::string::npos ? w + "_s" : w.substr(0, p) + "_s" + w.substr(p + 2);
        if (!mxfp8_mat(t, r, w, s, e.tensor)) return false;
    }
    const g biases[] = {
        { "lm_b", "projections.lm_to_dit_proj.bias" },
        { "res_b", "projections.res_to_dit_proj.bias" },
        { "in_b", "locdit.in_proj.bias" },
        { "cond_b", "locdit.cond_proj.bias" },
        { "out_b", "locdit.out_proj.bias" },
        { "time_b1", "locdit.time_mlp.linear_1.bias" },
        { "time_b2", "locdit.time_mlp.linear_2.bias" },
        { "dtime_b1", "locdit.delta_time_mlp.linear_1.bias" },
        { "dtime_b2", "locdit.delta_time_mlp.linear_2.bias" },
        { "final_norm", "locdit.norm.weight" },
    };
    for (const auto & e : biases) {
        if (!bf16_vec(t, r, e.name, e.tensor)) return false;
    }
    struct f {
        const char * field, * tensor;
    };
    const f attn[] = {
        { "w_q", "attn_q.weight" }, { "w_k", "attn_k.weight" }, { "w_v", "attn_v.weight" },
        { "w_o", "attn_output.weight" },
    };
    const f mlp[] = {
        { "w1", "ffn_gate.weight" }, { "w2", "ffn_up.weight" }, { "w3", "ffn_down.weight" },
    };
    for (const auto & e : attn) {
        if (!bank(t, r, "locdit.blk.", "attn", e.field, e.tensor)) return false;
    }
    for (const auto & e : mlp) {
        if (!bank(t, r, "locdit.blk.", "mlp", e.field, e.tensor)) return false;
    }
    if (!bank_vec(t, r, "locdit.blk.", "attn", "w_norm_attn", "attn_norm.weight")) return false;
    if (!bank_vec(t, r, "locdit.blk.", "mlp", "w_norm", "ffn_norm.weight")) return false;
    // The runtime cos/sin tables are bound as the role's IO *after* bind(), so the
    // kernel's own placeholder inputs are no longer read.  Leave the tables to
    // vox_acoustic_open(), which owns dit_cos/dit_sin.
    return true;
}

bool acoustic::locenc_weights(const std::map<std::string, ggml_tensor *> & t, const std::vector<float> & factors) {
    if (!mxfp8_mat(t, locenc, "in_w", "in_s", "locenc.in_proj.weight")) return false;
    if (!bf16_vec(t, locenc, "in_b", "locenc.in_proj.bias")) return false;
    if (!bf16_vec(t, locenc, "cls_token", "locenc.cls_token.weight")) return false;
    if (!bf16_vec(t, locenc, "final_norm", "locenc.norm.weight")) return false;
    struct f {
        const char * field, * tensor;
    };
    const f attn[] = {
        { "w_q", "attn_q.weight" }, { "w_k", "attn_k.weight" }, { "w_v", "attn_v.weight" },
        { "w_o", "attn_output.weight" },
    };
    const f mlp[] = {
        { "w1", "ffn_gate.weight" }, { "w2", "ffn_up.weight" }, { "w3", "ffn_down.weight" },
    };
    for (const auto & e : attn) {
        if (!bank(t, locenc, "locenc.blk.", "attn", e.field, e.tensor)) return false;
    }
    for (const auto & e : mlp) {
        if (!bank(t, locenc, "locenc.blk.", "mlp", e.field, e.tensor)) return false;
    }
    if (!bank_vec(t, locenc, "locenc.blk.", "attn", "w_norm_attn", "attn_norm.weight")) return false;
    if (!bank_vec(t, locenc, "locenc.blk.", "mlp", "w_norm", "ffn_norm.weight")) return false;
    rope_tables(5, factors, (float *) le_cos->map(), (float *) le_sin->map());
    le_cos->sync_to_device();
    le_sin->sync_to_device();
    return true;
}

bool acoustic::vae_weights(const std::map<std::string, ggml_tensor *> & t, role & r) {
    auto raw = [&](const std::string & n) {
        const ggml_tensor * w = need(t, n);
        return w ? flat_f32(w) : std::vector<float>();
    };
    auto set_mx = [&](const std::string & wn, const std::string & sn, const std::vector<float> & f, int64_t N,
                      int64_t K) {
        if (f.empty()) return false;
        if (r.find(wn) < 0 || r.find(sn) < 0) return fail("VAE kernel has no input " + wn);
        put_mxfp8(r.buf(wn), r.buf(sn), f.data(), N, K);
        return true;
    };
    auto set_bf = [&](const std::string & n, const std::vector<float> & f) {
        if (f.empty() || r.find(n) < 0) return fail("VAE kernel has no input " + n);
        put_bf16(r.buf(n), f.data(), f.size());
        return true;
    };
    auto set_f16 = [&](const std::string & n, const std::vector<float> & f) {
        if (f.empty() || r.find(n) < 0) return fail("VAE kernel has no input " + n);
        put_f16(r.buf(n), f.data(), f.size());
        return true;
    };

    // model.0 depthwise [64, 1, 7] -> w0 [7, 64]
    {
        const ggml_tensor * w = need(t, "audio_vae.decoder.model.0");
        if (!w) return false;
        const int64_t C = w->ne[2], K = w->ne[0];
        auto          f = flat_f32(w);
        std::vector<float> out((size_t) K * C);
        for (int64_t c = 0; c < C; ++c)
            for (int64_t k = 0; k < K; ++k) out[(size_t) k * C + c] = f[(size_t) c * K + k];
        if (!set_f16("w0", out)) return false;
        if (!set_bf("b0", raw("audio_vae.decoder.model.0.bias"))) return false;
    }
    // model.1 [2048, 64, 1]
    {
        const ggml_tensor * w = need(t, "audio_vae.decoder.model.1");
        if (!w) return false;
        auto f = flat_f32(w);
        if (!set_mx("w1", "s1", f, w->ne[2], w->ne[1])) return false;
        if (!set_bf("b1", raw("audio_vae.decoder.model.1.bias"))) return false;
    }
    // model.9 final conv [1, c, 7] -> wf [7, c]
    {
        const ggml_tensor * w = need(t, "audio_vae.decoder.model.9");
        if (!w) return false;
        const int64_t C = w->ne[1], K = w->ne[0];
        auto          f = flat_f32(w);
        std::vector<float> out((size_t) K * C);
        for (int64_t c = 0; c < C; ++c)
            for (int64_t k = 0; k < K; ++k) out[(size_t) k * C + c] = f[(size_t) c * K + k];
        if (!set_f16("wf", out)) return false;
        if (!set_bf("bf", raw("audio_vae.decoder.model.9.bias"))) return false;
    }
    if (!set_bf("alpha_f", raw("audio_vae.decoder.model.8.alpha"))) return false;

    for (int bi = 0; bi < 6; ++bi) {
        const std::string  n = std::to_string(bi + 2);
        const std::string  p = "audio_vae.decoder.model." + n + ".block.";
        static const int64_t chans[6]  = { 1024, 512, 256, 128, 64, 32 };
        static const int64_t ichs[6]   = { 2048, 1024, 512, 256, 128, 64 };
        static const int64_t rates[6]  = { 8, 6, 5, 2, 2, 2 };
        const int64_t        oc     = chans[bi];
        const int64_t        ic     = ichs[bi];
        const int64_t        stride = rates[bi];
        if (!set_bf("alpha" + n, raw(p + "0.alpha"))) return false;
        // transposed conv [ic, oc, 2*stride] -> lo/hi [stride*oc, ic]
        {
            const ggml_tensor * w = need(t, p + "1");
            if (!w) return false;
            const int64_t ks = w->ne[0];
            auto          f = flat_f32(w);
            std::vector<float> lo((size_t) stride * oc * ic), hi((size_t) stride * oc * ic);
            for (int64_t i = 0; i < ic; ++i)
                for (int64_t o = 0; o < oc; ++o)
                    for (int64_t q = 0; q < stride; ++q) {
                        lo[(size_t) (q * oc + o) * ic + i] = f[(size_t) (i * oc + o) * ks + q];
                        hi[(size_t) (q * oc + o) * ic + i] = f[(size_t) (i * oc + o) * ks + stride + q];
                    }
            if (!set_mx("t" + n + "_lo", "t" + n + "_slo", lo, stride * oc, ic)) return false;
            if (!set_mx("t" + n + "_hi", "t" + n + "_shi", hi, stride * oc, ic)) return false;
            if (!set_bf("t" + n + "_b", raw(p + "1.bias"))) return false;
        }
        for (int ri = 0; ri < 3; ++ri) {
            const std::string rp = p + std::to_string(ri + 2) + ".block.";
            const std::string rn = "r" + n + std::to_string(ri);
            if (!set_bf(rn + "_a1", raw(rp + "0.alpha"))) return false;
            {
                const ggml_tensor * w = need(t, rp + "1");
                if (!w) return false;
                const int64_t K = w->ne[0];
                auto          f = flat_f32(w);
                std::vector<float> out((size_t) K * oc);
                for (int64_t c = 0; c < oc; ++c)
                    for (int64_t k = 0; k < K; ++k) out[(size_t) k * oc + c] = f[(size_t) c * K + k];
                if (!set_f16(rn + "_dw", out)) return false;
                if (!set_bf(rn + "_dwb", raw(rp + "1.bias"))) return false;
            }
            if (!set_bf(rn + "_a2", raw(rp + "2.alpha"))) return false;
            {
                const ggml_tensor * w = need(t, rp + "3");
                if (!w) return false;
                auto f = flat_f32(w);
                if (!set_mx(rn + "_pw", rn + "_pws", f, oc, oc)) return false;
                if (!set_bf(rn + "_pwb", raw(rp + "3.bias"))) return false;
            }
        }
        {
            auto sc = raw("audio_vae.decoder.sr_cond_model." + n + ".scale_embed");
            auto bi_ = raw("audio_vae.decoder.sr_cond_model." + n + ".bias_embed");
            if (sc.size() < (size_t) 4 * ic || bi_.size() < (size_t) 4 * ic) return fail("sr_cond shape");
            std::vector<float> s(sc.begin() + 3 * ic, sc.begin() + 4 * ic);
            std::vector<float> b(bi_.begin() + 3 * ic, bi_.begin() + 4 * ic);
            if (!set_bf("sr_scale_" + n, s)) return false;
            if (!set_bf("sr_bias_" + n, b)) return false;
        }
    }
    return true;
}

bool acoustic::res_weights(const std::map<std::string, ggml_tensor *> & t) {
    if (!bf16_vec(t, res, "final_norm", "residual_lm.output_norm.weight")) return false;
    struct f {
        const char * field, * tensor;
    };
    const f attn[] = {
        { "w_q", "attn_q.weight" }, { "w_k", "attn_k.weight" }, { "w_v", "attn_v.weight" },
        { "w_o", "attn_output.weight" },
    };
    const f mlp[] = {
        { "w1", "ffn_gate.weight" }, { "w2", "ffn_up.weight" }, { "w3", "ffn_down.weight" },
    };
    for (const auto & e : attn) {
        if (!bank(t, res, "residual_lm.blk.", "attn", e.field, e.tensor, 2)) return false;
    }
    for (const auto & e : mlp) {
        if (!bank(t, res, "residual_lm.blk.", "mlp", e.field, e.tensor, 2)) return false;
    }
    if (!bank_vec(t, res, "residual_lm.blk.", "attn", "w_norm_attn", "attn_norm.weight", 2)) return false;
    if (!bank_vec(t, res, "residual_lm.blk.", "mlp", "w_norm", "ffn_norm.weight", 2)) return false;

    // The compiled bank inputs carry an extra per-output-channel multiplier
    // (w_scale2, 1.0) and zero point / permutation (0). They are constants of
    // this model, but they are still external inputs: fill every padded row,
    // not just the first, exactly as the CRUN reference does.
    auto fill_f32 = [&](const std::string & n, float v) {
        const int i = res.find(n);
        if (i < 0) return false;
        auto * p = (float *) res.bufs[i]->map();
        for (size_t k = 0; k < res.bufs[i]->size / sizeof(float); ++k) p[k] = v;
        res.bufs[i]->sync_to_device();
        return true;
    };
    auto zero_bytes = [&](const std::string & n) {
        const int i = res.find(n);
        if (i < 0) return false;
        memset(res.bufs[i]->map(), 0, res.bufs[i]->size);
        res.bufs[i]->sync_to_device();
        return true;
    };
    for (int p = 0; p < 4; ++p) {
        const std::string b = "b" + std::to_string(p) + "_";
        for (const char * f : { "q", "k", "v", "o" })
            if (!fill_f32(b + "attn_w_scale2_" + f, 1.0f)) return false;
        for (const char * f : { "1", "2", "3" }) {
            if (!fill_f32(b + "mlp_w_scale2_" + f, 1.0f)) return false;
            if (!zero_bytes(b + "mlp_w_zp_scale" + f)) return false;
        }
        if (!zero_bytes(b + "mlp_input_permutation")) return false;
    }

    // All eight layers share one paged KV bank, mutated in place by the
    // scatter stores exactly as in BaseLM.  Keep ownership in res.bufs and
    // retain a non-owning view for reset/invalidate.
    const int ii = res.find("b0_kv");
    if (ii < 0) return fail("residual kernel has no b0_kv input");
    res_kv = axera_cmm_view(res.bufs[(size_t) ii].get(), 0, res.bufs[(size_t) ii]->size);
    res.in[(size_t) ii] = axera_io(res.bufs[(size_t) ii], res.k->info->pInputs[ii].nSize);

    // The ResidualLM role also owns the per-step post prologue.  These are the
    // same MXFP8 weights the standalone post kernel used, bound into the same
    // four-core graph.
    if (!post_weights(t, res)) return false;
    return true;
}

bool acoustic::post_weights(const std::map<std::string, ggml_tensor *> & t, role & r, bool with_stop) {
    struct m {
        const char * w, * s, * tensor;
    };
    const m mats[] = {
        { "fsq_w1", "fsq_s1", "fsq.in_proj.weight" },
        { "fsq_w2", "fsq_s2", "fsq.out_proj.weight" },
        { "fus_w", "fus_s", "projections.res_fusion_proj.weight" },
        { "stop_w1", "stop_s1", "stop_predictor.linear1.weight" },
        { "stop_w2", "stop_s2", "stop_predictor.linear2.weight" },
    };
    for (const auto & e : mats) {
        if (!with_stop && std::string(e.w).rfind("stop", 0) == 0) continue;
        if (!mxfp8_mat(t, r, e.w, e.s, e.tensor)) return false;
    }
    struct v {
        const char * dst, * tensor;
    };
    const v vecs[] = {
        { "fsq_b1", "fsq.in_proj.bias" },
        { "fsq_b2", "fsq.out_proj.bias" },
        { "fus_b", "projections.res_fusion_proj.bias" },
        { "stop_b1", "stop_predictor.linear1.bias" },
    };
    for (const auto & e : vecs) {
        if (!with_stop && std::string(e.dst).rfind("stop", 0) == 0) continue;
        if (!bf16_vec(t, r, e.dst, e.tensor)) return false;
    }
    return true;
}

bool acoustic::vae_pairs(role & r, std::vector<std::pair<axera_cmm, axera_cmm>> & state,
                         std::vector<std::string> & ins, std::vector<std::string> & outs,
                         int expected, const char * what) {
    for (const auto & name : r.idx) {
        const std::string & n = name.first;
        if (n == "so0") {
            if (r.find("si0") >= 0) {
                outs.push_back(n);
                ins.push_back("si0");
            }
            continue;
        }
        if (n.size() > 1 && n.back() == 'o') {
            std::string base = n.substr(0, n.size() - 1);
            if (r.find(base) >= 0) {
                outs.push_back(n);
                ins.push_back(base);
            }
        }
    }
    if ((int) ins.size() != expected) {
        return fail(std::string(what) + " state pairs: expected " + std::to_string(expected) +
                    ", got " + std::to_string(ins.size()));
    }
    for (size_t i = 0; i < ins.size(); ++i) {
        const int i0 = r.find(ins[i]);
        const int i1 = r.find(outs[i]);
        if (r.bufs[i0]->size != r.bufs[i1]->size) return fail(std::string(what) + " state size mismatch");
        state.emplace_back(axera_cmm_alloc(r.bufs[i0]->size), axera_cmm_alloc(r.bufs[i0]->size));
    }
    return true;
}

bool acoustic::vae_states() {
    // Every `Xo` input is the output twin of the state input `X`; the initial
    // depthwise pair is si0/so0 (the only name that is not just + "o").
    for (const auto & name : vae.idx) {
        const std::string & n = name.first;
        if (n == "so0") {
            if (vae.find("si0") >= 0) {
                vae_state_out.push_back(n);
                vae_state_in.push_back("si0");
            }
            continue;
        }
        if (n.size() > 1 && n.back() == 'o') {
            std::string base = n.substr(0, n.size() - 1);
            if (vae.find(base) >= 0) {
                vae_state_out.push_back(n);
                vae_state_in.push_back(base);
            }
        }
    }
    if (vae_state_in.size() != 26) return fail("VAE state pairs: expected 26, got " + std::to_string(vae_state_in.size()));
    for (size_t i = 0; i < vae_state_in.size(); ++i) {
        const int i0 = vae.find(vae_state_in[i]);
        const int i1 = vae.find(vae_state_out[i]);
        if (vae.bufs[i0]->size != vae.bufs[i1]->size) return fail("VAE state size mismatch");
        vae_state.emplace_back(axera_cmm_alloc(vae.bufs[i0]->size), axera_cmm_alloc(vae.bufs[i0]->size));
        // The kernel's in/out IO entries are re-pointed at a rotating pair.
    }
    return true;
}

bool acoustic::vae_encoder_weights(const std::map<std::string, ggml_tensor *> & t) {
    auto raw = [&](const std::string & n) {
        const ggml_tensor * w = need(t, n);
        return w ? flat_f32(w) : std::vector<float>();
    };
    auto set_mx = [&](const std::string & wn, const std::string & sn, const std::vector<float> & f, int64_t N,
                      int64_t K) {
        if (f.empty()) return false;
        if (vae_enc.find(wn) < 0 || vae_enc.find(sn) < 0) return fail("VAE encoder kernel has no input " + wn);
        put_mxfp8(vae_enc.buf(wn), vae_enc.buf(sn), f.data(), N, K);
        return true;
    };
    auto set_bf = [&](const std::string & n, const std::vector<float> & f) {
        if (f.empty() || vae_enc.find(n) < 0) return fail("VAE encoder kernel has no input " + n);
        put_bf16(vae_enc.buf(n), f.data(), f.size());
        return true;
    };
    auto pack_conv = [](const std::vector<float> & f, int64_t oc, int64_t ic, int64_t k) {
        std::vector<float> out((size_t) oc * ic * k);
        for (int64_t o = 0; o < oc; ++o)
            for (int64_t i = 0; i < ic; ++i)
                for (int64_t q = 0; q < k; ++q)
                    out[(size_t) (o * k + q) * ic + i] = f[(size_t) (o * ic + i) * k + q];
        return out;
    };

    if (!set_bf("e0_w", raw("audio_vae.encoder.block.0"))) return false;
    if (!set_bf("e0_b", raw("audio_vae.encoder.block.0.bias"))) return false;

    static const int64_t ichs[4]  = { 128, 256, 512, 1024 };
    static const int64_t ochs[4]  = { 256, 512, 1024, 2048 };
    static const int64_t rates[4] = { 2, 5, 8, 8 };
    for (int bi = 0; bi < 4; ++bi) {
        const std::string p = "audio_vae.encoder.block." + std::to_string(bi + 1) + ".block.";
        const int64_t     c = ichs[bi];
        for (int ri = 0; ri < 3; ++ri) {
            const std::string rp = p + std::to_string(ri) + ".block.";
            const std::string rn = "r" + std::to_string(bi) + std::to_string(ri);
            if (!set_bf(rn + "_a1", raw(rp + "0.alpha"))) return false;
            {
                const ggml_tensor * w = need(t, rp + "1");
                if (!w) return false;
                const int64_t k = w->ne[0];
                auto          f = flat_f32(w);
                std::vector<float> dw((size_t) k * c);
                for (int64_t ci = 0; ci < c; ++ci)
                    for (int64_t q = 0; q < k; ++q) dw[(size_t) q * c + ci] = f[(size_t) ci * k + q];
                if (!set_bf(rn + "_dw", dw)) return false;
                if (!set_bf(rn + "_dwb", raw(rp + "1.bias"))) return false;
            }
            if (!set_bf(rn + "_a2", raw(rp + "2.alpha"))) return false;
            {
                const ggml_tensor * w = need(t, rp + "3");
                if (!w) return false;
                auto f = flat_f32(w);
                if (!set_mx(rn + "_pw", rn + "_pws", f, c, c)) return false;
                if (!set_bf(rn + "_pwb", raw(rp + "3.bias"))) return false;
            }
        }
        if (!set_bf("b" + std::to_string(bi) + "_alpha", raw(p + "3.alpha"))) return false;
        {
            const ggml_tensor * w = need(t, p + "4");
            if (!w) return false;
            const int64_t oc = ochs[bi], ic = ichs[bi], k = 2 * rates[bi];
            auto f = pack_conv(flat_f32(w), oc, ic, k);
            if (!set_mx("b" + std::to_string(bi) + "_w", "b" + std::to_string(bi) + "_ws",
                        f, oc, k * ic)) return false;
            if (!set_bf("b" + std::to_string(bi) + "_b", raw(p + "4.bias"))) return false;
        }
    }

    {
        const ggml_tensor * w = need(t, "audio_vae.encoder.fc_mu");
        if (!w) return false;
        const int64_t oc = w->ne[2], ic = w->ne[1], k = w->ne[0];
        auto f = pack_conv(flat_f32(w), oc, ic, k);
        if (!set_mx("efc_w", "efc_ws", f, oc, k * ic)) return false;
        if (!set_bf("efc_b", raw("audio_vae.encoder.fc_mu.bias"))) return false;
    }
    return true;
}

bool acoustic::vae_encoder_states() {
    for (const auto & entry : vae_enc.idx) {
        const std::string & n = entry.first;
        if (n.size() <= 1 || n.back() != 'o') continue;
        const std::string base = n.substr(0, n.size() - 1);
        if (vae_enc.find(base) >= 0) {
            vae_enc_state_out.push_back(n);
            vae_enc_state_in.push_back(base);
        }
    }
    if (vae_enc_state_in.size() != 18) {
        return fail("VAE encoder state pairs: expected 18, got " + std::to_string(vae_enc_state_in.size()));
    }
    for (size_t i = 0; i < vae_enc_state_in.size(); ++i) {
        const int i0 = vae_enc.find(vae_enc_state_in[i]);
        const int i1 = vae_enc.find(vae_enc_state_out[i]);
        if (vae_enc.bufs[i0]->size != vae_enc.bufs[i1]->size) return fail("VAE encoder state size mismatch");
        vae_enc_state.emplace_back(axera_cmm_alloc(vae_enc.bufs[i0]->size),
                                   axera_cmm_alloc(vae_enc.bufs[i0]->size));
    }
    return true;
}

}  // namespace

vox_acoustic * vox_acoustic_open(const std::map<std::string, ggml_tensor *> & tensors,
                                 const std::vector<float> & factors, std::string * err) {
    auto a = std::make_unique<acoustic>();
    const manifest * m = kernels();
    if (!m) {
        if (err) *err = "no manifest";
        return nullptr;
    }
    if (!(m->has("acoustic.dit") || m->has("acoustic.dit_loop")) || !m->has("acoustic.locenc") ||
        !(m->has("acoustic.vae") || m->has("acoustic.vae_batch"))) {
        if (err) *err = "manifest has no acoustic.dit(_loop) / acoustic.locenc / acoustic.vae(_batch)";
        return nullptr;
    }
    if (m->has("acoustic.dit_loop")) {
        if (!a->dit_loop.bind(&m->get("acoustic.dit_loop"))) {
            if (err) *err = "dit loop kernel load failed";
            return nullptr;
        }
        a->dit_loop_ok = true;
    } else if (!a->dit.bind(&m->get("acoustic.dit"))) {
        if (err) *err = "dit kernel load failed";
        return nullptr;
    }
    if (!a->locenc.bind(&m->get("acoustic.locenc"))) {
        if (err) *err = "kernel load failed";
        return nullptr;
    }
    if (m->has("acoustic.vae") && !a->vae.bind(&m->get("acoustic.vae"))) {
        if (err) *err = "VAE kernel load failed";
        return nullptr;
    }
    if (m->has("acoustic.vae_encoder")) {
        if (!a->vae_enc.bind(&m->get("acoustic.vae_encoder"))) {
            if (err) *err = "VAE encoder kernel load failed";
            return nullptr;
        }
        a->vae_enc_ok = true;
    }
    if (m->has("acoustic.residual") && !a->res.bind(&m->get("acoustic.residual"))) {
        if (err) *err = "residual kernel load failed";
        return nullptr;
    }
    auto mk = [](axera_cmm & b, uint32_t bytes) {
        b = axera_cmm_alloc(bytes);
        if (!b) fprintf(stderr, "vox_acoustic: CMM allocation of %u bytes failed\n", bytes);
    };
    mk(a->dit_x, kPatch * kFeat * 2);
    mk(a->dit_lm, 2048 * 2);
    mk(a->dit_res, 2048 * 2);
    mk(a->dit_cond, kPatch * kFeat * 2);
    mk(a->dit_t, 4);
    mk(a->dit_vel, kPatch * kFeat * 2);
    mk(a->dit_cos, 22 * (kRopeDim / 2) * 4);
    mk(a->dit_sin, 22 * (kRopeDim / 2) * 4);
    mk(a->dit_inv_freq, (kHidden / 2) * 4);
    if (a->dit_loop_ok) {
        mk(a->dl_x, kPatch * kFeat * 4);
        mk(a->dl_lm, 2048 * 2);
        mk(a->dl_res, 2048 * 2);
        mk(a->dl_cond, kPatch * kFeat * 2);
        mk(a->dl_ts, 10 * 4);
        mk(a->dl_dts, 10 * 4);
        mk(a->dl_ns, 4);
        mk(a->dl_velhist, 10 * kPatch * kFeat * 2);
        mk(a->dl_out, kPatch * kFeat * 4);
    }
    {
        auto * f = (float *) a->dit_inv_freq->map();
        for (int i = 0; i < kHidden / 2; ++i) {
            f[i] = std::exp((float) i * (-std::log(10000.0f) / (float) (kHidden / 2 - 1)));
        }
        a->dit_inv_freq->sync_to_device();
    }
    mk(a->le_x, kPatch * kFeat * 2);
    mk(a->le_cos, 5 * (kRopeDim / 2) * 4);
    mk(a->le_sin, 5 * (kRopeDim / 2) * 4);
    mk(a->le_out, kHidden * 2);
    if (a->vae.k) {
        mk(a->vae_x, kPatch * kFeat * 2);
        mk(a->vae_out, kVaeSamples * 4);
    }
    if (m->has("acoustic.vae_batch")) {
        if (!a->vae_batch.bind(&m->get("acoustic.vae_batch"))) {
            if (err) *err = "16-frame VAE kernel load failed";
            return nullptr;
        }
        const int xi = a->vae_batch.find("x");
        const int oi = a->vae_batch.find_out("output");
        GGML_ASSERT(xi >= 0 && oi >= 0);
        a->vae_batch_frames = (int) (a->vae_batch.k->info->pInputs[xi].nSize / (kFeat * 2));
        if (a->vae_batch_frames < 5 || a->vae_batch_frames > 16) {
            if (err) *err = "vox_acoustic: batch VAE frame count out of range";
            return nullptr;
        }
        const uint32_t bx = a->vae_batch.k->info->pInputs[xi].nSize;
        const uint32_t bo = a->vae_batch.k->info->pOutputs[oi].nSize;
        mk(a->vae_batch_x, bx);
        mk(a->vae_batch_out, bo);
        a->vae_batch.in[(size_t) xi] = axera_io(a->vae_batch_x, bx);
        a->vae_batch.out[(size_t) oi] = axera_io(a->vae_batch_out, bo);
        if (!a->vae_weights(tensors, a->vae_batch) || !a->vae_pairs(a->vae_batch, a->vae_batch_state,
                                                                a->vae_batch_state_in, a->vae_batch_state_out, 26,
                                                                "VAE_BATCH")) {
            if (err) *err = a->err.empty() ? "16-frame VAE binding failed" : a->err;
            return nullptr;
        }
        a->vae_batch_ok = true;
    }
    if (a->vae_enc_ok) {
        mk(a->vae_enc_x, kVaeEncSamples * 2);
        mk(a->vae_enc_out, kPatch * kFeat * 4);
    }

    if (!a->dit_loop_ok) {
        a->dit.in[a->dit.find("x")]         = axera_io(a->dit_x);
        a->dit.in[a->dit.find("lm_hidden")] = axera_io(a->dit_lm, 2048 * 2);
        a->dit.in[a->dit.find("res_hidden")] = axera_io(a->dit_res, 2048 * 2);
        a->dit.in[a->dit.find("cond")]      = axera_io(a->dit_cond);
        a->dit.in[a->dit.find("t")]         = axera_io(a->dit_t, 4);
        a->dit.in[a->dit.find("cos")]       = axera_io(a->dit_cos);
        a->dit.in[a->dit.find("sin")]       = axera_io(a->dit_sin);
        a->dit.in[a->dit.find("inv_freq")]  = axera_io(a->dit_inv_freq, (kHidden / 2) * 4);
        a->dit.out[0] = axera_io(a->dit_vel);
    }
    if (a->dit_loop_ok) {
        a->dit_loop.in[a->dit_loop.find("x")]         = axera_io(a->dl_x, kPatch * kFeat * 4);
        a->dit_loop.in[a->dit_loop.find("lm_hidden")] = axera_io(a->dl_lm, 2048 * 2);
        a->dit_loop.in[a->dit_loop.find("res_hidden")] = axera_io(a->dl_res, 2048 * 2);
        a->dit_loop.in[a->dit_loop.find("cond")]      = axera_io(a->dl_cond);
        a->dit_loop.in[a->dit_loop.find("t_sched")]   = axera_io(a->dl_ts, 10 * 4);
        a->dit_loop.in[a->dit_loop.find("dt_sched")]  = axera_io(a->dl_dts, 10 * 4);
        a->dit_loop.in[a->dit_loop.find("n_steps")]   = axera_io(a->dl_ns, 4);
        a->dit_loop.in[a->dit_loop.find("cos")]       = axera_io(a->dit_cos);
        a->dit_loop.in[a->dit_loop.find("sin")]       = axera_io(a->dit_sin);
        a->dit_loop.in[a->dit_loop.find("inv_freq")]  = axera_io(a->dit_inv_freq, (kHidden / 2) * 4);
        const int ol = a->dit_loop.find_out("output");
        const int vl = a->dit_loop.find_out("vel_out");
        GGML_ASSERT(ol >= 0);
        a->dit_loop.out[(size_t) ol] = axera_io(a->dl_out, kPatch * kFeat * 4);
        if (vl >= 0) {
            a->dit_loop.out[(size_t) vl] = axera_io(a->dl_velhist);
        }
    }

    a->locenc.in[a->locenc.find("x")]   = axera_io(a->le_x);
    a->locenc.in[a->locenc.find("cos")] = axera_io(a->le_cos);
    a->locenc.in[a->locenc.find("sin")] = axera_io(a->le_sin);
    a->locenc.out[0]                    = axera_io(a->le_out);

    if (a->vae.k) {
        a->vae.in[a->vae.find("x")] = axera_io(a->vae_x);
        a->vae.out[0]               = axera_io(a->vae_out);
    }
    if (a->vae_enc_ok) {
        a->vae_enc.in[a->vae_enc.find("x")] = axera_io(a->vae_enc_x, kVaeEncSamples * 2);
        a->vae_enc.out[0]                   = axera_io(a->vae_enc_out, kPatch * kFeat * 4);
    }

    if (!(a->dit_loop_ok ? a->dit_weights(tensors, a->dit_loop, factors)
                         : a->dit_weights(tensors, a->dit, factors)) ||
        !a->locenc_weights(tensors, factors) ||
        (a->vae.k && (!a->vae_weights(tensors, a->vae) || !a->vae_states()))) {
        if (err) *err = a->err.empty() ? "weight binding failed" : a->err;
        return nullptr;
    }
    rope_tables(22, factors, (float *) a->dit_cos->map(), (float *) a->dit_sin->map());
    a->dit_cos->sync_to_device();
    a->dit_sin->sync_to_device();
    if (a->vae_enc_ok && (!a->vae_encoder_weights(tensors) || !a->vae_encoder_states())) {
        if (err) *err = a->err.empty() ? "VAE encoder weight binding failed" : a->err;
        return nullptr;
    }
    if (m->has("acoustic.residual")) {
        if (!a->res_weights(tensors)) {
            if (err) *err = a->err.empty() ? "residual weight binding failed" : a->err;
            return nullptr;
        }
        mk(a->res_x, 2048 * 2);
        mk(a->res_out, 2048 * 2);
        mk(a->res_indptr, 2 * 4);
        mk(a->res_indices, 32 * 4);
        mk(a->res_lastlen, 4);
        mk(a->res_cloc, 2 * 4);
        a->res.in[a->res.find("x")]             = axera_io(a->res_x, 2048 * 2);
        a->res.in[a->res.find("indptr")]        = axera_io(a->res_indptr, 2 * 4);
        a->res.in[a->res.find("indices")]       = axera_io(a->res_indices, 32 * 4);
        a->res.in[a->res.find("last_page_len")] = axera_io(a->res_lastlen, 4);
        a->res.in[a->res.find("cache_location")] = axera_io(a->res_cloc, 2 * 4);
        const int res_o = a->res.find_out("output");
        GGML_ASSERT(res_o >= 0);
        a->res.out[(size_t) res_o]              = axera_io(a->res_out, 2048 * 2);
        const int rb = a->res.find("base");
        const int rf = a->res.find("feat");
        const int rp = a->res.find("prev_lm");
        const int rbl = a->res.find("blend");
        const int rl = a->res.find("lm_out");
        const int rfu = a->res.find("fusion_out");
        const int rst = a->res.find("stop_out");
        const int rfi = a->res.find("fusion_in");
        const int rup = a->res.find("use_precomputed");
        if (rb >= 0 && rf >= 0 && rp >= 0 && rbl >= 0 && rl >= 0 && rfu >= 0 && rst >= 0 &&
            rfi >= 0 && rup >= 0) {
            mk(a->res_base, 2048 * 2);
            mk(a->res_feat, 2048 * 2);
            mk(a->res_prev, 2048 * 2);
            mk(a->res_blend, 4);
            mk(a->res_lm, 2048 * 2);
            mk(a->res_fusion, 2048 * 2);
            mk(a->res_stop, 2 * 4);
            mk(a->res_fusion_in, 2048 * 2);
            mk(a->res_use_precomputed, 4);
            a->res.in[(size_t) rb] = axera_io(a->res_base, 2048 * 2);
            a->res.in[(size_t) rf] = axera_io(a->res_feat, 2048 * 2);
            a->res.in[(size_t) rp] = axera_io(a->res_prev, 2048 * 2);
            a->res.in[(size_t) rbl] = axera_io(a->res_blend, 4);
            // The graph's in-place output surfaces are also IO inputs in the
            // compiled axmodel.  They must alias the output buffers exactly.
            a->res.in[(size_t) rl]  = axera_io(a->res_lm, 2048 * 2);
            a->res.in[(size_t) rfu] = axera_io(a->res_fusion, 2048 * 2);
            a->res.in[(size_t) rst] = axera_io(a->res_stop, 2 * 4);
            a->res.in[(size_t) rfi] = axera_io(a->res_fusion_in, 2048 * 2);
            a->res.in[(size_t) rup] = axera_io(a->res_use_precomputed, 4);
            a->res_post_ok = true;
        }
        a->res_ok = true;
        a->res_pos = 0;
    }
    if (m->has("acoustic.post")) {
        if (!a->post.bind(&m->get("acoustic.post"))) {
            if (err) *err = "post kernel load failed";
            return nullptr;
        }
        mk(a->po_base, 2048 * 2);
        mk(a->po_feat, 2048 * 2);
        mk(a->po_prev, 2048 * 2);
        mk(a->po_lm, 2048 * 2);
        mk(a->po_fusion, 2048 * 2);
        mk(a->po_stop, 2 * 4);
        a->post.in[a->post.find("base")]     = axera_io(a->po_base, 2048 * 2);
        a->post.in[a->post.find("feat")]     = axera_io(a->po_feat, 2048 * 2);
        a->post.in[a->post.find("prev_lm")]  = axera_io(a->po_prev, 2048 * 2);
        const int i_lm = a->post.find_out("lm_out");
        const int i_fu = a->post.find_out("fusion_out");
        const int i_st = a->post.find_out("stop_out");
        if (i_lm < 0 || i_fu < 0 || i_st < 0) {
            if (err) *err = "post kernel has no lm_out / fusion_out / stop_out";
            return nullptr;
        }
        a->post.out[(size_t) i_lm] = axera_io(a->po_lm, 2048 * 2);
        a->post.out[(size_t) i_fu] = axera_io(a->po_fusion, 2048 * 2);
        a->post.out[(size_t) i_st] = axera_io(a->po_stop, 2 * 4);
        if (!a->post_weights(tensors, a->post)) {
            if (err) *err = a->err.empty() ? "post weight binding failed" : a->err;
            return nullptr;
        }
        a->post_ok = true;
    }

    // A first VAE call sees zero state; the pair roles rotate afterwards.
    if (a->vae.k) {
        for (size_t i = 0; i < a->vae_state.size(); ++i) {
            a->vae.in[a->vae.find(a->vae_state_in[i])]  = axera_io(a->vae_state[i].first);
            a->vae.in[a->vae.find(a->vae_state_out[i])] = axera_io(a->vae_state[i].second);
        }
    }
    for (size_t i = 0; i < a->vae_enc_state.size(); ++i) {
        a->vae_enc.in[a->vae_enc.find(a->vae_enc_state_in[i])]  = axera_io(a->vae_enc_state[i].first);
        a->vae_enc.in[a->vae_enc.find(a->vae_enc_state_out[i])] = axera_io(a->vae_enc_state[i].second);
    }
    if (a->vae_batch_ok) {
        for (size_t i = 0; i < a->vae_batch_state.size(); ++i) {
            a->vae_batch.in[a->vae_batch.find(a->vae_batch_state_in[i])]  = axera_io(a->vae_batch_state[i].first);
            a->vae_batch.in[a->vae_batch.find(a->vae_batch_state_out[i])] = axera_io(a->vae_batch_state[i].second);
        }
    }
    if (m->has("acoustic.prefill_tail")) {
        if (!a->prefill_tail.bind(&m->get("acoustic.prefill_tail"))) {
            if (err) *err = "prefill tail kernel load failed";
            return nullptr;
        }
        mk(a->pf_base, 16 * 2048 * 4);
        mk(a->pf_feat, 16 * 2048 * 4);
        mk(a->pf_mask, 16 * 4);
        mk(a->pf_lm, 16 * 2048 * 2);
        mk(a->pf_fusion, 16 * 2048 * 2);
        a->prefill_tail.in[a->prefill_tail.find("base")] = axera_io(a->pf_base, 16 * 2048 * 4);
        a->prefill_tail.in[a->prefill_tail.find("feat")] = axera_io(a->pf_feat, 16 * 2048 * 4);
        a->prefill_tail.in[a->prefill_tail.find("mask")] = axera_io(a->pf_mask, 16 * 4);
        const int i_lm = a->prefill_tail.find_out("lm_out");
        const int i_fu = a->prefill_tail.find_out("fusion_out");
        if (i_lm < 0 || i_fu < 0) {
            if (err) *err = "prefill tail kernel has no lm_out / fusion_out";
            return nullptr;
        }
        a->prefill_tail.out[(size_t) i_lm] = axera_io(a->pf_lm, 16 * 2048 * 2);
        a->prefill_tail.out[(size_t) i_fu] = axera_io(a->pf_fusion, 16 * 2048 * 2);
        if (!a->post_weights(tensors, a->prefill_tail, /*with_stop=*/false)) {
            if (err) *err = a->err.empty() ? "prefill tail weight binding failed" : a->err;
            return nullptr;
        }
        a->prefill_tail_ok = true;
    }
    return a.release();
}

void vox_acoustic_close(vox_acoustic * a) { delete static_cast<acoustic *>(a); }

bool vox_acoustic_has_residual(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->res_ok;
}

bool vox_acoustic_res_step(vox_acoustic * a_, const float * x, float * out) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->res_ok) return false;
    put_bf16(a->res_x, x, 2048);
    const int pos    = a->res_pos;
    const int page   = pos / 256;
    const int slot   = pos % 256;
    const int npages = (pos + 255) / 256;
    const int last_len = npages ? pos - (npages - 1) * 256 : 0;
    int32_t   indptr[2] = { 0, npages };
    int32_t   cloc[2]   = { page, slot };
    int32_t   last[1]   = { last_len };
    int32_t   ind[32];
    for (int i = 0; i < 32; ++i) ind[i] = i < npages ? i : 0;
    memcpy(a->res_indptr->map(), indptr, sizeof(indptr));
    memcpy(a->res_cloc->map(), cloc, sizeof(cloc));
    memcpy(a->res_lastlen->map(), last, sizeof(last));
    memcpy(a->res_indices->map(), ind, sizeof(ind));
    a->res_indptr->sync_to_device(a->res_indptr->map(), sizeof(indptr));
    a->res_cloc->sync_to_device(a->res_cloc->map(), sizeof(cloc));
    a->res_lastlen->sync_to_device(a->res_lastlen->map(), sizeof(last));
    a->res_indices->sync_to_device(a->res_indices->map(), sizeof(ind));
    a->res.k->run(a->res.in, a->res.out, "voxcoustic residual");
    a->res_out->sync_from_device(a->res_out->map(), 2048 * 2);
    const auto * o = (const ggml_bf16_t *) a->res_out->map();
    for (int i = 0; i < 2048; ++i) out[i] = bf16_to_f32(o[i].bits);
    ++a->res_pos;
    return true;
}

bool vox_acoustic_has_res_post(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->res_post_ok;
}

bool vox_acoustic_res_post_step(vox_acoustic * a_, const float * base, const float * feat,
                                const float * prev_lm, float blend, float * lm, float * fusion,
                                float * stop, float * out, const float * fusion_in,
                                float use_precomputed) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->res_post_ok) return false;
    put_bf16(a->res_base, base, 2048);
    put_bf16(a->res_feat, feat, 2048);
    put_bf16(a->res_prev, prev_lm, 2048);
    *(float *) a->res_blend->map() = blend;
    a->res_blend->sync_to_device(a->res_blend->map(), sizeof(float));
    if (fusion_in) {
        put_bf16(a->res_fusion_in, fusion_in, 2048);
    } else {
        memset(a->res_fusion_in->map(), 0, 2048 * 2);
        a->res_fusion_in->sync_to_device(a->res_fusion_in->map(), 2048 * 2);
    }
    *(float *) a->res_use_precomputed->map() = fusion_in ? use_precomputed : 0.0f;
    a->res_use_precomputed->sync_to_device(a->res_use_precomputed->map(), sizeof(float));
    const int pos      = a->res_pos;
    const int page     = pos / 256;
    const int slot     = pos % 256;
    const int npages   = (pos + 255) / 256;
    const int last_len = npages ? pos - (npages - 1) * 256 : 0;
    int32_t   indptr[2] = { 0, npages };
    int32_t   cloc[2]   = { page, slot };
    int32_t   last[1]   = { last_len };
    int32_t   ind[32];
    for (int i = 0; i < 32; ++i) ind[i] = i < npages ? i : 0;
    memcpy(a->res_indptr->map(), indptr, sizeof(indptr));
    memcpy(a->res_cloc->map(), cloc, sizeof(cloc));
    memcpy(a->res_lastlen->map(), last, sizeof(last));
    memcpy(a->res_indices->map(), ind, sizeof(ind));
    a->res_indptr->sync_to_device(a->res_indptr->map(), sizeof(indptr));
    a->res_cloc->sync_to_device(a->res_cloc->map(), sizeof(cloc));
    a->res_lastlen->sync_to_device(a->res_lastlen->map(), sizeof(last));
    a->res_indices->sync_to_device(a->res_indices->map(), sizeof(ind));
    a->res.k->run(a->res.in, a->res.out, "voxcoustic residual+post");
    a->res_out->sync_from_device(a->res_out->map(), 2048 * 2);
    a->res_lm->sync_from_device(a->res_lm->map(), 2048 * 2);
    a->res_fusion->sync_from_device(a->res_fusion->map(), 2048 * 2);
    a->res_stop->sync_from_device(a->res_stop->map(), 2 * 4);
    const auto * lo = (const ggml_bf16_t *) a->res_out->map();
    const auto * ll = (const ggml_bf16_t *) a->res_lm->map();
    const auto * ff = (const ggml_bf16_t *) a->res_fusion->map();
    for (int i = 0; i < 2048; ++i) {
        out[i]    = bf16_to_f32(lo[i].bits);
        lm[i]     = bf16_to_f32(ll[i].bits);
        fusion[i] = bf16_to_f32(ff[i].bits);
    }
    memcpy(stop, a->res_stop->map(), 2 * sizeof(float));
    ++a->res_pos;
    return true;
}

void vox_acoustic_res_reset(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->res_ok) return;
    // The residual attention masks everything past res_pos, so stale rows in
    // the 256 MiB cache are never read.  Zeroing it cost ~27 ms per request.
    a->res_pos = 0;
}

bool vox_acoustic_dit(vox_acoustic * a_, const float * x, const float * lm, const float * res,
                      const float * cond, float t, float * vel) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a) return false;
    auto put = [](axera_cmm & b, const float * src, size_t n) { put_bf16(b, src, n); };
    // The runtime's flat patch is token-major [patch][feat], which is exactly
    // the kernel's row-major [4, 64]; copy it without transposing.
    put(a->dit_x, x, kPatch * kFeat);
    put(a->dit_lm, lm, 2048);
    put(a->dit_res, res, 2048);
    put(a->dit_cond, cond, kPatch * kFeat);
    {
        auto * tbuf = (float *) a->dit_t->map();
        tbuf[0] = t;
        a->dit_t->sync_to_device(a->dit_t->map(), 4);
    }
    a->dit.k->run(a->dit.in, a->dit.out, "voxcoustic dit");
    a->dit_vel->sync_from_device(a->dit_vel->map(), kPatch * kFeat * 2);
    const auto * o = (const ggml_bf16_t *) a->dit_vel->map();
    for (int i = 0; i < kPatch * kFeat; ++i) vel[i] = bf16_to_f32(o[i].bits);
    return true;
}

bool vox_acoustic_dit_loop(vox_acoustic * a_, const float * x0, const float * lm, const float * res,
                           const float * cond, const float * t_sched, const float * dt_sched,
                           int k, float * patch) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->dit_loop_ok || k < 1 || k > 10) return false;
    auto put = [](axera_cmm & b, const float * src, size_t n) { put_bf16(b, src, n); };
    memcpy(a->dl_x->map(), x0, kPatch * kFeat * sizeof(float));
    a->dl_x->sync_to_device(a->dl_x->map(), kPatch * kFeat * sizeof(float));
    put(a->dl_lm, lm, 2048);
    put(a->dl_res, res, 2048);
    put(a->dl_cond, cond, kPatch * kFeat);
    // The AXModel declares ten schedule slots; zero the tail so a runtime
    // loop that reads one slot past k sees dt = 0, never stale CMM bytes.
    memset(a->dl_ts->map(), 0, 10 * sizeof(float));
    memset(a->dl_dts->map(), 0, 10 * sizeof(float));
    memcpy(a->dl_ts->map(), t_sched, (size_t) k * sizeof(float));
    memcpy(a->dl_dts->map(), dt_sched, (size_t) k * sizeof(float));
    a->dl_ts->sync_to_device(a->dl_ts->map(), 10 * sizeof(float));
    a->dl_dts->sync_to_device(a->dl_dts->map(), 10 * sizeof(float));
    *(int32_t *) a->dl_ns->map() = k;
    a->dl_ns->sync_to_device(a->dl_ns->map(), 4);
    a->dit_loop.k->run(a->dit_loop.in, a->dit_loop.out, "voxcoustic dit_loop");
    a->dl_out->sync_from_device(a->dl_out->map(), kPatch * kFeat * 4);
    memcpy(patch, a->dl_out->map(), kPatch * kFeat * 4);
    return true;
}

bool vox_acoustic_has_post(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->post_ok;
}

bool vox_acoustic_post(vox_acoustic * a_, const float * base, const float * feat, const float * prev_lm,
                       float * lm, float * fusion, float * stop) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->post_ok) return false;
    put_bf16(a->po_base, base, 2048);
    put_bf16(a->po_feat, feat, 2048);
    put_bf16(a->po_prev, prev_lm, 2048);
    a->post.k->run(a->post.in, a->post.out, "voxcoustic post");
    a->po_lm->sync_from_device(a->po_lm->map(), 2048 * 2);
    a->po_fusion->sync_from_device(a->po_fusion->map(), 2048 * 2);
    a->po_stop->sync_from_device(a->po_stop->map(), 8);
    const auto * lo = (const ggml_bf16_t *) a->po_lm->map();
    const auto * fo = (const ggml_bf16_t *) a->po_fusion->map();
    for (int i = 0; i < 2048; ++i) {
        lm[i]     = bf16_to_f32(lo[i].bits);
        fusion[i] = bf16_to_f32(fo[i].bits);
    }
    memcpy(stop, a->po_stop->map(), 2 * sizeof(float));
    return true;
}

bool vox_acoustic_has_prefill_tail(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->prefill_tail_ok;
}

bool vox_acoustic_prefill_tail(vox_acoustic * a_, const float * base, const float * feat,
                               const float * mask, float * lm, float * fusion) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->prefill_tail_ok) return false;
    memcpy(a->pf_base->map(), base, 16 * 2048 * sizeof(float));
    a->pf_base->sync_to_device(a->pf_base->map(), 16 * 2048 * sizeof(float));
    memcpy(a->pf_feat->map(), feat, 16 * 2048 * sizeof(float));
    a->pf_feat->sync_to_device(a->pf_feat->map(), 16 * 2048 * sizeof(float));
    memcpy(a->pf_mask->map(), mask, 16 * sizeof(float));
    a->pf_mask->sync_to_device(a->pf_mask->map(), 16 * sizeof(float));
    a->prefill_tail.k->run(a->prefill_tail.in, a->prefill_tail.out, "voxcoustic prefill tail");
    a->pf_lm->sync_from_device(a->pf_lm->map(), 16 * 2048 * 2);
    a->pf_fusion->sync_from_device(a->pf_fusion->map(), 16 * 2048 * 2);
    const auto * lo = (const ggml_bf16_t *) a->pf_lm->map();
    const auto * fo = (const ggml_bf16_t *) a->pf_fusion->map();
    for (int i = 0; i < 16 * 2048; ++i) {
        lm[i]     = bf16_to_f32(lo[i].bits);
        fusion[i] = bf16_to_f32(fo[i].bits);
    }
    return true;
}

bool vox_acoustic_has_vae_batch(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->vae_batch_ok;
}

int vox_acoustic_vae_batch_frames(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->vae_batch_ok ? a->vae_batch_frames : 0;
}

bool vox_acoustic_vae_batch(vox_acoustic * a_, const float * latents, float * pcm) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->vae_batch_ok) return false;
    const int frames = a->vae_batch_frames;
    put_bf16(a->vae_batch_x, latents, frames * kFeat);
    if (!a->vae_batch_first) {
        for (size_t i = 0; i < a->vae_batch_state.size(); ++i) {
            std::swap(a->vae_batch.in[a->vae_batch.find(a->vae_batch_state_in[i])],
                      a->vae_batch.in[a->vae_batch.find(a->vae_batch_state_out[i])]);
        }
    }
    a->vae_batch_first = false;
    a->vae_batch.k->run(a->vae_batch.in, a->vae_batch.out, "voxcoustic vae_batch");
    const size_t samples = (size_t) frames * 1920;
    a->vae_batch_out->sync_from_device(a->vae_batch_out->map(), samples * 4);
    memcpy(pcm, a->vae_batch_out->map(), samples * 4);
    return true;
}

void vox_acoustic_vae_batch_reset(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->vae_batch_ok) return;
    a->vae_batch_first = true;
    for (size_t i = 0; i < a->vae_batch_state.size(); ++i) {
        memset(a->vae_batch_state[i].first->map(), 0, a->vae_batch_state[i].first->size);
        memset(a->vae_batch_state[i].second->map(), 0, a->vae_batch_state[i].second->size);
    }
}

bool vox_acoustic_locenc(vox_acoustic * a_, const float * x, float * hidden) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->locenc.k) return false;
    put_bf16(a->le_x, x, kPatch * kFeat);
    a->locenc.k->run(a->locenc.in, a->locenc.out, "voxcoustic locenc");
    a->le_out->sync_from_device(a->le_out->map(), kHidden * 2);
    const auto * o = (const ggml_bf16_t *) a->le_out->map();
    for (int i = 0; i < kHidden; ++i) hidden[i] = bf16_to_f32(o[i].bits);
    return true;
}

bool vox_acoustic_has_locenc(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->locenc.k;
}

int vox_acoustic_locenc_hidden(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->locenc.k ? kHidden : 0;
}

bool vox_acoustic_vae(vox_acoustic * a_, const float * patch, float * pcm) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->vae.k) return false;
    put_bf16(a->vae_x, patch, kPatch * kFeat);
    if (!a->vae_first) {
        for (size_t i = 0; i < a->vae_state.size(); ++i) {
            std::swap(a->vae.in[a->vae.find(a->vae_state_in[i])], a->vae.in[a->vae.find(a->vae_state_out[i])]);
        }
    }
    a->vae_first = false;
    a->vae.k->run(a->vae.in, a->vae.out, "voxcoustic vae");
    a->vae_out->sync_from_device(a->vae_out->map(), kVaeSamples * 4);
    memcpy(pcm, a->vae_out->map(), kVaeSamples * 4);
    return true;
}

void vox_acoustic_vae_reset(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a) return;
    a->vae_first = true;
    for (size_t i = 0; i < a->vae_state.size(); ++i) {
        memset(a->vae_state[i].first->map(), 0, a->vae_state[i].first->size);
        memset(a->vae_state[i].second->map(), 0, a->vae_state[i].second->size);
        a->vae_state[i].first->sync_to_device();
        a->vae_state[i].second->sync_to_device();
        a->vae.in[a->vae.find(a->vae_state_in[i])]  = axera_io(a->vae_state[i].first);
        a->vae.in[a->vae.find(a->vae_state_out[i])] = axera_io(a->vae_state[i].second);
    }
}

bool vox_acoustic_has_vae_encoder(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    return a && a->vae_enc_ok;
}

bool vox_acoustic_vae_encode_patch(vox_acoustic * a_, const float * samples, float * latent) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->vae_enc_ok) return false;
    put_bf16(a->vae_enc_x, samples, kVaeEncSamples);
    if (!a->vae_enc_first) {
        for (size_t i = 0; i < a->vae_enc_state.size(); ++i) {
            std::swap(a->vae_enc.in[a->vae_enc.find(a->vae_enc_state_in[i])],
                      a->vae_enc.in[a->vae_enc.find(a->vae_enc_state_out[i])]);
        }
    }
    a->vae_enc_first = false;
    a->vae_enc.k->run(a->vae_enc.in, a->vae_enc.out, "voxcoustic vae encoder");
    a->vae_enc_out->sync_from_device(a->vae_enc_out->map(), kPatch * kFeat * 4);
    memcpy(latent, a->vae_enc_out->map(), kPatch * kFeat * 4);
    return true;
}

void vox_acoustic_vae_encode_reset(vox_acoustic * a_) {
    auto * a = static_cast<acoustic *>(a_);
    if (!a || !a->vae_enc_ok) return;
    a->vae_enc_first = true;
    for (size_t i = 0; i < a->vae_enc_state.size(); ++i) {
        memset(a->vae_enc_state[i].first->map(), 0, a->vae_enc_state[i].first->size);
        memset(a->vae_enc_state[i].second->map(), 0, a->vae_enc_state[i].second->size);
        a->vae_enc_state[i].first->sync_to_device();
        a->vae_enc_state[i].second->sync_to_device();
        a->vae_enc.in[a->vae_enc.find(a->vae_enc_state_in[i])]  = axera_io(a->vae_enc_state[i].first);
        a->vae_enc.in[a->vae_enc.find(a->vae_enc_state_out[i])] = axera_io(a->vae_enc_state[i].second);
    }
}

}  // namespace axera

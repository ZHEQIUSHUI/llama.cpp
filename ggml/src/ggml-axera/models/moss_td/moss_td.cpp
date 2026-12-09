// Axera NPU backend: MOSS-Transcribe-Diarize (0.9B) decoupled adapter.
//
// Three 4-core fused kernels (manifest model "moss_td", context 16384):
//   audio.enc : Whisper 24L + 4x merge + VQAdaptor (BF16), 30s chunk (3000x80 mel -> 375x1024 fp32)
//   prefill   : Qwen3-0.6B 28L MXFP8 prefill256 (runtime loop, 4-phase banks, page-outer BF16 KV)
//   decode    : Qwen3-0.6B 28L MXFP8 decode + fused MXFP8 lm_head (shares 40 row-split banks with prefill)
//
// KV cache layout is page-outer: logical [PAGES, L, 2, 256, 8, 128] BF16 (28 MiB / page).
// Host allocates only ceil(n_ctx / 256) pages from llama.cpp's -c (up to 64 pages = 16384 tokens).

#include "../model.h"
#include "../../core/mx.h"
#include "../../core/params.h"
#include "../../core/quant.h"
#include "../../core/runtime.h"
#include "../../ops/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace axera {
namespace {

constexpr int PG = 256;

// ---- Helpers ----------------------------------------------------------------

std::string base_name(const char * n) {
    const char * a = strchr(n, '#');
    if (!a) {
        return n;
    }
    const char * b = strchr(a + 1, '#');
    return b ? std::string(a + 1, b) : std::string(a + 1);
}

std::vector<float> f32_of(const ggml_tensor * w) {
    std::vector<float> v((size_t) ggml_nelements(w));
    if (w->type == GGML_TYPE_F32) {
        memcpy(v.data(), w->data, v.size() * sizeof(float));
    } else {
        axera_for_rows_f32(w, [&](int64_t r, const float * row) {
            memcpy(&v[(size_t) r * w->ne[0]], row, (size_t) w->ne[0] * sizeof(float));
        });
    }
    return v;
}

void to_bf16(const ggml_tensor * p, ggml_bf16_t * dst) {
    const int64_t K    = p->ne[0];
    const int64_t rows = ggml_nelements(p) / K;
    const auto *  tr   = ggml_get_type_traits(p->type);
    axera_host_pool().run(rows, [&](int64_t r) {
        std::vector<float> f((size_t) K);
        const char *       src = (const char *) p->data + (size_t) r * ggml_row_size(p->type, K);
        if (p->type == GGML_TYPE_F32) {
            memcpy(f.data(), src, (size_t) K * sizeof(float));
        } else {
            tr->to_float(src, f.data(), K);
        }
        ggml_fp32_to_bf16_row(f.data(), dst + (size_t) r * K, K);
    });
    axera_drop_mapped(p);
}

using io_map = std::map<std::string, AX_ENGINE_IO_BUFFER_T>;

void run_named(const kernel & k, const io_map & io, const char * what) {
    std::vector<AX_ENGINE_IO_BUFFER_T> in(k.info->nInputSize), out(k.info->nOutputSize);
    for (int o = 0; o < 2; ++o) {
        auto & bufs = o ? out : in;
        for (size_t i = 0; i < bufs.size(); ++i) {
            const AX_ENGINE_IOMETA_T & m  = o ? k.info->pOutputs[i] : k.info->pInputs[i];
            auto                       it = io.find(m.pName);
            if (it == io.end() || it->second.nSize < m.nSize) {
                GGML_ABORT("axera moss_td: %s: IO %s of %u bytes, %u given\n", what, m.pName, m.nSize,
                           it == io.end() ? 0u : it->second.nSize);
            }
            bufs[i]       = it->second;
            bufs[i].nSize = m.nSize;
        }
    }
    axera_timer tm(what);
    k.run(in, out, what);
}

AX_ENGINE_IO_BUFFER_T cm_io(const axera_cmm & c, size_t bytes = 0) {
    return axera_io(c.get(), c->vir, (uint32_t) (bytes ? bytes : c->size));
}

bool moss_td_audio_graph(const ggml_cgraph * g) {
    bool conv1 = false, norm_post = false;
    for (int i = 0; i < g->n_nodes; i++) {
        for (int s = 0; s < GGML_MAX_SRC && g->nodes[i]->src[s]; ++s) {
            const std::string n = base_name(g->nodes[i]->src[s]->name);
            conv1               = conv1 || n == "a.conv1d.1.weight";
            norm_post           = norm_post || n == "mm.a.norm_post.weight";
        }
    }
    return conv1 && norm_post;
}

// ---- Audio Encoder Adapter (Whisper 24L + 4x merge + VQAdaptor, BF16) -------

class moss_td_audio final : public model {
  public:
    explicit moss_td_audio(const manifest & m) : man(m) {}
    ggml_status compute(ggml_cgraph * g) override;

  private:
    const manifest &                 man;
    std::map<std::string, axera_cmm> w;
    std::map<std::string, axera_cmm> buf;
    const void *                     bound = nullptr;

    axera_cmm & buffer(const std::string & name, size_t bytes, bool zero_on_alloc = false) {
        axera_cmm & b = buf[name];
        if (!b || b->size < bytes) {
            b = axera_cmm_alloc(bytes);
            if (zero_on_alloc) {
                memset(b->vir, 0, bytes);
                b->flush(b->vir, bytes);
            }
        }
        return b;
    }

    void pack_weights(const std::map<std::string, ggml_tensor *> & t, const kernel & k);
};

void moss_td_audio::pack_weights(const std::map<std::string, ggml_tensor *> & t, const kernel & k) {
    axera_timer tm("moss audio weights (host)");
    auto        get = [&](const std::string & n) -> const ggml_tensor * {
        auto it = t.find(n);
        if (it == t.end()) {
            GGML_ABORT("axera moss_td: audio tensor %s not in graph\n", n.c_str());
        }
        return it->second;
    };
    auto alloc_w = [&](const char * name) -> ggml_bf16_t * {
        axera_cmm & c = w[name];
        c             = axera_cmm_alloc(k.in_bytes(name));
        memset(c->vir, 0, c->size);
        return (ggml_bf16_t *) c->vir;
    };

    // Conv1d weights: ggml ne=[KW=3, IC, OC] (C-order [OC][IC][KW]) -> kernel [OC][K_PAD] with tap-major [KW][IC]
    auto pack_conv1d = [&](const char * dst_name, const char * src_name, int64_t k_pad) {
        const ggml_tensor * wt = get(src_name);
        const int64_t       KW = wt->ne[0], IC = wt->ne[1], OC = wt->ne[2];
        GGML_ASSERT(KW == 3 && KW * IC <= k_pad);
        GGML_ASSERT(k.in_bytes(dst_name) == (size_t) OC * (size_t) k_pad * sizeof(ggml_bf16_t));
        ggml_bf16_t *      dst = alloc_w(dst_name);
        const auto *       tr  = ggml_get_type_traits(wt->type);
        const size_t       ic_stride = ggml_row_size(wt->type, KW);
        axera_host_pool().run(OC, [&](int64_t o) {
            std::vector<float> out_row((size_t) k_pad, 0.0f);
            float              taps[3];
            const char *       oc_base = (const char *) wt->data + (size_t) o * wt->nb[2];
            for (int64_t ic = 0; ic < IC; ++ic) {
                const char * p = oc_base + (size_t) ic * ic_stride;
                if (wt->type == GGML_TYPE_F32) {
                    memcpy(taps, p, 3 * sizeof(float));
                } else {
                    tr->to_float(p, taps, KW);
                }
                for (int64_t kw = 0; kw < KW; ++kw) {
                    out_row[(size_t) kw * IC + (size_t) ic] = taps[kw];
                }
            }
            ggml_fp32_to_bf16_row(out_row.data(), dst + (size_t) o * k_pad, k_pad);
        });
        axera_drop_mapped(wt);
    };

    auto pack_tensor = [&](const char * dst_name, const char * src_name) {
        const ggml_tensor * wt  = get(src_name);
        ggml_bf16_t *       dst = alloc_w(dst_name);
        GGML_ASSERT((size_t) ggml_nelements(wt) * sizeof(ggml_bf16_t) <= k.in_bytes(dst_name));
        to_bf16(wt, dst);
    };

    pack_conv1d("w_c1", "a.conv1d.1.weight", 256);
    pack_tensor("b_c1", "a.conv1d.1.bias");
    pack_conv1d("w_c2", "a.conv1d.2.weight", 3072);
    pack_tensor("b_c2", "a.conv1d.2.bias");
    pack_tensor("pos_emb", "a.position_embd.weight");  // first 1500 rows written, 1500..1535 stay 0

    // Determine layer count from ln1w bytes: [L, 1024] bf16
    const int64_t L = (int64_t) (k.in_bytes("ln1w") / (1024 * sizeof(ggml_bf16_t)));
    GGML_ASSERT(L == 24);

    auto pack_layer = [&](const char * dst_name, const char * suffix) {
        ggml_bf16_t * dst = alloc_w(dst_name);
        const size_t  lb  = k.in_bytes(dst_name) / (size_t) L;
        const size_t  le  = lb / sizeof(ggml_bf16_t);
        for (int64_t l = 0; l < L; ++l) {
            const ggml_tensor * wt = get("a.blk." + std::to_string(l) + "." + suffix);
            GGML_ASSERT((size_t) ggml_nelements(wt) == le);
            to_bf16(wt, dst + (size_t) l * le);
        }
    };

    pack_layer("ln1w", "ln1.weight");
    pack_layer("ln1b", "ln1.bias");
    pack_layer("ow", "attn_out.weight");
    pack_layer("ob", "attn_out.bias");
    pack_layer("ln2w", "ln2.weight");
    pack_layer("ln2b", "ln2.bias");
    pack_layer("upw", "ffn_up.weight");
    pack_layer("upb", "ffn_up.bias");
    pack_layer("downw", "ffn_down.weight");
    pack_layer("downb", "ffn_down.bias");

    // qkvw: [L, 3072, 1024] = stack(cat(q, k, v))
    {
        ggml_bf16_t * dst = alloc_w("qkvw");
        const size_t  blk = 1024 * 1024;
        GGML_ASSERT(k.in_bytes("qkvw") == (size_t) L * 3 * blk * sizeof(ggml_bf16_t));
        for (int64_t l = 0; l < L; ++l) {
            const std::string p = "a.blk." + std::to_string(l) + ".";
            to_bf16(get(p + "attn_q.weight"), dst + ((size_t) l * 3 + 0) * blk);
            to_bf16(get(p + "attn_k.weight"), dst + ((size_t) l * 3 + 1) * blk);
            to_bf16(get(p + "attn_v.weight"), dst + ((size_t) l * 3 + 2) * blk);
        }
    }
    // qkvb: [L, 3072] = stack(cat(q_bias, zeros(1024), v_bias))
    {
        ggml_bf16_t * dst = alloc_w("qkvb");
        const size_t  blk = 1024;
        GGML_ASSERT(k.in_bytes("qkvb") == (size_t) L * 3 * blk * sizeof(ggml_bf16_t));
        for (int64_t l = 0; l < L; ++l) {
            const std::string p = "a.blk." + std::to_string(l) + ".";
            to_bf16(get(p + "attn_q.bias"), dst + ((size_t) l * 3 + 0) * blk);
            // middle 1024 (k_bias) already zeroed
            to_bf16(get(p + "attn_v.bias"), dst + ((size_t) l * 3 + 2) * blk);
        }
    }

    pack_tensor("postw", "a.post_ln.weight");
    pack_tensor("postb", "a.post_ln.bias");
    pack_tensor("p1w", "mm.a.mlp.1.weight");
    pack_tensor("p1b", "mm.a.mlp.1.bias");
    pack_tensor("p2w", "mm.a.mlp.2.weight");
    pack_tensor("p2b", "mm.a.mlp.2.bias");
    pack_tensor("pnormw", "mm.a.norm_post.weight");
    pack_tensor("pnormb", "mm.a.norm_post.bias");

    for (auto & [name, c] : w) {
        c->flush();
    }
}

ggml_status moss_td_audio::compute(ggml_cgraph * g) {
    std::map<std::string, ggml_tensor *> t;
    for (int i = 0; i < g->n_nodes; i++) {
        ggml_tensor * node = g->nodes[i];
        t.emplace(base_name(node->name), node);
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
            t.emplace(base_name(node->src[s]->name), node->src[s]);
        }
    }
    GGML_ASSERT(t.count("inp_raw") && t.count("a.blk.0.attn_q.weight"));
    const ggml_tensor * inp = t.at("inp_raw");
    const int64_t       NF  = inp->ne[0];
    const int64_t       MEL = inp->ne[1];
    GGML_ASSERT(inp->type == GGML_TYPE_F32 && ggml_is_contiguous(inp) && MEL == 80 && NF <= 3000);

    const kernel & k = man.get("audio.enc");
    if (bound != t.at("a.blk.0.attn_q.weight")->data) {
        w.clear();
        bound = t.at("a.blk.0.attn_q.weight")->data;
    }
    if (w.empty()) {
        pack_weights(t, k);
    }

    // Transpose mel [80, NF] F32 -> [3000, 80] BF16 (zero-padded if NF < 3000)
    axera_cmm & X = buffer("mel", k.in_bytes("mel"));
    {
        axera_timer   tm("audio mel (host)");
        const float * mel = (const float *) inp->data;
        auto *        x   = (ggml_bf16_t *) X->vir;
        axera_host_pool().run(3000, [&](int64_t f) {
            float row[80] = {};
            if (f < NF) {
                for (int64_t m = 0; m < MEL; ++m) {
                    row[m] = mel[(size_t) m * NF + f];
                }
            }
            ggml_fp32_to_bf16_row(row, x + (size_t) f * MEL, MEL);
        });
        X->flush(X->vir, k.in_bytes("mel"));
    }

    ggml_tensor * out = g->nodes[g->n_nodes - 1];
    GGML_ASSERT(out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) && out->ne[0] == 1024 && out->ne[1] <= 375);
    axera_cmm & O = buffer("out", k.out_bytes("out"));

    io_map io{ { "mel", cm_io(X) }, { "out", cm_io(O) } };
    for (const char * sname : { "xr", "qo", "ko", "vo", "ao" }) {
        io[sname] = cm_io(buffer(sname, k.in_bytes(sname), true));
    }
    for (auto & [name, c] : w) {
        io[name] = cm_io(c);
    }
    run_named(k, io, "audio encoder (npu)");

    const size_t rb = ggml_nbytes(out);
    O->invalidate(O->vir, rb);
    memcpy(out->data, O->vir, rb);
    if (ggml_backend_buffer_is_axera(out->buffer)) {
        ((ggml_backend_axera_buffer_context *) out->buffer->context)->flush(out->data, rb);
    }
    return GGML_STATUS_SUCCESS;
}

// ---- Text Decoder Adapter (Qwen3-0.6B MXFP8, page-outer dynamic -c KV) ------

struct call {
    const kernel *                     k = nullptr;
    std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
};

class moss_td_text final : public model {
  public:
    explicit moss_td_text(const manifest & m) : man(m), prm(m) {}
    ggml_status compute(ggml_cgraph * g) override;

  private:
    const manifest & man;
    params           prm;
    graph_names      names;
    const void *     bound = nullptr;
    int              L = 0, H = 0, NBLK = 0;
    int              kv_pages = 0;
    int64_t          kv_cells = 0;
    size_t           kv_alloc = 0;

    axera_cmm                        KV;
    std::map<std::string, axera_cmm> banks;
    call                             pre, dec;
    axera_cmm                        PX, POS, VALID, POUT, INDPTR, INDICES, LASTLEN, CLOC;
    axera_cmm                        DX, DOUT, COS, SIN, CS, PN, MASK, FNORM, HBUF, LOGITS;

    // Current partial page inputs + kept page-0 inputs (supports server prompt-cache restart inside page 0)
    int64_t                  page_cell = -1;
    std::vector<ggml_bf16_t> page_x, page0_x;
    std::vector<int32_t>     page_p, page0_p;
    output_head              head;

    void      init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node, int L_, int H_);
    axera_cmm bank(const std::map<std::string, ggml_tensor *> & t, const io_desc & d, const rope & rp);
    void      paging(int64_t hist, int64_t write_cell);
    void      prefill(int64_t c0, int n, const ggml_bf16_t * x, const int32_t * p4, std::vector<float> & h, int out0);
    void      decode(int64_t c, int t, const ggml_bf16_t * x, const int32_t * p4, const rope & rp, float * h);
};

axera_cmm moss_td_text::bank(const std::map<std::string, ggml_tensor *> & t, const io_desc & d, const rope & rp) {
    static const std::regex re("b([0-3])_(attn|mlp)_(.+)");
    std::smatch             mt;
    if (!std::regex_match(d.name, mt, re)) {
        GGML_ABORT("axera moss_td: prefill: unexpected input %s\n", d.name.c_str());
    }
    const int                        phase      = std::stoi(mt[1]);
    const bool                       mlp        = mt[2] == "mlp";
    const std::string                n          = mt[3];
    const int                        nb         = (int) d.shape[0];
    GGML_ASSERT(d.bytes % nb == 0);
    axera_cmm                        c          = axera_cmm_alloc(d.bytes);
    const size_t                     bb         = d.bytes / nb;
    const bool                       keep_pages = axera_keep_pages();
    std::vector<const ggml_tensor *> read;
    auto                             T = [&](int il, const char * g) -> ggml_tensor * {
        const std::string nm = "blk." + std::to_string(il) + "." + g;
        if (!t.count(nm)) {
            GGML_ABORT("axera moss_td: %s not in the graph\n", nm.c_str());
        }
        read.push_back(t.at(nm));
        return t.at(nm);
    };
    for (int b = 0; b < nb; ++b) {
        axera_mapped_drop_guard drop(read, !keep_pages);
        const int               il  = 4 * b + phase;
        uint8_t *               dst = (uint8_t *) c->vir + (size_t) b * bb;
        auto                    put = [&](const std::vector<float> & v, float scale = 1.0f) {
            GGML_ASSERT(v.size() * (d.dtype == 3 ? sizeof(float) : sizeof(ggml_bf16_t)) == bb);
            for (size_t i = 0; i < v.size(); ++i) {
                if (d.dtype == 3) {
                    ((float *) dst)[i] = v[i] * scale;
                } else {
                    ((ggml_bf16_t *) dst)[i] = ggml_fp32_to_bf16(v[i] * scale);
                }
            }
        };
        auto fill = [&](float v) {
            put(std::vector<float>(bb / (d.dtype == 3 ? sizeof(float) : sizeof(ggml_bf16_t)), v));
        };
        auto mx8 = [&](const char * g, bool scales) {
            const ggml_tensor * w = T(il, g);
            const int64_t       K = w->ne[0];
            GGML_ASSERT((size_t) ggml_nrows(w) * (scales ? K / AXERA_MX_GROUP : K) == bb);
            axera_for_rows_f32(w, [&](int64_t r, const float * row) {
                thread_local std::vector<uint8_t> q, s;
                q.resize(K);
                s.resize(K / AXERA_MX_GROUP);
                axera_quantize_row_mxfp8_f32(row, q.data(), s.data(), K);
                if (scales) {
                    memcpy(dst + (size_t) r * (K / AXERA_MX_GROUP), s.data(), s.size());
                } else {
                    memcpy(dst + (size_t) r * K, q.data(), q.size());
                }
            });
        };
        if (n == "cos" || n == "sin") {
            const int64_t P = d.shape[1], R = d.shape[2];
            GGML_ASSERT(d.dtype == 3 && (size_t) R == rp.inv_freq.size());
            for (int64_t q = 0; q < P; ++q) {
                for (int64_t i = 0; i < R; ++i) {
                    const double th            = (double) q * rp.freq_scale * rp.inv_freq[i];
                    ((float *) dst)[q * R + i] = (float) (n == "cos" ? std::cos(th) : std::sin(th));
                }
            }
        } else if (n.rfind("w_scale2_", 0) == 0) {
            fill(1.0f);
        } else if (n.rfind("w_zeropoint_", 0) == 0 || n.rfind("w_zp_scale", 0) == 0 || n == "input_permutation") {
            memset(dst, 0, bb);
        } else if (mlp) {
            static const std::map<std::string, const char *> W = { { "1", "ffn_gate.weight" },
                                                                   { "2", "ffn_up.weight" },
                                                                   { "3", "ffn_down.weight" } };
            if (n == "w_norm") {
                put(f32_of(T(il, "ffn_norm.weight")));
            } else if (n.size() == 2 && W.count(n.substr(1))) {
                mx8(W.at(n.substr(1)), false);
            } else if (n.rfind("w_scale", 0) == 0 && W.count(n.substr(7))) {
                mx8(W.at(n.substr(7)), true);
            } else {
                GGML_ABORT("axera moss_td: prefill: unexpected MLP input %s\n", d.name.c_str());
            }
        } else {
            static const std::map<std::string, const char *> W = { { "q", "attn_q.weight" },
                                                                   { "k", "attn_k.weight" },
                                                                   { "v", "attn_v.weight" },
                                                                   { "o", "attn_output.weight" } };
            const std::string                                p = n.substr(n.rfind('_') + 1);
            if (n == "w_norm_attn") {
                put(f32_of(T(il, "attn_norm.weight")));
            } else if (n == "w_norm_q") {
                put(f32_of(T(il, "attn_q_norm.weight")), 1.0f / std::sqrt((float) d.shape.back()));
            } else if (n == "w_norm_k") {
                put(f32_of(T(il, "attn_k_norm.weight")));
            } else if (W.count(p) && (n == "w_" + p || n == "w_scale_" + p)) {
                mx8(W.at(p), n != "w_" + p);
            } else {
                GGML_ABORT("axera moss_td: prefill: unexpected attention input %s\n", d.name.c_str());
            }
        }
    }
    c->flush();
    if (keep_pages) {
        for (const ggml_tensor * w : read) {
            axera_drop_mapped(w);
        }
    }
    return c;
}

void moss_td_text::init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node, int L_, int H_) {
    L = L_;
    H = H_;
    GGML_ASSERT(L % 4 == 0);
    const kernel & pk = man.get("prefill");
    const kernel & dk = man.get("decode");

    const io_desc * pkv = nullptr;
    for (const auto & d : pk.desc->in) {
        pkv = d.name == "b0_kv" ? &d : pkv;
    }
    const io_desc * dkv = nullptr;
    for (const auto & d : dk.desc->in) {
        dkv = d.name == "kv" ? &d : dkv;
    }
    // Page-outer layout: prefill [PAGES * L, 2, PG, 8, 128], decode [PAGES, L, 2, PG, 8, 128]
    GGML_ASSERT(pkv && dkv && pkv->bytes == dkv->bytes);
    GGML_ASSERT(dkv->shape.size() == 6 && dkv->shape[1] == L && dkv->shape[3] == PG);
    NBLK = (int) dkv->shape[0];
    GGML_ASSERT(pkv->shape[0] == (int64_t) NBLK * L && (int64_t) NBLK * PG == man.context);
    GGML_ASSERT(pk.in_bytes("x") == (size_t) PG * H * sizeof(ggml_bf16_t) &&
                dk.in_bytes("x") == (size_t) H * sizeof(ggml_bf16_t) &&
                pk.in_bytes("position_ids") == (size_t) PG * sizeof(int32_t));

    // Dynamic KV allocation from -c (or GGML_AXERA_KV_PAGES)
    kv_pages = NBLK;
    if (const int64_t cells = axera_kv_cells(); cells > 0) {
        kv_pages = (int) std::max<int64_t>(1, std::min<int64_t>(NBLK, (cells + PG - 1) / PG));
    }
    if (const char * e = getenv("GGML_AXERA_KV_PAGES")) {
        kv_pages = std::max(1, std::min(NBLK, atoi(e)));
    }
    kv_cells = (int64_t) kv_pages * PG;
    kv_alloc = (pkv->bytes / (size_t) NBLK) * (size_t) kv_pages;

    KV      = axera_cmm_alloc(kv_alloc);
    PX      = axera_cmm_alloc(pk.in_bytes("x"));
    POUT    = axera_cmm_alloc(pk.out_bytes("output"));
    POS     = axera_cmm_alloc(pk.in_bytes("position_ids"));
    VALID   = axera_cmm_alloc(sizeof(int32_t));
    INDPTR  = axera_cmm_alloc(2 * sizeof(int32_t));
    INDICES = axera_cmm_alloc((size_t) NBLK * sizeof(int32_t));
    LASTLEN = axera_cmm_alloc(sizeof(int32_t));
    CLOC    = axera_cmm_alloc(2 * sizeof(int32_t));
    // Page-outer indices: page p starts at flat slot p * L
    for (int p = 0; p < NBLK; ++p) {
        ((int32_t *) INDICES->vir)[p] = p * L;
    }
    INDICES->flush();
    page_cell = -1;
    page_x.clear();
    page_p.clear();
    page0_x.clear();
    page0_p.clear();

    const rope  rp(rope_node, names.find("inp_pos"), 1);
    axera_timer tb("init: banks");
    banks.clear();
    banks["final_norm"] = axera_cmm_alloc(pk.in_bytes("final_norm"));
    for (size_t i = 0; i < pk.in_bytes("final_norm") / sizeof(ggml_bf16_t); ++i) {
        ((ggml_bf16_t *) banks["final_norm"]->vir)[i] = ggml_fp32_to_bf16(1.0f);
    }
    banks["final_norm"]->flush();

    // Prefill bindings
    pre   = {};
    pre.k = &pk;
    for (const auto & d : pk.desc->in) {
        const std::string & n = d.name;
        const axera_cmm *   b = n == "x" ? &PX : n == "position_ids" ? &POS : n == "valid_tokens" ? &VALID :
                                n == "indptr" ? &INDPTR : n == "indices" ? &INDICES : n == "last_page_len" ? &LASTLEN :
                                n == "cache_location" ? &CLOC : n == "b0_kv" ? &KV : nullptr;
        if (!b) {
            auto it = banks.find(n);
            b       = it != banks.end() ? &it->second : &(banks[n] = bank(t, d, rp));
        }
        GGML_ASSERT((*b)->size >= (n == "b0_kv" ? kv_alloc : d.bytes));
        pre.in.push_back(axera_io(b->get(), (char *) (*b)->vir, (uint32_t) d.bytes));
    }
    GGML_ASSERT(pk.desc->out.size() == 1 && pk.desc->out[0].name == "output");
    pre.out.push_back(axera_io(POUT, pk.desc->out[0].bytes));

    // Decode bindings (shares 40 k_b* banks with prefill, dynamic KV pool, fused lm_head)
    dec    = {};
    dec.k  = &dk;
    LOGITS = {};
    bool head_in = false;
    for (const auto & d : dk.desc->out) {
        head_in = head_in || d.name == "logits";
    }
    const uint32_t csb = dk.in_bytes("cs");
    DX                 = axera_cmm_alloc(dk.in_bytes("x"));
    DOUT               = axera_cmm_alloc(dk.out_bytes("out"));
    COS                = axera_cmm_alloc(csb / 2);
    SIN                = axera_cmm_alloc(csb / 2);
    CS                 = axera_cmm_alloc(csb);
    PN                 = axera_cmm_alloc(3 * sizeof(int32_t));
    MASK               = axera_cmm_alloc(dk.in_bytes("mask"));
    HBUF               = axera_cmm_alloc(dk.in_bytes("hbuf"));
    FNORM              = axera_cmm_alloc(dk.in_bytes("fnorm"));
    GGML_ASSERT(dk.in_bytes("pn") == 3 * sizeof(int32_t) &&
                dk.in_bytes("mask") == (size_t) man.context * sizeof(ggml_bf16_t) &&
                dk.in_bytes("fnorm") == (size_t) H * sizeof(ggml_bf16_t) &&
                csb / sizeof(ggml_bf16_t) == 2 * rp.inv_freq.size());
    const std::vector<float> fn = head_in ? f32_of(t.at("output_norm.weight")) : std::vector<float>(H, 1.0f);
    ggml_fp32_to_bf16_row(fn.data(), (ggml_bf16_t *) FNORM->vir, H);
    FNORM->flush();

    std::vector<std::string> packs;
    for (const auto & d : dk.desc->in) {
        if (dk.desc->packs.count(d.name)) {
            packs.push_back(d.name);
        }
    }
    const std::vector<const axera_cmm *>     built = prm.pack_all(t, *dk.desc, packs, 0);
    std::map<std::string, const axera_cmm *> by_name;
    for (size_t i = 0; i < packs.size(); ++i) {
        by_name[packs[i]] = built[i];
    }
    for (const auto & d : dk.desc->in) {
        const std::string & n = d.name;
        if (dk.desc->packs.count(n)) {
            dec.in.push_back(axera_io(*by_name.at(n), d.bytes));
            continue;
        }
        if (n.rfind("k_", 0) == 0) {
            auto it = banks.find(n.substr(2));
            if (it == banks.end() || it->second->size != d.bytes) {
                GGML_ABORT("axera moss_td: decode bank %s mismatch\n", n.c_str());
            }
            dec.in.push_back(axera_io(it->second.get(), (char *) it->second->vir, (uint32_t) d.bytes));
            continue;
        }
        const axera_cmm * b = n == "x" ? &DX : n == "cs" ? &CS : n == "pn" ? &PN : n == "mask" ? &MASK :
                              n == "kv" ? &KV : n == "fnorm" ? &FNORM : n == "hbuf" ? &HBUF : nullptr;
        if (!b) {
            GGML_ABORT("axera moss_td: decode: unexpected input %s\n", n.c_str());
        }
        GGML_ASSERT((*b)->size >= (n == "kv" ? kv_alloc : d.bytes));
        dec.in.push_back(axera_io(b->get(), (char *) (*b)->vir, (uint32_t) d.bytes));
    }
    for (const auto & d : dk.desc->out) {
        if (d.name == "logits") {
            LOGITS = axera_cmm_alloc(d.bytes);
        }
        dec.out.push_back(axera_io(d.name == "logits" ? LOGITS : DOUT, d.bytes));
    }
    prm.release({ &dec.in });

    size_t bb = 0;
    for (const auto & [n, b] : banks) {
        bb += b->size;
    }
    GGML_LOG_INFO("axera moss_td: %d layers, banks %.2f GiB, KV cache %.2f GiB (%d/%d pages, %lld cells)\n", L,
                  bb / 1073741824.0, KV->size / 1073741824.0, kv_pages, NBLK, (long long) kv_cells);
}

void moss_td_text::paging(int64_t hist, int64_t write_cell) {
    const int64_t pages          = (hist + PG - 1) / PG;
    ((int32_t *) INDPTR->vir)[0] = 0;
    ((int32_t *) INDPTR->vir)[1] = (int32_t) pages;
    *(int32_t *) LASTLEN->vir    = (int32_t) (pages ? hist - (pages - 1) * PG : 0);
    // Page-outer cache_location: [write_page * L, offset]
    ((int32_t *) CLOC->vir)[0]   = (int32_t) ((write_cell / PG) * L);
    ((int32_t *) CLOC->vir)[1]   = (int32_t) (write_cell % PG);
    for (const axera_cmm * b : { &INDPTR, &LASTLEN, &CLOC }) {
        (*b)->flush();
    }
}

void moss_td_text::prefill(int64_t c0, int n, const ggml_bf16_t * x, const int32_t * p4, std::vector<float> & h, int out0) {
    GGML_ASSERT(c0 % PG == 0 && c0 + n <= kv_cells);
    for (int r0 = 0; r0 < n; r0 += PG) {
        const int     v    = std::min(PG, n - r0);
        const int64_t cell = c0 + r0;
        memcpy(PX->vir, x + (size_t) r0 * H, (size_t) v * H * sizeof(ggml_bf16_t));
        memset((ggml_bf16_t *) PX->vir + (size_t) v * H, 0, (size_t) (PG - v) * H * sizeof(ggml_bf16_t));
        PX->flush();
        auto * pp = (int32_t *) POS->vir;
        for (int r = 0; r < PG; ++r) {
            pp[r] = r < v ? p4[(size_t) (r0 + r) * 4] : 0;
        }
        POS->flush();
        paging(cell, cell);
        *(int32_t *) VALID->vir = v;
        VALID->flush();
        {
            axera_timer tl("prefill (page)");
            pre.k->run(pre.in, pre.out, "prefill");
        }
        POUT->invalidate(POUT->vir, (size_t) v * H * sizeof(ggml_bf16_t));
        axera_host_pool().run(v - std::max(0, out0 - r0), [&](int64_t i) {
            const int r = std::max(0, out0 - r0) + (int) i;
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) POUT->vir + (size_t) r * H,
                                  h.data() + (size_t) (r0 + r - out0) * H, H);
        });
        if (cell == 0) {
            page0_x.assign(x + (size_t) r0 * H, x + (size_t) (r0 + v) * H);
            page0_p.assign(p4 + (size_t) r0 * 4, p4 + (size_t) (r0 + v) * 4);
        }
        page_cell = v < PG ? cell : cell + PG;
        page_x.assign(x + (size_t) r0 * H, x + (size_t) (r0 + (v < PG ? v : 0)) * H);
        page_p.assign(p4 + (size_t) r0 * 4, p4 + (size_t) (r0 + (v < PG ? v : 0)) * 4);
    }
}

void moss_td_text::decode(int64_t c, int t, const ggml_bf16_t * x, const int32_t * p4, const rope & rp, float * h) {
    GGML_ASSERT(c < kv_cells);
    memcpy(DX->vir, x, (size_t) H * sizeof(ggml_bf16_t));
    DX->flush();
    rp.rows(t, 1, COS.get(), SIN.get());
    const size_t half = CS->size / 2;
    memcpy(CS->vir, COS->vir, half);
    memcpy((char *) CS->vir + half, SIN->vir, half);
    CS->flush();
    // Page-outer krow_base = (c / PG) * L * 2 * PG + (c % PG)
    ((int32_t *) PN->vir)[0] = (int32_t) c;
    ((int32_t *) PN->vir)[1] = (int32_t) (c / PG + 1);
    ((int32_t *) PN->vir)[2] = (int32_t) ((c / PG) * L * 2 * PG + c % PG);
    PN->flush();
    auto *         m    = (ggml_bf16_t *) MASK->vir;
    const int64_t  w    = (c / PG + 1) * PG;
    const uint16_t ninf = ggml_fp32_to_bf16(-3e38f).bits;
    for (int64_t i = 0; i < w; ++i) {
        m[i].bits = i <= c ? 0 : ninf;
    }
    MASK->flush(MASK->vir, (size_t) w * sizeof(ggml_bf16_t));
    {
        axera_timer tl("layers (decode)");
        dec.k->run(dec.in, dec.out, "decode");
    }
    DOUT->invalidate(DOUT->vir, (size_t) H * sizeof(ggml_bf16_t));
    ggml_bf16_to_fp32_row((const ggml_bf16_t *) DOUT->vir, h, H);
    if (c % PG == 0) {
        page_cell = c;
        page_x.clear();
        page_p.clear();
    }
    page_x.insert(page_x.end(), x, x + H);
    page_p.insert(page_p.end(), p4, p4 + 4);
    if (c < PG) {
        if ((int64_t) (page0_x.size() / H) == c) {
            page0_x.insert(page0_x.end(), x, x + H);
            page0_p.insert(page0_p.end(), p4, p4 + 4);
        }
    }
}

ggml_status moss_td_text::compute(ggml_cgraph * g) {
    const auto &  t       = names.of(g);
    ggml_tensor * norm0   = names.find("attn_norm-0");
    ggml_tensor * logits  = graph_head(names);
    ggml_tensor * inp_pos = names.find("inp_pos");
    if (!norm0 || !inp_pos || (!logits && !names.find("result_norm"))) {
        GGML_LOG_ERROR("axera moss_td: a graph of %d nodes that is not the whole model (-ngl 99)\n", g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    ggml_tensor * x0 = norm0;
    while (x0 && x0->op != GGML_OP_RMS_NORM) {
        x0 = x0->src[0];
    }
    GGML_ASSERT(x0 && x0->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(x0->src[0]));
    if (x0->src[0]->op != GGML_OP_NONE) {
        int n0 = 0;
        while (n0 < g->n_nodes && g->nodes[n0] != x0) {
            ++n0;
        }
        cpu_compute(g, g->nodes, n0, "input (cpu)");
    }
    x0           = x0->src[0];
    const int H_ = (int) x0->ne[0], T = (int) x0->ne[1];
    int       L_ = 0;
    while (t.count("blk." + std::to_string(L_) + ".attn_norm.weight")) {
        ++L_;
    }
    const ggml_tensor * rope_node = nullptr;
    for (int i = 0; i < g->n_nodes && !rope_node; i++) {
        rope_node = g->nodes[i]->op == GGML_OP_ROPE ? g->nodes[i] : nullptr;
    }
    GGML_ASSERT(rope_node && "axera moss_td: no ROPE node in the graph");
    const ggml_tensor * w0 = t.at("blk.0.attn_norm.weight");
    if (bound != w0->data || L_ != L) {
        init(t, rope_node, L_, H_);
        bound = w0->data;
    }
    const ggml_tensor * k_idxs = names.find("attn_inp_k_idxs");
    const ggml_tensor * kqm    = names.find("attn_inp_kq_mask");
    GGML_ASSERT(k_idxs && k_idxs->type == GGML_TYPE_I64 && k_idxs->ne[0] == T && kqm);
    const kv_view        kv(k_idxs, kqm, kv_cells, PG);
    const int32_t *      pos = (const int32_t *) inp_pos->data;
    const bool           mr  = inp_pos->ne[0] == 4 * (int64_t) T;
    std::vector<int32_t> pb((size_t) T * 4);
    for (int r = 0; r < T; ++r) {
        for (int s = 0; s < 4; ++s) {
            pb[(size_t) r * 4 + s] = mr ? pos[(size_t) s * T + r] : pos[r];
        }
    }
    std::vector<ggml_bf16_t> xb((size_t) T * H);
    axera_host_pool().run(T, [&](int64_t r) {
        ggml_fp32_to_bf16_row((const float *) ((const char *) x0->data + (size_t) r * x0->nb[1]),
                              xb.data() + (size_t) r * H, H);
    });
    std::vector<float> h((size_t) T * H);
    axera_timer        tm_all(T > 1 ? "graph (prompt)" : "graph (decode)");
    const rope         rp(rope_node, inp_pos, T);

    const bool group_head = logits && LOGITS && logits->ne[1] > 0;
    auto       sees       = [&](int t_idx, int64_t c) {
        const char * row = (const char *) kqm->data +
                           (kqm->ne[3] == 1 ? t_idx * kqm->nb[1] :
                                              (t_idx / kqm->ne[1]) * kqm->nb[3] + (t_idx % kqm->ne[1]) * kqm->nb[1]);
        const float v = kqm->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *) row)[c]) :
                                                     ((const float *) row)[c];
        return v > -1e30f;
    };

    std::vector<char> normed(T, 0);
    for (int it = 0; it < T;) {
        int64_t first = kv.cell_of(it);
        while (first > 0 && sees(it, first - 1)) {
            --first;
        }
        int run = 1;
        while (it + run < T && kv.stream_of(it + run) == kv.stream_of(it) &&
               kv.cell_of(it + run) == kv.cell_of(it) + run &&
               (first == kv.cell_of(it + run) || sees(it + run, first))) {
            ++run;
        }
        const int64_t c0 = kv.cell_of(it) - first;
        if (c0 + run > kv_cells) {
            GGML_LOG_ERROR("axera moss_td: cells %lld..%lld exceed allocated KV capacity %lld (-c)\n",
                           (long long) c0, (long long) (c0 + run - 1), (long long) kv_cells);
            return GGML_STATUS_FAILED;
        }
        if (run == 1 && c0 > 0) {
            decode(c0, it, xb.data() + (size_t) it * H, pb.data() + (size_t) it * 4, rp, h.data() + (size_t) it * H);
            normed[it] = LOGITS ? 1 : 0;
            ++it;
            continue;
        }
        if (group_head && it + run == T && run > 1) {
            --run;
        }
        const int64_t s0 = c0 - c0 % PG;
        const int     k  = (int) (c0 - s0);
        if (k > 0) {
            if (page_cell != s0 || (int) (page_x.size() / H) < k) {
                if (s0 == 0 && (int) (page0_x.size() / H) >= k) {
                    page_cell = 0;
                    page_x    = page0_x;
                    page_p    = page0_p;
                } else {
                    GGML_LOG_ERROR("axera moss_td: batch from cell %lld inside a page whose inputs are not kept\n",
                                   (long long) c0);
                    return GGML_STATUS_FAILED;
                }
            }
        }
        page_x.resize((size_t) k * H);
        page_p.resize((size_t) k * 4);
        std::vector<ggml_bf16_t> xs(page_x.begin(), page_x.begin() + (size_t) k * H);
        std::vector<int32_t>     ps(page_p.begin(), page_p.begin() + (size_t) k * 4);
        xs.insert(xs.end(), xb.begin() + (size_t) it * H, xb.begin() + (size_t) (it + run) * H);
        ps.insert(ps.end(), pb.begin() + (size_t) it * 4, pb.begin() + (size_t) (it + run) * 4);
        std::vector<float> hr((size_t) run * H);
        prefill(s0, k + run, xs.data(), ps.data(), hr, k);
        memcpy(h.data() + (size_t) it * H, hr.data(), hr.size() * sizeof(float));
        it += run;
    }

    if (!logits) {
        output_norm(names, h, T);
    } else if (logits->ne[1] == 0) {
        // Prompt chunk whose logits nobody reads (mtmd audio/text chunk before final token)
    } else if (group_head) {
        GGML_ASSERT(logits->type == GGML_TYPE_F32 && (size_t) logits->ne[0] * sizeof(float) == LOGITS->size);
        head.bind_cpu(logits->src[0]);
        LOGITS->invalidate();
        head.run(g, names, h, T, &normed, normed[T - 1] ? (const float *) LOGITS->vir : nullptr);
    } else {
        head.bind_cpu(logits->src[0]);
        head.run(g, names, h, T);
    }
    return GGML_STATUS_SUCCESS;
}

// ---- Composite MOSS-TD Model (audio encoder + text decoder) -----------------

class moss_td_composite final : public model {
  public:
    moss_td_composite(const manifest & m) : text(m), audio(m), has_audio(m.kernels.count("audio.enc") > 0) {}

    ggml_status compute(ggml_cgraph * g) override {
        if (g != last || g->n_nodes != n) {
            last = g;
            n    = g->n_nodes;
            cur  = (has_audio && moss_td_audio_graph(g)) ? (model *) &audio : (model *) &text;
        }
        return cur->compute(g);
    }

  private:
    moss_td_text        text;
    moss_td_audio       audio;
    bool                has_audio = false;
    const ggml_cgraph * last      = nullptr;
    int                 n         = 0;
    model *             cur       = nullptr;
};

}  // namespace

std::shared_ptr<model> make_moss_td(const manifest & m) {
    return std::make_shared<moss_td_composite>(m);
}

}  // namespace axera

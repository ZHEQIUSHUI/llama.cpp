// Axera NPU backend: Fun-ASR-Nano-2512 audio encoder + adaptor (projector fun_asr_nano)
//
// Runs the manifest's `audio.enc` kernel (ax-dsl-kernels models/fun_asr_nano/encoder/audio_kernel.py):
//   Input:  feat [512, 560] BF16, vmask [512] BF16, kmask [512] BF16 + BF16 weight banks in CMM
//   Output: out  [512, 1024] FP32 -> first `n_aud` rows copied to graph output [1024, n_aud] FP32

#include "../model.h"
#include "../../core/runtime.h"
#include "../../ops/ops.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace axera {
namespace {

void to_bf16(const ggml_tensor * p, ggml_bf16_t * dst) {
    const int64_t K = p->ne[0], rows = ggml_nelements(p) / K;
    const auto *  tr = ggml_get_type_traits(p->type);
    axera_host_pool().run(rows, [&](int64_t r) {
        std::vector<float> f(K);
        const char *       src = (const char *) p->data + r * ggml_row_size(p->type, K);
        if (p->type == GGML_TYPE_F32) {
            memcpy(f.data(), src, K * sizeof(float));
        } else {
            tr->to_float(src, f.data(), K);
        }
        ggml_fp32_to_bf16_row(f.data(), dst + r * K, K);
    });
    axera_drop_mapped(p);
}

void to_bf16_pad_cols(const ggml_tensor * p, ggml_bf16_t * dst, int64_t K_pad) {
    const int64_t K = p->ne[0], rows = ggml_nelements(p) / K;
    GGML_ASSERT(K <= K_pad);
    const auto * tr = ggml_get_type_traits(p->type);
    axera_host_pool().run(rows, [&](int64_t r) {
        std::vector<float> f(K_pad, 0.0f);
        const char *       src = (const char *) p->data + r * ggml_row_size(p->type, K);
        if (p->type == GGML_TYPE_F32) {
            memcpy(f.data(), src, K * sizeof(float));
        } else {
            tr->to_float(src, f.data(), K);
        }
        ggml_fp32_to_bf16_row(f.data(), dst + r * K_pad, K_pad);
    });
    axera_drop_mapped(p);
}

std::string base_name(const char * n) {
    const char * a = strchr(n, '#');
    if (!a) {
        return n;
    }
    const char * b = strchr(a + 1, '#');
    return b ? std::string(a + 1, b) : std::string(a + 1);
}

using io_map = std::map<std::string, AX_ENGINE_IO_BUFFER_T>;

void run_kernel(const kernel & k, const io_map & io, const char * what) {
    std::vector<AX_ENGINE_IO_BUFFER_T> in(k.info->nInputSize), out(k.info->nOutputSize);
    for (int o = 0; o < 2; ++o) {
        auto & bufs = o ? out : in;
        for (size_t i = 0; i < bufs.size(); ++i) {
            const AX_ENGINE_IOMETA_T & m  = o ? k.info->pOutputs[i] : k.info->pInputs[i];
            auto                       it = io.find(m.pName);
            if (it == io.end() || it->second.nSize < m.nSize) {
                GGML_ABORT("axera fun_asr_nano: %s: IO %s of %u bytes, %u given\n", what, m.pName, m.nSize,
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

class fun_asr_nano_audio final : public model {
  public:
    explicit fun_asr_nano_audio(const manifest & m) : man(m) {}
    ggml_status compute(ggml_cgraph * g) override;

  private:
    const manifest &                 man;
    std::map<std::string, axera_cmm> w;
    std::map<std::string, axera_cmm> buf;
    const void *                     bound = nullptr;

    axera_cmm & buffer(const std::string & name, size_t bytes) {
        axera_cmm & b = buf[name];
        if (!b || b->size < bytes) {
            b = axera_cmm_alloc(bytes);
        }
        return b;
    }
    void load_weights(const std::map<std::string, ggml_tensor *> & t, const kernel & k);
};

void fun_asr_nano_audio::load_weights(const std::map<std::string, ggml_tensor *> & t, const kernel & k) {
    auto get = [&](const std::string & n) {
        auto it = t.find(n);
        if (it == t.end()) {
            GGML_ABORT("axera fun_asr_nano: tensor %s not in the graph\n", n.c_str());
        }
        return it->second;
    };
    auto alloc_in = [&](const char * name) -> ggml_bf16_t * {
        axera_cmm & c = w[name];
        c             = axera_cmm_alloc(k.in_bytes(name));
        return (ggml_bf16_t *) c->vir;
    };
    auto copy_one = [&](const char * name, const char * src) {
        const ggml_tensor * p = get(src);
        GGML_ASSERT(k.in_bytes(name) == (size_t) ggml_nelements(p) * sizeof(ggml_bf16_t));
        to_bf16(p, alloc_in(name));
    };

    axera_timer tm("fun_asr_nano weights (host)");

    // enc0
    copy_one("e0_ln1w", "a.enc0.ln1.weight");
    copy_one("e0_ln1b", "a.enc0.ln1.bias");
    {
        const ggml_tensor * p = get("a.enc0.attn_qkv.weight"); // [560, 1536] -> pad to [576, 1536]
        const int64_t K_pad = 576;
        GGML_ASSERT(k.in_bytes("e0_qkvw") == (size_t) p->ne[1] * (size_t) K_pad * sizeof(ggml_bf16_t));
        to_bf16_pad_cols(p, alloc_in("e0_qkvw"), K_pad);
    }
    copy_one("e0_qkvb",  "a.enc0.attn_qkv.bias");
    copy_one("e0_fsmnw", "a.enc0.fsmn.weight");
    copy_one("e0_ow",    "a.enc0.attn_out.weight");
    copy_one("e0_ob",    "a.enc0.attn_out.bias");
    copy_one("e0_ln2w",  "a.enc0.ln2.weight");
    copy_one("e0_ln2b",  "a.enc0.ln2.bias");
    copy_one("e0_upw",   "a.enc0.ffn_up.weight");
    copy_one("e0_upb",   "a.enc0.ffn_up.bias");
    copy_one("e0_downw", "a.enc0.ffn_down.weight");
    copy_one("e0_downb", "a.enc0.ffn_down.bias");

    // 69 stacked SAN-M layers (49 encoders + 20 tp_encoders)
    int L = 0;
    while (t.count("a.blk." + std::to_string(L) + ".ln1.weight")) {
        ++L;
    }
    auto stack_sanm = [&](const char * name, const char * suffix) {
        ggml_bf16_t * d   = alloc_in(name);
        ggml_bf16_t * end = d + k.in_bytes(name) / sizeof(ggml_bf16_t);
        for (int il = 0; il < L; ++il) {
            const ggml_tensor * p = get("a.blk." + std::to_string(il) + "." + suffix);
            to_bf16(p, d);
            d += ggml_nelements(p);
        }
        GGML_ASSERT(d == end);
    };
    stack_sanm("ln1w",  "ln1.weight");
    stack_sanm("ln1b",  "ln1.bias");
    stack_sanm("qkvw",  "attn_qkv.weight");
    stack_sanm("qkvb",  "attn_qkv.bias");
    stack_sanm("fsmnw", "fsmn.weight");
    stack_sanm("ow",    "attn_out.weight");
    stack_sanm("ob",    "attn_out.bias");
    stack_sanm("ln2w",  "ln2.weight");
    stack_sanm("ln2b",  "ln2.bias");
    stack_sanm("upw",   "ffn_up.weight");
    stack_sanm("upb",   "ffn_up.bias");
    stack_sanm("downw", "ffn_down.weight");
    stack_sanm("downb", "ffn_down.bias");

    // after_ln, tp_ln, adaptor linear1/linear2
    copy_one("after_lnw", "a.after_ln.weight");
    copy_one("after_lnb", "a.after_ln.bias");
    copy_one("tp_lnw",    "a.tp_ln.weight");
    copy_one("tp_lnb",    "a.tp_ln.bias");
    copy_one("adp_l1w",   "mm.a.mlp.1.weight");
    copy_one("adp_l1b",   "mm.a.mlp.1.bias");
    copy_one("adp_l2w",   "mm.a.mlp.2.weight");
    copy_one("adp_l2b",   "mm.a.mlp.2.bias");

    // 2 stacked adaptor transformer blocks
    int LA = 0;
    while (t.count("mm.a.blk." + std::to_string(LA) + ".ln1.weight")) {
        ++LA;
    }
    auto stack_adp = [&](const char * name, const char * suffix) {
        ggml_bf16_t * d   = alloc_in(name);
        ggml_bf16_t * end = d + k.in_bytes(name) / sizeof(ggml_bf16_t);
        for (int il = 0; il < LA; ++il) {
            const std::string pfx = "mm.a.blk." + std::to_string(il) + ".";
            if (strcmp(suffix, "attn_qkv.weight") == 0 || strcmp(suffix, "attn_qkv.bias") == 0) {
                const char * wb = strchr(suffix, '.') + 1;
                for (const char * part : { "attn_q.", "attn_k.", "attn_v." }) {
                    const ggml_tensor * p = get(pfx + part + wb);
                    to_bf16(p, d);
                    d += ggml_nelements(p);
                }
            } else {
                const ggml_tensor * p = get(pfx + suffix);
                to_bf16(p, d);
                d += ggml_nelements(p);
            }
        }
        GGML_ASSERT(d == end);
    };
    stack_adp("adp_ln1w",  "ln1.weight");
    stack_adp("adp_ln1b",  "ln1.bias");
    stack_adp("adp_qkvw",  "attn_qkv.weight");
    stack_adp("adp_qkvb",  "attn_qkv.bias");
    stack_adp("adp_ow",    "attn_out.weight");
    stack_adp("adp_ob",    "attn_out.bias");
    stack_adp("adp_ln2w",  "ln2.weight");
    stack_adp("adp_ln2b",  "ln2.bias");
    stack_adp("adp_upw",   "ffn_up.weight");
    stack_adp("adp_upb",   "ffn_up.bias");
    stack_adp("adp_downw", "ffn_down.weight");
    stack_adp("adp_downb", "ffn_down.bias");

    for (auto & [name, c] : w) {
        c->flush();
    }
}

ggml_status fun_asr_nano_audio::compute(ggml_cgraph * g) {
    std::map<std::string, ggml_tensor *> t;
    for (int i = 0; i < g->n_nodes; ++i) {
        ggml_tensor * node = g->nodes[i];
        t.emplace(base_name(node->name), node);
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
            t.emplace(base_name(node->src[s]->name), node->src[s]);
        }
    }
    GGML_ASSERT(t.count("inp_raw") && t.count("a.enc0.attn_qkv.weight"));

    const ggml_tensor * inp = t.at("inp_raw");
    const int64_t       IN_DIM = inp->ne[0]; // 560
    const int64_t       T_LFR  = inp->ne[1];
    GGML_ASSERT(inp->type == GGML_TYPE_F32 && ggml_is_contiguous(inp) && IN_DIM == 560 && T_LFR > 0);

    const kernel & k = man.get("audio.enc");
    const int64_t  P = (int64_t) (k.in_bytes("feat") / ((size_t) IN_DIM * sizeof(ggml_bf16_t)));
    if (T_LFR > P) {
        GGML_ABORT("axera fun_asr_nano: T_lfr=%lld exceeds kernel P=%lld (lower FUNASR_CHUNK_SEC)\n",
                   (long long) T_LFR, (long long) P);
    }

    if (bound != t.at("a.enc0.attn_qkv.weight")->data) {
        w.clear();
        bound = t.at("a.enc0.attn_qkv.weight")->data;
    }
    if (w.empty()) {
        load_weights(t, k);
    }

    // feat [P, 560] BF16, zero-padded beyond T_LFR
    axera_cmm & X = buffer("feat", k.in_bytes("feat"));
    {
        const float * src = (const float *) inp->data;
        auto *        dst = (ggml_bf16_t *) X->vir;
        ggml_fp32_to_bf16_row(src, dst, T_LFR * IN_DIM);
        if (T_LFR < P) {
            memset(dst + T_LFR * IN_DIM, 0, (size_t) (P - T_LFR) * (size_t) IN_DIM * sizeof(ggml_bf16_t));
        }
        X->flush();
    }

    // vmask [P] BF16 (1.0 valid, 0.0 pad) & kmask [P] BF16 (0.0 valid, -1e4f pad)
    axera_cmm & VM = buffer("vmask", k.in_bytes("vmask"));
    axera_cmm & KM = buffer("kmask", k.in_bytes("kmask"));
    GGML_ASSERT(k.in_bytes("vmask") == (size_t) P * sizeof(ggml_bf16_t));
    GGML_ASSERT(k.in_bytes("kmask") == (size_t) P * sizeof(ggml_bf16_t));
    auto * vm = (ggml_bf16_t *) VM->vir;
    auto * km = (ggml_bf16_t *) KM->vir;
    for (int64_t r = 0; r < P; ++r) {
        vm[r] = ggml_fp32_to_bf16(r < T_LFR ? 1.0f : 0.0f);
        km[r] = ggml_fp32_to_bf16(r < T_LFR ? 0.0f : -1e4f);
    }
    VM->flush();
    KM->flush();

    ggml_tensor * out = g->nodes[g->n_nodes - 1];
    GGML_ASSERT(out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) && out->ne[0] == 1024 && out->ne[1] <= P);
    GGML_ASSERT(ggml_nbytes(out) <= k.out_bytes("out"));

    axera_cmm & O = buffer("out", k.out_bytes("out"));
    io_map      io{
        { "feat",  cm_io(X)  },
        { "vmask", cm_io(VM) },
        { "kmask", cm_io(KM) },
        { "out",   cm_io(O)  },
    };
    for (auto & [name, c] : w) {
        io[name] = cm_io(c);
    }
    run_kernel(k, io, "audio.enc");
    const size_t rb = ggml_nbytes(out);
    O->invalidate(O->vir, rb);
    memcpy(out->data, O->vir, rb);
    if (ggml_backend_buffer_is_axera(out->buffer)) {
        ((ggml_backend_axera_buffer_context *) out->buffer->context)->flush(out->data, rb);
    }
    if (const char * dump = getenv("FUNASR_DUMP_AUDIO"); dump && dump[0]) {
        const float * fo = (const float *) O->vir;
        const size_t  nf = (size_t) out->ne[0] * (size_t) out->ne[1];
        double sum = 0.0, sq = 0.0;
        float mx = 0.0f;
        size_t nonfin = 0;
        for (size_t i = 0; i < nf; ++i) {
            float v = fo[i];
            if (!std::isfinite(v)) { ++nonfin; continue; }
            sum += v; sq += (double) v * v;
            if (std::fabs(v) > mx) mx = std::fabs(v);
        }
        const double mean = sum / std::max<size_t>(1, nf - nonfin);
        const double stdv = std::sqrt(std::max(0.0, sq / std::max<size_t>(1, nf - nonfin) - mean * mean));
        const float * fi = (const float *) inp->data;
        fprintf(stderr, "[fun_asr_nano] T_lfr=%lld n_aud=%lld inp[0..3]=%.3f,%.3f,%.3f,%.3f out_std=%.4f out_max=%.4f nonfin=%zu out[0..3]=%.3f,%.3f,%.3f,%.3f\n",
                (long long) T_LFR, (long long) out->ne[1], fi[0], fi[1], fi[2], fi[3],
                stdv, mx, nonfin, fo[0], fo[1], fo[2], fo[3]);
        if (FILE * fp = fopen(dump, "wb")) {
            fwrite(O->vir, 1, rb, fp);
            fclose(fp);
        }
    }
    return GGML_STATUS_SUCCESS;
}

}  // namespace

std::shared_ptr<model> make_fun_asr_nano(const manifest & m) {
    return std::make_shared<fun_asr_nano_audio>(m);
}

bool fun_asr_nano_graph(const ggml_cgraph * g) {
    bool has_enc0 = false, has_mlp1 = false;
    for (int i = 0; i < g->n_nodes; ++i) {
        for (int s = 0; s < GGML_MAX_SRC && g->nodes[i]->src[s]; ++s) {
            const std::string n = base_name(g->nodes[i]->src[s]->name);
            has_enc0 = has_enc0 || n == "a.enc0.attn_qkv.weight";
            has_mlp1 = has_mlp1 || n == "mm.a.mlp.1.weight";
        }
    }
    return has_enc0 && has_mlp1;
}

}  // namespace axera

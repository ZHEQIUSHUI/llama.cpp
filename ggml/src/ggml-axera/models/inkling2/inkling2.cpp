// Axera NPU backend: Inkling-2-Mini (24 physical layers, 48 cache slots: the three loop passes over layers 6..17
// restart from the pre-loop hidden / block state and reuse the same weight banks).
//
// The manifest has two merged kernels:
//   prefill  the whole model for WP rows (48 slot applications, block/message residuals, final norm and the
//            NVFP4 output head in one AXModel); the host runs a batch as consecutive WP-row calls.
//   decode   the whole model for one row.
// KV: both kernels take a linear, 2048-entry history per slot (row j is absolute position j) and append the call's
// own K/V inside the graph; the host commits the returned rows at the write cursor.  Local slots mask everything older than 1024 tokens, global
// slots keep the whole 2048.  The rel index / attention mask inputs are built on the host per call.
// State: the KV history, the four short-convolution tails per slot and the write cursor live in the adapter's CMM;
// they are what state_write / state_read carry.
#include "../model.h"
#include "../../core/quant.h"
#include "../../ops/llm.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace axera {
namespace {

constexpr int H     = 2304;
constexpr int NQ    = 24;
constexpr int NKV   = 8;
constexpr int HD    = 128;
constexpr int C     = 2048;  // KV history the kernels take
int WP = 8;                  // prefill rows per kernel call; set at init from the prefill manifest (x rows)
int CL = 1024;               // local (sliding-window) KV ring cells; set at init from the manifest (keys_l)
constexpr int LAYERS = 24;
constexpr int SLOTS = 48;
constexpr int KVCH  = NKV * HD;
constexpr int KW    = 4;     // short-convolution kernel size
constexpr size_t CONV_K_BYTES = (size_t) SLOTS * (KW - 1) * 1024 * sizeof(float);  // [48][3][1024] f32
constexpr size_t CONV_H_BYTES = (size_t) SLOTS * (KW - 1) * H * sizeof(float);     // [48][3][2304] f32

constexpr int FULL_SET[4] = {5, 11, 17, 23};
constexpr int MODULES[SLOTS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                                6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                                6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                                18, 19, 20, 21, 22, 23};
constexpr int SLOT_OF[SLOTS] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                                24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
                                36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                18, 19, 20, 21, 22, 23};

bool is_full(int u) {
    for (int f : FULL_SET) {
        if (f == u) return true;
    }
    return false;
}

// "scratch": the prefill kernel's private DDR working set (block states, saved hidden); host-allocated, never read
const char * RUNTIME_IN[15] = {"x", "pos", "rel_idx_l", "rel_idx_g", "mask_l", "mask_g",
                               "keys_l", "values_l", "keys_g", "values_g",
                               "kconv", "vconv", "paconv", "pmconv", "scratch"};
bool is_runtime_in(const std::string & n) {
    for (const char * s : RUNTIME_IN) {
        if (n == s) return true;
    }
    return false;
}

struct iobank {
    axera_cmm c;
    AX_ENGINE_IO_BUFFER_T buf() const { return axera_io(c, (size_t) c->size); }
};

class inkling2 final : public model {
  public:
    explicit inkling2(const manifest & m) : man(m) {}

    ggml_status compute(ggml_cgraph * g) override;
    size_t      state_size(uint32_t flags) const override;
    size_t      state_write(void * dst, size_t size, uint32_t flags) override;
    size_t      state_read(const void * src, size_t size, uint32_t flags) override;

  private:
    const manifest & man;
    std::string      tag = "axera inkling2";
    graph_names      names;
    const void *     bound = nullptr;
    bool             inited = false;
    int              VOCAB = 0;

    const kernel * pk = nullptr;
    const kernel * dk = nullptr;

    std::map<std::string, iobank> wbank;    // weight inputs, shared by both kernels
    std::map<std::string, iobank> pin, pout, din, dout;

    axera_cmm kvk_l, kvv_l, kvk_g, kvv_g;   // [slot][cell][8][128] bf16 (token-major)
    axera_cmm kc, vc, pca, pmc;             // prefill tails [48][3][1024] / [48][3][H] f32
    int64_t   n_past = 0;
    std::vector<int32_t> pbuf;
    bool      reset = true;

    void init(const std::map<std::string, ggml_tensor *> & t);
    void fill_weights(const std::map<std::string, ggml_tensor *> & t);
    void fill_one(const std::string & name, size_t bytes, uint8_t * dst,
                  const std::map<std::string, ggml_tensor *> & t);
    void clear_state();
    void run_call(const kernel & k, std::map<std::string, iobank> & in, std::map<std::string, iobank> & out,
                  const std::vector<std::string> & in_names, const std::vector<std::string> & out_names,
                  const char * what);
    bool run_prefill(const uint16_t * x, const int32_t * pos, int n);
    bool run_decode_row(const uint16_t * x, int32_t pos);
    void commit(bool pre, int n);
    void build_mask_prefill(std::vector<int32_t> & ridx, std::vector<float> & mask, const int32_t * pos, int n,
                            bool full);
    void build_mask_decode(std::vector<int32_t> & ridx, std::vector<float> & mask, int32_t pos, bool full);
    void publish_logits(ggml_cgraph * g, ggml_tensor * logits, int T, int first_row);
    int batch_rows = 0;  // rows of the batch being computed (publish_logits maps chunk rows into it)
};

static const io_desc * find_io(const std::vector<io_desc> & v, const std::string & n) {
    for (const io_desc & d : v) {
        if (d.name == n) return &d;
    }
    return nullptr;
}

static bool starts(const std::string & s, const char * p) {
    return s.rfind(p, 0) == 0;
}

static std::string layer_gguf(int u, const std::string & key) {
    static const std::map<std::string, std::string> m = {
        {"wq", "attn_q.weight"}, {"wk", "attn_k.weight"}, {"wv", "attn_v.weight"},
        {"wo", "attn_output.weight"}, {"attn_gate", "attn_gate.weight"},
        {"wup", "ffn_gate_up_exps.weight"}, {"wdn", "ffn_down_exps.weight"},
        {"attn_norm_w", "attn_norm.weight"}, {"ffn_norm_w", "ffn_norm.weight"},
        {"attn_q_norm_w", "attn_q_input_norm.weight"}, {"attn_k_norm_w", "attn_k_input_norm.weight"},
        {"attn_v_norm_w", "attn_v_input_norm.weight"},
        {"k_conv", "k_conv.weight"}, {"v_conv", "v_conv.weight"},
        {"k_conv_static", "k_conv_static.weight"}, {"v_conv_static", "v_conv_static.weight"},
        {"k_conv_proj", "k_conv_proj.weight"}, {"v_conv_proj", "v_conv_proj.weight"},
        {"attn_conv", "attn_conv.weight"}, {"mlp_conv", "mlp_conv.weight"},
        {"q_scale", "attn_q_scale.weight"}, {"rel_linear", "attn_rel_linear.weight"},
        {"rel_scale", "attn_rel_scale.weight"}, {"rel_proj", "attn_rel_proj.weight"},
        {"sink_proj", "attn_sink_proj.weight"}, {"attn_input_q", "attn_input_q.weight"},
        {"mlp_input_q", "mlp_input_q.weight"}, {"router_w", "ffn_gate_inp.weight"},
        {"router_b", "exp_probs_b.weight"}, {"msg_down", "msg_down.weight"},
        {"msg_forget", "msg_forget.weight"}, {"msg_gain", "msg_gain.weight"},
    };
    auto it = m.find(key);
    GGML_ASSERT(it != m.end());
    return "blk." + std::to_string(u) + "." + it->second;
}

// fill one weight input bank from the GGUF mapping
// Write one kernel-form weight (the form the manifest's pack member names) into dst.  The caller zeroes and owns
// the enclosing CMM bank, so this is the same conversion for an unpacked bank and for a member of a pack.
void inkling2::fill_one(const std::string & name, size_t bytes, uint8_t * dst,
                        const std::map<std::string, ggml_tensor *> & t) {

    auto tensor = [&](const std::string & n) -> ggml_tensor * {
        auto it = t.find(n);
        if (it == t.end()) {
            GGML_ABORT("axera inkling2: %s not in the graph\n", n.c_str());
        }
        return it->second;
    };

    if (name == "message_input_q" || name == "attn_res_final_q" || name == "output_norm") {
        static const std::map<std::string, std::string> g = {
            {"message_input_q", "message_input_q.weight"},
            {"attn_res_final_q", "attn_res_final_q.weight"},
            {"output_norm", "output_norm.weight"}};
        ggml_tensor * w = tensor(g.at(name));
        GGML_ASSERT(ggml_nbytes(w) == bytes && w->type == GGML_TYPE_F32);
        memcpy(dst, w->data, bytes);
        return;
    }
    if (name == "head_w" || name == "head_s" || name == "head_s2") {
        ggml_tensor * w = tensor("output.weight");
        if (name == "head_s2") {
            ggml_tensor * s = tensor("output.scale");
            GGML_ASSERT(s->type == GGML_TYPE_F32);
            memcpy(dst, s->data, sizeof(float));
            return;
        }
        const int64_t K = w->ne[0], N = ggml_nrows(w);
        GGML_ASSERT(w->type == GGML_TYPE_NVFP4);
        if (name == "head_w") {
            axera_copy_nvfp4_slice(w, 0, N, dst, K / 2, nullptr, 0);
        } else {
            axera_copy_nvfp4_slice(w, 0, N, nullptr, 0, dst, K / 16);
        }
        return;
    }

    // l<u>_<key> or l<u>_<key>_s / _s2
    GGML_ASSERT(starts(name, "l"));
    const size_t us = name.find('_');
    const int u = std::atoi(name.substr(1, us - 1).c_str());
    std::string key = name.substr(us + 1);
    bool scales = false, scale2 = false;
    if (key.size() > 3 && key.compare(key.size() - 3, 3, "_s2") == 0) {
        key.resize(key.size() - 3);
        scale2 = true;
    } else if (key.size() > 2 && key.compare(key.size() - 2, 2, "_s") == 0) {
        key.resize(key.size() - 2);
        scales = true;
    }
    if (key == "attn_input_q" && u == 0) {
        return;  // layer 0 has no block states, so the reference never uses its query: the bank stays zero
    }
    ggml_tensor * w = tensor(layer_gguf(u, key));

    if (key == "wq" || key == "wk" || key == "wv" || key == "wo" || key == "attn_gate") {
        GGML_ASSERT(w->type == GGML_TYPE_NVFP4 && w->ne[2] == 1);
        const int64_t K = w->ne[0], N = w->ne[1];
        const std::string gname = layer_gguf(u, key);
        if (scale2) {
            ggml_tensor * s = tensor(gname.substr(0, gname.size() - 7) + ".scale");
            GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_nelements(s) == 1 && bytes == sizeof(float));
            memcpy(dst, s->data, sizeof(float));
        } else if (scales) {
            axera_copy_nvfp4_slice(w, 0, N, nullptr, 0, dst, K / 16);
        } else {
            axera_copy_nvfp4_slice(w, 0, N, dst, K / 2, nullptr, 0);
        }
        return;
    }
    if (key == "wup" || key == "wdn") {
        GGML_ASSERT(w->type == GGML_TYPE_NVFP4);
        const int64_t K = w->ne[0], N = ggml_nrows(w);
        if (scale2) {
            const std::string gname = key == "wup" ? "blk." + std::to_string(u) + ".ffn_up_exps.scale"
                                                   : "blk." + std::to_string(u) + ".ffn_down_exps.scale";
            ggml_tensor * s = tensor(gname);
            GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_nbytes(s) == bytes);
            memcpy(dst, s->data, bytes);
        } else if (scales) {
            axera_copy_nvfp4_slice(w, 0, N, nullptr, 0, dst, K / 16);
        } else {
            axera_copy_nvfp4_slice(w, 0, N, dst, K / 2, nullptr, 0);
        }
        return;
    }
    if (key == "router_w") {
        GGML_ASSERT(w->type == GGML_TYPE_F32 && (size_t) ggml_nelements(w) * 2 == bytes);
        const float * f = (const float *) w->data;
        ggml_fp32_to_bf16_row(f, (ggml_bf16_t *) dst, ggml_nelements(w));
        return;
    }
    if ((key == "rel_linear" || key == "rel_proj" || key == "sink_proj" || key == "msg_down" ||
         key == "msg_forget" || key == "msg_gain") &&
        w->type == GGML_TYPE_F32 && (size_t) ggml_nelements(w) * 2 == bytes) {
        // These matrices are consumed only through a BF16 matmul.  New manifests place them in the
        // bf16 misc bank; the old all-F32 misc bank still falls through to the copy below.
        ggml_fp32_to_bf16_row((const float *) w->data, (ggml_bf16_t *) dst, ggml_nelements(w));
        return;
    }
    if (key == "k_conv" || key == "v_conv" || key == "attn_conv" || key == "mlp_conv" ||
        key == "k_conv_static" || key == "v_conv_static") {
        // GGUF [taps, channels] -> the kernel's [channels, taps] transposed view
        const int64_t taps = w->ne[0], ch = w->ne[1];
        GGML_ASSERT(w->type == GGML_TYPE_F32 && ggml_nbytes(w) == bytes);
        const float * f = (const float *) w->data;
        float * o = (float *) dst;
        for (int64_t r = 0; r < ch; ++r) {
            for (int64_t j = 0; j < taps; ++j) {
                o[j * ch + r] = f[r * taps + j];
            }
        }
        return;
    }
    // small f32 tensors copied as they are (mlp_input_q / attn_input_q may be reshaped by shape only)
    GGML_ASSERT(ggml_nbytes(w) == bytes && w->type == GGML_TYPE_F32);
    memcpy(dst, w->data, bytes);
}

// the GGUF tensor a weight bank reads ("" when the reference does not use the bank and it stays zero), mirroring
// fill_one
static std::string source_of(const std::string & name) {
    if (name == "message_input_q") return "message_input_q.weight";
    if (name == "attn_res_final_q") return "attn_res_final_q.weight";
    if (name == "output_norm")     return "output_norm.weight";
    if (name == "head_w" || name == "head_s") return "output.weight";
    if (name == "head_s2")         return "output.scale";

    const size_t us = name.find('_');
    const int    u  = std::atoi(name.substr(1, us - 1).c_str());
    std::string key = name.substr(us + 1);
    bool scale2 = false;
    if (key.size() > 3 && key.compare(key.size() - 3, 3, "_s2") == 0) {
        key.resize(key.size() - 3);
        scale2 = true;
    } else if (key.size() > 2 && key.compare(key.size() - 2, 2, "_s") == 0) {
        key.resize(key.size() - 2);
    }
    if (key == "attn_input_q" && u == 0) return "";
    if (scale2) {
        if (key == "wup") return "blk." + std::to_string(u) + ".ffn_up_exps.scale";
        if (key == "wdn") return "blk." + std::to_string(u) + ".ffn_down_exps.scale";
        std::string g = layer_gguf(u, key);
        return g.substr(0, g.size() - 7) + ".scale";
    }
    return layer_gguf(u, key);
}

void inkling2::fill_weights(const std::map<std::string, ggml_tensor *> & t) {
    // one pass that lists every weight the graph does not expose, instead of aborting on the first
    std::vector<std::string> miss;
    std::set<std::string>    seen;
    for (const kernel_desc * kd : {pk->desc, dk->desc}) {
        for (const pack_member & m : kd->members) {
            const std::string g = source_of(m.param);
            if (!g.empty() && !t.count(g) && seen.insert(m.param).second) {
                miss.push_back(m.param + " -> " + g);
            }
        }
    }
    if (!miss.empty()) {
        for (const std::string & m : miss) GGML_LOG_ERROR("%s: graph lacks %s\n", tag.c_str(), m.c_str());
        GGML_ABORT("axera inkling2: %zu weight tensors are not in the graph\n", miss.size());
    }
    // Packs are normally shared by both kernels, but a candidate decode kernel may add
    // its own bank (e.g. misc_bf16 next to the prefill kernel's misc).  Fill the union;
    // a shared member appears once in each list, so deduplicate by identity.
    std::map<std::string, size_t> allpacks;
    for (const kernel_desc * kd : {pk->desc, dk->desc}) {
        for (const auto & [name, bytes] : kd->packs) {
            auto it = allpacks.emplace(name, bytes).first;
            it->second = std::max(it->second, bytes);
        }
    }
    for (const auto & [name, bytes] : allpacks) {
        iobank & b = wbank.at(name);
        GGML_ASSERT(b.c->size >= bytes);
        memset(b.c->vir, 0, b.c->size);
        std::set<std::tuple<std::string, std::string, size_t, size_t>> done;
        for (const kernel_desc * kd : {pk->desc, dk->desc}) {
            for (const pack_member & m : kd->members) {
                if (m.pack != name) continue;
                if (!done.emplace(m.pack, m.param, m.offset, m.bytes).second) continue;
                fill_one(m.param, m.bytes, (uint8_t *) b.c->vir + m.offset, t);
            }
        }
        b.c->flush();
        if (const char * hf = std::getenv("INKLING2_PACK_HASH")) {  // compare against the Python pack builder
            GGML_ASSERT(bytes % 4 == 0);
            const uint32_t * p = (const uint32_t *) b.c->vir;
            uint64_t h = 0;
            for (size_t i = 0; i < bytes / 4; ++i) h += p[i];
            if (FILE * f = fopen(hf, "a")) {
                fprintf(f, "pack %s %zu %016llx\n", name.c_str(), bytes, (unsigned long long) h);
                fclose(f);
            }
        }
    }
}

void inkling2::init(const std::map<std::string, ggml_tensor *> & t) {
    pk = &man.get("prefill");
    dk = &man.get("decode");

    const io_desc * lg = find_io(pk->desc->out, "logits");
    GGML_ASSERT(lg && lg->shape.size() == 2);
    VOCAB = (int) lg->shape[1];
    const io_desc * xin = find_io(pk->desc->in, "x");
    GGML_ASSERT(xin && xin->shape.size() == 2 && xin->shape[0] >= 1);
    WP = (int) xin->shape[0];
    // Local layers only see the last 1024 positions: their KV is a ring of CL cells (position p -> cell p % CL).
    const io_desc * klin = find_io(dk->desc->in, "keys_l");
    GGML_ASSERT(klin && klin->shape.size() == 4);
    CL = (int) klin->shape[1];
    GGML_ASSERT(CL == 1024 || CL == C);

    // Every non-runtime input is a pack.  Both kernels normally see the same layout, but a
    // candidate decode kernel may add a bank of its own; allocate the union, taking the
    // larger size for a shared name.
    {
        std::map<std::string, size_t> allpacks;
        for (const kernel_desc * kd : {pk->desc, dk->desc}) {
            for (const auto & [name, bytes] : kd->packs) {
                auto it = allpacks.emplace(name, bytes).first;
                it->second = std::max(it->second, bytes);
            }
        }
        for (const auto & [name, bytes] : allpacks) {
            wbank[name] = {axera_cmm_alloc_bank(bytes)};
        }
    }
    for (const kernel_desc * kd : {pk->desc, dk->desc}) {
        for (const auto & [name, bytes] : kd->packs) {
            GGML_ASSERT(wbank.count(name) && wbank.at(name).c->size >= bytes);
        }
    }
    for (const io_desc & d : pk->desc->in) {
        if (!is_runtime_in(d.name)) GGML_ASSERT(pk->desc->packs.count(d.name));
    }
    for (const io_desc & d : dk->desc->in) {
        if (!is_runtime_in(d.name)) GGML_ASSERT(dk->desc->packs.count(d.name));
    }

    auto alloc_io = [](std::map<std::string, iobank> & m, const io_desc & d) {
        if (!m.count(d.name)) m[d.name] = {axera_cmm_alloc(d.bytes)};
        GGML_ASSERT(m.at(d.name).c->size >= d.bytes);
    };
    auto persistent_in = [](const std::string & n) {
        return n == "keys_l" || n == "values_l" || n == "keys_g" || n == "values_g" ||
               n == "kconv" || n == "vconv" || n == "paconv" || n == "pmconv";
    };
    for (const io_desc & d : pk->desc->in) {
        if (is_runtime_in(d.name) && !persistent_in(d.name)) alloc_io(pin, d);
    }
    for (const io_desc & d : pk->desc->out) alloc_io(pout, d);
    for (const io_desc & d : dk->desc->in) {
        if (is_runtime_in(d.name) && !persistent_in(d.name)) alloc_io(din, d);
    }
    for (const io_desc & d : dk->desc->out) alloc_io(dout, d);

    // the KV history is shared by both kernels: [slots][cells][heads][HD] bf16.  Token-major keeps each
    // history row contiguous on AX8860; head-major history loads are mis-lowered on the board.
    kvk_l = axera_cmm_alloc_bank((size_t) 40 * KVCH * CL * sizeof(ggml_bf16_t));
    kvv_l = axera_cmm_alloc_bank((size_t) 40 * KVCH * CL * sizeof(ggml_bf16_t));
    kvk_g = axera_cmm_alloc_bank((size_t) 8 * KVCH * C * sizeof(ggml_bf16_t));
    kvv_g = axera_cmm_alloc_bank((size_t) 8 * KVCH * C * sizeof(ggml_bf16_t));
    kc  = axera_cmm_alloc_bank((size_t) SLOTS * (KW - 1) * 1024 * sizeof(float));
    vc  = axera_cmm_alloc_bank((size_t) SLOTS * (KW - 1) * 1024 * sizeof(float));
    pca = axera_cmm_alloc_bank((size_t) SLOTS * (KW - 1) * H * sizeof(float));
    pmc = axera_cmm_alloc_bank((size_t) SLOTS * (KW - 1) * H * sizeof(float));
    // both kernels take and return the 3-row short-conv history; the decode manifest must agree
    for (const char * nm : {"kconv", "paconv"}) {
        const io_desc * d = find_io(dk->desc->in, nm);
        GGML_ASSERT(d && d->shape.size() == 3 && d->shape[1] == KW - 1);
    }
    const io_desc * kl = find_io(pk->desc->in, "keys_l");
    GGML_ASSERT(kl && (size_t) 40 * KVCH * CL * sizeof(ggml_bf16_t) == kl->bytes);

    n_past = 0;
    reset  = true;
    clear_state();
    fill_weights(t);
    GGML_LOG_INFO("%s: vocab %d, KV %d cells, prefill %d rows/call, banks %.2f GiB\n", tag.c_str(), VOCAB, C, WP,
                  2.0 * (kvk_l->size + kvk_g->size) / 1073741824.0);
    inited = true;
}

void inkling2::clear_state() {
    memset(kvk_l->vir, 0, kvk_l->size);
    memset(kvv_l->vir, 0, kvv_l->size);
    memset(kvk_g->vir, 0, kvk_g->size);
    memset(kvv_g->vir, 0, kvv_g->size);
    memset(kc->vir, 0, kc->size);
    memset(vc->vir, 0, vc->size);
    memset(pca->vir, 0, pca->size);
    memset(pmc->vir, 0, pmc->size);
    kvk_l->flush(kvk_l->vir, kvk_l->size);
    kvv_l->flush(kvv_l->vir, kvv_l->size);
    kvk_g->flush(kvk_g->vir, kvk_g->size);
    kvv_g->flush(kvv_g->vir, kvv_g->size);
    kc->flush(kc->vir, kc->size);
    vc->flush(vc->vir, vc->size);
    pca->flush(pca->vir, pca->size);
    pmc->flush(pmc->vir, pmc->size);
    n_past = 0;
}

void inkling2::run_call(const kernel & k, std::map<std::string, iobank> & in, std::map<std::string, iobank> & out,
                        const std::vector<std::string> & in_names, const std::vector<std::string> & out_names,
                        const char * what) {
    std::vector<AX_ENGINE_IO_BUFFER_T> iv, ov;
    iv.reserve(in_names.size());
    ov.reserve(out_names.size());
    for (const std::string & n : in_names) {
        const io_desc * d = find_io(k.desc->in, n);
        GGML_ASSERT(d);
        if (n == "keys_l") { iv.push_back(axera_io(kvk_l, d->bytes)); continue; }
        if (n == "values_l") { iv.push_back(axera_io(kvv_l, d->bytes)); continue; }
        if (n == "keys_g") { iv.push_back(axera_io(kvk_g, d->bytes)); continue; }
        if (n == "values_g") { iv.push_back(axera_io(kvv_g, d->bytes)); continue; }
        const bool pre = &k == pk;
        if (n == "kconv") { iv.push_back(axera_io(kc, d->bytes)); continue; }
        if (n == "vconv") { iv.push_back(axera_io(vc, d->bytes)); continue; }
        if (n == "paconv") { iv.push_back(axera_io(pca, d->bytes)); continue; }
        if (n == "pmconv") { iv.push_back(axera_io(pmc, d->bytes)); continue; }
        auto it = in.find(n);
        if (it != in.end()) {
            iv.push_back(axera_io(it->second.c, (size_t) it->second.c->size));
        } else if (wbank.count(n)) {
            iv.push_back(axera_io(wbank.at(n).c, d->bytes));
        } else {
            GGML_ABORT("%s: no input %s\n", tag.c_str(), n.c_str());
        }
    }
    for (const std::string & n : out_names) {
        auto it = out.find(n);
        GGML_ASSERT(it != out.end());
        const io_desc * d = find_io(k.desc->out, n);
        GGML_ASSERT(d);
        ov.push_back(axera_io(it->second.c, d->bytes));
    }
    k.run(iv, ov, what);
}

static void collect_names(const std::vector<io_desc> & v, std::vector<std::string> & n) {
    n.clear();
    for (const io_desc & d : v) n.push_back(d.name);
}

// The position held by history cell j before a call at `base` (-1: empty). Global layers keep position j in
// cell j; local layers keep a ring of CL cells, cell j holding the newest position p < base with p % CL == j.
static int64_t cell_pos(int64_t j, int64_t base, bool full, int cl) {
    if (full || cl == C) return j < base ? j : -1;
    if (base <= j) return -1;
    return j + (int64_t) cl * ((base - 1 - j) / cl);
}

void inkling2::build_mask_prefill(std::vector<int32_t> & ridx, std::vector<float> & mask, const int32_t * pos, int n,
                                  bool full) {
    (void) pos;
    const int Cc = full ? C : CL;
    const int W = Cc + n;
    const char * ne = std::getenv("INKLING2_MASK_NEG");
    const float neg = ne ? (float) atof(ne) : -INFINITY;
    ridx.assign((size_t) n * W, 1024);
    mask.assign((size_t) n * W, neg);
    const int64_t base = n_past;
    for (int i = 0; i < n; ++i) {
        const int64_t pt = base + i;
        int32_t * ri = ridx.data() + (size_t) i * W;
        float *   mk = mask.data() + (size_t) i * W;
        for (int64_t j = 0; j < Cc; ++j) {
            const int64_t pj = cell_pos(j, base, full, CL);
            if (pj < 0) continue;
            const int64_t dist = pt - pj;
            if (dist < 0 || (!full && dist >= 1024)) continue;
            ri[j] = (int32_t) std::min<int64_t>(dist, 1024);
            mk[j] = 0.0f;
        }
        for (int t = 0; t <= i; ++t) {
            ri[Cc + t] = (int32_t) (i - t);
            mk[Cc + t] = 0.0f;
        }
    }
}

void inkling2::build_mask_decode(std::vector<int32_t> & ridx, std::vector<float> & mask, int32_t pos, bool full) {
    const int Cc = full ? C : CL;
    const int W = Cc + 1;
    const char * ne = std::getenv("INKLING2_MASK_NEG");
    const float neg = ne ? (float) atof(ne) : -INFINITY;
    ridx.assign(W, 1024);
    mask.assign(W, neg);
    for (int64_t j = 0; j < Cc; ++j) {
        const int64_t pj = cell_pos(j, n_past, full, CL);
        if (pj < 0) continue;
        const int64_t dist = pos - pj;
        if (dist < 0 || (!full && dist >= 1024)) continue;
        ridx[j] = (int32_t) std::min<int64_t>(dist, 1024);
        mask[j] = 0.0f;
    }
    ridx[Cc] = 0;
    mask[Cc] = 0.0f;
}

void inkling2::commit(bool pre, int n) {
    auto copy_kv = [&](axera_cmm & bank, const std::string & name, int nslot, bool local) {
        iobank & ob = (pre ? pout : dout).at(name);
        ob.c->invalidate(ob.c->vir, ob.c->size);  // NPU writes are only visible to the CPU after an invalidate
        auto * src = (const ggml_bf16_t *) ob.c->vir;
        auto * dst = (ggml_bf16_t *) bank->vir;
        // only the n new cells of every slot change: copy and flush those rows, not the whole bank
        // (a full-bank flush is ~400 MB of cache maintenance per decode token)
        const int cells = local ? CL : C;
        for (int s = 0; s < nslot; ++s) {
            for (int t = 0; t < n;) {  // contiguous runs of cells (a local ring may wrap once)
                const int64_t cell = local ? (n_past + t) % cells : n_past + t;
                const int     run  = (int) std::min<int64_t>(n - t, cells - cell);
                ggml_bf16_t * row0 = dst + ((size_t) s * cells + cell) * KVCH;
                memcpy(row0, src + ((size_t) s * n + t) * KVCH, (size_t) run * KVCH * sizeof(ggml_bf16_t));
                bank->flush(row0, (size_t) run * KVCH * sizeof(ggml_bf16_t));
                t += run;
            }
        }
    };
    copy_kv(kvk_l, "new_keys_l", 40, true);
    copy_kv(kvv_l, "new_values_l", 40, true);
    copy_kv(kvk_g, "new_keys_g", 8, false);
    copy_kv(kvv_g, "new_values_g", 8, false);
    if (const char * kf = std::getenv("INKLING2_KV_HASH")) {
        FILE * f = (n_past == 0 && !pre) ? fopen(kf, "a") : nullptr;
        if (f) {
            auto h32 = [](const uint8_t * p, size_t n) {
                GGML_ASSERT(n % 4 == 0);
                const uint32_t * q = (const uint32_t *) p;
                uint64_t h = 0;
                for (size_t i = 0; i < n / 4; ++i) h += q[i];
                return (unsigned long long) h;
            };
            for (const char * nm : {"new_keys_l", "new_values_l", "new_keys_g", "new_values_g",
                                    "new_kconv", "new_vconv", "new_paconv", "new_pmconv"}) {
                iobank & ob = dout.at(nm);
                ob.c->invalidate(ob.c->vir, ob.c->size);
                const std::string name(nm);
                const size_t nsl = (name == "new_keys_l" || name == "new_values_l") ? 40
                                   : (name == "new_keys_g" || name == "new_values_g") ? 8 : SLOTS;
                const size_t per = ob.c->size / nsl;
                for (size_t s = 0; s < nsl; ++s) {
                    fprintf(f, "%s %zu %016llx\n", nm, s,
                            h32((const uint8_t *) ob.c->vir + s * per, per));
                }
            }
            fclose(f);
        }
    }

    // Both kernels return the new 3-row history in their output bank: swap it in as the current state (the old
    // state bank becomes the next output bank). The NPU wrote it, so nothing goes through the CPU cache.
    {
        auto & outs = pre ? pout : dout;
        auto swap_state = [&](axera_cmm & cur, const char * name) {
            iobank & o = outs.at(name);
            const size_t need = find_io((pre ? pk : dk)->desc->out, name)->bytes;
            GGML_ASSERT(o.c->size >= need && cur->size >= need);
            std::swap(cur, o.c);
        };
        swap_state(kc, "new_kconv");
        swap_state(vc, "new_vconv");
        swap_state(pca, "new_paconv");
        swap_state(pmc, "new_pmconv");
    }
    n_past += n;
}

bool inkling2::run_prefill(const uint16_t * x, const int32_t * pos, int n) {
    GGML_ASSERT(n == WP);
    memcpy(pin["x"].c->vir, x, (size_t) n * H * sizeof(ggml_bf16_t));
    pin["x"].c->flush(pin["x"].c->vir, (size_t) n * H * sizeof(ggml_bf16_t));
    memcpy(pin["pos"].c->vir, pos, (size_t) n * sizeof(int32_t));
    pin["pos"].c->flush(pin["pos"].c->vir, (size_t) n * sizeof(int32_t));

    std::vector<int32_t> rl, rg;
    std::vector<float>   ml, mg;
    build_mask_prefill(rl, ml, pos, n, false);
    build_mask_prefill(rg, mg, pos, n, true);
    auto desc_bytes = [&](const char * nm) {
        const io_desc * d = find_io(pk->desc->in, nm);
        GGML_ASSERT(d);
        return (size_t) d->bytes;
    };
    GGML_ASSERT((size_t) rl.size() * sizeof(int32_t) == desc_bytes("rel_idx_l"));
    GGML_ASSERT((size_t) ml.size() * sizeof(float) == desc_bytes("mask_l"));
    memcpy(pin["rel_idx_l"].c->vir, rl.data(), rl.size() * sizeof(int32_t));
    memcpy(pin["rel_idx_g"].c->vir, rg.data(), rg.size() * sizeof(int32_t));
    memcpy(pin["mask_l"].c->vir, ml.data(), ml.size() * sizeof(float));
    memcpy(pin["mask_g"].c->vir, mg.data(), mg.size() * sizeof(float));
    for (const char * s : {"rel_idx_l", "rel_idx_g", "mask_l", "mask_g"}) {
        pin[s].c->flush(pin[s].c->vir, pin[s].c->size);
    }

    std::vector<std::string> inn, outn;
    collect_names(pk->desc->in, inn);
    collect_names(pk->desc->out, outn);
    run_call(*pk, pin, pout, inn, outn, "inkling2 prefill");
    if (const char * dp = std::getenv("INKLING2_DUMP_PREFILL")) {  // bring-up: dump this call's outputs
        static int call = 0;
        for (const char * nm : {"apps_out", "final_hidden", "logits", "new_keys_l", "new_kconv"}) {
            iobank & ob = pout.at(nm);
            ob.c->invalidate(ob.c->vir, ob.c->size);
            char name[512];
            snprintf(name, sizeof(name), "%s/pref_%d_%s.bin", dp, call, nm);
            if (FILE * f = fopen(name, "wb")) {
                fwrite(ob.c->vir, 1, find_io(pk->desc->out, nm)->bytes, f);
                fclose(f);
            }
        }
        for (const char * nm : {"x", "pos", "rel_idx_l", "mask_l", "rel_idx_g", "mask_g"}) {
            iobank & ib = pin.at(nm);
            char name[512];
            snprintf(name, sizeof(name), "%s/pref_%d_in_%s.bin", dp, call, nm);
            if (FILE * f = fopen(name, "wb")) {
                fwrite(ib.c->vir, 1, find_io(pk->desc->in, nm)->bytes, f);
                fclose(f);
            }
        }
        ++call;
    }
    commit(true, n);

    // logits of this call live in pout["logits"] for rows 0..n-1
    return true;
}

bool inkling2::run_decode_row(const uint16_t * x, int32_t pos) {
    axera_timer tm_row("ink decode row");
    memcpy(din["x"].c->vir, x, (size_t) H * sizeof(ggml_bf16_t));
    din["x"].c->flush(din["x"].c->vir, (size_t) H * sizeof(ggml_bf16_t));
    memcpy(din["pos"].c->vir, &pos, sizeof(int32_t));
    din["pos"].c->flush(din["pos"].c->vir, sizeof(int32_t));

    std::vector<int32_t> rl, rg;
    std::vector<float>   ml, mg;
    axera_timer tm_mask("ink decode masks");
    build_mask_decode(rl, ml, pos, false);
    build_mask_decode(rg, mg, pos, true);
    tm_mask.stop();
    // CMM allocations are padded to AXERA_ALIGNMENT: compare with the kernel's declared bytes, not the bank size
    auto desc_bytes = [&](const char * n) {
        const io_desc * d = find_io(dk->desc->in, n);
        GGML_ASSERT(d);
        return (size_t) d->bytes;
    };
    GGML_ASSERT((size_t) rl.size() * sizeof(int32_t) == desc_bytes("rel_idx_l"));
    GGML_ASSERT((size_t) ml.size() * sizeof(float) == desc_bytes("mask_l"));
    memcpy(din["rel_idx_l"].c->vir, rl.data(), rl.size() * sizeof(int32_t));
    memcpy(din["rel_idx_g"].c->vir, rg.data(), rg.size() * sizeof(int32_t));
    memcpy(din["mask_l"].c->vir, ml.data(), ml.size() * sizeof(float));
    memcpy(din["mask_g"].c->vir, mg.data(), mg.size() * sizeof(float));
    for (const char * s : {"rel_idx_l", "rel_idx_g", "mask_l", "mask_g"}) {
        din[s].c->flush(din[s].c->vir, din[s].c->size);
    }
    std::vector<std::string> inn, outn;
    collect_names(dk->desc->in, inn);
    collect_names(dk->desc->out, outn);
    run_call(*dk, din, dout, inn, outn, "inkling2 decode");
    if (const char * sd = std::getenv("INKLING2_DUMP_STATE")) {
        for (const char * nm : {"new_keys_l", "new_values_l", "new_keys_g", "new_values_g",
                                "new_kconv", "new_vconv", "new_paconv", "new_pmconv"}) {
            iobank & ob = dout.at(nm);
            ob.c->invalidate(ob.c->vir, ob.c->size);
            char name[512];
            snprintf(name, sizeof(name), "%s/pos_%d_%s.bin", sd, pos, nm);
            if (FILE * f = fopen(name, "wb")) {
                fwrite(ob.c->vir, 1, ob.c->size, f);
                fclose(f);
            } else {
                GGML_LOG_ERROR("%s: cannot write %s\n", tag.c_str(), name);
            }
        }
    }
    if (const char * dd = std::getenv("INKLING2_DUMP_DEBUG")) {
        for (auto & kv : dout) {
            if (kv.first.rfind("dbg_", 0) != 0) continue;
            iobank & ob = kv.second;
            ob.c->invalidate(ob.c->vir, ob.c->size);
            char name[512];
            snprintf(name, sizeof(name), "%s/pos_%d_%s.bin", dd, pos, kv.first.c_str());
            if (FILE * f = fopen(name, "wb")) {
                fwrite(ob.c->vir, 1, ob.c->size, f);
                fclose(f);
            }
        }
    }
    { axera_timer tm_c("ink commit"); commit(false, 1); }
    if (const char * dp = std::getenv("INKLING2_DUMP_LOGITS")) {
        auto & lg = dout.at("logits");
        lg.c->invalidate(lg.c->vir, (size_t) VOCAB * sizeof(float));
        char name[512];
        snprintf(name, sizeof(name), "%s/pos_%d.bin", dp, pos);
        if (FILE * f = fopen(name, "wb")) {
            fwrite(lg.c->vir, 1, (size_t) VOCAB * sizeof(float), f);
            fclose(f);
        } else {
            GGML_LOG_ERROR("%s: cannot write %s\n", tag.c_str(), name);
        }
        auto & ap = dout.at("apps_out");
        ap.c->invalidate(ap.c->vir, ap.c->size);
        snprintf(name, sizeof(name), "%s/pos_%d_apps.bin", dp, pos);
        if (FILE * f = fopen(name, "wb")) {
            fwrite(ap.c->vir, 1, (size_t) SLOTS * H * sizeof(ggml_bf16_t), f);
            fclose(f);
        }
    }
    return true;
}

void inkling2::publish_logits(ggml_cgraph * g, ggml_tensor * logits, int T, int first_row) {
    GGML_ASSERT(logits && logits->type == GGML_TYPE_F32 && logits->ne[0] == VOCAB);
    const int n_out = (int) logits->ne[1];
    if (n_out == 0) return;
    const float * src = (const float *) pout.at("logits").c->vir;
    pout.at("logits").c->invalidate(pout.at("logits").c->vir, (size_t) T * VOCAB * sizeof(float));
    ggml_tensor * out_ids = names.find("out_ids");
    // T is this chunk's rows; the batch has batch_rows rows (a batch runs as several WP-row prefills)
    if (!out_ids || out_ids->type != GGML_TYPE_I32 || out_ids->ne[0] != n_out || n_out >= batch_rows) {
        out_ids = nullptr;
        for (int i = 0; i < g->n_nodes; ++i) {
            ggml_tensor * n = g->nodes[i];
            if (n->op == GGML_OP_GET_ROWS && n->src[1] && n->src[1]->type == GGML_TYPE_I32 &&
                n->src[1]->ne[0] == n_out && n->src[0]->ne[1] == batch_rows) {
                out_ids = n->src[1];
            }
        }
        if (n_out >= batch_rows) out_ids = nullptr;
    }
    GGML_ASSERT(out_ids || n_out == batch_rows);
    auto * dctx = ggml_backend_buffer_is_axera(logits->buffer)
                      ? (ggml_backend_axera_buffer_context *) logits->buffer->context : nullptr;
    for (int r = 0; r < n_out; ++r) {
        const int row = out_ids ? ((const int32_t *) out_ids->data)[r] : r;
        // a chunk publishes only the wanted rows it owns (a batch runs as several WP-row prefills)
        if (row < first_row || row >= first_row + T) continue;
        float * o = (float *) ((char *) logits->data + (size_t) r * logits->nb[1]);
        memcpy(o, src + (size_t) (row - first_row) * VOCAB, VOCAB * sizeof(float));
        if (dctx) {
            dctx->flush(o, VOCAB * sizeof(float));
            dctx->clean_p     = o;
            dctx->clean_n     = VOCAB * sizeof(float);
            dctx->clean_epoch = axera_graph_epoch;
        }
    }
}

ggml_status inkling2::compute(ggml_cgraph * g) {
    const auto & t = names.of(g);
    // the kernels take the model input: the token embedding after its RMS norm.  Layer 0 is a full layer, so there is
    // no "attn_norm-0" (the dense adapters' entry); "embed_norm" is the node the layers start from.
    ggml_tensor * embed   = names.find("embed_norm");
    ggml_tensor * logits  = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    if (!embed || !logits || !inp_pos) {
        GGML_LOG_ERROR("%s: a graph of %d nodes that is not the whole model (-ngl 99): %s%s%s\n", tag.c_str(), g->n_nodes,
                       embed ? "" : "embed_norm ", logits ? "" : "result_output ", inp_pos ? "" : "inp_pos");
        return GGML_STATUS_FAILED;
    }
    // the embedding and its norm are the only nodes before the first layer: compute them on the host, as the dense
    // adapters do through llm_input
    int n_in = 0;
    while (n_in < g->n_nodes && g->nodes[n_in] != embed) {
        ++n_in;
    }
    GGML_ASSERT(n_in < g->n_nodes);
    cpu_compute(g, g->nodes, n_in + 1, "input (cpu)");
    ggml_tensor * x0 = embed;
    const int T = (int) x0->ne[1];
    const ggml_tensor * w0 = t.at("blk.0.ffn_norm.weight");
    if (bound != w0->data) {
        init(t);
        bound = w0->data;
    }
    if (T < 1 || T > 8192) {
        GGML_LOG_ERROR("%s: %d rows in one call\n", tag.c_str(), T);
        return GGML_STATUS_FAILED;
    }
    // The kernels keep their own KV (position p in global cell p, local ring cell p % CL): the batch's positions,
    // not llama.cpp's cells (its sliding-window cache wraps them), say where the batch continues.
    llm_positions(inp_pos, T, pbuf);
    const int64_t c0 = pbuf[0];
    if (n_past + T > C) {
        // the kernels keep C = 2048 cells; a longer context needs a bigger build (the adapter cannot see a shift)
        GGML_LOG_ERROR("%s: context would reach %lld cells, the kernels hold %d\n", tag.c_str(),
                       (long long) (n_past + T), C);
        return GGML_STATUS_FAILED;
    }
    if (c0 != n_past) {
        if (c0 == 0) {
            clear_state();
        } else {
            GGML_LOG_ERROR("%s: batch at cell %lld but the state is at %lld (no context shift support)\n",
                           tag.c_str(), (long long) c0, (long long) n_past);
            return GGML_STATUS_FAILED;
        }
    }
    for (int i = 0; i < T; ++i) {
        if (pbuf[(size_t) i * 4] != (int32_t) (c0 + i)) {
            GGML_LOG_ERROR("%s: batch positions are not consecutive (row %d at %d, expected %lld)\n", tag.c_str(), i,
                           pbuf[(size_t) i * 4], (long long) (c0 + i));
            return GGML_STATUS_FAILED;
        }
    }

    axera_timer tm_pre("ink pre-rows");
    std::vector<ggml_bf16_t> xb((size_t) T * H);
    axera_host_pool().run(T, [&](int64_t r) {
        ggml_fp32_to_bf16_row((const float *) ((const char *) x0->data + (size_t) r * x0->nb[1]),
                              xb.data() + (size_t) r * H, H);
    });

    // A batch runs as WP-row prefills; the rows that do not fill a chunk (and a 1-row batch) replay through the
    // decode kernel one row at a time.  Every chunk publishes its own logits rows, so a perplexity batch gets all of
    // them and a one-token generation batch gets the last one.
    tm_pre.stop();
    batch_rows = T;
    int c = 0;
    for (; T - c >= WP; c += WP) {
        if (!run_prefill((const uint16_t *) (xb.data() + (size_t) c * H),
                         pbuf.data() + (size_t) c * 4, WP)) {
            return GGML_STATUS_FAILED;
        }
        publish_logits(g, logits, WP, c);
    }
    const int n_out = (int) logits->ne[1];
    for (int i = c; i < T; ++i) {
        if (!run_decode_row((const uint16_t *) (xb.data() + (size_t) i * H), pbuf[(size_t) i * 4])) {
            return GGML_STATUS_FAILED;
        }
        const bool wanted = n_out > 0 && i >= T - n_out;
        axera_timer tm_lg("ink logits out");
        if (wanted) {
            const float * src = (const float *) dout.at("logits").c->vir;
            dout.at("logits").c->invalidate(dout.at("logits").c->vir, (size_t) VOCAB * sizeof(float));
            auto * dctx = ggml_backend_buffer_is_axera(logits->buffer)
                              ? (ggml_backend_axera_buffer_context *) logits->buffer->context : nullptr;
            float * o = (float *) ((char *) logits->data + (size_t) (i - (T - n_out)) * logits->nb[1]);
            memcpy(o, src, (size_t) VOCAB * sizeof(float));
            if (dctx) {
                dctx->flush(o, VOCAB * sizeof(float));
                dctx->clean_p     = o;
                dctx->clean_n     = VOCAB * sizeof(float);
                dctx->clean_epoch = axera_graph_epoch;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

size_t inkling2::state_size(uint32_t flags) const {
    (void) flags;
    if (!inited) return 0;
    // the conv banks rotate with the kernels' output banks (padded sizes may differ): use their logical size
    return sizeof(int64_t) + kvk_l->size + kvv_l->size + kvk_g->size + kvv_g->size + 2 * CONV_K_BYTES +
           2 * CONV_H_BYTES;
}

size_t inkling2::state_write(void * dst, size_t size, uint32_t flags) {
    (void) flags;
    if (!inited) return 0;
    const size_t need = state_size(0);
    if (size < need) return 0;
    uint8_t * d = (uint8_t *) dst;
    memcpy(d, &n_past, sizeof(int64_t));
    d += sizeof(int64_t);
    auto put = [&](axera_cmm & c, size_t n) {
        c->invalidate(c->vir, n);
        memcpy(d, c->vir, n);
        d += n;
    };
    put(kvk_l, kvk_l->size); put(kvv_l, kvv_l->size); put(kvk_g, kvk_g->size); put(kvv_g, kvv_g->size);
    put(kc, CONV_K_BYTES); put(vc, CONV_K_BYTES); put(pca, CONV_H_BYTES); put(pmc, CONV_H_BYTES);
    return need;
}

size_t inkling2::state_read(const void * src, size_t size, uint32_t flags) {
    (void) flags;
    if (!inited) return 0;
    const size_t need = state_size(0);
    if (size < need) return 0;
    const uint8_t * s = (const uint8_t *) src;
    memcpy(&n_past, s, sizeof(int64_t));
    s += sizeof(int64_t);
    auto get = [&](axera_cmm & c, size_t n) {
        memcpy(c->vir, s, n);
        c->flush(c->vir, n);
        s += n;
    };
    get(kvk_l, kvk_l->size); get(kvv_l, kvv_l->size); get(kvk_g, kvk_g->size); get(kvv_g, kvv_g->size);
    get(kc, CONV_K_BYTES); get(vc, CONV_K_BYTES); get(pca, CONV_H_BYTES); get(pmc, CONV_H_BYTES);
    return need;
}

}  // namespace

std::shared_ptr<model> make_inkling2(const manifest & m) {
    return std::make_shared<inkling2>(m);
}

}  // namespace axera

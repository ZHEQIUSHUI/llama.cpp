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
#include "inkling2_schedule.h"
#include "../../core/quant.h"
#include "../../ops/llm.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace axera {
namespace {

namespace sched = inkling2_sched;

constexpr int H     = 2304;
constexpr int NQ    = 24;
constexpr int NKV   = 8;
constexpr int HD    = 128;
int CTX = 2048;              // KV history cells the kernels take
int WP = 8;                  // prefill rows per kernel call; set at init from the prefill manifest (x rows)
int CL = 1024;               // local (sliding-window) KV ring cells; set at init from the manifest (keys_l)
constexpr int LAYERS = 24;
constexpr int SLOTS = 48;
constexpr int KVCH  = NKV * HD;
constexpr int KW    = 4;     // short-convolution kernel size
constexpr size_t CONV_K_BYTES = (size_t) SLOTS * (KW - 1) * 1024 * sizeof(float);  // [48][3][1024] f32
constexpr size_t CONV_H_BYTES = (size_t) SLOTS * (KW - 1) * H * sizeof(float);     // [48][3][2304] f32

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

// Int32 runtime scalars live in one bank; a role lists only the names it reads.  The layered kernels can
// derive these flags from app_id, but they take them explicitly, so the host writes the same values.
constexpr int NSCALAR = 16;
int scalar_slot(const std::string & n) {
    if (n == "app_id")       return 0;
    if (n == "layer_id")     return 1;
    if (n == "pass_id")      return 2;
    if (n == "hist_mode")    return 3;
    if (n == "moe_rows")     return 4;
    if (n == "block_count")  return 5;
    if (n == "prev_count")   return 6;
    if (n == "rows")         return 7;
    if (n == "full_layer")   return 8;
    if (n == "use_messages") return 9;
    if (n == "has_attn")     return 10;
    if (n == "boundary")     return 11;
    return -1;
}

// The short-conv state kernels may declare one slot's rows ([3,1024]/[3,H]) or the whole slot bank
// ([48,3,1024]/[48,3,H], as the fused kernels do).  These helpers read whatever the manifest says.
bool conv_slot_major(const io_desc & d) {
    return !d.shape.empty() && d.shape[0] == SLOTS;
}
size_t conv_slot_bytes(const io_desc & d) {
    return d.bytes / (conv_slot_major(d) ? (size_t) SLOTS : (size_t) 1);
}

struct iobank {
    axera_cmm c;
    AX_ENGINE_IO_BUFFER_T buf() const { return axera_io(c, (size_t) c->size); }
};

AX_ENGINE_IO_BUFFER_T io_view(const axera_cmm & c, size_t off, size_t bytes) {
    return axera_io(c.get(), (char *) c->vir + off, bytes);
}

int pass_of_app(int app) {
    if (app >= 18 && app < 30) return 1;
    if (app >= 30 && app < 42) return 2;
    return 0;
}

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

    bool           layered = false;
    const kernel * af = nullptr;
    const kernel * ap = nullptr;
    const kernel * apb = nullptr;  // optional batched post (T = post_batch_pages*WP)
    const kernel * hk = nullptr;
    const kernel * hk1 = nullptr;  // optional 1-row generation head
    bool           attn_v2 = false;
    struct attn_tier {
        int            hist = 0;  // 0: full bank
        const kernel * k    = nullptr;
    };
    std::map<std::string, std::vector<attn_tier>> attn_tiers;  // l/lm/g/gm -> oldest/smallest window first
    bool           mirror_kv = false;  // v2.1 window manifests: 2*cells per slot for offset window views
    const kernel * mk = nullptr;
    std::vector<const kernel *> moe_kernels;
    int            MOE_R = 0;
    int            MOE_P = 0;
    int            MOE_MAX_R = 0;
    int            MOE_MAX_P = 0;

    std::map<std::string, iobank> wbank;    // weight inputs, shared by both kernels
    std::map<std::string, iobank> pin, pout, din, dout;

    axera_cmm kvk_l, kvv_l, kvk_g, kvv_g;   // [slot][cell][8][128] bf16 (token-major)
    axera_cmm kc, vc, pca, pmc;             // prefill tails [48][3][1024] / [48][3][H] f32

    // The layered path keeps page-major hidden/block groups large enough for
    // the largest manifest MoE variant.  Kernel calls bind views of these
    // buffers, so a stage-to-stage handoff does not copy activations.
    axera_cmm lh0, lh1;
    axera_cmm lresid;
    axera_cmm lmoe_in, lmoe_out;
    axera_cmm lblocks0, lblocks1;
    axera_cmm lpre_hidden, lpre_blocks;
    axera_cmm lprev_hidden, lprev_blocks;
    axera_cmm lzero_msg;
    axera_cmm lmsgq;
    axera_cmm lnew_k, lnew_v;
    axera_cmm lnew_kconv, lnew_vconv, lnew_paconv, lnew_pmconv;
    axera_cmm lcount_in, lcount_out;
    axera_cmm lhead_final, lhead_logits, lhead_ids;
    axera_cmm lhead_blocks1;
    axera_cmm lscalar;
    axera_cmm lpos, lrel_l, lrel_g, lmask_l, lmask_g;
    axera_cmm lmoe_scratch;                    // v3 output-only, allocated once for the widest MoE
    size_t    lmoe_scratch_bytes = 0;
    const float * message_input = nullptr;
    int64_t   n_past = 0;
    std::vector<int32_t> pbuf;
    bool      reset = true;

    void init(const std::map<std::string, ggml_tensor *> & t);
    void init_layered(const std::map<std::string, ggml_tensor *> & t);
    void fill_weights(const std::map<std::string, ggml_tensor *> & t);
    std::vector<const kernel *> layered_weight_kernels() const;
    attn_tier attn_tier_for(int app, int64_t base) const;
    void fill_one(const std::string & name, size_t bytes, uint8_t * dst,
                  const std::map<std::string, ggml_tensor *> & t);
    void clear_state();
    void run_call(const kernel & k, std::map<std::string, iobank> & in, std::map<std::string, iobank> & out,
                  const std::vector<std::string> & in_names, const std::vector<std::string> & out_names,
                  const char * what);
    bool run_prefill(const uint16_t * x, const int32_t * pos, int n);
    bool run_decode_row(const uint16_t * x, int32_t pos);
    bool run_layered(const uint16_t * x, const int32_t * pos, int n, ggml_cgraph * g, ggml_tensor * logits);
    bool run_layered_group(const uint16_t * x, const int32_t * pos, int g0, int pages, int64_t base);
    bool call_attn(int app, int page, int pages, int64_t base);
    bool call_moe(int app, int pages, int64_t base);
    bool call_attn_post(int app, int page, int pages, int64_t base);
    bool call_post_batch(int app, int page, int pages, int64_t base);
    bool call_head(int page, int first_row);
    bool call_head1(int page, int batch_row);
    void commit_attn(int app, int64_t cell, int rows);
    void commit_post(int app, int rows);
    void copy_blocks(axera_cmm & dst, axera_cmm & src, int pages, int count);
    void copy_last_block(axera_cmm & dst, axera_cmm & src, int pages, int count);
    axera_cmm * lh_cur = nullptr;
    axera_cmm * lh_next = nullptr;
    axera_cmm * lblocks_cur = nullptr;
    axera_cmm * lblocks_next = nullptr;
    int         lblock_count = 0;
    int         lpre_count = 0;
    int         lprev_count = 0;
    int         lmoe_R = 0;
    int         lmoe_pages = 0;
    int64_t     lcell_base = 0;
    void commit(bool pre, int n);
    void build_mask_prefill(std::vector<int32_t> & ridx, std::vector<float> & mask, const int32_t * pos, int n,
                            bool full, int64_t base);
    void build_mask_window(std::vector<int32_t> & ridx, std::vector<float> & mask, int n, bool full, int64_t base,
                           int hist, int64_t need);
    void build_mask_decode(std::vector<int32_t> & ridx, std::vector<float> & mask, int32_t pos, bool full);
    void publish_logits(ggml_cgraph * g, ggml_tensor * logits, int T, int first_row);
    void publish_logits(ggml_cgraph * g, ggml_tensor * logits, axera_cmm & src, int T, int first_row);
    void collect_wanted_rows(ggml_cgraph * g, ggml_tensor * logits, std::vector<int> & wanted);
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

std::vector<const kernel *> inkling2::layered_weight_kernels() const {
    std::vector<const kernel *> v;
    auto add = [&](const kernel * k) {
        if (k && std::find(v.begin(), v.end(), k) == v.end()) v.push_back(k);
    };
    add(af);
    for (const auto & [key, tiers] : attn_tiers) {
        for (const attn_tier & t : tiers) add(t.k);
    }
    add(ap);
    add(hk);
    add(pk);
    add(dk);
    for (const kernel * k : moe_kernels) add(k);
    return v;
}

inkling2::attn_tier inkling2::attn_tier_for(int app, int64_t base) const {
    if (!attn_v2) return {0, af};
    const sched::app_info ai = sched::get_app(app);
    const std::string     key = sched::attn_role_key(app);
    auto                  it  = attn_tiers.find(key);
    GGML_ASSERT(it != attn_tiers.end());
    const int64_t need = sched::history_len(ai.full, base, CL, CTX);
    for (const attn_tier & t : it->second) {
        if (t.hist > 0 && t.hist >= need) return t;
    }
    for (const attn_tier & t : it->second) {
        if (t.hist == 0) return t;
    }
    std::string have;
    for (const attn_tier & t : it->second) {
        have += (have.empty() ? "" : ",") + (t.hist ? std::to_string(t.hist) : std::string("full"));
    }
    GGML_ABORT("axera inkling2: app %d (%s) needs history %lld but has no window or full-bank tier (tiers: %s)\n",
               app, key.c_str(), (long long) need, have.c_str());
}

void inkling2::fill_weights(const std::map<std::string, ggml_tensor *> & t) {
    std::vector<const kernel_desc *> descs;
    if (layered) {
        for (const kernel * k : layered_weight_kernels()) descs.push_back(k->desc);
    } else {
        for (const kernel * k : {pk, dk}) {
            if (k) descs.push_back(k->desc);
        }
    }
    // one pass that lists every weight the graph does not expose, instead of aborting on the first
    std::vector<std::string> miss;
    std::set<std::string>    seen;
    for (const kernel_desc * kd : descs) {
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
    for (const kernel_desc * kd : descs) {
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
        for (const kernel_desc * kd : descs) {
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
    layered = man.layered.present;
    if (layered) {
        init_layered(t);
        return;
    }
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
    // Global layers hold CTX cells; read it from the kernel instead of assuming 2048.
    if (const io_desc * kgin = find_io(pk->desc->in, "keys_g")) {
        if (kgin->shape.size() == 4 && kgin->shape[1] >= 256) CTX = (int) kgin->shape[1];
    }
    GGML_ASSERT(CL == 1024 || CL == CTX);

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
    kvk_g = axera_cmm_alloc_bank((size_t) 8 * KVCH * CTX * sizeof(ggml_bf16_t));
    kvv_g = axera_cmm_alloc_bank((size_t) 8 * KVCH * CTX * sizeof(ggml_bf16_t));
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
    GGML_LOG_INFO("%s: vocab %d, KV %d cells, prefill %d rows/call, banks %.2f GiB\n", tag.c_str(), VOCAB, CTX, WP,
                  2.0 * (kvk_l->size + kvk_g->size) / 1073741824.0);
    inited = true;
}

void inkling2::init_layered(const std::map<std::string, ggml_tensor *> & t) {
    const layered_desc & L = man.layered;
    if (L.page_rows != 256 || L.slots != SLOTS || L.layers != LAYERS || L.loop_start_app != 6 ||
        L.loop_end_app != 42 || L.loop_period != 12 || L.loop_passes != 3) {
        GGML_ABORT("axera inkling2: layered manifest geometry is not the RL1 schedule\n");
    }
    attn_v2 = !L.attn_roles.empty();
    attn_tiers.clear();
    mirror_kv = false;
    if (attn_v2) {
        // A key the fixed schedule uses must exist; a key no app uses need not be loaded.  A used
        // key without a large enough window and without a full-bank tier is a hard error (no fallback).
        for (int app = 0; app < SLOTS; ++app) {
            const std::string key = sched::attn_role_key(app);
            if (!L.attn_roles.count(key)) {
                GGML_ABORT("axera inkling2: layered attn_roles lacks the %s role used by app %d\n",
                           key.c_str(), app);
            }
        }
        for (const auto & [key, descs] : L.attn_roles) {
            std::vector<attn_tier> tiers;
            for (const attn_role_tier & d : descs) {
                tiers.push_back({d.hist, &man.get(d.role)});
                if (d.hist > 0) mirror_kv = true;
            }
            std::sort(tiers.begin(), tiers.end(), [](const attn_tier & a, const attn_tier & b) {
                return std::make_pair(a.hist == 0, a.hist) < std::make_pair(b.hist == 0, b.hist);
            });
            attn_tiers[key] = std::move(tiers);
        }
        af = attn_tiers.count("l") ? attn_tiers.at("l").front().k : attn_tiers.begin()->second.front().k;
        // The four roles differ only in their (single-layer) weight inputs.  Every runtime input and
        // every output the host binds must agree, and every weight pack must be exactly the 24
        // single-layer views the host offsets into.
        static const char * shared_in[] = {
            "x", "pos", "rel_idx_l", "rel_idx_g", "mask_l", "mask_g",
            "keys_l", "values_l", "keys_g", "values_g", "kconv", "vconv", "paconv",
            "blocks_in", "block_count", "messages", "prev_blocks", "prev_count", "prev_hidden",
            "message_q",
        };
        for (const auto & [key, tiers] : attn_tiers) {
            for (const attn_tier & t : tiers) {
                const kernel * k = t.k;
                for (const char * nm : shared_in) {
                    const io_desc * ref = find_io(af->desc->in, nm);
                    const io_desc * got = find_io(k->desc->in, nm);
                    if (!ref || !got || ref->bytes != got->bytes || ref->shape != got->shape) {
                        GGML_ABORT("axera inkling2: attn role %s disagrees on input %s\n",
                                   k->desc->role.c_str(), nm);
                    }
                }
                for (const io_desc & ref : af->desc->out) {
                    const io_desc * got = find_io(k->desc->out, ref.name);
                    if (!got || ref.bytes != got->bytes || ref.shape != got->shape) {
                        GGML_ABORT("axera inkling2: attn role %s disagrees on output %s\n",
                                   k->desc->role.c_str(), ref.name.c_str());
                    }
                }
                for (const auto & [name, bytes] : k->desc->packs) {
                    const io_desc * d = find_io(k->desc->in, name);
                    if (!d || (size_t) LAYERS * d->bytes != bytes) {
                        GGML_ABORT("axera inkling2: attn role %s pack %s is not %d single-layer views\n",
                                   k->desc->role.c_str(), name.c_str(), LAYERS);
                    }
                }
            }
        }
    } else {
        if (L.attn_front.empty()) {
            GGML_ABORT("axera inkling2: layered manifest has neither attn_front nor attn_roles\n");
        }
        af = &man.get(L.attn_front);
    }
    ap = &man.get(L.attn_post);
    apb = L.post_batch.empty() ? nullptr : &man.get(L.post_batch);
    hk = &man.get(L.head);
    hk1 = L.head1.empty() ? nullptr : &man.get(L.head1);
    moe_kernels.clear();
    for (const std::string & role : L.moe) {
        moe_kernels.push_back(&man.get(role));
    }
    // The layered path never calls a fused whole-model prefill; ignore one if a package also carries it,
    // so its (possibly different) pack layout cannot pollute the layered weight banks.
    pk = nullptr;
    dk = man.has("decode") ? &man.get("decode") : nullptr;
    if (dk) {
        bool ok = true;
        for (const char * nm : {"kconv", "vconv", "paconv", "pmconv"}) {
            const io_desc * d = find_io(dk->desc->in, nm);
            if (!d || d->shape.size() != 3 || d->shape[1] != KW - 1) ok = false;
        }
        if (!ok) {
            GGML_LOG_WARN("%s: layered package decode kernel does not take the %d-row conv history; "
                          "tail rows will be refused\n", tag.c_str(), KW - 1);
            dk = nullptr;
        }
    }

    const io_desc * lg = find_io(hk->desc->out, "logits");
    GGML_ASSERT(lg && lg->shape.size() == 2);
    VOCAB = (int) lg->shape[1];
    WP = L.page_rows;

    const io_desc * klin = find_io(af->desc->in, "keys_l");
    const io_desc * kgin = find_io(af->desc->in, "keys_g");
    GGML_ASSERT(klin && kgin);
    auto kv_cells = [](const io_desc & d, const char * what) -> int {
        // v1.3 whole bank [slots, cells, NKV, HD]; v2.0 single slot [cells, NKV, HD].
        if (d.shape.size() == 4) return (int) d.shape[1];
        if (d.shape.size() == 3) return (int) d.shape[0];
        GGML_ABORT("axera inkling2: %s has rank %zu, expected 3 or 4\n", what, d.shape.size());
        return -1;
    };
    CL   = kv_cells(*klin, "keys_l");
    CTX  = kv_cells(*kgin, "keys_g");
    GGML_ASSERT(CL == 1024);
    GGML_ASSERT(CTX >= 256 && CTX % 256 == 0);
    if (man.context != CTX) {
        GGML_ABORT("axera inkling2: manifest context %lld differs from the layered KV cells %d\n",
                   (long long) man.context, CTX);
    }
    if (attn_v2) {
        for (const auto & [key, tiers] : attn_tiers) {
            const int cells = (key == "g" || key == "gm") ? CTX : CL;
            for (const attn_tier & t : tiers) {
                if (t.hist > cells) {
                    GGML_ABORT("axera inkling2: attn role %s has hist %d but its slot bank holds %d cells\n",
                               t.k->desc->role.c_str(), t.hist, cells);
                }
            }
        }
    }
    if (hk1) {
        const io_desc * x1 = find_io(hk1->desc->in, "x");
        const io_desc * b1 = find_io(hk1->desc->in, "blocks");
        const io_desc * l1 = find_io(hk1->desc->out, "logits");
        if (!x1 || x1->shape.size() != 2 || x1->shape[0] != 1 || x1->shape[1] != H ||
            !b1 || b1->shape.size() != 3 || b1->shape[0] != 8 || b1->shape[1] != 1 ||
            !l1 || l1->shape.size() != 2 || l1->shape[0] != 1 || l1->shape[1] != VOCAB) {
            GGML_ABORT("axera inkling2: head1 role %s does not take x[1,%d], blocks[8,1,%d], logits[1,%d]\n",
                       hk1->desc->role.c_str(), H, H, VOCAB);
        }
    }
    if (apb) {
        const int pb = man.layered.post_batch_pages;
        const io_desc * moe = find_io(apb->desc->in, "moe");
        const io_desc * res = find_io(apb->desc->in, "residual");
        const io_desc * y   = find_io(apb->desc->out, "y");
        if (!moe || moe->shape.size() != 2 || moe->shape[0] != (int64_t) pb * WP || moe->shape[1] != H ||
            !res || res->shape != moe->shape ||
            !y || y->shape != moe->shape) {
            GGML_ABORT("axera inkling2: post_batch role %s does not take %d pages of [%d,%d]\n",
                       apb->desc->role.c_str(), pb, pb * WP, H);
        }
    }
    if (mirror_kv && dk) {
        GGML_ABORT("axera inkling2: history-window tiers use a mirrored KV bank; the layered decode tail "
                   "kernel is not supported with this manifest (remove decode or use a full-bank package)\n");
    }

    MOE_MAX_R = 0;
    for (int r : L.moe_rows) MOE_MAX_R = std::max(MOE_MAX_R, r);
    MOE_MAX_P = MOE_MAX_R / WP;
    MOE_R = MOE_MAX_R;
    MOE_P = MOE_MAX_P;

    std::vector<const kernel_desc *> descs;
    for (const kernel * k : layered_weight_kernels()) descs.push_back(k->desc);
    std::map<std::string, size_t> allpacks;
    for (const kernel_desc * kd : descs) {
        for (const auto & [name, bytes] : kd->packs) {
            auto it = allpacks.emplace(name, bytes).first;
            it->second = std::max(it->second, bytes);
        }
    }
    for (const auto & [name, bytes] : allpacks) {
        wbank[name] = {axera_cmm_alloc_bank(bytes)};
    }
    for (const kernel_desc * kd : descs) {
        for (const auto & [name, bytes] : kd->packs) {
            GGML_ASSERT(wbank.count(name) && wbank.at(name).c->size >= bytes);
        }
    }

    auto alloc_io = [](std::map<std::string, iobank> & m, const io_desc & d) {
        if (!m.count(d.name)) m[d.name] = {axera_cmm_alloc(d.bytes)};
        GGML_ASSERT(m.at(d.name).c->size >= d.bytes);
    };
    auto persistent_in = [](const std::string & n) {
        return n == "keys_l" || n == "values_l" || n == "keys_g" || n == "values_g" ||
               n == "kconv" || n == "vconv" || n == "paconv" || n == "pmconv";
    };
    if (dk) {
        for (const io_desc & d : dk->desc->in) {
            if (is_runtime_in(d.name) && !persistent_in(d.name)) alloc_io(din, d);
        }
        for (const io_desc & d : dk->desc->out) alloc_io(dout, d);
    }

    const size_t local_stride  = sched::kv_slot_stride(CL, mirror_kv);
    const size_t global_stride = sched::kv_slot_stride(CTX, mirror_kv);
    kvk_l = axera_cmm_alloc_bank((size_t) 40 * KVCH * local_stride * sizeof(ggml_bf16_t));
    kvv_l = axera_cmm_alloc_bank((size_t) 40 * KVCH * local_stride * sizeof(ggml_bf16_t));
    kvk_g = axera_cmm_alloc_bank((size_t) 8 * KVCH * global_stride * sizeof(ggml_bf16_t));
    kvv_g = axera_cmm_alloc_bank((size_t) 8 * KVCH * global_stride * sizeof(ggml_bf16_t));
    kc  = axera_cmm_alloc_bank((size_t) SLOTS * (KW - 1) * 1024 * sizeof(float));
    vc  = axera_cmm_alloc_bank((size_t) SLOTS * (KW - 1) * 1024 * sizeof(float));
    pca = axera_cmm_alloc_bank((size_t) SLOTS * (KW - 1) * H * sizeof(float));
    pmc = axera_cmm_alloc_bank((size_t) SLOTS * (KW - 1) * H * sizeof(float));

    const size_t page_bytes = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t blocks_page = (size_t) 8 * page_bytes;
    const size_t group_bytes = (size_t) MOE_MAX_R * H * sizeof(ggml_bf16_t);
    const size_t blocks_bytes = (size_t) MOE_MAX_P * blocks_page;
    lh0              = axera_cmm_alloc(group_bytes);
    lh1              = axera_cmm_alloc(group_bytes);
    lresid           = axera_cmm_alloc(group_bytes);
    lmoe_in          = axera_cmm_alloc(group_bytes);
    lmoe_out         = axera_cmm_alloc(group_bytes);
    lblocks0         = axera_cmm_alloc(blocks_bytes);
    lblocks1         = axera_cmm_alloc(blocks_bytes);
    lpre_hidden      = axera_cmm_alloc(group_bytes);
    lpre_blocks      = axera_cmm_alloc(blocks_bytes);
    lprev_hidden     = axera_cmm_alloc(group_bytes);
    lprev_blocks     = axera_cmm_alloc(blocks_bytes);
    // ink_moe v3 declares an output-only moe_scratch.  Allocate the widest declared size once and
    // bind that same buffer to every MoE call (a v2 role without the output allocates nothing).
    std::vector<std::pair<std::string, size_t>> moe_outs;
    for (const kernel * k : moe_kernels) {
        for (const io_desc & d : k->desc->out) moe_outs.emplace_back(d.name, d.bytes);
    }
    const sched::moe_scratch_plan scratch = sched::moe_scratch_plan_for(moe_outs);
    lmoe_scratch_bytes = scratch.bytes;
    if (scratch.present && scratch.bytes > 0) lmoe_scratch = axera_cmm_alloc(scratch.bytes);
    lzero_msg        = axera_cmm_alloc((size_t) 4 * page_bytes);
    lmsgq            = axera_cmm_alloc((size_t) 4 * H * sizeof(float));
    lnew_k           = axera_cmm_alloc((size_t) NKV * WP * HD * sizeof(ggml_bf16_t));
    lnew_v           = axera_cmm_alloc((size_t) NKV * WP * HD * sizeof(ggml_bf16_t));
    // Sized from the kernel descriptors: a kernel may return one slot's three rows or the whole bank.
    auto out_bytes = [](const kernel * k, const char * n, size_t fallback) {
        const io_desc * d = find_io(k->desc->out, n);
        return d ? d->bytes : fallback;
    };
    lnew_kconv       = axera_cmm_alloc(out_bytes(af, "new_kconv", (size_t) (KW - 1) * 1024 * sizeof(float)));
    lnew_vconv       = axera_cmm_alloc(out_bytes(af, "new_vconv", (size_t) (KW - 1) * 1024 * sizeof(float)));
    lnew_paconv      = axera_cmm_alloc(out_bytes(af, "new_paconv", (size_t) (KW - 1) * H * sizeof(float)));
    lnew_pmconv      = axera_cmm_alloc(out_bytes(ap, "new_pmconv", (size_t) (KW - 1) * H * sizeof(float)));
    lcount_in        = axera_cmm_alloc(sizeof(int32_t));
    lcount_out       = axera_cmm_alloc(sizeof(int32_t));
    lhead_final      = axera_cmm_alloc(page_bytes);
    lhead_logits     = axera_cmm_alloc((size_t) WP * VOCAB * sizeof(float));
    lhead_ids        = axera_cmm_alloc((size_t) WP * sizeof(int32_t));
    lhead_blocks1    = hk1 ? axera_cmm_alloc((size_t) 8 * H * sizeof(ggml_bf16_t)) : axera_cmm();
    lscalar          = axera_cmm_alloc(NSCALAR * sizeof(int32_t));
    auto table_alloc = [&](const char * name) {
        const io_desc * d = find_io(af->desc->in, name);
        GGML_ASSERT(d);
        return axera_cmm_alloc(d->bytes);
    };
    lpos    = table_alloc("pos");
    lrel_l  = table_alloc("rel_idx_l");
    lrel_g  = table_alloc("rel_idx_g");
    lmask_l = table_alloc("mask_l");
    lmask_g = table_alloc("mask_g");

    const io_desc * mqx = find_io(af->desc->in, "message_q");
    if (mqx && !af->desc->packs.count("message_q")) {
        auto it = t.find("message_input_q.weight");
        if (it == t.end()) {
            GGML_ABORT("axera inkling2: layered message_q is a runtime input but the graph lacks message_input_q.weight\n");
        }
        GGML_ASSERT(it->second->type == GGML_TYPE_F32 && (size_t) ggml_nelements(it->second) * sizeof(float) >= 12 * 4 * H * sizeof(float));
        message_input = (const float *) it->second->data;
    }

    n_past = 0;
    reset  = true;
    clear_state();
    fill_weights(t);
    GGML_LOG_INFO("%s: layered prefill, vocab %d, KV %d cells, page %d rows, MoE variants %zu (max %d rows)\n",
                  tag.c_str(), VOCAB, CTX, WP, moe_kernels.size(), MOE_MAX_R);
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
    if (full || cl == CTX) return j < base ? j : -1;
    if (base <= j) return -1;
    return j + (int64_t) cl * ((base - 1 - j) / cl);
}

void inkling2::build_mask_prefill(std::vector<int32_t> & ridx, std::vector<float> & mask, const int32_t * pos, int n,
                                  bool full, int64_t base) {
    (void) pos;
    const int Cc = full ? CTX : CL;
    const int W = Cc + n;
    const char * ne = std::getenv("INKLING2_MASK_NEG");
    const float neg = ne ? (float) atof(ne) : -INFINITY;
    ridx.assign((size_t) n * W, 1024);
    mask.assign((size_t) n * W, neg);
    for (int i = 0; i < n; ++i) {
        const int64_t pt = base + i;
        int32_t * ri = ridx.data() + (size_t) i * W;
        float *   mk = mask.data() + (size_t) i * W;
        for (int64_t j = 0; j < Cc; ++j) {
            const int64_t pj = sched::cell_pos(j, base, full, CL, CTX);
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

// ABI v2.1: the kernel reads rel_idx/mask columns [0,hist) plus the page's last T columns.  The
// mirrored KV view starts at position base-need, so valid history is columns 0..need-1 in
// oldest->newest order; the rest of the window is masked.  At base=0 every history column is invalid.
void inkling2::build_mask_window(std::vector<int32_t> & ridx, std::vector<float> & mask, int n, bool full,
                                 int64_t base, int hist, int64_t need) {
    const int    Cc = full ? CTX : CL;
    const int    W  = Cc + n;
    const char * ne = std::getenv("INKLING2_MASK_NEG");
    const float  neg = ne ? (float) atof(ne) : -INFINITY;
    ridx.assign((size_t) n * W, 1024);
    mask.assign((size_t) n * W, neg);
    const int64_t first = base - need;
    for (int i = 0; i < n; ++i) {
        const int64_t pt = base + i;
        int32_t * ri = ridx.data() + (size_t) i * W;
        float *   mk = mask.data() + (size_t) i * W;
        for (int j = 0; j < hist; ++j) {
            if (j >= need) continue;  // columns past the real history stay masked
            const int64_t pj   = first + j;
            const int64_t dist = pt - pj;
            if (dist <= 0) continue;
            if (!full && dist >= CL) continue;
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
    const int Cc = full ? CTX : CL;
    const int W = Cc + 1;
    const char * ne = std::getenv("INKLING2_MASK_NEG");
    const float neg = ne ? (float) atof(ne) : -INFINITY;
    ridx.assign(W, 1024);
    mask.assign(W, neg);
    for (int64_t j = 0; j < Cc; ++j) {
        const int64_t pj = sched::cell_pos(j, n_past, full, CL, CTX);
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
        const int cells = local ? CL : CTX;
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
    build_mask_prefill(rl, ml, pos, n, false, n_past);
    build_mask_prefill(rg, mg, pos, n, true, n_past);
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

void inkling2::copy_blocks(axera_cmm & dst, axera_cmm & src, int pages, int count) {
    if (pages <= 0 || count <= 0) return;
    const size_t page_rows = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t page_span = (size_t) 8 * page_rows;
    const size_t span      = (size_t) count * page_rows;
    src->invalidate(src->vir, (size_t) pages * page_span);
    for (int p = 0; p < pages; ++p) {
        uint8_t * d = (uint8_t *) dst->vir + (size_t) p * page_span;
        const uint8_t * s = (const uint8_t *) src->vir + (size_t) p * page_span;
        memcpy(d, s, span);
        dst->flush(d, span);
    }
}

void inkling2::copy_last_block(axera_cmm & dst, axera_cmm & src, int pages, int count) {
    if (pages <= 0 || count <= 0) return;
    const size_t page_rows = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t page_span = (size_t) 8 * page_rows;
    for (int p = 0; p < pages; ++p) {
        uint8_t * d = (uint8_t *) dst->vir + (size_t) p * page_span;
        uint8_t * s = (uint8_t *) src->vir + (size_t) p * page_span + (size_t) (count - 1) * page_rows;
        src->invalidate(s, page_rows);
        memcpy(d, s, page_rows);
        dst->flush(d, page_rows);
    }
}

bool inkling2::call_attn(int app, int page, int pages, int64_t base) {
    (void) pages;
    const sched::app_info ai = sched::get_app(app);
    const int layer = ai.layer;
    const int pass  = ai.pass;
    const int slot  = ai.slot;
    const attn_tier tier = attn_tier_for(app, base);
    const kernel *  k    = tier.k;
    const int       hist = tier.hist;
    const int       cells = ai.full ? CTX : CL;
    const int64_t   need  = sched::history_len(ai.full, base, CL, CTX);
    const int       wstart = hist > 0 ? sched::window_start_cell(base, need, cells) : 0;
    const size_t page_rows = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t page_span = (size_t) 8 * page_rows;
    const size_t page_off  = (size_t) page * page_rows;

    std::vector<int32_t> posv(WP);
    for (int i = 0; i < WP; ++i) posv[i] = (int32_t) (base + i);
    memcpy(lpos->vir, posv.data(), (size_t) WP * sizeof(int32_t));

    std::vector<int32_t> rl, rg;
    std::vector<float>   ml, mg;
    if (hist > 0) {
        build_mask_window(rl, ml, WP, false, base, hist, need);
        build_mask_window(rg, mg, WP, true, base, hist, need);
    } else {
        build_mask_prefill(rl, ml, posv.data(), WP, false, base);
        build_mask_prefill(rg, mg, posv.data(), WP, true, base);
    }
    auto put_table = [&](axera_cmm & c, const void * p, size_t n, const char * name) {
        const io_desc * d = find_io(k->desc->in, name);
        GGML_ASSERT(d && d->bytes == n);
        memcpy(c->vir, p, n);
        c->flush(c->vir, n);
    };
    put_table(lpos, posv.data(), posv.size() * sizeof(int32_t), "pos");
    put_table(lrel_l, rl.data(), rl.size() * sizeof(int32_t), "rel_idx_l");
    put_table(lrel_g, rg.data(), rg.size() * sizeof(int32_t), "rel_idx_g");
    put_table(lmask_l, ml.data(), ml.size() * sizeof(float), "mask_l");
    put_table(lmask_g, mg.data(), mg.size() * sizeof(float), "mask_g");

    memset(lmsgq->vir, 0, lmsgq->size);
    if (pass != 0 && app < 42 && message_input) {
        const int j = (app - 18) % 12;
        memcpy(lmsgq->vir, message_input + (size_t) j * 4 * H, (size_t) 4 * H * sizeof(float));
    }
    lmsgq->flush(lmsgq->vir, lmsgq->size);

    int32_t * sc = (int32_t *) lscalar->vir;
    memset(sc, 0, NSCALAR * sizeof(int32_t));
    sc[scalar_slot("app_id")]     = app;
    sc[scalar_slot("layer_id")]   = layer;
    sc[scalar_slot("pass_id")]    = pass;
    sc[scalar_slot("hist_mode")]  = 0;
    sc[scalar_slot("block_count")] = *(const int32_t *) lcount_in->vir;
    sc[scalar_slot("prev_count")] = lprev_count;
    sc[scalar_slot("full_layer")]   = ai.full ? 1 : 0;
    sc[scalar_slot("use_messages")] = ai.use_messages ? 1 : 0;
    sc[scalar_slot("has_attn")]     = ai.has_attn ? 1 : 0;
    sc[scalar_slot("boundary")]     = ai.boundary ? 1 : 0;
    lscalar->flush(lscalar->vir, NSCALAR * sizeof(int32_t));

    auto scalar = [&](const io_desc & d) {
        const int i = scalar_slot(d.name);
        GGML_ASSERT(i >= 0);
        return io_view(lscalar, (size_t) i * sizeof(int32_t), sizeof(int32_t));
    };
    auto packed = [&](const io_desc & d) {
        auto it = wbank.find(d.name);
        if (it == wbank.end()) {
            GGML_ABORT("axera inkling2: layered input %s has no pack\n", d.name.c_str());
        }
        if (attn_v2 && k->desc->packs.count(d.name)) {
            // ABI v2.0: the kernel takes one physical layer's weights; bind its slice of the [24,...] bank.
            const size_t full = k->desc->packs.at(d.name);
            GGML_ASSERT(full == (size_t) LAYERS * d.bytes);
            GGML_ASSERT((size_t) (layer + 1) * d.bytes <= it->second.c->size);
            return io_view(it->second.c, (size_t) layer * d.bytes, d.bytes);
        }
        return axera_io(it->second.c, d.bytes);
    };

    auto kv_in = [&](axera_cmm & bank, const io_desc & d, bool local_bank) {
        // v2.0: [cells, NKV, HD] is the current slot; v1.3: [slots, cells, NKV, HD] is the bank.
        if (d.shape.size() == 3) {
            // The active bank uses the app's KV rank.  The other bank is not read by this role, but
            // still needs a valid view; slot 0 keeps it in bounds (as the rl3a harness does).
            const bool used = (local_bank == !ai.full);
            const int      cells_d = (int) d.shape[0];
            const int      start   = used ? wstart : 0;
            const size_t   cell_b  = (size_t) KVCH * sizeof(ggml_bf16_t);
            const size_t   off     = sched::kv_window_offset_cells(used ? sched::kv_index(app) : 0, cells_d,
                                                                   start, mirror_kv) * cell_b;
            GGML_ASSERT(off + d.bytes <= bank->size);
            return io_view(bank, off, d.bytes);
        }
        return axera_io(bank, d.bytes);
    };

    auto conv_in = [&](axera_cmm & bank, const io_desc & d) {
        return conv_slot_major(d) ? axera_io(bank, d.bytes)
                                  : io_view(bank, (size_t) slot * conv_slot_bytes(d), d.bytes);
    };

    std::vector<AX_ENGINE_IO_BUFFER_T> iv, ov;
    iv.reserve(k->desc->in.size());
    for (const io_desc & d : k->desc->in) {
        if (d.name == "x")                    iv.push_back(io_view(*lh_cur, page_off, page_rows));
        else if (d.name == "pos")             iv.push_back(axera_io(lpos, d.bytes));
        else if (d.name == "rel_idx_l")       iv.push_back(axera_io(lrel_l, d.bytes));
        else if (d.name == "rel_idx_g")       iv.push_back(axera_io(lrel_g, d.bytes));
        else if (d.name == "mask_l")          iv.push_back(axera_io(lmask_l, d.bytes));
        else if (d.name == "mask_g")          iv.push_back(axera_io(lmask_g, d.bytes));
        else if (d.name == "keys_l")          iv.push_back(kv_in(kvk_l, d, true));
        else if (d.name == "values_l")        iv.push_back(kv_in(kvv_l, d, true));
        else if (d.name == "keys_g")          iv.push_back(kv_in(kvk_g, d, false));
        else if (d.name == "values_g")        iv.push_back(kv_in(kvv_g, d, false));
        else if (d.name == "kconv")           iv.push_back(conv_in(kc, d));
        else if (d.name == "vconv")           iv.push_back(conv_in(vc, d));
        else if (d.name == "paconv")          iv.push_back(conv_in(pca, d));
        else if (d.name == "pmconv")          iv.push_back(conv_in(pmc, d));
        else if (d.name == "blocks_in")       iv.push_back(io_view(*lblocks_cur, (size_t) page * page_span, d.bytes));
        else if (d.name == "block_count")     iv.push_back(axera_io(lcount_in, d.bytes));
        else if (d.name == "messages")        iv.push_back(axera_io(lzero_msg, d.bytes));
        else if (d.name == "prev_blocks")     iv.push_back(io_view(lprev_blocks, (size_t) page * page_span, d.bytes));
        else if (d.name == "prev_count")      iv.push_back(scalar(d));
        else if (d.name == "prev_hidden")     iv.push_back(io_view(lprev_hidden, page_off, d.bytes));
        else if (d.name == "message_q")       iv.push_back(wbank.count("message_q") ? packed(d) : axera_io(lmsgq, d.bytes));
        else if (scalar_slot(d.name) >= 0)    iv.push_back(scalar(d));
        else                                  iv.push_back(packed(d));
    }
    ov.reserve(k->desc->out.size());
    for (const io_desc & d : k->desc->out) {
        if (d.name == "residual")          ov.push_back(io_view(lresid, page_off, d.bytes));
        else if (d.name == "moe_in")       ov.push_back(io_view(lmoe_in, page_off, d.bytes));
        else if (d.name == "new_k")        ov.push_back(axera_io(lnew_k, d.bytes));
        else if (d.name == "new_v")        ov.push_back(axera_io(lnew_v, d.bytes));
        else if (d.name == "new_kconv")    ov.push_back(axera_io(lnew_kconv, d.bytes));
        else if (d.name == "new_vconv")    ov.push_back(axera_io(lnew_vconv, d.bytes));
        else if (d.name == "new_paconv")   ov.push_back(axera_io(lnew_paconv, d.bytes));
        else if (d.name == "blocks_out")   ov.push_back(io_view(*lblocks_next, (size_t) page * page_span, d.bytes));
        else if (d.name == "new_block_count") ov.push_back(axera_io(lcount_out, d.bytes));
        else GGML_ABORT("axera inkling2: unknown %s output %s\n", k->desc->role.c_str(), d.name.c_str());
    }
    {
        char prof[128];
        if (hist > 0) snprintf(prof, sizeof(prof), "%s[hist=%d]", k->desc->role.c_str(), hist);
        else          snprintf(prof, sizeof(prof), "%s[hist=full]", k->desc->role.c_str());
        axera_timer tm(prof);
        k->run(iv, ov, k->desc->role.c_str());
    }
    commit_attn(app, base, WP);
    lcount_out->invalidate(lcount_out->vir, sizeof(int32_t));
    lblock_count = *(const int32_t *) lcount_out->vir;
    return true;
}

bool inkling2::call_moe(int app, int pages, int64_t base) {
    (void) base;
    GGML_ASSERT(mk && lmoe_R > 0);
    const sched::app_info ai = sched::get_app(app);
    const int layer = ai.layer;
    const int pass  = ai.pass;
    const size_t io_bytes = (size_t) lmoe_R * H * sizeof(ggml_bf16_t);
    memset(lmoe_out->vir, 0, io_bytes);
    lmoe_out->flush(lmoe_out->vir, io_bytes);

    int32_t * sc = (int32_t *) lscalar->vir;
    memset(sc, 0, NSCALAR * sizeof(int32_t));
    sc[scalar_slot("app_id")]   = app;
    sc[scalar_slot("layer_id")] = layer;
    sc[scalar_slot("pass_id")]  = pass;
    sc[scalar_slot("moe_rows")] = lmoe_R;
    lscalar->flush(lscalar->vir, NSCALAR * sizeof(int32_t));

    auto scalar = [&](const io_desc & d) {
        const int i = scalar_slot(d.name);
        GGML_ASSERT(i >= 0);
        return io_view(lscalar, (size_t) i * sizeof(int32_t), sizeof(int32_t));
    };
    auto packed = [&](const io_desc & d) {
        auto it = wbank.find(d.name);
        if (it == wbank.end()) GGML_ABORT("axera inkling2: layered MoE input %s has no pack\n", d.name.c_str());
        return axera_io(it->second.c, d.bytes);
    };
    std::vector<AX_ENGINE_IO_BUFFER_T> iv, ov;
    for (const io_desc & d : mk->desc->in) {
        if (d.name == "moe_in")           iv.push_back(axera_io(lmoe_in, d.bytes));
        else if (scalar_slot(d.name) >= 0) iv.push_back(scalar(d));
        else                              iv.push_back(packed(d));
    }
    for (const io_desc & d : mk->desc->out) {
        if (d.name == "moe_out") ov.push_back(axera_io(lmoe_out, d.bytes));
        else if (d.name == "moe_scratch") {
            // v3: output-only scratch, bound to the one buffer allocated at init and reused by all calls.
            GGML_ASSERT(lmoe_scratch && d.bytes <= lmoe_scratch_bytes);
            ov.push_back(axera_io(lmoe_scratch, d.bytes));
        }
        else GGML_ABORT("axera inkling2: unknown %s output %s\n", mk->desc->role.c_str(), d.name.c_str());
    }
    axera_timer tm(mk->desc->role.c_str());
    mk->run(iv, ov, mk->desc->role.c_str());
    (void) pages;
    return true;
}

bool inkling2::call_attn_post(int app, int page, int pages, int64_t base) {
    (void) pages;
    (void) base;
    const sched::app_info ai = sched::get_app(app);
    const int layer = ai.layer;
    const int pass  = ai.pass;
    const size_t page_rows = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t page_off  = (size_t) page * page_rows;
    const int slot  = ai.slot;

    int32_t * sc = (int32_t *) lscalar->vir;
    memset(sc, 0, NSCALAR * sizeof(int32_t));
    sc[scalar_slot("app_id")]   = app;
    sc[scalar_slot("layer_id")] = layer;
    sc[scalar_slot("pass_id")]  = pass;
    sc[scalar_slot("hist_mode")] = 0;
    sc[scalar_slot("full_layer")] = ai.full ? 1 : 0;
    lscalar->flush(lscalar->vir, NSCALAR * sizeof(int32_t));

    auto scalar = [&](const io_desc & d) {
        const int i = scalar_slot(d.name);
        GGML_ASSERT(i >= 0);
        return io_view(lscalar, (size_t) i * sizeof(int32_t), sizeof(int32_t));
    };
    auto packed = [&](const io_desc & d) {
        auto it = wbank.find(d.name);
        if (it == wbank.end()) GGML_ABORT("axera inkling2: layered post input %s has no pack\n", d.name.c_str());
        return axera_io(it->second.c, d.bytes);
    };
    std::vector<AX_ENGINE_IO_BUFFER_T> iv, ov;
    for (const io_desc & d : ap->desc->in) {
        if (d.name == "moe")             iv.push_back(io_view(lmoe_out, page_off, d.bytes));
        else if (d.name == "residual")   iv.push_back(io_view(lresid, page_off, d.bytes));
        else if (d.name == "pmconv") {
            iv.push_back(conv_slot_major(d) ? axera_io(pmc, d.bytes)
                                            : io_view(pmc, (size_t) slot * conv_slot_bytes(d), d.bytes));
        }
        else if (scalar_slot(d.name) >= 0) iv.push_back(scalar(d));
        else                             iv.push_back(packed(d));
    }
    for (const io_desc & d : ap->desc->out) {
        if (d.name == "y")               ov.push_back(io_view(*lh_next, page_off, d.bytes));
        else if (d.name == "new_pmconv") ov.push_back(axera_io(lnew_pmconv, d.bytes));
        else GGML_ABORT("axera inkling2: unknown %s output %s\n", ap->desc->role.c_str(), d.name.c_str());
    }
    {
        axera_timer tm(ap->desc->role.c_str());
        ap->run(iv, ov, ap->desc->role.c_str());
    }
    commit_post(app, WP);
    return true;
}

bool inkling2::call_post_batch(int app, int page, int pages, int64_t base) {
    (void) base;
    GGML_ASSERT(apb && pages > 1);
    const sched::app_info ai = sched::get_app(app);
    const int layer = ai.layer;
    const int pass  = ai.pass;
    const size_t page_rows = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t page_off  = (size_t) page * page_rows;
    const int slot  = ai.slot;

    int32_t * sc = (int32_t *) lscalar->vir;
    memset(sc, 0, NSCALAR * sizeof(int32_t));
    sc[scalar_slot("app_id")]     = app;
    sc[scalar_slot("layer_id")]   = layer;
    sc[scalar_slot("pass_id")]    = pass;
    sc[scalar_slot("hist_mode")]  = 0;
    sc[scalar_slot("full_layer")] = ai.full ? 1 : 0;
    lscalar->flush(lscalar->vir, NSCALAR * sizeof(int32_t));

    auto scalar = [&](const io_desc & d) {
        const int i = scalar_slot(d.name);
        GGML_ASSERT(i >= 0);
        return io_view(lscalar, (size_t) i * sizeof(int32_t), sizeof(int32_t));
    };
    auto packed = [&](const io_desc & d) {
        auto it = wbank.find(d.name);
        if (it == wbank.end()) GGML_ABORT("axera inkling2: layered post-batch input %s has no pack\n", d.name.c_str());
        return axera_io(it->second.c, d.bytes);
    };
    std::vector<AX_ENGINE_IO_BUFFER_T> iv, ov;
    for (const io_desc & d : apb->desc->in) {
        if (d.name == "moe")             iv.push_back(io_view(lmoe_out, page_off, d.bytes));
        else if (d.name == "residual")   iv.push_back(io_view(lresid, page_off, d.bytes));
        else if (d.name == "pmconv") {
            iv.push_back(conv_slot_major(d) ? axera_io(pmc, d.bytes)
                                            : io_view(pmc, (size_t) slot * conv_slot_bytes(d), d.bytes));
        }
        else if (scalar_slot(d.name) >= 0) iv.push_back(scalar(d));
        else                             iv.push_back(packed(d));
    }
    for (const io_desc & d : apb->desc->out) {
        if (d.name == "y")               ov.push_back(io_view(*lh_next, page_off, d.bytes));
        else if (d.name == "new_pmconv") ov.push_back(axera_io(lnew_pmconv, d.bytes));
        else GGML_ABORT("axera inkling2: unknown %s output %s\n", apb->desc->role.c_str(), d.name.c_str());
    }
    {
        axera_timer tm(apb->desc->role.c_str());
        apb->run(iv, ov, apb->desc->role.c_str());
    }
    commit_post(app, WP * pages);
    return true;
}

bool inkling2::call_head1(int page, int row_in_page) {
    GGML_ASSERT(hk1);
    const size_t page_rows = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t page_span = (size_t) 8 * page_rows;
    const size_t page_off  = (size_t) page * page_rows;
    GGML_ASSERT(row_in_page >= 0 && row_in_page < WP);
    const size_t row_off   = page_off + (size_t) row_in_page * H * sizeof(ggml_bf16_t);
    // head1 pairs one x row with the same row of every block.  The block bank is [8][WP][H], so that
    // row is gathered into a contiguous [8][1][H] staging buffer (36 KiB).  This must be the real
    // requested row: the last page of a prefill is padded, so it is usually not WP-1.
    (*lblocks_cur)->invalidate((char *) (*lblocks_cur)->vir + (size_t) page * page_span, page_span);
    ggml_bf16_t * bd = (ggml_bf16_t *) lhead_blocks1->vir;
    const ggml_bf16_t * bs = (const ggml_bf16_t *) ((char *) (*lblocks_cur)->vir + (size_t) page * page_span);
    for (int b = 0; b < 8; ++b) {
        memcpy(bd + (size_t) b * H, bs + (size_t) b * WP * H + (size_t) row_in_page * H,
               (size_t) H * sizeof(ggml_bf16_t));
    }
    lhead_blocks1->flush(lhead_blocks1->vir, (size_t) 8 * H * sizeof(ggml_bf16_t));

    int32_t * sc = (int32_t *) lscalar->vir;
    memset(sc, 0, NSCALAR * sizeof(int32_t));
    sc[scalar_slot("block_count")] = lblock_count;
    sc[scalar_slot("rows")]        = 1;
    lscalar->flush(lscalar->vir, NSCALAR * sizeof(int32_t));
    auto scalar = [&](const io_desc & d) {
        const int i = scalar_slot(d.name);
        GGML_ASSERT(i >= 0);
        return io_view(lscalar, (size_t) i * sizeof(int32_t), sizeof(int32_t));
    };
    auto packed = [&](const io_desc & d) {
        auto it = wbank.find(d.name);
        if (it == wbank.end()) GGML_ABORT("axera inkling2: layered head1 input %s has no pack\n", d.name.c_str());
        return axera_io(it->second.c, d.bytes);
    };
    std::vector<AX_ENGINE_IO_BUFFER_T> iv, ov;
    for (const io_desc & d : hk1->desc->in) {
        if (d.name == "x")                iv.push_back(io_view(*lh_cur, row_off, d.bytes));
        else if (d.name == "blocks")      iv.push_back(axera_io(lhead_blocks1, d.bytes));
        else if (scalar_slot(d.name) >= 0) iv.push_back(scalar(d));
        else                              iv.push_back(packed(d));
    }
    for (const io_desc & d : hk1->desc->out) {
        if (d.name == "final_hidden")      ov.push_back(axera_io(lhead_final, d.bytes));
        else if (d.name == "logits")       ov.push_back(axera_io(lhead_logits, d.bytes));
        else if (d.name == "token_id")     ov.push_back(axera_io(lhead_ids, d.bytes));
        else GGML_ABORT("axera inkling2: unknown %s output %s\n", hk1->desc->role.c_str(), d.name.c_str());
    }
    axera_timer tm(hk1->desc->role.c_str());
    hk1->run(iv, ov, hk1->desc->role.c_str());
    return true;
}

bool inkling2::call_head(int page, int first_row) {
    (void) first_row;
    const size_t page_rows = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t page_span = (size_t) 8 * page_rows;
    const size_t page_off  = (size_t) page * page_rows;
    int32_t * sc = (int32_t *) lscalar->vir;
    memset(sc, 0, NSCALAR * sizeof(int32_t));
    sc[scalar_slot("block_count")] = lblock_count;
    sc[scalar_slot("rows")]        = WP;
    lscalar->flush(lscalar->vir, NSCALAR * sizeof(int32_t));

    auto scalar = [&](const io_desc & d) {
        const int i = scalar_slot(d.name);
        GGML_ASSERT(i >= 0);
        return io_view(lscalar, (size_t) i * sizeof(int32_t), sizeof(int32_t));
    };
    auto packed = [&](const io_desc & d) {
        auto it = wbank.find(d.name);
        if (it == wbank.end()) GGML_ABORT("axera inkling2: layered head input %s has no pack\n", d.name.c_str());
        return axera_io(it->second.c, d.bytes);
    };
    std::vector<AX_ENGINE_IO_BUFFER_T> iv, ov;
    for (const io_desc & d : hk->desc->in) {
        if (d.name == "x")                iv.push_back(io_view(*lh_cur, page_off, page_rows));
        else if (d.name == "blocks")      iv.push_back(io_view(*lblocks_cur, (size_t) page * page_span, d.bytes));
        else if (scalar_slot(d.name) >= 0) iv.push_back(scalar(d));
        else                              iv.push_back(packed(d));
    }
    for (const io_desc & d : hk->desc->out) {
        if (d.name == "final_hidden")      ov.push_back(axera_io(lhead_final, d.bytes));
        else if (d.name == "logits")       ov.push_back(axera_io(lhead_logits, d.bytes));
        else if (d.name == "token_id")     ov.push_back(axera_io(lhead_ids, d.bytes));
        else GGML_ABORT("axera inkling2: unknown %s output %s\n", hk->desc->role.c_str(), d.name.c_str());
    }
    axera_timer tm(hk->desc->role.c_str());
    hk->run(iv, ov, hk->desc->role.c_str());
    return true;
}

void inkling2::commit_attn(int app, int64_t cell0, int rows) {
    const sched::app_info ai = sched::get_app(app);
    const bool full  = ai.full;
    const int  slot  = ai.slot;
    const int  cells = full ? CTX : CL;
    const int  kvi   = sched::kv_index(app);  // the bank's own slot order (40 local / 8 global), not the conv slot
    axera_cmm & kb = full ? kvk_g : kvk_l;
    axera_cmm & vb = full ? kvv_g : kvv_l;
    axera_timer tm_commit(mirror_kv ? "ink kv mirror copy+flush" : nullptr);
    const size_t slot_stride = sched::kv_slot_stride(cells, mirror_kv);
    const size_t slot_base   = (size_t) kvi * slot_stride;

    const io_desc * kd = find_io(af->desc->out, "new_k");
    GGML_ASSERT(kd && kd->shape.size() == 3);
    const bool head_major = kd->shape[0] == NKV && kd->shape[1] == WP;
    const bool row_major  = kd->shape[0] == WP && kd->shape[1] == NKV;
    GGML_ASSERT(head_major || row_major);
    const size_t dbytes = (size_t) NKV * WP * HD * sizeof(ggml_bf16_t);
    lnew_k->invalidate(lnew_k->vir, dbytes);
    lnew_v->invalidate(lnew_v->vir, dbytes);
    const ggml_bf16_t * sk = (const ggml_bf16_t *) lnew_k->vir;
    const ggml_bf16_t * sv = (const ggml_bf16_t *) lnew_v->vir;
    ggml_bf16_t *       dk_ = (ggml_bf16_t *) kb->vir;
    ggml_bf16_t *       dv_ = (ggml_bf16_t *) vb->vir;
    for (int t = 0; t < rows; ++t) {
        const int64_t cell = (cell0 + t) % cells;
        for (int h = 0; h < NKV; ++h) {
            const size_t so = head_major ? ((size_t) h * WP + t) * HD : ((size_t) t * NKV + h) * HD;
            const size_t doff = (slot_base + (size_t) cell) * KVCH + (size_t) h * HD;
            memcpy(dk_ + doff, sk + so, (size_t) HD * sizeof(ggml_bf16_t));
            memcpy(dv_ + doff, sv + so, (size_t) HD * sizeof(ggml_bf16_t));
            if (mirror_kv) {
                const size_t moff = doff + (size_t) cells * KVCH;
                memcpy(dk_ + moff, sk + so, (size_t) HD * sizeof(ggml_bf16_t));
                memcpy(dv_ + moff, sv + so, (size_t) HD * sizeof(ggml_bf16_t));
            }
        }
    }
    // Flush the written cells (a local ring may wrap once).
    int64_t c0 = cell0 % cells;
    int done = 0;
    while (done < rows) {
        const int run = (int) std::min<int64_t>(rows - done, cells - c0);
        const size_t off = (slot_base + (size_t) c0) * KVCH * sizeof(ggml_bf16_t);
        const size_t n   = (size_t) run * KVCH * sizeof(ggml_bf16_t);
        kb->flush((char *) kb->vir + off, n);
        vb->flush((char *) vb->vir + off, n);
        if (mirror_kv) {
            const size_t moff = off + (size_t) cells * KVCH * sizeof(ggml_bf16_t);
            kb->flush((char *) kb->vir + moff, n);
            vb->flush((char *) vb->vir + moff, n);
        }
        done += run;
        c0 = 0;
    }

    auto copy_conv = [&](const char * out, axera_cmm & src, axera_cmm & dst) {
        const io_desc * od = find_io(af->desc->out, out);
        GGML_ASSERT(od);
        const size_t per   = conv_slot_bytes(*od);
        const size_t off_s = conv_slot_major(*od) ? (size_t) slot * per : 0;
        const size_t off_d = (size_t) slot * per;
        src->invalidate((char *) src->vir + off_s, per);
        uint8_t * d = (uint8_t *) dst->vir + off_d;
        memcpy(d, (char *) src->vir + off_s, per);
        dst->flush(d, per);
    };
    copy_conv("new_kconv", lnew_kconv, kc);
    copy_conv("new_vconv", lnew_vconv, vc);
    copy_conv("new_paconv", lnew_paconv, pca);
}

void inkling2::commit_post(int app, int rows) {
    (void) rows;
    const int slot = sched::get_app(app).slot;
    const io_desc * od = find_io(ap->desc->out, "new_pmconv");
    const size_t per   = od ? conv_slot_bytes(*od) : (size_t) (KW - 1) * H * sizeof(float);
    const size_t off_s = (od && conv_slot_major(*od)) ? (size_t) slot * per : 0;
    const size_t off_d = (size_t) slot * per;
    lnew_pmconv->invalidate((char *) lnew_pmconv->vir + off_s, per);
    uint8_t * d = (uint8_t *) pmc->vir + off_d;
    memcpy(d, (char *) lnew_pmconv->vir + off_s, per);
    pmc->flush(d, per);
}

bool inkling2::run_layered_group(const uint16_t * x, const int32_t * pos, int g0, int pages, int64_t base) {
    (void) pos;
    (void) g0;
    const size_t page_bytes = (size_t) WP * H * sizeof(ggml_bf16_t);
    const size_t page_span  = (size_t) 8 * page_bytes;
    lh_cur = &lh0;
    lh_next = &lh1;
    lblocks_cur = &lblocks0;
    lblocks_next = &lblocks1;
    memcpy((*lh_cur)->vir, x, (size_t) pages * page_bytes);
    (*lh_cur)->flush((*lh_cur)->vir, (size_t) pages * page_bytes);
    memset((*lblocks_cur)->vir, 0, (size_t) pages * page_span);
    (*lblocks_cur)->flush((*lblocks_cur)->vir, (size_t) pages * page_span);
    lblock_count = 0;
    lpre_count = 0;
    lprev_count = 0;
    // ink_attn derives the message from prev_hidden / prev_blocks on every app, also before the first snapshot
    // (apps 0..17): they must read zeros there, not the previous group's app-29 snapshot.
    for (axera_cmm * c : { &lprev_hidden, &lpre_hidden }) {
        memset((*c)->vir, 0, (size_t) pages * page_bytes);
        (*c)->flush((*c)->vir, (size_t) pages * page_bytes);
    }
    for (axera_cmm * c : { &lprev_blocks, &lpre_blocks }) {
        memset((*c)->vir, 0, (size_t) pages * page_span);
        (*c)->flush((*c)->vir, (size_t) pages * page_span);
    }

    for (int app = 0; app < SLOTS; ++app) {
        const sched::app_info ai = sched::get_app(app);
        if (ai.restore_pre) {
            memcpy((*lh_cur)->vir, lpre_hidden->vir, (size_t) pages * page_bytes);
            (*lh_cur)->flush((*lh_cur)->vir, (size_t) pages * page_bytes);
            memcpy((*lblocks_cur)->vir, lpre_blocks->vir, (size_t) pages * page_span);
            (*lblocks_cur)->flush((*lblocks_cur)->vir, (size_t) pages * page_span);
            lblock_count = lpre_count;
        }
        memset(lmoe_in->vir, 0, (size_t) lmoe_R * H * sizeof(ggml_bf16_t));
        lmoe_in->flush(lmoe_in->vir, (size_t) lmoe_R * H * sizeof(ggml_bf16_t));
        *(int32_t *) lcount_in->vir = lblock_count;
        lcount_in->flush(lcount_in->vir, sizeof(int32_t));
        for (int p = 0; p < pages; ++p) {
            call_attn(app, p, pages, base + (int64_t) p * WP);
        }
        call_moe(app, pages, base);
        int p = 0;
        if (apb) {
            const int pb = man.layered.post_batch_pages;
            for (; p + pb <= pages; p += pb) {
                if (!call_post_batch(app, p, pb, base + (int64_t) p * WP)) return false;
            }
        }
        for (; p < pages; ++p) {
            if (!call_attn_post(app, p, pages, base + (int64_t) p * WP)) return false;
        }
        std::swap(lh_cur, lh_next);
        std::swap(lblocks_cur, lblocks_next);

        if (ai.save_pre) {
            memcpy(lpre_hidden->vir, (*lh_cur)->vir, (size_t) pages * page_bytes);
            lpre_hidden->flush(lpre_hidden->vir, (size_t) pages * page_bytes);
            copy_blocks(lpre_blocks, *lblocks_cur, pages, lblock_count);
            lpre_count = lblock_count;
        } else if (ai.save_prev) {
            memcpy(lprev_hidden->vir, (*lh_cur)->vir, (size_t) pages * page_bytes);
            lprev_hidden->flush(lprev_hidden->vir, (size_t) pages * page_bytes);
            copy_last_block(lprev_blocks, *lblocks_cur, pages, lblock_count);
            lprev_count = 1;
        }
    }
    return true;
}

bool inkling2::run_layered(const uint16_t * x, const int32_t * pos, int n, ggml_cgraph * g, ggml_tensor * logits) {
    const int pages_total = n / WP;
    const int tail = n - pages_total * WP;
    const int64_t n0 = n_past;

    if (pages_total > 0) {
        // App order is mandatory, so the plan only decides how many pages share one MoE call and which
        // MoE row variant does it.  Pages of a group are one causal sequence and are always within one app.
        const std::vector<sched::group_plan> plan =
            sched::plan_groups(pages_total, n0, CTX, WP, man.layered.moe_rows, MOE_MAX_P);
        int planned = 0;
        for (const sched::group_plan & gp : plan) planned += gp.pages;
        if (planned != pages_total) {
            GGML_LOG_ERROR("%s: layered prefill cannot place %d pages in the %d-cell context\n", tag.c_str(),
                           pages_total, CTX);
            return false;
        }
        std::vector<int> wanted;
        collect_wanted_rows(g, logits, wanted);
        for (const sched::group_plan & gp : plan) {
            const int64_t base = n0 + (int64_t) gp.start_page * WP;
            lmoe_R     = gp.rows;
            lmoe_pages = gp.rows / WP;
            mk         = moe_kernels[gp.variant];
            if (!run_layered_group(x + (size_t) gp.start_page * WP * H, pos + gp.start_page * WP,
                                   gp.start_page, gp.pages, base)) {
                return false;
            }
            for (int p = 0; p < gp.pages; ++p) {
                const int first_row = (gp.start_page + p) * WP;
                if (!sched::page_has_wanted_row(wanted, first_row, WP)) continue;
                if (hk1 && wanted.size() == 1) {
                    if (!call_head1(p, wanted[0] - first_row)) return false;
                    publish_logits(g, logits, lhead_logits, 1, wanted[0]);
                } else {
                    if (!call_head(p, first_row)) return false;
                    publish_logits(g, logits, lhead_logits, WP, first_row);
                }
            }
        }
    }
    n_past = n0 + pages_total * WP;

    if (tail > 0) {
        if (!dk) {
            GGML_LOG_ERROR("%s: %d tail rows but the layered package has no decode kernel\n", tag.c_str(), tail);
            return false;
        }
        // The tail (and a 1-row generation batch) replays through the whole-model decode kernel one row at a
        // time; like the fused path, only the trailing logits rows llama.cpp asked for are published.
        const int n_out = (int) logits->ne[1];
        for (int i = pages_total * WP; i < n; ++i) {
            if (!run_decode_row(x + (size_t) i * H, pos[i])) return false;
            if (n_out > 0 && i >= n - n_out) {
                axera_timer tm_lg("ink logits out");
                auto & lg = dout.at("logits");
                lg.c->invalidate(lg.c->vir, (size_t) VOCAB * sizeof(float));
                auto * dctx = ggml_backend_buffer_is_axera(logits->buffer)
                                  ? (ggml_backend_axera_buffer_context *) logits->buffer->context : nullptr;
                float * o = (float *) ((char *) logits->data + (size_t) (i - (n - n_out)) * logits->nb[1]);
                memcpy(o, lg.c->vir, (size_t) VOCAB * sizeof(float));
                if (dctx) {
                    dctx->flush(o, VOCAB * sizeof(float));
                    dctx->clean_p     = o;
                    dctx->clean_n     = VOCAB * sizeof(float);
                    dctx->clean_epoch = axera_graph_epoch;
                }
            }
        }
    }
    return true;
}

void inkling2::collect_wanted_rows(ggml_cgraph * g, ggml_tensor * logits, std::vector<int> & wanted) {
    wanted.clear();
    const int n_out = (int) logits->ne[1];
    if (n_out == 0) return;
    ggml_tensor * out_ids = names.find("out_ids");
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
    if (out_ids) {
        const int32_t * ids = (const int32_t *) out_ids->data;
        for (int r = 0; r < n_out; ++r) wanted.push_back(ids[r]);
    } else {
        for (int r = 0; r < n_out; ++r) wanted.push_back(r);
    }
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

void inkling2::publish_logits(ggml_cgraph * g, ggml_tensor * logits, axera_cmm & src, int T, int first_row) {
    GGML_ASSERT(logits && logits->type == GGML_TYPE_F32 && logits->ne[0] == VOCAB);
    const int n_out = (int) logits->ne[1];
    if (n_out == 0) return;
    src->invalidate(src->vir, (size_t) T * VOCAB * sizeof(float));
    const float * s = (const float *) src->vir;
    ggml_tensor * out_ids = names.find("out_ids");
    // T is this page's rows; the batch has batch_rows rows (a batch runs as several page/MoE groups)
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
        if (row < first_row || row >= first_row + T) continue;
        float * o = (float *) ((char *) logits->data + (size_t) r * logits->nb[1]);
        memcpy(o, s + (size_t) (row - first_row) * VOCAB, VOCAB * sizeof(float));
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
    if (n_past + T > CTX) {
        // the kernels keep C = 2048 cells; a longer context needs a bigger build (the adapter cannot see a shift)
        GGML_LOG_ERROR("%s: context would reach %lld cells, the kernels hold %d\n", tag.c_str(),
                       (long long) (n_past + T), CTX);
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
    if (layered) {
        return run_layered((const uint16_t *) xb.data(), pbuf.data(), T, g, logits)
                   ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }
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

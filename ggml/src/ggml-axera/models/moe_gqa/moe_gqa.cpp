// Axera NPU backend: the 48-layer GQA MoE models on NVFP4 group kernels (H 2048, 32 q / 4 kv heads of 128,
// 128 experts top-8): Hy-MT2-30B-A3B (manifest hy_mt2) and Qwen3-VL-30B-A3B's language tower (q3vl30).
//
// The manifest has two required merged kernels and optional Omni generation profiles:
//   decode   all 48 layers statically expanded as weight groups g0_.. for one token, then the final RMSNorm
//            and NVFP4 output head.  Hy-MT2: a dense layer 0 and groups of 12, 12, 12, 11 MoE layers;
//            Qwen3-VL: eight groups of six.
//   prefill  a 4096-row workspace whose graph holds one reusable MoE body (plus Hy-MT2's dense layer 0).
//            The host launches it once per decode MoE group, rebinding the body to that group's banks
//            (Hy-MT2 gates layer 0 to the first call and the body to 11 layers on the last), and the last
//            call computes the head for the wanted rows.
// The weights come from a GGUF quantized once to standard GGML NVFP4 blocks with one F32 .scale sidecar
// per quantization slice; loading copies the codewords and the per-16-input UE4M3 scales into the kernels'
// banks and the sidecar is the kernels' FP32 scale2.
//
// What the manifest's descriptors decide:
//   KV      g<i>_kv<j>: one BF16 [pages][2][256][4][128] pool per layer, allocated from -c (Qwen3-VL);
//           g<i>_b0_kv: the KV is part of the group's bank, its compiled page extent (Hy-MT2).
//   RoPE    a cos / sin bank of [cells][64]: one table from the graph's RoPE (Hy-MT2); a [rows][64] input:
//           llama.cpp's IMROPE for each row's four positions (Qwen3-VL).
//   planes  a deepstack input: three more H planes after each token row, added by the first call's
//           layers 1..3 (Qwen3-VL); later calls see zero planes.
//   norms   a norm bank the prefill graph takes in BF16 and decode in F32 gets a BF16 mirror per group.
// seqstate owns page restart points and replay; there is no recurrent state.

#include "../model.h"
#include "omni-prefill.h"
#include "omni-input.h"
#include "../../core/seqstate.h"
#include "../../core/unified_runs.h"
#include "../../core/argmax_state.h"
#include "../../core/quant.h"
#include "../../ops/ops.h"
#include "../../ops/llm.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ggml-axera.h"

static thread_local ggml_axera_omni_cb omni_callback = nullptr;
static thread_local void * omni_user = nullptr;

void ggml_backend_axera_set_omni_cb(ggml_axera_omni_cb callback, void * user) {
    omni_callback = callback;
    omni_user = user;
}

namespace axera {
namespace {

constexpr int PG = 256;
constexpr int WP_MAX = 4096;
constexpr int H = 2048;
constexpr int KVH = 4;
constexpr int HD = 128;
constexpr int E = 128;
constexpr int LAYERS = 48;
constexpr int PLANES = 3;  // Qwen3-VL's deepstack planes
constexpr int KV_HEADROOM = WP_MAX / PG;  // pages a 4096-row prefill call writes from its first page

// what the descriptors do not say
struct moe_family {
    const char * model;
    const char * magic;
    uint32_t     version;
    int          small_batch;  // a prefill batch below this replays rows through decode (0: never)
    float        rope_base;    // IMROPE freq_base when rope_table == false
};

constexpr moe_family families[] = {
    { "hy_mt2",         "HYMT2S1", 4, 64, 5000000.0f },
    { "q3vl30",         "Q3VL30S", 2,  0, 5000000.0f },
    { "babelfish",      "BBLFSH1", 1,  0, 1000000.0f },
    { "qwen3_omni_moe", "BBLFSH1", 1,  0, 1000000.0f },
};

using call = npu_call;

struct group_info {
    int         first = 0;
    int         layers = 0;
    bool        dense = false;
    std::string pre;  // g<i>_
};

// g<digit>_...: the group of a layer bank; -1 otherwise
static int group_of(const std::string & n) {
    return n.size() >= 3 && n[0] == 'g' && std::isdigit((unsigned char) n[1]) && n[2] == '_' ? n[1] - '0' : -1;
}

// g<i>_kv<j>: a per-layer KV pool input; j or -1
static int pool_kv(const std::string & n) {
    return group_of(n) >= 0 && n.compare(3, 2, "kv") == 0 && n.size() > 5 && std::isdigit((unsigned char) n[5])
               ? std::atoi(n.c_str() + 5) : -1;
}

static bool starts_with(const std::string & n, const std::string & p) {
    return n.size() >= p.size() && n.compare(0, p.size(), p) == 0;
}

class moe_gqa final : public model, public seq_model {
  public:
    explicit moe_gqa(const manifest & m) : man(m) {
        for (const auto & f : families) {
            if (m.model == f.model) fam = &f;
        }
        GGML_ASSERT(fam);
        tag = std::string("axera ") + fam->model;
    }

    ggml_status compute(ggml_cgraph * g) override;
    size_t      state_size(uint32_t flags) const override;
    size_t      state_write(void * dst, size_t size, uint32_t flags) override;
    size_t      state_read(const void * src, size_t size, uint32_t flags) override;
    size_t      state_seq_size(int32_t seq_id, uint32_t flags) const override;
    size_t      state_seq_write(int32_t seq_id, void * dst, size_t size, uint32_t flags) override;
    size_t      state_seq_read(int32_t seq_id, const void * src, size_t size, uint32_t flags) override;
    void        memory_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) override;
    void        memory_seq_cp(int32_t seq_id_src, int32_t seq_id_dst, int32_t p0, int32_t p1) override;
    int         last_state_status() const override { return last_seq_status; }

    seq_caps seq_get_caps() const override { return seq_caps{ PG, IN, 0, cells, 0, 0, true }; }
    void     seq_state_save(uint8_t * dst) override { (void) dst; }
    void     seq_state_load(const uint8_t * src) override { (void) src; }
    bool seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) override;
    bool seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) override;
    void seq_rows(int batch_row0, int n, uint16_t * dst) override;

  private:
    const manifest &   man;
    const moe_family * fam = nullptr;
    std::string        tag;
    graph_names        names;
    const void *       bound = nullptr;
    int                L = 0;
    int64_t            cells = 0;

    // from the descriptors
    int  IN = H;            // a token row: x, then the deepstack planes
    int  VOCAB = 0;
    int  head_rows_n = 0;   // the prefill head's rows
    bool rope_table = false;
    bool kv_pools = false;

    using bmap = std::map<std::string, axera_cmm>;
    bmap                    gbank;   // head weights (and Hy-MT2's RoPE tables)
    std::vector<bmap>       chunks;  // one bank map per decode group
    bmap                    pre_bf16;  // BF16 mirrors of the norm banks the prefill graph takes in BF16
    std::vector<axera_cmm>  KVL;     // the per-layer KV pools
    std::vector<std::pair<const axera_cmm *, size_t>> kv_layer;  // each layer's KV: pool or bank, offset
    int                     kv_pages = 0;
    size_t                  kv_page_b = 0;
    bmap                    io;        // 4096-row prefill and decode IO
    bmap                    io_small;  // optional 1024-row prefill IO (role prefill_small)
    bmap *                  active_io = &io;  // the buffers holding the latest head logits
    std::map<std::string, uint32_t> bank_n, bank_dtype, bank_slot;
    std::vector<group_info> groups;   // decode / weight groups
    std::vector<group_info> pgroups;  // prefill graph groups
    int                     pre_calls = 1;
    int                     body0 = 0;  // the first decode group the prefill body maps to
    int                     wp = WP_MAX;
    int                     wp_small = 0;

    struct prefill_profile {
        int width;
        int heads;
        std::vector<call> calls;
    };
    std::vector<prefill_profile> profiles;
    bool last_only = false;

    struct bdec_profile {
        std::string       role;
        int               rows;
        std::vector<call> calls;
    };
    std::vector<bdec_profile> bdec_profiles;

    std::vector<call>      pre, pre_small, dec;
    std::vector<axera_cmm> route_cmm;  // the kernels' top-k expert ids: 0 big, 1 small

    // multi-slot concurrency (roles decode.batch* with -np > 1)
    bool                              multi_slot = false;
    int                               bdec_rows = 0;
    int                               n_slots = 1;
    int                               pages_per_slot = 0;
    int                               kv_trash_page = 0;
    std::vector<int64_t>              slot_cell;
    std::vector<int32_t>              slot_last_t;
    std::vector<std::vector<int32_t>> slot_pos_t;
    std::vector<int32_t>              unified_sids_buf;
    std::vector<unified_slot_state>   unified_state_buf;
    std::vector<unified_slot_run>     unified_runs_buf;

    std::vector<uint16_t>     xbuf;
    std::vector<ggml_bf16_t>  input_rows;
    std::vector<int32_t>      pbuf;
    const ggml_bf16_t *       batch_rows = nullptr;
    bool                      inited = false;
    std::unique_ptr<seqstate> seq;
    int                       last_seq_status = 0;

    // the output head computed by the last kernel call
    int  head_first = 0, head_n = 0;
    bool head_logits_valid = true;
    // a small batch replayed through decode collects its per-row logits here
    std::vector<float> small_logits;
    bool               small_head = false;

    bool io_name(const std::string & n) const {
        return n == "x" || n == "position_ids" || n == "indptr" || n == "indices" || n == "last_page_len" ||
               n == "cache_location" || n == "request_count" || n == "valid_kv_len" || n == "head_x" ||
               n == "head_rows" || n == "head_run" || n == "layer0_run" || n == "body_run" || n == "deepstack" ||
               n == "ds_run" || (!rope_table && (n == "cos" || n == "sin")) || n == "head_logits" ||
               n == "head_ids" || n == "head_top_vals" || n == "head_topk_v" || n == "head_topk_i" ||
               n == "head_vmax" || n == "head_sumexp" || n == "valid_tokens" || starts_with(n, "dbg_");
    }
    void record_slot_cells(int slot, int64_t c0, int len, const int32_t * p4_r0) {
        if (slot < 0 || slot >= n_slots || len <= 0) {
            return;
        }
        auto & pts = slot_pos_t[(size_t) slot];
        const size_t need_n = (size_t) (c0 + len);
        if (pts.size() < need_n) {
            pts.resize(need_n, 0);
        }
        for (int k = 0; k < len; ++k) {
            pts[(size_t) (c0 + k)] = p4_r0[(size_t) k * 4];
        }
        slot_cell[(size_t) slot]   = c0 + len;
        slot_last_t[(size_t) slot] = p4_r0[(size_t) (len - 1) * 4];
    }
    int64_t pos_to_cell(int slot, int32_t pos_t) const {
        if (slot < 0 || slot >= n_slots || pos_t <= 0) {
            return 0;
        }
        const auto & pts = slot_pos_t[(size_t) slot];
        const int64_t lim = std::min<int64_t>(slot_cell[(size_t) slot], (int64_t) pts.size());
        int64_t c = 0;
        while (c < lim && pts[(size_t) c] < pos_t) {
            ++c;
        }
        return c;
    }
    void reset_all_slots() {
        slot_cell.assign((size_t) n_slots, 0);
        slot_last_t.assign((size_t) n_slots, -1);
        for (auto & v : slot_pos_t) {
            v.clear();
        }
    }
    void init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node,
              const ggml_tensor * inp_pos);
    void fill_bank(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node,
                   const ggml_tensor * inp_pos);
    void bind_calls(std::vector<call> & calls, const kernel & k, bool prefill, bmap & bufs, axera_cmm * route);
    void run_prefill_page(int64_t cell, int rows, const uint16_t * x, const int32_t * p4, int64_t batch_cell0,
                          bool need_head, int pbase = 0, const std::vector<int> * head_sel = nullptr,
                          bool small = false);
    void run_decode_row(int64_t cell, const uint16_t * x, const int32_t * p4, int pbase = 0,
                        bool invalidate_logits = true);
    void run_batch_decode(int n, const int * slots, const int64_t * slot_cells, const uint16_t * x, const int32_t * p4,
                          bool invalidate_logits = true);
    bdec_profile & select_bdec_profile(int n);
    ggml_status compute_multi_slot(ggml_cgraph * g, ggml_tensor * logits, const std::vector<ggml_bf16_t> & xb, int T,
                                   const ggml_tensor * k_idxs, const ggml_tensor * kqm);
    const int32_t * output_rows(ggml_cgraph * g, int n_out, int T);
    void publish_logits(ggml_cgraph * g, ggml_tensor * logits, const int32_t * rows);
    kv_state_format state_format() const;
    cmm_kv_pools    state_pools() const;

    const ggml_tensor * need(const std::map<std::string, ggml_tensor *> & t, const std::string & n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            GGML_ABORT("%s: %s is not in the graph\n", tag.c_str(), n.c_str());
        }
        return it->second;
    }
    const ggml_tensor * nv_scale(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * w) const {
        std::string n = w->name;
        const std::string suffix = ".weight";
        if (n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
            n.resize(n.size() - suffix.size());
        }
        n += ".scale";
        auto it = t.find(n);
        if (it == t.end()) {
            GGML_ABORT("%s: NVFP4 tensor %s has no F32 .scale sidecar\n", tag.c_str(), w->name);
        }
        GGML_ASSERT(it->second->type == GGML_TYPE_F32 && ggml_nelements(it->second) >= 1);
        return it->second;
    }
    const axera_cmm & at(const bmap & b, const std::string & name) const {
        auto i = b.find(name);
        if (i == b.end()) {
            GGML_ABORT("%s: %s is not a bank of this call\n", tag.c_str(), name.c_str());
        }
        return i->second;
    }
    uint8_t * slot(const bmap & b, const std::string & name, int layer) const {
        auto i = b.find(name);
        auto s = bank_slot.find(name);
        if (i == b.end() || s == bank_slot.end()) {
            GGML_ABORT("%s: %s is not a layer bank\n", tag.c_str(), name.c_str());
        }
        return (uint8_t *) i->second->vir + (size_t) layer * s->second;
    }
};

static const io_desc * find_io(const std::vector<io_desc> & v, const std::string & n) {
    auto it = std::find_if(v.begin(), v.end(), [&](const io_desc & d) { return d.name == n; });
    return it == v.end() ? nullptr : &*it;
}

// Each compact graph runs serially in the large graph's buffers. Only the workspace
// and the number of output positions may shrink. Weight banks and KV remain identical.
static int checked_prefill_width(const kernel_desc & full, const kernel_desc & compact, int heads) {
    const auto * x = find_io(compact.in, "x");
    GGML_ASSERT(x && x->shape.size() == 2 && x->shape[0] > 0 && x->shape[0] <= WP_MAX && x->shape[0] % PG == 0);
    const int width = (int) x->shape[0];
    auto check = [&](const std::vector<io_desc> & base, const std::vector<io_desc> & small) {
        GGML_ASSERT(base.size() == small.size());
        for (const auto & d : base) {
            const auto * other = find_io(small, d.name);
            auto shape = d.shape;
            auto bytes = d.bytes;
            if (d.name == "x" || d.name == "position_ids" || d.name == "cos" || d.name == "sin" ||
                d.name == "deepstack" || d.name == "output") {
                const size_t axis = d.name == "deepstack" ? 1 : 0;
                GGML_ASSERT(shape.size() > axis && shape[axis] == WP_MAX && bytes % WP_MAX == 0);
                shape[axis] = width;
                bytes = bytes / WP_MAX * width;
            } else if (d.name == "head_rows" || d.name == "head_x" || d.name == "head_ids" || d.name == "head_logits") {
                GGML_ASSERT(!shape.empty() && shape[0] == 256 && bytes % 256 == 0);
                shape[0] = heads;
                bytes = bytes / 256 * heads;
            }
            if (!other || other->dtype != d.dtype || other->shape != shape || other->bytes != bytes) {
                GGML_ABORT("incompatible compact prefill tensor %s\n", d.name.c_str());
            }
        }
    };
    check(full.in, compact.in);
    check(full.out, compact.out);
    return width;
}

void moe_gqa::init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node,
                   const ggml_tensor * inp_pos) {
    const kernel & pk = man.get("prefill");
    const kernel & dk = man.get("decode");
    // Omni's single-head profiles share the full workspace. Other families use a separate small workspace.
    const bool is_omni = man.model == "qwen3_omni_moe";
    const kernel * pks = !is_omni && man.has("prefill_small") ? &man.get("prefill_small") : nullptr;
    // Discover all decode.batch* bucket kernels (e.g. decode.batch4, decode.batch, decode.batch16)
    // using descriptors first so lazy buckets larger than needed for -np never load into NPU memory.
    struct bdec_cand {
        std::string    role;
        int            rows;
        const kernel * k;
    };
    std::vector<bdec_cand> bdec_cands;
    if (axera_n_seq_max() > 1) {
        const int want_slots = (int) axera_n_seq_max();
        std::vector<std::pair<int, std::string>> raw_cands;
        for (const auto & [role, kd] : man.kernels) {
            if (role != "decode.batch" && role.rfind("decode.batch", 0) != 0) {
                continue;
            }
            const io_desc * bvl = find_io(kd.in, "valid_kv_len");
            GGML_ASSERT(bvl && !bvl->shape.empty() && bvl->shape[0] > 1 && bvl->shape[0] <= 16);
            raw_cands.push_back({ (int) bvl->shape[0], role });
        }
        std::sort(raw_cands.begin(), raw_cands.end());
        for (const auto & [rows, role] : raw_cands) {
            bdec_cands.push_back({ role, rows, &man.get(role) });
            if (rows >= want_slots) {
                break;  // smallest sufficient top bucket reached; skip loading wider unused buckets
            }
        }
    }
    multi_slot = !bdec_cands.empty() && axera_n_seq_max() > 1;
    if (multi_slot) {
        for (size_t i = 1; i < bdec_cands.size(); ++i) {
            GGML_ASSERT(bdec_cands[i].rows > bdec_cands[i - 1].rows);
        }
        bdec_rows = bdec_cands.back().rows;
        n_slots   = (int) axera_n_seq_max();
        GGML_ASSERT(n_slots > 1 && n_slots <= bdec_rows && bdec_rows <= 16);
    }

    const io_desc * hl = find_io(dk.desc->in, "head_logits");
    const io_desc * phr = find_io(pk.desc->in, "head_rows");
    const io_desc * cs = find_io(dk.desc->in, "cos");
    GGML_ASSERT(hl && hl->shape.size() == 2 && phr && cs && !cs->shape.empty());
    VOCAB       = (int) hl->shape[1];
    head_rows_n = (int) (phr->bytes / sizeof(int32_t));
    rope_table  = cs->shape[0] > 1;
    kv_pools    = find_io(dk.desc->in, "g0_kv0") != nullptr;
    IN          = find_io(pk.desc->in, "deepstack") ? (1 + PLANES) * H : H;

    auto scan_groups = [&](const kernel & k, std::vector<group_info> & out) {
        out.clear();
        int first = 0;
        for (int gi = 0; gi < 10; ++gi) {
            const std::string pre = "g" + std::to_string(gi) + "_";
            const io_desc * q = find_io(k.desc->in, pre + "b0_attn_w_q");
            if (!q || q->shape.empty()) {
                break;
            }
            const int n = (int) q->shape[0];
            out.push_back({ first, n, find_io(k.desc->in, pre + "b0_mlp_w_norm") != nullptr, pre });
            first += n;
        }
    };
    scan_groups(pk, pgroups);
    scan_groups(dk, groups);
    std::vector<group_info> sgroups;
    if (pks) {
        scan_groups(*pks, sgroups);
    }
    int grouped = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        GGML_ASSERT(groups[gi].layers > 0 && (!groups[gi].dense || gi == 0));
        grouped += groups[gi].layers;
    }
    GGML_ASSERT(grouped == LAYERS);
    // the prefill graph: an optional dense layer 0 (always decode group 0) and one MoE body that each
    // call binds to the next MoE group's banks
    body0 = groups[0].dense ? 1 : 0;
    GGML_ASSERT((int) pgroups.size() == body0 + 1 && pgroups[0].dense == groups[0].dense);
    const group_info & body = pgroups.back();
    pre_calls = (int) groups.size() - body0;
    for (int gi = body0; gi < (int) groups.size(); ++gi) {
        GGML_ASSERT(groups[gi].layers <= body.layers);
    }
    if (pks) {
        GGML_ASSERT(sgroups.size() == pgroups.size());
        for (size_t gi = 0; gi < pgroups.size(); ++gi) {
            GGML_ASSERT(sgroups[gi].first == pgroups[gi].first && sgroups[gi].layers == pgroups[gi].layers &&
                        sgroups[gi].dense == pgroups[gi].dense && sgroups[gi].pre == pgroups[gi].pre);
        }
        GGML_ASSERT(find_io(pks->desc->in, "head_rows")->bytes == phr->bytes);
        GGML_ASSERT((find_io(pks->desc->in, "deepstack") != nullptr) ==
                    (find_io(pk.desc->in, "deepstack") != nullptr));
    }
    auto pre_group = [&](int c, const std::string & n) {  // the decode group call c binds a prefill bank to
        const int pg = group_of(n);
        return pg < 0 ? -1 : pgroups[pg].dense ? 0 : body0 + c;
    };

    // Decode's descriptor carries every weight bank; the prefill graph's banks map onto them.  A body
    // longer than its decode group (Hy-MT2's 11-layer last group) sizes the bank to the body.
    chunks.clear();
    chunks.resize(groups.size());
    std::vector<std::map<std::string, size_t>> cbytes(groups.size());
    for (const auto & d : dk.desc->in) {
        bank_n[d.name]     = d.bytes;
        bank_dtype[d.name] = d.dtype;
        const int gi = group_of(d.name);
        bank_slot[d.name] = gi >= 0 && !d.shape.empty() && d.shape[0] > 0 ? (uint32_t) (d.bytes / d.shape[0])
                                                                          : d.bytes;
        if (io_name(d.name) || d.name == "route_ids" || pool_kv(d.name) >= 0) {
            continue;  // the KV pools are allocated from -c, not from the compiled extent
        }
        if (gi >= 0) {
            cbytes[(size_t) gi][d.name] = std::max(cbytes[(size_t) gi][d.name], d.bytes);
        } else {
            gbank[d.name] = axera_cmm_alloc_bank(d.bytes);
        }
    }
    std::map<std::string, uint32_t> pre_dtype;  // by decode name
    for (int c = 0; c < pre_calls; ++c) {
        for (const kernel * p : { &pk, pks }) {
            if (!p) {
                continue;
            }
            for (const auto & d : p->desc->in) {
                const int gi = pre_group(c, d.name);
                if (gi < 0 || io_name(d.name) || pool_kv(d.name) >= 0) {
                    continue;
                }
                const std::string mapped = groups[(size_t) gi].pre + d.name.substr(3);
                auto it = cbytes[(size_t) gi].find(mapped);
                if (it != cbytes[(size_t) gi].end()) {
                    it->second = std::max(it->second, d.bytes);
                    pre_dtype[mapped] = d.dtype;
                }
            }
        }
    }
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        for (const auto & [name, bytes] : cbytes[gi]) {
            chunks[gi][name] = axera_cmm_alloc_bank(bytes);
        }
    }
    for (const auto & [name, dt] : pre_dtype) {
        if (dt == 9 && bank_dtype.at(name) == 3) {  // prefill BF16, decode F32
            pre_bf16[name] = axera_cmm_alloc_bank((size_t) bank_slot.at(name) / sizeof(float) *
                                                  sizeof(ggml_bf16_t) * body.layers);
        }
    }
    GGML_ASSERT(gbank.count("head_w") && gbank.count("head_s") && gbank.count("head_norm"));
    GGML_ASSERT(rope_table == (gbank.count("cos") && gbank.count("sin")));

    auto alloc_io = [](bmap & bufs, const io_desc & d) {
        auto it = bufs.find(d.name);
        if (it == bufs.end() || it->second->size < d.bytes) {
            bufs[d.name] = axera_cmm_alloc(d.bytes);
        }
    };
    size_t route_bytes = 0, hidden_b = (size_t) WP_MAX * H * sizeof(ggml_bf16_t);
    std::vector<const kernel_desc *> io_descs = { pk.desc, dk.desc };
    for (const auto & bc : bdec_cands) {
        io_descs.push_back(bc.k->desc);
    }
    for (const auto * desc : io_descs) {
        for (const auto & d : desc->in) {
            if (io_name(d.name)) {
                alloc_io(io, d);
            }
        }
        for (const auto & d : desc->out) {
            if (d.name == "route_ids") {
                route_bytes = std::max(route_bytes, d.bytes);
            } else if (d.name == "output") {
                hidden_b = std::max(hidden_b, d.bytes);
            } else if (io_name(d.name)) {
                alloc_io(io, d);
            }
        }
    }
    io["output"]  = axera_cmm_alloc(hidden_b);
    io["hidden2"] = axera_cmm_alloc(hidden_b);
    if (route_bytes) {
        route_cmm.push_back(axera_cmm_alloc(route_bytes));
    }
    if (pks) {
        size_t route_bytes_small = 0, hidden_b_small = 0;
        for (const auto & d : pks->desc->in) {
            if (io_name(d.name)) {
                alloc_io(io_small, d);
            }
        }
        for (const auto & d : pks->desc->out) {
            if (d.name == "route_ids") {
                route_bytes_small = std::max(route_bytes_small, d.bytes);
            } else if (d.name == "output") {
                hidden_b_small = std::max(hidden_b_small, d.bytes);
            } else if (io_name(d.name)) {
                alloc_io(io_small, d);
            }
        }
        GGML_ASSERT(hidden_b_small > 0 && (route_bytes_small > 0) == (route_bytes > 0));
        io_small["output"]  = axera_cmm_alloc(hidden_b_small);
        io_small["hidden2"] = axera_cmm_alloc(hidden_b_small);
        if (route_bytes_small) {
            route_cmm.push_back(axera_cmm_alloc(route_bytes_small));
        }
    }

    kv_page_b = (size_t) 2 * PG * KVH * HD * sizeof(ggml_bf16_t);
    kv_layer.clear();
    int NP = 0;
    if (kv_pools) {
        // one BF16 pool per layer: the kernel was compiled for its page extent, -c decides how many pages are
        // allocated.  A 4096-row prefill call writes K/V for every row including the tail padding, so keep
        // KV_HEADROOM pages after the context's last page.
        const io_desc * kv0 = find_io(dk.desc->in, "g0_kv0");
        NP = (int) (kv0->bytes / kv_page_b);
        GGML_ASSERT(NP > KV_HEADROOM && (size_t) NP * kv_page_b == kv0->bytes);
        // Multi-slot routes padded prefill tiles to one shared trash page at kv_pages - 1; single-slot keeps
        // KV_HEADROOM trailing pages after the context.
        const int headroom = multi_slot ? 1 : KV_HEADROOM;
        int64_t cells_want = (int64_t) (NP - headroom) * PG;
        if (const int64_t c = axera_kv_cells(); c > 0) {
            kv_pages   = (int) std::max<int64_t>(1, std::min<int64_t>(NP, (c + PG - 1) / PG + headroom));
            cells_want = c;
        } else {
            kv_pages = NP;
        }
        if (const char * e = getenv("GGML_AXERA_KV_PAGES")) {
            kv_pages = std::max(1, std::min(NP, atoi(e)));
        }
        kv_pages = std::max(kv_pages, multi_slot ? n_slots + 1 : KV_HEADROOM + 1);
        KVL.clear();
        for (int j = 0; j < LAYERS; ++j) {
            KVL.push_back(axera_cmm_alloc_bank((size_t) kv_pages * kv_page_b));
            KVL.back()->flush(KVL.back()->vir, KVL.back()->size);
        }
        for (const axera_cmm & c : KVL) {
            kv_layer.push_back({ &c, 0 });
        }
        cells = std::max<int64_t>(1, std::min<int64_t>(cells_want, (int64_t) (kv_pages - headroom) * PG));
    } else {
        // the KV is each group's g<i>_b0_kv bank, one compiled page extent per layer slot
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const std::string kn = groups[gi].pre + "b0_kv";
            const size_t layer_b = bank_slot.at(kn);
            GGML_ASSERT(layer_b % kv_page_b == 0 && (NP == 0 || (int) (layer_b / kv_page_b) == NP));
            NP = (int) (layer_b / kv_page_b);
            for (int b = 0; b < groups[gi].layers; ++b) {
                kv_layer.push_back({ &chunks[gi].at(kn), (size_t) b * layer_b });
            }
        }
        kv_pages = NP;
        cells    = (int64_t) NP * PG;
    }
    if (multi_slot) {
        GGML_ASSERT(kv_pages > n_slots);
        pages_per_slot = (kv_pages - 1) / n_slots;
        kv_trash_page  = kv_pages - 1;
        cells          = (int64_t) pages_per_slot * PG;
        slot_cell.assign((size_t) n_slots, 0);
        slot_last_t.assign((size_t) n_slots, -1);
        slot_pos_t.assign((size_t) n_slots, {});
        unified_state_buf.resize((size_t) n_slots);
        unified_runs_buf.reserve((size_t) n_slots * 2);
    }
    GGML_ASSERT((int) kv_layer.size() == LAYERS);

    fill_bank(t, rope_node, inp_pos);
    axera_flush_file_pages();

    wp = (int) (io.at("x")->size / (H * sizeof(ggml_bf16_t)));
    GGML_ASSERT(wp == WP_MAX);
    if (pks) {
        wp_small = (int) (io_small.at("x")->size / (H * sizeof(ggml_bf16_t)));
        GGML_ASSERT(wp_small > 0 && wp_small < wp && wp_small % PG == 0);
    }
    axera_cmm * route_big   = route_cmm.empty() ? nullptr : &route_cmm[0];
    axera_cmm * route_small = route_cmm.size() > 1 ? &route_cmm[1] : nullptr;
    bind_calls(pre, pk, true, io, route_big);
    if (pks) {
        bind_calls(pre_small, *pks, true, io_small, route_small);
    }
    profiles.clear();
    if (is_omni) {
        struct cand {
            std::string role;
            int         width;
            int         heads;
        };
        std::vector<cand> cands;
        for (const auto & [role, kd] : man.kernels) {
            if (role.rfind("prefill_", 0) != 0) continue;
            GGML_ASSERT(!rope_table && kv_pools);
            const kernel & k = man.get(role);
            const auto * hr = find_io(k.desc->in, "head_rows");
            GGML_ASSERT(hr && hr->shape.size() == 1 && (hr->shape[0] == 1 || hr->shape[0] == head_rows_n));
            const int heads = (int) hr->shape[0];
            const int width = checked_prefill_width(*pk.desc, *k.desc, heads);
            cands.push_back({ role, width, heads });
        }
        std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
            return a.width != b.width ? a.width < b.width : a.heads < b.heads;
        });
        for (const auto & c : cands) {
            GGML_ASSERT(profiles.empty() ||
                        profiles.back().width < c.width ||
                        (profiles.back().width == c.width && profiles.back().heads < c.heads));
            profiles.push_back({ c.width, c.heads, {} });
            bind_calls(profiles.back().calls, man.get(c.role), true, io, route_big);
            GGML_LOG_INFO("%s: prefill profile %s: width=%d heads=%d\n",
                          tag.c_str(), c.role.c_str(), c.width, c.heads);
        }
    }
    bind_calls(dec, dk, false, io, route_big);
    bdec_profiles.clear();
    for (const auto & bc : bdec_cands) {
        bdec_profiles.push_back({ bc.role, bc.rows, {} });
        bind_calls(bdec_profiles.back().calls, *bc.k, false, io, route_big);
        GGML_LOG_INFO("%s: batch decode profile %s: rows=%d\n",
                      tag.c_str(), bc.role.c_str(), bc.rows);
    }

    seq = std::make_unique<seqstate>(*this, seq_config_env(1));
    size_t bytes = 0;
    for (const auto & [n, b] : gbank) bytes += b->size;
    for (const auto & c : chunks) {
        for (const auto & [n, b] : c) bytes += b->size;
    }
    if (multi_slot) {
        std::string buckets;
        for (const auto & bp : bdec_profiles) {
            if (!buckets.empty()) buckets += '/';
            buckets += std::to_string(bp.rows);
        }
        GGML_LOG_INFO("%s: %d layers, %d groups, %d prefill calls, KV %d of %d pages (%d slots x %d pages), "
                      "batch decode [%s] (max %d), banks %.2f GiB, cells/slot %lld\n",
                      tag.c_str(), LAYERS, (int) groups.size(), pre_calls, kv_pages, NP, n_slots, pages_per_slot,
                      buckets.c_str(), bdec_rows, bytes / 1073741824.0, (long long) cells);
    } else {
        GGML_LOG_INFO("%s: %d layers, %d groups, %d prefill calls, prefill rows %d/%d, KV %d of %d pages, "
                      "banks %.2f GiB, cells %lld\n",
                      tag.c_str(), LAYERS, (int) groups.size(), pre_calls, wp, wp_small, kv_pages, NP,
                      bytes / 1073741824.0, (long long) cells);
    }
    inited = true;
}

void moe_gqa::fill_bank(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node,
                        const ggml_tensor * inp_pos) {
    auto put_f32 = [&](bmap & bm, const std::string & n, int b, const std::vector<float> & v, float scale = 1.0f) {
        // block_arguments pads a layer's small tensor to a 32-byte row when several layers share one bank;
        // only the values are meaningful, the padding must be zero
        auto sl = bank_slot.find(n);
        GGML_ASSERT(sl != bank_slot.end() && v.size() * sizeof(float) <= sl->second);
        float * d = (float *) slot(bm, n, b);
        memset(d, 0, sl->second);
        for (size_t i = 0; i < v.size(); ++i) d[i] = v[i] * scale;
    };
    auto put_bf16 = [&](bmap & bm, const std::string & n, int b, const std::vector<float> & v) {
        auto sl = bank_slot.find(n);
        GGML_ASSERT(sl != bank_slot.end() && v.size() * sizeof(ggml_bf16_t) <= sl->second);
        memset(slot(bm, n, b), 0, sl->second);
        ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t *) slot(bm, n, b), (int64_t) v.size());
    };
    // a norm weight in the dtype the decode descriptor declares, and its BF16 prefill mirror if any
    auto put_norm = [&](bmap & bm, const std::string & n, int b, const std::vector<float> & v) {
        if (bank_dtype.at(n) == 9) {
            put_bf16(bm, n, b, v);
        } else {
            put_f32(bm, n, b, v);
        }
        auto m = pre_bf16.find(n);
        if (m != pre_bf16.end()) {
            ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t *) m->second->vir + (size_t) b * v.size(),
                                  (int64_t) v.size());
        }
    };
    auto fill_f32 = [&](bmap & bm, const std::string & n, int b, float value) {
        auto sl = bank_slot.find(n);
        GGML_ASSERT(sl != bank_slot.end() && sl->second % sizeof(float) == 0);
        float * d = (float *) slot(bm, n, b);
        std::fill(d, d + sl->second / sizeof(float), value);
    };
    auto fill_zero = [&](bmap & bm, const std::string & n, int b) {
        auto sl = bank_slot.find(n);
        GGML_ASSERT(sl != bank_slot.end());
        memset(slot(bm, n, b), 0, sl->second);
    };
    // a whole projection into one layer slot: NVFP4 codewords and scales copied, anything else (Hy-MT2's
    // Q8_0 output head) quantized once into the kernel's NVFP4 layout
    auto put_nv_whole = [&](bmap & bm, const std::string & qn, const std::string & sn, const std::string & zn,
                            const ggml_tensor * w, int b, float s2_scale = 1.0f) {
        const int64_t K = w->ne[0], N = ggml_nrows(w);
        GGML_ASSERT(w->ne[2] == 1 && K % 64 == 0);
        uint8_t * q = slot(bm, qn, b);
        uint8_t * s = slot(bm, sn, b);
        GGML_ASSERT((size_t) N * (K / 2) <= bank_slot.at(qn));
        GGML_ASSERT((size_t) N * (K / 16) <= bank_slot.at(sn));
        float s2;
        if (w->type == GGML_TYPE_NVFP4) {
            axera_copy_nvfp4_slice(w, 0, N, q, K / 2, s, K / 16);
            s2 = ((const float *) nv_scale(t, w)->data)[0];
        } else {
            s2 = axera_quantize_nvfp4_slice(w, 0, N, q, K / 2, s, K / 16);
        }
        fill_f32(bm, zn, b, s2 * s2_scale);
    };
    // one row of a GGUF NVFP4 expert tensor -> one row of the kernel's 16-value-group layout
    auto copy_nv_row = [](const ggml_tensor * w, int64_t e, int64_t r, uint8_t * dq, uint8_t * ds) {
        const int64_t K = w->ne[0];
        const uint8_t * src = (const uint8_t *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1];
        for (int64_t g = 0; g < K / 16; ++g) {
            const uint8_t * blk = src + (size_t) (g / 4) * 36;
            ds[g]               = blk[g % 4];
            const uint8_t * b   = blk + 4 + (size_t) (g % 4) * 8;
            uint8_t *       o   = dq + g * 8;
            for (int j = 0; j < 4; ++j) {
                o[j]     = (uint8_t) ((b[2 * j] & 0x0f) | ((b[2 * j + 1] & 0x0f) << 4));
                o[4 + j] = (uint8_t) ((b[2 * j] >> 4) | (b[2 * j + 1] & 0xf0));
            }
        }
    };
    // the experts of one projection: rows [e][r] of w at row (e * stride + r0 + r) of the bank
    auto put_experts = [&](bmap & bm, const std::string & qn, const std::string & sn, const ggml_tensor * w, int b,
                           int64_t stride, int64_t r0) {
        GGML_ASSERT(w->type == GGML_TYPE_NVFP4 && w->ne[2] == E);
        const int64_t R = w->ne[1], qrb = w->ne[0] / 2, srb = w->ne[0] / 16;
        uint8_t * q = slot(bm, qn, b), * s = slot(bm, sn, b);
        axera_host_pool().run(E * R, [&](int64_t idx) {
            const int64_t e = idx / R, r = idx % R;
            copy_nv_row(w, e, r, q + (size_t) (e * stride + r0 + r) * qrb, s + (size_t) (e * stride + r0 + r) * srb);
        });
    };
    auto expert_s2 = [&](const ggml_tensor * w, int64_t e) {
        const ggml_tensor * ws = nv_scale(t, w);
        return ((const float *) ws->data)[ggml_nelements(ws) == 1 ? 0 : e];
    };
    auto has = [&](const std::string & n) { return bank_slot.count(n) != 0; };
    auto drop = [&](const std::vector<const ggml_tensor *> & read) {
        if (!axera_keep_pages()) {
            for (const ggml_tensor * w : read) axera_drop_mapped(w);
        }
    };

    auto fill_layer = [&](const group_info & g, bmap & bm, int b, int il) {
        std::vector<const ggml_tensor *> read;
        auto W = [&](const char * s) -> const ggml_tensor * {
            const ggml_tensor * w = need(t, "blk." + std::to_string(il) + "." + s);
            axera_page_in(w);
            read.push_back(w);
            return w;
        };
        // one bank holds the group's layers; the input names are fixed at the b0 label and the slot selects
        // the layer
        const std::string pa = g.pre + "b0_attn_";
        put_norm(bm, pa + "w_norm_attn", b, f32_of(W("attn_norm.weight")));
        put_f32(bm, pa + "w_norm_q", b, f32_of(W("attn_q_norm.weight")), 1.0f / std::sqrt((float) HD));
        put_norm(bm, pa + "w_norm_k", b, f32_of(W("attn_k_norm.weight")));
        put_nv_whole(bm, pa + "w_q", pa + "w_scale_q", pa + "w_scale2_q", W("attn_q.weight"), b);
        put_nv_whole(bm, pa + "w_k", pa + "w_scale_k", pa + "w_scale2_k", W("attn_k.weight"), b);
        put_nv_whole(bm, pa + "w_v", pa + "w_scale_v", pa + "w_scale2_v", W("attn_v.weight"), b);
        put_nv_whole(bm, pa + "w_o", pa + "w_scale_o", pa + "w_scale2_o", W("attn_output.weight"), b);
        for (const char * c : { "q", "k", "v", "o" }) {
            fill_zero(bm, pa + "w_zeropoint_" + c, b);
        }
        if (g.dense) {
            const std::string pm = g.pre + "b0_mlp_";
            put_f32(bm, pm + "w_norm", b, f32_of(W("ffn_norm.weight")));
            put_nv_whole(bm, pm + "w1", pm + "w_scale1", pm + "w_scale2_1", W("ffn_gate.weight"), b);
            put_nv_whole(bm, pm + "w2", pm + "w_scale2", pm + "w_scale2_2", W("ffn_up.weight"), b);
            put_nv_whole(bm, pm + "w3", pm + "w_scale3", pm + "w_scale2_3", W("ffn_down.weight"), b);
            for (const char * z : { "w_zp_scale1", "w_zp_scale2", "w_zp_scale3", "input_permutation" }) {
                fill_zero(bm, pm + z, b);
            }
            drop(read);
            return;
        }
        const std::string pm = g.pre + "b0_moe_";
        put_f32(bm, pm + "input_norm_w", b, f32_of(W("ffn_norm.weight")));
        if (has(pm + "correction_bias")) {
            put_f32(bm, pm + "correction_bias", b, f32_of(W("exp_probs_b")));
        }
        put_bf16(bm, pm + "w_route", b, f32_of(W("ffn_gate_inp.weight")));
        fill_f32(bm, pm + "w_scale_route", b, 1.0f);
        fill_f32(bm, pm + "w_scale2_route", b, 1.0f);
        const ggml_tensor * wg = W("ffn_gate_exps.weight");
        const ggml_tensor * wu = W("ffn_up_exps.weight");
        const ggml_tensor * wd = W("ffn_down_exps.weight");
        const int64_t I = wg->ne[1];
        GGML_ASSERT(wu->ne[1] == I && wd->ne[1] == H);
        // gate [0, I) and up [I, 2I) share one fused [E, 2I, H] bank and one [E, 2] scale2 row per expert
        const std::string qg = has(pm + "w_gate") ? pm + "w_gate" : pm + "w_up";
        const std::string sg = has(pm + "w_scale_gate") ? pm + "w_scale_gate" : pm + "w_scale_up";
        const std::string zg = has(pm + "w_scale2_gate") ? pm + "w_scale2_gate" : pm + "w_scale2_up";
        put_experts(bm, qg, sg, wg, b, 2 * I, 0);
        put_experts(bm, qg, sg, wu, b, 2 * I, I);
        put_experts(bm, pm + "w_down", pm + "w_scale_down", wd, b, H, 0);
        float * s2 = (float *) slot(bm, zg, b);
        float * ds2 = (float *) slot(bm, pm + "w_scale2_down", b);
        for (int64_t e = 0; e < E; ++e) {
            s2[2 * e]     = expert_s2(wg, e);
            s2[2 * e + 1] = expert_s2(wu, e);
            ds2[e]        = expert_s2(wd, e);
        }
        if (has(pm + "shared_expert_gate")) {
            // HYV3 has no shared-expert sigmoid: the kernel's gated branch with a zero gate (sigmoid(0) =
            // 0.5) and a 2x down scale2 is exactly the un-gated shared expert
            fill_zero(bm, pm + "shared_expert_gate", b);
            const char * sn[3] = { "gate", "up", "down" };
            const char * wn[3] = { "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" };
            for (int j = 0; j < 3; ++j) {
                const std::string base = std::string("w_shared_expert_mlp_") + sn[j];
                put_nv_whole(bm, pm + base, pm + "w_scale_shared_expert_mlp_" + sn[j],
                             pm + "w_scale2_shared_expert_mlp_" + sn[j], W(wn[j]), b, j == 2 ? 2.0f : 1.0f);
            }
        }
        drop(read);
    };

    for (size_t gi = 0; gi < groups.size(); ++gi) {
        for (int b = 0; b < groups[gi].layers; ++b) {
            fill_layer(groups[gi], chunks[gi], b, groups[gi].first + b);
        }
    }

    // final norm and NVFP4 lm_head
    {
        std::vector<const ggml_tensor *> read;
        const ggml_tensor * nw = need(t, "output_norm.weight");
        const ggml_tensor * ow = need(t, "output.weight");
        axera_page_in(nw);
        axera_page_in(ow);
        read.push_back(nw);
        read.push_back(ow);
        put_f32(gbank, "head_norm", 0, f32_of(nw));
        put_nv_whole(gbank, "head_w", "head_s", "head_s2", ow, 0);
        drop(read);
    }

    if (rope_table) {
        // one model-wide cos / sin table from the graph's RoPE
        GGML_ASSERT(rope_node);
        rope rp(rope_node, inp_pos, 0);
        const int R2 = (int) rp.inv_freq.size();
        const int64_t n = (int64_t) bank_slot.at("cos") / sizeof(float) / R2;
        std::vector<float> c((size_t) n * R2), s((size_t) n * R2);
        axera_host_pool().run(n, [&](int64_t q) {
            for (int i = 0; i < R2; ++i) {
                const double th = (double) q * rp.freq_scale * rp.inv_freq[i];
                c[(size_t) q * R2 + i] = (float) std::cos(th);
                s[(size_t) q * R2 + i] = (float) std::sin(th);
            }
        });
        put_f32(gbank, "cos", 0, c);
        put_f32(gbank, "sin", 0, s);
    }

    for (auto & [n, c] : gbank) c->flush();
    for (auto & c : chunks) {
        for (auto & [n, b] : c) b->flush();
    }
    for (auto & [n, c] : pre_bf16) c->flush();
    if (std::getenv("GGML_AXERA_BANK_SUM")) {
        axera_bank_sum((std::string(fam->model) + "_head").c_str(), gbank);
        for (size_t gi = 0; gi < chunks.size(); ++gi) {
            axera_bank_sum((std::string(fam->model) + "_group" + std::to_string(gi)).c_str(), chunks[gi]);
        }
        axera_bank_sum((std::string(fam->model) + "_pre_bf16").c_str(), pre_bf16);
    }
}

void moe_gqa::bind_calls(std::vector<call> & calls, const kernel & k, bool prefill, bmap & bufs,
                         axera_cmm * route) {
    const char * what = prefill ? "prefill" : "decode";
    const int count = prefill ? pre_calls : 1;
    calls.assign((size_t) count, {});
    for (int c = 0; c < count; ++c) {
        call & cl = calls[c];
        cl.k      = &k;
        // prefill alternates the two hidden buffers across its calls; decode is one call over every group
        axera_cmm & src = !prefill || c == 0 ? bufs.at("x") : (c % 2 ? bufs.at("output") : bufs.at("hidden2"));
        axera_cmm & dst = !prefill || c % 2 == 0 ? bufs.at("output") : bufs.at("hidden2");
        cl.in.resize(k.desc->in.size());
        for (size_t i = 0; i < k.desc->in.size(); ++i) {
            const io_desc & d = k.desc->in[i];
            const axera_cmm * b = nullptr;
            const int pg = group_of(d.name);
            if (d.name == "x") {
                b = &src;
            } else if (d.name == "output") {
                b = &dst;  // an in-place graph input
            } else if (d.name == "route_ids") {
                GGML_ASSERT(route != nullptr);
                b = route;
            } else if (io_name(d.name)) {
                auto it = bufs.find(d.name);
                if (it == bufs.end()) {
                    GGML_ABORT("%s: %s: no buffer for input %s\n", tag.c_str(), what, d.name.c_str());
                }
                b = &it->second;
            } else if (pg < 0) {
                b = &at(gbank, d.name);
            } else {
                // a prefill bank binds to call c's decode group: the dense layer 0 to group 0, the body to
                // the c-th MoE group
                const int gi = !prefill ? pg : pgroups[(size_t) pg].dense ? 0 : body0 + c;
                GGML_ASSERT(gi < (int) groups.size());
                const std::string mapped = groups[(size_t) gi].pre + d.name.substr(3);
                if (const int j = pool_kv(d.name); j >= 0) {
                    const int layer = groups[(size_t) gi].first + j;
                    GGML_ASSERT(layer < LAYERS);
                    cl.in[i] = axera_io(KVL[(size_t) layer].get(), KVL[(size_t) layer]->vir, d.bytes);
                    continue;
                }
                auto m = prefill ? pre_bf16.find(mapped) : pre_bf16.end();
                b = m != pre_bf16.end() ? &m->second : &at(chunks[(size_t) gi], mapped);
            }
            cl.in[i] = axera_io(*b, d.bytes);
        }
        cl.out.resize(k.desc->out.size());
        for (size_t i = 0; i < k.desc->out.size(); ++i) {
            const io_desc & d = k.desc->out[i];
            if (d.name == "output") {
                cl.out[i] = axera_io(dst, d.bytes);
            } else if (d.name == "route_ids") {
                GGML_ASSERT(route != nullptr);
                cl.out[i] = axera_io(*route, d.bytes);
            } else {
                auto it = bufs.find(d.name);
                if (it == bufs.end()) {
                    GGML_ABORT("%s: %s: no buffer for output %s\n", tag.c_str(), what, d.name.c_str());
                }
                cl.out[i] = axera_io(it->second, d.bytes);
            }
        }
    }
}

// llama.cpp's GGML_ROPE_TYPE_IMROPE cache for one token: 64 pairs, sections [24,20,20,0]
static void mrope_cache(float * cs, float * sn, const int32_t * p, float rope_base) {
    const float scale = std::pow(rope_base, -2.0f / (float) HD);
    float tt = (float) p[0], th = (float) p[1], tw = (float) p[2], te = (float) p[3];
    for (int i0 = 0; i0 < HD; i0 += 2) {
        const int sector = (i0 / 2) % 64;
        float theta;
        if (sector % 3 == 1 && sector < 60) {
            theta = th;
        } else if (sector % 3 == 2 && sector < 60) {
            theta = tw;
        } else if (sector % 3 == 0 && sector < 72) {
            theta = tt;
        } else {
            theta = te;
        }
        cs[i0 / 2] = std::cos(theta);
        sn[i0 / 2] = std::sin(theta);
        tt *= scale;
        th *= scale;
        tw *= scale;
        te *= scale;
    }
}

void moe_gqa::run_prefill_page(int64_t cell, int rows, const uint16_t * x, const int32_t * p4, int64_t batch_cell0,
                               bool need_head, int pbase, const std::vector<int> * head_sel, bool small) {
    bmap & bufs = small ? io_small : io;
    auto profile = omni::select_prefill(profiles, rows, last_only, head_rows_n);
    const int wr = profile != profiles.end() ? profile->width : (small ? wp_small : wp);
    const int heads = profile != profiles.end() ? profile->heads : head_rows_n;
    auto & calls = profile != profiles.end() ? profile->calls : (small ? pre_small : pre);
    if (std::getenv("GGML_AXERA_PREFILL_TRACE")) {
        fprintf(stderr, "axera prefill: cell=%lld rows=%d width=%d calls=%zu heads=%d\n",
                (long long) cell, rows, wr, calls.size(), heads);
    }
    GGML_ASSERT(cell % PG == 0 && rows > 0 && rows <= wr && !calls.empty());
    active_io = &bufs;
    // Measure host wall time around each synchronous submission, including the
    // SDK. Emit once per request so log writes never separate two layer groups.
    using clock = std::chrono::steady_clock;
    static const bool timing = [] {
        const char * e = std::getenv("GGML_AXERA_PREFILL_TIMING");
        return e && std::strcmp(e, "1") == 0;
    }();
    const auto begin = timing ? clock::now() : clock::time_point{};
    std::vector<double> group_ms(timing ? calls.size() : 0);
    auto elapsed = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };
    axera_cmm & xi = bufs.at("x");
    auto dsi = bufs.find("deepstack");
    // The padding rows past `rows` are never seen by a valid query (attention is causal) or read by the head.
    // Cycling real rows through them keeps them out of the all-zero router bucket (every zero row would go
    // to the same eight experts).
    uint16_t * xb = (uint16_t *) xi->vir;
    uint16_t * db = dsi != bufs.end() ? (uint16_t *) dsi->second->vir : nullptr;
    // A short graph uses a packed prefix of each buffer. Flush all padded rows it reads,
    // leaving the tail untouched until the next wide call completely rewrites it.
    const size_t x_bytes  = (size_t) wr * H * sizeof(*xb);
    const size_t ds_bytes = x_bytes * PLANES;
    axera_host_pool().run(wr, [&](int64_t r) {
        const int64_t s = r < rows ? r : r % rows;
        memcpy(xb + (size_t) r * H, x + (size_t) s * IN, (size_t) H * sizeof(uint16_t));
        for (int p = 0; db && p < PLANES; ++p) {
            memcpy(db + ((size_t) p * wr + r) * H, x + (size_t) s * IN + (size_t) (p + 1) * H,
                   (size_t) H * sizeof(uint16_t));
        }
    });

    // Padded rows continue the position sequence so their K/V land past the valid tail (masked for valid
    // queries and beyond last_page_len for the later decode), not over slot 0.
    int32_t * pos = (int32_t *) bufs.at("position_ids")->vir;
    if (rope_table) {
        for (int r = 0; r < wr; ++r) pos[r] = r < rows ? p4[(size_t) r * 4] : (int32_t) (cell + r);
    } else {
        for (int r = 0; r < wr; ++r) pos[r] = r;
        std::vector<int32_t> pp((size_t) wr * 4, 0);
        memcpy(pp.data(), p4, (size_t) rows * 4 * sizeof(int32_t));
        for (int r = rows; r < wr; ++r) pp[(size_t) r * 4] = (int32_t) (cell + r);
        float * cs = (float *) bufs.at("cos")->vir;
        float * sn = (float *) bufs.at("sin")->vir;
        axera_host_pool().run(wr, [&](int64_t r) {
            mrope_cache(cs + (size_t) r * (HD / 2), sn + (size_t) r * (HD / 2), pp.data() + (size_t) r * 4, fam->rope_base);
        });
        const size_t rope_bytes = (size_t) wr * (HD / 2) * sizeof(*cs);
        bufs.at("cos")->flush(cs, rope_bytes);
        bufs.at("sin")->flush(sn, rope_bytes);
    }
    // the attention takes indptr as the history page range; the page being written is cache_location
    const int page = (int) (cell / PG);
    const int valid_pages = (rows + PG - 1) / PG;
    int32_t * ind = (int32_t *) bufs.at("indptr")->vir;
    ind[0] = 0;
    ind[1] = page;
    axera_cmm & idx = bufs.at("indices");
    GGML_ASSERT((size_t) (page + wr / PG) * sizeof(int32_t) <= idx->size);
    int32_t * ix = (int32_t *) idx->vir;
    if (multi_slot) {
        for (int i = 0; i < page + valid_pages; ++i) ix[i] = pbase + i;
        for (int i = page + valid_pages; i < page + wr / PG; ++i) ix[i] = kv_trash_page;
    } else {
        for (int i = 0; i < page + wr / PG; ++i) ix[i] = pbase + i;
    }
    *(int32_t *) bufs.at("last_page_len")->vir = 0;  // the prefill graph does not read it
    int32_t * cl = (int32_t *) bufs.at("cache_location")->vir;
    cl[0] = pbase + page;
    cl[1] = 0;
    *(int32_t *) bufs.at("valid_tokens")->vir = rows;
    if (auto dsr = bufs.find("ds_run"); dsr != bufs.end()) {
        *(uint16_t *) dsr->second->vir = 0x3f80;  // bf16 1.0
        dsr->second->flush();
    }
    xi->flush(xb, x_bytes);
    bufs.at("position_ids")->flush(pos, (size_t) wr * sizeof(*pos));
    for (const char * n : { "indptr", "indices", "last_page_len", "cache_location", "valid_tokens" }) {
        bufs.at(n)->flush();
    }
    if (db) {
        dsi->second->flush(db, ds_bytes);
    }

    // batch_cell0 is the cell of the caller's batch row 0.  A replayed page prefix is part of the kernel's
    // rows but its logits are not wanted: the head takes the caller's last rows.
    const int first = std::max(0, std::min(rows, (int) (batch_cell0 - cell)));
    const int want  = rows - first;
    GGML_ASSERT(want > 0 && want <= rows);
    int take = 0, hr0 = 0;
    axera_cmm & hx = bufs.at("head_x");
    memset(hx->vir, 0, (size_t) heads * H * sizeof(uint16_t));
    int32_t * hrb = (int32_t *) bufs.at("head_rows")->vir;
    if (head_sel) {
        take = (int) head_sel->size();
        GGML_ASSERT(take <= heads);
        for (int r = 0; r < heads; ++r) {
            hrb[r] = r < take ? (*head_sel)[(size_t) r] : (take > 0 ? (*head_sel)[0] : 0);
        }
    } else {
        take = std::min(heads, want);
        hr0  = rows - take;
        for (int r = 0; r < heads; ++r) hrb[r] = r < take ? hr0 + r : hr0;
    }
    bufs.at("head_rows")->flush(hrb, (size_t) heads * sizeof(*hrb));

    const double pack_ms = timing ? elapsed(begin) : 0;
    auto head_run = bufs.find("head_run"), layer0_run = bufs.find("layer0_run"), body_run = bufs.find("body_run");
    for (int ci = 0; ci < (int) calls.size(); ++ci) {
        // Hy-MT2's graph runs layer 0 on the first call only, and its 12-layer body runs the last group's
        // 11 layers
        if (layer0_run != bufs.end()) {
            *(int32_t *) layer0_run->second->vir = ci == 0 ? 1 : 0;
            layer0_run->second->flush();
        }
        if (body_run != bufs.end()) {
            *(int32_t *) body_run->second->vir = groups[(size_t) (body0 + ci)].layers;
            body_run->second->flush();
        }
        if (head_run != bufs.end()) {
            *(int32_t *) head_run->second->vir = need_head && ci + 1 == (int) calls.size() ? 1 : 0;
            head_run->second->flush();
        }
        const auto t = timing ? clock::now() : clock::time_point{};
        calls[ci].k->run(calls[ci].in, calls[ci].out, calls[ci].k->desc->role.c_str());
        if (timing) group_ms[ci] = elapsed(t);
        // Qwen3-Omni accepts the residual after block 23. The next group reuses
        // these alternating buffers. Invalidate only the valid, non-replayed rows.
        const auto & group = groups[(size_t) (body0 + ci)];
        if (omni_callback && group.first + group.layers == 24 && IN == (1 + PLANES) * H &&
            (std::strcmp(fam->model, "qwen3_omni_moe") == 0 || std::strcmp(fam->model, "babelfish") == 0)) {
            axera_cmm & dst = bufs.at(ci % 2 == 0 ? "output" : "hidden2");
            GGML_ASSERT((size_t) rows * H * sizeof(uint16_t) <= dst->size);
            auto * data = static_cast<uint16_t *>(dst->vir) + (size_t) first * H;
            dst->invalidate(data, (size_t) want * H * sizeof(uint16_t));
            omni_callback(omni_user, cell + first - batch_cell0, want, data);
        }
        // the deepstack planes belong to the first call's layers 1..3 only
        if (ci == 0 && db && calls.size() > 1) {
            memset(db, 0, ds_bytes);
            dsi->second->flush(db, ds_bytes);
        }
    }

    head_first = (int) (cell + hr0 - batch_cell0);
    head_n     = take;
    small_head = false;
    head_logits_valid = need_head && take > 0;
    if (head_logits_valid) {
        axera_cmm & hl = bufs.at("head_logits");
        hl->invalidate(hl->vir, (size_t) take * VOCAB * sizeof(float));
    }
    if (timing) {
        const double total_ms = elapsed(begin);
        std::string groups_ms;
        for (double v : group_ms) {
            if (!groups_ms.empty()) groups_ms += ',';
            groups_ms += std::to_string(v);
        }
        std::fprintf(stderr, "axera prefill timing: role=%s pack_ms=%.6f total_ms=%.6f groups_ms=%s\n",
                     calls.front().k->desc->role.c_str(), pack_ms, total_ms, groups_ms.c_str());
    }
}

void moe_gqa::run_decode_row(int64_t cell, const uint16_t * x, const int32_t * p4, int pbase,
                             bool invalidate_logits) {
    active_io = &io;
    // the IO buffers are sized for a prefill page; a decode row writes a few bytes of each and cleans only those
    auto put = [&](const char * n, const void * v, size_t bytes) {
        axera_cmm & c = io.at(n);
        memcpy(c->vir, v, bytes);
        c->flush(c->vir, bytes);
    };
    put("x", x, H * sizeof(uint16_t));
    const int32_t p = rope_table ? p4[0] : 0;
    put("position_ids", &p, sizeof(p));
    if (!rope_table) {
        float cs[HD / 2], sn[HD / 2];
        mrope_cache(cs, sn, p4, fam->rope_base);
        put("cos", cs, sizeof(cs));
        put("sin", sn, sizeof(sn));
    }
    // decode_attention's cached_len = (pages - 1) * PG + last_page_len is the tokens already in KV, the
    // current cell itself; cell 0 has one empty page instead of -PG.  The current K/V go to page/off.
    const int page = (int) (cell / PG), off = (int) (cell % PG);
    const int hist_pages = cell == 0 ? 1 : (int) ((cell + PG - 1) / PG);
    const int32_t ind[2] = { 0, hist_pages };
    const int32_t hist_last = cell == 0 ? 0 : (int32_t) (cell - (int64_t) (hist_pages - 1) * PG);
    const int32_t loc[2] = { pbase + page, off };
    axera_cmm & idx = io.at("indices");
    GGML_ASSERT((size_t) (page + 1) * sizeof(int32_t) <= idx->size);
    int32_t * ix = (int32_t *) idx->vir;
    for (int i = 0; i <= page; ++i) ix[i] = pbase + i;
    idx->flush(idx->vir, (size_t) (page + 1) * sizeof(int32_t));
    put("indptr", ind, sizeof(ind));
    put("last_page_len", &hist_last, sizeof(hist_last));
    put("cache_location", loc, sizeof(loc));
    axera_cmm & hx = io.at("head_x");
    memset(hx->vir, 0, hx->size);
    const int32_t zero = 0, one = 1;
    put("head_rows", &zero, sizeof(zero));
    put("head_run", &one, sizeof(one));
    for (const char * n : { "layer0_run", "body_run" }) {
        if (io.count(n)) {
            put(n, &one, sizeof(one));
        }
    }
    GGML_ASSERT(dec.size() == 1);
    dec[0].k->run(dec[0].in, dec[0].out, "decode");
    head_logits_valid = invalidate_logits;
    if (invalidate_logits) {
        axera_cmm & hl = io.at("head_logits");
        hl->invalidate(hl->vir, VOCAB * sizeof(float));
    }
    head_first = 0;  // the decode batch is one row: its logits row is batch row 0
    head_n     = 1;
    small_head = false;
}

moe_gqa::bdec_profile & moe_gqa::select_bdec_profile(int n) {
    GGML_ASSERT(!bdec_profiles.empty() && n > 0 && n <= bdec_rows);
    for (auto & p : bdec_profiles) {
        if (p.rows >= n) {
            return p;
        }
    }
    return bdec_profiles.back();
}

void moe_gqa::run_batch_decode(int n, const int * slots, const int64_t * slot_cells, const uint16_t * x,
                               const int32_t * p4, bool invalidate_logits) {
    bdec_profile & prof = select_bdec_profile(n);
    const int br = prof.rows;
    GGML_ASSERT(n > 0 && n <= br && prof.calls.size() == 1);
    active_io = &io;
    axera_cmm & xi = io.at("x");
    uint16_t * xb = (uint16_t *) xi->vir;
    for (int r = 0; r < n; ++r) {
        memcpy(xb + (size_t) r * H, x + (size_t) r * IN, (size_t) H * sizeof(uint16_t));
    }
    if (n < br) {
        memset(xb + (size_t) n * H, 0, (size_t) (br - n) * H * sizeof(uint16_t));
    }
    xi->flush(xi->vir, (size_t) br * H * sizeof(uint16_t));

    if (!rope_table) {
        axera_cmm & ci = io.at("cos");
        axera_cmm & si = io.at("sin");
        float * cs = (float *) ci->vir;
        float * sn = (float *) si->vir;
        for (int r = 0; r < n; ++r) {
            mrope_cache(cs + (size_t) r * (HD / 2), sn + (size_t) r * (HD / 2), p4 + (size_t) r * 4, fam->rope_base);
        }
        if (n < br) {
            memset(cs + (size_t) n * (HD / 2), 0, (size_t) (br - n) * (HD / 2) * sizeof(float));
            memset(sn + (size_t) n * (HD / 2), 0, (size_t) (br - n) * (HD / 2) * sizeof(float));
        }
        ci->flush(ci->vir, (size_t) br * (HD / 2) * sizeof(float));
        si->flush(si->vir, (size_t) br * (HD / 2) * sizeof(float));
    }

    axera_cmm & req = io.at("request_count");
    *(int32_t *) req->vir = n;
    req->flush(req->vir, sizeof(int32_t));

    axera_cmm & indc = io.at("indptr");
    axera_cmm & idxc = io.at("indices");
    axera_cmm & vlnc = io.at("valid_kv_len");
    axera_cmm & cloc = io.at("cache_location");
    int32_t * ind = (int32_t *) indc->vir;
    int32_t * ix  = (int32_t *) idxc->vir;
    int32_t * vln = (int32_t *) vlnc->vir;
    int32_t * cl  = (int32_t *) cloc->vir;
    int32_t cur = 0;
    ind[0] = 0;
    for (int r = 0; r < br; ++r) {
        if (r < n) {
            const int     pbase = slots[r] * pages_per_slot;
            const int64_t c     = slot_cells[r];
            const int     pages = (int) ((c + PG - 1) / PG);
            GGML_ASSERT((size_t) (cur + pages) * sizeof(int32_t) <= idxc->size);
            for (int p = 0; p < pages; ++p) {
                ix[cur++] = pbase + p;
            }
            ind[r + 1]    = cur;
            vln[r]        = (int32_t) c;
            cl[2 * r + 0] = pbase + (int) (c / PG);
            cl[2 * r + 1] = (int) (c % PG);
        } else {
            ind[r + 1]    = cur;
            vln[r]        = 0;
            cl[2 * r + 0] = 0;
            cl[2 * r + 1] = 0;
        }
    }
    indc->flush(indc->vir, (size_t) (br + 1) * sizeof(int32_t));
    if (cur > 0) {
        idxc->flush(idxc->vir, (size_t) cur * sizeof(int32_t));
    }
    vlnc->flush(vlnc->vir, (size_t) br * sizeof(int32_t));
    cloc->flush(cloc->vir, (size_t) br * 2 * sizeof(int32_t));

    prof.calls[0].k->run(prof.calls[0].in, prof.calls[0].out, prof.role.c_str());
    for (int r = 0; r < n; ++r) {
        record_slot_cells(slots[r], slot_cells[r], 1, p4 + (size_t) r * 4);
    }
    head_logits_valid = invalidate_logits;
    if (invalidate_logits) {
        axera_cmm & hl = io.at("head_logits");
        hl->invalidate(hl->vir, (size_t) n * VOCAB * sizeof(float));
    }
}

bool moe_gqa::seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) {
    const uint16_t * xr = x;
    if (!xr) {
        GGML_ASSERT(batch0 == 0);
        xbuf.resize((size_t) n * IN);
        seq_rows(0, n, xbuf.data());
        xr = xbuf.data();
    }
    if (snap) snap->deferred = false;
    if (n < fam->small_batch) {
        // A small batch (PPL -ub 4, a short chat turn) would pad to 4096 rows; replay it row by row through
        // decode.  The batch0 rows are the replay prefix seqstate already recorded: they rebuild the state,
        // the logits are the rows after them, renumbered from zero for publish_logits().
        const int b0 = std::max(0, std::min(n, batch0));
        const int T  = n - b0;
        GGML_ASSERT(T > 0);
        small_logits.resize((size_t) T * VOCAB);
        for (int i = 0; i < n; ++i) {
            run_decode_row(c0 + i, xr + (size_t) i * IN, p4 + (size_t) i * 4);
            if (i >= b0) {
                memcpy(small_logits.data() + (size_t) (i - b0) * VOCAB, io.at("head_logits")->vir,
                       (size_t) VOCAB * sizeof(float));
            }
        }
        head_first = 0;
        head_n     = T;
        small_head = true;
        return true;
    }
    // each page takes the smallest prefill kernel that holds the remaining rows
    for (int off = 0; off < n;) {
        const int  rem  = n - off;
        const bool sml  = wp_small > 0 && rem <= wp_small;
        const int  rows = std::min(sml ? wp_small : wp, rem);
        run_prefill_page(c0 + off, rows, xr + (size_t) off * IN, p4 + (size_t) off * 4, c0 + batch0,
                         off + rows >= n, 0, nullptr, sml);
        off += rows;
    }
    return true;
}

bool moe_gqa::seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) {
    GGML_ASSERT(batch_row == 0);
    const bool want_greedy = axera::argmax_wanted() && io.count("head_ids") && io.count("head_vmax");
    run_decode_row(c, x, p4, 0, !want_greedy);
    return true;
}

void moe_gqa::seq_rows(int batch_row0, int n, uint16_t * dst) {
    if (n <= 0) return;
    if (batch_rows) {
        memcpy(dst, batch_rows + (size_t) batch_row0 * IN, (size_t) n * IN * sizeof(uint16_t));
    } else {
        memset(dst, 0, (size_t) n * IN * sizeof(uint16_t));
    }
}

const int32_t * moe_gqa::output_rows(ggml_cgraph * g, int n_out, int T) {
    GGML_ASSERT(n_out >= 0 && n_out <= T);
    if (n_out == 0 || n_out == T) return nullptr;
    ggml_tensor * out_ids = nullptr;
    if (n_out < T) {
        out_ids = names.find("out_ids");
        if (!out_ids || out_ids->type != GGML_TYPE_I32 || out_ids->ne[0] != n_out) {
            out_ids = nullptr;
            for (int i = 0; i < g->n_nodes; ++i) {
                ggml_tensor * n = g->nodes[i];
                if (n->op == GGML_OP_GET_ROWS && n->src[1] && n->src[1]->type == GGML_TYPE_I32 &&
                    n->src[1]->ne[0] == n_out && n->src[0]->ne[1] == T) {
                    out_ids = n->src[1];
                }
            }
        }
    }
    if (n_out < T && !out_ids) {
        GGML_ABORT("%s: %d of %d output rows without row indices\n", tag.c_str(), n_out, T);
    }
    return (const int32_t *) out_ids->data;
}

void moe_gqa::publish_logits(ggml_cgraph * g, ggml_tensor * logits, const int32_t * rows) {
    GGML_ASSERT(logits && logits->type == GGML_TYPE_F32 && logits->ne[0] == VOCAB);
    const int n_out = (int) logits->ne[1];
    if (n_out == 0) {
        return;  // a warm-up or an image-only batch asks for no logits
    }
    if (n_out > head_n) {
        GGML_ABORT("%s: %d requested logits rows but the page head computed %d (keep -ub <= %d)\n", tag.c_str(),
                   n_out, head_n, head_rows_n);
    }
    auto * dctx = ggml_backend_buffer_is_axera(logits->buffer)
                      ? (ggml_backend_axera_buffer_context *) logits->buffer->context : nullptr;
    // Zero-copy on-chip greedy fast path for single-token decode (skips 608 KB invalidate + memcpy + CPU argmax).
    if (!small_head && n_out == 1 && head_n == 1 && active_io == &io &&
        io.count("head_ids") && io.count("head_vmax") && axera::argmax_wanted()) {
        const int row = rows ? rows[0] : 0;
        if (row == head_first) {
            axera_cmm & hi = io.at("head_ids");
            axera_cmm & hv = io.at("head_vmax");
            hi->invalidate(hi->vir, sizeof(int32_t));
            hv->invalidate(hv->vir, sizeof(float));
            const int32_t pid  = *(const int32_t *) hi->vir;
            const float   pval = *(const float *) hv->vir;
            if (pid >= 0 && pid < VOCAB && std::isfinite(pval) &&
                axera::argmax_publish(&pid, &pval, 1, logits->data, (size_t) logits->nb[1])) {
                float * o = (float *) logits->data;
                o[pid] = pval;
                if (dctx) {
                    dctx->clean_p     = o;
                    dctx->clean_n     = (size_t) VOCAB * sizeof(float);
                    dctx->clean_epoch = axera_graph_epoch;
                }
                output_head::after(g, names);
                return;
            }
        }
    }
    if (!small_head && !head_logits_valid) {
        axera_cmm & hl = active_io->at("head_logits");
        hl->invalidate(hl->vir, (size_t) head_n * VOCAB * sizeof(float));
        head_logits_valid = true;
    }
    const float * head_src = small_head ? small_logits.data() : (const float *) active_io->at("head_logits")->vir;
    // The scheduler may place result_output in the lazy host buffer instead of CMM; host memory needs no
    // cache maintenance, only a CMM output does.
    for (int r = 0; r < n_out; ++r) {
        const int row = rows ? rows[r] : r;
        if (row < head_first || row >= head_first + head_n) {
            GGML_ABORT("%s: output row %d outside the head's %d..%d\n", tag.c_str(), row, head_first,
                       head_first + head_n - 1);
        }
        float * o = (float *) ((char *) logits->data + (size_t) r * logits->nb[1]);
        memcpy(o, head_src + (size_t) (row - head_first) * VOCAB, VOCAB * sizeof(float));
        if (dctx) {
            dctx->flush(o, VOCAB * sizeof(float));
            dctx->clean_p     = o;
            dctx->clean_n     = VOCAB * sizeof(float);
            dctx->clean_epoch = axera_graph_epoch;
        }
    }
    output_head::after(g, names);
}

ggml_status moe_gqa::compute_multi_slot(ggml_cgraph * g, ggml_tensor * logits, const std::vector<ggml_bf16_t> & xb,
                                        int T, const ggml_tensor * k_idxs, const ggml_tensor * kqm) {
    GGML_ASSERT(logits && logits->type == GGML_TYPE_F32 && logits->ne[0] == VOCAB);
    const int64_t kv_stride      = axera_n_ctx_seq() > 0 ? (int64_t) axera_n_ctx_seq() : cells;
    const kv_view kv(k_idxs, kqm, kv_stride, PG);
    const int64_t total_kv_cells = axera_kv_cells();
    const bool    unified        = total_kv_cells > 0 ? (kv_stride >= total_kv_cells) : (kv_stride > cells);
    const int32_t * sids         = axera_ubatch_seq_ids(T);
    auto slot_of = [&](int t) -> int { return sids ? (int) sids[t] : (int) kv.stream_of(t); };

    struct slot_run {
        int     slot, r0, len;
        int64_t c0;
    };
    std::vector<slot_run> runs;
    if (unified) {
        const int32_t * sid_ptr = sids;
        if (!sid_ptr) {
            unified_sids_buf.resize((size_t) T);
            for (int t = 0; t < T; ++t) {
                unified_sids_buf[(size_t) t] = (int32_t) kv.stream_of(t);
            }
            sid_ptr = unified_sids_buf.data();
        }
        for (int s = 0; s < n_slots; ++s) {
            auto & st   = unified_state_buf[(size_t) s];
            st.cell     = slot_cell[(size_t) s] > 0 ? slot_cell[(size_t) s] : -1;
            st.last_t   = slot_last_t[(size_t) s];
            st.ver_c0   = -1;
            st.ver_n    = 0;
            st.ver_pos0 = -1;
        }
        if (!build_unified_slot_runs(T, n_slots, sid_ptr, pbuf.data(), unified_state_buf, unified_runs_buf)) {
            GGML_LOG_WARN("%s: unified multi-slot sequence discontinuity; replaying\n", tag.c_str());
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        runs.reserve(unified_runs_buf.size());
        for (const auto & ur : unified_runs_buf) {
            runs.push_back({ ur.slot, ur.r0, ur.len, ur.c0 });
        }
    } else {
        for (int i = 0; i < T; ) {
            const int     sl = slot_of(i);
            const int64_t ci = kv.cell_of(i);
            int           j  = i + 1;
            while (j < T && slot_of(j) == sl && kv.cell_of(j) == ci + (j - i)) {
                ++j;
            }
            runs.push_back({ sl, i, j - i, ci });
            i = j;
        }
    }

    std::vector<int64_t> sim_cell = slot_cell;
    std::vector<bool>    seen_slot((size_t) n_slots, false);
    bool                 all_decode = true;
    for (const auto & run : runs) {
        if (run.slot < 0 || run.slot >= n_slots || run.c0 < 0 || run.c0 + run.len > cells) {
            GGML_LOG_ERROR("%s: multi-slot batch out of bounds (slot %d/%d, cell %lld+%d > %lld)\n",
                           tag.c_str(), run.slot, n_slots, (long long) run.c0, run.len, (long long) cells);
            last_seq_status = (int) SEQ_BAD_BATCH;
            return GGML_STATUS_FAILED;
        }
        if (run.c0 > sim_cell[(size_t) run.slot]) {
            GGML_LOG_WARN("%s: slot %d cache miss (cell %lld > %lld); replaying\n",
                          tag.c_str(), run.slot, (long long) run.c0, (long long) sim_cell[(size_t) run.slot]);
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (run.len != 1 || run.c0 == 0 || seen_slot[(size_t) run.slot]) {
            all_decode = false;
        }
        seen_slot[(size_t) run.slot] = true;
        sim_cell[(size_t) run.slot]  = run.c0 + run.len;
    }

    const int n_out = (int) logits->ne[1];
    std::vector<int32_t> out_rows;
    if (n_out > 0) {
        llm_out_rows(g, names, n_out, T, out_rows);
    }
    auto write_logit_row = [&](int oi, const float * src) {
        float * dst = (float *) ((char *) logits->data + (size_t) oi * logits->nb[1]);
        memcpy(dst, src, (size_t) VOCAB * sizeof(float));
    };
    auto copy_row_logits = [&](int batch_row, const float * src) {
        for (int oi = 0; oi < n_out; ++oi) {
            if (out_rows[(size_t) oi] == batch_row) {
                write_logit_row(oi, src);
            }
        }
    };

    const uint16_t * x_all = (const uint16_t *) xb.data();
    bool greedy_published = false;
    if (all_decode) {
        const bool greedy_batch = n_out > 0 && axera::argmax_wanted() && axera::argmax_batch_all_greedy();
        if (T == 1) {
            const int sl = runs[0].slot;
            const bool can_fast = greedy_batch && n_out == 1 && out_rows[0] == 0 &&
                                  io.count("head_ids") && io.count("head_vmax");
            run_decode_row(runs[0].c0, x_all, pbuf.data(), sl * pages_per_slot, !can_fast);
            record_slot_cells(sl, runs[0].c0, 1, pbuf.data());
            if (can_fast) {
                axera_cmm & hi = io.at("head_ids");
                axera_cmm & hv = io.at("head_vmax");
                hi->invalidate(hi->vir, sizeof(int32_t));
                hv->invalidate(hv->vir, sizeof(float));
                const int32_t pid  = *(const int32_t *) hi->vir;
                const float   pval = *(const float *) hv->vir;
                if (pid >= 0 && pid < VOCAB && std::isfinite(pval) &&
                    axera::argmax_publish(&pid, &pval, 1, logits->data, (size_t) logits->nb[1])) {
                    ((float *) logits->data)[pid] = pval;
                    greedy_published = true;
                } else {
                    axera_cmm & hl = io.at("head_logits");
                    hl->invalidate(hl->vir, (size_t) VOCAB * sizeof(float));
                    head_logits_valid = true;
                    copy_row_logits(0, (const float *) hl->vir);
                }
            } else {
                copy_row_logits(0, (const float *) io.at("head_logits")->vir);
            }
        } else {
            const bool can_fast = greedy_batch && T <= bdec_rows &&
                                  io.count("head_ids") && io.count("head_top_vals");
            if (T <= bdec_rows) {
                int     sl[16];
                int64_t cl[16];
                for (int r = 0; r < T; ++r) {
                    sl[r] = runs[(size_t) r].slot;
                    cl[r] = runs[(size_t) r].c0;
                }
                run_batch_decode(T, sl, cl, x_all, pbuf.data(), !can_fast);
                if (can_fast) {
                    axera_cmm & hi = io.at("head_ids");
                    axera_cmm & hv = io.at("head_top_vals");
                    hi->invalidate(hi->vir, (size_t) T * sizeof(int32_t));
                    hv->invalidate(hv->vir, (size_t) T * sizeof(float));
                    const int32_t * raw_ids  = (const int32_t *) hi->vir;
                    const float   * raw_vals = (const float *) hv->vir;
                    std::vector<int32_t> pids((size_t) n_out);
                    std::vector<float>   pvals((size_t) n_out);
                    bool ok = true;
                    for (int oi = 0; oi < n_out; ++oi) {
                        const int row = out_rows[(size_t) oi];
                        if (row < 0 || row >= T) { ok = false; break; }
                        pids[(size_t) oi]  = raw_ids[row];
                        pvals[(size_t) oi] = raw_vals[row];
                        if (pids[(size_t) oi] < 0 || pids[(size_t) oi] >= VOCAB || !std::isfinite(pvals[(size_t) oi])) {
                            ok = false;
                            break;
                        }
                    }
                    if (ok && axera::argmax_publish(pids.data(), pvals.data(), n_out, logits->data,
                                                    (size_t) logits->nb[1])) {
                        for (int oi = 0; oi < n_out; ++oi) {
                            float * dst = (float *) ((char *) logits->data + (size_t) oi * logits->nb[1]);
                            dst[pids[(size_t) oi]] = pvals[(size_t) oi];
                        }
                        greedy_published = true;
                    } else {
                        axera_cmm & hl = io.at("head_logits");
                        hl->invalidate(hl->vir, (size_t) T * VOCAB * sizeof(float));
                        head_logits_valid = true;
                        const float * hlp = (const float *) hl->vir;
                        for (int oi = 0; oi < n_out; ++oi) {
                            write_logit_row(oi, hlp + (size_t) out_rows[(size_t) oi] * VOCAB);
                        }
                    }
                } else {
                    const float * hl = (const float *) io.at("head_logits")->vir;
                    for (int oi = 0; oi < n_out; ++oi) {
                        write_logit_row(oi, hl + (size_t) out_rows[(size_t) oi] * VOCAB);
                    }
                    // Even in mixed greedy + non-greedy batches, publish on-chip argmax so greedy slots skip CPU scan.
                    if (n_out > 0 && axera::argmax_wanted() && io.count("head_ids") && io.count("head_top_vals")) {
                        axera_cmm & hi = io.at("head_ids");
                        axera_cmm & hv = io.at("head_top_vals");
                        hi->invalidate(hi->vir, (size_t) T * sizeof(int32_t));
                        hv->invalidate(hv->vir, (size_t) T * sizeof(float));
                        const int32_t * raw_ids  = (const int32_t *) hi->vir;
                        const float   * raw_vals = (const float *) hv->vir;
                        std::vector<int32_t> pids((size_t) n_out);
                        std::vector<float>   pvals((size_t) n_out);
                        bool ok = true;
                        for (int oi = 0; oi < n_out; ++oi) {
                            const int row = out_rows[(size_t) oi];
                            if (row < 0 || row >= T) { ok = false; break; }
                            pids[(size_t) oi]  = raw_ids[row];
                            pvals[(size_t) oi] = raw_vals[row];
                            if (pids[(size_t) oi] < 0 || pids[(size_t) oi] >= VOCAB || !std::isfinite(pvals[(size_t) oi])) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            (void) axera::argmax_publish(pids.data(), pvals.data(), n_out, logits->data,
                                                         (size_t) logits->nb[1]);
                        }
                    }
                }
            } else {
                for (int r0 = 0; r0 < T; r0 += bdec_rows) {
                    const int n = std::min(bdec_rows, T - r0);
                    int       sl[16];
                    int64_t   cl[16];
                    for (int r = 0; r < n; ++r) {
                        sl[r] = runs[(size_t) (r0 + r)].slot;
                        cl[r] = runs[(size_t) (r0 + r)].c0;
                    }
                    run_batch_decode(n, sl, cl, x_all + (size_t) r0 * IN, pbuf.data() + (size_t) r0 * 4, true);
                    const float * hl = (const float *) io.at("head_logits")->vir;
                    for (int oi = 0; oi < n_out; ++oi) {
                        const int row = out_rows[(size_t) oi];
                        if (row >= r0 && row < r0 + n) {
                            write_logit_row(oi, hl + (size_t) (row - r0) * VOCAB);
                        }
                    }
                }
            }
        }
    } else {
        for (const auto & run : runs) {
            const int pbase = run.slot * pages_per_slot;
            if (run.len == 1) {
                run_decode_row(run.c0, x_all + (size_t) run.r0 * IN, pbuf.data() + (size_t) run.r0 * 4, pbase);
                copy_row_logits(run.r0, (const float *) io.at("head_logits")->vir);
                record_slot_cells(run.slot, run.c0, 1, pbuf.data() + (size_t) run.r0 * 4);
                continue;
            }
            int     off = 0;
            int64_t c   = run.c0;
            if (c % PG != 0) {
                const int step = std::min(run.len, PG - (int) (c % PG));
                for (int k = 0; k < step; ++k) {
                    const int gr = run.r0 + k;
                    run_decode_row(c, x_all + (size_t) gr * IN, pbuf.data() + (size_t) gr * 4, pbase);
                    copy_row_logits(gr, (const float *) io.at("head_logits")->vir);
                    ++c;
                }
                off += step;
            }
            if (off < run.len) {
                const int rem = run.len - off;
                if (rem == 1 || rem < fam->small_batch) {
                    for (int k = 0; k < rem; ++k) {
                        const int gr = run.r0 + off + k;
                        run_decode_row(c, x_all + (size_t) gr * IN, pbuf.data() + (size_t) gr * 4, pbase);
                        copy_row_logits(gr, (const float *) io.at("head_logits")->vir);
                        ++c;
                    }
                } else {
                    std::vector<std::pair<int, int>> rem_outs;
                    for (int oi = 0; oi < n_out; ++oi) {
                        const int row = out_rows[(size_t) oi];
                        if (row >= run.r0 + off && row < run.r0 + run.len) {
                            rem_outs.push_back({ row, oi });
                        }
                    }
                    std::sort(rem_outs.begin(), rem_outs.end());
                    size_t out_cursor = 0;
                    while (off < run.len) {
                        const int gr0   = run.r0 + off;
                        int       chunk = std::min(wp, run.len - off);
                        size_t    end_o = out_cursor;
                        while (end_o < rem_outs.size() && rem_outs[end_o].first < gr0 + chunk) {
                            ++end_o;
                        }
                        if ((int) (end_o - out_cursor) > head_rows_n) {
                            const int lim = rem_outs[out_cursor + (size_t) head_rows_n].first - gr0;
                            chunk = (lim / PG) * PG;
                            GGML_ASSERT(chunk >= PG);
                            end_o = out_cursor;
                            while (end_o < rem_outs.size() && rem_outs[end_o].first < gr0 + chunk) {
                                ++end_o;
                            }
                        }
                        std::vector<int> head_sel;
                        head_sel.reserve(end_o - out_cursor);
                        for (size_t k = out_cursor; k < end_o; ++k) {
                            head_sel.push_back(rem_outs[k].first - gr0);
                        }
                        last_only = head_sel.size() <= 1;
                        run_prefill_page(c, chunk, x_all + (size_t) gr0 * IN, pbuf.data() + (size_t) gr0 * 4,
                                         c, !head_sel.empty(), pbase, &head_sel);
                        if (!head_sel.empty()) {
                            const float * hl = (const float *) io.at("head_logits")->vir;
                            for (size_t k = out_cursor; k < end_o; ++k) {
                                write_logit_row(rem_outs[k].second, hl + (k - out_cursor) * VOCAB);
                            }
                        }
                        out_cursor = end_o;
                        c   += chunk;
                        off += chunk;
                    }
                }
            }
            record_slot_cells(run.slot, run.c0, run.len, pbuf.data() + (size_t) run.r0 * 4);
        }
    }

    if (warmup_active()) {
        reset_all_slots();
    }
    if (n_out > 0) {
        if (ggml_backend_buffer_is_axera(logits->buffer)) {
            auto * dctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
            const size_t total_b = (size_t) (n_out - 1) * logits->nb[1] + (size_t) VOCAB * sizeof(float);
            if (!greedy_published) {
                dctx->flush(logits->data, total_b);
            }
            dctx->clean_p     = logits->data;
            dctx->clean_n     = total_b;
            dctx->clean_epoch = axera_graph_epoch;
        }
        output_head::after(g, names);
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status moe_gqa::compute(ggml_cgraph * g) {
    const auto & t = names.of(g);
    ggml_tensor * norm0   = names.find("attn_norm-0");
    ggml_tensor * logits  = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    if (!norm0 || !logits || !inp_pos) {
        GGML_LOG_ERROR("%s: a graph of %d nodes that is not the whole model (-ngl 99)\n", tag.c_str(), g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    // Qwen3-VL's token input is a [H, T] view of the [H + 3 * H, T] embedding: the deepstack planes follow
    // the token row (zero for text tokens).  The row is read IN floats wide.
    // The named attention norm includes multiplication by the learned scale.
    auto * rms = norm0;
    while (rms && rms->op != GGML_OP_RMS_NORM) rms = rms->src[0];
    ggml_tensor * x0 = rms ? rms->src[0] : nullptr;
    const bool candidate = x0 && x0->ne[1] > 1 && man.model == "qwen3_omni_moe";
    if (!candidate) x0 = llm_input(g, norm0, false);
    const int T = (int) x0->ne[1];
    const ggml_tensor * w0 = t.at("blk.0.attn_norm.weight");
    if (bound != w0->data) {
        L = llm_layers(t);
        GGML_ASSERT(L == LAYERS && x0->ne[0] == H);
        init(t, llm_rope_node(g), inp_pos);
        bound = w0->data;
    }
    GGML_ASSERT(x0->ne[0] == H && x0->nb[1] >= (size_t) IN * sizeof(float));
    const ggml_tensor * k_idxs = names.find("attn_inp_k_idxs");
    const ggml_tensor * kqm    = names.find("attn_inp_kq_mask");
    GGML_ASSERT(k_idxs && k_idxs->type == GGML_TYPE_I64 && k_idxs->ne[0] == T && kqm);
    llm_positions(inp_pos, T, pbuf);
    const size_t count = (size_t) T * IN;
    if (input_rows.size() < count) input_rows.resize(count);
    auto & xb = input_rows;
    const bool gathered = candidate && IN == (PLANES+1)*H &&
            omni::gather_input<H, PLANES>(x0, T, xb.data(), axera_host_pool());
    if (!gathered) {
        if (candidate) x0 = llm_input(g, norm0, false);
        axera_host_pool().run(T, [&](int64_t r) {
            ggml_fp32_to_bf16_row((const float *) ((const char *) x0->data + (size_t) r * x0->nb[1]),
                                  xb.data() + (size_t) r * IN, IN);
        });
    }
    if (candidate && std::getenv("GGML_AXERA_PREFILL_TRACE")) {
        std::fprintf(stderr, "axera omni input: rows=%d gather=%d\n", T, int(gathered));
    }
    batch_rows      = xb.data();
    last_seq_status = 0;
    if (multi_slot) {
        return compute_multi_slot(g, logits, xb, T, k_idxs, kqm);
    }
    const kv_view kv(k_idxs, kqm, cells, PG);
    if (!llm_one_sequence(kv, T, fam->model)) {
        return GGML_STATUS_FAILED;
    }
    const int n_out = (int) logits->ne[1];
    const int32_t * rows = output_rows(g, n_out, T);
    last_only = omni::last_position(n_out, T, rows);
    const int64_t    c0  = kv.cell_of(0);
    const seq_status sst = seq->feed(c0, T, (const uint16_t *) xb.data(), pbuf.data());
    if (sst != SEQ_OK) {
        last_seq_status = (int) llm_seq_log(sst, c0, *seq, fam->model);
        return GGML_STATUS_FAILED;
    }
    publish_logits(g, logits, rows);
    return GGML_STATUS_SUCCESS;
}

// the sequence state: every layer's KV pages before the current cell and core/seqstate's blob (core/kv_state)
kv_state_format moe_gqa::state_format() const {
    kv_state_format f;
    f.magic   = fam->magic;
    f.version = fam->version;
    f.page_b  = kv_page_b;
    f.pages   = kv_pages;
    f.pg      = PG;
    f.cells   = cells;
    return f;
}

cmm_kv_pools moe_gqa::state_pools() const {
    cmm_kv_pools p;
    for (const auto & [c, off] : kv_layer) {
        p.p.push_back({ c, off });
    }
    return p;
}

struct multi_slot_state_hdr {
    char     magic[8];
    uint32_t version;
    uint32_t n_layers;
    uint32_t kv_page_b;
    int64_t  live_cells;
};

size_t moe_gqa::state_size(uint32_t flags) const {
    return !inited || multi_slot ? 0 : kv_state_size(state_format(), state_pools(), *seq, flags & state_flags_partial_only);
}

size_t moe_gqa::state_write(void * dst, size_t size, uint32_t flags) {
    axera_timer  tw("state write");
    cmm_kv_pools p = state_pools();
    return !inited || multi_slot ? 0 : kv_state_write(state_format(), p, *seq, dst, size, flags & state_flags_partial_only);
}

size_t moe_gqa::state_read(const void * src, size_t size, uint32_t flags) {
    axera_timer  tr("state read");
    cmm_kv_pools p = state_pools();
    return !inited || multi_slot ? 0 : kv_state_read(state_format(), p, *seq, src, size, flags & state_flags_partial_only);
}

size_t moe_gqa::state_seq_size(int32_t seq_id, uint32_t flags) const {
    if (!multi_slot) {
        return state_size(flags);
    }
    if (!inited || seq_id < 0 || seq_id >= n_slots || (flags & state_flags_partial_only)) {
        return 0;
    }
    const int64_t live = slot_cell[(size_t) seq_id];
    const size_t  nkv  = (size_t) ((live + PG - 1) / PG);
    return sizeof(multi_slot_state_hdr) + (size_t) LAYERS * nkv * kv_page_b + (size_t) live * sizeof(int32_t);
}

size_t moe_gqa::state_seq_write(int32_t seq_id, void * dst, size_t size, uint32_t flags) {
    if (!multi_slot) {
        return state_write(dst, size, flags);
    }
    axera_timer tw("state seq write");
    const size_t total = state_seq_size(seq_id, flags);
    if (total == 0 || size < total) {
        return 0;
    }
    const int64_t live    = slot_cell[(size_t) seq_id];
    const size_t  layer_b = (size_t) ((live + PG - 1) / PG) * kv_page_b;
    multi_slot_state_hdr h = { "AXMGS1", 2, (uint32_t) LAYERS, (uint32_t) kv_page_b, live };
    memcpy(dst, &h, sizeof(h));
    if (layer_b > 0) {
        const size_t slot_b = (size_t) seq_id * (size_t) pages_per_slot * kv_page_b;
        auto slot_ptr = [&](int l) -> uint8_t * {
            return (uint8_t *) (*kv_layer[(size_t) l].first)->vir + kv_layer[(size_t) l].second + slot_b;
        };
        for (int l = 0; l < LAYERS; ++l) {
            (*kv_layer[(size_t) l].first)->invalidate(slot_ptr(l), layer_b);
        }
        uint8_t * kv_out = (uint8_t *) dst + sizeof(h);
        axera_host_pool().run(LAYERS, [&](int64_t l) {
            memcpy(kv_out + (size_t) l * layer_b, slot_ptr((int) l), layer_b);
        });
    }
    if (live > 0) {
        int32_t * pos_out = (int32_t *) ((uint8_t *) dst + sizeof(h) + (size_t) LAYERS * layer_b);
        const auto & pts = slot_pos_t[(size_t) seq_id];
        for (int64_t k = 0; k < live; ++k) {
            pos_out[k] = (size_t) k < pts.size() ? pts[(size_t) k] : (int32_t) k;
        }
    }
    return total;
}

size_t moe_gqa::state_seq_read(int32_t seq_id, const void * src, size_t size, uint32_t flags) {
    if (!multi_slot) {
        return state_read(src, size, flags);
    }
    axera_timer tr("state seq read");
    if (!inited || seq_id < 0 || seq_id >= n_slots || (flags & state_flags_partial_only) ||
        size < sizeof(multi_slot_state_hdr)) {
        return 0;
    }
    multi_slot_state_hdr h;
    memcpy(&h, src, sizeof(h));
    if (memcmp(h.magic, "AXMGS1", 6) != 0 || (h.version != 1 && h.version != 2) || h.n_layers != (uint32_t) LAYERS ||
        h.kv_page_b != (uint32_t) kv_page_b || h.live_cells < 0 || h.live_cells > cells) {
        return 0;
    }
    const size_t layer_b = (size_t) ((h.live_cells + PG - 1) / PG) * kv_page_b;
    const size_t pos_b   = h.version >= 2 ? (size_t) h.live_cells * sizeof(int32_t) : 0;
    const size_t total   = sizeof(h) + (size_t) LAYERS * layer_b + pos_b;
    if (size < total) {
        return 0;
    }
    if (layer_b > 0) {
        const size_t    slot_b = (size_t) seq_id * (size_t) pages_per_slot * kv_page_b;
        const uint8_t * kv_in  = (const uint8_t *) src + sizeof(h);
        auto slot_ptr = [&](int l) -> uint8_t * {
            return (uint8_t *) (*kv_layer[(size_t) l].first)->vir + kv_layer[(size_t) l].second + slot_b;
        };
        axera_host_pool().run(LAYERS, [&](int64_t l) {
            memcpy(slot_ptr((int) l), kv_in + (size_t) l * layer_b, layer_b);
        });
        for (int l = 0; l < LAYERS; ++l) {
            (*kv_layer[(size_t) l].first)->flush(slot_ptr(l), layer_b);
        }
    }
    slot_cell[(size_t) seq_id] = h.live_cells;
    auto & pts = slot_pos_t[(size_t) seq_id];
    pts.resize((size_t) h.live_cells);
    if (h.version >= 2 && h.live_cells > 0) {
        memcpy(pts.data(), (const uint8_t *) src + sizeof(h) + (size_t) LAYERS * layer_b, pos_b);
    } else {
        for (int64_t k = 0; k < h.live_cells; ++k) {
            pts[(size_t) k] = (int32_t) k;
        }
    }
    slot_last_t[(size_t) seq_id] = h.live_cells > 0 ? pts.back() : -1;
    return total;
}

void moe_gqa::memory_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) {
    (void) p1;
    if (!inited || !multi_slot) {
        return;
    }
    auto trim_slot = [&](int s) {
        if (p0 <= 0) {
            slot_cell[(size_t) s]   = 0;
            slot_last_t[(size_t) s] = -1;
            slot_pos_t[(size_t) s].clear();
            return;
        }
        const int64_t keep = pos_to_cell(s, p0);
        slot_cell[(size_t) s] = keep;
        slot_pos_t[(size_t) s].resize((size_t) keep);
        slot_last_t[(size_t) s] = keep > 0 ? slot_pos_t[(size_t) s].back() : -1;
    };
    if (seq_id < 0) {
        for (int s = 0; s < n_slots; ++s) {
            trim_slot(s);
        }
    } else if (seq_id < n_slots) {
        trim_slot(seq_id);
    }
}

void moe_gqa::memory_seq_cp(int32_t seq_id_src, int32_t seq_id_dst, int32_t p0, int32_t p1) {
    if (!inited || !multi_slot || seq_id_src == seq_id_dst ||
        seq_id_src < 0 || seq_id_src >= n_slots || seq_id_dst < 0 || seq_id_dst >= n_slots) {
        return;
    }
    const int64_t n_cells = p0 > 0 ? 0 : (p1 < 0 ? slot_cell[(size_t) seq_id_src]
                                                 : pos_to_cell(seq_id_src, p1));
    const size_t  layer_b = (size_t) ((n_cells + PG - 1) / PG) * kv_page_b;
    if (layer_b > 0) {
        const size_t src_b = (size_t) seq_id_src * (size_t) pages_per_slot * kv_page_b;
        const size_t dst_b = (size_t) seq_id_dst * (size_t) pages_per_slot * kv_page_b;
        auto ptr = [&](int l, size_t sb) -> uint8_t * {
            return (uint8_t *) (*kv_layer[(size_t) l].first)->vir + kv_layer[(size_t) l].second + sb;
        };
        for (int l = 0; l < LAYERS; ++l) {
            (*kv_layer[(size_t) l].first)->invalidate(ptr(l, src_b), layer_b);
        }
        axera_host_pool().run(LAYERS, [&](int64_t l) {
            memcpy(ptr((int) l, dst_b), ptr((int) l, src_b), layer_b);
        });
        for (int l = 0; l < LAYERS; ++l) {
            (*kv_layer[(size_t) l].first)->flush(ptr(l, dst_b), layer_b);
        }
    }
    slot_cell[(size_t) seq_id_dst] = n_cells;
    auto & dst_pts = slot_pos_t[(size_t) seq_id_dst];
    const auto & src_pts = slot_pos_t[(size_t) seq_id_src];
    dst_pts.resize((size_t) n_cells);
    for (int64_t k = 0; k < n_cells; ++k) {
        dst_pts[(size_t) k] = (size_t) k < src_pts.size() ? src_pts[(size_t) k] : (int32_t) k;
    }
    slot_last_t[(size_t) seq_id_dst] = n_cells > 0 ? dst_pts.back() : -1;
}

}  // namespace

std::shared_ptr<model> make_moe_gqa(const manifest & m) { return std::make_shared<moe_gqa>(m); }

}  // namespace axera

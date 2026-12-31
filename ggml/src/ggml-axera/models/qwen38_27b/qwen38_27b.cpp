// Axera NPU backend: Qwen3.8-27B (64 layers: 16 blocks of 3 gated delta net layers and one gated attention layer,
// dense MLP)
//
// One path, the manifest's kernels (ax-dsl-kernels models/qwen38_27b):
//   prefill  role prefill: the whole model in one call per page of 256 cells (a runtime loop over the 16 blocks, the
//            layers' weights in banks [16, ...] indexed by the block), the last page of a batch padded (valid_tokens).
//            Its history is whole pages: a batch that starts inside a page restarts at the page's first cell from the
//            recurrent state saved there, with the page's earlier inputs (kept) before its own
//   decode   role decode.group: 16 consecutive layers per call (weights in packs), 4 calls per token, then lm_head
//   verify   role decode.verify (speculative decoding: a batch of 2 - 4 tokens after the last cell): the decode
//            groups' layers for 4 rows per call, on the decode groups' packs, with the recurrent state after each row
//            (snapshots); a next batch that starts inside it (drafts rejected) continues from the snapshot there
//   mtp      roles mtp.t1 / mtp.prompt: the MTP block (blk.<L>.*, a draft context's graphs) on its own paged KV cache
// With -np > 1 (compute_multi): the multi-concurrency path of the manifest's optional roles
//   decode.batch    8 requests' one token each through one 4-layer body, the host looping block_index 0..15
//   mixed.step.t128 / mixed.step   a ragged 128 / 256-row page of prefill chunks and 1-token decodes, 1-block calls
//   lm_head.verify8 the 8-row fused head
// The per-slot GDN state lives in slot-major pools [MAX_SLOTS x 48, ...] (SLOT_ST); a slot owns
// kv_pages / n_seq_max consecutive pages of every per-block KV pool. At -np 1 nothing of this is loaded or run.
// The state is this adapter's (CMM pools in the prefill kernel's layouts, the decode group bound to each layer's part):
// the KV cache paged [16][64 pages][K, V][256][4 x 256] bf16, the delta-net states [48][48][128][128] f32 and conv
// states q / k [48][3][2048], v [48][3][6144] bf16 (value heads in HF order); after a verification the current state of
// a delta-net layer is a snapshot's row (where[]). Weights only from the GGUF.

#include "../model.h"
#include "../../core/dflash_bridge.h"
#include "../../core/dflash_tier8.h"
#include "../../core/seqstate.h"
#include "../../core/params.h"
#include "../../ops/ops.h"
#include "../../ops/llm.h"
#include "../../ops/gdn_bank.h"
#include "../../ops/gdn_mtp.h"
#include "../../ops/gdn_state.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <set>

namespace axera {
namespace {

constexpr int PG = 256;           // cells per page = prefill rows per call = the decode kernels' KV block
constexpr int KH = 16, VH = 48;   // key / value heads of a delta-net layer
constexpr int REP = VH / KH;

static constexpr char     Q27_SLOT_MAGIC[8]         = "AX27SL1";
static constexpr size_t   Q27_SLOT_MAGIC_LEN        = 7;
static constexpr uint32_t Q27_SLOT_VERSION          = 1;
static constexpr uint32_t Q27_SLOT_FLAG_PARTIAL     = 1u << 0;
static constexpr uint32_t Q27_SLOT_FLAG_HAS_VER     = 1u << 1;
static constexpr uint32_t Q27_SLOT_FLAG_SNAP_CONTIG = 1u << 2;
static constexpr uint32_t Q27_SLOT_FLAG_VER_PACKED  = 1u << 3;

struct q27_slot_state_header {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t n_attn;
    uint32_t kv_page_b;
    uint32_t nkv_pages;
    int32_t  ver_n;
    int64_t  slot_cell;
    int32_t  slot_last_t;
    int32_t  ver_t0;
    int64_t  ver_c0;
    int32_t  ver_stride;
    int32_t  reserved;
    uint64_t st_bytes[4];
    uint64_t delta_bytes[3];
    uint64_t snap_bytes[3];
    uint64_t kv_n;
};

using call = npu_call;

class qwen38_27b final : public model, public seq_model, gdn_state {
  public:
    explicit qwen38_27b(const manifest & m) : man(m), prm(m) {}
    ~qwen38_27b() override {
        KVC.clear();
        dflash_bridge_register_target(false);
    }
    ggml_status compute(ggml_cgraph * g) override;
    size_t       state_size(uint32_t flags) const override;
    size_t       state_write(void * dst, size_t size, uint32_t flags) override;
    size_t       state_read(const void * src, size_t size, uint32_t flags) override;
    size_t       state_seq_size(int32_t seq_id, uint32_t flags) const override;
    size_t       state_seq_write(int32_t seq_id, void * dst, size_t size, uint32_t flags) override;
    size_t       state_seq_read(int32_t seq_id, const void * src, size_t size, uint32_t flags) override;
    void         state_commit(int64_t n_cells) override { state_seq_commit(0, n_cells); }
    void         state_seq_commit(int32_t seq_id, int64_t n_cells) override {
        if (!bdec.k || slot_ver.empty()) {
            return;
        }
        const int slot = seq_id < 0 ? 0 : (int) seq_id;
        if (slot < 0 || slot >= (int) slot_ver.size()) {
            return;
        }
        auto & sv = slot_ver[(size_t) slot];
        if (sv.ver_c0 < 0 || sv.ver_n <= 0) {
            return;
        }
        // n_cells comes from llama_memory::seq_pos_max(seq_id) + 1 (temporal pos_t + 1).
        // Use sv.ver_t0 when available so M-RoPE multimodal prompts (where pos_t != logical cell)
        // commit the exact accepted token count dp = n_cells - sv.ver_t0.
        const int64_t dp = sv.ver_t0 >= 0 ? (n_cells - (int64_t) sv.ver_t0) : (n_cells - sv.ver_c0);
        if (dp >= 1 && dp <= (int64_t) sv.ver_n) {
            const int64_t target_cell = sv.ver_c0 + dp;
            slot_commit_verify(slot, target_cell);
            slot_cell[(size_t) slot] = target_cell;
        }
    }
    kv_state_format state_format() const;
    cmm_kv_pools    state_pools() const;
    int          last_state_status() const override { return last_seq_status; }

    seq_caps seq_get_caps() const override;
    void     seq_state_save(uint8_t * dst) override { state_save(dst); }
    void     seq_state_load(const uint8_t * src) override {
        if (state_load(src)) {
            mtp.clear();
        }
    }
    bool     seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) override;
    bool     seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) override;
    void     seq_rows(int batch_row0, int n, uint16_t * dst) override;
    bool     seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) override;
    void     seq_verify_keep(int k) override { verify_keep(k); }
    void     seq_verify_peek(int k, uint8_t * dst) override { verify_peek(k, dst); }

  private:
    const manifest & man;
    params           prm;
    graph_names      names;
    const void *     bound = nullptr;

    gdn_mtp     mtp;  // the MTP block (draft context graphs)
    output_head head;

    void init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node, int L_, int H_);
    gdn_mtp_env mtp_env();
    void      prefill(int64_t c0, int n, const ggml_bf16_t * x, const int32_t * p4, std::vector<float> & h, int out0,
                      seq_snap * snap);

    // ---- -np > 1: the multi-concurrency path (roles decode.batch, mixed.step.t128 / mixed.step, lm_head.verify8) ----
    // one mixed-step page variant (128 or 256 rows) and its bound IO
    struct mstep_t {
        npu_call             c;      // the kernel and its bound IO
        int                  rows = 0, cap = 0;
        bool                 is_1blk = false;
        bool                 has_taps = false;
        axera_cmm            X, OUT, PIDS, QO, REQ, SLOTS, INDPTR, VLEN, LOC, BLK, TAPS;
        const axera_cmm *    out_buf = nullptr;  // OUT (the page's output rows)
    };
    struct ver_group_t {
        npu_call             c;
        int                  S = 0;
        int                  slot_rows = 0;
        int                  delta_t = 0;
        int                  snap_t = 0;
        bool                 is_1blk = false;
        bool                 is_dyn = false;
        bool                 is_packed = false;
        bool                 has_fused_fc = false;
        int                  packed_max_slots = 0;
        bool                 snap_contig = false;
        bool                 in_kernel_conv = false;
        axera_cmm            X, OUT, PIDS, SLOTS, NPREV, INDPTR, VLEN, LOC, BLK;
        axera_cmm            KV_STRIDE, ACTIVE_SLOTS, D_PREV_BANK, D_NEW_BANK, SNAP_BANK;
        axera_cmm            TAPS_ALL, DO_FC, CTX_RAW_OUT;
        const axera_cmm *    out = nullptr;
        int                  in_d[4][3] = {};
        int                  in_p[4][3] = {};
        int                  in_s[4][3] = {};
        int                  in_taps[4] = { -1, -1, -1, -1 };
        size_t               b_d[4][3]  = {};
        size_t               b_p[4][3]  = {};
        size_t               b_s[4][3]  = {};
        size_t               b_taps[4]  = {};
        int                  in_kv_1blk = -1;
        size_t               b_kv_1blk  = 0;
        int                  in_fc_w    = -1;
        int                  in_fc_s    = -1;
        int                  in_fc_z    = -1;
        size_t               b_fc_w     = 0;
        size_t               b_fc_s     = 0;
        size_t               b_fc_z     = 0;
        bool                 fc_banks_bound = false;
    };
    struct slot_ver_t {
        axera_cmm            delta[2][3];
        axera_cmm            snap[3];
        axera_cmm            vtaps;
        int                  dset = 0;
        int64_t              ver_c0 = -1;
        int                  ver_n = 0;
        int                  ver_stride = 0;
        int                  ver_delta_t = 0;
        int                  ver_snap_t = 0;
        int32_t              ver_t0 = -1;
        bool                 snap_contig = false;
        bool                 ver_packed = false;
    };
    struct ver_cmm_slice {
        const axera_cmm *    buf    = nullptr;
        size_t               offset = 0;
        size_t               bytes  = 0;
    };
    struct ver_cmm_mut_slice {
        axera_cmm *          buf    = nullptr;
        size_t               offset = 0;
        size_t               bytes  = 0;
    };
    // one request of a mixed-step page: its slot, its first cell, its first batch row, its row count
    struct mstep_req {
        int     slot;
        int64_t c0;
        int     r0;
        int     len;
    };
    // a batch's run of consecutive rows of one sequence
    struct slot_run {
        int     slot, r0, len;
        int64_t c0;
    };
    axera_cmm               KV_ALL;         // contiguous [na * kv_alloc] slab (KVC[0..na-1] are views into it)
    npu_call                bdec;           // role decode.batch
    axera_cmm               BX, BOUT, BPOS, BREQ, BSLOTS, BINDPTR, BINDICES, BVLEN, BCLOC, BBLK, BKV_STRIDE;
    std::vector<mstep_t>    msteps;         // mixed.step.t128, then mixed.step
    mstep_t                 mstep_dflash;   // mixed.step.t128.dflash (optional DFlash tap variant)
    ver_group_t             ver1, ver2, ver4, ver8, ver8x4, ver16x4, ver16x8;
    axera_cmm               PACKED8_DELTA_U, PACKED8_DELTA_K, PACKED8_DELTA_G;
    axera_cmm               PACKED8_SNAP[3];
    axera_cmm               COMMIT_PAD_DELTA[3];  // lazy 1-slot scratch for Layout B (delta_t=4 -> gdn.apply T=8)
    npu_call                app;            // role gdn.apply
    axera_cmm               VTAP_SLOT, VNPREV, V2STAGE;
    axera_cmm               SLOT_ST[4];     // slot-major state / q / k / v pools (zeroed at init)
    std::vector<int64_t>              slot_cell;      // each slot's next cell (-1: the slot holds no sequence)
    std::vector<int32_t>              slot_last_t;    // --kv-unified: last temporal M-RoPE position seen per slot (-1: none)
    std::vector<slot_ver_t>           slot_ver;       // per-slot speculative DFlash verify state
    std::vector<std::vector<int32_t>> slot_pages;     // [slot][logical_page] -> physical_page in [0, kv_pool_pages)
    std::vector<int8_t>               page_owner;     // [kv_pool_pages]: -1 = free, else owning slot
    std::vector<int>                  slot_need_buf;  // pre-allocated [bdec_max_slots] scratch (no hot-path alloc)
    std::vector<uint8_t>              slot_reset_buf; // pre-allocated [bdec_max_slots] scratch (no hot-path alloc)
    int                               kv_pool_pages = 0, kv_alloc_pages = 0, kv_scratch_page = 0;
    int                               bdec_rows = 0, bdec_max_slots = 0, bdec_is_1blk = 0, bdec_is_dyn = 0;
    bool                              s16_mode = false;  // true iff -np 9..16 with s16 state/delta/snap pools
    int                               df_ver_rows = 0;
    bool                              df_ver_ready = false;
    bool                              dflash_active = false;
    bool                              dflash_zero_copy = false;
    std::vector<int>                  dflash_zc_layers;
    int                               pfs_bound_slot = -1;
    const void *                      verify_heads_w = nullptr;
    std::vector<ggml_bf16_t>          fast_pf_rows;
    std::vector<float>                fast_pf_h;
    std::vector<float>                multi_h_buf;
    std::vector<int32_t>              multi_p4_buf;
    std::vector<int>                  multi_out_rows;
    int                               ng = 0, na = 0;  // delta-net layers / attention layers (of all L)

    int          packed_max_slots_8() const;
    int          packed_base_delta_t() const;
    int          packed_base_snap_t() const;
    size_t       packed_delta_bank_bytes(int k, int dt) const;
    size_t       packed_snap_slot_bytes(int k, int st) const;
    void         slot_spill_packed_to_unpacked(int slot);
    bool         slot_active_ver_slices(int slot, ver_cmm_slice dl[3], ver_cmm_slice sn[3]) const;
    bool         slot_state_validate_header(const q27_slot_state_header & h, bool partial, size_t size_bytes,
                                            size_t & need_bytes) const;
    bool         slot_state_prepare_ver(int slot, const q27_slot_state_header & h, ver_cmm_mut_slice dl[3],
                                        ver_cmm_mut_slice sn[3]);
    size_t       slot_state_size(int slot, uint32_t flags) const;
    size_t       slot_state_write(int slot, void * dst, size_t size, uint32_t flags);
    size_t       slot_state_read(int slot, const void * src, size_t size, uint32_t flags);
    void         bind_prefill_slot(int slot);
    void         init_multislot();
    void         init_dflash_target();
    void         slot_free_pages(int slot);
    void         slot_reset_all_pages();
    bool         slot_ensure_pages(int slot, int need_pages);
    void         on_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) override;
    void         on_seq_keep(int32_t seq_id) override;
    void         ensure_slot_ver(int slot);
    void         prepare_ver_tap_slots(const ver_group_t & vg, int & tap_slots_total, int & embed_slot);
    void         slot_restore_conv(int slot, int acc);
    void         slot_commit_verify(int slot, int64_t target_cell);
    void         slot_run_verify_group(ver_group_t & vg, int n_active, const int * slots, const int64_t * c0s,
                                       const int * ns, const float * const * xfs, size_t xf_nb1,
                                       const int32_t * const * p4s, float * const * h_outs, bool write_h,
                                       ggml_bf16_t * bf16_dst);
    ggml_status  compute_multi(ggml_cgraph * g, const ggml_tensor * x0, const ggml_tensor * inp_pos,
                               ggml_tensor * logits, int T);
    void         slot_zero(const std::vector<int> & slots);
    void         slot_copy_state(int slot, bool to_single);
    void         batch_decode_chunk(int n, const int * slots, const int64_t * cells,
                                    const float * xf, size_t xf_nb1, const int32_t * p4, float * h_out, bool write_h);
    void         mixed_step_chunk(mstep_t & ms, const std::vector<mstep_req> & reqs,
                                  const float * xf, size_t xf_nb1, const int32_t * p4, const std::vector<int> & out_rows,
                                  float * h_out);

    AX_ENGINE_IO_BUFFER_T kv_io(int block, size_t bytes) const;
};

void qwen38_27b::init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node, int L_, int H_) {
    L = L_;
    H = H_;
    GGML_ASSERT(L % 4 == 0);
    ord.assign(L, 0);
    ng = 0;
    na = 0;
    for (int il = 0; il < L; ++il) {
        const bool g = t.count("blk." + std::to_string(il) + ".ssm_a") > 0;
        if (g != (il % 4 != 3)) {
            GGML_ABORT("axera qwen38_27b: layer %d is not the 3 delta-net + 1 attention pattern\n", il);
        }
        ord[il] = g ? ng++ : na++;
    }
    const kernel & dk = man.get("decode.group");
    const kernel & pk = man.get("prefill");
    G                 = 0;
    for (const auto & d : dk.desc->out) {
        if (d.name.rfind("st", 0) == 0 || d.name.rfind("kv", 0) == 0) {
            G = std::max(G, atoi(d.name.c_str() + 2) + 1);
        }
    }
    GGML_ASSERT(G % 4 == 0 && L % G == 0);
    // the pools: sizes from the prefill kernel's (all layers), checked against the decode group's (one layer)
    auto in_of = [&](const kernel & k, const std::string & n) -> const io_desc & { return gdn_io(k, n, "qwen38_27b"); };
    // A split prefill kernel binds one KV pool per block (b3_kv<block>): every
    // block's K+V is then one IO, below the runtime's 2 GiB IO limit, and a
    // single call can run the whole model.
    auto split_kv_index = [](const std::string & n) -> int {
        if (n.rfind("b3_kv", 0) != 0 || n.size() <= 5) {
            return -1;
        }
        for (size_t i = 5; i < n.size(); ++i) {
            if (!isdigit((unsigned char) n[i])) {
                return -1;
            }
        }
        return atoi(n.c_str() + 5);
    };
    bool split_kv = false;
    for (const auto & d : pk.desc->in) {
        split_kv = split_kv || split_kv_index(d.name) >= 0;
    }
    const io_desc & pkv = in_of(pk, split_kv ? "b3_kv0" : "b3_kv"), &pst = in_of(pk, "b0_attn_state_in");
    const io_desc & pcq = in_of(pk, "b0_attn_q_conv_state_in"), &pcv = in_of(pk, "b0_attn_v_conv_state_in");
    const io_desc * pkvs = nullptr;  // an int8 cache: its scales
    for (const auto & d : pk.desc->in) {
        if (d.name == "b3_attn_kv_scale") {
            pkvs = &d;
        }
    }
    const int png = (int) pst.shape[0];  // GDN layers the prefill banks cover (3 per block)
    const int pna = split_kv ? png / 3 : (int) pkv.shape[0];  // the prefill kernel's blocks per call
    GGML_ASSERT(pna > 0 && na % pna == 0 && png == 3 * pna && pcq.shape[0] == png && pcv.shape[0] == png);
    ncall = na / pna;
    const int kv_layers = split_kv ? 1 : pna;  // each b3_kv<block> IO is one layer, a b3_kv bank is pna layers
    kv_b  = pkv.bytes / kv_layers;
    kvs_b = pkvs ? pkvs->bytes / kv_layers : 0;
    st_b  = pst.bytes / png;
    cq_b  = pcq.bytes / png;
    cv_b  = pcv.bytes / png;
    GGML_ASSERT(in_of(dk, "kv3").bytes == kv_b && in_of(dk, "st0").bytes == st_b && in_of(dk, "cq0").bytes == cq_b &&
                in_of(dk, "ck0").bytes == cq_b && in_of(dk, "cv0").bytes == cv_b);
    NBLK = (int) pkv.shape[split_kv ? 0 : 1];
    GGML_ASSERT(NBLK >= 2);
    GGML_ASSERT(pkv.shape[split_kv ? 2 : 3] == PG && (int64_t) NBLK * PG == man.context);
    // Always reserve the final allocated page exclusively as kv_scratch_page outside [0, kv_pool_pages)
    // so dummy/padded KV scatter writes can never collide with a live user page (including at CTX=262144 and NP=1).
    if (split_kv || pna == 1) {
        kv_pages        = std::min(NBLK - 1, llm_kv_pages(NBLK, PG, true));
        // Unified multi-slot KV allocates cells at 1-token granularity, so up to (n_seq_max - 1) extra
        // partial pages can be active simultaneously; +1 dedicated scratch page isolates padded/dummy KV writes.
        const int slack = axera_n_seq_max() > 1 ? (int) axera_n_seq_max() - 1 : 0;
        kv_pool_pages   = std::min(NBLK - 1, kv_pages + slack);
        kv_alloc_pages  = kv_pool_pages + 1;
        kv_scratch_page = kv_alloc_pages - 1;
        GGML_ASSERT(kv_pool_pages >= 1 && kv_pool_pages < kv_alloc_pages && kv_alloc_pages <= NBLK);
        GGML_ASSERT(kv_scratch_page == kv_pool_pages);
    } else {
        // Multi-layer bank requires fixed NBLK stride in its IO; keep page NBLK - 1 reserved as scratch.
        kv_pages        = NBLK - 1;
        kv_pool_pages   = NBLK - 1;
        kv_alloc_pages  = NBLK;
        kv_scratch_page = NBLK - 1;
    }
    kv_cells            = (int64_t) kv_pages * PG;
    kv_alloc            = kv_b / NBLK * kv_alloc_pages;
    kvs_alloc           = kvs_b / NBLK * kv_alloc_pages;
    if (kv_pages < NBLK) {
        GGML_LOG_INFO("axera qwen38_27b: the KV pools hold %d (+%d pool/scratch) of the kernels' %d pages (%lld cells)\n",
                      kv_pages, kv_alloc_pages - kv_pages, NBLK, (long long) kv_cells);
    }
    const int npool = split_kv || pna == 1 ? na : ncall;  // one pool per attention layer, or one per prefill call
    alloc_pools(npool, split_kv ? 1 : pna, ng);  // (a split pool is one block's)
    if (split_kv && npool == na && kv_alloc > 0) {
        // Pack all na per-block KV pools into one contiguous CMM slab so single-launch dyn kernels
        // (`verify_*_dyn`, `decode.batch`) address `kv_all` with `kv_layer_stride = kv_alloc_pages` at zero extra CMM.
        KVC.clear();
        KV_ALL = axera_cmm_alloc((size_t) na * kv_alloc);
        memset(KV_ALL->vir, 0, KV_ALL->size);
        KV_ALL->flush();
        KVC.resize((size_t) na);
        for (int bi = 0; bi < na; ++bi) {
            KVC[(size_t) bi] = axera_cmm_view(KV_ALL.get(), (size_t) bi * kv_alloc, kv_alloc);
        }
    }
    for (const auto & d : dk.desc->out) {  // the decode kernels' cache IO matches the prefill's (kv<j>, kvs<j>)
        if (d.name.rfind("kvs", 0) == 0) {
            GGML_ASSERT(kvs_b && d.bytes == kvs_b);
        } else if (d.name.rfind("kv", 0) == 0) {
            GGML_ASSERT(d.bytes == kv_b);
        }
    }

    alloc_decode_io(dk, man.context);
    auto pool_io = [&](const std::string & n, int il) { return gdn_state::pool_io(n, il); };
    // the prefill kernel's weight banks [blocks, ..] from the GGUF (first: decode and verification calls may read
    // their row-split weights from them, inputs k_<bank>: the 4 blocks of the call's 16 layers)
    const rope rp(rope_node, names.find("inp_pos"), 1);
    banks.clear();
    {
        axera_timer tb("init: prefill banks");
        static const std::set<std::string> pools = { "x", "position_ids", "indptr", "indices", "last_page_len", "cache_location",
                                                     "valid_tokens", "b3_kv", "b3_attn_kv_scale", "b0_attn_state_in", "b0_attn_q_conv_state_in",
                                                     "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in" };
        std::vector<io_desc> bank_descs;
        bank_descs.reserve(pk.desc->in.size());
        for (const auto & d : pk.desc->in) {
            if (!pools.count(d.name) && split_kv_index(d.name) < 0) {
                // the weights of all L / 4 blocks (a call's slice of them bound below); the cos / sin tables are the
                // same for every block: the kernel's blocks of them, bound whole to every call
                const bool cs = d.name.size() > 4 && (d.name.compare(d.name.size() - 4, 4, "_cos") == 0 ||
                                                      d.name.compare(d.name.size() - 4, 4, "_sin") == 0);
                io_desc dd = d;
                if (!cs && ncall > 1) {
                    dd.shape[0] *= ncall;
                    dd.bytes *= ncall;
                }
                bank_descs.push_back(std::move(dd));
            }
        }
        gdn_prefill_banks({ "qwen38_27b", L, ROT, KH, VH, false }, t, bank_descs, rp, banks);
        axera_bank_sum("qwen38_27b", banks);
    }
    bind_decode("qwen38_27b", man, prm, t, L, H, ng, ord, pool_io);

    // prefill: the weight banks (above), the pools, one page's inputs; three row variants share the banks and pools
    alloc_page_inputs(pk);
    auto bind_prefill = [&](int idx, const char * role) {
        if (!man.has(role)) {
            return;
        }
        gdn_page_set &     p = pfs[idx];
        const kernel &    k = man.get(role);
        const int         rows = (int) (k.in_bytes("x") / (H * sizeof(ggml_bf16_t)));
        GGML_ASSERT(rows >= 2 && rows <= PG);
        p.k                 = &k;
        p.rows              = rows;
        p.X                 = axera_cmm_alloc((size_t) rows * H * sizeof(ggml_bf16_t));
        p.OUT[0]            = axera_cmm_alloc((size_t) rows * H * sizeof(ggml_bf16_t));
        p.OUT[1]            = axera_cmm_alloc((size_t) rows * H * sizeof(ggml_bf16_t));
        p.POS               = axera_cmm_alloc(k.in_bytes("position_ids"));
        GGML_ASSERT(k.in_bytes("x") == p.X->size && k.in_bytes("position_ids") == 3 * (size_t) rows * sizeof(int32_t));
        GGML_ASSERT(k.desc->out.size() == 1 && k.desc->out[0].name == "output" && k.desc->out[0].bytes == p.OUT[0]->size);
        const io_desc & kv = in_of(k, split_kv ? "b3_kv0" : "b3_kv");
        const io_desc & st = in_of(k, "b0_attn_state_in");
        const int       pna_k = split_kv ? (int) st.shape[0] / 3 : (int) kv.shape[0];
        GGML_ASSERT(pna_k == pna && na % pna_k == 0);
        const int nc = na / pna_k;
        GGML_ASSERT(kv.bytes == kv_b && st.bytes == pst.bytes);
        p.calls.assign(nc, {});
        for (int c_i = 0; c_i < nc; ++c_i) {  // call c_i: blocks c_i * pna .. of the banks, its layers of the pools
            call & c = p.calls[c_i];
            c.k      = &k;
            for (const auto & d : k.desc->in) {
                const std::string & n = d.name;
                const int           ki = split_kv_index(n);
                const axera_cmm *   b = n == "x" ? (c_i == 0 ? &p.X : &p.OUT[(c_i - 1) & 1]) : n == "position_ids" ? &p.POS :
                                        n == "indptr" ? &INDPTR : n == "indices" ? &INDICES : n == "last_page_len" ? &LASTLEN :
                                        n == "cache_location" ? &CLOC : n == "valid_tokens" ? &VALID : nullptr;
                size_t off = 0;
                if (!b && (n == "b3_kv" || ki >= 0)) {
                    b = &KVC[ki >= 0 ? c_i * pna + ki : c_i];
                } else if (!b && n == "b3_attn_kv_scale") {
                    b = &KVSC[c_i];
                } else if (!b) {
                    b = n == "b0_attn_state_in" ? &ST : n == "b0_attn_q_conv_state_in" ? &CQ :
                        n == "b0_attn_k_conv_state_in" ? &CK : n == "b0_attn_v_conv_state_in" ? &CV : nullptr;
                    if (b) {
                        off = (size_t) c_i * d.bytes;  // (the pools: the prefill order of the layers, kind by kind)
                    } else {
                        b   = &banks.at(n);
                        off = (*b)->size >= (size_t) nc * d.bytes ? (size_t) c_i * d.bytes : 0;  // (cos / sin: whole)
                    }
                }
                const bool kvio = n == "b3_kv" || ki >= 0;
                GGML_ASSERT((*b)->size >= off + (kvio ? kv_alloc : n == "b3_attn_kv_scale" ? kvs_alloc : d.bytes));
                c.in.push_back(axera_io(b->get(), (char *) (*b)->vir + off, d.bytes));
            }
            c.out.push_back(axera_io(p.OUT[c_i & 1], k.desc->out[0].bytes));
        }
    };
    // the manifests carry the 256-row prefill and any tail variants (128 / 96 / 80 / 64 rows); the rows are the
    // kernel's x input, not a naming convention, and a missing role is simply not a candidate
    bind_prefill(0, "prefill");
    bind_prefill(1, "prefill128");
    bind_prefill(2, "prefill96");
    bind_prefill(3, "prefill80");
    bind_prefill(4, "prefill64");

    std::vector<const std::vector<AX_ENGINE_IO_BUFFER_T> *> live;
    for (auto & c : dec) {
        live.push_back(&c.in);
    }
    prm.release(live);
    ver_rows = man.has("decode.verify")
                   ? (int) (man.get("decode.verify").in_bytes("x") / (H * sizeof(ggml_bf16_t)))
                   : 0;
    // The 27B verify kernel materializes one 4-row snapshot per call; chaining several calls for a 5..32-row tail
    // changes the numerics (and the kernel count) of a path that used to be one prefill page, which flips greedy
    // continuations in long degraded chats. Keep the pre-migration path selection by default; the environment
    // variable still opts into a longer chain.
    seq_config cfg = seq_config_env(1, env_int("GGML_AXERA_VERIFY_CHAIN", ver_rows));
    seq = std::make_unique<seqstate>(*this, cfg);
    const bool has_s16_bdec = axera_n_seq_max() > 8 && man.has("decode.batch16");
    if ((has_s16_bdec || man.has("decode.batch")) && axera_n_seq_max() > 1) {
        init_multislot();
    }
    const bool has_s8_df  = man.has("decode.verify.dflash") && man.has("mixed.step.t128.dflash");
    const bool has_s16_df = has_s16_bdec && man.has("mixed.step.t128.dflash.s16") &&
                            (man.has("decode.verify.dflash16x4") || man.has("decode.verify.dflash16x8"));
    if (has_s8_df || has_s16_df) {
        dflash_bridge_register_target(true);
    }
    size_t bb = 0;
    for (const auto & [n, b] : banks) {
        bb += b->size;
    }
    const size_t st_total = ST ? (ST->size + CQ->size + CK->size + CV->size)
                               : (SLOT_ST[0]->size + SLOT_ST[1]->size + SLOT_ST[2]->size + SLOT_ST[3]->size);
    GGML_LOG_INFO("axera qwen38_27b: %d layers (%d per decode call), prefill banks %.1f GiB, state %.2f GiB, %lld cells\n",
                  L, G, bb / 1073741824.0, ((kv_b + kvs_b) * na + st_total) / 1073741824.0,
                  (long long) man.context);
}


seq_caps qwen38_27b::seq_get_caps() const {
    seq_caps c;
    c.page            = PG;
    c.width           = H;
    c.image_bytes     = state_image_b;
    c.cells           = kv_cells;
    c.verify_rows     = ver_rows;
    // The verify kernel updates its entry state in place, so a fully rejected batch has no saved entry image to keep
    // zero rows from. Rewind to the page's restart point instead (one image load, correctness over the rare case).
    c.verify_min_keep = ver_rows > 0 ? 1 : 0;
    c.decode_at_zero  = true;  // the decode group runs cell 0 (the old path did, after a zeroed state)
    return c;
}

// src == nullptr: the zero state of a new sequence (and of the dummy warm-up batch's cleanup).
bool qwen38_27b::seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) {
    state_home();  // the prefill kernels read the pools
    const ggml_bf16_t * xb = (const ggml_bf16_t *) x;
    if (!xb) {
        GGML_ASSERT(batch0 == 0);
        src_rows.resize((size_t) n * H);
        seq_rows(0, n, (uint16_t *) src_rows.data());
        xb = src_rows.data();
    }
    prefill(c0, n, xb, p4, h_buf, batch0, snap);
    return true;
}

bool qwen38_27b::seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) {
    GGML_ASSERT(batch_row == 0);
    (void) p4;  // the row's M-RoPE positions come from the graph's rope view (batch_rope)
    decode(c, x, out_h);
    return true;
}

void qwen38_27b::seq_rows(int batch_row0, int n, uint16_t * dst) {
    rows(batch_row0, n, dst);
}

bool qwen38_27b::seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) {
    (void) p4;  // the rows' M-RoPE positions come from the graph's rope view (batch_rope)
    return verify_rows(c, n, x, batch_row0, man.context);
}

// llama.cpp's sequence state (prompt cache / context checkpoint): core/kv_state's blob of the KV pages before the
// current cell, core/seqstate's restart points (the recurrent state) and, its tail, the MTP cache (gdn_mtp)
kv_state_format qwen38_27b::state_format() const {
    kv_state_format f;
    f.magic   = "AXW27S2";
    f.version = 4;
    f.pages   = kv_pages;
    f.pg      = PG;
    f.cells   = kv_cells;
    return f;
}

cmm_kv_pools qwen38_27b::state_pools() const {
    cmm_kv_pools p;
    const int pna = kv_alloc ? (int) (KVC[0]->size / kv_alloc) : 0;
    p.add(KVC, pna, kv_alloc, kv_b / NBLK);
    p.add(KVSC, pna, kvs_alloc, kvs_b / NBLK);  // the int8 caches' scales
    return p;
}

int qwen38_27b::packed_max_slots_8() const {
    if (ver16x8.is_packed) {
        return ver16x8.packed_max_slots;
    }
    if (ver16x4.is_packed) {
        return ver16x4.packed_max_slots;
    }
    if (ver8.is_packed) {
        return ver8.packed_max_slots;
    }
    if (ver8x4.is_packed) {
        return ver8x4.packed_max_slots;
    }
    if (ver4.is_packed) {
        return ver4.packed_max_slots;
    }
    if (ver2.is_packed) {
        return ver2.packed_max_slots;
    }
    return 0;
}

int qwen38_27b::packed_base_delta_t() const {
    if (ver16x8.is_packed && ver16x8.delta_t > 0) {
        return ver16x8.delta_t;
    }
    if (ver16x4.is_packed && ver16x4.delta_t > 0) {
        return ver16x4.delta_t;
    }
    if (ver8.is_packed && ver8.delta_t > 0) {
        return ver8.delta_t;
    }
    if (ver4.is_packed && ver4.delta_t > 0) {
        return ver4.delta_t;
    }
    if (ver2.is_packed && ver2.delta_t > 0) {
        return ver2.delta_t;
    }
    if (ver8x4.is_packed && ver8x4.delta_t > 0) {
        return ver8x4.delta_t;
    }
    return df_ver_rows;
}

int qwen38_27b::packed_base_snap_t() const {
    if (ver16x8.is_packed && ver16x8.snap_t > 0) {
        return ver16x8.snap_t;
    }
    if (ver16x4.is_packed && ver16x4.snap_t > 0) {
        return ver16x4.snap_t;
    }
    if (ver8.is_packed && ver8.snap_t > 0) {
        return ver8.snap_t;
    }
    if (ver4.is_packed && ver4.snap_t > 0) {
        return ver4.snap_t;
    }
    if (ver2.is_packed && ver2.snap_t > 0) {
        return ver2.snap_t;
    }
    if (ver8x4.is_packed && ver8x4.snap_t > 0) {
        return ver8x4.snap_t;
    }
    return df_ver_rows + 2;
}

size_t qwen38_27b::packed_delta_bank_bytes(int k, int dt) const {
    const int pmax = packed_max_slots_8();
    const axera_cmm * pd[3] = { &PACKED8_DELTA_U, &PACKED8_DELTA_K, &PACKED8_DELTA_G };
    if (pmax <= 0 || k < 0 || k >= 3 || !(*pd[k])) {
        return 0;
    }
    const size_t base_db = (*pd[k])->size / (size_t) (2 * pmax);
    const int    base_dt = packed_base_delta_t();
    const int    eff_dt  = dt > 0 ? dt : base_dt;
    return (base_dt > 0 && eff_dt != base_dt) ? (base_db * (size_t) eff_dt / (size_t) base_dt) : base_db;
}

size_t qwen38_27b::packed_snap_slot_bytes(int k, int st) const {
    const int pmax = packed_max_slots_8();
    if (pmax <= 0 || k < 0 || k >= 3 || !PACKED8_SNAP[k]) {
        return 0;
    }
    const size_t base_sb = PACKED8_SNAP[k]->size / (size_t) pmax;
    const int    base_st = packed_base_snap_t();
    const int    eff_st  = st > 0 ? st : base_st;
    return (base_st > 0 && eff_st != base_st) ? (base_sb * (size_t) eff_st / (size_t) base_st) : base_sb;
}

void qwen38_27b::slot_spill_packed_to_unpacked(int slot) {
    auto & sv = slot_ver[(size_t) slot];
    if (sv.ver_c0 < 0 || !sv.ver_packed) {
        return;
    }
    GGML_ASSERT(ver1.c.k != nullptr);
    ensure_slot_ver(slot);
    const axera_cmm * pd[3]   = { &PACKED8_DELTA_U, &PACKED8_DELTA_K, &PACKED8_DELTA_G };
    const size_t      bi      = (size_t) (2 * slot + sv.dset);
    const int         src_dt  = sv.ver_delta_t > 0 ? sv.ver_delta_t : packed_base_delta_t();
    const int         dst_dt  = ver1.delta_t > 0 ? ver1.delta_t : df_ver_rows;
    const int         src_st  = sv.ver_snap_t > 0 ? sv.ver_snap_t : packed_base_snap_t();
    const int         dst_st  = ver1.snap_t > 0 ? ver1.snap_t : (ver1.snap_contig ? df_ver_rows + 2 : df_ver_rows);
    for (int k = 0; k < 3; ++k) {
        const size_t src_bank_b = packed_delta_bank_bytes(k, src_dt);
        const size_t dst_bank_b = sv.delta[sv.dset][k]->size;
        char *       sbase      = (char *) (*pd[k])->vir + bi * src_bank_b;
        char *       dbase      = (char *) sv.delta[sv.dset][k]->vir;
        (*pd[k])->invalidate(sbase, src_bank_b);
        if (src_dt == dst_dt && src_bank_b == dst_bank_b) {
            memcpy(dbase, sbase, dst_bank_b);
        } else {
            const size_t src_lb = src_bank_b / (size_t) ng;
            const size_t dst_lb = dst_bank_b / (size_t) ng;
            const size_t copy_b = std::min(src_lb, dst_lb);
            memset(dbase, 0, dst_bank_b);
            for (int l = 0; l < ng; ++l) {
                memcpy(dbase + (size_t) l * dst_lb, sbase + (size_t) l * src_lb, copy_b);
            }
        }
        sv.delta[sv.dset][k]->flush();
    }
    for (int k = 0; k < 3; ++k) {
        const size_t src_slot_b = packed_snap_slot_bytes(k, src_st);
        const size_t dst_slot_b = sv.snap[k]->size;
        char *       sbase      = (char *) PACKED8_SNAP[k]->vir + (size_t) slot * src_slot_b;
        char *       dbase      = (char *) sv.snap[k]->vir;
        PACKED8_SNAP[k]->invalidate(sbase, src_slot_b);
        if (src_st == dst_st && src_slot_b == dst_slot_b) {
            memcpy(dbase, sbase, dst_slot_b);
        } else {
            const size_t src_lb = src_slot_b / (size_t) ng;
            const size_t dst_lb = dst_slot_b / (size_t) ng;
            const size_t copy_b = std::min(src_lb, dst_lb);
            memset(dbase, 0, dst_slot_b);
            for (int l = 0; l < ng; ++l) {
                memcpy(dbase + (size_t) l * dst_lb, sbase + (size_t) l * src_lb, copy_b);
            }
        }
        sv.snap[k]->flush();
    }
    sv.ver_packed  = false;
    sv.ver_delta_t = dst_dt;
    sv.ver_snap_t  = dst_st;
    sv.snap_contig = ver1.snap_contig;
}

bool qwen38_27b::slot_active_ver_slices(int slot, ver_cmm_slice dl[3], ver_cmm_slice sn[3]) const {
    const auto & sv = slot_ver[(size_t) slot];
    if (sv.ver_c0 < 0 || sv.ver_n <= 0) {
        return false;
    }
    if (sv.ver_packed) {
        const int pmax = packed_max_slots_8();
        if (pmax <= 0 || slot < 0 || slot >= pmax) {
            return false;
        }
        const axera_cmm * pd[3] = { &PACKED8_DELTA_U, &PACKED8_DELTA_K, &PACKED8_DELTA_G };
        const size_t      bi    = (size_t) (2 * slot + sv.dset);
        for (int k = 0; k < 3; ++k) {
            if (!(*pd[k]) || !PACKED8_SNAP[k]) {
                return false;
            }
            const size_t db = packed_delta_bank_bytes(k, sv.ver_delta_t);
            const size_t sb = packed_snap_slot_bytes(k, sv.ver_snap_t);
            dl[k] = { pd[k], bi * db, db };
            sn[k] = { &PACKED8_SNAP[k], (size_t) slot * sb, sb };
        }
        return true;
    }
    for (int k = 0; k < 3; ++k) {
        if (!sv.delta[sv.dset][k] || !sv.snap[k]) {
            return false;
        }
        dl[k] = { &sv.delta[sv.dset][k], 0, sv.delta[sv.dset][k]->size };
        sn[k] = { &sv.snap[k], 0, sv.snap[k]->size };
    }
    return true;
}

bool qwen38_27b::slot_state_validate_header(const q27_slot_state_header & h, bool partial, size_t size_bytes,
                                            size_t & need_bytes) const {
    const bool   h_partial = (h.flags & Q27_SLOT_FLAG_PARTIAL) != 0;
    const bool   h_has_ver = (h.flags & Q27_SLOT_FLAG_HAS_VER) != 0;
    const size_t kv_pg_b   = kv_b / (size_t) NBLK;
    const bool   kv_ok     = partial ? (h.nkv_pages == 0 && h.kv_n == 0)
                                     : (h.kv_n == (uint64_t) na * (uint64_t) h.nkv_pages * (uint64_t) kv_pg_b);
    if (memcmp(h.magic, Q27_SLOT_MAGIC, Q27_SLOT_MAGIC_LEN) != 0 || h.version != Q27_SLOT_VERSION ||
        h_partial != partial || h.n_attn != (uint32_t) na || h.kv_page_b != (uint32_t) kv_pg_b ||
        h.slot_cell < 0 || h.slot_cell > kv_cells || !kv_ok) {
        return false;
    }
    need_bytes = sizeof(h) + (size_t) h.kv_n;
    for (int k = 0; k < 4; ++k) {
        const size_t expect_b = (size_t) ng * part(k);
        if (h.st_bytes[k] != expect_b) {
            return false;
        }
        need_bytes += expect_b;
    }
    if (h_has_ver) {
        if (h.ver_n <= 0 || h.ver_c0 < 0 || h.ver_t0 < 0 ||
            h.ver_stride <= 0 || h.ver_n > h.ver_stride ||
            h.ver_c0 + h.ver_n > kv_cells) {
            return false;
        }
        for (int k = 0; k < 3; ++k) {
            need_bytes += (size_t) h.delta_bytes[k] + (size_t) h.snap_bytes[k];
        }
    }
    return size_bytes >= need_bytes;
}

bool qwen38_27b::slot_state_prepare_ver(int slot, const q27_slot_state_header & h, ver_cmm_mut_slice dl[3],
                                        ver_cmm_mut_slice sn[3]) {
    auto &     sv         = slot_ver[(size_t) slot];
    const bool ver_packed = (h.flags & Q27_SLOT_FLAG_VER_PACKED) != 0;
    if (ver_packed) {
        const int pmax = packed_max_slots_8();
        if (pmax <= 0 || slot < 0 || slot >= pmax) {
            return false;
        }
        axera_cmm *  pd[3] = { &PACKED8_DELTA_U, &PACKED8_DELTA_K, &PACKED8_DELTA_G };
        const size_t bi    = (size_t) (2 * slot);  // restore into dset = 0
        int          dt    = packed_base_delta_t();
        int          st    = packed_base_snap_t();
        if (ver8x4.is_packed && ver8x4.delta_t > 0 &&
            packed_delta_bank_bytes(0, ver8x4.delta_t) == (size_t) h.delta_bytes[0] &&
            packed_snap_slot_bytes(0, ver8x4.snap_t) == (size_t) h.snap_bytes[0]) {
            dt = ver8x4.delta_t;
            st = ver8x4.snap_t;
        }
        for (int k = 0; k < 3; ++k) {
            if (!(*pd[k]) || !PACKED8_SNAP[k]) {
                return false;
            }
            const size_t db = packed_delta_bank_bytes(k, dt);
            const size_t sb = packed_snap_slot_bytes(k, st);
            dl[k] = { pd[k], bi * db, db };
            sn[k] = { &PACKED8_SNAP[k], (size_t) slot * sb, sb };
        }
    } else {
        if (!ver1.c.k) {
            return false;
        }
        ensure_slot_ver(slot);
        for (int k = 0; k < 3; ++k) {
            dl[k] = { &sv.delta[0][k], 0, sv.delta[0][k] ? sv.delta[0][k]->size : 0 };
            sn[k] = { &sv.snap[k], 0, sv.snap[k] ? sv.snap[k]->size : 0 };
        }
    }
    for (int k = 0; k < 3; ++k) {
        const bool ok_delta = dl[k].buf && *dl[k].buf && dl[k].bytes == (size_t) h.delta_bytes[k];
        const bool ok_snap  = sn[k].buf && *sn[k].buf && sn[k].bytes == (size_t) h.snap_bytes[k];
        if (!ok_delta || !ok_snap) {
            return false;
        }
    }
    return true;
}

size_t qwen38_27b::slot_state_size(int slot, uint32_t flags) const {
    if (slot < 0 || slot >= (int) slot_cell.size() || slot_cell[(size_t) slot] < 0 || !SLOT_ST[0]) {
        return 0;
    }
    const bool    partial = (flags & state_flags_partial_only) != 0;
    const auto &  sv      = slot_ver[(size_t) slot];
    ver_cmm_slice dl[3], sn[3];
    const bool    has_ver = slot_active_ver_slices(slot, dl, sn);
    if (sv.ver_c0 >= 0 && sv.ver_n > 0 && !has_ver) {
        return 0;
    }
    size_t total = sizeof(q27_slot_state_header);
    for (int k = 0; k < 4; ++k) {
        total += (size_t) ng * part(k);
    }
    if (has_ver) {
        for (int k = 0; k < 3; ++k) {
            total += dl[k].bytes + sn[k].bytes;
        }
    }
    if (!partial) {
        const int64_t end_cell = has_ver ? std::max<int64_t>(slot_cell[(size_t) slot], sv.ver_c0 + sv.ver_n)
                                         : slot_cell[(size_t) slot];
        const size_t  nkv      = std::min<size_t>(slot_pages[(size_t) slot].size(), (size_t) ((end_cell + PG - 1) / PG));
        total += (size_t) na * nkv * (kv_b / (size_t) NBLK);
    }
    return total;
}

size_t qwen38_27b::slot_state_write(int slot, void * dst, size_t /*size*/, uint32_t flags) {
    const bool    partial  = (flags & state_flags_partial_only) != 0;
    const auto &  sv       = slot_ver[(size_t) slot];
    ver_cmm_slice dl[3], sn[3];
    const bool    has_ver  = slot_active_ver_slices(slot, dl, sn);
    const int64_t end_cell = has_ver ? std::max<int64_t>(slot_cell[(size_t) slot], sv.ver_c0 + sv.ver_n)
                                     : slot_cell[(size_t) slot];
    const size_t  used_pg  = (size_t) ((end_cell + PG - 1) / PG);
    const uint32_t nkv     = partial ? 0u : (uint32_t) std::min<size_t>(slot_pages[(size_t) slot].size(), used_pg);
    const size_t  kv_pg_b  = kv_b / (size_t) NBLK;

    q27_slot_state_header h{};
    memcpy(h.magic, Q27_SLOT_MAGIC, sizeof(h.magic));
    h.version     = Q27_SLOT_VERSION;
    h.flags       = (partial ? Q27_SLOT_FLAG_PARTIAL : 0u) | (has_ver ? Q27_SLOT_FLAG_HAS_VER : 0u) |
                    (sv.snap_contig ? Q27_SLOT_FLAG_SNAP_CONTIG : 0u) |
                    (has_ver && sv.ver_packed ? Q27_SLOT_FLAG_VER_PACKED : 0u);
    h.n_attn      = (uint32_t) na;
    h.kv_page_b   = (uint32_t) kv_pg_b;
    h.nkv_pages   = nkv;
    h.ver_n       = has_ver ? sv.ver_n : 0;
    h.slot_cell   = slot_cell[(size_t) slot];
    h.slot_last_t = slot_last_t[(size_t) slot];
    h.ver_t0      = has_ver ? sv.ver_t0 : -1;
    h.ver_c0      = has_ver ? sv.ver_c0 : -1;
    h.ver_stride  = has_ver ? sv.ver_stride : 0;
    for (int k = 0; k < 4; ++k) {
        h.st_bytes[k] = (uint64_t) ng * (uint64_t) part(k);
    }
    if (has_ver) {
        for (int k = 0; k < 3; ++k) {
            h.delta_bytes[k] = dl[k].bytes;
            h.snap_bytes[k]  = sn[k].bytes;
        }
    }
    h.kv_n = (uint64_t) na * (uint64_t) nkv * (uint64_t) kv_pg_b;

    char * p = (char *) dst;
    auto write_cmm_par = [&](const axera_cmm & c, size_t off, size_t n_bytes, int n_chunks) {
        char * src_base = (char *) c->vir + off;
        char * dst_base = p;
        if (n_chunks > 1 && n_bytes >= (size_t) n_chunks * 4096 && n_bytes % (size_t) n_chunks == 0) {
            const size_t chunk_b = n_bytes / (size_t) n_chunks;
            axera_host_pool().run(n_chunks, [&](int64_t idx) {
                char * sp_i = src_base + (size_t) idx * chunk_b;
                c->invalidate(sp_i, chunk_b);
                memcpy(dst_base + (size_t) idx * chunk_b, sp_i, chunk_b);
            });
        } else {
            c->invalidate(src_base, n_bytes);
            memcpy(dst_base, src_base, n_bytes);
        }
        p += n_bytes;
    };
    memcpy(p, &h, sizeof(h));
    p += sizeof(h);
    for (int k = 0; k < 4; ++k) {
        write_cmm_par(SLOT_ST[k], (size_t) slot * (size_t) h.st_bytes[k], (size_t) h.st_bytes[k], k == 0 ? ng : 1);
    }
    if (has_ver) {
        for (int k = 0; k < 3; ++k) {
            write_cmm_par(*dl[k].buf, dl[k].offset, dl[k].bytes, ng);
        }
        for (int k = 0; k < 3; ++k) {
            write_cmm_par(*sn[k].buf, sn[k].offset, sn[k].bytes, ng);
        }
    }
    const auto & sp = slot_pages[(size_t) slot];
    if (nkv > 0) {
        const size_t layer_kv_b = (size_t) nkv * kv_pg_b;
        char *       kv_dst_0   = p;
        axera_host_pool().run(na, [&](int64_t j) {
            const axera_cmm & c = KVC[(size_t) j];
            char *            d = kv_dst_0 + (size_t) j * layer_kv_b;
            for (uint32_t pg = 0; pg < nkv; ++pg) {
                const size_t phys = (size_t) sp[pg];
                char *       src  = (char *) c->vir + phys * kv_pg_b;
                c->invalidate(src, kv_pg_b);
                memcpy(d + (size_t) pg * kv_pg_b, src, kv_pg_b);
            }
        });
        p += (size_t) na * layer_kv_b;
    }
    return (size_t) (p - (char *) dst);
}

size_t qwen38_27b::slot_state_read(int slot, const void * src, size_t size_bytes, uint32_t flags) {
    if (slot < 0 || slot >= (int) slot_cell.size() || !SLOT_ST[0] || size_bytes < sizeof(q27_slot_state_header)) {
        return 0;
    }
    const bool partial = (flags & state_flags_partial_only) != 0;
    q27_slot_state_header h{};
    memcpy(&h, src, sizeof(h));
    size_t need_bytes = 0;
    if (!slot_state_validate_header(h, partial, size_bytes, need_bytes)) {
        return 0;
    }
    const bool        h_has_ver = (h.flags & Q27_SLOT_FLAG_HAS_VER) != 0;
    ver_cmm_mut_slice dl[3], sn[3];
    if (h_has_ver && !slot_state_prepare_ver(slot, h, dl, sn)) {
        return 0;
    }
    const int64_t end_cell   = h_has_ver ? std::max<int64_t>(h.slot_cell, h.ver_c0 + h.ver_n) : h.slot_cell;
    const int     need_pages = std::max<int>((int) h.nkv_pages, (int) ((end_cell + PG - 1) / PG));
    auto &        sp         = slot_pages[(size_t) slot];
    if (partial) {
        if ((int) sp.size() < need_pages) {
            return 0;
        }
        while ((int) sp.size() > need_pages) {
            const int32_t phys = sp.back();
            sp.pop_back();
            if (phys >= 0 && phys < (int32_t) page_owner.size() && page_owner[(size_t) phys] == (int8_t) slot) {
                page_owner[(size_t) phys] = -1;
            }
        }
    } else {
        // Verify page budget BEFORE freeing the slot so a failed restore never destroys a live slot's state.
        int avail_pages = 0;
        for (int8_t owner : page_owner) {
            if (owner == -1 || owner == (int8_t) slot) {
                ++avail_pages;
            }
        }
        if (avail_pages < need_pages) {
            return 0;
        }
        slot_free_pages(slot);
        if (need_pages > 0 && !slot_ensure_pages(slot, need_pages)) {
            return 0;
        }
    }

    const char * p = (const char *) src + sizeof(h);
    auto read_cmm_par = [&](axera_cmm & c, size_t off, size_t n_bytes, int n_chunks) {
        char *       dst_base = (char *) c->vir + off;
        const char * src_base = p;
        if (n_chunks > 1 && n_bytes >= (size_t) n_chunks * 4096 && n_bytes % (size_t) n_chunks == 0) {
            const size_t chunk_b = n_bytes / (size_t) n_chunks;
            axera_host_pool().run(n_chunks, [&](int64_t idx) {
                char * dp_i = dst_base + (size_t) idx * chunk_b;
                memcpy(dp_i, src_base + (size_t) idx * chunk_b, chunk_b);
                c->flush(dp_i, chunk_b);
            });
        } else {
            memcpy(dst_base, src_base, n_bytes);
            c->flush(dst_base, n_bytes);
        }
        p += n_bytes;
    };
    for (int k = 0; k < 4; ++k) {
        read_cmm_par(SLOT_ST[k], (size_t) slot * (size_t) h.st_bytes[k], (size_t) h.st_bytes[k], k == 0 ? ng : 1);
    }
    auto & sv = slot_ver[(size_t) slot];
    if (h_has_ver) {
        for (int k = 0; k < 3; ++k) {
            read_cmm_par(*dl[k].buf, dl[k].offset, dl[k].bytes, ng);
        }
        for (int k = 0; k < 3; ++k) {
            read_cmm_par(*sn[k].buf, sn[k].offset, sn[k].bytes, ng);
        }
        sv.dset        = 0;
        sv.ver_c0      = h.ver_c0;
        sv.ver_n       = h.ver_n;
        sv.ver_stride  = h.ver_stride;
        sv.ver_t0      = h.ver_t0;
        sv.snap_contig = (h.flags & Q27_SLOT_FLAG_SNAP_CONTIG) != 0;
        sv.ver_packed  = (h.flags & Q27_SLOT_FLAG_VER_PACKED) != 0;
        if (sv.ver_packed) {
            if (ver8x4.is_packed && ver8x4.delta_t > 0 &&
                packed_delta_bank_bytes(0, ver8x4.delta_t) == (size_t) h.delta_bytes[0] &&
                packed_snap_slot_bytes(0, ver8x4.snap_t) == (size_t) h.snap_bytes[0]) {
                sv.ver_delta_t = ver8x4.delta_t;
                sv.ver_snap_t  = ver8x4.snap_t;
            } else {
                sv.ver_delta_t = packed_base_delta_t();
                sv.ver_snap_t  = packed_base_snap_t();
            }
        } else {
            sv.ver_delta_t = ver1.delta_t > 0 ? ver1.delta_t : df_ver_rows;
            sv.ver_snap_t  = ver1.snap_t > 0 ? ver1.snap_t : (sv.snap_contig ? df_ver_rows + 2 : df_ver_rows);
        }
    } else {
        sv.ver_c0      = -1;
        sv.ver_n       = 0;
        sv.ver_stride  = 0;
        sv.ver_delta_t = 0;
        sv.ver_snap_t  = 0;
        sv.ver_t0      = -1;
        sv.snap_contig = false;
        sv.ver_packed  = false;
    }
    const size_t kv_pg_b = kv_b / (size_t) NBLK;
    if (!partial && h.nkv_pages > 0) {
        const size_t layer_kv_b = (size_t) h.nkv_pages * kv_pg_b;
        const char * kv_src_0   = p;
        axera_host_pool().run(na, [&](int64_t j) {
            axera_cmm &  c = KVC[(size_t) j];
            const char * s = kv_src_0 + (size_t) j * layer_kv_b;
            for (uint32_t pg = 0; pg < h.nkv_pages; ++pg) {
                const size_t phys = (size_t) sp[pg];
                char *       d    = (char *) c->vir + phys * kv_pg_b;
                memcpy(d, s + (size_t) pg * kv_pg_b, kv_pg_b);
                c->flush(d, kv_pg_b);
            }
        });
        p += (size_t) na * layer_kv_b;
    }
    slot_cell[(size_t) slot]   = h.slot_cell;
    slot_last_t[(size_t) slot] = h.slot_last_t;
    dflash_bridge_seq_rm(partial ? (h.slot_last_t >= 0 ? h.slot_last_t + 1 : (int32_t) h.slot_cell) : 0, slot);
    return need_bytes;
}

size_t qwen38_27b::state_seq_size(int32_t seq_id, uint32_t flags) const {
    if (SLOT_ST[0]) {
        const int slot = seq_id < 0 ? 0 : (int) seq_id;
        return slot_state_size(slot, flags);
    }
    return state_size(flags);
}

size_t qwen38_27b::state_seq_write(int32_t seq_id, void * dst, size_t size, uint32_t flags) {
    if (SLOT_ST[0]) {
        axera_timer  tw("state write");
        const int    slot  = seq_id < 0 ? 0 : (int) seq_id;
        const size_t total = slot_state_size(slot, flags);
        if (!total || size < total) {
            return 0;
        }
        return slot_state_write(slot, dst, size, flags);
    }
    return state_write(dst, size, flags);
}

size_t qwen38_27b::state_seq_read(int32_t seq_id, const void * src, size_t size, uint32_t flags) {
    if (SLOT_ST[0]) {
        axera_timer tr("state read");
        if (size >= sizeof(q27_slot_state_header) &&
            memcmp(src, Q27_SLOT_MAGIC, Q27_SLOT_MAGIC_LEN) == 0) {
            const int slot = seq_id < 0 ? 0 : (int) seq_id;
            return slot_state_read(slot, src, size, flags);
        }
        return 0;
    }
    return state_read(src, size, flags);
}

size_t qwen38_27b::state_size(uint32_t flags) const {
    mtp.wait();  // an asynchronous MTP catch-up extends the MTP cache: size and bytes must agree
    if (SLOT_ST[0]) {
        return slot_state_size(0, flags);
    }
    if (KVC.empty() || !ST || !seq) {
        return 0;
    }
    return kv_state_size(state_format(), state_pools(), *seq, flags & state_flags_partial_only, &mtp);
}

size_t qwen38_27b::state_write(void * dst, size_t size, uint32_t flags) {
    axera_timer tw("state write");
    mtp.wait();  // an asynchronous MTP catch-up extends the MTP cache
    if (SLOT_ST[0]) {
        const size_t total = slot_state_size(0, flags);
        return (!total || size < total) ? 0 : slot_state_write(0, dst, size, flags);
    }
    if (KVC.empty() || !ST || !seq) {
        return 0;
    }
    cmm_kv_pools p = state_pools();
    return kv_state_write(state_format(), p, *seq, dst, size, flags & state_flags_partial_only, &mtp);
}

size_t qwen38_27b::state_read(const void * src, size_t size, uint32_t flags) {
    axera_timer tr("state read");
    mtp.wait();
    if (SLOT_ST[0]) {
        if (size >= sizeof(q27_slot_state_header) &&
            memcmp(src, Q27_SLOT_MAGIC, Q27_SLOT_MAGIC_LEN) == 0) {
            return slot_state_read(0, src, size, flags);
        }
        return 0;
    }
    if (KVC.empty() || !ST || !seq) {
        return 0;
    }
    cmm_kv_pools p = state_pools();
    const size_t n = kv_state_read(state_format(), p, *seq, src, size, flags & state_flags_partial_only, &mtp);
    if (n) {
        state_zero = false;
    }
    return n;
}

void qwen38_27b::bind_prefill_slot(int slot) {
    if (pfs_bound_slot == slot) {
        return;
    }
    for (int idx = 0; idx < 5; ++idx) {
        gdn_page_set & p = pfs[idx];
        if (!p.k) {
            continue;
        }
        for (int c_i = 0; c_i < (int) p.calls.size(); ++c_i) {
            call & c = p.calls[c_i];
            for (size_t ii = 0; ii < p.k->desc->in.size(); ++ii) {
                const auto & d = p.k->desc->in[ii];
                const int kind = d.name == "b0_attn_state_in" ? 0 :
                                 d.name == "b0_attn_q_conv_state_in" ? 1 :
                                 d.name == "b0_attn_k_conv_state_in" ? 2 :
                                 d.name == "b0_attn_v_conv_state_in" ? 3 : -1;
                if (kind < 0) {
                    continue;
                }
                if (slot < 0) {
                    const axera_cmm & bp = pool(kind);
                    c.in[ii] = axera_io(bp.get(), (char *) bp->vir + (size_t) c_i * d.bytes, d.bytes);
                } else {
                    const axera_cmm & bp          = SLOT_ST[kind];
                    const size_t      slot_stride = (size_t) ng * part(kind);
                    GGML_ASSERT(bp && bp->size >= (size_t) slot * slot_stride + (size_t) c_i * d.bytes + d.bytes);
                    c.in[ii] = axera_io(bp.get(), (char *) bp->vir + (size_t) slot * slot_stride + (size_t) c_i * d.bytes, d.bytes);
                }
            }
        }
    }
    pfs_bound_slot = slot;
}

// prefill pages from cell c0 (a page's first): n rows x [n][H] bf16 and their M-RoPE positions p4 [n][4]; the hidden
// states of the rows from out0 on into h
void qwen38_27b::prefill(int64_t c0, int n, const ggml_bf16_t * x, const int32_t * p4, std::vector<float> & h, int out0,
                         seq_snap * snap) {
    bind_prefill_slot(-1);
    gdn_prefill_opts o;
    o.pos_pad   = 1;     // the padding rows repeat the page's first row's positions
    o.seed_out0 = true;  // the three-kernel rotation starts with OUT[0] as the block input
    prefill_pages(c0, n, x, p4, h, out0, snap, o);
}

ggml_status qwen38_27b::compute(ggml_cgraph * g) {
    mtp.wait();
    const auto &  t       = names.of(g);
    if (names.find("mtp_h_input")) {  // a speculative draft context's MTP block
        return mtp.compute(mtp_env(), g);
    }
    ggml_tensor * norm0   = names.find("attn_norm-0");
    ggml_tensor * logits  = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    if (!norm0 || !logits || !inp_pos) {
        GGML_LOG_ERROR("axera qwen38_27b: a graph of %d nodes that is not the whole model (-ngl 99)\n", g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    ggml_tensor * x0 = llm_input(g, norm0);
    const int H_ = (int) x0->ne[0], T = (int) x0->ne[1];
    int       L_ = llm_layers(t);
    const ggml_tensor * rope_node = llm_rope_node(g);
    GGML_ASSERT(rope_node && "axera qwen38_27b: no ROPE node in the graph");
    const ggml_tensor * w0 = t.at("blk.0.attn_norm.weight");
    if (bound != w0->data || L_ != L) {
        init(t, rope_node, L_, H_);
        bound = w0->data;
    }
    dflash_zero_copy = false;
    dflash_zc_layers.clear();
    if (!dflash_bridge_target_layer_ids().empty()) {
        dflash_active = true;
    }
    if (dflash_bridge_zero_copy_taps()) {
        for (int i = 0; i < g->n_nodes; ++i) {
            ggml_tensor * node = g->nodes[i];
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 && node->type == GGML_TYPE_F32 && node->ne[0] == H &&
                (strncmp(node->name, "l_out-", 6) == 0 || strcmp(node->name, "model.input_embed") == 0)) {
                const auto lids = dflash_bridge_target_layer_ids();
                if (!lids.empty()) {
                    dflash_zero_copy = true;
                    dflash_active    = true;
                    dflash_zc_layers.reserve(lids.size());
                    for (int32_t lid : lids) {
                        dflash_zc_layers.push_back(lid == 0 ? -1 : (lid - 1));
                    }
                }
                break;
            }
        }
    }
    const bool has_multi_bdec = man.has("decode.batch") || (axera_n_seq_max() > 8 && man.has("decode.batch16"));
    const bool has_df_ver     = man.has("decode.verify.dflash") ||
                                (axera_n_seq_max() > 8 && (man.has("decode.verify.dflash16x4") || man.has("decode.verify.dflash16x8")));
    if (SLOT_ST[0] || (axera_n_seq_max() > 1 && has_multi_bdec) ||
        (dflash_active && has_multi_bdec && has_df_ver)) {
        if (!bdec.k) {
            init_multislot();
        }
        if (dflash_active && !df_ver_ready) {
            init_dflash_target();
        }
        return compute_multi(g, x0, inp_pos, logits, T);
    }
    axera_timer tm_all(T > 1 ? "graph (prompt)" : "graph (decode)");
    int64_t     c0 = 0;
    if (feed(names, man.context, x0, inp_pos, rope_node, T, "qwen38_27b", c0) != GGML_STATUS_SUCCESS) {
        return GGML_STATUS_FAILED;
    }
    std::vector<float> & h = h_buf;
    // common.cpp marks its warm-up batch with llama_set_dummy_batch(): its state is not needed. Drop it here, while
    // the batch is still being timed as warm-up, so the prompt's own zero state can skip the memset.
    const bool warmup = c0 == 0 && names.find("inp_mixed_slots_dummy");
    axera_timer th("output head");
    head.bind(man.get("lm_head"), logits->src[0]);
    if (man.has("lm_head.topk")) {
        head.bind_topk(man.get("lm_head.topk"));
    }
    const bool combined = head.bind_combined(man.get("lm_head"), logits->src[0]) && head.combined_ready(g, names);
    if (man.has("lm_head.verify")) {
        head.bind_combined4(man.get("lm_head.verify"), logits->src[0]);
    }
    if (combined) {
        head.run_combined(g, names, h, T, nullptr, nullptr);
    } else {
        head.run(g, names, h, T);
    }
    if (warmup) {  // the warm-up sequence must not make the first real prompt clear the state
        if (logits && logits->data && ggml_backend_buffer_is_axera(logits->buffer)) {
            auto * lctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
            lctx->flush(logits->data, ggml_nbytes(logits));
        }
        seq->forget();
        if (ST) {
            seq_state_load(nullptr);
        }
    }
    return GGML_STATUS_SUCCESS;
}

}  // namespace

std::shared_ptr<model> make_qwen38_27b(const manifest & m) {
    return std::make_shared<qwen38_27b>(m);
}

//
// -np > 1: the multi-concurrency path
//

// a per-block KV pool as the kernels' one paged_kv_cache IO: the declared size is the kernel's (the whole context's
// pages, as the shipped prefill binds its b3_kv<block>), the pool holds llama.cpp's -c pages (kv_alloc) and the
// kernels touch only the pages their index tables name
AX_ENGINE_IO_BUFFER_T qwen38_27b::kv_io(int block, size_t bytes) const {
    const axera_cmm & c = KVC[(size_t) block];
    GGML_ASSERT(c && c->size >= kv_alloc);
    return axera_io(c.get(), c->vir, bytes);
}

// the optional roles' pools and calls (decode.batch, mixed.step.t128 / mixed.step): the slot-major state pools
// [MAX_SLOTS x 48] (the state pool is 1.2 GiB: MAX_SLOTS = 8, one IO of the runtime is at most 2 GiB), the batch
// decode's IO, and the two mixed-step variants. The weights bind to the prefill kernel's banks (no extra memory).
void qwen38_27b::init_multislot() {
    const int    active_slots = std::max(1, (int) axera_n_seq_max());
    s16_mode                  = active_slots > 8 && man.has("decode.batch16");
    const char * bdec_role    = s16_mode ? "decode.batch16" : "decode.batch";
    const kernel & bk         = man.get(bdec_role);
    GGML_LOG_INFO("axera qwen38_27b: init_multislot %s (%u banks, np=%d)\n",
                  s16_mode ? "s16" : "s8", (unsigned) banks.size(), active_slots);
    bdec_rows      = (int) (bk.out_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
    const int kernel_slots = (int) (bk.in_bytes("b0_attn_state_in") / ((size_t) ng * st_b));
    // In s16 mode allocate all 16 kernel slots so b0_attn_*_state_in matches kernel IO descriptor exactly;
    // in s8 mode keep exact Phase A sizing (zero extra CMM for -np 1..8).
    bdec_max_slots = s16_mode ? kernel_slots : std::min(kernel_slots, active_slots > 1 ? active_slots + 1 : 1);
    bdec_is_1blk   = bk.find_input("block_index") >= 0;
    bdec_is_dyn    = bk.find_input("kv_all") >= 0;
    GGML_ASSERT((bdec_rows == 8 || bdec_rows == 16) && bdec_max_slots > 0);
    for (int k = 0; k < 4; ++k) {  // slot-major state / q / k / v pools, zeroed (sized to active -np slots)
        const size_t bytes = (size_t) bdec_max_slots * (size_t) ng * part(k);
        SLOT_ST[k] = axera_cmm_alloc(bytes);
        memset(SLOT_ST[k]->vir, 0, SLOT_ST[k]->size);
        SLOT_ST[k]->flush();
    }
    // Rebind shipped prefill page sets into SLOT_ST[0..3] and release the 153 MiB single-sequence pools (ST/CQ/CK/CV).
    bind_prefill_slot(0);
    ST.reset();
    CQ.reset();
    CK.reset();
    CV.reset();
    auto alloc_nc_zero = [](size_t bytes) -> axera_cmm {
        axera_cmm c = axera_cmm_alloc_nc(bytes);
        memset(c->vir, 0, c->size);
        return c;
    };
    BX       = axera_cmm_alloc(bk.out_bytes("x"));
    BOUT     = axera_cmm_alloc((size_t) bdec_rows * H * sizeof(ggml_bf16_t));
    BPOS     = alloc_nc_zero(bk.in_bytes("position_ids"));
    BREQ     = alloc_nc_zero(bk.in_bytes("request_count"));
    BSLOTS   = alloc_nc_zero(bk.in_bytes("mamba_slots"));
    BINDPTR  = alloc_nc_zero(bk.in_bytes("indptr"));
    BINDICES = alloc_nc_zero(bk.in_bytes("indices"));
    BVLEN    = alloc_nc_zero(bk.in_bytes("valid_kv_len"));
    BCLOC    = alloc_nc_zero(bk.in_bytes("cache_location"));
    if (bdec_is_1blk) {
        BBLK = alloc_nc_zero(bk.in_bytes("block_index"));
    }
    if (bdec_is_dyn) {
        BKV_STRIDE = alloc_nc_zero(bk.in_bytes("kv_layer_stride"));
        *(int32_t *) BKV_STRIDE->vir = kv_alloc_pages;
    }
    bdec.k   = &bk;
    // b0_attn_*_state_in -> SLOT_ST[k]; kv_all -> KV_ALL (dyn-64L) or paged_kv_cache -> KVC[0] (1blk)
    auto state_kind = [](const std::string & n) -> int {
        const size_t p = n.find("_attn_");
        if (p == std::string::npos || n.compare(n.size() - 3, 3, "_in") != 0) {
            return -1;
        }
        const std::string f = n.substr(p + 6, n.size() - p - 6 - 3);
        return f == "state" ? 0 : f == "q_conv_state" ? 1 : f == "k_conv_state" ? 2 : f == "v_conv_state" ? 3 : -1;
    };
    for (const auto & d : bk.desc->in) {
        const std::string & n = d.name;
        const int           st = state_kind(n);
        if (st >= 0) {
            bdec.in.push_back(axera_io(SLOT_ST[st], d.bytes));
        } else if (n == "kv_all") {
            GGML_ASSERT(KV_ALL != nullptr && "decode.batch dyn requires contiguous KV_ALL");
            bdec.in.push_back(axera_io(KV_ALL.get(), KV_ALL->vir, d.bytes));
        } else if (n == "paged_kv_cache") {
            bdec.in.push_back(kv_io(0, d.bytes));  // rebound per block below
        } else {
            const axera_cmm * b = n == "x" ? &BX : n == "output" ? &BOUT : n == "position_ids" ? &BPOS :
                                  n == "request_count" ? &BREQ : n == "mamba_slots" ? &BSLOTS : n == "indptr" ? &BINDPTR :
                                  n == "indices" ? &BINDICES : n == "valid_kv_len" ? &BVLEN : n == "cache_location" ? &BCLOC :
                                  n == "block_index" ? &BBLK : n == "kv_layer_stride" ? &BKV_STRIDE : nullptr;
            if (!b) {
                auto it = banks.find(n);  // a weight bank of the prefill kernel
                if (it == banks.end()) {
                    GGML_ABORT("axera qwen38_27b: decode.batch: no prefill bank named %s\n", n.c_str());
                }
                b = &it->second;
            }
            bdec.in.push_back(axera_io(*b, d.bytes));
        }
    }
    for (const auto & d : bk.desc->out) {  // the kernel's one output is x (the batch's output rows)
        bdec.out.push_back(axera_io(d.name == "output" ? BOUT : BX, d.bytes));
    }
    slot_cell.assign((size_t) bdec_max_slots, -1);  // no slot holds a sequence yet
    slot_last_t.assign((size_t) bdec_max_slots, -1);
    slot_ver.resize((size_t) bdec_max_slots);
    slot_pages.assign((size_t) bdec_max_slots, {});
    page_owner.assign((size_t) kv_pool_pages, -1);
    slot_need_buf.assign((size_t) bdec_max_slots, 0);
    slot_reset_buf.assign((size_t) bdec_max_slots, 0);
    // At NP=1 with DFlash2 active, mixed.step.t128.dflash serves both tap and non-tap ragged steps (skip duplicate load).
    const bool skip_plain_msteps = !s16_mode && active_slots == 1 && dflash_active && man.has("mixed.step.t128.dflash");
    const int max_mstep_rows = env_int("GGML_AXERA_MIXED_MAX_ROWS", 128);
    const std::vector<const char *> mstep_roles = s16_mode
        ? std::vector<const char *>{ "mixed.step.s16" }
        : std::vector<const char *>{ "mixed.step.t128", "mixed.step" };
    for (const char * role : mstep_roles) {
        if (skip_plain_msteps || !man.has(role)) {
            continue;
        }
        const kernel & mk = man.get(role);
        const int      mrows = (int) (mk.in_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
        if (!s16_mode && max_mstep_rows > 0 && mrows > max_mstep_rows) {
            continue;
        }
        msteps.emplace_back();
        mstep_t & ms = msteps.back();
        ms.c.k      = &mk;
        ms.rows     = mrows;
        ms.cap      = (int) (mk.in_bytes("mamba_slots") / sizeof(int32_t));
        ms.is_1blk  = mk.find_input("block_index") >= 0;
        ms.X        = axera_cmm_alloc(mk.in_bytes("x"));
        ms.OUT      = axera_cmm_alloc(mk.out_bytes("output"));
        ms.PIDS     = axera_cmm_alloc(mk.in_bytes("position_ids"));
        ms.QO       = axera_cmm_alloc(mk.in_bytes("qo_indptr"));
        ms.REQ      = axera_cmm_alloc(mk.in_bytes("request_count"));
        ms.SLOTS    = axera_cmm_alloc(mk.in_bytes("mamba_slots"));
        ms.INDPTR   = axera_cmm_alloc(mk.in_bytes("indptr"));
        ms.VLEN     = axera_cmm_alloc(mk.in_bytes("valid_kv_len"));
        ms.LOC      = axera_cmm_alloc(mk.in_bytes("cache_location"));
        ms.BLK      = axera_cmm_alloc(mk.in_bytes("block_index"));
        ms.out_buf  = &ms.OUT;
        GGML_ASSERT(ms.is_1blk && ms.cap <= 16);
        for (const auto & d : mk.desc->in) {
            const std::string & n = d.name;
            const int           st = state_kind(n);
            if (st >= 0) {
                ms.c.in.push_back(axera_io(SLOT_ST[st], d.bytes));
            } else if (n == "paged_kv_cache") {
                ms.c.in.push_back(kv_io(0, d.bytes));  // rebound per block
            } else {
                // x is the page's input, output the layer bodies' workspace (read by the MLP after each sublayer
                // wrote it): both are inputs of the kernel; output is its output too
                const axera_cmm * b = n == "x" ? &ms.X : n == "output" ? &ms.OUT : n == "position_ids" ? &ms.PIDS :
                                      n == "qo_indptr" ? &ms.QO : n == "request_count" ? &ms.REQ :
                                      n == "mamba_slots" ? &ms.SLOTS : n == "indptr" ? &ms.INDPTR :
                                      n == "indices" ? &BINDICES : n == "valid_kv_len" ? &ms.VLEN :
                                      n == "cache_location" ? &ms.LOC : n == "block_index" ? &ms.BLK : nullptr;
                if (!b) {
                    auto it = banks.find(n);
                    if (it == banks.end()) {
                        GGML_ABORT("axera qwen38_27b: %s: no prefill bank named %s\n", role, n.c_str());
                    }
                    b = &it->second;
                }
                ms.c.in.push_back(axera_io(*b, d.bytes));
            }
        }
        for (const auto & d : mk.desc->out) {
            ms.c.out.push_back(axera_io(d.name == "output" ? ms.OUT : ms.X, d.bytes));
        }
    }
    GGML_LOG_INFO("axera qwen38_27b: multi-slot batch decode rows=%d max_slots=%d, %d mixed-step variants (slot state %.2f GiB)\n",
                  bdec_rows, bdec_max_slots, (int) msteps.size(),
                  (double) (SLOT_ST[0]->size + SLOT_ST[1]->size + SLOT_ST[2]->size + SLOT_ST[3]->size) / 1073741824.0);
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

void qwen38_27b::init_dflash_target() {
    if (df_ver_ready) {
        return;
    }
    df_ver_ready = true;
    auto zero_cmm = [](axera_cmm & c) {
        if (c && c->vir) {
            memset(c->vir, 0, c->size);
            c->flush();
        }
    };
    auto alloc_nc_zero = [](size_t bytes) -> axera_cmm {
        axera_cmm c = axera_cmm_alloc_nc(bytes);
        memset(c->vir, 0, c->size);
        return c;
    };
    auto state_kind = [](const std::string & n) -> int {
        const size_t p = n.find("_attn_");
        if (p == std::string::npos || n.compare(n.size() - 3, 3, "_in") != 0) {
            return -1;
        }
        const std::string f = n.substr(p + 6, n.size() - p - 6 - 3);
        return f == "state" ? 0 : f == "q_conv_state" ? 1 : f == "k_conv_state" ? 2 : f == "v_conv_state" ? 3 : -1;
    };

    // 1. DFlash mixed-step prefill kernel (mixed.step.t128.dflash for s8, mixed.step.t128.dflash.s16 for s16)
    const char * mstep_df_role = s16_mode ? "mixed.step.t128.dflash.s16" : "mixed.step.t128.dflash";
    if (man.has(mstep_df_role)) {
        const kernel & mk = man.get(mstep_df_role);
        mstep_t & ms      = mstep_dflash;
        ms.c              = {};
        ms.c.k            = &mk;
        ms.rows           = (int) (mk.in_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
        ms.cap            = (int) (mk.in_bytes("mamba_slots") / sizeof(int32_t));
        ms.is_1blk        = mk.find_input("block_index") >= 0;
        ms.has_taps       = mk.find_input("dflash_taps") >= 0;
        ms.X              = axera_cmm_alloc(mk.in_bytes("x"));
        ms.OUT            = axera_cmm_alloc(mk.out_bytes("output"));
        ms.PIDS           = alloc_nc_zero(mk.in_bytes("position_ids"));
        ms.QO             = alloc_nc_zero(mk.in_bytes("qo_indptr"));
        ms.REQ            = alloc_nc_zero(mk.in_bytes("request_count"));
        ms.SLOTS          = alloc_nc_zero(mk.in_bytes("mamba_slots"));
        ms.INDPTR         = alloc_nc_zero(mk.in_bytes("indptr"));
        ms.VLEN           = alloc_nc_zero(mk.in_bytes("valid_kv_len"));
        ms.LOC            = alloc_nc_zero(mk.in_bytes("cache_location"));
        ms.BLK            = alloc_nc_zero(mk.in_bytes("block_index"));
        if (ms.has_taps) {
            ms.TAPS = axera_cmm_alloc(mk.in_bytes("dflash_taps"));
            if (!VTAP_SLOT) {
                VTAP_SLOT = alloc_nc_zero(mk.in_bytes("dflash_tap_slot"));
            }
        }
        ms.out_buf = &ms.OUT;
        for (axera_cmm * c : { &ms.X, &ms.OUT, &ms.TAPS }) {
            zero_cmm(*c);
        }
        for (const auto & d : mk.desc->in) {
            const std::string & n  = d.name;
            const int           st = state_kind(n);
            if (st >= 0) {
                ms.c.in.push_back(axera_io(SLOT_ST[st], d.bytes));
            } else if (n == "paged_kv_cache") {
                ms.c.in.push_back(kv_io(0, d.bytes));
            } else {
                const axera_cmm * b = n == "x" ? &ms.X : n == "output" ? &ms.OUT : n == "position_ids" ? &ms.PIDS :
                                      n == "qo_indptr" ? &ms.QO : n == "request_count" ? &ms.REQ :
                                      n == "mamba_slots" ? &ms.SLOTS : n == "indptr" ? &ms.INDPTR :
                                      n == "indices" ? &BINDICES : n == "valid_kv_len" ? &ms.VLEN :
                                      n == "cache_location" ? &ms.LOC : n == "block_index" ? &ms.BLK :
                                      n == "dflash_tap_slot" ? &VTAP_SLOT : n == "dflash_taps" ? &ms.TAPS : nullptr;
                if (!b) {
                    auto it = banks.find(n);
                    if (it == banks.end()) {
                        GGML_ABORT("axera qwen38_27b: %s: no prefill bank named %s\n", mstep_df_role, n.c_str());
                    }
                    b = &it->second;
                }
                ms.c.in.push_back(axera_io(*b, d.bytes));
            }
        }
        for (const auto & d : mk.desc->out) {
            ms.c.out.push_back(axera_io(d.name == "output" ? ms.OUT : ms.X, d.bytes));
        }
        GGML_LOG_INFO("axera qwen38_27b: DFlash %s rows=%d cap=%d enabled\n", mstep_df_role, ms.rows, ms.cap);
    }

    // 2. Multi-slot DFlash verify kernels (s8: 1x8/2x8/4x8/8x8/8x4; s16: 16x8/16x4 — dyn-64L + fused-FC + packed)
    auto init_ver_group = [&](ver_group_t & vg, const char * role, int S) {
        if (!man.has(role)) {
            return;
        }
        const kernel & vk = man.get(role);
        const int      rows_per_slot = (int) (vk.in_bytes("x") / ((size_t) S * H * sizeof(ggml_bf16_t)));
        if (df_ver_rows == 0) {
            df_ver_rows = std::max(8, rows_per_slot);
        }
        GGML_ASSERT(rows_per_slot == df_ver_rows || ((S == 8 || S == 16) && rows_per_slot == 4));
        vg.S              = S;
        vg.slot_rows      = rows_per_slot;
        vg.is_1blk        = vk.find_input("block_index") >= 0;
        vg.is_dyn         = vk.find_input("kv_all") >= 0;
        vg.is_packed      = vk.find_input("delta_u_all") >= 0;
        vg.has_fused_fc   = vk.find_output("ctx_raw_out") >= 0 && vk.find_input("do_fc") >= 0;
        vg.snap_contig    = vg.is_packed ? true : (vk.in_bytes("cqsnap0") == (size_t) ng * (size_t) (rows_per_slot + 2) * (cq_b / 3));
        const char * ikc  = std::getenv("GGML_AXERA_IN_KERNEL_CONV");
        vg.in_kernel_conv = (!ikc || std::atoi(ikc) != 0) && (vg.is_1blk || vg.is_dyn || vg.is_packed);
        vg.delta_t        = rows_per_slot;
        vg.snap_t         = vg.snap_contig ? (rows_per_slot + 2) : rows_per_slot;
        vg.X              = axera_cmm_alloc(vk.in_bytes("x"));
        vg.OUT            = axera_cmm_alloc(vk.out_bytes("output"));
        vg.PIDS           = alloc_nc_zero(vk.in_bytes("position_ids"));
        vg.SLOTS          = alloc_nc_zero(vk.in_bytes("mamba_slots"));
        vg.NPREV          = alloc_nc_zero(vk.in_bytes("nprev"));
        vg.INDPTR         = alloc_nc_zero(vk.in_bytes("indptr"));
        vg.VLEN           = alloc_nc_zero(vk.in_bytes("valid_kv_len"));
        vg.LOC            = alloc_nc_zero(vk.in_bytes("cache_location"));
        if (vg.is_1blk) {
            vg.BLK = alloc_nc_zero(vk.in_bytes("block_index"));
        }
        if (vg.is_dyn) {
            vg.KV_STRIDE = alloc_nc_zero(vk.in_bytes("kv_layer_stride"));
            *(int32_t *) vg.KV_STRIDE->vir = kv_alloc_pages;
        }
        if (vk.find_input("dflash_taps") >= 0) {
            vg.TAPS_ALL = axera_cmm_alloc(vk.in_bytes("dflash_taps"));
        }
        if (vg.has_fused_fc) {
            vg.DO_FC       = alloc_nc_zero(vk.in_bytes("do_fc"));
            vg.CTX_RAW_OUT = axera_cmm_alloc(vk.out_bytes("ctx_raw_out"));
        }
        if (vg.is_packed) {
            vg.ACTIVE_SLOTS     = alloc_nc_zero(vk.in_bytes("active_slots"));
            vg.D_PREV_BANK      = alloc_nc_zero(vk.in_bytes("d_prev_bank"));
            vg.D_NEW_BANK       = alloc_nc_zero(vk.in_bytes("d_new_bank"));
            vg.SNAP_BANK        = alloc_nc_zero(vk.in_bytes("snap_bank"));
            const auto & sh_du  = vk.desc->in[vk.input("delta_u_all")].shape;
            const auto & sh_sn  = vk.desc->in[vk.input("cqsnap_all")].shape;
            vg.packed_max_slots = !sh_sn.empty() ? (int) sh_sn[0] : S;
            if (sh_du.size() >= 3 && sh_du[2] > 0) {
                vg.delta_t = (int) sh_du[2];
            }
            if (sh_sn.size() >= 3 && sh_sn[2] > 0) {
                vg.snap_t = (int) sh_sn[2];
            }
            if (!PACKED8_DELTA_U) {
                PACKED8_DELTA_U = axera_cmm_alloc(vk.in_bytes("delta_u_all"));
                PACKED8_DELTA_K = axera_cmm_alloc(vk.in_bytes("delta_k_all"));
                PACKED8_DELTA_G = axera_cmm_alloc(vk.in_bytes("delta_g_all"));
                PACKED8_SNAP[0] = axera_cmm_alloc(vk.in_bytes("cqsnap_all"));
                PACKED8_SNAP[1] = axera_cmm_alloc(vk.in_bytes("cksnap_all"));
                PACKED8_SNAP[2] = axera_cmm_alloc(vk.in_bytes("cvsnap_all"));
                for (axera_cmm * c : { &PACKED8_DELTA_U, &PACKED8_DELTA_K, &PACKED8_DELTA_G,
                                       &PACKED8_SNAP[0], &PACKED8_SNAP[1], &PACKED8_SNAP[2] }) {
                    zero_cmm(*c);
                }
            } else {
                // Share 100% of existing s8 persistent pools (ZERO extra persistent CMM for verify_8x4_dyn).
                GGML_ASSERT(PACKED8_DELTA_U->size >= vk.in_bytes("delta_u_all"));
                GGML_ASSERT(PACKED8_DELTA_K->size >= vk.in_bytes("delta_k_all"));
                GGML_ASSERT(PACKED8_DELTA_G->size >= vk.in_bytes("delta_g_all"));
                GGML_ASSERT(PACKED8_SNAP[0]->size >= vk.in_bytes("cqsnap_all"));
                GGML_ASSERT(PACKED8_SNAP[1]->size >= vk.in_bytes("cksnap_all"));
                GGML_ASSERT(PACKED8_SNAP[2]->size >= vk.in_bytes("cvsnap_all"));
            }
        }
        if (!VTAP_SLOT && vk.find_input("dflash_tap_slot") >= 0) {
            VTAP_SLOT = alloc_nc_zero(vk.in_bytes("dflash_tap_slot"));
        }
        for (axera_cmm * c : { &vg.X, &vg.OUT, &vg.TAPS_ALL, &vg.CTX_RAW_OUT }) {
            zero_cmm(*c);
        }
        vg.c   = {};
        vg.c.k = &vk;
        auto is_slot_dyn = [](const std::string & n) {
            if (n.empty() || n.back() < '0' || n.back() > '3') {
                return false;
            }
            const std::string p = n.substr(0, n.size() - 1);
            return p == "pu" || p == "pk" || p == "pg" || p == "du" || p == "dk" || p == "dg" ||
                   p == "cqsnap" || p == "cksnap" || p == "cvsnap" || p == "dflash_taps";
        };
        const axera_cmm & fc_dummy = banks.begin()->second;
        for (const auto & d : vk.desc->in) {
            const std::string & n  = d.name;
            const int           st = state_kind(n);
            if (st >= 0) {
                vg.c.in.push_back(axera_io(SLOT_ST[st], d.bytes));
            } else if (n == "kv_all") {
                GGML_ASSERT(KV_ALL != nullptr && "verify_dflash_dyn requires contiguous KV_ALL");
                vg.c.in.push_back(axera_io(KV_ALL.get(), KV_ALL->vir, d.bytes));
            } else if (n == "paged_kv_cache") {
                vg.c.in.push_back(kv_io(0, d.bytes));
            } else if (n == "fc_w") {
                vg.in_fc_w = (int) vg.c.in.size();
                vg.b_fc_w  = d.bytes;
                vg.c.in.push_back(axera_io(fc_dummy.get(), fc_dummy->vir, d.bytes));
            } else if (n == "fc_scale") {
                vg.in_fc_s = (int) vg.c.in.size();
                vg.b_fc_s  = d.bytes;
                vg.c.in.push_back(axera_io(fc_dummy.get(), fc_dummy->vir, d.bytes));
            } else if (n == "fc_scale2") {
                vg.in_fc_z = (int) vg.c.in.size();
                vg.b_fc_z  = d.bytes;
                vg.c.in.push_back(axera_io(fc_dummy.get(), fc_dummy->vir, d.bytes));
            } else {
                const axera_cmm * b = n == "x" ? &vg.X : n == "output" ? &vg.OUT : n == "position_ids" ? &vg.PIDS :
                                      n == "mamba_slots" ? &vg.SLOTS : n == "nprev" ? &vg.NPREV :
                                      n == "indptr" ? &vg.INDPTR : n == "indices" ? &BINDICES :
                                      n == "valid_kv_len" ? &vg.VLEN : n == "cache_location" ? &vg.LOC :
                                      n == "dflash_tap_slot" ? &VTAP_SLOT : n == "block_index" ? &vg.BLK :
                                      n == "kv_layer_stride" ? &vg.KV_STRIDE :
                                      n == "active_slots" ? &vg.ACTIVE_SLOTS :
                                      n == "d_prev_bank" ? &vg.D_PREV_BANK :
                                      n == "d_new_bank" ? &vg.D_NEW_BANK :
                                      n == "snap_bank" ? &vg.SNAP_BANK :
                                      n == "delta_u_all" ? &PACKED8_DELTA_U :
                                      n == "delta_k_all" ? &PACKED8_DELTA_K :
                                      n == "delta_g_all" ? &PACKED8_DELTA_G :
                                      n == "cqsnap_all" ? &PACKED8_SNAP[0] :
                                      n == "cksnap_all" ? &PACKED8_SNAP[1] :
                                      n == "cvsnap_all" ? &PACKED8_SNAP[2] :
                                      n == "dflash_taps" ? &vg.TAPS_ALL :
                                      n == "do_fc" ? &vg.DO_FC : nullptr;
                if (b) {
                    vg.c.in.push_back(axera_io(*b, d.bytes));
                } else if (is_slot_dyn(n)) {
                    vg.c.in.push_back(axera_io(vg.X, d.bytes));  // rebound per slot at runtime
                } else {
                    auto it = banks.find(n);
                    if (it == banks.end()) {
                        GGML_ABORT("axera qwen38_27b: %s: no prefill bank named %s\n", role, n.c_str());
                    }
                    vg.c.in.push_back(axera_io(it->second, d.bytes));
                }
            }
        }
        vg.out = &vg.OUT;
        for (const auto & d : vk.desc->out) {
            if (d.name == "ctx_raw_out") {
                vg.c.out.push_back(axera_io(vg.CTX_RAW_OUT, d.bytes));
            } else {
                const axera_cmm * b = d.name == "x" ? &vg.X : &vg.OUT;
                vg.c.out.push_back(axera_io(*b, d.bytes));
                vg.out = b;
            }
        }
        if (!vg.is_packed) {
            static const char * DN_INIT[4][3] = {
                { "du0", "dk0", "dg0" }, { "du1", "dk1", "dg1" },
                { "du2", "dk2", "dg2" }, { "du3", "dk3", "dg3" },
            };
            static const char * PN_INIT[4][3] = {
                { "pu0", "pk0", "pg0" }, { "pu1", "pk1", "pg1" },
                { "pu2", "pk2", "pg2" }, { "pu3", "pk3", "pg3" },
            };
            static const char * SN_INIT[4][3] = {
                { "cqsnap0", "cksnap0", "cvsnap0" }, { "cqsnap1", "cksnap1", "cvsnap1" },
                { "cqsnap2", "cksnap2", "cvsnap2" }, { "cqsnap3", "cksnap3", "cvsnap3" },
            };
            static const char * TN_INIT[4] = { "dflash_taps0", "dflash_taps1", "dflash_taps2", "dflash_taps3" };
            for (int s = 0; s < S; ++s) {
                for (int k = 0; k < 3; ++k) {
                    vg.in_d[s][k] = vk.input(DN_INIT[s][k]);
                    vg.in_p[s][k] = vk.input(PN_INIT[s][k]);
                    vg.in_s[s][k] = vk.input(SN_INIT[s][k]);
                    vg.b_d[s][k]  = vk.in_bytes(DN_INIT[s][k]);
                    vg.b_p[s][k]  = vk.in_bytes(PN_INIT[s][k]);
                    vg.b_s[s][k]  = vk.in_bytes(SN_INIT[s][k]);
                }
                vg.in_taps[s] = vk.find_input(TN_INIT[s]);
                vg.b_taps[s]  = vg.in_taps[s] >= 0 ? vk.in_bytes(TN_INIT[s]) : 0;
            }
        }
        if (vg.is_1blk) {
            vg.in_kv_1blk = vk.input("paged_kv_cache");
            vg.b_kv_1blk  = vk.in_bytes("paged_kv_cache");
        }
        GGML_LOG_INFO("axera qwen38_27b: DFlash verify %dx%d enabled%s%s%s%s%s (delta_t=%d, snap_t=%d)\n",
                      S, vg.slot_rows,
                      vg.is_dyn ? " (dyn-64L)" : (vg.is_1blk ? " (1blk)" : ""),
                      vg.has_fused_fc ? " (fused-fc)" : "",
                      vg.is_packed ? " (packed)" : "",
                      vg.in_kernel_conv ? " (in-kernel conv)" : "",
                      vg.snap_contig ? " (contig conv snap)" : "",
                      vg.delta_t, vg.snap_t);
    };
    const int max_s = std::max(1, (int) axera_n_seq_max());
    if (s16_mode) {
        // s16 mode (NP=9..16): ver16x8 & ver16x4 share 100% of s16 persistent pools (768 GDN, 32 delta, 16 snap)
        // and handle ALL active_slots = 1..16 (including tail waves) without loading incompatible s8 verify kernels.
        init_ver_group(ver16x8, "decode.verify.dflash16x8", 16);
        init_ver_group(ver16x4, "decode.verify.dflash16x4", 16);
        const bool has_ver16x4 = ver16x4.c.k != nullptr;
        const bool has_ver16x8 = ver16x8.c.k != nullptr;
        const int  req16_mode  = dflash_tier8::env_16x8_mode();  // 0=force 16x4, 1=auto (default), 2=force 16x8
        dflash_bridge_set_target_8x4(false);
        dflash_bridge_set_target_8x8_mode(0);
        if (has_ver16x4 && has_ver16x8) {
            dflash_bridge_set_target_16x4(req16_mode != 2);
            dflash_bridge_set_target_16x8_mode(req16_mode);
        } else if (has_ver16x8) {
            dflash_bridge_set_target_16x4(false);
            dflash_bridge_set_target_16x8_mode(2);
        } else if (has_ver16x4) {
            dflash_bridge_set_target_16x4(true);
            dflash_bridge_set_target_16x8_mode(0);
        } else {
            dflash_bridge_set_target_16x4(false);
            dflash_bridge_set_target_16x8_mode(0);
        }
        GGML_LOG_INFO("axera qwen38_27b: 16-slot DFlash mode=%s (ver16x8=%d, ver16x4=%d)\n",
                      req16_mode == 2 ? "force-16x8" : req16_mode == 0 ? "force-16x4" : "auto-16x4<->16x8",
                      (int) has_ver16x8, (int) has_ver16x4);
    } else {
        init_ver_group(ver1, "decode.verify.dflash", 1);
        if (max_s >= 2) {
            init_ver_group(ver2, "decode.verify.dflash2", 2);
        }
        if (max_s >= 3) {
            init_ver_group(ver4, "decode.verify.dflash4", 4);
        }
        if (max_s >= 5) {
            init_ver_group(ver8, "decode.verify.dflash8", 8);
            const char * ver8x4_role = man.has("decode.verify.dflash8x4") ? "decode.verify.dflash8x4" :
                                       man.has("decode.verify.batch8x4")  ? "decode.verify.batch8x4"  : nullptr;
            if (ver8x4_role) {
                init_ver_group(ver8x4, ver8x4_role, 8);
            }
        }
        const bool has_ver8x4 = ver8x4.c.k != nullptr;
        const bool has_ver8   = ver8.c.k != nullptr;
        const int  req_mode   = dflash_tier8::env_8x8_mode();  // 0=force 8x4, 1=auto, 2=force 8x8
        dflash_bridge_set_target_16x4(false);
        dflash_bridge_set_target_16x8_mode(0);
        if (has_ver8x4 && has_ver8) {
            dflash_bridge_set_target_8x4(req_mode != 2);
            dflash_bridge_set_target_8x8_mode(req_mode);
        } else if (has_ver8) {
            dflash_bridge_set_target_8x4(false);
            dflash_bridge_set_target_8x8_mode(2);
        } else if (has_ver8x4) {
            dflash_bridge_set_target_8x4(true);
            dflash_bridge_set_target_8x8_mode(0);
        } else {
            dflash_bridge_set_target_8x4(false);
            dflash_bridge_set_target_8x8_mode(0);
        }
        if (max_s >= 5) {
            GGML_LOG_INFO("axera qwen38_27b: 8-slot DFlash mode=%s (ver8=%d, ver8x4=%d)\n",
                          req_mode == 2 ? "force-8x8" : req_mode == 0 ? "force-8x4" : "auto-8x4<->8x8",
                          (int) has_ver8, (int) has_ver8x4);
        }
    }

    // 3. gdn.apply kernel for committing verify deltas when transitioning to non-verify (slot-count agnostic: s8 & s16)
    const ver_group_t * any_ver = ver1.c.k ? &ver1 : (ver16x8.c.k ? &ver16x8 : (ver16x4.c.k ? &ver16x4 : nullptr));
    if (man.has("gdn.apply") && any_ver) {
        const kernel & ak = man.get("gdn.apply");
        VNPREV            = alloc_nc_zero(ak.in_bytes("nprev"));
        app.k = &ak;
        app.in.clear();
        app.out.clear();
        const size_t st0_b = (size_t) ng * st_b;
        GGML_ASSERT(ak.in_bytes("state_in") == st0_b && ak.out_bytes("state_out") == st0_b);
        for (const auto & d : ak.desc->in) {
            const std::string & n = d.name;
            if (n == "state_in") {
                app.in.push_back(axera_io(SLOT_ST[0].get(), SLOT_ST[0]->vir, d.bytes));
            } else if (n == "nprev") {
                app.in.push_back(axera_io(VNPREV, d.bytes));
            } else {
                app.in.push_back(axera_io(any_ver->X, d.bytes));  // pu/pk/pg rebound per slot
            }
        }
        app.out.push_back(axera_io(SLOT_ST[0].get(), SLOT_ST[0]->vir, st0_b));
        GGML_LOG_INFO("axera qwen38_27b: gdn.apply enabled (state %.1f MiB)\n", (double) st0_b / 1048576.0);
    }
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

void qwen38_27b::ensure_slot_ver(int slot) {
    auto & sv = slot_ver[(size_t) slot];
    if (sv.delta[0][0]) {
        return;
    }
    const kernel & vk = *ver1.c.k;
    auto zero_sv = [](axera_cmm & c) {
        if (c && c->vir) {
            memset(c->vir, 0, c->size);
            c->flush();
        }
    };
    static const char * DN[3] = { "du0", "dk0", "dg0" };
    static const char * SN[3] = { "cqsnap0", "cksnap0", "cvsnap0" };
    for (int s = 0; s < 2; ++s) {
        for (int k = 0; k < 3; ++k) {
            sv.delta[s][k] = axera_cmm_alloc(vk.in_bytes(DN[k]));
            zero_sv(sv.delta[s][k]);
        }
    }
    for (int k = 0; k < 3; ++k) {
        sv.snap[k] = axera_cmm_alloc(vk.in_bytes(SN[k]));
        zero_sv(sv.snap[k]);
    }
    if (vk.find_input("dflash_taps0") >= 0) {
        sv.vtaps = axera_cmm_alloc(vk.in_bytes("dflash_taps0"));
        zero_sv(sv.vtaps);
    }
}

void qwen38_27b::prepare_ver_tap_slots(const ver_group_t & vg, int & tap_slots_total, int & embed_slot) {
    tap_slots_total = 0;
    embed_slot      = -1;
    if (!vg.c.k || !VTAP_SLOT) {
        return;
    }
    const char * tap_name = vg.c.k->find_input("dflash_taps0") >= 0 ? "dflash_taps0" :
                            vg.c.k->find_input("dflash_taps")  >= 0 ? "dflash_taps"  : nullptr;
    if (!tap_name) {
        return;
    }
    const int    rows_unit = (strcmp(tap_name, "dflash_taps0") == 0) ? vg.slot_rows : (vg.S * vg.slot_rows);
    const int    max_taps  = (int) (vg.c.k->in_bytes(tap_name) / ((size_t) rows_unit * H * sizeof(ggml_bf16_t))) - 1;
    tap_slots_total        = max_taps + 1;
    auto * ts          = (int32_t *) VTAP_SLOT->vir;
    for (int il = 0; il < L; ++il) {
        ts[il] = max_taps;
    }
    if (dflash_zero_copy && !dflash_zc_layers.empty()) {
        for (int k = 0; k < (int) dflash_zc_layers.size() && k < max_taps; ++k) {
            const int il = dflash_zc_layers[(size_t) k];
            if (il >= 0 && il < L) {
                ts[il] = k;
            } else if (il == -1) {
                embed_slot = k;
            }
        }
    }
    VTAP_SLOT->flush();
}

void qwen38_27b::slot_restore_conv(int slot, int acc) {
    axera_timer tconv("slot restore conv");
    auto &      sv          = slot_ver[(size_t) slot];
    const bool  use8p       = sv.ver_packed && (bool) PACKED8_SNAP[0];
    auto *      sn          = use8p ? PACKED8_SNAP : sv.snap;
    const int   snap_stride = sv.ver_snap_t > 0 ? sv.ver_snap_t : (sv.snap_contig ? (df_ver_rows + 2) : df_ver_rows);
    axera_host_pool().run(3, [&](int64_t k) {
        const size_t bytes = (size_t) ng * part((int) k + 1);
        char *       dst   = (char *) SLOT_ST[k + 1]->vir + (size_t) slot * bytes;
        const size_t lb    = part((int) k + 1);
        if (sv.snap_contig) {
            const size_t row_b    = lb / 3;
            const size_t slot_off = use8p ? ((size_t) slot * (size_t) ng * (size_t) snap_stride * row_b) : 0;
            for (int l = 0; l < ng; ++l) {
                char * src = (char *) sn[k]->vir + slot_off + ((size_t) l * snap_stride + (acc - 1)) * row_b;
                sn[k]->invalidate(src, lb);
                memcpy(dst + (size_t) l * lb, src, lb);
            }
        } else {
            for (int l = 0; l < ng; ++l) {
                char * src = (char *) sn[k]->vir + ((size_t) l * snap_stride + (acc - 1)) * lb;
                sn[k]->invalidate(src, lb);
                memcpy(dst + (size_t) l * lb, src, lb);
            }
        }
        SLOT_ST[k + 1]->flush(dst, bytes);
    });
}

void qwen38_27b::slot_commit_verify(int slot, int64_t target_cell) {
    auto & sv = slot_ver[(size_t) slot];
    if (sv.ver_c0 < 0) {
        return;
    }
    const int  acc   = (int) (target_cell - sv.ver_c0);
    const bool use8p = sv.ver_packed && (bool) PACKED8_DELTA_U;
    if (acc < 1 || acc > sv.ver_n || app.k == nullptr) {
        GGML_LOG_ERROR("axera qwen38_27b: invalid verify commit slot=%d target=%lld ver_c0=%lld ver_n=%d\n",
                       slot, (long long) target_cell, (long long) sv.ver_c0, sv.ver_n);
        sv.ver_c0      = -1;
        sv.ver_n       = 0;
        sv.ver_stride  = 0;
        sv.ver_delta_t = 0;
        sv.ver_snap_t  = 0;
        sv.ver_t0      = -1;
        sv.ver_packed  = false;
        return;
    }
    const size_t st0_b = (size_t) ng * st_b;
    char *       st0_p = (char *) SLOT_ST[0]->vir + (size_t) slot * st0_b;
    app.in[app.k->input("state_in")]    = axera_io(SLOT_ST[0].get(), st0_p, st0_b);
    app.out[app.k->output("state_out")] = axera_io(SLOT_ST[0].get(), st0_p, st0_b);
    if (use8p) {
        const size_t bank_idx = (size_t) (2 * slot + sv.dset);
        const size_t pu_b     = app.k->in_bytes("pu");
        const size_t pk_b     = app.k->in_bytes("pk");
        const size_t pg_b     = app.k->in_bytes("pg");
        const int    dt       = sv.ver_delta_t > 0 ? sv.ver_delta_t : packed_base_delta_t();
        const size_t src_b[3] = { packed_delta_bank_bytes(0, dt), packed_delta_bank_bytes(1, dt), packed_delta_bank_bytes(2, dt) };
        const size_t dst_b[3] = { pu_b, pk_b, pg_b };
        if (src_b[0] == dst_b[0] && src_b[1] == dst_b[1] && src_b[2] == dst_b[2]) {
            app.in[app.k->input("pu")] = axera_io(PACKED8_DELTA_U.get(), (char *) PACKED8_DELTA_U->vir + bank_idx * pu_b, pu_b);
            app.in[app.k->input("pk")] = axera_io(PACKED8_DELTA_K.get(), (char *) PACKED8_DELTA_K->vir + bank_idx * pk_b, pk_b);
            app.in[app.k->input("pg")] = axera_io(PACKED8_DELTA_G.get(), (char *) PACKED8_DELTA_G->vir + bank_idx * pg_b, pg_b);
        } else {
            // Layout B (e.g. ver8x4 delta_t=4 -> gdn.apply T=8): zero-pad each layer's [dt, ...] slice into [8, ...] scratch.
            const axera_cmm * pd[3] = { &PACKED8_DELTA_U, &PACKED8_DELTA_K, &PACKED8_DELTA_G };
            static const char * PNM[3] = { "pu", "pk", "pg" };
            for (int k = 0; k < 3; ++k) {
                if (!COMMIT_PAD_DELTA[k] || COMMIT_PAD_DELTA[k]->size < dst_b[k]) {
                    COMMIT_PAD_DELTA[k] = axera_cmm_alloc(dst_b[k]);
                }
                const size_t src_lb = src_b[k] / (size_t) ng;
                const size_t dst_lb = dst_b[k] / (size_t) ng;
                const size_t copy_b = std::min(src_lb, dst_lb);
                char *       sbase  = (char *) (*pd[k])->vir + bank_idx * src_b[k];
                char *       dbase  = (char *) COMMIT_PAD_DELTA[k]->vir;
                (*pd[k])->invalidate(sbase, src_b[k]);
                for (int l = 0; l < ng; ++l) {
                    char * dl = dbase + (size_t) l * dst_lb;
                    memcpy(dl, sbase + (size_t) l * src_lb, copy_b);
                    if (dst_lb > copy_b) {
                        memset(dl + copy_b, 0, dst_lb - copy_b);
                    }
                }
                COMMIT_PAD_DELTA[k]->flush(dbase, dst_b[k]);
                app.in[app.k->input(PNM[k])] = axera_io(COMMIT_PAD_DELTA[k], dst_b[k]);
            }
        }
    } else {
        app.in[app.k->input("pu")] = axera_io(sv.delta[sv.dset][0], app.k->in_bytes("pu"));
        app.in[app.k->input("pk")] = axera_io(sv.delta[sv.dset][1], app.k->in_bytes("pk"));
        app.in[app.k->input("pg")] = axera_io(sv.delta[sv.dset][2], app.k->in_bytes("pg"));
    }
    *(int32_t *) VNPREV->vir = acc;
    VNPREV->flush();
    {
        axera_timer ta("slot gdn apply");
        app.k->run(app.in, app.out, "slot gdn apply");
    }
    slot_restore_conv(slot, acc);
    if (sv.ver_t0 >= 0) {
        slot_last_t[(size_t) slot] = sv.ver_t0 + acc - 1;
    }
    sv.ver_c0                = -1;
    sv.ver_n                 = 0;
    sv.ver_stride            = 0;
    sv.ver_delta_t           = 0;
    sv.ver_snap_t            = 0;
    sv.ver_t0                = -1;
    sv.ver_packed            = false;
    slot_cell[(size_t) slot] = target_cell;
}

void qwen38_27b::slot_free_pages(int slot) {
    if (slot < 0 || slot >= bdec_max_slots) {
        return;
    }
    for (int32_t phys : slot_pages[(size_t) slot]) {
        if (phys >= 0 && phys < (int32_t) page_owner.size() && page_owner[(size_t) phys] == (int8_t) slot) {
            page_owner[(size_t) phys] = -1;
        }
    }
    slot_pages[(size_t) slot].clear();
    slot_cell[(size_t) slot]           = -1;
    slot_last_t[(size_t) slot]         = -1;
    slot_ver[(size_t) slot].ver_c0      = -1;
    slot_ver[(size_t) slot].ver_n       = 0;
    slot_ver[(size_t) slot].ver_stride  = 0;
    slot_ver[(size_t) slot].ver_delta_t = 0;
    slot_ver[(size_t) slot].ver_snap_t  = 0;
    slot_ver[(size_t) slot].ver_t0      = -1;
    slot_ver[(size_t) slot].ver_packed  = false;
}

void qwen38_27b::slot_reset_all_pages() {
    for (int s = 0; s < bdec_max_slots; ++s) {
        slot_pages[(size_t) s].clear();
        slot_cell[(size_t) s]           = -1;
        slot_last_t[(size_t) s]         = -1;
        slot_ver[(size_t) s].ver_c0      = -1;
        slot_ver[(size_t) s].ver_n       = 0;
        slot_ver[(size_t) s].ver_stride  = 0;
        slot_ver[(size_t) s].ver_delta_t = 0;
        slot_ver[(size_t) s].ver_snap_t  = 0;
        slot_ver[(size_t) s].ver_t0      = -1;
        slot_ver[(size_t) s].ver_packed  = false;
    }
    page_owner.assign((size_t) kv_pool_pages, -1);
}

bool qwen38_27b::slot_ensure_pages(int slot, int need_pages) {
    auto & sp = slot_pages[(size_t) slot];
    if ((int) sp.size() >= need_pages) {
        return true;
    }
    const int add = need_pages - (int) sp.size();
    const int cap = (int) page_owner.size();
    // 1. Prefer extending contiguously immediately after the slot's current last page.
    if (!sp.empty()) {
        const int start = sp.back() + 1;
        if (start + add <= cap) {
            bool ok = true;
            for (int k = 0; k < add; ++k) {
                if (page_owner[(size_t) (start + k)] != -1) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                for (int k = 0; k < add; ++k) {
                    page_owner[(size_t) (start + k)] = (int8_t) slot;
                    sp.push_back(start + k);
                }
                return true;
            }
        }
    }
    // 2. First-fit contiguous run of length add.
    int run_start = -1;
    int run_len   = 0;
    for (int p = 0; p < cap; ++p) {
        if (page_owner[(size_t) p] == -1) {
            if (run_len == 0) {
                run_start = p;
            }
            if (++run_len == add) {
                for (int k = 0; k < add; ++k) {
                    page_owner[(size_t) (run_start + k)] = (int8_t) slot;
                    sp.push_back(run_start + k);
                }
                return true;
            }
        } else {
            run_len = 0;
        }
    }
    // 3. Fallback: two-pass scattered allocation (no temporary heap allocation).
    int free_cnt = 0;
    for (int p = 0; p < cap && free_cnt < add; ++p) {
        if (page_owner[(size_t) p] == -1) {
            ++free_cnt;
        }
    }
    if (free_cnt < add) {
        return false;
    }
    int taken = 0;
    for (int p = 0; p < cap && taken < add; ++p) {
        if (page_owner[(size_t) p] == -1) {
            page_owner[(size_t) p] = (int8_t) slot;
            sp.push_back(p);
            ++taken;
        }
    }
    return true;
}

void qwen38_27b::on_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) {
    if (!bdec.k) {
        return;
    }
    if (seq_id < 0 && p0 <= 0 && p1 < 0) {
        slot_reset_all_pages();
        dflash_bridge_seq_rm(0, -1);
    } else if (seq_id >= 0 && seq_id < bdec_max_slots && p0 <= 0 && p1 < 0) {
        slot_free_pages((int) seq_id);
        dflash_bridge_seq_rm(0, seq_id);
    }
}

void qwen38_27b::on_seq_keep(int32_t seq_id) {
    if (!bdec.k) {
        return;
    }
    for (int s = 0; s < bdec_max_slots; ++s) {
        if (s != seq_id) {
            slot_free_pages(s);
            dflash_bridge_seq_rm(0, s);
        }
    }
}

void qwen38_27b::slot_run_verify_group(ver_group_t & vg, int n_active, const int * slots, const int64_t * c0s,
                                       const int * ns, const float * const * xfs, size_t xf_nb1,
                                       const int32_t * const * p4s, float * const * h_outs, bool write_h,
                                       ggml_bf16_t * bf16_dst) {
    const int S    = vg.S;
    const int rows = vg.slot_rows > 0 ? vg.slot_rows : df_ver_rows;
    const int tot  = S * rows;
    const int axes = (int) (vg.c.k->in_bytes("position_ids") / ((size_t) tot * sizeof(int32_t)));

    auto * vx    = (ggml_bf16_t *) vg.X->vir;
    auto * pid   = (int32_t *) vg.PIDS->vir;
    auto * loc   = (int32_t *) vg.LOC->vir;
    auto * msl   = (int32_t *) vg.SLOTS->vir;
    auto * npv   = (int32_t *) vg.NPREV->vir;
    auto * ip    = (int32_t *) vg.INDPTR->vir;
    auto * idx   = (int32_t *) BINDICES->vir;
    auto * vlen  = (int32_t *) vg.VLEN->vir;
    auto * dprev = vg.is_packed ? (int32_t *) vg.D_PREV_BANK->vir : nullptr;
    auto * dnew  = vg.is_packed ? (int32_t *) vg.D_NEW_BANK->vir : nullptr;
    auto * sbank = vg.is_packed ? (int32_t *) vg.SNAP_BANK->vir : nullptr;

    // Layout B safety: if this packed verify kernel uses a different delta_t/snap_t pool stride than
    // a live pending packed slot, commit in-batch slots and spill off-batch slots before reusing PACKED8_*.
    // In Layout A (delta_t==8, snap_t==10 on both ver8 and ver8x4), this condition is always false (zero overhead).
    if (vg.is_packed) {
        bool need_layout_switch = false;
        for (int os = 0; os < bdec_max_slots; ++os) {
            const auto & osv = slot_ver[(size_t) os];
            if (osv.ver_c0 >= 0 && osv.ver_packed &&
                ((osv.ver_delta_t > 0 && osv.ver_delta_t != vg.delta_t) ||
                 (osv.ver_snap_t > 0 && osv.ver_snap_t != vg.snap_t))) {
                need_layout_switch = true;
                break;
            }
        }
        if (need_layout_switch) {
            for (int s = 0; s < n_active; ++s) {
                const int    slot = slots[s];
                const auto & sv   = slot_ver[(size_t) slot];
                if (sv.ver_c0 >= 0 && sv.ver_packed &&
                    ((sv.ver_delta_t > 0 && sv.ver_delta_t != vg.delta_t) ||
                     (sv.ver_snap_t > 0 && sv.ver_snap_t != vg.snap_t))) {
                    slot_commit_verify(slot, c0s[s]);
                }
            }
            for (int os = 0; os < bdec_max_slots; ++os) {
                const auto & osv = slot_ver[(size_t) os];
                if (osv.ver_c0 >= 0 && osv.ver_packed &&
                    ((osv.ver_delta_t > 0 && osv.ver_delta_t != vg.delta_t) ||
                     (osv.ver_snap_t > 0 && osv.ver_snap_t != vg.snap_t))) {
                    slot_spill_packed_to_unpacked(os);
                }
            }
        }
    }

    int page_cursor = 0;
    const int max_bidx = (int) (BINDICES->size / sizeof(int32_t));
    ip[0]           = 0;
    for (int s = 0; s < n_active; ++s) {
        const int     slot = slots[s];
        const int64_t c0   = c0s[s];
        const int     n    = ns[s];
        if (!vg.is_packed) {
            ensure_slot_ver(slot);
        }
        auto & sv = slot_ver[(size_t) slot];
        if (sv.ver_c0 >= 0) {
            const int  npre_cand = (int) (c0 - sv.ver_c0);
            // ver16x4 explicitly replays nprev in 0..8 branchlessly over shared s16 DELTA_T=8 / SNAP_T=10 pools.
            const int  max_npre_in_kernel = (S == 16 && vg.delta_t >= 8) ? vg.delta_t : rows;
            const bool layout_mismatch = sv.ver_packed != vg.is_packed ||
                                         (sv.ver_delta_t > 0 && sv.ver_delta_t != vg.delta_t) ||
                                         (sv.ver_snap_t > 0 && sv.ver_snap_t != vg.snap_t) ||
                                         npre_cand > max_npre_in_kernel;
            if (layout_mismatch) {
                slot_commit_verify(slot, c0);
            }
        }
        int       npre = 0;
        const int pset = sv.dset;
        if (sv.ver_c0 >= 0) {
            npre = (int) (c0 - sv.ver_c0);
            GGML_ASSERT(npre >= 1 && npre <= sv.ver_n);
            if (!vg.in_kernel_conv) {
                slot_restore_conv(slot, npre);
            }
            sv.dset ^= 1;
        }
        msl[s]  = slot;
        npv[s]  = npre;
        vlen[s] = (int32_t) c0;

        const auto & sp = slot_pages[(size_t) slot];
        const int    np = (int) ((c0 + PG - 1) / PG);
        if (np > (int) sp.size() || page_cursor + np > max_bidx) {
            GGML_ABORT("axera qwen38_27b: verify_group BINDICES overflow (slot=%d np=%d sp=%zu cursor=%d max=%d)\n",
                       slot, np, sp.size(), page_cursor, max_bidx);
        }
        for (int p = 0; p < np; ++p) {
            idx[page_cursor++] = sp[(size_t) p];
        }
        ip[s + 1] = page_cursor;

        for (int r = 0; r < rows; ++r) {
            const int     gr = s * rows + r;
            const int     rr = std::min(r, n - 1);
            const int64_t c  = c0 + rr;
            for (int a = 0; a < axes; ++a) {
                pid[a * tot + gr] = p4s[s][(size_t) rr * 4 + std::min(a, 3)];
            }
            if (r < n) {
                loc[2 * gr]     = sp[(size_t) (c / PG)];
                loc[2 * gr + 1] = (int32_t) (c % PG);
            } else {
                loc[2 * gr]     = kv_scratch_page;
                loc[2 * gr + 1] = gr % PG;
            }
        }

        if (vg.is_packed) {
            GGML_ASSERT(slot < vg.packed_max_slots);
            dprev[s] = 2 * slot + pset;
            dnew[s]  = 2 * slot + sv.dset;
            sbank[s] = slot;
        } else {
            for (int k = 0; k < 3; ++k) {
                vg.c.in[vg.in_d[s][k]] = axera_io(sv.delta[sv.dset][k], vg.b_d[s][k]);
                vg.c.in[vg.in_p[s][k]] = axera_io(sv.delta[pset][k], vg.b_p[s][k]);
                vg.c.in[vg.in_s[s][k]] = axera_io(sv.snap[k], vg.b_s[s][k]);
            }
            if (sv.vtaps && vg.in_taps[s] >= 0) {
                vg.c.in[vg.in_taps[s]] = axera_io(sv.vtaps, vg.b_taps[s]);
            }
        }
    }
    if (n_active >= 2) {
        axera_host_pool().run(n_active, [&](int64_t s) {
            const int     n    = ns[s];
            ggml_bf16_t * vx_s = vx + (size_t) (s * rows) * H;
            for (int r = 0; r < n; ++r) {
                ggml_fp32_to_bf16_row((const float *) ((const char *) xfs[s] + (size_t) r * xf_nb1), vx_s + (size_t) r * H, H);
            }
            for (int r = n; r < rows; ++r) {
                memcpy(vx_s + (size_t) r * H, vx_s + (size_t) (n - 1) * H, (size_t) H * sizeof(ggml_bf16_t));
            }
        });
    } else if (n_active == 1) {
        const int n = ns[0];
        for (int r = 0; r < n; ++r) {
            ggml_fp32_to_bf16_row((const float *) ((const char *) xfs[0] + (size_t) r * xf_nb1), vx + (size_t) r * H, H);
        }
        for (int r = n; r < rows; ++r) {
            memcpy(vx + (size_t) r * H, vx + (size_t) (n - 1) * H, (size_t) H * sizeof(ggml_bf16_t));
        }
    }
    if (n_active < S) {
        int pad_slot = bdec_max_slots - 1;
        for (int p = bdec_max_slots - 1; p >= 0; --p) {
            if (slot_cell[(size_t) p] < 0) {
                pad_slot = p;
                break;
            }
        }
        if (!vg.is_packed) {
            ensure_slot_ver(pad_slot);
        }
        auto & psv = slot_ver[(size_t) pad_slot];
        for (int s = n_active; s < S; ++s) {
            msl[s]    = pad_slot;
            npv[s]    = 0;
            vlen[s]   = 0;
            ip[s + 1] = page_cursor;
            for (int r = 0; r < rows; ++r) {
                const int gr = s * rows + r;
                memcpy(vx + (size_t) gr * H, vx, (size_t) H * sizeof(ggml_bf16_t));
                for (int a = 0; a < axes; ++a) {
                    pid[a * tot + gr] = 0;
                }
                loc[2 * gr]     = kv_scratch_page;
                loc[2 * gr + 1] = gr % PG;
            }
            if (vg.is_packed) {
                dprev[s] = 0;
                dnew[s]  = 0;
                sbank[s] = 0;
            } else {
                for (int k = 0; k < 3; ++k) {
                    vg.c.in[vg.in_d[s][k]] = axera_io(psv.delta[0][k], vg.b_d[s][k]);
                    vg.c.in[vg.in_p[s][k]] = axera_io(psv.delta[0][k], vg.b_p[s][k]);
                    vg.c.in[vg.in_s[s][k]] = axera_io(psv.snap[k], vg.b_s[s][k]);
                }
                if (psv.vtaps && vg.in_taps[s] >= 0) {
                    vg.c.in[vg.in_taps[s]] = axera_io(psv.vtaps, vg.b_taps[s]);
                }
            }
        }
    }
    if (vg.is_packed) {
        *(int32_t *) vg.ACTIVE_SLOTS->vir = n_active;
        vg.ACTIVE_SLOTS->flush();
        vg.D_PREV_BANK->flush();
        vg.D_NEW_BANK->flush();
        vg.SNAP_BANK->flush();
    }
    int tap_slots_total = 0;
    int embed_slot      = -1;
    prepare_ver_tap_slots(vg, tap_slots_total, embed_slot);

    bool run_fused_fc = false;
    if (vg.has_fused_fc) {
        if (!vg.fc_banks_bound) {
            dflash_fc_banks_cmm fcb{};
            if (dflash_bridge_get_fc_banks(&fcb) &&
                fcb.w_bytes == vg.b_fc_w && fcb.s_bytes == vg.b_fc_s && fcb.z_bytes == vg.b_fc_z) {
                auto * wc = (const ggml_backend_axera_buffer_context *) fcb.w_cmm;
                auto * sc = (const ggml_backend_axera_buffer_context *) fcb.s_cmm;
                auto * zc = (const ggml_backend_axera_buffer_context *) fcb.z_cmm;
                vg.c.in[vg.in_fc_w] = axera_io(wc, fcb.w_vir, vg.b_fc_w);
                vg.c.in[vg.in_fc_s] = axera_io(sc, fcb.s_vir, vg.b_fc_s);
                vg.c.in[vg.in_fc_z] = axera_io(zc, fcb.z_vir, vg.b_fc_z);
                vg.fc_banks_bound   = true;
            }
        }
        run_fused_fc = vg.fc_banks_bound && dflash_zero_copy && !dflash_zc_layers.empty();
        if (run_fused_fc && embed_slot >= 0 && vg.TAPS_ALL) {
            ggml_bf16_t * dst_slot = (ggml_bf16_t *) vg.TAPS_ALL->vir + (size_t) embed_slot * (size_t) tot * H;
            memcpy(dst_slot, vx, (size_t) (n_active * rows) * H * sizeof(ggml_bf16_t));
            vg.TAPS_ALL->flush(dst_slot, (size_t) (n_active * rows) * H * sizeof(ggml_bf16_t));
        }
        *(int32_t *) vg.DO_FC->vir = run_fused_fc ? 1 : 0;
        vg.DO_FC->flush();
    }

    for (const axera_cmm * b : { &vg.X, &vg.PIDS, &vg.SLOTS, &vg.NPREV, &vg.INDPTR, &vg.VLEN, &vg.LOC }) {
        (*b)->flush();
    }
    if (page_cursor > 0) {
        BINDICES->flush(BINDICES->vir, std::min<size_t>(BINDICES->size, std::max<size_t>(64, (size_t) page_cursor * sizeof(int32_t))));
    }
    {
        const char * lbl = (S == 16 && rows == 4) ? "layers (slot verify 16x4)" :
                           S == 16 ? "layers (slot verify 16x8)" :
                           (S == 8 && rows == 4) ? "layers (slot verify 8x4)" :
                           S == 8 ? "layers (slot verify 8x8)" :
                           S == 4 ? "layers (slot verify 4x8)" :
                           S == 2 ? "layers (slot verify 2x8)" : "layers (slot verify 1x8)";
        axera_timer  tv(lbl);
        if (vg.is_1blk) {
            const int    kv_in = vg.in_kv_1blk;
            const size_t kv_b_ = vg.b_kv_1blk;
            for (int bi = 0; bi < na; ++bi) {
                *(int32_t *) vg.BLK->vir = bi;
                vg.BLK->flush();
                vg.c.in[kv_in] = kv_io(bi, kv_b_);
                vg.c.k->run(vg.c.in, vg.c.out, lbl);
            }
        } else {
            vg.c.k->run(vg.c.in, vg.c.out, lbl);
        }
    }

    const ggml_bf16_t * out_bf16  = nullptr;
    const size_t        act_bytes = (size_t) (n_active * rows) * H * sizeof(ggml_bf16_t);
    if (write_h || bf16_dst != nullptr) {
        (*vg.out)->invalidate((*vg.out)->vir, act_bytes);
        out_bf16 = (const ggml_bf16_t *) (*vg.out)->vir;
        if (bf16_dst != nullptr) {
            memcpy(bf16_dst, out_bf16, act_bytes);
        }
    }
    if (run_fused_fc && vg.CTX_RAW_OUT) {
        vg.CTX_RAW_OUT->invalidate(vg.CTX_RAW_OUT->vir, act_bytes);
    }
    for (int s = 0; s < n_active; ++s) {
        const int     slot = slots[s];
        const int64_t c0   = c0s[s];
        const int     n    = ns[s];
        auto &        sv   = slot_ver[(size_t) slot];
        if (write_h && h_outs[s] != nullptr) {
            for (int r = 0; r < n; ++r) {
                ggml_bf16_to_fp32_row(out_bf16 + (size_t) (s * rows + r) * H, h_outs[s] + (size_t) r * H, H);
            }
        }
        if (run_fused_fc && vg.CTX_RAW_OUT) {
            const auto * ctx_s = (const uint16_t *) vg.CTX_RAW_OUT->vir + (size_t) (s * rows) * H;
            dflash_bridge_publish_ctx_raw(ctx_s, n, H, slot);
        } else if (!vg.is_packed && dflash_zero_copy && !dflash_zc_layers.empty() && sv.vtaps) {
            if (embed_slot >= 0) {
                ggml_bf16_t * dst_slot = (ggml_bf16_t *) sv.vtaps->vir + (size_t) embed_slot * (size_t) rows * H;
                memcpy(dst_slot, vx + (size_t) (s * rows) * H, (size_t) n * H * sizeof(ggml_bf16_t));
                sv.vtaps->flush(dst_slot, (size_t) n * H * sizeof(ggml_bf16_t));
            }
            dflash_tap_cmm desc{};
            desc.cmm_ctx     = sv.vtaps.get();
            desc.vir         = sv.vtaps->vir;
            desc.phy         = sv.vtaps->phy_of(sv.vtaps->vir);
            desc.bytes       = (uint32_t) sv.vtaps->size;
            desc.tap_slots   = tap_slots_total;
            desc.rows_stride = rows;
            desc.valid_rows  = n;
            desc.row0        = 0;
            desc.hidden      = H;
            dflash_bridge_publish_vtaps(desc, slot);
        }
        slot_cell[(size_t) slot] = c0;
        sv.ver_c0                = c0;
        sv.ver_n                 = n;
        sv.ver_stride            = rows;
        sv.ver_delta_t           = vg.delta_t;
        sv.ver_snap_t            = vg.snap_t;
        sv.ver_t0                = p4s[s][0];
        sv.snap_contig           = vg.snap_contig;
        sv.ver_packed            = vg.is_packed;
    }
}

// a new sequence (a batch starting at cell 0) gets its slot's state / conv rows zeroed
void qwen38_27b::slot_zero(const std::vector<int> & slots) {
    axera_timer tz("slot zero");
    const int  nc = 8;  // the 151 MB state pool in 4 KiB-aligned chunks
    for (const int slot : slots) {
        const size_t st_bytes = (size_t) ng * st_b;
        const size_t ch       = ((st_bytes + nc - 1) / nc + 4095) & ~size_t(4095);
        axera_host_pool().run((int64_t) nc, [&](int64_t sub) {
            const size_t off = (size_t) sub * ch;
            if (off < st_bytes) {
                memset((char *) SLOT_ST[0]->vir + (size_t) slot * st_bytes + off, 0, std::min(ch, st_bytes - off));
            }
        });
        for (int k = 1; k < 4; ++k) {
            const size_t bytes = (size_t) ng * part(k);
            memset((char *) SLOT_ST[k]->vir + (size_t) slot * bytes, 0, bytes);
        }
        for (int k = 0; k < 4; ++k) {
            const size_t bytes = (size_t) ng * part(k);
            SLOT_ST[k]->flush((char *) SLOT_ST[k]->vir + (size_t) slot * bytes, bytes);
        }
    }
}

// a slot's 48 layers of all four pools to / from the adapter's original single-sequence pools (ST, CQ, CK, CV of the
// gdn_state base): it brackets the one path that still runs a shipped whole-model kernel for a multi-slot sequence
// (a single long prompt, see compute_multi)
void qwen38_27b::slot_copy_state(int slot, bool to_single) {
    axera_timer tm(to_single ? "slot state (to single)" : "slot state (from single)");
    for (int k = 0; k < 4; ++k) {
        const axera_cmm & src = to_single ? SLOT_ST[k] : pool(k);   // the single-sequence pools: the whole pool
        const axera_cmm & dst = to_single ? pool(k) : SLOT_ST[k];   // the slot pools: this slot's part
        const size_t     bytes = (size_t) ng * part(k);
        char *           s = (char *) src->vir + (to_single ? (size_t) slot * bytes : 0);
        char *           d = (char *) dst->vir + (to_single ? 0 : (size_t) slot * bytes);
        src->invalidate(s, bytes);
        memcpy(d, s, bytes);
        dst->flush(d, bytes);
    }
    state_zero = false;
    cur_set    = -1;
    bind_state();
}

// one decode step for n <= 8 requests: their rows xb [n][H] bf16 through the 16 block calls of decode.batch
// one decode step for n <= 8 requests: their rows through the 16 block calls of decode.batch
void qwen38_27b::batch_decode_chunk(int n, const int * slots, const int64_t * cells,
                                    const float * xf, size_t xf_nb1, const int32_t * p4, float * h_out, bool write_h) {
    auto * bx = (ggml_bf16_t *) BX->vir;  // convert F32 -> BF16 directly into BX->vir (zero heap alloc / double copy)
    if (n >= 2) {
        axera_host_pool().run(n, [&](int64_t r) {
            ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) r * xf_nb1), bx + (size_t) r * H, H);
        });
    } else if (n == 1) {
        ggml_fp32_to_bf16_row(xf, bx, H);
    }
    if (n < bdec_rows) {
        memset(bx + (size_t) n * H, 0, (size_t) (bdec_rows - n) * H * sizeof(ggml_bf16_t));
    }
    BX->flush(BX->vir, (size_t) bdec_rows * H * sizeof(ggml_bf16_t));
    auto * bp = (int32_t *) BPOS->vir;  // position_ids [3][8]
    memset(bp, 0, (size_t) 3 * bdec_rows * sizeof(int32_t));
    for (int r = 0; r < n; ++r) {
        for (int a = 0; a < 3; ++a) {
            bp[(size_t) a * bdec_rows + r] = p4[(size_t) r * 4 + a];
        }
    }
    BPOS->flush(BPOS->vir, (size_t) 3 * bdec_rows * sizeof(int32_t));
    *(int32_t *) BREQ->vir = n;
    BREQ->flush(BREQ->vir, sizeof(int32_t));
    auto * bsl = (int32_t *) BSLOTS->vir;
    auto * bip = (int32_t *) BINDPTR->vir;
    auto * bid = (int32_t *) BINDICES->vir;
    auto * bvl = (int32_t *) BVLEN->vir;
    auto * bcl = (int32_t *) BCLOC->vir;
    int32_t cur = 0;
    const int max_bdec_idx = (int) (BINDICES->size / sizeof(int32_t));
    bip[0]      = 0;
    for (int r = 0; r < bdec_rows; ++r) {
        if (r < n) {
            const auto &  sp    = slot_pages[(size_t) slots[r]];
            const int64_t c     = cells[r];
            const int64_t pages = (c + PG - 1) / PG;
            bsl[r]              = slots[r];
            if (pages > (int64_t) sp.size() || cur + pages > max_bdec_idx) {
                GGML_ABORT("axera qwen38_27b: batch_decode BINDICES overflow (slot=%d pages=%lld sp=%zu cursor=%d max=%d)\n",
                           slots[r], (long long) pages, sp.size(), cur, max_bdec_idx);
            }
            for (int64_t p = 0; p < pages; ++p) {  // the request's history pages
                bid[cur++] = sp[(size_t) p];
            }
            bip[r + 1]     = cur;
            bvl[r]         = (int32_t) c;  // valid_kv_len: the cells of history before this batch's row
            bcl[r * 2 + 0] = sp[(size_t) (c / PG)];
            bcl[r * 2 + 1] = (int32_t) (c % PG);
        } else {  // padding rows: routed to dedicated scratch page
            bsl[r]         = 0;
            bip[r + 1]     = cur;
            bvl[r]         = 0;
            bcl[r * 2 + 0] = kv_scratch_page;
            bcl[r * 2 + 1] = r % PG;
        }
    }
    BSLOTS->flush(BSLOTS->vir, (size_t) bdec_rows * sizeof(int32_t));
    BINDPTR->flush(BINDPTR->vir, (size_t) (bdec_rows + 1) * sizeof(int32_t));
    if (cur > 0) {
        BINDICES->flush(BINDICES->vir, (size_t) cur * sizeof(int32_t));
    }
    BVLEN->flush(BVLEN->vir, (size_t) bdec_rows * sizeof(int32_t));
    BCLOC->flush(BCLOC->vir, (size_t) bdec_rows * 2 * sizeof(int32_t));
    if (bdec_is_1blk) {
        const int    kv_i = bdec.k->find_input("paged_kv_cache");
        const size_t kv_b = bdec.k->in_bytes("paged_kv_cache");
        for (int b = 0; b < na; ++b) {  // one attention layer per block: 16 calls, one per block
            *(int32_t *) BBLK->vir = b;
            BBLK->flush();
            bdec.in[kv_i] = kv_io(b, kv_b);
            bdec.k->run(bdec.in, bdec.out, "batch decode (1blk)");
        }
    } else {
        bdec.k->run(bdec.in, bdec.out, "batch decode");
    }
    for (int r = 0; r < n; ++r) {
        slot_cell[(size_t) slots[r]] = cells[r] + 1;  // the slot's next cell
    }
    if (write_h) {
        BX->invalidate(BX->vir, (size_t) n * H * sizeof(ggml_bf16_t));
        const auto * ob = (const ggml_bf16_t *) BX->vir;
        for (int r = 0; r < n; ++r) {
            ggml_bf16_to_fp32_row(ob + (size_t) r * H, h_out + (size_t) r * H, H);
        }
    }
}

// one ragged page: each request's rows packed consecutively, its history pages and per-row cache locations
void qwen38_27b::mixed_step_chunk(mstep_t & ms, const std::vector<mstep_req> & reqs,
                                  const float * xf, size_t xf_nb1, const int32_t * p4, const std::vector<int> & out_rows,
                                  float * h_out) {
    const int n_req = (int) reqs.size();
    const int rows  = ms.rows;
    const int axes  = (int) (ms.c.k->in_bytes("position_ids") / ((size_t) rows * sizeof(int32_t)));
    auto *    mx    = (ggml_bf16_t *) ms.X->vir;
    auto *    pid   = (int32_t *) ms.PIDS->vir;
    auto *    qo    = (int32_t *) ms.QO->vir;
    auto *    msl   = (int32_t *) ms.SLOTS->vir;
    auto *    ip    = (int32_t *) ms.INDPTR->vir;
    auto *    idx   = (int32_t *) BINDICES->vir;
    auto *    vlen  = (int32_t *) ms.VLEN->vir;
    auto *    loc   = (int32_t *) ms.LOC->vir;
    {
        std::vector<int> zs;  // a request starting at cell 0 begins a new sequence
        for (const auto & rq : reqs) {
            if (rq.c0 == 0) {
                zs.push_back(rq.slot);
                if (dflash_zero_copy) {
                    dflash_bridge_begin_slot(rq.slot);
                }
            }
        }
        if (!zs.empty()) {
            slot_zero(zs);
        }
    }
    int row_cursor = 0, page_cursor = 0;
    const int max_bidx = (int) (BINDICES->size / sizeof(int32_t));
    qo[0]          = 0;
    ip[0]          = 0;
    int32_t seq_ids[16];
    int32_t row_begs[16];
    int32_t row_lens[16];
    int     gr_of_lr[512];
    GGML_ASSERT(rows <= 512);
    for (int i = 0; i < n_req; ++i) {
        const auto & rq = reqs[(size_t) i];
        msl[i]          = rq.slot;
        vlen[i]         = (int32_t) rq.c0;  // history = everything before c0
        seq_ids[i]      = rq.slot;
        row_begs[i]     = row_cursor;
        row_lens[i]     = rq.len;
        const auto & sp = slot_pages[(size_t) rq.slot];
        const int    np = (int) ((rq.c0 + PG - 1) / PG);
        if (np > (int) sp.size() || page_cursor + np > max_bidx) {
            GGML_ABORT("axera qwen38_27b: mixed_step BINDICES overflow (slot=%d np=%d sp=%zu cursor=%d max=%d)\n",
                       rq.slot, np, sp.size(), page_cursor, max_bidx);
        }
        for (int p = 0; p < np; ++p) {
            idx[page_cursor++] = sp[(size_t) p];
        }
        ip[i + 1] = page_cursor;
        for (int r = 0; r < rq.len; ++r) {  // the request's rows, packed consecutively
            const int     gr = rq.r0 + r;
            const int     lr = row_cursor + r;
            const int64_t c  = rq.c0 + r;
            gr_of_lr[lr]     = gr;
            for (int a = 0; a < axes; ++a) {
                pid[(size_t) a * rows + lr] = p4[(size_t) gr * 4 + std::min(a, 3)];
            }
            loc[2 * lr]     = sp[(size_t) (c / PG)];
            loc[2 * lr + 1] = (int32_t) (c % PG);
        }
        row_cursor += rq.len;
        qo[i + 1]  = row_cursor;
    }
    if (row_cursor > 0) {
        axera_host_pool().run(row_cursor, [&](int64_t lr) {
            ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) gr_of_lr[lr] * xf_nb1),
                                  mx + (size_t) lr * H, H);
        });
    }
    for (int i = n_req; i < ms.cap; ++i) {  // padding requests: no rows, no pages
        msl[i]     = 0;
        vlen[i]    = 0;
        qo[i + 1]  = row_cursor;
        ip[i + 1]  = page_cursor;
    }
    if (row_cursor < rows) {  // the padding rows' x / positions zeroed; KV writes routed to scratch page
        memset(mx + (size_t) row_cursor * H, 0, (size_t) (rows - row_cursor) * H * sizeof(ggml_bf16_t));
        for (int a = 0; a < axes; ++a) {
            memset(pid + (size_t) a * rows + row_cursor, 0, (size_t) (rows - row_cursor) * sizeof(int32_t));
        }
        for (int lr = row_cursor; lr < rows; ++lr) {
            loc[2 * lr]     = kv_scratch_page;
            loc[2 * lr + 1] = lr % PG;
        }
    }
    *(int32_t *) ms.REQ->vir = n_req;
    int max_taps   = 0;
    int embed_slot = -1;
    if (ms.has_taps && VTAP_SLOT) {
        max_taps  = (int) (ms.TAPS->size / ((size_t) rows * H * sizeof(ggml_bf16_t))) - 1;
        auto * ts = (int32_t *) VTAP_SLOT->vir;
        for (int il = 0; il < L; ++il) {
            ts[il] = max_taps;
        }
        if (dflash_zero_copy && !dflash_zc_layers.empty()) {
            for (int k = 0; k < (int) dflash_zc_layers.size() && k < max_taps; ++k) {
                const int il = dflash_zc_layers[(size_t) k];
                if (il >= 0 && il < L) {
                    ts[il] = k;
                } else if (il < 0) {
                    embed_slot = k;
                }
            }
        }
        VTAP_SLOT->flush();
        if (dflash_zero_copy && embed_slot >= 0) {
            ggml_bf16_t * dst_slot = (ggml_bf16_t *) ms.TAPS->vir + (size_t) embed_slot * (size_t) rows * H;
            memcpy(dst_slot, mx, (size_t) row_cursor * H * sizeof(ggml_bf16_t));
            ms.TAPS->flush(dst_slot, (size_t) row_cursor * H * sizeof(ggml_bf16_t));
        }
    }
    for (const axera_cmm * b : { &ms.X, &ms.PIDS, &ms.QO, &ms.REQ, &ms.SLOTS, &ms.INDPTR, &ms.VLEN, &ms.LOC }) {
        (*b)->flush();
    }
    if (page_cursor > 0) {
        BINDICES->flush(BINDICES->vir, (size_t) page_cursor * sizeof(int32_t));
    }
    {
        const char * tag = ms.has_taps ? "layers (mixed step t128 dflash)" :
                           rows == 128 ? "layers (mixed step t128)" : "layers (mixed step)";
        axera_timer tm(tag);
        if (ms.is_1blk) {
            const int    kv_i = ms.c.k->find_input("paged_kv_cache");
            const size_t kv_b = ms.c.k->in_bytes("paged_kv_cache");
            for (int b = 0; b < na; ++b) {  // one call per block
                *(int32_t *) ms.BLK->vir = b;
                ms.BLK->flush();
                ms.c.in[kv_i] = kv_io(b, kv_b);
                ms.c.k->run(ms.c.in, ms.c.out, tag);
            }
        } else {
            ms.c.k->run(ms.c.in, ms.c.out, tag);
        }
    }
    ms.OUT->invalidate(ms.OUT->vir, (size_t) row_cursor * H * sizeof(ggml_bf16_t));
    const auto * ob = (const ggml_bf16_t *) ms.OUT->vir;
    for (int i = 0; i < n_req; ++i) {
        const auto & rq = reqs[(size_t) i];
        for (size_t oi = 0; oi < out_rows.size(); ++oi) {
            if (out_rows[oi] >= rq.r0 && out_rows[oi] < rq.r0 + rq.len) {
                const int lr = row_begs[i] + (out_rows[oi] - rq.r0);
                ggml_bf16_to_fp32_row(ob + (size_t) lr * H, h_out + oi * H, H);
            }
        }
        slot_cell[(size_t) rq.slot] = rq.c0 + rq.len;
    }
    if (ms.has_taps && dflash_zero_copy && !dflash_zc_layers.empty() && !dflash_bridge_skip_prefill_taps()) {
        dflash_tap_cmm desc{};
        desc.cmm_ctx     = ms.TAPS.get();
        desc.vir         = ms.TAPS->vir;
        desc.phy         = ms.TAPS->phy_of(ms.TAPS->vir);
        desc.bytes       = (uint32_t) ms.c.k->in_bytes("dflash_taps");
        desc.tap_slots   = max_taps + 1;
        desc.rows_stride = rows;
        desc.valid_rows  = row_cursor;
        desc.row0        = 0;
        desc.hidden      = H;
        dflash_bridge_stage_prefill_mixed(desc, row_cursor, seq_ids, row_begs, row_lens, n_req);
    }
}

// a graph batch of -np > 1: its rows (one sequence each) through the batch decode, the mixed step or the shipped
// prefill (a single long prompt), then the head
ggml_status qwen38_27b::compute_multi(ggml_cgraph * g, const ggml_tensor * x0, const ggml_tensor * inp_pos,
                                      ggml_tensor * logits, int T) {
    static const bool multi_debug = env_int("GGML_AXERA_MULTI_DEBUG", 0) != 0;
    if (multi_debug) {
        GGML_LOG_INFO("axera qwen38_27b: compute_multi T=%d np=%u\n", T, (unsigned) axera_n_seq_max());
    }
    const ggml_tensor * k_idxs = names.find("attn_inp_k_idxs");
    const ggml_tensor * kqm    = names.find("attn_inp_kq_mask");
    if (!k_idxs || !kqm) {
        GGML_LOG_ERROR("axera qwen38_27b: a multi-sequence graph without its KV view (k_idxs %d, kq_mask %d)\n",
                       !!k_idxs, !!kqm);
        return GGML_STATUS_FAILED;
    }
    // --kv-unified: one shared llama.cpp KV cache, so a slot's llama.cpp cells (k_idxs) are not guaranteed to be
    // contiguous across ubatches or even within a single ubatch when other slots allocate cells in between. The
    // adapter owns its own per-slot KV pages and tracks each slot's sequence length in slot_cell[]. A new sequence
    // starts when its first token's M-RoPE position is (0, 0, 0); continuations advance from slot_cell[sl] as long
    // as the temporal M-RoPE axis does not rewind.
    const int64_t   ctx_seq = (int64_t) axera_n_ctx_seq();
    const kv_view   kv(k_idxs, kqm, ctx_seq > 0 ? ctx_seq : man.context, PG);
    const int32_t * sids    = axera_ubatch_seq_ids(T);
    auto            slot_of = [&](int t) -> int { return sids ? (int) sids[t] : (int) kv.stream_of(t); };
    multi_p4_buf.resize((size_t) T * 4);
    auto & p4 = multi_p4_buf;  // the rows' M-RoPE positions (the kernels' rope)
    llm_positions(inp_pos, T, p4);
    auto is_seq_start = [&](int t) -> bool {
        return p4[(size_t) t * 4] == 0 && p4[(size_t) t * 4 + 1] == 0 && p4[(size_t) t * 4 + 2] == 0;
    };
    // 1. the rows -> runs: a run is one sequence's contiguous rows
    std::vector<slot_run> runs;
    std::vector<int64_t>  cur_cell = slot_cell;
    std::vector<int32_t>  cur_pos  = slot_last_t;
    std::vector<bool>     ver_consumed((size_t) bdec_max_slots, false);
    for (int i = 0; i < T;) {
        const int sl = slot_of(i);
        if (sl < 0 || sl >= bdec_max_slots) {
            GGML_LOG_ERROR("axera qwen38_27b: out-of-bounds slot=%d (bdec_max_slots=%d)\n", sl, bdec_max_slots);
            return GGML_STATUS_FAILED;
        }
        int       j  = i + 1;
        if (ctx_seq > 0) {
            while (j < T && slot_of(j) == sl && !is_seq_start(j)) {
                ++j;
            }
            int64_t ci;
            const auto &  sv          = slot_ver[(size_t) sl];
            const int32_t pt          = p4[(size_t) i * 4];
            const int32_t ph          = p4[(size_t) i * 4 + 1];
            const int32_t pw          = p4[(size_t) i * 4 + 2];
            const bool    is_mrope_2d = (ph > pt || pw > pt);
            if (is_seq_start(i)) {
                ci = 0;
            } else if (!ver_consumed[(size_t) sl] && sv.ver_c0 >= 0 && sv.ver_t0 >= 0) {
                const int nprev = pt - sv.ver_t0;
                if (nprev < 1 || nprev > sv.ver_n) {
                    last_seq_status = (int) SEQ_MISS;
                    return GGML_STATUS_FAILED;
                }
                ci = sv.ver_c0 + nprev;
                ver_consumed[(size_t) sl] = true;
            } else if (cur_cell[(size_t) sl] <= 0 ||
                       !(pt > cur_pos[(size_t) sl] || (pt == cur_pos[(size_t) sl] && is_mrope_2d))) {
                last_seq_status = (int) SEQ_MISS;
                return GGML_STATUS_FAILED;
            } else {
                ci = cur_cell[(size_t) sl];
            }
            runs.push_back({ sl, i, j - i, ci });
            cur_cell[(size_t) sl] = ci + (j - i);
            cur_pos[(size_t) sl]  = p4[(size_t) (j - 1) * 4];
        } else {
            const int64_t ci = kv.cell_of(i);
            while (j < T && slot_of(j) == sl && kv.cell_of(j) == ci + (j - i)) {
                ++j;
            }
            runs.push_back({ sl, i, j - i, ci });
        }
        i = j;
    }
    // 2. every run must continue where its slot left off (or within its pending verify range) and fit in unified KV pool
    int free_pages = 0;
    for (int8_t owner : page_owner) {
        if (owner == -1) {
            ++free_pages;
        }
    }
    std::fill(slot_need_buf.begin(), slot_need_buf.end(), 0);
    std::fill(slot_reset_buf.begin(), slot_reset_buf.end(), 0);
    {
        std::vector<int64_t> exp_cell = slot_cell;
        std::vector<bool>    v_used((size_t) bdec_max_slots, false);
        std::vector<uint8_t> slot_seen((size_t) bdec_max_slots, 0);
        int                  sum_run_pages = 0;
        for (const auto & run : runs) {
            if (run.slot < 0 || run.slot >= bdec_max_slots || run.c0 < 0 ||
                (run.c0 + run.len + PG - 1) / PG > kv_pool_pages) {
                GGML_LOG_ERROR("axera qwen38_27b: out-of-bounds slot=%d c0=%lld len=%d (kv_pool_pages=%d)\n",
                               run.slot, (long long) run.c0, run.len, kv_pool_pages);
                return GGML_STATUS_FAILED;
            }
            if (slot_seen[(size_t) run.slot]) {
                GGML_LOG_ERROR("axera qwen38_27b: duplicate slot=%d in same ubatch (c0=%lld len=%d)\n",
                               run.slot, (long long) run.c0, run.len);
                return GGML_STATUS_FAILED;
            }
            slot_seen[(size_t) run.slot] = 1;
            if (run.c0 > 0) {
                const auto & sv = slot_ver[(size_t) run.slot];
                if (!v_used[(size_t) run.slot] && sv.ver_c0 >= 0) {
                    if (run.c0 <= sv.ver_c0 || run.c0 > sv.ver_c0 + sv.ver_n) {
                        last_seq_status = (int) SEQ_MISS;
                        return GGML_STATUS_FAILED;
                    }
                    v_used[(size_t) run.slot] = true;
                } else if (exp_cell[(size_t) run.slot] != run.c0) {
                    last_seq_status = (int) SEQ_MISS;
                    return GGML_STATUS_FAILED;
                }
            } else {
                slot_reset_buf[(size_t) run.slot] = 1;
            }
            const int need = (int) ((run.c0 + run.len + PG - 1) / PG);
            if (need > slot_need_buf[(size_t) run.slot]) {
                slot_need_buf[(size_t) run.slot] = need;
            }
            sum_run_pages += need;
            exp_cell[(size_t) run.slot] = run.c0 + run.len;
        }
        if (BINDICES && sum_run_pages > (int) (BINDICES->size / sizeof(int32_t))) {
            GGML_LOG_ERROR("axera qwen38_27b: ubatch exceeds BINDICES capacity (need=%d max=%d)\n",
                           sum_run_pages, (int) (BINDICES->size / sizeof(int32_t)));
            return GGML_STATUS_FAILED;
        }
    }
    {
        int avail_pages = free_pages;
        int add_pages   = 0;
        for (int s = 0; s < bdec_max_slots; ++s) {
            const int held = (int) slot_pages[(size_t) s].size();
            if (slot_reset_buf[(size_t) s]) {
                avail_pages += held;
                add_pages   += slot_need_buf[(size_t) s];
            } else if (slot_need_buf[(size_t) s] > held) {
                add_pages += slot_need_buf[(size_t) s] - held;
            }
        }
        if (add_pages > avail_pages) {
            GGML_LOG_ERROR("axera qwen38_27b: unified KV page pool exhausted (need_add=%d avail=%d kv_pool_pages=%d)\n",
                           add_pages, avail_pages, kv_pool_pages);
            return GGML_STATUS_FAILED;
        }
    }
    last_seq_status = 0;
    // the batch's rows as bf16 (mixed_step_chunk and batch_decode_chunk read them f32 -> bf16 themselves)
    const float *   xf     = (const float *) x0->data;
    const size_t    xf_nb1 = (size_t) x0->nb[1];
    // the output rows the graph wants the logits of
    const int       n_out  = (int) std::min<int64_t>(T, logits->ne[1]);
    multi_out_rows.clear();
    auto & out_rows = multi_out_rows;
    llm_out_rows(g, names, n_out, T, out_rows);
    // Lazily size multi_h_buf ONLY on non-direct paths (eliminates 1.25 MiB mmap/munmap + page faults per 8x8 step).
    auto & h = multi_h_buf;
    auto ensure_h = [&]() {
        const size_t need = (size_t) n_out * H;
        if (h.size() < need) {
            h.resize(need);
        }
    };
    auto run_all_outputs = [&](const slot_run & run) {
        if (n_out == T) {
            return true;
        }
        if (n_out < run.len) {
            return false;
        }
        int cnt = 0;
        for (int r : out_rows) {
            if (r >= run.r0 && r < run.r0 + run.len) {
                ++cnt;
            }
        }
        return cnt == run.len;
    };
    const bool has_any_ver = ver1.c.k != nullptr || ver16x4.c.k != nullptr || ver16x8.c.k != nullptr;
    auto is_ver_run = [&](const slot_run & run) {
        return has_any_ver && run.len >= 2 && run.len <= df_ver_rows && run.c0 > 0 && run_all_outputs(run);
    };
    std::vector<slot_run> ver_runs;
    std::vector<slot_run> rest;
    for (const auto & run : runs) {
        if (run.c0 == 0) {
            slot_free_pages(run.slot);
            if (dflash_active || dflash_zero_copy) {
                dflash_bridge_seq_rm(0, run.slot);
            }
        } else if (slot_ver[(size_t) run.slot].ver_c0 >= 0 && !is_ver_run(run)) {
            slot_commit_verify(run.slot, run.c0);
        }
        if (dflash_zero_copy) {
            dflash_bridge_begin_slot(run.slot);
        }
        if (is_ver_run(run)) {
            ver_runs.push_back(run);
        } else {
            rest.push_back(run);
        }
    }
    for (int s = 0; s < bdec_max_slots; ++s) {
        if (slot_need_buf[(size_t) s] > 0) {
            const bool ok = slot_ensure_pages(s, slot_need_buf[(size_t) s]);
            GGML_ASSERT(ok);
        }
    }
    const axera_cmm * direct = nullptr;  // a bf16 output buffer the head can read directly
    auto bind_verify_heads = [&]() {
        if (verify_heads_w == logits->src[0]->data) {
            return;
        }
        const int max_s = std::max(1, (int) axera_n_seq_max());
        head.bind(man.get("lm_head"), logits->src[0]);
        if (man.has("lm_head.topk")) {
            head.bind_topk(man.get("lm_head.topk"));
        }
        head.bind_combined(man.get("lm_head"), logits->src[0]);
        if (man.has("lm_head.verify")) {
            head.bind_combined4(man.get("lm_head.verify"), logits->src[0]);
        }
        if (man.has("lm_head.verify8")) {
            head.bind_combined4(man.get("lm_head.verify8"), logits->src[0]);
        }
        if (man.has("lm_head.verify8.argmax")) {
            head.bind_combined4(man.get("lm_head.verify8.argmax"), logits->src[0]);
        }
        if (max_s >= 2) {
            if (man.has("lm_head.verify16")) {
                head.bind_combined4(man.get("lm_head.verify16"), logits->src[0]);
            }
            if (man.has("lm_head.verify16.argmax")) {
                head.bind_combined4(man.get("lm_head.verify16.argmax"), logits->src[0]);
            }
        }
        if (max_s >= 3) {
            if (man.has("lm_head.verify32")) {
                head.bind_combined4(man.get("lm_head.verify32"), logits->src[0]);
            }
            if (man.has("lm_head.verify32.argmax")) {
                head.bind_combined4(man.get("lm_head.verify32.argmax"), logits->src[0]);
            }
        }
        if (max_s >= 5) {
            if (man.has("lm_head.verify64")) {
                head.bind_combined4(man.get("lm_head.verify64"), logits->src[0]);
            }
            if (man.has("lm_head.verify64.argmax")) {
                head.bind_combined4(man.get("lm_head.verify64.argmax"), logits->src[0]);
            }
        }
        if (max_s >= 9) {
            if (man.has("lm_head.verify128")) {
                head.bind_combined4(man.get("lm_head.verify128"), logits->src[0]);
            }
            if (man.has("lm_head.verify128.argmax")) {
                head.bind_combined4(man.get("lm_head.verify128.argmax"), logits->src[0]);
            }
        }
        verify_heads_w = logits->src[0]->data;
    };
    if (!ver_runs.empty()) {
        bind_verify_heads();
        bool all_full_ver    = true;
        bool all_full_ver8x4 = true;
        bool all_len_le4     = true;
        for (const auto & r : ver_runs) {
            if (r.len != df_ver_rows) {
                all_full_ver = false;
            }
            if (r.len != 4) {
                all_full_ver8x4 = false;
            }
            if (r.len > 4) {
                all_len_le4 = false;
            }
        }
        auto group_fits = [&](const ver_group_t & vg, size_t start, size_t cnt) {
            for (size_t k = 0; k < cnt; ++k) {
                if (vg.is_packed && ver_runs[start + k].slot >= vg.packed_max_slots) {
                    return false;
                }
                if (vg.slot_rows > 0 && ver_runs[start + k].len > vg.slot_rows) {
                    return false;
                }
            }
            return true;
        };
        const bool use_ver16x4_cand = s16_mode && ver16x4.c.k != nullptr && !env_int("GGML_AXERA_DFLASH_NO_VER16X4", 0);
        const bool use_ver16x8_cand = s16_mode && ver16x8.c.k != nullptr && !env_int("GGML_AXERA_DFLASH_NO_VER16X8", 0);
        const bool use_ver8x4_cand  = !s16_mode && ver8x4.c.k != nullptr && !env_int("GGML_AXERA_DFLASH_NO_VER8X4", 0);
        const bool use_ver8_cand    = !s16_mode && ver8.c.k != nullptr && !env_int("GGML_AXERA_DFLASH_NO_VER8", 0);
        const bool use_ver4_cand    = !s16_mode && ver4.c.k != nullptr && !env_int("GGML_AXERA_DFLASH_NO_VER4", 0);
        const bool direct_ver16x4   = s16_mode && rest.empty() && ver_runs.size() >= 1 && ver_runs.size() <= 16 &&
                                      (all_full_ver8x4 || ver_runs.size() == 1) && all_len_le4 && use_ver16x4_cand &&
                                      group_fits(ver16x4, 0, ver_runs.size()) && n_out == T &&
                                      (head.combined4_has(64) || (T <= 32 && head.combined4_has(32)));
        const bool direct_ver16x8   = s16_mode && rest.empty() && !direct_ver16x4 &&
                                      ver_runs.size() >= 1 && ver_runs.size() <= 16 &&
                                      (all_full_ver || ver_runs.size() == 1) && use_ver16x8_cand &&
                                      group_fits(ver16x8, 0, ver_runs.size()) && n_out == T &&
                                      (head.combined4_has(128) || (T <= 64 && head.combined4_has(64)));
        const bool direct_ver8x4    = !s16_mode && rest.empty() && ver_runs.size() >= 5 && ver_runs.size() <= 8 &&
                                      all_full_ver8x4 && use_ver8x4_cand &&
                                      group_fits(ver8x4, 0, ver_runs.size()) && n_out == T &&
                                      head.combined4_has(32);
        const bool direct_ver8      = !s16_mode && rest.empty() && !direct_ver8x4 &&
                                      ver_runs.size() >= 5 && ver_runs.size() <= 8 && all_full_ver &&
                                      use_ver8_cand && group_fits(ver8, 0, ver_runs.size()) && n_out == T &&
                                      (head.combined4_has(64) || head.combined4_has(32));
        const bool direct_ver4      = !s16_mode && rest.empty() && !direct_ver8x4 && !direct_ver8 &&
                                      (ver_runs.size() == 4 || (ver_runs.size() == 3 && ver4.is_packed)) &&
                                      all_full_ver && use_ver4_cand && group_fits(ver4, 0, ver_runs.size()) &&
                                      n_out == T && head.combined4_has(32);
        const bool direct_ver2      = !s16_mode && rest.empty() && ver_runs.size() == 2 && all_full_ver && ver2.c.k != nullptr &&
                                      group_fits(ver2, 0, 2) && n_out == T && head.combined4_has(16);
        const bool direct_ver1      = !s16_mode && rest.empty() && ver_runs.size() == 1 && n_out == T && T <= df_ver_rows &&
                                      head.combined4_has(df_ver_rows);
        const bool direct_verN      = !s16_mode && rest.empty() && !direct_ver1 && !direct_ver2 && !direct_ver4 &&
                                      !direct_ver8 && !direct_ver8x4 &&
                                      ver_runs.size() >= 2 && all_full_ver && n_out == T &&
                                      head.combined4_has(T);
        const bool skip_f32_h       = direct_ver1 || direct_ver2 || direct_ver4 || direct_ver8 || direct_ver8x4 ||
                                      direct_ver16x4 || direct_ver16x8 || direct_verN;
        if (direct_verN) {
            const size_t need_b = (size_t) T * H * sizeof(ggml_bf16_t);
            if (!V2STAGE || V2STAGE->size < need_b) {
                V2STAGE = axera_cmm_alloc(need_b);
            }
        }
        std::vector<float> h_ver(skip_f32_h ? 0 : (size_t) T * H);
        auto dispatch_group = [&](ver_group_t & vg, size_t ri, int n_active) {
            int             sl[16];
            int64_t         c0[16];
            int             ns[16];
            const float *   xfs[16];
            const int32_t * p4s[16];
            float *         hos[16];
            GGML_ASSERT(n_active >= 1 && n_active <= 16);
            for (int s = 0; s < n_active; ++s) {
                const auto & r = ver_runs[ri + (size_t) s];
                sl[s]          = r.slot;
                c0[s]          = r.c0;
                ns[s]          = r.len;
                xfs[s]         = (const float *) ((const char *) xf + (size_t) r.r0 * xf_nb1);
                p4s[s]         = p4.data() + (size_t) r.r0 * 4;
                hos[s]         = skip_f32_h ? nullptr : h_ver.data() + (size_t) r.r0 * H;
            }
            ggml_bf16_t * bdst = direct_verN ? ((ggml_bf16_t *) V2STAGE->vir + (size_t) ver_runs[ri].r0 * H) : nullptr;
            slot_run_verify_group(vg, n_active, sl, c0, ns, xfs, xf_nb1, p4s, hos, !skip_f32_h, bdst);
        };
        size_t ri = 0;
        if (s16_mode) {
            while (ri < ver_runs.size()) {
                const size_t take = std::min<size_t>(16, ver_runs.size() - ri);
                if (use_ver16x4_cand && group_fits(ver16x4, ri, take)) {
                    dispatch_group(ver16x4, ri, (int) take);
                    ri += take;
                } else if (use_ver16x8_cand && group_fits(ver16x8, ri, take)) {
                    dispatch_group(ver16x8, ri, (int) take);
                    ri += take;
                } else {
                    GGML_ABORT("axera qwen38_27b: s16 verify dispatch failed (ri=%zu rem=%zu)\n",
                               ri, ver_runs.size() - ri);
                }
            }
        } else {
            while (ri + 4 < ver_runs.size() && (use_ver8x4_cand || use_ver8_cand)) {
                const size_t take = std::min<size_t>(8, ver_runs.size() - ri);
                if (use_ver8x4_cand && group_fits(ver8x4, ri, take)) {
                    dispatch_group(ver8x4, ri, (int) take);
                    ri += take;
                } else if (use_ver8_cand && group_fits(ver8, ri, take)) {
                    dispatch_group(ver8, ri, (int) take);
                    ri += take;
                } else {
                    break;
                }
            }
            while (ri + 3 < ver_runs.size() && use_ver4_cand && group_fits(ver4, ri, 4)) {
                dispatch_group(ver4, ri, 4);
                ri += 4;
            }
            if (ri + 2 < ver_runs.size() && use_ver4_cand && ver4.is_packed && group_fits(ver4, ri, 3)) {
                dispatch_group(ver4, ri, 3);
                ri += 3;
            }
            while (ri + 1 < ver_runs.size() && ver2.c.k != nullptr && group_fits(ver2, ri, 2)) {
                dispatch_group(ver2, ri, 2);
                ri += 2;
            }
            for (; ri < ver_runs.size(); ++ri) {
                dispatch_group(ver1, ri, 1);
            }
        }
        if (direct_ver16x4) {
            direct = ver16x4.out;
        } else if (direct_ver16x8) {
            direct = ver16x8.out;
        } else if (direct_ver8x4) {
            direct = ver8x4.out;
        } else if (direct_ver8) {
            direct = ver8.out;
        } else if (direct_ver4) {
            direct = ver4.out;
        } else if (direct_ver2) {
            direct = ver2.out;
        } else if (direct_ver1) {
            direct = ver1.out;
        } else if (direct_verN) {
            V2STAGE->flush(V2STAGE->vir, (size_t) T * H * sizeof(ggml_bf16_t));
            direct = &V2STAGE;
        } else {
            ensure_h();
            for (const auto & r : ver_runs) {
                for (int i = 0; i < n_out; ++i) {
                    if (out_rows[i] >= r.r0 && out_rows[i] < r.r0 + r.len) {
                        memcpy(h.data() + (size_t) i * H, h_ver.data() + (size_t) out_rows[i] * H, H * sizeof(float));
                    }
                }
            }
        }
    }
    // Route 1-token continuation decode batches (c0 > 0, len == 1) through fast batch_decode_chunk
    // even while DFlash taps are registered (e.g. when adaptive DFlash gate pauses on low-acceptance turns!).
    bool all_single_tok = !rest.empty();
    for (const auto & run : rest) {
        if (run.len != 1 || (dflash_zero_copy && run.c0 == 0)) {
            all_single_tok = false;
        }
    }
    if (multi_debug) {
        GGML_LOG_INFO("axera qwen38_27b: multi: %zu runs (ver %zu, rest %zu, first: slot %d c0 %lld len %d), n_out %d, all_single %d\n",
                      runs.size(), ver_runs.size(), rest.size(), runs[0].slot, (long long) runs[0].c0, runs[0].len, n_out, (int) all_single_tok);
    }
    if (all_single_tok && ver_runs.empty()) {  // 4. 1-token runs: decode.batch in groups of 8
        bind_verify_heads();
        std::vector<int> zs;
        for (const auto & run : rest) {
            if (run.c0 == 0) {
                zs.push_back(run.slot);
            }
        }
        if (!zs.empty()) {
            slot_zero(zs);
        }
        const bool direct_bdec = n_out == T && (T == 1 || (T <= 4 && head.combined4_has(4)) ||
                                                          (T <= 8 && head.combined4_has(8)) ||
                                                          (T <= bdec_rows && head.combined4_has(bdec_rows)));
        std::vector<float> hall(direct_bdec ? 0 : (size_t) T * H);
        for (int r0 = 0; r0 < T; r0 += bdec_rows) {
            const int n = std::min(bdec_rows, T - r0);
            int       sl[16];
            int64_t   cl[16];
            for (int r = 0; r < n; ++r) {
                sl[r] = rest[(size_t) (r0 + r)].slot;
                cl[r] = rest[(size_t) (r0 + r)].c0;
            }
            if (multi_debug) {
                GGML_LOG_INFO("axera qwen38_27b: multi: batch_decode_chunk n=%d (direct %d)\n", n, (int) direct_bdec);
            }
            batch_decode_chunk(n, sl, cl,
                               (const float *) ((const char *) xf + (size_t) r0 * xf_nb1), xf_nb1,
                               p4.data() + (size_t) r0 * 4, direct_bdec ? nullptr : hall.data() + (size_t) r0 * H, !direct_bdec);
        }
        if (direct_bdec) {
            direct = &BX;
        } else {
            ensure_h();
            for (int i = 0; i < n_out; ++i) {
                memcpy(h.data() + (size_t) i * H, hall.data() + (size_t) out_rows[i] * H, H * sizeof(float));
            }
        }
    } else if (!rest.empty()) {  // 5. mixed: route long non-tap prefills to 256-row prefill_pages, rest to mixed.step
        ensure_h();
        const bool need_taps = dflash_zero_copy && !dflash_zc_layers.empty() && !dflash_bridge_skip_prefill_taps();
        const int  max_ctx   = dflash_bridge_max_ctx_rows();

        auto run_fast_prefill = [&](const slot_run & run) {
            if (run.c0 == 0 && dflash_zero_copy) {
                dflash_bridge_begin_slot(run.slot);
            }
            int     off = 0;
            int64_t c   = run.c0;
            if (c % PG != 0) {  // step to the page start token by token
                const int step = std::min(run.len, PG - (int) (c % PG));
                for (int k = 0; k < step; ++k) {
                    const int gr = run.r0 + k;
                    std::vector<float> tmp(H);
                    batch_decode_chunk(1, &run.slot, &c,
                                       (const float *) ((const char *) xf + (size_t) gr * xf_nb1), xf_nb1,
                                       p4.data() + (size_t) gr * 4, tmp.data(), true);
                    for (int i = 0; i < n_out; ++i) {
                        if (out_rows[i] == gr) {
                            memcpy(h.data() + (size_t) i * H, tmp.data(), H * sizeof(float));
                        }
                    }
                    ++c;
                }
                off += step;
            }
            if (off < run.len) {
                const int rem = run.len - off;
                const int gr0 = run.r0 + off;
                if (c == 0) {
                    slot_zero({ run.slot });
                }
                bind_prefill_slot(run.slot);
                std::vector<int> out_idx;
                int first_out = rem;
                for (int i = 0; i < n_out; ++i) {
                    if (out_rows[i] >= gr0 && out_rows[i] < gr0 + rem) {
                        out_idx.push_back(i);
                        first_out = std::min(first_out, out_rows[i] - gr0);
                    }
                }
                fast_pf_rows.resize((size_t) rem * H);
                axera_host_pool().run(rem, [&](int64_t r) {
                    ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) (gr0 + r) * xf_nb1),
                                           fast_pf_rows.data() + (size_t) r * H, H);
                });
                fast_pf_h.resize((size_t) (rem - first_out) * H);
                {
                    gdn_prefill_opts o;
                    o.pos_pad   = 1;
                    o.seed_out0 = true;
                    o.pages     = &slot_pages[(size_t) run.slot];  // the slot's dynamic page table
                    prefill_pages(c, rem, fast_pf_rows.data(), p4.data() + (size_t) gr0 * 4, fast_pf_h, first_out, nullptr, o);
                }
                for (const int i : out_idx) {  // the output rows this graph wants
                    memcpy(h.data() + (size_t) i * H, fast_pf_h.data() + (size_t) (out_rows[i] - gr0 - first_out) * H, H * sizeof(float));
                }
                slot_cell[(size_t) run.slot] = c + rem;
            }
        };

        const bool use_df_mstep = (need_taps || msteps.empty()) && mstep_dflash.c.k != nullptr;
        const int  max_ms       = use_df_mstep ? mstep_dflash.rows : (msteps.empty() ? 0 : msteps.back().rows);
        std::vector<slot_run> ms_rest;
        if (max_ms > 0) {
            for (const auto & run : rest) {
                const int rem_after     = dflash_bridge_slot_rem_after(run.slot);
                const int slot_tap_need = !need_taps ? 0 : (max_ctx > 0 ? std::clamp(max_ctx - rem_after, 0, run.len) : run.len);
                if (slot_tap_need == 0 && run.len >= PG) {
                    run_fast_prefill(run);
                } else if (slot_tap_need < run.len) {
                    int fast_n = run.len - slot_tap_need;
                    if (run.c0 % PG == 0) {
                        fast_n = (fast_n / PG) * PG;
                    } else {
                        const int align = PG - (int) (run.c0 % PG);
                        fast_n = fast_n >= align + PG ? align + ((fast_n - align) / PG) * PG : 0;
                    }
                    if (fast_n >= PG) {
                        run_fast_prefill({ run.slot, run.r0, fast_n, run.c0 });
                        ms_rest.push_back({ run.slot, run.r0 + fast_n, run.len - fast_n, run.c0 + fast_n });
                    } else {
                        ms_rest.push_back(run);
                    }
                } else {
                    ms_rest.push_back(run);
                }
            }
            if (!ms_rest.empty()) {
                std::vector<int> done(ms_rest.size(), 0);
                while (true) {
                    int rem_tot = 0;
                    for (size_t i = 0; i < ms_rest.size(); ++i) {
                        rem_tot += ms_rest[i].len - done[i];
                    }
                    if (rem_tot <= 0) {
                        break;
                    }
                    mstep_t * ms = use_df_mstep ? &mstep_dflash : &msteps.back();
                    if (!use_df_mstep) {
                        for (auto & cand : msteps) {
                            if (cand.rows >= rem_tot) {
                                ms = &cand;
                                break;
                            }
                        }
                    }
                    std::vector<mstep_req> chunk;
                    int                    tot = 0;
                    for (size_t i = 0; i < ms_rest.size() && (int) chunk.size() < ms->cap && tot < ms->rows; ++i) {
                        const int rem = ms_rest[i].len - done[i];
                        if (rem <= 0) {
                            continue;
                        }
                        const int take = std::min(rem, ms->rows - tot);
                        chunk.push_back({ ms_rest[i].slot, ms_rest[i].c0 + done[i], ms_rest[i].r0 + done[i], take });
                        done[i] += take;
                        tot     += take;
                    }
                    mixed_step_chunk(*ms, chunk, xf, xf_nb1, p4.data(), out_rows, h.data());
                }
            }
        } else {  // no mixed.step kernel: one long prompt through the shipped prefill, the slot's page range
            for (const auto & run : rest) {
                run_fast_prefill(run);
            }
        }
    }
    // 6. the head: the 8-row combined kernel on the batch decode's bf16 buffer, or the F32 path
    {
        if (multi_debug) {
            GGML_LOG_INFO("axera qwen38_27b: multi: output head (direct %d)\n", direct != nullptr);
        }
        axera_timer th("output head (multi)");
        bind_verify_heads();
        const bool combined = head.bind_combined(man.get("lm_head"), logits->src[0]);
        if (combined) {
            head.run_combined(g, names, h, T, &out_rows, direct);
        } else {
            head.run(g, names, h, T, nullptr, nullptr, &out_rows);
        }
    }
    if (ctx_seq > 0) {
        slot_last_t = cur_pos;
    }
    const bool warmup = names.find("inp_mixed_slots_dummy");
    if (warmup) {  // the warm-up sequence must not make the first real prompt clear the state
        if (logits && logits->data && ggml_backend_buffer_is_axera(logits->buffer)) {
            auto * lctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
            lctx->flush(logits->data, ggml_nbytes(logits));
        }
        seq->forget();
        if (ST) {
            seq_state_load(nullptr);
        }
        slot_reset_all_pages();
        std::vector<int> all_sl;
        all_sl.reserve((size_t) bdec_max_slots);
        for (int s = 0; s < bdec_max_slots; ++s) {
            all_sl.push_back(s);
        }
        slot_zero(all_sl);
        dflash_bridge_begin_target_batch();
    }
    return GGML_STATUS_SUCCESS;
}


gdn_mtp_env qwen38_27b::mtp_env() {
    gdn_mtp_env e;
    e.who          = "qwen38_27b";
    e.man          = &man;
    e.prm          = &prm;
    e.names        = &names;
    e.head         = &head;
    e.COS          = &COS;
    e.SIN          = &SIN;
    e.H            = H;
    e.ROT          = ROT;
    e.NBLK         = NBLK;
    e.kv_pages     = kv_pages;
    e.kv_cells     = kv_cells;
    e.target_bound = bound != nullptr;
    e.paged        = true;
    e.async        = true;
    for (auto & c : dec) {
        e.live.push_back(&c.in);
    }
    return e;
}

}  // namespace axera

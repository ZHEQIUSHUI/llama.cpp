// Axera NPU backend: Qwen3.5/3.6-35B-A3B with the sgl-kernel-axera NVFP4 kernels.
//
// The manifest's kernels (ax-dsl-kernels models/qwen35_35b_a3b/sgl):
//   decode          role decode: all 40 layers for one token in one call; runtime banks are indexed by block.
//   prefill.gdn     one 256-row gated-delta-net layer.
//   prefill.attn    one 256-row gated attention layer with paged KV and M-RoPE.
//   prefill.moe     one layer's MoE for a fixed 4096-row workspace.
//   prefill.padding zeros the workspace rows beyond the live token count.
// Prefill is layer-outer over up to 4096 tokens: for each layer, run 256-row attention chunks, clear the padded rows,
// then run the fixed 4096-row MoE. The decode and prefill kernels read the same NVFP4 weight banks.
// The state is this adapter's (the decode kernel's banks): KV cache paged [10][64 pages][K, V][256][2 x 256] in the
// manifest's dtype (BF16, or E4M3 for the fp8-KV release; a long-context decode kernel instead takes one input
// b3_kv<j> [pages][K, V][256][2 x 256] per attention layer, its pools holding only the pages of llama.cpp's -c),
// delta-net states [30][32][128][128] f32, conv states q / k [30][3][2048], v [30][3][4096] bf16 (value heads in HF
// order). The prefill kernels write the recurrent states to a second set, the two swapped after each page. One
// sequence. Weights only from the GGUF: every projection and expert row is quantized to NVFP4 (E2M1 pairs, an E4M3
// scale per 16 inputs, the FP32 tensor scale2) in memory at load, one tensor / expert at a time, straight into the
// device banks.

#include "../model.h"
#include "../../core/quant.h"
#include "../../core/argmax_state.h"
#include "../../core/seqstate.h"
#include "../../core/unified_runs.h"
#include "../../core/dflash_bridge.h"
#include "../../core/dflash_tier8.h"
#include "../../core/ax_nvme_cmm.h"
#include "../../ops/ops.h"
#include "../../ops/llm.h"
#include "vocab_embedding_1_axmodel.h"
#include "vocab_embedding_axmodel.h"
#include "fused_head_axmodel.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <atomic>
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>

namespace axera {
namespace {

constexpr int PG = 256;          // cells per page = prefill rows per call
constexpr size_t KVD_MARGIN = 16;  // pages past a run's last cell that count as written (a 4096-row call's padding)
constexpr int WN = 4096;         // rows in the fixed MoE prefill workspace
constexpr int KH = 16, VH = 32;  // key / value heads of a delta-net layer
constexpr int REP = VH / KH;
constexpr int NB = 10;           // blocks of 4 layers
// the per-page runtime metadata, packed so a page writes and flushes one cache range instead of four
constexpr size_t META_INDPTR = 0, META_LASTLEN = 32, META_CLOC = 64, META_VALID = 96, META_BYTES = 128;

// the recurrent-state pools (kind 0: state, 1: q conv, 2: k conv, 3: v conv)
static const char * STATE_BANK[4] = { "b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in",
                                      "b0_attn_v_conv_state_in" };
static int state_kind(const std::string & n) {
    for (int k = 0; k < 4; ++k) {
        if (n == STATE_BANK[k]) {
            return k;
        }
    }
    return -1;
}

struct call {
    const kernel *                     k = nullptr;
    std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
    int                                ix = -1, iout = -1, ires = -1, ipos = -1;  // hot per-page IO entries
};

// the adapter blob in llama.cpp's sequence state (context checkpoints / prompt cache). The recurrent state and its
// restart points are core/seqstate's blob, appended after the paged KV. The pre-seqstate AXSGL1 blobs are refused.
struct sgl_state_header {
    char     magic[8];
    uint32_t version;
    uint32_t kind;
    uint32_t partial;
    uint32_t n_attn;
    uint32_t nkv_pages;
    uint32_t kv_total_pages;
    uint32_t kv_split;
    uint32_t snap_id;  // 0, or the id of this full state among the adapter's KV snapshots (see kv_snap)
    int64_t  state_cell;
    uint64_t kv_page_b;
    uint64_t kv_n;
    uint64_t seq_n;
};

static constexpr char     SGL_SLOT0_MAGIC[]         = "AXSGLS0";
static constexpr size_t   SGL_SLOT0_MAGIC_LEN       = 7;
static constexpr uint32_t SGL_SLOT0_VERSION         = 1;
static constexpr uint32_t SGL_SLOT0_FLAG_PARTIAL    = 1u << 0;
static constexpr uint32_t SGL_SLOT0_FLAG_HAS_VER    = 1u << 1;
static constexpr uint32_t SGL_SLOT0_FLAG_VER_IS_MTP  = 1u << 2;
static constexpr uint32_t SGL_SLOT0_FLAG_SNAP_CONTIG = 1u << 3;
static constexpr uint32_t SGL_SLOT0_FLAG_VER_PACKED  = 1u << 4;

static void zero_cmm_buf(axera_cmm & c) {
    if (c) {
        memset(c->vir, 0, c->size);
        c->flush();
    }
}

struct sgl_slot0_state_header {
    char     magic[8];        // SGL_SLOT0_MAGIC ("AXSGLS0")
    uint32_t version;         // SGL_SLOT0_VERSION (1)
    uint32_t flags;           // bitmask of SGL_SLOT0_FLAG_*
    uint32_t n_attn;
    uint32_t kv_split;
    uint32_t kv_page_b;
    uint32_t nkv_pages;
    int64_t  slot_cell;
    int32_t  slot_last_t;
    int32_t  ver_n;
    int64_t  ver_c0;
    int32_t  ver_stride;
    int32_t  ver_pos0;
    uint64_t st_bytes[4];
    uint64_t delta_bytes[3];
    uint64_t snap_bytes[3];
    uint64_t mtp_kv_n;
    uint64_t kv_n;
};

// GGUF's tiled value head of HF (grouped) head g
inline int tiled(int g) {
    return (g % REP) * KH + g / REP;
}

// f32_of, then the tensor's mapped pages are dropped (each small tensor is read once)
std::vector<float> f32_once(const ggml_tensor * w) {
    std::vector<float> v = f32_of(w);
    axera_drop_mapped(w);
    return v;
}

class qwen35_moe_sgl final : public model, public seq_model {
  public:
    explicit qwen35_moe_sgl(const manifest & m) : man(m) {}
    ggml_status compute(ggml_cgraph * g) override;
    size_t       state_size(uint32_t flags) const override;
    size_t       state_write(void * dst, size_t size, uint32_t flags) override;
    size_t       state_read(const void * src, size_t size, uint32_t flags) override;
    size_t       state_seq_size(int32_t seq_id, uint32_t flags) const override;
    size_t       state_seq_write(int32_t seq_id, void * dst, size_t size, uint32_t flags) override;
    size_t       state_seq_read(int32_t seq_id, const void * src, size_t size, uint32_t flags) override;
    int          last_state_status() const override { return last_seq_status; }

    seq_caps seq_get_caps() const override;
    void     seq_state_save(uint8_t * dst) override;
    void     seq_state_load(const uint8_t * src) override;
    bool     seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) override;
    bool     seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) override;
    void     seq_rows(int batch_row0, int n, uint16_t * dst) override;
    bool     seq_snap_fetch(uint8_t * dst) override;
    bool     seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) override;
    void     seq_verify_keep(int k) override;
    void     seq_verify_peek(int k, uint8_t * dst) override;

  private:
    const manifest & man;
    graph_names      names;
    const void *     bound = nullptr;
    int              L = 0, H = 0, AX = 1;  // AX: prefill position axes
    std::vector<int> ord;                   // layer -> its index among the delta-net / attention layers

    std::map<std::string, axera_cmm> banks;  // the decode kernel's inputs by name (weights, states, KV cache)
    std::map<std::string, size_t>    bank_n;  // their ABI byte sizes (axera_cmm_alloc rounds c->size up to 128)
    axera_cmm                        ST2, CQ2, CK2, CV2;  // the second recurrent-state set (prefill outputs)
    axera_cmm                        ONES, ZERO;           // global scales (1) and zero points (0) of the prefill kernels
    call                             dec;
    struct dec_more_t {
        call               c;
        std::array<int, 4> state = { -1, -1, -1, -1 };
        int                pages = 0;
    };
    std::vector<dec_more_t>          dec_more;  // optional smaller-context decode kernels, ascending pages
    call                             bdec;      // role decode.batch: multi-slot 1-token-per-request fused decode
    axera_cmm                        SLOT_ST[4];
    axera_cmm                        BX, BOUT, BPOS, BREQ, BSLOTS, BINDPTR, BINDICES, BVLEN, BCLOC;
    const axera_cmm *                bdec_out = nullptr;
    int                              bdec_rows = 0, bdec_max_slots = 0;
    std::vector<int64_t>             slot_cell;
    std::vector<std::vector<int32_t>> slot_pages;      // [slot][logical_page] -> physical_page in [0, kv_pool_pages)
    std::vector<int8_t>              page_owner;       // [kv_pool_pages]: -1 = free, else owning slot
    std::vector<int>                 slot_need_buf;    // pre-allocated [bdec_max_slots] scratch (no hot-path alloc)
    std::vector<uint8_t>             slot_reset_buf;   // pre-allocated [bdec_max_slots] scratch (no hot-path alloc)
    std::vector<uint8_t>             slot_seen_buf;    // pre-allocated [bdec_max_slots] scratch (no hot-path alloc)
    struct slot_run { int slot, r0, len; int64_t c0; };
    std::vector<slot_run>            multi_runs_buf;   // reusable per-step run list (no hot-path alloc)
    std::vector<float>               multi_hall_buf;   // reusable F32 hidden scratch on non-direct multi paths
    std::vector<ggml_bf16_t>         xb1_buf;          // reusable T=1 embed scratch
    std::vector<ggml_bf16_t>         one_x_buf;        // reusable T=1 f32->bf16 scratch
    std::vector<int>                 hrows_buf;        // reusable h_nextn row index buffer
    const void *                     verify_heads_w   = nullptr;
    bool                             verify_heads_npu = false;
    bool                             combined_bound   = false;
    const std::vector<int32_t> *     prefill_pages        = nullptr;
    int                              indices_loaded_slot  = -1;
    int                              indices_loaded_pages = 0;
    int32_t                          prefill_slot_id      = 0;
    struct slot_ver_t {
        axera_cmm delta[2][3];
        axera_cmm snap[3];
        axera_cmm vtaps;
        axera_cmm delta16[2][3];
        axera_cmm snap16[3];
        axera_cmm vtaps16;
        axera_cmm delta_mtp[2][3];
        axera_cmm snap_mtp[3];
        int64_t   ver_c0           = -1;
        int       ver_n            = 0;
        int       ver_stride       = 0;  // 4, 8, or 16 (kernel rows per slot)
        int       ver_delta_stride = 0;  // 4 or 8 (packed delta/snap pool stride: 4 for 8x4, 8 for 4x8/8x8/16x4/16x8)
        int       dset             = 0;
        int32_t   ver_pos0    = -1;
        bool      snap_contig = false;
        bool      ver_is_mtp  = false;
        bool      ver_packed  = false;
    };
    std::vector<slot_ver_t>          slot_ver;
    std::vector<int32_t>             slot_last_t;
    std::vector<int32_t>             unified_sids_buf;
    std::vector<unified_slot_state>  unified_state_buf;
    std::vector<unified_slot_run>    unified_runs_buf;
    struct mtp_ver_t {
        bool      tried = false;
        int       rows  = 0;
        call      ver;
        call      app;
        axera_cmm X, OUT, POSN, PIDS, INDPTR, LOC, NT;
    };
    mtp_ver_t                        ver_mtp;
    struct ver_group_t {
        int               S                   = 0;  // 1, 2, 4, 8, or 16 fused slots
        int               slot_rows           = 0;  // 4, 8, or 16 tokens per slot
        bool              snap_contig         = false;
        bool              is_1blk             = false;
        bool              is_dyn              = false;
        bool              has_fused_fc        = false;
        bool              is_packed           = false;
        int               packed_max_slots    = 0;
        int               packed_delta_stride = 0;  // dim-2 of delta_u_all (4 for 8x4, 8 for 4x8/8x8/16x4/16x8)
        bool              in_kernel_conv      = false;
        bool              has_vtok         = false;
        call              c;
        axera_cmm         X, OUT, PIDS, SLOTS, NPREV, INDPTR, VLEN, LOC, BLK, VTOK;
        axera_cmm         KV_STRIDE, ACTIVE_SLOTS, D_PREV_BANK, D_NEW_BANK, SNAP_BANK;
        axera_cmm         TAPS_ALL, DO_FC, CTX_RAW_OUT;
        const axera_cmm * out              = nullptr;
        // Pre-resolved input indices (eliminates 40 string map lookups per verify round).
        int               in_d[4][3]       = {};
        int               in_p[4][3]       = {};
        int               in_s[4][3]       = {};
        int               in_taps[4]       = { -1, -1, -1, -1 };
        size_t            b_d[4][3]        = {};
        size_t            b_p[4][3]        = {};
        size_t            b_s[4][3]        = {};
        size_t            b_taps[4]        = {};
        int               in_kv_1blk       = -1;
        size_t            b_kv_1blk        = 0;
        int               in_fc_w          = -1;
        int               in_fc_s          = -1;
        int               in_fc_z          = -1;
        size_t            b_fc_w           = 0;
        size_t            b_fc_s           = 0;
        size_t            b_fc_z           = 0;
        bool              fc_banks_bound   = false;
    };
    ver_group_t                      ver1, ver2, ver4, ver8, ver1_16, ver8x4, ver16x4, ver16x8;
    call                             app16;  // role gdn.apply.t16: advance recurrent state by accepted T=16 deltas
    call                             app4;   // role gdn.apply.t4:  advance recurrent state by accepted T=4 deltas (8x4)
    int                              packed4_pool_slots = 0;
    int                              packed8_pool_slots = 0;
    axera_cmm                        PACKED_DELTA_U, PACKED_DELTA_K, PACKED_DELTA_G;
    axera_cmm                        PACKED_SNAP[3];
    axera_cmm                        PACKED8_DELTA_U, PACKED8_DELTA_K, PACKED8_DELTA_G;
    axera_cmm                        PACKED8_SNAP[3];
    axera_cmm                        V2STAGE;
    struct mstep_t {
        call              c;
        axera_cmm         X, OUT, PIDS, QO, REQ, SLOTS, INDPTR, VLEN, LOC, TAPS, BLK;
        const axera_cmm * out     = nullptr;
        int               rows    = 0;
        int               cap     = 0;
        bool              is_1blk = false;
    };
    std::deque<mstep_t>              msteps;  // sorted ascending by rows (128, 256)
    call                             ver;  // role decode.verify: 2..16 rows, one rank-1 delta per row (+ optional DFlash taps)
    call                             app;  // role gdn.apply: advance the recurrent state by accepted deltas
    axera_cmm                        VX, VOUT, VPOSN, VPIDS, VINDPTR, VLOC, VNT, VNPREV, VST0, VROUTE;
    axera_cmm                        VVALID_KV, VTAP_SLOT, VTAPS, VKV_POOL;
    std::vector<axera_cmm>           VAUX;  // optional DFlash verify aux/fused-head CMM buffers
    bool                             ver_has_posn = false, ver_has_ntok = false, ver_has_valid_kv = false;
    bool                             ver_has_taps = false, ver_has_kv_pool = false, ver_snap_layer_major = false;
    int                              ver_kv_pages = 0;
    std::vector<ggml_tensor *>       dflash_tap_out;       // per-layer l_out-<il> graph outputs when DFlash extracts features
    ggml_tensor *                    dflash_embed_out = nullptr;
    int                              dflash_tap_count = 0;
    bool                             dflash_zero_copy = false;
    std::vector<int>                 dflash_zc_layers;     // ordered 0-based layer indices (-1 = embed) for zero-copy taps
    axera_cmm                        PTAPS;                // [9, P, H] BF16 CMM staging for zero-copy prefill taps
    int                              tap_replay_prefix = 0; // replay rows prepended in seq_run_pages
    int                              tap_verify_row0 = 0;   // batch row offset in seq_run_verify
    axera_cmm                        VDELTA[2][3];  // u / k / g per verification set
    axera_cmm                        VSNAP[2][3];   // q / k / v Conv history per verification set
    std::vector<uint8_t>             conv_entry;    // Conv state before the latest verify (j = 0)
    bool                             conv_entry_valid = false;
    bool                             conv_entry_cached = false;
    int                              conv_set = -1, conv_n = 0;
    int                              delta_set = -1, delta_n = 0;
    bool                             delta_live = false;
    call                             pad;
    std::array<int, 4>               dec_state = { -1, -1, -1, -1 };
    bool                             dec_state_dirty = false;  // the decode calls' state entries follow the prefill's swaps
    std::vector<call>                pre_attn[2], pre_moe;  // per layer and recurrent-state parity
    std::vector<call>                pre_moev;              // optional routing-masked MoE for a short last chunk
    std::vector<call>                pre_tail[2];            // optional 128-row last-page variants
    std::vector<call>                pre_big3840[2], pre_big4096[2];  // optional all-full-page GDN / attention variants
    int                              state_parity = 0;
    axera_cmm DX, DA, DOUT, DPOS, INDICES, PX, PA, XB, POS, GPT, PBIG, META;
    // the token embedding as an NPU gather (the GGUF table converted to bf16 once), for the whole-prefill chunk
    // and a decode token; when absent compute() falls back to the graph's CPU GET_ROWS
    bool      emb = false;
    axera_cmm EMBW, EMBI;
    const ggml_tensor * tok_w = nullptr;  // the GGUF table: rows are read from it on the CPU until EMBW exists
    void embw_make();                                      // the bf16 table in CMM, when an NPU gather needs it (MTP)
    void embed_row(int64_t id, ggml_bf16_t * dst) const;  // one row, from EMBW or the GGUF table
    call      emb4k, emb1;
    // the upstream fused RMSNorm + projection head, for one-row decodes (see output_head::bind_fused)
    bool      fh_loaded = false;
    bool      fh_ok     = false;
    std::unique_ptr<seqstate> seq;
    int                       last_seq_status = 0;
    bool                      state_dirty = false;  // the recurrent-state pools have been used (zero must memset)
    bool                      deferred_valid = false;  // the second state set holds a requested page-start image
    int                       ver_rows     = 0;
    int                       max_ver_rows = 0;
    size_t                    state_image_b = 0;
    // the two recurrent-state sets' allocations, stable across the pool swaps (index 0: the decode bank's pool)
    ggml_backend_axera_buffer_context * state_set[4][2] = {};
    int                                 deferred_par = 0;  // the set holding the deferred page-start image
    // the current batch, for x == nullptr runs and seqstate's recorded inputs
    const ggml_bf16_t * batch_rows = nullptr;
    const float *       batch_f32  = nullptr;
    size_t              batch_f32_nb1 = 0;
    const int32_t *     batch_tokens = nullptr;
    // where the kernel callbacks write the hidden rows of the current batch
    float *               out_h = nullptr;
    const std::vector<int> * out_rows = nullptr;
    float *               decode_h = nullptr;
    std::vector<int>      call_rows;
    std::vector<float>    call_h;
    std::vector<float>    ver_h;
    bool                  ver_direct_ok = false;
    bool                  ver_skip_h    = false;
    bool                  ver_direct_used = false;
    std::vector<ggml_bf16_t> src_rows;
    std::vector<float>       hb;
    std::vector<float>       hnext;  // every row's final hidden, for h_nextn (h holds only the logits rows)
    std::vector<int>         orows;
    std::vector<int32_t>     p4b;
    output_head              head;

    // the MTP block (blk.<L>.nextn.*): its own paged KV, the weight tensors in the kernels' layouts, the calls
    struct mtp_call {
        call      c;
        axera_cmm e, h, pids, pos, indptr, loc, ntok, hnext, hraw;
    };
    mtp_call                         mtp1, mtpP;
    call                             emb_mtp;  // the token embedding gather straight into mtp1.e (draft chain)
    std::map<std::string, axera_cmm> mtp_w;
    axera_cmm                        MKV, MINDICES;
    // the static three-step draft chain (role mtp.chain): one call for MTP block + draft argmax + next embedding
    call      mtp_chain;
    bool      mtp_chain_bound = false;
    int       mtp_chain_steps = 0;
    axera_cmm chain_tok, chain_h, chain_e[3], chain_hn[3], chain_ids, chain_dids;
    axera_cmm chain_pos, chain_pids, chain_indptr, chain_loc, chain_ntok;
    int                              mtp_kv_pages = 0;
    size_t                           mtp_kv_bytes = 0;
    const void *                     mtp_bound = nullptr;

    void         init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node, int L_, int H_);
    void         fill(const std::map<std::string, ggml_tensor *> & t, const kernel & dk, const rope & rp);
    axera_cmm &  B(const std::string & n) { return banks.at(n); }
    size_t       logical(const std::string & n) const {
        auto it = bank_n.find(n);
        return it == bank_n.end() ? 0 : it->second;
    }
    // entry idx of a bank (a layer's slice: [10 blocks] of a phase's, [30] of the delta-net states)
    AX_ENGINE_IO_BUFFER_T slice(const std::string & bank, int idx, uint32_t bytes) {
        const axera_cmm & c = B(bank);
        const size_t      n = bank.find("state_in") != std::string::npos ? 3 * NB : NB;
        const size_t      z = logical(bank);
        if (!z || z % n || z / n != bytes) {
            GGML_ABORT("axera qwen35_moe_sgl: slice(%s) idx=%d n=%zu size=%zu bytes=%u\n", bank.c_str(), idx, n, z,
                       bytes);
        }
        return axera_io(c.get(), (char *) c->vir + (size_t) idx * bytes, bytes);
    }
    // a sub-field (e.g. the first FP32 scale) of a bank's per-block row
    AX_ENGINE_IO_BUFFER_T part(const std::string & bank, int idx, uint32_t bytes) {
        const axera_cmm & c = B(bank);
        const size_t      n = bank.find("state_in") != std::string::npos ? 3 * NB : NB;
        const size_t      z = logical(bank);
        if (!z || z % n || z / n < bytes) {
            GGML_ABORT("axera qwen35_moe_sgl: part(%s) idx=%d n=%zu size=%zu bytes=%u\n", bank.c_str(), idx, n, z,
                       bytes);
        }
        return axera_io(c.get(), (char *) c->vir + (size_t) idx * (z / n), bytes);
    }
    // the paged KV of attention layer j: entry j of the shared pool b3_kv, or a contiguous view into KV_ALL (inputs b3_kv<j>)
    axera_cmm              KV_ALL;
    std::vector<axera_cmm> KVL;
    int                    kv_pages        = 0;
    int                    kv_pool_pages   = 0;
    int                    kv_alloc_pages  = 0;
    int                    kv_scratch_page = 0;
    int64_t                kv_cells        = 0;
    int                    kv_total_pages  = 0;
    size_t                 kv_page_b = 0;
    bool                   kv_split = false;
    AX_ENGINE_IO_BUFFER_T  kv_io(int j, uint32_t bytes) {
        if (KVL.empty()) {
            return slice("b3_kv", j, bytes);
        }
        return axera_io(KVL.at(j).get(), KVL[j]->vir, bytes);  // (the kernel touches only the pages up to the history)
    }
    // A deferred state_write (state_flags_deferred): the KV pages its blob still has to receive. A thread copies them
    // out of the pools while the next sequence runs; whoever is about to write a page copies it first (kvd_finish).
    std::mutex              kvd_mu;
    std::condition_variable kvd_cv;
    std::vector<uint8_t>    kvd_st;             // per page: 0 pending, 1 being copied, 2 in the blob
    char *                  kvd_dst   = nullptr;  // the blob's KV area, [layer][page]
    std::vector<std::pair<const axera_cmm *, char *>> kvd_src;  // per layer: its pool and page 0 (taken at the write)
    size_t                  kvd_pages = 0;
    std::atomic<size_t>     kvd_left{0};        // pages not yet in the blob
    std::thread             kvd_thread;
    bool                    kvd_stop = false;
    void                    kvd_copy_page(size_t p);
    void                    kvd_finish(size_t page0, size_t pages_end);  // the pages [page0, pages_end) are in the blob on return
    void                    kvd_loop();
    void                    state_flush() override { kvd_finish(0, SIZE_MAX); }
    void                    state_commit(int64_t n_cells) override {
        state_seq_commit(0, n_cells);
    }
    void                    state_seq_commit(int32_t seq_id, int64_t n_cells) override {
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
        // Use sv.ver_pos0 when available so M-RoPE multimodal prompts (where pos_t != logical cell)
        // commit the exact accepted token count dp = n_cells - sv.ver_pos0.
        const int64_t dp = sv.ver_pos0 >= 0 ? (n_cells - (int64_t) sv.ver_pos0) : (n_cells - sv.ver_c0);
        if (dp >= 1 && dp <= (int64_t) sv.ver_n) {
            const int64_t target_cell = sv.ver_c0 + dp;
            slot_commit_verify(slot, target_cell);
            slot_cell[(size_t) slot] = target_cell;
        }
    }
    // The full states written lately and, per page, whether the pools still hold that state's page. A restore of
    // one of them copies back only the pages written since: after a short side request that is a few pages of a
    // long conversation's hundreds.
    struct kv_snap {
        uint32_t             id   = 0;
        int64_t              cell = 0;
        std::vector<uint8_t> dirty;
    };
    std::deque<kv_snap> kv_snaps;  // newest first
    void                kv_written(size_t page0, size_t pages_end, const kv_snap * except = nullptr);
    // pages [page0, pages_end) of the pools are about to be written
    void kv_touch(size_t page0, size_t pages_end) {
        kvd_finish(page0, pages_end);
        kv_written(page0, pages_end);
    }
  public:
    ~qwen35_moe_sgl() override;

  private:
    void         states_swap();
    void         sync_dec_states();
    void         materialize_deltas();
    void         restore_conv(int accepted);
    void         bind_deltas(call & c, int out_set, int prev_set);
    void         bind_state();
    AX_ENGINE_IO_BUFFER_T state_io(const std::string & name);
    bool         verify(int64_t c0, const ggml_bf16_t * xb, const int32_t * pb, int T);
    void         init_mtp(const std::map<std::string, ggml_tensor *> & t, int il, const rope & rq);
    void         bind_mtp_chain(const kernel & ck);
    ggml_status  compute_mtp(ggml_cgraph * g);
    void         paging(int64_t hist, int64_t write_cell);
    void         embed_tokens(const int32_t * toks, int n);
    void         prefill(int64_t c0, int n, const ggml_bf16_t * x, const float * xf, size_t xf_nb1,
                         const int32_t * toks,
                         const int32_t * p4, float * h, const std::vector<int> & out_rows);
    void         decode(int64_t c, const ggml_bf16_t * x, const int32_t * p4, float * h);
    void         slot_copy_state(int slot, bool to_single);
    struct mstep_req {
        int                 slot;
        int64_t             c0;
        int                 r0;
        int                 len;
    };
    std::vector<mstep_req>           unaligned_chunk_buf;
    struct ver_cmm_slice {
        const axera_cmm * buf    = nullptr;
        size_t            offset = 0;
        size_t            bytes  = 0;
    };
    struct ver_cmm_mut_slice {
        axera_cmm * buf    = nullptr;
        size_t      offset = 0;
        size_t      bytes  = 0;
    };
    static void  clear_slot_ver(slot_ver_t & sv);
    int          packed_max_slots_for(int stride) const;
    bool         slot_active_ver_slices(int slot, ver_cmm_slice dl[3], ver_cmm_slice sn[3]) const;
    bool         slot_state_validate_header(const sgl_slot0_state_header & h, int slot, bool partial,
                                            size_t size_bytes, size_t & need_bytes) const;
    bool         slot_state_prepare_ver(int slot, const sgl_slot0_state_header & h, ver_cmm_mut_slice dl[3],
                                        ver_cmm_mut_slice sn[3]);
    size_t       slot_state_size(int slot, uint32_t flags) const;
    size_t       slot_state_write(int slot, void * dst, size_t size, uint32_t flags);
    size_t       slot_state_read(int slot, const void * src, size_t size, uint32_t flags);
    void         slot_free_pages(int slot);
    void         slot_reset_all_pages();
    bool         slot_ensure_pages(int slot, int need_pages);
    void         sync_indices_for_slot(int slot, int npages);
    void         kv_touch_slot_pages(int slot, int64_t c0, int len);
    void         mixed_step_chunk(mstep_t & ms, const std::vector<mstep_req> & reqs,
                                  const ggml_bf16_t * batch_rows, const float * batch_f32, size_t batch_f32_nb1,
                                  const int32_t * batch_tokens, const int32_t * pb,
                                  const std::vector<int> & hfrow, float * hf);
    void         slot_zero_single();
    void         batch_decode_chunk(int n, const int * slots, const int64_t * cells,
                                    const ggml_bf16_t * xb, const float * xf, size_t xf_nb1, const int32_t * toks,
                                    const int32_t * p4, float * h_out, bool write_h);
    void         slot_decode_one(int slot, int64_t c, const ggml_bf16_t * xb, const float * xf,
                                 const int32_t * toks, const int32_t * p4, float * h_out);
    void         ensure_slot_ver(int slot);
    void         ensure_slot_ver16(int slot);
    bool         bind_mtp_verify_io(const kernel & vk, const kernel & ak);
    bool         ensure_mtp_verify();
    void         ensure_slot_ver_mtp(int slot);
    void         prepare_mtp_verify_inputs(int slot, int64_t c0, int n, int nprev, const ggml_bf16_t * xb,
                                           const float * xf, size_t xf_nb1, const int32_t * toks,
                                           const int32_t * p4);
    void         slot_run_mtp_verify(int slot, int64_t c0, int n,
                                     const ggml_bf16_t * xb, const float * xf, size_t xf_nb1, const int32_t * toks,
                                     const int32_t * p4, float * h_out);
    void         slot_run_unaligned_prefix(int slot, int64_t & c, int r0, int step, const ggml_bf16_t * batch_rows,
                                           const float * batch_f32, size_t batch_f32_nb1, const int32_t * batch_tokens,
                                           const int32_t * pb, const std::vector<int> & hfrow, float * hf);
    void         prepare_ver_tap_slots(int & tap_slots_total, int & embed_slot);
    void         slot_restore_conv(int slot, int acc);
    void         slot_commit_verify(int slot, int64_t target_cell);
    void         slot_run_verify(int slot, int64_t c0, int n,
                                 const ggml_bf16_t * xb, const float * xf, size_t xf_nb1, const int32_t * toks,
                                 const int32_t * p4, float * h_out, bool write_h);
    void         slot_run_verify_group(ver_group_t & vg, int n_active, const int * slots, const int64_t * c0s, const int * ns,
                                       const ggml_bf16_t * const * xbs,
                                       const float * const * xfs, size_t xf_nb1, const int32_t * const * toks,
                                       const int32_t * const * p4s, float * const * h_outs,
                                       bool write_h = true, ggml_bf16_t * bf16_dst = nullptr);
    void         write_out_rows(int64_t first, int n, const float * src);
    void         prewarm(ggml_cgraph * g) override;
    void         on_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) override;
    void         on_seq_keep(int32_t seq_id) override;
};

void qwen35_moe_sgl::fill(const std::map<std::string, ggml_tensor *> & t, const kernel & dk, const rope & rp) {
    static const std::regex re("b([0-3])_(attn|moe)_(.+)");
    std::vector<const ggml_tensor *> read;
    std::map<std::string, int>       dtype;  // AX_ENGINE dtype of each bank (3 = FP32, else BF16)
    const bool                       keep = axera_keep_pages();
    auto T = [&](int il, const std::string & g) -> const ggml_tensor * {
        const std::string nm = "blk." + std::to_string(il) + "." + g;
        if (!t.count(nm)) {
            GGML_ABORT("axera qwen35_35b_a3b: %s not in the graph\n", nm.c_str());
        }
        read.push_back(t.at(nm));
        return t.at(nm);
    };
    // allocate every bank; the state / KV pools stay zero, the RoPE table is generated
    {
        axera_timer ta("fill: alloc");
        for (const auto & d : dk.desc->in) {
            bank_n[d.name] = d.bytes;
            dtype[d.name]  = d.dtype;
        }
        for (const auto & d : dk.desc->in) {
            if (banks.count(d.name)) {
                continue;
            }
            std::smatch mt;
            if (!std::regex_match(d.name, mt, re)) {
                if (d.name == "b3_kv") {  // the KV cache pool: zero
                    banks[d.name] = axera_cmm_alloc_raw(d.bytes);
                }
                continue;
            }
            axera_cmm &       c = banks[d.name] = axera_cmm_alloc_raw(d.bytes);
            const std::string n = mt[3];
            if (n == "state_in" || n == "q_conv_state_in" || n == "k_conv_state_in" || n == "v_conv_state_in" ||
                n == "kv") {
                continue;  // the state pools: zero
            }
            if (n == "cos_sin_cache") {  // [positions][cos | sin of ROT / 2] f32
                const int64_t P = d.shape[1], R = d.shape[2] / 2;
                GGML_ASSERT((size_t) R == rp.inv_freq.size() && d.dtype == 3);
                memset(c->vir, 0, c->size);  // raw allocation: zero the alignment tail (this bank is not in the batch)
                for (int64_t q = 0; q < P; ++q) {
                    for (int64_t i = 0; i < R; ++i) {
                        const double th = (double) q * rp.freq_scale * rp.inv_freq[i];
                        ((float *) c->vir)[q * 2 * R + i]     = (float) std::cos(th);
                        ((float *) c->vir)[q * 2 * R + R + i] = (float) std::sin(th);
                    }
                }
                c->flush();
                continue;
            }
            GGML_ASSERT(d.shape[0] == NB && d.bytes % NB == 0);
        }
        // Zero ONLY state/KV pools, small banks (< 1 MiB), and any CMM alignment tails on large (>= 1 MiB)
        // weight/scale banks that fill: layers overwrites 100%. Every skipped bank is byte-counted and asserted
        // equal to bank_n[n] right after fill: layers so zero uninitialized bytes can ever reach the NPU.
        auto is_overwritten_big_weight = [&](const std::string & n, size_t bytes) -> bool {
            if (bytes < ((size_t) 1 << 20)) {
                return false;
            }
            std::smatch mt;
            if (!std::regex_match(n, mt, re)) {
                return false;
            }
            const std::string tail = mt[3];
            if (tail == "state_in" || tail == "q_conv_state_in" || tail == "k_conv_state_in" ||
                tail == "v_conv_state_in" || tail == "kv" || tail == "cos_sin_cache") {
                return false;
            }
            return tail.rfind("w_", 0) == 0;
        };
        struct zero_job {
            void * ptr;
            size_t len;
        };
        std::vector<zero_job> bv;
        bv.reserve(banks.size());
        for (auto & [n, c] : banks) {
            if (n.find("cos_sin_cache") != std::string::npos) {  // already generated above
                continue;
            }
            const size_t bn = bank_n.at(n);
            if (is_overwritten_big_weight(n, bn)) {
                if (c->size > bn) {
                    bv.push_back({ (char *) c->vir + bn, c->size - bn });
                }
            } else {
                bv.push_back({ c->vir, c->size });
            }
        }
        axera_timer tz("fill: alloc (zero)");
        if (!bv.empty()) {
            axera_host_pool().run((int64_t) bv.size(), [&](int64_t i) { memset(bv[(size_t) i].ptr, 0, bv[(size_t) i].len); });
        }
    }
    std::map<std::string, std::atomic<size_t>> skipped_written;
    for (const auto & [n, c] : banks) {
        if (n.find("cos_sin_cache") != std::string::npos) {
            continue;
        }
        const size_t bn = bank_n.at(n);
        if (bn >= ((size_t) 1 << 20)) {
            std::smatch mt;
            if (std::regex_match(n, mt, re)) {
                const std::string tail = mt[3];
                if (tail.rfind("w_", 0) == 0) {
                    skipped_written.try_emplace(n, 0u);
                }
            }
        }
    }
    auto slot = [&](const std::string & n, int b) -> uint8_t * {
        if (!banks.count(n) || !bank_n.count(n)) {
            GGML_ABORT("axera qwen35_moe_sgl: bank %s is not in the decode ABI\n", n.c_str());
        }
        const axera_cmm & c = banks.at(n);
        const size_t      bb = bank_n.at(n) / NB;
        GGML_ASSERT(bb * NB == bank_n.at(n));
        return (uint8_t *) c->vir + (size_t) b * bb;
    };
    // floats into a bank slot (BF16 or FP32 by the ABI)
    auto put = [&](const std::string & n, int b, const std::vector<float> & v, float scale = 1.0f) {
        if (!bank_n.count(n) || !dtype.count(n)) {
            GGML_ABORT("axera qwen35_moe_sgl: bank %s is not in the decode ABI\n", n.c_str());
        }
        const size_t bb = bank_n.at(n) / NB;
        uint8_t *    d  = slot(n, b);
        if (dtype.at(n) == 3) {
            if (v.size() * 4 != bb) {
                GGML_ABORT("axera qwen35_moe_sgl: %s f32 %zu floats, bank slot %zu bytes\n", n.c_str(), v.size(), bb);
            }
            std::vector<float> tmp(v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                tmp[i] = v[i] * scale;
            }
            memcpy(d, tmp.data(), bb);
        } else {
            if (v.size() * 2 != bb) {
                GGML_ABORT("axera qwen35_moe_sgl: %s bf16 %zu floats, bank slot %zu bytes\n", n.c_str(), v.size(), bb);
            }
            std::vector<float> scaled(scale == 1.0f ? 0 : v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                if (scale != 1.0f) {
                    scaled[i] = v[i] * scale;
                }
            }
            std::vector<ggml_bf16_t> tmp(v.size());
            ggml_fp32_to_bf16_row(scale == 1.0f ? v.data() : scaled.data(), tmp.data(), v.size());
            memcpy(d, tmp.data(), bb);
        }
        if (auto it = skipped_written.find(n); it != skipped_written.end()) {
            it->second.fetch_add(bb, std::memory_order_relaxed);
        }
    };
    // an NVFP4 tensor's optional standard GGUF scale sidecar ("<tensor>.weight" -> "<tensor>.scale")
    auto nv_scale = [&](const ggml_tensor * w, int64_t i) -> const ggml_tensor * {
        std::string n = w->name;
        const std::string suffix = ".weight";
        if (n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
            n.resize(n.size() - suffix.size());
        }
        n += ".scale";
        auto it = t.find(n);
        if (it == t.end()) {
            return nullptr;
        }
        GGML_ASSERT(it->second->type == GGML_TYPE_F32);
        GGML_ASSERT(i >= 0 && i < ggml_nelements(it->second));
        return it->second;
    };
    // rows r0 .. r0 + nr of a GGUF tensor -> this block's NVFP4 code / scale banks, its global scale at scale2 index
    auto put_nv = [&](const std::string & pre, const std::string & base, const ggml_tensor * w, int64_t r0, int64_t nr,
                      int b, int64_t row0, int64_t s2i, const std::vector<int64_t> * row_src = nullptr,
                      const std::vector<int64_t> * blk_src = nullptr, const std::string & sname = "",
                      const std::string & zname = "", int64_t s2src = 0) -> float {
        const std::string qn = pre + base;
        const std::string sn = sname.empty() ? qn + "_scale" : sname;
        const std::string zn = zname.empty() ? qn + "_scale2" : zname;
        const int64_t     K  = w->ne[0];
        uint8_t *         q  = slot(qn, b);
        uint8_t *         s  = slot(sn, b);
        GGML_ASSERT((size_t) (row0 + nr) * (K / 2) <= bank_n.at(qn) / NB);
        GGML_ASSERT((size_t) (row0 + nr) * (K / 16) <= bank_n.at(sn) / NB);
        GGML_ASSERT((size_t) (s2i + 1) * sizeof(float) <= bank_n.at(zn) / NB);
        float scale2;
        if (w->type == GGML_TYPE_NVFP4) {
            axera_copy_nvfp4_slice(w, r0, nr, q + (size_t) row0 * (K / 2), K / 2, s + (size_t) row0 * (K / 16),
                                   K / 16, row_src, blk_src);
            const ggml_tensor * ws = nv_scale(w, s2src);
            if (!ws) {
                GGML_ABORT("axera qwen35_moe_sgl: NVFP4 tensor %s has no F32 .scale sidecar", w->name);
            }
            scale2 = ((const float *) ws->data)[ggml_nelements(ws) == 1 ? 0 : s2src];
        } else {
            scale2 = row_src || blk_src
                         ? axera_quantize_nvfp4_slice_perm(w, r0, nr, row_src, blk_src,
                                                           q + (size_t) row0 * (K / 2), K / 2,
                                                           s + (size_t) row0 * (K / 16), K / 16)
                         : axera_quantize_nvfp4_slice(w, r0, nr, q + (size_t) row0 * (K / 2), K / 2,
                                                      s + (size_t) row0 * (K / 16), K / 16);
        }
        ((float *) slot(zn, b))[s2i] = scale2;
        if (auto it = skipped_written.find(qn); it != skipped_written.end()) {
            it->second.fetch_add((size_t) nr * (size_t) (K / 2), std::memory_order_relaxed);
        }
        if (auto it = skipped_written.find(sn); it != skipped_written.end()) {
            it->second.fetch_add((size_t) nr * (size_t) (K / 16), std::memory_order_relaxed);
        }
        return scale2;
    };
    // GGUF tiles the 32 GDN value heads; the kernels want HF grouped order. row_src undoes it for output rows,
    // blk_src for the 16-input blocks of an input-column permutation.
    auto head_rows = [&](int64_t rows) {
        std::vector<int64_t> m(rows);
        const int64_t        hr = rows / VH;
        for (int64_t r = 0; r < rows; ++r) {
            m[r] = tiled((int) (r / hr)) * hr + r % hr;
        }
        return m;
    };
    auto head_blocks = [&](int64_t K) {
        std::vector<int64_t> m(K / 16);
        const int64_t        hb = K / VH / 16;
        for (int64_t g = 0; g < K / 16; ++g) {
            m[g] = tiled((int) (g / hb)) * hb + g % hb;
        }
        return m;
    };
    auto head_perm = [&](const std::vector<float> & v) {  // GGUF's tiled value-head order -> HF grouped order
        std::vector<float> u(VH);
        for (int h = 0; h < VH; ++h) {
            u[h] = v[tiled(h)];
        }
        return u;
    };

    // Opt-in 160 MiB 4 KiB-aligned /dev/nvme_cmm staging buffer for CPU-repacked NVFP4 weights
    // (covers 144 MiB MoE expert tensors in one DMA ioctl). Default OFF so CPU-repacked weights keep fast OS pread/mmap.
    const bool want_nvme_staging = []() {
        const char * e = std::getenv("GGML_AXERA_NVME_CMM_STAGING");
        return e && std::atoi(e) != 0;
    }() && nvme_cmm::env_mode() != nvme_cmm::Mode::OFF;
    axera_cmm nvme_stage;
    if (want_nvme_staging) {
        nvme_stage = axera_cmm_try_alloc_raw_aligned(((size_t) 160 << 20) + 8192u, nvme_cmm::kPageBytes);
        if (nvme_stage) {
            nvme_stage->invalidate();
            GGML_LOG_INFO("axera qwen35_moe_sgl: opt-in GGML_AXERA_NVME_CMM_STAGING=1 enabled (160 MiB 4 KiB-aligned staging)\n");
        }
    }
    auto stage_nvfp4 = [&](const ggml_tensor * w, ggml_tensor & view_out) -> const ggml_tensor * {
        if (nvme_stage && w && w->type == GGML_TYPE_NVFP4) {
            std::string path;
            uint64_t    file_off = 0;
            size_t      nbytes   = 0;
            if (axera_tensor_file_loc(w, path, file_off, nbytes)) {
                const size_t align_shift = (size_t) (file_off & size_t(4095));
                if (nbytes >= nvme_cmm::kPageBytes && align_shift + nbytes <= nvme_stage->size) {
                    void * dst_ptr = (char *) nvme_stage->vir + align_shift;
                    if (axera_nvme_cmm_load_file_range(path, file_off, nvme_stage.get(), dst_ptr, nbytes)) {
                        view_out      = *w;
                        view_out.data = dst_ptr;
                        return &view_out;
                    }
                }
            }
        }
        return w;
    };

    axera_timer tl("fill: layers");
    for (int b = 0; b < NB; ++b) {
        for (int phase = 0; phase < 4; ++phase) {
            const int         il = 4 * b + phase;
            const std::string pa = "b" + std::to_string(phase) + "_attn_";
            const std::string pm = "b" + std::to_string(phase) + "_moe_";
            read.clear();
            if (phase < 3) {  // gated delta net
                put(pa + "input_norm_w", b, f32_once(T(il, "attn_norm.weight")));
                const ggml_tensor * qkv_raw = T(il, "attn_qkv.weight");
                ggml_tensor         qkv_stg{};
                const ggml_tensor * qkv = stage_nvfp4(qkv_raw, qkv_stg);
                GGML_ASSERT(qkv->ne[0] % 16 == 0 && qkv->ne[1] == 2048 + 2048 + 4096);
                const std::vector<int64_t> vr = head_rows(4096);
                put_nv(pa, "w_q", qkv, 0, 2048, b, 0, 0, nullptr, nullptr, "", "", 0);
                put_nv(pa, "w_k", qkv, 2048, 2048, b, 0, 0, nullptr, nullptr, "", "", 2048);
                put_nv(pa, "w_v", qkv, 4096, 4096, b, 0, 0, &vr, nullptr, "", "", 4096);
                if (!keep) {
                    axera_drop_mapped(qkv_raw);
                }
                {
                    const ggml_tensor * w_raw = T(il, "attn_gate.weight");
                    ggml_tensor         w_stg{};
                    const ggml_tensor * w = stage_nvfp4(w_raw, w_stg);
                    const std::vector<int64_t> m = head_rows(ggml_nrows(w));
                    put_nv(pa, "w_z", w, 0, ggml_nrows(w), b, 0, 0, &m);
                }
                for (const auto & [base, g] : { std::pair<const char *, const char *>{ "w_a", "ssm_alpha.weight" },
                                                { "w_b", "ssm_beta.weight" } }) {
                    const ggml_tensor * w_raw = T(il, g);
                    ggml_tensor         w_stg{};
                    const ggml_tensor * w = stage_nvfp4(w_raw, w_stg);
                    const std::vector<int64_t> m = head_rows(ggml_nrows(w));
                    put_nv(pa, base, w, 0, ggml_nrows(w), b, 0, 0, &m);
                }
                {
                    const ggml_tensor * w_raw = T(il, "ssm_out.weight");
                    ggml_tensor         w_stg{};
                    const ggml_tensor * w = stage_nvfp4(w_raw, w_stg);
                    const std::vector<int64_t> m = head_blocks(w->ne[0]);
                    put_nv(pa, "w_o", w, 0, ggml_nrows(w), b, 0, 0, nullptr, &m);
                }
                const std::vector<float> a = f32_once(T(il, "ssm_a"));
                std::vector<float>       al(VH);
                for (int h = 0; h < VH; ++h) {
                    al[h] = logf(-a[tiled(h)]);  // GGUF ssm_a = -exp(A_log)
                }
                put(pa + "a_log", b, al);
                put(pa + "dt_bias", b, head_perm(f32_once(T(il, "ssm_dt.bias"))));
                put(pa + "o_norm_w", b, f32_once(T(il, "ssm_norm.weight")));
                const ggml_tensor *      w  = T(il, "ssm_conv1d.weight");
                const std::vector<float> cv = f32_once(w);
                const int64_t            tp = w->ne[0];
                for (char c : { 'q', 'k', 'v' }) {
                    const int64_t C  = (int64_t) bank_n.at(pa + std::string("w_") + c + "_conv") / NB / (tp * 2);
                    const int64_t v0 = w->ne[1] - C;
                    std::vector<float> u((size_t) C * tp);
                    for (int64_t r = 0; r < C; ++r) {
                        const int64_t hr  = C / VH;
                        const int64_t src = c == 'v' ? v0 + tiled((int) (r / hr)) * hr + r % hr
                                                     : (c == 'q' ? 0 : C) + r;
                        memcpy(&u[(size_t) r * tp], &cv[(size_t) src * tp], tp * sizeof(float));
                    }
                    put(pa + std::string("w_") + c + "_conv", b, u);
                }
            } else {  // gated attention
                put(pa + "w_norm_attn", b, f32_once(T(il, "attn_norm.weight")));
                put(pa + "w_norm_q", b, f32_once(T(il, "attn_q_norm.weight")), 1.0f / std::sqrt(256.0f));
                put(pa + "w_norm_k", b, f32_once(T(il, "attn_k_norm.weight")));
                for (const char * n : { "q", "k", "v", "o" }) {
                    const std::string g = std::string("attn_") + (n[0] == 'o' ? "output" : n) + ".weight";
                    const ggml_tensor * w_raw = T(il, g);
                    ggml_tensor         w_stg{};
                    const ggml_tensor * w = stage_nvfp4(w_raw, w_stg);
                    put_nv(pa, std::string("w_") + n, w, 0, ggml_nrows(w), b, 0, 0, nullptr, nullptr,
                           pa + "w_scale_" + n, pa + "w_scale2_" + n);
                }
            }
            // MoE of this layer
            put(pm + "input_norm_w", b, f32_once(T(il, "post_attention_norm.weight")));
            put(pm + "shared_expert_gate", b, f32_once(T(il, "ffn_gate_inp_shexp.weight")));
            put(pm + "w_route", b, f32_once(T(il, "ffn_gate_inp.weight")));
            put(pm + "w_scale_route", b, std::vector<float>(256, 1.0f));
            ((float *) slot(pm + "w_scale2_route", b))[0] = 1.0f;
            {
                const ggml_tensor * g_raw = T(il, "ffn_gate_exps.weight");
                const ggml_tensor * u_raw = T(il, "ffn_up_exps.weight");
                const ggml_tensor * d_raw = T(il, "ffn_down_exps.weight");
                GGML_ASSERT(g_raw->ne[0] == u_raw->ne[0] && g_raw->ne[1] == u_raw->ne[1] && g_raw->ne[2] == u_raw->ne[2]);
                const int64_t F = g_raw->ne[1], E = g_raw->ne[2];
                // Process gate, up, down experts sequentially per tensor so a single 160 MiB /dev/nvme_cmm staging
                // buffer covers each 144 MiB expert tensor and OS pread/mmap also enjoys sequential disk locality.
                const std::string sg = pm + "w_scale_gate", zg = pm + "w_scale2_gate";
                {
                    ggml_tensor         g_stg{};
                    const ggml_tensor * g = stage_nvfp4(g_raw, g_stg);
                    axera_host_pool().run(E, [&](int64_t e) {
                        put_nv(pm, "w_gate", g, e * F, F, b, e * 2 * F, e * 2, nullptr, nullptr, sg, zg, e);
                    });
                    if (!keep) {
                        axera_drop_mapped(g_raw);
                    }
                }
                {
                    ggml_tensor         u_stg{};
                    const ggml_tensor * u = stage_nvfp4(u_raw, u_stg);
                    axera_host_pool().run(E, [&](int64_t e) {
                        put_nv(pm, "w_gate", u, e * F, F, b, e * 2 * F + F, e * 2 + 1, nullptr, nullptr, sg, zg, e);
                    });
                    if (!keep) {
                        axera_drop_mapped(u_raw);
                    }
                }
                const int64_t Rd = d_raw->ne[1], Ed = d_raw->ne[2];
                const std::string sd = pm + "w_scale_down", zd = pm + "w_scale2_down";
                {
                    ggml_tensor         d_stg{};
                    const ggml_tensor * d = stage_nvfp4(d_raw, d_stg);
                    axera_host_pool().run(Ed, [&](int64_t e) {
                        put_nv(pm, "w_down", d, e * Rd, Rd, b, e * Rd, e, nullptr, nullptr, sd, zd, e);
                    });
                    if (!keep) {
                        axera_drop_mapped(d_raw);
                    }
                }
            }
            for (const char * n : { "gate", "up", "down" }) {
                const std::string g = std::string("ffn_") + n + "_shexp.weight";
                const ggml_tensor * w_raw = T(il, g);
                ggml_tensor         w_stg{};
                const ggml_tensor * w = stage_nvfp4(w_raw, w_stg);
                const std::string base = std::string("w_shared_expert_mlp_") + n;
                put_nv(pm, base, w, 0, ggml_nrows(w), b, 0, 0, nullptr, nullptr,
                       pm + "w_scale_shared_expert_mlp_" + n, pm + "w_scale2_shared_expert_mlp_" + n);
            }
            if (!keep) {
                for (const ggml_tensor * w : read) {
                    axera_drop_mapped(w);
                }
            }
        }
    }
    tl.stop();
    for (const auto & [n, cnt] : skipped_written) {
        const size_t got = cnt.load(std::memory_order_relaxed);
        const size_t exp = bank_n.at(n);
        if (got != exp) {
            GGML_ABORT("axera qwen35_moe_sgl: skipped-zero bank %s wrote %zu != %zu bytes\n", n.c_str(), got, exp);
        }
    }
    {
        axera_timer tf("fill: flush");
        for (auto & [n, c] : banks) {
            c->flush();
        }
    }
    axera_bank_sum("qwen35_moe_sgl", banks);
}

void qwen35_moe_sgl::init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node, int L_, int H_) {
    L = L_;
    H = H_;
    GGML_ASSERT(L == 4 * NB);
    ord.assign(L, 0);
    int ng = 0, na = 0;
    for (int il = 0; il < L; ++il) {
        const bool g = t.count("blk." + std::to_string(il) + ".ssm_a") > 0;
        if (g != (il % 4 != 3)) {
            GGML_ABORT("axera qwen35_35b_a3b: layer %d is not the 3 delta-net + 1 attention pattern\n", il);
        }
        ord[il] = g ? ng++ : na++;
    }
    const kernel & dk = man.get("decode");
    const kernel & gk = man.get("prefill.gdn");
    const kernel & ak = man.get("prefill.attn");
    const kernel & mk = man.get("prefill.moe");
    banks.clear();
    {
        axera_timer tb("init: banks");
        const rope  rq(rope_node, names.find("inp_pos"), 1);
        fill(t, dk, rq);
    }
    ST2  = axera_cmm_alloc(B("b0_attn_state_in")->size);
    CQ2  = axera_cmm_alloc(B("b0_attn_q_conv_state_in")->size);
    CK2  = axera_cmm_alloc(B("b0_attn_k_conv_state_in")->size);
    CV2  = axera_cmm_alloc(B("b0_attn_v_conv_state_in")->size);
    ONES = axera_cmm_alloc(4096);
    for (int i = 0; i < 1024; ++i) {
        ((float *) ONES->vir)[i] = 1.0f;
    }
    ONES->flush();
    ZERO = axera_cmm_alloc(4096);
    const bool   split   = logical("b3_kv0") > 0;  // one KV input per attention layer
    int          kv_dtype = 0;
    for (const auto & d : dk.desc->in) {
        if (d.name == "b3_kv0" || d.name == "b3_kv") {
            kv_dtype = d.dtype;
            break;
        }
    }
    // AX_ENGINE_DATA_TYPE_T: 9 = BFLOAT16 (2 bytes), 11 = FLOAT8_E4M3 (1 byte).
    GGML_ASSERT(kv_dtype == 9 || kv_dtype == 11);
    const size_t kv_elem_b = kv_dtype == 11 ? 1 : 2;
    const size_t page_kv  = (size_t) 2 * PG * 2 * 256 * kv_elem_b;
    const int    NP      = (int) (split ? logical("b3_kv0") / page_kv : logical("b3_kv") / (NB * page_kv));  // pages
    GGML_ASSERT(NP >= 2);
    // Always reserve the final allocated page exclusively as kv_scratch_page outside [0, kv_pool_pages)
    // so dummy/padded KV scatter writes can never collide with a live user page (including at CTX=262144).
    kv_pages             = NP - 1;
    kv_pool_pages        = NP - 1;
    kv_alloc_pages       = NP;
    kv_scratch_page      = NP - 1;
    kv_total_pages       = NP;
    kv_page_b            = page_kv;
    kv_split             = split;
    KVL.clear();
    KV_ALL.reset();
    if (split) {
        kv_pages = std::min(NP - 1, llm_kv_pages(NP, PG));
        // Unified multi-slot KV allocates cells at 1-token granularity, so up to (n_seq_max - 1) extra
        // partial pages can be active simultaneously; +1 dedicated scratch page isolates padded/dummy KV writes.
        const int slack = axera_n_seq_max() > 1 ? (int) axera_n_seq_max() - 1 : 0;
        kv_pool_pages   = std::min(NP - 1, kv_pages + slack);
        kv_alloc_pages  = kv_pool_pages + 1;
        kv_scratch_page = kv_alloc_pages - 1;
        GGML_ASSERT(kv_pool_pages >= 1 && kv_pool_pages < kv_alloc_pages && kv_alloc_pages <= NP);
        GGML_ASSERT(kv_scratch_page == kv_pool_pages);
        const size_t layer_kv_b = (size_t) kv_alloc_pages * page_kv;
        KV_ALL = axera_cmm_alloc((size_t) NB * layer_kv_b);
        memset(KV_ALL->vir, 0, KV_ALL->size);
        KV_ALL->flush();
        for (int j = 0; j < NB; ++j) {
            GGML_ASSERT(logical("b3_kv" + std::to_string(j)) == (size_t) NP * page_kv);
            KVL.push_back(axera_cmm_view(KV_ALL.get(), (size_t) j * layer_kv_b, layer_kv_b));
        }
        GGML_LOG_INFO("axera qwen35_moe_sgl: KV pools of %d (+%d pool/scratch) of the kernels' %d pages (%lld cells), %.2f GiB (contiguous)\n",
                      kv_pages, kv_alloc_pages - kv_pages, NP,
                      (long long) kv_pages * PG, NB * (double) kv_alloc_pages * page_kv / 1073741824.0);
    }
    kv_cells = (int64_t) kv_pages * PG;
    auto alloc_nc_zero = [](size_t bytes) -> axera_cmm {
        axera_cmm c = axera_cmm_alloc_nc(bytes);
        memset(c->vir, 0, c->size);
        return c;
    };
    DX      = axera_cmm_alloc(dk.in_bytes("x"));
    DA      = axera_cmm_alloc(dk.in_bytes("attention"));
    DOUT    = axera_cmm_alloc(dk.out_bytes("output"));
    DPOS    = alloc_nc_zero(dk.in_bytes("position_ids"));
    INDICES = axera_cmm_alloc((size_t) NP * sizeof(int32_t));
    PX      = axera_cmm_alloc((size_t) WN * H * sizeof(ggml_bf16_t));
    PA      = axera_cmm_alloc((size_t) WN * H * sizeof(ggml_bf16_t));
    XB      = axera_cmm_alloc((size_t) WN * H * sizeof(ggml_bf16_t));
    POS     = axera_cmm_alloc((size_t) WN * ak.in_bytes("position_ids") / PG);
    META    = axera_cmm_alloc_nc(META_BYTES);  // host-written scalars: 32B-aligned per tensor, non-cached so NPU sees writes directly
    AX      = (int) (ak.in_bytes("position_ids") / (PG * sizeof(int32_t)));
    GPT     = axera_cmm_alloc((size_t) AX * 128 * sizeof(int32_t));
    PBIG    = axera_cmm_alloc((size_t) AX * WN * sizeof(int32_t));
    GGML_ASSERT((AX == 1 || AX == 3) && (int64_t) NP * PG == man.context && dk.in_bytes("indices") == INDICES->size);
    for (int i = 0; i < NP; ++i) {
        ((int32_t *) INDICES->vir)[i] = i;
    }
    INDICES->flush();

    // The token embedding table is the one weight this adapter runs through the NPU's gather instead of the CPU's
    // GET_ROWS. The manifest supplies the two vocabulary gathers when it names them; otherwise the adapter's embedded
    // copies are used. 4096 padded rows serve a prefill chunk and one row serves decode. The table is converted once;
    // the output of the one-row kernel lands directly in DX. A table that does not match either gather is fatal: this
    // path has no host GET_ROWS fallback.
    {
        axera_timer te("init: token embedding");
        auto it = t.find("token_embd.weight");
        if (it == t.end()) {
            GGML_ABORT("axera qwen35_35b_a3b: the model has no token_embd.weight for the NPU gather\n");
        }
        {
            const ggml_tensor * tw = it->second;
            const auto & k4 = man.has("vocab_embedding_4096") ? man.get("vocab_embedding_4096") :
                man.load_memory("vocab_embedding_4096", std::vector<char>(
                    (const char *) VOCAB_EMBEDDING_AXMODEL,
                    (const char *) VOCAB_EMBEDDING_AXMODEL + VOCAB_EMBEDDING_AXMODEL_SIZE));
            const auto & k1 = man.has("vocab_embedding_1") ? man.get("vocab_embedding_1") :
                man.load_memory("vocab_embedding_1", std::vector<char>(
                    (const char *) VOCAB_EMBEDDING_1_AXMODEL,
                    (const char *) VOCAB_EMBEDDING_1_AXMODEL + VOCAB_EMBEDDING_1_AXMODEL_SIZE));
            const size_t wb = k4.in_bytes("weight");
            const size_t ob = k4.out_bytes("output_flat");
            GGML_ASSERT(k4.in_bytes("input_flat") == WN * sizeof(int32_t) && ob == (size_t) WN * H * sizeof(ggml_bf16_t));
            GGML_ASSERT(k1.in_bytes("input_flat") == sizeof(int32_t) && k1.in_bytes("weight") == wb &&
                        k1.out_bytes("output_flat") == (size_t) H * sizeof(ggml_bf16_t));
            if (tw->ne[0] != H || wb != (size_t) tw->ne[0] * tw->ne[1] * sizeof(ggml_bf16_t)) {
                GGML_ABORT("axera qwen35_35b_a3b: token embedding [%lld, %lld] does not match the NPU gather (%zu bytes)\n",
                           (long long) tw->ne[1], (long long) tw->ne[0], wb);
            }
            tok_w = tw;  // (embw_make() builds the NPU table on first use)
            EMBW.reset();
            EMBI = axera_cmm_alloc(WN * sizeof(int32_t));
            emb4k = {};
            emb4k.k = &k4;
            emb4k.in.assign(k4.info->nInputSize, {});
            emb4k.out.assign(k4.info->nOutputSize, {});
            emb4k.in[k4.input("input_flat")] = axera_io(EMBI, EMBI->size);
            emb4k.out[k4.output("output_flat")] = axera_io(XB, (uint32_t) ob);
            emb1 = {};
            emb1.k = &k1;
            emb1.in.assign(k1.info->nInputSize, {});
            emb1.out.assign(k1.info->nOutputSize, {});
            emb1.in[k1.input("input_flat")] = axera_io(EMBI, (uint32_t) k1.in_bytes("input_flat"));
            emb1.out[k1.output("output_flat")] = axera_io(DX, (uint32_t) k1.out_bytes("output_flat"));
            emb = true;
            // The NPU table and gather by default: a 4096-row chunk's embedding takes 0.7 ms instead of about 10 ms
            // on the CPU. GGML_AXERA_EMBED_HOST=1 trades that for 0.97 GiB of CMM: rows are read from the GGUF on
            // the CPU and the table is only built if MTP asks for it.
            const bool host_rows = getenv("GGML_AXERA_EMBED_HOST") != nullptr;
            if (!host_rows) {
                embw_make();
            }
            GGML_LOG_INFO("axera qwen35_35b_a3b: token embedding [%lld, %lld] %s; %.2f GiB on the NPU (%s)%s\n",
                          (long long) tw->ne[1], (long long) tw->ne[0], host_rows ? "read on the CPU" : "gathered on the NPU",
                          wb / 1073741824.0, man.has("vocab_embedding_4096") ? "manifest kernels" : "embedded kernels",
                          host_rows ? " once MTP needs it" : "");
        }
    }

    // decode: the banks, its own rows and paging. Optional smaller-context kernels share every pointer except the
    // page table, RoPE prefix and KV extent, so switching a decode bucket does not copy weights or cache state.
    auto bind_decode = [&](const kernel & k, call & c, std::array<int, 4> & state) {
        c   = {};
        c.k = &k;
        for (const auto & d : k.desc->in) {
            const std::string & n = d.name;
            // the decode kernels name the four pools directly (b0_attn_state_in, ...), not with the short names of a
            // layer-local kernel; miss this and every decode bucket keeps reading the pool bound at load time
            const int st = state_kind(n);
            if (st >= 0) {
                state[st] = (int) c.in.size();
            }
            if (n == "indptr") {
                c.in.push_back(axera_io(META.get(), (char *) META->vir + META_INDPTR, d.bytes));
            } else if (n == "last_page_len") {
                c.in.push_back(axera_io(META.get(), (char *) META->vir + META_LASTLEN, d.bytes));
            } else if (n == "cache_location") {
                c.in.push_back(axera_io(META.get(), (char *) META->vir + META_CLOC, d.bytes));
            } else {
                const axera_cmm * b = n == "x" ? &DX : n == "attention" ? &DA : n == "position_ids" ? &DPOS :
                                      n == "indices" ? &INDICES : nullptr;
                if (split && n.rfind("b3_kv", 0) == 0) {
                    c.in.push_back(kv_io(std::stoi(n.substr(5)), d.bytes));
                } else {
                    c.in.push_back(axera_io(b ? *b : B(n), d.bytes));
                }
            }
        }
        c.out.push_back(axera_io(DOUT, k.out_bytes("output")));
    };
    bind_decode(dk, dec, dec_state);
    dec_more.clear();
    static const bool decode_buckets = [] {
        const char * e = std::getenv("GGML_AXERA_DECODE_BUCKET");
        return !e || std::atoi(e) != 0;
    }();
    if (split && decode_buckets) {
        for (const char * role : { "decode16k", "decode64k" }) {
            if (!man.has(role)) {
                continue;
            }
            const kernel & k  = man.get(role);
            const int      np = (int) (k.in_bytes("b3_kv0") / page_kv);
            if (np <= 0 || np >= NP) {
                GGML_ABORT("axera qwen35_moe_sgl: %s has %d of the base's %d pages\n", role, np, NP);
            }
            dec_more.emplace_back();
            dec_more.back().pages = np;
            bind_decode(k, dec_more.back().c, dec_more.back().state);
        }
        std::sort(dec_more.begin(), dec_more.end(), [](const dec_more_t & a, const dec_more_t & b) {
            return a.pages < b.pages;
        });
        for (const auto & d : dec_more) {
            GGML_LOG_INFO("axera qwen35_moe_sgl: decode bucket %s: %d pages (%lld cells)\n",
                          d.c.k->desc->role.c_str(), d.pages, (long long) d.pages * PG);
        }
    }

    // prefill: per layer and state parity, the slices of the decode banks of its phase and block. Both parities are
    // bound once: a page only swaps the four state pools and selects the other call, no IO scanning per layer.
    pre_attn[0].assign(L, {});
    pre_attn[1].assign(L, {});
    pre_tail[0].assign(L, {});
    pre_tail[1].assign(L, {});
    pre_big3840[0].assign(L, {});
    pre_big3840[1].assign(L, {});
    pre_big4096[0].assign(L, {});
    pre_big4096[1].assign(L, {});
    pre_moe.assign(L, {});
    auto meta = [&](size_t off, uint32_t bytes) {
        return axera_io(META.get(), (char *) META->vir + off, bytes);
    };
    auto state_second = [&](const std::string & in, int il, uint32_t bytes) {
        const axera_cmm & s2 = in == "state_in" ? ST2 : in == "q_conv_state_in" ? CQ2 : in == "k_conv_state_in" ? CK2 : CV2;
        return axera_io(s2.get(), (char *) s2->vir + (size_t) ord[il] * bytes, bytes);
    };
    for (int par = 0; par < 2; ++par) {
        for (int il = 0; il < L; ++il) {
            const int         phase = il % 4, blk = il / 4;
            const std::string pa = "b" + std::to_string(phase) + "_attn_";
            call &            c = pre_attn[par][il];
            c.k                 = phase == 3 ? &ak : &gk;
            for (const auto & d : c.k->desc->in) {
                const std::string & n = d.name;
                c.ix = n == "x" ? (int) c.in.size() : c.ix;
                if (n == "x") {
                    c.in.push_back(axera_io(PX, d.bytes));
                } else if (n == "position_ids") {
                    c.ipos = (int) c.in.size();
                    c.in.push_back(axera_io(POS, d.bytes));
                } else if (n == "valid_tokens") {
                    c.in.push_back(meta(META_VALID, d.bytes));
                } else if (n == "indptr") {
                    c.in.push_back(meta(META_INDPTR, d.bytes));
                } else if (n == "indices") {
                    c.in.push_back(axera_io(INDICES, d.bytes));
                } else if (n == "cache_location") {
                    c.in.push_back(meta(META_CLOC, d.bytes));
                } else if (n.find("scale2") != std::string::npos) {
                    c.in.push_back(part(pa + n, blk, d.bytes));
                } else if (n.rfind("w_zeropoint_", 0) == 0) {
                    c.in.push_back(axera_io(ZERO, d.bytes));
                } else if (n == "paged_kv_cache") {
                    c.in.push_back(kv_io(ord[il], d.bytes));
                } else if (n == "cos_sin_cache") {
                    c.in.push_back(axera_io(B("b3_attn_cos_sin_cache"), d.bytes));
                } else if (n == "state_in" || n == "q_conv_state_in" || n == "k_conv_state_in" || n == "v_conv_state_in") {
                    c.in.push_back(par == 0 ? slice("b0_attn_" + n, ord[il], d.bytes) : state_second(n, il, d.bytes));
                } else {
                    static const std::map<std::string, std::string> A = { { "x_norm_w", "w_norm_attn" }, { "q_norm_w", "w_norm_q" },
                                                                           { "k_norm_w", "w_norm_k" } };
                    c.in.push_back(slice(pa + (A.count(n) ? A.at(n) : n), blk, d.bytes));
                }
            }
            for (const auto & d : c.k->desc->out) {
                const std::string & n = d.name;
                if (n == "output" || n == "residual_out") {
                    (n == "output" ? c.iout : c.ires) = (int) c.out.size();
                    c.out.push_back(axera_io(PA, d.bytes));
                } else {  // <x>_out: the other state set
                    const std::string in = n.substr(0, n.size() - 4) + "_in";
                    c.out.push_back(par == 0 ? state_second(in, il, d.bytes) : slice("b0_attn_" + in, ord[il], d.bytes));
                }
            }
        }
    }
    const bool gdn_tail = man.has("prefill.gdn128");
    const bool attn_tail = man.has("prefill.attn128");
    if (gdn_tail || attn_tail) {
        const kernel & tgk = gdn_tail ? man.get("prefill.gdn128") : gk;
        const kernel & tak = attn_tail ? man.get("prefill.attn128") : ak;
        for (int par = 0; par < 2; ++par) {
            for (int il = 0; il < L; ++il) {
                const int         phase = il % 4, blk = il / 4;
                const bool        gdn   = phase != 3;
                if ((gdn && !gdn_tail) || (!gdn && !attn_tail)) {
                    continue;
                }
                const std::string pa = "b" + std::to_string(phase) + "_attn_";
                call &            c = pre_tail[par][il];
                c.k                 = gdn ? &tgk : &tak;
                for (const auto & d : c.k->desc->in) {
                    const std::string & n = d.name;
                    c.ix = n == "x" ? (int) c.in.size() : c.ix;
                    if (n == "x") {
                        c.in.push_back(axera_io(PX, d.bytes));
                    } else if (n == "position_ids") {
                        c.ipos = (int) c.in.size();
                        c.in.push_back(axera_io(GPT, d.bytes));
                    } else if (n == "valid_tokens") {
                        c.in.push_back(meta(META_VALID, d.bytes));
                    } else if (n == "indptr") {
                        c.in.push_back(meta(META_INDPTR, d.bytes));
                    } else if (n == "indices") {
                        c.in.push_back(axera_io(INDICES, d.bytes));
                    } else if (n == "cache_location") {
                        c.in.push_back(meta(META_CLOC, d.bytes));
                    } else if (n.find("scale2") != std::string::npos) {
                        c.in.push_back(part(pa + n, blk, d.bytes));
                    } else if (n.rfind("w_zeropoint_", 0) == 0) {
                        c.in.push_back(axera_io(ZERO, d.bytes));
                    } else if (n == "paged_kv_cache") {
                        c.in.push_back(kv_io(ord[il], d.bytes));
                    } else if (n == "cos_sin_cache") {
                        c.in.push_back(axera_io(B("b3_attn_cos_sin_cache"), d.bytes));
                    } else if (n == "state_in" || n == "q_conv_state_in" || n == "k_conv_state_in" ||
                               n == "v_conv_state_in") {
                        c.in.push_back(par == 0 ? slice("b0_attn_" + n, ord[il], d.bytes) : state_second(n, il, d.bytes));
                    } else {
                        static const std::map<std::string, std::string> A = {
                            { "x_norm_w", "w_norm_attn" }, { "q_norm_w", "w_norm_q" }, { "k_norm_w", "w_norm_k" } };
                        c.in.push_back(slice(pa + (A.count(n) ? A.at(n) : n), blk, d.bytes));
                    }
                }
                for (const auto & d : c.k->desc->out) {
                    const std::string & n = d.name;
                    if (n == "output" || n == "residual_out") {
                        (n == "output" ? c.iout : c.ires) = (int) c.out.size();
                        c.out.push_back(axera_io(PA, d.bytes));
                    } else {
                        const std::string in = n.substr(0, n.size() - 4) + "_in";
                        c.out.push_back(par == 0 ? state_second(in, il, d.bytes) : slice("b0_attn_" + in, ord[il], d.bytes));
                    }
                }
            }
        }
    }
    auto bind_big = [&](std::vector<call> (&dst)[2], const kernel & k, bool gdn) {
        for (int par = 0; par < 2; ++par) {
            for (int il = 0; il < L; ++il) {
                const int         phase = il % 4, blk = il / 4;
                if ((phase == 3) == gdn) {
                    continue;
                }
                const std::string pa = "b" + std::to_string(phase) + "_attn_";
                call &            c = dst[par][il];
                c.k                 = &k;
                for (const auto & d : c.k->desc->in) {
                    const std::string & n = d.name;
                    c.ix = n == "x" ? (int) c.in.size() : c.ix;
                    if (n == "x") {
                        c.in.push_back(axera_io(PX, d.bytes));
                    } else if (n == "position_ids") {
                        c.ipos = (int) c.in.size();
                        c.in.push_back(axera_io(PBIG, d.bytes));
                    } else if (n == "valid_tokens") {
                        c.in.push_back(meta(META_VALID, d.bytes));
                    } else if (n == "indptr") {
                        c.in.push_back(meta(META_INDPTR, d.bytes));
                    } else if (n == "indices") {
                        c.in.push_back(axera_io(INDICES, d.bytes));
                    } else if (n == "cache_location") {
                        c.in.push_back(meta(META_CLOC, d.bytes));
                    } else if (n.find("scale2") != std::string::npos) {
                        c.in.push_back(part(pa + n, blk, d.bytes));
                    } else if (n.rfind("w_zeropoint_", 0) == 0) {
                        c.in.push_back(axera_io(ZERO, d.bytes));
                    } else if (n == "paged_kv_cache") {
                        c.in.push_back(kv_io(ord[il], d.bytes));
                    } else if (n == "cos_sin_cache") {
                        c.in.push_back(axera_io(B("b3_attn_cos_sin_cache"), d.bytes));
                    } else if (n == "state_in" || n == "q_conv_state_in" || n == "k_conv_state_in" ||
                               n == "v_conv_state_in") {
                        c.in.push_back(par == 0 ? slice("b0_attn_" + n, ord[il], d.bytes) : state_second(n, il, d.bytes));
                    } else {
                        static const std::map<std::string, std::string> A = {
                            { "x_norm_w", "w_norm_attn" }, { "q_norm_w", "w_norm_q" }, { "k_norm_w", "w_norm_k" } };
                        c.in.push_back(slice(pa + (A.count(n) ? A.at(n) : n), blk, d.bytes));
                    }
                }
                for (const auto & d : c.k->desc->out) {
                    const std::string & n = d.name;
                    if (n == "output" || n == "residual_out") {
                        (n == "output" ? c.iout : c.ires) = (int) c.out.size();
                        c.out.push_back(axera_io(PA, d.bytes));
                    } else {
                        const std::string in = n.substr(0, n.size() - 4) + "_in";
                        c.out.push_back(par == 0 ? state_second(in, il, d.bytes) : slice("b0_attn_" + in, ord[il], d.bytes));
                    }
                }
            }
        }
    };
    if (man.has("prefill.gdn3840")) {
        bind_big(pre_big3840, man.get("prefill.gdn3840"), true);
    }
    if (man.has("prefill.gdn4096")) {
        bind_big(pre_big4096, man.get("prefill.gdn4096"), true);
    }
    if (man.has("prefill.attn3840")) {
        bind_big(pre_big3840, man.get("prefill.attn3840"), false);
    }
    if (man.has("prefill.attn4096")) {
        bind_big(pre_big4096, man.get("prefill.attn4096"), false);
    }
    auto bind_moe = [&](std::vector<call> & v, const kernel & k) {
        v.assign(L, {});
        for (int il = 0; il < L; ++il) {
            const int         blk = il / 4;
            const std::string pm = "b" + std::to_string(il % 4) + "_moe_";
            call & m = v[il];
            m.k      = &k;
            for (const auto & d : k.desc->in) {
                const std::string & n = d.name;
                if (n == "x") {
                    m.in.push_back(axera_io(PA, d.bytes));
                } else if (n == "valid_tokens") {
                    m.in.push_back(meta(META_VALID, d.bytes));
                } else if (n == "w_scale2_route" || n.find("scale2_shared") != std::string::npos) {
                    m.in.push_back(part(pm + n, blk, d.bytes));
                } else {  // w_up / w_scale_up / w_scale2_up: the fused gate | up tensor (rows 0:512 gate, 512:1024 up)
                    std::string b = n == "w_up" ? "w_gate" : n == "w_scale_up" ? "w_scale_gate" : n == "w_scale2_up" ? "w_scale2_gate" : n;
                    m.in.push_back(slice(pm + b, blk, d.bytes));
                }
            }
            m.out.push_back(axera_io(PX, k.desc->out[0].bytes));
        }
    };
    bind_moe(pre_moe, mk);
    if (man.has("prefill.moev")) {
        bind_moe(pre_moev, man.get("prefill.moev"));
    }
    pad   = {};
    pad.k = &man.get("prefill.padding");
    for (const auto & d : pad.k->desc->in) {
        if (d.name == "x" || d.name == "activation") {
            pad.in.push_back(axera_io(PA, d.bytes));
        } else if (d.name == "token_count") {
            pad.in.push_back(meta(META_VALID, d.bytes));
        } else {
            GGML_ABORT("axera qwen35_moe_sgl: unexpected padding input %s\n", d.name.c_str());
        }
    }

    // verification (role decode.verify): 2..16 rows (MTP T<=4 or DFlash T=8/16), entry state, accepted-delta
    // prologue, one rank-1 delta per row, Conv history snapshots, and optional runtime DFlash layer taps
    ver = {};
    ver_has_posn = ver_has_ntok = ver_has_valid_kv = ver_has_taps = ver_has_kv_pool = ver_snap_layer_major = false;
    ver_kv_pages = 0;
    VAUX.clear();
    if (man.has("decode.verify")) {
        const kernel & vk          = man.get("decode.verify");
        const bool     ver_is_1blk = vk.find_input("mamba_slots") >= 0;
        for (const auto & d : vk.desc->in) {
            if ((d.name.rfind("b3_kv", 0) == 0 || d.name == "kv_pool" || d.name == "paged_kv_cache" || d.name == "kv_all") && d.dtype != kv_dtype) {
                GGML_ABORT("axera qwen35_moe_sgl: decode.verify's KV dtype does not match the decode kernel\n");
            }
        }
        if (ver_is_1blk) {
            ver_has_taps         = vk.find_input("dflash_taps0") >= 0 || vk.find_input("dflash_taps") >= 0;
            ver_snap_layer_major = true;
            VNPREV               = alloc_nc_zero(sizeof(int32_t));
            if (vk.find_input("dflash_tap_slot") >= 0) {
                VTAP_SLOT = alloc_nc_zero(vk.in_bytes("dflash_tap_slot"));
            }
            ver.k = &vk;
        } else {
            ver_has_posn     = vk.find_input("positions") >= 0;
            ver_has_ntok     = vk.find_input("ntok") >= 0;
            ver_has_valid_kv = vk.find_input("valid_kv_len") >= 0;
            const int vrows  = ver_has_posn ? (int) (vk.in_bytes("positions") / sizeof(int32_t))
                                            : (int) (vk.in_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
            GGML_ASSERT(vrows >= 2 && vrows <= 16 && vk.in_bytes("x") == (size_t) vrows * H * sizeof(ggml_bf16_t) &&
                        vk.out_bytes("output") == (size_t) vrows * H * sizeof(ggml_bf16_t));
            if (ver_has_ntok) {
                GGML_ASSERT(vk.in_bytes("ntok") == sizeof(int32_t));
            }
            VX      = axera_cmm_alloc(vk.in_bytes("x"));
            VOUT    = axera_cmm_alloc(vk.out_bytes("output"));
            if (ver_has_posn) {
                VPOSN = alloc_nc_zero(vk.in_bytes("positions"));
            }
            VPIDS   = alloc_nc_zero(vk.in_bytes("position_ids"));
            VINDPTR = alloc_nc_zero(vk.in_bytes("indptr"));
            VLOC    = alloc_nc_zero(vk.in_bytes("cache_location"));
            if (ver_has_ntok) {
                VNT = alloc_nc_zero(vk.in_bytes("ntok"));
            }
            if (ver_has_valid_kv) {
                VVALID_KV = alloc_nc_zero(vk.in_bytes("valid_kv_len"));
            }
            VNPREV  = alloc_nc_zero(vk.in_bytes("nprev"));
            VST0    = axera_cmm_alloc(logical(STATE_BANK[0]));
            GGML_ASSERT(vk.in_bytes("indices") <= INDICES->size);
            GGML_ASSERT(vk.in_bytes("du") == vk.in_bytes("pu") && vk.in_bytes("dk") == vk.in_bytes("pk") &&
                        vk.in_bytes("dg") == vk.in_bytes("pg"));
            static const char * DN[3] = { "du", "dk", "dg" };
            static const char * SN[3] = { "cqsnap", "cksnap", "cvsnap" };
            {
                const int iq = vk.input("cqsnap");
                const auto & sh = vk.desc->in[iq].shape;
                ver_snap_layer_major = !sh.empty() && sh[0] == 3 * NB && vrows != 3 * NB;
            }
            for (auto & set : VSNAP) {
                for (int k = 0; k < 3; ++k) {
                    set[k] = axera_cmm_alloc(vk.in_bytes(SN[k]));
                    GGML_ASSERT(vk.in_bytes(SN[k]) == (size_t) vrows * logical(STATE_BANK[k + 1]));
                }
            }
            for (auto & set : VDELTA) {
                for (int k = 0; k < 3; ++k) {
                    set[k] = axera_cmm_alloc(vk.in_bytes(DN[k]));
                }
            }
            ver.k = &vk;
            for (const auto & d : vk.desc->in) {
                const std::string & n = d.name;
                const axera_cmm *   b = n == "x" ? &VX : n == "output" ? &VOUT : n == "positions" ? &VPOSN :
                                        n == "position_ids" ? &VPIDS : n == "indptr" ? &VINDPTR : n == "ntok" ? &VNT :
                                        n == "valid_kv_len" ? &VVALID_KV :
                                        n == "cache_location" ? &VLOC : n == "indices" ? &INDICES : n == "nprev" ? &VNPREV : nullptr;
                if (b) {
                    ver.in.push_back(axera_io(*b, d.bytes));
                } else if (state_kind(n) >= 0) {
                    ver.in.push_back(state_io(n));
                } else if (int k = n == DN[0] || n == "pu" ? 0 : n == DN[1] || n == "pk" ? 1 : n == DN[2] || n == "pg" ? 2 : -1;
                           k >= 0) {
                    ver.in.push_back(axera_io(VDELTA[0][k], d.bytes));
                } else if (int k = n == SN[0] ? 0 : n == SN[1] ? 1 : n == SN[2] ? 2 : -1; k >= 0) {
                    ver.in.push_back(axera_io(VSNAP[0][k], d.bytes));
                } else if (n == "dflash_tap_slot") {
                    VTAP_SLOT = alloc_nc_zero(d.bytes);
                    ver.in.push_back(axera_io(VTAP_SLOT, d.bytes));
                } else if (n == "dflash_taps") {
                    VTAPS = axera_cmm_alloc(d.bytes);
                    ver_has_taps = true;
                    ver.in.push_back(axera_io(VTAPS, d.bytes));
                } else if (n == "kv_pool") {
                    ver_has_kv_pool = true;
                    ver_kv_pages = (int) (d.bytes / ((size_t) NB * kv_page_b));
                    if (banks.count("b3_kv") && bank_n.at("b3_kv") >= d.bytes) {
                        ver.in.push_back(axera_io(B("b3_kv"), d.bytes));
                    } else {
                        VKV_POOL = axera_cmm_alloc(d.bytes);
                        ver.in.push_back(axera_io(VKV_POOL, d.bytes));
                    }
                } else if (n.rfind("b3_kv", 0) == 0) {
                    ver.in.push_back(kv_io(std::stoi(n.substr(5)), d.bytes));
                } else if (n == "route_debug") {
                    if (!VROUTE) {
                        VROUTE = axera_cmm_alloc(d.bytes);
                    }
                    ver.in.push_back(axera_io(VROUTE, d.bytes));
                } else if (n == "dflash_fc_w" || n == "dflash_fc_scale" || n == "dflash_fc_scale2" || n == "ctx_raw" ||
                           n == "lm_norm_weight" || n == "lm_head_weight" || n == "lm_head_scale" || n == "lm_head_scale2" ||
                           n == "verify_logits" || n == "verify_ids" || n == "head_x") {
                    VAUX.push_back(axera_cmm_alloc(d.bytes));
                    memset(VAUX.back()->vir, 0, d.bytes);
                    VAUX.back()->flush();
                    ver.in.push_back(axera_io(VAUX.back(), d.bytes));
                } else if (banks.count(n) && bank_n.at(n) == d.bytes) {
                    ver.in.push_back(axera_io(B(n), d.bytes));
                } else {
                    GGML_ABORT("axera qwen35_moe_sgl: decode.verify: unexpected input %s\n", n.c_str());
                }
            }
            for (const auto & d : vk.desc->out) {
                const std::string & n = d.name;
                if (n == "output") {
                    ver.out.push_back(axera_io(VOUT, d.bytes));
                } else if (n == "route_debug") {
                    if (!VROUTE) {
                        VROUTE = axera_cmm_alloc(d.bytes);
                    }
                    ver.out.push_back(axera_io(VROUTE, d.bytes));
                } else {
                    GGML_ABORT("axera qwen35_moe_sgl: decode.verify: unexpected output %s\n", n.c_str());
                }
            }
        }

        app = {};
        const char * pu_n = ver_is_1blk ? "pu0" : "pu";
        const char * pk_n = ver_is_1blk ? "pk0" : "pk";
        const char * pg_n = ver_is_1blk ? "pg0" : "pg";
        if (man.has("gdn.apply") && man.get("gdn.apply").in_bytes("pu") == vk.in_bytes(pu_n)) {
            const kernel & ak = man.get("gdn.apply");
            GGML_ASSERT(ak.in_bytes("state_in") == logical(STATE_BANK[0]) &&
                        ak.out_bytes("state_out") == logical(STATE_BANK[0]) && ak.in_bytes("nprev") == sizeof(int32_t));
            GGML_ASSERT(ak.in_bytes("pu") == vk.in_bytes(pu_n) && ak.in_bytes("pk") == vk.in_bytes(pk_n) &&
                        ak.in_bytes("pg") == vk.in_bytes(pg_n));
            app.k = &ak;
            const axera_cmm * dp = ver_is_1blk ? &B(STATE_BANK[0]) : nullptr;
            for (const auto & d : ak.desc->in) {
                const std::string & n = d.name;
                const axera_cmm *   b = n == "state_in" ? &B(STATE_BANK[0]) : n == "nprev" ? &VNPREV :
                                        n == "pu" ? (dp ? dp : &VDELTA[0][0]) :
                                        n == "pk" ? (dp ? dp : &VDELTA[0][1]) :
                                        n == "pg" ? (dp ? dp : &VDELTA[0][2]) : nullptr;
                if (!b) {
                    GGML_ABORT("axera qwen35_moe_sgl: gdn.apply: unexpected input %s\n", n.c_str());
                }
                app.in.push_back(axera_io(*b, d.bytes));
            }
            for (const auto & d : ak.desc->out) {
                GGML_ASSERT(d.name == "state_out");
                app.out.push_back(axera_io(B(STATE_BANK[0]), d.bytes));
            }
        }
        conv_entry.resize((size_t) (logical(STATE_BANK[1]) + logical(STATE_BANK[2]) + logical(STATE_BANK[3])));
        bind_state();
    }
    dflash_bridge_register_target(true);
    state_image_b = 0;
    for (int k = 0; k < 4; ++k) {
        state_image_b += B(STATE_BANK[k])->size;
        // The prefill calls are bound to these two allocations for the whole run; states_swap only moves the
        // unique_ptrs between B() and the spare set, so parity -> allocation stays fixed and a deferred image can be
        // taken from the set the kernel read even after later swaps.
        state_set[k][0] = B(STATE_BANK[k]).get();
        state_set[k][1] = (k == 0 ? ST2 : k == 1 ? CQ2 : k == 2 ? CK2 : CV2).get();
    }
    ver_rows     = !ver.k ? 0 : ver_has_posn ? (int) (ver.k->in_bytes("positions") / sizeof(int32_t))
                                             : (int) (ver.k->in_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
    max_ver_rows = ver_rows;
    const bool need_multi_slot = axera_n_seq_max() > 1 || (ver.k && ver.k->find_input("mamba_slots") >= 0);
    const char * bdec_role     = (axera_n_seq_max() > 8 && man.has("decode.batch16")) ? "decode.batch16"
                               : man.has("decode.batch")                              ? "decode.batch"
                                                                                      : nullptr;
    if (bdec_role && need_multi_slot) {
        const kernel & bk = man.get(bdec_role);
        bdec_rows         = (int) (bk.out_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
        bdec_max_slots    = (int) (bk.in_bytes(STATE_BANK[0]) / logical(STATE_BANK[0]));
        for (int k = 0; k < 4; ++k) {
            SLOT_ST[k] = axera_cmm_alloc((size_t) bdec_max_slots * logical(STATE_BANK[k]));
            memset(SLOT_ST[k]->vir, 0, SLOT_ST[k]->size);
            SLOT_ST[k]->flush();
        }
        auto zero_cmm = [](axera_cmm & c) {
            if (c) {
                memset(c->vir, 0, c->size);
                c->flush();
            }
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
        for (axera_cmm * c : { &BX, &BOUT }) {
            zero_cmm(*c);
        }
        bdec     = {};
        bdec.k   = &bk;
        for (const auto & d : bk.desc->in) {
            const std::string & n  = d.name;
            const int           st = state_kind(n);
            if (st >= 0) {
                bdec.in.push_back(axera_io(SLOT_ST[st], d.bytes));
            } else if (split && n.rfind("b3_kv", 0) == 0) {
                bdec.in.push_back(kv_io(std::stoi(n.substr(5)), d.bytes));
            } else {
                const axera_cmm * b = n == "x" ? &BX : n == "output" ? &BOUT : n == "position_ids" ? &BPOS :
                                      n == "request_count" ? &BREQ : n == "mamba_slots" ? &BSLOTS :
                                      n == "indptr" ? &BINDPTR : n == "indices" ? &BINDICES :
                                      n == "valid_kv_len" ? &BVLEN : n == "cache_location" ? &BCLOC : nullptr;
                bdec.in.push_back(axera_io(b ? *b : B(n), d.bytes));
            }
        }
        bdec_out = &BX;
        for (const auto & d : bk.desc->out) {
            const axera_cmm * b = d.name == "output" ? &BOUT : &BX;
            bdec.out.push_back(axera_io(*b, d.bytes));
            bdec_out = b;
        }
        slot_cell.assign(bdec_max_slots, -1);
        slot_last_t.assign(bdec_max_slots, -1);
        slot_ver.resize((size_t) bdec_max_slots);
        unified_state_buf.resize((size_t) bdec_max_slots);
        unified_runs_buf.reserve((size_t) bdec_max_slots * 2);
        unaligned_chunk_buf.reserve(1);
        slot_pages.assign((size_t) bdec_max_slots, {});
        page_owner.assign((size_t) kv_pool_pages, -1);
        slot_need_buf.assign((size_t) bdec_max_slots, 0);
        slot_reset_buf.assign((size_t) bdec_max_slots, 0);
        slot_seen_buf.assign((size_t) bdec_max_slots, 0);
        multi_runs_buf.reserve((size_t) bdec_max_slots * 2);
        indices_loaded_slot  = -1;
        indices_loaded_pages = 0;
        GGML_LOG_INFO("axera qwen35_moe_sgl: multi-slot batch decode rows=%d max_slots=%d (slot state %.2f GiB)\n",
                      bdec_rows, bdec_max_slots,
                      (double) (SLOT_ST[0]->size + SLOT_ST[1]->size + SLOT_ST[2]->size + SLOT_ST[3]->size) / 1073741824.0);
        auto init_ver_group = [&](ver_group_t & vg, const char * role, int S) {
            if (!man.has(role) || ver.k == nullptr) {
                return;
            }
            const kernel & vk   = man.get(role);
            const int      srow = (int) (vk.in_bytes("x") / ((size_t) S * H * sizeof(ggml_bf16_t)));
            const size_t   x_b  = (size_t) (S * srow) * H * sizeof(ggml_bf16_t);
            const size_t   c1_b = logical(STATE_BANK[1]);
            const size_t   ngdn = (size_t) (3 * NB);
            vg.S                = S;
            vg.slot_rows        = srow;
            vg.is_1blk          = vk.find_input("block_index") >= 0;
            vg.is_dyn           = vk.find_input("kv_all") >= 0;
            vg.is_packed        = vk.find_input("delta_u_all") >= 0;
            vg.has_fused_fc     = vk.find_output("ctx_raw_out") >= 0 && vk.find_input("do_fc") >= 0;
            vg.snap_contig      = vg.is_packed ? true : (vk.in_bytes("cqsnap0") == ngdn * (size_t) (srow + 2) * (c1_b / ngdn / 3));
            const char * ikc_env = std::getenv("GGML_AXERA_IN_KERNEL_CONV");
            const bool   ikc_on  = !ikc_env || std::atoi(ikc_env) != 0;
            vg.in_kernel_conv    = ikc_on && (vg.is_1blk || vg.is_dyn || vg.is_packed || vk.in_bytes("du0") < 3000000 || S == 1 ||
                                              vk.desc->file.find("_full_fp32") != std::string::npos);
            vg.has_vtok         = vk.find_input("valid_tokens") >= 0;
            vg.X                = axera_cmm_alloc(x_b);
            vg.OUT              = axera_cmm_alloc(x_b);
            vg.PIDS             = alloc_nc_zero(vk.in_bytes("position_ids"));
            vg.SLOTS            = alloc_nc_zero(vk.in_bytes("mamba_slots"));
            vg.NPREV            = alloc_nc_zero(vk.in_bytes("nprev"));
            vg.INDPTR           = alloc_nc_zero(vk.in_bytes("indptr"));
            vg.VLEN             = alloc_nc_zero(vk.in_bytes("valid_kv_len"));
            vg.LOC              = alloc_nc_zero(vk.in_bytes("cache_location"));
            if (vg.is_1blk) {
                vg.BLK = alloc_nc_zero(vk.in_bytes("block_index"));
            }
            if (vg.has_vtok) {
                vg.VTOK = alloc_nc_zero(vk.in_bytes("valid_tokens"));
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
                const auto & sh_sn  = vk.desc->in[vk.input("cqsnap_all")].shape;
                const auto & sh_du  = vk.desc->in[vk.input("delta_u_all")].shape;
                vg.packed_max_slots    = !sh_sn.empty() ? (int) sh_sn[0] : S;
                vg.packed_delta_stride = sh_du.size() >= 3 ? (int) sh_du[2] : srow;
                const bool use_t4_pool = (vg.packed_delta_stride == 4);
                axera_cmm & pdu        = use_t4_pool ? PACKED_DELTA_U : PACKED8_DELTA_U;
                axera_cmm & pdk        = use_t4_pool ? PACKED_DELTA_K : PACKED8_DELTA_K;
                axera_cmm & pdg        = use_t4_pool ? PACKED_DELTA_G : PACKED8_DELTA_G;
                axera_cmm * psn        = use_t4_pool ? PACKED_SNAP    : PACKED8_SNAP;
                int &       pool_slots = use_t4_pool ? packed4_pool_slots : packed8_pool_slots;
                if (!pdu) {
                    pdu        = axera_cmm_alloc(vk.in_bytes("delta_u_all"));
                    pdk        = axera_cmm_alloc(vk.in_bytes("delta_k_all"));
                    pdg        = axera_cmm_alloc(vk.in_bytes("delta_g_all"));
                    psn[0]     = axera_cmm_alloc(vk.in_bytes("cqsnap_all"));
                    psn[1]     = axera_cmm_alloc(vk.in_bytes("cksnap_all"));
                    psn[2]     = axera_cmm_alloc(vk.in_bytes("cvsnap_all"));
                    pool_slots = vg.packed_max_slots;
                    for (axera_cmm * c : { &pdu, &pdk, &pdg, &psn[0], &psn[1], &psn[2] }) {
                        zero_cmm(*c);
                    }
                } else {
                    // Share 100% of existing s16 persistent delta/snap pools (ZERO extra persistent CMM).
                    GGML_ASSERT(pdu->size >= vk.in_bytes("delta_u_all"));
                    GGML_ASSERT(pdk->size >= vk.in_bytes("delta_k_all"));
                    GGML_ASSERT(pdg->size >= vk.in_bytes("delta_g_all"));
                    GGML_ASSERT(psn[0]->size >= vk.in_bytes("cqsnap_all"));
                    GGML_ASSERT(psn[1]->size >= vk.in_bytes("cksnap_all"));
                    GGML_ASSERT(psn[2]->size >= vk.in_bytes("cvsnap_all"));
                }
            }
            for (axera_cmm * c : { &vg.X, &vg.OUT, &vg.TAPS_ALL, &vg.CTX_RAW_OUT }) {
                zero_cmm(*c);
            }
            vg.c                = {};
            vg.c.k              = &vk;
            auto is_slot_dyn = [](const std::string & n) {
                if (n.empty() || n.back() < '0' || n.back() > '3') {
                    return false;
                }
                const std::string p = n.substr(0, n.size() - 1);
                return p == "pu" || p == "pk" || p == "pg" || p == "du" || p == "dk" || p == "dg" ||
                       p == "cqsnap" || p == "cksnap" || p == "cvsnap" || p == "dflash_taps";
            };
            const axera_cmm & fc_dummy = B("b0_moe_w_gate");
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
                } else if (split && n.rfind("b3_kv", 0) == 0) {
                    vg.c.in.push_back(kv_io(std::stoi(n.substr(5)), d.bytes));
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
                    const axera_cmm * b = n == "x" ? &vg.X : n == "output" ? &vg.OUT :
                                          n == "position_ids" ? &vg.PIDS : n == "mamba_slots" ? &vg.SLOTS :
                                          n == "nprev" ? &vg.NPREV : n == "indptr" ? &vg.INDPTR :
                                          n == "indices" ? &BINDICES : n == "valid_kv_len" ? &vg.VLEN :
                                          n == "cache_location" ? &vg.LOC : n == "dflash_tap_slot" ? &VTAP_SLOT :
                                          n == "block_index" ? &vg.BLK : n == "valid_tokens" ? &vg.VTOK :
                                          n == "kv_layer_stride" ? &vg.KV_STRIDE :
                                          n == "active_slots" ? &vg.ACTIVE_SLOTS :
                                          n == "d_prev_bank" ? &vg.D_PREV_BANK :
                                          n == "d_new_bank" ? &vg.D_NEW_BANK :
                                          n == "snap_bank" ? &vg.SNAP_BANK :
                                          n == "delta_u_all" ? (vg.packed_delta_stride == 4 ? &PACKED_DELTA_U : &PACKED8_DELTA_U) :
                                          n == "delta_k_all" ? (vg.packed_delta_stride == 4 ? &PACKED_DELTA_K : &PACKED8_DELTA_K) :
                                          n == "delta_g_all" ? (vg.packed_delta_stride == 4 ? &PACKED_DELTA_G : &PACKED8_DELTA_G) :
                                          n == "cqsnap_all" ? (vg.packed_delta_stride == 4 ? &PACKED_SNAP[0] : &PACKED8_SNAP[0]) :
                                          n == "cksnap_all" ? (vg.packed_delta_stride == 4 ? &PACKED_SNAP[1] : &PACKED8_SNAP[1]) :
                                          n == "cvsnap_all" ? (vg.packed_delta_stride == 4 ? &PACKED_SNAP[2] : &PACKED8_SNAP[2]) :
                                          n == "dflash_taps" ? &vg.TAPS_ALL :
                                          n == "do_fc" ? &vg.DO_FC : nullptr;
                    if (b) {
                        vg.c.in.push_back(axera_io(*b, d.bytes));
                    } else if (is_slot_dyn(n)) {
                        vg.c.in.push_back(axera_io(vg.X, d.bytes));
                    } else {
                        vg.c.in.push_back(axera_io(B(n), d.bytes));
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
            GGML_LOG_INFO("axera qwen35_moe_sgl: fused %dx%d multi-slot DFlash verify enabled%s%s%s%s%s%s\n",
                          S, vg.slot_rows,
                          vg.is_dyn ? " (dyn-40L)" : (vg.is_1blk ? " (1blk)" : ""),
                          vg.has_fused_fc ? " (fused-fc)" : "",
                          vg.is_packed ? (vg.packed_delta_stride == 4 ? " (packed-t4)" : " (packed-t8)") : "",
                          vg.in_kernel_conv ? " (in-kernel conv)" : "",
                          vg.has_vtok ? " (valid_tokens)" : "",
                          vg.snap_contig ? " (contig conv snap)" : "");
        };
        if (ver.k && ver.k->find_input("mamba_slots") >= 0) {
            init_ver_group(ver1, "decode.verify", 1);
        }
        const int req_8x8  = dflash_tier8::env_8x8_mode();   // 0=disable 8x8, 1=auto, 2=force 8x8
        const int req_16x8 = dflash_tier8::env_16x8_mode();  // 0=disable 16x8, 1=auto, 2=force 16x8
        // Initialize 16-slot verify kernels FIRST when axera_n_seq_max() > 8 so PACKED8_* allocates dim0 = 32 / 16
        // (and stays dim0 = 16 / 8 when NP <= 8 -> zero extra CMM at NP <= 8).
        if (axera_n_seq_max() > 8) {
            const char * ver16x4_role = man.has("decode.verify.dflash16x4") ? "decode.verify.dflash16x4" :
                                        man.has("decode.verify.batch16x4")  ? "decode.verify.batch16x4"  : nullptr;
            const char * ver16x8_role = man.has("decode.verify.dflash16x8") ? "decode.verify.dflash16x8" :
                                        man.has("decode.verify.batch16x8")  ? "decode.verify.batch16x8"  :
                                        man.has("decode.verify.batch16")    ? "decode.verify.batch16"    : nullptr;
            if (ver16x4_role) {
                init_ver_group(ver16x4, ver16x4_role, 16);
            }
            if (ver16x8_role && (req_16x8 != 0 || !ver16x4_role)) {
                init_ver_group(ver16x8, ver16x8_role, 16);
            }
        }
        if (axera_n_seq_max() >= 5) {
            const char * ver8_role = man.has("decode.verify.dflash8x8") ? "decode.verify.dflash8x8" :
                                     man.has("decode.verify.batch8")    ? "decode.verify.batch8"    :
                                     man.has("decode.verify.dflash8")   ? "decode.verify.dflash8"   : nullptr;
            if (ver8_role && (req_8x8 != 0 || !man.has("decode.verify.batch8x4"))) {
                init_ver_group(ver8, ver8_role, 8);
            }
        }
        if (axera_n_seq_max() > 1) {
            init_ver_group(ver2, "decode.verify.batch", 2);
            init_ver_group(ver4, "decode.verify.batch4", 4);
        }
        if (axera_n_seq_max() >= 5 && man.has("decode.verify.batch8x4")) {
            init_ver_group(ver8x4, "decode.verify.batch8x4", 8);
            if (ver8x4.c.k && man.has("gdn.apply.t4") && PACKED_DELTA_U && packed4_pool_slots > 0) {
                const kernel & ak4 = man.get("gdn.apply.t4");
                if (ak4.in_bytes("state_in") == logical(STATE_BANK[0]) &&
                    ak4.out_bytes("state_out") == logical(STATE_BANK[0]) &&
                    ak4.in_bytes("nprev") == sizeof(int32_t) &&
                    ak4.in_bytes("pu") * (size_t) (2 * packed4_pool_slots) == PACKED_DELTA_U->size &&
                    ak4.in_bytes("pk") * (size_t) (2 * packed4_pool_slots) == PACKED_DELTA_K->size &&
                    ak4.in_bytes("pg") * (size_t) (2 * packed4_pool_slots) == PACKED_DELTA_G->size) {
                    app4   = {};
                    app4.k = &ak4;
                    for (const auto & d : ak4.desc->in) {
                        const std::string & n = d.name;
                        const axera_cmm *   b = n == "state_in" ? &B(STATE_BANK[0]) : n == "nprev" ? &VNPREV :
                                                (n == "pu" || n == "pk" || n == "pg") ? &B(STATE_BANK[0]) : nullptr;
                        GGML_ASSERT(b != nullptr);
                        app4.in.push_back(axera_io(*b, d.bytes));
                    }
                    for (const auto & d : ak4.desc->out) {
                        GGML_ASSERT(d.name == "state_out");
                        app4.out.push_back(axera_io(B(STATE_BANK[0]), d.bytes));
                    }
                    GGML_LOG_INFO("axera qwen35_moe_sgl: gdn.apply.t4 enabled\n");
                }
            }
        }
        {
            const bool packed8_ok = app.k != nullptr && PACKED8_DELTA_U && packed8_pool_slots > 0 &&
                                    app.k->in_bytes("pu") * (size_t) (2 * packed8_pool_slots) == PACKED8_DELTA_U->size &&
                                    app.k->in_bytes("pk") * (size_t) (2 * packed8_pool_slots) == PACKED8_DELTA_K->size &&
                                    app.k->in_bytes("pg") * (size_t) (2 * packed8_pool_slots) == PACKED8_DELTA_G->size;
            const bool has_ver8x4   = ver8x4.c.k != nullptr && ver8x4.slot_rows == 4 &&
                                      (ver8x4.packed_delta_stride == 8 ? packed8_ok : app4.k != nullptr);
            const bool has_ver8     = ver8.c.k != nullptr && ver8.slot_rows == 8 && app.k != nullptr &&
                                      (!ver8.is_packed || packed8_ok);
            const bool has_ver16x4  = ver16x4.c.k != nullptr && ver16x4.slot_rows == 4 &&
                                      (ver16x4.packed_delta_stride == 8 ? packed8_ok : app4.k != nullptr);
            const bool has_ver16x8  = ver16x8.c.k != nullptr && ver16x8.slot_rows == 8 && app.k != nullptr &&
                                      (!ver16x8.is_packed || packed8_ok);
            dflash_bridge_set_target_8x4(has_ver8x4);
            if (has_ver8 && has_ver8x4) {
                dflash_bridge_set_target_8x8_mode(req_8x8);
            } else if (has_ver8) {
                dflash_bridge_set_target_8x8_mode(2);
            } else {
                dflash_bridge_set_target_8x8_mode(0);
            }
            dflash_bridge_set_target_16x4(has_ver16x4);
            if (has_ver16x8 && has_ver16x4) {
                dflash_bridge_set_target_16x8_mode(req_16x8);
            } else if (has_ver16x8) {
                dflash_bridge_set_target_16x8_mode(2);
            } else {
                dflash_bridge_set_target_16x8_mode(0);
            }
            if (axera_n_seq_max() >= 5) {
                GGML_LOG_INFO("axera qwen35_moe_sgl: 8-slot DFlash mode=%s (ver8=%d, ver8x4=%d)\n",
                              !has_ver8 ? "8x4-only" :
                              (!has_ver8x4 || req_8x8 == 2) ? "force-8x8" :
                              req_8x8 == 0 ? "force-8x4" : "auto-8x4<->8x8",
                              (int) has_ver8, (int) has_ver8x4);
            }
            if (axera_n_seq_max() > 8) {
                GGML_LOG_INFO("axera qwen35_moe_sgl: 16-slot DFlash mode=%s (ver16x8=%d, ver16x4=%d, packed8_slots=%d)\n",
                              (!has_ver16x8 && !has_ver16x4) ? "fallback-8slot" :
                              !has_ver16x8 ? "16x4-only" :
                              (!has_ver16x4 || req_16x8 == 2) ? "force-16x8" :
                              req_16x8 == 0 ? "force-16x4" : "auto-16x4<->16x8",
                              (int) has_ver16x8, (int) has_ver16x4, packed8_pool_slots);
            }
        }
        const char * vt16_env = std::getenv("GGML_AXERA_VERIFY_T16");
        if (vt16_env && std::atoi(vt16_env) != 0 && man.has("decode.verify.t16")) {
            init_ver_group(ver1_16, "decode.verify.t16", 1);
            if (ver1_16.c.k && man.has("gdn.apply.t16")) {
                const kernel & ak16 = man.get("gdn.apply.t16");
                if (ak16.in_bytes("state_in") == logical(STATE_BANK[0]) &&
                    ak16.out_bytes("state_out") == logical(STATE_BANK[0]) &&
                    ak16.in_bytes("nprev") == sizeof(int32_t) &&
                    ak16.in_bytes("pu") == ver1_16.c.k->in_bytes("pu0") &&
                    ak16.in_bytes("pk") == ver1_16.c.k->in_bytes("pk0") &&
                    ak16.in_bytes("pg") == ver1_16.c.k->in_bytes("pg0")) {
                    app16 = {};
                    app16.k = &ak16;
                    for (const auto & d : ak16.desc->in) {
                        const std::string & n = d.name;
                        const axera_cmm *   b = n == "state_in" ? &B(STATE_BANK[0]) : n == "nprev" ? &VNPREV :
                                                (n == "pu" || n == "pk" || n == "pg") ? &B(STATE_BANK[0]) : nullptr;
                        GGML_ASSERT(b != nullptr);
                        app16.in.push_back(axera_io(*b, d.bytes));
                    }
                    for (const auto & d : ak16.desc->out) {
                        GGML_ASSERT(d.name == "state_out");
                        app16.out.push_back(axera_io(B(STATE_BANK[0]), d.bytes));
                    }
                    GGML_LOG_INFO("axera qwen35_moe_sgl: gdn.apply.t16 enabled\n");
                }
            }
            if (ver1_16.c.k) {
                max_ver_rows = std::max(ver_rows, ver1_16.slot_rows);
            }
        }
        // Only load T=256 mixed.step (64B/core SHOCM-aligned); T=128 has a 32B/core SHOCM scatter hazard on small prompts.
        for (const char * role : { "mixed.step" }) {
            if (!man.has(role)) {
                continue;
            }
            const kernel & mk = man.get(role);
            msteps.emplace_back();
            mstep_t & ms = msteps.back();
            ms.c.k       = &mk;
            ms.rows      = (int) (mk.in_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
            ms.cap       = (int) (mk.in_bytes("mamba_slots") / sizeof(int32_t));
            ms.X         = axera_cmm_alloc(mk.in_bytes("x"));
            ms.OUT       = axera_cmm_alloc(mk.out_bytes("output"));
            ms.PIDS      = alloc_nc_zero(mk.in_bytes("position_ids"));
            ms.QO        = alloc_nc_zero(mk.in_bytes("qo_indptr"));
            ms.REQ       = alloc_nc_zero(mk.in_bytes("request_count"));
            ms.SLOTS     = alloc_nc_zero(mk.in_bytes("mamba_slots"));
            ms.INDPTR    = alloc_nc_zero(mk.in_bytes("indptr"));
            ms.VLEN      = alloc_nc_zero(mk.in_bytes("valid_kv_len"));
            ms.LOC       = alloc_nc_zero(mk.in_bytes("cache_location"));
            ms.TAPS      = axera_cmm_alloc(mk.in_bytes("dflash_taps"));
            ms.is_1blk   = mk.find_input("block_index") >= 0;
            if (ms.is_1blk) {
                ms.BLK = alloc_nc_zero(mk.in_bytes("block_index"));
            }
            if (!VTAP_SLOT) {
                VTAP_SLOT = alloc_nc_zero(mk.in_bytes("dflash_tap_slot"));
            }
            for (axera_cmm * c : { &ms.X, &ms.OUT, &ms.TAPS }) {
                zero_cmm(*c);
            }
            for (const auto & d : mk.desc->in) {
                const std::string & n  = d.name;
                const int           st = state_kind(n);
                if (st >= 0) {
                    ms.c.in.push_back(axera_io(SLOT_ST[st], d.bytes));
                } else if (split && n.rfind("b3_kv", 0) == 0) {
                    ms.c.in.push_back(kv_io(std::stoi(n.substr(5)), d.bytes));
                } else if (n == "paged_kv_cache") {
                    ms.c.in.push_back(kv_io(0, d.bytes));
                } else {
                    const axera_cmm * b = n == "x" ? &ms.X : n == "output" ? &ms.OUT :
                                          n == "position_ids" ? &ms.PIDS : n == "qo_indptr" ? &ms.QO :
                                          n == "request_count" ? &ms.REQ : n == "mamba_slots" ? &ms.SLOTS :
                                          n == "indptr" ? &ms.INDPTR : n == "indices" ? &BINDICES :
                                          n == "valid_kv_len" ? &ms.VLEN : n == "cache_location" ? &ms.LOC :
                                          n == "dflash_tap_slot" ? &VTAP_SLOT : n == "dflash_taps" ? &ms.TAPS :
                                          n == "block_index" ? &ms.BLK : nullptr;
                    ms.c.in.push_back(axera_io(b ? *b : B(n), d.bytes));
                }
            }
            ms.out = &ms.OUT;
            for (const auto & d : mk.desc->out) {
                const axera_cmm * b = d.name == "x" ? &ms.X : &ms.OUT;
                ms.c.out.push_back(axera_io(*b, d.bytes));
                ms.out = b;
            }
            GGML_LOG_INFO("axera qwen35_moe_sgl: ragged %s rows=%d cap=%d enabled\n", role, ms.rows, ms.cap);
        }
    }
    seq_config cfg = seq_config_env(1, env_int("GGML_AXERA_VERIFY_CHAIN", 32));
    seq = std::make_unique<seqstate>(*this, cfg);
    size_t bb = 0;
    for (const auto & [n, b] : banks) {
        bb += b->size;
    }
    axera_bank_sum("sgl35", banks);
    GGML_LOG_INFO("axera qwen35_35b_a3b: %d layers, banks (weights + state) %.2f GiB, %lld cells\n", L, bb / 1073741824.0,
                  (long long) man.context);
}

// the prefill kernels' new recurrent states become the current ones. Both state parities' calls are bound once, so
// this is only the four pool swaps: no per-page scan or rebind of thousands of IO entries. The decode call's state
// entries follow at the next decode (a page does not read them).
void qwen35_moe_sgl::states_swap() {
    axera_timer ts("states swap");
    for (auto [n, s2] : std::initializer_list<std::pair<const char *, axera_cmm *>>{
             { "b0_attn_state_in", &ST2 }, { "b0_attn_q_conv_state_in", &CQ2 }, { "b0_attn_k_conv_state_in", &CK2 },
             { "b0_attn_v_conv_state_in", &CV2 } }) {
        axera_cmm & cur = B(n);
        auto *      a = cur.get(), *b = s2->get();
        std::swap(cur, *s2);
        // The prefill calls are bound to both parities and select the right pool through state_parity.
        // Only the decode/verify/apply calls bind the current pools directly and need the swap.
        auto rebind = [&](std::vector<AX_ENGINE_IO_BUFFER_T> & v) {
            for (auto & io : v) {
                const char * p = (const char *) io.pVirAddr;
                if (p >= (const char *) a->vir && p < (const char *) a->vir + a->size) {
                    io = axera_io(b, (char *) b->vir + (p - (const char *) a->vir), io.nSize);
                } else if (p >= (const char *) b->vir && p < (const char *) b->vir + b->size) {
                    io = axera_io(a, (char *) a->vir + (p - (const char *) b->vir), io.nSize);
                }
            }
        };
        rebind(dec.in);
        if (ver.k) {
            rebind(ver.in);
            if (app.k) {
                rebind(app.in);
                rebind(app.out);
            }
        }
    }
    dec_state_dirty = true;
    state_parity ^= 1;
}

void qwen35_moe_sgl::sync_dec_states() {
    if (!dec_state_dirty) {
        return;
    }
    auto update = [&](call & c, const std::array<int, 4> & at) {
        int st = 0;
        for (const char * n : { "b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in",
                                "b0_attn_v_conv_state_in" }) {
            if (at[st] >= 0) {
                c.in[at[st]] = axera_io(B(n), c.in[at[st]].nSize);
            }
            ++st;
        }
    };
    update(dec, dec_state);
    for (auto & d : dec_more) {
        update(d.c, d.state);
    }
    dec_state_dirty = false;
}

// Bind a verify / apply call's delta rows.  The recurrent state itself always
// lives in its original pool; only an accepted prefix of (u, k, g) is pending.
void qwen35_moe_sgl::bind_deltas(call & c, int out_set, int prev_set) {
    for (size_t i = 0; i < c.in.size(); ++i) {
        const std::string & n = c.k->desc->in[i].name;
        const int k = n == "du" || n == "pu" ? 0 : n == "dk" || n == "pk" ? 1 : n == "dg" || n == "pg" ? 2 : -1;
        if (k < 0) {
            continue;
        }
        const bool prev = n[0] == 'p';
        const int  set  = prev ? prev_set : out_set;
        GGML_ASSERT(set >= 0 && set < 2);
        c.in[i] = axera_io(VDELTA[set][k], c.k->desc->in[i].bytes);
    }
}

// Apply the accepted rows to the recurrent-state pool on the NPU.  Verify
// consumes them in its prologue; decode / prefill use this tiny kernel first.
void qwen35_moe_sgl::materialize_deltas() {
    if (delta_n <= 0) {
        delta_live = false;
        return;
    }
    GGML_ASSERT(delta_set >= 0 && delta_set < 2);
    axera_timer ta("gdn delta apply");
    if (app.k) {
        bind_deltas(app, -1, delta_set);
        *(int32_t *) VNPREV->vir = delta_n;
        VNPREV->flush();
        app.k->run(app.in, app.out, "gdn apply");
    } else {
        // CPU fallback when gdn.apply is absent or compiled for a different verify row count.
        // State shape: [3*NB, 32, 128, 128] F32; pu: [3*NB, ver_rows, 32, 128] F32,
        // pk: [3*NB, ver_rows, 32, 128] BF16, pg: [3*NB, ver_rows, 32] F32.
        axera_cmm &  st    = B(STATE_BANK[0]);
        const size_t st_b  = logical(STATE_BANK[0]);
        const int    ngdn  = 3 * NB;
        const int    nhead = 32;
        const int    hd    = 128;
        st->invalidate(st->vir, st_b);
        for (int k = 0; k < 3; ++k) {
            VDELTA[delta_set][k]->invalidate(VDELTA[delta_set][k]->vir, VDELTA[delta_set][k]->size);
        }
        float *             S = (float *) st->vir;
        const float *       U = (const float *) VDELTA[delta_set][0]->vir;
        const ggml_bf16_t * K = (const ggml_bf16_t *) VDELTA[delta_set][1]->vir;
        const float *       G = (const float *) VDELTA[delta_set][2]->vir;
        const int           n = delta_n;
        axera_host_pool().run(ngdn, [&](int64_t l) {
            float k_f32[128];
            for (int r = 0; r < n; ++r) {
                for (int h = 0; h < nhead; ++h) {
                    const size_t vh = ((size_t) l * ver_rows + r) * nhead + h;
                    const float  dg = expf(G[vh]);
                    const float * u = U + vh * hd;
                    ggml_bf16_to_fp32_row(K + vh * hd, k_f32, hd);
                    float * sl = S + ((size_t) l * nhead + h) * hd * hd;
                    for (int i = 0; i < hd; ++i) {
                        const float ki = k_f32[i];
                        float *     sr = sl + (size_t) i * hd;
                        for (int j = 0; j < hd; ++j) {
                            sr[j] = sr[j] * dg + ki * u[j];
                        }
                    }
                }
            }
        });
        st->flush(st->vir, st_b);
    }
    delta_n    = 0;
    delta_live = false;
}

// Restore the tiny Conv history at the state before cell c0 + accepted.  Row
// `accepted - 1` of the verify set is the history after that accepted token;
// accepted == 0 uses the pre-verify copy.
void qwen35_moe_sgl::restore_conv(int accepted) {
    if (!conv_entry_valid) {
        return;
    }
    GGML_ASSERT(accepted >= 0 && accepted <= conv_n);
    GGML_ASSERT(accepted == 0 || (conv_set >= 0 && conv_set < 2));
    size_t o = 0;
    for (int k = 0; k < 3; ++k) {
        axera_cmm &  pool  = B(STATE_BANK[k + 1]);
        const size_t bytes = logical(STATE_BANK[k + 1]);
        if (accepted > 0 && ver_snap_layer_major) {
            const int    ngdn = 3 * NB;
            const size_t lb   = bytes / (size_t) ngdn;
            for (int l = 0; l < ngdn; ++l) {
                char * src = (char *) VSNAP[conv_set][k]->vir + ((size_t) l * ver_rows + (accepted - 1)) * lb;
                VSNAP[conv_set][k]->invalidate(src, lb);
                memcpy((char *) pool->vir + (size_t) l * lb, src, lb);
                memcpy(conv_entry.data() + o + (size_t) l * lb, src, lb);
            }
        } else {
            const void * src = conv_entry.data() + o;
            if (accepted > 0) {
                void * p = (char *) VSNAP[conv_set][k]->vir + (size_t) (accepted - 1) * bytes;
                VSNAP[conv_set][k]->invalidate(p, bytes);
                src = p;
                memcpy(conv_entry.data() + o, src, bytes);
            }
            memcpy(pool->vir, src, bytes);
        }
        pool->flush(pool->vir, bytes);
        o += bytes;
    }
    conv_entry_valid  = false;
    conv_entry_cached = true;
    conv_set         = -1;
    conv_n           = 0;
}

AX_ENGINE_IO_BUFFER_T qwen35_moe_sgl::state_io(const std::string & name) {
    const int kind = state_kind(name);
    GGML_ASSERT(kind >= 0);
    return axera_io(B(name), (uint32_t) logical(name));
}

void qwen35_moe_sgl::bind_state() {
    auto rebind = [&](call & c) {
        for (size_t i = 0; i < c.in.size(); ++i) {
            if (state_kind(c.k->desc->in[i].name) >= 0) {
                c.in[i] = state_io(c.k->desc->in[i].name);
            }
        }
    };
    rebind(dec);
    if (ver.k) {
        rebind(ver);
    }
}

seq_caps qwen35_moe_sgl::seq_get_caps() const {
    seq_caps c;
    c.page            = PG;
    c.width           = H;
    c.image_bytes     = state_image_b;
    c.cells           = kv_cells;
    c.verify_rows     = max_ver_rows;
    c.verify_min_keep = 0;
    c.decode_at_zero  = false;  // cell 0 has no history for the decode kernel: it goes through the pages
    return c;
}

void qwen35_moe_sgl::seq_state_save(uint8_t * dst) {
    axera_timer tl("state save");
    materialize_deltas();
    size_t o = 0;
    for (const char * n : { "b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in" }) {
        axera_cmm &  pool  = B(n);
        const size_t bytes = pool->size;
        pool->invalidate(pool->vir, bytes);
        if (bytes >= (1u << 20)) {
            const int chunks = 8;
            axera_host_pool().run(chunks, [&](int64_t ci) {
                const size_t b0 = (size_t) ((ci * (int64_t) bytes) / chunks);
                const size_t b1 = (size_t) (((ci + 1) * (int64_t) bytes) / chunks);
                memcpy(dst + o + b0, (const char *) pool->vir + b0, b1 - b0);
            });
        } else {
            memcpy(dst + o, pool->vir, bytes);
        }
        o += bytes;
    }
    GGML_ASSERT(o == state_image_b);
    state_dirty = true;
}

// src == nullptr: the zero state. CMM starts zero, so a second sequence only pays the memset after a state was used.
void qwen35_moe_sgl::seq_state_load(const uint8_t * src) {
    if (src == nullptr && !warmup_active()) {
        dflash_bridge_seq_rm(0);
    }
    axera_timer tl("state load");
    delta_n          = 0;
    delta_live       = false;
    delta_set        = -1;
    conv_entry_valid  = false;
    conv_entry_cached = false;
    conv_set          = -1;
    conv_n           = 0;
    deferred_valid   = false;
    if (!src) {
        if (state_dirty) {
            axera_timer tl("state zero");
            for (const char * n : { "b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in" }) {
                memset(B(n)->vir, 0, B(n)->size);
                B(n)->flush();
            }
        }
        state_dirty = false;
    } else {
        size_t o = 0;
        for (const char * n : { "b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in" }) {
            axera_cmm &  pool  = B(n);
            const size_t bytes = pool->size;
            memcpy(pool->vir, src + o, bytes);
            pool->flush(pool->vir, bytes);
            o += bytes;
        }
        GGML_ASSERT(o == state_image_b);
        state_dirty = true;
    }
    // The image went into the current set (state_parity tracks which prefill binding reads it; do not reset it).
    dec_state_dirty = true;
}

bool qwen35_moe_sgl::seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) {
    conv_entry_cached = false;
    kv_touch((size_t) (c0 / PG), (size_t) ((c0 + n + PG - 1) / PG) + KVD_MARGIN);
    materialize_deltas();  // a verify's accepted prefix was still pending in the delta buffers
    const ggml_bf16_t * xb = (const ggml_bf16_t *) x;
    const float *       xf = nullptr;
    const int32_t *     toks = nullptr;
    size_t              xf_nb1 = 0;
    if (!xb) {
        if (batch_tokens) {
            toks = batch_tokens + batch0;
        } else if (batch_f32) {
            xf      = (const float *) ((const char *) batch_f32 + (size_t) batch0 * batch_f32_nb1);
            xf_nb1  = batch_f32_nb1;
        } else if (batch_rows) {
            xb = batch_rows + (size_t) batch0 * H;
        } else {
            src_rows.resize((size_t) n * H);
            seq_rows(batch0, n, (uint16_t *) src_rows.data());
            xb = src_rows.data();
        }
    }
    call_rows.clear();
    std::vector<int> slots;
    if (out_rows) {
        for (size_t i = 0; i < out_rows->size(); ++i) {
            const int r = out_rows->at(i);
            call_rows.push_back(batch0 + r);  // the replay rows before this batch come first in x
            slots.push_back((int) i);
        }
    }
    call_h.assign(call_rows.size() * (size_t) H, 0.0f);
    const int run_par = state_parity;
    deferred_valid    = false;
    tap_replay_prefix = batch0;
    prefill(c0, n, xb, xf, xf_nb1, toks, p4, call_h.data(), call_rows);
    tap_replay_prefix = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        memcpy(out_h + (size_t) slots[i] * H, call_h.data() + i * H, (size_t) H * sizeof(float));
    }
    if (snap && snap->cell >= 0) {
        // The set that holds the state before the last partial page. A big call is one transition (read one set, write
        // the other), so count it as one and not as the pages it folds.
        int par = run_par;
        for (int r0 = 0; r0 < n; r0 += WN) {
            const int     live = std::min(WN, n - r0);
            const int64_t cell = c0 + r0;
            const int     full = live - live % PG;
            const bool gdn_big = full > 0 && ((full == 4096 && man.has("prefill.gdn4096")) ||
                                              (full == 3840 && man.has("prefill.gdn3840")));
            if (snap->cell < cell + live) {
                const int64_t off = snap->cell - cell;
                if (gdn_big) {
                    GGML_ASSERT(off >= full);  // a snapshot inside a big call is not kept
                    par ^= 1;
                } else {
                    par ^= (int) ((off / PG) & 1);
                }
                break;
            }
            par ^= (gdn_big ? 1 + (full < live ? 1 : 0) : (live + PG - 1) / PG) & 1;
        }
        deferred_par   = par;
        snap->deferred = true;
        deferred_valid = true;
    }
    return true;
}

bool qwen35_moe_sgl::seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) {
    kv_touch((size_t) (c / PG), (size_t) (c / PG) + 1 + KVD_MARGIN);
    if (dflash_tap_count > 0 && ver.k && ver_has_taps) {
        const ggml_bf16_t * xr = (const ggml_bf16_t *) x;
        if (!xr) {
            src_rows.resize(H);
            seq_rows(batch_row, 1, (uint16_t *) src_rows.data());
            xr = (const ggml_bf16_t *) src_rows.data();
        }
        tap_verify_row0 = batch_row;
        if (!verify(c, xr, p4, 1)) {
            return false;
        }
        restore_conv(1);
        delta_n    = 1;
        delta_live = true;
        materialize_deltas();
        if (decode_h) {
            memcpy(decode_h, ver_h.data(), (size_t) H * sizeof(float));
        } else {
            write_out_rows(batch_row, 1, ver_h.data());
        }
        return true;
    }
    conv_entry_cached = false;
    materialize_deltas();  // a verify's accepted prefix was still pending in the delta buffers
    decode(c, (const ggml_bf16_t *) x, p4, decode_h);
    return true;
}

void qwen35_moe_sgl::seq_rows(int batch_row0, int n, uint16_t * dst) {
    if (n <= 0) {
        return;
    }
    if (batch_rows) {
        memcpy(dst, batch_rows + (size_t) batch_row0 * H, (size_t) n * H * sizeof(uint16_t));
    } else if (batch_tokens) {
        for (int i = 0; i < n; ++i) {
            const int64_t id = batch_tokens[batch_row0 + i];
            const size_t  o  = (size_t) i * H * sizeof(uint16_t);
            if (id >= 0 && id < tok_w->ne[1]) {
                embed_row(id, (ggml_bf16_t *) ((char *) dst + o));
            } else {
                memset((char *) dst + o, 0, H * sizeof(ggml_bf16_t));
            }
        }
    } else if (batch_f32) {
        for (int i = 0; i < n; ++i) {
            ggml_fp32_to_bf16_row((const float *) ((const char *) batch_f32 + (size_t) (batch_row0 + i) * batch_f32_nb1),
                                  (ggml_bf16_t *) dst + (size_t) i * H, H);
        }
    } else {
        memset(dst, 0, (size_t) n * H * sizeof(uint16_t));
    }
}

// The page-start image that prefill left in the second state set (the old snap_parity == 1 case).
bool qwen35_moe_sgl::seq_snap_fetch(uint8_t * dst) {
    if (!deferred_valid) {
        return false;
    }
    axera_timer tl("state fetch");
    size_t o = 0;
    for (int k = 0; k < 4; ++k) {
        ggml_backend_axera_buffer_context * c = state_set[k][deferred_par];
        c->invalidate(c->vir, c->size);
        memcpy(dst + o, c->vir, c->size);
        o += c->size;
    }
    GGML_ASSERT(o == state_image_b);
    return true;
}

void qwen35_moe_sgl::write_out_rows(int64_t first, int n, const float * src) {
    if (!out_rows || !out_h) {
        return;
    }
    for (size_t i = 0; i < out_rows->size(); ++i) {
        const int r = out_rows->at(i);
        if (r >= first && r < first + n) {
            memcpy(out_h + i * H, src + (size_t) (r - first) * H, (size_t) H * sizeof(float));
        }
    }
}

bool qwen35_moe_sgl::seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) {
    kv_touch((size_t) (c / PG), (size_t) ((c + n + PG - 1) / PG) + KVD_MARGIN);
    const uint16_t * xr = x;
    if (!xr) {
        src_rows.resize((size_t) n * H);
        seq_rows(batch_row0, n, (uint16_t *) src_rows.data());
        xr = (const uint16_t *) src_rows.data();
    }
    tap_verify_row0 = batch_row0;
    const bool direct = ver_direct_ok && batch_row0 == 0 && n == head.combined4_rows();
    ver_skip_h        = direct;
    if (!verify(c, (const ggml_bf16_t *) xr, p4, n)) {
        ver_skip_h = false;
        return false;
    }
    ver_skip_h = false;
    if (direct) {
        ver_direct_used = true;
    } else {
        write_out_rows(batch_row0, n, ver_h.data());
    }
    return true;
}

void qwen35_moe_sgl::seq_verify_keep(int k) {
    if (k < 0) {
        k = 0;
    }
    restore_conv(k);
    delta_n    = k;
    delta_live = k > 0;
}

// The state after the first k rows of the pending verification, while the verification stays pending. This is the
// old page-boundary path: fold the accepted deltas and Conv snapshot into the pools, copy the image, then put the
// entry state back.
void qwen35_moe_sgl::seq_verify_peek(int k, uint8_t * dst) {
    GGML_ASSERT(conv_entry_valid && k >= 0 && k <= conv_n);
    auto par_copy = [&](uint8_t * d, const void * src, size_t bytes) {
        if (bytes >= (1u << 20)) {
            const int chunks = 8;
            axera_host_pool().run(chunks, [&](int64_t ci) {
                const size_t b0 = (size_t) ((ci * (int64_t) bytes) / chunks);
                const size_t b1 = (size_t) (((ci + 1) * (int64_t) bytes) / chunks);
                memcpy(d + b0, (const char *) src + b0, b1 - b0);
            });
        } else {
            memcpy(d, src, bytes);
        }
    };
    axera_cmm &  state = B(STATE_BANK[0]);
    const size_t sb    = logical(STATE_BANK[0]);
    const size_t st_sz = state->size;
    if (k == 0 || app.k) {
        axera_timer tl("state save (peek fast)");
        // Fast out-of-place peek: never clobber STATE_BANK[0..3], avoiding 120 MB save/restore & flush!
        if (k == 0) {
            state->invalidate(state->vir, st_sz);
            par_copy(dst, state->vir, st_sz);
        } else {
            bind_deltas(app, -1, conv_set);
            *(int32_t *) VNPREV->vir = k;
            VNPREV->flush();
            app.out[0] = axera_io(VST0, sb);
            app.k->run(app.in, app.out, "gdn apply (peek)");
            app.out[0] = axera_io(state, sb);
            VST0->invalidate(VST0->vir, sb);
            par_copy(dst, VST0->vir, sb);
            if (st_sz > sb) {
                memset(dst + sb, 0, st_sz - sb);
            }
        }
        size_t o  = st_sz;
        size_t co = 0;
        for (int j = 0; j < 3; ++j) {
            const size_t bytes = logical(STATE_BANK[j + 1]);
            const size_t p_sz  = B(STATE_BANK[j + 1])->size;
            if (k == 0) {
                memcpy(dst + o, conv_entry.data() + co, bytes);
            } else if (ver_snap_layer_major) {
                const int    ngdn = 3 * NB;
                const size_t lb   = bytes / (size_t) ngdn;
                for (int l = 0; l < ngdn; ++l) {
                    char * src = (char *) VSNAP[conv_set][j]->vir + ((size_t) l * ver_rows + (k - 1)) * lb;
                    VSNAP[conv_set][j]->invalidate(src, lb);
                    memcpy(dst + o + (size_t) l * lb, src, lb);
                }
            } else {
                char * src = (char *) VSNAP[conv_set][j]->vir + (size_t) (k - 1) * bytes;
                VSNAP[conv_set][j]->invalidate(src, bytes);
                memcpy(dst + o, src, bytes);
            }
            if (p_sz > bytes) {
                memset(dst + o + bytes, 0, p_sz - bytes);
            }
            o  += p_sz;
            co += bytes;
        }
        GGML_ASSERT(o == state_image_b);
        return;
    }
    const int    saved_delta_set  = delta_set;
    const int    saved_delta_n    = delta_n;
    const bool   saved_delta_live = delta_live;
    const int    saved_conv_set   = conv_set;
    const int    saved_conv_n     = conv_n;
    const bool   saved_conv_valid = conv_entry_valid;
    conv_entry_cached = false;
    state->invalidate(state->vir, sb);
    par_copy((uint8_t *) VST0->vir, state->vir, sb);

    delta_set  = saved_conv_set;
    delta_n    = k;
    delta_live = k > 0;
    materialize_deltas();
    restore_conv(k);
    seq_state_save(dst);

    par_copy((uint8_t *) state->vir, VST0->vir, sb);
    state->flush(state->vir, sb);
    delta_set        = saved_delta_set;
    delta_n          = saved_delta_n;
    delta_live       = saved_delta_live;
    conv_set         = saved_conv_set;
    conv_n           = saved_conv_n;
    conv_entry_valid = saved_conv_valid;
}

// llama.cpp's sequence state (prompt cache / context checkpoint). The KV pools and recurrent state live in CMM, not
// in the llama.cpp cache tensors, so this blob carries the KV pages before the current cell and core/seqstate's blob.
void qwen35_moe_sgl::kvd_copy_page(size_t p) {
    for (size_t j = 0; j < kvd_src.size(); ++j) {
        char * src = kvd_src[j].second + p * kv_page_b;
        (*kvd_src[j].first)->invalidate(src, kv_page_b);
        memcpy(kvd_dst + (j * kvd_pages + p) * kv_page_b, src, kv_page_b);
    }
}

void qwen35_moe_sgl::kv_written(size_t page0, size_t pages_end, const kv_snap * except) {
    for (kv_snap & s : kv_snaps) {
        if (&s != except) {
            for (size_t p = page0; p < std::min(pages_end, s.dirty.size()); ++p) {
                s.dirty[p] = 1;
            }
        }
    }
}

void qwen35_moe_sgl::kvd_finish(size_t page0, size_t pages_end) {
    if (kvd_left.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::unique_lock<std::mutex> lock(kvd_mu);
    const size_t                 n = std::min(pages_end, kvd_st.size());
    for (size_t p = page0; p < n; ++p) {
        if (kvd_st[p] == 0) {
            kvd_st[p] = 1;
            lock.unlock();
            kvd_copy_page(p);
            lock.lock();
            kvd_st[p] = 2;
            kvd_left.fetch_sub(1, std::memory_order_release);
        }
    }
    kvd_cv.notify_all();
    kvd_cv.wait(lock, [&] {  // pages the thread had already taken
        for (size_t p = page0; p < n; ++p) {
            if (kvd_st[p] == 1) {
                return false;
            }
        }
        return true;
    });
}

void qwen35_moe_sgl::kvd_loop() {
    std::unique_lock<std::mutex> lock(kvd_mu);
    for (;;) {
        size_t p = 0;
        kvd_cv.wait(lock, [&] {
            if (kvd_stop) {
                return true;
            }
            for (p = 0; p < kvd_st.size(); ++p) {
                if (kvd_st[p] == 0) {
                    return true;
                }
            }
            return false;
        });
        if (kvd_stop) {
            return;
        }
        kvd_st[p] = 1;
        lock.unlock();
        kvd_copy_page(p);
        lock.lock();
        kvd_st[p] = 2;
        kvd_left.fetch_sub(1, std::memory_order_release);
        kvd_cv.notify_all();
    }
}

qwen35_moe_sgl::~qwen35_moe_sgl() {
    dflash_bridge_register_target(false);
    kvd_finish(0, SIZE_MAX);
    {
        std::lock_guard<std::mutex> lock(kvd_mu);
        kvd_stop = true;
    }
    kvd_cv.notify_all();
    if (kvd_thread.joinable()) {
        kvd_thread.join();
    }
}

void qwen35_moe_sgl::clear_slot_ver(slot_ver_t & sv) {
    sv.ver_c0           = -1;
    sv.ver_n            = 0;
    sv.ver_stride       = 0;
    sv.ver_delta_stride = 0;
    sv.ver_pos0         = -1;
    sv.ver_is_mtp       = false;
    sv.ver_packed       = false;
    sv.snap_contig      = false;
}

int qwen35_moe_sgl::packed_max_slots_for(int stride) const {
    if (stride == 4) {
        return packed4_pool_slots;
    }
    if (stride == 8) {
        return packed8_pool_slots;
    }
    return 0;
}

bool qwen35_moe_sgl::slot_active_ver_slices(int slot, ver_cmm_slice dl[3], ver_cmm_slice sn[3]) const {
    const auto & sv = slot_ver[(size_t) slot];
    if (sv.ver_c0 < 0 || sv.ver_n <= 0) {
        return false;
    }
    if (sv.ver_is_mtp) {
        for (int k = 0; k < 3; ++k) {
            if (!sv.delta_mtp[sv.dset][k] || !sv.snap_mtp[k]) {
                return false;
            }
            dl[k] = { &sv.delta_mtp[sv.dset][k], 0, sv.delta_mtp[sv.dset][k]->size };
            sn[k] = { &sv.snap_mtp[k], 0, sv.snap_mtp[k]->size };
        }
        return true;
    }
    if (sv.ver_packed) {
        const int dstride = sv.ver_delta_stride > 0 ? sv.ver_delta_stride : sv.ver_stride;
        const int pmax    = packed_max_slots_for(dstride);
        if (pmax <= 0 || slot < 0 || slot >= pmax) {
            return false;
        }
        const axera_cmm * pd[3] = {
            dstride == 4 ? &PACKED_DELTA_U : &PACKED8_DELTA_U,
            dstride == 4 ? &PACKED_DELTA_K : &PACKED8_DELTA_K,
            dstride == 4 ? &PACKED_DELTA_G : &PACKED8_DELTA_G,
        };
        const axera_cmm * ps = dstride == 4 ? PACKED_SNAP : PACKED8_SNAP;
        const size_t      nb = (size_t) (2 * pmax);
        const size_t      ns = (size_t) pmax;
        const size_t      bi = (size_t) (2 * slot + sv.dset);
        for (int k = 0; k < 3; ++k) {
            if (!(*pd[k]) || !ps[k]) {
                return false;
            }
            const size_t db = (*pd[k])->size / nb;
            const size_t sb = ps[k]->size / ns;
            dl[k] = { pd[k], bi * db, db };
            sn[k] = { &ps[k], (size_t) slot * sb, sb };
        }
        return true;
    }
    const bool        use16 = sv.ver_stride == 16 && (bool) sv.delta16[0][0];
    const axera_cmm * dc    = use16 ? sv.delta16[sv.dset] : sv.delta[sv.dset];
    const axera_cmm * sc    = use16 ? sv.snap16 : sv.snap;
    for (int k = 0; k < 3; ++k) {
        if (!dc[k] || !sc[k]) {
            return false;
        }
        dl[k] = { &dc[k], 0, dc[k]->size };
        sn[k] = { &sc[k], 0, sc[k]->size };
    }
    return true;
}

bool qwen35_moe_sgl::slot_state_prepare_ver(int slot, const sgl_slot0_state_header & h, ver_cmm_mut_slice dl[3],
                                            ver_cmm_mut_slice sn[3]) {
    auto &     sv         = slot_ver[(size_t) slot];
    const bool ver_is_mtp = (h.flags & SGL_SLOT0_FLAG_VER_IS_MTP) != 0;
    const bool ver_packed = (h.flags & SGL_SLOT0_FLAG_VER_PACKED) != 0;
    if (ver_is_mtp) {
        if (slot != 0 || !ensure_mtp_verify()) {
            return false;
        }
        ensure_slot_ver_mtp(0);
        for (int k = 0; k < 3; ++k) {
            dl[k] = { &sv.delta_mtp[0][k], 0, sv.delta_mtp[0][k] ? sv.delta_mtp[0][k]->size : 0 };
            sn[k] = { &sv.snap_mtp[k], 0, sv.snap_mtp[k] ? sv.snap_mtp[k]->size : 0 };
        }
    } else if (ver_packed) {
        const int pmax = packed_max_slots_for(h.ver_stride);
        if (pmax <= 0 || slot < 0 || slot >= pmax) {
            return false;
        }
        axera_cmm * pd[3] = {
            h.ver_stride == 4 ? &PACKED_DELTA_U : &PACKED8_DELTA_U,
            h.ver_stride == 4 ? &PACKED_DELTA_K : &PACKED8_DELTA_K,
            h.ver_stride == 4 ? &PACKED_DELTA_G : &PACKED8_DELTA_G,
        };
        axera_cmm *  ps = h.ver_stride == 4 ? PACKED_SNAP : PACKED8_SNAP;
        const size_t nb = (size_t) (2 * pmax);
        const size_t ns = (size_t) pmax;
        const size_t bi = (size_t) (2 * slot);  // restore into dset=0
        for (int k = 0; k < 3; ++k) {
            if (!(*pd[k]) || !ps[k]) {
                return false;
            }
            const size_t db = (*pd[k])->size / nb;
            const size_t sb = ps[k]->size / ns;
            dl[k] = { pd[k], bi * db, db };
            sn[k] = { &ps[k], (size_t) slot * sb, sb };
        }
    } else if (h.ver_stride == 16) {
        if (!ver1_16.c.k) {
            return false;
        }
        ensure_slot_ver16(slot);
        for (int k = 0; k < 3; ++k) {
            dl[k] = { &sv.delta16[0][k], 0, sv.delta16[0][k] ? sv.delta16[0][k]->size : 0 };
            sn[k] = { &sv.snap16[k], 0, sv.snap16[k] ? sv.snap16[k]->size : 0 };
        }
    } else {
        if (!ver.k && !ver1.c.k) {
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

size_t qwen35_moe_sgl::slot_state_size(int slot, uint32_t flags) const {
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

    size_t total_bytes = sizeof(sgl_slot0_state_header);
    for (int k = 0; k < 4; ++k) {
        total_bytes += logical(STATE_BANK[k]);
    }
    if (has_ver) {
        for (int k = 0; k < 3; ++k) {
            total_bytes += dl[k].bytes + sn[k].bytes;
        }
    }
    if (!partial) {
        const int64_t end_cell = has_ver ? std::max<int64_t>(slot_cell[(size_t) slot], sv.ver_c0 + sv.ver_n)
                                         : slot_cell[(size_t) slot];
        const size_t  nkv      = std::min<size_t>(slot_pages[(size_t) slot].size(), (size_t) ((end_cell + PG - 1) / PG));
        total_bytes += (size_t) NB * nkv * kv_page_b;
        if (slot == 0 && mtp_bound && MKV && mtp_kv_pages > 0) {
            const size_t mp_bytes = mtp_kv_bytes / (size_t) mtp_kv_pages;
            const size_t mp_pages = std::min<size_t>((size_t) mtp_kv_pages, (size_t) ((end_cell + PG - 1) / PG));
            total_bytes += mp_pages * mp_bytes;
        }
    }
    return total_bytes;
}

size_t qwen35_moe_sgl::slot_state_write(int slot, void * dst, size_t /*size*/, uint32_t flags) {
    const bool    partial = (flags & state_flags_partial_only) != 0;
    const auto &  sv      = slot_ver[(size_t) slot];
    ver_cmm_slice dl[3], sn[3];
    const bool    has_ver  = slot_active_ver_slices(slot, dl, sn);
    const int64_t end_cell = has_ver ? std::max<int64_t>(slot_cell[(size_t) slot], sv.ver_c0 + sv.ver_n)
                                     : slot_cell[(size_t) slot];
    const size_t  used_pg  = (size_t) ((end_cell + PG - 1) / PG);
    const uint32_t nkv     = partial ? 0u : (uint32_t) std::min<size_t>(slot_pages[(size_t) slot].size(), used_pg);

    uint64_t mtp_kv_n = 0;
    if (slot == 0 && !partial && mtp_bound && MKV && mtp_kv_pages > 0) {
        const size_t mp_bytes = mtp_kv_bytes / (size_t) mtp_kv_pages;
        const size_t mp_pages = std::min<size_t>((size_t) mtp_kv_pages, used_pg);
        mtp_kv_n              = (uint64_t) mp_pages * mp_bytes;
    }

    sgl_slot0_state_header h{};
    memcpy(h.magic, SGL_SLOT0_MAGIC, SGL_SLOT0_MAGIC_LEN);
    h.version     = SGL_SLOT0_VERSION;
    h.flags       = (partial ? SGL_SLOT0_FLAG_PARTIAL : 0u) | (has_ver ? SGL_SLOT0_FLAG_HAS_VER : 0u) |
                    (sv.ver_is_mtp ? SGL_SLOT0_FLAG_VER_IS_MTP : 0u) |
                    (sv.snap_contig ? SGL_SLOT0_FLAG_SNAP_CONTIG : 0u) |
                    (has_ver && sv.ver_packed ? SGL_SLOT0_FLAG_VER_PACKED : 0u);
    h.n_attn      = (uint32_t) NB;
    h.kv_split    = kv_split ? 1u : 0u;
    h.kv_page_b   = (uint32_t) kv_page_b;
    h.nkv_pages   = nkv;
    h.slot_cell   = slot_cell[(size_t) slot];
    h.slot_last_t = slot_last_t[(size_t) slot];
    h.ver_n       = has_ver ? sv.ver_n : 0;
    h.ver_c0      = has_ver ? sv.ver_c0 : -1;
    h.ver_stride  = has_ver ? (sv.ver_packed && sv.ver_delta_stride > 0 ? sv.ver_delta_stride : sv.ver_stride) : 0;
    h.ver_pos0    = has_ver ? sv.ver_pos0 : -1;
    for (int k = 0; k < 4; ++k) {
        h.st_bytes[k] = logical(STATE_BANK[k]);
    }
    if (has_ver) {
        for (int k = 0; k < 3; ++k) {
            h.delta_bytes[k] = dl[k].bytes;
            h.snap_bytes[k]  = sn[k].bytes;
        }
    }
    h.mtp_kv_n = mtp_kv_n;
    h.kv_n     = (uint64_t) NB * (uint64_t) nkv * (uint64_t) kv_page_b;

    char * p = (char *) dst;
    auto write_cmm = [&](const axera_cmm & c, size_t off, size_t n_bytes) {
        char * src_p = (char *) c->vir + off;
        c->invalidate(src_p, n_bytes);
        memcpy(p, src_p, n_bytes);
        p += n_bytes;
    };
    memcpy(p, &h, sizeof(h));
    p += sizeof(h);
    for (int k = 0; k < 4; ++k) {
        write_cmm(SLOT_ST[k], (size_t) slot * (size_t) h.st_bytes[k], (size_t) h.st_bytes[k]);
    }
    if (has_ver) {
        for (int k = 0; k < 3; ++k) {
            write_cmm(*dl[k].buf, dl[k].offset, dl[k].bytes);
        }
        for (int k = 0; k < 3; ++k) {
            write_cmm(*sn[k].buf, sn[k].offset, sn[k].bytes);
        }
    }
    if (mtp_kv_n > 0) {
        write_cmm(MKV, 0, (size_t) mtp_kv_n);
    }
    const auto & sp = slot_pages[(size_t) slot];
    for (int j = 0; j < NB && nkv > 0; ++j) {
        const axera_cmm & c = kv_split ? KVL[(size_t) j] : B("b3_kv");
        for (uint32_t pg = 0; pg < nkv; ++pg) {
            const size_t phys = (size_t) sp[pg];
            char *       src  = (char *) c->vir + ((kv_split ? 0 : (size_t) j * kv_total_pages) + phys) * kv_page_b;
            c->invalidate(src, kv_page_b);
            memcpy(p, src, kv_page_b);
            p += kv_page_b;
        }
    }
    return (size_t) (p - (char *) dst);
}

bool qwen35_moe_sgl::slot_state_validate_header(const sgl_slot0_state_header & h, int slot, bool partial,
                                                size_t size_bytes, size_t & need_bytes) const {
    const bool h_partial = (h.flags & SGL_SLOT0_FLAG_PARTIAL) != 0;
    const bool h_has_ver = (h.flags & SGL_SLOT0_FLAG_HAS_VER) != 0;
    const bool kv_ok     = partial ? (h.nkv_pages == 0 && h.kv_n == 0 && h.mtp_kv_n == 0)
                                   : (h.nkv_pages <= (uint32_t) kv_pool_pages &&
                                      h.kv_n == (uint64_t) NB * h.nkv_pages * h.kv_page_b);
    if (h.version != SGL_SLOT0_VERSION || h_partial != partial || h.n_attn != (uint32_t) NB ||
        h.kv_split != (kv_split ? 1u : 0u) || h.kv_page_b != (uint32_t) kv_page_b ||
        h.slot_cell < 0 || h.slot_cell > kv_cells || !kv_ok) {
        return false;
    }
    if (h.mtp_kv_n > 0 && slot != 0) {
        return false;
    }
    need_bytes = sizeof(h) + (size_t) h.mtp_kv_n + (size_t) h.kv_n;
    for (int k = 0; k < 4; ++k) {
        if (h.st_bytes[k] != logical(STATE_BANK[k])) {
            return false;
        }
        need_bytes += (size_t) h.st_bytes[k];
    }
    if (h_has_ver) {
        if (h.ver_c0 < 0 || h.ver_n <= 0 || h.ver_pos0 < 0 ||
            h.ver_stride <= 0 || h.ver_n > h.ver_stride ||
            h.ver_c0 + h.ver_n > kv_cells) {
            return false;
        }
        for (int k = 0; k < 3; ++k) {
            need_bytes += (size_t) h.delta_bytes[k] + (size_t) h.snap_bytes[k];
        }
    }
    return size_bytes >= need_bytes && (h.mtp_kv_n == 0 || (MKV && h.mtp_kv_n <= MKV->size));
}

size_t qwen35_moe_sgl::slot_state_read(int slot, const void * src, size_t size_bytes, uint32_t flags) {
    if (slot < 0 || slot >= (int) slot_cell.size() || !SLOT_ST[0] || size_bytes < sizeof(sgl_slot0_state_header)) {
        return 0;
    }
    const bool partial = (flags & state_flags_partial_only) != 0;
    sgl_slot0_state_header h{};
    memcpy(&h, src, sizeof(h));
    size_t need_bytes = 0;
    if (!slot_state_validate_header(h, slot, partial, size_bytes, need_bytes)) {
        return 0;
    }
    const bool        h_has_ver = (h.flags & SGL_SLOT0_FLAG_HAS_VER) != 0;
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
    auto read_cmm = [&](axera_cmm & c, size_t off, size_t n_bytes) {
        char * dst_p = (char *) c->vir + off;
        memcpy(dst_p, p, n_bytes);
        c->flush(dst_p, n_bytes);
        p += n_bytes;
    };
    for (int k = 0; k < 4; ++k) {
        read_cmm(SLOT_ST[k], (size_t) slot * (size_t) h.st_bytes[k], (size_t) h.st_bytes[k]);
    }
    auto & sv = slot_ver[(size_t) slot];
    if (h_has_ver) {
        for (int k = 0; k < 3; ++k) {
            read_cmm(*dl[k].buf, dl[k].offset, dl[k].bytes);
        }
        for (int k = 0; k < 3; ++k) {
            read_cmm(*sn[k].buf, sn[k].offset, sn[k].bytes);
        }
        sv.dset             = 0;
        sv.ver_c0           = h.ver_c0;
        sv.ver_n            = h.ver_n;
        sv.ver_stride       = h.ver_stride;
        sv.ver_delta_stride = h.ver_stride;
        sv.ver_pos0         = h.ver_pos0;
        sv.ver_is_mtp  = (h.flags & SGL_SLOT0_FLAG_VER_IS_MTP) != 0;
        sv.snap_contig = (h.flags & SGL_SLOT0_FLAG_SNAP_CONTIG) != 0;
        sv.ver_packed  = (h.flags & SGL_SLOT0_FLAG_VER_PACKED) != 0;
    } else {
        clear_slot_ver(sv);
    }
    if (h.mtp_kv_n > 0) {
        read_cmm(MKV, 0, (size_t) h.mtp_kv_n);
    }
    for (int j = 0; j < NB && !partial && h.nkv_pages > 0; ++j) {
        const axera_cmm & c = kv_split ? KVL[(size_t) j] : B("b3_kv");
        for (uint32_t pg = 0; pg < h.nkv_pages; ++pg) {
            const size_t phys = (size_t) sp[pg];
            kv_touch(phys, phys + 1);
            char * d = (char *) c->vir + ((kv_split ? 0 : (size_t) j * kv_total_pages) + phys) * kv_page_b;
            memcpy(d, p, kv_page_b);
            c->flush(d, kv_page_b);
            p += kv_page_b;
        }
    }
    slot_cell[(size_t) slot]   = h.slot_cell;
    slot_last_t[(size_t) slot] = h.slot_last_t;
    if (indices_loaded_slot == slot) {
        indices_loaded_slot = -1;
    }
    dflash_bridge_seq_rm(partial ? (h.slot_last_t >= 0 ? h.slot_last_t + 1 : (int32_t) h.slot_cell) : 0, slot);
    return need_bytes;
}

size_t qwen35_moe_sgl::state_seq_size(int32_t seq_id, uint32_t flags) const {
    if (!kv_page_b || !banks.count("b0_attn_state_in") || !seq) {
        return 0;
    }
    if (bdec.k != nullptr) {
        const int slot = seq_id < 0 ? 0 : (int) seq_id;
        return slot_state_size(slot, flags);
    }
    return state_size(flags);
}

size_t qwen35_moe_sgl::state_seq_write(int32_t seq_id, void * dst, size_t size, uint32_t flags) {
    if (bdec.k != nullptr) {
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

size_t qwen35_moe_sgl::state_seq_read(int32_t seq_id, const void * src, size_t size, uint32_t flags) {
    if (bdec.k != nullptr) {
        axera_timer tr("state read");
        if (size >= 16 && memcmp(src, "AXSGLMS1", 8) == 0) {
            slot_reset_all_pages();
            return 0;
        }
        if (size >= sizeof(sgl_slot0_state_header) &&
            memcmp(src, SGL_SLOT0_MAGIC, SGL_SLOT0_MAGIC_LEN) == 0) {
            const int slot = seq_id < 0 ? 0 : (int) seq_id;
            return slot_state_read(slot, src, size, flags);
        }
        return 0;
    }
    return state_read(src, size, flags);
}

size_t qwen35_moe_sgl::state_size(uint32_t flags) const {
    if (!kv_page_b || !banks.count("b0_attn_state_in") || !seq) {
        return 0;
    }
    if (bdec.k != nullptr) {
        return slot_state_size(0, flags);
    }
    const bool   partial = flags & state_flags_partial_only;
    const size_t seq_n   = seq->size(partial);
    if (!seq_n) {
        return 0;
    }
    const int64_t state_cell = seq->cell() < 0 ? 0 : seq->cell();
    const size_t  nkv_pages  = std::min<size_t>((size_t) kv_pages, (size_t) ((state_cell + PG - 1) / PG));
    size_t n = sizeof(sgl_state_header) + seq_n;
    if (!partial) {
        n += (size_t) NB * nkv_pages * kv_page_b;
    }
    return n;
}

size_t qwen35_moe_sgl::state_write(void * dst, size_t size, uint32_t flags) {
    axera_timer tw("state write");
    const size_t total = state_size(flags);
    if (!total || size < total) {
        return 0;
    }
    if (bdec.k != nullptr) {
        return slot_state_write(0, dst, size, flags);
    }
    const bool   partial     = flags & state_flags_partial_only;
    const int64_t state_cell = seq->cell() < 0 ? 0 : seq->cell();
    const size_t  nkv_pages  = std::min<size_t>((size_t) kv_pages, (size_t) ((state_cell + PG - 1) / PG));
    const size_t  seq_n      = seq->size(partial);

    sgl_state_header h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "AXSGL2", sizeof(h.magic) - 1);
    h.version        = 4;
    h.kind           = 3;
    h.partial        = partial;
    h.n_attn         = NB;
    h.nkv_pages      = partial ? 0 : (uint32_t) nkv_pages;
    h.kv_total_pages = (uint32_t) kv_total_pages;
    h.kv_split       = kv_split;
    h.state_cell     = seq->cell();
    if (!partial && nkv_pages > 0) {
        static std::mt19937 rng{std::random_device{}()};
        do {
            h.snap_id = (uint32_t) rng();
        } while (h.snap_id == 0);
        kv_snap s;
        s.id   = h.snap_id;
        s.cell = h.state_cell;
        s.dirty.assign(nkv_pages, 0);
        kv_snaps.push_front(std::move(s));
        if (kv_snaps.size() > 4) {
            kv_snaps.pop_back();
        }
    }
    h.kv_page_b      = kv_page_b;
    h.kv_n           = partial ? 0 : (uint64_t) NB * nkv_pages * kv_page_b;
    h.seq_n          = seq_n;

    char * p = (char *) dst;
    memcpy(p, &h, sizeof(h));
    p += sizeof(h);
    if (!partial) {
        kvd_finish(0, SIZE_MAX);  // an earlier deferred blob
    }
    if (!partial && (flags & state_flags_deferred) && nkv_pages > 0) {
        {
            std::lock_guard<std::mutex> lock(kvd_mu);
            kvd_dst   = p;
            kvd_pages = nkv_pages;
            kvd_src.clear();
            for (int j = 0; j < NB; ++j) {
                const axera_cmm & c = kv_split ? KVL[j] : B("b3_kv");
                kvd_src.emplace_back(&c, (char *) c->vir + (kv_split ? 0 : (size_t) j * kv_total_pages * kv_page_b));
            }
            kvd_st.assign(nkv_pages, 0);
            kvd_left.store(nkv_pages, std::memory_order_release);
            if (!kvd_thread.joinable()) {
                kvd_thread = std::thread([this] { kvd_loop(); });
            }
        }
        kvd_cv.notify_all();
        p += (size_t) NB * nkv_pages * kv_page_b;
    } else if (!partial) {
        const size_t page_n = nkv_pages * kv_page_b;
        if (kv_split) {
            for (const axera_cmm & c : KVL) {
                c->invalidate(c->vir, page_n);
                memcpy(p, c->vir, page_n);
                p += page_n;
            }
        } else {
            const axera_cmm & c = B("b3_kv");
            for (int j = 0; j < NB; ++j) {
                char * src = (char *) c->vir + (size_t) j * kv_total_pages * kv_page_b;
                c->invalidate(src, page_n);
                memcpy(p, src, page_n);
                p += page_n;
            }
        }
    }
    if (seq->write((uint8_t *) p, seq_n, partial) != seq_n) {
        return 0;
    }
    p += seq_n;
    return (size_t) (p - (char *) dst);
}

size_t qwen35_moe_sgl::state_read(const void * src, size_t size, uint32_t flags) {
    axera_timer tr("state read");
    if (bdec.k != nullptr && size >= 16 && memcmp(src, "AXSGLMS1", 8) == 0) {
        slot_reset_all_pages();
        return 0;
    }
    if (bdec.k != nullptr && size >= sizeof(sgl_slot0_state_header) &&
        memcmp(src, SGL_SLOT0_MAGIC, SGL_SLOT0_MAGIC_LEN) == 0) {
        return slot_state_read(0, src, size, flags);
    }
    if (size < sizeof(sgl_state_header)) {
        return 0;
    }
    const bool partial = flags & state_flags_partial_only;
    sgl_state_header h;
    memcpy(&h, src, sizeof(h));
    if (memcmp(h.magic, "AXSGL2", sizeof(h.magic) - 1) != 0 || h.version != 4 || h.kind != 3 || h.n_attn != NB ||
        h.partial != partial ||
        h.kv_split != kv_split || h.kv_page_b != kv_page_b || h.kv_total_pages != (uint32_t) kv_total_pages ||
        (partial ? h.nkv_pages != 0 || h.kv_n != 0 :
         h.nkv_pages > (uint32_t) kv_pages || h.kv_n != (uint64_t) NB * h.nkv_pages * h.kv_page_b) ||
        h.state_cell < -1 || h.state_cell > kv_cells || !h.seq_n) {
        return 0;
    }
    const size_t need = sizeof(h) + h.kv_n + h.seq_n;
    if (size < need) {
        return 0;
    }
    const char * p = (const char *) src + sizeof(h);
    if (!h.partial) {
        // the pools' pages that already hold this state stay (see kv_snap); src may be a deferred blob still being
        // filled, whose pages are complete exactly where the pools were written since
        kv_snap * snap = nullptr;
        for (kv_snap & s : kv_snaps) {
            if (h.snap_id != 0 && s.id == h.snap_id && s.cell == h.state_cell && s.dirty.size() == h.nkv_pages) {
                snap = &s;
            }
        }
        if (!snap) {
            kvd_finish(0, SIZE_MAX);
        }
        size_t copied = 0;
        for (size_t pg = 0; pg < h.nkv_pages; ++pg) {
            bool take = !snap || snap->dirty[pg];
            if (!take) {
                continue;
            }
            kvd_finish(pg, pg + 1);
            for (int j = 0; j < NB; ++j) {
                const axera_cmm & c = kv_split ? KVL[j] : B("b3_kv");
                char * d = (char *) c->vir + ((kv_split ? 0 : (size_t) j * kv_total_pages) + pg) * kv_page_b;
                memcpy(d, p + ((size_t) j * h.nkv_pages + pg) * kv_page_b, kv_page_b);
                c->flush(d, kv_page_b);
            }
            kv_written(pg, pg + 1, snap);
            ++copied;
        }
        if (snap) {
            std::fill(snap->dirty.begin(), snap->dirty.end(), 0);
        } else if (h.snap_id != 0) {
            kv_snap s;
            s.id   = h.snap_id;
            s.cell = h.state_cell;
            s.dirty.assign(h.nkv_pages, 0);
            kv_snaps.push_front(std::move(s));
            if (kv_snaps.size() > 4) {
                kv_snaps.pop_back();
            }
        }
        p += (size_t) NB * h.nkv_pages * h.kv_page_b;
    }
    if (seq->read((const uint8_t *) p, h.seq_n) != h.seq_n) {
        return 0;
    }
    p += h.seq_n;
    delta_set        = -1;
    delta_n          = 0;
    delta_live       = false;
    conv_entry_valid  = false;
    conv_entry_cached = false;
    conv_set          = -1;
    conv_n           = 0;
    dec_state_dirty  = true;
    state_dirty      = true;
    deferred_valid   = false;
    if (bdec.k != nullptr) {
        slot_reset_all_pages();
    }
    return (size_t) (p - (const char *) src);
}

// T (2 - 4) consecutive tokens from cell c0 through the verification kernel. The recurrent state stays in its pool at
// the entry cell; the accepted prefix is folded in by the next call. The hidden rows of all T rows land in ver_h.
bool qwen35_moe_sgl::verify(int64_t c0, const ggml_bf16_t * xb, const int32_t * pb, int T) {
    kv_touch((size_t) (c0 / PG), (size_t) ((c0 + T + PG - 1) / PG) + KVD_MARGIN);
    GGML_ASSERT(ver.k && T >= 1 && T <= ver_rows);
    if (!conv_entry_cached) {
        axera_timer tc("conv save");
        size_t      o = 0;
        for (int k = 0; k < 3; ++k) {
            axera_cmm &  pool  = B(STATE_BANK[k + 1]);
            const size_t bytes = logical(STATE_BANK[k + 1]);
            pool->invalidate(pool->vir, bytes);
            memcpy(conv_entry.data() + o, pool->vir, bytes);
            o += bytes;
        }
    }
    conv_entry_valid  = true;
    conv_entry_cached = false;
    memcpy(VX->vir, xb, (size_t) T * H * sizeof(ggml_bf16_t));
    for (int r = T; r < ver_rows; ++r) {
        memcpy((ggml_bf16_t *) VX->vir + (size_t) r * H, xb + (size_t) (T - 1) * H, (size_t) H * sizeof(ggml_bf16_t));
    }
    VX->flush();
    auto * pos = ver_has_posn ? (int32_t *) VPOSN->vir : nullptr;
    auto * pid = (int32_t *) VPIDS->vir;
    auto * loc = (int32_t *) VLOC->vir;
    const int rows = ver_rows;
    const int axes = (int) (ver.k->in_bytes("position_ids") / ((size_t) rows * sizeof(int32_t)));
    GGML_ASSERT(rows >= 2 && rows <= 16 && T >= 1 && T <= rows && axes >= 1 && axes <= 4);
    for (int r = 0; r < rows; ++r) {
        const int     rr = std::min(r, T - 1);
        const int64_t c  = c0 + rr;
        if (pos) {
            pos[r] = (int32_t) c;
        }
        for (int s = 0; s < axes; ++s) {
            pid[s * rows + r] = pb[(size_t) rr * 4 + std::min(s, 3)];
        }
        if (r < T) {
            loc[2 * r]     = (int32_t) (c / PG);
            loc[2 * r + 1] = (int32_t) (c % PG);
        } else {
            loc[2 * r]     = kv_scratch_page;
            loc[2 * r + 1] = r % PG;
        }
    }
    const int64_t np = ver_has_valid_kv ? ((c0 + PG - 1) / PG) : ((c0 + T + PG - 1) / PG);
    GGML_ASSERT(np * PG <= man.context);
    ((int32_t *) VINDPTR->vir)[0] = 0;
    ((int32_t *) VINDPTR->vir)[1] = (int32_t) np;
    if (ver_has_ntok) {
        *(int32_t *) VNT->vir = T;
        VNT->flush();
    }
    if (ver_has_valid_kv) {
        *(int32_t *) VVALID_KV->vir = (int32_t) c0;
        VVALID_KV->flush();
    }
    if (ver_has_posn) {
        VPOSN->flush();
    }
    for (const axera_cmm * b : { &VPIDS, &VLOC, &VINDPTR }) {
        (*b)->flush();
    }
    // Configure runtime DFlash layer tap routing table (sentinel slot = num_slots - 1, typically 8)
    std::vector<std::pair<int, ggml_tensor *>> active_taps;
    int ver_tap_slots_total = 0;
    int ver_embed_slot      = -1;
    if (ver_has_taps && VTAP_SLOT) {
        const int max_slots = (int) (ver.k->in_bytes("dflash_taps") / ((size_t) rows * H * sizeof(ggml_bf16_t))) - 1;
        ver_tap_slots_total = max_slots + 1;
        auto *    ts        = (int32_t *) VTAP_SLOT->vir;
        for (int il = 0; il < L; ++il) {
            ts[il] = max_slots;
        }
        if (dflash_zero_copy && !dflash_zc_layers.empty()) {
            for (int k = 0; k < (int) dflash_zc_layers.size() && k < max_slots; ++k) {
                const int il = dflash_zc_layers[(size_t) k];
                if (il >= 0 && il < L) {
                    ts[il] = k;
                } else if (il == -1) {
                    ver_embed_slot = k;
                }
            }
        } else {
            int next_slot = 0;
            for (int il = 0; il < L && next_slot < max_slots; ++il) {
                if (il < (int) dflash_tap_out.size() && dflash_tap_out[il] != nullptr) {
                    ts[il] = next_slot;
                    active_taps.push_back({ next_slot, dflash_tap_out[il] });
                    ++next_slot;
                }
            }
        }
        VTAP_SLOT->flush();
    }
    // If decode uses split per-layer KV pools (KVL) while decode.verify uses contiguous kv_pool, mirror active pages
    const int64_t end_pages = (c0 + T + PG - 1) / PG;
    if (ver_has_kv_pool && VKV_POOL && !KVL.empty()) {
        GGML_ASSERT(end_pages <= ver_kv_pages);
        const size_t copy_b = (size_t) end_pages * kv_page_b;
        for (int j = 0; j < NB; ++j) {
            KVL[j]->invalidate(KVL[j]->vir, copy_b);
            memcpy((char *) VKV_POOL->vir + (size_t) j * ver_kv_pages * kv_page_b, KVL[j]->vir, copy_b);
        }
        VKV_POOL->flush();
    }
    const int stale    = delta_set >= 0 ? delta_set : 0;
    const int set      = 1 - (delta_live ? delta_set : stale);
    const int prev_set = delta_live ? delta_set : stale;
    static const char * SN[3] = { "cqsnap", "cksnap", "cvsnap" };
    bind_deltas(ver, set, prev_set);
    for (int k = 0; k < 3; ++k) {
        ver.in[ver.k->input(SN[k])] = axera_io(VSNAP[set][k], ver.k->in_bytes(SN[k]));
    }
    *(int32_t *) VNPREV->vir = delta_n;
    VNPREV->flush();
    ver.out[ver.k->output("output")] = axera_io(VOUT, ver.k->out_bytes("output"));
    {
        axera_timer tl("layers (verify)");
        ver.k->run(ver.in, ver.out, "verify");
    }
    if (ver_has_kv_pool && VKV_POOL && !KVL.empty()) {
        const int64_t p0     = c0 / PG;
        const size_t  off_b  = (size_t) p0 * kv_page_b;
        const size_t  copy_b = (size_t) (end_pages - p0) * kv_page_b;
        for (int j = 0; j < NB; ++j) {
            char * src_p = (char *) VKV_POOL->vir + (size_t) j * ver_kv_pages * kv_page_b + off_b;
            VKV_POOL->invalidate(src_p, copy_b);
            memcpy((char *) KVL[j]->vir + off_b, src_p, copy_b);
            KVL[j]->flush((char *) KVL[j]->vir + off_b, copy_b);
        }
    }
    if (!ver_skip_h) {
        VOUT->invalidate(VOUT->vir, (size_t) T * H * sizeof(ggml_bf16_t));
        ver_h.resize((size_t) T * H);
        for (int r = 0; r < T; ++r) {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) VOUT->vir + (size_t) r * H, ver_h.data() + (size_t) r * H, H);
        }
    }
    if (dflash_zero_copy && !dflash_zc_layers.empty() && VTAPS) {
        if (ver_embed_slot >= 0) {
            ggml_bf16_t * dst_slot = (ggml_bf16_t *) VTAPS->vir + (size_t) ver_embed_slot * (size_t) rows * H;
            memcpy(dst_slot, xb, (size_t) T * H * sizeof(ggml_bf16_t));
            VTAPS->flush(dst_slot, (size_t) T * H * sizeof(ggml_bf16_t));
        }
        dflash_tap_cmm desc{};
        desc.cmm_ctx     = VTAPS.get();
        desc.vir         = VTAPS->vir;
        desc.phy         = VTAPS->phy_of(VTAPS->vir);
        desc.bytes       = (uint32_t) VTAPS->size;
        desc.tap_slots   = ver_tap_slots_total;
        desc.rows_stride = rows;
        desc.valid_rows  = T;
        desc.row0        = tap_verify_row0;
        desc.hidden      = H;
        dflash_bridge_publish_vtaps(desc);
    } else {
        if (!active_taps.empty() && VTAPS) {
            const size_t slot_elems = (size_t) rows * H;
            for (const auto & [slot, dst_t] : active_taps) {
                ggml_bf16_t * src_slot = (ggml_bf16_t *) VTAPS->vir + (size_t) slot * slot_elems;
                VTAPS->invalidate(src_slot, (size_t) T * H * sizeof(ggml_bf16_t));
                for (int r = 0; r < T; ++r) {
                    const int gr = tap_verify_row0 + r;
                    if (gr >= 0 && gr < dst_t->ne[1]) {
                        ggml_bf16_to_fp32_row(src_slot + (size_t) r * H,
                                              (float *) ((char *) dst_t->data + (size_t) gr * dst_t->nb[1]), H);
                    }
                }
            }
        }
        if (dflash_embed_out) {
            for (int r = 0; r < T; ++r) {
                const int gr = tap_verify_row0 + r;
                if (gr >= 0 && gr < dflash_embed_out->ne[1]) {
                    ggml_bf16_to_fp32_row(xb + (size_t) r * H,
                                          (float *) ((char *) dflash_embed_out->data + (size_t) gr * dflash_embed_out->nb[1]), H);
                }
            }
        }
    }
    delta_set        = set;
    delta_n          = T;
    delta_live       = true;
    conv_set         = set;
    conv_n           = T;
    conv_entry_valid = true;
    state_dirty      = true;
    return true;
}

void qwen35_moe_sgl::paging(int64_t hist, int64_t write_cell) {
    const int64_t pages = (hist + PG - 1) / PG;
    ((int32_t *) ((char *) META->vir + META_INDPTR))[0] = 0;
    ((int32_t *) ((char *) META->vir + META_INDPTR))[1] = (int32_t) pages;
    *(int32_t *) ((char *) META->vir + META_LASTLEN)    = (int32_t) (pages ? hist - (pages - 1) * PG : 0);
    const int32_t write_page = prefill_pages ? (*prefill_pages)[(size_t) (write_cell / PG)] : (int32_t) (write_cell / PG);
    ((int32_t *) ((char *) META->vir + META_CLOC))[0]   = write_page;
    ((int32_t *) ((char *) META->vir + META_CLOC))[1]   = (int32_t) (write_cell % PG);
}

// One row of the token embedding as bf16: from the NPU table's host-visible copy when it exists, else converted from
// the GGUF table (the same conversion embw_make() does, so both give the same row).
void qwen35_moe_sgl::embed_row(int64_t id, ggml_bf16_t * dst) const {
    if (EMBW) {
        memcpy(dst, (const ggml_bf16_t *) EMBW->vir + (size_t) id * H, H * sizeof(ggml_bf16_t));
        return;
    }
    const char * row = (const char *) tok_w->data + (size_t) id * tok_w->nb[1];
    auto generic = [&](ggml_bf16_t * o) {
        float f[8192];
        GGML_ASSERT(H <= 8192);
        ggml_get_type_traits(tok_w->type)->to_float(row, f, H);
        ggml_fp32_to_bf16_row(f, o, H);
    };
    if (tok_w->type == GGML_TYPE_BF16) {
        memcpy(dst, row, H * sizeof(ggml_bf16_t));
    } else if (tok_w->type == GGML_TYPE_F32) {
        ggml_fp32_to_bf16_row((const float *) row, dst, H);
#if defined(__ARM_NEON)
    } else if (tok_w->type == GGML_TYPE_Q8_0 && H % 32 == 0) {
        // Q8_0 blocks (fp16 scale, 32 x int8) straight to bf16, bit for bit what to_float + ggml_fp32_to_bf16 give
        // (round to nearest even; a subnormal becomes a signed zero): a 4096-row chunk in about a millisecond
        const uint8_t * b = (const uint8_t *) row;
        auto *          o = (uint16_t *) dst;
        for (int k = 0; k < H / 32; ++k, b += 34, o += 32) {
            ggml_fp16_t dh;
            memcpy(&dh, b, sizeof(dh));
            const float32x4_t d = vdupq_n_f32(ggml_fp16_to_fp32(dh));
            for (int j = 0; j < 32; j += 8) {
                const int16x8_t q = vmovl_s8(vld1_s8((const int8_t *) b + 2 + j));
                uint16x4_t      r2[2];
                for (int h = 0; h < 2; ++h) {
                    const int32x4_t  qi  = vmovl_s16(h ? vget_high_s16(q) : vget_low_s16(q));
                    const uint32x4_t u   = vreinterpretq_u32_f32(vmulq_f32(vcvtq_f32_s32(qi), d));
                    const uint32x4_t hi  = vshrq_n_u32(u, 16);
                    const uint32x4_t r   = vshrq_n_u32(vaddq_u32(u, vaddq_u32(vdupq_n_u32(0x7fff), vandq_u32(hi, vdupq_n_u32(1)))), 16);
                    const uint32x4_t sub = vceqq_u32(vandq_u32(u, vdupq_n_u32(0x7f800000)), vdupq_n_u32(0));
                    r2[h]                = vmovn_u32(vbslq_u32(sub, vandq_u32(hi, vdupq_n_u32(0x8000)), r));
                }
                vst1q_u16(o + j, vcombine_u16(r2[0], r2[1]));
            }
        }
        static std::atomic<int> checked{ 0 };  // the first rows against the generic conversion
        if (checked.load(std::memory_order_relaxed) < 64 && checked.fetch_add(1) < 64) {
            std::vector<ggml_bf16_t> ref(H);
            generic(ref.data());
            GGML_ASSERT(memcmp(ref.data(), dst, H * sizeof(ggml_bf16_t)) == 0 && "Q8_0 token row: NEON and generic differ");
        }
#endif
    } else {
        generic(dst);
    }
}

// The bf16 table in CMM and the two gathers bound to it: only the MTP draft path reads the table on the NPU, so it is
// built when that path is set up (0.97 GiB for a 248k x 2048 table that plain decoding does not need).
void qwen35_moe_sgl::embw_make() {
    if (EMBW) {
        return;
    }
    axera_timer    te("init: token embedding table (npu)");
    const size_t   wb = emb4k.k->in_bytes("weight");
    const bool direct_bf16 = tok_w->type == GGML_TYPE_BF16 && ggml_is_contiguous(tok_w) && ggml_nbytes(tok_w) == wb;
    const bool try_nvme    = direct_bf16 && wb >= nvme_cmm::kPageBytes && nvme_cmm::env_mode() != nvme_cmm::Mode::OFF;
    EMBW = try_nvme ? axera_cmm_alloc_raw_aligned(wb, nvme_cmm::kPageBytes) : axera_cmm_alloc(wb);
    if (direct_bf16) {
        if (!try_nvme || !axera_nvme_cmm_load_tensor(tok_w, EMBW.get(), EMBW->vir, wb)) {
            memcpy(EMBW->vir, tok_w->data, wb);
            EMBW->flush(EMBW->vir, wb);
        }
        if (EMBW->size > wb) {
            memset((char *) EMBW->vir + wb, 0, EMBW->size - wb);
            EMBW->flush((char *) EMBW->vir + wb, EMBW->size - wb);
        }
    } else {
        axera_for_rows_f32(tok_w, [&](int64_t r, const float * row) {
            ggml_fp32_to_bf16_row(row, (ggml_bf16_t *) EMBW->vir + (size_t) r * H, H);
        });
        EMBW->flush();
    }
    emb4k.in[emb4k.k->input("weight")] = axera_io(EMBW, EMBW->size);
    emb1.in[emb1.k->input("weight")]   = axera_io(EMBW, EMBW->size);
}

// n token ids (1 .. 4096) through the 4096-row gather; the pad rows repeat the last id, the caller reads only its n
void qwen35_moe_sgl::embed_tokens(const int32_t * toks, int n) {
    GGML_ASSERT(emb && n > 0 && n <= WN);
    if (!EMBW) {  // no NPU table (it exists once MTP runs): the n rows on the host workers, straight into the chunk input
        axera_timer te("token embedding (cpu)");
        auto *      xb = (ggml_bf16_t *) XB->vir;
        // in parts on the host workers, each flushing its own rows (one flush of the 17 MB chunk costs more than the
        // conversion); the pad rows repeat the last id, as the NPU gather's do
        const int parts = 16, per = WN / parts;
        GGML_ASSERT(per * parts == WN);
        axera_host_pool().run(parts, [&](int64_t c) {
            for (int i = (int) c * per; i < ((int) c + 1) * per; ++i) {
                const int64_t id = toks[std::min(i, n - 1)];
                GGML_ASSERT(id >= 0 && id < tok_w->ne[1]);
                embed_row(id, xb + (size_t) i * H);
            }
            XB->flush(xb + (size_t) c * per * H, (size_t) per * H * sizeof(ggml_bf16_t));
        });
        return;
    }
    auto * ti = (int32_t *) EMBI->vir;
    for (int i = 0; i < WN; ++i) {
        ti[i] = toks[std::min(i, n - 1)];
    }
    EMBI->flush();
    axera_timer te("token embedding");
    emb4k.k->run(emb4k.in, emb4k.out, "token embedding (prefill)");
}

// prefill pages from cell c0 (a page's first): n rows x [n][H] bf16 (x) or f32 (xf, xf_nb1 bytes per row), their
// positions p4 [n][4]; the hidden states of the requested rows into the compact h (one [H] row per out_rows entry)
void qwen35_moe_sgl::prefill(int64_t c0, int n, const ggml_bf16_t * x, const float * xf, size_t xf_nb1,
                             const int32_t * toks, const int32_t * p4, float * h,
                             const std::vector<int> & out_rows) {
    GGML_ASSERT(c0 % PG == 0);
    if (prefill_pages) {
        const size_t p0 = (size_t) (c0 / PG);
        const size_t p1 = (size_t) ((c0 + n + PG - 1) / PG);
        GGML_ASSERT(p1 <= prefill_pages->size());
        for (size_t p = p0; p < p1; ++p) {
            const size_t phys = (size_t) (*prefill_pages)[p];
            kv_touch(phys, phys + 1);
        }
    } else {
        GGML_ASSERT(c0 + n <= kv_cells);
        kv_touch((size_t) (c0 / PG), (size_t) ((c0 + n + PG - 1) / PG) + KVD_MARGIN);
    }
    GGML_ASSERT((x != nullptr) + (xf != nullptr) + (toks != nullptr) == 1);
    const size_t xr           = (size_t) H * sizeof(ggml_bf16_t);
    const bool   skip_taps    = dflash_bridge_skip_prefill_taps();
    const int    max_ctx_rows = dflash_bridge_max_ctx_rows();
    const int    tap_start    = skip_taps ? n : ((max_ctx_rows > 0) ? std::max(tap_replay_prefix, n - max_ctx_rows) : tap_replay_prefix);
    for (int r0 = 0; r0 < n; r0 += WN) {
        const int     live = std::min(WN, n - r0);
        const int64_t cell = c0 + r0;
        {  // the first layer reads this padded chunk directly; the MoE writes the next layer's input to PX
            axera_timer tx("prefill: input copy + flush");
            if (toks) {
                embed_tokens(toks + r0, live);
            } else if (xf) {
                axera_host_pool().run(live, [&](int64_t i) {
                    ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) (r0 + i) * xf_nb1),
                                          (ggml_bf16_t *) XB->vir + (size_t) i * H, H);
                });
            } else {
                memcpy(XB->vir, x + (size_t) r0 * H, (size_t) live * xr);
            }
            if (!toks) {
                memset((ggml_bf16_t *) XB->vir + (size_t) live * H, 0, (size_t) (WN - live) * xr);
                XB->flush();
            }
        }
        {  // every page's positions once, in its kernel layout; a page then only moves the pointer
            axera_timer tpos("prefill: positions");
            auto * pp = (int32_t *) POS->vir;
            const size_t page_ints = (size_t) AX * PG;
            const int pages_live = (live + PG - 1) / PG;
            for (int r = 0; r < pages_live * PG; ++r) {
                for (int a = 0; a < AX; ++a) {
                    pp[(size_t) (r / PG) * page_ints + (size_t) a * PG + r % PG] =
                        r < live ? p4[(size_t) (r0 + r) * 4 + a] : 0;
                }
            }
            POS->flush(POS->vir, (size_t) pages_live * page_ints * sizeof(int32_t));
            const int full_rows = live - live % PG;
            if (full_rows == 3840 || full_rows == 4096) {
                auto * bp = (int32_t *) PBIG->vir;
                for (int r = 0; r < full_rows; ++r) {
                    for (int a = 0; a < AX; ++a) {
                        bp[(size_t) a * full_rows + r] = p4[(size_t) (r0 + r) * 4 + a];
                    }
                }
                PBIG->flush(PBIG->vir, (size_t) AX * full_rows * sizeof(int32_t));
            }
            const int tail_live = live % PG;
            if (tail_live > 0 && tail_live <= 128 && man.has("prefill.attn128")) {
                auto * tp = (int32_t *) GPT->vir;
                for (int r = 0; r < 128; ++r) {
                    for (int a = 0; a < AX; ++a) {
                        tp[(size_t) a * 128 + r] = r < tail_live ? p4[(size_t) (r0 + live - tail_live + r) * 4 + a] : 0;
                    }
                }
                GPT->flush();
            }
        }
        // The pages alternate the two state sets, and every layer starts at the chunk's current set: the pools are
        // global, so a per-layer swap would leave different layers in different sets. One swap after the chunk moves
        // the current set (all layers' final states) into the decode bank.
        axera_timer tl("prefill (chunk)");
        const int  chunk_par = state_parity;
        const int  full      = live - live % PG;
        const bool gdn_big   = full > 0 && ((full == 4096 && man.has("prefill.gdn4096")) ||
                                            (full == 3840 && man.has("prefill.gdn3840")));
        // A big call is one state transition, not one per page: it reads the current set and writes the other.
        const int chunk_trans = gdn_big ? 1 + (full < live ? 1 : 0) : (live + PG - 1) / PG;
        bool attn_big_contiguous = true;
        if (prefill_pages && full > 0) {
            const size_t p0     = (size_t) (cell / PG);
            const size_t np_big = (size_t) (full / PG);
            for (size_t k = 1; k < np_big; ++k) {
                if ((*prefill_pages)[p0 + k] != (*prefill_pages)[p0] + (int32_t) k) {
                    attn_big_contiguous = false;
                    break;
                }
            }
        }
        for (int il = 0; il < L; ++il) {
            const bool gdn = il % 4 != 3;
            call *     big  = full == 4096 ? &pre_big4096[chunk_par][il] :
                              full == 3840 ? &pre_big3840[chunk_par][il] : nullptr;
            const bool big_run = big && big->k != nullptr && (gdn || attn_big_contiguous);
            int        s0      = 0;
            int        par     = chunk_par;
            if (big_run) {
                const axera_cmm & src = il == 0 ? XB : PX;
                big->in[big->ix] = axera_io(src.get(), (char *) src->vir, big->k->in_bytes("x"));
                if (big->ires >= 0) {
                    big->out[big->ires] = axera_io(PA.get(), (char *) PA->vir, big->k->out_bytes("residual_out"));
                }
                if (big->iout >= 0) {
                    big->out[big->iout] = axera_io(PA.get(), (char *) PA->vir, big->k->out_bytes("output"));
                }
                if (!gdn) {
                    paging(cell, cell);
                    META->flush(META->vir, META_BYTES);
                }
                axera_timer ta(gdn ? "prefill: gdn (big, layer)" : "prefill: attn (big, layer)");
                big->k->run(big->in, big->out, gdn ? "prefill gdn big" : "prefill attn big");
                s0  = full;
                par ^= 1;
            }
            for (int s = s0; s < live; s += PG) {
                const int     v    = std::min(PG, live - s);
                const int64_t c    = cell + s;
                call &      pcf  = pre_attn[par][il];
                call &      pct  = pre_tail[par][il];
                const bool  tail_call = pct.k != nullptr && v <= 128;
                call &      pc   = tail_call ? pct : pcf;
                const axera_cmm & src = il == 0 ? XB : PX;
                pc.in[pc.ix] = axera_io(src.get(), (char *) src->vir + (size_t) s * xr, tail_call ? pc.k->in_bytes("x") : (uint32_t) (PG * xr));
                if (gdn) {
                    pc.out[pc.ires] = axera_io(PA.get(), (char *) PA->vir + (size_t) s * xr,
                                               tail_call ? pc.k->out_bytes("residual_out") : (uint32_t) (PG * xr));
                } else {
                    pc.out[pc.iout] = axera_io(PA.get(), (char *) PA->vir + (size_t) s * xr,
                                               tail_call ? pc.k->out_bytes("output") : (uint32_t) (PG * xr));
                    pc.in[pc.ipos]  = tail_call ? axera_io(GPT, pc.k->desc->in[pc.ipos].bytes) :
                                                  axera_io(POS.get(), (char *) POS->vir + (size_t) (s / PG) * AX * PG * sizeof(int32_t),
                                                           pc.k->desc->in[pc.ipos].bytes);
                }
                {
                    axera_timer tpg("prefill: paging");
                    paging(c, c);
                    *(int32_t *) ((char *) META->vir + META_VALID) = v;
                    META->flush(META->vir, META_BYTES);
                }
                axera_timer ta(gdn ? "prefill: gdn (chunk, layer)" : "prefill: attn (chunk, layer)");
                pc.k->run(pc.in, pc.out, gdn ? "prefill gdn" : "prefill attn");
                par ^= 1;
            }
            const bool moev_run = !pre_moev.empty() && live < WN;
            if (live < WN) {
                *(int32_t *) ((char *) META->vir + META_VALID) = live;
                META->flush(META->vir, META_BYTES);
                if (!moev_run) {
                    axera_timer tp("prefill: padding");
                    pad.k->run(pad.in, pad.out, "prefill padding");
                }
            }
            axera_timer tm("prefill: moe (chunk, layer)");
            call & mo = moev_run ? pre_moev[il] : pre_moe[il];
            mo.k->run(mo.in, mo.out, moev_run ? "prefill moev" : "prefill moe");
            if (dflash_zero_copy && !dflash_zc_layers.empty()) {
                const int first_r = std::max(0, tap_start - r0);
                const int n_keep  = live - first_r;
                if (n_keep > 0) {
                    const int p_stride = std::max(n_keep, 256);
                    if (!PTAPS || PTAPS->size < (size_t) 9 * (size_t) p_stride * H * sizeof(ggml_bf16_t)) {
                        PTAPS = axera_cmm_alloc((size_t) 9 * (size_t) p_stride * H * sizeof(ggml_bf16_t));
                    }
                    auto par_copy_rows = [&](ggml_bf16_t * dst, const ggml_bf16_t * src, int n_rows) {
                        const int chunks = std::min(8, n_rows);
                        if (chunks <= 1 || n_rows < 64) {
                            memcpy(dst, src, (size_t) n_rows * H * sizeof(ggml_bf16_t));
                            return;
                        }
                        axera_host_pool().run(chunks, [&](int64_t ci) {
                            const int r_beg = (int) ((ci * n_rows) / chunks);
                            const int r_end = (int) (((ci + 1) * n_rows) / chunks);
                            memcpy(dst + (size_t) r_beg * H, src + (size_t) r_beg * H,
                                   (size_t) (r_end - r_beg) * H * sizeof(ggml_bf16_t));
                        });
                    };
                    for (int k = 0; k < (int) dflash_zc_layers.size() && k < 8; ++k) {
                        const int target_il = dflash_zc_layers[(size_t) k];
                        if (il == 0 && target_il == -1) {
                            XB->invalidate((char *) XB->vir + (size_t) first_r * xr, (size_t) n_keep * xr);
                            ggml_bf16_t * dst_slot = (ggml_bf16_t *) PTAPS->vir + (size_t) k * (size_t) p_stride * H;
                            par_copy_rows(dst_slot, (const ggml_bf16_t *) XB->vir + (size_t) first_r * H, n_keep);
                        } else if (target_il == il) {
                            PX->invalidate((char *) PX->vir + (size_t) first_r * xr, (size_t) n_keep * xr);
                            ggml_bf16_t * dst_slot = (ggml_bf16_t *) PTAPS->vir + (size_t) k * (size_t) p_stride * H;
                            par_copy_rows(dst_slot, (const ggml_bf16_t *) PX->vir + (size_t) first_r * H, n_keep);
                        }
                    }
                }
            } else {
                if (il == 0 && dflash_embed_out != nullptr) {
                    XB->invalidate(XB->vir, (size_t) live * xr);
                    axera_host_pool().run(live, [&](int64_t r) {
                        const int gr = r0 + (int) r - tap_replay_prefix;
                        if (gr >= 0 && gr < dflash_embed_out->ne[1]) {
                            ggml_bf16_to_fp32_row((const ggml_bf16_t *) XB->vir + (size_t) r * H,
                                                  (float *) ((char *) dflash_embed_out->data + (size_t) gr * dflash_embed_out->nb[1]), H);
                        }
                    });
                }
                if (il < (int) dflash_tap_out.size() && dflash_tap_out[il] != nullptr) {
                    PX->invalidate(PX->vir, (size_t) live * xr);
                    ggml_tensor * dst_t = dflash_tap_out[il];
                    axera_host_pool().run(live, [&](int64_t r) {
                        const int gr = r0 + (int) r - tap_replay_prefix;
                        if (gr >= 0 && gr < dst_t->ne[1]) {
                            ggml_bf16_to_fp32_row((const ggml_bf16_t *) PX->vir + (size_t) r * H,
                                                  (float *) ((char *) dst_t->data + (size_t) gr * dst_t->nb[1]), H);
                        }
                    });
                }
            }
        }
        if (dflash_zero_copy && !dflash_zc_layers.empty() && PTAPS) {
            const int first_r = std::max(0, tap_start - r0);
            const int n_keep  = live - first_r;
            if (n_keep > 0) {
                const int    p_stride  = std::max(n_keep, 256);
                const size_t pt_bytes  = (size_t) 9 * (size_t) p_stride * xr;
                PTAPS->flush(PTAPS->vir, pt_bytes);
                dflash_tap_cmm desc{};
                desc.cmm_ctx     = PTAPS.get();
                desc.vir         = PTAPS->vir;
                desc.phy         = PTAPS->phy_of(PTAPS->vir);
                desc.bytes       = (uint32_t) pt_bytes;
                desc.tap_slots   = 9;
                desc.rows_stride = p_stride;
                desc.valid_rows  = n_keep;
                desc.row0        = 0;
                desc.hidden      = H;
                dflash_bridge_stage_prefill_chunk(desc, n_keep, prefill_slot_id);
            }
        }
        if (chunk_trans & 1) {
            states_swap();
        }
        axera_timer tconv("prefill: output rows");
        std::vector<int> want;
        int min_lr = live, max_lr = -1;
        for (size_t i = 0; i < out_rows.size(); ++i) {
            if (out_rows[i] >= r0 && out_rows[i] < r0 + live) {
                const int lr = out_rows[i] - r0;
                min_lr = std::min(min_lr, lr);
                max_lr = std::max(max_lr, lr);
                want.push_back((int) i);
            }
        }
        if (!want.empty()) {
            PX->invalidate((char *) PX->vir + (size_t) min_lr * xr, (size_t) (max_lr - min_lr + 1) * xr);
            axera_host_pool().run((int64_t) want.size(), [&](int64_t i) {
                const int slot = want[(size_t) i];
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) PX->vir + (size_t) (out_rows[slot] - r0) * H,
                                      h + (size_t) slot * H, H);
            });
        }
    }
    state_dirty = true;
}

// one token at cell c > 0, its history the c cells before it
void qwen35_moe_sgl::decode(int64_t c, const ggml_bf16_t * x, const int32_t * p4, float * h) {
    kv_touch((size_t) (c / PG), (size_t) (c / PG) + 1 + KVD_MARGIN);
    {
        axera_timer ts("decode host: sync states");
        sync_dec_states();
    }
    if (x) {
        axera_timer tx("decode host: x");
        memcpy(DX->vir, x, H * sizeof(ggml_bf16_t));
        DX->flush();
    } else {  // the NPU embedding wrote one row straight into DX
        axera_timer tx("decode host: x");
        DX->invalidate(DX->vir, H * sizeof(ggml_bf16_t));
        x = (const ggml_bf16_t *) DX->vir;
    }
    {
        axera_timer tp("decode host: positions");
        for (int a = 0; a < AX && a < 4; ++a) {
            ((int32_t *) DPOS->vir)[a] = p4[a];
        }
        DPOS->flush();
        paging(c, c);
        META->flush(META->vir, META_VALID);
    }
    {
        axera_timer tl("layers (decode)");
        call * dc = &dec;
        static const bool buckets_on = [] {
            const char * e = std::getenv("GGML_AXERA_DECODE_BUCKET");
            return !e || std::atoi(e) != 0;
        }();
        // Every history takes the smallest bucket that fits its context by default. GGML_AXERA_DECODE_BUCKET_MIN
        // remains an escape hatch for reproducing the old 2048-cell threshold.
        static const int64_t bucket_min = [] {
            const char * e = std::getenv("GGML_AXERA_DECODE_BUCKET_MIN");
            return e ? std::max<int64_t>(0, std::atoll(e)) : 0;
        }();
        if (buckets_on && c >= bucket_min) {
            const int64_t need = c / PG + 1;  // the history pages and the page this token writes
            for (auto & d : dec_more) {
                if (d.pages >= need) {
                    dc = &d.c;
                    break;
                }
            }
        }
        static const void * last_kernel = nullptr;
        if (last_kernel != dc->k) {
            GGML_LOG_INFO("axera qwen35_moe_sgl: decode cell %lld uses %s (%zu pages)\n", (long long) c,
                          dc->k->desc->role.c_str(), (size_t) (dc->k->in_bytes("indices") / sizeof(int32_t)));
            last_kernel = dc->k;
        }
        dc->k->run(dc->in, dc->out, "decode");
    }
    {
        axera_timer to("decode host: output");
        if (h) {  // (a fused head reads the bf16 row on the NPU)
            DOUT->invalidate(DOUT->vir, H * sizeof(ggml_bf16_t));
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) DOUT->vir, h, H);
        }
    }
    state_dirty = true;
}

void qwen35_moe_sgl::slot_zero_single() {
    for (int k = 0; k < 4; ++k) {
        axera_cmm & dst = B(STATE_BANK[k]);
        memset(dst->vir, 0, logical(STATE_BANK[k]));
        dst->flush(dst->vir, logical(STATE_BANK[k]));
    }
}

void qwen35_moe_sgl::slot_copy_state(int slot, bool to_single) {
    axera_timer t(to_single ? "slot state: load" : "slot state: save");
    for (int k = 0; k < 4; ++k) {
        const size_t bytes = logical(STATE_BANK[k]);
        axera_cmm &  single = B(STATE_BANK[k]);
        char *       slot_p = (char *) SLOT_ST[k]->vir + (size_t) slot * bytes;
        char *       sing_p = (char *) single->vir;
        char *       src    = to_single ? slot_p : sing_p;
        char *       dst    = to_single ? sing_p : slot_p;
        (to_single ? SLOT_ST[k] : single)->invalidate(src, bytes);
        if (k == 0) {
            constexpr int chunks = 8;
            axera_host_pool().run(chunks, [&](int64_t ci) {
                const size_t b0 = ((size_t) ci * bytes) / chunks;
                const size_t b1 = ((size_t) (ci + 1) * bytes) / chunks;
                memcpy(dst + b0, src + b0, b1 - b0);
            });
        } else {
            memcpy(dst, src, bytes);
        }
        (to_single ? single : SLOT_ST[k])->flush(dst, bytes);
    }
}

void qwen35_moe_sgl::slot_free_pages(int slot) {
    if (slot < 0 || slot >= bdec_max_slots) {
        return;
    }
    for (int32_t phys : slot_pages[(size_t) slot]) {
        if (phys >= 0 && phys < (int32_t) page_owner.size() && page_owner[(size_t) phys] == (int8_t) slot) {
            page_owner[(size_t) phys] = -1;
        }
    }
    slot_pages[(size_t) slot].clear();
    slot_cell[(size_t) slot]   = -1;
    slot_last_t[(size_t) slot] = -1;
    clear_slot_ver(slot_ver[(size_t) slot]);
    if (indices_loaded_slot == slot) {
        indices_loaded_slot  = -1;
        indices_loaded_pages = 0;
    }
}

void qwen35_moe_sgl::slot_reset_all_pages() {
    for (int s = 0; s < bdec_max_slots; ++s) {
        slot_pages[(size_t) s].clear();
        slot_cell[(size_t) s]   = -1;
        slot_last_t[(size_t) s] = -1;
        clear_slot_ver(slot_ver[(size_t) s]);
    }
    page_owner.assign((size_t) kv_pool_pages, -1);
    indices_loaded_slot  = -1;
    indices_loaded_pages = 0;
}

bool qwen35_moe_sgl::slot_ensure_pages(int slot, int need_pages) {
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
                if (indices_loaded_slot == slot) {
                    indices_loaded_slot = -1;
                }
                return true;
            }
        }
    }
    // 2. First-fit contiguous run of length add (keeps prefill.attn4096/3840 fast path active).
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
                if (indices_loaded_slot == slot) {
                    indices_loaded_slot = -1;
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
    if (indices_loaded_slot == slot) {
        indices_loaded_slot = -1;
    }
    return true;
}

void qwen35_moe_sgl::sync_indices_for_slot(int slot, int npages) {
    if (npages <= 0) {
        return;
    }
    if (indices_loaded_slot == slot && indices_loaded_pages >= npages) {
        return;
    }
    const auto & sp = slot_pages[(size_t) slot];
    GGML_ASSERT((int) sp.size() >= npages);
    memcpy(INDICES->vir, sp.data(), (size_t) npages * sizeof(int32_t));
    INDICES->flush(INDICES->vir, (size_t) npages * sizeof(int32_t));
    indices_loaded_slot  = slot;
    indices_loaded_pages = npages;
}

void qwen35_moe_sgl::kv_touch_slot_pages(int slot, int64_t c0, int len) {
    const auto & sp = slot_pages[(size_t) slot];
    const size_t p0 = (size_t) (c0 / PG);
    const size_t p1 = (size_t) ((c0 + len + PG - 1) / PG);
    for (size_t p = p0; p < p1 && p < sp.size(); ++p) {
        const size_t phys = (size_t) sp[p];
        kv_touch(phys, phys + 1);
    }
}

void qwen35_moe_sgl::on_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) {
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

void qwen35_moe_sgl::on_seq_keep(int32_t seq_id) {
    if (!bdec.k) {
        return;
    }
    for (int s = 0; s < bdec_max_slots; ++s) {
        if (s != seq_id) {
            slot_free_pages(s);
        }
    }
}

void qwen35_moe_sgl::mixed_step_chunk(mstep_t & ms, const std::vector<mstep_req> & reqs,
                                      const ggml_bf16_t * batch_rows, const float * batch_f32, size_t batch_f32_nb1,
                                      const int32_t * batch_tokens, const int32_t * pb,
                                      const std::vector<int> & hfrow, float * hf) {
    const int n_req = (int) reqs.size();
    const int rows  = ms.rows;
    const int axes  = (int) (ms.c.k->in_bytes("position_ids") / ((size_t) rows * sizeof(int32_t)));

    auto * mx   = (ggml_bf16_t *) ms.X->vir;
    auto * pid  = (int32_t *) ms.PIDS->vir;
    auto * qo   = (int32_t *) ms.QO->vir;
    auto * msl  = (int32_t *) ms.SLOTS->vir;
    auto * ip   = (int32_t *) ms.INDPTR->vir;
    auto * idx  = (int32_t *) BINDICES->vir;
    auto * vlen = (int32_t *) ms.VLEN->vir;
    auto * loc  = (int32_t *) ms.LOC->vir;

    int row_cursor  = 0;
    int page_cursor = 0;
    const int max_bidx = (int) (BINDICES->size / sizeof(int32_t));
    qo[0]           = 0;
    ip[0]           = 0;
    int32_t seq_ids[16], row_begs[16], row_lens[16];
    {
        int zslots[16];
        int nz = 0;
        for (int i = 0; i < n_req; ++i) {
            if (reqs[(size_t) i].c0 == 0) {
                zslots[nz++] = reqs[(size_t) i].slot;
            }
        }
        if (nz > 0) {
            axera_timer tz("slot zero (mixed)");
            const size_t b0 = logical(STATE_BANK[0]);
            const int    nc = nz >= 4 ? 2 : 8;
            const size_t ch = ((b0 + nc - 1) / nc + 4095) & ~size_t(4095);
            axera_host_pool().run((int64_t) nz * (nc + 3), [&](int64_t t) {
                const int slot = zslots[(int) (t / (nc + 3))];
                const int sub  = (int) (t % (nc + 3));
                if (sub < nc) {
                    const size_t off = (size_t) sub * ch;
                    if (off < b0) {
                        memset((char *) SLOT_ST[0]->vir + (size_t) slot * b0 + off, 0, std::min(ch, b0 - off));
                    }
                } else {
                    const int    k     = sub - nc + 1;
                    const size_t bytes = logical(STATE_BANK[k]);
                    memset((char *) SLOT_ST[k]->vir + (size_t) slot * bytes, 0, bytes);
                }
            });
            for (int i = 0; i < nz; ++i) {
                for (int k = 0; k < 4; ++k) {
                    const size_t bytes = logical(STATE_BANK[k]);
                    SLOT_ST[k]->flush((char *) SLOT_ST[k]->vir + (size_t) zslots[i] * bytes, bytes);
                }
            }
        }
    }
    for (int i = 0; i < n_req; ++i) {
        const auto & rq = reqs[(size_t) i];
        if (rq.c0 == 0 && dflash_zero_copy) {
            dflash_bridge_begin_slot(rq.slot);
        }
        msl[i]      = rq.slot;
        vlen[i]     = (int32_t) rq.c0;
        seq_ids[i]  = rq.slot;
        row_begs[i] = row_cursor;
        row_lens[i] = rq.len;

        const auto & sp = slot_pages[(size_t) rq.slot];
        kv_touch_slot_pages(rq.slot, rq.c0, rq.len);
        const int np = rows > PG ? (int) ((rq.c0 + rq.len + PG - 1) / PG) : (int) ((rq.c0 + PG - 1) / PG);
        if (np > (int) sp.size() || page_cursor + np > max_bidx) {
            GGML_ABORT("axera qwen35_moe_sgl: mixed_step BINDICES overflow (slot=%d np=%d sp=%zu cursor=%d max=%d)\n",
                       rq.slot, np, sp.size(), page_cursor, max_bidx);
        }
        for (int p = 0; p < np; ++p) {
            idx[page_cursor++] = sp[(size_t) p];
        }
        ip[i + 1] = page_cursor;

        for (int r = 0; r < rq.len; ++r) {
            const int     gr = rq.r0 + r;
            const int     lr = row_cursor + r;
            const int64_t c  = rq.c0 + r;
            if (batch_tokens) {
                embed_row(batch_tokens[gr], mx + (size_t) lr * H);
            } else if (batch_rows) {
                memcpy(mx + (size_t) lr * H, batch_rows + (size_t) gr * H, (size_t) H * sizeof(ggml_bf16_t));
            } else {
                ggml_fp32_to_bf16_row((const float *) ((const char *) batch_f32 + (size_t) gr * batch_f32_nb1),
                                      mx + (size_t) lr * H, H);
            }
            for (int a = 0; a < axes; ++a) {
                pid[a * rows + lr] = pb[(size_t) gr * 4 + std::min(a, 3)];
            }
            loc[2 * lr]     = sp[(size_t) (c / PG)];
            loc[2 * lr + 1] = (int32_t) (c % PG);
        }
        row_cursor += rq.len;
        qo[i + 1]   = row_cursor;
    }
    if (page_cursor < max_bidx) {
        memset(idx + page_cursor, 0, (size_t) (max_bidx - page_cursor) * sizeof(int32_t));
    }
    for (int i = n_req; i < ms.cap; ++i) {
        msl[i]    = 0;
        vlen[i]   = 0;
        qo[i + 1] = row_cursor;
        ip[i + 1] = page_cursor;
    }
    if (row_cursor < rows) {
        memset(mx + (size_t) row_cursor * H, 0, (size_t) (rows - row_cursor) * H * sizeof(ggml_bf16_t));
        for (int a = 0; a < axes; ++a) {
            memset(pid + a * rows + row_cursor, 0, (size_t) (rows - row_cursor) * sizeof(int32_t));
        }
        for (int lr = row_cursor; lr < rows; ++lr) {
            loc[2 * lr]     = kv_scratch_page;
            loc[2 * lr + 1] = lr % PG;
        }
    }
    *(int32_t *) ms.REQ->vir = n_req;

    int embed_slot = -1;
    {
        const int max_taps = (int) (ms.TAPS->size / ((size_t) rows * H * sizeof(ggml_bf16_t))) - 1;
        auto *    ts       = (int32_t *) VTAP_SLOT->vir;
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
    }
    if (dflash_zero_copy && embed_slot >= 0) {
        ggml_bf16_t * dst_slot = (ggml_bf16_t *) ms.TAPS->vir + (size_t) embed_slot * (size_t) rows * H;
        memcpy(dst_slot, mx, (size_t) row_cursor * H * sizeof(ggml_bf16_t));
        ms.TAPS->flush(dst_slot, (size_t) row_cursor * H * sizeof(ggml_bf16_t));
    }

    for (const axera_cmm * b : { &ms.X, &ms.PIDS, &ms.QO, &ms.REQ, &ms.SLOTS, &ms.INDPTR, &BINDICES, &ms.VLEN, &ms.LOC }) {
        (*b)->flush();
    }
    {
        const char * tag = rows == 128 ? "layers (mixed step t128)" : "layers (mixed step t256)";
        axera_timer tm(tag);
        if (ms.is_1blk) {
            const int    kv_i = ms.c.k->find_input("paged_kv_cache");
            const size_t kv_b = kv_i >= 0 ? ms.c.k->in_bytes("paged_kv_cache") : 0;
            for (int b = 0; b < NB; ++b) {
                *(int32_t *) ms.BLK->vir = b;
                ms.BLK->flush();
                if (kv_i >= 0) {
                    ms.c.in[kv_i] = kv_io(b, kv_b);
                }
                ms.c.k->run(ms.c.in, ms.c.out, tag);
            }
        } else {
            ms.c.k->run(ms.c.in, ms.c.out, tag);
        }
    }

    (*ms.out)->invalidate((*ms.out)->vir, (size_t) row_cursor * H * sizeof(ggml_bf16_t));
    const auto * out_bf16 = (const ggml_bf16_t *) (*ms.out)->vir;
    for (int i = 0; i < n_req; ++i) {
        const auto & rq = reqs[(size_t) i];
        for (size_t oi = 0; oi < hfrow.size(); ++oi) {
            if (hfrow[oi] >= rq.r0 && hfrow[oi] < rq.r0 + rq.len) {
                const int lr = row_begs[i] + (hfrow[oi] - rq.r0);
                ggml_bf16_to_fp32_row(out_bf16 + (size_t) lr * H, hf + oi * H, H);
            }
        }
        slot_cell[rq.slot]   = rq.c0 + rq.len;
        slot_last_t[rq.slot] = pb[(size_t) (rq.r0 + rq.len - 1) * 4];
    }

    if (dflash_zero_copy && !dflash_zc_layers.empty()) {
        dflash_tap_cmm desc{};
        desc.cmm_ctx     = ms.TAPS.get();
        desc.vir         = ms.TAPS->vir;
        desc.phy         = ms.TAPS->phy_of(ms.TAPS->vir);
        desc.bytes       = (uint32_t) ms.c.k->in_bytes("dflash_taps");
        desc.tap_slots   = 9;
        desc.rows_stride = rows;
        desc.valid_rows  = row_cursor;
        desc.row0        = 0;
        desc.hidden      = H;
        dflash_bridge_stage_prefill_mixed(desc, row_cursor, seq_ids, row_begs, row_lens, n_req);
    }
}

void qwen35_moe_sgl::slot_decode_one(int slot, int64_t c, const ggml_bf16_t * xb,
                                     const float * xf, const int32_t * toks, const int32_t * p4, float * h_out) {
    kv_touch_slot_pages(slot, c, 1);
    static const bool slot_dec_tier = [] {
        const char * e = std::getenv("GGML_AXERA_SLOT_DEC_TIER");
        return !e || std::atoi(e) != 0;
    }();
    call * dc = &dec;
    const std::array<int, 4> * ds = &dec_state;
    const int need_pages = (int) ((c + PG) / PG);
    if (slot_dec_tier && !dec_more.empty()) {
        int32_t max_phys = -1;
        const auto & sp = slot_pages[(size_t) slot];
        const int lim = std::min<int>(need_pages, (int) sp.size());
        for (int i = 0; i < lim; ++i) {
            if (sp[(size_t) i] > max_phys) {
                max_phys = sp[(size_t) i];
            }
        }
        for (auto & d : dec_more) {
            if (d.pages >= need_pages && max_phys < d.pages) {
                dc = &d.c;
                ds = &d.state;
                break;
            }
        }
    }
    for (int k = 0; k < 4; ++k) {
        if ((*ds)[k] >= 0) {
            const size_t bytes = logical(STATE_BANK[k]);
            dc->in[(*ds)[k]]   = axera_io(SLOT_ST[k].get(), (char *) SLOT_ST[k]->vir + (size_t) slot * bytes, bytes);
        }
    }
    dec_state_dirty = true;
    if (toks) {
        embed_row(toks[0], (ggml_bf16_t *) DX->vir);
    } else if (xb) {
        memcpy(DX->vir, xb, (size_t) H * sizeof(ggml_bf16_t));
    } else {
        ggml_fp32_to_bf16_row(xf, (ggml_bf16_t *) DX->vir, H);
    }
    DX->flush(DX->vir, (size_t) H * sizeof(ggml_bf16_t));
    for (int a = 0; a < AX && a < 4; ++a) {
        ((int32_t *) DPOS->vir)[a] = p4[a];
    }
    DPOS->flush();
    sync_indices_for_slot(slot, need_pages);
    prefill_pages = &slot_pages[(size_t) slot];
    paging(c, c);
    prefill_pages = nullptr;
    META->flush(META->vir, META_VALID);
    {
        axera_timer tl("layers (decode slot)");
        dc->k->run(dc->in, dc->out, "decode (slot)");
    }
    slot_cell[slot]   = c + 1;
    slot_last_t[slot] = p4[0];
    if (h_out) {
        DOUT->invalidate(DOUT->vir, (size_t) H * sizeof(ggml_bf16_t));
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) DOUT->vir, h_out, H);
    }
}

void qwen35_moe_sgl::batch_decode_chunk(int n, const int * slots, const int64_t * cells,
                                        const ggml_bf16_t * xb, const float * xf, size_t xf_nb1, const int32_t * toks,
                                        const int32_t * p4, float * h_out, bool write_h) {
    auto * bx = (ggml_bf16_t *) BX->vir;
    auto fill_row = [&](int64_t r) {
        if (toks) {
            embed_row(toks[r], bx + (size_t) r * H);
        } else if (xb) {
            memcpy(bx + (size_t) r * H, xb + (size_t) r * H, (size_t) H * sizeof(ggml_bf16_t));
        } else {
            ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) r * xf_nb1),
                                   bx + (size_t) r * H, H);
        }
    };
    if (n >= 2) {
        axera_host_pool().run(n, fill_row);
    } else if (n == 1) {
        fill_row(0);
    }
    if (n < bdec_rows) {
        memset(bx + (size_t) n * H, 0, (size_t) (bdec_rows - n) * H * sizeof(ggml_bf16_t));
    }
    BX->flush(BX->vir, (size_t) bdec_rows * H * sizeof(ggml_bf16_t));

    auto * bp = (int32_t *) BPOS->vir;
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
    int32_t cur_ptr = 0;
    const int max_bdec_idx = (int) (BINDICES->size / sizeof(int32_t));
    bip[0] = 0;
    for (int r = 0; r < bdec_rows; ++r) {
        if (r < n) {
            const auto &  sp    = slot_pages[(size_t) slots[r]];
            const int64_t c     = cells[r];
            const int64_t pages = (c + PG - 1) / PG;
            bsl[r]              = slots[r];
            if (pages > (int64_t) sp.size() || cur_ptr + pages > max_bdec_idx) {
                GGML_ABORT("axera qwen35_moe_sgl: batch_decode BINDICES overflow (slot=%d pages=%lld sp=%zu cursor=%d max=%d)\n",
                           slots[r], (long long) pages, sp.size(), cur_ptr, max_bdec_idx);
            }
            for (int64_t p = 0; p < pages; ++p) {
                bid[cur_ptr++] = sp[(size_t) p];
            }
            bip[r + 1]      = cur_ptr;
            bvl[r]          = (int32_t) c;
            bcl[r * 2 + 0]  = sp[(size_t) (c / PG)];
            bcl[r * 2 + 1]  = (int32_t) (c % PG);
            kv_touch_slot_pages(slots[r], c, 1);
        } else {
            bsl[r]         = 0;
            bip[r + 1]     = cur_ptr;
            bvl[r]         = 0;
            bcl[r * 2 + 0] = kv_scratch_page;
            bcl[r * 2 + 1] = r % PG;
        }
    }
    BSLOTS->flush(BSLOTS->vir, (size_t) bdec_rows * sizeof(int32_t));
    BINDPTR->flush(BINDPTR->vir, (size_t) (bdec_rows + 1) * sizeof(int32_t));
    if (cur_ptr < max_bdec_idx) {
        memset(bid + cur_ptr, 0, (size_t) (max_bdec_idx - cur_ptr) * sizeof(int32_t));
    }
    BINDICES->flush();
    BVLEN->flush(BVLEN->vir, (size_t) bdec_rows * sizeof(int32_t));
    BCLOC->flush(BCLOC->vir, (size_t) bdec_rows * 2 * sizeof(int32_t));

    {
        axera_timer td("batch decode (40L)");
        bdec.k->run(bdec.in, bdec.out, "batch decode");
    }
    for (int r = 0; r < n; ++r) {
        slot_cell[slots[r]]   = cells[r] + 1;
        slot_last_t[slots[r]] = p4[(size_t) r * 4];
    }
    if (write_h) {
        (*bdec_out)->invalidate((*bdec_out)->vir, (size_t) n * H * sizeof(ggml_bf16_t));
        const auto * out_bf16 = (const ggml_bf16_t *) (*bdec_out)->vir;
        for (int r = 0; r < n; ++r) {
            ggml_bf16_to_fp32_row(out_bf16 + (size_t) r * H, h_out + (size_t) r * H, H);
        }
    }
}

void qwen35_moe_sgl::ensure_slot_ver(int slot) {
    auto & sv = slot_ver[(size_t) slot];
    if (sv.delta[0][0]) {
        return;
    }
    const bool          s1    = ver1.c.k != nullptr;
    const char * const  DN[3] = { s1 ? "du0" : "du", s1 ? "dk0" : "dk", s1 ? "dg0" : "dg" };
    const char * const  SN[3] = { s1 ? "cqsnap0" : "cqsnap", s1 ? "cksnap0" : "cksnap", s1 ? "cvsnap0" : "cvsnap" };
    auto zero_sv = [](axera_cmm & c) {
        if (c) {
            memset(c->vir, 0, c->size);
            c->flush();
        }
    };
    for (int s = 0; s < 2; ++s) {
        for (int k = 0; k < 3; ++k) {
            sv.delta[s][k] = axera_cmm_alloc(ver.k->in_bytes(DN[k]));
            zero_sv(sv.delta[s][k]);
        }
    }
    for (int k = 0; k < 3; ++k) {
        sv.snap[k] = axera_cmm_alloc(ver.k->in_bytes(SN[k]));
        zero_sv(sv.snap[k]);
    }
    if (ver_has_taps && (ver.k->find_input("dflash_taps0") >= 0 || (!ver1.is_dyn && ver.k->find_input("dflash_taps") >= 0))) {
        sv.vtaps = axera_cmm_alloc(ver.k->in_bytes(s1 ? "dflash_taps0" : "dflash_taps"));
        zero_sv(sv.vtaps);
    }
}

void qwen35_moe_sgl::ensure_slot_ver16(int slot) {
    auto & sv = slot_ver[(size_t) slot];
    if (sv.delta16[0][0] || !ver1_16.c.k) {
        return;
    }
    const kernel & vk = *ver1_16.c.k;
    static const char * const DN[3] = { "du0", "dk0", "dg0" };
    static const char * const SN[3] = { "cqsnap0", "cksnap0", "cvsnap0" };
    auto zero_sv = [](axera_cmm & c) {
        if (c) {
            memset(c->vir, 0, c->size);
            c->flush();
        }
    };
    for (int s = 0; s < 2; ++s) {
        for (int k = 0; k < 3; ++k) {
            sv.delta16[s][k] = axera_cmm_alloc(vk.in_bytes(DN[k]));
            zero_sv(sv.delta16[s][k]);
        }
    }
    for (int k = 0; k < 3; ++k) {
        sv.snap16[k] = axera_cmm_alloc(vk.in_bytes(SN[k]));
        zero_sv(sv.snap16[k]);
    }
    if (ver_has_taps && vk.find_input("dflash_taps0") >= 0) {
        sv.vtaps16 = axera_cmm_alloc(vk.in_bytes("dflash_taps0"));
        zero_sv(sv.vtaps16);
    }
}

void qwen35_moe_sgl::prepare_ver_tap_slots(int & tap_slots_total, int & embed_slot) {
    tap_slots_total = 0;
    embed_slot      = -1;
    if (!ver_has_taps || !VTAP_SLOT) {
        return;
    }
    const char * tap_name = ver.k->find_input("dflash_taps0") >= 0 ? "dflash_taps0" : "dflash_taps";
    const int    max_taps = (int) (ver.k->in_bytes(tap_name) / ((size_t) ver_rows * H * sizeof(ggml_bf16_t))) - 1;
    tap_slots_total    = max_taps + 1;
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

bool qwen35_moe_sgl::bind_mtp_verify_io(const kernel & vk, const kernel & ak) {
    ver_mtp.ver   = {};
    ver_mtp.ver.k = &vk;
    for (const auto & d : vk.desc->in) {
        const std::string & n  = d.name;
        const int           st = state_kind(n);
        if (st >= 0) {
            ver_mtp.ver.in.push_back(axera_io(SLOT_ST[st].get(), SLOT_ST[st]->vir, d.bytes));
            continue;
        }
        if (kv_split && n.rfind("b3_kv", 0) == 0) {
            ver_mtp.ver.in.push_back(kv_io(std::stoi(n.substr(5)), d.bytes));
            continue;
        }
        if (n == "du" || n == "dk" || n == "dg" || n == "pu" || n == "pk" || n == "pg" ||
            n == "cqsnap" || n == "cksnap" || n == "cvsnap") {
            ver_mtp.ver.in.push_back(axera_io(SLOT_ST[0].get(), SLOT_ST[0]->vir, d.bytes));
            continue;
        }
        const axera_cmm * b = n == "x" ? &ver_mtp.X : n == "positions" ? &ver_mtp.POSN :
                              n == "position_ids" ? &ver_mtp.PIDS : n == "indptr" ? &ver_mtp.INDPTR :
                              n == "indices" ? &INDICES : n == "cache_location" ? &ver_mtp.LOC :
                              n == "ntok" ? &ver_mtp.NT : n == "nprev" ? &VNPREV : nullptr;
        if (b) {
            ver_mtp.ver.in.push_back(axera_io(*b, d.bytes));
        } else if (banks.count(n) && bank_n.at(n) == d.bytes) {
            ver_mtp.ver.in.push_back(axera_io(B(n), d.bytes));
        } else {
            GGML_LOG_WARN("axera qwen35_moe_sgl: decode.verify.mtp unexpected input %s, falling back\n", n.c_str());
            ver_mtp.ver = {};
            return false;
        }
    }
    for (const auto & d : vk.desc->out) {
        GGML_ASSERT(d.name == "output");
        ver_mtp.ver.out.push_back(axera_io(ver_mtp.OUT, d.bytes));
    }
    ver_mtp.app   = {};
    ver_mtp.app.k = &ak;
    for (const auto & d : ak.desc->in) {
        const std::string & n = d.name;
        if (n == "state_in" || n == "pu" || n == "pk" || n == "pg") {
            ver_mtp.app.in.push_back(axera_io(SLOT_ST[0].get(), SLOT_ST[0]->vir, d.bytes));
        } else if (n == "nprev") {
            ver_mtp.app.in.push_back(axera_io(VNPREV, d.bytes));
        } else {
            GGML_ABORT("axera qwen35_moe_sgl: gdn.apply.mtp unexpected input %s\n", n.c_str());
        }
    }
    for (const auto & d : ak.desc->out) {
        GGML_ASSERT(d.name == "state_out");
        ver_mtp.app.out.push_back(axera_io(SLOT_ST[0].get(), SLOT_ST[0]->vir, d.bytes));
    }
    return true;
}

bool qwen35_moe_sgl::ensure_mtp_verify() {
    if (ver_mtp.tried) {
        return ver_mtp.ver.k != nullptr && ver_mtp.app.k != nullptr;
    }
    ver_mtp.tried = true;
    if (!man.has("decode.verify.mtp") || !man.has("gdn.apply.mtp") || !SLOT_ST[0] || !VNPREV || !INDICES) {
        return false;
    }
    const kernel & vk   = man.get("decode.verify.mtp");
    const kernel & ak   = man.get("gdn.apply.mtp");
    const int      rows = (int) (vk.in_bytes("x") / ((size_t) H * sizeof(ggml_bf16_t)));
    if (rows < 2 || rows > 4 ||
        vk.in_bytes(STATE_BANK[0]) != logical(STATE_BANK[0]) ||
        ak.in_bytes("state_in") != logical(STATE_BANK[0]) ||
        ak.out_bytes("state_out") != logical(STATE_BANK[0]) ||
        ak.in_bytes("pu") != vk.in_bytes("pu") ||
        ak.in_bytes("pk") != vk.in_bytes("pk") ||
        ak.in_bytes("pg") != vk.in_bytes("pg") ||
        ak.in_bytes("nprev") != sizeof(int32_t)) {
        GGML_LOG_WARN("axera qwen35_moe_sgl: decode.verify.mtp / gdn.apply.mtp IO mismatch, falling back\n");
        return false;
    }
    ver_mtp.rows   = rows;
    ver_mtp.X      = axera_cmm_alloc(vk.in_bytes("x"));
    ver_mtp.OUT    = axera_cmm_alloc(vk.out_bytes("output"));
    ver_mtp.POSN   = axera_cmm_alloc(vk.in_bytes("positions"));
    ver_mtp.PIDS   = axera_cmm_alloc(vk.in_bytes("position_ids"));
    ver_mtp.INDPTR = axera_cmm_alloc(vk.in_bytes("indptr"));
    ver_mtp.LOC    = axera_cmm_alloc(vk.in_bytes("cache_location"));
    ver_mtp.NT     = axera_cmm_alloc(vk.in_bytes("ntok"));
    axera_cmm * mtp_bufs[] = {
        &ver_mtp.X, &ver_mtp.OUT, &ver_mtp.POSN, &ver_mtp.PIDS, &ver_mtp.INDPTR, &ver_mtp.LOC, &ver_mtp.NT
    };
    for (axera_cmm * c : mtp_bufs) {
        zero_cmm_buf(*c);
    }
    if (!bind_mtp_verify_io(vk, ak)) {
        return false;
    }
    GGML_LOG_INFO("axera qwen35_moe_sgl: native T=%d MTP verify enabled (%s + %s)\n",
                  ver_mtp.rows, vk.desc->file.c_str(), ak.desc->file.c_str());
    return true;
}

void qwen35_moe_sgl::ensure_slot_ver_mtp(int slot) {
    auto & sv = slot_ver[(size_t) slot];
    if (sv.delta_mtp[0][0] || !ver_mtp.ver.k) {
        return;
    }
    const kernel &            vk    = *ver_mtp.ver.k;
    static const char * const DN[3] = { "du", "dk", "dg" };
    static const char * const SN[3] = { "cqsnap", "cksnap", "cvsnap" };
    for (int s = 0; s < 2; ++s) {
        for (int k = 0; k < 3; ++k) {
            sv.delta_mtp[s][k] = axera_cmm_alloc(vk.in_bytes(DN[k]));
            zero_cmm_buf(sv.delta_mtp[s][k]);
        }
    }
    for (int k = 0; k < 3; ++k) {
        sv.snap_mtp[k] = axera_cmm_alloc(vk.in_bytes(SN[k]));
        zero_cmm_buf(sv.snap_mtp[k]);
    }
}

void qwen35_moe_sgl::prepare_mtp_verify_inputs(int slot, int64_t c0, int n, int nprev, const ggml_bf16_t * xb,
                                               const float * xf, size_t xf_nb1, const int32_t * toks,
                                               const int32_t * p4) {
    const auto & sp   = slot_pages[(size_t) slot];
    const int    rows = ver_mtp.rows;
    const int    axes = (int) (ver_mtp.ver.k->in_bytes("position_ids") / ((size_t) rows * sizeof(int32_t)));
    kv_touch_slot_pages(slot, c0, n);

    auto * vx = (ggml_bf16_t *) ver_mtp.X->vir;
    for (int r = 0; r < n; ++r) {
        if (toks) {
            embed_row(toks[r], vx + (size_t) r * H);
        } else if (xb) {
            memcpy(vx + (size_t) r * H, xb + (size_t) r * H, (size_t) H * sizeof(ggml_bf16_t));
        } else {
            const float * src_f32 = (const float *) ((const char *) xf + (size_t) r * xf_nb1);
            ggml_fp32_to_bf16_row(src_f32, vx + (size_t) r * H, H);
        }
    }
    for (int r = n; r < rows; ++r) {
        memcpy(vx + (size_t) r * H, vx + (size_t) (n - 1) * H, (size_t) H * sizeof(ggml_bf16_t));
    }
    ver_mtp.X->flush();

    auto * pos = (int32_t *) ver_mtp.POSN->vir;
    auto * pid = (int32_t *) ver_mtp.PIDS->vir;
    auto * loc = (int32_t *) ver_mtp.LOC->vir;
    for (int r = 0; r < rows; ++r) {
        const int     rr = std::min(r, n - 1);
        const int64_t c  = c0 + rr;
        pos[r]           = (int32_t) c;
        for (int a = 0; a < axes; ++a) {
            pid[a * rows + r] = p4[(size_t) rr * 4 + std::min(a, 3)];
        }
        loc[2 * r]     = r < n ? sp[(size_t) (c / PG)] : kv_scratch_page;
        loc[2 * r + 1] = r < n ? (int32_t) (c % PG) : (r % PG);
    }
    const int64_t np = (c0 + n + PG - 1) / PG;
    sync_indices_for_slot(slot, (int) np);
    ((int32_t *) ver_mtp.INDPTR->vir)[0] = 0;
    ((int32_t *) ver_mtp.INDPTR->vir)[1] = (int32_t) np;
    *(int32_t *) ver_mtp.NT->vir         = n;
    *(int32_t *) VNPREV->vir             = nprev;
    const axera_cmm * meta_bufs[] = {
        &ver_mtp.POSN, &ver_mtp.PIDS, &ver_mtp.LOC, &ver_mtp.INDPTR, &ver_mtp.NT, &VNPREV
    };
    for (const axera_cmm * b : meta_bufs) {
        (*b)->flush();
    }
}

void qwen35_moe_sgl::slot_run_mtp_verify(int slot, int64_t c0, int n,
                                         const ggml_bf16_t * xb, const float * xf, size_t xf_nb1, const int32_t * toks,
                                         const int32_t * p4, float * h_out) {
    GGML_ASSERT(slot == 0 && ver_mtp.ver.k != nullptr && n >= 2 && n <= ver_mtp.rows);
    static const char * const DN[3] = { "du", "dk", "dg" };
    static const char * const PN[3] = { "pu", "pk", "pg" };
    static const char * const SN[3] = { "cqsnap", "cksnap", "cvsnap" };
    auto & sv = slot_ver[(size_t) slot];
    if (sv.ver_c0 >= 0 && !sv.ver_is_mtp) {
        slot_commit_verify(slot, c0);
    }
    ensure_slot_ver_mtp(slot);
    int       nprev = 0;
    const int pset  = sv.dset;
    if (sv.ver_c0 >= 0) {
        nprev = (int) (c0 - sv.ver_c0);
        GGML_ASSERT(nprev >= 1 && nprev <= sv.ver_n);
        slot_restore_conv(slot, nprev);
        sv.dset ^= 1;
    }
    prepare_mtp_verify_inputs(slot, c0, n, nprev, xb, xf, xf_nb1, toks, p4);

    const kernel & vk = *ver_mtp.ver.k;
    for (int k = 0; k < 3; ++k) {
        ver_mtp.ver.in[vk.input(DN[k])] = axera_io(sv.delta_mtp[sv.dset][k], vk.in_bytes(DN[k]));
        ver_mtp.ver.in[vk.input(PN[k])] = axera_io(sv.delta_mtp[pset][k], vk.in_bytes(PN[k]));
        ver_mtp.ver.in[vk.input(SN[k])] = axera_io(sv.snap_mtp[k], vk.in_bytes(SN[k]));
    }
    {
        axera_timer tv("layers (slot mtp verify)");
        vk.run(ver_mtp.ver.in, ver_mtp.ver.out, "slot mtp verify");
    }
    if (h_out) {
        ver_mtp.OUT->invalidate(ver_mtp.OUT->vir, (size_t) n * H * sizeof(ggml_bf16_t));
        for (int r = 0; r < n; ++r) {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) ver_mtp.OUT->vir + (size_t) r * H, h_out + (size_t) r * H, H);
        }
    }
    slot_cell[slot] = c0;
    sv.ver_c0       = c0;
    sv.ver_n        = n;
    sv.ver_stride   = ver_mtp.rows;
    sv.ver_pos0     = p4[0];
    sv.snap_contig  = false;
    sv.ver_is_mtp   = true;
}

void qwen35_moe_sgl::slot_run_unaligned_prefix(int slot, int64_t & c, int r0, int step, const ggml_bf16_t * batch_rows,
                                               const float * batch_f32, size_t batch_f32_nb1,
                                               const int32_t * batch_tokens, const int32_t * pb,
                                               const std::vector<int> & hfrow, float * hf) {
    if (step > 1 && !msteps.empty()) {
        int done = 0;
        while (done < step) {
            const int rem_s = step - done;
            mstep_t * ms    = &msteps.back();
            for (auto & cand : msteps) {
                if (cand.rows >= rem_s) {
                    ms = &cand;
                    break;
                }
            }
            const int take = std::min(rem_s, ms->rows);
            unaligned_chunk_buf.assign(1, { slot, c, r0 + done, take });
            mixed_step_chunk(*ms, unaligned_chunk_buf, batch_rows, batch_f32, batch_f32_nb1,
                             batch_tokens, pb, hfrow, hf);
            c    += take;
            done += take;
        }
        return;
    }
    std::vector<float> tmp((size_t) H);
    for (int k = 0; k < step; ++k) {
        const int           gr = r0 + k;
        const ggml_bf16_t * xb = batch_rows ? batch_rows + (size_t) gr * H : nullptr;
        const float *       xf = batch_f32
            ? (const float *) ((const char *) batch_f32 + (size_t) gr * batch_f32_nb1)
            : nullptr;
        const int32_t *     tk = batch_tokens ? batch_tokens + gr : nullptr;
        batch_decode_chunk(1, &slot, &c, xb, xf, batch_f32_nb1, tk, pb + (size_t) gr * 4, tmp.data(), true);
        for (size_t oi = 0; oi < hfrow.size(); ++oi) {
            if (hfrow[oi] == gr) {
                memcpy(hf + oi * H, tmp.data(), (size_t) H * sizeof(float));
            }
        }
        ++c;
    }
}

void qwen35_moe_sgl::slot_restore_conv(int slot, int acc) {
    axera_timer tconv("slot restore conv");
    auto &      sv      = slot_ver[(size_t) slot];
    const int   dstride = sv.ver_delta_stride > 0 ? sv.ver_delta_stride : sv.ver_stride;
    const bool  use4    = !sv.ver_is_mtp && sv.ver_packed && (dstride == 4) && (bool) PACKED_SNAP[0];
    const bool  use8p   = !sv.ver_is_mtp && sv.ver_packed && (dstride == 8) && (bool) PACKED8_SNAP[0];
    const bool  use16   = !sv.ver_is_mtp && (sv.ver_stride == 16) && (bool) sv.snap16[0];
    const int   sr      = sv.ver_is_mtp ? ver_mtp.rows : (use4 ? 4 : (use8p ? 8 : (use16 ? 16 : ver_rows)));
    auto *      sn      = sv.ver_is_mtp ? sv.snap_mtp : (use4 ? PACKED_SNAP : (use8p ? PACKED8_SNAP : (use16 ? sv.snap16 : sv.snap)));
    const int   ngdn  = 3 * NB;
    axera_host_pool().run(3, [&](int64_t k) {
        const size_t bytes = logical(STATE_BANK[k + 1]);
        char *       dst   = (char *) SLOT_ST[k + 1]->vir + (size_t) slot * bytes;
        if (sv.ver_is_mtp) {
            char * src = (char *) sn[k]->vir + (size_t) (acc - 1) * bytes;
            sn[k]->invalidate(src, bytes);
            memcpy(dst, src, bytes);
        } else if (sv.snap_contig) {
            const size_t lb        = bytes / (size_t) ngdn;
            const size_t row_b     = lb / 3;
            const size_t slot_off  = (use4 || use8p) ? ((size_t) slot * (size_t) ngdn * (size_t) (sr + 2) * row_b) : 0;
            for (int l = 0; l < ngdn; ++l) {
                char * src = (char *) sn[k]->vir + slot_off + ((size_t) l * (sr + 2) + (acc - 1)) * row_b;
                sn[k]->invalidate(src, lb);
                memcpy(dst + (size_t) l * lb, src, lb);
            }
        } else if (ver_snap_layer_major) {
            const size_t lb = bytes / (size_t) ngdn;
            for (int l = 0; l < ngdn; ++l) {
                char * src = (char *) sn[k]->vir + ((size_t) l * sr + (acc - 1)) * lb;
                sn[k]->invalidate(src, lb);
                memcpy(dst + (size_t) l * lb, src, lb);
            }
        } else {
            char * src = (char *) sn[k]->vir + (size_t) (acc - 1) * bytes;
            sn[k]->invalidate(src, bytes);
            memcpy(dst, src, bytes);
        }
        SLOT_ST[k + 1]->flush(dst, bytes);
    });
}

void qwen35_moe_sgl::slot_commit_verify(int slot, int64_t target_cell) {
    auto & sv = slot_ver[(size_t) slot];
    if (sv.ver_c0 < 0) {
        return;
    }
    const int  acc     = (int) (target_cell - sv.ver_c0);
    const int  dstride = sv.ver_delta_stride > 0 ? sv.ver_delta_stride : sv.ver_stride;
    const bool use4    = !sv.ver_is_mtp && sv.ver_packed && (dstride == 4) && (app4.k != nullptr) && (bool) PACKED_DELTA_U;
    const bool use8p   = !sv.ver_is_mtp && sv.ver_packed && (dstride == 8) && (bool) PACKED8_DELTA_U;
    const bool use16   = !sv.ver_is_mtp && (sv.ver_stride == 16) && (app16.k != nullptr) && (bool) sv.delta16[0][0];
    call &     ac    = sv.ver_is_mtp ? ver_mtp.app : (use4 ? app4 : (use16 ? app16 : app));
    auto *     dl    = sv.ver_is_mtp ? sv.delta_mtp[sv.dset] : (use16 ? sv.delta16[sv.dset] : sv.delta[sv.dset]);
    if (acc < 1 || acc > sv.ver_n || ac.k == nullptr) {
        GGML_LOG_ERROR("axera qwen35_moe_sgl: invalid verify commit slot=%d target=%lld ver_c0=%lld ver_n=%d stride=%d\n",
                       slot, (long long) target_cell, (long long) sv.ver_c0, sv.ver_n, sv.ver_stride);
        clear_slot_ver(sv);
        return;
    }
    const size_t st0_b = logical(STATE_BANK[0]);
    char *       st0_p = (char *) SLOT_ST[0]->vir + (size_t) slot * st0_b;
    ac.in[ac.k->input("state_in")]    = axera_io(SLOT_ST[0].get(), st0_p, st0_b);
    ac.out[ac.k->output("state_out")] = axera_io(SLOT_ST[0].get(), st0_p, st0_b);
    if (use4 || use8p) {
        axera_cmm &  pdu      = use4 ? PACKED_DELTA_U : PACKED8_DELTA_U;
        axera_cmm &  pdk      = use4 ? PACKED_DELTA_K : PACKED8_DELTA_K;
        axera_cmm &  pdg      = use4 ? PACKED_DELTA_G : PACKED8_DELTA_G;
        const size_t bank_idx = (size_t) (2 * slot + sv.dset);
        const size_t pu_b     = ac.k->in_bytes("pu");
        const size_t pk_b     = ac.k->in_bytes("pk");
        const size_t pg_b     = ac.k->in_bytes("pg");
        ac.in[ac.k->input("pu")] = axera_io(pdu.get(), (char *) pdu->vir + bank_idx * pu_b, pu_b);
        ac.in[ac.k->input("pk")] = axera_io(pdk.get(), (char *) pdk->vir + bank_idx * pk_b, pk_b);
        ac.in[ac.k->input("pg")] = axera_io(pdg.get(), (char *) pdg->vir + bank_idx * pg_b, pg_b);
    } else {
        ac.in[ac.k->input("pu")] = axera_io(dl[0], ac.k->in_bytes("pu"));
        ac.in[ac.k->input("pk")] = axera_io(dl[1], ac.k->in_bytes("pk"));
        ac.in[ac.k->input("pg")] = axera_io(dl[2], ac.k->in_bytes("pg"));
    }
    *(int32_t *) VNPREV->vir = acc;
    VNPREV->flush();
    {
        const char * lbl = sv.ver_is_mtp ? "slot gdn apply mtp"
                         : use4          ? "slot gdn apply t4"
                         : use16         ? "slot gdn apply t16"
                                         : "slot gdn apply";
        axera_timer ta(lbl);
        ac.k->run(ac.in, ac.out, lbl);
    }
    slot_restore_conv(slot, acc);
    if (sv.ver_pos0 >= 0) {
        slot_last_t[slot] = sv.ver_pos0 + acc - 1;
    }
    clear_slot_ver(sv);
    slot_cell[slot] = target_cell;
}

void qwen35_moe_sgl::slot_run_verify(int slot, int64_t c0, int n,
                                     const ggml_bf16_t * xb, const float * xf, size_t xf_nb1, const int32_t * toks,
                                     const int32_t * p4, float * h_out, bool write_h) {
    auto & sv = slot_ver[(size_t) slot];
    static const char * DN[3] = { "du", "dk", "dg" };
    static const char * PN[3] = { "pu", "pk", "pg" };
    static const char * SN[3] = { "cqsnap", "cksnap", "cvsnap" };
    if (sv.ver_c0 >= 0 && (sv.ver_is_mtp || sv.ver_packed || sv.ver_stride != ver_rows)) {
        slot_commit_verify(slot, c0);
    }
    ensure_slot_ver(slot);
    int nprev = 0;
    const int pset = sv.dset;
    if (sv.ver_c0 >= 0) {
        nprev = (int) (c0 - sv.ver_c0);
        GGML_ASSERT(nprev >= 1 && nprev <= sv.ver_n);
        slot_restore_conv(slot, nprev);
        sv.dset ^= 1;
    }
    const auto & sp = slot_pages[(size_t) slot];
    kv_touch_slot_pages(slot, c0, n);

    auto * vx = (ggml_bf16_t *) VX->vir;
    for (int r = 0; r < n; ++r) {
        if (toks) {
            embed_row(toks[r], vx + (size_t) r * H);
        } else if (xb) {
            memcpy(vx + (size_t) r * H, xb + (size_t) r * H, (size_t) H * sizeof(ggml_bf16_t));
        } else {
            ggml_fp32_to_bf16_row((const float *) ((const char *) xf + (size_t) r * xf_nb1), vx + (size_t) r * H, H);
        }
    }
    for (int r = n; r < ver_rows; ++r) {
        memcpy(vx + (size_t) r * H, vx + (size_t) (n - 1) * H, (size_t) H * sizeof(ggml_bf16_t));
    }
    VX->flush();

    auto *    pos  = ver_has_posn ? (int32_t *) VPOSN->vir : nullptr;
    auto *    pid  = (int32_t *) VPIDS->vir;
    auto *    loc  = (int32_t *) VLOC->vir;
    const int rows = ver_rows;
    const int axes = (int) (ver.k->in_bytes("position_ids") / ((size_t) rows * sizeof(int32_t)));
    for (int r = 0; r < rows; ++r) {
        const int     rr = std::min(r, n - 1);
        const int64_t c  = c0 + rr;
        if (pos) {
            pos[r] = (int32_t) c;
        }
        for (int a = 0; a < axes; ++a) {
            pid[a * rows + r] = p4[(size_t) rr * 4 + std::min(a, 3)];
        }
        if (r < n) {
            loc[2 * r]     = sp[(size_t) (c / PG)];
            loc[2 * r + 1] = (int32_t) (c % PG);
        } else {
            loc[2 * r]     = kv_scratch_page;
            loc[2 * r + 1] = r % PG;
        }
    }
    const int64_t np = ver_has_valid_kv ? ((c0 + PG - 1) / PG) : ((c0 + n + PG - 1) / PG);
    sync_indices_for_slot(slot, (int) np);
    ((int32_t *) VINDPTR->vir)[0] = 0;
    ((int32_t *) VINDPTR->vir)[1] = (int32_t) np;
    if (ver_has_ntok) {
        *(int32_t *) VNT->vir = n;
        VNT->flush();
    }
    if (ver_has_valid_kv) {
        *(int32_t *) VVALID_KV->vir = (int32_t) c0;
        VVALID_KV->flush();
    }
    if (ver_has_posn) {
        VPOSN->flush();
    }
    for (const axera_cmm * b : { &VPIDS, &VLOC, &VINDPTR }) {
        (*b)->flush();
    }

    int ver_tap_slots_total = 0;
    int ver_embed_slot      = -1;
    prepare_ver_tap_slots(ver_tap_slots_total, ver_embed_slot);
    if (ver_has_taps && sv.vtaps) {
        ver.in[ver.k->input("dflash_taps")] = axera_io(sv.vtaps, ver.k->in_bytes("dflash_taps"));
    }

    for (int k = 0; k < 4; ++k) {
        const size_t bytes = logical(STATE_BANK[k]);
        ver.in[ver.k->input(STATE_BANK[k])] =
            axera_io(SLOT_ST[k].get(), (char *) SLOT_ST[k]->vir + (size_t) slot * bytes, bytes);
    }
    for (int k = 0; k < 3; ++k) {
        ver.in[ver.k->input(DN[k])] = axera_io(sv.delta[sv.dset][k], ver.k->in_bytes(DN[k]));
        ver.in[ver.k->input(PN[k])] = axera_io(sv.delta[pset][k], ver.k->in_bytes(PN[k]));
        ver.in[ver.k->input(SN[k])] = axera_io(sv.snap[k], ver.k->in_bytes(SN[k]));
    }
    *(int32_t *) VNPREV->vir = nprev;
    VNPREV->flush();
    ver.out[ver.k->output("output")] = axera_io(VOUT, ver.k->out_bytes("output"));
    {
        axera_timer tv("layers (slot verify)");
        ver.k->run(ver.in, ver.out, "slot verify");
    }
    if (write_h) {
        VOUT->invalidate(VOUT->vir, (size_t) n * H * sizeof(ggml_bf16_t));
        for (int r = 0; r < n; ++r) {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) VOUT->vir + (size_t) r * H, h_out + (size_t) r * H, H);
        }
    }
    if (dflash_zero_copy && !dflash_zc_layers.empty() && sv.vtaps) {
        if (ver_embed_slot >= 0) {
            ggml_bf16_t * dst_slot = (ggml_bf16_t *) sv.vtaps->vir + (size_t) ver_embed_slot * (size_t) rows * H;
            memcpy(dst_slot, vx, (size_t) n * H * sizeof(ggml_bf16_t));
            sv.vtaps->flush(dst_slot, (size_t) n * H * sizeof(ggml_bf16_t));
        }
        dflash_tap_cmm desc{};
        desc.cmm_ctx     = sv.vtaps.get();
        desc.vir         = sv.vtaps->vir;
        desc.phy         = sv.vtaps->phy_of(sv.vtaps->vir);
        desc.bytes       = (uint32_t) sv.vtaps->size;
        desc.tap_slots   = ver_tap_slots_total;
        desc.rows_stride = rows;
        desc.valid_rows  = n;
        desc.row0        = 0;
        desc.hidden      = H;
        dflash_bridge_publish_vtaps(desc, slot);
    }
    slot_cell[slot] = c0;
    sv.ver_c0       = c0;
    sv.ver_n        = n;
    sv.ver_stride   = ver_rows;
    sv.ver_pos0     = p4[0];
    sv.snap_contig  = false;
    sv.ver_is_mtp   = false;
}

void qwen35_moe_sgl::slot_run_verify_group(ver_group_t & vg, int n_active, const int * slots, const int64_t * c0s, const int * ns,
                                           const ggml_bf16_t * const * xbs,
                                           const float * const * xfs, size_t xf_nb1, const int32_t * const * toks,
                                           const int32_t * const * p4s, float * const * h_outs,
                                           bool write_h, ggml_bf16_t * bf16_dst) {
    const int  S     = vg.S;
    const int  rows  = vg.slot_rows > 0 ? vg.slot_rows : ver_rows;
    const bool use16 = (rows == 16);
    const int  tot   = S * rows;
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
        if (use16) {
            ensure_slot_ver16(slot);
        }
        auto & sv = slot_ver[(size_t) slot];
        const int next_dstride = vg.is_packed ? vg.packed_delta_stride : rows;
        if (sv.ver_c0 >= 0 && (sv.ver_stride != rows || sv.ver_delta_stride != next_dstride ||
                               sv.ver_packed != vg.is_packed || sv.ver_is_mtp)) {
            slot_commit_verify(slot, c0);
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
        kv_touch_slot_pages(slot, c0, n);
        const int np = (int) ((c0 + PG - 1) / PG);
        if (np > (int) sp.size() || page_cursor + np > max_bidx) {
            GGML_ABORT("axera qwen35_moe_sgl: verify_group BINDICES overflow (slot=%d np=%d sp=%zu cursor=%d max=%d)\n",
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
            auto * d_new  = use16 ? sv.delta16[sv.dset] : sv.delta[sv.dset];
            auto * d_prev = use16 ? sv.delta16[pset]    : sv.delta[pset];
            auto * sn     = use16 ? sv.snap16           : sv.snap;
            auto & vt     = use16 ? sv.vtaps16          : sv.vtaps;
            for (int k = 0; k < 3; ++k) {
                vg.c.in[vg.in_d[s][k]] = axera_io(d_new[k], vg.b_d[s][k]);
                vg.c.in[vg.in_p[s][k]] = axera_io(d_prev[k], vg.b_p[s][k]);
                vg.c.in[vg.in_s[s][k]] = axera_io(sn[k], vg.b_s[s][k]);
            }
            if (ver_has_taps && vt && vg.in_taps[s] >= 0) {
                vg.c.in[vg.in_taps[s]] = axera_io(vt, vg.b_taps[s]);
            }
        }
    }
    auto fill_vx_slot = [&](int64_t s) {
        const int     n    = ns[s];
        ggml_bf16_t * vx_s = vx + (size_t) (s * rows) * H;
        for (int r = 0; r < n; ++r) {
            if (toks[s]) {
                embed_row(toks[s][r], vx_s + (size_t) r * H);
            } else if (xbs[s]) {
                memcpy(vx_s + (size_t) r * H, xbs[s] + (size_t) r * H, (size_t) H * sizeof(ggml_bf16_t));
            } else {
                ggml_fp32_to_bf16_row((const float *) ((const char *) xfs[s] + (size_t) r * xf_nb1), vx_s + (size_t) r * H, H);
            }
        }
        // Duplicate the last live token row into padded slots (e.g. MTP n=4 in 1x8) and route their
        // KV writes to distinct offsets in kv_scratch_page so live cell (c0 + n - 1) is never overwritten
        // and no all-zero rows or duplicate scatter addresses enter the NPU kernel.
        for (int r = n; r < rows; ++r) {
            memcpy(vx_s + (size_t) r * H, vx_s + (size_t) (n - 1) * H, (size_t) H * sizeof(ggml_bf16_t));
        }
    };
    if (n_active >= 2) {
        axera_host_pool().run(n_active, fill_vx_slot);
    } else if (n_active == 1) {
        fill_vx_slot(0);
    }
    if (n_active < S) {
        int pad_slot = bdec_max_slots - 1;
        for (int p = bdec_max_slots - 1; p >= 0; --p) {
            if (slot_cell[p] < 0) {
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
                if (ver_has_taps && psv.vtaps && vg.in_taps[s] >= 0) {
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
    if (vg.has_vtok) {
        *(int32_t *) vg.VTOK->vir = n_active * rows;
        vg.VTOK->flush();
    }
    int tap_slots_total = 0;
    int embed_slot      = -1;
    prepare_ver_tap_slots(tap_slots_total, embed_slot);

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

    vg.X->flush(vg.X->vir, (size_t) tot * H * sizeof(ggml_bf16_t));
    for (const axera_cmm * b : { &vg.PIDS, &vg.SLOTS, &vg.NPREV, &vg.INDPTR, &vg.VLEN, &vg.LOC }) {
        (*b)->flush();
    }
    if (page_cursor > 0) {
        BINDICES->flush(BINDICES->vir, std::min<size_t>(BINDICES->size, std::max<size_t>(64, (size_t) page_cursor * sizeof(int32_t))));
    }
    {
        const char * lbl = (S == 16 && rows == 4) ? "layers (slot verify 16x4)"
                         : (S == 16)              ? "layers (slot verify 16x8)"
                         : (S == 8 && rows == 4)  ? "layers (slot verify 8x4)"
                         : (S == 8)               ? "layers (slot verify 8x8)"
                         : (S == 4)               ? "layers (slot verify 4x8)"
                         : (S == 2)               ? "layers (slot verify 2x8)"
                         : use16                  ? "layers (slot verify 1x16)"
                                                  : "layers (slot verify 1x8)";
        axera_timer  tv(lbl);
        if (vg.is_1blk) {
            const int    kv_in = vg.in_kv_1blk;
            const size_t kv_b  = vg.b_kv_1blk;
            for (int bi = 0; bi < NB; ++bi) {
                *(int32_t *) vg.BLK->vir = bi;
                vg.BLK->flush();
                vg.c.in[kv_in] = kv_io(bi, kv_b);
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
        } else if (!vg.is_packed) {
            auto & vt = use16 ? sv.vtaps16 : sv.vtaps;
            if (dflash_zero_copy && !dflash_zc_layers.empty() && vt) {
                if (embed_slot >= 0) {
                    ggml_bf16_t * dst_slot = (ggml_bf16_t *) vt->vir + (size_t) embed_slot * (size_t) rows * H;
                    memcpy(dst_slot, vx + (size_t) (s * rows) * H, (size_t) n * H * sizeof(ggml_bf16_t));
                    vt->flush(dst_slot, (size_t) n * H * sizeof(ggml_bf16_t));
                }
                dflash_tap_cmm desc{};
                desc.cmm_ctx     = vt.get();
                desc.vir         = vt->vir;
                desc.phy         = vt->phy_of(vt->vir);
                desc.bytes       = (uint32_t) vt->size;
                desc.tap_slots   = tap_slots_total;
                desc.rows_stride = rows;
                desc.valid_rows  = n;
                desc.row0        = 0;
                desc.hidden      = H;
                dflash_bridge_publish_vtaps(desc, slot);
            }
        }
        slot_cell[slot]     = c0;
        sv.ver_c0           = c0;
        sv.ver_n            = n;
        sv.ver_stride       = rows;
        sv.ver_delta_stride = vg.is_packed ? vg.packed_delta_stride : rows;
        sv.ver_pos0         = p4s[s][0];
        sv.snap_contig      = vg.snap_contig;
        sv.ver_is_mtp       = false;
        sv.ver_packed       = vg.is_packed;
    }
}

void qwen35_moe_sgl::prewarm(ggml_cgraph * g) {
    // the name map is the adapter's only per-graph one-time host cost; llama.cpp prebuilds the next decode graph at
    // the end of a prompt's call, so building its map there keeps it out of the first generated token
    names.of(g);
}

ggml_status qwen35_moe_sgl::compute(ggml_cgraph * g) {
    static const bool ct_on = getenv("LLAMA_GRAPH_PROF") != nullptr;
    const int64_t     ct_0  = ct_on ? ggml_time_us() : 0;
    const auto &  t       = names.of(g);
    const int64_t ct_names = ct_on ? ggml_time_us() : 0;
    if (names.find("mtp_h_input")) {  // a speculative draft context's MTP block
        return compute_mtp(g);
    }
    axera_timer   t_pre1("compute pre (early)");
    ggml_tensor * norm0   = names.find("attn_norm-0");
    ggml_tensor * logits  = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    if (!norm0 || !logits || !inp_pos) {
        GGML_LOG_ERROR("axera qwen35_35b_a3b: a graph of %d nodes that is not the whole model (-ngl 99)\n", g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    ggml_tensor * x0 = norm0;
    while (x0 && x0->op != GGML_OP_RMS_NORM) {
        x0 = x0->src[0];
    }
    GGML_ASSERT(x0 && x0->src[0]);
    ggml_tensor * xin = x0->src[0];
    const int H_ = (int) x0->ne[0], T = (int) x0->ne[1];
    t_pre1.stop();
    axera_timer t_pre2(T > 1 ? "compute pre (prompt)" : "compute pre (decode)");
    // the layer count and the graph's ROPE node are model constants: scan for them once, not on every decode token
    const ggml_tensor * w0 = t.at("blk.0.attn_norm.weight");
    if (bound != w0->data) {
        const ggml_tensor * rope_node = llm_rope_node(g);
        GGML_ASSERT(rope_node && "axera qwen35_35b_a3b: no ROPE node in the graph");
        init(t, rope_node, llm_layers(t), H_);
        bound = w0->data;
    }
    axera_timer temb("compute pre: embed");
    const ggml_tensor * inp_tokens = names.find("inp_tokens");
    // A multimodal batch also carries inp_tokens, but its xin is the image embedding, not a table gather. Only take
    // the NPU token-embedding path when xin really is the gather from that token tensor.
    const bool npu_emb = emb && inp_tokens && inp_tokens->type == GGML_TYPE_I32 && inp_tokens->ne[0] == T &&
                         xin->op == GGML_OP_GET_ROWS && xin->src[1] == inp_tokens;
    // One-row decode keeps the measured shortcut shared with Qwen3.6: a 4 KiB copy from the NPU table's host-visible
    // bf16 copy. An NPU gather dispatch costs about 0.32 ms/token here; this path costs about 0.016 ms. Longer
    // batches use the NPU gather. A table that does not match either gather is rejected in init(); this is not a
    // GET_ROWS or row-count fallback.
    const bool cpu_embed = npu_emb && T == 1;
    auto & xb1 = xb1_buf;
    bool direct_embed = false;
    if (!npu_emb || cpu_embed) {
        GGML_ASSERT(xin->type == GGML_TYPE_F32 && ggml_is_contiguous(xin));
        if (cpu_embed && emb) {  // the token's row of the NPU table's host-visible bf16 copy
            const int64_t id = ((const int32_t *) inp_tokens->data)[0];
            GGML_ASSERT(id >= 0 && id < tok_w->ne[1]);
            if ((int) xb1.size() < H) xb1.resize(H);
            embed_row(id, xb1.data());
            direct_embed = true;
        } else if (cpu_embed && xin->op == GGML_OP_GET_ROWS && xin->src[0] && xin->src[1] &&
            xin->src[0]->type == GGML_TYPE_F32 && xin->src[0]->ne[0] == H) {
            const ggml_tensor * w  = xin->src[0];
            const int64_t       id = ((const int32_t *) xin->src[1]->data)[0];
            GGML_ASSERT(id >= 0 && id < w->ne[1]);
            if ((int) xb1.size() < H) xb1.resize(H);
            ggml_fp32_to_bf16_row((const float *) ((const char *) w->data + id * w->nb[1]), xb1.data(), H);
            direct_embed = true;
        }
        if (!direct_embed && xin->op != GGML_OP_NONE) {
            int n0 = 0;
            while (n0 < g->n_nodes && g->nodes[n0] != x0) {
                ++n0;
            }
            cpu_compute(g, g->nodes, n0, "input (cpu)");
        }
        x0 = xin;
    }
    temb.stop();
    axera_timer tkv("compute pre: kv + cells");
    const int32_t * token_ids = npu_emb && !cpu_embed ? (const int32_t *) inp_tokens->data : nullptr;
    const ggml_tensor * k_idxs = names.find("attn_inp_k_idxs");
    const ggml_tensor * kqm    = names.find("attn_inp_kq_mask");
    GGML_ASSERT(k_idxs && k_idxs->type == GGML_TYPE_I64 && k_idxs->ne[0] == T && kqm);
    const bool    multi_slot = bdec.k != nullptr;
    const int64_t kv_stride  = axera_n_ctx_seq() > 0 ? (int64_t) axera_n_ctx_seq() : man.context;
    const kv_view kv(k_idxs, kqm, kv_stride, PG);
    if (!multi_slot) {
        axera_timer tchk("prompt: cell checks");
        if (!llm_one_sequence(kv, T, "qwen35_moe_sgl")) {
            return GGML_STATUS_FAILED;
        }
    }
    tkv.stop();
    axera_timer tpos("compute pre: positions");
    const int32_t *      pos = (const int32_t *) inp_pos->data;
    const bool           mr  = inp_pos->ne[0] == 4 * (int64_t) T;  // M-RoPE: [4][T], else [T]
    p4b.resize((size_t) T * 4);
    std::vector<int32_t> & pb = p4b;
    {
        axera_timer tpos("prompt: positions fill");
        for (int r = 0; r < T; ++r) {
            for (int s = 0; s < 4; ++s) {
                pb[(size_t) r * 4 + s] = mr ? pos[(size_t) s * T + r] : pos[r];
            }
        }
    }
    tpos.stop();
    axera_timer tout("compute pre: out rows");
    const int n_out = (int) logits->ne[1];
    GGML_ASSERT(n_out >= 0 && n_out <= T);  // a warmup or an image-only batch may request no output rows
    const ggml_tensor * out_ids = n_out > 0 && n_out < T ? names.find("out_ids") : nullptr;
    if (out_ids && (out_ids->type != GGML_TYPE_I32 || out_ids->ne[0] != n_out)) {
        out_ids = nullptr;
    }
    if (n_out > 0 && n_out < T && !out_ids) {
        for (int i = 0; i < g->n_nodes; i++) {
            const ggml_tensor * node = g->nodes[i];
            if (node->op == GGML_OP_GET_ROWS && node->src[1] && node->src[1]->type == GGML_TYPE_I32 &&
                node->src[1]->ne[0] == n_out && node->src[0]->ne[1] == T) {
                out_ids = node->src[1];
            }
        }
    }
    GGML_ASSERT(n_out == 0 || n_out == T || out_ids);
    orows.resize((size_t) n_out);
    std::vector<int> & out_rows = orows;
    for (int r = 0; r < n_out; ++r) {
        const int row = out_ids ? ((const int32_t *) out_ids->data)[r] : r;
        GGML_ASSERT(row >= 0 && row < T);
        out_rows[(size_t) r] = row;
    }
    hb.resize((size_t) n_out * H);
    std::vector<float> & h = hb;
    // h_nextn needs the final hidden of every row: a prompt asks for only its last logits row, so h cannot be its
    // source. Keep all T rows in hnext and copy the requested ones into h for the head.
    ggml_tensor * hn = names.find("h_nextn");
    const bool need_hn = hn && (hn->flags & GGML_TENSOR_FLAG_COMPUTE);
    auto & hrows = hrows_buf;
    if (need_hn) {
        hnext.resize((size_t) T * H);
        hrows.resize((size_t) T);
        for (int r = 0; r < T; ++r) {
            hrows[(size_t) r] = r;
        }
    }
    std::vector<float> &     hf    = need_hn ? hnext : h;
    const std::vector<int> & hfrow = need_hn ? hrows : out_rows;
    tout.stop();
    t_pre2.stop();
    const int64_t ct_pre = ct_on ? ggml_time_us() : 0;
    bool combined_dec = false;
    const char * fused_head_env = getenv("GGML_AXERA_FUSED_HEAD");
    const bool   npu_heads      = !fused_head_env || atoi(fused_head_env) != 0;
    if (n_out > 0) {
        if (verify_heads_w != logits->src[0]->data || verify_heads_npu != npu_heads) {
            if (npu_heads) {
                head.bind(man.get("lm_head"), logits->src[0]);
                if (man.has("lm_head.topk")) {
                    head.bind_topk(man.get("lm_head.topk"));
                }
                combined_bound = head.bind_combined(man.get("lm_head"), logits->src[0]);
                if (man.has("lm_head.verify")) {
                    head.bind_combined4(man.get("lm_head.verify"), logits->src[0]);
                }
                if (man.has("lm_head.verify.argmax")) {
                    head.bind_combined4(man.get("lm_head.verify.argmax"), logits->src[0]);
                }
                if (man.has("lm_head.verify16") && (axera_n_seq_max() > 1 || ver1_16.c.k != nullptr)) {
                    head.bind_combined4(man.get("lm_head.verify16"), logits->src[0]);
                }
                if (man.has("lm_head.verify16.argmax") && (axera_n_seq_max() > 1 || ver1_16.c.k != nullptr)) {
                    head.bind_combined4(man.get("lm_head.verify16.argmax"), logits->src[0]);
                }
                if (man.has("lm_head.verify32") && axera_n_seq_max() > 1) {
                    head.bind_combined4(man.get("lm_head.verify32"), logits->src[0]);
                }
                if (man.has("lm_head.verify32.argmax") && axera_n_seq_max() > 1) {
                    head.bind_combined4(man.get("lm_head.verify32.argmax"), logits->src[0]);
                }
                if (axera_n_seq_max() >= 5 && (ver8.c.k != nullptr || ver16x4.c.k != nullptr || ver16x8.c.k != nullptr)) {
                    if (man.has("lm_head.verify64")) {
                        head.bind_combined4(man.get("lm_head.verify64"), logits->src[0]);
                    }
                    if (man.has("lm_head.verify64.argmax")) {
                        head.bind_combined4(man.get("lm_head.verify64.argmax"), logits->src[0]);
                    }
                }
                if (axera_n_seq_max() > 8 && ver16x8.c.k != nullptr) {
                    if (man.has("lm_head.verify128")) {
                        head.bind_combined4(man.get("lm_head.verify128"), logits->src[0]);
                    }
                    if (man.has("lm_head.verify128.argmax")) {
                        head.bind_combined4(man.get("lm_head.verify128.argmax"), logits->src[0]);
                    }
                }
            } else {
                head.bind(man.get("lm_head.gemm"), logits->src[0]);
                combined_bound = false;
            }
            verify_heads_w   = logits->src[0]->data;
            verify_heads_npu = npu_heads;
        }
        combined_dec = combined_bound && head.combined_ready(g, names);
    }
    bool fused_dec = false;
    if (!combined_dec && npu_heads && T == 1 && n_out == 1) {
        if (!fh_loaded) {
            fh_loaded = true;
            const char * e = getenv("GGML_AXERA_FUSED_HEAD");
            if (!e || atoi(e) != 0) {
                const auto & fk = man.has("lm_head_fused") ? man.get("lm_head_fused") :
                    man.load_memory("lm_head_fused", std::vector<char>(
                        (const char *) FUSED_HEAD_AXMODEL, (const char *) FUSED_HEAD_AXMODEL + FUSED_HEAD_AXMODEL_SIZE));
                fh_ok = head.bind_fused(fk, logits->src[0]);
            }
        }
        fused_dec = fh_ok && head.fused_ready(g, names);
    }
    const int64_t ct_bind = ct_on ? ggml_time_us() : 0;
    axera_timer        tm_all(T > 1 ? "graph (prompt)" : "graph (decode)");
    const int64_t      c0 = kv.cell_of(0);
    const bool    direct_x = combined_dec && T == 1 && n_out == 1;
    float *       hd       = need_hn ? hnext.data() : ((fused_dec || direct_x) ? nullptr : h.data());
    // x == nullptr lets a page run use the batch's own source (NPU token embedding or f32 rows); a bf16 row that the
    // adapter already has (a reused embedding, or the one-row decode) passes it directly.
    auto &           one_x  = one_x_buf;
    const uint16_t * feed_x = nullptr;
    if (direct_embed) {
        feed_x = (const uint16_t *) xb1.data();
    } else if (!token_ids && T == 1) {
        if ((int) one_x.size() < H) one_x.resize(H);
        ggml_fp32_to_bf16_row((const float *) x0->data, one_x.data(), H);
        feed_x = (const uint16_t *) one_x.data();
    }
    const bool npu_decode = token_ids && T == 1 && c0 > 0 && seq->cell() == c0;
    if (npu_decode) {
        if (EMBW) {
            uint32_t one = (uint32_t) *token_ids;
            memcpy(EMBI->vir, &one, sizeof(one));
            EMBI->flush(EMBI->vir, sizeof(one));
            axera_timer te("token embedding (decode)");
            emb1.k->run(emb1.in, emb1.out, "token embedding (decode)");
        } else {
            GGML_ASSERT(*token_ids >= 0 && *token_ids < tok_w->ne[1]);
            embed_row(*token_ids, (ggml_bf16_t *) DX->vir);
            DX->flush(DX->vir, H * sizeof(ggml_bf16_t));
        }
    }
    batch_rows    = direct_embed ? (const ggml_bf16_t *) xb1.data() : nullptr;
    batch_tokens  = token_ids;
    batch_f32     = !token_ids && !direct_embed && !feed_x ? (const float *) x0->data : nullptr;
    batch_f32_nb1 = batch_f32 ? x0->nb[1] : 0;
    out_h         = hf.data();
    this->out_rows = &hfrow;
    decode_h      = hd;
    // Detect DFlash target layer feature extraction outputs (GGML_TENSOR_FLAG_OUTPUT on l_out-<il>)
    dflash_tap_out.assign(L, nullptr);
    dflash_embed_out = nullptr;
    dflash_tap_count = 0;
    dflash_zero_copy = false;
    dflash_zc_layers.clear();
    bool graph_wants_taps = false;
    if (!warmup_active() && dflash_bridge_zero_copy_taps()) {
        for (int i = 0; i < g->n_nodes; ++i) {
            ggml_tensor * node = g->nodes[i];
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 && node->type == GGML_TYPE_F32 && node->ne[0] == H &&
                (strncmp(node->name, "l_out-", 6) == 0 || strcmp(node->name, "model.input_embed") == 0)) {
                graph_wants_taps = true;
                break;
            }
        }
    }
    if (graph_wants_taps) {
        const auto lids = dflash_bridge_target_layer_ids();
        if (!lids.empty()) {
            dflash_zero_copy = true;
            dflash_zc_layers.reserve(lids.size());
            for (int32_t lid : lids) {
                dflash_zc_layers.push_back(lid == 0 ? -1 : (lid - 1));
            }
            dflash_tap_count = (int) dflash_zc_layers.size();
            if (!multi_slot) {
                dflash_bridge_begin_target_batch();
            }
        }
    }
    if (!dflash_zero_copy) {
        for (int i = 0; i < g->n_nodes; ++i) {
            ggml_tensor * node = g->nodes[i];
            if ((node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 || node->type != GGML_TYPE_F32 || node->ne[0] != H) {
                continue;
            }
            if (strncmp(node->name, "l_out-", 6) == 0) {
                const int il = atoi(node->name + 6);
                if (il >= 0 && il < L && dflash_tap_out[il] == nullptr) {
                    dflash_tap_out[il] = node;
                    ++dflash_tap_count;
                }
            } else if (strcmp(node->name, "model.input_embed") == 0) {
                dflash_embed_out = node;
                ++dflash_tap_count;
            }
        }
    }
    ver_direct_ok   = combined_dec && !need_hn && T > 1 && T == n_out && head.combined4_has(T);
    ver_skip_h      = false;
    ver_direct_used = false;
    last_seq_status = 0;
    if (multi_slot) {
        GGML_ASSERT(bdec.k && kv_stride % PG == 0);
        if (warmup_active()) {
            if (n_out > 0 && logits && logits->data) {
                memset(logits->data, 0, ggml_nbytes(logits));
                if (ggml_backend_buffer_is_axera(logits->buffer)) {
                    auto * lctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                    lctx->flush(logits->data, ggml_nbytes(logits));
                }
            }
            slot_reset_all_pages();
            state_dirty = true;
            return GGML_STATUS_SUCCESS;
        }
        const bool      unified_kv     = axera_n_seq_max() > 1 && kv_stride >= kv_cells;
        const int32_t * sids           = axera_ubatch_seq_ids(T);
        auto slot_of = [&](int t) -> int { return sids ? (int) sids[t] : (int) kv.stream_of(t); };
        multi_runs_buf.clear();
        auto & runs = multi_runs_buf;
        if (unified_kv) {
            const int32_t * sid_ptr = sids;
            if (!sid_ptr) {
                if ((int) unified_sids_buf.size() < T) {
                    unified_sids_buf.resize((size_t) T);
                }
                for (int t = 0; t < T; ++t) {
                    unified_sids_buf[(size_t) t] = (int32_t) kv.stream_of(t);
                }
                sid_ptr = unified_sids_buf.data();
            }
            for (int s = 0; s < bdec_max_slots; ++s) {
                auto & st    = unified_state_buf[(size_t) s];
                st.cell      = slot_cell[(size_t) s];
                st.last_t    = slot_last_t[(size_t) s];
                st.ver_c0    = slot_ver[(size_t) s].ver_c0;
                st.ver_n     = slot_ver[(size_t) s].ver_n;
                st.ver_pos0  = slot_ver[(size_t) s].ver_pos0;
            }
            if (!build_unified_slot_runs(T, bdec_max_slots, sid_ptr, pb.data(), unified_state_buf, unified_runs_buf)) {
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
        auto is_ver_run = [&](const slot_run & run) {
            return ver.k != nullptr && run.len >= 2 && run.len <= max_ver_rows &&
                   (run.len <= ver_rows || ver1_16.c.k != nullptr) && run.c0 > 0 && run_all_outputs(run);
        };
        auto slot_matches_c0 = [&](int slot, int64_t c0) {
            const auto & sv = slot_ver[(size_t) slot];
            return sv.ver_c0 >= 0 ? (c0 > sv.ver_c0 && c0 <= sv.ver_c0 + sv.ver_n) : (slot_cell[slot] == c0);
        };
        // Validate every run bounds, sequence continuity, and unified page budget BEFORE mutating any slot state.
        int free_pages = 0;
        for (int8_t owner : page_owner) {
            if (owner == -1) {
                ++free_pages;
            }
        }
        std::fill(slot_need_buf.begin(), slot_need_buf.end(), 0);
        std::fill(slot_reset_buf.begin(), slot_reset_buf.end(), 0);
        std::fill(slot_seen_buf.begin(), slot_seen_buf.end(), 0);
        auto & slot_seen       = slot_seen_buf;
        auto & slot_need_pages = slot_need_buf;
        auto & slot_reset_flag = slot_reset_buf;
        int    sum_run_pages   = 0;
        for (const auto & run : runs) {
            if (run.slot < 0 || run.slot >= bdec_max_slots || run.c0 < 0 ||
                (run.c0 + run.len + PG - 1) / PG > kv_pool_pages) {
                GGML_LOG_ERROR("axera qwen35_moe_sgl: out-of-bounds slot=%d c0=%lld len=%d (kv_pool_pages=%d)\n",
                               run.slot, (long long) run.c0, run.len, kv_pool_pages);
                return GGML_STATUS_FAILED;
            }
            if (slot_seen[(size_t) run.slot]) {
                GGML_LOG_ERROR("axera qwen35_moe_sgl: duplicate slot=%d in same ubatch (c0=%lld len=%d)\n",
                               run.slot, (long long) run.c0, run.len);
                return GGML_STATUS_FAILED;
            }
            slot_seen[(size_t) run.slot] = 1;
            if (run.c0 > 0 && !slot_matches_c0(run.slot, run.c0)) {
                last_seq_status = (int) SEQ_MISS;
                return GGML_STATUS_FAILED;
            }
            if (run.c0 == 0) {
                slot_reset_flag[(size_t) run.slot] = 1;
            }
            const int need = (int) ((run.c0 + run.len + PG - 1) / PG);
            if (need > slot_need_pages[(size_t) run.slot]) {
                slot_need_pages[(size_t) run.slot] = need;
            }
            sum_run_pages += need;
        }
        if (BINDICES && sum_run_pages > (int) (BINDICES->size / sizeof(int32_t))) {
            GGML_LOG_ERROR("axera qwen35_moe_sgl: ubatch exceeds BINDICES capacity (need=%d max=%d)\n",
                           sum_run_pages, (int) (BINDICES->size / sizeof(int32_t)));
            return GGML_STATUS_FAILED;
        }
        int avail_pages = free_pages;
        int add_pages   = 0;
        for (int s = 0; s < bdec_max_slots; ++s) {
            const int held = (int) slot_pages[(size_t) s].size();
            if (slot_reset_flag[(size_t) s]) {
                avail_pages += held;
                add_pages   += slot_need_pages[(size_t) s];
            } else if (slot_need_pages[(size_t) s] > held) {
                add_pages += slot_need_pages[(size_t) s] - held;
            }
        }
        if (add_pages > avail_pages) {
            GGML_LOG_ERROR("axera qwen35_moe_sgl: unified KV page pool exhausted (need_add=%d avail=%d kv_pool_pages=%d)\n",
                           add_pages, avail_pages, kv_pool_pages);
            return GGML_STATUS_FAILED;
        }
        for (const auto & run : runs) {
            if (run.c0 == 0) {
                slot_free_pages(run.slot);
                dflash_bridge_seq_rm(0, run.slot);
            } else if (slot_ver[(size_t) run.slot].ver_c0 >= 0 && !is_ver_run(run)) {
                slot_commit_verify(run.slot, run.c0);
            }
        }
        for (int s = 0; s < bdec_max_slots; ++s) {
            if (slot_need_pages[(size_t) s] > 0) {
                const bool ok = slot_ensure_pages(s, slot_need_pages[(size_t) s]);
                GGML_ASSERT(ok);
            }
        }
        bool all_decode = true;
        bool all_verify = ver.k != nullptr;
        for (const auto & run : runs) {
            if (run.len != 1 || run.c0 == 0) {
                all_decode = false;
            }
            if (!is_ver_run(run)) {
                all_verify = false;
            }
        }
        static const bool no_ver8x4    = env_int("GGML_AXERA_DFLASH_NO_VER8X4", 0) != 0;
        static const bool no_ver8      = env_int("GGML_AXERA_DFLASH_NO_VER8", 0) != 0;
        static const bool no_ver16x4   = env_int("GGML_AXERA_DFLASH_NO_VER16X4", 0) != 0;
        static const bool no_ver16x8   = env_int("GGML_AXERA_DFLASH_NO_VER16X8", 0) != 0;
        static const int  env_8x8_val  = dflash_tier8::env_8x8_mode();
        static const int  env_16x8_val = dflash_tier8::env_16x8_mode();
        const bool use_ver8x4_cand     = ver8x4.c.k != nullptr && !no_ver8x4 &&
                                         !(env_8x8_val == 2 && ver8.c.k != nullptr);
        const bool use_ver8_cand       = ver8.c.k != nullptr && !no_ver8;
        const bool use_ver16x4_cand    = ver16x4.c.k != nullptr && !no_ver16x4 &&
                                         !(env_16x8_val == 2 && ver16x8.c.k != nullptr);
        const bool use_ver16x8_cand    = ver16x8.c.k != nullptr && !no_ver16x8;
        const axera_cmm * multi_direct_buf = nullptr;
        if (all_verify) {
            for (const auto & run : runs) {
                if (!slot_matches_c0(run.slot, run.c0)) {
                    last_seq_status = (int) SEQ_MISS;
                    return GGML_STATUS_FAILED;
                }
            }
            auto group_fits_max = [&](const ver_group_t & vg, size_t start, size_t cnt, int max_len) {
                if (!vg.c.k) return false;
                for (size_t k = 0; k < cnt; ++k) {
                    if (runs[start + k].len > max_len) {
                        return false;
                    }
                    if (vg.is_packed && runs[start + k].slot >= vg.packed_max_slots) {
                        return false;
                    }
                }
                return true;
            };
            auto group_exact_len = [&](const ver_group_t & vg, size_t start, size_t cnt, int exact_len) {
                if (!vg.c.k) return false;
                for (size_t k = 0; k < cnt; ++k) {
                    if (runs[start + k].len != exact_len) {
                        return false;
                    }
                    if (vg.is_packed && runs[start + k].slot >= vg.packed_max_slots) {
                        return false;
                    }
                }
                return true;
            };
            const bool all_len_4_8  = use_ver8x4_cand && runs.size() >= 5 && runs.size() <= 8 &&
                                      group_exact_len(ver8x4, 0, runs.size(), 4);
            const bool all_len_4_16 = !all_len_4_8 && use_ver16x4_cand && runs.size() >= 5 && runs.size() <= 16 &&
                                      group_exact_len(ver16x4, 0, runs.size(), 4);
            const bool all_len_8_8  = use_ver8_cand && runs.size() >= 5 && runs.size() <= 8 &&
                                      group_exact_len(ver8, 0, runs.size(), ver_rows);
            const bool all_len_8_16 = !all_len_8_8 && use_ver16x8_cand && runs.size() >= 5 && runs.size() <= 16 &&
                                      group_exact_len(ver16x8, 0, runs.size(), ver_rows);
            bool all_full_ver = all_len_8_16 || all_len_8_8 ||
                                (ver2.c.k != nullptr && (runs.size() % 2 == 0) && group_exact_len(ver2, 0, runs.size(), ver_rows)) ||
                                (ver4.c.k != nullptr && (runs.size() % 4 == 0 || (runs.size() == 3 && ver4.has_vtok)) &&
                                 group_exact_len(ver4, 0, runs.size(), ver_rows));
            const bool direct_ver16x4 = combined_dec && !need_hn && all_len_4_16 && n_out == T &&
                                        (head.combined4_has(64) || head.combined4_has(32) || head.combined4_has(2 * ver_rows));
            const bool direct_ver16x8 = combined_dec && !need_hn && !direct_ver16x4 && all_len_8_16 && n_out == T &&
                                        (head.combined4_has(128) || head.combined4_has(64) || head.combined4_has(32) || head.combined4_has(2 * ver_rows));
            const bool direct_ver8x4  = combined_dec && !need_hn && !direct_ver16x4 && !direct_ver16x8 &&
                                        all_len_4_8 && n_out == T &&
                                        (head.combined4_has(32) || head.combined4_has(2 * ver_rows));
            const bool direct_ver8    = combined_dec && !need_hn && !direct_ver16x4 && !direct_ver16x8 && !direct_ver8x4 &&
                                        all_len_8_8 && n_out == T &&
                                        (head.combined4_has(64) || head.combined4_has(32) || head.combined4_has(2 * ver_rows));
            const bool direct_ver1_16 = combined_dec && !need_hn && runs.size() == 1 && runs[0].len > ver_rows &&
                                        ver1_16.c.k != nullptr && n_out == T &&
                                        head.combined4_has(ver1_16.slot_rows) && T <= ver1_16.slot_rows;
            const bool direct_ver1    = combined_dec && !need_hn && runs.size() == 1 && n_out == T &&
                                        head.combined4_has(ver_rows) && T <= ver_rows;
            const bool direct_ver2    = combined_dec && !need_hn && runs.size() == 2 && all_full_ver &&
                                        ver2.c.k != nullptr && group_exact_len(ver2, 0, 2, ver_rows) &&
                                        n_out == T && head.combined4_has(2 * ver_rows);
            const bool direct_ver4    = combined_dec && !need_hn &&
                                        (runs.size() == 4 || (runs.size() == 3 && ver4.has_vtok)) && all_full_ver &&
                                        ver4.c.k != nullptr && group_exact_len(ver4, 0, runs.size(), ver_rows) &&
                                        n_out == T && (head.combined4_has(32) || head.combined4_has(2 * ver_rows));
            const bool direct_verN    = combined_dec && !need_hn && !direct_ver16x4 && !direct_ver16x8 &&
                                        !direct_ver8x4 && !direct_ver8 && !direct_ver2 && !direct_ver4 &&
                                        runs.size() > 2 && all_full_ver && n_out == T &&
                                        head.combined4_has(2 * ver_rows);
            const bool skip_f32_h     = direct_ver16x4 || direct_ver16x8 || direct_ver8x4 || direct_ver8 ||
                                        direct_ver1_16 || direct_ver1 || direct_ver2 || direct_ver4 || direct_verN;
            if (direct_verN) {
                const size_t need_b = (size_t) T * H * sizeof(ggml_bf16_t);
                if (!V2STAGE || V2STAGE->size < need_b) {
                    V2STAGE = axera_cmm_alloc(need_b);
                }
            }
            if (!skip_f32_h && multi_hall_buf.size() < (size_t) T * H) {
                multi_hall_buf.resize((size_t) T * H);
            }
            auto & h_all = multi_hall_buf;
            auto dispatch_group = [&](ver_group_t & vg, size_t ri, int n_active) {
                int                 sl[16];
                int64_t             c0[16];
                int                 ns[16];
                const ggml_bf16_t * xbs[16];
                const float *       xfs[16];
                const int32_t *     tks[16];
                const int32_t *     p4s[16];
                float *             hos[16];
                GGML_ASSERT(n_active >= 1 && n_active <= 16);
                for (int s = 0; s < n_active; ++s) {
                    const auto & r = runs[ri + (size_t) s];
                    sl[s]          = r.slot;
                    c0[s]          = r.c0;
                    ns[s]          = r.len;
                    xbs[s]         = batch_rows ? batch_rows + (size_t) r.r0 * H : nullptr;
                    xfs[s]         = batch_f32 ? (const float *) ((const char *) batch_f32 + (size_t) r.r0 * batch_f32_nb1) : nullptr;
                    tks[s]         = batch_tokens ? batch_tokens + r.r0 : nullptr;
                    p4s[s]         = pb.data() + (size_t) r.r0 * 4;
                    hos[s]         = skip_f32_h ? nullptr : h_all.data() + (size_t) r.r0 * H;
                }
                ggml_bf16_t * bdst = direct_verN ? ((ggml_bf16_t *) V2STAGE->vir + (size_t) runs[ri].r0 * H) : nullptr;
                slot_run_verify_group(vg, n_active, sl, c0, ns, xbs, xfs, batch_f32_nb1, tks, p4s, hos,
                                      !skip_f32_h, bdst);
            };
            size_t ri = 0;
            while (ri + 8 < runs.size() && (use_ver16x4_cand || use_ver16x8_cand)) {
                const size_t take = std::min<size_t>(16, runs.size() - ri);
                if (use_ver16x4_cand && group_fits_max(ver16x4, ri, take, 4)) {
                    dispatch_group(ver16x4, ri, (int) take);
                    ri += take;
                } else if (use_ver16x8_cand && group_fits_max(ver16x8, ri, take, ver_rows)) {
                    dispatch_group(ver16x8, ri, (int) take);
                    ri += take;
                } else {
                    break;
                }
            }
            while (ri + 4 < runs.size() && (use_ver8x4_cand || use_ver8_cand || use_ver16x4_cand || use_ver16x8_cand)) {
                const size_t take = std::min<size_t>(8, runs.size() - ri);
                if (use_ver8x4_cand && group_fits_max(ver8x4, ri, take, 4)) {
                    dispatch_group(ver8x4, ri, (int) take);
                    ri += take;
                } else if (use_ver16x4_cand && group_fits_max(ver16x4, ri, take, 4)) {
                    dispatch_group(ver16x4, ri, (int) take);
                    ri += take;
                } else if (use_ver8_cand && group_fits_max(ver8, ri, take, ver_rows)) {
                    dispatch_group(ver8, ri, (int) take);
                    ri += take;
                } else if (use_ver16x8_cand && group_fits_max(ver16x8, ri, take, ver_rows)) {
                    dispatch_group(ver16x8, ri, (int) take);
                    ri += take;
                } else {
                    break;
                }
            }
            while (ri + 3 < runs.size() && ver4.c.k != nullptr && group_fits_max(ver4, ri, 4, ver_rows)) {
                dispatch_group(ver4, ri, 4);
                ri += 4;
            }
            if (ri + 2 < runs.size() && ver4.c.k != nullptr && ver4.has_vtok && group_fits_max(ver4, ri, 3, ver_rows)) {
                dispatch_group(ver4, ri, 3);
                ri += 3;
            }
            while (ri + 1 < runs.size() && ver2.c.k != nullptr && group_fits_max(ver2, ri, 2, ver_rows)) {
                dispatch_group(ver2, ri, 2);
                ri += 2;
            }
            for (; ri < runs.size(); ++ri) {
                const auto & run = runs[ri];
                if (need_hn && run.slot == 0 && run.len >= 2 && run.len <= 4 && ensure_mtp_verify()) {
                    const ggml_bf16_t * xb = batch_rows ? batch_rows + (size_t) run.r0 * H : nullptr;
                    const float *       xf = batch_f32
                        ? (const float *) ((const char *) batch_f32 + (size_t) run.r0 * batch_f32_nb1)
                        : nullptr;
                    const int32_t *     tk = batch_tokens ? batch_tokens + run.r0 : nullptr;
                    slot_run_mtp_verify(run.slot, run.c0, run.len, xb, xf, batch_f32_nb1, tk,
                                        pb.data() + (size_t) run.r0 * 4, h_all.data() + (size_t) run.r0 * H);
                } else if (run.len > ver_rows && ver1_16.c.k != nullptr) {
                    dispatch_group(ver1_16, ri, 1);
                } else if (ver1.c.k != nullptr) {
                    dispatch_group(ver1, ri, 1);
                } else {
                    const auto & run = runs[ri];
                    slot_run_verify(
                        run.slot, run.c0, run.len,
                        batch_rows ? batch_rows + (size_t) run.r0 * H : nullptr,
                        batch_f32 ? (const float *) ((const char *) batch_f32 + (size_t) run.r0 * batch_f32_nb1) : nullptr,
                        batch_f32_nb1,
                        batch_tokens ? batch_tokens + run.r0 : nullptr,
                        pb.data() + (size_t) run.r0 * 4,
                        direct_ver1 ? nullptr : h_all.data() + (size_t) run.r0 * H,
                        !direct_ver1);
                }
            }
            if (direct_ver16x4) {
                multi_direct_buf = ver16x4.out;
            } else if (direct_ver16x8) {
                multi_direct_buf = ver16x8.out;
            } else if (direct_ver8x4) {
                multi_direct_buf = ver8x4.out;
            } else if (direct_ver8) {
                multi_direct_buf = ver8.out;
            } else if (direct_ver1_16) {
                multi_direct_buf = ver1_16.out;
            } else if (direct_ver1) {
                multi_direct_buf = ver1.c.k ? ver1.out : &VOUT;
            } else if (direct_ver2) {
                multi_direct_buf = ver2.out;
            } else if (direct_ver4) {
                multi_direct_buf = ver4.out;
            } else if (direct_verN) {
                V2STAGE->flush(V2STAGE->vir, (size_t) T * H * sizeof(ggml_bf16_t));
                multi_direct_buf = &V2STAGE;
            } else {
                for (size_t i = 0; i < hfrow.size(); ++i) {
                    memcpy(hf.data() + i * H, h_all.data() + (size_t) hfrow[i] * H, (size_t) H * sizeof(float));
                }
            }
        } else if (all_decode) {
            for (const auto & run : runs) {
                if (slot_cell[run.slot] != run.c0) {
                    last_seq_status = (int) SEQ_MISS;
                    return GGML_STATUS_FAILED;
                }
            }
            if (T == 1) {
                const bool direct_one = combined_dec && !need_hn && n_out == 1;
                if (!direct_one && multi_hall_buf.size() < (size_t) H) {
                    multi_hall_buf.resize((size_t) H);
                }
                slot_decode_one(runs[0].slot, runs[0].c0, batch_rows, batch_f32, batch_tokens,
                                pb.data(), direct_one ? nullptr : multi_hall_buf.data());
                if (direct_one) {
                    multi_direct_buf = &DOUT;
                } else if (!hfrow.empty()) {
                    memcpy(hf.data(), multi_hall_buf.data(), (size_t) H * sizeof(float));
                }
            } else {
                const bool direct_bdec = combined_dec && !need_hn && n_out == T && T <= bdec_rows &&
                                         head.combined4_has(bdec_rows);
                if (!direct_bdec && multi_hall_buf.size() < (size_t) T * H) {
                    multi_hall_buf.resize((size_t) T * H);
                }
                auto & h_all = multi_hall_buf;
                for (int r0 = 0; r0 < T; r0 += bdec_rows) {
                    const int n = std::min(bdec_rows, T - r0);
                    int       sl[16];
                    int64_t   cl[16];
                    for (int r = 0; r < n; ++r) {
                        sl[r] = runs[(size_t) (r0 + r)].slot;
                        cl[r] = runs[(size_t) (r0 + r)].c0;
                    }
                    batch_decode_chunk(
                        n, sl, cl,
                        batch_rows ? batch_rows + (size_t) r0 * H : nullptr,
                        batch_f32 ? (const float *) ((const char *) batch_f32 + (size_t) r0 * batch_f32_nb1) : nullptr,
                        batch_f32_nb1,
                        batch_tokens ? batch_tokens + r0 : nullptr,
                        pb.data() + (size_t) r0 * 4,
                        direct_bdec ? nullptr : h_all.data() + (size_t) r0 * H,
                        !direct_bdec);
                }
                if (direct_bdec) {
                    multi_direct_buf = bdec_out;
                } else {
                    for (size_t i = 0; i < hfrow.size(); ++i) {
                        memcpy(hf.data() + i * H, h_all.data() + (size_t) hfrow[i] * H, (size_t) H * sizeof(float));
                    }
                }
            }
        } else {
            std::vector<const slot_run *> ver_runs;
            std::vector<const slot_run *> non_ver;
            for (const auto & run : runs) {
                if (run.c0 > 0 && !slot_matches_c0(run.slot, run.c0)) {
                    last_seq_status = (int) SEQ_MISS;
                    return GGML_STATUS_FAILED;
                }
                if (is_ver_run(run)) {
                    ver_runs.push_back(&run);
                } else {
                    non_ver.push_back(&run);
                }
            }
            if (!ver_runs.empty()) {
                if (multi_hall_buf.size() < (size_t) T * H) {
                    multi_hall_buf.resize((size_t) T * H);
                }
                auto & h_all = multi_hall_buf;
                auto vr_fits = [&](const ver_group_t & vg, size_t start, size_t cnt, int max_len) {
                    if (!vg.c.k) return false;
                    for (size_t k = 0; k < cnt; ++k) {
                        const auto & r = *ver_runs[start + k];
                        if (r.len > max_len) return false;
                        if (vg.is_packed && r.slot >= vg.packed_max_slots) return false;
                    }
                    return true;
                };
                auto dispatch_vr = [&](ver_group_t & vg, size_t vi, int n_active) {
                    int                 sl[16];
                    int64_t             c0[16];
                    int                 ns[16];
                    const ggml_bf16_t * xbs[16];
                    const float *       xfs[16];
                    const int32_t *     tks[16];
                    const int32_t *     p4s[16];
                    float *             hos[16];
                    for (int s = 0; s < n_active; ++s) {
                        const auto & r = *ver_runs[vi + (size_t) s];
                        sl[s]          = r.slot;
                        c0[s]          = r.c0;
                        ns[s]          = r.len;
                        xbs[s]         = batch_rows ? batch_rows + (size_t) r.r0 * H : nullptr;
                        xfs[s]         = batch_f32 ? (const float *) ((const char *) batch_f32 + (size_t) r.r0 * batch_f32_nb1) : nullptr;
                        tks[s]         = batch_tokens ? batch_tokens + r.r0 : nullptr;
                        p4s[s]         = pb.data() + (size_t) r.r0 * 4;
                        hos[s]         = h_all.data() + (size_t) r.r0 * H;
                    }
                    slot_run_verify_group(vg, n_active, sl, c0, ns, xbs, xfs, batch_f32_nb1, tks, p4s, hos, true, nullptr);
                };
                size_t vi = 0;
                while (vi + 8 < ver_runs.size() && (use_ver16x4_cand || use_ver16x8_cand)) {
                    const size_t take = std::min<size_t>(16, ver_runs.size() - vi);
                    if (use_ver16x4_cand && vr_fits(ver16x4, vi, take, 4)) {
                        dispatch_vr(ver16x4, vi, (int) take);
                        vi += take;
                    } else if (use_ver16x8_cand && vr_fits(ver16x8, vi, take, ver_rows)) {
                        dispatch_vr(ver16x8, vi, (int) take);
                        vi += take;
                    } else {
                        break;
                    }
                }
                while (vi + 4 < ver_runs.size() && (use_ver8x4_cand || use_ver8_cand || use_ver16x4_cand || use_ver16x8_cand)) {
                    const size_t take = std::min<size_t>(8, ver_runs.size() - vi);
                    if (use_ver8x4_cand && vr_fits(ver8x4, vi, take, 4)) {
                        dispatch_vr(ver8x4, vi, (int) take);
                        vi += take;
                    } else if (use_ver16x4_cand && vr_fits(ver16x4, vi, take, 4)) {
                        dispatch_vr(ver16x4, vi, (int) take);
                        vi += take;
                    } else if (use_ver8_cand && vr_fits(ver8, vi, take, ver_rows)) {
                        dispatch_vr(ver8, vi, (int) take);
                        vi += take;
                    } else if (use_ver16x8_cand && vr_fits(ver16x8, vi, take, ver_rows)) {
                        dispatch_vr(ver16x8, vi, (int) take);
                        vi += take;
                    } else {
                        break;
                    }
                }
                while (vi + 3 < ver_runs.size() && ver4.c.k != nullptr && vr_fits(ver4, vi, 4, ver_rows)) {
                    dispatch_vr(ver4, vi, 4);
                    vi += 4;
                }
                if (vi + 2 < ver_runs.size() && ver4.c.k != nullptr && ver4.has_vtok && vr_fits(ver4, vi, 3, ver_rows)) {
                    dispatch_vr(ver4, vi, 3);
                    vi += 3;
                }
                while (vi + 1 < ver_runs.size() && ver2.c.k != nullptr && vr_fits(ver2, vi, 2, ver_rows)) {
                    dispatch_vr(ver2, vi, 2);
                    vi += 2;
                }
                for (; vi < ver_runs.size(); ++vi) {
                    const auto & run = *ver_runs[vi];
                    const ggml_bf16_t * xb = batch_rows ? batch_rows + (size_t) run.r0 * H : nullptr;
                    const float *       xf = batch_f32 ? (const float *) ((const char *) batch_f32 + (size_t) run.r0 * batch_f32_nb1) : nullptr;
                    const int32_t *     tk = batch_tokens ? batch_tokens + run.r0 : nullptr;
                    const int32_t *     p4 = pb.data() + (size_t) run.r0 * 4;
                    float *             ho = h_all.data() + (size_t) run.r0 * H;
                    if (need_hn && run.slot == 0 && run.len >= 2 && run.len <= 4 && ensure_mtp_verify()) {
                        slot_run_mtp_verify(run.slot, run.c0, run.len, xb, xf, batch_f32_nb1, tk, p4, ho);
                    } else if (run.len > ver_rows && ver1_16.c.k != nullptr) {
                        slot_run_verify_group(ver1_16, 1, &run.slot, &run.c0, &run.len,
                                              &xb, &xf, batch_f32_nb1, &tk, &p4, &ho, true, nullptr);
                    } else if (ver1.c.k != nullptr) {
                        slot_run_verify_group(ver1, 1, &run.slot, &run.c0, &run.len,
                                              &xb, &xf, batch_f32_nb1, &tk, &p4, &ho, true, nullptr);
                    } else {
                        slot_run_verify(run.slot, run.c0, run.len, xb, xf, batch_f32_nb1, tk, p4, ho, true);
                    }
                }
                for (const slot_run * rp : ver_runs) {
                    for (size_t oi = 0; oi < hfrow.size(); ++oi) {
                        if (hfrow[oi] >= rp->r0 && hfrow[oi] < rp->r0 + rp->len) {
                            memcpy(hf.data() + oi * H, h_all.data() + (size_t) hfrow[oi] * H, (size_t) H * sizeof(float));
                        }
                    }
                }
            }
            const int  max_ms    = msteps.empty() ? 0 : msteps.back().rows;
            const bool use_mstep = max_ms > 0 && !non_ver.empty() &&
                                   (non_ver.size() >= 2 ||
                                    (non_ver[0]->len > 1 && non_ver[0]->len <= max_ms && (non_ver[0]->c0 % PG != 0)));
            if (use_mstep) {
                std::vector<int> done(non_ver.size(), 0);
                while (true) {
                    int rem_tot = 0;
                    for (size_t i = 0; i < non_ver.size(); ++i) {
                        rem_tot += non_ver[i]->len - done[i];
                    }
                    if (rem_tot <= 0) {
                        break;
                    }
                    mstep_t * ms = &msteps.back();
                    for (auto & cand : msteps) {
                        if (cand.rows >= rem_tot) {
                            ms = &cand;
                            break;
                        }
                    }
                    std::vector<mstep_req> chunk;
                    int                    tot = 0;
                    for (size_t i = 0; i < non_ver.size() && (int) chunk.size() < ms->cap && tot < ms->rows; ++i) {
                        const auto & r   = *non_ver[i];
                        const int    rem = r.len - done[i];
                        if (rem <= 0) {
                            continue;
                        }
                        const int take = std::min(rem, ms->rows - tot);
                        chunk.push_back({ r.slot, r.c0 + done[i], r.r0 + done[i], take });
                        done[i] += take;
                        tot     += take;
                    }
                    mixed_step_chunk(*ms, chunk, batch_rows, batch_f32, batch_f32_nb1,
                                     batch_tokens, pb.data(), hfrow, hf.data());
                }
                non_ver.clear();
            }
            for (const slot_run * rp : non_ver) {
                const auto & run = *rp;
                int     off = 0;
                int64_t c   = run.c0;
                if (c % PG != 0) {
                    const int step = std::min(run.len, PG - (int) (c % PG));
                    slot_run_unaligned_prefix(run.slot, c, run.r0, step, batch_rows, batch_f32, batch_f32_nb1,
                                              batch_tokens, pb.data(), hfrow, hf.data());
                    off += step;
                }
                if (off < run.len) {
                    const int rem = run.len - off;
                    const int gr0 = run.r0 + off;
                    if (c == 0) {
                        slot_zero_single();
                    } else {
                        slot_copy_state(run.slot, true);
                    }
                    std::vector<int> local_out;
                    std::vector<size_t> out_idx;
                    for (size_t oi = 0; oi < hfrow.size(); ++oi) {
                        if (hfrow[oi] >= gr0 && hfrow[oi] < gr0 + rem) {
                            local_out.push_back(hfrow[oi] - gr0);
                            out_idx.push_back(oi);
                        }
                    }
                    std::vector<float> run_h(local_out.size() * H);
                    if (dflash_zero_copy && c == 0) {
                        dflash_bridge_begin_slot(run.slot);
                    }
                    sync_indices_for_slot(run.slot, (int) ((c + rem + PG - 1) / PG));
                    prefill_pages   = &slot_pages[(size_t) run.slot];
                    prefill_slot_id = run.slot;
                    prefill(c, rem,
                            batch_rows ? batch_rows + (size_t) gr0 * H : nullptr,
                            batch_f32 ? (const float *) ((const char *) batch_f32 + (size_t) gr0 * batch_f32_nb1) : nullptr,
                            batch_f32_nb1,
                            batch_tokens ? batch_tokens + gr0 : nullptr,
                            pb.data() + (size_t) gr0 * 4,
                            run_h.data(), local_out);
                    prefill_pages   = nullptr;
                    prefill_slot_id = 0;
                    for (size_t j = 0; j < out_idx.size(); ++j) {
                        memcpy(hf.data() + out_idx[j] * H, run_h.data() + j * H, (size_t) H * sizeof(float));
                    }
                    slot_copy_state(run.slot, false);
                    slot_cell[run.slot]   = c + rem;
                    slot_last_t[run.slot] = pb[(size_t) (gr0 + rem - 1) * 4];
                }
            }
        }
        if (need_hn) {
            for (size_t i = 0; i < out_rows.size(); ++i) {
                memcpy(h.data() + i * H, hnext.data() + (size_t) out_rows[i] * H, (size_t) H * sizeof(float));
            }
        }
        if (n_out > 0) {
            axera_timer th(all_decode ? "output head (batch decode)" : "output head (prompt)");
            if (combined_dec) {
                head.run_combined(g, names, h, T, &out_rows, multi_direct_buf);
            } else {
                head.run(g, names, h, T, nullptr, nullptr, &out_rows);
            }
        }
        if (warmup_active()) {
            slot_reset_all_pages();
            state_dirty = true;
        }
    } else {
        const seq_status sst = seq->feed(c0, T, feed_x, pb.data());
        if (sst != SEQ_OK) {
            last_seq_status = (int) llm_seq_log(sst, c0, *seq, "qwen35_moe_sgl");
            return GGML_STATUS_FAILED;
        }
        if (need_hn) {
            for (size_t i = 0; i < out_rows.size(); ++i) {
                memcpy(h.data() + i * H, hnext.data() + (size_t) out_rows[i] * H, (size_t) H * sizeof(float));
            }
        }
        if (n_out > 0) {
            axera_timer th(T > 256 ? "output head (prompt)" : T > 1 ? "output head (warmup)" : "output head (decode)");
            if (combined_dec) {
                const axera_cmm * direct_buf = (T == 1 && n_out == 1) ? &DOUT : (ver_direct_used ? &VOUT : nullptr);
                head.run_combined(g, names, h, T, &out_rows, direct_buf);
            } else if (fused_dec) {
                head.run_fused(g, names, DOUT);
            } else {
                head.run(g, names, h, T, nullptr, nullptr, &out_rows);
            }
        }
        if (warmup_active()) {  // the warmup's dummy sequence must not make the first real prompt clear the state
            seq->forget();
            seq_state_load(nullptr);
        }
    }
    tm_all.stop();
    // the MTP block's input: every row's final norm
    if (need_hn) {
        axera_timer tn("h_nextn");
        GGML_ASSERT(hn->type == GGML_TYPE_F32 && hn->ne[0] == H && hn->ne[1] == T);
        float         eps;
        const float * w = final_norm(hn, H, &eps);
        axera_host_pool().run(T, [&](int64_t r) {
            const float * x = hf.data() + (size_t) r * H;
            float *       y = (float *) ((char *) hn->data + r * hn->nb[1]);
            double        ss = 0;
            for (int i = 0; i < H; ++i) {
                ss += (double) x[i] * x[i];
            }
            const float sc = 1.0f / sqrtf((float) (ss / H) + eps);
            for (int i = 0; i < H; ++i) {
                y[i] = x[i] * sc * w[i];
            }
        });
        if (ggml_backend_buffer_is_axera(hn->buffer)) {
            ((ggml_backend_axera_buffer_context *) hn->buffer->context)->flush(hn->data, ggml_nbytes(hn));
        }
    }
    if (dflash_tap_count > 0 && !dflash_zero_copy) {
        for (ggml_tensor * dst_t : dflash_tap_out) {
            if (dst_t && ggml_backend_buffer_is_axera(dst_t->buffer)) {
                ((ggml_backend_axera_buffer_context *) dst_t->buffer->context)->flush(dst_t->data, ggml_nbytes(dst_t));
            }
        }
        if (dflash_embed_out && ggml_backend_buffer_is_axera(dflash_embed_out->buffer)) {
            ((ggml_backend_axera_buffer_context *) dflash_embed_out->buffer->context)->flush(
                dflash_embed_out->data, ggml_nbytes(dflash_embed_out));
        }
    }
    if (ct_on) {
        const int64_t ct_end = ggml_time_us();
        fprintf(stderr, "adapter graph T=%d nodes=%d: names %.3f + pre %.3f + bind %.3f + graph %.3f = %.3f ms\n",
                T, g->n_nodes, (ct_names - ct_0) / 1e3, (ct_pre - ct_names) / 1e3, (ct_bind - ct_pre) / 1e3,
                (ct_end - ct_bind) / 1e3, (ct_end - ct_0) / 1e3);
    }
    return GGML_STATUS_SUCCESS;
}


// The MTP block (blk.<il>.nextn.*: eh_proj, one full-attention layer with its own paged KV, MoE + shared expert,
// shared head norm) as the kernel's runtime tensors. The attention, shared expert and eh_proj weights use the same
// NVFP4 encoding as the target's banks; the routed experts keep the GGUF's MXFP4 codes/scales (E8M0 per 32 inputs),
// with gate and up fused per expert as the kernel reads them.
void qwen35_moe_sgl::init_mtp(const std::map<std::string, ggml_tensor *> & t, int il, const rope & rq) {
    axera_timer    tb("init: mtp");
    const kernel & k1 = man.get("mtp.t1");
    const kernel & kp = man.get("mtp.prompt");
    int mtp_kv_dtype = 0;
    for (const auto & d : k1.desc->in) {
        if (d.name == "paged_kv") {
            mtp_kv_dtype = d.dtype;
            break;
        }
    }
    GGML_ASSERT(mtp_kv_dtype == 9 || mtp_kv_dtype == 11);
    const size_t mtp_elem_b = mtp_kv_dtype == 11 ? 1 : 2;
    GGML_ASSERT(k1.in_bytes("paged_kv") == kp.in_bytes("paged_kv"));
    const size_t mtp_page_kv = (size_t) 2 * PG * 2 * 256 * mtp_elem_b;
    GGML_ASSERT(k1.in_bytes("paged_kv") % mtp_page_kv == 0);
    const int mtp_np = (int) (k1.in_bytes("paged_kv") / mtp_page_kv);
    mtp_kv_pages     = mtp_np;
    if (kv_cells > 0) {
        mtp_kv_pages = (int) std::max<int64_t>(1, std::min<int64_t>(mtp_np, (kv_cells + PG - 1) / PG));
    }
    if (const char * e = getenv("GGML_AXERA_MTP_KV_PAGES")) {
        mtp_kv_pages = std::max(1, std::min(mtp_np, atoi(e)));
    }
    mtp_kv_bytes = (size_t) mtp_kv_pages * mtp_page_kv;
    // one buffer per weight input, shared by t1 / m8 / prompt (they have the same layout)
    for (const auto & d : k1.desc->in) {
        if (d.name.rfind("w_", 0) == 0 && !mtp_w.count(d.name)) {
            mtp_w[d.name] = axera_cmm_alloc(d.bytes);
        }
    }
    auto W = [&](const char * n) -> axera_cmm & {
        auto it = mtp_w.find(n);
        if (it == mtp_w.end()) {
            GGML_ABORT("axera qwen35_moe_sgl: MTP: no weight %s in the kernel\n", n);
        }
        return it->second;
    };
    auto Wn = [&](const char * n) -> const axera_cmm & { return W(n); };

    std::vector<const ggml_tensor *> read;
    const std::string                 pre = "blk." + std::to_string(il) + ".";
    auto T = [&](const char * n) -> const ggml_tensor * {
        const std::string nm = pre + n;
        auto              it = t.find(nm);
        if (it == t.end()) {
            GGML_ABORT("axera qwen35_moe_sgl: MTP: %s not in the graph\n", nm.c_str());
        }
        read.push_back(it->second);
        return it->second;
    };
    auto put_bf16 = [&](const char * n, const std::vector<float> & v, float scale = 1.0f) {
        const size_t bytes = v.size() * sizeof(ggml_bf16_t);
        GGML_ASSERT(W(n)->size >= bytes);
        std::vector<float> u(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            u[i] = v[i] * scale;
        }
        ggml_fp32_to_bf16_row(u.data(), (ggml_bf16_t *) W(n)->vir, (int64_t) v.size());
    };
    auto put_f32 = [&](const char * n, const std::vector<float> & v) {
        GGML_ASSERT(W(n)->size >= v.size() * sizeof(float));
        memcpy(W(n)->vir, v.data(), v.size() * sizeof(float));
    };
    auto nv_scale = [&](const ggml_tensor * w) -> const ggml_tensor * {
        std::string n = w->name;
        const std::string suffix = ".weight";
        if (n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
            n.resize(n.size() - suffix.size());
        }
        n += ".scale";
        auto it = t.find(n);
        if (it == t.end()) {
            return nullptr;
        }
        GGML_ASSERT(it->second->type == GGML_TYPE_F32 && ggml_nelements(it->second) >= 1);
        return it->second;
    };
    auto put_nv = [&](const char * base, const ggml_tensor * w) {
        const std::string qn = std::string("w_") + base;
        const std::string sn = std::string("w_scale_") + base;
        const std::string zn = std::string("w_scale2_") + base;
        const int64_t     K  = w->ne[0], N = ggml_nrows(w);
        GGML_ASSERT((size_t) N * (K / 2) <= Wn(qn.c_str())->size && (size_t) N * (K / 16) <= Wn(sn.c_str())->size);
        float s2;
        if (w->type == GGML_TYPE_NVFP4) {
            axera_copy_nvfp4_slice(w, 0, N, (uint8_t *) W(qn.c_str())->vir, K / 2, (uint8_t *) W(sn.c_str())->vir,
                                   K / 16);
            const ggml_tensor * ws = nv_scale(w);
            if (!ws) {
                GGML_ABORT("axera qwen35_moe_sgl: NVFP4 tensor %s has no F32 .scale sidecar", w->name);
            }
            s2 = ((const float *) ws->data)[0];
        } else {
            s2 = axera_quantize_nvfp4_slice(w, 0, N, (uint8_t *) W(qn.c_str())->vir, K / 2,
                                            (uint8_t *) W(sn.c_str())->vir, K / 16);
        }
        GGML_ASSERT(Wn(zn.c_str())->size >= sizeof(float));
        memcpy(W(zn.c_str())->vir, &s2, sizeof(float));
    };

    // RMSNorm weights (the GGUF converter folded the +1 already) and the attention q norm's scale
    put_bf16("w_enorm", f32_once(T("nextn.enorm.weight")));
    put_bf16("w_hnorm", f32_once(T("nextn.hnorm.weight")));
    put_bf16("w_attn_norm", f32_once(T("attn_norm.weight")));
    put_bf16("w_moe_input_norm_w", f32_once(T("post_attention_norm.weight")));
    put_bf16("w_shared_head_norm", f32_once(T("nextn.shared_head_norm.weight")));
    put_f32("w_attn_q_norm", [&] {
        std::vector<float> v = f32_once(T("attn_q_norm.weight"));
        const float        s = 1.0f / std::sqrt(256.0f);
        for (float & x : v) {
            x *= s;
        }
        return v;
    }());
    put_bf16("w_attn_k_norm", f32_once(T("attn_k_norm.weight")));

    // the rotary table: [max positions][cos | sin of ROT / 2] f32, theta and freq scale of the graph's ROPE node
    {
        const int64_t R = (int64_t) rq.inv_freq.size();
        GGML_ASSERT(R == 32 && Wn("w_attn_cos_sin_cache")->size % (2 * R * sizeof(float)) == 0);
        const int64_t P = (int64_t) (Wn("w_attn_cos_sin_cache")->size / (2 * R * sizeof(float)));
        float *       d = (float *) W("w_attn_cos_sin_cache")->vir;
        for (int64_t q = 0; q < P; ++q) {
            for (int64_t i = 0; i < R; ++i) {
                const double th = (double) q * rq.freq_scale * rq.inv_freq[i];
                d[q * 2 * R + i]     = (float) std::cos(th);
                d[q * 2 * R + R + i] = (float) std::sin(th);
            }
        }
    }

    put_nv("eh", T("nextn.eh_proj.weight"));
    put_nv("q", T("attn_q.weight"));
    put_nv("k", T("attn_k.weight"));
    put_nv("v", T("attn_v.weight"));
    put_nv("o", T("attn_output.weight"));
    put_bf16("w_route", f32_once(T("ffn_gate_inp.weight")));
    put_f32("w_scale_route", std::vector<float>(256, 1.0f));
    put_f32("w_scale2_route", std::vector<float>(1, 1.0f));
    put_bf16("w_shared_expert_gate", f32_once(T("ffn_gate_inp_shexp.weight")));
    for (const char * n : { "gate", "up", "down" }) {
        const std::string base = std::string("shared_expert_mlp_") + n;
        put_nv(base.c_str(), T((std::string("ffn_") + n + "_shexp.weight").c_str()));
    }
    for (const char * n : { "q", "k", "v", "o" }) {
        std::vector<float> z(1, 0.0f);
        put_f32((std::string("w_zeropoint_") + n).c_str(), z);
    }

    // routed experts: the GGUF's MXFP4 rows as they are (codes [K / 2], E8M0 scales [K / 32]); gate | up rows
    {
        const ggml_tensor * g = T("ffn_gate_exps.weight");
        const ggml_tensor * u = T("ffn_up_exps.weight");
        const ggml_tensor * d = T("ffn_down_exps.weight");
        for (const ggml_tensor * w : { g, u, d }) {
            GGML_ASSERT(w->type == GGML_TYPE_MXFP4 && ggml_is_contiguous(w) && w->ne[0] % 32 == 0);
            GGML_ASSERT(w->nb[2] == (size_t) (w->ne[1] * w->ne[0] / 32 * 17));
        }
        const int64_t E = g->ne[2], F = g->ne[1], K = g->ne[0];
        GGML_ASSERT(u->ne[0] == K && u->ne[1] == F && u->ne[2] == E && d->ne[0] == F && d->ne[1] == K && d->ne[2] == E);
        auto * qg = (uint8_t *) W("w_gate")->vir;
        auto * sg = (uint8_t *) W("w_scale_gate")->vir;
        auto * qd = (uint8_t *) W("w_down")->vir;
        auto * sd = (uint8_t *) W("w_scale_down")->vir;
        GGML_ASSERT(Wn("w_gate")->size >= (size_t) E * 2 * F * (K / 2) &&
                    Wn("w_scale_gate")->size >= (size_t) E * 2 * F * (K / 32) &&
                    Wn("w_down")->size >= (size_t) E * d->ne[1] * (d->ne[0] / 2) &&
                    Wn("w_scale_down")->size >= (size_t) E * d->ne[1] * (d->ne[0] / 32));
        axera_host_pool().run(E, [&](int64_t e) {
            const size_t gq = (size_t) 2 * F * (K / 2), gs = (size_t) 2 * F * (K / 32);
            const size_t dq = (size_t) d->ne[1] * (d->ne[0] / 2), ds = (size_t) d->ne[1] * (d->ne[0] / 32);
            axera_mxfp4_rows((const uint8_t *) g->data + (size_t) e * g->nb[2], F, K, qg + e * gq, sg + e * gs);
            axera_mxfp4_rows((const uint8_t *) u->data + (size_t) e * u->nb[2], F, K, qg + e * gq + F * (K / 2),
                             sg + e * gs + F * (K / 32));
            axera_mxfp4_rows((const uint8_t *) d->data + (size_t) e * d->nb[2], d->ne[1], d->ne[0], qd + e * dq,
                             sd + e * ds);
        });
        float * s2g = (float *) W("w_scale2_gate")->vir;
        float * s2d = (float *) W("w_scale2_down")->vir;
        for (int64_t e = 0; e < E; ++e) {
            s2g[2 * e] = s2g[2 * e + 1] = 1.0f;
            s2d[e]                      = 1.0f;
        }
        if (!axera_keep_pages()) {
            for (const ggml_tensor * w : { g, u, d }) {
                axera_drop_mapped(w);
            }
        }
    }
    for (auto & [n, c] : mtp_w) {
        c->flush();
    }

    // the calls: the weights shared, the rows / paging / outputs of each kernel variant
    auto bind = [&](mtp_call & mc, const kernel & k) {
        mc.c   = {};
        mc.c.k = &k;
        for (const auto & d : k.desc->in) {
            if (d.name.rfind("w_", 0) == 0) {
                auto it = mtp_w.find(d.name);
                if (it == mtp_w.end() || it->second->size < d.bytes) {
                    GGML_ABORT("axera qwen35_moe_sgl: MTP: %s %s: weight %s is %zu bytes\n",
                               k.desc->role.c_str(), k.desc->file.c_str(), d.name.c_str(), d.bytes);
                }
                mc.c.in.push_back(axera_io(it->second, d.bytes));
                continue;
            }
            axera_cmm * b = d.name == "e" ? &mc.e : d.name == "h" ? &mc.h : d.name == "position_ids" ? &mc.pids :
                            d.name == "positions" ? &mc.pos : d.name == "indptr" ? &mc.indptr :
                            d.name == "indices" ? &MINDICES : d.name == "cache_location" ? &mc.loc :
                            d.name == "ntok" ? &mc.ntok : d.name == "paged_kv" ? &MKV : nullptr;
            if (!b) {
                GGML_ABORT("axera qwen35_moe_sgl: MTP: %s: unexpected input %s\n", k.desc->role.c_str(), d.name.c_str());
            }
            if (!*b) {
                *b = axera_cmm_alloc(b == &MKV ? mtp_kv_bytes : d.bytes);
                if (b == &MKV) {
                    memset((*b)->vir, 0, (*b)->size);
                    (*b)->flush();
                }
            }
            GGML_ASSERT(b == &MKV ? (*b)->size >= mtp_kv_bytes : (*b)->size >= d.bytes);
            mc.c.in.push_back(axera_io(*b, d.bytes));
        }
        for (const auto & d : k.desc->out) {
            axera_cmm * b = d.name == "hnext" ? &mc.hnext : d.name == "hraw" ? &mc.hraw :
                            d.name == "kv" || d.name == "paged_kv" ? &MKV : nullptr;
            if (!b) {
                GGML_ABORT("axera qwen35_moe_sgl: MTP: %s: unexpected output %s\n", k.desc->role.c_str(), d.name.c_str());
            }
            if (!*b) {
                *b = axera_cmm_alloc(b == &MKV ? mtp_kv_bytes : d.bytes);
                if (b == &MKV) {
                    memset((*b)->vir, 0, (*b)->size);
                    (*b)->flush();
                }
            }
            GGML_ASSERT(b == &MKV ? (*b)->size >= mtp_kv_bytes : (*b)->size >= d.bytes);
            mc.c.out.push_back(axera_io(*b, d.bytes));
        }
    };
    bind(mtp1, k1);
    // the fused draft chain gathers the next draft token's embedding straight into the MTP row input
    if (emb1.k) {
        embw_make();  // (the draft gathers and the chain kernel read the table on the NPU)
    }
    if (emb1.k && mtp1.e) {
        emb_mtp = {};
        emb_mtp.k = emb1.k;
        emb_mtp.in.assign(emb1.k->info->nInputSize, {});
        emb_mtp.out.assign(emb1.k->info->nOutputSize, {});
        emb_mtp.in[emb1.k->input("input_flat")] = axera_io(EMBI, emb1.k->in_bytes("input_flat"));
        emb_mtp.in[emb1.k->input("weight")]     = axera_io(EMBW, emb1.k->in_bytes("weight"));
        emb_mtp.out[emb1.k->output("output_flat")] = axera_io(mtp1.e, (uint32_t) mtp1.e->size);
    }
    bool draft_argmax = false;
    if (man.has("lm_head.draft")) {
        const kernel & dk = man.get("lm_head.draft");
        draft_argmax = dk.find_output("ids") >= 0 && dk.find_output("top_logits") >= 0;
    }
    axera::argmax_chain_set_available(draft_argmax && emb_mtp.k && mtp1.e);
    bind(mtpP, kp);
    GGML_ASSERT(MKV && MKV->size >= mtp_kv_bytes && MINDICES &&
                MINDICES->size >= k1.in_bytes("indices"));
    GGML_LOG_INFO("axera qwen35_moe_sgl: MTP KV pool of %d of the kernels' %d pages, %.2f GiB\n", mtp_kv_pages,
                  mtp_np, mtp_kv_bytes / 1073741824.0);
    for (int i = 0; i < (int) (MINDICES->size / sizeof(int32_t)); ++i) {
        ((int32_t *) MINDICES->vir)[i] = i;
    }
    MINDICES->flush();
}

// The static draft chain shares the MTP weights, the draft-head tables and the single MTP KV pool with the row-wise
// kernels. Its three e buffers are outputs rather than internal DDR tensors: a DDR tensor produced and consumed in
// the same graph was not visible to the following block in CRUN (the three blocks read a stale/zero row), while an
// output buffer is bound through the kernel's IO table and is.
void qwen35_moe_sgl::bind_mtp_chain(const kernel & ck) {
    GGML_ASSERT(head.dq && head.ds && head.dids.size() == 65536);
    auto need = [&](axera_cmm & c, uint32_t bytes, bool nc = false) {
        if (!c) {
            c = nc ? axera_cmm_alloc_nc(bytes) : axera_cmm_alloc(bytes);
        }
        GGML_ASSERT(c->size >= bytes);
    };
    mtp_chain = {};
    mtp_chain.k = &ck;
    mtp_chain.in.assign(ck.info->nInputSize, {});
    mtp_chain.out.assign(ck.info->nOutputSize, {});
    for (const auto & d : ck.desc->in) {
        if (d.name.rfind("w_", 0) == 0) {
            auto it = mtp_w.find(d.name);
            if (it == mtp_w.end() || it->second->size < d.bytes) {
                GGML_ABORT("axera qwen35_moe_sgl: mtp.chain: weight %s is %zu bytes\n", d.name.c_str(), d.bytes);
            }
            mtp_chain.in[ck.input(d.name)] = axera_io(it->second, d.bytes);
            continue;
        }
        axera_cmm * b = d.name == "token_id" ? &chain_tok : d.name == "h0" ? &chain_h :
                        d.name == "positions" ? &chain_pos : d.name == "position_ids" ? &chain_pids :
                        d.name == "indptr" ? &chain_indptr : d.name == "cache_location" ? &chain_loc :
                        d.name == "ntok" ? &chain_ntok : d.name == "indices" ? &MINDICES :
                        d.name == "paged_kv" ? &MKV : d.name == "emb_weight" ? &EMBW :
                        d.name == "draft_ids" ? &chain_dids : d.name == "dhw" ? &head.dq :
                        d.name == "dhs" ? &head.ds : nullptr;
        if (!b) {
            GGML_ABORT("axera qwen35_moe_sgl: mtp.chain: unexpected input %s\n", d.name.c_str());
        }
        // The per-call scalar/row inputs are host-written: keep them non-cacheable so the NPU sees each write
        // without a cache flush. The shared pool, indices and weight tables stay cacheable.
        const bool host_in = d.name == "token_id" || d.name == "h0" || d.name == "positions" ||
                             d.name == "position_ids" || d.name == "indptr" || d.name == "cache_location" ||
                             d.name == "ntok";
        // The MTP kernels describe the whole 1024-page pool in their IO table; the adapter may keep only the pages
        // the context uses, as the row-wise kernels already do.
        need(*b, b == &MKV ? mtp_kv_bytes : d.bytes, host_in);
        mtp_chain.in[ck.input(d.name)] = axera_io(*b, d.bytes);
    }
    for (const auto & d : ck.desc->out) {
        axera_cmm * b = d.name == "e0" ? &chain_e[0] : d.name == "e1" ? &chain_e[1] : d.name == "e2" ? &chain_e[2] :
                        d.name == "out_ids" ? &chain_ids : d.name == "out_hnext0" ? &chain_hn[0] :
                        d.name == "out_hnext1" ? &chain_hn[1] : d.name == "out_hnext2" ? &chain_hn[2] : nullptr;
        if (!b) {
            GGML_ABORT("axera qwen35_moe_sgl: mtp.chain: unexpected output %s\n", d.name.c_str());
        }
        need(*b, d.bytes);
        mtp_chain.out[ck.output(d.name)] = axera_io(*b, d.bytes);
    }
    memcpy(chain_dids->vir, head.dids.data(), head.dids.size() * sizeof(int32_t));
    chain_dids->flush();
    mtp_chain_bound = true;
}

// A draft context's MTP graph: token embedding e (the token rows) with the target's final-norm hidden h of the
// previous cell through blk.<il>, at the draft context's own cells. h_nextn / the logits of the output rows.
ggml_status qwen35_moe_sgl::compute_mtp(ggml_cgraph * g) {
    ggml_tensor * hin  = names.find("mtp_h_input");
    ggml_tensor * hn   = names.find("h_nextn");
    ggml_tensor * pos  = names.find("inp_pos");
    ggml_tensor * itok = names.find("inp_tokens");
    ggml_tensor * kidx = names.find("attn_inp_k_idxs");
    ggml_tensor * kqm  = names.find("attn_inp_kq_mask");
    const ggml_tensor * embd = nullptr;
    int           il = -1;
    int           cpu_prefix = -1;
    for (int i = 0; i < g->n_nodes && !embd; i++) {
        const char * n = g->nodes[i]->name;
        if (strncmp(n, "mtp_enorm-", 10) == 0) {
            il                    = atoi(n + 10);
            const ggml_tensor * m = g->nodes[i];
            const ggml_tensor * r = m->src[0]->op == GGML_OP_RMS_NORM ? m->src[0] : m->src[1];
            embd                  = r->op == GGML_OP_RMS_NORM ? r->src[0] : nullptr;
            if (embd && embd->op != GGML_OP_NONE) {
                int n0 = 0;
                while (n0 < g->n_nodes && g->nodes[n0] != r) {
                    ++n0;
                }
                cpu_prefix = n0;
            }
        }
    }
    if (!embd || !hn || !pos || !kidx || !kqm || il < 0 || !bound) {
        GGML_LOG_ERROR("axera qwen35_moe_sgl: an MTP graph before the target model's or of an unexpected shape "
                       "(embd %d h_nextn %d inp_pos %d k_idxs %d kq_mask %d layer %d target %d)\n",
                       !!embd, !!hn, !!pos, !!kidx, !!kqm, il, !!bound);
        return GGML_STATUS_FAILED;
    }
    if (!itok && embd->op == GGML_OP_GET_ROWS && embd->src[1] && embd->src[1]->type == GGML_TYPE_I32) {
        itok = embd->src[1];
    }
    const int T = (int) hin->ne[1];
    GGML_ASSERT(hin->type == GGML_TYPE_F32 && hin->ne[0] == H && embd->type == GGML_TYPE_F32 && embd->ne[0] == H &&
                embd->ne[1] == T && hn->ne[1] == T);
    const ggml_tensor * w0 = names.at("blk." + std::to_string(il) + ".nextn.eh_proj.weight");
    const ggml_tensor * rope_node = llm_rope_node(g);
    if (!rope_node) {
        GGML_LOG_ERROR("axera qwen35_moe_sgl: MTP graph without a ROPE node\n");
        return GGML_STATUS_FAILED;
    }
    const rope rq(rope_node, pos, T);
    if (mtp_bound != w0->data) {
        init_mtp(names.cur.t, il, rq);
        mtp_bound = w0->data;
    }
    const kv_view kv(kidx, kqm, man.context, PG);
    auto cell_of = [&](int r) -> int64_t {
        const int64_t c = kv.cell_of(r);
        if (c < 0 || c >= man.context) {
            GGML_LOG_ERROR("axera qwen35_moe_sgl: MTP row %d has cell %lld outside [0,%lld); k_idxs[%d] = %lld\n",
                           r, (long long) c, (long long) man.context, r,
                           (long long) ((const int64_t *) kidx->data)[r]);
            GGML_ABORT("axera qwen35_moe_sgl: MTP cell out of range\n");
        }
        return c;
    };
    static bool mtp_logged[9] = {};
    static int  mtp_log_prompt = -1;
    if (T >= 1 && T <= 8) {
        if (!mtp_logged[T]) {
            mtp_logged[T] = true;
            GGML_LOG_INFO("axera qwen35_moe_sgl: MTP T=%d cells %lld..%lld pages %lld\n", T,
                          (long long) cell_of(0), (long long) cell_of(T - 1),
                          (long long) (cell_of(T - 1) / PG + 1));
        }
    } else if (T != mtp_log_prompt) {
        mtp_log_prompt = T;
        GGML_LOG_INFO("axera qwen35_moe_sgl: MTP T=%d cells %lld..%lld pages %lld\n", T,
                      (long long) cell_of(0), (long long) cell_of(T - 1),
                      (long long) (cell_of(T - 1) / PG + 1));
    }
    auto row_bf16 = [&](const ggml_tensor * x, int r, ggml_bf16_t * d) {
        ggml_fp32_to_bf16_row((const float *) ((const char *) x->data + (size_t) r * x->nb[1]), d, H);
    };
    std::vector<float> h((size_t) T * H);
    std::vector<float> hr((size_t) T * H);  // the pre-shared-head-norm rows, for the combined head
    axera_timer tm(T == 1 ? "mtp (draft)" : T <= 8 ? "mtp (draft round)" : "mtp (prompt)");
    axera_timer tsetup("mtp setup");
    const int  paxes = 3;
    GGML_ASSERT(mtp1.pids && mtp1.pids->size >= (size_t) paxes * sizeof(int32_t));

    const bool mr_pos = pos->ne[0] == 4 * (int64_t) T;
    auto fill_pids = [&](axera_cmm & c, int axes, int T_, int base, int pad_from) {
        auto * d = (int32_t *) c->vir;
        for (int s = 0; s < axes; ++s) {
            for (int r = 0; r < T_; ++r) {
                const int rr = base + std::min(r, pad_from);
                d[s * T_ + r] = mr_pos ? ((const int32_t *) pos->data)[(size_t) std::min(s, 3) * T + rr]
                                       : ((const int32_t *) pos->data)[rr];
            }
        }
        c->flush();
    };
    auto fill_pos = [&](axera_cmm & c, int T_, int row0, int pad_from, const kv_view &, auto & cell) {
        auto * d = (int32_t *) c->vir;
        for (int r = 0; r < T_; ++r) {
            d[r] = (int32_t) cell(row0 + std::min(r, pad_from));
        }
        c->flush();
    };
    auto fill_loc = [&](axera_cmm & c, int T_, int row0, int pad_from, const kv_view &, auto & cell) {
        auto * d = (int32_t *) c->vir;
        for (int r = 0; r < T_; ++r) {
            const int64_t c_ = cell(row0 + std::min(r, pad_from));
            d[2 * r]          = (int32_t) (c_ / PG);
            d[2 * r + 1]      = (int32_t) (c_ % PG);
        }
        c->flush();
    };
    auto set_ntok = [&](axera_cmm & c, int n) {
        *(int32_t *) c->vir = n;
        c->flush();
    };
    auto set_indptr = [&](axera_cmm & c, int64_t last_cell) {
        ((int32_t *) c->vir)[0] = 0;
        ((int32_t *) c->vir)[1] = (int32_t) (last_cell / PG + 1);
        c->flush();
    };
    auto rows_in = [&](axera_cmm & ce, axera_cmm & ch, int T_, int base, int pad_from) {
        for (int r = 0; r < T_; ++r) {
            const int rr = base + std::min(r, pad_from);
            row_bf16(embd, rr, (ggml_bf16_t *) ce->vir + (size_t) r * H);
            row_bf16(hin, rr, (ggml_bf16_t *) ch->vir + (size_t) r * H);
        }
        ce->flush();
        ch->flush();
    };

    // The fused draft chain: one draft graph carries n_max placeholder tokens, so llama.cpp has already allocated
    // every cell the round writes.  The adapter runs the steps back to back: MTP block at the step's cell, argmax
    // draft head, token embedding gather for the next step.  The ids leave through the chain queue, so no sampler
    // and no per-step graph are built.
    const int     chain_n  = std::getenv("GGML_AXERA_MTP_CHAIN") && atoi(std::getenv("GGML_AXERA_MTP_CHAIN")) == 0
                                 ? 0 : axera::argmax_chain_n();
    const char *  align_env = std::getenv("GGML_AXERA_MTP_ALIGN_BATCH");
    const int     chain_pad = !align_env || atoi(align_env) != 0 ? 1 : 0;
    ggml_tensor * rlogits  = names.find("result_output");
    bool cpu_prefix_done = false;
    auto run_cpu_prefix = [&]() {
        if (!cpu_prefix_done && cpu_prefix >= 0) {
            cpu_prefix_done = true;
            cpu_compute(g, g->nodes, cpu_prefix, "mtp input (cpu)");
        }
    };
    if (chain_n >= 2 && chain_n <= 4 && T == chain_n + chain_pad && rlogits &&
        (rlogits->flags & GGML_TENSOR_FLAG_COMPUTE) &&
        man.has("lm_head.draft") && emb_mtp.k) {
        axera_timer thb("mtp chain: head bind");
        head.bind(man.get("lm_head"), rlogits->src[0]);
        if (!head.dk) {
            const std::string f  = man.dir + "/draft_vocab.i32";
            FILE *            fp = fopen(f.c_str(), "rb");
            GGML_ASSERT(fp);
            fseek(fp, 0, SEEK_END);
            const long fsz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            GGML_ASSERT(fsz > 0 && fsz % (long) sizeof(int32_t) == 0);
            std::vector<int32_t> draft_ids((size_t) fsz / sizeof(int32_t));
            GGML_ASSERT(fread(draft_ids.data(), sizeof(int32_t), draft_ids.size(), fp) == draft_ids.size());
            fclose(fp);
            axera_timer tb("init: draft head");
            head.bind_draft(man.get("lm_head.draft"), draft_ids);
        }
        if (head.dk && head.dargmax) {
            const char * chain_role = chain_n == 2 ? "mtp.chain2" : chain_n == 3 ? "mtp.chain" : nullptr;
            const bool use_static_chain = chain_role && man.has(chain_role) &&
                !(getenv("GGML_AXERA_MTP_CHAIN_STATIC") && atoi(getenv("GGML_AXERA_MTP_CHAIN_STATIC")) == 0) &&
                !(chain_n == 3 && getenv("GGML_AXERA_MTP_CHAIN3") && atoi(getenv("GGML_AXERA_MTP_CHAIN3")) == 0);
            if (!use_static_chain) {
                run_cpu_prefix();
            }
            if (use_static_chain) {
                axera_timer tchainall("mtp chain: total");
                const kernel & ck = man.get(chain_role);
                if (!mtp_chain_bound || mtp_chain_steps != chain_n) {
                    bind_mtp_chain(ck);
                    mtp_chain_steps = chain_n;
                }
                tsetup.stop();
                axera_timer thost("mtp chain: host in");
                GGML_ASSERT(itok && itok->type == GGML_TYPE_I32 && itok->data);
                const int32_t first_id = ((const int32_t *) itok->data)[0];
                *(int32_t *) chain_tok->vir = first_id;
                chain_tok->flush();
                row_bf16(hin, 0, (ggml_bf16_t *) chain_h->vir);
                chain_h->flush();
                const int32_t * pd = (const int32_t *) pos->data;
                for (int r = 0; r < chain_n; ++r) {
                    const int64_t c = cell_of(r);
                    ((int32_t *) chain_pos->vir)[r] = (int32_t) c;
                    ((int32_t *) chain_indptr->vir)[2 * r] = 0;
                    ((int32_t *) chain_indptr->vir)[2 * r + 1] = (int32_t) (c / PG + 1);
                    ((int32_t *) chain_loc->vir)[2 * r] = (int32_t) (c / PG);
                    ((int32_t *) chain_loc->vir)[2 * r + 1] = (int32_t) (c % PG);
                    ((int32_t *) chain_ntok->vir)[r] = 1;
                    for (int s = 0; s < 3; ++s) {
                        ((int32_t *) chain_pids->vir)[s * 3 + r] = mr_pos ? pd[std::min(s, 3) * T + r] : pd[r];
                    }
                }
                chain_pos->flush();
                chain_indptr->flush();
                chain_loc->flush();
                chain_ntok->flush();
                chain_pids->flush();
                thost.stop();
                {
                    axera_timer tb("mtp chain: one call");
                    mtp_chain.k->run(mtp_chain.in, mtp_chain.out, "mtp chain");
                }
                axera_timer tout("mtp chain: host out");
                chain_ids->invalidate(chain_ids->vir, chain_n * sizeof(int32_t));
                int32_t cid[3] = {};
                memcpy(cid, chain_ids->vir, chain_n * sizeof(int32_t));
                for (int r = 0; r < chain_n; ++r) {
                    chain_hn[r]->invalidate(chain_hn[r]->vir, H * sizeof(ggml_bf16_t));
                    if (hn->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        ggml_bf16_to_fp32_row((const ggml_bf16_t *) chain_hn[r]->vir,
                                              (float *) ((char *) hn->data + (size_t) r * hn->nb[1]), H);
                    }
                }
                if ((hn->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_backend_buffer_is_axera(hn->buffer)) {
                    ((ggml_backend_axera_buffer_context *) hn->buffer->context)->flush(hn->data, ggml_nbytes(hn));
                }
                float clv[3] = {};
                axera::argmax_chain_publish(cid, clv, chain_n);
                auto * dctx = (ggml_backend_axera_buffer_context *) rlogits->buffer->context;
                dctx->clean_p     = (float *) rlogits->data;
                dctx->clean_n     = ggml_nbytes(rlogits);
                dctx->clean_epoch = axera_graph_epoch;
                tchainall.stop();
                return GGML_STATUS_SUCCESS;
            }
            std::vector<int32_t> cid((size_t) chain_n);
            std::vector<float>   clv((size_t) chain_n);
            row_bf16(embd, 0, (ggml_bf16_t *) mtp1.e->vir);
            row_bf16(hin, 0, (ggml_bf16_t *) mtp1.h->vir);
            mtp1.e->flush();
            mtp1.h->flush();
            for (int r = 0; r < chain_n; ++r) {
                {
                    axera_timer thost("mtp chain: fills");
                    fill_pids(mtp1.pids, paxes, 1, r, 0);
                    fill_pos(mtp1.pos, 1, r, 0, kv, cell_of);
                    fill_loc(mtp1.loc, 1, r, 0, kv, cell_of);
                    set_ntok(mtp1.ntok, 1);
                    set_indptr(mtp1.indptr, cell_of(r));
                }
                {
                    axera_timer tb("mtp chain: block");
                    mtp1.c.k->run(mtp1.c.in, mtp1.c.out, "mtp chain");
                }
                mtp1.hnext->invalidate(mtp1.hnext->vir, H * sizeof(ggml_bf16_t));
                {
                    axera_timer th("mtp chain: head");
                    cid[(size_t) r] = head.draft_argmax_row((const ggml_bf16_t *) mtp1.hnext->vir,
                                                            &clv[(size_t) r]);
                }
                if (r + 1 < chain_n) {
                    *(int32_t *) EMBI->vir = cid[(size_t) r];
                    EMBI->flush(EMBI->vir, sizeof(int32_t));
                    axera_timer te("mtp chain: embed");
                    emb_mtp.k->run(emb_mtp.in, emb_mtp.out, "mtp chain embed");
                    memcpy(mtp1.h->vir, mtp1.hnext->vir, H * sizeof(ggml_bf16_t));
                    mtp1.h->flush();
                }
                if (hn->flags & GGML_TENSOR_FLAG_COMPUTE) {
                    ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtp1.hnext->vir,
                                          (float *) ((char *) hn->data + (size_t) r * hn->nb[1]), H);
                }
            }
            if ((hn->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_backend_buffer_is_axera(hn->buffer)) {
                ((ggml_backend_axera_buffer_context *) hn->buffer->context)->flush(hn->data, ggml_nbytes(hn));
            }
            axera::argmax_chain_publish(cid.data(), clv.data(), chain_n);
            // the head's rows are replaced by the chain's argmax picks; the graph's logits are not written
            auto * dctx = (ggml_backend_axera_buffer_context *) rlogits->buffer->context;
            dctx->clean_p     = (float *) rlogits->data;
            dctx->clean_n     = ggml_nbytes(rlogits);
            dctx->clean_epoch = axera_graph_epoch;
            return GGML_STATUS_SUCCESS;
        }
    }

    run_cpu_prefix();

    // The draft chain already wrote the accepted rows' KV when it produced them.  The catch-up block only recomputed
    // those rows from the target hidden, and the eight scenes showed no acceptance gain.  GGML_AXERA_MTP_NO_CATCHUP=0
    // restores the catch-up for an A/B.
    const char * no_catchup_env = std::getenv("GGML_AXERA_MTP_NO_CATCHUP");
    const bool   no_catchup     = !no_catchup_env || atoi(no_catchup_env) != 0;
    const bool   mtp_catchup    = !(T >= 2 && T <= 8) || !no_catchup;
    if (!mtp_catchup) {
        // no catch-up: the draft chain's KV is already at these cells, and its h_nextn output is not read
    } else if (T <= 8 || std::getenv("GGML_AXERA_MTP_T1")) {  // a draft step: row by row
        for (int r = 0; r < T; ++r) {
            {
                axera_timer thost("mtp host: fills (t1)");
                rows_in(mtp1.e, mtp1.h, 1, r, 0);
                fill_pids(mtp1.pids, paxes, 1, r, 0);
                fill_pos(mtp1.pos, 1, r, 0, kv, cell_of);
                fill_loc(mtp1.loc, 1, r, 0, kv, cell_of);
                set_ntok(mtp1.ntok, 1);
                set_indptr(mtp1.indptr, cell_of(r));
            }
            mtp1.c.k->run(mtp1.c.in, mtp1.c.out, "mtp t1");
            {
                axera_timer thost("mtp host: read h (t1)");
                mtp1.hnext->invalidate(mtp1.hnext->vir, H * sizeof(ggml_bf16_t));
                mtp1.hraw->invalidate(mtp1.hraw->vir, H * sizeof(ggml_bf16_t));
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtp1.hnext->vir, h.data() + (size_t) r * H, H);
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtp1.hraw->vir, hr.data() + (size_t) r * H, H);
            }
        }
    } else {
        const int P = (int) (mtpP.e->size / (H * sizeof(ggml_bf16_t)));
        GGML_ASSERT(P > 0 && P <= 256);
        for (int it = 0; it < T; it += P) {
            const int n = std::min(P, T - it);
            rows_in(mtpP.e, mtpP.h, P, it, n - 1);  // padded rows repeat the last valid row
            fill_pids(mtpP.pids, paxes, P, it, n - 1);
            fill_pos(mtpP.pos, P, it, n - 1, kv, cell_of);
            fill_loc(mtpP.loc, P, it, n - 1, kv, cell_of);
            set_ntok(mtpP.ntok, n);
            set_indptr(mtpP.indptr, cell_of(it + n - 1));
            mtpP.c.k->run(mtpP.c.in, mtpP.c.out, "mtp prompt");
            mtpP.hnext->invalidate(mtpP.hnext->vir, (size_t) n * H * sizeof(ggml_bf16_t));
            mtpP.hraw->invalidate(mtpP.hraw->vir, (size_t) n * H * sizeof(ggml_bf16_t));
            for (int r = 0; r < n; ++r) {
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtpP.hnext->vir + (size_t) r * H,
                                      h.data() + (size_t) (it + r) * H, H);
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtpP.hraw->vir + (size_t) r * H,
                                      hr.data() + (size_t) (it + r) * H, H);
            }
        }
    }

    if ((hn->flags & GGML_TENSOR_FLAG_COMPUTE) && mtp_catchup) {
        for (int r = 0; r < T; ++r) {
            memcpy((char *) hn->data + (size_t) r * hn->nb[1], h.data() + (size_t) r * H, H * sizeof(float));
        }
        if (ggml_backend_buffer_is_axera(hn->buffer)) {
            ((ggml_backend_axera_buffer_context *) hn->buffer->context)->flush(hn->data, ggml_nbytes(hn));
        }
    }
    ggml_tensor * logits = names.find("result_output");
    // an aligned catch-up batch asks for its last row's logits only to keep the draft graph's shape; its head is not
    // run, and the draft chain publishes the ids it needs through the argmax queue
    const bool catchup_no_head = T >= 2 && T <= 8 && axera::argmax_chain_n() == 0;
    if (logits && logits->ne[1] > 0 && (logits->flags & GGML_TENSOR_FLAG_COMPUTE) && !catchup_no_head) {
        head.bind(man.get("lm_head"), logits->src[0]);
        if (T == 1 && man.has("lm_head.draft")) {
            if (!head.dk) {
                const std::string f  = man.dir + "/draft_vocab.i32";
                FILE *            fp = fopen(f.c_str(), "rb");
                GGML_ASSERT(fp);
                // the vocabulary is the file's, not the kernel's output shape: an argmax draft head has no full row
                fseek(fp, 0, SEEK_END);
                const long fsz = ftell(fp);
                fseek(fp, 0, SEEK_SET);
                GGML_ASSERT(fsz > 0 && fsz % (long) sizeof(int32_t) == 0);
                std::vector<int32_t> ids((size_t) fsz / sizeof(int32_t));
                GGML_ASSERT(fread(ids.data(), sizeof(int32_t), ids.size(), fp) == ids.size());
                fclose(fp);
                axera_timer tb("init: draft head");
                head.bind_draft(man.get("lm_head.draft"), ids);
            }
            head.draft = true;
            const std::vector<char> normed(T, 1);  // (the draft kernel projects the MTP shared-head norm)
            axera_timer th("mtp head (draft)");
            head.run(g, names, h, T, &normed);
        } else {
            if (!head.bind_combined(man.get("lm_head"), logits->src[0])) {
                GGML_LOG_ERROR("axera qwen35_moe_sgl: the MTP head is not a combined lm_head\n");
                return GGML_STATUS_FAILED;
            }
            if (man.has("lm_head.verify")) {
                head.bind_combined4(man.get("lm_head.verify"), logits->src[0]);
            }
            axera_timer th("mtp head (multi)");
            head.run_combined(g, names, hr, T, nullptr, nullptr);
        }
    }
    return GGML_STATUS_SUCCESS;
}

}  // namespace

std::shared_ptr<model> make_qwen35_moe_sgl(const manifest & m) {
    return std::make_shared<qwen35_moe_sgl>(m);
}

}  // namespace axera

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
constexpr size_t META_INDPTR = 0, META_LASTLEN = 8, META_CLOC = 12, META_VALID = 20, META_BYTES = 24;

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
    std::vector<axera_io_buffer> in, out;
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
    call                             ver;  // role decode.verify: four rows, one rank-1 delta per row
    call                             app;  // role gdn.apply: advance the recurrent state by accepted deltas
    axera_cmm                        VX, VOUT, VPOSN, VPIDS, VINDPTR, VLOC, VNT, VNPREV, VST0, VROUTE;
    axera_cmm                        VDELTA[2][3];  // u / k / g per verification set
    axera_cmm                        VSNAP[2][3];   // q / k / v Conv history per verification set
    std::vector<uint8_t>             conv_entry;    // Conv state before the latest verify (j = 0)
    bool                             conv_entry_valid = false;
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
    int                       ver_rows = 0;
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
    axera_io_buffer slice(const std::string & bank, int idx, uint32_t bytes) {
        const axera_cmm & c = B(bank);
        const size_t      n = bank.find("state_in") != std::string::npos ? 3 * NB : NB;
        const size_t      z = logical(bank);
        if (!z || z % n || z / n != bytes) {
            GGML_ABORT("axera qwen35_moe_sgl: slice(%s) idx=%d n=%zu size=%zu bytes=%u\n", bank.c_str(), idx, n, z,
                       bytes);
        }
        return axera_io(c.get(), (char *) c->map() + (size_t) idx * bytes, bytes);
    }
    // a sub-field (e.g. the first FP32 scale) of a bank's per-block row
    axera_io_buffer part(const std::string & bank, int idx, uint32_t bytes) {
        const axera_cmm & c = B(bank);
        const size_t      n = bank.find("state_in") != std::string::npos ? 3 * NB : NB;
        const size_t      z = logical(bank);
        if (!z || z % n || z / n < bytes) {
            GGML_ABORT("axera qwen35_moe_sgl: part(%s) idx=%d n=%zu size=%zu bytes=%u\n", bank.c_str(), idx, n, z,
                       bytes);
        }
        return axera_io(c.get(), (char *) c->map() + (size_t) idx * (z / n), bytes);
    }
    // the paged KV of attention layer j: entry j of the shared pool b3_kv, or its own pool (inputs b3_kv<j>)
    std::vector<axera_cmm> KVL;
    int                    kv_pages = 0;
    int64_t                kv_cells = 0;
    int                    kv_total_pages = 0;
    size_t                 kv_page_b = 0;
    bool                   kv_split = false;
    axera_io_buffer  kv_io(int j, uint32_t bytes) {
        if (KVL.empty()) {
            return slice("b3_kv", j, bytes);
        }
        return axera_io(KVL.at(j).get(), KVL[j]->map(), bytes);  // (the kernel touches only the pages up to the history)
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
    axera_io_buffer state_io(const std::string & name);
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
    void         write_out_rows(int64_t first, int n, const float * src);
    void         prewarm(ggml_cgraph * g) override;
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
                    if (axera::rt::copy_backend()) {
                        memset(banks[d.name]->map(), 0, banks[d.name]->size);
                        banks[d.name]->sync_to_device();  // fresh CMM is zero; an AXCL allocation is not
                    }
                }
                continue;
            }
            axera_cmm &       c = banks[d.name] = axera_cmm_alloc_raw(d.bytes);
            const std::string n = mt[3];
            if (n == "state_in" || n == "q_conv_state_in" || n == "k_conv_state_in" || n == "v_conv_state_in" ||
                n == "kv") {
                if (axera::rt::copy_backend()) {
                    memset(c->map(), 0, c->size);
                    c->sync_to_device();
                }
                continue;  // the state pools: zero
            }
            if (n == "cos_sin_cache") {  // [positions][cos | sin of ROT / 2] f32
                const int64_t P = d.shape[1], R = d.shape[2] / 2;
                GGML_ASSERT((size_t) R == rp.inv_freq.size() && d.dtype == 3);
                memset(c->map(), 0, c->size);  // raw allocation: zero the alignment tail (this bank is not in the batch)
                for (int64_t q = 0; q < P; ++q) {
                    for (int64_t i = 0; i < R; ++i) {
                        const double th = (double) q * rp.freq_scale * rp.inv_freq[i];
                        ((float *) c->map())[q * 2 * R + i]     = (float) std::cos(th);
                        ((float *) c->map())[q * 2 * R + R + i] = (float) std::sin(th);
                    }
                }
                c->sync_to_device();
                continue;
            }
            GGML_ASSERT(d.shape[0] == NB && d.bytes % NB == 0);
        }
        // The state / KV pools need zeroes and the weight banks would otherwise be zeroed one at a time before the
        // fill overwrites them. Zero all banks in parallel once; the fill's final pass does the only cache flush.
        std::vector<axera_cmm *> bv;
        bv.reserve(banks.size());
        for (auto & [n, c] : banks) {
            if (n.find("cos_sin_cache") == std::string::npos) {  // already generated above
                bv.push_back(&c);
            }
        }
        axera_timer tz("fill: alloc (zero)");
        axera_host_pool().run((int64_t) bv.size(), [&](int64_t i) { memset((*bv[i])->map(), 0, (*bv[i])->size); });
    }
    auto slot = [&](const std::string & n, int b) -> uint8_t * {
        if (!banks.count(n) || !bank_n.count(n)) {
            GGML_ABORT("axera qwen35_moe_sgl: bank %s is not in the decode ABI\n", n.c_str());
        }
        const axera_cmm & c = banks.at(n);
        const size_t      bb = bank_n.at(n) / NB;
        GGML_ASSERT(bb * NB == bank_n.at(n));
        return (uint8_t *) c->map() + (size_t) b * bb;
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

    axera_timer tl("fill: layers");
    for (int b = 0; b < NB; ++b) {
        for (int phase = 0; phase < 4; ++phase) {
            const int         il = 4 * b + phase;
            const std::string pa = "b" + std::to_string(phase) + "_attn_";
            const std::string pm = "b" + std::to_string(phase) + "_moe_";
            read.clear();
            if (phase < 3) {  // gated delta net
                put(pa + "input_norm_w", b, f32_once(T(il, "attn_norm.weight")));
                const ggml_tensor * qkv = T(il, "attn_qkv.weight");
                GGML_ASSERT(qkv->ne[0] % 16 == 0 && qkv->ne[1] == 2048 + 2048 + 4096);
                const std::vector<int64_t> vr = head_rows(4096);
                put_nv(pa, "w_q", qkv, 0, 2048, b, 0, 0, nullptr, nullptr, "", "", 0);
                put_nv(pa, "w_k", qkv, 2048, 2048, b, 0, 0, nullptr, nullptr, "", "", 2048);
                put_nv(pa, "w_v", qkv, 4096, 4096, b, 0, 0, &vr, nullptr, "", "", 4096);
                if (!keep) {
                    axera_drop_mapped(qkv);
                }
                {
                    const ggml_tensor * w = T(il, "attn_gate.weight");
                    const std::vector<int64_t> m = head_rows(ggml_nrows(w));
                    put_nv(pa, "w_z", w, 0, ggml_nrows(w), b, 0, 0, &m);
                }
                for (const auto & [base, g] : { std::pair<const char *, const char *>{ "w_a", "ssm_alpha.weight" },
                                                { "w_b", "ssm_beta.weight" } }) {
                    const ggml_tensor * w = T(il, g);
                    const std::vector<int64_t> m = head_rows(ggml_nrows(w));
                    put_nv(pa, base, w, 0, ggml_nrows(w), b, 0, 0, &m);
                }
                {
                    const ggml_tensor * w = T(il, "ssm_out.weight");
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
                    const ggml_tensor * w = T(il, g);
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
                const ggml_tensor * g = T(il, "ffn_gate_exps.weight");
                const ggml_tensor * u = T(il, "ffn_up_exps.weight");
                const ggml_tensor * d = T(il, "ffn_down_exps.weight");
                GGML_ASSERT(g->ne[0] == u->ne[0] && g->ne[1] == u->ne[1] && g->ne[2] == u->ne[2]);
                const int64_t F = g->ne[1], E = g->ne[2];
                // one pool job over the experts (each expert's rows then copy in line): a job per expert would wake
                // every worker 3 * E times a layer for a few hundred kilobytes each
                const std::string sg = pm + "w_scale_gate", zg = pm + "w_scale2_gate";
                axera_host_pool().run(E, [&](int64_t e) {
                    put_nv(pm, "w_gate", g, e * F, F, b, e * 2 * F, e * 2, nullptr, nullptr, sg, zg, e);
                    put_nv(pm, "w_gate", u, e * F, F, b, e * 2 * F + F, e * 2 + 1, nullptr, nullptr, sg, zg, e);
                });
                if (!keep) {
                    axera_drop_mapped(g);
                    axera_drop_mapped(u);
                }
                const int64_t Rd = d->ne[1], Ed = d->ne[2];
                const std::string sd = pm + "w_scale_down", zd = pm + "w_scale2_down";
                axera_host_pool().run(Ed, [&](int64_t e) {
                    put_nv(pm, "w_down", d, e * Rd, Rd, b, e * Rd, e, nullptr, nullptr, sd, zd, e);
                });
                if (!keep) {
                    axera_drop_mapped(d);
                }
            }
            for (const char * n : { "gate", "up", "down" }) {
                const std::string g = std::string("ffn_") + n + "_shexp.weight";
                const ggml_tensor * w = T(il, g);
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
    {
        axera_timer tf("fill: flush");
        for (auto & [n, c] : banks) {
            c->sync_to_device();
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
        ((float *) ONES->map())[i] = 1.0f;
    }
    ONES->sync_to_device();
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
    kv_pages             = NP;
    kv_total_pages       = NP;
    kv_page_b            = page_kv;
    kv_split             = split;
    KVL.clear();
    if (split) {
        kv_pages = llm_kv_pages(NP, PG);
        for (int j = 0; j < NB; ++j) {
            GGML_ASSERT(logical("b3_kv" + std::to_string(j)) == (size_t) NP * page_kv);
            KVL.push_back(axera_cmm_alloc((size_t) kv_pages * page_kv));
            memset(KVL[j]->map(), 0, KVL[j]->size);
            KVL[j]->sync_to_device();
        }
        GGML_LOG_INFO("axera qwen35_moe_sgl: KV pools of %d of the kernels' %d pages (%lld cells), %.2f GiB\n", kv_pages, NP,
                      (long long) kv_pages * PG, NB * (double) kv_pages * page_kv / 1073741824.0);
    }
    kv_cells = (int64_t) kv_pages * PG;
    DX      = axera_cmm_alloc(dk.in_bytes("x"));
    DA      = axera_cmm_alloc(dk.in_bytes("attention"));
    DOUT    = axera_cmm_alloc(dk.out_bytes("output"));
    DPOS    = axera_cmm_alloc(dk.in_bytes("position_ids"));
    INDICES = axera_cmm_alloc((size_t) NP * sizeof(int32_t));
    PX      = axera_cmm_alloc((size_t) WN * H * sizeof(ggml_bf16_t));
    PA      = axera_cmm_alloc((size_t) WN * H * sizeof(ggml_bf16_t));
    XB      = axera_cmm_alloc((size_t) WN * H * sizeof(ggml_bf16_t));
    POS     = axera_cmm_alloc((size_t) WN * ak.in_bytes("position_ids") / PG);
    META    = axera_cmm_alloc_nc(32);  // host-written scalars: the NPU sees each write without a cache flush
    AX      = (int) (ak.in_bytes("position_ids") / (PG * sizeof(int32_t)));
    GPT     = axera_cmm_alloc((size_t) AX * 128 * sizeof(int32_t));
    PBIG    = axera_cmm_alloc((size_t) AX * WN * sizeof(int32_t));
    GGML_ASSERT((AX == 1 || AX == 3) && (int64_t) NP * PG == man.context && dk.in_bytes("indices") == INDICES->size);
    for (int i = 0; i < NP; ++i) {
        ((int32_t *) INDICES->map())[i] = i;
    }
    INDICES->sync_to_device();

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
                c.in.push_back(axera_io(META.get(), (char *) META->map() + META_INDPTR, d.bytes));
            } else if (n == "last_page_len") {
                c.in.push_back(axera_io(META.get(), (char *) META->map() + META_LASTLEN, d.bytes));
            } else if (n == "cache_location") {
                c.in.push_back(axera_io(META.get(), (char *) META->map() + META_CLOC, d.bytes));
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
        return axera_io(META.get(), (char *) META->map() + off, bytes);
    };
    auto state_second = [&](const std::string & in, int il, uint32_t bytes) {
        const axera_cmm & s2 = in == "state_in" ? ST2 : in == "q_conv_state_in" ? CQ2 : in == "k_conv_state_in" ? CK2 : CV2;
        return axera_io(s2.get(), (char *) s2->map() + (size_t) ord[il] * bytes, bytes);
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

    // verification (role decode.verify): four rows' positions, the entry state, the accepted-delta
    // prologue, one rank-1 delta per row, and the small Conv history snapshots
    ver = {};
    if (man.has("decode.verify")) {
        const kernel & vk = man.get("decode.verify");
        for (const auto & d : vk.desc->in) {
            if (d.name.rfind("b3_kv", 0) == 0 && d.dtype != kv_dtype) {
                GGML_ABORT("axera qwen35_moe_sgl: decode.verify's KV dtype does not match the decode kernel\n");
            }
        }
        const int vrows = (int) (vk.in_bytes("positions") / sizeof(int32_t));
        GGML_ASSERT(vrows >= 2 && vrows <= 4 && vk.in_bytes("x") == vrows * H * sizeof(ggml_bf16_t) &&
                    vk.out_bytes("output") == vrows * H * sizeof(ggml_bf16_t) && vk.in_bytes("ntok") == sizeof(int32_t));
        VX      = axera_cmm_alloc(vk.in_bytes("x"));
        VOUT    = axera_cmm_alloc(vk.out_bytes("output"));
        VPOSN   = axera_cmm_alloc(vk.in_bytes("positions"));
        VPIDS   = axera_cmm_alloc(vk.in_bytes("position_ids"));
        VINDPTR = axera_cmm_alloc(vk.in_bytes("indptr"));
        VLOC    = axera_cmm_alloc(vk.in_bytes("cache_location"));
        VNT     = axera_cmm_alloc(vk.in_bytes("ntok"));
        VNPREV  = axera_cmm_alloc(vk.in_bytes("nprev"));
        VST0    = axera_cmm_alloc(logical(STATE_BANK[0]));
        GGML_ASSERT(vk.in_bytes("indices") == INDICES->size);
        GGML_ASSERT(vk.in_bytes("du") == vk.in_bytes("pu") && vk.in_bytes("dk") == vk.in_bytes("pk") &&
                    vk.in_bytes("dg") == vk.in_bytes("pg"));
        static const char * DN[3] = { "du", "dk", "dg" };
        static const char * SN[3] = { "cqsnap", "cksnap", "cvsnap" };
        for (auto & set : VSNAP) {
            for (int k = 0; k < 3; ++k) {
                set[k] = axera_cmm_alloc(vk.in_bytes(SN[k]));
                GGML_ASSERT(vk.in_bytes(SN[k]) == vrows * logical(STATE_BANK[k + 1]));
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
            } else if (n.rfind("b3_kv", 0) == 0) {
                ver.in.push_back(kv_io(std::stoi(n.substr(5)), d.bytes));
            } else if (n == "route_debug") {
                if (!VROUTE) {
                    VROUTE = axera_cmm_alloc(d.bytes);
                }
                ver.in.push_back(axera_io(VROUTE, d.bytes));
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

        app = {};
        GGML_ASSERT(man.has("gdn.apply") && "decode.verify needs the gdn.apply delta kernel");
        const kernel & ak = man.get("gdn.apply");
        GGML_ASSERT(ak.in_bytes("state_in") == logical(STATE_BANK[0]) &&
                    ak.out_bytes("state_out") == logical(STATE_BANK[0]) && ak.in_bytes("nprev") == sizeof(int32_t));
        GGML_ASSERT(ak.in_bytes("pu") == vk.in_bytes("pu") && ak.in_bytes("pk") == vk.in_bytes("pk") &&
                    ak.in_bytes("pg") == vk.in_bytes("pg"));
        app.k = &ak;
        for (const auto & d : ak.desc->in) {
            const std::string & n = d.name;
            const axera_cmm *   b = n == "state_in" ? &B(STATE_BANK[0]) : n == "nprev" ? &VNPREV :
                                    n == "pu" ? &VDELTA[0][0] : n == "pk" ? &VDELTA[0][1] : n == "pg" ? &VDELTA[0][2] : nullptr;
            if (!b) {
                GGML_ABORT("axera qwen35_moe_sgl: gdn.apply: unexpected input %s\n", n.c_str());
            }
            app.in.push_back(axera_io(*b, d.bytes));
        }
        for (const auto & d : ak.desc->out) {
            GGML_ASSERT(d.name == "state_out");
            app.out.push_back(axera_io(B(STATE_BANK[0]), d.bytes));
        }
        conv_entry.resize((size_t) (logical(STATE_BANK[1]) + logical(STATE_BANK[2]) + logical(STATE_BANK[3])));
        bind_state();
    }
    state_image_b = 0;
    for (int k = 0; k < 4; ++k) {
        state_image_b += B(STATE_BANK[k])->size;
        // The prefill calls are bound to these two allocations for the whole run; states_swap only moves the
        // unique_ptrs between B() and the spare set, so parity -> allocation stays fixed and a deferred image can be
        // taken from the set the kernel read even after later swaps.
        state_set[k][0] = B(STATE_BANK[k]).get();
        state_set[k][1] = (k == 0 ? ST2 : k == 1 ? CQ2 : k == 2 ? CK2 : CV2).get();
    }
    ver_rows = ver.k ? (int) (ver.k->in_bytes("positions") / sizeof(int32_t)) : 0;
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
        auto rebind = [&](std::vector<axera_io_buffer> & v) {
            for (auto & io : v) {
                const char * p = (const char *) io.pVirAddr;
                if (p >= (const char *) a->map() && p < (const char *) a->map() + a->size) {
                    io = axera_io(b, (char *) b->map() + (p - (const char *) a->map()), io.nSize);
                } else if (p >= (const char *) b->map() && p < (const char *) b->map() + b->size) {
                    io = axera_io(a, (char *) a->map() + (p - (const char *) b->map()), io.nSize);
                }
            }
        };
        rebind(dec.in);
        if (ver.k) {
            rebind(ver.in);
            rebind(app.in);
            rebind(app.out);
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
    GGML_ASSERT(app.k && delta_set >= 0 && delta_set < 2);
    axera_timer ta("gdn delta apply");
    bind_deltas(app, -1, delta_set);
    *(int32_t *) VNPREV->map() = delta_n;
    VNPREV->sync_to_device();
    app.k->run(app.in, app.out, "gdn apply");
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
        axera_cmm & pool  = B(STATE_BANK[k + 1]);
        const size_t bytes = logical(STATE_BANK[k + 1]);
        const void * src = conv_entry.data() + o;
        if (accepted > 0) {
            void * p = (char *) VSNAP[conv_set][k]->map() + (size_t) (accepted - 1) * bytes;
            VSNAP[conv_set][k]->sync_from_device(p, bytes);
            src = p;
        }
        memcpy(pool->map(), src, bytes);
        pool->sync_to_device(pool->map(), bytes);
        o += bytes;
    }
    conv_entry_valid = false;
    conv_set         = -1;
    conv_n           = 0;
}

axera_io_buffer qwen35_moe_sgl::state_io(const std::string & name) {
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
    c.verify_rows     = ver_rows;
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
        pool->sync_from_device(pool->map(), bytes);
        memcpy(dst + o, pool->map(), bytes);
        o += bytes;
    }
    GGML_ASSERT(o == state_image_b);
    state_dirty = true;
}

// src == nullptr: the zero state. CMM starts zero, so a second sequence only pays the memset after a state was used.
void qwen35_moe_sgl::seq_state_load(const uint8_t * src) {
    axera_timer tl("state load");
    delta_n          = 0;
    delta_live       = false;
    delta_set        = -1;
    conv_entry_valid = false;
    conv_set         = -1;
    conv_n           = 0;
    deferred_valid   = false;
    if (!src) {
        if (state_dirty) {
            axera_timer tl("state zero");
            for (const char * n : { "b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in" }) {
                memset(B(n)->map(), 0, B(n)->size);
                B(n)->sync_to_device();
            }
        }
        state_dirty = false;
    } else {
        size_t o = 0;
        for (const char * n : { "b0_attn_state_in", "b0_attn_q_conv_state_in", "b0_attn_k_conv_state_in", "b0_attn_v_conv_state_in" }) {
            axera_cmm &  pool  = B(n);
            const size_t bytes = pool->size;
            memcpy(pool->map(), src + o, bytes);
            pool->sync_to_device(pool->map(), bytes);
            o += bytes;
        }
        GGML_ASSERT(o == state_image_b);
        state_dirty = true;
    }
    // The image went into the current set (state_parity tracks which prefill binding reads it; do not reset it).
    dec_state_dirty = true;
}

bool qwen35_moe_sgl::seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) {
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
    prefill(c0, n, xb, xf, xf_nb1, toks, p4, call_h.data(), call_rows);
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
    (void) batch_row;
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
        c->sync_from_device(c->map(), c->size);
        memcpy(dst + o, c->map(), c->size);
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
    if (!verify(c, (const ggml_bf16_t *) xr, p4, n)) {
        return false;
    }
    write_out_rows(batch_row0, n, ver_h.data());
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
    const int    saved_delta_set  = delta_set;
    const int    saved_delta_n    = delta_n;
    const bool   saved_delta_live = delta_live;
    const int    saved_conv_set   = conv_set;
    const int    saved_conv_n     = conv_n;
    const bool   saved_conv_valid = conv_entry_valid;
    axera_cmm &  state            = B(STATE_BANK[0]);
    const size_t sb               = logical(STATE_BANK[0]);
    state->sync_from_device(state->map(), sb);
    memcpy(VST0->map(), state->map(), sb);

    delta_set  = saved_conv_set;
    delta_n    = k;
    delta_live = k > 0;
    materialize_deltas();
    restore_conv(k);
    seq_state_save(dst);

    memcpy(state->map(), VST0->map(), sb);
    state->sync_to_device(state->map(), sb);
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
        (*kvd_src[j].first)->sync_from_device(src, kv_page_b);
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

size_t qwen35_moe_sgl::state_size(uint32_t flags) const {
    if (!kv_page_b || !banks.count("b0_attn_state_in") || !seq) {
        return 0;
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
                kvd_src.emplace_back(&c, (char *) c->map() + (kv_split ? 0 : (size_t) j * kv_total_pages * kv_page_b));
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
                c->sync_from_device(c->map(), page_n);
                memcpy(p, c->map(), page_n);
                p += page_n;
            }
        } else {
            const axera_cmm & c = B("b3_kv");
            for (int j = 0; j < NB; ++j) {
                char * src = (char *) c->map() + (size_t) j * kv_total_pages * kv_page_b;
                c->sync_from_device(src, page_n);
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
                char * d = (char *) c->map() + ((kv_split ? 0 : (size_t) j * kv_total_pages) + pg) * kv_page_b;
                memcpy(d, p + ((size_t) j * h.nkv_pages + pg) * kv_page_b, kv_page_b);
                c->sync_to_device(d, kv_page_b);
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
    conv_entry_valid = false;
    conv_set         = -1;
    conv_n           = 0;
    dec_state_dirty  = true;
    state_dirty      = true;
    deferred_valid   = false;
    return (size_t) (p - (const char *) src);
}

// T (2 - 4) consecutive tokens from cell c0 through the verification kernel. The recurrent state stays in its pool at
// the entry cell; the accepted prefix is folded in by the next call. The hidden rows of all T rows land in ver_h.
bool qwen35_moe_sgl::verify(int64_t c0, const ggml_bf16_t * xb, const int32_t * pb, int T) {
    kv_touch((size_t) (c0 / PG), (size_t) ((c0 + T + PG - 1) / PG) + KVD_MARGIN);
    GGML_ASSERT(ver.k && T >= 1 && T <= ver_rows);
    {
        axera_timer tc("conv save");
        size_t      o = 0;
        for (int k = 0; k < 3; ++k) {
            axera_cmm &  pool  = B(STATE_BANK[k + 1]);
            const size_t bytes = logical(STATE_BANK[k + 1]);
            pool->sync_from_device(pool->map(), bytes);
            memcpy(conv_entry.data() + o, pool->map(), bytes);
            o += bytes;
        }
        conv_entry_valid = true;
    }
    memset(VX->map(), 0, VX->size);
    memcpy(VX->map(), xb, (size_t) T * H * sizeof(ggml_bf16_t));
    VX->sync_to_device();
    auto * pos = (int32_t *) VPOSN->map();
    auto * pid = (int32_t *) VPIDS->map();
    auto * loc = (int32_t *) VLOC->map();
    const int rows = (int) (ver.k->in_bytes("positions") / sizeof(int32_t));
    const int axes = (int) (ver.k->in_bytes("position_ids") / (rows * sizeof(int32_t)));
    GGML_ASSERT(rows >= 2 && rows <= 4 && T >= 1 && T <= rows && axes >= 1 && axes <= 4);
    for (int r = 0; r < rows; ++r) {
        const int     rr = std::min(r, T - 1);
        const int64_t c  = c0 + rr;
        pos[r]           = (int32_t) c;
        for (int s = 0; s < axes; ++s) {
            pid[s * rows + r] = pb[(size_t) rr * 4 + std::min(s, 3)];
        }
        loc[2 * r]     = (int32_t) (c / PG);
        loc[2 * r + 1] = (int32_t) (c % PG);
    }
    const int64_t np = (c0 + T + PG - 1) / PG;
    GGML_ASSERT(np * PG <= man.context);
    ((int32_t *) VINDPTR->map())[0] = 0;
    ((int32_t *) VINDPTR->map())[1] = (int32_t) np;
    *(int32_t *) VNT->map()         = T;
    for (const axera_cmm * b : { &VPOSN, &VPIDS, &VLOC, &VINDPTR, &VNT }) {
        (*b)->sync_to_device();
    }
    const int stale    = delta_set >= 0 ? delta_set : 0;
    const int set      = 1 - (delta_live ? delta_set : stale);
    const int prev_set = delta_live ? delta_set : stale;
    static const char * SN[3] = { "cqsnap", "cksnap", "cvsnap" };
    bind_deltas(ver, set, prev_set);
    for (int k = 0; k < 3; ++k) {
        ver.in[ver.k->input(SN[k])] = axera_io(VSNAP[set][k], ver.k->in_bytes(SN[k]));
    }
    *(int32_t *) VNPREV->map() = delta_n;
    VNPREV->sync_to_device();
    ver.out[ver.k->output("output")] = axera_io(VOUT, ver.k->out_bytes("output"));
    {
        axera_timer tl("layers (verify)");
        ver.k->run(ver.in, ver.out, "verify");
    }
    VOUT->sync_from_device(VOUT->map(), (size_t) T * H * sizeof(ggml_bf16_t));
    ver_h.resize((size_t) T * H);
    for (int r = 0; r < T; ++r) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) VOUT->map() + (size_t) r * H, ver_h.data() + (size_t) r * H, H);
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
    const int64_t pages          = (hist + PG - 1) / PG;
    ((int32_t *) ((char *) META->map() + META_INDPTR))[0] = 0;
    ((int32_t *) ((char *) META->map() + META_INDPTR))[1] = (int32_t) pages;
    *(int32_t *) ((char *) META->map() + META_LASTLEN)    = (int32_t) (pages ? hist - (pages - 1) * PG : 0);
    ((int32_t *) ((char *) META->map() + META_CLOC))[0]   = (int32_t) (write_cell / PG);
    ((int32_t *) ((char *) META->map() + META_CLOC))[1]   = (int32_t) (write_cell % PG);
}

// One row of the token embedding as bf16: from the NPU table's host-visible copy when it exists, else converted from
// the GGUF table (the same conversion embw_make() does, so both give the same row).
void qwen35_moe_sgl::embed_row(int64_t id, ggml_bf16_t * dst) const {
    if (EMBW) {
        memcpy(dst, (const ggml_bf16_t *) EMBW->map() + (size_t) id * H, H * sizeof(ggml_bf16_t));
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
    EMBW = axera_cmm_alloc(wb);
    if (tok_w->type == GGML_TYPE_BF16 && ggml_is_contiguous(tok_w) && ggml_nbytes(tok_w) == wb) {
        memcpy(EMBW->map(), tok_w->data, wb);
    } else {
        axera_for_rows_f32(tok_w, [&](int64_t r, const float * row) {
            ggml_fp32_to_bf16_row(row, (ggml_bf16_t *) EMBW->map() + (size_t) r * H, H);
        });
    }
    EMBW->sync_to_device();
    emb4k.in[emb4k.k->input("weight")] = axera_io(EMBW, EMBW->size);
    emb1.in[emb1.k->input("weight")]   = axera_io(EMBW, EMBW->size);
}

// n token ids (1 .. 4096) through the 4096-row gather; the pad rows repeat the last id, the caller reads only its n
void qwen35_moe_sgl::embed_tokens(const int32_t * toks, int n) {
    GGML_ASSERT(emb && n > 0 && n <= WN);
    if (!EMBW) {  // no NPU table (it exists once MTP runs): the n rows on the host workers, straight into the chunk input
        axera_timer te("token embedding (cpu)");
        auto *      xb = (ggml_bf16_t *) XB->map();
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
            XB->sync_to_device(xb + (size_t) c * per * H, (size_t) per * H * sizeof(ggml_bf16_t));
        });
        return;
    }
    auto * ti = (int32_t *) EMBI->map();
    for (int i = 0; i < WN; ++i) {
        ti[i] = toks[std::min(i, n - 1)];
    }
    EMBI->sync_to_device();
    axera_timer te("token embedding");
    emb4k.k->run(emb4k.in, emb4k.out, "token embedding (prefill)");
}

// prefill pages from cell c0 (a page's first): n rows x [n][H] bf16 (x) or f32 (xf, xf_nb1 bytes per row), their
// positions p4 [n][4]; the hidden states of the requested rows into the compact h (one [H] row per out_rows entry)
void qwen35_moe_sgl::prefill(int64_t c0, int n, const ggml_bf16_t * x, const float * xf, size_t xf_nb1,
                             const int32_t * toks, const int32_t * p4, float * h,
                             const std::vector<int> & out_rows) {
    GGML_ASSERT(c0 % PG == 0 && c0 + n <= kv_cells);
    kv_touch((size_t) (c0 / PG), (size_t) ((c0 + n + PG - 1) / PG) + KVD_MARGIN);
    GGML_ASSERT((x != nullptr) + (xf != nullptr) + (toks != nullptr) == 1);
    const size_t xr = (size_t) H * sizeof(ggml_bf16_t);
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
                                          (ggml_bf16_t *) XB->map() + (size_t) i * H, H);
                });
            } else {
                memcpy(XB->map(), x + (size_t) r0 * H, (size_t) live * xr);
            }
            if (!toks) {
                memset((ggml_bf16_t *) XB->map() + (size_t) live * H, 0, (size_t) (WN - live) * xr);
                XB->sync_to_device();
            }
        }
        {  // every page's positions once, in its kernel layout; a page then only moves the pointer
            axera_timer tpos("prefill: positions");
            auto * pp = (int32_t *) POS->map();
            const size_t page_ints = (size_t) AX * PG;
            const int pages_live = (live + PG - 1) / PG;
            for (int r = 0; r < pages_live * PG; ++r) {
                for (int a = 0; a < AX; ++a) {
                    pp[(size_t) (r / PG) * page_ints + (size_t) a * PG + r % PG] =
                        r < live ? p4[(size_t) r * 4 + a] : 0;
                }
            }
            POS->sync_to_device(POS->map(), (size_t) pages_live * page_ints * sizeof(int32_t));
            const int full_rows = live - live % PG;
            if (full_rows == 3840 || full_rows == 4096) {
                auto * bp = (int32_t *) PBIG->map();
                for (int r = 0; r < full_rows; ++r) {
                    for (int a = 0; a < AX; ++a) {
                        bp[(size_t) a * full_rows + r] = p4[(size_t) r * 4 + a];
                    }
                }
                PBIG->sync_to_device(PBIG->map(), (size_t) AX * full_rows * sizeof(int32_t));
            }
            const int tail_live = live % PG;
            if (tail_live > 0 && tail_live <= 128 && man.has("prefill.attn128")) {
                auto * tp = (int32_t *) GPT->map();
                for (int r = 0; r < 128; ++r) {
                    for (int a = 0; a < AX; ++a) {
                        tp[(size_t) a * 128 + r] = r < tail_live ? p4[(size_t) (r0 + live - tail_live + r) * 4 + a] : 0;
                    }
                }
                GPT->sync_to_device();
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
        for (int il = 0; il < L; ++il) {
            const bool gdn = il % 4 != 3;
            call *     big  = full == 4096 ? &pre_big4096[chunk_par][il] :
                              full == 3840 ? &pre_big3840[chunk_par][il] : nullptr;
            const bool big_run = big && big->k != nullptr;
            int        s0      = 0;
            int        par     = chunk_par;
            if (big_run) {
                const axera_cmm & src = il == 0 ? XB : PX;
                big->in[big->ix] = axera_io(src.get(), (char *) src->map(), big->k->in_bytes("x"));
                if (big->ires >= 0) {
                    big->out[big->ires] = axera_io(PA.get(), (char *) PA->map(), big->k->out_bytes("residual_out"));
                }
                if (big->iout >= 0) {
                    big->out[big->iout] = axera_io(PA.get(), (char *) PA->map(), big->k->out_bytes("output"));
                }
                if (!gdn) {
                    paging(cell, cell);
                    META->sync_to_device(META->map(), META_BYTES);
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
                pc.in[pc.ix] = axera_io(src.get(), (char *) src->map() + (size_t) s * xr, tail_call ? pc.k->in_bytes("x") : (uint32_t) (PG * xr));
                if (gdn) {
                    pc.out[pc.ires] = axera_io(PA.get(), (char *) PA->map() + (size_t) s * xr,
                                               tail_call ? pc.k->out_bytes("residual_out") : (uint32_t) (PG * xr));
                } else {
                    pc.out[pc.iout] = axera_io(PA.get(), (char *) PA->map() + (size_t) s * xr,
                                               tail_call ? pc.k->out_bytes("output") : (uint32_t) (PG * xr));
                    pc.in[pc.ipos]  = tail_call ? axera_io(GPT, pc.k->desc->in[pc.ipos].bytes) :
                                                  axera_io(POS.get(), (char *) POS->map() + (size_t) (s / PG) * AX * PG * sizeof(int32_t),
                                                           pc.k->desc->in[pc.ipos].bytes);
                }
                {
                    axera_timer tpg("prefill: paging");
                    paging(c, c);
                    *(int32_t *) ((char *) META->map() + META_VALID) = v;
                    META->sync_to_device(META->map(), META_BYTES);
                }
                axera_timer ta(gdn ? "prefill: gdn (chunk, layer)" : "prefill: attn (chunk, layer)");
                pc.k->run(pc.in, pc.out, gdn ? "prefill gdn" : "prefill attn");
                par ^= 1;
            }
            const bool moev_run = !pre_moev.empty() && live < WN;
            if (live < WN) {
                *(int32_t *) ((char *) META->map() + META_VALID) = live;
                META->sync_to_device(META->map(), META_BYTES);
                if (!moev_run) {
                    axera_timer tp("prefill: padding");
                    pad.k->run(pad.in, pad.out, "prefill padding");
                }
            }
            axera_timer tm("prefill: moe (chunk, layer)");
            call & mo = moev_run ? pre_moev[il] : pre_moe[il];
            mo.k->run(mo.in, mo.out, moev_run ? "prefill moev" : "prefill moe");
        }
        if (chunk_trans & 1) {
            states_swap();
        }
        PX->sync_from_device(PX->map(), (size_t) live * xr);
        axera_timer tconv("prefill: output rows");
        std::vector<int> want;
        for (size_t i = 0; i < out_rows.size(); ++i) {
            if (out_rows[i] >= r0 && out_rows[i] < r0 + live) {
                want.push_back((int) i);
            }
        }
        if (!want.empty()) {
            axera_host_pool().run((int64_t) want.size(), [&](int64_t i) {
                const int slot = want[(size_t) i];
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) PX->map() + (size_t) (out_rows[slot] - r0) * H,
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
        memcpy(DX->map(), x, H * sizeof(ggml_bf16_t));
        DX->sync_to_device();
    } else {  // the NPU embedding wrote one row straight into DX
        axera_timer tx("decode host: x");
        DX->sync_from_device(DX->map(), H * sizeof(ggml_bf16_t));
        x = (const ggml_bf16_t *) DX->map();
    }
    {
        axera_timer tp("decode host: positions");
        for (int a = 0; a < AX && a < 4; ++a) {
            ((int32_t *) DPOS->map())[a] = p4[a];
        }
        DPOS->sync_to_device();
        paging(c, c);
        META->sync_to_device(META->map(), META_VALID);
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
            GGML_LOG_INFO("axera qwen35_moe_sgl: decode cell %lld uses %s (%u pages)\n", (long long) c,
                          dc->k->desc->role.c_str(), dc->k->in_bytes("indices") / (uint32_t) sizeof(int32_t));
            last_kernel = dc->k;
        }
        dc->k->run(dc->in, dc->out, "decode");
    }
    {
        axera_timer to("decode host: output");
        if (h) {  // (a fused head reads the bf16 row on the NPU)
            DOUT->sync_from_device(DOUT->map(), H * sizeof(ggml_bf16_t));
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) DOUT->map(), h, H);
        }
    }
    state_dirty = true;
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
    std::vector<ggml_bf16_t> xb1;
    bool direct_embed = false;
    if (!npu_emb || cpu_embed) {
        GGML_ASSERT(xin->type == GGML_TYPE_F32 && ggml_is_contiguous(xin));
        if (cpu_embed && emb) {  // the token's row of the NPU table's host-visible bf16 copy
            const int64_t id = ((const int32_t *) inp_tokens->data)[0];
            GGML_ASSERT(id >= 0 && id < tok_w->ne[1]);
            xb1.resize(H);
            embed_row(id, xb1.data());
            direct_embed = true;
        } else if (cpu_embed && xin->op == GGML_OP_GET_ROWS && xin->src[0] && xin->src[1] &&
            xin->src[0]->type == GGML_TYPE_F32 && xin->src[0]->ne[0] == H) {
            const ggml_tensor * w  = xin->src[0];
            const int64_t       id = ((const int32_t *) xin->src[1]->data)[0];
            GGML_ASSERT(id >= 0 && id < w->ne[1]);
            xb1.resize(H);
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
    const kv_view kv(k_idxs, kqm, man.context, PG);
    {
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
    std::vector<int> hrows;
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
        if (npu_heads) {
            head.bind(man.get("lm_head"), logits->src[0]);
            if (man.has("lm_head.topk")) {
                head.bind_topk(man.get("lm_head.topk"));
            }
            combined_dec = head.bind_combined(man.get("lm_head"), logits->src[0]);
            combined_dec = combined_dec && head.combined_ready(g, names);
            if (man.has("lm_head.verify")) {
                head.bind_combined4(man.get("lm_head.verify"), logits->src[0]);
            }
        } else {
            head.bind(man.get("lm_head.gemm"), logits->src[0]);
        }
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
    std::vector<ggml_bf16_t> one_x;
    const uint16_t *         feed_x = nullptr;
    if (direct_embed) {
        feed_x = (const uint16_t *) xb1.data();
    } else if (!token_ids && T == 1) {
        one_x.resize(H);
        ggml_fp32_to_bf16_row((const float *) x0->data, one_x.data(), H);
        feed_x = (const uint16_t *) one_x.data();
    }
    const bool npu_decode = token_ids && T == 1 && c0 > 0 && seq->cell() == c0;
    if (npu_decode) {
        if (EMBW) {
            uint32_t one = (uint32_t) *token_ids;
            memcpy(EMBI->map(), &one, sizeof(one));
            EMBI->sync_to_device(EMBI->map(), sizeof(one));
            axera_timer te("token embedding (decode)");
            emb1.k->run(emb1.in, emb1.out, "token embedding (decode)");
        } else {
            GGML_ASSERT(*token_ids >= 0 && *token_ids < tok_w->ne[1]);
            embed_row(*token_ids, (ggml_bf16_t *) DX->map());
            DX->sync_to_device(DX->map(), H * sizeof(ggml_bf16_t));
        }
    }
    batch_rows    = direct_embed ? (const ggml_bf16_t *) xb1.data() : nullptr;
    batch_tokens  = token_ids;
    batch_f32     = !token_ids && !direct_embed && !feed_x ? (const float *) x0->data : nullptr;
    batch_f32_nb1 = batch_f32 ? x0->nb[1] : 0;
    out_h         = hf.data();
    this->out_rows = &hfrow;
    decode_h      = hd;
    last_seq_status = 0;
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
            const bool direct_x = T == 1 && n_out == 1;
            head.run_combined(g, names, h, T, &out_rows, direct_x ? &DOUT : nullptr);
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
            ((ggml_backend_axera_buffer_context *) hn->buffer->context)->sync_to_device(hn->data, ggml_nbytes(hn));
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
        ggml_fp32_to_bf16_row(u.data(), (ggml_bf16_t *) W(n)->map(), (int64_t) v.size());
    };
    auto put_f32 = [&](const char * n, const std::vector<float> & v) {
        GGML_ASSERT(W(n)->size >= v.size() * sizeof(float));
        memcpy(W(n)->map(), v.data(), v.size() * sizeof(float));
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
            axera_copy_nvfp4_slice(w, 0, N, (uint8_t *) W(qn.c_str())->map(), K / 2, (uint8_t *) W(sn.c_str())->map(),
                                   K / 16);
            const ggml_tensor * ws = nv_scale(w);
            if (!ws) {
                GGML_ABORT("axera qwen35_moe_sgl: NVFP4 tensor %s has no F32 .scale sidecar", w->name);
            }
            s2 = ((const float *) ws->data)[0];
        } else {
            s2 = axera_quantize_nvfp4_slice(w, 0, N, (uint8_t *) W(qn.c_str())->map(), K / 2,
                                            (uint8_t *) W(sn.c_str())->map(), K / 16);
        }
        GGML_ASSERT(Wn(zn.c_str())->size >= sizeof(float));
        memcpy(W(zn.c_str())->map(), &s2, sizeof(float));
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
        float *       d = (float *) W("w_attn_cos_sin_cache")->map();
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
        auto * qg = (uint8_t *) W("w_gate")->map();
        auto * sg = (uint8_t *) W("w_scale_gate")->map();
        auto * qd = (uint8_t *) W("w_down")->map();
        auto * sd = (uint8_t *) W("w_scale_down")->map();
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
        float * s2g = (float *) W("w_scale2_gate")->map();
        float * s2d = (float *) W("w_scale2_down")->map();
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
        c->sync_to_device();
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
                    memset((*b)->map(), 0, (*b)->size);
                    (*b)->sync_to_device();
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
                    memset((*b)->map(), 0, (*b)->size);
                    (*b)->sync_to_device();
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
        ((int32_t *) MINDICES->map())[i] = i;
    }
    MINDICES->sync_to_device();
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
    memcpy(chain_dids->map(), head.dids.data(), head.dids.size() * sizeof(int32_t));
    chain_dids->sync_to_device();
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
        auto * d = (int32_t *) c->map();
        for (int s = 0; s < axes; ++s) {
            for (int r = 0; r < T_; ++r) {
                const int rr = base + std::min(r, pad_from);
                d[s * T_ + r] = mr_pos ? ((const int32_t *) pos->data)[(size_t) std::min(s, 3) * T + rr]
                                       : ((const int32_t *) pos->data)[rr];
            }
        }
        c->sync_to_device();
    };
    auto fill_pos = [&](axera_cmm & c, int T_, int row0, int pad_from, const kv_view &, auto & cell) {
        auto * d = (int32_t *) c->map();
        for (int r = 0; r < T_; ++r) {
            d[r] = (int32_t) cell(row0 + std::min(r, pad_from));
        }
        c->sync_to_device();
    };
    auto fill_loc = [&](axera_cmm & c, int T_, int row0, int pad_from, const kv_view &, auto & cell) {
        auto * d = (int32_t *) c->map();
        for (int r = 0; r < T_; ++r) {
            const int64_t c_ = cell(row0 + std::min(r, pad_from));
            d[2 * r]          = (int32_t) (c_ / PG);
            d[2 * r + 1]      = (int32_t) (c_ % PG);
        }
        c->sync_to_device();
    };
    auto set_ntok = [&](axera_cmm & c, int n) {
        *(int32_t *) c->map() = n;
        c->sync_to_device();
    };
    auto set_indptr = [&](axera_cmm & c, int64_t last_cell) {
        ((int32_t *) c->map())[0] = 0;
        ((int32_t *) c->map())[1] = (int32_t) (last_cell / PG + 1);
        c->sync_to_device();
    };
    auto rows_in = [&](axera_cmm & ce, axera_cmm & ch, int T_, int base, int pad_from) {
        for (int r = 0; r < T_; ++r) {
            const int rr = base + std::min(r, pad_from);
            row_bf16(embd, rr, (ggml_bf16_t *) ce->map() + (size_t) r * H);
            row_bf16(hin, rr, (ggml_bf16_t *) ch->map() + (size_t) r * H);
        }
        ce->sync_to_device();
        ch->sync_to_device();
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
                *(int32_t *) chain_tok->map() = first_id;
                chain_tok->sync_to_device();
                row_bf16(hin, 0, (ggml_bf16_t *) chain_h->map());
                chain_h->sync_to_device();
                const int32_t * pd = (const int32_t *) pos->data;
                for (int r = 0; r < chain_n; ++r) {
                    const int64_t c = cell_of(r);
                    ((int32_t *) chain_pos->map())[r] = (int32_t) c;
                    ((int32_t *) chain_indptr->map())[2 * r] = 0;
                    ((int32_t *) chain_indptr->map())[2 * r + 1] = (int32_t) (c / PG + 1);
                    ((int32_t *) chain_loc->map())[2 * r] = (int32_t) (c / PG);
                    ((int32_t *) chain_loc->map())[2 * r + 1] = (int32_t) (c % PG);
                    ((int32_t *) chain_ntok->map())[r] = 1;
                    for (int s = 0; s < 3; ++s) {
                        ((int32_t *) chain_pids->map())[s * 3 + r] = mr_pos ? pd[std::min(s, 3) * T + r] : pd[r];
                    }
                }
                chain_pos->sync_to_device();
                chain_indptr->sync_to_device();
                chain_loc->sync_to_device();
                chain_ntok->sync_to_device();
                chain_pids->sync_to_device();
                thost.stop();
                {
                    axera_timer tb("mtp chain: one call");
                    mtp_chain.k->run(mtp_chain.in, mtp_chain.out, "mtp chain");
                }
                axera_timer tout("mtp chain: host out");
                chain_ids->sync_from_device(chain_ids->map(), chain_n * sizeof(int32_t));
                int32_t cid[3] = {};
                memcpy(cid, chain_ids->map(), chain_n * sizeof(int32_t));
                for (int r = 0; r < chain_n; ++r) {
                    chain_hn[r]->sync_from_device(chain_hn[r]->map(), H * sizeof(ggml_bf16_t));
                    if (hn->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        ggml_bf16_to_fp32_row((const ggml_bf16_t *) chain_hn[r]->map(),
                                              (float *) ((char *) hn->data + (size_t) r * hn->nb[1]), H);
                    }
                }
                if ((hn->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_backend_buffer_is_axera(hn->buffer)) {
                    ((ggml_backend_axera_buffer_context *) hn->buffer->context)->sync_to_device(hn->data, ggml_nbytes(hn));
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
            row_bf16(embd, 0, (ggml_bf16_t *) mtp1.e->map());
            row_bf16(hin, 0, (ggml_bf16_t *) mtp1.h->map());
            mtp1.e->sync_to_device();
            mtp1.h->sync_to_device();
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
                mtp1.hnext->sync_from_device(mtp1.hnext->map(), H * sizeof(ggml_bf16_t));
                {
                    axera_timer th("mtp chain: head");
                    cid[(size_t) r] = head.draft_argmax_row((const ggml_bf16_t *) mtp1.hnext->map(),
                                                            &clv[(size_t) r]);
                }
                if (r + 1 < chain_n) {
                    *(int32_t *) EMBI->map() = cid[(size_t) r];
                    EMBI->sync_to_device(EMBI->map(), sizeof(int32_t));
                    axera_timer te("mtp chain: embed");
                    emb_mtp.k->run(emb_mtp.in, emb_mtp.out, "mtp chain embed");
                    memcpy(mtp1.h->map(), mtp1.hnext->map(), H * sizeof(ggml_bf16_t));
                    mtp1.h->sync_to_device();
                }
                if (hn->flags & GGML_TENSOR_FLAG_COMPUTE) {
                    ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtp1.hnext->map(),
                                          (float *) ((char *) hn->data + (size_t) r * hn->nb[1]), H);
                }
            }
            if ((hn->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_backend_buffer_is_axera(hn->buffer)) {
                ((ggml_backend_axera_buffer_context *) hn->buffer->context)->sync_to_device(hn->data, ggml_nbytes(hn));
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
                mtp1.hnext->sync_from_device(mtp1.hnext->map(), H * sizeof(ggml_bf16_t));
                mtp1.hraw->sync_from_device(mtp1.hraw->map(), H * sizeof(ggml_bf16_t));
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtp1.hnext->map(), h.data() + (size_t) r * H, H);
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtp1.hraw->map(), hr.data() + (size_t) r * H, H);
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
            mtpP.hnext->sync_from_device(mtpP.hnext->map(), (size_t) n * H * sizeof(ggml_bf16_t));
            mtpP.hraw->sync_from_device(mtpP.hraw->map(), (size_t) n * H * sizeof(ggml_bf16_t));
            for (int r = 0; r < n; ++r) {
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtpP.hnext->map() + (size_t) r * H,
                                      h.data() + (size_t) (it + r) * H, H);
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) mtpP.hraw->map() + (size_t) r * H,
                                      hr.data() + (size_t) (it + r) * H, H);
            }
        }
    }

    if ((hn->flags & GGML_TENSOR_FLAG_COMPUTE) && mtp_catchup) {
        for (int r = 0; r < T; ++r) {
            memcpy((char *) hn->data + (size_t) r * hn->nb[1], h.data() + (size_t) r * H, H * sizeof(float));
        }
        if (ggml_backend_buffer_is_axera(hn->buffer)) {
            ((ggml_backend_axera_buffer_context *) hn->buffer->context)->sync_to_device(hn->data, ggml_nbytes(hn));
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

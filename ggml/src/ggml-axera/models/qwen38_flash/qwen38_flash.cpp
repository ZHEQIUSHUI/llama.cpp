// Axera NPU backend: Qwen3.8-Flash-Next (qwen4_exp, 48 layers of 3 GDN + 1 QSA blocks, four hyper-connection
// branches, PLE at layer 1, 512-expert top-10 MoE) on the upstream ax-kernels Flash entries.
//
// The kernel directory (manifest model qwen38_flash) carries:
//   decode            the whole model for one token (decode_qwen38_blocks, lm_head and argmax inline)
//   embed, gdn, moe_gdn, moe_qsa, qsa.*, ple.*, head
//                     a 4096-row prefill round, one call per stage and layer; qsa.<mode> by the round's last cell
//                     (qsa.tuned: the first full round; .qo: a round whose valid rows end inside it)
//   r<rows>.*         the same stages for 256 / 512 / 1024 / 2048-row rounds: a run's rest goes to the smallest round
//                     that holds it, the page after a restart point to a round of its own
//   ple.<rows>        the PLE for 1 .. 4096 rows: a round's valid rows run as a binary decomposition of them, the
//                     convolution state chained in place, so padding never enters the state
//   vit               the vision encoder (the mmproj GGUF's weights; models/qwen35_vit)
//   bind.json         each role's weight ports per layer: [file, offset, bytes] in dense.bin / experts_seg*.bin /
//                     rope.bin (all read into CMM once)
//   ngram.json        the n-gram hash metadata; the table itself is the GGUF's per_layer_token_embd (Q8_0)
// The state is this adapter's CMM: the QSA K/V, index and raw-tail pages ([12 layers][1024 pages]), the GDN recurrent
// and convolution state ([36 layers]) and the PLE convolution history, shared by decode and prefill. core/seqstate keeps
// the restart points: every prefill run starts at a page's first cell, the page a run ends inside starts a round of
// its own, so its restart point is the state between two rounds.
//
// The kernels take a cell's position as its cell (the causal mask, the page). Its rotation comes from the by-cell
// rotary tables this adapter writes from llama.cpp's positions: M-RoPE (an image's rows and the text after it) lives
// there. An image's rows are their embeddings, written over the embed kernel's rows of the round.
//
// The kernels' last read applies a unit-gain RMSNorm before the LM head that the checkpoint does not have; the logits
// are scaled back by the RMS of that read (hidden_buffer / scratch row 0).

#include "../model.h"
#include "../qwen4exp/q8_row_neon.h"
#include "../qwen4exp/qwen4exp_mtp.h"
#include "ple_cmm_layout.h"
#include "q38fn_dflash2.h"
#include "q38fn_gguf_banks.h"
#include "../../core/argmax_state.h"
#include "../../core/kv_state.h"
#include "../../core/seqstate.h"
#include "../../ops/llm.h"
#include "../../ops/ops.h"

#include <nlohmann/json.hpp>

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace axera {
namespace {

static std::atomic<const void *> g_qwen38_flash_bound_anchor{ nullptr };

constexpr int PG = 256, ROUND = 4096, H = 2560, BR = 4, VOCAB = 248320, NL = 48, NQ = 12, NG = 36;
constexpr int QPAGES = 1024;            // pages per QSA layer (the decode kernel's page_capacity)
constexpr int MAX_SLOTS = 8;            // max concurrent users for multi-slot Batch8 / Draft_8x4 / Verify_8x4
constexpr int MAX_SLOTS_4X8 = 4;        // max concurrent users for multi-slot Draft_4x8 / Verify_4x8

static bool q38f_8x4_enabled() {
    const char * e = std::getenv("GGML_AXERA_Q38F_8X4");
    return !e || !*e || std::atoi(e) != 0;
}

static bool q38f_4x8_enabled() {
    const char * e = std::getenv("GGML_AXERA_Q38F_4X8");
    return !e || !*e || std::atoi(e) != 0;
}
constexpr int GATHER_MIN = 32768;       // upstream's BF16 profile: page mask below, token gather from here
constexpr int SETS[] = { 256, 512, 1024, 2048, ROUND };  // the round sizes (r<rows>.* roles; 4096: the plain ones)
constexpr size_t ROW_B = (size_t) BR * H * sizeof(ggml_bf16_t);  // one residual row
constexpr int    XW    = 2 + H;  // a seqstate row: the token id (int32; -1: an embedding row), the embedding (bf16)
constexpr int    ROT   = 32;     // rotary lanes of a cos / sin row

using iov = std::vector<AX_ENGINE_IO_BUFFER_T>;

static float bf16f(uint16_t v) {
    uint32_t u = (uint32_t) v << 16;
    float    f;
    memcpy(&f, &u, 4);
    return f;
}

static float rms_bf16(const axera_cmm & c, int n) {
    c->invalidate(c->vir, (size_t) n * sizeof(uint16_t));
    const uint16_t * p  = (const uint16_t *) c->vir;
    double           ss = 0;
    for (int i = 0; i < n; ++i) {
        const double v = bf16f(p[i]);
        ss += v * v;
    }
    return (float) std::sqrt(ss / n + 1e-6);
}

struct ngram_cfg {
    int                  size = 3, heads_per = 8;
    int32_t              eos  = 248044, image = 248056;
    std::vector<int64_t> mult, offsets, sizes;
};

class qwen38_flash final : public model, public seq_model, kv_tail {
  public:
    explicit qwen38_flash(const manifest & m) : man(m) {
        const char * df_dis = std::getenv("GGML_AXERA_DFLASH_DISABLE");
        if (!(df_dis && *df_dis && std::atoi(df_dis) != 0)) {
            const char * df_env = std::getenv("GGML_AXERA_DFLASH_DIR");
            const std::string cand = (df_env && *df_env) ? std::string(df_env) : man.dir;
            struct stat st{};
            if (stat((cand + "/dflash2-banks.json").c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                df2.discovered = true;
                df2.dir = cand;
                axera::argmax_chain_set_max(q38fn_dflash2::DF2_DRAFT_MAX);
                axera::dflash2_hooks hooks;
                hooks.set_active = [](bool active, void * user) {
                    static_cast<qwen38_flash *>(user)->df2_set_active(active);
                };
                hooks.draft_direct = [](int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min,
                                        int32_t * out_ids, void * user) -> int {
                    auto * self = static_cast<qwen38_flash *>(user);
                    if (self->n_slots > 1) {
                        self->switch_slot(0);
                    }
                    return self->run_df2_draft_direct(anchor_id, anchor_pos, n_max, p_min, out_ids);
                };
                hooks.draft_direct_batch = [](int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                              const int32_t * anchor_pos, const int * n_max, float p_min,
                                              int32_t * out_ids, int * out_got, void * user) -> int {
                    return static_cast<qwen38_flash *>(user)->run_df2_draft_direct_batch(
                        n_reqs, seq_ids, anchor_ids, anchor_pos, n_max, p_min, out_ids, out_got);
                };
                hooks.notify_accept = [](int n_accepted_total, int32_t next_pos, void * user) {
                    static_cast<qwen38_flash *>(user)->df2_notify_accept_seq(0, n_accepted_total, next_pos);
                };
                hooks.notify_accept_seq = [](int32_t seq_id, int n_accepted_total, int32_t next_pos, void * user) {
                    static_cast<qwen38_flash *>(user)->df2_notify_accept_seq(seq_id, n_accepted_total, next_pos);
                };
                hooks.notify_reset = [](int32_t pos_from, void * user) {
                    static_cast<qwen38_flash *>(user)->df2_notify_reset_seq(0, pos_from);
                };
                hooks.notify_reset_seq = [](int32_t seq_id, int32_t pos_from, void * user) {
                    static_cast<qwen38_flash *>(user)->df2_notify_reset_seq(seq_id, pos_from);
                };
                hooks.set_prefill_rem = [](int64_t rem_after, void * user) {
                    static_cast<qwen38_flash *>(user)->df2_set_prefill_rem_seq(0, rem_after);
                };
                hooks.set_prefill_rem_seq = [](int32_t seq_id, int64_t rem_after, void * user) {
                    static_cast<qwen38_flash *>(user)->df2_set_prefill_rem_seq(seq_id, rem_after);
                };
                hooks.has_8x4 = [](void * user) -> int {
                    return static_cast<qwen38_flash *>(user)->df2_has_8x4();
                };
                hooks.set_bypass_t1 = [](bool bypass, void * user) {
                    static_cast<qwen38_flash *>(user)->df2.bypass_t1 = bypass;
                };
                hooks.user = this;
                axera::dflash2_register(hooks);
                GGML_LOG_INFO("axera qwen38_flash: discovered direct NPU DFlash2 package at %s\n", df2.dir.c_str());
            }
        }
    }
    ~qwen38_flash() override {
        if (df2.commit_started) {
            {
                std::lock_guard<std::mutex> lk(df2.commit_mu);
                df2.commit_stop = true;
            }
            df2.commit_cv.notify_all();
            if (df2.commit_thr.joinable()) {
                df2.commit_thr.join();
            }
        }
        if (bound_anchor != nullptr) {
            const void * expected = bound_anchor;
            g_qwen38_flash_bound_anchor.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel);
            bound_anchor = nullptr;
        }
        axera::dflash2_unregister(this);
        if (ple_cmm_slots > 0 && std::getenv("GGML_AXERA_PROF")) {
            const uint64_t h = ple_cmm_hits.load(std::memory_order_relaxed);
            const uint64_t ms = ple_cmm_misses.load(std::memory_order_relaxed);
            const double rate = (h + ms) > 0 ? (100.0 * (double) h / (double) (h + ms)) : 0.0;
            std::fprintf(stderr, "axera prof: q38f ple cmm cache hits=%llu misses=%llu hit_rate=%.2f%% slots=%zu\n",
                         (unsigned long long) h, (unsigned long long) ms, rate, ple_cmm_slots);
        }
    }
    ggml_status compute(ggml_cgraph * g) override;
    size_t      state_size(uint32_t flags) const override;
    size_t      state_write(void * dst, size_t size, uint32_t flags) override;
    size_t      state_read(const void * src, size_t size, uint32_t flags) override;
    void        state_commit(int64_t n_cells) override;
    int         last_state_status() const override { return last_status; }

    // seq_model
    seq_caps seq_get_caps() const override;
    void     seq_state_save(uint8_t * dst) override;
    void     seq_state_load(const uint8_t * src) override;
    void     seq_new_sequence() override;
    bool     seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) override;
    bool     seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) override;
    void     seq_rows(int batch_row0, int n, uint16_t * dst) override;
    bool     seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) override;
    void     seq_verify_keep(int k) override;
    void     seq_verify_peek(int k, uint8_t * dst) override;

    // kv_tail: the token history (the n-gram hash reads the two cells before a restart point)
    size_t tail_size(bool partial) const override;
    void   tail_write(uint8_t * dst, bool partial) const override;
    bool   tail_check(const uint8_t * src, size_t n, bool partial, int64_t cells) const override;
    void   tail_read(const uint8_t * src, size_t n) override;

  private:
    const manifest & man;
    graph_names      names;
    bool             inited = false;
    const void *     bound_anchor = nullptr;
    int              last_status = 0;

    // weights: one CMM block per file of bind.json
    std::vector<axera_cmm> files;
    nlohmann::json         bind;

    // state
    int       n_slots     = 1;
    int       active_slot = 0;
    int64_t   seq_context = 0;
    axera_cmm pool_GST, pool_GQ, pool_GK, pool_GV, pool_PST;  // contiguous [MAX_SLOTS, ...] when n_slots > 1
    axera_cmm GST, GQ, GK, GV, PST, CACHE, INDEX, RAW;
    size_t    gst_b = 0, gq_b = 0, gk_b = 0, gv_b = 0;  // one GDN layer's
    size_t    cache_pg = 0, index_pg = 0, raw_pg = 0;    // one QSA page's
    std::vector<axera_cmm> pool_blocks;                   // (views for kv_state)
    // dynamic global QSA page allocator (0 .. QPAGES-1) when n_slots > 1
    std::vector<int32_t> free_phys_pages;
    std::vector<int32_t> cur_phys_pages;
    uint64_t             cur_pages_ver    = 1;
    int                  pages_synced_sid = -1;
    uint64_t             pages_synced_ver = 0;
    // decode
    axera_cmm DEC_DYN, PAGES, HB, LOGITS, NEXT;
    size_t    tok1_off = 0, pos1_off = 0, ind1_off = 0, pemb1_off = 0;
    size_t    tok1_b = 0, pos1_b = 0, ind1_b = 0, pemb1_b = 0;
    iov       dec_in, dec_out;
    int       dec_slot_gst = -1, dec_slot_gq = -1, dec_slot_gk = -1, dec_slot_gv = -1, dec_slot_pst = -1;
    // the rotary tables the kernels read, by cell: a cell's row holds its (M-RoPE) position's rotation, a block's
    // (four cells) the rotation of its first cell; text cells are the static table's rows
    axera_cmm            COSD, SIND, BCOSD, BSIND;
    const uint16_t *     cos0 = nullptr, * sin0 = nullptr;  // the static tables (rope.bin) by position
    std::vector<int32_t> rope_pos_cache;  // cached uniform position per cell (-1: multi-axis M-RoPE)
    // prefill
    axera_cmm ACT[2], TOKR, POSR, QO, GIND, KVL, QIND, EMB, GRWS, MMIX, MINJ, MBR, HSCR, HLOG, HTOK;
    // cross-slot packed prefill per-slot control arenas (allocated only when n_slots > 1 & W1 packed prefill enabled)
    axera_cmm pack_TOKR, pack_POSR, pack_QO, pack_GIND, pack_KVL, pack_QIND;
    bool      packed_prefill_ready = false;

    // CPU-only cached CMM hot-row cache for 54 GiB SSD-backed n-gram PLE table (stores pre-dequantized BF16 rows)
    // Split into power-of-two slabs (up to 32 x 648 MiB = 20.25 GiB) to avoid large contiguous CMM fragmentation.
    static constexpr size_t PLE_LOCK_STRIPES = 4096;
    struct ple_cmm_slab {
        axera_cmm  buf;
        uint16_t * data = nullptr;
        uint32_t * tags = nullptr;
    };
    std::vector<ple_cmm_slab> ple_cmm_slabs;
    size_t                    ple_cmm_slots  = 0;
    size_t                    ple_cmm_mask   = 0;
    size_t                    ple_slab_shift = 0;
    size_t                    ple_slab_mask  = 0;
    size_t                    ple_cmm_bytes  = 0;
    std::array<std::atomic_flag, PLE_LOCK_STRIPES> ple_cmm_locks{};
    std::atomic<uint64_t>     ple_cmm_hits{ 0 };
    std::atomic<uint64_t>     ple_cmm_misses{ 0 };

    // fast graph tensor scan cache (avoids rebuilding 6K-node std::map every decode step)
    struct fast_scan_entry {
        uint64_t      uid = 0;
        int           n_nodes = 0;
        ggml_tensor * first_node = nullptr;
        ggml_tensor * last_node = nullptr;
        ggml_tensor * logits = nullptr;
        ggml_tensor * inp_pos = nullptr;
        ggml_tensor * itok = nullptr;
        ggml_tensor * embd = nullptr;
        ggml_tensor * k_idxs = nullptr;
        ggml_tensor * kqm = nullptr;
        ggml_tensor * out_ids = nullptr;
        ggml_tensor * mixed_embd = nullptr;
        ggml_tensor * mixed_slots = nullptr;
        ggml_tensor * mixed_toks = nullptr;
        ggml_tensor * anchor = nullptr;
    };
    std::vector<fast_scan_entry> fast_scan_cache;

    // reusable per-compute host scratch (zero per-token heap allocs)
    std::vector<int32_t>  p4_buf;
    std::vector<int32_t>  row_tok_buf;
    std::vector<uint16_t> xb_buf;
    std::vector<int32_t>  out_rows_buf;
    bool                  use_npu_argmax = true;

    struct call {
        const kernel * k = nullptr;
        iov            in, out;
    };
    // [round kind][role] per layer of the role (qsa: by QSA layer, gdn: by GDN layer)
    std::map<std::string, std::vector<call>> calls;
    std::map<int, call> embed_call;  // by round size
    call                ple_call;    // W1 single dynamic-qo_indptr PLE kernel (when has_w1_ple)
    int                 ple_slot_pst = -1;
    bool                has_w1_qsa       = false;
    bool                has_w1_qsa_tuned = false;
    bool                has_w1_qsa_pm_qo = false;
    bool                has_w1_ple       = false;
    bool                has_w1_embed     = false;
    call                head_call;

    // n-gram
    ngram_cfg            ng;
    const ggml_tensor *  ple_table = nullptr;
    const uint8_t *      ple_data  = nullptr;
    size_t               ple_row_b = 0;
    int                  ple_row   = 160;
    std::vector<int32_t> hist;      // token of every cell written so far
    std::vector<int32_t> pos_hist;  // 4-axis M-RoPE positions per cell (grows with cell * 4)
    int64_t              ver_pos0       = -1;
    bool                 last_was_mrope = false;
    std::vector<ggml_bf16_t> embrow;

    std::unique_ptr<seqstate> seq;
    const uint16_t * batch_x = nullptr;  // the current batch's rows (seq_rows)
    float           last_scale = 1.0f;
    bool            last_from_head = false;
    bool            last_from_v8   = false;
    const uint16_t * embd_bf16 = nullptr;  // zero-copy BF16 [VOCAB, H] inside files[0] (dense.bin)

    // Direct NPU DFlash2 runtime state
    struct df2_kernel {
        std::string                        role;
        std::vector<char>                  model;
        AX_ENGINE_HANDLE                   handle = nullptr;
        AX_ENGINE_IO_INFO_T *              info   = nullptr;
        std::vector<AX_ENGINE_IO_BUFFER_T> in;
        std::vector<AX_ENGINE_IO_BUFFER_T> out;

        ~df2_kernel() { destroy(); }
        void destroy() {
            if (handle) {
                AX_ENGINE_DestroyHandle(handle);
                handle = nullptr;
                info   = nullptr;
            }
            model.clear();
            in.clear();
            out.clear();
        }
        void load(const std::string & path, const char * tag) {
            destroy();
            role = tag;
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (!f.good()) {
                GGML_ABORT("axera qwen38_flash dflash2: cannot open kernel %s\n", path.c_str());
            }
            const size_t sz = (size_t) f.tellg();
            f.seekg(0);
            model.resize(sz);
            if (!f.read(model.data(), (std::streamsize) sz)) {
                GGML_ABORT("axera qwen38_flash dflash2: failed reading kernel %s\n", path.c_str());
            }
            int ret = AX_ENGINE_CreateHandle(&handle, model.data(), (AX_U32) sz);
            if (ret == 0) {
                axera_npu_set_affinity(handle, tag, path.c_str());
            }
            if (ret == 0) {
                ret = AX_ENGINE_CreateContext(handle);
            }
            if (ret == 0) {
                ret = AX_ENGINE_GetIOInfo(handle, &info);
            }
            if (ret != 0 || !info) {
                GGML_ABORT("axera qwen38_flash dflash2: failed to load %s (%s, 0x%x)\n", tag, path.c_str(), ret);
            }
            in.resize(info->nInputSize);
            out.resize(info->nOutputSize);
        }
        void run_with(const std::vector<AX_ENGINE_IO_BUFFER_T> & vin,
                      const std::vector<AX_ENGINE_IO_BUFFER_T> & vout,
                      const char * label) const {
            AX_ENGINE_IO_T io{};
            io.nInputSize  = (AX_U32) vin.size();
            io.pInputs     = const_cast<AX_ENGINE_IO_BUFFER_T *>(vin.data());
            io.nOutputSize = (AX_U32) vout.size();
            io.pOutputs    = const_cast<AX_ENGINE_IO_BUFFER_T *>(vout.data());
            axera_timer t(label);
            const int ret = AX_ENGINE_RunSync(handle, &io);
            if (ret != 0) {
                GGML_ABORT("axera qwen38_flash dflash2: %s AX_ENGINE_RunSync failed (0x%x)\n", label, ret);
            }
        }
        void run(const char * label) const { run_with(in, out, label); }
    };

    struct df2_state {
        bool        discovered = false;
        bool        active     = false;
        bool        ready      = false;
        bool        bypass_t1  = false;
        std::string dir;

        int32_t mask_token_id = 248077;
        double  rope_theta    = 10000.0;

        axera_cmm                        npu_bank_cmm;
        std::map<std::string, axera_cmm> npu_banks;
        std::map<std::string, uint64_t>  npu_bank_bytes;

        std::vector<uint8_t> sel_buf;
        const uint16_t * pred_codebook = nullptr;
        const uint16_t * succ_codebook = nullptr;

        df2_kernel k_verify8;
        df2_kernel k_draft;
        df2_kernel k_ctx_prefill;
        df2_kernel k_tap_prefill;
        df2_kernel k_lm_head8;

        // Draft KV ring [5, 8, 2052, 128] BF16
        axera_cmm draft_kv_k, draft_kv_v;
        // Arena 1: Draft dynamic inputs (noise_embd placed LAST so rows 1..7 stay permanently flushed)
        axera_cmm draft_in_arena;
        size_t    draft_in_flush_bytes = 0;
        axera_cmm noise_embd, ctx_raw_in, ctx_slots, ctx_pos;
        axera_cmm ctx_cos, ctx_sin, noise_cos, noise_sin;
        axera_cmm kv_pos, noise_pos, kv_tiles_active;
        // Arena 2: Draft outputs
        axera_cmm draft_out_arena;
        axera_cmm top16_vals, top16_ids, sel_hidden, h7_out;
        // Prefill ctx / tap staging
        axera_cmm ctx_pre_raw, ctx_pre_slots, ctx_pre_cos, ctx_pre_sin;
        axera_cmm tap_pre_in, pre_done_out;
        // Arena 3: Verify8 dynamic inputs
        axera_cmm v8_in_arena;
        axera_cmm v8_tok_embd, v8_ple_embd;
        axera_cmm v8_nprev_i, v8_state_active_f, v8_verify_rows;
        axera_cmm v8_positions, v8_kv_length, v8_cache_location;
        axera_cmm v8_q_cos, v8_q_sin, v8_index_cos, v8_index_sin, v8_cos_block_base;
        // Ping-pong GDN rank-1 delta banks (36L x 48Hv)
        std::array<axera_cmm, 2> delta_k, delta_u, delta_g, delta_conv;
        // Arena 4: Verify8 fast outputs (argmax_ids + argmax_vals + ctx_raw)
        axera_cmm v8_out_fast_arena;
        axera_cmm v8_argmax_ids, v8_argmax_vals, v8_ctx_raw;
        // Arena 5: Verify8 commit outputs (ple_norm + qsa_tail_rows)
        axera_cmm v8_commit_arena;
        axera_cmm v8_ple_norm, v8_qsa_tail_rows;
        axera_cmm v8_h_final, v8_logits;

        std::array<std::vector<AX_ENGINE_IO_BUFFER_T>, 2> v8_in;
        std::array<std::vector<AX_ENGINE_IO_BUFFER_T>, 2> v8_out;

        q38fn_dflash2::dflash2_kv_ring kv_ring;
        int     out_slot         = 0;
        int     prev_slot        = 1;
        int     pending_nprev    = 0;
        int64_t pending_prev_c0  = 0;
        int64_t ver_pending_c0   = -1;
        int     ver_pending_n    = 0;
        int64_t prefill_rem_after = 0;
        int64_t prompt_end_cell   = -1;

        int                      last_v8_rows = 0;
        std::array<int32_t, 8>   last_v8_pos{};
        int                      accept_ctx_n = 0;
        std::array<int32_t, 8>   accept_ctx_pos{};
        std::vector<uint16_t>    accept_ctx_raw;
        std::vector<int32_t>     tail_ctx_pos;
        std::vector<uint16_t>    tail_ctx_raw;

        // Per-slot CPU shadow copies of Verify8 / Verify_8x4 outputs (used when n_slots > 1)
        bool                  use_cpu_v8_out = false;
        std::vector<uint16_t> cpu_ctx_raw;
        std::vector<uint16_t> cpu_ple_norm;
        std::vector<uint16_t> cpu_qsa_tail_rows;

        // Multi-slot contiguous DFlash2 CMM pools ([MAX_SLOTS, ...] / [MAX_SLOTS*2, ...], allocated only when n_slots > 1)
        axera_cmm pool_kv_k, pool_kv_v;
        axera_cmm pool_delta_k, pool_delta_u, pool_delta_g, pool_delta_conv;

        // Saved IO port indices for O(1) switch_slot() rebinding on single-slot kernels
        int v8_slot_gst = -1, v8_slot_gq = -1, v8_slot_gk = -1, v8_slot_gv = -1, v8_slot_pst = -1;
        int v8_slot_pk = -1, v8_slot_pu = -1, v8_slot_pg = -1, v8_slot_pc = -1;
        int v8_out_ok = -1, v8_out_ou = -1, v8_out_og = -1, v8_out_oc = -1;
        int draft_slot_kv_k = -1, draft_slot_kv_v = -1;
        int ctx_pre_slot_kv_k = -1, ctx_pre_slot_kv_v = -1;
        int tap_pre_slot_kv_k = -1, tap_pre_slot_kv_v = -1;

        // Multi-slot 8x4 & 4x8 DFlash2 kernels (loaded only when n_slots > 1)
        bool       has_draft_8x4  = false;
        bool       has_verify_8x4 = false;
        bool       has_draft_4x8  = false;
        bool       has_verify_4x8 = false;
        bool       has_lm_head32  = false;
        df2_kernel k_draft_8x4;
        df2_kernel k_verify_8x4;
        df2_kernel k_draft_4x8;
        df2_kernel k_verify_4x8;
        df2_kernel k_lm_head32;
        int        lmh32_out_slot = -1;

        // Draft_8x4 arenas
        axera_cmm d8_in_arena, d8_out_arena, d8_h3_out;
        axera_cmm d8_active_slots, d8_slot_ids, d8_noise_embd, d8_ctx_raw;
        axera_cmm d8_ctx_slots, d8_ctx_pos, d8_ctx_cos, d8_ctx_sin;
        axera_cmm d8_noise_cos, d8_noise_sin, d8_kv_pos, d8_noise_pos, d8_kv_tiles_active;
        axera_cmm d8_top16_vals, d8_top16_ids, d8_sel_hidden;

        // Draft_4x8 arenas
        axera_cmm d48_in_arena, d48_out_arena, d48_h7_out;
        axera_cmm d48_active_slots, d48_slot_ids, d48_noise_embd, d48_ctx_raw;
        axera_cmm d48_ctx_slots, d48_ctx_pos, d48_ctx_cos, d48_ctx_sin;
        axera_cmm d48_noise_cos, d48_noise_sin, d48_kv_pos, d48_noise_pos, d48_kv_tiles_active;
        axera_cmm d48_top16_vals, d48_top16_ids, d48_sel_hidden;

        // Verify_8x4 arenas (v84_h_final & v84_logits are shared 32-row buffers with Verify_4x8 + lm_head32)
        axera_cmm v84_in_arena, v84_out_fast_arena, v84_commit_arena, v84_h_final, v84_logits;
        axera_cmm v84_tok_embd, v84_ple_embd, v84_active_slots, v84_slot_ids;
        axera_cmm v84_nprev_i, v84_state_active_f, v84_verify_rows;
        axera_cmm v84_prev_delta_idx, v84_out_delta_idx;
        axera_cmm v84_positions, v84_kv_lengths, v84_cache_locations, v84_pages;
        axera_cmm v84_q_cos, v84_q_sin, v84_index_cos, v84_index_sin, v84_cos_block_base;
        axera_cmm v84_argmax_ids, v84_argmax_vals, v84_ctx_raw;
        axera_cmm v84_ple_norm, v84_qsa_tail_rows;
        std::array<int, MAX_SLOTS>      v84_lane_sid{ -1, -1, -1, -1, -1, -1, -1, -1 };
        std::array<uint64_t, MAX_SLOTS> v84_lane_pages_ver{};

        // Verify_4x8 arenas (shares v84_h_final [4, 8, 2560] == [32, 2560] + v84_logits + k_lm_head32)
        axera_cmm v48_in_arena, v48_out_fast_arena, v48_commit_arena;
        axera_cmm v48_tok_embd, v48_ple_embd, v48_active_slots, v48_slot_ids;
        axera_cmm v48_nprev_i, v48_state_active_f, v48_verify_rows;
        axera_cmm v48_prev_delta_idx, v48_out_delta_idx;
        axera_cmm v48_positions, v48_kv_lengths, v48_cache_locations, v48_pages;
        axera_cmm v48_q_cos, v48_q_sin, v48_index_cos, v48_index_sin, v48_cos_block_base;
        axera_cmm v48_argmax_ids, v48_argmax_vals, v48_ctx_raw;
        axera_cmm v48_ple_norm, v48_qsa_tail_rows;
        std::array<int, MAX_SLOTS_4X8>      v48_lane_sid{ -1, -1, -1, -1 };
        std::array<uint64_t, MAX_SLOTS_4X8> v48_lane_pages_ver{};

        // Async commit worker (overlaps PLE_state + QSA raw_tail CMM commit behind df2_draft / df2_draft_8x4)
        bool    defer_commit_valid      = false;
        int64_t defer_commit_round_c0   = -1;
        int64_t defer_commit_next_c0    = -1;
        int     defer_commit_accept_row = 0;
        int32_t defer_commit_next_pos   = -1;
        bool    skip_cmm_in_verify_keep = false;

        struct commit_batch_job {
            int64_t           next_c0      = 0;
            int               accept_row   = 0;
            int32_t           phys_page    = -1;
            const axera_cmm * ple_state    = nullptr;
            const axera_cmm * commit_arena = nullptr;
            const uint16_t  * ple_src      = nullptr;
            const uint8_t   * tail_src     = nullptr;
        };

        std::mutex                      commit_mu;
        std::condition_variable         commit_cv;
        bool                            commit_stop           = false;
        bool                            commit_busy           = false;
        bool                            commit_started        = false;
        int64_t                         commit_job_next_c0    = 0;
        int                             commit_job_accept_row = 0;
        std::array<commit_batch_job, 8> commit_batch_jobs{};
        int                             commit_batch_n        = 0;
        std::thread                     commit_thr;
    } df2;

    // Multi-slot Batch8 plain decode runtime (loaded only when n_slots > 1)
    struct b8_state {
        bool       ready     = false;
        bool       has_head8 = false;
        df2_kernel k_batch8;
        df2_kernel k_lm_head8;  // standalone fallback when DFlash2 is disabled
        axera_cmm  in_arena, out_arena, logits_buf;
        axera_cmm  tok_embd, ple_embd, active_slots, slot_ids, state_active_f;
        axera_cmm  positions, kv_lengths, cache_locations, pages;
        axera_cmm  q_cos, q_sin, index_cos, index_sin;
        axera_cmm  argmax_ids, argmax_vals, h_final;
        std::array<int, MAX_SLOTS>      lane_sid{ -1, -1, -1, -1, -1, -1, -1, -1 };
        std::array<uint64_t, MAX_SLOTS> lane_pages_ver{};
    } b8;

    // Per-slot context (populated only when n_slots > 1)
    struct slot_ctx {
        axera_cmm gst, gq, gk, gv, pst;
        axera_cmm own_pages_cmm;
        uint64_t  own_pages_ver = 0;
        axera_cmm df2_kv_k, df2_kv_v;
        std::array<axera_cmm, 2> df2_delta_k, df2_delta_u, df2_delta_g, df2_delta_conv;

        std::unique_ptr<seqstate> seq;
        std::vector<int32_t>      hist;
        std::vector<int32_t>      pos_hist;
        std::vector<int32_t>      phys_pages;
        uint64_t                  pages_ver      = 1;
        int64_t                   ver_pos0       = -1;
        bool                      last_was_mrope = false;

        q38fn_dflash2::dflash2_kv_ring df2_kv_ring;
        int                      df2_out_slot          = 0;
        int                      df2_prev_slot         = 1;
        int                      df2_pending_nprev     = 0;
        int64_t                  df2_pending_prev_c0   = 0;
        int64_t                  df2_ver_pending_c0    = -1;
        int                      df2_ver_pending_n     = 0;
        int64_t                  df2_prefill_rem_after = 0;
        int                      df2_last_v8_rows      = 0;
        std::array<int32_t, 8>   df2_last_v8_pos{};
        int                      df2_accept_ctx_n      = 0;
        std::array<int32_t, 8>   df2_accept_ctx_pos{};
        std::vector<uint16_t>    df2_accept_ctx_raw;
        std::vector<int32_t>     df2_tail_ctx_pos;
        std::vector<uint16_t>    df2_tail_ctx_raw;
        bool                     df2_use_cpu_v8_out    = false;
        std::vector<uint16_t>    df2_cpu_ctx_raw;
        std::vector<uint16_t>    df2_cpu_ple_norm;
        std::vector<uint16_t>    df2_cpu_qsa_tail_rows;
        bool                     df2_defer_commit_valid      = false;
        int64_t                  df2_defer_commit_round_c0   = -1;
        int64_t                  df2_defer_commit_next_c0    = -1;
        int                      df2_defer_commit_accept_row = 0;
        int32_t                  df2_defer_commit_next_pos   = -1;
    };
    std::vector<slot_ctx> slots;

    struct slot_run {
        int slot = 0;
        int r0   = 0;
        int len  = 0;
    };
    struct multi_argmax_sink {
        bool                 active = false;
        bool                 all_ok = false;
        int                  filled = 0;
        std::vector<int32_t> pids;
        std::vector<float>   pvals;
    };

    void   init(const std::map<std::string, ggml_tensor *> & t);
    void   load_files(const std::map<std::string, ggml_tensor *> & t);
    void   bind_weights(const std::string & role, int inst, const kernel & k, iov & in,
                        const std::map<std::string, AX_ENGINE_IO_BUFFER_T> & rt);
    std::map<std::string, AX_ENGINE_IO_BUFFER_T> build_target_wmap() const;
    AX_ENGINE_IO_BUFFER_T io(const axera_cmm & c, size_t off, size_t n) const {
        GGML_ASSERT(off + n <= c->size);
        return axera_io(c.get(), (char *) c->vir + off, n);
    }
    void    switch_slot(int sid);
    void    rebind_decode_active_slot();
    void    rebind_prefill_gdn(std::vector<call> & cg);
    void    rebind_df2_active_slot();
    bool    ensure_slot_pages(int64_t need_cells);
    void    release_slot_pages(int64_t keep_cells);
    void    sync_pages_cmm();
    void    sync_slot_own_pages_cmm(int sid);
    int32_t slot_phys_page(int64_t lp) const {
        if (n_slots <= 1) {
            return (int32_t) lp;
        }
        GGML_ASSERT(lp >= 0 && (size_t) lp < cur_phys_pages.size());
        return cur_phys_pages[(size_t) lp];
    }
    int32_t slot_pos_at(int64_t cell_idx, int axis, const int32_t * cur_p4, int64_t c0, int len) const;
    void    record_pos_hist(int64_t c0, int n, const int32_t * p4);
    void    init_batch8();
    void    ngram_rows(int64_t c0, int n, ggml_bf16_t * dst);
    void    ngram_rows_from_hist(const std::vector<int32_t> & h, int64_t c0, int n, ggml_bf16_t * dst);
    void    ngram_row_one(int64_t row, ggml_bf16_t * o, bool use_cache = true);
    void    init_ple_cmm_cache();
    void    release_ple_cmm_cache(const char * why);
    axera_cmm try_alloc_cmm_with_ple_fallback(size_t bytes, const char * tag, bool zero_init = false);
    bool    ensure_v8_logits_ready();
    void    round(int64_t s, int rows_valid, int set, bool head, const uint16_t * x, const int32_t * p4);
    void    rope_rows(int64_t c0, int n, const int32_t * p4);
    void    publish(ggml_tensor * logits, int graph_row, int n_out);
    void    publish_v8(ggml_tensor * logits, const std::vector<int32_t> & out_rows, int n_out);
    void    publish_many(const axera_cmm & src_logits, const int * src_rows, const int * dst_rows,
                         int pub_n, ggml_tensor * logits);
    void    publish_one_to(ggml_tensor * logits, int dst_row, multi_argmax_sink * sink);
    void    publish_v8_mapped(ggml_tensor * logits, const int * src_rows, const int * dst_rows,
                              int pub_n, multi_argmax_sink * sink);
    // DFlash2 & multi-slot batch helpers
    int         df2_has_8x4() const;
    void        df2_set_active(bool active);
    void        ensure_df2_ready();
    void        reset_df2_state();
    void        df2_trim_from(int32_t pos_from);
    void        df2_promote_accept_to_tail();
    void        flush_df2_gdn_deltas();
    void        flush_df2_tail_ctx();
    void        run_df2_tap_prefill_span(const std::array<std::vector<uint16_t>, 5> & taps,
                                         const std::vector<int32_t> & pos_list);
    void        commit_df2_cmm(int64_t next_c0, int accept_row);
    void        commit_df2_batch_job(const df2_state::commit_batch_job & job);
    void        commit_df2_row(int64_t next_c0, int accept_row, int64_t round_c0);
    void        df2_start_commit_async(int64_t next_c0, int accept_row);
    void        df2_start_commit_batch_async(const df2_state::commit_batch_job * jobs, int n);
    void        df2_wait_commit_async();
    bool        run_df2_verify8(int64_t c0, int n_valid, const uint16_t * x, const int32_t * p4, bool set_pending);
    void        df2_notify_accept(int n_accepted_total, int32_t next_pos);
    void        df2_notify_accept_seq(int32_t seq_id, int n_accepted_total, int32_t next_pos);
    void        df2_notify_reset(int32_t pos_from);
    void        df2_notify_reset_seq(int32_t seq_id, int32_t pos_from);
    void        df2_set_prefill_rem_seq(int32_t seq_id, int64_t rem_after);
    int         run_df2_draft_direct(int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min, int32_t * out_ids);
    int         run_df2_draft_direct_batch(int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                           const int32_t * anchor_pos, const int * n_max, float p_min,
                                           int32_t * out_ids, int * out_got);
    ggml_status run_batch8_decode_chunk(const slot_run * chunk, int B, const int32_t * row_toks,
                                        const int32_t * p4, bool mr, ggml_tensor * logits,
                                        const int * graph_to_out, multi_argmax_sink * sink);
    ggml_status run_df2_verify_8x4_chunk(const slot_run * chunk, int S, const int32_t * row_toks,
                                         const int32_t * p4, bool mr, ggml_tensor * logits,
                                         const int * graph_to_out, multi_argmax_sink * sink);
    ggml_status run_df2_verify_4x8_chunk(const slot_run * chunk, int S, const int32_t * row_toks,
                                         const int32_t * p4, bool mr, ggml_tensor * logits,
                                         const int * graph_to_out, multi_argmax_sink * sink);
    ggml_status run_prefill_packed(const std::vector<slot_run> & wave, ggml_tensor * logits,
                                   const int * graph_to_out, multi_argmax_sink * sink,
                                   const std::vector<int> * tail_rem_after = nullptr);
    size_t image_bytes() const { return GST->size + GQ->size + GK->size + GV->size + PST->size; }
};

void qwen38_flash::load_files(const std::map<std::string, ggml_tensor *> & t) {
    const std::string bind_path = man.dir + "/bind.json";
    std::ifstream bf(bind_path);
    if (!bf.good()) {
        GGML_ABORT("axera qwen38_flash: cannot read %s\n", bind_path.c_str());
    }
    bind = nlohmann::json::parse(bf);
    axera_timer tl("init: weight files");

    // Check bank source mode: auto (default: use .bin if all present, else direct streaming 4-shard GGUF -> CMM),
    // gguf (force direct GGUF -> CMM), or bin (force .bin files).
    std::string mode = "auto";
    if (const char * e = std::getenv("GGML_AXERA_Q38F_BANKS_SOURCE"); e && *e) {
        mode = e;
    }
    bool all_bins_present = true;
    for (const auto & name : bind.at("files")) {
        const std::string path = man.dir + "/" + name.get<std::string>();
        struct stat st{};
        if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            all_bins_present = false;
            break;
        }
    }
    const bool use_gguf = (mode == "gguf") || (mode == "auto" && !all_bins_present);

    if (use_gguf) {
        // Resolve any backing GGUF shard path from llama.cpp's file-mapped weight tensors.
        std::string gguf_path;
        for (const auto & cand_name : { "per_layer_token_embd.weight", "token_embd.weight",
                                        "output.weight", "blk.0.ffn_down_exps.weight" }) {
            auto it = t.find(cand_name);
            if (it == t.end()) {
                continue;
            }
            int         mfd  = -1;
            off_t       moff = 0;
            std::string mpath;
            if (axera_mapped_file_slice(it->second, &mfd, &moff, &mpath) && !mpath.empty()) {
                gguf_path = mpath;
                break;
            }
        }
        if (gguf_path.empty()) {
            GGML_ABORT("axera qwen38_flash: GGML_AXERA_Q38F_BANKS_SOURCE=%s requested direct GGUF load, "
                       "but no file-mapped GGUF tensor was found (use --mmap or place .bin files in %s)\n",
                       mode.c_str(), man.dir.c_str());
        }
        const auto shard_paths = q38f_gguf::discover_gguf_shards(gguf_path);
        q38f_gguf::sharded_gguf sg;
        try {
            sg.open_shards(shard_paths);
        } catch (const std::exception & e) {
            GGML_ABORT("axera qwen38_flash: failed to index GGUF shards from %s: %s\n", gguf_path.c_str(), e.what());
        }
        GGML_LOG_INFO("axera qwen38_flash: streaming weights directly from %zu GGUF shards (%zu tensors) into CMM (no .bin needed)\n",
                      shard_paths.size(), sg.tensors.size());

        const size_t nfiles = bind.at("files").size();
        files.resize(nfiles);
        std::vector<size_t> file_bytes(nfiles, 0);

        // Dedicated sequential CMM cache-flush thread overlaps AX_SYS_MflushCache with 16-thread NVMe pread + unpack.
        struct flush_job {
            size_t fi    = 0;
            size_t off   = 0;
            size_t bytes = 0;
        };
        std::mutex              fmu;
        std::condition_variable fcv;
        std::deque<flush_job>   fq;
        bool                    fstop = false;
        std::thread             fthr([&] {
            for (;;) {
                flush_job job;
                {
                    std::unique_lock<std::mutex> lk(fmu);
                    fcv.wait(lk, [&] { return fstop || !fq.empty(); });
                    if (fq.empty() && fstop) {
                        return;
                    }
                    job = fq.front();
                    fq.pop_front();
                }
                const axera_cmm & c = files[job.fi];
                if (c && job.bytes > 0) {
                    const size_t len = std::min(job.bytes, c->size - job.off);
                    if (len > 0) {
                        c->flush((char *) c->vir + job.off, len);
                    }
                }
            }
        });

        q38f_gguf::build_ops ops;
        ops.alloc_file = [&](size_t fi, size_t bytes) -> uint8_t * {
            GGML_ASSERT(fi < files.size());
            axera_cmm c = axera_cmm_alloc_bank(bytes);
            if (c->size > bytes) {
                memset((uint8_t *) c->vir + bytes, 0, c->size - bytes);
            }
            uint8_t * ptr  = (uint8_t *) c->vir;
            files[fi]      = std::move(c);
            file_bytes[fi] = bytes;
            return ptr;
        };
        ops.flush_slice = [&](size_t fi, size_t off, size_t bytes) {
            if (bytes == 0) {
                return;
            }
            {
                std::lock_guard<std::mutex> lk(fmu);
                fq.push_back({ fi, off, bytes });
            }
            fcv.notify_one();
        };
        ops.fadvise_dontneed = [](int fd, off_t off, off_t len) {
            axera_bg_fadvise_dontneed(fd, off, len);
        };
        ops.parallel_for = [](int64_t n, const std::function<void(int64_t)> & fn) {
            axera_host_pool().run(n, fn);
        };
        ops.log_info = [](const std::string & msg) {
            GGML_LOG_INFO("%s\n", msg.c_str());
        };

        q38f_gguf::build_stats st;
        try {
            st = q38f_gguf::build_all_banks(bind_path, sg.tensors, man.context, ops);
        } catch (const std::exception & e) {
            {
                std::lock_guard<std::mutex> lk(fmu);
                fstop = true;
            }
            fcv.notify_one();
            fthr.join();
            GGML_ABORT("axera qwen38_flash: direct GGUF -> CMM load failed: %s\n", e.what());
        }

        // Flush any alignment padding tails, drain flush thread, and release GGUF file pages from OS page cache.
        for (size_t fi = 0; fi < files.size(); ++fi) {
            if (files[fi] && files[fi]->size > file_bytes[fi]) {
                std::lock_guard<std::mutex> lk(fmu);
                fq.push_back({ fi, file_bytes[fi], files[fi]->size - file_bytes[fi] });
            }
        }
        {
            std::lock_guard<std::mutex> lk(fmu);
            fstop = true;
        }
        fcv.notify_one();
        const int64_t tf0 = ggml_time_us();
        fthr.join();
        const double flush_tail = (ggml_time_us() - tf0) / 1e6;
        axera_flush_file_pages();

        GGML_LOG_INFO("axera qwen38_flash: direct GGUF -> CMM complete: %.2f GiB in %.2f s "
                      "(experts=%.2fs dense=%.2fs embd+head=%.2fs rope=%.2fs flush_tail=%.2fs)\n",
                      st.total_cmm_bytes / 1073741824.0, st.total_sec + flush_tail,
                      st.experts_sec, st.dense_sec, st.embd_head_sec, st.rope_sec, flush_tail);
        return;
    }

    for (const auto & name : bind.at("files")) {
        const std::string path = man.dir + "/" + name.get<std::string>();
        const int         fd   = open(path.c_str(), O_RDONLY);
        struct stat       st;
        if (fd < 0 || fstat(fd, &st) != 0) {
            GGML_ABORT("axera qwen38_flash: cannot open %s\n", path.c_str());
        }
        const size_t size = (size_t) st.st_size;
        axera_cmm    c    = axera_cmm_alloc_bank(size);
        constexpr size_t CH = (size_t) 64 << 20;
        const int64_t    nch = (int64_t) ((size + CH - 1) / CH);
        std::atomic<bool> bad{ false };
        axera_host_pool().run(nch, [&](int64_t i) {
            const size_t off = (size_t) i * CH, n = std::min(CH, size - off);
            for (size_t d = 0; d < n;) {
                const ssize_t r = pread(fd, (char *) c->vir + off + d, n - d, (off_t) (off + d));
                if (r <= 0) {
                    bad = true;
                    return;
                }
                d += (size_t) r;
            }
            c->flush((char *) c->vir + off, n);
        });
        close(fd);
        if (bad) {
            GGML_ABORT("axera qwen38_flash: short read of %s\n", path.c_str());
        }
        GGML_LOG_INFO("axera qwen38_flash: %s %.2f GiB\n", name.get<std::string>().c_str(), size / 1073741824.0);
        files.push_back(std::move(c));
    }
}

// the role's weight ports for instance `inst` from bind.json, the runtime ports from rt; in the kernel's IO order
void qwen38_flash::bind_weights(const std::string & role, int inst, const kernel & k, iov & in,
                                const std::map<std::string, AX_ENGINE_IO_BUFFER_T> & rt) {
    const auto & w = bind.at("roles").at(role).at("instances").at((size_t) inst);
    in.clear();
    for (const io_desc & d : k.desc->in) {
        auto it = rt.find(d.name);
        if (it != rt.end()) {
            in.push_back(it->second);
            continue;
        }
        const axera_cmm * rope = d.name == "cos" ? &COSD : d.name == "sin" ? &SIND : d.name == "block_cos" ? &BCOSD :
                                 d.name == "block_sin" ? &BSIND : nullptr;
        if (rope) {
            in.push_back(io(*rope, 0, d.bytes));
            continue;
        }
        if (!w.contains(d.name)) {
            GGML_ABORT("axera qwen38_flash: %s input %s is neither a weight nor a runtime buffer\n", role.c_str(),
                       d.name.c_str());
        }
        const auto & e   = w.at(d.name);
        const size_t fi  = e.at(0).get<size_t>(), off = e.at(1).get<size_t>(), n = e.at(2).get<size_t>();
        GGML_ASSERT(n == d.bytes && fi < files.size());
        in.push_back(io(files[fi], off, n));
    }
}

std::map<std::string, AX_ENGINE_IO_BUFFER_T> qwen38_flash::build_target_wmap() const {
    const auto & dec_w = bind.at("roles").at("decode").at("instances").at(0);
    auto bind_dec = [&](const std::string & dname) -> AX_ENGINE_IO_BUFFER_T {
        const auto & e = dec_w.at(dname);
        return io(files[e.at(0).get<size_t>()], e.at(1).get<size_t>(), e.at(2).get<size_t>());
    };
    auto bind_contig = [&](const char * role, const char * pname) -> AX_ENGINE_IO_BUFFER_T {
        const auto & insts = bind.at("roles").at(role).at("instances");
        const size_t ni = insts.size();
        const auto & e0 = insts.at(0).at(pname);
        const size_t f0 = e0.at(0).get<size_t>(), o0 = e0.at(1).get<size_t>(), sz0 = e0.at(2).get<size_t>();
        for (size_t i = 1; i < ni; ++i) {
            const auto & ei = insts.at(i).at(pname);
            GGML_ASSERT(ei.at(0).get<size_t>() == f0 && ei.at(1).get<size_t>() == o0 + i * sz0 && ei.at(2).get<size_t>() == sz0);
        }
        return io(files[f0], o0, ni * sz0);
    };

    std::map<std::string, AX_ENGINE_IO_BUFFER_T> wmap;
    for (const char * k : {
        "ple_key", "ple_value", "ple_key_norm", "ple_query_norm", "ple_conv_norm", "ple_conv_weight",
        "gdn_attn_down", "gdn_attn_up", "gdn_attn_write", "gdn_mlp_down", "gdn_mlp_up", "gdn_mlp_write",
        "gdn_nvfp4_scales2",
        "qsa_attn_down", "qsa_attn_up", "qsa_attn_write", "qsa_mlp_down", "qsa_mlp_up", "qsa_mlp_write",
        "qsa_nvfp4_scales2",
        "final_gr_down", "final_gr_up", "final_gr_nvfp4_scales2",
        "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b", "gdn_w_o",
        "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_w_index_qk",
        "gdn_w_route", "gdn_w_scale_route", "gdn_w_scale2_route",
        "gdn_w_scale_gate", "gdn_w_scale2_gate", "gdn_w_scale_down", "gdn_w_scale2_down",
        "qsa_w_route", "qsa_w_scale_route", "qsa_w_scale2_route",
        "qsa_w_scale_gate", "qsa_w_scale2_gate", "qsa_w_scale_down", "qsa_w_scale2_down",
    }) {
        wmap[k] = bind_dec(k);
    }
    for (int seg = 0; seg < 3; ++seg) {
        for (int ph = 0; ph < 4; ++ph) {
            const std::string eg = "expert_gate_" + std::to_string(seg) + "_" + std::to_string(ph);
            const std::string ed = "expert_down_" + std::to_string(seg) + "_" + std::to_string(ph);
            wmap[eg] = bind_dec(eg);
            wmap[ed] = bind_dec(ed);
        }
    }
    const std::pair<const char *, const char *> dec_aliases[] = {
        { "gdn_attn_down_s",  "gdn_nvfp4_scale_attn_down" },
        { "gdn_attn_up_s",    "gdn_nvfp4_scale_attn_up" },
        { "gdn_attn_write_s", "gdn_nvfp4_scale_attn_write" },
        { "gdn_mlp_down_s",   "gdn_nvfp4_scale_mlp_down" },
        { "gdn_mlp_up_s",     "gdn_nvfp4_scale_mlp_up" },
        { "gdn_mlp_write_s",  "gdn_nvfp4_scale_mlp_write" },
        { "qsa_attn_down_s",  "qsa_nvfp4_scale_attn_down" },
        { "qsa_attn_up_s",    "qsa_nvfp4_scale_attn_up" },
        { "qsa_attn_write_s", "qsa_nvfp4_scale_attn_write" },
        { "qsa_mlp_down_s",   "qsa_nvfp4_scale_mlp_down" },
        { "qsa_mlp_up_s",     "qsa_nvfp4_scale_mlp_up" },
        { "qsa_mlp_write_s",  "qsa_nvfp4_scale_mlp_write" },
        { "final_gr_down_s",  "final_gr_nvfp4_scale_down" },
        { "final_gr_up_s",    "final_gr_nvfp4_scale_up" },
        { "gdn_w_q_s",  "gdn_w_q_scale" },  { "gdn_w_q_s2", "gdn_w_q_scale2" },
        { "gdn_w_k_s",  "gdn_w_k_scale" },  { "gdn_w_k_s2", "gdn_w_k_scale2" },
        { "gdn_w_v_s",  "gdn_w_v_scale" },  { "gdn_w_v_s2", "gdn_w_v_scale2" },
        { "gdn_w_z_s",  "gdn_w_z_scale" },  { "gdn_w_z_s2", "gdn_w_z_scale2" },
        { "gdn_w_a_s",  "gdn_w_a_scale" },  { "gdn_w_a_s2", "gdn_w_a_scale2" },
        { "gdn_w_b_s",  "gdn_w_b_scale" },  { "gdn_w_b_s2", "gdn_w_b_scale2" },
        { "gdn_w_o_s",  "gdn_w_o_scale" },  { "gdn_w_o_s2", "gdn_w_o_scale2" },
        { "qsa_w_q_s",  "qsa_nvfp4_scale_w_q" },
        { "qsa_w_k_s",  "qsa_nvfp4_scale_w_k" },
        { "qsa_w_v_s",  "qsa_nvfp4_scale_w_v" },
        { "qsa_w_o_s",  "qsa_nvfp4_scale_w_o" },
        { "gdn_w_sh_gate",    "gdn_w_shared_expert_mlp_gate" },
        { "gdn_w_sh_gate_s",  "gdn_w_scale_shared_expert_mlp_gate" },
        { "gdn_w_sh_gate_s2", "gdn_w_scale2_shared_expert_mlp_gate" },
        { "gdn_w_sh_up",      "gdn_w_shared_expert_mlp_up" },
        { "gdn_w_sh_up_s",    "gdn_w_scale_shared_expert_mlp_up" },
        { "gdn_w_sh_up_s2",   "gdn_w_scale2_shared_expert_mlp_up" },
        { "gdn_w_sh_down",    "gdn_w_shared_expert_mlp_down" },
        { "gdn_w_sh_down_s",  "gdn_w_scale_shared_expert_mlp_down" },
        { "gdn_w_sh_down_s2", "gdn_w_scale2_shared_expert_mlp_down" },
        { "qsa_w_sh_gate",    "qsa_w_shared_gate" },
        { "qsa_w_sh_gate_s",  "qsa_nvfp4_scale_w_shared_gate" },
        { "qsa_w_sh_up",      "qsa_w_shared_up" },
        { "qsa_w_sh_up_s",    "qsa_nvfp4_scale_w_shared_up" },
        { "qsa_w_sh_down",    "qsa_w_shared_down" },
        { "qsa_w_sh_down_s",  "qsa_nvfp4_scale_w_shared_down" },
        { "lm_head_w",  "lm_head_weight" },
        { "lm_head_s",  "lm_head_scale" },
        { "lm_head_s2", "lm_head_scale2" },
    };
    for (const auto & [k, d] : dec_aliases) {
        wmap[k] = bind_dec(d);
    }
    const auto & roles_j = bind.at("roles");
    const char * qsa_role = roles_j.contains("qsa.pm")
        ? "qsa.pm"
        : (roles_j.contains("qsa.dense") ? "qsa.dense" : "qsa.sparse");
    wmap["gdn_attn_norm"]          = bind_contig("gdn",     "gr_norm");
    wmap["gdn_mlp_norm"]           = bind_contig("moe_gdn", "gr_norm");
    wmap["qsa_attn_norm"]          = bind_contig(qsa_role,  "gr_norm");
    wmap["qsa_mlp_norm"]           = bind_contig("moe_qsa", "gr_norm");
    wmap["final_gr_norm"]          = bind_contig("head",    "gr_norm");
    wmap["gdn_w_q_conv"]           = bind_contig("gdn",     "w_q_conv");
    wmap["gdn_w_k_conv"]           = bind_contig("gdn",     "w_k_conv");
    wmap["gdn_w_v_conv"]           = bind_contig("gdn",     "w_v_conv");
    wmap["gdn_a_log"]              = bind_contig("gdn",     "a_log");
    wmap["gdn_dt_bias"]            = bind_contig("gdn",     "dt_bias");
    wmap["gdn_o_norm_w"]           = bind_contig("gdn",     "o_norm_w");
    wmap["qsa_w_q_norm"]           = bind_contig(qsa_role,  "w_q_norm");
    wmap["qsa_w_k_norm"]           = bind_contig(qsa_role,  "w_k_norm");
    wmap["qsa_w_index_q_norm"]     = bind_contig(qsa_role,  "w_index_q_norm");
    wmap["qsa_w_index_k_norm"]     = bind_contig(qsa_role,  "w_index_k_norm");
    wmap["gdn_shared_expert_gate"] = bind_contig("moe_gdn", "shared_expert_gate");
    wmap["qsa_shared_expert_gate"] = bind_contig("moe_qsa", "shared_expert_gate");
    return wmap;
}

void qwen38_flash::init(const std::map<std::string, ggml_tensor *> & t) {
    axera_timer ti("init");
    {  // n-gram metadata and table
        std::ifstream f(man.dir + "/ngram.json");
        if (!f.good()) {
            GGML_ABORT("axera qwen38_flash: cannot read %s/ngram.json\n", man.dir.c_str());
        }
        const nlohmann::json j = nlohmann::json::parse(f);
        const auto &         cj = j.contains("model_config") ? j.at("model_config") : j;
        ng.size      = cj.at("ngram_size").get<int>();
        ng.heads_per = cj.at("heads_per_ngram").get<int>();
        ng.eos       = cj.at("eos_token_id").get<int32_t>();
        ng.image     = cj.at("image_token_id").get<int32_t>();
        ng.mult      = cj.at("layer_multipliers").get<std::vector<int64_t>>();
        ng.offsets   = cj.at("head_offsets").get<std::vector<int64_t>>();
        ng.sizes     = cj.at("head_vocab_sizes").get<std::vector<int64_t>>();
        GGML_ASSERT((int) ng.mult.size() == ng.size && ng.offsets.size() == ng.sizes.size() &&
                    (int) ng.offsets.size() == (ng.size - 1) * ng.heads_per);
        ple_table = t.at("per_layer_token_embd.weight");
        GGML_ASSERT(ple_table->type == GGML_TYPE_Q8_0);
        ple_row   = (int) ple_table->ne[0];
        ple_row_b = ggml_row_size(ple_table->type, ple_row);
        ple_data  = (const uint8_t *) ple_table->data;
        GGML_ASSERT((int) ng.offsets.size() * ple_row == H);
    }
    load_files(t);
    {  // the rotary tables: rope.bin's cos, block_cos, sin, block_sin (by position) seed the by-cell copies
        const auto & fl = bind.at("files");
        size_t       ri = fl.size();
        for (size_t i = 0; i < fl.size(); ++i) {
            if (fl[i].get<std::string>() == "rope.bin") {
                ri = i;
            }
        }
        GGML_ASSERT(ri < files.size());
        const size_t tb = (size_t) man.context * ROT * sizeof(uint16_t), bb = tb / 4;
        GGML_ASSERT(files[ri]->size == 2 * (tb + bb));
        const char * r = (const char *) files[ri]->vir;
        cos0  = (const uint16_t *) r;
        sin0  = (const uint16_t *) (r + tb + bb);
        COSD  = axera_cmm_alloc(tb);
        BCOSD = axera_cmm_alloc(bb);
        SIND  = axera_cmm_alloc(tb);
        BSIND = axera_cmm_alloc(bb);
        size_t o = 0;
        for (const axera_cmm * c : { &COSD, &BCOSD, &SIND, &BSIND }) {
            memcpy((*c)->vir, r + o, (*c)->size);
            (*c)->flush();
            o += (*c)->size;
        }
        rope_pos_cache.resize((size_t) man.context);
        for (int64_t i = 0; i < man.context; ++i) {
            rope_pos_cache[(size_t) i] = (int32_t) i;
        }
    }

    const kernel & dk = man.get("decode");
    auto bytes_of = [&](const kernel & k, const char * n) { return k.desc->in.at(k.input(n)).bytes; };
    const uint32_t req_slots   = axera_n_seq_max();
    n_slots                    = std::clamp<int>(req_slots > 0 ? (int) req_slots : 1, 1, MAX_SLOTS);
    const uint32_t req_ctx_seq = axera_n_ctx_seq();
    seq_context                = (n_slots > 1 && req_ctx_seq > 0)
        ? std::min<int64_t>((int64_t) req_ctx_seq, man.context)
        : man.context;
    active_slot = 0;

    // the state, in the decode kernel's layouts
    const size_t gst_sz = bytes_of(dk, "gdn_state_in");
    const size_t gq_sz  = bytes_of(dk, "gdn_q_conv_state_in");
    const size_t gk_sz  = bytes_of(dk, "gdn_k_conv_state_in");
    const size_t gv_sz  = bytes_of(dk, "gdn_v_conv_state_in");
    const size_t pst_sz = bytes_of(dk, "ple_state");
    if (n_slots > 1) {
        // Always allocate MAX_SLOTS (8) contiguous slices so Batch8 / Verify_8x4 validate exact pool nSize!
        pool_GST = axera_cmm_alloc((size_t) MAX_SLOTS * gst_sz);
        pool_GQ  = axera_cmm_alloc((size_t) MAX_SLOTS * gq_sz);
        pool_GK  = axera_cmm_alloc((size_t) MAX_SLOTS * gk_sz);
        pool_GV  = axera_cmm_alloc((size_t) MAX_SLOTS * gv_sz);
        pool_PST = axera_cmm_alloc((size_t) MAX_SLOTS * pst_sz);
        axera_host_pool().run(MAX_SLOTS, [&](int64_t s) {
            auto clr = [&](const axera_cmm & p, size_t one_b) {
                char * dst = (char *) p->vir + (size_t) s * one_b;
                memset(dst, 0, one_b);
                p->flush(dst, one_b);
            };
            clr(pool_GST, gst_sz);
            clr(pool_GQ,  gq_sz);
            clr(pool_GK,  gk_sz);
            clr(pool_GV,  gv_sz);
            clr(pool_PST, pst_sz);
        });
        slots.resize((size_t) n_slots);
        for (int s = 0; s < n_slots; ++s) {
            slots[(size_t) s].gst = axera_cmm_view(pool_GST.get(), (size_t) s * gst_sz, gst_sz);
            slots[(size_t) s].gq  = axera_cmm_view(pool_GQ.get(),  (size_t) s * gq_sz,  gq_sz);
            slots[(size_t) s].gk  = axera_cmm_view(pool_GK.get(),  (size_t) s * gk_sz,  gk_sz);
            slots[(size_t) s].gv  = axera_cmm_view(pool_GV.get(),  (size_t) s * gv_sz,  gv_sz);
            slots[(size_t) s].pst = axera_cmm_view(pool_PST.get(), (size_t) s * pst_sz, pst_sz);
            slots[(size_t) s].hist.assign((size_t) seq_context, 0);
            slots[(size_t) s].df2_accept_ctx_raw.assign(8 * (size_t) H, (uint16_t) 0);
        }
        GST.swap(slots[0].gst);
        GQ.swap(slots[0].gq);
        GK.swap(slots[0].gk);
        GV.swap(slots[0].gv);
        PST.swap(slots[0].pst);
        free_phys_pages.clear();
        free_phys_pages.reserve((size_t) QPAGES);
        for (int p = QPAGES - 1; p >= 0; --p) {
            free_phys_pages.push_back(p);
        }
        cur_phys_pages.clear();
        cur_pages_ver    = 1;
        pages_synced_sid = -1;
        pages_synced_ver = 0;
    } else {
        GST = axera_cmm_alloc(gst_sz);
        GQ  = axera_cmm_alloc(gq_sz);
        GK  = axera_cmm_alloc(gk_sz);
        GV  = axera_cmm_alloc(gv_sz);
        PST = axera_cmm_alloc(pst_sz);
    }
    CACHE = axera_cmm_alloc(bytes_of(dk, "cache"));
    INDEX = axera_cmm_alloc(bytes_of(dk, "index_cache"));
    RAW   = axera_cmm_alloc(bytes_of(dk, "raw_tail"));
    gst_b = GST->size / NG, gq_b = GQ->size / NG, gk_b = GK->size / NG, gv_b = GV->size / NG;
    cache_pg = CACHE->size / ((size_t) NQ * QPAGES), index_pg = INDEX->size / ((size_t) NQ * QPAGES);
    raw_pg   = RAW->size / ((size_t) NQ * QPAGES);
    GGML_ASSERT(cache_pg * NQ * QPAGES == CACHE->size && cache_pg == (size_t) 2 * PG * 2 * 256 * 2);

    // decode: coalesce small dynamic inputs into one contiguous CMM arena (1 flush ioctl/token)
    tok1_b  = bytes_of(dk, "token_ids");
    pos1_b  = bytes_of(dk, "positions");
    ind1_b  = bytes_of(dk, "indptr");
    pemb1_b = bytes_of(dk, "ple_embedding");
    tok1_off  = 0;
    pos1_off  = GGML_PAD(tok1_off + tok1_b, AXERA_ALIGNMENT);
    ind1_off  = GGML_PAD(pos1_off + pos1_b, AXERA_ALIGNMENT);
    pemb1_off = GGML_PAD(ind1_off + ind1_b, AXERA_ALIGNMENT);
    DEC_DYN   = axera_cmm_alloc(GGML_PAD(pemb1_off + pemb1_b, AXERA_ALIGNMENT));
    PAGES  = axera_cmm_alloc(bytes_of(dk, "pages"));
    HB     = axera_cmm_alloc(bytes_of(dk, "hidden_buffer"));
    LOGITS = axera_cmm_alloc(dk.desc->out.at(dk.output("output")).bytes);
    NEXT   = axera_cmm_alloc(std::max<size_t>(64, dk.desc->out.at(dk.output("next_token_ids")).bytes));
    {
        int32_t * pg = (int32_t *) PAGES->vir;  // the page table is the identity of each layer's pages
        for (int i = 0; i < QPAGES; ++i) {
            pg[i] = i;
        }
        PAGES->flush();
    }
    {
        std::map<std::string, AX_ENGINE_IO_BUFFER_T> rt = {
            { "token_ids", io(DEC_DYN, tok1_off, tok1_b) },
            { "positions", io(DEC_DYN, pos1_off, pos1_b) },
            { "pages", axera_io(PAGES) },
            { "indptr", io(DEC_DYN, ind1_off, ind1_b) },
            { "ple_embedding", io(DEC_DYN, pemb1_off, pemb1_b) },
            { "hidden_buffer", axera_io(HB) },
            { "gdn_state_in", axera_io(GST) }, { "gdn_q_conv_state_in", axera_io(GQ) },
            { "gdn_k_conv_state_in", axera_io(GK) }, { "gdn_v_conv_state_in", axera_io(GV) },
            { "cache", axera_io(CACHE) }, { "index_cache", axera_io(INDEX) }, { "raw_tail", axera_io(RAW) },
            { "ple_state", axera_io(PST) },
        };
        bind_weights("decode", 0, dk, dec_in, rt);
        dec_slot_gst = dk.find_input("gdn_state_in");
        dec_slot_gq  = dk.find_input("gdn_q_conv_state_in");
        dec_slot_gk  = dk.find_input("gdn_k_conv_state_in");
        dec_slot_gv  = dk.find_input("gdn_v_conv_state_in");
        dec_slot_pst = dk.find_input("ple_state");
        dec_out.clear();
        for (const io_desc & d : dk.desc->out) {
            dec_out.push_back(d.name == "output" ? axera_io(LOGITS, d.bytes) : axera_io(NEXT, d.bytes));
        }
    }

    // prefill buffers (the 4096-row round's sizes; when W1 packed prefill is enabled on n_slots > 1,
    // ACT[0..1] and EMB double to 2*ROUND rows so a slot at p0<=15 can bind full 4096-row W1 kernels safely)
    const kernel & gk = man.get("gdn");
    const kernel & mk = man.get("moe_gdn");
    const kernel & hk = man.get("head");
    has_w1_qsa       = man.has("qsa.dense") && man.has("qsa.sparse");
    has_w1_qsa_tuned = man.has("qsa.tuned");
    has_w1_qsa_pm_qo = man.has("qsa.pm.qo") && man.get("qsa.pm.qo").find_input("qo_indptr") >= 0;
    has_w1_ple       = man.has("ple") && man.get("ple").find_input("qo_indptr") >= 0;
    has_w1_embed     = man.has("embed") && man.get("embed").find_input("qo_indptr") >= 0;
    const bool packed_env_on = [] {
        const char * e = std::getenv("GGML_AXERA_Q38F_PACKED_PREFILL");
        return !e || !*e || std::atoi(e) != 0;
    }();
    packed_prefill_ready = (n_slots > 1) && has_w1_qsa && has_w1_ple && has_w1_embed && packed_env_on;
    const size_t act_rows = packed_prefill_ready ? (size_t) (2 * ROUND) : (size_t) ROUND;
    for (auto & a : ACT) {
        a = axera_cmm_alloc(act_rows * ROW_B);
    }
    TOKR = axera_cmm_alloc((size_t) ROUND * sizeof(int32_t));
    POSR = axera_cmm_alloc((size_t) ROUND * sizeof(int32_t));
    QO   = axera_cmm_alloc(2 * sizeof(int32_t));
    GIND = axera_cmm_alloc(2 * sizeof(int32_t));
    KVL  = axera_cmm_alloc(sizeof(int32_t));
    QIND = axera_cmm_alloc(2 * sizeof(int32_t));
    EMB  = axera_cmm_alloc(act_rows * H * sizeof(ggml_bf16_t));
    if (packed_prefill_ready) {
        pack_TOKR = axera_cmm_alloc((size_t) MAX_SLOTS * ROUND * sizeof(int32_t));
        pack_POSR = axera_cmm_alloc((size_t) MAX_SLOTS * ROUND * sizeof(int32_t));
        pack_QO   = axera_cmm_alloc((size_t) MAX_SLOTS * AXERA_ALIGNMENT);
        pack_GIND = axera_cmm_alloc((size_t) MAX_SLOTS * AXERA_ALIGNMENT);
        pack_KVL  = axera_cmm_alloc((size_t) MAX_SLOTS * AXERA_ALIGNMENT);
        pack_QIND = axera_cmm_alloc((size_t) MAX_SLOTS * AXERA_ALIGNMENT);
    }
    if (gk.find_input("gr_mixed_workspace") >= 0) {
        GRWS = axera_cmm_alloc(bytes_of(gk, "gr_mixed_workspace"));
    }
    MMIX = axera_cmm_alloc(bytes_of(mk, "gr_mixed"));
    MINJ = axera_cmm_alloc(bytes_of(mk, "gr_injection"));
    MBR  = axera_cmm_alloc(bytes_of(mk, "gr_branch"));
    HSCR = axera_cmm_alloc(bytes_of(hk, "scratch"));
    HLOG = axera_cmm_alloc(hk.desc->out.at(hk.output("logits")).bytes);
    HTOK = axera_cmm_alloc(std::max<size_t>(64, hk.desc->out.at(hk.output("token")).bytes));

    // The chain: embed writes ACT[0]; layer 0 attention ACT[0] -> ACT[1], its MoE back to ACT[0]; the PLE
    // ACT[0] -> ACT[1]; layers 1 .. 47 attention ACT[1] -> ACT[0], MoE ACT[0] -> ACT[1]; the head reads ACT[1].
    auto build = [&](const std::string & key, const std::string & role) {
        const kernel &         k      = man.get(role);
        const auto &           layers = bind.at("roles").at(role).at("layers");
        std::vector<call> &    v      = calls[key];
        v.assign(layers.size(), {});
        const bool   is_qsa = role.find("qsa") != std::string::npos && role.find("moe") == std::string::npos;
        const bool   is_moe = role.find("moe") != std::string::npos;
        const size_t rows   = bytes_of(k, is_qsa || is_moe ? "residual" : "x") / ROW_B;
        for (size_t i = 0; i < layers.size(); ++i) {
            const int L   = layers[i].get<int>();
            const int src = L == 0 ? 0 : 1, oth = 1 - src;
            const int blk = L / 4, grow = blk * 3 + L % 4;
            std::map<std::string, AX_ENGINE_IO_BUFFER_T> rt;
            if (is_qsa) {
                rt["residual"]    = io(ACT[src], 0, rows * ROW_B);
                rt["positions"]   = io(POSR, 0, rows * sizeof(int32_t));
                rt["pages"]       = io(PAGES, 0, bytes_of(k, "pages"));
                rt["indptr"]      = axera_io(QIND);
                rt["cache"]       = io(CACHE, (size_t) blk * QPAGES * cache_pg, bytes_of(k, "cache"));
                rt["index_cache"] = io(INDEX, (size_t) blk * QPAGES * index_pg, bytes_of(k, "index_cache"));
                rt["raw_tail"]    = io(RAW, (size_t) blk * QPAGES * raw_pg, bytes_of(k, "raw_tail"));
                if (k.find_input("qo_indptr") >= 0) {
                    rt["qo_indptr"] = axera_io(QO);
                }
            } else if (is_moe) {
                rt["residual"]     = io(ACT[oth], 0, rows * ROW_B);
                rt["gr_mixed"]     = io(MMIX, 0, bytes_of(k, "gr_mixed"));
                rt["gr_injection"] = io(MINJ, 0, bytes_of(k, "gr_injection"));
                rt["gr_branch"]    = io(MBR, 0, bytes_of(k, "gr_branch"));
            } else {  // gdn
                rt["x"]               = io(ACT[src], 0, rows * ROW_B);
                rt["qo_indptr"]       = axera_io(QO);
                if (k.find_input("indptr") >= 0) {
                    rt["indptr"] = axera_io(GIND);
                }
                if (k.find_input("kv_last_page_len") >= 0) {
                    rt["kv_last_page_len"] = axera_io(KVL);
                }
                rt["state_in"]        = io(GST, (size_t) grow * gst_b, gst_b);
                rt["q_conv_state_in"] = io(GQ, (size_t) grow * gq_b, gq_b);
                rt["k_conv_state_in"] = io(GK, (size_t) grow * gk_b, gk_b);
                rt["v_conv_state_in"] = io(GV, (size_t) grow * gv_b, gv_b);
                if (k.find_input("gr_mixed_workspace") >= 0) {
                    rt["gr_mixed_workspace"] = io(GRWS, 0, bytes_of(k, "gr_mixed_workspace"));
                }
            }
            call & c = v[i];
            c.k      = &k;
            bind_weights(role, (int) i, k, c.in, rt);
            GGML_ASSERT(k.desc->out.size() == 1);
            c.out.push_back(io(ACT[is_moe ? src : oth], 0, rows * ROW_B));
        }
    };
    for (const int set : SETS) {
        const std::string pre = set == ROUND ? "" : "r" + std::to_string(set) + ".";
        for (const auto & [role, d] : man.kernels) {
            if (role.rfind(pre, 0) != 0) {
                continue;
            }
            const std::string st = role.substr(pre.size());
            if (st == "gdn" || st == "moe_gdn" || st == "moe_qsa" || st.rfind("qsa.", 0) == 0) {
                build(role, role);
            }
        }
        const std::string erole = man.has(pre + "embed") ? (pre + "embed") : "embed";
        const kernel &    k     = man.get(erole);
        const size_t      erows = bytes_of(k, "token_ids") / sizeof(int32_t);
        call &            ec    = embed_call[set];
        ec.k                    = &k;
        std::map<std::string, AX_ENGINE_IO_BUFFER_T> ert = {
            { "token_ids", io(TOKR, 0, erows * sizeof(int32_t)) },
        };
        if (k.find_input("qo_indptr") >= 0) {
            ert["qo_indptr"] = axera_io(QO);
        }
        bind_weights(erole, 0, k, ec.in, ert);
        ec.out = { io(ACT[0], 0, erows * ROW_B) };
    }
    if (has_w1_ple) {
        const kernel & pk       = man.get("ple");
        const size_t   ple_rows = bytes_of(pk, "residual") / ROW_B;
        ple_call.k              = &pk;
        std::map<std::string, AX_ENGINE_IO_BUFFER_T> prt = {
            { "residual",   io(ACT[0], 0, ple_rows * ROW_B) },
            { "embedding",  io(EMB,    0, ple_rows * H * sizeof(ggml_bf16_t)) },
            { "conv_state", axera_io(PST) },
            { "qo_indptr",  axera_io(QO) },
        };
        bind_weights("ple", 0, pk, ple_call.in, prt);
        ple_slot_pst = pk.find_input("conv_state");
        ple_call.out = { io(ACT[1], 0, ple_rows * ROW_B) };
    }
    GGML_LOG_INFO("axera qwen38_flash: prefill dispatch=%s (w1_qsa=%d qsa_tuned=%d qsa_pm_qo=%d w1_ple=%d w1_embed=%d gdn_ws=%d packed=%d)\n",
                  (has_w1_qsa || has_w1_ple || has_w1_embed) ? "w1" : "shipping",
                  (int) has_w1_qsa, (int) has_w1_qsa_tuned, (int) has_w1_qsa_pm_qo,
                  (int) has_w1_ple, (int) has_w1_embed, GRWS ? 1 : 0, (int) packed_prefill_ready);
    head_call.k = &hk;  // residual: the round's last row (bound per call)
    bind_weights("head", 0, hk, head_call.in,
                 { { "residual", io(ACT[1], 0, ROW_B) }, { "scratch", axera_io(HSCR) } });
    for (const io_desc & d : hk.desc->out) {
        head_call.out.push_back(d.name == "logits" ? axera_io(HLOG, d.bytes) : axera_io(HTOK, d.bytes));
    }

    if (n_slots <= 1) {
        hist.assign((size_t) man.context, 0);
    }
    {
        const auto & dec_w = bind.at("roles").at("decode").at("instances").at(0);
        if (dec_w.contains("embedding_weight")) {
            const auto & e = dec_w.at("embedding_weight");
            const size_t fi = e.at(0).get<size_t>(), off = e.at(1).get<size_t>(), n = e.at(2).get<size_t>();
            if (fi < files.size() && off + n <= files[fi]->size && n == (size_t) VOCAB * H * sizeof(uint16_t)) {
                embd_bf16 = (const uint16_t *) ((const char *) files[fi]->vir + off);
            }
        }
    }
    if (n_slots > 1) {
        for (int s = 0; s < n_slots; ++s) {
            slots[(size_t) s].seq = std::make_unique<seqstate>(*this, seq_config_env(1, 0));
            if (df2.active) {
                slots[(size_t) s].seq->set_verify_caps(q38fn_dflash2::DF2_BLOCK_SIZE, 1);
            }
        }
        seq.swap(slots[0].seq);
        hist.swap(slots[0].hist);
    } else {
        seq = std::make_unique<seqstate>(*this, seq_config_env(1, 0));
        if (df2.active) {
            seq->set_verify_caps(q38fn_dflash2::DF2_BLOCK_SIZE, 1);
        }
    }
    if (const char * am = std::getenv("GGML_AXERA_Q38F_ARGMAX"); am && *am) {
        use_npu_argmax = std::atoi(am) != 0;
    }
    inited = true;
    if (n_slots > 1) {
        init_batch8();
        if (df2.active && !df2.ready) {
            ensure_df2_ready();
        }
    }
    init_ple_cmm_cache();
    size_t wb = 0;
    for (const auto & f : files) {
        wb += f->size;
    }
    const size_t state_b = (n_slots > 1
        ? (pool_GST->size + pool_GQ->size + pool_GK->size + pool_GV->size + pool_PST->size)
        : image_bytes()) + CACHE->size + INDEX->size + RAW->size;
    GGML_LOG_INFO("axera qwen38_flash: weights %.1f GiB, state %.2f GiB (n_slots=%d seq_ctx=%lld), "
                  "ple_cmm_cache %.2f GiB (%zu slabs, %zu slots), %lld cells\n",
                  wb / 1073741824.0,
                  state_b / 1073741824.0,
                  n_slots, (long long) seq_context,
                  ple_cmm_bytes / 1073741824.0,
                  ple_cmm_slabs.size(),
                  ple_cmm_slots,
                  (long long) man.context);
}

void qwen38_flash::rebind_decode_active_slot() {
    if (dec_slot_gst >= 0) dec_in[(size_t) dec_slot_gst] = axera_io(GST);
    if (dec_slot_gq  >= 0) dec_in[(size_t) dec_slot_gq]  = axera_io(GQ);
    if (dec_slot_gk  >= 0) dec_in[(size_t) dec_slot_gk]  = axera_io(GK);
    if (dec_slot_gv  >= 0) dec_in[(size_t) dec_slot_gv]  = axera_io(GV);
    if (dec_slot_pst >= 0) dec_in[(size_t) dec_slot_pst] = axera_io(PST);
    if (has_w1_ple && ple_slot_pst >= 0) ple_call.in[(size_t) ple_slot_pst] = axera_io(PST);
}

void qwen38_flash::rebind_prefill_gdn(std::vector<call> & cg) {
    if (n_slots <= 1 || cg.empty()) {
        return;
    }
    const kernel & k = *cg[0].k;
    const int p_st = k.find_input("state_in");
    const int p_q  = k.find_input("q_conv_state_in");
    const int p_k  = k.find_input("k_conv_state_in");
    const int p_v  = k.find_input("v_conv_state_in");
    for (size_t i = 0; i < cg.size(); ++i) {
        if (p_st >= 0) cg[i].in[(size_t) p_st] = io(GST, i * gst_b, gst_b);
        if (p_q  >= 0) cg[i].in[(size_t) p_q]  = io(GQ,  i * gq_b,  gq_b);
        if (p_k  >= 0) cg[i].in[(size_t) p_k]  = io(GK,  i * gk_b,  gk_b);
        if (p_v  >= 0) cg[i].in[(size_t) p_v]  = io(GV,  i * gv_b,  gv_b);
    }
}

void qwen38_flash::rebind_df2_active_slot() {
    if (!df2.ready) {
        return;
    }
    constexpr size_t SZ_DELTA_K    = (size_t) NG * 48 * 8 * 128 * 2;
    constexpr size_t SZ_DELTA_U    = (size_t) NG * 48 * 8 * 128 * 4;
    constexpr size_t SZ_DELTA_G    = (size_t) NG * 48 * 8 * 4;
    constexpr size_t SZ_DELTA_CONV = (size_t) NG * 8 * 10240 * 2;
    for (int os = 0; os < 2; ++os) {
        const int ps = 1 - os;
        if (df2.v8_slot_gst >= 0) df2.v8_in[os][(size_t) df2.v8_slot_gst] = axera_io(GST);
        if (df2.v8_slot_gq  >= 0) df2.v8_in[os][(size_t) df2.v8_slot_gq]  = axera_io(GQ);
        if (df2.v8_slot_gk  >= 0) df2.v8_in[os][(size_t) df2.v8_slot_gk]  = axera_io(GK);
        if (df2.v8_slot_gv  >= 0) df2.v8_in[os][(size_t) df2.v8_slot_gv]  = axera_io(GV);
        if (df2.v8_slot_pst >= 0) df2.v8_in[os][(size_t) df2.v8_slot_pst] = axera_io(PST);
        if (df2.v8_slot_pk  >= 0) df2.v8_in[os][(size_t) df2.v8_slot_pk]  = axera_io(df2.delta_k[ps], SZ_DELTA_K);
        if (df2.v8_slot_pu  >= 0) df2.v8_in[os][(size_t) df2.v8_slot_pu]  = axera_io(df2.delta_u[ps], SZ_DELTA_U);
        if (df2.v8_slot_pg  >= 0) df2.v8_in[os][(size_t) df2.v8_slot_pg]  = axera_io(df2.delta_g[ps], SZ_DELTA_G);
        if (df2.v8_slot_pc  >= 0) df2.v8_in[os][(size_t) df2.v8_slot_pc]  = axera_io(df2.delta_conv[ps], SZ_DELTA_CONV);
        if (df2.v8_out_ok   >= 0) df2.v8_out[os][(size_t) df2.v8_out_ok]  = axera_io(df2.delta_k[os], SZ_DELTA_K);
        if (df2.v8_out_ou   >= 0) df2.v8_out[os][(size_t) df2.v8_out_ou]  = axera_io(df2.delta_u[os], SZ_DELTA_U);
        if (df2.v8_out_og   >= 0) df2.v8_out[os][(size_t) df2.v8_out_og]  = axera_io(df2.delta_g[os], SZ_DELTA_G);
        if (df2.v8_out_oc   >= 0) df2.v8_out[os][(size_t) df2.v8_out_oc]  = axera_io(df2.delta_conv[os], SZ_DELTA_CONV);
    }
    if (df2.draft_slot_kv_k   >= 0) df2.k_draft.in[(size_t) df2.draft_slot_kv_k]       = axera_io(df2.draft_kv_k);
    if (df2.draft_slot_kv_v   >= 0) df2.k_draft.in[(size_t) df2.draft_slot_kv_v]       = axera_io(df2.draft_kv_v);
    if (df2.ctx_pre_slot_kv_k >= 0) df2.k_ctx_prefill.in[(size_t) df2.ctx_pre_slot_kv_k] = axera_io(df2.draft_kv_k);
    if (df2.ctx_pre_slot_kv_v >= 0) df2.k_ctx_prefill.in[(size_t) df2.ctx_pre_slot_kv_v] = axera_io(df2.draft_kv_v);
    if (df2.tap_pre_slot_kv_k >= 0) df2.k_tap_prefill.in[(size_t) df2.tap_pre_slot_kv_k] = axera_io(df2.draft_kv_k);
    if (df2.tap_pre_slot_kv_v >= 0) df2.k_tap_prefill.in[(size_t) df2.tap_pre_slot_kv_v] = axera_io(df2.draft_kv_v);
}

void qwen38_flash::switch_slot(int sid) {
    if (n_slots <= 1 || sid == active_slot) {
        return;
    }
    GGML_ASSERT(sid >= 0 && sid < n_slots);
    if (df2.commit_started) {
        df2_wait_commit_async();
    }
    auto swap_with = [&](slot_ctx & s) {
        GST.swap(s.gst);
        GQ.swap(s.gq);
        GK.swap(s.gk);
        GV.swap(s.gv);
        PST.swap(s.pst);
        if (df2.ready) {
            df2.draft_kv_k.swap(s.df2_kv_k);
            df2.draft_kv_v.swap(s.df2_kv_v);
            for (int b = 0; b < 2; ++b) {
                df2.delta_k[b].swap(s.df2_delta_k[b]);
                df2.delta_u[b].swap(s.df2_delta_u[b]);
                df2.delta_g[b].swap(s.df2_delta_g[b]);
                df2.delta_conv[b].swap(s.df2_delta_conv[b]);
            }
        }
        seq.swap(s.seq);
        hist.swap(s.hist);
        pos_hist.swap(s.pos_hist);
        cur_phys_pages.swap(s.phys_pages);
        std::swap(cur_pages_ver,  s.pages_ver);
        std::swap(ver_pos0,       s.ver_pos0);
        std::swap(last_was_mrope, s.last_was_mrope);

        std::swap(df2.kv_ring,           s.df2_kv_ring);
        std::swap(df2.out_slot,          s.df2_out_slot);
        std::swap(df2.prev_slot,         s.df2_prev_slot);
        std::swap(df2.pending_nprev,     s.df2_pending_nprev);
        std::swap(df2.pending_prev_c0,   s.df2_pending_prev_c0);
        std::swap(df2.ver_pending_c0,    s.df2_ver_pending_c0);
        std::swap(df2.ver_pending_n,     s.df2_ver_pending_n);
        std::swap(df2.prefill_rem_after, s.df2_prefill_rem_after);
        std::swap(df2.last_v8_rows,      s.df2_last_v8_rows);
        std::swap(df2.last_v8_pos,       s.df2_last_v8_pos);
        std::swap(df2.accept_ctx_n,      s.df2_accept_ctx_n);
        std::swap(df2.accept_ctx_pos,    s.df2_accept_ctx_pos);
        df2.accept_ctx_raw.swap(s.df2_accept_ctx_raw);
        df2.tail_ctx_pos.swap(s.df2_tail_ctx_pos);
        df2.tail_ctx_raw.swap(s.df2_tail_ctx_raw);
        std::swap(df2.use_cpu_v8_out,    s.df2_use_cpu_v8_out);
        df2.cpu_ctx_raw.swap(s.df2_cpu_ctx_raw);
        df2.cpu_ple_norm.swap(s.df2_cpu_ple_norm);
        df2.cpu_qsa_tail_rows.swap(s.df2_cpu_qsa_tail_rows);
        std::swap(df2.defer_commit_valid,      s.df2_defer_commit_valid);
        std::swap(df2.defer_commit_round_c0,   s.df2_defer_commit_round_c0);
        std::swap(df2.defer_commit_next_c0,    s.df2_defer_commit_next_c0);
        std::swap(df2.defer_commit_accept_row, s.df2_defer_commit_accept_row);
        std::swap(df2.defer_commit_next_pos,   s.df2_defer_commit_next_pos);
    };
    swap_with(slots[(size_t) active_slot]);
    swap_with(slots[(size_t) sid]);
    active_slot = sid;

    rebind_decode_active_slot();
    if (df2.ready) {
        rebind_df2_active_slot();
    }
}

bool qwen38_flash::ensure_slot_pages(int64_t need_cells) {
    if (n_slots <= 1) {
        return need_cells <= man.context;
    }
    const int need_pages = (int) ((std::max<int64_t>(need_cells, 1) + PG - 1) / PG);
    if (need_pages > QPAGES) {
        return false;
    }
    while ((int) cur_phys_pages.size() < need_pages) {
        if (free_phys_pages.empty()) {
            GGML_LOG_ERROR("axera qwen38_flash: physical QSA page pool exhausted (slot=%d need=%d pages, total=%d)\n",
                           active_slot, need_pages, QPAGES);
            return false;
        }
        const int32_t pp = free_phys_pages.back();
        free_phys_pages.pop_back();
        for (int qi = 0; qi < NQ; ++qi) {
            uint8_t * dst = (uint8_t *) RAW->vir + ((size_t) qi * QPAGES + (size_t) pp) * raw_pg;
            memset(dst, 0, raw_pg);
            RAW->flush(dst, raw_pg);
        }
        cur_phys_pages.push_back(pp);
        ++cur_pages_ver;
    }
    return true;
}

void qwen38_flash::release_slot_pages(int64_t keep_cells) {
    if (n_slots <= 1) {
        return;
    }
    const int keep_pages = keep_cells <= 0 ? 0 : (int) ((keep_cells + PG - 1) / PG);
    while ((int) cur_phys_pages.size() > keep_pages) {
        free_phys_pages.push_back(cur_phys_pages.back());
        cur_phys_pages.pop_back();
        ++cur_pages_ver;
    }
}

void qwen38_flash::sync_pages_cmm() {
    if (n_slots <= 1) {
        return;
    }
    if (pages_synced_sid == active_slot && pages_synced_ver == cur_pages_ver) {
        return;
    }
    int32_t * pg = (int32_t *) PAGES->vir;
    const int n_pp = (int) cur_phys_pages.size();
    const int32_t fb = n_pp > 0 ? cur_phys_pages.back() : 0;
    for (int i = 0; i < QPAGES; ++i) {
        pg[i] = (i < n_pp) ? cur_phys_pages[(size_t) i] : fb;
    }
    PAGES->flush();
    pages_synced_sid = active_slot;
    pages_synced_ver = cur_pages_ver;
}

void qwen38_flash::sync_slot_own_pages_cmm(int sid) {
    if (n_slots <= 1 || !PAGES || sid < 0 || sid >= n_slots) {
        return;
    }
    slot_ctx & sc = slots[(size_t) sid];
    if (!sc.own_pages_cmm) {
        sc.own_pages_cmm = axera_cmm_alloc(PAGES->size);
        sc.own_pages_ver = 0;
    }
    const bool is_act = (sid == active_slot);
    const auto & pv = is_act ? cur_phys_pages : sc.phys_pages;
    const uint64_t ver = is_act ? cur_pages_ver : sc.pages_ver;
    if (sc.own_pages_ver == ver) {
        return;
    }
    int32_t * pg = (int32_t *) sc.own_pages_cmm->vir;
    const int n_pp = (int) pv.size();
    const int32_t fb = n_pp > 0 ? pv.back() : 0;
    for (int i = 0; i < QPAGES; ++i) {
        pg[i] = (i < n_pp) ? pv[(size_t) i] : fb;
    }
    sc.own_pages_cmm->flush();
    sc.own_pages_ver = ver;
}

int32_t qwen38_flash::slot_pos_at(int64_t cell_idx, int axis, const int32_t * cur_p4, int64_t c0, int len) const {
    if (cur_p4 && cell_idx >= c0 && cell_idx < c0 + len) {
        return cur_p4[(size_t) (cell_idx - c0) * 4 + (size_t) axis];
    }
    if (cell_idx >= 0 && (size_t) (cell_idx * 4 + axis) < pos_hist.size()) {
        return pos_hist[(size_t) cell_idx * 4 + (size_t) axis];
    }
    return (int32_t) std::clamp<int64_t>(cell_idx, 0, man.context - 1);
}

void qwen38_flash::record_pos_hist(int64_t c0, int n, const int32_t * p4) {
    if (n <= 0 || c0 < 0) {
        return;
    }
    const size_t need = (size_t) (c0 + n) * 4;
    if (pos_hist.size() < need) {
        pos_hist.resize(need, 0);
    }
    if (p4) {
        memcpy(pos_hist.data() + (size_t) c0 * 4, p4, (size_t) n * 4 * sizeof(int32_t));
    } else {
        for (int i = 0; i < n; ++i) {
            const int32_t p = (int32_t) (c0 + i);
            for (int a = 0; a < 4; ++a) {
                pos_hist[(size_t) (c0 + i) * 4 + (size_t) a] = p;
            }
        }
    }
}

void qwen38_flash::init_batch8() {
    if (n_slots <= 1 || b8.ready || !embd_bf16) {
        return;
    }
    auto find_file = [&](const char * env_key, const char * fname) -> std::string {
        if (env_key) {
            if (const char * e = std::getenv(env_key); e && *e) {
                struct stat st{};
                if (stat(e, &st) == 0 && S_ISREG(st.st_mode)) {
                    return std::string(e);
                }
            }
        }
        if (df2.discovered) {
            const std::string p = df2.dir + "/" + fname;
            struct stat st{};
            if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                return p;
            }
        }
        const std::string p = man.dir + "/" + fname;
        struct stat st{};
        if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            return p;
        }
        return {};
    };
    const std::string b8_path = find_file("GGML_AXERA_Q38F_BATCH8_PATH", "q38fn_dec_batch8.axmodel");
    if (b8_path.empty()) {
        GGML_LOG_INFO("axera qwen38_flash: q38fn_dec_batch8.axmodel not found; multi-slot will fall back to serial decode\n");
        return;
    }
    const int64_t t0 = ggml_time_us();
    b8.k_batch8.load(b8_path, "q38f_dec_batch8");

    struct arena_builder {
        size_t cur = 0;
        size_t add(size_t bytes) {
            const size_t off = cur;
            cur += (bytes + AXERA_ALIGNMENT - 1) & ~(AXERA_ALIGNMENT - 1);
            return off;
        }
    };
    {
        arena_builder ab;
        const size_t o_tok   = ab.add(8 * (size_t) H * 2);
        const size_t o_ple   = ab.add(8 * (size_t) H * 2);
        const size_t o_as    = ab.add(sizeof(int32_t));
        const size_t o_sids  = ab.add(8 * sizeof(int32_t));
        const size_t o_sa    = ab.add(8 * sizeof(float));
        const size_t o_pos   = ab.add(8 * sizeof(int32_t));
        const size_t o_kvl   = ab.add(8 * sizeof(int32_t));
        const size_t o_cloc  = ab.add(8 * 2 * sizeof(int32_t));
        const size_t o_pages = ab.add(8 * (size_t) QPAGES * sizeof(int32_t));
        const size_t o_qcos  = ab.add(8 * (size_t) ROT * 2);
        const size_t o_qsin  = ab.add(8 * (size_t) ROT * 2);
        const size_t o_icos  = ab.add(8 * (size_t) ROT * 2);
        const size_t o_isin  = ab.add(8 * (size_t) ROT * 2);
        b8.in_arena        = axera_cmm_alloc(ab.cur);
        b8.tok_embd        = axera_cmm_view(b8.in_arena.get(), o_tok,   8 * (size_t) H * 2);
        b8.ple_embd        = axera_cmm_view(b8.in_arena.get(), o_ple,   8 * (size_t) H * 2);
        b8.active_slots    = axera_cmm_view(b8.in_arena.get(), o_as,    sizeof(int32_t));
        b8.slot_ids        = axera_cmm_view(b8.in_arena.get(), o_sids,  8 * sizeof(int32_t));
        b8.state_active_f  = axera_cmm_view(b8.in_arena.get(), o_sa,    8 * sizeof(float));
        b8.positions       = axera_cmm_view(b8.in_arena.get(), o_pos,   8 * sizeof(int32_t));
        b8.kv_lengths      = axera_cmm_view(b8.in_arena.get(), o_kvl,   8 * sizeof(int32_t));
        b8.cache_locations = axera_cmm_view(b8.in_arena.get(), o_cloc,  8 * 2 * sizeof(int32_t));
        b8.pages           = axera_cmm_view(b8.in_arena.get(), o_pages, 8 * (size_t) QPAGES * sizeof(int32_t));
        b8.q_cos           = axera_cmm_view(b8.in_arena.get(), o_qcos,  8 * (size_t) ROT * 2);
        b8.q_sin           = axera_cmm_view(b8.in_arena.get(), o_qsin,  8 * (size_t) ROT * 2);
        b8.index_cos       = axera_cmm_view(b8.in_arena.get(), o_icos,  8 * (size_t) ROT * 2);
        b8.index_sin       = axera_cmm_view(b8.in_arena.get(), o_isin,  8 * (size_t) ROT * 2);
    }
    {
        arena_builder ab;
        const size_t o_ids  = ab.add(8 * sizeof(int32_t));
        const size_t o_vals = ab.add(8 * sizeof(float));
        b8.out_arena   = axera_cmm_alloc(ab.cur);
        b8.argmax_ids  = axera_cmm_view(b8.out_arena.get(), o_ids,  8 * sizeof(int32_t));
        b8.argmax_vals = axera_cmm_view(b8.out_arena.get(), o_vals, 8 * sizeof(float));
    }
    b8.h_final = axera_cmm_alloc(8 * (size_t) H * 2);

    const auto wmap = build_target_wmap();
    const std::map<std::string, AX_ENGINE_IO_BUFFER_T> rt = {
        { "tok_embd_in",     axera_io(b8.tok_embd) },
        { "ple_embd",        axera_io(b8.ple_embd) },
        { "active_slots",    axera_io(b8.active_slots) },
        { "slot_ids",        axera_io(b8.slot_ids) },
        { "state_active_f",  axera_io(b8.state_active_f) },
        { "positions",       axera_io(b8.positions) },
        { "kv_lengths",      axera_io(b8.kv_lengths) },
        { "cache_locations", axera_io(b8.cache_locations) },
        { "pages",           axera_io(b8.pages) },
        { "q_cos",           axera_io(b8.q_cos) },
        { "q_sin",           axera_io(b8.q_sin) },
        { "index_cos",       axera_io(b8.index_cos) },
        { "index_sin",       axera_io(b8.index_sin) },
        { "gdn_state_pool",  axera_io(pool_GST) },
        { "gdn_q_conv_pool", axera_io(pool_GQ) },
        { "gdn_k_conv_pool", axera_io(pool_GK) },
        { "gdn_v_conv_pool", axera_io(pool_GV) },
        { "ple_state_pool",  axera_io(pool_PST) },
        { "qsa_cache",       axera_io(CACHE) },
        { "qsa_index_cache", axera_io(INDEX) },
        { "qsa_raw_tail",    axera_io(RAW) },
    };
    for (AX_U32 i = 0; i < b8.k_batch8.info->nInputSize; ++i) {
        const std::string n = b8.k_batch8.info->pInputs[i].pName;
        const size_t exp_b  = (size_t) b8.k_batch8.info->pInputs[i].nSize;
        AX_ENGINE_IO_BUFFER_T buf{};
        if      (rt.count(n))   buf = rt.at(n);
        else if (wmap.count(n)) buf = wmap.at(n);
        else GGML_ABORT("axera qwen38_flash batch8: unbound input %s\n", n.c_str());
        if ((size_t) buf.nSize != exp_b) {
            GGML_ABORT("axera qwen38_flash batch8: input %s size mismatch (%zu vs %zu)\n",
                       n.c_str(), (size_t) buf.nSize, exp_b);
        }
        b8.k_batch8.in[i] = buf;
    }
    for (AX_U32 i = 0; i < b8.k_batch8.info->nOutputSize; ++i) {
        const std::string n = b8.k_batch8.info->pOutputs[i].pName;
        const size_t exp_b  = (size_t) b8.k_batch8.info->pOutputs[i].nSize;
        AX_ENGINE_IO_BUFFER_T buf{};
        if      (n == "argmax_ids_out")  buf = axera_io(b8.argmax_ids);
        else if (n == "argmax_vals_out") buf = axera_io(b8.argmax_vals);
        else if (n == "h_final_out")     buf = axera_io(b8.h_final);
        else GGML_ABORT("axera qwen38_flash batch8: unbound output %s\n", n.c_str());
        if ((size_t) buf.nSize != exp_b) {
            GGML_ABORT("axera qwen38_flash batch8: output %s size mismatch (%zu vs %zu)\n",
                       n.c_str(), (size_t) buf.nSize, exp_b);
        }
        b8.k_batch8.out[i] = buf;
    }

    const std::string lm8_path = find_file(nullptr, "q38fn_lm_head8.axmodel");
    if (!lm8_path.empty()) {
        b8.k_lm_head8.load(lm8_path, "q38f_b8_lm_head8");
        for (AX_U32 i = 0; i < b8.k_lm_head8.info->nInputSize; ++i) {
            const std::string n = b8.k_lm_head8.info->pInputs[i].pName;
            if      (n == "h_final_in") b8.k_lm_head8.in[i] = axera_io(b8.h_final);
            else if (wmap.count(n))     b8.k_lm_head8.in[i] = wmap.at(n);
            else GGML_ABORT("axera qwen38_flash batch8: unbound lm_head8 input %s\n", n.c_str());
        }
        b8.has_head8 = true;
    }
    b8.ready = true;
    GGML_LOG_INFO("axera qwen38_flash: Batch8 ready in %.2f s (lm_head8=%d)\n",
                  (ggml_time_us() - t0) / 1e6, (int) b8.has_head8);
}

void qwen38_flash::init_ple_cmm_cache() {
    for (auto & fl : ple_cmm_locks) {
        fl.clear(std::memory_order_relaxed);
    }
    if (ple_row != 160 || ple_table->ne[1] >= 0xFFFFFFFELL) {
        return;
    }
    size_t free_cmm = 0, total_cmm = 0;
    axera_cmm_memory(&free_cmm, &total_cmm);
    size_t slots = 0;
    const char * env = std::getenv("GGML_AXERA_Q38F_PLE_CMM_MIB");
    if (env && *env && std::strcmp(env, "auto") != 0) {
        const long mib = std::atol(env);
        if (mib <= 0) {
            return;
        }
        slots = q38f_ple::cap_target_slots((size_t) mib << 20, ple_row, AXERA_ALIGNMENT);
    } else {
        // Auto-size hot-row cache from free anonymous CMM while leaving >= 10 GiB headroom
        slots = q38f_ple::auto_target_slots(free_cmm);
    }
    while (slots >= q38f_ple::PLE_CMM_MIN_SLOTS) {
        const q38f_ple::ple_slab_geom g = q38f_ple::compute_geom(slots, ple_row, AXERA_ALIGNMENT);
        std::vector<ple_cmm_slab> slabs;
        slabs.reserve(g.n_slabs);
        bool alloc_ok = true;
        for (size_t si = 0; si < g.n_slabs; ++si) {
            axera_cmm buf = axera_cmm_try_alloc_raw(g.slab_bytes);
            if (!buf) {
                alloc_ok = false;
                break;
            }
            ple_cmm_slab sl;
            sl.data = (uint16_t *) buf->vir;
            sl.tags = (uint32_t *) ((uint8_t *) buf->vir + g.data_bytes);
            sl.buf  = std::move(buf);
            slabs.push_back(std::move(sl));
        }
        if (alloc_ok) {
            // Initialize all slab tags to empty sentinel 0xFFFFFFFFu in parallel on host pool
            constexpr size_t CH = 1u << 18;
            const size_t ch_per_slab = (g.slab_slots + CH - 1) / CH;
            const int64_t total_ch   = (int64_t) (g.n_slabs * ch_per_slab);
            axera_host_pool().run(total_ch, [&](int64_t c) {
                const size_t si  = (size_t) c / ch_per_slab;
                const size_t ci  = (size_t) c % ch_per_slab;
                const size_t s0  = ci * CH;
                const size_t cnt = std::min(CH, g.slab_slots - s0);
                memset(slabs[si].tags + s0, 0xFF, cnt * sizeof(uint32_t));
            });
            ple_cmm_slabs  = std::move(slabs);
            ple_cmm_slots  = g.total_slots;
            ple_cmm_mask   = g.total_mask;
            ple_slab_shift = g.slab_shift;
            ple_slab_mask  = g.slab_mask;
            ple_cmm_bytes  = g.total_bytes;
            return;
        }
        slabs.clear();
        GGML_LOG_WARN("axera qwen38_flash: PLE CMM hot-row cache alloc %.2f GiB (%zu x %.1f MiB slabs) failed; stepping down\n",
                      g.total_bytes / 1073741824.0, g.n_slabs, g.slab_bytes / 1048576.0);
        slots >>= 1;
    }
    GGML_LOG_WARN("axera qwen38_flash: PLE CMM hot-row cache disabled after slab alloc failure; falling back to SSD\n");
}

void qwen38_flash::release_ple_cmm_cache(const char * why) {
    if (ple_cmm_slabs.empty() && ple_cmm_slots == 0) {
        return;
    }
    const size_t freed = ple_cmm_bytes;
    const size_t n_sl  = ple_cmm_slabs.size();
    GGML_LOG_WARN("axera qwen38_flash: releasing %.2f GiB PLE CMM hot-row cache (%zu slabs, %s)\n",
                  freed / 1073741824.0, n_sl, why ? why : "CMM headroom");
    ple_cmm_slots  = 0;
    ple_cmm_mask   = 0;
    ple_slab_shift = 0;
    ple_slab_mask  = 0;
    ple_cmm_bytes  = 0;
    ple_cmm_slabs.clear();
}

axera_cmm qwen38_flash::try_alloc_cmm_with_ple_fallback(size_t bytes, const char * tag, bool zero_init) {
    axera_cmm b = axera_cmm_try_alloc_raw(bytes);
    if (!b && (!ple_cmm_slabs.empty() || ple_cmm_slots > 0)) {
        char msg[160];
        snprintf(msg, sizeof(msg), "%s alloc %.1f MiB failed; retrying",
                 tag ? tag : "cmm", bytes / 1048576.0);
        release_ple_cmm_cache(msg);
        b = axera_cmm_try_alloc_raw(bytes);
    }
    if (b && zero_init) {
        memset(b->vir, 0, b->size);
        b->flush();
    }
    return b;
}

bool qwen38_flash::ensure_v8_logits_ready() {
    if (df2.v8_logits) {
        return true;
    }
    const size_t need = 8ULL * VOCAB * sizeof(float);
    df2.v8_logits = try_alloc_cmm_with_ple_fallback(need, "df2.v8_logits", false);
    if (!df2.v8_logits) {
        GGML_LOG_ERROR("axera qwen38_flash dflash2: failed to allocate %.1f MiB CMM for v8_logits\n",
                       need / 1048576.0);
        return false;
    }
    df2.k_lm_head8.out[0] = axera_io(df2.v8_logits, need);
    return true;
}

static inline void q8_dequant_ple_row(const uint8_t * src, int ple_row, ggml_bf16_t * o) {
    uint16_t * out16 = (uint16_t *) o;
    for (int b = 0; b < ple_row / 32; ++b, src += 34) {
        uint16_t hh;
        memcpy(&hh, src, 2);
        const float d = ggml_fp16_to_fp32((ggml_fp16_t) hh);
        const int8_t * q = (const int8_t *) (src + 2);
#if defined(__aarch64__) && defined(__ARM_NEON)
        q8_row_neon_32(q, d, out16 + b * 32);
#else
        for (int j = 0; j < 32; ++j) {
            o[b * 32 + j] = ggml_fp32_to_bf16(d * (float) q[j]);
        }
#endif
    }
}

void qwen38_flash::ngram_row_one(int64_t row, ggml_bf16_t * o, bool use_cache) {
    GGML_ASSERT(row >= 0 && row < ple_table->ne[1]);
    if (use_cache && ple_cmm_slots > 0) {
        const uint32_t r32 = (uint32_t) row;
        size_t h = 0, si = 0, off = 0;
        q38f_ple::slab_lookup(r32, ple_cmm_mask, ple_slab_shift, ple_slab_mask, h, si, off);
        const ple_cmm_slab & sl   = ple_cmm_slabs[si];
        auto &               lock = ple_cmm_locks[h & (PLE_LOCK_STRIPES - 1)];
        while (lock.test_and_set(std::memory_order_acquire)) {}
        if (sl.tags[off] == r32) {
            memcpy(o, sl.data + off * (size_t) ple_row, (size_t) ple_row * sizeof(uint16_t));
            lock.clear(std::memory_order_release);
            ple_cmm_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        lock.clear(std::memory_order_release);

        // Cache miss: read from SSD-backed mmap & NEON dequantize OUTSIDE lock so NVMe I/O runs in full parallel
        q8_dequant_ple_row(ple_data + (size_t) row * ple_row_b, ple_row, o);

        while (lock.test_and_set(std::memory_order_acquire)) {}
        memcpy(sl.data + off * (size_t) ple_row, o, (size_t) ple_row * sizeof(uint16_t));
        sl.tags[off] = r32;
        lock.clear(std::memory_order_release);
        ple_cmm_misses.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    q8_dequant_ple_row(ple_data + (size_t) row * ple_row_b, ple_row, o);
}

// the n-gram embedding rows of cells c0 .. c0 + n - 1 (their tokens in h)
void qwen38_flash::ngram_rows_from_hist(const std::vector<int32_t> & h, int64_t c0, int n, ggml_bf16_t * dst) {
    axera_timer tm("host n-gram");
    if (n == 1) {
        // Decode fast path: compute all 16 head row indices up front, then parallelize all 16 heads
        // across host threads so cold SSD page faults run at QD=16 instead of serial QD=1 (~10x faster!)
        int64_t ctx[8];
        ctx[0]   = h[(size_t) c0];
        bool cut = false;
        for (int s = 1; s < ng.size; ++s) {
            const int64_t src = c0 - s;
            const int64_t tk  = (src < 0 || cut) ? ng.eos : h[(size_t) src];
            if (src < 0 || tk == ng.eos) {
                cut = true;
            }
            ctx[s] = cut ? ng.eos : tk;
        }
        const int n_heads = (int) ng.offsets.size();
        int64_t rows[32];
        for (int nn = 2; nn <= ng.size; ++nn) {
            uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) ng.mult[0];
            for (int j = 1; j < nn; ++j) {
                mixed ^= (uint64_t) ctx[j] * (uint64_t) ng.mult[j];
            }
            for (int hi_l = 0; hi_l < ng.heads_per; ++hi_l) {
                const int hi = (nn - 2) * ng.heads_per + hi_l;
                rows[hi] = ng.offsets[hi] + (int64_t) (mixed % (uint64_t) ng.sizes[hi]);
            }
        }
        axera_host_pool().run(n_heads, [&](int64_t hi) {
            ngram_row_one(rows[hi], dst + (size_t) hi * ple_row);
        });
        return;
    }
    // Only populate/probe the CMM hot-row cache for decode & speculative verify (n <= 16).
    // Bulk prefill (n > 16) reads mmap directly (overlapped behind Layer 0 on NPU) to avoid spinlock &
    // random CMM write-allocate overhead and prevent cold prompt tokens from evicting hot decode rows.
    const bool use_cache = (n <= 16);
    axera_host_pool().run(n, [&](int64_t i) {
        const int64_t p = c0 + i;
        int64_t       ctx[8];
        ctx[0]   = h[(size_t) p];
        bool cut = false;
        for (int s = 1; s < ng.size; ++s) {
            const int64_t src = p - s;
            const int64_t tk  = (src < 0 || cut) ? ng.eos : h[(size_t) src];
            if (src < 0 || tk == ng.eos) {
                cut = true;
            }
            ctx[s] = cut ? ng.eos : tk;
        }
        ggml_bf16_t * out = dst + (size_t) i * H;
        for (int nn = 2; nn <= ng.size; ++nn) {
            uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) ng.mult[0];
            for (int j = 1; j < nn; ++j) {
                mixed ^= (uint64_t) ctx[j] * (uint64_t) ng.mult[j];
            }
            for (int hi_l = 0; hi_l < ng.heads_per; ++hi_l) {
                const int     hi  = (nn - 2) * ng.heads_per + hi_l;
                const int64_t row = ng.offsets[hi] + (int64_t) (mixed % (uint64_t) ng.sizes[hi]);
                ngram_row_one(row, out + (size_t) hi * ple_row, use_cache);
            }
        }
    });
}

void qwen38_flash::ngram_rows(int64_t c0, int n, ggml_bf16_t * dst) {
    ngram_rows_from_hist(hist, c0, n, dst);
}

// One prefill round: cells s .. s + rows_valid - 1 (tokens in hist), s a page's first cell.
void qwen38_flash::round(int64_t s, int rows_valid, int set, bool head, const uint16_t * x, const int32_t * p4) {
    static const std::map<int, std::string> tn = { { 256, "prefill round 256" }, { 512, "prefill round 512" },
        { 1024, "prefill round 1024" }, { 2048, "prefill round 2048" }, { 4096, "prefill round 4096" } };
    axera_timer   tr(tn.at(set).c_str());
    const int     rows = set;
    const int64_t e    = s + rows_valid;
    GGML_ASSERT(s % PG == 0 && rows_valid > 0 && rows_valid <= rows && e <= man.context);
    const int     tok_rows  = has_w1_embed ? ROUND : rows;
    const int     pos_rows  = has_w1_qsa ? (e <= 2048 ? 2048 : ROUND) : rows;
    const int     fill_rows = std::max(tok_rows, pos_rows);
    int32_t * tok = (int32_t *) TOKR->vir;
    int32_t * pos = (int32_t *) POSR->vir;
    std::vector<int> erows;  // the round's embedding rows
    for (int i = 0; i < fill_rows; ++i) {
        int32_t t = 0;
        if (i < rows_valid) {
            memcpy(&t, x + (size_t) i * XW, sizeof(t));
            if (t < 0) {
                erows.push_back(i);
                t = 0;
            }
        }
        if (i < tok_rows) {
            tok[i] = t;
        }
        if (i < pos_rows) {
            pos[i] = (int32_t) std::min<int64_t>(s + i, e - 1);  // (padding repeats the last position)
        }
    }
    TOKR->flush(tok, (size_t) tok_rows * sizeof(int32_t));
    POSR->flush(pos, (size_t) pos_rows * sizeof(int32_t));
    const int pages_round = (rows_valid + PG - 1) / PG;
    int32_t * qo = (int32_t *) QO->vir;
    qo[0] = 0, qo[1] = rows_valid;
    int32_t * gi = (int32_t *) GIND->vir;
    gi[0] = 0, gi[1] = pages_round;
    *(int32_t *) KVL->vir = rows_valid - PG * (pages_round - 1);
    int32_t * qi = (int32_t *) QIND->vir;
    qi[0] = 0, qi[1] = (int32_t) ((e + PG - 1) / PG);
    for (const axera_cmm * b : { &QO, &GIND, &KVL, &QIND }) {
        (*b)->flush();
    }

    // the QSA variant of the round (its K/V reach and how the round's rows end)
    std::string       qsa;
    const std::string pre = set == ROUND ? "" : "r" + std::to_string(set) + ".";
    if (has_w1_qsa) {
        if (e <= 2048) {
            qsa = "qsa.dense";
        } else if (has_w1_qsa_tuned && s == 0 && rows_valid == ROUND) {
            qsa = "qsa.tuned";
        } else if (has_w1_qsa_pm_qo && e < GATHER_MIN) {
            qsa = "qsa.pm.qo";
        } else {
            qsa = "qsa.sparse";
        }
    } else {
        const char * mode = e < GATHER_MIN ? "pm" : e <= 65536 ? "g256" : e <= 131072 ? "g512" : "g1024";
        if (set != ROUND) {
            qsa = pre + "qsa." + mode;
        } else if (rows_valid == ROUND) {
            qsa = s == 0 ? "qsa.tuned" : std::string("qsa.") + mode;
        } else {
            qsa = std::string("qsa.") + mode + ".qo";
        }
    }
    const std::string gdn = calls.count(pre + "gdn") ? (pre + "gdn") : "gdn";
    const std::string mg  = pre + "moe_gdn", mq = pre + "moe_qsa";
    auto & cq = calls.at(qsa);
    auto & cg = calls.at(gdn);
    auto & cmg = calls.at(mg);
    auto & cmq = calls.at(mq);
    if (n_slots > 1) {
        rebind_prefill_gdn(cg);
        sync_pages_cmm();
    }

    // Determine if this prefill round intersects the last 2048 tokens for DFlash2 5-layer tap capture
    int tap_r0 = 0, tap_n = 0;
    std::array<std::vector<uint16_t>, 5> tap_buf;
    if (df2.active && !warmup_active() && !dummy_active() && df2.prompt_end_cell > 0) {
        const int64_t tap_lo = std::max<int64_t>(s, df2.prompt_end_cell - q38fn_dflash2::DF2_KV_SLOTS);
        if (tap_lo < e) {
            if (!df2.ready) {
                ensure_df2_ready();
            }
            if (df2.ready) {
                tap_r0 = (int) (tap_lo - s);
                tap_n  = rows_valid - tap_r0;
                for (int k = 0; k < 5; ++k) {
                    tap_buf[(size_t) k].resize((size_t) tap_n * H);
                }
            }
        }
    }

    call & ec = embed_call.at(set);
    if (!erows.empty()) {  // embedding rows (an image's): the embedding into every branch of the gathered rows
        ec.k->run(ec.in, ec.out, "qwen38_flash embed");
        ggml_bf16_t * a = (ggml_bf16_t *) ACT[0]->vir;
        for (const int r : erows) {
            for (int b = 0; b < BR; ++b) {
                memcpy(a + ((size_t) r * BR + b) * H, x + (size_t) r * XW + 2, (size_t) H * sizeof(ggml_bf16_t));
            }
            ACT[0]->flush(a + (size_t) r * BR * H, ROW_B);
        }
    }
    axera_npu_batch b(true);
    if (erows.empty()) {
        b.add(*ec.k, ec.in, ec.out, "qwen38_flash embed");
    }
    // Zero-bubble Layer-0 / Host N-Gram software pipelining:
    // Layer 0 (embed + gdn[0] + moe_gdn[0]) does NOT touch EMB or PST; enqueue Layer 0 to the NPU async
    // queue FIRST so all 8 ARM64 cores run ngram_rows + EMB->flush() in parallel with NPU Layer 0 (~120 ms)!
    int gi_l = 0, qi_l = 0;
    {
        call & a0 = cg[gi_l];
        b.add(*a0.k, a0.in, a0.out, "qwen38_flash gdn");
        call & m0 = cmg[gi_l++];
        b.add(*m0.k, m0.in, m0.out, "qwen38_flash moe_gdn");
    }
    ngram_rows(s, rows_valid, (ggml_bf16_t *) EMB->vir);
    EMB->flush(EMB->vir, (size_t) rows_valid * H * sizeof(ggml_bf16_t));

    std::vector<iov> ple_in, ple_out;  // (kept alive until the batch is waited for)
    for (int L = 1; L < NL; ++L) {
        if (L == 1) {  // PLE over the valid rows: single dynamic-qo_indptr W1 call or shipping binary decomposition
            if (has_w1_ple) {
                if (ple_slot_pst >= 0) {
                    ple_call.in[(size_t) ple_slot_pst] = axera_io(PST);
                }
                b.add(*ple_call.k, ple_call.in, ple_call.out, "qwen38_flash ple");
            } else {
                ple_in.reserve(16);
                ple_out.reserve(16);
                for (int r0 = 0; r0 < rows_valid;) {
                    int len = 1;
                    while (len * 2 <= rows_valid - r0 && len * 2 <= ROUND) {
                        len *= 2;
                    }
                    const kernel & pk = man.get("ple." + std::to_string(len));
                    std::map<std::string, AX_ENGINE_IO_BUFFER_T> rt = {
                        { "residual", io(ACT[0], (size_t) r0 * ROW_B, (size_t) len * ROW_B) },
                        { "embedding", io(EMB, (size_t) r0 * H * 2, (size_t) len * H * 2) },
                        { "conv_state", axera_io(PST) },
                    };
                    ple_in.emplace_back();
                    bind_weights("ple." + std::to_string(len), 0, pk, ple_in.back(), rt);
                    ple_out.push_back({ io(ACT[1], (size_t) r0 * ROW_B, (size_t) len * ROW_B) });
                    b.add(pk, ple_in.back(), ple_out.back(), "qwen38_flash ple");
                    r0 += len;
                }
            }
        }
        if (L % 4 == 3) {
            call & a = cq[qi_l];
            b.add(*a.k, a.in, a.out, "qwen38_flash qsa");
            call & m = cmq[qi_l++];
            b.add(*m.k, m.in, m.out, "qwen38_flash moe_qsa");
        } else {
            call & a = cg[gi_l];
            b.add(*a.k, a.in, a.out, "qwen38_flash gdn");
            call & m = cmg[gi_l++];
            b.add(*m.k, m.in, m.out, "qwen38_flash moe_gdn");
        }
        if (tap_n > 0 && (L == 5 || L == 15 || L == 25 || L == 35 || L == 45)) {
            const int tap_k = (L - 5) / 10;
            b.wait();
            const uint16_t * src_rows = (const uint16_t *) ((const char *) ACT[1]->vir + (size_t) tap_r0 * ROW_B);
            ACT[1]->invalidate(const_cast<uint16_t *>(src_rows), (size_t) tap_n * ROW_B);
            uint16_t * dst_plane = tap_buf[(size_t) tap_k].data();
            axera_host_pool().run(tap_n, [&](int64_t r) {
                q38fn_dflash2::hc_mean_4x2560_bf16(src_rows + (size_t) r * (BR * H), dst_plane + (size_t) r * H);
            });
        }
    }
    if (head) {
        head_call.in[(size_t) head_call.k->input("residual")] = io(ACT[1], (size_t) (rows_valid - 1) * ROW_B, ROW_B);
        b.add(*head_call.k, head_call.in, head_call.out, "qwen38_flash head");
    }
    b.wait();
    if (tap_n > 0) {
        std::vector<int32_t> tap_pos((size_t) tap_n);
        for (int i = 0; i < tap_n; ++i) {
            tap_pos[(size_t) i] = p4 ? p4[(size_t) (tap_r0 + i) * 4] : (int32_t) (s + tap_r0 + i);
        }
        run_df2_tap_prefill_span(tap_buf, tap_pos);
    }
    if (head) {
        last_scale     = rms_bf16(HSCR, H);
        last_from_head = true;
        last_from_v8   = false;
    }
}

seq_caps qwen38_flash::seq_get_caps() const {
    seq_caps c;
    c.page            = PG;
    c.width           = XW;
    c.image_bytes     = image_bytes();
    c.cells           = n_slots > 1 ? seq_context : man.context;
    c.verify_rows     = df2.active ? q38fn_dflash2::DF2_BLOCK_SIZE : 0;
    c.verify_min_keep = df2.active ? 1 : 0;
    c.decode_at_zero  = true;
    return c;
}

void qwen38_flash::seq_state_save(uint8_t * dst) {
    flush_df2_gdn_deltas();
    axera_timer ts("state image save");
    size_t o = 0;
    for (const axera_cmm * c : { &GST, &GQ, &GK, &GV, &PST }) {
        (*c)->invalidate();
        memcpy(dst + o, (*c)->vir, (*c)->size);
        o += (*c)->size;
    }
}

void qwen38_flash::seq_state_load(const uint8_t * src) {
    df2.pending_nprev      = 0;
    df2.ver_pending_c0     = -1;
    df2.ver_pending_n      = 0;
    df2.defer_commit_valid = false;
    df2_notify_reset(0);
    axera_timer tl("state image load");
    size_t o = 0;
    for (const axera_cmm * c : { &GST, &GQ, &GK, &GV, &PST }) {
        if (src) {
            memcpy((*c)->vir, src + o, (*c)->size);
        } else {
            memset((*c)->vir, 0, (*c)->size);
        }
        (*c)->flush();
        o += (*c)->size;
    }
}

void qwen38_flash::seq_new_sequence() {
    if (n_slots > 1) {
        release_slot_pages(0);
    }
    pos_hist.clear();
    ver_pos0       = -1;
    last_was_mrope = false;
    reset_df2_state();
}

void qwen38_flash::seq_rows(int batch_row0, int n, uint16_t * dst) {
    GGML_ASSERT(batch_x);
    memcpy(dst, batch_x + (size_t) batch_row0 * XW, (size_t) n * XW * sizeof(uint16_t));
}

// the rotary rows of cells c0 .. c0 + n - 1 at positions p4 ([n][4]; lane j takes axis j % 3, as M-RoPE interleaves)
void qwen38_flash::rope_rows(int64_t c0, int n, const int32_t * p4) {
    uint16_t * cd = (uint16_t *) COSD->vir, * sd = (uint16_t *) SIND->vir;
    uint16_t * bc = (uint16_t *) BCOSD->vir, * bs = (uint16_t *) BSIND->vir;
    int64_t dirty_lo = -1, dirty_hi = -1;
    int64_t bdirty_lo = -1, bdirty_hi = -1;
    for (int i = 0; i < n; ++i) {
        const int64_t c  = c0 + i;
        const int32_t p0 = p4[(size_t) i * 4 + 0];
        const int32_t p1 = p4[(size_t) i * 4 + 1];
        const int32_t p2 = p4[(size_t) i * 4 + 2];
        bool changed = false;
        if (p0 == p1 && p0 == p2) {
            if (p0 < 0 || p0 >= man.context) {
                GGML_ABORT("axera qwen38_flash: position %lld outside the rope table (%lld)\n", (long long) p0,
                           (long long) man.context);
            }
            if (rope_pos_cache[(size_t) c] != p0) {
                memcpy(cd + c * ROT, cos0 + (int64_t) p0 * ROT, ROT * sizeof(uint16_t));
                memcpy(sd + c * ROT, sin0 + (int64_t) p0 * ROT, ROT * sizeof(uint16_t));
                rope_pos_cache[(size_t) c] = p0;
                changed = true;
            }
        } else {
            for (int j = 0; j < ROT; ++j) {
                const int64_t p = p4[(size_t) i * 4 + j % 3];
                if (p < 0 || p >= man.context) {
                    GGML_ABORT("axera qwen38_flash: position %lld outside the rope table (%lld)\n", (long long) p,
                               (long long) man.context);
                }
                cd[c * ROT + j] = cos0[p * ROT + j];
                sd[c * ROT + j] = sin0[p * ROT + j];
            }
            rope_pos_cache[(size_t) c] = -1;
            changed = true;
        }
        if (changed) {
            if (dirty_lo < 0) dirty_lo = c;
            dirty_hi = c;
            if (c % 4 == 0) {
                const int64_t b = c / 4;
                memcpy(bc + b * ROT, cd + c * ROT, ROT * sizeof(uint16_t));
                memcpy(bs + b * ROT, sd + c * ROT, ROT * sizeof(uint16_t));
                if (bdirty_lo < 0) bdirty_lo = b;
                bdirty_hi = b;
            }
        }
    }
    if (n_slots > 1 && c0 > 0 && (c0 % 4) != 0) {
        const int64_t b = c0 / 4;
        const int64_t bcell = b * 4;
        for (int j = 0; j < ROT; ++j) {
            const int64_t p = std::clamp<int64_t>((int64_t) slot_pos_at(bcell, j % 3, p4, c0, n), 0, man.context - 1);
            bc[b * ROT + j] = cos0[p * ROT + j];
            bs[b * ROT + j] = sin0[p * ROT + j];
        }
        if (bdirty_lo < 0 || b < bdirty_lo) bdirty_lo = b;
        if (b > bdirty_hi) bdirty_hi = b;
    }
    if (dirty_lo >= 0) {
        const size_t cnt = (size_t) (dirty_hi - dirty_lo + 1);
        COSD->flush(cd + dirty_lo * ROT, cnt * ROT * 2);
        SIND->flush(sd + dirty_lo * ROT, cnt * ROT * 2);
    }
    if (bdirty_lo >= 0) {
        const size_t bcnt = (size_t) (bdirty_hi - bdirty_lo + 1);
        BCOSD->flush(bc + bdirty_lo * ROT, bcnt * ROT * 2);
        BSIND->flush(bs + bdirty_lo * ROT, bcnt * ROT * 2);
    }
}

bool qwen38_flash::seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0,
                                 seq_snap * snap) {
    (void) batch0;
    if (!ensure_slot_pages(c0 + n)) {
        return false;
    }
    sync_pages_cmm();
    flush_df2_gdn_deltas();
    std::vector<uint16_t> own;
    if (!x) {
        own.resize((size_t) n * XW);
        seq_rows(0, n, own.data());
        x = own.data();
    }
    for (int i = 0; i < n; ++i) {
        int32_t tk;
        memcpy(&tk, x + (size_t) i * XW, sizeof(tk));
        hist[(size_t) (c0 + i)] = tk < 0 ? ng.image : tk;
    }
    record_pos_hist(c0, n, p4);
    rope_rows(c0, n, p4);
    const int64_t end   = c0 + n;
    const int64_t split = snap && snap->cell > c0 ? snap->cell : end;  // the restart point's cell: a round boundary
    auto run_span = [&](int64_t s, int64_t e, bool head_at_end) {
        while (s < e) {
            const int64_t left = e - s;
            int           set  = ROUND;  // the smallest round that holds the rest
            for (const int z : SETS) {
                if (z >= left) {
                    set = z;
                    break;
                }
            }
            const int rows = (int) std::min<int64_t>(left, set);
            round(s, rows, set, head_at_end && s + rows == e,
                  x + (size_t) (s - c0) * XW, p4 ? p4 + (size_t) (s - c0) * 4 : nullptr);
            s += rows;
        }
    };
    run_span(c0, split, split == end);
    if (split < end) {
        seq_state_save(snap->dst);
        run_span(split, end, true);
    }
    return true;
}

bool qwen38_flash::seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) {
    (void) batch_row;
    int32_t tok;
    memcpy(&tok, x, sizeof(tok));
    if (tok < 0) {  // the decode kernel embeds a token id itself
        GGML_LOG_ERROR("axera qwen38_flash: an embedding row alone at cell %lld (run images in batches of their whole "
                       "length, e.g. -ub 4096)\n", (long long) c);
        return false;
    }
    if (df2.active && !df2.bypass_t1 && !warmup_active() && !dummy_active() && c > 0) {
        if (!df2.ready) {
            ensure_df2_ready();
        }
        if (df2.ready) {
            return run_df2_verify8(c, 1, x, p4, false);
        }
    }
    if (!ensure_slot_pages(c + 1)) {
        return false;
    }
    sync_pages_cmm();
    flush_df2_gdn_deltas();
    axera_timer td("decode");
    hist[(size_t) c] = tok;
    record_pos_hist(c, 1, p4);
    rope_rows(c, 1, p4);
    char * dyn = (char *) DEC_DYN->vir;
    *(int32_t *) (dyn + tok1_off) = tok;
    *(int32_t *) (dyn + pos1_off) = (int32_t) c;
    int32_t * ip = (int32_t *) (dyn + ind1_off);
    ip[0] = 0, ip[1] = (int32_t) (c / PG + 1);
    ngram_rows(c, 1, (ggml_bf16_t *) (dyn + pemb1_off));
    DEC_DYN->flush();  // 1 coalesced flush ioctl for TOK1+POS1+IND1+PEMB1
    man.get("decode").run(dec_in, dec_out, "qwen38_flash decode");
    last_scale     = rms_bf16(HB, H);
    last_from_head = false;
    last_from_v8   = false;
    return true;
}

bool qwen38_flash::seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) {
    (void) batch_row0;
    if (!df2.ready) {
        ensure_df2_ready();
    }
    if (!df2.ready || n <= 0 || n > q38fn_dflash2::DF2_BLOCK_SIZE) {
        return false;
    }
    return run_df2_verify8(c, n, x, p4, true);
}

void qwen38_flash::seq_verify_keep(int k) {
    if (!df2.ready || df2.ver_pending_c0 < 0 || k <= 0 || k > df2.ver_pending_n) {
        return;
    }
    if (df2.skip_cmm_in_verify_keep) {
        df2.pending_nprev   = k;
        df2.pending_prev_c0 = df2.ver_pending_c0;
        df2.prev_slot       = df2.out_slot;
        df2.out_slot        = 1 - df2.out_slot;
    } else {
        commit_df2_row(df2.ver_pending_c0 + k, k - 1, df2.ver_pending_c0);
    }
    df2.defer_commit_valid = false;
    df2.ver_pending_c0     = -1;
    df2.ver_pending_n      = 0;
    ver_pos0               = -1;
}

void qwen38_flash::seq_verify_peek(int k, uint8_t * dst) {
    GGML_ASSERT(df2.ready && df2.ver_pending_c0 >= 0 && k >= 0 && k <= df2.ver_pending_n);
    axera_timer tp("q38f df2_verify_peek");
    // GST/GQ/GK/GV/PST in CMM currently hold the exact state at df2.ver_pending_c0!
    // Fuse the 113 MB GST + conv copy with per-layer delta materialization across 16 host threads
    // so each layer's 3.15 MB state stays hot in L2 cache instead of doing 2 full DRAM passes.
    size_t o = 0;
    uint8_t * p_gst = dst + o; o += GST->size;
    uint8_t * p_gq  = dst + o; o += GQ->size;
    uint8_t * p_gk  = dst + o; o += GK->size;
    uint8_t * p_gv  = dst + o; o += GV->size;
    uint8_t * p_pst = dst + o; o += PST->size;
    GST->invalidate();
    GQ->invalidate();
    GK->invalidate();
    GV->invalidate();
    PST->invalidate();
    memcpy(p_pst, PST->vir, PST->size);
    const int os = df2.out_slot;
    const bool sa = df2.ver_pending_c0 > 0;
    const uint16_t * dk = nullptr;
    const float    * du = nullptr;
    const float    * dg = nullptr;
    const uint16_t * dc = nullptr;
    if (k > 0) {
        df2.delta_k[os]->invalidate();
        df2.delta_u[os]->invalidate();
        df2.delta_g[os]->invalidate();
        df2.delta_conv[os]->invalidate();
        dk = (const uint16_t *) df2.delta_k[os]->vir;
        du = (const float *)    df2.delta_u[os]->vir;
        dg = (const float *)    df2.delta_g[os]->vir;
        dc = (const uint16_t *) df2.delta_conv[os]->vir;
        const uint16_t * ple_src = nullptr;
        if (df2.use_cpu_v8_out) {
            ple_src = df2.cpu_ple_norm.data();
        } else {
            df2.v8_commit_arena->invalidate();
            ple_src = (const uint16_t *) df2.v8_ple_norm->vir;
        }
        q38fn_dflash2::dflash2_commit_ple_state((uint16_t *) p_pst, ple_src, k);
    }
    const uint8_t * src_gst = (const uint8_t *) GST->vir;
    const uint8_t * src_gq  = (const uint8_t *) GQ->vir;
    const uint8_t * src_gk  = (const uint8_t *) GK->vir;
    const uint8_t * src_gv  = (const uint8_t *) GV->vir;
    axera_host_pool().run(q38fn_dflash2::DF2_GDN_LAYERS, [&](int64_t gi) {
        memcpy(p_gst + (size_t) gi * gst_b, src_gst + (size_t) gi * gst_b, gst_b);
        memcpy(p_gq  + (size_t) gi * gq_b,  src_gq  + (size_t) gi * gq_b,  gq_b);
        memcpy(p_gk  + (size_t) gi * gk_b,  src_gk  + (size_t) gi * gk_b,  gk_b);
        memcpy(p_gv  + (size_t) gi * gv_b,  src_gv  + (size_t) gi * gv_b,  gv_b);
        if (k > 0) {
            q38fn_dflash2::dflash2_materialize_gdn_layer(
                (int) gi, k, sa,
                (float *) p_gst, (uint16_t *) p_gq, (uint16_t *) p_gk, (uint16_t *) p_gv,
                dk, du, dg, dc);
        }
    });
}

void qwen38_flash::publish_v8(ggml_tensor * logits, const std::vector<int32_t> & out_rows, int n_out) {
    axera_timer tp("q38f df2_publish");
    if (n_out <= 0) {
        return;
    }
    if (use_npu_argmax && argmax_wanted()) {
        const int32_t * raw_ids  = (const int32_t *) df2.v8_argmax_ids->vir;
        const float   * raw_vals = (const float *)   df2.v8_argmax_vals->vir;
        int32_t pids[8]  = {};
        float   pvals[8] = {};
        bool ok_ids = true;
        for (int oi = 0; oi < n_out; ++oi) {
            const int sr = out_rows[(size_t) oi];
            if (sr < 0 || sr >= 8 || raw_ids[sr] < 0 || raw_ids[sr] >= VOCAB) {
                ok_ids = false;
                break;
            }
            pids[oi]  = raw_ids[sr];
            pvals[oi] = raw_vals[sr];
        }
        if (ok_ids && argmax_can_publish(pids, n_out) &&
            argmax_publish(pids, pvals, n_out, logits->data, (size_t) logits->nb[1])) {
            for (int oi = 0; oi < n_out; ++oi) {
                float * d = (float *) ((char *) logits->data + (size_t) oi * logits->nb[1]);
                d[pids[oi]] = pvals[oi];
            }
            if (ggml_backend_buffer_is_axera(logits->buffer)) {
                auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                ctx->clean_p     = logits->data;
                ctx->clean_n     = (size_t) n_out * (size_t) logits->nb[1];
                ctx->clean_epoch = axera_graph_epoch;
            }
            return;
        }
    }
    // Non-greedy fallback: run true-scale NVFP4 lm_head8 (~1.5 ms) and copy requested rows in parallel
    if (!ensure_v8_logits_ready()) {
        GGML_ABORT("axera qwen38_flash dflash2: v8_logits CMM unavailable for non-greedy lm_head8\n");
    }
    df2.k_lm_head8.run("q38f df2_lm_head8");
    df2.v8_logits->invalidate();
    const float * base = (const float *) df2.v8_logits->vir;
    axera_host_pool().run(n_out, [&](int64_t oi) {
        const int sr = out_rows[(size_t) oi];
        float * d = (float *) ((char *) logits->data + (size_t) oi * logits->nb[1]);
        memcpy(d, base + (size_t) sr * VOCAB, (size_t) VOCAB * sizeof(float));
    });
    if (ggml_backend_buffer_is_axera(logits->buffer)) {
        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
        ctx->flush(logits->data, (size_t) n_out * (size_t) logits->nb[1]);
    }
}

void qwen38_flash::publish(ggml_tensor * logits, int graph_row, int n_out) {
    if (last_from_v8) {
        std::vector<int32_t> one_row = { 0 };
        if (graph_row == 0 && n_out == 1) {
            publish_v8(logits, one_row, 1);
            return;
        }
        // Single-row into non-zero graph_row (fallback)
        if (!ensure_v8_logits_ready()) {
            GGML_ABORT("axera qwen38_flash dflash2: v8_logits CMM unavailable for non-greedy lm_head8\n");
        }
        df2.k_lm_head8.run("q38f df2_lm_head8");
        df2.v8_logits->invalidate(df2.v8_logits->vir, (size_t) VOCAB * sizeof(float));
        float * d = (float *) ((char *) logits->data + (size_t) graph_row * logits->nb[1]);
        memcpy(d, df2.v8_logits->vir, (size_t) VOCAB * sizeof(float));
        if (ggml_backend_buffer_is_axera(logits->buffer)) {
            auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
            ctx->flush(d, (size_t) VOCAB * sizeof(float));
        }
        return;
    }
    axera_timer tp("publish");
    const axera_cmm & src = last_from_head ? HLOG : LOGITS;
    float * d = (float *) ((char *) logits->data + (size_t) graph_row * logits->nb[1]);

    // NPU greedy argmax fast path: decode.axmodel (NEXT) and head.axmodel (HTOK) already compute exact argmax on NPU.
    // Since last_scale = rms_bf16(...) > 0, argmax(s * last_scale) == argmax(s).
    if (use_npu_argmax && n_out == 1 && graph_row == 0 && argmax_wanted()) {
        const axera_cmm & tok_cmm = last_from_head ? HTOK : NEXT;
        if (tok_cmm && tok_cmm->size >= sizeof(int32_t)) {
            tok_cmm->invalidate(tok_cmm->vir, std::min<size_t>(64, tok_cmm->size));
            const int32_t win_id = *(const int32_t *) tok_cmm->vir;
            static const bool verify_am = []() {
                const char * e = std::getenv("GGML_AXERA_Q38F_ARGMAX_VERIFY");
                return e && *e && std::atoi(e) != 0;
            }();
            if (verify_am) {
                src->invalidate(src->vir, (size_t) VOCAB * sizeof(float));
                const float * sv = (const float *) src->vir;
                int32_t cid = 0;
                float   cm  = sv[0];
                for (int32_t i = 1; i < VOCAB; ++i) {
                    if (sv[i] > cm) {
                        cm  = sv[i];
                        cid = i;
                    }
                }
                if (cid != win_id) {
                    std::fprintf(stderr, "ARGMAX_MISMATCH from_head=%d npu_id=%d (%.6f) cpu_id=%d (%.6f) scale=%.6f\n",
                                 (int) last_from_head, win_id, (win_id >= 0 && win_id < VOCAB) ? sv[win_id] : -999.0f,
                                 cid, cm, last_scale);
                }
            }
            if (win_id >= 0 && win_id < VOCAB && argmax_can_publish(&win_id, 1)) {
                const size_t byte_off = (size_t) win_id * sizeof(float);
                const size_t inv_off  = byte_off & ~(size_t) 63;
                const size_t inv_len  = std::min<size_t>(128, src->size - inv_off);
                src->invalidate((char *) src->vir + inv_off, inv_len);
                const float win_val = ((const float *) src->vir)[win_id] * last_scale;
                if (argmax_publish(&win_id, &win_val, 1, logits->data, (size_t) logits->nb[1])) {
                    d[win_id] = win_val;
                    if (ggml_backend_buffer_is_axera(logits->buffer)) {
                        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                        const uintptr_t base = (uintptr_t) ctx->vir;
                        const uintptr_t end  = base + ctx->size;
                        const uintptr_t line = std::max(base, (uintptr_t) (d + win_id) & ~(uintptr_t) 63);
                        const size_t    flen = std::min<size_t>(128, (size_t) (end - line));
                        ctx->flush((void *) line, flen);
                    }
                    return;
                }
            }
        }
    }

    src->invalidate(src->vir, (size_t) VOCAB * sizeof(float));
    const float * s = (const float *) src->vir;
    const float scale = last_scale;
    constexpr int NCH = 8;
    constexpr int CHUNK = (VOCAB + NCH - 1) / NCH;
    axera_host_pool().run(NCH, [&](int64_t ch) {
        const int i0 = (int) ch * CHUNK;
        const int i1 = std::min(VOCAB, i0 + CHUNK);
        int i = i0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t vs = vdupq_n_f32(scale);
        for (; i + 16 <= i1; i += 16) {
            vst1q_f32(d + i + 0,  vmulq_f32(vld1q_f32(s + i + 0),  vs));
            vst1q_f32(d + i + 4,  vmulq_f32(vld1q_f32(s + i + 4),  vs));
            vst1q_f32(d + i + 8,  vmulq_f32(vld1q_f32(s + i + 8),  vs));
            vst1q_f32(d + i + 12, vmulq_f32(vld1q_f32(s + i + 12), vs));
        }
#endif
        for (; i < i1; ++i) {
            d[i] = s[i] * scale;
        }
    });
    if (ggml_backend_buffer_is_axera(logits->buffer)) {
        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
        ctx->flush(d, (size_t) VOCAB * sizeof(float));
    }
}

void qwen38_flash::publish_many(const axera_cmm & src_logits, const int * src_rows, const int * dst_rows,
                                int pub_n, ggml_tensor * logits) {
    if (pub_n <= 0 || !logits || !src_logits) {
        return;
    }
    int max_sr = 0;
    for (int i = 0; i < pub_n; ++i) {
        if (src_rows[i] > max_sr) {
            max_sr = src_rows[i];
        }
    }
    const size_t row_b = (size_t) VOCAB * sizeof(float);
    src_logits->invalidate(src_logits->vir, (size_t) (max_sr + 1) * row_b);
    const float * base = (const float *) src_logits->vir;
    axera_host_pool().run(pub_n, [&](int64_t i) {
        float * d = (float *) ((char *) logits->data + (size_t) dst_rows[i] * logits->nb[1]);
        memcpy(d, base + (size_t) src_rows[i] * VOCAB, row_b);
    });
    if (ggml_backend_buffer_is_axera(logits->buffer)) {
        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
        int min_dr = dst_rows[0], max_dr = dst_rows[0];
        for (int i = 1; i < pub_n; ++i) {
            min_dr = std::min(min_dr, dst_rows[i]);
            max_dr = std::max(max_dr, dst_rows[i]);
        }
        ctx->flush((char *) logits->data + (size_t) min_dr * logits->nb[1],
                   (size_t) (max_dr - min_dr + 1) * (size_t) logits->nb[1]);
    }
}

void qwen38_flash::publish_one_to(ggml_tensor * logits, int dst_row, multi_argmax_sink * sink) {
    if (!logits || dst_row < 0) {
        return;
    }
    if (last_from_v8) {
        const int sr = 0;
        publish_v8_mapped(logits, &sr, &dst_row, 1, sink);
        return;
    }
    if (sink && sink->active && sink->all_ok && use_npu_argmax) {
        const axera_cmm & tok_cmm = last_from_head ? HTOK : NEXT;
        const axera_cmm & src     = last_from_head ? HLOG : LOGITS;
        if (tok_cmm && tok_cmm->size >= sizeof(int32_t)) {
            tok_cmm->invalidate(tok_cmm->vir, std::min<size_t>(64, tok_cmm->size));
            const int32_t win_id = *(const int32_t *) tok_cmm->vir;
            if (win_id >= 0 && win_id < VOCAB && argmax_can_publish(&win_id, 1)) {
                const size_t byte_off = (size_t) win_id * sizeof(float);
                const size_t inv_off  = byte_off & ~(size_t) 63;
                const size_t inv_len  = std::min<size_t>(128, src->size - inv_off);
                src->invalidate((char *) src->vir + inv_off, inv_len);
                const float win_val = ((const float *) src->vir)[win_id] * last_scale;
                sink->pids[(size_t) dst_row]  = win_id;
                sink->pvals[(size_t) dst_row] = win_val;
                sink->filled += 1;
                float * d = (float *) ((char *) logits->data + (size_t) dst_row * logits->nb[1]);
                d[win_id] = win_val;
                return;
            }
        }
        sink->all_ok = false;
    }
    publish(logits, dst_row, (int) logits->ne[1]);
}

void qwen38_flash::publish_v8_mapped(ggml_tensor * logits, const int * src_rows, const int * dst_rows,
                                     int pub_n, multi_argmax_sink * sink) {
    if (pub_n <= 0 || !logits) {
        return;
    }
    if (sink && sink->active && sink->all_ok && use_npu_argmax) {
        const int32_t * raw_ids  = (const int32_t *) df2.v8_argmax_ids->vir;
        const float   * raw_vals = (const float *)   df2.v8_argmax_vals->vir;
        int32_t pids[8]  = {};
        float   pvals[8] = {};
        bool ok_ids = true;
        for (int i = 0; i < pub_n; ++i) {
            const int sr = src_rows[i];
            if (sr < 0 || sr >= 8 || raw_ids[sr] < 0 || raw_ids[sr] >= VOCAB) {
                ok_ids = false;
                break;
            }
            pids[i]  = raw_ids[sr];
            pvals[i] = raw_vals[sr];
        }
        if (ok_ids && argmax_can_publish(pids, pub_n)) {
            for (int i = 0; i < pub_n; ++i) {
                const int dr = dst_rows[i];
                sink->pids[(size_t) dr]  = pids[i];
                sink->pvals[(size_t) dr] = pvals[i];
                sink->filled += 1;
                float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                d[pids[i]] = pvals[i];
            }
            return;
        }
        sink->all_ok = false;
    }
    if (!ensure_v8_logits_ready()) {
        GGML_ABORT("axera qwen38_flash dflash2: v8_logits CMM unavailable for non-greedy lm_head8\n");
    }
    df2.k_lm_head8.run("q38f df2_lm_head8");
    publish_many(df2.v8_logits, src_rows, dst_rows, pub_n, logits);
}

int qwen38_flash::df2_has_8x4() const {
    if (!q38f_8x4_enabled() || !df2.active || !df2.discovered) {
        return 0;
    }
    if (df2.ready) {
        if (n_slots <= 1 || !df2.has_draft_8x4 || !df2.has_verify_8x4) {
            return 0;
        }
        const bool has_4x8 = q38f_4x8_enabled() && df2.has_draft_4x8 && df2.has_verify_4x8;
        return has_4x8 ? 1 : 2;
    }
    if (axera_n_seq_max() <= 1) {
        return 0;
    }
    auto has_k = [&](const char * env_dir, const char * fname) {
        struct stat st{};
        if (env_dir) {
            if (const char * d = std::getenv(env_dir); d && *d) {
                if (stat((std::string(d) + "/" + fname).c_str(), &st) == 0 && S_ISREG(st.st_mode)) return true;
            }
        }
        if (const char * d = std::getenv("GGML_AXERA_Q38F_8X4_DIR"); d && *d) {
            if (stat((std::string(d) + "/" + fname).c_str(), &st) == 0 && S_ISREG(st.st_mode)) return true;
        }
        if (stat((df2.dir + "/" + fname).c_str(), &st) == 0 && S_ISREG(st.st_mode)) return true;
        if (stat((man.dir + "/" + fname).c_str(), &st) == 0 && S_ISREG(st.st_mode)) return true;
        return false;
    };
    const bool has_8x4 = has_k(nullptr, "q38fn_dflash2_draft_8x4.axmodel") &&
                         has_k(nullptr, "q38fn_verify_8x4_fused.axmodel");
    if (!has_8x4) {
        return 0;
    }
    const bool has_4x8 = q38f_4x8_enabled() &&
                         has_k("GGML_AXERA_Q38F_4X8_DIR", "q38fn_dflash2_draft_4x8.axmodel") &&
                         has_k("GGML_AXERA_Q38F_4X8_DIR", "q38fn_verify_4x8_fused.axmodel");
    return has_4x8 ? 1 : 2;
}

void qwen38_flash::df2_set_active(bool active) {
    df2.active = active && df2.discovered;
    const int vr = df2.active ? q38fn_dflash2::DF2_BLOCK_SIZE : 0;
    const int vk = df2.active ? 1 : 0;
    if (seq) {
        seq->set_verify_caps(vr, vk);
    }
    if (n_slots > 1) {
        for (int s = 0; s < n_slots; ++s) {
            if (s != active_slot && slots[(size_t) s].seq) {
                slots[(size_t) s].seq->set_verify_caps(vr, vk);
            }
        }
    }
    if (df2.active) {
        if (inited && !df2.ready) {
            ensure_df2_ready();
        }
        if (n_slots > 1 && inited) {
            const int prev = active_slot;
            for (int s = 0; s < n_slots; ++s) {
                switch_slot(s);
                reset_df2_state();
            }
            switch_slot(prev);
        } else {
            reset_df2_state();
        }
    }
}

void qwen38_flash::reset_df2_state() {
    df2.kv_ring.reset();
    df2.out_slot          = 0;
    df2.prev_slot         = 1;
    df2.pending_nprev     = 0;
    df2.pending_prev_c0   = 0;
    df2.ver_pending_c0    = -1;
    df2.ver_pending_n     = 0;
    df2.last_v8_rows      = 0;
    df2.accept_ctx_n      = 0;
    df2.use_cpu_v8_out      = false;
    df2.defer_commit_valid  = false;
    ver_pos0                = -1;
    df2.tail_ctx_pos.clear();
    df2.tail_ctx_raw.clear();
}

void qwen38_flash::df2_trim_from(int32_t pos_from) {
    df2.kv_ring.invalidate_from(pos_from);
    int keep_acc = 0;
    for (int i = 0; i < df2.accept_ctx_n; ++i) {
        if (df2.accept_ctx_pos[(size_t) i] < pos_from) {
            if (keep_acc != i) {
                df2.accept_ctx_pos[(size_t) keep_acc] = df2.accept_ctx_pos[(size_t) i];
                memcpy(df2.accept_ctx_raw.data() + (size_t) keep_acc * H,
                       df2.accept_ctx_raw.data() + (size_t) i * H,
                       (size_t) H * sizeof(uint16_t));
            }
            ++keep_acc;
        }
    }
    df2.accept_ctx_n = keep_acc;
    size_t keep_tail = 0;
    for (size_t i = 0; i < df2.tail_ctx_pos.size(); ++i) {
        if (df2.tail_ctx_pos[i] < pos_from) {
            if (keep_tail != i) {
                df2.tail_ctx_pos[keep_tail] = df2.tail_ctx_pos[i];
                memcpy(df2.tail_ctx_raw.data() + keep_tail * H,
                       df2.tail_ctx_raw.data() + i * H,
                       (size_t) H * sizeof(uint16_t));
            }
            ++keep_tail;
        }
    }
    df2.tail_ctx_pos.resize(keep_tail);
    df2.tail_ctx_raw.resize(keep_tail * H);
}

void qwen38_flash::df2_promote_accept_to_tail() {
    if (df2.accept_ctx_n <= 0) {
        return;
    }
    const size_t old_n = df2.tail_ctx_pos.size();
    const size_t add_n = (size_t) df2.accept_ctx_n;
    df2.tail_ctx_pos.resize(old_n + add_n);
    df2.tail_ctx_raw.resize((old_n + add_n) * H);
    for (size_t i = 0; i < add_n; ++i) {
        df2.tail_ctx_pos[old_n + i] = df2.accept_ctx_pos[i];
    }
    memcpy(df2.tail_ctx_raw.data() + old_n * H, df2.accept_ctx_raw.data(), add_n * H * sizeof(uint16_t));
    df2.accept_ctx_n = 0;
}

void qwen38_flash::flush_df2_gdn_deltas() {
    if (!df2.ready || df2.pending_nprev <= 0) {
        return;
    }
    axera_timer t("q38f df2_flush_gdn_deltas");
    const int nprev = df2.pending_nprev;
    const bool sa   = df2.pending_prev_c0 > 0;
    const int ps    = df2.prev_slot;
    GST->invalidate();
    GQ->invalidate();
    GK->invalidate();
    GV->invalidate();
    df2.delta_k[ps]->invalidate();
    df2.delta_u[ps]->invalidate();
    df2.delta_g[ps]->invalidate();
    df2.delta_conv[ps]->invalidate();
    float    * gs = (float *)    GST->vir;
    uint16_t * gq = (uint16_t *) GQ->vir;
    uint16_t * gk = (uint16_t *) GK->vir;
    uint16_t * gv = (uint16_t *) GV->vir;
    const uint16_t * dk = (const uint16_t *) df2.delta_k[ps]->vir;
    const float    * du = (const float *)    df2.delta_u[ps]->vir;
    const float    * dg = (const float *)    df2.delta_g[ps]->vir;
    const uint16_t * dc = (const uint16_t *) df2.delta_conv[ps]->vir;
    axera_host_pool().run(q38fn_dflash2::DF2_GDN_LAYERS, [&](int64_t gi) {
        q38fn_dflash2::dflash2_materialize_gdn_layer((int) gi, nprev, sa, gs, gq, gk, gv, dk, du, dg, dc);
    });
    GST->flush();
    GQ->flush();
    GK->flush();
    GV->flush();
    df2.pending_nprev = 0;
}

void qwen38_flash::run_df2_tap_prefill_span(const std::array<std::vector<uint16_t>, 5> & taps,
                                            const std::vector<int32_t> & pos_list) {
    if (!df2.ready || pos_list.empty()) {
        return;
    }
    const size_t total = pos_list.size();
    for (size_t off = 0; off < total; off += PG) {
        const size_t n = std::min<size_t>(PG, total - off);
        int32_t * slots = (int32_t *) df2.ctx_pre_slots->vir;
        int32_t rope_pos[PG];
        for (size_t r = 0; r < PG; ++r) {
            if (r < n && pos_list[off + r] >= 0) {
                slots[r]    = q38fn_dflash2::dflash2_kv_ring::slot_of(pos_list[off + r]);
                rope_pos[r] = pos_list[off + r];
            } else {
                slots[r]    = q38fn_dflash2::DF2_KV_SLOTS + (int32_t) (r / 64);
                rope_pos[r] = 0;
            }
        }
        uint16_t * dst = (uint16_t *) df2.tap_pre_in->vir;
        constexpr size_t PLANE_ELEMS = (size_t) PG * H;
        for (int k = 0; k < 5; ++k) {
            uint16_t * plane = dst + (size_t) k * PLANE_ELEMS;
            memcpy(plane, taps[(size_t) k].data() + off * H, n * H * sizeof(uint16_t));
            if (n < PG) {
                memset(plane + n * H, 0, (PG - n) * H * sizeof(uint16_t));
            }
        }
        df2.tap_pre_in->flush();
        df2.ctx_pre_slots->flush();
        q38fn_dflash2::dflash2_fill_rope_128(rope_pos, PG, df2.rope_theta,
                                             (uint16_t *) df2.ctx_pre_cos->vir,
                                             (uint16_t *) df2.ctx_pre_sin->vir);
        df2.ctx_pre_cos->flush();
        df2.ctx_pre_sin->flush();
        df2.k_tap_prefill.run("q38f df2_tap_prefill");
        for (size_t r = 0; r < n; ++r) {
            if (pos_list[off + r] >= 0) {
                df2.kv_ring.record(slots[r], pos_list[off + r]);
            }
        }
    }
}

void qwen38_flash::flush_df2_tail_ctx() {
    if (!df2.ready || df2.tail_ctx_pos.empty()) {
        return;
    }
    const size_t total = df2.tail_ctx_pos.size();
    const size_t start = total > (size_t) q38fn_dflash2::DF2_KV_SLOTS
        ? total - (size_t) q38fn_dflash2::DF2_KV_SLOTS : 0;
    for (size_t off = start; off < total; off += PG) {
        const size_t n = std::min<size_t>(PG, total - off);
        uint16_t * raw_dst = (uint16_t *) df2.ctx_pre_raw->vir;
        memcpy(raw_dst, df2.tail_ctx_raw.data() + off * H, n * H * sizeof(uint16_t));
        if (n < PG) {
            memset(raw_dst + n * H, 0, (PG - n) * H * sizeof(uint16_t));
        }
        df2.ctx_pre_raw->flush();
        int32_t * slots = (int32_t *) df2.ctx_pre_slots->vir;
        int32_t rope_pos[PG];
        for (size_t r = 0; r < PG; ++r) {
            if (r < n && df2.tail_ctx_pos[off + r] >= 0) {
                slots[r]    = q38fn_dflash2::dflash2_kv_ring::slot_of(df2.tail_ctx_pos[off + r]);
                rope_pos[r] = df2.tail_ctx_pos[off + r];
            } else {
                slots[r]    = q38fn_dflash2::DF2_KV_SLOTS + (int32_t) (r / 64);
                rope_pos[r] = 0;
            }
        }
        df2.ctx_pre_slots->flush();
        q38fn_dflash2::dflash2_fill_rope_128(rope_pos, PG, df2.rope_theta,
                                             (uint16_t *) df2.ctx_pre_cos->vir,
                                             (uint16_t *) df2.ctx_pre_sin->vir);
        df2.ctx_pre_cos->flush();
        df2.ctx_pre_sin->flush();
        df2.k_ctx_prefill.run("q38f df2_ctx_prefill");
        for (size_t r = 0; r < n; ++r) {
            if (df2.tail_ctx_pos[off + r] >= 0) {
                df2.kv_ring.record(slots[r], df2.tail_ctx_pos[off + r]);
            }
        }
    }
    df2.tail_ctx_pos.clear();
    df2.tail_ctx_raw.clear();
}

void qwen38_flash::commit_df2_cmm(int64_t next_c0, int accept_row) {
    GGML_ASSERT(accept_row >= 0 && accept_row < 8);
    const int n_acc = accept_row + 1;
    const uint16_t * ple_src  = nullptr;
    const uint8_t  * tail_src = nullptr;
    if (df2.use_cpu_v8_out) {
        ple_src  = df2.cpu_ple_norm.data();
        tail_src = (const uint8_t *) df2.cpu_qsa_tail_rows.data();
    } else {
        df2.v8_commit_arena->invalidate();
        ple_src  = (const uint16_t *) df2.v8_ple_norm->vir;
        tail_src = (const uint8_t *)  df2.v8_qsa_tail_rows->vir;
    }
    // 1) Shift 9-row BF16 PLE history [9, 4, 2560] (180 KB)
    PST->invalidate();
    q38fn_dflash2::dflash2_commit_ple_state((uint16_t *) PST->vir, ple_src, n_acc);
    PST->flush();
    // 2) Commit QSA indexer 4-slot raw tail for next_c0's page across all 12 contiguous QSA layers (12 KB)
    const int64_t dst_page = next_c0 / PG;
    if (dst_page >= 0 && dst_page < QPAGES && (n_slots <= 1 || dst_page < (int64_t) cur_phys_pages.size())) {
        const bool    zero_page = (next_c0 % PG == 0);
        const int32_t phys_p    = slot_phys_page(dst_page);
        for (int qi = 0; qi < NQ; ++qi) {
            uint8_t * dst_ptr = (uint8_t *) RAW->vir + ((size_t) qi * QPAGES + (size_t) phys_p) * raw_pg;
            if (zero_page) {
                memset(dst_ptr, 0, raw_pg);
            } else {
                const uint8_t * src_ptr = tail_src + ((size_t) accept_row * NQ + (size_t) qi) * raw_pg;
                memcpy(dst_ptr, src_ptr, raw_pg);
            }
            RAW->flush(dst_ptr, raw_pg);
        }
    }
}

void qwen38_flash::commit_df2_batch_job(const df2_state::commit_batch_job & job) {
    GGML_ASSERT(job.accept_row >= 0 && job.accept_row < 8 && job.ple_state && job.ple_src && job.tail_src);
    const int n_acc = job.accept_row + 1;
    if (job.commit_arena) {
        (*job.commit_arena)->invalidate();
    }
    // 1) Shift 9-row BF16 PLE history [9, 4, 2560] (180 KB)
    (*job.ple_state)->invalidate();
    q38fn_dflash2::dflash2_commit_ple_state((uint16_t *) (*job.ple_state)->vir, job.ple_src, n_acc);
    (*job.ple_state)->flush();
    // 2) Commit QSA indexer 4-slot raw tail for next_c0's page across all 12 contiguous QSA layers (12 KB)
    if (job.phys_page >= 0 && job.phys_page < QPAGES) {
        const bool zero_page = (job.next_c0 % PG == 0);
        for (int qi = 0; qi < NQ; ++qi) {
            uint8_t * dst_ptr = (uint8_t *) RAW->vir + ((size_t) qi * QPAGES + (size_t) job.phys_page) * raw_pg;
            if (zero_page) {
                memset(dst_ptr, 0, raw_pg);
            } else {
                const uint8_t * src_ptr = job.tail_src + ((size_t) job.accept_row * NQ + (size_t) qi) * raw_pg;
                memcpy(dst_ptr, src_ptr, raw_pg);
            }
            RAW->flush(dst_ptr, raw_pg);
        }
    }
}

void qwen38_flash::df2_start_commit_async(int64_t next_c0, int accept_row) {
    {
        std::lock_guard<std::mutex> lk(df2.commit_mu);
        df2.commit_batch_n        = 0;
        df2.commit_job_next_c0    = next_c0;
        df2.commit_job_accept_row = accept_row;
        df2.commit_busy           = true;
    }
    df2.commit_cv.notify_one();
}

void qwen38_flash::df2_start_commit_batch_async(const df2_state::commit_batch_job * jobs, int n) {
    GGML_ASSERT(n > 0 && n <= 8);
    {
        std::lock_guard<std::mutex> lk(df2.commit_mu);
        for (int i = 0; i < n; ++i) {
            df2.commit_batch_jobs[(size_t) i] = jobs[i];
        }
        df2.commit_batch_n = n;
        df2.commit_busy    = true;
    }
    df2.commit_cv.notify_one();
}

void qwen38_flash::df2_wait_commit_async() {
    std::unique_lock<std::mutex> lk(df2.commit_mu);
    df2.commit_cv.wait(lk, [&] { return !df2.commit_busy; });
}

void qwen38_flash::commit_df2_row(int64_t next_c0, int accept_row, int64_t round_c0) {
    commit_df2_cmm(next_c0, accept_row);
    df2.pending_nprev   = accept_row + 1;
    df2.pending_prev_c0 = round_c0;
    df2.prev_slot       = df2.out_slot;
    df2.out_slot        = 1 - df2.out_slot;
}

void qwen38_flash::ensure_df2_ready() {
    if (df2.ready || !df2.discovered) {
        return;
    }
    if (!inited || !embd_bf16) {
        GGML_LOG_WARN("axera qwen38_flash dflash2: requires initialized model + embedding_weight; disabling\n");
        df2.active = false;
        return;
    }
    const int64_t t0 = ggml_time_us();
    const std::string jpath = df2.dir + "/dflash2-banks.json";
    std::ifstream jf(jpath);
    if (!jf.good()) {
        GGML_ABORT("axera qwen38_flash dflash2: cannot open %s\n", jpath.c_str());
    }
    nlohmann::json j;
    jf >> j;
    df2.mask_token_id = j.value("mask_token_id", 248077);
    df2.rope_theta    = j.value("rope_theta", 10000.0);

    // 1) Load dflash2-npu-banks.bin into CMM (parallel pread)
    {
        const std::string npu_path = df2.dir + "/" + j.value("npu_file", std::string("dflash2-npu-banks.bin"));
        const int fd = open(npu_path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) {
            if (fd >= 0) close(fd);
            GGML_ABORT("axera qwen38_flash dflash2: cannot open %s: %s\n", npu_path.c_str(), strerror(errno));
        }
        const size_t fbytes = (size_t) st.st_size;
        if (!ple_cmm_slabs.empty() || ple_cmm_slots > 0) {
            size_t cmm_free = 0, cmm_total = 0;
            axera_cmm_memory(&cmm_free, &cmm_total);
            const size_t df2_need = fbytes + (n_slots > 1 ? (size_t) MAX_SLOTS * (80ULL << 20) : (128ULL << 20)) + (384ULL << 20);
            if (cmm_free > 0 && cmm_free < df2_need) {
                char msg[160];
                snprintf(msg, sizeof(msg), "anonymous free %.2f GiB < dflash2 need %.2f GiB",
                         cmm_free / 1073741824.0, df2_need / 1073741824.0);
                release_ple_cmm_cache(msg);
            }
        }
        df2.npu_bank_cmm = try_alloc_cmm_with_ple_fallback(fbytes, "df2.npu_bank_cmm", false);
        if (!df2.npu_bank_cmm) {
            close(fd);
            GGML_ABORT("axera qwen38_flash dflash2: failed to allocate %zu bytes of CMM for npu_bank_cmm\n", fbytes);
        }
        constexpr size_t CH = 32u << 20;
        const int64_t nch = (int64_t) ((fbytes + CH - 1) / CH);
        std::atomic<bool> bad{ false };
        axera_host_pool().run(nch, [&](int64_t ci) {
            const size_t off = (size_t) ci * CH;
            const size_t len = std::min(CH, fbytes - off);
            for (size_t got = 0; got < len;) {
                const ssize_t r = pread(fd, (uint8_t *) df2.npu_bank_cmm->vir + off + got, len - got, (off_t) (off + got));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) { bad = true; return; }
                got += (size_t) r;
            }
            df2.npu_bank_cmm->flush((char *) df2.npu_bank_cmm->vir + off, len);
        });
        close(fd);
        if (bad) {
            GGML_ABORT("axera qwen38_flash dflash2: short read on %s\n", npu_path.c_str());
        }
        for (auto it = j.at("npu_banks").begin(); it != j.at("npu_banks").end(); ++it) {
            const std::string name = it.key();
            const uint64_t off   = it.value().at("off").get<uint64_t>();
            const uint64_t bytes = it.value().at("bytes").get<uint64_t>();
            df2.npu_banks[name]      = axera_cmm_view(df2.npu_bank_cmm.get(), (size_t) off, (size_t) bytes);
            df2.npu_bank_bytes[name] = bytes;
        }
    }

    // 2) Parallel pread CPU selector codebooks (dflash2-selector-cpu.bin) into RAM
    {
        const std::string cpu_path = df2.dir + "/" + j.value("cpu_file", std::string("dflash2-selector-cpu.bin"));
        const int fd = open(cpu_path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0) {
            if (fd >= 0) close(fd);
            GGML_ABORT("axera qwen38_flash dflash2: cannot open %s: %s\n", cpu_path.c_str(), strerror(errno));
        }
        const size_t fbytes = (size_t) st.st_size;
        df2.sel_buf.resize(fbytes);
        constexpr size_t CH = 16u << 20;
        const int64_t nch = (int64_t) ((fbytes + CH - 1) / CH);
        std::atomic<bool> bad{ false };
        axera_host_pool().run(nch, [&](int64_t ci) {
            const size_t off = (size_t) ci * CH;
            const size_t len = std::min(CH, fbytes - off);
            for (size_t got = 0; got < len;) {
                const ssize_t r = pread(fd, df2.sel_buf.data() + off + got, len - got, (off_t) (off + got));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) { bad = true; return; }
                got += (size_t) r;
            }
        });
        close(fd);
        if (bad) {
            GGML_ABORT("axera qwen38_flash dflash2: short read on %s\n", cpu_path.c_str());
        }
        const auto & cb = j.at("cpu_banks");
        df2.pred_codebook = (const uint16_t *) (df2.sel_buf.data() + cb.at("pred_codebook").at("off").get<uint64_t>());
        df2.succ_codebook = (const uint16_t *) (df2.sel_buf.data() + cb.at("succ_codebook").at("off").get<uint64_t>());
    }

    // 3) Load all 5 DFlash2 NPU kernels
    auto kname = [&](const char * key, const char * defv) -> std::string {
        if (j.contains("kernels") && j.at("kernels").contains(key)) {
            return df2.dir + "/" + j.at("kernels").at(key).get<std::string>();
        }
        return df2.dir + "/" + std::string(defv);
    };
    df2.k_verify8.load(kname("verify8", "q38fn_verify8_fused.axmodel"), "q38f_df2_verify8");
    df2.k_draft.load(kname("draft", "q38fn_dflash2_draft_fused_v248320.axmodel"), "q38f_df2_draft");
    df2.k_ctx_prefill.load(kname("ctx_prefill", "q38fn_dflash2_ctx_prefill_c256.axmodel"), "q38f_df2_ctx_pre");
    df2.k_tap_prefill.load(kname("tap_prefill", "q38fn_dflash2_tap_prefill_c256.axmodel"), "q38f_df2_tap_pre");
    df2.k_lm_head8.load(kname("lm_head8", "q38fn_lm_head8.axmodel"), "q38f_df2_lm_head8");

    // 4) Allocate coalesced DFlash2 runtime CMM arenas
    auto align128 = [](size_t n) -> size_t {
        return (n + AXERA_ALIGNMENT - 1) & ~(AXERA_ALIGNMENT - 1);
    };
    struct arena_builder {
        size_t cur = 0;
        size_t add(size_t bytes) {
            const size_t off = cur;
            cur += (bytes + AXERA_ALIGNMENT - 1) & ~(AXERA_ALIGNMENT - 1);
            return off;
        }
    };

    constexpr size_t KV_RING_SLOTS = q38fn_dflash2::DF2_KV_SLOTS + 4;  // 2052
    constexpr size_t SZ_DRAFT_KV   = 5ULL * 8 * KV_RING_SLOTS * 128 * 2;  // 21 MiB each
    auto alloc_df2_req = [&](size_t bytes, const char * tag, bool zero_init) -> axera_cmm {
        axera_cmm b = try_alloc_cmm_with_ple_fallback(bytes, tag, zero_init);
        if (!b) {
            GGML_ABORT("axera qwen38_flash dflash2: failed to allocate %zu bytes of CMM for %s\n", bytes, tag);
        }
        return b;
    };
    if (n_slots > 1) {
        df2.pool_kv_k = alloc_df2_req((size_t) MAX_SLOTS * SZ_DRAFT_KV, "df2.pool_kv_k", false);
        df2.pool_kv_v = alloc_df2_req((size_t) MAX_SLOTS * SZ_DRAFT_KV, "df2.pool_kv_v", false);
        axera_host_pool().run(MAX_SLOTS, [&](int64_t s) {
            auto clr = [&](const axera_cmm & p, size_t one_b) {
                char * dst = (char *) p->vir + (size_t) s * one_b;
                memset(dst, 0, one_b);
                p->flush(dst, one_b);
            };
            clr(df2.pool_kv_k, SZ_DRAFT_KV);
            clr(df2.pool_kv_v, SZ_DRAFT_KV);
        });
        for (int s = 0; s < n_slots; ++s) {
            slots[(size_t) s].df2_kv_k = axera_cmm_view(df2.pool_kv_k.get(), (size_t) s * SZ_DRAFT_KV, SZ_DRAFT_KV);
            slots[(size_t) s].df2_kv_v = axera_cmm_view(df2.pool_kv_v.get(), (size_t) s * SZ_DRAFT_KV, SZ_DRAFT_KV);
        }
        df2.draft_kv_k.swap(slots[(size_t) active_slot].df2_kv_k);
        df2.draft_kv_v.swap(slots[(size_t) active_slot].df2_kv_v);
    } else {
        df2.draft_kv_k = alloc_df2_req(SZ_DRAFT_KV, "df2.draft_kv_k", true);
        df2.draft_kv_v = alloc_df2_req(SZ_DRAFT_KV, "df2.draft_kv_v", true);
    }

    // Arena 1: Draft inputs (noise_embd LAST so rows 1..7 hold permanent mask_embd)
    {
        arena_builder ab;
        const size_t o_ctx_slots  = ab.add(8 * sizeof(int32_t));
        const size_t o_ctx_pos    = ab.add(8 * sizeof(int32_t));
        const size_t o_noise_pos  = ab.add(8 * sizeof(int32_t));
        const size_t o_kv_tiles   = ab.add(sizeof(int32_t));
        const size_t o_ctx_cos    = ab.add(8 * 128 * 2);
        const size_t o_ctx_sin    = ab.add(8 * 128 * 2);
        const size_t o_noise_cos  = ab.add(8 * 128 * 2);
        const size_t o_noise_sin  = ab.add(8 * 128 * 2);
        const size_t o_kv_pos     = ab.add(q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
        const size_t o_ctx_raw_in = ab.add(8 * (size_t) H * 2);
        const size_t o_noise_embd = ab.add(8 * (size_t) H * 2);
        df2.draft_in_arena       = axera_cmm_alloc(ab.cur);
        df2.draft_in_flush_bytes = o_noise_embd + align128((size_t) H * sizeof(uint16_t));
        df2.ctx_slots       = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_slots,  8 * sizeof(int32_t));
        df2.ctx_pos         = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_pos,    8 * sizeof(int32_t));
        df2.noise_pos       = axera_cmm_view(df2.draft_in_arena.get(), o_noise_pos,  8 * sizeof(int32_t));
        df2.kv_tiles_active = axera_cmm_view(df2.draft_in_arena.get(), o_kv_tiles,   sizeof(int32_t));
        df2.ctx_cos         = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_cos,    8 * 128 * 2);
        df2.ctx_sin         = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_sin,    8 * 128 * 2);
        df2.noise_cos       = axera_cmm_view(df2.draft_in_arena.get(), o_noise_cos,  8 * 128 * 2);
        df2.noise_sin       = axera_cmm_view(df2.draft_in_arena.get(), o_noise_sin,  8 * 128 * 2);
        df2.kv_pos          = axera_cmm_view(df2.draft_in_arena.get(), o_kv_pos,     q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
        df2.ctx_raw_in      = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_raw_in, 8 * (size_t) H * 2);
        df2.noise_embd      = axera_cmm_view(df2.draft_in_arena.get(), o_noise_embd, 8 * (size_t) H * 2);
        // Pre-fill rows 1..7 of noise_embd with mask_token_id embedding permanently!
        uint16_t * n_dst = (uint16_t *) df2.noise_embd->vir;
        const int32_t mid = (df2.mask_token_id >= 0 && df2.mask_token_id < VOCAB) ? df2.mask_token_id : 0;
        const uint16_t * mask_row = embd_bf16 + (size_t) mid * H;
        for (int r = 1; r < 8; ++r) {
            memcpy(n_dst + (size_t) r * H, mask_row, (size_t) H * sizeof(uint16_t));
        }
        df2.draft_in_arena->flush();
    }

    // Arena 2: Draft outputs
    {
        arena_builder ab;
        const size_t o_vals = ab.add(7 * 16 * sizeof(float));
        const size_t o_ids  = ab.add(7 * 16 * sizeof(int32_t));
        const size_t o_sel  = ab.add(7 * 256 * sizeof(float));
        df2.draft_out_arena = axera_cmm_alloc(ab.cur);
        df2.top16_vals      = axera_cmm_view(df2.draft_out_arena.get(), o_vals, 7 * 16 * sizeof(float));
        df2.top16_ids       = axera_cmm_view(df2.draft_out_arena.get(), o_ids,  7 * 16 * sizeof(int32_t));
        df2.sel_hidden      = axera_cmm_view(df2.draft_out_arena.get(), o_sel,  7 * 256 * sizeof(float));
    }
    df2.h7_out        = axera_cmm_alloc(7 * (size_t) H * 2);
    df2.ctx_pre_raw   = axera_cmm_alloc((size_t) PG * H * 2);
    df2.ctx_pre_slots = axera_cmm_alloc((size_t) PG * sizeof(int32_t));
    df2.ctx_pre_cos   = axera_cmm_alloc((size_t) PG * 128 * 2);
    df2.ctx_pre_sin   = axera_cmm_alloc((size_t) PG * 128 * 2);
    df2.tap_pre_in    = axera_cmm_alloc(5ULL * PG * H * 2);
    df2.pre_done_out  = axera_cmm_alloc(64);

    // Arena 3: Verify8 dynamic inputs
    {
        arena_builder ab;
        const size_t o_tok   = ab.add(8 * (size_t) H * 2);
        const size_t o_ple   = ab.add(8 * (size_t) H * 2);
        const size_t o_nprev = ab.add(sizeof(int32_t));
        const size_t o_sa    = ab.add(sizeof(float));
        const size_t o_vrows = ab.add(sizeof(int32_t));
        const size_t o_pos   = ab.add(8 * sizeof(int32_t));
        const size_t o_kvl   = ab.add(sizeof(int32_t));
        const size_t o_cloc  = ab.add(2 * sizeof(int32_t));
        const size_t o_cbb   = ab.add(sizeof(int32_t));
        const size_t o_qcos  = ab.add(8 * ROT * 2);
        const size_t o_qsin  = ab.add(8 * ROT * 2);
        const size_t o_icos  = ab.add(4 * ROT * 2);
        const size_t o_isin  = ab.add(4 * ROT * 2);
        df2.v8_in_arena       = axera_cmm_alloc(ab.cur);
        df2.v8_tok_embd       = axera_cmm_view(df2.v8_in_arena.get(), o_tok,   8 * (size_t) H * 2);
        df2.v8_ple_embd       = axera_cmm_view(df2.v8_in_arena.get(), o_ple,   8 * (size_t) H * 2);
        df2.v8_nprev_i        = axera_cmm_view(df2.v8_in_arena.get(), o_nprev, sizeof(int32_t));
        df2.v8_state_active_f = axera_cmm_view(df2.v8_in_arena.get(), o_sa,    sizeof(float));
        df2.v8_verify_rows    = axera_cmm_view(df2.v8_in_arena.get(), o_vrows, sizeof(int32_t));
        df2.v8_positions      = axera_cmm_view(df2.v8_in_arena.get(), o_pos,   8 * sizeof(int32_t));
        df2.v8_kv_length      = axera_cmm_view(df2.v8_in_arena.get(), o_kvl,   sizeof(int32_t));
        df2.v8_cache_location = axera_cmm_view(df2.v8_in_arena.get(), o_cloc,  2 * sizeof(int32_t));
        df2.v8_cos_block_base = axera_cmm_view(df2.v8_in_arena.get(), o_cbb,   sizeof(int32_t));
        df2.v8_q_cos          = axera_cmm_view(df2.v8_in_arena.get(), o_qcos,  8 * ROT * 2);
        df2.v8_q_sin          = axera_cmm_view(df2.v8_in_arena.get(), o_qsin,  8 * ROT * 2);
        df2.v8_index_cos      = axera_cmm_view(df2.v8_in_arena.get(), o_icos,  4 * ROT * 2);
        df2.v8_index_sin      = axera_cmm_view(df2.v8_in_arena.get(), o_isin,  4 * ROT * 2);
    }

    constexpr size_t SZ_DELTA_K    = (size_t) NG * 48 * 8 * 128 * 2;
    constexpr size_t SZ_DELTA_U    = (size_t) NG * 48 * 8 * 128 * 4;
    constexpr size_t SZ_DELTA_G    = (size_t) NG * 48 * 8 * 4;
    constexpr size_t SZ_DELTA_CONV = (size_t) NG * 8 * 10240 * 2;
    if (n_slots > 1) {
        constexpr size_t N_DB = (size_t) MAX_SLOTS * 2;
        df2.pool_delta_k    = alloc_df2_req(N_DB * SZ_DELTA_K,    "df2.pool_delta_k",    false);
        df2.pool_delta_u    = alloc_df2_req(N_DB * SZ_DELTA_U,    "df2.pool_delta_u",    false);
        df2.pool_delta_g    = alloc_df2_req(N_DB * SZ_DELTA_G,    "df2.pool_delta_g",    false);
        df2.pool_delta_conv = alloc_df2_req(N_DB * SZ_DELTA_CONV, "df2.pool_delta_conv", false);
        axera_host_pool().run((int64_t) N_DB, [&](int64_t i) {
            auto clr = [&](const axera_cmm & p, size_t one_b) {
                char * dst = (char *) p->vir + (size_t) i * one_b;
                memset(dst, 0, one_b);
                p->flush(dst, one_b);
            };
            clr(df2.pool_delta_k,    SZ_DELTA_K);
            clr(df2.pool_delta_u,    SZ_DELTA_U);
            clr(df2.pool_delta_g,    SZ_DELTA_G);
            clr(df2.pool_delta_conv, SZ_DELTA_CONV);
        });
        for (int s = 0; s < n_slots; ++s) {
            for (int b = 0; b < 2; ++b) {
                const size_t idx = (size_t) s * 2 + (size_t) b;
                slots[(size_t) s].df2_delta_k[b]    = axera_cmm_view(df2.pool_delta_k.get(),    idx * SZ_DELTA_K,    SZ_DELTA_K);
                slots[(size_t) s].df2_delta_u[b]    = axera_cmm_view(df2.pool_delta_u.get(),    idx * SZ_DELTA_U,    SZ_DELTA_U);
                slots[(size_t) s].df2_delta_g[b]    = axera_cmm_view(df2.pool_delta_g.get(),    idx * SZ_DELTA_G,    SZ_DELTA_G);
                slots[(size_t) s].df2_delta_conv[b] = axera_cmm_view(df2.pool_delta_conv.get(), idx * SZ_DELTA_CONV, SZ_DELTA_CONV);
            }
        }
        for (int b = 0; b < 2; ++b) {
            df2.delta_k[b].swap(slots[(size_t) active_slot].df2_delta_k[b]);
            df2.delta_u[b].swap(slots[(size_t) active_slot].df2_delta_u[b]);
            df2.delta_g[b].swap(slots[(size_t) active_slot].df2_delta_g[b]);
            df2.delta_conv[b].swap(slots[(size_t) active_slot].df2_delta_conv[b]);
        }
    } else {
        for (int s = 0; s < 2; ++s) {
            df2.delta_k[s]    = alloc_df2_req(SZ_DELTA_K,    "df2.delta_k",    true);
            df2.delta_u[s]    = alloc_df2_req(SZ_DELTA_U,    "df2.delta_u",    true);
            df2.delta_g[s]    = alloc_df2_req(SZ_DELTA_G,    "df2.delta_g",    true);
            df2.delta_conv[s] = alloc_df2_req(SZ_DELTA_CONV, "df2.delta_conv", true);
        }
    }

    // Arena 4: Verify8 fast outputs (argmax_ids + argmax_vals + ctx_raw)
    {
        arena_builder ab;
        const size_t o_ids  = ab.add(8 * sizeof(int32_t));
        const size_t o_vals = ab.add(8 * sizeof(float));
        const size_t o_ctx  = ab.add(8 * (size_t) H * 2);
        df2.v8_out_fast_arena = axera_cmm_alloc(ab.cur);
        df2.v8_argmax_ids     = axera_cmm_view(df2.v8_out_fast_arena.get(), o_ids,  8 * sizeof(int32_t));
        df2.v8_argmax_vals    = axera_cmm_view(df2.v8_out_fast_arena.get(), o_vals, 8 * sizeof(float));
        df2.v8_ctx_raw        = axera_cmm_view(df2.v8_out_fast_arena.get(), o_ctx,  8 * (size_t) H * 2);
    }
    // Arena 5: Verify8 commit outputs (ple_norm + qsa_tail_rows)
    {
        arena_builder ab;
        const size_t o_ple  = ab.add(8 * (size_t) BR * H * 2);
        const size_t o_tail = ab.add(8 * (size_t) NQ * 4 * 128 * 2);
        df2.v8_commit_arena  = axera_cmm_alloc(ab.cur);
        df2.v8_ple_norm      = axera_cmm_view(df2.v8_commit_arena.get(), o_ple,  8 * (size_t) BR * H * 2);
        df2.v8_qsa_tail_rows = axera_cmm_view(df2.v8_commit_arena.get(), o_tail, 8 * (size_t) NQ * 4 * 128 * 2);
    }
    df2.v8_h_final = alloc_df2_req(8 * (size_t) H * 2, "df2.v8_h_final", true);
    df2.v8_logits  = try_alloc_cmm_with_ple_fallback(8ULL * VOCAB * sizeof(float), "df2.v8_logits", false);
    if (!df2.v8_logits) {
        GGML_LOG_WARN("axera qwen38_flash dflash2: deferred v8_logits allocation (%.1f MiB); greedy argmax stays active\n",
                      (8ULL * VOCAB * sizeof(float)) / 1048576.0);
    }
    df2.accept_ctx_raw.assign(8 * (size_t) H, (uint16_t) 0);

    const auto v8_wmap = build_target_wmap();

    // 5) Pre-bind Verify8 for out_slot = 0 and 1
    const std::map<std::string, AX_ENGINE_IO_BUFFER_T> v8_static_rt = {
        { "tok_embd_in",      axera_io(df2.v8_tok_embd) },
        { "ple_embd",         axera_io(df2.v8_ple_embd) },
        { "nprev_i",          axera_io(df2.v8_nprev_i) },
        { "state_active_f",   axera_io(df2.v8_state_active_f) },
        { "verify_rows",      axera_io(df2.v8_verify_rows) },
        { "positions",        axera_io(df2.v8_positions) },
        { "kv_length",        axera_io(df2.v8_kv_length) },
        { "cache_location",   axera_io(df2.v8_cache_location) },
        { "pages",            axera_io(PAGES) },
        { "q_cos",            axera_io(df2.v8_q_cos) },
        { "q_sin",            axera_io(df2.v8_q_sin) },
        { "index_cos",        axera_io(df2.v8_index_cos) },
        { "index_sin",        axera_io(df2.v8_index_sin) },
        { "cos_block_base",   axera_io(df2.v8_cos_block_base) },
        { "gdn_state",        axera_io(GST) },
        { "gdn_q_conv_state", axera_io(GQ) },
        { "gdn_k_conv_state", axera_io(GK) },
        { "gdn_v_conv_state", axera_io(GV) },
        { "ple_state",        axera_io(PST) },
        { "qsa_cache",        axera_io(CACHE) },
        { "qsa_index_cache",  axera_io(INDEX) },
        { "qsa_raw_tail",     axera_io(RAW) },
    };
    for (int os = 0; os < 2; ++os) {
        const int ps = 1 - os;
        df2.v8_in[os].resize(df2.k_verify8.info->nInputSize);
        for (AX_U32 i = 0; i < df2.k_verify8.info->nInputSize; ++i) {
            const std::string n = df2.k_verify8.info->pInputs[i].pName;
            const size_t exp_b  = (size_t) df2.k_verify8.info->pInputs[i].nSize;
            AX_ENGINE_IO_BUFFER_T buf{};
            if (v8_static_rt.count(n))       buf = v8_static_rt.at(n);
            else if (v8_wmap.count(n))       buf = v8_wmap.at(n);
            else if (df2.npu_banks.count(n)) buf = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
            else if (n == "prev_k_bank")     buf = axera_io(df2.delta_k[ps], SZ_DELTA_K);
            else if (n == "prev_u_bank")     buf = axera_io(df2.delta_u[ps], SZ_DELTA_U);
            else if (n == "prev_g_bank")     buf = axera_io(df2.delta_g[ps], SZ_DELTA_G);
            else if (n == "prev_conv_bank")  buf = axera_io(df2.delta_conv[ps], SZ_DELTA_CONV);
            else GGML_ABORT("axera qwen38_flash dflash2: unbound verify8 input %s\n", n.c_str());
            if ((size_t) buf.nSize != exp_b) {
                GGML_ABORT("axera qwen38_flash dflash2: verify8 input %s size mismatch (%zu vs %zu)\n",
                           n.c_str(), (size_t) buf.nSize, exp_b);
            }
            df2.v8_in[os][i] = buf;
            if (os == 0) {
                if      (n == "gdn_state")        df2.v8_slot_gst = (int) i;
                else if (n == "gdn_q_conv_state") df2.v8_slot_gq  = (int) i;
                else if (n == "gdn_k_conv_state") df2.v8_slot_gk  = (int) i;
                else if (n == "gdn_v_conv_state") df2.v8_slot_gv  = (int) i;
                else if (n == "ple_state")        df2.v8_slot_pst = (int) i;
                else if (n == "prev_k_bank")      df2.v8_slot_pk  = (int) i;
                else if (n == "prev_u_bank")      df2.v8_slot_pu  = (int) i;
                else if (n == "prev_g_bank")      df2.v8_slot_pg  = (int) i;
                else if (n == "prev_conv_bank")   df2.v8_slot_pc  = (int) i;
            }
        }
        df2.v8_out[os].resize(df2.k_verify8.info->nOutputSize);
        for (AX_U32 i = 0; i < df2.k_verify8.info->nOutputSize; ++i) {
            const std::string n = df2.k_verify8.info->pOutputs[i].pName;
            const size_t exp_b  = (size_t) df2.k_verify8.info->pOutputs[i].nSize;
            AX_ENGINE_IO_BUFFER_T buf{};
            if      (n == "argmax_ids_out")    buf = axera_io(df2.v8_argmax_ids);
            else if (n == "argmax_vals_out")   buf = axera_io(df2.v8_argmax_vals);
            else if (n == "ctx_raw_out")       buf = axera_io(df2.v8_ctx_raw);
            else if (n == "h_final_out")       buf = axera_io(df2.v8_h_final);
            else if (n == "ple_norm_out")      buf = axera_io(df2.v8_ple_norm);
            else if (n == "qsa_tail_rows_out") buf = axera_io(df2.v8_qsa_tail_rows);
            else if (n == "out_k_bank")        buf = axera_io(df2.delta_k[os], SZ_DELTA_K);
            else if (n == "out_u_bank")        buf = axera_io(df2.delta_u[os], SZ_DELTA_U);
            else if (n == "out_g_bank")        buf = axera_io(df2.delta_g[os], SZ_DELTA_G);
            else if (n == "out_conv_bank")     buf = axera_io(df2.delta_conv[os], SZ_DELTA_CONV);
            else GGML_ABORT("axera qwen38_flash dflash2: unbound verify8 output %s\n", n.c_str());
            if ((size_t) buf.nSize != exp_b) {
                GGML_ABORT("axera qwen38_flash dflash2: verify8 output %s size mismatch (%zu vs %zu)\n",
                           n.c_str(), (size_t) buf.nSize, exp_b);
            }
            df2.v8_out[os][i] = buf;
            if (os == 0) {
                if      (n == "out_k_bank")    df2.v8_out_ok = (int) i;
                else if (n == "out_u_bank")    df2.v8_out_ou = (int) i;
                else if (n == "out_g_bank")    df2.v8_out_og = (int) i;
                else if (n == "out_conv_bank") df2.v8_out_oc = (int) i;
            }
        }
    }

    // 6) Pre-bind lm_head8
    for (AX_U32 i = 0; i < df2.k_lm_head8.info->nInputSize; ++i) {
        const std::string n = df2.k_lm_head8.info->pInputs[i].pName;
        if      (n == "h_final_in") df2.k_lm_head8.in[i] = axera_io(df2.v8_h_final);
        else if (v8_wmap.count(n))  df2.k_lm_head8.in[i] = v8_wmap.at(n);
        else GGML_ABORT("axera qwen38_flash dflash2: unbound lm_head8 input %s\n", n.c_str());
    }
    if (df2.v8_logits) {
        df2.k_lm_head8.out[0] = axera_io(df2.v8_logits, 8ULL * VOCAB * sizeof(float));
    }

    // 7) Pre-bind Draft, ctx_prefill, tap_prefill
    const std::map<std::string, AX_ENGINE_IO_BUFFER_T> draft_rt = {
        { "noise_embd",      axera_io(df2.noise_embd) },
        { "ctx_raw",         axera_io(df2.ctx_raw_in) },
        { "ctx_slots",       axera_io(df2.ctx_slots) },
        { "ctx_pos",         axera_io(df2.ctx_pos) },
        { "ctx_cos",         axera_io(df2.ctx_cos) },
        { "ctx_sin",         axera_io(df2.ctx_sin) },
        { "noise_cos",       axera_io(df2.noise_cos) },
        { "noise_sin",       axera_io(df2.noise_sin) },
        { "kv_pos",          axera_io(df2.kv_pos) },
        { "noise_pos",       axera_io(df2.noise_pos) },
        { "kv_tiles_active", axera_io(df2.kv_tiles_active) },
        { "draft_kv_k",      axera_io(df2.draft_kv_k) },
        { "draft_kv_v",      axera_io(df2.draft_kv_v) },
    };
    for (AX_U32 i = 0; i < df2.k_draft.info->nInputSize; ++i) {
        const std::string n = df2.k_draft.info->pInputs[i].pName;
        const size_t exp_b  = (size_t) df2.k_draft.info->pInputs[i].nSize;
        AX_ENGINE_IO_BUFFER_T buf{};
        if      (draft_rt.count(n))      buf = draft_rt.at(n);
        else if (df2.npu_banks.count(n)) buf = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
        else if (v8_wmap.count(n))       buf = v8_wmap.at(n);
        else GGML_ABORT("axera qwen38_flash dflash2: unbound draft input %s\n", n.c_str());
        GGML_ASSERT((size_t) buf.nSize == exp_b);
        df2.k_draft.in[i] = buf;
        if      (n == "draft_kv_k") df2.draft_slot_kv_k = (int) i;
        else if (n == "draft_kv_v") df2.draft_slot_kv_v = (int) i;
    }
    for (AX_U32 i = 0; i < df2.k_draft.info->nOutputSize; ++i) {
        const std::string n = df2.k_draft.info->pOutputs[i].pName;
        if      (n == "top16_vals_out") df2.k_draft.out[i] = axera_io(df2.top16_vals);
        else if (n == "top16_ids_out")  df2.k_draft.out[i] = axera_io(df2.top16_ids);
        else if (n == "sel_hidden_out") df2.k_draft.out[i] = axera_io(df2.sel_hidden);
        else if (n == "h7_out")         df2.k_draft.out[i] = axera_io(df2.h7_out);
        else GGML_ABORT("axera qwen38_flash dflash2: unbound draft output %s\n", n.c_str());
    }

    auto bind_pre = [&](df2_kernel & k, int & slot_k, int & slot_v) {
        for (AX_U32 i = 0; i < k.info->nInputSize; ++i) {
            const std::string n = k.info->pInputs[i].pName;
            if      (n == "ctx_raw")    k.in[i] = axera_io(df2.ctx_pre_raw);
            else if (n == "taps_in")    k.in[i] = axera_io(df2.tap_pre_in);
            else if (n == "ctx_slots")  k.in[i] = axera_io(df2.ctx_pre_slots);
            else if (n == "ctx_cos")    k.in[i] = axera_io(df2.ctx_pre_cos);
            else if (n == "ctx_sin")    k.in[i] = axera_io(df2.ctx_pre_sin);
            else if (n == "draft_kv_k") { k.in[i] = axera_io(df2.draft_kv_k); slot_k = (int) i; }
            else if (n == "draft_kv_v") { k.in[i] = axera_io(df2.draft_kv_v); slot_v = (int) i; }
            else if (df2.npu_banks.count(n)) k.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
            else GGML_ABORT("axera qwen38_flash dflash2: unbound prefill input %s\n", n.c_str());
        }
        k.out[0] = axera_io(df2.pre_done_out, 4 * sizeof(int32_t));
    };
    bind_pre(df2.k_ctx_prefill, df2.ctx_pre_slot_kv_k, df2.ctx_pre_slot_kv_v);
    bind_pre(df2.k_tap_prefill, df2.tap_pre_slot_kv_k, df2.tap_pre_slot_kv_v);

    // 8) Multi-slot 8x4 DFlash2 kernels (loaded only when n_slots > 1)
    if (n_slots > 1) {
        auto find_mu_k = [&](const char * env_dir, const char * jkey, const char * defv) -> std::string {
            std::string fname = (j.contains("kernels") && j.at("kernels").contains(jkey))
                ? j.at("kernels").at(jkey).get<std::string>()
                : std::string(defv);
            struct stat st{};
            if (env_dir) {
                if (const char * d = std::getenv(env_dir); d && *d) {
                    const std::string p = std::string(d) + "/" + fname;
                    if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) return p;
                }
            }
            if (const char * d = std::getenv("GGML_AXERA_Q38F_8X4_DIR"); d && *d) {
                const std::string p = std::string(d) + "/" + fname;
                if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) return p;
            }
            const std::string p1 = df2.dir + "/" + fname;
            if (stat(p1.c_str(), &st) == 0 && S_ISREG(st.st_mode)) return p1;
            const std::string p2 = man.dir + "/" + fname;
            if (stat(p2.c_str(), &st) == 0 && S_ISREG(st.st_mode)) return p2;
            return {};
        };

        const std::string d8_path = q38f_8x4_enabled()
            ? find_mu_k(nullptr, "draft_8x4", "q38fn_dflash2_draft_8x4.axmodel") : std::string{};
        if (!d8_path.empty()) {
            df2.k_draft_8x4.load(d8_path, "q38f_df2_draft_8x4");
            {
                arena_builder ab;
                const size_t o_as   = ab.add(sizeof(int32_t));
                const size_t o_sids = ab.add(8 * sizeof(int32_t));
                const size_t o_csl  = ab.add(8 * 4 * sizeof(int32_t));
                const size_t o_cpos = ab.add(8 * 4 * sizeof(int32_t));
                const size_t o_npos = ab.add(8 * 4 * sizeof(int32_t));
                const size_t o_kvt  = ab.add(8 * sizeof(int32_t));
                const size_t o_ccos = ab.add(8 * 4 * 128 * 2);
                const size_t o_csin = ab.add(8 * 4 * 128 * 2);
                const size_t o_ncos = ab.add(8 * 4 * 128 * 2);
                const size_t o_nsin = ab.add(8 * 4 * 128 * 2);
                const size_t o_kvp  = ab.add(8 * (size_t) q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                const size_t o_craw = ab.add(8 * 4 * (size_t) H * 2);
                const size_t o_nemb = ab.add(8 * 4 * (size_t) H * 2);
                df2.d8_in_arena       = axera_cmm_alloc(ab.cur);
                df2.d8_active_slots   = axera_cmm_view(df2.d8_in_arena.get(), o_as,   sizeof(int32_t));
                df2.d8_slot_ids       = axera_cmm_view(df2.d8_in_arena.get(), o_sids, 8 * sizeof(int32_t));
                df2.d8_ctx_slots      = axera_cmm_view(df2.d8_in_arena.get(), o_csl,  8 * 4 * sizeof(int32_t));
                df2.d8_ctx_pos        = axera_cmm_view(df2.d8_in_arena.get(), o_cpos, 8 * 4 * sizeof(int32_t));
                df2.d8_noise_pos      = axera_cmm_view(df2.d8_in_arena.get(), o_npos, 8 * 4 * sizeof(int32_t));
                df2.d8_kv_tiles_active= axera_cmm_view(df2.d8_in_arena.get(), o_kvt,  8 * sizeof(int32_t));
                df2.d8_ctx_cos        = axera_cmm_view(df2.d8_in_arena.get(), o_ccos, 8 * 4 * 128 * 2);
                df2.d8_ctx_sin        = axera_cmm_view(df2.d8_in_arena.get(), o_csin, 8 * 4 * 128 * 2);
                df2.d8_noise_cos      = axera_cmm_view(df2.d8_in_arena.get(), o_ncos, 8 * 4 * 128 * 2);
                df2.d8_noise_sin      = axera_cmm_view(df2.d8_in_arena.get(), o_nsin, 8 * 4 * 128 * 2);
                df2.d8_kv_pos         = axera_cmm_view(df2.d8_in_arena.get(), o_kvp,  8 * (size_t) q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                df2.d8_ctx_raw        = axera_cmm_view(df2.d8_in_arena.get(), o_craw, 8 * 4 * (size_t) H * 2);
                df2.d8_noise_embd     = axera_cmm_view(df2.d8_in_arena.get(), o_nemb, 8 * 4 * (size_t) H * 2);
                // Pre-fill rows 1..3 of all 8 slots in d8_noise_embd with permanent mask_token_id embedding
                uint16_t * nd = (uint16_t *) df2.d8_noise_embd->vir;
                const int32_t mid = (df2.mask_token_id >= 0 && df2.mask_token_id < VOCAB) ? df2.mask_token_id : 0;
                const uint16_t * mask_row = embd_bf16 + (size_t) mid * H;
                for (int s = 0; s < 8; ++s) {
                    for (int r = 1; r < 4; ++r) {
                        memcpy(nd + ((size_t) s * 4 + (size_t) r) * H, mask_row, (size_t) H * sizeof(uint16_t));
                    }
                }
                df2.d8_in_arena->flush();
            }
            {
                arena_builder ab;
                const size_t o_vals = ab.add(8 * 3 * 16 * sizeof(float));
                const size_t o_ids  = ab.add(8 * 3 * 16 * sizeof(int32_t));
                const size_t o_sel  = ab.add(8 * 3 * 256 * sizeof(float));
                df2.d8_out_arena  = axera_cmm_alloc(ab.cur);
                df2.d8_top16_vals = axera_cmm_view(df2.d8_out_arena.get(), o_vals, 8 * 3 * 16 * sizeof(float));
                df2.d8_top16_ids  = axera_cmm_view(df2.d8_out_arena.get(), o_ids,  8 * 3 * 16 * sizeof(int32_t));
                df2.d8_sel_hidden = axera_cmm_view(df2.d8_out_arena.get(), o_sel,  8 * 3 * 256 * sizeof(float));
            }
            df2.d8_h3_out = axera_cmm_alloc(8 * 3 * (size_t) H * 2);
            const std::map<std::string, AX_ENGINE_IO_BUFFER_T> d8_rt = {
                { "active_slots",    axera_io(df2.d8_active_slots) },
                { "slot_ids",        axera_io(df2.d8_slot_ids) },
                { "noise_embd",      axera_io(df2.d8_noise_embd) },
                { "ctx_raw",         axera_io(df2.d8_ctx_raw) },
                { "ctx_slots",       axera_io(df2.d8_ctx_slots) },
                { "ctx_pos",         axera_io(df2.d8_ctx_pos) },
                { "ctx_cos",         axera_io(df2.d8_ctx_cos) },
                { "ctx_sin",         axera_io(df2.d8_ctx_sin) },
                { "noise_cos",       axera_io(df2.d8_noise_cos) },
                { "noise_sin",       axera_io(df2.d8_noise_sin) },
                { "kv_pos",          axera_io(df2.d8_kv_pos) },
                { "noise_pos",       axera_io(df2.d8_noise_pos) },
                { "kv_tiles_active", axera_io(df2.d8_kv_tiles_active) },
                { "draft_kv_k_pool", axera_io(df2.pool_kv_k) },
                { "draft_kv_v_pool", axera_io(df2.pool_kv_v) },
            };
            for (AX_U32 i = 0; i < df2.k_draft_8x4.info->nInputSize; ++i) {
                const std::string n = df2.k_draft_8x4.info->pInputs[i].pName;
                const size_t exp_b  = (size_t) df2.k_draft_8x4.info->pInputs[i].nSize;
                AX_ENGINE_IO_BUFFER_T buf{};
                if      (d8_rt.count(n))         buf = d8_rt.at(n);
                else if (df2.npu_banks.count(n)) buf = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                else if (v8_wmap.count(n))       buf = v8_wmap.at(n);
                else GGML_ABORT("axera qwen38_flash dflash2: unbound draft_8x4 input %s\n", n.c_str());
                if ((size_t) buf.nSize != exp_b) {
                    GGML_ABORT("axera qwen38_flash dflash2: draft_8x4 input %s size mismatch (%zu vs %zu)\n",
                               n.c_str(), (size_t) buf.nSize, exp_b);
                }
                df2.k_draft_8x4.in[i] = buf;
            }
            for (AX_U32 i = 0; i < df2.k_draft_8x4.info->nOutputSize; ++i) {
                const std::string n = df2.k_draft_8x4.info->pOutputs[i].pName;
                const size_t exp_b  = (size_t) df2.k_draft_8x4.info->pOutputs[i].nSize;
                AX_ENGINE_IO_BUFFER_T buf{};
                if      (n == "top16_vals_out") buf = axera_io(df2.d8_top16_vals);
                else if (n == "top16_ids_out")  buf = axera_io(df2.d8_top16_ids);
                else if (n == "sel_hidden_out") buf = axera_io(df2.d8_sel_hidden);
                else if (n == "h3_out")         buf = axera_io(df2.d8_h3_out);
                else GGML_ABORT("axera qwen38_flash dflash2: unbound draft_8x4 output %s\n", n.c_str());
                GGML_ASSERT((size_t) buf.nSize == exp_b);
                df2.k_draft_8x4.out[i] = buf;
            }
            df2.has_draft_8x4 = true;
        }

        const std::string v84_path = q38f_8x4_enabled()
            ? find_mu_k(nullptr, "verify_8x4", "q38fn_verify_8x4_fused.axmodel") : std::string{};
        if (!v84_path.empty()) {
            df2.k_verify_8x4.load(v84_path, "q38f_df2_verify_8x4");
            {
                arena_builder ab;
                const size_t o_tok   = ab.add(8 * 4 * (size_t) H * 2);
                const size_t o_ple   = ab.add(8 * 4 * (size_t) H * 2);
                const size_t o_as    = ab.add(sizeof(int32_t));
                const size_t o_sids  = ab.add(8 * sizeof(int32_t));
                const size_t o_nprev = ab.add(8 * sizeof(int32_t));
                const size_t o_sa    = ab.add(8 * sizeof(float));
                const size_t o_vr    = ab.add(8 * sizeof(int32_t));
                const size_t o_pdel  = ab.add(8 * sizeof(int32_t));
                const size_t o_odel  = ab.add(8 * sizeof(int32_t));
                const size_t o_pos   = ab.add(8 * 4 * sizeof(int32_t));
                const size_t o_kvl   = ab.add(8 * sizeof(int32_t));
                const size_t o_cloc  = ab.add(8 * 2 * sizeof(int32_t));
                const size_t o_pages = ab.add(8 * (size_t) QPAGES * sizeof(int32_t));
                const size_t o_qcos  = ab.add(8 * 4 * (size_t) ROT * 2);
                const size_t o_qsin  = ab.add(8 * 4 * (size_t) ROT * 2);
                const size_t o_icos  = ab.add(8 * 4 * (size_t) ROT * 2);
                const size_t o_isin  = ab.add(8 * 4 * (size_t) ROT * 2);
                const size_t o_cbb   = ab.add(8 * sizeof(int32_t));
                df2.v84_in_arena       = axera_cmm_alloc(ab.cur);
                df2.v84_tok_embd       = axera_cmm_view(df2.v84_in_arena.get(), o_tok,   8 * 4 * (size_t) H * 2);
                df2.v84_ple_embd       = axera_cmm_view(df2.v84_in_arena.get(), o_ple,   8 * 4 * (size_t) H * 2);
                df2.v84_active_slots   = axera_cmm_view(df2.v84_in_arena.get(), o_as,    sizeof(int32_t));
                df2.v84_slot_ids       = axera_cmm_view(df2.v84_in_arena.get(), o_sids,  8 * sizeof(int32_t));
                df2.v84_nprev_i        = axera_cmm_view(df2.v84_in_arena.get(), o_nprev, 8 * sizeof(int32_t));
                df2.v84_state_active_f = axera_cmm_view(df2.v84_in_arena.get(), o_sa,    8 * sizeof(float));
                df2.v84_verify_rows    = axera_cmm_view(df2.v84_in_arena.get(), o_vr,    8 * sizeof(int32_t));
                df2.v84_prev_delta_idx = axera_cmm_view(df2.v84_in_arena.get(), o_pdel,  8 * sizeof(int32_t));
                df2.v84_out_delta_idx  = axera_cmm_view(df2.v84_in_arena.get(), o_odel,  8 * sizeof(int32_t));
                df2.v84_positions      = axera_cmm_view(df2.v84_in_arena.get(), o_pos,   8 * 4 * sizeof(int32_t));
                df2.v84_kv_lengths     = axera_cmm_view(df2.v84_in_arena.get(), o_kvl,   8 * sizeof(int32_t));
                df2.v84_cache_locations= axera_cmm_view(df2.v84_in_arena.get(), o_cloc,  8 * 2 * sizeof(int32_t));
                df2.v84_pages          = axera_cmm_view(df2.v84_in_arena.get(), o_pages, 8 * (size_t) QPAGES * sizeof(int32_t));
                df2.v84_q_cos          = axera_cmm_view(df2.v84_in_arena.get(), o_qcos,  8 * 4 * (size_t) ROT * 2);
                df2.v84_q_sin          = axera_cmm_view(df2.v84_in_arena.get(), o_qsin,  8 * 4 * (size_t) ROT * 2);
                df2.v84_index_cos      = axera_cmm_view(df2.v84_in_arena.get(), o_icos,  8 * 4 * (size_t) ROT * 2);
                df2.v84_index_sin      = axera_cmm_view(df2.v84_in_arena.get(), o_isin,  8 * 4 * (size_t) ROT * 2);
                df2.v84_cos_block_base = axera_cmm_view(df2.v84_in_arena.get(), o_cbb,   8 * sizeof(int32_t));
            }
            {
                arena_builder ab;
                const size_t o_ids  = ab.add(8 * 4 * sizeof(int32_t));
                const size_t o_vals = ab.add(8 * 4 * sizeof(float));
                const size_t o_ctx  = ab.add(8 * 4 * (size_t) H * 2);
                df2.v84_out_fast_arena = axera_cmm_alloc(ab.cur);
                df2.v84_argmax_ids     = axera_cmm_view(df2.v84_out_fast_arena.get(), o_ids,  8 * 4 * sizeof(int32_t));
                df2.v84_argmax_vals    = axera_cmm_view(df2.v84_out_fast_arena.get(), o_vals, 8 * 4 * sizeof(float));
                df2.v84_ctx_raw        = axera_cmm_view(df2.v84_out_fast_arena.get(), o_ctx,  8 * 4 * (size_t) H * 2);
            }
            {
                arena_builder ab;
                const size_t o_ple  = ab.add(8 * 4 * (size_t) BR * H * 2);
                const size_t o_tail = ab.add(8 * 4 * (size_t) NQ * 4 * 128 * 2);
                df2.v84_commit_arena  = axera_cmm_alloc(ab.cur);
                df2.v84_ple_norm      = axera_cmm_view(df2.v84_commit_arena.get(), o_ple,  8 * 4 * (size_t) BR * H * 2);
                df2.v84_qsa_tail_rows = axera_cmm_view(df2.v84_commit_arena.get(), o_tail, 8 * 4 * (size_t) NQ * 4 * 128 * 2);
            }
            df2.v84_h_final = axera_cmm_alloc(8 * 4 * (size_t) H * 2);

            const std::map<std::string, AX_ENGINE_IO_BUFFER_T> v84_rt = {
                { "tok_embd_in",     axera_io(df2.v84_tok_embd) },
                { "ple_embd",        axera_io(df2.v84_ple_embd) },
                { "active_slots",    axera_io(df2.v84_active_slots) },
                { "slot_ids",        axera_io(df2.v84_slot_ids) },
                { "nprev_i",         axera_io(df2.v84_nprev_i) },
                { "state_active_f",  axera_io(df2.v84_state_active_f) },
                { "verify_rows",     axera_io(df2.v84_verify_rows) },
                { "prev_delta_idx",  axera_io(df2.v84_prev_delta_idx) },
                { "out_delta_idx",   axera_io(df2.v84_out_delta_idx) },
                { "positions",       axera_io(df2.v84_positions) },
                { "kv_lengths",      axera_io(df2.v84_kv_lengths) },
                { "cache_locations", axera_io(df2.v84_cache_locations) },
                { "pages",           axera_io(df2.v84_pages) },
                { "q_cos",           axera_io(df2.v84_q_cos) },
                { "q_sin",           axera_io(df2.v84_q_sin) },
                { "index_cos",       axera_io(df2.v84_index_cos) },
                { "index_sin",       axera_io(df2.v84_index_sin) },
                { "cos_block_base",  axera_io(df2.v84_cos_block_base) },
                { "gdn_state_pool",  axera_io(pool_GST) },
                { "gdn_q_conv_pool", axera_io(pool_GQ) },
                { "gdn_k_conv_pool", axera_io(pool_GK) },
                { "gdn_v_conv_pool", axera_io(pool_GV) },
                { "ple_state_pool",  axera_io(pool_PST) },
                { "qsa_cache",       axera_io(CACHE) },
                { "qsa_index_cache", axera_io(INDEX) },
                { "qsa_raw_tail",    axera_io(RAW) },
                { "delta_k_pool",    axera_io(df2.pool_delta_k) },
                { "delta_u_pool",    axera_io(df2.pool_delta_u) },
                { "delta_g_pool",    axera_io(df2.pool_delta_g) },
                { "delta_conv_pool", axera_io(df2.pool_delta_conv) },
            };
            for (AX_U32 i = 0; i < df2.k_verify_8x4.info->nInputSize; ++i) {
                const std::string n = df2.k_verify_8x4.info->pInputs[i].pName;
                const size_t exp_b  = (size_t) df2.k_verify_8x4.info->pInputs[i].nSize;
                AX_ENGINE_IO_BUFFER_T buf{};
                if      (v84_rt.count(n))        buf = v84_rt.at(n);
                else if (v8_wmap.count(n))       buf = v8_wmap.at(n);
                else if (df2.npu_banks.count(n)) buf = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                else GGML_ABORT("axera qwen38_flash dflash2: unbound verify_8x4 input %s\n", n.c_str());
                if ((size_t) buf.nSize != exp_b) {
                    GGML_ABORT("axera qwen38_flash dflash2: verify_8x4 input %s size mismatch (%zu vs %zu)\n",
                               n.c_str(), (size_t) buf.nSize, exp_b);
                }
                df2.k_verify_8x4.in[i] = buf;
            }
            for (AX_U32 i = 0; i < df2.k_verify_8x4.info->nOutputSize; ++i) {
                const std::string n = df2.k_verify_8x4.info->pOutputs[i].pName;
                const size_t exp_b  = (size_t) df2.k_verify_8x4.info->pOutputs[i].nSize;
                AX_ENGINE_IO_BUFFER_T buf{};
                if      (n == "argmax_ids_out")    buf = axera_io(df2.v84_argmax_ids);
                else if (n == "argmax_vals_out")   buf = axera_io(df2.v84_argmax_vals);
                else if (n == "ctx_raw_out")       buf = axera_io(df2.v84_ctx_raw);
                else if (n == "h_final_out")       buf = axera_io(df2.v84_h_final);
                else if (n == "ple_norm_out")      buf = axera_io(df2.v84_ple_norm);
                else if (n == "qsa_tail_rows_out") buf = axera_io(df2.v84_qsa_tail_rows);
                else GGML_ABORT("axera qwen38_flash dflash2: unbound verify_8x4 output %s\n", n.c_str());
                if ((size_t) buf.nSize != exp_b) {
                    GGML_ABORT("axera qwen38_flash dflash2: verify_8x4 output %s size mismatch (%zu vs %zu)\n",
                               n.c_str(), (size_t) buf.nSize, exp_b);
                }
                df2.k_verify_8x4.out[i] = buf;
            }
            df2.has_verify_8x4 = true;
        }

        // Optional 4x8 multi-slot DFlash2 kernels (NP=2..4, n_draft_max=7; disable via GGML_AXERA_Q38F_4X8=0)
        if (q38f_4x8_enabled()) {
            const std::string d48_path = find_mu_k("GGML_AXERA_Q38F_4X8_DIR", "draft_4x8", "q38fn_dflash2_draft_4x8.axmodel");
            if (!d48_path.empty()) {
                df2.k_draft_4x8.load(d48_path, "q38f_df2_draft_4x8");
                {
                    arena_builder ab;
                    const size_t o_as   = ab.add(sizeof(int32_t));
                    const size_t o_sids = ab.add(4 * sizeof(int32_t));
                    const size_t o_csl  = ab.add(4 * 8 * sizeof(int32_t));
                    const size_t o_cpos = ab.add(4 * 8 * sizeof(int32_t));
                    const size_t o_npos = ab.add(4 * 8 * sizeof(int32_t));
                    const size_t o_kvt  = ab.add(4 * sizeof(int32_t));
                    const size_t o_ccos = ab.add(4 * 8 * 128 * 2);
                    const size_t o_csin = ab.add(4 * 8 * 128 * 2);
                    const size_t o_ncos = ab.add(4 * 8 * 128 * 2);
                    const size_t o_nsin = ab.add(4 * 8 * 128 * 2);
                    const size_t o_kvp  = ab.add(4 * (size_t) q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                    const size_t o_craw = ab.add(4 * 8 * (size_t) H * 2);
                    const size_t o_nemb = ab.add(4 * 8 * (size_t) H * 2);
                    df2.d48_in_arena        = axera_cmm_alloc(ab.cur);
                    df2.d48_active_slots    = axera_cmm_view(df2.d48_in_arena.get(), o_as,   sizeof(int32_t));
                    df2.d48_slot_ids        = axera_cmm_view(df2.d48_in_arena.get(), o_sids, 4 * sizeof(int32_t));
                    df2.d48_ctx_slots       = axera_cmm_view(df2.d48_in_arena.get(), o_csl,  4 * 8 * sizeof(int32_t));
                    df2.d48_ctx_pos         = axera_cmm_view(df2.d48_in_arena.get(), o_cpos, 4 * 8 * sizeof(int32_t));
                    df2.d48_noise_pos       = axera_cmm_view(df2.d48_in_arena.get(), o_npos, 4 * 8 * sizeof(int32_t));
                    df2.d48_kv_tiles_active = axera_cmm_view(df2.d48_in_arena.get(), o_kvt,  4 * sizeof(int32_t));
                    df2.d48_ctx_cos         = axera_cmm_view(df2.d48_in_arena.get(), o_ccos, 4 * 8 * 128 * 2);
                    df2.d48_ctx_sin         = axera_cmm_view(df2.d48_in_arena.get(), o_csin, 4 * 8 * 128 * 2);
                    df2.d48_noise_cos       = axera_cmm_view(df2.d48_in_arena.get(), o_ncos, 4 * 8 * 128 * 2);
                    df2.d48_noise_sin       = axera_cmm_view(df2.d48_in_arena.get(), o_nsin, 4 * 8 * 128 * 2);
                    df2.d48_kv_pos          = axera_cmm_view(df2.d48_in_arena.get(), o_kvp,  4 * (size_t) q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                    df2.d48_ctx_raw         = axera_cmm_view(df2.d48_in_arena.get(), o_craw, 4 * 8 * (size_t) H * 2);
                    df2.d48_noise_embd      = axera_cmm_view(df2.d48_in_arena.get(), o_nemb, 4 * 8 * (size_t) H * 2);
                    // Pre-fill rows 1..7 of all 4 slots in d48_noise_embd with permanent mask_token_id embedding
                    uint16_t * nd = (uint16_t *) df2.d48_noise_embd->vir;
                    const int32_t mid = (df2.mask_token_id >= 0 && df2.mask_token_id < VOCAB) ? df2.mask_token_id : 0;
                    const uint16_t * mask_row = embd_bf16 + (size_t) mid * H;
                    for (int s = 0; s < 4; ++s) {
                        for (int r = 1; r < 8; ++r) {
                            memcpy(nd + ((size_t) s * 8 + (size_t) r) * H, mask_row, (size_t) H * sizeof(uint16_t));
                        }
                    }
                    df2.d48_in_arena->flush();
                }
                {
                    arena_builder ab;
                    const size_t o_vals = ab.add(4 * 7 * 16 * sizeof(float));
                    const size_t o_ids  = ab.add(4 * 7 * 16 * sizeof(int32_t));
                    const size_t o_sel  = ab.add(4 * 7 * 256 * sizeof(float));
                    df2.d48_out_arena  = axera_cmm_alloc(ab.cur);
                    df2.d48_top16_vals = axera_cmm_view(df2.d48_out_arena.get(), o_vals, 4 * 7 * 16 * sizeof(float));
                    df2.d48_top16_ids  = axera_cmm_view(df2.d48_out_arena.get(), o_ids,  4 * 7 * 16 * sizeof(int32_t));
                    df2.d48_sel_hidden = axera_cmm_view(df2.d48_out_arena.get(), o_sel,  4 * 7 * 256 * sizeof(float));
                }
                df2.d48_h7_out = axera_cmm_alloc(4 * 7 * (size_t) H * 2);
                const std::map<std::string, AX_ENGINE_IO_BUFFER_T> d48_rt = {
                    { "active_slots",    axera_io(df2.d48_active_slots) },
                    { "slot_ids",        axera_io(df2.d48_slot_ids) },
                    { "noise_embd",      axera_io(df2.d48_noise_embd) },
                    { "ctx_raw",         axera_io(df2.d48_ctx_raw) },
                    { "ctx_slots",       axera_io(df2.d48_ctx_slots) },
                    { "ctx_pos",         axera_io(df2.d48_ctx_pos) },
                    { "ctx_cos",         axera_io(df2.d48_ctx_cos) },
                    { "ctx_sin",         axera_io(df2.d48_ctx_sin) },
                    { "noise_cos",       axera_io(df2.d48_noise_cos) },
                    { "noise_sin",       axera_io(df2.d48_noise_sin) },
                    { "kv_pos",          axera_io(df2.d48_kv_pos) },
                    { "noise_pos",       axera_io(df2.d48_noise_pos) },
                    { "kv_tiles_active", axera_io(df2.d48_kv_tiles_active) },
                    { "draft_kv_k_pool", axera_io(df2.pool_kv_k) },
                    { "draft_kv_v_pool", axera_io(df2.pool_kv_v) },
                };
                bool ok = true;
                for (AX_U32 i = 0; i < df2.k_draft_4x8.info->nInputSize; ++i) {
                    const std::string n = df2.k_draft_4x8.info->pInputs[i].pName;
                    const size_t exp_b  = (size_t) df2.k_draft_4x8.info->pInputs[i].nSize;
                    AX_ENGINE_IO_BUFFER_T buf{};
                    if      (d48_rt.count(n))        buf = d48_rt.at(n);
                    else if (df2.npu_banks.count(n)) buf = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                    else if (v8_wmap.count(n))       buf = v8_wmap.at(n);
                    else {
                        GGML_LOG_WARN("axera qwen38_flash dflash2: unbound draft_4x8 input %s; disabling draft_4x8\n", n.c_str());
                        ok = false;
                        break;
                    }
                    if ((size_t) buf.nSize != exp_b) {
                        GGML_LOG_WARN("axera qwen38_flash dflash2: draft_4x8 input %s size mismatch (%zu vs %zu); disabling draft_4x8\n",
                                      n.c_str(), (size_t) buf.nSize, exp_b);
                        ok = false;
                        break;
                    }
                    df2.k_draft_4x8.in[i] = buf;
                }
                for (AX_U32 i = 0; ok && i < df2.k_draft_4x8.info->nOutputSize; ++i) {
                    const std::string n = df2.k_draft_4x8.info->pOutputs[i].pName;
                    const size_t exp_b  = (size_t) df2.k_draft_4x8.info->pOutputs[i].nSize;
                    AX_ENGINE_IO_BUFFER_T buf{};
                    if      (n == "top16_vals_out") buf = axera_io(df2.d48_top16_vals);
                    else if (n == "top16_ids_out")  buf = axera_io(df2.d48_top16_ids);
                    else if (n == "sel_hidden_out") buf = axera_io(df2.d48_sel_hidden);
                    else if (n == "h7_out")         buf = axera_io(df2.d48_h7_out);
                    else {
                        GGML_LOG_WARN("axera qwen38_flash dflash2: unbound draft_4x8 output %s; disabling draft_4x8\n", n.c_str());
                        ok = false;
                        break;
                    }
                    if ((size_t) buf.nSize != exp_b) {
                        GGML_LOG_WARN("axera qwen38_flash dflash2: draft_4x8 output %s size mismatch (%zu vs %zu); disabling draft_4x8\n",
                                      n.c_str(), (size_t) buf.nSize, exp_b);
                        ok = false;
                        break;
                    }
                    df2.k_draft_4x8.out[i] = buf;
                }
                if (ok) {
                    df2.has_draft_4x8 = true;
                } else {
                    df2.k_draft_4x8.destroy();
                }
            }

            const std::string v48_path = find_mu_k("GGML_AXERA_Q38F_4X8_DIR", "verify_4x8", "q38fn_verify_4x8_fused.axmodel");
            if (!v48_path.empty()) {
                df2.k_verify_4x8.load(v48_path, "q38f_df2_verify_4x8");
                {
                    arena_builder ab;
                    const size_t o_tok   = ab.add(4 * 8 * (size_t) H * 2);
                    const size_t o_ple   = ab.add(4 * 8 * (size_t) H * 2);
                    const size_t o_as    = ab.add(sizeof(int32_t));
                    const size_t o_sids  = ab.add(4 * sizeof(int32_t));
                    const size_t o_nprev = ab.add(4 * sizeof(int32_t));
                    const size_t o_sa    = ab.add(4 * sizeof(float));
                    const size_t o_vr    = ab.add(4 * sizeof(int32_t));
                    const size_t o_pdel  = ab.add(4 * sizeof(int32_t));
                    const size_t o_odel  = ab.add(4 * sizeof(int32_t));
                    const size_t o_pos   = ab.add(4 * 8 * sizeof(int32_t));
                    const size_t o_kvl   = ab.add(4 * sizeof(int32_t));
                    const size_t o_cloc  = ab.add(4 * 2 * sizeof(int32_t));
                    const size_t o_pages = ab.add(4 * (size_t) QPAGES * sizeof(int32_t));
                    const size_t o_qcos  = ab.add(4 * 8 * (size_t) ROT * 2);
                    const size_t o_qsin  = ab.add(4 * 8 * (size_t) ROT * 2);
                    const size_t o_icos  = ab.add(4 * 4 * (size_t) ROT * 2);
                    const size_t o_isin  = ab.add(4 * 4 * (size_t) ROT * 2);
                    const size_t o_cbb   = ab.add(4 * sizeof(int32_t));
                    df2.v48_in_arena        = axera_cmm_alloc(ab.cur);
                    df2.v48_tok_embd        = axera_cmm_view(df2.v48_in_arena.get(), o_tok,   4 * 8 * (size_t) H * 2);
                    df2.v48_ple_embd        = axera_cmm_view(df2.v48_in_arena.get(), o_ple,   4 * 8 * (size_t) H * 2);
                    df2.v48_active_slots    = axera_cmm_view(df2.v48_in_arena.get(), o_as,    sizeof(int32_t));
                    df2.v48_slot_ids        = axera_cmm_view(df2.v48_in_arena.get(), o_sids,  4 * sizeof(int32_t));
                    df2.v48_nprev_i         = axera_cmm_view(df2.v48_in_arena.get(), o_nprev, 4 * sizeof(int32_t));
                    df2.v48_state_active_f  = axera_cmm_view(df2.v48_in_arena.get(), o_sa,    4 * sizeof(float));
                    df2.v48_verify_rows     = axera_cmm_view(df2.v48_in_arena.get(), o_vr,    4 * sizeof(int32_t));
                    df2.v48_prev_delta_idx  = axera_cmm_view(df2.v48_in_arena.get(), o_pdel,  4 * sizeof(int32_t));
                    df2.v48_out_delta_idx   = axera_cmm_view(df2.v48_in_arena.get(), o_odel,  4 * sizeof(int32_t));
                    df2.v48_positions       = axera_cmm_view(df2.v48_in_arena.get(), o_pos,   4 * 8 * sizeof(int32_t));
                    df2.v48_kv_lengths      = axera_cmm_view(df2.v48_in_arena.get(), o_kvl,   4 * sizeof(int32_t));
                    df2.v48_cache_locations = axera_cmm_view(df2.v48_in_arena.get(), o_cloc,  4 * 2 * sizeof(int32_t));
                    df2.v48_pages           = axera_cmm_view(df2.v48_in_arena.get(), o_pages, 4 * (size_t) QPAGES * sizeof(int32_t));
                    df2.v48_q_cos           = axera_cmm_view(df2.v48_in_arena.get(), o_qcos,  4 * 8 * (size_t) ROT * 2);
                    df2.v48_q_sin           = axera_cmm_view(df2.v48_in_arena.get(), o_qsin,  4 * 8 * (size_t) ROT * 2);
                    df2.v48_index_cos       = axera_cmm_view(df2.v48_in_arena.get(), o_icos,  4 * 4 * (size_t) ROT * 2);
                    df2.v48_index_sin       = axera_cmm_view(df2.v48_in_arena.get(), o_isin,  4 * 4 * (size_t) ROT * 2);
                    df2.v48_cos_block_base  = axera_cmm_view(df2.v48_in_arena.get(), o_cbb,   4 * sizeof(int32_t));
                }
                {
                    arena_builder ab;
                    const size_t o_ids  = ab.add(4 * 8 * sizeof(int32_t));
                    const size_t o_vals = ab.add(4 * 8 * sizeof(float));
                    const size_t o_ctx  = ab.add(4 * 8 * (size_t) H * 2);
                    df2.v48_out_fast_arena = axera_cmm_alloc(ab.cur);
                    df2.v48_argmax_ids     = axera_cmm_view(df2.v48_out_fast_arena.get(), o_ids,  4 * 8 * sizeof(int32_t));
                    df2.v48_argmax_vals    = axera_cmm_view(df2.v48_out_fast_arena.get(), o_vals, 4 * 8 * sizeof(float));
                    df2.v48_ctx_raw        = axera_cmm_view(df2.v48_out_fast_arena.get(), o_ctx,  4 * 8 * (size_t) H * 2);
                }
                {
                    arena_builder ab;
                    const size_t o_ple  = ab.add(4 * 8 * (size_t) BR * H * 2);
                    const size_t o_tail = ab.add(4 * 8 * (size_t) NQ * 4 * 128 * 2);
                    df2.v48_commit_arena  = axera_cmm_alloc(ab.cur);
                    df2.v48_ple_norm      = axera_cmm_view(df2.v48_commit_arena.get(), o_ple,  4 * 8 * (size_t) BR * H * 2);
                    df2.v48_qsa_tail_rows = axera_cmm_view(df2.v48_commit_arena.get(), o_tail, 4 * 8 * (size_t) NQ * 4 * 128 * 2);
                }
                if (!df2.v84_h_final) {
                    df2.v84_h_final = axera_cmm_alloc(4 * 8 * (size_t) H * 2);
                }

                const std::map<std::string, AX_ENGINE_IO_BUFFER_T> v48_rt = {
                    { "tok_embd_in",     axera_io(df2.v48_tok_embd) },
                    { "ple_embd",        axera_io(df2.v48_ple_embd) },
                    { "active_slots",    axera_io(df2.v48_active_slots) },
                    { "slot_ids",        axera_io(df2.v48_slot_ids) },
                    { "nprev_i",         axera_io(df2.v48_nprev_i) },
                    { "state_active_f",  axera_io(df2.v48_state_active_f) },
                    { "verify_rows",     axera_io(df2.v48_verify_rows) },
                    { "prev_delta_idx",  axera_io(df2.v48_prev_delta_idx) },
                    { "out_delta_idx",   axera_io(df2.v48_out_delta_idx) },
                    { "positions",       axera_io(df2.v48_positions) },
                    { "kv_lengths",      axera_io(df2.v48_kv_lengths) },
                    { "cache_locations", axera_io(df2.v48_cache_locations) },
                    { "pages",           axera_io(df2.v48_pages) },
                    { "q_cos",           axera_io(df2.v48_q_cos) },
                    { "q_sin",           axera_io(df2.v48_q_sin) },
                    { "index_cos",       axera_io(df2.v48_index_cos) },
                    { "index_sin",       axera_io(df2.v48_index_sin) },
                    { "cos_block_base",  axera_io(df2.v48_cos_block_base) },
                    { "gdn_state_pool",  axera_io(pool_GST) },
                    { "gdn_q_conv_pool", axera_io(pool_GQ) },
                    { "gdn_k_conv_pool", axera_io(pool_GK) },
                    { "gdn_v_conv_pool", axera_io(pool_GV) },
                    { "ple_state_pool",  axera_io(pool_PST) },
                    { "qsa_cache",       axera_io(CACHE) },
                    { "qsa_index_cache", axera_io(INDEX) },
                    { "qsa_raw_tail",    axera_io(RAW) },
                    { "delta_k_pool",    axera_io(df2.pool_delta_k) },
                    { "delta_u_pool",    axera_io(df2.pool_delta_u) },
                    { "delta_g_pool",    axera_io(df2.pool_delta_g) },
                    { "delta_conv_pool", axera_io(df2.pool_delta_conv) },
                };
                bool ok = true;
                for (AX_U32 i = 0; i < df2.k_verify_4x8.info->nInputSize; ++i) {
                    const std::string n = df2.k_verify_4x8.info->pInputs[i].pName;
                    const size_t exp_b  = (size_t) df2.k_verify_4x8.info->pInputs[i].nSize;
                    AX_ENGINE_IO_BUFFER_T buf{};
                    if      (v48_rt.count(n))        buf = v48_rt.at(n);
                    else if (v8_wmap.count(n))       buf = v8_wmap.at(n);
                    else if (df2.npu_banks.count(n)) buf = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                    else {
                        GGML_LOG_WARN("axera qwen38_flash dflash2: unbound verify_4x8 input %s; disabling verify_4x8\n", n.c_str());
                        ok = false;
                        break;
                    }
                    if ((size_t) buf.nSize != exp_b) {
                        GGML_LOG_WARN("axera qwen38_flash dflash2: verify_4x8 input %s size mismatch (%zu vs %zu); disabling verify_4x8\n",
                                      n.c_str(), (size_t) buf.nSize, exp_b);
                        ok = false;
                        break;
                    }
                    df2.k_verify_4x8.in[i] = buf;
                }
                for (AX_U32 i = 0; ok && i < df2.k_verify_4x8.info->nOutputSize; ++i) {
                    const std::string n = df2.k_verify_4x8.info->pOutputs[i].pName;
                    const size_t exp_b  = (size_t) df2.k_verify_4x8.info->pOutputs[i].nSize;
                    AX_ENGINE_IO_BUFFER_T buf{};
                    if      (n == "argmax_ids_out")    buf = axera_io(df2.v48_argmax_ids);
                    else if (n == "argmax_vals_out")   buf = axera_io(df2.v48_argmax_vals);
                    else if (n == "ctx_raw_out")       buf = axera_io(df2.v48_ctx_raw);
                    else if (n == "h_final_out")       buf = axera_io(df2.v84_h_final);
                    else if (n == "ple_norm_out")      buf = axera_io(df2.v48_ple_norm);
                    else if (n == "qsa_tail_rows_out") buf = axera_io(df2.v48_qsa_tail_rows);
                    else {
                        GGML_LOG_WARN("axera qwen38_flash dflash2: unbound verify_4x8 output %s; disabling verify_4x8\n", n.c_str());
                        ok = false;
                        break;
                    }
                    if ((size_t) buf.nSize != exp_b) {
                        GGML_LOG_WARN("axera qwen38_flash dflash2: verify_4x8 output %s size mismatch (%zu vs %zu); disabling verify_4x8\n",
                                      n.c_str(), (size_t) buf.nSize, exp_b);
                        ok = false;
                        break;
                    }
                    df2.k_verify_4x8.out[i] = buf;
                }
                if (ok) {
                    df2.has_verify_4x8 = true;
                } else {
                    df2.k_verify_4x8.destroy();
                }
            }
        }

        if (df2.has_verify_8x4 || df2.has_verify_4x8) {
            const std::string lm32_path = find_mu_k("GGML_AXERA_Q38F_4X8_DIR", "lm_head32", "q38fn_lm_head32.axmodel");
            if (!lm32_path.empty()) {
                df2.k_lm_head32.load(lm32_path, "q38f_df2_lm_head32");
                for (AX_U32 i = 0; i < df2.k_lm_head32.info->nInputSize; ++i) {
                    const std::string n = df2.k_lm_head32.info->pInputs[i].pName;
                    if      (n == "h_final_in") df2.k_lm_head32.in[i] = axera_io(df2.v84_h_final);
                    else if (v8_wmap.count(n))  df2.k_lm_head32.in[i] = v8_wmap.at(n);
                    else GGML_ABORT("axera qwen38_flash dflash2: unbound lm_head32 input %s\n", n.c_str());
                }
                df2.lmh32_out_slot = 0;
                df2.has_lm_head32  = true;
            }
        }
    }

    if (!df2.commit_started) {
        df2.commit_started = true;
        df2.commit_thr = std::thread([this] {
            std::unique_ptr<axera_pool> commit_pool;
            for (;;) {
                int64_t next_c0 = 0;
                int     accept_row = 0;
                int     batch_n = 0;
                std::array<df2_state::commit_batch_job, 8> batch_jobs{};
                {
                    std::unique_lock<std::mutex> lk(df2.commit_mu);
                    df2.commit_cv.wait(lk, [&] { return df2.commit_stop || df2.commit_busy; });
                    if (df2.commit_stop) {
                        return;
                    }
                    batch_n = df2.commit_batch_n;
                    if (batch_n > 0) {
                        for (int i = 0; i < batch_n; ++i) {
                            batch_jobs[(size_t) i] = df2.commit_batch_jobs[(size_t) i];
                        }
                    } else {
                        next_c0    = df2.commit_job_next_c0;
                        accept_row = df2.commit_job_accept_row;
                    }
                }
                if (batch_n > 1) {
                    if (!commit_pool) {
                        commit_pool = std::make_unique<axera_pool>(std::min(4, std::max(1, axera_host_pool_threads() / 2)));
                    }
                    commit_pool->run(batch_n, [&](int64_t i) {
                        commit_df2_batch_job(batch_jobs[(size_t) i]);
                    });
                } else if (batch_n == 1) {
                    commit_df2_batch_job(batch_jobs[0]);
                } else {
                    commit_df2_cmm(next_c0, accept_row);
                }
                {
                    std::lock_guard<std::mutex> lk(df2.commit_mu);
                    df2.commit_busy    = false;
                    df2.commit_batch_n = 0;
                }
                df2.commit_cv.notify_one();
            }
        });
    }

    df2.ready = true;
    rebind_df2_active_slot();
    reset_df2_state();
    GGML_LOG_INFO("axera qwen38_flash dflash2: ready in %.2f s (npu_banks=%.1f MiB, sel_cpu=%.1f MiB, theta=%.1f, 4x8=%d/%d 8x4=%d/%d lm32=%d)\n",
                  (ggml_time_us() - t0) / 1e6,
                  df2.npu_bank_cmm->size / 1048576.0,
                  df2.sel_buf.size() / 1048576.0,
                  df2.rope_theta,
                  (int) df2.has_draft_4x8, (int) df2.has_verify_4x8,
                  (int) df2.has_draft_8x4, (int) df2.has_verify_8x4, (int) df2.has_lm_head32);
}

bool qwen38_flash::run_df2_verify8(int64_t c0, int n_valid, const uint16_t * x, const int32_t * p4, bool set_pending) {
    GGML_ASSERT(df2.ready && n_valid >= 1 && n_valid <= 8);
    df2.defer_commit_valid = false;
    if (!ensure_slot_pages(c0 + n_valid)) {
        return false;
    }
    sync_pages_cmm();
    uint16_t * tok_dst = (uint16_t *) df2.v8_tok_embd->vir;
    for (int r = 0; r < 8; ++r) {
        if (r < n_valid) {
            int32_t tk = 0;
            memcpy(&tk, x + (size_t) r * XW, sizeof(tk));
            if (tk < 0 || tk >= VOCAB) {
                GGML_LOG_ERROR("axera qwen38_flash dflash2: invalid token id %d at cell %lld\n", tk, (long long) (c0 + r));
                return false;
            }
            hist[(size_t) (c0 + r)] = tk;
            memcpy(tok_dst + (size_t) r * H, embd_bf16 + (size_t) tk * H, (size_t) H * sizeof(uint16_t));
        } else {
            memset(tok_dst + (size_t) r * H, 0, (size_t) H * sizeof(uint16_t));
        }
    }
    record_pos_hist(c0, n_valid, p4);
    uint16_t * ple_dst = (uint16_t *) df2.v8_ple_embd->vir;
    ngram_rows(c0, n_valid, (ggml_bf16_t *) ple_dst);
    if (n_valid < 8) {
        memset(ple_dst + (size_t) n_valid * H, 0, (size_t) (8 - n_valid) * H * sizeof(uint16_t));
    }

    const int32_t nprev_val = df2.pending_nprev;
    const float   sa_val    = ((nprev_val > 0 ? df2.pending_prev_c0 : c0) > 0) ? 1.0f : 0.0f;
    const int32_t cloc[2]   = { (int32_t) (c0 / PG), (int32_t) (c0 % PG) };
    const int32_t cbb       = (int32_t) std::max<int64_t>(c0 / 4 - 1, 0);
    *(int32_t *) df2.v8_nprev_i->vir        = nprev_val;
    *(float *)   df2.v8_state_active_f->vir = sa_val;
    *(int32_t *) df2.v8_verify_rows->vir    = n_valid;
    *(int32_t *) df2.v8_kv_length->vir      = (int32_t) (c0 + n_valid);
    memcpy(df2.v8_cache_location->vir, cloc, sizeof(cloc));
    *(int32_t *) df2.v8_cos_block_base->vir = cbb;

    int32_t * pos_dst = (int32_t *) df2.v8_positions->vir;
    for (int r = 0; r < 8; ++r) {
        pos_dst[r] = (int32_t) (c0 + r);
    }
    auto fill_rope_cell = [&](int64_t cell_idx, uint16_t * dst_c, uint16_t * dst_s) {
        const int32_t p0 = slot_pos_at(cell_idx, 0, p4, c0, n_valid);
        const int32_t p1 = slot_pos_at(cell_idx, 1, p4, c0, n_valid);
        const int32_t p2 = slot_pos_at(cell_idx, 2, p4, c0, n_valid);
        if (p0 == p1 && p0 == p2) {
            const int64_t pc = std::clamp<int64_t>(p0, 0, man.context - 1);
            memcpy(dst_c, cos0 + pc * ROT, ROT * sizeof(uint16_t));
            memcpy(dst_s, sin0 + pc * ROT, ROT * sizeof(uint16_t));
        } else {
            const int32_t pa[3] = { p0, p1, p2 };
            for (int j = 0; j < ROT; ++j) {
                const int64_t pc = std::clamp<int64_t>(pa[j % 3], 0, man.context - 1);
                dst_c[j] = cos0[pc * ROT + j];
                dst_s[j] = sin0[pc * ROT + j];
            }
        }
    };
    uint16_t * qc = (uint16_t *) df2.v8_q_cos->vir;
    uint16_t * qs = (uint16_t *) df2.v8_q_sin->vir;
    for (int r = 0; r < 8; ++r) {
        const int64_t c = c0 + std::min(r, n_valid - 1);
        fill_rope_cell(c, qc + (size_t) r * ROT, qs + (size_t) r * ROT);
    }
    uint16_t * ic = (uint16_t *) df2.v8_index_cos->vir;
    uint16_t * is = (uint16_t *) df2.v8_index_sin->vir;
    for (int r = 0; r < 4; ++r) {
        const int64_t bcell = std::min<int64_t>(((int64_t) cbb + r) * 4, man.context - 1);
        fill_rope_cell(bcell, ic + (size_t) r * ROT, is + (size_t) r * ROT);
    }
    df2.v8_in_arena->flush();

    const int os = df2.out_slot;
    df2.k_verify8.run_with(df2.v8_in[os], df2.v8_out[os], "q38f df2_verify8");
    df2.pending_nprev = 0;
    df2.v8_out_fast_arena->invalidate();

    df2.last_v8_rows = n_valid;
    for (int r = 0; r < n_valid; ++r) {
        df2.last_v8_pos[(size_t) r] = p4 ? p4[(size_t) r * 4] : (int32_t) (c0 + r);
    }
    last_from_head = false;
    last_from_v8   = true;

    if (set_pending) {
        df2.ver_pending_c0 = c0;
        df2.ver_pending_n  = n_valid;
        ver_pos0           = df2.last_v8_pos[0];
        if (n_slots > 1) {
            // Copy per-slot commit outputs to host shadow so concurrent slots never overwrite shared v8 arenas
            df2.v8_commit_arena->invalidate();
            df2.cpu_ctx_raw.resize((size_t) n_valid * H);
            memcpy(df2.cpu_ctx_raw.data(), df2.v8_ctx_raw->vir, (size_t) n_valid * H * sizeof(uint16_t));
            df2.cpu_ple_norm.resize((size_t) n_valid * BR * H);
            memcpy(df2.cpu_ple_norm.data(), df2.v8_ple_norm->vir, (size_t) n_valid * BR * H * sizeof(uint16_t));
            const size_t tail_u16 = (size_t) n_valid * NQ * 4 * 128;
            df2.cpu_qsa_tail_rows.resize(tail_u16);
            memcpy(df2.cpu_qsa_tail_rows.data(), df2.v8_qsa_tail_rows->vir, tail_u16 * sizeof(uint16_t));
            df2.use_cpu_v8_out = true;
        } else {
            df2.use_cpu_v8_out = false;
        }
    } else {
        df2.use_cpu_v8_out = false;
        commit_df2_row(c0 + n_valid, n_valid - 1, c0);
        const size_t old_n = df2.tail_ctx_pos.size();
        df2.tail_ctx_pos.resize(old_n + (size_t) n_valid);
        df2.tail_ctx_raw.resize((old_n + (size_t) n_valid) * H);
        for (int r = 0; r < n_valid; ++r) {
            df2.tail_ctx_pos[old_n + (size_t) r] = df2.last_v8_pos[(size_t) r];
        }
        memcpy(df2.tail_ctx_raw.data() + old_n * H, df2.v8_ctx_raw->vir, (size_t) n_valid * H * sizeof(uint16_t));
        if (df2.tail_ctx_pos.size() >= PG) {
            flush_df2_tail_ctx();
        }
    }
    return true;
}

void qwen38_flash::df2_notify_accept(int n_accepted_total, int32_t next_pos) {
    if (!df2.ready || n_accepted_total <= 0) {
        return;
    }
    const int n_acc = std::min(n_accepted_total, df2.last_v8_rows);
    if (n_acc <= 0) {
        return;
    }
    if (df2.accept_ctx_n > 0) {
        df2_promote_accept_to_tail();
    }
    const uint16_t * ctx_src = df2.use_cpu_v8_out ? df2.cpu_ctx_raw.data() : (const uint16_t *) df2.v8_ctx_raw->vir;
    memcpy(df2.accept_ctx_raw.data(), ctx_src, (size_t) n_acc * H * sizeof(uint16_t));
    for (int i = 0; i < n_acc; ++i) {
        df2.accept_ctx_pos[(size_t) i] = df2.last_v8_pos[(size_t) i];
    }
    df2.accept_ctx_n = n_acc;
    if (df2.ver_pending_c0 >= 0 && n_acc <= df2.ver_pending_n) {
        df2.defer_commit_valid      = true;
        df2.defer_commit_round_c0   = df2.ver_pending_c0;
        df2.defer_commit_next_c0    = df2.ver_pending_c0 + n_acc;
        df2.defer_commit_accept_row = n_acc - 1;
        df2.defer_commit_next_pos   = next_pos;
    }
}

void qwen38_flash::df2_notify_accept_seq(int32_t seq_id, int n_accepted_total, int32_t next_pos) {
    if (n_slots <= 1) {
        df2_notify_accept(n_accepted_total, next_pos);
        return;
    }
    const int prev = active_slot;
    switch_slot(std::clamp<int>(seq_id, 0, n_slots - 1));
    df2_notify_accept(n_accepted_total, next_pos);
    switch_slot(prev);
}

void qwen38_flash::df2_notify_reset(int32_t pos_from) {
    if (!df2.ready) {
        return;
    }
    if (pos_from <= 0) {
        df2.kv_ring.reset();
        df2.accept_ctx_n = 0;
        df2.tail_ctx_pos.clear();
        df2.tail_ctx_raw.clear();
    } else {
        df2_trim_from(pos_from);
    }
}

void qwen38_flash::df2_notify_reset_seq(int32_t seq_id, int32_t pos_from) {
    if (n_slots <= 1) {
        df2_notify_reset(pos_from);
        return;
    }
    const int prev = active_slot;
    switch_slot(std::clamp<int>(seq_id, 0, n_slots - 1));
    df2_notify_reset(pos_from);
    switch_slot(prev);
}

void qwen38_flash::df2_set_prefill_rem_seq(int32_t seq_id, int64_t rem_after) {
    const int64_t v = std::max<int64_t>(0, rem_after);
    if (n_slots <= 1) {
        df2.prefill_rem_after = v;
        return;
    }
    const int sid = std::clamp<int>(seq_id, 0, n_slots - 1);
    if (sid == active_slot) {
        df2.prefill_rem_after = v;
    } else {
        slots[(size_t) sid].df2_prefill_rem_after = v;
    }
}

int qwen38_flash::run_df2_draft_direct(int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min, int32_t * out_ids) {
    if (!df2.active || !inited || !embd_bf16) {
        return -1;
    }
    if (!df2.ready) {
        ensure_df2_ready();
        if (!df2.ready) {
            return -1;
        }
    }
    const int want = std::min(std::max(0, n_max), q38fn_dflash2::DF2_DRAFT_MAX);
    if (want == 0 || !out_ids) {
        return 0;
    }
    df2_trim_from(anchor_pos);
    flush_df2_tail_ctx();

    // Row 0 of noise_embd (rows 1..7 hold permanent mask_token_id embedding)
    const int32_t safe_anchor = (anchor_id >= 0 && anchor_id < VOCAB) ? anchor_id : 0;
    memcpy(df2.noise_embd->vir, embd_bf16 + (size_t) safe_anchor * H, (size_t) H * sizeof(uint16_t));

    // Newly accepted ctx rows (up to 8)
    const int n_ctx = std::min(df2.accept_ctx_n, 8);
    uint16_t * c_dst = (uint16_t *) df2.ctx_raw_in->vir;
    int32_t  * c_sl  = (int32_t *)  df2.ctx_slots->vir;
    int32_t  * c_pos = (int32_t *)  df2.ctx_pos->vir;
    int32_t    ctx_rope_pos[8];
    if (n_ctx > 0) {
        memcpy(c_dst, df2.accept_ctx_raw.data(), (size_t) n_ctx * H * sizeof(uint16_t));
    }
    if (n_ctx < 8) {
        memset(c_dst + (size_t) n_ctx * H, 0, (size_t) (8 - n_ctx) * H * sizeof(uint16_t));
    }
    for (int r = 0; r < 8; ++r) {
        if (r < n_ctx && df2.accept_ctx_pos[(size_t) r] >= 0) {
            const int32_t p  = df2.accept_ctx_pos[(size_t) r];
            const int32_t sl = q38fn_dflash2::dflash2_kv_ring::slot_of(p);
            c_sl[r]         = sl;
            c_pos[r]        = p;
            ctx_rope_pos[r] = p;
            df2.kv_ring.pos[(size_t) sl] = -1;
        } else {
            c_sl[r]         = q38fn_dflash2::DF2_KV_SLOTS;
            c_pos[r]        = -1;
            ctx_rope_pos[r] = 0;
        }
    }

    int32_t * n_pos = (int32_t *) df2.noise_pos->vir;
    for (int r = 0; r < 8; ++r) {
        n_pos[r] = anchor_pos + r;
    }
    memcpy(df2.kv_pos->vir, df2.kv_ring.pos.data(), q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
    *(int32_t *) df2.kv_tiles_active->vir = df2.kv_ring.active_tiles();

    q38fn_dflash2::dflash2_fill_rope_128(ctx_rope_pos, 8, df2.rope_theta,
                                         (uint16_t *) df2.ctx_cos->vir,
                                         (uint16_t *) df2.ctx_sin->vir);
    q38fn_dflash2::dflash2_fill_rope_128(n_pos, 8, df2.rope_theta,
                                         (uint16_t *) df2.noise_cos->vir,
                                         (uint16_t *) df2.noise_sin->vir);
    df2.draft_in_arena->flush(df2.draft_in_arena->vir, df2.draft_in_flush_bytes);

    const bool do_overlap = df2.commit_started &&
        df2.defer_commit_valid &&
        df2.ver_pending_c0 >= 0 &&
        seq && seq->has_pending_verify() &&
        seq->pending_ver_c0() == df2.ver_pending_c0 &&
        df2.defer_commit_round_c0 == df2.ver_pending_c0 &&
        df2.defer_commit_next_c0 == df2.ver_pending_c0 + df2.defer_commit_accept_row + 1 &&
        df2.defer_commit_next_pos == anchor_pos;
    const int64_t ov_next_c0 = df2.defer_commit_next_c0;
    if (do_overlap) {
        df2_start_commit_async(ov_next_c0, df2.defer_commit_accept_row);
    }

    df2.k_draft.run("q38f df2_draft");

    if (do_overlap) {
        df2_wait_commit_async();
        df2.defer_commit_valid      = false;
        df2.skip_cmm_in_verify_keep = true;
        seq->commit_external_prepare(ov_next_c0);
        df2.skip_cmm_in_verify_keep = false;
    }

    for (int r = 0; r < n_ctx; ++r) {
        if (df2.accept_ctx_pos[(size_t) r] >= 0) {
            df2.kv_ring.record(c_sl[r], df2.accept_ctx_pos[(size_t) r]);
        }
    }
    df2.accept_ctx_n = 0;

    df2.draft_out_arena->invalidate();
    axera_timer tsel("q38f df2_selector");
    const int n_drafted = q38fn_dflash2::dflash2_selector_walk(
        safe_anchor, VOCAB, want,
        (const float *) df2.top16_vals->vir,
        (const int32_t *) df2.top16_ids->vir,
        (const float *) df2.sel_hidden->vir,
        df2.pred_codebook,
        df2.succ_codebook,
        out_ids,
        p_min);
    return n_drafted;
}

int qwen38_flash::run_df2_draft_direct_batch(int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                             const int32_t * anchor_pos, const int * n_max, float p_min,
                                             int32_t * out_ids, int * out_got) {
    if (n_reqs <= 0 || !seq_ids || !anchor_ids || !anchor_pos || !n_max || !out_ids || !out_got) {
        return -1;
    }
    if (!df2.active || !inited || !embd_bf16) {
        return -1;
    }
    if (!df2.ready) {
        ensure_df2_ready();
        if (!df2.ready) {
            return -1;
        }
    }
    const bool allow_8x4 = df2.has_draft_8x4 && q38f_8x4_enabled();
    const bool allow_4x8 = df2.has_draft_4x8 && q38f_4x8_enabled();
    if (n_slots <= 1 || (!allow_4x8 && !allow_8x4) || n_reqs < 2) {
        const int prev = active_slot;
        for (int r = 0; r < n_reqs; ++r) {
            if (n_slots > 1) {
                switch_slot(std::clamp<int>(seq_ids[r], 0, n_slots - 1));
            }
            out_got[r] = run_df2_draft_direct(anchor_ids[r], anchor_pos[r], n_max[r], p_min, out_ids + (size_t) r * 7);
        }
        if (n_slots > 1) {
            switch_slot(prev);
        }
        return n_reqs;
    }

    // Check if all active requests qualify for a single-pass Draft_8x4 launch:
    //   - Mode 1 (4x8 + 8x4): NP=5..8 with all n_max <= 3 uses Draft_8x4; NP=2..4 uses Draft_4x8 (n_draft_max=7).
    //   - Mode 2 (8x4 only):  NP=2..8 uses Draft_8x4 (clamped to <= 3).
    int chunk_idx[8];
    int chunk_sid[8];
    int chunk_want[8];
    uint32_t used_mask = 0;
    int S = 0;
    int max_want = 0;
    bool can_batch_8x4 = allow_8x4 && (n_reqs <= 8);
    if (can_batch_8x4) {
        for (int r = 0; r < n_reqs; ++r) {
            const int raw_want = std::min(std::max(0, n_max[r]), q38fn_dflash2::DF2_DRAFT_MAX);
            if (raw_want == 0) {
                continue;
            }
            const int sid = std::clamp<int>(seq_ids[r], 0, n_slots - 1);
            if (used_mask & (1u << sid)) {
                can_batch_8x4 = false;
                break;
            }
            used_mask |= (1u << sid);
            if (raw_want > max_want) {
                max_want = raw_want;
            }
            chunk_idx[S]  = r;
            chunk_sid[S]  = sid;
            chunk_want[S] = std::min(raw_want, 3);
            ++S;
        }
    }
    const bool use_8x4_now = can_batch_8x4 && (S >= 2) && (!allow_4x8 || (S >= 5 && max_want <= 3));
    if (use_8x4_now) {
        for (int r = 0; r < n_reqs; ++r) {
            if (std::min(std::max(0, n_max[r]), q38fn_dflash2::DF2_DRAFT_MAX) == 0) {
                out_got[r] = 0;
            }
        }
        const int prev_active = active_slot;
        int32_t safe_anchors[8] = {};
        int     saved_n_ctx[8]  = {};
        int32_t saved_csl[8][4] = {};
        int32_t saved_pos[8][4] = {};

        int32_t  * sids_dst = (int32_t *)  df2.d8_slot_ids->vir;
        int32_t  * kvt_dst  = (int32_t *)  df2.d8_kv_tiles_active->vir;
        uint16_t * n_dst    = (uint16_t *) df2.d8_noise_embd->vir;
        uint16_t * c_dst    = (uint16_t *) df2.d8_ctx_raw->vir;
        int32_t  * c_sl_dst = (int32_t *)  df2.d8_ctx_slots->vir;
        int32_t  * c_p_dst  = (int32_t *)  df2.d8_ctx_pos->vir;
        int32_t  * n_p_dst  = (int32_t *)  df2.d8_noise_pos->vir;
        int32_t  * kvp_dst  = (int32_t *)  df2.d8_kv_pos->vir;
        uint16_t * ccos_dst = (uint16_t *) df2.d8_ctx_cos->vir;
        uint16_t * csin_dst = (uint16_t *) df2.d8_ctx_sin->vir;
        uint16_t * ncos_dst = (uint16_t *) df2.d8_noise_cos->vir;
        uint16_t * nsin_dst = (uint16_t *) df2.d8_noise_sin->vir;

        for (int s = 0; s < S; ++s) {
            const int r   = chunk_idx[s];
            const int sid = chunk_sid[s];
            const int32_t apos = anchor_pos[r];
            switch_slot(sid);
            df2_trim_from(apos);
            // Seamless Verify8 / Verify4x8 (accept <= 8) -> Draft_8x4 (accept <= 4) transition!
            if (df2.accept_ctx_n > 4) {
                df2_promote_accept_to_tail();
            }
            flush_df2_tail_ctx();

            sids_dst[s] = sid;
            const int32_t safe_anchor = (anchor_ids[r] >= 0 && anchor_ids[r] < VOCAB) ? anchor_ids[r] : 0;
            safe_anchors[s] = safe_anchor;
            memcpy(n_dst + (size_t) s * 4 * H, embd_bf16 + (size_t) safe_anchor * H, (size_t) H * sizeof(uint16_t));

            const int n_ctx = std::min(df2.accept_ctx_n, 4);
            saved_n_ctx[s] = n_ctx;
            uint16_t * cs_raw = c_dst + (size_t) s * 4 * H;
            int32_t  * cs_sl  = c_sl_dst + (size_t) s * 4;
            int32_t  * cs_pos = c_p_dst  + (size_t) s * 4;
            int32_t    ctx_rope_pos[4];
            if (n_ctx > 0) {
                memcpy(cs_raw, df2.accept_ctx_raw.data(), (size_t) n_ctx * H * sizeof(uint16_t));
            }
            if (n_ctx < 4) {
                memset(cs_raw + (size_t) n_ctx * H, 0, (size_t) (4 - n_ctx) * H * sizeof(uint16_t));
            }
            for (int k = 0; k < 4; ++k) {
                if (k < n_ctx && df2.accept_ctx_pos[(size_t) k] >= 0) {
                    const int32_t p  = df2.accept_ctx_pos[(size_t) k];
                    const int32_t sl = q38fn_dflash2::dflash2_kv_ring::slot_of(p);
                    cs_sl[k]         = sl;
                    saved_csl[s][k]  = sl;
                    saved_pos[s][k]  = p;
                    cs_pos[k]        = p;
                    ctx_rope_pos[k]  = p;
                    df2.kv_ring.pos[(size_t) sl] = -1;
                } else {
                    cs_sl[k]         = q38fn_dflash2::DF2_KV_SLOTS;
                    saved_csl[s][k]  = q38fn_dflash2::DF2_KV_SLOTS;
                    saved_pos[s][k]  = -1;
                    cs_pos[k]        = -1;
                    ctx_rope_pos[k]  = 0;
                }
            }

            int32_t * ns_pos = n_p_dst + (size_t) s * 4;
            for (int k = 0; k < 4; ++k) {
                ns_pos[k] = apos + k;
            }
            memcpy(kvp_dst + (size_t) s * q38fn_dflash2::DF2_KV_SLOTS,
                   df2.kv_ring.pos.data(),
                   q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
            kvt_dst[s] = df2.kv_ring.active_tiles();

            q38fn_dflash2::dflash2_fill_rope_128(ctx_rope_pos, 4, df2.rope_theta,
                                                 ccos_dst + (size_t) s * 4 * 128,
                                                 csin_dst + (size_t) s * 4 * 128);
            q38fn_dflash2::dflash2_fill_rope_128(ns_pos, 4, df2.rope_theta,
                                                 ncos_dst + (size_t) s * 4 * 128,
                                                 nsin_dst + (size_t) s * 4 * 128);
        }
        for (int s = S; s < 8; ++s) {
            sids_dst[s] = chunk_sid[0];
            kvt_dst[s]  = 0;
            for (int k = 0; k < 4; ++k) {
                c_sl_dst[s * 4 + k] = q38fn_dflash2::DF2_KV_SLOTS;
                c_p_dst[s * 4 + k]  = -1;
                n_p_dst[s * 4 + k]  = k;
            }
        }
        *(int32_t *) df2.d8_active_slots->vir = S;
        df2.d8_in_arena->flush();

        // Overlap per-slot PLE_state + QSA raw_tail CMM commits behind k_draft_8x4 (~3-4 ms NPU launch)
        df2_state::commit_batch_job ov_jobs[8];
        bool    ov_done[8]    = {};
        int64_t ov_next_c0[8] = {};
        int     n_ov          = 0;
        if (df2.commit_started) {
            for (int s = 0; s < S; ++s) {
                const int r   = chunk_idx[s];
                const int sid = chunk_sid[s];
                const bool is_act = (sid == active_slot);
                const bool    def_ok    = is_act ? df2.defer_commit_valid      : slots[(size_t) sid].df2_defer_commit_valid;
                const int64_t def_rc0   = is_act ? df2.defer_commit_round_c0   : slots[(size_t) sid].df2_defer_commit_round_c0;
                const int64_t def_nc0   = is_act ? df2.defer_commit_next_c0    : slots[(size_t) sid].df2_defer_commit_next_c0;
                const int     def_arow  = is_act ? df2.defer_commit_accept_row : slots[(size_t) sid].df2_defer_commit_accept_row;
                const int32_t def_npos  = is_act ? df2.defer_commit_next_pos   : slots[(size_t) sid].df2_defer_commit_next_pos;
                const int64_t vp_c0     = is_act ? df2.ver_pending_c0          : slots[(size_t) sid].df2_ver_pending_c0;
                const seqstate * sl_seq = is_act ? seq.get()                   : slots[(size_t) sid].seq.get();
                if (!def_ok || vp_c0 < 0 || !sl_seq || !sl_seq->has_pending_verify() ||
                    sl_seq->pending_ver_c0() != vp_c0 || def_rc0 != vp_c0 ||
                    def_nc0 != vp_c0 + def_arow + 1 || def_npos != anchor_pos[r]) {
                    continue;
                }
                const auto & pps = is_act ? cur_phys_pages : slots[(size_t) sid].phys_pages;
                const int64_t dst_page = def_nc0 / PG;
                const int32_t pp = (dst_page >= 0 && dst_page < QPAGES && dst_page < (int64_t) pps.size())
                    ? pps[(size_t) dst_page] : -1;
                const bool ucpu = is_act ? df2.use_cpu_v8_out : slots[(size_t) sid].df2_use_cpu_v8_out;
                auto & j = ov_jobs[n_ov++];
                j.next_c0      = def_nc0;
                j.accept_row   = def_arow;
                j.phys_page    = pp;
                j.ple_state    = is_act ? &PST : &slots[(size_t) sid].pst;
                j.commit_arena = ucpu ? nullptr : &df2.v8_commit_arena;
                j.ple_src      = ucpu
                    ? (is_act ? df2.cpu_ple_norm.data() : slots[(size_t) sid].df2_cpu_ple_norm.data())
                    : (const uint16_t *) df2.v8_ple_norm->vir;
                j.tail_src     = ucpu
                    ? (const uint8_t *) (is_act ? df2.cpu_qsa_tail_rows.data() : slots[(size_t) sid].df2_cpu_qsa_tail_rows.data())
                    : (const uint8_t *) df2.v8_qsa_tail_rows->vir;
                ov_done[s]    = true;
                ov_next_c0[s] = def_nc0;
            }
        }
        if (n_ov > 0) {
            df2_start_commit_batch_async(ov_jobs, n_ov);
        }

        df2.k_draft_8x4.run("q38f df2_draft_8x4");

        if (n_ov > 0) {
            df2_wait_commit_async();
        }

        for (int s = 0; s < S; ++s) {
            switch_slot(chunk_sid[s]);
            if (ov_done[s]) {
                df2.defer_commit_valid      = false;
                df2.skip_cmm_in_verify_keep = true;
                seq->commit_external_prepare(ov_next_c0[s]);
                df2.skip_cmm_in_verify_keep = false;
            }
            for (int k = 0; k < saved_n_ctx[s]; ++k) {
                if (saved_pos[s][k] >= 0) {
                    df2.kv_ring.record(saved_csl[s][k], saved_pos[s][k]);
                }
            }
            df2.accept_ctx_n = 0;
        }
        switch_slot(prev_active);

        df2.d8_out_arena->invalidate();
        {
            axera_timer tsel("q38f df2_selector_8x4");
            const float   * vals_base = (const float *)   df2.d8_top16_vals->vir;
            const int32_t * ids_base  = (const int32_t *) df2.d8_top16_ids->vir;
            const float   * sel_base  = (const float *)   df2.d8_sel_hidden->vir;
            axera_host_pool().run(S, [&](int64_t s) {
                const int r = chunk_idx[s];
                out_got[r] = q38fn_dflash2::dflash2_selector_walk(
                    safe_anchors[s], VOCAB, chunk_want[s],
                    vals_base + (size_t) s * 3 * 16,
                    ids_base  + (size_t) s * 3 * 16,
                    sel_base  + (size_t) s * 3 * 256,
                    df2.pred_codebook,
                    df2.succ_codebook,
                    out_ids + (size_t) r * 7,
                    p_min);
            });
        }
        return n_reqs;
    }

    if (!allow_4x8) {
        const int prev = active_slot;
        for (int r = 0; r < n_reqs; ++r) {
            switch_slot(std::clamp<int>(seq_ids[r], 0, n_slots - 1));
            out_got[r] = run_df2_draft_direct(anchor_ids[r], anchor_pos[r], n_max[r], p_min, out_ids + (size_t) r * 7);
        }
        switch_slot(prev);
        return n_reqs;
    }

    // Batched S=2..4 path using q38fn_dflash2_draft_4x8 (n_draft_max=7, native up to 8 ctx_raw rows)
    const int prev_active = active_slot;
    for (int i = 0; i < n_reqs; ) {
        int c4_idx[4];
        int c4_sid[4];
        int c4_want[4];
        uint32_t mask4 = 0;
        int S4 = 0;
        while (i < n_reqs && S4 < 4) {
            const int want = std::min(std::max(0, n_max[i]), q38fn_dflash2::DF2_DRAFT_MAX);
            if (want == 0) {
                out_got[i] = 0;
                ++i;
                continue;
            }
            const int sid = std::clamp<int>(seq_ids[i], 0, n_slots - 1);
            if (mask4 & (1u << sid)) {
                break;
            }
            mask4 |= (1u << sid);
            c4_idx[S4]  = i;
            c4_sid[S4]  = sid;
            c4_want[S4] = want;
            ++S4;
            ++i;
        }
        if (S4 == 0) {
            continue;
        }
        if (S4 == 1) {
            const int r = c4_idx[0];
            switch_slot(c4_sid[0]);
            out_got[r] = run_df2_draft_direct(anchor_ids[r], anchor_pos[r], c4_want[0], p_min, out_ids + (size_t) r * 7);
            continue;
        }

        int32_t safe_anchors[4] = {};
        int     saved_n_ctx[4]  = {};
        int32_t saved_csl[4][8] = {};
        int32_t saved_pos[4][8] = {};

        int32_t  * sids_dst = (int32_t *)  df2.d48_slot_ids->vir;
        int32_t  * kvt_dst  = (int32_t *)  df2.d48_kv_tiles_active->vir;
        uint16_t * n_dst    = (uint16_t *) df2.d48_noise_embd->vir;
        uint16_t * c_dst    = (uint16_t *) df2.d48_ctx_raw->vir;
        int32_t  * c_sl_dst = (int32_t *)  df2.d48_ctx_slots->vir;
        int32_t  * c_p_dst  = (int32_t *)  df2.d48_ctx_pos->vir;
        int32_t  * n_p_dst  = (int32_t *)  df2.d48_noise_pos->vir;
        int32_t  * kvp_dst  = (int32_t *)  df2.d48_kv_pos->vir;
        uint16_t * ccos_dst = (uint16_t *) df2.d48_ctx_cos->vir;
        uint16_t * csin_dst = (uint16_t *) df2.d48_ctx_sin->vir;
        uint16_t * ncos_dst = (uint16_t *) df2.d48_noise_cos->vir;
        uint16_t * nsin_dst = (uint16_t *) df2.d48_noise_sin->vir;

        for (int s = 0; s < S4; ++s) {
            const int r   = c4_idx[s];
            const int sid = c4_sid[s];
            const int32_t apos = anchor_pos[r];
            switch_slot(sid);
            df2_trim_from(apos);
            flush_df2_tail_ctx();

            sids_dst[s] = sid;
            const int32_t safe_anchor = (anchor_ids[r] >= 0 && anchor_ids[r] < VOCAB) ? anchor_ids[r] : 0;
            safe_anchors[s] = safe_anchor;
            // Only overwrite row 0 of noise_embd[s]; rows 1..7 hold permanent mask_token_id embedding
            memcpy(n_dst + (size_t) s * 8 * H, embd_bf16 + (size_t) safe_anchor * H, (size_t) H * sizeof(uint16_t));

            const int n_ctx = std::min(df2.accept_ctx_n, 8);
            saved_n_ctx[s] = n_ctx;
            uint16_t * cs_raw = c_dst + (size_t) s * 8 * H;
            int32_t  * cs_sl  = c_sl_dst + (size_t) s * 8;
            int32_t  * cs_pos = c_p_dst  + (size_t) s * 8;
            int32_t    ctx_rope_pos[8];
            if (n_ctx > 0) {
                memcpy(cs_raw, df2.accept_ctx_raw.data(), (size_t) n_ctx * H * sizeof(uint16_t));
            }
            if (n_ctx < 8) {
                memset(cs_raw + (size_t) n_ctx * H, 0, (size_t) (8 - n_ctx) * H * sizeof(uint16_t));
            }
            for (int k = 0; k < 8; ++k) {
                if (k < n_ctx && df2.accept_ctx_pos[(size_t) k] >= 0) {
                    const int32_t p  = df2.accept_ctx_pos[(size_t) k];
                    const int32_t sl = q38fn_dflash2::dflash2_kv_ring::slot_of(p);
                    cs_sl[k]         = sl;
                    saved_csl[s][k]  = sl;
                    saved_pos[s][k]  = p;
                    cs_pos[k]        = p;
                    ctx_rope_pos[k]  = p;
                    df2.kv_ring.pos[(size_t) sl] = -1;
                } else {
                    cs_sl[k]         = q38fn_dflash2::DF2_KV_SLOTS;
                    saved_csl[s][k]  = q38fn_dflash2::DF2_KV_SLOTS;
                    saved_pos[s][k]  = -1;
                    cs_pos[k]        = -1;
                    ctx_rope_pos[k]  = 0;
                }
            }

            int32_t * ns_pos = n_p_dst + (size_t) s * 8;
            for (int k = 0; k < 8; ++k) {
                ns_pos[k] = apos + k;
            }
            memcpy(kvp_dst + (size_t) s * q38fn_dflash2::DF2_KV_SLOTS,
                   df2.kv_ring.pos.data(),
                   q38fn_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
            kvt_dst[s] = df2.kv_ring.active_tiles();

            q38fn_dflash2::dflash2_fill_rope_128(ctx_rope_pos, 8, df2.rope_theta,
                                                 ccos_dst + (size_t) s * 8 * 128,
                                                 csin_dst + (size_t) s * 8 * 128);
            q38fn_dflash2::dflash2_fill_rope_128(ns_pos, 8, df2.rope_theta,
                                                 ncos_dst + (size_t) s * 8 * 128,
                                                 nsin_dst + (size_t) s * 8 * 128);
        }
        for (int s = S4; s < 4; ++s) {
            sids_dst[s] = c4_sid[0];
            kvt_dst[s]  = 0;
            for (int k = 0; k < 8; ++k) {
                c_sl_dst[s * 8 + k] = q38fn_dflash2::DF2_KV_SLOTS;
                c_p_dst[s * 8 + k]  = -1;
                n_p_dst[s * 8 + k]  = k;
            }
        }
        *(int32_t *) df2.d48_active_slots->vir = S4;
        df2.d48_in_arena->flush();

        // Overlap per-slot PLE_state + QSA raw_tail CMM commits behind k_draft_4x8
        df2_state::commit_batch_job ov_jobs[4];
        bool    ov_done[4]    = {};
        int64_t ov_next_c0[4] = {};
        int     n_ov          = 0;
        if (df2.commit_started) {
            for (int s = 0; s < S4; ++s) {
                const int r   = c4_idx[s];
                const int sid = c4_sid[s];
                const bool is_act = (sid == active_slot);
                const bool    def_ok    = is_act ? df2.defer_commit_valid      : slots[(size_t) sid].df2_defer_commit_valid;
                const int64_t def_rc0   = is_act ? df2.defer_commit_round_c0   : slots[(size_t) sid].df2_defer_commit_round_c0;
                const int64_t def_nc0   = is_act ? df2.defer_commit_next_c0    : slots[(size_t) sid].df2_defer_commit_next_c0;
                const int     def_arow  = is_act ? df2.defer_commit_accept_row : slots[(size_t) sid].df2_defer_commit_accept_row;
                const int32_t def_npos  = is_act ? df2.defer_commit_next_pos   : slots[(size_t) sid].df2_defer_commit_next_pos;
                const int64_t vp_c0     = is_act ? df2.ver_pending_c0          : slots[(size_t) sid].df2_ver_pending_c0;
                const seqstate * sl_seq = is_act ? seq.get()                   : slots[(size_t) sid].seq.get();
                if (!def_ok || vp_c0 < 0 || !sl_seq || !sl_seq->has_pending_verify() ||
                    sl_seq->pending_ver_c0() != vp_c0 || def_rc0 != vp_c0 ||
                    def_nc0 != vp_c0 + def_arow + 1 || def_npos != anchor_pos[r]) {
                    continue;
                }
                const auto & pps = is_act ? cur_phys_pages : slots[(size_t) sid].phys_pages;
                const int64_t dst_page = def_nc0 / PG;
                const int32_t pp = (dst_page >= 0 && dst_page < QPAGES && dst_page < (int64_t) pps.size())
                    ? pps[(size_t) dst_page] : -1;
                const bool ucpu = is_act ? df2.use_cpu_v8_out : slots[(size_t) sid].df2_use_cpu_v8_out;
                auto & j = ov_jobs[n_ov++];
                j.next_c0      = def_nc0;
                j.accept_row   = def_arow;
                j.phys_page    = pp;
                j.ple_state    = is_act ? &PST : &slots[(size_t) sid].pst;
                j.commit_arena = ucpu ? nullptr : &df2.v8_commit_arena;
                j.ple_src      = ucpu
                    ? (is_act ? df2.cpu_ple_norm.data() : slots[(size_t) sid].df2_cpu_ple_norm.data())
                    : (const uint16_t *) df2.v8_ple_norm->vir;
                j.tail_src     = ucpu
                    ? (const uint8_t *) (is_act ? df2.cpu_qsa_tail_rows.data() : slots[(size_t) sid].df2_cpu_qsa_tail_rows.data())
                    : (const uint8_t *) df2.v8_qsa_tail_rows->vir;
                ov_done[s]    = true;
                ov_next_c0[s] = def_nc0;
            }
        }
        if (n_ov > 0) {
            df2_start_commit_batch_async(ov_jobs, n_ov);
        }

        df2.k_draft_4x8.run("q38f df2_draft_4x8");

        if (n_ov > 0) {
            df2_wait_commit_async();
        }

        for (int s = 0; s < S4; ++s) {
            switch_slot(c4_sid[s]);
            if (ov_done[s]) {
                df2.defer_commit_valid      = false;
                df2.skip_cmm_in_verify_keep = true;
                seq->commit_external_prepare(ov_next_c0[s]);
                df2.skip_cmm_in_verify_keep = false;
            }
            for (int k = 0; k < saved_n_ctx[s]; ++k) {
                if (saved_pos[s][k] >= 0) {
                    df2.kv_ring.record(saved_csl[s][k], saved_pos[s][k]);
                }
            }
            df2.accept_ctx_n = 0;
        }

        df2.d48_out_arena->invalidate();
        {
            axera_timer tsel("q38f df2_selector_4x8");
            const float   * vals_base = (const float *)   df2.d48_top16_vals->vir;
            const int32_t * ids_base  = (const int32_t *) df2.d48_top16_ids->vir;
            const float   * sel_base  = (const float *)   df2.d48_sel_hidden->vir;
            axera_host_pool().run(S4, [&](int64_t s) {
                const int r = c4_idx[s];
                out_got[r] = q38fn_dflash2::dflash2_selector_walk(
                    safe_anchors[s], VOCAB, c4_want[s],
                    vals_base + (size_t) s * 7 * 16,
                    ids_base  + (size_t) s * 7 * 16,
                    sel_base  + (size_t) s * 7 * 256,
                    df2.pred_codebook,
                    df2.succ_codebook,
                    out_ids + (size_t) r * 7,
                    p_min);
            });
        }
    }
    switch_slot(prev_active);
    return n_reqs;
}

ggml_status qwen38_flash::run_batch8_decode_chunk(const slot_run * chunk, int B, const int32_t * row_toks,
                                                  const int32_t * p4, bool mr, ggml_tensor * logits,
                                                  const int * graph_to_out, multi_argmax_sink * sink) {
    GGML_ASSERT(b8.ready && B >= 2 && B <= 8);
    axera_timer tb("q38f dec_batch8_chunk");

    uint16_t * tok_base = (uint16_t *) b8.tok_embd->vir;
    uint16_t * ple_base = (uint16_t *) b8.ple_embd->vir;
    int32_t  * sids_dst = (int32_t *)  b8.slot_ids->vir;
    float    * sa_dst   = (float *)    b8.state_active_f->vir;
    int32_t  * pos_dst  = (int32_t *)  b8.positions->vir;
    int32_t  * kvl_dst  = (int32_t *)  b8.kv_lengths->vir;
    int32_t  * cloc_dst = (int32_t *)  b8.cache_locations->vir;
    int32_t  * pg_dst   = (int32_t *)  b8.pages->vir;
    uint16_t * qc_dst   = (uint16_t *) b8.q_cos->vir;
    uint16_t * qs_dst   = (uint16_t *) b8.q_sin->vir;
    uint16_t * ic_dst   = (uint16_t *) b8.index_cos->vir;
    uint16_t * is_dst   = (uint16_t *) b8.index_sin->vir;

    struct ple_head_task {
        int64_t       row;
        ggml_bf16_t * dst;
    };
    const int n_heads = (int) ng.offsets.size();
    std::vector<ple_head_task> ple_tasks;
    ple_tasks.reserve((size_t) B * (size_t) n_heads);

    int64_t slot_c0[8] = {};
    for (int b = 0; b < B; ++b) {
        const slot_run & rn = chunk[b];
        GGML_ASSERT(rn.len == 1);
        const int sid = rn.slot;
        const int32_t tk = row_toks[rn.r0];
        const int32_t * rp4 = p4 + (size_t) rn.r0 * 4;
        if (tk < 0 || tk >= VOCAB) {
            GGML_LOG_ERROR("axera qwen38_flash batch8: invalid token id %d (slot=%d)\n", tk, sid);
            return GGML_STATUS_FAILED;
        }

        switch_slot(sid);
        const int64_t cur_cell = seq->cell();
        int64_t last_max_pos = -1;
        if (cur_cell > 0 && pos_hist.size() >= (size_t) cur_cell * 4) {
            const size_t base = (size_t) (cur_cell - 1) * 4;
            last_max_pos = std::max({ (int64_t) pos_hist[base], (int64_t) pos_hist[base + 1], (int64_t) pos_hist[base + 2] });
        }
        const bool slot_mr = mr && (last_was_mrope || (cur_cell > 0 && last_max_pos >= 0 && last_max_pos != cur_cell - 1));
        const auto route = qwen4exp_mtp::resolve_batch_route(
            slot_mr, false, false, (int64_t) rp4[0], cur_cell, last_max_pos,
            seq->has_pending_verify(), seq->pending_ver_c0(), ver_pos0, seq->pending_ver_T());
        if (route.invalid || route.c0 <= 0 || route.c0 + 1 > seq_context) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        const int64_t c0 = route.c0;
        slot_c0[b] = c0;

        // Commit any pending verify + materialize any buffered GDN deltas before Batch8 mutates pools in-place
        seq->commit_external_prepare(c0);
        flush_df2_gdn_deltas();
        if (seq->cell() != c0) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (!ensure_slot_pages(c0 + 1)) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (df2.ready) {
            df2_trim_from(rp4[0]);
            df2_promote_accept_to_tail();
        }
        last_was_mrope = route.mrope;
        hist[(size_t) c0] = tk;
        record_pos_hist(c0, 1, rp4);

        memcpy(tok_base + (size_t) b * H, embd_bf16 + (size_t) tk * H, (size_t) H * sizeof(uint16_t));
        // Enqueue all 16 n-gram heads for parallel batched lookup across all B slots
        int64_t ctx[8];
        ctx[0] = tk;
        bool cut = false;
        for (int s = 1; s < ng.size; ++s) {
            const int64_t src = c0 - s;
            const int64_t pt  = (src < 0 || cut) ? ng.eos : hist[(size_t) src];
            if (src < 0 || pt == ng.eos) {
                cut = true;
            }
            ctx[s] = cut ? ng.eos : pt;
        }
        ggml_bf16_t * ple_row_dst = (ggml_bf16_t *) (ple_base + (size_t) b * H);
        for (int nn = 2; nn <= ng.size; ++nn) {
            uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) ng.mult[0];
            for (int j = 1; j < nn; ++j) {
                mixed ^= (uint64_t) ctx[j] * (uint64_t) ng.mult[j];
            }
            for (int h = 0; h < ng.heads_per; ++h) {
                const int hi = (nn - 2) * ng.heads_per + h;
                const int64_t row = ng.offsets[hi] + (int64_t) (mixed % (uint64_t) ng.sizes[hi]);
                ple_tasks.push_back({ row, ple_row_dst + (size_t) hi * ple_row });
            }
        }

        sids_dst[b]         = sid;
        sa_dst[b]           = 1.0f;
        pos_dst[b]          = (int32_t) c0;
        kvl_dst[b]          = (int32_t) (c0 + 1);
        cloc_dst[b * 2 + 0] = (int32_t) (c0 / PG);
        cloc_dst[b * 2 + 1] = (int32_t) (c0 % PG);

        if (b8.lane_sid[(size_t) b] != sid || b8.lane_pages_ver[(size_t) b] != cur_pages_ver) {
            int32_t * pgb = pg_dst + (size_t) b * QPAGES;
            const int n_pp = (int) cur_phys_pages.size();
            const int32_t fb = n_pp > 0 ? cur_phys_pages.back() : 0;
            for (int p = 0; p < QPAGES; ++p) {
                pgb[p] = (p < n_pp) ? cur_phys_pages[(size_t) p] : fb;
            }
            b8.lane_sid[(size_t) b]       = sid;
            b8.lane_pages_ver[(size_t) b] = cur_pages_ver;
        }

        auto fill_rope = [&](int64_t cell_idx, uint16_t * dc, uint16_t * ds) {
            const int32_t p0 = slot_pos_at(cell_idx, 0, rp4, c0, 1);
            const int32_t p1 = slot_pos_at(cell_idx, 1, rp4, c0, 1);
            const int32_t p2 = slot_pos_at(cell_idx, 2, rp4, c0, 1);
            if (p0 == p1 && p0 == p2) {
                const int64_t pc = std::clamp<int64_t>(p0, 0, man.context - 1);
                memcpy(dc, cos0 + pc * ROT, ROT * sizeof(uint16_t));
                memcpy(ds, sin0 + pc * ROT, ROT * sizeof(uint16_t));
            } else {
                const int32_t pa[3] = { p0, p1, p2 };
                for (int j = 0; j < ROT; ++j) {
                    const int64_t pc = std::clamp<int64_t>(pa[j % 3], 0, man.context - 1);
                    dc[j] = cos0[pc * ROT + j];
                    ds[j] = sin0[pc * ROT + j];
                }
            }
        };
        fill_rope(c0, qc_dst + (size_t) b * ROT, qs_dst + (size_t) b * ROT);
        fill_rope((c0 / 4) * 4, ic_dst + (size_t) b * ROT, is_dst + (size_t) b * ROT);
    }

    if (!ple_tasks.empty()) {
        axera_timer tm("host n-gram batch8");
        axera_host_pool().run((int64_t) ple_tasks.size(), [&](int64_t i) {
            ngram_row_one(ple_tasks[(size_t) i].row, ple_tasks[(size_t) i].dst, true);
        });
    }

    for (int b = B; b < 8; ++b) {
        const int sid0 = chunk[0].slot;
        sids_dst[b]         = sid0;
        sa_dst[b]           = 0.0f;
        pos_dst[b]          = 0;
        kvl_dst[b]          = 1;
        cloc_dst[b * 2 + 0] = 0;
        cloc_dst[b * 2 + 1] = 0;
        if (b8.lane_sid[(size_t) b] != sid0 || b8.lane_pages_ver[(size_t) b] != b8.lane_pages_ver[0]) {
            memcpy(pg_dst + (size_t) b * QPAGES, pg_dst, (size_t) QPAGES * sizeof(int32_t));
            b8.lane_sid[(size_t) b]       = sid0;
            b8.lane_pages_ver[(size_t) b] = b8.lane_pages_ver[0];
        }
        memset(tok_base + (size_t) b * H, 0, (size_t) H * sizeof(uint16_t));
        memset(ple_base + (size_t) b * H, 0, (size_t) H * sizeof(uint16_t));
    }
    *(int32_t *) b8.active_slots->vir = B;
    b8.in_arena->flush();

    b8.k_batch8.run("q38f dec_batch8");
    b8.out_arena->invalidate();

    // Advance seqstate for each active slot (including page-boundary restart snapshot if c0 % PG == 0!)
    for (int b = 0; b < B; ++b) {
        const slot_run & rn = chunk[b];
        switch_slot(rn.slot);
        seq->commit_external_done(slot_c0[b], 1, xb_buf.data() + (size_t) rn.r0 * XW, p4 + (size_t) rn.r0 * 4, false);
    }

    if (graph_to_out && logits) {
        int src_rows[8];
        int dst_rows[8];
        int pub_n = 0;
        for (int b = 0; b < B; ++b) {
            const int dr = graph_to_out[chunk[b].r0];
            if (dr >= 0) {
                src_rows[pub_n] = b;
                dst_rows[pub_n] = dr;
                ++pub_n;
            }
        }
        if (pub_n > 0) {
            bool done_argmax = false;
            if (sink && sink->active && sink->all_ok && use_npu_argmax) {
                const int32_t * raw_ids  = (const int32_t *) b8.argmax_ids->vir;
                const float   * raw_vals = (const float *)   b8.argmax_vals->vir;
                int32_t pids[8];
                float   pvals[8];
                bool ok_ids = true;
                for (int i = 0; i < pub_n; ++i) {
                    const int sr = src_rows[i];
                    if (raw_ids[sr] < 0 || raw_ids[sr] >= VOCAB) {
                        ok_ids = false;
                        break;
                    }
                    pids[i]  = raw_ids[sr];
                    pvals[i] = raw_vals[sr];
                }
                if (ok_ids && argmax_can_publish(pids, pub_n)) {
                    for (int i = 0; i < pub_n; ++i) {
                        const int dr = dst_rows[i];
                        sink->pids[(size_t) dr]  = pids[i];
                        sink->pvals[(size_t) dr] = pvals[i];
                        sink->filled += 1;
                        float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                        d[pids[i]] = pvals[i];
                    }
                    done_argmax = true;
                } else {
                    sink->all_ok = false;
                }
            }
            if (!done_argmax) {
                if (!b8.has_head8) {
                    GGML_LOG_ERROR("axera qwen38_flash batch8: non-greedy logits requested without q38fn_lm_head8.axmodel\n");
                    return GGML_STATUS_FAILED;
                }
                if (!b8.logits_buf) {
                    const size_t need = 8ULL * VOCAB * sizeof(float);
                    b8.logits_buf = try_alloc_cmm_with_ple_fallback(need, "b8.logits_buf", false);
                    if (!b8.logits_buf) {
                        GGML_LOG_ERROR("axera qwen38_flash batch8: failed to allocate %.1f MiB CMM for logits_buf\n",
                                       need / 1048576.0);
                        return GGML_STATUS_FAILED;
                    }
                    b8.k_lm_head8.out[0] = axera_io(b8.logits_buf, need);
                }
                b8.k_lm_head8.run("q38f b8_lm_head8");
                publish_many(b8.logits_buf, src_rows, dst_rows, pub_n, logits);
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status qwen38_flash::run_df2_verify_8x4_chunk(const slot_run * chunk, int S, const int32_t * row_toks,
                                                   const int32_t * p4, bool mr, ggml_tensor * logits,
                                                   const int * graph_to_out, multi_argmax_sink * sink) {
    GGML_ASSERT(df2.ready && df2.has_verify_8x4 && S >= 2 && S <= 8);
    axera_timer tv("q38f df2_verify_8x4_chunk");

    uint16_t * tok_base  = (uint16_t *) df2.v84_tok_embd->vir;
    uint16_t * ple_base  = (uint16_t *) df2.v84_ple_embd->vir;
    int32_t  * sids_dst  = (int32_t *)  df2.v84_slot_ids->vir;
    int32_t  * nprev_dst = (int32_t *)  df2.v84_nprev_i->vir;
    float    * sa_dst    = (float *)    df2.v84_state_active_f->vir;
    int32_t  * vr_dst    = (int32_t *)  df2.v84_verify_rows->vir;
    int32_t  * pdel_dst  = (int32_t *)  df2.v84_prev_delta_idx->vir;
    int32_t  * odel_dst  = (int32_t *)  df2.v84_out_delta_idx->vir;
    int32_t  * pos_dst   = (int32_t *)  df2.v84_positions->vir;
    int32_t  * kvl_dst   = (int32_t *)  df2.v84_kv_lengths->vir;
    int32_t  * cloc_dst  = (int32_t *)  df2.v84_cache_locations->vir;
    int32_t  * pg_dst    = (int32_t *)  df2.v84_pages->vir;
    uint16_t * qc_dst    = (uint16_t *) df2.v84_q_cos->vir;
    uint16_t * qs_dst    = (uint16_t *) df2.v84_q_sin->vir;
    uint16_t * ic_dst    = (uint16_t *) df2.v84_index_cos->vir;
    uint16_t * is_dst    = (uint16_t *) df2.v84_index_sin->vir;
    int32_t  * cbb_dst   = (int32_t *)  df2.v84_cos_block_base->vir;

    struct ple_head_task {
        int64_t       row;
        ggml_bf16_t * dst;
    };
    const int n_heads = (int) ng.offsets.size();
    std::vector<ple_head_task> ple_tasks;
    ple_tasks.reserve((size_t) S * 4 * (size_t) n_heads);

    int64_t slot_c0[8]  = {};
    int     slot_len[8] = {};
    for (int s = 0; s < S; ++s) {
        const slot_run & rn = chunk[s];
        GGML_ASSERT(rn.len >= 1 && rn.len <= 4);
        const int sid = rn.slot;
        const int len = rn.len;
        const int32_t * rp4 = p4 + (size_t) rn.r0 * 4;
        slot_len[s] = len;

        switch_slot(sid);
        const int64_t cur_cell = seq->cell();
        int64_t last_max_pos = -1;
        if (cur_cell > 0 && pos_hist.size() >= (size_t) cur_cell * 4) {
            const size_t base = (size_t) (cur_cell - 1) * 4;
            last_max_pos = std::max({ (int64_t) pos_hist[base], (int64_t) pos_hist[base + 1], (int64_t) pos_hist[base + 2] });
        }
        const bool slot_mr = mr && (last_was_mrope || (cur_cell > 0 && last_max_pos >= 0 && last_max_pos != cur_cell - 1));
        const auto route = qwen4exp_mtp::resolve_batch_route(
            slot_mr, false, false, (int64_t) rp4[0], cur_cell, last_max_pos,
            seq->has_pending_verify(), seq->pending_ver_c0(), ver_pos0, seq->pending_ver_T());
        if (route.invalid || route.c0 <= 0 || route.c0 + len > seq_context) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        const int64_t c0 = route.c0;
        slot_c0[s] = c0;

        // Commit any pending verify (updates PST + QSA raw tail + sets df2.pending_nprev for Verify_8x4 to fold on-chip!)
        seq->commit_external_prepare(c0);
        if (seq->cell() != c0) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (!ensure_slot_pages(c0 + len)) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        last_was_mrope = route.mrope;

        uint16_t * tok_s = tok_base + (size_t) s * 4 * H;
        for (int r = 0; r < 4; ++r) {
            if (r < len) {
                const int32_t tk = row_toks[rn.r0 + r];
                if (tk < 0 || tk >= VOCAB) {
                    GGML_LOG_ERROR("axera qwen38_flash verify_8x4: invalid token id %d (slot=%d)\n", tk, sid);
                    return GGML_STATUS_FAILED;
                }
                hist[(size_t) (c0 + r)] = tk;
                memcpy(tok_s + (size_t) r * H, embd_bf16 + (size_t) tk * H, (size_t) H * sizeof(uint16_t));
            } else {
                memset(tok_s + (size_t) r * H, 0, (size_t) H * sizeof(uint16_t));
            }
        }
        record_pos_hist(c0, len, rp4);

        uint16_t * ple_s = ple_base + (size_t) s * 4 * H;
        for (int r = 0; r < len; ++r) {
            const int64_t p = c0 + r;
            int64_t ctx[8];
            ctx[0] = hist[(size_t) p];
            bool cut = false;
            for (int k = 1; k < ng.size; ++k) {
                const int64_t src = p - k;
                const int64_t pt  = (src < 0 || cut) ? ng.eos : hist[(size_t) src];
                if (src < 0 || pt == ng.eos) {
                    cut = true;
                }
                ctx[k] = cut ? ng.eos : pt;
            }
            ggml_bf16_t * ple_row_dst = (ggml_bf16_t *) (ple_s + (size_t) r * H);
            for (int nn = 2; nn <= ng.size; ++nn) {
                uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) ng.mult[0];
                for (int j = 1; j < nn; ++j) {
                    mixed ^= (uint64_t) ctx[j] * (uint64_t) ng.mult[j];
                }
                for (int h = 0; h < ng.heads_per; ++h) {
                    const int hi = (nn - 2) * ng.heads_per + h;
                    const int64_t row = ng.offsets[hi] + (int64_t) (mixed % (uint64_t) ng.sizes[hi]);
                    ple_tasks.push_back({ row, ple_row_dst + (size_t) hi * ple_row });
                }
            }
        }
        if (len < 4) {
            memset(ple_s + (size_t) len * H, 0, (size_t) (4 - len) * H * sizeof(uint16_t));
        }

        const int32_t nprev_val = df2.pending_nprev;
        const float   sa_val    = ((nprev_val > 0 ? df2.pending_prev_c0 : c0) > 0) ? 1.0f : 0.0f;
        const int32_t cbb       = (int32_t) std::max<int64_t>(c0 / 4 - 1, 0);

        sids_dst[s]         = sid;
        nprev_dst[s]        = nprev_val;
        sa_dst[s]           = sa_val;
        vr_dst[s]           = len;
        pdel_dst[s]         = sid * 2 + df2.prev_slot;
        odel_dst[s]         = sid * 2 + df2.out_slot;
        kvl_dst[s]          = (int32_t) (c0 + len);
        cloc_dst[s * 2 + 0] = (int32_t) (c0 / PG);
        cloc_dst[s * 2 + 1] = (int32_t) (c0 % PG);
        cbb_dst[s]          = cbb;
        for (int r = 0; r < 4; ++r) {
            pos_dst[s * 4 + r] = (int32_t) (c0 + r);
        }

        if (df2.v84_lane_sid[(size_t) s] != sid || df2.v84_lane_pages_ver[(size_t) s] != cur_pages_ver) {
            int32_t * pgs = pg_dst + (size_t) s * QPAGES;
            const int n_pp = (int) cur_phys_pages.size();
            const int32_t fb = n_pp > 0 ? cur_phys_pages.back() : 0;
            for (int p = 0; p < QPAGES; ++p) {
                pgs[p] = (p < n_pp) ? cur_phys_pages[(size_t) p] : fb;
            }
            df2.v84_lane_sid[(size_t) s]       = sid;
            df2.v84_lane_pages_ver[(size_t) s] = cur_pages_ver;
        }

        auto fill_rope = [&](int64_t cell_idx, uint16_t * dc, uint16_t * ds) {
            const int32_t p0 = slot_pos_at(cell_idx, 0, rp4, c0, len);
            const int32_t p1 = slot_pos_at(cell_idx, 1, rp4, c0, len);
            const int32_t p2 = slot_pos_at(cell_idx, 2, rp4, c0, len);
            if (p0 == p1 && p0 == p2) {
                const int64_t pc = std::clamp<int64_t>(p0, 0, man.context - 1);
                memcpy(dc, cos0 + pc * ROT, ROT * sizeof(uint16_t));
                memcpy(ds, sin0 + pc * ROT, ROT * sizeof(uint16_t));
            } else {
                const int32_t pa[3] = { p0, p1, p2 };
                for (int j = 0; j < ROT; ++j) {
                    const int64_t pc = std::clamp<int64_t>(pa[j % 3], 0, man.context - 1);
                    dc[j] = cos0[pc * ROT + j];
                    ds[j] = sin0[pc * ROT + j];
                }
            }
        };
        uint16_t * qcs = qc_dst + (size_t) s * 4 * ROT;
        uint16_t * qss = qs_dst + (size_t) s * 4 * ROT;
        uint16_t * ics = ic_dst + (size_t) s * 4 * ROT;
        uint16_t * iss = is_dst + (size_t) s * 4 * ROT;
        for (int r = 0; r < 4; ++r) {
            const int64_t c = c0 + std::min(r, len - 1);
            fill_rope(c, qcs + (size_t) r * ROT, qss + (size_t) r * ROT);
            const int64_t bcell = std::min<int64_t>(((int64_t) cbb + r) * 4, man.context - 1);
            fill_rope(bcell, ics + (size_t) r * ROT, iss + (size_t) r * ROT);
        }
    }

    if (!ple_tasks.empty()) {
        axera_timer tm("host n-gram verify_8x4");
        axera_host_pool().run((int64_t) ple_tasks.size(), [&](int64_t i) {
            ngram_row_one(ple_tasks[(size_t) i].row, ple_tasks[(size_t) i].dst, true);
        });
    }

    for (int s = S; s < 8; ++s) {
        const int sid0 = chunk[0].slot;
        sids_dst[s]         = sid0;
        nprev_dst[s]        = 0;
        sa_dst[s]           = 0.0f;
        vr_dst[s]           = 1;
        pdel_dst[s]         = pdel_dst[0];
        odel_dst[s]         = odel_dst[0];
        kvl_dst[s]          = 1;
        cloc_dst[s * 2 + 0] = 0;
        cloc_dst[s * 2 + 1] = 0;
        cbb_dst[s]          = 0;
        for (int r = 0; r < 4; ++r) {
            pos_dst[s * 4 + r] = r;
        }
        if (df2.v84_lane_sid[(size_t) s] != sid0 || df2.v84_lane_pages_ver[(size_t) s] != df2.v84_lane_pages_ver[0]) {
            memcpy(pg_dst + (size_t) s * QPAGES, pg_dst, (size_t) QPAGES * sizeof(int32_t));
            df2.v84_lane_sid[(size_t) s]       = sid0;
            df2.v84_lane_pages_ver[(size_t) s] = df2.v84_lane_pages_ver[0];
        }
        memset(tok_base + (size_t) s * 4 * H, 0, 4 * (size_t) H * sizeof(uint16_t));
        memset(ple_base + (size_t) s * 4 * H, 0, 4 * (size_t) H * sizeof(uint16_t));
    }
    *(int32_t *) df2.v84_active_slots->vir = S;
    df2.v84_in_arena->flush();

    df2.k_verify_8x4.run("q38f df2_verify_8x4");
    df2.v84_out_fast_arena->invalidate();
    df2.v84_commit_arena->invalidate();

    // Update each slot's CPU shadow outputs + seqstate cleanly
    const uint16_t * ctx_all  = (const uint16_t *) df2.v84_ctx_raw->vir;
    const uint16_t * ple_all  = (const uint16_t *) df2.v84_ple_norm->vir;
    const uint16_t * tail_all = (const uint16_t *) df2.v84_qsa_tail_rows->vir;
    constexpr size_t TAIL_ROW_U16 = (size_t) NQ * 4 * 128;

    for (int s = 0; s < S; ++s) {
        const slot_run & rn = chunk[s];
        const int len = slot_len[s];
        const int64_t c0 = slot_c0[s];
        const int32_t * rp4 = p4 + (size_t) rn.r0 * 4;
        switch_slot(rn.slot);
        df2.defer_commit_valid = false;
        df2.pending_nprev = 0;
        df2.last_v8_rows  = len;
        for (int r = 0; r < len; ++r) {
            df2.last_v8_pos[(size_t) r] = rp4[(size_t) r * 4];
        }
        const uint16_t * ctx_s  = ctx_all  + (size_t) s * 4 * H;
        const uint16_t * ple_s  = ple_all  + (size_t) s * 4 * BR * H;
        const uint16_t * tail_s = tail_all + (size_t) s * 4 * TAIL_ROW_U16;

        df2.cpu_ctx_raw.resize((size_t) len * H);
        memcpy(df2.cpu_ctx_raw.data(), ctx_s, (size_t) len * H * sizeof(uint16_t));
        df2.cpu_ple_norm.resize((size_t) len * BR * H);
        memcpy(df2.cpu_ple_norm.data(), ple_s, (size_t) len * BR * H * sizeof(uint16_t));
        df2.cpu_qsa_tail_rows.resize((size_t) len * TAIL_ROW_U16);
        memcpy(df2.cpu_qsa_tail_rows.data(), tail_s, (size_t) len * TAIL_ROW_U16 * sizeof(uint16_t));
        df2.use_cpu_v8_out = true;

        if (len >= 2) {
            df2.ver_pending_c0 = c0;
            df2.ver_pending_n  = len;
            ver_pos0           = df2.last_v8_pos[0];
            seq->commit_external_done(c0, len, xb_buf.data() + (size_t) rn.r0 * XW, rp4, true);
        } else {
            commit_df2_row(c0 + 1, 0, c0);
            const size_t old_n = df2.tail_ctx_pos.size();
            df2.tail_ctx_pos.resize(old_n + 1);
            df2.tail_ctx_raw.resize((old_n + 1) * H);
            df2.tail_ctx_pos[old_n] = df2.last_v8_pos[0];
            memcpy(df2.tail_ctx_raw.data() + old_n * H, ctx_s, (size_t) H * sizeof(uint16_t));
            if (df2.tail_ctx_pos.size() >= PG) {
                flush_df2_tail_ctx();
            }
            seq->commit_external_done(c0, 1, xb_buf.data() + (size_t) rn.r0 * XW, rp4, false);
        }
    }

    if (graph_to_out && logits) {
        int src_rows[32];
        int dst_rows[32];
        int pub_n = 0;
        for (int s = 0; s < S; ++s) {
            const slot_run & rn = chunk[s];
            for (int r = 0; r < rn.len; ++r) {
                const int dr = graph_to_out[rn.r0 + r];
                if (dr >= 0) {
                    src_rows[pub_n] = s * 4 + r;
                    dst_rows[pub_n] = dr;
                    ++pub_n;
                }
            }
        }
        if (pub_n > 0) {
            bool done_argmax = false;
            if (sink && sink->active && sink->all_ok && use_npu_argmax) {
                const int32_t * raw_ids  = (const int32_t *) df2.v84_argmax_ids->vir;
                const float   * raw_vals = (const float *)   df2.v84_argmax_vals->vir;
                int32_t pids[32];
                float   pvals[32];
                bool ok_ids = true;
                for (int i = 0; i < pub_n; ++i) {
                    const int sr = src_rows[i];
                    if (raw_ids[sr] < 0 || raw_ids[sr] >= VOCAB) {
                        ok_ids = false;
                        break;
                    }
                    pids[i]  = raw_ids[sr];
                    pvals[i] = raw_vals[sr];
                }
                if (ok_ids && argmax_can_publish(pids, pub_n)) {
                    for (int i = 0; i < pub_n; ++i) {
                        const int dr = dst_rows[i];
                        sink->pids[(size_t) dr]  = pids[i];
                        sink->pvals[(size_t) dr] = pvals[i];
                        sink->filled += 1;
                        float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                        d[pids[i]] = pvals[i];
                    }
                    done_argmax = true;
                } else {
                    sink->all_ok = false;
                }
            }
            if (!done_argmax) {
                if (!df2.has_lm_head32) {
                    GGML_LOG_ERROR("axera qwen38_flash verify_8x4: non-greedy logits requested without q38fn_lm_head32.axmodel\n");
                    return GGML_STATUS_FAILED;
                }
                if (!df2.v84_logits) {
                    const size_t need = 32ULL * VOCAB * sizeof(float);
                    df2.v84_logits = try_alloc_cmm_with_ple_fallback(need, "df2.v84_logits", false);
                    if (!df2.v84_logits) {
                        GGML_LOG_ERROR("axera qwen38_flash verify_8x4: failed to allocate %.1f MiB CMM for v84_logits\n",
                                       need / 1048576.0);
                        return GGML_STATUS_FAILED;
                    }
                    df2.k_lm_head32.out[(size_t) df2.lmh32_out_slot] = axera_io(df2.v84_logits, need);
                }
                df2.k_lm_head32.run("q38f df2_lm_head32");
                publish_many(df2.v84_logits, src_rows, dst_rows, pub_n, logits);
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status qwen38_flash::run_df2_verify_4x8_chunk(const slot_run * chunk, int S, const int32_t * row_toks,
                                                   const int32_t * p4, bool mr, ggml_tensor * logits,
                                                   const int * graph_to_out, multi_argmax_sink * sink) {
    GGML_ASSERT(df2.ready && df2.has_verify_4x8 && S >= 2 && S <= 4);
    axera_timer tv("q38f df2_verify_4x8_chunk");

    uint16_t * tok_base  = (uint16_t *) df2.v48_tok_embd->vir;
    uint16_t * ple_base  = (uint16_t *) df2.v48_ple_embd->vir;
    int32_t  * sids_dst  = (int32_t *)  df2.v48_slot_ids->vir;
    int32_t  * nprev_dst = (int32_t *)  df2.v48_nprev_i->vir;
    float    * sa_dst    = (float *)    df2.v48_state_active_f->vir;
    int32_t  * vr_dst    = (int32_t *)  df2.v48_verify_rows->vir;
    int32_t  * pdel_dst  = (int32_t *)  df2.v48_prev_delta_idx->vir;
    int32_t  * odel_dst  = (int32_t *)  df2.v48_out_delta_idx->vir;
    int32_t  * pos_dst   = (int32_t *)  df2.v48_positions->vir;
    int32_t  * kvl_dst   = (int32_t *)  df2.v48_kv_lengths->vir;
    int32_t  * cloc_dst  = (int32_t *)  df2.v48_cache_locations->vir;
    int32_t  * pg_dst    = (int32_t *)  df2.v48_pages->vir;
    uint16_t * qc_dst    = (uint16_t *) df2.v48_q_cos->vir;
    uint16_t * qs_dst    = (uint16_t *) df2.v48_q_sin->vir;
    uint16_t * ic_dst    = (uint16_t *) df2.v48_index_cos->vir;
    uint16_t * is_dst    = (uint16_t *) df2.v48_index_sin->vir;
    int32_t  * cbb_dst   = (int32_t *)  df2.v48_cos_block_base->vir;

    struct ple_head_task {
        int64_t       row;
        ggml_bf16_t * dst;
    };
    const int n_heads = (int) ng.offsets.size();
    std::vector<ple_head_task> ple_tasks;
    ple_tasks.reserve((size_t) S * 8 * (size_t) n_heads);

    int64_t slot_c0[4]  = {};
    int     slot_len[4] = {};
    for (int s = 0; s < S; ++s) {
        const slot_run & rn = chunk[s];
        GGML_ASSERT(rn.len >= 1 && rn.len <= 8);
        const int sid = rn.slot;
        const int len = rn.len;
        const int32_t * rp4 = p4 + (size_t) rn.r0 * 4;
        slot_len[s] = len;

        switch_slot(sid);
        const int64_t cur_cell = seq->cell();
        int64_t last_max_pos = -1;
        if (cur_cell > 0 && pos_hist.size() >= (size_t) cur_cell * 4) {
            const size_t base = (size_t) (cur_cell - 1) * 4;
            last_max_pos = std::max({ (int64_t) pos_hist[base], (int64_t) pos_hist[base + 1], (int64_t) pos_hist[base + 2] });
        }
        const bool slot_mr = mr && (last_was_mrope || (cur_cell > 0 && last_max_pos >= 0 && last_max_pos != cur_cell - 1));
        const auto route = qwen4exp_mtp::resolve_batch_route(
            slot_mr, false, false, (int64_t) rp4[0], cur_cell, last_max_pos,
            seq->has_pending_verify(), seq->pending_ver_c0(), ver_pos0, seq->pending_ver_T());
        if (route.invalid || route.c0 <= 0 || route.c0 + len > seq_context) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        const int64_t c0 = route.c0;
        slot_c0[s] = c0;

        // Commit any pending verify (updates PST + QSA raw tail + sets df2.pending_nprev for Verify_4x8 to fold on-chip)
        seq->commit_external_prepare(c0);
        if (seq->cell() != c0) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (!ensure_slot_pages(c0 + len)) {
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        last_was_mrope = route.mrope;
        df2_trim_from(rp4[0]);
        if (len == 1) {
            df2_promote_accept_to_tail();
        }

        uint16_t * tok_s = tok_base + (size_t) s * 8 * H;
        for (int r = 0; r < 8; ++r) {
            if (r < len) {
                const int32_t tk = row_toks[rn.r0 + r];
                if (tk < 0 || tk >= VOCAB) {
                    GGML_LOG_ERROR("axera qwen38_flash verify_4x8: invalid token id %d (slot=%d)\n", tk, sid);
                    return GGML_STATUS_FAILED;
                }
                hist[(size_t) (c0 + r)] = tk;
                memcpy(tok_s + (size_t) r * H, embd_bf16 + (size_t) tk * H, (size_t) H * sizeof(uint16_t));
            } else {
                memset(tok_s + (size_t) r * H, 0, (size_t) H * sizeof(uint16_t));
            }
        }
        record_pos_hist(c0, len, rp4);

        uint16_t * ple_s = ple_base + (size_t) s * 8 * H;
        for (int r = 0; r < len; ++r) {
            const int64_t p = c0 + r;
            int64_t ctx[8];
            ctx[0] = hist[(size_t) p];
            bool cut = false;
            for (int k = 1; k < ng.size; ++k) {
                const int64_t src = p - k;
                const int64_t pt  = (src < 0 || cut) ? ng.eos : hist[(size_t) src];
                if (src < 0 || pt == ng.eos) {
                    cut = true;
                }
                ctx[k] = cut ? ng.eos : pt;
            }
            ggml_bf16_t * ple_row_dst = (ggml_bf16_t *) (ple_s + (size_t) r * H);
            for (int nn = 2; nn <= ng.size; ++nn) {
                uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) ng.mult[0];
                for (int j = 1; j < nn; ++j) {
                    mixed ^= (uint64_t) ctx[j] * (uint64_t) ng.mult[j];
                }
                for (int h = 0; h < ng.heads_per; ++h) {
                    const int hi = (nn - 2) * ng.heads_per + h;
                    const int64_t row = ng.offsets[hi] + (int64_t) (mixed % (uint64_t) ng.sizes[hi]);
                    ple_tasks.push_back({ row, ple_row_dst + (size_t) hi * ple_row });
                }
            }
        }
        if (len < 8) {
            memset(ple_s + (size_t) len * H, 0, (size_t) (8 - len) * H * sizeof(uint16_t));
        }

        const int32_t nprev_val = df2.pending_nprev;
        const float   sa_val    = ((nprev_val > 0 ? df2.pending_prev_c0 : c0) > 0) ? 1.0f : 0.0f;
        const int32_t cbb       = (int32_t) std::max<int64_t>(c0 / 4 - 1, 0);

        sids_dst[s]         = sid;
        nprev_dst[s]        = nprev_val;
        sa_dst[s]           = sa_val;
        vr_dst[s]           = len;
        pdel_dst[s]         = sid * 2 + df2.prev_slot;
        odel_dst[s]         = sid * 2 + df2.out_slot;
        kvl_dst[s]          = (int32_t) (c0 + len);
        cloc_dst[s * 2 + 0] = (int32_t) (c0 / PG);
        cloc_dst[s * 2 + 1] = (int32_t) (c0 % PG);
        cbb_dst[s]          = cbb;
        for (int r = 0; r < 8; ++r) {
            pos_dst[s * 8 + r] = (int32_t) (c0 + r);
        }

        if (df2.v48_lane_sid[(size_t) s] != sid || df2.v48_lane_pages_ver[(size_t) s] != cur_pages_ver) {
            int32_t * pgs = pg_dst + (size_t) s * QPAGES;
            const int n_pp = (int) cur_phys_pages.size();
            const int32_t fb = n_pp > 0 ? cur_phys_pages.back() : 0;
            for (int p = 0; p < QPAGES; ++p) {
                pgs[p] = (p < n_pp) ? cur_phys_pages[(size_t) p] : fb;
            }
            df2.v48_lane_sid[(size_t) s]       = sid;
            df2.v48_lane_pages_ver[(size_t) s] = cur_pages_ver;
        }

        auto fill_rope = [&](int64_t cell_idx, uint16_t * dc, uint16_t * ds) {
            const int32_t p0 = slot_pos_at(cell_idx, 0, rp4, c0, len);
            const int32_t p1 = slot_pos_at(cell_idx, 1, rp4, c0, len);
            const int32_t p2 = slot_pos_at(cell_idx, 2, rp4, c0, len);
            if (p0 == p1 && p0 == p2) {
                const int64_t pc = std::clamp<int64_t>(p0, 0, man.context - 1);
                memcpy(dc, cos0 + pc * ROT, ROT * sizeof(uint16_t));
                memcpy(ds, sin0 + pc * ROT, ROT * sizeof(uint16_t));
            } else {
                const int32_t pa[3] = { p0, p1, p2 };
                for (int j = 0; j < ROT; ++j) {
                    const int64_t pc = std::clamp<int64_t>(pa[j % 3], 0, man.context - 1);
                    dc[j] = cos0[pc * ROT + j];
                    ds[j] = sin0[pc * ROT + j];
                }
            }
        };
        uint16_t * qcs = qc_dst + (size_t) s * 8 * ROT;
        uint16_t * qss = qs_dst + (size_t) s * 8 * ROT;
        for (int r = 0; r < 8; ++r) {
            const int64_t c = c0 + std::min(r, len - 1);
            fill_rope(c, qcs + (size_t) r * ROT, qss + (size_t) r * ROT);
        }
        uint16_t * ics = ic_dst + (size_t) s * 4 * ROT;
        uint16_t * iss = is_dst + (size_t) s * 4 * ROT;
        for (int r = 0; r < 4; ++r) {
            const int64_t bcell = std::min<int64_t>(((int64_t) cbb + r) * 4, man.context - 1);
            fill_rope(bcell, ics + (size_t) r * ROT, iss + (size_t) r * ROT);
        }
    }

    if (!ple_tasks.empty()) {
        axera_timer tm("host n-gram verify_4x8");
        axera_host_pool().run((int64_t) ple_tasks.size(), [&](int64_t i) {
            ngram_row_one(ple_tasks[(size_t) i].row, ple_tasks[(size_t) i].dst, true);
        });
    }

    for (int s = S; s < 4; ++s) {
        const int sid0 = chunk[0].slot;
        sids_dst[s]         = sid0;
        nprev_dst[s]        = 0;
        sa_dst[s]           = 0.0f;
        vr_dst[s]           = 1;
        pdel_dst[s]         = pdel_dst[0];
        odel_dst[s]         = odel_dst[0];
        kvl_dst[s]          = 1;
        cloc_dst[s * 2 + 0] = 0;
        cloc_dst[s * 2 + 1] = 0;
        cbb_dst[s]          = 0;
        for (int r = 0; r < 8; ++r) {
            pos_dst[s * 8 + r] = r;
        }
        if (df2.v48_lane_sid[(size_t) s] != sid0 || df2.v48_lane_pages_ver[(size_t) s] != df2.v48_lane_pages_ver[0]) {
            memcpy(pg_dst + (size_t) s * QPAGES, pg_dst, (size_t) QPAGES * sizeof(int32_t));
            df2.v48_lane_sid[(size_t) s]       = sid0;
            df2.v48_lane_pages_ver[(size_t) s] = df2.v48_lane_pages_ver[0];
        }
        memset(tok_base + (size_t) s * 8 * H, 0, 8 * (size_t) H * sizeof(uint16_t));
        memset(ple_base + (size_t) s * 8 * H, 0, 8 * (size_t) H * sizeof(uint16_t));
    }
    *(int32_t *) df2.v48_active_slots->vir = S;
    df2.v48_in_arena->flush();

    df2.k_verify_4x8.run("q38f df2_verify_4x8");
    df2.v48_out_fast_arena->invalidate();
    df2.v48_commit_arena->invalidate();

    // Update each slot's CPU shadow outputs (for sync & async df2_commit_worker) + seqstate
    const uint16_t * ctx_all  = (const uint16_t *) df2.v48_ctx_raw->vir;
    const uint16_t * ple_all  = (const uint16_t *) df2.v48_ple_norm->vir;
    const uint16_t * tail_all = (const uint16_t *) df2.v48_qsa_tail_rows->vir;
    constexpr size_t TAIL_ROW_U16 = (size_t) NQ * 4 * 128;

    for (int s = 0; s < S; ++s) {
        const slot_run & rn = chunk[s];
        const int len = slot_len[s];
        const int64_t c0 = slot_c0[s];
        const int32_t * rp4 = p4 + (size_t) rn.r0 * 4;
        switch_slot(rn.slot);
        df2.defer_commit_valid = false;
        df2.pending_nprev = 0;
        df2.last_v8_rows  = len;
        for (int r = 0; r < len; ++r) {
            df2.last_v8_pos[(size_t) r] = rp4[(size_t) r * 4];
        }
        const uint16_t * ctx_s  = ctx_all  + (size_t) s * 8 * H;
        const uint16_t * ple_s  = ple_all  + (size_t) s * 8 * BR * H;
        const uint16_t * tail_s = tail_all + (size_t) s * 8 * TAIL_ROW_U16;

        df2.cpu_ctx_raw.resize((size_t) len * H);
        memcpy(df2.cpu_ctx_raw.data(), ctx_s, (size_t) len * H * sizeof(uint16_t));
        df2.cpu_ple_norm.resize((size_t) len * BR * H);
        memcpy(df2.cpu_ple_norm.data(), ple_s, (size_t) len * BR * H * sizeof(uint16_t));
        df2.cpu_qsa_tail_rows.resize((size_t) len * TAIL_ROW_U16);
        memcpy(df2.cpu_qsa_tail_rows.data(), tail_s, (size_t) len * TAIL_ROW_U16 * sizeof(uint16_t));
        df2.use_cpu_v8_out = true;

        if (len >= 2) {
            df2.ver_pending_c0 = c0;
            df2.ver_pending_n  = len;
            ver_pos0           = df2.last_v8_pos[0];
            seq->commit_external_done(c0, len, xb_buf.data() + (size_t) rn.r0 * XW, rp4, true);
        } else {
            commit_df2_row(c0 + 1, 0, c0);
            const size_t old_n = df2.tail_ctx_pos.size();
            df2.tail_ctx_pos.resize(old_n + 1);
            df2.tail_ctx_raw.resize((old_n + 1) * H);
            df2.tail_ctx_pos[old_n] = df2.last_v8_pos[0];
            memcpy(df2.tail_ctx_raw.data() + old_n * H, ctx_s, (size_t) H * sizeof(uint16_t));
            if (df2.tail_ctx_pos.size() >= PG) {
                flush_df2_tail_ctx();
            }
            seq->commit_external_done(c0, 1, xb_buf.data() + (size_t) rn.r0 * XW, rp4, false);
        }
    }

    if (graph_to_out && logits) {
        int src_rows[32];
        int dst_rows[32];
        int pub_n = 0;
        for (int s = 0; s < S; ++s) {
            const slot_run & rn = chunk[s];
            for (int r = 0; r < rn.len; ++r) {
                const int dr = graph_to_out[rn.r0 + r];
                if (dr >= 0) {
                    src_rows[pub_n] = s * 8 + r;
                    dst_rows[pub_n] = dr;
                    ++pub_n;
                }
            }
        }
        if (pub_n > 0) {
            bool done_argmax = false;
            if (sink && sink->active && sink->all_ok && use_npu_argmax) {
                const int32_t * raw_ids  = (const int32_t *) df2.v48_argmax_ids->vir;
                const float   * raw_vals = (const float *)   df2.v48_argmax_vals->vir;
                int32_t pids[32];
                float   pvals[32];
                bool ok_ids = true;
                for (int i = 0; i < pub_n; ++i) {
                    const int sr = src_rows[i];
                    if (raw_ids[sr] < 0 || raw_ids[sr] >= VOCAB) {
                        ok_ids = false;
                        break;
                    }
                    pids[i]  = raw_ids[sr];
                    pvals[i] = raw_vals[sr];
                }
                if (ok_ids && argmax_can_publish(pids, pub_n)) {
                    for (int i = 0; i < pub_n; ++i) {
                        const int dr = dst_rows[i];
                        sink->pids[(size_t) dr]  = pids[i];
                        sink->pvals[(size_t) dr] = pvals[i];
                        sink->filled += 1;
                        float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                        d[pids[i]] = pvals[i];
                    }
                    done_argmax = true;
                } else {
                    sink->all_ok = false;
                }
            }
            if (!done_argmax) {
                if (!df2.has_lm_head32) {
                    GGML_LOG_ERROR("axera qwen38_flash verify_4x8: non-greedy logits requested without q38fn_lm_head32.axmodel\n");
                    return GGML_STATUS_FAILED;
                }
                if (!df2.v84_logits) {
                    const size_t need = 32ULL * VOCAB * sizeof(float);
                    df2.v84_logits = try_alloc_cmm_with_ple_fallback(need, "df2.v84_logits", false);
                    if (!df2.v84_logits) {
                        GGML_LOG_ERROR("axera qwen38_flash verify_4x8: failed to allocate %.1f MiB CMM for v84_logits\n",
                                       need / 1048576.0);
                        return GGML_STATUS_FAILED;
                    }
                    df2.k_lm_head32.out[(size_t) df2.lmh32_out_slot] = axera_io(df2.v84_logits, need);
                }
                df2.k_lm_head32.run("q38f df2_lm_head32");
                publish_many(df2.v84_logits, src_rows, dst_rows, pub_n, logits);
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status qwen38_flash::run_prefill_packed(const std::vector<slot_run> & wave, ggml_tensor * logits,
                                             const int * graph_to_out, multi_argmax_sink * sink,
                                             const std::vector<int> * tail_rem_after) {
    GGML_ASSERT(packed_prefill_ready && wave.size() >= 2 && wave.size() <= (size_t) MAX_SLOTS);
    axera_timer tp("prefill packed");

    const int prev_active_slot = active_slot;
    struct slot_restore_guard {
        qwen38_flash * self;
        int            prev;
        ~slot_restore_guard() { self->switch_slot(prev); }
    } sguard{ this, prev_active_slot };

    using cmm_ptr = decltype(GST.get());
    struct packed_slot {
        int     slot    = 0;
        int     r0      = 0;
        int     len     = 0;
        int64_t c0      = 0;
        int64_t e       = 0;
        int     p0      = 0;   // starting 256-row page offset inside ACT[0]/ACT[1]/EMB
        int     pages   = 0;
        int     out_dst = -1;  // graph output row for final token (len - 1), or -1
        int64_t tail_rem      = 0;  // remaining rows of this prompt in split Phase 2 tail (0 if final piece)
        int64_t saved_df2_rem = 0;  // original df2.prefill_rem_after preserved across split Phase 1 -> Phase 2
        int     tap_r0  = 0;
        int     tap_n   = 0;
        std::array<std::vector<uint16_t>, 5> tap_buf;
        cmm_ptr p_gst   = nullptr;
        cmm_ptr p_gq    = nullptr;
        cmm_ptr p_gk    = nullptr;
        cmm_ptr p_gv    = nullptr;
        cmm_ptr p_pst   = nullptr;
        cmm_ptr p_pages = nullptr;
        const std::vector<call> * gdn_calls = nullptr;
        size_t  gdn_rows = ROUND;
        int     g_x = -1, g_qo = -1, g_ind = -1, g_kvl = -1;
        int     g_st = -1, g_q = -1, g_k = -1, g_v = -1;
    };

    const int K = (int) wave.size();
    std::vector<packed_slot> items;
    items.reserve((size_t) K);
    int  total_pages = 0;
    bool any_tap     = false;

    // 1) Resolve routes, prepare seqstate/pages/RoPE/hist, fill per-slot packed control CMM buffers
    for (int ii = 0; ii < K; ++ii) {
        const slot_run & rn = wave[(size_t) ii];
        switch_slot(rn.slot);

        const int64_t cur_cell = seq->cell();
        int64_t last_max_pos   = -1;
        if (cur_cell > 0 && pos_hist.size() >= (size_t) cur_cell * 4) {
            const size_t b = (size_t) (cur_cell - 1) * 4;
            last_max_pos   = std::max({ (int64_t) pos_hist[b], (int64_t) pos_hist[b + 1], (int64_t) pos_hist[b + 2] });
        }
        const int32_t pos0 = p4_buf[(size_t) rn.r0 * 4];
        const auto route   = qwen4exp_mtp::resolve_batch_route(
            false, false, false, (int64_t) pos0, cur_cell, last_max_pos,
            seq->has_pending_verify(), seq->pending_ver_c0(), ver_pos0, seq->pending_ver_T());
        if (route.invalid || route.mrope || route.verify_rewind || (route.c0 % PG) != 0 ||
            route.c0 < 0 || route.c0 + rn.len > seq_context) {
            GGML_LOG_ERROR("axera qwen38_flash: packed prefill invalid route slot=%d pos0=%d len=%d cell=%lld\n",
                           rn.slot, pos0, rn.len, (long long) cur_cell);
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (!seq->commit_external_prefill_prepare(route.c0, rn.len)) {
            GGML_LOG_ERROR("axera qwen38_flash: packed prefill seq prepare failed slot=%d c0=%lld len=%d cell=%lld\n",
                           rn.slot, (long long) route.c0, rn.len, (long long) seq->cell());
            last_status = SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        const int64_t c0 = route.c0;
        const int64_t e  = c0 + rn.len;
        if (!ensure_slot_pages(e)) {
            last_status = SEQ_FAILED;
            return GGML_STATUS_FAILED;
        }
        sync_slot_own_pages_cmm(rn.slot);
        flush_df2_gdn_deltas();

        const int32_t * rp_base = p4_buf.data() + (size_t) rn.r0 * 4;
        for (int k = 0; k < rn.len; ++k) {
            hist[(size_t) (c0 + k)] = row_tok_buf[(size_t) (rn.r0 + k)];
        }
        record_pos_hist(c0, rn.len, rp_base);
        rope_rows(c0, rn.len, rp_base);

        const int64_t slot_tail_rem = (tail_rem_after && ii < (int) tail_rem_after->size())
                                          ? (*tail_rem_after)[(size_t) ii] : 0;
        packed_slot ps;
        ps.slot          = rn.slot;
        ps.r0            = rn.r0;
        ps.len           = rn.len;
        ps.c0            = c0;
        ps.e             = e;
        ps.p0            = total_pages;
        ps.pages         = (rn.len + PG - 1) / PG;
        ps.tail_rem      = slot_tail_rem;
        ps.saved_df2_rem = df2.prefill_rem_after;
        ps.out_dst       = (slot_tail_rem > 0 || !graph_to_out) ? -1 : graph_to_out[rn.r0 + rn.len - 1];
        ps.p_gst   = GST.get();
        ps.p_gq    = GQ.get();
        ps.p_gk    = GK.get();
        ps.p_gv    = GV.get();
        ps.p_pst   = PST.get();
        ps.p_pages = slots[(size_t) rn.slot].own_pages_cmm.get();
        // Pick smallest available GDN bucket >= rn.len (avoids wasted GR Read on short packed slots!)
        std::string g_role = "gdn";
        for (const int z : SETS) {
            if (z >= rn.len) {
                const std::string cand = (z == ROUND) ? "gdn" : ("r" + std::to_string(z) + ".gdn");
                if (calls.count(cand)) {
                    g_role = cand;
                    break;
                }
            }
        }
        ps.gdn_calls = &calls.at(g_role);
        {
            const kernel & gk_s = *(*ps.gdn_calls)[0].k;
            ps.g_x    = gk_s.input("x");
            ps.g_qo   = gk_s.input("qo_indptr");
            ps.g_ind  = gk_s.find_input("indptr");
            ps.g_kvl  = gk_s.find_input("kv_last_page_len");
            ps.g_st   = gk_s.input("state_in");
            ps.g_q    = gk_s.input("q_conv_state_in");
            ps.g_k    = gk_s.input("k_conv_state_in");
            ps.g_v    = gk_s.input("v_conv_state_in");
            ps.gdn_rows = gk_s.desc->in.at((size_t) ps.g_x).bytes / ROW_B;
        }
        total_pages += ps.pages;

        // Per-slot token_ids [ROUND], positions [2048 or ROUND], qo_indptr [2], gdn indptr/kvl, qsa indptr [2]
        int32_t * tok_ii = (int32_t *) ((char *) pack_TOKR->vir + (size_t) ii * ROUND * sizeof(int32_t));
        int32_t * pos_ii = (int32_t *) ((char *) pack_POSR->vir + (size_t) ii * ROUND * sizeof(int32_t));
        const int pos_rows = (e <= 2048) ? 2048 : ROUND;
        for (int k = 0; k < ROUND; ++k) {
            tok_ii[k] = (k < rn.len) ? row_tok_buf[(size_t) (rn.r0 + k)] : 0;
            if (k < pos_rows) {
                pos_ii[k] = (int32_t) std::min<int64_t>(c0 + k, e - 1);
            }
        }
        pack_TOKR->flush(tok_ii, (size_t) ROUND * sizeof(int32_t));
        pack_POSR->flush(pos_ii, (size_t) pos_rows * sizeof(int32_t));

        int32_t * qo_ii = (int32_t *) ((char *) pack_QO->vir + (size_t) ii * AXERA_ALIGNMENT);
        qo_ii[0] = 0;
        qo_ii[1] = rn.len;
        pack_QO->flush(qo_ii, AXERA_ALIGNMENT);

        int32_t * gind_ii = (int32_t *) ((char *) pack_GIND->vir + (size_t) ii * AXERA_ALIGNMENT);
        gind_ii[0] = 0;
        gind_ii[1] = ps.pages;
        pack_GIND->flush(gind_ii, AXERA_ALIGNMENT);

        int32_t * kvl_ii = (int32_t *) ((char *) pack_KVL->vir + (size_t) ii * AXERA_ALIGNMENT);
        kvl_ii[0] = rn.len - PG * (ps.pages - 1);
        pack_KVL->flush(kvl_ii, AXERA_ALIGNMENT);

        int32_t * qi_ii = (int32_t *) ((char *) pack_QIND->vir + (size_t) ii * AXERA_ALIGNMENT);
        qi_ii[0] = 0;
        qi_ii[1] = (int32_t) ((e + PG - 1) / PG);
        pack_QIND->flush(qi_ii, AXERA_ALIGNMENT);

        // DFlash2 5-layer tap window for this slot (include split tail_rem so taps cover exact final 2048 prompt cells)
        df2.prompt_end_cell = e + ps.saved_df2_rem + ps.tail_rem;
        if (df2.active && !warmup_active() && !dummy_active() && df2.prompt_end_cell > 0) {
            const int64_t tap_lo = std::max<int64_t>(c0, df2.prompt_end_cell - q38fn_dflash2::DF2_KV_SLOTS);
            if (tap_lo < e) {
                if (!df2.ready) {
                    ensure_df2_ready();
                }
                if (df2.ready) {
                    ps.tap_r0 = (int) (tap_lo - c0);
                    ps.tap_n  = rn.len - ps.tap_r0;
                    for (int k = 0; k < 5; ++k) {
                        ps.tap_buf[(size_t) k].resize((size_t) ps.tap_n * H);
                    }
                    any_tap = true;
                }
            }
        }
        items.push_back(std::move(ps));
    }

    const int total_rows = total_pages * PG;
    GGML_ASSERT(total_pages >= 2 && total_pages <= ROUND / PG && total_rows <= ROUND);

    // Pick cheapest MoE bucket >= total_rows
    int bucket_rows = ROUND;
    for (const int z : SETS) {
        if (z >= total_rows) {
            bucket_rows = z;
            break;
        }
    }
    if (bucket_rows > total_rows) {
        const size_t tail_b = (size_t) (bucket_rows - total_rows) * ROW_B;
        for (auto & act : ACT) {
            char * tail_p = (char *) act->vir + (size_t) total_rows * ROW_B;
            memset(tail_p, 0, tail_b);
            act->flush(tail_p, tail_b);
        }
    }

    const std::string moe_pre = (bucket_rows == ROUND) ? "" : "r" + std::to_string(bucket_rows) + ".";
    auto & cmg       = calls.at(moe_pre + "moe_gdn");
    auto & cmq       = calls.at(moe_pre + "moe_qsa");
    auto & cq_dense  = calls.at("qsa.dense");
    auto & cq_sparse = calls.at("qsa.sparse");
    const std::vector<call> * cq_pm_qo = has_w1_qsa_pm_qo ? &calls.at("qsa.pm.qo") : nullptr;
    const call & ec_base = embed_call.at(ROUND);

    // Pre-resolve IO port indices once
    const int em_tok = ec_base.k->input("token_ids");
    const int em_qo  = ec_base.k->find_input("qo_indptr");

    const int pl_res = ple_call.k->input("residual");
    const int pl_emb = ple_call.k->input("embedding");
    const int pl_pst = ple_call.k->input("conv_state");
    const int pl_qo  = ple_call.k->input("qo_indptr");

    struct qsa_ports {
        int res = -1, pos = -1, pg = -1, ind = -1, qo = -1;
        size_t rows = ROUND;
    };
    auto get_qsa_ports = [](const kernel & qk) -> qsa_ports {
        qsa_ports qp;
        qp.res  = qk.input("residual");
        qp.pos  = qk.input("positions");
        qp.pg   = qk.input("pages");
        qp.ind  = qk.input("indptr");
        qp.qo   = qk.find_input("qo_indptr");
        qp.rows = qk.desc->in.at((size_t) qp.res).bytes / ROW_B;
        return qp;
    };
    const qsa_ports qp_dense  = get_qsa_ports(*cq_dense[0].k);
    const qsa_ports qp_sparse = get_qsa_ports(*cq_sparse[0].k);
    const qsa_ports qp_pm_qo  = cq_pm_qo ? get_qsa_ports(*(*cq_pm_qo)[0].k) : qsa_ports{};

    // 2) Enqueue packed 48-layer pipeline asynchronously (deque preserves stable IO pointers until b.wait())
    std::deque<iov> ios;
    axera_npu_batch b(true);

    // 2a) Per-slot embed (ascending p0 so each slot's super-tile write never clobbers earlier slots)
    for (int ii = 0; ii < K; ++ii) {
        const packed_slot & ps = items[(size_t) ii];
        const size_t base_b    = (size_t) ps.p0 * PG * ROW_B;
        iov & in  = ios.emplace_back(ec_base.in);
        in[(size_t) em_tok] = io(pack_TOKR, (size_t) ii * ROUND * sizeof(int32_t), (size_t) ROUND * sizeof(int32_t));
        if (em_qo >= 0) {
            in[(size_t) em_qo] = io(pack_QO, (size_t) ii * AXERA_ALIGNMENT, 2 * sizeof(int32_t));
        }
        iov & out = ios.emplace_back();
        out.push_back(io(ACT[0], base_b, (size_t) ROUND * ROW_B));
        b.add(*ec_base.k, in, out, "qwen38_flash embed_packed");
    }

    auto add_gdn_slot = [&](int ii, int layer_idx, int src_act, int dst_act) {
        const packed_slot & ps = items[(size_t) ii];
        const call & cg        = (*ps.gdn_calls)[(size_t) layer_idx];
        const size_t base_b    = (size_t) ps.p0 * PG * ROW_B;
        iov & in = ios.emplace_back(cg.in);
        in[(size_t) ps.g_x]  = io(ACT[src_act], base_b, ps.gdn_rows * ROW_B);
        in[(size_t) ps.g_qo] = io(pack_QO, (size_t) ii * AXERA_ALIGNMENT, 2 * sizeof(int32_t));
        if (ps.g_ind >= 0) {
            in[(size_t) ps.g_ind] = io(pack_GIND, (size_t) ii * AXERA_ALIGNMENT, 2 * sizeof(int32_t));
        }
        if (ps.g_kvl >= 0) {
            in[(size_t) ps.g_kvl] = io(pack_KVL, (size_t) ii * AXERA_ALIGNMENT, sizeof(int32_t));
        }
        in[(size_t) ps.g_st] = axera_io(ps.p_gst, (char *) ps.p_gst->vir + (size_t) layer_idx * gst_b, gst_b);
        in[(size_t) ps.g_q]  = axera_io(ps.p_gq,  (char *) ps.p_gq->vir  + (size_t) layer_idx * gq_b,  gq_b);
        in[(size_t) ps.g_k]  = axera_io(ps.p_gk,  (char *) ps.p_gk->vir  + (size_t) layer_idx * gk_b,  gk_b);
        in[(size_t) ps.g_v]  = axera_io(ps.p_gv,  (char *) ps.p_gv->vir  + (size_t) layer_idx * gv_b,  gv_b);
        iov & out = ios.emplace_back();
        out.push_back(io(ACT[dst_act], base_b, ps.gdn_rows * ROW_B));
        b.add(*cg.k, in, out, "qwen38_flash gdn_packed");
    };

    // 2b) Layer 0: per-slot GDN[0] (ACT[0] -> ACT[1], ascending p0) + ONE shared moe_gdn[0] (ACT[1] -> ACT[0])
    int gi_l = 0, qi_l = 0;
    {
        for (int ii = 0; ii < K; ++ii) {
            add_gdn_slot(ii, gi_l, 0, 1);
        }
        call & m0 = cmg[(size_t) gi_l++];
        b.add(*m0.k, m0.in, m0.out, "qwen38_flash moe_gdn_packed");
    }

    // 2c) Zero-bubble Host N-Gram overlapped behind NPU Layer 0!
    for (int ii = 0; ii < K; ++ii) {
        const packed_slot & ps = items[(size_t) ii];
        const auto & slot_hist = (ps.slot == active_slot) ? hist : slots[(size_t) ps.slot].hist;
        ggml_bf16_t * emb_dst  = (ggml_bf16_t *) EMB->vir + (size_t) ps.p0 * PG * H;
        ngram_rows_from_hist(slot_hist, ps.c0, ps.len, emb_dst);
        EMB->flush(emb_dst, (size_t) ps.len * H * sizeof(ggml_bf16_t));
    }

    // 2d) Layers 1 .. NL-1: per-slot PLE (L=1), GDN / QSA (ascending p0) + ONE shared MoE per layer!
    for (int L = 1; L < NL; ++L) {
        if (L == 1) {
            for (int ii = 0; ii < K; ++ii) {
                const packed_slot & ps = items[(size_t) ii];
                const size_t base_b    = (size_t) ps.p0 * PG * ROW_B;
                const size_t emb_b     = (size_t) ps.p0 * PG * H * sizeof(ggml_bf16_t);
                iov & in  = ios.emplace_back(ple_call.in);
                in[(size_t) pl_res] = io(ACT[0], base_b, (size_t) ROUND * ROW_B);
                in[(size_t) pl_emb] = io(EMB,    emb_b,  (size_t) ROUND * H * sizeof(ggml_bf16_t));
                in[(size_t) pl_pst] = axera_io(ps.p_pst, ps.p_pst->vir, ps.p_pst->size);
                in[(size_t) pl_qo]  = io(pack_QO, (size_t) ii * AXERA_ALIGNMENT, 2 * sizeof(int32_t));
                iov & out = ios.emplace_back();
                out.push_back(io(ACT[1], base_b, (size_t) ROUND * ROW_B));
                b.add(*ple_call.k, in, out, "qwen38_flash ple_packed");
            }
        }
        if (L % 4 == 3) {
            for (int ii = 0; ii < K; ++ii) {
                const packed_slot & ps = items[(size_t) ii];
                const size_t base_b    = (size_t) ps.p0 * PG * ROW_B;
                const bool use_dense   = (ps.e <= 2048);
                const bool use_pm_qo   = (!use_dense && cq_pm_qo && ps.e < GATHER_MIN);
                const call & cq_base   = use_dense ? cq_dense[(size_t) qi_l]
                                       : (use_pm_qo ? (*cq_pm_qo)[(size_t) qi_l] : cq_sparse[(size_t) qi_l]);
                const qsa_ports & qp   = use_dense ? qp_dense : (use_pm_qo ? qp_pm_qo : qp_sparse);

                iov & in = ios.emplace_back(cq_base.in);
                in[(size_t) qp.res] = io(ACT[1], base_b, qp.rows * ROW_B);
                in[(size_t) qp.pos] = io(pack_POSR, (size_t) ii * ROUND * sizeof(int32_t), qp.rows * sizeof(int32_t));
                in[(size_t) qp.pg]  = axera_io(ps.p_pages, ps.p_pages->vir, ps.p_pages->size);
                in[(size_t) qp.ind] = io(pack_QIND, (size_t) ii * AXERA_ALIGNMENT, 2 * sizeof(int32_t));
                if (qp.qo >= 0) {
                    in[(size_t) qp.qo] = io(pack_QO, (size_t) ii * AXERA_ALIGNMENT, 2 * sizeof(int32_t));
                }
                iov & out = ios.emplace_back();
                out.push_back(io(ACT[0], base_b, qp.rows * ROW_B));
                b.add(*cq_base.k, in, out, "qwen38_flash qsa_packed");
            }
            call & m = cmq[(size_t) qi_l++];
            b.add(*m.k, m.in, m.out, "qwen38_flash moe_qsa_packed");
        } else {
            for (int ii = 0; ii < K; ++ii) {
                add_gdn_slot(ii, gi_l, 1, 0);
            }
            call & m = cmg[(size_t) gi_l++];
            b.add(*m.k, m.in, m.out, "qwen38_flash moe_gdn_packed");
        }
        if (any_tap && (L == 5 || L == 15 || L == 25 || L == 35 || L == 45)) {
            const int tap_k = (L - 5) / 10;
            b.wait();
            for (int ii = 0; ii < K; ++ii) {
                packed_slot & ps = items[(size_t) ii];
                if (ps.tap_n <= 0) {
                    continue;
                }
                const uint16_t * src_rows = (const uint16_t *) ((const char *) ACT[1]->vir +
                                                                ((size_t) ps.p0 * PG + (size_t) ps.tap_r0) * ROW_B);
                ACT[1]->invalidate(const_cast<uint16_t *>(src_rows), (size_t) ps.tap_n * ROW_B);
                uint16_t * dst_plane = ps.tap_buf[(size_t) tap_k].data();
                axera_host_pool().run(ps.tap_n, [&](int64_t r) {
                    q38fn_dflash2::hc_mean_4x2560_bf16(src_rows + (size_t) r * (BR * H), dst_plane + (size_t) r * H);
                });
            }
        }
    }
    b.wait();

    // 3) Per-slot head/logits publish, DFlash2 tap prefill, and seqstate commit
    const int head_res_idx = head_call.k->input("residual");
    for (int ii = 0; ii < K; ++ii) {
        const packed_slot & ps = items[(size_t) ii];
        switch_slot(ps.slot);
        if (ps.out_dst >= 0) {
            head_call.in[(size_t) head_res_idx] = io(ACT[1], ((size_t) ps.p0 * PG + (size_t) (ps.len - 1)) * ROW_B, ROW_B);
            head_call.k->run(head_call.in, head_call.out, "qwen38_flash head");
            last_scale     = rms_bf16(HSCR, H);
            last_from_head = true;
            last_from_v8   = false;
            publish_one_to(logits, ps.out_dst, sink);
        }
        if (ps.tap_n > 0) {
            std::vector<int32_t> tap_pos((size_t) ps.tap_n);
            for (int i = 0; i < ps.tap_n; ++i) {
                tap_pos[(size_t) i] = p4_buf[(size_t) (ps.r0 + ps.tap_r0 + i) * 4];
            }
            run_df2_tap_prefill_span(ps.tap_buf, tap_pos);
        }
        seq->commit_external_prefill_done(ps.c0, ps.len,
                                          xb_buf.data() + (size_t) ps.r0 * XW,
                                          p4_buf.data() + (size_t) ps.r0 * 4);
        last_was_mrope        = false;
        df2.prefill_rem_after = (ps.tail_rem > 0) ? ps.saved_df2_rem : 0;
        df2.prompt_end_cell   = -1;
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status qwen38_flash::compute(ggml_cgraph * g) {
    if (!inited) {
        const auto & t = names.of(g);
        if (!names.find("result_output") || !names.find("inp_pos") || !names.find("model.input_embed") ||
            (!names.find("inp_tokens") && names.find("model.input_embed")->op != GGML_OP_NONE)) {
            GGML_LOG_ERROR("axera qwen38_flash: a graph of %d nodes without result_output/inp_pos/inp_tokens/"
                           "model.input_embed (-ngl 99?)\n", g->n_nodes);
            return GGML_STATUS_FAILED;
        }
        ggml_tensor * anchor = names.find("blk.0.hc_attn_norm.weight");
        init(t);
        inited = true;
        if (anchor && anchor->data) {
            bound_anchor = anchor->data;
            g_qwen38_flash_bound_anchor.store(bound_anchor, std::memory_order_release);
        }
    }

    // Fast graph scan with g->uid + endpoint pointer cache (skips 6K-node std::map build on decode)
    auto q38f_base_name = [](const char * name) -> std::string_view {
        const char * a = std::strchr(name, '#');
        const char * b = a ? std::strrchr(name, '#') : nullptr;
        return a && b > a ? std::string_view(a + 1, (size_t) (b - a - 1)) : std::string_view(name);
    };
    ggml_tensor * const first_nd = g->n_nodes > 0 ? g->nodes[0] : nullptr;
    ggml_tensor * const last_nd  = g->n_nodes > 0 ? g->nodes[g->n_nodes - 1] : nullptr;
    fast_scan_entry fse{};
    bool cache_hit = false;
    if (g->uid != 0) {
        for (const auto & e : fast_scan_cache) {
            if (e.uid == g->uid && e.n_nodes == g->n_nodes &&
                e.first_node == first_nd && e.last_node == last_nd) {
                fse = e;
                cache_hit = true;
                break;
            }
        }
    }
    if (!cache_hit) {
        axera_timer fscan_t("fast_graph_scan");
        fse.uid = g->uid;
        fse.n_nodes = g->n_nodes;
        fse.first_node = first_nd;
        fse.last_node = last_nd;
        auto check_t = [&](ggml_tensor * x) {
            if (!x || !x->name[0]) return;
            const std::string_view sv = q38f_base_name(x->name);
            if (sv.empty()) return;
            switch (sv[0]) {
                case 'r':
                    if (!fse.logits && sv == "result_output") fse.logits = x;
                    break;
                case 'i':
                    if (!fse.inp_pos && sv == "inp_pos") fse.inp_pos = x;
                    else if (!fse.itok && sv == "inp_tokens") fse.itok = x;
                    else if (!fse.mixed_embd && sv == "inp_mixed_embd") fse.mixed_embd = x;
                    else if (!fse.mixed_slots && sv == "inp_mixed_slots") fse.mixed_slots = x;
                    else if (!fse.mixed_toks && sv == "inp_mixed_tokens") fse.mixed_toks = x;
                    break;
                case 'm':
                    if (!fse.embd && sv == "model.input_embed") fse.embd = x;
                    break;
                case 'a':
                    if (!fse.k_idxs && sv == "attn_inp_k_idxs") fse.k_idxs = x;
                    else if (!fse.kqm && sv == "attn_inp_kq_mask") fse.kqm = x;
                    break;
                case 'o':
                    if (!fse.out_ids && sv == "out_ids") fse.out_ids = x;
                    break;
                case 'b':
                    if (!fse.anchor && sv == "blk.0.hc_attn_norm.weight") fse.anchor = x;
                    break;
                default:
                    break;
            }
        };
        auto scan_range = [&](int lo, int hi) {
            for (int i = lo; i < hi; ++i) {
                ggml_tensor * node = g->nodes[i];
                check_t(node);
                for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
                    check_t(node->src[s]);
                    for (ggml_tensor * v = node->src[s]->view_src; v; v = v->view_src) {
                        check_t(v);
                    }
                }
            }
        };
        // Embeddings & layer 0..3 QSA inputs live near head; result_output/out_ids live near tail
        const int head_end = std::min(640, g->n_nodes);
        const int tail_beg = std::max(head_end, g->n_nodes - 128);
        scan_range(0, head_end);
        if (tail_beg < g->n_nodes) {
            scan_range(tail_beg, g->n_nodes);
        }
        const bool need_mixed = fse.embd && fse.embd->op == GGML_OP_SET_ROWS &&
            (!fse.mixed_embd || !fse.mixed_slots || !fse.mixed_toks);
        const bool need_itok = !fse.itok && (!fse.embd || fse.embd->op != GGML_OP_NONE);
        if (head_end < tail_beg &&
            (!fse.logits || !fse.inp_pos || need_itok || !fse.embd || !fse.anchor || need_mixed)) {
            scan_range(head_end, tail_beg);
        }
        if (g->uid != 0 && fse.logits && fse.inp_pos && fse.embd && (fse.itok || fse.embd->op == GGML_OP_NONE)) {
            if (fast_scan_cache.size() >= 16) {
                fast_scan_cache.erase(fast_scan_cache.begin());
            }
            fast_scan_cache.push_back(fse);
        }
    }

    ggml_tensor * logits       = fse.logits;
    ggml_tensor * inp_pos      = fse.inp_pos;
    ggml_tensor * itok         = fse.itok;
    ggml_tensor * embd         = fse.embd;
    const ggml_tensor * k_idxs = fse.k_idxs;
    const ggml_tensor * kqm    = fse.kqm;
    if (!logits || !inp_pos || !embd || (!itok && embd->op != GGML_OP_NONE)) {
        GGML_LOG_ERROR("axera qwen38_flash: a graph of %d nodes without result_output/inp_pos/inp_tokens/"
                       "model.input_embed (-ngl 99?)\n", g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    if (fse.anchor && bound_anchor && fse.anchor->data != bound_anchor) {
        GGML_LOG_ERROR("axera qwen38_flash: graph anchor mismatch (expected %p, got %p)\n",
                       bound_anchor, fse.anchor->data);
        return GGML_STATUS_FAILED;
    }
    const int T = itok ? (int) itok->ne[0] : (int) embd->ne[1];
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && logits->ne[0] == VOCAB && T > 0);
    if (k_idxs) {
        GGML_ASSERT(k_idxs->ne[0] == T);
    }
    p4_buf.clear();
    llm_positions(inp_pos, T, p4_buf);

    // the rows: token ids, or (an image's rows) -1 and the embedding
    const bool embd_batch  = embd->op == GGML_OP_NONE;
    const bool mixed_batch = embd->op == GGML_OP_SET_ROWS;
    if (!embd_batch && !mixed_batch && embd->op != GGML_OP_GET_ROWS) {
        GGML_LOG_ERROR("axera qwen38_flash: model.input_embed is %s: not a token, embedding or mixed batch\n",
                       ggml_op_name(embd->op));
        return GGML_STATUS_FAILED;
    }
    row_tok_buf.resize((size_t) T);
    const ggml_tensor * esrc = nullptr;  // F32 [H, T] embeddings of the -1 rows
    if (embd_batch) {
        std::fill(row_tok_buf.begin(), row_tok_buf.end(), -1);
        esrc = embd;
    } else if (mixed_batch) {
        const ggml_tensor * me    = fse.mixed_embd;
        const ggml_tensor * slots_t = fse.mixed_slots;
        const ggml_tensor * ids   = fse.mixed_toks;
        if (!me || !slots_t || !ids || slots_t->type != GGML_TYPE_I64 || ids->type != GGML_TYPE_I32 ||
            slots_t->ne[0] != ids->ne[0] || slots_t->ne[0] > T) {
            GGML_LOG_ERROR("axera qwen38_flash: a mixed batch without its slots / token ids\n");
            return GGML_STATUS_FAILED;
        }
        std::fill(row_tok_buf.begin(), row_tok_buf.end(), -1);
        for (int64_t j = 0; j < slots_t->ne[0]; ++j) {
            const int64_t r = ((const int64_t *) slots_t->data)[j];
            GGML_ASSERT(r >= 0 && r < T);
            row_tok_buf[(size_t) r] = ((const int32_t *) ids->data)[j];
        }
        esrc = me;
    } else {
        memcpy(row_tok_buf.data(), itok->data, (size_t) T * sizeof(int32_t));
    }
    if (esrc && (esrc->type != GGML_TYPE_F32 || esrc->ne[0] != H || esrc->ne[1] != T)) {
        GGML_LOG_ERROR("axera qwen38_flash: image embeddings %s [%lld,%lld], expected F32 [%d,%d]\n",
                       ggml_type_name(esrc->type), (long long) esrc->ne[0], (long long) esrc->ne[1], H, T);
        return GGML_STATUS_FAILED;
    }
    const size_t need_xb = (size_t) T * XW;
    if (xb_buf.size() < need_xb) {
        xb_buf.resize(need_xb);
    }
    if (T == 1 && !esrc) {
        const int32_t tk = row_tok_buf[0];
        if (tk >= VOCAB) {
            GGML_ABORT("axera qwen38_flash: token id %d outside the vocabulary\n", tk);
        }
        memcpy(xb_buf.data(), &tk, sizeof(tk));
    } else {
        axera_host_pool().run(T, [&](int64_t r) {
            uint16_t *    row = xb_buf.data() + (size_t) r * XW;
            const int32_t tk  = row_tok_buf[(size_t) r];
            if (tk >= VOCAB) {
                GGML_ABORT("axera qwen38_flash: token id %d outside the vocabulary\n", tk);
            }
            memcpy(row, &tk, sizeof(tk));
            if (tk < 0) {
                ggml_fp32_to_bf16_row((const float *) ((const char *) esrc->data + (size_t) r * esrc->nb[1]),
                                      (ggml_bf16_t *) (row + 2), H);
            } else {
                memset(row + 2, 0, (size_t) H * sizeof(uint16_t));
            }
        });
    }
    batch_x = xb_buf.data();

    const int n_out = (int) logits->ne[1];
    out_rows_buf.clear();
    if (n_out == T) {
        for (int r = 0; r < n_out; ++r) {
            out_rows_buf.push_back(r);
        }
    } else {
        const ggml_tensor * out_ids = fse.out_ids;
        if (!out_ids || out_ids->type != GGML_TYPE_I32 || out_ids->ne[0] != n_out) {
            out_ids = nullptr;
            for (int i = 0; i < g->n_nodes && !out_ids; ++i) {
                const ggml_tensor * node = g->nodes[i];
                if (node->op == GGML_OP_GET_ROWS && node->src[1] && node->src[1]->type == GGML_TYPE_I32 &&
                    node->src[1]->ne[0] == n_out && node->src[0]->ne[1] == T) {
                    out_ids = node->src[1];
                }
            }
        }
        GGML_ASSERT(out_ids);
        const int32_t * ids = (const int32_t *) out_ids->data;
        for (int r = 0; r < n_out; ++r) {
            out_rows_buf.push_back(ids[r]);
        }
    }

    // =========================================================================
    // Multi-slot concurrent serving path (n_slots > 1):
    //   - Supports ragged mixed batches across up to 8 concurrent sequences
    //   - Routes 2..8 speculative verify slots -> single-pass Verify_8x4
    //   - Routes 2..8 plain decode slots       -> single-pass Batch8
    //   - Routes prefills / vision / S=1       -> per-slot sequential execution
    // =========================================================================
    if (n_slots > 1) {
        axera_timer tm("graph (multi-slot)");
        last_status = SEQ_OK;
        const bool mr = (inp_pos->ne[0] == (int64_t) T * 4);
        const int32_t * seq_ids = axera_ubatch_seq_ids(T);
        std::vector<slot_run> runs;
        for (int r = 0; r < T;) {
            const int sid = seq_ids ? std::clamp<int>(seq_ids[r], 0, n_slots - 1) : 0;
            int e = r + 1;
            if (seq_ids) {
                while (e < T && std::clamp<int>(seq_ids[e], 0, n_slots - 1) == sid) {
                    ++e;
                }
            } else {
                e = T;
            }
            runs.push_back({ sid, r, e - r });
            r = e;
        }
        std::vector<int> graph_to_out((size_t) T, -1);
        for (int oi = 0; oi < n_out; ++oi) {
            const int gr = out_rows_buf[(size_t) oi];
            if (gr >= 0 && gr < T) {
                graph_to_out[(size_t) gr] = oi;
            }
        }
        std::vector<int> slot_counts((size_t) n_slots, 0);
        for (const auto & rn : runs) {
            ++slot_counts[(size_t) rn.slot];
        }

        const bool is_warm = warmup_active() || dummy_active();
        const bool want_argmax = use_npu_argmax && argmax_wanted() && !is_warm;
        const bool batch_k_on = [] {
            const char * e = std::getenv("GGML_AXERA_Q38F_BATCH_KERNELS");
            return !e || !*e || std::atoi(e) != 0;
        }();
        const bool df2_4x8_ok = !is_warm && batch_k_on && df2.active && df2.ready &&
                                df2.has_verify_4x8 && q38f_4x8_enabled();
        const bool df2_8x4_ok = !is_warm && batch_k_on && df2.active && df2.ready &&
                                df2.has_verify_8x4 && q38f_8x4_enabled();
        const bool b8_ok = !is_warm && batch_k_on && b8.ready;

        std::vector<uint8_t> can_v48(runs.size(), 0);
        std::vector<uint8_t> can_v84(runs.size(), 0);
        std::vector<uint8_t> can_b8(runs.size(), 0);
        int n_v48_multi = 0;
        int n_v48_gt4   = 0;
        int n_v84_multi = 0;
        int n_v84_elig  = 0;
        int n_b8_elig   = 0;

        for (size_t ri = 0; ri < runs.size(); ++ri) {
            const auto & rn = runs[ri];
            if (slot_counts[(size_t) rn.slot] != 1) {
                continue;
            }
            bool run_img = false, run_nonunif = false;
            int run_n_out = 0;
            for (int k = 0; k < rn.len; ++k) {
                const int gr = rn.r0 + k;
                if (row_tok_buf[(size_t) gr] < 0) run_img = true;
                const size_t pb = (size_t) gr * 4;
                if (p4_buf[pb + 1] != p4_buf[pb] || p4_buf[pb + 2] != p4_buf[pb]) run_nonunif = true;
                if (graph_to_out[(size_t) gr] >= 0) ++run_n_out;
            }
            if (run_img || run_nonunif) {
                continue;
            }
            const bool is_act = (rn.slot == active_slot);
            const seqstate * sl_seq = is_act ? seq.get() : slots[(size_t) rn.slot].seq.get();
            const auto & sl_phist   = is_act ? pos_hist : slots[(size_t) rn.slot].pos_hist;
            const int64_t sl_vpos0  = is_act ? ver_pos0 : slots[(size_t) rn.slot].ver_pos0;
            const bool sl_last_mr   = is_act ? last_was_mrope : slots[(size_t) rn.slot].last_was_mrope;
            const int64_t sl_cell   = sl_seq->cell();
            int64_t sl_last_max = -1;
            if (sl_cell > 0 && sl_phist.size() >= (size_t) sl_cell * 4) {
                const size_t b = (size_t) (sl_cell - 1) * 4;
                sl_last_max = std::max({ (int64_t) sl_phist[b], (int64_t) sl_phist[b + 1], (int64_t) sl_phist[b + 2] });
            }
            const int32_t pos0 = p4_buf[(size_t) rn.r0 * 4];
            const bool slot_mr = mr && (sl_last_mr || (sl_cell > 0 && sl_last_max >= 0 && sl_last_max != sl_cell - 1));
            const auto route = qwen4exp_mtp::resolve_batch_route(
                slot_mr, false, false, (int64_t) pos0, sl_cell, sl_last_max,
                sl_seq->has_pending_verify(), sl_seq->pending_ver_c0(), sl_vpos0, sl_seq->pending_ver_T());
            bool route_ok = !route.invalid && route.c0 > 0 && route.c0 + rn.len <= seq_context &&
                            sl_seq->can_continue(route.c0, rn.len, true);
            if (route_ok && !route.mrope) {
                for (int k = 1; k < rn.len; ++k) {
                    if (p4_buf[(size_t) (rn.r0 + k) * 4] != pos0 + k) {
                        route_ok = false;
                        break;
                    }
                }
            }
            if (!route_ok) {
                continue;
            }
            if (df2_4x8_ok && rn.len >= 1 && rn.len <= 8 &&
                (rn.len == 1 || run_n_out == rn.len) &&
                (want_argmax || df2.has_lm_head32)) {
                can_v48[ri] = 1;
                if (rn.len >= 2) {
                    ++n_v48_multi;
                    if (rn.len > 4) {
                        ++n_v48_gt4;
                    }
                }
            }
            if (df2_8x4_ok && rn.len >= 1 && rn.len <= 4 &&
                (rn.len == 1 || run_n_out == rn.len) &&
                (want_argmax || df2.has_lm_head32)) {
                can_v84[ri] = 1;
                ++n_v84_elig;
                if (rn.len >= 2) {
                    ++n_v84_multi;
                }
            }
            if (b8_ok && rn.len == 1 && (want_argmax || b8.has_head8)) {
                can_b8[ri] = 1;
                ++n_b8_elig;
            }
        }

        std::vector<slot_run> v48_queue;
        std::vector<slot_run> v84_queue;
        std::vector<slot_run> b8_queue;
        std::vector<slot_run> seq_queue;
        // Routing policy:
        //   - NP=1 -> seq_queue (Verify8 1x8)
        //   - NP=2..4 (rn.len <= 8) -> Verify_4x8 (Mode 1); falls back to Verify_8x4 when 4x8 absent (Mode 2)
        //   - NP=5..8 (rn.len <= 4) -> single-pass Verify_8x4
        //   - Plain len==1 decode (>= 2 slots) -> Batch8 (piggybacked into Verify_4x8 / Verify_8x4 if total fits)
        const bool prefer_v84 = df2_8x4_ok && (n_v48_gt4 == 0) && (n_v84_multi > 0) &&
                                (!df2_4x8_ok || n_v84_elig >= 5);
        const bool use_b8_for_len1 = (n_b8_elig >= 2) &&
            (prefer_v84
                ? (n_v84_multi + n_b8_elig > MAX_SLOTS)
                : (n_v48_multi == 0 || (n_v48_multi + n_b8_elig > MAX_SLOTS_4X8)));
        for (size_t ri = 0; ri < runs.size(); ++ri) {
            if (use_b8_for_len1 && can_b8[ri]) {
                b8_queue.push_back(runs[ri]);
            } else if (prefer_v84 && can_v84[ri]) {
                v84_queue.push_back(runs[ri]);
            } else if (can_v48[ri]) {
                v48_queue.push_back(runs[ri]);
            } else if (can_v84[ri]) {
                v84_queue.push_back(runs[ri]);
            } else {
                seq_queue.push_back(runs[ri]);
            }
        }
        if (v48_queue.size() == 1) {
            seq_queue.push_back(v48_queue[0]);
            v48_queue.clear();
        }
        if (v84_queue.size() == 1) {
            seq_queue.push_back(v84_queue[0]);
            v84_queue.clear();
        }
        if (b8_queue.size() == 1) {
            seq_queue.push_back(b8_queue[0]);
            b8_queue.clear();
        }

        // Atomic NPU argmax sink across all queues (disable when suppress tokens active across multiple runs to avoid partial fallback)
        multi_argmax_sink sink;
        if (want_argmax && n_out > 0 && (!argmax_has_suppress() || runs.size() == 1)) {
            sink.active = true;
            sink.all_ok = true;
            sink.pids.assign((size_t) n_out, -1);
            sink.pvals.assign((size_t) n_out, 0.0f);
        }

        bool ok = true;
        // 1a) Execute Verify_4x8 chunks (S = 2..4, rn.len <= 8)
        for (size_t i = 0; i < v48_queue.size() && ok; ) {
            const size_t rem = v48_queue.size() - i;
            if (rem == 1) {
                seq_queue.push_back(v48_queue[i]);
                break;
            }
            const int S = (int) std::min<size_t>(MAX_SLOTS_4X8, rem);
            const ggml_status st = run_df2_verify_4x8_chunk(
                &v48_queue[i], S, row_tok_buf.data(), p4_buf.data(), mr,
                logits, graph_to_out.data(), &sink);
            if (st != GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            i += (size_t) S;
        }

        // 1b) Execute Verify_8x4 chunks (S = 2..8, rn.len <= 4)
        for (size_t i = 0; i < v84_queue.size() && ok; ) {
            const size_t rem = v84_queue.size() - i;
            if (rem == 1) {
                seq_queue.push_back(v84_queue[i]);
                break;
            }
            const int S = (int) std::min<size_t>(MAX_SLOTS, rem);
            const ggml_status st = run_df2_verify_8x4_chunk(
                &v84_queue[i], S, row_tok_buf.data(), p4_buf.data(), mr,
                logits, graph_to_out.data(), &sink);
            if (st != GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            i += (size_t) S;
        }

        // 2) Execute Batch8 plain decode chunks (B = 2..8)
        for (size_t i = 0; i < b8_queue.size() && ok; ) {
            const size_t rem = b8_queue.size() - i;
            if (rem == 1) {
                seq_queue.push_back(b8_queue[i]);
                break;
            }
            const int B = (int) std::min<size_t>(MAX_SLOTS, rem);
            const ggml_status st = run_batch8_decode_chunk(
                &b8_queue[i], B, row_tok_buf.data(), p4_buf.data(), mr,
                logits, graph_to_out.data(), &sink);
            if (st != GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            i += (size_t) B;
        }

        // 3) Pack concurrent page-aligned pure-text prefills in seq_queue into shared W1 MoE waves!
        if (ok && packed_prefill_ready && !is_warm && seq_queue.size() >= 2) {
            std::vector<int> sq_slot_cnt((size_t) n_slots, 0);
            for (const auto & rn : seq_queue) {
                if (rn.slot >= 0 && rn.slot < n_slots) {
                    ++sq_slot_cnt[(size_t) rn.slot];
                }
            }
            std::vector<uint8_t> can_pack(seq_queue.size(), 0);
            int n_pack_elig = 0;
            for (size_t i = 0; i < seq_queue.size(); ++i) {
                const auto & rn = seq_queue[i];
                if (rn.slot < 0 || rn.slot >= n_slots || sq_slot_cnt[(size_t) rn.slot] != 1) {
                    continue;
                }
                if (rn.len < 2 || rn.len > ROUND) {
                    continue;
                }
                bool elig = true;
                const int32_t pos0 = p4_buf[(size_t) rn.r0 * 4];
                for (int k = 0; k < rn.len; ++k) {
                    const int gr = rn.r0 + k;
                    if (row_tok_buf[(size_t) gr] < 0) {
                        elig = false;
                        break;
                    }
                    const size_t pb = (size_t) gr * 4;
                    if (p4_buf[pb] != pos0 + k || p4_buf[pb + 1] != p4_buf[pb] || p4_buf[pb + 2] != p4_buf[pb]) {
                        elig = false;
                        break;
                    }
                    // Only pack runs that request no logits or logits solely on their final token (never steal verify batches)
                    if (k < rn.len - 1 && graph_to_out[(size_t) gr] >= 0) {
                        elig = false;
                        break;
                    }
                }
                if (!elig) {
                    continue;
                }
                const bool is_act       = (rn.slot == active_slot);
                const seqstate * sl_seq = is_act ? seq.get() : slots[(size_t) rn.slot].seq.get();
                const auto & sl_phist   = is_act ? pos_hist : slots[(size_t) rn.slot].pos_hist;
                const int64_t sl_vpos0  = is_act ? ver_pos0 : slots[(size_t) rn.slot].ver_pos0;
                const bool sl_last_mr   = is_act ? last_was_mrope : slots[(size_t) rn.slot].last_was_mrope;
                const int64_t sl_cell   = sl_seq->cell();
                int64_t sl_last_max     = -1;
                if (sl_cell > 0 && sl_phist.size() >= (size_t) sl_cell * 4) {
                    const size_t b = (size_t) (sl_cell - 1) * 4;
                    sl_last_max = std::max({ (int64_t) sl_phist[b], (int64_t) sl_phist[b + 1], (int64_t) sl_phist[b + 2] });
                }
                const bool slot_mr = mr && (sl_last_mr || (sl_cell > 0 && sl_last_max >= 0 && sl_last_max != sl_cell - 1));
                if (slot_mr) {
                    continue;
                }
                const auto rt = qwen4exp_mtp::resolve_batch_route(
                    false, false, false, (int64_t) pos0, sl_cell, sl_last_max,
                    sl_seq->has_pending_verify(), sl_seq->pending_ver_c0(), sl_vpos0, sl_seq->pending_ver_T());
                if (rt.invalid || rt.mrope || rt.verify_rewind || (rt.c0 % PG) != 0) {
                    continue;
                }
                if (rt.c0 < 0 || rt.c0 + rn.len > seq_context) {
                    continue;
                }
                if (rt.c0 > 0 && !sl_seq->can_continue(rt.c0, rn.len, true)) {
                    continue;
                }
                can_pack[i] = 1;
                ++n_pack_elig;
            }
            if (n_pack_elig >= 2) {
                // Split multi-page partial runs (len > PG && len % PG != 0) into:
                //   Phase 1: full-page prefix [c0 .. lastp) -> saves exact page-boundary restart checkpoint at lastp
                //   Phase 2: 1-page partial tail [lastp .. end) -> records tail rows into cur at lastp (100% LCP hit)
                constexpr int MAX_PACK_PAGES = ROUND / PG;  // 16 pages = 4096 rows
                struct pack_entry {
                    slot_run orig;
                    slot_run head;
                    slot_run tail;
                };
                std::vector<slot_run>   leftover;
                std::vector<pack_entry> cur_wave;
                std::vector<slot_run>   phase2_tails;
                int cur_pages = 0;
                auto flush_phase1 = [&]() -> bool {
                    if (cur_wave.size() >= 2) {
                        std::vector<slot_run> runs1;
                        std::vector<int>      rem1;
                        runs1.reserve(cur_wave.size());
                        rem1.reserve(cur_wave.size());
                        for (const auto & e : cur_wave) {
                            runs1.push_back(e.head);
                            rem1.push_back(e.tail.len);
                        }
                        const ggml_status st = run_prefill_packed(runs1, logits, graph_to_out.data(), &sink, &rem1);
                        if (st == GGML_STATUS_SUCCESS) {
                            for (const auto & e : cur_wave) {
                                if (e.tail.len > 0) {
                                    phase2_tails.push_back(e.tail);
                                }
                            }
                        }
                        cur_wave.clear();
                        cur_pages = 0;
                        return st == GGML_STATUS_SUCCESS;
                    }
                    // Singleton cannot pack: push original unsplit run back to seq_queue (preserves seq_snap)
                    for (const auto & e : cur_wave) {
                        leftover.push_back(e.orig);
                    }
                    cur_wave.clear();
                    cur_pages = 0;
                    return true;
                };
                for (size_t i = 0; i < seq_queue.size() && ok; ++i) {
                    const slot_run & rn = seq_queue[i];
                    if (!can_pack[i]) {
                        leftover.push_back(rn);
                        continue;
                    }
                    pack_entry pe;
                    pe.orig = rn;
                    if (rn.len > PG && (rn.len % PG) != 0) {
                        const int full_len = (rn.len / PG) * PG;
                        pe.head = { rn.slot, rn.r0, full_len };
                        pe.tail = { rn.slot, rn.r0 + full_len, rn.len - full_len };
                    } else {
                        pe.head = rn;
                        pe.tail = { rn.slot, 0, 0 };
                    }
                    const int hp = (pe.head.len + PG - 1) / PG;
                    if (cur_pages + hp > MAX_PACK_PAGES && !cur_wave.empty()) {
                        if (!flush_phase1()) {
                            ok = false;
                            break;
                        }
                    }
                    cur_wave.push_back(pe);
                    cur_pages += hp;
                }
                if (ok && !flush_phase1()) {
                    ok = false;
                }
                if (ok && !phase2_tails.empty()) {
                    std::vector<slot_run> t_wave;
                    int t_pages = 0;
                    auto flush_phase2 = [&]() -> bool {
                        if (t_wave.size() >= 2) {
                            const ggml_status st = run_prefill_packed(t_wave, logits, graph_to_out.data(), &sink, nullptr);
                            t_wave.clear();
                            t_pages = 0;
                            return st == GGML_STATUS_SUCCESS;
                        }
                        for (const auto & x : t_wave) {
                            leftover.push_back(x);
                        }
                        t_wave.clear();
                        t_pages = 0;
                        return true;
                    };
                    for (const auto & trn : phase2_tails) {
                        if (t_pages + 1 > MAX_PACK_PAGES && !t_wave.empty()) {
                            if (!flush_phase2()) {
                                ok = false;
                                break;
                            }
                        }
                        t_wave.push_back(trn);
                        t_pages += 1;
                    }
                    if (ok && !flush_phase2()) {
                        ok = false;
                    }
                }
                seq_queue.swap(leftover);
            }
        }

        // 4) Execute remaining runs sequentially (prefills, vision/M-RoPE, S=1, duplicate-slot runs)
        for (const auto & rn : seq_queue) {
            if (!ok) break;
            switch_slot(rn.slot);
            bool run_img = false, run_nonunif = false;
            std::vector<int> run_src_rows, run_dst_rows;
            for (int k = 0; k < rn.len; ++k) {
                const int gr = rn.r0 + k;
                if (row_tok_buf[(size_t) gr] < 0) run_img = true;
                const size_t pb = (size_t) gr * 4;
                if (p4_buf[pb + 1] != p4_buf[pb] || p4_buf[pb + 2] != p4_buf[pb]) run_nonunif = true;
                if (graph_to_out[(size_t) gr] >= 0) {
                    run_src_rows.push_back(k);
                    run_dst_rows.push_back(graph_to_out[(size_t) gr]);
                }
            }
            const int64_t cur_cell = seq->cell();
            int64_t last_max_pos = -1;
            if (cur_cell > 0 && pos_hist.size() >= (size_t) cur_cell * 4) {
                const size_t b = (size_t) (cur_cell - 1) * 4;
                last_max_pos = std::max({ (int64_t) pos_hist[b], (int64_t) pos_hist[b + 1], (int64_t) pos_hist[b + 2] });
            }
            const int32_t pos0 = p4_buf[(size_t) rn.r0 * 4];
            const bool slot_mr = mr && (last_was_mrope || run_img || run_nonunif ||
                                        (cur_cell > 0 && last_max_pos >= 0 && last_max_pos != cur_cell - 1));
            const auto route = qwen4exp_mtp::resolve_batch_route(
                slot_mr, run_img, run_nonunif, (int64_t) pos0, cur_cell, last_max_pos,
                seq->has_pending_verify(), seq->pending_ver_c0(), ver_pos0, seq->pending_ver_T());
            if (route.invalid || route.c0 < 0 || route.c0 + rn.len > seq_context) {
                GGML_LOG_ERROR("axera qwen38_flash: invalid multi-slot batch slot=%d pos0=%d len=%d (cell=%lld last_max=%lld vpend=%d vc0=%lld vpos0=%lld)\n",
                               rn.slot, pos0, rn.len, (long long) cur_cell, (long long) last_max_pos,
                               (int) seq->has_pending_verify(), (long long) seq->pending_ver_c0(), (long long) ver_pos0);
                last_status = SEQ_MISS;
                ok = false;
                break;
            }
            const int64_t c0 = route.c0;
            df2.prompt_end_cell = c0 + rn.len + df2.prefill_rem_after;

            const uint16_t * rx_base = xb_buf.data() + (size_t) rn.r0 * XW;
            const int32_t  * rp_base = p4_buf.data() + (size_t) rn.r0 * 4;
            auto feed_run = [&](int off, int n) {
                const seq_status st = seq->feed(c0 + off, n, rx_base + (size_t) off * XW, rp_base + (size_t) off * 4);
                if (st != SEQ_OK) {
                    last_status = st;
                    GGML_LOG_ERROR("axera qwen38_flash (slot=%d): %s\n", rn.slot, seq->why());
                }
                return st == SEQ_OK;
            };

            const bool try_df2_v8 = df2.active && !run_img && !is_warm &&
                                    rn.len >= 2 && rn.len <= q38fn_dflash2::DF2_BLOCK_SIZE &&
                                    c0 > 0 && c0 + q38fn_dflash2::DF2_BLOCK_SIZE <= seq_context;
            if (try_df2_v8) {
                if (!df2.ready) {
                    ensure_df2_ready();
                }
                if (df2.ready) {
                    ok = feed_run(0, rn.len);
                    if (ok && !run_src_rows.empty()) {
                        if (last_from_v8) {
                            publish_v8_mapped(logits, run_src_rows.data(), run_dst_rows.data(),
                                              (int) run_src_rows.size(), &sink);
                        } else {
                            for (size_t oi = 0; oi < run_src_rows.size(); ++oi) {
                                if (run_src_rows[oi] == rn.len - 1) {
                                    publish_one_to(logits, run_dst_rows[oi], &sink);
                                }
                            }
                        }
                    }
                } else {
                    ok = false;
                }
            } else {
                int done = 0;
                for (size_t oi = 0; oi < run_src_rows.size() && ok; ++oi) {
                    const int r = run_src_rows[oi];
                    if (r == rn.len - 1) {
                        continue;
                    }
                    ok = (r <= done || feed_run(done, r - done)) && feed_run(r, 1);
                    if (ok) {
                        publish_one_to(logits, run_dst_rows[oi], &sink);
                        done = r + 1;
                    }
                }
                if (ok && done < rn.len) {
                    ok = feed_run(done, rn.len - done);
                    for (size_t oi = 0; oi < run_src_rows.size() && ok; ++oi) {
                        if (run_src_rows[oi] == rn.len - 1) {
                            publish_one_to(logits, run_dst_rows[oi], &sink);
                        }
                    }
                }
            }
            if (ok) {
                last_was_mrope = route.mrope;
            }
            df2.prefill_rem_after = 0;
            df2.prompt_end_cell   = -1;
        }

        batch_x = nullptr;
        if (!ok) {
            return GGML_STATUS_FAILED;
        }
        if (sink.active && sink.all_ok && sink.filled == n_out && n_out > 0) {
            if (argmax_publish(sink.pids.data(), sink.pvals.data(), n_out, logits->data, (size_t) logits->nb[1])) {
                if (ggml_backend_buffer_is_axera(logits->buffer)) {
                    auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                    ctx->clean_p     = logits->data;
                    ctx->clean_n     = (size_t) n_out * (size_t) logits->nb[1];
                    ctx->clean_epoch = axera_graph_epoch;
                }
            }
        }
        if (g->n_nodes > 0 && g->nodes[g->n_nodes - 1] != logits) {
            names.of(g);
            output_head::after(g, names);
        }
        if (is_warm) {
            const int prev = active_slot;
            for (const auto & rn : runs) {
                switch_slot(rn.slot);
                seq->forget();
                seq_state_load(nullptr);
                release_slot_pages(0);
                pos_hist.clear();
                ver_pos0       = -1;
                last_was_mrope = false;
            }
            switch_slot(prev);
        }
        return GGML_STATUS_SUCCESS;
    }

    // =========================================================================
    // Single-slot fast path (n_slots == 1): full graph (kv_view) or 14-node stub graph
    // =========================================================================
    const bool mr = (inp_pos->ne[0] == (int64_t) T * 4);
    bool run_img = (esrc != nullptr);
    bool run_nonunif = false;
    for (int k = 0; k < T; ++k) {
        if (row_tok_buf[(size_t) k] < 0) run_img = true;
        const size_t pb = (size_t) k * 4;
        if (p4_buf[pb + 1] != p4_buf[pb] || p4_buf[pb + 2] != p4_buf[pb]) run_nonunif = true;
    }
    int64_t c0 = 0;
    bool    resolved_mrope = false;
    if (k_idxs && kqm) {
        const kv_view kv(k_idxs, kqm, man.context, PG);
        if (!llm_one_sequence(kv, T, "qwen38_flash")) {
            batch_x = nullptr;
            return GGML_STATUS_FAILED;
        }
        c0 = kv.cell_of(0);
        resolved_mrope = mr && (run_img || run_nonunif || c0 != (int64_t) p4_buf[0]);
    } else {
        const int64_t cur_cell = seq->cell();
        int64_t last_max_pos = -1;
        if (cur_cell > 0 && pos_hist.size() >= (size_t) cur_cell * 4) {
            const size_t b = (size_t) (cur_cell - 1) * 4;
            last_max_pos = std::max({ (int64_t) pos_hist[b], (int64_t) pos_hist[b + 1], (int64_t) pos_hist[b + 2] });
        }
        const int32_t pos0 = p4_buf[0];
        const bool slot_mr = mr && (last_was_mrope || run_img || run_nonunif ||
                                    (cur_cell > 0 && last_max_pos >= 0 && last_max_pos != cur_cell - 1));
        const auto route = qwen4exp_mtp::resolve_batch_route(
            slot_mr, run_img, run_nonunif, (int64_t) pos0, cur_cell, last_max_pos,
            seq->has_pending_verify(), seq->pending_ver_c0(), ver_pos0, seq->pending_ver_T());
        if (route.invalid || route.c0 < 0 || route.c0 + T > man.context) {
            GGML_LOG_ERROR("axera qwen38_flash: invalid stub batch pos0=%d T=%d (cell=%lld last_max=%lld vpend=%d vc0=%lld vpos0=%lld)\n",
                           pos0, T, (long long) cur_cell, (long long) last_max_pos,
                           (int) seq->has_pending_verify(), (long long) seq->pending_ver_c0(), (long long) ver_pos0);
            last_status = SEQ_MISS;
            batch_x = nullptr;
            return GGML_STATUS_FAILED;
        }
        if (!route.mrope) {
            for (int k = 1; k < T; ++k) {
                if (p4_buf[(size_t) k * 4] != pos0 + k) {
                    GGML_LOG_ERROR("axera qwen38_flash: non-consecutive positions (%d, %d) in stub batch\n",
                                   pos0, p4_buf[(size_t) k * 4]);
                    last_status = SEQ_MISS;
                    batch_x = nullptr;
                    return GGML_STATUS_FAILED;
                }
            }
        }
        c0 = route.c0;
        resolved_mrope = route.mrope;
    }
    axera_timer tm(T > 1 ? "graph (prompt)" : "graph (decode)");
    last_status = SEQ_OK;
    df2.prompt_end_cell = c0 + T + df2.prefill_rem_after;
    auto feed = [&](int r0, int n) {
        const seq_status st = seq->feed(c0 + r0, n, xb_buf.data() + (size_t) r0 * XW, p4_buf.data() + (size_t) r0 * 4);
        if (st != SEQ_OK) {
            last_status = st;
            GGML_LOG_ERROR("axera qwen38_flash: %s\n", seq->why());
        }
        return st == SEQ_OK;
    };
    bool ok = true;
    // Direct NPU DFlash2 speculative verify fast path: run all T <= 8 rows in ONE fused Verify8 call!
    const bool try_df2_v8 = df2.active && !esrc && !warmup_active() && !dummy_active() &&
                            T >= 2 && T <= q38fn_dflash2::DF2_BLOCK_SIZE &&
                            c0 > 0 && c0 + q38fn_dflash2::DF2_BLOCK_SIZE <= man.context;
    if (try_df2_v8) {
        if (!df2.ready) {
            ensure_df2_ready();
        }
        if (df2.ready) {
            ok = feed(0, T);
            if (ok) {
                if (last_from_v8) {
                    publish_v8(logits, out_rows_buf, n_out);
                } else {
                    // Fallback if seqstate rewound through pages instead of run_verify
                    for (int oi = 0; oi < n_out; ++oi) {
                        if (out_rows_buf[(size_t) oi] == T - 1) {
                            publish(logits, oi, n_out);
                        }
                    }
                }
            }
        } else {
            ok = false;
        }
    } else {
        // Every row's logits but the last come from the decode kernel, one row at a time (the prefill head reads one row).
        int done = 0;
        for (int oi = 0; oi < n_out && ok; ++oi) {
            const int r = out_rows_buf[(size_t) oi];
            if (r == T - 1) {
                continue;
            }
            ok = (r <= done || feed(done, r - done)) && feed(r, 1);
            if (ok) {
                publish(logits, oi, n_out);
                done = r + 1;
            }
        }
        if (ok && done < T) {
            ok = feed(done, T - done);
            for (int oi = 0; oi < n_out && ok; ++oi) {
                if (out_rows_buf[(size_t) oi] == T - 1) {
                    publish(logits, oi, n_out);
                }
            }
        }
    }
    df2.prefill_rem_after = 0;
    df2.prompt_end_cell   = -1;
    batch_x = nullptr;
    if (!ok) {
        return GGML_STATUS_FAILED;
    }
    last_was_mrope = resolved_mrope;
    if (g->n_nodes > 0 && g->nodes[g->n_nodes - 1] != logits) {
        names.of(g);
        output_head::after(g, names);
    }
    if (warmup_active() || dummy_active()) {  // its state is not a sequence's
        seq->forget();
        seq_state_load(nullptr);
        pos_hist.clear();
        ver_pos0       = -1;
        last_was_mrope = false;
    }
    return GGML_STATUS_SUCCESS;
}

// llama.cpp's sequence state: the KV pages, seqstate's restart points, the token history
struct q38f_pools final : kv_pools {
    std::vector<std::pair<const axera_cmm *, size_t>> p;  // block, offset of page 0
    std::vector<size_t>                               pb;
    const std::vector<int32_t> *                      phys_pages = nullptr;
    bool                                              identity   = true;
    size_t    count() const override { return p.size(); }
    uint8_t * pages(size_t i) override { return (uint8_t *) (*p[i].first)->vir + p[i].second; }
    size_t    page_b(size_t i) const override { return pb[i]; }
    void      to_host(size_t i, size_t n) override { (*p[i].first)->invalidate(pages(i), n); }
    void      to_npu(size_t i, size_t n) override { (*p[i].first)->flush(pages(i), n); }
    bool      is_identity() const override { return identity; }
    int32_t   phys_page(size_t lp) const override {
        if (identity || !phys_pages) {
            return (int32_t) lp;
        }
        return lp < phys_pages->size() ? (*phys_pages)[lp] : -1;
    }
    void      to_host_slice(size_t i, size_t off, size_t n) override {
        (*p[i].first)->invalidate(pages(i) + off, n);
    }
    void      to_npu_slice(size_t i, size_t off, size_t n) override {
        (*p[i].first)->flush(pages(i) + off, n);
    }
};

static kv_state_format q38f_format(int64_t cells) {
    kv_state_format f;
    f.magic   = "AXQ38F";
    f.version = 1;
    f.pages   = QPAGES;
    f.pg      = PG;
    f.cells   = cells;
    return f;
}

static q38f_pools q38f_pools_of(const axera_cmm & cache, const axera_cmm & index, const axera_cmm & raw,
                                const std::vector<int32_t> * phys_pages, bool identity) {
    q38f_pools p;
    p.phys_pages = phys_pages;
    p.identity   = identity;
    for (const axera_cmm * c : { &cache, &index, &raw }) {
        const size_t pg = (*c)->size / ((size_t) NQ * QPAGES);
        for (int l = 0; l < NQ; ++l) {
            p.p.push_back({ c, (size_t) l * QPAGES * pg });
            p.pb.push_back(pg);
        }
    }
    return p;
}

size_t qwen38_flash::tail_size(bool partial) const {
    (void) partial;
    return sizeof(int64_t) + (size_t) std::max<int64_t>(0, seq->cell()) * sizeof(int32_t);
}

void qwen38_flash::tail_write(uint8_t * dst, bool partial) const {
    (void) partial;
    const int64_t n = std::max<int64_t>(0, seq->cell());
    memcpy(dst, &n, sizeof(n));
    memcpy(dst + sizeof(n), hist.data(), (size_t) n * sizeof(int32_t));
}

bool qwen38_flash::tail_check(const uint8_t * src, size_t n, bool partial, int64_t cells) const {
    (void) partial;
    int64_t c;
    if (n < sizeof(c)) {
        return false;
    }
    memcpy(&c, src, sizeof(c));
    return c >= 0 && c <= cells && n == sizeof(c) + (size_t) c * sizeof(int32_t);
}

void qwen38_flash::tail_read(const uint8_t * src, size_t n) {
    (void) n;
    int64_t c;
    memcpy(&c, src, sizeof(c));
    memcpy(hist.data(), src + sizeof(c), (size_t) c * sizeof(int32_t));
    if (pos_hist.size() < (size_t) c * 4) {
        const size_t old_cells = pos_hist.size() / 4;
        pos_hist.resize((size_t) c * 4);
        for (int64_t i = (int64_t) old_cells; i < c; ++i) {
            for (int a = 0; a < 4; ++a) {
                pos_hist[(size_t) i * 4 + (size_t) a] = (int32_t) i;
            }
        }
    } else {
        pos_hist.resize((size_t) c * 4);
    }
}

void qwen38_flash::state_commit(int64_t n_cells) {
    if (!inited) {
        return;
    }
    struct slot_restore {
        qwen38_flash * self;
        int prev;
        ~slot_restore() { if (self->n_slots > 1) self->switch_slot(prev); }
    } sr{ this, active_slot };
    if (n_slots > 1) {
        switch_slot(std::clamp<int>(axera_state_seq_id(), 0, n_slots - 1));
    }
    if (!seq || !seq->has_pending_verify()) {
        return;
    }
    const int64_t vc0 = seq->pending_ver_c0();
    const int     vT  = seq->pending_ver_T();
    int64_t target_c  = -1;
    if (ver_pos0 >= 0 && n_cells > ver_pos0 && n_cells <= ver_pos0 + vT) {
        target_c = vc0 + (n_cells - ver_pos0);
    } else if (n_cells > vc0 && n_cells <= vc0 + vT) {
        target_c = n_cells;
    }
    if (target_c > vc0 && target_c <= vc0 + vT) {
        seq->commit_external_prepare(target_c);
        flush_df2_gdn_deltas();
    }
}

size_t qwen38_flash::state_size(uint32_t flags) const {
    if (!inited) {
        return 0;
    }
    const bool partial = (flags & state_flags_partial_only) != 0;
    const int64_t fmt_cells = n_slots > 1 ? seq_context : man.context;
    if (n_slots > 1) {
        const int sid = std::clamp<int>(axera_state_seq_id(), 0, n_slots - 1);
        if (sid != active_slot) {
            const slot_ctx & sl = slots[(size_t) sid];
            q38f_pools p = q38f_pools_of(CACHE, INDEX, RAW, &sl.phys_pages, false);
            struct slot_tail_size final : kv_tail {
                int64_t c = 0;
                size_t tail_size(bool) const override { return sizeof(int64_t) + (size_t) std::max<int64_t>(0, c) * sizeof(int32_t); }
                void   tail_write(uint8_t *, bool) const override {}
                bool   tail_check(const uint8_t *, size_t, bool, int64_t) const override { return false; }
                void   tail_read(const uint8_t *, size_t) override {}
            } st;
            st.c = sl.seq->cell();
            return kv_state_size(q38f_format(fmt_cells), p, *sl.seq, partial, &st);
        }
    }
    q38f_pools p = q38f_pools_of(CACHE, INDEX, RAW, &cur_phys_pages, n_slots <= 1);
    return kv_state_size(q38f_format(fmt_cells), p, *seq, partial, this);
}

size_t qwen38_flash::state_write(void * dst, size_t size, uint32_t flags) {
    if (!inited) {
        return 0;
    }
    struct slot_restore {
        qwen38_flash * self;
        int prev;
        ~slot_restore() { if (self->n_slots > 1) self->switch_slot(prev); }
    } sr{ this, active_slot };
    if (n_slots > 1) {
        switch_slot(std::clamp<int>(axera_state_seq_id(), 0, n_slots - 1));
    }
    const int64_t fmt_cells = n_slots > 1 ? seq_context : man.context;
    q38f_pools p = q38f_pools_of(CACHE, INDEX, RAW, &cur_phys_pages, n_slots <= 1);
    return kv_state_write(q38f_format(fmt_cells), p, *seq, dst, size, flags & state_flags_partial_only, this);
}

size_t qwen38_flash::state_read(const void * src, size_t size, uint32_t flags) {
    if (!inited) {
        return 0;
    }
    struct slot_restore {
        qwen38_flash * self;
        int prev;
        ~slot_restore() { if (self->n_slots > 1) self->switch_slot(prev); }
    } sr{ this, active_slot };
    if (n_slots > 1) {
        switch_slot(std::clamp<int>(axera_state_seq_id(), 0, n_slots - 1));
    }
    const bool partial = (flags & state_flags_partial_only) != 0;
    const int64_t fmt_cells = n_slots > 1 ? seq_context : man.context;
    const kv_state_format fmt = q38f_format(fmt_cells);
    const int64_t target_cell = kv_state_peek_cell(fmt, src, size);
    if (target_cell < 0) {
        return 0;
    }
    if (n_slots > 1 && !partial) {
        release_slot_pages(0);
        if (target_cell > 0 && !ensure_slot_pages(target_cell)) {
            return 0;
        }
    }
    q38f_pools p = q38f_pools_of(CACHE, INDEX, RAW, &cur_phys_pages, n_slots <= 1);
    const size_t ret = kv_state_read(fmt, p, *seq, src, size, partial, this);
    if (ret > 0) {
        if (n_slots > 1 && partial) {
            release_slot_pages(std::max<int64_t>(PG, target_cell));
        }
        ver_pos0               = -1;
        last_was_mrope         = false;
        df2.use_cpu_v8_out     = false;
        df2.defer_commit_valid = false;
        if (partial) {
            int32_t restored_pos_from = (int32_t) target_cell;
            if (target_cell > 0 && pos_hist.size() >= (size_t) target_cell * 4) {
                const size_t b0 = (size_t) (target_cell - 1) * 4;
                restored_pos_from = std::max({ pos_hist[b0], pos_hist[b0 + 1], pos_hist[b0 + 2] }) + 1;
            }
            if (df2.ready) {
                df2_trim_from(restored_pos_from);
            }
            df2.pending_nprev   = 0;
            df2.pending_prev_c0 = 0;
            df2.ver_pending_c0  = -1;
            df2.ver_pending_n   = 0;
            df2.last_v8_rows    = 0;
            df2.accept_ctx_n    = 0;
            df2.tail_ctx_pos.clear();
            df2.tail_ctx_raw.clear();
        } else {
            reset_df2_state();
        }
    }
    return ret;
}

}  // namespace

std::shared_ptr<model> make_qwen38_flash(const manifest & m) {
    return std::make_shared<qwen38_flash>(m);
}

bool qwen38_flash_stub_ok(const void * anchor_data) {
    static const bool enabled = [] {
        if (const char * e = std::getenv("GGML_AXERA_Q38F_STUB"); e && *e) {
            return std::atoi(e) != 0;
        }
        if (const char * e = std::getenv("GGML_AXERA_Q4E_STUB"); e && *e) {
            return std::atoi(e) != 0;
        }
        return true;
    }();
    return enabled && anchor_data != nullptr &&
           g_qwen38_flash_bound_anchor.load(std::memory_order_acquire) == anchor_data;
}

}  // namespace axera

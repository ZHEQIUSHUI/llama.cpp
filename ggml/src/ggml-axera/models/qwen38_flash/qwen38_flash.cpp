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
#include "../../core/argmax_state.h"
#include "../../core/kv_state.h"
#include "../../core/seqstate.h"
#include "../../ops/llm.h"
#include "../../ops/ops.h"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace axera {
namespace {

constexpr int PG = 256, ROUND = 4096, H = 2560, BR = 4, VOCAB = 248320, NL = 48, NQ = 12, NG = 36;
constexpr int QPAGES = 1024;            // pages per QSA layer (the decode kernel's page_capacity)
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
    explicit qwen38_flash(const manifest & m) : man(m) {}
    ~qwen38_flash() override {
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
    int         last_state_status() const override { return last_status; }

    // seq_model
    seq_caps seq_get_caps() const override;
    void     seq_state_save(uint8_t * dst) override;
    void     seq_state_load(const uint8_t * src) override;
    bool     seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) override;
    bool     seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) override;
    void     seq_rows(int batch_row0, int n, uint16_t * dst) override;

    // kv_tail: the token history (the n-gram hash reads the two cells before a restart point)
    size_t tail_size(bool partial) const override;
    void   tail_write(uint8_t * dst, bool partial) const override;
    bool   tail_check(const uint8_t * src, size_t n, bool partial, int64_t cells) const override;
    void   tail_read(const uint8_t * src, size_t n) override;

  private:
    const manifest & man;
    graph_names      names;
    bool             inited = false;
    int              last_status = 0;

    // weights: one CMM block per file of bind.json
    std::vector<axera_cmm> files;
    nlohmann::json         bind;

    // state
    axera_cmm GST, GQ, GK, GV, PST, CACHE, INDEX, RAW;
    size_t    gst_b = 0, gq_b = 0, gk_b = 0, gv_b = 0;  // one GDN layer's
    size_t    cache_pg = 0, index_pg = 0, raw_pg = 0;    // one QSA page's
    std::vector<axera_cmm> pool_blocks;                   // (views for kv_state)
    // decode
    axera_cmm DEC_DYN, PAGES, HB, LOGITS, NEXT;
    size_t    tok1_off = 0, pos1_off = 0, ind1_off = 0, pemb1_off = 0;
    size_t    tok1_b = 0, pos1_b = 0, ind1_b = 0, pemb1_b = 0;
    iov       dec_in, dec_out;
    // the rotary tables the kernels read, by cell: a cell's row holds its (M-RoPE) position's rotation, a block's
    // (four cells) the rotation of its first cell; text cells are the static table's rows
    axera_cmm            COSD, SIND, BCOSD, BSIND;
    const uint16_t *     cos0 = nullptr, * sin0 = nullptr;  // the static tables (rope.bin) by position
    std::vector<int32_t> rope_pos_cache;  // cached uniform position per cell (-1: multi-axis M-RoPE)
    // prefill
    axera_cmm ACT[2], TOKR, POSR, QO, GIND, KVL, QIND, EMB, GRWS, MMIX, MINJ, MBR, HSCR, HLOG, HTOK;

    // CPU-only cached CMM hot-row cache for 54 GiB SSD-backed n-gram PLE table (stores pre-dequantized BF16 rows)
    static constexpr size_t PLE_LOCK_STRIPES = 4096;
    axera_cmm               ple_cmm_buf;
    uint16_t *              ple_cmm_data  = nullptr;
    uint32_t *              ple_cmm_tags  = nullptr;
    size_t                  ple_cmm_slots = 0;
    size_t                  ple_cmm_mask  = 0;
    std::array<std::atomic_flag, PLE_LOCK_STRIPES> ple_cmm_locks{};
    std::atomic<uint64_t>   ple_cmm_hits{ 0 };
    std::atomic<uint64_t>   ple_cmm_misses{ 0 };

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
    call                head_call;

    // n-gram
    ngram_cfg            ng;
    const ggml_tensor *  ple_table = nullptr;
    const uint8_t *      ple_data  = nullptr;
    size_t               ple_row_b = 0;
    int                  ple_row   = 160;
    std::vector<int32_t> hist;  // token of every cell written so far
    std::vector<ggml_bf16_t> embrow;

    std::unique_ptr<seqstate> seq;
    const uint16_t * batch_x = nullptr;  // the current batch's rows (seq_rows)
    float           last_scale = 1.0f;
    bool            last_from_head = false;

    void   init(const std::map<std::string, ggml_tensor *> & t);
    void   load_files();
    void   bind_weights(const std::string & role, int inst, const kernel & k, iov & in,
                        const std::map<std::string, AX_ENGINE_IO_BUFFER_T> & rt);
    AX_ENGINE_IO_BUFFER_T io(const axera_cmm & c, size_t off, size_t n) const {
        GGML_ASSERT(off + n <= c->size);
        return axera_io(c.get(), (char *) c->vir + off, n);
    }
    void   ngram_rows(int64_t c0, int n, ggml_bf16_t * dst);
    void   ngram_row_one(int64_t row, ggml_bf16_t * o);
    void   init_ple_cmm_cache();
    void   round(int64_t s, int rows_valid, int set, bool head, const uint16_t * x);
    void   rope_rows(int64_t c0, int n, const int32_t * p4);
    void   publish(ggml_tensor * logits, int graph_row, int n_out);
    size_t image_bytes() const { return GST->size + GQ->size + GK->size + GV->size + PST->size; }
};

void qwen38_flash::load_files() {
    std::ifstream bf(man.dir + "/bind.json");
    if (!bf.good()) {
        GGML_ABORT("axera qwen38_flash: cannot read %s/bind.json\n", man.dir.c_str());
    }
    bind = nlohmann::json::parse(bf);
    axera_timer tl("init: weight files");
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
    load_files();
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
    // the state, in the decode kernel's layouts
    GST   = axera_cmm_alloc(bytes_of(dk, "gdn_state_in"));
    GQ    = axera_cmm_alloc(bytes_of(dk, "gdn_q_conv_state_in"));
    GK    = axera_cmm_alloc(bytes_of(dk, "gdn_k_conv_state_in"));
    GV    = axera_cmm_alloc(bytes_of(dk, "gdn_v_conv_state_in"));
    PST   = axera_cmm_alloc(bytes_of(dk, "ple_state"));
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
        dec_out.clear();
        for (const io_desc & d : dk.desc->out) {
            dec_out.push_back(d.name == "output" ? axera_io(LOGITS, d.bytes) : axera_io(NEXT, d.bytes));
        }
    }

    // prefill buffers (the 4096-row round's sizes; a 256-row round uses their first rows)
    const kernel & gk = man.get("gdn");
    const kernel & mk = man.get("moe_gdn");
    const kernel & hk = man.get("head");
    for (auto & a : ACT) {
        a = axera_cmm_alloc((size_t) ROUND * ROW_B);
    }
    TOKR = axera_cmm_alloc((size_t) ROUND * sizeof(int32_t));
    POSR = axera_cmm_alloc((size_t) ROUND * sizeof(int32_t));
    QO   = axera_cmm_alloc(2 * sizeof(int32_t));
    GIND = axera_cmm_alloc(2 * sizeof(int32_t));
    KVL  = axera_cmm_alloc(sizeof(int32_t));
    QIND = axera_cmm_alloc(2 * sizeof(int32_t));
    EMB  = axera_cmm_alloc((size_t) ROUND * H * sizeof(ggml_bf16_t));
    GRWS = axera_cmm_alloc(bytes_of(gk, "gr_mixed_workspace"));
    MMIX = axera_cmm_alloc(bytes_of(mk, "gr_mixed"));
    MINJ = axera_cmm_alloc(bytes_of(mk, "gr_injection"));
    MBR  = axera_cmm_alloc(bytes_of(mk, "gr_branch"));
    HSCR = axera_cmm_alloc(bytes_of(hk, "scratch"));
    HLOG = axera_cmm_alloc(hk.desc->out.at(hk.output("logits")).bytes);
    HTOK = axera_cmm_alloc(std::max<size_t>(64, hk.desc->out.at(hk.output("token")).bytes));

    // The chain: embed writes ACT[0]; layer 0 attention ACT[0] -> ACT[1], its MoE back to ACT[0]; the PLE
    // ACT[0] -> ACT[1]; layers 1 .. 47 attention ACT[1] -> ACT[0], MoE ACT[0] -> ACT[1]; the head reads ACT[1].
    auto build = [&](const std::string & key, const std::string & role, int set_rows) {
        const kernel &         k      = man.get(role);
        const auto &           layers = bind.at("roles").at(role).at("layers");
        std::vector<call> &    v      = calls[key];
        v.assign(layers.size(), {});
        for (size_t i = 0; i < layers.size(); ++i) {
            const int L   = layers[i].get<int>();
            const int src = L == 0 ? 0 : 1, oth = 1 - src;
            const int blk = L / 4, grow = blk * 3 + L % 4;
            const size_t rows = (size_t) set_rows;
            std::map<std::string, AX_ENGINE_IO_BUFFER_T> rt;
            const bool is_qsa = role.find("qsa") != std::string::npos && role.find("moe") == std::string::npos;
            const bool is_moe = role.find("moe") != std::string::npos;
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
                rt["x"]                  = io(ACT[src], 0, rows * ROW_B);
                rt["qo_indptr"]          = axera_io(QO);
                rt["indptr"]             = axera_io(GIND);
                rt["kv_last_page_len"]   = axera_io(KVL);
                rt["state_in"]           = io(GST, (size_t) grow * gst_b, gst_b);
                rt["q_conv_state_in"]    = io(GQ, (size_t) grow * gq_b, gq_b);
                rt["k_conv_state_in"]    = io(GK, (size_t) grow * gk_b, gk_b);
                rt["v_conv_state_in"]    = io(GV, (size_t) grow * gv_b, gv_b);
                rt["gr_mixed_workspace"] = io(GRWS, 0, bytes_of(k, "gr_mixed_workspace"));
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
                build(role, role, set);
            }
        }
        const std::string role = pre + "embed";
        const kernel &    k    = man.get(role);
        call &            ec   = embed_call[set];
        ec.k                   = &k;
        bind_weights(role, 0, k, ec.in, { { "token_ids", io(TOKR, 0, (size_t) set * sizeof(int32_t)) } });
        ec.out = { io(ACT[0], 0, (size_t) set * ROW_B) };
    }
    head_call.k = &hk;  // residual: the round's last row (bound per call)
    bind_weights("head", 0, hk, head_call.in,
                 { { "residual", io(ACT[1], 0, ROW_B) }, { "scratch", axera_io(HSCR) } });
    for (const io_desc & d : hk.desc->out) {
        head_call.out.push_back(d.name == "logits" ? axera_io(HLOG, d.bytes) : axera_io(HTOK, d.bytes));
    }

    hist.assign((size_t) man.context, 0);
    seq = std::make_unique<seqstate>(*this, seq_config_env(1, 0));
    if (const char * am = std::getenv("GGML_AXERA_Q38F_ARGMAX"); am && *am) {
        use_npu_argmax = std::atoi(am) != 0;
    }
    init_ple_cmm_cache();
    size_t wb = 0;
    for (const auto & f : files) {
        wb += f->size;
    }
    GGML_LOG_INFO("axera qwen38_flash: weights %.1f GiB, state %.2f GiB, ple_cmm_cache %.2f GiB (%zu slots), %lld cells\n",
                  wb / 1073741824.0,
                  (image_bytes() + CACHE->size + INDEX->size + RAW->size) / 1073741824.0,
                  ple_cmm_buf ? ple_cmm_buf->size / 1073741824.0 : 0.0,
                  ple_cmm_slots,
                  (long long) man.context);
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
    size_t cap_bytes = 0;
    const char * env = std::getenv("GGML_AXERA_Q38F_PLE_CMM_MIB");
    if (env && *env && std::strcmp(env, "auto") != 0) {
        const long mib = std::atol(env);
        if (mib <= 0) {
            return;
        }
        cap_bytes = (size_t) mib << 20;
    } else {
        // Auto-size hot-row cache from free CMM while leaving >= 22 GiB headroom for DFlash2 / multi-user
        if (free_cmm >= (size_t) 24 << 30) {
            cap_bytes = (size_t) 10400 << 20;  // fits 2^25 slots (10.125 GiB)
        } else if (free_cmm >= (size_t) 12 << 30) {
            cap_bytes = (size_t) 5250 << 20;   // fits 2^24 slots (5.0625 GiB)
        } else {
            return;
        }
    }
    const size_t per_slot = (size_t) ple_row * sizeof(uint16_t) + sizeof(uint32_t);  // 324 B
    size_t slots = 1u << 16;
    while ((slots << 1) * per_slot <= cap_bytes && slots < (1u << 26)) {
        slots <<= 1;
    }
    if (slots * per_slot > cap_bytes) {
        return;
    }
    const size_t data_bytes = GGML_PAD(slots * (size_t) ple_row * sizeof(uint16_t), AXERA_ALIGNMENT);
    const size_t tags_bytes = GGML_PAD(slots * sizeof(uint32_t), AXERA_ALIGNMENT);
    axera_cmm buf = axera_cmm_try_alloc_raw(data_bytes + tags_bytes);
    if (!buf) {
        GGML_LOG_WARN("axera qwen38_flash: PLE CMM hot-row cache alloc %.2f GiB failed; falling back to SSD\n",
                      (data_bytes + tags_bytes) / 1073741824.0);
        return;
    }
    ple_cmm_data  = (uint16_t *) buf->vir;
    ple_cmm_tags  = (uint32_t *) ((uint8_t *) buf->vir + data_bytes);
    ple_cmm_slots = slots;
    ple_cmm_mask  = slots - 1;
    // Initialize all tags to empty sentinel 0xFFFFFFFFu in parallel on host pool
    constexpr size_t CH = 1u << 18;
    const int64_t nch = (int64_t) ((slots + CH - 1) / CH);
    axera_host_pool().run(nch, [&](int64_t c) {
        const size_t s0 = (size_t) c * CH;
        const size_t cnt = std::min(CH, slots - s0);
        memset(ple_cmm_tags + s0, 0xFF, cnt * sizeof(uint32_t));
    });
    ple_cmm_buf = std::move(buf);
}

static inline uint32_t ple_row_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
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

void qwen38_flash::ngram_row_one(int64_t row, ggml_bf16_t * o) {
    GGML_ASSERT(row >= 0 && row < ple_table->ne[1]);
    if (ple_cmm_slots > 0) {
        const uint32_t r32 = (uint32_t) row;
        const size_t slot = (size_t) ple_row_hash(r32) & ple_cmm_mask;
        auto & lock = ple_cmm_locks[slot & (PLE_LOCK_STRIPES - 1)];
        while (lock.test_and_set(std::memory_order_acquire)) {}
        if (ple_cmm_tags[slot] == r32) {
            memcpy(o, ple_cmm_data + slot * (size_t) ple_row, (size_t) ple_row * sizeof(uint16_t));
            lock.clear(std::memory_order_release);
            ple_cmm_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        lock.clear(std::memory_order_release);

        // Cache miss: read from SSD-backed mmap & NEON dequantize OUTSIDE lock so NVMe I/O runs in full parallel
        q8_dequant_ple_row(ple_data + (size_t) row * ple_row_b, ple_row, o);

        while (lock.test_and_set(std::memory_order_acquire)) {}
        memcpy(ple_cmm_data + slot * (size_t) ple_row, o, (size_t) ple_row * sizeof(uint16_t));
        ple_cmm_tags[slot] = r32;
        lock.clear(std::memory_order_release);
        ple_cmm_misses.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    q8_dequant_ple_row(ple_data + (size_t) row * ple_row_b, ple_row, o);
}

// the n-gram embedding rows of cells c0 .. c0 + n - 1 (their tokens in hist)
void qwen38_flash::ngram_rows(int64_t c0, int n, ggml_bf16_t * dst) {
    axera_timer tm("host n-gram");
    if (n == 1) {
        // Decode fast path: compute all 16 head row indices up front, then parallelize all 16 heads
        // across host threads so cold SSD page faults run at QD=16 instead of serial QD=1 (~10x faster!)
        int64_t ctx[8];
        ctx[0]   = hist[(size_t) c0];
        bool cut = false;
        for (int s = 1; s < ng.size; ++s) {
            const int64_t src = c0 - s;
            const int64_t tk  = (src < 0 || cut) ? ng.eos : hist[(size_t) src];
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
            for (int h = 0; h < ng.heads_per; ++h) {
                const int hi = (nn - 2) * ng.heads_per + h;
                rows[hi] = ng.offsets[hi] + (int64_t) (mixed % (uint64_t) ng.sizes[hi]);
            }
        }
        axera_host_pool().run(n_heads, [&](int64_t hi) {
            ngram_row_one(rows[hi], dst + (size_t) hi * ple_row);
        });
        return;
    }
    axera_host_pool().run(n, [&](int64_t i) {
        const int64_t p = c0 + i;
        int64_t       ctx[8];
        ctx[0]   = hist[(size_t) p];
        bool cut = false;
        for (int s = 1; s < ng.size; ++s) {
            const int64_t src = p - s;
            const int64_t tk  = (src < 0 || cut) ? ng.eos : hist[(size_t) src];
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
            for (int h = 0; h < ng.heads_per; ++h) {
                const int     hi  = (nn - 2) * ng.heads_per + h;
                const int64_t row = ng.offsets[hi] + (int64_t) (mixed % (uint64_t) ng.sizes[hi]);
                ngram_row_one(row, out + (size_t) hi * ple_row);
            }
        }
    });
}

// One prefill round: cells s .. s + rows_valid - 1 (tokens in hist), s a page's first cell.
void qwen38_flash::round(int64_t s, int rows_valid, int set, bool head, const uint16_t * x) {
    static const std::map<int, std::string> tn = { { 256, "prefill round 256" }, { 512, "prefill round 512" },
        { 1024, "prefill round 1024" }, { 2048, "prefill round 2048" }, { 4096, "prefill round 4096" } };
    axera_timer   tr(tn.at(set).c_str());
    const int     rows = set;
    const int64_t e    = s + rows_valid;
    GGML_ASSERT(s % PG == 0 && rows_valid > 0 && rows_valid <= rows && e <= man.context);
    int32_t * tok = (int32_t *) TOKR->vir;
    int32_t * pos = (int32_t *) POSR->vir;
    std::vector<int> erows;  // the round's embedding rows
    for (int i = 0; i < rows; ++i) {
        int32_t t = 0;
        if (i < rows_valid) {
            memcpy(&t, x + (size_t) i * XW, sizeof(t));
            if (t < 0) {
                erows.push_back(i);
                t = 0;
            }
        }
        tok[i] = t;
        pos[i] = (int32_t) std::min<int64_t>(s + i, e - 1);  // (padding repeats the last position)
    }
    TOKR->flush(tok, (size_t) rows * 4);
    POSR->flush(pos, (size_t) rows * 4);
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
    ngram_rows(s, rows_valid, (ggml_bf16_t *) EMB->vir);
    EMB->flush(EMB->vir, (size_t) rows_valid * H * sizeof(ggml_bf16_t));

    // the QSA variant of the round (its K/V reach and how the round's rows end)
    std::string qsa;
    const char * mode = e < GATHER_MIN ? "pm" : e <= 65536 ? "g256" : e <= 131072 ? "g512" : "g1024";
    const std::string pre = set == ROUND ? "" : "r" + std::to_string(set) + ".";
    if (set != ROUND) {
        qsa = pre + "qsa." + mode;
    } else if (rows_valid == ROUND) {
        qsa = s == 0 ? "qsa.tuned" : std::string("qsa.") + mode;
    } else {
        qsa = std::string("qsa.") + mode + ".qo";
    }
    const std::string gdn = pre + "gdn", mg = pre + "moe_gdn", mq = pre + "moe_qsa";
    auto & cq = calls.at(qsa);
    auto & cg = calls.at(gdn);
    auto & cmg = calls.at(mg);
    auto & cmq = calls.at(mq);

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
    std::vector<iov> ple_in, ple_out;  // (kept alive until the batch is waited for)
    int gi_l = 0, qi_l = 0;
    for (int L = 0; L < NL; ++L) {
        if (L == 1) {  // PLE over the valid rows: a binary decomposition, the convolution state chained in place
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
    }
    if (head) {
        head_call.in[(size_t) head_call.k->input("residual")] = io(ACT[1], (size_t) (rows_valid - 1) * ROW_B, ROW_B);
        b.add(*head_call.k, head_call.in, head_call.out, "qwen38_flash head");
    }
    b.wait();
    if (head) {
        last_scale     = rms_bf16(HSCR, H);
        last_from_head = true;
    }
}

seq_caps qwen38_flash::seq_get_caps() const {
    seq_caps c;
    c.page           = PG;
    c.width          = XW;
    c.image_bytes    = image_bytes();
    c.cells          = man.context;
    c.decode_at_zero = true;
    return c;
}

void qwen38_flash::seq_state_save(uint8_t * dst) {
    axera_timer ts("state image save");
    size_t o = 0;
    for (const axera_cmm * c : { &GST, &GQ, &GK, &GV, &PST }) {
        (*c)->invalidate();
        memcpy(dst + o, (*c)->vir, (*c)->size);
        o += (*c)->size;
    }
}

void qwen38_flash::seq_state_load(const uint8_t * src) {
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
            round(s, rows, set, head_at_end && s + rows == e, x + (size_t) (s - c0) * XW);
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
    axera_timer td("decode");
    int32_t tok;
    memcpy(&tok, x, sizeof(tok));
    if (tok < 0) {  // the decode kernel embeds a token id itself
        GGML_LOG_ERROR("axera qwen38_flash: an embedding row alone at cell %lld (run images in batches of their whole "
                       "length, e.g. -ub 4096)\n", (long long) c);
        return false;
    }
    hist[(size_t) c] = tok;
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
    return true;
}

void qwen38_flash::publish(ggml_tensor * logits, int graph_row, int n_out) {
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

ggml_status qwen38_flash::compute(ggml_cgraph * g) {
    if (!inited) {
        const auto & t = names.of(g);
        if (!names.find("result_output") || !names.find("inp_pos") || !names.find("inp_tokens") ||
            !names.find("model.input_embed") || !names.find("attn_inp_k_idxs") || !names.find("attn_inp_kq_mask")) {
            GGML_LOG_ERROR("axera qwen38_flash: a graph of %d nodes without result_output/inp_pos/inp_tokens/"
                           "model.input_embed/attn_inp_k_idxs (-ngl 99?)\n", g->n_nodes);
            return GGML_STATUS_FAILED;
        }
        init(t);
        inited = true;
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
        if (head_end < tail_beg &&
            (!fse.logits || !fse.inp_pos || !fse.itok || !fse.embd || !fse.k_idxs || !fse.kqm || need_mixed)) {
            scan_range(head_end, tail_beg);
        }
        if (g->uid != 0 && fse.logits && fse.inp_pos && fse.itok && fse.embd && fse.k_idxs && fse.kqm) {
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
    if (!logits || !inp_pos || !itok || !embd || !k_idxs || !kqm) {
        GGML_LOG_ERROR("axera qwen38_flash: a graph of %d nodes without result_output/inp_pos/inp_tokens/"
                       "model.input_embed/attn_inp_k_idxs (-ngl 99?)\n", g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    const int T = (int) itok->ne[0];
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && logits->ne[0] == VOCAB && T > 0 && k_idxs->ne[0] == T);
    const kv_view kv(k_idxs, kqm, man.context, PG);
    if (!llm_one_sequence(kv, T, "qwen38_flash")) {
        return GGML_STATUS_FAILED;
    }
    const int64_t c0 = kv.cell_of(0);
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
        const ggml_tensor * slots = fse.mixed_slots;
        const ggml_tensor * ids   = fse.mixed_toks;
        if (!me || !slots || !ids || slots->type != GGML_TYPE_I64 || ids->type != GGML_TYPE_I32 ||
            slots->ne[0] != ids->ne[0] || slots->ne[0] > T) {
            GGML_LOG_ERROR("axera qwen38_flash: a mixed batch without its slots / token ids\n");
            return GGML_STATUS_FAILED;
        }
        std::fill(row_tok_buf.begin(), row_tok_buf.end(), -1);
        for (int64_t j = 0; j < slots->ne[0]; ++j) {
            const int64_t r = ((const int64_t *) slots->data)[j];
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
    axera_timer tm(T > 1 ? "graph (prompt)" : "graph (decode)");
    last_status = SEQ_OK;
    auto feed = [&](int r0, int n) {
        const seq_status st = seq->feed(c0 + r0, n, xb_buf.data() + (size_t) r0 * XW, p4_buf.data() + (size_t) r0 * 4);
        if (st != SEQ_OK) {
            last_status = st;
            GGML_LOG_ERROR("axera qwen38_flash: %s\n", seq->why());
        }
        return st == SEQ_OK;
    };
    // Every row's logits but the last come from the decode kernel, one row at a time (the prefill head reads one row).
    int  done = 0;
    bool ok   = true;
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
    batch_x = nullptr;
    if (!ok) {
        return GGML_STATUS_FAILED;
    }
    if (g->n_nodes > 0 && g->nodes[g->n_nodes - 1] != logits) {
        names.of(g);
        output_head::after(g, names);
    }
    if (warmup_active() || dummy_active()) {  // its state is not a sequence's
        seq->forget();
        seq_state_load(nullptr);
    }
    return GGML_STATUS_SUCCESS;
}

// llama.cpp's sequence state: the KV pages, seqstate's restart points, the token history
struct q38f_pools final : kv_pools {
    std::vector<std::pair<const axera_cmm *, size_t>> p;  // block, offset of page 0
    std::vector<size_t>                               pb;
    size_t    count() const override { return p.size(); }
    uint8_t * pages(size_t i) override { return (uint8_t *) (*p[i].first)->vir + p[i].second; }
    size_t    page_b(size_t i) const override { return pb[i]; }
    void      to_host(size_t i, size_t n) override { (*p[i].first)->invalidate(pages(i), n); }
    void      to_npu(size_t i, size_t n) override { (*p[i].first)->flush(pages(i), n); }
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

static q38f_pools q38f_pools_of(const axera_cmm & cache, const axera_cmm & index, const axera_cmm & raw) {
    q38f_pools p;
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
}

size_t qwen38_flash::state_size(uint32_t flags) const {
    if (!inited) {
        return 0;
    }
    q38f_pools p = q38f_pools_of(CACHE, INDEX, RAW);
    return kv_state_size(q38f_format(man.context), p, *seq, flags & state_flags_partial_only, this);
}

size_t qwen38_flash::state_write(void * dst, size_t size, uint32_t flags) {
    if (!inited) {
        return 0;
    }
    q38f_pools p = q38f_pools_of(CACHE, INDEX, RAW);
    return kv_state_write(q38f_format(man.context), p, *seq, dst, size, flags & state_flags_partial_only, this);
}

size_t qwen38_flash::state_read(const void * src, size_t size, uint32_t flags) {
    if (!inited) {
        return 0;
    }
    q38f_pools p = q38f_pools_of(CACHE, INDEX, RAW);
    return kv_state_read(q38f_format(man.context), p, *seq, src, size, flags & state_flags_partial_only, this);
}

}  // namespace

std::shared_ptr<model> make_qwen38_flash(const manifest & m) {
    return std::make_shared<qwen38_flash>(m);
}

}  // namespace axera

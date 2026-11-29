// Axera NPU backend: Qwen3.8-Flash-Next's text tower (qwen4exp), 48 layers of
// 3 GDN + 1 QSA blocks, hyper-connections, PLE and a 512-expert top-10 MoE.
//
// The model has two whole-model kernels:
//   decode   one token, 48 layers in a runtime 12-block loop, lm_head inline
//   prefill  256 rows, the same loop with the interior tiled for OCM
// Their banks are the compiler's runtime tensors.  The NVFP4 expert banks are
// single IOs (no 4 GiB split); SDK V0.9.0's AX_ENGINE_IO_BUFFER_T has a 64-bit
// nSize (axera_io writes it past the stale BSP header's 32-bit field), so the
// engine receives the full extent.  The 72 GiB bank file is pread into CMM once; the Q8_0
// n-gram table stays in the GGUF mapping and is gathered by row per token.
//
// State is private CMM: the QSA page K/V cache, the indexer raw/pooled rows,
// the GDN recurrent and convolution state and the PLE convolution history.
// A prompt runs its first 256 cells through prefill and every later row through
// decode.  R4's prefill kernel also accepts a continuation page (prefix > 0);
// this adapter keeps the first-page-only launch schedule until the board run
// validates the longer prefill path.  The decode tail is not a fallback to
// another model or kernel.

#include "../model.h"
#include "../../core/runtime.h"
#include "../../ops/llm.h"
#include "../../ops/ops.h"

#include "ggml-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace axera {
namespace {

constexpr int HIDDEN = 2560;
constexpr int BRANCHES = 4;
constexpr int PAGE = 256;
constexpr int PREFILL_ROWS = 256;
constexpr int VOCAB = 248320;
constexpr int ROTARY = 32;
constexpr int INDEX_HEADS = 16;
constexpr int INDEX_ROW = 160;
constexpr size_t FLUSH_CHUNK = 512u << 20;

// Per-tensor layer counts, used to copy the first prefill page into a decode
// cache whose per-layer extent may be much larger (256K).
const std::map<std::string, int> state_layers = {
    { "qsa_cache", 12 }, { "qsa_raw", 12 }, { "qsa_pooled", 12 },
    { "gdn_state", 36 }, { "gdn_conv", 36 }, { "ple_state", 1 },
};

const std::set<std::string> state_names = {
    "qsa_cache", "qsa_raw", "qsa_pooled", "gdn_state", "gdn_conv", "ple_state",
};

const std::set<std::string> dynamic_names = {
    "x", "ple_embd", "positions", "prefix", "kv_length", "query_count", "cache_location", "pages",
    "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base", "valid_tokens",
};

struct ngram_cfg {
    int              ngram_size = 3;
    int              heads_per_ngram = 8;
    int32_t          eos = 248044;
    int32_t          image = 248056;
    std::vector<int64_t> mult, offsets, sizes;
};

struct mapped_file {
    int      fd = -1;
    uint8_t * p = nullptr;
    size_t   n = 0;
    ~mapped_file() {
        if (p && p != MAP_FAILED) {
            munmap(p, n);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
    void open_read(const std::string & path) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            GGML_ABORT("axera qwen4exp: cannot open %s: %s\n", path.c_str(), strerror(errno));
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            GGML_ABORT("axera qwen4exp: cannot stat %s: %s\n", path.c_str(), strerror(errno));
        }
        n = (size_t) st.st_size;
        p = (uint8_t *) mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            GGML_ABORT("axera qwen4exp: cannot mmap %s: %s\n", path.c_str(), strerror(errno));
        }
    }
};

static void flush_range(const axera_cmm & c, void * p, size_t n) {
    uint8_t * q = (uint8_t *) p;
    while (n) {
        const size_t k = std::min(n, FLUSH_CHUNK);
        c->flush(q, k);
        q += k;
        n -= k;
    }
}

static void invalidate_range(const axera_cmm & c, void * p, size_t n) {
    uint8_t * q = (uint8_t *) p;
    while (n) {
        const size_t k = std::min(n, FLUSH_CHUNK);
        c->invalidate(q, k);
        q += k;
        n -= k;
    }
}

static void zero_state(const axera_cmm & c, size_t n) {
    memset(c->vir, 0, n);
    flush_range(c, c->vir, n);
}

static std::string asset_path(const manifest & m, const char * name) {
    const std::string a = m.dir + "/" + name;
    struct stat st;
    if (stat(a.c_str(), &st) == 0) {
        return a;
    }
    const std::string b = m.dir + "/../" + name;
    if (stat(b.c_str(), &st) == 0) {
        return b;
    }
    GGML_ABORT("axera qwen4exp: asset %s is not in %s or its parent\n", name, m.dir.c_str());
}

static void q8_row(const uint8_t * src, int64_t n, ggml_bf16_t * dst) {
    GGML_ASSERT(n % 32 == 0);
    for (int64_t b = 0; b < n / 32; ++b, src += 34) {
        uint16_t h;
        memcpy(&h, src, sizeof(h));
        const float d = ggml_fp16_to_fp32((ggml_fp16_t) h);
        const int8_t * q = (const int8_t *) (src + 2);
        for (int j = 0; j < 32; ++j) {
            dst[b * 32 + j] = ggml_fp32_to_bf16(d * (float) q[j]);
        }
    }
}

class qwen4exp final : public model {
  public:
    explicit qwen4exp(const manifest & m) : man(m) {}
    ggml_status compute(ggml_cgraph * g) override;

  private:
    const manifest & man;
    graph_names      names;
    bool             inited = false;
    const void *     bound = nullptr;

    const kernel * dec = nullptr;
    const kernel * pre = nullptr;
    int            pages_dec = 0;
    int64_t        context = 0;

    std::map<std::string, size_t>       weight_bytes;
    std::map<std::string, axera_cmm>    weights;
    std::map<std::string, size_t>       state_pre_b, state_dec_b;
    std::map<std::string, axera_cmm>    state_pre, state_dec;
    std::map<std::string, size_t>       dyn_pre_b, dyn_dec_b;
    std::map<std::string, axera_cmm>    dyn_pre, dyn_dec;
    axera_cmm out_pre, out_dec;
    size_t    out_pre_b = 0, out_dec_b = 0;

    mapped_file rope_map;
    const float * rope_cos = nullptr;
    const float * rope_sin = nullptr;
    ngram_cfg      ngram;
    const ggml_tensor * tok_table = nullptr;
    const ggml_tensor * ple_table = nullptr;
    int64_t        tok_row_bytes = 0, ple_row_bytes = 0;

    std::vector<int32_t> tok_hist;
    int64_t              cell = 0;
    std::vector<ggml_bf16_t> xb, pleb;
    bool                 ple_pages_queued = false;

    void init(const std::map<std::string, ggml_tensor *> & t);
    void bind_assets(const kernel & k, bool is_pre, std::set<std::string> & seen);
    void load_weights();
    void reset_state();
    void copy_prefill_to_decode();
    void gather_ngram(const int32_t * tokens, int T, int64_t c0);
    void gather_token_rows(const int32_t * tokens, int T);
    void fill_rope(int64_t p, int n, int pooled, bool is_pre);
    void fill_dynamic(const kernel & k, bool is_pre, int64_t c0, int T, const int32_t * positions,
                      bool prefill_call, int64_t src_row = 0);
    void run(const kernel & k, bool is_pre);
    void publish(const axera_cmm & out, int out_row, ggml_tensor * logits, int graph_row, int64_t cell);
};

void qwen4exp::bind_assets(const kernel & k, bool is_pre, std::set<std::string> & seen) {
    for (const io_desc & d : k.desc->in) {
        if (state_names.count(d.name)) {
            (is_pre ? state_pre_b : state_dec_b)[d.name] = d.bytes;
        } else if (dynamic_names.count(d.name)) {
            (is_pre ? dyn_pre_b : dyn_dec_b)[d.name] = d.bytes;
        } else {
            if (seen.count(d.name)) {
                continue;
            }
            seen.insert(d.name);
            if (!weight_bytes.count(d.name)) {
                GGML_ABORT("axera qwen4exp: %s is not in the bank index\n", d.name.c_str());
            }
            if (weight_bytes[d.name] != d.bytes) {
                GGML_ABORT("axera qwen4exp: bank %s is %zu bytes, kernel %s wants %zu\n", d.name.c_str(),
                           weight_bytes[d.name], k.desc->role.c_str(), d.bytes);
            }
        }
    }
}

void qwen4exp::load_weights() {
    const std::string ipath = asset_path(man, "qwen4exp-banks.json");
    std::ifstream f(ipath);
    if (!f.good()) {
        GGML_ABORT("axera qwen4exp: cannot read %s\n", ipath.c_str());
    }
    nlohmann::json j;
    f >> j;
    const std::string bpath = asset_path(man, j.at("file").get<std::string>().c_str());
    const int fd = open(bpath.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        GGML_ABORT("axera qwen4exp: cannot open bank file %s: %s\n", bpath.c_str(), strerror(errno));
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (uint64_t) st.st_size != j.at("bytes").get<uint64_t>()) {
        GGML_ABORT("axera qwen4exp: bank file %s size %lld, index %llu\n", bpath.c_str(), (long long) st.st_size,
                   (unsigned long long) j.at("bytes").get<uint64_t>());
    }
    size_t total = 0;
    for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
        total += it.value().at("bytes").get<size_t>();
    }
    GGML_LOG_INFO("axera qwen4exp: loading %zu weight banks, %.3f GiB from %s\n", (size_t) j.at("banks").size(),
                  total / 1073741824.0, bpath.c_str());
    std::vector<char> buf(64u << 20);
    size_t done = 0, last_log = 0;
    const int64_t t0 = ggml_time_us();
    for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
        const std::string name = it.key();
        const uint64_t off = it.value().at("off").get<uint64_t>();
        const size_t   n   = it.value().at("bytes").get<size_t>();
        axera_cmm      c   = axera_cmm_alloc_raw(n);
        size_t         p   = 0;
        while (p < n) {
            const size_t k = std::min(n - p, buf.size());
            size_t       got = 0;
            while (got < k) {
                ssize_t r = pread(fd, (char *) c->vir + p + got, k - got, (off_t) (off + p + got));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r < 0) {
                    GGML_ABORT("axera qwen4exp: pread %s at %llu: %s\n", name.c_str(),
                               (unsigned long long) (off + p + got), strerror(errno));
                }
                if (r == 0) {
                    GGML_ABORT("axera qwen4exp: bank %s ends at %llu, index says %zu bytes\n", name.c_str(),
                               (unsigned long long) (off + p + got), n);
                }
                got += (size_t) r;
            }
            flush_range(c, (char *) c->vir + p, k);
            p += k;
            done += k;
            if (done - last_log >= (1u << 30)) {
                last_log = done;
                GGML_LOG_INFO("axera qwen4exp: banks %.2f / %.2f GiB, %.1f s\n", done / 1073741824.0,
                              total / 1073741824.0, (ggml_time_us() - t0) / 1e6);
            }
        }
        posix_fadvise(fd, (off_t) off, (off_t) n, POSIX_FADV_DONTNEED);
        weights[name] = std::move(c);
        weight_bytes[name] = n;
    }
    close(fd);
    GGML_LOG_INFO("axera qwen4exp: weight banks loaded in %.1f s\n", (ggml_time_us() - t0) / 1e6);
}

void qwen4exp::init(const std::map<std::string, ggml_tensor *> & t) {
    dec = &man.get("decode");
    pre = &man.get("prefill");
    context = man.context;
    if (context <= 0 || context % PAGE) {
        GGML_ABORT("axera qwen4exp: context %lld is not a multiple of %d\n", (long long) context, PAGE);
    }
    pages_dec = (int) (context / PAGE);

    const std::string ipath = asset_path(man, "qwen4exp-banks.json");
    std::ifstream fin(ipath);
    if (!fin.good()) {
        GGML_ABORT("axera qwen4exp: cannot read %s\n", ipath.c_str());
    }
    nlohmann::json j;
    fin >> j;
    for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
        weight_bytes[it.key()] = it.value().at("bytes").get<size_t>();
    }
    // The compiler's bank set is the decode and prefill weight inputs.  Reject
    // a manifest that asks for something else before allocating 72 GiB.
    std::set<std::string> seen;
    bind_assets(*dec, false, seen);
    bind_assets(*pre, true, seen);

    const std::string cfg_path = asset_path(man, "qwen4exp.json");
    std::ifstream fc(cfg_path);
    if (!fc.good()) {
        GGML_ABORT("axera qwen4exp: cannot read %s\n", cfg_path.c_str());
    }
    nlohmann::json cj;
    fc >> cj;
    ngram.ngram_size      = cj.at("ngram_size").get<int>();
    ngram.heads_per_ngram = cj.at("heads_per_ngram").get<int>();
    ngram.eos             = cj.at("eos_token_id").get<int32_t>();
    ngram.image           = cj.at("image_token_id").get<int32_t>();
    ngram.mult            = cj.at("layer_multipliers").get<std::vector<int64_t>>();
    ngram.offsets         = cj.at("head_offsets").get<std::vector<int64_t>>();
    ngram.sizes           = cj.at("head_vocab_sizes").get<std::vector<int64_t>>();
    if ((int) ngram.mult.size() != ngram.ngram_size ||
        (int) ngram.offsets.size() != (ngram.ngram_size - 1) * ngram.heads_per_ngram ||
        ngram.offsets.size() != ngram.sizes.size()) {
        GGML_ABORT("axera qwen4exp: inconsistent n-gram metadata in %s\n", cfg_path.c_str());
    }

    rope_map.open_read(asset_path(man, "rope.bin"));
    const size_t rope_need = (size_t) context * ROTARY * sizeof(float) * 2;
    if (rope_map.n < rope_need) {
        GGML_ABORT("axera qwen4exp: rope.bin is %zu bytes, context needs %zu\n", rope_map.n, rope_need);
    }
    rope_cos = (const float *) rope_map.p;
    rope_sin = rope_cos + (size_t) context * ROTARY;

    tok_table = t.at("token_embd.weight");
    ple_table = t.at("per_layer_token_embd.weight");
    if (tok_table->type != GGML_TYPE_Q8_0 || tok_table->ne[0] != HIDDEN) {
        GGML_ABORT("axera qwen4exp: token_embd is %s [%lld], expected Q8_0 [%d]\n", ggml_type_name(tok_table->type),
                   (long long) tok_table->ne[0], HIDDEN);
    }
    if (ple_table->type != GGML_TYPE_Q8_0 || ple_table->ne[0] != INDEX_ROW) {
        GGML_ABORT("axera qwen4exp: per_layer_token_embd is %s [%lld], expected Q8_0 [%d]\n",
                   ggml_type_name(ple_table->type), (long long) ple_table->ne[0], INDEX_ROW);
    }
    tok_row_bytes = (int64_t) ggml_row_size(tok_table->type, HIDDEN);
    ple_row_bytes = (int64_t) ggml_row_size(ple_table->type, INDEX_ROW);

    load_weights();
    for (const auto & [n, bytes] : state_pre_b) state_pre[n] = axera_cmm_alloc(bytes);
    for (const auto & [n, bytes] : state_dec_b) state_dec[n] = axera_cmm_alloc(bytes);
    for (const auto & [n, bytes] : dyn_pre_b) dyn_pre[n] = axera_cmm_alloc_raw(bytes);
    for (const auto & [n, bytes] : dyn_dec_b) dyn_dec[n] = axera_cmm_alloc_raw(bytes);
    out_pre_b = pre->desc->out.at(0).bytes;
    out_dec_b = dec->desc->out.at(0).bytes;
    out_pre = axera_cmm_alloc_raw(out_pre_b);
    out_dec = axera_cmm_alloc_raw(out_dec_b);

    // pages are constant for the life of a kernel image
    auto fill_pages = [](const axera_cmm & c, int n) {
        int32_t * p = (int32_t *) c->vir;
        for (int i = 0; i < n; ++i) p[i] = i;
        flush_range(c, c->vir, (size_t) n * sizeof(int32_t));
    };
    fill_pages(dyn_pre.at("pages"), (int) (dyn_pre_b.at("pages") / sizeof(int32_t)));
    fill_pages(dyn_dec.at("pages"), (int) (dyn_dec_b.at("pages") / sizeof(int32_t)));

    size_t sb = 0;
    for (auto & [n, c] : state_dec) sb += c->size;
    GGML_LOG_INFO("axera qwen4exp: %lld cells, decode state %.3f GiB, prefill state %.3f GiB, output %.3f GiB\n",
                  (long long) context, sb / 1073741824.0,
                  [&] { size_t z = 0; for (auto & q : state_pre) z += q.second->size; return z / 1073741824.0; }(),
                  (out_pre_b + out_dec_b) / 1073741824.0);
}

void qwen4exp::reset_state() {
    for (auto & [n, c] : state_dec) zero_state(c, state_dec_b[n]);
    for (auto & [n, c] : state_pre) zero_state(c, state_pre_b[n]);
    tok_hist.clear();
    cell = 0;
}

void qwen4exp::copy_prefill_to_decode() {
    for (const auto & [n, c] : state_pre) {
        auto it = state_dec.find(n);
        if (it == state_dec.end()) {
            GGML_ABORT("axera qwen4exp: decode state has no %s\n", n.c_str());
        }
        const int    layers = state_layers.at(n);
        const size_t pb     = state_pre_b[n] / (size_t) layers;
        const size_t db     = state_dec_b[n] / (size_t) layers;
        GGML_ASSERT(pb * (size_t) layers == state_pre_b[n] && db * (size_t) layers == state_dec_b[n]);
        const size_t k = std::min(pb, db);
        for (int l = 0; l < layers; ++l) {
            memcpy((char *) it->second->vir + (size_t) l * db, (const char *) c->vir + (size_t) l * pb, k);
            flush_range(it->second, (char *) it->second->vir + (size_t) l * db, k);
        }
    }
}

void qwen4exp::gather_token_rows(const int32_t * tokens, int T) {
    xb.resize((size_t) T * BRANCHES * HIDDEN);
    std::vector<ggml_bf16_t> row(HIDDEN);
    for (int r = 0; r < T; ++r) {
        const int64_t id = tokens[r];
        if (id < 0 || id >= tok_table->ne[1]) {
            GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id,
                       (long long) tok_table->ne[1]);
        }
        q8_row((const uint8_t *) tok_table->data + (size_t) id * tok_row_bytes, HIDDEN, row.data());
        for (int b = 0; b < BRANCHES; ++b) {
            memcpy(xb.data() + ((size_t) r * BRANCHES + b) * HIDDEN, row.data(), HIDDEN * sizeof(ggml_bf16_t));
        }
    }
}

void qwen4exp::gather_ngram(const int32_t * tokens, int T, int64_t c0) {
    const int heads = (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    pleb.resize((size_t) T * heads * INDEX_ROW);
    std::vector<int64_t> all(tok_hist.begin(), tok_hist.end());
    all.insert(all.end(), tokens, tokens + T);
    if ((int64_t) all.size() != c0 + T) {
        GGML_ABORT("axera qwen4exp: token history %zu, batch starts at %lld + %d\n", all.size(), (long long) c0, T);
    }
    const uint64_t MASK = ~0ull;
    std::vector<int64_t> rows(heads);
    for (int i = 0; i < T; ++i) {
        const int64_t p = c0 + i;
        std::vector<int64_t> ctx(ngram.ngram_size);
        ctx[0] = all[p];
        bool cut = false;
        for (int s = 1; s < ngram.ngram_size; ++s) {
            const int64_t src = p - s;
            const int64_t t = (src < 0 || cut) ? ngram.eos : all[src];
            if (src < 0 || t == ngram.eos) cut = true;
            ctx[s] = cut ? ngram.eos : t;
        }
        for (int n = 2; n <= ngram.ngram_size; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) ngram.mult[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= ((uint64_t) ctx[j] * (uint64_t) ngram.mult[j]) & MASK;
            }
            const int base = (n - 2) * ngram.heads_per_ngram;
            for (int h = 0; h < ngram.heads_per_ngram; ++h) {
                const int hi = base + h;
                rows[hi] = ngram.offsets[hi] + (int64_t) (mixed % (uint64_t) ngram.sizes[hi]);
            }
        }
        ggml_bf16_t * dst = pleb.data() + (size_t) i * heads * INDEX_ROW;
        for (int h = 0; h < heads; ++h) {
            const int64_t row = rows[h];
            if (row < 0 || row >= ple_table->ne[1]) {
                GGML_ABORT("axera qwen4exp: n-gram row %lld outside [0, %lld)\n", (long long) row,
                           (long long) ple_table->ne[1]);
            }
            q8_row((const uint8_t *) ple_table->data + (size_t) row * ple_row_bytes, INDEX_ROW,
                   dst + (size_t) h * INDEX_ROW);
        }
    }
    // The 50.7 GiB table stays a file mapping and is read row by row; ask for
    // its pages to be dropped once, after the first gather, not on every token.
    if (!ple_pages_queued) {
        axera_drop_file_pages(ple_table);
        ple_pages_queued = true;
    }
}

void qwen4exp::fill_rope(int64_t p, int n, int pooled, bool is_pre) {
    auto & dc = is_pre ? dyn_pre : dyn_dec;
    auto & db = is_pre ? dyn_pre_b : dyn_dec_b;
    float * qc = (float *) dc.at("q_cos")->vir;
    float * qs = (float *) dc.at("q_sin")->vir;
    float * ic = (float *) dc.at("index_cos")->vir;
    float * is = (float *) dc.at("index_sin")->vir;
    for (int r = 0; r < n; ++r) {
        const int64_t a = p + r;
        if (a < 0 || a >= context) {
            GGML_ABORT("axera qwen4exp: position %lld outside the rope table (%lld)\n", (long long) a,
                       (long long) context);
        }
        memcpy(qc + (size_t) r * ROTARY, rope_cos + (size_t) a * ROTARY, ROTARY * sizeof(float));
        memcpy(qs + (size_t) r * ROTARY, rope_sin + (size_t) a * ROTARY, ROTARY * sizeof(float));
    }
    const int64_t base = p / 4;
    for (int r = 0; r < pooled; ++r) {
        int64_t a = 4 * (base + r);
        a = std::min<int64_t>(a, context - 1);
        memcpy(ic + (size_t) r * ROTARY, rope_cos + (size_t) a * ROTARY, ROTARY * sizeof(float));
        memcpy(is + (size_t) r * ROTARY, rope_sin + (size_t) a * ROTARY, ROTARY * sizeof(float));
    }
    for (const char * n2 : { "q_cos", "q_sin", "index_cos", "index_sin" }) {
        flush_range(dc.at(n2), dc.at(n2)->vir, db.at(n2));
    }
}

void qwen4exp::fill_dynamic(const kernel & k, bool is_pre, int64_t c0, int T, const int32_t * positions,
                            bool prefill_call, int64_t src_row) {
    auto & dc = is_pre ? dyn_pre : dyn_dec;
    auto & db = is_pre ? dyn_pre_b : dyn_dec_b;
    const size_t xb_n = (size_t) T * BRANCHES * HIDDEN * sizeof(ggml_bf16_t);
    const size_t pb_n = (size_t) T * HIDDEN * sizeof(ggml_bf16_t);
    GGML_ASSERT(db.at("x") == xb_n && db.at("ple_embd") == pb_n);
    GGML_ASSERT((size_t) src_row + (size_t) T <= xb.size() / (BRANCHES * HIDDEN));
    GGML_ASSERT((size_t) src_row + (size_t) T <= pleb.size() / HIDDEN);
    memcpy(dc.at("x")->vir, xb.data() + (size_t) src_row * BRANCHES * HIDDEN, xb_n);
    memcpy(dc.at("ple_embd")->vir, pleb.data() + (size_t) src_row * HIDDEN, pb_n);
    flush_range(dc.at("x"), dc.at("x")->vir, xb_n);
    flush_range(dc.at("ple_embd"), dc.at("ple_embd")->vir, pb_n);

    const int32_t prefix = (int32_t) c0;
    const int32_t kvlen  = (int32_t) (c0 + T);
    const int32_t qcount = (int32_t) T;
    const int32_t loc[2] = { (int32_t) (c0 / PAGE), (int32_t) (c0 % PAGE) };
    const int32_t cbb = (int32_t) (c0 / 4);
    const int32_t valid = (int32_t) T;
    memcpy(dc.at("positions")->vir, positions, (size_t) T * sizeof(int32_t));
    memcpy(dc.at("prefix")->vir, &prefix, sizeof(prefix));
    memcpy(dc.at("kv_length")->vir, &kvlen, sizeof(kvlen));
    memcpy(dc.at("query_count")->vir, &qcount, sizeof(qcount));
    memcpy(dc.at("cache_location")->vir, loc, sizeof(loc));
    memcpy(dc.at("cos_block_base")->vir, &cbb, sizeof(cbb));
    if (is_pre && dc.count("valid_tokens")) {
        memcpy(dc.at("valid_tokens")->vir, &valid, sizeof(valid));
    }
    for (const char * n : { "positions", "prefix", "kv_length", "query_count", "cache_location", "cos_block_base",
                            "valid_tokens" }) {
        if (dc.count(n)) {
            flush_range(dc.at(n), dc.at(n)->vir, db.at(n));
        }
    }
    fill_rope(c0, T, prefill_call ? (T + 3) / 4 : 4, is_pre);
}

void qwen4exp::run(const kernel & k, bool is_pre) {
    auto & dyn = is_pre ? dyn_pre : dyn_dec;
    std::vector<AX_ENGINE_IO_BUFFER_T> in;
    in.reserve(k.desc->in.size());
    for (const io_desc & d : k.desc->in) {
        if (state_names.count(d.name)) {
            auto & m = is_pre ? state_pre : state_dec;
            in.push_back(axera_io(m.at(d.name), d.bytes));
        } else if (dynamic_names.count(d.name)) {
            in.push_back(axera_io(dyn.at(d.name), d.bytes));
        } else {
            in.push_back(axera_io(weights.at(d.name), d.bytes));
        }
    }
    const axera_cmm & o = is_pre ? out_pre : out_dec;
    std::vector<AX_ENGINE_IO_BUFFER_T> out = { axera_io(o, is_pre ? out_pre_b : out_dec_b) };
    k.run(in, out, is_pre ? "qwen4exp prefill256" : "qwen4exp decode1");
    invalidate_range(o, o->vir, is_pre ? out_pre_b : out_dec_b);
    if (std::getenv("GGML_AXERA_Q38FN_STATE_FLUSH")) {
        auto & sm = is_pre ? state_pre : state_dec;
        auto & sb = is_pre ? state_pre_b : state_dec_b;
        for (auto & [n, c] : sm) flush_range(c, c->vir, sb[n]);
    }
}

static void logits_probe(int64_t cell, const float * s) {
    const char * dir = std::getenv("GGML_AXERA_Q38FN_LOGITS_DIR");
    if (!dir) {
        return;
    }
    size_t nan_n = 0, inf_n = 0;
    float  max_v = -INFINITY;
    int    argmax = -1;
    for (int i = 0; i < VOCAB; ++i) {
        const float v = s[i];
        if (std::isnan(v)) {
            ++nan_n;
        } else if (std::isinf(v)) {
            ++inf_n;
        } else if (v > max_v) {
            max_v  = v;
            argmax = i;
        }
    }
    GGML_LOG_INFO("axera qwen4exp: logits cell %lld nan %zu inf %zu max %.6g argmax %d\n", (long long) cell,
                  nan_n, inf_n, max_v, argmax);
    char path[1024];
    snprintf(path, sizeof(path), "%s/cell_%06lld.f32", dir, (long long) cell);
    FILE * f = std::fopen(path, "wb");
    if (f) {
        std::fwrite(s, sizeof(float), VOCAB, f);
        std::fclose(f);
    }
}

void qwen4exp::publish(const axera_cmm & out, int src_row, ggml_tensor * logits, int graph_row, int64_t cell) {
    const float * s = (const float *) out->vir + (size_t) src_row * VOCAB;
    float * d = (float *) ((char *) logits->data + (size_t) graph_row * logits->nb[1]);
    memcpy(d, s, (size_t) VOCAB * sizeof(float));
    logits_probe(cell, s);
    if (ggml_backend_buffer_is_axera(logits->buffer)) {
        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
        ctx->flush(d, (size_t) VOCAB * sizeof(float));
        ctx->clean_p     = d;
        ctx->clean_n     = (size_t) VOCAB * sizeof(float);
        ctx->clean_epoch = axera_graph_epoch;
    }
}

ggml_status qwen4exp::compute(ggml_cgraph * g) {
    const auto & t = names.of(g);
    ggml_tensor * logits = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    ggml_tensor * inp_tokens = names.find("inp_tokens");
    if (!logits || !inp_pos || !inp_tokens) {
        GGML_LOG_ERROR("axera qwen4exp: a graph of %d nodes without result_output/inp_pos/inp_tokens (-ngl 99?)\n",
                       g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    ggml_tensor * anchor = names.find("blk.0.hc_attn_norm.weight");
    if (!anchor) {
        GGML_LOG_ERROR("axera qwen4exp: a graph of %d nodes without blk.0.hc_attn_norm.weight (-ngl 99?)\n", g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    const void * w0 = anchor->data;
    if (!inited || w0 != bound) {
        init(t);
        inited = true;
        bound = w0;
    }
    if (logits->type != GGML_TYPE_F32 || logits->ne[0] != VOCAB) {
        GGML_ABORT("axera qwen4exp: graph logits is %s [%lld,%lld], expected F32 [%d,*]\n",
                   ggml_type_name(logits->type), (long long) logits->ne[0], (long long) logits->ne[1], VOCAB);
    }
    if (inp_tokens->type != GGML_TYPE_I32) {
        GGML_ABORT("axera qwen4exp: inp_tokens is not I32\n");
    }
    const int T = (int) inp_tokens->ne[0];
    if (T <= 0) {
        GGML_ABORT("axera qwen4exp: empty token batch\n");
    }
    const int32_t * tokens = (const int32_t *) inp_tokens->data;
    std::vector<int32_t> pos(T);
    const int32_t * gp = (const int32_t *) inp_pos->data;
    if (inp_pos->ne[0] == T) {
        memcpy(pos.data(), gp, (size_t) T * sizeof(int32_t));
    } else if (inp_pos->ne[0] == 4 * (int64_t) T) {
        for (int i = 0; i < T; ++i) pos[i] = gp[i];  // text: the four sections share the position
    } else {
        GGML_ABORT("axera qwen4exp: inp_pos has %lld elements for %d tokens\n", (long long) inp_pos->ne[0], T);
    }
    for (int i = 1; i < T; ++i) {
        if (pos[i] != pos[0] + i) {
            GGML_LOG_ERROR("axera qwen4exp: a batch of non-consecutive positions (%d, %d)\n", pos[0], pos[i]);
            return GGML_STATUS_FAILED;
        }
    }
    const int64_t c0 = pos[0];
    if (c0 < 0 || c0 + T > context) {
        GGML_LOG_ERROR("axera qwen4exp: batch %lld + %d is outside the %lld-cell context\n", (long long) c0, T,
                       (long long) context);
        return GGML_STATUS_FAILED;
    }
    if (c0 == 0) {
        reset_state();
    } else if ((int64_t) tok_hist.size() != c0 || cell != c0) {
        GGML_LOG_ERROR("axera qwen4exp: batch starts at %lld, state is at %lld with %zu tokens; replay is unsupported\n",
                       (long long) c0, (long long) cell, tok_hist.size());
        return GGML_STATUS_FAILED;
    }

    gather_token_rows(tokens, T);
    gather_ngram(tokens, T, c0);

    const int n_out = (int) logits->ne[1];
    std::vector<int32_t> out_rows;
    llm_out_rows(g, names, n_out, T, out_rows);
    std::vector<int> graph_to_out((size_t) T, -1);
    for (int r = 0; r < n_out; ++r) {
        if (out_rows[r] < 0 || out_rows[r] >= T) {
            GGML_ABORT("axera qwen4exp: output row %d outside the %d-row batch\n", out_rows[r], T);
        }
        graph_to_out[out_rows[r]] = r;
    }

    int64_t done = 0;
    if (c0 == 0 && T >= PREFILL_ROWS) {
        fill_dynamic(*pre, true, 0, PREFILL_ROWS, pos.data(), true);
        axera_timer tf("qwen4exp prefill256");
        run(*pre, true);
        tf.stop();
        copy_prefill_to_decode();
        for (int r = 0; r < PREFILL_ROWS; ++r) {
            if (graph_to_out[r] >= 0) publish(out_pre, r, logits, graph_to_out[r], r);
        }
        cell = done = PREFILL_ROWS;
    }

    std::vector<int32_t> one_pos(1);
    for (int64_t r = done; r < T; ++r) {
        one_pos[0] = pos[r];
        // The decode call consumes row r of the already gathered batches.
        fill_dynamic(*dec, false, pos[r], 1, one_pos.data(), false, r);
        axera_timer td("qwen4exp decode1");
        run(*dec, false);
        td.stop();
        if (graph_to_out[r] >= 0) publish(out_dec, 0, logits, graph_to_out[r], pos[r]);
        if (const char * each = std::getenv("GGML_AXERA_Q38FN_STATE_EACH_DIR")) {
            for (auto & [n, c] : state_dec) {
                const size_t bytes = state_dec_b[n];
                invalidate_range(c, c->vir, bytes);
                char path[1024];
                snprintf(path, sizeof(path), "%s/%s_tok%06lld.bin", each, n.c_str(), (long long) pos[r]);
                FILE * f = std::fopen(path, "wb");
                if (f) {
                    std::fwrite(c->vir, 1, bytes, f);
                    std::fclose(f);
                }
            }
        }
        cell = pos[r] + 1;
    }
    const char * state_dir = std::getenv("GGML_AXERA_Q38FN_STATE_DIR");
    if (state_dir) {
        for (auto & [n, c] : state_dec) {
            const size_t bytes = state_dec_b[n];
            invalidate_range(c, c->vir, bytes);
            char path[1024];
            snprintf(path, sizeof(path), "%s/%s_cell_%06lld.bin", state_dir, n.c_str(), (long long) pos[0]);
            FILE * f = std::fopen(path, "wb");
            if (f) {
                std::fwrite(c->vir, 1, bytes, f);
                std::fclose(f);
            }
        }
    }
    tok_hist.insert(tok_hist.end(), tokens, tokens + T);
    if ((int64_t) tok_hist.size() != cell) {
        GGML_ABORT("axera qwen4exp: history %zu, cell %lld after a %d-row batch\n", tok_hist.size(),
                   (long long) cell, T);
    }
    if (warmup_active()) {
        reset_state();
    }
    if (n_out > 0) {
        output_head::after(g, names);
    }
    return GGML_STATUS_SUCCESS;
}

}  // namespace

std::shared_ptr<model> make_qwen4exp(const manifest & m) {
    return std::make_shared<qwen4exp>(m);
}

}  // namespace axera

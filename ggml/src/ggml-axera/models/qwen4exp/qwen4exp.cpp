// Axera NPU backend: Qwen3.8-Flash-Next's text tower (qwen4exp), 48 layers of
// 3 GDN + 1 QSA blocks, hyper-connections, PLE and a 512-expert top-10 MoE.
//
// The fused path has two whole-model kernels: decode (one token, 48 layers in
// a runtime 12-block loop, lm_head inline) and prefill (256 rows, the same
// loop with the interior tiled for OCM).  A manifest may instead provide a
// host-scheduled prefill_layers/decode_layers plan, in which all 48 physical
// layers run as 50 separate one-layer kernel calls.  Their banks are the
// compiler's runtime tensors.  The NVFP4 expert banks are single IOs (no 4 GiB
// split); SDK V0.9.0's AX_ENGINE_IO_BUFFER_T has a 64-bit nSize (axera_io
// writes it past the stale BSP header's 32-bit field), so the engine receives
// the full extent.  The 72 GiB bank file is pread into CMM once; the Q8_0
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
#include "../../core/argmax_state.h"
#include "../../core/runtime.h"
#include "../../ops/llm.h"
#include "../../ops/ops.h"
#include "q8_row_neon.h"
#include "qwen4exp_layers.h"
#include "qwen4exp_ngram.h"
#include "qwen4exp_nondet.h"
#include "qwen4exp_ple_pages.h"
#include "qwen4exp_state.h"

#include "ggml-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace axera {
namespace {

constexpr int PAGE = 256;
constexpr int PREFILL_ROWS = 256;
constexpr size_t FLUSH_CHUNK = 512u << 20;

#define DF9_STRINGIFY_IMPL(x) #x
#define DF9_STRINGIFY(x) DF9_STRINGIFY_IMPL(x)

struct df9_sync_site {
    int64_t calls = 0;
    int64_t bytes = 0;
    double  ms    = 0.0;
};

struct df9_sync_stats {
    const bool on = [] {
        const char * e = std::getenv("DF9_SYNC_ATTRIB");
        return e && *e && std::atoi(e) != 0;
    }();
    std::mutex mu;
    std::map<std::string, df9_sync_site> sites;

    ~df9_sync_stats() {
        if (!on) {
            return;
        }
        for (const auto & [key, v] : sites) {
            std::fprintf(stderr, "df9 sync site: %s calls=%lld bytes=%lld ms=%.3f\n",
                         key.c_str(), (long long) v.calls, (long long) v.bytes, v.ms);
        }
    }

    void add(const char * op, const char * tag, size_t bytes, double ms) {
        if (!on) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu);
        auto & s = sites[std::string(op) + " " + tag];
        s.calls++;
        s.bytes += (int64_t) bytes;
        s.ms += ms;
    }
};

static df9_sync_stats g_df9_sync;

// df7 measurement-only: scope a bool for the duration of compute().
struct df7_bool_scope {
    bool & v;
    bool   prev;
    df7_bool_scope(bool & v_, bool nv) : v(v_), prev(v_) { v = nv; }
    ~df7_bool_scope() { v = prev; }
};

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

const std::set<std::string> state_names = {
    "qsa_cache", "qsa_raw", "qsa_pooled", "qsa_index_cache", "qsa_raw_tail",
    "gdn_state", "gdn_conv", "ple_state",
};

static bool dflash_env_on(const char * name, bool fallback) {
    const char * e = std::getenv(name);
    if (!e || !*e) {
        return fallback;
    }
    return std::atoi(e) != 0;
}

// Keep the exact scalar accumulation order available for token-identity checks;
// the NEON path is the default fast path for the selector projection.
static float dflash_dot_f32(const float * a, const float * b, int n, bool neon) {
#if defined(__aarch64__)
    if (neon) {
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f);
        float32x4_t s3 = vdupq_n_f32(0.0f);
        int i = 0;
        for (; i + 15 < n; i += 16) {
            s0 = vfmaq_f32(s0, vld1q_f32(a + i +  0), vld1q_f32(b + i +  0));
            s1 = vfmaq_f32(s1, vld1q_f32(a + i +  4), vld1q_f32(b + i +  4));
            s2 = vfmaq_f32(s2, vld1q_f32(a + i +  8), vld1q_f32(b + i +  8));
            s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        }
        float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        float sum = vaddvq_f32(s);
        for (; i < n; ++i) {
            sum += a[i] * b[i];
        }
        return sum;
    }
#else
    GGML_UNUSED(neon);
#endif
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// One sequential pass over a logits row keeping the best 16 (descending).
// partial_sort reads the row through random indices and is the dominant cost
// of the old host selector.  This version touches each logit once.
static void dflash_top16_scan(const float * row, int n, int32_t * ids, float * vals) {
    int count = 0;
    for (int c = 0; c < n; ++c) {
        const float v = row[c];
        if (count < 16) {
            int pos = count++;
            while (pos > 0 && v > vals[pos - 1]) {
                vals[pos] = vals[pos - 1];
                ids[pos] = ids[pos - 1];
                --pos;
            }
            vals[pos] = v;
            ids[pos] = c;
        } else if (v > vals[15]) {
            int pos = 15;
            while (pos > 0 && v > vals[pos - 1]) {
                vals[pos] = vals[pos - 1];
                ids[pos] = ids[pos - 1];
                --pos;
            }
            vals[pos] = v;
            ids[pos] = c;
        }
    }
}

struct q4e_state_header {
    char     magic[8];
    uint32_t version;
    uint32_t header_bytes;
    uint64_t context;
    int64_t  cell;
    uint64_t tok_n;
    uint64_t pos_n;
    uint64_t banks;
    uint32_t owner;
    uint32_t shared;
};

struct q4e_state_bank {
    char     name[32];
    uint32_t side;
    uint32_t layers;
    uint64_t total_bytes;
    uint64_t stride;
    uint64_t used_bytes;
};

const std::set<std::string> dynamic_names = {
    "x", "ple_embd", "positions", "prefix", "kv_length", "query_count", "cache_location", "pages",
    "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base", "valid_tokens",
    "layer_index", "gdn_index", "qsa_index", "state_active",
};

// Layered kernels receive these activations as IO slots rather than banks.
const std::set<std::string> layered_io_names = {
    "res_in", "res_mid", "mixed_attn", "injection_attn", "mixed_ffn", "injection_ffn", "moe_out", "moe_scratch", "mixed",
    "q_scratch", "gate_scratch",
    "ple_tmp", "ple_state_rows_out", "ple_state_scratch",
    "gdn_state_sel", "gdn_conv_sel", "gdn_state_rows_sel", "gdn_conv_rows_sel",
    "qsa_tail_rows_out",
    "cand_ids", "cand_logits", "partial_scores",
};

const std::set<std::string> ver4_row_state_names = {
    "gdn_state_row0", "gdn_state_row1", "gdn_state_row2", "gdn_state_row3",
    "gdn_state_row4", "gdn_state_row5", "gdn_state_row6", "gdn_state_row7",
    "gdn_conv_row0", "gdn_conv_row1", "gdn_conv_row2", "gdn_conv_row3",
    "gdn_conv_row4", "gdn_conv_row5", "gdn_conv_row6", "gdn_conv_row7",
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

static void df9_flush_range(const axera_cmm & c, void * p, size_t n, const char * tag) {
    axera_timer prof("df7 sync: flush range");
    if (!n || c->nc) {
        return;
    }
    const bool on = g_df9_sync.on;
    const auto t0 = on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint8_t * q = (uint8_t *) p;
    while (n) {
        const size_t k = std::min(n, FLUSH_CHUNK);
        c->flush(q, k);
        q += k;
        n -= k;
    }
    if (on) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        g_df9_sync.add("flush", tag, (size_t) (q - (uint8_t *) p), ms);
    }
}

static void df9_invalidate_range(const axera_cmm & c, void * p, size_t n, const char * tag) {
    axera_timer prof("df7 sync: invalidate range");
    if (!n || c->nc) {
        return;
    }
    const bool on = g_df9_sync.on;
    const auto t0 = on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint8_t * q = (uint8_t *) p;
    while (n) {
        const size_t k = std::min(n, FLUSH_CHUNK);
        c->invalidate(q, k);
        q += k;
        n -= k;
    }
    if (on) {
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        g_df9_sync.add("invalidate", tag, (size_t) (q - (uint8_t *) p), ms);
    }
}

#define flush_range(c, p, n) df9_flush_range((c), (p), (n), __FILE__ ":" DF9_STRINGIFY(__LINE__))
#define invalidate_range(c, p, n) df9_invalidate_range((c), (p), (n), __FILE__ ":" DF9_STRINGIFY(__LINE__))

static void dump_cmm_range(const axera_cmm & c, size_t off, size_t bytes, const std::string & path) {
    if (off > c->size || bytes > c->size - off) {
        GGML_ABORT("axera qwen4exp: dump %s range [%zu,%zu) exceeds %zu bytes\n", path.c_str(), off,
                   off + bytes, c->size);
    }
    uint8_t * p = (uint8_t *) c->vir + off;
    invalidate_range(c, p, bytes);
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        GGML_LOG_WARN("axera qwen4exp: cannot write dump %s: %s\n", path.c_str(), strerror(errno));
        return;
    }
    if (std::fwrite(p, 1, bytes, f) != bytes) {
        GGML_LOG_WARN("axera qwen4exp: short write to %s\n", path.c_str());
    }
    std::fclose(f);
}

// Selfcheck helpers.  These copy a kernel-written range back to host memory
// after invalidating it, and compare two host row tensors without letting a
// non-finite element poison the cosine.  They are diagnostic-only.
static void read_cmm_rows(const axera_cmm & c, size_t off, size_t rows, size_t row_elems,
                          std::vector<float> & dst, size_t dst_row = 0) {
    const size_t bytes = rows * row_elems * sizeof(float);
    if (off > c->size || bytes > c->size - off ||
        (dst_row + rows) * row_elems > dst.size()) {
        GGML_ABORT("axera qwen4exp: selfcheck read [%zu,%zu) rows from %zu bytes\n", off,
                   off + bytes, c->size);
    }
    uint8_t * p = (uint8_t *) c->vir + off;
    invalidate_range(c, p, bytes);
    std::memcpy(dst.data() + dst_row * row_elems, p, bytes);
}

static void write_float_rows(const std::vector<float> & src, size_t rows, size_t row_elems,
                             const std::string & path) {
    const size_t bytes = rows * row_elems * sizeof(float);
    if (bytes > src.size() * sizeof(float)) {
        GGML_ABORT("axera qwen4exp: selfcheck dump %s needs %zu bytes, have %zu\n", path.c_str(),
                   bytes, src.size() * sizeof(float));
    }
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        GGML_LOG_WARN("axera qwen4exp: cannot write selfcheck dump %s: %s\n", path.c_str(),
                      strerror(errno));
        return;
    }
    if (std::fwrite(src.data(), 1, bytes, f) != bytes) {
        GGML_LOG_WARN("axera qwen4exp: short selfcheck write to %s\n", path.c_str());
    }
    std::fclose(f);
}

static size_t read_cmm_bf16_rows(const axera_cmm & c, size_t off, size_t rows, size_t row_elems,
                                 std::vector<float> & dst, size_t dst_off = 0) {
    const size_t n = rows * row_elems;
    const size_t bytes = n * sizeof(ggml_bf16_t);
    if (off > c->size || bytes > c->size - off || n + dst_off > dst.size()) {
        GGML_ABORT("axera qwen4exp: selfcheck bf16 read [%zu,%zu) from %zu bytes\n", off,
                   off + bytes, c->size);
    }
    uint8_t * p = (uint8_t *) c->vir + off;
    invalidate_range(c, p, bytes);
    const ggml_bf16_t * src = (const ggml_bf16_t *) p;
    size_t nf = 0;
    for (size_t i = 0; i < n; ++i) {
        const float v = ggml_bf16_to_fp32(src[i]);
        dst[dst_off + i] = v;
        if (!std::isfinite(v)) {
            ++nf;
        }
    }
    return nf;
}

struct selfcheck_cmp {
    size_t pre_nf = 0;
    size_t dec_nf = 0;
    double cos = std::nan("");
    double max_abs = 0.0;
    double pre_absmax = 0.0;
    double dec_absmax = 0.0;
};

static selfcheck_cmp compare_float_rows(const std::vector<float> & pre,
                                        const std::vector<float> & dec, size_t n) {
    selfcheck_cmp r;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = pre[i];
        const double b = dec[i];
        const bool fa = std::isfinite(a);
        const bool fb = std::isfinite(b);
        if (!fa) {
            ++r.pre_nf;
        }
        if (!fb) {
            ++r.dec_nf;
        }
        if (!fa || !fb) {
            continue;
        }
        dot += a * b;
        na += a * a;
        nb += b * b;
        r.max_abs = std::max(r.max_abs, std::abs(a - b));
        r.pre_absmax = std::max(r.pre_absmax, std::abs(a));
        r.dec_absmax = std::max(r.dec_absmax, std::abs(b));
    }
    if (na > 0.0 && nb > 0.0) {
        r.cos = dot / std::sqrt(na * nb);
    }
    return r;
}

struct selfcheck_page_data {
    std::vector<std::vector<float>> out;
    std::vector<std::vector<float>> mid;
    std::vector<std::vector<float>> mixed_attn;
    std::vector<std::vector<float>> injection_attn;
    std::vector<std::vector<float>> mixed_ffn;
    std::vector<std::vector<float>> injection_ffn;
    std::vector<std::vector<float>> moe_out;
    std::vector<float> ple;
    // Four non-finite counts per layer, in the order above.
    std::vector<size_t> aux_nf;
};

struct nondet_record {
    int                layer = -1;
    int                page = -1;
    std::string        role;
    size_t             row_elems = 1;
    std::vector<float> values;
};

struct nondet_state_record {
    std::string         role;
    int                 layers = 1;
    size_t              row_elems = 1;
    bool                bf16 = false;
    std::vector<uint8_t> data;
};

struct nondet_point {
    int                  layer = -1;
    int                  page = -1;
    size_t               capture_index = 0;
    std::string          role;
    qwen4exp_nondet::result stat;
};

static void bytes_to_float_row(const uint8_t * p, size_t bytes, bool bf16,
                               std::vector<float> & out) {
    out.resize(bf16 ? bytes / 2 : bytes / 4);
    if (bf16) {
        const uint16_t * q = (const uint16_t *) p;
        for (size_t i = 0; i < out.size(); ++i) {
            const uint32_t bits = (uint32_t) q[i] << 16;
            float v;
            std::memcpy(&v, &bits, sizeof(v));
            out[i] = v;
        }
    } else {
        std::memcpy(out.data(), p, bytes);
    }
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

static void merge_model_config(qwen4exp_layers::model_config & dst,
                               const qwen4exp_layers::model_config & src, const char * source) {
    auto merge = [&](int & a, int b, const char * name) {
        if (b == 0) {
            return;
        }
        if (a != 0 && a != b) {
            GGML_ABORT("axera qwen4exp: %s disagreement: %d vs %s=%d\n", name, a, source, b);
        }
        a = b;
    };
    merge(dst.hidden, src.hidden, "hidden");
    merge(dst.branches, src.branches, "branches");
    merge(dst.vocab, src.vocab, "vocab");
    merge(dst.rotary, src.rotary, "rotary");
    merge(dst.index_compress_ratio, src.index_compress_ratio, "index_compress_ratio");
    merge(dst.ngram_row_elems, src.ngram_row_elems, "ngram_row_elems");
    merge(dst.ple_vocab, src.ple_vocab, "ple_vocab");
    merge(dst.n_layers, src.n_layers, "n_layers");
    merge(dst.n_gdn, src.n_gdn, "n_gdn");
    merge(dst.n_qsa, src.n_qsa, "n_qsa");
    if (!src.layer_types.empty()) {
        if (!dst.layer_types.empty() && dst.layer_types != src.layer_types) {
            GGML_ABORT("axera qwen4exp: layer_types disagree with %s\n", source);
        }
        dst.layer_types = src.layer_types;
    }
    if (!src.ple_layers.empty()) {
        if (!dst.ple_layers.empty() && dst.ple_layers != src.ple_layers) {
            GGML_ABORT("axera qwen4exp: ple_layers disagree with %s\n", source);
        }
        dst.ple_layers = src.ple_layers;
    }
}

static void config_from_json(qwen4exp_layers::model_config & m, const nlohmann::json & cj,
                             const char * path) {
    const nlohmann::json * src = cj.contains("model_config") ? &cj.at("model_config") : &cj;
    auto geti = [&](const char * key) -> int {
        return src->contains(key) && src->at(key).is_number_integer() ? src->at(key).get<int>() : 0;
    };
    m.hidden = geti("hidden") ? geti("hidden") : geti("hidden_size");
    m.branches = geti("branches") ? geti("branches") : geti("hc_count");
    m.vocab = geti("vocab") ? geti("vocab") : geti("vocab_size");
    m.rotary = geti("rotary") ? geti("rotary") : geti("rotary_dim");
    m.ngram_row_elems = geti("ngram_row_elems") ? geti("ngram_row_elems") : geti("row_elems");
    m.ple_vocab = geti("ple_vocab");
    const int compress = geti("index_compress_ratio") ? geti("index_compress_ratio")
                                                      : geti("indexer_compress_ratio");
    if (compress) m.index_compress_ratio = compress;
    m.n_layers = geti("n_layers") ? geti("n_layers") : geti("num_hidden_layers");
    m.n_gdn = geti("n_gdn");
    m.n_qsa = geti("n_qsa");
    if (src->contains("layer_types")) {
        m.layer_types = src->at("layer_types").get<std::vector<std::string>>();
    }
    if (src->contains("ple_layers")) {
        m.ple_layers = src->at("ple_layers").get<std::vector<int>>();
    } else if (src->contains("ple_layer_ids")) {
        for (int id : src->at("ple_layer_ids").get<std::vector<int>>()) {
            if (id <= 0) {
                GGML_ABORT("axera qwen4exp: %s: ple_layer_ids must be one-based, got %d\n", path, id);
            }
            m.ple_layers.push_back(id - 1);
        }
    }
}

static void q8_row(const uint8_t * src, int64_t n, ggml_bf16_t * dst) {
    GGML_ASSERT(n % 32 == 0);
#if defined(__aarch64__) && defined(__ARM_NEON)
    static const bool simd = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_NGRAM_SIMD");
        return !e || !*e || std::atoi(e) != 0;
    }();
    if (simd) {
        for (int64_t b = 0; b < n / 32; ++b, src += 34) {
            uint16_t h;
            memcpy(&h, src, sizeof(h));
            q8_row_neon_32((const int8_t *) (src + 2),
                           ggml_fp16_to_fp32((ggml_fp16_t) h),
                           (uint16_t *) (void *) (dst + b * 32));
        }
        return;
    }
#endif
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

// The published fp8 GGUF stores these tables as ggml Q8_0, which the host
// gathers a row at a time.  The community BF16 GGUF keeps token_embd BF16,
// so quantize it once with the same ggml_quantize_chunk() the converter used.
// The output is byte-identical to the fp8 GGUF's Q8_0 tensor (checked on x86
// by ggml/src/ggml-axera/models/qwen4exp/tests/test-bf16-q8.cpp).
static void bf16_table_to_q8(const ggml_tensor * t, std::vector<uint8_t> & dst, int64_t dst_row_bytes) {
    const int64_t K = t->ne[0];
    const int64_t N = ggml_nrows(t);
    GGML_ASSERT(t->type == GGML_TYPE_BF16 && ggml_n_dims(t) == 2);
    GGML_ASSERT(K > 0 && K % 32 == 0 && N > 0);
    GGML_ASSERT(ggml_is_contiguous(t));
    GGML_ASSERT(t->nb[1] == (size_t) K * sizeof(ggml_bf16_t));
    GGML_ASSERT(dst_row_bytes == (int64_t) ggml_row_size(GGML_TYPE_Q8_0, K));

    const int64_t src_row_bytes = (int64_t) t->nb[1];
    dst.resize((size_t) N * (size_t) dst_row_bytes);
    // Quantize a few rows per host-pool item; Q8_0 is row-local, so the
    // chunk size does not change the bytes.
    constexpr int64_t CHUNK_ROWS = 256;
    const int64_t chunks = (N + CHUNK_ROWS - 1) / CHUNK_ROWS;
    axera_host_pool().run(chunks, [&](int64_t ci) {
        const int64_t r0 = ci * CHUNK_ROWS;
        const int64_t nr = std::min(CHUNK_ROWS, N - r0);
        std::vector<float> f((size_t) nr * (size_t) K);
        const uint8_t * src = (const uint8_t *) t->data + (size_t) r0 * (size_t) src_row_bytes;
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, f.data(), nr * K);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), dst.data() + (size_t) r0 * (size_t) dst_row_bytes,
                            0, nr, K, nullptr);
    });
}

class qwen4exp final : public model {
    enum class state_side {
        none,
        prefill,
        decode,
    };

  public:
    explicit qwen4exp(const manifest & m) : man(m) {
        axera::argmax_dflash_set_direct(
                &qwen4exp::dflash_available_trampoline,
                &qwen4exp::dflash_n_max_trampoline,
                &qwen4exp::dflash_layers_trampoline,
                &qwen4exp::dflash_reset_trampoline,
                &qwen4exp::dflash_context_trampoline,
                &qwen4exp::dflash_draft_trampoline,
                this);
    }
    ~qwen4exp() override {
        axera::argmax_chain_set_direct(nullptr, nullptr);
        if (ple_pref_started) {
            {
                std::lock_guard<std::mutex> lk(ple_pref_mu);
                ple_pref_stop = true;
            }
            ple_pref_cv.notify_all();
            if (ple_pref_thr.joinable()) {
                ple_pref_thr.join();
            }
        }
    }
    ggml_status compute(ggml_cgraph * g) override;
    void prewarm(ggml_cgraph * g) override;
    size_t state_size(uint32_t flags) const override;
    size_t state_write(void * dst, size_t size, uint32_t flags) override;
    size_t state_read(const void * src, size_t size, uint32_t flags) override;
    void state_commit(int64_t n_cells) override;

  private:
    struct layered_runtime {
        const qwen4exp_layers::plan * plan = nullptr;
        std::array<axera_cmm, 2>       res;
        std::map<std::string, size_t>  scratch_b;
        std::map<std::string, axera_cmm> scratch;
        axera_cmm logits;
        size_t    logits_b = 0;
    };

    const manifest & man;
    graph_names      names;
    bool             inited = false;
    const void *     bound = nullptr;

    const kernel * dec = nullptr;
    const kernel * pre = nullptr;
    int            pages_dec = 0;
    int64_t        context = 0;
    // The rope table is laid out for the package maximum, not for every -c.
    // A smaller request still reads the same first positions from both halves.
    int64_t        rope_context = 0;
    bool           qsa_paged_layout = false;
    int32_t        qsa_max_pages = 0;

    // Context-tiered QSA kernels.  Each tier is a separate compiled image so
    // the paged cache/raw/pooled shapes are exact; the host selects the
    // smallest tier that covers the call's kv_length.  Empty vectors keep the
    // released two-role behaviour.
    struct qsa_tier {
        std::string role;
        int32_t     max_kv = 0;
        int32_t     pages  = 0;
    };
    std::vector<qsa_tier> pre_qsa_tiers;
    std::vector<qsa_tier> dec_qsa_tiers;
    std::vector<qsa_tier> dec_loop_tiers;
    // Per-role mutable-state sizes, used to cap allocation at the -c tier
    // instead of the package maximum.
    std::map<std::string, std::map<std::string, size_t>> role_state_b;

    // Model dimensions.  init() takes these from the manifest's model_config
    // and qwen4exp.json, or infers them from the kernel/state descriptors of
    // older manifests, before allocating any NPU memory.
    int              hidden = 0;
    int              branches = 0;
    int              vocab = 0;
    int              rotary = 0;
    int              index_row = 0;
    int              index_compress = 4;
    int              n_layers = 0;
    int              n_gdn = 0;
    int              n_qsa = 0;
    std::vector<bool> layer_qsa;
    size_t           gdn_state_layer_b = 0;
    size_t           gdn_conv_layer_b = 0;
    size_t           ple_state_b = 0;

    bool           layered = false;
    bool           layered_dec = false;
    bool           layered_ver = false;
    qwen4exp_layers::plan layered_plan;
    qwen4exp_layers::plan layered_dec_plan;
    qwen4exp_layers::plan layered_ver_plan;

    std::map<std::string, size_t>       weight_bytes;
    std::map<std::string, axera_cmm>    weights;
    std::map<std::string, size_t>       state_pre_b, state_dec_b;
    std::map<std::string, axera_cmm>    state_pre, state_dec;
    // With the released manifest the prefill and decode kernels expose the six
    // mutable state tensors with identical shapes.  Layering one set of CMM
    // buffers over the other removes the per-prompt prefill->decode memcpy and
    // keeps the two sides from ever holding different sequences.
    bool                                state_shared = false;
    // Diagnostic decode selfcheck (GGML_AXERA_Q4E_DEC_SELFCHECK=1): the
    // exact per-layer dec_* chain and dec_loop40 run from the same snapshot.
    bool                                dec_selfcheck = false;
    int                                 dec_selfcheck_tokens = 4;
    std::map<std::string, axera_cmm>    state_sc;
    std::map<std::string, std::vector<uint8_t>> sc_state_loop;
    std::map<std::string, size_t>       dyn_pre_b, dyn_dec_b;
    std::map<std::string, axera_cmm>    dyn_pre, dyn_dec;
    std::map<std::string, size_t>       dyn_ver_b;
    std::map<std::string, axera_cmm>    dyn_ver;
    axera_cmm out_pre, out_dec;
    size_t    out_pre_b = 0, out_dec_b = 0;
    layered_runtime layered_rt;
    layered_runtime layered_dec_rt;
    layered_runtime layered_ver_rt;

    // K+1 verify-batch rollback state.  ver_*_rows hold one snapshot per row
    // of the verify batch; the next compute() that starts at the accepted
    // prefix restores snapshot[accept] before continuing.  QSA is append-only
    // and needs only the logical cell trim.
    axera_cmm ver_gdn_state_rows;
    axera_cmm ver_gdn_conv_rows;
    axera_cmm ver_ple_state_rows;
    size_t    ver_gdn_state_b = 0, ver_gdn_conv_b = 0, ver_ple_state_b = 0;
    int64_t   ver_c0 = -1;
    int       ver_rows = 0;
    bool      ver_pending = false;
    bool      ver_fused_mode = false;

    bool                               has_ver4_loop40 = false;
    int                                ver4_rows = 4;
    int                                ver4_batch_rows = 8;
    bool                               ver4_segmented = false;
    size_t                             ver4_gdn_state_b = 0;
    size_t                             ver4_gdn_conv_b = 0;
    size_t                             ver4_ple_row_b = 0;
    size_t                             ver4_tail_row_b = 0;
    // Segmented verify keeps the committed qsa_raw_tail read-only; the QSA
    // indexer instead reads a chained scratch copy that each segment advances.
    axera_cmm                          ver4_qsa_tail_chain;
    size_t                             ver4_qsa_tail_chain_b = 0;
    // Global per-row banks.  Segmented DFlash verify runs a small-row kernel
    // several times; row r of the logical batch lands in slot r so the existing
    // verify_rewind(accept) keeps working unchanged.  The last segment pads up
    // to the kernel row count, hence the extra tail slots.
    axera_cmm                          ver4_gdn_state_rows[16];
    axera_cmm                          ver4_gdn_conv_rows[16];
    axera_cmm                          ver4_batch_logits;
    axera_cmm                          ver4_batch_top_ids;
    axera_cmm                          ver4_batch_top_vals;
    size_t                             ver4_batch_logits_b = 0;
    size_t                             ver4_batch_top_ids_b = 0;
    size_t                             ver4_batch_top_vals_b = 0;
    axera_cmm                          ver4_tap;
    size_t                             ver4_tap_b = 0;
    axera_cmm                          ver4_res[2];
    axera_cmm                          ver4_logits;
    axera_cmm                          ver4_top_ids;
    axera_cmm                          ver4_top_vals;
    size_t                             ver4_res_b = 0;
    size_t                             ver4_logits_b = 0;
    size_t                             ver4_top_ids_b = 0;
    size_t                             ver4_top_vals_b = 0;
    bool                               ver4_head_has_argmax = false;
    std::map<std::string, size_t>      ver4_scratch_b;
    std::map<std::string, axera_cmm>   ver4_scratch;
    std::vector<AX_ENGINE_IO_BUFFER_T> ver4_loop_in;
    std::vector<AX_ENGINE_IO_BUFFER_T> ver4_loop_out;
    std::vector<AX_ENGINE_IO_BUFFER_T> ver4_head_in;
    std::vector<AX_ENGINE_IO_BUFFER_T> ver4_head_out;
    int                                ver4_slot_gdn_state = -1;
    int                                ver4_slot_gdn_conv = -1;
    int                                ver4_slot_gdn_state_row[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int                                ver4_slot_gdn_conv_row[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int                                ver4_slot_ple_rows_out = -1;
    int                                ver4_slot_tail_rows_out = -1;
    int                                ver4_slot_qsa_raw_tail = -1;
    const kernel *                     ver4_loop_k = nullptr;
    const kernel *                     ver4_head_k = nullptr;

    // df6 quality diagnostic: run the real single-row decode chain from the
    // committed state of each verify round and compare every row's argmax.
    // All buffers are private so the diagnostic never perturbs the live state.
    bool                               dflash_decode_round = false;
    // GDN deferred commit (verify kernel built with ME_GDN_PEND): the kernel keeps
    // the 8-row update factors in gdn_state_row0 and applies the accepted prefix at
    // the start of the next verify call; any other consumer of gdn_state first
    // gets the pending update applied on the host.
    bool                               gdn_pend_on = getenv("GGML_AXERA_Q4E_GDN_PEND") && atoi(getenv("GGML_AXERA_Q4E_GDN_PEND")) != 0;
    bool                               gdn_pend_valid = false;
    int                                gdn_pend_accept = -1;
    bool dflash_prefill_taps = false;
    void gdn_pend_prepare();
    void gdn_pend_after();
    void gdn_pend_flush();
    // df7 measurement-only: snapshot of dflash_decode_round at compute() entry
    // (i.e. before verify_rewind() clears it) and a per-request "generation has
    // started" latch so post-decode draft-context appends can exclude prompt work.
    bool                               df7_prof_gen = false;
    bool                               dflash_gen_started = false;
    bool                               dflash_rowdec_ready = false;
    bool                               dflash_rowdec_unavailable = false;
    std::map<std::string, axera_cmm>   dflash_rowdec_state;
    std::map<std::string, axera_cmm>   dflash_rowdec_scratch;
    axera_cmm                          dflash_rowdec_res[2];
    axera_cmm                          dflash_rowdec_mixed;
    axera_cmm                          dflash_rowdec_logits;
    size_t                             dflash_rowdec_res_b = 0;
    size_t                             dflash_rowdec_mixed_b = 0;
    size_t                             dflash_rowdec_logits_b = 0;
    uint64_t                           dflash_rowdec_mismatch_print = 0;

    bool                               has_mtp = false;
    std::map<std::string, size_t>      mtp_weight_bytes;
    std::map<std::string, axera_cmm>   mtp_weights;
    std::map<std::string, size_t>      mtp_state_b;
    std::map<std::string, axera_cmm>   mtp_state;
    std::map<std::string, size_t>      mtp_dyn_b;
    std::map<std::string, axera_cmm>   mtp_dyn;
    axera_cmm                          mtp_h[2];
    axera_cmm                          mtp_e_in;
    axera_cmm                          mtp_head_mixed;
    axera_cmm                          mtp_logits;
    axera_cmm                          mtp_top_ids;
    axera_cmm                          mtp_top_vals;
    size_t                             mtp_h_b = 0;
    size_t                             mtp_e_b = 0;
    size_t                             mtp_head_mixed_b = 0;
    size_t                             mtp_logits_b = 0;
    size_t                             mtp_top_ids_b = 0;
    size_t                             mtp_top_vals_b = 0;
    bool                               mtp_head_has_argmax = false;
    bool                               has_mtp_step = false;
    bool                               mtp_ready = false;
    bool                               mtp_spec_active = false;
    bool                               last_was_mrope = false;
    std::vector<int32_t>               mtp_pos_hist;
    int64_t                            mtp_cell = 0;
    int64_t                            mtp_base_pos = -1;
    int64_t                            mtp_max_cells = 0;
    std::vector<AX_ENGINE_IO_BUFFER_T> mtp_step_in[2];
    std::vector<AX_ENGINE_IO_BUFFER_T> mtp_step_out[2];
    std::vector<AX_ENGINE_IO_BUFFER_T> mtp_blk_in[2];
    std::vector<AX_ENGINE_IO_BUFFER_T> mtp_blk_out[2];
    std::vector<AX_ENGINE_IO_BUFFER_T> mtp_hd_in[2];
    std::vector<AX_ENGINE_IO_BUFFER_T> mtp_hd_out;
    const axera_cmm *                  mtp_d_positions = nullptr;
    const axera_cmm *                  mtp_d_prefix = nullptr;
    const axera_cmm *                  mtp_d_kv_length = nullptr;
    const axera_cmm *                  mtp_d_query_count = nullptr;
    const axera_cmm *                  mtp_d_cache_location = nullptr;
    const axera_cmm *                  mtp_d_cos_block_base = nullptr;
    const axera_cmm *                  mtp_d_q_cos = nullptr;
    const axera_cmm *                  mtp_d_q_sin = nullptr;
    const axera_cmm *                  mtp_d_index_cos = nullptr;
    const axera_cmm *                  mtp_d_index_sin = nullptr;
    size_t                             mtp_d_q_cos_b = 0, mtp_d_q_sin_b = 0;
    size_t                             mtp_d_index_cos_b = 0, mtp_d_index_sin_b = 0;

    // Qwen4 DFlash2 direct draft. The kernels and their BF16 weight bank live
    // in a sibling kernels_dflash/ directory, loaded only when --spec-type
    // draft-dflash asked for them.
    struct dflash_rt {
        const kernel *                     k = nullptr;
        std::vector<AX_ENGINE_IO_BUFFER_T> in;
        std::vector<AX_ENGINE_IO_BUFFER_T> out;
        std::map<std::string, int>         in_slot;
        std::map<std::string, int>         out_slot;
        int in_at(const char * name) const {
            auto it = in_slot.find(name);
            return it == in_slot.end() ? -1 : it->second;
        }
        int out_at(const char * name) const {
            auto it = out_slot.find(name);
            return it == out_slot.end() ? -1 : it->second;
        }
    };
    bool                               has_dflash = false;
    bool                               dflash_ready = false;
    bool                               dflash_active = false;
    int                                dflash_verify_rows_req = 0;
    std::string                        dflash_dir;
    std::map<std::string, size_t>      dflash_bank_b;
    std::map<std::string, axera_cmm>   dflash_weights;
    std::map<std::string, size_t>      dflash_dyn_b;
    std::map<std::string, axera_cmm>   dflash_dyn;
    dflash_rt                          dflash_query_rt;
    dflash_rt                          dflash_ctx_rt;
    dflash_rt                          dflash_head_rt;
    dflash_rt                          dflash_query_head_rt;
    dflash_rt                          dflash_selector_rt;
    axera_cmm                          dflash_dk;
    axera_cmm                          dflash_dv;
    axera_cmm                          dflash_ctx_len_buf;
    axera_cmm                          dflash_new_taps;
    axera_cmm                          dflash_cos;
    axera_cmm                          dflash_sin;
    axera_cmm                          dflash_kout;
    axera_cmm                          dflash_vout;
    axera_cmm                          dflash_h7;
    axera_cmm                          dflash_logits;
    axera_cmm                          dflash_x;
    axera_cmm                          dflash_first_id_buf;
    axera_cmm                          dflash_sel_out_ids;
    size_t                             dflash_taps_b = 0;
    size_t                             dflash_h7_b = 0;
    size_t                             dflash_logits_b = 0;
    size_t                             dflash_dk_b = 0;
    int                                dflash_ctx_len = 0;
    int                                dflash_ctx_slots = 2048;
    bool                               dflash_has_query_head = false;
    bool                               dflash_has_selector = false;
    std::vector<int32_t>               dflash_ctx_pos;
    std::vector<float>                 dflash_rope_cos;
    std::vector<float>                 dflash_rope_sin;
    int64_t                            dflash_rope_context = 0;
    // selector walk works from pre-converted weights: the 256x2048 projection
    // runs once per proposal row, so converting BF16 on the fly there dominated
    // the host side of the draft step.
    std::vector<float>                 dflash_sel_proj;
    std::vector<float>                 dflash_h7f;

    struct ple_pref_range {
        size_t off;
        size_t bytes;
    };
    std::mutex                         ple_pref_mu;
    std::condition_variable            ple_pref_cv;
    std::deque<ple_pref_range>         ple_pref_q;
    bool                               ple_pref_stop = false;
    bool                               ple_pref_started = false;
    std::thread                        ple_pref_thr;

    ggml_tensor *                      active_h_nextn = nullptr;
    const std::vector<int> *           active_h_nextn_map = nullptr;

    mapped_file        rope_map;
    std::vector<float> rope_dyn;
    const float *      rope_cos = nullptr;
    const float *      rope_sin = nullptr;
    ngram_cfg      ngram;
    const ggml_tensor * tok_table = nullptr;
    const ggml_tensor * ple_table = nullptr;
    // Q8_0 row views of the two GGUF tables.  The fp8 GGUF points these at its
    // file mapping; the BF16 GGUF's token_embd is converted once into tok_q8.
    std::vector<uint8_t> tok_q8, ple_q8;
    const uint8_t * tok_data = nullptr;
    const uint8_t * ple_data = nullptr;
    axera_cmm       ple_cmm;
    int64_t        tok_row_bytes = 0, ple_row_bytes = 0;
    bool           ple_keep_pages = true;
    bool           ple_cache_enabled = true;
    // The default is demand faulting: the file pages read by the convert pass
    // stay in the kernel page cache, and the next process reuses them without
    // a per-page syscall.  POPULATE/WILLNEED are opt-in prefetch experiments.
    bool           ple_cache_populate = false;
    bool           ple_cache_willneed = false;
    bool           ple_cache_evict_fadvise = false;
    size_t         ple_cache_cap_bytes = 0;
    size_t         ple_page_size = 0;
    const uint8_t * ple_cache_base = nullptr;
    size_t         ple_cache_bytes = 0;
    qwen4exp_ple_pages::cache ple_cache;
    // Bounded direct-mapped cache of converted PLE rows.  A verify step repeats
    // the accepted prefix's densest context row; GNU/Linux page faults dominate
    // the Q8 gather, so a hit avoids both the random page touch and 128 Q8
    // values of NEON conversion.
    struct ple_row_slot {
        int64_t                    key = -1;
        std::vector<ggml_bf16_t>   row;
    };
    std::vector<ple_row_slot>  ple_row_cache;
    size_t                     ple_row_cache_mask = 0;
    std::array<std::mutex, 64> ple_row_cache_mu;
    bool                       ple_row_cache_enabled = false;
    std::atomic<uint64_t>      ple_row_cache_hits{0};
    std::atomic<uint64_t>      ple_row_cache_misses{0};
    bool                       ple_bytecheck = false;
    int                        ple_bytecheck_lines = 0;
    bool                       ple_pread_enabled = false;
    bool                       ple_pread_track = false;
    axera_file_handle          ple_pread_handle;
    // mincore() snapshot of the PLE mapping, taken once per process the first
    // time a prefetch mode needs it.  Empty when the probe failed.
    std::vector<uint8_t> ple_resident;
    bool                 ple_resident_probed = false;

    std::vector<int32_t> tok_hist;
    // The [T, H, W, Z] positions of every processed cell, four int32 per
    // token.  Text-only sequences keep the four axes equal; image tokens make
    // the axes differ, and the indexer still needs the axes of older cells
    // when a decode call rewrites the previous pooled block.
    std::vector<int32_t> pos_hist;
    int64_t              cell = 0;
    std::vector<ggml_bf16_t> xb, pleb;
    // A layer-first group visits every page once per layer.  Every page owns a
    // complete dynamic-input slot so layer L page P always reads P's positions,
    // prefix, cache location and RoPE window rather than the last page filled.
    std::vector<std::map<std::string, axera_cmm>> dyn_pre_pages;
    bool                 ple_pages_queued = false;
    double               prof_prefill_wall_ms = 0.0;
    double               prof_prefill_kernel_ms = 0.0;
    double               prof_full_kernel_ms = 0.0;
    double               prof_tail_kernel_ms = 0.0;
    double               prof_tail_decode_ms = 0.0;
    int64_t              prof_full_pages = 0;
    int64_t              prof_tail_tokens = 0;
    uint64_t             sequence_id = 0;
    bool                 sequence_decode_dumped = false;
    state_side           state_owner = state_side::none;
    bool                 dump_first_group = true;
    bool                 dump_group = false;
    int                  dump_pages = 0;
    std::string          dump_suffix;
    bool                 selfcheck_dec_active = false;
    int                  selfcheck_dec_row = 0;
    std::vector<std::vector<float>> selfcheck_dec_out;
    std::vector<std::vector<float>> selfcheck_dec_mid;
    std::vector<std::vector<float>> selfcheck_dec_mixed_ffn;
    std::vector<std::vector<float>> selfcheck_dec_injection_ffn;
    std::vector<std::vector<float>> selfcheck_dec_moe_out;
    std::vector<float>   selfcheck_dec_ple;

    bool                    nondet_capture = false;
    bool                    nondet_replaying = false;
    int                     nondet_runs = 1;
    int                     nondet_token_cap = 8;
    int                     nondet_group_pages = 0;
    int                     nondet_group_valid_last = 0;
    std::vector<nondet_record> nondet_current;
    std::vector<nondet_record> nondet_baseline;
    std::vector<nondet_record> nondet_prev;
    std::vector<nondet_state_record> nondet_state_baseline;
    std::vector<nondet_state_record> nondet_prev_state;
    bool                    nondet_have_prev = false;
    bool                    nondet_have_first = false;
    nondet_point            nondet_first;
    // tokens, positions, xb and pleb; equal hashes prove the host inputs are
    // equivalent even when a kernel output differs.
    std::array<uint64_t, 4> nondet_inputs{};
    std::array<uint64_t, 4> nondet_inputs_baseline{};
    std::array<uint64_t, 4> nondet_inputs_prev{};
    bool                    nondet_have_inputs = false;
    uint64_t                nondet_state_start = 0;
    uint64_t                nondet_state_start_baseline = 0;

    void init(const std::map<std::string, ggml_tensor *> & t);
    void bind_assets(const kernel & k, bool is_pre, std::set<std::string> & seen, bool verify = false);
    const qsa_tier * pick_tier(const std::vector<qsa_tier> & tiers, int32_t kv) const;
    int32_t qsa_pages_for_context() const;
    void init_layered(const qwen4exp_layers::plan & p, layered_runtime & rt, const kernel & gdn, const kernel & qsa,
                      const kernel & ple, const kernel & head);
    void init_layered_loop40(const qwen4exp_layers::plan & p, layered_runtime & rt, const kernel & loop,
                             const kernel & head);
    void init_layered_group(const qwen4exp_layers::plan & p, layered_runtime & rt);
    double run_layered_group_step(const qwen4exp_layers::plan & p, layered_runtime & rt,
                                  const qwen4exp_layers::group_visit & v, int pages,
                                  int valid_rows = -1, int moe_tier = -1,
                                  const char * role_override = nullptr);
    void load_weights();
    void reset_state();
    void copy_prefill_to_decode(bool invalidate_prefill);
    void copy_decode_to_prefill(bool invalidate_decode);
    void init_ple_cache();
    void init_ple_row_cache();
    void probe_ple_residency();
    void track_ple_pages(const std::vector<int64_t> & rows, int T, int heads,
                         std::vector<uint32_t> & cold);
    void gather_ngram(const int32_t * tokens, int T, int64_t c0);
    void gather_token_rows(const int32_t * tokens, int T);
    void gather_embd_rows(const ggml_tensor * embd, int T);
    void gather_mixed_rows(const ggml_tensor * embd, const ggml_tensor * slots,
                           const ggml_tensor * token_ids, int T, std::vector<int32_t> & real_tokens);
    int32_t pos_at(int64_t cell, int axis, const int32_t * batch_pos4, int64_t batch_c0, int batch_T) const;
    void fill_rope(int64_t p, int n, int pooled, bool is_pre, const int32_t * positions = nullptr,
                   const int32_t * pos4 = nullptr, bool mrope = false, bool verify = false,
                   int valid = -1, int prefill_page = -1);
    void fill_dynamic(bool is_pre, int64_t c0, int T, const int32_t * positions,
                      const int32_t * pos4, bool mrope, bool prefill_call, int64_t src_row = 0,
                      const kernel * only = nullptr,
                      bool verify = false, int valid = -1, int prefill_page = -1);
    void run(const kernel & k, bool is_pre);
    void run_layered_call(const qwen4exp_layers::plan & p, layered_runtime & rt, bool decode,
                          const qwen4exp_layers::call & c, int res_in, int res_out,
                          const std::string & page_tag);
    void run_layered_prefill(int64_t c0, int T, int64_t src_row, const int32_t * positions,
                             const int32_t * pos4, bool mrope, const int32_t * out_rows,
                             ggml_tensor * logits);
    void run_layered_decode(int64_t c0, int src_row);
    void run_selfcheck_page(int64_t page_c0, int src_row, const int32_t * positions,
                            const int32_t * pos4, bool mrope, int rows,
                            const selfcheck_page_data & pre, const std::string & dir,
                            int page_index, int token_cap);
    void run_layered_loop40(int64_t c0);
    void run_layered_loop40_kernel(int64_t c0);
    void run_layered_decode_steps(int64_t c0);
    void run_layered_decode_selfcheck(int64_t c0);
    void run_dec_head_full(int64_t c0);
    bool run_dec_head_topk();
    void load_mtp_weights();
    void init_ver4_loop40(const kernel * loop_override = nullptr, const kernel * head_override = nullptr);
    void init_mtp();
    void ensure_mtp_ready();
    void init_dflash();
    std::string dflash_resolve_dir() const;
    bool dflash_package_present() const;
    void export_ver4_taps(int rows);
    void export_ver4_taps_at(int rows, int src_base, int dst_base);
    void verify4_chain_state(int row, int64_t next_c0);
    void run_verify4_segment(int64_t c0_seg, int src_row, int nseg, int base,
                             const int32_t * positions, bool mrope);
    void dflash_trim(int32_t pos0);
    bool dflash_append_direct(const float * taps, const int32_t * positions, int n);
    bool dflash_draft_direct(int32_t first_id, int32_t pos0, int n, int32_t * out_ids);
    bool dflash_direct_available_cb() const;
    static bool dflash_available_trampoline(void * user) {
        return static_cast<const qwen4exp *>(user)->dflash_direct_available_cb();
    }
    static int dflash_n_max_trampoline(void *) { return 7; }
    static int dflash_layers_trampoline(int32_t * out, int max_n, void *) {
        static const int32_t layers[5] = { 20, 24, 28, 32, 36 };
        const int n = std::min(max_n, 5);
        for (int i = 0; i < n; ++i) {
            out[i] = layers[i];
        }
        return n;
    }
    static bool dflash_reset_trampoline(void * user) {
        auto * self = static_cast<qwen4exp *>(user);
        self->dflash_ctx_len = 0;
        self->dflash_ctx_pos.assign(2048, -1);
        return true;
    }
    static bool dflash_context_trampoline(const float * taps, const int32_t * positions, int n, void * user) {
        return static_cast<qwen4exp *>(user)->dflash_append_direct(taps, positions, n);
    }
    static bool dflash_draft_trampoline(int32_t first_id, int32_t pos0, int n, int32_t * out_ids, void * user) {
        return static_cast<qwen4exp *>(user)->dflash_draft_direct(first_id, pos0, n, out_ids);
    }
    void export_h_nextn_rows(const axera_cmm & src, size_t src_row_off, int64_t dst_row0, int n_rows);
    void run_layered_verify(int64_t c0, int src_row);
    void run_verify4_loop40(int64_t c0, int src_row, int n_valid, const int32_t * positions,
                            const int32_t * pos4, bool mrope);
    void dflash_rowdec_compare(int64_t c0, int src_row, int n_valid, const int32_t * positions,
                               bool snapshot_only = false);
    void reset_mtp_state();
    int64_t ensure_mtp_window(int64_t target_pos, int n_steps);
    void fill_mtp_step_dyn_fast(int64_t cell_pos, int32_t linear_pos);
    bool run_mtp_chain_direct(int32_t first_id, int32_t pos0, const float * h_in, int n_chain, int32_t * out_ids);
    static bool direct_mtp_chain_trampoline(int32_t first_id, int32_t pos0, const float * h_in,
                                            int n_chain, int32_t * out_ids, void * user) {
        return static_cast<qwen4exp *>(user)->run_mtp_chain_direct(first_id, pos0, h_in, n_chain, out_ids);
    }
    void verify_rewind(int64_t c0);
    ggml_status compute_mtp(ggml_cgraph * g);
    void enqueue_ple_prefetch_tail(const std::vector<int64_t> & tail);
    void nondet_capture_step(const qwen4exp_layers::plan & p, layered_runtime & rt,
                             const qwen4exp_layers::group_visit & v, int pages, int valid_rows);
    void nondet_snapshot_state(std::vector<nondet_state_record> & out);
    void nondet_record_inputs(const int32_t * tokens, int T, const int32_t * pos4);
    bool nondet_compare_against(const std::vector<nondet_record> & ref,
                                const std::vector<nondet_state_record> & ref_state,
                                int run, const char * label, bool update_first);
    bool nondet_compare_run(int run);
    void dump_sequence_decode_state(int64_t c0);
    void publish(const axera_cmm & out, int out_row, ggml_tensor * logits, int graph_row, int64_t cell);
    // Publish a page of requested logits rows.  The source rows are page-relative
    // and the graph rows are the llama output rows.  Only the requested rows are
    // invalidated and copied; a full 256-row page is ~242 MiB and generation
    // usually asks for one row.
    void publish_many(const axera_cmm & out, const int * src_rows, const int * graph_rows, int n,
                      ggml_tensor * logits, int64_t cell_base);
};

const qwen4exp::qsa_tier * qwen4exp::pick_tier(const std::vector<qsa_tier> & tiers, int32_t kv) const {
    const qsa_tier * best = nullptr;
    for (const qsa_tier & t : tiers) {
        if (kv <= t.max_kv && (!best || t.max_kv < best->max_kv)) {
            best = &t;
        }
    }
    if (!best && !tiers.empty()) {
        best = &tiers.back();
    }
    return best;
}

int32_t qwen4exp::qsa_pages_for_context() const {
    // A request at the -c limit may reach kv_length == context, and the runtime
    // selects the smallest tier whose capacity covers that length.  The state
    // bank must therefore be the smallest tier that still covers -c, not the
    // largest tier whose capacity is below -c.
    auto covering_pages = [&](const std::vector<qsa_tier> & tiers) -> int32_t {
        int32_t pages = 0;
        for (const qsa_tier & t : tiers) {
            if (t.max_kv >= context && (pages == 0 || t.pages < pages)) {
                pages = t.pages;
            }
        }
        return pages;
    };
    int32_t pages = 0;
    pages = std::max(pages, covering_pages(pre_qsa_tiers));
    pages = std::max(pages, covering_pages(dec_qsa_tiers));
    pages = std::max(pages, covering_pages(dec_loop_tiers));
    if (pages == 0) {
        pages = context / PAGE;
    }
    return pages;
}

void qwen4exp::bind_assets(const kernel & k, bool is_pre, std::set<std::string> & seen, bool verify) {
    // A state bank is one physical buffer bound by prefix: each tier image
    // declares the part it uses.  Keep the maximum here and let the kernel's
    // own io_desc bytes select its prefix in axera_io(state, d.bytes).
    auto bind_size = [&](std::map<std::string, size_t> & sizes, const io_desc & d) {
        auto [it, inserted] = sizes.emplace(d.name, d.bytes);
        if (!inserted && d.bytes > it->second) {
            it->second = d.bytes;
        }
        if (is_pre || !verify) {
            auto & per_role = role_state_b[k.desc->role];
            auto [ri, rinserted] = per_role.emplace(d.name, d.bytes);
            if (!rinserted && d.bytes > ri->second) {
                ri->second = d.bytes;
            }
        }
    };
    for (const io_desc & d : k.desc->in) {
        if (state_names.count(d.name)) {
            bind_size(is_pre ? state_pre_b : state_dec_b, d);
        } else if (dynamic_names.count(d.name)) {
            bind_size(verify ? dyn_ver_b : (is_pre ? dyn_pre_b : dyn_dec_b), d);
        } else if (layered_io_names.count(d.name) || ver4_row_state_names.count(d.name)) {
            continue;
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
    const std::string default_file = j.at("file").get<std::string>();
    struct bank_file {
        std::string path;
        int         fd   = -1;
        size_t      size = 0;
        ~bank_file() {
            if (fd >= 0) {
                close(fd);
            }
        }
    };
    std::map<std::string, bank_file> files;
    auto get_file = [&](const std::string & name) -> bank_file & {
        auto [it, inserted] = files.emplace(name, bank_file{});
        if (!inserted) {
            return it->second;
        }
        it->second.path = asset_path(man, name.c_str());
        it->second.fd = open(it->second.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (it->second.fd < 0) {
            GGML_ABORT("axera qwen4exp: cannot open bank file %s: %s\n", it->second.path.c_str(),
                       strerror(errno));
        }
        struct stat st;
        if (fstat(it->second.fd, &st) != 0 || st.st_size <= 0) {
            GGML_ABORT("axera qwen4exp: cannot stat bank file %s: %s\n", it->second.path.c_str(),
                       strerror(errno));
        }
        it->second.size = (size_t) st.st_size;
        if (name == default_file && it->second.size != j.at("bytes").get<size_t>()) {
            GGML_ABORT("axera qwen4exp: bank file %s size %zu, index %zu\n", it->second.path.c_str(),
                       it->second.size, j.at("bytes").get<size_t>());
        }
        return it->second;
    };
    size_t total = 0;
    for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
        total += it.value().at("bytes").get<size_t>();
    }
    GGML_LOG_INFO("axera qwen4exp: loading %zu weight banks, %.3f GiB (default %s)\n",
                  (size_t) j.at("banks").size(), total / 1073741824.0, default_file.c_str());
    std::vector<char> buf(64u << 20);
    size_t done = 0, last_log = 0;
    const int64_t t0 = ggml_time_us();
    for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
        const std::string name = it.key();
        const std::string file = it.value().value("file", default_file);
        const uint64_t off = it.value().at("off").get<uint64_t>();
        const size_t   n   = it.value().at("bytes").get<size_t>();
        bank_file &     bf  = get_file(file);
        if (off > bf.size || n > bf.size - off) {
            GGML_ABORT("axera qwen4exp: bank %s range [%llu,%llu) exceeds %s (%zu bytes)\n",
                       name.c_str(), (unsigned long long) off,
                       (unsigned long long) (off + n), bf.path.c_str(), bf.size);
        }
        axera_cmm      c   = axera_cmm_alloc_raw(n);
        size_t         p   = 0;
        while (p < n) {
            const size_t k = std::min(n - p, buf.size());
            size_t       got = 0;
            while (got < k) {
                ssize_t r = pread(bf.fd, (char *) c->vir + p + got, k - got,
                                  (off_t) (off + p + got));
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
        posix_fadvise(bf.fd, (off_t) off, (off_t) n, POSIX_FADV_DONTNEED);
        weights[name] = std::move(c);
        weight_bytes[name] = n;
    }
    GGML_LOG_INFO("axera qwen4exp: weight banks loaded in %.1f s\n", (ggml_time_us() - t0) / 1e6);
}

void qwen4exp::init(const std::map<std::string, ggml_tensor *> & t) {
    if (man.has("decode")) {
        dec = &man.get("decode");
    }
    if (man.has("prefill")) {
        pre = &man.get("prefill");
    }

    const std::string manifest_path = man.dir + "/manifest.json";
    std::ifstream fm(manifest_path);
    if (!fm.good()) {
        GGML_ABORT("axera qwen4exp: cannot read %s\n", manifest_path.c_str());
    }
    std::stringstream manifest_text;
    manifest_text << fm.rdbuf();
    nlohmann::json manifest_json = nlohmann::json::parse(manifest_text.str());
    if (manifest_json.contains("prefill_layers")) {
        try {
            layered_plan = qwen4exp_layers::parse_prefill(manifest_text.str());
            layered      = true;
        } catch (const std::invalid_argument & e) {
            GGML_ABORT("axera qwen4exp: %s: %s\n", manifest_path.c_str(), e.what());
        }
    }
    if (manifest_json.contains("decode_layers")) {
        try {
            layered_dec_plan = qwen4exp_layers::parse_decode(manifest_text.str());
            layered_dec      = true;
        } catch (const std::invalid_argument & e) {
            GGML_ABORT("axera qwen4exp: %s: %s\n", manifest_path.c_str(), e.what());
        }
    }
    if (manifest_json.contains("verify_layers")) {
        try {
            layered_ver_plan = qwen4exp_layers::parse_verify(manifest_text.str());
            layered_ver      = true;
        } catch (const std::invalid_argument & e) {
            GGML_ABORT("axera qwen4exp: %s: %s\n", manifest_path.c_str(), e.what());
        }
    }
    if (!layered && !pre) {
        GGML_ABORT("axera qwen4exp: manifest %s has neither a fused prefill kernel nor prefill_layers\n",
                   man.dir.c_str());
    }
    const int64_t package_context = man.context;
    context = package_context;
    const uint32_t requested_ctx = axera_n_ctx();
    if (requested_ctx > 0) {
        // The package is the upper bound.  A smaller -c must not allocate the
        // maximum bank; a larger -c is clamped and reported.
        const int64_t req = (int64_t) requested_ctx;
        if (req > package_context) {
            GGML_LOG_WARN("axera qwen4exp: -c %lld exceeds package context %lld; clamping\n",
                          (long long) req, (long long) package_context);
        }
        context = std::min<int64_t>(req, package_context);
    }
    if (context <= 0 || context % PAGE) {
        GGML_ABORT("axera qwen4exp: context %lld is not a multiple of %d\n", (long long) context, PAGE);
    }
    pages_dec = (int) (context / PAGE);

    auto parse_tiers = [&](const char * key, std::vector<qsa_tier> & out) {
        const auto it = manifest_json.find(key);
        if (it == manifest_json.end()) {
            return;
        }
        if (!it->is_array()) {
            GGML_ABORT("axera qwen4exp: %s must be an array\n", key);
        }
        for (const auto & e : *it) {
            qsa_tier t;
            t.role   = e.at("role").get<std::string>();
            t.max_kv = e.at("max_kv").get<int32_t>();
            t.pages  = e.at("pages").get<int32_t>();
            if (t.role.empty() || t.max_kv <= 0 || t.pages <= 0 ||
                t.max_kv > t.pages * PAGE || t.pages > package_context / PAGE) {
                GGML_ABORT("axera qwen4exp: invalid %s entry %s\n", key, t.role.c_str());
            }
            out.push_back(std::move(t));
        }
        std::sort(out.begin(), out.end(),
                  [](const qsa_tier & a, const qsa_tier & b) { return a.max_kv < b.max_kv; });
    };
    parse_tiers("qsa_tiers", pre_qsa_tiers);
    parse_tiers("dec_qsa_tiers", dec_qsa_tiers);
    parse_tiers("dec_loop_tiers", dec_loop_tiers);
    if (!pre_qsa_tiers.empty() && pre_qsa_tiers.front().max_kv < (int32_t) PAGE) {
        GGML_ABORT("axera qwen4exp: qsa_tiers must start at <= one page\n");
    }

    const std::string cfg_path = asset_path(man, "qwen4exp.json");
    std::ifstream fc(cfg_path);
    if (!fc.good()) {
        GGML_ABORT("axera qwen4exp: cannot read %s\n", cfg_path.c_str());
    }
    nlohmann::json cj;
    fc >> cj;

    qwen4exp_layers::model_config mc;
    // The old JSON files carry only the n-gram tables.  The dimensions they
    // do carry are optional and override the descriptors; call schedules and
    // image IO remain the source of truth for the rest.
    config_from_json(mc, cj, cfg_path.c_str());
    if (layered) {
        merge_model_config(mc, layered_plan.model, "prefill_layers");
    }
    if (layered_dec) {
        merge_model_config(mc, layered_dec_plan.model, "decode_layers");
    }
    if (layered_ver) {
        merge_model_config(mc, layered_ver_plan.model, "verify_layers");
    }

    tok_table = t.at("token_embd.weight");
    ple_table = t.at("per_layer_token_embd.weight");
    auto merge_tensor_dim = [&](int & dst, int64_t got, const char * what) {
        if (got <= 0 || got > INT32_MAX) {
            GGML_ABORT("axera qwen4exp: %s has invalid width %lld\n", what, (long long) got);
        }
        if (dst != 0 && dst != (int) got) {
            GGML_ABORT("axera qwen4exp: %s width %lld disagrees with model config %d\n", what,
                       (long long) got, dst);
        }
        dst = (int) got;
    };
    merge_tensor_dim(mc.hidden, tok_table->ne[0], "token_embd");
    merge_tensor_dim(mc.vocab, tok_table->ne[1], "token_embd");
    merge_tensor_dim(mc.ngram_row_elems, ple_table->ne[0], "per_layer_token_embd");
    merge_tensor_dim(mc.ple_vocab, ple_table->ne[1], "per_layer_token_embd");

    hidden    = mc.hidden;
    branches  = mc.branches;
    vocab     = mc.vocab;
    rotary    = mc.rotary;
    index_row = mc.ngram_row_elems;
    index_compress = mc.index_compress_ratio;
    n_layers  = mc.n_layers;
    n_gdn     = mc.n_gdn;
    n_qsa     = mc.n_qsa;
    layer_qsa.assign((size_t) n_layers, false);
    for (int layer = 0; layer < n_layers && layer < (int) mc.layer_types.size(); ++layer) {
        layer_qsa[(size_t) layer] = mc.layer_types[(size_t) layer] == "full_attention";
    }
    if (hidden <= 0 || branches <= 0 || vocab <= 0 || rotary <= 0 || index_row <= 0 || n_layers <= 0 ||
        n_gdn <= 0 || n_qsa <= 0) {
        GGML_ABORT("axera qwen4exp: incomplete model config (hidden=%d branches=%d vocab=%d rotary=%d "
                   "index_row=%d layers=%d gdn=%d qsa=%d)\n", hidden, branches, vocab, rotary, index_row,
                   n_layers, n_gdn, n_qsa);
    }
    if ((int) mc.layer_types.size() != n_layers) {
        GGML_ABORT("axera qwen4exp: model config has %zu layer types, expected %d\n", mc.layer_types.size(), n_layers);
    }
    if (n_gdn + n_qsa != n_layers) {
        GGML_ABORT("axera qwen4exp: %d GDN + %d QSA layers do not add up to %d\n", n_gdn, n_qsa, n_layers);
    }
    GGML_LOG_INFO("axera qwen4exp: model_config hidden=%d branches=%d vocab=%d rotary=%d index_row=%d "
                  "layers=%d (%d GDN + %d QSA)%s\n", hidden, branches, vocab, rotary, index_row, n_layers,
                  n_gdn, n_qsa, mc.ple_layers.empty() ? "" : " with PLE");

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
    if (dec) {
        bind_assets(*dec, false, seen);
    }
    if (pre) {
        bind_assets(*pre, true, seen);
    }
    const bool dec_loop_only = layered_dec && man.has("dec_loop40") &&
        (!man.has("dec_gdn") || !man.has("dec_qsa") || !man.has("dec_ple"));
    if (layered) {
        if (layered_plan.layer_first) {
            bind_assets(man.get("pre_gdn"), true, seen);
            bind_assets(man.get("pre_qsa"), true, seen);
            if (man.has("pre_qsa_causal")) {
                bind_assets(man.get("pre_qsa_causal"), true, seen);
            }
            for (const qwen4exp_layers::moe_tier & t : layered_plan.moe_tiers) {
                bind_assets(man.get(t.role), true, seen);
            }
        } else {
            bind_assets(man.get("layer_gdn"), true, seen);
            bind_assets(man.get("layer_qsa"), true, seen);
        }
        bind_assets(man.get("ple"), true, seen);
        bind_assets(man.get("head"), true, seen);
    }
    if (layered_dec) {
        if (!dec_loop_only) {
            bind_assets(man.get("dec_gdn"), false, seen);
            bind_assets(man.get("dec_qsa"), false, seen);
            bind_assets(man.get("dec_ple"), false, seen);
        }
        bind_assets(man.get("dec_head"), false, seen);
    }
    // R16 single-launch decode.  These roles are optional: a manifest without
    // them keeps the legacy per-layer decode path unchanged.
    if (man.has("dec_loop40")) {
        bind_assets(man.get("dec_loop40"), false, seen);
    }
    if (man.has("dec_head_topk")) {
        bind_assets(man.get("dec_head_topk"), false, seen);
    }
    if (man.has("dec_head_select")) {
        bind_assets(man.get("dec_head_select"), false, seen);
    }
    if (layered_ver) {
        bind_assets(man.get("ver_gdn"), false, seen, true);
        bind_assets(man.get("ver_qsa"), false, seen, true);
        bind_assets(man.get("ver_ple"), false, seen, true);
        bind_assets(man.get("ver_head"), false, seen, true);
    }
    // Defer ver_loop40 / ver_head / MTP kernel loading and CMM allocations until MTP is active
    // (ensure_mtp_ready() is invoked during ctx_dft prewarm or on first MTP use).

    for (const qsa_tier & t : pre_qsa_tiers) {
        bind_assets(man.get(t.role), true, seen);
    }
    for (const qsa_tier & t : dec_qsa_tiers) {
        bind_assets(man.get(t.role), false, seen);
    }
    for (const qsa_tier & t : dec_loop_tiers) {
        bind_assets(man.get(t.role), false, seen);
    }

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

    const std::string rope_path = asset_path(man, "rope.bin");
    const size_t rope_row_bytes = (size_t) rotary * sizeof(float) * 2;
    bool rope_from_file = false;
    if (std::ifstream(rope_path).good()) {
        rope_map.open_read(rope_path);
        if (rope_map.n >= rope_row_bytes && rope_map.n % rope_row_bytes == 0) {
            const int64_t file_ctx = (int64_t) (rope_map.n / rope_row_bytes);
            if (file_ctx >= context) {
                rope_context = file_ctx;
                rope_cos = (const float *) rope_map.p;
                rope_sin = rope_cos + (size_t) rope_context * rotary;
                rope_from_file = true;
            }
        }
    }
    if (!rope_from_file) {
        rope_context = std::max<int64_t>(context, package_context);
        const double rope_theta = cj.value("rope_theta", 10000000.0);
        rope_dyn.resize((size_t) rope_context * rotary * 2);
        float * c_out = rope_dyn.data();
        float * s_out = c_out + (size_t) rope_context * rotary;
        std::vector<double> inv_freq((size_t) rotary);
        for (int j = 0; j < rotary; ++j) {
            inv_freq[(size_t) j] = 1.0 / std::pow(rope_theta, (2.0 * j) / (2.0 * rotary));
        }
        for (int64_t pos = 0; pos < rope_context; ++pos) {
            for (int j = 0; j < rotary; ++j) {
                const double ang = (double) pos * inv_freq[(size_t) j];
                c_out[(size_t) pos * rotary + j] = (float) std::cos(ang);
                s_out[(size_t) pos * rotary + j] = (float) std::sin(ang);
            }
        }
        rope_cos = c_out;
        rope_sin = s_out;
        GGML_LOG_INFO("axera qwen4exp: generated dynamic RoPE table for %lld positions (theta=%.1f, rotary=%d)\n",
                      (long long) rope_context, rope_theta, rotary);
    }

    auto prepare_q8_table = [&](const ggml_tensor * tbl, const char * what,
                                std::vector<uint8_t> & hold, const uint8_t *& rows, int64_t & row_bytes) {
        const int64_t width = tbl->ne[0];
        row_bytes = (int64_t) ggml_row_size(GGML_TYPE_Q8_0, width);
        if (tbl->type == GGML_TYPE_Q8_0) {
            rows = (const uint8_t *) tbl->data;
            return;
        }
        if (tbl->type != GGML_TYPE_BF16) {
            GGML_ABORT("axera qwen4exp: %s is %s [%lld], expected Q8_0 or BF16\n",
                       what, ggml_type_name(tbl->type), (long long) width);
        }
        axera_timer timer("qwen4exp host_convert_gguf_q8");
        const int64_t t0 = ggml_time_us();
        bf16_table_to_q8(tbl, hold, row_bytes);
        rows = hold.data();
        const double sec = (ggml_time_us() - t0) / 1e6;
        GGML_LOG_INFO("axera qwen4exp: %s BF16 [%lld,%lld] -> Q8_0 %.1f -> %.1f MiB in %.2f s "
                      "(%zu chunks on the host pool)\n",
                      what, (long long) width, (long long) ggml_nrows(tbl),
                      (double) ggml_nbytes(tbl) / 1048576.0, (double) hold.size() / 1048576.0, sec,
                      (size_t) ((ggml_nrows(tbl) + 255) / 256));
        // The source mapping is no longer read; its pages can go back to the
        // page cache while the Q8_0 copy stays in host memory.
        axera_drop_mapped(tbl, true);
    };
    prepare_q8_table(tok_table, "token_embd", tok_q8, tok_data, tok_row_bytes);
    prepare_q8_table(ple_table, "per_layer_token_embd", ple_q8, ple_data, ple_row_bytes);
    const char * ple_keep_pages_env = std::getenv("GGML_AXERA_Q4E_PLE_KEEP_PAGES");
    ple_keep_pages = !ple_keep_pages_env || !*ple_keep_pages_env ||
        std::atoi(ple_keep_pages_env) != 0;
    const char * ple_cmm_env = std::getenv("GGML_AXERA_Q4E_PLE_CMM");
    if (ple_q8.empty() && ple_cmm_env && *ple_cmm_env && std::atoi(ple_cmm_env) != 0) {
        axera_timer t("qwen4exp host_ple_table_cmm");
        const size_t bytes = ggml_nbytes(ple_table);
        constexpr size_t CHUNK = 64u << 20;
        const int64_t chunks = (int64_t) ((bytes + CHUNK - 1) / CHUNK);
        GGML_LOG_INFO("axera qwen4exp: copying %.2f GiB PLE table to CMM\n",
                      bytes / 1073741824.0);
        ple_cmm = axera_cmm_alloc_raw(bytes);
        axera_host_pool().run(chunks, [&](int64_t i) {
            const size_t off = (size_t) i * CHUNK;
            const size_t n = std::min(CHUNK, bytes - off);
            std::memcpy((uint8_t *) ple_cmm->vir + off, ple_data + off, n);
        });
        ple_data = (const uint8_t *) ple_cmm->vir;
        ple_pages_queued = true;
        axera_drop_file_pages(ple_table);
    }

    init_ple_row_cache();
    init_ple_cache();

    load_weights();
    qsa_paged_layout = state_pre_b.count("qsa_index_cache") || state_dec_b.count("qsa_index_cache") ||
                       state_pre_b.count("qsa_raw_tail") || state_dec_b.count("qsa_raw_tail");
    if (qsa_paged_layout) {
        if (state_pre_b.count("qsa_raw") || state_pre_b.count("qsa_pooled") ||
            state_dec_b.count("qsa_raw") || state_dec_b.count("qsa_pooled")) {
            GGML_ABORT("axera qwen4exp: mixed legacy (qsa_raw/qsa_pooled) and paged (qsa_index_cache/qsa_raw_tail) kernels\n");
        }
        size_t pages_bytes = 0;
        if (dyn_pre_b.count("pages")) pages_bytes = dyn_pre_b.at("pages");
        else if (dyn_dec_b.count("pages")) pages_bytes = dyn_dec_b.at("pages");
        if (pages_bytes == 0 || pages_bytes % sizeof(int32_t) != 0) {
            GGML_ABORT("axera qwen4exp: paged QSA kernels require int32 pages input\n");
        }
        qsa_max_pages = (int32_t) (pages_bytes / sizeof(int32_t));
        if (pages_dec <= 0 || pages_dec > qsa_max_pages) {
            GGML_ABORT("axera qwen4exp: -c %lld (%d pages) exceeds compiled paged QSA limit %d pages\n",
                       (long long) context, pages_dec, qsa_max_pages);
        }
        size_t paged_total_alloc = 0;
        size_t paged_total_decl = 0;
        auto scale_map = [&](std::map<std::string, size_t> & sizes, bool count) {
            for (const char * n : { "qsa_cache", "qsa_index_cache", "qsa_raw_tail" }) {
                auto it = sizes.find(n);
                if (it == sizes.end()) continue;
                if (it->second % (size_t) qsa_max_pages != 0) {
                    GGML_ABORT("axera qwen4exp: paged state %s (%zu B) not divisible by max_pages %d\n",
                               n, it->second, qsa_max_pages);
                }
                const size_t decl = it->second;
                const size_t alloc = (decl / (size_t) qsa_max_pages) * (size_t) pages_dec;
                it->second = alloc;
                if (count) {
                    paged_total_decl += decl;
                    paged_total_alloc += alloc;
                }
            }
        };
        scale_map(state_pre_b, true);
        scale_map(state_dec_b, state_pre_b.empty());
        GGML_LOG_INFO("axera qwen4exp: unified paged QSA pool: -c %lld allocates %d/%d pages (%.2f MiB vs %.2f MiB max)\n",
                      (long long) context, pages_dec, qsa_max_pages,
                      paged_total_alloc / 1048576.0, paged_total_decl / 1048576.0);
    }
    if (!qsa_paged_layout && (!pre_qsa_tiers.empty() || !dec_qsa_tiers.empty())) {
        const int32_t active_pages = qsa_pages_for_context();
        auto active_role = [&](const std::vector<qsa_tier> & tiers) -> const qsa_tier * {
            const qsa_tier * best = nullptr;
            for (const qsa_tier & t : tiers) {
                if (t.pages < active_pages) continue;
                if (!best || t.pages < best->pages ||
                    (t.pages == best->pages && t.max_kv < best->max_kv)) {
                    best = &t;
                }
            }
            if (!best && !tiers.empty()) best = &tiers.back();
            return best;
        };
        auto cap_map = [&](std::map<std::string, size_t> & sizes,
                           const std::vector<qsa_tier> & tiers) {
            const qsa_tier * r = active_role(tiers);
            if (!r) return;
            const auto & per_role = role_state_b[r->role];
            for (const char * n : { "qsa_cache", "qsa_raw", "qsa_pooled" }) {
                auto it = per_role.find(n);
                if (it != per_role.end() && sizes.count(n)) {
                    sizes[n] = it->second;
                }
            }
        };
        cap_map(state_pre_b, pre_qsa_tiers);
        cap_map(state_dec_b, dec_qsa_tiers);
        if (!dec_loop_tiers.empty()) {
            // The loop kernel is the production decode path; size its state
            // from the same active tier as the per-layer decode kernels.
            const qsa_tier * r = active_role(dec_loop_tiers);
            if (r) {
                const auto & per_role = role_state_b[r->role];
                for (const char * n : { "qsa_cache", "qsa_raw", "qsa_pooled" }) {
                    auto it = per_role.find(n);
                    if (it != per_role.end() && state_dec_b.count(n)) {
                        state_dec_b[n] = std::max(state_dec_b[n], it->second);
                    }
                }
            }
        }
        GGML_LOG_INFO("axera qwen4exp: -c %lld selects QSA tier with %d pages\n",
                      (long long) context, active_pages);
        auto check_fit = [&](const std::vector<qsa_tier> & tiers,
                             const std::map<std::string, size_t> & sizes) {
            for (const qsa_tier & t : tiers) {
                if (t.max_kv > context) continue;
                const kernel & k = man.get(t.role);
                for (const io_desc & d : k.desc->in) {
                    if (!state_names.count(d.name)) continue;
                    auto it = sizes.find(d.name);
                    if (it == sizes.end() || d.bytes > it->second) {
                        GGML_ABORT("axera qwen4exp: tier %s needs %zu bytes of %s, -c %lld allocates %zu\n",
                                   t.role.c_str(), d.bytes, d.name.c_str(), (long long) context,
                                   it == sizes.end() ? (size_t) 0 : it->second);
                    }
                }
            }
        };
        check_fit(pre_qsa_tiers, state_pre_b);
        check_fit(dec_qsa_tiers, state_dec_b);
        check_fit(dec_loop_tiers, state_dec_b);
    }
    for (const auto & [n, bytes] : state_pre_b) state_pre[n] = axera_cmm_alloc(bytes);
    const bool share_state_env = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_SHARED_STATE");
        return !e || !*e || std::atoi(e) != 0;
    }();
    // The selfcheck page harness snapshots prefill state by copying it into the
    // decode buffers and then replays decode in place; it needs two buffers.
    const char * tail_env_load = std::getenv("GGML_AXERA_Q4E_TAIL_PREFILL");
    const bool tail_prefill_load = tail_env_load && *tail_env_load
        ? std::atoi(tail_env_load) != 0 : layered_plan.tail_prefill;
    const bool selfcheck_env = std::getenv("GGML_AXERA_Q4E_SELFCHECK") != nullptr;
    bool share_state = share_state_env && layered_plan.layer_first && tail_prefill_load &&
        !selfcheck_env;
    share_state = share_state && qwen4exp_state::shareable_state(state_pre_b, state_dec_b);
    for (const auto & [n, bytes] : state_dec_b) {
        state_dec[n] = share_state ? axera_cmm_view(state_pre.at(n).get(), 0, bytes)
                                   : axera_cmm_alloc(bytes);
    }
    state_shared = share_state;
    {
        const char * sc = std::getenv("GGML_AXERA_Q4E_DEC_SELFCHECK");
        dec_selfcheck = sc && *sc && std::atoi(sc) != 0 && man.has("dec_loop40");
        if (dec_selfcheck && dec_loop_only) {
            GGML_ABORT("axera qwen4exp: GGML_AXERA_Q4E_DEC_SELFCHECK requires per-layer dec_gdn/dec_qsa/dec_ple\n");
        }
        const char * sct = std::getenv("GGML_AXERA_Q4E_DEC_SELFCHECK_TOKENS");
        if (sct && *sct) {
            dec_selfcheck_tokens = std::max(0, std::atoi(sct));
        }
        if (dec_selfcheck) {
            size_t sn = 0;
            for (const auto & [n, bytes] : state_dec_b) {
                state_sc[n] = axera_cmm_alloc(bytes);
                sn += bytes;
            }
            GGML_LOG_INFO("axera qwen4exp: decode selfcheck shadow state %.3f MiB, per-layer report for the first %d tokens\n",
                          sn / 1048576.0, dec_selfcheck_tokens);
        }
    }
    for (const auto & [n, bytes] : dyn_pre_b) dyn_pre[n] = axera_cmm_alloc_raw(bytes);
    for (const auto & [n, bytes] : dyn_dec_b) dyn_dec[n] = axera_cmm_alloc_raw(bytes);
    for (const auto & [n, bytes] : dyn_ver_b) dyn_ver[n] = axera_cmm_alloc_raw(bytes);
    if (layered && layered_plan.layer_first) {
        dyn_pre_pages.resize((size_t) layered_plan.max_pages);
        for (auto & page : dyn_pre_pages) {
            for (const auto & [n, bytes] : dyn_pre_b) {
                page[n] = axera_cmm_alloc_raw(bytes);
            }
        }
    }
    if (pre) {
        out_pre_b = pre->desc->out.at(0).bytes;
        out_pre   = axera_cmm_alloc_raw(out_pre_b);
    }
    if (dec) {
        out_dec_b = dec->desc->out.at(0).bytes;
        out_dec   = axera_cmm_alloc_raw(out_dec_b);
    }
    if (layered) {
        if (layered_plan.layer_first) {
            init_layered_group(layered_plan, layered_rt);
        } else {
            init_layered(layered_plan, layered_rt, man.get("layer_gdn"), man.get("layer_qsa"), man.get("ple"),
                         man.get("head"));
        }
    }
    if (layered_dec) {
        if (dec_loop_only) {
            init_layered_loop40(layered_dec_plan, layered_dec_rt, man.get("dec_loop40"), man.get("dec_head"));
        } else {
            init_layered(layered_dec_plan, layered_dec_rt, man.get("dec_gdn"), man.get("dec_qsa"), man.get("dec_ple"),
                         man.get("dec_head"));
        }
    }
    if (layered_ver) {
        init_layered(layered_ver_plan, layered_ver_rt, man.get("ver_gdn"), man.get("ver_qsa"),
                     man.get("ver_ple"), man.get("ver_head"));
        const int rows = layered_ver_plan.rows;
        if (!state_dec_b.count("gdn_state") || !state_dec_b.count("gdn_conv") ||
            !state_dec_b.count("ple_state")) {
            GGML_ABORT("axera qwen4exp: verify roles do not expose the live GDN/conv/PLE state\n");
        }
        gdn_state_layer_b = state_dec_b.at("gdn_state") / (size_t) n_gdn;
        gdn_conv_layer_b  = state_dec_b.at("gdn_conv") / (size_t) n_gdn;
        ple_state_b       = state_dec_b.at("ple_state");
        auto out_bytes = [&](const char * role, const char * name) {
            const kernel & k = man.get(role);
            const int idx = k.find_output(name);
            if (idx < 0) {
                GGML_ABORT("axera qwen4exp: %s has no output %s\n", role, name);
            }
            return k.desc->out.at((size_t) idx).bytes;
        };
        ver_gdn_state_b = out_bytes("ver_gdn", "gdn_state_rows");
        ver_gdn_conv_b  = out_bytes("ver_gdn", "gdn_conv_rows");
        ver_ple_state_b = out_bytes("ver_ple", "ple_state_rows");
        if (ver_gdn_state_b != (size_t) rows * gdn_state_layer_b ||
            ver_gdn_conv_b != (size_t) rows * gdn_conv_layer_b ||
            ver_ple_state_b != (size_t) rows * ple_state_b) {
            GGML_ABORT("axera qwen4exp: verify snapshot rows disagree with the live state shapes\n");
        }
        ver_gdn_state_rows = axera_cmm_alloc_raw((size_t) n_gdn * ver_gdn_state_b);
        ver_gdn_conv_rows  = axera_cmm_alloc_raw((size_t) n_gdn * ver_gdn_conv_b);
        ver_ple_state_rows = axera_cmm_alloc_raw(ver_ple_state_b);
        GGML_LOG_INFO("axera qwen4exp: verify rollback snapshots %.3f MiB (gdn %.1f + conv %.1f + ple %.2f)\n",
                      ((double) n_gdn * (double) (ver_gdn_state_b + ver_gdn_conv_b) + ver_ple_state_b) / 1048576.0,
                      (double) n_gdn * ver_gdn_state_b / 1048576.0,
                      (double) n_gdn * ver_gdn_conv_b / 1048576.0,
                      ver_ple_state_b / 1048576.0);
    }
    axera::argmax_chain_set_available(false);
    {
        const char * vf = std::getenv("GGML_AXERA_Q4E_VERIFY4_FORCE");
        if (vf && *vf && std::atoi(vf) != 0) {
            ensure_mtp_ready();
        }
    }

    // pages are constant for the life of a kernel image; clamp beyond allocated -c pages
    auto fill_pages = [&](const axera_cmm & c, int n) {
        int32_t * p = (int32_t *) c->vir;
        const int cap = qsa_paged_layout ? pages_dec : n;
        for (int i = 0; i < n; ++i) p[i] = i < cap ? i : cap - 1;
        flush_range(c, c->vir, (size_t) n * sizeof(int32_t));
    };
    if (dyn_pre.count("pages")) {
        fill_pages(dyn_pre.at("pages"), (int) (dyn_pre_b.at("pages") / sizeof(int32_t)));
        for (auto & page : dyn_pre_pages) {
            if (page.count("pages")) {
                fill_pages(page.at("pages"), (int) (dyn_pre_b.at("pages") / sizeof(int32_t)));
            }
        }
    }
    if (dyn_dec.count("pages")) {
        fill_pages(dyn_dec.at("pages"), (int) (dyn_dec_b.at("pages") / sizeof(int32_t)));
    }
    if (dyn_ver.count("pages")) {
        fill_pages(dyn_ver.at("pages"), (int) (dyn_ver_b.at("pages") / sizeof(int32_t)));
    }

    size_t sb = 0;
    for (auto & [n, c] : state_dec) sb += c->size;
    GGML_LOG_INFO("axera qwen4exp: %lld cells, decode state %.3f GiB, prefill state %.3f GiB, output %.3f GiB\n",
                  (long long) context, sb / 1073741824.0,
                  [&] { size_t z = 0; for (auto & q : state_pre) z += q.second->size; return z / 1073741824.0; }(),
                  (out_pre_b + out_dec_b) / 1073741824.0);
}

void qwen4exp::reset_state() {
    gdn_pend_valid = false;
    gdn_pend_accept = -1;
    axera_timer reset_timer("qwen4exp host_reset_state");
    auto flag = [](const char * name, bool def) {
        const char * e = std::getenv(name);
        return !e || !*e ? def : std::atoi(e) != 0;
    };
    const bool reset_parallel = flag("GGML_AXERA_Q4E_RESET_PARALLEL", true);
    const bool reset_parallel_flush = flag("GGML_AXERA_Q4E_RESET_PARALLEL_FLUSH", true);
    const bool reset_invalidate = flag("GGML_AXERA_Q4E_RESET_INVALIDATE", false);
    const int64_t used_cells = std::max<int64_t>(cell, (int64_t) tok_hist.size());
    const int32_t qsa_pages = qsa_pages_for_context();
    struct reset_span {
        std::string       name;
        const axera_cmm * c      = nullptr;
        int               layers = 1;
        size_t            stride = 0;
        size_t            bytes  = 0;  // bytes from the start of every layer
    };
    auto reset_one = [&](const axera_cmm & c, size_t off, size_t bytes) {
        const qwen4exp_state::range_ops ops = {
            [&c](void * p, size_t n) { invalidate_range(c, p, n); },
            [&c](void * p, size_t n) { flush_range(c, p, n); },
        };
        qwen4exp_state::reset((uint8_t *) c->vir + off, bytes, ops, reset_invalidate);
    };
    // A layer-first group always starts with a prefill part, and
    // copy_prefill_to_decode() (or the shared-state view) replaces every decode
    // buffer before the first decode launch.  With the manifest tail_prefill
    // contract a T=1 batch is the only decode-only start, and it cannot be
    // c0==0 of a new sequence.  Keep the old dec reset for v1/no-tail packages.
    const char * tail_env = std::getenv("GGML_AXERA_Q4E_TAIL_PREFILL");
    const bool tail_prefill_state = layered_plan.layer_first &&
        (tail_env && *tail_env ? std::atoi(tail_env) != 0 : layered_plan.tail_prefill);
    // The tail-prefill contract's published GDN kernel has
    // where(state_active, state, 0), so a fresh page replaces the old recurrent
    // state before reading it.  The dirty-state test starts the shipped
    // pre_gdn.axmodel from random/inf/nan state and gets byte-identical valid
    // rows and live state.  QSA is different: inf in qsa_cache changes the
    // output even at valid=68, and PLE reads its incoming state before
    // rewriting it, so both stay zeroed.  RESET_GDN=1 restores the old GDN
    // clear for A/B; RESET_PARALLEL=0 restores the serial memset path.
    const bool fresh_page_overwrites = layered_plan.layer_first && tail_prefill_state;
    const bool reset_dec = !state_shared && flag("GGML_AXERA_Q4E_RESET_DEC", !fresh_page_overwrites);
    const bool reset_qsa = flag("GGML_AXERA_Q4E_RESET_QSA", true);
    const bool reset_qsa_pooled = flag("GGML_AXERA_Q4E_RESET_QSA_POOLED", true);
    const bool reset_gdn = flag("GGML_AXERA_Q4E_RESET_GDN", !fresh_page_overwrites);
    const bool reset_ple = flag("GGML_AXERA_Q4E_RESET_PLE", true);
    std::vector<reset_span> spans;
    auto reset_bank = [&](const std::string & n, const axera_cmm & c, size_t bytes) {
        const bool is_paged_qsa = qsa_paged_layout &&
            (n == "qsa_cache" || n == "qsa_index_cache" || n == "qsa_raw_tail");
        if (n == "qsa_cache" || n == "qsa_raw" || n == "qsa_index_cache" || n == "qsa_raw_tail") {
            if (!reset_qsa) return;
        } else if (n == "qsa_pooled") {
            if (!reset_qsa && !reset_qsa_pooled) return;
        } else if (n == "gdn_state" || n == "gdn_conv") {
            if (!reset_gdn) return;
        } else if (n == "ple_state") {
            if (!reset_ple) return;
        }
        const int layers = is_paged_qsa ? 1 : std::max(1, qwen4exp_state::layers(n, { n_gdn, n_qsa }));
        if (bytes % (size_t) layers) {
            GGML_ABORT("axera qwen4exp: state %s is not a whole number of layers\n", n.c_str());
        }
        const size_t stride = bytes / (size_t) layers;
        size_t used = stride;
        if (is_paged_qsa) {
            try {
                used = qwen4exp_state::qsa_paged_prefix_bytes(bytes, pages_dec,
                                                              std::min<int64_t>(used_cells, context));
            } catch (const std::invalid_argument & err) {
                GGML_ABORT("axera qwen4exp: %s: %s\n", n.c_str(), err.what());
            }
        } else if (n == "qsa_cache" || n == "qsa_raw" || n == "qsa_pooled") {
            try {
                used = qwen4exp_state::qsa_reset_bytes(n, bytes, layers, qsa_pages,
                                                       std::min<int64_t>(used_cells, context));
            } catch (const std::invalid_argument & err) {
                GGML_ABORT("axera qwen4exp: %s: %s\n", n.c_str(), err.what());
            }
        }
        if (used) {
            spans.push_back({ n, &c, layers, stride, used });
        }
    };
    if (reset_dec) {
        for (auto & [n, c] : state_dec) {
            reset_bank(n, c, state_dec_b[n]);
        }
    }
    for (auto & [n, c] : state_pre) {
        reset_bank(n, c, state_pre_b[n]);
    }
    if (!reset_parallel) {
        for (const reset_span & b : spans) {
            char what[128];
            std::snprintf(what, sizeof(what), "qwen4exp host_reset %s", b.name.c_str());
            axera_timer t(what);
            for (int l = 0; l < b.layers; ++l) {
                reset_one(*b.c, (size_t) l * b.stride, b.bytes);
            }
        }
    } else {
        // memset and cache maintenance are both memory-bandwidth bound.  Join
        // every state bank into one pool job so the small banks overlap the
        // large QSA banks instead of waiting behind them, and flush each
        // self-contained 4 MiB chunk on the worker that wrote it.
        constexpr size_t PAR_CHUNK = 4u << 20;
        struct reset_chunk {
            const axera_cmm * c    = nullptr;
            size_t            off  = 0;
            size_t            bytes = 0;
        };
        std::vector<reset_chunk> chunks;
        for (const reset_span & b : spans) {
            for (int l = 0; l < b.layers; ++l) {
                const size_t base = (size_t) l * b.stride;
                for (size_t off = 0; off < b.bytes; off += PAR_CHUNK) {
                    chunks.push_back({ b.c, base + off, std::min(PAR_CHUNK, b.bytes - off) });
                }
            }
        }
        static const bool trace = std::getenv("GGML_AXERA_Q4E_RESET_TRACE") != nullptr;
        if (trace) {
            std::fprintf(stderr,
                         "qwen4exp reset: spans=%zu cells=%lld chunks=%zu host_workers=%d parallel_flush=%d invalidate=%d\n",
                         spans.size(), (long long) used_cells, chunks.size(), axera_host_pool_threads(),
                         (int) reset_parallel_flush, (int) reset_invalidate);
        }
        axera_host_pool().run((int64_t) chunks.size(), [&](int64_t i) {
            const reset_chunk & ch = chunks[(size_t) i];
            uint8_t * p = (uint8_t *) (*ch.c)->vir + ch.off;
            if (reset_invalidate) {
                invalidate_range(*ch.c, p, ch.bytes);
            }
            std::memset(p, 0, ch.bytes);
            if (reset_parallel_flush) {
                flush_range(*ch.c, p, ch.bytes);
            }
        });
        if (!reset_parallel_flush) {
            for (const reset_span & b : spans) {
                for (int l = 0; l < b.layers; ++l) {
                    flush_range(*b.c, (uint8_t *) (*b.c)->vir + (size_t) l * b.stride, b.bytes);
                }
            }
        }
    }
    tok_hist.clear();
    pos_hist.clear();
    cell = 0;
    state_owner = state_side::none;
    ver_pending = false;
    ver_fused_mode = false;
    ver_c0 = -1;
    ver_rows = 0;
    df7_prof_gen = false;
    dflash_gen_started = false;
    mtp_spec_active = false;
    reset_mtp_state();
    dump_group = false;
    dump_pages = 0;
}

size_t qwen4exp::state_size(uint32_t flags) const {
    (void) flags;
    if (!inited || state_pre.empty()) {
        return 0;
    }
    const int64_t used_cells = cell < 0 ? 0 : std::min<int64_t>(cell, context);
    const int32_t qsa_pages = qsa_pages_for_context();
    size_t total = sizeof(q4e_state_header) + tok_hist.size() * sizeof(int32_t) +
                   pos_hist.size() * sizeof(int32_t);
    auto add_map = [&](const std::map<std::string, size_t> & sizes) {
        for (const auto & [name, bytes] : sizes) {
            const bool is_paged_qsa = qsa_paged_layout &&
                (name == "qsa_cache" || name == "qsa_index_cache" || name == "qsa_raw_tail");
            const int layers = is_paged_qsa ? 1 : std::max(1, qwen4exp_state::layers(name, { n_gdn, n_qsa }));
            if (bytes % (size_t) layers) {
                return false;
            }
            const size_t stride = bytes / (size_t) layers;
            size_t used = stride;
            if (is_paged_qsa) {
                try {
                    used = qwen4exp_state::qsa_paged_prefix_bytes(bytes, pages_dec, used_cells);
                } catch (const std::invalid_argument &) {
                    return false;
                }
            } else if (name == "qsa_cache" || name == "qsa_raw" || name == "qsa_pooled") {
                try {
                    used = qwen4exp_state::qsa_prefix_bytes(name, bytes, layers, qsa_pages, used_cells);
                } catch (const std::invalid_argument &) {
                    return false;
                }
            }
            total += sizeof(q4e_state_bank) + (size_t) layers * used;
        }
        return true;
    };
    if (!add_map(state_pre_b)) {
        return 0;
    }
    if (!state_shared && !add_map(state_dec_b)) {
        return 0;
    }
    return total;
}

void qwen4exp::state_commit(int64_t n_cells) {
    if (ver_pending && n_cells > ver_c0 && n_cells <= ver_c0 + ver_rows) {
        verify_rewind(n_cells);
    }
}

size_t qwen4exp::state_write(void * dst, size_t size, uint32_t flags) {
    (void) flags;
    const size_t total = state_size(0);
    if (!total || !dst || size < total) {
        return 0;
    }
    if (cell < 0 || cell > context) {
        return 0;
    }
    if (ver_pending && cell > ver_c0 && cell <= ver_c0 + ver_rows) {
        verify_rewind(cell);
    }
    const_cast<qwen4exp *>(this)->gdn_pend_flush();
    const int64_t used_cells = cell;
    const int32_t qsa_pages = qsa_pages_for_context();
    uint8_t * o = (uint8_t *) dst;
    q4e_state_header h;
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, "Q4ESTAT", 7);
    h.version      = 1;
    h.header_bytes = sizeof(h);
    h.context      = (uint64_t) context;
    h.cell         = cell;
    h.tok_n        = tok_hist.size();
    h.pos_n        = pos_hist.size();
    h.banks        = (state_pre_b.size() + (state_shared ? 0 : state_dec_b.size()));
    h.owner        = (uint32_t) state_owner;
    h.shared       = state_shared ? 1u : 0u;
    std::memcpy(o, &h, sizeof(h));
    o += sizeof(h);
    if (!tok_hist.empty()) {
        std::memcpy(o, tok_hist.data(), tok_hist.size() * sizeof(int32_t));
        o += tok_hist.size() * sizeof(int32_t);
    }
    if (!pos_hist.empty()) {
        std::memcpy(o, pos_hist.data(), pos_hist.size() * sizeof(int32_t));
        o += pos_hist.size() * sizeof(int32_t);
    }
    auto write_map = [&](const std::map<std::string, size_t> & sizes,
                         const std::map<std::string, axera_cmm> & state, uint32_t side) {
        for (const auto & [name, bytes] : sizes) {
            const bool is_paged_qsa = qsa_paged_layout &&
                (name == "qsa_cache" || name == "qsa_index_cache" || name == "qsa_raw_tail");
            const int layers = is_paged_qsa ? 1 : std::max(1, qwen4exp_state::layers(name, { n_gdn, n_qsa }));
            const size_t stride = bytes / (size_t) layers;
            size_t used = stride;
            if (is_paged_qsa) {
                used = qwen4exp_state::qsa_paged_prefix_bytes(bytes, pages_dec, used_cells);
            } else if (name == "qsa_cache" || name == "qsa_raw" || name == "qsa_pooled") {
                used = qwen4exp_state::qsa_prefix_bytes(name, bytes, layers, qsa_pages, used_cells);
            }
            q4e_state_bank b;
            std::memset(&b, 0, sizeof(b));
            std::snprintf(b.name, sizeof(b.name), "%s", name.c_str());
            b.side        = side;
            b.layers      = (uint32_t) layers;
            b.total_bytes = bytes;
            b.stride      = stride;
            b.used_bytes  = used;
            std::memcpy(o, &b, sizeof(b));
            o += sizeof(b);
            const axera_cmm & c = state.at(name);
            for (int l = 0; l < layers; ++l) {
                uint8_t * p = (uint8_t *) c->vir + (size_t) l * stride;
                invalidate_range(c, p, used);
                std::memcpy(o, p, used);
                o += used;
            }
        }
    };
    write_map(state_pre_b, state_pre, 0);
    if (!state_shared) {
        write_map(state_dec_b, state_dec, 1);
    }
    GGML_ASSERT((size_t) (o - (uint8_t *) dst) == total);
    return total;
}

size_t qwen4exp::state_read(const void * src, size_t size, uint32_t flags) {
    gdn_pend_valid = false;
    gdn_pend_accept = -1;
    (void) flags;
    if (!src || size < sizeof(q4e_state_header) || state_pre.empty()) {
        return 0;
    }
    q4e_state_header h;
    std::memcpy(&h, src, sizeof(h));
    if (std::memcmp(h.magic, "Q4ESTAT", 7) != 0 || h.version != 1 ||
        h.header_bytes != sizeof(h) || h.context != (uint64_t) context ||
        h.shared != (state_shared ? 1u : 0u) || h.owner > 2 ||
        h.cell < 0 || h.cell > context || h.tok_n != (uint64_t) h.cell ||
        h.pos_n != h.tok_n * 4) {
        return 0;
    }
    const size_t base = sizeof(h) + (size_t) h.tok_n * sizeof(int32_t) +
                        (size_t) h.pos_n * sizeof(int32_t);
    if (base > size) {
        return 0;
    }
    struct entry {
        q4e_state_bank       b;
        const axera_cmm *    c = nullptr;
        const uint8_t *      payload = nullptr;
    };
    std::vector<entry> entries;
    entries.reserve((size_t) h.banks);
    const int32_t qsa_pages = qsa_pages_for_context();
    const uint8_t * p = (const uint8_t *) src + sizeof(h);
    p += (size_t) h.tok_n * sizeof(int32_t) + (size_t) h.pos_n * sizeof(int32_t);
    const uint8_t * end = (const uint8_t *) src + size;
    for (uint64_t i = 0; i < h.banks; ++i) {
        if ((size_t) (end - p) < sizeof(q4e_state_bank)) {
            return 0;
        }
        entry e;
        std::memcpy(&e.b, p, sizeof(e.b));
        p += sizeof(e.b);
        if (std::memchr(e.b.name, 0, sizeof(e.b.name)) == nullptr || e.b.layers == 0) {
            return 0;
        }
        const std::string name(e.b.name);
        const auto & sizes = e.b.side == 0 ? state_pre_b : state_dec_b;
        const auto & state = e.b.side == 0 ? state_pre : state_dec;
        if (state_shared && (e.b.side != 0)) {
            return 0;
        }
        if (e.b.side > 1 || !sizes.count(name) || !state.count(name)) {
            return 0;
        }
        const size_t bytes = sizes.at(name);
        const bool is_paged_qsa = qsa_paged_layout &&
            (name == "qsa_cache" || name == "qsa_index_cache" || name == "qsa_raw_tail");
        const int layers = is_paged_qsa ? 1 : std::max(1, qwen4exp_state::layers(name, { n_gdn, n_qsa }));
        if (e.b.layers != (uint32_t) layers || e.b.total_bytes != bytes ||
            bytes % (size_t) layers || e.b.stride != bytes / (size_t) layers) {
            return 0;
        }
        size_t expect = e.b.stride;
        if (is_paged_qsa) {
            try {
                expect = qwen4exp_state::qsa_paged_prefix_bytes(bytes, pages_dec, h.cell);
            } catch (const std::invalid_argument &) {
                return 0;
            }
        } else if (name == "qsa_cache" || name == "qsa_raw" || name == "qsa_pooled") {
            try {
                expect = qwen4exp_state::qsa_prefix_bytes(name, bytes, layers, qsa_pages, h.cell);
            } catch (const std::invalid_argument &) {
                return 0;
            }
        }
        if (e.b.used_bytes != expect ||
            (uint64_t) (end - p) < e.b.layers * e.b.used_bytes) {
            return 0;
        }
        e.c      = &state.at(name);
        e.payload = p;
        p += (size_t) e.b.layers * e.b.used_bytes;
        entries.push_back(e);
    }
    if (p != end) {
        return 0;
    }
    for (const entry & e : entries) {
        const bool pooled = std::strcmp(e.b.name, "qsa_pooled") == 0;
        for (uint32_t l = 0; l < e.b.layers; ++l) {
            uint8_t * q = (uint8_t *) (*e.c)->vir + (size_t) l * e.b.stride;
            const size_t prep = pooled ? e.b.stride : e.b.used_bytes;
            invalidate_range(*e.c, q, prep);
            if (pooled) {
                std::memset(q + e.b.used_bytes, 0, e.b.stride - e.b.used_bytes);
            }
            std::memcpy(q, e.payload + (size_t) l * e.b.used_bytes, (size_t) e.b.used_bytes);
            flush_range(*e.c, q, prep);
        }
    }
    tok_hist.assign((const int32_t *) ((const uint8_t *) src + sizeof(h)),
                    (const int32_t *) ((const uint8_t *) src + sizeof(h)) + h.tok_n);
    const uint8_t * pos_src = (const uint8_t *) src + sizeof(h) + (size_t) h.tok_n * sizeof(int32_t);
    pos_hist.assign((const int32_t *) pos_src, (const int32_t *) pos_src + h.pos_n);
    cell = h.cell;
    state_owner = (state_side) h.owner;
    ver_pending = false;
    ver_fused_mode = false;
    ver_c0 = -1;
    ver_rows = 0;
    df7_prof_gen = false;
    dflash_gen_started = false;
    mtp_spec_active = false;
    reset_mtp_state();
    sequence_decode_dumped = false;
    dump_group = false;
    dump_pages = 0;
    return size;
}

void qwen4exp::init_ple_row_cache() {
    auto env_int = [](const char * name, int def) {
        const char * e = std::getenv(name);
        return e && *e ? std::atoi(e) : def;
    };
    const int mib = std::max(0, env_int("GGML_AXERA_Q4E_PLE_ROW_CACHE_MIB", 16));
    ple_bytecheck = env_int("GGML_AXERA_Q4E_PLE_BYTE_CHECK", 0) != 0;
    if (mib == 0 || index_row <= 0) {
        GGML_LOG_INFO("axera qwen4exp: PLE row cache off bytecheck=%d\n", (int) ple_bytecheck);
        return;
    }
    const size_t entry_bytes = (size_t) index_row * sizeof(ggml_bf16_t) + 64;
    size_t entries = ((size_t) mib << 20) / entry_bytes;
    entries = std::clamp<size_t>(entries, 1024, 1u << 20);
    size_t pow2 = 1;
    while (pow2 <= entries && pow2 < (1u << 20)) {
        pow2 <<= 1;
    }
    entries = pow2 >> 1;
    ple_row_cache.resize(entries);
    for (auto & s : ple_row_cache) {
        s.row.resize((size_t) index_row);
    }
    ple_row_cache_mask = entries - 1;
    ple_row_cache_enabled = true;
    GGML_LOG_INFO("axera qwen4exp: PLE row cache %.1f MiB entries=%zu row_elems=%d bytecheck=%d threads=%d\n",
                  (double) mib, entries, index_row, (int) ple_bytecheck, axera_host_pool_threads());
}

void qwen4exp::init_ple_cache() {
    static const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    auto env_int = [](const char * name, int def) {
        const char * e = std::getenv(name);
        return e && *e ? std::atoi(e) : def;
    };
    const std::string mode = [&] {
        const char * e = std::getenv("GGML_AXERA_Q4E_PLE_CACHE");
        return std::string(e && *e ? e : "sparse");
    }();
    // Read the prefetch switches even in ``off`` mode so the A/B logs explain
    // what the path did, but only the sparse cache consumes them.
    ple_cache_willneed = env_int("GGML_AXERA_Q4E_NGRAM_WILLNEED", 0) != 0;
    ple_cache_evict_fadvise = env_int("GGML_AXERA_Q4E_PLE_EVICT_FADVISE", 0) != 0;
    ple_cache_enabled = ple_keep_pages && mode != "off" &&
        ple_data == (const uint8_t *) ple_table->data;
    // pread() bypasses the mapping: it copies the 136-byte rows straight out
    // of the kernel page cache, so the per-row minor fault disappears.  The
    // PTE tracker and the cap eviction only maintain the mmap path and are
    // pure overhead here.  PREAD_TRACK=1 keeps the old combined behavior for
    // A/B; PREAD works with the sparse cache as well as with PLE_CACHE=off.
    if (env_int("GGML_AXERA_Q4E_PLE_PREAD", 1) != 0 &&
        ple_data == (const uint8_t *) ple_table->data) {
        ple_pread_enabled = axera_file_handle_for(ple_table, &ple_pread_handle);
    }
    ple_pread_track = env_int("GGML_AXERA_Q4E_PLE_PREAD_TRACK", 0) != 0;
    if (ple_pread_enabled && env_int("GGML_AXERA_Q4E_PLE_PREAD_FADV_RANDOM", 1) != 0) {
        // pread() of a 136-byte row must not pull in the neighbouring 128 KiB:
        // rows are hash-random in a 21.8 GiB table and that readahead is pure
        // extra SSD traffic.
        (void) posix_fadvise(ple_pread_handle.fd, 0, 0, POSIX_FADV_RANDOM);
    }
    if (!ple_cache_enabled) {
        ple_cache_populate = false;
        GGML_LOG_INFO("axera qwen4exp: PLE page cache off willneed=%d pread=%d\n",
                      (int) ple_cache_willneed, (int) ple_pread_enabled);
        return;
    }
    const int cap_mib = std::max(0, env_int("GGML_AXERA_Q4E_PLE_CACHE_MIB", 2048));
    ple_cache_cap_bytes = (size_t) cap_mib << 20;
    // Default 0: demand fault in the convert pass.  The pages still enter the
    // kernel page cache and the next process reuses them, but we do not pay a
    // synchronous MADV_POPULATE_READ per random 4 KiB page on a hot cache.
    ple_cache_populate = env_int("GGML_AXERA_Q4E_NGRAM_POPULATE", 0) != 0;
    ple_page_size = pg;
    ple_cache_base = ple_data;
    ple_cache_bytes = ggml_nbytes(ple_table);
    ple_cache.init(ple_cache_bytes, pg, ple_cache_cap_bytes);
    const bool ple_madv_random = env_int("GGML_AXERA_Q4E_PLE_MADV_RANDOM", 0) != 0;
    if (ple_madv_random) {
        // Every row is a hash-random address in a 21.8 GiB file.  Fault-around
        // and readahead only add SSD traffic for the neighbouring rows that
        // this gather will never touch.
        (void) madvise((void *) ple_cache_base, ple_cache_bytes, MADV_RANDOM);
    }
    int prefetch_mib = std::max(0, env_int("GGML_AXERA_Q4E_PLE_PREFETCH_MIB", 0));
    if (mode == "full" && std::getenv("GGML_AXERA_Q4E_PLE_PREFETCH_MIB") == nullptr) {
        prefetch_mib = (int) ((ple_cache_bytes + (1u << 20) - 1) >> 20);
        if (cap_mib > 0) {
            prefetch_mib = std::min(prefetch_mib, cap_mib);
        }
    }
    if (cap_mib > 0 && prefetch_mib > cap_mib) {
        GGML_LOG_WARN("axera qwen4exp: PLE prefetch %d MiB exceeds the cache cap %d MiB; clamping\n",
                      prefetch_mib, cap_mib);
        prefetch_mib = cap_mib;
    }
    if (prefetch_mib > 0) {
        const size_t want = std::min<size_t>((size_t) prefetch_mib << 20, ple_cache_bytes);
        GGML_LOG_INFO("axera qwen4exp: PLE background prefetch %.1f MiB of %.1f GiB\n",
                      want / 1048576.0, ple_cache_bytes / 1073741824.0);
        std::thread([base = ple_cache_base, want] {
            constexpr size_t CHUNK = 4u << 20;
            for (size_t off = 0; off < want; off += CHUNK) {
                const size_t n = std::min(CHUNK, want - off);
                (void) madvise((void *) (base + off), n, MADV_WILLNEED);
            }
        }).detach();
    }
    GGML_LOG_INFO("axera qwen4exp: PLE page cache mode=%s cap=%s populate=%d willneed=%d "
                  "evict_fadvise=%d madv_random=%d pread=%d prefetch=%d MiB\n",
                  mode.c_str(), cap_mib > 0 ? (std::to_string(cap_mib) + " MiB").c_str() : "unlimited",
                  (int) ple_cache_populate, (int) ple_cache_willneed,
                  (int) ple_cache_evict_fadvise, (int) ple_madv_random,
                  (int) ple_pread_enabled, prefetch_mib);
}

void qwen4exp::probe_ple_residency() {
    if (ple_resident_probed || !ple_cache_enabled || ple_cache_bytes == 0) {
        return;
    }
    ple_resident_probed = true;
    const size_t np = (ple_cache_bytes + ple_page_size - 1) / ple_page_size;
    ple_resident.assign(np, 0);
    // One mincore() for the whole PLE mapping is much cheaper than one per
    // row.  A failure (or an unsupported VMA) leaves the snapshot empty and
    // the caller falls back to the old unconditional prefetch.
    if (mincore((void *) ple_cache_base, ple_cache_bytes, ple_resident.data()) != 0) {
        GGML_LOG_INFO("axera qwen4exp: PLE mincore probe failed: %s\n", strerror(errno));
        ple_resident.clear();
    }
}

void qwen4exp::track_ple_pages(const std::vector<int64_t> & rows, int T, int heads,
                               std::vector<uint32_t> & cold) {
    if (!ple_cache_enabled) {
        return;
    }
    // Mark only.  The cap is enforced by the caller after the convert pass:
    // evicting here would drop a page that this request has not read yet, and
    // the old fadvise() would also throw it out of the next process's page
    // cache (that is the cap256 regression).
    for (int i = 0; i < T; ++i) {
        for (int h = 0; h < heads; ++h) {
            const int64_t row = rows[(size_t) i * heads + h];
            const size_t off = (size_t) row * (size_t) ple_row_bytes;
            ple_cache.touch(off, (size_t) ple_row_bytes, cold);
        }
    }
}

void qwen4exp::nondet_capture_step(const qwen4exp_layers::plan & p, layered_runtime & rt,
                                   const qwen4exp_layers::group_visit & v, int pages, int valid_rows) {
    if (!nondet_capture) {
        return;
    }
    const size_t page_res = (size_t) p.page_rows * branches * hidden * sizeof(float);
    const size_t page_ffn = (size_t) p.page_rows * hidden * sizeof(ggml_bf16_t);
    const size_t page_inj = (size_t) p.page_rows * branches * sizeof(ggml_bf16_t);
    const size_t cap = (size_t) std::max(1, nondet_token_cap);
    auto keep_rows = [&](int rows) { return (size_t) std::max(0, std::min((int) cap, rows)); };
    using qwen4exp_nondet::captures;
    using qwen4exp_nondet::visit_kind;
    const visit_kind kind = v.moe ? visit_kind::moe
        : (v.step->kernel == qwen4exp_layers::kind::ple ? visit_kind::ple
        : (v.step->kernel == qwen4exp_layers::kind::head ? visit_kind::head : visit_kind::mixer));
    auto push_f32 = [&](const char * role, const axera_cmm & c, size_t off, size_t rows,
                        size_t row_elems) {
        if (rows == 0) {
            return;
        }
        if (!captures(kind, role)) {
            GGML_ABORT("axera qwen4exp: NONDET captures %s, which this step does not write\n", role);
        }
        nondet_record r;
        r.layer = v.layer;
        r.page = v.page;
        r.role = role;
        r.row_elems = row_elems;
        r.values.resize(rows * row_elems);
        read_cmm_rows(c, off, rows, row_elems, r.values);
        nondet_current.push_back(std::move(r));
    };
    auto push_bf16 = [&](const char * role, const axera_cmm & c, size_t off, size_t rows,
                         size_t row_elems) {
        if (rows == 0) {
            return;
        }
        if (!captures(kind, role)) {
            GGML_ABORT("axera qwen4exp: NONDET captures %s, which this step does not write\n", role);
        }
        nondet_record r;
        r.layer = v.layer;
        r.page = v.page;
        r.role = role;
        r.row_elems = row_elems;
        r.values.resize(rows * row_elems);
        (void) read_cmm_bf16_rows(c, off, rows, row_elems, r.values);
        nondet_current.push_back(std::move(r));
    };
    const size_t row_elems = (size_t) branches * hidden;
    if (v.moe) {
        const int rows = valid_rows >= 0 ? valid_rows : pages * p.page_rows;
        const size_t n = keep_rows(rows);
        const size_t off = v.page >= 0 ? (size_t) v.page * page_res : 0;
        const size_t ffn_off = v.page >= 0 ? (size_t) v.page * page_ffn : 0;
        push_f32("res_out", rt.res[v.res_out], off, n, row_elems);
        push_bf16("moe_out", rt.scratch.at("moe_out"), ffn_off, n, (size_t) hidden);
    } else if (v.step->kernel == qwen4exp_layers::kind::gdn ||
               v.step->kernel == qwen4exp_layers::kind::qsa) {
        const int valid = v.page == nondet_group_pages - 1 ? nondet_group_valid_last : p.page_rows;
        const size_t n = keep_rows(valid);
        const size_t off = (size_t) v.page * page_res;
        // res_in is the residual this mixer reads; it is not written by the
        // step but is fully defined before the kernel runs.  res_out is NOT
        // captured here: the trailing MoE step writes it later.  Reading it
        // now compared two stale buffers and produced the bogus layer-0 diff.
        push_f32("res_in", rt.res[v.res_in], off, n, row_elems);
        push_f32("res_mid", rt.scratch.at("res_mid"), off, n, row_elems);
        push_bf16("mixed_attn", rt.scratch.at("mixed_attn"), 0, n, (size_t) hidden);
        push_bf16("injection_attn", rt.scratch.at("injection_attn"), 0, n, (size_t) branches);
        push_bf16("mixed_ffn", rt.scratch.at("mixed_ffn"), (size_t) v.page * page_ffn, n,
                  (size_t) hidden);
        push_bf16("injection_ffn", rt.scratch.at("injection_ffn"), (size_t) v.page * page_inj, n,
                  (size_t) branches);
    } else if (v.step->kernel == qwen4exp_layers::kind::ple) {
        const int valid = v.page == nondet_group_pages - 1 ? nondet_group_valid_last : p.page_rows;
        push_f32("res_out_ple", rt.res[v.res_out], (size_t) v.page * page_res, keep_rows(valid),
                 row_elems);
    } else if (v.step->kernel == qwen4exp_layers::kind::head) {
        const int valid = v.page == nondet_group_pages - 1 ? nondet_group_valid_last : p.page_rows;
        push_f32("head_logits", rt.logits, 0, keep_rows(valid), (size_t) vocab);
    }
}

void qwen4exp::nondet_snapshot_state(std::vector<nondet_state_record> & out) {
    out.clear();
    for (const auto & [name, c] : state_pre) {
        const size_t bytes = state_pre_b.at(name);
        nondet_state_record r;
        r.role = name;
        r.layers = std::max(1, qwen4exp_state::layers(name, { n_gdn, n_qsa }));
        r.bf16 = name != "gdn_state";
        const size_t elem = r.bf16 ? sizeof(uint16_t) : sizeof(float);
        r.row_elems = std::max<size_t>(1, bytes / (size_t) r.layers / elem);
        invalidate_range(c, c->vir, bytes);
        r.data.resize(bytes);
        std::memcpy(r.data.data(), c->vir, bytes);
        out.push_back(std::move(r));
    }
}

void qwen4exp::nondet_record_inputs(const int32_t * tokens, int T, const int32_t * pos4) {
    using qwen4exp_nondet::fnv1a;
    nondet_inputs[0] = fnv1a(tokens, (size_t) T * sizeof(int32_t));
    nondet_inputs[1] = fnv1a(pos4, (size_t) T * 4 * sizeof(int32_t));
    nondet_inputs[2] = fnv1a(xb.data(), xb.size() * sizeof(ggml_bf16_t));
    nondet_inputs[3] = fnv1a(pleb.data(), pleb.size() * sizeof(ggml_bf16_t));
}

bool qwen4exp::nondet_compare_against(const std::vector<nondet_record> & ref,
                                      const std::vector<nondet_state_record> & ref_state,
                                      int run, const char * label, bool update_first) {
    if (nondet_current.size() != ref.size()) {
        std::fprintf(stderr, "qwen4exp nondet %s record count %zu != reference %zu\n", label,
                     nondet_current.size(), ref.size());
        return true;
    }
    bool found = false;
    for (size_t i = 0; i < nondet_current.size(); ++i) {
        const nondet_record & a = ref[i];
        const nondet_record & b = nondet_current[i];
        if (a.role != b.role || a.layer != b.layer || a.page != b.page ||
            a.row_elems != b.row_elems || a.values.size() != b.values.size()) {
            std::fprintf(stderr, "qwen4exp nondet %s record %zu layout changed\n", label, i);
            return true;
        }
        const qwen4exp_nondet::result d =
            qwen4exp_nondet::compare_f32(a.values.data(), b.values.data(), a.values.size(), a.row_elems);
        if (!d.different) {
            continue;
        }
        nondet_point point;
        point.layer = a.layer;
        point.page = a.page;
        point.capture_index = i;
        point.role = a.role;
        point.stat = d;
        std::fprintf(stderr,
                     "qwen4exp nondet %s first=%d/%s page=%d rows=%zu..%zu elem=%zu "
                     "a=%.9g b=%.9g max_abs=%.9g cos=%.9f\n",
                     label, point.layer, point.role.c_str(), point.page, d.first_row, d.last_row,
                     d.first, d.first_a, d.first_b, d.max_abs, d.cos);
        if (update_first && (!nondet_have_first || point.capture_index < nondet_first.capture_index)) {
            nondet_first = point;
            nondet_have_first = true;
        }
        found = true;
        break;
    }
    if (!found && !ref_state.empty()) {
        bool state_found = false;
        nondet_point best;
        size_t state_index = 0;
        for (const nondet_state_record & a : ref_state) {
            const size_t capture_index = nondet_current.size() + state_index++;
            auto it = state_pre.find(a.role);
            if (it == state_pre.end()) {
                continue;
            }
            const size_t bytes = state_pre_b.at(a.role);
            if (bytes != a.data.size()) {
                continue;
            }
            invalidate_range(it->second, it->second->vir, bytes);
            const qwen4exp_nondet::result d = qwen4exp_nondet::compare_encoded(
                a.data.data(), (const uint8_t *) it->second->vir, bytes, a.bf16, a.row_elems);
            if (!d.different) {
                continue;
            }
            nondet_point point;
            point.layer = (int) std::min<size_t>(d.first_row, (size_t) a.layers - 1);
            point.capture_index = capture_index;
            point.role = "state/" + a.role;
            point.stat = d;
            if (!state_found || point.capture_index < best.capture_index) {
                best = point;
                state_found = true;
            }
        }
        if (state_found) {
            std::fprintf(stderr,
                         "qwen4exp nondet %s first=%d/%s rows=%zu..%zu max_abs=%.9g cos=%.9f\n",
                         label, best.layer, best.role.c_str(), best.stat.first_row,
                         best.stat.last_row, best.stat.max_abs, best.stat.cos);
            if (update_first && (!nondet_have_first || best.capture_index < nondet_first.capture_index)) {
                nondet_first = best;
                nondet_have_first = true;
            }
            found = true;
        }
    }
    return found;
}

bool qwen4exp::nondet_compare_run(int run) {
    return nondet_compare_against(nondet_baseline, nondet_state_baseline, run, "vs run=1", true);
}

void qwen4exp::copy_prefill_to_decode(bool invalidate_prefill) {
    gdn_pend_flush();
    axera_timer timer("qwen4exp host_state_pre_to_dec");
    if (state_shared) {
        return;
    }
    for (const auto & [n, c] : state_pre) {
        char what[128];
        std::snprintf(what, sizeof(what), "qwen4exp host_state_pre_to_dec %s", n.c_str());
        axera_timer state_timer(what);
        auto it = state_dec.find(n);
        if (it == state_dec.end()) {
            GGML_ABORT("axera qwen4exp: decode state has no %s\n", n.c_str());
        }
        const qwen4exp_state::range_ops ops = {
            [&c](void * p, size_t n) { invalidate_range(c, p, n); },
            [&it](void * p, size_t n) { flush_range(it->second, p, n); },
        };
        const qwen4exp_state::extent e = {
            n, qwen4exp_state::layers(n, { n_gdn, n_qsa }), state_pre_b[n], state_dec_b[n]
        };
        try {
            qwen4exp_state::copy_prefill_to_decode(e, c->vir, it->second->vir, invalidate_prefill, ops);
        } catch (const std::invalid_argument & err) {
            GGML_ABORT("axera qwen4exp: %s\n", err.what());
        }
    }
}

void qwen4exp::copy_decode_to_prefill(bool invalidate_decode) {
    gdn_pend_flush();
    axera_timer timer("qwen4exp host_state_dec_to_pre");
    if (state_shared) {
        return;
    }
    for (const auto & [n, c] : state_dec) {
        char what[128];
        std::snprintf(what, sizeof(what), "qwen4exp host_state_dec_to_pre %s", n.c_str());
        axera_timer state_timer(what);
        auto it = state_pre.find(n);
        if (it == state_pre.end()) {
            GGML_ABORT("axera qwen4exp: prefill state has no %s\n", n.c_str());
        }
        const qwen4exp_state::range_ops ops = {
            [&c](void * p, size_t n) { invalidate_range(c, p, n); },
            [&it](void * p, size_t n) { flush_range(it->second, p, n); },
        };
        const qwen4exp_state::extent e = {
            n, qwen4exp_state::layers(n, { n_gdn, n_qsa }), state_pre_b[n], state_dec_b[n]
        };
        try {
            qwen4exp_state::copy_decode_to_prefill(e, c->vir, it->second->vir, invalidate_decode, ops);
        } catch (const std::invalid_argument & err) {
            GGML_ABORT("axera qwen4exp: %s\n", err.what());
        }
    }
}

void qwen4exp::init_layered(const qwen4exp_layers::plan & p, layered_runtime & rt, const kernel & gdn,
                            const kernel & qsa, const kernel & ple, const kernel & head) {
    const size_t residual = p.residual_bytes;
    const size_t expect_residual = (size_t) p.rows * branches * hidden * sizeof(float);
    if (residual != expect_residual) {
        GGML_ABORT("axera qwen4exp: layered residual is %zu bytes, expected %zu\n", residual, expect_residual);
    }

    auto check_in = [](const kernel & k, const char * name, size_t want) {
        const int idx = k.find_input(name);
        if (idx < 0) {
            GGML_ABORT("axera qwen4exp: kernel %s has no input %s\n", k.desc->role.c_str(), name);
        }
        const size_t got = k.desc->in.at((size_t) idx).bytes;
        if (got != want) {
            GGML_ABORT("axera qwen4exp: kernel %s input %s is %zu bytes, expected %zu\n", k.desc->role.c_str(), name,
                       got, want);
        }
    };
    auto check_out = [](const kernel & k, const char * name, size_t want) {
        const int idx = k.find_output(name);
        if (idx < 0) {
            GGML_ABORT("axera qwen4exp: kernel %s has no output %s\n", k.desc->role.c_str(), name);
        }
        const size_t got = k.desc->out.at((size_t) idx).bytes;
        if (got != want) {
            GGML_ABORT("axera qwen4exp: kernel %s output %s is %zu bytes, expected %zu\n", k.desc->role.c_str(), name,
                       got, want);
        }
    };
    auto scratch_bytes = [&](const char * name) {
        for (const qwen4exp_layers::tensor & t : p.scratch) {
            if (t.name == name) {
                return t.bytes;
            }
        }
        GGML_ABORT("axera qwen4exp: layered plan has no scratch %s\n", name);
    };

    const size_t mixed    = scratch_bytes("mixed_attn");
    const size_t inject   = scratch_bytes("injection_attn");
    const size_t ffn      = scratch_bytes("mixed_ffn");
    const size_t ffn_inj  = scratch_bytes("injection_ffn");
    const size_t moe      = scratch_bytes("moe_out");
    const size_t final_mx = scratch_bytes("head_mixed");
    const size_t mid      = scratch_bytes(p.residual_mid.c_str());
    const size_t ple_embd = (size_t) p.rows * hidden * sizeof(ggml_bf16_t);
    const size_t logits   = (size_t) p.rows * vocab * sizeof(float);

    for (const kernel * k : { &gdn, &qsa }) {
        check_in(*k, "res_in", residual);
        check_in(*k, "res_mid", mid);
        check_in(*k, "mixed_attn", mixed);
        check_in(*k, "injection_attn", inject);
        check_in(*k, "mixed_ffn", ffn);
        check_in(*k, "injection_ffn", ffn_inj);
        check_in(*k, "moe_out", moe);
        if (!p.decode || k->find_input("valid_tokens") >= 0) {
            check_in(*k, "valid_tokens", sizeof(int32_t));
        }
        check_out(*k, "res_out", residual);
    }
    check_in(gdn, "layer_index", sizeof(int32_t));
    check_in(gdn, "gdn_index", sizeof(int32_t));
    if (!p.decode || gdn.find_input("state_active") >= 0) {
        check_in(gdn, "state_active", sizeof(float));
    }
    check_in(qsa, "layer_index", sizeof(int32_t));
    check_in(qsa, "qsa_index", sizeof(int32_t));
    check_in(ple, "res_in", residual);
    check_in(ple, "ple_embd", ple_embd);
    check_out(ple, "res_out", residual);
    check_in(head, "res_in", residual);
    check_in(head, "mixed", final_mx);
    check_out(head, "logits", logits);

    rt.plan = &p;
    for (int i = 0; i < 2; ++i) {
        rt.res[i] = axera_cmm_alloc_raw(residual);
    }
    for (const qwen4exp_layers::tensor & t : p.scratch) {
        rt.scratch_b[t.name] = t.bytes;
        rt.scratch[t.name]  = axera_cmm_alloc_raw(t.bytes);
    }
    rt.logits_b = logits;
    rt.logits   = axera_cmm_alloc_raw(logits);
    GGML_LOG_INFO("axera qwen4exp: layered %s: %zu calls, residual %.3f MiB, scratch %.3f MiB, logits %.3f MiB\n",
                  p.decode ? "decode" : "prefill", p.calls.size(), residual / 1048576.0,
                  [&] {
                      size_t z = 0;
                      for (const auto & q : rt.scratch_b) z += q.second;
                      return z / 1048576.0;
                  }(),
                  logits / 1048576.0);
}

void qwen4exp::init_layered_loop40(const qwen4exp_layers::plan & p, layered_runtime & rt, const kernel & loop,
                                   const kernel & head) {
    const size_t residual = p.residual_bytes;
    const size_t expect_residual = (size_t) p.rows * branches * hidden * sizeof(float);
    if (residual != expect_residual) {
        GGML_ABORT("axera qwen4exp: layered decode residual is %zu bytes, expected %zu\n", residual, expect_residual);
    }
    auto check_in = [](const kernel & k, const char * name, size_t want) {
        const int idx = k.find_input(name);
        if (idx < 0) {
            GGML_ABORT("axera qwen4exp: kernel %s has no input %s\n", k.desc->role.c_str(), name);
        }
        const size_t got = k.desc->in.at((size_t) idx).bytes;
        if (got != want) {
            GGML_ABORT("axera qwen4exp: kernel %s input %s is %zu bytes, expected %zu\n", k.desc->role.c_str(), name,
                       got, want);
        }
    };
    auto check_out = [](const kernel & k, const char * name, size_t want) {
        const int idx = k.find_output(name);
        if (idx < 0) {
            GGML_ABORT("axera qwen4exp: kernel %s has no output %s\n", k.desc->role.c_str(), name);
        }
        const size_t got = k.desc->out.at((size_t) idx).bytes;
        if (got != want) {
            GGML_ABORT("axera qwen4exp: kernel %s output %s is %zu bytes, expected %zu\n", k.desc->role.c_str(), name,
                       got, want);
        }
    };
    auto scratch_bytes = [&](const char * name) {
        for (const qwen4exp_layers::tensor & t : p.scratch) {
            if (t.name == name) return t.bytes;
        }
        GGML_ABORT("axera qwen4exp: layered decode plan has no scratch %s\n", name);
    };
    const size_t final_mx = scratch_bytes("head_mixed");
    const size_t logits   = (size_t) p.rows * vocab * sizeof(float);
    check_in(loop, "res_in", residual);
    check_out(loop, "res_out", residual);
    check_in(head, "res_in", residual);
    check_in(head, "mixed", final_mx);
    check_out(head, "logits", logits);
    rt.plan = &p;
    for (int i = 0; i < 2; ++i) {
        rt.res[i] = axera_cmm_alloc_raw(residual);
    }
    for (const qwen4exp_layers::tensor & t : p.scratch) {
        rt.scratch_b[t.name] = t.bytes;
        rt.scratch[t.name]   = axera_cmm_alloc_raw(t.bytes);
    }
    rt.logits_b = logits;
    rt.logits   = axera_cmm_alloc_raw(logits);
    GGML_LOG_INFO("axera qwen4exp: layered decode (dec_loop40): residual %.3f MiB, logits %.3f MiB\n",
                  residual / 1048576.0, logits / 1048576.0);
}

void qwen4exp::init_layered_group(const qwen4exp_layers::plan & p, layered_runtime & rt) {
    GGML_ASSERT(p.layer_first);
    const size_t group_res = p.residual_bytes;
    const size_t page_res  = (size_t) p.page_rows * branches * hidden * sizeof(float);
    const size_t page_ffn  = (size_t) p.page_rows * hidden * sizeof(ggml_bf16_t);
    const size_t page_inj  = (size_t) p.page_rows * branches * sizeof(ggml_bf16_t);
    const size_t group_ffn = (size_t) p.page_rows * p.max_pages * hidden * sizeof(ggml_bf16_t);
    const size_t group_inj = (size_t) p.page_rows * p.max_pages * branches * sizeof(ggml_bf16_t);
    const size_t logits    = (size_t) p.page_rows * vocab * sizeof(float);

    auto check_in = [](const kernel & k, const char * name, size_t want) {
        const int idx = k.find_input(name);
        if (idx < 0) {
            GGML_ABORT("axera qwen4exp: kernel %s has no input %s\n", k.desc->role.c_str(), name);
        }
        const size_t got = k.desc->in.at((size_t) idx).bytes;
        if (got != want) {
            GGML_ABORT("axera qwen4exp: kernel %s input %s is %zu bytes, expected %zu\n",
                       k.desc->role.c_str(), name, got, want);
        }
    };
    auto check_out = [](const kernel & k, const char * name, size_t want) {
        const int idx = k.find_output(name);
        if (idx < 0) {
            GGML_ABORT("axera qwen4exp: kernel %s has no output %s\n", k.desc->role.c_str(), name);
        }
        const size_t got = k.desc->out.at((size_t) idx).bytes;
        if (got != want) {
            GGML_ABORT("axera qwen4exp: kernel %s output %s is %zu bytes, expected %zu\n",
                       k.desc->role.c_str(), name, got, want);
        }
    };

    const kernel & gdn = man.get("pre_gdn");
    const kernel & qsa = man.get("pre_qsa");
    for (const kernel * k : { &gdn, &qsa }) {
        check_in(*k, "res_in", page_res);
        check_in(*k, "mixed_attn", page_ffn);
        check_in(*k, "injection_attn", page_inj);
        check_in(*k, "mixed_ffn", page_ffn);
        check_in(*k, "injection_ffn", page_inj);
        if (!p.decode) {
            check_in(*k, "valid_tokens", sizeof(int32_t));
        }
        check_out(*k, "res_mid", page_res);
    }
    check_in(gdn, "layer_index", sizeof(int32_t));
    check_in(gdn, "gdn_index", sizeof(int32_t));
    check_in(gdn, "state_active", sizeof(float));
    check_in(qsa, "layer_index", sizeof(int32_t));
    check_in(qsa, "qsa_index", sizeof(int32_t));
    if (man.has("pre_qsa_causal")) {
        const kernel & qsa_causal = man.get("pre_qsa_causal");
        check_in(qsa_causal, "res_in", page_res);
        check_in(qsa_causal, "mixed_attn", page_ffn);
        check_in(qsa_causal, "injection_attn", page_inj);
        check_in(qsa_causal, "mixed_ffn", page_ffn);
        check_in(qsa_causal, "injection_ffn", page_inj);
        check_in(qsa_causal, "valid_tokens", sizeof(int32_t));
        check_in(qsa_causal, "layer_index", sizeof(int32_t));
        check_in(qsa_causal, "qsa_index", sizeof(int32_t));
        check_out(qsa_causal, "res_mid", page_res);
    }

    for (const qwen4exp_layers::moe_tier & t : p.moe_tiers) {
        const kernel & moe = man.get(t.role);
        const size_t rows = (size_t) t.rows;
        const size_t tier_res = rows * branches * hidden * sizeof(float);
        const size_t tier_ffn = rows * hidden * sizeof(ggml_bf16_t);
        const size_t tier_inj = rows * branches * sizeof(ggml_bf16_t);
        if (tier_res > group_res || tier_ffn > group_ffn || tier_inj > group_inj) {
            GGML_ABORT("axera qwen4exp: MoE tier %s is larger than the %d-page group\n",
                       t.role.c_str(), p.max_pages);
        }
        check_in(moe, "res_mid", tier_res);
        check_in(moe, "mixed_ffn", tier_ffn);
        check_in(moe, "injection_ffn", tier_inj);
        check_in(moe, "moe_scratch", 4 * (rows + 1) * hidden * sizeof(ggml_bf16_t));
        check_in(moe, "moe_out", tier_ffn);
        check_out(moe, "res_out", tier_res);
    }
    const kernel & ple = man.get("ple");
    check_in(ple, "res_in", page_res);
    check_in(ple, "ple_embd", page_ffn);
    check_out(ple, "res_out", page_res);
    const kernel & head = man.get("head");
    check_in(head, "res_in", page_res);
    check_in(head, "mixed", page_ffn);
    check_out(head, "logits", logits);

    rt.plan = &p;
    for (int i = 0; i < 2; ++i) {
        rt.res[i] = axera_cmm_alloc_raw(group_res);
    }
    for (const qwen4exp_layers::tensor & t : p.scratch) {
        rt.scratch_b[t.name] = t.bytes;
        rt.scratch[t.name]  = axera_cmm_alloc_raw(t.bytes);
    }
    for (const char * sn : { "q_scratch", "gate_scratch" }) {
        const int idx = qsa.find_input(sn);
        if (idx >= 0) {
            const size_t want = qsa.desc->in.at((size_t) idx).bytes;
            if (rt.scratch.count(sn)) {
                if (rt.scratch_b.at(sn) != want) {
                    GGML_ABORT("axera qwen4exp: scratch %s is %zu bytes, pre_qsa wants %zu\n",
                               sn, rt.scratch_b.at(sn), want);
                }
            } else {
                rt.scratch_b[sn] = want;
                rt.scratch[sn]   = axera_cmm_alloc(want);
            }
        }
    }
    rt.logits_b = logits;
    rt.logits   = axera_cmm_alloc_raw(logits);
    size_t scratch_total = 0;
    for (const auto & q : rt.scratch_b) scratch_total += q.second;
    GGML_LOG_INFO("axera qwen4exp: layered layer-first prefill: %d pages/group, residual %.1f MiB, scratch %.1f MiB, logits %.1f MiB\n",
                  p.max_pages, group_res / 1048576.0, scratch_total / 1048576.0, logits / 1048576.0);
}

// Optional GGML_AXERA_Q4E_DUMP_LAYERS="0,1,2" restricts the per-call mixer
// dumps (res_in / res_mid / 4 HC auxiliaries) to the listed layers so a board
// dump stays small; defaults to layers 0..2.  res_out/ple/head always dump.
static bool dump_layer_selected(int layer) {
    static const std::set<int> sel = [] {
        std::set<int> s;
        const char * e = std::getenv("GGML_AXERA_Q4E_DUMP_LAYERS");
        const std::string spec = (e && *e) ? e : "0,1,2,3";
        std::stringstream ss(spec);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) {
                s.insert(std::atoi(tok.c_str()));
            }
        }
        return s;
    }();
    return sel.count(layer) != 0;
}

double qwen4exp::run_layered_group_step(const qwen4exp_layers::plan & p, layered_runtime & rt,
                                        const qwen4exp_layers::group_visit & v, int pages,
                                        int valid_rows, int moe_tier, const char * role_override) {
    auto & states = state_pre;
    auto & dyn = (!v.moe && v.page >= 0 && (size_t) v.page < dyn_pre_pages.size())
        ? dyn_pre_pages[(size_t) v.page] : dyn_pre;
    std::string role;
    if (role_override) {
        role = role_override;
    } else if (v.moe) {
        if (moe_tier >= 0) {
            if ((size_t) moe_tier >= p.moe_tiers.size()) {
                GGML_ABORT("axera qwen4exp: MoE tier %d is outside the manifest\n", moe_tier);
            }
            const qwen4exp_layers::moe_tier & tier = p.moe_tiers[(size_t) moe_tier];
            if (tier.rows < pages * p.page_rows) {
                GGML_ABORT("axera qwen4exp: MoE tier %s has %d rows for a %d-page group\n",
                           tier.role.c_str(), tier.rows, pages);
            }
            const int rows = valid_rows >= 0 ? valid_rows : pages * p.page_rows;
            if (!qwen4exp_layers::tier_allows_rows(tier, rows)) {
                GGML_ABORT("axera qwen4exp: MoE tier %s does not accept %d valid rows\n",
                           tier.role.c_str(), rows);
            }
            role = tier.role;
        } else {
            role = qwen4exp_layers::moe_role_for(
                p, pages, valid_rows >= 0 ? valid_rows : pages * p.page_rows);
        }
    } else {
        switch (v.step->kernel) {
            case qwen4exp_layers::kind::gdn: role = "pre_gdn"; break;
            case qwen4exp_layers::kind::qsa: {
                int32_t kv_length = 0;
                auto it = dyn.find("kv_length");
                if (it == dyn.end() || it->second->size < sizeof(int32_t)) {
                    GGML_ABORT("axera qwen4exp: QSA prefill call has no kv_length\n");
                }
                memcpy(&kv_length, it->second->vir, sizeof(kv_length));
                if (kv_length <= 0 || (int64_t) kv_length > context) {
                    GGML_ABORT("axera qwen4exp: QSA prefill kv_length %d outside -c %lld\n",
                               kv_length, (long long) context);
                }
                const qsa_tier * tier = pick_tier(pre_qsa_tiers, kv_length);
                if (tier) {
                    role = tier->role;
                } else {
                    role = "pre_qsa";
                    if (man.has("pre_qsa_causal") && kv_length <= 2048) {
                        role = "pre_qsa_causal";
                    }
                }
                break;
            }
            case qwen4exp_layers::kind::ple: role = "ple"; break;
            case qwen4exp_layers::kind::head: role = "head"; break;
        }
    }
    const kernel & k = man.get(role);
    const std::string prof = "qwen4exp " + role + (v.moe ? " g" : " p") +
        std::to_string(v.moe ? pages : v.page) + (v.moe && v.page >= 0 ? "pg" + std::to_string(v.page) : "");
    const std::string bind_what = prof + " host_bind";
    axera_timer bind_timer(bind_what.c_str());
    const size_t page_res = (size_t) p.page_rows * branches * hidden * sizeof(float);
    const size_t page_ffn = (size_t) p.page_rows * hidden * sizeof(ggml_bf16_t);
    const size_t page_inj = (size_t) p.page_rows * branches * sizeof(ggml_bf16_t);
    // A per-page MoE probe uses v.page >= 0 to bind this page's residual /
    // mixed_ffn slices, exactly like a mixer call.  A normal group MoE keeps
    // v.page == -1 and binds the whole group at offset 0.
    const size_t page_off = v.page >= 0 ? (size_t) v.page * page_res : 0;
    const size_t poff = v.moe ? page_off : (size_t) v.page * page_res;

    auto at = [](const axera_cmm & c, size_t off, size_t bytes) {
        return axera_io(c.get(), (uint8_t *) c->vir + off, bytes);
    };
    auto checked = [&](const axera_cmm & c, const std::string & storage, size_t capacity,
                       size_t off, size_t bytes, const char * role, const char * name) {
        if (off > capacity || bytes > capacity - off) {
            GGML_ABORT("axera qwen4exp: %s IO %s offsets [%zu,%zu) exceed %s (%zu bytes)\n",
                       role, name, off, off + bytes, storage.c_str(), capacity);
        }
        return at(c, off, bytes);
    };

    std::vector<AX_ENGINE_IO_BUFFER_T> in;
    in.reserve(k.desc->in.size());
    for (const io_desc & d : k.desc->in) {
        if (d.name == "res_in") {
            in.push_back(checked(rt.res[v.res_in], "residual", p.residual_bytes, poff, d.bytes,
                                 role.c_str(), d.name.c_str()));
        } else if (d.name == "res_mid" && v.moe) {
            in.push_back(checked(rt.scratch.at("res_mid"), "res_mid", rt.scratch_b.at("res_mid"), page_off,
                                 d.bytes, role.c_str(), d.name.c_str()));
        } else if (d.name == "mixed_ffn") {
            const size_t off = v.page >= 0 ? (size_t) v.page * page_ffn : 0;
            in.push_back(checked(rt.scratch.at("mixed_ffn"), "mixed_ffn", rt.scratch_b.at("mixed_ffn"),
                                 off, d.bytes, role.c_str(), d.name.c_str()));
        } else if (d.name == "injection_ffn") {
            const size_t off = v.page >= 0 ? (size_t) v.page * page_inj : 0;
            in.push_back(checked(rt.scratch.at("injection_ffn"), "injection_ffn",
                                 rt.scratch_b.at("injection_ffn"), off, d.bytes,
                                 role.c_str(), d.name.c_str()));
        } else if (d.name == "moe_out" && v.page >= 0) {
            // moe_out is the per-page normalized-input staging for the 256-row
            // per-page probe; a full group MoE keeps the legacy offset 0.
            const size_t off = (size_t) v.page * page_ffn;
            in.push_back(checked(rt.scratch.at("moe_out"), "moe_out", rt.scratch_b.at("moe_out"),
                                 off, d.bytes, role.c_str(), d.name.c_str()));
        } else if (state_names.count(d.name)) {
            in.push_back(axera_io(states.at(d.name), d.bytes));
        } else if (dynamic_names.count(d.name)) {
            in.push_back(axera_io(dyn.at(d.name), d.bytes));
        } else if (rt.scratch.count(d.name == "mixed" ? "head_mixed" : d.name)) {
            in.push_back(axera_io(rt.scratch.at(d.name == "mixed" ? "head_mixed" : d.name), d.bytes));
        } else {
            in.push_back(axera_io(weights.at(d.name), d.bytes));
        }
    }

    std::vector<AX_ENGINE_IO_BUFFER_T> out;
    std::vector<const axera_cmm *>     out_bufs;
    out.reserve(k.desc->out.size());
    for (const io_desc & d : k.desc->out) {
        if (d.name == "res_mid") {
            out.push_back(checked(rt.scratch.at("res_mid"), "res_mid", rt.scratch_b.at("res_mid"), poff,
                                  d.bytes, role.c_str(), d.name.c_str()));
            out_bufs.push_back(&rt.scratch.at("res_mid"));
        } else if (d.name == "res_out") {
            out.push_back(checked(rt.res[v.res_out], "residual", p.residual_bytes, poff, d.bytes,
                                  role.c_str(), d.name.c_str()));
            out_bufs.push_back(&rt.res[v.res_out]);
        } else if (d.name == "logits") {
            out.push_back(axera_io(rt.logits, d.bytes));
            out_bufs.push_back(&rt.logits);
        } else {
            GGML_ABORT("axera qwen4exp: layer-first kernel %s has unexpected output %s\n", role.c_str(), d.name.c_str());
        }
    }
    bind_timer.stop();

    // P2: pre_moe_256 was finite on a fresh (c0==0) call but produced NaNs on
    // a later single-page call, while the 1024-row tier stayed finite.  The
    // shared MoE staging buffers outlive the call, and the kernel's staging
    // path can read a lane before fully replacing it.  Start every MoE launch
    // from finite zeroes; `GGML_AXERA_Q4E_MOE_FRESH=0` restores the old
    // in-place residue for A/B.
    const bool moe_fresh = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_MOE_FRESH");
        return !e || std::atoi(e) != 0;
    }();
    // `GGML_AXERA_Q4E_MOE_FRESH_ALL=1` extends the fresh-zero hypothesis to every
    // MoE tier and both DDR staging buffers.  The d25 A/B showed the same mixer
    // inputs producing different `res_out` already at layer 0, which then grows
    // ~100x by layer 39; the likely seed is uninitialised moe_scratch/moe_out
    // residue that only the 256 tier currently clears.
    const bool moe_fresh_all = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_MOE_FRESH_ALL");
        return e && std::atoi(e) != 0;
    }();
    if (v.moe && (moe_fresh_all || (moe_fresh && role == "pre_moe_256"))) {
        for (const io_desc & d : k.desc->in) {
            if (d.name != "moe_out" && !(moe_fresh_all && d.name == "moe_scratch")) {
                continue;
            }
            const auto it = rt.scratch.find(d.name);
            if (it == rt.scratch.end()) {
                continue;
            }
            if (d.bytes > it->second->size) {
                GGML_ABORT("axera qwen4exp: MoE fresh %s is %zu bytes, buffer %zu\n",
                           d.name.c_str(), d.bytes, it->second->size);
            }
            // A per-page probe binds moe_out at the page slice; zero the same
            // slice rather than the base of the shared buffer.  moe_scratch is
            // a shared per-call scratch and is always zeroed from its base.
            const size_t fresh_off = (d.name == "moe_out" && v.page >= 0) ? page_off : 0;
            if (fresh_off > it->second->size || d.bytes > it->second->size - fresh_off) {
                GGML_ABORT("axera qwen4exp: MoE fresh %s slice [%zu,%zu) exceeds %zu\n",
                           d.name.c_str(), fresh_off, fresh_off + d.bytes, it->second->size);
            }
            uint8_t * dst = (uint8_t *) it->second->vir + fresh_off;
            std::memset(dst, 0, d.bytes);
            flush_range(it->second, dst, d.bytes);
        }
    }

    const bool zero_aux = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_ZERO_AUX");
        return e && std::atoi(e) != 0;
    }();
    if (zero_aux && !v.moe && (v.step->kernel == qwen4exp_layers::kind::gdn ||
                               v.step->kernel == qwen4exp_layers::kind::qsa)) {
        // pre_gdn/pre_qsa expose the four HC auxiliaries as in/out graph
        // inputs.  Their values are fully rewritten by the kernel; R21-G/R23-P
        // measured only 1-4 ULP drift without the zero fill.  Keep the old
        // behaviour behind an explicit switch for A/B debugging.
        const std::string zero_what = prof + " host_zero";
        axera_timer zero_timer(zero_what.c_str());
        auto zero_aux = [&](const char * name, size_t off, size_t bytes) {
            const axera_cmm & c = rt.scratch.at(name);
            if (off > c->size || bytes > c->size - off) {
                GGML_ABORT("axera qwen4exp: zero %s range [%zu,%zu) exceeds %zu bytes\n", name, off,
                           off + bytes, c->size);
            }
            uint8_t * p = (uint8_t *) c->vir + off;
            std::memset(p, 0, bytes);
            flush_range(c, p, bytes);
        };
        zero_aux("mixed_attn", 0, page_ffn);
        zero_aux("injection_attn", 0, page_inj);
        zero_aux("mixed_ffn", (size_t) v.page * page_ffn, page_ffn);
        zero_aux("injection_ffn", (size_t) v.page * page_inj, page_inj);
    }

    if (v.moe && valid_rows >= 0) {
        if (valid_rows <= 0 || valid_rows > pages * p.page_rows) {
            GGML_ABORT("axera qwen4exp: MoE group has %d valid rows for %d pages\n", valid_rows, pages);
        }
        // The v12p pre_moe roles predate this input, so it is optional.  New
        // kernels can advertise valid_tokens and route only the real rows;
        // padding rows still exist in the capacity-sized buffers.
        const auto it = dyn_pre.find("valid_tokens");
        if (it != dyn_pre.end()) {
            const int32_t value = valid_rows;
            memcpy(it->second->vir, &value, sizeof(value));
            flush_range(it->second, it->second->vir, sizeof(value));
        }
    }

    axera_timer timer(prof.c_str());
    const auto kernel_t0 = std::chrono::steady_clock::now();
    k.run(in, out, prof.c_str());
    const double kernel_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - kernel_t0).count();
    timer.stop();
    const std::string post_what = prof + " host_post";
    axera_timer post_timer(post_what.c_str());
    // Layer-first activations stay on the NPU: res_out is the next layer's
    // res_in, and res_mid is the trailing MoE's input.  Logits are invalidated
    // by publish_many() for exactly the rows the caller requested, not for the
    // whole 242 MiB page.
    post_timer.stop();

    nondet_capture_step(p, rt, v, pages, valid_rows);

    if (dump_group) {
        const char * dump_dir = std::getenv("GGML_AXERA_Q4E_DUMP");
        if (dump_dir) {
            char path[1024];
            if (v.moe) {
                for (int page = 0; page < dump_pages; ++page) {
                    std::snprintf(path, sizeof(path), "%s/res_out_layer%02d_page%02d%s.bin", dump_dir,
                                  v.layer, page, dump_suffix.c_str());
                    dump_cmm_range(rt.res[v.res_out], (size_t) page * page_res, page_res, path);
                }
            } else if (v.step->kernel == qwen4exp_layers::kind::ple) {
                std::snprintf(path, sizeof(path), "%s/res_out_ple_page%02d%s.bin", dump_dir, v.page,
                              dump_suffix.c_str());
                dump_cmm_range(rt.res[v.res_out], poff, page_res, path);
            } else if (v.step->kernel == qwen4exp_layers::kind::head) {
                static const int rows = [] {
                    const char * e = std::getenv("GGML_AXERA_Q4E_DUMP_ROWS");
                    return e ? std::max(1, std::min(PAGE, std::atoi(e))) : 8;
                }();
                std::snprintf(path, sizeof(path), "%s/head_logits_page%02d%s.f32", dump_dir, v.page,
                              dump_suffix.c_str());
                dump_cmm_range(rt.logits, 0, (size_t) rows * vocab * sizeof(float), path);
            } else if ((v.step->kernel == qwen4exp_layers::kind::gdn ||
                        v.step->kernel == qwen4exp_layers::kind::qsa) &&
                       dump_layer_selected(v.step->layer)) {
                // Layer-first mixer call.  Dump the residual actually fed in,
                // the residual-after-mixer that becomes the trailing MoE input,
                // and the four HC auxiliaries so a board dump can be compared
                // call-by-call with the CPU reference to find the first bad
                // launch (mixer vs pre_moe).
                const int layer = v.step->layer;
                std::snprintf(path, sizeof(path), "%s/mixer_res_in_layer%02d_page%02d%s.bin",
                              dump_dir, layer, v.page, dump_suffix.c_str());
                dump_cmm_range(rt.res[v.res_in], poff, page_res, path);
                std::snprintf(path, sizeof(path), "%s/mixer_res_mid_layer%02d_page%02d%s.bin",
                              dump_dir, layer, v.page, dump_suffix.c_str());
                dump_cmm_range(rt.scratch.at("res_mid"), poff, page_res, path);
                std::snprintf(path, sizeof(path), "%s/mixer_mixed_attn_layer%02d_page%02d%s.bin",
                              dump_dir, layer, v.page, dump_suffix.c_str());
                dump_cmm_range(rt.scratch.at("mixed_attn"), 0, page_ffn, path);
                std::snprintf(path, sizeof(path), "%s/mixer_injection_attn_layer%02d_page%02d%s.bin",
                              dump_dir, layer, v.page, dump_suffix.c_str());
                dump_cmm_range(rt.scratch.at("injection_attn"), 0, page_inj, path);
                std::snprintf(path, sizeof(path), "%s/mixer_mixed_ffn_layer%02d_page%02d%s.bin",
                              dump_dir, layer, v.page, dump_suffix.c_str());
                dump_cmm_range(rt.scratch.at("mixed_ffn"), (size_t) v.page * page_ffn, page_ffn, path);
                std::snprintf(path, sizeof(path), "%s/mixer_injection_ffn_layer%02d_page%02d%s.bin",
                              dump_dir, layer, v.page, dump_suffix.c_str());
                dump_cmm_range(rt.scratch.at("injection_ffn"), (size_t) v.page * page_inj, page_inj,
                               path);
            }
        }
    }
    return kernel_ms;
}

void qwen4exp::run_layered_call(const qwen4exp_layers::plan & p, layered_runtime & rt, bool decode,
                                const qwen4exp_layers::call & c, int res_in, int res_out,
                                const std::string & page_tag) {
    const char * role = nullptr;
    switch (c.kernel) {
        case qwen4exp_layers::kind::gdn:
            role = p.verify ? "ver_gdn" : (decode ? "dec_gdn" : "layer_gdn");
            break;
        case qwen4exp_layers::kind::qsa:
            role = p.verify ? "ver_qsa" : (decode ? "dec_qsa" : "layer_qsa");
            if (decode && !p.verify && !dec_qsa_tiers.empty()) {
                int32_t kv_length = 0;
                auto it = dyn_dec.find("kv_length");
                if (it != dyn_dec.end() && it->second->size >= sizeof(int32_t)) {
                    memcpy(&kv_length, it->second->vir, sizeof(kv_length));
                }
                if (kv_length > 0) {
                    const qsa_tier * tier = pick_tier(dec_qsa_tiers, kv_length);
                    if (tier) {
                        role = tier->role.c_str();
                    }
                }
            }
            break;
        case qwen4exp_layers::kind::ple:
            role = p.verify ? "ver_ple" : (decode ? "dec_ple" : "ple");
            break;
        case qwen4exp_layers::kind::head:
            role = p.verify ? "ver_head" : (decode ? "dec_head" : "head");
            break;
    }
    const kernel & k = man.get(role);
    const std::string prof = std::string("qwen4exp ") + role + " " + page_tag;
    const std::string bind_what = prof + " host_bind";
    axera_timer bind_timer(bind_what.c_str());
    auto & states = decode ? state_dec : state_pre;
    auto & dyn    = p.verify ? dyn_ver : (decode ? dyn_dec : dyn_pre);

    std::vector<AX_ENGINE_IO_BUFFER_T> in;
    in.reserve(k.desc->in.size());
    for (const io_desc & d : k.desc->in) {
        if (d.name == "res_in") {
            if (res_in < 0 || res_in > 1) {
                GGML_ABORT("axera qwen4exp: %s has no residual input buffer\n", role);
            }
            in.push_back(axera_io(rt.res[res_in], d.bytes));
        } else if (state_names.count(d.name)) {
            in.push_back(axera_io(states.at(d.name), d.bytes));
        } else if (dynamic_names.count(d.name)) {
            in.push_back(axera_io(dyn.at(d.name), d.bytes));
        } else if (rt.scratch.count(d.name == "mixed" ? "head_mixed" : d.name)) {
            in.push_back(axera_io(rt.scratch.at(d.name == "mixed" ? "head_mixed" : d.name), d.bytes));
        } else {
            in.push_back(axera_io(weights.at(d.name), d.bytes));
        }
    }

    std::vector<AX_ENGINE_IO_BUFFER_T> out;
    std::vector<const axera_cmm *>     out_bufs;
    out.reserve(k.desc->out.size());
    out_bufs.reserve(k.desc->out.size());
    for (const io_desc & d : k.desc->out) {
        if (d.name == "res_out") {
            if (res_out < 0 || res_out > 1 || res_out == res_in) {
                GGML_ABORT("axera qwen4exp: %s res_out aliases res_in\n", role);
            }
            out.push_back(axera_io(rt.res[res_out], d.bytes));
            out_bufs.push_back(&rt.res[res_out]);
        } else if (d.name == "logits") {
            if (!rt.logits || d.bytes != rt.logits_b) {
                GGML_ABORT("axera qwen4exp: %s logits output does not match %s\n", role,
                           p.decode ? "decode_layers" : "prefill_layers");
            }
            out.push_back(axera_io(rt.logits, d.bytes));
            out_bufs.push_back(&rt.logits);
        } else if (d.name == "gdn_state_rows" || d.name == "gdn_conv_rows") {
            const bool is_state = d.name == "gdn_state_rows";
            const axera_cmm & base = is_state ? ver_gdn_state_rows : ver_gdn_conv_rows;
            const size_t per_layer = is_state ? ver_gdn_state_b : ver_gdn_conv_b;
            if (c.index < 0 || c.index >= n_gdn || per_layer != d.bytes) {
                GGML_ABORT("axera qwen4exp: %s output %s is %zu bytes, index %d\n", role, d.name.c_str(),
                           d.bytes, c.index);
            }
            out.push_back(axera_io(base.get(), (uint8_t *) base->vir + (size_t) c.index * per_layer, d.bytes));
            out_bufs.push_back(&base);
        } else if (d.name == "ple_state_rows") {
            if (d.bytes != ver_ple_state_b) {
                GGML_ABORT("axera qwen4exp: %s ple_state_rows is %zu bytes, expected %zu\n", role, d.bytes,
                           ver_ple_state_b);
            }
            out.push_back(axera_io(ver_ple_state_rows, d.bytes));
            out_bufs.push_back(&ver_ple_state_rows);
        } else if (d.name == "state_out") {
            auto & live = states.at("ple_state");
            out.push_back(axera_io(live, d.bytes));
            out_bufs.push_back(&live);
        } else {
            GGML_ABORT("axera qwen4exp: layered kernel %s has unexpected output %s\n", role, d.name.c_str());
        }
    }

    bind_timer.stop();
    axera_timer timer(prof.c_str());
    k.run(in, out, prof.c_str());
    timer.stop();
    const std::string post_what = prof + " host_post";
    axera_timer post_timer(post_what.c_str());
    for (size_t i = 0; i < out.size(); ++i) {
        // Logits are read by publish(), which invalidates just the published
        // row.  Verify's state-row snapshots are copied by rewind, so keep
        // invalidating those here.  res_out stays on the NPU.
        if (k.desc->out[i].name != "logits") {
            invalidate_range(*out_bufs[i], out[i].pVirAddr, k.desc->out[i].bytes);
        }
    }
    post_timer.stop();
}

void qwen4exp::run_layered_prefill(int64_t c0, int T, int64_t src_row, const int32_t * positions,
                                   const int32_t * pos4, bool mrope, const int32_t * out_rows,
                                   ggml_tensor * logits) {
    gdn_pend_flush();
    if (c0 % PAGE != 0 && T > PAGE - c0 % PAGE) {
        GGML_ABORT("axera qwen4exp: unaligned layered prefill at cell %lld spans %d rows past its page\n",
                   (long long) c0, T);
    }
    const char * prefill_prof_env = std::getenv("GGML_AXERA_Q4E_PROF_CALL");
    const bool prof_call = prefill_prof_env && *prefill_prof_env && std::atoi(prefill_prof_env) != 0;
    const auto prefill_t0 = std::chrono::steady_clock::now();
    auto set_i32 = [&](const char * name, int32_t v) {
        auto it = dyn_pre.find(name);
        if (it != dyn_pre.end()) {
            memcpy(it->second->vir, &v, sizeof(v));
            flush_range(it->second, it->second->vir, sizeof(v));
        }
    };
    auto set_f32 = [&](const char * name, float v) {
        auto it = dyn_pre.find(name);
        if (it != dyn_pre.end()) {
            memcpy(it->second->vir, &v, sizeof(v));
            flush_range(it->second, it->second->vir, sizeof(v));
        }
    };

    if (layered_plan.layer_first) {
        const char * dump_dir = std::getenv("GGML_AXERA_Q4E_DUMP");
        if (dump_dir && *dump_dir) {
            mkdir(dump_dir, 0777);
        }
        // Fill one dynamic slot per page before the layer loop.  The layer-first
        // path revisits page 0 after every other page; reusing one set of
        // dynamic buffers would bind later layers to the last page's positions,
        // prefix and cache location.
        std::vector<qwen4exp_layers::prefill_run> runs;
        try {
            runs = qwen4exp_layers::plan_prefill_runs(layered_plan, T);
        } catch (const std::invalid_argument & err) {
            GGML_ABORT("axera qwen4exp: %s\n", err.what());
        }

        // P1: when one llama ubatch contains several 256-row pages, a serial
        // schedule runs every layer of page p before touching page p+1.  The
        // board's final release A/B showed no precision gain and roughly 2x
        // the time, so layer-first is the default; =1 keeps the serial mode
        // for diagnosis.
        const char * serial_env = std::getenv("GGML_AXERA_Q4E_PAGE_SERIAL");
        const bool page_serial = serial_env && *serial_env && std::atoi(serial_env) != 0;
        if (page_serial) {
            std::vector<qwen4exp_layers::prefill_run> per_page;
            per_page.reserve((size_t) T / PREFILL_ROWS + 1);
            for (const qwen4exp_layers::prefill_run & run : runs) {
                for (int i = 0; i < run.pages; ++i) {
                    const int valid = i == run.pages - 1 ? run.valid_last : PREFILL_ROWS;
                    qwen4exp_layers::prefill_run r;
                    r.first_page = run.first_page + i;
                    r.pages      = 1;
                    r.rows       = valid;
                    r.valid_last = valid;
                    r.tier       = run.tier;
                    try {
                        const std::vector<qwen4exp_layers::prefill_run> one =
                            qwen4exp_layers::plan_prefill_runs(layered_plan, valid);
                        if (one.size() == 1) {
                            r.tier = one.front().tier;
                        }
                    } catch (const std::invalid_argument &) {
                        // A partial tail page can fail an exact allowed_rows
                        // contract on its own.  Keep the group tier for it; the
                        // final page still carries valid_tokens=valid.
                    }
                    per_page.push_back(r);
                }
            }
            runs.swap(per_page);
        }

        auto set_map_i32 = [&](std::map<std::string, axera_cmm> & m, const char * name, int32_t v) {
            auto it = m.find(name);
            if (it != m.end()) {
                memcpy(it->second->vir, &v, sizeof(v));
                flush_range(it->second, it->second->vir, sizeof(v));
            }
        };
        auto set_map_f32 = [&](std::map<std::string, axera_cmm> & m, const char * name, float v) {
            auto it = m.find(name);
            if (it != m.end()) {
                memcpy(it->second->vir, &v, sizeof(v));
                flush_range(it->second, it->second->vir, sizeof(v));
            }
        };
        auto zero_rows = [&](const char * name, size_t row_bytes, int64_t from, int64_t to) {
            if (to <= from) {
                return;
            }
            const axera_cmm & c = layered_rt.scratch.at(name);
            const size_t off = (size_t) from * row_bytes;
            const size_t bytes = (size_t) (to - from) * row_bytes;
            if (off > c->size || bytes > c->size - off) {
                GGML_ABORT("axera qwen4exp: zero %s rows [%lld,%lld) exceeds %zu bytes\n", name,
                           (long long) from, (long long) to, c->size);
            }
            uint8_t * p = (uint8_t *) c->vir + off;
            std::memset(p, 0, bytes);
            flush_range(c, p, bytes);
        };

        for (const qwen4exp_layers::prefill_run & run : runs) {
            const auto group_t0 = std::chrono::steady_clock::now();
            const double group_kernel_t0 = prof_prefill_kernel_ms;
            const qwen4exp_layers::moe_tier & tier = layered_plan.moe_tiers.at((size_t) run.tier);
            const int chunk = run.pages;
            const bool group_has_tail = run.valid_last < PREFILL_ROWS;
            nondet_group_pages = chunk;
            nondet_group_valid_last = run.valid_last;
            prof_full_pages += chunk - (group_has_tail ? 1 : 0);
            if (group_has_tail) {
                prof_tail_tokens += run.valid_last;
            }
            const int64_t chunk_c0 = c0 + (int64_t) run.first_page * PREFILL_ROWS;
            const int64_t chunk_src = src_row + (int64_t) run.first_page * PREFILL_ROWS;
            const int32_t * chunk_out = out_rows ? out_rows + (size_t) run.first_page * PREFILL_ROWS : nullptr;

            const char * selfcheck_env = std::getenv("GGML_AXERA_Q4E_SELFCHECK");
            const int selfcheck_pages = [] {
                const char * e = std::getenv("GGML_AXERA_Q4E_SELFCHECK_PAGES");
                return e ? std::max(0, std::atoi(e)) : 2;
            }();
            const int selfcheck_tokens = [] {
                const char * e = std::getenv("GGML_AXERA_Q4E_SELFCHECK_TOKENS");
                return e ? std::max(0, std::atoi(e)) : 0;
            }();
            const int selfcheck_page = (int) (chunk_c0 / PAGE);
            const bool selfcheck_possible = layered_dec && !man.has("dec_loop40");
            const bool selfcheck_run = selfcheck_env && *selfcheck_env && selfcheck_possible &&
                chunk == 1 && selfcheck_page >= 0 && selfcheck_page < selfcheck_pages;
            if (selfcheck_env && *selfcheck_env && !selfcheck_possible &&
                selfcheck_page < selfcheck_pages) {
                GGML_LOG_WARN("axera qwen4exp: selfcheck needs layered decode without dec_loop40; skipping page %d\n",
                              selfcheck_page);
            } else if (selfcheck_env && *selfcheck_env && chunk != 1 &&
                       selfcheck_page < selfcheck_pages) {
                GGML_LOG_WARN("axera qwen4exp: selfcheck needs one-page serial groups; page %d is in a %d-page group\n",
                              selfcheck_page, chunk);
            }
            selfcheck_page_data selfcheck_pre;
            if (selfcheck_run) {
                if (mkdir(selfcheck_env, 0777) != 0 && errno != EEXIST) {
                    GGML_LOG_WARN("axera qwen4exp: cannot create selfcheck dir %s: %s\n", selfcheck_env,
                                  strerror(errno));
                }
                const size_t page_elems = (size_t) PREFILL_ROWS * branches * hidden;
                const size_t ffn_elems = (size_t) PREFILL_ROWS * hidden;
                const size_t inj_elems = (size_t) PREFILL_ROWS * branches;
                selfcheck_pre.out.assign((size_t) n_layers, std::vector<float>(page_elems, 0.0f));
                selfcheck_pre.mid.assign((size_t) n_layers, std::vector<float>(page_elems, 0.0f));
                selfcheck_pre.mixed_attn.assign((size_t) n_layers,
                                                std::vector<float>(ffn_elems, 0.0f));
                selfcheck_pre.injection_attn.assign((size_t) n_layers,
                                                     std::vector<float>(inj_elems, 0.0f));
                selfcheck_pre.mixed_ffn.assign((size_t) n_layers,
                                               std::vector<float>(ffn_elems, 0.0f));
                selfcheck_pre.injection_ffn.assign((size_t) n_layers,
                                                   std::vector<float>(inj_elems, 0.0f));
                selfcheck_pre.moe_out.assign((size_t) n_layers,
                                             std::vector<float>(page_elems, 0.0f));
                selfcheck_pre.ple.assign(page_elems, 0.0f);
                selfcheck_pre.aux_nf.assign((size_t) n_layers * 4, 0);
                // state_pre still holds the state at the start of this page.
                // Keep that snapshot in the decode buffers while prefill runs;
                // the decode replay below consumes it and restores the page-end
                // state from state_pre afterwards.
                copy_prefill_to_decode(true);
            }
            float * seed = (float *) layered_rt.res[0]->vir;
            const size_t n = (size_t) run.rows * branches * hidden;
            GGML_ASSERT((size_t) chunk_src * branches * hidden + n <= xb.size());
            const ggml_bf16_t * src = xb.data() + (size_t) chunk_src * branches * hidden;
            axera_timer seed_timer("qwen4exp host_seed_residual");
            const size_t seed_row = (size_t) branches * hidden;
            axera_host_pool().run((int64_t) (n / seed_row), [&](int64_t r) {
                const ggml_bf16_t * s = src + (size_t) r * seed_row;
                float * d = seed + (size_t) r * seed_row;
                for (size_t j = 0; j < seed_row; ++j) d[j] = ggml_bf16_to_fp32(s[j]);
            });
            flush_range(layered_rt.res[0], seed, n * sizeof(float));
            if (tier.rows > run.rows) {
                const size_t row_bytes = (size_t) branches * hidden * sizeof(float);
                const size_t off = (size_t) run.rows * row_bytes;
                const size_t bytes = (size_t) (tier.rows - run.rows) * row_bytes;
                uint8_t * p = (uint8_t *) layered_rt.res[0]->vir + off;
                if (off > layered_rt.res[0]->size || bytes > layered_rt.res[0]->size - off) {
                    GGML_ABORT("axera qwen4exp: residual padding exceeds its buffer\n");
                }
                std::memset(p, 0, bytes);
                flush_range(layered_rt.res[0], p, bytes);
            }
            seed_timer.stop();

            // MoE has no cross-row reduction.  Its capacity may exceed this
            // group's valid rows; keep every padding lane finite and neutral.
            zero_rows(layered_plan.residual_mid.c_str(), (size_t) branches * hidden * sizeof(float),
                      run.rows, tier.rows);
            zero_rows("mixed_ffn", (size_t) hidden * sizeof(ggml_bf16_t), run.rows, tier.rows);
            zero_rows("injection_ffn", (size_t) branches * sizeof(ggml_bf16_t), run.rows, tier.rows);
            zero_rows("moe_out", (size_t) hidden * sizeof(ggml_bf16_t), run.rows, tier.rows);

            const char * dump_all_env = std::getenv("GGML_AXERA_Q4E_DUMP_ALL");
            const bool dump_all = dump_all_env && std::atoi(dump_all_env) != 0;
            dump_suffix.clear();
            if (dump_dir && *dump_dir && (dump_all || (dump_first_group && run.first_page == 0))) {
                dump_group = true;
                dump_pages = chunk;
                if (dump_all) {
                    char suffix[32];
                    std::snprintf(suffix, sizeof(suffix), "_c%04lld",
                                  (long long) (c0 + (int64_t) run.first_page * PREFILL_ROWS));
                    dump_suffix = suffix;
                }
            }

            for (int page = 0; page < chunk; ++page) {
                const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                const int64_t page_c0 = chunk_c0 + (int64_t) page * PREFILL_ROWS;
                const int64_t page_src = chunk_src + (int64_t) page * PREFILL_ROWS;
                const int32_t * page_positions = positions + (size_t) (run.first_page + page) * PREFILL_ROWS;
                const int32_t * page_pos4 = mrope
                    ? pos4 + (size_t) (run.first_page + page) * PREFILL_ROWS * 4 : nullptr;
                std::vector<int32_t> padded_positions;
                std::vector<int32_t> padded_pos4;
                if (valid_page < PREFILL_ROWS) {
                    padded_positions.resize(PREFILL_ROWS);
                    std::copy(page_positions, page_positions + valid_page, padded_positions.begin());
                    // Padding rows are never consumed, but they still index the
                    // rotary tables.  Repeat the final real position instead of
                    // walking past the end of a context-ending tail page.
                    const int32_t last = page_positions[valid_page - 1];
                    for (int r = valid_page; r < PREFILL_ROWS; ++r) {
                        padded_positions[(size_t) r] = last;
                    }
                    page_positions = padded_positions.data();
                    if (mrope) {
                        padded_pos4.resize((size_t) PREFILL_ROWS * 4);
                        std::copy(page_pos4, page_pos4 + (size_t) valid_page * 4, padded_pos4.begin());
                        for (int r = valid_page; r < PREFILL_ROWS; ++r) {
                            std::copy(padded_pos4.begin() + (size_t) (valid_page - 1) * 4,
                                      padded_pos4.begin() + (size_t) valid_page * 4,
                                      padded_pos4.begin() + (size_t) r * 4);
                        }
                        page_pos4 = padded_pos4.data();
                    }
                }
                axera_timer fill_timer("qwen4exp host_fill_dynamic page");
                fill_dynamic(true, page_c0, PREFILL_ROWS, page_positions, page_pos4, mrope, true, page_src,
                             nullptr, false, valid_page, page);
                set_map_f32(dyn_pre_pages[(size_t) page], "state_active",
                            qwen4exp_state::state_active(page_c0));
                fill_timer.stop();
            }

            const std::vector<qwen4exp_layers::group_visit> path =
                qwen4exp_layers::layer_first_path(layered_plan, chunk);
            const qwen4exp_layers::call * head_call = nullptr;
            int head_res_in = -1;
            // P3 A/B probes.  Both default off so P1/P2 behaviour is unchanged.
            // MOE_PER_PAGE runs the 256-row MoE kernel once per page (page-slice
            // bindings) inside an otherwise layer-first group, isolating the
            // "multi-page MoE grouping" hypothesis from the mixer ordering.
            // MIXER_FLUSH invalidates the mixer state slices after every
            // gdn/qsa/ple launch, emulating a host round-trip / cache sync.
            const char * moe_pp_env = std::getenv("GGML_AXERA_Q4E_MOE_PER_PAGE");
            const bool moe_per_page = moe_pp_env && std::atoi(moe_pp_env) != 0 &&
                                      man.has("pre_moe_256");
            const char * mixer_flush_env = std::getenv("GGML_AXERA_Q4E_MIXER_FLUSH");
            const bool mixer_flush = mixer_flush_env && std::atoi(mixer_flush_env) != 0;
            for (const qwen4exp_layers::group_visit & v : path) {
                if (v.moe) {
                    set_i32("layer_index", v.layer);
                    double ms = 0.0;
                    if (moe_per_page) {
                        for (int page = 0; page < chunk; ++page) {
                            const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                            if (valid_page < PREFILL_ROWS) {
                                const size_t base = (size_t) page * PREFILL_ROWS;
                                zero_rows("mixed_ffn", (size_t) hidden * sizeof(ggml_bf16_t),
                                          (int64_t) base + valid_page, (int64_t) base + PREFILL_ROWS);
                                zero_rows("injection_ffn", (size_t) branches * sizeof(ggml_bf16_t),
                                          (int64_t) base + valid_page, (int64_t) base + PREFILL_ROWS);
                            }
                            qwen4exp_layers::group_visit pv = v;
                            pv.page = page;
                            ms += run_layered_group_step(layered_plan, layered_rt, pv, 1, valid_page,
                                                         -1, "pre_moe_256");
                        }
                    } else {
                        ms = run_layered_group_step(layered_plan, layered_rt, v, chunk,
                                                    run.rows, run.tier);
                    }
                    if (selfcheck_run && v.layer >= 0) {
                        read_cmm_rows(layered_rt.res[v.res_out], 0, (size_t) run.valid_last,
                                      (size_t) branches * hidden,
                                      selfcheck_pre.out[(size_t) v.layer]);
                    }
                    prof_prefill_kernel_ms += ms;
                    if (group_has_tail) {
                        prof_tail_kernel_ms += ms;
                    } else {
                        prof_full_kernel_ms += ms;
                    }
                    continue;
                }
                const qwen4exp_layers::call & c = *v.step;
                if (c.kernel == qwen4exp_layers::kind::head) {
                    if (!head_call) {
                        head_call = &c;
                        head_res_in = v.res_in;
                    }
                    continue;
                }
                std::map<std::string, axera_cmm> & pd = dyn_pre_pages.at((size_t) v.page);
                if (c.layer >= 0) {
                    set_map_i32(pd, "layer_index", c.layer);
                }
                if (c.kernel == qwen4exp_layers::kind::gdn) {
                    set_map_i32(pd, "gdn_index", c.index);
                } else if (c.kernel == qwen4exp_layers::kind::qsa) {
                    set_map_i32(pd, "qsa_index", c.index);
                }
                const double ms = run_layered_group_step(layered_plan, layered_rt, v, chunk);
                if (dflash_prefill_taps && c.layer >= 20 && c.layer <= 36 && c.layer % 4 == 0 &&
                    (c.kernel == qwen4exp_layers::kind::gdn || c.kernel == qwen4exp_layers::kind::qsa)) {
                    // Same quantity the 8-row verify kernel stores in tap_rows_out:
                    // the gated HC read entering the first layer of blocks 5..9.
                    char tname[32];
                    std::snprintf(tname, sizeof(tname), "layer_inp-%d", c.layer);
                    ggml_tensor * tt = names.find(tname);
                    const int     tap_valid = v.page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                    const int64_t tap_dst   = chunk_src + (int64_t) v.page * PREFILL_ROWS;
                    if (tt && tt->data && tt->type == GGML_TYPE_F32 && tt->ne[0] == hidden &&
                        tt->ne[1] >= tap_dst + tap_valid) {
                        const axera_cmm & mc = layered_rt.scratch.at("mixed_attn");
                        const size_t      nb = (size_t) tap_valid * (size_t) hidden * sizeof(ggml_bf16_t);
                        invalidate_range(mc, mc->vir, nb);
                        const ggml_bf16_t * msrc = (const ggml_bf16_t *) mc->vir;
                        for (int r = 0; r < tap_valid; ++r) {
                            float * d = (float *) ((uint8_t *) tt->data + (size_t) (tap_dst + r) * tt->nb[1]);
                            const ggml_bf16_t * sr = msrc + (size_t) r * hidden;
                            for (int64_t x = 0; x < hidden; ++x) {
                                d[x] = ggml_bf16_to_fp32(sr[x]);
                            }
                        }
                        if (ggml_backend_buffer_is_axera(tt->buffer)) {
                            auto * dctx = (ggml_backend_axera_buffer_context *) tt->buffer->context;
                            dctx->clean_n = 0;
                            dctx->flush((char *) tt->data + (size_t) tap_dst * tt->nb[1],
                                        (size_t) tap_valid * tt->nb[1]);
                        }
                    }
                }
                if (selfcheck_run) {
                    if (c.layer >= 0 && (c.kernel == qwen4exp_layers::kind::gdn ||
                                         c.kernel == qwen4exp_layers::kind::qsa)) {
                        const size_t rows = (size_t) run.valid_last;
                        const size_t layer = (size_t) c.layer;
                        const size_t ffn_elems = (size_t) hidden;
                        read_cmm_rows(layered_rt.scratch.at("res_mid"), 0, (size_t) run.valid_last,
                                      (size_t) branches * hidden,
                                      selfcheck_pre.mid[(size_t) c.layer]);
                        selfcheck_pre.aux_nf[layer * 4 + 0] = read_cmm_bf16_rows(
                            layered_rt.scratch.at("mixed_attn"), 0, rows, ffn_elems,
                            selfcheck_pre.mixed_attn[layer]);
                        selfcheck_pre.aux_nf[layer * 4 + 1] = read_cmm_bf16_rows(
                            layered_rt.scratch.at("injection_attn"), 0, rows, (size_t) branches,
                            selfcheck_pre.injection_attn[layer]);
                        selfcheck_pre.aux_nf[layer * 4 + 2] = read_cmm_bf16_rows(
                            layered_rt.scratch.at("mixed_ffn"), 0, rows, ffn_elems,
                            selfcheck_pre.mixed_ffn[layer]);
                        selfcheck_pre.aux_nf[layer * 4 + 3] = read_cmm_bf16_rows(
                            layered_rt.scratch.at("injection_ffn"), 0, rows, (size_t) branches,
                            selfcheck_pre.injection_ffn[layer]);
                        read_cmm_bf16_rows(
                            layered_rt.scratch.at("moe_out"), 0, rows, (size_t) hidden,
                            selfcheck_pre.moe_out[layer]);
                    } else if (c.kernel == qwen4exp_layers::kind::ple) {
                        read_cmm_rows(layered_rt.res[v.res_out], 0, (size_t) run.valid_last,
                                      (size_t) branches * hidden, selfcheck_pre.ple);
                    }
                }
                prof_prefill_kernel_ms += ms;
                if (mixer_flush) {
                    // Invalidate the state DDR the kernel just wrote so the next
                    // page's launch cannot observe a stale host/CPU view.  This
                    // is a diagnostic-only cache sync probe.
                    const char * names[3] = {nullptr, nullptr, nullptr};
                    if (c.kernel == qwen4exp_layers::kind::gdn) {
                        names[0] = "gdn_state";
                        names[1] = "gdn_conv";
                    } else if (c.kernel == qwen4exp_layers::kind::qsa) {
                        names[0] = "qsa_cache";
                        names[1] = qsa_paged_layout ? "qsa_index_cache" : "qsa_raw";
                        names[2] = qsa_paged_layout ? "qsa_raw_tail" : "qsa_pooled";
                    } else if (c.kernel == qwen4exp_layers::kind::ple) {
                        names[0] = "ple_state";
                    }
                    for (const char * nm : names) {
                        if (!nm) {
                            continue;
                        }
                        const auto it = state_pre.find(nm);
                        if (it != state_pre.end()) {
                            invalidate_range(it->second, it->second->vir, it->second->size);
                        }
                    }
                }
                const bool tail_page = v.page == chunk - 1 && group_has_tail;
                if (tail_page) {
                    prof_tail_kernel_ms += ms;
                } else {
                    prof_full_kernel_ms += ms;
                }
            }

            // The manifest's head_pages value is a minimum schedule, not a
            // caller contract.  A perplexity run asks for logits from every
            // half-window row, including pages before the last one.  Run the
            // 256-row head on exactly the pages that contain requested rows
            // and publish each page before the shared logits buffer is reused.
            if (active_h_nextn && head_res_in >= 0) {
                for (int page = 0; page < chunk; ++page) {
                    const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                    const size_t src_row_off = (size_t) page * (size_t) PREFILL_ROWS;
                    const int64_t dst_row0 = chunk_src + (int64_t) page * PREFILL_ROWS;
                    export_h_nextn_rows(layered_rt.res[head_res_in], src_row_off, dst_row0, valid_page);
                }
            }
            const std::vector<int> head_pages = qwen4exp_layers::logit_pages(
                layered_plan, chunk, chunk_out, run.rows);
            if (!head_pages.empty()) {
                if (!head_call || head_res_in < 0) {
                    GGML_ABORT("axera qwen4exp: layer-first path has no head call\n");
                }
                for (int page : head_pages) {
                    qwen4exp_layers::group_visit hv;
                    hv.step = head_call;
                    hv.page = page;
                    hv.layer = -1;
                    hv.res_in = head_res_in;
                    hv.res_out = 0;
                    const double ms = run_layered_group_step(layered_plan, layered_rt, hv, chunk);
                    prof_prefill_kernel_ms += ms;
                    if (group_has_tail && page == chunk - 1) {
                        prof_tail_kernel_ms += ms;
                    } else {
                        prof_full_kernel_ms += ms;
                    }
                    if (chunk_out && logits) {
                        const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                        std::vector<int> src_rows;
                        std::vector<int> graph_rows;
                        src_rows.reserve(PREFILL_ROWS);
                        graph_rows.reserve(PREFILL_ROWS);
                        for (int r = 0; r < valid_page; ++r) {
                            const int row = page * PREFILL_ROWS + r;
                            if (chunk_out[row] >= 0) {
                                src_rows.push_back(r);
                                graph_rows.push_back(chunk_out[row]);
                            }
                        }
                        {
                            axera_timer pub_timer("qwen4exp host_publish_logits");
                            publish_many(layered_rt.logits, src_rows.data(), graph_rows.data(),
                                         (int) src_rows.size(), logits,
                                         chunk_c0 + (int64_t) page * PREFILL_ROWS);
                        }
                    }
                }
            }
            if (selfcheck_run) {
                const int32_t * sc_pos = positions + (size_t) run.first_page * PREFILL_ROWS;
                const int32_t * sc_pos4 = mrope
                    ? pos4 + (size_t) run.first_page * PREFILL_ROWS * 4 : nullptr;
                run_selfcheck_page(chunk_c0, (int) chunk_src, sc_pos, sc_pos4, mrope,
                                   run.valid_last, selfcheck_pre, selfcheck_env,
                                   selfcheck_page, selfcheck_tokens);
            }
            if (dump_group) {
                dump_group = false;
                dump_first_group = false;
            }
            const double group_wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - group_t0).count();
            if (prof_call) {
                std::fprintf(stderr,
                             "qwen4exp group: first_page=%d pages=%d rows=%d valid_last=%d tier=%s "
                             "group_wall_ms=%.1f kernel_ms=%.1f kernel_out_ms=%.1f\n",
                             run.first_page, run.pages, run.rows, run.valid_last, tier.role.c_str(),
                             group_wall_ms, prof_prefill_kernel_ms - group_kernel_t0,
                             std::max(0.0, group_wall_ms - (prof_prefill_kernel_ms - group_kernel_t0)));
            }
            prof_prefill_wall_ms += group_wall_ms;
        }
        if (prof_call) {
            std::fprintf(stderr, "qwen4exp call done: c0=%lld T=%d wall_ms=%.1f prefill_kernel_ms=%.1f kernel_out_ms=%.1f\n",
                         (long long) c0, T,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prefill_t0).count(),
                         prof_prefill_kernel_ms, std::max(0.0, prof_prefill_wall_ms - prof_prefill_kernel_ms));
        }
        return;
    }

    if (T != PREFILL_ROWS) {
        GGML_ABORT("axera qwen4exp: layered prefill needs %d rows, got %d\n", PREFILL_ROWS, T);
    }
    set_f32("state_active", qwen4exp_state::state_active(c0));

    float * seed = (float *) layered_rt.res[0]->vir;
    const size_t n = (size_t) layered_plan.rows * branches * hidden;
    GGML_ASSERT((size_t) src_row * branches * hidden + n <= xb.size());
    const ggml_bf16_t * src = xb.data() + (size_t) src_row * branches * hidden;
    axera_timer seed_timer("qwen4exp host_seed_residual");
    const size_t seed_row = (size_t) branches * hidden;
    axera_host_pool().run((int64_t) (n / seed_row), [&](int64_t r) {
        const ggml_bf16_t * s = src + (size_t) r * seed_row;
        float * d = seed + (size_t) r * seed_row;
        for (size_t j = 0; j < seed_row; ++j) d[j] = ggml_bf16_to_fp32(s[j]);
    });
    flush_range(layered_rt.res[0], seed, n * sizeof(float));
    seed_timer.stop();

    const std::vector<qwen4exp_layers::visit> path = qwen4exp_layers::execution_path(layered_plan);
    for (const qwen4exp_layers::visit & v : path) {
        const qwen4exp_layers::call & c = *v.step;
        if (c.layer >= 0) {
            set_i32("layer_index", c.layer);
        }
        if (c.kernel == qwen4exp_layers::kind::gdn) {
            set_i32("gdn_index", c.index);
        } else if (c.kernel == qwen4exp_layers::kind::qsa) {
            set_i32("qsa_index", c.index);
        }
        run_layered_call(layered_plan, layered_rt, false, c, v.res_in, v.res_out,
                         "p" + std::to_string(c0 / PAGE));
    }
}

void qwen4exp::run_layered_decode(int64_t c0, int src_row) {
    gdn_pend_flush();
    auto set_i32 = [&](const char * name, int32_t v) {
        auto it = dyn_dec.find(name);
        if (it != dyn_dec.end()) {
            memcpy(it->second->vir, &v, sizeof(v));
            flush_range(it->second, it->second->vir, sizeof(v));
        }
    };
    if (dyn_dec.count("state_active")) {
        const float active = qwen4exp_state::state_active(c0);
        memcpy(dyn_dec.at("state_active")->vir, &active, sizeof(active));
        flush_range(dyn_dec.at("state_active"), dyn_dec.at("state_active")->vir, sizeof(active));
    }
    set_i32("valid_tokens", 1);

    float * seed = (float *) layered_dec_rt.res[0]->vir;
    const size_t n = (size_t) layered_dec_plan.rows * branches * hidden;
    GGML_ASSERT((size_t) src_row * branches * hidden + n <= xb.size());
    const ggml_bf16_t * src = xb.data() + (size_t) src_row * branches * hidden;
    axera_timer seed_timer("qwen4exp host_seed_residual");
    const size_t seed_row = (size_t) branches * hidden;
    axera_host_pool().run((int64_t) (n / seed_row), [&](int64_t r) {
        const ggml_bf16_t * s = src + (size_t) r * seed_row;
        float * d = seed + (size_t) r * seed_row;
        for (size_t j = 0; j < seed_row; ++j) d[j] = ggml_bf16_to_fp32(s[j]);
    });
    flush_range(layered_dec_rt.res[0], seed, n * sizeof(float));
    seed_timer.stop();

    if (man.has("dec_loop40")) {
        if (dec_selfcheck) {
            run_layered_decode_selfcheck(c0);
        } else {
            run_layered_loop40(c0);
        }
        return;
    }

    const std::vector<qwen4exp_layers::visit> path = qwen4exp_layers::execution_path(layered_dec_plan);
    const size_t row_elems = (size_t) branches * hidden;
    for (const qwen4exp_layers::visit & v : path) {
        const qwen4exp_layers::call & c = *v.step;
        if (c.layer >= 0) {
            set_i32("layer_index", c.layer);
        }
        if (c.kernel == qwen4exp_layers::kind::gdn) {
            set_i32("gdn_index", c.index);
        } else if (c.kernel == qwen4exp_layers::kind::qsa) {
            set_i32("qsa_index", c.index);
        }
        run_layered_call(layered_dec_plan, layered_dec_rt, true, c, v.res_in, v.res_out,
                         "p" + std::to_string(c0 / PAGE));
        if (selfcheck_dec_active) {
            if (c.layer >= 0 && (c.kernel == qwen4exp_layers::kind::gdn ||
                                 c.kernel == qwen4exp_layers::kind::qsa)) {
                if ((size_t) c.layer >= selfcheck_dec_out.size()) {
                    GGML_ABORT("axera qwen4exp: selfcheck decode layer %d is outside the plan\n", c.layer);
                }
                read_cmm_rows(layered_dec_rt.res[v.res_out], 0, 1, row_elems,
                              selfcheck_dec_out[(size_t) c.layer], (size_t) selfcheck_dec_row);
                const auto mid = layered_dec_rt.scratch.find("res_mid");
                if (mid != layered_dec_rt.scratch.end()) {
                    read_cmm_rows(mid->second, 0, 1, row_elems,
                                  selfcheck_dec_mid[(size_t) c.layer], (size_t) selfcheck_dec_row);
                }
                const size_t off = (size_t) selfcheck_dec_row;
                read_cmm_bf16_rows(layered_dec_rt.scratch.at("mixed_ffn"), 0, 1,
                                   (size_t) hidden,
                                   selfcheck_dec_mixed_ffn[(size_t) c.layer], off);
                read_cmm_bf16_rows(layered_dec_rt.scratch.at("injection_ffn"), 0, 1,
                                   (size_t) branches,
                                   selfcheck_dec_injection_ffn[(size_t) c.layer], off);
                read_cmm_bf16_rows(layered_dec_rt.scratch.at("moe_out"), 0, 1,
                                   (size_t) hidden,
                                   selfcheck_dec_moe_out[(size_t) c.layer], off);
            } else if (c.kernel == qwen4exp_layers::kind::ple) {
                read_cmm_rows(layered_dec_rt.res[v.res_out], 0, 1, row_elems,
                              selfcheck_dec_ple, (size_t) selfcheck_dec_row);
            }
        }
    }
}

void qwen4exp::run_selfcheck_page(int64_t page_c0, int src_row, const int32_t * positions,
                                  const int32_t * pos4, bool mrope, int rows,
                                  const selfcheck_page_data & pre, const std::string & dir,
                                  int page_index, int token_cap) {
    const int n = token_cap > 0 ? std::min(rows, token_cap) : rows;
    const size_t row_elems = (size_t) branches * hidden;
    const size_t elems = (size_t) n * row_elems;
    selfcheck_dec_out.assign((size_t) n_layers, std::vector<float>(elems, 0.0f));
    selfcheck_dec_mid.assign((size_t) n_layers, std::vector<float>(elems, 0.0f));
    selfcheck_dec_mixed_ffn.assign((size_t) n_layers,
                                   std::vector<float>((size_t) n * hidden, 0.0f));
    selfcheck_dec_injection_ffn.assign((size_t) n_layers,
                                       std::vector<float>((size_t) n * branches, 0.0f));
    selfcheck_dec_moe_out.assign((size_t) n_layers,
                                 std::vector<float>((size_t) n * hidden, 0.0f));
    selfcheck_dec_ple.assign(elems, 0.0f);

    GGML_LOG_INFO("axera qwen4exp: selfcheck page %02d rows %d/%d starts at cell %lld\n",
                  page_index, n, rows, (long long) page_c0);
    std::vector<int32_t> one_pos(1);
    selfcheck_dec_active = true;
    for (int r = 0; r < n; ++r) {
        const int64_t cc = page_c0 + r;
        one_pos[0] = positions ? positions[r] : (int32_t) cc;
        const int32_t * rp4 = pos4 ? pos4 + (size_t) r * 4 : nullptr;
        fill_dynamic(false, cc, 1, one_pos.data(), rp4, mrope, false, src_row + r);
        selfcheck_dec_row = r;
        run_layered_decode(cc, src_row + r);
    }
    selfcheck_dec_active = false;

    char path[1024];
    for (int layer = 0; layer < n_layers; ++layer) {
        const char * kind = layer_qsa[(size_t) layer] ? "QSA" : "GDN";
        const selfcheck_cmp mid = compare_float_rows(pre.mid[(size_t) layer],
                                                     selfcheck_dec_mid[(size_t) layer], elems);
        const selfcheck_cmp out = compare_float_rows(pre.out[(size_t) layer],
                                                     selfcheck_dec_out[(size_t) layer], elems);
        const size_t * nf = pre.aux_nf.data() + (size_t) layer * 4;
        std::fprintf(stderr,
                     "qwen4exp selfcheck page=%02d layer=%02d kind=%s rows=%d "
                     "prefill_aux_nf mixed_attn=%zu injection_attn=%zu mixed_ffn=%zu injection_ffn=%zu "
                     "res_mid pre_nf=%zu dec_nf=%zu cos=%.9f maxabs=%.6g pre_absmax=%.6g dec_absmax=%.6g "
                     "res_out pre_nf=%zu dec_nf=%zu cos=%.9f maxabs=%.6g pre_absmax=%.6g dec_absmax=%.6g\n",
                     page_index, layer, kind, n, nf[0], nf[1], nf[2], nf[3],
                     mid.pre_nf, mid.dec_nf, mid.cos, mid.max_abs, mid.pre_absmax, mid.dec_absmax,
                     out.pre_nf, out.dec_nf, out.cos, out.max_abs, out.pre_absmax, out.dec_absmax);
        const selfcheck_cmp mf = compare_float_rows(
            pre.mixed_ffn[(size_t) layer], selfcheck_dec_mixed_ffn[(size_t) layer],
            (size_t) n * hidden);
        const selfcheck_cmp inj = compare_float_rows(
            pre.injection_ffn[(size_t) layer], selfcheck_dec_injection_ffn[(size_t) layer],
            (size_t) n * branches);
        const selfcheck_cmp mo = compare_float_rows(
            pre.moe_out[(size_t) layer], selfcheck_dec_moe_out[(size_t) layer],
            (size_t) n * hidden);
        std::vector<float> pre_inc(elems), dec_inc(elems);
        for (size_t i = 0; i < elems; ++i) {
            pre_inc[i] = pre.out[(size_t) layer][i] - pre.mid[(size_t) layer][i];
            dec_inc[i] = selfcheck_dec_out[(size_t) layer][i] - selfcheck_dec_mid[(size_t) layer][i];
        }
        const selfcheck_cmp inc = compare_float_rows(pre_inc, dec_inc, elems);
        std::fprintf(stderr,
                     "qwen4exp selfcheck_aux page=%02d layer=%02d kind=%s "
                     "mixed_ffn cos=%.9f maxabs=%.6g "
                     "injection_ffn cos=%.9f maxabs=%.6g "
                     "moe_out cos=%.9f maxabs=%.6g "
                     "moe_inc cos=%.9f maxabs=%.6g\n",
                     page_index, layer, kind,
                     mf.cos, mf.max_abs, inj.cos, inj.max_abs,
                     mo.cos, mo.max_abs, inc.cos, inc.max_abs);

        std::snprintf(path, sizeof(path), "%s/pre_res_mid_layer%02d_page%02d.bin", dir.c_str(),
                      layer, page_index);
        write_float_rows(pre.mid[(size_t) layer], (size_t) n, row_elems, path);
        std::snprintf(path, sizeof(path), "%s/dec_res_mid_layer%02d_page%02d.bin", dir.c_str(),
                      layer, page_index);
        write_float_rows(selfcheck_dec_mid[(size_t) layer], (size_t) n, row_elems, path);
        std::snprintf(path, sizeof(path), "%s/pre_res_out_layer%02d_page%02d.bin", dir.c_str(),
                      layer, page_index);
        write_float_rows(pre.out[(size_t) layer], (size_t) n, row_elems, path);
        std::snprintf(path, sizeof(path), "%s/dec_res_out_layer%02d_page%02d.bin", dir.c_str(),
                      layer, page_index);
        write_float_rows(selfcheck_dec_out[(size_t) layer], (size_t) n, row_elems, path);
        std::snprintf(path, sizeof(path), "%s/pre_mixed_attn_layer%02d_page%02d.f32", dir.c_str(),
                      layer, page_index);
        write_float_rows(pre.mixed_attn[(size_t) layer], (size_t) n, (size_t) hidden, path);
        std::snprintf(path, sizeof(path), "%s/pre_injection_attn_layer%02d_page%02d.f32", dir.c_str(),
                      layer, page_index);
        write_float_rows(pre.injection_attn[(size_t) layer], (size_t) n, (size_t) branches, path);
        std::snprintf(path, sizeof(path), "%s/pre_mixed_ffn_layer%02d_page%02d.f32", dir.c_str(),
                      layer, page_index);
        write_float_rows(pre.mixed_ffn[(size_t) layer], (size_t) n, (size_t) hidden, path);
        std::snprintf(path, sizeof(path), "%s/pre_injection_ffn_layer%02d_page%02d.f32", dir.c_str(),
                      layer, page_index);
        write_float_rows(pre.injection_ffn[(size_t) layer], (size_t) n, (size_t) branches, path);
    }
    const selfcheck_cmp ple = compare_float_rows(pre.ple, selfcheck_dec_ple, elems);
    std::fprintf(stderr,
                 "qwen4exp selfcheck page=%02d layer=PLE kind=PLE rows=%d "
                 "res_out pre_nf=%zu dec_nf=%zu cos=%.9f maxabs=%.6g pre_absmax=%.6g dec_absmax=%.6g\n",
                 page_index, n, ple.pre_nf, ple.dec_nf, ple.cos, ple.max_abs,
                 ple.pre_absmax, ple.dec_absmax);
    std::snprintf(path, sizeof(path), "%s/pre_res_out_ple_page%02d.bin", dir.c_str(), page_index);
    write_float_rows(pre.ple, (size_t) n, row_elems, path);
    std::snprintf(path, sizeof(path), "%s/dec_res_out_ple_page%02d.bin", dir.c_str(), page_index);
    write_float_rows(selfcheck_dec_ple, (size_t) n, row_elems, path);
    std::fflush(stderr);

    // The replay consumed the page-start snapshot in the decode state.  Put
    // the page-end state produced by prefill back so the rest of the batch is
    // byte-for-byte independent of whether selfcheck ran.
    copy_prefill_to_decode(true);
    selfcheck_dec_out.clear();
    selfcheck_dec_mid.clear();
    selfcheck_dec_mixed_ffn.clear();
    selfcheck_dec_injection_ffn.clear();
    selfcheck_dec_moe_out.clear();
    selfcheck_dec_ple.clear();
}

void qwen4exp::run_dec_head_full(int64_t c0) {
    qwen4exp_layers::call head_call;
    head_call.kernel = qwen4exp_layers::kind::head;
    run_layered_call(layered_dec_plan, layered_dec_rt, true, head_call, 1, 0,
                     "p" + std::to_string(c0 / PAGE));
}

bool qwen4exp::run_dec_head_topk() {
    auto & rt = layered_dec_rt;
    if (!rt.scratch.count("partial_scores") || !rt.scratch.count("cand_ids") ||
        !rt.scratch.count("cand_logits") || !rt.scratch.count("head_mixed")) {
        return false;
    }
    auto bind_inputs = [&](const kernel & k, std::vector<AX_ENGINE_IO_BUFFER_T> & in) {
        in.reserve(k.desc->in.size());
        for (const io_desc & d : k.desc->in) {
            if (d.name == "res_in") {
                in.push_back(axera_io(rt.res[1], d.bytes));
            } else if (d.name == "mixed") {
                in.push_back(axera_io(rt.scratch.at("head_mixed"), d.bytes));
            } else if (state_names.count(d.name)) {
                in.push_back(axera_io(state_dec.at(d.name), d.bytes));
            } else if (dynamic_names.count(d.name)) {
                in.push_back(axera_io(dyn_dec.at(d.name), d.bytes));
            } else if (rt.scratch.count(d.name)) {
                in.push_back(axera_io(rt.scratch.at(d.name), d.bytes));
            } else {
                in.push_back(axera_io(weights.at(d.name), d.bytes));
            }
        }
    };

    if (!man.has("dec_head_select")) {
        return false;
    }
    const kernel & sel = man.get("dec_head_select");
    {
        std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
        bind_inputs(sel, in);
        for (const io_desc & d : sel.desc->out) {
            out.push_back(axera_io(rt.scratch.at(d.name), d.bytes));
        }
        axera_timer timer("qwen4exp dec_head_select");
        sel.run(in, out, "qwen4exp dec_head_select");
        timer.stop();
        auto it = rt.scratch.find("partial_scores");
        if (it != rt.scratch.end()) {
            invalidate_range(it->second, it->second->vir, rt.scratch_b.at("partial_scores"));
        }
    }

    const size_t vocab = rt.scratch_b.at("partial_scores") / sizeof(float);
    const int    k = (int) (rt.scratch_b.at("cand_ids") / sizeof(int32_t));
    const float * scores = (const float *) rt.scratch.at("partial_scores")->vir;
    std::vector<std::pair<float, int32_t>> best(vocab);
    for (size_t i = 0; i < vocab; ++i) {
        best[i] = { scores[i], (int32_t) i };
    }
    std::nth_element(best.begin(), best.begin() + k, best.end(),
                     [](const auto & a, const auto & b) { return a.first > b.first; });
    best.resize((size_t) k);
    std::sort(best.begin(), best.end(),
              [](const auto & a, const auto & b) { return a.first > b.first; });
    int32_t * ids = (int32_t *) rt.scratch.at("cand_ids")->vir;
    for (int i = 0; i < k; ++i) {
        ids[i] = best[(size_t) i].second;
    }
    flush_range(rt.scratch.at("cand_ids"), ids, (size_t) k * sizeof(int32_t));

    const kernel & head = man.get("dec_head_topk");
    {
        std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
        bind_inputs(head, in);
        for (const io_desc & d : head.desc->out) {
            out.push_back(axera_io(rt.scratch.at(d.name), d.bytes));
        }
        axera_timer timer("qwen4exp dec_head_topk");
        head.run(in, out, "qwen4exp dec_head_topk");
        timer.stop();
    }

    auto cl_it = rt.scratch.find("cand_logits");
    invalidate_range(cl_it->second, cl_it->second->vir, rt.scratch_b.at("cand_logits"));
    const float * cand = (const float *) cl_it->second->vir;
    float * logits = (float *) rt.logits->vir;
    const size_t total = rt.logits_b / sizeof(float);
    std::fill(logits, logits + total, -INFINITY);
    for (int i = 0; i < k; ++i) {
        logits[ids[i]] = cand[i];
    }
    flush_range(rt.logits, logits, rt.logits_b);
    return true;
}

void qwen4exp::run_layered_loop40_kernel(int64_t c0) {
    gdn_pend_flush();
    if (c0 < 0 || c0 >= context) {
        GGML_ABORT("axera qwen4exp: decode cell %lld outside -c %lld\n",
                   (long long) c0, (long long) context);
    }
    const kernel * loop_ptr = &man.get("dec_loop40");
    if (!dec_loop_tiers.empty()) {
        const qsa_tier * tier = pick_tier(dec_loop_tiers, (int32_t) (c0 + 1));
        if (tier) {
            loop_ptr = &man.get(tier->role);
        }
    }
    const kernel & loop = *loop_ptr;
    auto & rt = layered_dec_rt;
    std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
    in.reserve(loop.desc->in.size());
    for (const io_desc & d : loop.desc->in) {
        if (d.name == "res_in") {
            in.push_back(axera_io(rt.res[0], d.bytes));
        } else if (state_names.count(d.name)) {
            in.push_back(axera_io(state_dec.at(d.name), d.bytes));
        } else if (dynamic_names.count(d.name)) {
            in.push_back(axera_io(dyn_dec.at(d.name), d.bytes));
        } else if (rt.scratch.count(d.name)) {
            in.push_back(axera_io(rt.scratch.at(d.name), d.bytes));
        } else {
            in.push_back(axera_io(weights.at(d.name), d.bytes));
        }
    }
    for (const io_desc & d : loop.desc->out) {
        if (d.name != "res_out") {
            GGML_ABORT("axera qwen4exp: dec_loop40 unexpected output %s\n", d.name.c_str());
        }
        out.push_back(axera_io(rt.res[1], d.bytes));
    }
    axera_timer timer("qwen4exp dec_loop40");
    loop.run(in, out, "qwen4exp dec_loop40");
    timer.stop();
}

void qwen4exp::run_layered_loop40(int64_t c0) {
    run_layered_loop40_kernel(c0);
    const char * topk = std::getenv("GGML_AXERA_Q4E_HEAD_TOPK");
    if (topk && std::atoi(topk) != 0 && man.has("dec_head_topk") && run_dec_head_topk()) {
        return;
    }
    run_dec_head_full(c0);
}

void qwen4exp::run_layered_decode_steps(int64_t c0) {
    auto set_i32 = [&](const char * name, int32_t v) {
        auto it = dyn_dec.find(name);
        if (it != dyn_dec.end()) {
            memcpy(it->second->vir, &v, sizeof(v));
            flush_range(it->second, it->second->vir, sizeof(v));
        }
    };
    const std::vector<qwen4exp_layers::visit> path = qwen4exp_layers::execution_path(layered_dec_plan);
    for (const qwen4exp_layers::visit & v : path) {
        const qwen4exp_layers::call & c = *v.step;
        if (c.layer >= 0) {
            set_i32("layer_index", c.layer);
        }
        if (c.kernel == qwen4exp_layers::kind::gdn) {
            set_i32("gdn_index", c.index);
        } else if (c.kernel == qwen4exp_layers::kind::qsa) {
            set_i32("qsa_index", c.index);
        }
        run_layered_call(layered_dec_plan, layered_dec_rt, true, c, v.res_in, v.res_out,
                         "p" + std::to_string(c0 / PAGE));
    }
}

void qwen4exp::run_layered_decode_selfcheck(int64_t c0) {
    const size_t row_elems = (size_t) branches * hidden;
    auto copy_state = [&](std::map<std::string, axera_cmm> & src,
                          std::map<std::string, axera_cmm> & dst) {
        for (auto & [n, c] : src) {
            const size_t bytes = state_dec_b.at(n);
            invalidate_range(c, c->vir, bytes);
            memcpy(dst.at(n)->vir, c->vir, bytes);
            flush_range(dst.at(n), dst.at(n)->vir, bytes);
        }
    };
    auto restore_state = [&](std::map<std::string, std::vector<uint8_t>> & src) {
        for (auto & [n, c] : state_dec) {
            const size_t bytes = state_dec_b.at(n);
            memcpy(c->vir, src.at(n).data(), bytes);
            flush_range(c, c->vir, bytes);
        }
    };

    copy_state(state_dec, state_sc);

    run_layered_loop40_kernel(c0);
    std::vector<float> loop_res(row_elems), loop_logits((size_t) vocab);
    read_cmm_rows(layered_dec_rt.res[1], 0, 1, row_elems, loop_res);
    run_dec_head_full(c0);
    read_cmm_rows(layered_dec_rt.logits, 0, 1, (size_t) vocab, loop_logits);
    for (auto & [n, c] : state_dec) {
        const size_t bytes = state_dec_b.at(n);
        auto & dst = sc_state_loop[n];
        dst.resize(bytes);
        invalidate_range(c, c->vir, bytes);
        memcpy(dst.data(), c->vir, bytes);
    }

    copy_state(state_sc, state_dec);
    run_layered_decode_steps(c0);
    std::vector<float> old_res(row_elems), old_logits((size_t) vocab);
    read_cmm_rows(layered_dec_rt.res[1], 0, 1, row_elems, old_res);
    run_dec_head_full(c0);
    read_cmm_rows(layered_dec_rt.logits, 0, 1, (size_t) vocab, old_logits);

    const selfcheck_cmp ro = compare_float_rows(loop_res, old_res, row_elems);
    const selfcheck_cmp lg = compare_float_rows(loop_logits, old_logits, (size_t) vocab);
    int arg_loop = 0, arg_old = 0;
    for (int i = 1; i < vocab; ++i) {
        if (loop_logits[(size_t) i] > loop_logits[(size_t) arg_loop]) arg_loop = i;
        if (old_logits[(size_t) i] > old_logits[(size_t) arg_old]) arg_old = i;
    }
    std::fprintf(stderr,
                 "qwen4exp selfcheck dec token=%lld res_out loop_nf=%zu old_nf=%zu "
                 "cos=%.9f maxabs=%.6g loop_absmax=%.6g old_absmax=%.6g "
                 "logits cos=%.9f maxabs=%.6g argmax loop=%d old=%d\n",
                 (long long) c0, ro.pre_nf, ro.dec_nf, ro.cos, ro.max_abs,
                 ro.pre_absmax, ro.dec_absmax, lg.cos, lg.max_abs, arg_loop, arg_old);

    if (c0 < dec_selfcheck_tokens) {
        auto cmp_state = [&](const char * name, int layers, size_t per_row, bool bf16) {
            auto it = state_dec.find(name);
            if (it == state_dec.end()) {
                return;
            }
            const auto & loop = sc_state_loop.at(name);
            std::vector<uint8_t> row(per_row);
            std::vector<float> a, b;
            for (int l = 0; l < layers; ++l) {
                uint8_t * p = (uint8_t *) it->second->vir + (size_t) l * per_row;
                invalidate_range(it->second, p, per_row);
                memcpy(row.data(), p, per_row);
                bytes_to_float_row(row.data(), per_row, bf16, a);
                bytes_to_float_row(loop.data() + (size_t) l * per_row, per_row, bf16, b);
                const selfcheck_cmp cc = compare_float_rows(a, b, a.size());
                std::fprintf(stderr,
                             "qwen4exp selfcheck dec token=%lld %s[%02d] loop_nf=%zu old_nf=%zu "
                             "cos=%.9f maxabs=%.6g loop_absmax=%.6g old_absmax=%.6g\n",
                             (long long) c0, name, l, cc.pre_nf, cc.dec_nf, cc.cos,
                             cc.max_abs, cc.pre_absmax, cc.dec_absmax);
            }
        };
        cmp_state("gdn_state", n_gdn, state_dec_b.at("gdn_state") / (size_t) n_gdn, false);
        cmp_state("gdn_conv", n_gdn, state_dec_b.at("gdn_conv") / (size_t) n_gdn, true);
        if (qsa_paged_layout) {
            cmp_state("qsa_cache", 1, state_dec_b.at("qsa_cache"), true);
            cmp_state("qsa_index_cache", 1, state_dec_b.at("qsa_index_cache"), true);
            cmp_state("qsa_raw_tail", 1, state_dec_b.at("qsa_raw_tail"), true);
        } else {
            cmp_state("qsa_cache", n_qsa, state_dec_b.at("qsa_cache") / (size_t) n_qsa, true);
            cmp_state("qsa_raw", n_qsa, state_dec_b.at("qsa_raw") / (size_t) n_qsa, true);
            cmp_state("qsa_pooled", n_qsa, state_dec_b.at("qsa_pooled") / (size_t) n_qsa, true);
        }
        cmp_state("ple_state", 1, state_dec_b.at("ple_state"), true);
    }

    // Leave the live state holding the production loop40 result.
    restore_state(sc_state_loop);
}

void qwen4exp::run_layered_verify(int64_t c0, int src_row) {
    gdn_pend_flush();
    GGML_ASSERT(layered_ver);
    const int rows = layered_ver_plan.rows;
    auto set_i32 = [&](const char * name, int32_t v) {
        auto it = dyn_ver.find(name);
        if (it != dyn_ver.end()) {
            memcpy(it->second->vir, &v, sizeof(v));
            flush_range(it->second, it->second->vir, sizeof(v));
        }
    };
    if (dyn_ver.count("state_active")) {
        const float active = qwen4exp_state::state_active(c0);
        memcpy(dyn_ver.at("state_active")->vir, &active, sizeof(active));
        flush_range(dyn_ver.at("state_active"), dyn_ver.at("state_active")->vir, sizeof(active));
    }
    set_i32("valid_tokens", rows);

    float * seed = (float *) layered_ver_rt.res[0]->vir;
    const size_t n = (size_t) rows * branches * hidden;
    GGML_ASSERT((size_t) src_row * branches * hidden + n <= xb.size());
    const ggml_bf16_t * src = xb.data() + (size_t) src_row * branches * hidden;
    axera_timer seed_timer("qwen4exp host_seed_residual");
    const size_t seed_row = (size_t) branches * hidden;
    axera_host_pool().run((int64_t) (n / seed_row), [&](int64_t r) {
        const ggml_bf16_t * s = src + (size_t) r * seed_row;
        float * d = seed + (size_t) r * seed_row;
        for (size_t j = 0; j < seed_row; ++j) d[j] = ggml_bf16_to_fp32(s[j]);
    });
    flush_range(layered_ver_rt.res[0], seed, n * sizeof(float));
    seed_timer.stop();

    const std::vector<qwen4exp_layers::visit> path = qwen4exp_layers::execution_path(layered_ver_plan);
    for (const qwen4exp_layers::visit & v : path) {
        const qwen4exp_layers::call & c = *v.step;
        if (c.layer >= 0) {
            set_i32("layer_index", c.layer);
        }
        if (c.kernel == qwen4exp_layers::kind::gdn) {
            set_i32("gdn_index", c.index);
        } else if (c.kernel == qwen4exp_layers::kind::qsa) {
            set_i32("qsa_index", c.index);
        }
        run_layered_call(layered_ver_plan, layered_ver_rt, true, c, v.res_in, v.res_out,
                         "p" + std::to_string(c0 / PAGE));
    }
    ver_c0 = c0;
    ver_rows = rows;
    ver_pending = true;
}

void qwen4exp::export_h_nextn_rows(const axera_cmm & src, size_t src_row_off, int64_t dst_row0, int n_rows) {
    if (!active_h_nextn || !active_h_nextn->data || n_rows <= 0) {
        return;
    }
    axera_timer timer("qwen4exp host_export_h_nextn");
    const size_t row_bytes = (size_t) branches * (size_t) hidden * sizeof(float);
    if (active_h_nextn_map) {
        for (int row_idx = 0; row_idx < n_rows; ++row_idx) {
            const int64_t batch_row = dst_row0 + row_idx;
            if (batch_row < 0 || batch_row >= (int64_t) active_h_nextn_map->size()) {
                continue;
            }
            const int out_row = (*active_h_nextn_map)[(size_t) batch_row];
            if (out_row < 0 || out_row >= active_h_nextn->ne[1]) {
                continue;
            }
            const uint8_t * src_row = (const uint8_t *) src->vir + (src_row_off + (size_t) row_idx) * row_bytes;
            invalidate_range(src, (void *) src_row, row_bytes);
            uint8_t * dst_row = (uint8_t *) active_h_nextn->data + (size_t) out_row * active_h_nextn->nb[1];
            memcpy(dst_row, src_row, row_bytes);
        }
        return;
    }
    const size_t total_bytes = (size_t) n_rows * row_bytes;
    const uint8_t * src_base = (const uint8_t *) src->vir + src_row_off * row_bytes;
    invalidate_range(src, (void *) src_base, total_bytes);
    for (int row_idx = 0; row_idx < n_rows; ++row_idx) {
        uint8_t * dst_row = (uint8_t *) active_h_nextn->data + (size_t) (dst_row0 + row_idx) * active_h_nextn->nb[1];
        memcpy(dst_row, src_base + (size_t) row_idx * row_bytes, row_bytes);
    }
}

void qwen4exp::export_ver4_taps(int rows) {
    export_ver4_taps_at(rows, 0, 0);
}

// Copy ``rows`` per-row tap blocks from the kernel's tap buffer rows
// [src_base, src_base+rows) into graph tap rows [dst_base, dst_base+rows).
// Segmented verify calls this once per segment with dst_base set to the
// segment's first logical row.
void qwen4exp::export_ver4_taps_at(int rows, int src_base, int dst_base) {
    if (!dflash_active || ver4_tap_b == 0 || rows <= 0 || ver4_rows <= 0) {
        return;
    }
    const size_t row_b = (size_t) hidden * sizeof(float);
    const size_t blocks = ver4_tap_b / ((size_t) ver4_rows * row_b);
    static const int32_t tap_layers[5] = { 20, 24, 28, 32, 36 };
    const size_t first_block = 5;
    const size_t last_block  = std::min<size_t>(first_block + 5, blocks);
    if (last_block > first_block) {
        axera_timer ti(df7_prof_gen ? "df7 ver readback: tap invalidate" : nullptr);
        const size_t block_b = (size_t) ver4_rows * row_b;
        invalidate_range(ver4_tap,
                         (uint8_t *) ver4_tap->vir + first_block * block_b,
                         (last_block - first_block) * block_b);
    }
    for (int i = 0; i < 5; ++i) {
        axera_timer tc(df7_prof_gen ? "df7 ver readback: tap copy+flush" : nullptr);
        const size_t block = 5 + (size_t) i;
        if (block >= blocks) {
            break;
        }
        char name[32];
        std::snprintf(name, sizeof(name), "layer_inp-%d", tap_layers[i]);
        ggml_tensor * t = names.find(name);
        if (!t || !t->data || t->type != GGML_TYPE_F32 || t->ne[0] != hidden ||
            t->ne[1] < (int64_t) dst_base + rows) {
            continue;
        }
        for (int r = 0; r < rows; ++r) {
            const uint8_t * src = (const uint8_t *) ver4_tap->vir +
                                  (block * (size_t) ver4_rows + (size_t) (src_base + r)) * row_b;
            uint8_t * dst = (uint8_t *) t->data + (size_t) (dst_base + r) * t->nb[1];
            std::memcpy(dst, src, row_b);
        }
        if (ggml_backend_buffer_is_axera(t->buffer)) {
            auto * dctx = (ggml_backend_axera_buffer_context *) t->buffer->context;
            dctx->clean_n = 0;
            dctx->flush((char *) t->data + (size_t) dst_base * t->nb[1], (size_t) rows * t->nb[1]);
        }
    }
}

// df6 quality diagnostic.  It deliberately uses the released single-row
// decode loop (and its full-logit head) as the reference, not the CPU model:
// the acceptance question is whether the 8-row verify call preserves the
// target model's own greedy decision at each prefix.  Called with the live
// state still holding the committed prefix; the verify call may already have
// mutated the live state, so the private snapshots are taken before verify.
void qwen4exp::dflash_rowdec_compare(int64_t c0, int src_row, int n_valid, const int32_t * positions,
                                    bool snapshot_only) {
    const char * env = std::getenv("GGML_AXERA_DFLASH_ROWDEC");
    if (!env || !*env || std::atoi(env) == 0 || dflash_rowdec_unavailable ||
        !dflash_decode_round) {
        return;
    }
    if (!man.has("dec_loop40") || !man.has("dec_head") || !layered_dec) {
        dflash_rowdec_unavailable = true;
        fprintf(stderr, "DFLASHDBG rowdec unavailable (dec_loop40/dec_head/layered_dec missing)\n");
        return;
    }
    const kernel & loop = man.get("dec_loop40");
    const kernel & head = man.get("dec_head");

    if (!dflash_rowdec_ready) {
        size_t state_total = 0;
        for (const auto & [name, bytes] : state_dec_b) {
            state_total += bytes;
        }
        const char * cap_env = std::getenv("GGML_AXERA_DFLASH_ROWDEC_MAX_MB");
        const long cap_mb = cap_env && *cap_env ? std::atol(cap_env) : 1024;
        if (cap_mb > 0 && state_total > (size_t) cap_mb * 1024u * 1024u) {
            dflash_rowdec_unavailable = true;
            fprintf(stderr,
                    "DFLASHDBG rowdec unavailable (state snapshot %.1f MiB exceeds %ld MiB; "
                    "set GGML_AXERA_DFLASH_ROWDEC_MAX_MB to raise)\n",
                    state_total / 1048576.0, cap_mb);
            return;
        }
        for (const auto & [name, bytes] : state_dec_b) {
            dflash_rowdec_state[name] = axera_cmm_alloc_raw(bytes);
        }
        for (const io_desc & d : loop.desc->in) {
            if (std::string(d.name) == "res_in" || state_names.count(d.name) ||
                dynamic_names.count(d.name) || weights.count(d.name)) {
                continue;
            }
            dflash_rowdec_scratch[d.name] = axera_cmm_alloc_raw(d.bytes);
        }
        dflash_rowdec_res_b = 0;
        for (const io_desc & d : loop.desc->in) {
            if (std::string(d.name) == "res_in") {
                dflash_rowdec_res_b = std::max(dflash_rowdec_res_b, d.bytes);
            }
        }
        if (dflash_rowdec_res_b == 0) {
            GGML_ABORT("axera qwen4exp: df6 rowdec dec_loop40 has no res_in\n");
        }
        dflash_rowdec_res[0] = axera_cmm_alloc_raw(dflash_rowdec_res_b);
        dflash_rowdec_res[1] = axera_cmm_alloc_raw(dflash_rowdec_res_b);
        for (const io_desc & d : head.desc->in) {
            if (std::string(d.name) == "mixed") {
                dflash_rowdec_mixed_b = d.bytes;
            }
        }
        if (dflash_rowdec_mixed_b == 0) {
            GGML_ABORT("axera qwen4exp: df6 rowdec dec_head has no mixed input\n");
        }
        // The live decode head reads its ``mixed`` input from
        // layered_dec_rt.scratch["head_mixed"].  Allocate zeroed rather than
        // raw so a package without that scratch still gets a finite reference,
        // and copy the live scratch on every snapshot below.
        dflash_rowdec_mixed = axera_cmm_alloc(dflash_rowdec_mixed_b);
        dflash_rowdec_logits_b = 0;
        for (const io_desc & d : head.desc->out) {
            if (std::string(d.name) == "logits") {
                dflash_rowdec_logits_b = d.bytes;
            }
        }
        if (dflash_rowdec_logits_b == 0) {
            GGML_ABORT("axera qwen4exp: df6 rowdec dec_head has no logits output\n");
        }
        dflash_rowdec_logits = axera_cmm_alloc_raw(dflash_rowdec_logits_b);
        dflash_rowdec_ready = true;
        size_t sb = 0, xb = 0;
        for (const auto & [n, c] : dflash_rowdec_state) sb += state_dec_b.at(n);
        for (const auto & [n, c] : dflash_rowdec_scratch) xb += loop.desc->in.at((size_t) loop.find_input(n)).bytes;
        GGML_LOG_INFO("axera qwen4exp: df6 rowdec reference ready (state %.1f MiB, scratch %.1f MiB, "
                      "head_mixed %.2f MiB)\n",
                      sb / 1048576.0, xb / 1048576.0, dflash_rowdec_mixed_b / 1048576.0);
    }

    if (snapshot_only) {
        for (const auto & [name, bytes] : state_dec_b) {
            auto src = state_dec.find(name);
            auto dst = dflash_rowdec_state.find(name);
            if (src == state_dec.end() || dst == dflash_rowdec_state.end()) {
                GGML_ABORT("axera qwen4exp: df6 rowdec missing state %s\n", name.c_str());
            }
            invalidate_range(src->second, src->second->vir, bytes);
            std::memcpy(dst->second->vir, src->second->vir, bytes);
            flush_range(dst->second, dst->second->vir, bytes);
        }
        // dec_loop40 carries three per-step intermediates as inout inputs
        // (ple_tmp, gdn_state_sel, gdn_conv_sel).  Production leaves them in
        // layered_dec_rt.scratch; snapshot those too so the single-row replay
        // starts from exactly the live decode state instead of raw CMM.
        for (const auto & [name, dst] : dflash_rowdec_scratch) {
            auto src = layered_dec_rt.scratch.find(name);
            if (src == layered_dec_rt.scratch.end()) {
                continue;
            }
            if (src->second->size < dst->size) {
                GGML_ABORT("axera qwen4exp: df6 rowdec live scratch %s is %zu bytes, need %zu\n",
                           name.c_str(), src->second->size, dst->size);
            }
            invalidate_range(src->second, src->second->vir, dst->size);
            std::memcpy(dst->vir, src->second->vir, dst->size);
            flush_range(dst, dst->vir, dst->size);
        }
        auto live_mixed = layered_dec_rt.scratch.find("head_mixed");
        if (live_mixed != layered_dec_rt.scratch.end()) {
            if (live_mixed->second->size < dflash_rowdec_mixed_b) {
                GGML_ABORT("axera qwen4exp: df6 rowdec live head_mixed is %zu bytes, need %zu\n",
                           live_mixed->second->size, dflash_rowdec_mixed_b);
            }
            invalidate_range(live_mixed->second, live_mixed->second->vir, dflash_rowdec_mixed_b);
            std::memcpy(dflash_rowdec_mixed->vir, live_mixed->second->vir, dflash_rowdec_mixed_b);
            flush_range(dflash_rowdec_mixed, dflash_rowdec_mixed->vir, dflash_rowdec_mixed_b);
        }
        return;
    }

    const size_t vocab_sz = (size_t) vocab;
    const axera_cmm & vlogc = ver4_segmented ? ver4_batch_logits : ver4_logits;
    const axera_cmm & vidc  = ver4_segmented ? ver4_batch_top_ids : ver4_top_ids;
    const size_t vlog_b = ver4_segmented ? ver4_batch_logits_b : ver4_logits_b;
    if (vlog_b < (size_t) n_valid * vocab_sz * sizeof(float)) {
        GGML_ABORT("axera qwen4exp: df6 rowdec verify logits too small\n");
    }
    invalidate_range(vlogc, vlogc->vir, (size_t) n_valid * vocab_sz * sizeof(float));
    if (ver4_head_has_argmax) {
        invalidate_range(vidc, vidc->vir, (size_t) n_valid * sizeof(int32_t));
    }
    const float * vlog = (const float *) vlogc->vir;
    const int32_t * vids = ver4_head_has_argmax ? (const int32_t *) vidc->vir : nullptr;

    auto top2 = [&](const float * row, int & t1, float & m1, int & t2, float & m2) {
        t1 = t2 = -1;
        m1 = m2 = -INFINITY;
        for (size_t i = 0; i < vocab_sz; ++i) {
            const float v = row[i];
            if (v > m1) { m2 = m1; t2 = t1; m1 = v; t1 = (int) i; }
            else if (v > m2) { m2 = v; t2 = (int) i; }
        }
    };

    int match = 0, mismatch = 0, near = 0, near_ref = 0, near_ver = 0, swap = 0, bad = 0;
    const size_t row_elems = (size_t) branches * (size_t) hidden;
    GGML_ASSERT(dflash_rowdec_res_b >= row_elems * sizeof(float));
    for (int r = 0; r < n_valid; ++r) {
        const int32_t pos = positions ? positions[r] : (int32_t) (c0 + r);
        fill_dynamic(false, c0 + r, 1, &pos, nullptr, false, false, src_row + r, &loop, false, 1);
        if (dyn_dec.count("state_active")) {
            const float active = qwen4exp_state::state_active(c0 + r);
            std::memcpy(dyn_dec.at("state_active")->vir, &active, sizeof(active));
            flush_range(dyn_dec.at("state_active"), dyn_dec.at("state_active")->vir, sizeof(active));
        }
        // Single-row decode seeds res_in with the fp32 view of the token
        // embedding row; dec_loop40 does not derive it from dyn_dec["x"].
        GGML_ASSERT((size_t) (src_row + r) * row_elems + row_elems <= xb.size());
        {
            float * seed = (float *) dflash_rowdec_res[0]->vir;
            const ggml_bf16_t * src = xb.data() + (size_t) (src_row + r) * row_elems;
            for (size_t j = 0; j < row_elems; ++j) {
                seed[j] = ggml_bf16_to_fp32(src[j]);
            }
            flush_range(dflash_rowdec_res[0], seed, row_elems * sizeof(float));
        }
        std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
        in.reserve(loop.desc->in.size());
        for (const io_desc & d : loop.desc->in) {
            if (std::string(d.name) == "res_in") {
                in.push_back(axera_io(dflash_rowdec_res[0], d.bytes));
            } else if (state_names.count(d.name)) {
                auto it = dflash_rowdec_state.find(d.name);
                if (it == dflash_rowdec_state.end()) {
                    GGML_ABORT("axera qwen4exp: df6 rowdec state slot %s\n", d.name.c_str());
                }
                in.push_back(axera_io(it->second, d.bytes));
            } else if (dynamic_names.count(d.name)) {
                in.push_back(axera_io(dyn_dec.at(d.name), d.bytes));
            } else if (weights.count(d.name)) {
                in.push_back(axera_io(weights.at(d.name), d.bytes));
            } else {
                auto it = dflash_rowdec_scratch.find(d.name);
                if (it == dflash_rowdec_scratch.end()) {
                    GGML_ABORT("axera qwen4exp: df6 rowdec scratch slot %s\n", d.name.c_str());
                }
                in.push_back(axera_io(it->second, d.bytes));
            }
        }
        for (const io_desc & d : loop.desc->out) {
            if (std::string(d.name) != "res_out") {
                GGML_ABORT("axera qwen4exp: df6 rowdec dec_loop40 unexpected out %s\n", d.name.c_str());
            }
            out.push_back(axera_io(dflash_rowdec_res[1], d.bytes));
        }
        {
            axera_timer t("qwen4exp rowdec_loop");
            loop.run(in, out, "qwen4exp rowdec_loop");
        }

        std::vector<AX_ENGINE_IO_BUFFER_T> hin, hout;
        hin.reserve(head.desc->in.size());
        for (const io_desc & d : head.desc->in) {
            if (std::string(d.name) == "res_in") {
                hin.push_back(axera_io(dflash_rowdec_res[1], d.bytes));
            } else if (std::string(d.name) == "mixed") {
                hin.push_back(axera_io(dflash_rowdec_mixed, d.bytes));
            } else if (state_names.count(d.name)) {
                hin.push_back(axera_io(dflash_rowdec_state.at(d.name), d.bytes));
            } else if (dynamic_names.count(d.name)) {
                hin.push_back(axera_io(dyn_dec.at(d.name), d.bytes));
            } else if (weights.count(d.name)) {
                hin.push_back(axera_io(weights.at(d.name), d.bytes));
            } else {
                auto it = dflash_rowdec_scratch.find(d.name);
                if (it == dflash_rowdec_scratch.end()) {
                    GGML_ABORT("axera qwen4exp: df6 rowdec head scratch %s\n", d.name.c_str());
                }
                hin.push_back(axera_io(it->second, d.bytes));
            }
        }
        for (const io_desc & d : head.desc->out) {
            if (std::string(d.name) != "logits") {
                GGML_ABORT("axera qwen4exp: df6 rowdec dec_head unexpected out %s\n", d.name.c_str());
            }
            hout.push_back(axera_io(dflash_rowdec_logits, d.bytes));
        }
        {
            axera_timer t("qwen4exp rowdec_head");
            head.run(hin, hout, "qwen4exp rowdec_head");
        }
        invalidate_range(dflash_rowdec_logits, dflash_rowdec_logits->vir, vocab_sz * sizeof(float));
        const float * dlog = (const float *) dflash_rowdec_logits->vir;
        const float * vrow = vlog + (size_t) r * vocab_sz;
        int dt1, dt2, vt1, vt2;
        float dm1, dm2, vm1, vm2;
        top2(dlog, dt1, dm1, dt2, dm2);
        top2(vrow, vt1, vm1, vt2, vm2);
        if (vids && vids[r] >= 0 && vids[r] < vocab) {
            vt1 = vids[r];
            vm1 = vrow[vt1];
        }
        if (!std::isfinite(dm1) || !std::isfinite(dm2) || !std::isfinite(vm1) || !std::isfinite(vm2)) {
            ++bad;
        }
        if (dt1 == vt1) {
            ++match;
        } else {
            ++mismatch;
            const bool sw = (dt1 == vt2 || vt1 == dt2);
            const bool nr = dm1 - dm2 < 0.5f;
            const bool nv = vm1 - vm2 < 0.5f;
            const bool nt = nr || nv;
            if (sw) ++swap;
            if (nt) ++near;
            if (nr) ++near_ref;
            if (nv) ++near_ver;
            if (dflash_rowdec_mismatch_print < 64) {
                ++dflash_rowdec_mismatch_print;
                fprintf(stderr,
                        "DFLASHDBG rowdec_mis cell=%lld row=%d ref=%d:%.6f ref2=%d:%.6f refm=%.6f "
                        "ver=%d:%.6f ver2=%d:%.6f verm=%.6f near=%d swap=%d\n",
                        (long long) (c0 + r), r, dt1, dm1, dt2, dm2, dm1 - dm2,
                        vt1, vm1, vt2, vm2, vm1 - vm2, (int) nt, (int) sw);
            }
        }
    }
    fprintf(stderr,
            "DFLASHDBG rowdec c0=%lld rows=%d match=%d mismatch=%d near_ties=%d swap=%d bad=%d "
            "near_ref=%d near_ver=%d\n",
            (long long) c0, n_valid, match, mismatch, near, swap, bad, near_ref, near_ver);
    fflush(stderr);
}

void qwen4exp::init_ver4_loop40(const kernel * loop_override, const kernel * head_override) {
    const kernel & loop = loop_override ? *loop_override : man.get("ver_loop40");
    const kernel & head = head_override ? *head_override : man.get("ver_head");
    if (!state_dec_b.count("gdn_state") || !state_dec_b.count("gdn_conv") || !state_dec_b.count("ple_state")) {
        GGML_ABORT("axera qwen4exp: ver_loop40 missing live GDN/conv/PLE state\n");
    }
    gdn_state_layer_b = state_dec_b.at("gdn_state") / (size_t) n_gdn;
    gdn_conv_layer_b  = state_dec_b.at("gdn_conv") / (size_t) n_gdn;
    ple_state_b       = state_dec_b.at("ple_state");
    ver_ple_state_b   = ple_state_b;

    for (const io_desc & d : loop.desc->in) {
        if (d.name == "res_in") {
            const size_t row_b = (size_t) branches * (size_t) hidden * sizeof(float);
            GGML_ASSERT(d.bytes > 0 && d.bytes % row_b == 0);
            ver4_rows = (int) (d.bytes / row_b);
            GGML_ASSERT(ver4_rows >= 2 && ver4_rows <= 8);
        }
    }
    ver4_gdn_state_b = state_dec_b.at("gdn_state");
    ver4_gdn_conv_b  = state_dec_b.at("gdn_conv");
    const size_t gdn_state_full_b = ver4_gdn_state_b;
    const size_t gdn_conv_full_b  = ver4_gdn_conv_b;

    // Logical batch width for a DFlash step.  An 8-row verify kernel needs a
    // single call; a smaller board-correct kernel (e.g. the 3-row verify3_tap)
    // is run repeatedly with GGML_AXERA_DFLASH_VERIFY_ROWS asking for the wider
    // batch.  The recurrent state is chained between calls so the logical
    // batch still behaves like one causal forward.
    ver4_batch_rows = ver4_rows;
    ver4_segmented  = false;
    if (dflash_active && dflash_verify_rows_req > 0) {
        ver4_batch_rows = std::min(std::max(dflash_verify_rows_req, ver4_rows), 8);
        ver4_segmented  = ver4_batch_rows > ver4_rows;
    }
    GGML_ASSERT(ver4_batch_rows >= ver4_rows && ver4_batch_rows <= 8);
    // df6: the DFlash2 closed loop is validated with one 8-row verify call.
    // A 3-row kernel + segment chaining remains available for compatibility,
    // but a package that declares itself single-call must never silently fall
    // back to 3+3+2 (the very path that pays the inter-segment state copies).
    if (dflash_active) {
        const char * single_env = std::getenv("GGML_AXERA_DFLASH_REQUIRE_SINGLE");
        const bool require_single = single_env && *single_env && std::atoi(single_env) != 0;
        if (require_single && ver4_segmented) {
            GGML_ABORT("axera qwen4exp: GGML_AXERA_DFLASH_REQUIRE_SINGLE=1 but the loaded "
                       "verify kernel has %d rows and the requested batch is %d; stage the "
                       "single-call 8-row verify8 loop/head package\n",
                       ver4_rows, ver4_batch_rows);
        }
    }
    const int row_banks = std::min<int>(ver4_batch_rows + (ver4_segmented ? ver4_rows : 0), 16);
    for (int row_idx = 0; row_idx < row_banks; ++row_idx) {
        ver4_gdn_state_rows[row_idx] = axera_cmm_alloc(gdn_state_full_b);
        ver4_gdn_conv_rows[row_idx]  = axera_cmm_alloc(gdn_conv_full_b);
    }
    if (ver4_segmented && state_dec_b.count("qsa_raw_tail")) {
        ver4_qsa_tail_chain_b = state_dec_b.at("qsa_raw_tail");
        ver4_qsa_tail_chain   = axera_cmm_alloc(ver4_qsa_tail_chain_b);
    }

    auto record_io = [&](const kernel & k) {
        for (const io_desc & d : k.desc->in) {
            if (d.name == "res_in") {
                ver4_res_b = std::max(ver4_res_b, d.bytes);
            } else if (layered_io_names.count(d.name)) {
                ver4_scratch_b[d.name] = std::max(ver4_scratch_b[d.name], d.bytes);
            } else if (ver4_row_state_names.count(d.name)) {
                const bool is_conv = d.name.rfind("gdn_conv_row", 0) == 0;
                const size_t expected = is_conv ? gdn_conv_full_b : gdn_state_full_b;
                if (d.bytes != expected) {
                    GGML_ABORT("axera qwen4exp: ver_loop40 %s wants %zu bytes, live state is %zu\n",
                               d.name.c_str(), d.bytes, expected);
                }
            }
        }
        for (const io_desc & d : k.desc->out) {
            if (d.name == "res_out") {
                ver4_res_b = std::max(ver4_res_b, d.bytes);
            } else if (d.name == "logits") {
                ver4_logits_b = std::max(ver4_logits_b, d.bytes);
            } else if (d.name == "top_ids") {
                ver4_top_ids_b = std::max(ver4_top_ids_b, d.bytes);
            } else if (d.name == "top_vals") {
                ver4_top_vals_b = std::max(ver4_top_vals_b, d.bytes);
            } else if (d.name == "tap_rows_out") {
                ver4_tap_b = std::max(ver4_tap_b, d.bytes);
            }
        }
    };
    record_io(loop);
    record_io(head);
    ver4_ple_row_b = 0;
    ver4_tail_row_b = 0;
    if (ver4_scratch_b.count("ple_state_rows_out")) {
        ver4_ple_row_b = std::max(ver4_ple_row_b,
                                  ver4_scratch_b.at("ple_state_rows_out") / (size_t) ver4_rows);
        if (ple_state_b > 0) {
            ver4_ple_row_b = std::max(ver4_ple_row_b, ple_state_b);
        }
    }
    if (ver4_scratch_b.count("qsa_tail_rows_out")) {
        ver4_tail_row_b = ver4_scratch_b.at("qsa_tail_rows_out") / (size_t) ver4_rows;
    }
    if (ver4_segmented) {
        const size_t rows_buf = (size_t) ver4_batch_rows + (size_t) ver4_rows;
        if (ver4_ple_row_b > 0) {
            ver4_scratch_b["ple_state_rows_out"] = ver4_ple_row_b * rows_buf;
        }
        if (ver4_tail_row_b > 0) {
            ver4_scratch_b["qsa_tail_rows_out"] = ver4_tail_row_b * rows_buf;
        }
    }
    const size_t ver4_res_expect = (size_t) ver4_rows * (size_t) branches * (size_t) hidden * sizeof(float);
    const size_t ver4_logits_expect = (size_t) ver4_rows * (size_t) vocab * sizeof(float);
    if (ver4_res_b != ver4_res_expect || ver4_logits_b != ver4_logits_expect) {
        GGML_ABORT("axera qwen4exp: ver_loop40 IO disagrees with the model config "
                   "(rows=%d branches=%d hidden=%d vocab=%d res=%zu expect=%zu logits=%zu expect=%zu)\n",
                   ver4_rows, branches, hidden, vocab, ver4_res_b, ver4_res_expect,
                   ver4_logits_b, ver4_logits_expect);
    }
    ver4_res[0] = axera_cmm_alloc_raw(ver4_res_b);
    ver4_res[1] = axera_cmm_alloc_raw(ver4_res_b);
    if (ver4_tap_b > 0) {
        ver4_tap = axera_cmm_alloc_raw(ver4_tap_b);
    }
    ver4_logits = axera_cmm_alloc_raw(ver4_logits_b);
    ver4_head_has_argmax = (ver4_top_ids_b == (size_t) ver4_rows * sizeof(int32_t) &&
                            ver4_top_vals_b == (size_t) ver4_rows * sizeof(float));
    if (ver4_head_has_argmax) {
        ver4_top_ids  = axera_cmm_alloc_raw(ver4_top_ids_b);
        ver4_top_vals = axera_cmm_alloc_raw(ver4_top_vals_b);
    }
    if (ver4_segmented) {
        ver4_batch_logits_b = (size_t) ver4_batch_rows * (size_t) vocab * sizeof(float);
        ver4_batch_logits   = axera_cmm_alloc_raw(ver4_batch_logits_b);
        if (ver4_head_has_argmax) {
            ver4_batch_top_ids_b  = (size_t) ver4_batch_rows * sizeof(int32_t);
            ver4_batch_top_vals_b = (size_t) ver4_batch_rows * sizeof(float);
            ver4_batch_top_ids    = axera_cmm_alloc_raw(ver4_batch_top_ids_b);
            ver4_batch_top_vals   = axera_cmm_alloc_raw(ver4_batch_top_vals_b);
        }
    }
    size_t scratch_total = 0;
    for (const auto & [name, bytes] : ver4_scratch_b) {
        ver4_scratch[name] = axera_cmm_alloc(bytes);
        scratch_total += bytes;
    }
    ver4_loop_k = &loop;
    ver4_head_k = &head;
    ver4_loop_in.clear();
    ver4_loop_out.clear();
    ver4_loop_in.reserve(loop.desc->in.size());
    for (size_t idx = 0; idx < loop.desc->in.size(); ++idx) {
        const io_desc & d = loop.desc->in[idx];
        if (d.name == "res_in") {
            ver4_loop_in.push_back(axera_io(ver4_res[0], d.bytes));
        } else if (ver4_row_state_names.count(d.name)) {
            const int row_slot = d.name.back() - '0';
            GGML_ASSERT(row_slot >= 0 && row_slot < ver4_rows);
            const bool is_conv = d.name.rfind("gdn_conv_row", 0) == 0;
            if (is_conv) {
                ver4_slot_gdn_conv_row[row_slot] = (int) idx;
            } else {
                ver4_slot_gdn_state_row[row_slot] = (int) idx;
            }
            ver4_loop_in.push_back(axera_io(is_conv ? ver4_gdn_conv_rows[row_slot] : ver4_gdn_state_rows[row_slot], d.bytes));
        } else if (state_names.count(d.name)) {
            if (d.name == "gdn_state") {
                ver4_slot_gdn_state = (int) idx;
            } else if (d.name == "gdn_conv") {
                ver4_slot_gdn_conv = (int) idx;
            } else if (d.name == "qsa_raw_tail") {
                ver4_slot_qsa_raw_tail = (int) idx;
            }
            ver4_loop_in.push_back(axera_io(state_dec.at(d.name), d.bytes));
        } else if (dynamic_names.count(d.name)) {
            ver4_loop_in.push_back(axera_io(dyn_ver.at(d.name), d.bytes));
        } else if (ver4_scratch.count(d.name)) {
            if (d.name == "ple_state_rows_out") {
                ver4_slot_ple_rows_out = (int) idx;
            } else if (d.name == "qsa_tail_rows_out") {
                ver4_slot_tail_rows_out = (int) idx;
            }
            ver4_loop_in.push_back(axera_io(ver4_scratch.at(d.name), d.bytes));
        } else {
            ver4_loop_in.push_back(axera_io(weights.at(d.name), d.bytes));
        }
    }
    for (const io_desc & d : loop.desc->out) {
        if (d.name == "res_out") {
            ver4_loop_out.push_back(axera_io(ver4_res[1], d.bytes));
        } else if (d.name == "tap_rows_out" && ver4_tap_b > 0) {
            ver4_loop_out.push_back(axera_io(ver4_tap, d.bytes));
        } else {
            GGML_ABORT("axera qwen4exp: ver_loop40 unexpected output %s\n", d.name.c_str());
        }
    }
    ver4_head_in.clear();
    ver4_head_out.clear();
    ver4_head_in.reserve(head.desc->in.size());
    for (const io_desc & d : head.desc->in) {
        if (d.name == "res_in") {
            ver4_head_in.push_back(axera_io(ver4_res[1], d.bytes));
        } else if (ver4_scratch.count(d.name)) {
            ver4_head_in.push_back(axera_io(ver4_scratch.at(d.name), d.bytes));
        } else {
            ver4_head_in.push_back(axera_io(weights.at(d.name), d.bytes));
        }
    }
    for (const io_desc & d : head.desc->out) {
        if (d.name == "logits") {
            ver4_head_out.push_back(axera_io(ver4_logits, d.bytes));
        } else if (d.name == "top_ids" && ver4_head_has_argmax) {
            ver4_head_out.push_back(axera_io(ver4_top_ids, d.bytes));
        } else if (d.name == "top_vals" && ver4_head_has_argmax) {
            ver4_head_out.push_back(axera_io(ver4_top_vals, d.bytes));
        } else {
            GGML_ABORT("axera qwen4exp: ver_head unexpected output %s\n", d.name.c_str());
        }
    }
    const double snap_mib = (double) row_banks * (double) (gdn_state_full_b + gdn_conv_full_b) / 1048576.0;
    GGML_LOG_INFO("axera qwen4exp: fused ver_loop40 ready (rows=%d, batch_rows=%d, "
                  "mode=%s, row_banks=%.1f MiB, scratch=%.2f MiB)\n",
                  ver4_rows, ver4_batch_rows, ver4_segmented ? "segmented" : "single-call",
                  snap_mib, scratch_total / 1048576.0);
}

void qwen4exp::load_mtp_weights() {
    const std::string ipath = asset_path(man, "qwen4exp-mtp-banks.json");
    std::ifstream f(ipath);
    if (!f.good()) {
        GGML_ABORT("axera qwen4exp: cannot read %s\n", ipath.c_str());
    }
    nlohmann::json j;
    f >> j;
    const std::string default_file = j.at("file").get<std::string>();
    const std::string bpath = asset_path(man, default_file.c_str());
    const int fd = open(bpath.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        GGML_ABORT("axera qwen4exp: cannot open MTP bank file %s: %s\n", bpath.c_str(), strerror(errno));
    }
    size_t total = 0;
    for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
        const std::string name = it.key();
        const uint64_t off = it.value().at("off").get<uint64_t>();
        const size_t bytes = it.value().at("bytes").get<size_t>();
        mtp_weight_bytes[name] = bytes;
        axera_cmm buf = axera_cmm_alloc_raw(bytes);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t got = pread(fd, (uint8_t *) buf->vir + done, bytes - done, (off_t) (off + done));
            if (got <= 0) {
                close(fd);
                GGML_ABORT("axera qwen4exp: pread %s failed at %zu/%zu\n", name.c_str(), done, bytes);
            }
            done += (size_t) got;
        }
        flush_range(buf, buf->vir, bytes);
        mtp_weights[name] = std::move(buf);
        total += bytes;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
    GGML_LOG_INFO("axera qwen4exp: loaded %zu MTP weight banks, %.2f MiB (%s)\n",
                  mtp_weights.size(), total / 1048576.0, default_file.c_str());
}

void qwen4exp::init_mtp() {
    load_mtp_weights();
    const kernel & blk = man.get("mtp_block");
    const kernel & hd  = man.get("mtp_head");
    for (const io_desc & d : blk.desc->in) {
        if (d.name == "h_in") {
            mtp_h_b = d.bytes;
        } else if (d.name == "e_in") {
            mtp_e_b = d.bytes;
        } else if (d.name == "qsa_cache" || d.name == "qsa_pooled" || d.name == "qsa_raw") {
            mtp_state_b[d.name] = d.bytes;
        } else if (dynamic_names.count(d.name)) {
            mtp_dyn_b[d.name] = d.bytes;
        } else if (!mtp_weights.count(d.name) || mtp_weight_bytes.at(d.name) != d.bytes) {
            GGML_ABORT("axera qwen4exp: mtp_block input %s (%zu B) missing or mismatched in MTP banks\n",
                       d.name.c_str(), d.bytes);
        }
    }
    for (const io_desc & d : blk.desc->out) {
        if (d.name == "h_nextn") {
            GGML_ASSERT(d.bytes == mtp_h_b);
        }
    }
    for (const io_desc & d : hd.desc->in) {
        if (d.name == "res_in") {
            GGML_ASSERT(d.bytes == mtp_h_b);
        } else if (d.name == "mixed") {
            mtp_head_mixed_b = d.bytes;
        } else if (!mtp_weights.count(d.name) || mtp_weight_bytes.at(d.name) != d.bytes) {
            GGML_ABORT("axera qwen4exp: mtp_head input %s (%zu B) missing or mismatched in MTP banks\n",
                       d.name.c_str(), d.bytes);
        }
    }
    for (const io_desc & d : hd.desc->out) {
        if (d.name == "logits") {
            mtp_logits_b = d.bytes;
        } else if (d.name == "top_ids") {
            mtp_top_ids_b = d.bytes;
        } else if (d.name == "top_vals") {
            mtp_top_vals_b = d.bytes;
        }
    }
    GGML_ASSERT(mtp_h_b == (size_t) branches * (size_t) hidden * sizeof(float));
    GGML_ASSERT(mtp_e_b == (size_t) hidden * sizeof(ggml_bf16_t));
    GGML_ASSERT(mtp_logits_b == (size_t) vocab * sizeof(float));
    mtp_h[0]       = axera_cmm_alloc_raw(mtp_h_b);
    mtp_h[1]       = axera_cmm_alloc_raw(mtp_h_b);
    mtp_e_in       = axera_cmm_alloc_raw(mtp_e_b);
    mtp_head_mixed = axera_cmm_alloc(mtp_head_mixed_b);
    mtp_logits     = axera_cmm_alloc_raw(mtp_logits_b);
    mtp_head_has_argmax = (mtp_top_ids_b == sizeof(int32_t) && mtp_top_vals_b == sizeof(float));
    if (mtp_head_has_argmax) {
        mtp_top_ids  = axera_cmm_alloc_raw(mtp_top_ids_b);
        mtp_top_vals = axera_cmm_alloc_raw(mtp_top_vals_b);
    }
    size_t st_total = 0;
    for (const auto & [name, bytes] : mtp_state_b) {
        mtp_state[name] = axera_cmm_alloc(bytes);
        st_total += bytes;
    }
    for (const auto & [name, bytes] : mtp_dyn_b) {
        mtp_dyn[name] = axera_cmm_alloc_raw(bytes);
    }
    if (mtp_dyn.count("pages")) {
        const int n_pages = (int) (mtp_dyn_b.at("pages") / sizeof(int32_t));
        mtp_max_cells = (int64_t) n_pages * PAGE;
        int32_t * page_ptr = (int32_t *) mtp_dyn.at("pages")->vir;
        for (int page_idx = 0; page_idx < n_pages; ++page_idx) {
            page_ptr[page_idx] = page_idx;
        }
        flush_range(mtp_dyn.at("pages"), page_ptr, (size_t) n_pages * sizeof(int32_t));
    }
    if (man.has("mtp_step")) {
        const kernel & stp = man.get("mtp_step");
        bool ok_step = true;
        bool seen_ids = false, seen_vals = false, seen_h = false;
        for (const io_desc & d : stp.desc->in) {
            if (d.name == "h_in") {
                ok_step &= (d.bytes == mtp_h_b);
            } else if (d.name == "e_in") {
                ok_step &= (d.bytes == mtp_e_b);
            } else if (mtp_state_b.count(d.name)) {
                ok_step &= (mtp_state_b.at(d.name) == d.bytes);
            } else if (mtp_dyn_b.count(d.name)) {
                ok_step &= (mtp_dyn_b.at(d.name) == d.bytes);
            } else if (mtp_weights.count(d.name)) {
                ok_step &= (mtp_weight_bytes.at(d.name) == d.bytes);
            } else {
                GGML_ABORT("axera qwen4exp: mtp_step input %s (%zu B) missing in MTP banks\n",
                           d.name.c_str(), d.bytes);
            }
        }
        for (const io_desc & d : stp.desc->out) {
            if (d.name == "h_nextn") {
                seen_h = (d.bytes == mtp_h_b);
            } else if (d.name == "top_ids") {
                seen_ids = (d.bytes == sizeof(int32_t));
            } else if (d.name == "top_vals") {
                seen_vals = (d.bytes == sizeof(float));
            } else {
                GGML_ABORT("axera qwen4exp: mtp_step unexpected output %s\n", d.name.c_str());
            }
        }
        GGML_ASSERT(ok_step && seen_h && seen_ids && seen_vals);
        if (!mtp_top_ids) {
            mtp_top_ids_b = sizeof(int32_t);
            mtp_top_ids   = axera_cmm_alloc_raw(mtp_top_ids_b);
        }
        if (!mtp_top_vals) {
            mtp_top_vals_b = sizeof(float);
            mtp_top_vals   = axera_cmm_alloc_raw(mtp_top_vals_b);
        }
        has_mtp_step = true;
        for (int slot = 0; slot < 2; ++slot) {
            mtp_step_in[slot].clear();
            mtp_step_in[slot].reserve(stp.desc->in.size());
            for (const io_desc & d : stp.desc->in) {
                if (d.name == "h_in") {
                    mtp_step_in[slot].push_back(axera_io(mtp_h[slot], d.bytes));
                } else if (d.name == "e_in") {
                    mtp_step_in[slot].push_back(axera_io(mtp_e_in, d.bytes));
                } else if (mtp_state.count(d.name)) {
                    mtp_step_in[slot].push_back(axera_io(mtp_state.at(d.name), d.bytes));
                } else if (mtp_dyn.count(d.name)) {
                    mtp_step_in[slot].push_back(axera_io(mtp_dyn.at(d.name), d.bytes));
                } else {
                    mtp_step_in[slot].push_back(axera_io(mtp_weights.at(d.name), d.bytes));
                }
            }
            mtp_step_out[slot].clear();
            mtp_step_out[slot].reserve(stp.desc->out.size());
            for (const io_desc & d : stp.desc->out) {
                if (d.name == "h_nextn") {
                    mtp_step_out[slot].push_back(axera_io(mtp_h[slot ^ 1], d.bytes));
                } else if (d.name == "top_ids") {
                    mtp_step_out[slot].push_back(axera_io(mtp_top_ids, d.bytes));
                } else if (d.name == "top_vals") {
                    mtp_step_out[slot].push_back(axera_io(mtp_top_vals, d.bytes));
                }
            }
        }
    }
    auto get_dyn = [&](const char * nm) -> const axera_cmm * {
        auto it = mtp_dyn.find(nm);
        return it != mtp_dyn.end() ? &it->second : nullptr;
    };
    mtp_d_positions      = get_dyn("positions");
    mtp_d_prefix         = get_dyn("prefix");
    mtp_d_kv_length      = get_dyn("kv_length");
    mtp_d_query_count    = get_dyn("query_count");
    mtp_d_cache_location = get_dyn("cache_location");
    mtp_d_cos_block_base = get_dyn("cos_block_base");
    mtp_d_q_cos          = get_dyn("q_cos");
    mtp_d_q_sin          = get_dyn("q_sin");
    mtp_d_index_cos      = get_dyn("index_cos");
    mtp_d_index_sin      = get_dyn("index_sin");
    mtp_d_q_cos_b        = mtp_dyn_b.count("q_cos") ? mtp_dyn_b.at("q_cos") : 0;
    mtp_d_q_sin_b        = mtp_dyn_b.count("q_sin") ? mtp_dyn_b.at("q_sin") : 0;
    mtp_d_index_cos_b    = mtp_dyn_b.count("index_cos") ? mtp_dyn_b.at("index_cos") : 0;
    mtp_d_index_sin_b    = mtp_dyn_b.count("index_sin") ? mtp_dyn_b.at("index_sin") : 0;

    {
        const kernel & blk = man.get("mtp_block");
        const kernel & hd  = man.get("mtp_head");
        for (int slot = 0; slot < 2; ++slot) {
            mtp_blk_in[slot].clear();
            mtp_blk_in[slot].reserve(blk.desc->in.size());
            for (const io_desc & d : blk.desc->in) {
                if (d.name == "h_in") {
                    mtp_blk_in[slot].push_back(axera_io(mtp_h[slot], d.bytes));
                } else if (d.name == "e_in") {
                    mtp_blk_in[slot].push_back(axera_io(mtp_e_in, d.bytes));
                } else if (mtp_state.count(d.name)) {
                    mtp_blk_in[slot].push_back(axera_io(mtp_state.at(d.name), d.bytes));
                } else if (mtp_dyn.count(d.name)) {
                    mtp_blk_in[slot].push_back(axera_io(mtp_dyn.at(d.name), d.bytes));
                } else {
                    mtp_blk_in[slot].push_back(axera_io(mtp_weights.at(d.name), d.bytes));
                }
            }
            mtp_blk_out[slot].clear();
            for (const io_desc & d : blk.desc->out) {
                mtp_blk_out[slot].push_back(axera_io(mtp_h[slot ^ 1], d.bytes));
            }
            mtp_hd_in[slot].clear();
            mtp_hd_in[slot].reserve(hd.desc->in.size());
            for (const io_desc & d : hd.desc->in) {
                if (d.name == "res_in") {
                    mtp_hd_in[slot].push_back(axera_io(mtp_h[slot], d.bytes));
                } else if (d.name == "mixed") {
                    mtp_hd_in[slot].push_back(axera_io(mtp_head_mixed, d.bytes));
                } else {
                    mtp_hd_in[slot].push_back(axera_io(mtp_weights.at(d.name), d.bytes));
                }
            }
        }
        mtp_hd_out.clear();
        for (const io_desc & d : hd.desc->out) {
            if (d.name == "top_ids") {
                mtp_hd_out.push_back(axera_io(mtp_top_ids, d.bytes));
            } else if (d.name == "top_vals") {
                mtp_hd_out.push_back(axera_io(mtp_top_vals, d.bytes));
            } else {
                mtp_hd_out.push_back(axera_io(mtp_logits, d.bytes));
            }
        }
    }
    GGML_LOG_INFO("axera qwen4exp: MTP draft ready (private QSA state %.2f MiB, fused_step=%d)\n",
                  st_total / 1048576.0, has_mtp_step ? 1 : 0);
}

static bool dflash_file_exists(const std::string & path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string qwen4exp::dflash_resolve_dir() const {
    const char * d = std::getenv("GGML_AXERA_DFLASH_DIR");
    std::string dir = d ? d : "";
    if (dir.empty()) {
        const char * kd = std::getenv("GGML_AXERA_KERNEL_DIR");
        if (!kd || !*kd) {
            return "";
        }
        std::string base(kd);
        while (base.size() > 1 && base.back() == '/') {
            base.pop_back();
        }
        const size_t slash = base.find_last_of('/');
        const std::string parent = slash == std::string::npos ? std::string(".") : base.substr(0, slash);
        dir = parent + "/kernels_dflash";
    }
    while (dir.size() > 1 && dir.back() == '/') {
        dir.pop_back();
    }
    return dir;
}

bool qwen4exp::dflash_package_present() const {
    const std::string dir = dflash_resolve_dir();
    if (dir.empty() || !dflash_file_exists(dir + "/manifest.json") ||
        !dflash_file_exists(dir + "/dflash_query.axmodel") ||
        !dflash_file_exists(dir + "/dflash_ctx_project.axmodel") ||
        !dflash_file_exists(dir + "/dflash_head7_256k.axmodel")) {
        return false;
    }
    std::string vloop = "verify8_loop40_256k.axmodel";
    std::string vhead = "verify8_head_argmax.axmodel";
    {
        std::ifstream f(dir + "/manifest.json");
        if (f.good()) {
            try {
                nlohmann::json j;
                f >> j;
                auto pick = [&](const char * role, std::string & out) {
                    if (j.contains("kernels") && j["kernels"].contains(role) &&
                        j["kernels"][role].contains("file")) {
                        out = j["kernels"][role]["file"].get<std::string>();
                    } else if (j.contains(role) && j[role].is_string()) {
                        out = j[role].get<std::string>();
                    }
                };
                pick("verify_loop", vloop);
                pick("verify_head", vhead);
            } catch (...) {
            }
        }
    }
    return dflash_file_exists(dir + "/" + vloop) && dflash_file_exists(dir + "/" + vhead);
}

bool qwen4exp::dflash_direct_available_cb() const {
    if (tok_data == nullptr || tok_row_bytes <= 0) {
        return false;
    }
    const char * e = std::getenv("GGML_AXERA_DFLASH");
    if (e && *e && std::atoi(e) == 0) {
        return false;
    }
    return dflash_package_present();
}

void qwen4exp::init_dflash() {
    if (dflash_ready) {
        return;
    }

    dflash_dir = dflash_resolve_dir();
    if (dflash_dir.empty()) {
        GGML_ABORT("axera qwen4exp: --spec-type draft-dflash needs GGML_AXERA_KERNEL_DIR "
                   "or GGML_AXERA_DFLASH_DIR\n");
    }
    if (!dflash_package_present()) {
        GGML_ABORT("axera qwen4exp: --spec-type draft-dflash needs the complete kernels_dflash/ "
                   "package at %s (manifest.json + query/ctx/head + verify8 kernels); "
                   "the base kernels/ package is not enough\n", dflash_dir.c_str());
    }
    if (tok_data == nullptr || tok_row_bytes <= 0) {
        GGML_ABORT("axera qwen4exp: DFlash2 direct draft requested without token embeddings\n");
    }
    const char * active_env = std::getenv("GGML_AXERA_DFLASH_ACTIVE");
    dflash_active = active_env && *active_env && std::atoi(active_env) != 0;
    {
        const char * rows_env = std::getenv("GGML_AXERA_DFLASH_VERIFY_ROWS");
        dflash_verify_rows_req = rows_env && *rows_env ? std::atoi(rows_env) : 0;
        if (dflash_verify_rows_req < 0) {
            dflash_verify_rows_req = 0;
        }
    }
    const std::string manifest_path = dflash_dir + "/manifest.json";
    if (!dflash_file_exists(manifest_path)) {
        GGML_ABORT("axera qwen4exp: --spec-type draft-dflash needs %s "
                   "(the DFlash2 kernel/weight package is installed separately from kernels/)\n",
                   manifest_path.c_str());
    }

    std::ifstream mf(manifest_path);
    nlohmann::json j;
    mf >> j;
    if (j.value("kind", std::string()) != "qwen4-dflash2-direct") {
        GGML_ABORT("axera qwen4exp: %s is not a qwen4-dflash2-direct manifest\n", manifest_path.c_str());
    }

    const std::string bank_file = j.at("bank").at("file").get<std::string>();
    const std::string bank_path = dflash_dir + "/" + bank_file;
    const int fd = open(bank_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        GGML_ABORT("axera qwen4exp: cannot open DFlash2 bank %s: %s\n", bank_path.c_str(), strerror(errno));
    }
    size_t bank_total = 0;
    for (auto it = j.at("bank").at("tensors").begin(); it != j.at("bank").at("tensors").end(); ++it) {
        const std::string name = it.key();
        const uint64_t off = it.value().at("off").get<uint64_t>();
        const size_t bytes = it.value().at("bytes").get<size_t>();
        axera_cmm buf = axera_cmm_alloc_raw(bytes);
        size_t done = 0;
        while (done < bytes) {
            const ssize_t got = pread(fd, (uint8_t *) buf->vir + done, bytes - done, (off_t) (off + done));
            if (got <= 0) {
                close(fd);
                GGML_ABORT("axera qwen4exp: DFlash2 bank read %s failed at %zu/%zu\n", name.c_str(), done, bytes);
            }
            done += (size_t) got;
        }
        flush_range(buf, buf->vir, bytes);
        dflash_bank_b[name] = bytes;
        dflash_weights[name] = std::move(buf);
        bank_total += bytes;
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);

    auto need_target_weight = [&](const std::string & name, size_t bytes) -> axera_cmm & {
        auto it = weights.find(name);
        if (it == weights.end() || weight_bytes.at(name) != bytes) {
            GGML_ABORT("axera qwen4exp: DFlash2 head needs target bank %s (%zu B), not loaded with that size\n",
                       name.c_str(), bytes);
        }
        return it->second;
    };

    {
        auto it = dflash_weights.find("selector_proj");
        if (it == dflash_weights.end() || dflash_bank_b.at("selector_proj") != (size_t) 256 * hidden * sizeof(ggml_bf16_t)) {
            GGML_ABORT("axera qwen4exp: DFlash2 bank has no 256x%d selector_proj\n", hidden);
        }
        dflash_sel_proj.resize((size_t) 256 * hidden);
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) it->second->vir, dflash_sel_proj.data(),
                              (int64_t) 256 * hidden);
    }

    auto load_rt = [&](dflash_rt & rt, const char * role, const char * file) {
        const std::string path = dflash_dir + "/" + file;
        std::ifstream f(path, std::ios::binary);
        if (!f.good()) {
            GGML_ABORT("axera qwen4exp: missing DFlash2 kernel %s\n", path.c_str());
        }
        std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        rt.k = &man.load_memory(role, std::move(bytes));
        rt.in.clear();
        rt.out.clear();
        rt.in_slot.clear();
        rt.out_slot.clear();
        auto dyn = [&](const std::string & name, size_t nbytes) -> AX_ENGINE_IO_BUFFER_T {
            auto bit = dflash_dyn_b.find(name);
            if (bit == dflash_dyn_b.end() || bit->second < nbytes) {
                dflash_dyn_b[name] = nbytes;
                dflash_dyn[name] = axera_cmm_alloc_raw(nbytes);
            }
            return axera_io(dflash_dyn.at(name), nbytes);
        };
        for (uint32_t i = 0; i < rt.k->info->nInputSize; ++i) {
            const std::string name = rt.k->info->pInputs[i].pName;
            const size_t nbytes = rt.k->info->pInputs[i].nSize;
            AX_ENGINE_IO_BUFFER_T b{};
            if (dflash_weights.count(name)) {
                if (dflash_bank_b.at(name) != nbytes) {
                    GGML_ABORT("axera qwen4exp: DFlash2 input %s wants %zu B, bank has %zu\n",
                               name.c_str(), nbytes, dflash_bank_b.at(name));
                }
                b = axera_io(dflash_weights.at(name), nbytes);
            } else if (name == "lm_head" || name == "lm_head_scale" ||
                       name == "lm_head_scale2") {
                auto dit = dflash_weights.find(name);
                if (dit != dflash_weights.end()) {
                    if (dflash_bank_b.at(name) != nbytes) {
                        GGML_ABORT("axera qwen4exp: DFlash2 input %s wants %zu B, bank has %zu\n",
                                   name.c_str(), nbytes, dflash_bank_b.at(name));
                    }
                    b = axera_io(dit->second, nbytes);
                } else if (name == "lm_head_scale2") {
                    GGML_ABORT("axera qwen4exp: DFlash2 NVFP4 head needs lm_head_scale2\n");
                } else {
                    b = axera_io(need_target_weight(name, nbytes), nbytes);
                }
            } else if (name == "dk" || name == "dv") {
                axera_cmm & c = name == "dk" ? dflash_dk : dflash_dv;
                if (!c) {
                    c = axera_cmm_alloc_raw(nbytes);
                }
                if (name == "dk") {
                    dflash_dk_b = nbytes;
                }
                b = axera_io(c, nbytes);
            } else if (name == "h7") {
                if (!dflash_h7) {
                    dflash_h7_b = nbytes;
                    dflash_h7 = axera_cmm_alloc_raw(nbytes);
                }
                if (dflash_h7_b != nbytes) {
                    GGML_ABORT("axera qwen4exp: DFlash2 h7 size mismatch\n");
                }
                b = axera_io(dflash_h7, nbytes);
            } else if (name == "logits") {
                // Standalone NPU selector: consume the head7 output buffer.
                if (!dflash_logits || dflash_logits_b != nbytes) {
                    GGML_ABORT("axera qwen4exp: DFlash2 selector logits buffer mismatch\n");
                }
                b = axera_io(dflash_logits, nbytes);
            } else if (name == "ctx_len") {
                if (!dflash_ctx_len_buf) {
                    dflash_ctx_len_buf = axera_cmm_alloc_raw(nbytes);
                }
                b = axera_io(dflash_ctx_len_buf, nbytes);
            } else if (name == "first_id") {
                if (!dflash_first_id_buf) {
                    dflash_first_id_buf = axera_cmm_alloc_raw(nbytes);
                }
                b = axera_io(dflash_first_id_buf, nbytes);
            } else if (name == "new_taps") {
                if (!dflash_new_taps) {
                    dflash_taps_b = nbytes;
                    dflash_new_taps = axera_cmm_alloc_raw(nbytes);
                }
                b = axera_io(dflash_new_taps, nbytes);
            } else if (name == "cos" || name == "sin") {
                axera_cmm & c = name == "cos" ? dflash_cos : dflash_sin;
                if (!c) {
                    c = axera_cmm_alloc_raw(nbytes);
                }
                b = axera_io(c, nbytes);
            } else if (name == "x") {
                if (!dflash_x) {
                    dflash_x = axera_cmm_alloc_raw(nbytes);
                }
                b = axera_io(dflash_x, nbytes);
            } else {
                b = dyn(name, nbytes);
            }
            rt.in_slot[name] = (int) rt.in.size();
            rt.in.push_back(b);
        }
        for (uint32_t i = 0; i < rt.k->info->nOutputSize; ++i) {
            const std::string name = rt.k->info->pOutputs[i].pName;
            const size_t nbytes = rt.k->info->pOutputs[i].nSize;
            AX_ENGINE_IO_BUFFER_T b{};
            if (name == "h7") {
                if (!dflash_h7) {
                    dflash_h7_b = nbytes;
                    dflash_h7 = axera_cmm_alloc_raw(nbytes);
                }
                b = axera_io(dflash_h7, nbytes);
            } else if (name == "k_out" || name == "v_out") {
                axera_cmm & c = name == "k_out" ? dflash_kout : dflash_vout;
                if (!c) {
                    c = axera_cmm_alloc_raw(nbytes);
                }
                b = axera_io(c, nbytes);
            } else if (name == "logits") {
                dflash_logits_b = nbytes;
                dflash_logits = axera_cmm_alloc_raw(nbytes);
                b = axera_io(dflash_logits, nbytes);
            } else if (name == "out_ids") {
                if (!dflash_sel_out_ids) {
                    dflash_sel_out_ids = axera_cmm_alloc_raw(nbytes);
                }
                b = axera_io(dflash_sel_out_ids, nbytes);
            } else {
                b = dyn(name, nbytes);
            }
            rt.out_slot[name] = (int) rt.out.size();
            rt.out.push_back(b);
        }
    };

    auto manifest_file = [&](const char * role, const char * fallback) -> std::string {
        if (j.contains("kernels") && j["kernels"].contains(role) &&
            j["kernels"][role].contains("file")) {
            return j["kernels"][role]["file"].get<std::string>();
        }
        return fallback;
    };
    // Optional single-launch draft path.  query_head_selector emits only the
    // seven final ids (plus optional debug tensors), so the host never touches
    // h7 or the 7x248320 logits buffer.
    const std::string qhs_file = manifest_file("query_head_selector", "");
    const std::string sel_file = manifest_file("selector", "");
    // Keep both fused and NPU-selector paths runtime-switchable so one board
    // package can A/B the old host path against the new one on identical input.
    const bool allow_fused = dflash_env_on("GGML_AXERA_DFLASH_FUSED", true);
    const bool allow_sel = dflash_env_on("GGML_AXERA_DFLASH_SELECTOR", true);
    const bool have_qhs = allow_fused && allow_sel &&
        !qhs_file.empty() && dflash_file_exists(dflash_dir + "/" + qhs_file);
    const bool have_sel = allow_sel &&
        !sel_file.empty() && dflash_file_exists(dflash_dir + "/" + sel_file);

    load_rt(dflash_ctx_rt, "dflash_ctx", "dflash_ctx_project.axmodel");
    if (have_qhs) {
        load_rt(dflash_query_head_rt, "dflash_query_head_selector", qhs_file.c_str());
        dflash_has_query_head = true;
        dflash_has_selector = true;
    } else {
        load_rt(dflash_query_rt, "dflash_query", "dflash_query.axmodel");
        load_rt(dflash_head_rt, "dflash_head", "dflash_head7_256k.axmodel");
        if (have_sel) {
            load_rt(dflash_selector_rt, "dflash_selector", sel_file.c_str());
            dflash_has_selector = true;
        }
    }

    // The compiled query kernel declares dk/dv as [5, KV_SLOTS, 2, 128]
    // (KV_SLOTS = 2048 for the df1/df2 package), so the per-layer stride must
    // come from the engine IO size rather than a hard-coded 2049 scratch slot.
    {
        const size_t row_b = 2 * 128 * sizeof(ggml_bf16_t);
        if (dflash_dk_b > 0 && dflash_dk_b % (5 * row_b) == 0) {
            const size_t slots = dflash_dk_b / (5 * row_b);
            dflash_ctx_slots = (int) std::min<size_t>(slots, 2048);
        }
        if (dflash_ctx_slots <= 0) {
            dflash_ctx_slots = 2048;
        }
    }
    // The query kernel reads the full KV slot array; slots at or beyond
    // ctx_len must not contain allocator garbage (a NaNs here turns the whole
    // draft hidden state into inf and the drafter degenerates to a constant
    // token).  Short prompts exercise only a handful of slots, so clear the
    // whole per-layer array once at init.
    if (dflash_dk && dflash_dv && dflash_dk_b > 0) {
        std::memset(dflash_dk->vir, 0, dflash_dk_b);
        std::memset(dflash_dv->vir, 0, dflash_dk_b);
        flush_range(dflash_dk, dflash_dk->vir, dflash_dk_b);
        flush_range(dflash_dv, dflash_dv->vir, dflash_dk_b);
    }
    if (getenv("GGML_AXERA_DFLASH_DEBUG")) {
        auto dump_rt = [&](const dflash_rt & rt, const char * what) {
            fprintf(stderr, "DFLASHDBG io %s in:", what);
            for (uint32_t i = 0; i < rt.k->info->nInputSize; ++i) {
                fprintf(stderr, " %s=%u", rt.k->info->pInputs[i].pName,
                        (unsigned) rt.k->info->pInputs[i].nSize);
            }
            fprintf(stderr, " out:");
            for (uint32_t i = 0; i < rt.k->info->nOutputSize; ++i) {
                fprintf(stderr, " %s=%u", rt.k->info->pOutputs[i].pName,
                        (unsigned) rt.k->info->pOutputs[i].nSize);
            }
            fprintf(stderr, "\n");
            fflush(stderr);
        };
        dump_rt(dflash_ctx_rt, "ctx");
        dump_rt(dflash_query_rt, "query");
        dump_rt(dflash_head_rt, "head");
    }

    // The 8-row verify kernel carries the five target taps the drafter needs.
    // It is part of kernels_dflash/, not of the released kernels/ package.
    {
        auto load_verify = [&](const char * role, const char * file) -> const kernel & {
            const std::string path = dflash_dir + "/" + file;
            std::ifstream f(path, std::ios::binary);
            if (!f.good()) {
                GGML_ABORT("axera qwen4exp: --spec-type draft-dflash needs %s\n", path.c_str());
            }
            std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            return man.load_memory(role, std::move(bytes));
        };
        std::string vloop_file = "verify8_loop40_256k.axmodel";
        std::string vhead_file = "verify8_head_argmax.axmodel";
        if (j.contains("kernels") && j["kernels"].contains("verify_loop") &&
            j["kernels"]["verify_loop"].contains("file")) {
            vloop_file = j["kernels"]["verify_loop"]["file"].get<std::string>();
        } else if (j.contains("verify_loop") && j["verify_loop"].is_string()) {
            vloop_file = j["verify_loop"].get<std::string>();
        }
        if (j.contains("kernels") && j["kernels"].contains("verify_head") &&
            j["kernels"]["verify_head"].contains("file")) {
            vhead_file = j["kernels"]["verify_head"]["file"].get<std::string>();
        } else if (j.contains("verify_head") && j["verify_head"].is_string()) {
            vhead_file = j["verify_head"].get<std::string>();
        }
        const kernel & vloop = load_verify("dflash_ver_loop40", vloop_file.c_str());
        const kernel & vhead = load_verify("dflash_ver_head", vhead_file.c_str());
        if (has_ver4_loop40 && ver4_rows < dflash_verify_rows_req && !ver4_segmented) {
            GGML_ABORT("axera qwen4exp: DFlash verify kernel already initialized with %d rows and "
                       "cannot serve %d rows; start without MTP so the DFlash package's verify "
                       "kernel is loaded\n", ver4_rows, dflash_verify_rows_req);
        }
        if (!has_ver4_loop40 && dflash_verify_rows_req > 8) {
            GGML_ABORT("axera qwen4exp: GGML_AXERA_DFLASH_VERIFY_ROWS=%d exceeds the 8-row draft batch\n",
                       dflash_verify_rows_req);
        }
        if (!has_ver4_loop40) {
            auto bind_ver_dyn = [&](const kernel & k) {
                for (const io_desc & d : k.desc->in) {
                    if (state_names.count(d.name)) {
                        if (!state_dec.count(d.name)) {
                            GGML_ABORT("axera qwen4exp: DFlash verify kernel %s needs state %s\n",
                                       k.desc->role.c_str(), d.name.c_str());
                        }
                        if (!qsa_paged_layout && state_dec.at(d.name)->size < d.bytes) {
                            GGML_ABORT("axera qwen4exp: DFlash verify state %s wants %zu B, decode has %zu B\n",
                                       d.name.c_str(), d.bytes, state_dec.at(d.name)->size);
                        }
                    } else if (dynamic_names.count(d.name)) {
                        auto [it, ins] = dyn_ver_b.emplace(d.name, d.bytes);
                        if (!ins && d.bytes > it->second) {
                            it->second = d.bytes;
                        }
                    } else if (layered_io_names.count(d.name) || ver4_row_state_names.count(d.name)) {
                        continue;
                    } else if (!weight_bytes.count(d.name) || weight_bytes[d.name] != d.bytes) {
                        GGML_ABORT("axera qwen4exp: DFlash verify kernel %s wants %s (%zu B), bank has %s\n",
                                   k.desc->role.c_str(), d.name.c_str(), d.bytes,
                                   weight_bytes.count(d.name) ? std::to_string(weight_bytes[d.name]).c_str() : "none");
                    }
                }
            };
            bind_ver_dyn(vloop);
            bind_ver_dyn(vhead);
            for (const auto & [name, bytes] : dyn_ver_b) {
                if (!dyn_ver.count(name)) {
                    dyn_ver[name] = axera_cmm_alloc_raw(bytes);
                }
            }
            if (dyn_ver.count("pages")) {
                const int n_pages = (int) (dyn_ver_b.at("pages") / sizeof(int32_t));
                int32_t * p = (int32_t *) dyn_ver.at("pages")->vir;
                const int cap = qsa_paged_layout ? pages_dec : n_pages;
                for (int page_idx = 0; page_idx < n_pages; ++page_idx) {
                    p[page_idx] = page_idx < cap ? page_idx : cap - 1;
                }
                flush_range(dyn_ver.at("pages"), p, (size_t) n_pages * sizeof(int32_t));
            }
            init_ver4_loop40(&vloop, &vhead);
            has_ver4_loop40 = true;
        }
    }

    dflash_rope_context = std::max<int64_t>(context, 262144);
    dflash_rope_cos.resize((size_t) dflash_rope_context * 128);
    dflash_rope_sin.resize((size_t) dflash_rope_context * 128);
    for (int64_t p = 0; p < dflash_rope_context; ++p) {
        for (int j = 0; j < 64; ++j) {
            const double inv = 1.0 / std::pow(10000000.0, (2.0 * j) / 128.0);
            const double a = (double) p * inv;
            const float c = (float) std::cos(a);
            const float s = (float) std::sin(a);
            dflash_rope_cos[(size_t) p * 128 + j] = c;
            dflash_rope_cos[(size_t) p * 128 + j + 64] = c;
            dflash_rope_sin[(size_t) p * 128 + j] = s;
            dflash_rope_sin[(size_t) p * 128 + j + 64] = s;
        }
    }
    dflash_ctx_pos.assign((size_t) dflash_ctx_slots, -1);
    dflash_ctx_len = 0;
    dflash_ready = true;
    GGML_LOG_INFO("axera qwen4exp: DFlash2 direct ready (%s, bank %.1f MiB, target taps [20,24,28,32,36])\n",
                  dflash_dir.c_str(), bank_total / 1048576.0);
}

void qwen4exp::dflash_trim(int32_t pos0) {
    if (dflash_ctx_len <= 0) {
        return;
    }
    int keep = 0;
    while (keep < dflash_ctx_len && dflash_ctx_pos[(size_t) keep] < pos0) {
        ++keep;
    }
    if (keep == dflash_ctx_len) {
        return;
    }
    dflash_ctx_len = keep;
}

bool qwen4exp::dflash_append_direct(const float * taps, const int32_t * positions, int n) {
    if (!dflash_ready) {
        init_dflash();
    }
    if (!taps || !positions || n <= 0 || n > 8) {
        return false;
    }
    for (int i = 1; i < n; ++i) {
        if (positions[i] != positions[i - 1] + 1) {
            return false;
        }
    }
    const bool df7_gen = dflash_gen_started;
    axera_prof_df7_gen_guard df7_gen_guard(df7_gen);
    dflash_trim(positions[0]);
    const int ctx_slots = dflash_ctx_slots;
    int begin = std::max(0, n - ctx_slots);
    for (int base = begin; base < n; base += 8) {
        const int m = std::min(8, n - base);
        {
            axera_timer tt(df7_gen ? "df7 draft ctx prep: tap convert" : nullptr);
            ggml_bf16_t * dst_taps = (ggml_bf16_t *) dflash_new_taps->vir;
            std::memset(dst_taps, 0, dflash_taps_b);
            for (int r = 0; r < m; ++r) {
                const float * src = taps + (size_t) (base + r) * 10240;
                ggml_bf16_t * row = dst_taps + (size_t) r * 10240;
                for (int c = 0; c < 10240; ++c) {
                    row[c] = ggml_fp32_to_bf16(src[c]);
                }
            }
        }
        {
            axera_timer tf(df7_gen ? "df7 draft ctx prep: tap cache flush" : nullptr);
            flush_range(dflash_new_taps, dflash_new_taps->vir, dflash_taps_b);
        }

        {
            axera_timer tr(df7_gen ? "df7 draft ctx prep: rope" : nullptr);
            ggml_bf16_t * dc = (ggml_bf16_t *) dflash_cos->vir;
            ggml_bf16_t * ds = (ggml_bf16_t *) dflash_sin->vir;
            std::memset(dc, 0, 8 * 128 * sizeof(ggml_bf16_t));
            std::memset(ds, 0, 8 * 128 * sizeof(ggml_bf16_t));
            for (int r = 0; r < m; ++r) {
                const int64_t p = std::clamp<int64_t>(positions[base + r], 0, dflash_rope_context - 1);
                for (int c = 0; c < 128; ++c) {
                    dc[(size_t) r * 128 + c] = ggml_fp32_to_bf16(dflash_rope_cos[(size_t) p * 128 + c]);
                    ds[(size_t) r * 128 + c] = ggml_fp32_to_bf16(dflash_rope_sin[(size_t) p * 128 + c]);
                }
            }
        }
        {
            axera_timer tf(df7_gen ? "df7 draft ctx prep: rope cache flush" : nullptr);
            flush_range(dflash_cos, dflash_cos->vir, 8 * 128 * sizeof(ggml_bf16_t));
            flush_range(dflash_sin, dflash_sin->vir, 8 * 128 * sizeof(ggml_bf16_t));
        }

        axera_timer tctx(df7_gen ? "df7 draft ctx kernel: submit-return" : nullptr);
        dflash_ctx_rt.k->run(dflash_ctx_rt.in, dflash_ctx_rt.out, "qwen4exp dflash ctx");
        tctx.stop();
        {
            axera_timer ti(df7_gen ? "df7 draft ctx readback: k/v invalidate" : nullptr);
            invalidate_range(dflash_kout, dflash_kout->vir, dflash_kout->size);
            invalidate_range(dflash_vout, dflash_vout->vir, dflash_vout->size);
        }

        int need = dflash_ctx_len + m;
        bool shifted = false;
        if (need > ctx_slots) {
            const int drop = need - ctx_slots;
            const size_t row_b = 2 * 128 * sizeof(ggml_bf16_t);
            const size_t layer_b = (size_t) ctx_slots * row_b;
            const int remain = dflash_ctx_len - drop;
            if (remain > 0) {
                axera_timer tshift(df7_gen ? "df7 draft ctx copy: ring shift" : nullptr);
                shifted = true;
                for (int layer = 0; layer < 5; ++layer) {
                    uint8_t * dk = (uint8_t *) dflash_dk->vir + (size_t) layer * layer_b;
                    uint8_t * dv = (uint8_t *) dflash_dv->vir + (size_t) layer * layer_b;
                    std::memmove(dk, dk + (size_t) drop * row_b, (size_t) remain * row_b);
                    std::memmove(dv, dv + (size_t) drop * row_b, (size_t) remain * row_b);
                }
                std::memmove(dflash_ctx_pos.data(), dflash_ctx_pos.data() + drop,
                             (size_t) remain * sizeof(int32_t));
            }
            dflash_ctx_len = std::max(0, remain);
        }
        const int append_pos = dflash_ctx_len;
        const size_t row_b = 2 * 128 * sizeof(ggml_bf16_t);
        const size_t layer_b = (size_t) ctx_slots * row_b;
        {
            axera_timer tk(df7_gen ? "df7 draft ctx copy: kv append" : nullptr);
            for (int layer = 0; layer < 5; ++layer) {
                uint8_t * dk = (uint8_t *) dflash_dk->vir + (size_t) layer * layer_b + (size_t) dflash_ctx_len * row_b;
                uint8_t * dv = (uint8_t *) dflash_dv->vir + (size_t) layer * layer_b + (size_t) dflash_ctx_len * row_b;
                const uint8_t * sk = (const uint8_t *) dflash_kout->vir + (size_t) layer * 8 * row_b;
                const uint8_t * sv = (const uint8_t *) dflash_vout->vir + (size_t) layer * 8 * row_b;
                std::memcpy(dk, sk, (size_t) m * row_b);
                std::memcpy(dv, sv, (size_t) m * row_b);
            }
        }
        for (int r = 0; r < m; ++r) {
            dflash_ctx_pos[(size_t) (dflash_ctx_len + r)] = positions[base + r];
        }
        dflash_ctx_len += m;
        // Only publish the rows that changed this call.  A ring shift moves
        // every live row, so that (rare) case still flushes the live span.
        const int flush_beg = shifted ? 0 : append_pos;
        const int flush_end = dflash_ctx_len;
        {
            axera_timer tf(df7_gen ? "df7 draft ctx copy: kv flush" : nullptr);
            for (int layer = 0; layer < 5; ++layer) {
                const size_t off = (size_t) layer * layer_b + (size_t) flush_beg * row_b;
                const size_t len = (size_t) (flush_end - flush_beg) * row_b;
                flush_range(dflash_dk, (uint8_t *) dflash_dk->vir + off, len);
                flush_range(dflash_dv, (uint8_t *) dflash_dv->vir + off, len);
            }
        }
    }
    return true;
}

bool qwen4exp::dflash_draft_direct(int32_t first_id, int32_t pos0, int n, int32_t * out_ids) {
    if (!dflash_ready) {
        init_dflash();
    }
    if (!out_ids || n < 1 || n > 7 || first_id < 0 || first_id >= vocab || pos0 < 0) {
        return false;
    }
    // df7: a draft call only happens after the prompt, so this latches the
    // request into "generation" for the per-role kernel and append timers.
    dflash_gen_started = true;
    axera_prof_df7_gen_guard df7_gen_guard(true);
    dflash_decode_round = true;
    dflash_trim(pos0);

    {
        axera_timer te("df7 draft query prep: embedding");
        ggml_bf16_t * x = (ggml_bf16_t *) dflash_x->vir;
        q8_row(tok_data + (size_t) first_id * (size_t) tok_row_bytes, hidden, x);
        for (int r = 1; r < 8; ++r) {
            q8_row(tok_data + (size_t) 248077 * (size_t) tok_row_bytes, hidden, x + (size_t) r * hidden);
        }
        flush_range(dflash_x, dflash_x->vir, dflash_x->size);
    }

    {
        axera_timer tr("df7 draft query prep: rope");
        ggml_bf16_t * dc = (ggml_bf16_t *) dflash_cos->vir;
        ggml_bf16_t * ds = (ggml_bf16_t *) dflash_sin->vir;
        for (int r = 0; r < 8; ++r) {
            const int64_t p = std::clamp<int64_t>((int64_t) pos0 + r, 0, dflash_rope_context - 1);
            for (int c = 0; c < 128; ++c) {
                dc[(size_t) r * 128 + c] = ggml_fp32_to_bf16(dflash_rope_cos[(size_t) p * 128 + c]);
                ds[(size_t) r * 128 + c] = ggml_fp32_to_bf16(dflash_rope_sin[(size_t) p * 128 + c]);
            }
        }
        flush_range(dflash_cos, dflash_cos->vir, 8 * 128 * sizeof(ggml_bf16_t));
        flush_range(dflash_sin, dflash_sin->vir, 8 * 128 * sizeof(ggml_bf16_t));
    }
    {
        axera_timer ts("df7 draft query prep: scalars+flush");
        *(int32_t *) dflash_ctx_len_buf->vir = dflash_ctx_len;
        flush_range(dflash_ctx_len_buf, dflash_ctx_len_buf->vir, sizeof(int32_t));
        // Only the fused/NPU-selector kernels declare a first_id input; the
        // host-selector fallback (FUSED=0 SELECTOR=0) has no such buffer.
        if (dflash_first_id_buf) {
            *(int32_t *) dflash_first_id_buf->vir = first_id;
            flush_range(dflash_first_id_buf, dflash_first_id_buf->vir, sizeof(int32_t));
        }
    }
    static int dbg_draft_n = 0;
    const bool dbg = getenv("GGML_AXERA_DFLASH_DEBUG") && dbg_draft_n < 3;

    if (dflash_has_query_head) {
        axera_timer tqh("df7 draft query_head kernel: submit-return");
        dflash_query_head_rt.k->run(
            dflash_query_head_rt.in, dflash_query_head_rt.out,
            "qwen4exp dflash query_head_selector");
        tqh.stop();
        axera_timer trh("df7 draft query_head readback: ids");
        invalidate_range(dflash_sel_out_ids, dflash_sel_out_ids->vir,
                         (size_t) n * sizeof(int32_t));
        const int32_t * ids = (const int32_t *) dflash_sel_out_ids->vir;
        for (int r = 0; r < n; ++r) {
            out_ids[r] = ids[r];
        }
        if (getenv("GGML_AXERA_DFLASH_DEBUG") && dbg_draft_n < 8) {
            ++dbg_draft_n;
            fprintf(stderr, "DFLASHDBG draft pos0=%d first=%d ctx_len=%d ids=", pos0, first_id, dflash_ctx_len);
            for (int r = 0; r < n; ++r) {
                fprintf(stderr, "%d%s", out_ids[r], r + 1 == n ? "" : ",");
            }
            fprintf(stderr, "\n");
            fflush(stderr);
        }
        return true;
    } else {
        axera_timer tq("df7 draft query kernel: submit-return");
        dflash_query_rt.k->run(dflash_query_rt.in, dflash_query_rt.out, "qwen4exp dflash query");
        tq.stop();
        // The head7 kernel and the NPU selector read h7 directly from CMM.  Only
        // the host-selector fallback and the debug dump read it on the CPU.
        if (!dflash_has_selector || dbg) {
            axera_timer tr("df7 draft query readback: h7 invalidate");
            invalidate_range(dflash_h7, dflash_h7->vir, dflash_h7->size);
        }
    }
    if (dbg && dflash_h7) {
        std::vector<float> hf((size_t) 7 * hidden);
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) dflash_h7->vir, hf.data(), (int64_t) 7 * hidden);
        double hn = 0.0;
        for (int c = 0; c < hidden; ++c) hn += (double) hf[c] * hf[c];
        double xn = 0.0;
        const ggml_bf16_t * xb16 = (const ggml_bf16_t *) dflash_x->vir;
        for (int c = 0; c < hidden; ++c) { const float v = ggml_bf16_to_fp32(xb16[c]); xn += (double) v * v; }
        double kn = 0.0, vn = 0.0;
        const ggml_bf16_t * k0 = (const ggml_bf16_t *) dflash_dk->vir;
        const ggml_bf16_t * v0 = (const ggml_bf16_t *) dflash_dv->vir;
        for (int c = 0; c < 2 * 128; ++c) {
            const float kv = ggml_bf16_to_fp32(k0[c]);
            const float vv = ggml_bf16_to_fp32(v0[c]);
            kn += (double) kv * kv; vn += (double) vv * vv;
        }
        fprintf(stderr, "DFLASHDBG stage pos0=%d first=%d ctx_len=%d ctx_slots=%d x_norm=%.4f h7r0_norm=%.4f k0_norm=%.4f v0_norm=%.4f h7r0[0..3]=%.4f,%.4f,%.4f,%.4f\n",
                pos0, first_id, dflash_ctx_len, dflash_ctx_slots, xn, hn, kn, vn,
                hf[0], hf[1], hf[2], hf[3]);
        fflush(stderr);
    }
    {
        axera_timer th("df7 draft head7 kernel: submit-return");
        dflash_head_rt.k->run(dflash_head_rt.in, dflash_head_rt.out, "qwen4exp dflash head");
        th.stop();
    }

    if (dflash_has_selector) {
        // The NPU selector consumes logits from CMM; the CPU never reads them.
        axera_timer tsel("df7 draft selector kernel: submit-return");
        dflash_selector_rt.k->run(
            dflash_selector_rt.in, dflash_selector_rt.out,
            "qwen4exp dflash selector");
        tsel.stop();
        axera_timer trs("df7 draft selector readback: ids");
        invalidate_range(dflash_sel_out_ids, dflash_sel_out_ids->vir,
                         (size_t) n * sizeof(int32_t));
        const int32_t * ids = (const int32_t *) dflash_sel_out_ids->vir;
        for (int r = 0; r < n; ++r) {
            out_ids[r] = ids[r];
        }
    } else {
    {
        axera_timer tr("df7 draft head7 readback: logits invalidate");
        invalidate_range(dflash_logits, dflash_logits->vir, dflash_logits->size);
    }
    const float * logits = (const float *) dflash_logits->vir;
    const ggml_bf16_t * h7 = (const ggml_bf16_t *) dflash_h7->vir;
    const axera_cmm & w_prev = dflash_weights.at("selector_prev");
    const axera_cmm & w_next = dflash_weights.at("selector_next");
    int32_t predecessor = first_id;
    std::vector<float> gate((size_t) 7 * 256);
    std::vector<float> cond(256);
    std::vector<float> nrowf(256);
    dflash_h7f.resize((size_t) 7 * hidden);
    {
        axera_timer th7("df7 draft selector prep: h7 convert");
        ggml_bf16_to_fp32_row(h7, dflash_h7f.data(), (int64_t) 7 * hidden);
    }
    const bool sel_old  = dflash_env_on("GGML_AXERA_DFLASH_SEL_OLD", false);
    const bool sel_neon = dflash_env_on("GGML_AXERA_DFLASH_SEL_NEON", true);
    axera_timer tsel("df7 draft selector host: total");
    if (dbg) {
        const float * lr0 = logits;
        int best_id = -1;
        float best_v = -INFINITY;
        double lsum = 0.0, lmax = -INFINITY, lmin = INFINITY;
        for (int c = 0; c < vocab; ++c) {
            const float v = lr0[c];
            lsum += v;
            if (v > lmax) lmax = v;
            if (v < lmin) lmin = v;
            if (v > best_v) { best_v = v; best_id = c; }
        }
        fprintf(stderr, "DFLASHDBG logits r0 best=%d:%.6f mean=%.6f min=%.6f max=%.6f v8=%.6f\n",
                best_id, best_v, lsum / (double) vocab, lmin, lmax, lr0[8]);
        fflush(stderr);
    }
    const int sel_rows = std::min(7, n);
    int32_t top_ids[7][16];
    float   top_vals[7][16];
    {
        axera_timer ttop("df7 draft selector host: top16");
        axera_host_pool().run(sel_rows, [&](int64_t row) {
            const float * lr = logits + (size_t) row * vocab;
            if (sel_old) {
                std::vector<int> idx((size_t) vocab);
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int a, int b) {
                    return lr[a] > lr[b];
                });
                for (int k = 0; k < 16; ++k) {
                    top_ids[row][k] = idx[(size_t) k];
                    top_vals[row][k] = lr[idx[(size_t) k]];
                }
            } else {
                dflash_top16_scan(lr, vocab, top_ids[row], top_vals[row]);
            }
        });
    }
    {
        axera_timer tgate("df7 draft selector host: gate");
        axera_host_pool().run(sel_rows, [&](int64_t row) {
            const float * hr = dflash_h7f.data() + (size_t) row * hidden;
            float * gout = gate.data() + (size_t) row * 256;
            for (int r = 0; r < 256; ++r) {
                const float * wr = dflash_sel_proj.data() + (size_t) r * hidden;
                gout[r] = dflash_dot_f32(wr, hr, hidden, sel_neon);
            }
        });
    }
    for (int row = 0; row < sel_rows; ++row) {
        const ggml_bf16_t * prow = (const ggml_bf16_t *) w_prev->vir + (size_t) predecessor * 256;
        const float * grow = gate.data() + (size_t) row * 256;
        {
            axera_timer tcond("df7 draft selector host: cond");
            for (int c = 0; c < 256; ++c) {
                cond[(size_t) c] = ggml_bf16_to_fp32(prow[c]) * grow[c];
            }
        }
        int best = top_ids[row][0];
        {
            axera_timer tcand("df7 draft selector host: cand");
            float best_score = -INFINITY;
            for (int k = 0; k < 16; ++k) {
                const int cand = top_ids[row][k];
                const ggml_bf16_t * nrow = (const ggml_bf16_t *) w_next->vir + (size_t) cand * 256;
                ggml_bf16_to_fp32_row(nrow, nrowf.data(), 256);
                float score = top_vals[row][k];
                for (int c = 0; c < 256; ++c) {
                    score += nrowf[(size_t) c] * cond[(size_t) c];
                }
                if (score > best_score) {
                    best_score = score;
                    best = cand;
                }
            }
        }
        out_ids[row] = best;
        predecessor = best;
    }
    tsel.stop();
    }
    if (getenv("GGML_AXERA_DFLASH_DEBUG") && dbg_draft_n < 8) {
        ++dbg_draft_n;
        fprintf(stderr, "DFLASHDBG draft pos0=%d first=%d ctx_len=%d ids=", pos0, first_id, dflash_ctx_len);
        for (int r = 0; r < n; ++r) {
            fprintf(stderr, "%d%s", out_ids[r], r + 1 == n ? "" : ",");
        }
        fprintf(stderr, "\n");
        fflush(stderr);
    }
    return true;
}

void qwen4exp::ensure_mtp_ready() {
    if (mtp_ready) {
        return;
    }
    mtp_ready = true;
    const int64_t t0 = ggml_time_us();
    const char * ver4_env = std::getenv("GGML_AXERA_Q4E_VERIFY4");
    const bool ver4_on = !ver4_env || !*ver4_env || std::atoi(ver4_env) != 0;
    const char * mtp_env = std::getenv("GGML_AXERA_Q4E_MTP");
    const bool mtp_on = !mtp_env || !*mtp_env || std::atoi(mtp_env) != 0;
    const bool want_ver4 = ver4_on && man.has("ver_loop40") && man.has("ver_head");
    const bool want_mtp = mtp_on && man.has("mtp_block") && man.has("mtp_head");

    std::vector<std::string> roles;
    if (want_ver4) {
        roles.push_back("ver_loop40");
        roles.push_back("ver_head");
    }
    if (want_mtp) {
        roles.push_back("mtp_block");
        roles.push_back("mtp_head");
        if (man.has("mtp_step")) {
            roles.push_back("mtp_step");
        }
    }
    if (!roles.empty()) {
        man.preload(roles);
    }

    if (want_ver4 && !has_ver4_loop40) {
        const kernel & vloop = man.get("ver_loop40");
        const kernel & vhead = man.get("ver_head");
        auto bind_ver_dyn_and_check = [&](const kernel & k) {
            for (const io_desc & d : k.desc->in) {
                if (state_names.count(d.name)) {
                    if (!state_dec.count(d.name)) {
                        GGML_ABORT("axera qwen4exp: verify kernel %s needs state %s not allocated for decode\n",
                                   k.desc->role.c_str(), d.name.c_str());
                    }
                    if (!qsa_paged_layout && state_dec.at(d.name)->size < d.bytes) {
                        GGML_ABORT("axera qwen4exp: verify kernel %s state %s wants %zu B, decode has %zu B\n",
                                   k.desc->role.c_str(), d.name.c_str(), d.bytes, state_dec.at(d.name)->size);
                    }
                } else if (dynamic_names.count(d.name)) {
                    auto [it, ins] = dyn_ver_b.emplace(d.name, d.bytes);
                    if (!ins && d.bytes > it->second) {
                        it->second = d.bytes;
                    }
                } else if (layered_io_names.count(d.name) || ver4_row_state_names.count(d.name)) {
                    continue;
                } else {
                    if (!weight_bytes.count(d.name)) {
                        GGML_ABORT("axera qwen4exp: %s is not in the bank index\n", d.name.c_str());
                    }
                    if (weight_bytes[d.name] != d.bytes) {
                        GGML_ABORT("axera qwen4exp: bank %s is %zu bytes, kernel %s wants %zu\n", d.name.c_str(),
                                   weight_bytes[d.name], k.desc->role.c_str(), d.bytes);
                    }
                }
            }
        };
        bind_ver_dyn_and_check(vloop);
        bind_ver_dyn_and_check(vhead);
        for (const auto & [name, bytes] : dyn_ver_b) {
            if (!dyn_ver.count(name)) {
                dyn_ver[name] = axera_cmm_alloc_raw(bytes);
            }
        }
        if (dyn_ver.count("pages")) {
            const int n_pages = (int) (dyn_ver_b.at("pages") / sizeof(int32_t));
            int32_t * p = (int32_t *) dyn_ver.at("pages")->vir;
            const int cap = qsa_paged_layout ? pages_dec : n_pages;
            for (int page_idx = 0; page_idx < n_pages; ++page_idx) {
                p[page_idx] = page_idx < cap ? page_idx : cap - 1;
            }
            flush_range(dyn_ver.at("pages"), p, (size_t) n_pages * sizeof(int32_t));
        }
        has_ver4_loop40 = true;
        init_ver4_loop40();
    }

    if (want_mtp && !has_mtp) {
        has_mtp = true;
        init_mtp();
    }

    axera::argmax_chain_set_available(has_mtp);
    if (has_mtp && (has_mtp_step || mtp_head_has_argmax)) {
        const char * de = std::getenv("GGML_AXERA_MTP_DIRECT_CHAIN");
        if (!de || !*de || std::atoi(de) != 0) {
            axera::argmax_chain_set_direct(&qwen4exp::direct_mtp_chain_trampoline, this);
        }
    }
    GGML_LOG_INFO("axera qwen4exp: MTP/verify lazy init done in %.2f s (ver4=%d mtp=%d direct=%d)\n",
                  (ggml_time_us() - t0) / 1e6, has_ver4_loop40 ? 1 : 0, has_mtp ? 1 : 0,
                  axera::argmax_chain_direct_available() ? 1 : 0);
}

void qwen4exp::reset_mtp_state() {
    if (!has_mtp) {
        return;
    }
    for (auto & [sname, buf] : mtp_state) {
        const size_t bytes = mtp_state_b.at(sname);
        std::memset(buf->vir, 0, bytes);
        flush_range(buf, buf->vir, bytes);
    }
    mtp_pos_hist.clear();
    mtp_cell = 0;
    mtp_base_pos = -1;
}

int64_t qwen4exp::ensure_mtp_window(int64_t target_pos, int n_steps) {
    const int64_t cap = mtp_max_cells > 0 ? mtp_max_cells : context;
    const int64_t max_gap = std::max<int64_t>(ver4_rows, 4);
    if (mtp_base_pos < 0 || target_pos < mtp_base_pos ||
        (target_pos - mtp_base_pos) > mtp_cell + max_gap ||
        (target_pos - mtp_base_pos) + n_steps > cap) {
        reset_mtp_state();
        mtp_base_pos = target_pos;
    }
    return target_pos - mtp_base_pos;
}

void qwen4exp::fill_mtp_step_dyn_fast(int64_t cell_pos, int32_t linear_pos) {
    if ((int64_t) mtp_pos_hist.size() < (cell_pos + 1) * 4) {
        mtp_pos_hist.resize((size_t) (cell_pos + 1) * 4, 0);
    }
    for (int axis = 0; axis < 4; ++axis) {
        mtp_pos_hist[(size_t) cell_pos * 4 + (size_t) axis] = linear_pos;
    }
    const qwen4exp_state::decode_scalars sc = qwen4exp_state::scalars(cell_pos, 1, index_compress);
    const int32_t cbb = std::max<int32_t>(sc.cos_block_base - 1, 0);
    const int32_t pos_val = (int32_t) cell_pos;
    auto put_i32 = [&](const axera_cmm * dst, const void * src_ptr, size_t nbytes) {
        if (dst && *dst) {
            memcpy((*dst)->vir, src_ptr, nbytes);
            flush_range(*dst, (*dst)->vir, nbytes);
        }
    };
    put_i32(mtp_d_positions, &pos_val, sizeof(pos_val));
    put_i32(mtp_d_prefix, &sc.prefix, sizeof(sc.prefix));
    put_i32(mtp_d_kv_length, &sc.kv_length, sizeof(sc.kv_length));
    put_i32(mtp_d_query_count, &sc.query_count, sizeof(sc.query_count));
    put_i32(mtp_d_cache_location, sc.cache_location, sizeof(sc.cache_location));
    put_i32(mtp_d_cos_block_base, &cbb, sizeof(cbb));

    const int64_t rope_lim = std::max<int64_t>(1, rope_context);
    const int64_t rope_pos = std::clamp<int64_t>(linear_pos, 0, rope_lim - 1);
    const int64_t base_off = mtp_base_pos > 0 ? mtp_base_pos : 0;
    auto put_bf16_row = [&](const axera_cmm * dst, size_t row_slot, const float * src_f32) {
        ggml_bf16_t * dst_bf16 = (ggml_bf16_t *) (*dst)->vir + row_slot * (size_t) rotary;
        for (int col = 0; col < rotary; ++col) {
            dst_bf16[col] = ggml_fp32_to_bf16(src_f32[col]);
        }
    };
    put_bf16_row(mtp_d_q_cos, 0, rope_cos + (size_t) rope_pos * (size_t) rotary);
    put_bf16_row(mtp_d_q_sin, 0, rope_sin + (size_t) rope_pos * (size_t) rotary);
    for (int slot = 0; slot < 4; ++slot) {
        const int64_t idx_pos = std::clamp<int64_t>(base_off + (int64_t) index_compress * ((int64_t) cbb + slot), 0, rope_lim - 1);
        put_bf16_row(mtp_d_index_cos, (size_t) slot, rope_cos + (size_t) idx_pos * (size_t) rotary);
        put_bf16_row(mtp_d_index_sin, (size_t) slot, rope_sin + (size_t) idx_pos * (size_t) rotary);
    }
    flush_range(*mtp_d_q_cos, (*mtp_d_q_cos)->vir, mtp_d_q_cos_b);
    flush_range(*mtp_d_q_sin, (*mtp_d_q_sin)->vir, mtp_d_q_sin_b);
    flush_range(*mtp_d_index_cos, (*mtp_d_index_cos)->vir, mtp_d_index_cos_b);
    flush_range(*mtp_d_index_sin, (*mtp_d_index_sin)->vir, mtp_d_index_sin_b);
}

bool qwen4exp::run_mtp_chain_direct(int32_t first_id, int32_t pos0, const float * h_in, int n_chain, int32_t * out_ids) {
    if (!has_mtp || !tok_data || !h_in || !out_ids || last_was_mrope) {
        return false;
    }
    if (!has_mtp_step && !mtp_head_has_argmax) {
        return false;
    }
    if (n_chain < 1 || n_chain > 4 || pos0 < 0 || pos0 + n_chain > context || first_id < 0 || first_id >= vocab) {
        return false;
    }
    axera_timer tc("qwen4exp mtp_chain_direct");
    mtp_spec_active = true;
    const int64_t c0_mtp = (int64_t) pos0;
    const int64_t local_c0 = ensure_mtp_window(c0_mtp, n_chain);
    static const bool mtp_ple_prefetch = [] {
        const char * env = std::getenv("GGML_AXERA_Q4E_MTP_PREFETCH");
        return !env || !*env || std::atoi(env) != 0;
    }();
    std::vector<int64_t> pref_tail;
    if (mtp_ple_prefetch && ngram.ngram_size >= 2) {
        const int hist_need = ngram.ngram_size - 1;
        pref_tail.reserve((size_t) hist_need + (size_t) n_chain + 1);
        for (int offset = hist_need; offset >= 1; --offset) {
            const int64_t src_idx = c0_mtp - offset;
            if (src_idx >= 0 && src_idx < (int64_t) tok_hist.size()) {
                pref_tail.push_back(tok_hist[(size_t) src_idx]);
            } else {
                pref_tail.push_back(ngram.eos);
            }
        }
        pref_tail.push_back(first_id);
        enqueue_ple_prefetch_tail(pref_tail);
    }
    q8_row(tok_data + (size_t) first_id * (size_t) tok_row_bytes, hidden, (ggml_bf16_t *) mtp_e_in->vir);
    flush_range(mtp_e_in, mtp_e_in->vir, mtp_e_b);
    memcpy(mtp_h[0]->vir, h_in, mtp_h_b);
    flush_range(mtp_h[0], mtp_h[0]->vir, mtp_h_b);

    const kernel * stp = has_mtp_step ? &man.get("mtp_step") : nullptr;
    const kernel * blk = has_mtp_step ? nullptr : &man.get("mtp_block");
    const kernel * hd  = has_mtp_step ? nullptr : &man.get("mtp_head");
    int cur_in = 0;
    for (int step = 0; step < n_chain; ++step) {
        const int64_t step_cell = local_c0 + step;
        const int32_t step_pos  = pos0 + step;
        fill_mtp_step_dyn_fast(step_cell, step_pos);
        const int cur_out = cur_in ^ 1;
        if (stp) {
            axera_timer ts("qwen4exp mtp_step");
            stp->run(mtp_step_in[cur_in], mtp_step_out[cur_in], "qwen4exp mtp_step");
        } else {
            {
                axera_timer tb("qwen4exp mtp_block");
                blk->run(mtp_blk_in[cur_in], mtp_blk_out[cur_in], "qwen4exp mtp_block");
            }
            {
                axera_timer th("qwen4exp mtp_head");
                hd->run(mtp_hd_in[cur_out], mtp_hd_out, "qwen4exp mtp_head");
            }
        }
        invalidate_range(mtp_top_ids, mtp_top_ids->vir, sizeof(int32_t));
        const int32_t picked = *(const int32_t *) mtp_top_ids->vir;
        out_ids[step] = picked;
        if (mtp_ple_prefetch && !pref_tail.empty()) {
            pref_tail.push_back(picked);
            enqueue_ple_prefetch_tail(pref_tail);
        }
        if (step + 1 < n_chain && picked >= 0 && picked < vocab) {
            q8_row(tok_data + (size_t) picked * (size_t) tok_row_bytes, hidden, (ggml_bf16_t *) mtp_e_in->vir);
            flush_range(mtp_e_in, mtp_e_in->vir, mtp_e_b);
        }
        cur_in = cur_out;
        mtp_cell = step_cell + 1;
    }
    return true;
}

// Copy the recurrent state after logical row ``row`` into the live decode
// banks.  Segmented verify runs a small-row kernel several times; the next
// call must start from exactly the state left by the previous call's last
// valid row, otherwise the causal prefix diverges.
void qwen4exp::verify4_chain_state(int row, int64_t next_c0) {
    auto copy_bank = [&](const char * name, axera_cmm * rows, size_t bank_b) {
        auto it = state_dec.find(name);
        if (it == state_dec.end() || !rows[row] || bank_b == 0) {
            GGML_ABORT("axera qwen4exp: segmented verify cannot chain %s row %d\n", name, row);
        }
        invalidate_range(rows[row], rows[row]->vir, bank_b);
        std::memcpy(it->second->vir, rows[row]->vir, bank_b);
        flush_range(it->second, it->second->vir, bank_b);
    };
    copy_bank("gdn_state", ver4_gdn_state_rows, ver4_gdn_state_b);
    copy_bank("gdn_conv",  ver4_gdn_conv_rows,  ver4_gdn_conv_b);
    auto ple = ver4_scratch.find("ple_state_rows_out");
    auto live = state_dec.find("ple_state");
    if (ple != ver4_scratch.end() && live != state_dec.end() && ver4_ple_row_b > 0) {
        const size_t off = (size_t) row * ver4_ple_row_b;
        invalidate_range(ple->second, (uint8_t *) ple->second->vir + off, ver4_ple_row_b);
        std::memcpy(live->second->vir, (const uint8_t *) ple->second->vir + off, ver4_ple_row_b);
        flush_range(live->second, live->second->vir, ver4_ple_row_b);
    }
    // Advance the QSA indexer's raw-tail scratch.  The next segment starts at
    // next_c0, so it reads this page's tail when compressing completed
    // 4-token blocks.  The live committed qsa_raw_tail stays untouched.
    auto tails = ver4_scratch.find("qsa_tail_rows_out");
    if (ver4_qsa_tail_chain && ver4_tail_row_b > 0 && ver4_qsa_tail_chain_b > 0 &&
        tails != ver4_scratch.end()) {
        const size_t page = (size_t) (next_c0 / PAGE);
        const size_t src_off = (size_t) row * ver4_tail_row_b;
        const size_t dst_off = page * ver4_tail_row_b;
        if (dst_off + ver4_tail_row_b <= ver4_qsa_tail_chain_b) {
            invalidate_range(tails->second, (uint8_t *) tails->second->vir + src_off, ver4_tail_row_b);
            std::memcpy((uint8_t *) ver4_qsa_tail_chain->vir + dst_off,
                        (const uint8_t *) tails->second->vir + src_off, ver4_tail_row_b);
            flush_range(ver4_qsa_tail_chain,
                        (uint8_t *) ver4_qsa_tail_chain->vir + dst_off, ver4_tail_row_b);
        }
    }
}

// One small-row verify call covering logical rows [base, base+nseg).  The
// kernel itself always processes ver4_rows rows; rows past nseg are padded with
// the last valid position/seed and write into spare global slots that no
// rewind can reach.  Snapshot/PLE/tail outputs are redirected to the global
// row banks so verify_rewind(accept) indexes the logical row directly.
void qwen4exp::run_verify4_segment(int64_t c0_seg, int src_row, int nseg, int base,
                                   const int32_t * positions, bool mrope) {
    GGML_ASSERT(nseg >= 1 && nseg <= ver4_rows);
    std::array<int32_t, 8> pos_pad{};
    for (int row_idx = 0; row_idx < ver4_rows; ++row_idx) {
        pos_pad[(size_t) row_idx] = positions[std::min(row_idx, nseg - 1)];
    }
    fill_dynamic(false, c0_seg, ver4_rows, pos_pad.data(), nullptr, mrope, false,
                 src_row, nullptr, true, nseg);
    if (dyn_ver.count("state_active")) {
        const float active = qwen4exp_state::state_active(c0_seg);
        std::memcpy(dyn_ver.at("state_active")->vir, &active, sizeof(active));
        flush_range(dyn_ver.at("state_active"), dyn_ver.at("state_active")->vir, sizeof(active));
    }

    float * seed = (float *) ver4_res[0]->vir;
    const size_t row_elems = (size_t) branches * (size_t) hidden;
    for (int row_idx = 0; row_idx < ver4_rows; ++row_idx) {
        const int src_r = src_row + std::min(row_idx, nseg - 1);
        const ggml_bf16_t * src_ptr = xb.data() + (size_t) src_r * row_elems;
        float * dst_ptr = seed + (size_t) row_idx * row_elems;
        for (size_t col = 0; col < row_elems; ++col) {
            dst_ptr[col] = ggml_bf16_to_fp32(src_ptr[col]);
        }
    }
    flush_range(ver4_res[0], seed, ver4_res_b);

    if (ver4_slot_gdn_state >= 0) {
        const auto & c = state_dec.at("gdn_state");
        ver4_loop_in[(size_t) ver4_slot_gdn_state].phyAddr = c->phy;
        ver4_loop_in[(size_t) ver4_slot_gdn_state].pVirAddr = c->vir;
    }
    if (ver4_slot_gdn_conv >= 0) {
        const auto & c = state_dec.at("gdn_conv");
        ver4_loop_in[(size_t) ver4_slot_gdn_conv].phyAddr = c->phy;
        ver4_loop_in[(size_t) ver4_slot_gdn_conv].pVirAddr = c->vir;
    }
    for (int row_slot = 0; row_slot < ver4_rows; ++row_slot) {
        const int grow = base + row_slot;
        if (ver4_slot_gdn_state_row[row_slot] >= 0) {
            const auto & c = ver4_gdn_state_rows[grow];
            ver4_loop_in[(size_t) ver4_slot_gdn_state_row[row_slot]].phyAddr = c->phy;
            ver4_loop_in[(size_t) ver4_slot_gdn_state_row[row_slot]].pVirAddr = c->vir;
        }
        if (ver4_slot_gdn_conv_row[row_slot] >= 0) {
            const auto & c = ver4_gdn_conv_rows[grow];
            ver4_loop_in[(size_t) ver4_slot_gdn_conv_row[row_slot]].phyAddr = c->phy;
            ver4_loop_in[(size_t) ver4_slot_gdn_conv_row[row_slot]].pVirAddr = c->vir;
        }
    }
    auto point_rows_out = [&](int slot, const char * name, size_t row_b) {
        if (slot < 0 || row_b == 0) {
            return;
        }
        auto it = ver4_scratch.find(name);
        if (it == ver4_scratch.end()) {
            return;
        }
        const size_t off = (size_t) base * row_b;
        const uint64_t bytes = (uint64_t) row_b * (uint64_t) ver4_rows;
        ver4_loop_in[(size_t) slot] = axera_io(it->second.get(),
                                               (uint8_t *) it->second->vir + off, bytes);
    };
    point_rows_out(ver4_slot_ple_rows_out, "ple_state_rows_out", ver4_ple_row_b);
    point_rows_out(ver4_slot_tail_rows_out, "qsa_tail_rows_out", ver4_tail_row_b);

    {
        axera_timer tloop("qwen4exp ver_loop40");
        gdn_pend_prepare();
        ver4_loop_k->run(ver4_loop_in, ver4_loop_out, "qwen4exp ver_loop40");
        gdn_pend_after();
    }
    {
        axera_timer thead(df7_prof_gen ? "qwen4exp ver_head_dec" : nullptr);
        ver4_head_k->run(ver4_head_in, ver4_head_out, "qwen4exp ver_head");
    }

    // Export taps for this segment's valid rows to the matching graph rows.
    export_ver4_taps_at(nseg, 0, base);

    if (ver4_segmented) {
        const size_t row_b = (size_t) vocab * sizeof(float);
        invalidate_range(ver4_logits, ver4_logits->vir, ver4_logits_b);
        std::memcpy((uint8_t *) ver4_batch_logits->vir + (size_t) base * row_b,
                    ver4_logits->vir, (size_t) nseg * row_b);
        flush_range(ver4_batch_logits, (uint8_t *) ver4_batch_logits->vir + (size_t) base * row_b,
                    (size_t) nseg * row_b);
        if (ver4_head_has_argmax) {
            invalidate_range(ver4_top_ids, ver4_top_ids->vir, ver4_top_ids_b);
            invalidate_range(ver4_top_vals, ver4_top_vals->vir, ver4_top_vals_b);
            std::memcpy((int32_t *) ver4_batch_top_ids->vir + base, ver4_top_ids->vir,
                        (size_t) nseg * sizeof(int32_t));
            std::memcpy((float *) ver4_batch_top_vals->vir + base, ver4_top_vals->vir,
                        (size_t) nseg * sizeof(float));
            flush_range(ver4_batch_top_ids, (uint8_t *) ver4_batch_top_ids->vir + (size_t) base * sizeof(int32_t),
                        (size_t) nseg * sizeof(int32_t));
            flush_range(ver4_batch_top_vals, (uint8_t *) ver4_batch_top_vals->vir + (size_t) base * sizeof(float),
                        (size_t) nseg * sizeof(float));
        }
    }
}

void qwen4exp::run_verify4_loop40(int64_t c0, int src_row, int n_valid, const int32_t * positions,
                                  const int32_t * pos4, bool mrope) {
    GGML_ASSERT(has_ver4_loop40 && n_valid >= 1 && n_valid <= ver4_batch_rows);
    if (ver4_segmented) {
        // Give the QSA indexer a scratch copy of the committed raw tail; the
        // live buffer is restored by verify_rewind and must not see speculative
        // rows.  Each segment then advances the scratch copy.
        if (ver4_slot_qsa_raw_tail >= 0 && ver4_qsa_tail_chain) {
            auto live = state_dec.find("qsa_raw_tail");
            if (live != state_dec.end()) {
                invalidate_range(live->second, live->second->vir, ver4_qsa_tail_chain_b);
                std::memcpy(ver4_qsa_tail_chain->vir, live->second->vir, ver4_qsa_tail_chain_b);
                flush_range(ver4_qsa_tail_chain, ver4_qsa_tail_chain->vir, ver4_qsa_tail_chain_b);
            }
            ver4_loop_in[(size_t) ver4_slot_qsa_raw_tail].phyAddr = ver4_qsa_tail_chain->phy;
            ver4_loop_in[(size_t) ver4_slot_qsa_raw_tail].pVirAddr = ver4_qsa_tail_chain->vir;
        }
        dflash_rowdec_compare(c0, src_row, 0, nullptr, true);
        for (int base = 0; base < n_valid; base += ver4_rows) {
            const int nseg = std::min(ver4_rows, n_valid - base);
            if (base > 0) {
                verify4_chain_state(base - 1, c0 + base);
            }
            run_verify4_segment(c0 + base, src_row + base, nseg, base, positions + base, mrope);
        }
        dflash_rowdec_compare(c0, src_row, n_valid, positions);
        ver_c0 = c0;
        ver_rows = n_valid;
        ver_pending = true;
        ver_fused_mode = true;
        return;
    }

    // Single-call path: byte-for-byte the pre-segmentation behaviour.
    std::array<int32_t, 8> pos_pad{};
    for (int row_idx = 0; row_idx < ver4_rows; ++row_idx) {
        pos_pad[(size_t) row_idx] = positions[std::min(row_idx, n_valid - 1)];
    }
    fill_dynamic(false, c0, ver4_rows, pos_pad.data(), pos4, mrope, false, src_row, nullptr, true, n_valid);
    if (dyn_ver.count("state_active")) {
        axera_timer ta(df7_prof_gen ? "df7 ver prep: state_active" : nullptr);
        const float active = qwen4exp_state::state_active(c0);
        memcpy(dyn_ver.at("state_active")->vir, &active, sizeof(active));
        flush_range(dyn_ver.at("state_active"), dyn_ver.at("state_active")->vir, sizeof(active));
    }

    float * seed = (float *) ver4_res[0]->vir;
    const size_t row_elems = (size_t) branches * (size_t) hidden;
    {
        axera_timer ts(df7_prof_gen ? "df7 ver prep: residual seed" : nullptr);
        for (int row_idx = 0; row_idx < ver4_rows; ++row_idx) {
            const int src_r = src_row + std::min(row_idx, n_valid - 1);
            const ggml_bf16_t * src_ptr = xb.data() + (size_t) src_r * row_elems;
            float * dst_ptr = seed + (size_t) row_idx * row_elems;
            for (size_t col = 0; col < row_elems; ++col) {
                dst_ptr[col] = ggml_bf16_to_fp32(src_ptr[col]);
            }
        }
        flush_range(ver4_res[0], seed, ver4_res_b);
    }

    {
        axera_timer tb(df7_prof_gen ? "df7 ver prep: bind io" : nullptr);
        if (ver4_slot_gdn_state >= 0) {
            const auto & c = state_dec.at("gdn_state");
            ver4_loop_in[(size_t) ver4_slot_gdn_state].phyAddr = c->phy;
            ver4_loop_in[(size_t) ver4_slot_gdn_state].pVirAddr = c->vir;
        }
        if (ver4_slot_gdn_conv >= 0) {
            const auto & c = state_dec.at("gdn_conv");
            ver4_loop_in[(size_t) ver4_slot_gdn_conv].phyAddr = c->phy;
            ver4_loop_in[(size_t) ver4_slot_gdn_conv].pVirAddr = c->vir;
        }
        for (int row_slot = 0; row_slot < ver4_rows; ++row_slot) {
            if (ver4_slot_gdn_state_row[row_slot] >= 0) {
                const auto & c = ver4_gdn_state_rows[row_slot];
                ver4_loop_in[(size_t) ver4_slot_gdn_state_row[row_slot]].phyAddr = c->phy;
                ver4_loop_in[(size_t) ver4_slot_gdn_state_row[row_slot]].pVirAddr = c->vir;
            }
            if (ver4_slot_gdn_conv_row[row_slot] >= 0) {
                const auto & c = ver4_gdn_conv_rows[row_slot];
                ver4_loop_in[(size_t) ver4_slot_gdn_conv_row[row_slot]].phyAddr = c->phy;
                ver4_loop_in[(size_t) ver4_slot_gdn_conv_row[row_slot]].pVirAddr = c->vir;
            }
        }
        if (ver4_slot_ple_rows_out >= 0) {
            auto it = ver4_scratch.find("ple_state_rows_out");
            if (it != ver4_scratch.end()) {
                ver4_loop_in[(size_t) ver4_slot_ple_rows_out] =
                    axera_io(it->second, (size_t) ver4_rows * ver4_ple_row_b);
            }
        }
        if (ver4_slot_tail_rows_out >= 0) {
            auto it = ver4_scratch.find("qsa_tail_rows_out");
            if (it != ver4_scratch.end()) {
                ver4_loop_in[(size_t) ver4_slot_tail_rows_out] =
                    axera_io(it->second, (size_t) ver4_rows * ver4_tail_row_b);
            }
        }
    }
    {
        axera_timer tr(df7_prof_gen ? "df7 ver prep: rowdec snapshot" : nullptr);
        dflash_rowdec_compare(c0, src_row, 0, nullptr, true);
    }
    {
        axera_timer tloop(df7_prof_gen ? "df7 ver kernel: loop submit-return" : nullptr);
        gdn_pend_prepare();
        ver4_loop_k->run(ver4_loop_in, ver4_loop_out, "qwen4exp ver_loop40");
        gdn_pend_after();
    }
    {
        axera_timer tgap(df7_prof_gen ? "df7 ver host: loop-to-head gap" : nullptr);
    }
    {
        axera_timer thead(df7_prof_gen ? "df7 ver kernel: head submit-return" : nullptr);
        ver4_head_k->run(ver4_head_in, ver4_head_out, "qwen4exp ver_head");
    }

    // Single-call mode also exports its taps here so compute() is identical
    // for both paths; export_ver4_taps() is a no-op outside DFlash.
    {
        axera_timer ttap(df7_prof_gen ? "df7 ver readback: tap export" : nullptr);
        export_ver4_taps(n_valid);
    }
    {
        axera_timer trc(df7_prof_gen ? "df7 ver readback: rowdec compare" : nullptr);
        dflash_rowdec_compare(c0, src_row, n_valid, positions);
    }

    {
        axera_timer tf(df7_prof_gen ? "df7 ver host: pending flags" : nullptr);
        ver_c0 = c0;
        ver_rows = n_valid;
        ver_pending = true;
        ver_fused_mode = true;
    }
}

static void run_post_logits(ggml_cgraph * g, const ggml_tensor * head) {
    if (!head || g->n_nodes <= 0 || g->nodes[g->n_nodes - 1] == head) {
        return;
    }
    int il = -1;
    for (int i = 0; i < g->n_nodes; ++i) {
        if (g->nodes[i] == head) {
            il = i;
        }
    }
    if (il < 0 || il + 1 >= g->n_nodes) {
        return;
    }
    int i0 = il + 1;
    for (int i = il + 1; i < g->n_nodes; ++i) {
        ggml_tensor * n = g->nodes[i];
        if (n->op == GGML_OP_TOP_K && n->src[0]->type == GGML_TYPE_F32 && n->type == GGML_TYPE_I32 &&
            (n->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            cpu_compute(g, g->nodes + i0, i - i0, "sampler (cpu)");
            axera_timer tk("sampler: top_k (host)");
            top_k_rows(n);
            i0 = i + 1;
        } else if (n->op == GGML_OP_PAD && i == i0 && pad_rows(n)) {
            i0 = i + 1;
        }
    }
    cpu_compute(g, g->nodes + i0, g->n_nodes - i0, "sampler (cpu)");
}

void qwen4exp::enqueue_ple_prefetch_tail(const std::vector<int64_t> & tail) {
    if (!ple_data || !ple_table || !ple_q8.empty() || ple_row_bytes <= 0 || tail.empty()) {
        return;
    }
    const size_t total_bytes = ggml_nbytes(ple_table);
    const size_t pg = ple_page_size > 0 ? ple_page_size : (size_t) sysconf(_SC_PAGESIZE);
    if (total_bytes == 0 || pg == 0) {
        return;
    }
    const int heads = (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    if (heads <= 0) {
        return;
    }
    std::array<int64_t, 8> ctx{};
    const int n_sz = std::min<int>(ngram.ngram_size, (int) ctx.size());
    const int64_t last_idx = (int64_t) tail.size() - 1;
    ctx[0] = tail[(size_t) last_idx];
    bool cut = false;
    for (int step = 1; step < n_sz; ++step) {
        const int64_t src_idx = last_idx - step;
        const int64_t tok_val = (src_idx < 0 || cut) ? ngram.eos : tail[(size_t) src_idx];
        if (src_idx < 0 || tok_val == ngram.eos) {
            cut = true;
        }
        ctx[(size_t) step] = cut ? ngram.eos : tok_val;
    }
    std::vector<ple_pref_range> ranges;
    ranges.reserve((size_t) heads);
    const uint64_t mask = ~0ull;
    for (int ng = 2; ng <= n_sz; ++ng) {
        uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) ngram.mult[0];
        for (int pos_j = 1; pos_j < ng; ++pos_j) {
            mixed ^= ((uint64_t) ctx[(size_t) pos_j] * (uint64_t) ngram.mult[(size_t) pos_j]) & mask;
        }
        const int base = (ng - 2) * ngram.heads_per_ngram;
        for (int head_i = 0; head_i < ngram.heads_per_ngram; ++head_i) {
            const int hi = base + head_i;
            const int64_t row = ngram.offsets[hi] + (int64_t) (mixed % (uint64_t) ngram.sizes[hi]);
            if (row < 0 || row >= ple_table->ne[1]) {
                continue;
            }
            const size_t off = (size_t) row * (size_t) ple_row_bytes;
            const size_t pg_off = (off / pg) * pg;
            const size_t pg_end = std::min<size_t>(((off + (size_t) ple_row_bytes + pg - 1) / pg) * pg, total_bytes);
            if (pg_end > pg_off) {
                ranges.push_back({ pg_off, pg_end - pg_off });
            }
        }
    }
    if (ranges.empty()) {
        return;
    }
    if (!ple_pref_started) {
        ple_pref_started = true;
        ple_pref_thr = std::thread([this] {
            std::vector<ple_pref_range> batch;
            batch.reserve(96);
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(ple_pref_mu);
                    ple_pref_cv.wait(lk, [&] { return ple_pref_stop || !ple_pref_q.empty(); });
                    if (ple_pref_stop) {
                        break;
                    }
                    while (!ple_pref_q.empty()) {
                        batch.push_back(ple_pref_q.front());
                        ple_pref_q.pop_front();
                    }
                }
                for (const ple_pref_range & rng : batch) {
                    (void) madvise((void *) (ple_data + rng.off), rng.bytes, MADV_WILLNEED);
                }
                batch.clear();
            }
        });
    }
    {
        std::lock_guard<std::mutex> lk(ple_pref_mu);
        for (const ple_pref_range & rng : ranges) {
            ple_pref_q.push_back(rng);
        }
    }
    ple_pref_cv.notify_one();
}

ggml_status qwen4exp::compute_mtp(ggml_cgraph * g) {
    gdn_pend_flush();
    if (!inited || dummy_active()) {
        const char * mtp_env = std::getenv("GGML_AXERA_Q4E_MTP");
        const bool mtp_on = !mtp_env || !*mtp_env || std::atoi(mtp_env) != 0;
        if (mtp_on && man.has("mtp_block") && man.has("mtp_head")) {
            ggml_tensor * rlogits = names.find("result_output");
            if (rlogits && rlogits->data && (rlogits->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                std::memset(rlogits->data, 0, ggml_nbytes(rlogits));
                if (ggml_backend_buffer_is_axera(rlogits->buffer)) {
                    auto * dctx = (ggml_backend_axera_buffer_context *) rlogits->buffer->context;
                    dctx->flush(rlogits->data, ggml_nbytes(rlogits));
                    dctx->clean_p     = rlogits->data;
                    dctx->clean_n     = ggml_nbytes(rlogits);
                    dctx->clean_epoch = axera_graph_epoch;
                }
                run_post_logits(g, rlogits);
            }
            return GGML_STATUS_SUCCESS;
        }
    }
    if (inited && !mtp_ready) {
        ensure_mtp_ready();
    }
    if (!has_mtp) {
        GGML_LOG_ERROR("axera qwen4exp: MTP graph received, but manifest has no mtp_block/mtp_head roles\n");
        return GGML_STATUS_FAILED;
    }
    ggml_tensor * hin   = names.find("mtp_h_input");
    ggml_tensor * pos   = names.find("inp_pos");
    ggml_tensor * kidx  = names.find("attn_inp_k_idxs");
    ggml_tensor * kqm   = names.find("attn_inp_kq_mask");
    ggml_tensor * rlogits = names.find("result_output");
    ggml_tensor * out_ids = names.find("inp_out_ids");
    ggml_tensor * itok  = names.find("inp_tokens");
    const ggml_tensor * tok_embd_node = nullptr;
    int mtp_layer = n_layers;
    for (int node_idx = 0; node_idx < g->n_nodes; ++node_idx) {
        const char * node_name = g->nodes[node_idx]->name;
        if (strncmp(node_name, "mtp_tok_embd-", 13) == 0) {
            mtp_layer = std::atoi(node_name + 13);
            tok_embd_node = g->nodes[node_idx];
            if (!itok && tok_embd_node->op == GGML_OP_GET_ROWS &&
                tok_embd_node->src[1] && tok_embd_node->src[1]->type == GGML_TYPE_I32) {
                itok = tok_embd_node->src[1];
            }
            break;
        }
    }
    ggml_tensor * hn = names.find("h_nextn-" + std::to_string(mtp_layer));
    if (!hn) {
        hn = names.find("h_nextn");
    }
    if (!hin || !pos || !kidx || !kqm) {
        GGML_LOG_ERROR("axera qwen4exp: MTP graph missing required inputs (hin=%d pos=%d kidx=%d kqm=%d)\n",
                       !!hin, !!pos, !!kidx, !!kqm);
        return GGML_STATUS_FAILED;
    }
    const int T = (int) hin->ne[1];
    GGML_ASSERT(hin->type == GGML_TYPE_F32 && hin->ne[0] == (int64_t) branches * hidden);
    const kv_view kv(kidx, kqm, context, PAGE);
    auto cell_of = [&](int row_idx) -> int64_t {
        const int64_t cell_pos = kv.cell_of(row_idx);
        if (cell_pos < 0 || cell_pos >= context) {
            GGML_ABORT("axera qwen4exp: MTP row %d cell %lld outside [0,%lld)\n",
                       row_idx, (long long) cell_pos, (long long) context);
        }
        return cell_pos;
    };

    mtp_spec_active = true;
    const int64_t c0 = cell_of(0);
    if (c0 == 0) {
        reset_mtp_state();
        mtp_base_pos = 0;
    }

    const int32_t * pos_data = (const int32_t *) pos->data;
    auto pos_of_row = [&](int row_idx) -> int32_t {
        return pos_data[row_idx];
    };

    const kernel & blk = man.get("mtp_block");
    const kernel & hd  = man.get("mtp_head");

    auto fill_mtp_step_dyn = [&](int64_t target_cell, int32_t linear_pos) {
        const int64_t cell_pos = ensure_mtp_window(target_cell, 1);
        if ((int64_t) mtp_pos_hist.size() < (cell_pos + 1) * 4) {
            mtp_pos_hist.resize((size_t) (cell_pos + 1) * 4, 0);
        }
        for (int axis = 0; axis < 4; ++axis) {
            mtp_pos_hist[(size_t) cell_pos * 4 + (size_t) axis] = linear_pos;
        }
        const qwen4exp_state::decode_scalars sc = qwen4exp_state::scalars(cell_pos, 1, index_compress);
        const int32_t cbb = std::max<int32_t>(sc.cos_block_base - 1, 0);
        const int32_t pos_val = (int32_t) cell_pos;
        auto put_i32 = [&](const char * name, const void * src_ptr, size_t nbytes) {
            auto it = mtp_dyn.find(name);
            if (it != mtp_dyn.end()) {
                memcpy(it->second->vir, src_ptr, nbytes);
                flush_range(it->second, it->second->vir, nbytes);
            }
        };
        put_i32("positions", &pos_val, sizeof(pos_val));
        put_i32("prefix", &sc.prefix, sizeof(sc.prefix));
        put_i32("kv_length", &sc.kv_length, sizeof(sc.kv_length));
        put_i32("query_count", &sc.query_count, sizeof(sc.query_count));
        put_i32("cache_location", sc.cache_location, sizeof(sc.cache_location));
        put_i32("cos_block_base", &cbb, sizeof(cbb));

        const int64_t rope_lim = std::max<int64_t>(1, rope_context);
        const int64_t rope_pos = std::clamp<int64_t>(linear_pos, 0, rope_lim - 1);
        const int64_t base_off = mtp_base_pos > 0 ? mtp_base_pos : 0;
        auto put_bf16_row = [&](const axera_cmm & dst, size_t row_slot, const float * src_f32) {
            ggml_bf16_t * dst_bf16 = (ggml_bf16_t *) dst->vir + row_slot * (size_t) rotary;
            for (int col = 0; col < rotary; ++col) {
                dst_bf16[col] = ggml_fp32_to_bf16(src_f32[col]);
            }
        };
        put_bf16_row(mtp_dyn.at("q_cos"), 0, rope_cos + (size_t) rope_pos * (size_t) rotary);
        put_bf16_row(mtp_dyn.at("q_sin"), 0, rope_sin + (size_t) rope_pos * (size_t) rotary);
        for (int slot = 0; slot < 4; ++slot) {
            const int64_t idx_pos = std::clamp<int64_t>(base_off + (int64_t) index_compress * ((int64_t) cbb + slot), 0, rope_lim - 1);
            put_bf16_row(mtp_dyn.at("index_cos"), (size_t) slot, rope_cos + (size_t) idx_pos * (size_t) rotary);
            put_bf16_row(mtp_dyn.at("index_sin"), (size_t) slot, rope_sin + (size_t) idx_pos * (size_t) rotary);
        }
        for (const char * nm : { "q_cos", "q_sin", "index_cos", "index_sin" }) {
            flush_range(mtp_dyn.at(nm), mtp_dyn.at(nm)->vir, mtp_dyn_b.at(nm));
        }
    };

    auto run_mtp_block_io = [&](int h_in_slot, int h_out_slot) {
        std::vector<AX_ENGINE_IO_BUFFER_T> in_bufs, out_bufs;
        in_bufs.reserve(blk.desc->in.size());
        for (const io_desc & d : blk.desc->in) {
            if (d.name == "h_in") {
                in_bufs.push_back(axera_io(mtp_h[h_in_slot], d.bytes));
            } else if (d.name == "e_in") {
                in_bufs.push_back(axera_io(mtp_e_in, d.bytes));
            } else if (mtp_state.count(d.name)) {
                in_bufs.push_back(axera_io(mtp_state.at(d.name), d.bytes));
            } else if (mtp_dyn.count(d.name)) {
                in_bufs.push_back(axera_io(mtp_dyn.at(d.name), d.bytes));
            } else {
                in_bufs.push_back(axera_io(mtp_weights.at(d.name), d.bytes));
            }
        }
        for (const io_desc & d : blk.desc->out) {
            out_bufs.push_back(axera_io(mtp_h[h_out_slot], d.bytes));
        }
        axera_timer tb("qwen4exp mtp_block");
        blk.run(in_bufs, out_bufs, "qwen4exp mtp_block");
    };

    auto run_mtp_head_io = [&](int h_slot, int32_t & best_id, float & best_val, float * copy_logits_to) {
        std::vector<AX_ENGINE_IO_BUFFER_T> in_bufs, out_bufs;
        in_bufs.reserve(hd.desc->in.size());
        for (const io_desc & d : hd.desc->in) {
            if (d.name == "res_in") {
                in_bufs.push_back(axera_io(mtp_h[h_slot], d.bytes));
            } else if (d.name == "mixed") {
                in_bufs.push_back(axera_io(mtp_head_mixed, d.bytes));
            } else {
                in_bufs.push_back(axera_io(mtp_weights.at(d.name), d.bytes));
            }
        }
        for (const io_desc & d : hd.desc->out) {
            if (d.name == "logits") {
                out_bufs.push_back(axera_io(mtp_logits, d.bytes));
            } else if (d.name == "top_ids" && mtp_head_has_argmax) {
                out_bufs.push_back(axera_io(mtp_top_ids, d.bytes));
            } else if (d.name == "top_vals" && mtp_head_has_argmax) {
                out_bufs.push_back(axera_io(mtp_top_vals, d.bytes));
            } else {
                GGML_ABORT("axera qwen4exp: mtp_head unexpected output %s\n", d.name.c_str());
            }
        }
        {
            axera_timer th("qwen4exp mtp_head");
            hd.run(in_bufs, out_bufs, "qwen4exp mtp_head");
        }
        if (mtp_head_has_argmax && copy_logits_to == nullptr) {
            invalidate_range(mtp_top_ids, mtp_top_ids->vir, mtp_top_ids_b);
            invalidate_range(mtp_top_vals, mtp_top_vals->vir, mtp_top_vals_b);
            best_id  = *(const int32_t *) mtp_top_ids->vir;
            best_val = *(const float *) mtp_top_vals->vir;
            return;
        }
        invalidate_range(mtp_logits, mtp_logits->vir, mtp_logits_b);
        const float * logits_ptr = (const float *) mtp_logits->vir;
        constexpr int CHUNKS = 8;
        std::array<int32_t, CHUNKS> c_arg{};
        std::array<float, CHUNKS>   c_val{};
        const int chunk_sz = (vocab + CHUNKS - 1) / CHUNKS;
        axera_host_pool().run(CHUNKS, [&](int64_t ci) {
            const int lo = (int) ci * chunk_sz;
            const int hi = std::min(vocab, lo + chunk_sz);
            if (lo >= hi) {
                c_arg[(size_t) ci] = 0;
                c_val[(size_t) ci] = -INFINITY;
                return;
            }
            int32_t best_i = lo;
            float best_v = logits_ptr[lo];
            for (int tok_idx = lo + 1; tok_idx < hi; ++tok_idx) {
                if (logits_ptr[tok_idx] > best_v) {
                    best_v = logits_ptr[tok_idx];
                    best_i = tok_idx;
                }
            }
            c_arg[(size_t) ci] = best_i;
            c_val[(size_t) ci] = best_v;
        });
        int32_t arg = c_arg[0];
        float vmax = c_val[0];
        for (int ci = 1; ci < CHUNKS; ++ci) {
            if (c_val[(size_t) ci] > vmax) {
                vmax = c_val[(size_t) ci];
                arg = c_arg[(size_t) ci];
            }
        }
        best_id = arg;
        best_val = vmax;
        if (copy_logits_to) {
            memcpy(copy_logits_to, logits_ptr, (size_t) vocab * sizeof(float));
        }
    };

    auto load_tok_bf16 = [&](int32_t tok_id) {
        GGML_ASSERT(tok_id >= 0 && tok_id < vocab);
        q8_row(tok_data + (size_t) tok_id * (size_t) tok_row_bytes, hidden, (ggml_bf16_t *) mtp_e_in->vir);
        flush_range(mtp_e_in, mtp_e_in->vir, mtp_e_b);
    };

    const int chain_n = std::getenv("GGML_AXERA_MTP_CHAIN") && std::atoi(std::getenv("GGML_AXERA_MTP_CHAIN")) == 0
        ? 0 : axera::argmax_chain_n();
    const bool want_logits = rlogits && (rlogits->flags & GGML_TENSOR_FLAG_COMPUTE) && rlogits->data != nullptr;

    if (chain_n >= 2 && chain_n <= 4 && T >= chain_n && want_logits && itok && itok->data) {
        axera_timer tc("qwen4exp mtp_chain");
        static const bool mtp_ple_prefetch = [] {
            const char * env = std::getenv("GGML_AXERA_Q4E_MTP_PREFETCH");
            return !env || !*env || std::atoi(env) != 0;
        }();
        std::array<int32_t, 4> cid{};
        std::array<float, 4>   clv{};
        const int32_t first_id = ((const int32_t *) itok->data)[0];
        std::vector<int64_t> pref_tail;
        if (mtp_ple_prefetch && ngram.ngram_size >= 2) {
            const int64_t c0_mtp = cell_of(0);
            const int hist_need = ngram.ngram_size - 1;
            pref_tail.reserve((size_t) hist_need + (size_t) chain_n + 1);
            for (int offset = hist_need; offset >= 1; --offset) {
                const int64_t src_idx = c0_mtp - offset;
                if (src_idx >= 0 && src_idx < (int64_t) tok_hist.size()) {
                    pref_tail.push_back(tok_hist[(size_t) src_idx]);
                } else {
                    pref_tail.push_back(ngram.eos);
                }
            }
            pref_tail.push_back(first_id);
            enqueue_ple_prefetch_tail(pref_tail);
        }
        load_tok_bf16(first_id);
        memcpy(mtp_h[0]->vir, hin->data, mtp_h_b);
        flush_range(mtp_h[0], mtp_h[0]->vir, mtp_h_b);
        const bool chain_hn = hn && hn->data != nullptr && (hn->flags & GGML_TENSOR_FLAG_COMPUTE);
        int cur_in = 0;
        for (int step = 0; step < chain_n; ++step) {
            const int64_t step_cell = cell_of(step);
            const int32_t step_pos  = pos_of_row(step);
            fill_mtp_step_dyn(step_cell, step_pos);
            const int cur_out = cur_in ^ 1;
            if (has_mtp_step) {
                const kernel & stp = man.get("mtp_step");
                std::vector<AX_ENGINE_IO_BUFFER_T> in_bufs, out_bufs;
                in_bufs.reserve(stp.desc->in.size());
                for (const io_desc & d : stp.desc->in) {
                    if (d.name == "h_in") {
                        in_bufs.push_back(axera_io(mtp_h[cur_in], d.bytes));
                    } else if (d.name == "e_in") {
                        in_bufs.push_back(axera_io(mtp_e_in, d.bytes));
                    } else if (mtp_state.count(d.name)) {
                        in_bufs.push_back(axera_io(mtp_state.at(d.name), d.bytes));
                    } else if (mtp_dyn.count(d.name)) {
                        in_bufs.push_back(axera_io(mtp_dyn.at(d.name), d.bytes));
                    } else {
                        in_bufs.push_back(axera_io(mtp_weights.at(d.name), d.bytes));
                    }
                }
                for (const io_desc & d : stp.desc->out) {
                    if (d.name == "h_nextn") {
                        out_bufs.push_back(axera_io(mtp_h[cur_out], d.bytes));
                    } else if (d.name == "top_ids") {
                        out_bufs.push_back(axera_io(mtp_top_ids, d.bytes));
                    } else if (d.name == "top_vals") {
                        out_bufs.push_back(axera_io(mtp_top_vals, d.bytes));
                    }
                }
                {
                    axera_timer ts("qwen4exp mtp_step");
                    stp.run(in_bufs, out_bufs, "qwen4exp mtp_step");
                }
                invalidate_range(mtp_top_ids, mtp_top_ids->vir, sizeof(int32_t));
                invalidate_range(mtp_top_vals, mtp_top_vals->vir, sizeof(float));
                cid[(size_t) step] = *(const int32_t *) mtp_top_ids->vir;
                clv[(size_t) step] = *(const float *) mtp_top_vals->vir;
            } else {
                run_mtp_block_io(cur_in, cur_out);
                run_mtp_head_io(cur_out, cid[(size_t) step], clv[(size_t) step], nullptr);
            }
            if (mtp_ple_prefetch && !pref_tail.empty()) {
                pref_tail.push_back(cid[(size_t) step]);
                enqueue_ple_prefetch_tail(pref_tail);
            }
            if (chain_hn && step < hn->ne[1]) {
                invalidate_range(mtp_h[cur_out], mtp_h[cur_out]->vir, mtp_h_b);
                uint8_t * hn_dst = (uint8_t *) hn->data + (size_t) step * hn->nb[1];
                memcpy(hn_dst, mtp_h[cur_out]->vir, mtp_h_b);
            }
            if (step + 1 < chain_n) {
                load_tok_bf16(cid[(size_t) step]);
            }
            cur_in = cur_out;
            mtp_cell = step_cell + 1;
        }
        if (chain_hn && ggml_backend_buffer_is_axera(hn->buffer)) {
            auto * dctx = (ggml_backend_axera_buffer_context *) hn->buffer->context;
            dctx->flush(hn->data, ggml_nbytes(hn));
            dctx->clean_p     = hn->data;
            dctx->clean_n     = ggml_nbytes(hn);
            dctx->clean_epoch = axera_graph_epoch;
        }
        axera::argmax_chain_publish(cid.data(), clv.data(), chain_n);
        if (ggml_backend_buffer_is_axera(rlogits->buffer)) {
            auto * dctx = (ggml_backend_axera_buffer_context *) rlogits->buffer->context;
            dctx->clean_p     = rlogits->data;
            dctx->clean_n     = ggml_nbytes(rlogits);
            dctx->clean_epoch = axera_graph_epoch;
        }
        return GGML_STATUS_SUCCESS;
    }

    axera_timer tm("qwen4exp mtp_steps");
    std::vector<int> row_to_out((size_t) T, -1);
    if (want_logits) {
        if (out_ids && out_ids->data) {
            const int n_out = (int) out_ids->ne[0];
            const int32_t * ids_ptr = (const int32_t *) out_ids->data;
            for (int out_idx = 0; out_idx < n_out; ++out_idx) {
                const int row_idx = ids_ptr[out_idx];
                if (row_idx >= 0 && row_idx < T) {
                    row_to_out[(size_t) row_idx] = out_idx;
                }
            }
        } else {
            const int n_out = std::min(T, (int) rlogits->ne[1]);
            for (int out_idx = 0; out_idx < n_out; ++out_idx) {
                row_to_out[(size_t) out_idx] = out_idx;
            }
        }
    }
    const bool want_hn = hn && hn->data != nullptr && (hn->flags & GGML_TENSOR_FLAG_COMPUTE);
    const bool hn_masked = want_hn && hn->ne[1] != T;

    for (int row_idx = 0; row_idx < T; ++row_idx) {
        const int64_t step_cell = cell_of(row_idx);
        const int32_t step_pos  = pos_of_row(row_idx);
        fill_mtp_step_dyn(step_cell, step_pos);
        if (itok && itok->data) {
            load_tok_bf16(((const int32_t *) itok->data)[row_idx]);
        } else if (tok_embd_node && tok_embd_node->data) {
            const float * emb_f32 = (const float *) ((const uint8_t *) tok_embd_node->data + (size_t) row_idx * tok_embd_node->nb[1]);
            ggml_fp32_to_bf16_row(emb_f32, (ggml_bf16_t *) mtp_e_in->vir, hidden);
            flush_range(mtp_e_in, mtp_e_in->vir, mtp_e_b);
        } else {
            GGML_ABORT("axera qwen4exp: MTP step has neither inp_tokens nor mtp_tok_embd data\n");
        }
        const uint8_t * h_src = (const uint8_t *) hin->data + (size_t) row_idx * hin->nb[1];
        memcpy(mtp_h[0]->vir, h_src, mtp_h_b);
        flush_range(mtp_h[0], mtp_h[0]->vir, mtp_h_b);
        run_mtp_block_io(0, 1);

        if (want_hn) {
            const int hn_row = hn_masked ? row_to_out[(size_t) row_idx] : row_idx;
            if (hn_row >= 0 && hn_row < hn->ne[1]) {
                invalidate_range(mtp_h[1], mtp_h[1]->vir, mtp_h_b);
                uint8_t * hn_dst = (uint8_t *) hn->data + (size_t) hn_row * hn->nb[1];
                memcpy(hn_dst, mtp_h[1]->vir, mtp_h_b);
            }
        }
        if (want_logits && row_to_out[(size_t) row_idx] >= 0) {
            int32_t best_id = 0;
            float best_val = 0.0f;
            float * out_ptr = (float *) ((uint8_t *) rlogits->data + (size_t) row_to_out[(size_t) row_idx] * rlogits->nb[1]);
            run_mtp_head_io(1, best_id, best_val, out_ptr);
            if (ggml_backend_buffer_is_axera(rlogits->buffer)) {
                auto * dctx = (ggml_backend_axera_buffer_context *) rlogits->buffer->context;
                dctx->flush(out_ptr, (size_t) vocab * sizeof(float));
                dctx->clean_p     = out_ptr;
                dctx->clean_n     = (size_t) vocab * sizeof(float);
                dctx->clean_epoch = axera_graph_epoch;
            }
        }
        mtp_cell = step_cell + 1;
    }
    if (want_hn && ggml_backend_buffer_is_axera(hn->buffer)) {
        auto * dctx = (ggml_backend_axera_buffer_context *) hn->buffer->context;
        dctx->flush(hn->data, ggml_nbytes(hn));
        dctx->clean_p     = hn->data;
        dctx->clean_n     = ggml_nbytes(hn);
        dctx->clean_epoch = axera_graph_epoch;
    }
    if (want_logits) {
        run_post_logits(g, rlogits);
    }
    return GGML_STATUS_SUCCESS;
}

void qwen4exp::gdn_pend_prepare() {
    if (!gdn_pend_on) {
        return;
    }
    auto it = ver4_scratch.find("gdn_state_sel");
    if (it == ver4_scratch.end()) {
        GGML_ABORT("axera qwen4exp: GDN_PEND needs the gdn_state_sel scratch input\n");
    }
    float * p = (float *) it->second->vir;
    memset(p, 0, 16 * sizeof(float));
    // A round that was never rewound leaves gdn_state at its pre-round value,
    // exactly as the row-bank path did: its pending update is simply dropped.
    if (gdn_pend_valid && gdn_pend_accept >= 0 && gdn_pend_accept < 8) {
        p[gdn_pend_accept] = 1.0f;
    } else {
        p[8] = 1.0f;
        // Neutral select still multiplies the stored factors by zero inside the
        // kernel, so they must be finite.  CMM memory is not zeroed when it is
        // reused from an earlier process: clear the pending slots.
        const auto & pb = ver4_gdn_state_rows[0];
        const size_t bytes = state_dec_b.at("gdn_state");
        std::memset(pb->vir, 0, bytes);
        flush_range(pb, pb->vir, bytes);
    }
    flush_range(it->second, p, 16 * sizeof(float));
}

void qwen4exp::gdn_pend_after() {
    if (!gdn_pend_on) {
        return;
    }
    gdn_pend_valid  = true;
    gdn_pend_accept = -1;
    static const int chk_mode = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_PEND_CHECK");
        return e && *e ? std::atoi(e) : 0;
    }();
    if (chk_mode == 2) {
        const size_t bytes2 = state_dec_b.at("gdn_state");
        invalidate_range(state_dec.at("gdn_state"), state_dec.at("gdn_state")->vir, bytes2);
        invalidate_range(ver4_gdn_state_rows[0], ver4_gdn_state_rows[0]->vir, bytes2);
    } else if (chk_mode == 3) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } else if (chk_mode == 4) {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    static const bool chk = chk_mode == 1;
    static int chk_n = 0;
    static bool chk_bad = false;
    if (chk && !chk_bad) {
        ++chk_n;
        const int    H = 4, C = 8, KD = 128, VD = 128;
        const size_t chunk = (size_t) H * KD * VD;
        const size_t bytes = state_dec_b.at("gdn_state");
        const size_t chunks = bytes / (chunk * sizeof(float));
        const auto & sb = state_dec.at("gdn_state");
        const auto & pb = ver4_gdn_state_rows[0];
        invalidate_range(sb, sb->vir, bytes);
        invalidate_range(pb, pb->vir, bytes);
        const float * S = (const float *) sb->vir;
        const float * P = (const float *) pb->vir;
        const size_t pn = (size_t) H * C * KD + (size_t) H * C * VD + (size_t) H * C * C + (size_t) H * C;
        for (size_t g = 0; g < chunks && !chk_bad; ++g) {
            size_t ns = 0, nk = 0, nv = 0, nd = 0, ne = 0;
            float  smax = 0.0f, pmax = 0.0f;
            for (size_t x = 0; x < chunk; ++x) {
                const float v = S[g * chunk + x];
                if (!std::isfinite(v)) { ++ns; } else { smax = std::max(smax, std::fabs(v)); }
            }
            for (size_t x = 0; x < pn; ++x) {
                const float v = P[g * chunk + x];
                if (!std::isfinite(v)) {
                    if (x < (size_t) H * C * KD) { ++nk; }
                    else if (x < (size_t) H * C * (KD + VD)) { ++nv; }
                    else if (x < (size_t) H * C * (KD + VD + C)) { ++nd; }
                    else { ++ne; }
                } else {
                    pmax = std::max(pmax, std::fabs(v));
                }
            }
            if (ns || nk || nv || nd || ne || smax > 1e6f || pmax > 1e6f) {
                chk_bad = true;
                std::fprintf(stderr, "DFTAIL PENDCHK call=%d c0=%lld rows=%d chunk=%zu state_nf=%zu smax=%.3g pend_nf K=%zu V=%zu D=%zu E=%zu pmax=%.3g\n",
                             chk_n, (long long) ver_c0, ver_rows, g, ns, smax, nk, nv, nd, ne, pmax);
            }
        }
        if (!chk_bad && (chk_n % 100000) == 1) {
            std::fprintf(stderr, "DFTAIL PENDCHK ok call=%d c0=%lld\n", chk_n, (long long) ver_c0);
        }
    }
}

void qwen4exp::gdn_pend_flush() {
    if (!gdn_pend_on || !gdn_pend_valid) {
        return;
    }
    if (gdn_pend_accept < 0 || gdn_pend_accept >= 8) {
        // The round is not resolved yet: gdn_state still is the pre-round state,
        // which is what a snapshot taken now must see.  Keep the pending update
        // so a later verify_rewind() can still commit it.
        return;
    }
    axera_timer tf(df7_prof_gen ? "df7 gdn pend: host flush" : nullptr);
    const int    H = 4, C = 8, KD = 128, VD = 128;
    const size_t chunk = (size_t) H * KD * VD;
    const auto & sb = state_dec.at("gdn_state");
    const auto & pb = ver4_gdn_state_rows[0];
    const size_t bytes  = state_dec_b.at("gdn_state");
    const size_t chunks = bytes / (chunk * sizeof(float));
    invalidate_range(sb, sb->vir, bytes);
    invalidate_range(pb, pb->vir, bytes);
    float *       S = (float *) sb->vir;
    const float * P = (const float *) pb->vir;
    const int     a = gdn_pend_accept;
    auto work = [&](size_t g0, size_t g1) {
        float vw[128];
        for (size_t g = g0; g < g1; ++g) {
            const float * K = P + g * chunk;
            const float * V = K + (size_t) H * C * KD;
            const float * D = V + (size_t) H * C * VD;
            const float * E = D + (size_t) H * C * C;
            for (int h = 0; h < H; ++h) {
                float *     Sh = S + g * chunk + (size_t) h * KD * VD;
                const float e  = E[h * C + a];
                for (size_t x = 0; x < (size_t) KD * VD; ++x) {
                    Sh[x] *= e;
                }
                for (int i = 0; i <= a; ++i) {
                    const float w = D[(h * C + a) * C + i];
                    if (w == 0.0f) {
                        continue;
                    }
                    const float * vi = V + (size_t) (h * C + i) * VD;
                    const float * ki = K + (size_t) (h * C + i) * KD;
                    for (int v = 0; v < VD; ++v) {
                        vw[v] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(vi[v] * w));
                    }
                    for (int k = 0; k < KD; ++k) {
                        const float kk = ki[k];
                        float *     row = Sh + (size_t) k * VD;
                        for (int v = 0; v < VD; ++v) {
                            row[v] += kk * vw[v];
                        }
                    }
                }
            }
        }
    };
    const int nt = 4;
    std::vector<std::thread> th;
    for (int t = 1; t < nt; ++t) {
        th.emplace_back(work, chunks * t / nt, chunks * (t + 1) / nt);
    }
    work(0, chunks / nt);
    for (auto & t : th) {
        t.join();
    }
    flush_range(sb, sb->vir, bytes);
    gdn_pend_valid  = false;
    gdn_pend_accept = -1;
}

void qwen4exp::verify_rewind(int64_t c0) {
    if (!ver_pending) {
        return;
    }
    const int accept = (int) (c0 - ver_c0 - 1);
    if (accept < 0 || accept >= ver_rows) {
        GGML_ABORT("axera qwen4exp: verify rewind to cell %lld from round %lld+%d is outside [1,%d]\n",
                   (long long) c0, (long long) ver_c0, ver_rows, ver_rows);
    }
    if (ver_fused_mode) {
        axera_timer trewind(df7_prof_gen ? "df7 ver rewind: total" : nullptr);
        auto swap_state_bank = [&](const char * name, axera_cmm & row_bank) {
            if (state_shared) {
                std::swap(state_pre.at(name), row_bank);
                state_dec.at(name) = axera_cmm_view(state_pre.at(name).get(), 0, state_dec_b.at(name));
            } else {
                std::swap(state_dec.at(name), row_bank);
            }
        };
        {
            axera_timer tswap(df7_prof_gen ? "df7 ver rewind: gdn bank swap" : nullptr);
            if (gdn_pend_on) {
                gdn_pend_accept = accept;
            } else {
                swap_state_bank("gdn_state", ver4_gdn_state_rows[accept]);
            }
            swap_state_bank("gdn_conv", ver4_gdn_conv_rows[accept]);
        }
        {
            axera_timer tple(df7_prof_gen ? "df7 ver rewind: ple copy+flush" : nullptr);
            auto & ple_rows = ver4_scratch.at("ple_state_rows_out");
            const size_t ple_off = (size_t) accept * ple_state_b;
            invalidate_range(ple_rows, (uint8_t *) ple_rows->vir + ple_off, ple_state_b);
            memcpy(state_dec.at("ple_state")->vir, (const uint8_t *) ple_rows->vir + ple_off, ple_state_b);
            flush_range(state_dec.at("ple_state"), state_dec.at("ple_state")->vir, ple_state_b);
        }
        if (qsa_paged_layout && ver4_scratch.count("qsa_tail_rows_out") && state_dec.count("qsa_raw_tail")) {
            axera_timer tqsa(df7_prof_gen ? "df7 ver rewind: qsa tail copy+flush" : nullptr);
            auto & tail_rows = ver4_scratch.at("qsa_tail_rows_out");
            const size_t tail_row_b = ver4_tail_row_b > 0
                ? ver4_tail_row_b
                : ver4_scratch_b.at("qsa_tail_rows_out") / (size_t) ver4_rows;
            const int64_t dst_page = c0 / PAGE;
            if (dst_page >= 0 && dst_page < pages_dec) {
                const size_t src_off = (size_t) accept * tail_row_b;
                const size_t dst_off = (size_t) dst_page * tail_row_b;
                GGML_ASSERT(dst_off + tail_row_b <= state_dec_b.at("qsa_raw_tail"));
                invalidate_range(tail_rows, (uint8_t *) tail_rows->vir + src_off, tail_row_b);
                uint8_t * dst_ptr = (uint8_t *) state_dec.at("qsa_raw_tail")->vir + dst_off;
                memcpy(dst_ptr, (const uint8_t *) tail_rows->vir + src_off, tail_row_b);
                flush_range(state_dec.at("qsa_raw_tail"), dst_ptr, tail_row_b);
            }
        }
        {
            axera_timer tflags(df7_prof_gen ? "df7 ver rewind: hist+flags" : nullptr);
            tok_hist.resize((size_t) c0);
            pos_hist.resize((size_t) c0 * 4);
            cell = c0;
            ver_pending = false;
            ver_fused_mode = false;
            dflash_decode_round = false;
        }
        GGML_LOG_DEBUG("axera qwen4exp: fused verify4 rewind round %lld+%d -> cell %lld (accept %d)\n",
                       (long long) ver_c0, ver_rows, (long long) c0, accept);
        return;
    }
    const size_t state_layer = gdn_state_layer_b;
    const size_t conv_layer  = gdn_conv_layer_b;
    GGML_ASSERT(state_layer * (size_t) ver_rows == ver_gdn_state_b);
    GGML_ASSERT(conv_layer * (size_t) ver_rows == ver_gdn_conv_b);
    auto gdn_state = state_dec.find("gdn_state");
    auto gdn_conv  = state_dec.find("gdn_conv");
    auto ple_state = state_dec.find("ple_state");
    if (gdn_state == state_dec.end() || gdn_conv == state_dec.end() || ple_state == state_dec.end()) {
        GGML_ABORT("axera qwen4exp: verify rewind has no GDN/conv/PLE state\n");
    }
    for (int layer = 0; layer < n_gdn; ++layer) {
        const size_t src = ((size_t) layer * ver_rows + (size_t) accept) * state_layer;
        memcpy((uint8_t *) gdn_state->second->vir + (size_t) layer * state_layer,
               (const uint8_t *) ver_gdn_state_rows->vir + src, state_layer);
        const size_t csrc = ((size_t) layer * ver_rows + (size_t) accept) * conv_layer;
        memcpy((uint8_t *) gdn_conv->second->vir + (size_t) layer * conv_layer,
               (const uint8_t *) ver_gdn_conv_rows->vir + csrc, conv_layer);
    }
    memcpy(ple_state->second->vir,
           (const uint8_t *) ver_ple_state_rows->vir + (size_t) accept * ver_ple_state_b,
           ver_ple_state_b);
    flush_range(gdn_state->second, gdn_state->second->vir, (size_t) n_gdn * state_layer);
    flush_range(gdn_conv->second, gdn_conv->second->vir, (size_t) n_gdn * conv_layer);
    flush_range(ple_state->second, ple_state->second->vir, ver_ple_state_b);
    // QSA KV/raw are append-only: later slots are overwritten by the next
    // round.  A pooled block completed past the accepted prefix is not live
    // until the next round reaches its completion row, when it is recomputed
    // from the overwritten raw rows.
    tok_hist.resize((size_t) c0);
    pos_hist.resize((size_t) c0 * 4);
    cell = c0;
    ver_pending = false;
    dflash_decode_round = false;
    GGML_LOG_DEBUG("axera qwen4exp: verify rewind round %lld+%d -> cell %lld (accept %d)\n",
                   (long long) ver_c0, ver_rows, (long long) c0, accept);
}

void qwen4exp::gather_token_rows(const int32_t * tokens, int T) {
    axera_timer timer(df7_prof_gen ? "df7 ver prep: token gather" : "qwen4exp host_gather_token_rows");
    xb.resize((size_t) T * branches * hidden);
    auto do_row = [&](int64_t r) {
        const int64_t id = tokens[r];
        if (id < 0 || id >= tok_table->ne[1]) {
            GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id,
                       (long long) tok_table->ne[1]);
        }
        ggml_bf16_t * dst = xb.data() + (size_t) r * branches * hidden;
        q8_row(tok_data + (size_t) id * tok_row_bytes, hidden, dst);
        for (int b = 1; b < branches; ++b) {
            memcpy(dst + (size_t) b * hidden, dst, (size_t) hidden * sizeof(ggml_bf16_t));
        }
    };
    if (T <= 4) {
        for (int r = 0; r < T; ++r) do_row(r);
    } else {
        axera_host_pool().run(T, do_row);
    }
}

void qwen4exp::gather_embd_rows(const ggml_tensor * embd, int T) {
    axera_timer timer("qwen4exp host_gather_embd_rows");
    if (embd->type != GGML_TYPE_F32 || embd->ne[0] != hidden || embd->ne[1] != T || !ggml_is_contiguous(embd)) {
        GGML_ABORT("axera qwen4exp: image embedding is %s [%lld,%lld]%s, expected contiguous F32 [%d,%d]\n",
                   ggml_type_name(embd->type), (long long) embd->ne[0], (long long) embd->ne[1],
                   ggml_is_contiguous(embd) ? "" : " non-contiguous", hidden, T);
    }
    xb.resize((size_t) T * branches * hidden);
    const float * src = (const float *) embd->data;
    axera_host_pool().run(T, [&](int64_t r) {
        std::vector<ggml_bf16_t> row((size_t) hidden);
        ggml_fp32_to_bf16_row(src + r * hidden, row.data(), hidden);
        for (int b = 0; b < branches; ++b) {
            memcpy(xb.data() + ((size_t) r * branches + b) * hidden, row.data(),
                   (size_t) hidden * sizeof(ggml_bf16_t));
        }
    });
}

void qwen4exp::gather_mixed_rows(const ggml_tensor * embd, const ggml_tensor * slots,
                                 const ggml_tensor * token_ids, int T,
                                 std::vector<int32_t> & real_tokens) {
    axera_timer timer("qwen4exp host_gather_mixed_rows");
    if (embd->type != GGML_TYPE_F32 || embd->ne[0] != hidden || embd->ne[1] != T || !ggml_is_contiguous(embd)) {
        GGML_ABORT("axera qwen4exp: mixed embedding is %s [%lld,%lld]%s, expected contiguous F32 [%d,%d]\n",
                   ggml_type_name(embd->type), (long long) embd->ne[0], (long long) embd->ne[1],
                   ggml_is_contiguous(embd) ? "" : " non-contiguous", hidden, T);
    }
    // The sanitized mixed batch stores token 0 on every embedding row (a valid
    // id), so inp_tokens cannot tell an image row from text.  inp_mixed_slots
    // and inp_mixed_tokens are the graph's exact token-row list: every other
    // row is an embedding row.
    if (!slots || !token_ids || slots->type != GGML_TYPE_I64 || token_ids->type != GGML_TYPE_I32 ||
        slots->ne[0] != token_ids->ne[0] || slots->ne[0] > T) {
        GGML_ABORT("axera qwen4exp: mixed batch has bad slots/token ids (%s [%lld], %s [%lld]) for %d rows\n",
                   slots ? ggml_type_name(slots->type) : "none", slots ? (long long) slots->ne[0] : -1,
                   token_ids ? ggml_type_name(token_ids->type) : "none",
                   token_ids ? (long long) token_ids->ne[0] : -1, T);
    }
    std::vector<int32_t> row_token((size_t) T, -1);  // -1: embedding row
    const int64_t * slot_data = (const int64_t *) slots->data;
    const int32_t * id_data   = (const int32_t *) token_ids->data;
    for (int64_t j = 0; j < slots->ne[0]; ++j) {
        const int64_t r = slot_data[j];
        if (r < 0 || r >= T) {
            GGML_ABORT("axera qwen4exp: mixed token row %lld points at %lld of %d\n",
                       (long long) j, (long long) r, T);
        }
        row_token[(size_t) r] = id_data[j];
    }
    real_tokens.resize((size_t) T);
    xb.resize((size_t) T * branches * hidden);
    const float * src = (const float *) embd->data;
    axera_host_pool().run(T, [&](int64_t r) {
        const int32_t id = row_token[(size_t) r];
        std::vector<ggml_bf16_t> row((size_t) hidden);
        if (id >= 0) {
            if (id >= tok_table->ne[1]) {
                GGML_ABORT("axera qwen4exp: token id %d outside [0, %lld)\n", id, (long long) tok_table->ne[1]);
            }
            q8_row(tok_data + (size_t) id * tok_row_bytes, hidden, row.data());
            real_tokens[(size_t) r] = id;
        } else {
            ggml_fp32_to_bf16_row(src + r * hidden, row.data(), hidden);
            real_tokens[(size_t) r] = ngram.image;
        }
        for (int b = 0; b < branches; ++b) {
            memcpy(xb.data() + ((size_t) r * branches + b) * hidden, row.data(),
                   (size_t) hidden * sizeof(ggml_bf16_t));
        }
    });
}

int32_t qwen4exp::pos_at(int64_t c, int axis, const int32_t * batch_pos4, int64_t batch_c0, int batch_T) const {
    if (axis < 0 || axis >= 4) {
        GGML_ABORT("axera qwen4exp: invalid M-RoPE axis %d\n", axis);
    }
    if (batch_pos4 && c >= batch_c0 && c < batch_c0 + batch_T) {
        return batch_pos4[(size_t) (c - batch_c0) * 4 + (size_t) axis];
    }
    if (c >= 0 && (size_t) (c * 4 + axis) < pos_hist.size()) {
        return pos_hist[(size_t) c * 4 + (size_t) axis];
    }
    if (batch_pos4 && batch_T > 0 && c >= batch_c0 + batch_T) {
        return batch_pos4[(size_t) (batch_T - 1) * 4 + (size_t) axis];
    }
    GGML_ABORT("axera qwen4exp: no M-RoPE position for cell %lld axis %d (history %zu)\n",
               (long long) c, axis, pos_hist.size() / 4);
}

// The PLE gather is a random-I/O workload: a 24-worker pool keeps enough
// 136-byte preads in flight to hide SSD latency, while larger pools only add
// wake-up and CPU contention on the 16-core board.  Keep it separate from the
// general host pool so the other host loops keep their 15-thread default.
static axera_pool & qwen4exp_ple_pool() {
    static axera_pool * pool = new axera_pool([] {
        const char * e = std::getenv("GGML_AXERA_Q4E_PLE_THREADS");
        const int    n = e ? std::atoi(e) : 0;
        return n > 0 ? n : 24;
    }());
    return *pool;
}

void qwen4exp::gather_ngram(const int32_t * tokens, int T, int64_t c0) {
    axera_timer timer(df7_prof_gen ? "df7 ver prep: ngram gather" : "qwen4exp host_gather_ngram");
    const int heads = (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    pleb.resize((size_t) T * heads * index_row);
    if ((int64_t) tok_hist.size() != c0) {
        GGML_ABORT("axera qwen4exp: token history %zu, batch starts at %lld + %d\n", tok_hist.size(), (long long) c0, T);
    }
    auto tok_at = [&](int64_t idx) -> int64_t {
        return idx < c0 ? tok_hist[(size_t) idx] : (int64_t) tokens[idx - c0];
    };
    const bool prefetch = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_NGRAM_PREFETCH");
        return !e || !*e || std::atoi(e) != 0;
    }();
    // The 24 row addresses are effectively random in the 21.8 GB PLE table.
    // Start the next few rows while q8_row() converts the current one; this is
    // only a cache hint, so the selected rows and every output byte are
    // unchanged.  An index row is 136 bytes for the released model.
    constexpr int PREFETCH_ROWS = 4;
    std::vector<int64_t> rows_all((size_t) T * heads);
    const uint64_t MASK = ~0ull;
    static const bool ngram_trace = std::getenv("GGML_AXERA_Q4E_NGRAM_TRACE") != nullptr &&
        *std::getenv("GGML_AXERA_Q4E_NGRAM_TRACE") &&
        std::atoi(std::getenv("GGML_AXERA_Q4E_NGRAM_TRACE")) != 0;
    axera_timer hash_timer(df7_prof_gen ? "df7 ver prep: ngram hash" : "qwen4exp host_ngram_hash");
    qwen4exp_ngram::phase_probe hash_probe;
    if (ngram_trace) hash_probe.start();
    auto compute_token_rows = [&](int64_t i, std::vector<int64_t> & ctx,
                                  std::vector<int64_t> & rows) {
        ctx.resize((size_t) ngram.ngram_size);
        rows.resize((size_t) heads);
        const int64_t p = c0 + i;
        ctx[0] = tok_at(p);
        bool cut = false;
        for (int s = 1; s < ngram.ngram_size; ++s) {
            const int64_t src = p - s;
            const int64_t t = (src < 0 || cut) ? ngram.eos : tok_at(src);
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
        for (int h = 0; h < heads; ++h) {
            const int64_t row = rows[h];
            if (row < 0 || row >= ple_table->ne[1]) {
                GGML_ABORT("axera qwen4exp: n-gram row %lld outside [0, %lld)\n", (long long) row,
                           (long long) ple_table->ne[1]);
            }
        }
    };
    auto do_hash = [&](int64_t i) {
        thread_local std::vector<int64_t> ctx;
        thread_local std::vector<int64_t> rows;
        compute_token_rows(i, ctx, rows);
        for (int h = 0; h < heads; ++h) {
            rows_all[(size_t) i * heads + h] = rows[h];
        }
    };
    // The pread path is latency-bound: every row is a random 4 KiB page on
    // SSD.  Fusing the hash into the 128 row jobs lets the first pread start
    // immediately instead of after a separate 8-task hash dispatch.  Each
    // worker memoizes one token (its k/heads sequence is non-decreasing), so
    // the redundant hash work is a few microseconds spread over the pool.
    // rows_all is still built whenever the mmap tracker or byte check uses
    // it.
    const bool ple_mmap_track = !ple_pread_enabled || ple_pread_track;
    static const bool fuse_hash_env = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_NGRAM_FUSE_HASH");
        return !e || !*e || std::atoi(e) != 0;
    }();
    const bool fuse_hash = fuse_hash_env && ple_pread_enabled && !ple_mmap_track;
    // The byte check still fills rows_all with the reference hash so the fused
    // path can be verified row by row below.
    if (!fuse_hash || ple_bytecheck) {
        if (T <= 4) {
            for (int i = 0; i < T; ++i) do_hash(i);
        } else {
            qwen4exp_ple_pool().run(T, do_hash);
        }
    }
    hash_timer.stop();
    const double hash_ms = ngram_trace ? hash_probe.ms() : 0.0;
    const long   hash_flt = ngram_trace ? hash_probe.faults() : 0;
    axera_timer page_timer(df7_prof_gen ? "df7 ver prep: ngram pages" : "qwen4exp host_ngram_pages");
    qwen4exp_ngram::phase_probe page_probe;
    if (ngram_trace) page_probe.start();
    std::vector<uint32_t> cold_pages;
    size_t io_page_count = 0;
    // The pread path never touches the mapping, so the PTE tracker, the
    // POPULATE/WILLNEED prefault and the cap eviction do not affect the rows
    // it reads.  Skip all three; the kernel page cache and its LRU own the
    // file pages.  PREAD_TRACK=1 restores the combined mmap+pread behavior.
    if (ple_mmap_track) {
        track_ple_pages(rows_all, T, heads, cold_pages);
    }
    // Async WILLNEED on the file descriptor primes the kernel readahead for
    // all 128 random pages without blocking on them; each pread then finds
    // its page either resident or already in flight, which raises the I/O
    // queue depth beyond the worker count.  Needs rows_all, so it is only
    // used with the non-fused hash path.
    static const bool pread_willneed = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_PLE_PREAD_WILLNEED");
        return e && *e && std::atoi(e) != 0;
    }();
    if (ple_pread_enabled && pread_willneed && !fuse_hash) {
        qwen4exp_ple_pool().run((int64_t) rows_all.size(), [&](int64_t k) {
            const int64_t off = ple_pread_handle.off + rows_all[(size_t) k] * ple_row_bytes;
            (void) posix_fadvise(ple_pread_handle.fd, (off_t) off, (off_t) ple_row_bytes,
                                 POSIX_FADV_WILLNEED);
        });
    }
    if (ple_cache_enabled && (ple_cache_populate || ple_cache_willneed) && !cold_pages.empty()) {
        // A hot page cache is the common second-request case: the tracker is
        // per process, so it calls every page "new".  mincore() tells us which
        // ones the kernel already has, and those need no syscall at all.
        probe_ple_residency();
        const std::vector<uint32_t> io_pages =
            qwen4exp_ple_pages::filter_absent(cold_pages, ple_resident);
        io_page_count = io_pages.size();
        const std::vector<qwen4exp_ple_pages::range> runs =
            qwen4exp_ple_pages::coalesce_pages(io_pages, ple_page_size, ple_cache_bytes);
        if (ple_cache_populate) {
            qwen4exp_ple_pool().run((int64_t) runs.size(), [&](int64_t i) {
                const qwen4exp_ple_pages::range & r = runs[(size_t) i];
                uint8_t * p = (uint8_t *) ple_cache_base + r.off;
                if (madvise(p, r.bytes, MADV_POPULATE_READ) != 0) {
                    volatile uint8_t sink = p[0];
                    (void) sink;
                }
            });
        } else {
            qwen4exp_ple_pool().run((int64_t) runs.size(), [&](int64_t i) {
                const qwen4exp_ple_pages::range & r = runs[(size_t) i];
                (void) madvise((void *) (ple_cache_base + r.off), r.bytes, MADV_WILLNEED);
            });
        }
    } else if (!ple_cache_enabled && ple_cache_willneed) {
        // PLE_CACHE=off still has the old async read-ahead path for A/B.  It
        // lives in the page phase, never in the hash phase.
        std::vector<uint32_t> pages;
        pages.reserve((size_t) T * heads * 2);
        for (size_t k = 0; k < rows_all.size(); ++k) {
            const size_t off = (size_t) rows_all[k] * ple_row_bytes;
            const size_t last = (off + ple_row_bytes - 1) / ple_page_size;
            for (size_t page = off / ple_page_size; page <= last; ++page) {
                pages.push_back((uint32_t) page);
            }
        }
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        io_page_count = pages.size();
        const std::vector<qwen4exp_ple_pages::range> runs =
            qwen4exp_ple_pages::coalesce_pages(pages, ple_page_size, ple_cache_bytes);
        qwen4exp_ple_pool().run((int64_t) runs.size(), [&](int64_t i) {
            const qwen4exp_ple_pages::range & r = runs[(size_t) i];
            (void) madvise((void *) (ple_cache_base + r.off), r.bytes, MADV_WILLNEED);
        });
    }
    page_timer.stop();
    const double page_ms = ngram_trace ? page_probe.ms() : 0.0;
    const long   page_flt = ngram_trace ? page_probe.faults() : 0;
    axera_timer convert_timer(df7_prof_gen ? "df7 ver prep: ngram convert" : "qwen4exp host_ngram_convert");
    qwen4exp_ngram::phase_probe convert_probe;
    if (ngram_trace) convert_probe.start();
    static const bool parallel_rows = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_NGRAM_PARALLEL_ROWS");
        return !e || !*e || std::atoi(e) != 0;
    }();
    auto read_q8_row = [&](int64_t row, std::vector<uint8_t> & buf) -> const uint8_t * {
        if (!ple_pread_enabled) {
            return ple_data + (size_t) row * ple_row_bytes;
        }
        buf.resize((size_t) ple_row_bytes);
        const int64_t off = ple_pread_handle.off + row * ple_row_bytes;
        size_t got = 0;
        while (got < buf.size()) {
            const ssize_t n = pread(ple_pread_handle.fd, buf.data() + got, buf.size() - got,
                                    (off_t) (off + (int64_t) got));
            if (n <= 0) {
                break;
            }
            got += (size_t) n;
        }
        return got == buf.size() ? buf.data() : ple_data + (size_t) row * ple_row_bytes;
    };
    static std::atomic<uint64_t> ple_call_seq{0};
    const uint64_t ple_call_id = ple_call_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    auto fused_row = [&](int64_t i, int h) -> int64_t {
        thread_local std::vector<int64_t> fctx;
        thread_local std::vector<int64_t> frows;
        thread_local int64_t last_i = -1;
        thread_local uint64_t last_call = 0;
        // The memo must not survive into the next gather: the row addresses
        // depend on the token history at that call's c0.
        if (last_call != ple_call_id || last_i != i) {
            compute_token_rows(i, fctx, frows);
            last_i = i;
            last_call = ple_call_id;
        }
        return frows[(size_t) h];
    };
    std::atomic<size_t> fuse_row_mismatch{0};
    auto cache_slot = [&](int64_t row) -> size_t {
        uint64_t z = (uint64_t) row + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return (size_t) (z ^ (z >> 31)) & ple_row_cache_mask;
    };
    auto cache_lookup = [&](int64_t row, ggml_bf16_t * dst) -> bool {
        if (!ple_row_cache_enabled) {
            return false;
        }
        const size_t slot = cache_slot(row);
        std::lock_guard<std::mutex> lock(ple_row_cache_mu[slot & 63]);
        ple_row_slot & s = ple_row_cache[slot];
        if (s.key != row) {
            return false;
        }
        std::memcpy(dst, s.row.data(), (size_t) index_row * sizeof(ggml_bf16_t));
        ple_row_cache_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    };
    auto cache_store = [&](int64_t row, const ggml_bf16_t * src) {
        if (!ple_row_cache_enabled) {
            return;
        }
        const size_t slot = cache_slot(row);
        std::lock_guard<std::mutex> lock(ple_row_cache_mu[slot & 63]);
        ple_row_slot & s = ple_row_cache[slot];
        if (s.key != row) {
            std::memcpy(s.row.data(), src, (size_t) index_row * sizeof(ggml_bf16_t));
            s.key = row;
        }
        ple_row_cache_misses.fetch_add(1, std::memory_order_relaxed);
    };
    auto convert_row = [&](int64_t k) {
        const int64_t i = k / heads;
        const int h = (int) (k % heads);
        const int64_t row = fuse_hash ? fused_row(i, h) : rows_all[(size_t) k];
        if (fuse_hash && ple_bytecheck && row != rows_all[(size_t) k]) {
            fuse_row_mismatch.fetch_add(1, std::memory_order_relaxed);
        }
        ggml_bf16_t * dst = pleb.data() + (size_t) i * heads * index_row + (size_t) h * index_row;
        if (!cache_lookup(row, dst)) {
            if (prefetch && !ple_pread_enabled && h + PREFETCH_ROWS < heads) {
                const uint8_t * src = ple_data + (size_t) rows_all[(size_t) k + PREFETCH_ROWS] * ple_row_bytes;
                __builtin_prefetch(src, 0, 1);
                __builtin_prefetch(src + 64, 0, 1);
                __builtin_prefetch(src + 128, 0, 1);
            }
            thread_local std::vector<uint8_t> q8buf;
            q8_row(read_q8_row(row, q8buf), index_row, dst);
            cache_store(row, dst);
        }
    };
    if (parallel_rows) {
        qwen4exp_ple_pool().run((int64_t) rows_all.size(), convert_row);
    } else {
        qwen4exp_ple_pool().run(T, [&](int64_t i) {
            for (int h = 0; h < heads; ++h) {
                convert_row((int64_t) i * heads + h);
            }
        });
    }
    if (ple_bytecheck) {
        std::vector<ggml_bf16_t> check(pleb.size());
        qwen4exp_ple_pool().run((int64_t) rows_all.size(), [&](int64_t k) {
            thread_local std::vector<uint8_t> q8buf;
            q8_row(read_q8_row(rows_all[(size_t) k], q8buf), index_row,
                   check.data() + (size_t) k * index_row);
        });
        const size_t bytes = pleb.size() * sizeof(ggml_bf16_t);
        size_t bad = 0;
        const uint8_t * a = (const uint8_t *) pleb.data();
        const uint8_t * b = (const uint8_t *) check.data();
        for (size_t j = 0; j < bytes; ++j) {
            bad += a[j] != b[j];
        }
        if (ple_bytecheck_lines < 8) {
            std::fprintf(stderr, "qwen4exp ple bytecheck T=%d rows=%zu bytes=%zu bad=%zu fuse_row_bad=%zu\\n",
                         T, rows_all.size(), bytes, bad,
                         fuse_row_mismatch.load(std::memory_order_relaxed));
            ++ple_bytecheck_lines;
        }
    }
    convert_timer.stop();
    const double convert_ms = ngram_trace ? convert_probe.ms() : 0.0;
    const long   convert_flt = ngram_trace ? convert_probe.faults() : 0;
    axera_timer evict_timer(df7_prof_gen ? "df7 ver prep: ngram evict" : "qwen4exp host_ngram_evict");
    qwen4exp_ngram::phase_probe evict_probe;
    if (ngram_trace) evict_probe.start();
    size_t evicted_pages = 0;
    // The conversion has read every row of this request, so a small cap can
    // evict now without stealing a page the request still needs.  By default
    // we only drop the process's PTEs (MADV_DONTNEED); the kernel page cache
    // is left alone so the next process can reuse it.  PLE_EVICT_FADVISE=1
    // restores the old aggressive file-range trim.
    if (ple_cache_enabled && ple_mmap_track) {
        std::vector<qwen4exp_ple_pages::range> evicted;
        ple_cache.evict_to_cap(evicted);
        for (const qwen4exp_ple_pages::range & r : evicted) {
            evicted_pages += r.bytes / ple_page_size;
            (void) madvise((void *) (ple_cache_base + r.off), r.bytes, MADV_DONTNEED);
            if (ple_cache_evict_fadvise) {
                axera_drop_file_range(ple_table, r.off, r.bytes);
            }
        }
        if (!ple_resident.empty()) {
            for (const qwen4exp_ple_pages::range & r : evicted) {
                const size_t first = r.off / ple_page_size;
                const size_t last = (r.off + r.bytes - 1) / ple_page_size;
                for (size_t page = first; page <= last && page < ple_resident.size(); ++page) {
                    ple_resident[page] = 0;
                }
            }
        }
    }
    evict_timer.stop();
    const double evict_ms = ngram_trace ? evict_probe.ms() : 0.0;
    const long   evict_flt = ngram_trace ? evict_probe.faults() : 0;
    if (ngram_trace) {
        std::fprintf(stderr,
                     "qwen4exp ngram: T=%d rows=%zu hash=%.3f ms/%ld flt pages=%.3f ms/%ld flt "
                     "(cold=%zu io=%zu) convert=%.3f ms/%ld flt(%s) evict=%.3f ms/%ld flt "
                     "(pages=%zu) pop=%d will=%d cache=%llu/%llu\n",
                     T, rows_all.size(), hash_ms, hash_flt, page_ms, page_flt, cold_pages.size(),
                     io_page_count, convert_ms, convert_flt,
                     qwen4exp_ngram::fault_owner(ple_cache_populate, ple_cache_willneed),
                     evict_ms, evict_flt, evicted_pages, (int) ple_cache_populate,
                     (int) ple_cache_willneed,
                     (unsigned long long) ple_row_cache_hits.load(std::memory_order_relaxed),
                     (unsigned long long) ple_row_cache_misses.load(std::memory_order_relaxed));
    }
    if (ple_cache_enabled && !ple_resident.empty()) {
        // These rows were just read through the mapping; remember that for
        // any later gather in the same process so it does not probe or
        // prefault them again.  A reclaim before then only turns the skip into
        // a demand fault, never a wrong value.
        for (size_t k = 0; k < rows_all.size(); ++k) {
            const size_t off = (size_t) rows_all[k] * ple_row_bytes;
            const size_t last = (off + ple_row_bytes - 1) / ple_page_size;
            for (size_t page = off / ple_page_size; page <= last && page < ple_resident.size(); ++page) {
                ple_resident[page] = 1;
            }
        }
    }
    // A Q8_0 table stays a file mapping and is read row by row.  Keeping the
    // pages that the first gather touched avoids re-faulting the same random
    // rows on the next request; the resident set is only the sparse set of
    // rows actually read, not the 21.8 GiB file.  PLE_KEEP_PAGES=0 restores
    // the old one-shot fadvise(DONTNEED).
    if (!ple_keep_pages && ple_data == (const uint8_t *) ple_table->data && !ple_pages_queued) {
        axera_drop_file_pages(ple_table);
        ple_pages_queued = true;
    }
}

void qwen4exp::fill_rope(int64_t p, int n, int pooled, bool is_pre, const int32_t * positions,
                         const int32_t * pos4, bool mrope, bool verify, int valid, int prefill_page) {
    axera_timer timer("qwen4exp host_fill_rope");
    auto & dc = verify ? dyn_ver : (is_pre ? (prefill_page >= 0 ? dyn_pre_pages.at((size_t) prefill_page) : dyn_pre)
                                           : dyn_dec);
    auto & db = verify ? dyn_ver_b : (is_pre ? dyn_pre_b : dyn_dec_b);
    const bool q_bf16 = db.at("q_cos") == (size_t) n * rotary * sizeof(ggml_bf16_t);
    const bool i_bf16 = db.at("index_cos") == (size_t) pooled * rotary * sizeof(ggml_bf16_t);
    GGML_ASSERT(db.at("q_sin") == db.at("q_cos") && db.at("index_sin") == db.at("index_cos"));
    GGML_ASSERT(q_bf16 || db.at("q_cos") == (size_t) n * rotary * sizeof(float));
    GGML_ASSERT(i_bf16 || db.at("index_cos") == (size_t) pooled * rotary * sizeof(float));

    auto put = [&](const axera_cmm & dst, bool bf16, size_t row, const float * src) {
        if (bf16) {
            ggml_bf16_t * d = (ggml_bf16_t *) dst->vir + row * rotary;
            for (int j = 0; j < rotary; ++j) {
                d[j] = ggml_fp32_to_bf16(src[j]);
            }
        } else {
            memcpy((float *) dst->vir + row * rotary, src, rotary * sizeof(float));
        }
    };
    const int n_valid = valid < 0 ? n : valid;
    if (n_valid <= 0 || n_valid > n) {
        GGML_ABORT("axera qwen4exp: invalid rope row count %d of %d at cell %lld\n", n_valid, n,
                   (long long) p);
    }
    if (!mrope) {
        const int64_t last = positions ? positions[n_valid - 1] : p + n_valid - 1;
        for (int r = 0; r < n; ++r) {
            const int64_t a = r < n_valid ? (positions ? positions[r] : p + r) : last;
            if (a < 0 || a >= context) {
                GGML_ABORT("axera qwen4exp: position %lld outside the rope table (%lld)\n", (long long) a,
                           (long long) context);
            }
            put(dc.at("q_cos"), q_bf16, (size_t) r, rope_cos + (size_t) a * rotary);
            put(dc.at("q_sin"), q_bf16, (size_t) r, rope_sin + (size_t) a * rotary);
        }
    } else {
        if (!pos4) {
            GGML_ABORT("axera qwen4exp: M-RoPE fill without positions at cell %lld\n", (long long) p);
        }
        std::vector<float> cd((size_t) rotary), sd((size_t) rotary);
        for (int r = 0; r < n; ++r) {
            const int rr = r < n_valid ? r : n_valid - 1;
            for (int j = 0; j < rotary; ++j) {
                const int64_t a = pos4[(size_t) rr * 4 + (size_t) (j % 3)];
                if (a < 0 || a >= context) {
                    GGML_ABORT("axera qwen4exp: M-RoPE position %lld outside the rope table (%lld)\n",
                               (long long) a, (long long) context);
                }
                cd[j] = rope_cos[(size_t) a * rotary + j];
                sd[j] = rope_sin[(size_t) a * rotary + j];
            }
            put(dc.at("q_cos"), q_bf16, (size_t) r, cd.data());
            put(dc.at("q_sin"), q_bf16, (size_t) r, sd.data());
        }
    }
    // dec_qsa (layered T=1 decode) rewrites the last completed pooled block: its window starts one block earlier.
    const int64_t base = (!is_pre && (layered_dec || layered_ver || has_ver4_loop40))
        ? std::max<int64_t>(p / index_compress - 1, 0) : p / index_compress;
    std::vector<float> icd((size_t) rotary), isd((size_t) rotary);
    for (int r = 0; r < pooled; ++r) {
        int64_t a = index_compress * (base + r);
        a = std::min<int64_t>(a, context - 1);
        if (!mrope) {
            put(dc.at("index_cos"), i_bf16, (size_t) r, rope_cos + (size_t) a * rotary);
            put(dc.at("index_sin"), i_bf16, (size_t) r, rope_sin + (size_t) a * rotary);
        } else {
            for (int j = 0; j < rotary; ++j) {
                const int64_t pa = pos_at(a, j % 3, pos4, p, n);
                if (pa < 0 || pa >= context) {
                    GGML_ABORT("axera qwen4exp: indexer M-RoPE position %lld outside the rope table (%lld)\n",
                               (long long) pa, (long long) context);
                }
                icd[j] = rope_cos[(size_t) pa * rotary + j];
                isd[j] = rope_sin[(size_t) pa * rotary + j];
            }
            put(dc.at("index_cos"), i_bf16, (size_t) r, icd.data());
            put(dc.at("index_sin"), i_bf16, (size_t) r, isd.data());
        }
    }
    for (const char * n2 : { "q_cos", "q_sin", "index_cos", "index_sin" }) {
        flush_range(dc.at(n2), dc.at(n2)->vir, db.at(n2));
    }
}

void qwen4exp::fill_dynamic(bool is_pre, int64_t c0, int T, const int32_t * positions,
                            const int32_t * pos4, bool mrope, bool prefill_call, int64_t src_row,
                            const kernel * only, bool verify, int valid, int prefill_page) {
    axera_timer timer(verify && df7_prof_gen ? "qwen4exp host_fill_dynamic_dec"
                                                    : "qwen4exp host_fill_dynamic");
    auto & dc = verify ? dyn_ver : (is_pre ? (prefill_page >= 0 ? dyn_pre_pages.at((size_t) prefill_page) : dyn_pre)
                                           : dyn_dec);
    auto & db = verify ? dyn_ver_b : (is_pre ? dyn_pre_b : dyn_dec_b);
    const int n_valid = valid < 0 ? T : valid;
    if (n_valid <= 0 || n_valid > T) {
        GGML_ABORT("axera qwen4exp: invalid dynamic row count %d of %d at cell %lld\n", n_valid, T,
                   (long long) c0);
    }
    auto used = [&](const char * name) { return !only || only->find_input(name) >= 0; };
    const size_t xb_n = (size_t) T * branches * hidden * sizeof(ggml_bf16_t);
    const size_t pb_n = (size_t) T * hidden * sizeof(ggml_bf16_t);
    GGML_ASSERT((size_t) src_row + (size_t) n_valid <= xb.size() / (branches * hidden));
    GGML_ASSERT((size_t) src_row + (size_t) n_valid <= pleb.size() / hidden);
    auto require = [&](const char * name, size_t bytes) {
        auto it = dc.find(name);
        if (it == dc.end()) {
            return false;
        }
        if (db.at(name) != bytes) {
            GGML_ABORT("axera qwen4exp: dynamic %s is %zu bytes, fill wants %zu at cell %lld rows %d\n",
                       name, db.at(name), bytes, (long long) c0, T);
        }
        return true;
    };
    if (used("x") && require("x", xb_n)) {
        axera_timer tx(verify && df7_prof_gen ? "df7 ver prep: x copy+flush" : nullptr);
        const size_t valid_n = (size_t) n_valid * branches * hidden * sizeof(ggml_bf16_t);
        memcpy(dc.at("x")->vir, xb.data() + (size_t) src_row * branches * hidden, valid_n);
        if (valid_n < xb_n) {
            std::memset((uint8_t *) dc.at("x")->vir + valid_n, 0, xb_n - valid_n);
        }
        flush_range(dc.at("x"), dc.at("x")->vir, xb_n);
    }
    if (used("ple_embd") && require("ple_embd", pb_n)) {
        axera_timer tp(verify && df7_prof_gen ? "df7 ver prep: ple copy+flush" : nullptr);
        const size_t valid_n = (size_t) n_valid * hidden * sizeof(ggml_bf16_t);
        memcpy(dc.at("ple_embd")->vir, pleb.data() + (size_t) src_row * hidden, valid_n);
        if (valid_n < pb_n) {
            std::memset((uint8_t *) dc.at("ple_embd")->vir + valid_n, 0, pb_n - valid_n);
        }
        flush_range(dc.at("ple_embd"), dc.at("ple_embd")->vir, pb_n);
    }

    const qwen4exp_state::decode_scalars scalars = qwen4exp_state::scalars(c0, n_valid, index_compress);
    const int32_t prefix = scalars.prefix;
    const int32_t kvlen  = scalars.kv_length;
    const int32_t qcount = scalars.query_count;
    const int32_t cbb    = (!is_pre && (layered_dec || layered_ver || has_ver4_loop40))
        ? std::max<int32_t>(scalars.cos_block_base - 1, 0) : scalars.cos_block_base;
    const int32_t valid_tokens = (int32_t) n_valid;
    if (prefix < 0 || kvlen <= prefix || (int64_t) kvlen > context ||
        prefix + valid_tokens != kvlen) {
        GGML_ABORT("axera qwen4exp: dynamic prefix/kv %d/%d valid %d outside -c %lld\n",
                   prefix, kvlen, valid_tokens, (long long) context);
    }
    if (scalars.cache_location[0] < 0 || scalars.cache_location[0] >= pages_dec ||
        scalars.cache_location[1] < 0 ||
        (!(verify && has_ver4_loop40) && scalars.cache_location[1] + valid_tokens > PAGE)) {
        GGML_ABORT("axera qwen4exp: cache location %d/%d + %d outside %d pages\n",
                   scalars.cache_location[0], scalars.cache_location[1], valid_tokens, pages_dec);
    }
    if (positions) {
        for (int r = 0; r < n_valid; ++r) {
            if (positions[r] < 0 || positions[r] >= context) {
                GGML_ABORT("axera qwen4exp: position[%d]=%d outside -c %lld\n",
                           r, positions[r], (long long) context);
            }
        }
    }
    if (used("positions")) {
        require("positions", (size_t) T * sizeof(int32_t));
    }
    if (used("prefix")) {
        require("prefix", sizeof(prefix));
    }
    if (used("kv_length")) {
        require("kv_length", sizeof(kvlen));
    }
    if (used("query_count")) {
        require("query_count", sizeof(qcount));
    }
    if (used("cache_location")) {
        require("cache_location", sizeof(scalars.cache_location));
    }
    if (used("cos_block_base")) {
        require("cos_block_base", sizeof(cbb));
    }
    if ((is_pre || verify) && used("valid_tokens")) {
        require("valid_tokens", sizeof(valid_tokens));
    }
    {
        axera_timer ts(verify && df7_prof_gen ? "df7 ver prep: scalar writes+flush" : nullptr);
        if (const auto it = dc.find("positions"); it != dc.end() && used("positions")) {
            memcpy(it->second->vir, positions, (size_t) T * sizeof(int32_t));
        }
        auto put_i32 = [&](const char * name, const void * src) {
            if (const auto it = dc.find(name); it != dc.end() && used(name)) {
                memcpy(it->second->vir, src, db.at(name));
            }
        };
        put_i32("prefix", &prefix);
        put_i32("kv_length", &kvlen);
        put_i32("query_count", &qcount);
        put_i32("cache_location", scalars.cache_location);
        put_i32("cos_block_base", &cbb);
        if (is_pre || verify) {
            put_i32("valid_tokens", &valid_tokens);
        }
        for (const char * n : { "positions", "prefix", "kv_length", "query_count", "cache_location", "cos_block_base",
                                "valid_tokens" }) {
            if (dc.count(n) && used(n)) {
                flush_range(dc.at(n), dc.at(n)->vir, db.at(n));
            }
        }
    }
    if (used("q_cos") || used("index_cos")) {
        axera_timer tr(verify && df7_prof_gen ? "df7 ver prep: rope" : nullptr);
        fill_rope(c0, T, prefill_call ? (T + index_compress - 1) / index_compress : index_compress, is_pre,
                  positions, pos4, mrope, verify, n_valid, prefill_page);
    }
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
    if (const char * dd = is_pre ? std::getenv("GGML_AXERA_Q38FN_DYN_DIR") : nullptr) {
        // bring-up: the dynamic inputs of the prefill call, one file per tensor
        for (const io_desc & d : k.desc->in) {
            if (!dynamic_names.count(d.name)) continue;
            const std::string path = std::string(dd) + "/" + d.name + ".bin";
            if (FILE * f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(dyn.at(d.name)->vir, 1, d.bytes, f);
                std::fclose(f);
            }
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

static void logits_probe(int64_t cell, const float * s, int vocab) {
    const char * dir = std::getenv("GGML_AXERA_Q38FN_LOGITS_DIR");
    if (!dir) {
        return;
    }
    size_t nan_n = 0, inf_n = 0;
    float  max_v = -INFINITY;
    int    argmax = -1;
    for (int i = 0; i < vocab; ++i) {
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
        std::fwrite(s, sizeof(float), (size_t) vocab, f);
        std::fclose(f);
    }
}

void qwen4exp::publish(const axera_cmm & out, int src_row, ggml_tensor * logits, int graph_row, int64_t cell) {
    axera_timer timer(dflash_active ? "qwen4exp host_publish_dec" : "qwen4exp host_publish");
    const float * s = (const float *) out->vir + (size_t) src_row * vocab;
    invalidate_range(out, (void *) s, (size_t) vocab * sizeof(float));
    float * d = (float *) ((char *) logits->data + (size_t) graph_row * logits->nb[1]);
    memcpy(d, s, (size_t) vocab * sizeof(float));
    logits_probe(cell, s, vocab);
    if (getenv("GGML_AXERA_DFLASH_DEBUG")) {
        static int dbg_pub_n = 0;
        if (dbg_pub_n < 4096) {
            ++dbg_pub_n;
            int b1 = -1, b2 = -1;
            float v1 = -INFINITY, v2 = -INFINITY;
            for (int i = 0; i < vocab; ++i) {
                const float v = s[i];
                if (v > v1) {
                    v2 = v1; b2 = b1;
                    v1 = v;  b1 = i;
                } else if (v > v2) {
                    v2 = v;  b2 = i;
                }
            }
            fprintf(stderr, "DFLASHDBG publish cell=%lld row=%d tok1=%d:%.6f tok2=%d:%.6f margin=%.6f\n",
                    (long long) cell, graph_row, b1, v1, b2, v2, v1 - v2);
            fflush(stderr);
        }
    }
    if (ggml_backend_buffer_is_axera(logits->buffer)) {
        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
        ctx->flush(d, (size_t) vocab * sizeof(float));
        ctx->clean_p     = d;
        ctx->clean_n     = (size_t) vocab * sizeof(float);
        ctx->clean_epoch = axera_graph_epoch;
    }
}

void qwen4exp::publish_many(const axera_cmm & out, const int * src_rows, const int * graph_rows, int n,
                            ggml_tensor * logits, int64_t cell_base) {
    if (n <= 0) {
        return;
    }
    // df7: generation-only.  publish_many() is also used by prompt prefill.
    const bool df7_prof = df7_prof_gen;
    axera_timer timer(df7_prof ? "df7 ver readback: publish many" : "qwen4exp host_publish");
    const size_t row_b = (size_t) vocab * sizeof(float);
    const uint8_t * base = (const uint8_t *) out->vir;

    bool src_contig = true;
    for (int i = 1; i < n; ++i) {
        if (src_rows[i] != src_rows[0] + i) {
            src_contig = false;
            break;
        }
    }
    {
        axera_timer ti(df7_prof ? "df7 ver readback: logits invalidate" : nullptr);
        if (src_contig) {
            invalidate_range(out, (void *) (base + (size_t) src_rows[0] * row_b), (size_t) n * row_b);
        } else {
            for (int i = 0; i < n; ++i) {
                invalidate_range(out, (void *) (base + (size_t) src_rows[i] * row_b), row_b);
            }
        }
    }

    bool dst_contig = logits->nb[1] == (int64_t) row_b;
    for (int i = 1; i < n && dst_contig; ++i) {
        if (graph_rows[i] != graph_rows[0] + i) {
            dst_contig = false;
        }
    }
    {
        axera_timer tc(df7_prof ? "df7 ver readback: logits memcpy" : nullptr);
        if (src_contig && dst_contig) {
            memcpy((char *) logits->data + (size_t) graph_rows[0] * logits->nb[1],
                   base + (size_t) src_rows[0] * row_b, (size_t) n * row_b);
        } else {
            for (int i = 0; i < n; ++i) {
                memcpy((char *) logits->data + (size_t) graph_rows[i] * logits->nb[1],
                       base + (size_t) src_rows[i] * row_b, row_b);
            }
        }
    }
    {
        axera_timer tp(df7_prof ? "df7 ver readback: logits probe" : nullptr);
        for (int i = 0; i < n; ++i) {
            logits_probe(cell_base + src_rows[i], (const float *) (base + (size_t) src_rows[i] * row_b), vocab);
        }
    }

    if (ggml_backend_buffer_is_axera(logits->buffer)) {
        axera_timer tf(df7_prof ? "df7 ver readback: logits flush" : nullptr);
        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
        char * lo = nullptr;
        char * hi = nullptr;
        for (int i = 0; i < n; ++i) {
            char * d = (char *) logits->data + (size_t) graph_rows[i] * logits->nb[1];
            if (!lo || d < lo) {
                lo = d;
            }
            if (!hi || d + row_b > hi) {
                hi = d + row_b;
            }
        }
        const size_t span = (size_t) (hi - lo);
        ctx->flush(lo, span);
        ctx->clean_p     = lo;
        ctx->clean_n     = span;
        ctx->clean_epoch = axera_graph_epoch;
    }
}

void qwen4exp::dump_sequence_decode_state(int64_t c0) {
    const char * dir = std::getenv("GGML_AXERA_Q38FN_STATE_HASH_DIR");
    if (!dir) {
        return;
    }
    if (mkdir(dir, 0777) != 0 && errno != EEXIST) {
        GGML_LOG_WARN("axera qwen4exp: cannot make state hash directory %s: %s\n", dir, strerror(errno));
        return;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/sequence_%04llu_cell_%06lld.txt", dir,
             (unsigned long long) sequence_id, (long long) c0);
    FILE * f = std::fopen(path, "w");
    if (!f) {
        GGML_LOG_WARN("axera qwen4exp: cannot write state hash file %s: %s\n", path, strerror(errno));
        return;
    }

    auto dump_map = [&](const char * side, std::map<std::string, axera_cmm> & m, const std::map<std::string, size_t> & b) {
        for (auto & [n, c] : m) {
            const size_t bytes = b.at(n);
            if (!c->nc) {
                c->invalidate(c->vir, bytes);
            }
            fprintf(f, "%s/%s bytes=%zu hash=%016llx\n", side, n.c_str(), bytes,
                    (unsigned long long) qwen4exp_state::fnv1a(c->vir, bytes));
        }
    };
    dump_map("pre", state_pre, state_pre_b);
    dump_map("dec", state_dec, state_dec_b);
    dump_map("pre_dyn", dyn_pre, dyn_pre_b);
    dump_map("dec_dyn", dyn_dec, dyn_dec_b);

    auto scalar = [](std::map<std::string, axera_cmm> & m, const std::map<std::string, size_t> & b,
                     const char * name, size_t element = 0) -> long long {
        auto it = m.find(name);
        if (it == m.end() || b.at(name) < (element + 1) * sizeof(int32_t)) {
            return -1;
        }
        if (!it->second->nc) {
            it->second->invalidate(it->second->vir, b.at(name));
        }
        return ((const int32_t *) it->second->vir)[element];
    };
    const float active = [&]() -> float {
        auto it = dyn_pre.find("state_active");
        if (it == dyn_pre.end() || dyn_pre_b.at("state_active") < sizeof(float)) {
            return -1.0f;
        }
        if (!it->second->nc) {
            it->second->invalidate(it->second->vir, dyn_pre_b.at("state_active"));
        }
        float v;
        memcpy(&v, it->second->vir, sizeof(v));
        return v;
    }();
    fprintf(f, "host sequence=%llu first_decode_cell=%lld cell=%lld tok_hist=%zu tokens_hash=%016llx\n",
            (unsigned long long) sequence_id, (long long) c0, (long long) cell, tok_hist.size(),
            (unsigned long long) qwen4exp_state::fnv1a(tok_hist.data(), tok_hist.size() * sizeof(tok_hist[0])));
    fprintf(f, "pre prefix=%lld kv_length=%lld query_count=%lld cache_location=%lld,%lld cos_block_base=%lld "
               "valid_tokens=%lld state_active=%.9g\n",
            scalar(dyn_pre, dyn_pre_b, "prefix"), scalar(dyn_pre, dyn_pre_b, "kv_length"),
            scalar(dyn_pre, dyn_pre_b, "query_count"), scalar(dyn_pre, dyn_pre_b, "cache_location", 0),
            scalar(dyn_pre, dyn_pre_b, "cache_location", 1), scalar(dyn_pre, dyn_pre_b, "cos_block_base"),
            scalar(dyn_pre, dyn_pre_b, "valid_tokens"), active);
    fprintf(f, "dec prefix=%lld kv_length=%lld query_count=%lld cache_location=%lld,%lld cos_block_base=%lld "
               "valid_tokens=%lld\n",
            scalar(dyn_dec, dyn_dec_b, "prefix"), scalar(dyn_dec, dyn_dec_b, "kv_length"),
            scalar(dyn_dec, dyn_dec_b, "query_count"), scalar(dyn_dec, dyn_dec_b, "cache_location", 0),
            scalar(dyn_dec, dyn_dec_b, "cache_location", 1), scalar(dyn_dec, dyn_dec_b, "cos_block_base"),
            scalar(dyn_dec, dyn_dec_b, "valid_tokens"));
    std::fclose(f);
    GGML_LOG_INFO("axera qwen4exp: sequence %llu state hashes before first decode at cell %lld: %s\n",
                  (unsigned long long) sequence_id, (long long) c0, path);
}

void qwen4exp::prewarm(ggml_cgraph * g) {
    const auto & t = names.of(g);
    if (names.find("mtp_h_input")) {
        if (inited) {
            ensure_mtp_ready();
        }
        return;
    }
    ggml_tensor * anchor = names.find("blk.0.hc_attn_norm.weight");
    if (!anchor) {
        return;
    }
    const void * w0 = anchor->data;
    if (!inited || w0 != bound) {
        init(t);
        inited = true;
        bound = w0;
    }
    {
        const char * e = std::getenv("GGML_AXERA_DFLASH_ACTIVE");
        const bool want = e && *e && std::atoi(e) != 0;
        if (want && !dflash_ready) {
            init_dflash();
        }
        dflash_active = want && dflash_ready;
    }
}

ggml_status qwen4exp::compute(ggml_cgraph * g) {
    const auto & t = names.of(g);
    if (names.find("mtp_h_input")) {
        return compute_mtp(g);
    }
    // df7: capture before verify_rewind() clears dflash_decode_round, so a
    // generation verify call is distinguished from prompt-chunk verify calls.
    const bool df7_gen_call = dflash_decode_round;
    df7_bool_scope    df7_gen_scope(df7_prof_gen, df7_gen_call);
    axera_prof_df7_gen_guard df7_gen_kernel_guard(df7_gen_call || g_axera_prof_df7_gen);
    axera_timer       df7_outer(df7_gen_call ? "df7 model: generation compute" : nullptr);
    axera_timer       df7_preamble(df7_gen_call ? "df7 ver prep: preamble total" : nullptr);
    ggml_tensor * logits = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    ggml_tensor * inp_tokens = names.find("inp_tokens");
    ggml_tensor * input_embed = names.find("model.input_embed");
    if (!logits || !inp_pos || !inp_tokens || !input_embed) {
        GGML_LOG_ERROR("axera qwen4exp: a graph of %d nodes without "
                       "result_output/inp_pos/inp_tokens/model.input_embed (-ngl 99?)\n", g->n_nodes);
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
    if (logits->type != GGML_TYPE_F32 || logits->ne[0] != vocab) {
        GGML_ABORT("axera qwen4exp: graph logits is %s [%lld,%lld], expected F32 [%d,*]\n",
                   ggml_type_name(logits->type), (long long) logits->ne[0], (long long) logits->ne[1], vocab);
    }
    if (inp_tokens->type != GGML_TYPE_I32) {
        GGML_ABORT("axera qwen4exp: inp_tokens is not I32\n");
    }
    const int T = (int) inp_tokens->ne[0];
    if (T <= 0) {
        GGML_ABORT("axera qwen4exp: empty token batch\n");
    }
    const char * prof_call_env = std::getenv("GGML_AXERA_Q4E_PROF_CALL");
    const bool prof_call = prof_call_env && *prof_call_env && std::atoi(prof_call_env) != 0;
    const auto prof_call_t0 = std::chrono::steady_clock::now();
    const int32_t * text_tokens = (const int32_t *) inp_tokens->data;
    std::vector<int32_t> p4((size_t) T * 4), pos(T), lin(T);
    const int32_t * gp = (const int32_t *) inp_pos->data;
    const bool mr = inp_pos->ne[0] == 4 * (int64_t) T;
    if (inp_pos->ne[0] == T) {
        memcpy(pos.data(), gp, (size_t) T * sizeof(int32_t));
        for (int i = 0; i < T; ++i) {
            for (int a = 0; a < 4; ++a) p4[(size_t) i * 4 + a] = pos[i];
        }
    } else if (mr) {
        for (int i = 0; i < T; ++i) {
            for (int a = 0; a < 4; ++a) p4[(size_t) i * 4 + a] = gp[(size_t) a * T + i];
            pos[i] = p4[(size_t) i * 4];
        }
    } else {
        GGML_ABORT("axera qwen4exp: inp_pos has %lld elements for %d tokens\n", (long long) inp_pos->ne[0], T);
    }

    const bool embd_batch = input_embed->op == GGML_OP_NONE;
    const bool mixed_batch = input_embed->op == GGML_OP_SET_ROWS;
    if (!embd_batch && !mixed_batch && input_embed->op != GGML_OP_GET_ROWS) {
        GGML_ABORT("axera qwen4exp: model.input_embed is %s, expected a token, embedding, or mixed batch\n",
                   ggml_op_name(input_embed->op));
    }
    const bool image_rows = embd_batch || mixed_batch;
    bool nonuniform = false;
    for (int i = 0; i < T && !nonuniform; ++i) {
        nonuniform = p4[(size_t) i * 4 + 1] != p4[(size_t) i * 4] ||
                     p4[(size_t) i * 4 + 2] != p4[(size_t) i * 4];
    }
    int64_t c0 = pos[0];
    bool mrope = false;
    const bool ver_rewind_pos = ver_pending && pos[0] > ver_c0 && pos[0] <= ver_c0 + ver_rows;
    if (mr && (image_rows || nonuniform || (pos[0] > 0 && cell != pos[0] && !ver_rewind_pos))) {
        c0 = pos[0] == 0 ? 0 : cell;
        mrope = true;
    }
    if (!mrope) {
        for (int i = 1; i < T; ++i) {
            if (pos[i] != pos[0] + i) {
                GGML_LOG_ERROR("axera qwen4exp: a batch of non-consecutive positions (%d, %d)\n", pos[0], pos[i]);
                return GGML_STATUS_FAILED;
            }
        }
    }
    for (int i = 0; i < T; ++i) lin[i] = (int32_t) (c0 + i);
    if (c0 < 0 || c0 + T > context) {
        GGML_LOG_ERROR("axera qwen4exp: batch %lld + %d is outside the %lld-cell context\n", (long long) c0, T,
                       (long long) context);
        return GGML_STATUS_FAILED;
    }
    const bool nondet_outer = !nondet_replaying && !warmup_active() && c0 == 0 &&
        layered_plan.layer_first && [] {
            const char * e = std::getenv("GGML_AXERA_Q4E_NONDET");
            return e && *e && std::atoi(e) != 0;
        }();
    if (nondet_outer) {
        const char * runs = std::getenv("GGML_AXERA_Q4E_NONDET_RUNS");
        const char * toks = std::getenv("GGML_AXERA_Q4E_NONDET_TOKENS");
        nondet_runs = runs && *runs ? std::max(2, std::atoi(runs)) : 3;
        nondet_token_cap = toks && *toks ? std::max(1, std::atoi(toks)) : 8;
        nondet_capture = true;
        nondet_current.clear();
        nondet_baseline.clear();
        nondet_prev.clear();
        nondet_state_baseline.clear();
        nondet_prev_state.clear();
        nondet_have_prev = false;
        nondet_have_first = false;
        nondet_have_inputs = false;
        nondet_inputs_baseline.fill(0);
        nondet_inputs_prev.fill(0);
        nondet_state_start = 0;
        nondet_state_start_baseline = 0;
        std::fprintf(stderr,
                     "qwen4exp nondet: replaying this c0=0 prefill %d times, %d rows per page\n",
                     nondet_runs, nondet_token_cap);
    }
    if (c0 == 0) {
        // A warmup ends with a full reset, and the CMM allocator starts zeroed,
        // so the next c0=0 request has no kernel-written state to clear.  Keep
        // the reset for every request that actually ran (or is replaying verify
        // state), and keep an A/B switch to force the old unconditional clear.
        const bool skip_clean = [] {
            const char * e = std::getenv("GGML_AXERA_Q4E_RESET_SKIP_CLEAN");
            return !e || !*e || std::atoi(e) != 0;
        }();
        const bool state_dirty = state_owner != state_side::none || cell != 0 || !tok_hist.empty() || ver_pending;
        if (!skip_clean || state_dirty) {
            reset_state();
        }
        ++sequence_id;
        sequence_decode_dumped = false;
        if (nondet_capture) {
            using qwen4exp_nondet::fnv1a;
            uint64_t h = 1469598103934665603ull;
            for (const auto & [name, c] : state_pre) {
                const size_t bytes = state_pre_b.at(name);
                invalidate_range(c, c->vir, bytes);
                h = fnv1a(c->vir, bytes, h);
            }
            nondet_state_start = h;
        }
    } else if (ver_pending) {
        if (c0 > ver_c0 && c0 <= ver_c0 + ver_rows) {
            verify_rewind(c0);
        } else if (c0 != ver_c0) {
            GGML_LOG_ERROR("axera qwen4exp: batch starts at %lld after verify round %lld+%d\n",
                           (long long) c0, (long long) ver_c0, ver_rows);
            return GGML_STATUS_FAILED;
        }
    }
    if (c0 != 0 && ((int64_t) tok_hist.size() != c0 || cell != c0)) {
        GGML_LOG_ERROR("axera qwen4exp: batch starts at %lld, state is at %lld with %zu tokens; replay is unsupported\n",
                       (long long) c0, (long long) cell, tok_hist.size());
        return GGML_STATUS_FAILED;
    }
    if (pos_hist.size() != tok_hist.size() * 4) {
        GGML_ABORT("axera qwen4exp: M-RoPE history has %zu cells for %zu tokens\n", pos_hist.size() / 4,
                   tok_hist.size());
    }
    // Make every row of this batch visible to the indexer before the first
    // decode row: a T=1 call rewrites the preceding pooled block, which may
    // have been completed by an earlier row of the same batch.
    last_was_mrope = mrope;
    pos_hist.insert(pos_hist.end(), p4.begin(), p4.end());

    prof_prefill_wall_ms = 0.0;
    prof_prefill_kernel_ms = 0.0;
    prof_full_kernel_ms = 0.0;
    prof_tail_kernel_ms = 0.0;
    prof_tail_decode_ms = 0.0;
    prof_full_pages = 0;
    prof_tail_tokens = 0;

    std::vector<int32_t> image_tokens;
    const int32_t * tokens = text_tokens;
    if (embd_batch) {
        image_tokens.assign((size_t) T, ngram.image);
        tokens = image_tokens.data();
        gather_embd_rows(input_embed, T);
    } else if (mixed_batch) {
        ggml_tensor * mixed_embd = names.find("inp_mixed_embd");
        if (!mixed_embd) {
            GGML_ABORT("axera qwen4exp: mixed batch has no inp_mixed_embd\n");
        }
        ggml_tensor * mixed_slots = names.find("inp_mixed_slots");
        ggml_tensor * mixed_ids   = names.find("inp_mixed_tokens");
        if (!mixed_slots || !mixed_ids) {
            GGML_ABORT("axera qwen4exp: mixed batch has no inp_mixed_slots/inp_mixed_tokens\n");
        }
        gather_mixed_rows(mixed_embd, mixed_slots, mixed_ids, T, image_tokens);
        tokens = image_tokens.data();
    } else {
        gather_token_rows(tokens, T);
    }
    gather_ngram(tokens, T, c0);
    if (nondet_capture) {
        nondet_record_inputs(tokens, T, p4.data());
    }

    const int n_out = (int) logits->ne[1];
    std::vector<int32_t> out_rows;
    std::vector<int> graph_to_out;
    {
        axera_timer to(df7_gen_call ? "df7 ver prep: out rows" : nullptr);
        llm_out_rows(g, names, n_out, T, out_rows);
        std::vector<int> graph_to_out_init((size_t) T, -1);
        for (int r = 0; r < n_out; ++r) {
            if (out_rows[r] < 0 || out_rows[r] >= T) {
                GGML_ABORT("axera qwen4exp: output row %d outside the %d-row batch\n", out_rows[r], T);
            }
            graph_to_out_init[out_rows[r]] = r;
        }
        graph_to_out = std::move(graph_to_out_init);
    }
    const char * dump_dir_env = std::getenv("GGML_AXERA_Q4E_DUMP");
    const char * dump_all_env = std::getenv("GGML_AXERA_Q4E_DUMP_ALL");
    const bool dump_all = dump_all_env && std::atoi(dump_all_env) != 0;
    if (dump_dir_env && *dump_dir_env && (dump_all || c0 == 0)) {
        mkdir(dump_dir_env, 0777);
        char path[1024];
        if (dump_all) {
            std::snprintf(path, sizeof(path), "%s/tokens_c%04lld.txt", dump_dir_env, (long long) c0);
        } else {
            std::snprintf(path, sizeof(path), "%s/tokens.txt", dump_dir_env);
        }
        if (FILE * f = std::fopen(path, "w")) {
            for (int r = 0; r < T; ++r) {
                std::fprintf(f, "%d\n", tokens[r]);
            }
            std::fclose(f);
        }
    }

    active_h_nextn = names.find("h_nextn");
    active_h_nextn_map = nullptr;
    if (active_h_nextn && (!(active_h_nextn->flags & GGML_TENSOR_FLAG_COMPUTE) || !active_h_nextn->data)) {
        active_h_nextn = nullptr;
    }
    if (active_h_nextn) {
        GGML_ASSERT(active_h_nextn->type == GGML_TYPE_F32 &&
                    active_h_nextn->ne[0] == (int64_t) branches * hidden &&
                    (active_h_nextn->ne[1] == T || active_h_nextn->ne[1] == n_out));
        if (active_h_nextn->ne[1] != T) {
            active_h_nextn_map = &graph_to_out;
        }
    }
    struct h_nextn_guard {
        qwen4exp * self;
        ~h_nextn_guard() {
            if (self->active_h_nextn && ggml_backend_buffer_is_axera(self->active_h_nextn->buffer)) {
                auto * dctx = (ggml_backend_axera_buffer_context *) self->active_h_nextn->buffer->context;
                dctx->flush(self->active_h_nextn->data, ggml_nbytes(self->active_h_nextn));
                dctx->clean_p     = self->active_h_nextn->data;
                dctx->clean_n     = ggml_nbytes(self->active_h_nextn);
                dctx->clean_epoch = axera_graph_epoch;
            }
            self->active_h_nextn = nullptr;
            self->active_h_nextn_map = nullptr;
        }
    } hn_guard{ this };

    std::vector<int32_t> one_pos(1);
    auto decode_row = [&](int64_t r) {
        const int64_t cc = c0 + r;
        one_pos[0] = (int32_t) cc;
        const int32_t * rp4 = mrope ? p4.data() + (size_t) r * 4 : nullptr;
        // The decode call consumes row r of the already gathered batches.
        fill_dynamic(false, cc, 1, one_pos.data(), rp4, mrope, false, r);
        if (!sequence_decode_dumped) {
            dump_sequence_decode_state(cc);
            sequence_decode_dumped = true;
        }
        axera_timer td("qwen4exp decode1");
        if (layered_dec) {
            run_layered_decode(cc, (int) r);
        } else {
            run(*dec, false);
        }
        td.stop();
        if (active_h_nextn && layered_dec) {
            export_h_nextn_rows(layered_dec_rt.res[1], 0, r, 1);
        }
        if (graph_to_out[r] >= 0) {
            publish(layered_dec ? layered_dec_rt.logits : out_dec, 0, logits, graph_to_out[r], cc);
        }
        if (const char * each = std::getenv("GGML_AXERA_Q38FN_STATE_EACH_DIR")) {
            for (auto & [n, c] : state_dec) {
                const size_t bytes = state_dec_b[n];
                invalidate_range(c, c->vir, bytes);
                char path[1024];
                snprintf(path, sizeof(path), "%s/%s_tok%06lld.bin", each, n.c_str(), (long long) cc);
                FILE * f = std::fopen(path, "wb");
                if (f) {
                    std::fwrite(c->vir, 1, bytes, f);
                    std::fclose(f);
                }
            }
        }
        cell = cc + 1;
    };

    df7_preamble.stop();
    const bool ver4_force = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_VERIFY4");
        return e && *e && std::atoi(e) != 0;
    }();
    if (layered && has_ver4_loop40 && (mtp_spec_active || ver4_force || dflash_active) &&
        c0 >= (dflash_active ? 0 : 1) && T >= (dflash_active ? 1 : 2) && T <= ver4_batch_rows &&
        (n_out == T || dflash_active) && !mrope) {
        if (state_owner == state_side::prefill) {
            axera_timer tc(df7_prof_gen ? "df7 ver prep: prefill-to-decode copy" : nullptr);
            copy_prefill_to_decode(true);
        }
        state_owner = state_side::decode;
        axera_timer tv4(df7_prof_gen ? "df7 ver total: fused call" : nullptr);
        // A prompt batch (only its last row is wanted) goes through the verify
        // kernel one row at a time: row 0 always has its complete expert set, so
        // the committed state is the lossless one, and the draft still gets the
        // taps of every prompt token.
        static const bool prompt_rowwise_env = [] {
            const char * e = std::getenv("GGML_AXERA_DFLASH_PROMPT_ROWWISE");
            return e && *e && std::atoi(e) != 0;
        }();
        const bool prompt_rowwise = prompt_rowwise_env && dflash_active && !ver4_segmented && T > 1 &&
                                    (n_out == 0 || (n_out == 1 && graph_to_out[T - 1] >= 0));
        const int  ver_row_base = prompt_rowwise ? T - 1 : 0;
        if (prompt_rowwise) {
            const size_t th_n = tok_hist.size();
            const std::vector<int32_t> ph_keep = pos_hist;
            for (int r = 0; r < T; ++r) {
                run_verify4_loop40(c0 + r, r, 1, lin.data() + r, nullptr, false);
                if (r + 1 < T) {
                    verify_rewind(c0 + r + 1);
                    tok_hist.resize(th_n);
                    pos_hist = ph_keep;
                }
            }
        } else {
            run_verify4_loop40(c0, 0, T, lin.data(), nullptr, false);
        }
        tv4.stop();
        static int dbg_verify_n = 0;
        if (getenv("GGML_AXERA_DFLASH_DEBUG") && dbg_verify_n < 8) {
            ++dbg_verify_n;
            const axera_cmm & dbg_ids_cmm = ver4_segmented ? ver4_batch_top_ids : ver4_top_ids;
            const axera_cmm & dbg_vals_cmm = ver4_segmented ? ver4_batch_top_vals : ver4_top_vals;
            const int32_t * dbg_ids  = (const int32_t *) dbg_ids_cmm->vir;
            const float   * dbg_vals = (const float   *) dbg_vals_cmm->vir;
            invalidate_range(dbg_ids_cmm, dbg_ids_cmm->vir, ver4_segmented ? ver4_batch_top_ids_b : ver4_top_ids_b);
            invalidate_range(dbg_vals_cmm, dbg_vals_cmm->vir, ver4_segmented ? ver4_batch_top_vals_b : ver4_top_vals_b);
            fprintf(stderr, "DFLASHDBG verify4 c0=%lld T=%d", (long long) c0, T);
            for (int r = 0; r < T; ++r) {
                fprintf(stderr, " %d:%.6f", dbg_ids[r], dbg_vals[r]);
            }
            fprintf(stderr, "\n");
            fflush(stderr);
        }
        // run_verify4_loop40 exports taps per (possibly segmented) call.
        if (active_h_nextn && !ver4_segmented) {
            axera_timer th(df7_prof_gen ? "df7 ver readback: h_nextn export" : nullptr);
            if (prompt_rowwise) {
                export_h_nextn_rows(ver4_res[1], 0, T - 1, 1);
            } else {
                export_h_nextn_rows(ver4_res[1], 0, 0, T);
            }
        }
        const axera_cmm & src_logits   = ver4_segmented ? ver4_batch_logits   : ver4_logits;
        const axera_cmm & src_top_ids  = ver4_segmented ? ver4_batch_top_ids  : ver4_top_ids;
        const axera_cmm & src_top_vals = ver4_segmented ? ver4_batch_top_vals : ver4_top_vals;
        int src_rows[8];
        int dst_rows[8];
        int pub_n = 0;
        {
            axera_timer tr(df7_prof_gen ? "df7 ver readback: row select" : nullptr);
            for (int row_idx = 0; row_idx < T; ++row_idx) {
                if (graph_to_out[row_idx] >= 0) {
                    src_rows[pub_n] = row_idx - ver_row_base;
                    dst_rows[pub_n] = graph_to_out[row_idx];
                    ++pub_n;
                }
            }
        }
        bool fast_published = false;
        if (ver4_head_has_argmax && axera::argmax_wanted() && pub_n > 0) {
            bool dst_seq = true;
            for (int i = 0; i < pub_n; ++i) {
                if (dst_rows[i] != i) {
                    dst_seq = false;
                    break;
                }
            }
            if (dst_seq) {
                axera_timer pub_t(df7_prof_gen ? "df7 ver readback: argmax publish" : nullptr);
                {
                    axera_timer ti(df7_prof_gen ? "df7 ver readback: top invalidation" : nullptr);
                    invalidate_range(src_top_ids, src_top_ids->vir, ver4_segmented ? ver4_batch_top_ids_b : ver4_top_ids_b);
                    invalidate_range(src_top_vals, src_top_vals->vir, ver4_segmented ? ver4_batch_top_vals_b : ver4_top_vals_b);
                }
                const int32_t * raw_ids  = (const int32_t *) src_top_ids->vir;
                const float   * raw_vals = (const float *) src_top_vals->vir;
                int32_t pids[8];
                float   pvals[8];
                {
                    axera_timer tp(df7_prof_gen ? "df7 ver readback: top pick" : nullptr);
                    for (int i = 0; i < pub_n; ++i) {
                        pids[i]  = raw_ids[src_rows[i]];
                        pvals[i] = raw_vals[src_rows[i]];
                    }
                }
                bool published;
                {
                    axera_timer td(df7_prof_gen ? "df7 ver readback: dense argmax" : nullptr);
                    published = axera::argmax_publish(pids, pvals, pub_n, logits->data, (size_t) logits->nb[1]);
                }
                if (published) {
                    axera_timer tw(df7_prof_gen ? "df7 ver readback: top value write" : nullptr);
                    for (int i = 0; i < pub_n; ++i) {
                        float * d = (float *) ((char *) logits->data + (size_t) dst_rows[i] * logits->nb[1]);
                        if (pids[i] >= 0 && pids[i] < vocab) {
                            d[pids[i]] = pvals[i];
                        }
                    }
                    if (ggml_backend_buffer_is_axera(logits->buffer)) {
                        axera_timer tm(df7_prof_gen ? "df7 ver readback: clean markers" : nullptr);
                        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                        ctx->clean_p     = logits->data;
                        ctx->clean_n     = (size_t) pub_n * (size_t) logits->nb[1];
                        ctx->clean_epoch = axera_graph_epoch;
                    }
                    fast_published = true;
                }
            }
        }
        if (!fast_published) {
            publish_many(src_logits, src_rows, dst_rows, pub_n, logits, c0);
        }
        if ((getenv("GGML_AXERA_DFLASH_DEBUG") || getenv("GGML_AXERA_DFLASH_VROW")) &&
            (!dflash_active || dflash_decode_round)) {
            static int dbg_vrow_n = 0;
            const char * vrow_min_s = getenv("GGML_AXERA_DFLASH_VROW_MIN_CELL");
            const long long vrow_min = vrow_min_s ? atoll(vrow_min_s) : (long long) LLONG_MIN;
            if (dbg_vrow_n < 4096) {
                invalidate_range(src_logits, src_logits->vir,
                                 (size_t) T * (size_t) vocab * sizeof(float));
                const float * rows = (const float *) src_logits->vir;
                for (int r = 0; r < T && dbg_vrow_n < 4096; ++r) {
                    if (c0 + r < vrow_min) {
                        continue;
                    }
                    ++dbg_vrow_n;
                    const float * s = rows + (size_t) r * (size_t) vocab;
                    int b1 = -1, b2 = -1;
                    float v1 = -INFINITY, v2 = -INFINITY;
                    for (int i = 0; i < vocab; ++i) {
                        const float v = s[i];
                        if (v > v1) {
                            v2 = v1; b2 = b1;
                            v1 = v;  b1 = i;
                        } else if (v > v2) {
                            v2 = v;  b2 = i;
                        }
                    }
                    fprintf(stderr,
                            "DFLASHDBG vrow cell=%lld row=%d tok1=%d:%.6f tok2=%d:%.6f margin=%.6f\n",
                            (long long) (c0 + r), r, b1, v1, b2, v2, v1 - v2);
                }
                fflush(stderr);
            }
        }
        {
            axera_timer tf(df7_prof_gen ? "df7 ver host: post publish" : nullptr);
            cell = c0 + T;
        }
    } else if (layered) {
        const int64_t aligned_start = c0 % PAGE == 0 ? c0 : c0 + (PAGE - c0 % PAGE);
        const int64_t after_prefix = c0 + T - aligned_start;
        const bool has_short_tail = after_prefix > 0 && after_prefix % PAGE != 0;
        // GGML_AXERA_Q4E_PREFILL_LAYERS is an old pre-r15 name with no reader;
        // leaving it unset is the board-validated one-layer-per-call schedule.
        // Unset means "follow the manifest": a package that ships tail-capable
        // GDN/QSA/PLE kernels and sets prefill_layers.tail_prefill=true gets
        // tail prefill by default.  =0 forces the old tail-through-decode
        // path; =1 requires the manifest to advertise support (aborts below
        // otherwise).
        const char * tail_env = std::getenv("GGML_AXERA_Q4E_TAIL_PREFILL");
        const bool tail_env_set = tail_env && *tail_env;
        const bool tail_prefill = tail_env_set
            ? (std::atoi(tail_env) != 0)
            : layered_plan.tail_prefill;
        if (tail_prefill) {
            if (!layered_plan.layer_first) {
                GGML_ABORT("axera qwen4exp: GGML_AXERA_Q4E_TAIL_PREFILL requires layer-first prefill; "
                           "the manifest has prefill_layers v1\n");
            }
            if (!layered_plan.tail_prefill) {
                GGML_ABORT("axera qwen4exp: tail prefill requested, but prefill_layers.tail_prefill is false. "
                           "The package's kernels must implement valid_tokens for GDN/QSA *including the "
                           "QSA indexer raw/pooled cache* and valid-state semantics for PLE before the "
                           "manifest may set tail_prefill=true.\n");
            }
        }
        // The live recurrent state and KV rows already sit at c0, so an append
        // that starts mid-page can finish that page through prefill instead of
        // decoding up to 255 single rows.  cache_location carries c0 % PAGE as
        // the row offset; the kernels already support a short, zero-padded
        // page through valid_tokens.  Keep this off by default: the board
        // found that short appends corrupt multi-turn state.  Set
        // GGML_AXERA_Q4E_PARTIAL_PAGE_PREFILL=1 only for debugging.
        const int64_t aligned_end = c0 % PAGE == 0 ? c0 : c0 + (PAGE - c0 % PAGE);
        // Rows of the leading partial page that this batch actually fills.
        const int64_t lead_rows = std::min<int64_t>(aligned_end, c0 + T) - c0;
        // pre_qsa processes a page as two 128-row chunks.  If the leading
        // partial page has <=128 valid rows, the second chunk has
        // valid_tokens=0 and store_paged_kv's ``min(row, count-1)`` clamps
        // every lane to -1, scattering padding into a live cache row (seen
        // as a corrupt first appended row and, when the page is filled
        // exactly, as a corrupt whole block).  Only route the partial page
        // through the short-page prefill path when both chunks have real
        // rows; otherwise plan_batch decodes to the page boundary as the
        // published baseline does.
        const bool partial_safe = man.has("pre_qsa_causal") && aligned_end <= 2048 &&
            lead_rows > PAGE / 2;
        const char * partial_env = std::getenv("GGML_AXERA_Q4E_PARTIAL_PAGE_PREFILL");
        const bool partial_prefill = tail_prefill && layered_plan.layer_first && !mrope &&
            partial_safe && partial_env && *partial_env && std::atoi(partial_env) != 0;
        if (prof_call && c0 % PAGE != 0) {
            std::fprintf(stderr, "qwen4exp leading partial: c0=%lld T=%d lead_rows=%lld prefill=%d env=%s\n",
                         (long long) c0, T, (long long) lead_rows, (int) partial_prefill,
                         partial_env && *partial_env ? partial_env : "default");
        }
        // DFlash needs the HC taps of the most recent prompt tokens as draft
        // context.  A prompt batch wider than the verify kernel therefore sends
        // its last rows through the verify kernel in 8-row chunks (exactly what
        // an 8-token ubatch does) and everything before them through the
        // normal prefill/decode plan.
        static const int dflash_prompt_tail_env = [] {
            const char * e = std::getenv("GGML_AXERA_DFLASH_PROMPT_TAIL");
            return e && *e ? std::atoi(e) : 0;
        }();
        if (std::getenv("GGML_AXERA_DFTAIL_DEBUG") && T > ver4_batch_rows) {
            std::fprintf(stderr, "DFTAIL plan c0=%lld T=%d env=%d dflash=%d loop40=%d seg=%d mrope=%d n_out=%d last_out=%d\n",
                         (long long) c0, T, dflash_prompt_tail_env, (int) dflash_active, (int) has_ver4_loop40,
                         (int) ver4_segmented, (int) mrope, n_out, graph_to_out[T - 1]);
        }
        // PROMPT_TAIL < 0: every prompt row feeds the draft context.  Prefill
        // parts export their taps directly; rows the plan leaves to the decode
        // kernel go through the verify kernel instead.
        const bool hy_full = dflash_prompt_tail_env < 0 && dflash_active && has_ver4_loop40 && !ver4_segmented &&
                             !mrope && T > ver4_batch_rows && n_out == 1 && graph_to_out[T - 1] == 0;
        dflash_prefill_taps = hy_full;
        struct pretap_guard {
            bool & f;
            ~pretap_guard() { f = false; }
        } pretap_guard_{ dflash_prefill_taps };
        const int hy_tail = (dflash_prompt_tail_env > 0 && dflash_active && has_ver4_loop40 && !ver4_segmented &&
                             !mrope && T > ver4_batch_rows && n_out == 1 && graph_to_out[T - 1] == 0)
            ? std::min(dflash_prompt_tail_env, T - 1) : 0;
        std::vector<qwen4exp_state::batch_part> parts;
        try {
            parts = qwen4exp_state::plan_batch(c0, T - hy_tail, tail_prefill && layered_plan.layer_first,
                                               partial_prefill);
        } catch (const std::invalid_argument & err) {
            GGML_ABORT("axera qwen4exp: %s\n", err.what());
        }
        if (layered_plan.layer_first) {
            // Layer-first batches consecutive page-aligned prefill parts into
            // one call so a MoE tier can amortize over several pages.
            std::vector<qwen4exp_state::batch_part> merged;
            for (const qwen4exp_state::batch_part & part : parts) {
                if (part.kind == qwen4exp_state::batch_part_kind::prefill && !merged.empty() &&
                    merged.back().kind == qwen4exp_state::batch_part_kind::prefill &&
                    merged.back().start % PREFILL_ROWS == 0 &&
                    merged.back().start + merged.back().rows == part.start) {
                    merged.back().rows += part.rows;
                } else {
                    merged.push_back(part);
                }
            }
            parts = std::move(merged);
        }
        if (prof_call) {
            std::fprintf(stderr, "qwen4exp call: c0=%lld T=%d layer_first=%d tail_prefill=%d parts=%zu\n",
                         (long long) c0, T, (int) layered_plan.layer_first, (int) tail_prefill, parts.size());
            for (const qwen4exp_state::batch_part & part : parts) {
                std::fprintf(stderr, "qwen4exp part: %s start=%lld rows=%d\n",
                             part.kind == qwen4exp_state::batch_part_kind::prefill ? "prefill" : "decode",
                             (long long) part.start, part.rows);
            }
        }
        for (const qwen4exp_state::batch_part & part : parts) {
            const int64_t off = part.start - c0;
            if (part.kind == qwen4exp_state::batch_part_kind::prefill) {
                if (state_owner == state_side::decode) {
                    copy_decode_to_prefill(true);
                }
                state_owner = state_side::prefill;
                axera_timer tf("qwen4exp prefill256");
                run_layered_prefill(part.start, part.rows, off, lin.data() + off,
                                    mrope ? p4.data() + (size_t) off * 4 : nullptr, mrope,
                                    graph_to_out.data() + off, logits);
                tf.stop();
                if (!layered_plan.layer_first) {
                    // v1 prefill is one 256-row page; head ran once for it.
                    for (int r = 0; r < part.rows; ++r) {
                        if (graph_to_out[off + r] >= 0) {
                            publish(layered_rt.logits, r, logits, graph_to_out[off + r], part.start + r);
                        }
                    }
                }
                cell = part.start + part.rows;
                continue;
            }
            if (!dec && !layered_dec) {
                GGML_LOG_ERROR("axera qwen4exp: the manifest has neither decode_layers nor a fused decode kernel for rows %lld..%lld\n",
                               (long long) part.start, (long long) (part.start + part.rows));
                return GGML_STATUS_FAILED;
            }
            if (state_owner == state_side::prefill) {
                copy_prefill_to_decode(true);
            }
            state_owner = state_side::decode;
            if (hy_full) {
                const size_t               th_n    = tok_hist.size();
                const std::vector<int32_t> ph_keep = pos_hist;
                const int r_end = (int) off + part.rows;
                int n_last = 0;
                for (int r = (int) off; r < r_end; r += n_last) {
                    n_last = std::min(ver4_batch_rows, r_end - r);
                    run_verify4_loop40(c0 + r, r, n_last, lin.data() + r, nullptr, false);
                    export_ver4_taps_at(n_last, 0, r);
                    if (r + n_last < T) {
                        verify_rewind(c0 + r + n_last);
                        tok_hist.resize(th_n);
                        pos_hist = ph_keep;
                    }
                }
                if (r_end == T) {
                    int src1[1] = { n_last - 1 };
                    int dst1[1] = { 0 };
                    publish_many(ver4_logits, src1, dst1, 1, logits, c0 + T - n_last);
                }
                cell = c0 + r_end;
                continue;
            }
            if (layered_ver && part.rows == layered_ver_plan.rows && part.rows > 1) {
                const int64_t verify_c0 = part.start;
                const int32_t * vp4 = mrope ? p4.data() + (size_t) off * 4 : nullptr;
                fill_dynamic(false, verify_c0, part.rows, lin.data() + off, vp4, mrope, false, off,
                             nullptr, true);
                fill_rope(verify_c0, part.rows, 4, false, lin.data() + off, vp4, mrope, true);
                axera_timer tv("qwen4exp verify1");
                run_layered_verify(verify_c0, off);
                tv.stop();
                for (int64_t r = 0; r < part.rows; ++r) {
                    if (graph_to_out[off + r] >= 0) {
                        publish(layered_ver_rt.logits, (int) r, logits, graph_to_out[off + r],
                                verify_c0 + r);
                    }
                }
                cell = verify_c0 + part.rows;
                continue;
            }
            const bool decode_tail = part.start % PAGE == 0 && part.rows < PAGE;
            const auto tail_t0 = std::chrono::steady_clock::now();
            for (int64_t r = off; r < off + part.rows; ++r) {
                decode_row(r);
            }
            if (decode_tail) {
                prof_tail_decode_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tail_t0).count();
            }
        }
        if (hy_tail > 0) {
            if (state_owner == state_side::prefill) {
                copy_prefill_to_decode(true);
            }
            state_owner = state_side::decode;
            const size_t th_n = tok_hist.size();
            const std::vector<int32_t> ph_keep = pos_hist;
            const bool dbg_tail = std::getenv("GGML_AXERA_DFTAIL_DEBUG") != nullptr;
            int n_last = 0;
            for (int r = T - hy_tail; r < T; r += n_last) {
                n_last = std::min(ver4_batch_rows, T - r);
                run_verify4_loop40(c0 + r, r, n_last, lin.data() + r, nullptr, false);
                // the call exported its taps to graph rows [0, n); the draft
                // context reads them at the rows of this batch
                export_ver4_taps_at(n_last, 0, r);
                if (r + n_last < T) {
                    verify_rewind(c0 + r + n_last);
                    tok_hist.resize(th_n);
                    pos_hist = ph_keep;
                }
                if (dbg_tail) {
                    invalidate_range(ver4_top_ids, ver4_top_ids->vir, ver4_top_ids_b);
                    invalidate_range(ver4_top_vals, ver4_top_vals->vir, ver4_top_vals_b);
                    std::fprintf(stderr, "DFTAIL backend c0=%lld T=%d r=%d n=%d top0=%d:%.4f toplast=%d:%.4f\n",
                                 (long long) c0, T, r, n_last, ((const int32_t *) ver4_top_ids->vir)[0],
                                 ((const float *) ver4_top_vals->vir)[0],
                                 ((const int32_t *) ver4_top_ids->vir)[n_last - 1],
                                 ((const float *) ver4_top_vals->vir)[n_last - 1]);
                }
            }
            int  src1[1] = { n_last - 1 };
            int  dst1[1] = { 0 };
            bool fast1   = false;
            if (ver4_head_has_argmax && axera::argmax_wanted()) {
                invalidate_range(ver4_top_ids, ver4_top_ids->vir, ver4_top_ids_b);
                invalidate_range(ver4_top_vals, ver4_top_vals->vir, ver4_top_vals_b);
                int32_t pid  = ((const int32_t *) ver4_top_ids->vir)[n_last - 1];
                float   pval = ((const float *) ver4_top_vals->vir)[n_last - 1];
                if (axera::argmax_publish(&pid, &pval, 1, logits->data, (size_t) logits->nb[1])) {
                    float * d = (float *) logits->data;
                    if (pid >= 0 && pid < vocab) {
                        d[pid] = pval;
                    }
                    if (ggml_backend_buffer_is_axera(logits->buffer)) {
                        auto * bctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                        bctx->clean_p     = logits->data;
                        bctx->clean_n     = (size_t) logits->nb[1];
                        bctx->clean_epoch = axera_graph_epoch;
                    }
                    fast1 = true;
                }
            }
            if (!fast1) {
                publish_many(ver4_logits, src1, dst1, 1, logits, c0 + T - n_last);
            }
            cell = c0 + T;
        }
        // Optional: pay the prefill -> decode state transition (per-layer
        // memcpy + CMM invalidate/flush) at the end of the prompt instead of
        // on the first generated token.  Total time is unchanged; this only
        // makes the first decode token, and the reported tok/s, match steady
        // state.  Off by default so the board-validated path is unchanged.
        const char * eager_env = std::getenv("GGML_AXERA_Q4E_PRE_TO_DEC_EAGER");
        if (tail_prefill && has_short_tail && (dec || layered_dec) &&
            state_owner == state_side::prefill && eager_env && std::atoi(eager_env) != 0) {
            copy_prefill_to_decode(true);
            state_owner = state_side::decode;
        }
    } else {
        int64_t done = 0;
        if (c0 == 0 && T >= PREFILL_ROWS) {
            fill_dynamic(true, 0, PREFILL_ROWS, lin.data(), mrope ? p4.data() : nullptr, mrope, true);
            axera_timer tf("qwen4exp prefill256");
            run(*pre, true);
            tf.stop();
            if (dec) {
                copy_prefill_to_decode(false);
            }
            for (int r = 0; r < PREFILL_ROWS; ++r) {
                if (graph_to_out[r] >= 0) {
                    publish(out_pre, r, logits, graph_to_out[r], r);
                }
            }
            cell = done = PREFILL_ROWS;
        }
        if (done < T && !dec) {
            GGML_LOG_ERROR("axera qwen4exp: the manifest has no fused decode kernel for rows %lld..%d\n",
                           (long long) done, T);
            return GGML_STATUS_FAILED;
        }
        for (int64_t r = done; r < T; ++r) {
            decode_row(r);
        }
    }
    const char * state_dir = std::getenv("GGML_AXERA_Q38FN_STATE_DIR");
    if (state_dir) {
        if (state_owner == state_side::prefill && (dec || layered_dec)) {
            copy_prefill_to_decode(false);
            state_owner = state_side::decode;
        }
        for (auto & [n, c] : state_dec) {
            const size_t bytes = state_dec_b[n];
            invalidate_range(c, c->vir, bytes);
            char path[1024];
            snprintf(path, sizeof(path), "%s/%s_cell_%06lld.bin", state_dir, n.c_str(), (long long) c0);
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
    if (g_axera_prof.on && (prof_prefill_wall_ms > 0.0 || prof_tail_decode_ms > 0.0)) {
        std::fprintf(stderr,
                     "qwen4exp summary: full-page prefill %.1f ms / %lld pages = %.3f ms/page (kernel)\n",
                     prof_full_kernel_ms, (long long) prof_full_pages,
                     prof_full_pages ? prof_full_kernel_ms / (double) prof_full_pages : 0.0);
        if (prof_tail_tokens > 0) {
            std::fprintf(stderr,
                         "qwen4exp summary: tail prefill %.1f ms / %lld tokens = %.3f ms/token "
                         "(kernel, incl final MoE group)\n",
                         prof_tail_kernel_ms, (long long) prof_tail_tokens,
                         prof_tail_kernel_ms / (double) prof_tail_tokens);
        }
        if (prof_tail_decode_ms > 0.0) {
            std::fprintf(stderr,
                         "qwen4exp summary: tail decode %.1f ms (tail_prefill is off: manifest "
                         "tail_prefill=false or GGML_AXERA_Q4E_TAIL_PREFILL=0)\n",
                         prof_tail_decode_ms);
        }
        std::fprintf(stderr, "qwen4exp summary: kernel-out %.1f ms\n",
                     std::max(0.0, prof_prefill_wall_ms - prof_prefill_kernel_ms));
    }
    if (nondet_outer) {
        nondet_capture = false;
        nondet_baseline = std::move(nondet_current);
        nondet_current.clear();
        nondet_snapshot_state(nondet_state_baseline);
        nondet_inputs_baseline = nondet_inputs;
        nondet_state_start_baseline = nondet_state_start;
        nondet_prev = nondet_baseline;
        nondet_prev_state = nondet_state_baseline;
        nondet_inputs_prev = nondet_inputs_baseline;
        nondet_have_prev = true;
        auto print_inputs = [&](int run, bool have_ref) {
            std::fprintf(stderr,
                         "qwen4exp nondet run=%d inputs tokens=%016llx pos=%016llx xb=%016llx "
                         "ple=%016llx state_start=%016llx",
                         run, (unsigned long long) nondet_inputs[0],
                         (unsigned long long) nondet_inputs[1],
                         (unsigned long long) nondet_inputs[2],
                         (unsigned long long) nondet_inputs[3],
                         (unsigned long long) nondet_state_start);
            if (have_ref) {
                const bool same =
                    nondet_inputs == nondet_inputs_baseline &&
                    nondet_state_start == nondet_state_start_baseline;
                std::fprintf(stderr, " inputs_equal=%d state_start_equal=%d", (int) same,
                             (int) (nondet_state_start == nondet_state_start_baseline));
            }
            std::fprintf(stderr, "\n");
        };
        print_inputs(1, false);
        for (int run = 2; run <= nondet_runs; ++run) {
            nondet_replaying = true;
            nondet_capture = true;
            nondet_current.clear();
            const ggml_status st = compute(g);
            nondet_capture = false;
            nondet_replaying = false;
            if (st != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "qwen4exp nondet run=%d failed status=%d\n", run, (int) st);
                break;
            }
            print_inputs(run, true);
            if (!nondet_compare_against(nondet_baseline, nondet_state_baseline, run, "vs run=1", true)) {
                std::fprintf(stderr, "qwen4exp nondet run=%d vs run=1 identical\n", run);
            }
            if (nondet_have_prev) {
                const std::string prev_label = "vs run=" + std::to_string(run - 1);
                if (!nondet_compare_against(nondet_prev, nondet_prev_state, run,
                                            prev_label.c_str(), false)) {
                    std::fprintf(stderr, "qwen4exp nondet run=%d %s identical\n", run,
                                 prev_label.c_str());
                }
            }
            nondet_prev = nondet_current;
            nondet_snapshot_state(nondet_prev_state);
            nondet_inputs_prev = nondet_inputs;
            nondet_have_prev = true;
        }
        if (nondet_have_first) {
            std::fprintf(stderr, "NONDET first=%d/%s max_abs=%.9g cos=%.9f rows=%zu..%zu\n",
                         nondet_first.layer, nondet_first.role.c_str(), nondet_first.stat.max_abs,
                         nondet_first.stat.cos, nondet_first.stat.first_row,
                         nondet_first.stat.last_row);
        } else {
            std::fprintf(stderr, "NONDET first=none max_abs=0 cos=1\n");
        }
        std::fflush(stderr);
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

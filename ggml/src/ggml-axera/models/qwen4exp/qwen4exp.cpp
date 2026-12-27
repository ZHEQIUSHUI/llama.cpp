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
#include "qwen4exp_dflash2.h"
#include "qwen4exp_gguf_banks.h"
#include "qwen4exp_layers.h"
#include "qwen4exp_mtp.h"
#include "qwen4exp_ngram.h"
#include "qwen4exp_nondet.h"
#include "qwen4exp_ple_pages.h"
#include "qwen4exp_state.h"

#include "ggml-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace axera {
namespace {

// Tracks the bound blk.0.hc_attn_norm.weight data pointer once qwen4exp has finished init(t),
// allowing llama_model_qwen4exp::graph to emit a minimal stub graph for subsequent batches.
std::atomic<const void *> g_qwen4exp_bound_anchor{ nullptr };

constexpr int PAGE = 256;
constexpr int PREFILL_ROWS = 256;
constexpr size_t FLUSH_CHUNK = 512u << 20;

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

const std::set<std::string> state_names = {
    "qsa_cache", "qsa_raw", "qsa_pooled", "qsa_index_cache", "qsa_raw_tail",
    "gdn_state", "gdn_conv", "ple_state",
};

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
    uint32_t flags;
    uint32_t reserved;
    uint64_t sequence_uid;
};

struct q4e_state_bank {
    char     name[32];
    uint32_t side;
    uint32_t layers;
    uint64_t total_bytes;
    uint64_t stride;
    uint64_t used_bytes;
    uint64_t byte_offset;
};

static uint64_t next_q4e_sequence_uid() {
    static std::atomic<uint64_t> seq{ 0 };
    static const uint64_t seed = [] {
        const uint64_t t = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        const uint64_t p = (uint64_t) getpid();
        uint64_t x = t ^ (p * 0x9e3779b97f4a7c15ULL);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x ? x : 1ULL;
    }();
    uint64_t v = seed + (++seq) * 0x9e3779b97f4a7c15ULL;
    return v ? v : 1ULL;
}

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
    "gdn_conv_row0", "gdn_conv_row1", "gdn_conv_row2", "gdn_conv_row3",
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
    // Cache maintenance goes through one driver entry point.  Prefill stages
    // seed pages and PLE rows on workers while the main thread flushes its own
    // dynamic tensors, so serialize the calls; each range is small and this
    // removes a class of unexplained driver stalls without changing bytes.
    static std::mutex flush_mu;
    std::lock_guard<std::mutex> lk(flush_mu);
    uint8_t * q = (uint8_t *) p;
    while (n) {
        const size_t k = std::min(n, FLUSH_CHUNK);
        c->flush(q, k);
        q += k;
        n -= k;
    }
}

// The deferred prefill n-gram gather runs while the main thread prepares the
// next page's token seed.  Both are host-pool jobs, and axera_pool::run() may
// not be entered concurrently: the second job can overwrite the first job's
// function pointer while its workers are still inactive between items.  Give
// the gather its own small pool so the two jobs overlap safely.
static axera_pool & axera_ngram_pool() {
    static axera_pool * pool = [] {
        const char * e = std::getenv("AXERA_NGRAM_POOL_THREADS");
        const int    n = e ? std::atoi(e) : 0;
        return new axera_pool(n > 0 ? n : std::min(4, std::max(1,
            (int) std::thread::hardware_concurrency() - 1)));
    }();
    return *pool;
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

static std::string try_asset_path(const manifest & m, const char * name) {
    const std::string a = m.dir + "/" + name;
    struct stat st;
    if (stat(a.c_str(), &st) == 0) {
        return a;
    }
    const std::string b = m.dir + "/../" + name;
    if (stat(b.c_str(), &st) == 0) {
        return b;
    }
    return {};
}

static std::string asset_path(const manifest & m, const char * name) {
    const std::string p = try_asset_path(m, name);
    if (!p.empty()) {
        return p;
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

static void q8_row_f32(const uint8_t * src, int64_t n, float * dst, int branches,
                       size_t row_elems) {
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
            q8_row_f32_neon_32((const int8_t *) (src + 2),
                               ggml_fp16_to_fp32((ggml_fp16_t) h), dst + b * 32,
                               branches, row_elems);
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
            const float f = ggml_bf16_to_fp32(ggml_fp32_to_bf16(d * (float) q[j]));
            const size_t off = (size_t) b * 32 + j;
            for (int br = 0; br < branches; ++br) {
                dst[(size_t) br * row_elems + off] = f;
            }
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
    // chunk size does not change the bytes.  When backed by a mapped GGUF
    // file (which llama.cpp marks MADV_RANDOM), read chunks via parallel pread
    // to saturate NVMe instead of paying 4 KiB random page-fault stalls.
    int   map_fd  = -1;
    off_t map_off = 0;
    const bool use_pread = axera_mapped_file_slice(t, &map_fd, &map_off);
    constexpr int64_t CHUNK_ROWS = 256;
    const int64_t chunks = (N + CHUNK_ROWS - 1) / CHUNK_ROWS;
    axera_host_pool().run(chunks, [&](int64_t ci) {
        const int64_t r0 = ci * CHUNK_ROWS;
        const int64_t nr = std::min(CHUNK_ROWS, N - r0);
        thread_local std::vector<float> f;
        f.resize((size_t) nr * (size_t) K);
        const uint8_t * src = nullptr;
        thread_local std::vector<uint8_t> raw;
        if (use_pread) {
            const size_t bytes = (size_t) nr * (size_t) src_row_bytes;
            if (raw.size() < bytes) {
                raw.resize(bytes);
            }
            size_t got = 0;
            while (got < bytes) {
                const ssize_t r = pread(map_fd, raw.data() + got, bytes - got,
                                        map_off + (off_t) ((size_t) r0 * (size_t) src_row_bytes + got));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    GGML_ABORT("axera qwen4exp: pread failed on %s at row %lld\n", t->name, (long long) r0);
                }
                got += (size_t) r;
            }
            src = raw.data();
        } else {
            src = (const uint8_t *) t->data + (size_t) r0 * (size_t) src_row_bytes;
        }
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) src, f.data(), nr * K);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), dst.data() + (size_t) r0 * (size_t) dst_row_bytes,
                            0, nr, K, nullptr);
    });
    if (use_pread) {
        axera_bg_fadvise_dontneed(map_fd, map_off, (off_t) ggml_nbytes(t));
    }
}

class qwen4exp final : public model {
    enum class state_side {
        none,
        prefill,
        decode,
    };

  public:
    explicit qwen4exp(const manifest & m) : man(m) {
        // The target verifies one sampled token plus the draft chain, one row
        // per token.  Advertise rows - 1 so the speculative layer never builds
        // a batch that falls back to per-row decode.
        int chain_max = 1;
        auto it = m.kernels.find("ver_loop40");
        if (it != m.kernels.end()) {
            for (const io_desc & d : it->second.in) {
                if (d.name == "res_in" && !d.shape.empty() && d.shape[0] >= 2) {
                    chain_max = (int) d.shape[0] - 1;
                }
            }
        }
        axera::argmax_chain_set_max(chain_max);
        const char * df_dis = std::getenv("GGML_AXERA_DFLASH_DISABLE");
        if (!(df_dis && *df_dis && std::atoi(df_dis) != 0)) {
            const char * df_env = std::getenv("GGML_AXERA_DFLASH_DIR");
            const std::string cand = (df_env && *df_env) ? std::string(df_env) : man.dir;
            struct stat st{};
            if (stat((cand + "/dflash2-banks.json").c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                df2.discovered = true;
                df2.dir = cand;
                axera::dflash2_hooks hooks;
                hooks.set_active = [](bool active, void * user) {
                    static_cast<qwen4exp *>(user)->df2_set_active(active);
                };
                hooks.draft_direct = [](int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min,
                                        int32_t * out_ids, void * user) -> int {
                    return static_cast<qwen4exp *>(user)->run_df2_draft_direct(anchor_id, anchor_pos, n_max, p_min, out_ids);
                };
                hooks.draft_direct_batch = [](int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                              const int32_t * anchor_pos, const int * n_max, float p_min,
                                              int32_t * out_ids, int * out_got, void * user) -> int {
                    return static_cast<qwen4exp *>(user)->run_df2_draft_direct_batch(
                        n_reqs, seq_ids, anchor_ids, anchor_pos, n_max, p_min, out_ids, out_got);
                };
                hooks.notify_accept = [](int n_accepted_total, int32_t next_pos, void * user) {
                    static_cast<qwen4exp *>(user)->df2_notify_accept(n_accepted_total, next_pos);
                };
                hooks.notify_accept_seq = [](int32_t seq_id, int n_accepted_total, int32_t next_pos, void * user) {
                    static_cast<qwen4exp *>(user)->df2_notify_accept_seq(seq_id, n_accepted_total, next_pos);
                };
                hooks.notify_reset = [](int32_t pos_from, void * user) {
                    static_cast<qwen4exp *>(user)->df2_notify_reset(pos_from);
                };
                hooks.notify_reset_seq = [](int32_t seq_id, int32_t pos_from, void * user) {
                    static_cast<qwen4exp *>(user)->df2_notify_reset_seq(seq_id, pos_from);
                };
                hooks.set_prefill_rem = [](int64_t rem_after, void * user) {
                    static_cast<qwen4exp *>(user)->df2.prefill_rem_after = std::max<int64_t>(0, rem_after);
                };
                hooks.set_prefill_rem_seq = [](int32_t seq_id, int64_t rem_after, void * user) {
                    static_cast<qwen4exp *>(user)->df2_set_prefill_rem_seq(seq_id, rem_after);
                };
                hooks.has_8x4 = [](void * user) -> int {
                    return static_cast<qwen4exp *>(user)->df2_has_8x4() ? 1 : 0;
                };
                hooks.set_bypass_t1 = [](bool bypass, void * user) {
                    static_cast<qwen4exp *>(user)->df2.bypass_t1 = bypass;
                };
                hooks.user = this;
                axera::dflash2_register(hooks);
                GGML_LOG_INFO("axera qwen4exp: discovered direct NPU DFlash2 package at %s\n", df2.dir.c_str());
            }
        }
    }
    ~qwen4exp() override {
        const void * cur_bound = bound;
        if (cur_bound) {
            g_qwen4exp_bound_anchor.compare_exchange_strong(cur_bound, nullptr, std::memory_order_acq_rel);
        }
        axera::dflash2_unregister(this);
        axera::argmax_chain_set_direct(nullptr, nullptr);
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
    int last_state_status() const override { return last_seq_status; }

  private:
    struct layered_runtime {
        const qwen4exp_layers::plan * plan = nullptr;
        std::array<axera_cmm, 2>       res;
        std::map<std::string, size_t>  scratch_b;
        std::map<std::string, axera_cmm> scratch;
        axera_cmm logits;
        size_t    logits_b = 0;
    };

    // Prefill revisits the same kernel/step once per 256-row page.  The
    // weights, state and scratch pointers are fixed; only a handful of
    // residual/staging entries move by a page-sized offset.  Cache the bound
    // IO vector per step and patch those entries instead of rebuilding every
    // std::map lookup for every page.
    struct prefill_io_patch {
        bool              out = false;
        size_t            index = 0;
        const axera_cmm * buf = nullptr;
        size_t            unit_off = 0;
        size_t            bytes = 0;
        prefill_io_patch() = default;
        prefill_io_patch(bool o, size_t i, const axera_cmm * b, size_t u, size_t n)
            : out(o), index(i), buf(b), unit_off(u), bytes(n) {}
    };
    // Dynamic inputs such as positions/q_cos/prefix live in a separate map
    // for each 256-row page.  The cached IO vector above is built on the first
    // page it sees, so these entries must be rebound by name for every page.
    struct prefill_dyn_patch {
        bool        out = false;
        size_t      index = 0;
        std::string name;
        size_t      bytes = 0;
        prefill_dyn_patch() = default;
        prefill_dyn_patch(bool o, size_t i, std::string n, size_t b)
            : out(o), index(i), name(std::move(n)), bytes(b) {}
    };
    struct prefill_io_set {
        std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
        std::vector<prefill_io_patch>       patches;
        std::vector<prefill_dyn_patch>      dyn_patches;
    };
    struct prefill_io_key {
        uintptr_t step = 0, desc = 0;
        int       res_in = -1, res_out = -1, layer = -1, slot = 0;
        bool      moe = false;
        bool operator==(const prefill_io_key & o) const {
            return step == o.step && desc == o.desc && res_in == o.res_in &&
                   res_out == o.res_out && layer == o.layer && slot == o.slot && moe == o.moe;
        }
    };
    struct prefill_io_hash {
        size_t operator()(const prefill_io_key & k) const {
            size_t h = k.step;
            h ^= k.desc + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (size_t) (uint32_t) k.res_in + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (size_t) (uint32_t) k.res_out + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (size_t) (uint32_t) k.layer + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (size_t) (uint32_t) k.slot + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (size_t) k.moe + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        }
    };
    std::unordered_map<prefill_io_key, prefill_io_set, prefill_io_hash> prefill_io_cache;
    uint64_t prefill_io_hits = 0;
    uint64_t prefill_io_misses = 0;

    const manifest & man;
    graph_names      names;
    bool             inited = false;
    const void *     bound = nullptr;

    const kernel * dec = nullptr;
    const kernel * pre = nullptr;
    int            pages_dec = 0;
    int64_t        context = 0;
    int64_t        seq_context = 0;
    int            n_slots = 1;
    int            active_slot = 0;
    int            last_seq_status = 0;
    // Contiguous multi-slot CMM pools (declared before views in state_pre/state_dec/df2/slots).
    axera_cmm      pool_gdn_state;
    axera_cmm      pool_gdn_conv;
    axera_cmm      pool_ple_state;
    axera_cmm      pool_df2_kv_k;
    axera_cmm      pool_df2_kv_v;
    axera_cmm      pool_df2_delta_k;
    axera_cmm      pool_df2_delta_u;
    axera_cmm      pool_df2_delta_g;
    axera_cmm      pool_df2_delta_conv;
    axera_cmm      shared_pages_cmm;
    std::vector<int32_t> qsa_free_pages;
    std::vector<uint8_t> qsa_page_dirty;
    std::vector<int32_t> cur_phys_pages;
    uint64_t             cur_pages_ver = 1;
    int                  loaded_pages_slot = -1;
    uint64_t             loaded_pages_ver = 0;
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
    // The fused decode kernel's input/output buffers are stable CMM pointers,
    // so the bound AX_ENGINE_IO_BUFFER_T vectors can be reused across tokens.
    // One entry per tier kernel (the tier changes with the KV length).
    std::map<std::pair<int, const kernel *>, std::pair<std::vector<AX_ENGINE_IO_BUFFER_T>,
                                                       std::vector<AX_ENGINE_IO_BUFFER_T>>> dec_loop_io;

    // Optional NVFP4 1-row dec_head (final HC + NVFP4 LM Head -> FP32 logits [1, V]).
    // Shares lm_head_w/s/s2 with DFlash2 when active (0 extra CMM), or loads only
    // those 3 banks (~286 MiB) when DFLASH=0, cutting dec_head from ~2.64 ms to ~1.42 ms.
    struct nvfp4_head_state {
        bool                               ready        = false;
        const kernel *                     k            = nullptr;
        axera_cmm                          own_bank_cmm;
        axera_cmm                          lm_w, lm_s, lm_s2;
        uint64_t                           lm_w_b = 0, lm_s_b = 0, lm_s2_b = 0;
        std::vector<AX_ENGINE_IO_BUFFER_T> dec_in;
        std::vector<AX_ENGINE_IO_BUFFER_T> dec_out;
        int                                res_in_slot  = -1;
        uint64_t                           res_in_bytes = 0;

        bool                               argmax_ready = false;
        const kernel *                     k_argmax     = nullptr;
        std::vector<AX_ENGINE_IO_BUFFER_T> argmax_in;
        std::vector<AX_ENGINE_IO_BUFFER_T> argmax_out;
        axera_cmm                          top_ids;
        axera_cmm                          top_vals;
        uint64_t                           top_ids_b  = 0;
        uint64_t                           top_vals_b = 0;
    } nvfp4_head;

    // Optional multi-page prefill kernels (Wave 1B+):
    // - pre_gdn_4096: runs up to 16 pages (4096 rows) of GDN in 1 launch (replaces 16x pre_gdn).
    // - pre_qsa_dense_2048: runs up to 8 dense pages (2048 rows) of QSA in 1 launch (replaces 8x pre_qsa).
    struct pre_gdn_4k_state {
        bool           ready    = false;
        const kernel * k        = nullptr;
        int            max_rows = 0;
        axera_cmm      mixed_attn_grp;
        axera_cmm      dyn_valid;
        axera_cmm      dyn_sa;
    } pre_gdn_4k;

    struct pre_qsa_2k_state {
        bool           ready    = false;
        const kernel * k        = nullptr;
        int            max_rows = 0;
        axera_cmm      dyn_q_cos;
        axera_cmm      dyn_q_sin;
        axera_cmm      dyn_idx_cos;
        axera_cmm      dyn_idx_sin;
        axera_cmm      dyn_prefix;
        axera_cmm      dyn_valid;
    } pre_qsa_2k;

    // K+1 verify-batch rollback state.  ver_*_rows hold one snapshot per row
    // of the verify batch; the next compute() that starts at the accepted
    // prefix restores snapshot[accept] before continuing.  QSA is append-only
    // and needs only the logical cell trim.
    axera_cmm ver_gdn_state_rows;
    axera_cmm ver_gdn_conv_rows;
    axera_cmm ver_ple_state_rows;
    size_t    ver_gdn_state_b = 0, ver_gdn_conv_b = 0, ver_ple_state_b = 0;
    int64_t   ver_c0 = -1;
    int64_t   ver_pos0 = -1;
    int       ver_rows = 0;
    bool      ver_pending = false;
    bool      ver_fused_mode = false;
    bool      ver_df2_mode = false;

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
                GGML_ABORT("axera qwen4exp dflash2: cannot open kernel %s\n", path.c_str());
            }
            const size_t sz = (size_t) f.tellg();
            f.seekg(0);
            model.resize(sz);
            if (!f.read(model.data(), (std::streamsize) sz)) {
                GGML_ABORT("axera qwen4exp dflash2: failed reading kernel %s\n", path.c_str());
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
                GGML_ABORT("axera qwen4exp dflash2: failed to load %s (%s, 0x%x)\n", tag, path.c_str(), ret);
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
                GGML_ABORT("axera qwen4exp dflash2: %s AX_ENGINE_RunSync failed (0x%x)\n", label, ret);
            }
        }
        void run(const char * label) const {
            run_with(in, out, label);
        }
    };

    struct df2_state {
        bool        discovered = false;
        bool        active     = false;
        bool        ready      = false;
        std::string dir;

        int32_t mask_token_id = 248077;
        double  rope_theta    = 10000000.0;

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

        // Multi-slot 4x8 & 8x4 DFlash2 kernels (loaded only when n_slots > 1 / n_slots >= 5)
        bool       has_draft_4x8  = false;
        bool       has_verify_4x8 = false;
        bool       has_draft_8x4  = false;
        bool       has_verify_8x4 = false;
        bool       has_lm_head32  = false;
        df2_kernel k_draft_4x8;
        df2_kernel k_verify_4x8;
        df2_kernel k_draft_8x4;
        df2_kernel k_verify_8x4;
        df2_kernel k_lm_head32;

        std::vector<AX_ENGINE_IO_BUFFER_T> v8_in[2];
        std::vector<AX_ENGINE_IO_BUFFER_T> v8_out[2];
        int v8_slot_gdn_state    = -1;
        int v8_slot_gdn_conv     = -1;
        int v8_slot_ple_state    = -1;
        int v8_slot_prev_k       = -1;
        int v8_slot_prev_u       = -1;
        int v8_slot_prev_g       = -1;
        int v8_slot_prev_conv    = -1;
        int v8_out_slot_ids      = -1;
        int v8_out_slot_vals     = -1;
        int v8_out_slot_ctx      = -1;
        int v8_out_slot_ple      = -1;
        int v8_out_slot_tail     = -1;
        int v8_out_slot_k        = -1;
        int v8_out_slot_u        = -1;
        int v8_out_slot_g        = -1;
        int v8_out_slot_conv     = -1;
        int draft_slot_kv_k      = -1;
        int draft_slot_kv_v      = -1;
        int ctx_pre_slot_kv_k    = -1;
        int ctx_pre_slot_kv_v    = -1;
        int tap_pre_slot_kv_k    = -1;
        int tap_pre_slot_kv_v    = -1;

        axera_cmm draft_kv_k;
        axera_cmm draft_kv_v;

        // Contiguous 128B-aligned arenas backing the dynamic DFlash2 views below
        // (declared first so child views are destroyed before their owning arenas).
        // Cuts per-round CMM flush/invalidate ioctls from ~30 down to 4 on main thread.
        axera_cmm draft_in_arena;
        size_t    draft_in_flush_bytes = 0;
        axera_cmm draft_out_arena;
        axera_cmm v8_in_arena;
        axera_cmm v8_out_fast_arena;
        axera_cmm v8_commit_arena;

        axera_cmm kv_pos;
        axera_cmm kv_tiles_active;

        axera_cmm noise_embd;
        axera_cmm ctx_raw_in;
        axera_cmm ctx_slots;
        axera_cmm ctx_pos;
        axera_cmm ctx_cos;
        axera_cmm ctx_sin;
        axera_cmm noise_cos;
        axera_cmm noise_sin;
        axera_cmm noise_pos;
        axera_cmm top16_vals;
        axera_cmm top16_ids;
        axera_cmm sel_hidden;
        axera_cmm h7_out;

        axera_cmm ctx_pre_raw;
        axera_cmm ctx_pre_slots;
        axera_cmm ctx_pre_cos;
        axera_cmm ctx_pre_sin;
        axera_cmm tap_pre_in;
        axera_cmm pre_done_out;

        axera_cmm v8_tok_embd;
        axera_cmm v8_ple_embd;
        axera_cmm v8_nprev_i;
        axera_cmm v8_state_active_f;
        axera_cmm v8_verify_rows;
        axera_cmm v8_positions;
        axera_cmm v8_kv_length;
        axera_cmm v8_cache_location;
        axera_cmm v8_pages;
        axera_cmm v8_q_cos;
        axera_cmm v8_q_sin;
        axera_cmm v8_index_cos;
        axera_cmm v8_index_sin;
        axera_cmm v8_cos_block_base;

        axera_cmm delta_k[2];
        axera_cmm delta_u[2];
        axera_cmm delta_g[2];
        axera_cmm delta_conv[2];

        axera_cmm v8_argmax_ids;
        axera_cmm v8_argmax_vals;
        axera_cmm v8_ctx_raw;
        axera_cmm v8_h_final;
        axera_cmm v8_ple_norm;
        axera_cmm v8_qsa_tail_rows;
        axera_cmm v8_logits;

        // Multi-slot 4x8 coalesced CMM arenas (owning arenas declared BEFORE child views!)
        axera_cmm d4_in_arena;
        axera_cmm d4_out_arena;
        axera_cmm d4_h7_out;
        axera_cmm d4_active_slots;
        axera_cmm d4_slot_ids;
        axera_cmm d4_noise_embd;
        axera_cmm d4_ctx_raw;
        axera_cmm d4_ctx_slots;
        axera_cmm d4_ctx_pos;
        axera_cmm d4_ctx_cos;
        axera_cmm d4_ctx_sin;
        axera_cmm d4_noise_cos;
        axera_cmm d4_noise_sin;
        axera_cmm d4_kv_pos;
        axera_cmm d4_noise_pos;
        axera_cmm d4_kv_tiles_active;
        axera_cmm d4_top16_vals;
        axera_cmm d4_top16_ids;
        axera_cmm d4_sel_hidden;

        axera_cmm v4_in_arena;
        axera_cmm v4_out_fast_arena;
        axera_cmm v4_commit_arena;
        axera_cmm v4_h_final;
        axera_cmm v4_logits;  // lazy-allocated on first non-greedy multi-slot verify
        int       v4_h32_out_slot = -1;
        axera_cmm v4_tok_embd;
        axera_cmm v4_ple_embd;
        axera_cmm v4_active_slots;
        axera_cmm v4_slot_ids;
        axera_cmm v4_nprev_i;
        axera_cmm v4_state_active_f;
        axera_cmm v4_verify_rows;
        axera_cmm v4_prev_delta_idx;
        axera_cmm v4_out_delta_idx;
        axera_cmm v4_positions;
        axera_cmm v4_kv_lengths;
        axera_cmm v4_cache_locations;
        axera_cmm v4_pages;
        axera_cmm v4_q_cos;
        axera_cmm v4_q_sin;
        axera_cmm v4_index_cos;
        axera_cmm v4_index_sin;
        axera_cmm v4_cos_block_base;
        axera_cmm v4_argmax_ids;
        axera_cmm v4_argmax_vals;
        axera_cmm v4_ctx_raw;
        axera_cmm v4_ple_norm;
        axera_cmm v4_qsa_tail_rows;
        std::array<int, 4>      v4_lane_sid       = { -1, -1, -1, -1 };
        std::array<uint64_t, 4> v4_lane_pages_ver = { 0, 0, 0, 0 };

        // Multi-slot 8x4 coalesced input/draft CMM arenas (reuses v4 32-row output arenas — ZERO extra output CMM!)
        axera_cmm d8_in_arena;
        axera_cmm d8_out_arena;
        axera_cmm d8_h3_out;
        axera_cmm d8_active_slots;
        axera_cmm d8_slot_ids;
        axera_cmm d8_noise_embd;
        axera_cmm d8_ctx_raw;
        axera_cmm d8_ctx_slots;
        axera_cmm d8_ctx_pos;
        axera_cmm d8_ctx_cos;
        axera_cmm d8_ctx_sin;
        axera_cmm d8_noise_cos;
        axera_cmm d8_noise_sin;
        axera_cmm d8_kv_pos;
        axera_cmm d8_noise_pos;
        axera_cmm d8_kv_tiles_active;
        axera_cmm d8_top16_vals;
        axera_cmm d8_top16_ids;
        axera_cmm d8_sel_hidden;

        axera_cmm v84_in_arena;
        axera_cmm v84_tok_embd;
        axera_cmm v84_ple_embd;
        axera_cmm v84_active_slots;
        axera_cmm v84_slot_ids;
        axera_cmm v84_nprev_i;
        axera_cmm v84_state_active_f;
        axera_cmm v84_verify_rows;
        axera_cmm v84_prev_delta_idx;
        axera_cmm v84_out_delta_idx;
        axera_cmm v84_positions;
        axera_cmm v84_kv_lengths;
        axera_cmm v84_cache_locations;
        axera_cmm v84_pages;
        axera_cmm v84_q_cos;
        axera_cmm v84_q_sin;
        axera_cmm v84_index_cos;
        axera_cmm v84_index_sin;
        axera_cmm v84_cos_block_base;
        std::array<int, 8>      v84_lane_sid       = { -1, -1, -1, -1, -1, -1, -1, -1 };
        std::array<uint64_t, 8> v84_lane_pages_ver = { 0, 0, 0, 0, 0, 0, 0, 0 };

        // Per-slot CPU shadow copies populated by verify_4x8 (zero CMM dirty-cache hazard)
        bool                  use_cpu_v8_out = false;
        std::vector<uint16_t> cpu_ctx_raw;
        std::vector<uint16_t> cpu_ple_norm;
        std::vector<uint16_t> cpu_qsa_tail_rows;

        std::vector<uint16_t> mask_embd_bf16;

        qwen4exp_dflash2::dflash2_kv_ring kv_ring;
        int     out_slot        = 0;
        int     prev_slot       = 1;
        int     pending_nprev   = 0;
        int64_t pending_prev_c0 = 0;

        int                    last_v8_rows = 0;
        std::array<int32_t, 8> last_v8_pos{};

        int                    accept_ctx_n = 0;
        std::array<int32_t, 8> accept_ctx_pos{};
        std::vector<uint16_t>  accept_ctx_raw;

        std::vector<int32_t>   tail_ctx_pos;
        std::vector<uint16_t>  tail_ctx_raw;
        int64_t                prefill_rem_after = 0;
        bool                   bypass_t1         = false;
        bool                   tok_embd_preloaded = false;
        bool                   ple_embd_preloaded = false;
        int32_t                last_anchor_id     = -1;

        // Deferred commit overlapped with df2.k_draft.run() (3.2 ms NPU window).
        bool                   defer_commit_valid      = false;
        int64_t                defer_commit_next_c0    = 0;
        int                    defer_commit_accept_row = 0;
        int64_t                defer_commit_round_c0   = 0;
        int32_t                defer_commit_next_pos   = -1;

        struct commit_batch_job {
            int               sid          = 0;
            int64_t           next_c0      = 0;
            int               accept_row   = 0;
            int32_t           phys_page    = -1;
            bool              use_cpu      = false;
            const axera_cmm * ple_state    = nullptr;
            const axera_cmm * commit_arena = nullptr;
            const uint16_t  * ple_src      = nullptr;
            const uint16_t  * tail_src     = nullptr;
        };

        std::mutex              commit_mu;
        std::condition_variable commit_cv;
        bool                    commit_stop           = false;
        bool                    commit_busy           = false;
        bool                    commit_started        = false;
        int64_t                 commit_job_next_c0    = 0;
        int                     commit_job_accept_row = 0;
        std::array<commit_batch_job, 8> commit_batch_jobs{};
        int                     commit_batch_n        = 0;
        std::thread             commit_thr;
    } df2;

    // Multi-slot non-speculative batched decode (dec_loop40_batch8, B=1..8 users x 1 tok)
    struct batch8_state {
        bool       ready         = false;
        bool       has_head8     = false;
        df2_kernel k_batch8;
        df2_kernel k_head8;
        int        lm_w_slot     = -1;
        int        lm_s_slot     = -1;
        int        lm_s2_slot    = -1;
        int        h8_lm_w_slot  = -1;
        int        h8_lm_s_slot  = -1;
        int        h8_lm_s2_slot = -1;
        int        h8_out_slot   = -1;

        // Owning arenas declared BEFORE child views
        axera_cmm in_arena;
        axera_cmm out_arena;
        axera_cmm h_final;
        axera_cmm own_logits;  // lazy-allocated only when !df2.ready and non-greedy batch8 runs

        axera_cmm tok_embd;
        axera_cmm ple_embd;
        axera_cmm active_slots;
        axera_cmm slot_ids;
        axera_cmm state_active_f;
        axera_cmm positions;
        axera_cmm kv_lengths;
        axera_cmm cache_locations;
        axera_cmm pages;
        axera_cmm q_cos;
        axera_cmm q_sin;
        axera_cmm index_cos;
        axera_cmm index_sin;
        axera_cmm argmax_ids;
        axera_cmm argmax_vals;
        std::array<int, 8>      lane_sid       = { -1, -1, -1, -1, -1, -1, -1, -1 };
        std::array<uint64_t, 8> lane_pages_ver = { 0, 0, 0, 0, 0, 0, 0, 0 };
    } b8;

    bool                               has_ver4_loop40 = false;
    int                                ver4_rows = 4;
    axera_cmm                          ver4_gdn_state_rows[4];
    axera_cmm                          ver4_gdn_conv_rows[4];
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
    int                                ver4_slot_ple_state = -1;
    int                                ver4_slot_gdn_state_row[4] = { -1, -1, -1, -1 };
    int                                ver4_slot_gdn_conv_row[4] = { -1, -1, -1, -1 };
    const kernel *                     ver4_loop_k = nullptr;
    const kernel *                     ver4_head_k = nullptr;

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
    std::string         gguf_path;
    q4e_gguf::tensor_ref output_weight_ref;
    bool                weights_from_gguf = false;
    int                 ple_layer_idx     = 1;
    // Q8_0 row views of the two GGUF tables.  The fp8 GGUF points these at its
    // file mapping; the BF16 GGUF's token_embd is converted once into tok_q8.
    std::vector<uint8_t> tok_q8, ple_q8;
    const uint8_t * tok_data = nullptr;
    const uint8_t * ple_data = nullptr;
    axera_cmm       ple_cmm;
    std::vector<axera_cmm> ple_cmm_slabs;
    int64_t         ple_slab_rows       = 0;
    size_t          ple_cmm_total_bytes = 0;
    int64_t        tok_row_bytes = 0, ple_row_bytes = 0;
    inline const uint8_t * ple_row_ptr(int64_t row) const {
        if (!ple_cmm_slabs.empty()) {
            const size_t si = (size_t) (row / ple_slab_rows);
            const size_t ro = (size_t) (row % ple_slab_rows);
            return (const uint8_t *) ple_cmm_slabs[si]->vir + ro * (size_t) ple_row_bytes;
        }
        return ple_data + (size_t) row * (size_t) ple_row_bytes;
    }
    bool           ple_keep_pages = true;
    bool           ple_cache_enabled = true;
    // The default is demand faulting: the file pages read by the convert pass
    // stay in the kernel page cache, and the next process reuses them without
    // a per-page syscall.  POPULATE/WILLNEED are opt-in prefetch experiments.
    bool           ple_cache_populate = false;
    bool           ple_cache_willneed = false;
    // 0 = off, 1 = auto (populate small decode batches), 2 = populate all,
    // 3 = willneed all.  Auto keeps the prefill path byte-for-byte unchanged
    // while making the per-token n-gram rows resident before the convert pass.
    int            ple_prefetch_policy = 1;
    bool           ple_cache_mincore = false;
    bool           ple_cache_evict_fadvise = false;
    size_t         ple_cache_cap_bytes = 0;
    size_t         ple_page_size = 0;
    const uint8_t * ple_cache_base = nullptr;
    size_t         ple_cache_bytes = 0;
    qwen4exp_ple_pages::cache ple_cache;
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
    // True when compute() wrote this batch's seed directly into res[0] as
    // FP32.  The layer-first seed pass then only has to pad the MoE capacity.
    bool                 xb_direct_f32 = false;
    // Multi-page layer-first prefill gathers each page's seed only when that
    // page's first kernel is queued.  Page 0 still gates the first submit;
    // pages 1..N-1 overlap the previous page's NPU work.
    bool                 xb_direct_lazy = false;
    // The n-gram/PLE staging reads random rows from a 20.7 GiB mapping.  Its
    // first prefill call can spend seconds on demand faults, so a batched
    // prefill starts it on a worker and consumes it when the path reaches PLE.
    bool                 ngram_deferred = false;
    bool                 ngram_direct_pages = false;
    std::vector<axera_cmm *> ngram_page_bufs;
    std::future<void>    ngram_future;
    const int32_t *      ngram_tokens = nullptr;
    int                  ngram_T = 0;
    int64_t              ngram_c0 = 0;
    // One flag per 256-row PLE page.  The background gather publishes a page
    // as soon as its rows are staged; the PLE launch for that page waits on
    // the flag instead of the whole table.  This keeps the random 20.7 GiB
    // reads behind the NPU without ever letting a kernel read a half-written
    // page.
    std::mutex              ngram_page_mu;
    std::condition_variable ngram_page_cv;
    std::vector<uint8_t>    ngram_page_done;
    std::exception_ptr      ngram_page_error;
    void start_deferred_ngram() {
        if (!ngram_deferred || ngram_future.valid()) {
            return;
        }
        const int32_t * tokens = ngram_tokens;
        const int       T      = ngram_T;
        const int64_t   c0     = ngram_c0;
        const int       pages  = (T + PREFILL_ROWS - 1) / PREFILL_ROWS;
        {
            std::lock_guard<std::mutex> lk(ngram_page_mu);
            ngram_page_done.assign((size_t) pages, 0);
            ngram_page_error = nullptr;
        }
        ngram_future = std::async(std::launch::async, [this, tokens, T, c0, pages] {
            try {
                for (int page = 0; page < pages; ++page) {
                    const int row = page * PREFILL_ROWS;
                    const int rows = std::min(PREFILL_ROWS, T - row);
                    // The PLE kernel is in layer 1, but the path reaches it
                    // after a few submissions.  Page 0 gates that first PLE
                    // launch; the rest stream while the NPU runs.
                    gather_ngram(tokens, T, c0, true, true, &axera_ngram_pool(),
                                 row, rows, 0);
                    {
                        std::lock_guard<std::mutex> lk(ngram_page_mu);
                        ngram_page_done[(size_t) page] = 1;
                    }
                    ngram_page_cv.notify_all();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(ngram_page_mu);
                ngram_page_error = std::current_exception();
                std::fill(ngram_page_done.begin(), ngram_page_done.end(), (uint8_t) 1);
                ngram_page_cv.notify_all();
            }
        });
    }
    void wait_ngram_page(int page) {
        std::unique_lock<std::mutex> lk(ngram_page_mu);
        ngram_page_cv.wait(lk, [&] {
            return page >= 0 && (size_t) page < ngram_page_done.size() &&
                   ngram_page_done[(size_t) page];
        });
        if (ngram_page_error) {
            std::rethrow_exception(ngram_page_error);
        }
    }
    // A layer-first group visits every page once per layer.  Every page owns a
    // complete dynamic-input slot so layer L page P always reads P's positions,
    // prefix, cache location and RoPE window rather than the last page filled.
    std::vector<std::map<std::string, axera_cmm>> dyn_pre_pages;
    // layer_index/gdn_index/qsa_index are constant for a layer but a queued
    // prefill call must not share a mutable slot with the next layer.  One
    // metadata map per physical layer keeps every in-flight call immutable.
    std::vector<std::map<std::string, axera_cmm>> dyn_pre_layer_meta;
    bool                 ple_pages_queued = false;
    double               prof_prefill_wall_ms = 0.0;
    double               prof_prefill_kernel_ms = 0.0;
    double               prof_full_kernel_ms = 0.0;
    double               prof_tail_kernel_ms = 0.0;
    double               prof_tail_decode_ms = 0.0;
    double               prof_pre_host_ms = 0.0;
    double               prof_post_host_ms = 0.0;
    std::chrono::steady_clock::time_point prof_compute_t0;
    int64_t              prof_full_pages = 0;
    int64_t              prof_tail_tokens = 0;
    uint64_t             sequence_id = 0;
    uint64_t             sequence_uid = 0;
    bool                 sequence_decode_dumped = false;
    state_side           state_owner = state_side::none;

    // Multi-slot state container (populated when n_slots > 1).
    // CMM views alias contiguous pool_* allocations so both single-slot and
    // multi-slot batch kernels access the exact same physical buffers with zero copy.
    struct slot_ctx {
        axera_cmm gdn_state;
        axera_cmm gdn_conv;
        axera_cmm ple_state;

        axera_cmm df2_kv_k;
        axera_cmm df2_kv_v;
        axera_cmm df2_delta_k[2];
        axera_cmm df2_delta_u[2];
        axera_cmm df2_delta_g[2];
        axera_cmm df2_delta_conv[2];
        axera_cmm df2_v8_out_fast_arena;
        axera_cmm df2_v8_argmax_ids;
        axera_cmm df2_v8_argmax_vals;
        axera_cmm df2_v8_ctx_raw;
        axera_cmm df2_v8_commit_arena;
        axera_cmm df2_v8_ple_norm;
        axera_cmm df2_v8_qsa_tail_rows;

        std::vector<int32_t> phys_pages;
        uint64_t             pages_ver = 1;
        axera_cmm            own_pages_cmm;
        uint64_t             own_pages_ver = 0;

        std::vector<int32_t> tok_hist;
        std::vector<int32_t> pos_hist;
        int64_t              cell = 0;
        uint64_t             sequence_id = 0;
        uint64_t             sequence_uid = 0;
        bool                 sequence_decode_dumped = false;
        state_side           state_owner = state_side::none;
        bool                 last_was_mrope = false;

        int64_t              ver_c0 = -1;
        int64_t              ver_pos0 = -1;
        int                  ver_rows = 0;
        bool                 ver_pending = false;
        bool                 ver_fused_mode = false;
        bool                 ver_df2_mode = false;

        qwen4exp_dflash2::dflash2_kv_ring df2_kv_ring;
        int                    df2_out_slot = 0;
        int                    df2_prev_slot = 1;
        int                    df2_pending_nprev = 0;
        int64_t                df2_pending_prev_c0 = 0;
        int                    df2_last_v8_rows = 0;
        std::array<int32_t, 8> df2_last_v8_pos{};
        int                    df2_accept_ctx_n = 0;
        std::array<int32_t, 8> df2_accept_ctx_pos{};
        std::vector<uint16_t>  df2_accept_ctx_raw;
        std::vector<int32_t>   df2_tail_ctx_pos;
        std::vector<uint16_t>  df2_tail_ctx_raw;
        int64_t                df2_prefill_rem_after = 0;
        int32_t                df2_last_anchor_id = -1;
        bool                   df2_defer_commit_valid = false;
        int64_t                df2_defer_commit_next_c0 = 0;
        int                    df2_defer_commit_accept_row = 0;
        int64_t                df2_defer_commit_round_c0 = 0;
        int32_t                df2_defer_commit_next_pos = -1;
        bool                   df2_use_cpu_v8_out = false;
        std::vector<uint16_t>  df2_cpu_ctx_raw;
        std::vector<uint16_t>  df2_cpu_ple_norm;
        std::vector<uint16_t>  df2_cpu_qsa_tail_rows;

        // Lazy per-slot host rollback snapshots for legacy MTP ver_loop40 when n_slots > 1
        // (0 bytes allocated in n_slots == 1 or DFlash2 serving).
        std::vector<uint8_t>   ver4_cpu_gdn_state;
        std::vector<uint8_t>   ver4_cpu_gdn_conv;
        std::vector<uint8_t>   ver4_cpu_ple_state;
        std::vector<uint8_t>   ver4_cpu_qsa_tail;
    };
    std::vector<slot_ctx> slots;

    struct slot_run {
        int slot = 0;
        int r0   = 0;
        int len  = 0;
    };

    struct multi_argmax_sink {
        bool                 active = false;
        bool                 all_ok = true;
        int                  filled = 0;
        std::vector<int32_t> pids;
        std::vector<float>   pvals;
    };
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

    struct fast_scan_entry {
        uint64_t      uid = 0;
        int           n_nodes = 0;
        ggml_tensor * mtp_h       = nullptr;
        ggml_tensor * logits      = nullptr;
        ggml_tensor * inp_pos     = nullptr;
        ggml_tensor * inp_tokens  = nullptr;
        ggml_tensor * input_embed = nullptr;
        ggml_tensor * anchor      = nullptr;
        ggml_tensor * h_nextn     = nullptr;
        ggml_tensor * out_ids     = nullptr;
        ggml_tensor * mixed_embd  = nullptr;
        ggml_tensor * mixed_slots = nullptr;
        ggml_tensor * mixed_toks  = nullptr;
    };
    std::array<fast_scan_entry, 4> fast_scan_cache{};
    size_t                         fast_scan_next = 0;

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
                                  const char * role_override = nullptr,
                                  axera_npu_batch * batch = nullptr,
                                  const std::map<std::string, axera_cmm> * layer_meta = nullptr);
    void load_weights_from_bin();
    void load_weights_from_gguf(const std::map<std::string, q4e_gguf::tensor_ref> & t_refs,
                                const q4e_gguf::model_spec & spec);
    void load_weights();
    void reset_state();
    void copy_prefill_to_decode(bool invalidate_prefill);
    void copy_decode_to_prefill(bool invalidate_decode);
    void init_ple_cache();
    void probe_ple_residency();
    void track_ple_pages(const std::vector<int64_t> & rows, int T, int heads,
                         std::vector<uint32_t> & cold);
    void gather_ngram(const int32_t * tokens, int T, int64_t c0, bool use_pool = true,
                      bool direct_pages = false, axera_pool * pool = nullptr,
                      int row_begin = 0, int row_count = -1, int page_base = 0,
                      ggml_bf16_t * direct_dst = nullptr);
    struct tok_ple_slot_req {
        const int32_t * tokens  = nullptr;
        int             len     = 0;
        int64_t         c0      = 0;
        int             n_prev  = 0;
        int64_t         prev[8] = {};
        ggml_bf16_t *   tok_dst = nullptr;
        ggml_bf16_t *   ple_dst = nullptr;
    };
    void gather_tok_ple_batch(const tok_ple_slot_req * reqs, int n_reqs);
    void gather_token_rows(const int32_t * tokens, int T);
    void gather_token_rows_f32(const int32_t * tokens, int T, float * dst);
    void gather_embd_rows(const ggml_tensor * embd, int T, int row_off = 0, int total_rows = -1);
    void gather_mixed_rows(const ggml_tensor * embd, const ggml_tensor * slots,
                           const ggml_tensor * token_ids, int T, std::vector<int32_t> & real_tokens,
                           int row_off = 0, int total_rows = -1);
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
                             ggml_tensor * logits, const int32_t * tokens);
    void run_layered_decode(int64_t c0, int src_row, bool skip_head = false);
    void run_selfcheck_page(int64_t page_c0, int src_row, const int32_t * positions,
                            const int32_t * pos4, bool mrope, int rows,
                            const selfcheck_page_data & pre, const std::string & dir,
                            int page_index, int token_cap);
    void run_layered_loop40(int64_t c0, bool skip_head = false);
    void run_layered_loop40_kernel(int64_t c0);
    void run_layered_decode_steps(int64_t c0);
    void run_layered_decode_selfcheck(int64_t c0);
    void run_dec_head_full(int64_t c0);
    bool run_dec_head_topk();
    void init_dec_head_nvfp4(bool rebind_from_df2 = false);
    void init_prefill_opt_kernels();
    void init_batch8_kernels(bool rebind_from_df2 = false);
    void load_mtp_weights();
    void init_ver4_loop40();
    void init_mtp();
    void ensure_mtp_ready();
    void export_h_nextn_rows(const axera_cmm & src, size_t src_row_off, int64_t dst_row0, int n_rows);
    void run_layered_verify(int64_t c0, int src_row);
    void run_verify4_loop40(int64_t c0, int src_row, int n_valid, const int32_t * positions,
                            const int32_t * pos4, bool mrope, bool run_head = true, bool set_pending = true);
    void commit_ver4_row(int64_t next_c0, int accept_row, bool from_slot_snapshot = true);
    void reset_mtp_state();
    int64_t ensure_mtp_window(int64_t target_pos, int n_steps);
    void fill_mtp_step_dyn_fast(int64_t cell_pos, int32_t linear_pos);
    bool run_mtp_chain_direct(int32_t first_id, int32_t pos0, const float * h_in, int n_chain, int32_t * out_ids);
    static bool direct_mtp_chain_trampoline(int32_t first_id, int32_t pos0, const float * h_in,
                                            int n_chain, int32_t * out_ids, void * user) {
        return static_cast<qwen4exp *>(user)->run_mtp_chain_direct(first_id, pos0, h_in, n_chain, out_ids);
    }
    void verify_rewind(int64_t c0);
    void df2_set_active(bool active);
    void ensure_df2_ready();
    void reset_df2_state();
    void df2_trim_from(int32_t pos_from);
    void df2_promote_accept_to_tail();
    void flush_df2_gdn_deltas();
    void flush_df2_tail_ctx();
    void run_df2_tap_prefill_page(const std::array<std::vector<uint16_t>, 5> & taps,
                                  const int32_t * page_pos, const uint8_t * page_valid);
    void commit_df2_cmm(int64_t next_c0, int accept_row);
    void commit_df2_batch_job(const df2_state::commit_batch_job & job);
    void commit_df2_row(int64_t next_c0, int accept_row, int64_t round_c0);
    void df2_start_commit_async(int64_t next_c0, int accept_row);
    void df2_start_commit_batch_async(const df2_state::commit_batch_job * jobs, int n);
    void df2_wait_commit_async();
    void run_df2_verify8(int64_t c0, int src_row, int n_valid, const int32_t * positions,
                         const int32_t * pos4, bool mrope, bool set_pending,
                         const int * graph_to_out, ggml_tensor * logits,
                         multi_argmax_sink * argmax_sink = nullptr);
    ggml_status run_df2_verify_4x8_chunk(const slot_run * chunk, int S, const int32_t * text_tokens,
                                         const int32_t * pos, const int32_t * p4, bool mr,
                                         ggml_tensor * logits, const int * graph_to_out,
                                         multi_argmax_sink * argmax_sink);
    ggml_status run_df2_verify_8x4_chunk(const slot_run * chunk, int S, const int32_t * text_tokens,
                                         const int32_t * pos, const int32_t * p4, bool mr,
                                         ggml_tensor * logits, const int * graph_to_out,
                                         multi_argmax_sink * argmax_sink);
    ggml_status run_batch8_decode_chunk(const slot_run * chunk, int B, const int32_t * text_tokens,
                                        const int32_t * pos, const int32_t * p4, bool mr,
                                        ggml_tensor * logits, const int * graph_to_out,
                                        multi_argmax_sink * argmax_sink);
    bool df2_has_8x4() const;
    int  run_df2_draft_direct(int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min, int32_t * out_ids);
    int  run_df2_draft_direct_batch(int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                    const int32_t * anchor_pos, const int * n_max, float p_min,
                                    int32_t * out_ids, int * out_got);
    void df2_notify_accept(int n_accepted_total, int32_t next_pos);
    void df2_notify_accept_seq(int32_t seq_id, int n_accepted_total, int32_t next_pos);
    void df2_notify_reset(int32_t pos_from);
    void df2_notify_reset_seq(int32_t seq_id, int32_t pos_from);
    void df2_set_prefill_rem_seq(int32_t seq_id, int64_t rem_after);
    void switch_slot(int sid);
    void rebind_df2_active_slot();
    int32_t slot_phys_page(int64_t logical_page) const;
    bool ensure_slot_pages(int64_t end_cell);
    void release_slot_pages(int keep_pages);
    void sync_slot_pages_cmm();
    void sync_slot_own_pages_cmm(int sid);
    ggml_status run_layered_prefill_packed(
        const std::vector<slot_run> & wave, const int32_t * text_tokens, const int32_t * pos,
        const int32_t * p4, ggml_tensor * logits, const int * graph_to_out,
        multi_argmax_sink * argmax_sink);
    ggml_status compute_run(ggml_cgraph * g, int slot_id, int T, const int32_t * text_tokens,
                            const int32_t * pos, const int32_t * p4, bool mr, bool image_rows,
                            bool nonuniform, ggml_tensor * input_embed, ggml_tensor * logits,
                            const int * graph_to_out, int n_out, bool used_fast_scan,
                            ggml_tensor * fast_h_nextn, ggml_tensor * fast_mixed_embd,
                            ggml_tensor * fast_mixed_slots, ggml_tensor * fast_mixed_toks,
                            multi_argmax_sink * argmax_sink,
                            int row_off = 0, int batch_T = -1);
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

static void q4e_log_bank_sums(const char * tag, const std::map<std::string, axera_cmm> & banks,
                              const std::map<std::string, size_t> & logical_bytes) {
    if (!std::getenv("GGML_AXERA_BANK_SUM")) {
        return;
    }
    axera_bank_sum(tag, banks);
    std::vector<std::string> names;
    names.reserve(banks.size());
    for (const auto & [k, _] : banks) {
        names.push_back(k);
    }
    std::vector<uint64_t> hashes(names.size(), 0);
    axera_host_pool().run((int64_t) names.size(), [&](int64_t i) {
        const std::string & nm = names[(size_t) i];
        const axera_cmm &   c  = banks.at(nm);
        const size_t        nb = logical_bytes.count(nm) ? logical_bytes.at(nm) : c->size;
        const uint8_t *     p  = (const uint8_t *) c->vir;
        uint64_t            h  = 1469598103934665603ull;
        const size_t        n8 = nb / 8;
        const uint64_t *    w  = (const uint64_t *) p;
        for (size_t k = 0; k < n8; ++k) {
            h = (h ^ w[k]) * 1099511628211ull + (h >> 29);
        }
        for (size_t k = n8 * 8; k < nb; ++k) {
            h = (h ^ (uint64_t) p[k]) * 1099511628211ull + (h >> 29);
        }
        hashes[(size_t) i] = h;
    });
    uint64_t all_no_alog = 0;
    size_t   cnt_no_alog = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        if (names[i] != "gdn_a_log") {
            all_no_alog = all_no_alog * 1099511628211ull + hashes[i];
            ++cnt_no_alog;
        }
    }
    fprintf(stderr, "axera bank sum: %s (excl gdn_a_log): %zu banks %016llx\n",
            tag, cnt_no_alog, (unsigned long long) all_no_alog);
}

void qwen4exp::load_weights_from_bin() {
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
    GGML_LOG_INFO("axera qwen4exp: loading %zu weight banks from .bin, %.3f GiB (default %s)\n",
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
        if (c->size > n) {
            memset((uint8_t *) c->vir + n, 0, c->size - n);
        }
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
        if (c->size > n) {
            flush_range(c, (char *) c->vir + n, c->size - n);
        }
        posix_fadvise(bf.fd, (off_t) off, (off_t) n, POSIX_FADV_DONTNEED);
        weights[name] = std::move(c);
        weight_bytes[name] = n;
    }
    GGML_LOG_INFO("axera qwen4exp: weight banks loaded from .bin in %.1f s\n", (ggml_time_us() - t0) / 1e6);
    q4e_log_bank_sums("qwen4exp", weights, weight_bytes);
}

void qwen4exp::load_weights_from_gguf(const std::map<std::string, q4e_gguf::tensor_ref> & t_refs,
                                      const q4e_gguf::model_spec & spec) {
    // Dedicated single-threaded cache-flush worker overlaps serialized AX_SYS_MflushCache calls
    // with the 16-core pool's NVMe pread + NEON repack/quantization of subsequent layers.
    struct flush_job {
        std::string name;
        size_t      off   = 0;
        size_t      bytes = 0;
    };
    std::mutex            fmu;
    std::condition_variable fcv;
    std::deque<flush_job> fq;
    bool                  fstop = false;
    std::thread           fthr([&] {
        for (;;) {
            flush_job job;
            {
                std::unique_lock<std::mutex> lk(fmu);
                fcv.wait(lk, [&] { return fstop || !fq.empty(); });
                if (fq.empty() && fstop) {
                    return;
                }
                job = std::move(fq.front());
                fq.pop_front();
            }
            const axera_cmm & c = weights.at(job.name);
            flush_range(c, (uint8_t *) c->vir + job.off, job.bytes);
        }
    });

    q4e_gguf::build_ops ops;
    ops.expected_bytes = &weight_bytes;
    ops.alloc_bank = [&](const std::string & name, size_t bytes) -> uint8_t * {
        axera_cmm c = axera_cmm_alloc_raw(bytes);
        if (c->size > bytes) {
            memset((uint8_t *) c->vir + bytes, 0, c->size - bytes);
        }
        uint8_t * ptr      = (uint8_t *) c->vir;
        weights[name]      = std::move(c);
        weight_bytes[name] = bytes;
        return ptr;
    };
    ops.flush_slice = [&](const std::string & name, size_t off, size_t bytes) {
        {
            std::lock_guard<std::mutex> lk(fmu);
            fq.push_back({ name, off, bytes });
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

    q4e_gguf::build_stats st;
    try {
        st = q4e_gguf::build_main_banks(t_refs, spec, ops);
    } catch (const std::exception & e) {
        {
            std::lock_guard<std::mutex> lk(fmu);
            fstop = true;
        }
        fcv.notify_one();
        fthr.join();
        GGML_ABORT("axera qwen4exp: direct GGUF bank load failed: %s\n", e.what());
    }

    // Flush any alignment tails, then drain and join the sequential flush thread.
    for (const auto & [name, nb] : weight_bytes) {
        const axera_cmm & c = weights.at(name);
        if (c->size > nb) {
            std::lock_guard<std::mutex> lk(fmu);
            fq.push_back({ name, nb, c->size - nb });
        }
    }
    {
        std::lock_guard<std::mutex> lk(fmu);
        fstop = true;
    }
    fcv.notify_one();
    const int64_t tf0 = ggml_time_us();
    fthr.join();
    const double flush_wait_sec = (ggml_time_us() - tf0) / 1e6;
    axera_flush_file_pages();

    GGML_LOG_INFO("axera qwen4exp: GGUF direct load done: %zu banks (%.3f GiB) in %.2f s "
                  "(moe=%.2fs dense=%.2fs lm_head=%.2fs flush_tail=%.2fs)\n",
                  st.banks_built, st.total_cmm_bytes / 1073741824.0,
                  st.total_sec + flush_wait_sec, st.moe_sec, st.dense_sec, st.lm_head_sec, flush_wait_sec);
    q4e_log_bank_sums("qwen4exp", weights, weight_bytes);
}

void qwen4exp::load_weights() {
    load_weights_from_bin();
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
    n_slots = std::clamp<int>((int) axera_n_seq_max(), 1, 8);
    seq_context = (n_slots > 1 && axera_n_ctx_seq() > 0)
        ? std::min<int64_t>((int64_t) axera_n_ctx_seq(), context)
        : context;
    active_slot = 0;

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

    tok_table = t.at("token_embd.weight");
    ple_table = t.at("per_layer_token_embd.weight");
    int gguf_mapped_fd = -1;
    {
        // Resolve the backing GGUF file from any file-mapped weight tensor (CPU_Mapped or AXERA_Mapped).
        for (const auto & cand_name : { "blk.0.ffn_down_exps.weight", "output.weight",
                                        "token_embd.weight", "per_layer_token_embd.weight" }) {
            auto it = t.find(cand_name);
            if (it == t.end()) {
                continue;
            }
            int         mfd  = -1;
            off_t       moff = 0;
            std::string mpath;
            if (axera_mapped_file_slice(it->second, &mfd, &moff, &mpath) && !mpath.empty()) {
                gguf_path      = mpath;
                gguf_mapped_fd = mfd;
                break;
            }
        }
    }

    const std::string cfg_path = try_asset_path(man, "qwen4exp.json");
    nlohmann::json cj;
    bool have_cfg_json = false;
    if (!cfg_path.empty()) {
        std::ifstream fc(cfg_path);
        if (fc.good()) {
            fc >> cj;
            have_cfg_json = true;
        }
    }
    q4e_gguf::gguf_file gguf_idx;
    bool have_gguf_idx = false;
    auto ensure_gguf_idx = [&]() -> bool {
        if (have_gguf_idx) {
            return true;
        }
        if (gguf_path.empty()) {
            return false;
        }
        try {
            gguf_idx.open_index(gguf_path);
            have_gguf_idx = true;
            return true;
        } catch (const std::exception & e) {
            GGML_LOG_WARN("axera qwen4exp: cannot index GGUF %s: %s\n", gguf_path.c_str(), e.what());
            return false;
        }
    };

    qwen4exp_layers::model_config mc;
    // The old JSON files carry only the n-gram tables.  The dimensions they
    // do carry are optional and override the descriptors; call schedules and
    // image IO remain the source of truth for the rest.
    if (have_cfg_json) {
        config_from_json(mc, cj, cfg_path.c_str());
    }
    if (layered) {
        merge_model_config(mc, layered_plan.model, "prefill_layers");
    }
    if (layered_dec) {
        merge_model_config(mc, layered_dec_plan.model, "decode_layers");
    }
    if (layered_ver) {
        merge_model_config(mc, layered_ver_plan.model, "verify_layers");
    }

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
    ple_layer_idx = !mc.ple_layers.empty() ? mc.ple_layers[0] : 1;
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

    // Build unified tensor_ref table for direct GGUF loading (from graph tensors + GGUF file index).
    std::map<std::string, q4e_gguf::tensor_ref> gguf_trefs;
    for (const auto & [name, wt] : t) {
        if (!wt || !wt->data) {
            continue;
        }
        q4e_gguf::tensor_ref tr;
        for (int d = 0; d < 4; ++d) {
            tr.ne[d] = wt->ne[d];
        }
        tr.type   = (int) wt->type;
        tr.nbytes = ggml_nbytes(wt);
        tr.ptr    = (const uint8_t *) wt->data;
        int   tfd  = -1;
        off_t toff = 0;
        if (axera_mapped_file_slice(wt, &tfd, &toff)) {
            tr.fd   = tfd;
            tr.foff = toff;
        }
        gguf_trefs.emplace(name, tr);
    }
    if (ensure_gguf_idx()) {
        for (const auto & [name, tr_raw] : gguf_idx.tensors) {
            q4e_gguf::tensor_ref tr = tr_raw;
            if (gguf_mapped_fd >= 0) {
                tr.fd = gguf_mapped_fd;  // long-lived fd owned by runtime.cpp (safe for async bg fadvise)
            }
            auto it = gguf_trefs.find(name);
            if (it == gguf_trefs.end()) {
                gguf_trefs.emplace(name, tr);
            } else if (it->second.fd < 0 && tr.fd >= 0) {
                it->second.fd   = tr.fd;
                it->second.foff = tr.foff;
            }
        }
        if (gguf_idx.ple.ple_layer >= 0) {
            ple_layer_idx = gguf_idx.ple.ple_layer;
        }
    }
    if (gguf_trefs.count("output.weight")) {
        output_weight_ref = gguf_trefs.at("output.weight");
        // Avoid holding the temporary gguf_idx fd past init(): keep mapped fd (long-lived in runtime.cpp) or ptr.
        if (t.count("output.weight")) {
            int   ofd  = -1;
            off_t ooff = 0;
            if (axera_mapped_file_slice(t.at("output.weight"), &ofd, &ooff)) {
                output_weight_ref.fd   = ofd;
                output_weight_ref.foff = ooff;
            } else {
                output_weight_ref.fd = -1;
            }
        } else {
            output_weight_ref.fd = -1;
        }
    }

    // Select bank source: GGML_AXERA_Q4E_BANKS_SOURCE=auto|gguf|bin (default auto -> direct GGUF when supported).
    const char * src_env = std::getenv("GGML_AXERA_Q4E_BANKS_SOURCE");
    const std::string src_mode = (src_env && *src_env) ? std::string(src_env) : std::string("auto");
    const bool gguf_capable =
        gguf_trefs.count("blk.0.ffn_down_exps.weight") &&
        gguf_trefs.at("blk.0.ffn_down_exps.weight").type == q4e_gguf::TTYPE_NVFP4 &&
        gguf_trefs.count("output.weight") &&
        gguf_trefs.at("output.weight").type == q4e_gguf::TTYPE_BF16;
    const std::string ipath = try_asset_path(man, "qwen4exp-banks.json");
    const bool have_banks_json = !ipath.empty() && std::ifstream(ipath).good();

    if (src_mode == "bin") {
        weights_from_gguf = false;
    } else if (src_mode == "gguf") {
        if (!gguf_capable) {
            GGML_ABORT("axera qwen4exp: GGML_AXERA_Q4E_BANKS_SOURCE=gguf requested, but GGUF lacks NVFP4 experts / BF16 output.weight\n");
        }
        weights_from_gguf = true;
    } else {
        weights_from_gguf = gguf_capable || !have_banks_json;
    }

    q4e_gguf::model_spec gguf_spec;
    gguf_spec.n_layers  = n_layers;
    gguf_spec.n_gdn     = n_gdn;
    gguf_spec.n_qsa     = n_qsa;
    gguf_spec.ple_layer = ple_layer_idx;
    gguf_spec.hidden    = hidden;
    gguf_spec.branches  = branches;
    gguf_spec.vocab     = vocab;
    gguf_spec.layer_qsa = layer_qsa;
    // Auto-detect NVFP4 bank precision from MAIN model kernel descriptors (exclude mtp_* which always use NVFP4!).
    for (const char * probe_role : { "dec_loop40", "pre_qsa", "pre_gdn", "pre_moe_4096", "pre_moe_256" }) {
        auto it = man.kernels.find(probe_role);
        if (it == man.kernels.end()) {
            continue;
        }
        for (const io_desc & d : it->second.in) {
            if (d.name == "qsa_w_q_scale2")               gguf_spec.qsa_nvfp4    = true;
            if (d.name == "moe_shared_gate_proj_scale2")  gguf_spec.shared_nvfp4 = true;
            if (d.name == "hc_attn_down_scale2" || d.name == "hc_ffn_down_scale2") gguf_spec.hc_nvfp4 = true;
        }
    }
    if (gguf_spec.qsa_nvfp4 || gguf_spec.shared_nvfp4 || gguf_spec.hc_nvfp4) {
        GGML_LOG_INFO("axera qwen4exp: auto-detected NVFP4 bank precision (qsa=%d, shared=%d, hc=%d)\n",
                      (int) gguf_spec.qsa_nvfp4, (int) gguf_spec.shared_nvfp4, (int) gguf_spec.hc_nvfp4);
    }

    if (weights_from_gguf) {
        try {
            weight_bytes = q4e_gguf::compute_main_bank_sizes(gguf_trefs, gguf_spec);
        } catch (const std::exception & e) {
            GGML_ABORT("axera qwen4exp: failed to derive GGUF bank sizes: %s\n", e.what());
        }
        GGML_LOG_INFO("axera qwen4exp: weight source = GGUF direct load (%zu banks, mode=%s)\n",
                      weight_bytes.size(), src_mode.c_str());
    } else {
        std::ifstream fin(ipath);
        if (!fin.good()) {
            GGML_ABORT("axera qwen4exp: cannot read %s\n", ipath.c_str());
        }
        nlohmann::json j;
        fin >> j;
        for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
            weight_bytes[it.key()] = it.value().at("bytes").get<size_t>();
        }
        GGML_LOG_INFO("axera qwen4exp: weight source = legacy .bin (%zu banks, mode=%s)\n",
                      weight_bytes.size(), src_mode.c_str());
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
            if (man.has("pre_qsa_q32")) {
                bind_assets(man.get("pre_qsa_q32"), true, seen);
            }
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

    if (have_cfg_json) {
        ngram.ngram_size      = cj.at("ngram_size").get<int>();
        ngram.heads_per_ngram = cj.at("heads_per_ngram").get<int>();
        ngram.eos             = cj.at("eos_token_id").get<int32_t>();
        ngram.image           = cj.at("image_token_id").get<int32_t>();
        ngram.mult            = cj.at("layer_multipliers").get<std::vector<int64_t>>();
        ngram.offsets         = cj.at("head_offsets").get<std::vector<int64_t>>();
        ngram.sizes           = cj.at("head_vocab_sizes").get<std::vector<int64_t>>();
    } else if (ensure_gguf_idx() && gguf_idx.ple.valid) {
        ngram.ngram_size      = gguf_idx.ple.ngram_size;
        ngram.heads_per_ngram = gguf_idx.ple.heads_per_ngram;
        ngram.eos             = gguf_idx.ple.eos_token_id;
        ngram.image           = gguf_idx.ple.image_token_id;
        ngram.mult            = gguf_idx.ple.layer_multipliers;
        ngram.offsets         = gguf_idx.ple.head_offsets;
        ngram.sizes           = gguf_idx.ple.head_vocab_sizes;
        GGML_LOG_INFO("axera qwen4exp: loaded PLE n-gram metadata from GGUF KV (qwen4exp.json absent)\n");
    } else {
        GGML_ABORT("axera qwen4exp: cannot read %s and GGUF lacks qwen4exp.ple.* KV metadata\n", cfg_path.c_str());
    }
    if ((int) ngram.mult.size() != ngram.ngram_size ||
        (int) ngram.offsets.size() != (ngram.ngram_size - 1) * ngram.heads_per_ngram ||
        ngram.offsets.size() != ngram.sizes.size()) {
        GGML_ABORT("axera qwen4exp: inconsistent n-gram metadata in %s\n", cfg_path.c_str());
    }

    const std::string rope_path = try_asset_path(man, "rope.bin");
    const size_t rope_row_bytes = (size_t) rotary * sizeof(float) * 2;
    bool rope_from_file = false;
    if (!weights_from_gguf && !rope_path.empty() && std::ifstream(rope_path).good()) {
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
        const double rope_theta = have_cfg_json ? cj.value("rope_theta", 10000000.0)
                                                : (have_gguf_idx ? gguf_idx.ple.rope_theta : 10000000.0);
        rope_dyn.resize((size_t) rope_context * rotary * 2);
        float * c_out = rope_dyn.data();
        float * s_out = c_out + (size_t) rope_context * rotary;
        q4e_gguf::generate_rope_table(c_out, s_out, rope_context, rotary, rope_theta,
                                      [](int64_t n, const std::function<void(int64_t)> & fn) {
                                          axera_host_pool().run(n, fn);
                                      });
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
            std::fprintf(stderr, "qwen4exp table: %s type=%s rows=%lld row_bytes=%lld file_backed=1\n",
                         what, ggml_type_name(tbl->type), (long long) ggml_nrows(tbl), (long long) row_bytes);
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
        std::fprintf(stderr, "qwen4exp table: %s type=%s rows=%lld row_bytes=%lld file_backed=0\n",
                     what, ggml_type_name(tbl->type), (long long) ggml_nrows(tbl), (long long) row_bytes);
        // The source mapping is no longer read; its pages can go back to the
        // page cache while the Q8_0 copy stays in host memory.
        axera_drop_mapped(tbl, true);
    };
    prepare_q8_table(tok_table, "token_embd", tok_q8, tok_data, tok_row_bytes);
    prepare_q8_table(ple_table, "per_layer_token_embd", ple_q8, ple_data, ple_row_bytes);
    const char * ple_keep_pages_env = std::getenv("GGML_AXERA_Q4E_PLE_KEEP_PAGES");
    ple_keep_pages = !ple_keep_pages_env || !*ple_keep_pages_env ||
        std::atoi(ple_keep_pages_env) != 0;

    if (weights_from_gguf) {
        load_weights_from_gguf(gguf_trefs, gguf_spec);
    } else {
        load_weights_from_bin();
    }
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
    if (n_slots > 1) {
        if (!qsa_paged_layout || !share_state ||
            !state_pre_b.count("gdn_state") || !state_pre_b.count("gdn_conv") || !state_pre_b.count("ple_state")) {
            GGML_ABORT("axera qwen4exp: multi-slot (-np %d) requires paged QSA + shared state\n", n_slots);
        }
        const size_t gs_b = state_pre_b.at("gdn_state");
        const size_t gc_b = state_pre_b.at("gdn_conv");
        const size_t pl_b = state_pre_b.at("ple_state");
        pool_gdn_state = axera_cmm_alloc((size_t) n_slots * gs_b);
        pool_gdn_conv  = axera_cmm_alloc((size_t) n_slots * gc_b);
        pool_ple_state = axera_cmm_alloc((size_t) n_slots * pl_b);
        slots.resize((size_t) n_slots);
        for (int s = 0; s < n_slots; ++s) {
            slots[(size_t) s].gdn_state = axera_cmm_view(pool_gdn_state.get(), (size_t) s * gs_b, gs_b);
            slots[(size_t) s].gdn_conv  = axera_cmm_view(pool_gdn_conv.get(),  (size_t) s * gc_b, gc_b);
            slots[(size_t) s].ple_state = axera_cmm_view(pool_ple_state.get(), (size_t) s * pl_b, pl_b);
            slots[(size_t) s].df2_accept_ctx_raw.assign(8 * (size_t) hidden, (uint16_t) 0);
        }
        for (const auto & [n, bytes] : state_pre_b) {
            if (n == "gdn_state")      state_pre[n] = axera_cmm_view(slots[0].gdn_state.get(), 0, bytes);
            else if (n == "gdn_conv")  state_pre[n] = axera_cmm_view(slots[0].gdn_conv.get(),  0, bytes);
            else if (n == "ple_state") state_pre[n] = axera_cmm_view(slots[0].ple_state.get(), 0, bytes);
            else                       state_pre[n] = axera_cmm_alloc(bytes);
        }
        qsa_free_pages.clear();
        qsa_free_pages.reserve((size_t) pages_dec);
        for (int p = pages_dec - 1; p >= 0; --p) {
            qsa_free_pages.push_back(p);
        }
        qsa_page_dirty.assign((size_t) pages_dec, 0);
        GGML_LOG_INFO("axera qwen4exp: multi-slot enabled (n_slots=%d, total_pages=%d, seq_ctx=%lld, slot_rec=%.2f MiB)\n",
                      n_slots, pages_dec, (long long) seq_context,
                      (double) n_slots * (double) (gs_b + gc_b + pl_b) / 1048576.0);
    } else {
        for (const auto & [n, bytes] : state_pre_b) state_pre[n] = axera_cmm_alloc(bytes);
    }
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
    if (qsa_paged_layout) {
        shared_pages_cmm = axera_cmm_alloc_raw((size_t) qsa_max_pages * sizeof(int32_t));
    }
    auto alloc_dyn_buf = [&](const std::string & n, size_t bytes) -> axera_cmm {
        if (shared_pages_cmm && n == "pages" && bytes == shared_pages_cmm->size) {
            return axera_cmm_view(shared_pages_cmm.get(), 0, bytes);
        }
        return axera_cmm_alloc(bytes);
    };
    for (const auto & [n, bytes] : dyn_pre_b) dyn_pre[n] = alloc_dyn_buf(n, bytes);
    for (const auto & [n, bytes] : dyn_dec_b) dyn_dec[n] = alloc_dyn_buf(n, bytes);
    for (const auto & [n, bytes] : dyn_ver_b) dyn_ver[n] = alloc_dyn_buf(n, bytes);
    if (layered && layered_plan.layer_first) {
        dyn_pre_pages.resize((size_t) layered_plan.max_pages);
        for (auto & page : dyn_pre_pages) {
            for (const auto & [n, bytes] : dyn_pre_b) {
                page[n] = alloc_dyn_buf(n, bytes);
            }
        }
        dyn_pre_layer_meta.resize((size_t) n_layers);
        auto meta_i32 = [&](std::map<std::string, axera_cmm> & m, const char * name, int32_t value) {
            m[name] = axera_cmm_alloc_raw(sizeof(value));
            memcpy(m[name]->vir, &value, sizeof(value));
            flush_range(m[name], m[name]->vir, sizeof(value));
        };
        for (const qwen4exp_layers::call & c : layered_plan.calls) {
            if (c.layer < 0 || c.layer >= n_layers) {
                continue;
            }
            std::map<std::string, axera_cmm> & m = dyn_pre_layer_meta[(size_t) c.layer];
            meta_i32(m, "layer_index", c.layer);
            if (c.kernel == qwen4exp_layers::kind::gdn) {
                meta_i32(m, "gdn_index", c.index);
            } else if (c.kernel == qwen4exp_layers::kind::qsa) {
                meta_i32(m, "qsa_index", c.index);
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
    {
        const char * df_act = std::getenv("GGML_AXERA_DFLASH_ACTIVE");
        if (df2.discovered && (df2.active || (df_act && *df_act && std::atoi(df_act) != 0))) {
            df2.active = true;
            ensure_df2_ready();
        }
    }
    init_dec_head_nvfp4(false);
    init_prefill_opt_kernels();

    // Load the file-backed Q8_0 PLE n-gram table into free CMM sequentially via pread()
    // when explicitly requested (=1) or in default auto mode with sufficient anonymous CMM headroom.
    // Uses 512-row page-aligned ~256 MiB CMM slabs when a single contiguous 20+ GiB block fails due to CMM fragmentation.
    if (ple_q8.empty() && ple_table && ple_data) {
        auto resolve_mapped_file = [](const void * ptr, std::string & path_out, uint64_t & off_out) -> bool {
            const uintptr_t addr = (uintptr_t) ptr;
            std::ifstream mf("/proc/self/maps");
            if (!mf.good()) {
                return false;
            }
            std::string line;
            while (std::getline(mf, line)) {
                unsigned long long lo = 0, hi = 0, moff = 0;
                char perms[8] = {};
                int consumed = 0;
                if (std::sscanf(line.c_str(), "%llx-%llx %7s %llx %*x:%*x %*u %n",
                                &lo, &hi, perms, &moff, &consumed) >= 4 &&
                    addr >= (uintptr_t) lo && addr < (uintptr_t) hi && consumed > 0) {
                    const char * p = line.c_str() + consumed;
                    while (*p == ' ' || *p == '\t') ++p;
                    if (*p == '/') {
                        path_out = p;
                        off_out = (uint64_t) moff + (uint64_t) (addr - (uintptr_t) lo);
                        return true;
                    }
                }
            }
            return false;
        };

        const size_t bytes = ggml_nbytes(ple_table);
        const char * ple_cmm_env = std::getenv("GGML_AXERA_Q4E_PLE_CMM");
        enum { PLE_CMM_OFF, PLE_CMM_ON, PLE_CMM_AUTO } ple_cmm_mode = PLE_CMM_AUTO;
        if (ple_cmm_env && *ple_cmm_env) {
            if (!std::strcmp(ple_cmm_env, "0") || !std::strcmp(ple_cmm_env, "off") ||
                !std::strcmp(ple_cmm_env, "false")) {
                ple_cmm_mode = PLE_CMM_OFF;
            } else if (!std::strcmp(ple_cmm_env, "1") || !std::strcmp(ple_cmm_env, "on") ||
                       !std::strcmp(ple_cmm_env, "true")) {
                ple_cmm_mode = PLE_CMM_ON;
            } else {
                ple_cmm_mode = PLE_CMM_AUTO;
            }
        }
        const char * hr_env = std::getenv("GGML_AXERA_Q4E_PLE_CMM_HEADROOM_MIB");
        const size_t default_hr_mib = 1536u
            + (n_slots > 1 ? (size_t) n_slots * 48u : 0u)
            + (df2.discovered && !df2.ready ? 512u : 0u);
        const size_t headroom = (size_t) (hr_env && *hr_env ? std::max(0, std::atoi(hr_env)) : (int) default_hr_mib) << 20;
        bool want_ple_cmm = (ple_cmm_mode == PLE_CMM_ON);
        if (ple_cmm_mode == PLE_CMM_AUTO) {
            size_t remain_b = 0, total_b = 0;
            axera_cmm_memory(&remain_b, &total_b);
            if (remain_b >= bytes + headroom) {
                want_ple_cmm = true;
                GGML_LOG_INFO("axera qwen4exp: PLE_CMM=auto enabled (need %.2f GiB + %.2f GiB headroom, anonymous free %.2f GiB)\n",
                              bytes / 1073741824.0, headroom / 1073741824.0, remain_b / 1073741824.0);
            } else {
                GGML_LOG_INFO("axera qwen4exp: PLE_CMM=auto skipped (need %.2f GiB + %.2f GiB headroom, anonymous free %.2f GiB)\n",
                              bytes / 1073741824.0, headroom / 1073741824.0, remain_b / 1073741824.0);
            }
        }
        if (want_ple_cmm) {
            GGML_LOG_INFO("axera qwen4exp: loading %.2f GiB PLE table to CMM\n", bytes / 1073741824.0);
            ple_cmm = axera_cmm_try_alloc_raw(bytes);
            if (!ple_cmm && ple_row_bytes > 0) {
                // Contiguous 20+ GiB CMM allocation failed (e.g. npu_queue_swap fragmentation).
                // Fall back to row-aligned 256 MiB CMM slabs (exact multiple of 512 rows so
                // slab_rows * ple_row_bytes is page-aligned and never drifts under GGML_PAD).
                const int64_t total_rows = ple_table->ne[1];
                int64_t slab_rows = std::max<int64_t>(1, (int64_t) ((256ULL << 20) / (size_t) ple_row_bytes));
                if (slab_rows > 512) {
                    slab_rows = (slab_rows / 512) * 512;
                }
                const int64_t n_slabs = (total_rows + slab_rows - 1) / slab_rows;
                std::vector<axera_cmm> slabs;
                slabs.reserve((size_t) n_slabs);
                bool all_ok = true;
                size_t alloc_sum = 0;
                for (int64_t s = 0; s < n_slabs; ++s) {
                    const int64_t r0 = s * slab_rows;
                    const int64_t nr = std::min(slab_rows, total_rows - r0);
                    const size_t sb_bytes = (size_t) nr * (size_t) ple_row_bytes;
                    axera_cmm seg = (ple_cmm_mode == PLE_CMM_AUTO) ? axera_cmm_try_alloc_raw(sb_bytes)
                                                                   : axera_cmm_alloc_raw(sb_bytes);
                    if (!seg) {
                        all_ok = false;
                        break;
                    }
                    alloc_sum += sb_bytes;
                    slabs.push_back(std::move(seg));
                }
                if (all_ok) {
                    ple_cmm_slabs       = std::move(slabs);
                    ple_slab_rows       = slab_rows;
                    ple_cmm_total_bytes = alloc_sum;
                    GGML_LOG_INFO("axera qwen4exp: PLE_CMM allocated via %zu x ~1 GiB slabs (%.2f GiB total)\n",
                                  ple_cmm_slabs.size(), alloc_sum / 1073741824.0);
                } else {
                    slabs.clear();
                    GGML_LOG_WARN("axera qwen4exp: PLE_CMM=auto failed slabbed CMM alloc (%.2f GiB); falling back to file-backed PLE\n",
                                  bytes / 1073741824.0);
                }
            } else if (!ple_cmm) {
                GGML_LOG_WARN("axera qwen4exp: PLE_CMM=auto failed to allocate %.2f GiB contiguous CMM; falling back to file-backed PLE\n",
                              bytes / 1073741824.0);
            } else {
                ple_cmm_total_bytes = bytes;
            }
        }
        if (ple_cmm || !ple_cmm_slabs.empty()) {
            axera_timer t("qwen4exp host_ple_table_cmm");
            const int64_t t0 = ggml_time_us();
            std::string gguf_path_ple;
            uint64_t gguf_off = 0;
            constexpr size_t CHUNK = 64u << 20;
            bool loaded_via_pread = false;
            auto fill_segment = [&](int fd, uint8_t * dst, size_t seg_off, size_t seg_bytes) -> bool {
                size_t done = 0;
                while (done < seg_bytes) {
                    const size_t k = std::min(CHUNK, seg_bytes - done);
                    size_t got = 0;
                    while (got < k) {
                        const ssize_t r = pread(fd, (char *) dst + done + got,
                                                k - got, (off_t) (gguf_off + seg_off + done + got));
                        if (r < 0 && errno == EINTR) continue;
                        if (r <= 0) return false;
                        got += (size_t) r;
                    }
                    posix_fadvise(fd, (off_t) (gguf_off + seg_off + done), (off_t) k, POSIX_FADV_DONTNEED);
                    done += k;
                }
                return true;
            };
            if (resolve_mapped_file(ple_data, gguf_path_ple, gguf_off)) {
                const int fd = open(gguf_path_ple.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd >= 0) {
                    posix_fadvise(fd, (off_t) gguf_off, (off_t) bytes, POSIX_FADV_SEQUENTIAL);
                    bool ok = true;
                    if (ple_cmm) {
                        ok = fill_segment(fd, (uint8_t *) ple_cmm->vir, 0, bytes);
                    } else {
                        const int64_t total_rows = ple_table->ne[1];
                        size_t off = 0;
                        for (size_t s = 0; s < ple_cmm_slabs.size() && ok; ++s) {
                            const int64_t r0 = (int64_t) s * ple_slab_rows;
                            const int64_t nr = std::min(ple_slab_rows, total_rows - r0);
                            const size_t seg_b = (size_t) nr * (size_t) ple_row_bytes;
                            ok = fill_segment(fd, (uint8_t *) ple_cmm_slabs[s]->vir, off, seg_b);
                            off += seg_b;
                        }
                        GGML_ASSERT(!ok || off == bytes);
                    }
                    close(fd);
                    loaded_via_pread = ok;
                }
            }
            if (!loaded_via_pread) {
                if (ple_cmm) {
                    for (size_t off = 0; off < bytes; off += CHUNK) {
                        const size_t n = std::min(CHUNK, bytes - off);
                        std::memcpy((uint8_t *) ple_cmm->vir + off, ple_data + off, n);
                        (void) madvise((void *) (ple_data + off), n, MADV_DONTNEED);
                    }
                } else {
                    const int64_t total_rows = ple_table->ne[1];
                    size_t base_off = 0;
                    for (size_t s = 0; s < ple_cmm_slabs.size(); ++s) {
                        const int64_t r0 = (int64_t) s * ple_slab_rows;
                        const int64_t nr = std::min(ple_slab_rows, total_rows - r0);
                        const size_t seg_b = (size_t) nr * (size_t) ple_row_bytes;
                        for (size_t off = 0; off < seg_b; off += CHUNK) {
                            const size_t n = std::min(CHUNK, seg_b - off);
                            std::memcpy((uint8_t *) ple_cmm_slabs[s]->vir + off, ple_data + base_off + off, n);
                            (void) madvise((void *) (ple_data + base_off + off), n, MADV_DONTNEED);
                        }
                        base_off += seg_b;
                    }
                    GGML_ASSERT(base_off == bytes);
                }
            }
            if (ple_cmm) {
                ple_data = (const uint8_t *) ple_cmm->vir;
            }
            ple_pages_queued = true;
            axera_drop_file_pages(ple_table);
            GGML_LOG_INFO("axera qwen4exp: PLE table loaded to CMM (%s) via %s in %.2f s (%.2f GiB/s)\n",
                          ple_cmm ? "contiguous" : (std::to_string(ple_cmm_slabs.size()) + " slabs").c_str(),
                          loaded_via_pread ? "pread" : "memcpy",
                          (ggml_time_us() - t0) / 1e6,
                          (bytes / 1073741824.0) / std::max(1e-3, (ggml_time_us() - t0) / 1e6));
        }
    }
    init_ple_cache();
}

void qwen4exp::reset_state() {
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
    // Shipped pre_gdn.axmodel (qg1_h2_legacy) ignores state_active=0 on its
    // <=256 fast path and leaves prior gdn_state/gdn_conv residue across c0=0
    // resets, causing cross-request hallucinations and repetition loops.
    // Default to clearing GDN state on c0=0 (~3-6 ms in parallel); callers
    // with verified fixed kernels can still opt out via GGML_AXERA_Q4E_RESET_GDN=0.
    const bool reset_gdn = flag("GGML_AXERA_Q4E_RESET_GDN", true);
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
        if (is_paged_qsa && n_slots > 1) {
        // Multi-slot shares the physical QSA pool across all slots; reset only this
        // slot's own pages by returning them to the free list (zeroed lazily on reuse).
        return;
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
    if (n_slots > 1) {
        release_slot_pages(0);
    }
    state_owner = state_side::none;
    ver_pending = false;
    ver_fused_mode = false;
    ver_df2_mode = false;
    ver_c0 = -1;
    ver_pos0 = -1;
    ver_rows = 0;
    mtp_spec_active = false;
    reset_mtp_state();
    reset_df2_state();
    dump_group = false;
    dump_pages = 0;
}

size_t qwen4exp::state_size(uint32_t flags) const {
    if (!inited || state_pre.empty()) {
        return 0;
    }
    const bool partial = (flags & state_flags_partial_only) != 0 && qsa_paged_layout;
    int64_t eff_cell = cell;
    size_t  tok_sz   = tok_hist.size();
    size_t  pos_sz   = pos_hist.size();
    if (n_slots > 1) {
        const int sid = std::clamp<int>(axera_state_seq_id(), 0, n_slots - 1);
        if (sid != active_slot) {
            const slot_ctx & sl = slots[(size_t) sid];
            eff_cell = sl.cell;
            if (sl.ver_pending && sl.ver_df2_mode && sl.df2_defer_commit_valid &&
                sl.df2_defer_commit_next_c0 > sl.ver_c0 && sl.df2_defer_commit_next_c0 <= sl.ver_c0 + sl.ver_rows) {
                eff_cell = sl.df2_defer_commit_next_c0;
            }
            tok_sz = sl.tok_hist.size();
            pos_sz = sl.pos_hist.size();
        } else if (ver_pending && ver_df2_mode && df2.defer_commit_valid &&
                   df2.defer_commit_next_c0 > ver_c0 && df2.defer_commit_next_c0 <= ver_c0 + ver_rows) {
            eff_cell = df2.defer_commit_next_c0;
        }
    } else if (ver_pending && ver_df2_mode && df2.defer_commit_valid &&
               df2.defer_commit_next_c0 > ver_c0 && df2.defer_commit_next_c0 <= ver_c0 + ver_rows) {
        eff_cell = df2.defer_commit_next_c0;
    }
    const int64_t used_cells = eff_cell < 0 ? 0 : std::min<int64_t>(eff_cell, context);
    const size_t  tok_n      = (size_t) std::min<int64_t>(used_cells, (int64_t) tok_sz);
    const size_t  pos_n      = (size_t) std::min<int64_t>(used_cells * 4, (int64_t) pos_sz);
    const int32_t qsa_pages  = qsa_pages_for_context();
    size_t total = sizeof(q4e_state_header) + tok_n * sizeof(int32_t) + pos_n * sizeof(int32_t);
    auto add_map = [&](const std::map<std::string, size_t> & sizes) {
        for (const auto & [name, bytes] : sizes) {
            if (partial && (name == "qsa_cache" || name == "qsa_index_cache")) {
                continue;
            }
            const bool is_paged_qsa = qsa_paged_layout &&
                (name == "qsa_cache" || name == "qsa_index_cache" || name == "qsa_raw_tail");
            const int layers = is_paged_qsa ? 1 : std::max(1, qwen4exp_state::layers(name, { n_gdn, n_qsa }));
            if (bytes % (size_t) layers) {
                return false;
            }
            const size_t stride = bytes / (size_t) layers;
            size_t used = stride;
            if (partial && name == "qsa_raw_tail") {
                try {
                    size_t boff = 0;
                    qwen4exp_state::qsa_paged_active_tail_slice(bytes, pages_dec, used_cells, boff, used);
                } catch (const std::invalid_argument &) {
                    return false;
                }
            } else if (is_paged_qsa) {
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
    struct slot_restore {
        qwen4exp * self;
        int prev;
        ~slot_restore() { if (self->n_slots > 1) self->switch_slot(prev); }
    } sr{ this, active_slot };
    if (n_slots > 1) {
        switch_slot(std::clamp<int>(axera_state_seq_id(), 0, n_slots - 1));
    }
    if (!ver_pending) {
        return;
    }
    if (ver_pos0 >= 0 && n_cells > ver_pos0 && n_cells <= ver_pos0 + ver_rows) {
        verify_rewind(ver_c0 + (n_cells - ver_pos0));
    } else if (n_cells > ver_c0 && n_cells <= ver_c0 + ver_rows) {
        verify_rewind(n_cells);
    }
}

size_t qwen4exp::state_write(void * dst, size_t size, uint32_t flags) {
    struct slot_restore {
        qwen4exp * self;
        int prev;
        ~slot_restore() { if (self->n_slots > 1) self->switch_slot(prev); }
    } sr{ this, active_slot };
    if (n_slots > 1) {
        switch_slot(std::clamp<int>(axera_state_seq_id(), 0, n_slots - 1));
    }
    if (!inited || state_pre.empty() || !dst || cell < 0 || cell > context) {
        return 0;
    }
    if (ver_pending) {
        const int64_t target_c = (ver_df2_mode && df2.defer_commit_valid &&
            df2.defer_commit_next_c0 > ver_c0 && df2.defer_commit_next_c0 <= ver_c0 + ver_rows)
            ? df2.defer_commit_next_c0
            : cell;
        if (target_c > ver_c0 && target_c <= ver_c0 + ver_rows) {
            verify_rewind(target_c);
        }
    }
    flush_df2_gdn_deltas();
    const bool partial = (flags & state_flags_partial_only) != 0 && qsa_paged_layout;
    const size_t total = state_size(flags);
    if (!total || size < total) {
        return 0;
    }
    if (sequence_uid == 0) {
        sequence_uid = next_q4e_sequence_uid();
    }
    const int64_t used_cells = cell;
    const int32_t qsa_pages = qsa_pages_for_context();
    auto count_banks = [&](const std::map<std::string, size_t> & sizes) {
        uint64_t n = 0;
        for (const auto & [name, bytes] : sizes) {
            (void) bytes;
            if (partial && (name == "qsa_cache" || name == "qsa_index_cache")) {
                continue;
            }
            ++n;
        }
        return n;
    };
    uint8_t * o = (uint8_t *) dst;
    q4e_state_header h;
    std::memset(&h, 0, sizeof(h));
    std::memcpy(h.magic, "Q4ESTAT", 7);
    h.version      = 2;
    h.header_bytes = sizeof(h);
    h.context      = (uint64_t) context;
    h.cell         = cell;
    h.tok_n        = tok_hist.size();
    h.pos_n        = pos_hist.size();
    h.banks        = count_banks(state_pre_b) + (state_shared ? 0 : count_banks(state_dec_b));
    h.owner        = (uint32_t) state_owner;
    h.shared       = state_shared ? 1u : 0u;
    h.flags        = partial ? state_flags_partial_only : 0u;
    h.sequence_uid = sequence_uid;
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
            if (partial && (name == "qsa_cache" || name == "qsa_index_cache")) {
                continue;
            }
            const bool is_paged_qsa = qsa_paged_layout &&
                (name == "qsa_cache" || name == "qsa_index_cache" || name == "qsa_raw_tail");
            const int layers = is_paged_qsa ? 1 : std::max(1, qwen4exp_state::layers(name, { n_gdn, n_qsa }));
            const size_t stride = bytes / (size_t) layers;
            size_t used = stride;
            size_t boff = 0;
            if (partial && name == "qsa_raw_tail") {
                qwen4exp_state::qsa_paged_active_tail_slice(bytes, pages_dec, used_cells, boff, used);
            } else if (is_paged_qsa) {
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
            b.byte_offset = boff;
            std::memcpy(o, &b, sizeof(b));
            o += sizeof(b);
            const axera_cmm & c = state.at(name);
            if (used > 0) {
                if (n_slots > 1 && is_paged_qsa) {
                    const size_t page_b = bytes / (size_t) pages_dec;
                    if (partial && name == "qsa_raw_tail") {
                        const int64_t lp = used_cells / PAGE;
                        if (lp >= 0 && lp < (int64_t) cur_phys_pages.size()) {
                            const int32_t pp = slot_phys_page(lp);
                            uint8_t * p = (uint8_t *) c->vir + (size_t) pp * page_b;
                            invalidate_range(c, p, used);
                            std::memcpy(o, p, used);
                        } else {
                            std::memset(o, 0, used);
                        }
                        o += used;
                    } else {
                        const int np = (int) (used / page_b);
                        uint8_t * out_base = o;
                        axera_host_pool().run(np, [&](int64_t lp) {
                            const int32_t pp = slot_phys_page(lp);
                            uint8_t * p = (uint8_t *) c->vir + (size_t) pp * page_b;
                            invalidate_range(c, p, page_b);
                            std::memcpy(out_base + (size_t) lp * page_b, p, page_b);
                        });
                        o += used;
                    }
                } else if (layers >= 4 && used >= (256u << 10)) {
                    uint8_t * out_base = o;
                    axera_host_pool().run(layers, [&](int64_t l) {
                        uint8_t * p = (uint8_t *) c->vir + (size_t) l * stride + boff;
                        invalidate_range(c, p, used);
                        std::memcpy(out_base + (size_t) l * used, p, used);
                    });
                    o += (size_t) layers * used;
                } else if (layers == 1 && used >= (4u << 20)) {
                    constexpr size_t CHUNK = 4u << 20;
                    const int64_t nchunks = (int64_t) ((used + CHUNK - 1) / CHUNK);
                    uint8_t * out_base = o;
                    uint8_t * src_base = (uint8_t *) c->vir + boff;
                    axera_host_pool().run(nchunks, [&](int64_t ci) {
                        const size_t co = (size_t) ci * CHUNK;
                        const size_t cl = std::min(CHUNK, used - co);
                        invalidate_range(c, src_base + co, cl);
                        std::memcpy(out_base + co, src_base + co, cl);
                    });
                    o += used;
                } else {
                    for (int l = 0; l < layers; ++l) {
                        uint8_t * p = (uint8_t *) c->vir + (size_t) l * stride + boff;
                        invalidate_range(c, p, used);
                        std::memcpy(o, p, used);
                        o += used;
                    }
                }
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
    struct slot_restore {
        qwen4exp * self;
        int prev;
        ~slot_restore() { if (self->n_slots > 1) self->switch_slot(prev); }
    } sr{ this, active_slot };
    if (n_slots > 1) {
        switch_slot(std::clamp<int>(axera_state_seq_id(), 0, n_slots - 1));
    }
    if (!src || size < sizeof(q4e_state_header) || state_pre.empty()) {
        return 0;
    }
    q4e_state_header h;
    std::memcpy(&h, src, sizeof(h));
    const bool want_partial = (flags & state_flags_partial_only) != 0 && qsa_paged_layout;
    const bool blob_partial = (h.flags & state_flags_partial_only) != 0;
    if (std::memcmp(h.magic, "Q4ESTAT", 7) != 0 || h.version != 2 ||
        h.header_bytes != sizeof(h) || h.context != (uint64_t) context ||
        h.shared != (state_shared ? 1u : 0u) || h.owner > 2 ||
        blob_partial != want_partial ||
        h.cell < 0 || h.cell > context || h.tok_n != (uint64_t) h.cell ||
        h.pos_n != h.tok_n * 4) {
        return 0;
    }
    const size_t base = sizeof(h) + (size_t) h.tok_n * sizeof(int32_t) +
                        (size_t) h.pos_n * sizeof(int32_t);
    if (base > size) {
        return 0;
    }
    const uint8_t * tok_src = (const uint8_t *) src + sizeof(h);
    const uint8_t * pos_src = tok_src + (size_t) h.tok_n * sizeof(int32_t);
    if (blob_partial) {
        // A partial checkpoint relies on the append-only QSA KV prefix [0, h.cell) still being
        // live in CMM for the exact same sequence.  Verify sequence_uid, cell bound, and token/pos prefix.
        if (h.sequence_uid == 0 || h.sequence_uid != sequence_uid ||
            h.cell > cell || h.tok_n > tok_hist.size() || h.pos_n > pos_hist.size()) {
            return 0;
        }
        if (h.tok_n > 0 && std::memcmp(tok_src, tok_hist.data(), (size_t) h.tok_n * sizeof(int32_t)) != 0) {
            return 0;
        }
        if (h.pos_n > 0 && std::memcmp(pos_src, pos_hist.data(), (size_t) h.pos_n * sizeof(int32_t)) != 0) {
            return 0;
        }
    }
    auto expected_bank_count = [&](const std::map<std::string, size_t> & sizes) {
        uint64_t n = 0;
        for (const auto & [name, bytes] : sizes) {
            (void) bytes;
            if (blob_partial && (name == "qsa_cache" || name == "qsa_index_cache")) {
                continue;
            }
            ++n;
        }
        return n;
    };
    if (h.banks != expected_bank_count(state_pre_b) + (state_shared ? 0 : expected_bank_count(state_dec_b))) {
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
    const uint8_t * p = pos_src + (size_t) h.pos_n * sizeof(int32_t);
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
        if (blob_partial && (name == "qsa_cache" || name == "qsa_index_cache")) {
            return 0;
        }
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
        size_t expect_off = 0;
        if (blob_partial && name == "qsa_raw_tail") {
            try {
                qwen4exp_state::qsa_paged_active_tail_slice(bytes, pages_dec, h.cell, expect_off, expect);
            } catch (const std::invalid_argument &) {
                return 0;
            }
        } else if (is_paged_qsa) {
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
        if (e.b.byte_offset != expect_off || e.b.used_bytes != expect ||
            expect_off + expect > e.b.stride ||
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
    if (n_slots > 1 && !blob_partial) {
        release_slot_pages(0);
        if (!ensure_slot_pages(h.cell)) {
            return 0;
        }
    }
    for (const entry & e : entries) {
        const bool pooled = std::strcmp(e.b.name, "qsa_pooled") == 0;
        const bool is_paged_qsa_e = qsa_paged_layout &&
            (std::strcmp(e.b.name, "qsa_cache") == 0 ||
             std::strcmp(e.b.name, "qsa_index_cache") == 0 ||
             std::strcmp(e.b.name, "qsa_raw_tail") == 0);
        const size_t used = (size_t) e.b.used_bytes;
        const size_t boff = (size_t) e.b.byte_offset;
        if (used == 0 && !pooled) {
            continue;
        }
        if (n_slots > 1 && is_paged_qsa_e) {
            const size_t page_b = (size_t) e.b.total_bytes / (size_t) pages_dec;
            if (blob_partial && std::strcmp(e.b.name, "qsa_raw_tail") == 0) {
                const int64_t lp = h.cell / PAGE;
                if (lp >= 0 && lp < (int64_t) cur_phys_pages.size()) {
                    const int32_t pp = slot_phys_page(lp);
                    uint8_t * q = (uint8_t *) (*e.c)->vir + (size_t) pp * page_b;
                    std::memcpy(q, e.payload, used);
                    flush_range(*e.c, q, used);
                }
            } else {
                const int np = (int) (used / page_b);
                axera_host_pool().run(np, [&](int64_t lp) {
                    const int32_t pp = slot_phys_page(lp);
                    uint8_t * q = (uint8_t *) (*e.c)->vir + (size_t) pp * page_b;
                    std::memcpy(q, e.payload + (size_t) lp * page_b, page_b);
                    flush_range(*e.c, q, page_b);
                });
            }
        } else if (!pooled && e.b.layers >= 4 && used >= (256u << 10)) {
            axera_host_pool().run((int64_t) e.b.layers, [&](int64_t l) {
                uint8_t * q = (uint8_t *) (*e.c)->vir + (size_t) l * (size_t) e.b.stride + boff;
                std::memcpy(q, e.payload + (size_t) l * used, used);
                flush_range(*e.c, q, used);
            });
        } else if (!pooled && e.b.layers == 1 && used >= (4u << 20)) {
            constexpr size_t CHUNK = 4u << 20;
            const int64_t nchunks = (int64_t) ((used + CHUNK - 1) / CHUNK);
            uint8_t * dst_base = (uint8_t *) (*e.c)->vir + boff;
            axera_host_pool().run(nchunks, [&](int64_t ci) {
                const size_t co = (size_t) ci * CHUNK;
                const size_t cl = std::min(CHUNK, used - co);
                std::memcpy(dst_base + co, e.payload + co, cl);
                flush_range(*e.c, dst_base + co, cl);
            });
        } else {
            for (uint32_t l = 0; l < e.b.layers; ++l) {
                uint8_t * q = (uint8_t *) (*e.c)->vir + (size_t) l * (size_t) e.b.stride + boff;
                const size_t prep = pooled ? (size_t) e.b.stride : used;
                if (pooled) {
                    invalidate_range(*e.c, q, prep);
                    std::memset(q + used, 0, (size_t) e.b.stride - used);
                }
                if (used > 0) {
                    std::memcpy(q, e.payload + (size_t) l * used, used);
                }
                flush_range(*e.c, q, prep);
            }
        }
    }
    tok_hist.assign((const int32_t *) tok_src, (const int32_t *) tok_src + h.tok_n);
    pos_hist.assign((const int32_t *) pos_src, (const int32_t *) pos_src + h.pos_n);
    cell = h.cell;
    if (n_slots > 1 && blob_partial) {
        const int keep_pages = (int) ((h.cell + PAGE - 1) / PAGE);
        release_slot_pages(std::max(1, keep_pages));
    }
    state_owner = (state_side) h.owner;
    ver_pending = false;
    ver_fused_mode = false;
    ver_df2_mode = false;
    ver_c0 = -1;
    ver_pos0 = -1;
    ver_rows = 0;
    mtp_spec_active = false;
    reset_mtp_state();
    if (blob_partial) {
        // Keep the warm DFlash2 historical Draft KV ring up to the restored position!
        int32_t restored_pos_from = 0;
        if (h.cell > 0 && pos_hist.size() >= (size_t) h.cell * 4) {
            const size_t b0 = (size_t) (h.cell - 1) * 4;
            restored_pos_from = std::max({ pos_hist[b0], pos_hist[b0 + 1], pos_hist[b0 + 2] }) + 1;
        }
        if (df2.ready) {
            df2_trim_from(restored_pos_from);
        }
        df2.pending_nprev      = 0;
        df2.pending_prev_c0    = 0;
        df2.last_v8_rows       = 0;
        df2.accept_ctx_n       = 0;
        df2.defer_commit_valid = false;
        df2.use_cpu_v8_out     = false;
        df2.last_anchor_id     = -1;
        df2.tok_embd_preloaded = false;
        df2.ple_embd_preloaded = false;
        df2.tail_ctx_pos.clear();
        df2.tail_ctx_raw.clear();
    } else {
        sequence_uid = h.sequence_uid ? h.sequence_uid : next_q4e_sequence_uid();
        reset_df2_state();
    }
    sequence_decode_dumped = false;
    dump_group = false;
    dump_pages = 0;
    return size;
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
    // Default auto: the decode n-gram gather touches a handful of random
    // file-backed rows per token; populating those pages up front is ~5x
    // faster than taking the same faults inside the Q8 conversion pass.
    // Prefill groups are large and sequential, so they keep the demand-fault
    // path (identical to the released binary).
    ple_prefetch_policy = 1;
    if (const char * pf = std::getenv("GGML_AXERA_Q4E_NGRAM_PREFETCH"); pf && *pf) {
        if (!std::strcmp(pf, "off") || !std::strcmp(pf, "0")) {
            ple_prefetch_policy = 0;
        } else if (!std::strcmp(pf, "populate")) {
            ple_prefetch_policy = 2;
        } else if (!std::strcmp(pf, "willneed")) {
            ple_prefetch_policy = 3;
        } else {
            ple_prefetch_policy = 1;
        }
    }
    // Legacy switches stay authoritative when explicitly enabled.
    const char * pop_env = std::getenv("GGML_AXERA_Q4E_NGRAM_POPULATE");
    const char * wn_env  = std::getenv("GGML_AXERA_Q4E_NGRAM_WILLNEED");
    if (pop_env && *pop_env && std::atoi(pop_env) != 0) {
        ple_prefetch_policy = 2;
    } else if (wn_env && *wn_env && std::atoi(wn_env) != 0) {
        ple_prefetch_policy = 3;
    }
    ple_cache_populate = ple_prefetch_policy == 2;
    ple_cache_willneed = ple_prefetch_policy == 3;
    // The one-shot mincore() walks the whole 20.75 GiB mapping.  It is never
    // worth that cost for the tiny decode batches, so only the explicit
    // MINCORE=1 A/B enables it.
    const char * mc_env = std::getenv("GGML_AXERA_Q4E_PLE_MINCORE");
    ple_cache_mincore = mc_env && *mc_env && std::atoi(mc_env) != 0;
    ple_cache_enabled = ple_keep_pages && mode != "off" &&
        !ple_cmm && ple_cmm_slabs.empty() &&
        ple_data == (const uint8_t *) ple_table->data;
    if (!ple_cache_enabled) {
        ple_cache_populate = false;
        ple_prefetch_policy = 0;
        GGML_LOG_INFO("axera qwen4exp: PLE page cache off willneed=%d\n",
                      (int) ple_cache_willneed);
        return;
    }
    const int cap_mib = std::max(0, env_int("GGML_AXERA_Q4E_PLE_CACHE_MIB", 2048));
    ple_cache_cap_bytes = (size_t) cap_mib << 20;
    // Populate is applied per call in gather_ngram(): auto only for the
    // small (decode) batches.
    ple_cache_populate = ple_prefetch_policy == 2;
    ple_page_size = pg;
    ple_cache_base = ple_data;
    ple_cache_bytes = ggml_nbytes(ple_table);
    ple_cache.init(ple_cache_bytes, pg, ple_cache_cap_bytes);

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
    const char * policy_name = ple_prefetch_policy == 0 ? "off" :
                               ple_prefetch_policy == 1 ? "auto" :
                               ple_prefetch_policy == 2 ? "populate" : "willneed";
    GGML_LOG_INFO("axera qwen4exp: PLE page cache mode=%s cap=%s prefetch=%s populate=%d willneed=%d "
                  "evict_fadvise=%d background=%d MiB\n",
                  mode.c_str(), cap_mib > 0 ? (std::to_string(cap_mib) + " MiB").c_str() : "unlimited",
                  policy_name, (int) ple_cache_populate, (int) ple_cache_willneed,
                  (int) ple_cache_evict_fadvise, prefetch_mib);
    std::fprintf(stderr, "qwen4exp ple cache: enabled=%d mode=%s cap_mib=%d prefetch=%s populate=%d willneed=%d mincore=%d "
                 "table_mib=%.1f file_backed=%d\n",
                 (int) ple_cache_enabled, mode.c_str(), cap_mib, policy_name,
                 (int) ple_cache_populate, (int) ple_cache_willneed, (int) ple_cache_mincore,
                 ple_cache_bytes / 1048576.0,
                 (int) (ple_data == (const uint8_t *) ple_table->data));
}

void qwen4exp::probe_ple_residency() {
    if (ple_resident_probed || !ple_cache_enabled || ple_cache_bytes == 0) {
        return;
    }
    ple_resident_probed = true;
    if (!ple_cache_mincore) {
        std::fprintf(stderr, "qwen4exp ple cache: mincore skipped (prefetch treats every cold page as absent)\n");
        return;
    }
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
        rt.res[i] = axera_cmm_alloc(residual);
    }
    for (const qwen4exp_layers::tensor & t : p.scratch) {
        rt.scratch_b[t.name] = t.bytes;
        // Zero-initialize decode/layered scratch (e.g. ple_tmp, gdn_state_sel, gdn_conv_sel)
        // so legacy ABI keep-alive reads in dec_loop40_opt never encounter uninitialized NaN/Inf.
        rt.scratch[t.name]  = axera_cmm_alloc(t.bytes);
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
        rt.res[i] = axera_cmm_alloc(residual);
    }
    for (const qwen4exp_layers::tensor & t : p.scratch) {
        rt.scratch_b[t.name] = t.bytes;
        // Zero-initialize decode scratch (ple_tmp, gdn_state_sel, gdn_conv_sel) so legacy
        // ABI keep-alive reads in dec_loop40_opt never hit uninitialized NaN/Inf in CMM.
        rt.scratch[t.name]   = axera_cmm_alloc(t.bytes);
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
        if (k->find_input("mixed_attn") >= 0)     check_in(*k, "mixed_attn", page_ffn);
        if (k->find_input("injection_attn") >= 0) check_in(*k, "injection_attn", page_inj);
        if (k->find_input("mixed_ffn") >= 0)      check_in(*k, "mixed_ffn", page_ffn);
        if (k->find_input("injection_ffn") >= 0)  check_in(*k, "injection_ffn", page_inj);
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
        if (qsa_causal.find_input("mixed_attn") >= 0)     check_in(qsa_causal, "mixed_attn", page_ffn);
        if (qsa_causal.find_input("injection_attn") >= 0) check_in(qsa_causal, "injection_attn", page_inj);
        if (qsa_causal.find_input("mixed_ffn") >= 0)      check_in(qsa_causal, "mixed_ffn", page_ffn);
        if (qsa_causal.find_input("injection_ffn") >= 0)  check_in(qsa_causal, "injection_ffn", page_inj);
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
        if (moe.find_input("mixed_ffn") >= 0)     check_in(moe, "mixed_ffn", tier_ffn);
        if (moe.find_input("injection_ffn") >= 0) check_in(moe, "injection_ffn", tier_inj);
        check_in(moe, "moe_scratch", 4 * (rows + 1) * hidden * sizeof(ggml_bf16_t));
        if (moe.find_input("moe_out") >= 0)       check_in(moe, "moe_out", tier_ffn);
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
        rt.res[i] = axera_cmm_alloc(group_res);
    }
    for (const qwen4exp_layers::tensor & t : p.scratch) {
        rt.scratch_b[t.name] = t.bytes;
        // Zero-initialize decode/layered scratch (e.g. ple_tmp, gdn_state_sel, gdn_conv_sel)
        // so legacy ABI keep-alive reads in dec_loop40_opt never encounter uninitialized NaN/Inf.
        rt.scratch[t.name]  = axera_cmm_alloc(t.bytes);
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
                                        int valid_rows, int moe_tier, const char * role_override,
                                        axera_npu_batch * batch,
                                        const std::map<std::string, axera_cmm> * layer_meta) {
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
                    const char * q32_env = std::getenv("GGML_AXERA_Q4E_QSA_Q32");
                    const bool q32 = q32_env && *q32_env && std::atoi(q32_env) != 0;
                    if (q32 && kv_length <= 4096 && man.has("pre_qsa_q32")) {
                        role = "pre_qsa_q32";
                    }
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
    if (v.moe && !batch) {
        const int32_t rows = (int32_t) (valid_rows >= 0 ? valid_rows : pages * p.page_rows);
        auto it = dyn.find("valid_tokens");
        if (it != dyn.end() && it->second->size >= sizeof(rows)) {
            memcpy(it->second->vir, &rows, sizeof(rows));
            flush_range(it->second, it->second->vir, sizeof(rows));
        }
    }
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

    prefill_io_key io_key;
    io_key.step    = (uintptr_t) v.step;
    io_key.desc    = (uintptr_t) k.desc;
    io_key.res_in  = v.res_in;
    io_key.res_out = v.res_out;
    io_key.layer   = v.layer;
    io_key.slot    = active_slot;
    io_key.moe     = v.moe;
    const prefill_io_set * cached_io = nullptr;
    const bool io_cache_enabled = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_IO_CACHE");
        return !e || !*e || std::atoi(e) != 0;
    }();
    if (batch && io_cache_enabled) {
        auto it = prefill_io_cache.find(io_key);
        if (it != prefill_io_cache.end()) {
            cached_io = &it->second;
            ++prefill_io_hits;
        } else {
            ++prefill_io_misses;
        }
    }

    std::vector<AX_ENGINE_IO_BUFFER_T> in;
    std::vector<AX_ENGINE_IO_BUFFER_T> out;
    std::vector<prefill_io_patch>      patches;
    std::vector<prefill_dyn_patch>     dyn_patches;
    if (cached_io) {
        in          = cached_io->in;
        out         = cached_io->out;
        patches     = cached_io->patches;
        dyn_patches = cached_io->dyn_patches;
    } else {
        in.reserve(k.desc->in.size());
        for (const io_desc & d : k.desc->in) {
            const size_t patch_index = patches.size();
            if (d.name == "res_in") {
                in.push_back(checked(rt.res[v.res_in], "residual", p.residual_bytes, poff, d.bytes,
                                     role.c_str(), d.name.c_str()));
                patches.push_back({ false, in.size() - 1, &rt.res[v.res_in], page_res, d.bytes });
            } else if (d.name == "res_mid" && v.moe) {
                in.push_back(checked(rt.scratch.at("res_mid"), "res_mid", rt.scratch_b.at("res_mid"), page_off,
                                     d.bytes, role.c_str(), d.name.c_str()));
                patches.push_back({ false, in.size() - 1, &rt.scratch.at("res_mid"), page_res, d.bytes });
            } else if (d.name == "mixed_ffn") {
                const size_t off = v.page >= 0 ? (size_t) v.page * page_ffn : 0;
                in.push_back(checked(rt.scratch.at("mixed_ffn"), "mixed_ffn", rt.scratch_b.at("mixed_ffn"),
                                     off, d.bytes, role.c_str(), d.name.c_str()));
                patches.push_back({ false, in.size() - 1, &rt.scratch.at("mixed_ffn"), page_ffn, d.bytes });
            } else if (d.name == "injection_ffn") {
                const size_t off = v.page >= 0 ? (size_t) v.page * page_inj : 0;
                in.push_back(checked(rt.scratch.at("injection_ffn"), "injection_ffn",
                                     rt.scratch_b.at("injection_ffn"), off, d.bytes,
                                     role.c_str(), d.name.c_str()));
                patches.push_back({ false, in.size() - 1, &rt.scratch.at("injection_ffn"), page_inj, d.bytes });
            } else if (d.name == "moe_out" && v.page >= 0) {
                // moe_out is the per-page normalized-input staging for the 256-row
                // per-page probe; a full group MoE keeps the legacy offset 0.
                const size_t off = (size_t) v.page * page_ffn;
                in.push_back(checked(rt.scratch.at("moe_out"), "moe_out", rt.scratch_b.at("moe_out"),
                                     off, d.bytes, role.c_str(), d.name.c_str()));
                patches.push_back({ false, in.size() - 1, &rt.scratch.at("moe_out"), page_ffn, d.bytes });
            } else if (state_names.count(d.name)) {
                in.push_back(axera_io(states.at(d.name), d.bytes));
            } else if (layer_meta && (d.name == "layer_index" || d.name == "gdn_index" ||
                                      d.name == "qsa_index") && layer_meta->count(d.name)) {
                in.push_back(axera_io(layer_meta->at(d.name), d.bytes));
            } else if (dynamic_names.count(d.name)) {
                in.push_back(axera_io(dyn.at(d.name), d.bytes));
                dyn_patches.push_back({ false, in.size() - 1, d.name, d.bytes });
            } else if (rt.scratch.count(d.name == "mixed" ? "head_mixed" : d.name)) {
                in.push_back(axera_io(rt.scratch.at(d.name == "mixed" ? "head_mixed" : d.name), d.bytes));
            } else {
                in.push_back(axera_io(weights.at(d.name), d.bytes));
            }
            GGML_ASSERT(patches.size() == (d.name == "res_in" || (d.name == "res_mid" && v.moe) ||
                                           d.name == "mixed_ffn" || d.name == "injection_ffn" ||
                                           (d.name == "moe_out" && v.page >= 0)) ? patch_index + 1 : patch_index);
        }

        out.reserve(k.desc->out.size());
        for (const io_desc & d : k.desc->out) {
            if (d.name == "res_mid") {
                out.push_back(checked(rt.scratch.at("res_mid"), "res_mid", rt.scratch_b.at("res_mid"), poff,
                                      d.bytes, role.c_str(), d.name.c_str()));
                patches.push_back({ true, out.size() - 1, &rt.scratch.at("res_mid"), page_res, d.bytes });
            } else if (d.name == "res_out") {
                out.push_back(checked(rt.res[v.res_out], "residual", p.residual_bytes, poff, d.bytes,
                                      role.c_str(), d.name.c_str()));
                patches.push_back({ true, out.size() - 1, &rt.res[v.res_out], page_res, d.bytes });
            } else if (d.name == "logits") {
                out.push_back(axera_io(rt.logits, d.bytes));
            } else {
                GGML_ABORT("axera qwen4exp: layer-first kernel %s has unexpected output %s\n", role.c_str(), d.name.c_str());
            }
        }
        if (batch && io_cache_enabled) {
            prefill_io_set entry;
            entry.in      = in;
            entry.out     = out;
            entry.patches = patches;
            entry.dyn_patches = dyn_patches;
            prefill_io_cache.emplace(io_key, std::move(entry));
        }
    }
    if (v.page >= 0) {
        for (const prefill_io_patch & patch : patches) {
            const size_t off = (size_t) v.page * patch.unit_off;
            AX_ENGINE_IO_BUFFER_T & b = patch.out ? out[patch.index] : in[patch.index];
            b = axera_io(patch.buf->get(), (uint8_t *) (*patch.buf)->vir + off, patch.bytes);
        }
    }
    for (const prefill_dyn_patch & patch : dyn_patches) {
        AX_ENGINE_IO_BUFFER_T & b = patch.out ? out[patch.index] : in[patch.index];
        b = axera_io(dyn.at(patch.name), patch.bytes);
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
        if (k.find_input("mixed_attn") >= 0)     zero_aux("mixed_attn", 0, page_ffn);
        if (k.find_input("injection_attn") >= 0) zero_aux("injection_attn", 0, page_inj);
        if (k.find_input("mixed_ffn") >= 0)      zero_aux("mixed_ffn", (size_t) v.page * page_ffn, page_ffn);
        if (k.find_input("injection_ffn") >= 0)  zero_aux("injection_ffn", (size_t) v.page * page_inj, page_inj);
    }

    if (v.moe && valid_rows >= 0 && !batch) {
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
    double kernel_ms = 0.0;
    if (batch) {
        batch->add(k, in, out, prof.c_str());
    } else {
        const auto kernel_t0 = std::chrono::steady_clock::now();
        k.run(in, out, prof.c_str());
        kernel_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - kernel_t0).count();
    }
    timer.stop();
    const std::string post_what = prof + " host_post";
    axera_timer post_timer(post_what.c_str());
    // Layer-first activations stay on the NPU: res_out is the next layer's
    // res_in, and res_mid is the trailing MoE's input.  Logits are invalidated
    // by publish_many() for exactly the rows the caller requested, not for the
    // whole 242 MiB page.
    post_timer.stop();

    if (!batch) {
        nondet_capture_step(p, rt, v, pages, valid_rows);
    }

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
                                   ggml_tensor * logits, const int32_t * tokens) {
    if (T <= 4) {
        std::fprintf(stderr, "qwen4exp small prefill: c0=%lld T=%d warmup=%d\n",
                     (long long) c0, T, (int) warmup_active());
    }
    if (c0 % PAGE != 0 && T > PAGE - c0 % PAGE) {
        GGML_ABORT("axera qwen4exp: unaligned layered prefill at cell %lld spans %d rows past its page\n",
                   (long long) c0, T);
    }
    const char * prefill_prof_env = std::getenv("GGML_AXERA_Q4E_PROF_CALL");
    const bool prof_call = prefill_prof_env && *prefill_prof_env && std::atoi(prefill_prof_env) != 0;
    const char * group_log_env = std::getenv("GGML_AXERA_Q4E_GROUP_LOG");
    const bool group_log = group_log_env && *group_log_env && std::atoi(group_log_env) != 0;
    if (group_log) {
        std::fprintf(stderr, "qwen4exp prefill enter: c0=%lld T=%d layer_first=%d prof=%d\n",
                     (long long) c0, T, (int) layered_plan.layer_first, (int) prof_call);
    }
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
            double first_submit_ms = -1.0;
            double tail_ms = 0.0;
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
            axera_timer seed_timer("qwen4exp host_seed_residual");
            if (xb_direct_lazy) {
                GGML_ASSERT(tokens);
            } else if (!xb_direct_f32) {
                GGML_ASSERT((size_t) chunk_src * branches * hidden + n <= xb.size());
                const ggml_bf16_t * src = xb.data() + (size_t) chunk_src * branches * hidden;
                const size_t seed_row = (size_t) branches * hidden;
                axera_host_pool().run((int64_t) (n / seed_row), [&](int64_t r) {
                    const ggml_bf16_t * s = src + (size_t) r * seed_row;
                    float * d = seed + (size_t) r * seed_row;
                    ggml_bf16_to_fp32_row(s, d, (int64_t) seed_row);
                });
                flush_range(layered_rt.res[0], seed, n * sizeof(float));
            } else {
                GGML_ASSERT((size_t) chunk_src * branches * hidden + n <=
                            layered_rt.res[0]->size / sizeof(float));
            }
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

            // Page-first traversal keeps using page p for all 48 layers before
            // moving to p+1.  Fill each page's dynamic tensors when its first
            // kernel is about to be queued, so pages 1..N-1 are prepared while
            // the NPU is already running page 0.
            std::vector<uint8_t> page_ready((size_t) chunk, 0);
            std::vector<uint8_t> seed_ready((size_t) chunk, 0);
            // Page 0 gates the first submit; the remaining seed pages are
            // gathered on a worker and released one page at a time.  A page's
            // first mixer launch waits only for that page, so the 30 MB f32
            // expansion overlaps the previous page's NPU work.
            std::mutex              seed_bg_mu;
            std::condition_variable seed_bg_cv;
            int                     seed_bg_done = 0;  // pages [0, done) are staged
            std::future<void>       seed_bg;
            auto gather_seed_page = [&](int page) {
                const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                const int64_t page_row = ((int64_t) run.first_page + page) * PREFILL_ROWS;
                const size_t row_elems = (size_t) branches * hidden;
                float * dst = seed + (size_t) page_row * row_elems;
                axera_timer gather_timer("qwen4exp host_gather_token_rows_f32");
                gather_token_rows_f32(tokens + page_row, valid_page, dst);
                flush_range(layered_rt.res[0], dst, (size_t) valid_page * row_elems * sizeof(float));
            };
            auto ensure_page_seed = [&](int page) {
                if (!xb_direct_lazy || page < 0 || page >= chunk || seed_ready[(size_t) page]) {
                    return;
                }
                if (page == 0) {
                    gather_seed_page(0);
                    {
                        std::lock_guard<std::mutex> lk(seed_bg_mu);
                        seed_bg_done = 1;
                    }
                    seed_bg_cv.notify_all();
                    if (chunk > 1) {
                        seed_bg = std::async(std::launch::async, [&] {
                            for (int p = 1; p < chunk; ++p) {
                                gather_seed_page(p);
                                {
                                    std::lock_guard<std::mutex> lk(seed_bg_mu);
                                    seed_bg_done = p + 1;
                                }
                                seed_bg_cv.notify_all();
                            }
                        });
                    }
                } else {
                    std::unique_lock<std::mutex> lk(seed_bg_mu);
                    seed_bg_cv.wait(lk, [&] { return seed_bg_done > page; });
                }
                seed_ready[(size_t) page] = 1;
            };
            auto ensure_page_dynamic = [&](int page) {
                if (page < 0 || page >= chunk || page_ready[(size_t) page]) {
                    return;
                }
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
                page_ready[(size_t) page] = 1;
            };

            auto stage_deferred_ple = [&](int page) {
                if (!ngram_deferred) {
                    return;
                }
                axera_timer stage_timer("qwen4exp host_stage_ple");
                start_deferred_ngram();
                if (ngram_direct_pages) {
                    if (page >= 0 && page < (int) ngram_page_done.size()) {
                        wait_ngram_page(page);
                    }
                    return;
                }
                if (ngram_future.valid()) {
                    ngram_future.get();
                }
                ngram_deferred = false;
                const size_t ple_row = (size_t) hidden * sizeof(ggml_bf16_t);
                const size_t page_bytes = (size_t) PREFILL_ROWS * ple_row;
                for (int page = 0; page < chunk; ++page) {
                    const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                    const int64_t page_src = chunk_src + (int64_t) page * PREFILL_ROWS;
                    auto & dc = dyn_pre_pages[(size_t) page];
                    auto it = dc.find("ple_embd");
                    if (it == dc.end() || it->second->size < page_bytes) {
                        GGML_ABORT("axera qwen4exp: PLE page %d has no %zu-byte ple_embd staging\n",
                                   page, page_bytes);
                    }
                    uint8_t * dst = (uint8_t *) it->second->vir;
                    const size_t valid_bytes = (size_t) valid_page * ple_row;
                    memcpy(dst, pleb.data() + (size_t) page_src * hidden, valid_bytes);
                    if (valid_bytes < page_bytes) {
                        memset(dst + valid_bytes, 0, page_bytes - valid_bytes);
                    }
                    flush_range(it->second, dst, page_bytes);
                }
            };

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
            const char * batch_env = std::getenv("GGML_AXERA_Q4E_PREFILL_BATCH");
            const bool batch_enabled = !batch_env || !*batch_env || std::atoi(batch_env) != 0;
            const char * fresh_all_env = std::getenv("GGML_AXERA_Q4E_MOE_FRESH_ALL");
            const bool batch_use = batch_enabled && !selfcheck_run && !selfcheck_env &&
                !nondet_capture && !nondet_replaying && !dump_group && !mixer_flush &&
                !moe_per_page && tier.role != "pre_moe_256" &&
                !(fresh_all_env && std::atoi(fresh_all_env) != 0);
            axera_npu_batch batch(batch_use);
            const int batch_max = [] {
                const char * e = std::getenv("GGML_AXERA_Q4E_PREFILL_BATCH_MAX");
                return e && *e ? std::max(1, std::atoi(e)) : 32;
            }();
            auto batch_wait_ms = [&]() -> double {
                if (batch.size() == 0) {
                    return 0.0;
                }
                axera_timer wait_timer("qwen4exp host_batch_wait");
                const auto t0 = std::chrono::steady_clock::now();
                batch.wait();
                return std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            };
            auto batch_account = [&](double ms) {
                prof_prefill_kernel_ms += ms;
                if (group_has_tail) {
                    prof_tail_kernel_ms += ms;
                } else {
                    prof_full_kernel_ms += ms;
                }
            };
            auto batch_maybe_flush = [&] {
                if (batch_use && batch.size() >= (size_t) batch_max) {
                    // Keep the newest half in flight so the NPU never drains
                    // while the host binds the next window.
                    const size_t keep = std::max<size_t>(1, (size_t) batch_max / 2);
                    const size_t drop = batch.size() > keep ? batch.size() - keep : 0;
                    if (drop > 0) {
                        const auto t0 = std::chrono::steady_clock::now();
                        axera_timer wait_timer("qwen4exp host_batch_wait");
                        batch.wait_prefix(drop);
                        batch_account(std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count());
                    }
                }
            };
            auto layer_meta = [&](int layer) -> const std::map<std::string, axera_cmm> * {
                if (!batch_use || layer < 0 || (size_t) layer >= dyn_pre_layer_meta.size()) {
                    return nullptr;
                }
                return &dyn_pre_layer_meta[(size_t) layer];
            };
            if (batch_use) {
                auto it = dyn_pre.find("valid_tokens");
                if (it != dyn_pre.end() && it->second->size >= sizeof(int32_t)) {
                    const int32_t rows = run.rows;
                    memcpy(it->second->vir, &rows, sizeof(rows));
                    flush_range(it->second, it->second->vir, sizeof(rows));
                }
            }
            const bool df2_capture_taps = df2.active && df2.ready && !warmup_active();
            std::vector<int> df2_tap_slot((size_t) chunk, -1);
            std::vector<std::array<std::vector<uint16_t>, 5>> df2_run_taps;
            if (df2_capture_taps) {
                const int64_t win_lo = c0 + T + df2.prefill_rem_after - qwen4exp_dflash2::DF2_KV_SLOTS;
                for (int page = 0; page < chunk; ++page) {
                    const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                    const int64_t page_end = chunk_c0 + (int64_t) page * PREFILL_ROWS + valid_page;
                    if (page_end > win_lo) {
                        df2_tap_slot[(size_t) page] = (int) df2_run_taps.size();
                        df2_run_taps.emplace_back();
                    }
                }
            }
            // Multi-page pre_gdn_4096 & pre_qsa_dense_2048 fast paths (Wave 1B+)
            const bool opt_safe = !dump_group && !selfcheck_run && !selfcheck_env &&
                !nondet_capture && !nondet_replaying && !mixer_flush && !moe_per_page;
            const bool use_gdn_4k = pre_gdn_4k.ready && opt_safe && run.rows <= pre_gdn_4k.max_rows;
            const bool use_qsa_2k = pre_qsa_2k.ready && opt_safe &&
                chunk_c0 < pre_qsa_2k.max_rows && (chunk_c0 % PREFILL_ROWS == 0);
            const int qsa_2k_pages = use_qsa_2k
                ? std::min(chunk, (pre_qsa_2k.max_rows - (int) chunk_c0) / PREFILL_ROWS) : 0;
            const int qsa_2k_rows = use_qsa_2k
                ? std::min(run.rows, pre_qsa_2k.max_rows - (int) chunk_c0) : 0;
            if (use_gdn_4k) {
                const int32_t vtok = run.rows;
                const float sa = qwen4exp_state::state_active(chunk_c0);
                std::memcpy(pre_gdn_4k.dyn_valid->vir, &vtok, sizeof(vtok));
                flush_range(pre_gdn_4k.dyn_valid, pre_gdn_4k.dyn_valid->vir, sizeof(vtok));
                std::memcpy(pre_gdn_4k.dyn_sa->vir, &sa, sizeof(sa));
                flush_range(pre_gdn_4k.dyn_sa, pre_gdn_4k.dyn_sa->vir, sizeof(sa));
            }
            if (use_qsa_2k) {
                const int32_t pref = (int32_t) chunk_c0;
                const int32_t vtok = (int32_t) qsa_2k_rows;
                std::memcpy(pre_qsa_2k.dyn_prefix->vir, &pref, sizeof(pref));
                flush_range(pre_qsa_2k.dyn_prefix, pre_qsa_2k.dyn_prefix->vir, sizeof(pref));
                std::memcpy(pre_qsa_2k.dyn_valid->vir, &vtok, sizeof(vtok));
                flush_range(pre_qsa_2k.dyn_valid, pre_qsa_2k.dyn_valid->vir, sizeof(vtok));
                // Fill contiguous q_cos/q_sin [2048, rotary] BF16 + index_cos/index_sin [512, rotary] BF16
                const int max_r = pre_qsa_2k.max_rows;
                const int max_b = max_r / index_compress;
                const int32_t * grp_pos = positions + (size_t) run.first_page * PREFILL_ROWS;
                const int32_t * grp_p4  = mrope ? pos4 + (size_t) run.first_page * PREFILL_ROWS * 4 : nullptr;
                auto put_bf16 = [&](const axera_cmm & dst, int row, const float * src) {
                    ggml_bf16_t * d = (ggml_bf16_t *) dst->vir + (size_t) row * (size_t) rotary;
                    for (int j = 0; j < rotary; ++j) {
                        d[j] = ggml_fp32_to_bf16(src[j]);
                    }
                };
                if (!mrope) {
                    const int64_t last_p = grp_pos[qsa_2k_rows - 1];
                    for (int r = 0; r < max_r; ++r) {
                        const int64_t a = r < qsa_2k_rows ? grp_pos[r] : last_p;
                        put_bf16(pre_qsa_2k.dyn_q_cos, r, rope_cos + (size_t) a * rotary);
                        put_bf16(pre_qsa_2k.dyn_q_sin, r, rope_sin + (size_t) a * rotary);
                    }
                    for (int b = 0; b < max_b; ++b) {
                        const int64_t a = std::min<int64_t>((int64_t) b * index_compress, context - 1);
                        put_bf16(pre_qsa_2k.dyn_idx_cos, b, rope_cos + (size_t) a * rotary);
                        put_bf16(pre_qsa_2k.dyn_idx_sin, b, rope_sin + (size_t) a * rotary);
                    }
                } else {
                    std::vector<float> cd((size_t) rotary), sd((size_t) rotary);
                    for (int r = 0; r < max_r; ++r) {
                        const int rr = r < qsa_2k_rows ? r : (qsa_2k_rows - 1);
                        for (int j = 0; j < rotary; ++j) {
                            const int64_t a = grp_p4[(size_t) rr * 4 + (size_t) (j % 3)];
                            cd[(size_t) j] = rope_cos[(size_t) a * rotary + j];
                            sd[(size_t) j] = rope_sin[(size_t) a * rotary + j];
                        }
                        put_bf16(pre_qsa_2k.dyn_q_cos, r, cd.data());
                        put_bf16(pre_qsa_2k.dyn_q_sin, r, sd.data());
                    }
                    for (int b = 0; b < max_b; ++b) {
                        const int64_t a = std::min<int64_t>((int64_t) b * index_compress, context - 1);
                        for (int j = 0; j < rotary; ++j) {
                            const int64_t pa = pos_at(a, j % 3, grp_p4, chunk_c0, qsa_2k_rows);
                            cd[(size_t) j] = rope_cos[(size_t) pa * rotary + j];
                            sd[(size_t) j] = rope_sin[(size_t) pa * rotary + j];
                        }
                        put_bf16(pre_qsa_2k.dyn_idx_cos, b, cd.data());
                        put_bf16(pre_qsa_2k.dyn_idx_sin, b, sd.data());
                    }
                }
                flush_range(pre_qsa_2k.dyn_q_cos,   pre_qsa_2k.dyn_q_cos->vir,   pre_qsa_2k.dyn_q_cos->size);
                flush_range(pre_qsa_2k.dyn_q_sin,   pre_qsa_2k.dyn_q_sin->vir,   pre_qsa_2k.dyn_q_sin->size);
                flush_range(pre_qsa_2k.dyn_idx_cos, pre_qsa_2k.dyn_idx_cos->vir, pre_qsa_2k.dyn_idx_cos->size);
                flush_range(pre_qsa_2k.dyn_idx_sin, pre_qsa_2k.dyn_idx_sin->vir, pre_qsa_2k.dyn_idx_sin->size);
            }
            auto bind_and_run_opt = [&](const kernel & k, const char * tag, int layer, int res_in_idx,
                                        bool is_gdn4k) -> double {
                const auto & lmeta = dyn_pre_layer_meta.at((size_t) layer);
                std::vector<AX_ENGINE_IO_BUFFER_T> in_b(k.info->nInputSize);
                for (AX_U32 i = 0; i < k.info->nInputSize; ++i) {
                    const std::string nm = k.info->pInputs[i].pName;
                    const uint64_t sz    = k.info->pInputs[i].nSize;
                    if (nm == "res_in") {
                        in_b[i] = axera_io(layered_rt.res[res_in_idx], sz);
                    } else if (nm == "mixed_attn" && is_gdn4k) {
                        in_b[i] = axera_io(pre_gdn_4k.mixed_attn_grp, sz);
                    } else if (nm == "valid_tokens") {
                        in_b[i] = axera_io(is_gdn4k ? pre_gdn_4k.dyn_valid : pre_qsa_2k.dyn_valid, sz);
                    } else if (nm == "state_active" && is_gdn4k) {
                        in_b[i] = axera_io(pre_gdn_4k.dyn_sa, sz);
                    } else if (nm == "prefix" && !is_gdn4k) {
                        in_b[i] = axera_io(pre_qsa_2k.dyn_prefix, sz);
                    } else if (nm == "q_cos" && !is_gdn4k) {
                        in_b[i] = axera_io(pre_qsa_2k.dyn_q_cos, sz);
                    } else if (nm == "q_sin" && !is_gdn4k) {
                        in_b[i] = axera_io(pre_qsa_2k.dyn_q_sin, sz);
                    } else if (nm == "index_cos" && !is_gdn4k) {
                        in_b[i] = axera_io(pre_qsa_2k.dyn_idx_cos, sz);
                    } else if (nm == "index_sin" && !is_gdn4k) {
                        in_b[i] = axera_io(pre_qsa_2k.dyn_idx_sin, sz);
                    } else if (nm == "pages") {
                        in_b[i] = axera_io(shared_pages_cmm, sz);
                    } else if (lmeta.count(nm)) {
                        in_b[i] = axera_io(lmeta.at(nm), sz);
                    } else if (state_pre.count(nm)) {
                        uint64_t ssz = sz;
                        const kernel & refk = man.get(is_gdn4k ? "pre_gdn" : "pre_qsa");
                        const int ridx = refk.find_input(nm.c_str());
                        if (ridx >= 0) {
                            ssz = refk.desc->in[(size_t) ridx].bytes;
                        }
                        in_b[i] = axera_io(state_pre.at(nm), ssz);
                    } else if (weights.count(nm)) {
                        in_b[i] = axera_io(weights.at(nm), weight_bytes.at(nm));
                    } else {
                        GGML_ABORT("axera qwen4exp: %s unbound input %s (%llu B)\n",
                                   tag, nm.c_str(), (unsigned long long) sz);
                    }
                }
                std::vector<AX_ENGINE_IO_BUFFER_T> out_b(k.info->nOutputSize);
                for (AX_U32 i = 0; i < k.info->nOutputSize; ++i) {
                    const std::string nm = k.info->pOutputs[i].pName;
                    const uint64_t sz    = k.info->pOutputs[i].nSize;
                    if (nm == "res_mid") {
                        out_b[i] = axera_io(layered_rt.scratch.at("res_mid"), sz);
                    } else {
                        GGML_ABORT("axera qwen4exp: %s unexpected output %s\n", tag, nm.c_str());
                    }
                }
                axera_timer t(tag);
                double ms = 0.0;
                if (batch_use) {
                    batch.add(k, in_b, out_b, tag);
                } else {
                    const auto kt0 = std::chrono::steady_clock::now();
                    k.run(in_b, out_b, tag);
                    ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - kt0).count();
                }
                return ms;
            };
            for (const qwen4exp_layers::group_visit & v : path) {
                if (!v.moe && v.step->kernel == qwen4exp_layers::kind::gdn && use_gdn_4k) {
                    if (v.page > 0) {
                        continue;
                    }
                    for (int p = 0; p < chunk; ++p) {
                        ensure_page_seed(p);
                    }
                    const qwen4exp_layers::call & c = *v.step;
                    const double ms = bind_and_run_opt(*pre_gdn_4k.k, "qwen4exp pre_gdn_4096",
                                                       c.layer, v.res_in, /*is_gdn4k*/ true);
                    if (batch_use && first_submit_ms < 0) {
                        first_submit_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - prof_compute_t0).count();
                        start_deferred_ngram();
                    }
                    batch_maybe_flush();
                    if (!df2_run_taps.empty() && c.layer >= 20 && c.layer <= 36 && ((c.layer - 20) % 4 == 0)) {
                        if (batch_use) {
                            batch_account(batch_wait_ms());
                        }
                        const int tap_k = (c.layer - 20) / 4;
                        const size_t page_ffn_b = (size_t) PREFILL_ROWS * (size_t) hidden * sizeof(uint16_t);
                        for (int page = 0; page < chunk; ++page) {
                            const int tap_slot = df2_tap_slot[(size_t) page];
                            if (tap_slot < 0) continue;
                            const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                            const size_t valid_bytes = (size_t) valid_page * (size_t) hidden * sizeof(uint16_t);
                            uint8_t * psrc = (uint8_t *) pre_gdn_4k.mixed_attn_grp->vir + (size_t) page * page_ffn_b;
                            invalidate_range(pre_gdn_4k.mixed_attn_grp, psrc, valid_bytes);
                            auto & dst = df2_run_taps[(size_t) tap_slot][(size_t) tap_k];
                            dst.assign((size_t) PREFILL_ROWS * (size_t) hidden, (uint16_t) 0);
                            std::memcpy(dst.data(), psrc, valid_bytes);
                        }
                    }
                    if (!batch_use) {
                        prof_prefill_kernel_ms += ms;
                        if (group_has_tail) prof_tail_kernel_ms += ms;
                        else prof_full_kernel_ms += ms;
                    }
                    continue;
                }
                if (!v.moe && v.step->kernel == qwen4exp_layers::kind::qsa && use_qsa_2k && v.page < qsa_2k_pages) {
                    if (v.page > 0) {
                        continue;
                    }
                    for (int p = 0; p < qsa_2k_pages; ++p) {
                        ensure_page_seed(p);
                    }
                    const qwen4exp_layers::call & c = *v.step;
                    const double ms = bind_and_run_opt(*pre_qsa_2k.k, "qwen4exp pre_qsa_dense_2048",
                                                       c.layer, v.res_in, /*is_gdn4k*/ false);
                    if (batch_use && first_submit_ms < 0) {
                        first_submit_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - prof_compute_t0).count();
                        start_deferred_ngram();
                    }
                    batch_maybe_flush();
                    if (!batch_use) {
                        prof_prefill_kernel_ms += ms;
                        if (group_has_tail) prof_tail_kernel_ms += ms;
                        else prof_full_kernel_ms += ms;
                    }
                    continue;
                }
                ensure_page_seed(v.page);
                ensure_page_dynamic(v.page);
                if (!v.moe && v.step->kernel == qwen4exp_layers::kind::ple) {
                    stage_deferred_ple(v.page);
                }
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
                                                    run.rows, run.tier, nullptr,
                                                    batch_use ? &batch : nullptr,
                                                    layer_meta(v.layer));
                        if (batch_use && first_submit_ms < 0) {
                            first_submit_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - prof_compute_t0).count();
                            start_deferred_ngram();
                        }
                        batch_maybe_flush();
                    }
                    if (selfcheck_run && v.layer >= 0) {
                        read_cmm_rows(layered_rt.res[v.res_out], 0, (size_t) run.valid_last,
                                      (size_t) branches * hidden,
                                      selfcheck_pre.out[(size_t) v.layer]);
                    }
                    if (!batch_use) {
                        prof_prefill_kernel_ms += ms;
                        if (group_has_tail) {
                            prof_tail_kernel_ms += ms;
                        } else {
                            prof_full_kernel_ms += ms;
                        }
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
                if (c.layer >= 0 && !batch_use) {
                    set_map_i32(pd, "layer_index", c.layer);
                }
                if (c.kernel == qwen4exp_layers::kind::gdn && !batch_use) {
                    set_map_i32(pd, "gdn_index", c.index);
                } else if (c.kernel == qwen4exp_layers::kind::qsa && !batch_use) {
                    set_map_i32(pd, "qsa_index", c.index);
                }
                const double ms = run_layered_group_step(layered_plan, layered_rt, v, chunk,
                                                         -1, -1, nullptr,
                                                         batch_use ? &batch : nullptr,
                                                         layer_meta(c.layer));
                if (batch_use && first_submit_ms < 0) {
                    first_submit_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - prof_compute_t0).count();
                    start_deferred_ngram();
                }
                batch_maybe_flush();
                if (!df2_run_taps.empty() && c.kernel == qwen4exp_layers::kind::gdn &&
                    c.layer >= 20 && c.layer <= 36 && ((c.layer - 20) % 4 == 0)) {
                    const int tap_slot = df2_tap_slot[(size_t) v.page];
                    if (tap_slot >= 0) {
                        if (batch_use) {
                            batch_account(batch_wait_ms());
                        }
                        const int tap_k = (c.layer - 20) / 4;
                        const int valid_page = v.page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                        const axera_cmm & ma = layered_rt.scratch.at("mixed_attn");
                        const size_t valid_bytes = (size_t) valid_page * (size_t) hidden * sizeof(uint16_t);
                        invalidate_range(ma, ma->vir, valid_bytes);
                        auto & dst = df2_run_taps[(size_t) tap_slot][(size_t) tap_k];
                        dst.assign((size_t) PREFILL_ROWS * (size_t) hidden, (uint16_t) 0);
                        std::memcpy(dst.data(), ma->vir, valid_bytes);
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
                if (!batch_use) {
                    prof_prefill_kernel_ms += ms;
                }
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
                if (!batch_use) {
                    const bool tail_page = v.page == chunk - 1 && group_has_tail;
                    if (tail_page) {
                        prof_tail_kernel_ms += ms;
                    } else {
                        prof_full_kernel_ms += ms;
                    }
                }
            }

            // The manifest's head_pages value is a minimum schedule, not a
            // caller contract.  A perplexity run asks for logits from every
            // half-window row, including pages before the last one.  Run the
            // 256-row head on exactly the pages that contain requested rows
            // and publish each page before the shared logits buffer is reused.
            const std::vector<int> head_pages = qwen4exp_layers::logit_pages(
                layered_plan, chunk, chunk_out, run.rows);
            auto publish_head = [&](int page) {
                if (!chunk_out || !logits) {
                    return;
                }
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
                axera_timer pub_timer("qwen4exp host_publish_logits");
                publish_many(layered_rt.logits, src_rows.data(), graph_rows.data(),
                             (int) src_rows.size(), logits,
                             chunk_c0 + (int64_t) page * PREFILL_ROWS);
            };
            auto export_nextn = [&] {
                if (active_h_nextn && head_res_in >= 0) {
                    for (int page = 0; page < chunk; ++page) {
                        const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                        const size_t src_row_off = (size_t) page * (size_t) PREFILL_ROWS;
                        const int64_t dst_row0 = chunk_src + (int64_t) page * PREFILL_ROWS;
                        export_h_nextn_rows(layered_rt.res[head_res_in], src_row_off, dst_row0, valid_page);
                    }
                }
            };
            // Fast single-logit head path: when only one token needs logits in this group,
            // run the 1-row dec_head kernel (~2.7 ms, 993 KB) directly on its zero-copy
            // residual slice instead of the 256-row prefill head (~6.0 ms, 254 MB).
            const bool dec_head_prefill_on = [] {
                const char * e = std::getenv("GGML_AXERA_Q4E_PREFILL_DEC_HEAD");
                return !e || !*e || std::atoi(e) != 0;
            }();
            int single_head_page = -1;
            int single_head_row = -1;
            int single_head_graph_row = -1;
            if (dec_head_prefill_on && head_pages.size() == 1 && head_res_in >= 0 &&
                layered_dec && (nvfp4_head.ready || (man.has("dec_head") && layered_dec_rt.scratch.count("head_mixed"))) &&
                layered_dec_rt.logits && chunk_out && logits &&
                !dump_group && !nondet_capture) {
                const int page = head_pages.front();
                const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                int count = 0;
                for (int r = 0; r < valid_page; ++r) {
                    const int row = page * PREFILL_ROWS + r;
                    if (chunk_out[row] >= 0) {
                        single_head_row = r;
                        single_head_graph_row = chunk_out[row];
                        ++count;
                    }
                }
                if (count == 1) {
                    single_head_page = page;
                } else {
                    single_head_row = -1;
                    single_head_graph_row = -1;
                }
            }
            auto run_single_dec_head = [&](axera_npu_batch * b) -> double {
                const size_t row_bytes = (size_t) branches * (size_t) hidden * sizeof(float);
                const size_t row_off = ((size_t) single_head_page * PREFILL_ROWS + (size_t) single_head_row) * row_bytes;
                const axera_cmm & res_buf = layered_rt.res[head_res_in];
                if (nvfp4_head.ready && nvfp4_head.res_in_slot >= 0) {
                    std::vector<AX_ENGINE_IO_BUFFER_T> in_b = nvfp4_head.dec_in;
                    in_b[(size_t) nvfp4_head.res_in_slot] = axera_io(res_buf.get(), (uint8_t *) res_buf->vir + row_off,
                                                                     nvfp4_head.res_in_bytes);
                    std::vector<AX_ENGINE_IO_BUFFER_T> out_b = nvfp4_head.dec_out;
                    axera_timer dt("qwen4exp prefill_dec_head_nvfp4");
                    if (b) {
                        b->add(*nvfp4_head.k, in_b, out_b, "qwen4exp prefill_dec_head_nvfp4");
                        return 0.0;
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    nvfp4_head.k->run(in_b, out_b, "qwen4exp prefill_dec_head_nvfp4");
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                }
                const kernel & dk = man.get("dec_head");
                std::vector<AX_ENGINE_IO_BUFFER_T> in_b;
                in_b.reserve(dk.desc->in.size());
                for (const io_desc & d : dk.desc->in) {
                    if (d.name == "res_in") {
                        in_b.push_back(axera_io(res_buf.get(), (uint8_t *) res_buf->vir + row_off, d.bytes));
                    } else if (d.name == "mixed") {
                        in_b.push_back(axera_io(layered_dec_rt.scratch.at("head_mixed"), d.bytes));
                    } else {
                        in_b.push_back(axera_io(weights.at(d.name), d.bytes));
                    }
                }
                std::vector<AX_ENGINE_IO_BUFFER_T> out_b;
                out_b.reserve(dk.desc->out.size());
                for (const io_desc & d : dk.desc->out) {
                    if (d.name == "logits") {
                        out_b.push_back(axera_io(layered_dec_rt.logits, d.bytes));
                    } else {
                        GGML_ABORT("axera qwen4exp: prefill dec_head unexpected output %s\n", d.name.c_str());
                    }
                }
                axera_timer dt("qwen4exp prefill_dec_head");
                if (b) {
                    b->add(dk, in_b, out_b, "qwen4exp prefill_dec_head");
                    return 0.0;
                }
                const auto t0 = std::chrono::steady_clock::now();
                dk.run(in_b, out_b, "qwen4exp prefill_dec_head");
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            };

            if (batch_use) {
                if (!head_pages.empty()) {
                    if (!head_call || head_res_in < 0) {
                        GGML_ABORT("axera qwen4exp: layer-first path has no head call\n");
                    }
                    if (single_head_page >= 0) {
                        run_single_dec_head(&batch);
                        batch_maybe_flush();
                    } else if (head_pages.size() == 1) {
                        qwen4exp_layers::group_visit hv;
                        hv.step = head_call;
                        hv.page = head_pages.front();
                        hv.layer = -1;
                        hv.res_in = head_res_in;
                        hv.res_out = 0;
                        run_layered_group_step(layered_plan, layered_rt, hv, chunk, -1, -1,
                                               nullptr, &batch, nullptr);
                        batch_maybe_flush();
                    }
                }
                batch_account(batch_wait_ms());
                const auto tail_t0 = std::chrono::steady_clock::now();
                export_nextn();
                if (!head_pages.empty()) {
                    if (single_head_page >= 0) {
                        axera_timer pub_timer("qwen4exp host_publish_logits");
                        publish(layered_dec_rt.logits, 0, logits, single_head_graph_row,
                                chunk_c0 + (int64_t) single_head_page * PREFILL_ROWS + single_head_row);
                    } else if (head_pages.size() == 1) {
                        publish_head(head_pages.front());
                    } else {
                        for (int page : head_pages) {
                            qwen4exp_layers::group_visit hv;
                            hv.step = head_call;
                            hv.page = page;
                            hv.layer = -1;
                            hv.res_in = head_res_in;
                            hv.res_out = 0;
                            const double ms = run_layered_group_step(layered_plan, layered_rt, hv, chunk);
                            prof_prefill_kernel_ms += ms;
                            prof_full_kernel_ms += ms;
                            publish_head(page);
                        }
                    }
                }
                tail_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tail_t0).count();
            } else {
                export_nextn();
                if (!head_pages.empty()) {
                    if (!head_call || head_res_in < 0) {
                        GGML_ABORT("axera qwen4exp: layer-first path has no head call\n");
                    }
                    if (single_head_page >= 0) {
                        const double ms = run_single_dec_head(nullptr);
                        prof_prefill_kernel_ms += ms;
                        if (group_has_tail && single_head_page == chunk - 1) {
                            prof_tail_kernel_ms += ms;
                        } else {
                            prof_full_kernel_ms += ms;
                        }
                        axera_timer pub_timer("qwen4exp host_publish_logits");
                        publish(layered_dec_rt.logits, 0, logits, single_head_graph_row,
                                chunk_c0 + (int64_t) single_head_page * PREFILL_ROWS + single_head_row);
                    } else {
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
                            publish_head(page);
                        }
                    }
                }
            }
            if (!df2_run_taps.empty()) {
                for (int page = 0; page < chunk; ++page) {
                    const int tap_slot = df2_tap_slot[(size_t) page];
                    if (tap_slot < 0) {
                        continue;
                    }
                    const int valid_page = page == chunk - 1 ? run.valid_last : PREFILL_ROWS;
                    int32_t page_pos[PREFILL_ROWS];
                    uint8_t page_valid[PREFILL_ROWS];
                    std::memset(page_pos, 0, sizeof(page_pos));
                    std::memset(page_valid, 0, sizeof(page_valid));
                    for (int r = 0; r < valid_page; ++r) {
                        const size_t gr = (size_t) run.first_page * PREFILL_ROWS + (size_t) page * PREFILL_ROWS + (size_t) r;
                        if (mrope && pos4) {
                            const int32_t p0 = pos4[gr * 4 + 0];
                            const int32_t p1 = pos4[gr * 4 + 1];
                            const int32_t p2 = pos4[gr * 4 + 2];
                            const bool dup_prev = gr > 0 && p0 == pos4[(gr - 1) * 4 + 0];
                            const bool dup_next = gr + 1 < (size_t) T && p0 == pos4[(gr + 1) * 4 + 0];
                            page_pos[r] = p0;
                            page_valid[r] = (p1 == p0 && p2 == p0 && !dup_prev && !dup_next) ? 1 : 0;
                        } else {
                            page_pos[r] = positions[gr];
                            page_valid[r] = 1;
                        }
                    }
                    run_df2_tap_prefill_page(df2_run_taps[(size_t) tap_slot], page_pos, page_valid);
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
            if (first_submit_ms >= 0.0) {
                prof_pre_host_ms += first_submit_ms;
            }
            prof_post_host_ms += tail_ms;
            const double group_wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - group_t0).count();
            if (prof_call || group_log) {
                std::fprintf(stderr,
                             "qwen4exp group: first_page=%d pages=%d rows=%d valid_last=%d tier=%s "
                             "group_wall_ms=%.1f kernel_ms=%.1f kernel_out_ms=%.1f\n",
                             run.first_page, run.pages, run.rows, run.valid_last, tier.role.c_str(),
                             group_wall_ms, prof_prefill_kernel_ms - group_kernel_t0,
                             std::max(0.0, group_wall_ms - (prof_prefill_kernel_ms - group_kernel_t0)));
            }
            if (seed_bg.valid()) {
                seed_bg.get();
            }
            prof_prefill_wall_ms += group_wall_ms;
        }
        if (ngram_deferred) {
            start_deferred_ngram();
            ngram_deferred = false;
        }
        // Each PLE launch waits for its own page; the stream may still be
        // writing later pages, so join it before the staging buffers can be
        // reused by the next call.
        if (ngram_future.valid()) {
            ngram_future.get();
        }
        if (prof_call || group_log) {
            std::fprintf(stderr, "qwen4exp call done: c0=%lld T=%d wall_ms=%.1f prefill_kernel_ms=%.1f kernel_out_ms=%.1f\n",
                         (long long) c0, T,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prefill_t0).count(),
                         prof_prefill_kernel_ms, std::max(0.0, prof_prefill_wall_ms - prof_prefill_kernel_ms));
            std::fprintf(stderr, "qwen4exp call host: c0=%lld pre_submit_ms=%.1f post_drain_ms=%.1f\n",
                         (long long) c0, prof_pre_host_ms, prof_post_host_ms);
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
        ggml_bf16_to_fp32_row(s, d, (int64_t) seed_row);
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

void qwen4exp::run_layered_decode(int64_t c0, int src_row, bool skip_head) {
    axera_timer dyn_timer("qwen4exp host_dyn_decode");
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
    dyn_timer.stop();

    float * seed = (float *) layered_dec_rt.res[0]->vir;
    const size_t n = (size_t) layered_dec_plan.rows * branches * hidden;
    GGML_ASSERT((size_t) src_row * branches * hidden + n <= xb.size());
    const ggml_bf16_t * src = xb.data() + (size_t) src_row * branches * hidden;
    axera_timer seed_timer("qwen4exp host_seed_residual");
    const size_t seed_row = (size_t) branches * hidden;
    {
        axera_timer convert_timer("qwen4exp host_seed_convert");
        const int64_t seed_rows = (int64_t) (n / seed_row);
        auto convert_row = [&](int64_t r) {
            const ggml_bf16_t * s = src + (size_t) r * seed_row;
            float * d = seed + (size_t) r * seed_row;
            ggml_bf16_to_fp32_row(s, d, (int64_t) seed_row);
        };
        // A decode row is a single 32 KiB conversion.  Dispatching one task
        // through the host pool costs more than the conversion itself.
        if (seed_rows <= 4) {
            for (int64_t r = 0; r < seed_rows; ++r) {
                convert_row(r);
            }
        } else {
            axera_host_pool().run(seed_rows, convert_row);
        }
    }
    {
        axera_timer flush_timer("qwen4exp host_seed_flush");
        flush_range(layered_dec_rt.res[0], seed, n * sizeof(float));
    }
    seed_timer.stop();

    if (man.has("dec_loop40")) {
        if (dec_selfcheck) {
            run_layered_decode_selfcheck(c0);
        } else {
            run_layered_loop40(c0, skip_head);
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

void qwen4exp::init_dec_head_nvfp4(bool rebind_from_df2) {
    const char * env = std::getenv("GGML_AXERA_Q4E_DEC_HEAD_NVFP4");
    if (env && *env && std::atoi(env) == 0) {
        return;
    }
    if (!layered_dec || !layered_dec_rt.res[1] || !layered_dec_rt.logits) {
        return;
    }
    if (rebind_from_df2 && !nvfp4_head.k) {
        // Still allow late enable if dec_head_nvfp4.axmodel exists and df2 just loaded banks.
    }
    auto is_reg_file = [](const std::string & p) -> bool {
        struct stat st{};
        return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    };
    const std::string base_dir = (df2.discovered && !df2.dir.empty()) ? df2.dir : man.dir;
    std::string kpath;
    for (const std::string & cand : { man.dir + "/dec_head_nvfp4.axmodel",
                                      base_dir + "/dec_head_nvfp4.axmodel" }) {
        if (is_reg_file(cand)) {
            kpath = cand;
            break;
        }
    }
    if (kpath.empty()) {
        return;
    }

    auto align128 = [](size_t n) -> size_t {
        return (n + AXERA_ALIGNMENT - 1) & ~(AXERA_ALIGNMENT - 1);
    };

    const bool share_df2 = df2.ready &&
        df2.npu_banks.count("lm_head_w") &&
        df2.npu_banks.count("lm_head_s") &&
        df2.npu_banks.count("lm_head_s2");
    if (share_df2) {
        nvfp4_head.lm_w_b  = df2.npu_bank_bytes.at("lm_head_w");
        nvfp4_head.lm_s_b  = df2.npu_bank_bytes.at("lm_head_s");
        nvfp4_head.lm_s2_b = df2.npu_bank_bytes.at("lm_head_s2");
        nvfp4_head.lm_w    = axera_cmm_view(df2.npu_banks.at("lm_head_w").get(), 0, (size_t) nvfp4_head.lm_w_b);
        nvfp4_head.lm_s    = axera_cmm_view(df2.npu_banks.at("lm_head_s").get(), 0, (size_t) nvfp4_head.lm_s_b);
        nvfp4_head.lm_s2   = axera_cmm_view(df2.npu_banks.at("lm_head_s2").get(), 0, (size_t) nvfp4_head.lm_s2_b);
        nvfp4_head.own_bank_cmm.reset();
    } else if (!nvfp4_head.own_bank_cmm) {
        std::string jdir;
        for (const std::string & d : { base_dir, man.dir }) {
            if (is_reg_file(d + "/dflash2-banks.json") && is_reg_file(d + "/dflash2-npu-banks.bin")) {
                jdir = d;
                break;
            }
        }
        if (jdir.empty()) {
            // Standalone fallback: quantize NVFP4 lm_head directly from GGUF output.weight
            if (output_weight_ref.type == q4e_gguf::TTYPE_BF16 && (output_weight_ref.fd >= 0 || output_weight_ref.ptr)) {
                const int64_t K  = output_weight_ref.ne[0];
                const int64_t R  = output_weight_ref.ne[1];
                const size_t  qb = (size_t) R * (size_t) (K / 2);
                const size_t  sb = (size_t) R * (size_t) (K / 16);
                const size_t  s2 = sizeof(float);
                const size_t  off_q  = 0;
                const size_t  off_s  = align128(qb);
                const size_t  off_s2 = off_s + align128(sb);
                const size_t  total  = off_s2 + align128(s2);
                const int64_t t0     = ggml_time_us();
                axera_cmm     buf    = axera_cmm_alloc_raw(total);
                q4e_gguf::build_ops bops;
                bops.fadvise_dontneed = [](int fd, off_t off, off_t len) { axera_bg_fadvise_dontneed(fd, off, len); };
                bops.parallel_for     = [](int64_t n, const std::function<void(int64_t)> & fn) { axera_host_pool().run(n, fn); };
                try {
                    q4e_gguf::build_nvfp4_lm_head(output_weight_ref,
                                                  (uint8_t *) buf->vir + off_q,
                                                  (uint8_t *) buf->vir + off_s,
                                                  (float *) ((uint8_t *) buf->vir + off_s2), bops);
                } catch (const std::exception & e) {
                    GGML_LOG_WARN("axera qwen4exp: GGUF NVFP4 lm_head build failed: %s\n", e.what());
                    return;
                }
                flush_range(buf, buf->vir, total);
                nvfp4_head.own_bank_cmm = std::move(buf);
                nvfp4_head.lm_w_b       = qb;
                nvfp4_head.lm_s_b       = sb;
                nvfp4_head.lm_s2_b      = s2;
                nvfp4_head.lm_w         = axera_cmm_view(nvfp4_head.own_bank_cmm.get(), off_q, qb);
                nvfp4_head.lm_s         = axera_cmm_view(nvfp4_head.own_bank_cmm.get(), off_s, sb);
                nvfp4_head.lm_s2        = axera_cmm_view(nvfp4_head.own_bank_cmm.get(), off_s2, s2);
                GGML_LOG_INFO("axera qwen4exp: built standalone NVFP4 lm_head from GGUF (%.1f MiB) in %.2f s\n",
                              total / 1048576.0, (ggml_time_us() - t0) / 1e6);
                goto nvfp4_head_load_kernel;
            }
            return;
        }
        std::ifstream jf(jdir + "/dflash2-banks.json");
        if (!jf.good()) {
            return;
        }
        nlohmann::json j;
        try {
            jf >> j;
        } catch (...) {
            return;
        }
        if (!j.contains("npu_banks")) {
            return;
        }
        const auto & nb = j.at("npu_banks");
        if (!nb.contains("lm_head_w") || !nb.contains("lm_head_s") || !nb.contains("lm_head_s2")) {
            return;
        }
        struct slice_spec { uint64_t foff; uint64_t bytes; size_t mem_off; };
        slice_spec sp[3] = {
            { nb.at("lm_head_w").at("off").get<uint64_t>(),  nb.at("lm_head_w").at("bytes").get<uint64_t>(),  0 },
            { nb.at("lm_head_s").at("off").get<uint64_t>(),  nb.at("lm_head_s").at("bytes").get<uint64_t>(),  0 },
            { nb.at("lm_head_s2").at("off").get<uint64_t>(), nb.at("lm_head_s2").at("bytes").get<uint64_t>(), 0 },
        };
        size_t total = 0;
        for (int i = 0; i < 3; ++i) {
            sp[i].mem_off = total;
            total += align128((size_t) sp[i].bytes);
        }
        const std::string bpath = jdir + "/dflash2-npu-banks.bin";
        int fd = open(bpath.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            return;
        }
        for (int i = 0; i < 3; ++i) {
            if (sp[i].foff + sp[i].bytes > (uint64_t) st.st_size) {
                close(fd);
                return;
            }
        }
        const int64_t t0 = ggml_time_us();
        axera_cmm buf = axera_cmm_alloc_raw(total);
        for (int i = 0; i < 3; ++i) {
            constexpr size_t CHUNK = 32u << 20;
            const size_t len_total = (size_t) sp[i].bytes;
            const int64_t nchunks = (int64_t) ((len_total + CHUNK - 1) / CHUNK);
            axera_host_pool().run(nchunks, [&](int64_t ci) {
                const size_t off = (size_t) ci * CHUNK;
                const size_t len = std::min(CHUNK, len_total - off);
                size_t got = 0;
                while (got < len) {
                    ssize_t r = pread(fd, (uint8_t *) buf->vir + sp[i].mem_off + off + got,
                                      len - got, (off_t) (sp[i].foff + off + got));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) {
                        GGML_ABORT("axera qwen4exp: pread failed on %s for dec_head_nvfp4\n", bpath.c_str());
                    }
                    got += (size_t) r;
                }
            });
        }
        close(fd);
        flush_range(buf, buf->vir, total);
        nvfp4_head.own_bank_cmm = std::move(buf);
        nvfp4_head.lm_w_b  = sp[0].bytes;
        nvfp4_head.lm_s_b  = sp[1].bytes;
        nvfp4_head.lm_s2_b = sp[2].bytes;
        nvfp4_head.lm_w    = axera_cmm_view(nvfp4_head.own_bank_cmm.get(), sp[0].mem_off, (size_t) sp[0].bytes);
        nvfp4_head.lm_s    = axera_cmm_view(nvfp4_head.own_bank_cmm.get(), sp[1].mem_off, (size_t) sp[1].bytes);
        nvfp4_head.lm_s2   = axera_cmm_view(nvfp4_head.own_bank_cmm.get(), sp[2].mem_off, (size_t) sp[2].bytes);
        GGML_LOG_INFO("axera qwen4exp: loaded standalone NVFP4 lm_head banks (%.1f MiB) in %.2f s\n",
                      total / 1048576.0, (ggml_time_us() - t0) / 1e6);
    }

nvfp4_head_load_kernel:
    if (!nvfp4_head.k) {
        std::ifstream kf(kpath, std::ios::binary | std::ios::ate);
        if (!kf.good()) {
            return;
        }
        const size_t sz = (size_t) kf.tellg();
        kf.seekg(0);
        std::vector<char> bytes(sz);
        if (!kf.read(bytes.data(), (std::streamsize) sz)) {
            return;
        }
        nvfp4_head.k = &man.load_memory("dec_head_nvfp4", std::move(bytes));
    }

    const kernel & k = *nvfp4_head.k;
    std::vector<AX_ENGINE_IO_BUFFER_T> in_b(k.info->nInputSize);
    int res_slot = -1;
    uint64_t res_bytes = 0;
    for (AX_U32 i = 0; i < k.info->nInputSize; ++i) {
        const std::string n = k.info->pInputs[i].pName;
        const uint64_t sz   = k.info->pInputs[i].nSize;
        if (n == "res_in") {
            if (layered_dec_rt.res[1]->size < sz) {
                GGML_LOG_WARN("axera qwen4exp: dec_head_nvfp4 res_in size mismatch (%llu vs %zu); falling back\n",
                              (unsigned long long) sz, layered_dec_rt.res[1]->size);
                nvfp4_head.ready = false;
                return;
            }
            in_b[i]   = axera_io(layered_dec_rt.res[1], sz);
            res_slot  = (int) i;
            res_bytes = sz;
        } else if (n == "lm_head_w") {
            if (nvfp4_head.lm_w_b != sz) { nvfp4_head.ready = false; return; }
            in_b[i] = axera_io(nvfp4_head.lm_w, sz);
        } else if (n == "lm_head_s") {
            if (nvfp4_head.lm_s_b != sz) { nvfp4_head.ready = false; return; }
            in_b[i] = axera_io(nvfp4_head.lm_s, sz);
        } else if (n == "lm_head_s2") {
            if (nvfp4_head.lm_s2_b != sz) { nvfp4_head.ready = false; return; }
            in_b[i] = axera_io(nvfp4_head.lm_s2, sz);
        } else if (weights.count(n) && weight_bytes.at(n) == sz) {
            in_b[i] = axera_io(weights.at(n), sz);
        } else {
            GGML_LOG_WARN("axera qwen4exp: dec_head_nvfp4 unbound input %s (%llu B); falling back\n",
                          n.c_str(), (unsigned long long) sz);
            nvfp4_head.ready = false;
            return;
        }
    }
    if (k.info->nOutputSize != 1 || std::string(k.info->pOutputs[0].pName) != "logits" ||
        k.info->pOutputs[0].nSize != layered_dec_rt.logits_b) {
        GGML_LOG_WARN("axera qwen4exp: dec_head_nvfp4 output mismatch; falling back\n");
        nvfp4_head.ready = false;
        return;
    }
    std::vector<AX_ENGINE_IO_BUFFER_T> out_b(1);
    out_b[0] = axera_io(layered_dec_rt.logits, layered_dec_rt.logits_b);
    nvfp4_head.dec_in       = std::move(in_b);
    nvfp4_head.dec_out      = std::move(out_b);
    nvfp4_head.res_in_slot  = res_slot;
    nvfp4_head.res_in_bytes = res_bytes;
    nvfp4_head.ready        = true;
    GGML_LOG_INFO("axera qwen4exp: NVFP4 dec_head enabled (%s, %s)\n",
                  share_df2 ? "shared DFlash2 banks, 0 extra CMM" : "standalone lm_head banks",
                  kpath.c_str());

    // Optional zero-copy greedy argmax head (dec_head_nvfp4_argmax.axmodel -> 8 bytes output!)
    const char * am_env = std::getenv("GGML_AXERA_Q4E_DEC_HEAD_ARGMAX");
    if (!am_env || !*am_env || std::atoi(am_env) != 0) {
        std::string apath;
        for (const std::string & cand : { man.dir + "/dec_head_nvfp4_argmax.axmodel",
                                          base_dir + "/dec_head_nvfp4_argmax.axmodel" }) {
            if (is_reg_file(cand)) {
                apath = cand;
                break;
            }
        }
        if (!apath.empty()) {
            if (!nvfp4_head.k_argmax) {
                std::ifstream af(apath, std::ios::binary | std::ios::ate);
                if (af.good()) {
                    const size_t asz = (size_t) af.tellg();
                    af.seekg(0);
                    std::vector<char> abytes(asz);
                    if (af.read(abytes.data(), (std::streamsize) asz)) {
                        nvfp4_head.k_argmax = &man.load_memory("dec_head_nvfp4_argmax", std::move(abytes));
                    }
                }
            }
            if (nvfp4_head.k_argmax) {
                const kernel & ka = *nvfp4_head.k_argmax;
                std::vector<AX_ENGINE_IO_BUFFER_T> ain(ka.info->nInputSize);
                bool aok = true;
                for (AX_U32 i = 0; i < ka.info->nInputSize && aok; ++i) {
                    const std::string n = ka.info->pInputs[i].pName;
                    const uint64_t sz   = ka.info->pInputs[i].nSize;
                    if (n == "res_in" && layered_dec_rt.res[1]->size >= sz) {
                        ain[i] = axera_io(layered_dec_rt.res[1], sz);
                    } else if (n == "lm_head_w" && nvfp4_head.lm_w_b == sz) {
                        ain[i] = axera_io(nvfp4_head.lm_w, sz);
                    } else if (n == "lm_head_s" && nvfp4_head.lm_s_b == sz) {
                        ain[i] = axera_io(nvfp4_head.lm_s, sz);
                    } else if (n == "lm_head_s2" && nvfp4_head.lm_s2_b == sz) {
                        ain[i] = axera_io(nvfp4_head.lm_s2, sz);
                    } else if (weights.count(n) && weight_bytes.at(n) == sz) {
                        ain[i] = axera_io(weights.at(n), sz);
                    } else {
                        GGML_LOG_WARN("axera qwen4exp: dec_head_nvfp4_argmax unbound input %s (%llu B)\n",
                                      n.c_str(), (unsigned long long) sz);
                        aok = false;
                    }
                }
                std::vector<AX_ENGINE_IO_BUFFER_T> aout(ka.info->nOutputSize);
                if (aok && ka.info->nOutputSize == 2) {
                    for (AX_U32 i = 0; i < ka.info->nOutputSize && aok; ++i) {
                        const std::string n = ka.info->pOutputs[i].pName;
                        const uint64_t sz   = ka.info->pOutputs[i].nSize;
                        if (n == "next_token_ids" && sz == sizeof(int32_t)) {
                            if (!nvfp4_head.top_ids) {
                                nvfp4_head.top_ids   = axera_cmm_alloc(sz);
                                nvfp4_head.top_ids_b = sz;
                            }
                            aout[i] = axera_io(nvfp4_head.top_ids, sz);
                        } else if (n == "next_token_vals" && sz == sizeof(float)) {
                            if (!nvfp4_head.top_vals) {
                                nvfp4_head.top_vals   = axera_cmm_alloc(sz);
                                nvfp4_head.top_vals_b = sz;
                            }
                            aout[i] = axera_io(nvfp4_head.top_vals, sz);
                        } else {
                            aok = false;
                        }
                    }
                } else {
                    aok = false;
                }
                if (aok) {
                    nvfp4_head.argmax_in    = std::move(ain);
                    nvfp4_head.argmax_out   = std::move(aout);
                    nvfp4_head.argmax_ready = true;
                    GGML_LOG_INFO("axera qwen4exp: NVFP4 dec_head_argmax enabled (%s)\n", apath.c_str());
                } else {
                    nvfp4_head.argmax_ready = false;
                }
            }
        }
    }
    init_batch8_kernels(rebind_from_df2);
}

void qwen4exp::init_prefill_opt_kernels() {
    if (!layered || !layered_plan.layer_first || layered_plan.moe_tiers.empty()) {
        return;
    }
    auto is_reg_file = [](const std::string & p) -> bool {
        struct stat st{};
        return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    };
    auto env_on = [](const char * name, bool def) -> bool {
        const char * e = std::getenv(name);
        return (!e || !*e) ? def : (std::atoi(e) != 0);
    };
    // Both pre_gdn_4096 and pre_qsa_dense_2048 omit FFN HC Read, so ALL MoE tiers must fuse FFN HC Read!
    bool all_moe_fused_hc = true;
    for (const qwen4exp_layers::moe_tier & t : layered_plan.moe_tiers) {
        if (man.get(t.role).find_input("hc_ffn_down_scale") < 0) {
            all_moe_fused_hc = false;
            break;
        }
    }
    if (!all_moe_fused_hc) {
        return;
    }

    // 1) Multi-page GDN prefill kernel (pre_gdn_4096.axmodel)
    if (env_on("GGML_AXERA_Q4E_PRE_GDN_4K", true)) {
        const std::string gpath = man.dir + "/pre_gdn_4096.axmodel";
        if (is_reg_file(gpath)) {
            std::ifstream gf(gpath, std::ios::binary | std::ios::ate);
            if (gf.good()) {
                const size_t gsz = (size_t) gf.tellg();
                gf.seekg(0);
                std::vector<char> gbytes(gsz);
                if (gf.read(gbytes.data(), (std::streamsize) gsz)) {
                    const kernel & kg = man.load_memory("pre_gdn_4096", std::move(gbytes));
                    bool ok = (kg.info->nOutputSize == 1 &&
                               std::string(kg.info->pOutputs[0].pName) == "res_mid" &&
                               kg.info->pOutputs[0].nSize == layered_plan.residual_bytes);
                    size_t ma_bytes = 0;
                    for (AX_U32 i = 0; i < kg.info->nInputSize && ok; ++i) {
                        const std::string nm = kg.info->pInputs[i].pName;
                        const uint64_t sz    = kg.info->pInputs[i].nSize;
                        if (nm == "res_in") {
                            ok = (sz == layered_plan.residual_bytes);
                        } else if (nm == "mixed_attn") {
                            ma_bytes = (size_t) sz;
                        } else if (nm == "layer_index" || nm == "gdn_index" ||
                                   nm == "valid_tokens" || nm == "state_active") {
                            ok = (sz == 4);
                        } else if (state_pre.count(nm)) {
                            ok = true;
                        } else if (weights.count(nm) && (weight_bytes.at(nm) == sz || (weight_bytes.at(nm) > UINT32_MAX && (uint32_t) weight_bytes.at(nm) == sz))) {
                            ok = true;
                        } else {
                            GGML_LOG_WARN("axera qwen4exp: pre_gdn_4096 unbound/mismatched input %s (%llu B); disabled\n",
                                          nm.c_str(), (unsigned long long) sz);
                            ok = false;
                        }
                    }
                    if (ok && ma_bytes > 0) {
                        pre_gdn_4k.k              = &kg;
                        pre_gdn_4k.max_rows       = layered_plan.page_rows * layered_plan.max_pages;
                        pre_gdn_4k.mixed_attn_grp = axera_cmm_alloc(ma_bytes);
                        pre_gdn_4k.dyn_valid      = axera_cmm_alloc(sizeof(int32_t));
                        pre_gdn_4k.dyn_sa         = axera_cmm_alloc(sizeof(float));
                        pre_gdn_4k.ready          = true;
                        GGML_LOG_INFO("axera qwen4exp: multi-page pre_gdn_4096 enabled (max_rows=%d, mixed_attn=%.1f MiB)\n",
                                      pre_gdn_4k.max_rows, ma_bytes / 1048576.0);
                    }
                }
            }
        }
    }

    // 2) Multi-page Dense QSA prefill kernel (pre_qsa_dense_2048.axmodel)
    if (qsa_paged_layout && shared_pages_cmm && env_on("GGML_AXERA_Q4E_PRE_QSA_2K", true)) {
        const std::string qpath = man.dir + "/pre_qsa_dense_2048.axmodel";
        if (is_reg_file(qpath)) {
            std::ifstream qf(qpath, std::ios::binary | std::ios::ate);
            if (qf.good()) {
                const size_t qsz = (size_t) qf.tellg();
                qf.seekg(0);
                std::vector<char> qbytes(qsz);
                if (qf.read(qbytes.data(), (std::streamsize) qsz)) {
                    const kernel & kq = man.load_memory("pre_qsa_dense_2048", std::move(qbytes));
                    const size_t row_res_b = (size_t) branches * (size_t) hidden * sizeof(float);
                    bool ok = (kq.info->nOutputSize == 1 &&
                               std::string(kq.info->pOutputs[0].pName) == "res_mid" &&
                               kq.info->pOutputs[0].nSize <= layered_plan.residual_bytes &&
                               kq.info->pOutputs[0].nSize % row_res_b == 0);
                    int max_rows = ok ? (int) (kq.info->pOutputs[0].nSize / row_res_b) : 0;
                    size_t qcos_b = 0, icos_b = 0;
                    for (AX_U32 i = 0; i < kq.info->nInputSize && ok; ++i) {
                        const std::string nm = kq.info->pInputs[i].pName;
                        const uint64_t sz    = kq.info->pInputs[i].nSize;
                        if (nm == "res_in") {
                            ok = (sz == (uint64_t) max_rows * row_res_b);
                        } else if (nm == "q_cos" || nm == "q_sin") {
                            qcos_b = (size_t) sz;
                            ok = (sz == (uint64_t) max_rows * (uint64_t) rotary * sizeof(ggml_bf16_t));
                        } else if (nm == "index_cos" || nm == "index_sin") {
                            icos_b = (size_t) sz;
                            ok = (sz == (uint64_t) (max_rows / index_compress) * (uint64_t) rotary * sizeof(ggml_bf16_t));
                        } else if (nm == "pages") {
                            ok = (sz == shared_pages_cmm->size);
                        } else if (nm == "layer_index" || nm == "qsa_index" ||
                                   nm == "prefix" || nm == "valid_tokens") {
                            ok = (sz == 4);
                        } else if (state_pre.count(nm)) {
                            ok = true;
                        } else if (weights.count(nm) && (weight_bytes.at(nm) == sz || (weight_bytes.at(nm) > UINT32_MAX && (uint32_t) weight_bytes.at(nm) == sz))) {
                            ok = true;
                        } else {
                            GGML_LOG_WARN("axera qwen4exp: pre_qsa_dense_2048 unbound/mismatched input %s (%llu B); disabled\n",
                                          nm.c_str(), (unsigned long long) sz);
                            ok = false;
                        }
                    }
                    if (ok && max_rows > 0 && qcos_b > 0 && icos_b > 0) {
                        pre_qsa_2k.k           = &kq;
                        pre_qsa_2k.max_rows    = max_rows;
                        pre_qsa_2k.dyn_q_cos   = axera_cmm_alloc(qcos_b);
                        pre_qsa_2k.dyn_q_sin   = axera_cmm_alloc(qcos_b);
                        pre_qsa_2k.dyn_idx_cos = axera_cmm_alloc(icos_b);
                        pre_qsa_2k.dyn_idx_sin = axera_cmm_alloc(icos_b);
                        pre_qsa_2k.dyn_prefix  = axera_cmm_alloc(sizeof(int32_t));
                        pre_qsa_2k.dyn_valid   = axera_cmm_alloc(sizeof(int32_t));
                        pre_qsa_2k.ready       = true;
                        GGML_LOG_INFO("axera qwen4exp: multi-page pre_qsa_dense_2048 enabled (max_rows=%d)\n",
                                      pre_qsa_2k.max_rows);
                    }
                }
            }
        }
    }
}

void qwen4exp::run_dec_head_full(int64_t c0) {
    if (nvfp4_head.ready) {
        axera_timer t("qwen4exp dec_head_nvfp4");
        nvfp4_head.k->run(nvfp4_head.dec_in, nvfp4_head.dec_out, "qwen4exp dec_head_nvfp4");
        return;
    }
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
    axera_timer bind_timer("qwen4exp dec_loop40_bind");
    auto & io = dec_loop_io[{ active_slot, loop_ptr }];
    if (io.first.empty()) {
        io.first.reserve(loop.desc->in.size());
        for (const io_desc & d : loop.desc->in) {
            if (d.name == "res_in") {
                io.first.push_back(axera_io(rt.res[0], d.bytes));
            } else if (state_names.count(d.name)) {
                io.first.push_back(axera_io(state_dec.at(d.name), d.bytes));
            } else if (dynamic_names.count(d.name)) {
                io.first.push_back(axera_io(dyn_dec.at(d.name), d.bytes));
            } else if (rt.scratch.count(d.name)) {
                io.first.push_back(axera_io(rt.scratch.at(d.name), d.bytes));
            } else {
                io.first.push_back(axera_io(weights.at(d.name), d.bytes));
            }
        }
        for (const io_desc & d : loop.desc->out) {
            if (d.name != "res_out") {
                GGML_ABORT("axera qwen4exp: dec_loop40 unexpected output %s\n", d.name.c_str());
            }
            io.second.push_back(axera_io(rt.res[1], d.bytes));
        }
    }
    bind_timer.stop();
    axera_timer timer("qwen4exp dec_loop40");
    loop.run(io.first, io.second, "qwen4exp dec_loop40");
    timer.stop();
}

void qwen4exp::run_layered_loop40(int64_t c0, bool skip_head) {
    run_layered_loop40_kernel(c0);
    if (skip_head) {
        return;
    }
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
        ggml_bf16_to_fp32_row(s, d, (int64_t) seed_row);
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

void qwen4exp::init_ver4_loop40() {
    const kernel & loop = man.get("ver_loop40");
    const kernel & head = man.get("ver_head");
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
            GGML_ASSERT(ver4_rows >= 2 && ver4_rows <= 4);
        }
    }
    const size_t gdn_state_full_b = state_dec_b.at("gdn_state");
    const size_t gdn_conv_full_b  = state_dec_b.at("gdn_conv");
    for (int row_idx = 0; row_idx < ver4_rows; ++row_idx) {
        ver4_gdn_state_rows[row_idx] = axera_cmm_alloc(gdn_state_full_b);
        ver4_gdn_conv_rows[row_idx]  = axera_cmm_alloc(gdn_conv_full_b);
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
            }
        }
    };
    record_io(loop);
    record_io(head);
    GGML_ASSERT(ver4_res_b == (size_t) ver4_rows * (size_t) branches * (size_t) hidden * sizeof(float));
    GGML_ASSERT(ver4_logits_b == (size_t) ver4_rows * (size_t) vocab * sizeof(float));
    ver4_res[0] = axera_cmm_alloc(ver4_res_b);
    ver4_res[1] = axera_cmm_alloc(ver4_res_b);
    ver4_logits = axera_cmm_alloc_raw(ver4_logits_b);
    ver4_head_has_argmax = (ver4_top_ids_b == (size_t) ver4_rows * sizeof(int32_t) &&
                            ver4_top_vals_b == (size_t) ver4_rows * sizeof(float));
    if (ver4_head_has_argmax) {
        ver4_top_ids  = axera_cmm_alloc_raw(ver4_top_ids_b);
        ver4_top_vals = axera_cmm_alloc_raw(ver4_top_vals_b);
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
            } else if (d.name == "ple_state") {
                ver4_slot_ple_state = (int) idx;
            }
            ver4_loop_in.push_back(axera_io(state_dec.at(d.name), d.bytes));
        } else if (dynamic_names.count(d.name)) {
            ver4_loop_in.push_back(axera_io(dyn_ver.at(d.name), d.bytes));
        } else if (ver4_scratch.count(d.name)) {
            ver4_loop_in.push_back(axera_io(ver4_scratch.at(d.name), d.bytes));
        } else {
            ver4_loop_in.push_back(axera_io(weights.at(d.name), d.bytes));
        }
    }
    for (const io_desc & d : loop.desc->out) {
        if (d.name != "res_out") {
            GGML_ABORT("axera qwen4exp: ver_loop40 unexpected output %s\n", d.name.c_str());
        }
        ver4_loop_out.push_back(axera_io(ver4_res[1], d.bytes));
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
    const double snap_mib = (double) ver4_rows * (double) (gdn_state_full_b + gdn_conv_full_b) / 1048576.0;
    GGML_LOG_INFO("axera qwen4exp: fused ver_loop40 ready (rows=%d, row_banks=%.1f MiB, scratch=%.2f MiB)\n",
                  ver4_rows, snap_mib, scratch_total / 1048576.0);
}

void qwen4exp::load_mtp_weights() {
    const std::string ipath = try_asset_path(man, "qwen4exp-mtp-banks.json");
    const bool have_mtp_json = !ipath.empty() && std::ifstream(ipath).good();
    const char * mtp_env = std::getenv("GGML_AXERA_Q4E_MTP_SOURCE");
    const std::string mtp_mode = (mtp_env && *mtp_env) ? std::string(mtp_env) : std::string("auto");

    bool use_gguf = false;
    if (mtp_mode == "gguf") {
        use_gguf = true;
    } else if (mtp_mode == "bin") {
        use_gguf = false;
    } else {
        // auto: use GGUF when main weights came from GGUF or mtp-banks.json/bin is absent
        bool have_mtp_bin = false;
        if (have_mtp_json) {
            try {
                nlohmann::json j;
                std::ifstream(ipath) >> j;
                const std::string bpath = asset_path(man, j.at("file").get<std::string>().c_str());
                struct stat st{};
                have_mtp_bin = stat(bpath.c_str(), &st) == 0 && st.st_size > 0;
            } catch (...) {
            }
        }
        // auto: prefer optional fine-tuned qwen4exp-mtp-banks.bin if present (higher MTP acceptance),
        // otherwise build all 70 MTP banks directly from GGUF blk.40.* on demand.
        use_gguf = !gguf_path.empty() && !have_mtp_bin;
    }

    if (use_gguf) {
        if (gguf_path.empty()) {
            GGML_ABORT("axera qwen4exp: MTP GGUF load requested, but GGUF path is unavailable\n");
        }
        q4e_gguf::gguf_file gf;
        try {
            gf.open_index(gguf_path);
        } catch (const std::exception & e) {
            GGML_ABORT("axera qwen4exp: cannot index GGUF %s for MTP: %s\n", gguf_path.c_str(), e.what());
        }
        // Share NVFP4 lm_head zero-copy if nvfp4_head already holds it (saves 273 MiB CMM & 0.3s)
        const bool share_lm = nvfp4_head.lm_w && nvfp4_head.lm_s && nvfp4_head.lm_s2;
        if (share_lm) {
            mtp_weight_bytes["lm_head"]        = (size_t) nvfp4_head.lm_w_b;
            mtp_weight_bytes["lm_head_scale"]  = (size_t) nvfp4_head.lm_s_b;
            mtp_weight_bytes["lm_head_scale2"] = (size_t) nvfp4_head.lm_s2_b;
            mtp_weights["lm_head"]        = axera_cmm_view(nvfp4_head.lm_w.get(),  0, (size_t) nvfp4_head.lm_w_b);
            mtp_weights["lm_head_scale"]  = axera_cmm_view(nvfp4_head.lm_s.get(),  0, (size_t) nvfp4_head.lm_s_b);
            mtp_weights["lm_head_scale2"] = axera_cmm_view(nvfp4_head.lm_s2.get(), 0, (size_t) nvfp4_head.lm_s2_b);
        }
        q4e_gguf::build_ops ops;
        ops.alloc_bank = [&](const std::string & name, size_t bytes) -> uint8_t * {
            axera_cmm buf = axera_cmm_alloc_raw(bytes);
            uint8_t * ptr = (uint8_t *) buf->vir;
            mtp_weight_bytes[name] = bytes;
            mtp_weights[name]      = std::move(buf);
            return ptr;
        };
        ops.flush_slice = [&](const std::string & name, size_t off, size_t bytes) {
            const axera_cmm & c = mtp_weights.at(name);
            flush_range(c, (uint8_t *) c->vir + off, bytes);
        };
        ops.fadvise_dontneed = [](int fd, off_t off, off_t len) {
            // Note: gf.fd closes when gf exits scope; drop pages synchronously before close
            if (fd >= 0 && len > 0) {
                posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED);
            }
        };
        ops.parallel_for = [](int64_t n, const std::function<void(int64_t)> & fn) {
            axera_host_pool().run(n, fn);
        };
        q4e_gguf::build_stats st;
        try {
            st = q4e_gguf::build_mtp_banks(gf.tensors, n_layers, ops, share_lm);
        } catch (const std::exception & e) {
            GGML_ABORT("axera qwen4exp: GGUF MTP bank build failed: %s\n", e.what());
        }
        GGML_LOG_INFO("axera qwen4exp: built %zu MTP weight banks from GGUF blk.%d (%.2f MiB%s) in %.2f s\n",
                      mtp_weights.size(), n_layers, st.total_cmm_bytes / 1048576.0,
                      share_lm ? ", shared NVFP4 lm_head" : "", st.total_sec);
        return;
    }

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
    mtp_h[0]       = axera_cmm_alloc(mtp_h_b);
    mtp_h[1]       = axera_cmm_alloc(mtp_h_b);
    mtp_e_in       = axera_cmm_alloc(mtp_e_b);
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
        mtp_dyn[name] = axera_cmm_alloc(bytes);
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
                if (shared_pages_cmm && name == "pages" && bytes == shared_pages_cmm->size) {
                    dyn_ver[name] = axera_cmm_view(shared_pages_cmm.get(), 0, bytes);
                } else {
                    dyn_ver[name] = axera_cmm_alloc(bytes);
                }
            }
        }
        if (dyn_ver.count("pages")) {
            if (shared_pages_cmm && dyn_ver.at("pages")->phy == shared_pages_cmm->phy) {
                loaded_pages_slot = -1;
            } else {
                const int n_pages = (int) (dyn_ver_b.at("pages") / sizeof(int32_t));
                int32_t * p = (int32_t *) dyn_ver.at("pages")->vir;
                const int cap = qsa_paged_layout ? pages_dec : n_pages;
                for (int page_idx = 0; page_idx < n_pages; ++page_idx) {
                    p[page_idx] = page_idx < cap ? page_idx : cap - 1;
                }
                flush_range(dyn_ver.at("pages"), p, (size_t) n_pages * sizeof(int32_t));
            }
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
    if (!has_mtp || !tok_data || !h_in || !out_ids) {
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
        const int64_t target_cell = (ver_pending && ver_pos0 >= 0 && pos0 > ver_pos0 && pos0 <= ver_pos0 + ver_rows)
            ? ver_c0 + (int64_t) (pos0 - ver_pos0)
            : cell;
        const int hist_need = ngram.ngram_size - 1;
        pref_tail.reserve((size_t) hist_need + (size_t) n_chain + 1);
        for (int offset = hist_need; offset >= 1; --offset) {
            const int64_t src_idx = target_cell - offset;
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
        {
            static const bool mtp_dbg = std::getenv("GGML_AXERA_MTP_DEBUG") != nullptr;
            if (mtp_dbg) {
                std::fprintf(stderr, "qh3 mtp direct step=%d picked=%d cell=%lld base=%lld pos0=%d chain=%d\n",
                             step, picked, (long long) step_cell, (long long) mtp_base_pos, pos0, n_chain);
            }
            if (picked < 0 || picked >= vocab) {
                std::fprintf(stderr, "qh3 mtp direct BAD picked=%d vocab=%d step=%d cell=%lld base=%lld pos0=%d chain=%d\n",
                             picked, vocab, step, (long long) step_cell, (long long) mtp_base_pos, pos0, n_chain);
            }
        }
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

void qwen4exp::run_verify4_loop40(int64_t c0, int src_row, int n_valid, const int32_t * positions,
                                  const int32_t * pos4, bool mrope, bool run_head, bool set_pending) {
    GGML_ASSERT(has_ver4_loop40 && n_valid >= 1 && n_valid <= ver4_rows);
    std::array<int32_t, 4> pos_pad{};
    for (int row_idx = 0; row_idx < ver4_rows; ++row_idx) {
        pos_pad[(size_t) row_idx] = positions[std::min(row_idx, n_valid - 1)];
    }
    std::array<int32_t, 16> pos4_pad{};
    const int32_t * pos4_arg = nullptr;
    if (mrope) {
        GGML_ASSERT(pos4 != nullptr);
        for (int row_idx = 0; row_idx < ver4_rows; ++row_idx) {
            const int src_r = std::min(row_idx, n_valid - 1);
            for (int axis = 0; axis < 4; ++axis) {
                pos4_pad[(size_t) row_idx * 4 + (size_t) axis] = pos4[(size_t) src_r * 4 + (size_t) axis];
            }
        }
        pos4_arg = pos4_pad.data();
    }
    fill_dynamic(false, c0, ver4_rows, pos_pad.data(), pos4_arg, mrope, false, src_row, nullptr, true, n_valid);
    if (dyn_ver.count("state_active")) {
        const float active = qwen4exp_state::state_active(c0);
        memcpy(dyn_ver.at("state_active")->vir, &active, sizeof(active));
        flush_range(dyn_ver.at("state_active"), dyn_ver.at("state_active")->vir, sizeof(active));
    }

    float * seed = (float *) ver4_res[0]->vir;
    const size_t row_elems = (size_t) branches * (size_t) hidden;
    for (int row_idx = 0; row_idx < ver4_rows; ++row_idx) {
        const int src_r = src_row + std::min(row_idx, n_valid - 1);
        const ggml_bf16_t * src_ptr = xb.data() + (size_t) src_r * row_elems;
        float * dst_ptr = seed + (size_t) row_idx * row_elems;
        ggml_bf16_to_fp32_row(src_ptr, dst_ptr, (int64_t) row_elems);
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
    if (ver4_slot_ple_state >= 0) {
        const auto & c = state_dec.at("ple_state");
        ver4_loop_in[(size_t) ver4_slot_ple_state].phyAddr = c->phy;
        ver4_loop_in[(size_t) ver4_slot_ple_state].pVirAddr = c->vir;
    }
    if (n_slots > 1) {
        sync_slot_pages_cmm();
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
    {
        axera_timer tloop("qwen4exp ver_loop40");
        ver4_loop_k->run(ver4_loop_in, ver4_loop_out, "qwen4exp ver_loop40");
    }
    if (run_head) {
        axera_timer thead("qwen4exp ver_head");
        ver4_head_k->run(ver4_head_in, ver4_head_out, "qwen4exp ver_head");
    }

    if (set_pending) {
        if (n_slots > 1) {
            // Preserve rollback snapshots per slot so concurrent slots do not clobber
            // the shared ver4_gdn_*_rows / ver4_scratch CMM buffers before verify_rewind().
            slot_ctx & sl = slots[(size_t) active_slot];
            const size_t gdn_b  = state_dec_b.at("gdn_state");
            const size_t conv_b = state_dec_b.at("gdn_conv");
            sl.ver4_cpu_gdn_state.resize((size_t) n_valid * gdn_b);
            sl.ver4_cpu_gdn_conv.resize((size_t) n_valid * conv_b);
            for (int r = 0; r < n_valid; ++r) {
                invalidate_range(ver4_gdn_state_rows[r], ver4_gdn_state_rows[r]->vir, gdn_b);
                invalidate_range(ver4_gdn_conv_rows[r],  ver4_gdn_conv_rows[r]->vir,  conv_b);
                const uint8_t * s_src = (const uint8_t *) ver4_gdn_state_rows[r]->vir;
                uint8_t *       s_dst = sl.ver4_cpu_gdn_state.data() + (size_t) r * gdn_b;
                constexpr size_t CH = 2u << 20;
                const int64_t nch = (int64_t) ((gdn_b + CH - 1) / CH);
                axera_host_pool().run(nch, [&](int64_t ci) {
                    const size_t off = (size_t) ci * CH;
                    const size_t len = std::min(CH, gdn_b - off);
                    memcpy(s_dst + off, s_src + off, len);
                });
                memcpy(sl.ver4_cpu_gdn_conv.data() + (size_t) r * conv_b, ver4_gdn_conv_rows[r]->vir, conv_b);
            }
            auto & ple_rows = ver4_scratch.at("ple_state_rows_out");
            const size_t ple_all_b = (size_t) n_valid * ple_state_b;
            invalidate_range(ple_rows, ple_rows->vir, ple_all_b);
            sl.ver4_cpu_ple_state.resize(ple_all_b);
            memcpy(sl.ver4_cpu_ple_state.data(), ple_rows->vir, ple_all_b);
            if (qsa_paged_layout && ver4_scratch.count("qsa_tail_rows_out")) {
                auto & tail_rows = ver4_scratch.at("qsa_tail_rows_out");
                const size_t tail_row_b = ver4_scratch_b.at("qsa_tail_rows_out") / (size_t) ver4_rows;
                const size_t tail_all_b = (size_t) n_valid * tail_row_b;
                invalidate_range(tail_rows, tail_rows->vir, tail_all_b);
                sl.ver4_cpu_qsa_tail.resize(tail_all_b);
                memcpy(sl.ver4_cpu_qsa_tail.data(), tail_rows->vir, tail_all_b);
            } else {
                sl.ver4_cpu_qsa_tail.clear();
            }
        }
        ver_c0 = c0;
        ver_pos0 = (mrope && pos4) ? (int64_t) pos4[0] : (int64_t) positions[0];
        ver_rows = n_valid;
        ver_pending = true;
        ver_fused_mode = true;
        ver_df2_mode = false;
    }
}

void qwen4exp::commit_ver4_row(int64_t next_c0, int accept_row, bool from_slot_snapshot) {
    GGML_ASSERT(accept_row >= 0 && accept_row < ver4_rows);
    if (n_slots > 1) {
        const size_t gdn_b  = state_dec_b.at("gdn_state");
        const size_t conv_b = state_dec_b.at("gdn_conv");
        const uint8_t * s_src = nullptr;
        const uint8_t * c_src = nullptr;
        const uint8_t * p_src = nullptr;
        const uint8_t * t_src = nullptr;
        size_t tail_row_b = 0;
        if (from_slot_snapshot) {
            const slot_ctx & sl = slots[(size_t) active_slot];
            GGML_ASSERT(sl.ver4_cpu_gdn_state.size() >= (size_t) (accept_row + 1) * gdn_b);
            GGML_ASSERT(sl.ver4_cpu_gdn_conv.size()  >= (size_t) (accept_row + 1) * conv_b);
            GGML_ASSERT(sl.ver4_cpu_ple_state.size() >= (size_t) (accept_row + 1) * ple_state_b);
            s_src = sl.ver4_cpu_gdn_state.data() + (size_t) accept_row * gdn_b;
            c_src = sl.ver4_cpu_gdn_conv.data()  + (size_t) accept_row * conv_b;
            p_src = sl.ver4_cpu_ple_state.data() + (size_t) accept_row * ple_state_b;
            if (qsa_paged_layout && !sl.ver4_cpu_qsa_tail.empty() && state_dec.count("qsa_raw_tail")) {
                tail_row_b = ver4_scratch_b.at("qsa_tail_rows_out") / (size_t) ver4_rows;
                const size_t src_off = (size_t) accept_row * tail_row_b;
                GGML_ASSERT(src_off + tail_row_b <= sl.ver4_cpu_qsa_tail.size());
                t_src = sl.ver4_cpu_qsa_tail.data() + src_off;
            }
        } else {
            invalidate_range(ver4_gdn_state_rows[accept_row], ver4_gdn_state_rows[accept_row]->vir, gdn_b);
            invalidate_range(ver4_gdn_conv_rows[accept_row],  ver4_gdn_conv_rows[accept_row]->vir,  conv_b);
            s_src = (const uint8_t *) ver4_gdn_state_rows[accept_row]->vir;
            c_src = (const uint8_t *) ver4_gdn_conv_rows[accept_row]->vir;
            auto & ple_rows = ver4_scratch.at("ple_state_rows_out");
            const size_t ple_off = (size_t) accept_row * ple_state_b;
            invalidate_range(ple_rows, (uint8_t *) ple_rows->vir + ple_off, ple_state_b);
            p_src = (const uint8_t *) ple_rows->vir + ple_off;
            if (qsa_paged_layout && ver4_scratch.count("qsa_tail_rows_out") && state_dec.count("qsa_raw_tail")) {
                auto & tail_rows = ver4_scratch.at("qsa_tail_rows_out");
                tail_row_b = ver4_scratch_b.at("qsa_tail_rows_out") / (size_t) ver4_rows;
                const size_t src_off = (size_t) accept_row * tail_row_b;
                invalidate_range(tail_rows, (uint8_t *) tail_rows->vir + src_off, tail_row_b);
                t_src = (const uint8_t *) tail_rows->vir + src_off;
            }
        }
        uint8_t * s_dst = (uint8_t *) state_dec.at("gdn_state")->vir;
        constexpr size_t CH = 2u << 20;
        const int64_t nch = (int64_t) ((gdn_b + CH - 1) / CH);
        axera_host_pool().run(nch, [&](int64_t ci) {
            const size_t off = (size_t) ci * CH;
            const size_t len = std::min(CH, gdn_b - off);
            memcpy(s_dst + off, s_src + off, len);
        });
        flush_range(state_dec.at("gdn_state"), s_dst, gdn_b);
        memcpy(state_dec.at("gdn_conv")->vir, c_src, conv_b);
        flush_range(state_dec.at("gdn_conv"), state_dec.at("gdn_conv")->vir, conv_b);
        memcpy(state_dec.at("ple_state")->vir, p_src, ple_state_b);
        flush_range(state_dec.at("ple_state"), state_dec.at("ple_state")->vir, ple_state_b);
        if (t_src && tail_row_b > 0) {
            const int64_t dst_page = next_c0 / PAGE;
            if (dst_page >= 0 && dst_page < pages_dec && dst_page < (int64_t) cur_phys_pages.size()) {
                const int32_t phys_page = slot_phys_page(dst_page);
                const size_t dst_off = (size_t) phys_page * tail_row_b;
                GGML_ASSERT(dst_off + tail_row_b <= state_dec_b.at("qsa_raw_tail"));
                uint8_t * dst_ptr = (uint8_t *) state_dec.at("qsa_raw_tail")->vir + dst_off;
                memcpy(dst_ptr, t_src, tail_row_b);
                flush_range(state_dec.at("qsa_raw_tail"), dst_ptr, tail_row_b);
            }
        }
        return;
    }
    auto swap_state_bank = [&](const char * name, axera_cmm & row_bank) {
        if (state_shared) {
            std::swap(state_pre.at(name), row_bank);
            state_dec.at(name) = axera_cmm_view(state_pre.at(name).get(), 0, state_dec_b.at(name));
        } else {
            std::swap(state_dec.at(name), row_bank);
        }
    };
    swap_state_bank("gdn_state", ver4_gdn_state_rows[accept_row]);
    swap_state_bank("gdn_conv", ver4_gdn_conv_rows[accept_row]);
    dec_loop_io.clear();
    prefill_io_cache.clear();
    auto & ple_rows = ver4_scratch.at("ple_state_rows_out");
    const size_t ple_off = (size_t) accept_row * ple_state_b;
    invalidate_range(ple_rows, (uint8_t *) ple_rows->vir + ple_off, ple_state_b);
    memcpy(state_dec.at("ple_state")->vir, (const uint8_t *) ple_rows->vir + ple_off, ple_state_b);
    flush_range(state_dec.at("ple_state"), state_dec.at("ple_state")->vir, ple_state_b);
    if (qsa_paged_layout && ver4_scratch.count("qsa_tail_rows_out") && state_dec.count("qsa_raw_tail")) {
        auto & tail_rows = ver4_scratch.at("qsa_tail_rows_out");
        const size_t tail_row_b = ver4_scratch_b.at("qsa_tail_rows_out") / (size_t) ver4_rows;
        const int64_t dst_page = next_c0 / PAGE;
        if (dst_page >= 0 && dst_page < pages_dec &&
            (n_slots <= 1 || dst_page < (int64_t) cur_phys_pages.size())) {
            const int32_t phys_page = slot_phys_page(dst_page);
            const size_t src_off = (size_t) accept_row * tail_row_b;
            const size_t dst_off = (size_t) phys_page * tail_row_b;
            GGML_ASSERT(dst_off + tail_row_b <= state_dec_b.at("qsa_raw_tail"));
            invalidate_range(tail_rows, (uint8_t *) tail_rows->vir + src_off, tail_row_b);
            uint8_t * dst_ptr = (uint8_t *) state_dec.at("qsa_raw_tail")->vir + dst_off;
            memcpy(dst_ptr, (const uint8_t *) tail_rows->vir + src_off, tail_row_b);
            flush_range(state_dec.at("qsa_raw_tail"), dst_ptr, tail_row_b);
        }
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
    if (ple_cmm || !ple_cmm_slabs.empty() || !ple_data || !ple_table || !ple_q8.empty() || ple_row_bytes <= 0 || tail.empty()) {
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
    GGML_ASSERT(T > 0);
    GGML_ASSERT(hin->type == GGML_TYPE_F32 && hin->ne[0] == (int64_t) branches * hidden);
    const kv_view kv(kidx, kqm, context, PAGE);
    auto cell_of_raw = [&](int row_idx) -> int64_t {
        const int64_t cell_pos = kv.cell_of(row_idx);
        if (cell_pos < 0 || cell_pos >= context) {
            GGML_ABORT("axera qwen4exp: MTP row %d cell %lld outside [0,%lld)\n",
                       row_idx, (long long) cell_pos, (long long) context);
        }
        return cell_pos;
    };

    // Snapshot all graph inputs before any row writes h_nextn / result_output:
    // ggml_gallocr frees early GGML_TENSOR_FLAG_INPUT tensors once their first
    // consumer finishes and may alias their buffer addresses with hn / rlogits.
    std::vector<int64_t> step_cells((size_t) T);
    std::vector<int32_t> step_pos_copy((size_t) T);
    const int32_t * pos_data = (const int32_t *) pos->data;
    for (int row_idx = 0; row_idx < T; ++row_idx) {
        step_cells[(size_t) row_idx]    = cell_of_raw(row_idx);
        step_pos_copy[(size_t) row_idx] = pos_data[row_idx];
    }
    std::vector<int32_t> tok_copy;
    if (itok && itok->data) {
        const int32_t * raw_itok = (const int32_t *) itok->data;
        tok_copy.assign(raw_itok, raw_itok + T);
    }
    std::vector<float> embd_copy;
    if (tok_copy.empty() && tok_embd_node && tok_embd_node->data) {
        embd_copy.resize((size_t) T * (size_t) hidden);
        for (int row_idx = 0; row_idx < T; ++row_idx) {
            const float * emb_src = (const float *) ((const uint8_t *) tok_embd_node->data + (size_t) row_idx * tok_embd_node->nb[1]);
            memcpy(embd_copy.data() + (size_t) row_idx * (size_t) hidden, emb_src, (size_t) hidden * sizeof(float));
        }
    }
    std::vector<uint8_t> hin_copy((size_t) T * mtp_h_b);
    for (int row_idx = 0; row_idx < T; ++row_idx) {
        const uint8_t * h_src = (const uint8_t *) hin->data + (size_t) row_idx * hin->nb[1];
        memcpy(hin_copy.data() + (size_t) row_idx * mtp_h_b, h_src, mtp_h_b);
    }
    auto cell_of = [&](int row_idx) -> int64_t {
        return step_cells[(size_t) row_idx];
    };
    auto pos_of_row = [&](int row_idx) -> int32_t {
        return step_pos_copy[(size_t) row_idx];
    };

    mtp_spec_active = true;
    const int64_t c0 = cell_of(0);
    if (c0 == 0) {
        reset_mtp_state();
        mtp_base_pos = 0;
    }

    const kernel & blk = man.get("mtp_block");
    const kernel & hd  = man.get("mtp_head");

    auto fill_mtp_step_dyn = [&](int64_t target_cell, int32_t linear_pos) -> int64_t {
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
        return cell_pos;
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

    static const bool mtp_dbg = std::getenv("GGML_AXERA_MTP_DEBUG") != nullptr;
    auto load_tok_bf16 = [&](int32_t tok_id, const char * tag) {
        if (mtp_dbg) {
            std::fprintf(stderr, "qh3 mtp load_tok tag=%s id=%d cell=%lld base=%lld c0=%lld ver_pending=%d ver_c0=%lld ver_rows=%d T=%d\n",
                         tag, tok_id, (long long) mtp_cell, (long long) mtp_base_pos,
                         (long long) c0, (int) ver_pending, (long long) ver_c0, ver_rows, T);
        }
        if (tok_id < 0 || tok_id >= vocab) {
            std::fprintf(stderr, "qh3 mtp BAD tok tag=%s id=%d vocab=%d cell=%lld base=%lld c0=%lld "
                         "ver_pending=%d ver_c0=%lld ver_rows=%d T=%d\n",
                         tag, tok_id, vocab, (long long) mtp_cell, (long long) mtp_base_pos,
                         (long long) c0, (int) ver_pending, (long long) ver_c0, ver_rows, T);
        }
        GGML_ASSERT(tok_id >= 0 && tok_id < vocab);
        q8_row(tok_data + (size_t) tok_id * (size_t) tok_row_bytes, hidden, (ggml_bf16_t *) mtp_e_in->vir);
        flush_range(mtp_e_in, mtp_e_in->vir, mtp_e_b);
    };

    const int chain_n = std::getenv("GGML_AXERA_MTP_CHAIN") && std::atoi(std::getenv("GGML_AXERA_MTP_CHAIN")) == 0
        ? 0 : axera::argmax_chain_n();
    const bool want_logits = rlogits && (rlogits->flags & GGML_TENSOR_FLAG_COMPUTE) && rlogits->data != nullptr;

    if (chain_n >= 2 && chain_n <= 4 && T >= chain_n && want_logits && !tok_copy.empty()) {
        axera_timer tc("qwen4exp mtp_chain");
        static const bool mtp_ple_prefetch = [] {
            const char * env = std::getenv("GGML_AXERA_Q4E_MTP_PREFETCH");
            return !env || !*env || std::atoi(env) != 0;
        }();
        std::array<int32_t, 4> cid{};
        std::array<float, 4>   clv{};
        const int32_t first_id = tok_copy[0];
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
        load_tok_bf16(first_id, "first");
        memcpy(mtp_h[0]->vir, hin_copy.data(), mtp_h_b);
        flush_range(mtp_h[0], mtp_h[0]->vir, mtp_h_b);
        const bool chain_hn = hn && hn->data != nullptr && (hn->flags & GGML_TENSOR_FLAG_COMPUTE);
        int cur_in = 0;
        for (int step = 0; step < chain_n; ++step) {
            const int64_t step_cell  = cell_of(step);
            const int32_t step_pos   = pos_of_row(step);
            const int64_t local_cell = fill_mtp_step_dyn(step_cell, step_pos);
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
                load_tok_bf16(cid[(size_t) step], "chain_cid");
            }
            cur_in = cur_out;
            mtp_cell = local_cell + 1;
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
        const int64_t step_cell  = cell_of(row_idx);
        const int32_t step_pos   = pos_of_row(row_idx);
        const int64_t local_cell = fill_mtp_step_dyn(step_cell, step_pos);
        if (!tok_copy.empty()) {
            load_tok_bf16(tok_copy[(size_t) row_idx], "row_itok");
        } else if (!embd_copy.empty()) {
            const float * emb_f32 = embd_copy.data() + (size_t) row_idx * (size_t) hidden;
            ggml_fp32_to_bf16_row(emb_f32, (ggml_bf16_t *) mtp_e_in->vir, hidden);
            flush_range(mtp_e_in, mtp_e_in->vir, mtp_e_b);
        } else {
            GGML_ABORT("axera qwen4exp: MTP step has neither inp_tokens nor mtp_tok_embd data\n");
        }
        const uint8_t * h_src = hin_copy.data() + (size_t) row_idx * mtp_h_b;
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
        mtp_cell = local_cell + 1;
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

void qwen4exp::verify_rewind(int64_t c0) {
    if (!ver_pending) {
        return;
    }
    const int accept = (int) (c0 - ver_c0 - 1);
    if (accept < 0 || accept >= ver_rows) {
        GGML_ABORT("axera qwen4exp: verify rewind to cell %lld from round %lld+%d is outside [1,%d]\n",
                   (long long) c0, (long long) ver_c0, ver_rows, ver_rows);
    }
    if (ver_df2_mode) {
        df2.defer_commit_valid = false;
        commit_df2_row(c0, accept, ver_c0);
        const int64_t prev_c0 = ver_c0;
        const int prev_rows = ver_rows;
        tok_hist.resize((size_t) c0);
        pos_hist.resize((size_t) c0 * 4);
        cell = c0;
        ver_pending = false;
        ver_fused_mode = false;
        ver_df2_mode = false;
        ver_c0 = -1;
        ver_pos0 = -1;
        ver_rows = 0;
        GGML_LOG_DEBUG("axera qwen4exp: dflash2 verify8 rewind round %lld+%d -> cell %lld (accept %d)\n",
                       (long long) prev_c0, prev_rows, (long long) c0, accept);
        return;
    }
    if (ver_fused_mode) {
        commit_ver4_row(c0, accept);
        const int64_t prev_c0 = ver_c0;
        const int prev_rows = ver_rows;
        tok_hist.resize((size_t) c0);
        pos_hist.resize((size_t) c0 * 4);
        cell = c0;
        ver_pending = false;
        ver_fused_mode = false;
        ver_c0 = -1;
        ver_pos0 = -1;
        ver_rows = 0;
        GGML_LOG_DEBUG("axera qwen4exp: fused verify4 rewind round %lld+%d -> cell %lld (accept %d)\n",
                       (long long) prev_c0, prev_rows, (long long) c0, accept);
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
    const int64_t prev_c0 = ver_c0;
    const int prev_rows = ver_rows;
    tok_hist.resize((size_t) c0);
    pos_hist.resize((size_t) c0 * 4);
    cell = c0;
    ver_pending = false;
    ver_c0 = -1;
    ver_pos0 = -1;
    ver_rows = 0;
    GGML_LOG_DEBUG("axera qwen4exp: verify rewind round %lld+%d -> cell %lld (accept %d)\n",
                   (long long) prev_c0, prev_rows, (long long) c0, accept);
}

static std::string df2_canonical_bank_name(const std::string & name) {
    static const std::map<std::string, std::string> aliases = {
        { "ple_key_s", "ple_key_scale" },
        { "ple_value_s", "ple_value_scale" },
        { "hc_attn_down_s", "hc_attn_down_scale" }, { "hc_attn_down_s2", "hc_attn_down_scale2" },
        { "hc_attn_up_s", "hc_attn_up_scale" },     { "hc_attn_up_s2", "hc_attn_up_scale2" },
        { "hc_ffn_down_s", "hc_ffn_down_scale" },   { "hc_ffn_down_s2", "hc_ffn_down_scale2" },
        { "hc_ffn_up_s", "hc_ffn_up_scale" },       { "hc_ffn_up_s2", "hc_ffn_up_scale2" },
        { "final_hc_down_s", "final_hc_down_scale" }, { "final_hc_down_s2", "final_hc_down_scale2" },
        { "final_hc_up_s", "final_hc_up_scale" },   { "final_hc_up_s2", "final_hc_up_scale2" },
        { "gdn_w_q_s", "gdn_w_q_scale" }, { "gdn_w_q_s2", "gdn_w_q_scale2" },
        { "gdn_w_k_s", "gdn_w_k_scale" }, { "gdn_w_k_s2", "gdn_w_k_scale2" },
        { "gdn_w_v_s", "gdn_w_v_scale" }, { "gdn_w_v_s2", "gdn_w_v_scale2" },
        { "gdn_w_z_s", "gdn_w_z_scale" }, { "gdn_w_z_s2", "gdn_w_z_scale2" },
        { "gdn_w_o_s", "gdn_w_o_scale" }, { "gdn_w_o_s2", "gdn_w_o_scale2" },
        { "qsa_w_q_s", "qsa_w_q_scale" }, { "qsa_w_q_s2", "qsa_w_q_scale2" },
        { "qsa_w_k_s", "qsa_w_k_scale" }, { "qsa_w_k_s2", "qsa_w_k_scale2" },
        { "qsa_w_v_s", "qsa_w_v_scale" }, { "qsa_w_v_s2", "qsa_w_v_scale2" },
        { "qsa_w_o_s", "qsa_w_o_scale" }, { "qsa_w_o_s2", "qsa_w_o_scale2" },
        { "qsa_w_index_qk_s", "qsa_w_index_qk_scale" },
        { "moe_route_s", "moe_route_scale" }, { "moe_route_s2", "moe_route_scale2" },
        { "moe_sh_gp", "moe_shared_gate_proj" }, { "moe_sh_gp_s", "moe_shared_gate_proj_scale" }, { "moe_sh_gp_s2", "moe_shared_gate_proj_scale2" },
        { "moe_sh_up", "moe_shared_up_proj" }, { "moe_sh_up_s", "moe_shared_up_proj_scale" }, { "moe_sh_up_s2", "moe_shared_up_proj_scale2" },
        { "moe_sh_dn", "moe_shared_down_proj" }, { "moe_sh_dn_s", "moe_shared_down_proj_scale" }, { "moe_sh_dn_s2", "moe_shared_down_proj_scale2" },
        { "moe_exp_gu", "moe_expert_gate_up" }, { "moe_exp_gu_s", "moe_expert_gate_up_scale" }, { "moe_exp_gu_s2", "moe_expert_gate_up_scale2" },
        { "moe_exp_dn", "moe_expert_down" }, { "moe_exp_dn_s", "moe_expert_down_scale" }, { "moe_exp_dn_s2", "moe_expert_down_scale2" },
    };
    auto it = aliases.find(name);
    return it != aliases.end() ? it->second : name;
}

void qwen4exp::df2_set_active(bool active) {
    if (!df2.discovered) {
        return;
    }
    df2.active = active;
    if (active && inited && !df2.ready) {
        ensure_df2_ready();
    } else if (!active && df2.ready) {
        flush_df2_gdn_deltas();
        reset_df2_state();
    }
}

void qwen4exp::ensure_df2_ready() {
    if (df2.ready || !df2.discovered) {
        return;
    }
    if (!inited || !qsa_paged_layout || !layered) {
        GGML_LOG_WARN("axera qwen4exp dflash2: requires initialized layered paged-QSA target; disabling\n");
        df2.active = false;
        return;
    }
    const int64_t t0 = ggml_time_us();
    const std::string jpath = df2.dir + "/dflash2-banks.json";
    std::ifstream jf(jpath);
    if (!jf.good()) {
        GGML_ABORT("axera qwen4exp dflash2: cannot open %s\n", jpath.c_str());
    }
    nlohmann::json j;
    jf >> j;
    df2.mask_token_id = j.value("mask_token_id", 248077);
    df2.rope_theta    = j.value("rope_theta", 10000000.0);

    // 1) Load dflash2-npu-banks.bin into a single CMM buffer (parallel pread)
    const std::string npu_bin_path = df2.dir + "/dflash2-npu-banks.bin";
    {
        int fd = open(npu_bin_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            GGML_ABORT("axera qwen4exp dflash2: cannot open %s: %s\n", npu_bin_path.c_str(), strerror(errno));
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            GGML_ABORT("axera qwen4exp dflash2: bad stat on %s\n", npu_bin_path.c_str());
        }
        const size_t fbytes = (size_t) st.st_size;
        if (nvfp4_head.own_bank_cmm) {
            // Release standalone NVFP4 lm_head bank (286 MiB) before allocating dflash2 npu_bank_cmm;
            // init_dec_head_nvfp4(true) below re-binds lm_w/lm_s/lm_s2 as zero-copy views into df2.npu_banks.
            nvfp4_head.lm_w.reset();
            nvfp4_head.lm_s.reset();
            nvfp4_head.lm_s2.reset();
            nvfp4_head.own_bank_cmm.reset();
        }
        // If PLE_CMM was preloaded earlier and remaining anonymous CMM is too tight (or fragmented)
        // for DFlash2 banks + per-slot pools, gracefully release PLE_CMM back to file-backed page cache.
        auto release_ple_cmm = [&](const char * why) {
            GGML_LOG_WARN("axera qwen4exp dflash2: releasing %.2f GiB PLE_CMM (%s)\n",
                          ple_cmm_total_bytes / 1073741824.0, why);
            ple_data = ple_q8.empty() ? (const uint8_t *) ple_table->data : ple_q8.data();
            ple_cmm.reset();
            ple_cmm_slabs.clear();
            ple_slab_rows = 0;
            ple_cmm_total_bytes = 0;
            init_ple_cache();
        };
        if (ple_cmm || !ple_cmm_slabs.empty()) {
            size_t cmm_free = 0, cmm_total = 0;
            axera_cmm_memory(&cmm_free, &cmm_total);
            const size_t df2_need = fbytes + (size_t) n_slots * (48ULL << 20) + (512ULL << 20);
            if (cmm_free > 0 && cmm_free < df2_need) {
                char msg[160];
                snprintf(msg, sizeof(msg), "anonymous free %.2f GiB < need %.2f GiB",
                         cmm_free / 1073741824.0, df2_need / 1073741824.0);
                release_ple_cmm(msg);
            }
        }
        df2.npu_bank_cmm = axera_cmm_try_alloc_raw(fbytes);
        if (!df2.npu_bank_cmm && (ple_cmm || !ple_cmm_slabs.empty())) {
            release_ple_cmm("dflash2 npu_bank_cmm alloc failed; retrying");
            df2.npu_bank_cmm = axera_cmm_try_alloc_raw(fbytes);
        }
        if (!df2.npu_bank_cmm) {
            GGML_ABORT("axera qwen4exp dflash2: failed to allocate %zu bytes of CMM for npu_bank_cmm\n", fbytes);
        }
        constexpr size_t CHUNK = 32u << 20;
        const int64_t nchunks = (int64_t) ((fbytes + CHUNK - 1) / CHUNK);
        axera_host_pool().run(nchunks, [&](int64_t ci) {
            const size_t off = (size_t) ci * CHUNK;
            const size_t len = std::min(CHUNK, fbytes - off);
            size_t got = 0;
            while (got < len) {
                ssize_t r = pread(fd, (uint8_t *) df2.npu_bank_cmm->vir + off + got, len - got, (off_t) (off + got));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) {
                    GGML_ABORT("axera qwen4exp dflash2: pread failed on %s at %zu\n", npu_bin_path.c_str(), off + got);
                }
                got += (size_t) r;
            }
        });
        close(fd);
        flush_range(df2.npu_bank_cmm, df2.npu_bank_cmm->vir, fbytes);
        for (auto it = j.at("npu_banks").begin(); it != j.at("npu_banks").end(); ++it) {
            const std::string name = it.key();
            const uint64_t off   = it.value().at("off").get<uint64_t>();
            const uint64_t bytes = it.value().at("bytes").get<uint64_t>();
            df2.npu_banks[name]      = axera_cmm_view(df2.npu_bank_cmm.get(), (size_t) off, (size_t) bytes);
            df2.npu_bank_bytes[name] = bytes;
        }
    }

    // 2) Parallel pread CPU selector codebooks (dflash2-selector-cpu.bin) into RAM -> zero page faults!
    {
        const std::string cpu_path = df2.dir + "/dflash2-selector-cpu.bin";
        int fd = open(cpu_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            GGML_ABORT("axera qwen4exp dflash2: cannot open %s: %s\n", cpu_path.c_str(), strerror(errno));
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            GGML_ABORT("axera qwen4exp dflash2: bad stat on %s\n", cpu_path.c_str());
        }
        const size_t fbytes = (size_t) st.st_size;
        df2.sel_buf.resize(fbytes);
        constexpr size_t CHUNK = 16u << 20;
        const int64_t nchunks = (int64_t) ((fbytes + CHUNK - 1) / CHUNK);
        axera_host_pool().run(nchunks, [&](int64_t ci) {
            const size_t off = (size_t) ci * CHUNK;
            const size_t len = std::min(CHUNK, fbytes - off);
            size_t got = 0;
            while (got < len) {
                ssize_t r = pread(fd, df2.sel_buf.data() + off + got, len - got, (off_t) (off + got));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) {
                    GGML_ABORT("axera qwen4exp dflash2: pread failed on %s at %zu\n", cpu_path.c_str(), off + got);
                }
                got += (size_t) r;
            }
        });
        close(fd);
        const auto & cb = j.at("cpu_banks");
        const uint64_t pred_off = cb.at("pred_codebook").at("off").get<uint64_t>();
        const uint64_t succ_off = cb.at("succ_codebook").at("off").get<uint64_t>();
        df2.pred_codebook = (const uint16_t *) (df2.sel_buf.data() + pred_off);
        df2.succ_codebook = (const uint16_t *) (df2.sel_buf.data() + succ_off);
    }

    // 3) Load all 5 DFlash2 NPU kernels
    const auto & kj = j.at("kernels");
    df2.k_verify8.load(df2.dir + "/" + kj.at("verify8").get<std::string>(), "df2_verify8");
    df2.k_draft.load(df2.dir + "/" + kj.at("draft").get<std::string>(), "df2_draft");
    df2.k_ctx_prefill.load(df2.dir + "/" + kj.at("ctx_prefill").get<std::string>(), "df2_ctx_prefill");
    df2.k_tap_prefill.load(df2.dir + "/" + kj.at("tap_prefill").get<std::string>(), "df2_tap_prefill");
    df2.k_lm_head8.load(df2.dir + "/" + kj.at("lm_head8").get<std::string>(), "df2_lm_head8");

    // 4) Allocate DFlash2 runtime CMM buffers (5 coalesced 128B-aligned arenas -> 4 main-thread ioctls/round)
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

    constexpr size_t KV_RING_SLOTS = qwen4exp_dflash2::DF2_KV_SLOTS + 4;  // 2052
    constexpr size_t SZ_DRAFT_KV   = 5ULL * 2 * KV_RING_SLOTS * 128 * 2;
    if (n_slots > 1) {
        pool_df2_kv_k = axera_cmm_alloc((size_t) n_slots * SZ_DRAFT_KV);
        pool_df2_kv_v = axera_cmm_alloc((size_t) n_slots * SZ_DRAFT_KV);
        for (int s = 0; s < n_slots; ++s) {
            slots[(size_t) s].df2_kv_k = axera_cmm_view(pool_df2_kv_k.get(), (size_t) s * SZ_DRAFT_KV, SZ_DRAFT_KV);
            slots[(size_t) s].df2_kv_v = axera_cmm_view(pool_df2_kv_v.get(), (size_t) s * SZ_DRAFT_KV, SZ_DRAFT_KV);
        }
        df2.draft_kv_k = axera_cmm_view(slots[(size_t) active_slot].df2_kv_k.get(), 0, SZ_DRAFT_KV);
        df2.draft_kv_v = axera_cmm_view(slots[(size_t) active_slot].df2_kv_v.get(), 0, SZ_DRAFT_KV);
    } else {
        df2.draft_kv_k = axera_cmm_alloc(SZ_DRAFT_KV);
        df2.draft_kv_v = axera_cmm_alloc(SZ_DRAFT_KV);
    }

    // Arena 1: draft_in_arena (noise_embd placed LAST so rows 1..7 stay permanently flushed!)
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
        const size_t o_kv_pos     = ab.add(qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
        const size_t o_ctx_raw_in = ab.add(8 * 2048 * 2);
        const size_t o_noise_embd = ab.add(8 * 2048 * 2);
        df2.draft_in_arena       = axera_cmm_alloc(ab.cur);
        df2.draft_in_flush_bytes = o_noise_embd + align128((size_t) hidden * sizeof(uint16_t));

        df2.ctx_slots       = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_slots,  8 * sizeof(int32_t));
        df2.ctx_pos         = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_pos,    8 * sizeof(int32_t));
        df2.noise_pos       = axera_cmm_view(df2.draft_in_arena.get(), o_noise_pos,  8 * sizeof(int32_t));
        df2.kv_tiles_active = axera_cmm_view(df2.draft_in_arena.get(), o_kv_tiles,   sizeof(int32_t));
        df2.ctx_cos         = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_cos,    8 * 128 * 2);
        df2.ctx_sin         = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_sin,    8 * 128 * 2);
        df2.noise_cos       = axera_cmm_view(df2.draft_in_arena.get(), o_noise_cos,  8 * 128 * 2);
        df2.noise_sin       = axera_cmm_view(df2.draft_in_arena.get(), o_noise_sin,  8 * 128 * 2);
        df2.kv_pos          = axera_cmm_view(df2.draft_in_arena.get(), o_kv_pos,     qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
        df2.ctx_raw_in      = axera_cmm_view(df2.draft_in_arena.get(), o_ctx_raw_in, 8 * 2048 * 2);
        df2.noise_embd      = axera_cmm_view(df2.draft_in_arena.get(), o_noise_embd, 8 * 2048 * 2);
    }

    // Arena 2: draft_out_arena (CPU-read outputs of k_draft: 1 invalidate ioctl/round)
    {
        arena_builder ab;
        const size_t o_top16_vals = ab.add(7 * 16 * sizeof(float));
        const size_t o_top16_ids  = ab.add(7 * 16 * sizeof(int32_t));
        const size_t o_sel_hidden = ab.add(7 * 256 * sizeof(float));
        df2.draft_out_arena = axera_cmm_alloc(ab.cur);
        df2.top16_vals      = axera_cmm_view(df2.draft_out_arena.get(), o_top16_vals, 7 * 16 * sizeof(float));
        df2.top16_ids       = axera_cmm_view(df2.draft_out_arena.get(), o_top16_ids,  7 * 16 * sizeof(int32_t));
        df2.sel_hidden      = axera_cmm_view(df2.draft_out_arena.get(), o_sel_hidden, 7 * 256 * sizeof(float));
    }
    df2.h7_out = axera_cmm_alloc(7 * 2048 * 2);

    df2.ctx_pre_raw     = axera_cmm_alloc(256 * 2048 * 2);
    df2.ctx_pre_slots   = axera_cmm_alloc(256 * sizeof(int32_t));
    df2.ctx_pre_cos     = axera_cmm_alloc(256 * 128 * 2);
    df2.ctx_pre_sin     = axera_cmm_alloc(256 * 128 * 2);
    df2.tap_pre_in      = axera_cmm_alloc(5 * 256 * 2048 * 2);
    df2.pre_done_out    = axera_cmm_alloc(4 * sizeof(int32_t));

    // Arena 3: v8_in_arena (all dynamic Verify8 inputs: 1 flush ioctl/round)
    {
        arena_builder ab;
        const size_t o_tok    = ab.add(8 * 2048 * 2);
        const size_t o_ple    = ab.add(8 * 2048 * 2);
        const size_t o_nprev  = ab.add(sizeof(int32_t));
        const size_t o_sa     = ab.add(sizeof(float));
        const size_t o_vrows  = ab.add(sizeof(int32_t));
        const size_t o_pos    = ab.add(8 * sizeof(int32_t));
        const size_t o_kvl    = ab.add(sizeof(int32_t));
        const size_t o_cloc   = ab.add(2 * sizeof(int32_t));
        const size_t o_cbb    = ab.add(sizeof(int32_t));
        const size_t o_qcos   = ab.add(8 * 32 * 2);
        const size_t o_qsin   = ab.add(8 * 32 * 2);
        const size_t o_icos   = ab.add(4 * 32 * 2);
        const size_t o_isin   = ab.add(4 * 32 * 2);
        df2.v8_in_arena       = axera_cmm_alloc(ab.cur);
        df2.v8_tok_embd       = axera_cmm_view(df2.v8_in_arena.get(), o_tok,   8 * 2048 * 2);
        df2.v8_ple_embd       = axera_cmm_view(df2.v8_in_arena.get(), o_ple,   8 * 2048 * 2);
        df2.v8_nprev_i        = axera_cmm_view(df2.v8_in_arena.get(), o_nprev, sizeof(int32_t));
        df2.v8_state_active_f = axera_cmm_view(df2.v8_in_arena.get(), o_sa,    sizeof(float));
        df2.v8_verify_rows    = axera_cmm_view(df2.v8_in_arena.get(), o_vrows, sizeof(int32_t));
        df2.v8_positions      = axera_cmm_view(df2.v8_in_arena.get(), o_pos,   8 * sizeof(int32_t));
        df2.v8_kv_length      = axera_cmm_view(df2.v8_in_arena.get(), o_kvl,   sizeof(int32_t));
        df2.v8_cache_location = axera_cmm_view(df2.v8_in_arena.get(), o_cloc,  2 * sizeof(int32_t));
        df2.v8_cos_block_base = axera_cmm_view(df2.v8_in_arena.get(), o_cbb,   sizeof(int32_t));
        df2.v8_q_cos          = axera_cmm_view(df2.v8_in_arena.get(), o_qcos,  8 * 32 * 2);
        df2.v8_q_sin          = axera_cmm_view(df2.v8_in_arena.get(), o_qsin,  8 * 32 * 2);
        df2.v8_index_cos      = axera_cmm_view(df2.v8_in_arena.get(), o_icos,  4 * 32 * 2);
        df2.v8_index_sin      = axera_cmm_view(df2.v8_in_arena.get(), o_isin,  4 * 32 * 2);
    }
    if (shared_pages_cmm && shared_pages_cmm->size == 1024 * sizeof(int32_t)) {
        df2.v8_pages = axera_cmm_view(shared_pages_cmm.get(), 0, 1024 * sizeof(int32_t));
    } else {
        df2.v8_pages = axera_cmm_alloc(1024 * sizeof(int32_t));
    }

    constexpr size_t SZ_DELTA_K    = 30ULL * 32 * 8 * 128 * 2;
    constexpr size_t SZ_DELTA_U    = 30ULL * 32 * 8 * 128 * 4;
    constexpr size_t SZ_DELTA_G    = 30ULL * 32 * 8 * 4;
    constexpr size_t SZ_DELTA_CONV = 30ULL * 8 * 8192 * 2;
    if (n_slots > 1) {
        pool_df2_delta_k    = axera_cmm_alloc((size_t) n_slots * 2 * SZ_DELTA_K);
        pool_df2_delta_u    = axera_cmm_alloc((size_t) n_slots * 2 * SZ_DELTA_U);
        pool_df2_delta_g    = axera_cmm_alloc((size_t) n_slots * 2 * SZ_DELTA_G);
        pool_df2_delta_conv = axera_cmm_alloc((size_t) n_slots * 2 * SZ_DELTA_CONV);
        for (int sl = 0; sl < n_slots; ++sl) {
            for (int b = 0; b < 2; ++b) {
                const size_t idx = (size_t) sl * 2 + (size_t) b;
                slots[(size_t) sl].df2_delta_k[b]    = axera_cmm_view(pool_df2_delta_k.get(),    idx * SZ_DELTA_K,    SZ_DELTA_K);
                slots[(size_t) sl].df2_delta_u[b]    = axera_cmm_view(pool_df2_delta_u.get(),    idx * SZ_DELTA_U,    SZ_DELTA_U);
                slots[(size_t) sl].df2_delta_g[b]    = axera_cmm_view(pool_df2_delta_g.get(),    idx * SZ_DELTA_G,    SZ_DELTA_G);
                slots[(size_t) sl].df2_delta_conv[b] = axera_cmm_view(pool_df2_delta_conv.get(), idx * SZ_DELTA_CONV, SZ_DELTA_CONV);
            }
        }
        for (int b = 0; b < 2; ++b) {
            df2.delta_k[b]    = axera_cmm_view(slots[(size_t) active_slot].df2_delta_k[b].get(),    0, SZ_DELTA_K);
            df2.delta_u[b]    = axera_cmm_view(slots[(size_t) active_slot].df2_delta_u[b].get(),    0, SZ_DELTA_U);
            df2.delta_g[b]    = axera_cmm_view(slots[(size_t) active_slot].df2_delta_g[b].get(),    0, SZ_DELTA_G);
            df2.delta_conv[b] = axera_cmm_view(slots[(size_t) active_slot].df2_delta_conv[b].get(), 0, SZ_DELTA_CONV);
        }
    } else {
        for (int s = 0; s < 2; ++s) {
            df2.delta_k[s]    = axera_cmm_alloc(SZ_DELTA_K);
            df2.delta_u[s]    = axera_cmm_alloc(SZ_DELTA_U);
            df2.delta_g[s]    = axera_cmm_alloc(SZ_DELTA_G);
            df2.delta_conv[s] = axera_cmm_alloc(SZ_DELTA_CONV);
        }
    }

    // Arena 4: v8_out_fast_arena (argmax_ids + argmax_vals + ctx_raw: 1 invalidate ioctl right after Verify8)
    {
        arena_builder ab;
        const size_t o_ids  = ab.add(8 * sizeof(int32_t));
        const size_t o_vals = ab.add(8 * sizeof(float));
        const size_t o_ctx  = ab.add(8 * 2048 * 2);
        if (n_slots > 1) {
            for (int sl = 0; sl < n_slots; ++sl) {
                auto & sc = slots[(size_t) sl];
                sc.df2_v8_out_fast_arena = axera_cmm_alloc(ab.cur);
                sc.df2_v8_argmax_ids     = axera_cmm_view(sc.df2_v8_out_fast_arena.get(), o_ids,  8 * sizeof(int32_t));
                sc.df2_v8_argmax_vals    = axera_cmm_view(sc.df2_v8_out_fast_arena.get(), o_vals, 8 * sizeof(float));
                sc.df2_v8_ctx_raw        = axera_cmm_view(sc.df2_v8_out_fast_arena.get(), o_ctx,  8 * 2048 * 2);
            }
            auto & ac = slots[(size_t) active_slot];
            df2.v8_out_fast_arena = axera_cmm_view(ac.df2_v8_out_fast_arena.get(), 0, ab.cur);
            df2.v8_argmax_ids     = axera_cmm_view(ac.df2_v8_argmax_ids.get(),     0, 8 * sizeof(int32_t));
            df2.v8_argmax_vals    = axera_cmm_view(ac.df2_v8_argmax_vals.get(),    0, 8 * sizeof(float));
            df2.v8_ctx_raw        = axera_cmm_view(ac.df2_v8_ctx_raw.get(),        0, 8 * 2048 * 2);
        } else {
            df2.v8_out_fast_arena = axera_cmm_alloc(ab.cur);
            df2.v8_argmax_ids     = axera_cmm_view(df2.v8_out_fast_arena.get(), o_ids,  8 * sizeof(int32_t));
            df2.v8_argmax_vals    = axera_cmm_view(df2.v8_out_fast_arena.get(), o_vals, 8 * sizeof(float));
            df2.v8_ctx_raw        = axera_cmm_view(df2.v8_out_fast_arena.get(), o_ctx,  8 * 2048 * 2);
        }
    }
    // Arena 5: v8_commit_arena (ple_norm + qsa_tail_rows: invalidated on commit worker during k_draft!)
    {
        arena_builder ab;
        const size_t o_ple  = ab.add(8 * 8192 * 2);
        const size_t o_tail = ab.add(8 * 10 * 4 * 128 * 2);
        if (n_slots > 1) {
            for (int sl = 0; sl < n_slots; ++sl) {
                auto & sc = slots[(size_t) sl];
                sc.df2_v8_commit_arena  = axera_cmm_alloc(ab.cur);
                sc.df2_v8_ple_norm      = axera_cmm_view(sc.df2_v8_commit_arena.get(), o_ple,  8 * 8192 * 2);
                sc.df2_v8_qsa_tail_rows = axera_cmm_view(sc.df2_v8_commit_arena.get(), o_tail, 8 * 10 * 4 * 128 * 2);
            }
            auto & ac = slots[(size_t) active_slot];
            df2.v8_commit_arena  = axera_cmm_view(ac.df2_v8_commit_arena.get(),  0, ab.cur);
            df2.v8_ple_norm      = axera_cmm_view(ac.df2_v8_ple_norm.get(),      0, 8 * 8192 * 2);
            df2.v8_qsa_tail_rows = axera_cmm_view(ac.df2_v8_qsa_tail_rows.get(), 0, 8 * 10 * 4 * 128 * 2);
        } else {
            df2.v8_commit_arena  = axera_cmm_alloc(ab.cur);
            df2.v8_ple_norm      = axera_cmm_view(df2.v8_commit_arena.get(), o_ple,  8 * 8192 * 2);
            df2.v8_qsa_tail_rows = axera_cmm_view(df2.v8_commit_arena.get(), o_tail, 8 * 10 * 4 * 128 * 2);
        }
    }
    df2.v8_h_final = axera_cmm_alloc(8 * 2048 * 2);
    df2.v8_logits  = axera_cmm_alloc_raw(8ULL * (size_t) vocab * sizeof(float));

    // Fill constant clamped pages table for Verify8 (single-slot only; multi-slot manages shared_pages_cmm per slot)
    if (n_slots <= 1) {
        int32_t * p = (int32_t *) df2.v8_pages->vir;
        for (int i = 0; i < 1024; ++i) {
            p[i] = i < pages_dec ? i : pages_dec - 1;
        }
        flush_range(df2.v8_pages, p, 1024 * sizeof(int32_t));
    } else {
        loaded_pages_slot = -1;
    }

    // Cache mask token embedding [2048] BF16 and pre-fill rows 1..7 of df2.noise_embd ONCE permanently!
    df2.mask_embd_bf16.resize((size_t) hidden);
    if (tok_data && df2.mask_token_id >= 0 && df2.mask_token_id < tok_table->ne[1]) {
        q8_row(tok_data + (size_t) df2.mask_token_id * tok_row_bytes, hidden,
               (ggml_bf16_t *) df2.mask_embd_bf16.data());
    } else {
        std::fill(df2.mask_embd_bf16.begin(), df2.mask_embd_bf16.end(), (uint16_t) 0);
    }
    {
        uint16_t * n_dst = (uint16_t *) df2.noise_embd->vir;
        for (int r = 1; r < 8; ++r) {
            std::memcpy(n_dst + (size_t) r * (size_t) hidden, df2.mask_embd_bf16.data(),
                        (size_t) hidden * sizeof(uint16_t));
        }
        flush_range(df2.draft_in_arena, df2.draft_in_arena->vir, df2.draft_in_arena->size);
    }
    df2.accept_ctx_raw.assign(8 * (size_t) hidden, (uint16_t) 0);

    // 5) Pre-bind Verify8 for out_slot = 0 and 1
    const std::map<std::string, std::pair<const axera_cmm *, uint64_t>> v8_state_map = {
        { "gdn_state",       { &state_dec.at("gdn_state"),       state_dec_b.at("gdn_state") } },
        { "gdn_conv",        { &state_dec.at("gdn_conv"),        state_dec_b.at("gdn_conv") } },
        { "ple_state",       { &state_dec.at("ple_state"),       state_dec_b.at("ple_state") } },
        { "qsa_cache",       { &state_dec.at("qsa_cache"),       10240ULL * 2 * 256 * 2 * 256 * 2 } },
        { "qsa_index_cache", { &state_dec.at("qsa_index_cache"), 10240ULL * 64 * 128 * 2 } },
        { "qsa_raw_tail",    { &state_dec.at("qsa_raw_tail"),    10240ULL * 4 * 128 * 2 } },
    };
    const std::map<std::string, std::pair<const axera_cmm *, uint64_t>> v8_dyn_map = {
        { "tok_embd_in",    { &df2.v8_tok_embd,       8 * 2048 * 2 } },
        { "ple_embd",       { &df2.v8_ple_embd,       8 * 2048 * 2 } },
        { "nprev_i",        { &df2.v8_nprev_i,        4 } },
        { "state_active_f", { &df2.v8_state_active_f, 4 } },
        { "verify_rows",    { &df2.v8_verify_rows,    4 } },
        { "positions",      { &df2.v8_positions,      8 * 4 } },
        { "kv_length",      { &df2.v8_kv_length,      4 } },
        { "cache_location", { &df2.v8_cache_location, 8 } },
        { "pages",          { &df2.v8_pages,          1024 * 4 } },
        { "q_cos",          { &df2.v8_q_cos,          8 * 32 * 2 } },
        { "q_sin",          { &df2.v8_q_sin,          8 * 32 * 2 } },
        { "index_cos",      { &df2.v8_index_cos,      4 * 32 * 2 } },
        { "index_sin",      { &df2.v8_index_sin,      4 * 32 * 2 } },
        { "cos_block_base", { &df2.v8_cos_block_base, 4 } },
    };
    for (int os = 0; os < 2; ++os) {
        const int ps = 1 - os;
        df2.v8_in[os].resize(df2.k_verify8.info->nInputSize);
        for (AX_U32 i = 0; i < df2.k_verify8.info->nInputSize; ++i) {
            const std::string n = df2.k_verify8.info->pInputs[i].pName;
            const std::string cn = df2_canonical_bank_name(n);
            if (v8_state_map.count(n)) {
                const auto & e = v8_state_map.at(n);
                df2.v8_in[os][i] = axera_io(*e.first, e.second);
                if (n == "gdn_state") df2.v8_slot_gdn_state = (int) i;
                if (n == "gdn_conv")  df2.v8_slot_gdn_conv  = (int) i;
                if (n == "ple_state") df2.v8_slot_ple_state = (int) i;
            } else if (weights.count(cn)) {
                df2.v8_in[os][i] = axera_io(weights.at(cn), weight_bytes.at(cn));
            } else if (df2.npu_banks.count(n)) {
                df2.v8_in[os][i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
            } else if (n == "prev_k_bank") {
                df2.v8_in[os][i] = axera_io(df2.delta_k[ps], SZ_DELTA_K);
                df2.v8_slot_prev_k = (int) i;
            } else if (n == "prev_u_bank") {
                df2.v8_in[os][i] = axera_io(df2.delta_u[ps], SZ_DELTA_U);
                df2.v8_slot_prev_u = (int) i;
            } else if (n == "prev_g_bank") {
                df2.v8_in[os][i] = axera_io(df2.delta_g[ps], SZ_DELTA_G);
                df2.v8_slot_prev_g = (int) i;
            } else if (n == "prev_conv_bank") {
                df2.v8_in[os][i] = axera_io(df2.delta_conv[ps], SZ_DELTA_CONV);
                df2.v8_slot_prev_conv = (int) i;
            } else if (v8_dyn_map.count(n)) {
                const auto & e = v8_dyn_map.at(n);
                df2.v8_in[os][i] = axera_io(*e.first, e.second);
            } else {
                GGML_ABORT("axera qwen4exp dflash2: unbound verify8 input %s (canon %s)\n", n.c_str(), cn.c_str());
            }
        }
        df2.v8_out[os].resize(df2.k_verify8.info->nOutputSize);
        for (AX_U32 i = 0; i < df2.k_verify8.info->nOutputSize; ++i) {
            const std::string n = df2.k_verify8.info->pOutputs[i].pName;
            if      (n == "argmax_ids_out")    { df2.v8_out[os][i] = axera_io(df2.v8_argmax_ids,    8 * 4);              df2.v8_out_slot_ids  = (int) i; }
            else if (n == "argmax_vals_out")   { df2.v8_out[os][i] = axera_io(df2.v8_argmax_vals,   8 * 4);              df2.v8_out_slot_vals = (int) i; }
            else if (n == "ctx_raw_out")       { df2.v8_out[os][i] = axera_io(df2.v8_ctx_raw,       8 * 2048 * 2);       df2.v8_out_slot_ctx  = (int) i; }
            else if (n == "h_final_out")       { df2.v8_out[os][i] = axera_io(df2.v8_h_final,       8 * 2048 * 2); }
            else if (n == "ple_norm_out")      { df2.v8_out[os][i] = axera_io(df2.v8_ple_norm,      8 * 8192 * 2);       df2.v8_out_slot_ple  = (int) i; }
            else if (n == "qsa_tail_rows_out") { df2.v8_out[os][i] = axera_io(df2.v8_qsa_tail_rows, 8 * 10 * 4 * 128 * 2); df2.v8_out_slot_tail = (int) i; }
            else if (n == "out_k_bank")        { df2.v8_out[os][i] = axera_io(df2.delta_k[os],      SZ_DELTA_K);         df2.v8_out_slot_k    = (int) i; }
            else if (n == "out_u_bank")        { df2.v8_out[os][i] = axera_io(df2.delta_u[os],      SZ_DELTA_U);         df2.v8_out_slot_u    = (int) i; }
            else if (n == "out_g_bank")        { df2.v8_out[os][i] = axera_io(df2.delta_g[os],      SZ_DELTA_G);         df2.v8_out_slot_g    = (int) i; }
            else if (n == "out_conv_bank")     { df2.v8_out[os][i] = axera_io(df2.delta_conv[os],   SZ_DELTA_CONV);      df2.v8_out_slot_conv = (int) i; }
            else GGML_ABORT("axera qwen4exp dflash2: unbound verify8 output %s\n", n.c_str());
        }
    }

    // 6) Pre-bind lm_head8 (non-greedy sampling fallback)
    for (AX_U32 i = 0; i < df2.k_lm_head8.info->nInputSize; ++i) {
        const std::string n = df2.k_lm_head8.info->pInputs[i].pName;
        if (n == "h_final_in") {
            df2.k_lm_head8.in[i] = axera_io(df2.v8_h_final, 8 * 2048 * 2);
        } else if (df2.npu_banks.count(n)) {
            df2.k_lm_head8.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
        } else {
            GGML_ABORT("axera qwen4exp dflash2: unbound lm_head8 input %s\n", n.c_str());
        }
    }
    df2.k_lm_head8.out[0] = axera_io(df2.v8_logits, 8ULL * (size_t) vocab * sizeof(float));

    // 7) Pre-bind Draft kernel
    {
        const std::map<std::string, std::pair<const axera_cmm *, uint64_t>> d_in = {
            { "noise_embd",      { &df2.noise_embd,      8 * 2048 * 2 } },
            { "ctx_raw",         { &df2.ctx_raw_in,      8 * 2048 * 2 } },
            { "ctx_slots",       { &df2.ctx_slots,       8 * 4 } },
            { "ctx_pos",         { &df2.ctx_pos,         8 * 4 } },
            { "ctx_cos",         { &df2.ctx_cos,         8 * 128 * 2 } },
            { "ctx_sin",         { &df2.ctx_sin,         8 * 128 * 2 } },
            { "noise_cos",       { &df2.noise_cos,       8 * 128 * 2 } },
            { "noise_sin",       { &df2.noise_sin,       8 * 128 * 2 } },
            { "kv_pos",          { &df2.kv_pos,          qwen4exp_dflash2::DF2_KV_SLOTS * 4 } },
            { "noise_pos",       { &df2.noise_pos,       8 * 4 } },
            { "kv_tiles_active", { &df2.kv_tiles_active, 4 } },
            { "draft_kv_k",      { &df2.draft_kv_k,      SZ_DRAFT_KV } },
            { "draft_kv_v",      { &df2.draft_kv_v,      SZ_DRAFT_KV } },
        };
        for (AX_U32 i = 0; i < df2.k_draft.info->nInputSize; ++i) {
            const std::string n = df2.k_draft.info->pInputs[i].pName;
            if (d_in.count(n)) {
                const auto & e = d_in.at(n);
                df2.k_draft.in[i] = axera_io(*e.first, e.second);
                if (n == "draft_kv_k") df2.draft_slot_kv_k = (int) i;
                if (n == "draft_kv_v") df2.draft_slot_kv_v = (int) i;
            } else if (df2.npu_banks.count(n)) {
                df2.k_draft.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
            } else {
                GGML_ABORT("axera qwen4exp dflash2: unbound draft input %s\n", n.c_str());
            }
        }
        for (AX_U32 i = 0; i < df2.k_draft.info->nOutputSize; ++i) {
            const std::string n = df2.k_draft.info->pOutputs[i].pName;
            if      (n == "top16_vals_out") df2.k_draft.out[i] = axera_io(df2.top16_vals, 7 * 16 * 4);
            else if (n == "top16_ids_out")  df2.k_draft.out[i] = axera_io(df2.top16_ids,  7 * 16 * 4);
            else if (n == "sel_hidden_out") df2.k_draft.out[i] = axera_io(df2.sel_hidden, 7 * 256 * 4);
            else if (n == "h7_out")         df2.k_draft.out[i] = axera_io(df2.h7_out,     7 * 2048 * 2);
            else GGML_ABORT("axera qwen4exp dflash2: unbound draft output %s\n", n.c_str());
        }
    }

    // 8) Pre-bind ctx_prefill & tap_prefill kernels
    auto bind_prefill_k = [&](df2_kernel & k, int & slot_k, int & slot_v) {
        for (AX_U32 i = 0; i < k.info->nInputSize; ++i) {
            const std::string n = k.info->pInputs[i].pName;
            if      (n == "ctx_raw")    k.in[i] = axera_io(df2.ctx_pre_raw,   256 * 2048 * 2);
            else if (n == "taps_in")    k.in[i] = axera_io(df2.tap_pre_in,    5 * 256 * 2048 * 2);
            else if (n == "ctx_slots")  k.in[i] = axera_io(df2.ctx_pre_slots, 256 * 4);
            else if (n == "ctx_cos")    k.in[i] = axera_io(df2.ctx_pre_cos,   256 * 128 * 2);
            else if (n == "ctx_sin")    k.in[i] = axera_io(df2.ctx_pre_sin,   256 * 128 * 2);
            else if (n == "draft_kv_k") { k.in[i] = axera_io(df2.draft_kv_k, SZ_DRAFT_KV); slot_k = (int) i; }
            else if (n == "draft_kv_v") { k.in[i] = axera_io(df2.draft_kv_v, SZ_DRAFT_KV); slot_v = (int) i; }
            else if (df2.npu_banks.count(n)) {
                k.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
            } else {
                GGML_ABORT("axera qwen4exp dflash2: unbound %s input %s\n", k.role.c_str(), n.c_str());
            }
        }
        k.out[0] = axera_io(df2.pre_done_out, 4 * 4);
    };
    bind_prefill_k(df2.k_ctx_prefill, df2.ctx_pre_slot_kv_k, df2.ctx_pre_slot_kv_v);
    bind_prefill_k(df2.k_tap_prefill, df2.tap_pre_slot_kv_k, df2.tap_pre_slot_kv_v);

    if (!df2.commit_started) {
        df2.commit_started = true;
        df2.commit_thr = std::thread([this] {
            // Dedicated small pool so background DFlash2 commits never contend with
            // axera_host_pool() calls on the main thread (e.g. vision/prefill gather).
            axera_pool commit_pool(std::min(4, std::max(1, axera_host_pool_threads() / 2)));
            for (;;) {
                int64_t next_c0 = 0;
                int accept_row = 0;
                int batch_n = 0;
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
                    commit_pool.run(batch_n, [&](int64_t i) {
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

    // 9) Optional multi-slot 4x8 DFlash2 kernels (draft_4x8 + verify_4x8 + lm_head32) when n_slots in [2, 8]
    if (n_slots > 1 && n_slots <= 8) {
        auto is_reg_file = [](const std::string & p) -> bool {
            struct stat st{};
            return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
        };
        const char * mu_env = std::getenv("GGML_AXERA_Q4E_MU_KERNEL_DIR");
        const std::string mu_dir = (mu_env && *mu_env) ? std::string(mu_env) : std::string();
        auto find_mu = [&](const char * jkey, const std::string & fname) -> std::string {
            if (!mu_dir.empty() && is_reg_file(mu_dir + "/" + fname)) {
                return mu_dir + "/" + fname;
            }
            if (jkey && kj.contains(jkey)) {
                const std::string p = df2.dir + "/" + kj.at(jkey).get<std::string>();
                if (is_reg_file(p)) {
                    return p;
                }
            }
            for (const std::string & d : { df2.dir, man.dir }) {
                if (!d.empty() && is_reg_file(d + "/" + fname)) {
                    return d + "/" + fname;
                }
            }
            return {};
        };
        const std::string vsuf = "_v" + std::to_string(vocab) + ".axmodel";

        // 9a) qwen4_dflash2_draft_4x8
        const std::string d4_path = find_mu("draft_4x8", "qwen4_dflash2_draft_4x8" + vsuf);
        if (!d4_path.empty() && pool_df2_kv_k && pool_df2_kv_v) {
            df2.k_draft_4x8.load(d4_path, "df2_draft_4x8");
            {
                arena_builder ab;
                const size_t o_as   = ab.add(sizeof(int32_t));
                const size_t o_sids = ab.add(4 * sizeof(int32_t));
                const size_t o_kvt  = ab.add(4 * sizeof(int32_t));
                const size_t o_csl  = ab.add(4 * 8 * sizeof(int32_t));
                const size_t o_cpos = ab.add(4 * 8 * sizeof(int32_t));
                const size_t o_npos = ab.add(4 * 8 * sizeof(int32_t));
                const size_t o_ccos = ab.add(4 * 8 * 128 * 2);
                const size_t o_csin = ab.add(4 * 8 * 128 * 2);
                const size_t o_ncos = ab.add(4 * 8 * 128 * 2);
                const size_t o_nsin = ab.add(4 * 8 * 128 * 2);
                const size_t o_kvp  = ab.add(4 * qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                const size_t o_ctx  = ab.add(4 * 8 * 2048 * 2);
                const size_t o_noi  = ab.add(4 * 8 * 2048 * 2);
                df2.d4_in_arena       = axera_cmm_alloc(ab.cur);
                df2.d4_active_slots   = axera_cmm_view(df2.d4_in_arena.get(), o_as,   sizeof(int32_t));
                df2.d4_slot_ids       = axera_cmm_view(df2.d4_in_arena.get(), o_sids, 4 * sizeof(int32_t));
                df2.d4_kv_tiles_active= axera_cmm_view(df2.d4_in_arena.get(), o_kvt,  4 * sizeof(int32_t));
                df2.d4_ctx_slots      = axera_cmm_view(df2.d4_in_arena.get(), o_csl,  4 * 8 * sizeof(int32_t));
                df2.d4_ctx_pos        = axera_cmm_view(df2.d4_in_arena.get(), o_cpos, 4 * 8 * sizeof(int32_t));
                df2.d4_noise_pos      = axera_cmm_view(df2.d4_in_arena.get(), o_npos, 4 * 8 * sizeof(int32_t));
                df2.d4_ctx_cos        = axera_cmm_view(df2.d4_in_arena.get(), o_ccos, 4 * 8 * 128 * 2);
                df2.d4_ctx_sin        = axera_cmm_view(df2.d4_in_arena.get(), o_csin, 4 * 8 * 128 * 2);
                df2.d4_noise_cos      = axera_cmm_view(df2.d4_in_arena.get(), o_ncos, 4 * 8 * 128 * 2);
                df2.d4_noise_sin      = axera_cmm_view(df2.d4_in_arena.get(), o_nsin, 4 * 8 * 128 * 2);
                df2.d4_kv_pos         = axera_cmm_view(df2.d4_in_arena.get(), o_kvp,  4 * qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                df2.d4_ctx_raw        = axera_cmm_view(df2.d4_in_arena.get(), o_ctx,  4 * 8 * 2048 * 2);
                df2.d4_noise_embd     = axera_cmm_view(df2.d4_in_arena.get(), o_noi,  4 * 8 * 2048 * 2);
                // Pre-fill rows 1..7 of all 4 slots in d4_noise_embd with mask_embd_bf16 ONCE!
                uint16_t * nd = (uint16_t *) df2.d4_noise_embd->vir;
                for (int s = 0; s < 4; ++s) {
                    for (int r = 1; r < 8; ++r) {
                        std::memcpy(nd + ((size_t) s * 8 + (size_t) r) * (size_t) hidden,
                                    df2.mask_embd_bf16.data(), (size_t) hidden * sizeof(uint16_t));
                    }
                }
                flush_range(df2.d4_in_arena, df2.d4_in_arena->vir, df2.d4_in_arena->size);
            }
            {
                arena_builder ab;
                const size_t o_t16v = ab.add(4 * 7 * 16 * sizeof(float));
                const size_t o_t16i = ab.add(4 * 7 * 16 * sizeof(int32_t));
                const size_t o_selh = ab.add(4 * 7 * 256 * sizeof(float));
                df2.d4_out_arena  = axera_cmm_alloc(ab.cur);
                df2.d4_top16_vals = axera_cmm_view(df2.d4_out_arena.get(), o_t16v, 4 * 7 * 16 * sizeof(float));
                df2.d4_top16_ids  = axera_cmm_view(df2.d4_out_arena.get(), o_t16i, 4 * 7 * 16 * sizeof(int32_t));
                df2.d4_sel_hidden = axera_cmm_view(df2.d4_out_arena.get(), o_selh, 4 * 7 * 256 * sizeof(float));
            }
            df2.d4_h7_out = axera_cmm_alloc(4 * 7 * 2048 * 2);
            const std::map<std::string, std::pair<const axera_cmm *, uint64_t>> d4_in = {
                { "active_slots",    { &df2.d4_active_slots,    4 } },
                { "slot_ids",        { &df2.d4_slot_ids,        4 * 4 } },
                { "noise_embd",      { &df2.d4_noise_embd,      4 * 8 * 2048 * 2 } },
                { "ctx_raw",         { &df2.d4_ctx_raw,         4 * 8 * 2048 * 2 } },
                { "ctx_slots",       { &df2.d4_ctx_slots,       4 * 8 * 4 } },
                { "ctx_pos",         { &df2.d4_ctx_pos,         4 * 8 * 4 } },
                { "ctx_cos",         { &df2.d4_ctx_cos,         4 * 8 * 128 * 2 } },
                { "ctx_sin",         { &df2.d4_ctx_sin,         4 * 8 * 128 * 2 } },
                { "noise_cos",       { &df2.d4_noise_cos,       4 * 8 * 128 * 2 } },
                { "noise_sin",       { &df2.d4_noise_sin,       4 * 8 * 128 * 2 } },
                { "kv_pos",          { &df2.d4_kv_pos,          4 * qwen4exp_dflash2::DF2_KV_SLOTS * 4 } },
                { "noise_pos",       { &df2.d4_noise_pos,       4 * 8 * 4 } },
                { "kv_tiles_active", { &df2.d4_kv_tiles_active, 4 * 4 } },
                { "draft_kv_k_pool", { &pool_df2_kv_k,          8ULL * SZ_DRAFT_KV } },
                { "draft_kv_v_pool", { &pool_df2_kv_v,          8ULL * SZ_DRAFT_KV } },
            };
            bool ok = true;
            for (AX_U32 i = 0; i < df2.k_draft_4x8.info->nInputSize; ++i) {
                const std::string n = df2.k_draft_4x8.info->pInputs[i].pName;
                if (d4_in.count(n)) {
                    const auto & e = d4_in.at(n);
                    df2.k_draft_4x8.in[i] = axera_io(*e.first, e.second);
                } else if (df2.npu_banks.count(n)) {
                    df2.k_draft_4x8.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                } else {
                    GGML_LOG_WARN("axera qwen4exp dflash2: unbound draft_4x8 input %s; disabling draft_4x8\n", n.c_str());
                    ok = false;
                    break;
                }
            }
            for (AX_U32 i = 0; ok && i < df2.k_draft_4x8.info->nOutputSize; ++i) {
                const std::string n = df2.k_draft_4x8.info->pOutputs[i].pName;
                if      (n == "top16_vals_out") df2.k_draft_4x8.out[i] = axera_io(df2.d4_top16_vals, 4 * 7 * 16 * 4);
                else if (n == "top16_ids_out")  df2.k_draft_4x8.out[i] = axera_io(df2.d4_top16_ids,  4 * 7 * 16 * 4);
                else if (n == "sel_hidden_out") df2.k_draft_4x8.out[i] = axera_io(df2.d4_sel_hidden, 4 * 7 * 256 * 4);
                else if (n == "h7_out")         df2.k_draft_4x8.out[i] = axera_io(df2.d4_h7_out,     4 * 7 * 2048 * 2);
                else {
                    GGML_LOG_WARN("axera qwen4exp dflash2: unbound draft_4x8 output %s; disabling draft_4x8\n", n.c_str());
                    ok = false;
                }
            }
            df2.has_draft_4x8 = ok;
            if (!ok) {
                df2.k_draft_4x8.destroy();
            } else {
                GGML_LOG_INFO("axera qwen4exp dflash2: loaded draft_4x8 (%s)\n", d4_path.c_str());
            }
        }

        // 9b) qwen4_verify_4x8_fused + optional qwen4_lm_head32
        const std::string v4_path = find_mu("verify_4x8", "qwen4_verify_4x8_fused" + vsuf);
        if (!v4_path.empty() && pool_gdn_state && pool_gdn_conv && pool_ple_state &&
            pool_df2_delta_k && pool_df2_delta_u && pool_df2_delta_g && pool_df2_delta_conv) {
            df2.k_verify_4x8.load(v4_path, "df2_verify_4x8");
            {
                arena_builder ab;
                const size_t o_tok  = ab.add(4 * 8 * 2048 * 2);
                const size_t o_ple  = ab.add(4 * 8 * 2048 * 2);
                const size_t o_as   = ab.add(sizeof(int32_t));
                const size_t o_sids = ab.add(4 * sizeof(int32_t));
                const size_t o_np   = ab.add(4 * sizeof(int32_t));
                const size_t o_sa   = ab.add(4 * sizeof(float));
                const size_t o_vr   = ab.add(4 * sizeof(int32_t));
                const size_t o_pd   = ab.add(4 * sizeof(int32_t));
                const size_t o_od   = ab.add(4 * sizeof(int32_t));
                const size_t o_pos  = ab.add(4 * 8 * sizeof(int32_t));
                const size_t o_kvl  = ab.add(4 * sizeof(int32_t));
                const size_t o_cloc = ab.add(4 * 2 * sizeof(int32_t));
                const size_t o_pg   = ab.add(4 * 1024 * sizeof(int32_t));
                const size_t o_qc   = ab.add(4 * 8 * 32 * 2);
                const size_t o_qs   = ab.add(4 * 8 * 32 * 2);
                const size_t o_ic   = ab.add(4 * 4 * 32 * 2);
                const size_t o_is   = ab.add(4 * 4 * 32 * 2);
                const size_t o_cbb  = ab.add(4 * sizeof(int32_t));
                df2.v4_in_arena        = axera_cmm_alloc(ab.cur);
                df2.v4_tok_embd        = axera_cmm_view(df2.v4_in_arena.get(), o_tok,  4 * 8 * 2048 * 2);
                df2.v4_ple_embd        = axera_cmm_view(df2.v4_in_arena.get(), o_ple,  4 * 8 * 2048 * 2);
                df2.v4_active_slots    = axera_cmm_view(df2.v4_in_arena.get(), o_as,   sizeof(int32_t));
                df2.v4_slot_ids        = axera_cmm_view(df2.v4_in_arena.get(), o_sids, 4 * sizeof(int32_t));
                df2.v4_nprev_i         = axera_cmm_view(df2.v4_in_arena.get(), o_np,   4 * sizeof(int32_t));
                df2.v4_state_active_f  = axera_cmm_view(df2.v4_in_arena.get(), o_sa,   4 * sizeof(float));
                df2.v4_verify_rows     = axera_cmm_view(df2.v4_in_arena.get(), o_vr,   4 * sizeof(int32_t));
                df2.v4_prev_delta_idx  = axera_cmm_view(df2.v4_in_arena.get(), o_pd,   4 * sizeof(int32_t));
                df2.v4_out_delta_idx   = axera_cmm_view(df2.v4_in_arena.get(), o_od,   4 * sizeof(int32_t));
                df2.v4_positions       = axera_cmm_view(df2.v4_in_arena.get(), o_pos,  4 * 8 * sizeof(int32_t));
                df2.v4_kv_lengths      = axera_cmm_view(df2.v4_in_arena.get(), o_kvl,  4 * sizeof(int32_t));
                df2.v4_cache_locations = axera_cmm_view(df2.v4_in_arena.get(), o_cloc, 4 * 2 * sizeof(int32_t));
                df2.v4_pages           = axera_cmm_view(df2.v4_in_arena.get(), o_pg,   4 * 1024 * sizeof(int32_t));
                df2.v4_q_cos           = axera_cmm_view(df2.v4_in_arena.get(), o_qc,   4 * 8 * 32 * 2);
                df2.v4_q_sin           = axera_cmm_view(df2.v4_in_arena.get(), o_qs,   4 * 8 * 32 * 2);
                df2.v4_index_cos       = axera_cmm_view(df2.v4_in_arena.get(), o_ic,   4 * 4 * 32 * 2);
                df2.v4_index_sin       = axera_cmm_view(df2.v4_in_arena.get(), o_is,   4 * 4 * 32 * 2);
                df2.v4_cos_block_base  = axera_cmm_view(df2.v4_in_arena.get(), o_cbb,  4 * sizeof(int32_t));
            }
            {
                arena_builder ab;
                const size_t o_ids  = ab.add(4 * 8 * sizeof(int32_t));
                const size_t o_vals = ab.add(4 * 8 * sizeof(float));
                const size_t o_ctx  = ab.add(4 * 8 * 2048 * 2);
                df2.v4_out_fast_arena = axera_cmm_alloc(ab.cur);
                df2.v4_argmax_ids     = axera_cmm_view(df2.v4_out_fast_arena.get(), o_ids,  4 * 8 * sizeof(int32_t));
                df2.v4_argmax_vals    = axera_cmm_view(df2.v4_out_fast_arena.get(), o_vals, 4 * 8 * sizeof(float));
                df2.v4_ctx_raw        = axera_cmm_view(df2.v4_out_fast_arena.get(), o_ctx,  4 * 8 * 2048 * 2);
            }
            {
                arena_builder ab;
                const size_t o_ple  = ab.add(4 * 8 * 8192 * 2);
                const size_t o_tail = ab.add(4 * 8 * 10 * 4 * 128 * 2);
                df2.v4_commit_arena  = axera_cmm_alloc(ab.cur);
                df2.v4_ple_norm      = axera_cmm_view(df2.v4_commit_arena.get(), o_ple,  4 * 8 * 8192 * 2);
                df2.v4_qsa_tail_rows = axera_cmm_view(df2.v4_commit_arena.get(), o_tail, 4 * 8 * 10 * 4 * 128 * 2);
            }
            df2.v4_h_final = axera_cmm_alloc(4 * 8 * 2048 * 2);

            const uint64_t gs_b = state_dec_b.at("gdn_state");
            const uint64_t gc_b = state_dec_b.at("gdn_conv");
            const uint64_t pl_b = state_dec_b.at("ple_state");
            const std::map<std::string, std::pair<const axera_cmm *, uint64_t>> v4_in_map = {
                { "tok_embd_in",     { &df2.v4_tok_embd,        4 * 8 * 2048 * 2 } },
                { "ple_embd",        { &df2.v4_ple_embd,        4 * 8 * 2048 * 2 } },
                { "active_slots",    { &df2.v4_active_slots,    4 } },
                { "slot_ids",        { &df2.v4_slot_ids,        4 * 4 } },
                { "nprev_i",         { &df2.v4_nprev_i,         4 * 4 } },
                { "state_active_f",  { &df2.v4_state_active_f,  4 * 4 } },
                { "verify_rows",     { &df2.v4_verify_rows,     4 * 4 } },
                { "prev_delta_idx",  { &df2.v4_prev_delta_idx,  4 * 4 } },
                { "out_delta_idx",   { &df2.v4_out_delta_idx,   4 * 4 } },
                { "positions",       { &df2.v4_positions,       4 * 8 * 4 } },
                { "kv_lengths",      { &df2.v4_kv_lengths,      4 * 4 } },
                { "cache_locations", { &df2.v4_cache_locations, 4 * 2 * 4 } },
                { "pages",           { &df2.v4_pages,           4 * 1024 * 4 } },
                { "q_cos",           { &df2.v4_q_cos,           4 * 8 * 32 * 2 } },
                { "q_sin",           { &df2.v4_q_sin,           4 * 8 * 32 * 2 } },
                { "index_cos",       { &df2.v4_index_cos,       4 * 4 * 32 * 2 } },
                { "index_sin",       { &df2.v4_index_sin,       4 * 4 * 32 * 2 } },
                { "cos_block_base",  { &df2.v4_cos_block_base,  4 * 4 } },
                { "gdn_state_pool",  { &pool_gdn_state,         8ULL * gs_b } },
                { "gdn_conv_pool",   { &pool_gdn_conv,          8ULL * gc_b } },
                { "ple_state_pool",  { &pool_ple_state,         8ULL * pl_b } },
                { "qsa_cache",       { &state_dec.at("qsa_cache"),       10240ULL * 2 * 256 * 2 * 256 * 2 } },
                { "qsa_index_cache", { &state_dec.at("qsa_index_cache"), 10240ULL * 64 * 128 * 2 } },
                { "qsa_raw_tail",    { &state_dec.at("qsa_raw_tail"),    10240ULL * 4 * 128 * 2 } },
                { "delta_k_pool",    { &pool_df2_delta_k,       16ULL * SZ_DELTA_K } },
                { "delta_u_pool",    { &pool_df2_delta_u,       16ULL * SZ_DELTA_U } },
                { "delta_g_pool",    { &pool_df2_delta_g,       16ULL * SZ_DELTA_G } },
                { "delta_conv_pool", { &pool_df2_delta_conv,    16ULL * SZ_DELTA_CONV } },
            };
            bool ok = true;
            for (AX_U32 i = 0; i < df2.k_verify_4x8.info->nInputSize; ++i) {
                const std::string n = df2.k_verify_4x8.info->pInputs[i].pName;
                const std::string cn = df2_canonical_bank_name(n);
                if (v4_in_map.count(n)) {
                    const auto & e = v4_in_map.at(n);
                    df2.k_verify_4x8.in[i] = axera_io(*e.first, e.second);
                } else if (weights.count(cn)) {
                    df2.k_verify_4x8.in[i] = axera_io(weights.at(cn), weight_bytes.at(cn));
                } else if (df2.npu_banks.count(n)) {
                    df2.k_verify_4x8.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                } else {
                    GGML_LOG_WARN("axera qwen4exp dflash2: unbound verify_4x8 input %s (canon %s); disabling verify_4x8\n",
                                  n.c_str(), cn.c_str());
                    ok = false;
                    break;
                }
            }
            for (AX_U32 i = 0; ok && i < df2.k_verify_4x8.info->nOutputSize; ++i) {
                const std::string n = df2.k_verify_4x8.info->pOutputs[i].pName;
                if      (n == "argmax_ids_out")    df2.k_verify_4x8.out[i] = axera_io(df2.v4_argmax_ids,    4 * 8 * 4);
                else if (n == "argmax_vals_out")   df2.k_verify_4x8.out[i] = axera_io(df2.v4_argmax_vals,   4 * 8 * 4);
                else if (n == "ctx_raw_out")       df2.k_verify_4x8.out[i] = axera_io(df2.v4_ctx_raw,       4 * 8 * 2048 * 2);
                else if (n == "h_final_out")       df2.k_verify_4x8.out[i] = axera_io(df2.v4_h_final,       4 * 8 * 2048 * 2);
                else if (n == "ple_norm_out")      df2.k_verify_4x8.out[i] = axera_io(df2.v4_ple_norm,      4 * 8 * 8192 * 2);
                else if (n == "qsa_tail_rows_out") df2.k_verify_4x8.out[i] = axera_io(df2.v4_qsa_tail_rows, 4 * 8 * 10 * 4 * 128 * 2);
                else {
                    GGML_LOG_WARN("axera qwen4exp dflash2: unbound verify_4x8 output %s; disabling verify_4x8\n", n.c_str());
                    ok = false;
                }
            }
            df2.has_verify_4x8 = ok;
            if (!ok) {
                df2.k_verify_4x8.destroy();
            } else {
                // Pre-size per-slot CPU shadow buffers (zero runtime heap alloc, zero CMM dirty-cache hazard)
                df2.cpu_ctx_raw.assign(8 * (size_t) hidden, 0);
                df2.cpu_ple_norm.assign(8 * 8192, 0);
                df2.cpu_qsa_tail_rows.assign(8 * 10 * 4 * 128, 0);
                for (int sl = 0; sl < n_slots; ++sl) {
                    auto & sc = slots[(size_t) sl];
                    sc.df2_cpu_ctx_raw.assign(8 * (size_t) hidden, 0);
                    sc.df2_cpu_ple_norm.assign(8 * 8192, 0);
                    sc.df2_cpu_qsa_tail_rows.assign(8 * 10 * 4 * 128, 0);
                    sc.df2_use_cpu_v8_out = false;
                }
                GGML_LOG_INFO("axera qwen4exp dflash2: loaded verify_4x8 (%s)\n", v4_path.c_str());

                // 9c) Optional qwen4_lm_head32 (32-row NVFP4 LM Head; v4_logits allocated lazily on first non-greedy call!)
                const std::string h32_path = find_mu("lm_head32", "qwen4_lm_head32" + vsuf);
                if (!h32_path.empty()) {
                    df2.k_lm_head32.load(h32_path, "df2_lm_head32");
                    bool hok = true;
                    for (AX_U32 i = 0; i < df2.k_lm_head32.info->nInputSize; ++i) {
                        const std::string n = df2.k_lm_head32.info->pInputs[i].pName;
                        if (n == "h_final_in") {
                            df2.k_lm_head32.in[i] = axera_io(df2.v4_h_final, 32 * 2048 * 2);
                        } else if (df2.npu_banks.count(n)) {
                            df2.k_lm_head32.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                        } else {
                            hok = false;
                            break;
                        }
                    }
                    if (hok && df2.k_lm_head32.info->nOutputSize == 1) {
                        df2.v4_h32_out_slot = 0;
                        df2.has_lm_head32   = true;
                        GGML_LOG_INFO("axera qwen4exp dflash2: loaded lm_head32 (%s, logits lazy)\n", h32_path.c_str());
                    } else {
                        df2.k_lm_head32.destroy();
                    }
                }
            }
        }

        // 9d) Optional multi-slot 8x4 DFlash2 kernels (draft_8x4 + verify_8x4) when n_slots in [5, 8]
        // Reuses all persistent pools + 32-row v4 output/lm_head32 arenas (ZERO extra persistent CMM!).
        if (n_slots >= 5 && n_slots <= 8) {
            const std::string d8_path = find_mu("draft_8x4", "qwen4_dflash2_draft_8x4" + vsuf);
            if (!d8_path.empty() && pool_df2_kv_k && pool_df2_kv_v) {
                df2.k_draft_8x4.load(d8_path, "df2_draft_8x4");
                {
                    arena_builder ab;
                    const size_t o_as   = ab.add(sizeof(int32_t));
                    const size_t o_sids = ab.add(8 * sizeof(int32_t));
                    const size_t o_kvt  = ab.add(8 * sizeof(int32_t));
                    const size_t o_csl  = ab.add(8 * 4 * sizeof(int32_t));
                    const size_t o_cpos = ab.add(8 * 4 * sizeof(int32_t));
                    const size_t o_npos = ab.add(8 * 4 * sizeof(int32_t));
                    const size_t o_ccos = ab.add(8 * 4 * 128 * 2);
                    const size_t o_csin = ab.add(8 * 4 * 128 * 2);
                    const size_t o_ncos = ab.add(8 * 4 * 128 * 2);
                    const size_t o_nsin = ab.add(8 * 4 * 128 * 2);
                    const size_t o_kvp  = ab.add(8 * qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                    const size_t o_ctx  = ab.add(8 * 4 * 2048 * 2);
                    const size_t o_noi  = ab.add(8 * 4 * 2048 * 2);
                    df2.d8_in_arena        = axera_cmm_alloc(ab.cur);
                    df2.d8_active_slots    = axera_cmm_view(df2.d8_in_arena.get(), o_as,   sizeof(int32_t));
                    df2.d8_slot_ids        = axera_cmm_view(df2.d8_in_arena.get(), o_sids, 8 * sizeof(int32_t));
                    df2.d8_kv_tiles_active = axera_cmm_view(df2.d8_in_arena.get(), o_kvt,  8 * sizeof(int32_t));
                    df2.d8_ctx_slots       = axera_cmm_view(df2.d8_in_arena.get(), o_csl,  8 * 4 * sizeof(int32_t));
                    df2.d8_ctx_pos         = axera_cmm_view(df2.d8_in_arena.get(), o_cpos, 8 * 4 * sizeof(int32_t));
                    df2.d8_noise_pos       = axera_cmm_view(df2.d8_in_arena.get(), o_npos, 8 * 4 * sizeof(int32_t));
                    df2.d8_ctx_cos         = axera_cmm_view(df2.d8_in_arena.get(), o_ccos, 8 * 4 * 128 * 2);
                    df2.d8_ctx_sin         = axera_cmm_view(df2.d8_in_arena.get(), o_csin, 8 * 4 * 128 * 2);
                    df2.d8_noise_cos       = axera_cmm_view(df2.d8_in_arena.get(), o_ncos, 8 * 4 * 128 * 2);
                    df2.d8_noise_sin       = axera_cmm_view(df2.d8_in_arena.get(), o_nsin, 8 * 4 * 128 * 2);
                    df2.d8_kv_pos          = axera_cmm_view(df2.d8_in_arena.get(), o_kvp,  8 * qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                    df2.d8_ctx_raw         = axera_cmm_view(df2.d8_in_arena.get(), o_ctx,  8 * 4 * 2048 * 2);
                    df2.d8_noise_embd      = axera_cmm_view(df2.d8_in_arena.get(), o_noi,  8 * 4 * 2048 * 2);
                    // Pre-fill rows 1..3 of all 8 slots in d8_noise_embd with mask_embd_bf16 ONCE!
                    uint16_t * nd = (uint16_t *) df2.d8_noise_embd->vir;
                    for (int s = 0; s < 8; ++s) {
                        for (int r = 1; r < 4; ++r) {
                            std::memcpy(nd + ((size_t) s * 4 + (size_t) r) * (size_t) hidden,
                                        df2.mask_embd_bf16.data(), (size_t) hidden * sizeof(uint16_t));
                        }
                    }
                    flush_range(df2.d8_in_arena, df2.d8_in_arena->vir, df2.d8_in_arena->size);
                }
                {
                    arena_builder ab;
                    const size_t o_t16v = ab.add(8 * 3 * 16 * sizeof(float));
                    const size_t o_t16i = ab.add(8 * 3 * 16 * sizeof(int32_t));
                    const size_t o_selh = ab.add(8 * 3 * 256 * sizeof(float));
                    df2.d8_out_arena  = axera_cmm_alloc(ab.cur);
                    df2.d8_top16_vals = axera_cmm_view(df2.d8_out_arena.get(), o_t16v, 8 * 3 * 16 * sizeof(float));
                    df2.d8_top16_ids  = axera_cmm_view(df2.d8_out_arena.get(), o_t16i, 8 * 3 * 16 * sizeof(int32_t));
                    df2.d8_sel_hidden = axera_cmm_view(df2.d8_out_arena.get(), o_selh, 8 * 3 * 256 * sizeof(float));
                }
                df2.d8_h3_out = axera_cmm_alloc(8 * 3 * 2048 * 2);
                const std::map<std::string, std::pair<const axera_cmm *, uint64_t>> d8_in = {
                    { "active_slots",    { &df2.d8_active_slots,    4 } },
                    { "slot_ids",        { &df2.d8_slot_ids,        8 * 4 } },
                    { "noise_embd",      { &df2.d8_noise_embd,      8 * 4 * 2048 * 2 } },
                    { "ctx_raw",         { &df2.d8_ctx_raw,         8 * 4 * 2048 * 2 } },
                    { "ctx_slots",       { &df2.d8_ctx_slots,       8 * 4 * 4 } },
                    { "ctx_pos",         { &df2.d8_ctx_pos,         8 * 4 * 4 } },
                    { "ctx_cos",         { &df2.d8_ctx_cos,         8 * 4 * 128 * 2 } },
                    { "ctx_sin",         { &df2.d8_ctx_sin,         8 * 4 * 128 * 2 } },
                    { "noise_cos",       { &df2.d8_noise_cos,       8 * 4 * 128 * 2 } },
                    { "noise_sin",       { &df2.d8_noise_sin,       8 * 4 * 128 * 2 } },
                    { "kv_pos",          { &df2.d8_kv_pos,          8 * qwen4exp_dflash2::DF2_KV_SLOTS * 4 } },
                    { "noise_pos",       { &df2.d8_noise_pos,       8 * 4 * 4 } },
                    { "kv_tiles_active", { &df2.d8_kv_tiles_active, 8 * 4 } },
                    { "draft_kv_k_pool", { &pool_df2_kv_k,          8ULL * SZ_DRAFT_KV } },
                    { "draft_kv_v_pool", { &pool_df2_kv_v,          8ULL * SZ_DRAFT_KV } },
                };
                bool ok = true;
                for (AX_U32 i = 0; i < df2.k_draft_8x4.info->nInputSize; ++i) {
                    const std::string n = df2.k_draft_8x4.info->pInputs[i].pName;
                    if (d8_in.count(n)) {
                        const auto & e = d8_in.at(n);
                        df2.k_draft_8x4.in[i] = axera_io(*e.first, e.second);
                    } else if (df2.npu_banks.count(n)) {
                        df2.k_draft_8x4.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                    } else {
                        GGML_LOG_WARN("axera qwen4exp dflash2: unbound draft_8x4 input %s; disabling draft_8x4\n", n.c_str());
                        ok = false;
                        break;
                    }
                }
                for (AX_U32 i = 0; ok && i < df2.k_draft_8x4.info->nOutputSize; ++i) {
                    const std::string n = df2.k_draft_8x4.info->pOutputs[i].pName;
                    if      (n == "top16_vals_out") df2.k_draft_8x4.out[i] = axera_io(df2.d8_top16_vals, 8 * 3 * 16 * 4);
                    else if (n == "top16_ids_out")  df2.k_draft_8x4.out[i] = axera_io(df2.d8_top16_ids,  8 * 3 * 16 * 4);
                    else if (n == "sel_hidden_out") df2.k_draft_8x4.out[i] = axera_io(df2.d8_sel_hidden, 8 * 3 * 256 * 4);
                    else if (n == "h3_out")         df2.k_draft_8x4.out[i] = axera_io(df2.d8_h3_out,     8 * 3 * 2048 * 2);
                    else {
                        GGML_LOG_WARN("axera qwen4exp dflash2: unbound draft_8x4 output %s; disabling draft_8x4\n", n.c_str());
                        ok = false;
                    }
                }
                df2.has_draft_8x4 = ok;
                if (!ok) {
                    df2.k_draft_8x4.destroy();
                } else {
                    GGML_LOG_INFO("axera qwen4exp dflash2: loaded draft_8x4 (%s)\n", d8_path.c_str());
                }
            }

            const std::string v84_path = find_mu("verify_8x4", "qwen4_verify_8x4_fused" + vsuf);
            if (!v84_path.empty() && df2.has_verify_4x8 && pool_gdn_state && pool_gdn_conv && pool_ple_state &&
                pool_df2_delta_k && pool_df2_delta_u && pool_df2_delta_g && pool_df2_delta_conv) {
                df2.k_verify_8x4.load(v84_path, "df2_verify_8x4");
                {
                    arena_builder ab;
                    const size_t o_tok  = ab.add(8 * 4 * 2048 * 2);
                    const size_t o_ple  = ab.add(8 * 4 * 2048 * 2);
                    const size_t o_as   = ab.add(sizeof(int32_t));
                    const size_t o_sids = ab.add(8 * sizeof(int32_t));
                    const size_t o_np   = ab.add(8 * sizeof(int32_t));
                    const size_t o_sa   = ab.add(8 * sizeof(float));
                    const size_t o_vr   = ab.add(8 * sizeof(int32_t));
                    const size_t o_pd   = ab.add(8 * sizeof(int32_t));
                    const size_t o_od   = ab.add(8 * sizeof(int32_t));
                    const size_t o_pos  = ab.add(8 * 4 * sizeof(int32_t));
                    const size_t o_kvl  = ab.add(8 * sizeof(int32_t));
                    const size_t o_cloc = ab.add(8 * 2 * sizeof(int32_t));
                    const size_t o_pg   = ab.add(8 * 1024 * sizeof(int32_t));
                    const size_t o_qc   = ab.add(8 * 4 * 32 * 2);
                    const size_t o_qs   = ab.add(8 * 4 * 32 * 2);
                    const size_t o_ic   = ab.add(8 * 4 * 32 * 2);
                    const size_t o_is   = ab.add(8 * 4 * 32 * 2);
                    const size_t o_cbb  = ab.add(8 * sizeof(int32_t));
                    df2.v84_in_arena        = axera_cmm_alloc(ab.cur);
                    df2.v84_tok_embd        = axera_cmm_view(df2.v84_in_arena.get(), o_tok,  8 * 4 * 2048 * 2);
                    df2.v84_ple_embd        = axera_cmm_view(df2.v84_in_arena.get(), o_ple,  8 * 4 * 2048 * 2);
                    df2.v84_active_slots    = axera_cmm_view(df2.v84_in_arena.get(), o_as,   sizeof(int32_t));
                    df2.v84_slot_ids        = axera_cmm_view(df2.v84_in_arena.get(), o_sids, 8 * sizeof(int32_t));
                    df2.v84_nprev_i         = axera_cmm_view(df2.v84_in_arena.get(), o_np,   8 * sizeof(int32_t));
                    df2.v84_state_active_f  = axera_cmm_view(df2.v84_in_arena.get(), o_sa,   8 * sizeof(float));
                    df2.v84_verify_rows     = axera_cmm_view(df2.v84_in_arena.get(), o_vr,   8 * sizeof(int32_t));
                    df2.v84_prev_delta_idx  = axera_cmm_view(df2.v84_in_arena.get(), o_pd,   8 * sizeof(int32_t));
                    df2.v84_out_delta_idx   = axera_cmm_view(df2.v84_in_arena.get(), o_od,   8 * sizeof(int32_t));
                    df2.v84_positions       = axera_cmm_view(df2.v84_in_arena.get(), o_pos,  8 * 4 * sizeof(int32_t));
                    df2.v84_kv_lengths      = axera_cmm_view(df2.v84_in_arena.get(), o_kvl,  8 * sizeof(int32_t));
                    df2.v84_cache_locations = axera_cmm_view(df2.v84_in_arena.get(), o_cloc, 8 * 2 * sizeof(int32_t));
                    df2.v84_pages           = axera_cmm_view(df2.v84_in_arena.get(), o_pg,   8 * 1024 * sizeof(int32_t));
                    df2.v84_q_cos           = axera_cmm_view(df2.v84_in_arena.get(), o_qc,   8 * 4 * 32 * 2);
                    df2.v84_q_sin           = axera_cmm_view(df2.v84_in_arena.get(), o_qs,   8 * 4 * 32 * 2);
                    df2.v84_index_cos       = axera_cmm_view(df2.v84_in_arena.get(), o_ic,   8 * 4 * 32 * 2);
                    df2.v84_index_sin       = axera_cmm_view(df2.v84_in_arena.get(), o_is,   8 * 4 * 32 * 2);
                    df2.v84_cos_block_base  = axera_cmm_view(df2.v84_in_arena.get(), o_cbb,  8 * sizeof(int32_t));
                }
                const uint64_t gs_b = state_dec_b.at("gdn_state");
                const uint64_t gc_b = state_dec_b.at("gdn_conv");
                const uint64_t pl_b = state_dec_b.at("ple_state");
                const std::map<std::string, std::pair<const axera_cmm *, uint64_t>> v84_in_map = {
                    { "tok_embd_in",     { &df2.v84_tok_embd,        8 * 4 * 2048 * 2 } },
                    { "ple_embd",        { &df2.v84_ple_embd,        8 * 4 * 2048 * 2 } },
                    { "active_slots",    { &df2.v84_active_slots,    4 } },
                    { "slot_ids",        { &df2.v84_slot_ids,        8 * 4 } },
                    { "nprev_i",         { &df2.v84_nprev_i,         8 * 4 } },
                    { "state_active_f",  { &df2.v84_state_active_f,  8 * 4 } },
                    { "verify_rows",     { &df2.v84_verify_rows,     8 * 4 } },
                    { "prev_delta_idx",  { &df2.v84_prev_delta_idx,  8 * 4 } },
                    { "out_delta_idx",   { &df2.v84_out_delta_idx,   8 * 4 } },
                    { "positions",       { &df2.v84_positions,       8 * 4 * 4 } },
                    { "kv_lengths",      { &df2.v84_kv_lengths,      8 * 4 } },
                    { "cache_locations", { &df2.v84_cache_locations, 8 * 2 * 4 } },
                    { "pages",           { &df2.v84_pages,           8 * 1024 * 4 } },
                    { "q_cos",           { &df2.v84_q_cos,           8 * 4 * 32 * 2 } },
                    { "q_sin",           { &df2.v84_q_sin,           8 * 4 * 32 * 2 } },
                    { "index_cos",       { &df2.v84_index_cos,       8 * 4 * 32 * 2 } },
                    { "index_sin",       { &df2.v84_index_sin,       8 * 4 * 32 * 2 } },
                    { "cos_block_base",  { &df2.v84_cos_block_base,  8 * 4 } },
                    { "gdn_state_pool",  { &pool_gdn_state,          8ULL * gs_b } },
                    { "gdn_conv_pool",   { &pool_gdn_conv,           8ULL * gc_b } },
                    { "ple_state_pool",  { &pool_ple_state,          8ULL * pl_b } },
                    { "qsa_cache",       { &state_dec.at("qsa_cache"),       10240ULL * 2 * 256 * 2 * 256 * 2 } },
                    { "qsa_index_cache", { &state_dec.at("qsa_index_cache"), 10240ULL * 64 * 128 * 2 } },
                    { "qsa_raw_tail",    { &state_dec.at("qsa_raw_tail"),    10240ULL * 4 * 128 * 2 } },
                    { "delta_k_pool",    { &pool_df2_delta_k,        16ULL * SZ_DELTA_K } },
                    { "delta_u_pool",    { &pool_df2_delta_u,        16ULL * SZ_DELTA_U } },
                    { "delta_g_pool",    { &pool_df2_delta_g,        16ULL * SZ_DELTA_G } },
                    { "delta_conv_pool", { &pool_df2_delta_conv,     16ULL * SZ_DELTA_CONV } },
                };
                bool ok = true;
                for (AX_U32 i = 0; i < df2.k_verify_8x4.info->nInputSize; ++i) {
                    const std::string n = df2.k_verify_8x4.info->pInputs[i].pName;
                    const std::string cn = df2_canonical_bank_name(n);
                    if (v84_in_map.count(n)) {
                        const auto & e = v84_in_map.at(n);
                        df2.k_verify_8x4.in[i] = axera_io(*e.first, e.second);
                    } else if (weights.count(cn)) {
                        df2.k_verify_8x4.in[i] = axera_io(weights.at(cn), weight_bytes.at(cn));
                    } else if (df2.npu_banks.count(n)) {
                        df2.k_verify_8x4.in[i] = axera_io(df2.npu_banks.at(n), df2.npu_bank_bytes.at(n));
                    } else {
                        GGML_LOG_WARN("axera qwen4exp dflash2: unbound verify_8x4 input %s (canon %s); disabling verify_8x4\n",
                                      n.c_str(), cn.c_str());
                        ok = false;
                        break;
                    }
                }
                for (AX_U32 i = 0; ok && i < df2.k_verify_8x4.info->nOutputSize; ++i) {
                    const std::string n = df2.k_verify_8x4.info->pOutputs[i].pName;
                    if      (n == "argmax_ids_out")    df2.k_verify_8x4.out[i] = axera_io(df2.v4_argmax_ids,    8 * 4 * 4);
                    else if (n == "argmax_vals_out")   df2.k_verify_8x4.out[i] = axera_io(df2.v4_argmax_vals,   8 * 4 * 4);
                    else if (n == "ctx_raw_out")       df2.k_verify_8x4.out[i] = axera_io(df2.v4_ctx_raw,       8 * 4 * 2048 * 2);
                    else if (n == "h_final_out")       df2.k_verify_8x4.out[i] = axera_io(df2.v4_h_final,       8 * 4 * 2048 * 2);
                    else if (n == "ple_norm_out")      df2.k_verify_8x4.out[i] = axera_io(df2.v4_ple_norm,      8 * 4 * 8192 * 2);
                    else if (n == "qsa_tail_rows_out") df2.k_verify_8x4.out[i] = axera_io(df2.v4_qsa_tail_rows, 8 * 4 * 10 * 4 * 128 * 2);
                    else {
                        GGML_LOG_WARN("axera qwen4exp dflash2: unbound verify_8x4 output %s; disabling verify_8x4\n", n.c_str());
                        ok = false;
                    }
                }
                df2.has_verify_8x4 = ok;
                if (!ok) {
                    df2.k_verify_8x4.destroy();
                } else {
                    GGML_LOG_INFO("axera qwen4exp dflash2: loaded verify_8x4 (%s)\n", v84_path.c_str());
                }
            }
        }
    }

    reset_df2_state();
    df2.ready = true;
    init_dec_head_nvfp4(true);
    GGML_LOG_INFO("axera qwen4exp dflash2: ready in %.2f s (mask=%d, npu_banks=%.1f MiB, cpu_sel=%.1f MiB, mu4x8=%d/%d/%d, mu8x4=%d/%d)\n",
                  (ggml_time_us() - t0) / 1e6, df2.mask_token_id,
                  df2.npu_bank_cmm->size / 1048576.0, df2.sel_buf.size() / 1048576.0,
                  (int) df2.has_draft_4x8, (int) df2.has_verify_4x8, (int) df2.has_lm_head32,
                  (int) df2.has_draft_8x4, (int) df2.has_verify_8x4);
}

void qwen4exp::init_batch8_kernels(bool rebind_from_df2) {
    if (n_slots <= 1 || n_slots > 8 || !layered || !qsa_paged_layout || !nvfp4_head.ready ||
        !pool_gdn_state || !pool_gdn_conv || !pool_ple_state) {
        return;
    }
    // If already loaded, just refresh lm_head_w/s/s2 (and optional df2.v8_logits) views after df2 rebind!
    if (b8.ready) {
        if (rebind_from_df2) {
            if (b8.lm_w_slot  >= 0) b8.k_batch8.in[(size_t) b8.lm_w_slot]  = axera_io(nvfp4_head.lm_w,  nvfp4_head.lm_w_b);
            if (b8.lm_s_slot  >= 0) b8.k_batch8.in[(size_t) b8.lm_s_slot]  = axera_io(nvfp4_head.lm_s,  nvfp4_head.lm_s_b);
            if (b8.lm_s2_slot >= 0) b8.k_batch8.in[(size_t) b8.lm_s2_slot] = axera_io(nvfp4_head.lm_s2, nvfp4_head.lm_s2_b);
            if (b8.has_head8) {
                if (b8.h8_lm_w_slot  >= 0) b8.k_head8.in[(size_t) b8.h8_lm_w_slot]  = axera_io(nvfp4_head.lm_w,  nvfp4_head.lm_w_b);
                if (b8.h8_lm_s_slot  >= 0) b8.k_head8.in[(size_t) b8.h8_lm_s_slot]  = axera_io(nvfp4_head.lm_s,  nvfp4_head.lm_s_b);
                if (b8.h8_lm_s2_slot >= 0) b8.k_head8.in[(size_t) b8.h8_lm_s2_slot] = axera_io(nvfp4_head.lm_s2, nvfp4_head.lm_s2_b);
                if (df2.ready && df2.v8_logits && b8.h8_out_slot >= 0) {
                    b8.k_head8.out[(size_t) b8.h8_out_slot] = axera_io(df2.v8_logits, 8ULL * (size_t) vocab * sizeof(float));
                    b8.own_logits.reset();
                }
            }
        }
        return;
    }

    auto is_reg_file = [](const std::string & p) -> bool {
        struct stat st{};
        return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    };
    const char * mu_env = std::getenv("GGML_AXERA_Q4E_MU_KERNEL_DIR");
    const std::string mu_dir = (mu_env && *mu_env) ? std::string(mu_env) : std::string();
    const std::string base_dir = (df2.discovered && !df2.dir.empty()) ? df2.dir : man.dir;
    auto find_k = [&](const std::string & fname) -> std::string {
        if (!mu_dir.empty() && is_reg_file(mu_dir + "/" + fname)) {
            return mu_dir + "/" + fname;
        }
        for (const std::string & d : { man.dir, base_dir }) {
            if (!d.empty() && is_reg_file(d + "/" + fname)) {
                return d + "/" + fname;
            }
        }
        return {};
    };
    const std::string vsuf = "_v" + std::to_string(vocab) + ".axmodel";
    const std::string b8_path = find_k("dec_loop40_batch8" + vsuf);
    if (b8_path.empty()) {
        return;
    }

    struct arena_builder {
        size_t cur = 0;
        size_t add(size_t bytes) {
            const size_t off = cur;
            cur += (bytes + AXERA_ALIGNMENT - 1) & ~(AXERA_ALIGNMENT - 1);
            return off;
        }
    };

    b8.k_batch8.load(b8_path, "dec_loop40_batch8");
    {
        arena_builder ab;
        const size_t o_tok  = ab.add(8 * 2048 * 2);
        const size_t o_ple  = ab.add(8 * 2048 * 2);
        const size_t o_as   = ab.add(sizeof(int32_t));
        const size_t o_sids = ab.add(8 * sizeof(int32_t));
        const size_t o_sa   = ab.add(8 * sizeof(float));
        const size_t o_pos  = ab.add(8 * sizeof(int32_t));
        const size_t o_kvl  = ab.add(8 * sizeof(int32_t));
        const size_t o_cloc = ab.add(8 * 2 * sizeof(int32_t));
        const size_t o_pg   = ab.add(8 * 1024 * sizeof(int32_t));
        const size_t o_qc   = ab.add(8 * 32 * 2);
        const size_t o_qs   = ab.add(8 * 32 * 2);
        const size_t o_ic   = ab.add(8 * 32 * 2);
        const size_t o_is   = ab.add(8 * 32 * 2);
        b8.in_arena        = axera_cmm_alloc(ab.cur);
        b8.tok_embd        = axera_cmm_view(b8.in_arena.get(), o_tok,  8 * 2048 * 2);
        b8.ple_embd        = axera_cmm_view(b8.in_arena.get(), o_ple,  8 * 2048 * 2);
        b8.active_slots    = axera_cmm_view(b8.in_arena.get(), o_as,   sizeof(int32_t));
        b8.slot_ids        = axera_cmm_view(b8.in_arena.get(), o_sids, 8 * sizeof(int32_t));
        b8.state_active_f  = axera_cmm_view(b8.in_arena.get(), o_sa,   8 * sizeof(float));
        b8.positions       = axera_cmm_view(b8.in_arena.get(), o_pos,  8 * sizeof(int32_t));
        b8.kv_lengths      = axera_cmm_view(b8.in_arena.get(), o_kvl,  8 * sizeof(int32_t));
        b8.cache_locations = axera_cmm_view(b8.in_arena.get(), o_cloc, 8 * 2 * sizeof(int32_t));
        b8.pages           = axera_cmm_view(b8.in_arena.get(), o_pg,   8 * 1024 * sizeof(int32_t));
        b8.q_cos           = axera_cmm_view(b8.in_arena.get(), o_qc,   8 * 32 * 2);
        b8.q_sin           = axera_cmm_view(b8.in_arena.get(), o_qs,   8 * 32 * 2);
        b8.index_cos       = axera_cmm_view(b8.in_arena.get(), o_ic,   8 * 32 * 2);
        b8.index_sin       = axera_cmm_view(b8.in_arena.get(), o_is,   8 * 32 * 2);
    }
    {
        arena_builder ab;
        const size_t o_ids  = ab.add(8 * sizeof(int32_t));
        const size_t o_vals = ab.add(8 * sizeof(float));
        b8.out_arena   = axera_cmm_alloc(ab.cur);
        b8.argmax_ids  = axera_cmm_view(b8.out_arena.get(), o_ids,  8 * sizeof(int32_t));
        b8.argmax_vals = axera_cmm_view(b8.out_arena.get(), o_vals, 8 * sizeof(float));
    }
    b8.h_final = axera_cmm_alloc(8 * 2048 * 2);

    const uint64_t gs_b = state_dec_b.at("gdn_state");
    const uint64_t gc_b = state_dec_b.at("gdn_conv");
    const uint64_t pl_b = state_dec_b.at("ple_state");
    const std::map<std::string, std::pair<const axera_cmm *, uint64_t>> b8_in_map = {
        { "tok_embd_in",     { &b8.tok_embd,        8 * 2048 * 2 } },
        { "ple_embd",        { &b8.ple_embd,        8 * 2048 * 2 } },
        { "active_slots",    { &b8.active_slots,    4 } },
        { "slot_ids",        { &b8.slot_ids,        8 * 4 } },
        { "state_active_f",  { &b8.state_active_f,  8 * 4 } },
        { "positions",       { &b8.positions,       8 * 4 } },
        { "kv_lengths",      { &b8.kv_lengths,      8 * 4 } },
        { "cache_locations", { &b8.cache_locations, 8 * 2 * 4 } },
        { "pages",           { &b8.pages,           8 * 1024 * 4 } },
        { "q_cos",           { &b8.q_cos,           8 * 32 * 2 } },
        { "q_sin",           { &b8.q_sin,           8 * 32 * 2 } },
        { "index_cos",       { &b8.index_cos,       8 * 32 * 2 } },
        { "index_sin",       { &b8.index_sin,       8 * 32 * 2 } },
        { "gdn_state_pool",  { &pool_gdn_state,     8ULL * gs_b } },
        { "gdn_conv_pool",   { &pool_gdn_conv,      8ULL * gc_b } },
        { "ple_state_pool",  { &pool_ple_state,     8ULL * pl_b } },
        { "qsa_cache",       { &state_dec.at("qsa_cache"),       10240ULL * 2 * 256 * 2 * 256 * 2 } },
        { "qsa_index_cache", { &state_dec.at("qsa_index_cache"), 10240ULL * 64 * 128 * 2 } },
        { "qsa_raw_tail",    { &state_dec.at("qsa_raw_tail"),    10240ULL * 4 * 128 * 2 } },
    };
    bool ok = true;
    for (AX_U32 i = 0; i < b8.k_batch8.info->nInputSize; ++i) {
        const std::string n = b8.k_batch8.info->pInputs[i].pName;
        const std::string cn = df2_canonical_bank_name(n);
        if (b8_in_map.count(n)) {
            const auto & e = b8_in_map.at(n);
            b8.k_batch8.in[i] = axera_io(*e.first, e.second);
        } else if (n == "lm_head_w") {
            b8.k_batch8.in[i] = axera_io(nvfp4_head.lm_w, nvfp4_head.lm_w_b);
            b8.lm_w_slot = (int) i;
        } else if (n == "lm_head_s") {
            b8.k_batch8.in[i] = axera_io(nvfp4_head.lm_s, nvfp4_head.lm_s_b);
            b8.lm_s_slot = (int) i;
        } else if (n == "lm_head_s2") {
            b8.k_batch8.in[i] = axera_io(nvfp4_head.lm_s2, nvfp4_head.lm_s2_b);
            b8.lm_s2_slot = (int) i;
        } else if (weights.count(cn)) {
            b8.k_batch8.in[i] = axera_io(weights.at(cn), weight_bytes.at(cn));
        } else {
            GGML_LOG_WARN("axera qwen4exp: unbound dec_loop40_batch8 input %s (canon %s); disabling batch8\n",
                          n.c_str(), cn.c_str());
            ok = false;
            break;
        }
    }
    for (AX_U32 i = 0; ok && i < b8.k_batch8.info->nOutputSize; ++i) {
        const std::string n = b8.k_batch8.info->pOutputs[i].pName;
        if      (n == "argmax_ids_out")  b8.k_batch8.out[i] = axera_io(b8.argmax_ids,  8 * 4);
        else if (n == "argmax_vals_out") b8.k_batch8.out[i] = axera_io(b8.argmax_vals, 8 * 4);
        else if (n == "h_final_out")     b8.k_batch8.out[i] = axera_io(b8.h_final,     8 * 2048 * 2);
        else {
            GGML_LOG_WARN("axera qwen4exp: unbound dec_loop40_batch8 output %s; disabling batch8\n", n.c_str());
            ok = false;
        }
    }
    if (!ok) {
        b8.k_batch8.destroy();
        return;
    }

    // Optional 8-row NVFP4 LM Head for non-greedy / grammar dec_loop40_batch8
    const std::string h8_path = find_k("qwen4_lm_head8" + vsuf);
    if (!h8_path.empty()) {
        b8.k_head8.load(h8_path, "batch8_lm_head8");
        bool hok = true;
        for (AX_U32 i = 0; i < b8.k_head8.info->nInputSize; ++i) {
            const std::string n = b8.k_head8.info->pInputs[i].pName;
            if (n == "h_final_in") {
                b8.k_head8.in[i] = axera_io(b8.h_final, 8 * 2048 * 2);
            } else if (n == "lm_head_w") {
                b8.k_head8.in[i] = axera_io(nvfp4_head.lm_w, nvfp4_head.lm_w_b);
                b8.h8_lm_w_slot = (int) i;
            } else if (n == "lm_head_s") {
                b8.k_head8.in[i] = axera_io(nvfp4_head.lm_s, nvfp4_head.lm_s_b);
                b8.h8_lm_s_slot = (int) i;
            } else if (n == "lm_head_s2") {
                b8.k_head8.in[i] = axera_io(nvfp4_head.lm_s2, nvfp4_head.lm_s2_b);
                b8.h8_lm_s2_slot = (int) i;
            } else {
                hok = false;
                break;
            }
        }
        if (hok && b8.k_head8.info->nOutputSize == 1) {
            b8.h8_out_slot = 0;
            if (df2.ready && df2.v8_logits) {
                b8.k_head8.out[0] = axera_io(df2.v8_logits, 8ULL * (size_t) vocab * sizeof(float));
            }
            b8.has_head8 = true;
        } else {
            b8.k_head8.destroy();
        }
    }

    b8.ready = true;
    GGML_LOG_INFO("axera qwen4exp: multi-slot dec_loop40_batch8 enabled (%s, head8=%d)\n",
                  b8_path.c_str(), (int) b8.has_head8);
}

void qwen4exp::reset_df2_state() {
    df2.kv_ring.reset();
    df2.out_slot            = 0;
    df2.prev_slot           = 1;
    df2.pending_nprev       = 0;
    df2.pending_prev_c0     = 0;
    df2.last_v8_rows        = 0;
    df2.accept_ctx_n        = 0;
    df2.defer_commit_valid  = false;
    df2.use_cpu_v8_out      = false;
    df2.last_anchor_id      = -1;
    df2.tok_embd_preloaded  = false;
    df2.ple_embd_preloaded  = false;
    df2.tail_ctx_pos.clear();
    df2.tail_ctx_raw.clear();
}

void qwen4exp::df2_trim_from(int32_t pos_from) {
    df2.kv_ring.invalidate_from(pos_from);
    int keep_acc = 0;
    for (int i = 0; i < df2.accept_ctx_n; ++i) {
        if (df2.accept_ctx_pos[(size_t) i] < pos_from) {
            if (keep_acc != i) {
                df2.accept_ctx_pos[(size_t) keep_acc] = df2.accept_ctx_pos[(size_t) i];
                std::memcpy(df2.accept_ctx_raw.data() + (size_t) keep_acc * (size_t) hidden,
                            df2.accept_ctx_raw.data() + (size_t) i * (size_t) hidden,
                            (size_t) hidden * sizeof(uint16_t));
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
                std::memcpy(df2.tail_ctx_raw.data() + keep_tail * (size_t) hidden,
                            df2.tail_ctx_raw.data() + i * (size_t) hidden,
                            (size_t) hidden * sizeof(uint16_t));
            }
            ++keep_tail;
        }
    }
    df2.tail_ctx_pos.resize(keep_tail);
    df2.tail_ctx_raw.resize(keep_tail * (size_t) hidden);
}

void qwen4exp::df2_promote_accept_to_tail() {
    if (df2.accept_ctx_n <= 0) {
        return;
    }
    const size_t old_n = df2.tail_ctx_pos.size();
    const size_t add_n = (size_t) df2.accept_ctx_n;
    df2.tail_ctx_pos.resize(old_n + add_n);
    df2.tail_ctx_raw.resize((old_n + add_n) * (size_t) hidden);
    for (size_t i = 0; i < add_n; ++i) {
        df2.tail_ctx_pos[old_n + i] = df2.accept_ctx_pos[i];
    }
    std::memcpy(df2.tail_ctx_raw.data() + old_n * (size_t) hidden,
                df2.accept_ctx_raw.data(),
                add_n * (size_t) hidden * sizeof(uint16_t));
    df2.accept_ctx_n = 0;
}

void qwen4exp::flush_df2_gdn_deltas() {
    if (!df2.ready || df2.pending_nprev <= 0) {
        return;
    }
    axera_timer t("qwen4exp df2_flush_gdn_deltas");
    const int nprev = df2.pending_nprev;
    const bool sa   = df2.pending_prev_c0 > 0;
    const int ps    = df2.prev_slot;
    const axera_cmm & c_gs = state_dec.at("gdn_state");
    const axera_cmm & c_gc = state_dec.at("gdn_conv");
    const size_t gs_b = state_dec_b.at("gdn_state");
    const size_t gc_b = state_dec_b.at("gdn_conv");
    invalidate_range(c_gs, c_gs->vir, gs_b);
    invalidate_range(c_gc, c_gc->vir, gc_b);
    invalidate_range(df2.delta_k[ps],    df2.delta_k[ps]->vir,    30ULL * 32 * 8 * 128 * 2);
    invalidate_range(df2.delta_u[ps],    df2.delta_u[ps]->vir,    30ULL * 32 * 8 * 128 * 4);
    invalidate_range(df2.delta_g[ps],    df2.delta_g[ps]->vir,    30ULL * 32 * 8 * 4);
    invalidate_range(df2.delta_conv[ps], df2.delta_conv[ps]->vir, 30ULL * 8 * 8192 * 2);

    float * gs_ptr       = (float *) c_gs->vir;
    uint16_t * gc_ptr    = (uint16_t *) c_gc->vir;
    const uint16_t * dk  = (const uint16_t *) df2.delta_k[ps]->vir;
    const float * du     = (const float *) df2.delta_u[ps]->vir;
    const float * dg     = (const float *) df2.delta_g[ps]->vir;
    const uint16_t * dc  = (const uint16_t *) df2.delta_conv[ps]->vir;

    axera_host_pool().run(qwen4exp_dflash2::DF2_GDN_LAYERS, [&](int64_t gi) {
        qwen4exp_dflash2::dflash2_materialize_gdn_layer((int) gi, nprev, sa, gs_ptr, gc_ptr, dk, du, dg, dc);
    });
    flush_range(c_gs, c_gs->vir, gs_b);
    flush_range(c_gc, c_gc->vir, gc_b);
    df2.pending_nprev = 0;
}

void qwen4exp::run_df2_tap_prefill_page(const std::array<std::vector<uint16_t>, 5> & taps,
                                        const int32_t * page_pos, const uint8_t * page_valid) {
    if (!df2.ready) {
        return;
    }
    int n_valid = 0;
    int32_t * slots = (int32_t *) df2.ctx_pre_slots->vir;
    int32_t rope_pos[PREFILL_ROWS];
    for (int r = 0; r < PREFILL_ROWS; ++r) {
        if (page_valid[r] && page_pos[r] >= 0) {
            const int32_t sl = qwen4exp_dflash2::dflash2_kv_ring::slot_of(page_pos[r]);
            slots[r]    = sl;
            rope_pos[r] = page_pos[r];
            ++n_valid;
        } else {
            slots[r]    = qwen4exp_dflash2::DF2_KV_SLOTS + (r / 64);
            rope_pos[r] = 0;
        }
    }
    if (n_valid == 0) {
        return;
    }
    uint16_t * dst = (uint16_t *) df2.tap_pre_in->vir;
    const size_t plane_elems = (size_t) PREFILL_ROWS * (size_t) hidden;
    for (int k = 0; k < 5; ++k) {
        GGML_ASSERT(taps[(size_t) k].size() == plane_elems);
        std::memcpy(dst + (size_t) k * plane_elems, taps[(size_t) k].data(), plane_elems * sizeof(uint16_t));
    }
    flush_range(df2.tap_pre_in, df2.tap_pre_in->vir, 5 * plane_elems * sizeof(uint16_t));
    flush_range(df2.ctx_pre_slots, slots, PREFILL_ROWS * sizeof(int32_t));
    qwen4exp_dflash2::dflash2_fill_rope_128(rope_pos, PREFILL_ROWS, df2.rope_theta,
                                            (uint16_t *) df2.ctx_pre_cos->vir,
                                            (uint16_t *) df2.ctx_pre_sin->vir);
    flush_range(df2.ctx_pre_cos, df2.ctx_pre_cos->vir, PREFILL_ROWS * 128 * sizeof(uint16_t));
    flush_range(df2.ctx_pre_sin, df2.ctx_pre_sin->vir, PREFILL_ROWS * 128 * sizeof(uint16_t));

    df2.k_tap_prefill.run("qwen4exp df2_tap_prefill");
    for (int r = 0; r < PREFILL_ROWS; ++r) {
        if (page_valid[r] && page_pos[r] >= 0) {
            df2.kv_ring.record(slots[r], page_pos[r]);
        }
    }
}

void qwen4exp::flush_df2_tail_ctx() {
    if (!df2.ready || df2.tail_ctx_pos.empty()) {
        return;
    }
    const size_t total = df2.tail_ctx_pos.size();
    const size_t start = total > (size_t) qwen4exp_dflash2::DF2_KV_SLOTS
        ? total - (size_t) qwen4exp_dflash2::DF2_KV_SLOTS : 0;
    for (size_t off = start; off < total; off += PREFILL_ROWS) {
        const size_t n = std::min<size_t>(PREFILL_ROWS, total - off);
        uint16_t * raw_dst = (uint16_t *) df2.ctx_pre_raw->vir;
        std::memcpy(raw_dst, df2.tail_ctx_raw.data() + off * (size_t) hidden,
                    n * (size_t) hidden * sizeof(uint16_t));
        if (n < PREFILL_ROWS) {
            std::memset(raw_dst + n * (size_t) hidden, 0,
                        (PREFILL_ROWS - n) * (size_t) hidden * sizeof(uint16_t));
        }
        flush_range(df2.ctx_pre_raw, raw_dst, PREFILL_ROWS * (size_t) hidden * sizeof(uint16_t));

        int32_t * slots = (int32_t *) df2.ctx_pre_slots->vir;
        int32_t rope_pos[PREFILL_ROWS];
        for (size_t r = 0; r < PREFILL_ROWS; ++r) {
            if (r < n && df2.tail_ctx_pos[off + r] >= 0) {
                slots[r]    = qwen4exp_dflash2::dflash2_kv_ring::slot_of(df2.tail_ctx_pos[off + r]);
                rope_pos[r] = df2.tail_ctx_pos[off + r];
            } else {
                slots[r]    = qwen4exp_dflash2::DF2_KV_SLOTS + (int32_t) (r / 64);
                rope_pos[r] = 0;
            }
        }
        flush_range(df2.ctx_pre_slots, slots, PREFILL_ROWS * sizeof(int32_t));
        qwen4exp_dflash2::dflash2_fill_rope_128(rope_pos, PREFILL_ROWS, df2.rope_theta,
                                                (uint16_t *) df2.ctx_pre_cos->vir,
                                                (uint16_t *) df2.ctx_pre_sin->vir);
        flush_range(df2.ctx_pre_cos, df2.ctx_pre_cos->vir, PREFILL_ROWS * 128 * sizeof(uint16_t));
        flush_range(df2.ctx_pre_sin, df2.ctx_pre_sin->vir, PREFILL_ROWS * 128 * sizeof(uint16_t));

        df2.k_ctx_prefill.run("qwen4exp df2_ctx_prefill");
        for (size_t r = 0; r < n; ++r) {
            if (df2.tail_ctx_pos[off + r] >= 0) {
                df2.kv_ring.record(slots[r], df2.tail_ctx_pos[off + r]);
            }
        }
    }
    df2.tail_ctx_pos.clear();
    df2.tail_ctx_raw.clear();
}

void qwen4exp::commit_df2_cmm(int64_t next_c0, int accept_row) {
    GGML_ASSERT(accept_row >= 0 && accept_row < 8);
    const int n_acc = accept_row + 1;

    // 1) Resolve PLE & QSA tail sources (CPU shadow buffer from verify_4x8 OR NPU CMM from verify8)
    const uint16_t * ple_src  = nullptr;
    const uint16_t * tail_src = nullptr;
    if (df2.use_cpu_v8_out) {
        ple_src  = df2.cpu_ple_norm.data();
        tail_src = df2.cpu_qsa_tail_rows.data();
    } else {
        invalidate_range(df2.v8_commit_arena, df2.v8_commit_arena->vir, df2.v8_commit_arena->size);
        ple_src  = (const uint16_t *) df2.v8_ple_norm->vir;
        tail_src = (const uint16_t *) df2.v8_qsa_tail_rows->vir;
    }

    // 2) Shift 9-row BF16 PLE history on CPU (144 KB)
    const axera_cmm & c_ple = state_dec.at("ple_state");
    const size_t ple_b = state_dec_b.at("ple_state");
    invalidate_range(c_ple, c_ple->vir, ple_b);
    qwen4exp_dflash2::dflash2_commit_ple_state((uint16_t *) c_ple->vir, ple_src, n_acc);
    flush_range(c_ple, c_ple->vir, ple_b);

    // 3) Commit QSA indexer 4-slot raw tail for next_c0's page (10 KB)
    const int64_t dst_page = next_c0 / PAGE;
    if (dst_page >= 0 && dst_page < pages_dec &&
        (n_slots <= 1 || dst_page < (int64_t) cur_phys_pages.size())) {
        const int32_t phys_page = slot_phys_page(dst_page);
        constexpr size_t TAIL_ROW_B = 10ULL * 4 * 128 * sizeof(uint16_t);
        const axera_cmm & c_tail = state_dec.at("qsa_raw_tail");
        uint8_t * dst_ptr = (uint8_t *) c_tail->vir + (size_t) phys_page * TAIL_ROW_B;
        if (next_c0 % PAGE == 0) {
            std::memset(dst_ptr, 0, TAIL_ROW_B);
        } else {
            const size_t src_off = (size_t) accept_row * TAIL_ROW_B;
            std::memcpy(dst_ptr, (const uint8_t *) tail_src + src_off, TAIL_ROW_B);
        }
        flush_range(c_tail, dst_ptr, TAIL_ROW_B);
    }
}

void qwen4exp::commit_df2_batch_job(const df2_state::commit_batch_job & job) {
    GGML_ASSERT(job.accept_row >= 0 && job.accept_row < 8 && job.ple_state && job.ple_src && job.tail_src);
    const int n_acc = job.accept_row + 1;
    if (!job.use_cpu && job.commit_arena) {
        invalidate_range(*job.commit_arena, (*job.commit_arena)->vir, (*job.commit_arena)->size);
    }
    const size_t ple_b = state_dec_b.at("ple_state");
    invalidate_range(*job.ple_state, (*job.ple_state)->vir, ple_b);
    qwen4exp_dflash2::dflash2_commit_ple_state((uint16_t *) (*job.ple_state)->vir, job.ple_src, n_acc);
    flush_range(*job.ple_state, (*job.ple_state)->vir, ple_b);

    if (job.phys_page >= 0) {
        constexpr size_t TAIL_ROW_B = 10ULL * 4 * 128 * sizeof(uint16_t);
        const axera_cmm & c_tail = state_dec.at("qsa_raw_tail");
        uint8_t * dst_ptr = (uint8_t *) c_tail->vir + (size_t) job.phys_page * TAIL_ROW_B;
        if (job.next_c0 % PAGE == 0) {
            std::memset(dst_ptr, 0, TAIL_ROW_B);
        } else {
            const size_t src_off = (size_t) job.accept_row * TAIL_ROW_B;
            std::memcpy(dst_ptr, (const uint8_t *) job.tail_src + src_off, TAIL_ROW_B);
        }
        flush_range(c_tail, dst_ptr, TAIL_ROW_B);
    }
}

void qwen4exp::df2_start_commit_async(int64_t next_c0, int accept_row) {
    {
        std::lock_guard<std::mutex> lk(df2.commit_mu);
        df2.commit_batch_n        = 0;
        df2.commit_job_next_c0    = next_c0;
        df2.commit_job_accept_row = accept_row;
        df2.commit_busy           = true;
    }
    df2.commit_cv.notify_one();
}

void qwen4exp::df2_start_commit_batch_async(const df2_state::commit_batch_job * jobs, int n) {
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

void qwen4exp::df2_wait_commit_async() {
    std::unique_lock<std::mutex> lk(df2.commit_mu);
    df2.commit_cv.wait(lk, [&] { return !df2.commit_busy; });
}

void qwen4exp::commit_df2_row(int64_t next_c0, int accept_row, int64_t round_c0) {
    GGML_ASSERT(accept_row >= 0 && accept_row < 8);
    const int n_acc = accept_row + 1;
    commit_df2_cmm(next_c0, accept_row);

    // Buffer GDN rank-1 deltas for on-chip materialization on the next Verify8 call!
    df2.pending_nprev   = n_acc;
    df2.pending_prev_c0 = round_c0;
    df2.prev_slot       = df2.out_slot;
    df2.out_slot        = 1 - df2.out_slot;
}

void qwen4exp::run_df2_verify8(int64_t c0, int src_row, int n_valid, const int32_t * positions,
                               const int32_t * pos4, bool mrope, bool set_pending,
                               const int * graph_to_out, ggml_tensor * logits,
                               multi_argmax_sink * argmax_sink) {
    GGML_ASSERT(df2.ready && n_valid >= 1 && n_valid <= 8);
    df2.defer_commit_valid = false;
    if (state_owner == state_side::prefill) {
        copy_prefill_to_decode(true);
    }
    state_owner = state_side::decode;

    // 1) Pack tok_embd_in [8, 2048] BF16 and ple_embd [1, 8, 2048] BF16 (skip when preloaded directly!)
    uint16_t * tok_dst = (uint16_t *) df2.v8_tok_embd->vir;
    uint16_t * ple_dst = (uint16_t *) df2.v8_ple_embd->vir;
    const size_t xb_row_elems = (size_t) branches * (size_t) hidden;
    const bool tok_preloaded = df2.tok_embd_preloaded && src_row == 0;
    const bool ple_preloaded = df2.ple_embd_preloaded && src_row == 0;
    df2.tok_embd_preloaded = false;
    df2.ple_embd_preloaded = false;
    if (!tok_preloaded || !ple_preloaded) {
        for (int r = 0; r < 8; ++r) {
            if (r < n_valid) {
                const int sr = src_row + r;
                if (!tok_preloaded) {
                    if (xb_direct_f32) {
                        const float * fsrc = (const float *) layered_rt.res[0]->vir + (size_t) sr * xb_row_elems;
                        ggml_fp32_to_bf16_row(fsrc, (ggml_bf16_t *) (tok_dst + (size_t) r * (size_t) hidden), hidden);
                    } else {
                        const ggml_bf16_t * bsrc = xb.data() + (size_t) sr * xb_row_elems;
                        std::memcpy(tok_dst + (size_t) r * (size_t) hidden, bsrc, (size_t) hidden * sizeof(uint16_t));
                    }
                }
                if (!ple_preloaded) {
                    if (!ngram_deferred && (size_t) (sr + 1) * (size_t) hidden <= pleb.size()) {
                        std::memcpy(ple_dst + (size_t) r * (size_t) hidden,
                                    pleb.data() + (size_t) sr * (size_t) hidden,
                                    (size_t) hidden * sizeof(uint16_t));
                    } else {
                        std::memset(ple_dst + (size_t) r * (size_t) hidden, 0, (size_t) hidden * sizeof(uint16_t));
                    }
                }
            } else {
                if (!tok_preloaded) {
                    std::memset(tok_dst + (size_t) r * (size_t) hidden, 0, (size_t) hidden * sizeof(uint16_t));
                }
                if (!ple_preloaded) {
                    std::memset(ple_dst + (size_t) r * (size_t) hidden, 0, (size_t) hidden * sizeof(uint16_t));
                }
            }
        }
    }

    // 2) Pack runtime scalars & positions
    const int32_t nprev_val = df2.pending_nprev;
    const float sa_val = ((nprev_val > 0 ? df2.pending_prev_c0 : c0) > 0) ? 1.0f : 0.0f;
    const int32_t vr_val = n_valid;
    const int32_t kvl_val = (int32_t) (c0 + n_valid);
    const int32_t cloc[2] = { (int32_t) (c0 / PAGE), (int32_t) (c0 % PAGE) };
    const int32_t cbb = (int32_t) std::max<int64_t>(c0 / index_compress - 1, 0);

    *(int32_t *) df2.v8_nprev_i->vir        = nprev_val;
    *(float *)   df2.v8_state_active_f->vir = sa_val;
    *(int32_t *) df2.v8_verify_rows->vir    = vr_val;
    *(int32_t *) df2.v8_kv_length->vir      = kvl_val;
    std::memcpy(df2.v8_cache_location->vir, cloc, sizeof(cloc));
    *(int32_t *) df2.v8_cos_block_base->vir = cbb;

    int32_t * pos_dst = (int32_t *) df2.v8_positions->vir;
    for (int r = 0; r < 8; ++r) {
        pos_dst[r] = (int32_t) (c0 + r);
    }

    // 3) Fill QSA RoPE q_cos/q_sin [8, 32] BF16 & index_cos/index_sin [4, 32] BF16 (supports M-RoPE!)
    ggml_bf16_t * qc = (ggml_bf16_t *) df2.v8_q_cos->vir;
    ggml_bf16_t * qs = (ggml_bf16_t *) df2.v8_q_sin->vir;
    for (int r = 0; r < 8; ++r) {
        const int rr = std::min(r, n_valid - 1);
        for (int j = 0; j < rotary; ++j) {
            const int64_t a = (mrope && pos4) ? (int64_t) pos4[(size_t) rr * 4 + (size_t) (j % 3)]
                                              : (int64_t) positions[rr];
            const int64_t ac = std::min(std::max<int64_t>(a, 0), context - 1);
            qc[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_cos[(size_t) ac * (size_t) rotary + (size_t) j]);
            qs[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_sin[(size_t) ac * (size_t) rotary + (size_t) j]);
        }
    }

    ggml_bf16_t * ic = (ggml_bf16_t *) df2.v8_index_cos->vir;
    ggml_bf16_t * is = (ggml_bf16_t *) df2.v8_index_sin->vir;
    for (int r = 0; r < 4; ++r) {
        const int64_t a = std::min<int64_t>((int64_t) index_compress * ((int64_t) cbb + r), context - 1);
        for (int j = 0; j < rotary; ++j) {
            const int64_t pa = (mrope && pos4) ? (int64_t) pos_at(a, j % 3, pos4, c0, n_valid) : a;
            const int64_t ac = std::min(std::max<int64_t>(pa, 0), context - 1);
            ic[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_cos[(size_t) ac * (size_t) rotary + (size_t) j]);
            is[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_sin[(size_t) ac * (size_t) rotary + (size_t) j]);
        }
    }
    // Single coalesced flush for all 13 Verify8 dynamic inputs!
    flush_range(df2.v8_in_arena, df2.v8_in_arena->vir, df2.v8_in_arena->size);

    // 4) Refresh live GDN pointers (in case MTP ever swapped them) and run fused 40L Verify8!
    const int os = df2.out_slot;
    if (df2.v8_slot_gdn_state >= 0) {
        const auto & c = state_dec.at("gdn_state");
        df2.v8_in[os][(size_t) df2.v8_slot_gdn_state].phyAddr  = c->phy;
        df2.v8_in[os][(size_t) df2.v8_slot_gdn_state].pVirAddr = c->vir;
    }
    if (df2.v8_slot_gdn_conv >= 0) {
        const auto & c = state_dec.at("gdn_conv");
        df2.v8_in[os][(size_t) df2.v8_slot_gdn_conv].phyAddr  = c->phy;
        df2.v8_in[os][(size_t) df2.v8_slot_gdn_conv].pVirAddr = c->vir;
    }
    df2.use_cpu_v8_out = false;
    df2.k_verify8.run_with(df2.v8_in[os], df2.v8_out[os], "qwen4exp df2_verify8");
    df2.pending_nprev = 0;

    // Single coalesced invalidate for argmax_ids + argmax_vals + ctx_raw!
    invalidate_range(df2.v8_out_fast_arena, df2.v8_out_fast_arena->vir, df2.v8_out_fast_arena->size);

    // Record logical positions of this Verify8 batch
    df2.last_v8_rows = n_valid;
    for (int r = 0; r < n_valid; ++r) {
        df2.last_v8_pos[(size_t) r] = (mrope && pos4) ? pos4[(size_t) r * 4] : positions[r];
    }

    // 5) Publish outputs (0-overhead argmax fast-path for greedy; 1.45ms NVFP4 lm_head8 for non-greedy!)
    if (graph_to_out && logits) {
        int src_rows[8];
        int dst_rows[8];
        int pub_n = 0;
        for (int i = 0; i < n_valid; ++i) {
            if (graph_to_out[i] >= 0) {
                src_rows[pub_n] = i;
                dst_rows[pub_n] = graph_to_out[i];
                ++pub_n;
            }
        }
        if (pub_n > 0) {
            bool fast_published = false;
            if (axera::argmax_wanted()) {
                const int32_t * raw_ids  = (const int32_t *) df2.v8_argmax_ids->vir;
                const float   * raw_vals = (const float *)   df2.v8_argmax_vals->vir;
                int32_t pids[8];
                float   pvals[8];
                for (int i = 0; i < pub_n; ++i) {
                    pids[i]  = raw_ids[src_rows[i]];
                    pvals[i] = raw_vals[src_rows[i]];
                }
                if (argmax_sink && argmax_sink->active && argmax_sink->all_ok) {
                    if (axera::argmax_can_publish(pids, pub_n)) {
                        for (int i = 0; i < pub_n; ++i) {
                            const int dr = dst_rows[i];
                            argmax_sink->pids[(size_t) dr]  = pids[i];
                            argmax_sink->pvals[(size_t) dr] = pvals[i];
                            ++argmax_sink->filled;
                            float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                            if (pids[i] >= 0 && pids[i] < vocab) {
                                d[pids[i]] = pvals[i];
                            }
                        }
                        fast_published = true;
                    } else {
                        argmax_sink->all_ok = false;
                    }
                } else if (!argmax_sink) {
                    bool dst_seq = true;
                    for (int i = 0; i < pub_n; ++i) {
                        if (dst_rows[i] != i) {
                            dst_seq = false;
                            break;
                        }
                    }
                    if (dst_seq) {
                        axera_timer pub_t("qwen4exp df2_publish_argmax");
                        if (axera::argmax_publish(pids, pvals, pub_n, logits->data, (size_t) logits->nb[1])) {
                            for (int i = 0; i < pub_n; ++i) {
                                float * d = (float *) ((char *) logits->data + (size_t) dst_rows[i] * logits->nb[1]);
                                if (pids[i] >= 0 && pids[i] < vocab) {
                                    d[pids[i]] = pvals[i];
                                }
                            }
                            if (ggml_backend_buffer_is_axera(logits->buffer)) {
                                auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                                ctx->clean_p     = logits->data;
                                ctx->clean_n     = (size_t) pub_n * (size_t) logits->nb[1];
                                ctx->clean_epoch = axera_graph_epoch;
                            }
                            fast_published = true;
                        }
                    }
                }
            }
            if (!fast_published) {
                if (argmax_sink) {
                    argmax_sink->all_ok = false;
                }
                df2.k_lm_head8.run("qwen4exp df2_lm_head8");
                publish_many(df2.v8_logits, src_rows, dst_rows, pub_n, logits, c0);
            }
        }
    }

    // 6) Either mark speculative pending (for verify_rewind / overlapped draft commit) OR immediately commit + record tail ctx_raw
    if (set_pending) {
        ver_c0         = c0;
        ver_pos0       = (mrope && pos4) ? (int64_t) pos4[0] : (int64_t) positions[0];
        ver_rows       = n_valid;
        ver_pending    = true;
        ver_fused_mode = false;
        ver_df2_mode   = true;
    } else {
        commit_df2_row(c0 + n_valid, n_valid - 1, c0);
        if (!warmup_active()) {
            const size_t ctx_b = (size_t) n_valid * (size_t) hidden * sizeof(uint16_t);
            const size_t old_n = df2.tail_ctx_pos.size();
            df2.tail_ctx_pos.resize(old_n + (size_t) n_valid);
            df2.tail_ctx_raw.resize((old_n + (size_t) n_valid) * (size_t) hidden);
            for (int r = 0; r < n_valid; ++r) {
                df2.tail_ctx_pos[old_n + (size_t) r] = df2.last_v8_pos[(size_t) r];
            }
            std::memcpy(df2.tail_ctx_raw.data() + old_n * (size_t) hidden, df2.v8_ctx_raw->vir, ctx_b);
            if (df2.tail_ctx_pos.size() >= PREFILL_ROWS) {
                flush_df2_tail_ctx();
            }
        }
    }
}

void qwen4exp::df2_notify_accept(int n_accepted_total, int32_t next_pos) {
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
    const size_t bytes = (size_t) n_acc * (size_t) hidden * sizeof(uint16_t);
    // v8_out_fast_arena (including v8_ctx_raw) was already invalidated right after Verify8;
    // when populated by verify_4x8, cpu_ctx_raw holds this slot's slice in cached RAM.
    const uint16_t * ctx_src = df2.use_cpu_v8_out ? df2.cpu_ctx_raw.data() : (const uint16_t *) df2.v8_ctx_raw->vir;
    std::memcpy(df2.accept_ctx_raw.data(), ctx_src, bytes);
    for (int i = 0; i < n_acc; ++i) {
        df2.accept_ctx_pos[(size_t) i] = df2.last_v8_pos[(size_t) i];
    }
    df2.accept_ctx_n = n_acc;

    if (ver_pending && ver_df2_mode && n_acc >= 1 && n_acc <= ver_rows &&
        ver_pos0 + n_acc == next_pos) {
        df2.defer_commit_valid      = true;
        df2.defer_commit_next_c0    = ver_c0 + n_acc;
        df2.defer_commit_accept_row = n_acc - 1;
        df2.defer_commit_round_c0   = ver_c0;
        df2.defer_commit_next_pos   = next_pos;
    } else {
        df2.defer_commit_valid = false;
    }
}

void qwen4exp::df2_notify_reset(int32_t pos_from) {
    if (!df2.ready) {
        return;
    }
    df2.defer_commit_valid = false;
    if (pos_from <= 0) {
        df2.kv_ring.reset();
        df2.accept_ctx_n = 0;
        df2.tail_ctx_pos.clear();
        df2.tail_ctx_raw.clear();
    } else {
        df2_trim_from(pos_from);
    }
}

int qwen4exp::run_df2_draft_direct(int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min, int32_t * out_ids) {
    if (!df2.active || !inited || !tok_data) {
        return -1;
    }
    if (!df2.ready) {
        ensure_df2_ready();
        if (!df2.ready) {
            return -1;
        }
    }
    const int want = std::min(std::max(0, n_max), qwen4exp_dflash2::DF2_DRAFT_MAX);
    if (want == 0 || !out_ids) {
        return 0;
    }

    // 1) Trim any stale future positions and flush accumulated prompt/tail ctx rows to Draft KV
    df2_trim_from(anchor_pos);
    flush_df2_tail_ctx();

    // 2) Prepare noise_embd row 0 ONLY (rows 1..7 hold permanent mask_embd_bf16 pre-filled at init!)
    uint16_t * n_dst = (uint16_t *) df2.noise_embd->vir;
    const int32_t safe_anchor = (anchor_id >= 0 && anchor_id < tok_table->ne[1]) ? anchor_id : 0;
    q8_row(tok_data + (size_t) safe_anchor * tok_row_bytes, hidden, (ggml_bf16_t *) n_dst);
    df2.last_anchor_id = safe_anchor;

    // 3) Prepare fused ctx_raw [8, 2048], ctx_slots [8], ctx_pos [8] from newly accepted rows
    const int n_ctx = std::min(df2.accept_ctx_n, 8);
    uint16_t * c_dst = (uint16_t *) df2.ctx_raw_in->vir;
    int32_t  * c_sl  = (int32_t *)  df2.ctx_slots->vir;
    int32_t  * c_pos = (int32_t *)  df2.ctx_pos->vir;
    int32_t  ctx_rope_pos[8];
    if (n_ctx > 0) {
        std::memcpy(c_dst, df2.accept_ctx_raw.data(), (size_t) n_ctx * (size_t) hidden * sizeof(uint16_t));
    }
    if (n_ctx < 8) {
        std::memset(c_dst + (size_t) n_ctx * (size_t) hidden, 0,
                    (size_t) (8 - n_ctx) * (size_t) hidden * sizeof(uint16_t));
    }
    for (int r = 0; r < 8; ++r) {
        if (r < n_ctx && df2.accept_ctx_pos[(size_t) r] >= 0) {
            const int32_t p = df2.accept_ctx_pos[(size_t) r];
            const int32_t sl = qwen4exp_dflash2::dflash2_kv_ring::slot_of(p);
            c_sl[r]         = sl;
            c_pos[r]        = p;
            ctx_rope_pos[r] = p;
            // Clear colliding historical ring slot before reading so historical loop never double-attends
            df2.kv_ring.pos[(size_t) sl] = -1;
        } else {
            c_sl[r]         = qwen4exp_dflash2::DF2_KV_SLOTS;  // 2048 sink
            c_pos[r]        = -1;
            ctx_rope_pos[r] = 0;
        }
    }

    // 4) Prepare noise_pos [8], kv_pos [2048], kv_tiles_active [1], RoPE cos/sin
    int32_t * n_pos = (int32_t *) df2.noise_pos->vir;
    for (int r = 0; r < 8; ++r) {
        n_pos[r] = anchor_pos + r;
    }

    std::memcpy(df2.kv_pos->vir, df2.kv_ring.pos.data(),
                qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));

    const int32_t n_tiles = df2.kv_ring.active_tiles();
    *(int32_t *) df2.kv_tiles_active->vir = n_tiles;

    qwen4exp_dflash2::dflash2_fill_rope_128(ctx_rope_pos, 8, df2.rope_theta,
                                            (uint16_t *) df2.ctx_cos->vir,
                                            (uint16_t *) df2.ctx_sin->vir);
    qwen4exp_dflash2::dflash2_fill_rope_128(n_pos, 8, df2.rope_theta,
                                            (uint16_t *) df2.noise_cos->vir,
                                            (uint16_t *) df2.noise_sin->vir);

    // Single coalesced flush for all draft inputs + row 0 of noise_embd!
    flush_range(df2.draft_in_arena, df2.draft_in_arena->vir, df2.draft_in_flush_bytes);

    // 5) Overlap previous round's ple_state (144 KB) + qsa_raw_tail (10 KB) commit behind 3.2 ms k_draft!
    const bool overlap_on = [] {
        const char * e = std::getenv("GGML_AXERA_DFLASH_OVERLAP");
        return !e || !*e || std::atoi(e) != 0;
    }();
    const bool do_overlap = overlap_on && df2.commit_started && df2.defer_commit_valid &&
        ver_pending && ver_df2_mode &&
        df2.defer_commit_round_c0 == ver_c0 &&
        df2.defer_commit_next_c0 == ver_c0 + df2.defer_commit_accept_row + 1 &&
        df2.defer_commit_next_pos == anchor_pos;
    if (do_overlap) {
        df2_start_commit_async(df2.defer_commit_next_c0, df2.defer_commit_accept_row);
    }

    // Run fused 5L Draft + NVFP4 LM Head + Top-16 + deferred ctx KV scatter (~3.16 ms)
    df2.k_draft.run("qwen4exp df2_draft");

    if (do_overlap) {
        df2_wait_commit_async();
        df2.pending_nprev   = df2.defer_commit_accept_row + 1;
        df2.pending_prev_c0 = df2.defer_commit_round_c0;
        df2.prev_slot       = df2.out_slot;
        df2.out_slot        = 1 - df2.out_slot;
        tok_hist.resize((size_t) df2.defer_commit_next_c0);
        pos_hist.resize((size_t) df2.defer_commit_next_c0 * 4);
        cell           = df2.defer_commit_next_c0;
        ver_pending    = false;
        ver_fused_mode = false;
        ver_df2_mode   = false;
        ver_c0         = -1;
        ver_pos0       = -1;
        ver_rows       = 0;
        df2.defer_commit_valid = false;
    }

    // 6) Record scattered ctx slots into host ring tracker & clear accept_ctx
    for (int r = 0; r < n_ctx; ++r) {
        if (df2.accept_ctx_pos[(size_t) r] >= 0) {
            df2.kv_ring.record(c_sl[r], df2.accept_ctx_pos[(size_t) r]);
        }
    }
    df2.accept_ctx_n = 0;

    // 7) CPU NEON RadixArk bigram+unary candidate lattice walk (< 0.1 ms!)
    invalidate_range(df2.draft_out_arena, df2.draft_out_arena->vir, df2.draft_out_arena->size);

    axera_timer tsel("qwen4exp df2_selector");
    const int n_drafted = qwen4exp_dflash2::dflash2_selector_walk(
        safe_anchor, vocab, want,
        (const float *) df2.top16_vals->vir,
        (const int32_t *) df2.top16_ids->vir,
        (const float *) df2.sel_hidden->vir,
        df2.pred_codebook,
        df2.succ_codebook,
        out_ids,
        p_min);
    return n_drafted;
}

int32_t qwen4exp::slot_phys_page(int64_t logical_page) const {
    if (n_slots <= 1) {
        return (int32_t) std::clamp<int64_t>(logical_page, 0, std::max(0, pages_dec - 1));
    }
    if (logical_page < 0 || (size_t) logical_page >= cur_phys_pages.size()) {
        GGML_ABORT("axera qwen4exp: slot %d logical page %lld out of range (%zu allocated)\n",
                   active_slot, (long long) logical_page, cur_phys_pages.size());
    }
    return cur_phys_pages[(size_t) logical_page];
}

bool qwen4exp::ensure_slot_pages(int64_t end_cell) {
    if (n_slots <= 1) {
        return true;
    }
    const int need = std::max(1, (int) ((end_cell + PAGE - 1) / PAGE));
    if (need > pages_dec) {
        return false;
    }
    if ((int) cur_phys_pages.size() >= need) {
        return true;
    }
    const int add = need - (int) cur_phys_pages.size();
    if ((int) qsa_free_pages.size() < add) {
        GGML_LOG_WARN("axera qwen4exp: slot %d needs %d more QSA pages, only %zu free\n",
                      active_slot, add, qsa_free_pages.size());
        return false;
    }
    std::vector<int32_t> to_zero;
    to_zero.reserve((size_t) add);
    for (int i = 0; i < add; ++i) {
        const int32_t pp = qsa_free_pages.back();
        qsa_free_pages.pop_back();
        cur_phys_pages.push_back(pp);
        if (qsa_page_dirty[(size_t) pp]) {
            to_zero.push_back(pp);
        }
        qsa_page_dirty[(size_t) pp] = 1;
    }
    if (!to_zero.empty()) {
        axera_timer tz("qwen4exp host_zero_qsa_pages");
        const axera_cmm & c_cache = state_dec.at("qsa_cache");
        const axera_cmm & c_idx   = state_dec.at("qsa_index_cache");
        const axera_cmm & c_tail  = state_dec.at("qsa_raw_tail");
        const size_t pb_cache = state_dec_b.at("qsa_cache")       / (size_t) pages_dec;
        const size_t pb_idx   = state_dec_b.at("qsa_index_cache") / (size_t) pages_dec;
        const size_t pb_tail  = state_dec_b.at("qsa_raw_tail")    / (size_t) pages_dec;
        axera_host_pool().run((int64_t) to_zero.size(), [&](int64_t i) {
            const size_t pp = (size_t) to_zero[(size_t) i];
            uint8_t * p0 = (uint8_t *) c_cache->vir + pp * pb_cache;
            std::memset(p0, 0, pb_cache);
            flush_range(c_cache, p0, pb_cache);
            uint8_t * p1 = (uint8_t *) c_idx->vir + pp * pb_idx;
            std::memset(p1, 0, pb_idx);
            flush_range(c_idx, p1, pb_idx);
            uint8_t * p2 = (uint8_t *) c_tail->vir + pp * pb_tail;
            std::memset(p2, 0, pb_tail);
            flush_range(c_tail, p2, pb_tail);
        });
    }
    ++cur_pages_ver;
    return true;
}

void qwen4exp::release_slot_pages(int keep_pages) {
    if (n_slots <= 1) {
        return;
    }
    const int k = std::max(0, keep_pages);
    if ((int) cur_phys_pages.size() <= k) {
        return;
    }
    while ((int) cur_phys_pages.size() > k) {
        qsa_free_pages.push_back(cur_phys_pages.back());
        cur_phys_pages.pop_back();
    }
    ++cur_pages_ver;
}

void qwen4exp::sync_slot_pages_cmm() {
    if (n_slots <= 1 || !shared_pages_cmm) {
        return;
    }
    if (loaded_pages_slot == active_slot && loaded_pages_ver == cur_pages_ver) {
        return;
    }
    int32_t * p = (int32_t *) shared_pages_cmm->vir;
    const int n = (int) (shared_pages_cmm->size / sizeof(int32_t));
    const int32_t fallback = cur_phys_pages.empty() ? 0 : cur_phys_pages.back();
    for (int i = 0; i < n; ++i) {
        p[i] = (i < (int) cur_phys_pages.size()) ? cur_phys_pages[(size_t) i] : fallback;
    }
    flush_range(shared_pages_cmm, p, shared_pages_cmm->size);
    loaded_pages_slot = active_slot;
    loaded_pages_ver  = cur_pages_ver;
}

void qwen4exp::sync_slot_own_pages_cmm(int sid) {
    if (n_slots <= 1 || !shared_pages_cmm || sid < 0 || sid >= n_slots) {
        return;
    }
    slot_ctx & sc = slots[(size_t) sid];
    if (!sc.own_pages_cmm) {
        sc.own_pages_cmm = axera_cmm_alloc_raw(shared_pages_cmm->size);
        sc.own_pages_ver = 0;
    }
    const bool is_act = (sid == active_slot);
    const auto & pv = is_act ? cur_phys_pages : sc.phys_pages;
    const uint64_t ver = is_act ? cur_pages_ver : sc.pages_ver;
    if (sc.own_pages_ver == ver) {
        return;
    }
    int32_t * p = (int32_t *) sc.own_pages_cmm->vir;
    const int n = (int) (sc.own_pages_cmm->size / sizeof(int32_t));
    const int32_t fallback = pv.empty() ? 0 : pv.back();
    for (int i = 0; i < n; ++i) {
        p[i] = (i < (int) pv.size()) ? pv[(size_t) i] : fallback;
    }
    flush_range(sc.own_pages_cmm, p, sc.own_pages_cmm->size);
    sc.own_pages_ver = ver;
}

static bool q4e_packed_prefill_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_PACKED_PREFILL");
        return !e || !*e || std::atoi(e) != 0;
    }();
    return on;
}

ggml_status qwen4exp::run_layered_prefill_packed(
    const std::vector<slot_run> & wave, const int32_t * text_tokens, const int32_t * pos,
    const int32_t * p4, ggml_tensor * logits, const int * graph_to_out,
    multi_argmax_sink * argmax_sink) {
    GGML_ASSERT(wave.size() >= 2 && layered && layered_plan.layer_first && layered_plan.tail_prefill);
    if (argmax_sink) {
        argmax_sink->all_ok = false;
    }
    axera_timer total_timer("qwen4exp prefill_packed");

    struct packed_slot {
        int slot = 0;
        int r0 = 0;
        int len = 0;
        int64_t c0 = 0;
        int p0 = 0;
        int pages = 0;
        int valid_last = 0;
        std::vector<int> tap_slots; // per local page: index into df2_run_taps or -1
    };

    std::vector<packed_slot> items;
    items.reserve(wave.size());
    int total_pages = 0;
    for (const auto & rn : wave) {
        switch_slot(rn.slot);
        int64_t last_max_pos = -1;
        if (cell > 0 && pos_hist.size() >= (size_t) cell * 4) {
            const size_t base = (size_t) (cell - 1) * 4;
            last_max_pos = std::max({ (int64_t) pos_hist[base], (int64_t) pos_hist[base + 1], (int64_t) pos_hist[base + 2] });
        }
        const qwen4exp_mtp::batch_route route = qwen4exp_mtp::resolve_batch_route(
            false, false, false, (int64_t) pos[rn.r0], cell, last_max_pos,
            ver_pending, ver_c0, ver_pos0, ver_rows);
        if (route.invalid || route.mrope || route.verify_rewind || (route.c0 % PAGE) != 0) {
            GGML_LOG_ERROR("axera qwen4exp: packed prefill invalid route slot=%d pos0=%d cell=%lld\n",
                           rn.slot, pos[rn.r0], (long long) cell);
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        const int64_t c0 = route.c0;
        if (c0 < 0 || c0 + rn.len > seq_context) {
            GGML_LOG_ERROR("axera qwen4exp: packed prefill slot=%d %lld+%d exceeds %lld\n",
                           rn.slot, (long long) c0, rn.len, (long long) seq_context);
            return GGML_STATUS_FAILED;
        }
        const int pages = (rn.len + PREFILL_ROWS - 1) / PREFILL_ROWS;
        const int valid_last = rn.len - (pages - 1) * PREFILL_ROWS;
        packed_slot ps;
        ps.slot = rn.slot;
        ps.r0 = rn.r0;
        ps.len = rn.len;
        ps.c0 = c0;
        ps.p0 = total_pages;
        ps.pages = pages;
        ps.valid_last = valid_last;
        items.push_back(std::move(ps));
        total_pages += pages;
    }
    GGML_ASSERT(total_pages >= 2 && total_pages <= layered_plan.max_pages);
    const int total_rows = total_pages * PREFILL_ROWS;

    // Pick cheapest MoE tier covering total_rows (pre_moe_1024 / 2048 / 4096)
    int tier_idx = -1;
    for (int ti = 0; ti < (int) layered_plan.moe_tiers.size(); ++ti) {
        const auto & tr = layered_plan.moe_tiers[(size_t) ti];
        if (tr.rows >= total_rows && qwen4exp_layers::tier_allows_rows(tr, total_rows)) {
            if (tier_idx < 0 || tr.rows < layered_plan.moe_tiers[(size_t) tier_idx].rows) {
                tier_idx = ti;
            }
        }
    }
    GGML_ASSERT(tier_idx >= 0);
    const qwen4exp_layers::moe_tier & tier = layered_plan.moe_tiers[(size_t) tier_idx];

    // RAII guard to restore dyn_pre_pages[gp]["pages"], xb_direct_f32, ngram_deferred
    struct pages_restore_guard {
        qwen4exp * self;
        std::vector<std::pair<int, axera_cmm>> saved_pages;
        bool saved_xb_direct;
        bool saved_ngram_def;
        ~pages_restore_guard() {
            for (auto & kv : saved_pages) {
                self->dyn_pre_pages[(size_t) kv.first]["pages"] = std::move(kv.second);
            }
            self->xb_direct_f32 = saved_xb_direct;
            self->ngram_deferred = saved_ngram_def;
        }
    } guard{ this, {}, xb_direct_f32, ngram_deferred };
    xb_direct_f32 = true;
    ngram_deferred = false;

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
        uint8_t * p = (uint8_t *) c->vir + off;
        std::memset(p, 0, bytes);
        flush_range(c, p, bytes);
    };

    const bool df2_capture_taps = df2.active && df2.ready && !warmup_active();
    std::vector<int> page_owner((size_t) total_pages, -1);
    std::vector<int> page_valid((size_t) total_pages, PREFILL_ROWS);
    std::vector<int> page_tap_slot((size_t) total_pages, -1);
    std::vector<std::array<std::vector<uint16_t>, 5>> df2_run_taps;

    const size_t res_row_elems = (size_t) branches * (size_t) hidden;
    const size_t res_row_bytes = res_row_elems * sizeof(float);
    float * res0_base = (float *) layered_rt.res[0]->vir;

    // 1) Prepare per-slot state, seed residual slices, PLE n-gram, and per-page dynamic buffers
    for (int ii = 0; ii < (int) items.size(); ++ii) {
        packed_slot & ps = items[(size_t) ii];
        switch_slot(ps.slot);
        if (ps.c0 == 0) {
            const bool skip_clean = [] {
                const char * e = std::getenv("GGML_AXERA_Q4E_RESET_SKIP_CLEAN");
                return !e || !*e || std::atoi(e) != 0;
            }();
            const bool state_dirty = state_owner != state_side::none || cell != 0 || !tok_hist.empty() ||
                ver_pending || df2.pending_nprev > 0;
            if (!skip_clean || state_dirty) {
                reset_state();
            }
            ++sequence_id;
            sequence_uid = next_q4e_sequence_uid();
            sequence_decode_dumped = false;
        }
        if (ps.c0 != 0 && ((int64_t) tok_hist.size() != ps.c0 || cell != ps.c0)) {
            GGML_LOG_ERROR("axera qwen4exp: packed prefill slot=%d starts at %lld, state at %lld (%zu toks)\n",
                           ps.slot, (long long) ps.c0, (long long) cell, tok_hist.size());
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (!ensure_slot_pages(ps.c0 + ps.len)) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        sync_slot_own_pages_cmm(ps.slot);
        if (df2.active && !df2.ready && inited) {
            ensure_df2_ready();
        }
        if (df2.active && df2.ready) {
            df2_trim_from(pos[ps.r0]);
            flush_df2_gdn_deltas();
            df2_promote_accept_to_tail();
            flush_df2_tail_ctx();
        }
        if (state_owner == state_side::decode) {
            copy_decode_to_prefill(true);
        }
        state_owner = state_side::prefill;
        last_was_mrope = false;
        pos_hist.insert(pos_hist.end(), p4 + (size_t) ps.r0 * 4, p4 + (size_t) (ps.r0 + ps.len) * 4);

        // Seed residual rows into [ps.p0 * 256 .. (ps.p0 + ps.pages) * 256)
        float * slot_seed = res0_base + (size_t) ps.p0 * PREFILL_ROWS * res_row_elems;
        gather_token_rows_f32(text_tokens + ps.r0, ps.len, slot_seed);
        const int padded_rows = ps.pages * PREFILL_ROWS;
        if (padded_rows > ps.len) {
            std::memset((uint8_t *) slot_seed + (size_t) ps.len * res_row_bytes, 0,
                        (size_t) (padded_rows - ps.len) * res_row_bytes);
            // Zero padding rows in MoE scratch buffers for partial tail page
            const int64_t z_from = (int64_t) ps.p0 * PREFILL_ROWS + ps.len;
            const int64_t z_to   = (int64_t) (ps.p0 + ps.pages) * PREFILL_ROWS;
            zero_rows(layered_plan.residual_mid.c_str(), res_row_bytes, z_from, z_to);
            zero_rows("mixed_ffn", (size_t) hidden * sizeof(ggml_bf16_t), z_from, z_to);
            zero_rows("injection_ffn", (size_t) branches * sizeof(ggml_bf16_t), z_from, z_to);
            zero_rows("moe_out", (size_t) hidden * sizeof(ggml_bf16_t), z_from, z_to);
        }
        flush_range(layered_rt.res[0], slot_seed, (size_t) padded_rows * res_row_bytes);

        // Gather PLE n-gram into pleb (copied per-page into dyn_pre_pages[gp]["ple_embd"] by fill_dynamic)
        gather_ngram(text_tokens + ps.r0, ps.len, ps.c0);

        const int64_t win_lo = df2_capture_taps
            ? (ps.c0 + ps.len + df2.prefill_rem_after - qwen4exp_dflash2::DF2_KV_SLOTS) : INT64_MAX;
        ps.tap_slots.assign((size_t) ps.pages, -1);

        int32_t page_pos_buf[PREFILL_ROWS];
        for (int lp = 0; lp < ps.pages; ++lp) {
            const int gp = ps.p0 + lp;
            const int vp = (lp == ps.pages - 1) ? ps.valid_last : PREFILL_ROWS;
            const int64_t page_c0 = ps.c0 + (int64_t) lp * PREFILL_ROWS;
            for (int r = 0; r < vp; ++r) {
                page_pos_buf[r] = (int32_t) (page_c0 + r);
            }
            for (int r = vp; r < PREFILL_ROWS; ++r) {
                page_pos_buf[r] = (int32_t) (page_c0 + vp - 1);
            }
            auto & dc = dyn_pre_pages[(size_t) gp];
            if (auto it = dc.find("pages"); it != dc.end() && slots[(size_t) ps.slot].own_pages_cmm) {
                guard.saved_pages.emplace_back(gp, std::move(it->second));
                it->second = axera_cmm_view(slots[(size_t) ps.slot].own_pages_cmm.get(), 0,
                                            slots[(size_t) ps.slot].own_pages_cmm->size);
            }
            fill_dynamic(true, page_c0, PREFILL_ROWS, page_pos_buf, nullptr, false, true,
                         (int64_t) lp * PREFILL_ROWS, nullptr, false, vp, gp);
            set_map_f32(dc, "state_active", qwen4exp_state::state_active(page_c0));
            page_owner[(size_t) gp] = ii;
            page_valid[(size_t) gp] = vp;
            if (df2_capture_taps && page_c0 + vp > win_lo) {
                const int ts = (int) df2_run_taps.size();
                ps.tap_slots[(size_t) lp] = ts;
                page_tap_slot[(size_t) gp] = ts;
                df2_run_taps.emplace_back();
            }
        }
    }

    // Zero capacity tail rows [total_rows .. tier.rows)
    if (tier.rows > total_rows) {
        uint8_t * p = (uint8_t *) layered_rt.res[0]->vir + (size_t) total_rows * res_row_bytes;
        const size_t bytes = (size_t) (tier.rows - total_rows) * res_row_bytes;
        std::memset(p, 0, bytes);
        flush_range(layered_rt.res[0], p, bytes);
        zero_rows(layered_plan.residual_mid.c_str(), res_row_bytes, total_rows, tier.rows);
        zero_rows("mixed_ffn", (size_t) hidden * sizeof(ggml_bf16_t), total_rows, tier.rows);
        zero_rows("injection_ffn", (size_t) branches * sizeof(ggml_bf16_t), total_rows, tier.rows);
        zero_rows("moe_out", (size_t) hidden * sizeof(ggml_bf16_t), total_rows, tier.rows);
    }

    // 2) Execute unified layer-first schedule: per-slot PLE/GDN/QSA + ONE shared pre_moe_{tier} per layer!
    const char * batch_env = std::getenv("GGML_AXERA_Q4E_PREFILL_BATCH");
    const bool batch_use = !batch_env || !*batch_env || std::atoi(batch_env) != 0;
    axera_npu_batch batch(batch_use);
    const int batch_max = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_PREFILL_BATCH_MAX");
        return e && *e ? std::max(1, std::atoi(e)) : 32;
    }();
    auto batch_maybe_flush = [&] {
        if (batch_use && batch.size() >= (size_t) batch_max) {
            const size_t keep = std::max<size_t>(1, (size_t) batch_max / 2);
            const size_t drop = batch.size() > keep ? batch.size() - keep : 0;
            if (drop > 0) {
                axera_timer wt("qwen4exp host_batch_wait");
                batch.wait_prefix(drop);
            }
        }
    };
    auto layer_meta = [&](int layer) -> const std::map<std::string, axera_cmm> * {
        if (!batch_use || layer < 0 || (size_t) layer >= dyn_pre_layer_meta.size()) {
            return nullptr;
        }
        return &dyn_pre_layer_meta[(size_t) layer];
    };
    if (auto it = dyn_pre.find("valid_tokens"); it != dyn_pre.end() && it->second->size >= sizeof(int32_t)) {
        const int32_t rows = total_rows;
        memcpy(it->second->vir, &rows, sizeof(rows));
        flush_range(it->second, it->second->vir, sizeof(rows));
    }

    const std::vector<qwen4exp_layers::group_visit> path =
        qwen4exp_layers::layer_first_path(layered_plan, total_pages);
    const qwen4exp_layers::call * head_call = nullptr;
    int head_res_in = -1;

    for (const qwen4exp_layers::group_visit & v : path) {
        if (v.moe) {
            if (!batch_use) {
                auto it = dyn_pre.find("layer_index");
                if (it != dyn_pre.end()) {
                    const int32_t li = v.layer;
                    memcpy(it->second->vir, &li, sizeof(li));
                    flush_range(it->second, it->second->vir, sizeof(li));
                }
            }
            run_layered_group_step(layered_plan, layered_rt, v, total_pages, total_rows, tier_idx,
                                   nullptr, batch_use ? &batch : nullptr, layer_meta(v.layer));
            batch_maybe_flush();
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
        const int ii = page_owner[(size_t) v.page];
        switch_slot(items[(size_t) ii].slot);
        if (!batch_use) {
            auto & pd = dyn_pre_pages.at((size_t) v.page);
            auto set_i = [&](const char * nm, int32_t val) {
                if (auto it = pd.find(nm); it != pd.end()) {
                    memcpy(it->second->vir, &val, sizeof(val));
                    flush_range(it->second, it->second->vir, sizeof(val));
                }
            };
            if (c.layer >= 0) set_i("layer_index", c.layer);
            if (c.kernel == qwen4exp_layers::kind::gdn) set_i("gdn_index", c.index);
            else if (c.kernel == qwen4exp_layers::kind::qsa) set_i("qsa_index", c.index);
        }
        run_layered_group_step(layered_plan, layered_rt, v, total_pages, -1, -1, nullptr,
                               batch_use ? &batch : nullptr, layer_meta(c.layer));
        batch_maybe_flush();

        if (!df2_run_taps.empty() && c.kernel == qwen4exp_layers::kind::gdn &&
            c.layer >= 20 && c.layer <= 36 && ((c.layer - 20) % 4 == 0)) {
            const int ts = page_tap_slot[(size_t) v.page];
            if (ts >= 0) {
                if (batch_use && batch.size() > 0) {
                    axera_timer wt("qwen4exp host_batch_wait");
                    batch.wait();
                }
                const int tap_k = (c.layer - 20) / 4;
                const int vp = page_valid[(size_t) v.page];
                const axera_cmm & ma = layered_rt.scratch.at("mixed_attn");
                const size_t valid_bytes = (size_t) vp * (size_t) hidden * sizeof(uint16_t);
                invalidate_range(ma, ma->vir, valid_bytes);
                auto & dst = df2_run_taps[(size_t) ts][(size_t) tap_k];
                dst.assign((size_t) PREFILL_ROWS * (size_t) hidden, (uint16_t) 0);
                std::memcpy(dst.data(), ma->vir, valid_bytes);
            }
        }
    }

    if (batch_use && batch.size() > 0) {
        axera_timer wt("qwen4exp host_batch_wait");
        batch.wait();
    }

    // 3) Per-slot head/logits publish, DFlash2 tap commit, and cell/tok_hist update
    const bool dec_head_prefill_on = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_PREFILL_DEC_HEAD");
        return !e || !*e || std::atoi(e) != 0;
    }();
    for (const packed_slot & ps : items) {
        switch_slot(ps.slot);
        // Find requested output rows for this slot
        std::vector<std::pair<int, int>> slot_outs; // (slot_local_row, graph_out_row)
        if (logits) {
            for (int r = 0; r < ps.len; ++r) {
                const int gr = graph_to_out[ps.r0 + r];
                if (gr >= 0) {
                    slot_outs.emplace_back(r, gr);
                }
            }
        }
        if (!slot_outs.empty()) {
            GGML_ASSERT(head_call && head_res_in >= 0);
            if (dec_head_prefill_on && slot_outs.size() == 1 && layered_dec &&
                nvfp4_head.ready && nvfp4_head.res_in_slot >= 0 && layered_dec_rt.logits) {
                const int lr = slot_outs[0].first;
                const int gr = slot_outs[0].second;
                const int lp = lr / PREFILL_ROWS;
                const int in_p = lr % PREFILL_ROWS;
                const size_t row_off = ((size_t) (ps.p0 + lp) * PREFILL_ROWS + (size_t) in_p) * res_row_bytes;
                const axera_cmm & res_buf = layered_rt.res[head_res_in];
                std::vector<AX_ENGINE_IO_BUFFER_T> in_b = nvfp4_head.dec_in;
                in_b[(size_t) nvfp4_head.res_in_slot] = axera_io(res_buf.get(), (uint8_t *) res_buf->vir + row_off,
                                                                 nvfp4_head.res_in_bytes);
                {
                    axera_timer dt("qwen4exp prefill_dec_head_nvfp4");
                    nvfp4_head.k->run(in_b, nvfp4_head.dec_out, "qwen4exp prefill_dec_head_nvfp4");
                }
                axera_timer pub_timer("qwen4exp host_publish_logits");
                publish(layered_dec_rt.logits, 0, logits, gr, ps.c0 + lr);
            } else {
                for (int lp = 0; lp < ps.pages; ++lp) {
                    const int vp = (lp == ps.pages - 1) ? ps.valid_last : PREFILL_ROWS;
                    std::vector<int> src_rows, graph_rows;
                    for (int r = 0; r < vp; ++r) {
                        const int lr = lp * PREFILL_ROWS + r;
                        const int gr = graph_to_out[ps.r0 + lr];
                        if (gr >= 0) {
                            src_rows.push_back(r);
                            graph_rows.push_back(gr);
                        }
                    }
                    if (src_rows.empty()) continue;
                    qwen4exp_layers::group_visit hv;
                    hv.step = head_call;
                    hv.page = ps.p0 + lp;
                    hv.layer = -1;
                    hv.res_in = head_res_in;
                    hv.res_out = 0;
                    run_layered_group_step(layered_plan, layered_rt, hv, total_pages);
                    axera_timer pub_timer("qwen4exp host_publish_logits");
                    publish_many(layered_rt.logits, src_rows.data(), graph_rows.data(),
                                 (int) src_rows.size(), logits, ps.c0 + (int64_t) lp * PREFILL_ROWS);
                }
            }
        }
        if (!df2_run_taps.empty()) {
            for (int lp = 0; lp < ps.pages; ++lp) {
                const int ts = ps.tap_slots[(size_t) lp];
                if (ts < 0) continue;
                const int vp = (lp == ps.pages - 1) ? ps.valid_last : PREFILL_ROWS;
                int32_t ppos[PREFILL_ROWS];
                uint8_t pval[PREFILL_ROWS];
                std::memset(ppos, 0, sizeof(ppos));
                std::memset(pval, 0, sizeof(pval));
                for (int r = 0; r < vp; ++r) {
                    ppos[r] = pos[ps.r0 + lp * PREFILL_ROWS + r];
                    pval[r] = 1;
                }
                run_df2_tap_prefill_page(df2_run_taps[(size_t) ts], ppos, pval);
            }
        }
        cell = ps.c0 + ps.len;
        tok_hist.insert(tok_hist.end(), text_tokens + ps.r0, text_tokens + ps.r0 + ps.len);
        if ((int64_t) tok_hist.size() != cell) {
            GGML_ABORT("axera qwen4exp: packed prefill history %zu, cell %lld slot %d\n",
                       tok_hist.size(), (long long) cell, ps.slot);
        }
    }
    return GGML_STATUS_SUCCESS;
}

void qwen4exp::rebind_df2_active_slot() {
    if (!df2.ready) {
        return;
    }
    auto set_io = [](AX_ENGINE_IO_BUFFER_T & dst, const axera_cmm & c) {
        dst.phyAddr  = c->phy;
        dst.pVirAddr = c->vir;
    };
    for (int os = 0; os < 2; ++os) {
        const int ps = 1 - os;
        if (df2.v8_slot_gdn_state >= 0) set_io(df2.v8_in[os][(size_t) df2.v8_slot_gdn_state], state_dec.at("gdn_state"));
        if (df2.v8_slot_gdn_conv  >= 0) set_io(df2.v8_in[os][(size_t) df2.v8_slot_gdn_conv],  state_dec.at("gdn_conv"));
        if (df2.v8_slot_ple_state >= 0) set_io(df2.v8_in[os][(size_t) df2.v8_slot_ple_state], state_dec.at("ple_state"));
        if (df2.v8_slot_prev_k    >= 0) set_io(df2.v8_in[os][(size_t) df2.v8_slot_prev_k],    df2.delta_k[ps]);
        if (df2.v8_slot_prev_u    >= 0) set_io(df2.v8_in[os][(size_t) df2.v8_slot_prev_u],    df2.delta_u[ps]);
        if (df2.v8_slot_prev_g    >= 0) set_io(df2.v8_in[os][(size_t) df2.v8_slot_prev_g],    df2.delta_g[ps]);
        if (df2.v8_slot_prev_conv >= 0) set_io(df2.v8_in[os][(size_t) df2.v8_slot_prev_conv], df2.delta_conv[ps]);

        if (df2.v8_out_slot_ids  >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_ids],  df2.v8_argmax_ids);
        if (df2.v8_out_slot_vals >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_vals], df2.v8_argmax_vals);
        if (df2.v8_out_slot_ctx  >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_ctx],  df2.v8_ctx_raw);
        if (df2.v8_out_slot_ple  >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_ple],  df2.v8_ple_norm);
        if (df2.v8_out_slot_tail >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_tail], df2.v8_qsa_tail_rows);
        if (df2.v8_out_slot_k    >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_k],    df2.delta_k[os]);
        if (df2.v8_out_slot_u    >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_u],    df2.delta_u[os]);
        if (df2.v8_out_slot_g    >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_g],    df2.delta_g[os]);
        if (df2.v8_out_slot_conv >= 0) set_io(df2.v8_out[os][(size_t) df2.v8_out_slot_conv], df2.delta_conv[os]);
    }
    if (df2.draft_slot_kv_k   >= 0) set_io(df2.k_draft.in[(size_t) df2.draft_slot_kv_k],         df2.draft_kv_k);
    if (df2.draft_slot_kv_v   >= 0) set_io(df2.k_draft.in[(size_t) df2.draft_slot_kv_v],         df2.draft_kv_v);
    if (df2.ctx_pre_slot_kv_k >= 0) set_io(df2.k_ctx_prefill.in[(size_t) df2.ctx_pre_slot_kv_k], df2.draft_kv_k);
    if (df2.ctx_pre_slot_kv_v >= 0) set_io(df2.k_ctx_prefill.in[(size_t) df2.ctx_pre_slot_kv_v], df2.draft_kv_v);
    if (df2.tap_pre_slot_kv_k >= 0) set_io(df2.k_tap_prefill.in[(size_t) df2.tap_pre_slot_kv_k], df2.draft_kv_k);
    if (df2.tap_pre_slot_kv_v >= 0) set_io(df2.k_tap_prefill.in[(size_t) df2.tap_pre_slot_kv_v], df2.draft_kv_v);
}

void qwen4exp::switch_slot(int sid) {
    if (n_slots <= 1 || sid == active_slot) {
        return;
    }
    GGML_ASSERT(sid >= 0 && sid < n_slots);
    if (df2.commit_started) {
        df2_wait_commit_async();
    }
    auto swap_meta = [&](slot_ctx & s) {
        std::swap(cur_phys_pages,          s.phys_pages);
        std::swap(cur_pages_ver,           s.pages_ver);
        std::swap(tok_hist,                s.tok_hist);
        std::swap(pos_hist,                s.pos_hist);
        std::swap(cell,                    s.cell);
        std::swap(sequence_id,             s.sequence_id);
        std::swap(sequence_uid,            s.sequence_uid);
        std::swap(sequence_decode_dumped,  s.sequence_decode_dumped);
        std::swap(state_owner,             s.state_owner);
        std::swap(last_was_mrope,          s.last_was_mrope);
        std::swap(ver_c0,                  s.ver_c0);
        std::swap(ver_pos0,                s.ver_pos0);
        std::swap(ver_rows,                s.ver_rows);
        std::swap(ver_pending,             s.ver_pending);
        std::swap(ver_fused_mode,          s.ver_fused_mode);
        std::swap(ver_df2_mode,            s.ver_df2_mode);
        std::swap(df2.kv_ring,             s.df2_kv_ring);
        std::swap(df2.out_slot,            s.df2_out_slot);
        std::swap(df2.prev_slot,           s.df2_prev_slot);
        std::swap(df2.pending_nprev,       s.df2_pending_nprev);
        std::swap(df2.pending_prev_c0,     s.df2_pending_prev_c0);
        std::swap(df2.last_v8_rows,        s.df2_last_v8_rows);
        std::swap(df2.last_v8_pos,         s.df2_last_v8_pos);
        std::swap(df2.accept_ctx_n,        s.df2_accept_ctx_n);
        std::swap(df2.accept_ctx_pos,      s.df2_accept_ctx_pos);
        std::swap(df2.accept_ctx_raw,      s.df2_accept_ctx_raw);
        std::swap(df2.tail_ctx_pos,        s.df2_tail_ctx_pos);
        std::swap(df2.tail_ctx_raw,        s.df2_tail_ctx_raw);
        std::swap(df2.prefill_rem_after,   s.df2_prefill_rem_after);
        std::swap(df2.last_anchor_id,      s.df2_last_anchor_id);
        std::swap(df2.defer_commit_valid,      s.df2_defer_commit_valid);
        std::swap(df2.defer_commit_next_c0,    s.df2_defer_commit_next_c0);
        std::swap(df2.defer_commit_accept_row, s.df2_defer_commit_accept_row);
        std::swap(df2.defer_commit_round_c0,   s.df2_defer_commit_round_c0);
        std::swap(df2.defer_commit_next_pos,   s.df2_defer_commit_next_pos);
        std::swap(df2.use_cpu_v8_out,          s.df2_use_cpu_v8_out);
        std::swap(df2.cpu_ctx_raw,             s.df2_cpu_ctx_raw);
        std::swap(df2.cpu_ple_norm,            s.df2_cpu_ple_norm);
        std::swap(df2.cpu_qsa_tail_rows,       s.df2_cpu_qsa_tail_rows);
    };
    swap_meta(slots[(size_t) active_slot]);
    swap_meta(slots[(size_t) sid]);
    active_slot = sid;

    auto repoint = [](axera_cmm & dst, const axera_cmm & src) {
        dst->phy  = src->phy;
        dst->vir  = src->vir;
        dst->size = src->size;
    };
    const slot_ctx & sc = slots[(size_t) sid];
    repoint(state_pre.at("gdn_state"), sc.gdn_state);
    repoint(state_pre.at("gdn_conv"),  sc.gdn_conv);
    repoint(state_pre.at("ple_state"), sc.ple_state);
    repoint(state_dec.at("gdn_state"), sc.gdn_state);
    repoint(state_dec.at("gdn_conv"),  sc.gdn_conv);
    repoint(state_dec.at("ple_state"), sc.ple_state);
    if (df2.ready) {
        repoint(df2.draft_kv_k, sc.df2_kv_k);
        repoint(df2.draft_kv_v, sc.df2_kv_v);
        for (int b = 0; b < 2; ++b) {
            repoint(df2.delta_k[b],    sc.df2_delta_k[b]);
            repoint(df2.delta_u[b],    sc.df2_delta_u[b]);
            repoint(df2.delta_g[b],    sc.df2_delta_g[b]);
            repoint(df2.delta_conv[b], sc.df2_delta_conv[b]);
        }
        repoint(df2.v8_out_fast_arena, sc.df2_v8_out_fast_arena);
        repoint(df2.v8_argmax_ids,     sc.df2_v8_argmax_ids);
        repoint(df2.v8_argmax_vals,    sc.df2_v8_argmax_vals);
        repoint(df2.v8_ctx_raw,        sc.df2_v8_ctx_raw);
        repoint(df2.v8_commit_arena,   sc.df2_v8_commit_arena);
        repoint(df2.v8_ple_norm,       sc.df2_v8_ple_norm);
        repoint(df2.v8_qsa_tail_rows,  sc.df2_v8_qsa_tail_rows);
        rebind_df2_active_slot();
    }
}

void qwen4exp::df2_notify_accept_seq(int32_t seq_id, int n_accepted_total, int32_t next_pos) {
    if (n_slots > 1) {
        switch_slot(std::clamp<int>(seq_id, 0, n_slots - 1));
    }
    df2_notify_accept(n_accepted_total, next_pos);
}

void qwen4exp::df2_notify_reset_seq(int32_t seq_id, int32_t pos_from) {
    if (n_slots > 1) {
        switch_slot(std::clamp<int>(seq_id, 0, n_slots - 1));
    }
    df2_notify_reset(pos_from);
}

void qwen4exp::df2_set_prefill_rem_seq(int32_t seq_id, int64_t rem_after) {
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

static bool q4e_batch_kernels_enabled() {
    const char * e = std::getenv("GGML_AXERA_Q4E_BATCH_KERNELS");
    return !e || !*e || std::atoi(e) != 0;
}

static bool q4e_verify_8x4_enabled() {
    const char * e = std::getenv("GGML_AXERA_Q4E_VERIFY_8X4");
    return !e || !*e || std::atoi(e) != 0;
}

bool qwen4exp::df2_has_8x4() const {
    return n_slots >= 5 && n_slots <= 8 && df2.ready && df2.has_draft_8x4 && df2.has_verify_8x4 &&
           q4e_batch_kernels_enabled() && q4e_verify_8x4_enabled();
}

int qwen4exp::run_df2_draft_direct_batch(int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                                         const int32_t * anchor_pos, const int * n_max, float p_min,
                                         int32_t * out_ids, int * out_got) {
    if (n_reqs <= 0 || !seq_ids || !anchor_ids || !anchor_pos || !n_max || !out_ids || !out_got) {
        return -1;
    }
    if (!df2.active || !inited || !tok_data) {
        return -1;
    }
    if (!df2.ready) {
        ensure_df2_ready();
        if (!df2.ready) {
            return -1;
        }
    }
    if (n_slots <= 1 || (!df2.has_draft_4x8 && !df2.has_draft_8x4) || !q4e_batch_kernels_enabled() || n_reqs < 2) {
        for (int r = 0; r < n_reqs; ++r) {
            if (n_slots > 1) {
                switch_slot(std::clamp<int>(seq_ids[r], 0, n_slots - 1));
            }
            out_got[r] = run_df2_draft_direct(anchor_ids[r], anchor_pos[r], n_max[r], p_min, out_ids + (size_t) r * 7);
        }
        return n_reqs;
    }

    const bool overlap_on = [] {
        const char * e = std::getenv("GGML_AXERA_DFLASH_OVERLAP");
        return !e || !*e || std::atoi(e) != 0;
    }();

    // Fast single-pass Draft_8x4 path when 5..8 distinct slots all request want <= 3 and accept_ctx_n <= 4!
    if (q4e_verify_8x4_enabled() && df2.has_draft_8x4 && n_reqs >= 5 && n_reqs <= 8) {
        int chunk_idx[8];
        int chunk_sid[8];
        int chunk_want[8];
        uint32_t used_mask = 0;
        int S8 = 0;
        bool ok8 = true;
        for (int r = 0; r < n_reqs; ++r) {
            const int want = std::min(std::max(0, n_max[r]), qwen4exp_dflash2::DF2_DRAFT_MAX);
            if (want == 0) {
                out_got[r] = 0;
                continue;
            }
            const int sid = std::clamp<int>(seq_ids[r], 0, n_slots - 1);
            const int acc_n = (sid == active_slot) ? df2.accept_ctx_n : slots[(size_t) sid].df2_accept_ctx_n;
            if (want > 3 || acc_n > 4 || (used_mask & (1u << sid))) {
                ok8 = false;
                break;
            }
            used_mask |= (1u << sid);
            chunk_idx[S8]  = r;
            chunk_sid[S8]  = sid;
            chunk_want[S8] = want;
            ++S8;
        }
        if (ok8 && S8 >= 5) {
            int32_t safe_anchors[8] = {};
            int     saved_n_ctx[8]  = {};
            int32_t saved_csl[8][4] = {};
            bool    do_ov[8]        = {};
            int64_t ov_next_c0[8]   = {};
            int     ov_acc_row[8]   = {};
            int64_t ov_round_c0[8]  = {};
            int32_t ov_phys_page[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };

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

            for (int s = 0; s < S8; ++s) {
                const int r   = chunk_idx[s];
                const int sid = chunk_sid[s];
                const int32_t apos = anchor_pos[r];
                switch_slot(sid);
                df2_trim_from(apos);
                flush_df2_tail_ctx();

                sids_dst[s] = sid;
                const int32_t safe_anchor = (anchor_ids[r] >= 0 && anchor_ids[r] < tok_table->ne[1]) ? anchor_ids[r] : 0;
                safe_anchors[s] = safe_anchor;
                q8_row(tok_data + (size_t) safe_anchor * tok_row_bytes, hidden,
                       (ggml_bf16_t *) (n_dst + (size_t) s * 4 * (size_t) hidden));
                df2.last_anchor_id = safe_anchor;

                const int n_ctx = std::min(df2.accept_ctx_n, 4);
                saved_n_ctx[s] = n_ctx;
                uint16_t * cs_raw = c_dst + (size_t) s * 4 * (size_t) hidden;
                int32_t  * cs_sl  = c_sl_dst + (size_t) s * 4;
                int32_t  * cs_pos = c_p_dst  + (size_t) s * 4;
                int32_t  ctx_rope_pos[4];
                if (n_ctx > 0) {
                    std::memcpy(cs_raw, df2.accept_ctx_raw.data(), (size_t) n_ctx * (size_t) hidden * sizeof(uint16_t));
                }
                if (n_ctx < 4) {
                    std::memset(cs_raw + (size_t) n_ctx * (size_t) hidden, 0,
                                (size_t) (4 - n_ctx) * (size_t) hidden * sizeof(uint16_t));
                }
                for (int k = 0; k < 4; ++k) {
                    if (k < n_ctx && df2.accept_ctx_pos[(size_t) k] >= 0) {
                        const int32_t p  = df2.accept_ctx_pos[(size_t) k];
                        const int32_t sl = qwen4exp_dflash2::dflash2_kv_ring::slot_of(p);
                        cs_sl[k]         = sl;
                        saved_csl[s][k]  = sl;
                        cs_pos[k]        = p;
                        ctx_rope_pos[k]  = p;
                        df2.kv_ring.pos[(size_t) sl] = -1;
                    } else {
                        cs_sl[k]         = qwen4exp_dflash2::DF2_KV_SLOTS;
                        saved_csl[s][k]  = qwen4exp_dflash2::DF2_KV_SLOTS;
                        cs_pos[k]        = -1;
                        ctx_rope_pos[k]  = 0;
                    }
                }

                int32_t * ns_pos = n_p_dst + (size_t) s * 4;
                for (int k = 0; k < 4; ++k) {
                    ns_pos[k] = apos + k;
                }
                std::memcpy(kvp_dst + (size_t) s * qwen4exp_dflash2::DF2_KV_SLOTS,
                            df2.kv_ring.pos.data(),
                            qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
                kvt_dst[s] = df2.kv_ring.active_tiles();

                qwen4exp_dflash2::dflash2_fill_rope_128(ctx_rope_pos, 4, df2.rope_theta,
                                                        ccos_dst + (size_t) s * 4 * 128,
                                                        csin_dst + (size_t) s * 4 * 128);
                qwen4exp_dflash2::dflash2_fill_rope_128(ns_pos, 4, df2.rope_theta,
                                                        ncos_dst + (size_t) s * 4 * 128,
                                                        nsin_dst + (size_t) s * 4 * 128);

                const bool ov = overlap_on && df2.commit_started && df2.defer_commit_valid &&
                    ver_pending && ver_df2_mode &&
                    df2.defer_commit_round_c0 == ver_c0 &&
                    df2.defer_commit_next_c0 == ver_c0 + df2.defer_commit_accept_row + 1 &&
                    df2.defer_commit_next_pos == apos;
                if (ov) {
                    do_ov[s]       = true;
                    ov_next_c0[s]  = df2.defer_commit_next_c0;
                    ov_acc_row[s]  = df2.defer_commit_accept_row;
                    ov_round_c0[s] = df2.defer_commit_round_c0;
                    const int64_t dst_page = ov_next_c0[s] / PAGE;
                    const bool page_mapped = dst_page >= 0 && dst_page < pages_dec &&
                        (n_slots <= 1 || dst_page < (int64_t) cur_phys_pages.size());
                    ov_phys_page[s] = page_mapped ? slot_phys_page(dst_page) : -1;
                }
            }
            for (int s = S8; s < 8; ++s) {
                sids_dst[s] = chunk_sid[0];
                kvt_dst[s]  = 0;
                for (int k = 0; k < 4; ++k) {
                    c_sl_dst[(size_t) s * 4 + (size_t) k] = qwen4exp_dflash2::DF2_KV_SLOTS;
                    c_p_dst[(size_t) s * 4 + (size_t) k]  = -1;
                    n_p_dst[(size_t) s * 4 + (size_t) k]  = 0;
                }
            }
            *(int32_t *) df2.d8_active_slots->vir = S8;
            flush_range(df2.d8_in_arena, df2.d8_in_arena->vir, df2.d8_in_arena->size);

            df2_state::commit_batch_job jobs[8];
            int n_ov = 0;
            for (int s = 0; s < S8; ++s) {
                if (!do_ov[s]) {
                    continue;
                }
                const int sid = chunk_sid[s];
                const bool is_act = (sid == active_slot);
                const bool ucpu   = is_act ? df2.use_cpu_v8_out : slots[(size_t) sid].df2_use_cpu_v8_out;
                auto & j = jobs[n_ov++];
                j.sid          = sid;
                j.next_c0      = ov_next_c0[s];
                j.accept_row   = ov_acc_row[s];
                j.phys_page    = ov_phys_page[s];
                j.use_cpu      = ucpu;
                j.ple_state    = &slots[(size_t) sid].ple_state;
                j.commit_arena = &slots[(size_t) sid].df2_v8_commit_arena;
                j.ple_src      = ucpu
                    ? (is_act ? df2.cpu_ple_norm.data() : slots[(size_t) sid].df2_cpu_ple_norm.data())
                    : (const uint16_t *) slots[(size_t) sid].df2_v8_ple_norm->vir;
                j.tail_src     = ucpu
                    ? (is_act ? df2.cpu_qsa_tail_rows.data() : slots[(size_t) sid].df2_cpu_qsa_tail_rows.data())
                    : (const uint16_t *) slots[(size_t) sid].df2_v8_qsa_tail_rows->vir;
            }
            if (n_ov > 0) {
                df2_start_commit_batch_async(jobs, n_ov);
            }

            df2.k_draft_8x4.run("qwen4exp df2_draft_8x4");

            if (n_ov > 0) {
                df2_wait_commit_async();
            }

            invalidate_range(df2.d8_out_arena, df2.d8_out_arena->vir, df2.d8_out_arena->size);
            const float   * t16v = (const float *)   df2.d8_top16_vals->vir;
            const int32_t * t16i = (const int32_t *) df2.d8_top16_ids->vir;
            const float   * selh = (const float *)   df2.d8_sel_hidden->vir;

            axera_timer tsel("qwen4exp df2_selector_8x4");
            for (int s = 0; s < S8; ++s) {
                const int r   = chunk_idx[s];
                const int sid = chunk_sid[s];
                switch_slot(sid);
                if (do_ov[s]) {
                    df2.pending_nprev   = ov_acc_row[s] + 1;
                    df2.pending_prev_c0 = ov_round_c0[s];
                    df2.prev_slot       = df2.out_slot;
                    df2.out_slot        = 1 - df2.out_slot;
                    tok_hist.resize((size_t) ov_next_c0[s]);
                    pos_hist.resize((size_t) ov_next_c0[s] * 4);
                    cell           = ov_next_c0[s];
                    ver_pending    = false;
                    ver_fused_mode = false;
                    ver_df2_mode   = false;
                    ver_c0         = -1;
                    ver_pos0       = -1;
                    ver_rows       = 0;
                    df2.defer_commit_valid = false;
                }
                for (int k = 0; k < saved_n_ctx[s]; ++k) {
                    if (df2.accept_ctx_pos[(size_t) k] >= 0) {
                        df2.kv_ring.record(saved_csl[s][k], df2.accept_ctx_pos[(size_t) k]);
                    }
                }
                df2.accept_ctx_n = 0;

                out_got[r] = qwen4exp_dflash2::dflash2_selector_walk(
                    safe_anchors[s], vocab, chunk_want[s],
                    t16v + (size_t) s * 3 * 16,
                    t16i + (size_t) s * 3 * 16,
                    selh + (size_t) s * 3 * 256,
                    df2.pred_codebook,
                    df2.succ_codebook,
                    out_ids + (size_t) r * 7,
                    p_min);
            }
            return n_reqs;
        }
    }

    if (!df2.has_draft_4x8) {
        for (int r = 0; r < n_reqs; ++r) {
            if (n_slots > 1) {
                switch_slot(std::clamp<int>(seq_ids[r], 0, n_slots - 1));
            }
            out_got[r] = run_df2_draft_direct(anchor_ids[r], anchor_pos[r], n_max[r], p_min, out_ids + (size_t) r * 7);
        }
        return n_reqs;
    }

    for (int i = 0; i < n_reqs; ) {
        // Pack up to 4 distinct-slot requests with want > 0 into one draft_4x8 launch
        int chunk_idx[4];
        int chunk_sid[4];
        int chunk_want[4];
        uint32_t used_mask = 0;
        int S = 0;
        while (i < n_reqs && S < 4) {
            const int want = std::min(std::max(0, n_max[i]), qwen4exp_dflash2::DF2_DRAFT_MAX);
            if (want == 0) {
                out_got[i] = 0;
                ++i;
                continue;
            }
            const int sid = std::clamp<int>(seq_ids[i], 0, n_slots - 1);
            if (used_mask & (1u << sid)) {
                break;
            }
            used_mask |= (1u << sid);
            chunk_idx[S]  = i;
            chunk_sid[S]  = sid;
            chunk_want[S] = want;
            ++S;
            ++i;
        }
        if (S == 0) {
            continue;
        }
        if (S == 1) {
            const int r = chunk_idx[0];
            switch_slot(chunk_sid[0]);
            out_got[r] = run_df2_draft_direct(anchor_ids[r], anchor_pos[r], chunk_want[0], p_min, out_ids + (size_t) r * 7);
            continue;
        }

        // Batched S=2..4 path using qwen4_dflash2_draft_4x8
        int32_t safe_anchors[4] = {};
        int     saved_n_ctx[4]  = {};
        int32_t saved_csl[4][8] = {};
        bool    do_ov[4]        = {};
        int64_t ov_next_c0[4]   = {};
        int     ov_acc_row[4]   = {};
        int64_t ov_round_c0[4]  = {};
        int32_t ov_phys_page[4] = { -1, -1, -1, -1 };

        int32_t  * sids_dst = (int32_t *)  df2.d4_slot_ids->vir;
        int32_t  * kvt_dst  = (int32_t *)  df2.d4_kv_tiles_active->vir;
        uint16_t * n_dst    = (uint16_t *) df2.d4_noise_embd->vir;
        uint16_t * c_dst    = (uint16_t *) df2.d4_ctx_raw->vir;
        int32_t  * c_sl_dst = (int32_t *)  df2.d4_ctx_slots->vir;
        int32_t  * c_p_dst  = (int32_t *)  df2.d4_ctx_pos->vir;
        int32_t  * n_p_dst  = (int32_t *)  df2.d4_noise_pos->vir;
        int32_t  * kvp_dst  = (int32_t *)  df2.d4_kv_pos->vir;
        uint16_t * ccos_dst = (uint16_t *) df2.d4_ctx_cos->vir;
        uint16_t * csin_dst = (uint16_t *) df2.d4_ctx_sin->vir;
        uint16_t * ncos_dst = (uint16_t *) df2.d4_noise_cos->vir;
        uint16_t * nsin_dst = (uint16_t *) df2.d4_noise_sin->vir;

        for (int s = 0; s < S; ++s) {
            const int r   = chunk_idx[s];
            const int sid = chunk_sid[s];
            const int32_t apos = anchor_pos[r];
            switch_slot(sid);
            df2_trim_from(apos);
            flush_df2_tail_ctx();

            sids_dst[s] = sid;
            const int32_t safe_anchor = (anchor_ids[r] >= 0 && anchor_ids[r] < tok_table->ne[1]) ? anchor_ids[r] : 0;
            safe_anchors[s] = safe_anchor;
            // Only overwrite row 0 of noise_embd[s]; rows 1..7 hold permanent mask_embd_bf16!
            q8_row(tok_data + (size_t) safe_anchor * tok_row_bytes, hidden,
                   (ggml_bf16_t *) (n_dst + (size_t) s * 8 * (size_t) hidden));
            df2.last_anchor_id = safe_anchor;

            const int n_ctx = std::min(df2.accept_ctx_n, 8);
            saved_n_ctx[s] = n_ctx;
            uint16_t * cs_raw = c_dst + (size_t) s * 8 * (size_t) hidden;
            int32_t  * cs_sl  = c_sl_dst + (size_t) s * 8;
            int32_t  * cs_pos = c_p_dst  + (size_t) s * 8;
            int32_t  ctx_rope_pos[8];
            if (n_ctx > 0) {
                std::memcpy(cs_raw, df2.accept_ctx_raw.data(), (size_t) n_ctx * (size_t) hidden * sizeof(uint16_t));
            }
            if (n_ctx < 8) {
                std::memset(cs_raw + (size_t) n_ctx * (size_t) hidden, 0,
                            (size_t) (8 - n_ctx) * (size_t) hidden * sizeof(uint16_t));
            }
            for (int k = 0; k < 8; ++k) {
                if (k < n_ctx && df2.accept_ctx_pos[(size_t) k] >= 0) {
                    const int32_t p  = df2.accept_ctx_pos[(size_t) k];
                    const int32_t sl = qwen4exp_dflash2::dflash2_kv_ring::slot_of(p);
                    cs_sl[k]         = sl;
                    saved_csl[s][k]  = sl;
                    cs_pos[k]        = p;
                    ctx_rope_pos[k]  = p;
                    df2.kv_ring.pos[(size_t) sl] = -1;
                } else {
                    cs_sl[k]         = qwen4exp_dflash2::DF2_KV_SLOTS;
                    saved_csl[s][k]  = qwen4exp_dflash2::DF2_KV_SLOTS;
                    cs_pos[k]        = -1;
                    ctx_rope_pos[k]  = 0;
                }
            }

            int32_t * ns_pos = n_p_dst + (size_t) s * 8;
            for (int k = 0; k < 8; ++k) {
                ns_pos[k] = apos + k;
            }
            std::memcpy(kvp_dst + (size_t) s * qwen4exp_dflash2::DF2_KV_SLOTS,
                        df2.kv_ring.pos.data(),
                        qwen4exp_dflash2::DF2_KV_SLOTS * sizeof(int32_t));
            kvt_dst[s] = df2.kv_ring.active_tiles();

            qwen4exp_dflash2::dflash2_fill_rope_128(ctx_rope_pos, 8, df2.rope_theta,
                                                    ccos_dst + (size_t) s * 8 * 128,
                                                    csin_dst + (size_t) s * 8 * 128);
            qwen4exp_dflash2::dflash2_fill_rope_128(ns_pos, 8, df2.rope_theta,
                                                    ncos_dst + (size_t) s * 8 * 128,
                                                    nsin_dst + (size_t) s * 8 * 128);

            const bool ov = overlap_on && df2.commit_started && df2.defer_commit_valid &&
                ver_pending && ver_df2_mode &&
                df2.defer_commit_round_c0 == ver_c0 &&
                df2.defer_commit_next_c0 == ver_c0 + df2.defer_commit_accept_row + 1 &&
                df2.defer_commit_next_pos == apos;
            if (ov) {
                do_ov[s]       = true;
                ov_next_c0[s]  = df2.defer_commit_next_c0;
                ov_acc_row[s]  = df2.defer_commit_accept_row;
                ov_round_c0[s] = df2.defer_commit_round_c0;
                const int64_t dst_page = ov_next_c0[s] / PAGE;
                const bool page_mapped = dst_page >= 0 && dst_page < pages_dec &&
                    (n_slots <= 1 || dst_page < (int64_t) cur_phys_pages.size());
                ov_phys_page[s] = page_mapped ? slot_phys_page(dst_page) : -1;
            }
        }
        // Safely populate inactive lanes S..3
        for (int s = S; s < 4; ++s) {
            sids_dst[s] = chunk_sid[0];
            kvt_dst[s]  = 0;
            for (int k = 0; k < 8; ++k) {
                c_sl_dst[(size_t) s * 8 + (size_t) k] = qwen4exp_dflash2::DF2_KV_SLOTS;
                c_p_dst[(size_t) s * 8 + (size_t) k]  = -1;
                n_p_dst[(size_t) s * 8 + (size_t) k]  = 0;
            }
        }
        *(int32_t *) df2.d4_active_slots->vir = S;
        flush_range(df2.d4_in_arena, df2.d4_in_arena->vir, df2.d4_in_arena->size);

        // Capture stable pointers AFTER the slot-prep loop so no switch_slot mutates vectors during NPU run!
        df2_state::commit_batch_job jobs[4];
        int n_ov = 0;
        for (int s = 0; s < S; ++s) {
            if (!do_ov[s]) {
                continue;
            }
            const int sid = chunk_sid[s];
            const bool is_act = (sid == active_slot);
            const bool ucpu   = is_act ? df2.use_cpu_v8_out : slots[(size_t) sid].df2_use_cpu_v8_out;
            auto & j = jobs[n_ov++];
            j.sid          = sid;
            j.next_c0      = ov_next_c0[s];
            j.accept_row   = ov_acc_row[s];
            j.phys_page    = ov_phys_page[s];
            j.use_cpu      = ucpu;
            j.ple_state    = &slots[(size_t) sid].ple_state;
            j.commit_arena = &slots[(size_t) sid].df2_v8_commit_arena;
            j.ple_src      = ucpu
                ? (is_act ? df2.cpu_ple_norm.data() : slots[(size_t) sid].df2_cpu_ple_norm.data())
                : (const uint16_t *) slots[(size_t) sid].df2_v8_ple_norm->vir;
            j.tail_src     = ucpu
                ? (is_act ? df2.cpu_qsa_tail_rows.data() : slots[(size_t) sid].df2_cpu_qsa_tail_rows.data())
                : (const uint16_t *) slots[(size_t) sid].df2_v8_qsa_tail_rows->vir;
        }
        if (n_ov > 0) {
            df2_start_commit_batch_async(jobs, n_ov);
        }

        df2.k_draft_4x8.run("qwen4exp df2_draft_4x8");

        if (n_ov > 0) {
            df2_wait_commit_async();
        }

        invalidate_range(df2.d4_out_arena, df2.d4_out_arena->vir, df2.d4_out_arena->size);
        const float   * t16v = (const float *)   df2.d4_top16_vals->vir;
        const int32_t * t16i = (const int32_t *) df2.d4_top16_ids->vir;
        const float   * selh = (const float *)   df2.d4_sel_hidden->vir;

        axera_timer tsel("qwen4exp df2_selector_4x8");
        for (int s = 0; s < S; ++s) {
            const int r   = chunk_idx[s];
            const int sid = chunk_sid[s];
            switch_slot(sid);
            if (do_ov[s]) {
                df2.pending_nprev   = ov_acc_row[s] + 1;
                df2.pending_prev_c0 = ov_round_c0[s];
                df2.prev_slot       = df2.out_slot;
                df2.out_slot        = 1 - df2.out_slot;
                tok_hist.resize((size_t) ov_next_c0[s]);
                pos_hist.resize((size_t) ov_next_c0[s] * 4);
                cell           = ov_next_c0[s];
                ver_pending    = false;
                ver_fused_mode = false;
                ver_df2_mode   = false;
                ver_c0         = -1;
                ver_pos0       = -1;
                ver_rows       = 0;
                df2.defer_commit_valid = false;
            }
            for (int k = 0; k < saved_n_ctx[s]; ++k) {
                if (df2.accept_ctx_pos[(size_t) k] >= 0) {
                    df2.kv_ring.record(saved_csl[s][k], df2.accept_ctx_pos[(size_t) k]);
                }
            }
            df2.accept_ctx_n = 0;

            out_got[r] = qwen4exp_dflash2::dflash2_selector_walk(
                safe_anchors[s], vocab, chunk_want[s],
                t16v + (size_t) s * 7 * 16,
                t16i + (size_t) s * 7 * 16,
                selh + (size_t) s * 7 * 256,
                df2.pred_codebook,
                df2.succ_codebook,
                out_ids + (size_t) r * 7,
                p_min);
        }
    }
    return n_reqs;
}

ggml_status qwen4exp::run_df2_verify_4x8_chunk(
    const slot_run * chunk, int S, const int32_t * text_tokens,
    const int32_t * pos, const int32_t * p4, bool mr,
    ggml_tensor * logits, const int * graph_to_out,
    multi_argmax_sink * argmax_sink) {
    GGML_ASSERT(df2.ready && df2.has_verify_4x8 && S >= 2 && S <= 4);

    int64_t slot_c0[4]    = {};
    bool    slot_mrope[4] = {};

    ggml_bf16_t * tok_base  = (ggml_bf16_t *) df2.v4_tok_embd->vir;
    ggml_bf16_t * ple_base  = (ggml_bf16_t *) df2.v4_ple_embd->vir;
    int32_t     * sids_dst  = (int32_t *)     df2.v4_slot_ids->vir;
    int32_t     * nprev_dst = (int32_t *)     df2.v4_nprev_i->vir;
    float       * sa_dst    = (float *)       df2.v4_state_active_f->vir;
    int32_t     * vr_dst    = (int32_t *)     df2.v4_verify_rows->vir;
    int32_t     * pdel_dst  = (int32_t *)     df2.v4_prev_delta_idx->vir;
    int32_t     * odel_dst  = (int32_t *)     df2.v4_out_delta_idx->vir;
    int32_t     * pos_dst   = (int32_t *)     df2.v4_positions->vir;
    int32_t     * kvl_dst   = (int32_t *)     df2.v4_kv_lengths->vir;
    int32_t     * cloc_dst  = (int32_t *)     df2.v4_cache_locations->vir;
    int32_t     * pg_dst    = (int32_t *)     df2.v4_pages->vir;
    ggml_bf16_t * qc_dst    = (ggml_bf16_t *) df2.v4_q_cos->vir;
    ggml_bf16_t * qs_dst    = (ggml_bf16_t *) df2.v4_q_sin->vir;
    ggml_bf16_t * ic_dst    = (ggml_bf16_t *) df2.v4_index_cos->vir;
    ggml_bf16_t * is_dst    = (ggml_bf16_t *) df2.v4_index_sin->vir;
    int32_t     * cbb_dst   = (int32_t *)     df2.v4_cos_block_base->vir;

    // 1) Prepare all S slots in-place (serial slot metadata + single parallel token/PLE gather)
    tok_ple_slot_req tp_reqs[4];
    const int n_prev_max = std::min(8, std::max(0, ngram.ngram_size - 1));
    const bool use_batch_tp = (ngram.ngram_size - 1 <= 8);
    for (int s = 0; s < S; ++s) {
        const slot_run & rn = chunk[s];
        const int sid = rn.slot;
        const int len = rn.len;
        const int32_t * rtoks = text_tokens + rn.r0;
        const int32_t * rpos  = pos + rn.r0;
        const int32_t * rp4   = p4 + (size_t) rn.r0 * 4;

        switch_slot(sid);
        int64_t last_max_pos = -1;
        if (cell > 0 && pos_hist.size() >= (size_t) cell * 4) {
            const size_t base = (size_t) (cell - 1) * 4;
            last_max_pos = std::max({ (int64_t) pos_hist[base], (int64_t) pos_hist[base + 1], (int64_t) pos_hist[base + 2] });
        }
        const auto route = qwen4exp_mtp::resolve_batch_route(
            mr, false, false, (int64_t) rpos[0], cell, last_max_pos,
            ver_pending, ver_c0, ver_pos0, ver_rows);
        if (route.invalid || route.c0 <= 0) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        const int64_t c0   = route.c0;
        const bool mrope   = route.mrope;
        slot_c0[s]    = c0;
        slot_mrope[s] = mrope;

        if (ver_pending) {
            verify_rewind(c0);
        }
        if ((int64_t) tok_hist.size() != c0 || cell != c0) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (!ensure_slot_pages(c0 + len)) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        last_was_mrope = mrope;
        pos_hist.insert(pos_hist.end(), rp4, rp4 + (size_t) len * 4);

        const int32_t first_lpos = mrope ? rp4[0] : rpos[0];
        df2_trim_from(first_lpos);
        if (len == 1) {
            df2_promote_accept_to_tail();
        }
        df2.defer_commit_valid = false;
        if (state_owner == state_side::prefill) {
            copy_prefill_to_decode(true);
        }
        state_owner = state_side::decode;

        // Direct Q8_0 -> BF16 token & PLE embedding gather into v4_in_arena
        ggml_bf16_t * td = tok_base + (size_t) s * 8 * (size_t) hidden;
        ggml_bf16_t * pd = ple_base + (size_t) s * 8 * (size_t) hidden;
        if (use_batch_tp) {
            auto & rq = tp_reqs[s];
            rq.tokens  = rtoks;
            rq.len     = len;
            rq.c0      = c0;
            rq.n_prev  = (int) std::min<int64_t>(c0, n_prev_max);
            for (int k = 0; k < rq.n_prev; ++k) {
                rq.prev[k] = tok_hist[(size_t) (c0 - 1 - k)];
            }
            rq.tok_dst = td;
            rq.ple_dst = pd;
        } else {
            for (int r = 0; r < len; ++r) {
                const int64_t id = rtoks[r];
                if (id < 0 || id >= tok_table->ne[1]) {
                    GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id, (long long) tok_table->ne[1]);
                }
                q8_row(tok_data + (size_t) id * tok_row_bytes, hidden, td + (size_t) r * (size_t) hidden);
            }
            gather_ngram(rtoks, len, c0, true, false, nullptr, 0, -1, 0, pd);
        }
        if (len < 8) {
            std::memset(td + (size_t) len * (size_t) hidden, 0, (size_t) (8 - len) * (size_t) hidden * sizeof(ggml_bf16_t));
            std::memset(pd + (size_t) len * (size_t) hidden, 0, (size_t) (8 - len) * (size_t) hidden * sizeof(ggml_bf16_t));
        }

        const int32_t nprev_val = df2.pending_nprev;
        const float   sa_val    = ((nprev_val > 0 ? df2.pending_prev_c0 : c0) > 0) ? 1.0f : 0.0f;
        const int32_t cbb       = (int32_t) std::max<int64_t>(c0 / index_compress - 1, 0);

        sids_dst[s]          = sid;
        nprev_dst[s]         = nprev_val;
        sa_dst[s]            = sa_val;
        vr_dst[s]            = len;
        pdel_dst[s]          = sid * 2 + df2.prev_slot;
        odel_dst[s]          = sid * 2 + df2.out_slot;
        kvl_dst[s]           = (int32_t) (c0 + len);
        cloc_dst[s * 2 + 0]  = (int32_t) (c0 / PAGE);
        cloc_dst[s * 2 + 1]  = (int32_t) (c0 % PAGE);
        cbb_dst[s]           = cbb;

        int32_t * ps = pos_dst + (size_t) s * 8;
        for (int r = 0; r < 8; ++r) {
            ps[r] = (int32_t) (c0 + r);
        }
        int32_t * pgs = pg_dst + (size_t) s * 1024;
        static const bool mu_host_opt = std::getenv("GGML_AXERA_Q4E_MU_HOST_OPT") == nullptr ||
                                        std::atoi(std::getenv("GGML_AXERA_Q4E_MU_HOST_OPT")) != 0;
        if (!mu_host_opt || df2.v4_lane_sid[(size_t) s] != sid || df2.v4_lane_pages_ver[(size_t) s] != cur_pages_ver) {
            const int32_t fb_page = cur_phys_pages.empty() ? 0 : cur_phys_pages.back();
            const int n_pp = (int) cur_phys_pages.size();
            for (int p = 0; p < 1024; ++p) {
                pgs[p] = (p < n_pp) ? cur_phys_pages[(size_t) p] : fb_page;
            }
            df2.v4_lane_sid[(size_t) s]       = sid;
            df2.v4_lane_pages_ver[(size_t) s] = cur_pages_ver;
        }

        ggml_bf16_t * qc = qc_dst + (size_t) s * 8 * (size_t) rotary;
        ggml_bf16_t * qs = qs_dst + (size_t) s * 8 * (size_t) rotary;
        for (int r = 0; r < 8; ++r) {
            const int rr = std::min(r, len - 1);
            for (int j = 0; j < rotary; ++j) {
                const int64_t a = mrope ? (int64_t) rp4[(size_t) rr * 4 + (size_t) (j % 3)] : (c0 + rr);
                const int64_t ac = std::min(std::max<int64_t>(a, 0), context - 1);
                qc[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_cos[(size_t) ac * (size_t) rotary + (size_t) j]);
                qs[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_sin[(size_t) ac * (size_t) rotary + (size_t) j]);
            }
        }
        ggml_bf16_t * ic = ic_dst + (size_t) s * 4 * (size_t) rotary;
        ggml_bf16_t * is = is_dst + (size_t) s * 4 * (size_t) rotary;
        for (int r = 0; r < 4; ++r) {
            const int64_t a = std::min<int64_t>((int64_t) index_compress * ((int64_t) cbb + r), context - 1);
            for (int j = 0; j < rotary; ++j) {
                const int64_t pa = mrope ? (int64_t) pos_at(a, j % 3, rp4, c0, len) : a;
                const int64_t ac = std::min(std::max<int64_t>(pa, 0), context - 1);
                ic[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_cos[(size_t) ac * (size_t) rotary + (size_t) j]);
                is[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_sin[(size_t) ac * (size_t) rotary + (size_t) j]);
            }
        }
    }

    if (use_batch_tp) {
        gather_tok_ple_batch(tp_reqs, S);
    }

    // 2) Safely populate inactive lanes S..3
    for (int s = S; s < 4; ++s) {
        const int sid0 = chunk[0].slot;
        sids_dst[s]         = sid0;
        nprev_dst[s]        = 0;
        sa_dst[s]           = 0.0f;
        vr_dst[s]           = 1;
        pdel_dst[s]         = sid0 * 2 + 0;
        odel_dst[s]         = sid0 * 2 + 1;
        kvl_dst[s]          = 1;
        cloc_dst[s * 2 + 0] = 0;
        cloc_dst[s * 2 + 1] = 0;
        cbb_dst[s]          = 0;
        for (int r = 0; r < 8; ++r) {
            pos_dst[(size_t) s * 8 + (size_t) r] = r;
        }
        if (df2.v4_lane_sid[(size_t) s] != sid0 || df2.v4_lane_pages_ver[(size_t) s] != df2.v4_lane_pages_ver[0]) {
            std::memcpy(pg_dst + (size_t) s * 1024, pg_dst, 1024 * sizeof(int32_t));
            df2.v4_lane_sid[(size_t) s]       = sid0;
            df2.v4_lane_pages_ver[(size_t) s] = df2.v4_lane_pages_ver[0];
        }
        std::memset(tok_base + (size_t) s * 8 * (size_t) hidden, 0, 8 * (size_t) hidden * sizeof(ggml_bf16_t));
        std::memset(ple_base + (size_t) s * 8 * (size_t) hidden, 0, 8 * (size_t) hidden * sizeof(ggml_bf16_t));
    }
    *(int32_t *) df2.v4_active_slots->vir = S;
    flush_range(df2.v4_in_arena, df2.v4_in_arena->vir, df2.v4_in_arena->size);

    // 3) Run fused 40L 4x8 Verify!
    df2.k_verify_4x8.run("qwen4exp df2_verify_4x8");

    // 4) Coalesced invalidate of outputs
    invalidate_range(df2.v4_out_fast_arena, df2.v4_out_fast_arena->vir, df2.v4_out_fast_arena->size);
    invalidate_range(df2.v4_commit_arena,   df2.v4_commit_arena->vir,   df2.v4_commit_arena->size);

    // 5) Publish outputs (0.00 ms greedy argmax sink OR 1.77 ms lm_head32 OR lm_head8 fallback)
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
            bool fast_published = false;
            if (axera::argmax_wanted() && argmax_sink && argmax_sink->active && argmax_sink->all_ok) {
                const int32_t * raw_ids  = (const int32_t *) df2.v4_argmax_ids->vir;
                const float   * raw_vals = (const float *)   df2.v4_argmax_vals->vir;
                int32_t pids[32];
                float   pvals[32];
                for (int i = 0; i < pub_n; ++i) {
                    pids[i]  = raw_ids[src_rows[i]];
                    pvals[i] = raw_vals[src_rows[i]];
                }
                if (axera::argmax_can_publish(pids, pub_n)) {
                    for (int i = 0; i < pub_n; ++i) {
                        const int dr = dst_rows[i];
                        argmax_sink->pids[(size_t) dr]  = pids[i];
                        argmax_sink->pvals[(size_t) dr] = pvals[i];
                        ++argmax_sink->filled;
                        float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                        if (pids[i] >= 0 && pids[i] < vocab) {
                            d[pids[i]] = pvals[i];
                        }
                    }
                    fast_published = true;
                } else {
                    argmax_sink->all_ok = false;
                }
            }
            if (!fast_published) {
                if (argmax_sink) {
                    argmax_sink->all_ok = false;
                }
                bool used_h32 = false;
                if (df2.has_lm_head32 && df2.v4_h32_out_slot >= 0) {
                    if (!df2.v4_logits) {
                        const size_t need = 32ULL * (size_t) vocab * sizeof(float);
                        size_t cmm_free = 0, cmm_total = 0;
                        axera_cmm_memory(&cmm_free, &cmm_total);
                        if (cmm_free == 0 || cmm_free >= need + (16ULL << 20)) {
                            df2.v4_logits = axera_cmm_try_alloc_raw(need);
                            if (df2.v4_logits) {
                                df2.k_lm_head32.out[(size_t) df2.v4_h32_out_slot] = axera_io(df2.v4_logits, need);
                                GGML_LOG_INFO("axera qwen4exp dflash2: lazy-allocated v4_logits (%.1f MiB)\n",
                                              need / 1048576.0);
                            }
                        }
                    }
                    if (df2.v4_logits) {
                        df2.k_lm_head32.run("qwen4exp df2_lm_head32");
                        publish_many(df2.v4_logits, src_rows, dst_rows, pub_n, logits, slot_c0[0]);
                        used_h32 = true;
                    }
                }
                if (!used_h32) {
                    // CMM-safe fallback using existing 8-row lm_head8 + v8_logits per active slot
                    constexpr size_t SLICE_H_B = 8ULL * 2048 * 2;
                    invalidate_range(df2.v4_h_final, df2.v4_h_final->vir, (size_t) S * SLICE_H_B);
                    for (int s = 0; s < S; ++s) {
                        const slot_run & rn = chunk[s];
                        int s_src[8], s_dst[8], s_n = 0;
                        for (int r = 0; r < rn.len; ++r) {
                            const int dr = graph_to_out[rn.r0 + r];
                            if (dr >= 0) {
                                s_src[s_n] = r;
                                s_dst[s_n] = dr;
                                ++s_n;
                            }
                        }
                        if (s_n == 0) continue;
                        std::memcpy(df2.v8_h_final->vir, (const uint8_t *) df2.v4_h_final->vir + (size_t) s * SLICE_H_B, SLICE_H_B);
                        flush_range(df2.v8_h_final, df2.v8_h_final->vir, SLICE_H_B);
                        df2.k_lm_head8.run("qwen4exp df2_lm_head8");
                        publish_many(df2.v8_logits, s_src, s_dst, s_n, logits, slot_c0[s]);
                    }
                }
            }
        }
    }

    // 6) Copy per-slot outputs into cached CPU shadow buffers & update slot state
    const uint16_t * ctx_base  = (const uint16_t *) df2.v4_ctx_raw->vir;
    const uint16_t * ple_out   = (const uint16_t *) df2.v4_ple_norm->vir;
    const uint16_t * tail_out  = (const uint16_t *) df2.v4_qsa_tail_rows->vir;
    static const bool mu_host_opt_post = std::getenv("GGML_AXERA_Q4E_MU_HOST_OPT") == nullptr ||
                                         std::atoi(std::getenv("GGML_AXERA_Q4E_MU_HOST_OPT")) != 0;
    struct shadow_copy_job {
        uint16_t * dst_ctx;
        uint16_t * dst_ple;
        uint16_t * dst_tail;
        int        s;
        int        len;
    };
    shadow_copy_job copy_jobs[4];
    int n_copy_jobs = 0;
    if (mu_host_opt_post && S >= 2) {
        for (int s = 0; s < S; ++s) {
            const int sid = chunk[s].slot;
            const int len = chunk[s].len;
            const bool is_act = (sid == active_slot);
            auto & v_ctx  = is_act ? df2.cpu_ctx_raw       : slots[(size_t) sid].df2_cpu_ctx_raw;
            auto & v_ple  = is_act ? df2.cpu_ple_norm      : slots[(size_t) sid].df2_cpu_ple_norm;
            auto & v_tail = is_act ? df2.cpu_qsa_tail_rows : slots[(size_t) sid].df2_cpu_qsa_tail_rows;
            if (v_ctx.size() < 8 * (size_t) hidden) {
                v_ctx.resize(8 * (size_t) hidden);
                v_ple.resize(8 * 8192);
                v_tail.resize(8 * 10 * 4 * 128);
            }
            copy_jobs[n_copy_jobs++] = { v_ctx.data(), v_ple.data(), v_tail.data(), s, len };
        }
        axera_host_pool().run(n_copy_jobs, [&](int64_t ji) {
            const auto & j = copy_jobs[ji];
            std::memcpy(j.dst_ctx,  ctx_base + (size_t) j.s * 8 * (size_t) hidden,      (size_t) j.len * (size_t) hidden * sizeof(uint16_t));
            std::memcpy(j.dst_ple,  ple_out  + (size_t) j.s * 8 * 8192,                 (size_t) j.len * 8192 * sizeof(uint16_t));
            std::memcpy(j.dst_tail, tail_out + (size_t) j.s * 8 * 10 * 4 * 128,         (size_t) j.len * 10 * 4 * 128 * sizeof(uint16_t));
        });
    }
    for (int s = 0; s < S; ++s) {
        const slot_run & rn = chunk[s];
        const int sid = rn.slot;
        const int len = rn.len;
        const int64_t c0 = slot_c0[s];
        const bool mrope = slot_mrope[s];
        const int32_t * rtoks = text_tokens + rn.r0;
        const int32_t * rpos  = pos + rn.r0;
        const int32_t * rp4   = p4 + (size_t) rn.r0 * 4;

        switch_slot(sid);
        df2.pending_nprev = 0;
        df2.last_v8_rows  = len;
        for (int r = 0; r < len; ++r) {
            df2.last_v8_pos[(size_t) r] = mrope ? rp4[(size_t) r * 4] : rpos[r];
        }

        if (n_copy_jobs == 0) {
            if (df2.cpu_ctx_raw.size() < 8 * (size_t) hidden) {
                df2.cpu_ctx_raw.resize(8 * (size_t) hidden);
                df2.cpu_ple_norm.resize(8 * 8192);
                df2.cpu_qsa_tail_rows.resize(8 * 10 * 4 * 128);
            }
            std::memcpy(df2.cpu_ctx_raw.data(),
                        ctx_base + (size_t) s * 8 * (size_t) hidden,
                        (size_t) len * (size_t) hidden * sizeof(uint16_t));
            std::memcpy(df2.cpu_ple_norm.data(),
                        ple_out + (size_t) s * 8 * 8192,
                        (size_t) len * 8192 * sizeof(uint16_t));
            std::memcpy(df2.cpu_qsa_tail_rows.data(),
                        tail_out + (size_t) s * 8 * 10 * 4 * 128,
                        (size_t) len * 10 * 4 * 128 * sizeof(uint16_t));
        }
        df2.use_cpu_v8_out = true;

        if (len >= 2) {
            ver_c0         = c0;
            ver_pos0       = mrope ? (int64_t) rp4[0] : (int64_t) rpos[0];
            ver_rows       = len;
            ver_pending    = true;
            ver_fused_mode = false;
            ver_df2_mode   = true;
        } else {
            commit_df2_row(c0 + 1, 0, c0);
            if (!warmup_active()) {
                const size_t old_n = df2.tail_ctx_pos.size();
                df2.tail_ctx_pos.resize(old_n + 1);
                df2.tail_ctx_raw.resize((old_n + 1) * (size_t) hidden);
                df2.tail_ctx_pos[old_n] = df2.last_v8_pos[0];
                std::memcpy(df2.tail_ctx_raw.data() + old_n * (size_t) hidden,
                            df2.cpu_ctx_raw.data(), (size_t) hidden * sizeof(uint16_t));
                if (df2.tail_ctx_pos.size() >= PREFILL_ROWS) {
                    flush_df2_tail_ctx();
                }
            }
        }

        cell = c0 + len;
        tok_hist.insert(tok_hist.end(), rtoks, rtoks + len);
        if ((int64_t) tok_hist.size() != cell) {
            GGML_ABORT("axera qwen4exp: verify_4x8 history %zu != cell %lld (slot=%d)\n",
                       tok_hist.size(), (long long) cell, sid);
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status qwen4exp::run_df2_verify_8x4_chunk(
    const slot_run * chunk, int S, const int32_t * text_tokens,
    const int32_t * pos, const int32_t * p4, bool mr,
    ggml_tensor * logits, const int * graph_to_out,
    multi_argmax_sink * argmax_sink) {
    GGML_ASSERT(df2.ready && df2.has_verify_8x4 && S >= 2 && S <= 8);

    int64_t slot_c0[8]    = {};
    bool    slot_mrope[8] = {};

    ggml_bf16_t * tok_base  = (ggml_bf16_t *) df2.v84_tok_embd->vir;
    ggml_bf16_t * ple_base  = (ggml_bf16_t *) df2.v84_ple_embd->vir;
    int32_t     * sids_dst  = (int32_t *)     df2.v84_slot_ids->vir;
    int32_t     * nprev_dst = (int32_t *)     df2.v84_nprev_i->vir;
    float       * sa_dst    = (float *)       df2.v84_state_active_f->vir;
    int32_t     * vr_dst    = (int32_t *)     df2.v84_verify_rows->vir;
    int32_t     * pdel_dst  = (int32_t *)     df2.v84_prev_delta_idx->vir;
    int32_t     * odel_dst  = (int32_t *)     df2.v84_out_delta_idx->vir;
    int32_t     * pos_dst   = (int32_t *)     df2.v84_positions->vir;
    int32_t     * kvl_dst   = (int32_t *)     df2.v84_kv_lengths->vir;
    int32_t     * cloc_dst  = (int32_t *)     df2.v84_cache_locations->vir;
    int32_t     * pg_dst    = (int32_t *)     df2.v84_pages->vir;
    ggml_bf16_t * qc_dst    = (ggml_bf16_t *) df2.v84_q_cos->vir;
    ggml_bf16_t * qs_dst    = (ggml_bf16_t *) df2.v84_q_sin->vir;
    ggml_bf16_t * ic_dst    = (ggml_bf16_t *) df2.v84_index_cos->vir;
    ggml_bf16_t * is_dst    = (ggml_bf16_t *) df2.v84_index_sin->vir;
    int32_t     * cbb_dst   = (int32_t *)     df2.v84_cos_block_base->vir;

    static const bool mu_host_opt = std::getenv("GGML_AXERA_Q4E_MU_HOST_OPT") == nullptr ||
                                    std::atoi(std::getenv("GGML_AXERA_Q4E_MU_HOST_OPT")) != 0;

    // 1) Prepare all S (2..8) slots in-place (T = 4 rows/slot)
    tok_ple_slot_req tp_reqs[8];
    const int n_prev_max = std::min(8, std::max(0, ngram.ngram_size - 1));
    const bool use_batch_tp = (ngram.ngram_size - 1 <= 8);
    for (int s = 0; s < S; ++s) {
        const slot_run & rn = chunk[s];
        const int sid = rn.slot;
        const int len = rn.len;
        GGML_ASSERT(len >= 1 && len <= 4);
        const int32_t * rtoks = text_tokens + rn.r0;
        const int32_t * rpos  = pos + rn.r0;
        const int32_t * rp4   = p4 + (size_t) rn.r0 * 4;

        switch_slot(sid);
        int64_t last_max_pos = -1;
        if (cell > 0 && pos_hist.size() >= (size_t) cell * 4) {
            const size_t base = (size_t) (cell - 1) * 4;
            last_max_pos = std::max({ (int64_t) pos_hist[base], (int64_t) pos_hist[base + 1], (int64_t) pos_hist[base + 2] });
        }
        const auto route = qwen4exp_mtp::resolve_batch_route(
            mr, false, false, (int64_t) rpos[0], cell, last_max_pos,
            ver_pending, ver_c0, ver_pos0, ver_rows);
        if (route.invalid || route.c0 <= 0) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        const int64_t c0 = route.c0;
        const bool mrope = route.mrope;
        slot_c0[s]    = c0;
        slot_mrope[s] = mrope;

        if (ver_pending) {
            verify_rewind(c0);
        }
        if ((int64_t) tok_hist.size() != c0 || cell != c0) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (!ensure_slot_pages(c0 + len)) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        last_was_mrope = mrope;
        pos_hist.insert(pos_hist.end(), rp4, rp4 + (size_t) len * 4);

        const int32_t first_lpos = mrope ? rp4[0] : rpos[0];
        df2_trim_from(first_lpos);
        if (len == 1) {
            df2_promote_accept_to_tail();
        }
        df2.defer_commit_valid = false;
        if (state_owner == state_side::prefill) {
            copy_prefill_to_decode(true);
        }
        state_owner = state_side::decode;

        ggml_bf16_t * td = tok_base + (size_t) s * 4 * (size_t) hidden;
        ggml_bf16_t * pd = ple_base + (size_t) s * 4 * (size_t) hidden;
        if (use_batch_tp) {
            auto & rq = tp_reqs[s];
            rq.tokens  = rtoks;
            rq.len     = len;
            rq.c0      = c0;
            rq.n_prev  = (int) std::min<int64_t>(c0, n_prev_max);
            for (int k = 0; k < rq.n_prev; ++k) {
                rq.prev[k] = tok_hist[(size_t) (c0 - 1 - k)];
            }
            rq.tok_dst = td;
            rq.ple_dst = pd;
        } else {
            for (int r = 0; r < len; ++r) {
                const int64_t id = rtoks[r];
                if (id < 0 || id >= tok_table->ne[1]) {
                    GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id, (long long) tok_table->ne[1]);
                }
                q8_row(tok_data + (size_t) id * tok_row_bytes, hidden, td + (size_t) r * (size_t) hidden);
            }
            gather_ngram(rtoks, len, c0, true, false, nullptr, 0, -1, 0, pd);
        }
        if (len < 4) {
            std::memset(td + (size_t) len * (size_t) hidden, 0, (size_t) (4 - len) * (size_t) hidden * sizeof(ggml_bf16_t));
            std::memset(pd + (size_t) len * (size_t) hidden, 0, (size_t) (4 - len) * (size_t) hidden * sizeof(ggml_bf16_t));
        }

        const int32_t nprev_val = df2.pending_nprev;
        const float   sa_val    = ((nprev_val > 0 ? df2.pending_prev_c0 : c0) > 0) ? 1.0f : 0.0f;
        const int32_t cbb       = (int32_t) std::max<int64_t>(c0 / index_compress - 1, 0);

        sids_dst[s]          = sid;
        nprev_dst[s]         = nprev_val;
        sa_dst[s]            = sa_val;
        vr_dst[s]            = len;
        pdel_dst[s]          = sid * 2 + df2.prev_slot;
        odel_dst[s]          = sid * 2 + df2.out_slot;
        kvl_dst[s]           = (int32_t) (c0 + len);
        cloc_dst[s * 2 + 0]  = (int32_t) (c0 / PAGE);
        cloc_dst[s * 2 + 1]  = (int32_t) (c0 % PAGE);
        cbb_dst[s]           = cbb;

        int32_t * ps = pos_dst + (size_t) s * 4;
        for (int r = 0; r < 4; ++r) {
            ps[r] = (int32_t) (c0 + r);
        }
        int32_t * pgs = pg_dst + (size_t) s * 1024;
        if (!mu_host_opt || df2.v84_lane_sid[(size_t) s] != sid || df2.v84_lane_pages_ver[(size_t) s] != cur_pages_ver) {
            const int32_t fb_page = cur_phys_pages.empty() ? 0 : cur_phys_pages.back();
            const int n_pp = (int) cur_phys_pages.size();
            for (int p = 0; p < 1024; ++p) {
                pgs[p] = (p < n_pp) ? cur_phys_pages[(size_t) p] : fb_page;
            }
            df2.v84_lane_sid[(size_t) s]       = sid;
            df2.v84_lane_pages_ver[(size_t) s] = cur_pages_ver;
        }

        ggml_bf16_t * qc = qc_dst + (size_t) s * 4 * (size_t) rotary;
        ggml_bf16_t * qs = qs_dst + (size_t) s * 4 * (size_t) rotary;
        for (int r = 0; r < 4; ++r) {
            const int rr = std::min(r, len - 1);
            for (int j = 0; j < rotary; ++j) {
                const int64_t a = mrope ? (int64_t) rp4[(size_t) rr * 4 + (size_t) (j % 3)] : (c0 + rr);
                const int64_t ac = std::min(std::max<int64_t>(a, 0), context - 1);
                qc[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_cos[(size_t) ac * (size_t) rotary + (size_t) j]);
                qs[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_sin[(size_t) ac * (size_t) rotary + (size_t) j]);
            }
        }
        ggml_bf16_t * ic = ic_dst + (size_t) s * 4 * (size_t) rotary;
        ggml_bf16_t * is = is_dst + (size_t) s * 4 * (size_t) rotary;
        for (int r = 0; r < 4; ++r) {
            const int64_t a = std::min<int64_t>((int64_t) index_compress * ((int64_t) cbb + r), context - 1);
            for (int j = 0; j < rotary; ++j) {
                const int64_t pa = mrope ? (int64_t) pos_at(a, j % 3, rp4, c0, len) : a;
                const int64_t ac = std::min(std::max<int64_t>(pa, 0), context - 1);
                ic[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_cos[(size_t) ac * (size_t) rotary + (size_t) j]);
                is[(size_t) r * (size_t) rotary + (size_t) j] = ggml_fp32_to_bf16(rope_sin[(size_t) ac * (size_t) rotary + (size_t) j]);
            }
        }
    }

    if (use_batch_tp) {
        gather_tok_ple_batch(tp_reqs, S);
    }

    // 2) Safely populate inactive lanes S..7
    for (int s = S; s < 8; ++s) {
        const int sid0 = chunk[0].slot;
        sids_dst[s]         = sid0;
        nprev_dst[s]        = 0;
        sa_dst[s]           = 0.0f;
        vr_dst[s]           = 1;
        pdel_dst[s]         = sid0 * 2 + 0;
        odel_dst[s]         = sid0 * 2 + 1;
        kvl_dst[s]          = 1;
        cloc_dst[s * 2 + 0] = 0;
        cloc_dst[s * 2 + 1] = 0;
        cbb_dst[s]          = 0;
        for (int r = 0; r < 4; ++r) {
            pos_dst[(size_t) s * 4 + (size_t) r] = r;
        }
        if (df2.v84_lane_sid[(size_t) s] != sid0 || df2.v84_lane_pages_ver[(size_t) s] != df2.v84_lane_pages_ver[0]) {
            std::memcpy(pg_dst + (size_t) s * 1024, pg_dst, 1024 * sizeof(int32_t));
            df2.v84_lane_sid[(size_t) s]       = sid0;
            df2.v84_lane_pages_ver[(size_t) s] = df2.v84_lane_pages_ver[0];
        }
        std::memset(tok_base + (size_t) s * 4 * (size_t) hidden, 0, 4 * (size_t) hidden * sizeof(ggml_bf16_t));
        std::memset(ple_base + (size_t) s * 4 * (size_t) hidden, 0, 4 * (size_t) hidden * sizeof(ggml_bf16_t));
    }
    *(int32_t *) df2.v84_active_slots->vir = S;
    flush_range(df2.v84_in_arena, df2.v84_in_arena->vir, df2.v84_in_arena->size);

    // 3) Run fused 40L 8x4 Verify!
    df2.k_verify_8x4.run("qwen4exp df2_verify_8x4");

    // 4) Coalesced invalidate of shared 32-row output arenas
    invalidate_range(df2.v4_out_fast_arena, df2.v4_out_fast_arena->vir, df2.v4_out_fast_arena->size);
    invalidate_range(df2.v4_commit_arena,   df2.v4_commit_arena->vir,   df2.v4_commit_arena->size);

    // 5) Publish outputs (0.00 ms greedy argmax sink OR 1.8 ms lm_head32 OR lm_head8 fallback)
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
            bool fast_published = false;
            if (axera::argmax_wanted() && argmax_sink && argmax_sink->active && argmax_sink->all_ok) {
                const int32_t * raw_ids  = (const int32_t *) df2.v4_argmax_ids->vir;
                const float   * raw_vals = (const float *)   df2.v4_argmax_vals->vir;
                int32_t pids[32];
                float   pvals[32];
                for (int i = 0; i < pub_n; ++i) {
                    pids[i]  = raw_ids[src_rows[i]];
                    pvals[i] = raw_vals[src_rows[i]];
                }
                if (axera::argmax_can_publish(pids, pub_n)) {
                    for (int i = 0; i < pub_n; ++i) {
                        const int dr = dst_rows[i];
                        argmax_sink->pids[(size_t) dr]  = pids[i];
                        argmax_sink->pvals[(size_t) dr] = pvals[i];
                        ++argmax_sink->filled;
                        float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                        if (pids[i] >= 0 && pids[i] < vocab) {
                            d[pids[i]] = pvals[i];
                        }
                    }
                    fast_published = true;
                } else {
                    argmax_sink->all_ok = false;
                }
            }
            if (!fast_published) {
                if (argmax_sink) {
                    argmax_sink->all_ok = false;
                }
                bool used_h32 = false;
                if (df2.has_lm_head32 && df2.v4_h32_out_slot >= 0) {
                    if (!df2.v4_logits) {
                        const size_t need = 32ULL * (size_t) vocab * sizeof(float);
                        size_t cmm_free = 0, cmm_total = 0;
                        axera_cmm_memory(&cmm_free, &cmm_total);
                        if (cmm_free == 0 || cmm_free >= need + (16ULL << 20)) {
                            df2.v4_logits = axera_cmm_try_alloc_raw(need);
                            if (df2.v4_logits) {
                                df2.k_lm_head32.out[(size_t) df2.v4_h32_out_slot] = axera_io(df2.v4_logits, need);
                                GGML_LOG_INFO("axera qwen4exp dflash2: lazy-allocated v4_logits (%.1f MiB)\n",
                                              need / 1048576.0);
                            }
                        }
                    }
                    if (df2.v4_logits) {
                        df2.k_lm_head32.run("qwen4exp df2_lm_head32");
                        publish_many(df2.v4_logits, src_rows, dst_rows, pub_n, logits, slot_c0[0]);
                        used_h32 = true;
                    }
                }
                if (!used_h32) {
                    constexpr size_t SLICE_H4_B = 4ULL * 2048 * 2;
                    invalidate_range(df2.v4_h_final, df2.v4_h_final->vir, (size_t) S * SLICE_H4_B);
                    for (int s = 0; s < S; ++s) {
                        const slot_run & rn = chunk[s];
                        int s_src[4], s_dst[4], s_n = 0;
                        for (int r = 0; r < rn.len; ++r) {
                            const int dr = graph_to_out[rn.r0 + r];
                            if (dr >= 0) {
                                s_src[s_n] = r;
                                s_dst[s_n] = dr;
                                ++s_n;
                            }
                        }
                        if (s_n == 0) continue;
                        std::memcpy(df2.v8_h_final->vir, (const uint8_t *) df2.v4_h_final->vir + (size_t) s * SLICE_H4_B, SLICE_H4_B);
                        flush_range(df2.v8_h_final, df2.v8_h_final->vir, SLICE_H4_B);
                        df2.k_lm_head8.run("qwen4exp df2_lm_head8");
                        publish_many(df2.v8_logits, s_src, s_dst, s_n, logits, slot_c0[s]);
                    }
                }
            }
        }
    }

    // 6) Copy per-slot outputs into cached CPU shadow buffers & update slot state
    const uint16_t * ctx_base  = (const uint16_t *) df2.v4_ctx_raw->vir;
    const uint16_t * ple_out   = (const uint16_t *) df2.v4_ple_norm->vir;
    const uint16_t * tail_out  = (const uint16_t *) df2.v4_qsa_tail_rows->vir;
    struct shadow_copy_job8 {
        uint16_t * dst_ctx;
        uint16_t * dst_ple;
        uint16_t * dst_tail;
        int        s;
        int        len;
    };
    shadow_copy_job8 copy_jobs[8];
    int n_copy_jobs = 0;
    if (mu_host_opt && S >= 2) {
        for (int s = 0; s < S; ++s) {
            const int sid = chunk[s].slot;
            const int len = chunk[s].len;
            const bool is_act = (sid == active_slot);
            auto & v_ctx  = is_act ? df2.cpu_ctx_raw       : slots[(size_t) sid].df2_cpu_ctx_raw;
            auto & v_ple  = is_act ? df2.cpu_ple_norm      : slots[(size_t) sid].df2_cpu_ple_norm;
            auto & v_tail = is_act ? df2.cpu_qsa_tail_rows : slots[(size_t) sid].df2_cpu_qsa_tail_rows;
            if (v_ctx.size() < 8 * (size_t) hidden) {
                v_ctx.resize(8 * (size_t) hidden);
                v_ple.resize(8 * 8192);
                v_tail.resize(8 * 10 * 4 * 128);
            }
            copy_jobs[n_copy_jobs++] = { v_ctx.data(), v_ple.data(), v_tail.data(), s, len };
        }
        axera_host_pool().run(n_copy_jobs, [&](int64_t ji) {
            const auto & j = copy_jobs[ji];
            std::memcpy(j.dst_ctx,  ctx_base + (size_t) j.s * 4 * (size_t) hidden,  (size_t) j.len * (size_t) hidden * sizeof(uint16_t));
            std::memcpy(j.dst_ple,  ple_out  + (size_t) j.s * 4 * 8192,             (size_t) j.len * 8192 * sizeof(uint16_t));
            std::memcpy(j.dst_tail, tail_out + (size_t) j.s * 4 * 10 * 4 * 128,     (size_t) j.len * 10 * 4 * 128 * sizeof(uint16_t));
        });
    }
    for (int s = 0; s < S; ++s) {
        const slot_run & rn = chunk[s];
        const int sid = rn.slot;
        const int len = rn.len;
        const int64_t c0 = slot_c0[s];
        const bool mrope = slot_mrope[s];
        const int32_t * rtoks = text_tokens + rn.r0;
        const int32_t * rpos  = pos + rn.r0;
        const int32_t * rp4   = p4 + (size_t) rn.r0 * 4;

        switch_slot(sid);
        df2.pending_nprev = 0;
        df2.last_v8_rows  = len;
        for (int r = 0; r < len; ++r) {
            df2.last_v8_pos[(size_t) r] = mrope ? rp4[(size_t) r * 4] : rpos[r];
        }
        if (n_copy_jobs == 0) {
            if (df2.cpu_ctx_raw.size() < 8 * (size_t) hidden) {
                df2.cpu_ctx_raw.resize(8 * (size_t) hidden);
                df2.cpu_ple_norm.resize(8 * 8192);
                df2.cpu_qsa_tail_rows.resize(8 * 10 * 4 * 128);
            }
            std::memcpy(df2.cpu_ctx_raw.data(),  ctx_base + (size_t) s * 4 * (size_t) hidden, (size_t) len * (size_t) hidden * sizeof(uint16_t));
            std::memcpy(df2.cpu_ple_norm.data(), ple_out  + (size_t) s * 4 * 8192,            (size_t) len * 8192 * sizeof(uint16_t));
            std::memcpy(df2.cpu_qsa_tail_rows.data(), tail_out + (size_t) s * 4 * 10 * 4 * 128, (size_t) len * 10 * 4 * 128 * sizeof(uint16_t));
        }
        df2.use_cpu_v8_out = true;

        if (len >= 2) {
            ver_c0         = c0;
            ver_pos0       = mrope ? (int64_t) rp4[0] : (int64_t) rpos[0];
            ver_rows       = len;
            ver_pending    = true;
            ver_fused_mode = false;
            ver_df2_mode   = true;
        } else {
            commit_df2_row(c0 + 1, 0, c0);
            if (!warmup_active()) {
                const size_t old_n = df2.tail_ctx_pos.size();
                df2.tail_ctx_pos.resize(old_n + 1);
                df2.tail_ctx_raw.resize((old_n + 1) * (size_t) hidden);
                df2.tail_ctx_pos[old_n] = df2.last_v8_pos[0];
                std::memcpy(df2.tail_ctx_raw.data() + old_n * (size_t) hidden,
                            df2.cpu_ctx_raw.data(), (size_t) hidden * sizeof(uint16_t));
                if (df2.tail_ctx_pos.size() >= PREFILL_ROWS) {
                    flush_df2_tail_ctx();
                }
            }
        }

        cell = c0 + len;
        tok_hist.insert(tok_hist.end(), rtoks, rtoks + len);
        if ((int64_t) tok_hist.size() != cell) {
            GGML_ABORT("axera qwen4exp: verify_8x4 history %zu != cell %lld (slot=%d)\n",
                       tok_hist.size(), (long long) cell, sid);
        }
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status qwen4exp::run_batch8_decode_chunk(
    const slot_run * chunk, int B, const int32_t * text_tokens,
    const int32_t * pos, const int32_t * p4, bool mr,
    ggml_tensor * logits, const int * graph_to_out,
    multi_argmax_sink * argmax_sink) {
    GGML_ASSERT(b8.ready && B >= 2 && B <= 8);

    int64_t slot_c0[8] = {};
    ggml_bf16_t * tok_base  = (ggml_bf16_t *) b8.tok_embd->vir;
    ggml_bf16_t * ple_base  = (ggml_bf16_t *) b8.ple_embd->vir;
    int32_t     * sids_dst  = (int32_t *)     b8.slot_ids->vir;
    float       * sa_dst    = (float *)       b8.state_active_f->vir;
    int32_t     * pos_dst   = (int32_t *)     b8.positions->vir;
    int32_t     * kvl_dst   = (int32_t *)     b8.kv_lengths->vir;
    int32_t     * cloc_dst  = (int32_t *)     b8.cache_locations->vir;
    int32_t     * pg_dst    = (int32_t *)     b8.pages->vir;
    ggml_bf16_t * qc_dst    = (ggml_bf16_t *) b8.q_cos->vir;
    ggml_bf16_t * qs_dst    = (ggml_bf16_t *) b8.q_sin->vir;
    ggml_bf16_t * ic_dst    = (ggml_bf16_t *) b8.index_cos->vir;
    ggml_bf16_t * is_dst    = (ggml_bf16_t *) b8.index_sin->vir;

    tok_ple_slot_req tp_reqs[8];
    const int n_prev_max = std::min(8, std::max(0, ngram.ngram_size - 1));
    const bool use_batch_tp = (ngram.ngram_size - 1 <= 8);
    for (int b = 0; b < B; ++b) {
        const slot_run & rn = chunk[b];
        GGML_ASSERT(rn.len == 1);
        const int sid = rn.slot;
        const int32_t * rtoks = text_tokens + rn.r0;
        const int32_t * rpos  = pos + rn.r0;
        const int32_t * rp4   = p4 + (size_t) rn.r0 * 4;

        switch_slot(sid);
        int64_t last_max_pos = -1;
        if (cell > 0 && pos_hist.size() >= (size_t) cell * 4) {
            const size_t base = (size_t) (cell - 1) * 4;
            last_max_pos = std::max({ (int64_t) pos_hist[base], (int64_t) pos_hist[base + 1], (int64_t) pos_hist[base + 2] });
        }
        const auto route = qwen4exp_mtp::resolve_batch_route(
            mr, false, false, (int64_t) rpos[0], cell, last_max_pos,
            ver_pending, ver_c0, ver_pos0, ver_rows);
        if (route.invalid || route.c0 <= 0) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        const int64_t c0 = route.c0;
        const bool mrope = route.mrope;
        slot_c0[b] = c0;

        if (ver_pending) {
            verify_rewind(c0);
        }
        flush_df2_gdn_deltas();
        if ((int64_t) tok_hist.size() != c0 || cell != c0) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (!ensure_slot_pages(c0 + 1)) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        if (df2.ready) {
            const int32_t first_lpos = mrope ? rp4[0] : rpos[0];
            df2_trim_from(first_lpos);
            df2_promote_accept_to_tail();
            df2.defer_commit_valid = false;
        }
        last_was_mrope = mrope;
        pos_hist.insert(pos_hist.end(), rp4, rp4 + 4);
        if (state_owner == state_side::prefill) {
            copy_prefill_to_decode(true);
        }
        state_owner = state_side::decode;

        if (use_batch_tp) {
            auto & rq = tp_reqs[b];
            rq.tokens  = rtoks;
            rq.len     = 1;
            rq.c0      = c0;
            rq.n_prev  = (int) std::min<int64_t>(c0, n_prev_max);
            for (int k = 0; k < rq.n_prev; ++k) {
                rq.prev[k] = tok_hist[(size_t) (c0 - 1 - k)];
            }
            rq.tok_dst = tok_base + (size_t) b * (size_t) hidden;
            rq.ple_dst = ple_base + (size_t) b * (size_t) hidden;
        } else {
            const int64_t id = rtoks[0];
            if (id < 0 || id >= tok_table->ne[1]) {
                GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id, (long long) tok_table->ne[1]);
            }
            q8_row(tok_data + (size_t) id * tok_row_bytes, hidden, tok_base + (size_t) b * (size_t) hidden);
            gather_ngram(rtoks, 1, c0, false, false, nullptr, 0, -1, 0, ple_base + (size_t) b * (size_t) hidden);
        }

        sids_dst[b]         = sid;
        sa_dst[b]           = 1.0f;
        pos_dst[b]          = (int32_t) c0;
        kvl_dst[b]          = (int32_t) (c0 + 1);
        cloc_dst[b * 2 + 0] = (int32_t) (c0 / PAGE);
        cloc_dst[b * 2 + 1] = (int32_t) (c0 % PAGE);

        int32_t * pgb = pg_dst + (size_t) b * 1024;
        static const bool mu_host_opt = std::getenv("GGML_AXERA_Q4E_MU_HOST_OPT") == nullptr ||
                                        std::atoi(std::getenv("GGML_AXERA_Q4E_MU_HOST_OPT")) != 0;
        if (!mu_host_opt || b8.lane_sid[(size_t) b] != sid || b8.lane_pages_ver[(size_t) b] != cur_pages_ver) {
            const int32_t fb_page = cur_phys_pages.empty() ? 0 : cur_phys_pages.back();
            const int n_pp = (int) cur_phys_pages.size();
            for (int p = 0; p < 1024; ++p) {
                pgb[p] = (p < n_pp) ? cur_phys_pages[(size_t) p] : fb_page;
            }
            b8.lane_sid[(size_t) b]       = sid;
            b8.lane_pages_ver[(size_t) b] = cur_pages_ver;
        }

        ggml_bf16_t * qc = qc_dst + (size_t) b * (size_t) rotary;
        ggml_bf16_t * qs = qs_dst + (size_t) b * (size_t) rotary;
        ggml_bf16_t * ic = ic_dst + (size_t) b * (size_t) rotary;
        ggml_bf16_t * is = is_dst + (size_t) b * (size_t) rotary;
        const int64_t blk_pos = std::min<int64_t>((int64_t) index_compress * (c0 / index_compress), context - 1);
        for (int j = 0; j < rotary; ++j) {
            const int64_t aq = mrope ? (int64_t) rp4[(size_t) (j % 3)] : c0;
            const int64_t aqc = std::min(std::max<int64_t>(aq, 0), context - 1);
            qc[j] = ggml_fp32_to_bf16(rope_cos[(size_t) aqc * (size_t) rotary + (size_t) j]);
            qs[j] = ggml_fp32_to_bf16(rope_sin[(size_t) aqc * (size_t) rotary + (size_t) j]);

            const int64_t ai = mrope ? (int64_t) pos_at(blk_pos, j % 3, rp4, c0, 1) : blk_pos;
            const int64_t aic = std::min(std::max<int64_t>(ai, 0), context - 1);
            ic[j] = ggml_fp32_to_bf16(rope_cos[(size_t) aic * (size_t) rotary + (size_t) j]);
            is[j] = ggml_fp32_to_bf16(rope_sin[(size_t) aic * (size_t) rotary + (size_t) j]);
        }
    }

    if (use_batch_tp) {
        gather_tok_ple_batch(tp_reqs, B);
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
            std::memcpy(pg_dst + (size_t) b * 1024, pg_dst, 1024 * sizeof(int32_t));
            b8.lane_sid[(size_t) b]       = sid0;
            b8.lane_pages_ver[(size_t) b] = b8.lane_pages_ver[0];
        }
        std::memset(tok_base + (size_t) b * (size_t) hidden, 0, (size_t) hidden * sizeof(ggml_bf16_t));
        std::memset(ple_base + (size_t) b * (size_t) hidden, 0, (size_t) hidden * sizeof(ggml_bf16_t));
    }
    *(int32_t *) b8.active_slots->vir = B;
    flush_range(b8.in_arena, b8.in_arena->vir, b8.in_arena->size);

    b8.k_batch8.run("qwen4exp dec_loop40_batch8");
    invalidate_range(b8.out_arena, b8.out_arena->vir, b8.out_arena->size);

    // Publish outputs (0.00 ms greedy argmax OR 1.50 ms NVFP4 lm_head8)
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
            bool fast_published = false;
            if (axera::argmax_wanted() && argmax_sink && argmax_sink->active && argmax_sink->all_ok) {
                const int32_t * raw_ids  = (const int32_t *) b8.argmax_ids->vir;
                const float   * raw_vals = (const float *)   b8.argmax_vals->vir;
                int32_t pids[8];
                float   pvals[8];
                for (int i = 0; i < pub_n; ++i) {
                    pids[i]  = raw_ids[src_rows[i]];
                    pvals[i] = raw_vals[src_rows[i]];
                }
                if (axera::argmax_can_publish(pids, pub_n)) {
                    for (int i = 0; i < pub_n; ++i) {
                        const int dr = dst_rows[i];
                        argmax_sink->pids[(size_t) dr]  = pids[i];
                        argmax_sink->pvals[(size_t) dr] = pvals[i];
                        ++argmax_sink->filled;
                        float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                        if (pids[i] >= 0 && pids[i] < vocab) {
                            d[pids[i]] = pvals[i];
                        }
                    }
                    fast_published = true;
                } else {
                    argmax_sink->all_ok = false;
                }
            }
            if (!fast_published) {
                if (argmax_sink) {
                    argmax_sink->all_ok = false;
                }
                GGML_ASSERT(b8.has_head8 && b8.h8_out_slot >= 0);
                const axera_cmm * lbuf = nullptr;
                const size_t lbytes = 8ULL * (size_t) vocab * sizeof(float);
                if (df2.ready && df2.v8_logits) {
                    b8.k_head8.out[(size_t) b8.h8_out_slot] = axera_io(df2.v8_logits, lbytes);
                    lbuf = &df2.v8_logits;
                } else {
                    if (!b8.own_logits) {
                        b8.own_logits = axera_cmm_alloc_raw(lbytes);
                        GGML_LOG_INFO("axera qwen4exp: lazy-allocated batch8 logits (%.1f MiB)\n",
                                      lbytes / 1048576.0);
                    }
                    b8.k_head8.out[(size_t) b8.h8_out_slot] = axera_io(b8.own_logits, lbytes);
                    lbuf = &b8.own_logits;
                }
                b8.k_head8.run("qwen4exp batch8_lm_head8");
                publish_many(*lbuf, src_rows, dst_rows, pub_n, logits, slot_c0[0]);
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        const slot_run & rn = chunk[b];
        const int sid = rn.slot;
        if (sid == active_slot) {
            cell = slot_c0[b] + 1;
            tok_hist.push_back(text_tokens[rn.r0]);
            if ((int64_t) tok_hist.size() != cell) {
                GGML_ABORT("axera qwen4exp: batch8 history %zu != cell %lld (slot=%d)\n",
                           tok_hist.size(), (long long) cell, sid);
            }
        } else {
            auto & sc = slots[(size_t) sid];
            sc.cell = slot_c0[b] + 1;
            sc.tok_hist.push_back(text_tokens[rn.r0]);
            if ((int64_t) sc.tok_hist.size() != sc.cell) {
                GGML_ABORT("axera qwen4exp: batch8 history %zu != cell %lld (slot=%d)\n",
                           sc.tok_hist.size(), (long long) sc.cell, sid);
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

void qwen4exp::gather_token_rows(const int32_t * tokens, int T) {
    axera_timer timer("qwen4exp host_gather_token_rows");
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

void qwen4exp::gather_token_rows_f32(const int32_t * tokens, int T, float * dst) {
    axera_timer timer("qwen4exp host_gather_token_rows_f32");
    const size_t row_elems = (size_t) branches * hidden;
    auto do_row = [&](int64_t r) {
        const int64_t id = tokens[r];
        if (id < 0 || id >= tok_table->ne[1]) {
            GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id,
                       (long long) tok_table->ne[1]);
        }
        q8_row_f32(tok_data + (size_t) id * tok_row_bytes, hidden, dst + (size_t) r * row_elems,
                   branches, hidden);
    };
    if (T <= 4) {
        for (int r = 0; r < T; ++r) do_row(r);
    } else {
        axera_host_pool().run(T, do_row);
    }
}

void qwen4exp::gather_embd_rows(const ggml_tensor * embd, int T, int row_off, int total_rows) {
    axera_timer timer("qwen4exp host_gather_embd_rows");
    const int tot = total_rows < 0 ? T : total_rows;
    if (embd->type != GGML_TYPE_F32 || embd->ne[0] != hidden || embd->ne[1] != tot ||
        row_off < 0 || row_off + T > tot || !ggml_is_contiguous(embd)) {
        GGML_ABORT("axera qwen4exp: image embedding is %s [%lld,%lld]%s, expected contiguous F32 [%d,%d] (slice %d+%d)\n",
                   ggml_type_name(embd->type), (long long) embd->ne[0], (long long) embd->ne[1],
                   ggml_is_contiguous(embd) ? "" : " non-contiguous", hidden, tot, row_off, T);
    }
    xb.resize((size_t) T * branches * hidden);
    const float * src = (const float *) embd->data;
    axera_host_pool().run(T, [&](int64_t r) {
        std::vector<ggml_bf16_t> row((size_t) hidden);
        ggml_fp32_to_bf16_row(src + (size_t) (row_off + r) * hidden, row.data(), hidden);
        for (int b = 0; b < branches; ++b) {
            memcpy(xb.data() + ((size_t) r * branches + b) * hidden, row.data(),
                   (size_t) hidden * sizeof(ggml_bf16_t));
        }
    });
}

void qwen4exp::gather_mixed_rows(const ggml_tensor * embd, const ggml_tensor * slots,
                                 const ggml_tensor * token_ids, int T,
                                 std::vector<int32_t> & real_tokens, int row_off, int total_rows) {
    axera_timer timer("qwen4exp host_gather_mixed_rows");
    const int tot = total_rows < 0 ? T : total_rows;
    if (embd->type != GGML_TYPE_F32 || embd->ne[0] != hidden || embd->ne[1] != tot ||
        row_off < 0 || row_off + T > tot || !ggml_is_contiguous(embd)) {
        GGML_ABORT("axera qwen4exp: mixed embedding is %s [%lld,%lld]%s, expected contiguous F32 [%d,%d] (slice %d+%d)\n",
                   ggml_type_name(embd->type), (long long) embd->ne[0], (long long) embd->ne[1],
                   ggml_is_contiguous(embd) ? "" : " non-contiguous", hidden, tot, row_off, T);
    }
    // The sanitized mixed batch stores token 0 on every embedding row (a valid
    // id), so inp_tokens cannot tell an image row from text.  inp_mixed_slots
    // and inp_mixed_tokens are the graph's exact token-row list: every other
    // row is an embedding row.
    if (!slots || !token_ids || slots->type != GGML_TYPE_I64 || token_ids->type != GGML_TYPE_I32 ||
        slots->ne[0] != token_ids->ne[0] || slots->ne[0] > tot) {
        GGML_ABORT("axera qwen4exp: mixed batch has bad slots/token ids (%s [%lld], %s [%lld]) for %d rows\n",
                   slots ? ggml_type_name(slots->type) : "none", slots ? (long long) slots->ne[0] : -1,
                   token_ids ? ggml_type_name(token_ids->type) : "none",
                   token_ids ? (long long) token_ids->ne[0] : -1, tot);
    }
    std::vector<int32_t> row_token((size_t) T, -1);  // -1: embedding row
    const int64_t * slot_data = (const int64_t *) slots->data;
    const int32_t * id_data   = (const int32_t *) token_ids->data;
    for (int64_t j = 0; j < slots->ne[0]; ++j) {
        const int64_t gr = slot_data[j];
        if (gr < 0 || gr >= tot) {
            GGML_ABORT("axera qwen4exp: mixed token row %lld points at %lld of %d\n",
                       (long long) j, (long long) gr, tot);
        }
        if (gr >= row_off && gr < row_off + T) {
            row_token[(size_t) (gr - row_off)] = id_data[j];
        }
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
            ggml_fp32_to_bf16_row(src + (size_t) (row_off + r) * hidden, row.data(), hidden);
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

void qwen4exp::gather_tok_ple_batch(const tok_ple_slot_req * reqs, int n_reqs) {
    axera_timer timer("qwen4exp host_gather_tok_ple_batch");
    struct row_job {
        int64_t       tok_id;
        ggml_bf16_t * tok_dst;
        ggml_bf16_t * ple_dst;
    };
    row_job jobs[32];
    int nrows = 0;
    const int heads = (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    const size_t ple_row_elems = (size_t) heads * index_row;
    for (int s = 0; s < n_reqs; ++s) {
        nrows += reqs[s].len;
    }
    if (nrows <= 0) {
        return;
    }
    GGML_ASSERT(nrows <= 32);

    std::vector<int64_t> rows_all((size_t) nrows * (size_t) heads);
    const uint64_t MASK = ~0ull;
    int64_t ctx[16];
    int idx = 0;
    for (int s = 0; s < n_reqs; ++s) {
        const tok_ple_slot_req & rq = reqs[s];
        for (int r = 0; r < rq.len; ++r, ++idx) {
            const int64_t id = rq.tokens[r];
            if (id < 0 || id >= tok_table->ne[1]) {
                GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id, (long long) tok_table->ne[1]);
            }
            jobs[idx] = {
                id,
                rq.tok_dst + (size_t) r * (size_t) hidden,
                rq.ple_dst + (size_t) r * ple_row_elems,
            };
            ctx[0] = id;
            bool cut = false;
            for (int k = 1; k < ngram.ngram_size; ++k) {
                const int64_t src = rq.c0 + r - k;
                int64_t t = ngram.eos;
                if (src >= 0 && !cut) {
                    if (src >= rq.c0) {
                        t = (int64_t) rq.tokens[r - k];
                    } else {
                        t = rq.prev[k - r - 1];
                    }
                }
                if (src < 0 || t == ngram.eos) {
                    cut = true;
                }
                ctx[k] = cut ? ngram.eos : t;
            }
            int64_t * dst_rows = rows_all.data() + (size_t) idx * (size_t) heads;
            for (int n = 2; n <= ngram.ngram_size; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * (uint64_t) ngram.mult[0];
                for (int j = 1; j < n; ++j) {
                    mixed ^= ((uint64_t) ctx[j] * (uint64_t) ngram.mult[j]) & MASK;
                }
                const int base = (n - 2) * ngram.heads_per_ngram;
                for (int h = 0; h < ngram.heads_per_ngram; ++h) {
                    const int hi = base + h;
                    const int64_t row = ngram.offsets[hi] + (int64_t) (mixed % (uint64_t) ngram.sizes[hi]);
                    if (row < 0 || row >= ple_table->ne[1]) {
                        GGML_ABORT("axera qwen4exp: n-gram row %lld outside [0, %lld)\n",
                                   (long long) row, (long long) ple_table->ne[1]);
                    }
                    dst_rows[hi] = row;
                }
            }
        }
    }

    const bool do_populate = ple_prefetch_policy == 2 || ple_prefetch_policy == 1;
    const bool do_willneed = ple_prefetch_policy == 3;
    std::vector<uint32_t> cold_pages;
    if (ple_cache_enabled && (do_populate || do_willneed)) {
        track_ple_pages(rows_all, nrows, heads, cold_pages);
        if (!cold_pages.empty()) {
            probe_ple_residency();
            const std::vector<uint32_t> io_pages =
                qwen4exp_ple_pages::filter_absent(cold_pages, ple_resident);
            const std::vector<qwen4exp_ple_pages::range> runs =
                qwen4exp_ple_pages::coalesce_pages(io_pages, ple_page_size, ple_cache_bytes);
            if (!runs.empty()) {
                if (do_populate) {
                    axera_host_pool().run((int64_t) runs.size(), [&](int64_t i) {
                        const qwen4exp_ple_pages::range & r = runs[(size_t) i];
                        uint8_t * p = (uint8_t *) ple_cache_base + r.off;
                        if (madvise(p, r.bytes, MADV_POPULATE_READ) != 0) {
                            volatile uint8_t sink = p[0];
                            (void) sink;
                        }
                    });
                } else {
                    axera_host_pool().run((int64_t) runs.size(), [&](int64_t i) {
                        const qwen4exp_ple_pages::range & r = runs[(size_t) i];
                        (void) madvise((void *) (ple_cache_base + r.off), r.bytes, MADV_WILLNEED);
                    });
                }
            }
        }
    }

    static const bool prefetch = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_NGRAM_PREFETCH");
        return !e || !*e || std::atoi(e) != 0;
    }();
    constexpr int PREFETCH_ROWS = 4;
    axera_host_pool().run(nrows, [&](int64_t i) {
        const row_job & j = jobs[(size_t) i];
        q8_row(tok_data + (size_t) j.tok_id * tok_row_bytes, hidden, j.tok_dst);
        const int64_t * rows = rows_all.data() + (size_t) i * (size_t) heads;
        for (int h = 0; h < heads; ++h) {
            if (prefetch && h + PREFETCH_ROWS < heads) {
                const uint8_t * src = ple_row_ptr(rows[h + PREFETCH_ROWS]);
                __builtin_prefetch(src, 0, 1);
                __builtin_prefetch(src + 64, 0, 1);
                __builtin_prefetch(src + 128, 0, 1);
            }
            q8_row(ple_row_ptr(rows[h]), index_row,
                   j.ple_dst + (size_t) h * index_row);
        }
    });

    if (ple_cache_enabled) {
        std::vector<qwen4exp_ple_pages::range> evicted;
        ple_cache.evict_to_cap(evicted);
        for (const qwen4exp_ple_pages::range & r : evicted) {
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
            for (size_t k = 0; k < rows_all.size(); ++k) {
                const size_t off = (size_t) rows_all[k] * ple_row_bytes;
                const size_t last = (off + ple_row_bytes - 1) / ple_page_size;
                for (size_t page = off / ple_page_size; page <= last && page < ple_resident.size(); ++page) {
                    ple_resident[page] = 1;
                }
            }
        }
    }
}

void qwen4exp::gather_ngram(const int32_t * tokens, int T, int64_t c0, bool use_pool,
                            bool direct_pages, axera_pool * pool, int row_begin,
                            int row_count, int page_base, ggml_bf16_t * direct_dst) {
    axera_timer timer("qwen4exp host_gather_ngram");
    const int nrows = row_count < 0 ? T - row_begin : row_count;
    if (row_begin < 0 || nrows < 0 || row_begin + nrows > T) {
        GGML_ABORT("axera qwen4exp: n-gram row range %d+%d outside %d\n", row_begin, nrows, T);
    }
    auto run_rows = [&](int64_t n, const std::function<void(int64_t)> & fn) {
        if (use_pool) {
            (pool ? *pool : axera_host_pool()).run(n, fn);
        } else {
            for (int64_t i = 0; i < n; ++i) {
                fn(i);
            }
        }
    };
    const int heads = (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    const size_t ple_row_elems = (size_t) heads * index_row;
    if (direct_pages) {
        if (ngram_page_bufs.size() * PREFILL_ROWS < (size_t) (row_begin + nrows)) {
            GGML_ABORT("axera qwen4exp: direct PLE staging needs %d rows, %zu pages\n",
                       row_begin + nrows,
                       ngram_page_bufs.size());
        }
    } else if (!direct_dst) {
        pleb.resize((size_t) nrows * ple_row_elems);
    }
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
    std::vector<int64_t> rows_all((size_t) nrows * heads);
    const uint64_t MASK = ~0ull;
    static const bool ngram_trace = std::getenv("GGML_AXERA_Q4E_NGRAM_TRACE") != nullptr &&
        *std::getenv("GGML_AXERA_Q4E_NGRAM_TRACE") &&
        std::atoi(std::getenv("GGML_AXERA_Q4E_NGRAM_TRACE")) != 0;
    axera_timer hash_timer("qwen4exp host_ngram_hash");
    qwen4exp_ngram::phase_probe hash_probe;
    if (ngram_trace) hash_probe.start();
    auto do_hash = [&](int64_t i) {
        thread_local std::vector<int64_t> ctx;
        thread_local std::vector<int64_t> rows;
        ctx.resize((size_t) ngram.ngram_size);
        rows.resize((size_t) heads);
        const int64_t p = c0 + row_begin + i;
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
            rows_all[(size_t) i * heads + h] = row;
        }
    };
    if (nrows <= 4) {
        for (int i = 0; i < nrows; ++i) do_hash(i);
    } else {
        run_rows(nrows, do_hash);
    }
    hash_timer.stop();
    const double hash_ms = ngram_trace ? hash_probe.ms() : 0.0;
    const long   hash_flt = ngram_trace ? hash_probe.faults() : 0;
    axera_timer page_timer("qwen4exp host_ngram_pages");
    qwen4exp_ngram::phase_probe page_probe;
    if (ngram_trace) page_probe.start();
    std::vector<uint32_t> cold_pages;
    size_t io_page_count = 0;
    // Auto mode populates only the small (decode) batches.  Prefill groups keep
    // the released demand-fault path so their timing is unchanged.
    const bool do_populate = ple_prefetch_policy == 2 ||
        (ple_prefetch_policy == 1 && T <= 8);
    const bool do_willneed = ple_prefetch_policy == 3;
    // The tracker is only needed to build the prefetch set (and the FIFO cap
    // bookkeeping).  Prefill batches with no prefetch would otherwise pay a
    // hash-table touch per (token, head) row for nothing.
    if (ple_cache_enabled && (do_populate || do_willneed)) {
        track_ple_pages(rows_all, nrows, heads, cold_pages);
    }
    if (ple_cache_enabled && (do_populate || do_willneed) && !cold_pages.empty()) {
        // A hot page cache is the common second-request case: the tracker is
        // per process, so it calls every page "new".  mincore() tells us which
        // ones the kernel already has, and those need no syscall at all.
        probe_ple_residency();
        const std::vector<uint32_t> io_pages =
            qwen4exp_ple_pages::filter_absent(cold_pages, ple_resident);
        io_page_count = io_pages.size();
        const std::vector<qwen4exp_ple_pages::range> runs =
            qwen4exp_ple_pages::coalesce_pages(io_pages, ple_page_size, ple_cache_bytes);
        if (do_populate) {
            run_rows((int64_t) runs.size(), [&](int64_t i) {
                const qwen4exp_ple_pages::range & r = runs[(size_t) i];
                uint8_t * p = (uint8_t *) ple_cache_base + r.off;
                if (madvise(p, r.bytes, MADV_POPULATE_READ) != 0) {
                    volatile uint8_t sink = p[0];
                    (void) sink;
                }
            });
        } else {
            run_rows((int64_t) runs.size(), [&](int64_t i) {
                const qwen4exp_ple_pages::range & r = runs[(size_t) i];
                (void) madvise((void *) (ple_cache_base + r.off), r.bytes, MADV_WILLNEED);
            });
        }
    } else if (!ple_cache_enabled && (ple_cache_willneed || do_willneed)) {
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
        run_rows((int64_t) runs.size(), [&](int64_t i) {
            const qwen4exp_ple_pages::range & r = runs[(size_t) i];
            (void) madvise((void *) (ple_cache_base + r.off), r.bytes, MADV_WILLNEED);
        });
    }
    page_timer.stop();
    const double page_ms = ngram_trace ? page_probe.ms() : 0.0;
    const long   page_flt = ngram_trace ? page_probe.faults() : 0;
    axera_timer convert_timer("qwen4exp host_ngram_convert");
    qwen4exp_ngram::phase_probe convert_probe;
    if (ngram_trace) convert_probe.start();
    run_rows(nrows, [&](int64_t i) {
        ggml_bf16_t * dst = nullptr;
        axera_cmm * page_buf = nullptr;
        if (direct_pages) {
            const int abs_row = row_begin + (int) i;
            page_buf = ngram_page_bufs[(size_t) (page_base + abs_row / PREFILL_ROWS)];
            dst = (ggml_bf16_t *) (*page_buf)->vir +
                (size_t) (abs_row % PREFILL_ROWS) * ple_row_elems;
        } else if (direct_dst) {
            dst = direct_dst + (size_t) i * ple_row_elems;
        } else {
            dst = pleb.data() + (size_t) i * ple_row_elems;
        }
        const int64_t * rows = rows_all.data() + (size_t) i * heads;
        for (int h = 0; h < heads; ++h) {
            if (prefetch && h + PREFETCH_ROWS < heads) {
                const uint8_t * src = ple_row_ptr(rows[h + PREFETCH_ROWS]);
                __builtin_prefetch(src, 0, 1);
                __builtin_prefetch(src + 64, 0, 1);
                __builtin_prefetch(src + 128, 0, 1);
            }
            q8_row(ple_row_ptr(rows[h]), index_row,
                   dst + (size_t) h * index_row);
        }
        (void) page_buf;
    });
    if (direct_pages && nrows > 0) {
        const int first_page = page_base + row_begin / PREFILL_ROWS;
        const int last_page = page_base + (row_begin + nrows - 1) / PREFILL_ROWS;
        const size_t page_bytes = (size_t) PREFILL_ROWS * ple_row_elems * sizeof(ggml_bf16_t);
        for (int page = first_page; page <= last_page; ++page) {
            axera_cmm * buf = ngram_page_bufs[(size_t) page];
            const int page_row0 = (page - page_base) * PREFILL_ROWS;
            const int rows = std::max(0, std::min(PREFILL_ROWS, T - page_row0));
            const size_t bytes = (size_t) rows * ple_row_elems * sizeof(ggml_bf16_t);
            if (bytes < page_bytes) {
                std::memset((uint8_t *) (*buf)->vir + bytes, 0, page_bytes - bytes);
            }
            flush_range(*buf, (*buf)->vir, page_bytes);
        }
    }
    convert_timer.stop();
    const double convert_ms = ngram_trace ? convert_probe.ms() : 0.0;
    const long   convert_flt = ngram_trace ? convert_probe.faults() : 0;
    axera_timer evict_timer("qwen4exp host_ngram_evict");
    qwen4exp_ngram::phase_probe evict_probe;
    if (ngram_trace) evict_probe.start();
    size_t evicted_pages = 0;
    // The conversion has read every row of this request, so a small cap can
    // evict now without stealing a page the request still needs.  By default
    // we only drop the process's PTEs (MADV_DONTNEED); the kernel page cache
    // is left alone so the next process can reuse it.  PLE_EVICT_FADVISE=1
    // restores the old aggressive file-range trim.
    if (ple_cache_enabled) {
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
                     "(pages=%zu) pop=%d will=%d\n",
                     T, rows_all.size(), hash_ms, hash_flt, page_ms, page_flt, cold_pages.size(),
                     io_page_count, convert_ms, convert_flt,
                     qwen4exp_ngram::fault_owner(ple_cache_populate, ple_cache_willneed),
                     evict_ms, evict_flt, evicted_pages, (int) ple_cache_populate,
                     (int) ple_cache_willneed);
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
        float cd_stack[128], sd_stack[128];
        std::vector<float> cd_heap, sd_heap;
        float * cd = rotary <= 128 ? cd_stack : (cd_heap.resize((size_t) rotary), cd_heap.data());
        float * sd = rotary <= 128 ? sd_stack : (sd_heap.resize((size_t) rotary), sd_heap.data());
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
            put(dc.at("q_cos"), q_bf16, (size_t) r, cd);
            put(dc.at("q_sin"), q_bf16, (size_t) r, sd);
        }
    }
    // dec_qsa (layered T=1 decode) rewrites the last completed pooled block: its window starts one block earlier.
    const int64_t base = (!is_pre && (layered_dec || layered_ver || has_ver4_loop40))
        ? std::max<int64_t>(p / index_compress - 1, 0) : p / index_compress;
    float icd_stack[128], isd_stack[128];
    std::vector<float> icd_heap, isd_heap;
    float * icd = rotary <= 128 ? icd_stack : (icd_heap.resize((size_t) rotary), icd_heap.data());
    float * isd = rotary <= 128 ? isd_stack : (isd_heap.resize((size_t) rotary), isd_heap.data());
    for (int r = 0; r < pooled; ++r) {
        int64_t a = index_compress * (base + r);
        a = std::min<int64_t>(a, context - 1);
        if (!mrope) {
            put(dc.at("index_cos"), i_bf16, (size_t) r, rope_cos + (size_t) a * rotary);
            put(dc.at("index_sin"), i_bf16, (size_t) r, rope_sin + (size_t) a * rotary);
        } else {
            for (int j = 0; j < rotary; ++j) {
                const int64_t pa = pos_at(a, j % 3, pos4, p, n_valid);
                if (pa < 0 || pa >= context) {
                    GGML_ABORT("axera qwen4exp: indexer M-RoPE position %lld outside the rope table (%lld)\n",
                               (long long) pa, (long long) context);
                }
                icd[j] = rope_cos[(size_t) pa * rotary + j];
                isd[j] = rope_sin[(size_t) pa * rotary + j];
            }
            put(dc.at("index_cos"), i_bf16, (size_t) r, icd);
            put(dc.at("index_sin"), i_bf16, (size_t) r, isd);
        }
    }
    for (const char * n2 : { "q_cos", "q_sin", "index_cos", "index_sin" }) {
        flush_range(dc.at(n2), dc.at(n2)->vir, db.at(n2));
    }
}

void qwen4exp::fill_dynamic(bool is_pre, int64_t c0, int T, const int32_t * positions,
                            const int32_t * pos4, bool mrope, bool prefill_call, int64_t src_row,
                            const kernel * only, bool verify, int valid, int prefill_page) {
    axera_timer timer("qwen4exp host_fill_dynamic");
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
    if (used("x") && !(is_pre && xb_direct_f32)) {
        GGML_ASSERT((size_t) src_row + (size_t) n_valid <= xb.size() / (branches * hidden));
    }
    if (used("ple_embd") && !(is_pre && ngram_deferred)) {
        GGML_ASSERT((size_t) src_row + (size_t) n_valid <= pleb.size() / hidden);
    }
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
    if (used("x") && !(is_pre && xb_direct_f32) && require("x", xb_n)) {
        const size_t valid_n = (size_t) n_valid * branches * hidden * sizeof(ggml_bf16_t);
        memcpy(dc.at("x")->vir, xb.data() + (size_t) src_row * branches * hidden, valid_n);
        if (valid_n < xb_n) {
            std::memset((uint8_t *) dc.at("x")->vir + valid_n, 0, xb_n - valid_n);
        }
        flush_range(dc.at("x"), dc.at("x")->vir, xb_n);
    }
    if (used("ple_embd") && !(is_pre && ngram_deferred) && require("ple_embd", pb_n)) {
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
    if (used("q_cos") || used("index_cos")) {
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
    axera_timer timer("qwen4exp host_publish");
    const float * s = (const float *) out->vir + (size_t) src_row * vocab;
    {
        axera_timer ti("qwen4exp host_publish_invalidate");
        invalidate_range(out, (void *) s, (size_t) vocab * sizeof(float));
    }
    float * d = (float *) ((char *) logits->data + (size_t) graph_row * logits->nb[1]);
    {
        axera_timer tm("qwen4exp host_publish_memcpy");
        memcpy(d, s, (size_t) vocab * sizeof(float));
    }
    logits_probe(cell, s, vocab);
    if (ggml_backend_buffer_is_axera(logits->buffer)) {
        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
        {
            axera_timer tf("qwen4exp host_publish_flush");
            ctx->flush(d, (size_t) vocab * sizeof(float));
        }
        const char * lo = (const char *) d;
        const char * hi = lo + (size_t) vocab * sizeof(float);
        if (ctx->clean_epoch == axera_graph_epoch && ctx->clean_p && ctx->clean_n > 0) {
            const char * old_lo = (const char *) ctx->clean_p;
            const char * old_hi = old_lo + ctx->clean_n;
            if (old_lo < lo) lo = old_lo;
            if (old_hi > hi) hi = old_hi;
        }
        ctx->clean_p     = lo;
        ctx->clean_n     = (size_t) (hi - lo);
        ctx->clean_epoch = axera_graph_epoch;
    }
}

void qwen4exp::publish_many(const axera_cmm & out, const int * src_rows, const int * graph_rows, int n,
                            ggml_tensor * logits, int64_t cell_base) {
    if (n <= 0) {
        return;
    }
    axera_timer timer("qwen4exp host_publish");
    const size_t row_b = (size_t) vocab * sizeof(float);
    const uint8_t * base = (const uint8_t *) out->vir;

    if (n >= 2) {
        // Parallel per-row invalidate + memcpy across host pool (e.g. 8 x 993 KB Verify8 logits on 16x A55).
        axera_timer tm("qwen4exp host_publish_par");
        axera_host_pool().run(n, [&](int64_t i) {
            const uint8_t * s = base + (size_t) src_rows[i] * row_b;
            char *          d = (char *) logits->data + (size_t) graph_rows[i] * logits->nb[1];
            invalidate_range(out, (void *) s, row_b);
            memcpy(d, s, row_b);
        });
        tm.stop();
    } else {
        const uint8_t * s = base + (size_t) src_rows[0] * row_b;
        char *          d = (char *) logits->data + (size_t) graph_rows[0] * logits->nb[1];
        axera_timer ti("qwen4exp host_publish_invalidate");
        invalidate_range(out, (void *) s, row_b);
        ti.stop();
        axera_timer tm("qwen4exp host_publish_memcpy");
        memcpy(d, s, row_b);
        tm.stop();
    }
    for (int i = 0; i < n; ++i) {
        logits_probe(cell_base + src_rows[i], (const float *) (base + (size_t) src_rows[i] * row_b), vocab);
    }

    if (ggml_backend_buffer_is_axera(logits->buffer)) {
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
        // Only the host CPU reads these logits back during sampling: no CMM write-back needed,
        // and clean_epoch skips redundant flush/invalidate in ggml_backend_axera_buffer_get_tensor().
        // Keep the bounding union across runs within the same graph epoch so earlier runs' rows stay clean.
        if (ctx->clean_epoch == axera_graph_epoch && ctx->clean_p && ctx->clean_n > 0) {
            char * old_lo = (char *) ctx->clean_p;
            char * old_hi = old_lo + ctx->clean_n;
            if (old_lo < lo) lo = old_lo;
            if (old_hi > hi) hi = old_hi;
        }
        ctx->clean_p     = lo;
        ctx->clean_n     = (size_t) (hi - lo);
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
        g_qwen4exp_bound_anchor.store(w0, std::memory_order_release);
    }
}

ggml_status qwen4exp::compute(ggml_cgraph * g) {
    prof_compute_t0 = std::chrono::steady_clock::now();
    last_seq_status = 0;
    // Fast zero-allocation runtime tensor scan once initialized (avoids 10-50 ms
    // graph_names::of() full-graph map rebuild on every new prompt shape).
    auto q4e_base_name = [](const char * name) -> std::string_view {
        const char * a = std::strchr(name, '#');
        const char * b = a ? std::strrchr(name, '#') : nullptr;
        return a && b > a ? std::string_view(a + 1, (size_t) (b - a - 1)) : std::string_view(name);
    };
    fast_scan_entry fse{};
    bool used_fast_scan = false;
    if (inited) {
        axera_timer fscan_t("qwen4exp fast_graph_scan");
        bool cache_hit = false;
        if (g->uid != 0) {
            for (const fast_scan_entry & e : fast_scan_cache) {
                if (e.uid == g->uid && e.n_nodes == g->n_nodes) {
                    fse = e;
                    cache_hit = true;
                    break;
                }
            }
        }
        if (!cache_hit) {
            fse.uid = g->uid;
            fse.n_nodes = g->n_nodes;
            auto check_t = [&](ggml_tensor * x) {
                const char * nm = x->name;
                if (!nm[0]) return;
                const std::string_view sv = q4e_base_name(nm);
                if (sv.empty()) return;
                switch (sv[0]) {
                    case 'm':
                        if (!fse.mtp_h && sv == "mtp_h_input") fse.mtp_h = x;
                        else if (!fse.input_embed && sv == "model.input_embed") fse.input_embed = x;
                        break;
                    case 'r':
                        if (!fse.logits && sv == "result_output") fse.logits = x;
                        break;
                    case 'i':
                        if (!fse.inp_pos && sv == "inp_pos") fse.inp_pos = x;
                        else if (!fse.inp_tokens && sv == "inp_tokens") fse.inp_tokens = x;
                        else if (!fse.mixed_embd && sv == "inp_mixed_embd") fse.mixed_embd = x;
                        else if (!fse.mixed_slots && sv == "inp_mixed_slots") fse.mixed_slots = x;
                        else if (!fse.mixed_toks && sv == "inp_mixed_tokens") fse.mixed_toks = x;
                        break;
                    case 'b':
                        if (!fse.anchor && sv == "blk.0.hc_attn_norm.weight") fse.anchor = x;
                        break;
                    case 'h':
                        if (!fse.h_nextn && sv == "h_nextn") fse.h_nextn = x;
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
            // Input/embedding/layer-0 tensors live in the head; result_output/out_ids/h_nextn live in the tail.
            const int head_end = std::min(128, g->n_nodes);
            const int tail_beg = std::max(head_end, g->n_nodes - 128);
            scan_range(0, head_end);
            if (tail_beg < g->n_nodes) {
                scan_range(tail_beg, g->n_nodes);
            }
            const bool need_mixed = fse.input_embed && fse.input_embed->op == GGML_OP_SET_ROWS &&
                (!fse.mixed_embd || !fse.mixed_slots || !fse.mixed_toks);
            if (!fse.mtp_h && (head_end < tail_beg) &&
                (!fse.logits || !fse.inp_pos || !fse.inp_tokens || !fse.input_embed || !fse.anchor || need_mixed)) {
                scan_range(head_end, tail_beg);
            }
            if (g->uid != 0) {
                fast_scan_cache[fast_scan_next % fast_scan_cache.size()] = fse;
                ++fast_scan_next;
            }
        }
        if (fse.mtp_h) {
            names.of(g);
            return compute_mtp(g);
        }
        if (fse.anchor && fse.anchor->data == bound &&
            fse.logits && fse.inp_pos && fse.inp_tokens && fse.input_embed) {
            used_fast_scan = true;
        }
    }
    ggml_tensor * fast_h_nextn     = fse.h_nextn;
    ggml_tensor * fast_out_ids     = fse.out_ids;
    ggml_tensor * fast_mixed_embd  = fse.mixed_embd;
    ggml_tensor * fast_mixed_slots = fse.mixed_slots;
    ggml_tensor * fast_mixed_toks  = fse.mixed_toks;
    ggml_tensor * logits = fse.logits;
    ggml_tensor * inp_pos = fse.inp_pos;
    ggml_tensor * inp_tokens = fse.inp_tokens;
    ggml_tensor * input_embed = fse.input_embed;
    ggml_tensor * anchor = fse.anchor;
    if (!used_fast_scan) {
        const auto & t = names.of(g);
        if (names.find("mtp_h_input")) {
            return compute_mtp(g);
        }
        logits = names.find("result_output");
        inp_pos = names.find("inp_pos");
        inp_tokens = names.find("inp_tokens");
        input_embed = names.find("model.input_embed");
        if (!logits || !inp_pos || !inp_tokens || !input_embed) {
            GGML_LOG_ERROR("axera qwen4exp: a graph of %d nodes without "
                           "result_output/inp_pos/inp_tokens/model.input_embed (-ngl 99?)\n", g->n_nodes);
            return GGML_STATUS_FAILED;
        }
        anchor = names.find("blk.0.hc_attn_norm.weight");
        if (!anchor) {
            GGML_LOG_ERROR("axera qwen4exp: a graph of %d nodes without blk.0.hc_attn_norm.weight (-ngl 99?)\n", g->n_nodes);
            return GGML_STATUS_FAILED;
        }
        const void * w0 = anchor->data;
        if (!inited || w0 != bound) {
            init(t);
            inited = true;
            bound = w0;
            g_qwen4exp_bound_anchor.store(w0, std::memory_order_release);
        }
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
    // Snapshot inp_tokens before any run writes result_output: ggml_gallocr may
    // alias early input tensors with logits once their graph consumers finish.
    const int32_t * raw_tokens = (const int32_t *) inp_tokens->data;
    std::vector<int32_t> tok_copy(raw_tokens, raw_tokens + T);
    const int32_t * text_tokens = tok_copy.data();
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

    const int n_out = (int) logits->ne[1];
    std::vector<int32_t> out_rows;
    if (used_fast_scan) {
        const ggml_tensor * out_ids = nullptr;
        if (n_out < T) {
            out_ids = fast_out_ids;
            if (!out_ids || out_ids->type != GGML_TYPE_I32 || out_ids->ne[0] != n_out) {
                out_ids = nullptr;
                for (int i = 0; i < g->n_nodes && !out_ids; i++) {
                    const ggml_tensor * node = g->nodes[i];
                    if (node->op == GGML_OP_GET_ROWS && node->src[1] && node->src[1]->type == GGML_TYPE_I32 &&
                        node->src[1]->ne[0] == n_out && node->src[0]->ne[1] == T) {
                        out_ids = node->src[1];
                    }
                }
            }
            GGML_ASSERT(out_ids);
        }
        out_rows.reserve((size_t) n_out);
        for (int r = 0; r < n_out; ++r) {
            out_rows.push_back(out_ids ? ((const int32_t *) out_ids->data)[r] : r);
        }
    } else {
        llm_out_rows(g, names, n_out, T, out_rows);
    }
    std::vector<int> graph_to_out((size_t) T, -1);
    for (int r = 0; r < n_out; ++r) {
        if (out_rows[r] < 0 || out_rows[r] >= T) {
            GGML_ABORT("axera qwen4exp: output row %d outside the %d-row batch\n", out_rows[r], T);
        }
        graph_to_out[out_rows[r]] = r;
    }

    std::vector<slot_run> runs;
    const int32_t * sids = n_slots > 1 ? axera_ubatch_seq_ids(T) : nullptr;
    if (sids) {
        for (int i = 0; i < T; ) {
            const int sl = std::clamp<int>(sids[i], 0, n_slots - 1);
            int j = i + 1;
            while (j < T && std::clamp<int>(sids[j], 0, n_slots - 1) == sl &&
                   (mr || image_rows || pos[j] == pos[i] + (j - i))) {
                ++j;
            }
            runs.push_back({ sl, i, j - i });
            i = j;
        }
    } else {
        runs.push_back({ 0, 0, T });
    }

    if (runs.size() == 1) {
        const ggml_status st = compute_run(
            g, runs[0].slot, T, text_tokens, pos.data(), p4.data(), mr, image_rows, nonuniform,
            input_embed, logits, graph_to_out.data(), n_out, used_fast_scan,
            fast_h_nextn, fast_mixed_embd, fast_mixed_slots, fast_mixed_toks, nullptr);
        if (st == GGML_STATUS_SUCCESS && n_out > 0) {
            output_head::after(g, names);
        }
        return st;
    }

    if (df2.active && !df2.ready && inited) {
        ensure_df2_ready();
    }
    const bool batch_k_on = q4e_batch_kernels_enabled();
    const bool diag_off = !warmup_active() && !image_rows && !nonuniform &&
        !std::getenv("GGML_AXERA_Q38FN_STATE_EACH_DIR") &&
        !std::getenv("GGML_AXERA_Q38FN_STATE_DIR") &&
        !std::getenv("GGML_AXERA_Q4E_DUMP") &&
        !std::getenv("GGML_AXERA_Q4E_SELFCHECK") &&
        !std::getenv("GGML_AXERA_Q4E_NONDET");
    const size_t ple_row_elems = (size_t) (ngram.ngram_size - 1) * (size_t) ngram.heads_per_ngram * (size_t) index_row;
    const bool fast_batch_env_ok = layered && diag_off && !mtp_spec_active && ple_row_elems == (size_t) hidden;
    const bool df2_multi_ok = layered && df2.active && df2.ready && !warmup_active() &&
        !image_rows && !nonuniform && !std::getenv("GGML_AXERA_Q38FN_STATE_EACH_DIR");
    const bool want_argmax = n_out > 0 && n_out <= 64 && axera::argmax_wanted() && !axera::argmax_has_suppress();

    // Classify every run for multi-slot batch kernels (verify_4x8 & dec_loop40_batch8)
    std::vector<int> slot_counts((size_t) std::max(1, n_slots), 0);
    for (const auto & run : runs) {
        if (run.slot >= 0 && run.slot < n_slots) {
            ++slot_counts[(size_t) run.slot];
        }
    }
    const int64_t max_cell_lim = n_slots > 1 ? seq_context : context;
    std::vector<uint8_t> can_v4(runs.size(), 0);
    std::vector<uint8_t> can_b8(runs.size(), 0);
    std::vector<uint8_t> can_v8_single(runs.size(), 0);
    int n_v4_multi = 0;
    int n_b8_elig  = 0;

    if (fast_batch_env_ok && n_slots > 1 && n_slots <= 8) {
        for (size_t ri = 0; ri < runs.size(); ++ri) {
            const auto & run = runs[ri];
            const int sid = run.slot;
            if (sid < 0 || sid >= n_slots) continue;
            int run_n_out = 0;
            for (int k = 0; k < run.len; ++k) {
                if (graph_to_out[run.r0 + k] >= 0) ++run_n_out;
            }
            // Peek slot state without mutating active_slot
            const bool is_act = (sid == active_slot);
            const int64_t sl_cell       = is_act ? cell          : slots[(size_t) sid].cell;
            const size_t  sl_tok_n      = is_act ? tok_hist.size() : slots[(size_t) sid].tok_hist.size();
            const auto &  sl_pos_hist   = is_act ? pos_hist      : slots[(size_t) sid].pos_hist;
            const bool    sl_ver_pend   = is_act ? ver_pending   : slots[(size_t) sid].ver_pending;
            const int64_t sl_ver_c0     = is_act ? ver_c0        : slots[(size_t) sid].ver_c0;
            const int64_t sl_ver_pos0   = is_act ? ver_pos0      : slots[(size_t) sid].ver_pos0;
            const int     sl_ver_rows   = is_act ? ver_rows      : slots[(size_t) sid].ver_rows;
            const bool    sl_ver_df2    = is_act ? ver_df2_mode  : slots[(size_t) sid].ver_df2_mode;
            const bool    sl_ver_fused  = is_act ? ver_fused_mode : slots[(size_t) sid].ver_fused_mode;
            int64_t sl_last_max_pos = -1;
            if (sl_cell > 0 && sl_pos_hist.size() >= (size_t) sl_cell * 4) {
                const size_t base = (size_t) (sl_cell - 1) * 4;
                sl_last_max_pos = std::max({ (int64_t) sl_pos_hist[base], (int64_t) sl_pos_hist[base + 1], (int64_t) sl_pos_hist[base + 2] });
            }
            const auto route = qwen4exp_mtp::resolve_batch_route(
                mr, false, false, (int64_t) pos[run.r0], sl_cell, sl_last_max_pos,
                sl_ver_pend, sl_ver_c0, sl_ver_pos0, sl_ver_rows);
            bool route_ok = !route.invalid && route.c0 > 0 && route.c0 + run.len <= max_cell_lim;
            if (route_ok && !route.mrope) {
                for (int k = 1; k < run.len; ++k) {
                    if (pos[run.r0 + k] != pos[run.r0] + k) {
                        route_ok = false;
                        break;
                    }
                }
            }
            if (route_ok) {
                if (sl_ver_pend) {
                    route_ok = route.verify_rewind && route.c0 > sl_ver_c0 && route.c0 <= sl_ver_c0 + sl_ver_rows;
                } else {
                    route_ok = ((int64_t) sl_tok_n == route.c0 && sl_cell == route.c0);
                }
            }
            if (!route_ok) continue;

            const bool unique_slot = (slot_counts[(size_t) sid] == 1);
            if (df2_multi_ok && run.len >= 1 && run.len <= 8 && (run.len == 1 || run_n_out == run.len) &&
                (!sl_ver_pend || sl_ver_df2)) {
                can_v8_single[ri] = 1;
                if (unique_slot && batch_k_on && df2.has_verify_4x8) {
                    can_v4[ri] = 1;
                    if (run.len >= 2) {
                        ++n_v4_multi;
                    }
                }
            }
            if (unique_slot && batch_k_on && b8.ready && run.len == 1 &&
                (!sl_ver_pend || sl_ver_df2 || sl_ver_fused) &&
                (b8.has_head8 || want_argmax)) {
                can_b8[ri] = 1;
                ++n_b8_elig;
            }
        }
    }

    // Decide execution plan across runs:
    //  - Pure single-token multi-user decode (n_v4_multi == 0 && n_b8_elig >= 2): route to dec_loop40_batch8 (B<=8, 39ms/8u!)
    //  - Speculative verify (n_v4_multi >= 1): batch verify runs via verify_4x8 (S<=4, 67ms/4u);
    //    piggyback len==1 runs into verify_4x8 if total <= 4, otherwise split len==1 runs to dec_loop40_batch8!
    std::vector<slot_run> v4_queue;
    std::vector<slot_run> b8_queue;
    std::vector<slot_run> seq_queue;
    const bool use_b8_for_len1 = (n_b8_elig >= 2) &&
        (n_v4_multi == 0 || (n_v4_multi + n_b8_elig > 4));
    for (size_t ri = 0; ri < runs.size(); ++ri) {
        if (use_b8_for_len1 && can_b8[ri]) {
            b8_queue.push_back(runs[ri]);
        } else if (can_v4[ri]) {
            v4_queue.push_back(runs[ri]);
        } else {
            seq_queue.push_back(runs[ri]);
        }
    }
    // If a queue only has 1 run, let single-slot compute_run handle it (lower S=1 latency)
    if (v4_queue.size() == 1) {
        seq_queue.push_back(v4_queue[0]);
        v4_queue.clear();
    }
    if (b8_queue.size() == 1) {
        seq_queue.push_back(b8_queue[0]);
        b8_queue.clear();
    }

    // Determine if ALL runs in this graph have fused NPU argmax (atomic 0.00 ms greedy publish)
    bool all_argmax_capable = want_argmax && (n_out == T);
    if (all_argmax_capable) {
        for (size_t ri = 0; ri < runs.size(); ++ri) {
            const bool in_b8 = use_b8_for_len1 && can_b8[ri] && !b8_queue.empty();
            const bool in_v4 = !in_b8 && can_v4[ri] && !v4_queue.empty();
            if (!in_b8 && !in_v4 && !can_v8_single[ri]) {
                all_argmax_capable = false;
                break;
            }
        }
    }
    multi_argmax_sink sink;
    if (all_argmax_capable) {
        sink.active = true;
        sink.all_ok = true;
        sink.pids.assign((size_t) n_out, -1);
        sink.pvals.assign((size_t) n_out, 0.0f);
    }

    // Fast single-pass Verify_8x4 when 5..8 slots all have run.len <= 4!
    if (q4e_verify_8x4_enabled() && df2.has_verify_8x4 && v4_queue.size() >= 5 && v4_queue.size() <= 8) {
        bool all_le4 = true;
        for (const auto & rn : v4_queue) {
            if (rn.len > 4) {
                all_le4 = false;
                break;
            }
        }
        if (all_le4) {
            const ggml_status st = run_df2_verify_8x4_chunk(
                v4_queue.data(), (int) v4_queue.size(), text_tokens, pos.data(), p4.data(), mr,
                logits, graph_to_out.data(), &sink);
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            v4_queue.clear();
        }
    }

    // Execute batched verify_4x8 chunks (S = 2..4; leftover S=1 falls through to seq_queue)
    for (size_t i = 0; i < v4_queue.size(); ) {
        const size_t rem = v4_queue.size() - i;
        if (rem == 1) {
            seq_queue.push_back(v4_queue[i]);
            break;
        }
        const int S = (int) std::min<size_t>(4, rem);
        const ggml_status st = run_df2_verify_4x8_chunk(
            &v4_queue[i], S, text_tokens, pos.data(), p4.data(), mr,
            logits, graph_to_out.data(), &sink);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        i += (size_t) S;
    }

    // Execute batched dec_loop40_batch8 chunks (B = 2..8; leftover B=1 falls through to seq_queue)
    for (size_t i = 0; i < b8_queue.size(); ) {
        const size_t rem = b8_queue.size() - i;
        if (rem == 1) {
            seq_queue.push_back(b8_queue[i]);
            break;
        }
        const int B = (int) std::min<size_t>(8, rem);
        const ggml_status st = run_batch8_decode_chunk(
            &b8_queue[i], B, text_tokens, pos.data(), p4.data(), mr,
            logits, graph_to_out.data(), &sink);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
        i += (size_t) B;
    }

    // Pack concurrent page-aligned pure-text prefills in seq_queue into shared pre_moe_1024/2048/4096 waves!
    if (q4e_packed_prefill_enabled() && n_slots > 1 && seq_queue.size() >= 2 &&
        layered && layered_plan.layer_first && layered_plan.tail_prefill && layered_plan.max_pages >= 2 &&
        diag_off && !embd_batch && !mixed_batch && !image_rows && !nonuniform && !mtp_spec_active &&
        !std::getenv("GGML_AXERA_Q4E_PAGE_SERIAL") && !std::getenv("GGML_AXERA_Q4E_MOE_PER_PAGE") &&
        !std::getenv("GGML_AXERA_Q4E_MIXER_FLUSH") && !std::getenv("GGML_AXERA_Q4E_MOE_FRESH_ALL")) {
        const int df2_short_max = [] {
            const char * e = std::getenv("GGML_AXERA_Q4E_DF2_SHORT_PREFILL_MAX");
            return e && *e ? std::max(0, std::atoi(e)) : 48;
        }();
        std::vector<int> sq_slot_cnt((size_t) n_slots, 0);
        for (const auto & rn : seq_queue) {
            if (rn.slot >= 0 && rn.slot < n_slots) ++sq_slot_cnt[(size_t) rn.slot];
        }
        std::vector<uint8_t> can_pack(seq_queue.size(), 0);
        int n_pack_elig = 0;
        int pack_tot_toks = 0;
        bool has_non_short = false;
        for (size_t i = 0; i < seq_queue.size(); ++i) {
            const auto & rn = seq_queue[i];
            if (rn.slot < 0 || rn.slot >= n_slots || sq_slot_cnt[(size_t) rn.slot] != 1) continue;
            if (rn.len < 2 || rn.len > PREFILL_ROWS * layered_plan.max_pages) continue;
            // Verify consecutive text positions
            bool consec = true;
            for (int k = 1; k < rn.len; ++k) {
                if (pos[rn.r0 + k] != pos[rn.r0] + k) { consec = false; break; }
            }
            if (!consec) continue;
            const bool is_act = (rn.slot == active_slot);
            const int64_t sl_cell       = is_act ? cell            : slots[(size_t) rn.slot].cell;
            const size_t  sl_tok_n      = is_act ? tok_hist.size() : slots[(size_t) rn.slot].tok_hist.size();
            const auto &  sl_pos_hist   = is_act ? pos_hist        : slots[(size_t) rn.slot].pos_hist;
            const bool    sl_ver_pend   = is_act ? ver_pending     : slots[(size_t) rn.slot].ver_pending;
            const int64_t sl_ver_c0     = is_act ? ver_c0          : slots[(size_t) rn.slot].ver_c0;
            const int64_t sl_ver_pos0   = is_act ? ver_pos0        : slots[(size_t) rn.slot].ver_pos0;
            const int     sl_ver_rows   = is_act ? ver_rows        : slots[(size_t) rn.slot].ver_rows;
            int64_t sl_last_max = -1;
            if (sl_cell > 0 && sl_pos_hist.size() >= (size_t) sl_cell * 4) {
                const size_t b = (size_t) (sl_cell - 1) * 4;
                sl_last_max = std::max({ (int64_t) sl_pos_hist[b], (int64_t) sl_pos_hist[b + 1], (int64_t) sl_pos_hist[b + 2] });
            }
            const auto rt = qwen4exp_mtp::resolve_batch_route(
                false, false, false, (int64_t) pos[rn.r0], sl_cell, sl_last_max,
                sl_ver_pend, sl_ver_c0, sl_ver_pos0, sl_ver_rows);
            if (rt.invalid || rt.mrope || rt.verify_rewind) continue;
            if ((rt.c0 % PAGE) != 0) continue;
            // Never steal speculative verify runs (c0 > 0, all rows need logits, len <= 8) from verify8!
            if (rt.c0 > 0 && rn.len <= 8) {
                int rn_out = 0;
                for (int k = 0; k < rn.len; ++k) {
                    if (graph_to_out[rn.r0 + k] >= 0) ++rn_out;
                }
                if (rn_out == rn.len) continue;
            }
            if (rt.c0 > 0 && ((int64_t) sl_tok_n != rt.c0 || sl_cell != rt.c0)) continue;
            if (rt.c0 + rn.len > seq_context) continue;
            can_pack[i] = 1;
            ++n_pack_elig;
            pack_tot_toks += rn.len;
            if (!(df2_multi_ok && rt.c0 == 0 && rn.len <= df2_short_max)) {
                has_non_short = true;
            }
        }
        if (n_pack_elig >= 2 && (has_non_short || pack_tot_toks >= 128)) {
            std::vector<slot_run> leftover;
            std::vector<slot_run> cur_wave;
            int cur_pages = 0;
            auto flush_wave = [&]() -> ggml_status {
                if (cur_wave.size() >= 2) {
                    const ggml_status st = run_layered_prefill_packed(
                        cur_wave, text_tokens, pos.data(), p4.data(), logits, graph_to_out.data(), &sink);
                    cur_wave.clear();
                    cur_pages = 0;
                    return st;
                }
                for (const auto & x : cur_wave) leftover.push_back(x);
                cur_wave.clear();
                cur_pages = 0;
                return GGML_STATUS_SUCCESS;
            };
            for (size_t i = 0; i < seq_queue.size(); ++i) {
                if (!can_pack[i]) {
                    leftover.push_back(seq_queue[i]);
                    continue;
                }
                const int rp = (seq_queue[i].len + PREFILL_ROWS - 1) / PREFILL_ROWS;
                if (cur_pages + rp > layered_plan.max_pages && !cur_wave.empty()) {
                    const ggml_status st = flush_wave();
                    if (st != GGML_STATUS_SUCCESS) return st;
                }
                cur_wave.push_back(seq_queue[i]);
                cur_pages += rp;
            }
            const ggml_status st = flush_wave();
            if (st != GGML_STATUS_SUCCESS) return st;
            seq_queue.swap(leftover);
        }
    }

    // Execute any remaining runs (prefills, c0==0, singletons, duplicate-slot runs) sequentially
    // Snapshot multimodal input tensors before any seq_queue run writes result_output, because
    // ggml_gallocr may reuse inp_mixed_embd / input_embed / inp_mixed_slots / inp_mixed_tokens
    // memory for logits once the graph's early input ops finish.
    std::vector<uint8_t> snap_embd_buf, snap_mslots_buf, snap_mtoks_buf;
    ggml_tensor snap_input_embed{}, snap_mixed_embd{}, snap_mixed_slots{}, snap_mixed_toks{};
    ggml_tensor * seq_input_embed = input_embed;
    ggml_tensor * seq_mixed_embd  = fast_mixed_embd;
    ggml_tensor * seq_mixed_slots = fast_mixed_slots;
    ggml_tensor * seq_mixed_toks  = fast_mixed_toks;
    std::vector<uint8_t> row_is_img;
    if (image_rows) {
        if (embd_batch && input_embed && input_embed->data) {
            const size_t nb = ggml_nbytes(input_embed);
            snap_embd_buf.resize(nb);
            std::memcpy(snap_embd_buf.data(), input_embed->data, nb);
            snap_input_embed = *input_embed;
            snap_input_embed.data = snap_embd_buf.data();
            seq_input_embed = &snap_input_embed;
        } else if (mixed_batch) {
            ggml_tensor * me = used_fast_scan ? fast_mixed_embd  : names.find("inp_mixed_embd");
            ggml_tensor * ms = used_fast_scan ? fast_mixed_slots : names.find("inp_mixed_slots");
            ggml_tensor * mt = used_fast_scan ? fast_mixed_toks  : names.find("inp_mixed_tokens");
            if (me && me->data) {
                const size_t nb = ggml_nbytes(me);
                snap_embd_buf.resize(nb);
                std::memcpy(snap_embd_buf.data(), me->data, nb);
                snap_mixed_embd = *me;
                snap_mixed_embd.data = snap_embd_buf.data();
                seq_mixed_embd = &snap_mixed_embd;
            }
            if (ms && ms->data) {
                const size_t nb = ggml_nbytes(ms);
                snap_mslots_buf.resize(nb);
                std::memcpy(snap_mslots_buf.data(), ms->data, nb);
                snap_mixed_slots = *ms;
                snap_mixed_slots.data = snap_mslots_buf.data();
                seq_mixed_slots = &snap_mixed_slots;
            }
            if (mt && mt->data) {
                const size_t nb = ggml_nbytes(mt);
                snap_mtoks_buf.resize(nb);
                std::memcpy(snap_mtoks_buf.data(), mt->data, nb);
                snap_mixed_toks = *mt;
                snap_mixed_toks.data = snap_mtoks_buf.data();
                seq_mixed_toks = &snap_mixed_toks;
            }
        }
        row_is_img.assign((size_t) T, 1);
        if (mixed_batch) {
            const ggml_tensor * mslots = seq_mixed_slots;
            if (mslots && mslots->type == GGML_TYPE_I64 && mslots->data) {
                const int64_t * sd = (const int64_t *) mslots->data;
                for (int64_t j = 0; j < mslots->ne[0]; ++j) {
                    const int64_t gr = sd[j];
                    if (gr >= 0 && gr < T) {
                        row_is_img[(size_t) gr] = 0;
                    }
                }
            }
        }
    }
    for (const auto & run : seq_queue) {
        bool run_nonuniform = false;
        bool run_image_rows = false;
        for (int i = 0; i < run.len; ++i) {
            if (!run_nonuniform) {
                const size_t base = (size_t) (run.r0 + i) * 4;
                run_nonuniform = p4[base + 1] != p4[base] || p4[base + 2] != p4[base];
            }
            if (!run_image_rows && !row_is_img.empty()) {
                run_image_rows = row_is_img[(size_t) (run.r0 + i)] != 0;
            }
            if (run_nonuniform && (row_is_img.empty() || run_image_rows)) {
                break;
            }
        }
        const ggml_status st = compute_run(
            g, run.slot, run.len, text_tokens + run.r0, pos.data() + run.r0, p4.data() + (size_t) run.r0 * 4,
            mr, run_image_rows, run_nonuniform, seq_input_embed, logits, graph_to_out.data() + run.r0, n_out,
            used_fast_scan, fast_h_nextn, seq_mixed_embd, seq_mixed_slots, seq_mixed_toks,
            &sink, run.r0, T);
        if (st != GGML_STATUS_SUCCESS) {
            return st;
        }
    }
    if (sink.active && sink.all_ok && sink.filled == n_out && n_out > 0) {
        if (axera::argmax_publish(sink.pids.data(), sink.pvals.data(), n_out, logits->data, (size_t) logits->nb[1])) {
            if (ggml_backend_buffer_is_axera(logits->buffer)) {
                auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                ctx->clean_p     = logits->data;
                ctx->clean_n     = (size_t) n_out * (size_t) logits->nb[1];
                ctx->clean_epoch = axera_graph_epoch;
            }
        }
    }
    if (n_out > 0) {
        output_head::after(g, names);
    }
    return GGML_STATUS_SUCCESS;
}

ggml_status qwen4exp::compute_run(
    ggml_cgraph * g, int slot_id, int T, const int32_t * text_tokens,
    const int32_t * pos, const int32_t * p4, bool mr, bool image_rows, bool nonuniform,
    ggml_tensor * input_embed, ggml_tensor * logits, const int * graph_to_out, int n_out,
    bool used_fast_scan, ggml_tensor * fast_h_nextn, ggml_tensor * fast_mixed_embd,
    ggml_tensor * fast_mixed_slots, ggml_tensor * fast_mixed_toks,
    multi_argmax_sink * argmax_sink, int row_off, int batch_T) {
    if (n_slots > 1) {
        switch_slot(slot_id);
    }
    const char * prof_call_env = std::getenv("GGML_AXERA_Q4E_PROF_CALL");
    const bool prof_call = prof_call_env && *prof_call_env && std::atoi(prof_call_env) != 0;
    const bool embd_batch = input_embed->op == GGML_OP_NONE;
    const bool mixed_batch = input_embed->op == GGML_OP_SET_ROWS;
    int run_n_out = 0;
    for (int i = 0; i < T; ++i) {
        if (graph_to_out[i] >= 0) ++run_n_out;
    }
    std::vector<int32_t> lin((size_t) T);
    int64_t last_max_pos = -1;
    if (cell > 0 && pos_hist.size() >= (size_t) cell * 4) {
        const size_t base = (size_t) (cell - 1) * 4;
        last_max_pos = std::max({ (int64_t) pos_hist[base], (int64_t) pos_hist[base + 1], (int64_t) pos_hist[base + 2] });
    }
    const qwen4exp_mtp::batch_route route = qwen4exp_mtp::resolve_batch_route(
        mr, image_rows, nonuniform, (int64_t) pos[0], cell, last_max_pos,
        ver_pending, ver_c0, ver_pos0, ver_rows);
    if (route.invalid) {
        GGML_LOG_ERROR("axera qwen4exp: invalid batch slot=%d pos[0]=%d (cell=%lld last_max_pos=%lld ver_pending=%d ver_c0=%lld ver_pos0=%lld ver_rows=%d)\n",
                       slot_id, pos[0], (long long) cell, (long long) last_max_pos, (int) ver_pending,
                       (long long) ver_c0, (long long) ver_pos0, ver_rows);
        last_seq_status = (int) SEQ_MISS;
        return GGML_STATUS_FAILED;
    }
    int64_t c0 = route.c0;
    bool mrope = route.mrope;
    if (!mrope) {
        for (int i = 1; i < T; ++i) {
            if (pos[i] != pos[0] + i) {
                GGML_LOG_ERROR("axera qwen4exp: a batch of non-consecutive positions (%d, %d)\n", pos[0], pos[i]);
                return GGML_STATUS_FAILED;
            }
        }
    }
    for (int i = 0; i < T; ++i) lin[i] = (int32_t) (c0 + i);
    const int64_t max_cell_lim = n_slots > 1 ? seq_context : context;
    if (c0 < 0 || c0 + T > max_cell_lim) {
        GGML_LOG_ERROR("axera qwen4exp: batch slot=%d %lld + %d is outside the %lld-cell context\n",
                       slot_id, (long long) c0, T, (long long) max_cell_lim);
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
        const bool state_dirty = state_owner != state_side::none || cell != 0 || !tok_hist.empty() ||
            ver_pending || df2.pending_nprev > 0;
        if (!skip_clean || state_dirty) {
            reset_state();
        }
        ++sequence_id;
        sequence_uid = next_q4e_sequence_uid();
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
        if (route.verify_rewind && c0 > ver_c0 && c0 <= ver_c0 + ver_rows) {
            verify_rewind(c0);
        } else {
            GGML_LOG_ERROR("axera qwen4exp: batch starts at cell %lld (pos %d) after verify round %lld+%d (pos0 %lld)\n",
                           (long long) c0, pos[0], (long long) ver_c0, ver_rows, (long long) ver_pos0);
            return GGML_STATUS_FAILED;
        }
    }
    if (c0 != 0 && ((int64_t) tok_hist.size() != c0 || cell != c0)) {
        GGML_LOG_ERROR("axera qwen4exp: batch slot=%d starts at %lld, state is at %lld with %zu tokens; replay is unsupported\n",
                       slot_id, (long long) c0, (long long) cell, tok_hist.size());
        last_seq_status = (int) SEQ_MISS;
        return GGML_STATUS_FAILED;
    }
    if (n_slots > 1) {
        if (!ensure_slot_pages(c0 + T)) {
            last_seq_status = (int) SEQ_MISS;
            return GGML_STATUS_FAILED;
        }
        sync_slot_pages_cmm();
    }
    if (pos_hist.size() != tok_hist.size() * 4) {
        GGML_ABORT("axera qwen4exp: M-RoPE history has %zu cells for %zu tokens\n", pos_hist.size() / 4,
                   tok_hist.size());
    }
    // Make every row of this batch visible to the indexer before the first
    // decode row: a T=1 call rewrites the preceding pooled block, which may
    // have been completed by an earlier row of the same batch.
    last_was_mrope = mrope;
    if (image_rows || nonuniform) {
        // Keep the private MTP draft KV window cleanly separated across visual blocks.
        reset_mtp_state();
    }
    pos_hist.insert(pos_hist.end(), p4, p4 + (size_t) T * 4);

    prof_prefill_wall_ms = 0.0;
    prof_prefill_kernel_ms = 0.0;
    prof_full_kernel_ms = 0.0;
    prof_tail_kernel_ms = 0.0;
    prof_tail_decode_ms = 0.0;
    prof_pre_host_ms = 0.0;
    prof_post_host_ms = 0.0;
    prof_full_pages = 0;
    prof_tail_tokens = 0;

    if (df2.active && !df2.ready && inited) {
        ensure_df2_ready();
    }
    const bool df2_on_early = layered && df2.active && df2.ready && !warmup_active() &&
        !std::getenv("GGML_AXERA_Q38FN_STATE_EACH_DIR");
    const int df2_short_max = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_DF2_SHORT_PREFILL_MAX");
        return e && *e ? std::max(0, std::atoi(e)) : 48;
    }();
    ggml_tensor * h_nextn_probe = used_fast_scan ? fast_h_nextn : names.find("h_nextn");
    const char * selfcheck = std::getenv("GGML_AXERA_Q4E_SELFCHECK");
    const char * dump_env = std::getenv("GGML_AXERA_Q4E_DUMP");
    const bool df2_short_prefill = df2_on_early && df2_short_max >= 2 &&
        c0 == 0 && T >= 2 && T <= df2_short_max && !image_rows && !nonuniform &&
        !nondet_capture && !nondet_replaying &&
        !(dump_env && *dump_env) && !(selfcheck && *selfcheck && std::atoi(selfcheck) != 0);

    std::vector<int32_t> image_tokens;
    const int32_t * tokens = text_tokens;
    xb_direct_f32 = false;
    const char * direct_env = std::getenv("GGML_AXERA_Q4E_DIRECT_SEED");
    const bool direct_on = !direct_env || !*direct_env || std::atoi(direct_env) != 0;
    const size_t direct_bytes = (size_t) T * branches * hidden * sizeof(float);
    xb_direct_f32 = !df2_short_prefill && !embd_batch && !mixed_batch && direct_on && layered_plan.layer_first &&
        c0 % PAGE == 0 && T > 1 && T <= PREFILL_ROWS * layered_plan.max_pages &&
        !nondet_capture && direct_bytes <= layered_rt.res[0]->size &&
        !(selfcheck && *selfcheck && std::atoi(selfcheck) != 0);

    // The n-gram gather only needs the token ids.  Start it before the much
    // larger residual seed gather so its random PLE-table reads overlap that
    // bandwidth-heavy copy instead of extending the pre-submit critical path.
    ngram_deferred = false;
    const char * batch_env = std::getenv("GGML_AXERA_Q4E_PREFILL_BATCH");
    const bool batch_enabled = !batch_env || !*batch_env || std::atoi(batch_env) != 0;
    const char * selfcheck_env = selfcheck;
    const bool direct_ple_on = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_DIRECT_PLE");
        return !e || !*e || std::atoi(e) != 0;
    }();
    const bool defer_ngram = !df2_short_prefill && xb_direct_f32 && batch_enabled && layered_plan.layer_first && T > 1 && direct_ple_on &&
        !nondet_capture && !nondet_replaying && !(dump_env && *dump_env) &&
        !(selfcheck_env && *selfcheck_env && std::atoi(selfcheck_env) != 0);
    const bool lazy_seed_on = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_LAZY_SEED");
        // The board A/B showed the page-streamed seed's host-pool work
        // competing with the submission worker: 4k kernel-out 100.8 ms versus
        // 85.7 ms for the one-shot seed.  Keep the streaming schedule behind
        // an explicit switch for overlap experiments, but default to the
        // faster single gather before the first submit.
        return e && *e && std::atoi(e) != 0;
    }();
    xb_direct_lazy = xb_direct_f32 && batch_enabled && layered_plan.layer_first && T > PREFILL_ROWS && lazy_seed_on;
    if (defer_ngram) {
        ngram_page_bufs.clear();
        const int pages = (T + PREFILL_ROWS - 1) / PREFILL_ROWS;
        ngram_page_bufs.reserve((size_t) pages);
        for (int page = 0; page < pages; ++page) {
            auto & dc = dyn_pre_pages.at((size_t) page);
            auto it = dc.find("ple_embd");
            const size_t page_bytes = (size_t) PREFILL_ROWS * hidden * sizeof(ggml_bf16_t);
            if (it == dc.end() || it->second->size < page_bytes) {
                GGML_ABORT("axera qwen4exp: PLE page %d has no %zu-byte ple_embd staging\n",
                           page, page_bytes);
            }
            ngram_page_bufs.push_back(&it->second);
        }
    }
    df2.tok_embd_preloaded = false;
    df2.ple_embd_preloaded = false;
    bool df2_direct_ple = false;
    if (embd_batch) {
        image_tokens.assign((size_t) T, ngram.image);
        tokens = image_tokens.data();
        gather_embd_rows(input_embed, T, row_off, batch_T);
    } else if (mixed_batch) {
        ggml_tensor * mixed_embd = fast_mixed_embd ? fast_mixed_embd : (used_fast_scan ? nullptr : names.find("inp_mixed_embd"));
        if (!mixed_embd) {
            GGML_ABORT("axera qwen4exp: mixed batch has no inp_mixed_embd\n");
        }
        ggml_tensor * mixed_slots = fast_mixed_slots ? fast_mixed_slots : (used_fast_scan ? nullptr : names.find("inp_mixed_slots"));
        ggml_tensor * mixed_ids   = fast_mixed_toks  ? fast_mixed_toks  : (used_fast_scan ? nullptr : names.find("inp_mixed_tokens"));
        if (!mixed_slots || !mixed_ids) {
            GGML_ABORT("axera qwen4exp: mixed batch has no inp_mixed_slots/inp_mixed_tokens\n");
        }
        gather_mixed_rows(mixed_embd, mixed_slots, mixed_ids, T, image_tokens, row_off, batch_T);
        tokens = image_tokens.data();
    } else {
        const bool use_df2_t1 = !df2.bypass_t1 || !(dec || layered_dec);
        const bool df2_direct_tok = layered && df2.active && df2.ready && !warmup_active() &&
            !nonuniform && !std::getenv("GGML_AXERA_Q38FN_STATE_EACH_DIR") &&
            ((c0 > 0 && T >= 2 && T <= 8 && run_n_out == T) || (T == 1 && use_df2_t1) ||
             (df2_short_prefill && T <= 8));
        if (df2_direct_tok) {
            // Fast path: dequantize Q8_0 token rows directly into Verify8's 1-branch CMM buffer (skipping 4-branch xb copy!).
            // Row 0 often equals the anchor token just dequantized into df2.noise_embd[0] during Draft!
            ggml_bf16_t * dst = (ggml_bf16_t *) df2.v8_tok_embd->vir;
            for (int r = 0; r < T; ++r) {
                const int64_t id = tokens[r];
                if (id < 0 || id >= tok_table->ne[1]) {
                    GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id,
                               (long long) tok_table->ne[1]);
                }
                if (n_slots == 1 && r == 0 && id == df2.last_anchor_id) {
                    std::memcpy(dst, df2.noise_embd->vir, (size_t) hidden * sizeof(ggml_bf16_t));
                } else {
                    q8_row(tok_data + (size_t) id * tok_row_bytes, hidden, dst + (size_t) r * (size_t) hidden);
                }
            }
            if (T < 8) {
                std::memset(dst + (size_t) T * (size_t) hidden, 0, (size_t) (8 - T) * (size_t) hidden * sizeof(ggml_bf16_t));
            }
            df2.tok_embd_preloaded = true;
            const size_t ple_row_elems = (size_t) (ngram.ngram_size - 1) * (size_t) ngram.heads_per_ngram * (size_t) index_row;
            df2_direct_ple = !nondet_capture && !nondet_replaying && ple_row_elems == (size_t) hidden;
        } else if (xb_direct_lazy) {
            // Page 0 is gathered by run_layered_prefill just before the first
            // submit; later pages overlap the preceding page's NPU work.
        } else if (xb_direct_f32) {
            float * seed = (float *) layered_rt.res[0]->vir;
            gather_token_rows_f32(tokens, T, seed);
            flush_range(layered_rt.res[0], seed, direct_bytes);
        } else {
            gather_token_rows(tokens, T);
        }
    }
    if (defer_ngram) {
        ngram_deferred = true;
        ngram_direct_pages = true;
        ngram_tokens = tokens;
        ngram_T = T;
        ngram_c0 = c0;
    } else if (df2_direct_ple) {
        ggml_bf16_t * ple_dst = (ggml_bf16_t *) df2.v8_ple_embd->vir;
        gather_ngram(tokens, T, c0, true, false, nullptr, 0, -1, 0, ple_dst);
        if (T < 8) {
            std::memset(ple_dst + (size_t) T * (size_t) hidden, 0,
                        (size_t) (8 - T) * (size_t) hidden * sizeof(ggml_bf16_t));
        }
        df2.ple_embd_preloaded = true;
    } else {
        gather_ngram(tokens, T, c0);
    }
    if (nondet_capture) {
        nondet_record_inputs(tokens, T, p4);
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

    active_h_nextn = h_nextn_probe;
    active_h_nextn_map = nullptr;
    std::vector<int> run_g2o_vec;
    if (active_h_nextn && (!(active_h_nextn->flags & GGML_TENSOR_FLAG_COMPUTE) || !active_h_nextn->data)) {
        active_h_nextn = nullptr;
    }
    if (active_h_nextn) {
        if (n_slots > 1 && !mtp_spec_active) {
            active_h_nextn = nullptr;
        } else {
            const bool is_full_batch = (batch_T > 0 && active_h_nextn->ne[1] == batch_T && batch_T != T);
            GGML_ASSERT(active_h_nextn->type == GGML_TYPE_F32 &&
                        active_h_nextn->ne[0] == (int64_t) branches * hidden &&
                        (active_h_nextn->ne[1] == T || active_h_nextn->ne[1] == n_out || is_full_batch));
            if (is_full_batch) {
                run_g2o_vec.resize((size_t) T);
                for (int r = 0; r < T; ++r) {
                    run_g2o_vec[(size_t) r] = row_off + r;
                }
                active_h_nextn_map = &run_g2o_vec;
            } else if (active_h_nextn->ne[1] != T) {
                run_g2o_vec.assign(graph_to_out, graph_to_out + T);
                active_h_nextn_map = &run_g2o_vec;
            }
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
        flush_df2_gdn_deltas();
        const int64_t cc = c0 + r;
        one_pos[0] = (int32_t) cc;
        const int32_t * rp4 = mrope ? p4 + (size_t) r * 4 : nullptr;
        // The decode call consumes row r of the already gathered batches.
        fill_dynamic(false, cc, 1, one_pos.data(), rp4, mrope, false, r);
        if (!sequence_decode_dumped) {
            dump_sequence_decode_state(cc);
            sequence_decode_dumped = true;
        }
        const char * topk_env = std::getenv("GGML_AXERA_Q4E_HEAD_TOPK");
        const bool head_topk_on = topk_env && std::atoi(topk_env) != 0 && man.has("dec_head_topk");
        const bool try_dec_argmax = layered_dec && man.has("dec_loop40") && !dec_selfcheck &&
            !head_topk_on && nvfp4_head.argmax_ready && axera::argmax_wanted() &&
            graph_to_out[r] >= 0 && !active_h_nextn &&
            !std::getenv("GGML_AXERA_Q38FN_LOGITS_DIR") &&
            ((argmax_sink && argmax_sink->active && argmax_sink->all_ok) ||
             (!argmax_sink && T == 1 && graph_to_out[r] == 0));
        if (!try_dec_argmax && argmax_sink) {
            argmax_sink->all_ok = false;
        }
        axera_timer td("qwen4exp decode1");
        if (try_dec_argmax) {
            run_layered_decode(cc, (int) r, /*skip_head*/ true);
            {
                axera_timer ta("qwen4exp dec_head_nvfp4_argmax");
                nvfp4_head.k_argmax->run(nvfp4_head.argmax_in, nvfp4_head.argmax_out,
                                         "qwen4exp dec_head_nvfp4_argmax");
            }
            td.stop();
            invalidate_range(nvfp4_head.top_ids, nvfp4_head.top_ids->vir, nvfp4_head.top_ids_b);
            invalidate_range(nvfp4_head.top_vals, nvfp4_head.top_vals->vir, nvfp4_head.top_vals_b);
            int32_t tid = 0;
            float   tval = 0.0f;
            std::memcpy(&tid, nvfp4_head.top_ids->vir, sizeof(tid));
            std::memcpy(&tval, nvfp4_head.top_vals->vir, sizeof(tval));
            bool fast_published = false;
            if (argmax_sink && argmax_sink->active && argmax_sink->all_ok) {
                if (axera::argmax_can_publish(&tid, 1)) {
                    const int dr = graph_to_out[r];
                    argmax_sink->pids[(size_t) dr]  = tid;
                    argmax_sink->pvals[(size_t) dr] = tval;
                    ++argmax_sink->filled;
                    float * d = (float *) ((char *) logits->data + (size_t) dr * logits->nb[1]);
                    if (tid >= 0 && tid < vocab) {
                        d[tid] = tval;
                    }
                    fast_published = true;
                } else {
                    argmax_sink->all_ok = false;
                }
            } else if (!argmax_sink && graph_to_out[r] == 0) {
                axera_timer pub_t("qwen4exp host_publish_argmax");
                if (axera::argmax_publish(&tid, &tval, 1, logits->data, (size_t) logits->nb[1])) {
                    float * d = (float *) logits->data;
                    if (tid >= 0 && tid < vocab) {
                        d[tid] = tval;
                    }
                    if (ggml_backend_buffer_is_axera(logits->buffer)) {
                        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
                        ctx->clean_p     = logits->data;
                        ctx->clean_n     = (size_t) logits->nb[1];
                        ctx->clean_epoch = axera_graph_epoch;
                    }
                    fast_published = true;
                }
            }
            if (!fast_published) {
                if (argmax_sink) {
                    argmax_sink->all_ok = false;
                }
                run_dec_head_full(cc);
                publish(layered_dec_rt.logits, 0, logits, graph_to_out[r], cc);
            }
        } else {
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

    const bool ver4_force = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_VERIFY4");
        return e && *e && std::atoi(e) != 0;
    }();
    const bool df2_on = df2_on_early;
    if (df2_on) {
        const int32_t first_lpos = mrope ? p4[0] : pos[0];
        df2_trim_from(first_lpos);
    }
    if (df2_on && c0 > 0 && T >= 2 && T <= 8 && run_n_out == T && !image_rows && !nonuniform) {
        run_df2_verify8(c0, 0, T, lin.data(), mrope ? p4 : nullptr, mrope,
                        /*set_pending*/ true, graph_to_out, logits, argmax_sink);
        cell = c0 + T;
    } else if (df2_on && T == 1 && !image_rows && !nonuniform) {
        df2_promote_accept_to_tail();
        if (!df2.bypass_t1 || !(dec || layered_dec)) {
            run_df2_verify8(c0, 0, 1, lin.data(), mrope ? p4 : nullptr, mrope,
                            /*set_pending*/ false, graph_to_out, logits, argmax_sink);
            cell = c0 + 1;
        } else {
            if (state_owner == state_side::prefill) {
                copy_prefill_to_decode(true);
            }
            state_owner = state_side::decode;
            decode_row(0);
        }
    } else if (df2_short_prefill) {
        // Short-prompt Verify8 fast path (T <= 48, c0 == 0): skips 256/1024-row prefill
        // padding + 82 kernel launches, running fused 40L Verify8 in 8-token chunks (~25 ms/8 tok).
        df2_promote_accept_to_tail();
        for (int r = 0; r < T; ) {
            const int64_t chunk_c0 = c0 + r;
            const int n = std::min(8, T - r);
            const int32_t * vp4 = mrope ? p4 + (size_t) r * 4 : nullptr;
            run_df2_verify8(chunk_c0, r, n, lin.data() + r, vp4, mrope,
                            /*set_pending*/ false, graph_to_out + r, logits, argmax_sink);
            cell = chunk_c0 + n;
            r += n;
        }
    } else if (layered && has_ver4_loop40 && (mtp_spec_active || ver4_force) && c0 > 0 && T >= 2 && T <= ver4_rows &&
        run_n_out == T && !image_rows && !nonuniform) {
        flush_df2_gdn_deltas();
        if (state_owner == state_side::prefill) {
            copy_prefill_to_decode(true);
        }
        state_owner = state_side::decode;
        axera_timer tv4("qwen4exp verify4_fused");
        run_verify4_loop40(c0, 0, T, lin.data(), mrope ? p4 : nullptr, mrope);
        tv4.stop();
        if (active_h_nextn) {
            export_h_nextn_rows(ver4_res[1], 0, 0, T);
        }
        int src_rows[4];
        int dst_rows[4];
        int pub_n = 0;
        for (int row_idx = 0; row_idx < T; ++row_idx) {
            if (graph_to_out[row_idx] >= 0) {
                src_rows[pub_n] = row_idx;
                dst_rows[pub_n] = graph_to_out[row_idx];
                ++pub_n;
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
                axera_timer pub_t("qwen4exp host_publish_argmax");
                invalidate_range(ver4_top_ids, ver4_top_ids->vir, ver4_top_ids_b);
                invalidate_range(ver4_top_vals, ver4_top_vals->vir, ver4_top_vals_b);
                const int32_t * raw_ids  = (const int32_t *) ver4_top_ids->vir;
                const float   * raw_vals = (const float *) ver4_top_vals->vir;
                int32_t pids[4];
                float   pvals[4];
                for (int i = 0; i < pub_n; ++i) {
                    pids[i]  = raw_ids[src_rows[i]];
                    pvals[i] = raw_vals[src_rows[i]];
                }
                if (axera::argmax_publish(pids, pvals, pub_n, logits->data, (size_t) logits->nb[1])) {
                    for (int i = 0; i < pub_n; ++i) {
                        float * d = (float *) ((char *) logits->data + (size_t) dst_rows[i] * logits->nb[1]);
                        if (pids[i] >= 0 && pids[i] < vocab) {
                            d[pids[i]] = pvals[i];
                        }
                    }
                    if (ggml_backend_buffer_is_axera(logits->buffer)) {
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
            publish_many(ver4_logits, src_rows, dst_rows, pub_n, logits, c0);
        }
        cell = c0 + T;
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
        std::vector<qwen4exp_state::batch_part> parts;
        try {
            parts = qwen4exp_state::plan_batch(c0, T, tail_prefill && layered_plan.layer_first,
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
        const char * gl_env = std::getenv("GGML_AXERA_Q4E_GROUP_LOG");
        const bool gl = gl_env && *gl_env && std::atoi(gl_env) != 0;
        if (prof_call || gl) {
            std::fprintf(stderr, "qwen4exp call: c0=%lld T=%d layer_first=%d tail_prefill=%d parts=%zu\n",
                         (long long) c0, T, (int) layered_plan.layer_first, (int) tail_prefill, parts.size());
        }
        if (gl) {
            for (const qwen4exp_state::batch_part & part : parts) {
                std::fprintf(stderr, "qwen4exp part: %s start=%lld rows=%d\n",
                             part.kind == qwen4exp_state::batch_part_kind::prefill ? "prefill" : "decode",
                             (long long) part.start, part.rows);
            }
        }
        for (const qwen4exp_state::batch_part & part : parts) {
            const int64_t off = part.start - c0;
            if (part.kind == qwen4exp_state::batch_part_kind::prefill) {
                if (df2.active && df2.ready) {
                    flush_df2_gdn_deltas();
                    df2_promote_accept_to_tail();
                    flush_df2_tail_ctx();
                }
                if (state_owner == state_side::decode) {
                    copy_decode_to_prefill(true);
                }
                state_owner = state_side::prefill;
                axera_timer tf("qwen4exp prefill256");
                run_layered_prefill(part.start, part.rows, off, lin.data() + off,
                                    mrope ? p4 + (size_t) off * 4 : nullptr, mrope,
                                    graph_to_out + off, logits, tokens + off);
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
            if (layered_ver && part.rows == layered_ver_plan.rows && part.rows > 1) {
                flush_df2_gdn_deltas();
                const int64_t verify_c0 = part.start;
                const int32_t * vp4 = mrope ? p4 + (size_t) off * 4 : nullptr;
                fill_dynamic(false, verify_c0, part.rows, lin.data() + off, vp4, mrope, false, off,
                             nullptr, true);
                fill_rope(verify_c0, part.rows, 4, false, lin.data() + off, vp4, mrope, true);
                axera_timer tv("qwen4exp verify1");
                run_layered_verify(verify_c0, off);
                ver_pos0 = pos[(size_t) off];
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
            const bool decode_chunk = [] {
                const char * e = std::getenv("GGML_AXERA_Q4E_DECODE_CHUNK");
                return !e || !*e || std::atoi(e) != 0;
            }();
            const bool can_chunk_ver4 = decode_chunk && has_ver4_loop40 && ver4_rows >= 2 &&
                !std::getenv("GGML_AXERA_Q38FN_STATE_EACH_DIR") &&
                part.start > 0 && part.rows >= 2;
            const bool decode_tail = part.start % PAGE == 0 && part.rows < PAGE;
            const auto tail_t0 = std::chrono::steady_clock::now();
            int64_t r = off;
            const int64_t r_end = off + part.rows;
            if (df2_on && !image_rows && !nonuniform && !ngram_deferred) {
                df2_promote_accept_to_tail();
                while (r < r_end) {
                    const int64_t chunk_c0 = c0 + r;
                    const int n = (int) std::min<int64_t>(8, r_end - r);
                    const int32_t * vp4 = mrope ? p4 + (size_t) r * 4 : nullptr;
                    run_df2_verify8(chunk_c0, (int) r, n, lin.data() + r, vp4, mrope,
                                    /*set_pending*/ false, graph_to_out + r, logits, argmax_sink);
                    cell = chunk_c0 + n;
                    r += n;
                }
            } else if (can_chunk_ver4) {
                flush_df2_gdn_deltas();
                while (r + 2 <= r_end) {
                    const int64_t chunk_c0 = c0 + r;
                    // Keep page-ending cell (255) on single-row decode_row so
                    // qsa_raw_tail[page] and page boundary transitions match
                    // the reference dec_loop40 path identically.
                    const int64_t page_end = (chunk_c0 / PAGE + 1) * PAGE;
                    const int64_t safe_rem = std::min(r_end - r, page_end - 1 - chunk_c0);
                    if (safe_rem < 2) {
                        break;
                    }
                    const int n = (int) std::min<int64_t>(ver4_rows, safe_rem);
                    int src_rows[4];
                    int dst_rows[4];
                    int pub_n = 0;
                    for (int i = 0; i < n; ++i) {
                        if (graph_to_out[(size_t) (r + i)] >= 0) {
                            src_rows[pub_n] = i;
                            dst_rows[pub_n] = graph_to_out[(size_t) (r + i)];
                            ++pub_n;
                        }
                    }
                    const int32_t * vp4 = mrope ? p4 + (size_t) r * 4 : nullptr;
                    run_verify4_loop40(chunk_c0, (int) r, n, lin.data() + r, vp4, mrope,
                                       /*run_head*/ pub_n > 0, /*set_pending*/ false);
                    if (active_h_nextn) {
                        export_h_nextn_rows(ver4_res[1], 0, r, n);
                    }
                    if (pub_n > 0) {
                        publish_many(ver4_logits, src_rows, dst_rows, pub_n, logits, chunk_c0);
                    }
                    commit_ver4_row(chunk_c0 + n, n - 1, /*from_slot_snapshot=*/false);
                    cell = chunk_c0 + n;
                    r += n;
                }
            }
            for (; r < r_end; ++r) {
                decode_row(r);
            }
            if (decode_tail) {
                prof_tail_decode_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tail_t0).count();
            }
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
            fill_dynamic(true, 0, PREFILL_ROWS, lin.data(), mrope ? p4 : nullptr, mrope, true);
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
        flush_df2_gdn_deltas();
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
    return GGML_STATUS_SUCCESS;
}

}  // namespace

std::shared_ptr<model> make_qwen4exp(const manifest & m) {
    return std::make_shared<qwen4exp>(m);
}

bool qwen4exp_stub_ok(const void * anchor_data) {
    static const bool enabled = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_STUB");
        return !e || !*e || std::atoi(e) != 0;
    }();
    return enabled && anchor_data != nullptr &&
           g_qwen4exp_bound_anchor.load(std::memory_order_acquire) == anchor_data;
}

}  // namespace axera

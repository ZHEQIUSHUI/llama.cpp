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
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace axera {
namespace {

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
    "ple_tmp", "gdn_state_sel", "gdn_conv_sel", "cand_ids", "cand_logits", "partial_scores",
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

static uint64_t read_cmm_remain_bytes() {
    std::ifstream f("/proc/ax_proc/mem_cmm_info");
    if (!f) {
        return 0;
    }
    std::string line;
    while (std::getline(f, line)) {
        const size_t pos = line.find("remain=");
        if (pos == std::string::npos) {
            continue;
        }
        const char * s = line.c_str() + pos + 7;
        char * end = nullptr;
        unsigned long long val = std::strtoull(s, &end, 10);
        if (end && end != s) {
            if (end[0] == 'K' && end[1] == 'B') {
                return (uint64_t) val * 1024ULL;
            }
            if (end[0] == 'M' && end[1] == 'B') {
                return (uint64_t) val * 1024ULL * 1024ULL;
            }
            return (uint64_t) val;
        }
    }
    return 0;
}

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

// Pause after each prefill kernel launch, in microseconds.  A package sets it with
// "post_launch_delay_us" in its manifest model_config; GGML_AXERA_Q38FN_POST_DELAY_US overrides.
// Flash-Next ships 1000: without the pause a 60k-token prompt sporadically (about 1 run in 4)
// ends in NaN state; the root cause is still open.
static int g_post_launch_delay_us = 0;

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
    if (geti("post_launch_delay_us") > 0) g_post_launch_delay_us = geti("post_launch_delay_us");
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
    explicit qwen4exp(const manifest & m) : man(m) {}
    ggml_status compute(ggml_cgraph * g) override;
    size_t state_size(uint32_t flags) const override;
    size_t state_write(void * dst, size_t size, uint32_t flags) override;
    size_t state_read(const void * src, size_t size, uint32_t flags) override;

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
    std::string dec_loop_role() const {
        if (man.has("dec_loop48")) return "dec_loop48";
        if (man.has("dec_loop40")) return "dec_loop40";
        return {};
    }
    bool has_dec_loop() const { return !dec_loop_role().empty(); }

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
    void run_layered_verify(int64_t c0, int src_row);
    void verify_rewind(int64_t c0);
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
        } else if (layered_io_names.count(d.name)) {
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
    const bool parallel_load = [] {
        const char * e = std::getenv("GGML_AXERA_Q4E_PARALLEL_LOAD");
        return !e || !*e ? true : std::atoi(e) != 0;
    }();
    constexpr size_t CHUNK = 32u << 20;
    std::atomic<size_t> done{0};
    std::atomic<size_t> next_log{1u << 30};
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
        axera_cmm     c        = axera_cmm_alloc_raw(n);
        const int64_t n_chunks = (int64_t) ((n + CHUNK - 1) / CHUNK);
        auto load_chunk = [&](int64_t ci) {
            const size_t p = (size_t) ci * CHUNK;
            const size_t k = std::min(n - p, CHUNK);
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
            posix_fadvise(bf.fd, (off_t) (off + p), (off_t) k, POSIX_FADV_DONTNEED);
            const size_t cur = done.fetch_add(k, std::memory_order_relaxed) + k;
            size_t thresh = next_log.load(std::memory_order_relaxed);
            bool log_now = false;
            while (cur >= thresh) {
                if (next_log.compare_exchange_weak(thresh, thresh + (1u << 30), std::memory_order_relaxed)) {
                    log_now = true;
                    break;
                }
            }
            if (log_now) {
                GGML_LOG_INFO("axera qwen4exp: banks %.2f / %.2f GiB, %.1f s\n", cur / 1073741824.0,
                              total / 1073741824.0, (ggml_time_us() - t0) / 1e6);
            }
        };
        if (parallel_load && n_chunks > 1) {
            axera_host_pool().run(n_chunks, load_chunk);
        } else {
            for (int64_t ci = 0; ci < n_chunks; ++ci) {
                load_chunk(ci);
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
    const bool dec_loop_only = layered_dec && has_dec_loop() &&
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
    if (has_dec_loop()) {
        bind_assets(man.get(dec_loop_role()), false, seen);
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
    {
        const uint64_t cmm_remain = read_cmm_remain_bytes();
        if (cmm_remain > 0) {
            uint64_t need = 0;
            uint64_t kv_bytes = 0;
            for (const auto & [n, bytes] : state_pre_b) {
                need += bytes;
                if (n == "qsa_cache" || n == "qsa_index_cache" || n == "qsa_raw_tail") {
                    kv_bytes += bytes;
                }
            }
            for (const auto & [n, bytes] : dyn_pre_b) need += bytes;
            for (const auto & [n, bytes] : dyn_dec_b) need += bytes;
            need += out_pre_b + out_dec_b;
            const uint64_t safety_margin = 256ULL * 1024ULL * 1024ULL;
            GGML_LOG_INFO("axera qwen4exp: CMM budget check: need %.2f MiB (KV %.2f MiB) + 256 MiB margin, remain %.2f MiB\n",
                          need / 1048576.0, kv_bytes / 1048576.0, cmm_remain / 1048576.0);
            if (need + safety_margin > cmm_remain) {
                const uint64_t fixed_need = (need - kv_bytes) + safety_margin;
                int64_t max_ctx = 0;
                if (qsa_paged_layout && pages_dec > 0 && kv_bytes > 0 && cmm_remain > fixed_need) {
                    const uint64_t bytes_per_page = kv_bytes / (uint64_t) pages_dec;
                    if (bytes_per_page > 0) {
                        const uint64_t max_p = std::min<uint64_t>((cmm_remain - fixed_need) / bytes_per_page,
                                                                  (uint64_t) qsa_max_pages);
                        max_ctx = (int64_t) max_p * PAGE;
                    }
                }
                GGML_ABORT("axera qwen4exp: -c %lld exceeds available CMM (need %.2f MiB + 256 MiB margin, remain %.2f MiB; max supported -c ~ %lld)\n",
                           (long long) context, need / 1048576.0, cmm_remain / 1048576.0, (long long) max_ctx);
            }
        }
    }
    for (const auto & [n, bytes] : state_pre_b) {
        state_pre[n] = axera_cmm_alloc(bytes);
        if (n == "qsa_cache" || n == "qsa_index_cache" || n == "qsa_raw_tail") {
            GGML_LOG_INFO("axera qwen4exp: state_pre %s phy=0x%llx size=%zu (%.2f MiB)\n",
                          n.c_str(), (unsigned long long) state_pre[n]->phy,
                          state_pre[n]->size, state_pre[n]->size / 1048576.0);
        }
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
    for (const auto & [n, bytes] : state_dec_b) {
        state_dec[n] = share_state ? axera_cmm_view(state_pre.at(n).get(), 0, bytes)
                                   : axera_cmm_alloc(bytes);
    }
    state_shared = share_state;
    {
        const char * sc = std::getenv("GGML_AXERA_Q4E_DEC_SELFCHECK");
        dec_selfcheck = sc && *sc && std::atoi(sc) != 0 && has_dec_loop();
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
            init_layered_loop40(layered_dec_plan, layered_dec_rt, man.get(dec_loop_role()), man.get("dec_head"));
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
    ver_c0 = -1;
    ver_rows = 0;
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

size_t qwen4exp::state_write(void * dst, size_t size, uint32_t flags) {
    (void) flags;
    const size_t total = state_size(0);
    if (!total || !dst || size < total) {
        return 0;
    }
    if (cell < 0 || cell > context) {
        return 0;
    }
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
    ver_c0 = -1;
    ver_rows = 0;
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
    ple_cache_enabled = ple_keep_pages && mode != "off" &&
        ple_data == (const uint8_t *) ple_table->data;
    if (!ple_cache_enabled) {
        ple_cache_populate = false;
        GGML_LOG_INFO("axera qwen4exp: PLE page cache off willneed=%d\n",
                      (int) ple_cache_willneed);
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
                  "evict_fadvise=%d prefetch=%d MiB\n",
                  mode.c_str(), cap_mib > 0 ? (std::to_string(cap_mib) + " MiB").c_str() : "unlimited",
                  (int) ple_cache_populate, (int) ple_cache_willneed,
                  (int) ple_cache_evict_fadvise, prefetch_mib);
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
    GGML_LOG_INFO("axera qwen4exp: layered decode (%s): residual %.3f MiB, logits %.3f MiB\n",
                  dec_loop_role().c_str(),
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

    {
        // The pause between launches (see g_post_launch_delay_us), plus two diagnostic
        // switches: invalidate the kernel output, and restrict both to one kernel role.
        static const int post_delay_us = [] {
            const char * e = std::getenv("GGML_AXERA_Q38FN_POST_DELAY_US");
            return (e && *e) ? std::atoi(e) : g_post_launch_delay_us;
        }();
        static const int post_inval = [] {
            const char * e = std::getenv("GGML_AXERA_Q38FN_POST_INVAL");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const std::string post_role = [] {
            const char * e = std::getenv("GGML_AXERA_Q38FN_POST_ROLE");
            return std::string(e ? e : "");
        }();
        const bool post_match = post_role.empty() || prof.find(post_role) != std::string::npos;
        if (post_match && post_inval > 0 && !out.empty()) {
            invalidate_range(*out_bufs[0], out[0].pVirAddr, (size_t) *(const uint64_t *) &out[0].nSize);
        }
        if (post_match && post_delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(post_delay_us));
        }
    }

    {
        static const int inf_min_kv = [] {
            const char * e = std::getenv("GGML_AXERA_Q38FN_CHECK_INF_MIN_KV");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        static int inf_hits = 0;
        static const int inf_fast = [] {
            const char * e = std::getenv("GGML_AXERA_Q38FN_CHECK_INF_FAST");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        if (inf_min_kv >= 0 && inf_hits < 20 && !out.empty()) {
            int32_t cur_kv = -1;
            const auto & qdyn = (!v.moe && v.page >= 0 && (size_t) v.page < dyn_pre_pages.size())
                ? dyn_pre_pages[(size_t) v.page]
                : (!dyn_pre_pages.empty() ? dyn_pre_pages[0] : dyn_pre);
            auto kit = qdyn.find("kv_length");
            if (kit != qdyn.end() && kit->second->size >= sizeof(int32_t)) {
                memcpy(&cur_kv, kit->second->vir, sizeof(cur_kv));
            }
            if (cur_kv >= inf_min_kv) {
                const uint64_t bytes = *(const uint64_t *) &out[0].nSize;
                const size_t row_stride = (role == "head") ? (size_t) vocab : (size_t) branches * (size_t) hidden;
                const size_t row_bytes = row_stride * sizeof(float);
                const size_t total_rows = row_bytes ? (size_t) (bytes / row_bytes) : 0;
                size_t nan_n = 0, inf_n = 0, bad_row = total_rows, bad_col = row_stride;
                float max_a = 0.0f;
                auto check_row = [&](size_t r) {
                    if (r >= total_rows) return;
                    uint8_t * rp = (uint8_t *) out[0].pVirAddr + r * row_bytes;
                    invalidate_range(*out_bufs[0], rp, row_bytes);
                    const float * fp = (const float *) rp;
                    for (size_t c = 0; c < row_stride; ++c) {
                        const float x = fp[c];
                        if (std::isnan(x)) {
                            if (bad_row == total_rows) { bad_row = r; bad_col = c; }
                            ++nan_n;
                        } else if (std::isinf(x)) {
                            if (bad_row == total_rows) { bad_row = r; bad_col = c; }
                            ++inf_n;
                        } else {
                            const float a = std::fabs(x);
                            if (a > max_a) max_a = a;
                        }
                    }
                };
                if (inf_fast) {
                    if (role == "head") {
                        check_row(total_rows > 0 ? total_rows - 1 : 0);
                    } else {
                        const size_t page_r = (size_t) p.page_rows;
                        const size_t n_pg = std::max<size_t>(1, total_rows / page_r);
                        const size_t offsets[5] = { 0, 64, 128, 192, page_r - 1 };
                        for (size_t pg = 0; pg < n_pg; ++pg) {
                            for (size_t off : offsets) {
                                check_row(pg * page_r + off);
                            }
                        }
                    }
                } else {
                    invalidate_range(*out_bufs[0], out[0].pVirAddr, (size_t) bytes);
                    const float * fp = (const float *) out[0].pVirAddr;
                    const size_t n = (size_t) bytes / sizeof(float);
                    for (size_t i = 0; i < n; ++i) {
                        const float x = fp[i];
                        if (std::isnan(x)) {
                            if (bad_row == total_rows) { bad_row = i / row_stride; bad_col = i % row_stride; }
                            ++nan_n;
                        } else if (std::isinf(x)) {
                            if (bad_row == total_rows) { bad_row = i / row_stride; bad_col = i % row_stride; }
                            ++inf_n;
                        } else {
                            const float a = std::fabs(x);
                            if (a > max_a) max_a = a;
                        }
                    }
                }
                if (nan_n > 0 || inf_n > 0) {
                    ++inf_hits;
                    GGML_LOG_INFO("INF_HIT role=%s layer=%d page=%d kv=%d nan=%zu inf=%zu first_row=%zu first_col=%zu max_abs=%.6g\n",
                                  role.c_str(), v.layer, v.page, cur_kv, nan_n, inf_n,
                                  bad_row, bad_col, max_a);
                }
            }
        }
    }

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
            const bool selfcheck_possible = layered_dec && !has_dec_loop();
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

    if (has_dec_loop()) {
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
    if (c0 < 0 || c0 >= context) {
        GGML_ABORT("axera qwen4exp: decode cell %lld outside -c %lld\n",
                   (long long) c0, (long long) context);
    }
    const std::string loop_role = dec_loop_role();
    const kernel * loop_ptr = &man.get(loop_role);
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
    const std::string timer_name = "qwen4exp " + loop_role;
    axera_timer timer(timer_name.c_str());
    loop.run(in, out, timer_name.c_str());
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

void qwen4exp::verify_rewind(int64_t c0) {
    if (!ver_pending) {
        return;
    }
    const int accept = (int) (c0 - ver_c0 - 1);
    if (accept < 0 || accept >= ver_rows) {
        GGML_ABORT("axera qwen4exp: verify rewind to cell %lld from round %lld+%d is outside [1,%d]\n",
                   (long long) c0, (long long) ver_c0, ver_rows, ver_rows);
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
    GGML_LOG_DEBUG("axera qwen4exp: verify rewind round %lld+%d -> cell %lld (accept %d)\n",
                   (long long) ver_c0, ver_rows, (long long) c0, accept);
}

void qwen4exp::gather_token_rows(const int32_t * tokens, int T) {
    axera_timer timer("qwen4exp host_gather_token_rows");
    xb.resize((size_t) T * branches * hidden);
    axera_host_pool().run(T, [&](int64_t r) {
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
    });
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

void qwen4exp::gather_ngram(const int32_t * tokens, int T, int64_t c0) {
    axera_timer timer("qwen4exp host_gather_ngram");
    const int heads = (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    pleb.resize((size_t) T * heads * index_row);
    if ((int64_t) tok_hist.size() != c0) {
        GGML_ABORT("axera qwen4exp: token history %zu, batch starts at %lld + %d\n", tok_hist.size(), (long long) c0, T);
    }
    auto tok_at = [&](int64_t idx) -> int64_t {
        return idx < c0 ? (int64_t) tok_hist[(size_t) idx] : (int64_t) tokens[(size_t) (idx - c0)];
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
    axera_timer hash_timer("qwen4exp host_ngram_hash");
    qwen4exp_ngram::phase_probe hash_probe;
    hash_probe.start();
    axera_host_pool().run(T, [&](int64_t i) {
        thread_local std::vector<int64_t> ctx;
        thread_local std::vector<int64_t> rows;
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
            rows_all[(size_t) i * heads + h] = row;
        }
    });
    hash_timer.stop();
    const double hash_ms = hash_probe.ms();
    const long   hash_flt = hash_probe.faults();
    axera_timer page_timer("qwen4exp host_ngram_pages");
    qwen4exp_ngram::phase_probe page_probe;
    page_probe.start();
    std::vector<uint32_t> cold_pages;
    size_t io_page_count = 0;
    track_ple_pages(rows_all, T, heads, cold_pages);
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
        axera_host_pool().run((int64_t) runs.size(), [&](int64_t i) {
            const qwen4exp_ple_pages::range & r = runs[(size_t) i];
            (void) madvise((void *) (ple_cache_base + r.off), r.bytes, MADV_WILLNEED);
        });
    }
    page_timer.stop();
    const double page_ms = page_probe.ms();
    const long   page_flt = page_probe.faults();
    axera_timer convert_timer("qwen4exp host_ngram_convert");
    qwen4exp_ngram::phase_probe convert_probe;
    convert_probe.start();
    if (T < axera_host_pool_threads()) {
        const int64_t total_rows = (int64_t) T * heads;
        axera_host_pool().run(total_rows, [&](int64_t k) {
            const int64_t row = rows_all[(size_t) k];
            q8_row(ple_data + (size_t) row * ple_row_bytes, index_row,
                   pleb.data() + (size_t) k * index_row);
        });
    } else {
        axera_host_pool().run(T, [&](int64_t i) {
            ggml_bf16_t * dst = pleb.data() + (size_t) i * heads * index_row;
            const int64_t * rows = rows_all.data() + (size_t) i * heads;
            for (int h = 0; h < heads; ++h) {
                if (prefetch && h + PREFETCH_ROWS < heads) {
                    const uint8_t * src = ple_data + (size_t) rows[h + PREFETCH_ROWS] * ple_row_bytes;
                    __builtin_prefetch(src, 0, 1);
                    __builtin_prefetch(src + 64, 0, 1);
                    __builtin_prefetch(src + 128, 0, 1);
                }
                q8_row(ple_data + (size_t) rows[h] * ple_row_bytes, index_row,
                       dst + (size_t) h * index_row);
            }
        });
    }
    convert_timer.stop();
    const double convert_ms = convert_probe.ms();
    const long   convert_flt = convert_probe.faults();
    axera_timer evict_timer("qwen4exp host_ngram_evict");
    qwen4exp_ngram::phase_probe evict_probe;
    evict_probe.start();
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
    const double evict_ms = evict_probe.ms();
    const long   evict_flt = evict_probe.faults();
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
    const int64_t base = (!is_pre && (layered_dec || layered_ver))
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
        const size_t valid_n = (size_t) n_valid * branches * hidden * sizeof(ggml_bf16_t);
        memcpy(dc.at("x")->vir, xb.data() + (size_t) src_row * branches * hidden, valid_n);
        if (valid_n < xb_n) {
            std::memset((uint8_t *) dc.at("x")->vir + valid_n, 0, xb_n - valid_n);
        }
        flush_range(dc.at("x"), dc.at("x")->vir, xb_n);
    }
    if (used("ple_embd") && require("ple_embd", pb_n)) {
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
    const int32_t cbb    = (!is_pre && (layered_dec || layered_ver))
        ? std::max<int32_t>(scalars.cos_block_base - 1, 0) : scalars.cos_block_base;
    const int32_t valid_tokens = (int32_t) n_valid;
    if (prefix < 0 || kvlen <= prefix || (int64_t) kvlen > context ||
        prefix + valid_tokens != kvlen) {
        GGML_ABORT("axera qwen4exp: dynamic prefix/kv %d/%d valid %d outside -c %lld\n",
                   prefix, kvlen, valid_tokens, (long long) context);
    }
    if (scalars.cache_location[0] < 0 || scalars.cache_location[0] >= pages_dec ||
        scalars.cache_location[1] < 0 ||
        scalars.cache_location[1] + valid_tokens > PAGE) {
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
    if (is_pre && used("valid_tokens")) {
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
    if (is_pre) {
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
    invalidate_range(out, (void *) s, (size_t) vocab * sizeof(float));
    float * d = (float *) ((char *) logits->data + (size_t) graph_row * logits->nb[1]);
    memcpy(d, s, (size_t) vocab * sizeof(float));
    logits_probe(cell, s, vocab);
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
    axera_timer timer("qwen4exp host_publish");
    const size_t row_b = (size_t) vocab * sizeof(float);
    const uint8_t * base = (const uint8_t *) out->vir;

    bool src_contig = true;
    for (int i = 1; i < n; ++i) {
        if (src_rows[i] != src_rows[0] + i) {
            src_contig = false;
            break;
        }
    }
    if (src_contig) {
        invalidate_range(out, (void *) (base + (size_t) src_rows[0] * row_b), (size_t) n * row_b);
    } else {
        for (int i = 0; i < n; ++i) {
            invalidate_range(out, (void *) (base + (size_t) src_rows[i] * row_b), row_b);
        }
    }

    bool dst_contig = logits->nb[1] == (int64_t) row_b;
    for (int i = 1; i < n && dst_contig; ++i) {
        if (graph_rows[i] != graph_rows[0] + i) {
            dst_contig = false;
        }
    }
    if (src_contig && dst_contig) {
        memcpy((char *) logits->data + (size_t) graph_rows[0] * logits->nb[1],
               base + (size_t) src_rows[0] * row_b, (size_t) n * row_b);
    } else {
        for (int i = 0; i < n; ++i) {
            memcpy((char *) logits->data + (size_t) graph_rows[i] * logits->nb[1],
                   base + (size_t) src_rows[i] * row_b, row_b);
        }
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

ggml_status qwen4exp::compute(ggml_cgraph * g) {
    const auto & t = names.of(g);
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
    if (mr && (image_rows || nonuniform || (pos[0] > 0 && cell != pos[0]))) {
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
    llm_out_rows(g, names, n_out, T, out_rows);
    std::vector<int> graph_to_out((size_t) T, -1);
    for (int r = 0; r < n_out; ++r) {
        if (out_rows[r] < 0 || out_rows[r] >= T) {
            GGML_ABORT("axera qwen4exp: output row %d outside the %d-row batch\n", out_rows[r], T);
        }
        graph_to_out[out_rows[r]] = r;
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

    if (layered) {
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

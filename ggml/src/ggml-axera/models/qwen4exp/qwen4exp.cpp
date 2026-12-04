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
#include "qwen4exp_layers.h"
#include "qwen4exp_state.h"

#include "ggml-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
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
#include <unistd.h>
#include <vector>

namespace axera {
namespace {

constexpr int PAGE = 256;
constexpr int PREFILL_ROWS = 256;
constexpr size_t FLUSH_CHUNK = 512u << 20;

const std::set<std::string> state_names = {
    "qsa_cache", "qsa_raw", "qsa_pooled", "gdn_state", "gdn_conv", "ple_state",
};

const std::set<std::string> dynamic_names = {
    "x", "ple_embd", "positions", "prefix", "kv_length", "query_count", "cache_location", "pages",
    "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base", "valid_tokens",
    "layer_index", "gdn_index", "qsa_index", "state_active",
};

// Layered kernels receive these activations as IO slots rather than banks.
const std::set<std::string> layered_io_names = {
    "res_in", "res_mid", "mixed_attn", "injection_attn", "mixed_ffn", "injection_ffn", "moe_out", "moe_scratch", "mixed",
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
    enum class state_side {
        none,
        prefill,
        decode,
    };

  public:
    explicit qwen4exp(const manifest & m) : man(m) {}
    ggml_status compute(ggml_cgraph * g) override;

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
    // A layer-first group reuses the same gathered token rows, scalars and
    // RoPE tables for every layer.  Fill each page's static dynamic inputs once
    // before the layer loop instead of once per mixer call.
    std::vector<bool> prefill_page_ready;
    bool                 ple_pages_queued = false;
    uint64_t             sequence_id = 0;
    bool                 sequence_decode_dumped = false;
    state_side           state_owner = state_side::none;
    bool                 dump_first_group = true;
    bool                 dump_group = false;
    int                  dump_pages = 0;

    void init(const std::map<std::string, ggml_tensor *> & t);
    void bind_assets(const kernel & k, bool is_pre, std::set<std::string> & seen, bool verify = false);
    void init_layered(const qwen4exp_layers::plan & p, layered_runtime & rt, const kernel & gdn, const kernel & qsa,
                      const kernel & ple, const kernel & head);
    void init_layered_group(const qwen4exp_layers::plan & p, layered_runtime & rt);
    void run_layered_group_step(const qwen4exp_layers::plan & p, layered_runtime & rt,
                                const qwen4exp_layers::group_visit & v, int pages);
    void load_weights();
    void reset_state();
    void copy_prefill_to_decode(bool invalidate_prefill);
    void copy_decode_to_prefill(bool invalidate_decode);
    void gather_ngram(const int32_t * tokens, int T, int64_t c0);
    void gather_token_rows(const int32_t * tokens, int T);
    void fill_rope(int64_t p, int n, int pooled, bool is_pre, bool verify = false);
    void fill_dynamic(bool is_pre, int64_t c0, int T, const int32_t * positions,
                      bool prefill_call, int64_t src_row = 0, const kernel * only = nullptr,
                      bool verify = false);
    void run(const kernel & k, bool is_pre);
    void run_layered_call(const qwen4exp_layers::plan & p, layered_runtime & rt, bool decode,
                          const qwen4exp_layers::call & c, int res_in, int res_out,
                          const std::string & page_tag);
    void run_layered_prefill(int64_t c0, int T, int64_t src_row, const int32_t * positions,
                             const int32_t * out_rows, ggml_tensor * logits);
    void run_layered_decode(int64_t c0, int src_row);
    void run_layered_verify(int64_t c0, int src_row);
    void verify_rewind(int64_t c0);
    void dump_sequence_decode_state(int64_t c0);
    void publish(const axera_cmm & out, int out_row, ggml_tensor * logits, int graph_row, int64_t cell);
    // Publish a page of requested logits rows.  The source rows are page-relative
    // and the graph rows are the llama output rows.  Only the requested rows are
    // invalidated and copied; a full 256-row page is ~242 MiB and generation
    // usually asks for one row.
    void publish_many(const axera_cmm & out, const int * src_rows, const int * graph_rows, int n,
                      ggml_tensor * logits, int64_t cell_base);
};

void qwen4exp::bind_assets(const kernel & k, bool is_pre, std::set<std::string> & seen, bool verify) {
    auto bind_size = [&](std::map<std::string, size_t> & sizes, const io_desc & d) {
        auto [it, inserted] = sizes.emplace(d.name, d.bytes);
        if (!inserted && it->second != d.bytes) {
            GGML_ABORT("axera qwen4exp: %s is %zu bytes in kernel %s, already %zu bytes\n",
                       d.name.c_str(), d.bytes, k.desc->role.c_str(), it->second);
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
    context = man.context;
    if (context <= 0 || context % PAGE) {
        GGML_ABORT("axera qwen4exp: context %lld is not a multiple of %d\n", (long long) context, PAGE);
    }
    pages_dec = (int) (context / PAGE);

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
    if (layered) {
        if (layered_plan.layer_first) {
            bind_assets(man.get("pre_gdn"), true, seen);
            bind_assets(man.get("pre_qsa"), true, seen);
            for (const qwen4exp_layers::moe_tier & t : layered_plan.moe_tiers) {
                bind_assets(man.get(t.role), true, seen);
            }
        }
        bind_assets(man.get("layer_gdn"), true, seen);
        bind_assets(man.get("layer_qsa"), true, seen);
        bind_assets(man.get("ple"), true, seen);
        bind_assets(man.get("head"), true, seen);
    }
    if (layered_dec) {
        bind_assets(man.get("dec_gdn"), false, seen);
        bind_assets(man.get("dec_qsa"), false, seen);
        bind_assets(man.get("dec_ple"), false, seen);
        bind_assets(man.get("dec_head"), false, seen);
    }
    if (layered_ver) {
        bind_assets(man.get("ver_gdn"), false, seen, true);
        bind_assets(man.get("ver_qsa"), false, seen, true);
        bind_assets(man.get("ver_ple"), false, seen, true);
        bind_assets(man.get("ver_head"), false, seen, true);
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

    rope_map.open_read(asset_path(man, "rope.bin"));
    const size_t rope_need = (size_t) context * rotary * sizeof(float) * 2;
    if (rope_map.n < rope_need) {
        GGML_ABORT("axera qwen4exp: rope.bin is %zu bytes, context needs %zu\n", rope_map.n, rope_need);
    }
    rope_cos = (const float *) rope_map.p;
    rope_sin = rope_cos + (size_t) context * rotary;

    if (tok_table->type != GGML_TYPE_Q8_0 || tok_table->ne[0] != hidden) {
        GGML_ABORT("axera qwen4exp: token_embd is %s [%lld], expected Q8_0 [%d]\n", ggml_type_name(tok_table->type),
                   (long long) tok_table->ne[0], hidden);
    }
    if (ple_table->type != GGML_TYPE_Q8_0 || ple_table->ne[0] != index_row) {
        GGML_ABORT("axera qwen4exp: per_layer_token_embd is %s [%lld], expected Q8_0 [%d]\n",
                   ggml_type_name(ple_table->type), (long long) ple_table->ne[0], index_row);
    }
    tok_row_bytes = (int64_t) ggml_row_size(tok_table->type, hidden);
    ple_row_bytes = (int64_t) ggml_row_size(ple_table->type, index_row);

    load_weights();
    for (const auto & [n, bytes] : state_pre_b) state_pre[n] = axera_cmm_alloc(bytes);
    for (const auto & [n, bytes] : state_dec_b) state_dec[n] = axera_cmm_alloc(bytes);
    for (const auto & [n, bytes] : dyn_pre_b) dyn_pre[n] = axera_cmm_alloc_raw(bytes);
    for (const auto & [n, bytes] : dyn_dec_b) dyn_dec[n] = axera_cmm_alloc_raw(bytes);
    for (const auto & [n, bytes] : dyn_ver_b) dyn_ver[n] = axera_cmm_alloc_raw(bytes);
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
        init_layered(layered_dec_plan, layered_dec_rt, man.get("dec_gdn"), man.get("dec_qsa"), man.get("dec_ple"),
                     man.get("dec_head"));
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

    // pages are constant for the life of a kernel image
    auto fill_pages = [](const axera_cmm & c, int n) {
        int32_t * p = (int32_t *) c->vir;
        for (int i = 0; i < n; ++i) p[i] = i;
        flush_range(c, c->vir, (size_t) n * sizeof(int32_t));
    };
    if (dyn_pre.count("pages")) {
        fill_pages(dyn_pre.at("pages"), (int) (dyn_pre_b.at("pages") / sizeof(int32_t)));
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
    auto reset_one = [](const axera_cmm & c, size_t bytes) {
        const qwen4exp_state::range_ops ops = {
            [&c](void * p, size_t n) { invalidate_range(c, p, n); },
            [&c](void * p, size_t n) { flush_range(c, p, n); },
        };
        qwen4exp_state::reset(c->vir, bytes, ops);
    };
    for (auto & [n, c] : state_dec) reset_one(c, state_dec_b[n]);
    for (auto & [n, c] : state_pre) reset_one(c, state_pre_b[n]);
    tok_hist.clear();
    cell = 0;
    state_owner = state_side::none;
    ver_pending = false;
    ver_c0 = -1;
    ver_rows = 0;
    dump_group = false;
    dump_pages = 0;
}

void qwen4exp::copy_prefill_to_decode(bool invalidate_prefill) {
    axera_timer timer("qwen4exp host_state_pre_to_dec");
    for (const auto & [n, c] : state_pre) {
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
    for (const auto & [n, c] : state_dec) {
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

void qwen4exp::run_layered_group_step(const qwen4exp_layers::plan & p, layered_runtime & rt,
                                      const qwen4exp_layers::group_visit & v, int pages) {
    std::string role;
    if (v.moe) {
        role = qwen4exp_layers::moe_role_for(p, pages);
    } else {
        switch (v.step->kernel) {
            case qwen4exp_layers::kind::gdn: role = "pre_gdn"; break;
            case qwen4exp_layers::kind::qsa: role = "pre_qsa"; break;
            case qwen4exp_layers::kind::ple: role = "ple"; break;
            case qwen4exp_layers::kind::head: role = "head"; break;
        }
    }
    const kernel & k = man.get(role);
    const std::string prof = "qwen4exp " + role + (v.moe ? " g" : " p") + std::to_string(v.moe ? pages : v.page);
    const std::string bind_what = prof + " host_bind";
    axera_timer bind_timer(bind_what.c_str());
    auto & states = state_pre;
    auto & dyn    = dyn_pre;
    const size_t page_res = (size_t) p.page_rows * branches * hidden * sizeof(float);
    const size_t page_ffn = (size_t) p.page_rows * hidden * sizeof(ggml_bf16_t);
    const size_t page_inj = (size_t) p.page_rows * branches * sizeof(ggml_bf16_t);
    const size_t poff = v.moe ? 0 : (size_t) v.page * page_res;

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
            in.push_back(checked(rt.scratch.at("res_mid"), "res_mid", rt.scratch_b.at("res_mid"), 0,
                                 d.bytes, role.c_str(), d.name.c_str()));
        } else if (d.name == "mixed_ffn") {
            const size_t off = v.moe ? 0 : (size_t) v.page * page_ffn;
            in.push_back(checked(rt.scratch.at("mixed_ffn"), "mixed_ffn", rt.scratch_b.at("mixed_ffn"),
                                 off, d.bytes, role.c_str(), d.name.c_str()));
        } else if (d.name == "injection_ffn") {
            const size_t off = v.moe ? 0 : (size_t) v.page * page_inj;
            in.push_back(checked(rt.scratch.at("injection_ffn"), "injection_ffn",
                                 rt.scratch_b.at("injection_ffn"), off, d.bytes,
                                 role.c_str(), d.name.c_str()));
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

    if (!v.moe && (v.step->kernel == qwen4exp_layers::kind::gdn ||
                   v.step->kernel == qwen4exp_layers::kind::qsa)) {
        // pre_gdn/pre_qsa expose the four HC auxiliaries as in/out graph
        // inputs.  Their values are fully rewritten by the kernel, but the
        // AX8860 scheduler only guarantees deterministic results when the
        // accumulator inputs are zero before each launch (R21-G).  Zero only
        // this page's FFN slices; earlier pages in a layer-first group are
        // still pending in the shared MoE batch buffer.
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

    axera_timer timer(prof.c_str());
    k.run(in, out, prof.c_str());
    timer.stop();
    const std::string post_what = prof + " host_post";
    axera_timer post_timer(post_what.c_str());
    // Layer-first activations stay on the NPU: res_out is the next layer's
    // res_in, and res_mid is the trailing MoE's input.  Logits are invalidated
    // by publish_many() for exactly the rows the caller requested, not for the
    // whole 242 MiB page.
    post_timer.stop();

    if (dump_group) {
        const char * dump_dir = std::getenv("GGML_AXERA_Q4E_DUMP");
        if (dump_dir) {
            char path[1024];
            if (v.moe) {
                for (int page = 0; page < dump_pages; ++page) {
                    std::snprintf(path, sizeof(path), "%s/res_out_layer%02d_page%02d.bin", dump_dir,
                                  v.layer, page);
                    dump_cmm_range(rt.res[v.res_out], (size_t) page * page_res, page_res, path);
                }
            } else if (v.step->kernel == qwen4exp_layers::kind::ple) {
                std::snprintf(path, sizeof(path), "%s/res_out_ple_page%02d.bin", dump_dir, v.page);
                dump_cmm_range(rt.res[v.res_out], poff, page_res, path);
            } else if (v.step->kernel == qwen4exp_layers::kind::head) {
                static const int rows = [] {
                    const char * e = std::getenv("GGML_AXERA_Q4E_DUMP_ROWS");
                    return e ? std::max(1, std::min(PAGE, std::atoi(e))) : 8;
                }();
                std::snprintf(path, sizeof(path), "%s/head_logits_page%02d.f32", dump_dir, v.page);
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
                std::snprintf(path, sizeof(path), "%s/mixer_res_in_layer%02d_page%02d.bin",
                              dump_dir, layer, v.page);
                dump_cmm_range(rt.res[v.res_in], poff, page_res, path);
                std::snprintf(path, sizeof(path), "%s/mixer_res_mid_layer%02d_page%02d.bin",
                              dump_dir, layer, v.page);
                dump_cmm_range(rt.scratch.at("res_mid"), poff, page_res, path);
                std::snprintf(path, sizeof(path), "%s/mixer_mixed_attn_layer%02d_page%02d.bin",
                              dump_dir, layer, v.page);
                dump_cmm_range(rt.scratch.at("mixed_attn"), 0, page_ffn, path);
                std::snprintf(path, sizeof(path), "%s/mixer_injection_attn_layer%02d_page%02d.bin",
                              dump_dir, layer, v.page);
                dump_cmm_range(rt.scratch.at("injection_attn"), 0, page_inj, path);
                std::snprintf(path, sizeof(path), "%s/mixer_mixed_ffn_layer%02d_page%02d.bin",
                              dump_dir, layer, v.page);
                dump_cmm_range(rt.scratch.at("mixed_ffn"), (size_t) v.page * page_ffn, page_ffn, path);
                std::snprintf(path, sizeof(path), "%s/mixer_injection_ffn_layer%02d_page%02d.bin",
                              dump_dir, layer, v.page);
                dump_cmm_range(rt.scratch.at("injection_ffn"), (size_t) v.page * page_inj, page_inj,
                               path);
            }
        }
    }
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
                                   const int32_t * out_rows, ggml_tensor * logits) {
    if (c0 % PAGE != 0) {
        GGML_ABORT("axera qwen4exp: layered prefill starts at cell %lld, not a page boundary\n", (long long) c0);
    }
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
        if (T % PREFILL_ROWS != 0) {
            GGML_ABORT("axera qwen4exp: layer-first prefill needs a multiple of %d rows, got %d\n",
                       PREFILL_ROWS, T);
        }
        const int total = T / PREFILL_ROWS;
        int done = 0;
        while (done < total) {
            const int remaining = total - done;
            int chunk = 0;
            for (const qwen4exp_layers::moe_tier & t : layered_plan.moe_tiers) {
                const int pages = t.rows / layered_plan.page_rows;
                if (pages <= remaining && pages > chunk) {
                    chunk = pages;
                }
            }
            if (chunk <= 0) {
                GGML_ABORT("axera qwen4exp: no MoE tier fits %d remaining pages\n", remaining);
            }
            const int64_t chunk_c0 = c0 + (int64_t) done * PREFILL_ROWS;
            const int64_t chunk_src = src_row + (int64_t) done * PREFILL_ROWS;
            const size_t rows = (size_t) chunk * PREFILL_ROWS;
            const int32_t * chunk_out = out_rows ? out_rows + (size_t) done * PREFILL_ROWS : nullptr;
            float * seed = (float *) layered_rt.res[0]->vir;
            const size_t n = rows * branches * hidden;
            GGML_ASSERT((size_t) chunk_src * branches * hidden + n <= xb.size());
            const ggml_bf16_t * src = xb.data() + (size_t) chunk_src * branches * hidden;
            axera_timer seed_timer("qwen4exp host_seed_residual");
            for (size_t i = 0; i < n; ++i) {
                seed[i] = ggml_bf16_to_fp32(src[i]);
            }
            flush_range(layered_rt.res[0], seed, n * sizeof(float));
            seed_timer.stop();

            if (dump_dir && *dump_dir && dump_first_group && done == 0) {
                dump_group = true;
                dump_pages = chunk;
            }

            const std::vector<qwen4exp_layers::group_visit> path =
                qwen4exp_layers::layer_first_path(layered_plan, chunk);
            prefill_page_ready.assign((size_t) chunk, false);
            const qwen4exp_layers::call * head_call = nullptr;
            int head_res_in = -1;
            for (const qwen4exp_layers::group_visit & v : path) {
                if (v.moe) {
                    set_i32("layer_index", v.layer);
                    run_layered_group_step(layered_plan, layered_rt, v, chunk);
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
                if (c.layer >= 0) {
                    set_i32("layer_index", c.layer);
                }
                if (c.kernel == qwen4exp_layers::kind::gdn) {
                    set_i32("gdn_index", c.index);
                } else if (c.kernel == qwen4exp_layers::kind::qsa) {
                    set_i32("qsa_index", c.index);
                }
                const int64_t page_c0 = chunk_c0 + (int64_t) v.page * PREFILL_ROWS;
                const int64_t page_src = chunk_src + (int64_t) v.page * PREFILL_ROWS;
                set_f32("state_active", qwen4exp_state::state_active(page_c0));
                if (!prefill_page_ready[(size_t) v.page]) {
                    axera_timer fill_timer("qwen4exp host_fill_dynamic page");
                    // Fill the union of the mixer/PLE dynamic inputs.  The
                    // page-static values are identical for GDN, QSA and PLE;
                    // layer/gdn/qsa_index are the only per-call dynamics and
                    // are written below.
                    fill_dynamic(true, page_c0, PREFILL_ROWS, positions + (page_c0 - c0), true, page_src);
                    prefill_page_ready[(size_t) v.page] = true;
                }
                run_layered_group_step(layered_plan, layered_rt, v, chunk);
            }

            // The manifest's head_pages value is a minimum schedule, not a
            // caller contract.  A perplexity run asks for logits from every
            // half-window row, including pages before the last one.  Run the
            // 256-row head on exactly the pages that contain requested rows
            // and publish each page before the shared logits buffer is reused.
            const std::vector<int> head_pages = qwen4exp_layers::logit_pages(
                layered_plan, chunk, chunk_out, (int) rows);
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
                    run_layered_group_step(layered_plan, layered_rt, hv, chunk);
                    if (chunk_out && logits) {
                        std::vector<int> src_rows;
                        std::vector<int> graph_rows;
                        src_rows.reserve(PREFILL_ROWS);
                        graph_rows.reserve(PREFILL_ROWS);
                        for (int r = 0; r < PREFILL_ROWS; ++r) {
                            const int row = page * PREFILL_ROWS + r;
                            if (chunk_out[row] >= 0) {
                                src_rows.push_back(r);
                                graph_rows.push_back(chunk_out[row]);
                            }
                        }
                        publish_many(layered_rt.logits, src_rows.data(), graph_rows.data(),
                                     (int) src_rows.size(), logits,
                                     chunk_c0 + (int64_t) page * PREFILL_ROWS);
                    }
                }
            }
            if (dump_group) {
                dump_group = false;
                dump_first_group = false;
            }
            done += chunk;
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
    for (size_t i = 0; i < n; ++i) {
        seed[i] = ggml_bf16_to_fp32(src[i]);
    }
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
    for (size_t i = 0; i < n; ++i) {
        seed[i] = ggml_bf16_to_fp32(src[i]);
    }
    flush_range(layered_dec_rt.res[0], seed, n * sizeof(float));
    seed_timer.stop();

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
    for (size_t i = 0; i < n; ++i) {
        seed[i] = ggml_bf16_to_fp32(src[i]);
    }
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
    cell = c0;
    ver_pending = false;
    GGML_LOG_DEBUG("axera qwen4exp: verify rewind round %lld+%d -> cell %lld (accept %d)\n",
                   (long long) ver_c0, ver_rows, (long long) c0, accept);
}

void qwen4exp::gather_token_rows(const int32_t * tokens, int T) {
    axera_timer timer("qwen4exp host_gather_token_rows");
    xb.resize((size_t) T * branches * hidden);
    std::vector<ggml_bf16_t> row(hidden);
    for (int r = 0; r < T; ++r) {
        const int64_t id = tokens[r];
        if (id < 0 || id >= tok_table->ne[1]) {
            GGML_ABORT("axera qwen4exp: token id %lld outside [0, %lld)\n", (long long) id,
                       (long long) tok_table->ne[1]);
        }
        q8_row((const uint8_t *) tok_table->data + (size_t) id * tok_row_bytes, hidden, row.data());
        for (int b = 0; b < branches; ++b) {
            memcpy(xb.data() + ((size_t) r * branches + b) * hidden, row.data(), hidden * sizeof(ggml_bf16_t));
        }
    }
}

void qwen4exp::gather_ngram(const int32_t * tokens, int T, int64_t c0) {
    axera_timer timer("qwen4exp host_gather_ngram");
    const int heads = (ngram.ngram_size - 1) * ngram.heads_per_ngram;
    pleb.resize((size_t) T * heads * index_row);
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
        ggml_bf16_t * dst = pleb.data() + (size_t) i * heads * index_row;
        for (int h = 0; h < heads; ++h) {
            const int64_t row = rows[h];
            if (row < 0 || row >= ple_table->ne[1]) {
                GGML_ABORT("axera qwen4exp: n-gram row %lld outside [0, %lld)\n", (long long) row,
                           (long long) ple_table->ne[1]);
            }
            q8_row((const uint8_t *) ple_table->data + (size_t) row * ple_row_bytes, index_row,
                   dst + (size_t) h * index_row);
        }
    }
    // The 50.7 GiB table stays a file mapping and is read row by row; ask for
    // its pages to be dropped once, after the first gather, not on every token.
    if (!ple_pages_queued) {
        axera_drop_file_pages(ple_table);
        ple_pages_queued = true;
    }
}

void qwen4exp::fill_rope(int64_t p, int n, int pooled, bool is_pre, bool verify) {
    axera_timer timer("qwen4exp host_fill_rope");
    auto & dc = verify ? dyn_ver : (is_pre ? dyn_pre : dyn_dec);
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
    for (int r = 0; r < n; ++r) {
        const int64_t a = p + r;
        if (a < 0 || a >= context) {
            GGML_ABORT("axera qwen4exp: position %lld outside the rope table (%lld)\n", (long long) a,
                       (long long) context);
        }
        put(dc.at("q_cos"), q_bf16, (size_t) r, rope_cos + (size_t) a * rotary);
        put(dc.at("q_sin"), q_bf16, (size_t) r, rope_sin + (size_t) a * rotary);
    }
    // dec_qsa (layered T=1 decode) rewrites the last completed pooled block: its window starts one block earlier.
    const int64_t base = (!is_pre && (layered_dec || layered_ver))
        ? std::max<int64_t>(p / index_compress - 1, 0) : p / index_compress;
    for (int r = 0; r < pooled; ++r) {
        int64_t a = index_compress * (base + r);
        a = std::min<int64_t>(a, context - 1);
        put(dc.at("index_cos"), i_bf16, (size_t) r, rope_cos + (size_t) a * rotary);
        put(dc.at("index_sin"), i_bf16, (size_t) r, rope_sin + (size_t) a * rotary);
    }
    for (const char * n2 : { "q_cos", "q_sin", "index_cos", "index_sin" }) {
        flush_range(dc.at(n2), dc.at(n2)->vir, db.at(n2));
    }
}

void qwen4exp::fill_dynamic(bool is_pre, int64_t c0, int T, const int32_t * positions, bool prefill_call,
                            int64_t src_row, const kernel * only, bool verify) {
    axera_timer timer("qwen4exp host_fill_dynamic");
    auto & dc = verify ? dyn_ver : (is_pre ? dyn_pre : dyn_dec);
    auto & db = verify ? dyn_ver_b : (is_pre ? dyn_pre_b : dyn_dec_b);
    auto used = [&](const char * name) { return !only || only->find_input(name) >= 0; };
    const size_t xb_n = (size_t) T * branches * hidden * sizeof(ggml_bf16_t);
    const size_t pb_n = (size_t) T * hidden * sizeof(ggml_bf16_t);
    GGML_ASSERT((size_t) src_row + (size_t) T <= xb.size() / (branches * hidden));
    GGML_ASSERT((size_t) src_row + (size_t) T <= pleb.size() / hidden);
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
        memcpy(dc.at("x")->vir, xb.data() + (size_t) src_row * branches * hidden, xb_n);
        flush_range(dc.at("x"), dc.at("x")->vir, xb_n);
    }
    if (used("ple_embd") && require("ple_embd", pb_n)) {
        memcpy(dc.at("ple_embd")->vir, pleb.data() + (size_t) src_row * hidden, pb_n);
        flush_range(dc.at("ple_embd"), dc.at("ple_embd")->vir, pb_n);
    }

    const qwen4exp_state::decode_scalars scalars = qwen4exp_state::scalars(c0, T, index_compress);
    const int32_t prefix = scalars.prefix;
    const int32_t kvlen  = scalars.kv_length;
    const int32_t qcount = scalars.query_count;
    const int32_t cbb    = (!is_pre && (layered_dec || layered_ver))
        ? std::max<int32_t>(scalars.cos_block_base - 1, 0) : scalars.cos_block_base;
    const int32_t valid = (int32_t) T;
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
        require("valid_tokens", sizeof(valid));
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
        put_i32("valid_tokens", &valid);
    }
    for (const char * n : { "positions", "prefix", "kv_length", "query_count", "cache_location", "cos_block_base",
                            "valid_tokens" }) {
        if (dc.count(n) && used(n)) {
            flush_range(dc.at(n), dc.at(n)->vir, db.at(n));
        }
    }
    if (used("q_cos") || used("index_cos")) {
        fill_rope(c0, T, prefill_call ? (T + index_compress - 1) / index_compress : index_compress, is_pre);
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
        ++sequence_id;
        sequence_decode_dumped = false;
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
    if (const char * dump_dir = std::getenv("GGML_AXERA_Q4E_DUMP"); dump_dir && *dump_dir && c0 == 0) {
        mkdir(dump_dir, 0777);
        char path[1024];
        std::snprintf(path, sizeof(path), "%s/tokens.txt", dump_dir);
        if (FILE * f = std::fopen(path, "w")) {
            for (int r = 0; r < T; ++r) {
                std::fprintf(f, "%d\n", tokens[r]);
            }
            std::fclose(f);
        }
    }

    std::vector<int32_t> one_pos(1);
    auto decode_row = [&](int64_t r) {
        one_pos[0] = pos[r];
        // The decode call consumes row r of the already gathered batches.
        fill_dynamic(false, pos[r], 1, one_pos.data(), false, r);
        if (!sequence_decode_dumped) {
            dump_sequence_decode_state(pos[r]);
            sequence_decode_dumped = true;
        }
        axera_timer td("qwen4exp decode1");
        if (layered_dec) {
            run_layered_decode(pos[r], (int) r);
        } else {
            run(*dec, false);
        }
        td.stop();
        if (graph_to_out[r] >= 0) {
            publish(layered_dec ? layered_dec_rt.logits : out_dec, 0, logits, graph_to_out[r], pos[r]);
        }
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
    };

    if (layered) {
        std::vector<qwen4exp_state::batch_part> parts;
        try {
            parts = qwen4exp_state::plan_batch(c0, T);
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
                    merged.back().start + merged.back().rows == part.start) {
                    merged.back().rows += part.rows;
                } else {
                    merged.push_back(part);
                }
            }
            parts = std::move(merged);
        }
        for (const qwen4exp_state::batch_part & part : parts) {
            const int64_t off = part.start - c0;
            if (part.kind == qwen4exp_state::batch_part_kind::prefill) {
                if (state_owner == state_side::decode) {
                    copy_decode_to_prefill(true);
                }
                state_owner = state_side::prefill;
                axera_timer tf("qwen4exp prefill256");
                run_layered_prefill(part.start, part.rows, off, pos.data() + off,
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
                fill_dynamic(false, verify_c0, part.rows, pos.data() + off, false, off, nullptr, true);
                fill_rope(verify_c0, part.rows, 4, false, true);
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
            for (int64_t r = off; r < off + part.rows; ++r) {
                decode_row(r);
            }
        }
    } else {
        int64_t done = 0;
        if (c0 == 0 && T >= PREFILL_ROWS) {
            fill_dynamic(true, 0, PREFILL_ROWS, pos.data(), true);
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

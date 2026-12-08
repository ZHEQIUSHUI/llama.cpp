// Axera NPU backend: MiniCPM5-15B-A2.5B (minicpm5_moe).
//
// The manifest is layer-first: pre_attn runs once per 256-row page, layer 0's
// pre_dense once per page, every MoE layer's SPMD kernel once per page group,
// and pre_head once per page that needs logits.  Decode is one attention and
// one dense/MoE call per layer.  Every kernel receives one layer slice of the
// aligned runtime bank; the residual stream stays on the NPU and only the
// requested logits rows are copied to llama.cpp's output tensor.
//
// The attention cache is this adapter's: [layer][page][K,V][256][kv_heads]
// [head_dim] BF16.  A prefill call writes its page through kv_page_out and the
// host copies the valid rows into the cache; a decode call returns the current
// K/V pair separately (paged history excludes the token being decoded).

#include "../model.h"
#include "../../core/runtime.h"
#include "../../ops/llm.h"
#include "../../ops/ops.h"

#include "ggml-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace axera {
namespace {

constexpr int PAGE = 256;
constexpr int MAX_GROUP_PAGES = 16;
constexpr int PREFILL_TILE_PAGES = 8;  // pre_attn_pages' static page tile
constexpr int MAX_GROUP_ROWS = PAGE * MAX_GROUP_PAGES;
constexpr size_t FLUSH_CHUNK = 512u << 20;

struct bank_entry {
    axera_cmm    cmm;
    size_t       bytes = 0;
};

struct bank_view {
    const ggml_backend_axera_buffer_context * ctx = nullptr;
    uint8_t *                                 p   = nullptr;
    size_t                                    n   = 0;
};

struct moe_tier {
    int              rows = 0;
    std::vector<int> allowed;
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

// GGUF NVFP4 packs each 16-value subgroup as eight low-nibble values followed
// by eight high-nibble values.  AX MatMul expects consecutive values in the
// low/high nibbles of each byte.  Reorder each 8-byte group in place; this is
// bit preserving and does not change the quantization.
static void repack_gguf_nvfp4(uint8_t * p, size_t n) {
    if (n % 8 != 0) {
        GGML_ABORT("axera minicpm5_moe: NVFP4 bank bytes %zu is not a multiple of 8\n", n);
    }
    for (size_t i = 0; i < n; i += 8) {
        const uint8_t b0 = p[i + 0];
        const uint8_t b1 = p[i + 1];
        const uint8_t b2 = p[i + 2];
        const uint8_t b3 = p[i + 3];
        const uint8_t b4 = p[i + 4];
        const uint8_t b5 = p[i + 5];
        const uint8_t b6 = p[i + 6];
        const uint8_t b7 = p[i + 7];
        p[i + 0] = (uint8_t) ((b0 & 0x0F) | (b1 << 4));
        p[i + 1] = (uint8_t) ((b2 & 0x0F) | (b3 << 4));
        p[i + 2] = (uint8_t) ((b4 & 0x0F) | (b5 << 4));
        p[i + 3] = (uint8_t) ((b6 & 0x0F) | (b7 << 4));
        p[i + 4] = (uint8_t) ((b0 >> 4) | (b1 & 0xF0));
        p[i + 5] = (uint8_t) ((b2 >> 4) | (b3 & 0xF0));
        p[i + 6] = (uint8_t) ((b4 >> 4) | (b5 & 0xF0));
        p[i + 7] = (uint8_t) ((b6 >> 4) | (b7 & 0xF0));
    }
}

static const io_desc * find_io(const std::vector<io_desc> & v, const std::string & name) {
    for (const io_desc & d : v) {
        if (d.name == name) {
            return &d;
        }
    }
    return nullptr;
}

static std::string bank_key(const std::string & io_name) {
    // The compiled dense kernel calls these w_*, while the exported bank keeps
    // the dense_* keys from the quantizer's tensor names.  The bytes and layer
    // layout are identical; only the host-side bank lookup name differs.
    if (io_name == "w_gate" || io_name == "w_gate_scale" || io_name == "w_gate_scale2" ||
        io_name == "w_up" || io_name == "w_up_scale" || io_name == "w_up_scale2" ||
        io_name == "w_down" || io_name == "w_down_scale" || io_name == "w_down_scale2") {
        return "dense_" + io_name.substr(2);
    }
    return io_name;
}

static int cfg_int(const nlohmann::json & c, const char * a, const char * b, int def = 0) {
    if (c.contains(a) && c.at(a).is_number_integer()) {
        return c.at(a).get<int>();
    }
    if (b && c.contains(b) && c.at(b).is_number_integer()) {
        return c.at(b).get<int>();
    }
    return def;
}

class minicpm5_moe final : public model {
  public:
    explicit minicpm5_moe(const manifest & m) : man(m) {}
    ggml_status compute(ggml_cgraph * g) override;

  private:
    const manifest & man;
    graph_names      names;

    int hidden = 0, layers = 0, vocab = 0, kv_heads = 0, head_dim = 0;
    int experts = 0, top_k = 0, n_dense = 0, n_moe = 0;
    int context = 0, max_pages = 0, kv_pages = 0;
    size_t page_res_b = 0, kv_page_b = 0, kv_pair_b = 0, kv_alloc = 0;
    bool fused_decode = false, paged_prefill = false;
    std::vector<moe_tier> moe_tiers;

    std::map<std::string, bank_entry> banks;
    const ggml_tensor * tok_table = nullptr;
    size_t tok_row_b = 0;

    axera_cmm res[2], res_mid;
    axera_cmm scratch, pos_ids, indptr, indices, last_len, kv_off;
    axera_cmm valid, q_dummy, k_dummy, kv_page, kv_cur, head_out, dec_layers;
    axera_cmm cos_tab, sin_tab;
    axera_cmm cache_locs, paging_indptr, paging_last, page_count_dev, base_pages_dev;
    axera_cmm dec_loc;
    std::vector<axera_cmm> kv;

    bool inited = false;
    const void * bound = nullptr;
    bool call_trace = false;
    int64_t cur_hist = 0;
    int32_t cur_valid = 0;

    void init(const std::map<std::string, ggml_tensor *> & t);
    void load_bank_index();
    void bind_input(const kernel & k, int layer, const char * role, int res_in, size_t res_in_off,
                    int res_out, size_t res_out_off, int valid_rows,
                    std::vector<AX_ENGINE_IO_BUFFER_T> & in,
                    std::vector<AX_ENGINE_IO_BUFFER_T> & out);
    void run_role(const char * role, int layer, int res_in, size_t res_in_off,
                  int res_out, size_t res_out_off, int valid_rows);
    void run_fused_decode(int64_t cell, ggml_tensor * logits, int graph_row);
    void bind_prefill_pages(int layer, int res_in, int res_out, int page_count,
                            int64_t base_page, size_t res_in_off, size_t res_out_off,
                            const char * role);
    void set_paging(int64_t hist);
    void set_valid(int32_t v);
    void gather(const int32_t * tokens, int n, const axera_cmm & dst, size_t off);
    void copy_kv_prefill(int layer, int64_t cell, int rows);
    void copy_kv_decode(int layer, int64_t cell);
    void publish_row(int local_row, int graph_row, ggml_tensor * logits);
    void prefill_group(int64_t c0, int rows, const int32_t * tokens, ggml_tensor * logits,
                       const std::vector<std::pair<int, int>> & req);
    void decode_row(int64_t cell, int32_t token, ggml_tensor * logits, int graph_row);

    int weight_layer(const char * role, int layer) const {
        if (strcmp(role, "pre_attn") == 0 || strcmp(role, "pre_attn_nohist") == 0 ||
            strcmp(role, "pre_attn_pages") == 0 || strcmp(role, "dec_attn") == 0) {
            return layer;
        }
        if (strncmp(role, "pre_moe_", 8) == 0 || strcmp(role, "dec_moe") == 0) {
            return layer - n_dense;
        }
        return 0;  // dense layer 0 and the head
    }

    int moe_tier_rows(int rows) const {
        int best = 0;
        for (const moe_tier & t : moe_tiers) {
            if (t.rows < rows) continue;
            if (!t.allowed.empty() &&
                std::find(t.allowed.begin(), t.allowed.end(), rows) == t.allowed.end()) {
                continue;
            }
            if (best == 0 || t.rows < best) best = t.rows;
        }
        if (best == 0) {
            GGML_ABORT("axera minicpm5_moe: no MoE tier covers %d rows\n", rows);
        }
        return best;
    }

    bank_view bank_slice(const std::string & name, size_t want, int layer) const {
        auto it = banks.find(name);
        if (it == banks.end()) {
            GGML_ABORT("axera minicpm5_moe: bank %s is missing\n", name.c_str());
        }
        const bank_entry & b = it->second;
        size_t off = 0;
        if (b.bytes != want) {
            if (want == 0 || b.bytes % want != 0) {
                GGML_ABORT("axera minicpm5_moe: bank %s is %zu bytes, kernel slice %zu\n",
                           name.c_str(), b.bytes, want);
            }
            const size_t n = b.bytes / want;
            if (layer < 0 || (size_t) layer >= n) {
                GGML_ABORT("axera minicpm5_moe: bank %s has %zu slices, layer %d requested\n",
                           name.c_str(), n, layer);
            }
            off = (size_t) layer * want;
        }
        return { b.cmm.get(), (uint8_t *) b.cmm->vir + off, want };
    }
};

void minicpm5_moe::load_bank_index() {
    std::string path = man.dir + "/minicpm5-banks.json";
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        path = man.dir + "/../minicpm5-banks.json";
    }
    std::ifstream f(path);
    if (!f.good()) {
        GGML_ABORT("axera minicpm5_moe: cannot open %s\n", path.c_str());
    }
    nlohmann::json j;
    f >> j;
    const std::string default_file = j.at("file").get<std::string>();
    const size_t expected = j.at("bytes").get<size_t>();
    std::map<std::string, int> fds;
    std::map<std::string, size_t> sizes;

    auto open_file = [&](const std::string & name) -> int {
        auto it = fds.find(name);
        if (it != fds.end()) {
            return it->second;
        }
        std::string p = man.dir + "/" + name;
        if (stat(p.c_str(), &st) != 0) {
            p = man.dir + "/../" + name;
        }
        const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            GGML_ABORT("axera minicpm5_moe: cannot open bank file %s: %s\n", p.c_str(), strerror(errno));
        }
        struct stat bs;
        if (fstat(fd, &bs) != 0 || bs.st_size <= 0) {
            GGML_ABORT("axera minicpm5_moe: cannot stat %s\n", p.c_str());
        }
        fds[name] = fd;
        sizes[name] = (size_t) bs.st_size;
        if (name == default_file && sizes[name] != expected) {
            GGML_ABORT("axera minicpm5_moe: %s is %zu bytes, index says %zu\n",
                       p.c_str(), sizes[name], expected);
        }
        return fd;
    };

    size_t total = 0;
    for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
        const std::string name = it.key();
        const std::string file = it.value().value("file", default_file);
        const uint64_t off = it.value().at("off").get<uint64_t>();
        const size_t n = it.value().at("bytes").get<size_t>();
        const int fd = open_file(file);
        if (off > sizes[file] || n > sizes[file] - off) {
            GGML_ABORT("axera minicpm5_moe: bank %s range [%llu,%llu) exceeds %s\n",
                       name.c_str(), (unsigned long long) off,
                       (unsigned long long) (off + n), file.c_str());
        }
        bank_entry b;
        b.cmm = axera_cmm_alloc_raw(n);
        b.bytes = n;
        const bool repack_nvfp4 = name == "expert_gate" || name == "expert_down";
        std::vector<char> buf(64u << 20);
        size_t p = 0;
        while (p < n) {
            const size_t k = std::min(n - p, buf.size());
            size_t got = 0;
            while (got < k) {
                const ssize_t r = pread(fd, buf.data() + got, k - got, (off_t) (off + p + got));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    GGML_ABORT("axera minicpm5_moe: short read %s at %llu\n", name.c_str(),
                               (unsigned long long) (off + p + got));
                }
                got += (size_t) r;
            }
            if (repack_nvfp4) {
                repack_gguf_nvfp4((uint8_t *) buf.data(), k);
            }
            memcpy((uint8_t *) b.cmm->vir + p, buf.data(), k);
            flush_range(b.cmm, (uint8_t *) b.cmm->vir + p, k);
            p += k;
        }
        posix_fadvise(fd, (off_t) off, (off_t) n, POSIX_FADV_DONTNEED);
        total += n;
        banks[name] = std::move(b);
    }
    for (auto & [name, fd] : fds) {
        close(fd);
    }
    GGML_LOG_INFO("axera minicpm5_moe: loaded %zu banks, %.3f GiB\n",
                  banks.size(), total / 1073741824.0);
}

void minicpm5_moe::init(const std::map<std::string, ggml_tensor *> & t) {
    load_bank_index();

    std::ifstream fm(man.dir + "/manifest.json");
    if (!fm.good()) {
        GGML_ABORT("axera minicpm5_moe: cannot read manifest.json\n");
    }
    nlohmann::json mj;
    fm >> mj;
    if (!mj.contains("model_config")) {
        GGML_ABORT("axera minicpm5_moe: manifest has no model_config\n");
    }
    const nlohmann::json & mc = mj["model_config"];
    hidden   = cfg_int(mc, "hidden", "hidden_size");
    layers   = cfg_int(mc, "n_layers", "num_hidden_layers");
    vocab    = cfg_int(mc, "vocab", "vocab_size");
    kv_heads = cfg_int(mc, "kv_heads", "num_key_value_heads");
    head_dim = cfg_int(mc, "head_dim", "head_dim");
    experts  = cfg_int(mc, "experts", "n_routed_experts");
    top_k    = cfg_int(mc, "top_k", "num_experts_per_tok");
    n_dense  = cfg_int(mc, "dense_layers", "first_k_dense_replace");
    n_moe    = layers - n_dense;
    context  = cfg_int(mc, "context", "max_position_embeddings", 4352);
    if (hidden <= 0 || layers <= 0 || vocab <= 0 || kv_heads <= 0 || head_dim <= 0 ||
        experts <= 0 || top_k <= 0 || n_dense != 1 || n_moe <= 0) {
        GGML_ABORT("axera minicpm5_moe: incomplete model_config\n");
    }
    max_pages = (context + PAGE - 1) / PAGE;
    page_res_b = (size_t) PAGE * hidden * sizeof(ggml_bf16_t);
    kv_page_b  = (size_t) 2 * PAGE * kv_heads * head_dim * sizeof(ggml_bf16_t);
    kv_pair_b  = (size_t) 2 * kv_heads * head_dim * sizeof(ggml_bf16_t);

    if (mj["prefill_layers"].contains("moe")) {
        for (const auto & t : mj["prefill_layers"]["moe"]) {
            moe_tier tier;
            tier.rows = int(t.at("pages").get<int>()) * PAGE;
            if (t.contains("allowed_rows")) {
                for (const auto & r : t["allowed_rows"]) tier.allowed.push_back(r.get<int>());
            }
            if (tier.rows > 0) moe_tiers.push_back(std::move(tier));
        }
    }
    if (moe_tiers.empty()) {
        GGML_ABORT("axera minicpm5_moe: manifest has no MoE prefill tiers\n");
    }

    fused_decode = man.has("dec_loop28");
    paged_prefill = man.has("pre_attn_pages");
    const char * kv_role = fused_decode ? "dec_loop28" : "dec_attn";
    const io_desc * pd = find_io(man.get(kv_role).desc->in, fused_decode ? "kv0" : "attn_cache");
    if (!pd || pd->bytes * (size_t) layers == 0) {
        GGML_ABORT("axera minicpm5_moe: %s has no paged-KV input\n", kv_role);
    }
    if (pd->shape.empty() || (int) pd->shape[0] != max_pages) {
        GGML_ABORT("axera minicpm5_moe: %s KV pages %lld, expected %d\n", kv_role,
                   pd->shape.empty() ? -1LL : (long long) pd->shape[0], max_pages);
    }
    kv_page_b = (size_t) pd->bytes / (size_t) max_pages;
    int64_t cells = axera_kv_cells();
    if (const char * e = getenv("GGML_AXERA_KV_CELLS")) {
        cells = strtoll(e, nullptr, 10);
    }
    if (cells <= 0) {
        cells = context;
    }
    // Allocate exactly the pages needed by -c.  The single pre_attn_pages
    // kernel handles 1..8 pages per call, so the last short tile does not
    // need padded storage and -c 4352 must not reserve a 2048-cell tile.
    kv_pages = (int) ((cells + PAGE - 1) / PAGE);
    kv_pages = std::max(1, std::min(max_pages, kv_pages));
    kv_alloc = kv_page_b * (size_t) kv_pages;

    tok_table = t.at("token_embd.weight");
    if (tok_table->ne[0] != hidden || tok_table->ne[1] != vocab) {
        GGML_ABORT("axera minicpm5_moe: token_embd is [%lld,%lld], expected [%d,%d]\n",
                   (long long) tok_table->ne[0], (long long) tok_table->ne[1], hidden, vocab);
    }
    if (tok_table->type != GGML_TYPE_BF16 && tok_table->type != GGML_TYPE_F16 &&
        tok_table->type != GGML_TYPE_F32 && tok_table->type != GGML_TYPE_Q8_0) {
        GGML_ABORT("axera minicpm5_moe: token_embd type %s is not supported\n",
                   ggml_type_name(tok_table->type));
    }
    tok_row_b = ggml_row_size(tok_table->type, hidden);

    const size_t group_b = (size_t) MAX_GROUP_ROWS * hidden * sizeof(ggml_bf16_t);
    for (int i = 0; i < 2; ++i) {
        res[i] = axera_cmm_alloc(group_b);
    }
    res_mid  = axera_cmm_alloc(group_b);
    scratch  = axera_cmm_alloc((size_t) 4 * (MAX_GROUP_ROWS + 1) * hidden * sizeof(ggml_bf16_t));
    pos_ids  = axera_cmm_alloc((size_t) context * sizeof(int32_t));
    indptr   = axera_cmm_alloc(2 * sizeof(int32_t));
    indices  = axera_cmm_alloc((size_t) max_pages * sizeof(int32_t));
    last_len = axera_cmm_alloc(sizeof(int32_t));
    kv_off   = axera_cmm_alloc(sizeof(int32_t));
    valid    = axera_cmm_alloc(sizeof(int32_t));
    q_dummy  = axera_cmm_alloc((size_t) head_dim * sizeof(float));
    k_dummy  = axera_cmm_alloc((size_t) head_dim * sizeof(float));
    kv_page  = axera_cmm_alloc(kv_page_b);
    kv_cur   = axera_cmm_alloc(kv_pair_b);
    head_out = axera_cmm_alloc((size_t) PAGE * vocab * sizeof(ggml_bf16_t));
    // dec_loop28 exports every layer residual.  Only the final logits are
    // consumed here; the layer outputs keep the fused graph's producer edges
    // alive and are deliberately discarded.
    dec_layers = axera_cmm_alloc((size_t) layers * hidden * sizeof(ggml_bf16_t));
    cos_tab = axera_cmm_alloc((size_t) context * (head_dim / 2) * sizeof(float));
    sin_tab = axera_cmm_alloc((size_t) context * (head_dim / 2) * sizeof(float));
    cache_locs = axera_cmm_alloc((size_t) max_pages * 2 * sizeof(int32_t));
    paging_indptr = axera_cmm_alloc((size_t) max_pages * 2 * sizeof(int32_t));
    paging_last = axera_cmm_alloc((size_t) max_pages * sizeof(int32_t));
    page_count_dev = axera_cmm_alloc(sizeof(int32_t));
    base_pages_dev = axera_cmm_alloc(sizeof(int32_t));
    dec_loc = axera_cmm_alloc(2 * sizeof(int32_t));
    kv.clear();
    kv.reserve((size_t) layers);
    for (int i = 0; i < layers; ++i) {
        // Prefill writes every physical row of each page it uses (tail rows are
        // the zero padding in res[0]), and fused decode clears a page when it
        // first enters it.  Raw allocation therefore avoids a multi-GiB
        // start-up memset/flush for -c 262144.
        kv.push_back(axera_cmm_alloc_raw(kv_alloc));
    }

    int32_t * pp = (int32_t *) pos_ids->vir;
    for (int i = 0; i < context; ++i) {
        pp[i] = i;
    }
    pos_ids->flush(pos_ids->vir, (size_t) context * sizeof(int32_t));

    const int half = head_dim / 2;
    const double theta = mc.value("rope_theta", 5000000.0);
    std::vector<double> inv((size_t) half);
    for (int j = 0; j < half; ++j) {
        inv[(size_t) j] = 1.0 / std::pow(theta, 2.0 * j / (double) head_dim);
    }
    float * cp = (float *) cos_tab->vir;
    float * sp = (float *) sin_tab->vir;
    for (int pos = 0; pos < context; ++pos) {
        for (int j = 0; j < half; ++j) {
            const double a = (double) pos * inv[(size_t) j];
            cp[(size_t) pos * half + j] = (float) std::cos(a);
            sp[(size_t) pos * half + j] = (float) std::sin(a);
        }
    }
    cos_tab->flush(cos_tab->vir, cos_tab->size);
    sin_tab->flush(sin_tab->vir, sin_tab->size);
    int32_t * cl = (int32_t *) cache_locs->vir;
    int32_t * pi = (int32_t *) paging_indptr->vir;
    int32_t * pl = (int32_t *) paging_last->vir;
    for (int i = 0; i < max_pages; ++i) {
        cl[2 * i] = i;
        cl[2 * i + 1] = 0;
        pi[2 * i] = 0;
        pi[2 * i + 1] = i;
        pl[i] = i == 0 ? 0 : PAGE;
    }
    cache_locs->flush(cache_locs->vir, cache_locs->size);
    paging_indptr->flush(paging_indptr->vir, paging_indptr->size);
    paging_last->flush(paging_last->vir, paging_last->size);
    int32_t * ix = (int32_t *) indices->vir;
    for (int i = 0; i < max_pages; ++i) {
        ix[i] = i < kv_pages ? i : 0;
    }
    flush_range(indices, indices->vir, indices->size);
    *(int32_t *) kv_off->vir = 0;
    kv_off->flush(kv_off->vir, sizeof(int32_t));
    memset(q_dummy->vir, 0, q_dummy->size);
    memset(k_dummy->vir, 0, k_dummy->size);
    q_dummy->flush(q_dummy->vir, q_dummy->size);
    k_dummy->flush(k_dummy->vir, k_dummy->size);

    GGML_LOG_INFO("axera minicpm5_moe: %d layers (%d dense + %d MoE), H=%d vocab=%d, "
                  "%d experts top-%d, KV %d heads x %d, %d/%d pages allocated, banks %.2f GiB\n",
                  layers, n_dense, n_moe, hidden, vocab, experts, top_k, kv_heads, head_dim,
                  kv_pages, max_pages, [&] {
                      size_t n = 0;
                      for (auto & [k, b] : banks) n += b.bytes;
                      return n / 1073741824.0;
                  }());
    call_trace = std::getenv("GGML_AXERA_CALL_TRACE") != nullptr;
    inited = true;
}

void minicpm5_moe::set_paging(int64_t hist) {
    if (hist < 0 || hist > context) {
        GGML_ABORT("axera minicpm5_moe: history %lld outside [0,%d]\n", (long long) hist, context);
    }
    const int pages = hist == 0 ? 0 : (int) ((hist + PAGE - 1) / PAGE);
    const int last  = hist == 0 ? 0 : (int) (hist - (int64_t) (pages - 1) * PAGE);
    if (pages < 0 || pages > kv_pages || last < 0 || last > PAGE) {
        GGML_ABORT("axera minicpm5_moe: paging hist=%lld pages=%d last=%d invalid (kv_pages=%d)\n",
                   (long long) hist, pages, last, kv_pages);
    }
    cur_hist = hist;
    int32_t * ip = (int32_t *) indptr->vir;
    ip[0] = 0;
    ip[1] = pages;
    *(int32_t *) last_len->vir = last;
    *(int32_t *) kv_off->vir   = 0;
    flush_range(indptr, indptr->vir, indptr->size);
    last_len->flush(last_len->vir, sizeof(int32_t));
    kv_off->flush(kv_off->vir, sizeof(int32_t));
}

void minicpm5_moe::set_valid(int32_t v) {
    if (v < 0 || v > MAX_GROUP_ROWS) {
        GGML_ABORT("axera minicpm5_moe: valid_tokens=%d outside [0,%d]\n", v, MAX_GROUP_ROWS);
    }
    cur_valid = v;
    *(int32_t *) valid->vir = v;
    valid->flush(valid->vir, sizeof(int32_t));
}

void minicpm5_moe::gather(const int32_t * tokens, int n, const axera_cmm & dst, size_t off) {
    if (n <= 0 || n > MAX_GROUP_ROWS) {
        GGML_ABORT("axera minicpm5_moe: gather rows=%d outside [1,%d]\n", n, MAX_GROUP_ROWS);
    }
    if (off > dst->size || (size_t) n * hidden * sizeof(ggml_bf16_t) > dst->size - off) {
        GGML_ABORT("axera minicpm5_moe: gather %d rows at %zu exceeds buffer %zu\n",
                   n, off, dst->size);
    }
    uint8_t * out = (uint8_t *) dst->vir + off;
    const uint8_t * tab = (const uint8_t *) tok_table->data;
    for (int r = 0; r < n; ++r) {
        const int64_t id = tokens[r];
        if (id < 0 || id >= vocab) {
            GGML_ABORT("axera minicpm5_moe: token %lld outside [0,%d)\n", (long long) id, vocab);
        }
        const uint8_t * src = tab + (size_t) id * tok_row_b;
        ggml_bf16_t * d = (ggml_bf16_t *) (out + (size_t) r * hidden * sizeof(ggml_bf16_t));
        if (tok_table->type == GGML_TYPE_BF16) {
            memcpy(d, src, (size_t) hidden * sizeof(ggml_bf16_t));
        } else if (tok_table->type == GGML_TYPE_F16) {
            const ggml_fp16_t * s = (const ggml_fp16_t *) src;
            for (int i = 0; i < hidden; ++i) d[i] = ggml_fp32_to_bf16(ggml_fp16_to_fp32(s[i]));
        } else if (tok_table->type == GGML_TYPE_F32) {
            const float * s = (const float *) src;
            for (int i = 0; i < hidden; ++i) d[i] = ggml_fp32_to_bf16(s[i]);
        } else {
            GGML_ASSERT(tok_table->type == GGML_TYPE_Q8_0);
            for (int b = 0; b < hidden / 32; ++b, src += 34, d += 32) {
                uint16_t h;
                memcpy(&h, src, sizeof(h));
                const float scale = ggml_fp16_to_fp32((ggml_fp16_t) h);
                const int8_t * q = (const int8_t *) (src + 2);
                for (int j = 0; j < 32; ++j) d[j] = ggml_fp32_to_bf16(scale * (float) q[j]);
            }
        }
    }
    flush_range(dst, (uint8_t *) dst->vir + off,
                (size_t) n * hidden * sizeof(ggml_bf16_t));
}

void minicpm5_moe::bind_input(const kernel & k, int layer, const char * role,
                              int res_in, size_t res_in_off, int res_out, size_t res_out_off,
                              int valid_rows, std::vector<AX_ENGINE_IO_BUFFER_T> & in,
                              std::vector<AX_ENGINE_IO_BUFFER_T> & out) {
    (void) valid_rows;
    auto layer_for_weights = [&]() { return this->weight_layer(role, layer); };
    auto check_sz = [&](const char * what, size_t need, size_t have) {
        if (need > have) {
            GGML_ABORT("axera minicpm5_moe: %s %s wants %zu bytes, buffer has %zu\n",
                       role, what, need, have);
        }
    };
    in.clear();
    in.reserve(k.desc->in.size());
    for (const io_desc & d : k.desc->in) {
        const std::string & n = d.name;
        if (n == "res_in") {
            const axera_cmm & dst = res_in == 2 ? res_mid : (res_in >= 0 && res_in < 2 ? res[res_in] : res[0]);
            if (!(res_in == 2 || (res_in >= 0 && res_in < 2)) || res_in_off > dst->size ||
                d.bytes > dst->size - res_in_off) {
                GGML_ABORT("axera minicpm5_moe: %s res_in=%d off=%zu bytes=%zu exceeds buffer %zu\n",
                           role, res_in, res_in_off, d.bytes, dst->size);
            }
            in.push_back(axera_io(dst.get(), (uint8_t *) dst->vir + res_in_off, d.bytes));
        } else if (n == "moe_scratch") {
            check_sz(n.c_str(), d.bytes, scratch->size);
            in.push_back(axera_io(scratch.get(), scratch->vir, d.bytes));
        } else if (n == "valid_tokens") {
            check_sz(n.c_str(), d.bytes, valid->size);
            in.push_back(axera_io(valid.get(), valid->vir, d.bytes));
        } else if (n == "position_ids") {
            check_sz(n.c_str(), d.bytes, pos_ids->size);
            in.push_back(axera_io(pos_ids.get(), pos_ids->vir, d.bytes));
        } else if (n == "cos") {
            check_sz(n.c_str(), d.bytes, cos_tab->size);
            in.push_back(axera_io(cos_tab.get(), cos_tab->vir, d.bytes));
        } else if (n == "sin") {
            check_sz(n.c_str(), d.bytes, sin_tab->size);
            in.push_back(axera_io(sin_tab.get(), sin_tab->vir, d.bytes));
        } else if (n == "cache_locations") {
            check_sz(n.c_str(), d.bytes, cache_locs->size);
            in.push_back(axera_io(cache_locs.get(), cache_locs->vir, d.bytes));
        } else if (n == "paging_indptr") {
            check_sz(n.c_str(), d.bytes, paging_indptr->size);
            in.push_back(axera_io(paging_indptr.get(), paging_indptr->vir, d.bytes));
        } else if (n == "paging_last") {
            check_sz(n.c_str(), d.bytes, paging_last->size);
            in.push_back(axera_io(paging_last.get(), paging_last->vir, d.bytes));
        } else if (n == "page_count") {
            check_sz(n.c_str(), d.bytes, page_count_dev->size);
            in.push_back(axera_io(page_count_dev.get(), page_count_dev->vir, d.bytes));
        } else if (n == "base_pages") {
            check_sz(n.c_str(), d.bytes, base_pages_dev->size);
            in.push_back(axera_io(base_pages_dev.get(), base_pages_dev->vir, d.bytes));
        } else if (n == "indptr") {
            check_sz(n.c_str(), d.bytes, indptr->size);
            in.push_back(axera_io(indptr.get(), indptr->vir, d.bytes));
        } else if (n == "indices") {
            check_sz(n.c_str(), d.bytes, indices->size);
            in.push_back(axera_io(indices.get(), indices->vir, d.bytes));
        } else if (n == "last_page_len") {
            check_sz(n.c_str(), d.bytes, last_len->size);
            in.push_back(axera_io(last_len.get(), last_len->vir, d.bytes));
        } else if (n == "kv_write_page_offset") {
            check_sz(n.c_str(), d.bytes, kv_off->size);
            in.push_back(axera_io(kv_off.get(), kv_off->vir, d.bytes));
        } else if (n == "q_norm_w") {
            check_sz(n.c_str(), d.bytes, q_dummy->size);
            in.push_back(axera_io(q_dummy.get(), q_dummy->vir, d.bytes));
        } else if (n == "k_norm_w") {
            check_sz(n.c_str(), d.bytes, k_dummy->size);
            in.push_back(axera_io(k_dummy.get(), k_dummy->vir, d.bytes));
        } else if (n == "attn_cache") {
            if (layer < 0 || (size_t) layer >= kv.size()) {
                GGML_ABORT("axera minicpm5_moe: attn_cache layer %d outside %zu\n", layer, kv.size());
            }
            in.push_back(axera_io(kv[(size_t) layer].get(), kv[(size_t) layer]->vir, (uint32_t) d.bytes));
        } else {
            const int bank_layer = (n == "attn_norm" || n == "ffn_norm")
                                       ? layer : layer_for_weights();
            auto s = bank_slice(bank_key(n), d.bytes, bank_layer);
            in.push_back(axera_io(s.ctx, s.p, s.n));
        }
        (void) res_out;
        (void) res_out_off;
    }

    out.clear();
    out.reserve(k.desc->out.size());
    for (const io_desc & d : k.desc->out) {
        const std::string & n = d.name;
        if (n == "res_out") {
            if (res_out == 2 || (res_out >= 0 && res_out < 2)) {
                const axera_cmm & dst = res_out == 2 ? res_mid : res[res_out];
                if (res_out_off > dst->size || d.bytes > dst->size - res_out_off) {
                    GGML_ABORT("axera minicpm5_moe: %s res_out=%d off=%zu bytes=%zu exceeds buffer %zu\n",
                               role, res_out, res_out_off, d.bytes, dst->size);
                }
                out.push_back(axera_io(dst.get(), (uint8_t *) dst->vir + res_out_off, d.bytes));
            } else {
                GGML_ABORT("axera minicpm5_moe: %s has res_out but no destination\n", role);
            }
        } else if (n == "kv_page_out") {
            check_sz(n.c_str(), d.bytes, kv_page->size);
            out.push_back(axera_io(kv_page.get(), kv_page->vir, d.bytes));
        } else if (n == "k_cache_out") {
            check_sz(n.c_str(), d.bytes, kv_cur->size);
            out.push_back(axera_io(kv_cur.get(), kv_cur->vir, d.bytes));
        } else if (n == "v_cache_out") {
            if (kv_cur->size < d.bytes || d.bytes > kv_cur->size - d.bytes) {
                GGML_ABORT("axera minicpm5_moe: %s v_cache_out exceeds kv_cur\n", role);
            }
            out.push_back(axera_io(kv_cur.get(), (uint8_t *) kv_cur->vir + d.bytes, d.bytes));
        } else if (n == "logits") {
            check_sz(n.c_str(), d.bytes, head_out->size);
            out.push_back(axera_io(head_out.get(), head_out->vir, d.bytes));
        } else {
            GGML_ABORT("axera minicpm5_moe: %s has unexpected output %s\n", role, n.c_str());
        }
    }
}

void minicpm5_moe::run_role(const char * role, int layer, int res_in, size_t res_in_off,
                            int res_out, size_t res_out_off, int valid_rows) {
    if (valid_rows < 0 || valid_rows > MAX_GROUP_ROWS) {
        GGML_ABORT("axera minicpm5_moe: %s valid_rows=%d outside [0,%d]\n",
                   role, valid_rows, MAX_GROUP_ROWS);
    }
    if (res_in_off % page_res_b != 0 || res_out_off % page_res_b != 0) {
        GGML_ABORT("axera minicpm5_moe: %s unaligned offsets in=%zu out=%zu page=%zu\n",
                   role, res_in_off, res_out_off, page_res_b);
    }
    const bool pre = strncmp(role, "pre_", 4) == 0;
    if (!pre && valid_rows != 1) {
        GGML_ABORT("axera minicpm5_moe: decode %s valid_rows=%d, expected 1\n", role, valid_rows);
    }
    if (strncmp(role, "pre_moe_", 8) == 0) {
        const int cap = std::atoi(role + 8);
        if (cap <= 0 || valid_rows > cap) {
            GGML_ABORT("axera minicpm5_moe: %s valid_rows=%d exceeds tier %d\n",
                       role, valid_rows, cap);
        }
    } else if (strcmp(role, "pre_attn") == 0 || strcmp(role, "pre_attn_nohist") == 0) {
        if (valid_rows < 1 || valid_rows > PAGE) {
            GGML_ABORT("axera minicpm5_moe: %s valid_rows=%d outside [1,%d]\n",
                       role, valid_rows, PAGE);
        }
    } else if (pre && valid_rows != PAGE) {
        GGML_ABORT("axera minicpm5_moe: %s valid_rows=%d, expected a full page (%d)\n",
                   role, valid_rows, PAGE);
    }

    const kernel & k = man.get(role);
    std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
    bind_input(k, layer, role, res_in, res_in_off, res_out, res_out_off, valid_rows, in, out);

    const int pages = cur_hist == 0 ? 0 : (int) ((cur_hist + PAGE - 1) / PAGE);
    const int last  = cur_hist == 0 ? 0 : (int) (cur_hist - (int64_t) (pages - 1) * PAGE);
    if (call_trace) {
        fprintf(stderr,
                "axera trace BEFORE role=%s layer=%d valid=%d hist=%lld pages=%d last=%d "
                "res_in=%d off=%zu res_out=%d off=%zu in=%zu out=%zu\n",
                role, layer, valid_rows, (long long) cur_hist, pages, last,
                res_in, res_in_off, res_out, res_out_off, in.size(), out.size());
        fflush(stderr);
    }
    const auto t0 = std::chrono::steady_clock::now();
    k.run(in, out, role);
    if (call_trace) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "axera trace AFTER  role=%s layer=%d ok=1 ms=%.3f\n", role, layer, ms);
        fflush(stderr);
    }
}

void minicpm5_moe::bind_prefill_pages(int layer, int res_in, int res_out,
                                            int page_count, int64_t base_page,
                                            size_t res_in_off, size_t res_out_off,
                                            const char * role) {
    if (page_count < 1 || page_count > PREFILL_TILE_PAGES) {
        GGML_ABORT("axera minicpm5_moe: %s page_count=%d outside [1,%d]\n",
                   role, page_count, PREFILL_TILE_PAGES);
    }
    if (base_page < 0 || base_page + page_count > kv_pages) {
        GGML_ABORT("axera minicpm5_moe: %s pages [%lld,%lld) outside %d allocated\n",
                   role, (long long) base_page, (long long) (base_page + page_count), kv_pages);
    }
    *(int32_t *) page_count_dev->vir = page_count;
    *(int32_t *) base_pages_dev->vir = (int32_t) base_page;
    page_count_dev->flush(page_count_dev->vir, sizeof(int32_t));
    base_pages_dev->flush(base_pages_dev->vir, sizeof(int32_t));
    set_valid(PAGE);
    const kernel & k = man.get(role);
    std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
    bind_input(k, layer, role, res_in, res_in_off, res_out, res_out_off, PAGE, in, out);
    if (call_trace) {
        fprintf(stderr, "axera trace BEFORE role=%s layer=%d pages=%d base=%lld in=%zu out=%zu\n",
                role, layer, page_count, (long long) base_page, in.size(), out.size());
        fflush(stderr);
    }
    const auto t0 = std::chrono::steady_clock::now();
    k.run(in, out, role);
    if (call_trace) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "axera trace AFTER  role=%s layer=%d pages=%d ok=1 ms=%.3f\n",
                role, layer, page_count, ms);
        fflush(stderr);
    }
}

void minicpm5_moe::run_fused_decode(int64_t cell, ggml_tensor * logits, int graph_row) {
    if (!fused_decode) {
        GGML_ABORT("axera minicpm5_moe: dec_loop28 is not in the manifest\n");
    }
    if (cell < 0 || cell >= (int64_t) kv_pages * PAGE) {
        GGML_ABORT("axera minicpm5_moe: decode cell=%lld outside %d allocated cells\n",
                   (long long) cell, kv_pages * PAGE);
    }
    // Prefill writes every physical row of its pages.  Decode owns one row at
    // a time, so clear a page once when it is first entered; that keeps the
    // masked tail of the live page finite without paying a full-context memset
    // at start-up (which would make -c 262144 load-time bound).
    if (cell % PAGE == 0) {
        const size_t page_off = (size_t) (cell / PAGE) * kv_page_b;
        for (axera_cmm & c : kv) {
            memset((uint8_t *) c->vir + page_off, 0, kv_page_b);
            c->flush((uint8_t *) c->vir + page_off, kv_page_b);
        }
    }
    set_paging(cell);
    int32_t * dl = (int32_t *) dec_loc->vir;
    dl[0] = (int32_t) (cell / PAGE);
    dl[1] = (int32_t) (cell % PAGE);
    dec_loc->flush(dec_loc->vir, dec_loc->size);
    set_valid(1);

    const kernel & k = man.get("dec_loop28");
    std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
    in.reserve(k.desc->in.size());
    auto bank_full = [&](const std::string & name, size_t off, size_t bytes) {
        auto it = banks.find(name);
        if (it == banks.end()) {
            GGML_ABORT("axera minicpm5_moe: fused bank %s is missing\n", name.c_str());
        }
        if (off > it->second.bytes || bytes > it->second.bytes - off) {
            GGML_ABORT("axera minicpm5_moe: fused bank %s [%zu,%zu) exceeds %zu\n",
                       name.c_str(), off, off + bytes, it->second.bytes);
        }
        return axera_io(it->second.cmm.get(), (uint8_t *) it->second.cmm->vir + off, (uint32_t) bytes);
    };
    for (const io_desc & d : k.desc->in) {
        const std::string & n = d.name;
        if (n == "res_in") {
            in.push_back(axera_io(res[0].get(), res[0]->vir, (uint32_t) d.bytes));
        } else if (n == "qk_dummy") {
            in.push_back(axera_io(q_dummy.get(), q_dummy->vir, (uint32_t) d.bytes));
        } else if (n == "cos") {
            in.push_back(axera_io(cos_tab.get(), cos_tab->vir, (uint32_t) d.bytes));
        } else if (n == "sin") {
            in.push_back(axera_io(sin_tab.get(), sin_tab->vir, (uint32_t) d.bytes));
        } else if (n == "position_ids") {
            in.push_back(axera_io(pos_ids.get(), pos_ids->vir, (uint32_t) d.bytes));
        } else if (n == "indptr") {
            in.push_back(axera_io(indptr.get(), indptr->vir, (uint32_t) d.bytes));
        } else if (n == "indices") {
            in.push_back(axera_io(indices.get(), indices->vir, (uint32_t) d.bytes));
        } else if (n == "last_page_len") {
            in.push_back(axera_io(last_len.get(), last_len->vir, (uint32_t) d.bytes));
        } else if (n == "cache_location") {
            in.push_back(axera_io(dec_loc.get(), dec_loc->vir, (uint32_t) d.bytes));
        } else if (n == "valid_tokens") {
            in.push_back(axera_io(valid.get(), valid->vir, (uint32_t) d.bytes));
        } else if (n == "moe_scratch") {
            in.push_back(axera_io(scratch.get(), scratch->vir, (uint32_t) d.bytes));
        } else if (n.size() > 2 && n[0] == 'k' && n[1] == 'v') {
            char * end = nullptr;
            const long index = strtol(n.c_str() + 2, &end, 10);
            if (!end || *end || index < 0 || (size_t) index >= kv.size()) {
                GGML_ABORT("axera minicpm5_moe: fused KV input %s is invalid\n", n.c_str());
            }
            in.push_back(axera_io(kv[(size_t) index].get(), kv[(size_t) index]->vir,
                                  (uint32_t) d.bytes));
        } else if (n.rfind("expert_", 0) == 0 && n.size() > 3 && n[n.size() - 3] == '_' &&
                   n[n.size() - 2] == 'g' && n.back() >= '0' && n.back() <= '3') {
            const int group = n.back() - '0';
            const int count = group < 3 ? 7 : 6;
            const size_t per_layer = d.bytes / (size_t) count;
            const size_t before = (size_t) std::min(group * 7, 27);
            const std::string base_name = n.substr(0, n.size() - 3);
            in.push_back(bank_full(base_name, before * per_layer, d.bytes));
        } else {
            in.push_back(bank_full(n, 0, d.bytes));
        }
    }
    out.reserve(k.desc->out.size());
    for (const io_desc & d : k.desc->out) {
        if (d.name == "logits") {
            if (d.bytes > head_out->size) {
                GGML_ABORT("axera minicpm5_moe: dec_loop28 logits %zu exceeds head buffer %zu\n",
                           d.bytes, head_out->size);
            }
            out.push_back(axera_io(head_out.get(), head_out->vir, (uint32_t) d.bytes));
            continue;
        }
        if (d.name.rfind("layer_out", 0) != 0) {
            GGML_ABORT("axera minicpm5_moe: dec_loop28 unexpected output %s\n", d.name.c_str());
        }
        char * end = nullptr;
        const long index = strtol(d.name.c_str() + strlen("layer_out"), &end, 10);
        const size_t row_b = (size_t) hidden * sizeof(ggml_bf16_t);
        if (!end || *end || index < 0 || index >= layers || d.bytes > row_b) {
            GGML_ABORT("axera minicpm5_moe: dec_loop28 bad layer output %s (%zu bytes)\n",
                       d.name.c_str(), d.bytes);
        }
        out.push_back(axera_io(dec_layers.get(),
                               (uint8_t *) dec_layers->vir + (size_t) index * row_b,
                               (uint32_t) d.bytes));
    }
    if (call_trace) {
        fprintf(stderr, "axera trace BEFORE role=dec_loop28 cell=%lld page=%lld row=%d in=%zu out=%zu\n",
                (long long) cell, (long long) (cell / PAGE), (int) (cell % PAGE), in.size(), out.size());
        fflush(stderr);
    }
    const auto t0 = std::chrono::steady_clock::now();
    k.run(in, out, "dec_loop28");
    if (call_trace) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "axera trace AFTER  role=dec_loop28 cell=%lld ok=1 ms=%.3f\n",
                (long long) cell, ms);
        fflush(stderr);
    }
    if (graph_row >= 0) {
        publish_row(0, graph_row, logits);
    }
}

void minicpm5_moe::copy_kv_prefill(int layer, int64_t cell, int rows) {
    if (rows <= 0) return;
    if (rows > PAGE) {
        GGML_ABORT("axera minicpm5_moe: KV prefill rows=%d exceeds page %d\n", rows, PAGE);
    }
    if (cell < 0 || cell % PAGE != 0) {
        GGML_ABORT("axera minicpm5_moe: KV prefill cell=%lld is not page aligned\n",
                   (long long) cell);
    }
    const int64_t page = cell / PAGE;
    if (page < 0 || page >= max_pages) {
        GGML_ABORT("axera minicpm5_moe: KV page %lld outside %d\n", (long long) page, max_pages);
    }
    const size_t row_b = (size_t) kv_heads * head_dim * sizeof(ggml_bf16_t);
    const size_t plane_b = (size_t) PAGE * row_b;
    invalidate_range(kv_page, kv_page->vir, 2 * plane_b);
    auto s = bank_slice("attn_cache",
                        (size_t) max_pages * 2 * PAGE * kv_heads * head_dim * sizeof(ggml_bf16_t),
                        layer);
    uint8_t * dst = s.p + (size_t) page * 2 * plane_b;
    memcpy(dst, (const uint8_t *) kv_page->vir, (size_t) rows * row_b);
    memcpy(dst + plane_b, (const uint8_t *) kv_page->vir + plane_b, (size_t) rows * row_b);
    flush_range(banks.at("attn_cache").cmm, dst, (size_t) rows * row_b);
    flush_range(banks.at("attn_cache").cmm, dst + plane_b, (size_t) rows * row_b);
}

void minicpm5_moe::copy_kv_decode(int layer, int64_t cell) {
    const int64_t page = cell / PAGE;
    const int row = (int) (cell % PAGE);
    if (page < 0 || page >= max_pages || row < 0 || row >= PAGE) {
        GGML_ABORT("axera minicpm5_moe: KV cell %lld outside the cache\n", (long long) cell);
    }
    invalidate_range(kv_cur, kv_cur->vir, kv_pair_b);
    const size_t row_b = (size_t) kv_heads * head_dim * sizeof(ggml_bf16_t);
    auto s = bank_slice("attn_cache",
                        (size_t) max_pages * 2 * PAGE * kv_heads * head_dim * sizeof(ggml_bf16_t),
                        layer);
    uint8_t * page0 = s.p + (size_t) page * 2 * PAGE * row_b;
    memcpy(page0 + (size_t) row * row_b, (const uint8_t *) kv_cur->vir, row_b);
    memcpy(page0 + (size_t) PAGE * row_b + (size_t) row * row_b,
           (const uint8_t *) kv_cur->vir + row_b, row_b);
    flush_range(banks.at("attn_cache").cmm, page0 + (size_t) row * row_b, row_b);
    flush_range(banks.at("attn_cache").cmm, page0 + (size_t) PAGE * row_b + (size_t) row * row_b, row_b);
}

void minicpm5_moe::publish_row(int local_row, int graph_row, ggml_tensor * logits) {
    if (local_row < 0 || local_row >= PAGE) {
        GGML_ABORT("axera minicpm5_moe: logits row %d outside page [0,%d)\n", local_row, PAGE);
    }
    if (graph_row < 0 || graph_row >= (int) logits->ne[1]) {
        GGML_ABORT("axera minicpm5_moe: graph logits row %d outside [0,%lld)\n",
                   graph_row, (long long) logits->ne[1]);
    }
    const size_t row_b = (size_t) vocab * sizeof(float);
    const size_t src_b = (size_t) vocab * sizeof(ggml_bf16_t);
    invalidate_range(head_out, (uint8_t *) head_out->vir + (size_t) local_row * src_b, src_b);
    const ggml_bf16_t * s = (const ggml_bf16_t *) head_out->vir + (size_t) local_row * vocab;
    float * d = (float *) ((char *) logits->data + (size_t) graph_row * logits->nb[1]);
    ggml_bf16_to_fp32_row(s, d, vocab);
    if (ggml_backend_buffer_is_axera(logits->buffer)) {
        auto * ctx = (ggml_backend_axera_buffer_context *) logits->buffer->context;
        ctx->flush(d, row_b);
        ctx->clean_p     = d;
        ctx->clean_n     = row_b;
        ctx->clean_epoch = axera_graph_epoch;
    }
}

void minicpm5_moe::prefill_group(int64_t c0, int rows, const int32_t * tokens,
                                 ggml_tensor * logits,
                                 const std::vector<std::pair<int, int>> & req) {
    if (c0 % PAGE != 0 || rows <= 0 || rows > MAX_GROUP_ROWS) {
        GGML_ABORT("axera minicpm5_moe: invalid prefill group c0=%lld rows=%d\n",
                   (long long) c0, rows);
    }
    if (c0 < 0 || c0 + rows > context || c0 + rows > (int64_t) kv_pages * PAGE) {
        GGML_ABORT("axera minicpm5_moe: prefill c0=%lld rows=%d exceeds %d allocated cells\n",
                   (long long) c0, rows, kv_pages * PAGE);
    }
    const int pages = (rows + PAGE - 1) / PAGE;
    if (pages <= 0 || pages > MAX_GROUP_PAGES) {
        GGML_ABORT("axera minicpm5_moe: prefill pages=%d outside [1,%d]\n", pages, MAX_GROUP_PAGES);
    }
    // paging_last[] is the length of the page preceding the current tile
    // page, not the current page's valid-row count.  Groups are page-aligned,
    // so every preceding page is full and the initial PAGE values stay valid;
    // a short final page is encoded by the query_len/valid-row handling above.
    if (std::getenv("GGML_AXERA_SCHED_TRACE")) {
        fprintf(stderr, "axera minicpm5_moe: prefill c0=%lld rows=%d pages=%d\n",
                (long long) c0, rows, pages);
    }
    // Zero only the rows this group can touch.  The switch kernel's short
    // tile executes exactly `pages` page bodies and never reads the tail.
    const size_t group_used_b = (size_t) pages * page_res_b;
    const size_t valid_b = (size_t) rows * hidden * sizeof(ggml_bf16_t);
    memset(res[0]->vir, 0, group_used_b);
    memset(res[1]->vir, 0, group_used_b);
    gather(tokens, rows, res[0], 0);
    if (valid_b < group_used_b) {
        flush_range(res[0], (uint8_t *) res[0]->vir + valid_b, group_used_b - valid_b);
    }
    flush_range(res[1], res[1]->vir, group_used_b);
    int cur = 0;
    for (int layer = 0; layer < layers; ++layer) {
        if (paged_prefill) {
            // One kernel call per layer per eight-page tile.  Each tile's
            // static page bodies publish K/V between pages, so page p+1 sees
            // page p's writes even across cores.  The last tile is zero
            // padded; later decode calls count only the valid cells.
            for (int off = 0; off < pages; off += PREFILL_TILE_PAGES) {
                const int tile = std::min(PREFILL_TILE_PAGES, pages - off);
                bind_prefill_pages(layer, cur, 2, tile,
                                   c0 / PAGE + off,
                                   (size_t) off * page_res_b,
                                   (size_t) off * page_res_b,
                                   "pre_attn_pages");
            }
        } else {
            for (int p = 0; p < pages; ++p) {
                const int page_valid = std::min(PAGE, rows - p * PAGE);
                set_paging(c0 + (int64_t) p * PAGE);
                // The released pre_attn hangs on the board when history == 0 (its
                // dynamic history Range is zero-trip).  Use the no-Range kernel
                // when the package provides it; keep the original for history > 0
                // and as a fallback when the role is absent.
                const bool nohist = cur_hist == 0 && man.has("pre_attn_nohist");
                run_role(nohist ? "pre_attn_nohist" : "pre_attn", layer, cur,
                         (size_t) p * page_res_b, 2, (size_t) p * page_res_b, page_valid);
                copy_kv_prefill(layer, c0 + (int64_t) p * PAGE, page_valid);
                (void) page_valid;
            }
        }
        const int next = 1 - cur;
        if (layer < n_dense) {
            for (int p = 0; p < pages; ++p) {
                run_role("pre_dense", layer, 2, (size_t) p * page_res_b, next,
                         (size_t) p * page_res_b, PAGE);
            }
        } else {
            const int cap = moe_tier_rows(rows);
            if (cap > rows) {
                const size_t tail_off = (size_t) rows * hidden * sizeof(ggml_bf16_t);
                const size_t tail_b   = (size_t) (cap - rows) * hidden * sizeof(ggml_bf16_t);
                memset((uint8_t *) res_mid->vir + tail_off, 0, tail_b);
                memset((uint8_t *) res[next]->vir + tail_off, 0, tail_b);
                flush_range(res_mid, (uint8_t *) res_mid->vir + tail_off, tail_b);
                flush_range(res[next], (uint8_t *) res[next]->vir + tail_off, tail_b);
            }
            set_valid(rows);
            const std::string role = "pre_moe_" + std::to_string(cap);
            run_role(role.c_str(), layer, 2, 0, next, 0, rows);
        }
        cur = next;
    }

    std::vector<int> head_pages;
    for (const auto & [local, graph_row] : req) {
        if (local < 0 || local >= rows) continue;
        const int page = local / PAGE;
        if (std::find(head_pages.begin(), head_pages.end(), page) == head_pages.end()) {
            head_pages.push_back(page);
        }
    }
    for (int page : head_pages) {
        run_role("pre_head", 0, cur, (size_t) page * page_res_b, -1, 0, PAGE);
        // head_out holds one page. Publish this page before the next call overwrites it.
        for (const auto & [local, graph_row] : req) {
            if (local < page * PAGE || local >= (page + 1) * PAGE) continue;
            publish_row(local % PAGE, graph_row, logits);
        }
    }
}

void minicpm5_moe::decode_row(int64_t cell, int32_t token, ggml_tensor * logits, int graph_row) {
    if (cell < 0 || cell >= context || cell >= (int64_t) kv_pages * PAGE) {
        GGML_ABORT("axera minicpm5_moe: decode cell=%lld outside %d allocated cells\n",
                   (long long) cell, kv_pages * PAGE);
    }
    if (graph_row >= (int) logits->ne[1]) {
        GGML_ABORT("axera minicpm5_moe: decode graph row %d outside [0,%lld)\n",
                   graph_row, (long long) logits->ne[1]);
    }
    if (std::getenv("GGML_AXERA_SCHED_TRACE")) {
        fprintf(stderr, "axera minicpm5_moe: decode cell=%lld%s\n", (long long) cell,
                fused_decode ? " fused" : " layered");
    }
    memset(res[0]->vir, 0, hidden * sizeof(ggml_bf16_t));
    gather(&token, 1, res[0], 0);
    if (fused_decode) {
        run_fused_decode(cell, logits, graph_row);
        return;
    }
    set_paging(cell);
    int cur = 0;
    for (int layer = 0; layer < layers; ++layer) {
        run_role("dec_attn", layer, cur, 0, 2, 0, 1);
        copy_kv_decode(layer, cell);
        const int next = 1 - cur;
        if (layer < n_dense) {
            run_role("dec_dense", layer, 2, 0, next, 0, 1);
        } else {
            set_valid(1);
            run_role("dec_moe", layer, 2, 0, next, 0, 1);
        }
        cur = next;
    }
    if (graph_row >= 0) {
        run_role("dec_head", 0, cur, 0, -1, 0, 1);
        publish_row(0, graph_row, logits);
    }
}

ggml_status minicpm5_moe::compute(ggml_cgraph * g) {
    const auto & t = names.of(g);
    ggml_tensor * logits = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    ggml_tensor * inp_tokens = names.find("inp_tokens");
    if (!logits || !inp_pos || !inp_tokens) {
        GGML_LOG_ERROR("axera minicpm5_moe: graph has no result_output/inp_pos/inp_tokens (-ngl 99?)\n");
        return GGML_STATUS_FAILED;
    }
    const ggml_tensor * anchor = t.at("blk.0.attn_norm.weight");
    if (!inited || anchor->data != bound) {
        init(t);
        bound = anchor->data;
    }
    if (logits->type != GGML_TYPE_F32 || logits->ne[0] != vocab || inp_tokens->type != GGML_TYPE_I32) {
        GGML_ABORT("axera minicpm5_moe: unexpected logits/token types\n");
    }
    const int T = (int) inp_tokens->ne[0];
    if (T <= 0) {
        GGML_ABORT("axera minicpm5_moe: empty batch\n");
    }
    const int32_t * tokens = (const int32_t *) inp_tokens->data;
    std::vector<int32_t> pos((size_t) T);
    const int32_t * gp = (const int32_t *) inp_pos->data;
    if (inp_pos->ne[0] == T) {
        memcpy(pos.data(), gp, (size_t) T * sizeof(int32_t));
    } else if (inp_pos->ne[0] == 4 * (int64_t) T) {
        for (int i = 0; i < T; ++i) pos[(size_t) i] = gp[i];
    } else {
        GGML_ABORT("axera minicpm5_moe: inp_pos has %lld elements for %d tokens\n",
                   (long long) inp_pos->ne[0], T);
    }
    for (int i = 1; i < T; ++i) {
        if (pos[(size_t) i] != pos[0] + i) {
            GGML_LOG_ERROR("axera minicpm5_moe: non-consecutive batch positions\n");
            return GGML_STATUS_FAILED;
        }
    }
    const int64_t c0 = pos[0];
    if (c0 < 0 || c0 + T > context) {
        GGML_LOG_ERROR("axera minicpm5_moe: batch %lld + %d exceeds context %d\n",
                       (long long) c0, T, context);
        return GGML_STATUS_FAILED;
    }
    if (std::getenv("GGML_AXERA_SCHED_TRACE")) {
        fprintf(stderr, "axera minicpm5_moe: graph tokens=%d c0=%lld\n", T, (long long) c0);
    }

    const int n_out = (int) logits->ne[1];
    std::vector<int32_t> out_rows((size_t) n_out);
    llm_out_rows(g, names, n_out, T, out_rows);
    std::vector<int> row_to_out((size_t) T, -1);
    for (int i = 0; i < n_out; ++i) {
        const int r = out_rows[(size_t) i];
        if (r >= 0 && r < T) row_to_out[(size_t) r] = i;
    }

    int done = 0;
    int64_t cell = c0;
    auto publish_decode = [&](int batch_row) {
        return row_to_out[(size_t) batch_row];
    };
    if (T == 1 && cell > 0) {
        decode_row(cell, tokens[0], logits, publish_decode(0));
        done = 1;
        ++cell;
    }
    while (done < T && (cell % PAGE) != 0) {
        decode_row(cell, tokens[done], logits, publish_decode(done));
        ++done;
        ++cell;
    }
    while (T - done >= PAGE) {
        const int full_pages = std::min(MAX_GROUP_PAGES, (T - done) / PAGE);
        const int rows = full_pages * PAGE;
        std::vector<std::pair<int, int>> req;
        for (int r = 0; r < rows; ++r) {
            const int out = row_to_out[(size_t) (done + r)];
            if (out >= 0) req.push_back({ r, out });
        }
        prefill_group(cell, rows, tokens + done, logits, req);
        done += rows;
        cell  += rows;
    }
    if (done < T) {
        const int rows = T - done;
        std::vector<std::pair<int, int>> req;
        for (int r = 0; r < rows; ++r) {
            const int out = row_to_out[(size_t) (done + r)];
            if (out >= 0) req.push_back({ r, out });
        }
        prefill_group(cell, rows, tokens + done, logits, req);
        done += rows;
        cell  += rows;
    }
    if (done != T || cell != c0 + T) {
        GGML_ABORT("axera minicpm5_moe: scheduled %d of %d rows\n", done, T);
    }
    output_head::after(g, names);
    return GGML_STATUS_SUCCESS;
}

}  // namespace

std::shared_ptr<model> make_minicpm5_moe(const manifest & m) {
    return std::make_shared<minicpm5_moe>(m);
}

}  // namespace axera

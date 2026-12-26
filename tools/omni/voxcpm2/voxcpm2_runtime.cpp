#include "voxcpm2_runtime.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "gguf.h"
#include "log.h"

#define GGML_KQ_MASK_PAD 256

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#if defined(VOXCPM2_HAVE_AXERA)
#include "ggml-axera/models/voxcpm2/vox_acoustic.h"
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

constexpr int   kAudioStartToken       = 101;
constexpr int   kRefAudioStartToken    = 103;
constexpr int   kRefAudioEndToken      = 104;
constexpr float kDefaultEmbeddingScale = 12.0f;

// Environment-gated coarse stage timing for the packaged benchmark.  It is a
// diagnostic only: no code path or numerical result depends on it.
struct VoxStageProf {
    bool   enabled = false;
    double start_ms = 0.0;
    double prefill_ms = 0.0;
    double encode_ms = 0.0;
    double base_ms = 0.0;
    double front_ms = 0.0;
    double front_dit_ms = 0.0;
    double front_locenc_ms = 0.0;
    double front_stop_ms = 0.0;
    double fsq_ms = 0.0;
    double fusion_ms = 0.0;
    double post_ms = 0.0;
    double residual_ms = 0.0;
    double vae_ms = 0.0;
    double first_ms = -1.0;
    int    steps = 0;
    // Prefill sub-buckets (the prefill total alone hid the per-token ResidualLM
    // loop, which dominates short requests).
    double prefill_base_ms = 0.0;
    double prefill_embed_ms = 0.0;
    double prefill_res_ms = 0.0;
};

static VoxStageProf g_prof;

static double vox_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void vox_prof_begin() {
    const char * env = std::getenv("VOXCPM2_PROF");
    g_prof = VoxStageProf{};
    g_prof.enabled = env != nullptr && env[0] != '\0' && env[0] != '0';
    g_prof.start_ms = vox_now_ms();
}

static void vox_prof_report(const char * mode) {
    if (!g_prof.enabled) {
        return;
    }
    const double total_ms = vox_now_ms() - g_prof.start_ms;
    LOG_INF("VOXPROF mode=%s total_ms=%.3f prefill_ms=%.3f encode_ms=%.3f base_ms=%.3f "
            "front_ms=%.3f front_dit_ms=%.3f front_locenc_ms=%.3f front_stop_ms=%.3f "
            "fsq_ms=%.3f fusion_ms=%.3f post_ms=%.3f residual_ms=%.3f vae_ms=%.3f "
            "steps=%d first_ms=%.3f prefill_base_ms=%.3f prefill_res_ms=%.3f prefill_embed_ms=%.3f\n",
            mode, total_ms, g_prof.prefill_ms, g_prof.encode_ms, g_prof.base_ms, g_prof.front_ms,
            g_prof.front_dit_ms, g_prof.front_locenc_ms, g_prof.front_stop_ms,
            g_prof.fsq_ms, g_prof.fusion_ms, g_prof.post_ms, g_prof.residual_ms, g_prof.vae_ms,
            g_prof.steps, g_prof.first_ms >= 0.0 ? g_prof.first_ms : total_ms,
            g_prof.prefill_base_ms, g_prof.prefill_res_ms, g_prof.prefill_embed_ms);
}

struct VoxProfScope {
    double * slot;
    double   start;
    explicit VoxProfScope(double * s) : slot(s), start(g_prof.enabled ? vox_now_ms() : 0.0) {}
    ~VoxProfScope() {
        if (g_prof.enabled) {
            *slot += vox_now_ms() - start;
        }
    }
};

struct VoxProfReport {
    const char * mode;
    ~VoxProfReport() { vox_prof_report(mode); }
};

// Graph context sizes (mem_size in no_alloc mode: tensor metadata only, not activation data).
// Actual data buffers are allocated separately via ggml_backend_alloc_ctx_tensors / ggml_gallocr.
// Values are over-provisioned with safe margins; mem_size does not consume physical memory.
constexpr size_t kSmallGraphMem  = 32ull * 1024ull * 1024ull;   // simple projections (matmul + bias): ~50 nodes
constexpr size_t kMediumGraphMem = 128ull * 1024ull * 1024ull;  // ResidualLM forward / FSQ:      ~1-3K nodes
constexpr size_t kLargeGraphMem  = 512ull * 1024ull * 1024ull;  // CFM 10-step / AudioVAE decode: ~4.5K nodes

// Graph node count limits (ggml_new_graph_custom capacity). Upper bounds only; not pre-allocated.
constexpr size_t kSmallGraphNodes  = 8192;    // simple projections
constexpr size_t kMediumGraphNodes = 65536;   // 8-layer transformer / FSQ
constexpr size_t kLargeGraphNodes  = 262144;  // 10-step CFM (4462 nodes observed) + AudioVAE

struct GgmlContextGuard {
    ggml_context * ctx = nullptr;

    explicit GgmlContextGuard(size_t mem_size, bool no_alloc = true) {
        ggml_init_params params{};
        params.mem_size   = mem_size;
        params.mem_buffer = nullptr;
        params.no_alloc   = no_alloc;
        ctx               = ggml_init(params);
    }

    ~GgmlContextGuard() {
        if (ctx) {
            ggml_free(ctx);
        }
    }

    ggml_context * get() const { return ctx; }
};

struct BackendBufferGuard {
    ggml_backend_buffer_t buffer = nullptr;

    explicit BackendBufferGuard(ggml_backend_buffer_t buf) : buffer(buf) {}

    ~BackendBufferGuard() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
    }
};

// Build (once per key) a small graph and keep its context/buffer alive so the
// following calls only set inputs and run it.  The builder must fill cg.out.
template <typename Build>
static bool vox_cached_graph(VoxCachedGraph & cg, int key, ggml_backend_t backend, size_t mem_size,
                             int max_nodes, Build build) {
    if (cg.graph && cg.key == key) {
        return true;
    }
    cg.reset();
    ggml_init_params params{};
    params.mem_size   = mem_size;
    params.mem_buffer = nullptr;
    params.no_alloc   = true;
    cg.ctx            = ggml_init(params);
    if (!cg.ctx) {
        return false;
    }
    build(cg.ctx, cg);
    if (!cg.out) {
        cg.reset();
        return false;
    }
    cg.graph = ggml_new_graph_custom(cg.ctx, max_nodes, false);
    ggml_set_output(cg.out);
    ggml_build_forward_expand(cg.graph, cg.out);
    cg.buffer = ggml_backend_alloc_ctx_tensors(cg.ctx, backend);
    if (!cg.buffer) {
        cg.reset();
        return false;
    }
    cg.key = key;
    return true;
}

static std::vector<float> tensor_to_vector(ggml_tensor * tensor) {
    std::vector<float> out(static_cast<size_t>(ggml_nelements(tensor)));
    ggml_backend_tensor_get(tensor, out.data(), 0, out.size() * sizeof(float));
    return out;
}

static void trace_dump(const std::string & name, const std::vector<float> & data) {
    const char * dir = std::getenv("VOXCPM2_TRACE_DIR");
    if (dir == nullptr || dir[0] == '\0') {
        return;
    }
    std::ofstream file(std::string(dir) + "/" + name + ".f32", std::ios::binary);
    file.write(reinterpret_cast<const char *>(data.data()),
               static_cast<std::streamsize>(data.size() * sizeof(float)));
}

static void trace_dump_i32(const std::string & name, const std::vector<int32_t> & data) {
    const char * dir = std::getenv("VOXCPM2_TRACE_DIR");
    if (dir == nullptr || dir[0] == '\0') {
        return;
    }
    std::ofstream file(std::string(dir) + "/" + name + ".i32", std::ios::binary);
    file.write(reinterpret_cast<const char *>(data.data()),
               static_cast<std::streamsize>(data.size() * sizeof(int32_t)));
}

static bool write_f32_file(const std::string & path, const std::vector<float> & data) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    file.write(reinterpret_cast<const char *>(data.data()),
               static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(file);
}

static bool read_f32_file(const std::string & path, std::vector<float> & out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    if (size <= 0 || size % static_cast<std::streamoff>(sizeof(float)) != 0) {
        return false;
    }
    file.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(size) / sizeof(float));
    file.read(reinterpret_cast<char *>(out.data()), size);
    return static_cast<bool>(file);
}

static std::vector<float> make_causal_mask(int n_tokens) {
    const int   padded  = GGML_PAD(n_tokens, GGML_KQ_MASK_PAD);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    std::vector<float> mask(static_cast<size_t>(n_tokens) * static_cast<size_t>(padded), neg_inf);
    for (int q = 0; q < n_tokens; ++q) {
        for (int k = 0; k <= q; ++k) {
            mask[static_cast<size_t>(k) + static_cast<size_t>(q) * static_cast<size_t>(n_tokens)] = 0.0f;
        }
    }
    return mask;
}

static void copy_token(const std::vector<float> & src, int hidden, int token_idx, std::vector<float> & dst) {
    dst.resize(static_cast<size_t>(hidden));
    std::copy_n(src.data() + static_cast<size_t>(token_idx) * static_cast<size_t>(hidden), static_cast<size_t>(hidden),
                dst.data());
}

static bool read_embedding_scale(const std::string & path, float & scale) {
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        return false;
    }

    const char * keys[] = {
        "minicpm4.embedding_scale",
        "minicpm.embedding_scale",
        "llama.embedding_scale",
    };
    bool ok = false;
    for (const char * key : keys) {
        const int64_t id = gguf_find_key(ctx, key);
        if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32) {
            scale = gguf_get_val_f32(ctx, id);
            ok    = true;
            break;
        }
    }

    gguf_free(ctx);
    if (meta) {
        ggml_free(meta);
    }
    return ok;
}

static bool read_gguf_string(const std::string & path, const char * key, std::string & value) {
    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        return false;
    }

    bool          ok = false;
    const int64_t id = gguf_find_key(ctx, key);
    if (id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING) {
        value = gguf_get_val_str(ctx, id);
        ok    = true;
    }

    gguf_free(ctx);
    if (meta) {
        ggml_free(meta);
    }
    return ok;
}

static bool finite_vector(const std::vector<float> & data) {
    return std::all_of(data.begin(), data.end(), [](float v) { return std::isfinite(v); });
}

static std::vector<float> resample_mono_linear(const std::vector<float> & input, int source_rate, int target_rate) {
    if (input.empty() || source_rate <= 0 || target_rate <= 0 || source_rate == target_rate) {
        return input;
    }
    if (input.size() == 1) {
        return input;
    }

    const double ratio = static_cast<double>(target_rate) / static_cast<double>(source_rate);
    const size_t n_out = std::max<size_t>(1, static_cast<size_t>(std::ceil(static_cast<double>(input.size()) * ratio)));
    std::vector<float> output(n_out, 0.0f);
    const double       src_step = static_cast<double>(source_rate) / static_cast<double>(target_rate);
    for (size_t i = 0; i < n_out; ++i) {
        const double src_pos = static_cast<double>(i) * src_step;
        const size_t i0      = std::min(static_cast<size_t>(src_pos), input.size() - 1);
        const size_t i1      = std::min(i0 + 1, input.size() - 1);
        const float  frac    = static_cast<float>(src_pos - static_cast<double>(i0));
        output[i]            = input[i0] + (input[i1] - input[i0]) * frac;
    }
    return output;
}

static std::string remove_spm_space_marker(std::string text) {
    static const std::string marker = "\xE2\x96\x81";
    size_t                   pos    = 0;
    while ((pos = text.find(marker, pos)) != std::string::npos) {
        text.erase(pos, marker.size());
    }
    return text;
}

static bool utf8_to_codepoints(const std::string & text, std::vector<char32_t> & out) {
    out.clear();
    for (size_t i = 0; i < text.size();) {
        const unsigned char c  = static_cast<unsigned char>(text[i]);
        char32_t            cp = 0;
        size_t              n  = 0;
        if (c < 0x80) {
            cp = c;
            n  = 1;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F;
            n  = 2;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F;
            n  = 3;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07;
            n  = 4;
        } else {
            return false;
        }
        if (i + n > text.size()) {
            return false;
        }
        for (size_t j = 1; j < n; ++j) {
            const unsigned char cc = static_cast<unsigned char>(text[i + j]);
            if ((cc & 0xC0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        out.push_back(cp);
        i += n;
    }
    return true;
}

static std::string utf8_from_codepoint(char32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

static bool is_cjk_codepoint(char32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF);
}

}  // namespace

VoxCPM2TokenEmbeddingTable::~VoxCPM2TokenEmbeddingTable() {
    free();
}

bool VoxCPM2TokenEmbeddingTable::load(const std::string & gguf_path) {
    free();

    ggml_context *   meta = nullptr;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx      = &meta;

    gguf_context * ctx_gguf = gguf_init_from_file(gguf_path.c_str(), params);
    if (!ctx_gguf || !meta) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: failed to open GGUF: %s\n", gguf_path.c_str());
        if (ctx_gguf) {
            gguf_free(ctx_gguf);
        }
        if (meta) {
            ggml_free(meta);
        }
        return false;
    }

    const int64_t tensor_id = gguf_find_tensor(ctx_gguf, "token_embd.weight");
    if (tensor_id < 0) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: token_embd.weight not found in %s\n", gguf_path.c_str());
        gguf_free(ctx_gguf);
        ggml_free(meta);
        return false;
    }

    ggml_tensor * tensor = ggml_get_tensor(meta, "token_embd.weight");
    if (!tensor || ggml_n_dims(tensor) < 2) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: invalid token_embd.weight metadata\n");
        gguf_free(ctx_gguf);
        ggml_free(meta);
        return false;
    }

    path        = gguf_path;
    type        = tensor->type;
    n_embd      = static_cast<int>(tensor->ne[0]);
    n_vocab     = static_cast<int>(tensor->ne[1]);
    row_bytes   = ggml_row_size(type, n_embd);
    data_offset = gguf_get_data_offset(ctx_gguf) + gguf_get_tensor_offset(ctx_gguf, tensor_id);

    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (type != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: unsupported token embedding type %s\n", ggml_type_name(type));
        free();
        gguf_free(ctx_gguf);
        ggml_free(meta);
        return false;
    }

    LOG_INF("VoxCPM2TokenEmbeddingTable: loaded metadata vocab=%d embd=%d type=%s\n", n_vocab, n_embd,
            ggml_type_name(type));

    const size_t table_bytes = row_bytes * static_cast<size_t>(n_vocab);
    bool         mapped_ok   = false;
#if defined(__linux__)
    {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st{};
            if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= data_offset + table_bytes) {
                const size_t fsize = static_cast<size_t>(st.st_size);
                void *       base  = mmap(nullptr, fsize, PROT_READ, MAP_SHARED, fd, 0);
                if (base != MAP_FAILED) {
                    mapped_base = base;
                    mapped_size = fsize;
                    mapped_ok   = true;
                    LOG_INF("VoxCPM2TokenEmbeddingTable: mapped %.1f MiB read-only\n", table_bytes / 1048576.0);
                }
            }
            close(fd);
        }
    }
#endif
    if (!mapped_ok) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            LOG_ERR("VoxCPM2TokenEmbeddingTable: failed to open %s for preload\n", path.c_str());
            free();
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        in.seekg(static_cast<std::streamoff>(data_offset), std::ios::beg);
        table_data.resize(table_bytes);
        in.read(reinterpret_cast<char *>(table_data.data()), static_cast<std::streamsize>(table_bytes));
        if (!in) {
            LOG_ERR("VoxCPM2TokenEmbeddingTable: failed to preload %zu bytes from %s\n", table_bytes, path.c_str());
            table_data.clear();
            free();
            gguf_free(ctx_gguf);
            ggml_free(meta);
            return false;
        }
        LOG_INF("VoxCPM2TokenEmbeddingTable: preloaded %.1f MiB\n", table_bytes / 1048576.0);
    }

    gguf_free(ctx_gguf);
    ggml_free(meta);
    return true;
}

bool VoxCPM2TokenEmbeddingTable::embedding_for_token(int32_t token_id, std::vector<float> & dst) const {
    if (path.empty() || n_embd <= 0 || n_vocab <= 0 || row_bytes == 0) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: table is not loaded\n");
        return false;
    }
    if (token_id < 0 || token_id >= n_vocab) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: token id %d out of range [0, %d)\n", token_id, n_vocab);
        return false;
    }

    const uint8_t * row = nullptr;
    if (mapped_base != nullptr) {
        row = static_cast<const uint8_t *>(mapped_base) + data_offset + static_cast<size_t>(token_id) * row_bytes;
    } else if (table_data.size() == row_bytes * static_cast<size_t>(n_vocab)) {
        row = table_data.data() + static_cast<size_t>(token_id) * row_bytes;
    } else {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: table is not loaded\n");
        return false;
    }
    dst.resize(static_cast<size_t>(n_embd));
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst.data(), row, dst.size() * sizeof(float));
        return true;
    }

    const ggml_type_traits * traits = ggml_get_type_traits(type);
    if (!traits || !traits->to_float) {
        LOG_ERR("VoxCPM2TokenEmbeddingTable: unsupported token embedding type %s\n", ggml_type_name(type));
        return false;
    }
    traits->to_float(row, dst.data(), n_embd);
    return true;
}

void VoxCPM2TokenEmbeddingTable::free() {
#if defined(__linux__)
    if (mapped_base) {
        munmap(mapped_base, mapped_size);
        mapped_base = nullptr;
        mapped_size = 0;
    }
#endif
    table_data.clear();
    table_data.shrink_to_fit();
    path.clear();
    data_offset = 0;
    row_bytes   = 0;
    n_embd      = 0;
    n_vocab     = 0;
    type        = GGML_TYPE_COUNT;
}

VoxCPM2ResidualLM::~VoxCPM2ResidualLM() {
    free();
}

bool VoxCPM2ResidualLM::init_from_gguf(const std::string & path, ggml_backend_t backend_in) {
    free();
    if (!backend_in) {
        LOG_ERR("VoxCPM2ResidualLM: backend is null\n");
        return false;
    }
    backend = backend_in;

    store = std::make_unique<VoxCPM2GGUFWeightStore>();
    if (!store->load(path, backend, { "residual_lm." })) {
        free();
        return false;
    }

    store->get_u32("voxcpm.residual_lm.n_layer", config.n_layer);
    store->get_u32("voxcpm.residual_lm.n_embd", config.hidden_size);
    config.n_heads        = 16;
    config.n_kv_heads     = 2;
    config.head_dim       = config.hidden_size / config.n_heads;
    config.max_length     = 32768;
    config.use_flash_attn = false;

    // Read no_rope from GGUF metadata; default to false for v0.5/v1.5 models
    bool no_rope = false;
    store->get_bool("voxcpm.residual_lm.no_rope", no_rope);
    config.no_rope = no_rope;

    if (!voxcpm2_bind_transformer_weights(store->tensors, "residual_lm", config, weights)) {
        free();
        return false;
    }

    // Defer the 512 MiB CPU F32 KV cache until CPU ResidualLM is actually executed;
    // when running on the AXERA NPU, ResidualLM keeps its KV cache in CMM.
    LOG_INF("VoxCPM2ResidualLM: loaded layers=%d hidden=%d heads=%d kv_heads=%d kv_cache=%d (lazy)\n", config.n_layer,
            config.hidden_size, config.n_heads, config.n_kv_heads, config.max_length);
    return true;
}

bool VoxCPM2ResidualLM::ensure_kv_cache() {
    if (!kv_cache.k_caches.empty()) {
        return true;
    }
    if (!kv_cache.init(config.n_layer, config.n_kv_heads, config.max_length, config.head_dim, backend)) {
        LOG_ERR("VoxCPM2ResidualLM: failed to initialize KV cache\n");
        return false;
    }
    return true;
}

std::vector<float> VoxCPM2ResidualLM::forward(const std::vector<float> & input, int seq_len) const {
    if (!backend || seq_len <= 0 || config.hidden_size <= 0 ||
        input.size() != static_cast<size_t>(config.hidden_size) * static_cast<size_t>(seq_len)) {
        LOG_ERR("VoxCPM2ResidualLM::forward: invalid input\n");
        return {};
    }

    GgmlContextGuard ctx_guard(kMediumGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        LOG_ERR("VoxCPM2ResidualLM::forward: failed to create context\n");
        return {};
    }

    ggml_tensor * input_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.hidden_size, seq_len);
    ggml_set_input(input_t);
    ggml_tensor * mask_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, seq_len, GGML_PAD(seq_len, GGML_KQ_MASK_PAD));
    ggml_set_input(mask_t);

    ggml_tensor * output = voxcpm2_transformer_forward(ctx, config, weights, input_t, nullptr, mask_t);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kMediumGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        LOG_ERR("VoxCPM2ResidualLM::forward: failed to allocate graph tensors\n");
        return {};
    }

    const std::vector<float> mask = make_causal_mask(seq_len);
    ggml_backend_tensor_set(input_t, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(mask_t, mask.data(), 0, mask.size() * sizeof(float));

    const enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("VoxCPM2ResidualLM::forward: graph compute failed with status %d\n", static_cast<int>(status));
        return {};
    }

    return tensor_to_vector(output);
}

std::vector<float> VoxCPM2ResidualLM::forward_last(const std::vector<float> & input, int seq_len) const {
    std::vector<float> all = forward(input, seq_len);
    if (all.empty()) {
        return {};
    }
    std::vector<float> last;
    copy_token(all, config.hidden_size, seq_len - 1, last);
    return last;
}

std::vector<float> VoxCPM2ResidualLM::prefill_kv(const std::vector<float> & input, int seq_len) {
    if (!backend || seq_len <= 0 || config.hidden_size <= 0 ||
        input.size() != static_cast<size_t>(config.hidden_size) * static_cast<size_t>(seq_len)) {
        LOG_ERR("VoxCPM2ResidualLM::prefill_kv: invalid input\n");
        return {};
    }

    if (!ensure_kv_cache()) {
        return {};
    }
    kv_cache.clear();

    GgmlContextGuard ctx_guard(kMediumGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * input_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, config.hidden_size, seq_len);
    ggml_set_input(input_t);

    // Build the prefill causal mask explicitly and pass it in. (Previously the
    // mask was created as a leaf input *inside* attention_forward_kv and the
    // runtime tried to locate it by scanning graph op-nodes — but leaf inputs
    // are not op-nodes, so the scan matched 0 tensors and the softmax ran with
    // an uninitialized mask, corrupting the prefill output and the cached K/V.)
    ggml_tensor * mask_t = nullptr;
    if (seq_len > 1) {
        mask_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, seq_len, GGML_PAD(seq_len, GGML_KQ_MASK_PAD));
        ggml_set_input(mask_t);
    }

    std::vector<ggml_tensor *> cache_writes;
    ggml_tensor * output =
        voxcpm2_transformer_forward_prefill(ctx, config, weights, input_t, seq_len, kv_cache, mask_t, &cache_writes);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kMediumGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    // Add KV cache writes as independent graph roots so they execute without
    // feeding into (and thus perturbing) the attention output value.
    for (ggml_tensor * w : cache_writes) {
        ggml_build_forward_expand(graph, w);
    }

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(input_t, input.data(), 0, input.size() * sizeof(float));
    if (mask_t) {
        const std::vector<float> mask = make_causal_mask(seq_len);
        ggml_backend_tensor_set(mask_t, mask.data(), 0, mask.size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }

    std::vector<float> all = tensor_to_vector(output);
    std::vector<float> last;
    copy_token(all, config.hidden_size, seq_len - 1, last);
    return last;
}

std::vector<float> VoxCPM2ResidualLM::forward_step(const std::vector<float> & input_1d, int position) {
    if (!backend || config.hidden_size <= 0 || input_1d.size() != static_cast<size_t>(config.hidden_size)) {
        LOG_ERR("VoxCPM2ResidualLM::forward_step: invalid input\n");
        return {};
    }
    if (!ensure_kv_cache()) {
        return {};
    }

    GgmlContextGuard ctx_guard(kMediumGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * input_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, config.hidden_size);
    ggml_set_input(input_t);

    std::vector<ggml_tensor *> cache_writes;
    ggml_tensor * output =
        voxcpm2_transformer_forward_step(ctx, config, weights, input_t, position, kv_cache, &cache_writes);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kMediumGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    // Add KV cache writes as independent graph roots so the current token's K/V
    // is committed to the cache without perturbing the decode output value.
    for (ggml_tensor * w : cache_writes) {
        ggml_build_forward_expand(graph, w);
    }

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(input_t, input_1d.data(), 0, input_1d.size() * sizeof(float));

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }

    return tensor_to_vector(output);
}

void VoxCPM2ResidualLM::clear_kv() {
    if (!kv_cache.k_caches.empty()) {
        kv_cache.clear();
    }
}

void VoxCPM2ResidualLM::free() {
    kv_cache.free();
    store.reset();
    weights = {};
    config  = {};
    backend = nullptr;
}

void VoxCPM2Runtime::CachedDecodeFrontHalfGraph::free_graph() {
    if (galloc) {
        ggml_gallocr_free(galloc);
        galloc = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    graph            = nullptr;
    noise_input      = nullptr;
    lm_input         = nullptr;
    res_input        = nullptr;
    cond_input       = nullptr;
    patch_output     = nullptr;
    embed_output     = nullptr;
    stop_output      = nullptr;
    cached_timesteps = 0;
    cached_cfg       = 0.0f;
}

VoxCPM2Runtime::VoxCPM2Runtime() : rng(0) {}

VoxCPM2Runtime::~VoxCPM2Runtime() {
    free();
}

bool VoxCPM2Runtime::fail(const std::string & message) {
    last_error_msg = message;
    LOG_ERR("VoxCPM2Runtime: %s\n", message.c_str());
    return false;
}

void VoxCPM2Runtime::clear_error() {
    last_error_msg.clear();
}

bool VoxCPM2Runtime::init(const std::string & base_lm_path,
                          const std::string & acoustic_path,
                          int                 n_gpu_layers,
                          bool                use_gpu_backend) {
    free();
    clear_error();

    ggml_backend_load_all();

    // The acoustic components are still CPU graphs. Do not let a registered accelerator backend claim them before
    // their kernels exist; the BaseLM reaches the accelerator through llama.cpp's own backend.
    (void) use_gpu_backend;
    backend = ggml_backend_init_by_name("cpu", nullptr);
    if (!backend) {
        return fail("failed to initialize ggml backend");
    }

    LOG_INF("VoxCPM2Runtime: custom component backend=%s\n", ggml_backend_name(backend));

    int base_layers = n_gpu_layers;
    if (const char * e = std::getenv("VOXCPM2_BASE_CPU"); e && e[0] != '\0' && e[0] != '0') {
        base_layers = 0;
    }
    if (!base_lm.init(base_lm_path, base_layers)) {
        return fail("failed to initialize BaseLM");
    }
    if (!token_embeddings.load(base_lm_path)) {
        return fail("failed to load BaseLM token embeddings");
    }
    if (token_embeddings.n_embd != base_lm.n_embd) {
        return fail("token embedding size does not match BaseLM hidden size");
    }
    if (!build_text_tokenizer_metadata(base_lm_path)) {
        return fail("failed to initialize text tokenizer metadata");
    }

    embedding_scale = kDefaultEmbeddingScale;
    if (!read_embedding_scale(base_lm_path, embedding_scale)) {
        LOG_WRN("VoxCPM2Runtime: embedding_scale metadata missing, using %.3f\n", embedding_scale);
    }

    if (!fsq.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize FSQ");
    }
    if (!residual_lm.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize ResidualLM");
    }
    if (!loc_enc.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize LocEnc");
    }
    if (!loc_dit.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize LocDiT");
    }
    if (!projections.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize projections");
    }
    if (!stop_predictor.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize stop predictor");
    }
    if (!audio_vae.init_from_gguf(acoustic_path, backend)) {
        return fail("failed to initialize AudioVAE");
    }
#if defined(VOXCPM2_HAVE_AXERA)
    {
        const char * npu_env = std::getenv("VOXCPM2_ACOUSTIC_NPU");
        const bool   want_npu = npu_env == nullptr || (npu_env[0] != '\0' && npu_env[0] != '0');
        if (want_npu && loc_dit.store && loc_enc.store && audio_vae.store && projections.store) {
            std::map<std::string, ggml_tensor *> tensors;
            for (const auto * store : { loc_dit.store.get(), loc_enc.store.get(), audio_vae.store.get(),
                                        projections.store.get(), residual_lm.store.get(),
                                        stop_predictor.store.get() }) {
                for (const auto & kv : store->tensors) {
                    tensors[kv.first] = kv.second;
                }
            }
            // FSQ keeps its four tensors directly instead of a weight store.
            tensors["fsq.in_proj.weight"]  = fsq.weights.in_proj_weight;
            tensors["fsq.in_proj.bias"]    = fsq.weights.in_proj_bias;
            tensors["fsq.out_proj.weight"] = fsq.weights.out_proj_weight;
            tensors["fsq.out_proj.bias"]   = fsq.weights.out_proj_bias;
            std::vector<float> factors;
            if (!loc_dit.store->get_f32_array("voxcpm.rope.long_factor", factors)) {
                LOG_WRN("VoxCPM2Runtime: rope factors missing; acoustic NPU disabled\n");
            } else {
                std::string err;
                acoustic_npu = axera::vox_acoustic_open(tensors, factors, &err);
                if (!acoustic_npu) {
                    LOG_ERR("VoxCPM2Runtime: acoustic NPU unavailable: %s\n", err.c_str());
                    if (npu_env != nullptr) {
                        return fail("acoustic NPU requested but unavailable: " + err);
                    }
                } else {
                    LOG_INF("VoxCPM2Runtime: acoustic NPU enabled (dit + locenc + audiovae)\n");
                    // Drop host file pages for weight stores already copied into NPU CMM.
                    for (const auto * store : { loc_dit.store.get(), loc_enc.store.get(), audio_vae.store.get(),
                                                projections.store.get(), residual_lm.store.get(),
                                                stop_predictor.store.get() }) {
                        if (store) {
                            store->drop_mapped();
                        }
                    }
#if defined(__GLIBC__)
                    malloc_trim(0);
#endif
                }
            }
        }
    }
#endif

    cfm_solver.config.cfg_rate = loc_dit.config.cfg_rate;
    rng.seed(0);

    is_initialized = true;
    reset_state();

    // llama.cpp uploads the BaseLM's NPU weight banks on the first graph
    // compute, not while the model is loaded.  Do that here so the first real
    // request does not pay a multi-second surprise; run one short prefill and
    // throw its state away.  VOXCPM2_WARMUP=0 skips it.
    const char * warm = std::getenv("VOXCPM2_WARMUP");
    if (warm == nullptr || warm[0] == '\0' || warm[0] != '0') {
        const double t0 = vox_now_ms();
        std::vector<int32_t> warm_tokens{0};
        if (!prefill_tokens(warm_tokens)) {
            LOG_WRN("VoxCPM2Runtime: warmup prefill failed: %s\n", last_error_msg.c_str());
            clear_error();
        }
        reset_state();
        LOG_INF("VoxCPM2Runtime: warmup prefill %.1f ms\n", vox_now_ms() - t0);
    }

#if defined(__GLIBC__)
    malloc_trim(0);
#endif

    LOG_INF("VoxCPM2Runtime: initialized (embedding_scale=%.3f)\n", embedding_scale);
    return true;
}

void VoxCPM2Runtime::set_n_threads(int n_threads) {
    if (n_threads < 1) {
        return;
    }
    if (base_lm.ctx) {
        llama_set_n_threads(base_lm.ctx, n_threads, n_threads);
    }
    if (backend && ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, n_threads);
    }
}

bool VoxCPM2Runtime::build_text_tokenizer_metadata(const std::string & base_lm_path) {
    tokenizer_available = false;
    cjk_split_map.clear();
    cjk_prefix_single_split_map.clear();
    cjk_token_ids.clear();

    std::string tokenizer_model;
    if (!read_gguf_string(base_lm_path, "tokenizer.ggml.model", tokenizer_model) || tokenizer_model == "no_vocab" ||
        tokenizer_model == "none") {
        LOG_WRN("VoxCPM2Runtime: BaseLM GGUF has no text tokenizer; generate(text) is disabled\n");
        return true;
    }

    const llama_vocab * vocab = base_lm.vocab;
    if (!vocab) {
        return false;
    }

    const int                                n_tokens = llama_vocab_n_tokens(vocab);
    std::unordered_map<std::string, int32_t> piece_to_id;
    piece_to_id.reserve(static_cast<size_t>(n_tokens));
    for (int32_t id = 0; id < n_tokens; ++id) {
        const char * text = llama_vocab_get_text(vocab, id);
        if (text) {
            piece_to_id.emplace(text, id);
        }
    }

    const auto    marker_it    = piece_to_id.find("\xE2\x96\x81");
    const int32_t spm_space_id = marker_it == piece_to_id.end() ? -1 : marker_it->second;

    std::vector<char32_t> codepoints;
    for (int32_t id = 0; id < n_tokens; ++id) {
        const char * raw = llama_vocab_get_text(vocab, id);
        if (!raw) {
            continue;
        }

        const std::string raw_text = raw;
        const std::string clean    = remove_spm_space_marker(raw);
        if (!utf8_to_codepoints(clean, codepoints)) {
            continue;
        }
        if (codepoints.size() < 2) {
            if (codepoints.size() == 1 && is_cjk_codepoint(codepoints[0])) {
                cjk_token_ids.insert(id);
                if (spm_space_id >= 0 && raw_text.rfind("\xE2\x96\x81", 0) == 0) {
                    const std::string ch = utf8_from_codepoint(codepoints[0]);
                    const auto        it = piece_to_id.find(ch);
                    if (it != piece_to_id.end() && it->second != 0) {
                        cjk_prefix_single_split_map.emplace(id, std::vector<int32_t>{ spm_space_id, it->second });
                    }
                }
            }
            continue;
        }
        if (!std::all_of(codepoints.begin(), codepoints.end(), is_cjk_codepoint)) {
            continue;
        }
        cjk_token_ids.insert(id);

        std::vector<int32_t> split_ids;
        split_ids.reserve(codepoints.size());
        bool can_split = true;
        for (const char32_t cp : codepoints) {
            const std::string ch = utf8_from_codepoint(cp);
            const auto        it = piece_to_id.find(ch);
            if (it == piece_to_id.end() || it->second == 0) {
                can_split = false;
                break;
            }
            split_ids.push_back(it->second);
        }
        if (can_split) {
            cjk_token_ids.insert(split_ids.begin(), split_ids.end());
            cjk_split_map.emplace(id, std::move(split_ids));
        }
    }

    tokenizer_available = true;
    LOG_INF("VoxCPM2Runtime: text tokenizer enabled (%d tokens, %zu CJK split entries, %zu CJK prefix entries)\n",
            n_tokens, cjk_split_map.size(), cjk_prefix_single_split_map.size());
    return true;
}

void VoxCPM2Runtime::reset_state() {
    lm_hidden.clear();
    residual_hidden.clear();
    prefix_feat_cond.assign(static_cast<size_t>(feat_dim()) * static_cast<size_t>(patch_size()), 0.0f);
    residual_input_history.clear();
    output_pool.clear();
    current_position  = 0;
    audio_frame_count = 0;
    noise_replay_pos  = 0;
    state_ready       = false;
    base_lm.clear_kv_cache();
#if defined(VOXCPM2_HAVE_AXERA)
    if (acoustic_npu && axera::vox_acoustic_has_residual(static_cast<axera::vox_acoustic *>(acoustic_npu))) {
        // Same reasoning as the BaseLM cache: reset the position counter, do
        // not memset the 256 MiB residual KV cache.
        axera::vox_acoustic_res_reset(static_cast<axera::vox_acoustic *>(acoustic_npu));
        axera::vox_acoustic_vae_reset(static_cast<axera::vox_acoustic *>(acoustic_npu));
    } else
#endif
    {
        residual_lm.clear_kv();
    }
}

bool VoxCPM2Runtime::prefill_tokens(const std::vector<int32_t> & token_ids) {
    VoxCPM2PrefillInputs inputs;
    inputs.token_ids = token_ids;
    inputs.text_mask.assign(token_ids.size(), 1);
    inputs.feat_mask.assign(token_ids.size(), 0);
    return prefill(inputs);
}

bool VoxCPM2Runtime::prefill(const VoxCPM2PrefillInputs & inputs) {
    VoxProfScope prof_prefill(&g_prof.prefill_ms);
    clear_error();
    if (!is_initialized) {
        return fail("runtime is not initialized");
    }
    if (inputs.token_ids.empty()) {
        return fail("prefill requires at least one token");
    }

    const int seq_len     = static_cast<int>(inputs.token_ids.size());
    const int hidden      = base_lm.n_embd;
    const int fdim        = feat_dim();
    const int psize       = patch_size();
    const int patch_elems = fdim * psize;
    trace_dump_i32("tokens", inputs.token_ids);

    std::vector<int32_t> text_mask = inputs.text_mask;
    std::vector<int32_t> feat_mask = inputs.feat_mask;
    if (text_mask.empty()) {
        text_mask.assign(static_cast<size_t>(seq_len), 1);
    }
    if (feat_mask.empty()) {
        feat_mask.assign(static_cast<size_t>(seq_len), 0);
    }
    if (text_mask.size() != static_cast<size_t>(seq_len) || feat_mask.size() != static_cast<size_t>(seq_len)) {
        return fail("prefill mask sizes must match token_ids");
    }

    const bool has_feat = std::any_of(feat_mask.begin(), feat_mask.end(), [](int32_t v) { return v != 0; });
    if (has_feat && inputs.audio_feat.size() != static_cast<size_t>(seq_len) * static_cast<size_t>(patch_elems)) {
        return fail("audio_feat must be [feat_dim, patch_size, seq_len] when feat_mask is set");
    }

    reset_state();

    std::vector<float> combined(static_cast<size_t>(hidden) * static_cast<size_t>(seq_len), 0.0f);
    std::vector<float> token_embed;
    {
        VoxProfScope prof_embed(&g_prof.prefill_embed_ms);
        for (int i = 0; i < seq_len; ++i) {
            if (text_mask[static_cast<size_t>(i)] == 0) {
                continue;
            }
            if (!token_embeddings.embedding_for_token(inputs.token_ids[static_cast<size_t>(i)], token_embed)) {
                return fail("failed to read token embedding");
            }
            std::copy_n(token_embed.data(), static_cast<size_t>(hidden),
                        combined.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden));
        }
    }

    std::vector<float> feat_embed(static_cast<size_t>(hidden) * static_cast<size_t>(seq_len), 0.0f);
    if (has_feat) {
        std::vector<float> loc_hidden;
#if defined(VOXCPM2_HAVE_AXERA)
        // VoxCPMLocEnc processes each patch independently: a special token plus
        // four frames, non-causal.  The NPU kernel is exactly that 5-row graph,
        // so a reference prompt can reuse it per patch instead of building a
        // 100+ row ggml graph for the whole sequence.
        auto * acoustic = acoustic_npu ? static_cast<axera::vox_acoustic *>(acoustic_npu) : nullptr;
        if (acoustic && axera::vox_acoustic_has_locenc(acoustic)) {
            const int le_hidden = axera::vox_acoustic_locenc_hidden(acoustic);
            loc_hidden.assign(static_cast<size_t>(seq_len) * static_cast<size_t>(le_hidden), 0.0f);
            for (int i = 0; i < seq_len; ++i) {
                if (feat_mask[static_cast<size_t>(i)] == 0) {
                    continue;
                }
                if (!axera::vox_acoustic_locenc(
                        acoustic,
                        inputs.audio_feat.data() + static_cast<size_t>(i) * static_cast<size_t>(patch_elems),
                        loc_hidden.data() + static_cast<size_t>(i) * static_cast<size_t>(le_hidden))) {
                    return fail("LocEnc NPU reference prefill failed");
                }
            }
        }
#endif
        if (loc_hidden.empty()) {
            loc_hidden = run_locenc_sequence(inputs.audio_feat, seq_len);
            if (loc_hidden.empty()) {
                return fail("LocEnc sequence forward failed");
            }
        }
        feat_embed = run_enc_to_lm(loc_hidden, seq_len);
        if (feat_embed.empty()) {
            return fail("enc_to_lm projection failed");
        }

        for (int i = 0; i < seq_len; ++i) {
            if (feat_mask[static_cast<size_t>(i)] == 0) {
                continue;
            }
            std::copy_n(feat_embed.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden),
                        static_cast<size_t>(hidden),
                        combined.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden));
        }
    }

    // Teacher-forced diagnostics: replay the exact embedding matrix a torch CPU
    // run fed to its BaseLM.  Without this, a tokenizer or embedding-path
    // difference would masquerade as NPU precision drift.
    if (const char * teacher_prefill = std::getenv("VOXCPM2_TEACHER_PREFILL")) {
        if (teacher_prefill[0] != '\0') {
            std::vector<float> replay;
            if (!read_f32_file(teacher_prefill, replay)) {
                return fail(std::string("cannot read VOXCPM2_TEACHER_PREFILL: ") + teacher_prefill);
            }
            if (replay.size() != combined.size()) {
                return fail("VOXCPM2_TEACHER_PREFILL shape does not match [" + std::to_string(seq_len) +
                            ", " + std::to_string(hidden) + "]");
            }
            combined = std::move(replay);
            LOG_INF("VoxCPM2Runtime: teacher-forced prefill input from %s (%d x %d)\n",
                    teacher_prefill, seq_len, hidden);
        }
    }

    trace_dump("prefill_combined", combined);

    std::vector<float> base_input = combined;
    if (embedding_scale != 0.0f) {
        for (float & v : base_input) {
            v /= embedding_scale;
        }
    }

    {
        VoxProfScope prof_base(&g_prof.prefill_base_ms);
        if (!base_lm.prefill(base_input.data(), seq_len, 0)) {
            return fail("BaseLM prefill failed");
        }
    }
    std::vector<float> base_hidden = base_lm.get_all_hidden();
    if (base_hidden.size() != static_cast<size_t>(hidden) * static_cast<size_t>(seq_len)) {
        return fail("BaseLM did not return all prefill hidden states");
    }

    trace_dump("prefill_base", base_hidden);

    std::vector<float> blended = base_hidden;

    std::vector<float> feat_embed_masked(static_cast<size_t>(hidden) * static_cast<size_t>(seq_len), 0.0f);
    for (int i = 0; i < seq_len; ++i) {
        if (feat_mask[static_cast<size_t>(i)] == 0) {
            continue;
        }
        std::copy_n(combined.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden), static_cast<size_t>(hidden),
                    feat_embed_masked.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden));
    }

    std::vector<float> residual_fusion_input;
    bool               batched_tail = false;
    bool               residual_done = false;
#if defined(VOXCPM2_HAVE_AXERA)
    const char * res_cpu_env = std::getenv("VOXCPM2_RESIDUAL_CPU");
    const bool   res_cpu = res_cpu_env != nullptr && res_cpu_env[0] != '\0' && res_cpu_env[0] != '0';
    const char * post_cpu_env = std::getenv("VOXCPM2_POST_CPU");
    const bool   post_cpu = post_cpu_env != nullptr && post_cpu_env[0] != '\0' && post_cpu_env[0] != '0';
    const bool npu_res_post = !res_cpu && !post_cpu && acoustic_npu &&
        axera::vox_acoustic_has_res_post(static_cast<axera::vox_acoustic *>(acoustic_npu));
    if (!npu_res_post && acoustic_npu && seq_len <= 16 &&
        axera::vox_acoustic_has_prefill_tail(static_cast<axera::vox_acoustic *>(acoustic_npu))) {
        VoxProfScope prof_fusion(&g_prof.fusion_ms);
        const size_t row = static_cast<size_t>(hidden);
        std::vector<float> base16(16 * row, 0.0f), feat16(16 * row, 0.0f), mask16(16, 0.0f);
        std::copy_n(base_hidden.data(), static_cast<size_t>(seq_len) * row, base16.data());
        std::copy_n(feat_embed_masked.data(), static_cast<size_t>(seq_len) * row, feat16.data());
        for (int i = 0; i < seq_len; ++i) {
            mask16[static_cast<size_t>(i)] = feat_mask[static_cast<size_t>(i)] != 0 ? 1.0f : 0.0f;
        }
        std::vector<float> lm16(16 * row, 0.0f), fus16(16 * row, 0.0f);
        if (!axera::vox_acoustic_prefill_tail(static_cast<axera::vox_acoustic *>(acoustic_npu), base16.data(),
                                              feat16.data(), mask16.data(), lm16.data(), fus16.data())) {
            fail("batched prefill FSQ/fusion kernel failed");
            return false;
        }
        for (int i = 0; i < seq_len; ++i) {
            if (feat_mask[static_cast<size_t>(i)] != 0) {
                std::copy_n(lm16.data() + static_cast<size_t>(i) * row, row,
                            blended.data() + static_cast<size_t>(i) * row);
            }
        }
        residual_fusion_input.assign(fus16.begin(), fus16.begin() + static_cast<size_t>(seq_len) * row);
        batched_tail = true;
    }
#endif
    if (!batched_tail && !residual_done) {
#if defined(VOXCPM2_HAVE_AXERA)
        if (npu_res_post) {
            VoxProfScope prof_res(&g_prof.residual_ms);
            VoxProfScope prof_res_pf(&g_prof.prefill_res_ms);
            axera::vox_acoustic * a = static_cast<axera::vox_acoustic *>(acoustic_npu);
            axera::vox_acoustic_res_reset(a);
            std::vector<float> prev(static_cast<size_t>(hidden), 0.0f);
            std::vector<float> lm_row(static_cast<size_t>(hidden), 0.0f);
            std::vector<float> fusion_row(static_cast<size_t>(hidden), 0.0f);
            std::vector<float> res_row(static_cast<size_t>(hidden), 0.0f);
            std::vector<float> stop_logits(2, 0.0f);
            residual_fusion_input.assign(static_cast<size_t>(seq_len) * hidden, 0.0f);
            for (int i = 0; i < seq_len; ++i) {
                const float blend = feat_mask[static_cast<size_t>(i)] != 0 ? 1.0f : 0.0f;
                if (!axera::vox_acoustic_res_post_step(
                        a, base_hidden.data() + static_cast<size_t>(i) * hidden,
                        feat_embed_masked.data() + static_cast<size_t>(i) * hidden, prev.data(), blend,
                        lm_row.data(), fusion_row.data(), stop_logits.data(), res_row.data())) {
                    return fail("merged ResidualLM+post NPU prefill failed");
                }
                std::copy_n(lm_row.begin(), hidden, blended.begin() + static_cast<size_t>(i) * hidden);
                std::copy_n(fusion_row.begin(), hidden,
                            residual_fusion_input.begin() + static_cast<size_t>(i) * hidden);
                trace_dump("res_pre_" + std::to_string(i), res_row);
                prev = lm_row;
            }
            residual_hidden = std::move(res_row);
            residual_done = true;
        }
#endif
    }
    if (!batched_tail && !residual_done) {
        if (has_feat) {
            std::vector<float> fsq_hidden;
            {
                VoxProfScope prof_fsq(&g_prof.fsq_ms);
                fsq_hidden = run_fsq(base_hidden, seq_len);
            }
            if (fsq_hidden.empty()) {
                return fail("FSQ prefill forward failed");
            }
            for (int i = 0; i < seq_len; ++i) {
                if (feat_mask[static_cast<size_t>(i)] == 0) {
                    continue;
                }
                std::copy_n(fsq_hidden.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden),
                            static_cast<size_t>(hidden),
                            blended.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden));
            }
        }
        VoxProfScope prof_fusion(&g_prof.fusion_ms);
        residual_fusion_input = run_residual_fusion(blended, feat_embed_masked, seq_len);
    }
    if (residual_fusion_input.empty() && !residual_done) {
        return fail("residual fusion prefill failed");
    }
    trace_dump("prefill_fusion", residual_fusion_input);

    // Store for debug/dump

    // Single consistent path (mirrors PyTorch voxcpm2.py:1036-1041): the SAME
    // forward that populates the ResidualLM KV cache also produces residual_hidden,
    // so decode step 0 attends to exactly the K/V that produced the prefill output.
    // prefill_kv() now returns the last hidden state of the prefill forward and the
    // cache writes are pure graph sinks that do not perturb that value.
    if (!residual_done) {
        VoxProfScope prof_res(&g_prof.residual_ms);
        VoxProfScope prof_res_pf(&g_prof.prefill_res_ms);
#if defined(VOXCPM2_HAVE_AXERA)
        if (!res_cpu && acoustic_npu &&
            axera::vox_acoustic_has_residual(static_cast<axera::vox_acoustic *>(acoustic_npu))) {
            axera::vox_acoustic * a = static_cast<axera::vox_acoustic *>(acoustic_npu);
            axera::vox_acoustic_res_reset(a);
            std::vector<float> last(static_cast<size_t>(hidden));
            for (int i = 0; i < seq_len; ++i) {
                if (!axera::vox_acoustic_res_step(
                        a, residual_fusion_input.data() + static_cast<size_t>(i) * hidden, last.data())) {
                    return fail("ResidualLM NPU prefill failed");
                }
                trace_dump("res_pre_" + std::to_string(i), last);
            }
            residual_hidden = std::move(last);
        } else
#endif
        {
            residual_hidden = residual_lm.prefill_kv(residual_fusion_input, seq_len);
        }
    }
    if (residual_hidden.size() != static_cast<size_t>(hidden)) {
        return fail("ResidualLM KV cache prefill failed");
    }

    copy_token(blended, hidden, seq_len - 1, lm_hidden);
    trace_dump("prefill_lm", lm_hidden);
    trace_dump("prefill_res", residual_hidden);

    prefix_feat_cond.assign(static_cast<size_t>(patch_elems), 0.0f);
    output_pool.clear();
    if (has_feat && feat_mask.back() != 0) {
        const float * patch =
            inputs.audio_feat.data() + static_cast<size_t>(seq_len - 1) * static_cast<size_t>(patch_elems);
        std::copy_n(patch, static_cast<size_t>(patch_elems), prefix_feat_cond.data());
    }

    current_position  = seq_len;
    audio_frame_count = 0;
    state_ready       = true;

    return true;
}

std::vector<float> VoxCPM2Runtime::random_noise() {
    const int                       n = feat_dim() * patch_size();
    std::vector<float>              noise(static_cast<size_t>(n));
    if (!noise_replay_loaded) {
        noise_replay_loaded = true;
        const char * path = std::getenv("VOXCPM2_NOISE_FILE");
        if (path != nullptr && path[0] != '\0') {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (file) {
                const std::streamsize bytes = file.tellg();
                if (bytes > 0 && bytes % static_cast<std::streamsize>(sizeof(float)) == 0) {
                    noise_replay.resize(static_cast<size_t>(bytes) / sizeof(float));
                    file.seekg(0);
                    file.read(reinterpret_cast<char *>(noise_replay.data()), bytes);
                }
            }
        }
    }
    if (noise_replay_pos + noise.size() <= noise_replay.size()) {
        std::copy_n(noise_replay.data() + noise_replay_pos, noise.size(), noise.data());
        noise_replay_pos += noise.size();
        return noise;
    }
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float & v : noise) {
        v = dist(rng);
    }
    return noise;
}

std::vector<float> VoxCPM2Runtime::run_locenc_sequence(const std::vector<float> & feat, int seq_len) {
    GgmlContextGuard ctx_guard(kLargeGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        return {};
    }

    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, feat_dim(), patch_size(), seq_len);
    ggml_set_input(input);
    ggml_tensor * output = loc_enc.forward_sequence(ctx, input);

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    BackendBufferGuard buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer.buffer) {
        return {};
    }

    ggml_backend_tensor_set(input, feat.data(), 0, feat.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(output);
}

std::vector<float> VoxCPM2Runtime::run_enc_to_lm(const std::vector<float> & locenc_hidden, int seq_len) {
    VoxCachedGraph & cg = enc_to_lm_cache[seq_len];
    if (!vox_cached_graph(cg, seq_len, backend, kSmallGraphMem, kSmallGraphNodes,
                          [&](ggml_context * ctx, VoxCachedGraph & c) {
                              ggml_tensor * input =
                                  ggml_new_tensor_2d(ctx, GGML_TYPE_F32, loc_enc.config.transformer.hidden_size, seq_len);
                              ggml_set_input(input);
                              c.in.push_back(input);
                              c.out = projections.enc_to_lm(ctx, input);
                          })) {
        return {};
    }
    ggml_backend_tensor_set(cg.in[0], locenc_hidden.data(), 0, locenc_hidden.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, cg.graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(cg.out);
}

std::vector<float> VoxCPM2Runtime::run_fsq(const std::vector<float> & input_vec, int seq_len) {
    VoxCachedGraph & cg = fsq_cache[seq_len];
    if (!vox_cached_graph(cg, seq_len, backend, kSmallGraphMem, kMediumGraphNodes,
                          [&](ggml_context * ctx, VoxCachedGraph & c) {
                              ggml_tensor * input =
                                  ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fsq.config.hidden_size, seq_len);
                              ggml_set_input(input);
                              c.in.push_back(input);
                              c.out = fsq.forward(ctx, input);
                          })) {
        return {};
    }
    ggml_backend_tensor_set(cg.in[0], input_vec.data(), 0, input_vec.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, cg.graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(cg.out);
}

bool VoxCPM2Runtime::run_stop_head(const std::vector<float> & hidden, float & continue_logit, float & stop_logit) {
    if (!vox_cached_graph(stop_cache, 1, backend, kSmallGraphMem, kSmallGraphNodes,
                          [&](ggml_context * ctx, VoxCachedGraph & c) {
                              ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, base_lm.n_embd);
                              ggml_set_input(input);
                              c.in.push_back(input);
                              c.out = stop_predictor.forward(ctx, input);
                          })) {
        return false;
    }
    ggml_backend_tensor_set(stop_cache.in[0], hidden.data(), 0, hidden.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, stop_cache.graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::vector<float> logits = tensor_to_vector(stop_cache.out);
    if (logits.size() < 2) {
        return false;
    }
    continue_logit = logits[0];
    stop_logit     = logits[1];
    return true;
}

std::vector<float> VoxCPM2Runtime::run_residual_fusion(const std::vector<float> & blended,
                                                       const std::vector<float> & feat_embed,
                                                       int                        seq_len) {
    VoxCachedGraph & cg = fusion_cache[seq_len];
    if (!vox_cached_graph(cg, seq_len, backend, kSmallGraphMem, kSmallGraphNodes,
                          [&](ggml_context * ctx, VoxCachedGraph & c) {
                              ggml_tensor * blended_t =
                                  ggml_new_tensor_2d(ctx, GGML_TYPE_F32, projections.config.lm_hidden_size, seq_len);
                              ggml_tensor * feat_t =
                                  ggml_new_tensor_2d(ctx, GGML_TYPE_F32, projections.config.lm_hidden_size, seq_len);
                              ggml_set_input(blended_t);
                              ggml_set_input(feat_t);
                              c.in.push_back(blended_t);
                              c.in.push_back(feat_t);
                              c.out = projections.build_residual_fusion(ctx, blended_t, feat_t);
                          })) {
        return {};
    }
    ggml_backend_tensor_set(cg.in[0], blended.data(), 0, blended.size() * sizeof(float));
    ggml_backend_tensor_set(cg.in[1], feat_embed.data(), 0, feat_embed.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, cg.graph) != GGML_STATUS_SUCCESS) {
        return {};
    }
    return tensor_to_vector(cg.out);
}

bool VoxCPM2Runtime::ensure_decode_front_half_graph(int n_timesteps, float cfg_value) {
    if (cached_front_half.graph && cached_front_half.cached_timesteps == n_timesteps &&
        cached_front_half.cached_cfg == cfg_value) {
        return true;
    }

    cached_front_half.free_graph();

    ggml_init_params ctx_params{};
    ctx_params.mem_size   = kLargeGraphMem;
    ctx_params.mem_buffer = nullptr;
    ctx_params.no_alloc   = true;
    cached_front_half.ctx = ggml_init(ctx_params);
    if (!cached_front_half.ctx) {
        return fail("failed to create decode_front_half graph context");
    }

    ggml_context * ctx    = cached_front_half.ctx;
    const int      fdim   = feat_dim();
    const int      psize  = patch_size();
    const int      hidden = base_lm.n_embd;

    // Graph inputs
    cached_front_half.noise_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fdim, psize);
    cached_front_half.lm_input    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    cached_front_half.res_input   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden);
    cached_front_half.cond_input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fdim, psize);
    ggml_set_input(cached_front_half.noise_input);
    ggml_set_input(cached_front_half.lm_input);
    ggml_set_input(cached_front_half.res_input);
    ggml_set_input(cached_front_half.cond_input);

    // Build dit condition: mu = project(lm_hidden, residual_hidden)
    ggml_tensor * mu = projections.build_dit_condition(ctx, cached_front_half.lm_input, cached_front_half.res_input);

    // CFM solve (all Euler steps in one graph)
    ggml_tensor * patch = cfm_solver.solve(ctx, cached_front_half.noise_input, mu, cached_front_half.cond_input,
                                           loc_dit, n_timesteps, cfg_value, 1.0f, cfm_solver.config.sway_sampling_coef,
                                           cfm_solver.config.use_cfg_zero_star, nullptr);
    cached_front_half.patch_output = patch;

    // LocEnc + enc_to_lm
    ggml_tensor * encoded          = loc_enc.forward_patch(ctx, patch);
    cached_front_half.embed_output = projections.enc_to_lm(ctx, encoded);

    // Stop predictor (uses lm_hidden, independent of CFM output)
    cached_front_half.stop_output = stop_predictor.forward(ctx, cached_front_half.lm_input);

    ggml_set_output(cached_front_half.patch_output);
    ggml_set_output(cached_front_half.embed_output);
    ggml_set_output(cached_front_half.stop_output);

    cached_front_half.graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_build_forward_expand(cached_front_half.graph, cached_front_half.patch_output);
    ggml_build_forward_expand(cached_front_half.graph, cached_front_half.embed_output);
    ggml_build_forward_expand(cached_front_half.graph, cached_front_half.stop_output);

    // Use ggml_gallocr — the standard ggml graph-aware allocator.
    // Unlike ggml_backend_alloc_ctx_tensors (which naively allocates every tensor),
    // gallocr analyzes tensor lifetimes from the graph and allocates based on the
    // actual compute plan. This is the same approach used by ggml_backend_sched internally.
    cached_front_half.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!cached_front_half.galloc) {
        cached_front_half.free_graph();
        return fail("failed to create graph allocator for decode_front_half");
    }

    if (!ggml_gallocr_reserve(cached_front_half.galloc, cached_front_half.graph)) {
        cached_front_half.free_graph();
        return fail("failed to reserve graph memory for decode_front_half");
    }

    cached_front_half.cached_timesteps = n_timesteps;
    cached_front_half.cached_cfg       = cfg_value;

    LOG_INF("VoxCPM2Runtime: built decode_front_half graph (timesteps=%d, cfg=%.2f, nodes=%d, buffer=%.1f MiB)\n",
            n_timesteps, cfg_value, ggml_graph_n_nodes(cached_front_half.graph),
            static_cast<double>(ggml_gallocr_get_buffer_size(cached_front_half.galloc, 0)) / (1024.0 * 1024.0));
    return true;
}

#if defined(VOXCPM2_HAVE_AXERA)
// NPU acoustic front: the LocDiT estimator (both CFG branches and the blend) runs as one
// four-core AXModel per Euler evaluation; the Euler update, LocEnc patch encoding, the
// enc_to_lm projection and the stop head stay on the host.  The stop head is two small
// matmuls, so it is not worth another kernel launch.
bool VoxCPM2Runtime::run_decode_front_half_npu(const std::vector<float> &    noise,
                                               const VoxCPM2GenerateParams & params,
                                               VoxCPM2DecodeStepResult &     result) {
    const int fdim  = feat_dim();
    const int psize = patch_size();
    if (fdim != 64 || psize != 4) {
        return fail("NPU acoustic front needs feat_dim 64 / patch_size 4");
    }
    if (noise.size() != static_cast<size_t>(fdim) * psize) {
        return fail("decode noise size does not match feat_dim * patch_size");
    }
    if (params.cfg_value != 2.0f) {
        LOG_WRN("VoxCPM2Runtime: NPU LocDiT bakes the model CFG rate 2.0; request asks %.3f\n", params.cfg_value);
    }
    if (!cfm_solver.config.use_cfg_zero_star) {
        return fail("NPU LocDiT implements the model's cfg-zero-star blend only");
    }

    // Teacher-forced front diagnostic: replay the per-step CPU lm/res rows and
    // the previous CPU patch as the DiT condition.  With VOXCPM2_NOISE_FILE the
    // initial noise is the CPU stream as well, so the only remaining difference
    // is the NPU LocDiT/LocEnc arithmetic.  Results are dumped as
    // npu_step<N>_patch.f32 next to the CPU step<N>_*.f32 trace.
    const char * front_teacher_dir = std::getenv("VOXCPM2_FRONT_TEACHER_DIR");
    std::vector<float> teacher_lm, teacher_res, teacher_cond;
    const std::vector<float> * lm_arg   = &lm_hidden;
    const std::vector<float> * res_arg  = &residual_hidden;
    const std::vector<float> * cond_arg = &prefix_feat_cond;
    bool front_teacher = false;
    if (front_teacher_dir != nullptr && front_teacher_dir[0] != '\0') {
        // Step 0 consumes the prefill lm/res rows; step N consumes the rows
        // produced by decode step N-1, because the official loop updates
        // lm_hidden/residual_hidden only after the DiT has run.
        const std::string prefix = audio_frame_count == 0
            ? std::string(front_teacher_dir) + "/prefill"
            : std::string(front_teacher_dir) + "/step" + std::to_string(audio_frame_count - 1);
        if (read_f32_file(prefix + "_lm.f32", teacher_lm) &&
            teacher_lm.size() == lm_hidden.size() &&
            read_f32_file(prefix + "_res.f32", teacher_res) &&
            teacher_res.size() == residual_hidden.size()) {
            if (audio_frame_count == 0) {
                teacher_cond.assign(static_cast<size_t>(fdim) * psize, 0.0f);
            } else {
                const std::string prev =
                    std::string(front_teacher_dir) + "/step" + std::to_string(audio_frame_count - 1) + "_patch.f32";
                if (!read_f32_file(prev, teacher_cond) ||
                    teacher_cond.size() != static_cast<size_t>(fdim) * psize) {
                    return fail("front teacher trace has no usable previous patch");
                }
                // The torch trace stores a patch as [feat_dim, patch_size]
                // (channel-major); the kernel's cond input is [patch_size,
                // feat_dim] (time-major), the same layout as random_noise().
                std::vector<float> cond_t(teacher_cond.size());
                for (int tt = 0; tt < psize; ++tt) {
                    for (int c = 0; c < fdim; ++c) {
                        cond_t[static_cast<size_t>(tt) * fdim + c] =
                            teacher_cond[static_cast<size_t>(c) * psize + tt];
                    }
                }
                teacher_cond.swap(cond_t);
            }
            lm_arg   = &teacher_lm;
            res_arg  = &teacher_res;
            cond_arg = &teacher_cond;
            front_teacher = true;
            LOG_INF("VoxCPM2Runtime: front teacher step %d from %s\n", audio_frame_count, front_teacher_dir);
        } else {
            return fail(std::string("front teacher trace missing lm/res for step ") +
                        std::to_string(audio_frame_count));
        }
    }

    std::vector<float> x = noise;
    if (params.temperature != 1.0f) {
        for (float & v : x) {
            v *= params.temperature;
        }
    }

    const std::vector<float> t_span =
        UnifiedCFMSolver::build_timesteps(params.inference_timesteps, cfm_solver.config.sway_sampling_coef);
    if (t_span.size() < 2) {
        return fail("NPU LocDiT needs at least one Euler step");
    }
    float       t  = t_span[0];
    float       dt = t_span[0] - t_span[1];
    const int   zero_init_steps =
        params.inference_timesteps > 1 ? std::max(1, static_cast<int>(t_span.size() * 0.04f)) : 0;
    std::vector<float> vel(static_cast<size_t>(fdim) * psize, 0.0f);

    // The fused kernel owns the whole Euler loop (runtime step loop around the
    // layer loop): nine estimator evaluations in one NPU call.  The host keeps
    // the per-call loop only as a fallback for packages with the old kernel.
    bool looped = false;
    if (zero_init_steps == 1 && params.inference_timesteps - 1 <= 10 &&
        params.inference_timesteps > 1) {
        const int k = params.inference_timesteps - 1;
        std::vector<float> ts(static_cast<size_t>(k), 0.0f), dts(static_cast<size_t>(k), 0.0f);
        for (int i = 0; i < k; ++i) {
            ts[static_cast<size_t>(i)]  = t_span[static_cast<size_t>(i + 1)];
            dts[static_cast<size_t>(i)] = t_span[static_cast<size_t>(i + 1)] - t_span[static_cast<size_t>(i + 2)];
        }
        VoxProfScope prof(&g_prof.front_dit_ms);
        looped = axera::vox_acoustic_dit_loop(static_cast<axera::vox_acoustic *>(acoustic_npu), x.data(),
                                              lm_arg->data(), res_arg->data(),
                                              cond_arg->data(), ts.data(), dts.data(), k, x.data());
    }
    if (!looped) {
        for (int step = 1; step <= params.inference_timesteps; ++step) {
            if (step <= zero_init_steps) {
                std::fill(vel.begin(), vel.end(), 0.0f);
            } else {
                VoxProfScope prof(&g_prof.front_dit_ms);
                if (!axera::vox_acoustic_dit(static_cast<axera::vox_acoustic *>(acoustic_npu), x.data(),
                                             lm_arg->data(), res_arg->data(), cond_arg->data(),
                                             t, vel.data())) {
                    return fail("LocDiT NPU evaluation failed");
                }
            }
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] -= vel[i] * dt;
            }
            t -= dt;
            if (step < params.inference_timesteps) {
                dt = t - t_span[static_cast<size_t>(step + 1)];
            }
        }
    }

    result.latent_patch = x;
    trace_dump("step" + std::to_string(audio_frame_count) + "_patch", result.latent_patch);
    if (front_teacher) {
        const std::string dump = std::string(front_teacher_dir) + "/npu_step" +
            std::to_string(audio_frame_count) + "_patch.f32";
        if (!write_f32_file(dump, x)) {
            return fail("failed to dump teacher-forced NPU patch");
        }
    }

    std::vector<float> locenc_hidden(static_cast<size_t>(loc_enc.config.transformer.hidden_size));
    {
        VoxProfScope prof(&g_prof.front_locenc_ms);
        if (!axera::vox_acoustic_locenc(static_cast<axera::vox_acoustic *>(acoustic_npu), x.data(),
                                        locenc_hidden.data())) {
            return fail("LocEnc NPU evaluation failed");
        }
        result.current_embed = run_enc_to_lm(locenc_hidden, 1);
    }
    if (result.current_embed.size() != static_cast<size_t>(base_lm.n_embd)) {
        return fail("enc_to_lm did not return a BaseLM hidden state");
    }
    trace_dump("step" + std::to_string(audio_frame_count) + "_embed", result.current_embed);

    // With the merged post kernel the stop head runs together with FSQ and
    // fusion after the BaseLM row is available; avoid the duplicate graph here.
    if (!(axera::vox_acoustic_has_post(static_cast<axera::vox_acoustic *>(acoustic_npu))) &&
        !(axera::vox_acoustic_has_res_post(static_cast<axera::vox_acoustic *>(acoustic_npu)))) {
        VoxProfScope prof(&g_prof.front_stop_ms);
        float continue_logit = 0.0f;
        float stop_logit     = 0.0f;
        if (!run_stop_head(lm_hidden, continue_logit, stop_logit)) {
            return fail("stop-predictor graph compute failed");
        }
        result.continue_logit = continue_logit;
        result.stop_logit     = stop_logit;
        result.should_stop    = stop_logit > continue_logit;
        if (std::getenv("VOXCPM2_DEBUG_STOP")) {
            LOG_INF("STOP step=%d logits=[%.6f, %.6f] argmax=%d\n", current_position,
                    result.continue_logit, result.stop_logit, result.should_stop ? 1 : 0);
        }
    }

    result.position = current_position;
    return true;
}
#endif  // VOXCPM2_HAVE_AXERA

bool VoxCPM2Runtime::run_decode_front_half(const std::vector<float> &    noise,
                                           const VoxCPM2GenerateParams & params,
                                           VoxCPM2DecodeStepResult &     result) {
    const int patch_elems = feat_dim() * patch_size();
    if (noise.size() != static_cast<size_t>(patch_elems)) {
        return fail("decode noise size does not match feat_dim * patch_size");
    }

#if defined(VOXCPM2_HAVE_AXERA)
    const char * front_cpu_env = std::getenv("VOXCPM2_FRONT_CPU");
    const bool   front_cpu = front_cpu_env != nullptr && front_cpu_env[0] != '\0' && front_cpu_env[0] != '0';
    if (acoustic_npu && !front_cpu) {
        return run_decode_front_half_npu(noise, params, result);
    }
#endif
    if (!ensure_decode_front_half_graph(params.inference_timesteps, params.cfg_value)) {
        return false;
    }

    if (!ggml_gallocr_alloc_graph(cached_front_half.galloc, cached_front_half.graph)) {
        return fail("failed to allocate decode_front_half graph tensors");
    }

    // Temperature scaling is CPU-side since the graph is built with temperature=1.0
    if (params.temperature != 1.0f) {
        std::vector<float> scaled_noise(noise.size());
        for (size_t i = 0; i < noise.size(); ++i) {
            scaled_noise[i] = noise[i] * params.temperature;
        }
        ggml_backend_tensor_set(cached_front_half.noise_input, scaled_noise.data(), 0,
                                scaled_noise.size() * sizeof(float));
    } else {
        ggml_backend_tensor_set(cached_front_half.noise_input, noise.data(), 0, noise.size() * sizeof(float));
    }
    ggml_backend_tensor_set(cached_front_half.lm_input, lm_hidden.data(), 0, lm_hidden.size() * sizeof(float));
    ggml_backend_tensor_set(cached_front_half.res_input, residual_hidden.data(), 0,
                            residual_hidden.size() * sizeof(float));
    ggml_backend_tensor_set(cached_front_half.cond_input, prefix_feat_cond.data(), 0,
                            prefix_feat_cond.size() * sizeof(float));

    // Diagnostic: VOXCPM2_FRONT_SPLIT=1 computes the already-built graph in three contiguous node ranges, so the board
    // can attribute the front time to the CFM/DiT part, LocEnc, and the stop head.  The default path is one compute.
    bool front_split = false;
    if (const char * e = getenv("VOXCPM2_FRONT_SPLIT")) {
        front_split = e[0] != '\0' && e[0] != '0';
    }
    if (front_split) {
        auto node_index = [&](const ggml_tensor * t) {
            for (int i = 0; i < cached_front_half.graph->n_nodes; ++i) {
                if (cached_front_half.graph->nodes[i] == t) return i;
            }
            return -1;
        };
        const int i_patch = node_index(cached_front_half.patch_output);
        const int i_embed = node_index(cached_front_half.embed_output);
        const int i_stop  = node_index(cached_front_half.stop_output);
        if (i_patch < 0 || i_embed <= i_patch || i_stop <= i_embed) {
            LOG_WRN("VOXCPM2_FRONT_SPLIT: unexpected node order patch=%d embed=%d stop=%d\n", i_patch, i_embed, i_stop);
            if (ggml_backend_graph_compute(backend, cached_front_half.graph) != GGML_STATUS_SUCCESS) {
                return fail("decode_front_half graph compute failed");
            }
        } else {
            auto run_range = [&](int a, int b, double * slot) -> bool {
                ggml_cgraph sub = *cached_front_half.graph;
                sub.nodes       = cached_front_half.graph->nodes + a;
                sub.n_nodes     = b - a + 1;
                const double t0 = vox_now_ms();
                const bool   ok = ggml_backend_graph_compute(backend, &sub) == GGML_STATUS_SUCCESS;
                *slot += vox_now_ms() - t0;
                return ok;
            };
            if (!run_range(0, i_patch, &g_prof.front_dit_ms) ||
                !run_range(i_patch + 1, i_embed, &g_prof.front_locenc_ms) ||
                !run_range(i_embed + 1, i_stop, &g_prof.front_stop_ms)) {
                return fail("decode_front_half split graph compute failed");
            }
        }
    } else if (ggml_backend_graph_compute(backend, cached_front_half.graph) != GGML_STATUS_SUCCESS) {
        return fail("decode_front_half graph compute failed");
    }

    result.latent_patch = tensor_to_vector(cached_front_half.patch_output);
    if (!finite_vector(result.latent_patch)) {
        return fail("decode_front_half produced non-finite latent patch");
    }
    result.current_embed = tensor_to_vector(cached_front_half.embed_output);
    const int trace_step = audio_frame_count;
    trace_dump("step" + std::to_string(trace_step) + "_patch", result.latent_patch);
    trace_dump("step" + std::to_string(trace_step) + "_embed", result.current_embed);

    std::vector<float> stop_logits = tensor_to_vector(cached_front_half.stop_output);
    if (stop_logits.size() >= 2) {
        result.continue_logit = stop_logits[0];
        result.stop_logit     = stop_logits[1];
        result.should_stop    = stop_logits[1] > stop_logits[0];
        if (std::getenv("VOXCPM2_DEBUG_STOP")) {
            LOG_INF("STOP step=%d logits=[%.6f, %.6f] argmax=%d\n", current_position,
                    result.continue_logit, result.stop_logit, result.should_stop ? 1 : 0);
        }
    }

    result.position = current_position;
    return true;
}

VoxCPM2DecodeStepResult VoxCPM2Runtime::decode_step(const VoxCPM2GenerateParams & params) {
    (void) params.seed;
    return decode_step(random_noise(), params);
}

VoxCPM2DecodeStepResult VoxCPM2Runtime::decode_step(const std::vector<float> &    noise,
                                                    const VoxCPM2GenerateParams & params) {
    clear_error();
    VoxCPM2DecodeStepResult result;
    if (!is_initialized || !state_ready) {
        fail("decode_step requires initialized runtime and successful prefill");
        return result;
    }

    const char * teacher_dir = std::getenv("VOXCPM2_TEACHER_DIR");
    const std::string teacher_step = teacher_dir
        ? std::string(teacher_dir) + "/step" + std::to_string(audio_frame_count)
        : std::string();
    std::vector<float> teacher_embed;
    const bool teacher = !teacher_step.empty() && read_f32_file(teacher_step + "_embed.f32", teacher_embed);
    if (teacher) {
        const size_t patch_elems = static_cast<size_t>(feat_dim()) * static_cast<size_t>(patch_size());
        if (!read_f32_file(teacher_step + "_patch.f32", result.latent_patch) ||
            result.latent_patch.size() != patch_elems ||
            teacher_embed.size() != static_cast<size_t>(base_lm.n_embd)) {
            fail("teacher-forced step files have the wrong shape");
            return result;
        }
        result.current_embed = teacher_embed;
        trace_dump("step" + std::to_string(audio_frame_count) + "_patch", result.latent_patch);
        trace_dump("step" + std::to_string(audio_frame_count) + "_embed", result.current_embed);
    } else {
        VoxProfScope prof_front(&g_prof.front_ms);
        if (!run_decode_front_half(noise, params, result)) {
            return result;
        }
    }
    if (!finite_vector(result.latent_patch) || !finite_vector(result.current_embed)) {
        fail("decode_step produced non-finite patch or embedding");
        return {};
    }

    const int          hidden     = base_lm.n_embd;
    std::vector<float> base_input = result.current_embed;
    if (embedding_scale != 0.0f) {
        for (float & v : base_input) {
            v /= embedding_scale;
        }
    }

    {
        VoxProfScope prof_base(&g_prof.base_ms);
        if (!base_lm.decode_step(base_input.data(), current_position)) {
            fail("BaseLM decode_step failed");
            return {};
        }
    }

    std::vector<float> base_hidden = base_lm.get_last_hidden();
    if (base_hidden.size() != static_cast<size_t>(hidden)) {
        fail("BaseLM decode_step did not return a hidden state");
        return {};
    }

    trace_dump("step" + std::to_string(audio_frame_count) + "_base", base_hidden);
    const std::vector<float> lm_prev = lm_hidden;
    std::vector<float>       fusion;
    bool                     post_done = false;
    bool                     res_done  = false;
#if defined(VOXCPM2_HAVE_AXERA)
    std::vector<float> teacher_fusion;
    std::vector<float> teacher_lm;
    const bool teacher_res = teacher && read_f32_file(teacher_step + "_fusion.f32", teacher_fusion) &&
        teacher_fusion.size() == static_cast<size_t>(hidden) &&
        read_f32_file(teacher_step + "_lm.f32", teacher_lm) &&
        teacher_lm.size() == static_cast<size_t>(hidden);
    const char * res_cpu_env = std::getenv("VOXCPM2_RESIDUAL_CPU");
    const bool   res_cpu = res_cpu_env != nullptr && res_cpu_env[0] != '\0' && res_cpu_env[0] != '0';
    const char * post_cpu_env = std::getenv("VOXCPM2_POST_CPU");
    const bool   post_cpu = post_cpu_env != nullptr && post_cpu_env[0] != '\0' && post_cpu_env[0] != '0';
    if (teacher_res && !res_cpu && acoustic_npu &&
        axera::vox_acoustic_has_res_post(static_cast<axera::vox_acoustic *>(acoustic_npu))) {
        VoxProfScope prof_res(&g_prof.residual_ms);
        fusion = teacher_fusion;
        residual_hidden.assign(static_cast<size_t>(hidden), 0.0f);
        std::vector<float> post_lm(static_cast<size_t>(hidden), 0.0f);
        float stop_logits[2] = { 0.0f, 0.0f };
        if (!axera::vox_acoustic_res_post_step(
                static_cast<axera::vox_acoustic *>(acoustic_npu), teacher_fusion.data(),
                result.current_embed.data(), lm_prev.data(), 0.0f, post_lm.data(), fusion.data(),
                stop_logits, residual_hidden.data(), teacher_fusion.data(), 1.0f)) {
            fail("teacher-forced ResidualLM+post kernel failed");
            return {};
        }
        lm_hidden = teacher_lm;
        post_done = true;
        res_done  = true;
    } else if (!res_cpu && !post_cpu && acoustic_npu &&
               axera::vox_acoustic_has_res_post(static_cast<axera::vox_acoustic *>(acoustic_npu))) {
        VoxProfScope prof_res(&g_prof.residual_ms);
        lm_hidden.assign(static_cast<size_t>(hidden), 0.0f);
        fusion.assign(static_cast<size_t>(hidden), 0.0f);
        residual_hidden.assign(static_cast<size_t>(hidden), 0.0f);
        float stop_logits[2] = { 0.0f, 0.0f };
        if (!axera::vox_acoustic_res_post_step(
                static_cast<axera::vox_acoustic *>(acoustic_npu), base_hidden.data(),
                result.current_embed.data(), lm_prev.data(), 1.0f, lm_hidden.data(), fusion.data(),
                stop_logits, residual_hidden.data())) {
            fail("merged ResidualLM+post kernel failed");
            return {};
        }
        result.continue_logit = stop_logits[0];
        result.stop_logit     = stop_logits[1];
        result.should_stop    = stop_logits[1] > stop_logits[0];
        if (std::getenv("VOXCPM2_DEBUG_STOP")) {
            LOG_INF("STOP step=%d logits=[%.6f, %.6f] argmax=%d\n", current_position,
                    result.continue_logit, result.stop_logit, result.should_stop ? 1 : 0);
        }
        post_done = true;
        res_done  = true;
    }
#endif
#if defined(VOXCPM2_HAVE_AXERA)
    if (!res_cpu && !post_cpu && acoustic_npu &&
        axera::vox_acoustic_has_post(static_cast<axera::vox_acoustic *>(acoustic_npu))) {
        VoxProfScope prof_post(&g_prof.post_ms);
        lm_hidden.assign(static_cast<size_t>(hidden), 0.0f);
        fusion.assign(static_cast<size_t>(hidden), 0.0f);
        float stop_logits[2] = { 0.0f, 0.0f };
        if (!axera::vox_acoustic_post(static_cast<axera::vox_acoustic *>(acoustic_npu), base_hidden.data(),
                                      result.current_embed.data(), lm_prev.data(), lm_hidden.data(),
                                      fusion.data(), stop_logits)) {
            fail("merged FSQ/fusion/stop kernel failed");
            return {};
        }
        result.continue_logit = stop_logits[0];
        result.stop_logit     = stop_logits[1];
        result.should_stop    = stop_logits[1] > stop_logits[0];
        if (std::getenv("VOXCPM2_DEBUG_STOP")) {
            LOG_INF("STOP step=%d logits=[%.6f, %.6f] argmax=%d\n", current_position,
                    result.continue_logit, result.stop_logit, result.should_stop ? 1 : 0);
        }
        post_done = true;
    }
#endif
    if (!post_done) {
        {
            VoxProfScope prof_fsq(&g_prof.fsq_ms);
            lm_hidden = run_fsq(base_hidden, 1);
        }
        if (lm_hidden.size() != static_cast<size_t>(hidden)) {
            fail("FSQ decode hidden forward failed");
            return {};
        }
        {
            VoxProfScope prof_fusion(&g_prof.fusion_ms);
            fusion = run_residual_fusion(lm_hidden, result.current_embed, 1);
        }
    }
    trace_dump("step" + std::to_string(audio_frame_count) + "_lm", lm_hidden);
    if (fusion.size() != static_cast<size_t>(hidden)) {
        fail("residual fusion decode failed");
        return {};
    }
    {
        VoxProfScope prof_res(&g_prof.residual_ms);
#if defined(VOXCPM2_HAVE_AXERA)
        if (!res_done && !res_cpu && acoustic_npu &&
            axera::vox_acoustic_has_residual(static_cast<axera::vox_acoustic *>(acoustic_npu))) {
            residual_hidden.assign(static_cast<size_t>(hidden), 0.0f);
            if (!axera::vox_acoustic_res_step(static_cast<axera::vox_acoustic *>(acoustic_npu), fusion.data(),
                                              residual_hidden.data())) {
                fail("ResidualLM NPU decode failed");
                return {};
            }
        } else if (!res_done)
#endif
        {
            residual_hidden = residual_lm.forward_step(fusion, current_position);
        }
    }
    trace_dump("step" + std::to_string(audio_frame_count) + "_fusion", fusion);
    trace_dump("step" + std::to_string(audio_frame_count) + "_res", residual_hidden);
    if (residual_hidden.size() != static_cast<size_t>(hidden)) {
        fail("ResidualLM forward_step failed");
        return {};
    }

    // Diagnostics that replay a CPU trajectory must exercise every traced
    // step, even when the NPU stop head flips earlier on its own state.
    if (teacher && std::getenv("VOXCPM2_TEACHER_NO_STOP")) {
        result.should_stop = false;
    }

    prefix_feat_cond = result.latent_patch;
    output_pool.push_back(result.latent_patch);
    ++audio_frame_count;
    ++current_position;
    ++g_prof.steps;
    state_ready = true;
    return result;
}

void VoxCPM2Runtime::decode_loop(const VoxCPM2GenerateParams &                                params,
                                 const std::function<void(const VoxCPM2DecodeStepResult &)> & callback) {
    for (int i = 0; i < params.max_steps; ++i) {
        VoxCPM2DecodeStepResult step = decode_step(params);
        if (step.latent_patch.empty()) {
            break;
        }
        if (callback) {
            callback(step);
        }
        if (params.stop_on_predictor && i > params.min_steps && step.should_stop) {
            break;
        }
    }
}

std::vector<float> VoxCPM2Runtime::decode_pool_range_to_waveform(int start_patch, int end_patch, int target_sr) {
    VoxProfScope prof_vae(&g_prof.vae_ms);
    clear_error();
    if (!is_initialized) {
        fail("runtime is not initialized");
        return {};
    }
    const int n_pool = static_cast<int>(output_pool.size());
    if (n_pool <= 0) {
        return {};
    }
    if (end_patch < 0 || end_patch > n_pool) {
        end_patch = n_pool;
    }
    if (start_patch < 0) {
        start_patch = 0;
    }
    if (start_patch >= end_patch) {
        return {};
    }

    const int fdim         = feat_dim();
    const int psize        = patch_size();
    const int n_patches    = end_patch - start_patch;
    const int total_frames = n_patches * psize;

    std::vector<float> latents(static_cast<size_t>(total_frames) * static_cast<size_t>(fdim), 0.0f);
    for (int p = 0; p < n_patches; ++p) {
        const std::vector<float> & patch = output_pool[static_cast<size_t>(start_patch + p)];
        if (patch.size() != static_cast<size_t>(fdim * psize)) {
            fail("output_pool contains an invalid latent patch");
            return {};
        }
        for (int t = 0; t < psize; ++t) {
            const int frame = p * psize + t;
            for (int c = 0; c < fdim; ++c) {
                latents[static_cast<size_t>(frame) + static_cast<size_t>(c) * static_cast<size_t>(total_frames)] =
                    patch[static_cast<size_t>(c) + static_cast<size_t>(t) * static_cast<size_t>(fdim)];
            }
        }
    }

#if defined(VOXCPM2_HAVE_AXERA)
    if (acoustic_npu && fdim == 64 && psize == 4 && (target_sr <= 0 || target_sr == 48000)) {
        axera::vox_acoustic * a = static_cast<axera::vox_acoustic *>(acoustic_npu);
        const int batch_frames = axera::vox_acoustic_vae_batch_frames(a);
        std::vector<float> result(static_cast<size_t>(total_frames) * 1920);
        if (batch_frames >= 5) {
            // One call decodes `batch_frames` latent frames; the tail repeats the
            // last frame, which cannot change earlier samples of a causal decoder.
            axera::vox_acoustic_vae_batch_reset(a);
            std::vector<float> chunk(static_cast<size_t>(batch_frames) * fdim);
            std::vector<float> pcm_chunk(static_cast<size_t>(batch_frames) * 1920);
            for (int f0 = 0; f0 < total_frames; f0 += batch_frames) {
                const int n = std::min(batch_frames, total_frames - f0);
                for (int t = 0; t < batch_frames; ++t) {
                    const int want = std::min(f0 + t, total_frames - 1);
                    for (int c = 0; c < fdim; ++c) {
                        chunk[static_cast<size_t>(t) * fdim + c] = latents[static_cast<size_t>(want) +
                                                                         static_cast<size_t>(c) * total_frames];
                    }
                }
                if (!axera::vox_acoustic_vae_batch(a, chunk.data(), pcm_chunk.data())) {
                    fail("AudioVAE batched NPU decode failed");
                    return {};
                }
                std::copy_n(pcm_chunk.data(), static_cast<size_t>(n) * 1920,
                            result.data() + static_cast<size_t>(f0) * 1920);
            }
            return result;
        }
        axera::vox_acoustic_vae_reset(a);
        for (int p = 0; p < n_patches; ++p) {
            const std::vector<float> & patch = output_pool[static_cast<size_t>(start_patch + p)];
            if (!axera::vox_acoustic_vae(a, patch.data(), result.data() + static_cast<size_t>(p) * 7680)) {
                fail("AudioVAE NPU decode failed");
                return {};
            }
        }
        return result;
    }
#endif
    GgmlContextGuard ctx_guard(kLargeGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        fail("failed to create AudioVAE decode context");
        return {};
    }

    ggml_tensor * latents_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, total_frames, fdim);
    ggml_set_input(latents_t);
    ggml_tensor * waveform =
        audio_vae.decode(ctx, latents_t, target_sr > 0 ? target_sr : audio_vae.config.output_sample_rate());

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_set_output(waveform);
    ggml_build_forward_expand(graph, waveform);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!galloc) {
        fail("failed to create AudioVAE decode graph allocator");
        return {};
    }
    if (!ggml_gallocr_reserve(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to reserve AudioVAE decode graph memory");
        return {};
    }
    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to allocate AudioVAE decode graph tensors");
        return {};
    }

    ggml_backend_tensor_set(latents_t, latents.data(), 0, latents.size() * sizeof(float));
    audio_vae.prepare_decode_inputs();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE decode graph compute failed");
        return {};
    }

    auto result = tensor_to_vector(waveform);
    ggml_gallocr_free(galloc);
    return result;
}

std::vector<float> VoxCPM2Runtime::decode_to_waveform(int target_sr) {
    return decode_pool_range_to_waveform(0, -1, target_sr);
}

std::vector<float> VoxCPM2Runtime::decode_patch_streaming(const std::vector<float> & patch, int target_sr) {
    VoxProfScope prof_vae(&g_prof.vae_ms);
    clear_error();
    if (!is_initialized) {
        fail("runtime is not initialized");
        return {};
    }

    const int fdim  = feat_dim();
    const int psize = patch_size();
    if (patch.size() != static_cast<size_t>(fdim) * static_cast<size_t>(psize)) {
        fail("streaming decode received an invalid latent patch");
        return {};
    }

#if defined(VOXCPM2_HAVE_AXERA)
    if (acoustic_npu && fdim == 64 && psize == 4 && (target_sr <= 0 || target_sr == 48000)) {
        std::vector<float> pcm(7680);
        if (!axera::vox_acoustic_vae(static_cast<axera::vox_acoustic *>(acoustic_npu), patch.data(), pcm.data())) {
            fail("AudioVAE NPU streaming decode failed");
            return {};
        }
        return pcm;
    }
#endif

    std::vector<float> latents(static_cast<size_t>(psize) * static_cast<size_t>(fdim), 0.0f);
    for (int t = 0; t < psize; ++t) {
        for (int c = 0; c < fdim; ++c) {
            latents[static_cast<size_t>(t) + static_cast<size_t>(c) * static_cast<size_t>(psize)] =
                patch[static_cast<size_t>(c) + static_cast<size_t>(t) * static_cast<size_t>(fdim)];
        }
    }

    GgmlContextGuard ctx_guard(kLargeGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        fail("failed to create AudioVAE streaming decode context");
        return {};
    }

    ggml_tensor * latents_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, psize, fdim);
    ggml_set_input(latents_t);
    ggml_tensor * waveform =
        audio_vae.decode_chunk(ctx, latents_t, target_sr > 0 ? target_sr : audio_vae.config.output_sample_rate());

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_set_output(waveform);
    ggml_build_forward_expand(graph, waveform);
    // After the main chain: every slot is read at the top of the graph and
    // rewritten here, and ggml runs nodes in expansion order.
    audio_vae.stream_expand_updates(graph);

    // Slots must own their memory before the graph allocator runs, or it would
    // place them itself and the carry would not survive the chunk.
    if (!audio_vae.stream_alloc()) {
        fail("failed to allocate AudioVAE streaming state");
        return {};
    }

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!galloc) {
        fail("failed to create AudioVAE streaming decode graph allocator");
        return {};
    }
    if (!ggml_gallocr_reserve(galloc, graph) || !ggml_gallocr_alloc_graph(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to allocate AudioVAE streaming decode graph");
        return {};
    }

    ggml_backend_tensor_set(latents_t, latents.data(), 0, latents.size() * sizeof(float));
    audio_vae.prepare_decode_inputs();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE streaming decode graph compute failed");
        return {};
    }

    auto result = tensor_to_vector(waveform);
    ggml_gallocr_free(galloc);
    return result;
}

std::vector<float> VoxCPM2Runtime::decode_latent_frames_streaming(
        const std::vector<float> & frames, int n_frames, int target_sr) {
    VoxProfScope prof_vae(&g_prof.vae_ms);
    clear_error();
    const int fdim  = feat_dim();
    const int psize = patch_size();
    if (n_frames <= 0 || frames.size() != static_cast<size_t>(n_frames) * fdim) {
        fail("streaming decode received an invalid latent frame block");
        return {};
    }

#if defined(VOXCPM2_HAVE_AXERA)
    if (acoustic_npu && fdim == 64 && psize == 4 && (target_sr <= 0 || target_sr == 48000)) {
        auto * a = static_cast<axera::vox_acoustic *>(acoustic_npu);
        const int batch_frames = axera::vox_acoustic_vae_batch_frames(a);
        if (batch_frames >= n_frames) {
            std::vector<float> chunk(static_cast<size_t>(batch_frames) * fdim);
            std::vector<float> decoded(static_cast<size_t>(batch_frames) * 1920);
            std::copy_n(frames.begin(), static_cast<size_t>(n_frames) * fdim, chunk.begin());
            for (int frame = n_frames; frame < batch_frames; ++frame) {
                std::copy_n(chunk.begin() + static_cast<size_t>(n_frames - 1) * fdim, fdim,
                            chunk.begin() + static_cast<size_t>(frame) * fdim);
            }
            if (!axera::vox_acoustic_vae_batch(a, chunk.data(), decoded.data())) {
                fail("AudioVAE batched NPU streaming decode failed");
                return {};
            }
            decoded.resize(static_cast<size_t>(n_frames) * 1920);
            return decoded;
        }
    }
#endif

    fail("streaming latent block does not match an available AudioVAE decoder");
    return {};
}

std::vector<float> VoxCPM2Runtime::encode_reference_audio(const std::vector<float> & reference_wav, int sample_rate) {
    VoxProfScope prof_encode(&g_prof.encode_ms);
    clear_error();
    if (!is_initialized) {
        fail("runtime is not initialized");
        return {};
    }
    if (reference_wav.empty()) {
        fail("reference_wav must not be empty");
        return {};
    }

    const int          actual_sample_rate = sample_rate > 0 ? sample_rate : audio_vae.config.sample_rate;
    std::vector<float> audio = resample_mono_linear(reference_wav, actual_sample_rate, audio_vae.config.sample_rate);
    const int          audio_patch_len = patch_size() * audio_vae.config.hop_length();
    if (audio_patch_len <= 0) {
        fail("invalid AudioVAE hop length or patch size");
        return {};
    }
    const size_t patch_len = static_cast<size_t>(audio_patch_len);
    const size_t aligned   = ((audio.size() + patch_len - 1) / patch_len) * patch_len;
    audio.resize(aligned, 0.0f);
    trace_dump("audio_vae_encoder_input", audio);

#if defined(VOXCPM2_HAVE_AXERA)
    if (acoustic_npu) {
        auto * a = static_cast<axera::vox_acoustic *>(acoustic_npu);
        if (!axera::vox_acoustic_has_vae_encoder(a)) {
            fail("acoustic manifest has no AudioVAE encoder kernel");
            return {};
        }
        const size_t patches = audio.size() / patch_len;
        std::vector<float> result(patches * static_cast<size_t>(patch_size()) * feat_dim());
        axera::vox_acoustic_vae_encode_reset(a);
        for (size_t p = 0; p < patches; ++p) {
            if (!axera::vox_acoustic_vae_encode_patch(
                    a, audio.data() + p * patch_len,
                    result.data() + p * static_cast<size_t>(patch_size()) * feat_dim())) {
                fail("AudioVAE encoder NPU kernel failed");
                return {};
            }
        }
        trace_dump("audio_vae_encoder_latent", result);
        return result;
    }
#endif

    GgmlContextGuard ctx_guard(kLargeGraphMem, true);
    ggml_context *   ctx = ctx_guard.get();
    if (!ctx) {
        fail("failed to create AudioVAE encode context");
        return {};
    }

    ggml_tensor * waveform_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, static_cast<int64_t>(audio.size()));
    ggml_set_input(waveform_t);
    ggml_tensor * latent      = audio_vae.encode(ctx, waveform_t);
    ggml_tensor * patch_major = ggml_cont(ctx, ggml_transpose(ctx, latent));

    ggml_cgraph * graph = ggml_new_graph_custom(ctx, kLargeGraphNodes, false);
    ggml_set_output(patch_major);
    ggml_build_forward_expand(graph, patch_major);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!galloc) {
        fail("failed to create AudioVAE encode graph allocator");
        return {};
    }
    if (!ggml_gallocr_reserve(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to reserve AudioVAE encode graph memory");
        return {};
    }
    if (!ggml_gallocr_alloc_graph(galloc, graph)) {
        ggml_gallocr_free(galloc);
        fail("failed to allocate AudioVAE encode graph tensors");
        return {};
    }

    ggml_backend_tensor_set(waveform_t, audio.data(), 0, audio.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE encode graph compute failed");
        return {};
    }

    const int total_latent_frames = static_cast<int>(latent->ne[0]);
    const int latent_dim          = static_cast<int>(latent->ne[1]);
    if (latent_dim != feat_dim()) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE reference latent dimension does not match VoxCPM2 feat_dim");
        return {};
    }
    if (total_latent_frames <= 0 || total_latent_frames % patch_size() != 0) {
        ggml_gallocr_free(galloc);
        fail("AudioVAE reference latent frames are not divisible by patch_size");
        return {};
    }

    auto result = tensor_to_vector(patch_major);
    ggml_gallocr_free(galloc);
    return result;
}

std::vector<int32_t> VoxCPM2Runtime::expand_multichar_cjk_tokens(const std::vector<int32_t> & ids) const {
    std::vector<int32_t> expanded;
    expanded.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t id = ids[i];
        const auto    it = cjk_split_map.find(id);
        if (it == cjk_split_map.end()) {
            const auto prefix_it = cjk_prefix_single_split_map.find(id);
            if (prefix_it != cjk_prefix_single_split_map.end() && i + 1 < ids.size() &&
                cjk_token_ids.find(ids[i + 1]) != cjk_token_ids.end()) {
                expanded.insert(expanded.end(), prefix_it->second.begin(), prefix_it->second.end());
            } else {
                expanded.push_back(id);
            }
        } else {
            expanded.insert(expanded.end(), it->second.begin(), it->second.end());
        }
    }
    return expanded;
}

std::vector<int32_t> VoxCPM2Runtime::tokenize_text(const std::string & text, bool add_special, bool parse_special) {
    clear_error();
    if (!is_initialized) {
        fail("runtime is not initialized");
        return {};
    }
    if (!tokenizer_available || !base_lm.vocab) {
        fail("text tokenization is unavailable; re-export BaseLM GGUF with tokenizer.json metadata");
        return {};
    }

    std::vector<llama_token> tokens(static_cast<size_t>(text.size()) + 8);
    int32_t n_tokens = llama_tokenize(base_lm.vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
                                      static_cast<int32_t>(tokens.size()), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        fail("text tokenization overflowed int32_t token count");
        return {};
    }
    if (n_tokens < 0) {
        tokens.resize(static_cast<size_t>(-n_tokens));
        n_tokens = llama_tokenize(base_lm.vocab, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
                                  static_cast<int32_t>(tokens.size()), add_special, parse_special);
    }
    if (n_tokens < 0) {
        fail("llama_tokenize failed");
        return {};
    }

    tokens.resize(static_cast<size_t>(n_tokens));
    std::vector<int32_t> ids(tokens.begin(), tokens.end());
    return expand_multichar_cjk_tokens(ids);
}

bool VoxCPM2Runtime::build_reference_prefill_inputs(const std::vector<int32_t> & text_token_ids,
                                                    const std::vector<float> &   reference_feat,
                                                    bool                         append_audio_start,
                                                    VoxCPM2PrefillInputs &       inputs) {
    inputs = {};
    if (text_token_ids.empty()) {
        return fail("text tokenization produced no tokens");
    }

    const int    patch_elems = feat_dim() * patch_size();
    const size_t stride      = static_cast<size_t>(patch_elems);
    if (patch_elems <= 0) {
        return fail("invalid feat_dim or patch_size");
    }
    if (reference_feat.empty() || (reference_feat.size() % stride) != 0) {
        return fail("reference features must contain whole VoxCPM2 latent patches");
    }

    const int reference_frames = static_cast<int>(reference_feat.size() / stride);
    if (reference_frames <= 0) {
        return fail("reference features are empty");
    }

    std::vector<int32_t> prompt = text_token_ids;
    if (append_audio_start && (prompt.empty() || prompt.back() != kAudioStartToken)) {
        prompt.push_back(kAudioStartToken);
    }

    const int seq_len = reference_frames + 2 + static_cast<int>(prompt.size());
    inputs.token_ids.reserve(static_cast<size_t>(seq_len));
    inputs.text_mask.reserve(static_cast<size_t>(seq_len));
    inputs.feat_mask.reserve(static_cast<size_t>(seq_len));
    inputs.audio_feat.reserve(static_cast<size_t>(seq_len) * stride);

    const auto append_zero_patch = [&]() {
        inputs.audio_feat.insert(inputs.audio_feat.end(), stride, 0.0f);
    };

    inputs.token_ids.push_back(kRefAudioStartToken);
    inputs.text_mask.push_back(1);
    inputs.feat_mask.push_back(0);
    append_zero_patch();

    for (int i = 0; i < reference_frames; ++i) {
        inputs.token_ids.push_back(0);
        inputs.text_mask.push_back(0);
        inputs.feat_mask.push_back(1);
        const size_t offset = static_cast<size_t>(i) * stride;
        inputs.audio_feat.insert(inputs.audio_feat.end(), reference_feat.begin() + static_cast<std::ptrdiff_t>(offset),
                                 reference_feat.begin() + static_cast<std::ptrdiff_t>(offset + stride));
    }

    inputs.token_ids.push_back(kRefAudioEndToken);
    inputs.text_mask.push_back(1);
    inputs.feat_mask.push_back(0);
    append_zero_patch();

    for (const int32_t token : prompt) {
        inputs.token_ids.push_back(token);
        inputs.text_mask.push_back(1);
        inputs.feat_mask.push_back(0);
        append_zero_patch();
    }

    return true;
}

bool VoxCPM2Runtime::build_continuation_prefill_inputs(const std::vector<int32_t> & text_token_ids,
                                                       const std::vector<float> &   prompt_feat,
                                                       bool                         append_audio_start,
                                                       VoxCPM2PrefillInputs &       inputs) {
    // Mirrors Python continuation mode (voxcpm2.py:589-623). The text segment
    // (already the tokenized prompt_text + target_text concatenation) is laid on
    // the text track, followed by audio_start, then the prompt-audio VAE features
    // on the audio track. audio_start (token 101) marks the text/audio boundary.
    inputs = {};
    if (text_token_ids.empty()) {
        return fail("text tokenization produced no tokens");
    }

    const int    patch_elems = feat_dim() * patch_size();
    const size_t stride      = static_cast<size_t>(patch_elems);
    if (patch_elems <= 0) {
        return fail("invalid feat_dim or patch_size");
    }
    if (prompt_feat.empty() || (prompt_feat.size() % stride) != 0) {
        return fail("prompt features must contain whole VoxCPM2 latent patches");
    }

    const int prompt_frames = static_cast<int>(prompt_feat.size() / stride);
    if (prompt_frames <= 0) {
        return fail("prompt features are empty");
    }

    // text region = [tokens..., audio_start]; matches Python text_length, which
    // includes audio_start (text_token cat audio_start_token before text_length).
    std::vector<int32_t> text_segment = text_token_ids;
    if (append_audio_start && (text_segment.empty() || text_segment.back() != kAudioStartToken)) {
        text_segment.push_back(kAudioStartToken);
    }

    const int text_length = static_cast<int>(text_segment.size());
    const int seq_len      = text_length + prompt_frames;
    inputs.token_ids.reserve(static_cast<size_t>(seq_len));
    inputs.text_mask.reserve(static_cast<size_t>(seq_len));
    inputs.feat_mask.reserve(static_cast<size_t>(seq_len));
    inputs.audio_feat.reserve(static_cast<size_t>(seq_len) * stride);

    const auto append_zero_patch = [&]() {
        inputs.audio_feat.insert(inputs.audio_feat.end(), stride, 0.0f);
    };

    // Text region: text tokens (incl. audio_start), text_mask=1, feat_mask=0,
    // zero audio patches (text_pad_feat in Python).
    for (const int32_t token : text_segment) {
        inputs.token_ids.push_back(token);
        inputs.text_mask.push_back(1);
        inputs.feat_mask.push_back(0);
        append_zero_patch();
    }

    // Prompt-audio region: pad token 0 (prompt_pad_token), text_mask=0, feat_mask=1,
    // carrying the prompt VAE features (prompt_feat) on the audio track.
    for (int i = 0; i < prompt_frames; ++i) {
        inputs.token_ids.push_back(0);
        inputs.text_mask.push_back(0);
        inputs.feat_mask.push_back(1);
        const size_t offset = static_cast<size_t>(i) * stride;
        inputs.audio_feat.insert(inputs.audio_feat.end(), prompt_feat.begin() + static_cast<std::ptrdiff_t>(offset),
                                 prompt_feat.begin() + static_cast<std::ptrdiff_t>(offset + stride));
    }

    return true;
}

std::vector<float> VoxCPM2Runtime::generate_tokens(const std::vector<int32_t> &  token_ids,
                                                   const VoxCPM2GenerateParams & params) {
    vox_prof_begin();
    VoxProfReport prof_report{"tokens"};
    clear_error();
    if (params.seed != 0) {
        rng.seed(params.seed);
    }

    // Auto-compute max_steps from text token count if not explicitly overridden.
    // VoxCPM.cpp: max_len = text_tokens * ratio + 10, capped at 2000.
    VoxCPM2GenerateParams effective_params = params;
    if (params.max_steps >= 200) {  // default; user did not override via --steps
        const int n_text_tokens    = static_cast<int>(token_ids.size());
        const int auto_steps       = std::max(15, n_text_tokens * 3 + 15);
        effective_params.max_steps = std::min(auto_steps, params.max_steps);
        LOG_INF("VoxCPM2Runtime: auto max_steps=%d (text_tokens=%d)\n", effective_params.max_steps, n_text_tokens);
    }

    std::vector<int32_t> prompt = token_ids;
    if (params.append_audio_start && (prompt.empty() || prompt.back() != kAudioStartToken)) {
        prompt.push_back(kAudioStartToken);
    }
    if (!prefill_tokens(prompt)) {
        return {};
    }
    decode_loop(effective_params, nullptr);
    if (!last_error_msg.empty()) {
        return {};
    }
    return decode_to_waveform(effective_params.target_sr);
}

std::vector<float> VoxCPM2Runtime::generate(const std::string & text, const VoxCPM2GenerateParams & params) {
    std::vector<int32_t> token_ids = tokenize_text(text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return {};
    }
    return generate_tokens(token_ids, params);
}

std::vector<float> VoxCPM2Runtime::generate_with_clone(const std::string &           text,
                                                       const std::vector<float> &    reference_wav,
                                                       const VoxCPM2GenerateParams & params) {
    vox_prof_begin();
    VoxProfReport prof_report{"clone"};
    std::vector<int32_t> token_ids = tokenize_text(text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return {};
    }

    std::vector<float> reference_feat = encode_reference_audio(reference_wav, params.reference_sample_rate);
    if (reference_feat.empty()) {
        return {};
    }

    VoxCPM2PrefillInputs inputs;
    if (!build_reference_prefill_inputs(token_ids, reference_feat, params.append_audio_start, inputs)) {
        return {};
    }

    if (params.seed != 0) {
        rng.seed(params.seed);
    }
    if (!prefill(inputs)) {
        return {};
    }
    decode_loop(params, nullptr);
    if (!last_error_msg.empty()) {
        return {};
    }
    return decode_to_waveform(params.target_sr);
}

std::vector<float> VoxCPM2Runtime::generate_with_continuation(const std::string &           target_text,
                                                             const std::string &           prompt_text,
                                                             const std::vector<float> &    prompt_wav,
                                                             const VoxCPM2GenerateParams & params) {
    vox_prof_begin();
    VoxProfReport prof_report{"continuation"};
    // Continuation-mode voice cloning (Python voxcpm2.py:589-623 / 668-676).
    // Tokenize the CONCATENATED string (prompt_text + target_text) ONCE so that
    // CJK multi-char expansion applies to the joined string — do NOT tokenize the
    // two strings separately and concatenate token ids.
    const std::string    joined_text = prompt_text + target_text;
    std::vector<int32_t> token_ids   = tokenize_text(joined_text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return {};
    }

    // VAE-encode the prompt audio with the existing reference-audio encoder.
    std::vector<float> prompt_feat = encode_reference_audio(prompt_wav, params.reference_sample_rate);
    if (prompt_feat.empty()) {
        return {};
    }

    VoxCPM2PrefillInputs inputs;
    if (!build_continuation_prefill_inputs(token_ids, prompt_feat, params.append_audio_start, inputs)) {
        return {};
    }

    if (params.seed != 0) {
        rng.seed(params.seed);
    }
    if (!prefill(inputs)) {
        return {};
    }
    decode_loop(params, nullptr);
    if (!last_error_msg.empty()) {
        return {};
    }

    // Head-trim note (Python voxcpm2.py::_generate / _inference):
    //   For continuation, Python pre-seeds pred_feat_seq with the last
    //   context_len = min(streaming_prefix_len - 1, n_prompt_patches) PROMPT audio
    //   patches, decodes the whole sequence, then trims decode_patch_len*context_len
    //   leading samples to drop that regenerated prompt region.
    //   This C++ runtime does NOT pre-seed output_pool: prefill() seeds only
    //   prefix_feat_cond from the last prompt-audio patch (voxcpm2_runtime.cpp
    //   ~930-936) while output_pool starts empty, and the decode loop appends
    //   ONLY generated patches. decode_to_waveform() therefore already produces
    //   exactly the generated region — equivalent to Python's POST-trim output.
    //   So no explicit head-trim is applied here (same as the reference/clone
    //   path, which also never pre-seeds nor trims).
    return decode_to_waveform(params.target_sr);
}

bool VoxCPM2Runtime::decode_streaming_from_ready_state(const VoxCPM2GenerateParams &     params,
                                                       const VoxCPM2AudioChunkCallback & callback) {
    clear_error();
    if (!is_initialized || !state_ready) {
        return fail("streaming decode requires initialized runtime and successful prefill");
    }

#if defined(VOXCPM2_HAVE_AXERA)
    if (acoustic_npu && axera::vox_acoustic_has_vae_batch(static_cast<axera::vox_acoustic *>(acoustic_npu))) {
        auto * a = static_cast<axera::vox_acoustic *>(acoustic_npu);
        const int group_frames = axera::vox_acoustic_vae_batch_frames(a);
        axera::vox_acoustic_vae_batch_reset(a);
        std::vector<float> pending;
        bool sent_final = false;
        auto emit = [&](int n, bool final_chunk) -> bool {
            if (n <= 0) {
                return true;
            }
            std::vector<float> block(pending.begin(), pending.begin() + static_cast<size_t>(n) * feat_dim());
            pending.erase(pending.begin(), pending.begin() + static_cast<size_t>(n) * feat_dim());
            std::vector<float> chunk = decode_latent_frames_streaming(block, n, params.target_sr);
            if (chunk.empty()) {
                return false;
            }
            if (g_prof.enabled && g_prof.first_ms < 0.0) {
                g_prof.first_ms = vox_now_ms() - g_prof.start_ms;
            }
            if (callback && !callback(chunk, final_chunk)) {
                return false;
            }
            return true;
        };
        for (int i = 0; i < params.max_steps; ++i) {
            VoxCPM2DecodeStepResult step = decode_step(params);
            if (step.latent_patch.empty()) {
                break;
            }
            pending.insert(pending.end(), step.latent_patch.begin(), step.latent_patch.end());
            const bool is_final = params.stop_on_predictor && i > params.min_steps && step.should_stop;
            while (static_cast<int>(pending.size() / feat_dim()) >= group_frames) {
                const bool last = is_final && static_cast<int>(pending.size() / feat_dim()) == group_frames;
                if (!emit(group_frames, last)) {
                    return last_error_msg.empty();
                }
                if (last) {
                    sent_final = true;
                }
            }
            if (is_final) {
                const int left = static_cast<int>(pending.size() / feat_dim());
                if (left > 0 && !emit(left, true)) {
                    return last_error_msg.empty();
                }
                sent_final = true;
                break;
            }
        }
        if (!last_error_msg.empty()) {
            return false;
        }
        const int left = static_cast<int>(pending.size() / feat_dim());
        if (left > 0) {
            if (!emit(left, true)) {
                return false;
            }
            sent_final = true;
        }
        if (callback && !sent_final) {
            callback({}, true);
        }
        return true;
    }
#endif

    // Stateful AudioVAE decode: each patch is decoded once, with the causal convs
    // carrying their left context across chunks. Re-decoding a window of patches
    // per step (the previous approach) cost N× the VAE work and only approximated
    // the seam, since every chunk restarted from zero padding.
    if (!audio_vae.stream_begin()) {
        return fail("failed to start AudioVAE streaming decode");
    }
    struct StreamGuard {
        AudioVAEModel & vae;
        ~StreamGuard() { vae.stream_end(); }
    } stream_guard{ audio_vae };

    bool sent_final = false;
    for (int i = 0; i < params.max_steps; ++i) {
        VoxCPM2DecodeStepResult step = decode_step(params);
        if (step.latent_patch.empty()) {
            break;
        }

        std::vector<float> chunk = decode_patch_streaming(step.latent_patch, params.target_sr);
        if (chunk.empty()) {
            if (!last_error_msg.empty()) {
                return false;
            }
            break;
        }

        if (g_prof.enabled && g_prof.first_ms < 0.0) {
            g_prof.first_ms = vox_now_ms() - g_prof.start_ms;
        }
        const bool is_final = params.stop_on_predictor && i > params.min_steps && step.should_stop;
        if (callback && (!chunk.empty() || is_final)) {
            if (!callback(chunk, is_final)) {
                // Consumer cancelled (client gone): stop decoding, not an error.
                return true;
            }
        }
        if (is_final) {
            sent_final = true;
            break;
        }
    }

    if (!last_error_msg.empty()) {
        return false;
    }
    if (callback && !sent_final) {
        callback({}, true);
    }
    return true;
}

bool VoxCPM2Runtime::generate_tokens_streaming(const std::vector<int32_t> &      token_ids,
                                               const VoxCPM2AudioChunkCallback & callback,
                                               const VoxCPM2GenerateParams &     params) {
    vox_prof_begin();
    VoxProfReport prof_report{"stream"};
    clear_error();
    if (params.seed != 0) {
        rng.seed(params.seed);
    }

    std::vector<int32_t> prompt = token_ids;
    if (params.append_audio_start && (prompt.empty() || prompt.back() != kAudioStartToken)) {
        prompt.push_back(kAudioStartToken);
    }
    if (!prefill_tokens(prompt)) {
        return false;
    }
    return decode_streaming_from_ready_state(params, callback);
}

bool VoxCPM2Runtime::generate_streaming(const std::string &               text,
                                        const VoxCPM2AudioChunkCallback & callback,
                                        const VoxCPM2GenerateParams &     params) {
    std::vector<int32_t> token_ids = tokenize_text(text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return false;
    }
    return generate_tokens_streaming(token_ids, callback, params);
}

bool VoxCPM2Runtime::generate_with_clone_streaming(const std::string &               text,
                                                   const std::vector<float> &        reference_wav,
                                                   const VoxCPM2AudioChunkCallback & callback,
                                                   const VoxCPM2GenerateParams &     params) {
    vox_prof_begin();
    VoxProfReport prof_report{"clone_stream"};
    clear_error();
    std::vector<int32_t> token_ids = tokenize_text(text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return false;
    }

    std::vector<float> reference_feat = encode_reference_audio(reference_wav, params.reference_sample_rate);
    if (reference_feat.empty()) {
        return false;
    }

    VoxCPM2PrefillInputs inputs;
    if (!build_reference_prefill_inputs(token_ids, reference_feat, params.append_audio_start, inputs)) {
        return false;
    }

    if (params.seed != 0) {
        rng.seed(params.seed);
    }
    if (!prefill(inputs)) {
        return false;
    }
    return decode_streaming_from_ready_state(params, callback);
}

bool VoxCPM2Runtime::generate_with_continuation_streaming(const std::string &               target_text,
                                                          const std::string &               prompt_text,
                                                          const std::vector<float> &        prompt_wav,
                                                          const VoxCPM2AudioChunkCallback & callback,
                                                          const VoxCPM2GenerateParams &     params) {
    vox_prof_begin();
    VoxProfReport prof_report{"continuation_stream"};
    clear_error();
    // Same tokenize-once rule as generate_with_continuation (CJK expansion on joined string).
    const std::string    joined_text = prompt_text + target_text;
    std::vector<int32_t> token_ids   = tokenize_text(joined_text, false, true);
    if (token_ids.empty()) {
        if (last_error_msg.empty()) {
            fail("text tokenization produced no tokens");
        }
        return false;
    }

    std::vector<float> prompt_feat = encode_reference_audio(prompt_wav, params.reference_sample_rate);
    if (prompt_feat.empty()) {
        return false;
    }

    VoxCPM2PrefillInputs inputs;
    if (!build_continuation_prefill_inputs(token_ids, prompt_feat, params.append_audio_start, inputs)) {
        return false;
    }

    if (params.seed != 0) {
        rng.seed(params.seed);
    }
    if (!prefill(inputs)) {
        return false;
    }
    return decode_streaming_from_ready_state(params, callback);
}

void VoxCPM2Runtime::free() {
    cached_front_half.free_graph();
    reset_state();
#if defined(VOXCPM2_HAVE_AXERA)
    if (acoustic_npu) {
        axera::vox_acoustic_close(static_cast<axera::vox_acoustic *>(acoustic_npu));
        acoustic_npu = nullptr;
    }
#endif
    audio_vae.free();
    stop_predictor.free();
    projections.free();
    loc_dit.free();
    loc_enc.free();
    residual_lm.free();
    fsq.free();
    token_embeddings.free();
    base_lm.free();

    if (backend) {
        ggml_backend_free(backend);
        backend = nullptr;
    }

    is_initialized      = false;
    state_ready         = false;
    tokenizer_available = false;
    cjk_split_map.clear();
    cjk_prefix_single_split_map.clear();
    cjk_token_ids.clear();
    embedding_scale = kDefaultEmbeddingScale;
}

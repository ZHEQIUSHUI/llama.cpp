// Axera NPU backend: backend, device and registry (the design: ggml-axera-impl.h)

#include "ggml-axera-impl.h"
#include "core/manifest.h"
#include "core/npu_sampling.h"
#include "models/model.h"
#include "core/argmax_state.h"
#include "core/dflash_bridge.h"
#include "models/deepseek_v4_1_flash/dsv41_plan.h"
#include "models/deepseek_v4_1_flash/dsv41_mp.h"

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

// The clip graph hands the u8 ViT its source frames without materializing a normalized F32 image.  The scheduler runs
// the adapter on this thread immediately after the setter, so a thread-local keeps concurrent servers independent.
static thread_local std::vector<ggml_axera_raw_frame> g_raw_frames;

bool ggml_backend_axera_vit_raw_u8(void) {
    const axera::manifest * m = axera::kernels();
    if (!m || !m->has("vit")) {
        return false;
    }
    const axera::kernel & k = m->get("vit");
    const int frames = k.find_input("frames");
    if (frames >= 0) {
        const AX_ENGINE_IOMETA_T & mt = k.info->pInputs[frames];
        return mt.eDataType == AX_ENGINE_DT_UINT8 && mt.nShapeSize == 4 && mt.pShape[0] == 2 &&
               mt.pShape[1] == 256 && mt.pShape[2] == 448 && mt.pShape[3] == 3;
    }
    // The F32-input U16 kernel has the same one-tubelet geometry.  Its adapter also accepts the raw frames and does
    // the normalization while packing the patch rows, so mtmd does not need to materialize a normalized F32 image.
    const int pixel = k.find_input("pixel");
    if (pixel >= 0) {
        const AX_ENGINE_IOMETA_T & mt = k.info->pInputs[pixel];
        return mt.eDataType == AX_ENGINE_DT_FLOAT32 && mt.nShapeSize == 2 && mt.pShape[0] == 448 &&
               mt.pShape[1] == 1536;
    }
    return false;
}

bool ggml_backend_axera_vit_fixed_geometry(int32_t * width, int32_t * height, int32_t * frames) {
    if (width)  *width  = 0;
    if (height) *height = 0;
    if (frames) *frames = 0;

    const axera::manifest * m = axera::kernels();
    if (!m || !m->has("vit")) {
        return false;
    }
    const axera::kernel & k = m->get("vit");
    const int feat = k.find_output("feat");
    if (feat < 0) {
        return false;
    }
    const AX_ENGINE_IOMETA_T & fm = k.info->pOutputs[feat];
    if (fm.eDataType != AX_ENGINE_DT_FLOAT32 || fm.nShapeSize != 2 || fm.pShape[0] != 112 || fm.pShape[1] != 10240) {
        return false;
    }

    const int raw = k.find_input("frames");
    if (raw >= 0) {
        const AX_ENGINE_IOMETA_T & mt = k.info->pInputs[raw];
        if (mt.eDataType == AX_ENGINE_DT_UINT8 && mt.nShapeSize == 4 && mt.pShape[0] == 2 &&
            mt.pShape[1] == 256 && mt.pShape[2] == 448 && mt.pShape[3] == 3) {
            if (width)  *width  = 448;
            if (height) *height = 256;
            if (frames) *frames = 2;
            return true;
        }
    }

    const int pixel = k.find_input("pixel");
    if (pixel >= 0) {
        const AX_ENGINE_IOMETA_T & mt = k.info->pInputs[pixel];
        if (mt.eDataType == AX_ENGINE_DT_FLOAT32 && mt.nShapeSize == 2 && mt.pShape[0] == 448 &&
            mt.pShape[1] == 1536) {
            if (width)  *width  = 448;
            if (height) *height = 256;
            if (frames) *frames = 2;
            return true;
        }
    }
    return false;
}

void ggml_backend_axera_set_raw_frames(const ggml_axera_raw_frame * frames, int32_t n) {
    g_raw_frames.clear();
    if (frames && n > 0) {
        g_raw_frames.assign(frames, frames + n);
    }
}

const ggml_axera_raw_frame * ggml_backend_axera_raw_frames(int32_t * n) {
    *n = (int32_t) g_raw_frames.size();
    return g_raw_frames.data();
}

static const char * ggml_backend_axera_get_name(ggml_backend_t backend) {
    return GGML_AXERA_NAME;
    GGML_UNUSED(backend);
}

static bool axera_warmup = false;
static void axera_set_warmup(bool value) { axera_warmup = value; }

static bool axera_dummy = false;
static void axera_set_dummy(bool value) { axera_dummy = value; }

namespace axera {
bool warmup_active() { return axera_warmup; }
bool dummy_active() { return axera_dummy; }
}

// every llama.cpp context of a model (the target and a speculative draft context) shares one adapter, and therefore
// one private state. A PARTIAL_ONLY checkpoint writes that state once: the first context to query it owns the blob,
// the other contexts report no backend state. Restores follow the blob's own count, so they do not consult this map.
static std::mutex                                     axera_state_owner_mu;
static std::map<const axera::model *, ggml_backend_t> axera_state_owner;
static std::vector<std::weak_ptr<axera::model>>       axera_live_models;

static void axera_register_model(const std::shared_ptr<axera::model> & m) {
    if (!m) {
        return;
    }
    std::lock_guard<std::mutex> lock(axera_state_owner_mu);
    bool found = false;
    for (auto it = axera_live_models.begin(); it != axera_live_models.end();) {
        auto sp = it->lock();
        if (!sp) {
            it = axera_live_models.erase(it);
        } else {
            if (sp.get() == m.get()) {
                found = true;
            }
            ++it;
        }
    }
    if (!found) {
        axera_live_models.push_back(m);
    }
}

static std::vector<std::shared_ptr<axera::model>> axera_snapshot_models() {
    std::vector<std::shared_ptr<axera::model>> out;
    std::lock_guard<std::mutex> lock(axera_state_owner_mu);
    for (auto it = axera_live_models.begin(); it != axera_live_models.end();) {
        auto sp = it->lock();
        if (!sp) {
            it = axera_live_models.erase(it);
        } else {
            out.push_back(std::move(sp));
            ++it;
        }
    }
    return out;
}

static void ggml_backend_axera_notify_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) {
    for (const auto & m : axera_snapshot_models()) {
        m->on_seq_rm(seq_id, p0, p1);
    }
}

static void ggml_backend_axera_notify_seq_keep(int32_t seq_id) {
    for (const auto & m : axera_snapshot_models()) {
        m->on_seq_keep(seq_id);
    }
}

static bool ggml_backend_axera_state_owner(ggml_backend_t backend, const axera::model * model) {
    std::lock_guard<std::mutex> lock(axera_state_owner_mu);
    auto [it, inserted] = axera_state_owner.emplace(model, backend);
    return inserted || it->second == backend;
}

static void ggml_backend_axera_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_axera_context *) backend->context;
    if (ctx) {
        std::lock_guard<std::mutex> lock(axera_state_owner_mu);
        for (auto it = axera_state_owner.begin(); it != axera_state_owner.end();) {
            it = it->second == backend ? axera_state_owner.erase(it) : std::next(it);
        }
    }
    delete ctx;
    delete backend;
}

// the whole graph on the kernel directory's model adapter
static enum ggml_status ggml_backend_axera_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_axera_context *) backend->context;
    ++axera_graph_epoch;
    static std::chrono::steady_clock::time_point last;
    const auto                                   t0 = std::chrono::steady_clock::now();
    if (!ctx->model) {
        ctx->model = axera::make_model(*axera::kernels());
        axera_register_model(ctx->model);
    }
    if (!ctx->state_model) {
        ctx->state_model = ctx->model->state_adapter(cgraph);
    }
    enum ggml_status st;
    {
        axera_timer tm("graph_compute");
        st = ctx->model->compute(cgraph);
    }
    {
        axera_timer tf("backend post-compute");
        static const bool bp = getenv("LLAMA_GRAPH_PROF") != nullptr;
        static int64_t    bp_n = 0, bp_us = 0;
        const int64_t     bp_t0 = bp && cgraph->n_nodes == 3846 ? std::chrono::duration_cast<std::chrono::microseconds>(
                                      std::chrono::steady_clock::now().time_since_epoch()).count() : 0;
        axera_flush_file_pages();  // the model's init is done: release its converted tensors' file pages once
        if (bp_t0 && ++bp_n % 32 == 0) {
            bp_us += (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now().time_since_epoch()).count() - bp_t0;
            fprintf(stderr, "backend flush: %.3f ms/graph (%lld)\n", bp_us / 1e3 / bp_n, (long long) bp_n);
        } else if (bp_t0) {
            bp_us += (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now().time_since_epoch()).count() - bp_t0;
        }
    }
    static const bool trace = std::getenv("GGML_AXERA_TRACE") != nullptr;  // every graph: nodes, host gap, run
    if (trace) {
        const auto now = std::chrono::steady_clock::now();
        fprintf(stderr, "axera trace: nodes %d gap %.3f ms run %.3f ms\n", cgraph->n_nodes,
                last.time_since_epoch().count() ? std::chrono::duration<double, std::milli>(t0 - last).count() : -1.0,
                std::chrono::duration<double, std::milli>(now - t0).count());
    }
    last = std::chrono::steady_clock::now();
    return st;
}

static struct ggml_backend_i axera_backend_i = {
    /* .get_name                = */ ggml_backend_axera_get_name,
    /* .free                    = */ ggml_backend_axera_free,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_axera_graph_compute,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .graph_optimize          = */ NULL,
};

static ggml_guid_t ggml_backend_axera_guid(void) {
    static ggml_guid guid = { 0x61, 0x78, 0x65, 0x72, 0x61, 0x2d, 0x6e, 0x70, 0x75, 0x2d, 0x38, 0x38, 0x36, 0x30, 0x00, 0x01 };
    return &guid;
}
ggml_backend_t ggml_backend_axera_init(void) {
    if (!axera::axcl_multichip_env_active() && !axera_runtime_init()) {
        return nullptr;
    }
    return new ggml_backend{
        /* .guid    = */ ggml_backend_axera_guid(),
        /* .iface   = */ axera_backend_i,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_axera_reg(), 0),
        /* .context = */ new ggml_backend_axera_context,
    };
}
bool ggml_backend_is_axera(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_axera_guid());
}

//
// device
//

static const char * ggml_backend_axera_device_get_name(ggml_backend_dev_t dev) {
    return GGML_AXERA_NAME;
    GGML_UNUSED(dev);
}

static const char * ggml_backend_axera_device_get_description(ggml_backend_dev_t dev) {
    return "Axera NPU";
    GGML_UNUSED(dev);
}

static void ggml_backend_axera_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    if (axera::axcl_multichip_env_active()) {
        // Multi-chip AXCL device memory is managed per-rank by mc_device_runtime (not single-chip CMM).
        *free  = (size_t) 64ULL << 30;
        *total = (size_t) 64ULL << 30;
        return;
    }
    axera_cmm_memory(free, total);
    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_axera_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_IGPU;  // device memory is host-visible CMM
    GGML_UNUSED(dev);
}

static ggml_backend_buffer_t ggml_backend_axera_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr,
                                                                            size_t size, size_t max_tensor_size) {
    return axera_mapped_buffer(ptr, size);
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
}

static void ggml_backend_axera_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_axera_device_get_name(dev);
    props->description = ggml_backend_axera_device_get_description(dev);
    props->type        = ggml_backend_axera_device_get_type(dev);
    props->device_id   = nullptr;
    ggml_backend_axera_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ false,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ true,  // the weights stay in the GGUF file mapping: the adapters convert what
        /* .events                = */ false,  // their kernels read into CMM
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_axera_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    return ggml_backend_axera_init();
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_axera_device_get_buffer_type(ggml_backend_dev_t dev) {
    return ggml_backend_axera_buffer_type();
    GGML_UNUSED(dev);
}

// the pooling inputs of an embeddings graph: the rows to pick (cls) or average (mean)
static bool axera_pooling_input(const ggml_tensor * t) {
    for (const char * n : { "inp_cls", "cls", "inp_mean", "mean" }) {
        if (strcmp(t->name, n) == 0) {
            return true;
        }
    }
    return false;
}

// a pooling op of an embeddings graph: after the final norm (result_norm), on the rows picked / averaged by the
// pooling inputs, up to the pooled output (and a rerank head): within 6 ops of a pooled result or a pooling input
static bool axera_pooling_walk(const ggml_tensor * op, int depth) {
    if (!op || depth > 6) {
        return false;
    }
    // (without pooling result_embd_pooled is the final norm itself, run by the template)
    const bool final_norm = op->op == GGML_OP_MUL && op->src[0] && op->src[0]->op == GGML_OP_RMS_NORM;
    if ((strcmp(op->name, "result_embd_pooled") == 0 && !final_norm) || strncmp(op->name, "result_norm (", 13) == 0) {
        return true;
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * src = op->src[s];
        if (src && ((src->op == GGML_OP_NONE && axera_pooling_input(src)) ||
                    (src->op != GGML_OP_NONE && axera_pooling_walk(src, depth + 1)))) {
            return true;
        }
    }
    return false;
}

// the walk's answer kept per node: walked from every node of a 1929-node graph it took 8 ms of the scheduler's split
// per batch. A node is walked again when its op or name changed (llama.cpp rebuilds the graph per batch, mostly at the
// same addresses with the same structure). Only the answer is kept, not distances: the walk stays six levels deep (a
// memoized walk over all sources did not end on mtmd's Qwen3-TTS generation graphs)
static bool axera_pooling_op(const ggml_tensor * op) {
    struct entry {
        ggml_op op;
        char    name[GGML_MAX_NAME];
        bool    pooling;
    };
    static std::unordered_map<const ggml_tensor *, entry> memo;  // the scheduler asks from one thread
    if (!op) {
        return false;
    }
    auto it = memo.find(op);
    if (it != memo.end() && it->second.op == op->op && strncmp(it->second.name, op->name, GGML_MAX_NAME) == 0) {
        return it->second.pooling;
    }
    entry & e = memo[op];
    e.op      = op->op;
    strncpy(e.name, op->name, GGML_MAX_NAME);
    e.pooling = axera_pooling_walk(op, 0);
    return e.pooling;
}

static bool ggml_backend_axera_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    // the model adapter runs the whole graph up to the logits or, for pooled embeddings, the final norm: the pooling
    // stays on the CPU
    return !axera_pooling_op(op);
    GGML_UNUSED(dev);
}

static bool ggml_backend_axera_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    // NPU kernels need physical addresses: CMM buffers, and the GGUF mapping whose weights the templates convert into
    // CMM. Activations from other host buffers are copied in by the
    // scheduler; the CPU backend in turn uses CMM buffers directly (they are host buffers).
    return buft == ggml_backend_axera_buffer_type() || buft == ggml_backend_axera_mapped_buffer_type() ||
           buft == ggml_backend_axera_lazy_buffer_type();
    GGML_UNUSED(dev);
}

static const struct ggml_backend_device_i ggml_backend_axera_device_i = {
    /* .get_name             = */ ggml_backend_axera_device_get_name,
    /* .get_description      = */ ggml_backend_axera_device_get_description,
    /* .get_memory           = */ ggml_backend_axera_device_get_memory,
    /* .get_type             = */ ggml_backend_axera_device_get_type,
    /* .get_props            = */ ggml_backend_axera_device_get_props,
    /* .init_backend         = */ ggml_backend_axera_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_axera_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ ggml_backend_axera_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_axera_device_supports_op,
    /* .supports_buft        = */ ggml_backend_axera_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ NULL,
    /* .event_free           = */ NULL,
    /* .event_synchronize    = */ NULL,
};

//
// reg
//

static const char * ggml_backend_axera_reg_get_name(ggml_backend_reg_t reg) {
    return GGML_AXERA_NAME;
    GGML_UNUSED(reg);
}

// a setup error the user fixes (no kernel directory, wrong path, NPU runtime down): one line and exit status 1, no
// abort backtrace
[[noreturn]] static void axera_config_error(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
    std::exit(1);
}

static size_t ggml_backend_axera_reg_get_device_count(ggml_backend_reg_t reg) {
    // Multi-chip AXCL mode (GGML_AXERA_AOT_MANIFEST or GGML_AXERA_MC_WORLD > 1): bypass single-chip AX_SYS/AX_ENGINE.
    if (axera::axcl_multichip_env_active()) {
        if (!axera::kernels()) {
            const char * aot = std::getenv("GGML_AXERA_AOT_MANIFEST");
            const char * dir = std::getenv("GGML_AXERA_KERNEL_DIR");
            axera_config_error("axera: multi-chip AXCL manifest load failed (GGML_AXERA_AOT_MANIFEST=%s, "
                               "GGML_AXERA_KERNEL_DIR=%s)\n",
                               aot ? aot : "", dir ? dir : "");
        }
        return 1;
    }
    // Single-chip AX8860 path: unchanged.
    const char * dir = std::getenv("GGML_AXERA_KERNEL_DIR");
    if (!dir || !dir[0]) {
        axera_config_error("axera: GGML_AXERA_KERNEL_DIR is not set; set it to the package's kernels directory "
                           "(*.axmodel + manifest.json). This build does not run models on the CPU\n");
    }
    if (!axera_runtime_init()) {
        axera_config_error("axera: the NPU runtime failed to initialize (GGML_AXERA_KERNEL_DIR=%s, LD_LIBRARY_PATH must "
                           "include /opt/lib). This build does not run models on the CPU\n", dir);
    }
    if (!axera::kernels()) {
        axera_config_error("axera: GGML_AXERA_KERNEL_DIR=%s has no manifest.json (wrong path or incomplete package). "
                           "This build does not run models on the CPU\n", dir);
    }
    return 1;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_axera_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);

    static ggml_backend_device ggml_backend_axera_device = {
        /* .iface   = */ ggml_backend_axera_device_i,
        /* .reg     = */ reg,
        /* .context = */ nullptr,
    };

    return &ggml_backend_axera_device;
    GGML_UNUSED(index);
}

// GGML_AXERA_KEEP_PAGES=1 restores pinning the weights left on the CPU (the token embeddings). By default their rows are
// read on demand and dropped after each use, so they neither stay resident nor keep the GGUF's pages in the cache
static bool ggml_backend_axera_pin_host_weights(void) {
    return axera_keep_pages();
}

// Resolve which leaf sub-model (e.g. target LLM vs DFlash draft) owns state for this backend context.
static axera::model * ggml_backend_axera_resolve_state_model(const ggml_backend_axera_context * ctx) {
    if (!ctx || !ctx->model) {
        return nullptr;
    }
    return ctx->state_model ? ctx->state_model : ctx->model.get();
}

// llama.cpp's state API: an adapter with private CMM caches appends this opaque blob to a sequence state, so a
// checkpoint / prompt-cache restore restores what the kernels read (KV pages, recurrent state, page restart point).
// Each leaf sub-model is owned by at most one backend so shared target/MTP contexts never duplicate a blob while
// independent target + DFlash contexts each save and restore their own state cleanly.
static size_t ggml_backend_axera_state_size(ggml_backend_t backend, int32_t seq_id, uint32_t flags) {
    auto *         ctx = (ggml_backend_axera_context *) backend->context;
    axera::model * sm  = ggml_backend_axera_resolve_state_model(ctx);
    if (!sm || !ggml_backend_axera_state_owner(backend, sm)) {
        return 0;
    }
    return sm->state_seq_size(seq_id, flags);
}

static size_t ggml_backend_axera_state_write(ggml_backend_t backend, int32_t seq_id, void * dst, size_t size,
                                             uint32_t flags) {
    auto *         ctx = (ggml_backend_axera_context *) backend->context;
    axera::model * sm  = ggml_backend_axera_resolve_state_model(ctx);
    if (!sm || !ggml_backend_axera_state_owner(backend, sm)) {
        return 0;
    }
    return sm->state_seq_write(seq_id, dst, size, flags);
}

static size_t ggml_backend_axera_state_read(ggml_backend_t backend, int32_t seq_id, const void * src, size_t size,
                                            uint32_t flags) {
    auto * ctx = (ggml_backend_axera_context *) backend->context;
    if (!ctx) {
        return 0;
    }
    if (!ctx->model && axera::kernels()) {
        ctx->model = axera::make_model(*axera::kernels());
        axera_register_model(ctx->model);
    }
    if (!ctx->model) {
        return 0;
    }
    axera::model * sm = ctx->model->state_adapter_for_blob(src, size);
    ctx->state_model  = sm;
    return sm ? sm->state_seq_read(seq_id, src, size, flags) : 0;
}

static void ggml_backend_axera_memory_seq_rm(ggml_backend_t backend, int32_t seq_id, int32_t p0, int32_t p1) {
    auto *         ctx = (ggml_backend_axera_context *) backend->context;
    axera::model * sm  = ggml_backend_axera_resolve_state_model(ctx);
    if (sm) {
        sm->memory_seq_rm(seq_id, p0, p1);
    }
}

static void ggml_backend_axera_memory_seq_cp(ggml_backend_t backend, int32_t seq_id_src, int32_t seq_id_dst,
                                             int32_t p0, int32_t p1) {
    auto *         ctx = (ggml_backend_axera_context *) backend->context;
    axera::model * sm  = ggml_backend_axera_resolve_state_model(ctx);
    if (sm) {
        sm->memory_seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

static void ggml_backend_axera_state_flush(ggml_backend_t backend) {
    auto *         ctx = (ggml_backend_axera_context *) backend->context;
    axera::model * sm  = ggml_backend_axera_resolve_state_model(ctx);
    if (sm && ggml_backend_axera_state_owner(backend, sm)) {
        sm->state_flush();
    }
}

static void ggml_backend_axera_state_commit(ggml_backend_t backend, int32_t seq_id, int64_t n_cells) {
    auto *         ctx = (ggml_backend_axera_context *) backend->context;
    axera::model * sm  = ggml_backend_axera_resolve_state_model(ctx);
    if (sm && ggml_backend_axera_state_owner(backend, sm)) {
        sm->state_seq_commit(seq_id, n_cells);
    }
}

// llama.cpp asks after a failed graph whether the failure was a sequence-state miss (a prompt whose page-start image
// is gone). The server turns that into "discard the slot's cache and replay the prompt", not an HTTP 500.
static int ggml_backend_axera_last_state_status(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_axera_context *) backend->context;
    return ctx && ctx->model ? ctx->model->last_state_status() : 0;
}

// llama.cpp tells each context's sequence count: the largest is kept (a padded prefill chunk needs one sequence)
static std::atomic<uint32_t> g_axera_n_seq_max{ 0 };
static std::atomic<uint32_t> g_axera_n_ctx_seq{ 0 };
static thread_local std::vector<int32_t> g_axera_ubatch_sids;

static void ggml_backend_axera_set_n_seq_max(uint32_t n) {
    uint32_t cur = g_axera_n_seq_max.load();
    while (n > cur && !g_axera_n_seq_max.compare_exchange_weak(cur, n)) {
    }
}

static void ggml_backend_axera_set_n_ctx_seq(uint32_t n) {
    g_axera_n_ctx_seq.store(n);
}

static void ggml_backend_axera_set_ubatch_seq_ids(const int32_t * ids, uint32_t n) {
    g_axera_ubatch_sids.assign(ids, ids + n);
}

static uint32_t ggml_backend_axera_get_n_seq_max_limit() {
    if (axera::axcl_multichip_env_active()) {
        if (const char * e = std::getenv("GGML_AXERA_MAX_SLOTS")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 8) {
                return (uint32_t) v;
            }
        }
        return 8u;
    }
    const axera::manifest * m = axera::kernels();
    const char * batch_role = (m && m->has("decode.batch16")) ? "decode.batch16"
                            : (m && m->has("decode.batch"))   ? "decode.batch"
                                                              : nullptr;
    if (batch_role) {
        const auto & ins = m->kernels.at(batch_role).in;
        // Qwen3.8-27B's slot-major state pool is [slots x 48 GDN layers] (Qwen3.6's is [slots x 30]): take the
        // model's own GDN layer count from its prefill kernel
        uint32_t gdn_layers = 30;
        if (m->model == "qwen38_27b" && m->has("prefill")) {
            for (const auto & d : m->kernels.at("prefill").in) {
                if (d.name == "b0_attn_state_in" && !d.shape.empty() && d.shape[0] > 0) {
                    gdn_layers = (uint32_t) d.shape[0];
                    break;
                }
            }
        }
        for (const auto & d : ins) {
            if (d.name == "b0_attn_state_in" && !d.shape.empty()) {
                return (uint32_t) (d.shape[0] / gdn_layers);
            }
        }
        for (const auto & d : ins) {
            if (d.name == "valid_kv_len" && !d.shape.empty() && d.shape[0] > 1) {
                return (uint32_t) d.shape[0];
            }
            if (d.name == "indptr" && !d.shape.empty() && d.shape[0] > 2) {
                return (uint32_t) (d.shape[0] - 1);
            }
        }
    }
    return 1;
}

static bool ggml_backend_axera_supports_ragged_hybrid() {
    const axera::manifest * m = axera::kernels();
    return m && (m->has("mixed.step") || m->has("mixed.step.t128"));
}

static int argmax_configure_c(int enabled, const int32_t * ids, int32_t n) {
    return axera::argmax_configure(enabled != 0, ids, n);
}

static void argmax_reset_c() {
    axera::argmax_reset();
}

static int argmax_take_c(int idx, const void * row_logits, int32_t * id, float * logit) {
    return axera::argmax_take(idx, row_logits, id, logit);
}

static void argmax_draft_scope_c(int on) {
    axera::argmax_draft_scope(on != 0);
}

static void argmax_chain_set_n_c(int n) {
    axera::argmax_chain_set_n(n);
}

static int argmax_chain_available_c() {
    return axera::argmax_chain_available() ? 1 : 0;
}

static int argmax_chain_take_c(int32_t * ids, float * logits, int max_n) {
    return axera::argmax_chain_take(ids, logits, max_n);
}

static int argmax_chain_direct_available_c(void) {
    return axera::argmax_chain_direct_available() ? 1 : 0;
}

static int argmax_chain_run_direct_c(int32_t first_id, int32_t pos0, const float * h_in,
                                     int n_chain, int32_t * out_ids) {
    return axera::argmax_chain_run_direct(first_id, pos0, h_in, n_chain, out_ids) ? 1 : 0;
}

static int argmax_chain_max_n_c(void) {
    return axera::argmax_chain_max();
}

static void argmax_set_batch_all_greedy_c(int all_greedy) {
    axera::argmax_set_batch_all_greedy(all_greedy != 0);
}

static void argmax_set_batch_greedy_mask_c(uint64_t mask, int n_rows) {
    axera::argmax_set_batch_greedy_mask(mask, n_rows);
}

static void argmax_set_batch_greedy_mask128_c(uint64_t mask_lo, uint64_t mask_hi, int n_rows) {
    axera::argmax_set_batch_greedy_mask128(mask_lo, mask_hi, n_rows);
}

static void argmax_set_ubatch_mode_c(int publish_ok, int direct_alias_ok) {
    axera::argmax_set_ubatch_mode(publish_ok != 0, direct_alias_ok != 0);
}

static void argmax_set_batch_suppress_c(const int32_t * ids, int32_t n) {
    axera::argmax_set_batch_suppress(ids, n);
}

static const ggml_axera_argmax g_axera_argmax = {
    /* .configure = */ argmax_configure_c,
    /* .reset     = */ argmax_reset_c,
    /* .take      = */ argmax_take_c,
    /* .draft_scope = */ argmax_draft_scope_c,
    /* .chain_set_n = */ argmax_chain_set_n_c,
    /* .chain_available = */ argmax_chain_available_c,
    /* .chain_take = */ argmax_chain_take_c,
    /* .chain_direct_available = */ argmax_chain_direct_available_c,
    /* .chain_run_direct = */ argmax_chain_run_direct_c,
    /* .chain_max_n = */ argmax_chain_max_n_c,
    /* .set_batch_all_greedy = */ argmax_set_batch_all_greedy_c,
    /* .set_batch_greedy_mask = */ argmax_set_batch_greedy_mask_c,
    /* .set_ubatch_mode = */ argmax_set_ubatch_mode_c,
    /* .set_batch_suppress = */ argmax_set_batch_suppress_c,
    /* .set_batch_greedy_mask128 = */ argmax_set_batch_greedy_mask128_c,
};

static int dflash_active_c() {
    if (axera::dflash_bridge_draft_registered()) {
        return 1;
    }
    const axera::manifest * m = axera::kernels();
    return (m && m->has("dflash.draft")) ? 1 : 0;
}

static void dflash_configure_c(const int32_t * target_layer_ids, uint32_t n_layers, int32_t block_size) {
    axera::dflash_bridge_configure(target_layer_ids, n_layers, block_size);
}

static int dflash_zero_copy_taps_c() {
    return axera::dflash_bridge_zero_copy_taps() ? 1 : 0;
}

static int dflash_commit_context_c(int32_t seq_id, int32_t row_beg, int32_t n_rows, const int32_t * pos) {
    return axera::dflash_bridge_commit_context(row_beg, n_rows, pos, seq_id) ? 1 : 0;
}

static void dflash_seq_rm_c(int32_t seq_id, int32_t pos_from) {
    axera::dflash_bridge_seq_rm(pos_from, seq_id);
}

static void dflash_set_greedy_draft_c(int enabled) {
    axera::dflash_bridge_set_greedy_draft(enabled != 0);
}

static int dflash_take_draft_ids_c(int32_t * ids, int32_t max_n) {
    return axera::dflash_bridge_take_draft_ids(ids, max_n);
}

static int32_t dflash_max_ctx_rows_c(void) {
    return axera::dflash_bridge_max_ctx_rows();
}

static void dflash_set_skip_prefill_taps_c(int skip) {
    axera::dflash_bridge_set_skip_prefill_taps(skip != 0);
}

static void dflash_set_slot_rem_after_c(int32_t seq_id, int32_t rem_after) {
    axera::dflash_bridge_set_slot_rem_after(seq_id, rem_after);
}

static void dflash_clear_slot_rem_after_c(void) {
    axera::dflash_bridge_clear_slot_rem_after();
}

static int dflash_draft_dflash2_c(int32_t n_slots, const int32_t * seq_ids, const int32_t * anchor_ids,
                                  const int32_t * anchor_pos, int32_t block_tokens, int32_t mask_token_id,
                                  float * out_lattice, int32_t out_stride) {
    return axera::dflash_bridge_draft_dflash2(n_slots, seq_ids, anchor_ids, anchor_pos,
                                              block_tokens, mask_token_id, out_lattice, out_stride) ? 1 : 0;
}

static int dflash_has_8x4_c(void) {
    return axera::dflash_bridge_has_8x4() ? 1 : 0;
}

static int dflash_has_8x8_c(void) {
    return axera::dflash_bridge_has_8x8();
}

static int dflash_has_16x4_c(void) {
    return axera::dflash_bridge_has_16x4() ? 1 : 0;
}

static int dflash_has_16x8_c(void) {
    return axera::dflash_bridge_has_16x8();
}

static const ggml_axera_dflash g_axera_dflash = {
    /* .active                = */ dflash_active_c,
    /* .configure             = */ dflash_configure_c,
    /* .zero_copy_taps        = */ dflash_zero_copy_taps_c,
    /* .commit_context        = */ dflash_commit_context_c,
    /* .seq_rm                = */ dflash_seq_rm_c,
    /* .set_greedy_draft      = */ dflash_set_greedy_draft_c,
    /* .take_draft_ids        = */ dflash_take_draft_ids_c,
    /* .max_ctx_rows          = */ dflash_max_ctx_rows_c,
    /* .set_skip_prefill_taps = */ dflash_set_skip_prefill_taps_c,
    /* .set_slot_rem_after    = */ dflash_set_slot_rem_after_c,
    /* .clear_slot_rem_after  = */ dflash_clear_slot_rem_after_c,
    /* .draft_dflash2         = */ dflash_draft_dflash2_c,
    /* .has_8x4               = */ dflash_has_8x4_c,
    /* .has_8x8               = */ dflash_has_8x8_c,
    /* .has_16x4              = */ dflash_has_16x4_c,
    /* .has_16x8              = */ dflash_has_16x8_c,
};

uint32_t axera_n_seq_max() {
    return g_axera_n_seq_max.load();
}

uint32_t axera_n_ctx_seq() {
    return g_axera_n_ctx_seq.load();
}

const int32_t * axera_ubatch_seq_ids(int T) {
    return (int) g_axera_ubatch_sids.size() == T ? g_axera_ubatch_sids.data() : nullptr;
}

// llama.cpp tells the backend each context's n_ctx once it has been padded to
// the page size.  This adapter owns one KV sequence and one recurrent-state
// bank, so the latest value is the one it must size for.
static std::atomic<uint32_t> g_axera_n_ctx{ 0 };

static void ggml_backend_axera_set_n_ctx(uint32_t n) {
    g_axera_n_ctx.store(n);
}

uint32_t axera_n_ctx() {
    return g_axera_n_ctx.load();
}

static int npu_configure_c(int enabled, int32_t top_k, float top_p, float min_p, float temp_sumexp, float temp_minp,
                           int32_t penalty_last_n, float repeat, float freq, float present) {
    return axera::npu_configure(enabled != 0, top_k, top_p, min_p, temp_sumexp, temp_minp,
                                penalty_last_n, repeat, freq, present);
}

static void npu_reset_c() {
    axera::npu_reset();
}

static void npu_accept_c(int32_t token) {
    axera::npu_accept(token);
}

static int npu_take_c(float * values, int32_t * ids, int32_t max_k, int32_t * n, float * vmax, float * sumexp) {
    return axera::npu_take(values, ids, max_k, n, vmax, sumexp);
}

static int npu_full_row_c(int32_t idx, float * out, int32_t n) {
    return axera::npu_full_row(idx, out, n);
}

static void * npu_save_c() {
    return axera::npu_save();
}

static void npu_restore_c(void * state) {
    axera::npu_restore(state);
}

static void npu_free_state_c(void * state) {
    axera::npu_free_state(state);
}

static int64_t npu_config_id_c() {
    return axera::npu_config_id();
}

static const ggml_axera_npu_sampling g_npu_sampling = {
    /* .configure = */ npu_configure_c,
    /* .reset     = */ npu_reset_c,
    /* .accept    = */ npu_accept_c,
    /* .take      = */ npu_take_c,
    /* .full_row  = */ npu_full_row_c,
    /* .save      = */ npu_save_c,
    /* .restore   = */ npu_restore_c,
    /* .free_state= */ npu_free_state_c,
    /* .config_id = */ npu_config_id_c,
};

static bool ggml_backend_axera_offload_input_layer() {
    // only this adapter replaces the CPU GET_ROWS with its own NPU gather
    const axera::manifest * m = axera::kernels();
    return m && m->model == "qwen35_moe_sgl";
}

// the adapter derives a token's visible cells from its own cell (model_caps.causal_cells): llama.cpp leaves the KQ mask
// a shape only
static bool ggml_backend_axera_kq_mask_unused() {
    const axera::manifest * m = axera::kernels();
    return m && axera::model_caps_of(*m).causal_cells && !axera::kq_mask_check();
}

static bool ggml_backend_axera_host_visible_output() {
    // this adapter writes the logits in host-visible CMM: llama.cpp reads them in place instead of copying 1 MiB
    const axera::manifest * m = axera::kernels();
    if (m && axera::model_caps_of(*m).host_visible_output) return true;
    // the combined head published every output row's argmax: the sampler takes those rows and never reads the logits
    return axera::argmax_published() > 0;
}

static bool ggml_backend_axera_sched_whole_graph(const struct ggml_cgraph * g);

// llama.cpp built a graph it will compute next (a decode graph at the end of a prompt's call): let the adapter do its
// one-time host setup now instead of inside the first token's compute
static void ggml_backend_axera_prewarm_graph(ggml_backend_t backend, struct ggml_cgraph * g) {
    if (!ggml_backend_axera_sched_whole_graph(g) || !axera::kernels()) {
        return;
    }
    auto * ctx = (ggml_backend_axera_context *) backend->context;
    if (!ctx->model) {
        ctx->model = axera::make_model(*axera::kernels());
        axera_register_model(ctx->model);
    }
    if (!ctx->state_model) {
        ctx->state_model = ctx->model->state_adapter(g);
    }
    ctx->model->prewarm(g);
}

// the adapter runs every node of the graph: the scheduler can keep it in one split without copy tensors
static bool ggml_backend_axera_sched_whole_graph(const struct ggml_cgraph * g) {
    if (g == NULL || g->n_nodes == 0) {
        return false;
    }
    // A VoxCPM2 manifest may carry only the acoustic roles: then the BaseLM is
    // deliberately on CPU and this adapter must not claim the llama graph.
    // A server that drives VoxCPM2 through its own runtime also sets this env
    // while it creates the generic llama_context, so that context stays CPU.
    if (getenv("GGML_AXERA_DISABLE_MODEL_OFFLOAD") != nullptr) {
        return false;
    }
    const axera::manifest * m = axera::kernels();
    if (m && m->model == "voxcpm2_base" && !m->has("prefill")) {
        return false;
    }
    for (int i = 0; i < g->n_nodes; ++i) {
        if (axera_pooling_op(g->nodes[i])) {
            return false;
        }
    }
    return true;
}

// The tensors of a whole graph the adapter leaves unused (1 here) can use scheduler host memory: every tensor but the
// inputs and outputs when the adapter says so (model_caps). One call per graph.
static void ggml_backend_axera_sched_whole_graph_lanes(const struct ggml_cgraph * g, int * node_host, int * leaf_host) {
    memset(node_host, 0, (size_t) g->n_nodes * sizeof(int));
    memset(leaf_host, 0, (size_t) g->n_leafs * sizeof(int));
    const axera::manifest * m = axera::kernels();
    if (!m || !axera::model_caps_of(*m).sched_io_only || !axera::scheduler_llm_graph(g)) {
        return;
    }
    const int io = GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT;
    for (int i = 0; i < g->n_nodes; ++i) {
        node_host[i] = (g->nodes[i]->flags & io) == 0;
    }
    for (int i = 0; i < g->n_leafs; ++i) {
        leaf_host[i] = (g->leafs[i]->flags & io) == 0;
    }
}

// The scheduler's second buffer lane for the tensors above. It is not device memory and needs no cache maintenance.
static ggml_backend_buffer_type_t ggml_backend_axera_sched_whole_graph_host_buft(void) {
    return ggml_backend_axera_lazy_buffer_type();
}

static bool ggml_backend_axera_mmproj_host_weights(void) {
    const axera::manifest * m = axera::kernels();
    return m && axera::mmproj_host_weights(*m);
}

// A prompt graph has fewer output rows than tokens and therefore an out_ids input; the generic reserve graph with all
// rows as outputs does not. Ask for one output row so the last reserve plan has the prompt graph's topology.
static int ggml_backend_axera_sched_reserve_outputs(void) {
    const axera::manifest * m = axera::kernels();
    if (!m || m->model != "qwen35_moe_sgl") {
        return 0;
    }
    if (const char * e = std::getenv("GGML_AXERA_RESERVE_OUTS")) {
        return std::max(1, std::atoi(e));
    }
    return m->has("decode.verify") ? 32 : 1;
}

static void * ggml_backend_axera_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "ggml_backend_axera_npu_sampling") == 0) {
        return (void *) &g_npu_sampling;
    }
    if (strcmp(name, "ggml_backend_state_size") == 0) {
        return (void *) ggml_backend_axera_state_size;
    }
    if (strcmp(name, "ggml_backend_state_write") == 0) {
        return (void *) ggml_backend_axera_state_write;
    }
    if (strcmp(name, "ggml_backend_state_read") == 0) {
        return (void *) ggml_backend_axera_state_read;
    }
    if (strcmp(name, "ggml_backend_memory_seq_rm") == 0) {
        return (void *) ggml_backend_axera_memory_seq_rm;
    }
    if (strcmp(name, "ggml_backend_memory_seq_cp") == 0) {
        return (void *) ggml_backend_axera_memory_seq_cp;
    }
    if (strcmp(name, "ggml_backend_state_flush") == 0) {
        return (void *) ggml_backend_axera_state_flush;
    }
    if (strcmp(name, "ggml_backend_state_commit") == 0) {
        return (void *) ggml_backend_axera_state_commit;
    }
    if (strcmp(name, "ggml_backend_last_state_status") == 0) {
        return (void *) ggml_backend_axera_last_state_status;
    }
    if (strcmp(name, "ggml_backend_pin_host_weights") == 0) {
        return (void *) ggml_backend_axera_pin_host_weights;
    }
    if (strcmp(name, "ggml_backend_offload_input_layer") == 0) {
        return (void *) ggml_backend_axera_offload_input_layer;
    }
    if (strcmp(name, "ggml_backend_host_visible_output") == 0) {
        return (void *) ggml_backend_axera_host_visible_output;
    }
    if (strcmp(name, "ggml_backend_set_n_seq_max") == 0) {
        return (void *) ggml_backend_axera_set_n_seq_max;
    }
    if (strcmp(name, "ggml_backend_set_n_ctx_seq") == 0) {
        return (void *) ggml_backend_axera_set_n_ctx_seq;
    }
    if (strcmp(name, "ggml_backend_set_ubatch_seq_ids") == 0) {
        return (void *) ggml_backend_axera_set_ubatch_seq_ids;
    }
    if (strcmp(name, "ggml_backend_get_n_seq_max_limit") == 0) {
        return (void *) ggml_backend_axera_get_n_seq_max_limit;
    }
    if (strcmp(name, "ggml_backend_supports_ragged_hybrid") == 0) {
        return (void *) ggml_backend_axera_supports_ragged_hybrid;
    }
    if (strcmp(name, "ggml_backend_set_n_ctx") == 0) {
        return (void *) ggml_backend_axera_set_n_ctx;
    }
    if (strcmp(name, "ggml_backend_axera_notify_seq_rm") == 0) {
        return (void *) ggml_backend_axera_notify_seq_rm;
    }
    if (strcmp(name, "ggml_backend_axera_notify_seq_keep") == 0) {
        return (void *) ggml_backend_axera_notify_seq_keep;
    }
    if (strcmp(name, "ggml_backend_get_n_ctx") == 0) {
        return (void *) axera_n_ctx;
    }
    if (strcmp(name, "ggml_backend_axera_argmax") == 0) {
        return (void *) &g_axera_argmax;
    }
    if (strcmp(name, "ggml_backend_set_argmax_batch_suppress") == 0) {
        return (void *) argmax_set_batch_suppress_c;
    }
    if (strcmp(name, "ggml_backend_axera_dflash") == 0) {
        return (void *) &g_axera_dflash;
    }
    if (strcmp(name, "ggml_backend_axera_dspark_draft") == 0) {
        return const_cast<void *>(axera::dsv41_dspark_draft_c_api());
    }
    if (strcmp(name, "ggml_backend_axera_mp_worker_main") == 0) {
        return (void *) axera::dsv41_mp_worker_main;
    }
    if (strcmp(name, "ggml_backend_axera_set_warmup") == 0) {
        return (void *) axera_set_warmup;
    }
    if (strcmp(name, "ggml_backend_axera_set_dummy") == 0) {
        return (void *) axera_set_dummy;
    }
    if (strcmp(name, "ggml_backend_axera_kv_buffer_type") == 0) {
        return (void *) ggml_backend_axera_kv_buffer_type;
    }
    if (strcmp(name, "ggml_backend_axera_prewarm_graph") == 0) {
        return (void *) ggml_backend_axera_prewarm_graph;
    }
    if (strcmp(name, "ggml_backend_sched_whole_graph") == 0) {
        return (void *) ggml_backend_axera_sched_whole_graph;
    }
    if (strcmp(name, "ggml_backend_sched_whole_graph_lanes") == 0) {
        return (void *) ggml_backend_axera_sched_whole_graph_lanes;
    }
    if (strcmp(name, "ggml_backend_sched_whole_graph_host_buft") == 0) {
        return (void *) ggml_backend_axera_sched_whole_graph_host_buft;
    }
    if (strcmp(name, "ggml_backend_mmproj_host_weights") == 0) {
        return (void *) ggml_backend_axera_mmproj_host_weights;
    }
    if (strcmp(name, "ggml_backend_axera_vit_raw_u8") == 0) {
        return (void *) ggml_backend_axera_vit_raw_u8;
    }
    if (strcmp(name, "ggml_backend_axera_vit_fixed_geometry") == 0) {
        return (void *) ggml_backend_axera_vit_fixed_geometry;
    }
    if (strcmp(name, "ggml_backend_axera_set_raw_frames") == 0) {
        return (void *) ggml_backend_axera_set_raw_frames;
    }
    if (strcmp(name, "ggml_backend_kq_mask_unused") == 0) {
        return (void *) ggml_backend_axera_kq_mask_unused;
    }
    if (strcmp(name, "ggml_backend_sched_reserve_outputs") == 0) {
        return (void *) ggml_backend_axera_sched_reserve_outputs;
    }
    return NULL;
    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_axera_reg_i = {
    /* .get_name         = */ ggml_backend_axera_reg_get_name,
    /* .get_device_count = */ ggml_backend_axera_reg_get_device_count,
    /* .get_device       = */ ggml_backend_axera_reg_get_device,
    /* .get_proc_address = */ ggml_backend_axera_get_proc_address,
};
ggml_backend_reg_t ggml_backend_axera_reg(void) {
    static struct ggml_backend_reg ggml_backend_axera_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_axera_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_axera_reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_axera_reg)


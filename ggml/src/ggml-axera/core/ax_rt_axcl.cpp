// AXCL backend skeleton: x86 host + AX8860 card.  Device memory is opaque to the host; every allocation owns a host
// shadow, map() returns that shadow, and the sync primitives copy H2D/D2H.  This file is the only source that names
// axclrt outside the SDK headers.
#include "ax_rt.h"

#include <axcl.h>
#include <axcl_rt.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace axera {
namespace rt {
namespace {

struct axcl_state {
    bool          init_ready = false;
    bool          device_ready = false;
    bool          context_ready = false;
    bool          engine_ready = false;
    bool          stream_ready = false;
    axclrtContext context = nullptr;
    axclrtStream  stream = nullptr;
    std::mutex    mu;
};

axcl_state & state() {
    static axcl_state s;
    return s;
}

void warn(const char * api, axclError ret) {
    const char * s = axclrtGetErrorString(ret);
    fprintf(stderr, "axera axcl: %s failed: 0x%x%s%s\n", api, (unsigned) ret, s ? " (" : "", s ? s : "");
    if (s) {
        fputc(')', stderr);
        fputc('\n', stderr);
    }
}

bool check(const char * api, axclError ret) {
    if (ret == AXCL_SUCC) {
        return true;
    }
    warn(api, ret);
    return false;
}

struct axcl_kernel {
    uint64_t       model_id = 0;
    uint64_t       context_id = 0;
    axclrtEngineIO binding = nullptr;
    std::mutex     mu;
};

axcl_kernel * as_kernel(kernel_handle handle) {
    return (axcl_kernel *) handle;
}

void copy_meta(io_meta & d, const char * name, uint64_t bytes, int dtype, const axclrtEngineIODims & dims) {
    d.pName      = name ? name : "";
    d.nSize      = bytes;
    d.eDataType  = dtype;
    d.nShapeSize = dims.dimCount < 0 ? 0 : (uint32_t) dims.dimCount;
    d.pShape.fill(0);
    for (uint32_t i = 0; i < d.nShapeSize && i < d.pShape.size(); ++i) {
        d.pShape[i] = dims.dims[i];
    }
}

}  // namespace

bool init() {
    axcl_state & s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.init_ready) {
        return true;
    }
    if (!check("axclInit", axclInit(""))) {
        return false;
    }
    s.init_ready = true;
    if (!check("axclrtSetDevice", axclrtSetDevice(0))) {
        return false;
    }
    s.device_ready = true;
    if (!check("axclrtCreateContext", axclrtCreateContext(&s.context, 0))) {
        return false;
    }
    s.context_ready = true;
    if (!check("axclrtSetCurrentContext", axclrtSetCurrentContext(s.context))) {
        return false;
    }
    // On the board this call must precede any Engine API use; the published runtime uses VNPU disabled.
    if (!check("axclrtEngineInit", axclrtEngineInit(AXCL_VNPU_DISABLE))) {
        return false;
    }
    s.engine_ready = true;
    if (!check("axclrtCreateStream", axclrtCreateStream(&s.stream))) {
        return false;
    }
    s.stream_ready = true;
    fprintf(stderr, "axera axcl: initialized device 0, synchronous engine, shadow-backed device memory\n");
    return true;
}

void shutdown() {
    axcl_state & s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.stream_ready) {
        axclrtDestroyStream(s.stream);
        s.stream_ready = false;
    }
    if (s.engine_ready) {
        axclrtEngineFinalize();
        s.engine_ready = false;
    }
    if (s.context_ready) {
        axclrtDestroyContext(s.context);
        s.context_ready = false;
    }
    if (s.device_ready) {
        axclrtResetDevice(0);
        s.device_ready = false;
    }
    if (s.init_ready) {
        axclFinalize();
        s.init_ready = false;
    }
}

const char * backend_name() {
    return "AXCL RT (shadow)";
}

bool copy_backend() {
    return true;
}

bool alloc(memory * out, size_t bytes, size_t alignment, bool cached, const char * tag) {
    (void) tag;
    *out = {};
    if (alignment < sizeof(void *)) {
        alignment = sizeof(void *);
    }
    void * host = nullptr;
    if (posix_memalign(&host, alignment, bytes ? bytes : 1) != 0 || !host) {
        return false;
    }
    void * dev = nullptr;
    const axclError ret = cached ? axclrtMallocCached(&dev, bytes ? bytes : 1, AXCL_MEM_MALLOC_HUGE_FIRST)
                                 : axclrtMalloc(&dev, bytes ? bytes : 1, AXCL_MEM_MALLOC_HUGE_FIRST);
    if (!check(cached ? "axclrtMallocCached" : "axclrtMalloc", ret) || !dev) {
        std::free(host);
        return false;
    }
    out->host   = host;
    out->dev    = dev;
    out->phy    = 0;
    out->size   = bytes;
    out->cached = cached;
    out->owned  = true;
    out->shadow = true;
    return true;
}

void free(memory * mem) {
    if (!mem->owned || !mem->dev) {
        std::free(mem->host);
        *mem = {};
        return;
    }
    check("axclrtFree", axclrtFree(mem->dev));
    std::free(mem->host);
    *mem = {};
}

void * map(const memory & mem, size_t offset) {
    return (char *) mem.host + offset;
}

void sync_to_device(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.dev) {
        return;
    }
    check("axclrtMemcpy(H2D)", axclrtMemcpy((char *) mem.dev + offset, (const char *) mem.host + offset, bytes,
                                            AXCL_MEMCPY_HOST_TO_DEVICE));
}

void sync_from_device(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.host || !mem.dev) {
        return;
    }
    check("axclrtMemcpy(D2H)", axclrtMemcpy((char *) mem.host + offset, (const char *) mem.dev + offset, bytes,
                                            AXCL_MEMCPY_DEVICE_TO_HOST));
}

void copy_d2d(const memory & dst, size_t dst_offset, const memory & src, size_t src_offset, size_t bytes) {
    if (!bytes || !dst.dev || !src.dev) {
        return;
    }
    axcl_state & s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    // Large D2D is markedly faster than the pageable path; keep one stream so copies order with later work.
    if (s.stream && check("axclrtMemcpyAsync(D2D)",
                          axclrtMemcpyAsync((char *) dst.dev + dst_offset, (const char *) src.dev + src_offset, bytes,
                                            AXCL_MEMCPY_DEVICE_TO_DEVICE, s.stream))) {
        check("axclrtSynchronizeStream", axclrtSynchronizeStream(s.stream));
    } else {
        check("axclrtMemcpy(D2D)", axclrtMemcpy((char *) dst.dev + dst_offset, (const char *) src.dev + src_offset, bytes,
                                                AXCL_MEMCPY_DEVICE_TO_DEVICE));
    }
    // The host shadow is the address map() returned. Keep it coherent with the device copy so a later H2D of a wider
    // destination range cannot put stale host bytes back over it.
    sync_from_device(dst, dst_offset, bytes);
}

void fill(const memory & mem, size_t offset, size_t bytes, int value) {
    if (!bytes || !mem.host || !mem.dev) {
        return;
    }
    // Keep the host shadow coherent so a later H2D of an untouched range still holds the value.
    memset((char *) mem.host + offset, value, bytes);
    check("axclrtMemset", axclrtMemset((char *) mem.dev + offset, (uint8_t) value, bytes));
}

kernel_handle load_from_mem(const void * model, size_t bytes) {
    if (!init() || !model || !bytes) {
        return nullptr;
    }
    auto * k = new axcl_kernel;
    if (!check("axclrtEngineLoadFromMem", axclrtEngineLoadFromMem(model, bytes, &k->model_id))) {
        delete k;
        return nullptr;
    }
    return k;
}

void destroy(kernel_handle handle) {
    auto * k = as_kernel(handle);
    if (!k) {
        return;
    }
    if (k->binding) {
        axclrtEngineDestroyIO(k->binding);
    }
    if (k->model_id) {
        axclrtEngineUnload(k->model_id);
    }
    delete k;
}

bool create_context(kernel_handle handle) {
    auto * k = as_kernel(handle);
    return k && check("axclrtEngineCreateContext", axclrtEngineCreateContext(k->model_id, &k->context_id));
}

bool get_io_info(kernel_handle handle, io_info * out) {
    auto * k = as_kernel(handle);
    if (!k) {
        return false;
    }
    axclrtEngineIOInfo info = nullptr;
    if (!check("axclrtEngineGetIOInfo", axclrtEngineGetIOInfo(k->model_id, &info)) || !info) {
        return false;
    }
    const uint32_t ni = axclrtEngineGetNumInputs(info);
    const uint32_t no = axclrtEngineGetNumOutputs(info);
    out->nInputSize  = ni;
    out->nOutputSize = no;
    out->pInputs.assign(ni, {});
    out->pOutputs.assign(no, {});
    bool ok = true;
    for (uint32_t i = 0; ok && i < ni; ++i) {
        axclrtEngineIODims dims{};
        AX_ENGINE_DATA_TYPE_T dtype = AX_ENGINE_DT_UNKNOWN;
        const char * name = axclrtEngineGetInputNameByIndex(info, i);
        const uint64_t bytes = axclrtEngineGetInputSizeByIndex(info, 0, i);
        ok = check("axclrtEngineGetInputDims", axclrtEngineGetInputDims(info, 0, i, &dims)) &&
             check("axclrtEngineGetInputDataType", axclrtEngineGetInputDataType(info, i, &dtype));
        if (ok) {
            copy_meta(out->pInputs[i], name, bytes, (int) dtype, dims);
        }
    }
    for (uint32_t i = 0; ok && i < no; ++i) {
        axclrtEngineIODims dims{};
        AX_ENGINE_DATA_TYPE_T dtype = AX_ENGINE_DT_UNKNOWN;
        const char * name = axclrtEngineGetOutputNameByIndex(info, i);
        const uint64_t bytes = axclrtEngineGetOutputSizeByIndex(info, 0, i);
        ok = check("axclrtEngineGetOutputDims", axclrtEngineGetOutputDims(info, 0, i, &dims)) &&
             check("axclrtEngineGetOutputDataType", axclrtEngineGetOutputDataType(info, i, &dtype));
        if (ok) {
            copy_meta(out->pOutputs[i], name, bytes, (int) dtype, dims);
        }
    }
    if (ok) {
        ok = check("axclrtEngineCreateIO", axclrtEngineCreateIO(info, &k->binding));
    }
    axclrtEngineDestroyIOInfo(info);
    return ok;
}

bool set_affinity(kernel_handle handle, uint32_t mask) {
    auto * k = as_kernel(handle);
    return k && check("axclrtEngineSetAffinity", axclrtEngineSetAffinity(k->model_id, (axclrtEngineSet) mask));
}

bool get_affinity(kernel_handle handle, uint32_t * mask) {
    auto * k = as_kernel(handle);
    if (!k) {
        return false;
    }
    axclrtEngineSet set = 0;
    if (!check("axclrtEngineGetAffinity", axclrtEngineGetAffinity(k->model_id, &set))) {
        return false;
    }
    *mask = (uint32_t) set;
    return true;
}

int run_sync(kernel_handle handle, const io_set & io) {
    auto * k = as_kernel(handle);
    if (!k || !k->binding) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(k->mu);
    for (uint32_t i = 0; i < io.nInputSize; ++i) {
        const io_buffer & b = io.pInputs[i];
        if (!check("axclrtEngineSetInputBufferByIndex",
                   axclrtEngineSetInputBufferByIndex(k->binding, i, b.pDevAddr, b.bytes))) {
            return -1;
        }
    }
    for (uint32_t i = 0; i < io.nOutputSize; ++i) {
        const io_buffer & b = io.pOutputs[i];
        if (!check("axclrtEngineSetOutputBufferByIndex",
                   axclrtEngineSetOutputBufferByIndex(k->binding, i, b.pDevAddr, b.bytes))) {
            return -1;
        }
    }
    if (!check("axclrtEngineExecute", axclrtEngineExecute(k->model_id, k->context_id, 0, k->binding))) {
        return -1;
    }
    // Inputs are copied from shadow before execution.  Outputs stay on the device until the caller's
    // sync_from_device range, matching the native invalidate-before-read contract.
    return 0;
}

bool async_enabled() {
    return false;
}

struct async_batch {
    kernel_handle handle = nullptr;
};

async_batch * async_batch_new() {
    return new async_batch;
}

void async_batch_delete(async_batch * batch) {
    delete batch;
}

bool async_batch_add(async_batch * batch, kernel_handle handle, const char * role, const io_set & io, const char * what) {
    (void) role;
    (void) what;
    (void) batch;
    (void) handle;
    (void) io;
    return false;  // AXCL has no asynchronous path in this skeleton: the caller runs it synchronously
}

void async_batch_wait(async_batch * batch) {
    (void) batch;
}

size_t async_batch_size(const async_batch * batch) {
    (void) batch;
    return 0;
}

}  // namespace rt
}  // namespace axera

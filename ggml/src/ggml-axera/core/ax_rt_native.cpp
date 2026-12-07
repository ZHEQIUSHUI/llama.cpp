// Native AX8860 backend: AX_SYS CMM plus AX_ENGINE on the board.  This is the only file in ggml-axera that includes
// or calls the board SDK; every other source goes through core/ax_rt.h.
#include "ax_rt.h"

#include "ggml-impl.h"

#include <ax_engine_api.h>
#include <ax_sys_api.h>

#include <dlfcn.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace axera {
namespace rt {
namespace {

struct native_kernel;

// ---- the runtime's asynchronous Task-ID API (resolved at run time: the BSP's headers predate it) ----
using async_task_t = uint64_t;
struct async_options {
    uint32_t         nSize;
    uint32_t         nOutputAttrCount;
    const uint32_t * pOutputAttrs;
    uint64_t         u64Reserved[4];
};
constexpr uint32_t ASYNC_CAP            = 1U << 0;  // AX_ENGINE_CAP_ASYNC
constexpr uint32_t ASYNC_OUT_UNCACHED   = 2;         // complete outputs without a cache invalidate (as RunSync)
constexpr int32_t  ASYNC_PARAM_INVALID  = (int32_t) 0x80060084U;
constexpr int32_t  ASYNC_NOT_SUPPORT    = (int32_t) 0x80060088U;
constexpr int32_t  ASYNC_NOT_SUPPORTED  = (int32_t) 0x800600a2U;
constexpr uint32_t ASYNC_WAIT_MS        = 600000;

using async_cb_fn = void (*)(AX_ENGINE_HANDLE, AX_ENGINE_CONTEXT_T, async_task_t, int32_t, void *);
struct async_api {
    int32_t (*create_context)(AX_ENGINE_HANDLE, AX_ENGINE_CONTEXT_T *) = nullptr;
    int32_t (*run)(AX_ENGINE_HANDLE, AX_ENGINE_CONTEXT_T, const AX_ENGINE_IO_T *, const async_options *, async_cb_fn, void *,
                   async_task_t *) = nullptr;
    int32_t (*run_group)(AX_ENGINE_HANDLE, AX_ENGINE_CONTEXT_T, uint32_t, const AX_ENGINE_IO_T *, const async_options *,
                         async_cb_fn, void *, async_task_t *) = nullptr;
    int32_t (*wait)(AX_ENGINE_HANDLE, async_task_t, uint32_t, int32_t *) = nullptr;
    int32_t (*capability)(uint32_t *) = nullptr;
};

const async_api & aapi() {
    static const async_api a = [] {
        async_api r;
        r.create_context = (decltype(r.create_context)) dlsym(RTLD_DEFAULT, "AX_ENGINE_CreateAsyncContext");
        r.run            = (decltype(r.run)) dlsym(RTLD_DEFAULT, "AX_ENGINE_RunAsync");
        r.run_group      = (decltype(r.run_group)) dlsym(RTLD_DEFAULT, "AX_ENGINE_RunGroupIOAsync");
        r.wait           = (decltype(r.wait)) dlsym(RTLD_DEFAULT, "AX_ENGINE_WaitAsync");
        r.capability     = (decltype(r.capability)) dlsym(RTLD_DEFAULT, "AX_ENGINE_GetCapability");
        return r;
    }();
    return a;
}

void async_noop(AX_ENGINE_HANDLE, AX_ENGINE_CONTEXT_T, async_task_t, int32_t, void *) {}

struct native_kernel {
    AX_ENGINE_HANDLE handle = nullptr;
    mutable std::mutex amu;
    mutable std::vector<AX_ENGINE_CONTEXT_T> actx;
    mutable bool async_refused = false;
};

[[noreturn]] void async_fail(const native_kernel & k, const char * role, const char * what, int32_t ret, const char * api) {
    (void) k;
    GGML_ABORT("axera: %s: kernel %s failed (%s 0x%x)\n", what ? what : "run", role ? role : "?", api, ret);
}

struct async_call {
    native_kernel * k = nullptr;
    const char * role = "";
    const char * what = "";
    std::vector<io_buffer>              in, out;
    std::vector<AX_ENGINE_IO_BUFFER_T>  nin, nout;
    std::vector<uint32_t>               attrs;
    AX_ENGINE_IO_T                      io{};
    async_options                       opt{};
    async_task_t                        id = 0;
};

bool async_submit(async_call & c, size_t slot) {
    native_kernel &             k = *c.k;
    const async_api &           a = aapi();
    std::lock_guard<std::mutex> lock(k.amu);
    if (k.async_refused) {
        return false;
    }
    while (k.actx.size() <= slot) {
        AX_ENGINE_CONTEXT_T ctx = nullptr;
        const int32_t       rc  = a.create_context(k.handle, &ctx);
        if (rc != 0 || !ctx) {
            fprintf(stderr, "axera: AX_ENGINE_CreateAsyncContext(%s) failed: 0x%x; NPU calls synchronous\n",
                    c.role, (unsigned) rc);
            k.async_refused = true;
            return false;
        }
        k.actx.push_back(ctx);
    }
    c.nin.resize(c.in.size());
    c.nout.resize(c.out.size());
    for (size_t i = 0; i < c.in.size(); ++i) {
        AX_ENGINE_IO_BUFFER_T & b = c.nin[i];
        memset(&b, 0, sizeof(b));
        b.phyAddr  = c.in[i].phyAddr;
        b.pVirAddr = c.in[i].pVirAddr;
        b.nSize    = c.in[i].nSize;
    }
    for (size_t i = 0; i < c.out.size(); ++i) {
        AX_ENGINE_IO_BUFFER_T & b = c.nout[i];
        memset(&b, 0, sizeof(b));
        b.phyAddr  = c.out[i].phyAddr;
        b.pVirAddr = c.out[i].pVirAddr;
        b.nSize    = c.out[i].nSize;
    }
    memset(&c.io, 0, sizeof(c.io));
    c.io.pInputs     = c.nin.data();
    c.io.nInputSize  = (uint32_t) c.nin.size();
    c.io.pOutputs    = c.nout.data();
    c.io.nOutputSize = (uint32_t) c.nout.size();
    c.io.u64Reserved[0] = 1;  // AX_ENGINE_IO_FLAG_ALLOW_INPLACE: a state input that is also its output
    c.attrs.assign(c.out.size(), ASYNC_OUT_UNCACHED);
    c.opt.nSize            = sizeof(c.opt);
    c.opt.nOutputAttrCount = (uint32_t) c.attrs.size();
    c.opt.pOutputAttrs     = c.attrs.empty() ? nullptr : c.attrs.data();
    int32_t rc = a.run(k.handle, k.actx[slot], &c.io, &c.opt, async_noop, nullptr, &c.id);
    if (rc == ASYNC_NOT_SUPPORT || rc == ASYNC_NOT_SUPPORTED || rc == ASYNC_PARAM_INVALID) {
        rc = a.run_group(k.handle, k.actx[slot], 0, &c.io, &c.opt, async_noop, nullptr, &c.id);
    }
    if (rc == ASYNC_PARAM_INVALID || rc == ASYNC_NOT_SUPPORT || rc == ASYNC_NOT_SUPPORTED) {
        fprintf(stderr, "axera: kernel %s: the runtime refused asynchronous calls (0x%x); it runs synchronously\n",
                c.role, (unsigned) rc);
        k.async_refused = true;
        return false;
    }
    if (rc != 0 || !c.id) {
        async_fail(k, c.role, c.what, rc, "RunAsync");
    }
    return true;
}

void async_wait(async_call & c) {
    int32_t       result = 0;
    const int32_t rc     = aapi().wait(c.k->handle, c.id, ASYNC_WAIT_MS, &result);
    if (rc != 0 || result != 0) {
        async_fail(*c.k, c.role, c.what, rc != 0 ? rc : result, rc != 0 ? "WaitAsync" : "async task");
    }
}

struct async_batch_impl {
    std::vector<async_call *> calls;
};

}  // namespace

bool init() {
    static std::once_flag once;
    static bool           ok = false;
    std::call_once(once, [] {
        if (AX_SYS_Init() != 0) {
            GGML_LOG_WARN("%s: AX_SYS_Init failed, Axera NPU unavailable\n", __func__);
            return;
        }
        AX_ENGINE_NPU_ATTR_T attr;
        memset(&attr, 0, sizeof(attr));
        attr.eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE;
        const int ret  = AX_ENGINE_Init(&attr);
        if (ret != 0) {
            GGML_LOG_WARN("%s: AX_ENGINE_Init failed (0x%x), Axera NPU unavailable\n", __func__, ret);
            return;
        }
        ok = true;
    });
    return ok;
}

void shutdown() {
    // AX_SYS/AX_ENGINE are process-wide and tensors may still live in CMM at exit: the published runtime never tears
    // them down.  Keep the same behavior.
}

const char * backend_name() {
    return "native AX_ENGINE/CMM";
}

bool copy_backend() {
    return false;
}

bool alloc(memory * out, size_t bytes, size_t alignment, bool cached, const char * tag) {
    *out    = {};
    out->size   = bytes;
    out->cached = cached;
    out->owned  = true;
    out->shadow = false;
    AX_U64 phy = 0;
    void * vir = nullptr;
    const int ret = cached ? AX_SYS_MemAllocCached(&phy, &vir, (AX_U32) bytes, (AX_U32) alignment, (const AX_S8 *) tag)
                           : AX_SYS_MemAlloc(&phy, &vir, (AX_U32) bytes, (AX_U32) alignment, (const AX_S8 *) tag);
    if (ret != 0 || !vir) {
        return false;
    }
    out->host = vir;
    out->dev  = vir;
    out->phy  = (uint64_t) phy;
    return true;
}

void free(memory * mem) {
    if (!mem->owned || !mem->host) {
        *mem = {};
        return;
    }
    if (mem->cached && mem->size) {  // no dirty line of ours may reach the memory after its next owner writes it
        AX_SYS_MflushCache(mem->phy, mem->host, (AX_U32) mem->size);
        AX_SYS_MinvalidateCache(mem->phy, mem->host, (AX_U32) mem->size);
    }
    AX_SYS_MemFree(mem->phy, mem->host);
    *mem = {};
}

void * map(const memory & mem, size_t offset) {
    return (char *) mem.host + offset;
}

void sync_to_device(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.cached || !mem.host) {
        return;
    }
    AX_SYS_MflushCache(mem.phy + offset, (char *) mem.host + offset, (AX_U32) bytes);
}

void sync_from_device(const memory & mem, size_t offset, size_t bytes) {
    if (!bytes || !mem.cached || !mem.host) {
        return;
    }
    AX_SYS_MinvalidateCache(mem.phy + offset, (char *) mem.host + offset, (AX_U32) bytes);
}

void copy_d2d(const memory & dst, size_t dst_offset, const memory & src, size_t src_offset, size_t bytes) {
    if (bytes) {
        memmove((char *) dst.host + dst_offset, (const char *) src.host + src_offset, bytes);
        sync_to_device(dst, dst_offset, bytes);
    }
}

void fill(const memory & mem, size_t offset, size_t bytes, int value) {
    if (bytes) {
        memset((char *) mem.host + offset, value, bytes);
        sync_to_device(mem, offset, bytes);
    }
}

kernel_handle load_from_mem(const void * model, size_t bytes) {
    auto *     k = new native_kernel;
    const int  ret = AX_ENGINE_CreateHandle(&k->handle, model, (AX_U32) bytes);
    if (ret != 0 || !k->handle) {
        delete k;
        return nullptr;
    }
    return k;
}

void destroy(kernel_handle handle) {
    auto * k = (native_kernel *) handle;
    if (!k) {
        return;
    }
    if (k->handle) {
        AX_ENGINE_DestroyHandle(k->handle);
    }
    delete k;
}

bool create_context(kernel_handle handle) {
    auto * k = (native_kernel *) handle;
    return k && AX_ENGINE_CreateContext(k->handle) == 0;
}

bool get_io_info(kernel_handle handle, io_info * out) {
    auto * k = (native_kernel *) handle;
    if (!k) {
        return false;
    }
    AX_ENGINE_IO_INFO_T * info = nullptr;
    if (AX_ENGINE_GetIOInfo(k->handle, &info) != 0 || !info) {
        return false;
    }
    out->pInputs.clear();
    out->pOutputs.clear();
    out->nInputSize  = info->nInputSize;
    out->nOutputSize = info->nOutputSize;
    out->pInputs.resize(info->nInputSize);
    out->pOutputs.resize(info->nOutputSize);
    auto copy = [](const AX_ENGINE_IOMETA_T & src, io_meta & dst) {
        dst.pName = src.pName ? src.pName : "";
        dst.nSize = src.nSize;
        dst.eDataType = (int) src.eDataType;
        dst.eLayout = (int) src.eLayout;
        dst.nShapeSize = src.nShapeSize;
        dst.pShape.fill(0);
        const uint32_t n = src.nShapeSize < dst.pShape.size() ? src.nShapeSize : (uint32_t) dst.pShape.size();
        for (uint32_t i = 0; i < n; ++i) {
            dst.pShape[i] = src.pShape ? src.pShape[i] : 0;
        }
        dst.hasStride = src.pStride != nullptr;
        dst.pStride.fill(0);
        if (dst.hasStride) {
            for (uint32_t i = 0; i < n; ++i) {
                dst.pStride[i] = src.pStride[i];
            }
        }
    };
    for (uint32_t i = 0; i < info->nInputSize; ++i) {
        copy(info->pInputs[i], out->pInputs[i]);
    }
    for (uint32_t i = 0; i < info->nOutputSize; ++i) {
        copy(info->pOutputs[i], out->pOutputs[i]);
    }
    return true;
}

bool set_affinity(kernel_handle handle, uint32_t mask) {
    auto * k = (native_kernel *) handle;
    return k && AX_ENGINE_SetAffinity(k->handle, mask) == 0;
}

bool get_affinity(kernel_handle handle, uint32_t * mask) {
    auto * k = (native_kernel *) handle;
    if (!k) {
        return false;
    }
    AX_ENGINE_NPU_SET_T got = 0;
    if (AX_ENGINE_GetAffinity(k->handle, &got) != 0) {
        return false;
    }
    *mask = got;
    return true;
}

int run_sync(kernel_handle handle, const io_set & ios) {
    auto * k = (native_kernel *) handle;
    if (!k) {
        return -1;
    }
    std::vector<AX_ENGINE_IO_BUFFER_T> in(ios.nInputSize), out(ios.nOutputSize);
    for (uint32_t i = 0; i < ios.nInputSize; ++i) {
        const io_buffer & s = ios.pInputs[i];
        AX_ENGINE_IO_BUFFER_T & d = in[i];
        memset(&d, 0, sizeof(d));
        d.phyAddr  = s.phyAddr;
        d.pVirAddr = s.pVirAddr;
        d.nSize    = s.nSize;
    }
    for (uint32_t i = 0; i < ios.nOutputSize; ++i) {
        const io_buffer & s = ios.pOutputs[i];
        AX_ENGINE_IO_BUFFER_T & d = out[i];
        memset(&d, 0, sizeof(d));
        d.phyAddr  = s.phyAddr;
        d.pVirAddr = s.pVirAddr;
        d.nSize    = s.nSize;
    }
    AX_ENGINE_IO_T io;
    memset(&io, 0, sizeof(io));
    io.pInputs     = in.data();
    io.nInputSize  = (uint32_t) in.size();
    io.pOutputs    = out.data();
    io.nOutputSize = (uint32_t) out.size();
    return AX_ENGINE_RunSync(k->handle, &io);
}

bool async_enabled() {
    static const bool on = [] {
        const char * s = getenv("GGML_AXERA_SYNC");
        const char * a = getenv("GGML_AXERA_ASYNC");
        if ((s && atoi(s) != 0) || !(a && atoi(a) != 0)) {
            return false;
        }
        const async_api & api = aapi();
        if (!api.create_context || !api.run || !api.run_group || !api.wait || !api.capability) {
            fprintf(stderr, "axera: libax_engine has no asynchronous Task-ID API: NPU calls synchronous\n");
            return false;
        }
        uint32_t      cap = 0;
        const int32_t rc  = api.capability(&cap);
        if (rc != 0 || !(cap & ASYNC_CAP)) {
            fprintf(stderr, "axera: the runtime does not offer asynchronous calls (0x%x, caps 0x%x): NPU calls synchronous\n",
                    (unsigned) rc, cap);
            return false;
        }
        fprintf(stderr, "axera: NPU calls asynchronous (GGML_AXERA_ASYNC)\n");
        return true;
    }();
    return on;
}

async_batch * async_batch_new() {
    auto * b = new async_batch_impl;
    return (async_batch *) b;
}

void async_batch_delete(async_batch * batch) {
    auto * b = (async_batch_impl *) batch;
    if (!b) {
        return;
    }
    async_batch_wait(batch);
    delete b;
}

bool async_batch_add(async_batch * batch, kernel_handle handle, const char * role, const io_set & ios, const char * what) {
    auto * b = (async_batch_impl *) batch;
    auto * k = (native_kernel *) handle;
    if (!b || !k) {
        return false;
    }
    if (async_enabled() && !k->async_refused) {
        size_t slot = 0;
        for (const async_call * c : b->calls) {
            slot += c->k == k;
        }
        auto * c = new async_call;
        c->k     = k;
        c->role  = role ? role : "?";
        c->what  = what ? what : "run";
        c->in.assign(ios.pInputs, ios.pInputs + ios.nInputSize);
        c->out.assign(ios.pOutputs, ios.pOutputs + ios.nOutputSize);
        if (async_submit(*c, slot)) {
            b->calls.push_back(c);
            return true;
        }
        delete c;
    }
    return false;
}

void async_batch_wait(async_batch * batch) {
    auto * b = (async_batch_impl *) batch;
    if (!b) {
        return;
    }
    for (async_call * c : b->calls) {
        async_wait(*c);
        delete c;
    }
    b->calls.clear();
}

size_t async_batch_size(const async_batch * batch) {
    const auto * b = (const async_batch_impl *) batch;
    return b ? b->calls.size() : 0;
}

}  // namespace rt
}  // namespace axera

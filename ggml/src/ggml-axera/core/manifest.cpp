// Axera NPU backend core: the kernel directory's manifest.json and its kernels

#include "manifest.h"
#include "../models/deepseek_v4_1_flash/dsv41_plan.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <thread>

#include <map>
#include <set>

#include <sys/stat.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

#include <nlohmann/json.hpp>

#include <fstream>
#include <iterator>

namespace axera {

// ---- the runtime's asynchronous Task-ID API (resolved at run time: the BSP's headers predate it) ----
namespace {

using async_task_t = uint64_t;
struct async_options {
    uint32_t         nSize;
    uint32_t         nOutputAttrCount;
    const uint32_t * pOutputAttrs;
    uint64_t         u64Reserved[4];
};
constexpr uint32_t ASYNC_CAP          = 1U << 0;           // AX_ENGINE_CAP_ASYNC
constexpr uint32_t ASYNC_OUT_UNCACHED = 2;                 // complete outputs without a cache invalidate (as RunSync)
constexpr int32_t  ASYNC_PARAM_INVALID = (int32_t) 0x80060084U;
constexpr int32_t  ASYNC_NOT_SUPPORT   = (int32_t) 0x80060088U;
constexpr int32_t  ASYNC_NOT_SUPPORTED = (int32_t) 0x800600a2U;
constexpr uint32_t ASYNC_WAIT_MS       = 600000;

using async_cb_fn  = void (*)(AX_ENGINE_HANDLE, AX_ENGINE_CONTEXT_T, async_task_t, int32_t, void *);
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

// the runtime rejects a NULL callback (V0.6.0) although WaitAsync polls: a no-op one
void async_noop(AX_ENGINE_HANDLE, AX_ENGINE_CONTEXT_T, async_task_t, int32_t, void *) {}

// one call in flight: the descriptors live here until its wait
struct async_call {
    const kernel *                     k = nullptr;
    std::string                        what;
    std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
    std::vector<uint32_t>              attrs;
    AX_ENGINE_IO_T                     io{};
    async_options                      opt{};
    async_task_t                       id = 0;
    bool                               submitted = false;  // the runtime accepted this call
    bool                               done      = false;  // no task to wait for (synchronous fallback)
};

[[noreturn]] void npu_fail(const kernel & k, const std::vector<AX_ENGINE_IO_BUFFER_T> & in,
                           const std::vector<AX_ENGINE_IO_BUFFER_T> & out, int ret, const char * api, const char * what) {
    for (int o = 0; o < 2; ++o) {  // the IO the kernel got (stderr: the log is asynchronous)
        const auto & bufs = o ? out : in;
        for (size_t i = 0; i < bufs.size(); ++i) {
            const AX_ENGINE_IOMETA_T & mt = o ? k.info->pOutputs[i] : k.info->pInputs[i];
            fprintf(stderr, "axera: %s 0x%x: %s %zu %s: %llu bytes (bound %llu at phy 0x%llx)\n", api, ret, o ? "output" : "input",
                    i, mt.pName, (unsigned long long) mt.nSize, (unsigned long long) bufs[i].nSize, (unsigned long long) bufs[i].phyAddr);
        }
    }
    GGML_ABORT("axera: %s: kernel %s failed (%s 0x%x)\n", what, k.desc->role.c_str(), api, ret);
}

// submit c on the kernel's context `slot`; false: the runtime refused this kernel (it runs synchronously from now)
bool async_submit(async_call & c, size_t slot) {
    const kernel &              k = *c.k;
    const async_api &           a = aapi();
    std::lock_guard<std::mutex> lock(k.amu);
    if (k.async_refused) {
        return false;
    }
    while (k.actx.size() <= slot) {
        AX_ENGINE_CONTEXT_T ctx = nullptr;
        const int32_t       rc  = a.create_context(k.handle, &ctx);
        if (rc != 0 || !ctx) {
            fprintf(stderr, "axera: kernel %s: AX_ENGINE_CreateAsyncContext 0x%x: synchronous calls\n", k.desc->role.c_str(),
                          (unsigned) rc);
            k.async_refused = true;
            return false;
        }
        k.actx.push_back(ctx);
    }
    c.attrs.assign(c.out.size(), ASYNC_OUT_UNCACHED);
    c.io.pInputs        = c.in.data();
    c.io.nInputSize     = (uint32_t) c.in.size();
    c.io.pOutputs       = c.out.data();
    c.io.nOutputSize    = (uint32_t) c.out.size();
    c.io.u64Reserved[0] = 1;  // AX_ENGINE_IO_FLAG_ALLOW_INPLACE: a state input that is also its output
    c.opt.nSize            = sizeof(c.opt);
    c.opt.nOutputAttrCount = (uint32_t) c.attrs.size();
    c.opt.pOutputAttrs     = c.attrs.data();
    int32_t rc = a.run(k.handle, k.actx[slot], &c.io, &c.opt, async_noop, nullptr, &c.id);
    if (rc == ASYNC_NOT_SUPPORT || rc == ASYNC_NOT_SUPPORTED || rc == ASYNC_PARAM_INVALID) {
        rc = a.run_group(k.handle, k.actx[slot], 0, &c.io, &c.opt, async_noop, nullptr, &c.id);
    }
    if (rc == ASYNC_NOT_SUPPORT || rc == ASYNC_NOT_SUPPORTED || rc == ASYNC_PARAM_INVALID) {
        fprintf(stderr, "axera: kernel %s: the runtime refuses asynchronous calls (0x%x): synchronous calls\n",
                      k.desc->role.c_str(), (unsigned) rc);
        k.async_refused = true;
        return false;
    }
    if (rc != 0 || !c.id) {
        npu_fail(k, c.in, c.out, rc, "RunAsync", c.what.c_str());
    }
    return true;
}

void async_wait(async_call & c) {
    int32_t       result = 0;
    const int32_t rc     = aapi().wait(c.k->handle, c.id, ASYNC_WAIT_MS, &result);
    if (rc != 0 || result != 0) {
        npu_fail(*c.k, c.in, c.out, rc != 0 ? rc : result, rc != 0 ? "WaitAsync" : "async task", c.what.c_str());
    }
}

}  // namespace

bool axera_npu_async() {
    static const bool on = [] {
        // synchronous by default: GGML_AXERA_ASYNC=1 opts in (GGML_AXERA_SYNC=1 still forces synchronous)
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

struct axera_npu_batch::impl {
    struct job {
        const kernel *                     k = nullptr;
        std::string                        what;
        std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
    };
    bool                      force_async = false;
    bool                      async_ok = false;
    bool                      threaded = false;
    std::thread               worker;
    std::mutex                mu;
    std::condition_variable   cv_work, cv_ready;
    std::deque<std::unique_ptr<job>> jobs;
    // Every accepted call, in submission order.  The submit worker appends
    // before it calls RunAsync so a waiter can release an earlier task and
    // keep the runtime queue moving even while the worker is blocked.
    std::deque<async_call *>  calls;
    std::vector<async_call *> spare;
    size_t                    inflight_jobs = 0;  // popped jobs not yet in `calls`
    bool                      stop = false;
};

static bool batch_async_ok(bool force_async) {
    if (axera_npu_async()) {
        return true;
    }
    if (!force_async) {
        return false;
    }
    const async_api & api = aapi();
    if (!api.create_context || !api.run || !api.run_group || !api.wait || !api.capability) {
        return false;
    }
    uint32_t      cap = 0;
    const int32_t rc  = api.capability(&cap);
    if (rc != 0 || !(cap & ASYNC_CAP)) {
        return false;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        fprintf(stderr, "axera: NPU calls asynchronous (prefill batch)\n");
    }
    return true;
}

void axera_npu_batch::worker_main(impl * p) {
    for (;;) {
        std::unique_ptr<axera_npu_batch::impl::job> j;
        {
            std::unique_lock<std::mutex> lk(p->mu);
            p->cv_work.wait(lk, [&] { return p->stop || !p->jobs.empty(); });
            if (p->stop && p->jobs.empty()) {
                return;
            }
            j = std::move(p->jobs.front());
            p->jobs.pop_front();
            ++p->inflight_jobs;
        }
        async_call * c = nullptr;
        {
            std::lock_guard<std::mutex> lk(p->mu);
            if (!p->spare.empty()) {
                c = p->spare.back();
                p->spare.pop_back();
            }
        }
        if (!c) {
            c = new async_call;
        }
        c->k         = j->k;
        c->what      = j->what;
        c->in        = j->in;
        c->out       = j->out;
        c->attrs.clear();
        c->io        = {};
        c->opt       = {};
        c->id        = 0;
        c->submitted = false;
        c->done      = false;
        size_t slot = 0;
        {
            std::lock_guard<std::mutex> lk(p->mu);
            for (const async_call * q : p->calls) {
                slot += q->k == j->k;
            }
            p->calls.push_back(c);
            --p->inflight_jobs;
        }
        p->cv_ready.notify_all();
        axera_thermal_guard();
        axera_timer t("kernel: RunAsync (submit)");
        const bool ok = async_submit(*c, slot);
        {
            std::lock_guard<std::mutex> lk(p->mu);
            c->submitted = ok;
            c->done      = !ok;
        }
        p->cv_ready.notify_all();
        if (!ok) {
            // A kernel that refuses asynchronous submission is not expected
            // for the Qwen4 prefill set.  Running it synchronously here would
            // race the tasks already in flight on other contexts; fail closed
            // instead of silently corrupting the chain.
            GGML_ABORT("axera: prefill submit worker: kernel %s refused async\n",
                       j->k->desc->role.c_str());
        }
    }
}

axera_npu_batch::axera_npu_batch(bool force_async) : p(new impl) {
    p->force_async = force_async;
    p->async_ok    = batch_async_ok(force_async);
    const char * e = std::getenv("GGML_AXERA_Q4E_SUBMIT_THREAD");
    const bool want_thread = !e || !*e || std::atoi(e) != 0;
    p->threaded = p->async_ok && want_thread;
    if (p->threaded) {
        p->worker = std::thread(worker_main, p);
    }
}

axera_npu_batch::~axera_npu_batch() {
    wait();
    {
        std::lock_guard<std::mutex> lk(p->mu);
        p->stop = true;
    }
    p->cv_work.notify_all();
    if (p->worker.joinable()) {
        p->worker.join();
    }
    for (async_call * c : p->spare) {
        delete c;
    }
    delete p;
}

size_t axera_npu_batch::size() const {
    std::lock_guard<std::mutex> lk(p->mu);
    return p->calls.size() + p->jobs.size() + p->inflight_jobs;
}

void axera_npu_batch::add(const kernel & k, std::vector<AX_ENGINE_IO_BUFFER_T> & in, std::vector<AX_ENGINE_IO_BUFFER_T> & out,
                          const char * what) {
    GGML_ASSERT(in.size() == k.info->nInputSize && out.size() == k.info->nOutputSize);
    if (p->threaded && !k.async_refused) {
        auto j    = std::make_unique<impl::job>();
        j->k      = &k;
        j->what   = what;
        j->in     = in;
        j->out    = out;
        {
            std::lock_guard<std::mutex> lk(p->mu);
            p->jobs.push_back(std::move(j));
        }
        p->cv_work.notify_one();
        return;
    }
    if (p->async_ok && !k.async_refused) {
        // Caller asked for the old inline submission window.
        size_t slot = 0;
        for (const async_call * c : p->calls) {
            slot += c->k == &k;
        }
        async_call * c = nullptr;
        if (!p->spare.empty()) {
            c = p->spare.back();
            p->spare.pop_back();
        } else {
            c = new async_call;
        }
        c->k         = &k;
        c->what      = what;
        c->in        = in;
        c->out       = out;
        c->attrs.clear();
        c->io  = {};
        c->opt = {};
        c->id  = 0;
        c->submitted = false;
        c->done      = false;
        axera_thermal_guard();
        axera_timer t("kernel: RunAsync (submit)");
        if (async_submit(*c, slot)) {
            c->submitted = true;
            p->calls.push_back(c);
            return;
        }
        p->spare.push_back(c);
    }
    wait();  // (a synchronous call after the calls in flight)
    k.run(in, out, what);
}

void axera_npu_batch::wait() {
    const size_t total = size();
    wait_prefix(total);
}

void axera_npu_batch::wait_prefix(size_t n) {
    if (n == 0) {
        return;
    }
    axera_timer t("kernel: WaitAsync (batch)");
    if (!p->threaded) {
        if (p->calls.empty()) {
            return;
        }
        n = std::min(n, p->calls.size());
        for (size_t i = 0; i < n; ++i) {
            async_wait(*p->calls[i]);
            p->spare.push_back(p->calls[i]);
        }
        p->calls.erase(p->calls.begin(), p->calls.begin() + (std::ptrdiff_t) n);
        return;
    }
    while (n > 0) {
        async_call * c = nullptr;
        {
            std::unique_lock<std::mutex> lk(p->mu);
            p->cv_ready.wait(lk, [&] {
                return !p->calls.empty() && (p->calls.front()->submitted || p->calls.front()->done);
            });
            c = p->calls.front();
            p->calls.pop_front();
        }
        if (c->submitted && !c->done) {
            async_wait(*c);
        }
        {
            std::lock_guard<std::mutex> lk(p->mu);
            c->submitted = false;
            c->done      = false;
            p->spare.push_back(c);
        }
        p->cv_ready.notify_all();
        --n;
    }
}

kernel::~kernel() {
    if (handle) {
        AX_ENGINE_DestroyHandle(handle);
    }
}

int kernel::find_input(const std::string & name) const {
    for (uint32_t i = 0; i < info->nInputSize; ++i) {
        if (name == info->pInputs[i].pName) {
            return (int) i;
        }
    }
    return -1;
}

int kernel::input(const std::string & name) const {
    const int i = find_input(name);
    if (i < 0) {
        GGML_ABORT("axera: kernel %s (%s) has no input %s\n", desc->role.c_str(), desc->file.c_str(), name.c_str());
    }
    return i;
}

int kernel::find_output(const std::string & name) const {
    for (uint32_t i = 0; i < info->nOutputSize; ++i) {
        if (name == info->pOutputs[i].pName) {
            return (int) i;
        }
    }
    return -1;
}

int kernel::output(const std::string & name) const {
    const int i = find_output(name);
    if (i < 0) {
        GGML_ABORT("axera: kernel %s (%s) has no output %s\n", desc->role.c_str(), desc->file.c_str(), name.c_str());
    }
    return i;
}

void kernel::run(std::vector<AX_ENGINE_IO_BUFFER_T> & in, std::vector<AX_ENGINE_IO_BUFFER_T> & out,
                 const char * what) const {
    GGML_ASSERT(in.size() == info->nInputSize && out.size() == info->nOutputSize);
    axera_timer tpre("kernel: host pre");
    AX_ENGINE_IO_T io;
    memset(&io, 0, sizeof(io));
    io.pInputs     = in.data();
    io.nInputSize  = (uint32_t) in.size();
    io.pOutputs    = out.data();
    io.nOutputSize = (uint32_t) out.size();
    // debug: GGML_AXERA_DUMP_ROLE=<role> GGML_AXERA_DUMP_DIR=<dir>: the role's first call's inputs as <dir>/<input>.bin,
    // then exit before running it (to replay it alone)
    static const char * dump_role = getenv("GGML_AXERA_DUMP_ROLE");
    static const char * dump_at_s = getenv("GGML_AXERA_DUMP_CALL");
    static const uint64_t dump_at = dump_at_s ? strtoull(dump_at_s, nullptr, 10) : 0;
    static std::map<std::string, uint64_t> dump_calls;
    const uint64_t call_no = dump_calls[desc->role]++;
    static const std::string dump_roles = [] {
        const char * e = getenv("GGML_AXERA_DUMP_ROLES");
        return e ? std::string(e) : std::string();
    }();
    static const std::string dump_only = [] {
        const char * e = getenv("GGML_AXERA_DUMP_ONLY");
        return e ? std::string(",") + e + "," : std::string();
    }();
    static const char * dump_all_role = getenv("GGML_AXERA_DUMP_ALL_ROLE");
    static const uint64_t dump_first = getenv("GGML_AXERA_DUMP_FIRST") ?
        strtoull(getenv("GGML_AXERA_DUMP_FIRST"), nullptr, 10) : 0;
    static const uint64_t dump_last = getenv("GGML_AXERA_DUMP_LAST") ?
        strtoull(getenv("GGML_AXERA_DUMP_LAST"), nullptr, 10) : UINT64_MAX;
    static const bool dump_full_first = getenv("GGML_AXERA_DUMP_FULL_FIRST") != nullptr;
    auto write_inputs = [&](const std::string & dir, bool full = false) {
        mkdir(dir.c_str(), 0777);
        for (size_t i = 0; i < in.size(); ++i) {
            const std::string name = info->pInputs[i].pName;
            if (!full && !dump_only.empty() && dump_only.find("," + name + ",") == std::string::npos) {
                continue;
            }
            const std::string p = dir + "/" + name + ".bin";
            FILE *            f = fopen(p.c_str(), "wb");
            GGML_ASSERT(f && in[i].pVirAddr);
            fwrite(in[i].pVirAddr, 1, info->pInputs[i].nSize, f);
            fclose(f);
        }
    };
    bool dump_role_at_match = false;
    if (!dump_roles.empty()) {
        const std::string a   = "," + dump_roles + ",";
        const size_t      pos = a.find("," + desc->role + ":");
        if (pos != std::string::npos) {
            const size_t s0 = pos + desc->role.size() + 2;
            dump_role_at_match = call_no == strtoull(a.c_str() + s0, nullptr, 10);
        }
    }
    if ((dump_role && desc->role == dump_role && call_no == dump_at) || dump_role_at_match) {
        const char * dir = getenv("GGML_AXERA_DUMP_DIR");
        write_inputs(dir ? dir : ".");
        fprintf(stderr, "axera: %s: %zu inputs of %s dumped to %s\n", what, in.size(), desc->role.c_str(), dir ? dir : ".");
        if (!getenv("GGML_AXERA_DUMP_NOEXIT")) {
            exit(0);
        }
    }
    if (dump_all_role && desc->role == dump_all_role && call_no >= dump_first && call_no <= dump_last) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/call_%05llu", getenv("GGML_AXERA_DUMP_DIR") ? getenv("GGML_AXERA_DUMP_DIR") : ".",
                 (unsigned long long) call_no);
        write_inputs(path, dump_full_first && call_no == dump_first);
        fprintf(stderr, "axera: %s: %zu inputs of %s call %llu dumped to %s\n", what, in.size(), desc->role.c_str(),
                (unsigned long long) call_no, path);
    }
    static const bool io_stats = getenv("GGML_AXERA_IO_STATS") != nullptr;
    if (io_stats) {
        static std::set<std::string> seen;
        if (seen.insert(desc->role).second) {
            auto align_of = [](uint64_t a) { return a ? (a & (~a + 1)) : 0ull; };
            unsigned min_a = ~0u, n4k = 0, nbad = 0;
            for (const auto & b : in) {
                const unsigned a = (unsigned) std::min<uint64_t>(align_of(b.phyAddr), 1u << 20);
                min_a = std::min(min_a, a);
                n4k += (b.phyAddr & 4095) == 0;
                nbad += (b.phyAddr & 127) != 0;
            }
            for (const auto & b : out) {
                const unsigned a = (unsigned) std::min<uint64_t>(align_of(b.phyAddr), 1u << 20);
                min_a = std::min(min_a, a);
                n4k += (b.phyAddr & 4095) == 0;
                nbad += (b.phyAddr & 127) != 0;
            }
            fprintf(stderr, "axera io stats: %-16s in %zu out %zu min-align %u, 4k %u/%zu, <128B %u\n", desc->role.c_str(),
                    in.size(), out.size(), min_a, n4k, in.size() + out.size(), nbad);
        }
    }
    // debug: GGML_AXERA_REPEAT_ROLE=<role> GGML_AXERA_REPEAT_CALL=<n> GGML_AXERA_REPEAT_N=<runs>: time the real call
    // and then repeat it with the same IO and buffers, then exit before the mutated state is used. This distinguishes a
    // kernel's real-input cost from one call's host/runtime overhead (the repeat keeps the prepared IO arrays).
    static const char * repeat_role = getenv("GGML_AXERA_REPEAT_ROLE");
    static const uint64_t repeat_at_s = [] {
        const char * e = getenv("GGML_AXERA_REPEAT_CALL");
        return e ? strtoull(e, nullptr, 10) : 0;
    }();
    static const int repeat_n = [] {
        const char * e = getenv("GGML_AXERA_REPEAT_N");
        return e ? atoi(e) : 100;
    }();
    if (repeat_role && desc->role == repeat_role && call_no == repeat_at_s) {
        AX_ENGINE_IO_T rio;
        memset(&rio, 0, sizeof(rio));
        rio.pInputs     = in.data();
        rio.nInputSize  = (uint32_t) in.size();
        rio.pOutputs    = out.data();
        rio.nOutputSize = (uint32_t) out.size();
        const auto t0 = std::chrono::steady_clock::now();
        int        r0 = AX_ENGINE_RunSync(handle, &rio);
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeat_n && r0 == 0; ++i) {
            r0 = AX_ENGINE_RunSync(handle, &rio);
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double first = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double rest  = std::chrono::duration<double, std::milli>(t2 - t1).count();
        fprintf(stderr, "axera repeat: %s call %llu: first %.3f ms, %.3f ms/run over %d runs%s (0x%x)\n",
                desc->role.c_str(), (unsigned long long) call_no, first, repeat_n ? rest / repeat_n : 0.0, repeat_n,
                r0 ? " FAILED" : "", r0);
        exit(r0 ? 1 : 0);
    }
    // debug: GGML_AXERA_CALL_HASH=<role>: a hash of every IO of at most 2 MiB before and after each call of the role
    // (the host's cached lines dropped first, so the hash is of what the NPU sees and wrote). Two runs of one command
    // then show the first call and the buffer where they part.
    static const char * hash_role = getenv("GGML_AXERA_CALL_HASH");
    auto io_hash = [&](const char * when) {
        for (int o = 0; o < 2; ++o) {
            const auto & bufs = o ? out : in;
            for (size_t i = 0; i < bufs.size(); ++i) {
                const AX_ENGINE_IOMETA_T & mt = o ? info->pOutputs[i] : info->pInputs[i];
                static const size_t hash_max = [] {
                    const char * e = getenv("GGML_AXERA_CALL_HASH_MAX");
                    return e ? (size_t) strtoull(e, nullptr, 10) : (size_t) (2u << 20);
                }();
                if (mt.nSize > hash_max) {
                    continue;
                }
                AX_SYS_MinvalidateCache(bufs[i].phyAddr, bufs[i].pVirAddr, mt.nSize);
                const unsigned char * q = (const unsigned char *) bufs[i].pVirAddr;
                unsigned long long    h = 1469598103934665603ull;
                for (AX_U32 j = 0; j < mt.nSize; ++j) {
                    h = (h ^ q[j]) * 1099511628211ull;
                }
                fprintf(stderr, "axera hash: %s %llu %s %s %016llx\n", desc->role.c_str(), (unsigned long long) call_no, when,
                        mt.pName, h);
            }
        }
    };
    const bool hash_this = hash_role && desc->role == hash_role;
    if (hash_this) {
        io_hash("pre");
    }
    {
        axera_timer guard("kernel: thermal guard");
        axera_thermal_guard();
    }
    tpre.stop();
    bool done = false;
    if (axera_npu_async() && !async_refused) {
        axera_timer trun("kernel: RunAsync");
        async_call  c;
        c.k    = this;
        c.what = what;
        c.in   = in;
        c.out  = out;
        if (async_submit(c, 0)) {
            async_wait(c);
            done = true;
        }
    }
    if (!done) {
        axera_timer trun("kernel: RunSync");
        const int   ret = AX_ENGINE_RunSync(handle, &io);
        trun.stop();
        if (ret != 0) {
            npu_fail(*this, in, out, ret, "RunSync", what);
        }
    }
    if (hash_this) {
        io_hash("post");
    }
    if (dump_all_role && desc->role == dump_all_role && call_no >= dump_first && call_no <= dump_last &&
        getenv("GGML_AXERA_DUMP_OUTPUTS")) {
        char path[4096];
        snprintf(path, sizeof(path), "%s/call_%05llu", getenv("GGML_AXERA_DUMP_DIR") ? getenv("GGML_AXERA_DUMP_DIR") : ".",
                 (unsigned long long) call_no);
        for (size_t i = 0; i < out.size(); ++i) {
            const std::string p = std::string(path) + "/out_" + info->pOutputs[i].pName + ".bin";
            FILE *            f = fopen(p.c_str(), "wb");
            GGML_ASSERT(f && out[i].pVirAddr);
            fwrite(out[i].pVirAddr, 1, info->pOutputs[i].nSize, f);
            fclose(f);
        }
    }
}

static std::unique_ptr<kernel> load_kernel(const std::string & dir, const kernel_desc & d);

static bool is_lazy_role(const std::string & model_name, const std::string & role) {
    if (model_name == "qwen35_moe_sgl") {
        // Multi-concurrency (NP>1 / NP>=5 / NP>8) & speculative kernels load strictly on demand so -np 1..8 pay zero extra load/CMM.
        return role == "decode.batch" || role == "decode.batch16" ||
               role == "decode.verify.mtp" || role == "gdn.apply.mtp" ||
               role == "decode.verify.batch" || role == "decode.verify.batch4" ||
               role == "decode.verify.batch8" || role == "decode.verify.batch8x4" ||
               role == "decode.verify.batch16" || role == "decode.verify.batch16x4" || role == "decode.verify.batch16x8" ||
               role.rfind("decode.verify.dflash", 0) == 0 ||
               role == "decode.verify.t16" || role == "gdn.apply.t16" || role == "gdn.apply.t4" ||
               role == "lm_head.verify16" || role == "lm_head.verify16.argmax" ||
               role == "lm_head.verify32" || role == "lm_head.verify32.argmax" ||
               role == "lm_head.verify64" || role == "lm_head.verify64.argmax" ||
               role == "lm_head.verify128" || role == "lm_head.verify128.argmax" ||
               role == "lm_head.draft" || role == "lm_head.gemm" ||
               role == "mixed.step.t128" || role == "vit" ||
               role.rfind("mtp.", 0) == 0 || role.rfind("dflash.", 0) == 0;
    }
    if (model_name == "qwen38_27b") {
        // multi-concurrency & DFlash2 kernels load only on demand (the -np 1 / -np 4 paths never load 8-slot kernels)
        return role == "decode.batch" || role == "mixed.step" || role == "mixed.step.t128" ||
               role == "mixed.step.t128.dflash" ||
               role == "lm_head.verify8" || role == "lm_head.verify16" ||
               role == "lm_head.verify32" || role == "lm_head.verify64" ||
               role == "lm_head.verify8.argmax" || role == "lm_head.verify16.argmax" ||
               role == "lm_head.verify32.argmax" || role == "lm_head.verify64.argmax" ||
               role == "gdn.apply" ||
               role == "decode.verify.batch8x4" ||
               role.rfind("decode.verify.dflash", 0) == 0 ||
               role.rfind("dflash.", 0) == 0;
    }
    if (model_name != "qwen4_moe" && model_name != "qwen4_moe_text" &&
        model_name != "qwen4exp" && model_name != "qwen4_exp" && model_name != "qwen4_exp_text") {
        return false;
    }
    return role.rfind("mtp_", 0) == 0 || role.rfind("ver_", 0) == 0;
}

kernel & manifest::get(const std::string & role) const {
    {
        std::lock_guard<std::mutex> lk(load_mu);
        auto it = loaded.find(role);
        if (it != loaded.end() && it->second) {
            return *it->second;
        }
    }
    auto dit = kernels.find(role);
    if (dit == kernels.end()) {
        GGML_ABORT("axera: the manifest of %s (model %s) has no kernel for %s\n", dir.c_str(), model.c_str(), role.c_str());
    }
    const int64_t k0 = ggml_time_us();
    auto k = load_kernel(dir, dit->second);
    const double took_ms = (ggml_time_us() - k0) / 1e3;
    if (std::getenv("GGML_AXERA_PROF")) {
        fprintf(stderr, "axera prof: kernel load %-24s %8.1f ms  %s\n", role.c_str(), took_ms, dit->second.file.c_str());
    }
    std::lock_guard<std::mutex> lk(load_mu);
    auto & slot = loaded[role];
    if (!slot) {
        slot = std::move(k);
    }
    return *slot;
}

void manifest::preload(const std::vector<std::string> & roles) const {
    std::vector<const kernel_desc *> order;
    {
        std::lock_guard<std::mutex> lk(load_mu);
        for (const std::string & role : roles) {
            auto dit = kernels.find(role);
            if (dit == kernels.end()) {
                continue;
            }
            auto lit = loaded.find(role);
            if (lit != loaded.end() && lit->second) {
                continue;
            }
            order.push_back(&dit->second);
        }
    }
    if (order.empty()) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    const char * lt = std::getenv("AXERA_KERNEL_LOAD_THREADS");
    const int nt = std::min<int>((int) order.size(), lt ? std::max(1, std::atoi(lt)) : 8);
    std::vector<std::unique_ptr<kernel>> out(order.size());
    std::vector<double> took(order.size());
    std::atomic<size_t> nextk{ 0 };
    auto one = [&] {
        for (size_t i; (i = nextk.fetch_add(1)) < order.size();) {
            const int64_t k0 = ggml_time_us();
            out[i] = load_kernel(dir, *order[i]);
            took[i] = (ggml_time_us() - k0) / 1e3;
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < nt; ++i) {
        th.emplace_back(one);
    }
    one();
    for (auto & t : th) {
        t.join();
    }
    {
        std::lock_guard<std::mutex> lk(load_mu);
        for (size_t i = 0; i < order.size(); ++i) {
            auto & slot = loaded[order[i]->role];
            if (!slot) {
                slot = std::move(out[i]);
            }
        }
    }
    if (std::getenv("GGML_AXERA_PROF")) {
        for (size_t i = 0; i < order.size(); ++i) {
            fprintf(stderr, "axera prof: kernel load %-24s %8.1f ms  %s\n", order[i]->role.c_str(), took[i], order[i]->file.c_str());
        }
    }
    GGML_LOG_INFO("axera: %s: %zu lazy kernels loaded in %.2f s\n", dir.c_str(), order.size(), (ggml_time_us() - t0) / 1e6);
}

kernel & manifest::load_memory(const std::string & role, std::vector<char> model) const {
    std::lock_guard<std::mutex> lk(load_mu);
    auto it = loaded.find(role);
    if (it != loaded.end() && it->second) {
        GGML_ASSERT(it->second->model == model);
        return *it->second;
    }
    auto d   = std::make_unique<kernel_desc>();
    d->role  = role;
    d->file  = "<memory>";
    auto k   = std::make_unique<kernel>();
    k->desc  = d.get();
    k->model = std::move(model);
    int ret  = k->model.empty() ? -1 : AX_ENGINE_CreateHandle(&k->handle, k->model.data(), k->model.size());
    if (ret == 0) {
        axera_npu_set_affinity(k->handle, role.c_str(), "<memory>");
    }
    if (ret == 0) {
        ret = AX_ENGINE_CreateContext(k->handle);
    }
    if (ret == 0) {
        ret = AX_ENGINE_GetIOInfo(k->handle, &k->info);
    }
    if (ret != 0) {
        GGML_ABORT("axera: failed to load the in-memory kernel %s (0x%x)\n", role.c_str(), ret);
    }
    extra_desc.push_back(std::move(d));
    auto & out  = *k;
    loaded[role] = std::move(k);
    return out;
}

const param_desc & manifest::param(const std::string & kind, const std::string & name) const {
    auto k = params.find(kind);
    if (k == params.end() || !k->second.count(name)) {
        GGML_ABORT("axera: the manifest of %s has no %s parameter %s\n", dir.c_str(), kind.c_str(), name.c_str());
    }
    return k->second.at(name);
}

static std::vector<io_desc> read_io(const nlohmann::json & a) {
    std::vector<io_desc> v;
    for (const auto & e : a) {
        io_desc d;
        d.name  = e.at("name").get<std::string>();
        d.bytes = e.at("bytes").get<uint64_t>();
        d.dtype = e.at("dtype").get<int>();
        d.shape = e.at("shape").get<std::vector<int64_t>>();
        d.param = e.value("param", std::string());
        d.kind  = e.value("kind", std::string());
        v.push_back(std::move(d));
    }
    return v;
}

static std::unique_ptr<kernel> load_kernel(const std::string & dir, const kernel_desc & d) {
    const std::string path = dir + "/" + d.file;
    std::ifstream     f(path, std::ios::binary);
    auto              k = std::make_unique<kernel>();
    k->desc             = &d;
    k->model.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    int ret = k->model.empty() ? -1 : AX_ENGINE_CreateHandle(&k->handle, k->model.data(), k->model.size());
    if (ret == 0) {
        axera_npu_set_affinity(k->handle, d.role.c_str(), d.file.c_str());
    }
    if (ret == 0) {
        ret = AX_ENGINE_CreateContext(k->handle);
    }
    if (ret == 0) {
        ret = AX_ENGINE_GetIOInfo(k->handle, &k->info);
    }
    if (ret != 0) {
        GGML_ABORT("axera: failed to load kernel %s (%s, 0x%x)\n", d.role.c_str(), path.c_str(), ret);
    }
    // the kernel's IO table is the manifest's
    bool same = k->info->nInputSize == d.in.size() && k->info->nOutputSize == d.out.size();
    for (size_t i = 0; same && i < d.in.size(); ++i) {
        // The engine's meta size is 32-bit; a manifest IO above 4 GiB cannot be compared there.
        same = d.in[i].name == k->info->pInputs[i].pName &&
               (d.in[i].bytes > UINT32_MAX || d.in[i].bytes == k->info->pInputs[i].nSize);
    }
    for (size_t i = 0; same && i < d.out.size(); ++i) {
        same = d.out[i].name == k->info->pOutputs[i].pName &&
               (d.out[i].bytes > UINT32_MAX || d.out[i].bytes == k->info->pOutputs[i].nSize);
    }
    if (!same) {
        fprintf(stderr, "axera: kernel %s: engine in=%u out=%u, manifest in=%zu out=%zu\n",
                d.role.c_str(), k->info->nInputSize, k->info->nOutputSize, d.in.size(), d.out.size());
        for (uint32_t i = 0; i < k->info->nInputSize; ++i) {
            const char * mn = i < d.in.size() ? d.in[i].name.c_str() : "<none>";
            const uint64_t mb = i < d.in.size() ? d.in[i].bytes : 0;
            fprintf(stderr, "axera: in[%u] engine %s %llu | manifest %s %llu\n", i,
                    k->info->pInputs[i].pName, (unsigned long long) k->info->pInputs[i].nSize, mn, (unsigned long long) mb);
        }
        for (uint32_t i = 0; i < k->info->nOutputSize; ++i) {
            const char * mn = i < d.out.size() ? d.out[i].name.c_str() : "<none>";
            const uint64_t mb = i < d.out.size() ? d.out[i].bytes : 0;
            fprintf(stderr, "axera: out[%u] engine %s %llu | manifest %s %llu\n", i,
                    k->info->pOutputs[i].pName, (unsigned long long) k->info->pOutputs[i].nSize, mn, (unsigned long long) mb);
        }
        GGML_ABORT("axera: kernel %s (%s): its IO is not the manifest's\n", d.role.c_str(), path.c_str());
    }
    return k;
}

static std::unique_ptr<manifest> load_manifest(const std::string & dir) {
    std::ifstream f(dir + "/manifest.json");
    if (!f.good()) {
        return nullptr;
    }
    const nlohmann::json j = nlohmann::json::parse(f);
    auto                 m = std::make_unique<manifest>();
    m->dir                 = dir;
    if (j.at("format").get<int>() != 1) {
        GGML_ABORT("axera: %s/manifest.json: format %d, this backend reads format 1\n", dir.c_str(), j.at("format").get<int>());
    }
    m->model   = j.at("model").get<std::string>();
    m->context = j.at("context").get<int64_t>();
    m->cores   = j.at("cores").get<int>();
    m->phases  = j.value("phases", 4);
    if (j.contains("multichip")) {
        const auto & mcj = j.at("multichip");
        m->mc.world      = mcj.value("world", 1);
        m->mc.tp         = mcj.value("tp", 1);
        m->mc.ep         = mcj.value("ep", 1);
        m->mc.comm_mode  = mcj.value("comm", std::string(m->mc.world > 1 ? "inproc" : "none"));
        if (mcj.contains("rank_dirs")) {
            m->mc.rank_dirs = mcj.at("rank_dirs").get<std::vector<std::string>>();
        }
    }
    for (const auto & [kind, ps] : j.at("params").items()) {
        for (const auto & [name, p] : ps.items()) {
            param_desc d;
            d.gguf    = p.at("gguf").get<std::string>();
            d.convert = p.at("convert").get<std::string>();
            d.bytes   = p.at("bytes").get<uint64_t>();
            d.dtype   = p.at("dtype").get<int>();
            d.shape   = p.at("shape").get<std::vector<int64_t>>();
            d.vperm   = p.value("vperm", std::string());
            m->params[kind][name] = std::move(d);
        }
    }
    for (const auto & [role, k] : j.at("kernels").items()) {
        kernel_desc d;
        d.role = role;
        d.file = k.at("file").get<std::string>();
        d.in   = read_io(k.at("in"));
        d.out  = read_io(k.at("out"));
        if (k.contains("packs")) {
            d.packs = k.at("packs").get<std::map<std::string, size_t>>();
            for (const auto & e : k.at("members")) {
                pack_member pm;
                pm.name   = e.at("name").get<std::string>();
                pm.pack   = e.at("pack").get<std::string>();
                pm.param  = e.at("param").get<std::string>();
                pm.kind   = e.at("kind").get<std::string>();
                pm.layer  = e.value("layer", -1);
                pm.offset = e.at("offset").get<size_t>();
                pm.bytes  = e.at("bytes").get<size_t>();
                if (e.contains("strips")) {
                    const auto s  = e.at("strips").get<std::vector<int64_t>>();
                    pm.strip_rows = s.at(0);
                    pm.strip_cols = s.at(1);
                    pm.strip_w    = s.at(2);
                    GGML_ASSERT(pm.strip_w > 0 && pm.strip_cols % pm.strip_w == 0 &&
                                pm.bytes % (size_t) (pm.strip_rows * pm.strip_cols) == 0);
                }
                if (e.contains("blocks")) {
                    const auto & b   = e.at("blocks");
                    pm.blk_rows      = b.at("rows").get<size_t>();
                    pm.blk_row_bytes = b.at("row_bytes").get<size_t>();
                    for (const auto & r : b.at("ranges")) {
                        pm.ranges.push_back({ r.at(0).get<size_t>(), r.at(1).get<size_t>() });
                    }
                    GGML_ASSERT(pm.blk_rows * pm.blk_row_bytes == pm.bytes);
                }
                GGML_ASSERT(d.packs.count(pm.pack) && pm.offset + pm.bytes <= d.packs.at(pm.pack));
                d.members.push_back(std::move(pm));
            }
        }
        m->kernels[role] = std::move(d);
    }
    const int64_t t0 = ggml_time_us();
    // The handles are created on a few threads: one after another the 35B's 29 kernels take 5.9 s, on 8 threads 1.6 s.
    // AXERA_KERNEL_LOAD_THREADS=1 goes back to one at a time.
    const char * lt = std::getenv("AXERA_KERNEL_LOAD_THREADS");
    const int    nt = lt ? std::max(1, std::atoi(lt)) : 8;
    if (m->mc.world > 1) {
        GGML_LOG_INFO("axera: %s: multi-chip model %s (world=%d), deferring %zu kernels to AXCL rank engine\n",
                      dir.c_str(), m->model.c_str(), m->mc.world, m->kernels.size());
        return m;
    }
    std::vector<const kernel_desc *> order;
    for (const auto & [role, d] : m->kernels) {
        if (is_lazy_role(m->model, role)) {
            continue;
        }
        order.push_back(&d);
        m->loaded[role] = nullptr;
    }
    std::vector<double>      took(order.size());
    std::atomic<size_t>      nextk{ 0 };
    auto                     one = [&] {
        for (size_t i; (i = nextk.fetch_add(1)) < order.size();) {
            const int64_t k0 = ggml_time_us();
            auto          k  = load_kernel(dir, *order[i]);
            took[i]          = (ggml_time_us() - k0) / 1e3;
            m->loaded.at(order[i]->role) = std::move(k);
        }
    };
    std::vector<std::thread> th;
    for (int i = 1; i < nt; ++i) {
        th.emplace_back(one);
    }
    one();
    for (auto & t : th) {
        t.join();
    }
    if (std::getenv("GGML_AXERA_PROF")) {
        for (size_t i = 0; i < order.size(); ++i) {
            fprintf(stderr, "axera prof: kernel load %-24s %8.1f ms  %s\n", order[i]->role.c_str(), took[i], order[i]->file.c_str());
        }
    }
    GGML_LOG_INFO("axera: %s: model %s, context %lld, %zu/%zu kernels loaded in %.1f s\n", dir.c_str(), m->model.c_str(),
                  (long long) m->context, order.size(), m->kernels.size(), (ggml_time_us() - t0) / 1e6);
    if (std::getenv("GGML_AXERA_PROF")) {
        fprintf(stderr, "axera prof: kernels: %zu/%zu loaded in %.2f s\n", order.size(), m->kernels.size(), (ggml_time_us() - t0) / 1e6);
    }
    return m;
}

bool axcl_multichip_env_active() {
    const char * aot = std::getenv("GGML_AXERA_AOT_MANIFEST");
    if (aot && aot[0]) {
        return true;
    }
    const char * w = std::getenv("GGML_AXERA_MC_WORLD");
    return w && std::atoi(w) > 1;
}

static std::unique_ptr<manifest> load_aot_manifest_stub(const std::string & aot_path, const char * dir_env) {
    const char * w_env = std::getenv("GGML_AXERA_MC_WORLD");
    const int    world = (w_env && std::atoi(w_env) > 0) ? std::atoi(w_env) : 4;

    dsv41_aot_manifest aot;
    if (!dsv41_load_aot_manifest_file(aot_path, world, aot)) {
        GGML_LOG_ERROR("axera: failed to parse GGML_AXERA_AOT_MANIFEST=%s\n", aot_path.c_str());
        return nullptr;
    }
    auto m               = std::make_unique<manifest>();
    m->model             = "deepseek_v4_1_flash";
    m->aot_manifest_path = aot_path;
    m->context           = aot.context_len > 0 ? aot.context_len : 4096;
    m->cores             = 4;
    m->mc.world          = world;
    m->mc.tp             = world;
    m->mc.ep             = world;
    m->mc.comm_mode      = "axccl";
    if (dir_env && dir_env[0]) {
        m->dir = dir_env;
    } else {
        const size_t slash = aot_path.find_last_of('/');
        m->dir             = (slash != std::string::npos) ? aot_path.substr(0, slash) : ".";
    }
    for (const auto & [role, file] : aot.shared_roles) {
        kernel_desc kd;
        kd.role          = role;
        kd.file          = file;
        m->kernels[role] = std::move(kd);
    }
    GGML_LOG_INFO("axera: loaded Strict-AOT manifest %s (entries=%d, world=%d, context=%lld, dspark_v2=%d)\n",
                  aot_path.c_str(), aot.mapped_entries, world, (long long) m->context, (int) aot.dspark_v2);
    return m;
}

const manifest * kernels() {
    static std::once_flag            once;
    static std::unique_ptr<manifest> m;
    std::call_once(once, [] {
        const char * aot = std::getenv("GGML_AXERA_AOT_MANIFEST");
        const char * dir = std::getenv("GGML_AXERA_KERNEL_DIR");
        if (aot && aot[0]) {
            m = load_aot_manifest_stub(aot, dir);
            return;
        }
        if (axcl_multichip_env_active()) {
            if (dir && dir[0]) {
                m = load_manifest(dir);
            }
            return;
        }
        if (!axera_runtime_init()) {
            return;
        }
        if (dir && dir[0]) {
            m = load_manifest(dir);
        }
    });
    return m.get();
}

}  // namespace axera

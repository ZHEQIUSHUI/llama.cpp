// Axera NPU backend core: the NPU runtime, CMM buffers, the host worker pool, profiling (model independent)
//
// - Device memory is CMM allocated cached (AX_SYS_MemAllocCached). It is host-visible, so the CPU backend works on
//   it directly for every op this backend does not take; the NPU addresses it physically. Cache maintenance: the CPU
//   side flushes after writing, the NPU side flushes its output range before a run (no dirty line may be evicted over
//   the result) and invalidates it afterwards.
// - GGML_AXERA_PROF=1: wall time per part, printed at exit. GGML_AXERA_TRACE=1: every graph's kind and time.
#pragma once

#include "ggml-impl.h"

#include "affinity.h"

#include <ax_engine_api.h>
#include <ax_sys_api.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

inline constexpr size_t AXERA_ALIGNMENT = 128;
// the largest single IO: the runtime's size field overflows at 2 GiB (packs are split well below it)
// pack members (params.cpp) stay well below this; a whole-model IO is not limited by it: SDK V0.9.0's
// AX_ENGINE_IO_BUFFER_T carries a 64-bit nSize (see axera_io), so the Qwen3.8-Flash-Next expert banks are single IOs.
inline constexpr size_t AXERA_IO_MAX = (size_t) 2 << 30;

// the backend's buffers (CMM, or the mapped GGUF): ggml-axera-buffer.cpp
bool ggml_backend_buffer_is_axera(struct ggml_backend_buffer * buffer);

// AX_SYS / AX_ENGINE, once per process; false if the NPU is unavailable
bool axera_runtime_init();
// GGML_AXERA_NPU_CORES: validate each kernel's compiled core count and bind its handle to those physical cores
bool axera_npu_cores_enabled();
void axera_npu_check_cores(const char * role, const char * file);
void axera_npu_set_affinity(AX_ENGINE_HANDLE handle, const char * role, const char * file);
// CMM total / free (/proc/ax_proc/mem_cmm_info)
void axera_cmm_memory(size_t * free, size_t * total);
// GGML_AXERA_KEEP_PAGES=1: the load keeps the old pinning and page-release timing, for debugging
bool axera_keep_pages();
// a weight in the GGUF file mapping whose data has been converted into CMM: its pages dropped from the process (they
// are the file's, read only: a later read faults them in again) and from the kernel page cache. Nothing for any other
// buffer. Unless `force`, the token embedding tables stay mapped: their rows are read on demand on the CPU
void axera_drop_mapped(const struct ggml_tensor * t, bool force = false);
// a mapped weight that stays in use on the CPU (a table read per image size): ask the kernel to read it in now
void axera_keep_mapped(const struct ggml_tensor * t);
// queue the same pages for release from the kernel page cache (posix_fadvise DONTNEED), not from the process mapping
void axera_drop_file_pages(const struct ggml_tensor * t);
// release one mapped tensor's byte range from the kernel page cache; the caller keeps the mapping and may fault it in
// again.  The request runs on the background queue, so a page-cache trim does not stall a gather.
void axera_drop_file_range(const struct ggml_tensor * t, size_t off, size_t bytes);
// coalesce and release the queued file-page ranges: the backend calls it after the model's first graph (its init)
void axera_flush_file_pages();
// read a mapped tensor's file range into the page cache on the host pool, ahead of a conversion that reads it whole
void axera_page_in(const struct ggml_tensor * t);
// resolve a _Mapped GGUF tensor to its backing file path, byte offset, and byte length
bool axera_tensor_file_loc(const struct ggml_tensor * t, std::string & path, uint64_t & file_off, size_t & nbytes);
// direct-to-CMM /dev/nvme_cmm P2P DMA loader for verbatim weight transfers (GGML_AXERA_NVME_CMM=auto|1|0).
// Returns false cleanly (zero /dev/nvme_cmm syscalls when =0, graceful fallback on older BSPs or unaligned offsets).
bool axera_nvme_cmm_load_file_range(const std::string & path, uint64_t file_off,
                                    struct ggml_backend_axera_buffer_context * dst_cmm, void * dst_vir, size_t bytes);
bool axera_nvme_cmm_load_tensor(const struct ggml_tensor * t,
                                struct ggml_backend_axera_buffer_context * dst_cmm, void * dst_vir, size_t bytes);
// release cached /dev/nvme_cmm file readers and log DMA summary after model init
void axera_nvme_cmm_release_readers();
// drop every tensor read by a bank block when the block ends, including through an early continue
struct axera_mapped_drop_guard {
    std::vector<const struct ggml_tensor *> & read;
    const bool                               enabled;
    axera_mapped_drop_guard(std::vector<const struct ggml_tensor *> & r, bool e) : read(r), enabled(e) {}
    axera_mapped_drop_guard(const axera_mapped_drop_guard &) = delete;
    axera_mapped_drop_guard & operator=(const axera_mapped_drop_guard &) = delete;
    ~axera_mapped_drop_guard() {
        if (!enabled) {
            return;
        }
        for (const ggml_tensor * w : read) {
            axera_drop_mapped(w);
        }
        read.clear();
    }
};
// the largest sequence count of any llama.cpp context made in this process (0: none told the backend): a padded
// prefill chunk writes K / V into the cells after its batch's, which only one sequence leaves free
uint32_t axera_n_seq_max();
uint32_t axera_n_ctx_seq();
const int32_t * axera_ubatch_seq_ids(int T);

// The context length told by the most recently created llama.cpp context (0:
// no context told the backend).  The qwen4exp adapter uses this to allocate
// QSA state for the requested -c instead of the package maximum.
uint32_t axera_n_ctx();

// a CMM range: a ggml buffer's (the model's tensors), or the backend's own (axera_cmm)
// GGML_AXERA_MEM_TRACE=1: every CMM block allocated or freed, with the call stack (resolve with nm)
void axera_mem_trace(const char * ev, const char * tag, uint64_t phy, size_t size);

struct ggml_backend_axera_buffer_context {
    AX_U64 phy  = 0;
    void * vir  = nullptr;
    size_t size = 0;
    bool   nc   = false;  // non-cacheable: no cache maintenance (host writes only)
    bool   view = false;  // a range of another buffer (axera_cmm_view): not freed
    bool   host_alloc = false;  // host RAM fallback (AXCL multi-chip mode): freed via std::free
    // a range the NPU wrote and the host invalidated in the current graph (axera_graph_epoch): read back without cache
    // maintenance (the logits, 1 MB per token)
    mutable const void * clean_p     = nullptr;
    mutable size_t       clean_n     = 0;
    mutable uint64_t     clean_epoch = 0;

    ~ggml_backend_axera_buffer_context() {
        if (vir && !view) {
            if (host_alloc) {
                std::free(vir);
            } else {
                if (!nc && size) {  // no dirty line of ours may reach the memory after its next owner (the engine) writes it
                    flush(vir, size);
                    invalidate(vir, size);
                }
                axera_mem_trace("free", nc ? "nc" : "c", phy, size);
                AX_SYS_MemFree(phy, vir);
            }
        }
    }

    AX_U64 phy_of(const void * p) const { return phy + ((const char *) p - (const char *) vir); }

    void flush(void * p, size_t n) const {
        if (n && !nc && !host_alloc) {
            constexpr size_t CH = (size_t) 1 << 30;  // AX_SYS_MflushCache takes AX_U32 (< 4 GiB)
            char * cur = (char *) p;
            for (size_t rem = n; rem > 0;) {
                const size_t step = rem < CH ? rem : CH;
                AX_SYS_MflushCache(phy_of(cur), cur, (AX_U32) step);
                cur += step;
                rem -= step;
            }
        }
    }

    void invalidate(void * p, size_t n) const {
        if (n && !nc && !host_alloc) {
            constexpr size_t CH = (size_t) 1 << 30;  // AX_SYS_MinvalidateCache takes AX_U32 (< 4 GiB)
            char * cur = (char *) p;
            for (size_t rem = n; rem > 0;) {
                const size_t step = rem < CH ? rem : CH;
                AX_SYS_MinvalidateCache(phy_of(cur), cur, (AX_U32) step);
                cur += step;
                rem -= step;
            }
        }
    }

    void flush() const { flush(vir, size); }
    void invalidate() const { invalidate(vir, size); }
};

using axera_cmm = std::unique_ptr<ggml_backend_axera_buffer_context>;

axera_cmm axera_cmm_alloc(size_t size);     // cached, zeroed
axera_cmm axera_cmm_alloc_bank(size_t size);  // zeroed on the host pool, not flushed (the caller fills and flushes)
axera_cmm axera_cmm_alloc_raw(size_t size); // cached, no zero / cache flush (the caller zeroes it)
axera_cmm axera_cmm_try_alloc_raw(size_t size); // same as alloc_raw, returns nullptr on CMM OOM/fragmentation
axera_cmm axera_cmm_try_alloc_raw_aligned(size_t size, size_t align); // cached, raw, explicit physical alignment (e.g. 4096 for /dev/nvme_cmm)
axera_cmm axera_cmm_alloc_raw_aligned(size_t size, size_t align);     // aborts on OOM
axera_cmm axera_cmm_alloc_nc(size_t size);  // non-cacheable (host writes only)
// bytes off .. off + size of b as a buffer of its own (b outlives it)
axera_cmm axera_cmm_view(const ggml_backend_axera_buffer_context * b, size_t off, size_t size);
// a kernel IO entry over p (within ctx)
AX_ENGINE_IO_BUFFER_T axera_io(const ggml_backend_axera_buffer_context * ctx, void * p, uint64_t size);
inline AX_ENGINE_IO_BUFFER_T axera_io(const axera_cmm & c, size_t size) {
    return axera_io(c.get(), c->vir, size);
}
inline AX_ENGINE_IO_BUFFER_T axera_io(const axera_cmm & c) {
    return axera_io(c.get(), c->vir, c->size);
}

extern std::atomic<uint64_t> axera_graph_epoch;  // graphs computed so far

// the thermal guard (GGML_AXERA_TEMP_MAX, default 100 °C, 0 off): before a kernel runs, if an NPU sensor
// (/sys/class/thermal, type thermal_npu*) reads above it, wait until it is 5 °C below (a board without trip points resets
// itself at about 109 °C under a long prefill; decode never gets near it)
void axera_thermal_guard();

// the cells of llama.cpp's KV cache (its -c): noted by the buffer type as the cache tensors are sized, read by the
// adapters that keep the state in their own pools to size them (GGML_AXERA_KV_PAGES overrides)
void    axera_note_kv_cells(int64_t cells);
int64_t axera_kv_cells();

// GGML_AXERA_PROF=1: wall time per part, printed at exit
struct axera_prof {
    const bool on = [] {
        const char * e = std::getenv("GGML_AXERA_PROF");
        return e != nullptr && std::atoi(e) != 0;
    }();
    std::map<std::string, std::pair<double, int64_t>> t;   // ms, calls
    std::mutex                                        mu;  // timers on other threads

    ~axera_prof() {
        for (const auto & [k, v] : t) {
            fprintf(stderr, "axera prof: %-34s %10.1f ms %8lld calls %8.3f ms/call\n", k.c_str(), v.first,
                    (long long) v.second, v.first / (double) std::max<int64_t>(v.second, 1));
        }
    }
};
inline axera_prof g_axera_prof;

struct axera_timer {
    const char *                          what;
    std::chrono::steady_clock::time_point t0;

    explicit axera_timer(const char * w) : what(g_axera_prof.on ? w : nullptr) {
        if (what) {
            t0 = std::chrono::steady_clock::now();
        }
    }
    ~axera_timer() { stop(); }
    void stop() {
        if (what) {
            std::lock_guard<std::mutex> lock(g_axera_prof.mu);
            auto &                      e = g_axera_prof.t[what];
            e.first += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            e.second++;
            what = nullptr;
        }
    }
};

// persistent workers for the host loops: run(n, fn) calls fn(0 .. n - 1) on the workers and the caller, returning
// when all are done. A run() made from inside a job runs its items in line on that thread: a caller with many small
// loops (one per MoE expert) wraps them in one outer run() instead of paying a wake-up of every worker per loop.
class axera_pool {
  public:
    explicit axera_pool(int n) {
        for (int i = 0; i < n; ++i) {
            workers.emplace_back([this] { loop(); });
        }
    }

    ~axera_pool() {
        {
            std::lock_guard<std::mutex> l(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto & w : workers) {
            w.join();
        }
    }

    int threads() const { return (int) workers.size(); }

    void run(int64_t n, const std::function<void(int64_t)> & fn) {
        if (n <= 1 || workers.empty() || in_job) {
            for (int64_t i = 0; i < n; ++i) {
                fn(i);
            }
            return;
        }
        std::unique_lock<std::mutex> caller_lock(run_mu);
        {
            std::unique_lock<std::mutex> l(mu);
            idle.wait(l, [&] { return active == 0; });  // (a worker woken late for the last job, still in it)
            job      = &fn;
            total    = n;
            next     = 0;
            finished = 0;
            ++gen;
        }
        cv.notify_all();
        work();
        // the items done, not every worker awake: one waking late (the CPU idle between graphs) would add milliseconds
        std::unique_lock<std::mutex> l(mu);
        done.wait(l, [&] { return finished == total; });
    }

  private:
    void work() {
        int64_t k = 0;
        in_job    = true;
        for (int64_t i; (i = next.fetch_add(1)) < total;) {
            (*job)(i);
            ++k;
        }
        in_job = false;
        if (k > 0) {
            std::lock_guard<std::mutex> l(mu);
            finished += k;
            if (finished == total) {
                done.notify_one();
            }
        }
    }

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(mu);
                cv.wait(l, [&] { return stop || gen != seen; });
                if (stop) {
                    return;
                }
                seen = gen;
                ++active;
            }
            work();
            std::lock_guard<std::mutex> l(mu);
            if (--active == 0) {
                idle.notify_all();
            }
        }
    }

    static inline thread_local bool      in_job = false;  // this thread is running a job's items
    std::vector<std::thread>             workers;
    std::mutex                           run_mu;
    std::mutex                           mu;
    std::condition_variable              cv, done, idle;
    const std::function<void(int64_t)> * job = nullptr;
    std::atomic<int64_t>                 next{ 0 };
    int64_t                              total   = 0;
    int64_t                              finished = 0;  // items done of this job
    int                                  active   = 0;  // workers in a job
    uint64_t                             gen     = 0;
    bool                                 stop    = false;
};

axera_pool & axera_host_pool();
int axera_host_pool_threads();

// GGML_AXERA_BANK_SUM=1: print one checksum over these banks (in name order), to compare two builds or two thread
// counts of a load
void axera_bank_sum(const char * what, const std::map<std::string, axera_cmm> & banks);

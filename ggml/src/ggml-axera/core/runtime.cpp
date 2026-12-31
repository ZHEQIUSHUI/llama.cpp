// Axera NPU backend core: the NPU runtime, CMM buffers, the host worker pool

#include "runtime.h"
#include "ax_nvme_cmm.h"

#include "ggml-axera.h"
#include "ggml-backend.h"

#include <algorithm>
#include <functional>
#include <deque>
#include <condition_variable>
#include <set>
#include <thread>
#include <dirent.h>
#include <fcntl.h>

#include <fstream>
#include <iterator>

#include <sys/mman.h>
#include <unistd.h>

std::atomic<uint64_t> axera_graph_epoch{ 0 };

static std::atomic<int64_t> g_axera_kv_cells{ 0 };

void axera_note_kv_cells(int64_t cells) {
    int64_t cur = g_axera_kv_cells.load();
    while (cells > cur && !g_axera_kv_cells.compare_exchange_weak(cur, cells)) {
    }
}

int64_t axera_kv_cells() {
    return g_axera_kv_cells.load();
}

void axera_thermal_guard() {
    static const int limit = [] {
        const char * e = getenv("GGML_AXERA_TEMP_MAX");
        return e ? atoi(e) : 100;
    }();
    if (limit <= 0) {
        return;
    }
    static const std::vector<std::string> sensors = [] {
        std::vector<std::string> v;
        if (DIR * d = opendir("/sys/class/thermal")) {
            while (const dirent * e = readdir(d)) {
                const std::string p = std::string("/sys/class/thermal/") + e->d_name;
                std::ifstream     t(p + "/type");
                std::string       type;
                if (t && std::getline(t, type) && type.compare(0, 11, "thermal_npu") == 0) {
                    v.push_back(p + "/temp");
                }
            }
            closedir(d);
        }
        return v;
    }();
    if (sensors.empty()) {
        return;
    }
    static std::mutex                                      mu;
    static std::atomic<int64_t>                            last_ns{ 0 };
    static std::atomic<bool>                               hot{ false };
    const auto                                             read = [] {
        int m = 0;
        for (const auto & p : sensors) {
            std::ifstream f(p);
            int           t = 0;
            if (f >> t) {
                m = std::max(m, t / 1000);
            }
        }
        return m;
    };
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    // A prefill submits dozens of kernels per second.  The throttled sensor read
    // normally needs no mutex at all; keep the locked recheck for the rare tick
    // and for the hot-pause path.
    if (!hot.load(std::memory_order_relaxed) &&
        now_ns - last_ns.load(std::memory_order_relaxed) < 200000000LL) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (!hot.load(std::memory_order_relaxed) &&
        now_ns - last_ns.load(std::memory_order_relaxed) < 200000000LL) {
        return;
    }
    last_ns.store(now_ns, std::memory_order_relaxed);
    int t = read();
    if (t < limit) {
        return;
    }
    axera_timer tw("thermal pause");
    fprintf(stderr, "axera: NPU %d °C: pausing until %d °C (GGML_AXERA_TEMP_MAX=%d)\n", t, limit - 5, limit);
    hot.store(true, std::memory_order_relaxed);
    while (t > limit - 5) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        t = read();
    }
    hot.store(false, std::memory_order_relaxed);
    last_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count(), std::memory_order_relaxed);
}

// AX_SYS / AX_ENGINE are process-wide; initialized once, never torn down while tensors may still live in CMM
bool axera_runtime_init() {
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

// The selection is process-wide. Kernel handles are created after AX_ENGINE_Init; each one is checked against its
// compiled core count and then bound before its context is created.
static const axera::core_selection & axera_npu_cores() {
    static const axera::core_selection sel = [] {
        std::string error;
        auto        s = axera::parse_npu_cores(std::getenv("GGML_AXERA_NPU_CORES"), error);
        if (!error.empty()) {
            GGML_ABORT("axera: %s\n", error.c_str());
        }
        return s;
    }();
    return sel;
}

bool axera_npu_cores_enabled() {
    return axera_npu_cores().enabled;
}

void axera_npu_check_cores(const char * role, const char * file) {
    const auto & sel = axera_npu_cores();
    if (!sel.enabled) {
        return;
    }
    const int compiled = axera::kernel_compiled_cores(file);
    if (compiled < 0) {
        GGML_LOG_INFO("axera: GGML_AXERA_NPU_CORES: cannot infer the core count of %s (%s); applying the selection\n",
                      role, file);
        return;
    }
    if (compiled != (int) sel.cores.size()) {
        std::string list;
        for (size_t i = 0; i < sel.cores.size(); ++i) {
            list += (i ? "," : "") + std::to_string(sel.cores[i]);
        }
        GGML_ABORT("axera: GGML_AXERA_NPU_CORES=%s selects %zu core(s), but kernel %s (%s) was compiled for %d core(s)\n",
                   list.c_str(), sel.cores.size(), role, file, compiled);
    }
}

void axera_npu_set_affinity(AX_ENGINE_HANDLE handle, const char * role, const char * file) {
    const auto & sel = axera_npu_cores();
    if (!sel.enabled) {
        return;
    }
    axera_npu_check_cores(role, file);
    const int compiled = axera::kernel_compiled_cores(file);
    std::string error;
    const uint32_t mask = axera::kernel_affinity_mask(sel, compiled, error);
    if (!error.empty()) {
        GGML_ABORT("axera: GGML_AXERA_NPU_CORES: %s (kernel %s, %s)\n", error.c_str(), role, file);
    }
    int ret = AX_ENGINE_SetAffinity(handle, mask);
    if (ret != 0) {
        GGML_ABORT("axera: AX_ENGINE_SetAffinity(0x%x) failed for kernel %s (%s): 0x%x\n", mask, role, file, ret);
    }
    AX_ENGINE_NPU_SET_T got = 0;
    ret = AX_ENGINE_GetAffinity(handle, &got);
    if (ret != 0 || got != mask) {
        GGML_ABORT("axera: AX_ENGINE_GetAffinity readback for kernel %s (%s) is 0x%x, expected 0x%x (ret 0x%x)\n", role,
                   file, got, mask, ret);
    }
    GGML_LOG_INFO("axera: kernel %s (%s) affinity 0x%x\n", role, file, got);
}

bool axera_keep_pages() {
    static const bool keep = [] {
        const char * e = std::getenv("GGML_AXERA_KEEP_PAGES");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return keep;
}

// the GGUF file mappings (/proc/self/maps): a tensor's address -> its file and file offset. The mappings outlive the
// model's tensors, and their fds are kept open for the process's fadvise calls
struct axera_file_mapping {
    uintptr_t   start;
    uintptr_t   end;
    off_t       off;
    std::string path;
};

static std::mutex                      g_file_mappings_mu;
static std::vector<axera_file_mapping> g_file_mappings;
static bool                            g_file_mappings_loaded = false;
static std::map<std::string, int>      g_file_fds;

struct axera_file_range {
    int   fd;
    off_t off;
    off_t end;
};

// fadvise is synchronous, and calling it per tensor during the load evicts pages that another bank reads again (the 27B
// load made ~2x the file's bytes and spent ~10 s in fadvise). A converted tensor queues its range instead; the model's
// init flushes the queue once, after every bank has read the file, coalescing the ranges into a few fadvise calls.
static std::mutex                      g_file_pages_mu;
static std::vector<axera_file_range>   g_file_pages_pending;

static void axera_read_file_mappings() {
    g_file_mappings.clear();
    FILE * f = std::fopen("/proc/self/maps", "r");
    if (!f) {
        return;
    }
    char line[4096];
    while (std::fgets(line, sizeof(line), f)) {
        unsigned long lo = 0, hi = 0, off = 0, inode = 0;
        char          perms[5] = {}, dev[16] = {};
        int           used = 0;
        if (std::sscanf(line, "%lx-%lx %4s %lx %15s %lu %n", &lo, &hi, perms, &off, dev, &inode, &used) != 6 ||
            used <= 0 || perms[0] != 'r') {
            continue;
        }
        std::string path(line + used);
        while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) {
            path.pop_back();
        }
        if (path.empty() || path[0] == '[') {
            continue;
        }
        g_file_mappings.push_back({ (uintptr_t) lo, (uintptr_t) hi, (off_t) off, path });
    }
    std::fclose(f);
    std::sort(g_file_mappings.begin(), g_file_mappings.end(),
              [](const axera_file_mapping & a, const axera_file_mapping & b) { return a.start < b.start; });
    g_file_mappings_loaded = true;
}

static const axera_file_mapping * axera_find_file_mapping(uintptr_t p) {
    if (!g_file_mappings_loaded) {
        axera_read_file_mappings();
    }
    auto it = std::upper_bound(g_file_mappings.begin(), g_file_mappings.end(), p,
                               [](uintptr_t x, const axera_file_mapping & m) { return x < m.start; });
    auto found = [&](auto i) { return i != g_file_mappings.begin() && p < std::prev(i)->end ? &*std::prev(i) : nullptr; };
    if (const axera_file_mapping * m = found(it)) {
        return m;
    }
    // a file mapped since the last scan (the model and the mmproj are mapped at different times)
    axera_read_file_mappings();
    it = std::upper_bound(g_file_mappings.begin(), g_file_mappings.end(), p,
                          [](uintptr_t x, const axera_file_mapping & m) { return x < m.start; });
    return found(it);
}

static int axera_file_fd(const std::string & path) {
    auto it = g_file_fds.find(path);
    if (it != g_file_fds.end()) {
        return it->second;
    }
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    g_file_fds.emplace(path, fd);
    return fd;
}

// A mapped tensor read through its mapping arrives a page fault at a time: 128 KiB of kernel read-ahead per fault on
// the plain ranges, a single page on the ranges llama.cpp maps for random access (the token embedding), each fault
// waiting for its read. page_in reads the tensor's file range with plain reads on the host pool first, whose only
// purpose is to fill the page cache at the disk's rate; the conversion's faults then find their pages there. Once per
// tensor until the load's pages are released (axera_flush_file_pages). AXERA_PAGE_IN=0 turns it off.
static std::set<std::pair<int, off_t>> g_paged_in;

bool axera_tensor_file_loc(const ggml_tensor * t, std::string & path, uint64_t & file_off, size_t & nbytes) {
    path.clear();
    file_off = 0;
    nbytes   = 0;
    if (!t || !t->data) {
        return false;
    }
    const ggml_tensor * s = t->view_src ? t->view_src : t;
    const size_t        n = ggml_nbytes(t);
    if (n == 0 || !s->buffer ||
        strcmp(ggml_backend_buffer_name(s->buffer), GGML_AXERA_NAME "_Mapped") != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_file_mappings_mu);
    const uintptr_t             a = (uintptr_t) t->data;
    const axera_file_mapping *  m = axera_find_file_mapping(a);
    if (!m || a >= m->end) {
        return false;
    }
    path     = m->path;
    file_off = (uint64_t) (m->off + (off_t) (a - m->start));
    nbytes   = n;
    return true;
}

namespace {
struct axera_nvme_cmm_cache {
    std::mutex mu;
    std::map<std::string, std::unique_ptr<axera::nvme_cmm::FileReader>> readers;
    axera::nvme_cmm::ReadStats stats;
    bool probe_logged = false;
};

axera_nvme_cmm_cache & nvme_cmm_cache() {
    static axera_nvme_cmm_cache c;
    return c;
}
}  // namespace

bool axera_nvme_cmm_load_file_range(const std::string & path, uint64_t file_off,
                                    ggml_backend_axera_buffer_context * dst_cmm, void * dst_vir, size_t bytes) {
    const auto mode = axera::nvme_cmm::env_mode();
    if (mode == axera::nvme_cmm::Mode::OFF) {
        return false;
    }
    // Skip tiny tensors (< 64 KiB, e.g. 20 KiB norm weights where memcpy is < 2 us) and pre-check 512 B NVMe
    // sector alignment at the 4 KiB-aligned DMA start before opening /dev/nvme_cmm or counting a fallback.
    if (path.empty() || !dst_cmm || !dst_vir || dst_cmm->host_alloc || bytes < (size_t) (64u << 10)) {
        return false;
    }
    const uint64_t dst_phy = (uint64_t) dst_cmm->phy_of(dst_vir);
    const uint64_t head    = (axera::nvme_cmm::kPageBytes - (dst_phy & (axera::nvme_cmm::kPageBytes - 1ULL))) &
                             (axera::nvme_cmm::kPageBytes - 1ULL);
    if (head >= (uint64_t) bytes || (((file_off + head) & 511ULL) != 0ULL)) {
        return false;
    }
    auto & cache = nvme_cmm_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    auto it = cache.readers.find(path);
    if (it == cache.readers.end()) {
        auto rdr = std::make_unique<axera::nvme_cmm::FileReader>();
        std::string reason;
        if (rdr->open(path, &reason)) {
            if (!cache.probe_logged) {
                GGML_LOG_INFO("axera: /dev/nvme_cmm direct-to-CMM enabled (bdev=%s, extents=%zu, mode=%s)\n",
                              rdr->bdev_path().c_str(), rdr->extent_count(), axera::nvme_cmm::mode_str(mode));
                cache.probe_logged = true;
            }
            it = cache.readers.emplace(path, std::move(rdr)).first;
        } else {
            if (!cache.probe_logged) {
                if (mode == axera::nvme_cmm::Mode::ON) {
                    GGML_LOG_WARN("axera: GGML_AXERA_NVME_CMM=1 unavailable (%s); falling back to pread/memcpy\n",
                                  reason.c_str());
                } else {
                    GGML_LOG_INFO("axera: /dev/nvme_cmm inactive (%s); using pread/memcpy\n", reason.c_str());
                }
                cache.probe_logged = true;
            }
            ++cache.stats.fallback_count;
            it = cache.readers.emplace(path, nullptr).first;
        }
    }
    axera::nvme_cmm::FileReader * rdr = it->second.get();
    if (!rdr || !rdr->ready()) {
        return false;
    }
    return rdr->read_range(
        file_off, dst_phy, dst_vir, bytes,
        /*use_poll=*/false, /*max_inflight=*/64u,
        axera::nvme_cmm::kDefaultDmaChunkBytes,
        [dst_cmm](void * p, size_t n) { dst_cmm->invalidate(p, n); },
        [dst_cmm](void * p, size_t n) { dst_cmm->flush(p, n); },
        &cache.stats);
}

bool axera_nvme_cmm_load_tensor(const ggml_tensor * t,
                                ggml_backend_axera_buffer_context * dst_cmm, void * dst_vir, size_t bytes) {
    if (axera::nvme_cmm::env_mode() == axera::nvme_cmm::Mode::OFF) {
        return false;
    }
    std::string path;
    uint64_t    file_off = 0;
    size_t      tnbytes  = 0;
    if (!axera_tensor_file_loc(t, path, file_off, tnbytes) || bytes > tnbytes) {
        return false;
    }
    return axera_nvme_cmm_load_file_range(path, file_off, dst_cmm, dst_vir, bytes);
}

void axera_nvme_cmm_release_readers() {
    auto & cache = nvme_cmm_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.readers.empty()) {
        return;
    }
    if (cache.stats.dma_bytes > 0) {
        GGML_LOG_INFO("axera: /dev/nvme_cmm direct-to-CMM summary: nvme_cmm_gb=%.3f gb_per_s=%.2f fallback_count=%llu\n",
                      cache.stats.dma_gb(), cache.stats.gb_per_s(),
                      (unsigned long long) cache.stats.fallback_count);
    }
    cache.readers.clear();
}

void axera_page_in(const ggml_tensor * t) {
    static const bool off = [] {
        const char * e = std::getenv("AXERA_PAGE_IN");
        return e != nullptr && std::atoi(e) == 0;
    }();
    if (off || !t || !t->data) {
        return;
    }
    const ggml_tensor * s = t->view_src ? t->view_src : t;
    const size_t        n = ggml_nbytes(t);
    if (n < ((size_t) 1 << 20) || !s->buffer ||
        strcmp(ggml_backend_buffer_name(s->buffer), GGML_AXERA_NAME "_Mapped") != 0) {
        return;
    }
    int   fd   = -1;
    off_t off0 = 0;
    {
        std::lock_guard<std::mutex> lock(g_file_mappings_mu);
        const uintptr_t            a = (uintptr_t) t->data;
        const axera_file_mapping * m = axera_find_file_mapping(a);
        if (!m || a >= m->end) {
            return;
        }
        off0 = m->off + (off_t) (a - m->start);
        fd   = axera_file_fd(m->path);
        if (fd < 0 || !g_paged_in.insert({ fd, off0 }).second) {
            return;
        }
    }
    axera_timer   tp("page in");
    const off_t   blk = (off_t) 4 << 20;
    const int64_t nb  = (int64_t) (((off_t) n + blk - 1) / blk);
    axera_host_pool().run(nb, [&](int64_t i) {
        thread_local std::vector<char> buf;
        buf.resize((size_t) blk);
        const off_t  o   = off0 + i * blk;
        const size_t len = (size_t) std::min<off_t>(blk, off0 + (off_t) n - o);
        for (size_t got = 0; got < len;) {
            const ssize_t r = pread(fd, buf.data(), len - got, o + (off_t) got);
            if (r <= 0) {
                break;
            }
            got += (size_t) r;
        }
    });
}

// Releasing a converted tensor's pages (madvise on the mapping, fadvise on the file) is work nobody waits for, and
// on the loading thread it was a fifth of the 27B's bank building. One background thread runs these in order, so a
// file range's fadvise still comes after the madvise of every mapping range queued before it.
namespace {
struct axera_bg_queue {
    std::mutex                        mu;
    std::condition_variable           cv;
    std::deque<std::function<void()>> q;
    axera_bg_queue() {
        std::thread([this] {
            for (;;) {
                std::function<void()> f;
                {
                    std::unique_lock<std::mutex> l(mu);
                    cv.wait(l, [&] { return !q.empty(); });
                    f = std::move(q.front());
                    q.pop_front();
                }
                f();
            }
        }).detach();
    }
    void push(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> l(mu);
            q.push_back(std::move(f));
        }
        cv.notify_one();
    }
};
axera_bg_queue & axera_bg() {
    static axera_bg_queue * q = new axera_bg_queue();  // never destroyed: its thread may be mid-call at exit
    return *q;
}
}  // namespace

void axera_drop_file_pages(const ggml_tensor * t) {
    if (axera_keep_pages() || !t || !t->data || ggml_nbytes(t) == 0) {
        return;
    }
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t        lo = (uintptr_t) t->data;
    {
        std::lock_guard<std::mutex> lock(g_file_mappings_mu);
        const axera_file_mapping * m = axera_find_file_mapping(lo);
        if (!m || lo >= m->end) {
            return;
        }
        off_t off = m->off + (off_t) (lo - m->start);
        off_t end = off + (off_t) ggml_nbytes(t);
        off      &= ~(off_t) (pg - 1);
        end       = (end + (off_t) pg - 1) & ~(off_t) (pg - 1);
        const int fd = axera_file_fd(m->path);
        if (end <= off || fd < 0) {
            return;
        }
        std::lock_guard<std::mutex> pages_lock(g_file_pages_mu);
        g_file_pages_pending.push_back({ fd, off, end });
    }
}

void axera_drop_file_range(const ggml_tensor * t, size_t off, size_t bytes) {
    if (!t || !t->data || bytes == 0 || off > ggml_nbytes(t) || bytes > ggml_nbytes(t) - off) {
        return;
    }
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t        lo = (uintptr_t) t->data;
    off_t                  file_off = 0;
    int                    fd       = -1;
    {
        std::lock_guard<std::mutex> lock(g_file_mappings_mu);
        const axera_file_mapping * m = axera_find_file_mapping(lo);
        if (!m || lo >= m->end) {
            return;
        }
        file_off = m->off + (off_t) (lo - m->start) + (off_t) off;
        fd       = axera_file_fd(m->path);
    }
    if (fd < 0) {
        return;
    }
    off_t end = file_off + (off_t) bytes;
    file_off &= ~(off_t) (pg - 1);
    end       = (end + (off_t) pg - 1) & ~(off_t) (pg - 1);
    axera_bg().push([fd, file_off, end] {
        posix_fadvise(fd, file_off, end - file_off, POSIX_FADV_DONTNEED);
    });
}

void axera_flush_file_pages() {
    axera_nvme_cmm_release_readers();
    std::vector<axera_file_range> ranges;
    {
        std::lock_guard<std::mutex> lock(g_file_pages_mu);
        ranges.swap(g_file_pages_pending);
    }
    if (!ranges.empty()) {
        std::lock_guard<std::mutex> lock(g_file_mappings_mu);
        g_paged_in.clear();
    }
    if (ranges.empty()) {
        return;
    }
    static const bool flush_dbg = getenv("GGML_AXERA_FLUSH_DEBUG") != nullptr;
    size_t flush_bytes = 0;
    for (const auto & r : ranges) {
        flush_bytes += (size_t) (r.end - r.off);
    }
    if (flush_dbg) {
        fprintf(stderr, "file pages flush: %zu ranges, %.3f MB\n", ranges.size(), (double) flush_bytes / 1e6);
    }
    // fadvise is synchronous (seconds for a 20 GB file) and nothing waits for its result: the background thread, so
    // the first request does not pay for it
    axera_bg().push([ranges = std::move(ranges)]() mutable {
        std::sort(ranges.begin(), ranges.end(), [](const axera_file_range & a, const axera_file_range & b) {
            return a.fd != b.fd ? a.fd < b.fd : a.off < b.off;
        });
        size_t i = 0;
        while (i < ranges.size()) {
            const int fd  = ranges[i].fd;
            off_t     off = ranges[i].off;
            off_t     end = ranges[i].end;
            while (++i < ranges.size() && ranges[i].fd == fd && ranges[i].off <= end) {
                end = std::max(end, ranges[i].end);
            }
            posix_fadvise(fd, off, end - off, POSIX_FADV_DONTNEED);
        }
    });
}

void axera_drop_mapped(const ggml_tensor * t, bool force) {
    const ggml_tensor * s = t->view_src ? t->view_src : t;
    const bool token_table = strncmp(s->name, "token_embd", 10) == 0 ||  // (rows read on the CPU per token / frame)
                             strcmp(s->name, "a.gen.code.embd.weight") == 0 ||
                             strcmp(s->name, "a.gen.code.out_embd.weight") == 0;
    if (!s->buffer || strcmp(ggml_backend_buffer_name(s->buffer), GGML_AXERA_NAME "_Mapped") != 0 ||
        (token_table && (!force || axera_keep_pages()))) {
        return;
    }
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t        a  = ((uintptr_t) t->data + pg - 1) & ~(pg - 1);  // whole pages within the tensor
    const uintptr_t        b  = ((uintptr_t) t->data + ggml_nbytes(t)) & ~(pg - 1);
    if (b > a) {
        axera_bg().push([a, b] { madvise((void *) a, b - a, MADV_DONTNEED); });
    }
    axera_drop_file_pages(t);
}

void axera_keep_mapped(const ggml_tensor * t) {
    const ggml_tensor * s = t->view_src ? t->view_src : t;
    if (!s->buffer || strcmp(ggml_backend_buffer_name(s->buffer), GGML_AXERA_NAME "_Mapped") != 0 || !t->data) {
        return;
    }
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t        a  = (uintptr_t) t->data & ~(pg - 1);
    const uintptr_t        b  = ((uintptr_t) t->data + ggml_nbytes(t) + pg - 1) & ~(pg - 1);
    madvise((void *) a, b - a, MADV_WILLNEED);
}

// CMM total / free from /proc/ax_proc/mem_cmm_info.
// AX_SYS_MemAlloc / MemAllocCached allocate from the NAME="anonymous" partition;
// dedicated partitions such as NAME="adaptive" (1 GiB on AX8860P) are unusable
// by ordinary allocations and must not inflate reported free/total CMM.
void axera_cmm_memory(size_t * free, size_t * total) {
    *free  = 0;
    *total = 0;
    std::ifstream f("/proc/ax_proc/mem_cmm_info");
    std::string   line;
    size_t all_total  = 0, all_free  = 0;
    size_t anon_total = 0, anon_free = 0;
    bool   in_anon    = false;
    while (std::getline(f, line)) {
        size_t p = line.find("PARTITION:");
        if (p != std::string::npos) {
            in_anon = line.find("NAME=\"anonymous\"", p) != std::string::npos;
            const size_t s = line.find("Size=", p);
            if (s != std::string::npos) {
                const size_t bytes = (size_t) std::strtoull(line.c_str() + s + 5, nullptr, 10) * 1024ULL;
                all_total += bytes;
                all_free  += bytes;
                if (in_anon) {
                    anon_total += bytes;
                    anon_free  += bytes;
                }
            }
            continue;
        }
        p = line.find("nbytes(");
        if (p != std::string::npos) {
            const size_t c = line.find("Cur=", p);
            if (c != std::string::npos) {
                const size_t cur = (size_t) std::strtoull(line.c_str() + c + 4, nullptr, 10);
                all_free -= std::min(all_free, cur);
                if (in_anon) {
                    anon_free -= std::min(anon_free, cur);
                }
            }
        }
    }
    if (anon_total > 0) {
        *total = anon_total;
        *free  = anon_free;
    } else {
        *total = all_total;
        *free  = all_free;
    }
}

#include <execinfo.h>
void axera_mem_trace(const char * ev, const char * tag, uint64_t phy, size_t size) {
    static const bool on = getenv("GGML_AXERA_MEM_TRACE") != nullptr;
    if (!on) {
        return;
    }
    void *      bt[14];
    const int   n = backtrace(bt, 14);
    std::string s;
    char        b[32];
    for (int i = 1; i < n; ++i) {
        snprintf(b, sizeof(b), " %p", bt[i]);
        s += b;
    }
    fprintf(stderr, "[axera-mem] %s %s phy=0x%llx size=%zu ref=%p bt=%s\n", ev, tag, (unsigned long long) phy, size,
            (void *) &axera_mem_trace, s.c_str());
}

// SDK V0.9.0's AX_SYS_MemAlloc / MemAllocCached take a 64-bit size, but the
// shipped BSP header still declares AX_U32: a bank above 4 GiB is truncated to
// its low 32 bits (20.13 GB became 2.95 GB) and the map ends before the buffer.
// Call the 64-bit ABI when the request needs it; the old 32-bit entry points
// read the low half of the same register, so smaller requests stay as they are.
namespace {
using ax_sys_alloc64_fn = AX_S32 (*)(AX_U64 *, AX_VOID **, AX_U64, AX_U32, const AX_S8 *);

AX_S32 axera_sys_alloc(AX_U64 * phy, AX_VOID ** vir, size_t size, AX_U32 align, const AX_S8 * token, bool cached) {
    if (size > UINT32_MAX) {
        auto fn = reinterpret_cast<ax_sys_alloc64_fn>(reinterpret_cast<void *>(cached ? AX_SYS_MemAllocCached : AX_SYS_MemAlloc));
        return fn(phy, vir, (AX_U64) size, align, token);
    }
    return cached ? AX_SYS_MemAllocCached(phy, vir, (AX_U32) size, align, token)
                  : AX_SYS_MemAlloc(phy, vir, (AX_U32) size, align, token);
}
}  // namespace

axera_cmm axera_cmm_alloc(size_t size) {
    auto b  = std::make_unique<ggml_backend_axera_buffer_context>();
    b->size = GGML_PAD(std::max<size_t>(size, 1), AXERA_ALIGNMENT);
    if (axera_sys_alloc(&b->phy, &b->vir, b->size, AXERA_ALIGNMENT, (const AX_S8 *) "ggml-axera", true) != 0) {
        GGML_ABORT("%s: failed to allocate %zu bytes of CMM\n", __func__, size);
    }
    memset(b->vir, 0, b->size);
    b->flush(b->vir, b->size);
    axera_mem_trace("alloc", "alloc", b->phy, b->size);
    return b;
}

axera_cmm axera_cmm_alloc_raw(size_t size) {
    auto b  = std::make_unique<ggml_backend_axera_buffer_context>();
    b->size = GGML_PAD(std::max<size_t>(size, 1), AXERA_ALIGNMENT);
    if (axera_sys_alloc(&b->phy, &b->vir, b->size, AXERA_ALIGNMENT, (const AX_S8 *) "ggml-axera", true) != 0) {
        GGML_ABORT("%s: failed to allocate %zu bytes of CMM\n", __func__, size);
    }
    axera_mem_trace("alloc", "raw", b->phy, b->size);
    return b;
}

axera_cmm axera_cmm_try_alloc_raw_aligned(size_t size, size_t align) {
    const size_t eff_align = std::max<size_t>(align, AXERA_ALIGNMENT);
    auto b  = std::make_unique<ggml_backend_axera_buffer_context>();
    b->size = GGML_PAD(std::max<size_t>(size, 1), eff_align);
    if (axera_sys_alloc(&b->phy, &b->vir, b->size, (AX_U32) eff_align, (const AX_S8 *) "ggml-axera", true) != 0) {
        return nullptr;
    }
    axera_mem_trace("alloc", "raw", b->phy, b->size);
    return b;
}

axera_cmm axera_cmm_alloc_raw_aligned(size_t size, size_t align) {
    auto b = axera_cmm_try_alloc_raw_aligned(size, align);
    if (!b) {
        GGML_ABORT("%s: failed to allocate %zu bytes (align %zu) of CMM\n", __func__, size, align);
    }
    return b;
}

axera_cmm axera_cmm_try_alloc_raw(size_t size) {
    return axera_cmm_try_alloc_raw_aligned(size, AXERA_ALIGNMENT);
}

// a weight bank: zeroed on the host pool and not flushed, for a caller that fills it and flushes it once. (alloc's
// memset and cache flush of a 1 GiB bank are a second each on one thread, and the load makes a hundred banks.)
axera_cmm axera_cmm_alloc_bank(size_t size) {
    axera_cmm     b   = axera_cmm_alloc_raw(size);
    const size_t  blk = (size_t) 8 << 20;
    const int64_t nb  = (int64_t) ((b->size + blk - 1) / blk);
    axera_host_pool().run(nb, [&](int64_t i) {
        const size_t o = (size_t) i * blk;
        memset((char *) b->vir + o, 0, std::min(blk, b->size - o));
    });
    return b;
}

axera_cmm axera_cmm_alloc_nc(size_t size) {
    auto b  = std::make_unique<ggml_backend_axera_buffer_context>();
    b->size = GGML_PAD(std::max<size_t>(size, 1), AXERA_ALIGNMENT);
    b->nc   = true;
    if (axera_sys_alloc(&b->phy, &b->vir, b->size, AXERA_ALIGNMENT, (const AX_S8 *) "ggml-axera-nc", false) != 0) {
        GGML_ABORT("%s: failed to allocate %zu bytes of CMM\n", __func__, size);
    }
    axera_mem_trace("alloc", "nc", b->phy, b->size);
    return b;
}

axera_cmm axera_cmm_view(const ggml_backend_axera_buffer_context * b, size_t off, size_t size) {
    GGML_ASSERT(off + size <= b->size);
    auto v  = std::make_unique<ggml_backend_axera_buffer_context>();
    v->phy  = b->phy + off;
    v->vir  = (char *) b->vir + off;
    v->size = size;
    v->nc   = b->nc;
    v->view = true;
    return v;
}

AX_ENGINE_IO_BUFFER_T axera_io(const ggml_backend_axera_buffer_context * ctx, void * p, uint64_t size) {
    AX_ENGINE_IO_BUFFER_T b;
    memset(&b, 0, sizeof(b));
    b.phyAddr  = ctx->phy_of(p);
    b.pVirAddr = p;
    // SDK V0.9.0 widened nSize to 64 bits.  The shipped BSP header still says
    // AX_U32, but the old struct has exactly 4 bytes of padding after it, so the
    // 8-byte store lands in the same place without moving pStride (offset 24).
    // The engine compares this 64-bit value with the model's IO size: the 32-bit
    // store truncated a 20.13 GiB bank to 2.95 GiB and RunSync returned 0x80060084.
    static_assert(offsetof(AX_ENGINE_IO_BUFFER_T, nSize) == 16, "AX_ENGINE_IO_BUFFER_T layout changed");
    memcpy(&b.nSize, &size, sizeof(size));
    return b;
}

void axera_bank_sum(const char * what, const std::map<std::string, axera_cmm> & banks) {
    if (!std::getenv("GGML_AXERA_BANK_SUM")) {
        return;
    }
    std::vector<const axera_cmm *> bv;
    for (auto & [n, c] : banks) {
        bv.push_back(&c);
    }
    std::vector<uint64_t> sum(bv.size());
    axera_host_pool().run((int64_t) bv.size(), [&](int64_t i) {
        const uint64_t * w = (const uint64_t *) (*bv[i])->vir;
        uint64_t         h = 1469598103934665603ull;
        for (size_t k = 0; k < (*bv[i])->size / 8; ++k) {
            h = (h ^ w[k]) * 1099511628211ull + (h >> 29);
        }
        sum[i] = h;
    });
    uint64_t all = 0;
    for (uint64_t h : sum) {
        all = all * 1099511628211ull + h;
    }
    fprintf(stderr, "axera bank sum: %s: %zu banks %016llx\n", what, bv.size(), (unsigned long long) all);
}

axera_pool & axera_host_pool() {
    // Never destroyed, like the page-release queue above: exit() can start
    // while a worker is between jobs, and joining the workers during static
    // destruction is pointless for a process that is already leaving.  A
    // Q8_0 lm_head never reproduced the teardown crash; the NVFP4 lm_head
    // copy path does, so the pool outlives every model and the OS reclaims it.
    static axera_pool * pool = new axera_pool([] {
        const char * e = std::getenv("AXERA_HOST_POOL_THREADS");
        const int    n = e ? std::atoi(e) : 0;
        return n > 0 ? n : std::min(15, std::max(1, (int) std::thread::hardware_concurrency() - 1));
    }());
    return *pool;
}

int axera_host_pool_threads() {
    return axera_host_pool().threads();
}

// Standalone OS RAM PLE hot-row cache and NP=16 pool/tiering helpers for Qwen4-35B-A3B.
//
// Zero Axera SDK dependency so every function & concurrency path is directly unit-tested
// on x86_64 and aarch64:
//   - axera::qwen4exp_ple_ram::HotRowCache: 2-way set-associative lock-free seqlock OS RAM
//     cache mapping PLE n-gram table row_idx -> raw Q8_0 row bytes (136 B for Qwen4 Q8_0[128]),
//     backed by pread() + POSIX_FADV_RANDOM on miss. Activated ONLY when PLE_CMM is not resident.
//   - axera::qwen4exp_np16: pure slot/delta pool index & adaptive 3-tier (16x4<->16x8<->batch16)
//     helpers shared with host unit tests.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace axera {
namespace qwen4exp_ple_ram {

inline constexpr size_t kMaxRowBytes      = 176u;  // Qwen4 Q8_0[128]=136 B, Q38FN Q8_0[160]=170 B
inline constexpr int    kAutoDefaultMib   = 256;   // Safe cap for 5.8 GiB OS RAM boards
inline constexpr size_t kMinSets          = 64u;   // 64 sets x 2 ways x 192 B = 24 KiB minimum

struct alignas(64) Slot {
    std::atomic<uint32_t> seq{ 0u };   // even = stable, odd = writer active (seqlock)
    uint32_t              _pad = 0u;
    uint64_t              tag  = 0u;   // row_idx + 1 (0 = empty)
    uint8_t               raw[kMaxRowBytes]{};
};
static_assert(sizeof(Slot) == 192, "qwen4exp_ple_ram::Slot must be 192 bytes (3 x 64B cache lines)");

struct alignas(64) Set {
    Slot way[2];
};
static_assert(sizeof(Set) == 384, "qwen4exp_ple_ram::Set must be 384 bytes (6 x 64B cache lines)");

inline int read_meminfo_avail_mib() noexcept {
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (!f) {
        return -1;
    }
    char line[256];
    int avail_mib = -1;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long kb = 0;
            if (std::sscanf(line + 13, "%llu", &kb) == 1) {
                avail_mib = (int) (kb / 1024ULL);
            }
            break;
        }
    }
    std::fclose(f);
    return avail_mib;
}

// Compute auto OS RAM cache budget (MiB) safely for 5.8 GiB OS RAM boards.
//   avail < 0 (unreadable): default 256 MiB
//   avail >= 1536 MiB:      256 MiB
//   avail >= 1024 MiB:      128 MiB
//   avail <  1024 MiB:        0 MiB (avoid OS OOM pressure)
inline int compute_auto_ram_mib(int avail_mib) noexcept {
    if (avail_mib < 0) {
        return kAutoDefaultMib;
    }
    if (avail_mib >= 1536) {
        return kAutoDefaultMib;
    }
    if (avail_mib >= 1024) {
        return 128;
    }
    return 0;
}

// Parse GGML_AXERA_Q4E_PLE_RAM_MB=auto|0|N -> requested MiB budget (0 = disabled).
inline int parse_budget_mib(const char * env_val, int avail_mib) noexcept {
    if (!env_val || !env_val[0] || std::strcmp(env_val, "auto") == 0 || std::strcmp(env_val, "AUTO") == 0) {
        return compute_auto_ram_mib(avail_mib);
    }
    if (std::strcmp(env_val, "0") == 0 || std::strcmp(env_val, "off") == 0 || std::strcmp(env_val, "false") == 0) {
        return 0;
    }
    const int n = std::atoi(env_val);
    return n > 0 ? n : 0;
}

// Largest power-of-2 number of 2-way sets fitting within budget_mib MiB (0 if disabled / too small).
inline size_t compute_num_sets(int budget_mib) noexcept {
    if (budget_mib <= 0) {
        return 0u;
    }
    const uint64_t budget_bytes = (uint64_t) budget_mib * 1024ULL * 1024ULL;
    const uint64_t max_sets     = budget_bytes / sizeof(Set);
    if (max_sets < kMinSets) {
        return 0u;
    }
    size_t n = kMinSets;
    while ((n << 1) <= max_sets && (n << 1) > n) {
        n <<= 1;
    }
    return n;
}

inline size_t hash_set_index(uint64_t row_idx, size_t set_mask) noexcept {
    uint64_t h = row_idx * 0x9E3779B97F4A7C15ULL;
    h ^= (h >> 30);
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= (h >> 27);
    return (size_t) h & set_mask;
}

class HotRowCache {
  public:
    HotRowCache() = default;
    ~HotRowCache() { close(); }

    HotRowCache(const HotRowCache &) = delete;
    HotRowCache & operator=(const HotRowCache &) = delete;

    // Initialize the OS RAM hot-row cache.
    // Returns true if the cache is active, false if disabled (budget_mib <= 0) or unavailable.
    // If file_path is non-empty, opens an independent O_RDONLY fd with POSIX_FADV_RANDOM for pread();
    // otherwise falls back to memcpy from fallback_base on miss (if non-null).
    bool init(const std::string & file_path,
              uint64_t            file_off,
              uint64_t            total_rows,
              size_t              row_bytes,
              int                 budget_mib,
              const uint8_t *     fallback_base = nullptr) noexcept {
        close();
        if (budget_mib <= 0 || row_bytes == 0 || row_bytes > kMaxRowBytes || total_rows == 0) {
            return false;
        }
        const size_t n_sets = compute_num_sets(budget_mib);
        if (n_sets == 0) {
            return false;
        }

        int fd = -1;
        if (!file_path.empty()) {
            fd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
#if defined(__linux__)
                const uint64_t span = total_rows * (uint64_t) row_bytes;
                (void) ::posix_fadvise(fd, (off_t) file_off, (off_t) span, POSIX_FADV_RANDOM);
#endif
            }
        }
        if (fd < 0 && fallback_base == nullptr) {
            return false;
        }

        const size_t bytes = n_sets * sizeof(Set);
        void * mem = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mem == MAP_FAILED || mem == nullptr) {
            if (fd >= 0) {
                ::close(fd);
            }
            return false;
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (bytes >= (2u << 20)) {
            (void) ::madvise(mem, bytes, MADV_HUGEPAGE);
        }
#endif
        sets_          = static_cast<Set *>(mem);
        n_sets_        = n_sets;
        set_mask_      = n_sets - 1u;
        alloc_bytes_   = bytes;
        budget_mib_    = budget_mib;
        fd_            = fd;
        file_off_      = file_off;
        total_rows_    = total_rows;
        row_bytes_     = row_bytes;
        fallback_base_ = fallback_base;
        hits_.store(0u, std::memory_order_relaxed);
        misses_.store(0u, std::memory_order_relaxed);
        return true;
    }

    void close() noexcept {
        if (sets_) {
            ::munmap(sets_, alloc_bytes_);
            sets_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        n_sets_        = 0u;
        set_mask_      = 0u;
        alloc_bytes_   = 0u;
        budget_mib_    = 0;
        file_off_      = 0u;
        total_rows_    = 0u;
        row_bytes_     = 0u;
        fallback_base_ = nullptr;
    }

    bool     enabled()      const noexcept { return sets_ != nullptr; }
    bool     using_pread()  const noexcept { return fd_ >= 0; }
    int      budget_mib()   const noexcept { return budget_mib_; }
    int      actual_mib()   const noexcept { return (int) (alloc_bytes_ / (1024ULL * 1024ULL)); }
    size_t   alloc_bytes()  const noexcept { return alloc_bytes_; }
    size_t   num_sets()     const noexcept { return n_sets_; }
    size_t   num_slots()    const noexcept { return n_sets_ * 2u; }
    size_t   row_bytes()    const noexcept { return row_bytes_; }
    uint64_t hits()         const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses()       const noexcept { return misses_.load(std::memory_order_relaxed); }
    uint64_t lookups()      const noexcept { return hits() + misses(); }
    double   hit_rate_pct() const noexcept {
        const uint64_t h = hits();
        const uint64_t l = h + misses();
        return l > 0u ? (100.0 * (double) h / (double) l) : 0.0;
    }

    void record_stats(uint64_t h, uint64_t m) const noexcept {
        if (h > 0u) hits_.fetch_add(h, std::memory_order_relaxed);
        if (m > 0u) misses_.fetch_add(m, std::memory_order_relaxed);
    }

    void reset_stats() noexcept {
        hits_.store(0u, std::memory_order_relaxed);
        misses_.store(0u, std::memory_order_relaxed);
    }

    // Lock-free 2-way seqlock probe (safe for arbitrary concurrent readers + concurrent writers).
    inline bool probe(uint64_t row_idx, uint8_t * dst) const noexcept {
        if (!sets_) {
            return false;
        }
        const uint64_t want_tag = row_idx + 1ULL;
        const Set & st = sets_[hash_set_index(row_idx, set_mask_)];
        for (int w = 0; w < 2; ++w) {
            const Slot & sl = st.way[w];
            const uint32_t s1 = sl.seq.load(std::memory_order_acquire);
            if ((s1 & 1u) != 0u) {
                continue;
            }
            if (sl.tag != want_tag) {
                continue;
            }
            std::memcpy(dst, sl.raw, row_bytes_);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t s2 = sl.seq.load(std::memory_order_relaxed);
            if (s1 == s2) {
                return true;
            }
        }
        return false;
    }

    // Wait-free try-lock insert into a 2-way set (skips cleanly on same-slot write contention).
    inline void insert(uint64_t row_idx, const uint8_t * src) const noexcept {
        if (!sets_) {
            return;
        }
        const uint64_t want_tag = row_idx + 1ULL;
        Set & st = sets_[hash_set_index(row_idx, set_mask_)];

        const uint32_t s0 = st.way[0].seq.load(std::memory_order_acquire);
        const uint32_t s1 = st.way[1].seq.load(std::memory_order_acquire);
        if (((s0 & 1u) == 0u && st.way[0].tag == want_tag) ||
            ((s1 & 1u) == 0u && st.way[1].tag == want_tag)) {
            return;  // Already cached
        }

        int victim = 0;
        if ((s0 & 1u) == 0u && st.way[0].tag == 0ULL) {
            victim = 0;
        } else if ((s1 & 1u) == 0u && st.way[1].tag == 0ULL) {
            victim = 1;
        } else {
            victim = (int) (((s0 >> 1) ^ (s1 >> 1) ^ (uint32_t) (row_idx >> 16)) & 1u);
            if ((victim == 0 && (s0 & 1u) != 0u) || (victim == 1 && (s1 & 1u) != 0u)) {
                victim ^= 1;
            }
        }

        Slot & sl = st.way[victim];
        uint32_t s = sl.seq.load(std::memory_order_acquire);
        if ((s & 1u) != 0u) {
            return;
        }
        if (!sl.seq.compare_exchange_strong(s, s + 1u, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
        // Strictly order the odd sequence store before payload writes on weak-ordered ARM64 CPUs.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        sl.tag = want_tag;
        std::memcpy(sl.raw, src, row_bytes_);
        sl.seq.store(s + 2u, std::memory_order_release);
    }

    // Fetch exact row bytes into dst[0..row_bytes): cache hit -> 0 syscalls; miss -> pread() + insert.
    // Thread-safe under arbitrary concurrent calls from axera_host_pool().
    inline bool get_row(uint64_t row_idx, uint8_t * dst, bool & hit_out) const noexcept {
        if (row_idx >= total_rows_) {
            hit_out = false;
            return false;
        }
        if (probe(row_idx, dst)) {
            hit_out = true;
            return true;
        }
        hit_out = false;
        if (fd_ >= 0) {
            const uint64_t off = file_off_ + row_idx * (uint64_t) row_bytes_;
            size_t got = 0;
            while (got < row_bytes_) {
                const ssize_t r = ::pread(fd_, dst + got, row_bytes_ - got, (off_t) (off + got));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    if (fallback_base_) {
                        std::memcpy(dst, fallback_base_ + row_idx * (uint64_t) row_bytes_, row_bytes_);
                        insert(row_idx, dst);
                        return true;
                    }
                    return false;
                }
                got += (size_t) r;
            }
            insert(row_idx, dst);
            return true;
        }
        if (fallback_base_) {
            std::memcpy(dst, fallback_base_ + row_idx * (uint64_t) row_bytes_, row_bytes_);
            insert(row_idx, dst);
            return true;
        }
        return false;
    }

  private:
    Set *                           sets_          = nullptr;
    size_t                          n_sets_        = 0u;
    size_t                          set_mask_      = 0u;
    size_t                          alloc_bytes_   = 0u;
    int                             budget_mib_    = 0;
    int                             fd_            = -1;
    uint64_t                        file_off_      = 0u;
    uint64_t                        total_rows_    = 0u;
    size_t                          row_bytes_     = 0u;
    const uint8_t *                 fallback_base_ = nullptr;
    mutable std::atomic<uint64_t>   hits_{ 0u };
    mutable std::atomic<uint64_t>   misses_{ 0u };
};

}  // namespace qwen4exp_ple_ram

namespace qwen4exp_np16 {

inline constexpr int MAX_SLOTS = 16;

// Select compiled persistent pool capacity for requested n_slots:
//   n_slots == 1       -> 1  (single-slot, zero multi-user kernels)
//   2 <= n_slots <= 8  -> 8  (Phase A 8-slot pool & batch8/4x8/8x4/8x8 kernels)
//   9 <= n_slots <= 16 -> 16 (Phase B 16-slot pool & batch16/16x4/16x8 kernels)
inline constexpr int select_pool_slots(int n_slots) noexcept {
    if (n_slots <= 1) return 1;
    if (n_slots <= 8) return 8;
    return 16;
}

// Persistent delta bank index for (slot_id, ping_pong_buf) in [0, 2 * pool_slots).
inline constexpr int delta_pool_index(int slot_id, int buf_idx) noexcept {
    return slot_id * 2 + (buf_idx & 1);
}

// Allocate physical QSA pages from `free_pages` into `phys_pages` until `phys_pages.size() >= need_pages`.
// Records previously-dirty physical page IDs in `to_zero_out` (for lazy CMM zeroing) and bumps `pages_ver`.
// Returns false without modifying pools if `free_pages` does not have enough pages.
inline bool alloc_pages_from_free_pool(std::vector<int32_t> & phys_pages,
                                       std::vector<int32_t> & free_pages,
                                       std::vector<uint8_t> & page_dirty,
                                       uint64_t &             pages_ver,
                                       int                    need_pages,
                                       std::vector<int32_t> & to_zero_out) {
    to_zero_out.clear();
    if ((int) phys_pages.size() >= need_pages) {
        return true;
    }
    const int add = need_pages - (int) phys_pages.size();
    if ((int) free_pages.size() < add) {
        return false;
    }
    to_zero_out.reserve((size_t) add);
    for (int i = 0; i < add; ++i) {
        const int32_t pp = free_pages.back();
        free_pages.pop_back();
        phys_pages.push_back(pp);
        if (page_dirty[(size_t) pp]) {
            to_zero_out.push_back(pp);
        }
        page_dirty[(size_t) pp] = 1;
    }
    ++pages_ver;
    return true;
}

// Release trailing QSA physical pages above `keep_pages` from `phys_pages` back to `free_pages`.
// Idempotent: returns 0 without bumping `pages_ver` if `phys_pages.size() <= keep_pages`.
inline size_t release_pages_to_free_pool(std::vector<int32_t> & phys_pages,
                                         std::vector<int32_t> & free_pages,
                                         uint64_t &             pages_ver,
                                         int                    keep_pages = 0) {
    const size_t k = (size_t) std::max(0, keep_pages);
    if (phys_pages.size() <= k) {
        return 0u;
    }
    const size_t freed = phys_pages.size() - k;
    while (phys_pages.size() > k) {
        free_pages.push_back(phys_pages.back());
        phys_pages.pop_back();
    }
    ++pages_ver;
    return freed;
}

enum class tier16_action {
    keep = 0,
    promote_16x8,
    demote_16x4,
    close_to_batch16,
};

struct tier16_thresholds {
    float close_tau  = 1.85f;
    float up_tau     = 3.45f;
    float down_tau   = 4.80f;
    int   min_rounds = 6;
    int   tier_min_r = 3;
};

// Pure decision rule mirroring server-context.cpp adaptive 3-tier NP=9..16 scheduler.
inline tier16_action eval_tier16(int df_16x8_mode, bool has_16x4, bool cur_use_16x8,
                                 bool all_ready, bool all_tier_ready, bool cooldown_done,
                                 float mean_win, float mean_all,
                                 const tier16_thresholds & thr = {}) noexcept {
    if (df_16x8_mode == 2) {
        return tier16_action::keep;  // forced 16x8 A/B
    }
    if (all_ready && mean_win < thr.close_tau && mean_all < thr.close_tau + 0.15f) {
        return tier16_action::close_to_batch16;
    }
    if (df_16x8_mode == 1 && has_16x4 && all_tier_ready) {
        if (cur_use_16x8 && mean_win < thr.down_tau) {
            return tier16_action::demote_16x4;
        }
        if (!cur_use_16x8 && cooldown_done &&
            mean_win >= thr.up_tau && mean_all >= thr.up_tau - 0.10f) {
            return tier16_action::promote_16x8;
        }
    }
    return tier16_action::keep;
}

}  // namespace qwen4exp_np16
}  // namespace axera

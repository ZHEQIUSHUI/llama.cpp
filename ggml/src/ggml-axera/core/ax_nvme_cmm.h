#pragma once
// Reusable /dev/nvme_cmm + /dev/ax_cmm_dmabuf Zero-Copy PCIe P2P DMA Loader.
//
// Zero ggml / BSP-header dependencies: compiles cleanly on both x86_64 host (for unit tests)
// and ARM64 AX8860P targets, including older BSP SDKs without linux/nvme_cmm.h.
//
// Controlled by GGML_AXERA_NVME_CMM=auto|1|0 (default: auto):
//   - "0" / "off" / "false": disabled completely (zero /dev/nvme_cmm or FIEMAP syscalls)
//   - "auto" (default): probe /dev/nvme_cmm + NVMe block device + FS_IOC_FIEMAP at runtime;
//                       gracefully fall back to caller's pread path on older BSPs or non-NVMe files
//   - "1" / "on" / "true": force enable (logs diagnostic warning and still falls back safely if unavailable)

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/sysmacros.h>
#endif

namespace axera {
namespace nvme_cmm {

enum class Mode : int {
    OFF  = 0,
    AUTO = 1,
    ON   = 2,
};

inline Mode env_mode() noexcept {
    if (const char * e = std::getenv("GGML_AXERA_NVME_CMM"); e && e[0]) {
        if (!std::strcmp(e, "0") || !std::strcmp(e, "off") || !std::strcmp(e, "false")) {
            return Mode::OFF;
        }
        if (!std::strcmp(e, "1") || !std::strcmp(e, "on") || !std::strcmp(e, "true")) {
            return Mode::ON;
        }
        return Mode::AUTO;
    }
    if (const char * e2 = std::getenv("GGML_AXERA_STRATA_NVME_CMM"); e2 && e2[0]) {
        if (!std::strcmp(e2, "0") || !std::strcmp(e2, "off") || !std::strcmp(e2, "false")) {
            return Mode::OFF;
        }
    }
    return Mode::AUTO;
}

inline const char * mode_str(Mode m) noexcept {
    switch (m) {
        case Mode::OFF:  return "0";
        case Mode::ON:   return "1";
        case Mode::AUTO: return "auto";
    }
    return "auto";
}

// ============================================================================
// Self-contained Linux UAPI ABI (matches BSP include/linux/nvme_cmm.h &
// include/ax_cmm_dmabuf.h with zero external kernel-header dependencies).
// ============================================================================

inline constexpr uint32_t kFlagWrite  = 1u << 0;
inline constexpr uint32_t kFlagPoll   = 1u << 1;
inline constexpr uint32_t kFlagDmabuf = 1u << 2;
inline constexpr uint32_t kMaxBatch   = 256u;
inline constexpr uint64_t kPageBytes  = 4096ULL;
inline constexpr uint64_t kDefaultDmaChunkBytes = 512ULL << 20;  // 512 MiB (<4 GiB safe for dmabuf)

struct NvmeCmmInfo {
    int32_t  bdev_fd;
    uint32_t sector_size;
    uint32_t max_chunk_bytes;
    uint32_t nr_poll_queues;
    uint32_t cmm_pin_ready;
    uint32_t reserved;
    uint64_t bdev_size_bytes;
};
static_assert(sizeof(NvmeCmmInfo) == 32, "NvmeCmmInfo ABI mismatch");

struct NvmeCmmRwEntry {
    uint64_t bdev_offset;
    uint64_t cmm_phys;
    uint64_t length;
    int32_t  dmabuf_fd;
    uint32_t reserved;
};
static_assert(sizeof(NvmeCmmRwEntry) == 32, "NvmeCmmRwEntry ABI mismatch");

struct NvmeCmmRw {
    int32_t        bdev_fd;
    uint32_t       flags;
    NvmeCmmRwEntry entry;
    uint64_t       xfer_bytes;
};
static_assert(sizeof(NvmeCmmRw) == 48, "NvmeCmmRw ABI mismatch");

struct NvmeCmmRwBatch {
    int32_t  bdev_fd;
    uint32_t flags;
    uint32_t nr_entries;
    uint32_t max_inflight;
    uint64_t entries_ptr;
    uint64_t xfer_bytes;
};
static_assert(sizeof(NvmeCmmRwBatch) == 32, "NvmeCmmRwBatch ABI mismatch");

struct AxCmmDmabufExport {
    uint64_t phys_addr;
    uint64_t size;
    uint32_t flags;
    int32_t  fd;
};
static_assert(sizeof(AxCmmDmabufExport) == 24, "AxCmmDmabufExport ABI mismatch");

#if defined(__linux__)
inline constexpr unsigned long kIocInfo         = _IOWR('N', 0x80, NvmeCmmInfo);
inline constexpr unsigned long kIocRw           = _IOWR('N', 0x81, NvmeCmmRw);
inline constexpr unsigned long kIocRwBatch      = _IOWR('N', 0x82, NvmeCmmRwBatch);
inline constexpr unsigned long kIocDmabufExport = _IOWR('C', 0x01, AxCmmDmabufExport);
#endif

struct FileExtent {
    uint64_t logical  = 0u;
    uint64_t physical = 0u;
    uint64_t length   = 0u;
};

struct ReadStats {
    uint64_t dma_bytes      = 0u;
    uint64_t pread_bytes    = 0u;
    uint64_t fallback_count = 0u;
    double   dma_sec        = 0.0;

    double dma_gb() const noexcept { return static_cast<double>(dma_bytes) / 1073741824.0; }
    double gb_per_s() const noexcept {
        return (dma_bytes > 0u && dma_sec > 1e-6) ? (static_cast<double>(dma_bytes) / 1e9) / dma_sec : 0.0;
    }
};

namespace detail {

inline double now_sec() noexcept {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

inline bool pread_exact(int fd, void * dst, size_t n, uint64_t off) noexcept {
    auto * p = static_cast<uint8_t *>(dst);
    size_t done = 0u;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

inline bool resolve_bdev_path_for_fd(int fd, std::string & out_path) {
    out_path.clear();
#if defined(__linux__)
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0) return false;
    char uev_path[128];
    std::snprintf(uev_path, sizeof(uev_path), "/sys/dev/block/%u:%u/uevent",
                  major(st.st_dev), minor(st.st_dev));
    std::ifstream f(uev_path);
    if (!f.good()) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, 8, "DEVNAME=") == 0 && line.size() > 8u) {
            out_path = "/dev/" + line.substr(8u);
            return true;
        }
    }
#else
    (void) fd;
#endif
    return false;
}

inline int export_cmm_dmabuf(uint64_t phys, uint64_t size) noexcept {
#if defined(__linux__)
    if (phys == 0ULL || size == 0ULL || (phys & 4095ULL) != 0ULL || (size & 4095ULL) != 0ULL) return -1;
    int fd = ::open("/dev/ax_cmm_dmabuf", O_RDWR | O_CLOEXEC);
    if (fd < 0) return -1;
    AxCmmDmabufExport req{};
    req.phys_addr = phys;
    req.size      = size;
    req.flags     = 0u;
    req.fd        = -1;
    const int rc = ::ioctl(fd, kIocDmabufExport, &req);
    ::close(fd);
    return (rc == 0 && req.fd >= 0) ? req.fd : -1;
#else
    (void) phys; (void) size;
    return -1;
#endif
}

inline bool collect_file_extents(int file_fd, uint64_t raw_size, uint64_t aligned_size,
                                 std::vector<FileExtent> & out) {
    out.clear();
#if defined(__linux__)
    if (file_fd < 0 || raw_size == 0u || aligned_size == 0u) return false;
    const size_t fm_sz = sizeof(struct fiemap) + static_cast<size_t>(kMaxBatch) * sizeof(struct fiemap_extent);
    std::vector<uint8_t> fm_buf(fm_sz, 0u);
    auto * fm = reinterpret_cast<struct fiemap *>(fm_buf.data());

    constexpr uint32_t kUnsafeFlags =
        FIEMAP_EXTENT_UNKNOWN | FIEMAP_EXTENT_DELALLOC | FIEMAP_EXTENT_ENCODED |
        FIEMAP_EXTENT_DATA_ENCRYPTED | FIEMAP_EXTENT_NOT_ALIGNED | FIEMAP_EXTENT_DATA_INLINE |
        FIEMAP_EXTENT_DATA_TAIL | FIEMAP_EXTENT_UNWRITTEN | FIEMAP_EXTENT_SHARED;

    uint64_t expected_logical = 0u;
    bool done = false;
    while (!done && expected_logical < aligned_size) {
        std::memset(fm_buf.data(), 0, fm_sz);
        fm->fm_start        = expected_logical;
        fm->fm_length       = aligned_size - expected_logical;
        fm->fm_flags        = FIEMAP_FLAG_SYNC;
        fm->fm_extent_count = kMaxBatch;

        if (::ioctl(file_fd, FS_IOC_FIEMAP, fm) < 0) {
            out.clear();
            return false;
        }
        if (fm->fm_mapped_extents == 0u) break;

        for (uint32_t i = 0u; i < fm->fm_mapped_extents; ++i) {
            const struct fiemap_extent & e = fm->fm_extents[i];
            if (e.fe_logical >= aligned_size) {
                done = true;
                break;
            }
            if ((e.fe_flags & kUnsafeFlags) != 0u || e.fe_logical != expected_logical) {
                out.clear();
                return false;
            }
            uint64_t ext_len = e.fe_length;
            if (e.fe_logical + ext_len > aligned_size) {
                ext_len = aligned_size - e.fe_logical;
            }
            if (ext_len == 0u) {
                out.clear();
                return false;
            }
            if (!out.empty() &&
                out.back().logical + out.back().length == e.fe_logical &&
                out.back().physical + out.back().length == e.fe_physical) {
                out.back().length += ext_len;
            } else {
                out.push_back({ e.fe_logical, e.fe_physical, ext_len });
            }
            expected_logical += ext_len;
            if ((e.fe_flags & FIEMAP_EXTENT_LAST) != 0u) {
                done = true;
                break;
            }
        }
    }
    if (out.empty() || expected_logical < raw_size) {
        out.clear();
        return false;
    }
    return true;
#else
    (void) file_fd; (void) raw_size; (void) aligned_size;
    return false;
#endif
}

inline bool append_extent_range(const std::vector<FileExtent> & extents,
                                uint32_t sector_size, uint64_t bdev_size_bytes,
                                uint64_t file_off, uint64_t len,
                                uint64_t cmm_base_or_off, int dmabuf_fd,
                                std::vector<NvmeCmmRwEntry> & out) {
    if (extents.empty() || len == 0u || sector_size == 0u) return false;
    auto it = std::upper_bound(extents.begin(), extents.end(), file_off,
                               [](uint64_t off, const FileExtent & e) { return off < e.logical; });
    if (it == extents.begin()) return false;
    --it;

    const size_t orig_size = out.size();
    uint64_t cur_off = file_off;
    uint64_t rem     = len;
    uint64_t dst_off = cmm_base_or_off;

    while (rem > 0u) {
        if (it == extents.end() || cur_off < it->logical || cur_off >= it->logical + it->length) {
            out.resize(orig_size);
            return false;
        }
        const uint64_t in_ext = cur_off - it->logical;
        const uint64_t avail  = it->length - in_ext;
        const uint64_t take   = std::min(avail, rem);
        const uint64_t boff   = it->physical + in_ext;

        if ((boff % sector_size) != 0u || (take % sector_size) != 0u ||
            (dst_off & 4095ULL) != 0ULL ||
            take > bdev_size_bytes || boff > bdev_size_bytes - take) {
            out.resize(orig_size);
            return false;
        }
        out.push_back({ boff, dst_off, take, dmabuf_fd, 0u });
        cur_off += take;
        dst_off += take;
        rem     -= take;
        if (rem > 0u) ++it;
    }
    return true;
}

inline bool submit_entries_ioctl(int cmm_fd, int bdev_fd, uint32_t flags, uint32_t max_inflight,
                                 const NvmeCmmRwEntry * ents, size_t nr, uint64_t expected_bytes) noexcept {
#if defined(__linux__)
    if (cmm_fd < 0 || bdev_fd < 0 || !ents || nr == 0u) return false;
    uint64_t total_xfer = 0u;
    for (size_t pos = 0u; pos < nr; pos += kMaxBatch) {
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(kMaxBatch, nr - pos));
        NvmeCmmRwBatch batch{};
        batch.bdev_fd      = bdev_fd;
        batch.flags        = flags;
        batch.nr_entries   = n;
        batch.max_inflight = max_inflight;
        batch.entries_ptr  = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ents + pos));
        batch.xfer_bytes   = 0u;
        int rc;
        do {
            rc = ::ioctl(cmm_fd, kIocRwBatch, &batch);
        } while (rc < 0 && errno == EINTR);
        if (rc < 0) return false;
        total_xfer += batch.xfer_bytes;
    }
    return total_xfer == expected_bytes;
#else
    (void) cmm_fd; (void) bdev_fd; (void) flags; (void) max_inflight;
    (void) ents; (void) nr; (void) expected_bytes;
    return false;
#endif
}

}  // namespace detail

// ============================================================================
// Reusable per-file /dev/nvme_cmm reader (collects FIEMAP extents once).
// Supports arbitrary chunked range reads with exact 512B sector & 4 KiB CMM
// alignment checking and clean head/tail pread + cache-coherency callbacks.
// ============================================================================
class FileReader {
public:
    FileReader() = default;
    ~FileReader() { close(); }
    FileReader(const FileReader &) = delete;
    FileReader & operator=(const FileReader &) = delete;

    // Probe /dev/nvme_cmm, verify NVMe block device backing `path`, and collect FIEMAP extents.
    // Returns false with a concise human-readable `reason` on any incompatibility; performs ZERO
    // /dev/nvme_cmm syscalls when GGML_AXERA_NVME_CMM=0.
    bool open(const std::string & path, std::string * reason = nullptr) {
        close();
        auto fail = [&](const std::string & why) {
            close();
            if (reason) *reason = why;
            return false;
        };
        const Mode m = env_mode();
        if (m == Mode::OFF) {
            return fail("disabled by GGML_AXERA_NVME_CMM=0");
        }
#if defined(__linux__)
        cmm_fd_ = ::open("/dev/nvme_cmm", O_RDWR | O_CLOEXEC);
        if (cmm_fd_ < 0) {
            return fail(std::string("/dev/nvme_cmm unavailable (") + std::strerror(errno) + ")");
        }
        file_fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (file_fd_ < 0) {
            return fail(std::string("cannot open file (") + std::strerror(errno) + ")");
        }
        struct stat st{};
        if (::fstat(file_fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(kPageBytes)) {
            return fail("file not regular or smaller than 4 KiB");
        }
        file_size_ = static_cast<uint64_t>(st.st_size);
        if (!detail::resolve_bdev_path_for_fd(file_fd_, bdev_path_)) {
            return fail("file is not backed by a local block device");
        }
        bdev_fd_ = ::open(bdev_path_.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat bst{};
        if (bdev_fd_ < 0 || ::fstat(bdev_fd_, &bst) != 0 || bst.st_rdev != st.st_dev) {
            return fail("cannot open backing block device " + bdev_path_);
        }
        NvmeCmmInfo info{};
        info.bdev_fd = bdev_fd_;
        if (::ioctl(cmm_fd_, kIocInfo, &info) != 0) {
            return fail(std::string("NVME_CMM_IOC_INFO rejected ") + bdev_path_ + " (" + std::strerror(errno) + ")");
        }
        if (info.cmm_pin_ready == 0u || info.sector_size == 0u) {
            return fail("nvme_cmm not pin-ready or invalid sector_size");
        }
        sector_size_     = info.sector_size;
        max_chunk_bytes_ = info.max_chunk_bytes;
        nr_poll_queues_  = info.nr_poll_queues;
        bdev_size_bytes_ = info.bdev_size_bytes;

        const uint64_t aligned_file = file_size_ & ~(kPageBytes - 1ULL);
        if (!detail::collect_file_extents(file_fd_, aligned_file, aligned_file, extents_)) {
            return fail("FS_IOC_FIEMAP failed or file has non-DMA-safe extents");
        }
        ready_ = true;
        return true;
#else
        (void) path;
        return fail("non-Linux platform");
#endif
    }

    void close() noexcept {
#if defined(__linux__)
        if (bdev_fd_ >= 0) { ::close(bdev_fd_); bdev_fd_ = -1; }
        if (file_fd_ >= 0) { ::close(file_fd_); file_fd_ = -1; }
        if (cmm_fd_  >= 0) { ::close(cmm_fd_);  cmm_fd_  = -1; }
#endif
        extents_.clear();
        bdev_path_.clear();
        file_size_       = 0u;
        sector_size_     = 0u;
        max_chunk_bytes_ = 0u;
        nr_poll_queues_  = 0u;
        bdev_size_bytes_ = 0u;
        ready_           = false;
    }

    bool ready() const noexcept { return ready_; }
    uint64_t file_size() const noexcept { return file_size_; }
    uint32_t sector_size() const noexcept { return sector_size_; }
    uint32_t nr_poll_queues() const noexcept { return nr_poll_queues_; }
    size_t extent_count() const noexcept { return extents_.size(); }
    const std::string & bdev_path() const noexcept { return bdev_path_; }

    // Read [file_off, file_off + len) into CMM (dst_phy, dst_vir).
    // Handles arbitrary leading/trailing unaligned head/tail bytes via pread + optional flush_fn,
    // and DMAs the entire maximal 4 KiB-aligned interior directly into dst_phy in IRQ mode
    // (or poll mode when use_poll=true && nr_poll_queues > 0).
    //
    // Cache-coherency contract:
    //   - `on_dma_chunk(chunk_vir, chunk_bytes)` (or `invalidate_fn` if `on_dma_chunk` is empty) is
    //     invoked for each 4 KiB-aligned DMA chunk after its ioctl completes.
    //   - Head/tail preads run strictly outside the 4 KiB-aligned DMA span (zero shared cache lines!)
    //     and call `flush_fn(ptr, n)` if non-empty (needed when NPU reads the buffer).
    // Returns true iff 100% of `len` bytes were loaded cleanly; false if caller should fall back to pread.
    bool read_range(uint64_t file_off,
                    uint64_t dst_phy,
                    void * dst_vir,
                    size_t len,
                    bool use_poll = false,
                    uint32_t max_inflight = 64u,
                    uint64_t dma_chunk_bytes = kDefaultDmaChunkBytes,
                    const std::function<void(void *, size_t)> & invalidate_fn = {},
                    const std::function<void(void *, size_t)> & flush_fn = {},
                    ReadStats * stats = nullptr) const noexcept {
#if defined(__linux__)
        if (!ready_ || len == 0u || dst_phy == 0ULL || file_off > file_size_ || len > file_size_ - file_off) {
            if (stats) ++stats->fallback_count;
            return false;
        }
        // Compute maximal 4 KiB-aligned CMM span inside [0, len)
        const uint64_t head = (kPageBytes - (dst_phy & (kPageBytes - 1ULL))) & (kPageBytes - 1ULL);
        if (head >= static_cast<uint64_t>(len)) {
            if (stats) ++stats->fallback_count;
            return false;
        }
        const uint64_t dma_file_off = file_off + head;
        const uint64_t rem_after_head = static_cast<uint64_t>(len) - head;
        const uint64_t aligned_file_end = file_size_ & ~(kPageBytes - 1ULL);
        if (dma_file_off >= aligned_file_end || (dma_file_off % sector_size_) != 0u) {
            if (stats) ++stats->fallback_count;
            return false;
        }
        const uint64_t max_dma_len = (aligned_file_end - dma_file_off) & ~(kPageBytes - 1ULL);
        const uint64_t dma_len = std::min<uint64_t>(rem_after_head & ~(kPageBytes - 1ULL), max_dma_len);
        const uint64_t tail = rem_after_head - dma_len;

        // Require at least 1 page of DMA work.
        if (dma_len < kPageBytes) {
            if (stats) ++stats->fallback_count;
            return false;
        }
        if ((head > 0u || tail > 0u) && !dst_vir) {
            if (stats) ++stats->fallback_count;
            return false;
        }

        const uint64_t chunk_sz = std::max<uint64_t>(kPageBytes, dma_chunk_bytes & ~(kPageBytes - 1ULL));
        std::vector<NvmeCmmRwEntry> ents;
        ents.reserve(64u);

        const double t0 = detail::now_sec();
        for (uint64_t off = 0u; off < dma_len; off += chunk_sz) {
            const uint64_t step = std::min(chunk_sz, dma_len - off);
            const uint64_t seg_phy = dst_phy + head + off;
            const int db_fd = detail::export_cmm_dmabuf(seg_phy, step);
            const bool use_db = (db_fd >= 0);

            ents.clear();
            if (!detail::append_extent_range(extents_, sector_size_, bdev_size_bytes_,
                                             dma_file_off + off, step,
                                             use_db ? 0ULL : seg_phy, use_db ? db_fd : -1, ents)) {
                if (db_fd >= 0) ::close(db_fd);
                if (stats) ++stats->fallback_count;
                return false;
            }
            uint32_t flags = use_db ? kFlagDmabuf : 0u;
            if (use_poll && nr_poll_queues_ > 0u) flags |= kFlagPoll;

            const bool ok = detail::submit_entries_ioctl(cmm_fd_, bdev_fd_, flags, max_inflight,
                                                         ents.data(), ents.size(), step);
            if (db_fd >= 0) ::close(db_fd);
            if (!ok) {
                if (stats) ++stats->fallback_count;
                return false;
            }
            if (invalidate_fn && dst_vir) {
                invalidate_fn(static_cast<uint8_t *>(dst_vir) + head + off, static_cast<size_t>(step));
            }
        }
        const double dt = detail::now_sec() - t0;

        // Handle leading unaligned head bytes (strictly below 4 KiB boundary -> zero shared cache line)
        if (head > 0u) {
            if (!detail::pread_exact(file_fd_, dst_vir, static_cast<size_t>(head), file_off)) {
                if (stats) ++stats->fallback_count;
                return false;
            }
            if (flush_fn) {
                flush_fn(dst_vir, static_cast<size_t>(head));
            }
        }
        // Handle trailing unaligned tail bytes (strictly above 4 KiB boundary -> zero shared cache line)
        if (tail > 0u) {
            uint8_t * tail_ptr = static_cast<uint8_t *>(dst_vir) + head + dma_len;
            if (!detail::pread_exact(file_fd_, tail_ptr, static_cast<size_t>(tail), file_off + head + dma_len)) {
                if (stats) ++stats->fallback_count;
                return false;
            }
            if (flush_fn) {
                flush_fn(tail_ptr, static_cast<size_t>(tail));
            }
        }

        if (stats) {
            stats->dma_bytes   += dma_len;
            stats->pread_bytes += head + tail;
            stats->dma_sec     += std::max(0.0, dt);
        }
        return true;
#else
        (void) file_off; (void) dst_phy; (void) dst_vir; (void) len;
        (void) use_poll; (void) max_inflight; (void) dma_chunk_bytes;
        (void) invalidate_fn; (void) flush_fn;
        if (stats) ++stats->fallback_count;
        return false;
#endif
    }

private:
    int                     cmm_fd_          = -1;
    int                     file_fd_         = -1;
    int                     bdev_fd_         = -1;
    uint64_t                file_size_       = 0u;
    uint32_t                sector_size_     = 0u;
    uint32_t                max_chunk_bytes_ = 0u;
    uint32_t                nr_poll_queues_  = 0u;
    uint64_t                bdev_size_bytes_ = 0u;
    bool                    ready_           = false;
    std::string             bdev_path_;
    std::vector<FileExtent> extents_;
};

// One-shot convenience helper: load [0, bytes) of `path` straight into CMM (dst_phy, dst_vir).
inline bool try_load_file(const std::string & path,
                          uint64_t dst_phy,
                          void * dst_vir,
                          size_t bytes,
                          bool use_poll = false,
                          const std::function<void(void *, size_t)> & invalidate_fn = {},
                          const std::function<void(void *, size_t)> & flush_fn = {},
                          ReadStats * stats = nullptr,
                          std::string * reason = nullptr) noexcept {
    FileReader reader;
    if (!reader.open(path, reason)) {
        if (stats) ++stats->fallback_count;
        return false;
    }
    return reader.read_range(0u, dst_phy, dst_vir, bytes, use_poll, 64u,
                             kDefaultDmaChunkBytes, invalidate_fn, flush_fn, stats);
}

}  // namespace nvme_cmm
}  // namespace axera

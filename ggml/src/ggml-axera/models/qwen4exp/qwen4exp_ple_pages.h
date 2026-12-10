// A bounded set of file pages retained by the PLE row gather.  The production
// path keeps the sparse pages it touched; this tracker adds a byte cap and
// reports the page ranges to evict.  It has no Axera dependency so x86 tests
// can exercise the duplicate, range and FIFO behavior.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace axera {
namespace qwen4exp_ple_pages {

struct range {
    size_t off = 0;
    size_t bytes = 0;
};

// Coalesce sorted page numbers into byte ranges.  The gather's rows are random,
// so most ranges are one page; sorting keeps one madvise/fadvise per run.
inline std::vector<range> coalesce_pages(std::vector<uint32_t> pages, size_t page_size,
                                          size_t bytes) {
    std::vector<range> runs;
    if (page_size == 0) {
        return runs;
    }
    std::sort(pages.begin(), pages.end());
    for (size_t i = 0; i < pages.size();) {
        const size_t first = pages[i];
        size_t       last  = first;
        while (++i < pages.size() && pages[i] == last + 1) {
            ++last;
        }
        const size_t off = first * page_size;
        if (off >= bytes) {
            continue;
        }
        runs.push_back({ off, std::min((last - first + 1) * page_size, bytes - off) });
    }
    return runs;
}

// Keep only the pages that a mincore() snapshot says are not in the page cache.
// An empty snapshot means "unknown": everything is returned, so the caller
// falls back to the old unconditional prefetch path.
inline std::vector<uint32_t> filter_absent(const std::vector<uint32_t> & pages,
                                           const std::vector<uint8_t> & present) {
    if (present.empty()) {
        return pages;
    }
    std::vector<uint32_t> out;
    out.reserve(pages.size());
    for (uint32_t p : pages) {
        if (p >= present.size() || present[p] == 0) {
            out.push_back(p);
        }
    }
    return out;
}

class cache {
  public:
    void init(size_t bytes, size_t page_size, size_t cap_bytes) {
        bytes_ = bytes;
        page_ = page_size;
        cap_pages_ = page_size ? cap_bytes / page_size : 0;
        bits_.assign((pages() + 63) / 64, 0);
        fifo_.clear();
        resident_ = 0;
    }

    size_t pages() const { return page_ ? (bytes_ + page_ - 1) / page_ : 0; }
    size_t resident_pages() const { return resident_; }
    size_t cap_pages() const { return cap_pages_; }
    bool resident(size_t page) const {
        return page < pages() && (bits_[page / 64] & (1ull << (page % 64)));
    }

    // Mark the pages of one row.  Pages that this process has not seen before
    // are appended to ``cold``.  Nothing is evicted here: a small cap must not
    // drop a page before the request has read it.
    void touch(size_t off, size_t bytes, std::vector<uint32_t> & cold) {
        if (page_ == 0 || bytes == 0 || off >= bytes_) {
            return;
        }
        const size_t first = off / page_;
        const size_t last = (off + std::min(bytes, bytes_ - off) - 1) / page_;
        for (size_t page = first; page <= last; ++page) {
            mark(page, cold);
        }
    }

    // Enforce the cap after this request's rows have been converted.  The
    // returned ranges may still include pages the request used; they are safe
    // to drop now because the conversion has finished.
    void evict_to_cap(std::vector<range> & evicted) {
        if (cap_pages_ == 0 || fifo_.size() <= cap_pages_) {
            return;
        }
        std::vector<uint32_t> drop;
        drop.reserve(fifo_.size() - cap_pages_);
        while (fifo_.size() > cap_pages_) {
            const size_t page = fifo_.front();
            fifo_.pop_front();
            bits_[page / 64] &= ~(1ull << (page % 64));
            --resident_;
            drop.push_back((uint32_t) page);
        }
        std::sort(drop.begin(), drop.end());
        const std::vector<range> runs = coalesce_pages(drop, page_, bytes_);
        evicted.insert(evicted.end(), runs.begin(), runs.end());
    }

  private:
    void mark(size_t page, std::vector<uint32_t> & cold) {
        if (page >= pages()) {
            return;
        }
        uint64_t & word = bits_[page / 64];
        const uint64_t bit = 1ull << (page % 64);
        if (word & bit) {
            return;
        }
        word |= bit;
        fifo_.push_back((uint32_t) page);
        cold.push_back((uint32_t) page);
        ++resident_;
    }

    size_t                bytes_ = 0;
    size_t                page_ = 0;
    size_t                cap_pages_ = 0;
    size_t                resident_ = 0;
    std::vector<uint64_t> bits_;
    std::deque<uint32_t>  fifo_;
};

}  // namespace qwen4exp_ple_pages
}  // namespace axera

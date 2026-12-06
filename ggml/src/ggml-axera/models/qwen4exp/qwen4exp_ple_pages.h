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
    bool resident(size_t page) const {
        return page < pages() && (bits_[page / 64] & (1ull << (page % 64)));
    }

    void touch(size_t off, size_t bytes, std::vector<uint32_t> & cold,
               std::vector<range> & evicted) {
        if (page_ == 0 || bytes == 0 || off >= bytes_) {
            return;
        }
        const size_t first = off / page_;
        const size_t last = (off + std::min(bytes, bytes_ - off) - 1) / page_;
        for (size_t page = first; page <= last; ++page) {
            mark(page, cold);
        }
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
        for (size_t i = 0; i < drop.size();) {
            size_t j = i + 1;
            while (j < drop.size() && drop[j] == drop[j - 1] + 1) {
                ++j;
            }
            const size_t page = drop[i];
            const size_t run = j - i;
            const size_t run_off = page * page_;
            evicted.push_back({ run_off, std::min(run * page_, bytes_ - run_off) });
            i = j;
        }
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

    size_t              bytes_ = 0;
    size_t              page_ = 0;
    size_t              cap_pages_ = 0;
    size_t              resident_ = 0;
    std::vector<uint64_t> bits_;
    std::deque<uint32_t>  fifo_;
};

}  // namespace qwen4exp_ple_pages
}  // namespace axera

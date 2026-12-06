#include "qwen4exp_ple_pages.h"

#include <cstdio>
#include <stdexcept>
#include <vector>

using axera::qwen4exp_ple_pages::cache;
using axera::qwen4exp_ple_pages::range;

static void expect(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

int main() {
    constexpr size_t PG = 4096;
    cache c;
    c.init(16 * PG, PG, 4 * PG);
    expect(c.pages() == 16, "page count");
    expect(c.resident_pages() == 0, "initial resident count");

    std::vector<uint32_t> cold;
    std::vector<range> evicted;
    c.touch(0, 128, cold, evicted);
    c.touch(0, 128, cold, evicted);
    expect(cold.size() == 1 && cold[0] == 0, "duplicate touch was not coalesced");
    expect(c.resident(0) && c.resident_pages() == 1, "first page is not resident");

    cold.clear();
    c.touch(PG - 4, 8, cold, evicted);
    expect(cold.size() == 1 && cold[0] == 1, "a row crossing a page did not mark the second page");
    expect(c.resident_pages() == 2, "cross-page row resident count");

    cold.clear();
    c.touch(2 * PG, 2 * PG, cold, evicted);
    expect(cold.size() == 2 && c.resident_pages() == 4, "two-page range was not marked");
    expect(evicted.empty(), "eviction happened below the cap");

    cold.clear();
    c.touch(4 * PG, 1, cold, evicted);
    expect(c.resident_pages() == 4, "cap did not bound the resident set");
    expect(!c.resident(0) && c.resident(4), "FIFO did not evict the oldest page");
    expect(evicted.size() == 1 && evicted[0].off == 0 && evicted[0].bytes == PG,
           "eviction range is wrong");

    // A wide touch that overflows the cap reports one coalesced range.
    cache wide;
    wide.init(32 * PG, PG, 8 * PG);
    cold.clear();
    evicted.clear();
    wide.touch(0, 16 * PG, cold, evicted);
    expect(cold.size() == 16, "wide touch did not mark every page");
    expect(wide.resident_pages() == 8, "wide touch did not keep the cap");
    expect(evicted.size() == 1 && evicted[0].off == 0 && evicted[0].bytes == 8 * PG,
           "contiguous evictions were not coalesced");

    // cap_bytes=0 means unlimited retention.
    cache unlimited;
    unlimited.init(32 * PG, PG, 0);
    cold.clear();
    evicted.clear();
    unlimited.touch(0, 32 * PG, cold, evicted);
    expect(unlimited.resident_pages() == 32 && evicted.empty(), "unlimited cache evicted pages");

    std::printf("ok: PLE page cache duplicate, crossing, FIFO cap and coalesced eviction\n");
    return 0;
}

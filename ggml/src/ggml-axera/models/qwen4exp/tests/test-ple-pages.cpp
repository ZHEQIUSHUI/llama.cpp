#include "qwen4exp_ple_pages.h"

#include <cstdio>
#include <stdexcept>
#include <vector>

using axera::qwen4exp_ple_pages::cache;
using axera::qwen4exp_ple_pages::coalesce_pages;
using axera::qwen4exp_ple_pages::filter_absent;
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
    c.touch(0, 128, cold);
    c.touch(0, 128, cold);
    expect(cold.size() == 1 && cold[0] == 0, "duplicate touch was not coalesced");
    expect(c.resident(0) && c.resident_pages() == 1, "first page is not resident");

    cold.clear();
    c.touch(PG - 4, 8, cold);
    expect(cold.size() == 1 && cold[0] == 1, "a row crossing a page did not mark the second page");
    expect(c.resident_pages() == 2, "cross-page row resident count");

    cold.clear();
    c.touch(2 * PG, 2 * PG, cold);
    expect(cold.size() == 2 && c.resident_pages() == 4, "two-page range was not marked");
    c.evict_to_cap(evicted);
    expect(evicted.empty(), "eviction happened below the cap");

    // Crossing the cap must not evict during the request: the conversion has
    // not read the page yet.  Eviction is explicit and happens afterwards.
    cold.clear();
    c.touch(4 * PG, 1, cold);
    expect(c.resident_pages() == 5, "touch evicted before the request read the page");
    expect(evicted.empty(), "touch reported an early eviction");
    c.evict_to_cap(evicted);
    expect(c.resident_pages() == 4, "cap did not bound the resident set");
    expect(!c.resident(0) && c.resident(4), "FIFO did not evict the oldest page");
    expect(evicted.size() == 1 && evicted[0].off == 0 && evicted[0].bytes == PG,
           "eviction range is wrong");

    // A wide touch that overflows the cap reports one coalesced range after
    // the whole request has been marked.
    cache wide;
    wide.init(32 * PG, PG, 8 * PG);
    cold.clear();
    evicted.clear();
    wide.touch(0, 16 * PG, cold);
    expect(cold.size() == 16, "wide touch did not mark every page");
    expect(wide.resident_pages() == 16, "wide touch must retain until evict_to_cap");
    wide.evict_to_cap(evicted);
    expect(wide.resident_pages() == 8, "wide touch did not keep the cap");
    expect(evicted.size() == 1 && evicted[0].off == 0 && evicted[0].bytes == 8 * PG,
           "contiguous evictions were not coalesced");

    // A page evicted from the tracker is cold again on the next request.
    cold.clear();
    evicted.clear();
    wide.touch(0, 1, cold);
    expect(cold.size() == 1 && cold[0] == 0, "evicted page was not cold again");

    // cap_bytes=0 means unlimited retention.
    cache unlimited;
    unlimited.init(32 * PG, PG, 0);
    cold.clear();
    evicted.clear();
    unlimited.touch(0, 32 * PG, cold);
    unlimited.evict_to_cap(evicted);
    expect(unlimited.resident_pages() == 32 && evicted.empty(), "unlimited cache evicted pages");

    // Page runs are sorted, coalesced and clipped to the mapping.
    const std::vector<uint32_t> pages = { 5, 1, 2, 3, 9, 31 };
    const std::vector<range> runs = coalesce_pages(pages, PG, 32 * PG);
    expect(runs.size() == 4, "coalesce_pages run count");
    expect(runs[0].off == 1 * PG && runs[0].bytes == 3 * PG, "coalesce_pages first run");
    expect(runs[1].off == 5 * PG && runs[1].bytes == PG, "coalesce_pages singleton");
    expect(runs[2].off == 9 * PG && runs[2].bytes == PG, "coalesce_pages second singleton");
    expect(runs[3].off == 31 * PG && runs[3].bytes == PG, "coalesce_pages last run");

    // A mincore snapshot only removes pages that the kernel already has; an
    // empty snapshot (probe failed) keeps the old unconditional behavior.
    const std::vector<uint8_t> present = { 0, 1, 0, 1 };
    const std::vector<uint32_t> absent = filter_absent({ 0, 1, 2, 3, 9 }, present);
    expect(absent.size() == 3 && absent[0] == 0 && absent[1] == 2 && absent[2] == 9,
           "filter_absent kept a resident page or dropped an unknown one");
    expect(filter_absent({ 0, 1, 2 }, {}).size() == 3, "empty snapshot changed the page set");

    std::printf("ok: PLE page cache duplicate, crossing, deferred FIFO cap, coalescing and residency filter\n");
    return 0;
}

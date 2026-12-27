#include "../models/qwen38_flash/ple_cmm_layout.h"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace axera::q38f_ple;

int main() {
    // 1. Exact 32-slab 20.250 GiB geometry for ple_row = 160 (ZERO padding drift, exact 4 KiB aligned)
    {
        const auto g = compute_geom((size_t) 1 << 26, 160, 64);
        assert(g.total_slots == 67108864u);
        assert(g.n_slabs == 32u);
        assert(g.slab_slots == 2097152u);
        assert(g.slab_shift == 21u);
        assert(g.slab_mask == ((1u << 21) - 1u));
        assert(g.total_mask == ((1u << 26) - 1u));
        assert(g.data_bytes == 640ULL * 1024ULL * 1024ULL);  // 640.00 MiB exact
        assert(g.tags_bytes == 8ULL * 1024ULL * 1024ULL);    //   8.00 MiB exact
        assert(g.slab_bytes == 648ULL * 1024ULL * 1024ULL);  // 648.00 MiB exact
        assert((g.data_bytes % 4096u) == 0u);
        assert((g.tags_bytes % 4096u) == 0u);
        assert((g.slab_bytes % 4096u) == 0u);
        // Zero padding drift vs raw sizes
        assert(g.data_bytes == g.slab_slots * 160ULL * 2ULL);
        assert(g.tags_bytes == g.slab_slots * 4ULL);
        // Exact 20.250 GiB = 20,736 MiB
        assert(g.total_bytes == 20736ULL * 1024ULL * 1024ULL);
    }

    // 2. Step-down powers of two (2^26 -> 2^16)
    {
        for (size_t shift = 16; shift <= 26; ++shift) {
            const size_t slots = (size_t) 1 << shift;
            const auto g = compute_geom(slots, 160, 64);
            assert(g.n_slabs * g.slab_slots == slots);
            assert(((size_t) 1 << g.slab_shift) == g.slab_slots);
            assert(g.slab_mask + 1u == g.slab_slots);
            assert(g.total_mask + 1u == slots);
            assert((g.data_bytes % 4096u) == 0u);
            assert((g.tags_bytes % 4096u) == 0u);
            if (shift >= 21) {
                assert(g.n_slabs == ((size_t) 1 << (shift - 21)));
                assert(g.slab_shift == 21u);
            } else {
                assert(g.n_slabs == 1u);
                assert(g.slab_shift == shift);
            }
        }
    }

    // 3. Auto-sizing thresholds (>= 31 GiB -> 2^26, >= 20 GiB -> 2^25, >= 12 GiB -> 2^24, < 12 GiB -> 0)
    {
        assert(auto_target_slots(35ULL << 30) == (1ULL << 26));
        assert(auto_target_slots(31ULL << 30) == (1ULL << 26));
        assert(auto_target_slots((31ULL << 30) - 1) == (1ULL << 25));
        assert(auto_target_slots(20ULL << 30) == (1ULL << 25));
        assert(auto_target_slots((20ULL << 30) - 1) == (1ULL << 24));
        assert(auto_target_slots(12ULL << 30) == (1ULL << 24));
        assert(auto_target_slots((12ULL << 30) - 1) == 0u);
    }

    // 4. Cap override sizing (MiB -> largest power-of-two fitting)
    {
        assert(cap_target_slots(20736ULL << 20, 160) == (1ULL << 26));
        assert(cap_target_slots(20735ULL << 20, 160) == (1ULL << 25));
        assert(cap_target_slots(10368ULL << 20, 160) == (1ULL << 25));
        assert(cap_target_slots(5184ULL << 20, 160) == (1ULL << 24));
        assert(cap_target_slots(648ULL << 20, 160) == (1ULL << 21));
        assert(cap_target_slots(20ULL << 20, 160) == 0u);  // < 2^16 * 324 B = 20.25 MiB
        assert(cap_target_slots(21ULL << 20, 160) == (1ULL << 16));
    }

    // 5. Branchless hash -> (slab_idx, off) coverage & bijection across all 32 slabs and 1-slab fallback
    for (size_t shift : { (size_t) 16, (size_t) 21, (size_t) 24, (size_t) 25, (size_t) 26 }) {
        const auto g = compute_geom((size_t) 1 << shift, 160, 64);
        std::vector<size_t> slab_hits(g.n_slabs, 0);
        for (uint32_t row = 0; row < 200000u; ++row) {
            size_t h = 0, si = 0, off = 0;
            slab_lookup(row, g.total_mask, g.slab_shift, g.slab_mask, h, si, off);
            assert(si < g.n_slabs);
            assert(off < g.slab_slots);
            assert(((si << g.slab_shift) | off) == h);
            assert(h < g.total_slots);
            ++slab_hits[si];
        }
        // Verify uniform distribution across every slab (every slab hit >= 4000 times out of 200k / 32 = 6250)
        for (size_t si = 0; si < g.n_slabs; ++si) {
            assert(slab_hits[si] > 0);
            if (g.n_slabs == 32u) {
                assert(slab_hits[si] > 5000u && slab_hits[si] < 7500u);
            }
        }
    }

    std::printf("test-ple-slab: PASS\n");
    return 0;
}

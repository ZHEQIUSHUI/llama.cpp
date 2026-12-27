#pragma once

// Zero-dependency layout & hash math for the 32-slab 20.25 GiB PLE_CMM hot-row cache.
// Shared by qwen38_flash.cpp (NPU backend) and tests/test-ple-slab.cpp (host unit test).

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace axera {
namespace q38f_ple {

constexpr size_t PLE_SLAB_MAX_SHIFT = 21;                       // 2^21 = 2,097,152 slots/slab
constexpr size_t PLE_SLAB_MAX_SLOTS = (size_t) 1 << PLE_SLAB_MAX_SHIFT;
constexpr size_t PLE_CMM_MIN_SLOTS  = (size_t) 1 << 16;         // 65,536 slots
constexpr size_t PLE_CMM_MAX_SLOTS  = (size_t) 1 << 26;         // 67,108,864 slots (32 slabs = 20.250 GiB)

static inline uint32_t ple_row_hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

struct ple_slab_geom {
    size_t total_slots = 0;
    size_t n_slabs     = 0;
    size_t slab_slots  = 0;
    size_t slab_shift  = 0;
    size_t slab_mask   = 0;
    size_t total_mask  = 0;
    size_t data_bytes  = 0;
    size_t tags_bytes  = 0;
    size_t slab_bytes  = 0;
    size_t total_bytes = 0;
};

static inline size_t pad_up(size_t n, size_t align) {
    return align > 1 ? ((n + align - 1) / align) * align : n;
}

static inline ple_slab_geom compute_geom(size_t total_slots, int ple_row, size_t align = 64) {
    ple_slab_geom g;
    if (total_slots == 0 || (total_slots & (total_slots - 1)) != 0 || ple_row <= 0) {
        return g;
    }
    const size_t slab_slots = std::min<size_t>(total_slots, PLE_SLAB_MAX_SLOTS);
    const size_t n_slabs    = total_slots / slab_slots;
    const size_t data_raw   = slab_slots * (size_t) ple_row * sizeof(uint16_t);
    const size_t tags_raw   = slab_slots * sizeof(uint32_t);
    g.total_slots = total_slots;
    g.n_slabs     = n_slabs;
    g.slab_slots  = slab_slots;
    g.slab_shift  = (size_t) __builtin_ctzll((unsigned long long) slab_slots);
    g.slab_mask   = slab_slots - 1;
    g.total_mask  = total_slots - 1;
    g.data_bytes  = pad_up(data_raw, align);
    g.tags_bytes  = pad_up(tags_raw, align);
    g.slab_bytes  = g.data_bytes + g.tags_bytes;
    g.total_bytes = g.n_slabs * g.slab_bytes;
    return g;
}

// Auto-size target slot count from free anonymous CMM while reserving >= 10 GiB headroom.
static inline size_t auto_target_slots(size_t free_cmm_bytes) {
    if (free_cmm_bytes >= (size_t) 31 << 30) {
        return (size_t) 1 << 26;  // 32 slabs = 20.250 GiB
    }
    if (free_cmm_bytes >= (size_t) 20 << 30) {
        return (size_t) 1 << 25;  // 16 slabs = 10.125 GiB
    }
    if (free_cmm_bytes >= (size_t) 12 << 30) {
        return (size_t) 1 << 24;  //  8 slabs =  5.0625 GiB
    }
    return 0;
}

// Largest power-of-two slot count in [PLE_CMM_MIN_SLOTS, PLE_CMM_MAX_SLOTS] fitting cap_bytes.
static inline size_t cap_target_slots(size_t cap_bytes, int ple_row, size_t align = 64) {
    size_t best = 0;
    for (size_t s = PLE_CMM_MIN_SLOTS; s <= PLE_CMM_MAX_SLOTS; s <<= 1) {
        const ple_slab_geom g = compute_geom(s, ple_row, align);
        if (g.total_bytes <= cap_bytes) {
            best = s;
        } else {
            break;
        }
    }
    return best;
}

static inline void slab_lookup(uint32_t row_id, size_t total_mask, size_t slab_shift, size_t slab_mask,
                               size_t & h_out, size_t & slab_idx_out, size_t & off_out) {
    const size_t h = (size_t) ple_row_hash(row_id) & total_mask;
    h_out          = h;
    slab_idx_out   = h >> slab_shift;
    off_out        = h & slab_mask;
}

}  // namespace q38f_ple
}  // namespace axera

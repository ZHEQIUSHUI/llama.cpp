#include "qwen4exp_state.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace axera {
namespace qwen4exp_state {
namespace {

struct layer_count {
    const char * name;
    int          layers;
};

constexpr std::array<layer_count, 6> layer_counts = { {
    { "qsa_cache", 12 },
    { "qsa_raw", 12 },
    { "qsa_pooled", 12 },
    { "gdn_state", 36 },
    { "gdn_conv", 36 },
    { "ple_state", 1 },
} };

}  // namespace

int layers(const std::string & name) {
    for (const layer_count & lc : layer_counts) {
        if (name == lc.name) {
            return lc.layers;
        }
    }
    return 0;
}

void reset(void * p, size_t bytes, const range_ops & ops) {
    if (ops.invalidate) {
        ops.invalidate(p, bytes);
    }
    std::memset(p, 0, bytes);
    if (ops.flush) {
        ops.flush(p, bytes);
    }
}

void copy_prefill_to_decode(const extent & e, void * pre, void * dec, bool invalidate_prefill,
                            const range_ops & ops) {
    if (e.layers <= 0) {
        throw std::invalid_argument("state " + e.name + " has no layer count");
    }
    const size_t n_layers = (size_t) e.layers;
    if (e.pre_bytes % n_layers || e.dec_bytes % n_layers) {
        throw std::invalid_argument("state " + e.name + " layer extents are not whole bytes");
    }
    if (invalidate_prefill && ops.invalidate) {
        ops.invalidate(pre, e.pre_bytes);
    }

    const size_t pb = e.pre_bytes / n_layers;
    const size_t db = e.dec_bytes / n_layers;
    const size_t copied = std::min(pb, db);
    for (size_t l = 0; l < n_layers; ++l) {
        uint8_t *       dst = (uint8_t *) dec + l * db;
        const uint8_t * src = (const uint8_t *) pre + l * pb;
        std::memcpy(dst, src, copied);
        if (copied < db) {
            std::memset(dst + copied, 0, db - copied);
        }
        if (ops.flush) {
            ops.flush(dst, db);
        }
    }
}

decode_scalars scalars(int64_t c0, int T) {
    decode_scalars s;
    s.prefix         = (int32_t) c0;
    s.kv_length      = (int32_t) (c0 + T);
    s.query_count    = (int32_t) T;
    s.cache_location[0] = (int32_t) (c0 / 256);
    s.cache_location[1] = (int32_t) (c0 % 256);
    s.cos_block_base = (int32_t) (c0 / 4);
    return s;
}

float state_active(int64_t c0) {
    return c0 == 0 ? 0.0f : 1.0f;
}

uint64_t fnv1a(const void * p, size_t bytes) {
    const uint8_t * q = (const uint8_t *) p;
    uint64_t        h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) {
        h = (h ^ q[i]) * 1099511628211ull;
    }
    return h;
}

}  // namespace qwen4exp_state
}  // namespace axera

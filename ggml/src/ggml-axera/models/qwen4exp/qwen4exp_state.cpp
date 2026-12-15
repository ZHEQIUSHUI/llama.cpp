#include "qwen4exp_state.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace axera {
namespace qwen4exp_state {
namespace {

void copy_layers(const extent & e, void * src, void * dst, size_t src_bytes, size_t dst_bytes,
                 bool invalidate_src, const range_ops & ops) {
    if (e.layers <= 0) {
        throw std::invalid_argument("state " + e.name + " has no layer count");
    }
    const size_t n_layers = (size_t) e.layers;
    if (src_bytes % n_layers || dst_bytes % n_layers) {
        throw std::invalid_argument("state " + e.name + " layer extents are not whole bytes");
    }
    if (invalidate_src && ops.invalidate) {
        ops.invalidate(src, src_bytes);
    }

    if (src_bytes == dst_bytes) {
        std::memcpy(dst, src, src_bytes);
        if (ops.flush) {
            ops.flush(dst, dst_bytes);
        }
        return;
    }

    const size_t sb = src_bytes / n_layers;
    const size_t db = dst_bytes / n_layers;
    const size_t copied = std::min(sb, db);
    for (size_t l = 0; l < n_layers; ++l) {
        uint8_t *       d = (uint8_t *) dst + l * db;
        const uint8_t * s = (const uint8_t *) src + l * sb;
        std::memcpy(d, s, copied);
        if (copied < db) {
            std::memset(d + copied, 0, db - copied);
        }
        if (ops.flush) {
            ops.flush(d, db);
        }
    }
}

}  // namespace

int layers(const std::string & name, const layout & model) {
    if (name == "qsa_cache" || name == "qsa_raw" || name == "qsa_pooled") {
        return model.qsa;
    }
    if (name == "gdn_state" || name == "gdn_conv") {
        return model.gdn;
    }
    if (name == "ple_state" || name == "qsa_index_cache" || name == "qsa_raw_tail") {
        return 1;
    }
    return 0;
}

bool shareable_state(const std::map<std::string, size_t> & prefill,
                     const std::map<std::string, size_t> & decode) {
    return !prefill.empty() && prefill == decode;
}

size_t qsa_prefix_bytes(const std::string & name, size_t bank_bytes, int layers, int pages,
                        int64_t cells) {
    if (layers <= 0 || pages <= 0 || cells < 0 || bank_bytes % (size_t) layers) {
        throw std::invalid_argument("invalid QSA extent");
    }
    const size_t layer_bytes = bank_bytes / (size_t) layers;
    auto round_up = [](int64_t n, int64_t d) { return (n + d - 1) / d; };
    if (name == "qsa_cache") {
        if (layer_bytes % (size_t) pages) {
            throw std::invalid_argument("qsa_cache layer is not a whole number of pages");
        }
        const size_t page_bytes = layer_bytes / (size_t) pages;
        const int64_t used_pages = std::min<int64_t>(pages, round_up(cells, 256));
        return page_bytes * (size_t) used_pages;
    }
    constexpr size_t row_bytes = 128 * sizeof(uint16_t);
    if (name == "qsa_raw") {
        if (layer_bytes % row_bytes) {
            throw std::invalid_argument("qsa_raw layer is not a whole number of rows");
        }
        const int64_t rows = (int64_t) (layer_bytes / row_bytes);
        const int64_t used_rows = std::min<int64_t>(rows, 4 * round_up(cells, 4) + 4);
        return (size_t) used_rows * row_bytes;
    }
    if (name == "qsa_pooled") {
        if (layer_bytes % row_bytes) {
            throw std::invalid_argument("qsa_pooled layer is not a whole number of rows");
        }
        const int64_t rows = (int64_t) (layer_bytes / row_bytes);
        const int64_t used_rows = std::min<int64_t>(rows, round_up(cells, 4));
        return (size_t) used_rows * row_bytes;
    }
    throw std::invalid_argument("not a QSA state bank: " + name);
}

size_t qsa_reset_bytes(const std::string & name, size_t bank_bytes, int layers, int pages,
                       int64_t cells) {
    const size_t used = qsa_prefix_bytes(name, bank_bytes, layers, pages, cells);
    if (name != "qsa_pooled") {
        return used;
    }
    return bank_bytes / (size_t) layers;
}

size_t qsa_paged_prefix_bytes(size_t bank_bytes, int pages, int64_t cells) {
    if (pages <= 0 || cells < 0 || bank_bytes % (size_t) pages) {
        throw std::invalid_argument("invalid paged QSA extent");
    }
    const size_t page_bytes = bank_bytes / (size_t) pages;
    const int64_t used_pages = std::min<int64_t>(pages, (cells + 255) / 256);
    return page_bytes * (size_t) used_pages;
}

void qsa_paged_active_tail_slice(size_t bank_bytes, int pages, int64_t cell,
                                 size_t & byte_offset, size_t & used_bytes) {
    if (pages <= 0 || cell < 0 || bank_bytes % (size_t) pages) {
        throw std::invalid_argument("invalid paged QSA tail extent");
    }
    const size_t page_bytes = bank_bytes / (size_t) pages;
    const int64_t page = cell / 256;
    if (page >= pages) {
        byte_offset = 0;
        used_bytes  = 0;
        return;
    }
    byte_offset = (size_t) page * page_bytes;
    used_bytes  = page_bytes;
}

void reset(void * p, size_t bytes, const range_ops & ops, bool invalidate) {
    if (invalidate && ops.invalidate) {
        ops.invalidate(p, bytes);
    }
    std::memset(p, 0, bytes);
    if (ops.flush) {
        ops.flush(p, bytes);
    }
}

void copy_prefill_to_decode(const extent & e, void * pre, void * dec, bool invalidate_prefill,
                            const range_ops & ops) {
    copy_layers(e, pre, dec, e.pre_bytes, e.dec_bytes, invalidate_prefill, ops);
}

void copy_decode_to_prefill(const extent & e, void * dec, void * pre, bool invalidate_decode,
                            const range_ops & ops) {
    copy_layers(e, dec, pre, e.dec_bytes, e.pre_bytes, invalidate_decode, ops);
}

std::vector<batch_part> plan_batch(int64_t c0, int rows, bool tail_prefill,
                                   bool leading_partial_prefill) {
    constexpr int page_rows = 256;
    constexpr int alignment = 256;
    static_assert(page_rows % alignment == 0, "prefill pages must be page aligned");
    if (c0 < 0 || rows <= 0) {
        throw std::invalid_argument("batch position and row count must be positive");
    }

    std::vector<batch_part> out;
    int64_t pos = c0;
    const int64_t end = c0 + rows;
    auto push = [&out](batch_part_kind kind, int64_t start, int64_t count) {
        if (count <= 0) {
            return;
        }
        if (kind == batch_part_kind::decode && !out.empty() && out.back().kind == kind &&
            out.back().start + out.back().rows == start) {
            out.back().rows += (int) count;
        } else {
            out.push_back({ kind, start, (int) count });
        }
    };

    if (pos % alignment != 0) {
        const int64_t next = pos + (alignment - pos % alignment);
        const int64_t count = std::min(end, next) - pos;
        // A single-token batch is cheaper through decode; a real append can
        // finish the current page in prefill form because the live state is
        // already at ``pos`` and cache_location carries the row offset.
        const bool partial = leading_partial_prefill && count > 1;
        push(partial ? batch_part_kind::prefill : batch_part_kind::decode, pos, count);
        pos = std::min(end, next);
    }
    if (tail_prefill && end - pos > 1) {
        push(batch_part_kind::prefill, pos, end - pos);
        return out;
    }
    while (end - pos >= page_rows) {
        push(batch_part_kind::prefill, pos, page_rows);
        pos += page_rows;
    }
    push(batch_part_kind::decode, pos, end - pos);
    return out;
}

decode_scalars scalars(int64_t c0, int T, int index_compress) {
    if (index_compress <= 0) {
        throw std::invalid_argument("index_compress must be positive");
    }
    decode_scalars s;
    s.prefix         = (int32_t) c0;
    s.kv_length      = (int32_t) (c0 + T);
    s.query_count    = (int32_t) T;
    s.cache_location[0] = (int32_t) (c0 / 256);
    s.cache_location[1] = (int32_t) (c0 % 256);
    s.cos_block_base = (int32_t) (c0 / index_compress);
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

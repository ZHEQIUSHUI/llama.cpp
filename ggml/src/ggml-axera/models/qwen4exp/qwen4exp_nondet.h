// Compare two runs of the same host prefill.  The diagnostic reports the first
// differing element and row, plus finite-value cosine and max absolute error.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace axera {
namespace qwen4exp_nondet {

struct result {
    bool   different = false;
    size_t first = 0;
    size_t last = 0;
    size_t first_row = 0;
    size_t last_row = 0;
    size_t nonfinite_a = 0;
    size_t nonfinite_b = 0;
    double cos = 1.0;
    double max_abs = 0.0;
    double absmax_a = 0.0;
    double absmax_b = 0.0;
};

inline void finish(result & r, size_t n, size_t row_elems) {
    if (n == 0) {
        return;
    }
    const size_t rows = row_elems ? row_elems : n;
    r.first_row = r.first / rows;
    r.last_row = r.last / rows;
    if (r.nonfinite_a || r.nonfinite_b) {
        r.cos = std::nan("");
    }
}

inline result compare_f32(const float * a, const float * b, size_t n, size_t row_elems) {
    result r;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(a + i, b + i, sizeof(float)) != 0) {
            if (!r.different) {
                r.first = i;
                r.different = true;
            }
            r.last = i;
        }
        const double x = a[i];
        const double y = b[i];
        const bool fx = std::isfinite(x);
        const bool fy = std::isfinite(y);
        if (!fx) ++r.nonfinite_a;
        if (!fy) ++r.nonfinite_b;
        if (!fx || !fy) {
            continue;
        }
        dot += x * y;
        na += x * x;
        nb += y * y;
        r.max_abs = std::max(r.max_abs, std::abs(x - y));
        r.absmax_a = std::max(r.absmax_a, std::abs(x));
        r.absmax_b = std::max(r.absmax_b, std::abs(y));
    }
    if (na > 0.0 && nb > 0.0) {
        r.cos = dot / std::sqrt(na * nb);
    } else if (r.different) {
        r.cos = std::nan("");
    }
    finish(r, n, row_elems);
    return r;
}

inline result compare_bf16(const uint16_t * a, const uint16_t * b, size_t n, size_t row_elems) {
    result r;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (!r.different) {
                r.first = i;
                r.different = true;
            }
            r.last = i;
        }
        const uint32_t ua = (uint32_t) a[i] << 16;
        const uint32_t ub = (uint32_t) b[i] << 16;
        float fa, fb;
        std::memcpy(&fa, &ua, sizeof(fa));
        std::memcpy(&fb, &ub, sizeof(fb));
        const double x = fa;
        const double y = fb;
        const bool fx = std::isfinite(x);
        const bool fy = std::isfinite(y);
        if (!fx) ++r.nonfinite_a;
        if (!fy) ++r.nonfinite_b;
        if (!fx || !fy) {
            continue;
        }
        dot += x * y;
        na += x * x;
        nb += y * y;
        r.max_abs = std::max(r.max_abs, std::abs(x - y));
        r.absmax_a = std::max(r.absmax_a, std::abs(x));
        r.absmax_b = std::max(r.absmax_b, std::abs(y));
    }
    if (na > 0.0 && nb > 0.0) {
        r.cos = dot / std::sqrt(na * nb);
    } else if (r.different) {
        r.cos = std::nan("");
    }
    finish(r, n, row_elems);
    return r;
}

inline result compare_encoded(const uint8_t * a, const uint8_t * b, size_t bytes, bool bf16,
                              size_t row_elems) {
    const size_t elem = bf16 ? 2 : 4;
    const size_t n = bytes / elem;
    if (bf16) {
        return compare_bf16((const uint16_t *) a, (const uint16_t *) b, n, row_elems);
    }
    return compare_f32((const float *) a, (const float *) b, n, row_elems);
}

}  // namespace qwen4exp_nondet
}  // namespace axera

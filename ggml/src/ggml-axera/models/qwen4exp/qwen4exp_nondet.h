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
    double first_a = 0.0;
    double first_b = 0.0;
};

// Which tensors a layer-first visit actually writes.  A mixer step reads
// res_in and writes res_mid plus its four HC auxiliaries; the trailing MoE
// step writes res_out.  Reading res_out at the mixer step used to compare a
// buffer that neither run had written yet, which is what produced the bogus
// first=0/res_out cos=0.2 report on the board.
enum class visit_kind { mixer, moe, ple, head };

inline bool captures(visit_kind kind, const char * role) {
    switch (kind) {
        case visit_kind::mixer:
            return std::strcmp(role, "res_in") == 0 || std::strcmp(role, "res_mid") == 0 ||
                   std::strcmp(role, "mixed_attn") == 0 || std::strcmp(role, "injection_attn") == 0 ||
                   std::strcmp(role, "mixed_ffn") == 0 || std::strcmp(role, "injection_ffn") == 0;
        case visit_kind::moe:
            return std::strcmp(role, "res_out") == 0 || std::strcmp(role, "moe_out") == 0;
        case visit_kind::ple:
            return std::strcmp(role, "res_out_ple") == 0;
        case visit_kind::head:
            return std::strcmp(role, "head_logits") == 0;
    }
    return false;
}

// FNV-1a for the per-run input/state fingerprints.  Two replay runs with the
// same token, position, embedding and PLE hashes have equivalent host inputs.
inline uint64_t fnv1a(const void * data, size_t bytes, uint64_t h = 1469598103934665603ull) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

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
                r.first_a = a[i];
                r.first_b = b[i];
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
        if (r.different && r.first == i) {
            r.first_a = fa;
            r.first_b = fb;
        }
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

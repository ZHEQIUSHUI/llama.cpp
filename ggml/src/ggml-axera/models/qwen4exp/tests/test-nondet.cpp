#include "qwen4exp_nondet.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using axera::qwen4exp_nondet::compare_bf16;
using axera::qwen4exp_nondet::compare_f32;

static void expect(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

int main() {
    std::vector<float> a = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f };
    auto same = compare_f32(a.data(), a.data(), a.size(), 3);
    expect(!same.different && same.cos == 1.0 && same.max_abs == 0.0, "identical arrays differ");

    std::vector<float> b = a;
    b[4] = 8.0f;
    auto diff = compare_f32(a.data(), b.data(), a.size(), 3);
    expect(diff.different, "changed element was not detected");
    expect(diff.first == 4 && diff.last == 4, "first/last element index");
    expect(diff.first_row == 1 && diff.last_row == 1, "first/last row index");
    expect(diff.max_abs == 3.0, "max_abs");
    expect(diff.cos > 0.97 && diff.cos < 1.0, "cosine range");

    std::vector<float> zero = { 0.0f };
    std::vector<float> negzero = { -0.0f };
    auto signed_zero = compare_f32(zero.data(), negzero.data(), 1, 1);
    expect(signed_zero.different, "-0.0 vs 0.0 is not bit-identical");
    expect(signed_zero.max_abs == 0.0, "signed zero absolute error");

    const uint16_t bf_a[4] = { 0x3f80, 0x4000, 0x4040, 0x4080 };
    uint16_t bf_b[4];
    std::memcpy(bf_b, bf_a, sizeof(bf_a));
    auto bf_same = compare_bf16(bf_a, bf_b, 4, 2);
    expect(!bf_same.different, "identical BF16 arrays differ");
    bf_b[3] = 0x4081;
    auto bf_diff = compare_bf16(bf_a, bf_b, 4, 2);
    expect(bf_diff.different && bf_diff.first == 3 && bf_diff.first_row == 1,
           "BF16 difference position");
    expect(bf_diff.max_abs > 0.0 && bf_diff.cos < 1.0, "BF16 difference statistics");

    std::printf("ok: NONDET first-element/row, signed-zero, cosine and BF16 comparison\n");
    return 0;
}

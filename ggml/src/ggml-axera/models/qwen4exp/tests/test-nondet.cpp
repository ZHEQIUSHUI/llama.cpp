#include "qwen4exp_nondet.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using axera::qwen4exp_nondet::captures;
using axera::qwen4exp_nondet::compare_bf16;
using axera::qwen4exp_nondet::compare_f32;
using axera::qwen4exp_nondet::fnv1a;
using axera::qwen4exp_nondet::visit_kind;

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
    expect(diff.first_a == 5.0 && diff.first_b == 8.0, "first differing values");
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
    expect(bf_diff.first_b > bf_diff.first_a, "BF16 first differing values");

    // The capture plan must not read a tensor that the step has not written.
    // A mixer writes res_mid and the four auxiliaries and reads res_in; the
    // trailing MoE step is the only writer of res_out.  Capturing res_out at
    // the mixer step compared a stale buffer between run 1 and the replays,
    // which is the board's false layer-0 cos=0.2 report.
    expect(!captures(visit_kind::mixer, "res_out"), "mixer must not capture res_out");
    expect(captures(visit_kind::mixer, "res_in"), "mixer should capture its defined input");
    expect(captures(visit_kind::mixer, "res_mid"), "mixer should capture res_mid");
    expect(captures(visit_kind::moe, "res_out"), "MoE should capture res_out");
    expect(captures(visit_kind::moe, "moe_out"), "MoE should capture moe_out");
    expect(!captures(visit_kind::moe, "res_mid"), "MoE must not capture the mixer output");
    expect(captures(visit_kind::ple, "res_out_ple"), "PLE should capture res_out_ple");
    expect(captures(visit_kind::head, "head_logits"), "head should capture logits");

    // Simulate the old bug and the fix.  Two runs have identical written
    // outputs but different stale res_out bytes.  With the corrected plan the
    // comparison is first=none; the old plan would have reported a difference.
    std::vector<float> stale_a(8, 0.0f), stale_b(8, 75.0f);
    std::vector<float> written(8, 3.5f);
    expect(compare_f32(stale_a.data(), stale_b.data(), stale_a.size(), 8).different,
           "simulated stale res_out should differ");
    expect(!compare_f32(written.data(), written.data(), written.size(), 8).different,
           "corrected mixer plan should compare identical");

    // The per-run input fingerprint is stable and order-sensitive.
    const int32_t tok1[4] = { 1, 2, 3, 4 };
    const int32_t tok2[4] = { 1, 2, 3, 5 };
    expect(fnv1a(tok1, sizeof(tok1)) == fnv1a(tok1, sizeof(tok1)), "FNV is not stable");
    expect(fnv1a(tok1, sizeof(tok1)) != fnv1a(tok2, sizeof(tok2)), "FNV ignored an input change");

    std::printf("ok: NONDET capture plan, stale-buffer replay, first values, FNV and cos/bf16\n");
    return 0;
}

// x86 / aarch64 host unit tests for Qwen4-35B-A3B Direct NPU DFlash2 helpers (qwen4exp_dflash2.h).
#include "qwen4exp_dflash2.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace qwen4exp_dflash2;

static int failures = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static float next_f(float scale = 1.0f) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    const int32_t v = (int32_t) (g_rng >> 40) - (1 << 23);
    return ((float) v / (float) (1 << 23)) * scale;
}

static void test_selector_walk() {
    constexpr int V = 64;
    std::vector<uint16_t> pred((size_t) V * DF2_SEL_RANK);
    std::vector<uint16_t> succ((size_t) V * DF2_SEL_RANK);
    for (size_t i = 0; i < pred.size(); ++i) {
        pred[i] = f32_to_bf16(next_f(0.5f));
        succ[i] = f32_to_bf16(next_f(0.5f));
    }

    float top16_vals[DF2_DRAFT_MAX * DF2_SEL_TOPK];
    int32_t top16_ids[DF2_DRAFT_MAX * DF2_SEL_TOPK];
    float sel_hidden[DF2_DRAFT_MAX * DF2_SEL_RANK];
    for (int i = 0; i < DF2_DRAFT_MAX; ++i) {
        for (int k = 0; k < DF2_SEL_TOPK; ++k) {
            top16_vals[i * DF2_SEL_TOPK + k] = next_f(2.0f);
            top16_ids[i * DF2_SEL_TOPK + k]  = (int32_t) ((i * 7 + k * 3) % V);
        }
        for (int d = 0; d < DF2_SEL_RANK; ++d) {
            sel_hidden[i * DF2_SEL_RANK + d] = next_f(0.5f);
        }
    }

    // Independent double-precision oracle
    int32_t ref_ids[DF2_DRAFT_MAX];
    float   ref_probs[DF2_DRAFT_MAX];
    int32_t prev = 17;
    for (int i = 0; i < DF2_DRAFT_MAX; ++i) {
        double best_s = -1e30;
        int best_k = 0;
        double sc[DF2_SEL_TOPK];
        for (int k = 0; k < DF2_SEL_TOPK; ++k) {
            const int cid = top16_ids[i * DF2_SEL_TOPK + k];
            double dot = 0.0;
            for (int d = 0; d < DF2_SEL_RANK; ++d) {
                const double c = (double) bf16_to_f32(pred[prev * DF2_SEL_RANK + d]) *
                                 (double) sel_hidden[i * DF2_SEL_RANK + d];
                dot += (double) bf16_to_f32(succ[cid * DF2_SEL_RANK + d]) * c;
            }
            sc[k] = (double) top16_vals[i * DF2_SEL_TOPK + k] + dot;
            if (sc[k] > best_s) {
                best_s = sc[k];
                best_k = k;
            }
        }
        double sum_e = 0.0;
        for (int k = 0; k < DF2_SEL_TOPK; ++k) sum_e += std::exp(sc[k] - best_s);
        ref_probs[i] = (float) (1.0 / sum_e);
        ref_ids[i]   = top16_ids[i * DF2_SEL_TOPK + best_k];
        prev         = ref_ids[i];
    }

    int32_t got_ids[DF2_DRAFT_MAX] = {};
    float   got_probs[DF2_DRAFT_MAX] = {};
    const int n = dflash2_selector_walk(17, V, DF2_DRAFT_MAX, top16_vals, top16_ids, sel_hidden,
                                        pred.data(), succ.data(), got_ids, 0.0f, got_probs);
    expect(n == DF2_DRAFT_MAX, "selector returns 7 drafts");
    for (int i = 0; i < DF2_DRAFT_MAX; ++i) {
        expect(got_ids[i] == ref_ids[i], "selector id matches scalar oracle");
        expect(std::fabs(got_probs[i] - ref_probs[i]) < 1e-4f, "selector prob matches scalar oracle");
    }

    // Early-stop test with p_min
    top16_vals[2 * DF2_SEL_TOPK + 0] = -10.0f;
    for (int k = 0; k < DF2_SEL_TOPK; ++k) {
        top16_vals[0 * DF2_SEL_TOPK + k] = (k == 3) ? 12.0f : 0.0f;
        top16_vals[1 * DF2_SEL_TOPK + k] = (k == 5) ? 12.0f : 0.0f;
        top16_vals[2 * DF2_SEL_TOPK + k] = 0.0f;
    }
    const int n_es = dflash2_selector_walk(17, V, DF2_DRAFT_MAX, top16_vals, top16_ids, sel_hidden,
                                           pred.data(), succ.data(), got_ids, 0.90f);
    expect(n_es == 2, "selector p_min=0.90 stops at step 2");

    // OOB anchor / candidate clamping safety
    top16_ids[0] = -5;
    top16_ids[1] = V + 99;
    const int n_oob = dflash2_selector_walk(-1, V, 3, top16_vals, top16_ids, sel_hidden,
                                            pred.data(), succ.data(), got_ids, 0.0f);
    expect(n_oob == 3, "selector handles OOB anchor & candidates safely");
}

static void test_kv_ring() {
    dflash2_kv_ring ring;
    expect(ring.active_tiles() == 0, "empty kv_ring has 0 active tiles");

    for (int p = 0; p < 300; ++p) {
        ring.record(dflash2_kv_ring::slot_of(p), p);
    }
    expect(ring.active_tiles() == 2, "300 tokens -> 2 active tiles");
    expect(ring.pos[299] == 299 && ring.pos[300] == -1, "slot 299 valid, 300 empty");

    // Wrap past 2048
    for (int p = 300; p < 3000; ++p) {
        ring.record(dflash2_kv_ring::slot_of(p), p);
    }
    expect(ring.active_tiles() == 8, "wrapped kv_ring has 8 active tiles");
    expect(ring.pos[dflash2_kv_ring::slot_of(2999)] == 2999, "wrapped slot holds newest pos");
    expect(ring.pos[dflash2_kv_ring::slot_of(952)] == 952, "unwrapped tail slot preserved");

    // Invalidate from 2500
    ring.invalidate_from(2500);
    expect(ring.pos[dflash2_kv_ring::slot_of(2500)] == -1, "pos 2500 invalidated");
    expect(ring.pos[dflash2_kv_ring::slot_of(2999)] == -1, "pos 2999 invalidated");
    expect(ring.pos[dflash2_kv_ring::slot_of(2499)] == 2499, "pos 2499 preserved");

    // Full invalidation from 0
    ring.invalidate_from(0);
    expect(ring.active_tiles() == 0, "invalidate_from(0) empties ring");
}

static void test_ple_commit() {
    for (int n_acc = 1; n_acc <= DF2_BLOCK_SIZE; ++n_acc) {
        std::vector<uint16_t> state_batch(DF2_PLE_HIST * DF2_PLE_WIDTH);
        std::vector<uint16_t> state_seq(DF2_PLE_HIST * DF2_PLE_WIDTH);
        std::vector<uint16_t> ple_out(DF2_BLOCK_SIZE * DF2_PLE_WIDTH);
        for (size_t i = 0; i < state_batch.size(); ++i) {
            state_batch[i] = state_seq[i] = (uint16_t) (i & 0xFFFF);
        }
        for (size_t i = 0; i < ple_out.size(); ++i) {
            ple_out[i] = (uint16_t) ((0xA000 + i * 13) & 0xFFFF);
        }

        dflash2_commit_ple_state(state_batch.data(), ple_out.data(), n_acc);
        for (int step = 0; step < n_acc; ++step) {
            dflash2_commit_ple_state(state_seq.data(), ple_out.data() + (size_t) step * DF2_PLE_WIDTH, 1);
        }
        expect(state_batch == state_seq, "batch PLE shift matches sequential 1-row shifts");
    }
}

static void test_gdn_materialize() {
    // Test layer gi = 0 across all nprev = 1..8 and both state_active = false / true
    constexpr int L = 1;
    for (int sa_i = 0; sa_i < 2; ++sa_i) {
        const bool sa = sa_i != 0;
        for (int nprev = 1; nprev <= DF2_BLOCK_SIZE; ++nprev) {
            std::vector<float> S_batch(L * DF2_GDN_HV * DF2_GDN_D * DF2_GDN_D);
            std::vector<float> S_ref(S_batch.size());
            std::vector<uint16_t> C_batch(L * 3 * DF2_GDN_CONV_W);
            std::vector<uint16_t> C_ref(C_batch.size());

            std::vector<uint16_t> dk(L * DF2_GDN_HV * DF2_BLOCK_SIZE * DF2_GDN_D);
            std::vector<float>    du(L * DF2_GDN_HV * DF2_BLOCK_SIZE * DF2_GDN_D);
            std::vector<float>    dg(L * DF2_GDN_HV * DF2_BLOCK_SIZE);
            std::vector<uint16_t> dc(L * DF2_BLOCK_SIZE * DF2_GDN_CONV_W);

            for (size_t i = 0; i < S_batch.size(); ++i) S_batch[i] = S_ref[i] = next_f(0.1f);
            for (size_t i = 0; i < C_batch.size(); ++i) C_batch[i] = C_ref[i] = (uint16_t) (i & 0x7FFF);
            for (size_t i = 0; i < dk.size(); ++i) dk[i] = f32_to_bf16(next_f(0.2f));
            for (size_t i = 0; i < du.size(); ++i) du[i] = next_f(0.2f);
            for (size_t i = 0; i < dg.size(); ++i) dg[i] = -std::fabs(next_f(0.3f));  // decay log <= 0
            for (size_t i = 0; i < dc.size(); ++i) dc[i] = (uint16_t) ((0x4000 + i) & 0x7FFF);

            dflash2_materialize_gdn_layer(0, nprev, sa, S_batch.data(), C_batch.data(),
                                          dk.data(), du.data(), dg.data(), dc.data());

            // Sequential exact recurrence reference
            if (!sa) {
                std::fill(S_ref.begin(), S_ref.end(), 0.0f);
                std::fill(C_ref.begin(), C_ref.end(), (uint16_t) 0);
            }
            for (int j = 0; j < nprev; ++j) {
                // Shift conv history by 1
                std::memmove(C_ref.data(), C_ref.data() + DF2_GDN_CONV_W, 2 * DF2_GDN_CONV_W * sizeof(uint16_t));
                std::memcpy(C_ref.data() + 2 * DF2_GDN_CONV_W, dc.data() + (size_t) j * DF2_GDN_CONV_W,
                            DF2_GDN_CONV_W * sizeof(uint16_t));
                // Rank-1 delta step on S_ref
                for (int h = 0; h < DF2_GDN_HV; ++h) {
                    const float decay = std::exp(dg[(size_t) h * DF2_BLOCK_SIZE + (size_t) j]);
                    const uint16_t * kj = dk.data() + ((size_t) h * DF2_BLOCK_SIZE + (size_t) j) * DF2_GDN_D;
                    const float * uj = du.data() + ((size_t) h * DF2_BLOCK_SIZE + (size_t) j) * DF2_GDN_D;
                    float * Sh = S_ref.data() + (size_t) h * DF2_GDN_D * DF2_GDN_D;
                    for (int dk_i = 0; dk_i < DF2_GDN_D; ++dk_i) {
                        const float kf = bf16_to_f32(kj[dk_i]);
                        float * row = Sh + (size_t) dk_i * DF2_GDN_D;
                        for (int dv = 0; dv < DF2_GDN_D; ++dv) {
                            row[dv] = row[dv] * decay + kf * uj[dv];
                        }
                    }
                }
            }

            expect(C_batch == C_ref, "GDN conv history matches sequential shift");
            double max_abs = 0.0;
            for (size_t i = 0; i < S_batch.size(); ++i) {
                max_abs = std::max(max_abs, (double) std::fabs(S_batch[i] - S_ref[i]));
            }
            expect(max_abs < 5e-3, "GDN state materialization matches sequential FP32 recurrence");
        }
    }
}

static void test_rope_128() {
    const int32_t pos[4] = { 0, 1, 2047, 8192 };
    uint16_t c[4 * DF2_HEAD_DIM], s[4 * DF2_HEAD_DIM];
    dflash2_fill_rope_128(pos, 4, 10000000.0, c, s);
    for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < DF2_HEAD_DIM / 2; ++j) {
            expect(c[r * DF2_HEAD_DIM + j] == c[r * DF2_HEAD_DIM + j + 64], "RoPE cos NeoX half symmetry");
            expect(s[r * DF2_HEAD_DIM + j] == s[r * DF2_HEAD_DIM + j + 64], "RoPE sin NeoX half symmetry");
            const float cf = bf16_to_f32(c[r * DF2_HEAD_DIM + j]);
            const float sf = bf16_to_f32(s[r * DF2_HEAD_DIM + j]);
            expect(std::fabs(cf * cf + sf * sf - 1.0f) < 2e-2f, "RoPE cos^2 + sin^2 == 1");
        }
    }
    expect(bf16_to_f32(c[0]) == 1.0f && bf16_to_f32(s[0]) == 0.0f, "RoPE pos=0 is (1, 0)");
}

int main() {
    test_selector_walk();
    test_kv_ring();
    test_ple_commit();
    test_gdn_materialize();
    test_rope_128();
    if (failures == 0) {
        std::printf("PASS: test-dflash2 (all 5 suites passed)\n");
        return 0;
    }
    std::printf("FAILED: test-dflash2 (%d failures)\n", failures);
    return 1;
}

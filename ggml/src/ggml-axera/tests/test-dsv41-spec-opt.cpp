#include "../models/deepseek_v4_1_flash/dsv41_spec_opt.h"

#include <cassert>
#include <cstdio>

using namespace axera;

static void test_beam_beats_greedy_on_tie() {
    dsv41_mtp_beam_state st_beam;
    st_beam.init(/*anchor=*/5);

    dsv41_mtp_beam_rank_slot shm[4][DSV41_MTP_BEAM_WIDTH]{};
    float   s0_r0[4] = { 10.05f, 0.0f, 0.0f, 0.0f };
    int32_t g0_r0[4] = { 10, 11, 12, 13 };
    float   s0_r1[4] = { 10.00f, 0.0f, 0.0f, 0.0f };
    int32_t g0_r1[4] = { 20, 21, 22, 23 };
    dsv41_beam_local_topk(s0_r0, g0_r0, 4, DSV41_MTP_BEAM_WIDTH, 0, shm[0][0]);
    dsv41_beam_local_topk(s0_r1, g0_r1, 4, DSV41_MTP_BEAM_WIDTH, 16, shm[1][0]);
    dsv41_beam_step_reduce(st_beam, 0, DSV41_MTP_BEAM_WIDTH, 2, 128, shm);
    assert(st_beam.n_beams == 4 && st_beam.beams[0].toks[0] == 10 && st_beam.beams[1].toks[0] == 20);

    for (int pb = 0; pb < st_beam.n_beams; ++pb) {
        if (st_beam.beams[pb].prev_tok == 20) {
            float sr0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float sr1[4] = { 0.0f, 12.0f, 0.0f, 0.0f };
            dsv41_beam_local_topk(sr0, g0_r0, 4, DSV41_MTP_BEAM_WIDTH, 0, shm[0][pb]);
            dsv41_beam_local_topk(sr1, g0_r1, 4, DSV41_MTP_BEAM_WIDTH, 16, shm[1][pb]);
        } else {
            float flat[4] = { 5.0f, 5.0f, 5.0f, 5.0f };
            dsv41_beam_local_topk(flat, g0_r0, 4, DSV41_MTP_BEAM_WIDTH, 0, shm[0][pb]);
            dsv41_beam_local_topk(flat, g0_r1, 4, DSV41_MTP_BEAM_WIDTH, 16, shm[1][pb]);
        }
    }
    dsv41_beam_step_reduce(st_beam, 1, DSV41_MTP_BEAM_WIDTH, 2, 128, shm);
    assert(st_beam.beams[0].toks[0] == 20 && st_beam.beams[0].toks[1] == 21 && st_beam.beams[0].exp_hits > 0.90f);
}

static void test_optimal_draft_k_buckets() {
    const float p_low[7]  = { 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f };
    const float p_mid5[7] = { 0.85f, 0.82f, 0.78f, 0.72f, 0.68f, 0.30f, 0.20f };
    const float p_high[7] = { 0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f, 0.80f };
    assert(dsv41_select_optimal_draft_k(p_low, 7, true) == 3);
    assert(dsv41_select_optimal_draft_k(p_mid5, 7, true) == 5);
    assert(dsv41_select_optimal_draft_k(p_high, 7, true) == 7);
    assert(dsv41_select_optimal_draft_k(p_mid5, 7, false) == 3);
}

int main() {
    test_beam_beats_greedy_on_tie();
    test_optimal_draft_k_buckets();
    std::printf("test-dsv41-spec-opt: ALL PASSED\n");
    return 0;
}

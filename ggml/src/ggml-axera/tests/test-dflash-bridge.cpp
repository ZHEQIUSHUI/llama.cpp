#include "../core/dflash_bridge.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace axera;

int main() {
    dflash_bridge_reset_for_test();
    assert(!dflash_bridge_zero_copy_taps());

    // Configure target layers and block size before draft/target ready.
    const int32_t lids[8] = { 1, 6, 11, 16, 21, 26, 31, 36 };
    dflash_bridge_configure(lids, 8, 8);
    assert(dflash_bridge_target_layer_ids().size() == 8);
    assert(dflash_bridge_block_size() == 8);
    assert(!dflash_bridge_zero_copy_taps());

    int    commit_calls = 0;
    bool   last_was_vtaps = false;
    int    last_n_rows = 0;
    int    last_row_beg = -1;
    int    last_pos0 = -1;
    int    seq_rm_calls = 0;
    int    last_seq_rm = -999;

    dflash_bridge_register_draft(
        [&](int32_t seq_id, const dflash_tap_cmm * vtaps, const uint16_t * staged, int32_t staged_rows,
            int32_t hidden, int32_t row_beg, int32_t n_rows, const int32_t * pos) -> bool {
            ++commit_calls;
            (void) seq_id;
            last_was_vtaps = (vtaps != nullptr);
            last_n_rows    = n_rows;
            last_row_beg   = row_beg;
            last_pos0      = pos[0];
            if (vtaps) {
                assert(vtaps->rows_stride == 8 && vtaps->hidden == 2048);
                return hidden == 2048;
            }
            assert(staged != nullptr && staged_rows == 6 && hidden == 4);
            assert(staged[0] == 100 && staged[4 * 4] == 104);
            return true;
        },
        [&](const dflash_tap_cmm & chunk, int32_t live, std::vector<uint16_t> & out) -> bool {
            out.resize((size_t) live * (size_t) chunk.hidden);
            const uint16_t base = (uint16_t) chunk.row0;
            for (int i = 0; i < live; ++i) {
                for (int j = 0; j < chunk.hidden; ++j) {
                    out[(size_t) i * (size_t) chunk.hidden + (size_t) j] = (uint16_t) (base + i);
                }
            }
            return true;
        },
        [&](int32_t seq_id, int32_t pos_from) { (void) seq_id;
            ++seq_rm_calls;
            last_seq_rm = pos_from;
        });

    assert(!dflash_bridge_zero_copy_taps());
    dflash_bridge_register_target(true);
    assert(!dflash_bridge_zero_copy_taps());
    dflash_bridge_set_fc_ready(true);
    assert(dflash_bridge_zero_copy_taps());

    // 1. Verify VTAPS zero-copy handoff
    int dummy = 42;
    dflash_bridge_begin_target_batch();
    dflash_tap_cmm vt{};
    vt.vir         = &dummy;
    vt.phy         = 0x100000;
    vt.bytes       = 294912;
    vt.tap_slots   = 9;
    vt.rows_stride = 8;
    vt.valid_rows  = 8;
    vt.row0        = 0;
    vt.hidden      = 2048;
    dflash_bridge_publish_vtaps(vt);
    const int32_t vpos[5] = { 128, 129, 130, 131, 132 };
    assert(dflash_bridge_commit_context(0, 5, vpos));
    assert(commit_calls == 1 && last_was_vtaps && last_n_rows == 5 && last_row_beg == 0 && last_pos0 == 128);

    // 2. Prefill chunked staging handoff (2 chunks: 4 rows + 2 rows = 6 rows)
    dflash_bridge_begin_target_batch();
    dflash_tap_cmm c1{};
    c1.vir    = &dummy;
    c1.row0   = 100;
    c1.hidden = 4;
    assert(dflash_bridge_stage_prefill_chunk(c1, 4));
    dflash_tap_cmm c2{};
    c2.vir    = &dummy;
    c2.row0   = 104;
    c2.hidden = 4;
    assert(dflash_bridge_stage_prefill_chunk(c2, 2));
    const int32_t ppos[6] = { 0, 1, 2, 3, 4, 5 };
    assert(dflash_bridge_commit_context(0, 6, ppos));
    assert(commit_calls == 2 && !last_was_vtaps && last_n_rows == 6 && last_pos0 == 0);

    // 3. Greedy NPU draft IDs publish & take
    assert(!dflash_bridge_greedy_draft());
    dflash_bridge_set_greedy_draft(true);
    assert(dflash_bridge_greedy_draft());
    const int32_t pub[7] = { 11, 22, 33, 44, 55, 66, 77 };
    dflash_bridge_publish_draft_ids(pub, 7);
    int32_t out[7] = {};
    assert(dflash_bridge_take_draft_ids(out, 7) == 7);
    for (int i = 0; i < 7; ++i) {
        assert(out[i] == pub[i]);
    }
    // Second take returns 0 (consumed)
    assert(dflash_bridge_take_draft_ids(out, 7) == 0);

    // 4. seq_rm synchronization (per-slot and wildcard seq_id = -1)
    dflash_bridge_seq_rm(0);
    assert(seq_rm_calls == 1 && last_seq_rm == 0);
    // Cleared vtaps/staged on pos_from == 0 -> commit returns false until next target batch
    assert(!dflash_bridge_commit_context(0, 1, ppos));

    dflash_bridge_begin_slot(0);
    dflash_bridge_publish_vtaps(vt, 0);
    dflash_bridge_begin_slot(2);
    dflash_bridge_publish_vtaps(vt, 2);
    dflash_bridge_seq_rm(0, -1);
    assert(seq_rm_calls == 2 && last_seq_rm == 0);
    assert(!dflash_bridge_commit_context(0, 1, ppos, 0));
    assert(!dflash_bridge_commit_context(0, 1, ppos, 2));

    // 5. Env escape hatch
    setenv("GGML_AXERA_DFLASH_NO_ZEROCOPY", "1", 1);
    assert(!dflash_bridge_zero_copy_taps());
    unsetenv("GGML_AXERA_DFLASH_NO_ZEROCOPY");
    assert(dflash_bridge_zero_copy_taps());

    // 6. Non-tail prefill tap skip & max_ctx_rows runtime flags (zero graph-topology change)
    assert(dflash_bridge_max_ctx_rows() == 0);
    dflash_bridge_set_max_ctx_rows(512);
    assert(dflash_bridge_max_ctx_rows() == 512);
    assert(!dflash_bridge_skip_prefill_taps());
    dflash_bridge_set_skip_prefill_taps(true);
    assert(dflash_bridge_skip_prefill_taps());
    dflash_bridge_set_skip_prefill_taps(false);
    assert(!dflash_bridge_skip_prefill_taps());
    dflash_bridge_set_skip_prefill_taps(true);
    dflash_bridge_reset_for_test();
    assert(!dflash_bridge_skip_prefill_taps());
    assert(dflash_bridge_max_ctx_rows() == 0);

    // 7. 8x4 / 8x8 multi-slot mode handshake
    assert(!dflash_bridge_has_8x4());
    assert(dflash_bridge_has_8x8() == 0);
    dflash_bridge_set_target_8x4(true);
    assert(!dflash_bridge_has_8x4());  // needs draft8x4 too
    dflash_bridge_set_draft_8x4(true);
    assert(dflash_bridge_has_8x4());
    dflash_bridge_set_target_8x8_mode(1);  // auto
    assert(dflash_bridge_has_8x8() == 0);  // needs draft8 too
    dflash_bridge_set_draft_8x8(true);
    assert(dflash_bridge_has_8x8() == 1);
    dflash_bridge_set_target_8x8_mode(2);  // force 8x8
    assert(dflash_bridge_has_8x8() == 2);
    dflash_bridge_set_target_8x8_mode(0);  // force 8x4
    assert(dflash_bridge_has_8x8() == 0);
    dflash_bridge_set_target_8x8_mode(1);
    dflash_bridge_unregister_draft();
    assert(!dflash_bridge_has_8x4());
    assert(dflash_bridge_has_8x8() == 0);

    // 8. 16-slot (s16: 16x4 / 16x8) multi-slot mode handshake & slot 0..15 lifecycle
    assert(!dflash_bridge_has_16x4());
    assert(dflash_bridge_has_16x8() == 0);
    dflash_bridge_set_target_16x4(true);
    assert(!dflash_bridge_has_16x4());  // needs draft16x4 too
    dflash_bridge_set_draft_16x4(true);
    assert(dflash_bridge_has_16x4());
    dflash_bridge_set_target_16x8_mode(1);  // auto
    assert(dflash_bridge_has_16x8() == 0);  // needs draft16x8 too
    dflash_bridge_set_draft_16x8(true);
    assert(dflash_bridge_has_16x8() == 1);
    dflash_bridge_set_target_16x8_mode(2);  // force 16x8
    assert(dflash_bridge_has_16x8() == 2);
    dflash_bridge_set_target_16x8_mode(0);  // force 16x4
    assert(dflash_bridge_has_16x8() == 0);
    dflash_bridge_set_target_16x8_mode(1);
    // Publish and clear across all 16 slots (including high slots 8..15)
    for (int32_t s = 0; s < 16; ++s) {
        dflash_bridge_begin_slot(s);
        dflash_bridge_publish_vtaps(vt, s);
    }
    dflash_bridge_seq_rm(0, -1);
    for (int32_t s = 0; s < 16; ++s) {
        assert(!dflash_bridge_commit_context(0, 1, ppos, s));
    }
    dflash_bridge_register_target(false);
    assert(!dflash_bridge_has_16x4());
    assert(dflash_bridge_has_16x8() == 0);

    dflash_bridge_reset_for_test();
    assert(!dflash_bridge_zero_copy_taps());
    printf("test-dflash-bridge: ALL PASS\n");
    return 0;
}

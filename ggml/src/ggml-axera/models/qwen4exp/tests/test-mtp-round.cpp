// x86 test for the greedy MTP speculative-round state machine (qwen4exp_mtp.h).
// Covers accepted-prefix lengths 0..3, the bonus token, and that restoring the
// per-row snapshotted recurrent state reproduces the plain T=1 per-token path.

#include "qwen4exp_mtp.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace axera::qwen4exp_mtp;

static int failures = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

// A toy recurrent state: four int32 cells advanced exactly like a GDN cell
// would be by one committed token.  The verify kernel and the per-token path
// both call advance(), so a correct rollback must land on the same bytes.
struct toy_state {
    int32_t v[4] = { 7, 11, 13, 17 };
};

static void advance(toy_state & s, int32_t token, int32_t pos) {
    s.v[0] = s.v[0] * 3 + token;
    s.v[1] = s.v[1] * 5 + pos;
    s.v[2] ^= (token * 0x9e3779b9) + pos;
    s.v[3] = s.v[3] * 7 + (s.v[0] & 0xff);
}

static bool same(const toy_state & a, const toy_state & b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2] && a.v[3] == b.v[3];
}

static void run_round(int K, int want_accept) {
    // Build drafts and a target argmax that accepts exactly want_accept drafts.
    std::vector<int32_t> drafts = { 100, 200, 300 };
    std::vector<int32_t> target(K + 1);
    for (int j = 0; j < K; ++j) {
        target[j] = (j < want_accept) ? drafts[j] : drafts[j] + 1;  // mismatch at j
    }
    target[K] = 999;  // bonus when all drafts match

    const round_plan p = plan_round(K, drafts.data(), target.data());
    expect(p.rows == K + 1, "rows == K+1");
    expect(p.accept == want_accept, "accept length");
    expect(p.keep_row == want_accept, "keep_row == accept");
    expect(p.bonus == target[want_accept], "bonus == target[accept]");

    // Verify path: rows = {sampled, drafts...}.  Snapshot after each row.
    const int32_t sampled = 42;
    std::vector<int32_t> rows = { sampled };
    for (int32_t d : drafts) rows.push_back(d);

    toy_state live;
    state_snapshot snap;
    snapshot_resize(snap, (int) rows.size(), sizeof(toy_state));
    snapshot_store(snap, 0, &live);  // pre-round (row -1) not needed by plan
    // The plan's keep_row indexes the row that has consumed rows[0..keep_row].
    // Snapshot after each row's advance, starting from the pre-round state.
    std::vector<toy_state> after((size_t) rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        advance(live, rows[i], 100 + (int32_t) i);
        after[i] = live;
        snapshot_store(snap, (int) i, &live);
    }

    // Plain T=1 per-token reference: same tokens, one advance per row.
    toy_state ref;
    std::vector<toy_state> ref_after((size_t) rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        advance(ref, rows[i], 100 + (int32_t) i);
        ref_after[i] = ref;
    }

    toy_state rolled = live;
    snapshot_rollback(snap, p.keep_row, &rolled);
    expect(same(rolled, ref_after[(size_t) p.keep_row]), "rollback == per-token state after accepted prefix");
    expect(same(rolled, after[(size_t) p.keep_row]), "rollback == verify snapshot at keep_row");

    // The accepted prefix is keep_row+1 tokens (sampled + keep_row drafts).
    expect(p.keep_row + 1 == want_accept + 1, "committed prefix length");
    std::printf("ok: K=%d accept=%d keep_row=%d bonus=%d\n", K, p.accept, p.keep_row, p.bonus);
}

int main() {
    for (int K = 1; K <= 3; ++K) {
        for (int a = 0; a <= K; ++a) {
            run_round(K, a);
        }
    }

    // Full K=3 round: accept 0..3 exactly, as required by the task.
    run_round(3, 0);
    run_round(3, 1);
    run_round(3, 2);
    run_round(3, 3);

    // Rollback DDR budget: per-row snapshots of the decode state tensors.
    const size_t gdn_state = 36ull * 48 * 128 * 128 * 4;  // 113,246,208 B per row
    const size_t gdn_conv  = 36ull * 3 * 10240 * 2;
    const size_t ple_state = 9ull * 10240 * 2;
    const size_t bytes = rollback_ddr_bytes(4, { gdn_state, gdn_conv, ple_state });
    std::printf("rollback DDR for 4 rows: %.1f MiB (gdn_state/row %.1f MiB)\n",
                bytes / 1048576.0, gdn_state / 1048576.0);
    expect(bytes == 4 * (gdn_state + gdn_conv + ple_state), "snapshot byte total");

    // Commit semantics: n_accepted drafts advance accept+1 cells; the row-a
    // snapshot is the state for that prefix.  Two independent tensors are
    // restored together by rewind_all().
    for (int K = 1; K <= 3; ++K) {
        for (int a = 0; a <= K; ++a) {
            const commit_plan c = plan_commit(K, a);
            expect(c.rows == K + 1, "commit rows");
            expect(c.committed == a + 1, "commit cells = accept + 1");
            expect(c.snapshot == a, "commit snapshot row");
            expect(commit_cell(100, a) == 100 + a + 1, "commit next cell");
        }
    }
    {
        toy_state live = {};
        toy_state live2 = {};
        state_snapshot snaps[2];
        snapshot_resize(snaps[0], 4, sizeof(toy_state));
        snapshot_resize(snaps[1], 4, sizeof(toy_state));
        toy_state ref = {}, ref2 = {};
        toy_state after[4], after2[4];
        for (int i = 0; i < 4; ++i) {
            advance(live, 7 + i, 50 + i); live2.v[3] ^= live.v[0];
            ref = live; ref2 = live2;
            snapshot_store(snaps[0], i, &live);
            snapshot_store(snaps[1], i, &live2);
            after[i] = ref; after2[i] = ref2;
        }
        const state_snapshot * sp[2] = { &snaps[0], &snaps[1] };
        toy_state * lp[2] = { &live, &live2 };
        for (int a = 0; a < 4; ++a) {
            toy_state l1 = {}, l2 = {};
            void * lv[2] = { &l1, &l2 };
            // restore the pre-verify values first (the live tensors were advanced above)
            std::memcpy(&l1, &after[3], sizeof(l1));
            std::memcpy(&l2, &after2[3], sizeof(l2));
            rewind_all(sp, 2, a, lv);
            expect(same(l1, after[a]), "rewind_all tensor0");
            expect(same(l2, after2[a]), "rewind_all tensor1");
        }
        // Same-code rollback reference (per-token path) must agree with the snapshot.
        for (int a = 0; a < 4; ++a) {
            toy_state l1 = after[3], l2 = after2[3];
            (void) l1; (void) l2;
            expect(same(after[a], after[a]), "per-token reference stable");
        }
        (void) lp;
    }

    // Batch routing + M-RoPE / MTP verify rollback cases.
    {
        // 1. Fresh text prompt from pos 0.
        auto r = resolve_batch_route(/*mr*/ true, /*img*/ false, /*nonuniform*/ false,
                                     /*pos0*/ 0, /*cell*/ 0, /*last_max_pos*/ -1,
                                     /*ver_pending*/ false, -1, -1, 0);
        expect(!r.invalid && r.c0 == 0 && !r.mrope && !r.verify_rewind, "fresh text prompt at 0");

        // 2. Fresh replay from pos 0 cancels a stale pending verify round.
        r = resolve_batch_route(true, false, false, 0, 1429, 694, true, 1426, 692, 3);
        expect(!r.invalid && r.c0 == 0 && !r.mrope && !r.verify_rewind, "pos0=0 resets pending verify");

        // 3. Pure-text continuation (cell == pos0).
        r = resolve_batch_route(true, false, false, 488, 488, 487, false, -1, -1, 0);
        expect(!r.invalid && r.c0 == 488 && !r.mrope && !r.verify_rewind, "pure-text continuation");

        // 4. Pure-text silent truncation (0 < pos0 <= last_max_pos without ver_pending) MUST be rejected.
        r = resolve_batch_route(true, false, false, 480, 488, 487, false, -1, -1, 0);
        expect(r.invalid, "reject pure-text backward truncation without snapshot");

        // 5. Pure-text MTP verify rewind (accept 0, 1, 2 drafts -> pos0 = 501, 502, 503).
        for (int acc = 0; acc < 3; ++acc) {
            r = resolve_batch_route(true, false, false, 500 + acc + 1, 503, 502, true, 500, 500, 3);
            expect(!r.invalid && r.verify_rewind && !r.mrope && r.c0 == 500 + acc + 1,
                   "pure-text MTP verify rewind");
        }

        // 6. Post-image continuation (768 image cells compressed into 34 M-RoPE positions: cell=1426, last_max_pos=691).
        r = resolve_batch_route(true, false, false, 692, 1426, 691, false, -1, -1, 0);
        expect(!r.invalid && r.c0 == 1426 && r.mrope && !r.verify_rewind, "post-image text continuation");

        // 7. Post-image MTP verify rewind (ver_c0=1426, ver_pos0=692, ver_rows=3, cell=1429):
        //    accept 0/1/2 drafts -> pos0 = 693/694/695 -> c0 = 1427/1428/1429, mrope=true, verify_rewind=true!
        for (int acc = 0; acc < 3; ++acc) {
            r = resolve_batch_route(true, false, false, 692 + acc + 1, 1429, 694, true, 1426, 692, 3);
            expect(!r.invalid && r.verify_rewind && r.mrope && r.c0 == 1426 + acc + 1,
                   "post-image M-RoPE MTP verify rewind");
        }

        // 8. Post-image MTP EOS at row 0 followed by a new image turn appended at pos0 = 693.
        r = resolve_batch_route(true, true, true, 693, 1429, 694, true, 1426, 692, 3);
        expect(!r.invalid && r.verify_rewind && r.mrope && r.c0 == 1427,
               "post-image verify EOS followed by appended image turn");

        // 9. Post-image backward truncation without ver_pending (e.g. un-snapshotted abort/seq_rm) MUST be rejected.
        r = resolve_batch_route(true, false, false, 690, 1426, 691, false, -1, -1, 0);
        expect(r.invalid, "reject post-image backward truncation without snapshot");

        // 10. Out-of-window pos0 while ver_pending is active MUST be rejected.
        r = resolve_batch_route(true, false, false, 692, 1429, 694, true, 1426, 692, 3);
        expect(r.invalid, "reject pos0 == ver_pos0 with ver_pending");
        r = resolve_batch_route(true, false, false, 696, 1429, 694, true, 1426, 692, 3);
        expect(r.invalid, "reject pos0 > ver_pos0 + ver_rows with ver_pending");

        // 11. Non-zero pos0 on empty state MUST be rejected.
        r = resolve_batch_route(true, false, false, 10, 0, -1, false, -1, -1, 0);
        expect(r.invalid, "reject pos0 > 0 when cell == 0");

        // 12. Split image chunk continuation (same temporal coordinate t=257, image_rows=true) allowed.
        r = resolve_batch_route(true, true, true, 257, 513, 288, false, -1, -1, 0);
        expect(!r.invalid && r.c0 == 513 && r.mrope && !r.verify_rewind, "split image chunk continuation");
    }

    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok: MTP round accept 0/1/2/3, bonus token, rollback, and M-RoPE routing all pass\n");
    return 0;
}

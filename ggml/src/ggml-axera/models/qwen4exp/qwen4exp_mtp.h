// Axera NPU backend: greedy MTP speculative-round state machine.
//
// Speculative decode drafts K tokens, then runs the target over K+1 input rows
//   row 0 = the last sampled token
//   row j = draft[j-1]                         (1 <= j <= K)
// The target's per-row argmax is target[j].  A draft is accepted while
// draft[j] == target[j], so the accepted length a is in [0, K]; the target's
// argmax at row a is the bonus token for the next round.  The target's
// recurrent state (GDN, conv, PLE, QSA KV) has advanced to the end of the
// verify batch, so the caller restores the snapshot taken after row a before
// committing the accepted prefix.
//
// This file has no Axera dependency so the decision and rollback logic can be
// exercised on x86 with plain buffers (tests/test-mtp-round.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace axera {
namespace qwen4exp_mtp {

// Longest matching draft prefix.  `target` points at K valid argmax values
// (target[0] is the prediction that follows row 0).  Returns 0..K.
inline int accept_prefix(const int32_t * drafts, const int32_t * target, int K) {
    int a = 0;
    while (a < K && drafts[a] == target[a]) {
        ++a;
    }
    return a;
}

struct round_plan {
    int rows = 0;         // verify input rows = K + 1
    int accept = 0;       // accepted drafts, 0..K
    int keep_row = 0;     // snapshot to restore into live state (== accept)
    int32_t bonus = 0;    // target argmax at keep_row, emitted after the drafts
};

// Decide acceptance for one round.  `target` must hold K + 1 argmax values
// because row K also yields a bonus token when every draft is accepted.
inline round_plan plan_round(int K, const int32_t * drafts, const int32_t * target) {
    round_plan p;
    p.rows = K + 1;
    p.accept = accept_prefix(drafts, target, K);
    p.keep_row = p.accept;
    p.bonus = target[p.accept];
    return p;
}

// Per-row snapshots of one mutable state tensor.  A verify kernel emits the
// tensor after every input row (rows entries); after acceptance the caller
// copies snapshot[keep_row] back into the live tensor and the later rows are
// discarded.  Sizes are one full decode-state tensor per snapshot.
struct state_snapshot {
    size_t                          bytes = 0;
    std::vector<std::vector<uint8_t>> rows;
};

inline void snapshot_resize(state_snapshot & s, int rows, size_t bytes) {
    s.bytes = bytes;
    s.rows.resize((size_t) rows);
    for (auto & r : s.rows) {
        r.resize(bytes);
    }
}

inline void snapshot_store(state_snapshot & s, int row, const void * src) {
    std::memcpy(s.rows[(size_t) row].data(), src, s.bytes);
}

// Restore the snapshot for `keep_row` into the live tensor.
inline void snapshot_rollback(const state_snapshot & s, int keep_row, void * live) {
    std::memcpy(live, s.rows[(size_t) keep_row].data(), s.bytes);
}

// Total DDR bytes a round needs for per-row state snapshots, given one
// snapshot size per mutable tensor.  This mirrors the report's byte table.
inline size_t rollback_ddr_bytes(int rows, const std::vector<size_t> & per_row_bytes) {
    size_t total = 0;
    for (size_t b : per_row_bytes) {
        total += b * (size_t) rows;
    }
    return total;
}

// One commit after a verify batch.  A round of K drafts advances the sequence
// by n_accepted + 1 cells: row 0 is the token sampled before the round and the
// n_accepted drafts still match, while the bonus token is row n_accepted's
// argmax (consumed by the next round).  The recurrent state that belongs to
// that prefix is the one exported after row n_accepted.
struct commit_plan {
    int     rows        = 0;  // verify rows = K + 1
    int     accept      = 0;  // accepted drafts, 0..K
    int     committed   = 0;  // cells to append now = accept + 1
    int     snapshot    = 0;  // per-row state snapshot to restore
};

inline commit_plan plan_commit(int K, int accept) {
    commit_plan c;
    c.rows      = K + 1;
    c.accept    = accept < 0 ? 0 : (accept > K ? K : accept);
    c.committed = c.accept + 1;
    c.snapshot  = c.accept;
    return c;
}

inline int64_t commit_cell(int64_t c0, int accept) {
    return c0 + (int64_t) accept + 1;
}

// Restore every mutable state tensor from the same per-row snapshot.  QSA's
// paged KV/raw cache is append-only and needs no byte copy: the next round
// overwrites the rejected slots starting at commit_cell(), and the logical
// prefix/kv_length trim is the only QSA state change.
inline void rewind_all(const state_snapshot * const * snapshots, int n_tensors,
                       int keep_row, void * const * live) {
    for (int i = 0; i < n_tensors; ++i) {
        snapshot_rollback(*snapshots[i], keep_row, live[i]);
    }
}

}  // namespace qwen4exp_mtp
}  // namespace axera

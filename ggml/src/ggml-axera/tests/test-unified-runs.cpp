// Host unit tests for unified multi-slot KV M-RoPE run building & speculative verify rollback.
#include "../core/unified_runs.h"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace axera;

static void push_tok(std::vector<int32_t> & sids, std::vector<int32_t> & p4, int sl, int t, int h, int w) {
    sids.push_back(sl);
    p4.push_back(t);
    p4.push_back(h);
    p4.push_back(w);
    p4.push_back(0);
}

int main() {
    // 1. Mixed vision (repeated temporal pos_t) + text prefill in one ubatch across 2 slots.
    {
        std::vector<unified_slot_state> st(4);
        std::vector<int32_t> sids, p4;
        // Slot 0: 4 text tokens (0..3) + 6 image patches (t=4, varying h/w)
        for (int i = 0; i < 4; ++i) {
            push_tok(sids, p4, 0, i, i, i);
        }
        for (int i = 0; i < 6; ++i) {
            push_tok(sids, p4, 0, 4, 4 + i / 3, 4 + i % 3);
        }
        // Slot 1: 5 text tokens (0..4)
        for (int i = 0; i < 5; ++i) {
            push_tok(sids, p4, 1, i, i, i);
        }
        std::vector<unified_slot_run> runs;
        assert(build_unified_slot_runs((int) sids.size(), 4, sids.data(), p4.data(), st, runs));
        assert(runs.size() == 2);
        assert(runs[0].slot == 0 && runs[0].r0 == 0 && runs[0].len == 10 && runs[0].c0 == 0);
        assert(runs[1].slot == 1 && runs[1].r0 == 10 && runs[1].len == 5 && runs[1].c0 == 0);
    }

    // 2. Chunked image continuation (same pos_t=4 across ubatches) + post-image temporal jump (4 -> 49).
    {
        std::vector<unified_slot_state> st(4);
        st[0].cell   = 10;
        st[0].last_t = 4;

        // Ubatch 2: 8 more patches at pos_t=4, then 3 post-image text tokens at pos_t=49,50,51
        std::vector<int32_t> sids, p4;
        for (int i = 0; i < 8; ++i) {
            push_tok(sids, p4, 0, 4, 10 + i / 4, 10 + i % 4);
        }
        for (int i = 0; i < 3; ++i) {
            push_tok(sids, p4, 0, 49 + i, 49 + i, 49 + i);
        }
        std::vector<unified_slot_run> runs;
        assert(build_unified_slot_runs((int) sids.size(), 4, sids.data(), p4.data(), st, runs));
        assert(runs.size() == 1);
        assert(runs[0].slot == 0 && runs[0].c0 == 10 && runs[0].len == 11);
    }

    // 3. Post-vision speculative verify rollback where pos_t != logical cell.
    {
        std::vector<unified_slot_state> st(4);
        // After vision prompt, logical cell = 410 while temporal pos_t = 72.
        st[0].cell     = 410;
        st[0].last_t   = 71;
        st[0].ver_c0   = 410;
        st[0].ver_n    = 8;
        st[0].ver_pos0 = 72;

        // 3 tokens accepted -> next verify starts at pos_t = 75 -> logical cell must be 413.
        std::vector<int32_t> sids, p4;
        for (int i = 0; i < 8; ++i) {
            push_tok(sids, p4, 0, 75 + i, 75 + i, 75 + i);
        }
        std::vector<unified_slot_run> runs;
        assert(build_unified_slot_runs((int) sids.size(), 4, sids.data(), p4.data(), st, runs));
        assert(runs.size() == 1);
        assert(runs[0].slot == 0 && runs[0].c0 == 413 && runs[0].len == 8);

        // Out-of-range rollback (dp = 0 or dp = 9) must fail -> SEQ_MISS.
        std::vector<unified_slot_state> st_err(4);
        st_err[0] = { 410, 71, 410, 8, 72 };
        sids.clear();
        p4.clear();
        push_tok(sids, p4, 0, 72, 72, 72);
        assert(!build_unified_slot_runs(1, 4, sids.data(), p4.data(), st_err, runs));
        st_err[0] = { 410, 71, 410, 8, 72 };
        sids.clear();
        p4.clear();
        push_tok(sids, p4, 0, 81, 81, 81);
        assert(!build_unified_slot_runs(1, 4, sids.data(), p4.data(), st_err, runs));
    }

    // 4. Backward pos_t without pending verify must fail -> SEQ_MISS; fresh (0,0,0) resets cleanly.
    {
        std::vector<unified_slot_state> st(4);
        st[2].cell   = 500;
        st[2].last_t = 499;

        std::vector<int32_t> sids, p4;
        push_tok(sids, p4, 2, 100, 100, 100);
        std::vector<unified_slot_run> runs;
        assert(!build_unified_slot_runs(1, 4, sids.data(), p4.data(), st, runs));

        sids.clear();
        p4.clear();
        push_tok(sids, p4, 2, 0, 0, 0);
        push_tok(sids, p4, 2, 1, 1, 1);
        assert(build_unified_slot_runs(2, 4, sids.data(), p4.data(), st, runs));
        assert(runs.size() == 1 && runs[0].slot == 2 && runs[0].c0 == 0 && runs[0].len == 2);
    }

    // 5. Same slot appearing twice in one ubatch with interleaved other slot (state updates across runs).
    {
        std::vector<unified_slot_state> st(4);
        st[0].cell   = 20;
        st[0].last_t = 19;
        st[1].cell   = 30;
        st[1].last_t = 29;
        std::vector<int32_t> sids, p4;
        push_tok(sids, p4, 0, 20, 20, 20);
        push_tok(sids, p4, 1, 30, 30, 30);
        push_tok(sids, p4, 0, 21, 21, 21);
        std::vector<unified_slot_run> runs;
        assert(build_unified_slot_runs(3, 4, sids.data(), p4.data(), st, runs));
        assert(runs.size() == 3);
        assert(runs[0].c0 == 20 && runs[1].c0 == 30 && runs[2].c0 == 21);
    }

    // 6. Duplicate/rolled-back 1D text position (pt == st.last_t, ph == pt, pw == pt) MUST fail -> SEQ_MISS,
    //    whereas 2D M-RoPE image continuation (ph > pt || pw > pt) at pt == st.last_t must still succeed.
    {
        std::vector<unified_slot_state> st(4);
        st[0].cell   = 100;
        st[0].last_t = 99;

        std::vector<int32_t> sids, p4;
        push_tok(sids, p4, 0, 99, 99, 99);
        std::vector<unified_slot_run> runs;
        assert(!build_unified_slot_runs(1, 4, sids.data(), p4.data(), st, runs));

        // 2D image patch with pw > pt at same pos_t=99 succeeds.
        st[0].cell   = 100;
        st[0].last_t = 99;
        sids.clear();
        p4.clear();
        push_tok(sids, p4, 0, 99, 99, 100);
        assert(build_unified_slot_runs(1, 4, sids.data(), p4.data(), st, runs));
        assert(runs.size() == 1 && runs[0].c0 == 100 && runs[0].len == 1);

        // Post-image temporal jump (99 -> 144) succeeds.
        st[0].cell   = 101;
        st[0].last_t = 99;
        sids.clear();
        p4.clear();
        push_tok(sids, p4, 0, 144, 144, 144);
        assert(build_unified_slot_runs(1, 4, sids.data(), p4.data(), st, runs));
        assert(runs.size() == 1 && runs[0].c0 == 101 && runs[0].len == 1);
    }

    // 7. Dedicated kv_scratch_page reservation invariant (never overlaps [0, kv_pool_pages) even at CTX=262144).
    {
        constexpr int NP = 1024;
        constexpr int PG = 256;
        for (int n_seq_max : { 1, 4, 8 }) {
            for (int ctx_pages : { 128, 512, 1023, 1024 }) {
                const int kv_pages        = (ctx_pages < NP - 1) ? ctx_pages : (NP - 1);
                const int slack           = n_seq_max > 1 ? n_seq_max - 1 : 0;
                const int kv_pool_pages   = (kv_pages + slack < NP - 1) ? (kv_pages + slack) : (NP - 1);
                const int kv_alloc_pages  = kv_pool_pages + 1;
                const int kv_scratch_page = kv_alloc_pages - 1;
                assert(kv_pool_pages >= 1);
                assert(kv_pool_pages < kv_alloc_pages);
                assert(kv_alloc_pages <= NP);
                assert(kv_scratch_page == kv_pool_pages);
                assert((int64_t) kv_pages * PG <= (int64_t) kv_pool_pages * PG);
            }
        }
    }

    printf("test-unified-runs: all tests passed\n");
    return 0;
}

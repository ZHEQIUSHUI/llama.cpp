// Host unit tests for argmax_state multi-slot all-greedy hint, idempotent configure, and T > 16 publish/take.
#include "../core/argmax_state.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

// Minimal runtime stubs for host-only testing without private NPU SDK headers.
static uint32_t g_test_n_seq_max = 1;

uint32_t axera_n_seq_max() {
    return g_test_n_seq_max;
}

std::atomic<uint64_t> axera_graph_epoch{ 1 };

using namespace axera;

int main() {
    // 1. Per-batch all-greedy hint defaults false and toggles cleanly.
    assert(!argmax_batch_all_greedy());
    argmax_set_batch_all_greedy(true);
    assert(argmax_batch_all_greedy());
    argmax_set_batch_all_greedy(false);
    assert(!argmax_batch_all_greedy());

    // 2. Multi-slot configure supports up to 128 rows and preserves state when another slot configures non-greedy.
    g_test_n_seq_max = 8;
    argmax_reset();
    assert(argmax_configure(true, nullptr, 0) == 128);
    assert(argmax_wanted());
    // A non-greedy slot calling configure(false) must not disable the shared multi-slot argmax flag.
    assert(argmax_configure(false, nullptr, 0) == 0);
    assert(argmax_wanted());

    // 3. Publish & take T = 24 rows (e.g. 3 slots x 8 verify rows, exceeding old 16-row cap).
    constexpr int VOCAB = 16;
    constexpr int T24   = 24;
    std::vector<float>   logits((size_t) T24 * VOCAB, -1.0f);
    std::vector<int32_t> ids(T24);
    std::vector<float>   vals(T24);
    for (int r = 0; r < T24; ++r) {
        const int32_t id = r % VOCAB;
        const float   v  = 10.0f + (float) r * 0.25f;
        ids[(size_t) r]  = id;
        vals[(size_t) r] = v;
        logits[(size_t) r * VOCAB + (size_t) id] = v;
    }
    const size_t stride_bytes = (size_t) VOCAB * sizeof(float);
    assert(argmax_publish(ids.data(), vals.data(), T24, logits.data(), stride_bytes));
    assert(argmax_published() == T24);

    // Idempotent configure with identical suppress list must not clear published rows.
    assert(argmax_configure(true, nullptr, 0) == 128);
    assert(argmax_published() == T24);

    for (int r = 0; r < T24; ++r) {
        int32_t out_id    = -1;
        float   out_logit = 0.0f;
        assert(argmax_take(r, logits.data() + (size_t) r * VOCAB, &out_id, &out_logit) == 1);
        assert(out_id == ids[(size_t) r]);
        assert(out_logit == vals[(size_t) r]);
    }

    // 4. Publish boundary: T = 128 succeeds, T = 129 rejected cleanly.
    std::vector<float>   logits128((size_t) 128 * 4, 0.0f);
    std::vector<int32_t> ids128(128, 1);
    std::vector<float>   vals128(128, 3.5f);
    assert(argmax_publish(ids128.data(), vals128.data(), 128, logits128.data(), 4 * sizeof(float)));
    std::vector<int32_t> ids129(129, 1);
    std::vector<float>   vals129(129, 3.5f);
    assert(!argmax_publish(ids129.data(), vals129.data(), 129, logits128.data(), 4 * sizeof(float)));

    // 5. Multi-ubatch / non-aliased ubatch_mode safety:
    //    - publish_ok=false suppresses publish, clears direct_alias_ok, drops stale pub for the same buffer,
    //      and prevents stale earlier-epoch publications from matching host-copied rows (!direct).
    assert(argmax_direct_alias_ok());
    std::vector<float>   logits_host_copy(logits);
    argmax_set_ubatch_mode(true, false);
    assert(!argmax_direct_alias_ok());
    axera_graph_epoch.fetch_add(1);
    assert(argmax_publish(ids.data(), vals.data(), T24, logits.data(), stride_bytes));
    {
        // Current-epoch non-direct host copy still hits row 0.
        int32_t out_id = -1;
        float   out_logit = 0.0f;
        assert(argmax_take(0, logits_host_copy.data(), &out_id, &out_logit) == 1);
        assert(out_id == ids[0] && out_logit == vals[0]);
    }
    // Simulate a subsequent multi-ubatch decode on a different buffer: epoch advances, publish_ok=false.
    argmax_set_ubatch_mode(false, false);
    assert(!argmax_direct_alias_ok());
    axera_graph_epoch.fetch_add(1);
    std::vector<float>   other_buf((size_t) 8 * VOCAB, 0.0f);
    assert(!argmax_publish(ids.data(), vals.data(), 8, other_buf.data(), stride_bytes));
    {
        // Non-direct host copy at row 1 must NOT match stale earlier-epoch publication.
        int32_t out_id = -1;
        float   out_logit = 0.0f;
        assert(argmax_take(1, logits_host_copy.data() + VOCAB, &out_id, &out_logit) == 0);
    }
    // Multi-ubatch decode on the SAME buffer drops that buffer's stale publication even for direct pointers.
    assert(!argmax_publish(ids.data(), vals.data(), T24, logits.data(), stride_bytes));
    {
        int32_t out_id = -1;
        float   out_logit = 0.0f;
        assert(argmax_take(2, logits.data() + (size_t) 2 * VOCAB, &out_id, &out_logit) == 0);
    }
    argmax_set_ubatch_mode(true, true);
    assert(argmax_direct_alias_ok());

    // 6. Per-batch suppress override (ignore_eos=-inf EOG fast path in multi-slot batches).
    {
        const int32_t eog_ids[2] = { 7, 15 };
        // Default configure with no suppressions; per-batch override adds EOG {7, 15}.
        assert(argmax_configure(true, nullptr, 0) == 128);
        assert(!argmax_has_suppress());

        // Override with EOG {7, 15}: rows without 7/15 publish cleanly!
        argmax_set_batch_suppress(eog_ids, 2);
        assert(argmax_has_suppress());
        std::vector<float>   sup_logits((size_t) 4 * VOCAB, -1.0f);
        std::vector<int32_t> ok_ids  = { 1, 2, 3, 4 };
        std::vector<float>   ok_vals = { 5.0f, 6.0f, 7.0f, 8.0f };
        for (int r = 0; r < 4; ++r) {
            sup_logits[(size_t) r * VOCAB + (size_t) ok_ids[(size_t) r]] = ok_vals[(size_t) r];
        }
        assert(argmax_can_publish(ok_ids.data(), 4));
        assert(argmax_publish(ok_ids.data(), ok_vals.data(), 4, sup_logits.data(), stride_bytes));
        {
            int32_t oid = -1;
            float   ov  = 0.0f;
            assert(argmax_take(2, sup_logits.data() + (size_t) 2 * VOCAB, &oid, &ov) == 1);
            assert(oid == 3 && ov == 7.0f);
        }

        // If any row's top-1 hits a suppressed EOG ID (7), argmax_can_publish/publish reject cleanly so caller runs full-logits fallback.
        std::vector<int32_t> hit_ids = { 1, 7, 3, 4 };
        assert(!argmax_can_publish(hit_ids.data(), 4));
        assert(!argmax_publish(hit_ids.data(), ok_vals.data(), 4, sup_logits.data(), stride_bytes));
        assert(argmax_published() == 0);

        // Explicit empty per-batch override (n == 0) overrides a configured suppress list for batches without ignore_eos.
        assert(argmax_configure(true, eog_ids, 2) == 128);
        argmax_set_batch_suppress(nullptr, 0);
        assert(!argmax_has_suppress());
        sup_logits[(size_t) 1 * VOCAB + 7] = ok_vals[1];
        assert(argmax_publish(hit_ids.data(), ok_vals.data(), 4, sup_logits.data(), stride_bytes));

        // Clearing per-batch override (n < 0) restores configured suppress list {7, 15}.
        argmax_set_batch_suppress(nullptr, -1);
        assert(argmax_has_suppress());
        assert(!argmax_publish(hit_ids.data(), ok_vals.data(), 4, sup_logits.data(), stride_bytes));
    }

    // 7. Per-row greedy mask for mixed batches.
    {
        argmax_set_batch_greedy_mask(0b1010ULL, 4);
        assert(!argmax_row_is_greedy(0, 4));
        assert(argmax_row_is_greedy(1, 4));
        assert(!argmax_row_is_greedy(2, 4));
        assert(argmax_row_is_greedy(3, 4));
        assert(!argmax_row_is_greedy(1, 8));  // total_rows mismatch rejected
        argmax_set_batch_greedy_mask(0ULL, 0);
        assert(!argmax_row_is_greedy(1, 4));

        // NP=16 (16x8 = 128 rows): 128-bit per-row greedy mask + 128-row publication & suppress check.
        g_test_n_seq_max = 16;
        const uint64_t lo = (1ULL << 0) | (1ULL << 63);
        const uint64_t hi = (1ULL << 0) | (1ULL << 63);  // rows 64 and 127
        argmax_set_batch_greedy_mask128(lo, hi, 128);
        assert(argmax_row_is_greedy(0, 128));
        assert(!argmax_row_is_greedy(1, 128));
        assert(argmax_row_is_greedy(63, 128));
        assert(argmax_row_is_greedy(64, 128));
        assert(!argmax_row_is_greedy(65, 128));
        assert(argmax_row_is_greedy(127, 128));
        assert(!argmax_row_is_greedy(128, 128));
        assert(!argmax_row_is_greedy(64, 64));  // total_rows mismatch rejected
        argmax_set_batch_greedy_mask128(0ULL, 0ULL, 0);
        assert(!argmax_row_is_greedy(127, 128));

        std::vector<int32_t> ids128(128, 5);
        std::vector<float>   vals128(128, 9.0f);
        std::vector<float>   buf128((size_t) 128 * 16, 0.0f);
        for (int r = 0; r < 128; ++r) {
            ids128[(size_t) r] = (r % 14) + 1;
            buf128[(size_t) r * 16 + (size_t) ids128[(size_t) r]] = 9.0f;
        }
        argmax_set_ubatch_mode(true, true);
        const int32_t sup128[1] = { 15 };
        argmax_set_batch_suppress(sup128, 1);
        ids128[127] = 15;  // suppressed EOG on final row of 16x8 batch must reject publication
        assert(!argmax_publish(ids128.data(), vals128.data(), 128, buf128.data(), 16 * sizeof(float)));
        ids128[127] = 7;
        buf128[(size_t) 127 * 16 + 7] = 9.0f;
        assert(argmax_publish(ids128.data(), vals128.data(), 128, buf128.data(), 16 * sizeof(float)));
        assert(argmax_published() == 128);
        int32_t out_id = -1;
        float   out_v  = 0.0f;
        assert(argmax_take(127, &buf128[(size_t) 127 * 16], &out_id, &out_v) == 1);
        assert(out_id == 7 && out_v == 9.0f);
        argmax_set_batch_suppress(nullptr, -1);
    }

    // 8. Single-slot configure(false) resets enabled state and clears publications.
    g_test_n_seq_max = 1;
    assert(argmax_configure(false, nullptr, 0) == 0);
    assert(!argmax_wanted());
    assert(argmax_published() == 0);

    printf("test-argmax-state: PASS\n");
    return 0;
}

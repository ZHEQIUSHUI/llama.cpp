// Host unit tests for argmax_state multi-slot ubatch_mode, direct_alias_ok, stale-epoch non-direct rejection, and publish/take.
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
    // 1. Single-slot configure enables argmax up to 64 rows; batch_mode overrides cleanly.
    g_test_n_seq_max = 1;
    argmax_reset();
    assert(!argmax_wanted());
    assert(argmax_configure(true, nullptr, 0) == 64);
    assert(argmax_wanted());
    argmax_set_batch_mode(0);
    assert(!argmax_wanted());
    argmax_set_batch_mode(1);
    assert(argmax_wanted());
    argmax_set_batch_mode(-1);
    assert(argmax_wanted());

    // 2. Publish & take T = 24 rows (e.g. 3 slots x 8 verify rows).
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

    for (int r = 0; r < T24; ++r) {
        int32_t out_id    = -1;
        float   out_logit = 0.0f;
        assert(argmax_take(r, logits.data() + (size_t) r * VOCAB, &out_id, &out_logit) == 1);
        assert(out_id == ids[(size_t) r]);
        assert(out_logit == vals[(size_t) r]);
    }

    // 3. Publish boundary: T = 64 succeeds, T = 65 rejected cleanly.
    std::vector<float>   logits64((size_t) 64 * 4, 0.0f);
    std::vector<int32_t> ids64(64, 1);
    std::vector<float>   vals64(64, 3.5f);
    assert(argmax_publish(ids64.data(), vals64.data(), 64, logits64.data(), 4 * sizeof(float)));
    std::vector<int32_t> ids65(65, 1);
    std::vector<float>   vals65(65, 3.5f);
    assert(!argmax_publish(ids65.data(), vals65.data(), 65, logits64.data(), 4 * sizeof(float)));

    // 4. Multi-ubatch / non-aliased ubatch_mode safety (NP>1 cross-slot first-token leak fix):
    //    - publish_ok=false suppresses publish, clears direct_alias_ok, drops stale pub for the same buffer,
    //      and prevents stale earlier-epoch publications from matching host-copied rows (!direct).
    g_test_n_seq_max = 8;
    assert(argmax_direct_alias_ok());
    std::vector<float> logits_host_copy(logits);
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
    assert(!argmax_wanted());
    axera_graph_epoch.fetch_add(1);
    std::vector<float> other_buf((size_t) 8 * VOCAB, 0.0f);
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

    // 5. Reset clears enabled state and restores ubatch_mode flags.
    argmax_set_ubatch_mode(false, false);
    argmax_reset();
    assert(!argmax_wanted());
    assert(argmax_direct_alias_ok());
    assert(argmax_published() == 0);

    std::printf("test-argmax-state: PASS\n");
    return 0;
}

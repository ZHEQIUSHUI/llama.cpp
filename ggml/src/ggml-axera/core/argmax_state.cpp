#include "argmax_state.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iterator>
#include <mutex>
#include <vector>

// Provided by core/runtime.cpp (declared directly to keep argmax_state free of private SDK headers).
uint32_t axera_n_seq_max();
extern std::atomic<uint64_t> axera_graph_epoch;

namespace axera {
namespace {

// Maximum published output rows per batch (supports multi-slot verify batches up to 8 x 16 rows).
constexpr int ARGMAX_MAX_ROWS = 128;

struct state {
    struct publication {
        const char *         base = nullptr;
        size_t               stride = 0;
        int32_t              n = 0;
        std::vector<int32_t> ids;
        std::vector<float>   logits;
        std::vector<uint8_t> used;
        uint64_t             epoch = 0;
    };
    mutable std::mutex   mu;
    bool                 enabled = false;
    bool                 ubatch_publish_ok = true;
    bool                 ubatch_direct_alias_ok = true;
    int32_t              R = 0;
    std::vector<publication> pubs;
    std::vector<int32_t> suppress;
    bool                 batch_suppress_set = false;
    std::vector<int32_t> batch_suppress;
};

state & s() {
    static state v;
    return v;
}

static thread_local bool t_draft = false;
static thread_local int  t_chain = 0;
static std::mutex        g_chain_mu;
static bool              g_chain_available = false;
static std::vector<int32_t>   g_chain_ids;
static std::vector<float>     g_chain_logits;
static argmax_chain_direct_fn g_chain_direct_fn = nullptr;
static void *                 g_chain_direct_user = nullptr;
static int                    g_chain_max = 0;
static std::atomic<bool>      g_batch_all_greedy{ false };
static std::atomic<uint64_t>  g_batch_greedy_mask_lo{ 0 };
static std::atomic<uint64_t>  g_batch_greedy_mask_hi{ 0 };
static std::atomic<int>       g_batch_greedy_n{ 0 };

}  // namespace

void argmax_draft_scope(bool on) {
    t_draft = on;
}

void argmax_chain_set_available(bool on) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    g_chain_available = on;
}

bool argmax_chain_available() {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    return g_chain_available;
}

int argmax_chain_n() {
    return t_chain;
}

void argmax_chain_set_n(int n) {
    t_chain = n;
}

void argmax_chain_publish(const int32_t * ids, const float * logits, int n) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    g_chain_ids.assign(ids, ids + n);
    g_chain_logits.assign(logits, logits + n);
}

int argmax_chain_take(int32_t * ids, float * logits, int max_n) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    const int n = std::min<int>(max_n, (int) g_chain_ids.size());
    for (int i = 0; i < n; ++i) {
        ids[i]    = g_chain_ids[(size_t) i];
        logits[i] = g_chain_logits[(size_t) i];
    }
    g_chain_ids.clear();
    g_chain_logits.clear();
    return n;
}

void argmax_chain_set_direct(argmax_chain_direct_fn fn, void * user) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    // MTP creates a separate draft context on the same model.  Both qwen4exp
    // instances call this during init(), but the direct chain belongs to the
    // target instance (it owns the sampled token and h_nextn hand-off).  The
    // target context is initialized first; keep that registration rather than
    // letting the draft context overwrite it with a different token table.
    if (g_chain_direct_fn == nullptr) {
        g_chain_direct_fn   = fn;
        g_chain_direct_user = user;
    }
}

bool argmax_chain_direct_available() {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    return g_chain_direct_fn != nullptr;
}

bool argmax_chain_run_direct(int32_t first_id, int32_t pos0, const float * h_in,
                             int n_chain, int32_t * out_ids) {
    argmax_chain_direct_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_chain_direct_fn;
        user = g_chain_direct_user;
    }
    return fn ? fn(first_id, pos0, h_in, n_chain, out_ids, user) : false;
}

void argmax_chain_set_max(int n) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    g_chain_max = n;
}

int argmax_chain_max() {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    return g_chain_max;
}

void argmax_set_batch_all_greedy(bool all_greedy) {
    g_batch_all_greedy.store(all_greedy, std::memory_order_release);
}

bool argmax_batch_all_greedy() {
    return g_batch_all_greedy.load(std::memory_order_acquire);
}

void argmax_set_batch_greedy_mask(uint64_t mask, int n_rows) {
    g_batch_greedy_mask_lo.store(mask, std::memory_order_relaxed);
    g_batch_greedy_mask_hi.store(0ULL, std::memory_order_relaxed);
    g_batch_greedy_n.store(n_rows, std::memory_order_release);
}

void argmax_set_batch_greedy_mask128(uint64_t mask_lo, uint64_t mask_hi, int n_rows) {
    g_batch_greedy_mask_lo.store(mask_lo, std::memory_order_relaxed);
    g_batch_greedy_mask_hi.store(mask_hi, std::memory_order_relaxed);
    g_batch_greedy_n.store(n_rows, std::memory_order_release);
}

bool argmax_row_is_greedy(int row, int total_rows) {
    const int n = g_batch_greedy_n.load(std::memory_order_acquire);
    if (n <= 0 || n != total_rows || row < 0 || row >= ARGMAX_MAX_ROWS || row >= n) {
        return false;
    }
    if (row < 64) {
        return ((g_batch_greedy_mask_lo.load(std::memory_order_relaxed) >> (unsigned) row) & 1ULL) != 0;
    }
    return ((g_batch_greedy_mask_hi.load(std::memory_order_relaxed) >> (unsigned) (row - 64)) & 1ULL) != 0;
}

void argmax_set_ubatch_mode(bool publish_ok, bool direct_alias_ok) {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    v.ubatch_publish_ok      = publish_ok;
    v.ubatch_direct_alias_ok = publish_ok && direct_alias_ok;
}

bool argmax_direct_alias_ok() {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    return v.ubatch_direct_alias_ok;
}

void argmax_set_batch_suppress(const int32_t * ids, int32_t n) {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    v.batch_suppress.clear();
    if (n < 0) {
        v.batch_suppress_set = false;
        return;
    }
    v.batch_suppress_set = true;
    if (ids && n > 0) {
        v.batch_suppress.assign(ids, ids + n);
        std::sort(v.batch_suppress.begin(), v.batch_suppress.end());
        v.batch_suppress.erase(
            std::unique(v.batch_suppress.begin(), v.batch_suppress.end()),
            v.batch_suppress.end());
    }
}

bool argmax_has_suppress() {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    return v.batch_suppress_set ? !v.batch_suppress.empty() : !v.suppress.empty();
}

bool argmax_can_publish(const int32_t * ids, int32_t rows) {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    if (!v.ubatch_publish_ok || !ids || rows <= 0 || rows > v.R) {
        return false;
    }
    const auto & sup = v.batch_suppress_set ? v.batch_suppress : v.suppress;
    for (int32_t r = 0; r < rows; ++r) {
        if (std::binary_search(sup.begin(), sup.end(), ids[r])) {
            return false;
        }
    }
    return true;
}

int argmax_configure(bool enabled, const int32_t * ids, int32_t n) {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    // a head may publish whether or not the sampler that owns this configuration asks for fused rows: the MTP draft
    // head is always greedy while the request's target sampler may not be, and both share this process-wide state.
    // A take still happens only from a sampler that configured npu_argmax (rows > 0 below).
    v.R = ARGMAX_MAX_ROWS;
    const bool multi_slot = axera_n_seq_max() > 1;
    if (!enabled) {
        if (!multi_slot) {
            v.enabled = false;
            v.pubs.clear();
            v.suppress.clear();
        }
        return 0;
    }
    std::vector<int32_t> next_sup;
    if (ids && n > 0) {
        next_sup.assign(ids, ids + n);
        std::sort(next_sup.begin(), next_sup.end());
        next_sup.erase(std::unique(next_sup.begin(), next_sup.end()), next_sup.end());
    }
    if (v.enabled && v.suppress == next_sup) {
        return v.R;
    }
    v.pubs.clear();
    v.suppress = std::move(next_sup);
    v.enabled  = true;
    return v.R;
}

void argmax_reset() {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    v.enabled                = false;
    v.ubatch_publish_ok      = true;
    v.ubatch_direct_alias_ok = true;
    // a head may publish whether or not the sampler that owns this configuration asks for fused rows: the MTP draft
    // head is always greedy while the request's target sampler may not be, and both share this process-wide state.
    // A take still happens only from a sampler that configured npu_argmax (rows > 0 below).
    v.R = ARGMAX_MAX_ROWS;
    v.pubs.clear();
    v.suppress.clear();
    v.batch_suppress_set = false;
    v.batch_suppress.clear();
    g_batch_all_greedy.store(false, std::memory_order_relaxed);
    g_batch_greedy_mask_lo.store(0ULL, std::memory_order_relaxed);
    g_batch_greedy_mask_hi.store(0ULL, std::memory_order_relaxed);
    g_batch_greedy_n.store(0, std::memory_order_release);
}

bool argmax_wanted() {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    return v.enabled;
}

bool argmax_publish(const int32_t * ids, const float * logits, int32_t rows, const void * rows_base, size_t row_stride) {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    if (!ids || !logits || !rows_base || rows <= 0 || rows > v.R || row_stride < sizeof(float)) {
        return false;
    }
    auto same_rows = [&](const state::publication & p) {
        return p.base == (const char *) rows_base && p.stride == row_stride;
    };
    auto drop_rows = [&]() {
        v.pubs.erase(std::remove_if(v.pubs.begin(), v.pubs.end(), same_rows), v.pubs.end());
    };
    if (!v.ubatch_publish_ok) {
        // Multi-ubatch or reordered logical batch: drop any stale publication for this logits buffer
        // and force full-logits materialization instead of ubatch-local argmax publication.
        drop_rows();
        return false;
    }
    const auto & sup = v.batch_suppress_set ? v.batch_suppress : v.suppress;
    for (int32_t r = 0; r < rows; ++r) {
        if (std::binary_search(sup.begin(), sup.end(), ids[r])) {
            drop_rows();
            return false;
        }
    }
    auto it = std::find_if(v.pubs.begin(), v.pubs.end(), same_rows);
    if (it == v.pubs.end()) {
        if (v.pubs.size() >= 8) {
            v.pubs.erase(v.pubs.begin());
        }
        v.pubs.emplace_back();
        it = std::prev(v.pubs.end());
    }
    it->base   = (const char *) rows_base;
    it->stride = row_stride;
    it->n      = rows;
    it->ids.assign(ids, ids + rows);
    it->logits.assign(logits, logits + rows);
    it->used.assign((size_t) rows, 0);
    it->epoch = axera_graph_epoch;
    return true;
}

int argmax_published() {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    if (!v.enabled) {
        return 0;
    }
    for (auto it = v.pubs.rbegin(); it != v.pubs.rend(); ++it) {
        if (it->n > 0 && it->epoch == axera_graph_epoch) {
            return it->n;
        }
    }
    return 0;
}

int argmax_take(int idx, const void * row_logits, int32_t * id, float * logit) {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    if (!row_logits || !id || !logit) {
        return 0;
    }
    // The buffer is the graph's identity. In particular the MTP draft/catch-up graph runs after a target verify and
    // before host sampling, so the graph epoch is already newer there; matching the host row keeps the target's row.
    const float * row_values = (const float *) row_logits;
    for (auto it = v.pubs.rbegin(); it != v.pubs.rend(); ++it) {
        for (int32_t row = 0; row < it->n; ++row) {
            if (it->used[(size_t) row]) {
                continue;
            }
            // a backend without a zero-copy host alias hands the sampler a copy of the graph row.  The row index the
            // caller passes is the graph row; require the current graph epoch so a multi-ubatch decode (which does not
            // publish) can never falsely match a stale publication from an earlier batch by host-copy row index.
            const bool direct = (const char *) row_logits == it->base + (size_t) row * it->stride;
            if (!direct && (idx != row || it->epoch != axera_graph_epoch)) {
                continue;
            }
            // The same host buffer can be reused by a later graph while an older publication still names it.  Only
            // take the fused id when the current row still carries the value the kernel published with it; otherwise
            // fall back to the full logits (which are from the current graph).
            const float published = it->logits[(size_t) row];
            const float current   = row_values[it->ids[(size_t) row]];
            if (fabsf(current - published) > 1e-5f * std::max(1.0f, fabsf(published))) {
                continue;
            }
            it->used[(size_t) row] = 1;
            *id                   = it->ids[(size_t) row];
            *logit                = it->logits[(size_t) row];
            return 1;
        }
    }
    // The MTP draft context's logits reach the sampler through a device-to-host copy of a row the argmax head does not
    // write, so neither the pointer nor the value of that copy identifies the publication.  Its graph publishes one row
    // and the sampler consumes it immediately, before any other graph runs: the newest publication is that row.
    if (t_draft && !v.pubs.empty()) {
        auto & p = v.pubs.back();
        if (p.n == 1 && idx == 0 && !p.used[0]) {
            p.used[0] = 1;
            *id       = p.ids[0];
            *logit    = p.logits[0];
            return 1;
        }
    }
    return 0;
}

}  // namespace axera

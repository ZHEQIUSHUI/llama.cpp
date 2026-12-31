#include "argmax_state.h"
#include "../core/runtime.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <mutex>
#include <vector>

namespace axera {
namespace {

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
    int32_t              R = 0;
    std::vector<publication> pubs;
    std::vector<int32_t> suppress;
};

state & s() {
    static state v;
    return v;
}

static thread_local bool t_draft = false;
static thread_local int  t_chain = 0;
static thread_local bool t_argmax_direct_ok = true;
static thread_local int  t_argmax_batch_mode = -1;  // -1: default (v.enabled), 0: force off, 1: force on (all slots greedy, suppress checked per-batch)
static thread_local std::vector<int32_t> t_argmax_batch_suppress;
static std::mutex        g_chain_mu;
static bool              g_chain_available = false;
static std::vector<int32_t>   g_chain_ids;
static std::vector<float>     g_chain_logits;
static argmax_chain_direct_fn g_chain_direct_fn = nullptr;
static void *                 g_chain_direct_user = nullptr;
static int                    g_chain_max = 0;
static dflash2_hooks          g_df2_hooks;
static bool                   g_df2_requested_active = false;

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

void dflash2_register(const dflash2_hooks & hooks) {
    dflash2_set_active_fn activate_fn = nullptr;
    void * activate_user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        if (g_df2_hooks.user == nullptr || g_df2_hooks.user == hooks.user) {
            g_df2_hooks = hooks;
            if (g_df2_requested_active && g_df2_hooks.set_active) {
                activate_fn   = g_df2_hooks.set_active;
                activate_user = g_df2_hooks.user;
            }
        }
    }
    if (activate_fn) {
        activate_fn(true, activate_user);
    }
}

void dflash2_unregister(void * user) {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    if (g_df2_hooks.user == user) {
        g_df2_hooks = {};
    }
}

bool dflash2_available() {
    std::lock_guard<std::mutex> lk(g_chain_mu);
    return g_df2_hooks.draft_direct != nullptr;
}

int dflash2_has_8x4() {
    dflash2_has_8x4_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.has_8x4;
        user = g_df2_hooks.user;
    }
    return fn ? fn(user) : 0;
}

int dflash2_has_8x8() {
    dflash2_has_8x8_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.has_8x8;
        user = g_df2_hooks.user;
    }
    return fn ? fn(user) : 0;
}

int dflash2_has_16x4() {
    dflash2_has_16x4_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.has_16x4;
        user = g_df2_hooks.user;
    }
    return fn ? fn(user) : 0;
}

int dflash2_has_16x8() {
    dflash2_has_16x8_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.has_16x8;
        user = g_df2_hooks.user;
    }
    return fn ? fn(user) : 0;
}

void dflash2_set_bypass_t1(bool bypass) {
    dflash2_set_bypass_t1_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.set_bypass_t1;
        user = g_df2_hooks.user;
    }
    if (fn) {
        fn(bypass, user);
    }
}

void dflash2_set_active(bool active) {
    dflash2_set_active_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        g_df2_requested_active = active;
        fn   = g_df2_hooks.set_active;
        user = g_df2_hooks.user;
    }
    if (fn) {
        fn(active, user);
    }
}

int dflash2_draft_direct(int32_t anchor_id, int32_t anchor_pos, int n_max, float p_min, int32_t * out_ids) {
    dflash2_draft_direct_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.draft_direct;
        user = g_df2_hooks.user;
    }
    return fn ? fn(anchor_id, anchor_pos, n_max, p_min, out_ids, user) : -1;
}

int dflash2_draft_direct_batch(int n_reqs, const int32_t * seq_ids, const int32_t * anchor_ids,
                               const int32_t * anchor_pos, const int * n_max, float p_min,
                               int32_t * out_ids, int * out_got) {
    dflash2_draft_direct_batch_fn bfn = nullptr;
    dflash2_draft_direct_fn sfn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        bfn  = g_df2_hooks.draft_direct_batch;
        sfn  = g_df2_hooks.draft_direct;
        user = g_df2_hooks.user;
    }
    if (bfn) {
        return bfn(n_reqs, seq_ids, anchor_ids, anchor_pos, n_max, p_min, out_ids, out_got, user);
    }
    if (sfn && n_reqs == 1) {
        out_got[0] = sfn(anchor_ids[0], anchor_pos[0], n_max[0], p_min, out_ids, user);
        return out_got[0] >= 0 ? 1 : -1;
    }
    return -1;
}

void dflash2_notify_accept(int n_accepted_total, int32_t next_pos) {
    dflash2_notify_accept_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.notify_accept;
        user = g_df2_hooks.user;
    }
    if (fn) {
        fn(n_accepted_total, next_pos, user);
    }
}

void dflash2_notify_accept_seq(int32_t seq_id, int n_accepted_total, int32_t next_pos) {
    dflash2_notify_accept_seq_fn sfn = nullptr;
    dflash2_notify_accept_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        sfn  = g_df2_hooks.notify_accept_seq;
        fn   = g_df2_hooks.notify_accept;
        user = g_df2_hooks.user;
    }
    if (sfn) {
        sfn(seq_id, n_accepted_total, next_pos, user);
    } else if (fn && seq_id == 0) {
        fn(n_accepted_total, next_pos, user);
    }
}

void dflash2_notify_reset(int32_t pos_from) {
    dflash2_notify_reset_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.notify_reset;
        user = g_df2_hooks.user;
    }
    if (fn) {
        fn(pos_from, user);
    }
}

void dflash2_notify_reset_seq(int32_t seq_id, int32_t pos_from) {
    dflash2_notify_reset_seq_fn sfn = nullptr;
    dflash2_notify_reset_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        sfn  = g_df2_hooks.notify_reset_seq;
        fn   = g_df2_hooks.notify_reset;
        user = g_df2_hooks.user;
    }
    if (sfn) {
        sfn(seq_id, pos_from, user);
    } else if (fn && seq_id == 0) {
        fn(pos_from, user);
    }
}

void dflash2_set_prefill_rem(int64_t rem_after) {
    dflash2_set_prefill_rem_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        fn   = g_df2_hooks.set_prefill_rem;
        user = g_df2_hooks.user;
    }
    if (fn) {
        fn(rem_after, user);
    }
}

void dflash2_set_prefill_rem_seq(int32_t seq_id, int64_t rem_after) {
    dflash2_set_prefill_rem_seq_fn sfn = nullptr;
    dflash2_set_prefill_rem_fn fn = nullptr;
    void * user = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_chain_mu);
        sfn  = g_df2_hooks.set_prefill_rem_seq;
        fn   = g_df2_hooks.set_prefill_rem;
        user = g_df2_hooks.user;
    }
    if (sfn) {
        sfn(seq_id, rem_after, user);
    } else if (fn) {
        fn(rem_after, user);
    }
}

int argmax_configure(bool enabled, const int32_t * ids, int32_t n) {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    v.enabled = false;
    // a head may publish whether or not the sampler that owns this configuration asks for fused rows: the MTP draft
    // head is always greedy while the request's target sampler may not be, and both share this process-wide state.
    // A take still happens only from a sampler that configured npu_argmax (rows > 0 below).
    v.R = 128;
    v.pubs.clear();
    v.suppress.clear();
    if (ids && n > 0) {
        v.suppress.assign(ids, ids + n);
        std::sort(v.suppress.begin(), v.suppress.end());
        v.suppress.erase(std::unique(v.suppress.begin(), v.suppress.end()), v.suppress.end());
    }
    if (!enabled) {
        return 0;
    }
    // A sampler is configured before the adapter loads the manifest. Request the fast path now; the combined head
    // publishes rows once it runs, and a manifest without one simply never publishes (the caller then falls back to
    // the full logits). Up to 128 rows (16x8 multi-slot DFlash2 verify).
    v.enabled = true;
    return v.R;
}

void argmax_reset() {
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    v.enabled = false;
    // a head may publish whether or not the sampler that owns this configuration asks for fused rows: the MTP draft
    // head is always greedy while the request's target sampler may not be, and both share this process-wide state.
    // A take still happens only from a sampler that configured npu_argmax (rows > 0 below).
    v.R = 128;
    v.pubs.clear();
    v.suppress.clear();
}

void argmax_set_direct_ok(bool ok) {
    t_argmax_direct_ok = ok;
    if (!ok && !t_draft) {
        state & v = s();
        std::lock_guard<std::mutex> lk(v.mu);
        v.pubs.clear();
    }
}

void argmax_set_batch_mode(int mode) {
    t_argmax_batch_mode = mode;
    if (mode != 1) {
        t_argmax_batch_suppress.clear();
    }
    if (mode == 0 && !t_draft) {
        state & v = s();
        std::lock_guard<std::mutex> lk(v.mu);
        v.pubs.clear();
    }
}

void argmax_set_batch_suppress(const int32_t * ids, int32_t n) {
    t_argmax_batch_suppress.clear();
    if (ids && n > 0) {
        t_argmax_batch_suppress.assign(ids, ids + n);
        std::sort(t_argmax_batch_suppress.begin(), t_argmax_batch_suppress.end());
        t_argmax_batch_suppress.erase(
            std::unique(t_argmax_batch_suppress.begin(), t_argmax_batch_suppress.end()),
            t_argmax_batch_suppress.end());
    }
}

bool argmax_has_suppress() {
    if (t_argmax_batch_mode == 1) {
        return !t_argmax_batch_suppress.empty();
    }
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    return !v.suppress.empty();
}

bool argmax_wanted() {
    if (!t_argmax_direct_ok || t_argmax_batch_mode == 0) {
        return false;
    }
    if (t_argmax_batch_mode == 1) {
        return true;
    }
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    return v.enabled;
}

bool argmax_can_publish(const int32_t * ids, int32_t rows) {
    if (!t_argmax_direct_ok || t_argmax_batch_mode == 0) {
        return false;
    }
    state & v = s();
    std::lock_guard<std::mutex> lk(v.mu);
    if ((t_argmax_batch_mode < 0 && !v.enabled) || !ids || rows <= 0 || rows > v.R) {
        return false;
    }
    if (t_argmax_batch_mode == 1) {
        if (!t_argmax_batch_suppress.empty()) {
            for (int32_t r = 0; r < rows; ++r) {
                if (std::binary_search(t_argmax_batch_suppress.begin(), t_argmax_batch_suppress.end(), ids[r])) {
                    return false;
                }
            }
        }
    } else {
        for (int32_t r = 0; r < rows; ++r) {
            if (std::binary_search(v.suppress.begin(), v.suppress.end(), ids[r])) {
                return false;
            }
        }
    }
    return true;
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
    if (t_argmax_batch_mode == 1) {
        if (!t_argmax_batch_suppress.empty()) {
            for (int32_t r = 0; r < rows; ++r) {
                if (std::binary_search(t_argmax_batch_suppress.begin(), t_argmax_batch_suppress.end(), ids[r])) {
                    drop_rows();
                    return false;
                }
            }
        }
    } else {
        for (int32_t r = 0; r < rows; ++r) {
            if (std::binary_search(v.suppress.begin(), v.suppress.end(), ids[r])) {
                drop_rows();
                return false;
            }
        }
    }
    auto it = std::find_if(v.pubs.begin(), v.pubs.end(), same_rows);
    if (it == v.pubs.end()) {
        if (v.pubs.size() >= 16) {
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
            // caller passes is the graph row; the copied value at the published id still matches bit-exactly.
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

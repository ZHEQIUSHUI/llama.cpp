// Axera NPU backend: Inkling-2-Mini prefill schedule, pure functions.
//
// The layered prefill path (inkling2.cpp) and the host-only unit test (tests/test-inkling2-layered.cpp)
// share this header so the app order, pass flags, page/MoE grouping and KV cell mapping are compiled
// and exercised without a board.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace axera {
namespace inkling2_sched {

constexpr int SLOTS = 48;
constexpr int LAYERS = 24;
constexpr int PAGE_ROWS = 256;
constexpr int FULL_SET[4] = {5, 11, 17, 23};
constexpr int KV_SLOTS_LOCAL = 40;
constexpr int KV_SLOTS_GLOBAL = 8;

// The fixed whole-model schedule: apps 0..5 are layers 0..5, apps 6..41 are three passes over layers
// 6..17, apps 42..47 are layers 18..23.  SLOT_OF is the KV/conv slot index each app uses.
inline constexpr int MODULES[SLOTS] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    18, 19, 20, 21, 22, 23,
};
inline constexpr int SLOT_OF[SLOTS] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
    24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
    36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
    18, 19, 20, 21, 22, 23,
};

inline bool is_full(int layer) {
    for (int f : FULL_SET) {
        if (f == layer) return true;
    }
    return false;
}

inline int pass_of_app(int app) {
    if (app >= 18 && app < 30) return 1;
    if (app >= 30 && app < 42) return 2;
    return 0;
}

// Everything a layer call derives from app_id.  The kernels get the same values as explicit scalars.
struct app_info {
    int  app = 0;
    int  layer = 0;
    int  slot = 0;
    int  pass = 0;
    bool full = false;
    bool boundary = false;       // app % 6 == 0: append this page's block
    bool use_messages = false;   // loop passes 1 and 2
    bool has_attn = false;       // every app but 0
    bool save_pre = false;       // app 5: pass-1/2 hidden + blocks restart snapshot
    bool save_prev = false;      // apps 17/29: message snapshot for the next pass
    bool restore_pre = false;    // apps 18/30: hidden + blocks restart from the app-5 snapshot
    int  prev_base = 18;         // apps 18..41 take messages from prev_base's snapshot
};

inline app_info get_app(int app) {
    app_info a;
    a.app           = app;
    a.layer         = MODULES[app];
    a.slot          = SLOT_OF[app];
    a.pass          = pass_of_app(app);
    a.full          = is_full(a.layer);
    a.boundary      = (app % 6 == 0);
    a.use_messages  = (app >= 18 && app < 42);
    a.has_attn      = (app != 0);
    a.save_pre      = (app == 5);
    a.save_prev     = (app == 17 || app == 29);
    a.restore_pre   = (app == 18 || app == 30);
    a.prev_base     = (app >= 30) ? 29 : 17;
    return a;
}

// An app's slot in its KV bank: the kernels index the local (40-slot) and global (8-slot) banks by the app's
// rank among the apps of the same kind, in app order (LOCAL_INDEX / GLOBAL_INDEX of the kernel sources).
inline int kv_index(int app) {
    const bool full = is_full(MODULES[app]);
    int n = 0;
    for (int a = 0; a < app; ++a) {
        if (is_full(MODULES[a]) == full) ++n;
    }
    return n;
}

// ABI v2.0: the front attention role is selected by full_layer x use_messages.  The keys are the
// manifest's layered.attn_roles keys (l/lm/g/gm).
inline const char * attn_role_key(bool full, bool use_messages) {
    if (full) return use_messages ? "gm" : "g";
    return use_messages ? "lm" : "l";
}

inline const char * attn_role_key(int app) {
    return attn_role_key(is_full(MODULES[app]), app >= 18 && app < 42);
}

// A v2.0 attention kernel takes one KV slot, [cells, NKV, HD]; the host binds it inside the
// 40-local/8-global slot bank at the app's KV rank (never the conv slot).
inline int kv_slots(bool full) {
    return full ? KV_SLOTS_GLOBAL : KV_SLOTS_LOCAL;
}

inline size_t kv_slot_offset(int app, int cells, int nkv, int hd, size_t elem_bytes) {
    return (size_t) kv_index(app) * (size_t) cells * (size_t) nkv * (size_t) hd * elem_bytes;
}

// An ink_moe role may declare an output-only moe_scratch.  The host allocates the largest declared
// size once and reuses that buffer for every MoE variant (no per-call allocation/copy).
struct moe_scratch_plan {
    bool   present = false;
    size_t bytes   = 0;
};

inline moe_scratch_plan moe_scratch_plan_for(const std::vector<std::pair<std::string, size_t>> & outputs) {
    moe_scratch_plan p;
    for (const auto & [name, bytes] : outputs) {
        if (name == "moe_scratch") {
            p.present = true;
            p.bytes   = std::max(p.bytes, bytes);
        }
    }
    return p;
}

// The position held by history cell j before a call at `base` (-1: empty).  Global layers keep
// position j in cell j; local layers keep a ring of CL cells, cell j holding the newest position
// p < base with p % CL == j.
inline int64_t cell_pos(int64_t j, int64_t base, bool full, int cl, int ctx) {
    if (full || cl == ctx) return j < base ? j : -1;
    if (base <= j) return -1;
    return j + (int64_t) cl * ((base - 1 - j) / cl);
}

// ABI v2.1 history-window helpers.  The effective history of a page at `base` is what the full-bank
// table would leave visible to the first row: every earlier position for global layers, and the last
// CL-1 local positions (dist < CL; the cell at dist == CL is already outside the sliding window).
inline int64_t history_len(bool full, int64_t base, int cl, int ctx) {
    if (base <= 0) return 0;
    return full ? std::min<int64_t>(base, ctx) : std::min<int64_t>(base, std::max<int64_t>(0, cl - 1));
}

// Pick the smallest window that covers `need`; fall back to the full-bank tier (hist=0).  Returns -1
// when the list has neither a large enough window nor a full-bank tier: no runtime fallback.
inline int choose_hist_tier(const std::vector<int> & hists, int64_t need) {
    int best = -1;
    for (int h : hists) {
        if (h > 0 && h >= need && (best < 0 || h < best)) best = h;
    }
    if (best > 0) return best;
    for (int h : hists) {
        if (h == 0) return 0;
    }
    return -1;
}

// First physical cell of a window inside a mirrored (2*cells) slot.  The window is oldest -> newest
// and starts at absolute position base-need, so valid history occupies columns 0 .. need-1.
inline int window_start_cell(int64_t base, int64_t need, int cells) {
    int64_t first = base - need;
    if (first < 0) first = 0;
    return (int) (first % cells);
}

inline size_t kv_slot_stride(int cells, bool mirror) {
    return (size_t) cells * (mirror ? 2u : 1u);
}

// The v2.1 kernel still declares the old [cells,NKV,HD] IO, but reads only the first HIST cells.  A
// mirrored bank makes any window a contiguous view; start+cells always fits because start < cells.
inline size_t kv_window_offset_cells(int slot, int cells, int start, bool mirror) {
    return (size_t) slot * kv_slot_stride(cells, mirror) + (size_t) start;
}

// Does the page starting at batch row `first_row` own any requested logits row?  `wanted` holds
// absolute batch rows (from the graph's GET_ROWS ids, or every row for a PPL batch).  An empty list
// means no head call is needed at all.
inline bool page_has_wanted_row(const std::vector<int> & wanted, int first_row, int page_rows) {
    for (int r : wanted) {
        if (r >= first_row && r < first_row + page_rows) return true;
    }
    return false;
}

// A batched post kernel covers `batch_pages` pages at one call.  A group is split into the largest
// whole batches that the kernel covers; the remaining 1..batch_pages-1 pages use the 1-page role.
inline int post_batch_calls(int pages, int batch_pages) {
    if (batch_pages <= 1 || pages <= 0) return 0;
    return pages / batch_pages;
}

// One MoE batch: consecutive pages of one app.  `pages` is the number of real pages; the host pads
// moe_in to `rows` (= moe_rows[variant]) rows with zero before the call.
struct group_plan {
    int start_page = 0;
    int pages = 0;
    int variant = 0;   // index into moe_rows
    int rows = 0;      // moe_rows[variant]
};

// Choose the MoE variant and page groups for one page-major prefill span.  This is the same rule the
// adapter ran before the header was split out: the largest variant that fits the KV context and the
// largest number of pages whose MoE calls (with zero padding) cover the span.
inline std::vector<group_plan> plan_groups(int pages_total, int64_t n0, int ctx, int page_rows,
                                           const std::vector<int> & moe_rows, int max_pages) {
    std::vector<group_plan> out;
    int done = 0;
    while (done < pages_total) {
        const int64_t base = n0 + (int64_t) done * page_rows;
        const int room = (int) std::min<int64_t>(pages_total - done,
                                                 std::max<int64_t>(0, ((int64_t) ctx - base) / page_rows));
        if (room <= 0) {
            out.clear();  // the caller reports a context overflow
            return out;
        }
        const int rem  = pages_total - done;
        const int want = std::min(room, max_pages);
        int picked = -1, best_calls = INT32_MAX, best_pad = INT32_MAX;
        for (size_t i = 0; i < moe_rows.size(); ++i) {
            const int p = moe_rows[i] / page_rows;
            if (p <= 0 || p > want) continue;
            const int calls = (rem + p - 1) / p;
            const int pad   = calls * p;
            if (calls < best_calls || (calls == best_calls && pad < best_pad)) {
                best_calls = calls;
                best_pad   = pad;
                picked     = (int) i;
            }
        }
        if (picked < 0) {
            for (size_t i = 0; i < moe_rows.size(); ++i) {
                const int p = moe_rows[i] / page_rows;
                if (p > 0 && p <= room) picked = (int) i;
            }
        }
        if (picked < 0 || moe_rows[picked] % page_rows != 0) {
            out.clear();
            return out;
        }
        const int pages = std::min(want, moe_rows[picked] / page_rows);
        out.push_back({done, pages, picked, moe_rows[picked]});
        done += pages;
    }
    return out;
}

}  // namespace inkling2_sched
}  // namespace axera

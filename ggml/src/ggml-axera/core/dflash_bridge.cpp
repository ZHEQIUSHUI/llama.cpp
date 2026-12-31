#include "dflash_bridge.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

namespace axera {

namespace {

struct slot_taps {
    bool                  has_vtaps      = false;
    dflash_tap_cmm        vtaps{};
    bool                  has_staged_ctx = false;
    int32_t               staged_rows    = 0;
    int32_t               staged_hidden  = 0;
    std::vector<uint16_t> staged_ctx_raw;
};

struct bridge_state {
    std::mutex mu;

    bool draft_registered  = false;
    bool draft_fc_ready    = false;
    bool target_registered = false;
    bool target_8x4        = false;
    bool draft_8x4         = false;
    int  target_8x8_mode   = 0;
    bool draft_8x8         = false;
    bool target_16x4       = false;
    bool draft_16x4        = false;
    int  target_16x8_mode  = 0;
    bool draft_16x8        = false;
    bool has_fc_banks      = false;
    dflash_fc_banks_cmm fc_banks{};

    dflash_commit_fn        commit_cb;
    dflash_project_chunk_fn project_chunk_cb;
    dflash_seq_rm_fn        seq_rm_cb;
    dflash_draft_dflash2_fn draft_dflash2_cb;

    std::vector<int32_t> target_layer_ids;
    int32_t              block_size   = 0;
    int32_t              max_ctx_rows      = 0;
    bool                 skip_prefill_taps = false;
    std::map<int32_t, int32_t> slot_rem_after;

    std::map<int32_t, slot_taps> slots;

    bool                 greedy_draft = false;
    std::vector<int32_t> draft_ids;
};

bridge_state & state() {
    static bridge_state s;
    return s;
}

bool env_zero_copy_disabled() {
    const char * v = std::getenv("GGML_AXERA_DFLASH_NO_ZEROCOPY");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

}  // namespace

void dflash_bridge_register_draft(dflash_commit_fn        commit_cb,
                                  dflash_project_chunk_fn project_chunk_cb,
                                  dflash_seq_rm_fn        seq_rm_cb) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.commit_cb        = std::move(commit_cb);
    s.project_chunk_cb = std::move(project_chunk_cb);
    s.seq_rm_cb        = std::move(seq_rm_cb);
    s.draft_registered = true;
}

void dflash_bridge_register_draft_dflash2(dflash_draft_dflash2_fn draft_dflash2_cb) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_dflash2_cb = std::move(draft_dflash2_cb);
}

bool dflash_bridge_draft_dflash2(int32_t         n_slots,
                                 const int32_t * seq_ids,
                                 const int32_t * anchor_ids,
                                 const int32_t * anchor_pos,
                                 int32_t         block_tokens,
                                 int32_t         mask_token_id,
                                 float *         out_lattice,
                                 int32_t         out_stride) {
    dflash_draft_dflash2_fn fn;
    {
        auto & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        fn = s.draft_dflash2_cb;
    }
    if (!fn || n_slots <= 0 || !seq_ids || !anchor_ids || !anchor_pos || !out_lattice || out_stride <= 0) {
        return false;
    }
    return fn(n_slots, seq_ids, anchor_ids, anchor_pos, block_tokens, mask_token_id, out_lattice, out_stride);
}

void dflash_bridge_unregister_draft() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_registered = false;
    s.draft_fc_ready   = false;
    s.draft_8x4        = false;
    s.draft_8x8        = false;
    s.draft_16x4       = false;
    s.draft_16x8       = false;
    s.has_fc_banks     = false;
    s.fc_banks         = {};
    s.commit_cb        = nullptr;
    s.project_chunk_cb = nullptr;
    s.seq_rm_cb        = nullptr;
    s.draft_dflash2_cb = nullptr;
    s.greedy_draft     = false;
    s.max_ctx_rows     = 0;
    s.draft_ids.clear();
}

bool dflash_bridge_draft_registered() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.draft_registered;
}

void dflash_bridge_set_fc_ready(bool ready) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_fc_ready = ready;
}

bool dflash_bridge_fc_ready() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.draft_fc_ready;
}

void dflash_bridge_set_fc_banks(const dflash_fc_banks_cmm & banks) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.fc_banks     = banks;
    s.has_fc_banks = (banks.w_cmm != nullptr && banks.s_cmm != nullptr && banks.z_cmm != nullptr &&
                      banks.w_bytes > 0 && banks.s_bytes > 0 && banks.z_bytes > 0 && banks.num_taps > 0);
}

bool dflash_bridge_get_fc_banks(dflash_fc_banks_cmm * out) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.has_fc_banks) {
        return false;
    }
    if (out) {
        *out = s.fc_banks;
    }
    return true;
}

void dflash_bridge_set_target_8x4(bool ready) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.target_8x4 = ready;
}

void dflash_bridge_set_draft_8x4(bool ready) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_8x4 = ready;
}

bool dflash_bridge_has_8x4() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.target_8x4 && s.draft_8x4;
}

void dflash_bridge_set_target_8x8_mode(int mode) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.target_8x8_mode = mode;
}

void dflash_bridge_set_draft_8x8(bool ready) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_8x8 = ready;
}

int dflash_bridge_has_8x8() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return (s.target_8x8_mode > 0 && s.draft_8x8) ? s.target_8x8_mode : 0;
}

void dflash_bridge_set_target_16x4(bool ready) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.target_16x4 = ready;
}

void dflash_bridge_set_draft_16x4(bool ready) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_16x4 = ready;
}

bool dflash_bridge_has_16x4() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.target_16x4 && s.draft_16x4;
}

void dflash_bridge_set_target_16x8_mode(int mode) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.target_16x8_mode = mode;
}

void dflash_bridge_set_draft_16x8(bool ready) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_16x8 = ready;
}

int dflash_bridge_has_16x8() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return (s.target_16x8_mode > 0 && s.draft_16x8) ? s.target_16x8_mode : 0;
}

void dflash_bridge_register_target(bool on) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.target_registered = on;
    if (!on) {
        s.target_8x4       = false;
        s.target_8x8_mode  = 0;
        s.target_16x4      = false;
        s.target_16x8_mode = 0;
        s.slots.clear();
    }
}

bool dflash_bridge_target_registered() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.target_registered;
}

void dflash_bridge_configure(const int32_t * target_layer_ids, uint32_t n_layers, int32_t block_size) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.target_layer_ids.clear();
    if (target_layer_ids && n_layers > 0) {
        s.target_layer_ids.assign(target_layer_ids, target_layer_ids + n_layers);
    }
    s.block_size = block_size;
}

std::vector<int32_t> dflash_bridge_target_layer_ids() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.target_layer_ids;
}

int32_t dflash_bridge_block_size() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.block_size;
}

void dflash_bridge_set_max_ctx_rows(int32_t max_rows) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.max_ctx_rows = max_rows;
}

int32_t dflash_bridge_max_ctx_rows() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.max_ctx_rows;
}

void dflash_bridge_set_skip_prefill_taps(bool skip) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.skip_prefill_taps = skip;
}

bool dflash_bridge_skip_prefill_taps() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.skip_prefill_taps;
}

void dflash_bridge_set_slot_rem_after(int32_t seq_id, int32_t rem_after) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.slot_rem_after[seq_id] = std::max<int32_t>(0, rem_after);
}

void dflash_bridge_clear_slot_rem_after() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.slot_rem_after.clear();
}

int32_t dflash_bridge_slot_rem_after(int32_t seq_id) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.slot_rem_after.find(seq_id);
    return it != s.slot_rem_after.end() ? it->second : 0;
}

bool dflash_bridge_zero_copy_taps() {
    if (env_zero_copy_disabled()) {
        return false;
    }
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.draft_registered && s.draft_fc_ready && s.target_registered && !s.target_layer_ids.empty();
}

void dflash_bridge_begin_target_batch() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.slots.clear();
}

void dflash_bridge_begin_slot(int32_t seq_id) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.slots.erase(seq_id);
}

void dflash_bridge_publish_vtaps(const dflash_tap_cmm & vtaps, int32_t seq_id) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    auto & sl          = s.slots[seq_id];
    sl.vtaps           = vtaps;
    sl.has_vtaps       = (vtaps.vir != nullptr && vtaps.valid_rows > 0 && vtaps.hidden > 0);
    sl.has_staged_ctx  = false;
    sl.staged_rows     = 0;
    sl.staged_ctx_raw.clear();
}

void dflash_bridge_publish_ctx_raw(const uint16_t * ctx_raw_bf16, int32_t n_rows, int32_t hidden, int32_t seq_id) {
    if (!ctx_raw_bf16 || n_rows <= 0 || hidden <= 0) {
        return;
    }
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    auto & sl          = s.slots[seq_id];
    sl.has_vtaps       = false;
    sl.staged_rows     = n_rows;
    sl.staged_hidden   = hidden;
    sl.staged_ctx_raw.assign(ctx_raw_bf16, ctx_raw_bf16 + (size_t) n_rows * (size_t) hidden);
    sl.has_staged_ctx  = true;
}

bool dflash_bridge_stage_prefill_chunk(const dflash_tap_cmm & chunk_taps, int32_t live_rows, int32_t seq_id) {
    if (live_rows <= 0 || !chunk_taps.vir || chunk_taps.hidden <= 0) {
        return false;
    }
    dflash_project_chunk_fn fn;
    {
        auto & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        fn = s.project_chunk_cb;
    }
    if (!fn) {
        return false;
    }
    std::vector<uint16_t> chunk_ctx;
    if (!fn(chunk_taps, live_rows, chunk_ctx)) {
        return false;
    }
    if ((int64_t) chunk_ctx.size() != (int64_t) live_rows * chunk_taps.hidden) {
        return false;
    }
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    auto & sl = s.slots[seq_id];
    if (!sl.has_staged_ctx) {
        sl.staged_hidden = chunk_taps.hidden;
        sl.staged_rows   = 0;
        sl.staged_ctx_raw.clear();
    }
    sl.staged_ctx_raw.insert(sl.staged_ctx_raw.end(), chunk_ctx.begin(), chunk_ctx.end());
    sl.staged_rows    += live_rows;
    if (s.max_ctx_rows > 0 && sl.staged_rows > s.max_ctx_rows) {
        const int32_t drop = sl.staged_rows - s.max_ctx_rows;
        sl.staged_ctx_raw.erase(sl.staged_ctx_raw.begin(),
                                sl.staged_ctx_raw.begin() + (ptrdiff_t) drop * chunk_taps.hidden);
        sl.staged_rows = s.max_ctx_rows;
    }
    sl.has_staged_ctx  = true;
    sl.has_vtaps       = false;
    return true;
}

bool dflash_bridge_stage_prefill_mixed(const dflash_tap_cmm & chunk_taps, int32_t total_rows,
                                       const int32_t * seq_ids, const int32_t * row_begs,
                                       const int32_t * row_lens, int32_t n_reqs) {
    if (total_rows <= 0 || n_reqs <= 0 || !chunk_taps.vir || chunk_taps.hidden <= 0) {
        return false;
    }
    dflash_project_chunk_fn fn;
    {
        auto & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        fn = s.project_chunk_cb;
    }
    if (!fn) {
        return false;
    }
    std::vector<uint16_t> chunk_ctx;
    if (!fn(chunk_taps, total_rows, chunk_ctx) ||
        (int64_t) chunk_ctx.size() != (int64_t) total_rows * chunk_taps.hidden) {
        return false;
    }
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    const int64_t H = chunk_taps.hidden;
    for (int32_t i = 0; i < n_reqs; ++i) {
        auto & sl = s.slots[seq_ids[i]];
        if (!sl.has_staged_ctx) {
            sl.staged_hidden = chunk_taps.hidden;
            sl.staged_rows   = 0;
            sl.staged_ctx_raw.clear();
        }
        const auto beg = chunk_ctx.begin() + (ptrdiff_t) row_begs[i] * H;
        const auto end = beg + (ptrdiff_t) row_lens[i] * H;
        sl.staged_ctx_raw.insert(sl.staged_ctx_raw.end(), beg, end);
        sl.staged_rows    += row_lens[i];
        if (s.max_ctx_rows > 0 && sl.staged_rows > s.max_ctx_rows) {
            const int32_t drop = sl.staged_rows - s.max_ctx_rows;
            sl.staged_ctx_raw.erase(sl.staged_ctx_raw.begin(),
                                    sl.staged_ctx_raw.begin() + (ptrdiff_t) drop * H);
            sl.staged_rows = s.max_ctx_rows;
        }
        sl.has_staged_ctx  = true;
        sl.has_vtaps       = false;
    }
    return true;
}

bool dflash_bridge_commit_context(int32_t row_beg, int32_t n_rows, const int32_t * pos, int32_t seq_id) {
    if (n_rows <= 0 || !pos) {
        return false;
    }
    dflash_commit_fn      fn;
    bool                  use_vtaps  = false;
    dflash_tap_cmm        vtaps_copy{};
    bool                  use_staged = false;
    int32_t               s_rows     = 0;
    int32_t               s_hidden   = 0;
    std::vector<uint16_t> staged_copy;
    {
        auto & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        auto it = s.slots.find(seq_id);
        if (!s.commit_cb || it == s.slots.end()) {
            return false;
        }
        fn = s.commit_cb;
        if (it->second.has_vtaps) {
            use_vtaps  = true;
            vtaps_copy = it->second.vtaps;
        } else if (it->second.has_staged_ctx) {
            use_staged  = true;
            s_rows      = it->second.staged_rows;
            s_hidden    = it->second.staged_hidden;
            staged_copy = std::move(it->second.staged_ctx_raw);
            it->second.staged_ctx_raw.clear();
            it->second.staged_rows    = 0;
            it->second.has_staged_ctx = false;
        } else {
            return false;
        }
    }
    if (use_vtaps) {
        return fn(seq_id, &vtaps_copy, nullptr, 0, vtaps_copy.hidden, row_beg, n_rows, pos);
    }
    if (use_staged) {
        return fn(seq_id, nullptr, staged_copy.data(), s_rows, s_hidden, row_beg, n_rows, pos);
    }
    return false;
}

void dflash_bridge_seq_rm(int32_t pos_from, int32_t seq_id) {
    dflash_seq_rm_fn fn;
    {
        auto & s = state();
        std::lock_guard<std::mutex> lk(s.mu);
        fn = s.seq_rm_cb;
        if (pos_from <= 0) {
            if (seq_id < 0) {
                s.slots.clear();
            } else {
                s.slots.erase(seq_id);
            }
        }
    }
    if (fn) {
        fn(seq_id, pos_from);
    }
}

void dflash_bridge_set_greedy_draft(bool enabled) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.greedy_draft = enabled;
    if (!enabled) {
        s.draft_ids.clear();
    }
}

bool dflash_bridge_greedy_draft() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.greedy_draft;
}

void dflash_bridge_publish_draft_ids(const int32_t * ids, int32_t n) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_ids.clear();
    if (ids && n > 0) {
        s.draft_ids.assign(ids, ids + n);
    }
}

int32_t dflash_bridge_take_draft_ids(int32_t * ids, int32_t max_n) {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    const int32_t n = std::min<int32_t>((int32_t) s.draft_ids.size(), max_n);
    if (n > 0 && ids) {
        std::memcpy(ids, s.draft_ids.data(), (size_t) n * sizeof(int32_t));
    }
    s.draft_ids.clear();
    return n;
}

int32_t dspark_truncate_by_confidence(const float * conf, int32_t n_draft, float threshold) {
    int32_t keep = 0;
    while (keep < n_draft && conf[keep] >= threshold) {
        ++keep;
    }
    return keep;
}

void dflash_bridge_reset_for_test() {
    auto & s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.draft_registered  = false;
    s.draft_fc_ready    = false;
    s.target_registered = false;
    s.target_8x4        = false;
    s.draft_8x4         = false;
    s.target_8x8_mode   = 0;
    s.draft_8x8         = false;
    s.target_16x4       = false;
    s.draft_16x4        = false;
    s.target_16x8_mode  = 0;
    s.draft_16x8        = false;
    s.has_fc_banks      = false;
    s.fc_banks          = {};
    s.commit_cb         = nullptr;
    s.project_chunk_cb  = nullptr;
    s.seq_rm_cb         = nullptr;
    s.draft_dflash2_cb  = nullptr;
    s.target_layer_ids.clear();
    s.block_size   = 0;
    s.max_ctx_rows = 0;
    s.slots.clear();
    s.slot_rem_after.clear();
    s.skip_prefill_taps = false;
    s.greedy_draft = false;
    s.draft_ids.clear();
}

}  // namespace axera

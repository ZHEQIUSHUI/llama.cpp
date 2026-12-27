// Unified multi-slot KV run builder with M-RoPE and speculative verify rollback support.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace axera {

struct unified_slot_run {
    int     slot = 0;
    int     r0   = 0;
    int     len  = 0;
    int64_t c0   = -1;
};

struct unified_slot_state {
    int64_t cell     = -1;  // next logical cell (or ver_c0 while verify is pending)
    int32_t last_t   = -1;  // last temporal M-RoPE position committed
    int64_t ver_c0   = -1;  // pending verify start cell (-1 if none)
    int     ver_n    = 0;   // pending verify token count
    int32_t ver_pos0 = -1;  // pending verify first temporal position
};

// Build contiguous per-slot runs for a ubatch of T tokens under --kv-unified.
// Mutates caller-provided state_work in-place and reuses runs capacity (zero hot-path heap allocs).
// Returns false on sequence discontinuity (caller should report SEQ_MISS).
inline bool build_unified_slot_runs(
        int T,
        int max_slots,
        const int32_t * slot_ids,
        const int32_t * pos4,
        std::vector<unified_slot_state> & state_work,
        std::vector<unified_slot_run> & runs) {
    runs.clear();
    if (T <= 0) {
        return true;
    }
    auto is_seq_start = [&](int t) -> bool {
        const size_t o = (size_t) t * 4;
        return pos4[o] == 0 && pos4[o + 1] == 0 && pos4[o + 2] == 0;
    };

    for (int i = 0; i < T; ) {
        const int sl = slot_ids[i];
        int       j  = i + 1;
        while (j < T && slot_ids[j] == sl && !is_seq_start(j)) {
            ++j;
        }
        const int len = j - i;
        if (sl < 0 || sl >= max_slots || (size_t) sl >= state_work.size()) {
            runs.push_back({ sl, i, len, -1 });
            i = j;
            continue;
        }
        auto &        st = state_work[(size_t) sl];
        const int32_t pt = pos4[(size_t) i * 4];
        const int32_t ph = pos4[(size_t) i * 4 + 1];
        const int32_t pw = pos4[(size_t) i * 4 + 2];
        const bool    is_mrope_2d = (ph > pt || pw > pt);
        int64_t       ci = -1;

        if (is_seq_start(i)) {
            ci          = 0;
            st.ver_c0   = -1;
            st.ver_n    = 0;
            st.ver_pos0 = -1;
        } else if (st.ver_c0 >= 0 && st.ver_pos0 >= 0) {
            // Post-verify rollback uses temporal delta (handles M-RoPE where pos_t != logical cell).
            const int64_t dp = (int64_t) pt - (int64_t) st.ver_pos0;
            if (dp >= 1 && dp <= (int64_t) st.ver_n) {
                ci          = st.ver_c0 + dp;
                st.ver_c0   = -1;
                st.ver_n    = 0;
                st.ver_pos0 = -1;
            } else {
                return false;
            }
        } else if (st.cell > 0 && (pt > st.last_t || (pt == st.last_t && is_mrope_2d))) {
            // Strictly advancing pos_t accepts text continuations and post-image M-RoPE jumps;
            // equal pos_t is only allowed for 2D/3D M-RoPE image patch continuations (ph > pt || pw > pt),
            // rejecting duplicate/rolled-back 1D text positions (pt == st.last_t).
            ci = st.cell;
        } else {
            return false;
        }

        runs.push_back({ sl, i, len, ci });
        st.cell   = ci + len;
        st.last_t = pos4[(size_t) (j - 1) * 4];
        i         = j;
    }
    return true;
}

}  // namespace axera

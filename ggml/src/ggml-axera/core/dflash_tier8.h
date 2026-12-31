#pragma once

// Pure C++ 3-tier multi-user DFlash2 scheduler policy:
//   - NP=5..8:  8x4-start <-> 8x8  <-> batch8  (GGML_AXERA_Q36_8X8=auto|1|0)
//   - NP=9..16: 16x4-start <-> 16x8 <-> batch16 (GGML_AXERA_Q36_16X8=auto|1|0)
// Header-only with zero SDK/ggml dependencies so host unit tests exercise the exact production logic.

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace axera {
namespace dflash_tier8 {

// Parse multi-user wide-block (8x8 / 16x8) mode env:
//   0 = disable wide block / force 4-tok block (clean A/B baseline when 8x4 / 16x4 is available)
//   1 = auto (default): start in fast x4, promote x4->x8 on high accept, demote x8->x4, or drop to batch_decode
//   2 = force wide x8 block (clean A/B for pure 8x8 / 16x8)
inline int parse_8x8_env(const char * val) noexcept {
    if (!val || !val[0] || std::strcmp(val, "auto") == 0) {
        return 1;
    }
    if (std::strcmp(val, "0") == 0 || std::strcmp(val, "off") == 0 || std::strcmp(val, "false") == 0) {
        return 0;
    }
    if (std::strcmp(val, "1") == 0 || std::strcmp(val, "on") == 0 || std::strcmp(val, "true") == 0 ||
        std::atoi(val) != 0) {
        return 2;
    }
    return 1;
}

inline int parse_16x8_env(const char * val) noexcept {
    return parse_8x8_env(val);
}

inline int env_8x8_mode() noexcept {
    if (const char * v = std::getenv("GGML_AXERA_Q36_8X8"); v != nullptr) {
        return parse_8x8_env(v);
    }
    return parse_8x8_env(std::getenv("GGML_AXERA_Q38_27B_8X8"));
}

inline int env_16x8_mode() noexcept {
    return parse_16x8_env(std::getenv("GGML_AXERA_Q36_16X8"));
}

// Qwen3.6-35B-A3B defaults (Stage-2 silicon anti-oscillation tuned):
//   - Start in x4 (8x4 / 16x4)
//   - Promote x4 -> x8 at rolling tau >= 3.45 (and cumulative >= 3.35, min 3 rounds)
//   - Demote x8 -> x4 only when BOTH rolling < 4.65 AND cumulative < 5.00,
//     OR instant drop when rolling < 4.15 (down_tau - 0.50), with 16-round cooldown
//   - Close to batch_decode (batch8 / batch16) below rolling tau < 1.85 (and cumulative < 2.00, min 6 rounds)
struct thresholds {
    float close_tau       = 1.85f;  // drop to batch_decode below this rolling tau
    float up_tau          = 3.45f;  // promote x4 -> x8 at or above this rolling tau (min 3 rounds)
    float down_tau        = 4.65f;  // demote x8 -> x4 below this rolling tau (anti-oscillation gated)
    int   min_rounds      = 6;      // minimum rounds before closing to batch_decode
    int   tier_min_rounds = 3;      // minimum rounds before x4 <-> x8 transition
    int   cooldown_rounds = 16;     // hysteresis cooldown rounds after x8 -> x4 demotion
};

// NP=9..16 (16x4-start <-> 16x8 <-> batch16) default thresholds.
inline thresholds thresholds_16() noexcept {
    thresholds thr{};
    return thr;
}

enum class action : int {
    keep            = 0,
    promote_8x8     = 1,  // also promote_16x8 for NP=9..16
    demote_8x4      = 2,  // also demote_16x4 for NP=9..16
    close_to_batch8 = 3,  // also close_to_batch16 for NP=9..16
};

// Evaluate 3-tier multi-user transition for 5..8 (8x4 <-> 8x8 <-> batch8) or 9..16 (16x4 <-> 16x8 <-> batch16) slots.
//   df_wide_mode: 0=off/absent, 1=auto (adaptive), 2=forced wide (8x8 / 16x8)
//   has_narrow:   true iff both target verify_x4 and draft_x4 are loaded
//   cur_use_wide: current tier (false=x4, true=x8)
inline action evaluate(int df_wide_mode,
                       bool has_narrow,
                       bool cur_use_wide,
                       bool all_ready,
                       bool all_tier_ready,
                       bool cooldown_done,
                       float mean_win,
                       float mean_all,
                       const thresholds & thr) noexcept {
    if (all_ready && mean_win < thr.close_tau && mean_all < thr.close_tau + 0.15f) {
        return action::close_to_batch8;
    }
    if (df_wide_mode != 1 || !has_narrow || !all_tier_ready) {
        return action::keep;
    }
    if (cur_use_wide &&
        ((mean_win < thr.down_tau && mean_all < thr.down_tau + 0.35f) ||
         mean_win < thr.down_tau - 0.50f)) {
        return action::demote_8x4;
    }
    if (!cur_use_wide && cooldown_done && mean_win >= thr.up_tau && mean_all >= thr.up_tau - 0.10f) {
        return action::promote_8x8;
    }
    return action::keep;
}

}  // namespace dflash_tier8
}  // namespace axera

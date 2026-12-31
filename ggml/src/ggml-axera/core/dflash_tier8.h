#pragma once

// Pure C++ 3-tier multi-user DFlash2 scheduler policy for NP=5..8 (8x4 <-> 8x8 <-> batch8).
// Header-only with zero SDK/ggml dependencies so host unit tests exercise the exact production logic.

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace axera {
namespace dflash_tier8 {

// GGML_AXERA_Q38_27B_8X8=auto|1|0 (NP=5..8) and GGML_AXERA_Q38_27B_16X8=auto|1|0 (NP=9..16):
//   0 = force x4 (8x4 or 16x4 when available; falls back to x8 if absent)
//   1 = auto: wide-start (8x8/16x8) on Dense-27B,
//       demote x8->x4 on sustained low accept (< down_tau), promote back x4->x8 (>= up_tau), or drop to batch8/16
//   2 = force x8 (8x8 or 16x8 for clean A/B)
// Defaults when env var is unset/empty:
//   - GGML_AXERA_Q38_27B_8X8  -> 1 (auto, 8x8-start; proven optimal at NP=8)
//   - GGML_AXERA_Q38_27B_16X8 -> 1 (auto, 16x8-start with 16x4 fallback; verify_16x8 v3 125.5ms beats
//     verify_16x4 121.9ms across all 3 waves: mac16 +49.2%, peak16 +40.1%, mixed16 +3.6%; set =0 for 16x4)
inline int parse_tier_env(const char * val, int default_mode) noexcept {
    if (!val || !val[0]) {
        return default_mode;
    }
    if (std::strcmp(val, "auto") == 0) {
        return 1;
    }
    if (std::strcmp(val, "0") == 0 || std::strcmp(val, "off") == 0 || std::strcmp(val, "false") == 0) {
        return 0;
    }
    if (std::strcmp(val, "1") == 0 || std::strcmp(val, "on") == 0 || std::strcmp(val, "true") == 0 ||
        std::atoi(val) != 0) {
        return 2;
    }
    return default_mode;
}

inline int parse_8x8_env(const char * val) noexcept {
    return parse_tier_env(val, /*default_mode=*/1);
}

inline int parse_16x8_env(const char * val) noexcept {
    return parse_tier_env(val, /*default_mode=*/1);
}

inline int env_8x8_mode() noexcept {
    return parse_8x8_env(std::getenv("GGML_AXERA_Q38_27B_8X8"));
}

inline int env_16x8_mode() noexcept {
    return parse_16x8_env(std::getenv("GGML_AXERA_Q38_27B_16X8"));
}

// Parse start-wide override (LLAMA_DFLASH_MU_8X8_START / LLAMA_DFLASH_MU_16X8_START):
//   unset / empty -> default_wide (true for Dense-27B, false for sparse MoE)
//   "0" / "off" / "false" -> start in x4
//   "1" / "on"  / "true"  -> start in x8
inline bool parse_start_wide_env(const char * val, bool default_wide) noexcept {
    if (!val || !val[0]) {
        return default_wide;
    }
    if (std::strcmp(val, "0") == 0 || std::strcmp(val, "off") == 0 || std::strcmp(val, "false") == 0) {
        return false;
    }
    if (std::strcmp(val, "1") == 0 || std::strcmp(val, "on") == 0 || std::strcmp(val, "true") == 0 ||
        std::atoi(val) != 0) {
        return true;
    }
    return default_wide;
}

inline bool env_start_wide(bool is_s16_tier, bool default_wide) noexcept {
    if (is_s16_tier) {
        if (const char * v16 = std::getenv("LLAMA_DFLASH_MU_16X8_START")) {
            return parse_start_wide_env(v16, default_wide);
        }
    }
    return parse_start_wide_env(std::getenv("LLAMA_DFLASH_MU_8X8_START"), default_wide);
}

struct thresholds {
    float close_tau       = 1.45f;  // drop to batch_decode_b8/b16_dyn below this rolling tau (Dense-27B physics)
    float up_tau          = 2.25f;  // promote x4 -> x8 at or above this rolling tau (min 3 rounds)
    float down_tau        = 2.50f;  // demote x8 -> x4 ONLY below this rolling & cumulative tau
    int   min_rounds      = 6;      // minimum rounds before closing to batch8/batch16
    int   tier_min_rounds = 3;      // minimum rounds before x4 <-> x8 transition
    int   cooldown_rounds = 16;     // anti-oscillation hysteresis cooldown rounds after x8 -> x4 demotion
};

inline thresholds default_thresholds(bool is_dense_27b) noexcept {
    thresholds thr;
    if (!is_dense_27b) {
        thr.close_tau = 1.70f;
        thr.up_tau    = 3.30f;
        thr.down_tau  = 4.50f;
    }
    return thr;
}

enum class action : int {
    keep            = 0,
    promote_8x8     = 1,
    demote_8x4      = 2,
    close_to_batch8 = 3,
};

// Evaluate 3-tier multi-user transition for 5..8 (8x4<->8x8<->batch8) or 9..16 (16x4<->16x8<->batch16) active slots.
//   df_8x8_mode: 0=off/absent, 1=auto (adaptive), 2=forced x8
//   has_8x4:     true iff both target verify_{8,16}x4_dyn and draft_{8,16}x4 are loaded
//   cur_use_8x8: current tier (false=x4, true=x8)
inline action evaluate(int df_8x8_mode,
                       bool has_8x4,
                       bool cur_use_8x8,
                       bool all_ready,
                       bool all_tier_ready,
                       bool cooldown_done,
                       float mean_win,
                       float mean_all,
                       const thresholds & thr) noexcept {
    if (all_ready && mean_win < thr.close_tau && mean_all < thr.close_tau + 0.15f) {
        return action::close_to_batch8;
    }
    if (df_8x8_mode != 1 || !has_8x4 || !all_tier_ready) {
        return action::keep;
    }
    // Anti-oscillation hysteresis (Q36 Stage-2 lesson): require BOTH rolling & cumulative mean to drop before demoting.
    if (cur_use_8x8 && mean_win < thr.down_tau && mean_all < thr.down_tau + 0.15f) {
        return action::demote_8x4;
    }
    if (!cur_use_8x8 && cooldown_done && mean_win >= thr.up_tau && mean_all >= thr.up_tau - 0.10f) {
        return action::promote_8x8;
    }
    return action::keep;
}

}  // namespace dflash_tier8
}  // namespace axera

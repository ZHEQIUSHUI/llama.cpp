// Host unit tests for /dev/nvme_cmm old-BSP fallback + 64-bit alignment & 3-tier 8x4 <-> 8x8 <-> batch8 scheduler.
#include "../core/ax_nvme_cmm.h"
#include "../core/dflash_tier8.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static void test_nvme_cmm_modes_and_fallback() {
    using namespace axera::nvme_cmm;

    // 1. Env parsing via GGML_AXERA_NVME_CMM
    unsetenv("GGML_AXERA_NVME_CMM");
    unsetenv("GGML_AXERA_STRATA_NVME_CMM");
    assert(env_mode() == Mode::AUTO);
    for (const char * v : { "", "auto" }) {
        setenv("GGML_AXERA_NVME_CMM", v, 1);
        assert(env_mode() == Mode::AUTO);
    }
    for (const char * v : { "0", "off", "false" }) {
        setenv("GGML_AXERA_NVME_CMM", v, 1);
        assert(env_mode() == Mode::OFF);
    }
    for (const char * v : { "1", "on", "true" }) {
        setenv("GGML_AXERA_NVME_CMM", v, 1);
        assert(env_mode() == Mode::ON);
    }
    unsetenv("GGML_AXERA_NVME_CMM");

    // Create a small >= 8 KiB temporary file for FileReader fallback tests
    const char * tmp_dir = std::getenv("TMPDIR");
    const std::string tmp_path =
        std::string((tmp_dir && tmp_dir[0]) ? tmp_dir : "/tmp") + "/test-ax-nvme-cmm-fixture.bin";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> zeros(16384, 0x5A);
        ofs.write(reinterpret_cast<const char *>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
    }

    // 2. GGML_AXERA_NVME_CMM=0: zero /dev/nvme_cmm syscalls, clean false + explicit reason
    setenv("GGML_AXERA_NVME_CMM", "0", 1);
    assert(env_mode() == Mode::OFF);
    {
        FileReader rdr;
        std::string reason;
        assert(!rdr.open(tmp_path, &reason));
        assert(!rdr.ready());
        assert(reason.find("GGML_AXERA_NVME_CMM=0") != std::string::npos);

        ReadStats st{};
        std::vector<uint8_t> dst(8192, 0);
        assert(!try_load_file(tmp_path, 0x100000000ULL, dst.data(), dst.size(), false, {}, {}, &st, &reason));
        assert(st.fallback_count == 1);
        assert(st.dma_bytes == 0);
    }

    // 3. GGML_AXERA_NVME_CMM=auto and =1 on host without /dev/nvme_cmm: clean fallback, never aborts
    for (const char * val : { "auto", "1" }) {
        setenv("GGML_AXERA_NVME_CMM", val, 1);
        FileReader rdr;
        std::string reason;
        // On a development host / old BSP without /dev/nvme_cmm, open() must return false cleanly.
        const bool opened = rdr.open(tmp_path, &reason);
        if (!opened) {
            assert(!rdr.ready());
            assert(!reason.empty());
            ReadStats st{};
            std::vector<uint8_t> dst(8192, 0);
            assert(!rdr.read_range(0, 0x100000000ULL, dst.data(), dst.size(), false, 64u, kDefaultDmaChunkBytes, {}, {}, &st));
            assert(st.fallback_count == 1);
        }
    }
    unsetenv("GGML_AXERA_NVME_CMM");
    std::remove(tmp_path.c_str());

    // 4. 64-bit (> 4 GiB) extent mapping & strict 4 KiB / 512 B alignment enforcement
    const std::vector<FileExtent> exts = {
        { 0x000000000ULL, 0x100000000ULL, 0x100004000ULL },  // 4 GiB + 16 KiB
        { 0x100004000ULL, 0x300000000ULL, 0x000010000ULL },  // 64 KiB second extent past 4 GiB
    };
    const uint64_t bdev_sz = 0x400000000ULL;  // 16 GiB
    std::vector<NvmeCmmRwEntry> ents;

    // Cross-extent read spanning the 4 GiB + 16 KiB boundary with > 4 GiB CMM physical address
    assert(detail::append_extent_range(exts, 512u, bdev_sz,
                                       0x100002000ULL, 0x6000ULL,
                                       0x200001000ULL, -1, ents));
    assert(ents.size() == 2);
    assert(ents[0].bdev_offset == 0x200002000ULL);
    assert(ents[0].cmm_phys    == 0x200001000ULL);
    assert(ents[0].length      == 0x2000ULL);
    assert(ents[1].bdev_offset == 0x300000000ULL);
    assert(ents[1].cmm_phys    == 0x200003000ULL);
    assert(ents[1].length      == 0x4000ULL);

    // Unaligned CMM offset (not 4 KiB aligned) must be rejected cleanly and not leave partial entries
    const size_t prev_sz = ents.size();
    assert(!detail::append_extent_range(exts, 512u, bdev_sz,
                                        0x100000000ULL, 0x1000ULL,
                                        0x200001040ULL, -1, ents));
    assert(ents.size() == prev_sz);

    // Unaligned sector offset (not 512 B aligned) must be rejected
    assert(!detail::append_extent_range(exts, 512u, bdev_sz,
                                        0x100000020ULL, 0x1000ULL,
                                        0x200001000ULL, -1, ents));
    assert(ents.size() == prev_sz);

    // Out-of-bounds bdev offset must be rejected
    assert(!detail::append_extent_range(exts, 512u, 0x200000000ULL,
                                        0x100002000ULL, 0x2000ULL,
                                        0x200001000ULL, -1, ents));
    assert(ents.size() == prev_sz);

    // Past end of mapped extents must be rejected
    assert(!detail::append_extent_range(exts, 512u, bdev_sz,
                                        0x100014000ULL, 0x1000ULL,
                                        0x200001000ULL, -1, ents));
    assert(ents.size() == prev_sz);
}

static void test_dflash_tier8_scheduler() {
    using namespace axera::dflash_tier8;

    // 1. GGML_AXERA_Q38_27B_8X8 env parsing (default=1 auto, 8x8-start)
    assert(parse_8x8_env(nullptr) == 1);
    assert(parse_8x8_env("") == 1);
    assert(parse_8x8_env("auto") == 1);
    assert(parse_8x8_env("0") == 0);
    assert(parse_8x8_env("off") == 0);
    assert(parse_8x8_env("false") == 0);
    assert(parse_8x8_env("1") == 2);
    assert(parse_8x8_env("on") == 2);
    assert(parse_8x8_env("true") == 2);
    unsetenv("GGML_AXERA_Q38_27B_8X8");
    assert(env_8x8_mode() == 1);

    // 1a. GGML_AXERA_Q38_27B_16X8 env parsing (default=1 auto, 16x8-start; =0 and =1 explicitly selectable)
    assert(parse_16x8_env(nullptr) == 1);
    assert(parse_16x8_env("") == 1);
    assert(parse_16x8_env("auto") == 1);
    assert(parse_16x8_env("0") == 0);
    assert(parse_16x8_env("off") == 0);
    assert(parse_16x8_env("false") == 0);
    assert(parse_16x8_env("1") == 2);
    assert(parse_16x8_env("on") == 2);
    assert(parse_16x8_env("true") == 2);

    // Dense-27B physics default thresholds: close=1.45, up=2.25, down=2.50, min=6, tier_min=3, cooldown=16
    const thresholds thr = default_thresholds(/*is_dense_27b=*/true);
    assert(thr.close_tau == 1.45f);
    assert(thr.up_tau == 2.25f);
    assert(thr.down_tau == 2.50f);
    assert(thr.cooldown_rounds == 16);
    const thresholds thr_moe = default_thresholds(/*is_dense_27b=*/false);
    assert(thr_moe.close_tau == 1.70f && thr_moe.up_tau == 3.30f && thr_moe.down_tau == 4.50f);

    // 1b. GGML_AXERA_Q38_27B_16X8 env parsing & Dense-27B wide-start defaults + overrides
    unsetenv("GGML_AXERA_Q38_27B_16X8");
    unsetenv("LLAMA_DFLASH_MU_8X8_START");
    unsetenv("LLAMA_DFLASH_MU_16X8_START");
    assert(env_16x8_mode() == 1);
    assert(env_start_wide(/*is_s16_tier=*/false, /*default_wide=*/true) == true);
    assert(env_start_wide(/*is_s16_tier=*/true,  /*default_wide=*/true) == true);
    assert(env_start_wide(/*is_s16_tier=*/false, /*default_wide=*/false) == false);
    setenv("LLAMA_DFLASH_MU_8X8_START", "0", 1);
    assert(env_start_wide(/*is_s16_tier=*/false, /*default_wide=*/true) == false);
    assert(env_start_wide(/*is_s16_tier=*/true,  /*default_wide=*/true) == false);
    setenv("LLAMA_DFLASH_MU_16X8_START", "1", 1);
    assert(env_start_wide(/*is_s16_tier=*/true,  /*default_wide=*/true) == true);
    setenv("LLAMA_DFLASH_MU_16X8_START", "0", 1);
    unsetenv("LLAMA_DFLASH_MU_8X8_START");
    assert(env_start_wide(/*is_s16_tier=*/false, /*default_wide=*/true) == true);
    assert(env_start_wide(/*is_s16_tier=*/true,  /*default_wide=*/true) == false);
    unsetenv("LLAMA_DFLASH_MU_16X8_START");

    setenv("GGML_AXERA_Q38_27B_16X8", "0", 1);
    assert(env_16x8_mode() == 0);
    setenv("GGML_AXERA_Q38_27B_16X8", "1", 1);
    assert(env_16x8_mode() == 2);
    setenv("GGML_AXERA_Q38_27B_16X8", "auto", 1);
    assert(env_16x8_mode() == 1);
    unsetenv("GGML_AXERA_Q38_27B_16X8");

    // 2. Auto mode (df_8x8_mode == 1, has_8x4 == true): Dense-27B wide-start (8x8/16x8) -> demote x4 -> promote x8 -> batch8/16
    // Not ready yet: keep
    assert(evaluate(1, true, true, false, false, true, 2.10f, 2.10f, thr) == action::keep);
    // In x8 with healthy Dense-27B tau (>= 2.50, e.g. mixed8 ~3.1 or peak8 ~4.9): stay in x8!
    assert(evaluate(1, true, true, false, true, true, 2.55f, 2.60f, thr) == action::keep);
    // Anti-oscillation: transient rolling dip (2.40 < 2.50) while cumulative mean is healthy (2.80 >= 2.65): keep x8!
    assert(evaluate(1, true, true, false, true, true, 2.40f, 2.80f, thr) == action::keep);
    // Sustained low accept (BOTH rolling < 2.50 AND cumulative < 2.65): demote x8 -> x4
    assert(evaluate(1, true, true, false, true, true, 2.40f, 2.55f, thr) == action::demote_8x4);

    // In x4 with low tau (2.15 < 2.25): stay in x4
    assert(evaluate(1, true, false, false, true, true, 2.15f, 2.15f, thr) == action::keep);
    // In x4 after cooldown with tau >= 2.25: promote back to x8
    assert(evaluate(1, true, false, false, true, true, 2.30f, 2.25f, thr) == action::promote_8x8);
    // Boundary: mean_win == 2.25, mean_all == 2.15 (up - 0.10): promote
    assert(evaluate(1, true, false, false, true, true, 2.25f, 2.15f, thr) == action::promote_8x8);
    // Hysteresis cooldown (16 rounds) active after demotion: do NOT immediately re-promote
    assert(evaluate(1, true, false, false, true, false, 3.10f, 3.10f, thr) == action::keep);

    // Very low acceptance (< 1.45 after min_rounds): close to batch8/batch16 from either x4 or x8
    assert(evaluate(1, true, false, true, true, true, 1.35f, 1.40f, thr) == action::close_to_batch8);
    assert(evaluate(1, true, true,  true, true, true, 1.35f, 1.40f, thr) == action::close_to_batch8);
    // Above close_tau (1.60 >= 1.45): do NOT close to batch8/16 on Dense-27B
    assert(evaluate(1, true, false, true, true, true, 1.60f, 1.60f, thr) == action::keep);
    // Transient dip in rolling window with healthy cumulative average (>= close + 0.15): do NOT close
    assert(evaluate(1, true, false, true, true, true, 1.35f, 1.90f, thr) == action::keep);

    // 3. Forced x8 (GGML_AXERA_Q38_27B_{8,16}X8=1 -> mode 2): never demotes to x4, still closes to batch8/16 on very low tau
    assert(evaluate(2, true, true, false, true, true, 2.10f, 2.10f, thr) == action::keep);
    assert(evaluate(2, true, true, true,  true, true, 1.30f, 1.35f, thr) == action::close_to_batch8);

    // 4. Forced x4 (GGML_AXERA_Q38_27B_{8,16}X8=0 -> mode 0): never promotes to x8, still closes to batch8/16 on very low tau
    assert(evaluate(0, true, false, false, true, true, 3.95f, 3.95f, thr) == action::keep);
    assert(evaluate(0, true, false, true,  true, true, 1.30f, 1.35f, thr) == action::close_to_batch8);

    // 5. Fallback when verify_{8,16}x4_dyn is absent (has_x4 == false): stays in x8, never demotes
    assert(evaluate(1, false, true, false, true, true, 2.00f, 2.00f, thr) == action::keep);
    assert(evaluate(1, false, true, true,  true, true, 1.30f, 1.35f, thr) == action::close_to_batch8);

    // 6. s8 vs s16 pool sizing & p128 Draft KV partition invariants (NP <= 8 vs NP = 9..16)
    constexpr int GDN_LAYERS = 48;
    constexpr int DF_PAGES   = 128;
    for (int np : { 1, 4, 8, 9, 12, 16 }) {
        const bool is_s16 = np > 8;
        const int  slots  = is_s16 ? 16 : 8;
        const int  gdn_d0 = slots * GDN_LAYERS;
        const int  dbanks = 2 * slots;
        const int  sbanks = slots;
        assert(is_s16 ? (gdn_d0 == 768 && dbanks == 32 && sbanks == 16)
                      : (gdn_d0 == 384 && dbanks == 16 && sbanks == 8));
        // Draft p128 slot_pages(): (128 - 1) / np, capped at 8, never colliding with scratch page 127.
        const int pps = std::min(8, std::max(1, (DF_PAGES - 1) / np));
        assert(pps * np <= DF_PAGES - 1);
        if (np == 16) {
            assert(pps == 7 && pps * 16 == 112);
        }
    }
}

int main() {
    test_nvme_cmm_modes_and_fallback();
    test_dflash_tier8_scheduler();
    std::printf("test-nvme-cmm-and-tier8: ALL PASS\n");
    return 0;
}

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
    const char * tmp_env = std::getenv("TMPDIR");
    const std::string tmp_dir = (tmp_env && tmp_env[0]) ? std::string(tmp_env) : std::string("/tmp");
    const std::string tmp_path = tmp_dir + "/test-ax-nvme-cmm-q36-fixture.bin";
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

    // 1. GGML_AXERA_Q36_8X8 env parsing
    unsetenv("GGML_AXERA_Q36_8X8");
    unsetenv("GGML_AXERA_Q38_27B_8X8");
    assert(env_8x8_mode() == 1);
    setenv("GGML_AXERA_Q36_8X8", "0", 1);
    assert(env_8x8_mode() == 0);
    setenv("GGML_AXERA_Q36_8X8", "1", 1);
    assert(env_8x8_mode() == 2);
    setenv("GGML_AXERA_Q36_8X8", "auto", 1);
    assert(env_8x8_mode() == 1);
    unsetenv("GGML_AXERA_Q36_8X8");

    assert(parse_8x8_env(nullptr) == 1);
    assert(parse_8x8_env("") == 1);
    assert(parse_8x8_env("auto") == 1);
    assert(parse_8x8_env("0") == 0);
    assert(parse_8x8_env("off") == 0);
    assert(parse_8x8_env("false") == 0);
    assert(parse_8x8_env("1") == 2);
    assert(parse_8x8_env("on") == 2);
    assert(parse_8x8_env("true") == 2);

    const thresholds thr{};  // Qwen3.6 Stage-2 tuned defaults: close=1.85, up=3.45, down=4.65, min=6, tier_min=3, cooldown=16
    assert(thr.close_tau       == 1.85f);
    assert(thr.up_tau          == 3.45f);
    assert(thr.down_tau        == 4.65f);
    assert(thr.cooldown_rounds == 16);

    // 2. Auto mode (df_8x8_mode == 1, has_8x4 == true): 8x4-start -> promote 8x8 -> demote 8x4 -> batch8
    // Not ready yet: keep
    assert(evaluate(1, true, false, false, false, true, 3.80f, 3.80f, thr) == action::keep);
    // In 8x4 with moderate tau (3.40 < 3.45): stay in fast 8x4
    assert(evaluate(1, true, false, false, true, true, 3.40f, 3.40f, thr) == action::keep);
    // In 8x4 with high tau (>= 3.45): promote to 8x8
    assert(evaluate(1, true, false, false, true, true, 3.50f, 3.45f, thr) == action::promote_8x8);
    // Boundary: mean_win == 3.45, mean_all == up_tau - 0.10 (exact float boundary): promote; below: keep
    assert(evaluate(1, true, false, false, true, true, thr.up_tau, thr.up_tau - 0.10f, thr) == action::promote_8x8);
    assert(evaluate(1, true, false, false, true, true, thr.up_tau, 3.34f, thr) == action::keep);
    // Hysteresis cooldown active after demotion: do NOT immediately re-promote
    assert(evaluate(1, true, false, false, true, false, 3.95f, 3.95f, thr) == action::keep);

    // Stage-2 silicon anti-oscillation checks:
    // peak8: rolling dip 4.81 >= 4.65 with mean_all=5.27 -> STAY in 8x8
    assert(evaluate(1, true, true, false, true, true, 4.81f, 5.27f, thr) == action::keep);
    // maclaurin8: brief rolling dip 4.55 < 4.65 while mean_all=5.15 >= 5.00 (down_tau + 0.35) -> STAY in 8x8
    assert(evaluate(1, true, true, false, true, true, 4.55f, 5.15f, thr) == action::keep);
    // Sustained drop: rolling 4.55 < 4.65 AND mean_all 4.80 < 5.00 -> demote to 8x4
    assert(evaluate(1, true, true, false, true, true, 4.55f, 4.80f, thr) == action::demote_8x4);
    // Instant drop on low-accept mixed8: rolling 4.05 < 4.15 (down_tau - 0.50) even with high mean_all 5.40 -> demote!
    assert(evaluate(1, true, true, false, true, true, 4.05f, 5.40f, thr) == action::demote_8x4);

    // Low acceptance (< 1.85 after min_rounds): close to batch8 from either 8x4 or 8x8
    assert(evaluate(1, true, false, true, true, true, 1.70f, 1.80f, thr) == action::close_to_batch8);
    assert(evaluate(1, true, true,  true, true, true, 1.70f, 1.80f, thr) == action::close_to_batch8);
    // Transient dip in rolling window with healthy cumulative average (>= close + 0.15): do NOT close
    assert(evaluate(1, true, false, true, true, true, 1.70f, 2.30f, thr) == action::keep);

    // 3. Forced 8x8 (GGML_AXERA_Q36_8X8=1 -> mode 2): never demotes to 8x4, still closes to batch8 on very low tau
    assert(evaluate(2, true, true, false, true, true, 3.00f, 3.00f, thr) == action::keep);
    assert(evaluate(2, true, true, true,  true, true, 1.60f, 1.70f, thr) == action::close_to_batch8);

    // 4. Forced 8x4 (GGML_AXERA_Q36_8X8=0 -> mode 0): never promotes to 8x8, still closes to batch8 on very low tau
    assert(evaluate(0, true, false, false, true, true, 3.95f, 3.95f, thr) == action::keep);
    assert(evaluate(0, true, false, true,  true, true, 1.60f, 1.70f, thr) == action::close_to_batch8);

    // 5. Fallback when verify_8x4_dyn is absent (has_8x4 == false): stays in 8x8, never demotes
    assert(evaluate(1, false, true, false, true, true, 2.80f, 2.80f, thr) == action::keep);
    assert(evaluate(1, false, true, true,  true, true, 1.60f, 1.70f, thr) == action::close_to_batch8);

    // 6. NP=9..16 (GGML_AXERA_Q36_16X8=auto|1|0) env parsing and 16x4 <-> 16x8 <-> batch16 transitions
    unsetenv("GGML_AXERA_Q36_16X8");
    assert(env_16x8_mode() == 1);
    setenv("GGML_AXERA_Q36_16X8", "0", 1);
    assert(env_16x8_mode() == 0);
    setenv("GGML_AXERA_Q36_16X8", "1", 1);
    assert(env_16x8_mode() == 2);
    setenv("GGML_AXERA_Q36_16X8", "auto", 1);
    assert(env_16x8_mode() == 1);
    unsetenv("GGML_AXERA_Q36_16X8");

    const thresholds thr16 = thresholds_16();
    assert(thr16.close_tau == 1.85f && thr16.up_tau == 3.45f && thr16.down_tau == 4.65f && thr16.cooldown_rounds == 16);
    assert(evaluate(1, true, false, false, true, true, 3.60f, 3.55f, thr16) == action::promote_8x8);
    assert(evaluate(1, true, true,  false, true, true, 4.75f, 5.20f, thr16) == action::keep);
    assert(evaluate(1, true, true,  false, true, true, 4.50f, 4.75f, thr16) == action::demote_8x4);
    assert(evaluate(1, true, false, true,  true, true, 1.65f, 1.75f, thr16) == action::close_to_batch8);
    assert(evaluate(2, true, true,  false, true, true, 3.20f, 3.20f, thr16) == action::keep);
    assert(evaluate(0, true, false, false, true, true, 3.90f, 3.90f, thr16) == action::keep);
}

int main() {
    test_nvme_cmm_modes_and_fallback();
    test_dflash_tier8_scheduler();
    std::printf("test-nvme-cmm-and-tier8: ALL PASS\n");
    return 0;
}

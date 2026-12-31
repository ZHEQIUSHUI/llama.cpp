// Host unit tests for Qwen4-35B-A3B Phase B:
//   1. NP=16 pool sizing (1 / 8 / 16) & 16-slot / 32-delta-bank indexing isolation
//   2. Adaptive 3-tier NP=9..16 scheduler (16x4 <-> 16x8 <-> batch16)
//   3. OS RAM PLE Hot-Row Cache (auto sizing, 0-byte disabled path, pread bit-exactness,
//      16-thread concurrent seqlock read/write/eviction stress test)

#include "../qwen4exp_dflash2.h"
#include "../qwen4exp_ple_ram_cache.h"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

using namespace axera::qwen4exp_ple_ram;
using namespace axera::qwen4exp_np16;
using namespace qwen4exp_dflash2;

static void test_pool_sizing_and_indexing() {
    // 1) Zero-regression pool tier selection
    assert(select_pool_slots(1) == 1);
    for (int np = 2; np <= 8; ++np) {
        assert(select_pool_slots(np) == 8);
    }
    for (int np = 9; np <= 16; ++np) {
        assert(select_pool_slots(np) == 16);
    }

    // 2) 16-slot x 2 ping-pong delta bank bijection onto [0, 32)
    bool seen[32] = {};
    for (int sid = 0; sid < MAX_SLOTS; ++sid) {
        for (int b = 0; b < 2; ++b) {
            const int idx = delta_pool_index(sid, b);
            assert(idx >= 0 && idx < 32);
            assert(!seen[idx]);
            seen[idx] = true;
        }
    }
    for (int i = 0; i < 32; ++i) {
        assert(seen[i]);
    }

    // 3) 16-slot isolated PLE state shift & Draft KV ring indexing (all slots 0..15 incl. sid=14,15)
    constexpr size_t PLE_SLOT_ELEMS = (size_t) DF2_PLE_HIST * DF2_PLE_WIDTH;
    std::vector<uint16_t> ple_pool((size_t) MAX_SLOTS * PLE_SLOT_ELEMS, 0u);
    std::vector<dflash2_kv_ring> rings((size_t) MAX_SLOTS);
    for (int sid = 0; sid < MAX_SLOTS; ++sid) {
        rings[(size_t) sid].reset();
        uint16_t * slot_ple = ple_pool.data() + (size_t) sid * PLE_SLOT_ELEMS;
        // Fill initial state with unique slot-tagged pattern
        for (int r = 0; r < DF2_PLE_HIST; ++r) {
            slot_ple[(size_t) r * DF2_PLE_WIDTH] = (uint16_t) ((sid << 8) | r);
        }
        // Commit 1..4 accepted rows depending on sid
        const int n_acc = 1 + (sid % 4);
        std::vector<uint16_t> ple_norm((size_t) n_acc * DF2_PLE_WIDTH, 0u);
        for (int k = 0; k < n_acc; ++k) {
            ple_norm[(size_t) k * DF2_PLE_WIDTH] = (uint16_t) (0xA000u | (sid << 4) | k);
        }
        dflash2_commit_ple_state(slot_ple, ple_norm.data(), n_acc);
        // Record distinct positions in each slot's KV ring
        for (int p = 0; p < 16 + sid * 3; ++p) {
            rings[(size_t) sid].record(dflash2_kv_ring::slot_of(p), p);
        }
    }
    // Verify ZERO cross-slot corruption across all 16 slots
    for (int sid = 0; sid < MAX_SLOTS; ++sid) {
        const uint16_t * slot_ple = ple_pool.data() + (size_t) sid * PLE_SLOT_ELEMS;
        const int n_acc = 1 + (sid % 4);
        for (int r = 0; r < DF2_PLE_HIST - n_acc; ++r) {
            assert(slot_ple[(size_t) r * DF2_PLE_WIDTH] == (uint16_t) ((sid << 8) | (r + n_acc)));
        }
        for (int k = 0; k < n_acc; ++k) {
            const int dst_r = DF2_PLE_HIST - n_acc + k;
            assert(slot_ple[(size_t) dst_r * DF2_PLE_WIDTH] == (uint16_t) (0xA000u | (sid << 4) | k));
        }
        const int max_p = 16 + sid * 3 - 1;
        assert(rings[(size_t) sid].pos[(size_t) max_p] == max_p);
        assert(rings[(size_t) sid].active_tiles() == 1);
    }

    std::printf("[PASS] test_pool_sizing_and_indexing (16 slots, 32 delta banks, isolated PLE+KV)\n");
}

static void test_tier16_scheduler() {
    const tier16_thresholds thr{};
    // Default thresholds match spec
    assert(thr.close_tau > 1.84f && thr.close_tau < 1.86f);
    assert(thr.up_tau > 3.44f && thr.up_tau < 3.46f);
    assert(thr.down_tau > 4.79f && thr.down_tau < 4.81f);

    // Auto mode (1): start in 16x4, promote to 16x8 when mean_win >= 3.45 && mean_all >= 3.35
    assert(eval_tier16(1, true, false, false, true, true, 3.50f, 3.40f, thr) == tier16_action::promote_16x8);
    // Do NOT promote if mean_all < 3.35
    assert(eval_tier16(1, true, false, false, true, true, 3.50f, 3.30f, thr) == tier16_action::keep);
    // Do NOT promote during cooldown or before min 3 rounds
    assert(eval_tier16(1, true, false, false, true, false, 3.90f, 3.80f, thr) == tier16_action::keep);
    assert(eval_tier16(1, true, false, false, false, true, 3.90f, 3.80f, thr) == tier16_action::keep);
    // Demote 16x8 -> 16x4 when mean_win < 4.80
    assert(eval_tier16(1, true, true, false, true, true, 4.70f, 4.60f, thr) == tier16_action::demote_16x4);
    // Stay in 16x8 when mean_win >= 4.80
    assert(eval_tier16(1, true, true, true, true, true, 5.20f, 5.00f, thr) == tier16_action::keep);
    // Close to batch16 when tau < 1.85 (and mean_all < 2.00)
    assert(eval_tier16(1, true, false, true, true, true, 1.70f, 1.80f, thr) == tier16_action::close_to_batch16);
    // Forced 16x8 (mode == 2): never demotes or closes
    assert(eval_tier16(2, true, true, true, true, true, 1.20f, 1.20f, thr) == tier16_action::keep);
    // Disabled 16x8 (mode == 0): never promotes to 16x8, can still close to batch16
    assert(eval_tier16(0, true, false, false, true, true, 3.90f, 3.85f, thr) == tier16_action::keep);
    assert(eval_tier16(0, true, false, true, true, true, 1.50f, 1.60f, thr) == tier16_action::close_to_batch16);

    std::printf("[PASS] test_tier16_scheduler (16x4 <-> 16x8 <-> batch16 hysteresis)\n");
}

static void test_ple_ram_cache_budget_and_zero_alloc() {
    assert(compute_auto_ram_mib(-1) == 256);
    assert(compute_auto_ram_mib(4096) == 256);
    assert(compute_auto_ram_mib(1536) == 256);
    assert(compute_auto_ram_mib(1535) == 128);
    assert(compute_auto_ram_mib(1024) == 128);
    assert(compute_auto_ram_mib(1023) == 0);

    assert(parse_budget_mib(nullptr, 4096) == 256);
    assert(parse_budget_mib("", 4096) == 256);
    assert(parse_budget_mib("auto", 4096) == 256);
    assert(parse_budget_mib("auto", 1200) == 128);
    assert(parse_budget_mib("auto", 800) == 0);
    assert(parse_budget_mib("0", 4096) == 0);
    assert(parse_budget_mib("off", 4096) == 0);
    assert(parse_budget_mib("false", 4096) == 0);
    assert(parse_budget_mib("384", 800) == 384);

    // 256 MiB / 384 B = 699,050 -> largest power-of-2 = 524,288 sets -> 1,048,576 slots (192 MiB)
    assert(compute_num_sets(256) == 524288u);
    assert(compute_num_sets(0) == 0u);

    // Budget == 0 must allocate 0 bytes
    HotRowCache disabled;
    const uint8_t dummy[136] = {};
    assert(!disabled.init("", 0, 1024, 136, 0, dummy));
    assert(!disabled.enabled());
    assert(disabled.alloc_bytes() == 0u);

    std::printf("[PASS] test_ple_ram_cache_budget_and_zero_alloc\n");
}

static void fill_deterministic_row(uint64_t row_idx, uint8_t * dst, size_t row_bytes) {
    uint64_t x = row_idx * 0x9E3779B97F4A7C15ULL ^ 0xD1B54A32D192ED03ULL;
    for (size_t i = 0; i < row_bytes; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        dst[i] = (uint8_t) ((x * 0x2545F4914F6CDD1DULL) >> 56);
    }
    // Embed row_idx checksum at start & end to catch any partial/torn read immediately
    std::memcpy(dst, &row_idx, sizeof(row_idx));
    const uint64_t inv = ~row_idx;
    std::memcpy(dst + row_bytes - sizeof(inv), &inv, sizeof(inv));
}

static void test_ple_ram_cache_pread_and_concurrency() {
    constexpr uint64_t kRows     = 4096;
    constexpr size_t   kRowBytes = 136;   // Exact Qwen4 Q8_0[128] row byte size
    constexpr uint64_t kFileOff  = 4096;  // Non-zero GGUF tensor offset

    std::vector<uint8_t> ref((size_t) kRows * kRowBytes);
    for (uint64_t r = 0; r < kRows; ++r) {
        fill_deterministic_row(r, ref.data() + r * kRowBytes, kRowBytes);
    }

    char tmpl[] = "/tmp/qwen4_ple_ram_cache_test_XXXXXX";
    const int wfd = ::mkstemp(tmpl);
    assert(wfd >= 0);
    const std::string path(tmpl);

    // Write 4096-byte header + kRows * 136 B payload
    std::vector<uint8_t> hdr(kFileOff, 0x5Au);
    assert(::write(wfd, hdr.data(), hdr.size()) == (ssize_t) hdr.size());
    size_t written = 0;
    while (written < ref.size()) {
        const ssize_t n = ::write(wfd, ref.data() + written, ref.size() - written);
        assert(n > 0);
        written += (size_t) n;
    }
    ::close(wfd);

    // 1) Bit-exact cold miss (pread) -> warm hit verification
    {
        HotRowCache cache;
        // 1 MiB -> 2048 sets x 2 ways = 4096 slots
        assert(cache.init(path, kFileOff, kRows, kRowBytes, 1, nullptr));
        assert(cache.enabled());
        assert(cache.using_pread());
        assert(cache.num_sets() == 2048u);

        uint8_t buf[kRowBytes];
        uint64_t h = 0, m = 0;
        for (uint64_t r = 0; r < 512; ++r) {
            bool hit = true;
            assert(cache.get_row(r, buf, hit));
            assert(!hit);
            ++m;
            assert(std::memcmp(buf, ref.data() + r * kRowBytes, kRowBytes) == 0);
            // Immediate re-lookup of the same row must be a guaranteed hit
            assert(cache.get_row(r, buf, hit));
            assert(hit);
            ++h;
            assert(std::memcmp(buf, ref.data() + r * kRowBytes, kRowBytes) == 0);
        }
        uint64_t warm_h = 0, warm_m = 0;
        for (uint64_t r = 0; r < 512; ++r) {
            bool hit = false;
            assert(cache.get_row(r, buf, hit));
            if (hit) ++warm_h; else ++warm_m;
            assert(std::memcmp(buf, ref.data() + r * kRowBytes, kRowBytes) == 0);
        }
        // In 2048 2-way sets, 512 keys have ~98-99% residency (only rare 3-way hash collisions evict)
        assert(warm_h >= 490u);
        cache.record_stats(h + warm_h, m + warm_m);
        assert(cache.lookups() == 1536u);
        assert(cache.hit_rate_pct() > 64.0);

        // Out-of-bounds row rejected cleanly
        bool hit = true;
        assert(!cache.get_row(kRows, buf, hit));
        assert(!hit);
    }

    // 2) Fallback-base mode (no fd) bit-exactness
    {
        HotRowCache cache;
        assert(cache.init("", 0, kRows, kRowBytes, 1, ref.data()));
        assert(cache.enabled());
        assert(!cache.using_pread());
        uint8_t buf[kRowBytes];
        bool hit = true;
        assert(cache.get_row(1234, buf, hit));
        assert(!hit);
        assert(std::memcmp(buf, ref.data() + 1234 * kRowBytes, kRowBytes) == 0);
        assert(cache.get_row(1234, buf, hit));
        assert(hit);
        assert(std::memcmp(buf, ref.data() + 1234 * kRowBytes, kRowBytes) == 0);
    }

    // 3) 16-thread concurrent read/miss/eviction stress test (1 MiB cache over 4096 rows,
    //    80% Zipf-like hot set + 20% full-range evictions = heavy concurrent seqlock contention)
    {
        HotRowCache cache;
        assert(cache.init(path, kFileOff, kRows, kRowBytes, 1, nullptr));
        constexpr int kThreads = 16;
        constexpr int kIters   = 25000;
        std::atomic<uint64_t> errors{ 0u };
        std::vector<std::thread> workers;
        workers.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&, t]() {
                std::mt19937_64 rng(0xC0FFEE1234ULL + (uint64_t) t * 7919ULL);
                uint8_t buf[kRowBytes];
                uint64_t lh = 0, lm = 0;
                for (int i = 0; i < kIters; ++i) {
                    const uint64_t pick = rng();
                    // 75% hot rows [0..255] (high read/write collision), 25% full [0..4095] (eviction pressure)
                    const uint64_t row = ((pick & 3u) != 0u) ? (pick % 256u) : (pick % kRows);
                    bool hit = false;
                    if (!cache.get_row(row, buf, hit) ||
                        std::memcmp(buf, ref.data() + row * kRowBytes, kRowBytes) != 0) {
                        errors.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                    if (hit) ++lh; else ++lm;
                }
                cache.record_stats(lh, lm);
            });
        }
        for (auto & th : workers) {
            th.join();
        }
        assert(errors.load() == 0u);
        assert(cache.lookups() == (uint64_t) kThreads * (uint64_t) kIters);
        assert(cache.hit_rate_pct() > 60.0);
        std::printf("[PASS] test_ple_ram_cache_pread_and_concurrency "
                    "(16 threads x %d lookups, 0 torn reads, hit_rate=%.2f%%)\n",
                    kIters, cache.hit_rate_pct());
    }

    ::unlink(path.c_str());
}

// Verify QSA page free-pool conservation across slots 0..15 with exact active_slot / switch_slot /
// release_seq_slot semantics (both sid == active_slot and sid != active_slot, idempotent double-release,
// zero double-free, zero leaked pages, dirty tracking on reuse, and full 1024/1024 page recovery).
static void test_qsa_page_pool_conservation() {
    constexpr int kTotalPages = 1024;
    constexpr int kSlots      = MAX_SLOTS;  // 16

    struct fake_slot_meta {
        std::vector<int32_t> phys_pages;
        uint64_t             pages_ver   = 1;
        int64_t              cell        = 0;
        int                  state_owner = 0;  // 0=none, 1=prefill, 2=decode
    };

    struct fake_pool_runtime {
        int                         n_slots     = kSlots;
        int                         active_slot = 0;
        std::vector<int32_t>        qsa_free_pages;
        std::vector<uint8_t>        qsa_page_dirty;
        std::vector<int32_t>        cur_phys_pages;
        uint64_t                    cur_pages_ver   = 1;
        int64_t                     cell            = 0;
        int                         state_owner     = 0;
        int                         loaded_pages_sl = -1;
        std::vector<fake_slot_meta> slots;

        fake_pool_runtime(int ns, int total_pages) : n_slots(ns), slots((size_t) ns) {
            qsa_free_pages.reserve((size_t) total_pages);
            for (int p = total_pages - 1; p >= 0; --p) {
                qsa_free_pages.push_back(p);
            }
            qsa_page_dirty.assign((size_t) total_pages, 0u);
        }

        void switch_slot(int sid) {
            assert(sid >= 0 && sid < n_slots);
            if (sid == active_slot) {
                return;
            }
            auto swap_meta = [&](fake_slot_meta & s) {
                std::swap(cur_phys_pages, s.phys_pages);
                std::swap(cur_pages_ver,  s.pages_ver);
                std::swap(cell,           s.cell);
                std::swap(state_owner,    s.state_owner);
            };
            swap_meta(slots[(size_t) active_slot]);
            swap_meta(slots[(size_t) sid]);
            active_slot = sid;
        }

        bool ensure_pages(int need, std::vector<int32_t> & to_zero) {
            const bool ok = alloc_pages_from_free_pool(
                cur_phys_pages, qsa_free_pages, qsa_page_dirty, cur_pages_ver, need, to_zero);
            if (ok) {
                cell = (int64_t) need * 256;
                if (state_owner == 0) {
                    state_owner = 1;
                }
                loaded_pages_sl = active_slot;
            }
            return ok;
        }

        size_t release_active_keep(int keep_pages) {
            return release_pages_to_free_pool(cur_phys_pages, qsa_free_pages, cur_pages_ver, keep_pages);
        }

        // Exact mirror of qwen4exp::release_seq_slot(int sid)
        size_t release_seq_slot(int sid) {
            if (sid < 0 || sid >= n_slots) {
                return 0u;
            }
            size_t freed = 0u;
            if (sid == active_slot) {
                freed = release_pages_to_free_pool(cur_phys_pages, qsa_free_pages, cur_pages_ver, 0);
                cell  = 0;
                // state_owner intentionally preserved so next c0==0 runs reset_state() on dirty CMM
            } else {
                auto & sc = slots[(size_t) sid];
                freed     = release_pages_to_free_pool(sc.phys_pages, qsa_free_pages, sc.pages_ver, 0);
                sc.cell   = 0;
            }
            if (loaded_pages_sl == sid) {
                loaded_pages_sl = -1;
            }
            return freed;
        }

        void assert_invariants(int total_pages) const {
            std::vector<uint8_t> seen((size_t) total_pages, 0u);
            size_t total_count = 0u;
            // Free pool
            for (int32_t pp : qsa_free_pages) {
                assert(pp >= 0 && pp < total_pages);
                assert(!seen[(size_t) pp] && "double-free detected in qsa_free_pages");
                seen[(size_t) pp] = 1u;
                ++total_count;
            }
            // Active slot pages live in cur_phys_pages; slots[active_slot].phys_pages MUST be empty
            assert(slots[(size_t) active_slot].phys_pages.empty());
            for (int32_t pp : cur_phys_pages) {
                assert(pp >= 0 && pp < total_pages);
                assert(!seen[(size_t) pp] && "page aliasing / double-alloc on active_slot");
                seen[(size_t) pp] = 1u;
                ++total_count;
            }
            // Inactive slots
            for (int s = 0; s < n_slots; ++s) {
                if (s == active_slot) continue;
                for (int32_t pp : slots[(size_t) s].phys_pages) {
                    assert(pp >= 0 && pp < total_pages);
                    assert(!seen[(size_t) pp] && "page aliasing / double-alloc on idle slot");
                    seen[(size_t) pp] = 1u;
                    ++total_count;
                }
            }
            assert(total_count == (size_t) total_pages && "QSA page leak detected!");
        }
    };

    // 1) Deterministic NP=16 allocation, idle release (sid != active_slot), active release (sid == active_slot),
    //    idempotent double-release, active-slot isolation, dirty-reuse tracking, and full 1024/1024 recovery.
    {
        fake_pool_runtime rt(kSlots, kTotalPages);
        std::vector<int32_t> to_zero;
        int allocated_sum = 0;
        for (int sid = 0; sid < kSlots; ++sid) {
            rt.switch_slot(sid);
            const int need = 20 + sid * 4;  // sum(20 + 4*s, s=0..15) = 320 + 480 = 800 pages
            assert(rt.ensure_pages(need, to_zero));
            assert(to_zero.empty());  // fresh pages are clean on first use
            allocated_sum += need;
            rt.assert_invariants(kTotalPages);
        }
        assert(allocated_sum == 800);
        assert((int) rt.qsa_free_pages.size() == kTotalPages - 800);

        // Active slot is currently 15; verify releasing idle slots 0..14 does NOT touch active_slot 15
        const auto saved_active_pages = rt.cur_phys_pages;
        const uint64_t saved_active_ver = rt.cur_pages_ver;
        const int64_t saved_active_cell = rt.cell;
        const int saved_active_owner = rt.state_owner;

        // Release idle slots in scrambled order
        const int order[] = { 7, 0, 14, 3, 11, 2, 9, 5, 13, 1, 8, 4, 12, 6, 10 };
        for (int sid : order) {
            const int expected = 20 + sid * 4;
            assert((int) rt.release_seq_slot(sid) == expected);
            // Idempotent second release returns 0 and never double-pushes
            assert(rt.release_seq_slot(sid) == 0u);
            // Preserves state_owner != 0 so next c0==0 zeroes dirty CMM recurrent buffers
            assert(rt.slots[(size_t) sid].state_owner == 1);
            assert(rt.slots[(size_t) sid].cell == 0);
            // Active slot 15 completely untouched
            assert(rt.active_slot == 15);
            assert(rt.cur_phys_pages == saved_active_pages);
            assert(rt.cur_pages_ver == saved_active_ver);
            assert(rt.cell == saved_active_cell);
            assert(rt.state_owner == saved_active_owner);
            rt.assert_invariants(kTotalPages);
        }

        // Now only slot 15 (80 pages) is held -> 944 free pages available (proving zombie-page bug is gone!)
        assert((int) rt.qsa_free_pages.size() == kTotalPages - 80);

        // Re-allocate slot 2 with 150 pages (previously impossible when zombie pages starved free pool!)
        rt.switch_slot(2);
        assert(rt.ensure_pages(150, to_zero));
        // Previously used pages that get reused MUST appear in to_zero for lazy CMM zeroing
        assert(!to_zero.empty());
        rt.assert_invariants(kTotalPages);

        // Release active slot directly (sid == active_slot == 2) + idempotent double-release
        assert(rt.release_seq_slot(2) == 150u);
        assert(rt.release_seq_slot(2) == 0u);
        assert(rt.cur_phys_pages.empty());
        assert(rt.loaded_pages_sl == -1);
        rt.assert_invariants(kTotalPages);

        // Release remaining slot 15 (now idle) -> 100% full pool recovery (1024/1024)!
        assert(rt.release_seq_slot(15) == 80u);
        assert(rt.release_seq_slot(15) == 0u);
        assert((int) rt.qsa_free_pages.size() == kTotalPages);
        rt.assert_invariants(kTotalPages);
    }

    // 2) Randomized 2,000-step multi-slot churn stress test (NP=16, 1024 pages)
    {
        fake_pool_runtime rt(kSlots, kTotalPages);
        std::mt19937 rng(0xB4160A5Eu);
        std::vector<int32_t> to_zero;
        for (int step = 0; step < 2000; ++step) {
            const int op  = (int) (rng() % 5u);
            const int sid = (int) (rng() % (uint32_t) kSlots);
            if (op == 0) {
                rt.switch_slot(sid);
            } else if (op == 1) {
                rt.switch_slot(sid);
                const int need = 1 + (int) (rng() % 180u);
                (void) rt.ensure_pages(need, to_zero);
            } else if (op == 2) {
                rt.switch_slot(sid);
                const int keep = (int) (rng() % 32u);
                (void) rt.release_active_keep(keep);
            } else if (op == 3) {
                // Release arbitrary slot (may be active_slot or idle)
                (void) rt.release_seq_slot(sid);
            } else {
                // Explicit double-release idempotency test
                (void) rt.release_seq_slot(sid);
                assert(rt.release_seq_slot(sid) == 0u);
            }
            rt.assert_invariants(kTotalPages);
        }
        // Final release of all 16 slots must recover every single page (1024/1024)
        for (int sid = 0; sid < kSlots; ++sid) {
            (void) rt.release_seq_slot(sid);
        }
        assert((int) rt.qsa_free_pages.size() == kTotalPages);
        rt.assert_invariants(kTotalPages);
    }

    std::printf("[PASS] test_qsa_page_pool_conservation (16 slots, 1024 pages, 2000-step churn, 0 leaks, 0 double-free)\n");
}

int main() {
    test_pool_sizing_and_indexing();
    test_tier16_scheduler();
    test_ple_ram_cache_budget_and_zero_alloc();
    test_ple_ram_cache_pread_and_concurrency();
    test_qsa_page_pool_conservation();
    std::printf("ALL PHASE B NP=16 HOST UNIT TESTS PASSED!\n");
    return 0;
}

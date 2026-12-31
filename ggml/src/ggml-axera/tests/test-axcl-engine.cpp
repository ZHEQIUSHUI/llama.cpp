// Host unit tests for M1.5 mc_device_runtime + dsv41_rank_engine (world=1 and world=4, SDK-free).
#include "../core/axcl_runtime.h"
#include "../core/comm.h"
#include "../core/multichip_sched.h"
#include "../models/deepseek_v4_1_flash/dsv41_engine.h"
#include "../models/deepseek_v4_1_flash/dsv41_mp.h"
#include "../models/deepseek_v4_1_flash/dsv41_plan.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace axera;

namespace {

void test_mc_runtime_basics() {
    mc_device_runtime rt;
    assert(rt.init(4, /*prefer_axcl=*/false));
    assert(rt.kind() == mc_backend_kind::HOST_SIM);
    assert(rt.world() == 4);

    for (int r = 0; r < 4; ++r) {
        assert(rt.bind_thread(r));
        mc_buffer b0 = rt.alloc(r, 1024);
        mc_buffer b1 = rt.alloc(r, 1024);
        assert(b0.ptr != nullptr && b1.ptr != nullptr);
        assert((reinterpret_cast<uintptr_t>(b0.ptr) % 128u) == 0u);

        std::vector<uint8_t> src(1024, (uint8_t) (0x20 + r));
        std::vector<uint8_t> dst(1024, 0);
        assert(rt.memcpy_h2d(r, b0.ptr, src.data(), 1024));
        assert(rt.memcpy_d2d(r, b1.ptr, b0.ptr, 1024));
        assert(rt.memcpy_d2h(r, dst.data(), b1.ptr, 1024));
        assert(dst == src);

        mc_kernel_handle h;
        assert(rt.load_kernel(r, "moe_ver4", "/fake/rank/moe.axmodel", h));
        assert(h.loaded);
        assert(rt.execute(h, (uint32_t) r, { { b0.ptr, 1024 } }, { { b1.ptr, 1024 } }));
        rt.unload_kernel(h);
        rt.free(b0);
        rt.free(b1);

        const mc_rank_stats st = rt.stats(r);
        assert(st.exec_calls == 1);
        assert(st.bytes_h2d == 1024);
        assert(st.bytes_d2d == 1024);
        assert(st.bytes_d2h == 1024);
    }
    assert(rt.sync_all());
    rt.finalize();
    printf("[PASS] test_mc_runtime_basics\n");
}


static void test_ccl_ar_mode_0x80305b04_shm_fallback_and_teardown() {
#if defined(__linux__)
    constexpr int    W = 4;
    constexpr size_t N = 5120;
    const std::string root_tag = "ut_pix_fallback_" + std::to_string((int) ::getpid());

    std::vector<std::vector<uint16_t>> host_in(W, std::vector<uint16_t>(N));
    std::vector<uint16_t>              ref(N);
    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < N; ++i) {
            host_in[r][i] = f32_to_bf16((float) (r + 1) * 0.5f + (float) (i % 13) * 0.0625f);
        }
    }
    reduce_sum_bf16_4_scalar(host_in[0].data(), host_in[1].data(), host_in[2].data(), host_in[3].data(), ref.data(), N);

    // 1. AUTO mode + simulated 0x80305b04 -> transparently latches into POSIX SHM AVX2 AllReduce.
    {
        setenv("GGML_AXERA_AR_MODE", "auto", 1);
        mc_device_runtime rt;
        assert(rt.init(W, /*prefer_axcl=*/false));
        assert(rt.configured_ar_mode() == ar_mode::AUTO);
        rt.set_sim_ccl_status(AXERA_AXCCL_UNSUPPORTED_OP);

        std::vector<mc_buffer> send_b(W), recv_b(W);
        for (int r = 0; r < W; ++r) {
            assert(rt.init_ccl_mp(r, W, root_tag));
            assert(!rt.using_shm_ar(r));
            send_b[r] = rt.alloc(r, N * sizeof(uint16_t));
            recv_b[r] = rt.alloc(r, N * sizeof(uint16_t));
            assert(rt.memcpy_h2d(r, send_b[r].ptr, host_in[r].data(), N * sizeof(uint16_t)));
        }
        std::vector<std::thread> th;
        for (int r = 0; r < W; ++r) {
            th.emplace_back([&, r]() {
                assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, N, false));
                assert(rt.using_shm_ar(r));
                // Second call goes directly to SHM without retrying AXCCL.
                assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, N, false));
            });
        }
        for (auto & t : th) t.join();
        for (int r = 0; r < W; ++r) {
            std::vector<uint16_t> out(N, 0);
            assert(rt.memcpy_d2h(r, out.data(), recv_b[r].ptr, N * sizeof(uint16_t)));
            assert(out == ref);
            const auto st = rt.stats(r);
            assert(st.ccl_axccl_calls == 1);
            assert(st.ccl_shm_calls == 2);
            rt.free(send_b[r]);
            rt.free(recv_b[r]);
        }
        rt.finalize();
    }

    // 2. Strict AXCCL mode + 0x80305b04 -> returns false cleanly (no silent fallback).
    {
        setenv("GGML_AXERA_AR_MODE", "axccl", 1);
        mc_device_runtime rt;
        assert(rt.init(W, /*prefer_axcl=*/false));
        rt.set_sim_ccl_status(AXERA_AXCCL_UNSUPPORTED_OP);
        assert(rt.init_ccl_mp(0, W, root_tag + "_strict"));
        mc_buffer b = rt.alloc(0, 64 * sizeof(uint16_t));
        assert(!rt.ccl_allreduce_bf16(0, b.ptr, b.ptr, 64, false));
        assert(!rt.using_shm_ar(0));
        rt.free(b);
        rt.finalize();
    }

    // 3. Direct SHM mode -> bypasses AXCCL completely (0 axccl calls).
    {
        setenv("GGML_AXERA_AR_MODE", "shm", 1);
        mc_device_runtime rt;
        assert(rt.init(W, /*prefer_axcl=*/false));
        std::vector<mc_buffer> send_b(W), recv_b(W);
        for (int r = 0; r < W; ++r) {
            assert(rt.init_ccl_mp(r, W, root_tag + "_direct"));
            assert(rt.using_shm_ar(r));
            send_b[r] = rt.alloc(r, N * sizeof(uint16_t));
            recv_b[r] = rt.alloc(r, N * sizeof(uint16_t));
            assert(rt.memcpy_h2d(r, send_b[r].ptr, host_in[r].data(), N * sizeof(uint16_t)));
        }
        std::vector<std::thread> th;
        for (int r = 0; r < W; ++r) {
            th.emplace_back([&, r]() {
                assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, N, false));
            });
        }
        for (auto & t : th) t.join();
        for (int r = 0; r < W; ++r) {
            std::vector<uint16_t> out(N, 0);
            assert(rt.memcpy_d2h(r, out.data(), recv_b[r].ptr, N * sizeof(uint16_t)));
            assert(out == ref);
            const auto st = rt.stats(r);
            assert(st.ccl_axccl_calls == 0);
            assert(st.ccl_shm_calls == 1);
            rt.free(send_b[r]);
            rt.free(recv_b[r]);
        }
        rt.finalize();
    }
    unsetenv("GGML_AXERA_AR_MODE");
#endif
    std::printf("[PASS] test_ccl_ar_mode_0x80305b04_shm_fallback_and_teardown\n");
}


void test_p1_neulink_fused_manifest_patching_and_40l_exec() {
    // 1. Parse a P1 fused manifest with rank-specific fused attn/moe + standalone neulink_add kernels.
    const char * tmp_root = std::getenv("TMPDIR");
    if (!tmp_root || !tmp_root[0]) tmp_root = "/tmp";
    const std::string tmp_dir = std::string(tmp_root) + "/dsv41_p1_nl_test_" + std::to_string(static_cast<long>(::getpid()));
    assert(::system(("mkdir -p " + tmp_dir).c_str()) == 0);

    // Create a real 36-site patch table + template binary on disk to test end-to-end file read + in-RAM SET_IMM patch.
    const char * kSigs[8] = {
        "even_s1_b", "even_s1_a", "even_s2_b", "even_s2_a",
        "odd_s1_b",  "odd_s1_a",  "odd_s2_b",  "odd_s2_a",
    };
    auto write_template_and_table = [&](const std::string & base, const char * buf_res) {
        std::ostringstream tbl;
        size_t off = 32;
        auto emit = [&](const char * res, int peer) {
            tbl << off << " 0x0 # " << res << " peer=" << peer << " gpr=0 hi=0\n";
            tbl << (off + 8) << " 0x0 # " << res << " peer=" << peer << " gpr=1 hi=1\n";
            off += 16;
        };
        const int partners[4] = { 3, 1, 1, 3 };
        for (int s = 0; s < 4; ++s) { emit(kSigs[s], 0); emit(kSigs[s], partners[s]); }
        for (int s = 4; s < 8; ++s) { emit(kSigs[s], 0); }
        for (int sc = 0; sc < 2; ++sc) { for (int p : { 0, 1, 3 }) emit(buf_res, p); }

        std::vector<uint8_t> bin(off + 32, 0x5Au);
        std::ofstream bofs(tmp_dir + "/" + base + ".axmodel", std::ios::binary);
        bofs.write(reinterpret_cast<const char *>(bin.data()), (std::streamsize) bin.size());
        bofs.close();
        std::ofstream tofs(tmp_dir + "/" + base + ".patch_table.txt");
        tofs << tbl.str();
        tofs.close();
    };

    write_template_and_table("attn_fused_r0", "partial");
    write_template_and_table("moe_fused_r0",  "partial");
    write_template_and_table("nl_even_r0",    "buffer");
    write_template_and_table("nl_odd_r0",     "buffer");

    std::ostringstream mj;
    mj << "{\n  \"schema_version\": 2, \"count\": 20, \"contexts\": [4096], \"slab\": 256, \"entries\": {\n";
    const char * modes[6] = { "swa_L00", "full_L02", "reuse_L03", "publish_L20", "reuse_L21", "reindex_L24" };
    for (int i = 0; i < 6; ++i) {
        mj << "    \"k=attention_batched_opt_r0|prec=native|T=8|mode=" << modes[i]
           << "|ctx=4096|slab=256\": {\"filename\": \"attn_fused_r0.axmodel\", \"neulink_fused\": true, "
              "\"neulink_parity\": \"even\", \"neulink_sym_slot\": \"attn\", \"patch_table\": \"attn_fused_r0.patch_table.txt\"},\n";
    }
    mj << "    \"k=attention_batched_opt_carry_r0|prec=native|T=8|mode=full_L02|ctx=4096|slab=256\": "
          "{\"filename\": \"attn_fused_r0.axmodel\", \"neulink_fused\": true, \"neulink_parity\": \"even\", "
          "\"neulink_sym_slot\": \"attn\", \"patch_table\": \"attn_fused_r0.patch_table.txt\"},\n";
    mj << "    \"k=moe_opt_r0|prec=native|T=8\": {\"filename\": \"moe_fused_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"odd\", \"neulink_sym_slot\": \"moe\", \"patch_table\": \"moe_fused_r0.patch_table.txt\"},\n";
    mj << "    \"k=lm_head_fused_mxfp8_r0|prec=mxfp8|T=8\": {\"filename\": \"lmh_r0.axmodel\"},\n";
    mj << "    \"k=dspark_main_proj_c4|prec=native|T=8\": {\"filename\": \"dspark_t8.axmodel\"},\n";
    mj << "    \"k=neulink_add_r0|parity=even|T=128\": {\"filename\": \"nl_even_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"even\", \"neulink_sym_slot\": \"attn\", \"patch_table\": \"nl_even_r0.patch_table.txt\"},\n";
    mj << "    \"k=neulink_add_r0|parity=odd|T=128\": {\"filename\": \"nl_odd_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"odd\", \"neulink_sym_slot\": \"moe\", \"patch_table\": \"nl_odd_r0.patch_table.txt\"},\n";
    mj << "    \"k=neulink_add_r0|parity=even|T=2048\": {\"filename\": \"nl_even_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"even\", \"neulink_sym_slot\": \"attn\", \"patch_table\": \"nl_even_r0.patch_table.txt\"},\n";
    mj << "    \"k=neulink_add_r0|parity=odd|T=2048\": {\"filename\": \"nl_odd_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"odd\", \"neulink_sym_slot\": \"moe\", \"patch_table\": \"nl_odd_r0.patch_table.txt\"},\n";
    mj << "    \"k=neulink_add_even_r0|T=1024\": {\"filename\": \"nl_even_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"even\", \"neulink_sym_slot\": \"attn\", \"patch_table\": \"nl_even_r0.patch_table.txt\"},\n";
    mj << "    \"k=moe_prefill_sp4_r0|prec=nvfp4|T=1024\": {\"filename\": \"moe_fused_r0.axmodel\", \"neulink_fused\": true, "
          "\"neulink_parity\": \"odd\", \"neulink_sym_slot\": \"moe\", \"patch_table\": \"moe_fused_r0.patch_table.txt\"}\n";
    mj << "  }\n}\n";

    dsv41_aot_manifest aot;
    assert(dsv41_parse_aot_manifest_json(mj.str(), 4, aot));
    assert(aot.has_neulink_fused);
    assert(aot.has_batched_attn && aot.has_batched_attn_carry);
    assert(aot.rank_roles[0].count("attn_batched_swa_t8") == 1);
    assert(aot.rank_roles[0].count("attn_batched_carry_full_t8") == 1);
    assert(aot.rank_roles[0].count("moe_t8") == 1);
    assert(aot.rank_roles[0].count("neulink_add_even_t128") == 1);
    assert(aot.rank_roles[0].count("neulink_add_odd_t128") == 1);
    assert(aot.rank_roles[0].count("neulink_add_even_t2048") == 1);
    assert(aot.rank_roles[0].count("neulink_add_even_t1024") == 1);
    assert(aot.rank_roles[0].count("moe_sp4_t1024") == 1);

    // 2. Simulate MP4 worker rank 0 init order: init_runtime_only -> init_mp_shmem -> load_all_kernels.
    dsv41_engine_config cfg = dsv41_engine_config_from_aot_manifest(aot, tmp_dir, 4, /*prefer_axcl=*/false);
    cfg.rank_role_files        = { cfg.rank_role_files[0] };
    cfg.rank_role_neulink_meta = { cfg.rank_role_neulink_meta[0] };
    cfg.world                  = 1;
    cfg.global_world           = 4;
    cfg.global_rank            = 0;

    dsv41_rank_engine eng;
    assert(eng.init_runtime_only(cfg));
    uint8_t uid[128] = {};
    assert(eng.init_mp_shmem(uid, "", nullptr));
    assert(eng.load_all_kernels());
    assert(eng.neulink_fused_active());
    assert(eng.resolve_neulink_add(0, 128, false) != nullptr);
    assert(eng.resolve_neulink_add(0, 128, true)  != nullptr);
    assert(eng.resolve_neulink_add(0, 2048, false) != nullptr);
    assert(eng.resolve_neulink_add(0, 2048, true)  == nullptr);
    assert(eng.resolve_neulink_add(0, 1024, false) != nullptr);

    const mc_kernel_handle * ka = eng.resolve_bucket_attn_batched_carry(0, 8);
    const mc_kernel_handle * km = eng.resolve_bucket_moe(0, 8);
    assert(ka && ka->neulink_fused);
    assert(km && km->neulink_fused);

    assert(eng.init_persistent_kv_pool(4096, 32, 4));
    assert(eng.build_batched_exec_plan(/*bucket_idx=*/0, /*enable_dspark=*/true, /*use_carry_pool=*/true));

    // Verify fused T=8 40L executes 40 attn + 40 moe + 2 tails with 0 external AllReduce calls
    // and binds directly to sym_attn_partial_ / sym_moe_partial_.
    std::atomic<int> fused_execs{ 0 };
    std::atomic<int> sym_out_hits{ 0 };
    eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t,
                                       const std::vector<mc_io_tensor> &,
                                       const std::vector<mc_io_tensor> & outs) {
        if (k.neulink_fused) fused_execs.fetch_add(1, std::memory_order_relaxed);
        for (const auto & o : outs) {
            if (eng.runtime().is_shmem_ptr(o.ptr)) {
                sym_out_hits.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return true;
    });

    comm_group          comm(comm_options{ 1, comm_mode::NONE, 0 });
    multichip_scheduler sched(sched_config{ 1, false, 0, false });
    const std::vector<dsv41_batched_seq_item> items = { { 0, 0, 4, 0 } };
    assert(eng.prepare_batched_step_state(items, 8, 4096, &sched, true));
    assert(eng.run_batched_40l_all_ranks(items, 0, comm, sched, /*in_graph_comm=*/false, /*run_tails=*/true, /*use_carry_pool=*/true));
    assert(fused_execs.load() == 80);   // 40 fused attn + 40 fused moe
    assert(sym_out_hits.load() == 80);  // every attn writes sym_attn_partial_, every moe writes sym_moe_partial_
    assert(comm.calls(0) == 0);
    assert(eng.runtime().stats(0).ccl_axccl_calls == 0);

    eng.release();
    assert(::system(("rm -rf " + tmp_dir).c_str()) == 0);
    std::printf("[PASS] test_p1_neulink_fused_manifest_patching_and_40l_exec\n");
}

static void test_slot_kv_state_cache_and_d2d_copy() {
    for (int sg = 0; sg <= 1; ++sg) {
        setenv("GGML_AXERA_DSV41_SUPERGRAPH", sg ? "1" : "0", 1);
        dsv41_engine_config cfg{};
        cfg.world       = 2;
        cfg.prefer_axcl = false;
        dsv41_rank_engine eng;
        assert(eng.init(cfg));
        assert(eng.init_persistent_kv_pool(/*context_len=*/4096, /*max_bucket=*/32, /*max_slots=*/4));
        assert(eng.kv_context_len() == 4096);
        assert(eng.kv_max_bucket() == 32);

        const int src_rows[4] = { 65, 65, 65, 44 };
        const size_t payload_b = dsv41_rank_engine::slot_kv_payload_bytes(DSV41_SWA_RING_SLOTS, src_rows);
        assert(payload_b > 5 * 1024 * 1024);

        std::vector<uint8_t> pattern(payload_b);
        for (size_t i = 0; i < payload_b; ++i) {
            pattern[i] = static_cast<uint8_t>((i * 131u + 17u + (size_t) sg * 53u) & 0xFFu);
        }

        const size_t mid = payload_b / 2 + 137;
        assert(eng.load_slot_kv_chunk(0, DSV41_SWA_RING_SLOTS, src_rows, 0, pattern.data(), mid,
                                      false, false, -1, nullptr));
        assert(eng.load_slot_kv_chunk(0, DSV41_SWA_RING_SLOTS, src_rows, mid, pattern.data() + mid, payload_b - mid,
                                      true, true, 127, nullptr));

        std::vector<uint8_t> roundtrip(payload_b, 0u);
        bool cv = false;
        int  cc = -1;
        assert(eng.dump_slot_kv_chunk(0, DSV41_SWA_RING_SLOTS, src_rows, 0, roundtrip.data(), payload_b, &cv, &cc));
        assert(cv == true && cc == 127);
        assert(roundtrip == pattern);

        assert(eng.copy_slot_kv(0, 2, DSV41_SWA_RING_SLOTS, src_rows, nullptr));
        std::vector<uint8_t> copied(payload_b, 0u);
        bool cv2 = false;
        int  cc2 = -1;
        assert(eng.dump_slot_kv_chunk(2, DSV41_SWA_RING_SLOTS, src_rows, 0, copied.data(), payload_b, &cv2, &cc2));
        assert(cv2 == true && cc2 == 127);
        assert(copied == pattern);

        const int zero_rows[4] = { 0, 0, 0, 0 };
        const size_t part_b = dsv41_rank_engine::slot_kv_payload_bytes(DSV41_SWA_RING_SLOTS, zero_rows);
        std::vector<uint8_t> part(part_b, 0u);
        assert(eng.dump_slot_kv_chunk(2, DSV41_SWA_RING_SLOTS, zero_rows, 0, part.data(), part_b, &cv2, &cc2));
        assert(std::memcmp(part.data(), pattern.data(), 40u * 256u * 528u) == 0);
    }
    unsetenv("GGML_AXERA_DSV41_SUPERGRAPH");
    // Verify 32-slot pool allocation and C>8 adaptive draft gate
    {
        assert(dsv41_adaptive_draft_k(1, 5) == 5);
        assert(dsv41_adaptive_draft_k(8, 5) == 0);
        assert(dsv41_adaptive_draft_k(9, 5) == 0);
        assert(dsv41_adaptive_draft_k(32, 5) == 0);
        dsv41_engine_config cfg32{};
        cfg32.world = 1;
        cfg32.prefer_axcl = false;
        dsv41_rank_engine eng32;
        assert(eng32.init(cfg32));
        assert(eng32.init_persistent_kv_pool(4096, 32, 32));
        assert(eng32.kv_pool_all(0).total_slots == 32);
        assert(eng32.kv_pool_all(0).layers[2].carry_pool.bytes == 32u * DSV41_CARRY_ROW_BYTES);
    }
    std::printf("[PASS] test_slot_kv_state_cache_and_d2d_copy (SG=0 & SG=1 bit-exact, C=32 verified)\n");
}


static void test_nvfp4_g16_fixed64_packers() {
    auto fp8_e4m3_to_f = [](uint8_t b) -> float {
        const uint32_t s = (b >> 7) & 1u;
        const uint32_t e = (b >> 3) & 0xFu;
        const uint32_t m = b & 0x7u;
        if (e == 15 && m == 7) return 0.0f;
        float v = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                           : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
        return s ? -v : v;
    };
    static constexpr float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    auto dequant_nvfp4_fixed64 = [&](const std::vector<uint8_t> & q, const std::vector<uint8_t> & sc, int rows, int cols) {
        std::vector<float> out((size_t) rows * (size_t) cols);
        const int g16 = cols / 16;
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < g16; ++g) {
                const float s = fp8_e4m3_to_f(sc[(size_t) r * g16 + g]) * 0.015625f;
                for (int b = 0; b < 8; ++b) {
                    const uint8_t byte = q[(size_t) r * (cols / 2) + g * 8 + b];
                    out[(size_t) r * cols + g * 16 + b * 2]     = kE2M1[byte & 0x0Fu] * s;
                    out[(size_t) r * cols + g * 16 + b * 2 + 1] = kE2M1[byte >> 4] * s;
                }
            }
        }
        return out;
    };
    auto cos_sim = [](const std::vector<float> & a, const std::vector<float> & b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            dot += (double) a[i] * b[i];
            na  += (double) a[i] * a[i];
            nb  += (double) b[i] * b[i];
        }
        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    };

    // (a) Lossless scale2 -> fixed 1/64 rescaling (e.g. scale2 = 0.00390625 = 1/256 -> factor = 0.25)
    {
        const int rows = 4, scols = 16;
        std::vector<uint8_t> sin((size_t) rows * scols), sout((size_t) rows * scols);
        for (size_t i = 0; i < sin.size(); ++i) sin[i] = static_cast<uint8_t>(0x38u + (i % 16));  // 1.0..3.75
        const float s2 = 0.00390625f;  // 1/256 (exact power-of-2 shift -> 0 rounding error!)
        dsv41_nvfp4_rescale_s2_to_fixed64(sin.data(), s2, sout.data(), rows, scols);
        for (size_t i = 0; i < sin.size(); ++i) {
            const float ref = fp8_e4m3_to_f(sin[i]) * s2;
            const float got = fp8_e4m3_to_f(sout[i]) * 0.015625f;
            assert(std::fabs(ref - got) <= 1e-7f);
        }
    }

    // (b) BF16 -> NVFP4-G16 & MXFP8-G32 -> NVFP4-G16 & FP8-block128 -> NVFP4-G16 cosine >= 0.990
    const int rows = 8, cols = 256;
    std::vector<float> ref((size_t) rows * cols);
    std::vector<uint16_t> bf16((size_t) rows * cols);
    for (size_t i = 0; i < ref.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.37f) * 1.7f + std::cos(static_cast<float>(i) * 0.13f) * 0.6f;
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        bf16[i] = static_cast<uint16_t>(u >> 16);
        uint32_t u2 = static_cast<uint32_t>(bf16[i]) << 16;
        std::memcpy(&ref[i], &u2, sizeof(u2));
    }
    std::vector<uint8_t> q((size_t) rows * (cols / 2)), sc((size_t) rows * (cols / 16));
    dsv41_pack_bf16_to_nvfp4_g16(bf16.data(), q.data(), sc.data(), rows, cols);
    const double c_bf16 = cos_sim(ref, dequant_nvfp4_fixed64(q, sc, rows, cols));
    assert(c_bf16 > 0.990);

    std::vector<uint8_t> mx8_q((size_t) rows * cols), mx8_s((size_t) rows * (cols / 32));
    dsv41_pack_bf16_to_mxfp8_g32(bf16.data(), mx8_q.data(), mx8_s.data(), rows, cols);
    dsv41_mxfp8_g32_to_nvfp4_g16(mx8_q.data(), mx8_s.data(), q.data(), sc.data(), rows, cols);
    const double c_mx8 = cos_sim(ref, dequant_nvfp4_fixed64(q, sc, rows, cols));
    assert(c_mx8 > 0.990);

    // Env resolution check
    setenv("GGML_AXERA_DSV41_PRECISION", "nvfp4", 1);
    assert(dsv41_resolve_precision_from_env() == dsv41_weight_precision::NVFP4);
    unsetenv("GGML_AXERA_DSV41_PRECISION");

    std::printf("[PASS] test_nvfp4_g16_fixed64_packers (bf16_cos=%.5f, mx8_cos=%.5f, rescale_s2 exact)\n", c_bf16, c_mx8);
}

}  // namespace

int main() {
    test_mc_runtime_basics();
    test_ccl_ar_mode_0x80305b04_shm_fallback_and_teardown();
    test_p1_neulink_fused_manifest_patching_and_40l_exec();
    test_slot_kv_state_cache_and_d2d_copy();
    test_nvfp4_g16_fixed64_packers();

    // Gate B regression: Full-40L CED=0 Mega-Prefill across pos_start=0 -> LCP seq_rm/shrink ->
    // pos_start>0 -> <=1024 partial at 128K boundary (step=1 sub_valid=0) -> >128K clean fallback -> 20L CED=1 @ 256K.
    {
        setenv("GGML_AXERA_DSV41_MEGA_PREFILL", "1", 1);
        dsv41_engine_config cfg;
        cfg.world          = 1;
        cfg.global_world   = 4;
        cfg.global_rank    = 0;
        cfg.prefer_axcl    = false;
        cfg.mega_dir       = "/nonexistent_host_sim_mega";
        cfg.mega_rep_weights_2d = true;
        cfg.mega_rank_roles.resize(1);
        cfg.mega_rank_neulink_meta.resize(1);
        // Ensure default T8192=OFF & T16384=OFF keep T=4096 behavior even when manifest provides 8192/16384.
        unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");
        unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384");
        const char * kRoles[] = {
            "mega_prefill_moe", "mega_prefill_moe_4096", "mega_prefill_moe_8192", "mega_prefill_moe_16384",
            "mega_prefill_attn_swa", "mega_prefill_attn_swa_l0",
            "mega_prefill_attn_full", "mega_prefill_attn_reuse_r2",
            "mega_prefill_attn_publish", "mega_prefill_attn_publish_kv",
            "mega_prefill_attn_reindex", "mega_prefill_attn_reuse_r1",
        };
        for (const char * rn : kRoles) {
            cfg.mega_rank_roles[0][rn] = std::string(rn) + "_r0.axmodel";
        }
        dsv41_rank_engine eng;
        assert(eng.init_runtime_only(cfg));
        uint8_t uid[128] = {};
        assert(eng.init_mp_shmem(uid, "", nullptr));
        assert(eng.load_all_kernels());
        assert(eng.mega_prefill_ready(/*ced_only=*/true));
        assert(eng.mega_prefill_ready(/*ced_only=*/false));
        assert(eng.mega_prefill_4096_ready(/*ced_only=*/true));
        assert(eng.mega_prefill_4096_ready(/*ced_only=*/false));
        assert(!eng.mega_prefill_8192_ready(/*ced_only=*/true));
        assert(!eng.mega_prefill_8192_ready(/*ced_only=*/false));
        assert(!eng.mega_prefill_16384_ready(/*ced_only=*/true));
        assert(!eng.mega_prefill_16384_ready(/*ced_only=*/false));
        assert(eng.runtime().shmem_heap_bytes() == mc_device_runtime::kShmemHeapBytes);
        assert(eng.mega_prefill_max_pos(/*ced_only=*/true) == 262144);
        assert(eng.mega_prefill_max_pos(/*ced_only=*/false) == 131072);
        assert(eng.init_persistent_kv_pool(4096, 32, 2));
        assert(eng.eager_prepare_prefill_plans());

        std::atomic<int> launches{ 0 };
        std::atomic<int> pub_kv_launches{ 0 };
        std::atomic<int> moe4096_launches{ 0 };
        eng.runtime().set_sim_executor([&](const mc_kernel_handle & kh, uint32_t,
                                           const std::vector<mc_io_tensor> &,
                                           const std::vector<mc_io_tensor> &) {
            launches.fetch_add(1, std::memory_order_relaxed);
            if (kh.role.find("publish_kv") != std::string::npos) pub_kv_launches.fetch_add(1, std::memory_order_relaxed);
            if (kh.role.find("mega_prefill_moe_4096_") != std::string::npos) moe4096_launches.fetch_add(1, std::memory_order_relaxed);
            return true;
        });

        std::vector<uint16_t> emb(4096u * 5120u, 0x3C00u);
        auto run_pf = [&](int slot, int pos, int nv, bool ced, int flags_extra) {
            launches.store(0, std::memory_order_relaxed);
            moe4096_launches.store(0, std::memory_order_relaxed);
            const int nv_enc = (nv == 4096) ? 0 : (nv & 0xFFF);
            const int flags  = (nv_enc << 8) | flags_extra;
            return eng.run_mega_prefill_2048_mp_worker(slot, pos, emb.data(), 262144, ced, nullptr, flags);
        };
        // (a) task 0: 2048 + 2048 + 1916 in Full-40L CED=0 (each chunk = 80 Attn + 40 MoE = 120 launches).
        assert(run_pf(0, 0,    2048, false, 1 | 4) && launches.load() == 120);
        assert(run_pf(0, 2048, 2048, false, 4)     && launches.load() == 120);
        assert(run_pf(0, 4096, 1916, false, 2 | 4) && launches.load() == 120);
        // (b) LCP seq_rm shrink (6012 -> 3226) + task 11 pos_start > 0 in Full-40L CED=0.
        eng.reset_slot_carry(0);
        assert(run_pf(0, 3226, 2048, false, 1 | 4) && launches.load() == 120);
        // (c) Partial <=1024 right at 128K boundary (start_pos=130560, n_valid=512 -> step 1 sub_valid=0 must not OOB).
        assert(run_pf(0, 130560, 512, false, 2 | 4) && launches.load() == 120);
        // (d) >128K rejected cleanly in Full-40L CED=0 so caller falls back to 12-SB.
        assert(!run_pf(0, 131072, 2048, false, 1 | 2 | 4));
        // (e) Full 256K accepted in 20L CED=1 (40 Attn + 20 MoE + 2 L20 publish_kv = 62 launches).
        pub_kv_launches.store(0, std::memory_order_relaxed);
        assert(run_pf(0, 260096, 2048, true, 1 | 2 | 4) && launches.load() == 62 && pub_kv_launches.load() == 2);
        // (f) T=4096 DDR-Accumulate MoE v2 in 20L CED=1 (80 Attn + 20 MoE_4096 + 4 L20 publish_kv = 104) & CED tail=128.
        pub_kv_launches.store(0, std::memory_order_relaxed);
        assert(run_pf(0, 0, 4096, true, 1 | 2 | 4 | (128 << 20) | DSV41_SP4_FLAG_MEGA_T4096) &&
               launches.load() == 104 && pub_kv_launches.load() == 4 && moe4096_launches.load() == 20);
        // (g) T=4096 DDR-Accumulate MoE v2 in 40L Full-Depth (160 Attn + 40 MoE_4096 = 200) followed by T=2048 tail (120).
        assert(run_pf(0, 0,    4096, false, 1 | 4 | DSV41_SP4_FLAG_MEGA_T4096) &&
               launches.load() == 200 && moe4096_launches.load() == 40);
        assert(run_pf(0, 4096, 189,  false, 2 | 4) &&
               launches.load() == 120 && moe4096_launches.load() == 0);
        // (h) GGML_AXERA_DSV41_MEGA_PREFILL_T4096=0 disables T=4096 cleanly while preserving T=2048.
        setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T4096", "0", 1);
        dsv41_rank_engine eng_no4k;
        assert(eng_no4k.init_runtime_only(cfg) && eng_no4k.init_mp_shmem(uid, "", nullptr) && eng_no4k.load_all_kernels());
        assert(eng_no4k.mega_prefill_ready(true) && eng_no4k.mega_prefill_ready(false));
        assert(!eng_no4k.mega_prefill_4096_ready(true) && !eng_no4k.mega_prefill_4096_ready(false));
        unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T4096");
        // (i) T=8192 opt-in (GGML_AXERA_DSV41_MEGA_PREFILL_T8192=1): 224 MiB shmem, 80 MiB MP SHM staging,
        //     4x emb_bcast4_512 slabs, 20L CED (188+4=192) & 40L Full-Depth (360+4=364), plus T=4096 & T=2048 handoff.
        assert((dsv41_mp_shm_emb_offset_bytes() % 64u) == 0u);
        assert(dsv41_mp_shm_total_bytes(DSV41_MP_MAX_EMB_ROWS_T8192) - dsv41_mp_shm_total_bytes(DSV41_MP_MAX_EMB_ROWS) ==
               4096u * 5120u * sizeof(uint16_t));
        assert(!run_pf(0, 0, 4096, true, 1 | 2 | 4 | DSV41_SP4_FLAG_MEGA_T8192));   // rejected when T8192=0
        assert(!run_pf(0, 0, 4096, true, 1 | 2 | 4 | DSV41_SP4_FLAG_MEGA_T16384));  // rejected when T16384=0

        setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192", "1", 1);
        {
            dsv41_engine_config cfg8k = cfg;
            cfg8k.role_files["sp4_emb_bcast4_t512"] = "sp4_emb_bcast4_512.axmodel";
            dsv41_rank_engine eng8k;
            assert(eng8k.init_runtime_only(cfg8k));
            assert(eng8k.init_mp_shmem(uid, "", nullptr));
            assert(eng8k.runtime().shmem_heap_bytes() == mc_device_runtime::kShmemHeapBytesT8192);
            assert(eng8k.runtime().shmem_moe_partial_bytes() == mc_device_runtime::kShmemMoePartialBytesT8192);
            assert(eng8k.runtime().shmem_mega_moe_pkt_bytes() == mc_device_runtime::kShmemMegaMoePktBytesT8192);
            assert(eng8k.load_all_kernels());
            assert(eng8k.mega_prefill_ready(true) && eng8k.mega_prefill_ready(false));
            assert(eng8k.mega_prefill_4096_ready(true) && eng8k.mega_prefill_4096_ready(false));
            assert(eng8k.mega_prefill_8192_ready(true) && eng8k.mega_prefill_8192_ready(false));
            assert(!eng8k.mega_prefill_16384_ready(true) && !eng8k.mega_prefill_16384_ready(false));
            assert(eng8k.init_persistent_kv_pool(4096, 32, 2));
            assert(eng8k.eager_prepare_prefill_plans());

            std::atomic<int> l8_all{ 0 }, l8_pub{ 0 }, l8_m8k{ 0 }, l8_m4k{ 0 }, l8_eb{ 0 };
            eng8k.runtime().set_sim_executor([&](const mc_kernel_handle & kh, uint32_t,
                                                 const std::vector<mc_io_tensor> &,
                                                 const std::vector<mc_io_tensor> &) {
                l8_all.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("publish_kv") != std::string::npos) l8_pub.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("mega_prefill_moe_8192_") != std::string::npos) l8_m8k.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("mega_prefill_moe_4096_") != std::string::npos) l8_m4k.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("sp4_emb_bcast4") != std::string::npos) l8_eb.fetch_add(1, std::memory_order_relaxed);
                return true;
            });

            std::vector<uint16_t> emb8k(8192u * 5120u, 0x3C00u);
            auto run_pf8 = [&](int pos, int nv, bool ced, int flags_extra) {
                l8_all = 0; l8_pub = 0; l8_m8k = 0; l8_m4k = 0; l8_eb = 0;
                const int nv_enc = (nv == 8192 || nv == 4096) ? 0 : (nv & 0xFFF);
                return eng8k.run_mega_prefill_2048_mp_worker(0, pos, emb8k.data(), 262144, ced, nullptr, (nv_enc << 8) | flags_extra);
            };
            // 20L CED T=8192: 4 emb_bcast4 + 160 Attn + 20 MoE_8192 + 8 L20 pub_kv = 192 (+ CED dec tail=128).
            assert(run_pf8(0, 8192, true, 1 | 2 | 4 | (128 << 20) | DSV41_SP4_FLAG_MEGA_T8192));
            assert(l8_eb == 4 && l8_pub == 8 && l8_m8k == 20 && l8_m4k == 0 && l8_all == 192);
            // 40L Full-Depth T=8192: 4 emb_bcast4 + 320 Attn + 40 MoE_8192 = 364.
            assert(run_pf8(0, 8192, false, 1 | 4 | DSV41_SP4_FLAG_MEGA_T8192));
            assert(l8_eb == 4 && l8_m8k == 40 && l8_m4k == 0 && l8_all == 364);
            // Same engine seamlessly runs T=4096 (2+160+40=202) and T=2048 tail (1+80+40=121).
            assert(run_pf8(8192, 4096, false, 4 | DSV41_SP4_FLAG_MEGA_T4096));
            assert(l8_eb == 2 && l8_m8k == 0 && l8_m4k == 40 && l8_all == 202);
            assert(run_pf8(12288, 512, false, 2 | 4));
            assert(l8_eb == 1 && l8_m8k == 0 && l8_m4k == 0 && l8_all == 121);
            eng8k.release();
        }
        unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");
        // (j) T=16384 opt-in (GGML_AXERA_DSV41_MEGA_PREFILL_T16384=1, T8192 unset): 384 MiB shmem,
        //     ~164.39 MiB MP SHM staging, 8x emb_bcast4_512 slabs, 20L CED (364 launches, 1 watermark sync)
        //     & 40L Full-Depth (688 launches, 2 symmetric watermark syncs at 240 & 480), plus 8K/4K/2K handoff.
        assert(dsv41_mp_shm_total_bytes(DSV41_MP_MAX_EMB_ROWS_T16384) -
               dsv41_mp_shm_total_bytes(DSV41_MP_MAX_EMB_ROWS_T8192) == 8192u * 5120u * sizeof(uint16_t));
        assert(dsv41_mp_shm_total_bytes(DSV41_MP_MAX_EMB_ROWS_T16384) > 164u * 1024u * 1024u &&
               dsv41_mp_shm_total_bytes(DSV41_MP_MAX_EMB_ROWS_T16384) < 165u * 1024u * 1024u);

        setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384", "1", 1);
        {
            dsv41_engine_config cfg16k = cfg;
            cfg16k.role_files["sp4_emb_bcast4_t512"] = "sp4_emb_bcast4_512.axmodel";
            dsv41_rank_engine eng16k;
            assert(eng16k.init_runtime_only(cfg16k));
            assert(eng16k.init_mp_shmem(uid, "", nullptr));
            assert(eng16k.runtime().shmem_heap_bytes() == mc_device_runtime::kShmemHeapBytesT16384);
            assert(eng16k.runtime().shmem_moe_partial_bytes() == mc_device_runtime::kShmemMoePartialBytesT16384);
            assert(eng16k.runtime().shmem_mega_moe_pkt_bytes() == mc_device_runtime::kShmemMegaMoePktBytesT16384);
            assert(eng16k.load_all_kernels());
            assert(eng16k.mega_prefill_ready(true) && eng16k.mega_prefill_ready(false));
            assert(eng16k.mega_prefill_4096_ready(true) && eng16k.mega_prefill_4096_ready(false));
            assert(eng16k.mega_prefill_8192_ready(true) && eng16k.mega_prefill_8192_ready(false));
            assert(eng16k.mega_prefill_16384_ready(true) && eng16k.mega_prefill_16384_ready(false));
            assert(eng16k.init_persistent_kv_pool(4096, 32, 2));
            assert(eng16k.eager_prepare_prefill_plans());

            std::atomic<int> l16_all{ 0 }, l16_pub{ 0 }, l16_m16k{ 0 }, l16_m8k{ 0 }, l16_m4k{ 0 }, l16_eb{ 0 };
            eng16k.runtime().set_sim_executor([&](const mc_kernel_handle & kh, uint32_t,
                                                  const std::vector<mc_io_tensor> &,
                                                  const std::vector<mc_io_tensor> &) {
                l16_all.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("publish_kv") != std::string::npos) l16_pub.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("mega_prefill_moe_16384_") != std::string::npos) l16_m16k.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("mega_prefill_moe_8192_") != std::string::npos) l16_m8k.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("mega_prefill_moe_4096_") != std::string::npos) l16_m4k.fetch_add(1, std::memory_order_relaxed);
                if (kh.role.find("sp4_emb_bcast4") != std::string::npos) l16_eb.fetch_add(1, std::memory_order_relaxed);
                return true;
            });

            std::vector<uint16_t> emb16k(16384u * 5120u, 0x3C00u);
            auto run_pf16 = [&](int pos, int nv, bool ced, int flags_extra) {
                l16_all = 0; l16_pub = 0; l16_m16k = 0; l16_m8k = 0; l16_m4k = 0; l16_eb = 0;
                const int nv_enc = (nv == 16384 || nv == 8192 || nv == 4096) ? 0 : (nv & 0xFFF);
                return eng16k.run_mega_prefill_2048_mp_worker(0, pos, emb16k.data(), 262144, ced, nullptr, (nv_enc << 8) | flags_extra);
            };
            // 20L CED T=16384: 8 emb_bcast4 + 320 Attn + 20 MoE_16384 + 16 L20 pub_kv = 364 (+ CED dec tail=128), 1 watermark sync at 240.
            const uint64_t wm0 = eng16k.runtime().stats(0).watermark_syncs;
            assert(run_pf16(0, 16384, true, 1 | 2 | 4 | (128 << 20) | DSV41_SP4_FLAG_MEGA_T16384));
            const uint64_t wm1 = eng16k.runtime().stats(0).watermark_syncs;
            assert(l16_eb == 8 && l16_pub == 16 && l16_m16k == 20 && l16_m8k == 0 && l16_m4k == 0 && l16_all == 364);
            assert(wm1 - wm0 == 1u);
            // 40L Full-Depth T=16384: 8 emb_bcast4 + 640 Attn + 40 MoE_16384 = 688, 2 symmetric watermark syncs at 240 & 480.
            assert(run_pf16(0, 16384, false, 1 | 4 | DSV41_SP4_FLAG_MEGA_T16384));
            const uint64_t wm2 = eng16k.runtime().stats(0).watermark_syncs;
            assert(l16_eb == 8 && l16_m16k == 40 && l16_m8k == 0 && l16_m4k == 0 && l16_all == 688);
            assert(wm2 - wm1 == 2u);
            // Same engine seamlessly hands off to T=8192 (4+320+40=364), T=4096 (2+160+40=202), and T=2048 tail (1+80+40=121).
            assert(run_pf16(16384, 8192, false, 4 | DSV41_SP4_FLAG_MEGA_T8192));
            assert(l16_eb == 4 && l16_m16k == 0 && l16_m8k == 40 && l16_m4k == 0 && l16_all == 364);
            assert(run_pf16(24576, 4096, false, 4 | DSV41_SP4_FLAG_MEGA_T4096));
            assert(l16_eb == 2 && l16_m16k == 0 && l16_m8k == 0 && l16_m4k == 40 && l16_all == 202);
            assert(run_pf16(28672, 512, false, 2 | 4));
            assert(l16_eb == 1 && l16_m16k == 0 && l16_m8k == 0 && l16_m4k == 0 && l16_all == 121);
            eng16k.release();
            assert(!eng16k.runtime().shmem_active());
        }
        unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384");
        unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL");
        std::printf("[PASS] test_mega_prefill_full40_pos_gt0_and_seq_rm\n");
    }

    // Multibatch Mega-Verify B=2 carry handoff + reset_slot_carry isolation + N=5..8 want_dspark contract.
    {
        setenv("GGML_AXERA_DSV41_MB_MEGA", "1", 1);
        dsv41_engine_config cfg;
        cfg.world        = 1;
        cfg.global_world = 4;
        cfg.global_rank  = 0;
        cfg.prefer_axcl  = false;
        cfg.mega_dir     = "/nonexistent_host_sim_mega";
        cfg.mega_rank_roles.resize(1);
        cfg.mega_rank_neulink_meta.resize(1);
        const char * kMbRoles[] = {
            "mega_verify_swa_l0_b2", "mega_verify_swa_b2", "mega_verify_full_b2",
            "mega_verify_reuse_r2_b2", "mega_verify_publish_b2",
            "mega_verify_reindex_b2", "mega_verify_reuse_r1_b2",
        };
        for (const char * rn : kMbRoles) {
            cfg.mega_rank_roles[0][rn] = std::string(rn) + "_r0.axmodel";
        }
        dsv41_rank_engine eng;
        assert(eng.init_runtime_only(cfg));
        uint8_t uid[128] = {};
        assert(eng.init_mp_shmem(uid, "", nullptr));
        assert(eng.load_all_kernels());
        assert(eng.mb_mega_verify_ready(2));
        assert(eng.init_persistent_kv_pool(4096, 32, 4));

        std::atomic<int> launches{ 0 };
        eng.runtime().set_sim_executor([&](const mc_kernel_handle &, uint32_t,
                                           const std::vector<mc_io_tensor> &,
                                           const std::vector<mc_io_tensor> &) {
            launches.fetch_add(1, std::memory_order_relaxed);
            return true;
        });

        std::vector<uint16_t> emb(8u * 5120u, 0x3C00u);
        std::vector<dsv41_batched_seq_item> items = {
            { /*slot_id=*/0, /*start_pos=*/20, /*active_rows=*/4, /*dst_row_off=*/0 },
            { /*slot_id=*/2, /*start_pos=*/21, /*active_rows=*/4, /*dst_row_off=*/4 },
        };
        int lm_rows = 0, mp_rows = 0;
        assert(eng.run_mb_mega_verify_mp_worker(DSV41_SHARED_BANK, 2, 4, emb.data(), items, 4096,
                                                /*run_tails=*/false, /*run_dspark_tail=*/false,
                                                nullptr, lm_rows, mp_rows));
        assert(launches.load() == 40);
        assert(eng.slot_carry_valid(0));
        assert(eng.slot_carry_valid(2));
        assert(!eng.slot_carry_valid(1));

        // Resetting slot 0 carry must NOT touch slot 2 carry or window KV state.
        eng.reset_slot_carry(0);
        assert(!eng.slot_carry_valid(0));
        assert(eng.slot_carry_valid(2));
        assert(eng.dspark_window_valid_count(0) == 0);
        assert(eng.dspark_window_valid_count(2) == 0);

        // N=5..8 multi-seq prefill with MB_MEGA=1 must stay > 0 so want_dspark populates MTP KV.
        for (int n = 5; n <= 8; ++n) {
            assert(dsv41_adaptive_draft_k(n, 5, /*mb_mega_enabled=*/true) == 3);
        }
        unsetenv("GGML_AXERA_DSV41_MB_MEGA");
        std::printf("[PASS] test_dspark_reset_and_mb_mega_carry_handoff\n");
    }

    // V4 & V8 x B={2,4,8,16} lazy loading, B=16 V8 T=128 2-stage chunked tails, V8 pair_indices, and 12-SB carry scratch.
    {
        auto make_v4_v8_cfg = [](int max_slots) {
            dsv41_engine_config cfg;
            cfg.world        = 1;
            cfg.global_world = 4;
            cfg.global_rank  = 0;
            cfg.max_slots    = max_slots;
            cfg.prefer_axcl  = false;
            cfg.dir          = "/nonexistent_host_sim_base";
            cfg.mega_dir     = "/nonexistent_host_sim_mega";
            cfg.rank_role_files.resize(1);
            cfg.rank_role_files[0]["sb_swa2_t64"]          = "sb_swa2_t64_r0.axmodel";
            cfg.rank_role_files[0]["lm_head_fused_t64"]    = "lm_head_fused_t64_r0.axmodel";
            cfg.rank_role_files[0]["dspark_main_proj_t64"] = "dspark_main_proj_t64_r0.axmodel";
            cfg.mega_rank_roles.resize(1);
            cfg.mega_rank_neulink_meta.resize(1);
            const char * kArchs[] = { "swa_l0", "swa", "full", "reuse_r2", "publish", "reindex", "reuse_r1" };
            for (int rr : { 4, 8 }) {
                for (int B : { 2, 4, 8, 16 }) {
                    const std::string sfx = "_b" + std::to_string(B) + (rr == 8 ? "_v8" : "");
                    for (const char * a : kArchs) {
                        const std::string rn = std::string("mega_verify_") + a + sfx;
                        cfg.mega_rank_roles[0][rn] = rn + "_r0.axmodel";
                        dsv41_neulink_patch_meta nm;
                        nm.neulink_fused = true;
                        nm.slot_cap      = (std::string(a) == "publish" || std::string(a) == "reuse_r1") ? 131072 : 65536;
                        cfg.mega_rank_neulink_meta[0][rn] = nm;
                    }
                }
            }
            return cfg;
        };

        setenv("GGML_AXERA_DSV41_MB_MEGA", "1", 1);

        // (a) max_slots=8, REQ_ROWS unset -> loads V4 & V8 for B=2/4/8, skips B=16.
        unsetenv("GGML_AXERA_DSV41_MB_REQ_ROWS");
        {
            dsv41_rank_engine eng;
            uint8_t uid[128] = {};
            assert(eng.init_runtime_only(make_v4_v8_cfg(8)));
            assert(eng.init_mp_shmem(uid, "", nullptr));
            assert(eng.load_all_kernels());
            for (int B : { 2, 4, 8 }) {
                assert(eng.mb_mega_verify_ready(B, 4));
                assert(eng.mb_mega_verify_ready(B, 8));
            }
            assert(!eng.mb_mega_verify_ready(16, 4));
            assert(!eng.mb_mega_verify_ready(16, 8));
            assert(eng.mb_mega_max_seqs(0) == 8);
        }

        // (b) max_slots=16, REQ_ROWS=4 -> loads ONLY V4 (B=2/4/8/16), skips ALL V8.
        setenv("GGML_AXERA_DSV41_MB_REQ_ROWS", "4", 1);
        {
            dsv41_rank_engine eng;
            uint8_t uid[128] = {};
            assert(eng.init_runtime_only(make_v4_v8_cfg(16)));
            assert(eng.init_mp_shmem(uid, "", nullptr));
            assert(eng.load_all_kernels());
            for (int B : { 2, 4, 8, 16 }) {
                assert(eng.mb_mega_verify_ready(B, 4));
                assert(!eng.mb_mega_verify_ready(B, 8));
            }
            assert(eng.mb_mega_active_req_rows() == 4);
            assert(eng.mb_mega_max_seqs(4) == 16);
        }

        // (c) max_slots=16, REQ_ROWS=8 -> loads ONLY V8 (B=2/4/8/16), runs B=16 V8 (T=128) 2-stage chunked tails!
        setenv("GGML_AXERA_DSV41_MB_REQ_ROWS", "8", 1);
        {
            dsv41_rank_engine eng;
            uint8_t uid[128] = {};
            assert(eng.init_runtime_only(make_v4_v8_cfg(16)));
            assert(eng.init_mp_shmem(uid, "", nullptr));
            assert(eng.load_all_kernels());
            for (int B : { 2, 4, 8, 16 }) {
                assert(!eng.mb_mega_verify_ready(B, 4));
                assert(eng.mb_mega_verify_ready(B, 8));
            }
            assert(eng.mb_mega_active_req_rows() == 8);
            assert(eng.mb_mega_max_seqs(8) == 16);
            assert(eng.init_persistent_kv_pool(65536, 64, 16));
            // Verify 12-SB carry_pool scratch (8 slots = 32 KB) allocated alongside 16-slot canonical carry_pool (64 KB).
            assert(eng.kv_pool_all(0).layers[2].carry_pool.bytes == 16u * DSV41_CARRY_ROW_BYTES);
            assert(eng.kv_pool_all(0).layers[2].sb_carry_scratch.ptr != nullptr);
            assert(eng.kv_pool_all(0).layers[2].sb_carry_scratch.bytes == 8u * DSV41_CARRY_ROW_BYTES);

            std::atomic<int> mega_launches{ 0 };
            std::atomic<int> lm_launches{ 0 };
            std::atomic<int> mp_launches{ 0 };
            eng.runtime().set_sim_executor([&](const mc_kernel_handle & kh, uint32_t,
                                               const std::vector<mc_io_tensor> &,
                                               const std::vector<mc_io_tensor> &) {
                if (kh.role.rfind("mega_verify_", 0) == 0) mega_launches.fetch_add(1, std::memory_order_relaxed);
                else if (kh.role.rfind("lm_head_", 0) == 0) lm_launches.fetch_add(1, std::memory_order_relaxed);
                else if (kh.role.rfind("dspark_main_proj_", 0) == 0) mp_launches.fetch_add(1, std::memory_order_relaxed);
                return true;
            });

            // 20 MiB SHM scratch (same size as dsv41_mp_shm::emb_bf16 = 2048 * 5120 u16).
            std::vector<uint16_t> shm_emb((size_t) 2048u * 5120u, 0x3C00u);
            std::vector<dsv41_batched_seq_item> items;
            std::vector<dsv41_mp_seed_stage_desc> stages;
            for (int b = 0; b < 16; ++b) {
                items.push_back({ /*slot_id=*/b, /*start_pos=*/20 + b, /*active_rows=*/8, /*dst_row_off=*/b * 8 });
                stages.push_back({ /*slot_id=*/b, /*src_row_off=*/b * 8, /*n_rows=*/8 });
            }
            std::vector<vocab_shard_top1> top1(128);
            uint8_t topk_ok = 99u;
            dsv41_rank_engine::mb_tail_io tio{};
            tio.want_top1     = true;
            tio.want_topk     = false;
            tio.want_stage    = true;
            tio.n_seed_stages = (int) stages.size();
            tio.seed_stages   = stages.data();
            tio.out_top1      = top1.data();
            tio.out_topk_ok   = &topk_ok;

            int lm_rows = 0, mp_rows = 0;
            assert(eng.run_mb_mega_verify_mp_worker(DSV41_SHARED_BANK, 16, 8, shm_emb.data(), items, 65536,
                                                    /*run_tails=*/true, /*run_dspark_tail=*/true,
                                                    nullptr, lm_rows, mp_rows, &tio));
            assert(mega_launches.load() == 40);
            assert(lm_launches.load() == 2);   // 2 x T=64 chunks for T=128
            assert(mp_launches.load() == 2);   // 2 x T=64 chunks for T=128
            assert(lm_rows == 64 && mp_rows == 64);
            assert(topk_ok == 0u);
            for (int b = 0; b < 16; ++b) {
                assert(eng.slot_carry_valid(b));
            }
        }

        // (d) 12-SB carry_pool scratch remap end-to-end in HOST_SIM with slots 11 & 14 (>= 8).
        unsetenv("GGML_AXERA_DSV41_MB_REQ_ROWS");
        {
            dsv41_engine_config cfg;
            cfg.world        = 1;
            cfg.global_world = 4;
            cfg.global_rank  = 0;
            cfg.max_slots    = 16;
            cfg.prefer_axcl  = false;
            cfg.dir          = "/nonexistent_host_sim_sb";
            cfg.rank_role_files.resize(1);
            for (const char * rn : { "sb_swa2_t8", "sb_full_r2_t8", "sb_carry_full_r2_t8",
                                     "sb_reuse3_r2_t8", "sb_pub_r3_t8", "sb_reidx_r3_t8",
                                     "sb_reidx_r3_tap_t8", "lm_head_fused_t8",
                                     "attn_batched_swa_t8", "attn_batched_full_t8", "attn_batched_carry_full_t8",
                                     "attn_batched_reuse_r2_t8", "attn_batched_publish_t8",
                                     "attn_batched_reindex_t8", "attn_batched_reuse_r1_t8", "moe_t8" }) {
                cfg.rank_role_files[0][rn] = std::string(rn) + "_r0.axmodel";
            }
            dsv41_rank_engine eng;
            uint8_t uid[128] = {};
            assert(eng.init_runtime_only(cfg));
            assert(eng.init_mp_shmem(uid, "", nullptr));
            assert(eng.load_all_kernels());
            assert(eng.compiled_sb_carry_slots(0) == 8);
            assert(eng.init_persistent_kv_pool(4096, 8, 16));
            assert(eng.kv_pool_all(0).layers[2].carry_pool.bytes >= 16u * DSV41_CARRY_ROW_BYTES);
            assert(eng.kv_pool_all(0).layers[2].sb_carry_scratch.ptr != nullptr);
            assert(eng.kv_pool_all(0).layers[2].sb_carry_scratch.bytes == 8u * DSV41_CARRY_ROW_BYTES);
            assert(eng.build_batched_exec_plan(/*bucket_idx=*/0, /*enable_dspark=*/false, /*use_carry_pool=*/true));

            // Write distinct sentinel into canonical carry_pool[11] & [14] to verify D2D copy into scratch[0] & [1].
            uint8_t * cp2 = static_cast<uint8_t *>(eng.kv_pool_all(0).layers[2].carry_pool.ptr);
            std::memset(cp2 + 11u * DSV41_CARRY_ROW_BYTES, 0xAB, DSV41_CARRY_ROW_BYTES);
            std::memset(cp2 + 14u * DSV41_CARRY_ROW_BYTES, 0xCD, DSV41_CARRY_ROW_BYTES);

            comm_group          comm(comm_options{ 1, comm_mode::NONE, 0 });
            multichip_scheduler sched(sched_config{ 1, false, 0, false });
            std::vector<dsv41_batched_seq_item> items = {
                { /*slot_id=*/11, /*start_pos=*/21, /*active_rows=*/4, /*dst_row_off=*/0 },
                { /*slot_id=*/14, /*start_pos=*/23, /*active_rows=*/4, /*dst_row_off=*/4 },
            };
            assert(eng.prepare_batched_step_state(items, 8, 4096, &sched, /*use_carry_pool=*/true));
            assert(eng.run_batched_40l_all_ranks(items, /*bucket_idx=*/0, comm, sched,
                                                 /*in_graph_comm=*/false, /*run_tails=*/false, /*use_carry_pool=*/true));
            const uint8_t * sc2 = static_cast<const uint8_t *>(eng.kv_pool_all(0).layers[2].sb_carry_scratch.ptr);
            assert(sc2[0] == 0xAB && sc2[DSV41_CARRY_ROW_BYTES - 1] == 0xAB);
            assert(sc2[DSV41_CARRY_ROW_BYTES] == 0xCD && sc2[2u * DSV41_CARRY_ROW_BYTES - 1] == 0xCD);
            assert(eng.slot_carry_valid(11) && eng.slot_carry_valid(14));
        }

        unsetenv("GGML_AXERA_DSV41_MB_MEGA");
        std::printf("[PASS] test_v4_v8_b16_lazy_load_t128_chunked_tails_and_sb_carry_scratch\n");
    }
    return 0;
}

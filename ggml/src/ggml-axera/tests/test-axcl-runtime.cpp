// Host unit tests for mc_device_runtime AXCL 3.1.0 In-Place AllReduce D2D staging & SHM fallback.
#include "../core/axcl_runtime.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace axera;

namespace {

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float    f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct trace_event {
    int          rank           = 0;
    std::string  op;
    const void * src            = nullptr;
    void *       dst            = nullptr;
    size_t       count          = 0;
    bool         on_comm_stream = false;
};

void test_ccl_inplace_d2d_staging_call_order() {
    mc_device_runtime rt;
    assert(rt.init(/*world=*/1, /*prefer_axcl=*/false));
    assert(rt.ccl_inplace());  // default ON for AXCL 3.1.0 2-hop C2C ring

    constexpr size_t kCount = 5120;
    mc_buffer send_buf = rt.alloc(0, kCount * sizeof(uint16_t));
    mc_buffer recv_buf = rt.alloc(0, kCount * sizeof(uint16_t));
    assert(send_buf.ptr && recv_buf.ptr && send_buf.ptr != recv_buf.ptr);

    std::vector<uint16_t> h_in(kCount), h_out(kCount, 0);
    for (size_t i = 0; i < kCount; ++i) {
        h_in[i] = f32_to_bf16(static_cast<float>((i % 17) + 1) * 0.25f);
    }
    assert(rt.memcpy_h2d(0, send_buf.ptr, h_in.data(), kCount * sizeof(uint16_t)));

    std::vector<trace_event> trace;
    rt.set_ccl_trace([&](int r, const char * op, const void * s, void * d, size_t n, bool comm_st) {
        trace.push_back({ r, op, s, d, n, comm_st });
    });

    // 1. Out-of-place buffers (send != recv) on compute stream -> D2D stage THEN in-place ccl_allreduce(recv, recv).
    assert(rt.ccl_allreduce_bf16(0, send_buf.ptr, recv_buf.ptr, kCount, /*on_comm_stream=*/false));
    assert(trace.size() == 2);
    assert(trace[0].op == "memcpy_d2d");
    assert(trace[0].src == send_buf.ptr && trace[0].dst == recv_buf.ptr && trace[0].count == kCount && !trace[0].on_comm_stream);
    assert(trace[1].op == "ccl_allreduce_inplace");
    assert(trace[1].src == recv_buf.ptr && trace[1].dst == recv_buf.ptr && trace[1].count == kCount && !trace[1].on_comm_stream);

    auto st = rt.stats(0);
    assert(st.ccl_d2d_stages == 1);
    assert(st.ccl_axccl_calls == 1);
    assert(st.bytes_d2d == kCount * sizeof(uint16_t));

    assert(rt.memcpy_d2h(0, h_out.data(), recv_buf.ptr, kCount * sizeof(uint16_t)));
    for (size_t i = 0; i < kCount; ++i) {
        assert(h_out[i] == h_in[i]);
    }

    // 2. Out-of-place buffers on comm stream -> both D2D and in-place AllReduce use comm_stream.
    trace.clear();
    assert(rt.ccl_allreduce_bf16(0, send_buf.ptr, recv_buf.ptr, kCount, /*on_comm_stream=*/true));
    assert(trace.size() == 2);
    assert(trace[0].op == "memcpy_d2d" && trace[0].on_comm_stream);
    assert(trace[1].op == "ccl_allreduce_inplace" && trace[1].on_comm_stream);
    assert(rt.stats(0).ccl_d2d_stages == 2);

    // 3. Already in-place (send == recv) -> zero redundant D2D copy, direct in-place AllReduce.
    trace.clear();
    assert(rt.ccl_allreduce_bf16(0, recv_buf.ptr, recv_buf.ptr, kCount, /*on_comm_stream=*/false));
    assert(trace.size() == 1);
    assert(trace[0].op == "ccl_allreduce_inplace");
    assert(trace[0].src == recv_buf.ptr && trace[0].dst == recv_buf.ptr);
    assert(rt.stats(0).ccl_d2d_stages == 2);

    // 4. Verified OFF fallback (GGML_AXERA_CCL_INPLACE=0 / set_ccl_inplace(false)) -> out-of-place direct call.
    rt.set_ccl_inplace(false);
    trace.clear();
    assert(rt.ccl_allreduce_bf16(0, send_buf.ptr, recv_buf.ptr, kCount, /*on_comm_stream=*/false));
    assert(trace.size() == 1);
    assert(trace[0].op == "ccl_allreduce_outofplace");
    assert(trace[0].src == send_buf.ptr && trace[0].dst == recv_buf.ptr);
    assert(rt.stats(0).ccl_d2d_stages == 2);

    rt.free(recv_buf);
    rt.free(send_buf);
    rt.finalize();
    std::printf("[PASS] test_ccl_inplace_d2d_staging_call_order\n");
}

void test_ccl_inplace_auto_fallback_to_shm_on_0x80305b04() {
    constexpr int    kWorld = 4;
    constexpr size_t kCount = 256;
    const std::string tag   = "/tmp/dsv41_rt_test_" + std::to_string(static_cast<long>(::getpid()));

    mc_device_runtime rt;
    assert(rt.init(kWorld, /*prefer_axcl=*/false));
    rt.set_ar_mode(ar_mode::AUTO);
    rt.set_ccl_inplace(true);
    rt.set_sim_ccl_status(AXERA_AXCCL_UNSUPPORTED_OP);

    std::vector<mc_buffer> send_b(kWorld), recv_b(kWorld);
    for (int r = 0; r < kWorld; ++r) {
        assert(rt.init_ccl_mp(r, kWorld, tag));
        send_b[r] = rt.alloc(r, kCount * sizeof(uint16_t));
        recv_b[r] = rt.alloc(r, kCount * sizeof(uint16_t));
        std::vector<uint16_t> vals(kCount, f32_to_bf16(static_cast<float>(r + 1)));
        assert(rt.memcpy_h2d(r, send_b[r].ptr, vals.data(), kCount * sizeof(uint16_t)));
    }

    // Call 1: D2D stages -> axCclAllReduce returns 0x80305b04 -> transparent SHM AVX2 fallback (sum = 1+2+3+4 = 10).
    std::vector<std::thread> ths;
    for (int r = 0; r < kWorld; ++r) {
        ths.emplace_back([&, r]() {
            assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, kCount, false));
            assert(rt.using_shm_ar(r));
            // Call 2: latched SHM directly (no extra D2D stage or AXCCL retry).
            assert(rt.ccl_allreduce_bf16(r, send_b[r].ptr, recv_b[r].ptr, kCount, false));
        });
    }
    for (auto & t : ths) t.join();

    for (int r = 0; r < kWorld; ++r) {
        auto st = rt.stats(r);
        assert(st.ccl_d2d_stages == 1);
        assert(st.ccl_axccl_calls == 1);
        assert(st.ccl_shm_calls == 2);
        std::vector<uint16_t> out(kCount, 0);
        assert(rt.memcpy_d2h(r, out.data(), recv_b[r].ptr, kCount * sizeof(uint16_t)));
        for (size_t i = 0; i < kCount; ++i) {
            assert(std::fabs(bf16_to_f32(out[i]) - 10.0f) < 1e-3f);
        }
        rt.free(recv_b[r]);
        rt.free(send_b[r]);
    }
    rt.finalize();
    std::printf("[PASS] test_ccl_inplace_auto_fallback_to_shm_on_0x80305b04\n");
}

void test_neulink_set_imm_patching_36_sites() {
    // Build a realistic 36-site patch table matching AX8860 NeuLink fused templates:
    //   16 active-bank signal sites (4 signals x 2 peers x 2 words)
    // +  8 inactive-bank local reset signal sites (4 signals x 1 self peer x 2 words)
    // + 12 partial/buffer sites (3 peers x 2 words x 2 subchannels) = 36 sites.
    const char * kSigs[8] = {
        "even_s1_b", "even_s1_a", "even_s2_b", "even_s2_a",
        "odd_s1_b",  "odd_s1_a",  "odd_s2_b",  "odd_s2_a",
    };

    neulink_patch_addrs addrs{};
    for (int p = 0; p < 4; ++p) {
        addrs.buf_pa_div32[p] = (0x240000000ULL + static_cast<uint64_t>(p) * 0x08000000ULL) >> 5;
        for (int s = 0; s < 8; ++s) {
            addrs.sig_val[s][p] = (p == 0)
                ? static_cast<uint64_t>(0x80u + static_cast<uint32_t>(s))
                : (0x4800000000ULL + static_cast<uint64_t>(p) * 0x100000000ULL + static_cast<uint64_t>(s) * 4ULL);
        }
    }

    std::string table_partial;
    std::string table_buffer;
    size_t      off = 64;
    auto        add_pair = [&](const char * res, int peer) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%zu 0xdeadbeef # %s peer=%d gpr=0 hi=0\n", off, res, peer);
        table_partial += buf;
        std::snprintf(buf, sizeof(buf), "%zu 0xdeadbeef # %s peer=%d gpr=1 hi=1\n", off + 8, res, peer);
        table_partial += buf;
        const char * res_b = (std::strcmp(res, "partial") == 0) ? "buffer" : res;
        std::snprintf(buf, sizeof(buf), "%zu 0xdeadbeef # %s peer=%d gpr=0 hi=0\n", off, res_b, peer);
        table_buffer += buf;
        std::snprintf(buf, sizeof(buf), "%zu 0xdeadbeef # %s peer=%d gpr=1 hi=1\n", off + 8, res_b, peer);
        table_buffer += buf;
        off += 16;
    };

    const int partners[4] = { 3, 1, 1, 3 };
    for (int s = 0; s < 4; ++s) {
        add_pair(kSigs[s], 0);
        add_pair(kSigs[s], partners[s]);
    }
    for (int s = 4; s < 8; ++s) {
        add_pair(kSigs[s], 0);
    }
    for (int sc = 0; sc < 2; ++sc) {
        for (int p : { 0, 1, 3 }) {
            add_pair("partial", p);
        }
    }

    std::vector<uint8_t> blob_p(off + 64, 0xCCu);
    std::vector<uint8_t> blob_b(off + 64, 0xCCu);
    assert(patch_neulink_axmodel_blob(blob_p, table_partial, /*rank=*/0, addrs, 36));
    assert(patch_neulink_axmodel_blob(blob_b, table_buffer,  /*rank=*/0, addrs, 36));
    assert(blob_p == blob_b);

    // Verify exact patched 64-bit values (little-endian lo at off, hi at off+8).
    auto read_u32 = [](const std::vector<uint8_t> & b, size_t o) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, b.data() + o, sizeof(v));
        return v;
    };
    auto check_pair = [&](size_t o, uint64_t expected) {
        const uint32_t lo = read_u32(blob_p, o);
        const uint32_t hi = read_u32(blob_p, o + 8);
        assert((static_cast<uint64_t>(hi) << 32 | lo) == expected);
    };
    size_t cur = 64;
    for (int s = 0; s < 4; ++s) {
        check_pair(cur, addrs.sig_val[s][0]);           cur += 16;
        check_pair(cur, addrs.sig_val[s][partners[s]]); cur += 16;
    }
    for (int s = 4; s < 8; ++s) {
        check_pair(cur, addrs.sig_val[s][0]);           cur += 16;
    }
    for (int sc = 0; sc < 2; ++sc) {
        for (int p : { 0, 1, 3 }) {
            check_pair(cur, addrs.buf_pa_div32[p]);     cur += 16;
        }
    }

    // Negative guards: wrong site count, out-of-bounds offset, zero remote PA, unknown resource.
    assert(!patch_neulink_axmodel_blob(blob_p, table_partial, 0, addrs, 37));
    std::vector<uint8_t> tiny_blob(32, 0);
    assert(!patch_neulink_axmodel_blob(tiny_blob, table_partial, 0, addrs, 36));
    neulink_patch_addrs bad_addrs = addrs;
    bad_addrs.buf_pa_div32[3] = 0;
    assert(!patch_neulink_axmodel_blob(blob_p, table_partial, 0, bad_addrs, 36));
    assert(!patch_neulink_axmodel_blob(blob_p, "64 0x0 # bogus_res peer=0 gpr=0 hi=0\n", 0, addrs, 1));

    std::printf("[PASS] test_neulink_set_imm_patching_36_sites\n");
}

void test_1hop_c2c_ring_discovery() {
    std::vector<int32_t> ring;

    // 1. Identity ring 0-1-2-3-0 -> prefers {0, 1, 2, 3}.
    const uint8_t adj_id[16] = {
        1, 1, 0, 1,
        1, 1, 1, 0,
        0, 1, 1, 1,
        1, 0, 1, 1,
    };
    assert(discover_1hop_c2c_ring(adj_id, 4, ring));
    assert(ring == (std::vector<int32_t>{ 0, 1, 2, 3 }));

    // 2. Permuted 4-chip ring topology: 0 <-> 1 <-> 3 <-> 2 <-> 0 (0-3 and 1-2 are 2-hop!).
    const uint8_t adj_0132[16] = {
        1, 1, 1, 0,
        1, 1, 0, 1,
        1, 0, 1, 1,
        0, 1, 1, 1,
    };
    assert(discover_1hop_c2c_ring(adj_0132, 4, ring));
    assert(ring == (std::vector<int32_t>{ 0, 1, 3, 2 }));

    // 3. Another permutation: 0 <-> 2 <-> 1 <-> 3 <-> 0.
    const uint8_t adj_0213[16] = {
        1, 0, 1, 1,
        0, 1, 1, 1,
        1, 1, 1, 0,
        1, 1, 0, 1,
    };
    assert(discover_1hop_c2c_ring(adj_0213, 4, ring));
    assert(ring == (std::vector<int32_t>{ 0, 2, 1, 3 }));

    // 4. Non-ring star topology (center 0, no edges among {1,2,3}) -> must fail cleanly.
    const uint8_t adj_star[16] = {
        1, 1, 1, 1,
        1, 1, 0, 0,
        1, 0, 1, 0,
        1, 0, 0, 1,
    };
    assert(!discover_1hop_c2c_ring(adj_star, 4, ring));
    assert(ring.empty());

    std::printf("[PASS] test_1hop_c2c_ring_discovery\n");
}

void test_shmem_mutual_exclusion_and_host_sim_lifecycle() {
    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");
    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384");
    mc_device_runtime rt;
    assert(rt.init(/*world=*/1, /*prefer_axcl=*/false));
    uint8_t uid[128] = {};
    assert(rt.init_shmem_mp_from_uid(/*global_rank=*/0, /*global_world=*/4, uid, "", nullptr));
    assert(rt.shmem_active());
    assert(rt.shmem_heap_bytes() == mc_device_runtime::kShmemHeapBytes);
    assert(rt.shmem_attn_partial() != nullptr);
    assert(rt.shmem_moe_partial() != nullptr);
    assert(rt.shmem_partial_bytes() == mc_device_runtime::kShmemPartialBytes);
    assert(rt.shmem_moe_partial_bytes() == mc_device_runtime::kShmemMoePartialBytes);
    assert(rt.shmem_moe_partial_bytes() >= 4097u * 5120u * 2u);
    assert(rt.shmem_mega_moe_pkt_bytes() == mc_device_runtime::kShmemMegaMoePktBytes);
    assert(rt.shmem_mega_moe_pkt_bytes() >= 4u * 10534912u);
    assert(rt.is_shmem_ptr(rt.shmem_attn_partial()));
    assert(rt.is_shmem_ptr(static_cast<uint8_t *>(rt.shmem_moe_partial()) + 40u * 1024u * 1024u));

    // Strict mutual exclusion: AXCCL init paths MUST fail while AXSHMEM is active.
    assert(!rt.init_ccl_mp(0, 4, "/tmp/unused"));
    uint8_t ccl_root[4096] = {};
    assert(!rt.init_ccl_mp_from_root(0, 4, ccl_root, nullptr));

    // Freeing a non-owning view into AXSHMEM must zero the handle without freeing the symmetric heap.
    mc_buffer alias{ 0, rt.shmem_attn_partial(), rt.shmem_partial_bytes() };
    rt.free(alias);
    assert(alias.ptr == nullptr && alias.bytes == 0);
    assert(rt.shmem_attn_partial() != nullptr);

    // Load an in-RAM fused kernel handle and verify neulink_fused flag propagation.
    const uint8_t fake_blob[16] = {};
    mc_kernel_handle h;
    assert(rt.load_kernel_from_mem(0, "attn_batched_swa_t8", "tmpl.axmodel", fake_blob, sizeof(fake_blob), true, h));
    assert(h.loaded && h.neulink_fused);
    rt.unload_kernel(h);
    rt.finalize();
    assert(!rt.shmem_active());
    assert(rt.shmem_heap_bytes() == 0);

    // Dynamic T=8192 opt-in sizing: 224 MiB heap with 84 MiB moe_partial & 84 MiB mega_moe_pkt.
    setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192", "1", 1);
    {
        mc_device_runtime rt8k;
        assert(rt8k.init(/*world=*/1, /*prefer_axcl=*/false));
        assert(rt8k.init_shmem_mp_from_uid(/*global_rank=*/0, /*global_world=*/4, uid, "", nullptr));
        assert(rt8k.shmem_heap_bytes() == mc_device_runtime::kShmemHeapBytesT8192);
        assert(rt8k.shmem_moe_partial_bytes() == mc_device_runtime::kShmemMoePartialBytesT8192);
        assert(rt8k.shmem_moe_partial_bytes() >= 8193u * 5120u * 2u);
        assert(rt8k.shmem_mega_moe_pkt_bytes() == mc_device_runtime::kShmemMegaMoePktBytesT8192);
        assert(rt8k.shmem_mega_moe_pkt_bytes() >= 4u * 21069824u);
        assert(rt8k.is_shmem_ptr(static_cast<uint8_t *>(rt8k.shmem_moe_partial()) + 80u * 1024u * 1024u));
        assert(rt8k.is_shmem_ptr(static_cast<uint8_t *>(rt8k.shmem_mega_moe_pkt()) + 80u * 1024u * 1024u));
        rt8k.finalize();
        assert(!rt8k.shmem_active() && rt8k.shmem_heap_bytes() == 0);
    }
    // Dynamic T=16384 opt-in sizing: 384 MiB heap with 164 MiB moe_partial & 164 MiB mega_moe_pkt.
    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");
    setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384", "1", 1);
    {
        mc_device_runtime rt16k;
        assert(rt16k.init(/*world=*/1, /*prefer_axcl=*/false));
        assert(rt16k.init_shmem_mp_from_uid(/*global_rank=*/0, /*global_world=*/4, uid, "", nullptr));
        assert(rt16k.shmem_heap_bytes() == mc_device_runtime::kShmemHeapBytesT16384);
        assert(rt16k.shmem_heap_bytes() == 384ULL * 1024ULL * 1024ULL);
        assert(rt16k.shmem_moe_partial_bytes() == mc_device_runtime::kShmemMoePartialBytesT16384);
        assert(rt16k.shmem_moe_partial_bytes() >= 16385u * 5120u * 2u);
        assert(rt16k.shmem_mega_moe_pkt_bytes() == mc_device_runtime::kShmemMegaMoePktBytesT16384);
        assert(rt16k.shmem_mega_moe_pkt_bytes() >= 4u * 42139648u);
        assert(rt16k.is_shmem_ptr(static_cast<uint8_t *>(rt16k.shmem_moe_partial()) + 160u * 1024u * 1024u));
        assert(rt16k.is_shmem_ptr(static_cast<uint8_t *>(rt16k.shmem_mega_moe_pkt()) + 160u * 1024u * 1024u));
        assert(!rt16k.is_shmem_ptr(static_cast<uint8_t *>(rt16k.shmem_moe_partial()) + rt16k.shmem_moe_partial_bytes()));
        assert(!rt16k.is_shmem_ptr(static_cast<uint8_t *>(rt16k.shmem_mega_moe_pkt()) + rt16k.shmem_mega_moe_pkt_bytes()));
        // Verify HOST_SIM synthetic peer PA ranges are strictly ordered and non-overlapping at 384 MiB.
        const auto & pa_attn = rt16k.shmem_patch_addrs(/*is_moe_slot=*/false);
        const auto & pa_moe  = rt16k.shmem_patch_addrs(/*is_moe_slot=*/true);
        for (int p = 0; p < 4; ++p) {
            const uint64_t b_attn = pa_attn.buf_pa_div32[p] << 5;
            const uint64_t b_moe  = pa_moe.buf_pa_div32[p] << 5;
            const uint64_t b_apkt = pa_attn.mega_attn_pkt_pa_div32[p] << 5;
            const uint64_t b_mpkt = pa_attn.mega_moe_pkt_pa_div32[p] << 5;
            const uint64_t b_sync = pa_attn.mega_sync_buf_pa_div32[p] << 5;
            assert(b_attn + mc_device_runtime::kShmemPartialBytes <= b_moe);
            assert(b_moe  + mc_device_runtime::kShmemMoePartialBytesT16384 <= b_apkt);
            assert(b_apkt + mc_device_runtime::kShmemMegaAttnPktBytes <= b_mpkt);
            assert(b_mpkt + mc_device_runtime::kShmemMegaMoePktBytesT16384 <= b_sync);
        }
        rt16k.finalize();
        assert(!rt16k.shmem_active() && rt16k.shmem_heap_bytes() == 0);
    }
    // Explicit T16384=0 && T8192=0 restores default 144 MiB / 44 MiB (T=4096) sizing.
    setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384", "0", 1);
    setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192", "0", 1);
    {
        mc_device_runtime rt4k;
        assert(rt4k.init(/*world=*/1, /*prefer_axcl=*/false));
        assert(rt4k.init_shmem_mp_from_uid(/*global_rank=*/0, /*global_world=*/4, uid, "", nullptr));
        assert(rt4k.shmem_heap_bytes() == mc_device_runtime::kShmemHeapBytes);
        assert(rt4k.shmem_moe_partial_bytes() == mc_device_runtime::kShmemMoePartialBytes);
        assert(rt4k.shmem_mega_moe_pkt_bytes() == mc_device_runtime::kShmemMegaMoePktBytes);
        rt4k.finalize();
    }
    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384");
    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");
    std::printf("[PASS] test_shmem_mutual_exclusion_and_host_sim_lifecycle\n");
}

}  // namespace

void test_neulink_set_imm_patching_56_sites_dual_buffer() {
    // 56 sites: 12 partial_attn (3 peers x 2 words x 2 subch) + 12 partial_moe + 32 signal sites.
    std::vector<uint8_t> blob(56u * 8u, 0xCC);
    neulink_patch_addrs addrs_attn{};
    neulink_patch_addrs addrs_moe{};
    const char * sigs[8] = {
        "even_s1_b", "even_s1_a", "even_s2_b", "even_s2_a",
        "odd_s1_b", "odd_s1_a", "odd_s2_b", "odd_s2_a",
    };
    for (int p = 0; p < 4; ++p) {
        addrs_attn.buf_pa_div32[p] = 0x100000000ULL + (uint64_t) (p + 1) * 0x100000ULL;
        addrs_moe.buf_pa_div32[p]  = 0x200000000ULL + (uint64_t) (p + 1) * 0x100000ULL;
        for (int s = 0; s < 8; ++s) {
            const uint64_t sv = (p == 0) ? (uint64_t) s : (0x300000000ULL + (uint64_t) p * 0x1000ULL + (uint64_t) s * 4ULL);
            addrs_attn.sig_val[s][p] = sv;
            addrs_moe.sig_val[s][p]  = sv;
        }
    }
    std::string table;
    size_t off = 0;
    const int peers[3] = { 0, 1, 3 };
    for (int rep = 0; rep < 2; ++rep) {
        for (int p : peers) {
            for (int hi = 0; hi <= 1; ++hi) {
                table += std::to_string(off) + " 0x0 # partial_attn peer=" + std::to_string(p) + " gpr=0 hi=" + std::to_string(hi) + "\n";
                off += 8;
            }
            for (int hi = 0; hi <= 1; ++hi) {
                table += std::to_string(off) + " 0x0 # partial_moe peer=" + std::to_string(p) + " gpr=0 hi=" + std::to_string(hi) + "\n";
                off += 8;
            }
        }
    }
    for (int s = 0; s < 8; ++s) {
        for (int p : { 0, 1 }) {
            for (int hi = 0; hi <= 1; ++hi) {
                table += std::to_string(off) + " 0x0 # " + sigs[s] + " peer=" + std::to_string(p) + " gpr=0 hi=" + std::to_string(hi) + "\n";
                off += 8;
            }
        }
    }
    assert(patch_neulink_axmodel_blob(blob, table, /*rank=*/0, addrs_attn, 56, &addrs_moe));
    uint32_t attn_lo = 0, attn_hi = 0, moe_lo = 0, moe_hi = 0;
    std::memcpy(&attn_lo, blob.data() + 0,  4);
    std::memcpy(&attn_hi, blob.data() + 8,  4);
    std::memcpy(&moe_lo,  blob.data() + 16, 4);
    std::memcpy(&moe_hi,  blob.data() + 24, 4);
    assert((((uint64_t) attn_hi << 32) | attn_lo) == addrs_attn.buf_pa_div32[0]);
    assert((((uint64_t) moe_hi  << 32) | moe_lo)  == addrs_moe.buf_pa_div32[0]);
    std::printf("[PASS] test_neulink_set_imm_patching_56_sites_dual_buffer\n");
}


static void test_dev_pa_and_u64_addr_u32_descriptor() {
    axera::mc_device_runtime rt;
    assert(rt.init(1, /*prefer_axcl=*/false));
    axera::mc_buffer target = rt.alloc(0, 4096);
    assert(target.ptr != nullptr);
    const uint64_t pa = rt.get_dev_pa(0, target.ptr);
    assert(pa == static_cast<uint64_t>(reinterpret_cast<uintptr_t>(target.ptr)));
    axera::mc_buffer desc = rt.alloc_u64_addr_u32(0, target.ptr);
    assert(desc.ptr != nullptr && desc.bytes == 8u);
    uint32_t words[2] = { 0, 0 };
    assert(rt.memcpy_d2h(0, words, desc.ptr, sizeof(words), false));
    assert((static_cast<uint64_t>(words[1]) << 32 | static_cast<uint64_t>(words[0])) == pa);
    assert(rt.get_dev_pa(0, nullptr) == 0);
    rt.free(desc);
    rt.free(target);
    std::printf("[PASS] test_dev_pa_and_u64_addr_u32_descriptor\n");
}

static void test_hw_health_and_topology_probe() {
    // 1. Symmetric healthy 4-chip board with non-identity 1-hop C2C ring [0, 1, 3, 2] (Gen4 x4 on Gen5 chip).
    const uint8_t adj_0132[16] = {
        1, 1, 1, 0,
        1, 1, 0, 1,
        1, 0, 1, 1,
        0, 1, 1, 1,
    };
    mc_hw_probe_info healthy[4]{};
    for (int d = 0; d < 4; ++d) {
        healthy[d] = { d, 0, 0x86u + (uint32_t) d, 0, 0, 16000u, 32000u, 4u, 4u, 4100.0 + d * 40.0, 1u, 1u };
    }
    const auto r_ok = evaluate_hw_health_and_topology(adj_0132, 4, healthy);
    assert(r_ok.c2c_ring_ok && r_ok.c2c_adj_symmetric && !r_ok.pcie_degraded_any);
    assert(r_ok.ring_order == std::vector<int32_t>({ 0, 1, 3, 2 }));
    assert(r_ok.degraded_devs.empty());

    // 2. Single-slot PCIe bandwidth degradation (< 50% of peer mean) triggers prominent warning.
    mc_hw_probe_info bw_deg[4];
    for (int d = 0; d < 4; ++d) bw_deg[d] = healthy[d];
    bw_deg[2].h2d_mbps = 950.0;
    const auto r_bw = evaluate_hw_health_and_topology(adj_0132, 4, bw_deg);
    assert(r_bw.c2c_ring_ok && r_bw.pcie_degraded_any);
    assert(r_bw.degraded_devs == std::vector<int32_t>({ 2 }));
    assert(r_bw.warning_summary.find("dev2") != std::string::npos);

    // 3. Single-slot PCIe lane downgrade (x1 vs peers x4) flagged even if BW probe disabled.
    mc_hw_probe_info lnk_deg[4];
    for (int d = 0; d < 4; ++d) { lnk_deg[d] = healthy[d]; lnk_deg[d].bw_probe_ok = 0u; }
    lnk_deg[1].pcie_cur_width = 1u;
    const auto r_lnk = evaluate_hw_health_and_topology(adj_0132, 4, lnk_deg);
    assert(r_lnk.pcie_degraded_any && r_lnk.degraded_devs == std::vector<int32_t>({ 1 }));

    // 4. Asymmetric 1-hop adjacency matrix flagged cleanly.
    uint8_t adj_asym[16];
    std::memcpy(adj_asym, adj_0132, sizeof(adj_asym));
    adj_asym[0 * 4 + 1] = 0u;
    const auto r_asym = evaluate_hw_health_and_topology(adj_asym, 4, healthy);
    assert(!r_asym.c2c_adj_symmetric);
    assert(r_asym.warning_summary.find("asymmetric") != std::string::npos);
    std::printf("[PASS] test_hw_health_and_topology_probe\n");
}

int main() {
    test_ccl_inplace_d2d_staging_call_order();
    test_ccl_inplace_auto_fallback_to_shm_on_0x80305b04();
    test_neulink_set_imm_patching_36_sites();
    test_neulink_set_imm_patching_56_sites_dual_buffer();
    test_1hop_c2c_ring_discovery();
    test_shmem_mutual_exclusion_and_host_sim_lifecycle();
    test_dev_pa_and_u64_addr_u32_descriptor();
    test_hw_health_and_topology_probe();
    std::printf("test-axcl-runtime: ALL PASS\n");
    return 0;
}

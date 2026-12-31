// Host unit tests for Mega-NVFP4 kernel runtime contracts:
//   - NeuLink AXSHMEM: 18 HW signals, 9 symmetric buffer aliases, SET_IMM + SIG_IMM blob patching
//   - Multibatch Mega-Verify: adaptive draft-K table, rank-major bijection, V4/V8 B<=16 manifest
//   - Unified Mega-Prefill: 2D replicated weights flag, patch_sites, T=2048/T=4096 merge
#include "../core/axcl_runtime.h"
#include "../models/deepseek_v4_1_flash/dsv41_mega_verify.h"
#include "../models/deepseek_v4_1_flash/dsv41_plan.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

using namespace axera;

#define CHECK(cond)                                                                                       \
    do {                                                                                                  \
        if (!(cond)) {                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond);            \
            std::abort();                                                                                 \
        }                                                                                                 \
    } while (0)

namespace {

static const char * kAll18SigNames[kNeulinkNumSignals] = {
    "even_s1_b", "even_s1_a", "even_s2_b", "even_s2_a",
    "odd_s1_b", "odd_s1_a", "odd_s2_b", "odd_s2_a",
    "v2_cw_0", "v2_ccw_0", "v2_cw_1", "v2_ccw_1", "v2_cw_2", "v2_ccw_2",
    "pf_ag1_r1_cw", "pf_ag1_r1_ccw", "pf_ag1_r2_cw", "pf_ag1_r2_ccw",
};

uint32_t rd_u32_le(const std::vector<uint8_t> & buf, size_t off) {
    uint32_t v = 0;
    std::memcpy(&v, buf.data() + off, sizeof(v));
    return v;
}

uint16_t rd_u16_le(const std::vector<uint8_t> & buf, size_t off) {
    uint16_t v = 0;
    std::memcpy(&v, buf.data() + off, sizeof(v));
    return v;
}

void fill_synthetic_addrs(int rank, neulink_patch_addrs & attn_addrs, neulink_patch_addrs & moe_addrs) {
    attn_addrs = {};
    moe_addrs  = {};
    for (int pe = 0; pe < 4; ++pe) {
        const uint64_t pe_base = 0x100000000ULL + static_cast<uint64_t>(pe) * 0x10000000ULL;
        attn_addrs.buf_pa_div32[pe]           = pe_base + 0x001000ULL;
        moe_addrs.buf_pa_div32[pe]            = pe_base + 0x002000ULL;
        attn_addrs.mega_attn_pkt_pa_div32[pe] = pe_base + 0x010000ULL;
        attn_addrs.mega_moe_pkt_pa_div32[pe]  = pe_base + 0x020000ULL;
        attn_addrs.mega_sync_buf_pa_div32[pe] = pe_base + 0x030000ULL;
        moe_addrs.mega_attn_pkt_pa_div32[pe]  = attn_addrs.mega_attn_pkt_pa_div32[pe];
        moe_addrs.mega_moe_pkt_pa_div32[pe]   = attn_addrs.mega_moe_pkt_pa_div32[pe];
        moe_addrs.mega_sync_buf_pa_div32[pe]  = attn_addrs.mega_sync_buf_pa_div32[pe];
        for (int s = 0; s < kNeulinkNumSignals; ++s) {
            const uint64_t sv = (pe == rank)
                ? static_cast<uint64_t>(s)
                : (pe_base + 0x080000ULL + static_cast<uint64_t>(s) * 0x10ULL);
            attn_addrs.sig_val[s][pe] = sv;
            moe_addrs.sig_val[s][pe]  = sv;
        }
    }
}

std::string build_all_resources_patch_table(std::vector<uint32_t> &     expected_words,
                                            int                         rank,
                                            const neulink_patch_addrs & attn_addrs,
                                            const neulink_patch_addrs & moe_addrs) {
    const int peers[3] = { rank, (rank + 3) % 4, (rank + 1) % 4 };
    struct res_spec { const char * name; int kind; };
    const res_spec bufs[] = {
        { "attn_u8",      0 }, { "attn_bf16",    0 }, { "attn_fp32",   0 }, { "attn_i32",    0 },
        { "moe_x",        1 }, { "moe_i32",      1 }, { "sync_buf",    2 },
        { "attn_partial", 3 }, { "moe_partial",  4 },
    };

    std::ostringstream oss;
    expected_words.clear();
    size_t off = 8u;
    auto emit_pair = [&](const char * res, int peer, uint64_t val64) {
        oss << off        << " 0x0 # " << res << " peer=" << peer << " gpr=1 hi=0\n";
        oss << (off + 8u) << " 0x0 # " << res << " peer=" << peer << " gpr=2 hi=1\n";
        expected_words.push_back(static_cast<uint32_t>(val64 & 0xFFFFFFFFULL));
        expected_words.push_back(static_cast<uint32_t>(val64 >> 32));
        off += 16u;
    };

    for (int i = 0; i < 9; ++i) {
        const int      peer = peers[i % 3];
        const uint64_t v    = (bufs[i].kind == 0) ? attn_addrs.mega_attn_pkt_pa_div32[peer]
                            : (bufs[i].kind == 1) ? attn_addrs.mega_moe_pkt_pa_div32[peer]
                            : (bufs[i].kind == 2) ? attn_addrs.mega_sync_buf_pa_div32[peer]
                            : (bufs[i].kind == 3) ? attn_addrs.buf_pa_div32[peer]
                                                  : moe_addrs.buf_pa_div32[peer];
        emit_pair(bufs[i].name, peer, v);
    }
    for (int s = 0; s < kNeulinkNumSignals; ++s) {
        const int peer = peers[s % 3];
        emit_pair(kAll18SigNames[s], peer, attn_addrs.sig_val[s][peer]);
    }
    return oss.str();
}

void test_all_18_signals_and_9_buffer_aliases() {
    CHECK(kNeulinkNumSignals == 18);
    neulink_patch_addrs attn_addrs{};
    neulink_patch_addrs moe_addrs{};
    fill_synthetic_addrs(/*rank=*/2, attn_addrs, moe_addrs);

    std::vector<uint32_t> expected_words;
    const std::string table = build_all_resources_patch_table(expected_words, /*rank=*/2, attn_addrs, moe_addrs);
    const size_t total_sites = expected_words.size();
    CHECK(total_sites == (9u + 18u) * 2u);

    std::vector<uint8_t> blob(16u + total_sites * 8u + 16u, 0xA5u);
    CHECK(patch_neulink_axmodel_blob(blob, table, /*rank=*/2, attn_addrs,
                                     static_cast<int>(total_sites), &moe_addrs, 0u));

    for (size_t i = 0; i < total_sites; ++i) {
        const size_t off = 8u + i * 8u;
        CHECK(rd_u32_le(blob, off) == expected_words[i]);
        for (size_t b = 0; b < 4u; ++b) {
            CHECK(blob[off - 4u + b] == 0xA5u);
            CHECK(blob[off + 4u + b] == 0xA5u);
        }
    }
    std::printf("[PASS] test_all_18_signals_and_9_buffer_aliases (%zu SET_IMM sites)\n", total_sites);
}

void test_mixed_set_imm_and_sig_imm_layer_instantiation() {
    neulink_patch_addrs attn_addrs{};
    neulink_patch_addrs moe_addrs{};
    fill_synthetic_addrs(/*rank=*/1, attn_addrs, moe_addrs);

    // 4-instruction blob: [0] SET_IMM lo, [1] SET_IMM hi, [2] SYNC WAIT, [3] SYNC UPDATE
    std::vector<uint8_t> tmpl(64u, 0x5Au);
    for (size_t i = 0; i < 6u; ++i) {
        tmpl[16u + i] = static_cast<uint8_t>(0x10u + i);
        tmpl[24u + i] = static_cast<uint8_t>(0x20u + i);
    }

    const std::string table =
        "# mixed Mega-Kernel patch table\n"
        "4 0x0 # attn_u8 peer=2 gpr=1 hi=0\n"
        "12 0x0 # attn_u8 peer=2 gpr=2 hi=1\n"
        "SIG_IMM 22 0 # wait step 0\n"
        "SIG_IMM 30 3 # update step 3\n";

    for (int layer = 0; layer < 40; ++layer) {
        std::vector<uint8_t> inst     = tmpl;
        const uint16_t       sig_base = static_cast<uint16_t>(1 + 4 * layer);
        CHECK(patch_neulink_axmodel_blob(inst, table, /*rank=*/1, attn_addrs, 4, &moe_addrs, sig_base));

        const uint64_t next_pa5 = attn_addrs.mega_attn_pkt_pa_div32[2];
        CHECK(rd_u32_le(inst, 4u)  == static_cast<uint32_t>(next_pa5 & 0xFFFFFFFFULL));
        CHECK(rd_u32_le(inst, 12u) == static_cast<uint32_t>(next_pa5 >> 32));
        CHECK(rd_u16_le(inst, 22u) == static_cast<uint16_t>(sig_base + 0u));
        CHECK(rd_u16_le(inst, 30u) == static_cast<uint16_t>(sig_base + 3u));
        for (size_t i = 0; i < 6u; ++i) {
            CHECK(inst[16u + i] == static_cast<uint8_t>(0x10u + i));
            CHECK(inst[24u + i] == static_cast<uint8_t>(0x20u + i));
        }
        for (size_t i = 32u; i < 64u; ++i) CHECK(inst[i] == 0x5Au);
    }
    std::printf("[PASS] test_mixed_set_imm_and_sig_imm_layer_instantiation (40 layers, sig_base 1..157)\n");
}

void test_patch_error_rejection() {
    neulink_patch_addrs attn_addrs{};
    neulink_patch_addrs moe_addrs{};
    fill_synthetic_addrs(/*rank=*/0, attn_addrs, moe_addrs);
    std::vector<uint8_t> blob(32u, 0xCCu);

    CHECK(!patch_neulink_axmodel_blob(blob, "4 0x0 # bogus_res peer=0 gpr=1 hi=0\n", 0, attn_addrs, 1, &moe_addrs, 1u));
    CHECK(!patch_neulink_axmodel_blob(blob, "30 0x0 # attn_u8 peer=0 gpr=1 hi=0\n", 0, attn_addrs, 1, &moe_addrs, 1u));
    CHECK(!patch_neulink_axmodel_blob(blob, "SIG_IMM 31 0\n", 0, attn_addrs, 1, &moe_addrs, 1u));
    CHECK(!patch_neulink_axmodel_blob(blob, "SIG_IMM 8 0\n", 0, attn_addrs, 2, &moe_addrs, 1u));
    CHECK(!patch_neulink_axmodel_blob(blob, "SIG_IMM 8 100\n", 0, attn_addrs, 1, &moe_addrs, 65500u));

    neulink_patch_addrs zero_addrs{};
    CHECK(!patch_neulink_axmodel_blob(blob, "4 0x0 # sync_buf peer=0 gpr=1 hi=0\n", 0, zero_addrs, 1, &zero_addrs, 1u));
    std::printf("[PASS] test_patch_error_rejection (6 negative cases rejected cleanly)\n");
}

void test_mb_mega_adaptive_draft_k_and_rank_major_bijection() {
    // Legacy N=1..8 draft-K table preserved when mb_mega_active=false.
    CHECK(dsv41_adaptive_draft_k(1, 5, false) == 5);
    CHECK(dsv41_adaptive_draft_k(2, 5, false) == 5);
    CHECK(dsv41_adaptive_draft_k(4, 5, false) == 3);
    CHECK(dsv41_adaptive_draft_k(5, 5, false) == 0);
    CHECK(dsv41_adaptive_draft_k(8, 5, false) == 0);

    // MB-Mega adaptive draft-K table: {max_cap, 3, 3, 3} unlocks N=5..8 with req_rows=4.
    CHECK(dsv41_adaptive_draft_k(1, 5, true) == 5);
    CHECK(dsv41_adaptive_draft_k(2, 5, true) == 3);
    CHECK(dsv41_adaptive_draft_k(4, 5, true) == 3);
    CHECK(dsv41_adaptive_draft_k(5, 5, true) == 3);
    CHECK(dsv41_adaptive_draft_k(8, 5, true) == 3);
    CHECK(dsv41_adaptive_draft_k(9, 5, true) == 0);

    // Rank-major bijection: (b, s) <-> (s * B + b) for B in {2, 4, 8}.
    for (int B : { 2, 4, 8 }) {
        std::vector<int> seen(static_cast<size_t>(4 * B), 0);
        for (int b = 0; b < B; ++b) {
            for (int s = 0; s < 4; ++s) {
                const int rr = s * B + b;
                const int rq = b * 4 + s;
                CHECK(rr >= 0 && rr < 4 * B);
                CHECK(rq == b * 4 + s);
                seen[static_cast<size_t>(rr)]++;
            }
        }
        for (int c : seen) CHECK(c == 1);
    }
    std::printf("[PASS] test_mb_mega_adaptive_draft_k_and_rank_major_bijection\n");
}

void test_mega_verify_and_prefill_manifest_parsing_and_merge() {
    const std::string base_json = R"({
      "world": 4,
      "entries": {
        "k=sb_swa2_r0|T=4": {
          "filename": "sb_swa_t4_r0.axmodel",
          "neulink_fused": true,
          "patch_table": "sb_swa_t4_r0.patch_table.txt",
          "patch_sites": 36
        }
      }
    })";
    const std::string mega_json = R"({
      "world": 4,
      "rep_weights_2d": true,
      "entries": {
        "k=swa_moe_mega_verify_r0|B=4|T=16": {
          "filename": "verify/swa_b4_r0.axmodel",
          "neulink_fused": true,
          "patch_table": "verify/swa_b4_r0.patch_table.txt",
          "patch_sites": 84
        },
        "k=swa_attn_mega_prefill_r0|T=1024": {
          "filename": "prefill/swa_1024_r0.axmodel",
          "neulink_fused": true,
          "patch_table": "prefill/swa_1024_r0.patch_table.txt",
          "patch_sites": 62
        },
        "k=csa_publish_kv_only_mega_prefill_r0|T=1024": {
          "filename": "prefill/publish_kv_1024_r0.axmodel",
          "neulink_fused": true,
          "patch_table": "prefill/publish_kv_1024_r0.patch_table.txt",
          "patch_sites": 48
        },
        "k=moe_mega_prefill_r0|T=2048": {
          "filename": "prefill/moe_2048_r0.axmodel",
          "neulink_fused": true,
          "patch_table": "prefill/moe_2048_r0.patch_table.txt",
          "patch_sites": 44
        },
        "k=moe_mega_prefill_v2_r0|T=4096": {
          "filename": "prefill/moe_v2_t4096_r0.axmodel",
          "neulink_fused": true,
          "patch_table": "prefill/moe_v2_t4096_r0.axmodel.patch_table.txt",
          "patch_sites": 80
        },
        "k=moe_mega_prefill_v2_r0|T=8192": {
          "filename": "prefill/moe_v2_t8192_r0.axmodel",
          "neulink_fused": true,
          "patch_table": "prefill/moe_v2_t8192_r0.axmodel.patch_table.txt",
          "patch_sites": 84
        },
        "k=moe_mega_prefill_v2_r0|T=16384": {
          "filename": "prefill/moe_v2_t16384_r0.axmodel",
          "neulink_fused": true,
          "patch_table": "prefill/moe_v2_t16384_r0.axmodel.patch_table.txt",
          "patch_sites": 84
        }
      }
    })";

    dsv41_aot_manifest base_m;
    CHECK(dsv41_parse_aot_manifest_json(base_json, 4, base_m));
    CHECK(base_m.rank_roles[0].at("sb_swa2_t4") == "sb_swa_t4_r0.axmodel");
    CHECK(base_m.rank_neulink_meta[0].at("sb_swa2_t4").patch_sites == 36);

    const std::string tmp_dir = "/tmp/test_dsv41_mega_manifest_unit_dir";
    ::mkdir(tmp_dir.c_str(), 0755);
    const std::string tmp_path = tmp_dir + "/manifest.json";
    {
        std::ofstream ofs(tmp_path);
        CHECK(ofs.good());
        ofs << mega_json;
    }
    CHECK(dsv41_merge_mega_manifest_file(tmp_dir, 4, base_m));
    std::remove(tmp_path.c_str());
    ::rmdir(tmp_dir.c_str());

    // Base N=1 role preserved untouched; Mega-Verify & Mega-Prefill merged cleanly.
    CHECK(base_m.rank_roles[0].at("sb_swa2_t4") == "sb_swa_t4_r0.axmodel");
    CHECK(base_m.has_mega_verify);
    CHECK(base_m.has_mega_prefill);
    CHECK(base_m.mega_rep_weights_2d);
    CHECK(base_m.mega_rank_roles[0].at("mega_verify_swa_b4") == "verify/swa_b4_r0.axmodel");
    CHECK(base_m.mega_rank_neulink_meta[0].at("mega_verify_swa_b4").patch_sites == 84);
    CHECK(base_m.mega_rank_roles[0].at("mega_prefill_attn_swa") == "prefill/swa_1024_r0.axmodel");
    CHECK(base_m.mega_rank_neulink_meta[0].at("mega_prefill_attn_swa").patch_sites == 62);
    CHECK(base_m.mega_rank_roles[0].at("mega_prefill_attn_publish_kv") == "prefill/publish_kv_1024_r0.axmodel");
    CHECK(base_m.mega_rank_neulink_meta[0].at("mega_prefill_attn_publish_kv").patch_sites == 48);
    CHECK(base_m.mega_rank_roles[0].at("mega_prefill_moe") == "prefill/moe_2048_r0.axmodel");
    CHECK(base_m.mega_rank_neulink_meta[0].at("mega_prefill_moe").patch_sites == 44);
    CHECK(base_m.mega_rank_roles[0].at("mega_prefill_moe_4096") == "prefill/moe_v2_t4096_r0.axmodel");
    CHECK(base_m.mega_rank_neulink_meta[0].at("mega_prefill_moe_4096").patch_sites == 80);
    CHECK(base_m.mega_rank_roles[0].at("mega_prefill_moe_8192") == "prefill/moe_v2_t8192_r0.axmodel");
    CHECK(base_m.mega_rank_neulink_meta[0].at("mega_prefill_moe_8192").patch_sites == 84);
    CHECK(base_m.mega_rank_roles[0].at("mega_prefill_moe_16384") == "prefill/moe_v2_t16384_r0.axmodel");
    CHECK(base_m.mega_rank_neulink_meta[0].at("mega_prefill_moe_16384").patch_sites == 84);
    std::printf("[PASS] test_mega_verify_and_prefill_manifest_parsing_and_merge\n");
}

}  // namespace

static void test_ready_step_group_packing_issue2() {
    // Case 1: N=3 concurrent 3x22 prefill tails [6,6,6] with max_sb=16, max_mega=8 -> must NOT exceed 16!
    {
        const std::vector<dsv41_ready_step_desc> steps = {
            { 6, 16, false }, { 6, 16, false }, { 6, 16, false },
        };
        const auto grps = dsv41_pack_ready_step_groups(steps, /*max_sb_rows=*/16, /*max_mega_seqs=*/8, 8);
        CHECK(grps.size() == 2u);
        CHECK(!grps[0].use_mega && grps[0].span_rows == 12 && grps[0].indices.size() == 2u);
        CHECK(!grps[1].use_mega && grps[1].span_rows == 6  && grps[1].indices.size() == 1u);
    }
    // Case 2: N=6 concurrent Mega-Verify [4x6 = 24 rows] with max_sb=16, max_mega=8 -> single B=8 Mega group!
    {
        const std::vector<dsv41_ready_step_desc> steps(6u, { 4, 20, true });
        const auto grps = dsv41_pack_ready_step_groups(steps, /*max_sb_rows=*/16, /*max_mega_seqs=*/8, 8);
        CHECK(grps.size() == 1u);
        CHECK(grps[0].use_mega && grps[0].span_rows == 24 && grps[0].indices.size() == 6u);
    }
    // Case 3: Mixed continuous batching [prefill tail 6, mega 4, mega 4] -> Mega(2) + SB(1).
    {
        const std::vector<dsv41_ready_step_desc> steps = {
            { 6, 16, false }, { 4, 25, true }, { 4, 30, true },
        };
        const auto grps = dsv41_pack_ready_step_groups(steps, /*max_sb_rows=*/16, /*max_mega_seqs=*/8, 8);
        CHECK(grps.size() == 2u);
        CHECK(grps[0].use_mega && grps[0].indices == (std::vector<int>{ 1, 2 }));
        CHECK(!grps[1].use_mega && grps[1].indices == (std::vector<int>{ 0 }) && grps[1].span_rows == 6);
    }
    // Case 4: Single mega + prefill tail [4, 6] -> folded into 1 SB group (10 <= 16).
    {
        const std::vector<dsv41_ready_step_desc> steps = {
            { 4, 25, true }, { 6, 16, false },
        };
        const auto grps = dsv41_pack_ready_step_groups(steps, /*max_sb_rows=*/16, /*max_mega_seqs=*/8, 8);
        CHECK(grps.size() == 1u);
        CHECK(!grps[0].use_mega && grps[0].span_rows == 10 && grps[0].indices == (std::vector<int>{ 0, 1 }));
    }
    // Case 5: 5 mega seqs with max_mega_seqs=4 -> Mega(4) + leftover 1 in SB(1).
    {
        const std::vector<dsv41_ready_step_desc> steps(5u, { 4, 20, true });
        const auto grps = dsv41_pack_ready_step_groups(steps, /*max_sb_rows=*/16, /*max_mega_seqs=*/4, 8);
        CHECK(grps.size() == 2u);
        CHECK(grps[0].use_mega && grps[0].indices.size() == 4u && grps[0].span_rows == 16);
        CHECK(!grps[1].use_mega && grps[1].indices.size() == 1u && grps[1].span_rows == 4);
    }
    // 5. B=16 Mega-Verify must pack into 1 single group of 16 even when 12-SB sb_slot_cap=8!
    {
        std::vector<dsv41_ready_step_desc> s16_mega(16, { 8, 24, true });
        const auto gm = dsv41_pack_ready_step_groups(s16_mega, /*max_sb_rows=*/64, /*max_mega_seqs=*/16, /*max_sb_slots=*/8);
        CHECK(gm.size() == 1u);
        CHECK(gm[0].use_mega && gm[0].indices.size() == 16u && gm[0].span_rows == 128);

        std::vector<dsv41_ready_step_desc> s16_sb(16, { 4, 0, false });
        const auto gs = dsv41_pack_ready_step_groups(s16_sb, /*max_sb_rows=*/64, /*max_mega_seqs=*/16, /*max_sb_slots=*/8);
        CHECK(gs.size() == 2u);
        CHECK(!gs[0].use_mega && gs[0].indices.size() == 8u && gs[0].span_rows == 32);
        CHECK(!gs[1].use_mega && gs[1].indices.size() == 8u && gs[1].span_rows == 32);
    }
    std::printf("[PASS] test_ready_step_group_packing_issue2\n");
}

static void test_macro_partial_tail_and_pipe_chunks() {
    // 1. Gate B task 0 (6020 tok, start_pos=0, Full-40L CED=0, Mega-Prefill + DSpark):
    //    consumed=4096 -> partial_n=1916 (leaves exact 8 tokens for 1x T=8 DSpark seed + logits, pipe_ci=2).
    {
        const auto p = dsv41_plan_macro_partial_tail(
            /*start_pos=*/0, /*n_tok=*/6020, /*consumed=*/4096, /*reserve_tail=*/1,
            /*need_logits=*/true, /*use_ced_macro=*/false, /*can_dec_tail=*/false,
            /*mega_full40_ready=*/true, /*dspark_ready=*/true,
            /*pos_lim_ced=*/262144, /*pos_lim_full=*/131072);
        CHECK(p.partial_n == 1916 && !p.ced_enc_only && !p.is_dec_tail);
        CHECK(6020 - 4096 - p.partial_n == 8);
    }
    // 2. Gate B task 11 (f_keep=0.536 -> pos_start=3226, n_tok=20610, Full-40L CED=0):
    //    while consumes 10*2048=20480, partial_n=122 (even, leaves 8 tokens, pipe_ci=10).
    {
        const auto p = dsv41_plan_macro_partial_tail(
            /*start_pos=*/3226, /*n_tok=*/20610, /*consumed=*/20480, /*reserve_tail=*/1,
            /*need_logits=*/true, /*use_ced_macro=*/false, /*can_dec_tail=*/false,
            /*mega_full40_ready=*/true, /*dspark_ready=*/true,
            /*pos_lim_ced=*/262144, /*pos_lim_full=*/131072);
        CHECK(p.partial_n == 122 && !p.ced_enc_only && !p.is_dec_tail);
        CHECK(20610 - 20480 - p.partial_n == 8);
    }
    // 3. Exact 2048-tok batch with need_logits=true (consumed=0, use_pipe=true -> pipe_ci=0):
    {
        const auto p = dsv41_plan_macro_partial_tail(
            /*start_pos=*/0, /*n_tok=*/2048, /*consumed=*/0, /*reserve_tail=*/1,
            /*need_logits=*/true, /*use_ced_macro=*/false, /*can_dec_tail=*/false,
            /*mega_full40_ready=*/true, /*dspark_ready=*/true,
            /*pos_lim_ced=*/262144, /*pos_lim_full=*/131072);
        CHECK(p.partial_n == 2040 && !p.ced_enc_only && !p.is_dec_tail);
    }
    // 4. Crossing 128K slot_cap_r1 boundary in Full-40L CED=0 -> stops cleanly at 131072 for 12-SB fallback.
    {
        const auto p = dsv41_plan_macro_partial_tail(
            /*start_pos=*/130048, /*n_tok=*/4096, /*consumed=*/0, /*reserve_tail=*/1,
            /*need_logits=*/true, /*use_ced_macro=*/false, /*can_dec_tail=*/false,
            /*mega_full40_ready=*/true, /*dspark_ready=*/true,
            /*pos_lim_ced=*/262144, /*pos_lim_full=*/131072);
        CHECK(p.partial_n == 1024 && 130048 + p.partial_n == 131072);
    }
    // 5. 40L SP4 (mega_full40_ready=false) aligns to even tokens (no 256-truncation tail dump).
    {
        const auto p = dsv41_plan_macro_partial_tail(
            /*start_pos=*/0, /*n_tok=*/6020, /*consumed=*/4096, /*reserve_tail=*/1,
            /*need_logits=*/true, /*use_ced_macro=*/false, /*can_dec_tail=*/false,
            /*mega_full40_ready=*/false, /*dspark_ready=*/true,
            /*pos_lim_ced=*/262144, /*pos_lim_full=*/262144);
        CHECK(p.partial_n == 1916 && !p.ced_enc_only && !p.is_dec_tail);
        CHECK(6020 - 4096 - p.partial_n == 8);
    }
    // 5b. 40L SP4 sub-256 tails (4K: 189 rem -> 180 SP4 + 9 SB; 16K: 115 rem -> 106 SP4 + 9 SB).
    {
        const auto p4k = dsv41_plan_macro_partial_tail(
            /*start_pos=*/0, /*n_tok=*/4285, /*consumed=*/4096, /*reserve_tail=*/1,
            /*need_logits=*/true, /*use_ced_macro=*/false, /*can_dec_tail=*/false,
            /*mega_full40_ready=*/false, /*dspark_ready=*/true,
            /*pos_lim_ced=*/262144, /*pos_lim_full=*/262144);
        CHECK(p4k.partial_n == 180 && !p4k.ced_enc_only && !p4k.is_dec_tail);
        CHECK(4285 - 4096 - p4k.partial_n == 9);

        const auto p16k = dsv41_plan_macro_partial_tail(
            /*start_pos=*/0, /*n_tok=*/16499, /*consumed=*/16384, /*reserve_tail=*/1,
            /*need_logits=*/true, /*use_ced_macro=*/false, /*can_dec_tail=*/false,
            /*mega_full40_ready=*/false, /*dspark_ready=*/true,
            /*pos_lim_ced=*/262144, /*pos_lim_full=*/262144);
        CHECK(p16k.partial_n == 106 && !p16k.ced_enc_only && !p16k.is_dec_tail);
        CHECK(16499 - 16384 - p16k.partial_n == 9);
    }
    // 6. 20L CED=1 decoder-only tail path unchanged (full rem, is_dec_tail=true, dec_tail_rows=8).
    {
        const auto p = dsv41_plan_macro_partial_tail(
            /*start_pos=*/250000, /*n_tok=*/6020, /*consumed=*/4096, /*reserve_tail=*/0,
            /*need_logits=*/true, /*use_ced_macro=*/true, /*can_dec_tail=*/true,
            /*mega_full40_ready=*/true, /*dspark_ready=*/true,
            /*pos_lim_ced=*/262144, /*pos_lim_full=*/131072);
        CHECK(p.partial_n == 1924 && p.ced_enc_only && p.is_dec_tail && p.dec_tail_rows == 8);
    }
    std::printf("[PASS] test_macro_partial_tail_and_pipe_chunks\n");
}

static void test_v4_v8_rank_major_bijection_and_manifest() {
    // 1. General (B, req_rows) <-> (4, B, m_req) bijection for ALL B in {2,4,8,16} x req_rows in {4,8}.
    for (int req_rows : { 4, 8 }) {
        const int m_req = req_rows / 4;
        for (int B : { 2, 4, 8, 16 }) {
            const int T = B * req_rows;
            const int m = B * m_req;
            std::vector<int> seen(static_cast<size_t>(T), 0);
            for (int b = 0; b < B; ++b) {
                for (int s = 0; s < req_rows; ++s) {
                    const int rr = dsv41_mb_req_to_rank_row(b, s, B, req_rows);
                    CHECK(rr >= 0 && rr < T);
                    seen[static_cast<size_t>(rr)]++;
                    const int rank      = rr / m;
                    const int local_idx = rr % m;
                    CHECK(dsv41_mb_rank_to_req_row(rank, local_idx, req_rows) == b * req_rows + s);
                }
            }
            for (int v : seen) CHECK(v == 1);
        }
    }
    // Concrete V8 (B=2, req_rows=8, m_req=2, m=4): rank r owns [u0_{2r}, u0_{2r+1}, u1_{2r}, u1_{2r+1}].
    CHECK(dsv41_mb_rank_to_req_row(0, 0, 8) == 0);
    CHECK(dsv41_mb_rank_to_req_row(0, 1, 8) == 1);
    CHECK(dsv41_mb_rank_to_req_row(0, 2, 8) == 8);
    CHECK(dsv41_mb_rank_to_req_row(0, 3, 8) == 9);
    CHECK(dsv41_mb_rank_to_req_row(3, 0, 8) == 6);
    CHECK(dsv41_mb_rank_to_req_row(3, 1, 8) == 7);
    CHECK(dsv41_mb_rank_to_req_row(3, 2, 8) == 14);
    CHECK(dsv41_mb_rank_to_req_row(3, 3, 8) == 15);
    CHECK(dsv41_mb_req_to_rank_row(1, 7, 2, 8) == 15);

    // 2. Manifest parsing for canonical V4 & V8 keys across B in {2,4,8,16} + slot_cap extraction.
    const std::string j = R"JSON({
        "entries": {
            "k=csa_full_moe_fused_verify_r0|B=16|T=64": {"filename": "full_b16_r0.axmodel", "neulink_fused": true, "patch_sites": 44, "slot_cap": 65536},
            "k=csa_publish_moe_mega_verify_r0|B=16|T=64": {"filename": "pub_b16_r0.axmodel", "neulink_fused": true, "patch_sites": 44, "slot_cap": 131072},
            "k=csa_full_moe_fused_verify_r0|B=8|T=64": {"filename": "full_b8_v8_r0.axmodel", "neulink_fused": true, "patch_sites": 48, "slot_cap": 65536},
            "k=csa_publish_moe_mega_verify_r0|B=16|T=128": {"filename": "pub_b16_v8_r0.axmodel", "neulink_fused": true, "patch_sites": 52, "slot_cap": 131072},
            "k=swa_moe_mega_verify_l0_r0|B=2|T=16": {"filename": "swa_l0_b2_v8_r0.axmodel", "neulink_fused": true, "patch_sites": 40, "slot_cap": 0}
        }
    })JSON";
    dsv41_aot_manifest man;
    CHECK(dsv41_parse_aot_manifest_json(j, 4, man));
    CHECK(man.mega_rank_roles[0]["mega_verify_full_b16"] == "full_b16_r0.axmodel");
    CHECK(man.mega_rank_neulink_meta[0]["mega_verify_full_b16"].slot_cap == 65536);
    CHECK(man.mega_rank_roles[0]["mega_verify_publish_b16"] == "pub_b16_r0.axmodel");
    CHECK(man.mega_rank_neulink_meta[0]["mega_verify_publish_b16"].slot_cap == 131072);
    CHECK(man.mega_rank_roles[0]["mega_verify_full_b8_v8"] == "full_b8_v8_r0.axmodel");
    CHECK(man.mega_rank_neulink_meta[0]["mega_verify_full_b8_v8"].slot_cap == 65536);
    CHECK(man.mega_rank_roles[0]["mega_verify_publish_b16_v8"] == "pub_b16_v8_r0.axmodel");
    CHECK(man.mega_rank_neulink_meta[0]["mega_verify_publish_b16_v8"].slot_cap == 131072);
    // T=16 / B=2 -> req_rows=8 even without _v8 suffix in stem!
    CHECK(man.mega_rank_roles[0]["mega_verify_swa_l0_b2_v8"] == "swa_l0_b2_v8_r0.axmodel");
    std::printf("[PASS] test_v4_v8_rank_major_bijection_and_manifest\n");
}

static void test_v4_v8_adaptive_draft_k_and_carry_scratch_remap() {
    // 1. Adaptive draft-k across B=1..16 x V4/V8 + GGML_AXERA_DSV41_FIXED_DRAFT_K.
    unsetenv("GGML_AXERA_DSV41_FIXED_DRAFT_K");
    CHECK(dsv41_adaptive_draft_k(1, 7, true, 8, 16) == 7);
    for (int n = 2; n <= 16; ++n) {
        CHECK(dsv41_adaptive_draft_k(n, 7, true, 4, 16) == 3);
        CHECK(dsv41_adaptive_draft_k(n, 7, true, 8, 16) == 7);
        CHECK(dsv41_adaptive_draft_k(n, 3, true, 8, 16) == 3);
    }
    CHECK(dsv41_adaptive_draft_k(17, 7, true, 8, 16) == 0);
    CHECK(dsv41_adaptive_draft_k(9,  7, true, 4, 8)  == 0);

    setenv("GGML_AXERA_DSV41_FIXED_DRAFT_K", "3", 1);
    CHECK(dsv41_adaptive_draft_k(1, 7, true, 8, 16) == 3);
    setenv("GGML_AXERA_DSV41_FIXED_DRAFT_K", "7", 1);
    CHECK(dsv41_adaptive_draft_k(1, 7, true, 8, 16) == 7);
    unsetenv("GGML_AXERA_DSV41_FIXED_DRAFT_K");

    // 2. 12-SB carry_pool_slots=8 scratch remapping when pool_slots=16 (slots 11 & 14).
    const std::vector<dsv41_batched_seq_item> items = {
        { /*slot_id=*/11, /*start_pos=*/21, /*active_rows=*/4, /*dst_row_off=*/0 },
        { /*slot_id=*/14, /*start_pos=*/23, /*active_rows=*/4, /*dst_row_off=*/4 },
    };
    const auto meta = dsv41_build_batched_attn_meta(items, /*bucket_rows=*/8, /*ctx=*/4096,
                                                    /*max_bucket=*/32, /*use_carry_pool=*/true,
                                                    /*pool_slots=*/16, /*carry_pool_slots=*/8);
    const int cap2 = dsv41_kv_pool_capacity(4096, 32, 2);
    const auto & r2 = meta.ratio_meta[2];
    // Item 0 (sl=11, pos=21..24): pairs at k=0(p=21) -> (scratch[0], 8+0) and k=2(p=23) -> (8+1, 8+2).
    CHECK(r2.pair_a_idx[0] == 0 && r2.pair_b_idx[0] == 8  && r2.main_write_dest[0] == 11 * cap2 + 10);
    CHECK(r2.pair_a_idx[1] == 9 && r2.pair_b_idx[1] == 10 && r2.main_write_dest[1] == 11 * cap2 + 11);
    // Item 1 (sl=14, pos=23..26): pairs at k=0(p=23) -> (scratch[1], 8+4) and k=2(p=25) -> (8+5, 8+6).
    CHECK(r2.pair_a_idx[2] == 1  && r2.pair_b_idx[2] == 12 && r2.main_write_dest[2] == 14 * cap2 + 11);
    CHECK(r2.pair_a_idx[3] == 13 && r2.pair_b_idx[3] == 14 && r2.main_write_dest[3] == 14 * cap2 + 12);

    // 3. pool_slots=1 < carry_pool_slots=8 (-np 1 -c 65536) must still offset new rows by compiled 8!
    const std::vector<dsv41_batched_seq_item> it1 = { { 0, 11, 2, 0 } };
    const auto meta1 = dsv41_build_batched_attn_meta(it1, 4, 4096, 32, true, /*pool_slots=*/1, /*carry_pool_slots=*/8);
    CHECK(meta1.ratio_meta[2].pair_a_idx[0] == 0 && meta1.ratio_meta[2].pair_b_idx[0] == 8);

    // 4. V8 pair_indices & RoPE pos for even & odd start positions (req_rows=8 -> 4 pairs into [carry, tok0..tok7]).
    {
        int32_t pairs[8]{}, rpos[4]{};
        // Even start_pos=10 -> pos 10..17 -> pairs (1,2),(3,4),(5,6),(7,8) with rpos 10,12,14,16.
        CHECK(dsv41_mb_fill_user_pair_indices(10, 8, pairs, rpos) == 4);
        CHECK(pairs[0] == 1 && pairs[1] == 2 && pairs[2] == 3 && pairs[3] == 4);
        CHECK(pairs[4] == 5 && pairs[5] == 6 && pairs[6] == 7 && pairs[7] == 8);
        CHECK(rpos[0] == 10 && rpos[1] == 12 && rpos[2] == 14 && rpos[3] == 16);
        // Odd start_pos=11 -> pos 11..18 -> pairs (0,1),(2,3),(4,5),(6,7) with rpos 10,12,14,16.
        CHECK(dsv41_mb_fill_user_pair_indices(11, 8, pairs, rpos) == 4);
        CHECK(pairs[0] == 0 && pairs[1] == 1 && pairs[2] == 2 && pairs[3] == 3);
        CHECK(pairs[4] == 4 && pairs[5] == 5 && pairs[6] == 6 && pairs[7] == 7);
        CHECK(rpos[0] == 10 && rpos[1] == 12 && rpos[2] == 14 && rpos[3] == 16);
    }

    // 5. 2-pass batched MTP drafting (5+2=7 on mtp_3l_super_t20/t40), including mixed batch (7, 3, 7, early-4).
    {
        const int     slots[4] = { 0, 5, 12, 15 };
        const int32_t apos[4]  = { 100, 200, 300, 400 };
        const int     nmax[4]  = { 7, 3, 7, 7 };
        int           p1_lim[4]{};
        CHECK(dsv41_mtp_2pass_plan_p1(4, nmax, p1_lim));
        CHECK(p1_lim[0] == 5 && p1_lim[1] == 3 && p1_lim[2] == 5 && p1_lim[3] == 5);

        int32_t out_drafts[4][8]{};
        int32_t out_got[4] = { 5, 3, 5, 4 };  // seq 3 stopped early -> p1_last = -1 (skipped in Pass 2)
        for (int b = 0; b < 4; ++b) {
            for (int k = 0; k < out_got[b]; ++k) out_drafts[b][k] = 1000 * (b + 1) + k;
        }
        const int32_t p1_last[4] = { out_drafts[0][4], out_drafts[1][2], out_drafts[2][4], -1 };
        const auto    pl         = dsv41_mtp_2pass_plan_p2(4, slots, apos, nmax, p1_lim, p1_last);
        CHECK(pl.p2_cnt == 2);
        CHECK(pl.p2_orig[0] == 0 && pl.p2_slots[0] == 0  && pl.p2_anch[0] == 1004 && pl.p2_pos[0] == 105 && pl.p2_lim[0] == 2);
        CHECK(pl.p2_orig[1] == 2 && pl.p2_slots[1] == 12 && pl.p2_anch[1] == 3004 && pl.p2_pos[1] == 305 && pl.p2_lim[1] == 2);

        int32_t p2_drafts[2][8]{};
        p2_drafts[0][0] = 1005; p2_drafts[0][1] = 1006;
        p2_drafts[1][0] = 3005; p2_drafts[1][1] = 3006;
        const int32_t p2_got[2] = { 2, 2 };
        dsv41_mtp_2pass_merge<8>(pl, p2_drafts, p2_got, out_drafts, out_got);
        CHECK(out_got[0] == 7 && out_drafts[0][5] == 1005 && out_drafts[0][6] == 1006);
        CHECK(out_got[1] == 3 && out_drafts[1][2] == 2002);
        CHECK(out_got[2] == 7 && out_drafts[2][5] == 3005 && out_drafts[2][6] == 3006);
        CHECK(out_got[3] == 4);
    }
    std::printf("[PASS] test_v4_v8_adaptive_draft_k_and_carry_scratch_remap\n");
}

static void test_mega_prefill_superchunk_env_and_greedy_scheduler() {
    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");
    CHECK(!dsv41_mega_prefill_t8192_env_enabled());
    setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192", "0", 1);
    CHECK(!dsv41_mega_prefill_t8192_env_enabled());
    setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192", "1", 1);
    CHECK(dsv41_mega_prefill_t8192_env_enabled());
    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");

    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384");
    CHECK(!dsv41_mega_prefill_t16384_env_enabled());
    setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384", "0", 1);
    CHECK(!dsv41_mega_prefill_t16384_env_enabled());
    setenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384", "1", 1);
    CHECK(dsv41_mega_prefill_t16384_env_enabled());
    unsetenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384");

    auto run_greedy = [](int start_pos, int n_tok, int reserve_tail, bool need_logits,
                         bool use_ced, bool can_dec_tail, bool r16k, bool r8k, bool r4k, int pipe_chunk) {
        std::vector<int> waves;
        int consumed = 0;
        const int ced_margin = can_dec_tail ? 1 : DSV41_CED_REPLAY_ROWS;
        const dsv41_mega_wave_caps caps = { r16k, r16k, r8k, r8k, r4k, r4k };
        while ((n_tok - consumed) >= 2048 + reserve_tail && ((start_pos + consumed) & 1) == 0) {
            const int max_pw = pipe_chunk - (consumed % pipe_chunk);
            const auto w = dsv41_select_mega_prefill_wave(
                start_pos + consumed, n_tok - consumed, reserve_tail, need_logits, use_ced,
                can_dec_tail, ced_margin, /*pos_lim_ced=*/262144, /*pos_lim_full=*/131072,
                caps, max_pw);
            if (w.wave_rows <= 0) break;
            if (w.wave_rows == 16384)     CHECK(w.sp4_size_flag == DSV41_SP4_FLAG_MEGA_T16384);
            else if (w.wave_rows == 8192) CHECK(w.sp4_size_flag == DSV41_SP4_FLAG_MEGA_T8192);
            else if (w.wave_rows == 4096) CHECK(w.sp4_size_flag == DSV41_SP4_FLAG_MEGA_T4096);
            else                          CHECK(w.sp4_size_flag == 0);
            waves.push_back(w.wave_rows);
            consumed += w.wave_rows;
        }
        return waves;
    };

    // T=4096 (T8192=0, T16384=0) and T=8192 (T8192=1, T16384=0) regressions.
    CHECK(run_greedy(0, 16384, 0, true,  true,  true,  false, true,  true,  8192) == (std::vector<int>{ 8192, 8192 }));
    CHECK(run_greedy(0, 16384, 0, true,  true,  true,  false, false, true,  4096) == (std::vector<int>{ 4096, 4096, 4096, 4096 }));
    CHECK(run_greedy(0, 12288, 0, true,  true,  true,  false, true,  true,  8192) == (std::vector<int>{ 8192, 4096 }));
    CHECK(run_greedy(0,  6000, 0, true,  true,  true,  false, true,  true,  4096) == (std::vector<int>{ 4096 }));
    CHECK(run_greedy(0, 32768, 0, false, false, false, false, true,  true,  8192) == (std::vector<int>{ 8192, 8192, 8192, 8192 }));

    // T=16384 greedy ladder (16384 -> 8192 -> 4096 -> 2048 -> partial tail).
    CHECK(run_greedy(0, 32768, 0, false, false, false, true,  true,  true, 16384) == (std::vector<int>{ 16384, 16384 }));
    CHECK(run_greedy(0, 24576, 0, true,  true,  true,  true,  true,  true, 16384) == (std::vector<int>{ 16384, 8192 }));
    CHECK(run_greedy(0, 16243, 0, true,  true,  true,  true,  true,  true,  8192) == (std::vector<int>{ 8192, 4096, 2048 }));

    // 127110-token long prompt across all 3 tiers (all leave exact 134-token remainder):
    const std::vector<int> exp_127k_16k = { 16384, 16384, 16384, 16384, 16384, 16384, 16384, 8192, 4096 };
    std::vector<int> exp_127k_8k(15, 8192); exp_127k_8k.push_back(4096);
    std::vector<int> exp_127k_4k(31, 4096);
    CHECK(run_greedy(0, 127110, 0, true, true, true, true,  true,  true, 16384) == exp_127k_16k);
    CHECK(run_greedy(0, 127110, 0, true, true, true, false, true,  true,  8192) == exp_127k_8k);
    CHECK(run_greedy(0, 127110, 0, true, true, true, false, false, true,  4096) == exp_127k_4k);

    // Near 128K full-40L slot_cap_r1 boundary (start_pos=126976): 16384 & 8192 exceed 131072, cleanly picks 4096.
    CHECK(run_greedy(126976, 16384, 1, true, false, false, true, true, true, 16384) == (std::vector<int>{ 4096 }));
    std::printf("[PASS] test_mega_prefill_superchunk_env_and_greedy_scheduler\n");
}

int main() {
    test_all_18_signals_and_9_buffer_aliases();
    test_mixed_set_imm_and_sig_imm_layer_instantiation();
    test_patch_error_rejection();
    test_mb_mega_adaptive_draft_k_and_rank_major_bijection();
    test_mega_verify_and_prefill_manifest_parsing_and_merge();
    test_ready_step_group_packing_issue2();
    test_macro_partial_tail_and_pipe_chunks();
    test_v4_v8_rank_major_bijection_and_manifest();
    test_v4_v8_adaptive_draft_k_and_carry_scratch_remap();
    test_mega_prefill_superchunk_env_and_greedy_scheduler();
    std::printf("ALL NEULINK MEGA PATCH & RUNTIME CONTRACT TESTS PASSED!\n");
    return 0;
}

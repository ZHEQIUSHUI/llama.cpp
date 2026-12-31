#include "axcl_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sstream>
#include <thread>

namespace axera {

namespace {

constexpr int32_t kAxclSucc            = 0;
constexpr int32_t kAxclVnpuDisable     = 0;
constexpr int32_t kAxclMallocHugeFirst = 0;
constexpr int32_t kAxclMemcpyH2D       = 1;
constexpr int32_t kAxclMemcpyD2H       = 2;
constexpr int32_t kAxclMemcpyD2D       = 3;
constexpr size_t   kAlignBytes          = 128;
constexpr uint32_t kAxclTaskBusy        = 0x80060089U;

// ABI-matched mirrors of AX_ENGINE_IO_BUFFER_T / AX_ENGINE_IO_T (SDK-header-free).
// Exact ABI match to AXCL 3.1.0 AX_ENGINE_IO_BUFFER_T (128 bytes on 64-bit) and AX_ENGINE_IO_T (128 bytes on 64-bit).
struct axcl_v2_io_buf {
    uint64_t phy_addr      = 0;
    void *   vir_addr      = nullptr;
    uint64_t n_size        = 0;
    int32_t * p_stride     = nullptr;
    uint8_t  n_stride_size = 0;
    uint64_t reserved[11]  = {};
};

struct axcl_v2_io_t {
    axcl_v2_io_buf * p_inputs      = nullptr;
    uint32_t         n_input_size  = 0;
    axcl_v2_io_buf * p_outputs     = nullptr;
    uint32_t         n_output_size = 0;
    uint32_t         n_batch_size  = 0;
    void *           p_io_setting  = nullptr;
    uint64_t         reserved[11]  = {};
};
#if defined(__LP64__) || defined(_WIN64)
static_assert(sizeof(axcl_v2_io_buf) == 128, "AX_ENGINE_IO_BUFFER_T ABI size mismatch");
static_assert(sizeof(axcl_v2_io_t) == 128, "AX_ENGINE_IO_T ABI size mismatch");
#endif

// ABI-matched mirrors of AXSHMEM structs (axshmem.h, SDK-header-free).
constexpr uint32_t kAxShmemPeerDirectAccess = (1u << 0);
constexpr uint32_t kAxShmemPeerMultiHop     = (1u << 1);

struct ax_shmem_unique_id_abi {
    uint8_t internal[128] = {};
};

struct ax_shmem_init_attr_abi {
    uint32_t               struct_size         = 0;
    uint32_t               flags               = 0;
    uint64_t               symmetric_heap_size = 0;
    uint32_t               symmetric_sig_count = 0;
    int32_t                n_pes               = 0;
    int32_t                my_pe               = 0;
    ax_shmem_unique_id_abi unique_id{};
    uint32_t               reserved[8]         = {};
};

struct ax_shmem_peer_addr_info_abi {
    int32_t  pe              = 0;
    uint32_t chip_id         = 0;
    uint64_t local_window_pa = 0;
    uint64_t remote_pa       = 0;
    uint64_t heap_offset     = 0;
    uint64_t max_access_size = 0;
    uint32_t flags           = 0;
    uint32_t reserved[3]     = {};
};

struct ax_shmem_signal_addr_info_abi {
    int32_t  pe              = 0;
    uint32_t chip_id         = 0;
    uint64_t local_window_pa = 0;
    uint64_t remote_pa       = 0;
    uint32_t heap_slot       = 0;
    uint32_t hw_slot         = 0;
    uint32_t remaining_slots = 0;
    uint32_t flags           = 0;
    uint32_t reserved[4]     = {};
};

static_assert(sizeof(ax_shmem_unique_id_abi) == 128, "axShmemUniqueId ABI mismatch");
static_assert(sizeof(ax_shmem_init_attr_abi) == 192, "axShmemInitAttr ABI mismatch");
static_assert(offsetof(ax_shmem_init_attr_abi, unique_id) == 28, "axShmemInitAttr::uniqueId offset mismatch");
static_assert(offsetof(ax_shmem_init_attr_abi, reserved) == 156, "axShmemInitAttr::reserved offset mismatch");
static_assert(sizeof(ax_shmem_peer_addr_info_abi) == 56, "axShmemPeerAddrInfo ABI mismatch");
static_assert(offsetof(ax_shmem_peer_addr_info_abi, flags) == 40, "axShmemPeerAddrInfo::flags offset mismatch");
static_assert(sizeof(ax_shmem_signal_addr_info_abi) == 56, "axShmemSignalAddrInfo ABI mismatch");
static_assert(offsetof(ax_shmem_signal_addr_info_abi, hw_slot) == 28, "axShmemSignalAddrInfo::hwSlot offset mismatch");
static_assert(offsetof(ax_shmem_signal_addr_info_abi, flags) == 36, "axShmemSignalAddrInfo::flags offset mismatch");

// 18 named NeuLink signals: 0..7 legacy SB, 8..13 Mega Verify/MoE, 14..17 Mega Prefill AG1.
constexpr const char * kNeulinkSigNames[kNeulinkNumSignals] = {
    "even_s1_b",    "even_s1_a",    "even_s2_b",    "even_s2_a",
    "odd_s1_b",     "odd_s1_a",     "odd_s2_b",     "odd_s2_a",
    "v2_cw_0",      "v2_ccw_0",     "v2_cw_1",      "v2_ccw_1",
    "v2_cw_2",      "v2_ccw_2",
    "pf_ag1_r1_cw", "pf_ag1_r1_ccw","pf_ag1_r2_cw", "pf_ag1_r2_ccw",
};

bool resolve_neulink_resource_val(const std::string &         res_name,
                                  int                         peer,
                                  int                         rank,
                                  const neulink_patch_addrs & addrs,
                                  const neulink_patch_addrs * addrs_moe,
                                  uint64_t &                  out_val64) {
    auto check_buf_pa = [&](uint64_t pa_div32) -> bool {
        if (pa_div32 == 0) {
            std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d zero PA for %s peer=%d\n",
                         rank, res_name.c_str(), peer);
            return false;
        }
        out_val64 = pa_div32;
        return true;
    };

    if (res_name == "partial" || res_name == "buffer" ||
        res_name == "partial_attn" || res_name == "attn_partial") {
        return check_buf_pa(addrs.buf_pa_div32[peer]);
    }
    if (res_name == "partial_moe" || res_name == "moe_partial" || res_name == "moe_partial_ddr") {
        const neulink_patch_addrs & m_addrs = addrs_moe ? *addrs_moe : addrs;
        return check_buf_pa(m_addrs.buf_pa_div32[peer]);
    }
    if (res_name == "attn_u8" || res_name == "attn_bf16" ||
        res_name == "attn_fp32" || res_name == "attn_i32") {
        return check_buf_pa(addrs.mega_attn_pkt_pa_div32[peer]);
    }
    if (res_name == "moe_x" || res_name == "moe_i32") {
        return check_buf_pa(addrs.mega_moe_pkt_pa_div32[peer]);
    }
    if (res_name == "sync_buf") {
        return check_buf_pa(addrs.mega_sync_buf_pa_div32[peer]);
    }

    int sig_idx = -1;
    for (int i = 0; i < kNeulinkNumSignals; ++i) {
        if (res_name == kNeulinkSigNames[i]) {
            sig_idx = i;
            break;
        }
    }
    if (sig_idx < 0) {
        std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d unknown patch resource '%s'\n",
                     rank, res_name.c_str());
        return false;
    }
    const uint64_t sig_v = addrs.sig_val[sig_idx][peer];
    if (peer != rank && sig_v == 0) {
        std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d zero signal PA for %s peer=%d\n",
                     rank, res_name.c_str(), peer);
        return false;
    }
    out_val64 = sig_v;
    return true;
}

bool apply_sig_imm_line(std::vector<uint8_t> & blob,
                        const std::string &    line,
                        int                    rank,
                        uint16_t               sig_base) {
    // Strip optional trailing `# comment` before parsing `SIG_IMM <offset_bytes> <delta>`.
    const size_t       hash = line.find('#');
    std::istringstream iss(hash == std::string::npos ? line : line.substr(0, hash));
    std::string        tag;
    size_t             offset_bytes = 0;
    int64_t            delta        = -1;
    if (!(iss >> tag >> offset_bytes >> delta) || tag != "SIG_IMM" || delta < 0 || delta > 0xFFFF) {
        std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d malformed SIG_IMM line: %s\n",
                     rank, line.c_str());
        return false;
    }
    const uint32_t patched_u32 = static_cast<uint32_t>(sig_base) + static_cast<uint32_t>(delta);
    if (patched_u32 > 0xFFFFu) {
        std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d SIG_IMM overflow (sig_base=%u delta=%lld)\n",
                     rank, static_cast<unsigned>(sig_base), static_cast<long long>(delta));
        return false;
    }
    if (offset_bytes + sizeof(uint16_t) > blob.size()) {
        std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d SIG_IMM offset %zu out of bounds (size=%zu)\n",
                     rank, offset_bytes, blob.size());
        return false;
    }
    // Instruction_fields_sync_neulink.value occupies bits 48:63 (LE uint16_t at bytes +6..+7).
    const uint16_t imm16   = static_cast<uint16_t>(patched_u32);
    blob[offset_bytes]     = static_cast<uint8_t>(imm16 & 0xFFu);
    blob[offset_bytes + 1] = static_cast<uint8_t>((imm16 >> 8) & 0xFFu);
    return true;
}

bool apply_set_imm_line(std::vector<uint8_t> &      blob,
                        const std::string &         line,
                        int                         rank,
                        const neulink_patch_addrs & addrs,
                        const neulink_patch_addrs * addrs_moe,
                        bool &                      out_applied) {
    out_applied = false;
    const size_t hash = line.find('#');
    if (hash == std::string::npos) return true;

    size_t offset_bytes = 0;
    {
        std::istringstream iss(line.substr(0, hash));
        if (!(iss >> offset_bytes)) return true;
    }

    std::string res_name;
    int         peer = -1;
    int         hi   = -1;
    {
        std::istringstream iss(line.substr(hash + 1));
        std::string        tok;
        iss >> res_name;
        while (iss >> tok) {
            if (tok.rfind("peer=", 0) == 0) {
                peer = std::atoi(tok.c_str() + 5);
            } else if (tok.rfind("hi=", 0) == 0) {
                hi = std::atoi(tok.c_str() + 3);
            }
        }
    }
    if (res_name.empty() || peer < 0 || peer >= 4 || (hi != 0 && hi != 1)) {
        std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d malformed patch line: %s\n", rank, line.c_str());
        return false;
    }

    uint64_t val64 = 0;
    if (!resolve_neulink_resource_val(res_name, peer, rank, addrs, addrs_moe, val64)) {
        return false;
    }
    if (offset_bytes + sizeof(uint32_t) > blob.size()) {
        std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d patch offset %zu out of bounds (size=%zu)\n",
                     rank, offset_bytes, blob.size());
        return false;
    }
    // Instruction_fields_add_neulink.imm occupies bits 32:63 (LE uint32_t at bytes +4..+7).
    const uint32_t imm = (hi == 0)
        ? static_cast<uint32_t>(val64 & 0xFFFFFFFFULL)
        : static_cast<uint32_t>(val64 >> 32);
    std::memcpy(blob.data() + offset_bytes, &imm, sizeof(uint32_t));
    out_applied = true;
    return true;
}

bool dfs_ham_ring(const uint8_t * adj, int world, int depth, std::vector<uint8_t> & used, std::vector<int32_t> & path) {
    if (depth == world) {
        const int last = path[(size_t) (world - 1)];
        return adj[last * world + 0] != 0 && adj[0 * world + last] != 0;
    }
    const int cur = path[(size_t) (depth - 1)];
    for (int nxt = 1; nxt < world; ++nxt) {
        if (used[(size_t) nxt]) continue;
        if (adj[cur * world + nxt] == 0 || adj[nxt * world + cur] == 0) continue;
        used[(size_t) nxt]  = 1u;
        path[(size_t) depth] = nxt;
        if (dfs_ham_ring(adj, world, depth + 1, used, path)) return true;
        used[(size_t) nxt]  = 0u;
    }
    return false;
}

std::string derive_shm_name(const std::string & key) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "/ggml_axera_ar_%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

}  // namespace

const char * mc_backend_name(mc_backend_kind kind) {
    return kind == mc_backend_kind::AXCL ? "axcl" : "host_sim";
}

bool patch_neulink_axmodel_blob(std::vector<uint8_t> &      blob,
                                const std::string &         patch_table_text,
                                int                         rank,
                                const neulink_patch_addrs & addrs,
                                int                         expected_sites,
                                const neulink_patch_addrs * addrs_moe,
                                uint16_t                    sig_base) {
    if (rank < 0 || rank >= 4 || blob.empty()) {
        return false;
    }
    std::istringstream tf(patch_table_text);
    std::string        line;
    int                patched = 0;
    while (std::getline(tf, line)) {
        const size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        const std::string trimmed = line.substr(first);
        if (trimmed.rfind("SIG_IMM", 0) == 0 &&
            (trimmed.size() == 7 || trimmed[7] == ' ' || trimmed[7] == '\t')) {
            if (!apply_sig_imm_line(blob, trimmed, rank, sig_base)) return false;
            ++patched;
            continue;
        }
        bool applied = false;
        if (!apply_set_imm_line(blob, trimmed, rank, addrs, addrs_moe, applied)) return false;
        if (applied) ++patched;
    }

    if (expected_sites > 0 && patched != expected_sites) {
        std::fprintf(stderr, "[axcl-neulink] ERROR: rank=%d expected %d patch sites, patched %d\n",
                     rank, expected_sites, patched);
        return false;
    }
    return patched > 0;
}

bool discover_1hop_c2c_ring(const uint8_t * adj_matrix, int world, std::vector<int32_t> & out_ring) {
    out_ring.clear();
    if (!adj_matrix || world <= 0) return false;
    if (world == 1) {
        out_ring.push_back(0);
        return true;
    }

    // Prefer identity order {0, 1, ..., world-1} when it already forms a valid 1-hop bidirectional ring.
    bool id_ok = true;
    for (int i = 0; i < world; ++i) {
        const int nxt = (i + 1) % world;
        if (adj_matrix[i * world + nxt] == 0 || adj_matrix[nxt * world + i] == 0) {
            id_ok = false;
            break;
        }
    }
    if (id_ok) {
        out_ring.resize((size_t) world);
        for (int i = 0; i < world; ++i) out_ring[(size_t) i] = i;
        return true;
    }

    std::vector<uint8_t> used((size_t) world, 0u);
    std::vector<int32_t> path((size_t) world, 0);
    used[0] = 1u;
    path[0] = 0;
    if (!dfs_ham_ring(adj_matrix, world, 1, used, path)) {
        return false;
    }
    out_ring = std::move(path);
    return true;
}

mc_hw_health_report evaluate_hw_health_and_topology(const uint8_t *          adj_matrix,
                                                    int                      world,
                                                    const mc_hw_probe_info * dev_info) {
    mc_hw_health_report rep;
    if (!adj_matrix || world <= 0) return rep;
    for (int u = 0; u < world; ++u) {
        for (int v = u + 1; v < world; ++v) {
            if (adj_matrix[u * world + v] != adj_matrix[v * world + u]) rep.c2c_adj_symmetric = false;
        }
    }
    rep.c2c_ring_ok = discover_1hop_c2c_ring(adj_matrix, world, rep.ring_order);
    if (!dev_info) return rep;

    int      bw_cnt        = 0;
    double   bw_sum        = 0.0;
    uint32_t max_cur_speed = 0;
    uint32_t max_cur_width = 0;
    for (int d = 0; d < world; ++d) {
        if (dev_info[d].bw_probe_ok && dev_info[d].h2d_mbps > 0.0) {
            const double bw = dev_info[d].h2d_mbps;
            if (bw_cnt == 0 || bw < rep.h2d_min_mbps) rep.h2d_min_mbps = bw;
            if (bw_cnt == 0 || bw > rep.h2d_max_mbps) rep.h2d_max_mbps = bw;
            bw_sum += bw;
            ++bw_cnt;
        }
        if (dev_info[d].pcie_info_ok) {
            max_cur_speed = std::max(max_cur_speed, dev_info[d].pcie_cur_speed_mts);
            max_cur_width = std::max(max_cur_width, dev_info[d].pcie_cur_width);
        }
    }
    if (bw_cnt > 0) rep.h2d_mean_mbps = bw_sum / static_cast<double>(bw_cnt);

    std::string warn;
    for (int d = 0; d < world; ++d) {
        const auto & info     = dev_info[d];
        bool         bw_bad   = false;
        bool         link_bad = false;
        if (info.bw_probe_ok && bw_cnt >= 2) {
            const double peer_mean = (bw_sum - info.h2d_mbps) / static_cast<double>(bw_cnt - 1);
            bw_bad                 = (peer_mean > 0.0 && info.h2d_mbps < 0.50 * peer_mean);
        }
        if (info.pcie_info_ok) {
            if (max_cur_speed > 0 && info.pcie_cur_speed_mts > 0 && info.pcie_cur_speed_mts < max_cur_speed) link_bad = true;
            if (max_cur_width > 0 && info.pcie_cur_width > 0 && info.pcie_cur_width < max_cur_width) link_bad = true;
        }
        if (!bw_bad && !link_bad) continue;
        rep.pcie_degraded_any = true;
        rep.degraded_devs.push_back(d);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "dev%d(cur=%.1fGT/sx%u,H2D=%.0fMB/s)",
                      d, info.pcie_cur_speed_mts / 1000.0, info.pcie_cur_width, info.h2d_mbps);
        if (!warn.empty()) warn += ", ";
        warn += buf;
    }
    if (!rep.c2c_adj_symmetric) {
        if (!warn.empty()) warn += "; ";
        warn += "asymmetric 1-hop C2C adjacency";
    }
    rep.warning_summary = std::move(warn);
    return rep;
}

struct mc_device_runtime::axcl_api {
    int32_t (*init)(const char *)                                                      = nullptr;
    int32_t (*finalize)(void)                                                          = nullptr;
    int32_t (*get_device_count)(uint32_t *)                                            = nullptr;
    int32_t (*set_device)(int32_t)                                                     = nullptr;
    int32_t (*reset_device)(int32_t)                                                   = nullptr;
    int32_t (*enable_peer_access)(int32_t, uint32_t)                                   = nullptr;
    int32_t (*create_context)(void **, int32_t)                                        = nullptr;
    int32_t (*destroy_context)(void *)                                                 = nullptr;
    int32_t (*set_current_context)(void *)                                             = nullptr;
    int32_t (*create_stream)(void **)                                                  = nullptr;
    int32_t (*destroy_stream)(void *)                                                  = nullptr;
    int32_t (*sync_stream)(void *)                                                     = nullptr;
    int32_t (*create_event)(void **)                                                   = nullptr;
    int32_t (*create_event_with_flags)(void **, uint32_t)                              = nullptr;
    int32_t (*destroy_event)(void *)                                                   = nullptr;
    int32_t (*record_event)(void *, void *)                                            = nullptr;
    int32_t (*stream_wait_event)(void *, void *)                                       = nullptr;
    int32_t (*malloc_host)(void **, size_t)                                            = nullptr;
    int32_t (*free_host)(void *)                                                       = nullptr;
    int32_t (*malloc_dev)(void **, size_t, int32_t)                                    = nullptr;
    int32_t (*free_dev)(void *)                                                        = nullptr;
    int32_t (*mem_get_dev_addr)(const void *, uint64_t, void *)                        = nullptr;
    int32_t (*memcpy_sync)(void *, const void *, size_t, int32_t)                      = nullptr;
    int32_t (*memcpy_async)(void *, const void *, size_t, int32_t, void *)             = nullptr;
    int32_t (*engine_init)(int32_t)                                                    = nullptr;
    int32_t (*engine_finalize)(void)                                                   = nullptr;
    int32_t (*engine_load_file)(const char *, uint64_t *)                              = nullptr;
    int32_t (*engine_load_host_mem)(const void *, uint64_t, uint64_t *)                = nullptr;
    int32_t (*engine_unload)(uint64_t)                                                 = nullptr;
    int32_t (*engine_create_ctx)(uint64_t, uint64_t *)                                 = nullptr;
    int32_t (*engine_get_io_info)(uint64_t, void **)                                   = nullptr;
    int32_t (*engine_destroy_io_info)(void *)                                          = nullptr;
    uint32_t (*engine_num_inputs)(void *)                                              = nullptr;
    uint32_t (*engine_num_outputs)(void *)                                             = nullptr;
    const char * (*engine_input_name)(void *, uint32_t)                                = nullptr;
    const char * (*engine_output_name)(void *, uint32_t)                               = nullptr;
    uint64_t (*engine_input_size)(void *, uint32_t, uint32_t)                          = nullptr;
    uint64_t (*engine_output_size)(void *, uint32_t, uint32_t)                         = nullptr;
    int32_t (*engine_create_io)(void *, void **)                                       = nullptr;
    int32_t (*engine_destroy_io)(void *)                                               = nullptr;
    int32_t (*engine_set_in)(void *, uint32_t, const void *, uint64_t)                 = nullptr;
    int32_t (*engine_set_out)(void *, uint32_t, const void *, uint64_t)                = nullptr;
    int32_t (*engine_exec)(uint64_t, uint64_t, uint32_t, void *)                       = nullptr;
    int32_t (*engine_exec_async)(uint64_t, uint64_t, uint32_t, void *, void *)         = nullptr;
    int32_t (*engine_exec_async_v2)(uint64_t, uint64_t, uint32_t, const void *, void *) = nullptr;

    // Optional libaxccl.so dynamic C2C entry points (resolved lazily in init_ccl_mp).
    void * ccl_so = nullptr;
    bool   ccl_inited = false;
    int (*ccl_init)() = nullptr;
    int (*ccl_finalize)() = nullptr;
    int (*ccl_get_root_info)(void *) = nullptr;
    int (*ccl_comm_init_root)(void **, int, const void *, int, int) = nullptr;
    int (*ccl_comm_register)(void *, void *, size_t, void **) = nullptr;
    int (*ccl_comm_deregister)(void *, void *) = nullptr;
    int (*ccl_allreduce)(const void *, void *, size_t, int, int, void *, void *) = nullptr;
    int (*ccl_allgather)(const void *, void *, size_t, int, void *, void *) = nullptr;
    int (*ccl_comm_finalize)(void *) = nullptr;
    int (*ccl_comm_destroy)(void *) = nullptr;

    // Optional libaxshmem.so dynamic NeuLink/AXSHMEM entry points (mutually exclusive with libaxccl.so).
    void * shmem_so     = nullptr;
    bool   shmem_inited = false;
    int32_t (*shmem_get_unique_id)(void *)                                   = nullptr;
    int32_t (*shmem_set_attr_uid)(int32_t, int32_t, const void *, void *)    = nullptr;
    int32_t (*shmem_init_with_attr)(const void *)                            = nullptr;
    int32_t (*shmem_finalize)(void)                                          = nullptr;
    int32_t (*shmem_malloc)(void **, size_t)                                 = nullptr;
    int32_t (*shmem_free)(void *)                                            = nullptr;
    int32_t (*shmem_ptr)(const void *, int32_t, void *)                      = nullptr;
    int32_t (*shmem_signal_alloc)(void **, uint32_t)                         = nullptr;
    int32_t (*shmem_signal_free)(void *)                                     = nullptr;
    int32_t (*shmem_signal_clear_local)(void *, uint32_t, uint32_t)          = nullptr;
    int32_t (*shmem_signal_read_local)(void *, uint32_t, uint32_t, uint16_t *) = nullptr;
    int32_t (*shmem_signal_ptr)(void *, uint32_t, int32_t, void *)           = nullptr;
    int32_t (*shmem_put_on_stream)(void *, const void *, size_t, int32_t, void *) = nullptr;
    int32_t (*shmem_put_signal_on_stream)(void *, const void *, size_t, void *, uint32_t, uint16_t, int32_t, int32_t, void *) = nullptr;
    int32_t (*shmem_signal_update_on_stream)(void *, uint32_t, uint16_t, int32_t, int32_t, void *) = nullptr;
    int32_t (*shmem_signal_wait_on_stream)(void *, uint32_t, int32_t, uint16_t, void *) = nullptr;
};

mc_device_runtime::mc_device_runtime() = default;

mc_device_runtime::~mc_device_runtime() {
    finalize();
}

bool mc_device_runtime::load_axcl_symbols() {
    const char * env_lib  = std::getenv("GGML_AXERA_AXCL_LIB");
    const char * lib_name = (env_lib && env_lib[0]) ? env_lib : "libaxcl_rt.so";
    dl_handle_            = dlopen(lib_name, RTLD_LAZY | RTLD_LOCAL);
    if (!dl_handle_) {
        return false;
    }

    auto sym = [&](auto & fn, const char * name) -> bool {
        fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(dl_handle_, name));
        return fn != nullptr;
    };

    api_ = std::make_unique<axcl_api>();
    const bool ok =
        sym(api_->init,                   "axclInit") &&
        sym(api_->finalize,               "axclFinalize") &&
        sym(api_->get_device_count,       "axclrtGetDeviceCount") &&
        sym(api_->set_device,             "axclrtSetDevice") &&
        sym(api_->reset_device,           "axclrtResetDevice") &&
        sym(api_->create_context,         "axclrtCreateContext") &&
        sym(api_->destroy_context,        "axclrtDestroyContext") &&
        sym(api_->set_current_context,    "axclrtSetCurrentContext") &&
        sym(api_->create_stream,          "axclrtCreateStream") &&
        sym(api_->destroy_stream,         "axclrtDestroyStream") &&
        sym(api_->sync_stream,            "axclrtSynchronizeStream") &&
        sym(api_->malloc_dev,             "axclrtMalloc") &&
        sym(api_->free_dev,               "axclrtFree") &&
        sym(api_->memcpy_sync,            "axclrtMemcpy") &&
        sym(api_->memcpy_async,           "axclrtMemcpyAsync") &&
        sym(api_->engine_init,            "axclrtEngineInit") &&
        sym(api_->engine_finalize,        "axclrtEngineFinalize") &&
        sym(api_->engine_load_file,       "axclrtEngineLoadFromFile") &&
        sym(api_->engine_unload,          "axclrtEngineUnload") &&
        sym(api_->engine_create_ctx,      "axclrtEngineCreateContext") &&
        sym(api_->engine_get_io_info,     "axclrtEngineGetIOInfo") &&
        sym(api_->engine_destroy_io_info, "axclrtEngineDestroyIOInfo") &&
        sym(api_->engine_num_inputs,      "axclrtEngineGetNumInputs") &&
        sym(api_->engine_num_outputs,     "axclrtEngineGetNumOutputs") &&
        sym(api_->engine_input_name,      "axclrtEngineGetInputNameByIndex") &&
        sym(api_->engine_output_name,     "axclrtEngineGetOutputNameByIndex") &&
        sym(api_->engine_input_size,      "axclrtEngineGetInputSizeByIndex") &&
        sym(api_->engine_output_size,     "axclrtEngineGetOutputSizeByIndex") &&
        sym(api_->engine_create_io,       "axclrtEngineCreateIO") &&
        sym(api_->engine_destroy_io,      "axclrtEngineDestroyIO") &&
        sym(api_->engine_set_in,          "axclrtEngineSetInputBufferByIndex") &&
        sym(api_->engine_set_out,         "axclrtEngineSetOutputBufferByIndex") &&
        sym(api_->engine_exec,            "axclrtEngineExecute") &&
        sym(api_->engine_exec_async,      "axclrtEngineExecuteAsync");

    // Optional symbols for events, pinned host memory, and ring P2P.
    (void) sym(api_->create_event,            "axclrtCreateEvent");
    (void) sym(api_->create_event_with_flags, "axclrtCreateEventWithFlags");
    (void) sym(api_->destroy_event,      "axclrtDestroyEvent");
    (void) sym(api_->record_event,       "axclrtRecordEvent");
    (void) sym(api_->stream_wait_event,  "axclrtStreamWaitEvent");
    (void) sym(api_->malloc_host,        "axclrtMallocHost");
    (void) sym(api_->free_host,          "axclrtFreeHost");
    (void) sym(api_->enable_peer_access,   "axclrtDeviceEnablePeerAccess");
    (void) sym(api_->engine_load_host_mem, "axclrtEngineLoadFromHostMem");
    (void) sym(api_->engine_exec_async_v2, "axclrtEngineExecuteAsyncV2");
    (void) sym(api_->mem_get_dev_addr,     "axclrtMemGetDevAddr");

    if (!ok) {
        api_.reset();
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
    return ok;
}

bool mc_device_runtime::init(int world, bool prefer_axcl, const std::vector<int32_t> & device_ids) {
    finalize();
    world_          = world > 0 ? world : 1;
    ar_mode_        = resolve_ar_mode_from_env();
    ccl_inplace_         = true;
    ccl_max_chunk_elems_ = 0u;
    ccl_min_elems_ = 524288u;  // T>=128/256/2048 -> async hardware C2C; T<=64 -> pinned host AR (RBA-verified -57ms vs 1-proc AXCCL)
    std::vector<int32_t> resolved_ids = device_ids;
    sim_ccl_status_ = 0;
    ranks_.clear();
    ranks_.reserve(world_);
    for (int r = 0; r < world_; ++r) {
        auto ctx       = std::make_unique<rank_ctx>();
        ctx->device_id = (r < (int) resolved_ids.size()) ? resolved_ids[r] : r;
        ranks_.push_back(std::move(ctx));
    }

    const char * env_backend = std::getenv("GGML_AXERA_MC_BACKEND");
    const bool   force_sim   = env_backend && std::strcmp(env_backend, "sim") == 0;

    if (prefer_axcl && !force_sim && load_axcl_symbols()) {
        uint32_t dev_count = 0;
        if (api_->init(nullptr) == kAxclSucc &&
            api_->get_device_count(&dev_count) == kAxclSucc &&
            (int) dev_count >= world_) {
            bool ok = true;
            for (int r = 0; r < world_ && ok; ++r) {
                const int32_t dev = ranks_[r]->device_id;
                ok = (api_->set_device(dev) == kAxclSucc) &&
                     (api_->create_context(&ranks_[r]->context, dev) == kAxclSucc) &&
                     (api_->set_current_context(ranks_[r]->context) == kAxclSucc) &&
                     (api_->engine_init(kAxclVnpuDisable) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->stream) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->dma_stream) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->comm_stream) == kAxclSucc);
                if (ok && (api_->create_event_with_flags || api_->create_event)) {
                    // AXCL_EVENT_DISABLE_TIMING = 0x2 (avoids HW timestamp overhead on 40L/80L event fences)
                    constexpr uint32_t kAxclEventDisableTiming = 0x2u;
                    auto mk_ev = [&](void ** ev) {
                        if (api_->create_event_with_flags) {
                            if (api_->create_event_with_flags(ev, kAxclEventDisableTiming) == kAxclSucc) return;
                        }
                        if (api_->create_event) api_->create_event(ev);
                    };
                    mk_ev(&ranks_[r]->dma_done_event);
                    mk_ev(&ranks_[r]->compute_done_event);
                    mk_ev(&ranks_[r]->compute_done_event2);
                    mk_ev(&ranks_[r]->comm_done_event);
                    ranks_[r]->overlap_ring_size = 0;
                    for (int ei = 0; ei < kOverlapEventRing; ++ei) {
                        mk_ev(&ranks_[r]->compute_done_ring[ei]);
                        mk_ev(&ranks_[r]->compute_done_ring2[ei]);
                        mk_ev(&ranks_[r]->comm_done_ring[ei]);
                        if (ranks_[r]->compute_done_ring[ei] && ranks_[r]->compute_done_ring2[ei] && ranks_[r]->comm_done_ring[ei]) {
                            ranks_[r]->overlap_ring_size = ei + 1;
                        } else {
                            for (void ** ev : { &ranks_[r]->comm_done_ring[ei], &ranks_[r]->compute_done_ring2[ei], &ranks_[r]->compute_done_ring[ei] }) {
                                if (*ev && api_->destroy_event) { api_->destroy_event(*ev); *ev = nullptr; }
                            }
                            break;
                        }
                    }
                    mk_ev(&ranks_[r]->neulink_order_event);
                }
            }
            if (ok && world_ > 1 && api_->enable_peer_access) {
                for (int r = 0; r < world_; ++r) {
                    api_->set_current_context(ranks_[r]->context);
                    api_->enable_peer_access(ranks_[(r + 1) % world_]->device_id, 0);
                    if (world_ > 2) {
                        api_->enable_peer_access(ranks_[(r + world_ - 1) % world_]->device_id, 0);
                    }
                }
            }
            if (ok) {
                kind_        = mc_backend_kind::AXCL;
                initialized_ = true;
                return true;
            }
            for (auto & r : ranks_) {
                destroy_rank(*r, /*reset_dev=*/false);
            }
            api_->finalize();
        }
        api_.reset();
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }

    kind_        = mc_backend_kind::HOST_SIM;
    initialized_ = true;
    return true;
}

void mc_device_runtime::destroy_rank(rank_ctx & r, bool reset_dev) {
    // Exact reverse order: Sync -> SHM release -> CommFinalize/Destroy -> Events -> Streams -> Engine -> Context -> Reset.
    r.shm_ar.release();
    r.shm_host_in.clear();
    r.shm_host_out.clear();
    r.ccl_use_shm = false;

    if (r.context && api_) {
        api_->set_current_context(r.context);
        for (void * st : { r.stream, r.dma_stream, r.comm_stream }) {
            if (st && api_->sync_stream) {
                api_->sync_stream(st);
            }
        }
        if (r.ccl_stage_ptr && api_->free_dev) {
            api_->free_dev(r.ccl_stage_ptr);
            r.ccl_stage_ptr   = nullptr;
            r.ccl_stage_bytes = 0;
        }
        if (r.ccl_comm && api_->ccl_comm_finalize) {
            for (void * h : r.ccl_regs) {
                if (h && api_->ccl_comm_deregister) api_->ccl_comm_deregister(r.ccl_comm, h);
            }
            r.ccl_regs.clear();
            api_->ccl_comm_finalize(r.ccl_comm);
            if (api_->ccl_comm_destroy) api_->ccl_comm_destroy(r.ccl_comm);
            r.ccl_comm = nullptr;
        }
        for (int ei = 0; ei < kOverlapEventRing; ++ei) {
            for (void ** ev : { &r.comm_done_ring[ei], &r.compute_done_ring2[ei], &r.compute_done_ring[ei] }) {
                if (*ev && api_->destroy_event) {
                    api_->destroy_event(*ev);
                    *ev = nullptr;
                }
            }
        }
        for (void ** ev : { &r.neulink_order_event, &r.comm_done_event, &r.compute_done_event2, &r.compute_done_event, &r.dma_done_event }) {
            if (*ev && api_->destroy_event) {
                api_->destroy_event(*ev);
                *ev = nullptr;
            }
        }
        for (void ** st : { &r.comm_stream, &r.dma_stream, &r.stream }) {
            if (*st) {
                api_->destroy_stream(*st);
                *st = nullptr;
            }
        }
        api_->engine_finalize();
        api_->destroy_context(r.context);
        r.context = nullptr;
    }
    if (reset_dev && api_ && api_->reset_device) {
        api_->reset_device(r.device_id);
    }
}

void mc_device_runtime::teardown_shmem() {
    if (!shmem_active_ && !shmem_sig_ && !sym_attn_partial_ && !sym_moe_partial_ &&
        !sym_mega_attn_pkt_ && !sym_mega_moe_pkt_ && !sym_mega_sync_buf_ &&
        (!api_ || (!api_->shmem_inited && !api_->shmem_so))) {
        return;
    }
    void ** const sym_ptrs[5] = {
        &sym_mega_sync_buf_, &sym_mega_moe_pkt_, &sym_mega_attn_pkt_,
        &sym_moe_partial_,   &sym_attn_partial_,
    };
    if (kind_ == mc_backend_kind::AXCL && api_) {
        if (!ranks_.empty() && ranks_[0] && ranks_[0]->context) {
            api_->set_current_context(ranks_[0]->context);
            for (void * st : { ranks_[0]->stream, ranks_[0]->dma_stream, ranks_[0]->comm_stream }) {
                if (st && api_->sync_stream) {
                    api_->sync_stream(st);
                }
            }
        }
        if (shmem_sig_ && api_->shmem_signal_free) {
            api_->shmem_signal_free(shmem_sig_);
            shmem_sig_ = nullptr;
        }
        for (void ** sp : sym_ptrs) {
            if (*sp && api_->shmem_free) {
                api_->shmem_free(*sp);
                *sp = nullptr;
            }
        }
        if (api_->shmem_inited && api_->shmem_finalize) {
            api_->shmem_finalize();
            api_->shmem_inited = false;
        }
        if (api_->shmem_so) {
            dlclose(api_->shmem_so);
            api_->shmem_so = nullptr;
        }
    } else {
        for (void ** sp : sym_ptrs) {
            if (*sp) {
                std::free(*sp);
                *sp = nullptr;
            }
        }
        shmem_sig_ = nullptr;
    }
    sym_heap_bytes_         = 0;
    sym_partial_bytes_      = 0;
    sym_moe_partial_bytes_  = 0;
    sym_mega_moe_pkt_bytes_ = 0;
    shmem_attn_addrs_       = {};
    shmem_moe_addrs_        = {};
    shmem_active_           = false;
}

void mc_device_runtime::finalize() {
    if (!initialized_) return;
    // Release AXSHMEM symmetric buffers, hardware signals, and domain BEFORE destroying streams/engine/context.
    teardown_shmem();
    if (kind_ == mc_backend_kind::AXCL && api_) {
        for (auto & r : ranks_) {
            destroy_rank(*r, /*reset_dev=*/true);
        }
        if (api_->ccl_inited && api_->ccl_finalize) {
            api_->ccl_finalize();
            api_->ccl_inited = false;
        }
        if (api_->ccl_so) {
            dlclose(api_->ccl_so);
            api_->ccl_so = nullptr;
        }
        api_->finalize();
    } else {
        for (auto & r : ranks_) {
            r->shm_ar.release();
            r->shm_host_in.clear();
            r->shm_host_out.clear();
            r->ccl_use_shm = false;
        }
    }
    api_.reset();
    if (dl_handle_) {
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
    ranks_.clear();
    initialized_ = false;
}

bool mc_device_runtime::bind_thread(int rank) const {
    if (kind_ != mc_backend_kind::AXCL) {
        return true;
    }
    return api_->set_current_context(ranks_[rank]->context) == kAxclSucc;
}

mc_buffer mc_device_runtime::alloc(int rank, size_t bytes) {
    mc_buffer b;
    b.rank  = rank;
    b.bytes = bytes;
    if (bytes == 0) {
        return b;
    }
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        void * p = nullptr;
        if (api_->malloc_dev(&p, bytes, kAxclMallocHugeFirst) == kAxclSucc) {
            b.ptr = p;
        }
        return b;
    }
    void *       p      = nullptr;
    const size_t padded = (bytes + kAlignBytes - 1) & ~(kAlignBytes - 1);
    if (posix_memalign(&p, kAlignBytes, padded) == 0) {
        std::memset(p, 0, padded);
        b.ptr = p;
    }
    return b;
}

uint64_t mc_device_runtime::get_dev_pa(int rank, const void * dev_ptr) const {
    if (!dev_ptr) return 0;
    if (kind_ == mc_backend_kind::HOST_SIM) {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dev_ptr));
    }
    if (!initialized_ || !api_ || !api_->mem_get_dev_addr || rank < 0 || rank >= world_) {
        return 0;
    }
    if (!bind_thread(rank)) return 0;
    // Exact 32-byte ABI of axclrtDevMemDesc (axcl_rt_memory.h:72-78): device_pa at offset 8.
    struct axcl_dev_mem_desc_abi {
        int32_t  device_id;
        uint32_t flags;
        uint64_t device_pa;
        uint64_t device_va;
        uint64_t size;
    } desc{};
    static_assert(sizeof(axcl_dev_mem_desc_abi) == 32, "axclrtDevMemDesc ABI mismatch");
    const int32_t rc = api_->mem_get_dev_addr(dev_ptr, /*access_size=*/0ull, &desc);
    if (rc != 0 || desc.device_pa == 0 || (desc.device_pa % 32u) != 0) {
        std::fprintf(stderr,
                     "[axcl-rt] ERROR: axclrtMemGetDevAddr failed rank=%d ptr=%p rc=0x%x pa=0x%llx\n",
                     rank, dev_ptr, (unsigned) rc, (unsigned long long) desc.device_pa);
        std::fflush(stderr);
        return 0;
    }
    return desc.device_pa;
}

mc_buffer mc_device_runtime::alloc_u64_addr_u32(int rank, const void * target_dev_ptr) {
    const uint64_t pa = get_dev_pa(rank, target_dev_ptr);
    if (pa == 0) return {};
    mc_buffer buf = alloc(rank, 2u * sizeof(uint32_t));
    if (!buf.ptr) return {};
    const uint32_t words[2] = {
        static_cast<uint32_t>(pa & 0xffffffffull),
        static_cast<uint32_t>((pa >> 32) & 0xffffffffull),
    };
    if (!memcpy_h2d(rank, buf.ptr, words, sizeof(words), /*async=*/false)) {
        free(buf);
        return {};
    }
    return buf;
}

void mc_device_runtime::free(mc_buffer & buf) {
    if (!buf.ptr) {
        return;
    }
    if (is_shmem_ptr(buf.ptr)) {
        // Non-owning view into AXSHMEM symmetric heap; released centrally in teardown_shmem().
        buf.ptr   = nullptr;
        buf.bytes = 0;
        return;
    }
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(buf.rank);
        api_->free_dev(buf.ptr);
    } else {
        std::free(buf.ptr);
    }
    buf.ptr   = nullptr;
    buf.bytes = 0;
}

bool mc_device_runtime::memcpy_impl(int rank, void * dst, const void * src, size_t bytes, bool async, int dir,
                                    std::atomic<uint64_t> rank_ctx::* counter) {
    if (bytes == 0) return true;
    (ranks_[rank].get()->*counter).fetch_add(bytes, std::memory_order_relaxed);
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        return (async ? api_->memcpy_async(dst, src, bytes, dir, ranks_[rank]->stream)
                      : api_->memcpy_sync(dst, src, bytes, dir)) == kAxclSucc;
    }
    std::memcpy(dst, src, bytes);
    return true;
}

bool mc_device_runtime::memcpy_h2d(int rank, void * dst_dev, const void * src_host, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_dev, src_host, bytes, async, kAxclMemcpyH2D, &rank_ctx::bytes_h2d);
}

bool mc_device_runtime::memcpy_d2h(int rank, void * dst_host, const void * src_dev, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_host, src_dev, bytes, async, kAxclMemcpyD2H, &rank_ctx::bytes_d2h);
}

bool mc_device_runtime::memcpy_d2d(int rank, void * dst_dev, const void * src_dev, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_dev, src_dev, bytes, async, kAxclMemcpyD2D, &rank_ctx::bytes_d2d);
}

bool mc_device_runtime::memcpy_h2d_dma(int rank, void * dst_dev, const void * src_host, size_t bytes) {
    if (bytes == 0) return true;
    ranks_[rank]->bytes_dma_h2d.fetch_add(bytes, std::memory_order_relaxed);
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        return api_->memcpy_async(dst_dev, src_host, bytes, kAxclMemcpyH2D, ranks_[rank]->dma_stream) == kAxclSucc;
    }
    std::memcpy(dst_dev, src_host, bytes);
    return true;
}

bool mc_device_runtime::sync_dma(int rank) {
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    return api_->sync_stream(ranks_[rank]->dma_stream) == kAxclSucc;
}

bool mc_device_runtime::record_ev(int rank, void * ev, void * stream) {
    if (kind_ != mc_backend_kind::AXCL || !ev || !api_->record_event) return true;
    bind_thread(rank);
    return api_->record_event(ev, stream) == kAxclSucc;
}

bool mc_device_runtime::wait_ev(int rank, void * wait_stream, void * ev, void * fallback_stream) {
    ranks_[rank]->event_waits.fetch_add(1, std::memory_order_relaxed);
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    if (ev && api_->stream_wait_event) {
        return api_->stream_wait_event(wait_stream, ev) == kAxclSucc;
    }
    return api_->sync_stream(fallback_stream) == kAxclSucc;
}

bool mc_device_runtime::record_dma_event(int rank) {
    return record_ev(rank, ranks_[rank]->dma_done_event, ranks_[rank]->dma_stream);
}

bool mc_device_runtime::wait_dma_event_on_compute(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.stream, rk.dma_done_event, rk.dma_stream);
}

bool mc_device_runtime::record_compute_event(int rank) {
    return record_ev(rank, ranks_[rank]->compute_done_event, ranks_[rank]->stream);
}

bool mc_device_runtime::wait_compute_on_comm(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.comm_stream, rk.compute_done_event, rk.stream);
}

bool mc_device_runtime::record_compute_event2(int rank) {
    return record_ev(rank, ranks_[rank]->compute_done_event2, ranks_[rank]->stream);
}

bool mc_device_runtime::wait_compute_on_comm2(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.comm_stream, rk.compute_done_event2, rk.stream);
}

bool mc_device_runtime::record_comm_event(int rank) {
    return record_ev(rank, ranks_[rank]->comm_done_event, ranks_[rank]->comm_stream);
}

bool mc_device_runtime::wait_comm_on_compute(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.stream, rk.comm_done_event, rk.comm_stream);
}

int mc_device_runtime::overlap_event_ring_size(int rank) const {
    if (rank < 0 || rank >= (int) ranks_.size()) return 0;
    return ranks_[rank]->overlap_ring_size;
}

bool mc_device_runtime::record_compute_event_slot(int rank, int slot) {
    const int n = ranks_[rank]->overlap_ring_size;
    if (n <= 0) return record_compute_event(rank);
    return record_ev(rank, ranks_[rank]->compute_done_ring[slot % n], ranks_[rank]->stream);
}

bool mc_device_runtime::wait_compute_on_comm_slot(int rank, int slot) {
    auto & rk = *ranks_[rank];
    const int n = rk.overlap_ring_size;
    if (n <= 0) return wait_compute_on_comm(rank);
    return wait_ev(rank, rk.comm_stream, rk.compute_done_ring[slot % n], rk.stream);
}

bool mc_device_runtime::record_compute_event2_slot(int rank, int slot) {
    const int n = ranks_[rank]->overlap_ring_size;
    if (n <= 0) return record_compute_event2(rank);
    return record_ev(rank, ranks_[rank]->compute_done_ring2[slot % n], ranks_[rank]->stream);
}

bool mc_device_runtime::wait_compute_on_comm2_slot(int rank, int slot) {
    auto & rk = *ranks_[rank];
    const int n = rk.overlap_ring_size;
    if (n <= 0) return wait_compute_on_comm2(rank);
    return wait_ev(rank, rk.comm_stream, rk.compute_done_ring2[slot % n], rk.stream);
}

bool mc_device_runtime::record_comm_event_slot(int rank, int slot) {
    const int n = ranks_[rank]->overlap_ring_size;
    if (n <= 0) return record_comm_event(rank);
    return record_ev(rank, ranks_[rank]->comm_done_ring[slot % n], ranks_[rank]->comm_stream);
}

bool mc_device_runtime::wait_comm_on_compute_slot(int rank, int slot) {
    auto & rk = *ranks_[rank];
    const int n = rk.overlap_ring_size;
    if (n <= 0) return wait_comm_on_compute(rank);
    return wait_ev(rank, rk.stream, rk.comm_done_ring[slot % n], rk.comm_stream);
}

bool mc_device_runtime::sync_comm(int rank) {
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    return api_->sync_stream(ranks_[rank]->comm_stream) == kAxclSucc;
}

bool mc_device_runtime::using_shm_ar(int rank) const {
    if (rank < 0 || rank >= (int) ranks_.size()) return false;
    return ranks_[rank]->ccl_use_shm;
}

bool mc_device_runtime::init_ccl_mp(int rank, int world, const std::string & root_file) {
    if (world <= 1) return true;
    if (shmem_active_ || (api_ && api_->shmem_so)) {
        std::fprintf(stderr, "axera axcl: refusing init_ccl_mp while AXSHMEM fused mode is active\n");
        return false;
    }
    if (rank < 0 || rank >= (int) ranks_.size()) return false;
    auto & rk = *ranks_[rank];

    const bool need_shm = (ar_mode_ == ar_mode::AUTO || ar_mode_ == ar_mode::SHM);
    if (need_shm) {
        const std::string shm_name = derive_shm_name(root_file.empty() ? "default_root" : root_file);
        if (!rk.shm_ar.init(rank, world, shm_name)) {
            if (ar_mode_ == ar_mode::SHM) {
                return false;
            }
        } else {
            rk.shm_host_in.resize(posix_shm_allreduce::DEFAULT_MAX_ELEMS);
            rk.shm_host_out.resize(posix_shm_allreduce::DEFAULT_MAX_ELEMS);
        }
    }

    if (ar_mode_ == ar_mode::SHM) {
        rk.ccl_use_shm = true;
        return rk.shm_ar.initialized();
    }

    if (kind_ != mc_backend_kind::AXCL) {
        // HOST_SIM: keep ccl_use_shm false in AUTO/AXCCL until simulated status triggers fallback.
        rk.ccl_use_shm = false;
        return true;
    }

#if defined(__linux__)
    bind_thread(rank);
    if (!api_->ccl_so) {
        api_->ccl_so = dlopen("libaxccl.so", RTLD_LAZY | RTLD_LOCAL);
        if (!api_->ccl_so) {
            if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
                rk.ccl_use_shm = true;
                return true;
            }
            return false;
        }
        api_->ccl_init           = reinterpret_cast<int (*)()>(dlsym(api_->ccl_so, "axCclInit"));
        api_->ccl_finalize       = reinterpret_cast<int (*)()>(dlsym(api_->ccl_so, "axCclFinalize"));
        api_->ccl_get_root_info  = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclGetRootInfo"));
        api_->ccl_comm_init_root = reinterpret_cast<int (*)(void **, int, const void *, int, int)>(
            dlsym(api_->ccl_so, "axCclCommInitRootInfo"));
        if (!api_->ccl_comm_init_root) {
            api_->ccl_comm_init_root = reinterpret_cast<int (*)(void **, int, const void *, int, int)>(
                dlsym(api_->ccl_so, "axCclCommInitRank"));
        }
        api_->ccl_comm_register   = reinterpret_cast<int (*)(void *, void *, size_t, void **)>(dlsym(api_->ccl_so, "axCclCommRegister"));
        api_->ccl_comm_deregister = reinterpret_cast<int (*)(void *, void *)>(dlsym(api_->ccl_so, "axCclCommDeregister"));
        api_->ccl_allreduce       = reinterpret_cast<int (*)(const void *, void *, size_t, int, int, void *, void *)>(dlsym(api_->ccl_so, "axCclAllReduce"));
        api_->ccl_allgather       = reinterpret_cast<int (*)(const void *, void *, size_t, int, void *, void *)>(dlsym(api_->ccl_so, "axCclAllGather"));
        api_->ccl_comm_finalize   = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclCommFinalize"));
        api_->ccl_comm_destroy    = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclCommDestroy"));
        if (!api_->ccl_init || !api_->ccl_comm_init_root || !api_->ccl_allreduce || api_->ccl_init() != kAxclSucc) {
            if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
                rk.ccl_use_shm = true;
                return true;
            }
            return false;
        }
        api_->ccl_inited = true;
    }
    uint8_t root_buf[128] = {};
    if (rank == 0) {
        if (!api_->ccl_get_root_info || api_->ccl_get_root_info(root_buf) != kAxclSucc) {
            if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
                rk.ccl_use_shm = true;
                return true;
            }
            return false;
        }
        const std::string tmp = root_file + ".tmp";
        if (FILE * fp = std::fopen(tmp.c_str(), "wb")) {
            const size_t nw = std::fwrite(root_buf, 1, sizeof(root_buf), fp);
            std::fclose(fp);
            if (nw != sizeof(root_buf) || std::rename(tmp.c_str(), root_file.c_str()) != 0) {
                return false;
            }
        } else {
            return false;
        }
    } else {
        for (int i = 0; i < 6000; ++i) {
            if (FILE * fp = std::fopen(root_file.c_str(), "rb")) {
                const size_t n = std::fread(root_buf, 1, sizeof(root_buf), fp);
                std::fclose(fp);
                if (n == sizeof(root_buf)) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    if (api_->ccl_comm_init_root(&rk.ccl_comm, rk.device_id, root_buf, world, rank) != kAxclSucc) {
        if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
            rk.ccl_use_shm = true;
            return true;
        }
        return false;
    }
    rk.ccl_use_shm = false;
    return true;
#else
    (void) root_file;
    return false;
#endif
}

bool mc_device_runtime::init_ccl_mp_from_root(int global_rank, int global_world, uint8_t root_buf[4096],
                                              const std::function<void()> & barrier) {
    if (global_world <= 1) return true;
    if (shmem_active_ || (api_ && api_->shmem_so)) {
        std::fprintf(stderr, "axera axcl: refusing init_ccl_mp_from_root while AXSHMEM fused mode is active\n");
        return false;
    }
    if (ranks_.empty() || !ranks_[0]) return false;
    auto & rk = *ranks_[0];
    if (kind_ != mc_backend_kind::AXCL) {
        rk.ccl_use_shm = false;
        return true;
    }
#if defined(__linux__)
    bind_thread(0);
    if (!api_->ccl_so) {
        api_->ccl_so = dlopen("libaxccl.so", RTLD_LAZY | RTLD_LOCAL);
        if (!api_->ccl_so) return false;
        api_->ccl_init           = reinterpret_cast<int (*)()>(dlsym(api_->ccl_so, "axCclInit"));
        api_->ccl_finalize       = reinterpret_cast<int (*)()>(dlsym(api_->ccl_so, "axCclFinalize"));
        api_->ccl_get_root_info  = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclGetRootInfo"));
        api_->ccl_comm_init_root = reinterpret_cast<int (*)(void **, int, const void *, int, int)>(
            dlsym(api_->ccl_so, "axCclCommInitRootInfo"));
        if (!api_->ccl_comm_init_root) {
            api_->ccl_comm_init_root = reinterpret_cast<int (*)(void **, int, const void *, int, int)>(
                dlsym(api_->ccl_so, "axCclCommInitRank"));
        }
        api_->ccl_comm_register   = reinterpret_cast<int (*)(void *, void *, size_t, void **)>(dlsym(api_->ccl_so, "axCclCommRegister"));
        api_->ccl_comm_deregister = reinterpret_cast<int (*)(void *, void *)>(dlsym(api_->ccl_so, "axCclCommDeregister"));
        api_->ccl_allreduce       = reinterpret_cast<int (*)(const void *, void *, size_t, int, int, void *, void *)>(dlsym(api_->ccl_so, "axCclAllReduce"));
        api_->ccl_allgather       = reinterpret_cast<int (*)(const void *, void *, size_t, int, void *, void *)>(dlsym(api_->ccl_so, "axCclAllGather"));
        api_->ccl_comm_finalize   = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclCommFinalize"));
        api_->ccl_comm_destroy    = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclCommDestroy"));
        if (!api_->ccl_init || !api_->ccl_get_root_info || !api_->ccl_comm_init_root || !api_->ccl_allreduce) {
            return false;
        }
        if (api_->ccl_init() != kAxclSucc) return false;
        api_->ccl_inited = true;
    }
    bool root_ok = true;
    if (global_rank == 0) {
        std::memset(root_buf, 0, 4096u);
        if (api_->ccl_get_root_info(root_buf) != kAxclSucc) {
            root_ok = false;
        }
    }
    if (barrier) barrier();
    if (!root_ok) return false;

    const int rc = api_->ccl_comm_init_root(&rk.ccl_comm, rk.device_id, root_buf, global_world, global_rank);
    if (rc != kAxclSucc) {
        std::fprintf(stderr, "axera axcl: init_ccl_mp_from_root rank=%d dev=%d failed rc=0x%08x\n",
                     global_rank, rk.device_id, static_cast<unsigned>(rc));
        return false;
    }
    rk.ccl_use_shm = false;
    // Establish hardware ring via one warmup collective before entering steady-state async stream execution.
    if (api_->malloc_dev && api_->free_dev) {
        void * wbuf = nullptr;
        if (api_->malloc_dev(&wbuf, 4096u * sizeof(uint16_t), 0) != kAxclSucc || !wbuf) {
            return false;
        }
        if (barrier) barrier();
        const int wrc = api_->ccl_allreduce(wbuf, wbuf, 4096u, 11, 0, rk.ccl_comm, rk.stream);
        if (wrc == kAxclSucc && api_->sync_stream) {
            api_->sync_stream(rk.stream);
        }
        api_->free_dev(wbuf);
        if (barrier) barrier();
        if (wrc != kAxclSucc) {
            std::fprintf(stderr, "axera axcl: init_ccl_mp_from_root warmup rank=%d failed rc=0x%08x\n",
                         global_rank, static_cast<unsigned>(wrc));
            return false;
        }
    }
    ccl_inproc_    = false;
    ccl_min_elems_ = 0u;  // 4-process isolated AXCL contexts run zero-sync hardware C2C across all T buckets
    if (global_rank == 0) {
        std::fprintf(stderr, "axera axcl: 4-process AXCCL hardware C2C initialized across %d ranks (async ring ready, min_elems=0)\n",
                     global_world);
    }
    return true;
#else
    (void) global_rank;
    (void) root_buf;
    (void) barrier;
    return false;
#endif
}

bool mc_device_runtime::init_ccl_inproc() {
    if (world_ <= 1) return true;
    if (shmem_active_ || (api_ && api_->shmem_so)) {
        std::fprintf(stderr, "axera axcl: refusing init_ccl_inproc while AXSHMEM fused mode is active\n");
        return false;
    }
    if (ar_mode_ == ar_mode::SHM) return false;
    if (kind_ != mc_backend_kind::AXCL) {
        for (int r = 0; r < world_; ++r) ranks_[r]->ccl_use_shm = false;
        return true;
    }
#if defined(__linux__)
    bind_thread(0);
    if (!api_->ccl_so) {
        api_->ccl_so = dlopen("libaxccl.so", RTLD_LAZY | RTLD_LOCAL);
        if (!api_->ccl_so) return false;
        api_->ccl_init           = reinterpret_cast<int (*)()>(dlsym(api_->ccl_so, "axCclInit"));
        api_->ccl_finalize       = reinterpret_cast<int (*)()>(dlsym(api_->ccl_so, "axCclFinalize"));
        api_->ccl_get_root_info  = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclGetRootInfo"));
        api_->ccl_comm_init_root = reinterpret_cast<int (*)(void **, int, const void *, int, int)>(
            dlsym(api_->ccl_so, "axCclCommInitRootInfo"));
        if (!api_->ccl_comm_init_root) {
            api_->ccl_comm_init_root = reinterpret_cast<int (*)(void **, int, const void *, int, int)>(
                dlsym(api_->ccl_so, "axCclCommInitRank"));
        }
        api_->ccl_comm_register   = reinterpret_cast<int (*)(void *, void *, size_t, void **)>(dlsym(api_->ccl_so, "axCclCommRegister"));
        api_->ccl_comm_deregister = reinterpret_cast<int (*)(void *, void *)>(dlsym(api_->ccl_so, "axCclCommDeregister"));
        api_->ccl_allreduce       = reinterpret_cast<int (*)(const void *, void *, size_t, int, int, void *, void *)>(dlsym(api_->ccl_so, "axCclAllReduce"));
        api_->ccl_allgather       = reinterpret_cast<int (*)(const void *, void *, size_t, int, void *, void *)>(dlsym(api_->ccl_so, "axCclAllGather"));
        api_->ccl_comm_finalize   = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclCommFinalize"));
        api_->ccl_comm_destroy    = reinterpret_cast<int (*)(void *)>(dlsym(api_->ccl_so, "axCclCommDestroy"));
        if (!api_->ccl_init || !api_->ccl_get_root_info || !api_->ccl_comm_init_root || !api_->ccl_allreduce) {
            return false;
        }
        if (api_->ccl_init() != kAxclSucc) return false;
        api_->ccl_inited = true;
    }
    uint8_t root_buf[4096] = {};
    if (!api_->ccl_get_root_info || api_->ccl_get_root_info(root_buf) != kAxclSucc) {
        return false;
    }
    std::atomic<bool> all_ok{ true };
    std::vector<std::thread> ths;
    ths.reserve((size_t) world_);
    for (int r = 0; r < world_; ++r) {
        ths.emplace_back([&, r]() {
            bind_thread(r);
            auto & rk = *ranks_[r];
            const int rc = api_->ccl_comm_init_root(&rk.ccl_comm, rk.device_id, root_buf, world_, r);
            if (rc != kAxclSucc) {
                std::fprintf(stderr, "axera axcl: init_ccl_inproc rank=%d dev=%d failed rc=0x%08x\n",
                             r, rk.device_id, static_cast<unsigned>(rc));
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            rk.ccl_use_shm = false;
        });
    }
    for (auto & th : ths) th.join();
    if (!all_ok.load(std::memory_order_relaxed)) {
        for (int r = world_ - 1; r >= 0; --r) {
            auto & rk = *ranks_[r];
            if (rk.ccl_comm) {
                bind_thread(r);
                if (api_->ccl_comm_finalize) api_->ccl_comm_finalize(rk.ccl_comm);
                if (api_->ccl_comm_destroy) api_->ccl_comm_destroy(rk.ccl_comm);
                rk.ccl_comm = nullptr;
            }
        }
        return false;
    }
    // Establish ring via one warmup collective so all subsequent bare collectives enqueue asynchronously in stream order.
    if (api_->malloc_dev && api_->free_dev) {
        std::atomic<bool> warm_ok{ true };
        std::vector<std::thread> wths;
        wths.reserve((size_t) world_);
        for (int r = 0; r < world_; ++r) {
            wths.emplace_back([&, r]() {
                bind_thread(r);
                auto & rk = *ranks_[r];
                void * wbuf = nullptr;
                const bool alloc_ok = (api_->malloc_dev(&wbuf, 4096u * sizeof(uint16_t), 0) == kAxclSucc && wbuf != nullptr);
                const int slot = inproc_ccl_barrier_enter();
                int wrc = kAxclSucc;
                if (alloc_ok) {
                    wrc = api_->ccl_allreduce(wbuf, wbuf, 4096u, 11, 0, rk.ccl_comm, rk.stream);
                }
                const bool round_ok = inproc_ccl_barrier_exit(slot, alloc_ok && wrc == kAxclSucc);
                if (round_ok && api_->sync_stream) {
                    api_->sync_stream(rk.stream);
                }
                if (wbuf) {
                    api_->free_dev(wbuf);
                }
                if (!round_ok) {
                    warm_ok.store(false, std::memory_order_relaxed);
                }
            });
        }
        for (auto & th : wths) th.join();
        if (!warm_ok.load(std::memory_order_relaxed)) {
            std::fprintf(stderr, "axera axcl: init_ccl_inproc warmup collective failed\n");
            for (int r = world_ - 1; r >= 0; --r) {
                auto & rk = *ranks_[r];
                if (rk.ccl_comm) {
                    bind_thread(r);
                    if (api_->ccl_comm_finalize) api_->ccl_comm_finalize(rk.ccl_comm);
                    if (api_->ccl_comm_destroy) api_->ccl_comm_destroy(rk.ccl_comm);
                    rk.ccl_comm = nullptr;
                }
            }
            return false;
        }
    }
    ccl_inproc_ = true;
    std::fprintf(stderr, "axera axcl: in-process AXCCL hardware C2C initialized across %d ranks (async ring ready)\n", world_);
    return true;
#else
    return false;
#endif
}

int mc_device_runtime::inproc_ccl_barrier_enter() {
    const int g    = ccl_bar_in_gen_.load(std::memory_order_acquire);
    const int slot = g & 1;
    if (ccl_bar_in_arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == world_) {
        ccl_epoch_ok_[slot].store(true, std::memory_order_relaxed);
        ccl_bar_in_arrived_.store(0, std::memory_order_relaxed);
        ccl_bar_in_gen_.fetch_add(1, std::memory_order_release);
    } else {
        while (ccl_bar_in_gen_.load(std::memory_order_acquire) == g) {
            std::this_thread::yield();
        }
    }
    return slot;
}

bool mc_device_runtime::inproc_ccl_barrier_exit(int slot, bool local_ok) {
    if (!local_ok) {
        ccl_epoch_ok_[slot].store(false, std::memory_order_release);
    }
    const int g = ccl_bar_out_gen_.load(std::memory_order_acquire);
    if (ccl_bar_out_arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == world_) {
        ccl_bar_out_arrived_.store(0, std::memory_order_relaxed);
        ccl_bar_out_gen_.fetch_add(1, std::memory_order_release);
    } else {
        while (ccl_bar_out_gen_.load(std::memory_order_acquire) == g) {
            std::this_thread::yield();
        }
    }
    return ccl_epoch_ok_[slot].load(std::memory_order_acquire);
}

bool mc_device_runtime::register_ccl_buffer(int rank, void * ptr, size_t bytes) {
    if (kind_ != mc_backend_kind::AXCL || !ranks_[rank]->ccl_comm || !api_->ccl_comm_register || !ptr || bytes == 0) return true;
    bind_thread(rank);
    void * handle = nullptr;
    if (api_->ccl_comm_register(ranks_[rank]->ccl_comm, ptr, bytes, &handle) != kAxclSucc) return false;
    ranks_[rank]->ccl_regs.push_back(handle);
    return true;
}

bool mc_device_runtime::is_shmem_ptr(const void * ptr) const {
    if (!ptr) return false;
    const auto p = reinterpret_cast<uintptr_t>(ptr);
    auto in_range = [&](const void * base, size_t len_bytes) -> bool {
        if (!base || len_bytes == 0) return false;
        const auto b = reinterpret_cast<uintptr_t>(base);
        return p >= b && p < b + len_bytes;
    };
    return in_range(sym_attn_partial_,  sym_partial_bytes_) ||
           in_range(sym_moe_partial_,   sym_moe_partial_bytes_) ||
           in_range(sym_mega_attn_pkt_, kShmemMegaAttnPktBytes) ||
           in_range(sym_mega_moe_pkt_,  sym_mega_moe_pkt_bytes_) ||
           in_range(sym_mega_sync_buf_, kShmemMegaSyncBufBytes);
}

namespace {

bool axcl_mega_prefill_t8192_env_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSV41_MEGA_PREFILL_T8192");
    return e && e[0] == '1' && e[1] == '\0';
}

bool axcl_mega_prefill_t16384_env_enabled() {
    const char * e = std::getenv("GGML_AXERA_DSV41_MEGA_PREFILL_T16384");
    return e && e[0] == '1' && e[1] == '\0';
}

#if defined(__linux__)
void probe_device_pcie_and_h2d_bw(void * axcl_so, int32_t dev_id, mc_hw_probe_info & hw) {
    const auto t_probe0 = std::chrono::steady_clock::now();
    hw        = {};
    hw.dev_id = dev_id;
    int32_t (*fn_get_info)(int32_t, int32_t, uint64_t *) = nullptr;
    int32_t (*fn_malloc)(void **, size_t, int32_t)       = nullptr;
    int32_t (*fn_free)(void *)                           = nullptr;
    int32_t (*fn_memcpy)(void *, const void *, size_t, int32_t) = nullptr;
    fn_get_info = reinterpret_cast<decltype(fn_get_info)>(dlsym(axcl_so, "axclrtGetDeviceInfo"));
    fn_malloc   = reinterpret_cast<decltype(fn_malloc)>(dlsym(axcl_so, "axclrtMalloc"));
    fn_free     = reinterpret_cast<decltype(fn_free)>(dlsym(axcl_so, "axclrtFree"));
    fn_memcpy   = reinterpret_cast<decltype(fn_memcpy)>(dlsym(axcl_so, "axclrtMemcpy"));

    if (fn_get_info) {
        uint64_t dom = 0, bus = 0, dev = 0, fn = 0, max_s = 0, max_w = 0, cur_s = 0, cur_w = 0;
        const bool ok_bdf = (fn_get_info(dev_id, 3, &dom) == kAxclSucc && fn_get_info(dev_id, 4, &bus) == kAxclSucc &&
                             fn_get_info(dev_id, 5, &dev) == kAxclSucc && fn_get_info(dev_id, 6, &fn) == kAxclSucc);
        const bool ok_lnk = (fn_get_info(dev_id, 11, &max_s) == kAxclSucc && fn_get_info(dev_id, 12, &max_w) == kAxclSucc &&
                             fn_get_info(dev_id, 13, &cur_s) == kAxclSucc && fn_get_info(dev_id, 14, &cur_w) == kAxclSucc);
        if (ok_bdf) {
            hw.pcie_domain = static_cast<uint32_t>(dom); hw.pcie_bus  = static_cast<uint32_t>(bus);
            hw.pcie_dev    = static_cast<uint32_t>(dev); hw.pcie_func = static_cast<uint32_t>(fn);
        }
        if (ok_lnk) {
            hw.pcie_max_speed_mts = static_cast<uint32_t>(max_s); hw.pcie_max_width = static_cast<uint32_t>(max_w);
            hw.pcie_cur_speed_mts = static_cast<uint32_t>(cur_s); hw.pcie_cur_width = static_cast<uint32_t>(cur_w);
            hw.pcie_info_ok       = 1u;
        }
    }
    if (!fn_malloc || !fn_free || !fn_memcpy) return;
    constexpr size_t kProbeBytes = 4u * 1024u * 1024u;
    void * dev_buf = nullptr;
    if (fn_malloc(&dev_buf, kProbeBytes, kAxclMallocHugeFirst) != kAxclSucc || !dev_buf) return;
    std::vector<uint8_t> host_buf(kProbeBytes, 0x5Au);
    const bool warm_ok = (fn_memcpy(dev_buf, host_buf.data(), kProbeBytes, kAxclMemcpyH2D) == kAxclSucc);
    if (warm_ok) {
        const auto t0  = std::chrono::steady_clock::now();
        const bool ok1 = (fn_memcpy(dev_buf, host_buf.data(), kProbeBytes, kAxclMemcpyH2D) == kAxclSucc);
        const bool ok2 = ok1 && (fn_memcpy(dev_buf, host_buf.data(), kProbeBytes, kAxclMemcpyH2D) == kAxclSucc);
        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (ok2 && dt_s > 0.0) {
            hw.h2d_mbps    = (2.0 * static_cast<double>(kProbeBytes)) / (1e6 * dt_s);
            hw.bw_probe_ok = 1u;
        }
    }
    fn_free(dev_buf);
    hw.probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_probe0).count();
}
#endif

}  // namespace

bool mc_device_runtime::probe_shmem_1hop_peers(int32_t                       dev_id,
                                               int                           world,
                                               uint8_t                       uid_buf[128],
                                               const std::function<void()> & barrier,
                                               uint8_t                       out_row[4],
                                               mc_hw_probe_info *            out_hw) {
    if (!out_row || world <= 1 || world > 4 || dev_id < 0 || dev_id >= world) return false;
    for (int i = 0; i < 4; ++i) out_row[i] = 0u;
    if (out_hw) { *out_hw = {}; out_hw->dev_id = dev_id; }
#if !defined(__linux__)
    (void) uid_buf;
    (void) barrier;
    return false;
#else
    const char * env_lib  = std::getenv("GGML_AXERA_AXCL_LIB");
    const char * lib_name = (env_lib && env_lib[0]) ? env_lib : "libaxcl_rt.so";
    void *       axcl_so  = dlopen(lib_name, RTLD_LAZY | RTLD_LOCAL);
    if (!axcl_so) {
        std::fprintf(stderr, "[axcl-probe] ERROR: dlopen(%s) failed: %s\n", lib_name, dlerror());
        return false;
    }
    void * shmem_so = dlopen("libaxshmem.so", RTLD_LAZY | RTLD_LOCAL);
    if (!shmem_so) {
        std::fprintf(stderr, "[axcl-probe] ERROR: dlopen(libaxshmem.so) failed: %s\n", dlerror());
        dlclose(axcl_so);
        return false;
    }

    auto sym_rt = [&](auto & fn, const char * name) -> bool {
        fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(axcl_so, name));
        return fn != nullptr;
    };
    auto sym_sh = [&](auto & fn, const char * name) -> bool {
        fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(shmem_so, name));
        return fn != nullptr;
    };

    int32_t (*fn_init)(const char *)                                   = nullptr;
    int32_t (*fn_fin)(void)                                            = nullptr;
    int32_t (*fn_set_dev)(int32_t)                                     = nullptr;
    int32_t (*fn_reset_dev)(int32_t)                                   = nullptr;
    int32_t (*fn_create_ctx)(void **, int32_t)                         = nullptr;
    int32_t (*fn_destroy_ctx)(void *)                                  = nullptr;
    int32_t (*fn_set_ctx)(void *)                                      = nullptr;
    int32_t (*fn_get_uid)(void *)                                      = nullptr;
    int32_t (*fn_set_attr)(int32_t, int32_t, const void *, void *)     = nullptr;
    int32_t (*fn_sh_init)(const void *)                                = nullptr;
    int32_t (*fn_sh_fin)(void)                                         = nullptr;
    int32_t (*fn_sig_alloc)(void **, uint32_t)                         = nullptr;
    int32_t (*fn_sig_free)(void *)                                     = nullptr;
    int32_t (*fn_sig_ptr)(void *, uint32_t, int32_t, void *)           = nullptr;

    const bool syms_ok =
        sym_rt(fn_init, "axclInit") &&
        sym_rt(fn_fin, "axclFinalize") &&
        sym_rt(fn_set_dev, "axclrtSetDevice") &&
        sym_rt(fn_reset_dev, "axclrtResetDevice") &&
        sym_rt(fn_create_ctx, "axclrtCreateContext") &&
        sym_rt(fn_destroy_ctx, "axclrtDestroyContext") &&
        sym_rt(fn_set_ctx, "axclrtSetCurrentContext") &&
        sym_sh(fn_get_uid, "axShmemGetUniqueId") &&
        sym_sh(fn_set_attr, "axShmemSetAttrUniqueIdArgs") &&
        sym_sh(fn_sh_init, "axShmemInitWithAttr") &&
        sym_sh(fn_sh_fin, "axShmemFinalize") &&
        sym_sh(fn_sig_alloc, "axShmemSignalAlloc") &&
        sym_sh(fn_sig_free, "axShmemSignalFree") &&
        sym_sh(fn_sig_ptr, "axShmemSignalPtr");

    if (!syms_ok) {
        std::fprintf(stderr, "[axcl-probe] ERROR: failed resolving AXCL/AXSHMEM probe symbols\n");
        dlclose(shmem_so);
        dlclose(axcl_so);
        return false;
    }

    bool   ok          = false;
    bool   axcl_inited = false;
    bool   sh_inited   = false;
    void * ctx         = nullptr;
    void * sig         = nullptr;

    if (fn_init(nullptr) == kAxclSucc) {
        axcl_inited = true;
        if (fn_set_dev(dev_id) == kAxclSucc &&
            fn_create_ctx(&ctx, dev_id) == kAxclSucc &&
            fn_set_ctx(ctx) == kAxclSucc) {
            if (out_hw) probe_device_pcie_and_h2d_bw(axcl_so, dev_id, *out_hw);
            bool uid_ok = true;
            if (dev_id == 0) {
                std::memset(uid_buf, 0, 128u);
                if (fn_get_uid(uid_buf) != kAxclSucc) {
                    uid_ok = false;
                }
            }
            if (barrier) barrier();

            bool uid_nonzero = false;
            for (int bi = 0; bi < 128; ++bi) {
                if (uid_buf[bi] != 0u) {
                    uid_nonzero = true;
                    break;
                }
            }
            ax_shmem_init_attr_abi attr{};
            if (uid_ok && uid_nonzero &&
                fn_set_attr(dev_id, world, uid_buf, &attr) == kAxclSucc) {
                attr.symmetric_heap_size = 4u * 1024u * 1024u;
                attr.symmetric_sig_count = 16u;
                if (fn_sh_init(&attr) == kAxclSucc) {
                    sh_inited = true;
                    if (barrier) barrier();
                    if (fn_sig_alloc(&sig, 1u) == kAxclSucc && sig != nullptr) {
                        ok = true;
                        for (int peer = 0; peer < world; ++peer) {
                            ax_shmem_signal_addr_info_abi si{};
                            const int32_t rc = fn_sig_ptr(sig, 0u, peer, &si);
                            if (rc == kAxclSucc) {
                                const bool direct = (peer == dev_id) ||
                                    ((si.flags & kAxShmemPeerDirectAccess) != 0u &&
                                     (si.flags & kAxShmemPeerMultiHop) == 0u &&
                                     si.local_window_pa != 0u);
                                out_row[peer] = direct ? 1u : 0u;
                            }
                        }
                    }
                    if (barrier) barrier();
                }
            }
        }
    }

    if (sig) fn_sig_free(sig);
    if (sh_inited) fn_sh_fin();
    if (ctx) fn_destroy_ctx(ctx);
    if (axcl_inited) {
        fn_reset_dev(dev_id);
        fn_fin();
    }
    dlclose(shmem_so);
    dlclose(axcl_so);
    return ok;
#endif
}

bool mc_device_runtime::init_shmem_mp_from_uid(int                           global_rank,
                                               int                           global_world,
                                               uint8_t                       uid_buf[128],
                                               const std::string &           shm_ar_name,
                                               const std::function<void()> & barrier) {
    if (global_world <= 1 || global_world > 4 || global_rank < 0 || global_rank >= global_world) {
        return false;
    }
    if (ranks_.empty() || !ranks_[0]) return false;
    if (api_ && (api_->ccl_so || api_->ccl_inited)) {
        std::fprintf(stderr, "axera axcl: refusing AXSHMEM init because libaxccl.so is already loaded\n");
        return false;
    }

    auto & rk = *ranks_[0];
    // Attach POSIX SHM AllReduce fallback for unfused / odd-parity ops (NEVER loads libaxccl.so).
    if (!shm_ar_name.empty()) {
        if (rk.shm_ar.init(global_rank, global_world, shm_ar_name)) {
            rk.shm_host_in.resize(posix_shm_allreduce::DEFAULT_MAX_ELEMS);
            rk.shm_host_out.resize(posix_shm_allreduce::DEFAULT_MAX_ELEMS);
        }
        rk.ccl_use_shm = true;
    }

    // 3-tier AXSHMEM symmetric heap sizing (28 MiB allocator headroom in every tier):
    //   Default:  144 MiB heap (24 +  44 + 4 +  44 MiB + 4 KiB sync = 116.004 MiB, T=4096)
    //   T8192=1:  224 MiB heap (24 +  84 + 4 +  84 MiB + 4 KiB sync = 196.004 MiB, T=8192)
    //   T16384=1: 384 MiB heap (24 + 164 + 4 + 164 MiB + 4 KiB sync = 356.004 MiB, T=16384)
    const bool   enable_t16384      = axcl_mega_prefill_t16384_env_enabled();
    const bool   enable_t8192       = !enable_t16384 && axcl_mega_prefill_t8192_env_enabled();
    const size_t heap_bytes         = enable_t16384 ? kShmemHeapBytesT16384
                                    : (enable_t8192 ? kShmemHeapBytesT8192 : kShmemHeapBytes);
    const size_t moe_partial_bytes  = enable_t16384 ? kShmemMoePartialBytesT16384
                                    : (enable_t8192 ? kShmemMoePartialBytesT8192 : kShmemMoePartialBytes);
    const size_t mega_moe_pkt_bytes = enable_t16384 ? kShmemMegaMoePktBytesT16384
                                    : (enable_t8192 ? kShmemMegaMoePktBytesT8192 : kShmemMegaMoePktBytes);

    if (kind_ != mc_backend_kind::AXCL) {
        auto alloc_sim_sym = [&](void *& out_ptr, size_t len_bytes) -> bool {
            if (posix_memalign(&out_ptr, kAlignBytes, len_bytes) != 0 || !out_ptr) return false;
            std::memset(out_ptr, 0, len_bytes);
            return true;
        };
        if (!alloc_sim_sym(sym_attn_partial_,  kShmemPartialBytes) ||
            !alloc_sim_sym(sym_moe_partial_,   moe_partial_bytes) ||
            !alloc_sim_sym(sym_mega_attn_pkt_, kShmemMegaAttnPktBytes) ||
            !alloc_sim_sym(sym_mega_moe_pkt_,  mega_moe_pkt_bytes) ||
            !alloc_sim_sym(sym_mega_sync_buf_, kShmemMegaSyncBufBytes)) {
            teardown_shmem();
            return false;
        }
        sym_heap_bytes_         = heap_bytes;
        sym_partial_bytes_      = kShmemPartialBytes;
        sym_moe_partial_bytes_  = moe_partial_bytes;
        sym_mega_moe_pkt_bytes_ = mega_moe_pkt_bytes;
        shmem_attn_addrs_       = {};
        shmem_moe_addrs_        = {};
        // Non-overlapping synthetic peer PA layout (512 MiB/peer stride accommodates all 144/224/384 MiB tiers).
        const uint64_t off_moe_partial = 0x2000000ULL;
        const uint64_t off_attn_pkt    = off_moe_partial + moe_partial_bytes;
        const uint64_t off_moe_pkt     = off_attn_pkt + kShmemMegaAttnPktBytes;
        const uint64_t off_sync_buf    = off_moe_pkt + mega_moe_pkt_bytes;
        for (int p = 0; p < global_world; ++p) {
            const uint64_t base_p = 0x200000000ULL + static_cast<uint64_t>(p) * 0x20000000ULL;
            shmem_attn_addrs_.buf_pa_div32[p]           = (base_p + 0x0000000ULL) >> 5;
            shmem_moe_addrs_.buf_pa_div32[p]            = (base_p + off_moe_partial) >> 5;
            shmem_attn_addrs_.mega_attn_pkt_pa_div32[p] = (base_p + off_attn_pkt) >> 5;
            shmem_moe_addrs_.mega_attn_pkt_pa_div32[p]  = shmem_attn_addrs_.mega_attn_pkt_pa_div32[p];
            shmem_attn_addrs_.mega_moe_pkt_pa_div32[p]  = (base_p + off_moe_pkt) >> 5;
            shmem_moe_addrs_.mega_moe_pkt_pa_div32[p]   = shmem_attn_addrs_.mega_moe_pkt_pa_div32[p];
            shmem_attn_addrs_.mega_sync_buf_pa_div32[p] = (base_p + off_sync_buf) >> 5;
            shmem_moe_addrs_.mega_sync_buf_pa_div32[p]  = shmem_attn_addrs_.mega_sync_buf_pa_div32[p];
            for (int s = 0; s < kNeulinkNumSignals; ++s) {
                const uint64_t v = (p == global_rank)
                    ? static_cast<uint64_t>(0x80u + (uint32_t) s)
                    : (0x4800000000ULL + (uint64_t) p * 0x100000000ULL + (uint64_t) s * 4ULL);
                shmem_attn_addrs_.sig_val[s][p] = v;
                shmem_moe_addrs_.sig_val[s][p]  = v;
            }
        }
        shmem_active_ = true;
        return true;
    }

#if !defined(__linux__)
    (void) uid_buf;
    (void) barrier;
    return false;
#else
    bind_thread(0);
    if (!api_->shmem_so) {
        api_->shmem_so = dlopen("libaxshmem.so", RTLD_LAZY | RTLD_LOCAL);
        if (!api_->shmem_so) {
            std::fprintf(stderr, "axera axcl: ERROR: dlopen(libaxshmem.so) failed: %s\n", dlerror());
            return false;
        }
        auto sym = [&](auto & fn, const char * name) -> bool {
            fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(api_->shmem_so, name));
            return fn != nullptr;
        };
        const bool ok =
            sym(api_->shmem_get_unique_id,      "axShmemGetUniqueId") &&
            sym(api_->shmem_set_attr_uid,       "axShmemSetAttrUniqueIdArgs") &&
            sym(api_->shmem_init_with_attr,     "axShmemInitWithAttr") &&
            sym(api_->shmem_finalize,           "axShmemFinalize") &&
            sym(api_->shmem_malloc,             "axShmemMalloc") &&
            sym(api_->shmem_free,               "axShmemFree") &&
            sym(api_->shmem_ptr,                "axShmemPtr") &&
            sym(api_->shmem_signal_alloc,       "axShmemSignalAlloc") &&
            sym(api_->shmem_signal_free,        "axShmemSignalFree") &&
            sym(api_->shmem_signal_clear_local, "axShmemSignalClearLocal") &&
            sym(api_->shmem_signal_ptr,         "axShmemSignalPtr");
        // Optional stream-ordered RMA symbols (dual-stream AG/Attn overlap)
        (void) sym(api_->shmem_put_on_stream,           "axShmemPutOnStream");
        (void) sym(api_->shmem_put_signal_on_stream,    "axShmemPutSignalOnStream");
        (void) sym(api_->shmem_signal_update_on_stream, "axShmemSignalUpdateOnStream");
        (void) sym(api_->shmem_signal_wait_on_stream,   "axShmemSignalWaitOnStream");
        (void) sym(api_->shmem_signal_read_local,       "axShmemSignalReadLocal");
        if (!ok) {
            std::fprintf(stderr, "axera axcl: ERROR: failed to resolve libaxshmem.so symbols\n");
            dlclose(api_->shmem_so);
            api_->shmem_so = nullptr;
            return false;
        }
    }

    bool uid_ok = true;
    if (global_rank == 0) {
        std::memset(uid_buf, 0, 128u);
        if (api_->shmem_get_unique_id(uid_buf) != kAxclSucc) {
            std::fprintf(stderr, "axera axcl: ERROR: axShmemGetUniqueId failed\n");
            uid_ok = false;
        }
    }
    if (barrier) barrier();
    bool uid_nonzero = false;
    for (int bi = 0; bi < 128; ++bi) {
        if (uid_buf[bi] != 0u) {
            uid_nonzero = true;
            break;
        }
    }
    if (!uid_ok || !uid_nonzero) return false;

    ax_shmem_init_attr_abi attr{};
    if (api_->shmem_set_attr_uid(global_rank, global_world, uid_buf, &attr) != kAxclSucc) {
        std::fprintf(stderr, "axera axcl: ERROR: axShmemSetAttrUniqueIdArgs failed rank=%d\n", global_rank);
        return false;
    }
    attr.symmetric_heap_size = heap_bytes;
    attr.symmetric_sig_count = 64u;
    const int32_t rc_init = api_->shmem_init_with_attr(&attr);
    if (rc_init != kAxclSucc) {
        std::fprintf(stderr, "axera axcl: ERROR: axShmemInitWithAttr(%zu MiB) failed rank=%d dev=%d rc=0x%08x\n",
                     heap_bytes / (1024u * 1024u), global_rank, rk.device_id, static_cast<unsigned>(rc_init));
        return false;
    }
    api_->shmem_inited = true;
    if (barrier) barrier();

    if (api_->shmem_malloc(&sym_attn_partial_,  kShmemPartialBytes)     != kAxclSucc || !sym_attn_partial_ ||
        api_->shmem_malloc(&sym_moe_partial_,   moe_partial_bytes)      != kAxclSucc || !sym_moe_partial_ ||
        api_->shmem_malloc(&sym_mega_attn_pkt_, kShmemMegaAttnPktBytes) != kAxclSucc || !sym_mega_attn_pkt_ ||
        api_->shmem_malloc(&sym_mega_moe_pkt_,  mega_moe_pkt_bytes)     != kAxclSucc || !sym_mega_moe_pkt_ ||
        api_->shmem_malloc(&sym_mega_sync_buf_, kShmemMegaSyncBufBytes) != kAxclSucc || !sym_mega_sync_buf_ ||
        api_->shmem_signal_alloc(&shmem_sig_, kShmemTotalSignals) != kAxclSucc || !shmem_sig_) {
        const size_t total_mb = (kShmemPartialBytes + moe_partial_bytes + kShmemMegaAttnPktBytes + mega_moe_pkt_bytes) / (1024u * 1024u);
        std::fprintf(stderr, "axera axcl: ERROR: axShmemMalloc(%zuMB)/axShmemSignalAlloc(%u) failed rank=%d\n",
                     total_mb, kShmemTotalSignals, global_rank);
        teardown_shmem();
        return false;
    }
    sym_heap_bytes_         = heap_bytes;
    sym_partial_bytes_      = kShmemPartialBytes;
    sym_moe_partial_bytes_  = moe_partial_bytes;
    sym_mega_moe_pkt_bytes_ = mega_moe_pkt_bytes;
    if (api_->shmem_signal_clear_local(shmem_sig_, 0u, kShmemTotalSignals) != kAxclSucc) {
        std::fprintf(stderr, "axera axcl: ERROR: axShmemSignalClearLocal(0, %u) failed rank=%d\n",
                     kShmemTotalSignals, global_rank);
        teardown_shmem();
        return false;
    }

    shmem_attn_addrs_ = {};
    shmem_moe_addrs_  = {};
    auto query_sym_pa_div32 = [&](void * sym_ptr, int peer, const char * tag, uint64_t & out_pa_div32) -> bool {
        ax_shmem_peer_addr_info_abi info{};
        if (api_->shmem_ptr(sym_ptr, peer, &info) != kAxclSucc ||
            (info.flags & kAxShmemPeerDirectAccess) == 0u ||
            (info.flags & kAxShmemPeerMultiHop) != 0u ||
            info.local_window_pa == 0u || (info.local_window_pa % 32u) != 0u) {
            std::fprintf(stderr,
                         "axera axcl: ERROR: rank=%d dev=%d bad 1-hop %s sym PA for peer=%d "
                         "(pa=0x%llx flags=0x%x)\n",
                         global_rank, rk.device_id, tag, peer,
                         static_cast<unsigned long long>(info.local_window_pa), info.flags);
            return false;
        }
        out_pa_div32 = info.local_window_pa >> 5;
        return true;
    };

    const int prev_pe = (global_rank + global_world - 1) % global_world;
    const int next_pe = (global_rank + 1) % global_world;
    for (int p : { global_rank, prev_pe, next_pe }) {
        uint64_t pa_attn = 0, pa_moe = 0, pa_mega_attn = 0, pa_mega_moe = 0, pa_mega_sync = 0;
        if (!query_sym_pa_div32(sym_attn_partial_,  p, "attn_partial",  pa_attn) ||
            !query_sym_pa_div32(sym_moe_partial_,   p, "moe_partial",   pa_moe) ||
            !query_sym_pa_div32(sym_mega_attn_pkt_, p, "mega_attn_pkt", pa_mega_attn) ||
            !query_sym_pa_div32(sym_mega_moe_pkt_,  p, "mega_moe_pkt",  pa_mega_moe) ||
            !query_sym_pa_div32(sym_mega_sync_buf_, p, "mega_sync_buf", pa_mega_sync)) {
            teardown_shmem();
            return false;
        }
        shmem_attn_addrs_.buf_pa_div32[p]           = pa_attn;
        shmem_moe_addrs_.buf_pa_div32[p]            = pa_moe;
        shmem_attn_addrs_.mega_attn_pkt_pa_div32[p] = pa_mega_attn;
        shmem_moe_addrs_.mega_attn_pkt_pa_div32[p]  = pa_mega_attn;
        shmem_attn_addrs_.mega_moe_pkt_pa_div32[p]  = pa_mega_moe;
        shmem_moe_addrs_.mega_moe_pkt_pa_div32[p]   = pa_mega_moe;
        shmem_attn_addrs_.mega_sync_buf_pa_div32[p] = pa_mega_sync;
        shmem_moe_addrs_.mega_sync_buf_pa_div32[p]  = pa_mega_sync;

        for (uint32_t s = 0; s < static_cast<uint32_t>(kNeulinkNumSignals); ++s) {
            ax_shmem_signal_addr_info_abi si{};
            if (api_->shmem_signal_ptr(shmem_sig_, s, p, &si) != kAxclSucc) {
                std::fprintf(stderr, "axera axcl: ERROR: axShmemSignalPtr failed rank=%d sig=%u peer=%d\n",
                             global_rank, s, p);
                teardown_shmem();
                return false;
            }
            uint64_t val = 0;
            if (p == global_rank) {
                val = si.hw_slot;
            } else {
                if ((si.flags & kAxShmemPeerDirectAccess) == 0u ||
                    (si.flags & kAxShmemPeerMultiHop) != 0u ||
                    si.local_window_pa == 0u) {
                    std::fprintf(stderr,
                                 "axera axcl: ERROR: rank=%d dev=%d bad 1-hop signal PA sig=%u peer=%d "
                                 "(pa=0x%llx flags=0x%x)\n",
                                 global_rank, rk.device_id, s, p,
                                 static_cast<unsigned long long>(si.local_window_pa), si.flags);
                    teardown_shmem();
                    return false;
                }
                val = si.local_window_pa;
            }
            shmem_attn_addrs_.sig_val[s][p] = val;
            shmem_moe_addrs_.sig_val[s][p]  = val;
        }
    }
    if (barrier) barrier();
    shmem_active_ = true;
    if (global_rank == 0) {
        std::fprintf(stderr,
                     "axera axcl: 4-process AXSHMEM NeuLink initialized across %d ranks "
                     "(%zu MiB heap: %zu+%zu+4+%zu MiB sym buffers, %u/%u HW signals, 1-hop verified, 0 libaxccl)\n",
                     global_world, heap_bytes / (1024u * 1024u),
                     kShmemPartialBytes / (1024u * 1024u),
                     moe_partial_bytes / (1024u * 1024u),
                     mega_moe_pkt_bytes / (1024u * 1024u),
                     static_cast<unsigned>(kNeulinkNumSignals), kShmemTotalSignals);
        std::fflush(stderr);
    }
    return true;
#endif
}

bool mc_device_runtime::shmem_comm_overlap_ready() const {
    return kind_ == mc_backend_kind::AXCL && shmem_active_ && shmem_sig_ && sym_attn_partial_ &&
           api_ && api_->shmem_put_on_stream && api_->shmem_put_signal_on_stream &&
           api_->shmem_signal_update_on_stream && api_->shmem_signal_wait_on_stream;
}

bool mc_device_runtime::shmem_sp4_allgather_half_on_comm(
        int rank, int global_rank, int layer_idx, int half_idx, bool reset_odd_npu_sigs) {
    if (!shmem_comm_overlap_ready() || rank < 0 || rank >= (int) ranks_.size() ||
        global_rank < 0 || global_rank >= 4 || (half_idx != 0 && half_idx != 1)) {
        return false;
    }
    bind_thread(rank);
    void * st = ranks_[rank]->comm_stream;
    if (!st) return false;

    // 4-rank 1-hop ring pairs: R1 = (0<->1, 2<->3), R2 = (0<->3, 1<->2).
    static constexpr int kP01[4] = { 1, 0, 3, 2 };
    static constexpr int kP03[4] = { 3, 2, 1, 0 };
    static constexpr int32_t kSigSet = 0;  // AX_SHMEM_SIGNAL_SET
    static constexpr int32_t kCmpGe  = 0;  // AX_SHMEM_CMP_GE
    constexpr size_t kRowBytes   = 5120u * sizeof(uint16_t);
    constexpr size_t kHalfBytes  = 256u * kRowBytes;  // 2,621,440 B (sub0 or sub1)
    constexpr size_t kRankBytes  = 512u * kRowBytes;  // 5,242,880 B

    const int      p01  = kP01[global_rank];
    const int      p03  = kP03[global_rank];
    const uint32_t par  = static_cast<uint32_t>(layer_idx & 1);
    const uint32_t base = 8u + par * 4u;
    const uint32_t opp  = 8u + (1u - par) * 4u;
    const uint32_t s_r1 = base + (half_idx == 0 ? 0u : 2u);
    const uint32_t s_r2 = base + (half_idx == 0 ? 1u : 3u);

    uint8_t * sym = static_cast<uint8_t *>(sym_attn_partial_);
    auto slice_ptr = [&](int r_idx) -> void * {
        return sym + (size_t) r_idx * kRankBytes + (size_t) half_idx * kHalfBytes;
    };

    // Ready barrier with R1 peer before remote Put (guarantees peer finished prior layer/C2C KV).
    if (api_->shmem_signal_update_on_stream(shmem_sig_, s_r1, 1u, kSigSet, p01, st) != kAxclSucc ||
        api_->shmem_signal_wait_on_stream(shmem_sig_, s_r1, kCmpGe, 1u, st) != kAxclSucc) {
        return false;
    }
    // On sub0 (hidden inside sub1 NPU Attn), asynchronously reset opposite parity comm slots (opp..opp+3)
    // and NPU odd-parity slots (4..7) so subsequent moe_sp4 starts with clean zeroed odd signals.
    if (half_idx == 0) {
        for (uint32_t k = 0; k < 4u; ++k) {
            if (api_->shmem_signal_update_on_stream(shmem_sig_, opp + k, 0u, kSigSet, global_rank, st) != kAxclSucc) {
                return false;
            }
        }
        if (reset_odd_npu_sigs) {
            for (uint32_t k = 4u; k < 8u; ++k) {
                if (api_->shmem_signal_update_on_stream(shmem_sig_, k, 0u, kSigSet, global_rank, st) != kAxclSucc) {
                    return false;
                }
            }
        }
    }

    // Round 1 (2.5 MiB 1-hop exchange with p01)
    void * my_slice = slice_ptr(global_rank);
    if (api_->shmem_put_signal_on_stream(my_slice, my_slice, kHalfBytes, shmem_sig_, s_r1, 2u, kSigSet, p01, st) != kAxclSucc ||
        api_->shmem_signal_wait_on_stream(shmem_sig_, s_r1, kCmpGe, 2u, st) != kAxclSucc) {
        return false;
    }

    // Round 2 (2 x 2.5 MiB 1-hop exchange with p03)
    const int qa = (global_rank < 2) ? 0 : 2;
    const int qb = qa + 1;
    if (api_->shmem_signal_update_on_stream(shmem_sig_, s_r2, 1u, kSigSet, p03, st) != kAxclSucc ||
        api_->shmem_signal_wait_on_stream(shmem_sig_, s_r2, kCmpGe, 1u, st) != kAxclSucc ||
        api_->shmem_put_on_stream(slice_ptr(qa), slice_ptr(qa), kHalfBytes, p03, st) != kAxclSucc ||
        api_->shmem_put_signal_on_stream(slice_ptr(qb), slice_ptr(qb), kHalfBytes, shmem_sig_, s_r2, 2u, kSigSet, p03, st) != kAxclSucc ||
        api_->shmem_signal_wait_on_stream(shmem_sig_, s_r2, kCmpGe, 2u, st) != kAxclSucc) {
        return false;
    }
    return true;
}

bool mc_device_runtime::shmem_clear_all_signals() {
    if (kind_ != mc_backend_kind::AXCL || !shmem_active_ || !shmem_sig_ || !api_ || !api_->shmem_signal_clear_local) {
        return true;
    }
    return api_->shmem_signal_clear_local(shmem_sig_, 0u, kShmemTotalSignals) == kAxclSucc;
}

bool mc_device_runtime::clear_neulink_mega_signals() {
    if (kind_ != mc_backend_kind::AXCL || !shmem_active_ || !shmem_sig_ || !api_ || !api_->shmem_signal_clear_local) {
        return true;
    }
    return api_->shmem_signal_clear_local(shmem_sig_, kShmemMegaSigBase, kShmemMegaSigCount) == kAxclSucc;
}

void mc_device_runtime::shmem_dump_signals(int global_rank, const char * tag) const {
    if (kind_ != mc_backend_kind::AXCL || !shmem_active_ || !shmem_sig_ || !api_ || !api_->shmem_signal_read_local) {
        return;
    }
    uint16_t vals[kNeulinkNumSignals] = {};
    if (api_->shmem_signal_read_local(shmem_sig_, 0u, static_cast<uint32_t>(kNeulinkNumSignals), vals) == kAxclSucc) {
        std::fprintf(stderr,
                     "[dsv41-sig] r%d %s: [leg:%u,%u,%u,%u,%u,%u,%u,%u | v2:%u,%u,%u,%u,%u,%u | pf:%u,%u,%u,%u]\n",
                     global_rank, tag ? tag : "",
                     vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7],
                     vals[8], vals[9], vals[10], vals[11], vals[12], vals[13],
                     vals[14], vals[15], vals[16], vals[17]);
        std::fflush(stderr);
    }
}

bool mc_device_runtime::run_shm_allreduce_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t count, bool on_comm_stream) {
    auto & rk = *ranks_[rank];
    if (!rk.shm_ar.initialized()) {
        return false;
    }
    rk.ccl_shm_calls.fetch_add(1, std::memory_order_relaxed);
    if (ccl_trace_) {
        ccl_trace_(rank, "shm_allreduce", send_ptr, recv_ptr, count, on_comm_stream);
    }
    if (count == 0) {
        return true;
    }
    if (kind_ == mc_backend_kind::AXCL) {
        if (on_comm_stream) {
            if (!sync_comm(rank)) return false;
        } else {
            if (!sync(rank)) return false;
        }
    }
    const size_t chunk_cap = rk.shm_ar.max_elems();
    for (size_t off = 0; off < count; off += chunk_cap) {
        const size_t n_elem = std::min(chunk_cap, count - off);
        const size_t bytes  = n_elem * sizeof(uint16_t);
        const void * s_p    = static_cast<const uint8_t *>(send_ptr) + off * sizeof(uint16_t);
        void *       r_p    = static_cast<uint8_t *>(recv_ptr) + off * sizeof(uint16_t);
        if (!memcpy_d2h(rank, rk.shm_host_in.data(), s_p, bytes, /*async=*/false)) {
            return false;
        }
        if (!rk.shm_ar.all_reduce_sum_bf16(rk.shm_host_in.data(), rk.shm_host_out.data(), n_elem)) {
            return false;
        }
        if (!memcpy_h2d(rank, r_p, rk.shm_host_out.data(), bytes, /*async=*/false)) {
            return false;
        }
    }
    return true;
}

bool mc_device_runtime::ccl_allreduce_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t count, bool on_comm_stream) {
    if (rank < 0 || rank >= (int) ranks_.size()) return false;
    auto & rk = *ranks_[rank];

    if (ar_mode_ == ar_mode::SHM || rk.ccl_use_shm) {
        return run_shm_allreduce_bf16(rank, send_ptr, recv_ptr, count, on_comm_stream);
    }

    if (kind_ != mc_backend_kind::AXCL) {
        const void * ar_send = send_ptr;
        if (ccl_inplace_ && send_ptr && recv_ptr && send_ptr != recv_ptr && count > 0) {
            const size_t bytes = count * sizeof(uint16_t);
            rk.bytes_d2d.fetch_add(bytes, std::memory_order_relaxed);
            rk.ccl_d2d_stages.fetch_add(1, std::memory_order_relaxed);
            if (ccl_trace_) {
                ccl_trace_(rank, "memcpy_d2d", send_ptr, recv_ptr, count, on_comm_stream);
            }
            std::memcpy(recv_ptr, send_ptr, bytes);
            ar_send = recv_ptr;
        }
        rk.ccl_axccl_calls.fetch_add(1, std::memory_order_relaxed);
        if (ccl_trace_) {
            ccl_trace_(rank, (ar_send == recv_ptr) ? "ccl_allreduce_inplace" : "ccl_allreduce_outofplace",
                       ar_send, recv_ptr, count, on_comm_stream);
        }
        if (sim_ccl_status_ == 0) {
            if (!ccl_inplace_ && send_ptr && recv_ptr && send_ptr != recv_ptr && count > 0) {
                std::memcpy(recv_ptr, send_ptr, count * sizeof(uint16_t));
            }
            return true;
        }
        if (sim_ccl_status_ == AXERA_AXCCL_UNSUPPORTED_OP && ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
            rk.ccl_use_shm = true;
            return run_shm_allreduce_bf16(rank, send_ptr, recv_ptr, count, on_comm_stream);
        }
        return false;
    }

    // Hybrid size threshold: T<=64 decode/MTP uses pinned host AVX2 AR; T>=128 prefill uses hardware C2C.
    if (ccl_inproc_ && ccl_min_elems_ > 0 && count < ccl_min_elems_) {
        return false;
    }
    if (!rk.ccl_comm || !api_->ccl_allreduce) {
        if (ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
            rk.ccl_use_shm = true;
            return run_shm_allreduce_bf16(rank, send_ptr, recv_ptr, count, on_comm_stream);
        }
        return false;
    }

    bind_thread(rank);
    const bool use_ev_fence = !on_comm_stream && !ccl_inproc_ &&
                              rk.comm_stream != nullptr &&
                              rk.compute_done_event != nullptr &&
                              rk.comm_done_event != nullptr &&
                              api_->record_event != nullptr &&
                              api_->stream_wait_event != nullptr;
    void *     st           = (on_comm_stream || use_ev_fence) ? rk.comm_stream : rk.stream;
    if (use_ev_fence) {
        if (api_->record_event(rk.compute_done_event, rk.stream) != kAxclSucc ||
            api_->stream_wait_event(rk.comm_stream, rk.compute_done_event) != kAxclSucc) {
            return false;
        }
    }
    const size_t max_chunk = (ccl_max_chunk_elems_ > 0 && count > ccl_max_chunk_elems_) ? ccl_max_chunk_elems_ : count;
    const size_t step      = (max_chunk > 0) ? max_chunk : 1u;
    auto run_staged_chunk = [&](const void * s_p, void * r_p, size_t n_elem) -> bool {
        const size_t bytes = n_elem * sizeof(uint16_t);
        if (rk.ccl_stage_bytes < bytes) {
            if (rk.ccl_stage_ptr && api_->free_dev) {
                api_->free_dev(rk.ccl_stage_ptr);
                rk.ccl_stage_ptr   = nullptr;
                rk.ccl_stage_bytes = 0;
            }
            if (!api_->malloc_dev || api_->malloc_dev(&rk.ccl_stage_ptr, bytes, 0) != kAxclSucc || !rk.ccl_stage_ptr) {
                return false;
            }
            rk.ccl_stage_bytes = bytes;
        }
        if (api_->memcpy_async(rk.ccl_stage_ptr, s_p, bytes, kAxclMemcpyD2D, st) != kAxclSucc) return false;
        rk.ccl_axccl_calls.fetch_add(1, std::memory_order_relaxed);
        if (api_->ccl_allreduce(rk.ccl_stage_ptr, rk.ccl_stage_ptr, n_elem, 11, 0, rk.ccl_comm, st) != kAxclSucc) return false;
        if (api_->memcpy_async(r_p, rk.ccl_stage_ptr, bytes, kAxclMemcpyD2D, st) != kAxclSucc) return false;
        rk.bytes_d2d.fetch_add(bytes * 2u, std::memory_order_relaxed);
        rk.ccl_d2d_stages.fetch_add(2, std::memory_order_relaxed);
        return true;
    };
    for (size_t off = 0; off < count || (count == 0 && off == 0); off += step) {
        const size_t    n_elem = (count == 0) ? 0u : std::min(step, count - off);
        const uint8_t * s_p    = send_ptr ? (static_cast<const uint8_t *>(send_ptr) + off * sizeof(uint16_t)) : nullptr;
        uint8_t *       r_p    = recv_ptr ? (static_cast<uint8_t *>(recv_ptr) + off * sizeof(uint16_t)) : nullptr;
        if (off > 0 && rk.ccl_offset_unsupported && s_p && r_p && n_elem > 0) {
            if (!run_staged_chunk(s_p, r_p, n_elem)) return false;
            continue;
        }
        const void * ar_send = s_p;
        if (ccl_inplace_ && s_p && r_p && s_p != r_p && n_elem > 0) {
            const size_t bytes = n_elem * sizeof(uint16_t);
            rk.bytes_d2d.fetch_add(bytes, std::memory_order_relaxed);
            rk.ccl_d2d_stages.fetch_add(1, std::memory_order_relaxed);
            if (ccl_trace_) {
                ccl_trace_(rank, "memcpy_d2d", s_p, r_p, n_elem, on_comm_stream);
            }
            if (api_->memcpy_async(r_p, s_p, bytes, kAxclMemcpyD2D, st) != kAxclSucc) {
                return false;
            }
            ar_send = r_p;
        }
        // AX_CCL_DT_BF16 = 11, AX_CCL_OP_SUM = 0 in AXCL 3.x axccl.h
        rk.ccl_axccl_calls.fetch_add(1, std::memory_order_relaxed);
        if (ccl_trace_) {
            ccl_trace_(rank, (ar_send == r_p) ? "ccl_allreduce_inplace" : "ccl_allreduce_outofplace",
                       ar_send, r_p, n_elem, on_comm_stream);
        }
        int  rc     = kAxclSucc;
        bool all_ok = true;
        // Established ring enqueues asynchronously onto `st` in strict stream order (zero host sync_stream per layer).
        rc     = api_->ccl_allreduce(ar_send, r_p, n_elem, 11, 0, rk.ccl_comm, st);
        all_ok = (rc == kAxclSucc);
        if (!all_ok) {
            if (off > 0 && s_p && r_p && n_elem > 0) {
                rk.ccl_offset_unsupported = true;
                if (rank == 0) {
                    std::fprintf(stderr, "axera axcl: offset axCclAllReduce rc=0x%08x; switching chunked C2C to base-aligned D2D stage\n",
                                 static_cast<unsigned>(rc));
                }
                if (run_staged_chunk(ar_send, r_p, n_elem)) continue;
            }
            if (off == 0 && static_cast<uint32_t>(rc) == AXERA_AXCCL_UNSUPPORTED_OP &&
                ar_mode_ == ar_mode::AUTO && rk.shm_ar.initialized()) {
                rk.ccl_use_shm = true;
                if (rank == 0) {
                    std::fprintf(stderr, "axera axcl: axCclAllReduce(BF16) unsupported (0x%08x); switching to POSIX SHM AVX2 fallback\n",
                                 static_cast<unsigned>(AXERA_AXCCL_UNSUPPORTED_OP));
                }
                return run_shm_allreduce_bf16(rank, send_ptr, recv_ptr, count, on_comm_stream);
            }
            return false;
        }
        if (count == 0) break;
    }
    if (use_ev_fence) {
        if (api_->record_event(rk.comm_done_event, rk.comm_stream) != kAxclSucc ||
            api_->stream_wait_event(rk.stream, rk.comm_done_event) != kAxclSucc) {
            return false;
        }
    }
    return true;
}

bool mc_device_runtime::ccl_allgather_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t sendcount, bool on_comm_stream) {
    if (kind_ != mc_backend_kind::AXCL || !ranks_[rank]->ccl_comm || !api_->ccl_allgather) return true;
    bind_thread(rank);
    void * st = on_comm_stream ? ranks_[rank]->comm_stream : ranks_[rank]->stream;
    if (ccl_inproc_ && world_ > 1) {
        const int slot = inproc_ccl_barrier_enter();
        const int rc   = api_->ccl_allgather(send_ptr, recv_ptr, sendcount, 11, ranks_[rank]->ccl_comm, st);
        return inproc_ccl_barrier_exit(slot, rc == kAxclSucc);
    }
    return api_->ccl_allgather(send_ptr, recv_ptr, sendcount, 11, ranks_[rank]->ccl_comm, st) == kAxclSucc;
}

void * mc_device_runtime::alloc_pinned_host(size_t bytes) {
    const size_t aligned = ((bytes == 0 ? kAlignBytes : bytes) + kAlignBytes - 1) & ~(kAlignBytes - 1);
    if (!ranks_.empty()) {
        ranks_[0]->pinned_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    if (kind_ == mc_backend_kind::AXCL && api_ && api_->malloc_host) {
        void * ptr = nullptr;
        if (api_->malloc_host(&ptr, aligned) == kAxclSucc && ptr) {
            return ptr;
        }
    }
    return std::aligned_alloc(kAlignBytes, aligned);
}

void mc_device_runtime::free_pinned_host(void * ptr) {
    if (!ptr) return;
    if (kind_ == mc_backend_kind::AXCL && api_ && api_->free_host) {
        api_->free_host(ptr);
        return;
    }
    std::free(ptr);
}

bool mc_device_runtime::finalize_loaded_kernel(int rank, mc_kernel_handle & out) {
    const int32_t rc_ctx = api_->engine_create_ctx(out.model_id, &out.context_id);
    const int32_t rc_inf = (rc_ctx == kAxclSucc) ? api_->engine_get_io_info(out.model_id, &out.io_info) : rc_ctx;
    const int32_t rc_io  = (rc_inf == kAxclSucc) ? api_->engine_create_io(out.io_info, &out.io) : rc_inf;
    if (rc_io != kAxclSucc) {
        std::fprintf(stderr, "[axcl] ERROR: engine ctx/io setup failed rank=%d role='%s' rc=0x%08x\n",
                     rank, out.role.c_str(), static_cast<uint32_t>(rc_io));
        std::fflush(stderr);
        unload_kernel(out);
        return false;
    }
    const uint32_t nin  = api_->engine_num_inputs(out.io_info);
    const uint32_t nout = api_->engine_num_outputs(out.io_info);
    out.input_names.reserve(nin);
    out.input_bytes.reserve(nin);
    for (uint32_t i = 0; i < nin; ++i) {
        out.input_names.emplace_back(api_->engine_input_name(out.io_info, i));
        out.input_bytes.push_back(api_->engine_input_size(out.io_info, 0, i));
    }
    out.output_names.reserve(nout);
    out.output_bytes.reserve(nout);
    for (uint32_t i = 0; i < nout; ++i) {
        out.output_names.emplace_back(api_->engine_output_name(out.io_info, i));
        out.output_bytes.push_back(api_->engine_output_size(out.io_info, 0, i));
    }
    out.loaded = true;
    return true;
}

bool mc_device_runtime::load_kernel(int rank, const std::string & role, const std::string & axmodel_path, mc_kernel_handle & out) {
    out      = {};
    out.rank = rank;
    out.role = role;
    out.path = axmodel_path;

    if (kind_ == mc_backend_kind::HOST_SIM) {
        out.model_id   = (uint64_t(rank + 1) << 32) | uint64_t(std::hash<std::string>{}(role) & 0xffffffffu);
        out.context_id = 1;
        out.loaded     = true;
        return true;
    }

    bind_thread(rank);
    const int32_t rc_ld = api_->engine_load_file(axmodel_path.c_str(), &out.model_id);
    if (rc_ld != kAxclSucc) {
        std::fprintf(stderr, "[axcl] ERROR: engine_load_file failed rank=%d role='%s' path='%s' rc=0x%08x\n",
                     rank, role.c_str(), axmodel_path.c_str(), static_cast<uint32_t>(rc_ld));
        std::fflush(stderr);
        return false;
    }
    return finalize_loaded_kernel(rank, out);
}

bool mc_device_runtime::load_kernel_from_mem(int                 rank,
                                             const std::string & role,
                                             const std::string & label_path,
                                             const void *        blob,
                                             size_t              bytes,
                                             bool                neulink_fused,
                                             mc_kernel_handle &  out) {
    out               = {};
    out.rank          = rank;
    out.role          = role;
    out.path          = label_path;
    out.neulink_fused = neulink_fused;

    if (!blob || bytes == 0) {
        return false;
    }
    if (kind_ == mc_backend_kind::HOST_SIM) {
        out.model_id   = (uint64_t(rank + 1) << 32) | uint64_t(std::hash<std::string>{}(role) & 0xffffffffu);
        out.context_id = 1;
        out.loaded     = true;
        return true;
    }

    if (!api_->engine_load_host_mem) {
        std::fprintf(stderr, "[axcl] ERROR: axclrtEngineLoadFromHostMem symbol unavailable\n");
        std::fflush(stderr);
        return false;
    }
    bind_thread(rank);
    const int32_t rc_ld = api_->engine_load_host_mem(blob, static_cast<uint64_t>(bytes), &out.model_id);
    if (rc_ld != kAxclSucc) {
        std::fprintf(stderr, "[axcl] ERROR: engine_load_host_mem failed rank=%d role='%s' path='%s' rc=0x%08x\n",
                     rank, role.c_str(), label_path.c_str(), static_cast<uint32_t>(rc_ld));
        std::fflush(stderr);
        return false;
    }
    return finalize_loaded_kernel(rank, out);
}

void mc_device_runtime::unload_kernel(mc_kernel_handle & h) {
    if (!h.loaded && h.model_id == 0) {
        return;
    }
    if (kind_ == mc_backend_kind::AXCL && api_) {
        bind_thread(h.rank);
        if (h.io) {
            api_->engine_destroy_io(h.io);
        }
        if (h.io_info) {
            api_->engine_destroy_io_info(h.io_info);
        }
        if (h.model_id) {
            api_->engine_unload(h.model_id);
        }
    }
    h = {};
}

bool mc_device_runtime::execute(const mc_kernel_handle &          h,
                                uint32_t                          group,
                                const std::vector<mc_io_tensor> & inputs,
                                const std::vector<mc_io_tensor> & outputs,
                                bool                              async) {
    return execute_raw(h, group, inputs.data(), inputs.size(), outputs.data(), outputs.size(), async);
}

bool mc_device_runtime::execute_raw(const mc_kernel_handle & h,
                                    uint32_t                 group,
                                    const mc_io_tensor *     inputs,
                                    size_t                   n_inputs,
                                    const mc_io_tensor *     outputs,
                                    size_t                   n_outputs,
                                    bool                     async) {
    auto & rk = *ranks_[h.rank];
    rk.exec_calls.fetch_add(1, std::memory_order_relaxed);
    if (async) rk.async_exec_calls.fetch_add(1, std::memory_order_relaxed);

    bool ok = true;
    if (kind_ == mc_backend_kind::HOST_SIM) {
        if (sim_exec_) {
            std::vector<mc_io_tensor> iv(inputs, inputs + n_inputs);
            std::vector<mc_io_tensor> ov(outputs, outputs + n_outputs);
            ok = sim_exec_(h, group, iv, ov);
        } else if (n_inputs > 0 && n_outputs > 0 && inputs[0].ptr && outputs[0].ptr && outputs[0].ptr != inputs[0].ptr) {
            std::memcpy(outputs[0].ptr, inputs[0].ptr, std::min(inputs[0].bytes, outputs[0].bytes));
        }
    } else {
        bind_thread(h.rank);
        // AXCL 3.4.0 verified: axShmemMalloc returns RT Token-VAs, so opt-in GGML_AXERA_NEULINK_EXEC_V2=1
        // routes 4-chip NeuLink models through ExecuteAsyncV2 (zero SetIO + zero event fence: -3.31ms/40L).
        static const bool allow_neulink_v2 = []() {
            const char * v = std::getenv("GGML_AXERA_NEULINK_EXEC_V2");
            return v && v[0] != 0 && v[0] != 48;
        }();
        bool use_legacy_ordered = !allow_neulink_v2 && h.neulink_fused;
        if (!allow_neulink_v2 && !use_legacy_ordered && shmem_active_) {
            for (size_t i = 0; i < n_inputs; ++i) {
                if (is_shmem_ptr(inputs[i].ptr)) {
                    use_legacy_ordered = true;
                    break;
                }
            }
            if (!use_legacy_ordered) {
                for (size_t i = 0; i < n_outputs; ++i) {
                    if (is_shmem_ptr(outputs[i].ptr)) {
                        use_legacy_ordered = true;
                        break;
                    }
                }
            }
        }
        if (async && !use_legacy_ordered && api_->engine_exec_async_v2) {
            thread_local std::vector<axcl_v2_io_buf> v2_in;
            thread_local std::vector<axcl_v2_io_buf> v2_out;
            v2_in.assign(n_inputs, axcl_v2_io_buf{});
            for (size_t i = 0; i < n_inputs; ++i) {
                v2_in[i].phy_addr = 0;
                v2_in[i].vir_addr = inputs[i].ptr;
                v2_in[i].n_size   = inputs[i].bytes;
            }
            v2_out.assign(n_outputs, axcl_v2_io_buf{});
            for (size_t i = 0; i < n_outputs; ++i) {
                v2_out[i].phy_addr = 0;
                v2_out[i].vir_addr = outputs[i].ptr;
                v2_out[i].n_size   = outputs[i].bytes;
            }
            axcl_v2_io_t io_v2{};
            io_v2.p_inputs      = v2_in.data();
            io_v2.n_input_size  = (uint32_t) n_inputs;
            io_v2.p_outputs     = v2_out.data();
            io_v2.n_output_size = (uint32_t) n_outputs;
            io_v2.n_batch_size  = 0;
            int32_t rc = kAxclSucc;
            for (int tries = 0; tries < 200000; ++tries) {
                rc = api_->engine_exec_async_v2(h.model_id, h.context_id, group, &io_v2, rk.stream);
                if (static_cast<uint32_t>(rc) != kAxclTaskBusy) break;
                if (tries < 200) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ok = (rc == kAxclSucc);
            if (!ok) {
                std::fprintf(stderr,
                             "[axcl] ERROR: engine_exec_async_v2 failed rank=%d role='%s' group=%u n_in=%zu n_out=%zu rc=0x%08x\n",
                             h.rank, h.role.c_str(), group, n_inputs, n_outputs, static_cast<uint32_t>(rc));
                std::fflush(stderr);
            }
        } else {
            for (uint32_t i = 0; i < (uint32_t) n_inputs; ++i) {
                const int32_t rc_in = api_->engine_set_in(h.io, i, inputs[i].ptr, inputs[i].bytes);
                if (rc_in != kAxclSucc) {
                    std::fprintf(stderr, "[axcl] ERROR: engine_set_in[%u] failed rank=%d role='%s' bytes=%zu rc=0x%08x\n",
                                 i, h.rank, h.role.c_str(), inputs[i].bytes, static_cast<uint32_t>(rc_in));
                    std::fflush(stderr);
                    return false;
                }
            }
            for (uint32_t i = 0; i < (uint32_t) n_outputs; ++i) {
                const int32_t rc_out = api_->engine_set_out(h.io, i, outputs[i].ptr, outputs[i].bytes);
                if (rc_out != kAxclSucc) {
                    std::fprintf(stderr, "[axcl] ERROR: engine_set_out[%u] failed rank=%d role='%s' bytes=%zu rc=0x%08x\n",
                                 i, h.rank, h.role.c_str(), outputs[i].bytes, static_cast<uint32_t>(rc_out));
                    std::fflush(stderr);
                    return false;
                }
            }
            int32_t rc = kAxclSucc;
            for (int tries = 0; tries < 200000; ++tries) {
                rc = async
                    ? api_->engine_exec_async(h.model_id, h.context_id, group, h.io, rk.stream)
                    : api_->engine_exec(h.model_id, h.context_id, group, h.io);
                if (static_cast<uint32_t>(rc) != kAxclTaskBusy) break;
                if (tries < 200) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ok = (rc == kAxclSucc);
            if (!ok) {
                std::fprintf(stderr,
                             "[axcl] ERROR: engine_exec(%s) failed rank=%d role='%s' group=%u n_in=%zu n_out=%zu rc=0x%08x\n",
                             async ? "async" : "sync", h.rank, h.role.c_str(), group, n_inputs, n_outputs,
                             static_cast<uint32_t>(rc));
                std::fflush(stderr);
            } else if (async && use_legacy_ordered && rk.neulink_order_event &&
                       api_->record_event && api_->stream_wait_event) {
                if (api_->record_event(rk.neulink_order_event, rk.stream) != kAxclSucc ||
                    api_->stream_wait_event(rk.stream, rk.neulink_order_event) != kAxclSucc) {
                    std::fprintf(stderr, "[axcl] ERROR: neulink order event fence failed rank=%d role='%s'\n",
                                 h.rank, h.role.c_str());
                    std::fflush(stderr);
                    ok = false;
                }
            }
        }
    }

    if (ok && async && stream_watermark_ > 0 &&
        rk.pending_ops.fetch_add(1, std::memory_order_relaxed) + 1 >= stream_watermark_) {
        rk.watermark_syncs.fetch_add(1, std::memory_order_relaxed);
        ok = sync(h.rank);
    }
    return ok;
}

bool mc_device_runtime::sync(int rank) {
    auto & rk = *ranks_[rank];
    rk.pending_ops.store(0, std::memory_order_relaxed);
    rk.sync_calls.fetch_add(1, std::memory_order_relaxed);
    if (kind_ != mc_backend_kind::AXCL) {
        return true;
    }
    bind_thread(rank);
    return api_->sync_stream(rk.stream) == kAxclSucc;
}

bool mc_device_runtime::sync_all() {
    if (ranks_.empty()) return true;
    bool ok = true;
    for (int r = 0; r < (int) ranks_.size(); ++r) {
        ok = sync(r) && ok;
    }
    return ok;
}

mc_rank_stats mc_device_runtime::stats(int rank) const {
    mc_rank_stats s;
    s.exec_calls       = ranks_[rank]->exec_calls.load(std::memory_order_relaxed);
    s.async_exec_calls = ranks_[rank]->async_exec_calls.load(std::memory_order_relaxed);
    s.sync_calls       = ranks_[rank]->sync_calls.load(std::memory_order_relaxed);
    s.watermark_syncs  = ranks_[rank]->watermark_syncs.load(std::memory_order_relaxed);
    s.bytes_h2d        = ranks_[rank]->bytes_h2d.load(std::memory_order_relaxed);
    s.bytes_dma_h2d    = ranks_[rank]->bytes_dma_h2d.load(std::memory_order_relaxed);
    s.bytes_d2h        = ranks_[rank]->bytes_d2h.load(std::memory_order_relaxed);
    s.bytes_d2d        = ranks_[rank]->bytes_d2d.load(std::memory_order_relaxed);
    s.event_waits      = ranks_[rank]->event_waits.load(std::memory_order_relaxed);
    s.pinned_allocs    = ranks_[rank]->pinned_allocs.load(std::memory_order_relaxed);
    s.ccl_axccl_calls  = ranks_[rank]->ccl_axccl_calls.load(std::memory_order_relaxed);
    s.ccl_shm_calls    = ranks_[rank]->ccl_shm_calls.load(std::memory_order_relaxed);
    s.ccl_d2d_stages   = ranks_[rank]->ccl_d2d_stages.load(std::memory_order_relaxed);
    return s;
}

}  // namespace axera

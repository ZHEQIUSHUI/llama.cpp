// M1.5 Multi-Chip Device Runtime (AXCL dynamic ABI + HOST_SIM backend).
// Single-chip (world == 1) continues to use AX_ENGINE directly with zero overhead.
#pragma once

#include "comm.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace axera {

enum class mc_backend_kind {
    HOST_SIM = 0,  // Host-side simulation (aligned buffers + deterministic hook)
    AXCL     = 1,  // Real multi-chip Axera AXCL runtime (dlopen libaxcl_rt.so)
};

const char * mc_backend_name(mc_backend_kind kind);

struct mc_buffer {
    int    rank  = 0;
    void * ptr   = nullptr;
    size_t bytes = 0;
};

struct mc_io_tensor {
    void *   ptr   = nullptr;
    uint64_t bytes = 0;
};

struct mc_kernel_handle {
    int                      rank          = 0;
    std::string              role;
    std::string              path;
    uint64_t                 model_id      = 0;
    uint64_t                 context_id    = 0;
    void *                   io_info       = nullptr;
    void *                   io            = nullptr;
    std::vector<std::string> input_names;
    std::vector<uint64_t>    input_bytes;
    std::vector<std::string> output_names;
    std::vector<uint64_t>    output_bytes;
    bool                     loaded        = false;
    bool                     neulink_fused = false;
};

// 18 NeuLink hardware signal slots: 0..7 legacy even/odd, 8..13 Verify/MoE v2_*, 14..17 Prefill pf_ag1_*.
static constexpr int kNeulinkNumSignals = 18;

// Runtime address table used for in-RAM SET_IMM + SIG_IMM patching of NeuLink-fused .axmodel templates.
struct neulink_patch_addrs {
    uint64_t buf_pa_div32[4]                = {};  // [peer]: legacy attn/moe partial PA >> 5
    uint64_t sig_val[kNeulinkNumSignals][4] = {};  // [sig_idx][peer]: hwSlot (self) or localWindowPa (peer)
    uint64_t mega_attn_pkt_pa_div32[4]      = {};  // [peer]: sym_mega_attn_pkt_ PA >> 5 (attn_u8/bf16/fp32/i32)
    uint64_t mega_moe_pkt_pa_div32[4]       = {};  // [peer]: sym_mega_moe_pkt_  PA >> 5 (moe_x/moe_i32)
    uint64_t mega_sync_buf_pa_div32[4]      = {};  // [peer]: sym_mega_sync_buf_ PA >> 5 (sync_buf)
};

// Pure-C++ in-RAM SET_IMM + SIG_IMM patcher for NeuLink-fused .axmodel templates (SDK-free, host-testable).
// SET_IMM: `<offset_bytes> <hex> # <res_name> peer=<0..3> gpr=<g> hi=<0|1>` -> writes 32-bit LE imm.
// SIG_IMM: `SIG_IMM <offset_bytes> <delta>` [# comment] -> writes 16-bit LE uint16_t(sig_base + delta)
//          into bits 48:63 (bytes +6..+7) of Instruction_fields_sync_neulink.
bool patch_neulink_axmodel_blob(std::vector<uint8_t> &      blob,
                                const std::string &         patch_table_text,
                                int                         rank,
                                const neulink_patch_addrs & addrs,
                                int                         expected_sites = 36,
                                const neulink_patch_addrs * addrs_moe      = nullptr,
                                uint16_t                    sig_base       = 0);

// Pure-C++ 1-hop C2C ring discovery from a symmetric world x world 1-hop adjacency matrix.
// Finds a Hamiltonian cycle `out_ring` starting at device 0 (prefers identity {0..world-1} if valid).
bool discover_1hop_c2c_ring(const uint8_t * adj_matrix, int world, std::vector<int32_t> & out_ring);

// Per-device startup PCIe link & H2D bandwidth probe record (zero hot-path cost, ΔCMM = 0 B).
struct mc_hw_probe_info {
    int32_t  dev_id             = -1;
    uint32_t pcie_domain        = 0;
    uint32_t pcie_bus           = 0;
    uint32_t pcie_dev           = 0;
    uint32_t pcie_func          = 0;
    uint32_t pcie_cur_speed_mts = 0;  // MT/s (e.g., 16000 = 16.0 GT/s)
    uint32_t pcie_max_speed_mts = 0;
    uint32_t pcie_cur_width     = 0;  // lanes (e.g., 4 = x4)
    uint32_t pcie_max_width     = 0;
    double   h2d_mbps           = 0.0;
    uint8_t  pcie_info_ok       = 0;
    uint8_t  bw_probe_ok        = 0;
    double   probe_ms           = 0.0;
};

struct mc_hw_health_report {
    bool                 c2c_ring_ok       = false;
    bool                 c2c_adj_symmetric = true;
    bool                 pcie_degraded_any = false;
    double               h2d_mean_mbps     = 0.0;
    double               h2d_min_mbps      = 0.0;
    double               h2d_max_mbps      = 0.0;
    std::vector<int32_t> ring_order;
    std::vector<int32_t> degraded_devs;
    std::string          warning_summary;
};

// Pure SDK-free evaluator for 1-hop C2C ring symmetry + per-slot PCIe health (<50% peer mean or link downgrade).
mc_hw_health_report evaluate_hw_health_and_topology(const uint8_t *          adj_matrix,
                                                    int                      world,
                                                    const mc_hw_probe_info * dev_info);

using mc_sim_exec_fn = std::function<bool(
    const mc_kernel_handle &               k,
    uint32_t                               group,
    const std::vector<mc_io_tensor> &      inputs,
    const std::vector<mc_io_tensor> &      outputs)>;

using mc_ccl_trace_fn = std::function<void(
    int          rank,
    const char * op,
    const void * src,
    void *       dst,
    size_t       count,
    bool         on_comm_stream)>;

struct mc_rank_stats {
    uint64_t exec_calls       = 0;
    uint64_t async_exec_calls = 0;
    uint64_t sync_calls       = 0;
    uint64_t watermark_syncs  = 0;
    uint64_t bytes_h2d        = 0;
    uint64_t bytes_dma_h2d    = 0;
    uint64_t bytes_d2h        = 0;
    uint64_t bytes_d2d        = 0;
    uint64_t event_waits      = 0;
    uint64_t pinned_allocs    = 0;
    uint64_t ccl_axccl_calls  = 0;
    uint64_t ccl_shm_calls    = 0;
    uint64_t ccl_d2d_stages   = 0;
};

class mc_device_runtime {
  public:
    mc_device_runtime();
    ~mc_device_runtime();

    mc_device_runtime(const mc_device_runtime &)             = delete;
    mc_device_runtime & operator=(const mc_device_runtime &) = delete;

    // Initialize runtime for `world` ranks. If `prefer_axcl` is true and libaxcl_rt.so
    // provides >= world devices, uses AXCL; otherwise falls back to HOST_SIM.
    bool init(int world, bool prefer_axcl = true, const std::vector<int32_t> & device_ids = {});
    void finalize();

    mc_backend_kind kind() const { return kind_; }
    int             world() const { return world_; }
    bool            initialized() const { return initialized_; }

    // Bind calling worker thread to rank's AXCL context (no-op in HOST_SIM).
    bool bind_thread(int rank) const;

    // Per-rank device memory management (128-byte aligned in both backends).
    mc_buffer alloc(int rank, size_t bytes);
    void      free(mc_buffer & buf);
    // Translate an AXCL device token VA to its real 32B-aligned CMM physical address
    // (HOST_SIM returns the raw pointer value) and pack a U32[2] descriptor base in CMM.
    uint64_t  get_dev_pa(int rank, const void * dev_ptr) const;
    mc_buffer alloc_u64_addr_u32(int rank, const void * target_dev_ptr);

    bool memcpy_h2d(int rank, void * dst_dev, const void * src_host, size_t bytes, bool async = false);
    bool memcpy_d2h(int rank, void * dst_host, const void * src_dev, size_t bytes, bool async = false);
    bool memcpy_d2d(int rank, void * dst_dev, const void * src_dev, size_t bytes, bool async = false);
    // Dedicated DMA copy stream + device-side event (0 host blocking between dma_stream and compute stream).
    bool   memcpy_h2d_dma(int rank, void * dst_dev, const void * src_host, size_t bytes);
    bool   sync_dma(int rank);
    bool   record_dma_event(int rank);
    bool   wait_dma_event_on_compute(int rank);

    // S4b: Dedicated comm stream + events for dual-stream long-prefill wave compute/AXCCL overlap.
    void * comm_stream_handle(int rank) const { return ranks_[rank]->comm_stream; }
    bool   record_compute_event(int rank);
    bool   wait_compute_on_comm(int rank);
    bool   record_compute_event2(int rank);
    bool   wait_compute_on_comm2(int rank);
    static constexpr int kOverlapEventRing = 40;
    int    overlap_event_ring_size(int rank) const;
    bool   record_compute_event_slot(int rank, int slot);
    bool   wait_compute_on_comm_slot(int rank, int slot);
    bool   record_compute_event2_slot(int rank, int slot);
    bool   wait_compute_on_comm2_slot(int rank, int slot);
    bool   record_comm_event_slot(int rank, int slot);
    bool   wait_comm_on_compute_slot(int rank, int slot);
    bool   record_comm_event(int rank);
    bool   wait_comm_on_compute(int rank);
    bool   record_compute_chunk_event(int rank, int chunk_idx);
    bool   wait_compute_chunk_on_comm(int rank, int chunk_idx);
    bool   sync_comm(int rank);

    // Multi-process 1-device/rank AXCCL C2C helpers with GGML_AXERA_AR_MODE=auto|axccl|shm fallback.
    // On PIX non-C2C topologies where axCclAllReduce returns 0x80305b04, AUTO transparently latches
    // into POSIX SHM AVX2 FP32-acc BF16 AllReduce with zero overhead on C2C boards where AXCCL succeeds.
    void    set_ar_mode(ar_mode mode) { ar_mode_ = mode; }
    ar_mode configured_ar_mode() const { return ar_mode_; }
    bool    using_shm_ar(int rank) const;
    void    set_sim_ccl_status(uint32_t status_code) { sim_ccl_status_ = status_code; }
    // AXCL 3.1.0 2-hop C2C ring requires in-place axCclAllReduce(recv, recv, ...);
    // stage send->recv via async D2D on the same stream when send != recv (GGML_AXERA_CCL_INPLACE=1|0).
    void    set_ccl_inplace(bool enabled) { ccl_inplace_ = enabled; }
    bool    ccl_inplace() const { return ccl_inplace_; }
    void    set_ccl_trace(mc_ccl_trace_fn fn) { ccl_trace_ = std::move(fn); }

    bool   init_ccl_mp(int rank, int world, const std::string & root_file);
    bool   init_ccl_mp_from_root(int global_rank, int global_world, uint8_t root_buf[4096],
                                 const std::function<void()> & barrier);
    bool   init_ccl_inproc();

    // 4-process AXSHMEM symmetric heap + NeuLink signal domain (strictly mutually exclusive with libaxccl.so).
    // Dynamically dlopens libaxshmem.so (0 link-time dependency). Also attaches POSIX SHM AllReduce fallback
    // for unfused / odd-parity ops without ever loading libaxccl.so.
    static constexpr size_t kShmemHeapBytes             = 144ULL * 1024ULL * 1024ULL;
    static constexpr size_t kShmemHeapBytesT8192        = 224ULL * 1024ULL * 1024ULL;
    static constexpr size_t kShmemHeapBytesT16384       = 384ULL * 1024ULL * 1024ULL;
    static constexpr size_t kShmemPartialBytes          = 24u * 1024u * 1024u;
    static constexpr size_t kShmemMoePartialBytes       = 44u * 1024u * 1024u;
    static constexpr size_t kShmemMoePartialBytesT8192  = 84u * 1024u * 1024u;
    static constexpr size_t kShmemMoePartialBytesT16384 = 164ULL * 1024ULL * 1024ULL;
    static bool probe_shmem_1hop_peers(int32_t                       dev_id,
                                       int                           world,
                                       uint8_t                       uid_buf[128],
                                       const std::function<void()> & barrier,
                                       uint8_t                       out_row[4],
                                       mc_hw_probe_info *            out_hw = nullptr);
    bool init_shmem_mp_from_uid(int                           global_rank,
                                int                           global_world,
                                uint8_t                       uid_buf[128],
                                const std::string &           shm_ar_name,
                                const std::function<void()> & barrier);
    static constexpr size_t   kShmemMegaAttnPktBytes      = 4ULL * 1024ULL * 1024ULL;
    static constexpr size_t   kShmemMegaMoePktBytes       = 44ULL * 1024ULL * 1024ULL;
    static constexpr size_t   kShmemMegaMoePktBytesT8192  = 84ULL * 1024ULL * 1024ULL;
    static constexpr size_t   kShmemMegaMoePktBytesT16384 = 164ULL * 1024ULL * 1024ULL;
    static constexpr size_t   kShmemMegaSyncBufBytes      = 4ULL * 1024ULL;
    static constexpr uint32_t kShmemTotalSignals     = 24u;
    static constexpr uint32_t kShmemMegaSigBase      = 8u;
    static constexpr uint32_t kShmemMegaSigCount     = 10u;

    bool   shmem_active() const { return shmem_active_; }
    void * shmem_attn_partial() const { return sym_attn_partial_; }
    void * shmem_moe_partial() const { return sym_moe_partial_; }
    size_t shmem_heap_bytes() const { return shmem_active_ ? sym_heap_bytes_ : 0; }
    size_t shmem_partial_bytes() const { return sym_partial_bytes_; }
    size_t shmem_moe_partial_bytes() const { return sym_moe_partial_ ? sym_moe_partial_bytes_ : 0; }
    void * shmem_mega_attn_pkt() const { return sym_mega_attn_pkt_; }
    void * shmem_mega_moe_pkt() const { return sym_mega_moe_pkt_; }
    void * shmem_mega_sync_buf() const { return sym_mega_sync_buf_; }
    size_t shmem_mega_attn_pkt_bytes() const { return sym_mega_attn_pkt_ ? kShmemMegaAttnPktBytes : 0; }
    size_t shmem_mega_moe_pkt_bytes() const { return sym_mega_moe_pkt_ ? sym_mega_moe_pkt_bytes_ : 0; }
    size_t shmem_mega_sync_buf_bytes() const { return sym_mega_sync_buf_ ? kShmemMegaSyncBufBytes : 0; }
    bool   is_shmem_ptr(const void * ptr) const;
    const neulink_patch_addrs & shmem_patch_addrs(bool is_moe_slot) const {
        return is_moe_slot ? shmem_moe_addrs_ : shmem_attn_addrs_;
    }
    // Hardware C2C DMA half-AllGather on comm_stream (overlaps sub0 AG with sub1 NPU Attn).
    bool shmem_comm_overlap_ready() const;
    bool shmem_sp4_allgather_half_on_comm(int rank, int global_rank, int layer_idx, int half_idx, bool reset_odd_npu_sigs);
    bool shmem_clear_all_signals();
    bool clear_neulink_mega_signals();
    void shmem_dump_signals(int global_rank, const char * tag) const;

    void   set_ccl_min_elems(size_t n) { ccl_min_elems_ = n; }
    bool   register_ccl_buffer(int rank, void * ptr, size_t bytes);
    bool   ccl_allreduce_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t count, bool on_comm_stream = false);
    bool   ccl_allgather_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t sendcount, bool on_comm_stream = false);

    // Pinned host memory for true async DMA H2D (axclrtMallocHost on AXCL, 128B aligned on HOST_SIM).
    void * alloc_pinned_host(size_t bytes);
    void   free_pinned_host(void * ptr);

    // Load an .axmodel on `rank` (in HOST_SIM, registers metadata without requiring the file).
    bool load_kernel(int rank, const std::string & role, const std::string & axmodel_path, mc_kernel_handle & out);
    // Load an in-RAM patched .axmodel via axclrtEngineLoadFromHostMem (for NeuLink-fused templates).
    bool load_kernel_from_mem(int                 rank,
                              const std::string & role,
                              const std::string & label_path,
                              const void *        blob,
                              size_t              bytes,
                              bool                neulink_fused,
                              mc_kernel_handle &  out);
    void unload_kernel(mc_kernel_handle & h);

    // Execute kernel on `rank` (async submits to rank's stream).
    bool execute(const mc_kernel_handle &          h,
                 uint32_t                          group,
                 const std::vector<mc_io_tensor> & inputs,
                 const std::vector<mc_io_tensor> & outputs,
                 bool                              async = false);

    // Zero-allocation hot-path execute accepting stack-allocated mc_io_tensor spans.
    bool execute_raw(const mc_kernel_handle & h,
                     uint32_t                 group,
                     const mc_io_tensor *     inputs,
                     size_t                   n_inputs,
                     const mc_io_tensor *     outputs,
                     size_t                   n_outputs,
                     bool                     async = false);

    bool sync(int rank);
    bool sync_all();

    // Watermark-paced async stream guard: auto-syncs only when pending ops reach `watermark`
    // (default 240; 0 disables) so a 40-layer step (~164 ops) runs with 0 mid-step host barriers
    // while preventing AXCL stream ring-buffer overflow (`Task enqueue failed`).
    void     set_stream_watermark(uint32_t watermark) { stream_watermark_ = watermark; }
    uint32_t stream_watermark() const { return stream_watermark_; }
    void *   stream_handle(int rank) const { return ranks_[rank]->stream; }

    void          set_sim_executor(mc_sim_exec_fn fn) { sim_exec_ = std::move(fn); }
    mc_rank_stats stats(int rank) const;

  private:
    struct axcl_api;
    struct rank_ctx {
        int32_t               device_id  = 0;
        void *                context    = nullptr;
        void *                stream     = nullptr;
        void *                dma_stream         = nullptr;
        void *                comm_stream        = nullptr;
        void *                dma_done_event      = nullptr;
        void *                compute_done_event  = nullptr;
        void *                compute_done_event2 = nullptr;
        void *                comm_done_event     = nullptr;
        int                   overlap_ring_size = 0;
        void *                compute_done_ring[kOverlapEventRing]  = {};
        void *                compute_done_ring2[kOverlapEventRing] = {};
        void *                comm_done_ring[kOverlapEventRing]     = {};
        void *                neulink_order_event = nullptr;
        void *                ccl_comm            = nullptr;
        bool                  ccl_use_shm            = false;
        bool                  ccl_offset_unsupported = false;
        void *                ccl_stage_ptr          = nullptr;
        size_t                ccl_stage_bytes        = 0;
        posix_shm_allreduce   shm_ar;
        std::vector<uint16_t> shm_host_in;
        std::vector<uint16_t> shm_host_out;
        std::vector<void *>   ccl_regs;
        std::atomic<uint32_t> pending_ops{0};
        std::atomic<uint64_t> exec_calls{0};
        std::atomic<uint64_t> async_exec_calls{0};
        std::atomic<uint64_t> sync_calls{0};
        std::atomic<uint64_t> watermark_syncs{0};
        std::atomic<uint64_t> bytes_h2d{0};
        std::atomic<uint64_t> bytes_dma_h2d{0};
        std::atomic<uint64_t> bytes_d2h{0};
        std::atomic<uint64_t> bytes_d2d{0};
        std::atomic<uint64_t> event_waits{0};
        std::atomic<uint64_t> pinned_allocs{0};
        std::atomic<uint64_t> ccl_axccl_calls{0};
        std::atomic<uint64_t> ccl_shm_calls{0};
        std::atomic<uint64_t> ccl_d2d_stages{0};
    };

    bool load_axcl_symbols();
    bool finalize_loaded_kernel(int rank, mc_kernel_handle & out);
    void teardown_shmem();
    void destroy_rank(rank_ctx & r, bool reset_dev);
    bool memcpy_impl(int rank, void * dst, const void * src, size_t bytes, bool async, int dir,
                     std::atomic<uint64_t> rank_ctx::* counter);
    bool record_ev(int rank, void * ev, void * stream);
    bool wait_ev(int rank, void * wait_stream, void * ev, void * fallback_stream);
    bool run_shm_allreduce_bf16(int rank, const void * send_ptr, void * recv_ptr, size_t count, bool on_comm_stream);
    int  inproc_ccl_barrier_enter();
    bool inproc_ccl_barrier_exit(int slot, bool local_ok);

    mc_backend_kind             kind_             = mc_backend_kind::HOST_SIM;
    int                         world_            = 1;
    bool                        initialized_      = false;
    uint32_t                    stream_watermark_ = 240;
    ar_mode                     ar_mode_          = ar_mode::AUTO;
    bool                        ccl_inplace_          = true;
    bool                        ccl_inproc_           = false;
    std::atomic<int>            ccl_bar_in_arrived_{0};
    std::atomic<int>            ccl_bar_in_gen_{0};
    std::atomic<int>            ccl_bar_out_arrived_{0};
    std::atomic<int>            ccl_bar_out_gen_{0};
    std::atomic<bool>           ccl_epoch_ok_[2]      = { true, true };
    size_t                      ccl_max_chunk_elems_  = 0u;
    size_t                      ccl_min_elems_        = 1310720u; // T>=256 (2.5 MB): hardware C2C beats host PCIe; T<=64 uses fast host pinned AVX2
    uint32_t                    sim_ccl_status_       = 0;
    void *                      dl_handle_        = nullptr;
    std::unique_ptr<axcl_api>   api_;
    bool                        shmem_active_      = false;
    void *                      shmem_sig_         = nullptr;
    void *                      sym_attn_partial_  = nullptr;
    void *                      sym_moe_partial_   = nullptr;
    void *                      sym_mega_attn_pkt_ = nullptr;
    void *                      sym_mega_moe_pkt_  = nullptr;
    void *                      sym_mega_sync_buf_      = nullptr;
    size_t                      sym_heap_bytes_         = 0;
    size_t                      sym_partial_bytes_      = 0;
    size_t                      sym_moe_partial_bytes_  = 0;
    size_t                      sym_mega_moe_pkt_bytes_ = 0;
    neulink_patch_addrs         shmem_attn_addrs_{};
    neulink_patch_addrs         shmem_moe_addrs_{};
    std::vector<std::unique_ptr<rank_ctx>> ranks_;
    mc_sim_exec_fn              sim_exec_;
    mc_ccl_trace_fn             ccl_trace_;
};

}  // namespace axera

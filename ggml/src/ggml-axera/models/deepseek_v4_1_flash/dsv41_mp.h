#pragma once

#include "dsv41_engine.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace axera {

constexpr int DSV41_MP_MAX_RANKS           = 4;
constexpr int DSV41_MP_MAX_EMB_ROWS        = 4096;
constexpr int DSV41_MP_MAX_EMB_ROWS_T8192  = 8192;
constexpr int DSV41_MP_MAX_EMB_ROWS_T16384 = 16384;
constexpr int DSV41_MP_MAX_SEED_ROWS       = 64;
constexpr int DSV41_MP_MAX_TOP1_ROWS       = 256;

enum class dsv41_mp_cmd : uint32_t {
    NONE = 0,
    INIT_KV_POOL,
    LOAD_WEIGHTS,
    BUILD_BATCHED_PLAN,
    MACRO_PREFILL_2048,
    COMMIT_DSPARK_DEV,
    RUN_BATCHED_MEGA,
    RUN_MB_MEGA_VERIFY,
    COMMIT_AND_PROPOSE,
    RESET_SLOT,
    DUMP_SLOT_KV_CHUNK,
    LOAD_SLOT_KV_CHUNK,
    COPY_SLOT_KV,
    SHUTDOWN,
};

struct dsv41_mp_caps {
    uint8_t ready                                       = 0;
    uint8_t tribucket_active                            = 0;
    uint8_t using_mxfp8_lm_head                         = 0;
    uint8_t macro_prefill_2048_ready                    = 0;
    uint8_t ced_macro_prefill_2048_ready                = 0;
    uint8_t dspark_mtp_ready                            = 0;
    uint8_t dspark_mtp_batched_ready                    = 0;
    uint8_t dspark_mtp_batched8_ready                   = 0;
    uint8_t neulink_fused_active                        = 0;
    int32_t loaded_kernel_count                         = 0;
    int32_t kv_pool_slots                               = 0;
    int32_t kv_context_len                              = 0;
    int32_t kv_max_bucket                               = 32;
    int32_t max_loaded_bucket_rows                      = 0;
    int32_t max_batched_bucket_rows[2][2]               = {};
    uint8_t bucket_loaded[DSV41_NUM_BUCKETS]            = {};
    uint8_t batched_attn_ready[DSV41_NUM_BUCKETS]       = {};
    uint8_t batched_attn_carry_ready[DSV41_NUM_BUCKETS] = {};
    uint8_t mb_mega_ready[2][4]                         = {};  // [mode: 0=V4, 1=V8][B: 2,4,8,16]
    int32_t sb_carry_slots                              = 8;   // compiled 12-SB carry_pool slot count
    uint8_t mega_prefill_20l_ready                      = 0;
    uint8_t mega_prefill_40l_ready                      = 0;
    uint8_t mega_prefill_4096_20l_ready                 = 0;
    uint8_t mega_prefill_4096_40l_ready                 = 0;
    uint8_t mega_prefill_8192_20l_ready                 = 0;
    uint8_t mega_prefill_8192_40l_ready                 = 0;
    uint8_t mega_prefill_16384_20l_ready                = 0;
    uint8_t mega_prefill_16384_40l_ready                = 0;
    int32_t mega_prefill_max_pos_ced                    = 0;
    int32_t mega_prefill_max_pos_40l                    = 0;
};

struct dsv41_mp_shm {
    std::atomic<uint32_t> ready_mask{ 0 };
    std::atomic<uint32_t> init_failed{ 0 };
    std::atomic<uint32_t> cmd_seq{ 0 };
    std::atomic<uint32_t> done_mask{ 0 };
    std::atomic<uint32_t> cmd_ok_mask{ 0 };
    std::atomic<uint32_t> bar_cnt{ 0 };
    std::atomic<uint32_t> bar_gen{ 0 };

    // Static bootstrap config written by parent before spawning workers.
    int32_t  world           = 4;
    int32_t  context_len     = 4096;
    int32_t  max_slots       = 1;
    int32_t  emb_cap_rows    = DSV41_MP_MAX_EMB_ROWS;
    uint64_t shm_total_bytes = 0;
    uint8_t double_buf  = 0;
    uint8_t prefer_axcl = 1;
    uint8_t probe_mode  = 0;
    int32_t ring_dev[DSV41_MP_MAX_RANKS]                       = { 0, 1, 2, 3 };
    uint8_t topo_1hop[DSV41_MP_MAX_RANKS][DSV41_MP_MAX_RANKS]  = {};
    mc_hw_probe_info hw_probe[DSV41_MP_MAX_RANKS]              = {};
    uint8_t shmem_uid[128]                                     = {};
    char    shm_ar_name[96]                                    = {};
    char    aot_path[512]                                      = {};
    char    kernel_dir[512]                                    = {};
    char    ckpt_dir[512]                                      = {};

    // Current command & scalar parameters.
    dsv41_mp_cmd cmd    = dsv41_mp_cmd::NONE;
    int32_t      arg_i0 = 0;
    int32_t      arg_i1 = 0;
    int32_t      arg_i2 = 0;
    int32_t      arg_i3 = 0;
    int32_t      arg_i4 = 0;
    uint8_t      arg_b0 = 0;
    uint8_t      arg_b1 = 0;
    uint8_t      arg_b2 = 0;
    uint8_t      arg_b3 = 0;
    uint8_t      arg_b4 = 0;
    uint8_t      arg_b5 = 0;

    // Batched step & seed commit descriptors.
    int32_t                  n_items                        = 0;
    dsv41_batched_seq_item   items[DSV41_MAX_SLOTS]         = {};
    int32_t                  n_seed_stages                  = 0;
    dsv41_mp_seed_stage_desc seed_stages[DSV41_MAX_SLOTS]   = {};
    int32_t                  n_commits                      = 0;
    dsv41_mp_commit_desc     commits[DSV41_MAX_SLOTS]       = {};

    // MTP draft inputs, outputs & inter-worker reduction scratch.
    int32_t          mtp_n_batch                                        = 0;
    int32_t          mtp_slots[DSV41_MAX_SLOTS]                         = {};
    int32_t          mtp_anchors[DSV41_MAX_SLOTS]                       = {};
    int32_t          mtp_pos[DSV41_MAX_SLOTS]                           = {};
    int32_t          mtp_nmax[DSV41_MAX_SLOTS]                          = {};
    int32_t          mtp_got[DSV41_MAX_SLOTS]                           = {};
    int32_t          mtp_drafts[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS] = {};
    float                     mtp_lb[DSV41_MAX_SLOTS][DSV41_MP_MAX_RANKS]            = {};
    vocab_shard_top1          mtp_best[DSV41_MAX_SLOTS][DSV41_MP_MAX_RANKS]          = {};
    uint8_t                   mtp_allow_t6                                           = 1;
    dsv41_mtp_beam_rank_slot  mtp_beam_shm[2][DSV41_MP_MAX_RANKS][DSV41_MTP_BEAM_WIDTH] = {};
    float            mtp_commit_kv[(size_t) DSV41_DSPARK_MTP_STAGES * (size_t) DSV41_MP_MAX_SEED_ROWS * 512u] = {};

    // Per-rank LM-Head Top-1 + On-Chip Top-256 outputs & Radix KV transfer descriptors.
    vocab_shard_top1 top1[DSV41_MP_MAX_RANKS][DSV41_MP_MAX_TOP1_ROWS] = {};
    uint8_t          topk_valid[DSV41_MP_MAX_RANKS]                   = {};
    uint16_t         topk_val[DSV41_MP_MAX_RANKS][DSV41_MP_MAX_TOP1_ROWS][DSV41_LM_TOPK_PER_RANK] = {};
    int32_t          topk_idx[DSV41_MP_MAX_RANKS][DSV41_MP_MAX_TOP1_ROWS][DSV41_LM_TOPK_PER_RANK] = {};
    int32_t          state_src_rows[4]                                = {};
    uint64_t         state_byte_off                                   = 0;
    uint64_t         state_nbytes                                     = 0;

    dsv41_mp_caps caps{};

    // Worker-isolated DSpark seed staging buffer.
    // Trailing dynamically-sized BF16 activation staging slab [emb_cap_rows, DSV41_HIDDEN] follows
    // this header at dsv41_mp_shm_emb_offset_bytes() (40 MiB default / 80 MiB T8192 / 160 MiB T16384).
    uint16_t staged_seed_bf16[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS][DSV41_HIDDEN] = {};

    size_t           emb_bf16_bytes() const;
    uint16_t *       emb_bf16_data();
    const uint16_t * emb_bf16_data() const;
};

inline constexpr size_t dsv41_mp_shm_emb_offset_bytes() {
    return (sizeof(dsv41_mp_shm) + 63u) & ~size_t(63u);
}

inline size_t dsv41_mp_shm_total_bytes(int emb_cap_rows) {
    const int rows = (emb_cap_rows > DSV41_MP_MAX_EMB_ROWS_T8192) ? DSV41_MP_MAX_EMB_ROWS_T16384
                   : ((emb_cap_rows > DSV41_MP_MAX_EMB_ROWS) ? DSV41_MP_MAX_EMB_ROWS_T8192 : DSV41_MP_MAX_EMB_ROWS);
    return dsv41_mp_shm_emb_offset_bytes() +
           static_cast<size_t>(rows) * static_cast<size_t>(DSV41_HIDDEN) * sizeof(uint16_t);
}

inline size_t dsv41_mp_shm::emb_bf16_bytes() const {
    return static_cast<size_t>(emb_cap_rows) * static_cast<size_t>(DSV41_HIDDEN) * sizeof(uint16_t);
}

inline uint16_t * dsv41_mp_shm::emb_bf16_data() {
    return reinterpret_cast<uint16_t *>(reinterpret_cast<uint8_t *>(this) + dsv41_mp_shm_emb_offset_bytes());
}

inline const uint16_t * dsv41_mp_shm::emb_bf16_data() const {
    return reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(this) + dsv41_mp_shm_emb_offset_bytes());
}

void dsv41_mp_worker_barrier(dsv41_mp_shm * shm, int world);

class dsv41_mp_coordinator {
public:
    dsv41_mp_coordinator() = default;
    ~dsv41_mp_coordinator();

    dsv41_mp_coordinator(const dsv41_mp_coordinator &)             = delete;
    dsv41_mp_coordinator & operator=(const dsv41_mp_coordinator &) = delete;

    bool spawn_and_init(const dsv41_engine_config & cfg,
                        const std::string &         aot_path,
                        const std::string &         ckpt_dir);
    void shutdown();

    bool                  active() const { return shm_ != nullptr && !pids_.empty(); }
    int                   world() const { return world_; }
    const dsv41_mp_caps & caps() const { return shm_->caps; }

    bool init_persistent_kv_pool(int context_len, int max_bucket, int max_slots);
    bool load_checkpoint_weights();
    bool build_batched_exec_plan(int bucket_idx, bool enable_dspark, bool use_carry_pool);
    bool run_macro_prefill_2048_all_ranks_slot(int slot_id, int start_pos, const uint16_t * emb_2048_bf16,
                                               int context_len, bool in_graph_comm, bool ced_enc_only = false, int sp4_flags = 3);
    bool commit_dspark_main_x(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos);
    bool run_batched_mega(int bank, const uint16_t * emb_bf16, int bucket_rows,
                          const std::vector<dsv41_batched_seq_item> & items, int bucket_idx, int context_len,
                          bool in_graph_comm, bool run_tails, bool use_carry_pool, bool want_top1,
                          const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                          std::vector<vocab_shard_top1> & out_top1, bool run_dspark_tail = true,
                          std::vector<dsv41_row_topk> * out_topk = nullptr,
                          int start_sb_group = 0, int tail_slice_off = 0);
    bool run_mb_mega_verify(int bank, int batch_b, int req_rows, const uint16_t * req_major_emb_bf16,
                            const std::vector<dsv41_batched_seq_item> & items, int context_len,
                            bool run_tails, bool want_top1,
                            const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                            std::vector<vocab_shard_top1> & out_top1, bool run_dspark_tail = true,
                            std::vector<dsv41_row_topk> * out_topk = nullptr);
    bool commit_and_propose_dspark(const std::vector<dsv41_mp_commit_desc> & commits, int n_propose,
                                   const int * slot_ids, const int32_t * anchor_tokens, const int32_t * anchor_pos,
                                   const int * n_max_per_seq, int32_t * const * out_drafts, int32_t * out_n_drafts,
                                   bool allow_t6 = true);
    void reset_slot(int slot_id, int pos_from, bool reset_carry);
    bool dump_slot_kv_chunk(int slot_id, int swa_rows, const int src_rows[4], size_t byte_off,
                            void * dst, size_t nbytes, bool * out_carry_valid, int * out_carry_committed);
    bool load_slot_kv_chunk(int slot_id, int swa_rows, const int src_rows[4], size_t byte_off,
                            const void * src, size_t nbytes, bool finalize, bool carry_valid, int carry_committed);
    bool copy_slot_kv(int src_slot, int dst_slot, int swa_rows, const int src_rows[4]);

private:
    bool dispatch_cmd(dsv41_mp_cmd cmd);

    dsv41_mp_shm *   shm_       = nullptr;
    size_t           shm_bytes_ = 0;
    int              world_     = 0;
    std::string      shm_name_;
    std::vector<int> pids_;
};

int dsv41_mp_worker_main(int argc, char ** argv);

}  // namespace axera

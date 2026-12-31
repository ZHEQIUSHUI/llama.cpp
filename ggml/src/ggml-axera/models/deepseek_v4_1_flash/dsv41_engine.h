// DeepSeek-V4.1-Flash per-rank engine (AXCL / HOST_SIM, P4 Super-Graph + TP4-MoE + Official CED + 3L MTP).
#pragma once

#include "../../core/axcl_runtime.h"
#include "dsv41_plan.h"
#include "dsv41_spec_opt.h"

#include <array>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace axera {

class dsv41_mp_coordinator;
struct dsv41_mega_verify_state;
struct dsv41_mega_prefill_state;

struct dsv41_engine_config {
    int                                                          world            = 1;
    std::string                                                  dir;
    std::vector<std::string>                                     rank_dirs;
    std::map<std::string, std::string>                           role_files;
    std::vector<std::map<std::string, std::string>>              rank_role_files;
    bool                                                         prefer_axcl      = true;
    bool                                                         async_stream     = true;
    bool                                                         double_buf       = false;
    int                                                          max_slots        = 8;
    int                                                          hidden           = DSV41_HIDDEN;
    int                                                          vocab_size       = 129280;
    dsv41_lm_head_fmt                                            lm_head_fmt      = dsv41_lm_head_fmt::AUTO;
    dsv41_weight_precision                                       precision        = dsv41_weight_precision::NVFP4;
    int                                                          global_world     = 0;
    int                                                          global_rank      = 0;
    std::vector<int32_t>                                         device_ids;
    bool                                                         has_neulink_fused = false;
    std::map<std::string, dsv41_neulink_patch_meta>              role_neulink_meta;
    std::vector<std::map<std::string, dsv41_neulink_patch_meta>> rank_role_neulink_meta;
    // Mega-NVFP4 kernel templates (loaded only when MB_MEGA=1 / MEGA_PREFILL=1).
    std::string                                                  mega_dir;
    bool                                                         mega_rep_weights_2d = false;
    std::vector<std::map<std::string, std::string>>              mega_rank_roles;
    std::vector<std::map<std::string, dsv41_neulink_patch_meta>> mega_rank_neulink_meta;
};

dsv41_engine_config dsv41_engine_config_from_aot_manifest(const dsv41_aot_manifest & aot,
                                                          const std::string &        cache_dir,
                                                          int                        world = 4,
                                                          bool                       prefer_axcl = true);

struct dsv41_rank_buffers {
    int       cap_rows = 0;
    mc_buffer residual;      // [rows, 4, hidden] bf16 (mHC stream A)
    mc_buffer residual_alt;  // [rows, 4, hidden] bf16 (mHC stream B)
    mc_buffer attn_full;     // [rows, hidden] bf16 (AXSHMEM Attn AR buffer)
    mc_buffer moe_partial;   // [rows, hidden] bf16
    mc_buffer ar_recv;       // [rows, hidden] bf16 (AXSHMEM MoE AR buffer)
    mc_buffer mhc_pre_a;     // [rows, 4] fp32
    mc_buffer mhc_pre_b;     // [rows, 4] fp32
    mc_buffer mhc_post_a;    // [rows, 4] fp32
    mc_buffer mhc_post_b;    // [rows, 4] fp32
    mc_buffer mhc_comb_a;    // [rows, 4, 4] fp32
    mc_buffer mhc_comb_b;    // [rows, 4, 4] fp32
    mc_buffer tmp_x;         // [rows, hidden] bf16
    mc_buffer tmp_q;         // [rows, q_cols] bf16 (T>=128 non-SWA scratch)
    struct ratio_meta_bufs {
        mc_buffer positions;
        mc_buffer valid_lengths;
        mc_buffer slots;
        mc_buffer ends;
        mc_buffer block_counts;
        mc_buffer swa_base;
        mc_buffer swa_write_dest;
        mc_buffer main_base;
        mc_buffer pair_a_idx;
        mc_buffer pair_b_idx;
        mc_buffer main_write_dest;
        mc_buffer cos;
        mc_buffer sin;
        mc_buffer ccos;
        mc_buffer csin;
    };
    std::array<ratio_meta_bufs, 3> meta_r{};
    mc_buffer                      selected;
    mc_buffer                      blocks;
    mc_buffer                      valid_mask;
    mc_buffer                      dspark_taps;   // [3, rows, 4, hidden] bf16 (L37..L39 taps)
    mc_buffer                      dspark_seed;   // [rows, hidden] bf16 (out_main_x)
    mc_buffer                      dspark_mtp_kv; // [3, rows, 512] bf16 (NPU-normalized MTP KV sink)
    int                            last_dspark_rows = 0;
    mc_buffer                      lm_max_val;    // [rows, 4] fp32
    mc_buffer                      lm_argmax;     // [rows, 4] i32
    mc_buffer                      lm_topk_val;   // [rows, 256] bf16 (on-chip Top-256)
    mc_buffer                      lm_topk_idx;   // [rows, 256] i32
    std::array<mc_buffer, 3>       verify_carry{};
    mc_buffer                      meta_slab;     // packed 256B-aligned per-step metadata (1 H2D/step)
    mc_buffer                      init_branch;   // constant L00 zero branch
    mc_buffer                      init_pre;      // constant L00 identity pre
    mc_buffer                      init_post;     // constant L00 zero post
    mc_buffer                      init_comb;     // constant L00 identity comb
    void *                         pinned_meta       = nullptr;
    size_t                         pinned_meta_bytes = 0;
    void *                         pinned_res4       = nullptr;
    size_t                         pinned_res4_bytes = 0;
};

struct dsv41_kernel_call {
    const mc_kernel_handle *  handle = nullptr;
    uint32_t                  group  = 0;
    std::vector<mc_io_tensor> inputs;
    std::vector<mc_io_tensor> outputs;
};

bool dsv41_bind_named_io(const mc_kernel_handle &                    k,
                         const std::map<std::string, mc_io_tensor> & in_by_name,
                         const std::map<std::string, mc_io_tensor> & out_by_name,
                         dsv41_kernel_call &                         out,
                         uint32_t                                    group = 0);

struct dsv41_layer_slot {
    dsv41_kernel_call fused_layer;
    dsv41_kernel_call attn;
    dsv41_kernel_call neulink_attn_ar;
    void *            attn_ar_send  = nullptr;
    void *            attn_ar_recv  = nullptr;
    size_t            attn_ar_count = 0;
    dsv41_kernel_call moe;
    dsv41_kernel_call neulink_moe_ar;
    void *            ar_send       = nullptr;
    void *            ar_recv       = nullptr;
    size_t            ar_count      = 0;
    void *            tap_src       = nullptr;
    void *            tap_dst       = nullptr;
    size_t            tap_bytes     = 0;
};

struct dsv41_bucket_exec_plan {
    int                            bucket_rows     = 8;
    bool                           uses_carry_pool = false;
    bool                           ready           = false;
    std::vector<dsv41_layer_slot>  layers;  // 12 Super-Blocks or 40 per-layer slots
    std::vector<dsv41_kernel_call> tails;   // Tail 0: lm_head_fused, Tail 1: dspark_main_proj
};

constexpr int    DSV41_SHARED_BANK            = DSV41_MAX_SLOTS;
constexpr int    DSV41_DSPARK_MTP_STAGES      = 3;
constexpr int    DSV41_DSPARK_MTP_ROWS        = 8;
constexpr int    DSV41_DSPARK_MTP_BATCH_SEQS  = 4;
constexpr int    DSV41_DSPARK_MTP_BATCH_ROWS  = 32;
constexpr int    DSV41_DSPARK_MTP_BATCH8_SEQS = 8;
constexpr int    DSV41_DSPARK_MTP_BATCH8_ROWS = 64;
constexpr int    DSV41_DSPARK_WIN_SIZE        = 128;
constexpr int    DSV41_FULL_LAYERS[3]         = { 2, 8, 14 };
constexpr size_t DSV41_CARRY_ROW_BYTES        = 2u * 512u * sizeof(float);
constexpr int    DSV41_SLOT_CARRY_CAP         = 8;

struct dsv41_rank_weights {
    std::array<std::map<std::string, mc_buffer>, DSV41_LAYERS> attn;
    std::array<std::map<std::string, mc_buffer>, DSV41_LAYERS> attn_tp4;
    std::array<std::map<std::string, mc_buffer>, DSV41_LAYERS> moe;
    std::map<std::string, mc_buffer>                           lm_head;
    std::map<std::string, mc_buffer>                           dspark_proj;
    std::array<std::map<std::string, mc_buffer>, 3>            mtp_attn;
    std::array<std::map<std::string, mc_buffer>, 3>            mtp_moe;
    std::map<std::string, mc_buffer>                           mtp_super_banks;
    std::array<std::map<std::string, mc_buffer>, 12>           sb_banks;
    std::unordered_set<void *>                                 bank_aliases;
    mc_buffer                                                  mtp_norm;
    bool                                                       loaded     = false;
    bool                                                       mtp_loaded = false;

    void free_all(mc_device_runtime & rt) {
        auto free_map = [&](std::map<std::string, mc_buffer> & m) {
            for (auto it = m.rbegin(); it != m.rend(); ++it) {
                if (it->second.ptr && !bank_aliases.count(it->second.ptr)) rt.free(it->second);
            }
            m.clear();
        };
        auto free_bank_map = [&](std::map<std::string, mc_buffer> & m) {
            for (auto it = m.rbegin(); it != m.rend(); ++it) rt.free(it->second);
            m.clear();
        };
        rt.free(mtp_norm);
        for (int s = 2; s >= 0; --s) { free_map(mtp_moe[(size_t) s]); free_map(mtp_attn[(size_t) s]); }
        free_bank_map(mtp_super_banks);
        free_map(dspark_proj);
        free_map(lm_head);
        for (int l = DSV41_LAYERS - 1; l >= 0; --l) { free_map(moe[l]); free_map(attn_tp4[l]); free_map(attn[l]); }
        for (int g = 11; g >= 0; --g) free_bank_map(sb_banks[(size_t) g]);
        bank_aliases.clear();
        loaded     = false;
        mtp_loaded = false;
    }
};

struct dsv41_layer_kv_entry {
    bool      owns_swa  = true;
    mc_buffer swa;
    mc_buffer swa_scale;
    mc_buffer swa_start;        // U32[2] CMM physical address descriptor base for swa
    mc_buffer swa_scale_start;  // U32[2] CMM physical address descriptor base for swa_scale
    mc_buffer carry;
    mc_buffer carry_pool;
    mc_buffer sb_carry_scratch;  // [compiled_sb_carry_slots, 2, 512] fp32 scratch when pool_slots > compiled 12-SB slots
    bool      owns_main = false;
    mc_buffer main;
    mc_buffer main_scale;
    mc_buffer index;
    mc_buffer index_scale;
    mc_buffer main_start;        // U32[2] CMM physical address descriptor base for main (aliased on reuse)
    mc_buffer main_scale_start;  // U32[2] CMM physical address descriptor base for main_scale
    mc_buffer index_start;       // U32[2] CMM physical address descriptor base for index
    mc_buffer index_scale_start; // U32[2] CMM physical address descriptor base for index_scale
};

struct dsv41_persistent_kv_pool {
    int                                            context_len         = 0;
    int                                            max_bucket          = 32;
    int                                            total_slots         = 1;
    bool                                           has_trash_row       = false;
    bool                                           uses_kv_descriptors = false;
    bool                                           allocated           = false;
    std::array<dsv41_layer_kv_entry, DSV41_LAYERS> layers{};
    std::array<mc_buffer, 12>                      sb_swa{};
    std::array<mc_buffer, 12>                      sb_swa_scale{};
};

struct dsv41_st_tensor_loc {
    std::string          file_path;
    std::string          dtype;
    uint64_t             data_offset = 0;
    uint64_t             nbytes      = 0;
    int                  fd          = -1;
    std::vector<int64_t> shape;
};

class dsv41_safetensors_index {
  public:
    dsv41_safetensors_index() = default;
    ~dsv41_safetensors_index() { clear(); }
    dsv41_safetensors_index(const dsv41_safetensors_index &)             = delete;
    dsv41_safetensors_index & operator=(const dsv41_safetensors_index &) = delete;

    bool load_dir(const std::string & checkpoint_dir);
    void clear();

    bool   loaded() const { return !tensors_.empty(); }
    size_t tensor_count() const { return tensors_.size(); }
    const dsv41_st_tensor_loc * find(const std::string & name) const;
    bool pread_tensor(const std::string & name, void * dst, size_t bytes, uint64_t rel_offset = 0) const;
    bool pread_embedding_rows_bf16(const std::string & embed_name,
                                   const int32_t *     token_ids,
                                   int                 n_tokens,
                                   int                 hidden,
                                   uint16_t *          out_bf16) const;

  private:
    bool parse_safetensors_header(const std::string & file_path);
    bool ensure_embed_mmap(const std::string & embed_name, const dsv41_st_tensor_loc & loc) const;
    std::unordered_map<std::string, dsv41_st_tensor_loc> tensors_;
    std::vector<int>                                     open_fds_;
    mutable void *                                       embed_mmap_ptr_  = nullptr;
    mutable size_t                                       embed_mmap_len_  = 0;
    mutable size_t                                       embed_mmap_off_  = 0;
    mutable std::string                                  embed_mmap_name_;
};

struct dsv41_mp_commit_desc {
    int32_t slot_id          = 0;
    int32_t n_acc            = 0;
    int32_t accept_start_pos = 0;
};

struct dsv41_mp_seed_stage_desc {
    int32_t slot_id     = 0;
    int32_t src_row_off = 0;
    int32_t n_rows      = 0;
};

struct dsv41_slot_carry_state {
    int  base_pos      = -1;
    int  n_rows        = 0;
    int  committed_pos = -1;
    bool valid         = false;
};

class dsv41_rank_engine {
  public:
    dsv41_rank_engine();
    ~dsv41_rank_engine();

    dsv41_rank_engine(const dsv41_rank_engine &)             = delete;
    dsv41_rank_engine & operator=(const dsv41_rank_engine &) = delete;

    bool init(const dsv41_engine_config & cfg);
    bool init_runtime_only(const dsv41_engine_config & cfg);
    bool init_mp(const dsv41_engine_config & cfg, const std::string & aot_path, const std::string & ckpt_dir);
    bool init_mp_shmem(uint8_t uid_buf[128], const std::string & shm_ar_name, const std::function<void()> & barrier);
    bool load_all_kernels();
    void release();

    bool mp_active() const;
    bool neulink_fused_active() const;
    int  shard_world() const { return cfg_.global_world > 0 ? cfg_.global_world : cfg_.world; }
    int  shard_rank(int local_r) const { return cfg_.global_rank + local_r; }
    bool is_mp_worker() const { return cfg_.global_world > 1 && cfg_.world == 1; }

    bool upload_input_bf16_slot(int slot_id, const uint16_t * h_bf16, int rows, multichip_scheduler * sched = nullptr);

    bool                     tribucket_active(int rank) const;
    const mc_kernel_handle * resolve_bucket_attn_batched(int rank, int rows, int layer) const;
    const mc_kernel_handle * resolve_bucket_attn_batched_carry(int rank, int rows) const;
    const mc_kernel_handle * resolve_bucket_moe(int rank, int rows) const;
    const mc_kernel_handle * resolve_bucket_lm_head(int rank, int rows) const;
    const mc_kernel_handle * resolve_bucket_dspark_main_proj(int rank, int rows) const;
    const mc_kernel_handle * resolve_neulink_add(int rank, int rows, bool is_odd) const;

    bool load_checkpoint_weights(const dsv41_safetensors_index & idx, bool force_in_sim = false);
    bool                       using_mxfp8_lm_head(int rank = 0) const;

    bool init_persistent_kv_pool(int context_len, int max_bucket = 32, int max_slots = 1);
    int  kv_pool_slots() const;
    const dsv41_persistent_kv_pool & kv_pool_all(int rank) const { return kv_all_[(size_t) rank]; }

    bool bucket_loaded(int rank, int bucket_idx) const;
    int  max_loaded_bucket_rows(int rank = 0) const;

    bool             read_lm_head_top1_all_rows(int bank, int rows, multichip_scheduler & sched,
                                                std::vector<vocab_shard_top1> & out_top1);
    bool             lm_head_has_topk(int rank, int rows) const;
    bool             read_lm_head_topk_local(int rank, int bank, int rows,
                                             uint16_t * dst_val_bf16, int32_t * dst_idx_i32);

    bool batched_attn_ready(int bucket_idx) const;
    bool batched_attn_carry_ready(int bucket_idx) const;
    int  max_batched_bucket_rows(bool need_tails = true, bool require_carry = false) const;
    bool build_batched_exec_plan(int bucket_idx, bool enable_dspark = true, bool use_carry_pool = false);
    bool prepare_batched_step_state(const std::vector<dsv41_batched_seq_item> & items,
                                    int                                         bucket_rows,
                                    int                                         context_len,
                                    multichip_scheduler *                       sched          = nullptr,
                                    bool                                        use_carry_pool = false);
    bool run_batched_40l_all_ranks(const std::vector<dsv41_batched_seq_item> & items,
                                   int                                         bucket_idx,
                                   comm_group &                                comm,
                                   multichip_scheduler &                       sched,
                                   bool                                        in_graph_comm   = false,
                                   bool                                        run_tails       = true,
                                   bool                                        use_carry_pool  = false,
                                   bool                                        run_dspark_tail = true,
                                   int                                         start_sb_group  = 0);
    bool upload_ced_dec_tail_slice(int bank, int slice_off, int bucket_rows);
    void reset_slot_carry(int slot_id);
    bool slot_carry_valid(int slot_id) const;
    int  compiled_sb_carry_slots(int rank = 0) const;

    int           kv_context_len() const;
    int           kv_max_bucket() const;
    static size_t slot_kv_payload_bytes(int swa_rows, const int src_rows[4]);
    bool          dump_slot_kv_chunk(int slot_id, int swa_rows, const int src_rows[4],
                                     size_t byte_off, void * dst, size_t nbytes,
                                     bool * out_carry_valid = nullptr, int * out_carry_committed = nullptr);
    bool          load_slot_kv_chunk(int slot_id, int swa_rows, const int src_rows[4],
                                     size_t byte_off, const void * src, size_t nbytes,
                                     bool finalize, bool carry_valid, int carry_committed,
                                     multichip_scheduler * sched = nullptr);
    bool          copy_slot_kv(int src_slot, int dst_slot, int swa_rows, const int src_rows[4],
                               multichip_scheduler * sched = nullptr);

    bool dspark_mtp_ready() const;
    bool dspark_mtp_t7_ready() const;
    bool dspark_mtp_batched_ready() const;
    bool dspark_mtp_batched8_ready() const;
    void reset_dspark_window_kv(int slot_id, int pos_from = 0);
    int  dspark_window_valid_count(int slot_id) const;
    bool dspark_proj_outputs_kv(int rank = 0) const;
    bool dspark_proj_has_rope(int rank = 0) const;
    bool stage_dspark_mtp_kv_local(int bank, int rows, int n_stages, const dsv41_mp_seed_stage_desc * stages);
    bool commit_dspark_mtp_kv_batch_local(int n_commits, const dsv41_mp_commit_desc * commits);
    bool commit_dspark_mtp_kv_dev_local(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos);
    bool snapshot_dspark_main_x(int src_bank, int rows, std::vector<uint16_t> & out_bf16);
    bool commit_dspark_main_x(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos,
                              multichip_scheduler * sched = nullptr);
    int  propose_dspark_draft_mp_worker(int                             slot_id,
                                        const dsv41_safetensors_index & idx,
                                        int32_t                         anchor_token,
                                        int32_t                         anchor_pos,
                                        int                             n_max,
                                        comm_group &                    comm,
                                        multichip_scheduler &           sched,
                                        float *                         shm_lb_row,
                                        vocab_shard_top1 *              shm_best_row,
                                        const std::function<void()> &   barrier,
                                        int32_t *                       out_drafts,
                                        dsv41_mtp_beam_rank_slot        shm_beam[2][4][DSV41_MTP_BEAM_WIDTH] = nullptr,
                                        bool                            allow_t6       = true);
    bool run_batched_mega_mp(int                                           bank,
                             const uint16_t *                              emb_bf16,
                             int                                           bucket_rows,
                             const std::vector<dsv41_batched_seq_item> &   items,
                             int                                           bucket_idx,
                             int                                           context_len,
                             bool                                          in_graph_comm,
                             bool                                          run_tails,
                             bool                                          use_carry_pool,
                             bool                                          want_top1,
                             const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                             std::vector<vocab_shard_top1> &               out_top1,
                             bool                                          run_dspark_tail = true,
                             std::vector<dsv41_row_topk> *                 out_topk        = nullptr,
                             int                                           start_sb_group  = 0,
                             int                                           tail_slice_off  = 0);
    bool commit_and_propose_dspark_mp(const std::vector<dsv41_mp_commit_desc> & commits,
                                      int                                       n_propose,
                                      const int *                               slot_ids,
                                      const int32_t *                           anchor_tokens,
                                      const int32_t *                           anchor_pos,
                                      const int *                               n_max_per_seq,
                                      int32_t * const *                         out_drafts,
                                      int32_t *                                 out_n_drafts,
                                      bool                                      allow_t6       = true);
    bool commit_dspark_main_x_host_mp_worker(int                           slot_id,
                                             const uint16_t *              main_x_bf16,
                                             int                           n_acc,
                                             int                           accept_start_pos,
                                             float *                       shm_commit_kv,
                                             const std::function<void()> & barrier);
    bool commit_dspark_main_x_batch_mp_worker(int                          n_commits,
                                              const dsv41_mp_commit_desc * commits,
                                              const uint16_t               staged_seed[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS][DSV41_HIDDEN],
                                              float *                      shm_commit_kv,
                                              const std::function<void()> & barrier);
    bool commit_dspark_main_x_mp_worker(int                           slot_id,
                                        int                           src_bank,
                                        int                           row_start,
                                        int                           n_acc,
                                        int                           accept_start_pos,
                                        float *                       shm_commit_kv,
                                        const std::function<void()> & barrier);
    bool propose_dspark_draft_batch_mp_worker(int                             n_batch,
                                              const int *                     slot_ids,
                                              const dsv41_safetensors_index & idx,
                                              const int32_t *                 anchor_tokens,
                                              const int32_t *                 anchor_pos,
                                              const int *                     n_max_per_seq,
                                              comm_group &                    comm,
                                              multichip_scheduler &           sched,
                                              float                           shm_lb[DSV41_MAX_SLOTS][4],
                                              vocab_shard_top1                shm_best[DSV41_MAX_SLOTS][4],
                                              const std::function<void()> &   barrier,
                                              int32_t                         out_drafts[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS],
                                              int32_t *                       out_n_drafts,
                                              bool *                          out_early_stopped = nullptr,
                                              bool                            use_t7_solo       = false,
                                              dsv41_mtp_beam_rank_slot        shm_beam[2][4][DSV41_MTP_BEAM_WIDTH] = nullptr,
                                              bool                            allow_t6          = true);
    bool propose_dspark_draft_batch_2pass_mp_worker(int                             n_batch,
                                                    const int *                     slot_ids,
                                                    const dsv41_safetensors_index & idx,
                                                    const int32_t *                 anchor_tokens,
                                                    const int32_t *                 anchor_pos,
                                                    const int *                     n_max_per_seq,
                                                    comm_group &                    comm,
                                                    multichip_scheduler &           sched,
                                                    float                           shm_lb[DSV41_MAX_SLOTS][4],
                                                    vocab_shard_top1                shm_best[DSV41_MAX_SLOTS][4],
                                                    const std::function<void()> &   barrier,
                                                    int32_t                         out_drafts[DSV41_MAX_SLOTS][DSV41_DSPARK_MTP_ROWS],
                                                    int32_t *                       out_n_drafts);

    mc_device_runtime &       runtime() { return rt_; }
    const mc_device_runtime & runtime() const { return rt_; }

    bool macro_prefill_2048_ready() const;
    bool ced_macro_prefill_2048_ready() const;
    int  macro_prefill_max_pos(bool ced_only) const;
    bool sp4_prefill_2048_ready() const;
    bool sp4_prefill_1024_ready() const;
    // Per-rank tail outputs/staging descriptor for Mega-Verify (supports single-pass T<=64 & 2xT=64 chunked T=128).
    struct mb_tail_io {
        bool                             want_top1     = false;
        bool                             want_topk     = false;
        bool                             want_stage    = false;
        int                              n_seed_stages = 0;
        const dsv41_mp_seed_stage_desc * seed_stages   = nullptr;
        vocab_shard_top1 *               out_top1      = nullptr;
        uint16_t *                       out_topk_val  = nullptr;
        int32_t *                        out_topk_idx  = nullptr;
        uint8_t *                        out_topk_ok   = nullptr;
        uint16_t (*                      out_staged_seed)[DSV41_DSPARK_MTP_ROWS][DSV41_HIDDEN] = nullptr;
    };

    // Mega-NVFP4 Verify (V4 & V8, B in {2,4,8,16}) & Unified Mega-Prefill queries/exec.
    bool mb_mega_verify_ready(int batch_b, int req_rows = 4) const;
    int  select_mb_mega_batch(int active_seqs, int req_rows = 4) const;
    bool mb_mega_verify_any_ready(int req_rows = 0) const;
    int  mb_mega_active_req_rows() const;
    int  mb_mega_max_seqs(int req_rows = 0) const;
    int  mb_mega_verify_max_rows() const;
    bool mega_prefill_ready(bool ced_only) const;
    bool mega_prefill_4096_ready(bool ced_only) const;
    bool mega_prefill_8192_ready(bool ced_only) const;
    bool mega_prefill_16384_ready(bool ced_only) const;
    int  mega_prefill_max_pos(bool ced_only) const;
    bool mega_prefill_uses_2d_rep_weights() const;
    bool eager_prepare_prefill_plans();
    bool run_mb_mega_verify_mp(int                                           bank,
                               int                                           batch_b,
                               int                                           req_rows,
                               const uint16_t *                              req_major_emb_bf16,
                               const std::vector<dsv41_batched_seq_item> &   items,
                               int                                           context_len,
                               bool                                          run_tails,
                               bool                                          want_top1,
                               const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                               std::vector<vocab_shard_top1> &               out_top1,
                               bool                                          run_dspark_tail = true,
                               std::vector<dsv41_row_topk> *                 out_topk        = nullptr);
    bool run_mb_mega_verify_mp_worker(int                                         bank,
                                      int                                         batch_b,
                                      int                                         req_rows,
                                      uint16_t *                                  shm_emb_bf16,
                                      const std::vector<dsv41_batched_seq_item> & items,
                                      int                                         context_len,
                                      bool                                        run_tails,
                                      bool                                        run_dspark_tail,
                                      const std::function<void()> &               barrier,
                                      int &                                       out_lm_rows,
                                      int &                                       out_mp_rows,
                                      const mb_tail_io *                          tail_io = nullptr);
    bool run_mega_prefill_2048_mp_worker(int                           slot_id,
                                         int                           start_pos,
                                         uint16_t *                    shm_emb_2048,
                                         int                           context_len,
                                         bool                          ced_enc_only,
                                         const std::function<void()> & barrier,
                                         int                           sp4_flags = 3);
    bool run_macro_prefill_2048_all_ranks_slot(int                   slot_id,
                                               int                   start_pos,
                                               const uint16_t *      emb_2048_bf16,
                                               int                   context_len,
                                               comm_group &          comm,
                                               multichip_scheduler & sched,
                                               bool                  in_graph_comm = false,
                                               bool                  ced_enc_only  = false, int sp4_flags = 3);
    bool run_macro_prefill_2048_sp4_mp_worker(int                           slot_id,
                                              int                           start_pos,
                                              uint16_t *                    shm_emb_2048,
                                              int                           context_len,
                                              bool                          ced_enc_only,
                                              const std::function<void()> & barrier, int sp4_flags = 3);

    int  loaded_kernel_count(int rank) const;

  private:
    struct resolved_rank_kernels {
        std::array<std::array<const mc_kernel_handle *, DSV41_LAYERS>, DSV41_NUM_BUCKETS> attn_batched_bucket{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           attn_batched_carry_full{};
        std::array<std::array<const mc_kernel_handle *, 7>, DSV41_NUM_BUCKETS>            sb_bucket{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           moe_bucket{};
        const mc_kernel_handle *                                                          moe_macro_2048_sp4 = nullptr;
        const mc_kernel_handle *                                                          moe_macro_1024_sp4 = nullptr;
        const mc_kernel_handle *                                                          sp4_emb_bcast4_512 = nullptr;
        const mc_kernel_handle *                                                          sp4_emb_bcast4_256 = nullptr;
        const mc_kernel_handle *                                                          sp4_kv_append_swa = nullptr;
        const mc_kernel_handle *                                                          sp4_kv_append_full = nullptr;
        const mc_kernel_handle *                                                          sp4_kv_append_publish = nullptr;
        std::array<const mc_kernel_handle *, DSV41_LAYERS>                                sp4_attn_rep{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           lm_head_bucket{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           lm_head_bucket_mxfp8{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           dspark_main_proj{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           neulink_add_even_bucket{};
        std::array<const mc_kernel_handle *, DSV41_NUM_BUCKETS>                           neulink_add_odd_bucket{};
        const mc_kernel_handle *                                                          neulink_add_even_2048    = nullptr;
        const mc_kernel_handle *                                                          neulink_add_even_1024    = nullptr;
        const mc_kernel_handle *                                                          sp4_c2c_shift            = nullptr;
        const mc_kernel_handle *                                                          sp4_c2c_shift_32         = nullptr;
        const mc_kernel_handle *                                                          sp4_c2c_ag_320k          = nullptr;
        const mc_kernel_handle *                                                          sp4_c2c_r3_to_r0         = nullptr;
        const mc_kernel_handle *                                                          sp4_c2c_r3_to_all        = nullptr;
        const mc_kernel_handle *                                                          dspark_mtp_3l_super_t5   = nullptr;
        const mc_kernel_handle *                                                          dspark_mtp_3l_super_t7   = nullptr;
        const mc_kernel_handle *                                                          dspark_mtp_3l_super_t20  = nullptr;
        const mc_kernel_handle *                                                          dspark_mtp_3l_super_t40  = nullptr;
        const mc_kernel_handle *                                                          lm_head_fused            = nullptr;
        bool                                                                              has_tribucket            = false;
    };

    const mc_kernel_handle * find_kernel(int rank, const std::string & role) const;
    bool                     bind_neulink_add_call(int rank, const mc_kernel_handle * k, void * sym_ptr,
                                                   size_t full_bytes, dsv41_kernel_call & out_call);
    void                     rebuild_dispatch_table();

    dsv41_engine_config                                  cfg_;
    mc_device_runtime                                    rt_;
    std::vector<std::map<std::string, mc_kernel_handle>> kernels_;
    std::vector<resolved_rank_kernels>                   resolved_;

    struct dsv41_mtp_rank_buffers {
        bool      allocated = false;
        mc_buffer residual;
        mc_buffer residual_alt;
        mc_buffer attn_full;
        mc_buffer ar_recv;
        mc_buffer mhc_pre_a;
        mc_buffer mhc_pre_b;
        mc_buffer mhc_post_a;
        mc_buffer mhc_post_b;
        mc_buffer mhc_comb_a;
        mc_buffer mhc_comb_b;
        mc_buffer valid_mask;
        mc_buffer init_branch;
        mc_buffer init_pre;
        mc_buffer init_post;
        mc_buffer init_comb;
        mc_buffer input_slab;
        void *    pinned_input       = nullptr;
        size_t    pinned_input_bytes = 0;
        mc_buffer logits_out;
        mc_buffer top256_val;        // [rows, 256] bf16 on-chip Top-256 values
        mc_buffer top256_idx;        // [rows, 256] i32  on-chip Top-256 global IDs
        bool      uses_top256 = false;
    };
    struct dsv41_mtp_exec_plan {
        bool                          ready = false;
        std::vector<dsv41_layer_slot> stages;
    };
    struct dsv41_mtp_host_aux {
        std::array<std::vector<float>, DSV41_DSPARK_MTP_STAGES> stage_wkv_f32;
        std::array<std::vector<float>, DSV41_DSPARK_MTP_STAGES> stage_kvn_f32;
        std::vector<float>                                      markov_embed_f32;
        std::vector<std::vector<float>>                         markov_head_shard_f32;
        int                                                     markov_rank = 0;
        int                                                     vocab_size  = 0;
        int                                                     vocab_shard = 0;
        bool                                                    loaded      = false;
    };

    void ensure_buffers_for_bank(int bank, int rows);
    void ensure_rope_tables(int need_pos);
    bool build_mtp_exec_plan();
    bool build_mtp_t7_exec_plan();
    bool build_mtp_batched_exec_plan();
    bool build_mtp_batched8_exec_plan();
    bool build_mtp_batched_plan_impl(int                                   max_seqs,
                                     std::vector<dsv41_mtp_rank_buffers> & bufs_vec,
                                     std::vector<dsv41_mtp_exec_plan> &    plans_vec,
                                     std::vector<std::vector<uint16_t>> &  logits_host_vec,
                                     int                                   rps_override = DSV41_DSPARK_BLOCK_SIZE);



    std::array<std::vector<dsv41_rank_buffers>, DSV41_SHARED_BANK + 1> bufs_;
    std::vector<dsv41_persistent_kv_pool>                              kv_all_;
    std::vector<std::vector<dsv41_persistent_kv_pool>>                 kv_pools_;
    std::vector<std::array<std::array<mc_buffer, 3>, DSV41_MAX_SLOTS>> slot_verify_carry_;
    std::array<dsv41_slot_carry_state, DSV41_MAX_SLOTS>                slot_carry_state_{};
    std::vector<dsv41_rank_weights>                                    weights_;
    std::vector<std::array<dsv41_bucket_exec_plan, DSV41_NUM_BUCKETS>> batched_plans_;
    std::vector<dsv41_mtp_rank_buffers>                                mtp_bufs_;
    std::vector<dsv41_mtp_exec_plan>                                   mtp_plans_;
    std::vector<dsv41_mtp_rank_buffers>                                mtp_t7_bufs_;
    std::vector<dsv41_mtp_exec_plan>                                   mtp_t7_plans_;
    std::vector<dsv41_mtp_rank_buffers>                                mtp_bat_bufs_;
    std::vector<dsv41_mtp_exec_plan>                                   mtp_bat_plans_;
    std::vector<dsv41_mtp_rank_buffers>                                mtp_bat8_bufs_;
    std::vector<dsv41_mtp_exec_plan>                                   mtp_bat8_plans_;
    dsv41_mtp_host_aux                                                 mtp_aux_;
    std::array<std::array<std::vector<uint16_t>, DSV41_DSPARK_MTP_STAGES>, DSV41_MAX_SLOTS> mtp_win_kv_host_;
    std::array<std::array<std::vector<uint8_t>,  DSV41_DSPARK_MTP_STAGES>, DSV41_MAX_SLOTS> mtp_win_val_host_;
    std::array<std::array<int32_t, DSV41_DSPARK_WIN_SIZE>, DSV41_MAX_SLOTS>                 mtp_win_pos_host_{};
    // Per-worker staged NPU-normalized MTP KV rows [slot][stage][row][512] bf16 (192 KB, zero SHM/barrier).
    std::array<std::array<std::array<std::array<uint16_t, 512>, DSV41_DSPARK_MTP_ROWS>, DSV41_DSPARK_MTP_STAGES>, DSV41_MAX_SLOTS>
                                                                       staged_mtp_kv_{};
    std::vector<uint16_t>                                              mtp_commit_bf16_;
    std::vector<uint16_t>                                              mtp_noise_emb_bf16_;
    std::vector<uint16_t>                                              mtp_anch_emb_buf_;
    std::vector<float>                                                 mtp_commit_f32_;
    std::vector<std::vector<uint16_t>>                                 mtp_logits_host_;
    std::vector<std::vector<uint16_t>>                                 mtp_t7_logits_host_;
    std::vector<std::vector<uint16_t>>                                 mtp_bat_logits_host_;
    std::vector<std::vector<uint16_t>>                                 mtp_bat8_logits_host_;
    std::vector<uint16_t>                                              mtp_top256_val_host_;
    std::vector<int32_t>                                               mtp_top256_idx_host_;

    struct macro_2048_rank_buffers {
        bool      allocated       = false;
        mc_buffer residual;
        mc_buffer residual_alt;
        mc_buffer attn_full;
        mc_buffer moe_partial;
        mc_buffer ar_recv;
        mc_buffer tmp_x;
        mc_buffer tmp_q;
        mc_buffer mhc_pre_a;
        mc_buffer mhc_pre_b;
        mc_buffer mhc_post_a;
        mc_buffer mhc_post_b;
        mc_buffer mhc_comb_a;
        mc_buffer mhc_comb_b;
        mc_buffer valid_mask;
        mc_buffer selected;
        mc_buffer blocks;
        std::array<mc_buffer, 3> verify_carry{};
        mc_buffer meta_slab;
        size_t    meta_slot_bytes = 0;
        std::array<std::array<dsv41_rank_buffers::ratio_meta_bufs, 3>, 8> meta_chunks{};
    };
    bool                                 ensure_macro_2048_resources();
    std::vector<macro_2048_rank_buffers> macro_2048_bufs_;

    // SP4 (2x256 / 1x256 tokens/chip) Replicated 64-Head Prefill resources & static plan
    struct sp4_2048_rank_buffers {
        bool      allocated = false;
        mc_buffer swa_scratch;
        mc_buffer swa_scale_scratch;
        mc_buffer zero_512;
        mc_buffer dummy_res;
        mc_buffer dummy_pre;
        mc_buffer dummy_post;
        mc_buffer dummy_comb;
        mc_buffer tmp_q_rep;
        mc_buffer init_mhc_post;
        mc_buffer init_mhc_pre;
        mc_buffer init_mhc_comb;
    };
    struct sp4_2048_layer_exec {
        dsv41_kernel_call kv_append[2]{};
        dsv41_kernel_call attn_rep[2]{};
        dsv41_kernel_call mid_x_ag{};
        dsv41_kernel_call moe_sp4{};
    };
    struct sp4_2048_rank_plan {
        bool                                          ready = false;
        std::array<sp4_2048_layer_exec, DSV41_LAYERS> layers{};
        dsv41_kernel_call                             c2c_shift{};
        dsv41_kernel_call                             c2c_shift_32{};
        dsv41_kernel_call                             c2c_ag_320k{};
        dsv41_kernel_call                             c2c_r3_to_r0{};
        dsv41_kernel_call                             c2c_r3_to_all{};
        dsv41_kernel_call                             emb_bcast4{};
    };
    bool                              alloc_layer_swa_pool(int rank, int layer, int group_idx, int idx_in_group,
                                                           size_t swa_rows_a, dsv41_persistent_kv_pool & ka,
                                                           const std::vector<uint8_t> & init_swa_scale);
    bool                              alloc_layer_main_pool(int rank, int layer, int eff_cap_ctx, int max_bucket,
                                                            int pool_slots, bool use_trash,
                                                            dsv41_persistent_kv_pool & ka);
    void                              attach_sb_kv_inputs(const dsv41_persistent_kv_pool & ka, int group_idx,
                                                          int base_layer,
                                                          std::map<std::string, mc_io_tensor> & in_s) const;
    bool                              ensure_sp4_2048_resources();
    bool                              bind_sp4_layer_chunk_io(int l, int gr, int ci, int n_ci, size_t kLocal, size_t h_b,
                                                              const dsv41_layer_spec & lspec, const mc_kernel_handle * k_kv,
                                                              const mc_kernel_handle * k_at, bool pp_odd,
                                                              dsv41_kernel_call & out_kv, dsv41_kernel_call & out_at);
    bool                              stage_sp4_chunk_embeddings(const sp4_2048_rank_plan & plan, const uint16_t * shm_emb,
                                                                 int gr, int kMacro, int kLocal, int n_valid, bool async_stream);
    void                              stage_sp4_meta_slab(int sl, int start_pos, int n_ci, int gr, const int c_valid[2],
                                                          int context_len, int kv_max_b, bool ced_enc_only, bool async_stream);
    bool                              run_sp4_layer_kv_prepass(const sp4_2048_rank_plan & plan, uint8_t * sym_u8, int l,
                                                               const dsv41_layer_spec & lspec, int gr, int last_gr, int sl,
                                                               int start_pos, int n_valid, int kLocal, int n_ci,
                                                               const int c_valid[2], int context_len, int kv_max_b,
                                                               size_t h_b, bool use_t1024, bool ced_l20, bool async_stream);
    bool                              build_sp4_exec_plan_impl(int macro_rows, std::vector<sp4_2048_rank_plan> & plans);
    bool                              build_sp4_2048_exec_plan();
    bool                              build_sp4_1024_exec_plan();
    bool                              stage_sp4_ced_dec_tail(int gr, int n_valid, int dec_tail_req,
                                                             uint8_t * shm_u8, const std::function<void()> & barrier,
                                                             int kLocal = 512);
    std::vector<sp4_2048_rank_buffers> sp4_2048_bufs_;
    std::vector<sp4_2048_rank_plan>    sp4_2048_plans_;
    std::vector<sp4_2048_rank_plan>    sp4_1024_plans_;

    // Mega-NVFP4 Verify & Prefill private lifecycle helpers and state.
    bool load_mega_verify_kernels();
    void release_mega_verify();
    bool build_mb_mega_verify_plan(int mode_idx, int b_idx);
    bool prepare_mb_mega_verify_step(int                                         mode_idx,
                                     int                                         b_idx,
                                     const uint16_t *                            req_major_emb_bf16,
                                     const std::vector<dsv41_batched_seq_item> & items,
                                     int                                         context_len);
    bool run_mb_mega_lm_and_dspark_tails(int             mode_idx,
                                         int             b_idx,
                                         int             bank,
                                         const uint8_t * shm_u8,
                                         size_t          off_tap,
                                         bool            run_dspark_tail,
                                         int             lm_rows,
                                         int             mp_rows);
    void stage_mb_mega_dspark_seeds(int                              bank,
                                    int                              mp_rows,
                                    int                              n_stages,
                                    const dsv41_mp_seed_stage_desc * stages,
                                    const mb_tail_io *               tail_io);
    bool run_mb_mega_dspark_tail_chunks(int                           mode_idx,
                                        int                           b_idx,
                                        int                           bank,
                                        uint8_t *                     shm_u8,
                                        int                           chunk_mp,
                                        const std::function<void()> & barrier,
                                        const mb_tail_io *            tail_io);
    bool gather_and_run_mb_mega_tails(int                           mode_idx,
                                      int                           b_idx,
                                      int                           bank,
                                      uint16_t *                    shm_scratch_bf16,
                                      bool                          run_dspark_tail,
                                      const std::function<void()> & barrier,
                                      const mb_tail_io *            tail_io,
                                      int &                         out_lm_rows,
                                      int &                         out_mp_rows);
    bool gather_and_run_mb_mega_tails_chunked(int                           mode_idx,
                                              int                           b_idx,
                                              int                           bank,
                                              uint16_t *                    shm_scratch_bf16,
                                              bool                          run_dspark_tail,
                                              const std::function<void()> & barrier,
                                              const mb_tail_io *            tail_io,
                                              int &                         out_lm_rows,
                                              int &                         out_mp_rows);
    bool load_mega_prefill_kernels();
    void release_mega_prefill();
    bool build_mega_prefill_plan();
    bool prepare_mega_prefill_chunk(int              slot_id,
                                    int              start_pos,
                                    const uint16_t * emb_bf16,
                                    int              n_valid,
                                    int              n_steps,
                                    int              context_len,
                                    bool             ced_enc_only);
    bool stage_mega_prefill_ced_dec_tail(int                           gr,
                                         int                           n_valid,
                                         int                           dec_tail_req,
                                         int                           n_steps,
                                         uint8_t *                     shm_u8,
                                         const std::function<void()> & barrier);
    std::unique_ptr<dsv41_mega_verify_state>  mega_verify_;
    std::unique_ptr<dsv41_mega_prefill_state> mega_prefill_;

    uint16_t *                           ensure_ar_host_ptr(int rank, size_t elems);
    uint16_t *                           ar_host_ptr(int rank);
    std::unique_ptr<dsv41_mp_coordinator> mp_;
    std::vector<std::vector<uint16_t>>   ar_host_buf_;
    std::vector<void *>                  ar_host_pinned_;
    std::vector<size_t>                  ar_host_pinned_bytes_;
    std::vector<mc_buffer>               neulink_dummy_io_;

    std::array<std::vector<float>, 3>    rope_cos_tbl_;
    std::array<std::vector<float>, 3>    rope_sin_tbl_;
    int                                  rope_max_pos_  = 0;
    int                                  max_kv_slots_  = 1;
    int                                  kv_slots_cap_  = 8192;
    bool                                 attn_need_rep_  = false;
    bool                                 attn_need_tp4_  = false;
    bool                                 macro_attn_tp4_ = false;
    std::array<bool, DSV41_NUM_BUCKETS>  bucket_attn_tp4_{};
    bool                                 mtp_attn_tp4_       = false;
    int                                  sp4_last_valid_mask_= 2048;
    struct ced_dec_tail_state {
        int                   n_rows = 0;
        std::vector<uint16_t> residual;  // [n_rows, 4, hidden] BF16
        std::vector<uint16_t> ar_recv;   // [n_rows, hidden] BF16
        std::vector<float>    pre;       // [n_rows, 4] FP32
        std::vector<float>    post;      // [n_rows, 4] FP32
        std::vector<float>    comb;      // [n_rows, 4, 4] FP32
    };
    ced_dec_tail_state                   ced_dec_tail_{};
    size_t                               attn_q_cols_        = 32768u;
    bool                                 ready_              = false;
};

bool dsv41_pread_file_slice(const std::string & path, uint64_t offset, void * dst, size_t bytes);

vocab_shard_top1 dsv41_markov_shard_argmax_topk(const uint16_t * base_bf16,
                                                const float *    head_f32,
                                                const float *    prev_emb_f32,
                                                int              v_shard,
                                                int              mrank,
                                                int              vocab_offset,
                                                int              k_cand);

}  // namespace axera

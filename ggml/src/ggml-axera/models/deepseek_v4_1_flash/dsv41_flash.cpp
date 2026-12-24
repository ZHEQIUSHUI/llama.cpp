// Axera NPU backend: DeepSeek-V4.1-Flash model adapter
// Active production path: 4xAX8860 AXCL-MP4 + P4 Super-Graph + Zero-Replay Carry + Official CED 20L + 3L DSpark MTP.
#include "../model.h"
#include "../../core/argmax_state.h"
#include "../../core/comm.h"
#include "../../core/multichip_sched.h"
#include "../../ops/llm.h"
#include "dsv41_engine.h"
#include "dsv41_mp.h"
#include "dsv41_plan.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace axera {

namespace {

struct dsv41_slot_seed_info {
    int  n_rows             = 0;
    int  base_pos           = 0;
    bool pending_commit     = false;
    bool worker_staged      = false;
    int  accepted_to_commit = 0;
};

struct dsv41_seq_span {
    int32_t          seq_id    = 0;
    int              slot_id   = 0;
    int              start_pos = 0;
    std::vector<int> rows;
};

struct dsv41_pending_step {
    int                  slot_id        = 0;
    dsv41_tribucket_step st;
    std::vector<int>     batch_rows;
    int                  orig_start_pos = 0;
};

// [P0] Per-slot EMA acceptance controller for adaptive speculative window K in {3, 5, 7}.
struct dsv41_slot_spec_ctrl {
    float   ema_accept_rate = 0.65f;  // warm start so initial steps evaluate full window
    int32_t last_draft_k    = 0;
    int32_t rounds          = 0;

    void reset() {
        ema_accept_rate = 0.65f;
        last_draft_k    = 0;
        rounds          = 0;
    }

    void record_accept(int32_t n_accepted) {
        if (last_draft_k <= 0) return;
        const float rate = std::clamp(static_cast<float>(n_accepted) / static_cast<float>(last_draft_k), 0.0f, 1.0f);
        ema_accept_rate  = (rounds == 0) ? (0.5f * ema_accept_rate + 0.5f * rate)
                                         : (0.75f * ema_accept_rate + 0.25f * rate);
        rounds++;
        last_draft_k = 0;
    }
};

// [P2a] Zero-alloc fixed 16K direct-mapped 3-gram index per slot (O(1) lookup even at 128K/256K).
struct dsv41_slot_ngram_table {
    static constexpr int kTableSize = 16384;
    static constexpr int kTableMask = kTableSize - 1;

    std::array<int32_t, kTableSize> pos_by_hash{};
    int32_t                         indexed_upto = 0;

    dsv41_slot_ngram_table() { reset(); }

    void reset() {
        pos_by_hash.fill(-1);
        indexed_upto = 0;
    }

    static uint32_t hash3(int32_t t0, int32_t t1, int32_t t2) {
        uint32_t h = static_cast<uint32_t>(t0) * 2654435761u;
        h ^= static_cast<uint32_t>(t1) * 2246822519u;
        h ^= static_cast<uint32_t>(t2) * 3266489917u;
        h ^= h >> 15;
        return h & static_cast<uint32_t>(kTableMask);
    }

    void update(const int32_t * tokens, int32_t n_tokens) {
        if (!tokens || n_tokens < 4) {
            if (indexed_upto > 0) reset();
            return;
        }
        if (n_tokens < indexed_upto) {
            reset();
        }
        const int32_t end_p = n_tokens - 3;
        for (int32_t p = indexed_upto; p < end_p; ++p) {
            pos_by_hash[hash3(tokens[p], tokens[p + 1], tokens[p + 2])] = p;
        }
        indexed_upto = std::max(indexed_upto, end_p);
    }

    int lookup(const int32_t * tokens, int32_t n_tokens, int32_t anchor_token,
               int lim, int32_t * out_drafts) {
        if (!tokens || n_tokens < 4 || lim <= 0 || !out_drafts) return 0;
        update(tokens, n_tokens);
        const int32_t k0 = tokens[n_tokens - 2];
        const int32_t k1 = tokens[n_tokens - 1];
        const int32_t p  = pos_by_hash[hash3(k0, k1, anchor_token)];
        if (p >= 0 && p + 3 < n_tokens &&
            tokens[p] == k0 && tokens[p + 1] == k1 && tokens[p + 2] == anchor_token) {
            const int32_t avail = n_tokens - (p + 3);
            if (avail >= 3) {
                const int take = std::min<int>(lim, static_cast<int>(avail));
                for (int i = 0; i < take; ++i) out_drafts[i] = tokens[p + 3 + i];
                return take;
            }
        }
        // Bounded 4K tail fallback in case of hash collision on very recent text.
        const int32_t lo = std::max<int32_t>(0, n_tokens - 4096);
        for (int32_t q = n_tokens - 4; q >= lo; --q) {
            if (tokens[q] == k0 && tokens[q + 1] == k1 && tokens[q + 2] == anchor_token) {
                const int32_t avail = n_tokens - (q + 3);
                if (avail >= 3) {
                    const int take = std::min<int>(lim, static_cast<int>(avail));
                    for (int i = 0; i < take; ++i) out_drafts[i] = tokens[q + 3 + i];
                    return take;
                }
            }
        }
        return 0;
    }
};

struct dsv41_slot_state_hdr {
    uint32_t magic;            // 0x31345644u ("DV41")
    uint32_t version;          // 1u
    int32_t  context_len;
    int32_t  n_tokens;
    int32_t  carry_pending;
    int32_t  carry_valid;
    int32_t  carry_committed;
    int32_t  n_slot_tokens;
    int32_t  has_carry_bf16;
    int32_t  swa_rows;
    int32_t  src_rows[4];
    uint32_t flags;
    uint32_t reserved;
};

struct dsv41_flash_model final : model {
    const manifest &                                   man;
    graph_names                                        names;
    std::unique_ptr<comm_group>                        comm;
    std::unique_ptr<multichip_scheduler>               sched;
    dsv41_rank_engine                                  engine;
    dsv41_safetensors_index                            ckpt_index;
    dsv41_dspark_state                                 tx;
    std::array<dsv41_dspark_state, DSV41_MAX_SLOTS>    slot_tx{};
    std::array<std::vector<int32_t>, DSV41_MAX_SLOTS>      slot_tokens{};
    std::array<dsv41_slot_seed_info, DSV41_MAX_SLOTS>      slot_seed{};
    std::array<dsv41_slot_spec_ctrl, DSV41_MAX_SLOTS>      slot_spec_ctrl{};
    std::array<dsv41_slot_ngram_table, DSV41_MAX_SLOTS>    slot_ngram{};

    std::vector<uint16_t> host_emb_scratch;
    std::vector<uint16_t> step_emb_scratch;
    std::vector<int32_t>  out_rows_scratch;
    std::vector<int32_t>        pub_ids_scratch;
    std::vector<float>          pub_vals_scratch;
    std::vector<dsv41_row_topk> pub_topk_scratch;
    std::vector<dsv41_row_topk> mega_topk_scratch;

    static constexpr int  kSpinIters      = 4096;
    static constexpr bool kAsyncOverlap   = true;
    static constexpr int  kSp4PartialMin  = 96;
    static constexpr int  kCedDecTailRows = 8;

    bool enable_ngram      = true;
    bool enable_fast_ngram = true;
    bool enable_adaptive_k = true;
    bool enable_ced        = true;
    bool enable_dspark     = true;
    int  context_len       = 4096;
    bool ready             = false;

    explicit dsv41_flash_model(const manifest & m) : man(m) {
        const int       world   = std::max(1, m.mc.world);
        const comm_mode mode    = world == 1 ? comm_mode::NONE : parse_comm_mode(m.mc.comm_mode);
        const char *    ced_env = std::getenv("GGML_AXERA_DSV41_CED");
        const bool      ced_on  = !(ced_env && ced_env[0] && std::atoi(ced_env) == 0);

        const char * ak_env = std::getenv("GGML_AXERA_DSV41_ADAPTIVE_K");
        enable_adaptive_k   = !(ak_env && ak_env[0] && std::atoi(ak_env) == 0);
        const char * fn_env = std::getenv("GGML_AXERA_DSV41_FAST_NGRAM");
        enable_fast_ngram   = !(fn_env && fn_env[0] && std::atoi(fn_env) == 0);
        enable_ced    = ced_on && (m.has("ced_kv_proj") || m.has("ced_l20_kv_write"));
        enable_dspark = dsv41_dspark_draft_enabled() &&
                        (m.has("dspark.draft") || m.has("dspark_mtp_attn_t8") || !m.aot_manifest_path.empty());
        context_len   = (int) (m.context > 0 ? m.context : 4096);

        comm  = std::make_unique<comm_group>(comm_options{ world, mode, kSpinIters, resolve_ar_mode_from_env() });
        sched = std::make_unique<multichip_scheduler>(sched_config{ world, kSpinIters > 0, kSpinIters, kAsyncOverlap });

        dsv41_dspark_draft_callbacks cbs;
        cbs.available   = &dsv41_flash_model::cb_dspark_available;
        cbs.draft       = &dsv41_flash_model::cb_dspark_draft;
        cbs.on_accept   = &dsv41_flash_model::cb_dspark_accept;
        cbs.on_reset    = &dsv41_flash_model::cb_dspark_reset;
        cbs.draft_batch = &dsv41_flash_model::cb_dspark_draft_batch;
        cbs.user_data   = this;
        dsv41_register_dspark_draft_callbacks(cbs);
    }

    ~dsv41_flash_model() override {
        dsv41_unregister_dspark_draft_callbacks(this);
    }

    // -------------------------------------------------------------------------
    // DSpark MTP seed staging & draft callbacks (MP4 unified path)
    // -------------------------------------------------------------------------
    void collect_worker_staged_commits(std::vector<dsv41_mp_commit_desc> & out, int only_slot = -1) {
        const int lo = (only_slot >= 0) ? std::clamp(only_slot, 0, DSV41_MAX_SLOTS - 1) : 0;
        const int hi = (only_slot >= 0) ? lo : (DSV41_MAX_SLOTS - 1);
        for (int sl = lo; sl <= hi; ++sl) {
            auto & sd = slot_seed[(size_t) sl];
            if (!sd.pending_commit || !sd.worker_staged || sd.n_rows <= 0) continue;
            const int cnt = (sd.accepted_to_commit > 0) ? std::clamp(sd.accepted_to_commit, 1, sd.n_rows) : sd.n_rows;
            out.push_back({ sl, cnt, sd.base_pos });
            sd = {};
        }
    }

    void flush_worker_staged_commits(int only_slot = -1) {
        if (!engine.dspark_mtp_ready()) return;
        std::vector<dsv41_mp_commit_desc> commits;
        collect_worker_staged_commits(commits, only_slot);
        if (!commits.empty()) {
            engine.commit_and_propose_dspark_mp(commits, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        }
    }

    static int try_ngram_lookup(const int32_t * prompt_tokens, int32_t n_prompt,
                                int32_t anchor_token, int lim, int32_t * out_drafts) {
        if (!prompt_tokens || n_prompt < 4 || lim <= 0 || !out_drafts) return 0;
        const int32_t k0 = prompt_tokens[n_prompt - 2];
        const int32_t k1 = prompt_tokens[n_prompt - 1];
        for (int32_t p = n_prompt - 4; p >= 0; --p) {
            if (prompt_tokens[p] == k0 && prompt_tokens[p + 1] == k1 && prompt_tokens[p + 2] == anchor_token) {
                const int32_t avail = n_prompt - (p + 3);
                if (avail >= 4) {
                    const int take = std::min<int>(lim, (int) avail);
                    for (int i = 0; i < take; ++i) out_drafts[i] = prompt_tokens[p + 3 + i];
                    return take;
                }
            }
        }
        return 0;
    }

    static int cb_dspark_available(void * ud) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self || (!dsv41_dspark_draft_enabled() && !dsv41_ngram_draft_enabled())) return 0;
        return self->enable_dspark ? 1 : 0;
    }

    static int cb_dspark_draft(void * ud, int32_t seq_id, const int32_t * prompt_tokens, int32_t n_prompt,
                               int32_t anchor_token, int32_t anchor_pos, int32_t n_max, int32_t * out_drafts) {
        int32_t n_got = 0;
        cb_dspark_draft_batch(ud, 1, &seq_id, &prompt_tokens, &n_prompt,
                              &anchor_token, &anchor_pos, &n_max, &out_drafts, &n_got);
        return n_got;
    }

    static void cb_dspark_draft_batch(void * ud, int32_t n_seqs, const int32_t * seq_ids,
                                      const int32_t * const * prompt_tokens, const int32_t * n_prompts,
                                      const int32_t * anchor_tokens, const int32_t * anchor_pos,
                                      const int32_t * n_max_per_seq, int32_t * const * out_drafts,
                                      int32_t * out_n_drafts) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self || n_seqs <= 0 || !seq_ids || !anchor_tokens || !anchor_pos ||
            !n_max_per_seq || !out_drafts || !out_n_drafts) {
            return;
        }
        self->init_once();

        struct mtp_req { int out_idx; int slot_id; int32_t anchor; int32_t pos; int lim; int32_t * dst; };
        std::vector<mtp_req> mtp_pending;
        mtp_pending.reserve((size_t) n_seqs);

        std::vector<dsv41_mp_commit_desc> mp_commits;
        self->collect_worker_staged_commits(mp_commits, n_seqs == 1 ? std::clamp(seq_ids[0] % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1) : -1);

        const bool has_t6 = self->engine.batched_attn_carry_ready(DSV41_BUCKET_IDX_T6);
        for (int32_t i = 0; i < n_seqs; ++i) {
            out_n_drafts[i] = 0;
            const int sl     = std::clamp(seq_ids[i] % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
            const int base_k = dsv41_adaptive_draft_k((int) n_seqs, (int) n_max_per_seq[i]);
            if (base_k <= 0 || !out_drafts[i]) continue;
            if (self->enable_ngram) {
                // C=1 N-gram matches up to k=7 (1+7=8 -> T=8 Super-Block), bypassing MTP completely.
                const int       ngram_lim = (n_seqs == 1) ? std::min(7, (int) n_max_per_seq[i]) : base_k;
                const int32_t * p_tok     = prompt_tokens ? prompt_tokens[i] : nullptr;
                const int32_t   p_len     = n_prompts ? n_prompts[i] : 0;
                const int       take      = self->enable_fast_ngram
                    ? self->slot_ngram[(size_t) sl].lookup(p_tok, p_len, anchor_tokens[i], ngram_lim, out_drafts[i])
                    : try_ngram_lookup(p_tok, p_len, anchor_tokens[i], ngram_lim, out_drafts[i]);
                if (take > 0) {
                    out_n_drafts[i] = take;
                    self->slot_spec_ctrl[(size_t) sl].last_draft_k = take;
                    continue;
                }
            }
            // [P0] Adaptive MTP window K in {3, 5, 7} from per-slot EMA acceptance rate.
            int lim = base_k;
            if (self->enable_adaptive_k && n_seqs == 1 && base_k > 3) {
                const float ema = self->slot_spec_ctrl[(size_t) sl].ema_accept_rate;
                if (ema >= 0.62f) {
                    lim = base_k;                                                // high acceptance: full K=7 (V8) / K=5 (V6)
                } else if (ema >= 0.40f && has_t6) {
                    lim = std::min(base_k, DSV41_DSPARK_BLOCK_SIZE);             // mid acceptance: 1-Pass K=5 -> T=6
                } else {
                    lim = std::min(base_k, 3);                                   // low acceptance: cheap T=4 Verify
                }
            }
            self->slot_spec_ctrl[(size_t) sl].last_draft_k = lim;
            mtp_pending.push_back({ (int) i, sl, anchor_tokens[i], anchor_pos[i], lim, out_drafts[i] });
        }

        if (mtp_pending.empty() || !dsv41_dspark_draft_enabled() || !self->engine.dspark_mtp_ready()) {
            if (!mp_commits.empty() && self->engine.dspark_mtp_ready()) {
                self->engine.commit_and_propose_dspark_mp(mp_commits, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            }
            return;
        }

        const bool   use_bat4  = self->engine.dspark_mtp_batched_ready();
        const bool   use_bat8  = self->engine.dspark_mtp_batched8_ready();
        const size_t max_chunk = (use_bat8 && mtp_pending.size() >= 5)
            ? (size_t) DSV41_DSPARK_MTP_BATCH8_SEQS
            : ((use_bat4 || use_bat8) ? (size_t) DSV41_DSPARK_MTP_BATCH_SEQS : 1u);

        for (size_t off = 0; off < mtp_pending.size(); ) {
            const int cnt = (int) std::min<size_t>(max_chunk, mtp_pending.size() - off);
            std::array<int, DSV41_DSPARK_MTP_BATCH8_SEQS>       c_slots{};
            std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_anch{};
            std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_pos{};
            std::array<int, DSV41_DSPARK_MTP_BATCH8_SEQS>       c_lims{};
            std::array<int32_t *, DSV41_DSPARK_MTP_BATCH8_SEQS> c_outs{};
            std::array<int32_t, DSV41_DSPARK_MTP_BATCH8_SEQS>   c_got{};
            for (int k = 0; k < cnt; ++k) {
                const auto & r      = mtp_pending[off + (size_t) k];
                c_slots[(size_t) k] = r.slot_id;
                c_anch[(size_t) k]  = r.anchor;
                c_pos[(size_t) k]   = r.pos;
                c_lims[(size_t) k]  = r.lim;
                c_outs[(size_t) k]  = r.dst;
            }
            if (self->engine.commit_and_propose_dspark_mp(
                    mp_commits, cnt, c_slots.data(), c_anch.data(), c_pos.data(),
                    c_lims.data(), c_outs.data(), c_got.data())) {
                for (int k = 0; k < cnt; ++k) {
                    const auto & req = mtp_pending[off + (size_t) k];
                    out_n_drafts[req.out_idx] = c_got[(size_t) k];
                    self->slot_spec_ctrl[(size_t) req.slot_id].last_draft_k = c_got[(size_t) k];
                }
            }
            mp_commits.clear();
            off += (size_t) cnt;
        }
    }

    static void cb_dspark_accept(void * ud, int32_t seq_id, int32_t n_accepted) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self || !self->ready) return;
        const int sl = std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        self->slot_spec_ctrl[(size_t) sl].record_accept(n_accepted);
        auto &    sd = self->slot_seed[(size_t) sl];
        if (sd.pending_commit && sd.worker_staged && sd.n_rows > 0) {
            sd.accepted_to_commit = std::clamp(n_accepted + 1, 1, sd.n_rows);
        }
    }

    static void cb_dspark_reset(void * ud, int32_t seq_id, int32_t pos_from) {
        auto * self = static_cast<dsv41_flash_model *>(ud);
        if (!self) return;
        const int sl = std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        self->slot_seed[(size_t) sl] = {};
        if (pos_from <= 0) {
            self->slot_tokens[(size_t) sl].clear();
            self->slot_tx[(size_t) sl].committed_pos = 0;
            self->slot_tx[(size_t) sl].carry_pending = false;
            self->slot_spec_ctrl[(size_t) sl].reset();
            self->slot_ngram[(size_t) sl].reset();
        }
        if (self->ready) {
            self->engine.reset_dspark_window_kv(sl, pos_from);
            if (pos_from <= 0) self->engine.reset_slot_carry(sl);
        }
    }

    // -------------------------------------------------------------------------
    // Engine & runtime initialization (fail-fast MP4 Super-Graph)
    // -------------------------------------------------------------------------
    void init_once() {
        if (ready) return;
        ready = true;

        const char * aot_env = std::getenv("GGML_AXERA_AOT_MANIFEST");
        const std::string aot_path = !man.aot_manifest_path.empty()
            ? man.aot_manifest_path
            : (aot_env && aot_env[0] ? std::string(aot_env) : std::string());

        dsv41_engine_config cfg;
        dsv41_aot_manifest  aot;
        if (!aot_path.empty() && dsv41_load_aot_manifest_file(aot_path, comm->world(), aot)) {
            cfg         = dsv41_engine_config_from_aot_manifest(aot, man.dir, comm->world(), comm->world() > 1);
            context_len = aot.context_len > 0 ? aot.context_len : context_len;
        } else {
            cfg.world       = comm->world();
            cfg.dir         = man.dir;
            cfg.rank_dirs   = man.mc.rank_dirs;
            cfg.prefer_axcl = (cfg.world > 1);
            for (const auto & [role, kd] : man.kernels) cfg.role_files[role] = kd.file;
        }

        const int max_slots = std::clamp((int) std::max<uint32_t>(1u, axera_n_seq_max()), 1, DSV41_MAX_SLOTS);
        cfg.double_buf      = (max_slots >= 2);
        enable_ngram        = dsv41_ngram_draft_enabled();

        const char * ckpt = std::getenv("GGML_AXERA_DSV41_CHECKPOINT");
        if (!ckpt || !ckpt[0]) ckpt = std::getenv("GGML_AXERA_CHECKPOINT_DIR");
        const std::string ckpt_dir_str = (ckpt && ckpt[0]) ? std::string(ckpt) : std::string();
        if (!ckpt_dir_str.empty()) {
            if (ckpt_index.load_dir(ckpt_dir_str)) {
                GGML_LOG_INFO("axera dsv41: indexed %zu safetensors (zero-mmap pread)\n", ckpt_index.tensor_count());
            } else {
                std::fprintf(stderr, "[dsv41] ERROR: failed to load safetensors index from checkpoint dir\n");
                std::fflush(stderr);
            }
        }

        if (!engine.init_mp(cfg, aot_path, ckpt_dir_str)) {
            std::fprintf(stderr, "[dsv41] FATAL: 4-process AXCL-MP4 init failed\n");
            std::fflush(stderr);
            std::abort();
        }
        const int max_bucket = std::max(engine.max_loaded_bucket_rows(0),
                                        engine.max_batched_bucket_rows(/*need_tails=*/false, /*require_carry=*/true));
        engine.init_persistent_kv_pool(context_len, max_bucket, max_slots);
        if (ckpt_index.loaded()) {
            engine.load_checkpoint_weights(ckpt_index, /*force_in_sim=*/false);
        }

        static constexpr int kBatBuckets[] = { 0, 1, 2, 3, DSV41_BUCKET_IDX_T1, DSV41_BUCKET_IDX_T4, DSV41_BUCKET_IDX_T6 };
        for (int bi : kBatBuckets) {
            if (engine.batched_attn_carry_ready(bi)) {
                engine.build_batched_exec_plan(bi, enable_dspark, /*use_carry_pool=*/true);
            }
        }
        host_emb_scratch.reserve((size_t) DSV41_PREFILL_WAVE_ROWS * DSV41_HIDDEN);

        GGML_LOG_INFO("axera dsv41: world=%d backend=axcl-mp4 kernels/rank=%d ctx=%d max_slots=%d lm_mxfp8=%d dspark_mtp=%d ced=%d ngram=%d\n",
                      comm->world(), engine.loaded_kernel_count(0), context_len, max_slots,
                      (int) engine.using_mxfp8_lm_head(0), (int) engine.dspark_mtp_ready(),
                      (int) enable_ced, (int) enable_ngram);
    }

    // -------------------------------------------------------------------------
    // Compute helpers (flat, single-responsibility, unified C=1..8 path)
    // -------------------------------------------------------------------------
    std::vector<uint16_t> pipe_emb_buf_[2];
    std::atomic<int>      pipe_emb_ready_chunks_{ 0 };
    std::atomic<int>      pipe_emb_consumed_chunks_{ 0 };
    std::atomic<bool>     pipe_emb_cancel_{ false };
    std::atomic<bool>     pipe_emb_ok_{ true };
    bool                  pipe_emb_active_ = false;
    std::thread           pipe_emb_thr_;

    void join_pipe_embed() {
        if (pipe_emb_thr_.joinable()) {
            pipe_emb_cancel_.store(true, std::memory_order_release);
            pipe_emb_thr_.join();
        }
        pipe_emb_active_ = false;
    }

    const uint16_t * acquire_pipe_chunk(int chunk_idx) {
        while (pipe_emb_ready_chunks_.load(std::memory_order_acquire) <= chunk_idx) {
            std::this_thread::yield();
        }
        if (!pipe_emb_ok_.load(std::memory_order_relaxed)) return nullptr;
        return pipe_emb_buf_[chunk_idx & 1].data();
    }

    void release_pipe_chunk(int chunk_idx) {
        pipe_emb_consumed_chunks_.store(chunk_idx + 1, std::memory_order_release);
    }

    const char * active_embed_key() const {
        return ckpt_index.find("embed.weight") ? "embed.weight" : "model.embed_tokens.weight";
    }

    bool stage_host_embeddings_sync(const int32_t * tids, int stage_rows) {
        if (!ckpt_index.loaded() || !tids) return false;
        const size_t need_el = (size_t) stage_rows * DSV41_HIDDEN;
        if (host_emb_scratch.size() < need_el) host_emb_scratch.resize(need_el);
        return ckpt_index.pread_embedding_rows_bf16(
            active_embed_key(), tids, stage_rows, DSV41_HIDDEN, host_emb_scratch.data());
    }

    bool start_pipe_embed(const char * emb_key, const int32_t * tids, int stage_rows) {
        constexpr size_t kChunkEl = 2048u * (size_t) DSV41_HIDDEN;
        if (pipe_emb_buf_[0].size() < kChunkEl) pipe_emb_buf_[0].resize(kChunkEl);
        if (pipe_emb_buf_[1].size() < kChunkEl) pipe_emb_buf_[1].resize(kChunkEl);
        const int first_n = std::min(2048, stage_rows);
        if (!ckpt_index.pread_embedding_rows_bf16(emb_key, tids, first_n, DSV41_HIDDEN, pipe_emb_buf_[0].data())) {
            return false;
        }
        pipe_emb_ready_chunks_.store(1, std::memory_order_release);
        pipe_emb_consumed_chunks_.store(0, std::memory_order_release);
        pipe_emb_cancel_.store(false, std::memory_order_release);
        pipe_emb_ok_.store(true, std::memory_order_relaxed);
        pipe_emb_active_ = true;
        if (stage_rows <= 2048) return true;
        pipe_emb_thr_ = std::thread([this, emb_key, tids, stage_rows]() {
            const int n_chunks = (stage_rows + 2047) / 2048;
            for (int ci = 1; ci < n_chunks; ++ci) {
                while (pipe_emb_consumed_chunks_.load(std::memory_order_acquire) < ci - 1) {
                    if (pipe_emb_cancel_.load(std::memory_order_acquire)) return;
                    std::this_thread::yield();
                }
                if (pipe_emb_cancel_.load(std::memory_order_acquire)) return;
                const int off = ci * 2048;
                const int blk = std::min(2048, stage_rows - off);
                if (!ckpt_index.pread_embedding_rows_bf16(
                        emb_key, tids + off, blk, DSV41_HIDDEN, pipe_emb_buf_[ci & 1].data())) {
                    pipe_emb_ok_.store(false, std::memory_order_relaxed);
                    pipe_emb_ready_chunks_.store(n_chunks, std::memory_order_release);
                    return;
                }
                pipe_emb_ready_chunks_.store(ci + 1, std::memory_order_release);
            }
        });
        return true;
    }

    bool stage_embeddings(const ggml_cgraph * g, const ggml_tensor * x0, int stage_rows,
                          const int32_t * & out_tids, const int32_t * & out_pos) {
        join_pipe_embed();
        const auto & tensors = names.of(g);
        auto find_tensor = [&](const char * name) -> ggml_tensor * {
            auto it = tensors.find(name);
            if (it != tensors.end() && it->second) return it->second;
            for (int li = 0; li < g->n_leafs; ++li) {
                if (g->leafs[li] && std::strcmp(g->leafs[li]->name, name) == 0) return g->leafs[li];
            }
            return nullptr;
        };

        ggml_tensor * t_tok = find_tensor("inp_tokens");
        ggml_tensor * t_pos = find_tensor("inp_pos");
        out_tids = (t_tok && t_tok->data && t_tok->type == GGML_TYPE_I32) ? static_cast<const int32_t *>(t_tok->data) : nullptr;
        out_pos  = (t_pos && t_pos->data && t_pos->type == GGML_TYPE_I32) ? static_cast<const int32_t *>(t_pos->data) : nullptr;

        if (ckpt_index.loaded() && out_tids) {
            if (pipe_emb_buf_[0].empty() && engine.macro_prefill_2048_ready()) {
                constexpr size_t kChunkEl = 2048u * (size_t) DSV41_HIDDEN;
                pipe_emb_buf_[0].resize(kChunkEl);
                pipe_emb_buf_[1].resize(kChunkEl);
            }
            const bool use_pipe = (stage_rows >= 2048) && engine.macro_prefill_2048_ready();
            if (use_pipe) return start_pipe_embed(active_embed_key(), out_tids, stage_rows);
            if (stage_host_embeddings_sync(out_tids, stage_rows)) return true;
        }
        if (x0 && x0->data && (int) x0->ne[0] >= DSV41_HIDDEN) {
            host_emb_scratch.resize((size_t) stage_rows * DSV41_HIDDEN);
            if (x0->type == GGML_TYPE_BF16) {
                std::memcpy(host_emb_scratch.data(), x0->data, host_emb_scratch.size() * sizeof(uint16_t));
            } else if (x0->type == GGML_TYPE_F32) {
                const float * src = static_cast<const float *>(x0->data);
                for (size_t i = 0; i < host_emb_scratch.size(); ++i) host_emb_scratch[i] = f32_to_bf16(src[i]);
            }
            return true;
        }
        return false;
    }

    std::vector<dsv41_seq_span> partition_seq_spans(int n_tok, const int32_t * tids, const int32_t * pos_ptr) {
        std::vector<dsv41_seq_span> spans;
        const int32_t * sids = axera_ubatch_seq_ids(n_tok);
        const int max_sl = std::max(0, engine.kv_pool_slots() - 1);

        for (int i = 0; i < n_tok; ++i) {
            const int32_t sid = (sids && sids[i] >= 0) ? sids[i] : 0;
            const int     sl  = std::clamp((int) (sid % DSV41_MAX_SLOTS), 0, max_sl);
            auto it = std::find_if(spans.begin(), spans.end(), [sid](const dsv41_seq_span & sp) { return sp.seq_id == sid; });
            if (it == spans.end()) {
                const int sp0 = (pos_ptr && pos_ptr[i] >= 0) ? pos_ptr[i] : (int) std::max<int64_t>(0, slot_tx[(size_t) sl].committed_pos);
                spans.push_back({ sid, sl, sp0, { i } });
            } else {
                it->rows.push_back(i);
            }
            if (!tids) continue;
            const int p_i = (pos_ptr && pos_ptr[i] >= 0) ? pos_ptr[i] : (int) slot_tokens[(size_t) sl].size();
            if (p_i == 0) {
                slot_tokens[(size_t) sl].clear();
                slot_tx[(size_t) sl].committed_pos = 0;
                slot_tx[(size_t) sl].carry_pending = false;
                slot_seed[(size_t) sl] = {};
                engine.reset_dspark_window_kv(sl, 0);
                engine.reset_slot_carry(sl);
            }
            if ((int) slot_tokens[(size_t) sl].size() <= p_i) slot_tokens[(size_t) sl].resize((size_t) p_i + 1u, -1);
            slot_tokens[(size_t) sl][(size_t) p_i] = tids[i];
        }
        return spans;
    }

    int select_carry_bucket(int need_rows, bool allow_t1_t6) const {
        if (allow_t1_t6 && need_rows == 1 && engine.batched_attn_carry_ready(DSV41_BUCKET_IDX_T1)) {
            return DSV41_BUCKET_IDX_T1;
        }
        if (allow_t1_t6 && need_rows <= 4 && engine.batched_attn_carry_ready(DSV41_BUCKET_IDX_T4)) {
            return DSV41_BUCKET_IDX_T4;
        }
        if (allow_t1_t6 && need_rows <= 6 && engine.batched_attn_carry_ready(DSV41_BUCKET_IDX_T6)) {
            return DSV41_BUCKET_IDX_T6;
        }
        static constexpr int kCarryOrder[] = { 0, 1, 2, 3, 4, 5 };
        for (int cand : kCarryOrder) {
            if (DSV41_BUCKET_ROWS[cand] >= need_rows && engine.batched_attn_carry_ready(cand)) return cand;
        }
        return -1;
    }

    bool run_batched_group(const std::vector<dsv41_pending_step> & group, int bucket_idx,
                           bool run_tails, bool need_logits, bool staged_emb, int stage_rows,
                           bool in_graph_comm, const std::vector<int> & row_to_oi,
                           bool is_prefill_commit, bool & pub_filled) {
        const int bucket_rows = DSV41_BUCKET_ROWS[bucket_idx];
        std::vector<dsv41_batched_seq_item> b_items;
        b_items.reserve(group.size());
        int row_off = 0;
        for (const auto & ps : group) {
            b_items.push_back({ ps.slot_id, ps.st.start_pos, ps.st.valid_tokens, row_off });
            row_off += ps.st.valid_tokens;
        }

        if (staged_emb) {
            step_emb_scratch.assign((size_t) bucket_rows * DSV41_HIDDEN, 0);
            for (size_t ii = 0; ii < group.size(); ++ii) {
                const int dst0 = b_items[ii].dst_row_off;
                for (size_t k = 0; k < group[ii].batch_rows.size(); ++k) {
                    const int br   = group[ii].batch_rows[k];
                    const int dstR = dst0 + (int) k;
                    if (br < stage_rows && dstR < bucket_rows) {
                        std::memcpy(step_emb_scratch.data() + (size_t) dstR * DSV41_HIDDEN,
                                    host_emb_scratch.data() + (size_t) br * DSV41_HIDDEN,
                                    (size_t) DSV41_HIDDEN * sizeof(uint16_t));
                    }
                }
            }
        }

        flush_worker_staged_commits(group.size() == 1 ? group[0].slot_id : -1);

        const bool want_dspark = enable_dspark && engine.dspark_mtp_ready() &&
                                 dsv41_adaptive_draft_k((int) group.size(), 5) > 0;
        std::vector<dsv41_mp_seed_stage_desc> s_descs;
        bool stage_in_worker = false;
        if (run_tails && !is_prefill_commit && want_dspark) {
            bool all_fit = true;
            for (const auto & ps : group) {
                if ((int) ps.batch_rows.size() > DSV41_DSPARK_MTP_ROWS) { all_fit = false; break; }
            }
            if (all_fit) {
                s_descs.reserve(group.size());
                for (size_t ii = 0; ii < group.size(); ++ii) {
                    s_descs.push_back({ group[ii].slot_id, b_items[ii].dst_row_off, (int) group[ii].batch_rows.size() });
                }
                stage_in_worker = true;
            }
        }

        const bool skip_topk_d2h = []() {
            static const bool en = []() {
                const char * v = std::getenv("GGML_AXERA_DSV41_FAST_GREEDY_LOGITS");
                return !v || std::atoi(v) != 0;
            }();
            return en;
        }() && argmax_wanted() && (axera_n_seq_max() <= 1 || argmax_batch_all_greedy());
        std::vector<vocab_shard_top1> mega_top1;
        if (!engine.run_batched_mega_mp(DSV41_SHARED_BANK, staged_emb ? step_emb_scratch.data() : nullptr,
                                        bucket_rows, b_items, bucket_idx, context_len,
                                        in_graph_comm, run_tails, /*use_carry_pool=*/true,
                                        need_logits && run_tails, s_descs, mega_top1, want_dspark,
                                        skip_topk_d2h ? nullptr : &mega_topk_scratch)) {
            std::fprintf(stderr, "[dsv41] ERROR: run_batched_mega_mp failed (n_seq=%zu, T=%d, bi=%d, tails=%d)\n",
                         b_items.size(), bucket_rows, bucket_idx, run_tails ? 1 : 0);
            std::fflush(stderr);
            return false;
        }

        if (need_logits && run_tails) {
            for (size_t ii = 0; ii < group.size(); ++ii) {
                for (size_t k = 0; k < group[ii].batch_rows.size(); ++k) {
                    const int br = group[ii].batch_rows[k];
                    const int oi = (br >= 0 && br < (int) row_to_oi.size()) ? row_to_oi[(size_t) br] : -1;
                    if (oi < 0) continue;
                    const int row_in_b = std::clamp(b_items[ii].dst_row_off + (int) k, 0, bucket_rows - 1);
                    pub_ids_scratch[(size_t) oi]  = mega_top1[(size_t) row_in_b].id;
                    pub_vals_scratch[(size_t) oi] = mega_top1[(size_t) row_in_b].val;
                    if ((size_t) row_in_b < mega_topk_scratch.size() && mega_topk_scratch[(size_t) row_in_b].valid) {
                        pub_topk_scratch[(size_t) oi] = mega_topk_scratch[(size_t) row_in_b];
                    } else {
                        pub_topk_scratch[(size_t) oi].valid = false;
                    }
                    pub_filled                    = true;
                }
            }
        }

        if (run_tails && want_dspark) {
            for (size_t ii = 0; ii < group.size(); ++ii) {
                const auto & ps = group[ii];
                const int    sl = std::clamp(ps.slot_id, 0, DSV41_MAX_SLOTS - 1);
                if (stage_in_worker) {
                    slot_seed[(size_t) sl] = { (int) ps.batch_rows.size(), ps.orig_start_pos,
                                               !ps.batch_rows.empty(), !ps.batch_rows.empty(), 0 };
                } else {
                    engine.commit_dspark_main_x(sl, DSV41_SHARED_BANK, b_items[ii].dst_row_off,
                                                ps.st.valid_tokens, ps.orig_start_pos, sched.get());
                    slot_seed[(size_t) sl] = {};
                }
            }
        }
        return true;
    }

    int run_macro_prefill_2048(int slot_id, int start_pos, int n_tok, bool need_logits, bool in_graph_comm,
                               int emb_offset = 0, int * out_dec_tail_rows = nullptr) {
        if (out_dec_tail_rows) *out_dec_tail_rows = 0;
        if (!engine.macro_prefill_2048_ready()) return 0;
        const bool use_ced_macro = enable_ced && engine.ced_macro_prefill_2048_ready();
        const bool allow_partial = engine.mp_active() || engine.sp4_prefill_2048_ready();
        const bool dec_tail_on   = use_ced_macro && need_logits && allow_partial && engine.mp_active();
        const int  tail_mod      = n_tok % 2048;
        const bool can_dec_tail  = dec_tail_on && ((start_pos & 1) == 0) &&
                                   (n_tok >= std::max(kSp4PartialMin, kCedDecTailRows)) &&
                                   (tail_mod == 0 || tail_mod >= std::max(kSp4PartialMin, kCedDecTailRows));
        const int  reserve_tail  = can_dec_tail ? 0 : (need_logits ? 1 : 0);
        int        consumed      = 0;

        const bool use_pipe_chunks = pipe_emb_active_ && (emb_offset == 0);
        int pipe_ci = 0;
        while ((n_tok - consumed) >= 2048 + reserve_tail && ((start_pos + consumed) & 1) == 0) {
            const uint16_t * emb_ptr = use_pipe_chunks
                ? acquire_pipe_chunk(pipe_ci)
                : (host_emb_scratch.data() + (size_t) (emb_offset + consumed) * DSV41_HIDDEN);
            if (!emb_ptr) return -1;
            const int        rem_after    = n_tok - (consumed + 2048);
            const bool       even_after   = (((start_pos + consumed + 2048) & 1) == 0);
            const bool       next_full    = even_after && (rem_after >= 2048 + reserve_tail);
            const bool       next_partial = allow_partial && even_after && !next_full &&
                                            (can_dec_tail ? (rem_after >= std::max(kSp4PartialMin, kCedDecTailRows)) : (rem_after >= kSp4PartialMin + reserve_tail));
            const bool       is_first_c   = (consumed == 0);
            const bool       is_last_c    = !(next_full || next_partial);
            const bool       ced_enc_only = can_dec_tail ||
                                            (use_ced_macro && (!need_logits || (n_tok - consumed) >= 2048 + (dec_tail_on ? 1 : DSV41_CED_REPLAY_ROWS)));
            const int        dt_bits      = (can_dec_tail && is_last_c) ? ((kCedDecTailRows & 0xFF) << 20) : 0;
            const int        sp4_flags    = (is_first_c ? 1 : 0) | (is_last_c ? 2 : 0) | 4 | dt_bits;
            if (!engine.run_macro_prefill_2048_all_ranks_slot(slot_id, start_pos + consumed, emb_ptr,
                                                              context_len, *comm, *sched, in_graph_comm, ced_enc_only, sp4_flags)) {
                return -1;
            }
            if (use_pipe_chunks) { release_pipe_chunk(pipe_ci); ++pipe_ci; }
            consumed += 2048;
            if (can_dec_tail && is_last_c && out_dec_tail_rows) *out_dec_tail_rows = kCedDecTailRows;
        }
        if (allow_partial && ((start_pos + consumed) & 1) == 0) {
            const int tail_n = run_macro_prefill_partial_tail(
                slot_id, start_pos, n_tok, consumed, reserve_tail, emb_offset,
                need_logits, in_graph_comm, use_ced_macro, can_dec_tail,
                use_pipe_chunks, pipe_ci, out_dec_tail_rows);
            if (tail_n < 0) return -1;
            consumed += tail_n;
        }
        return consumed;
    }

    int run_macro_prefill_partial_tail(int slot_id, int start_pos, int n_tok, int consumed, int reserve_tail,
                                       int emb_offset, bool need_logits, bool in_graph_comm, bool use_ced_macro,
                                       bool can_dec_tail, bool use_pipe_chunks, int & pipe_ci,
                                       int * out_dec_tail_rows) {
        // Final partial SP4 chunk: consumes ALL remaining tokens (even or odd!) in 20L CED when dec_tail active.
        const int rem = n_tok - consumed - reserve_tail;
        if (can_dec_tail && rem >= std::max(kSp4PartialMin, kCedDecTailRows) && rem < 2048) {
            const uint16_t * emb_ptr = use_pipe_chunks
                ? acquire_pipe_chunk(pipe_ci)
                : (host_emb_scratch.data() + (size_t) (emb_offset + consumed) * DSV41_HIDDEN);
            if (!emb_ptr) return -1;
            static const bool sp4_t1024_en = []() {
                const char * v = std::getenv("GGML_AXERA_DSV41_SP4_T1024");
                return !v || std::atoi(v) != 0;
            }();
            const int t1024_bit = (sp4_t1024_en && rem <= 1024) ? (1 << 28) : 0;
            const int sp4_flags = (consumed == 0 ? 1 : 0) | 2 | 4 | ((rem & 0xFFF) << 8) | ((kCedDecTailRows & 0xFF) << 20) | t1024_bit;
            if (!engine.run_macro_prefill_2048_all_ranks_slot(slot_id, start_pos + consumed, emb_ptr,
                                                              context_len, *comm, *sched, in_graph_comm,
                                                              /*ced_enc_only=*/true, sp4_flags)) {
                return -1;
            }
            if (use_pipe_chunks) { release_pipe_chunk(pipe_ci); ++pipe_ci; }
            if (out_dec_tail_rows) *out_dec_tail_rows = kCedDecTailRows;
            return rem;
        }
        if (can_dec_tail || rem < kSp4PartialMin || rem >= 2048) return 0;
        const int  ced_rem   = n_tok - consumed - DSV41_CED_REPLAY_ROWS;
        const bool use_pced  = use_ced_macro && (!need_logits || ced_rem >= kSp4PartialMin);
        const int  partial_n = use_pced ? ((std::min(rem, need_logits ? ced_rem : rem) / 2) * 2) : ((rem / 256) * 256);
        if (partial_n < kSp4PartialMin) return 0;
        const uint16_t * emb_ptr   = host_emb_scratch.data() + (size_t) (emb_offset + consumed) * DSV41_HIDDEN;
        const int        sp4_flags = (consumed == 0 ? 1 : 0) | 2 | 4 | ((partial_n & 0xFFF) << 8);
        if (!engine.run_macro_prefill_2048_all_ranks_slot(slot_id, start_pos + consumed, emb_ptr,
                                                          context_len, *comm, *sched, in_graph_comm,
                                                          use_pced, sp4_flags)) {
            return -1;
        }
        return partial_n;
    }

    bool run_ced_decoder_tail_l20(const dsv41_seq_span & sp, int dec_tail_k, bool in_graph_comm,
                                  const std::vector<int> & row_to_oi, bool & pub_filled) {
        const int n_total = (int) sp.rows.size();
        const int k_tail  = std::min(dec_tail_k, n_total);
        const int max_b   = std::min(32, engine.max_batched_bucket_rows(/*need_tails=*/true, /*require_carry=*/true));
        if (k_tail <= 0 || max_b <= 0) return false;
        const bool want_dspark = enable_dspark && engine.dspark_mtp_ready() && dsv41_adaptive_draft_k(1, 5) > 0;
        for (int off = 0; off < k_tail; ) {
            const int  rem    = k_tail - off;
            const int  n_step = std::min(rem, max_b);
            const bool is_fin = (off + n_step >= k_tail);
            const int  bi     = select_carry_bucket(n_step, /*allow_t1_t6=*/true);
            if (bi < 0) return false;
            const int  b_rows = DSV41_BUCKET_ROWS[bi];
            const int  pos0   = sp.start_pos + (n_total - k_tail) + off;
            std::vector<dsv41_batched_seq_item> b_items = { { sp.slot_id, pos0, n_step, 0 } };
            std::vector<dsv41_mp_seed_stage_desc> s_descs;
            std::vector<vocab_shard_top1> mega_top1;
            if (!engine.run_batched_mega_mp(DSV41_SHARED_BANK, /*emb_bf16=*/nullptr, b_rows, b_items, bi, context_len,
                                            in_graph_comm, is_fin, /*use_carry_pool=*/true, is_fin,
                                            s_descs, mega_top1, want_dspark, &mega_topk_scratch,
                                            /*start_sb_group=*/7, /*tail_slice_off=*/off)) {
                return false;
            }
            if (!is_fin) {
                off += n_step;
                continue;
            }
            for (int k = 0; k < n_step; ++k) {
                const int br = sp.rows[(size_t) (n_total - k_tail + off + k)];
                const int oi = (br >= 0 && br < (int) row_to_oi.size()) ? row_to_oi[(size_t) br] : -1;
                if (oi < 0) continue;
                pub_ids_scratch[(size_t) oi]  = mega_top1[(size_t) k].id;
                pub_vals_scratch[(size_t) oi] = mega_top1[(size_t) k].val;
                const bool has_tk = (size_t) k < mega_topk_scratch.size() && mega_topk_scratch[(size_t) k].valid;
                pub_topk_scratch[(size_t) oi] = has_tk ? mega_topk_scratch[(size_t) k] : dsv41_row_topk{};
                pub_filled = true;
            }
            if (want_dspark) {
                engine.commit_dspark_main_x(sp.slot_id, DSV41_SHARED_BANK, 0, n_step, pos0, sched.get());
                slot_seed[(size_t) std::clamp(sp.slot_id, 0, DSV41_MAX_SLOTS - 1)] = {};
            }
            off += n_step;
        }
        return true;
    }

    void publish_logits(ggml_tensor * logits, int n_pub) {
        if (!logits || !logits->data || logits->type != GGML_TYPE_F32) return;
        const int32_t vocab     = (int32_t) logits->ne[0];
        const size_t  row_bytes = (size_t) logits->nb[1];
        for (int oi = 0; oi < n_pub; ++oi) {
            if (pub_ids_scratch[(size_t) oi] < 0 || pub_ids_scratch[(size_t) oi] >= vocab) pub_ids_scratch[(size_t) oi] = 0;
            if (!std::isfinite(pub_vals_scratch[(size_t) oi])) pub_vals_scratch[(size_t) oi] = 0.0f;
        }
        (void) argmax_publish(pub_ids_scratch.data(), pub_vals_scratch.data(), n_pub, logits->data, row_bytes);
        for (int oi = 0; oi < n_pub && oi < (int) logits->ne[1]; ++oi) {
            float * dst_row = reinterpret_cast<float *>(static_cast<char *>(logits->data) + (size_t) oi * row_bytes);
            if ((size_t) oi < pub_topk_scratch.size() && pub_topk_scratch[(size_t) oi].valid) {
                dsv41_write_output_logits_row_topk(dst_row, vocab, pub_topk_scratch[(size_t) oi],
                                                   pub_ids_scratch[(size_t) oi], pub_vals_scratch[(size_t) oi],
                                                   /*clear_background=*/true);
            } else {
                dsv41_write_output_logits_row(dst_row, vocab, pub_ids_scratch[(size_t) oi],
                                              pub_vals_scratch[(size_t) oi], /*clear_background=*/true);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Main compute entry (unified Macro-2048/CED + C=1..8 Super-Graph)
    // -------------------------------------------------------------------------
    ggml_status compute(ggml_cgraph * g) override {
        if (!scheduler_llm_graph(g)) return GGML_STATUS_FAILED;
        init_once();

        const auto & tensors = names.of(g);
        auto it_norm0 = tensors.find("attn_norm-0");
        if (it_norm0 == tensors.end()) return GGML_STATUS_FAILED;
        ggml_tensor * x0    = llm_input(g, it_norm0->second);
        const int     n_tok = (int) x0->ne[1];
        if (n_tok <= 0) return GGML_STATUS_FAILED;

        const bool in_graph_comm = (comm->mode() == comm_mode::NEULINK_IN_GRAPH);
        const int  stage_rows    = std::min(n_tok, context_len);
        const int32_t * tids = nullptr;
        const int32_t * pos_ptr = nullptr;
        const bool staged_emb = stage_embeddings(g, x0, stage_rows, tids, pos_ptr);
        struct pipe_guard { dsv41_flash_model * self; ~pipe_guard() { self->join_pipe_embed(); } } pguard{ this };

        ggml_tensor * logits = nullptr;
        if (auto it_out = tensors.find("result_output"); it_out != tensors.end()) logits = it_out->second;
        const bool need_logits = (logits != nullptr && logits->ne[1] > 0);
        out_rows_scratch.clear();
        if (need_logits) {
            llm_out_rows(g, names, (int) logits->ne[1], n_tok, out_rows_scratch);
            if (out_rows_scratch.empty()) out_rows_scratch.push_back(n_tok - 1);
        }

        const int n_pub = (int) out_rows_scratch.size();
        pub_ids_scratch.assign((size_t) n_pub, 0);
        pub_vals_scratch.assign((size_t) n_pub, -1e30f);
        pub_topk_scratch.resize((size_t) n_pub);
        for (int oi = 0; oi < n_pub; ++oi) pub_topk_scratch[(size_t) oi].valid = false;
        std::vector<int> row_to_oi((size_t) n_tok, -1);
        for (int oi = 0; oi < n_pub; ++oi) {
            if (out_rows_scratch[(size_t) oi] >= 0 && out_rows_scratch[(size_t) oi] < n_tok) {
                row_to_oi[(size_t) out_rows_scratch[(size_t) oi]] = oi;
            }
        }

        const auto spans = partition_seq_spans(n_tok, tids, pos_ptr);
        const int  max_prefill_b = std::min(engine.max_loaded_bucket_rows(0),
                                            engine.max_batched_bucket_rows(/*need_tails=*/false, /*require_carry=*/true));
        const int  max_grp_rows  = std::min(64, engine.max_batched_bucket_rows(need_logits, /*require_carry=*/true));
        bool       pub_filled    = false;

        // Fast-path: single-sequence long prefill chunks via Macro-2048 + Official CED 20L.
        // If multi-turn continuation starts on an odd position (e.g. prefix cache hit at pos=7305),
        // consume 1 alignment token via T=1 (~29 ms) so the remaining long chunk aligns even and runs SP4!
        int macro_consumed = 0;
        if (spans.size() == 1 && staged_emb) {
            int align_prefix = 0;
            if (((spans[0].start_pos & 1) != 0) && n_tok >= kSp4PartialMin + 2 &&
                engine.macro_prefill_2048_ready() && !spans[0].rows.empty()) {
                if (pipe_emb_active_) {
                    join_pipe_embed();
                    stage_host_embeddings_sync(tids, stage_rows);
                }
                const int bi1 = select_carry_bucket(1, /*allow_t1_t6=*/true);
                if (bi1 >= 0) {
                    dsv41_tribucket_step st1{};
                    st1.start_pos    = spans[0].start_pos;
                    st1.valid_tokens = 1;
                    st1.bucket_rows  = DSV41_BUCKET_ROWS[bi1];
                    dsv41_pending_step ps1{ spans[0].slot_id, st1, { spans[0].rows[0] }, spans[0].start_pos };
                    if (!run_batched_group({ ps1 }, bi1, /*run_tails=*/false, /*need_logits=*/false,
                                           staged_emb, stage_rows, in_graph_comm, row_to_oi,
                                           /*is_prefill_commit=*/true, pub_filled)) {
                        return GGML_STATUS_FAILED;
                    }
                    align_prefix = 1;
                }
            }
            int dec_tail_rows = 0;
            const int mc = run_macro_prefill_2048(spans[0].slot_id, spans[0].start_pos + align_prefix,
                                                  n_tok - align_prefix, need_logits, in_graph_comm, align_prefix, &dec_tail_rows);
            if (mc < 0) return GGML_STATUS_FAILED;
            macro_consumed = align_prefix + mc;
            if (macro_consumed >= n_tok) {
                if (dec_tail_rows > 0) {
                    if (!run_ced_decoder_tail_l20(spans[0], dec_tail_rows, in_graph_comm, row_to_oi, pub_filled)) {
                        return GGML_STATUS_FAILED;
                    }
                    if (need_logits && pub_filled) publish_logits(logits, n_pub);
                }
                auto & stx = slot_tx[(size_t) spans[0].slot_id];
                stx.committed_pos = spans[0].start_pos + macro_consumed;
                stx.carry_pending = ((stx.committed_pos & 1) != 0);
                tx = stx;
                return GGML_STATUS_SUCCESS;
            }
        }

        if (pipe_emb_active_) {
            join_pipe_embed();
            stage_host_embeddings_sync(tids, stage_rows);
        }
        // Plan per-sequence chunks & pack multi-seq mid-length prefill waves.
        int mid_cnt = 0;
        for (const auto & sp : spans) {
            if (sp.rows.size() > 32 && sp.rows.size() <= 128) ++mid_cnt;
        }
        const bool pack_mid_prefill = (spans.size() >= 2 && max_grp_rows >= 64 && mid_cnt >= 2);

        std::vector<dsv41_pending_step>              ready_steps;
        std::vector<std::vector<dsv41_pending_step>> prefill_waves;
        ready_steps.reserve(spans.size());

        for (const auto & sp : spans) {
            const int  sp_off     = (spans.size() == 1) ? macro_consumed : 0;
            const int  n_sp       = (int) sp.rows.size() - sp_off;
            const int  sp_pos0    = sp.start_pos + sp_off;
            const bool wave_split = pack_mid_prefill && n_sp > 32 && n_sp <= 128;
            const int  sp_cap     = wave_split ? 32 : max_prefill_b;
            const int  sp_final   = wave_split ? 32 : (need_logits ? max_grp_rows : 0);

            auto tb_plan = dsv41_plan_tribucket_steps(sp_pos0, n_sp, context_len, sp_cap, /*zero_replay_carry=*/true, sp_final);
            if (wave_split && tb_plan.ok && tb_plan.steps.size() >= 2 && tb_plan.steps.back().valid_tokens < DSV41_DSPARK_WIN_SIZE) {
                const int need = DSV41_DSPARK_WIN_SIZE - tb_plan.steps.back().valid_tokens;
                auto & prev = tb_plan.steps[tb_plan.steps.size() - 2];
                auto & last = tb_plan.steps.back();
                if (prev.valid_tokens > need + 2) {
                    const int shift = (need + 1) & ~1;
                    prev.valid_tokens -= shift;
                    last.start_pos    -= shift;
                    last.valid_tokens += shift;
                }
            }
            if (!tb_plan.ok) {
                std::fprintf(stderr, "[dsv41] ERROR: bucket plan failed slot=%d pos=%d n=%d\n", sp.slot_id, sp_pos0, n_sp);
                std::fflush(stderr);
                return GGML_STATUS_FAILED;
            }

            int consumed = sp_off;
            for (size_t si = 0; si < tb_plan.steps.size(); ++si) {
                const auto & st = tb_plan.steps[si];
                std::vector<int> chunk_rows;
                chunk_rows.reserve((size_t) st.valid_tokens);
                for (int k = 0; k < st.valid_tokens && consumed + k < (int) sp.rows.size(); ++k) {
                    chunk_rows.push_back(sp.rows[(size_t) (consumed + k)]);
                }
                dsv41_pending_step ps{ sp.slot_id, st, std::move(chunk_rows), sp.start_pos + consumed };
                if (si + 1 < tb_plan.steps.size()) {
                    if (wave_split && st.valid_tokens <= 32) {
                        if (prefill_waves.size() <= si) prefill_waves.resize(si + 1);
                        prefill_waves[si].push_back(std::move(ps));
                    } else {
                        const int  bi          = select_carry_bucket(st.valid_tokens, /*allow_t1_t6=*/false);
                        const bool in_dspark_w = engine.dspark_mtp_ready() && DSV41_BUCKET_ROWS[bi] <= 64 &&
                                                 (st.start_pos + st.valid_tokens > sp.start_pos + (int) sp.rows.size() - DSV41_DSPARK_WIN_SIZE);
                        if (bi < 0 || !run_batched_group({ ps }, bi, in_dspark_w, false,
                                                         staged_emb, stage_rows, in_graph_comm, row_to_oi,
                                                         /*is_prefill_commit=*/true, pub_filled)) {
                            return GGML_STATUS_FAILED;
                        }
                    }
                } else {
                    ready_steps.push_back(std::move(ps));
                }
                consumed += st.valid_tokens;
            }
            slot_tx[(size_t) sp.slot_id].committed_pos = tb_plan.end_pos;
            slot_tx[(size_t) sp.slot_id].carry_pending = tb_plan.end_carry_pending;
            if (spans.size() == 1) tx = slot_tx[(size_t) sp.slot_id];
        }

        // Execute packed mid-length prefill waves (tails=0).
        for (const auto & wave : prefill_waves) {
            for (size_t wi = 0; wi < wave.size(); ) {
                std::vector<dsv41_pending_step> grp;
                int span_rows = 0;
                while (wi < wave.size()) {
                    const int act = wave[wi].st.valid_tokens;
                    if (!grp.empty() && (span_rows + act > max_grp_rows || (int) grp.size() >= DSV41_MAX_SLOTS)) break;
                    grp.push_back(wave[wi++]);
                    span_rows += act;
                }
                const int bi = select_carry_bucket(span_rows, /*allow_t1_t6=*/false);
                if (bi < 0 || !run_batched_group(grp, bi, false, false, staged_emb,
                                                 stage_rows, in_graph_comm, row_to_oi, true, pub_filled)) {
                    return GGML_STATUS_FAILED;
                }
            }
        }

        // Execute final ready steps packed into optimal T=1/6/8/16/32/64 groups (unified C=1..8!).
        for (size_t gi = 0; gi < ready_steps.size(); ) {
            std::vector<dsv41_pending_step> grp;
            int span_rows = 0;
            while (gi < ready_steps.size()) {
                const int act = ready_steps[gi].st.valid_tokens;
                if (!grp.empty() && (span_rows + act > max_grp_rows || (int) grp.size() >= DSV41_MAX_SLOTS)) break;
                grp.push_back(ready_steps[gi++]);
                span_rows += act;
            }
            bool grp_has_out = false;
            if (need_logits) {
                for (const auto & ps : grp) {
                    for (int br : ps.batch_rows) {
                        if (br >= 0 && br < n_tok && row_to_oi[(size_t) br] >= 0) { grp_has_out = true; break; }
                    }
                    if (grp_has_out) break;
                }
            }
            const int  bi = select_carry_bucket(span_rows, /*allow_t1_t6=*/true);
            const bool is_prefill_chunk = (spans.size() == 1 && n_tok > 8);
            const bool run_tails = grp_has_out ||
                                   (is_prefill_chunk && engine.dspark_mtp_ready() && DSV41_BUCKET_ROWS[bi] <= 64);
            if (bi < 0 || !run_batched_group(grp, bi, run_tails, need_logits && grp_has_out, staged_emb,
                                             stage_rows, in_graph_comm, row_to_oi, is_prefill_chunk, pub_filled)) {
                return GGML_STATUS_FAILED;
            }
        }

        if (need_logits && pub_filled) publish_logits(logits, n_pub);
        return GGML_STATUS_SUCCESS;
    }

    // -------------------------------------------------------------------------
    // State serialization & Radix Host RAM KV Cache (exact DV41 v1 wire format)
    // -------------------------------------------------------------------------
    size_t state_size(uint32_t) const override {
        return sizeof(int64_t) * 2 + sizeof(int32_t) * 2;
    }

    size_t state_write(void * dst, size_t size, uint32_t flags) override {
        const size_t need = state_size(flags);
        if (size < need) return 0;
        uint8_t *     out   = static_cast<uint8_t *>(dst);
        const int64_t pos   = tx.committed_pos;
        const int64_t carry = tx.carry_pending ? 1 : 0;
        const int32_t w     = comm->world();
        const int32_t act   = tx.dspark_active ? 1 : 0;
        std::memcpy(out,      &pos,   sizeof(pos));
        std::memcpy(out + 8,  &carry, sizeof(carry));
        std::memcpy(out + 16, &w,     sizeof(w));
        std::memcpy(out + 20, &act,   sizeof(act));
        return need;
    }

    size_t state_read(const void * src, size_t size, uint32_t flags) override {
        const size_t need = state_size(flags);
        if (size < need) return 0;
        const uint8_t * in = static_cast<const uint8_t *>(src);
        int64_t pos = 0, carry = 0;
        int32_t w = 1, act = 1;
        std::memcpy(&pos,   in,      sizeof(pos));
        std::memcpy(&carry, in + 8,  sizeof(carry));
        std::memcpy(&w,     in + 16, sizeof(w));
        std::memcpy(&act,   in + 20, sizeof(act));
        tx.committed_pos = pos;
        tx.carry_pending = (carry != 0);
        tx.dspark_active = (act != 0);
        (void) w;
        return need;
    }

    void state_commit(int64_t n_cells) override {
        tx.committed_pos = n_cells;
        tx.carry_pending = ((n_cells & 1) != 0);
    }

    static void compute_slot_src_rows(int ctx_len, int max_b, int n_tokens, bool partial_only, int out_rows[4]) {
        static constexpr int kSrcL[4] = { 2, 8, 14, 20 };
        for (int si = 0; si < 4; ++si) {
            if (partial_only || n_tokens <= 0) {
                out_rows[si] = 0;
            } else {
                const int ratio = std::max(1, dsv41_describe_layer(kSrcL[si]).ratio);
                const int cap   = dsv41_kv_pool_capacity(ctx_len, max_b, ratio);
                out_rows[si]    = std::min(cap, (n_tokens + ratio - 1) / ratio + 1);
            }
        }
    }

    size_t state_seq_size(int32_t seq_id, uint32_t flags) const override {
        if (seq_id < 0) return state_size(flags);
        if (!ready || engine.kv_context_len() <= 0) return 0;
        const int sl       = std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        const int n_tokens = (int) std::max<int64_t>(0, slot_tx[(size_t) sl].committed_pos);
        if (n_tokens <= 0) return 0;
        int src_rows[4] = {};
        compute_slot_src_rows(engine.kv_context_len(), engine.kv_max_bucket(), n_tokens,
                              (flags & state_flags_partial_only) != 0, src_rows);
        return sizeof(dsv41_slot_state_hdr) + slot_tokens[(size_t) sl].size() * sizeof(int32_t) +
               dsv41_rank_engine::slot_kv_payload_bytes(DSV41_SWA_RING_SLOTS, src_rows);
    }

    size_t state_seq_write(int32_t seq_id, void * dst, size_t size, uint32_t flags) override {
        if (seq_id < 0) return state_write(dst, size, flags);
        const size_t need = state_seq_size(seq_id, flags);
        if (need == 0 || size < need || !dst) return 0;
        const int sl    = std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        const int n_tok = (int) std::max<int64_t>(0, slot_tx[(size_t) sl].committed_pos);
        int src_rows[4] = {};
        compute_slot_src_rows(engine.kv_context_len(), engine.kv_max_bucket(), n_tok,
                              (flags & state_flags_partial_only) != 0, src_rows);

        const auto & toks  = slot_tokens[(size_t) sl];
        const size_t tok_b = toks.size() * sizeof(int32_t);
        const size_t kv_b  = dsv41_rank_engine::slot_kv_payload_bytes(DSV41_SWA_RING_SLOTS, src_rows);
        uint8_t *    out   = static_cast<uint8_t *>(dst);
        bool c_valid = false;
        int  c_comm  = -1;
        if (!engine.dump_slot_kv_chunk(sl, DSV41_SWA_RING_SLOTS, src_rows, 0,
                                       out + sizeof(dsv41_slot_state_hdr) + tok_b, kv_b, &c_valid, &c_comm)) {
            return 0;
        }

        dsv41_slot_state_hdr hdr{};
        hdr.magic           = 0x31345644u;
        hdr.version         = 1u;
        hdr.context_len     = engine.kv_context_len();
        hdr.n_tokens        = n_tok;
        hdr.carry_pending   = slot_tx[(size_t) sl].carry_pending ? 1 : 0;
        hdr.carry_valid     = c_valid ? 1 : 0;
        hdr.carry_committed = c_comm;
        hdr.n_slot_tokens   = (int32_t) toks.size();
        hdr.has_carry_bf16  = 0;
        hdr.swa_rows        = DSV41_SWA_RING_SLOTS;
        for (int i = 0; i < 4; ++i) hdr.src_rows[i] = src_rows[i];
        hdr.flags           = flags;

        std::memcpy(out, &hdr, sizeof(hdr));
        if (tok_b > 0) std::memcpy(out + sizeof(hdr), toks.data(), tok_b);
        return need;
    }

    size_t state_seq_read(int32_t seq_id, const void * src, size_t size, uint32_t flags) override {
        if (seq_id < 0) return state_read(src, size, flags);
        if (!src || size < sizeof(dsv41_slot_state_hdr)) return 0;
        init_once();
        dsv41_slot_state_hdr hdr{};
        std::memcpy(&hdr, src, sizeof(hdr));
        if (hdr.magic != 0x31345644u || hdr.version != 1u ||
            hdr.context_len != engine.kv_context_len() || hdr.swa_rows <= 0 || hdr.swa_rows > DSV41_SWA_RING_SLOTS) {
            return 0;
        }
        const size_t tok_b   = (size_t) std::max(0, hdr.n_slot_tokens) * sizeof(int32_t);
        const size_t carry_b = (size_t) std::max(0, hdr.has_carry_bf16) * sizeof(uint16_t);
        const size_t kv_b    = dsv41_rank_engine::slot_kv_payload_bytes(hdr.swa_rows, hdr.src_rows);
        const size_t need    = sizeof(hdr) + tok_b + carry_b + kv_b;
        if (size < need) return 0;

        const int       sl = std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        const uint8_t * in = static_cast<const uint8_t *>(src);
        if (!engine.load_slot_kv_chunk(sl, hdr.swa_rows, hdr.src_rows, 0, in + sizeof(hdr) + tok_b + carry_b, kv_b,
                                       /*finalize=*/true, hdr.carry_valid != 0, hdr.carry_committed, sched.get())) {
            return 0;
        }
        auto & toks = slot_tokens[(size_t) sl];
        toks.resize((size_t) std::max(0, hdr.n_slot_tokens));
        if (tok_b > 0) std::memcpy(toks.data(), in + sizeof(hdr), tok_b);
        slot_tx[(size_t) sl].committed_pos = hdr.n_tokens;
        slot_tx[(size_t) sl].carry_pending = (hdr.carry_pending != 0);
        slot_seed[(size_t) sl]             = {};
        return need;
    }

    void memory_seq_rm(int32_t seq_id, int32_t p0, int32_t p1) override {
        const int lo = (seq_id < 0) ? 0 : std::clamp(seq_id % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        const int hi = (seq_id < 0) ? (DSV41_MAX_SLOTS - 1) : lo;
        for (int sl = lo; sl <= hi; ++sl) {
            if (p0 <= 0 && p1 < 0) {
                slot_tokens[(size_t) sl].clear();
                slot_tx[(size_t) sl].committed_pos = 0;
                slot_tx[(size_t) sl].carry_pending = false;
                slot_seed[(size_t) sl]             = {};
                if (ready) {
                    engine.reset_dspark_window_kv(sl, 0);
                    engine.reset_slot_carry(sl);
                }
            } else if (p0 > 0 && p1 < 0) {
                const int64_t old_pos = slot_tx[(size_t) sl].committed_pos;
                if ((int) slot_tokens[(size_t) sl].size() > p0) slot_tokens[(size_t) sl].resize((size_t) p0);
                slot_tx[(size_t) sl].committed_pos = std::min<int64_t>(old_pos, p0);
                slot_tx[(size_t) sl].carry_pending = ((slot_tx[(size_t) sl].committed_pos & 1) != 0);
                // Keep pending DSpark seed alive on speculative-verify tail trim (p0 > base_pos).
                const bool is_spec_tail_trim = slot_seed[(size_t) sl].pending_commit && p0 > slot_seed[(size_t) sl].base_pos;
                if (!is_spec_tail_trim) {
                    slot_seed[(size_t) sl] = {};
                    if (ready) {
                        engine.reset_dspark_window_kv(sl, p0);
                        if (p0 < old_pos && (p0 & 1) != 0) engine.reset_slot_carry(sl);
                    }
                }
            }
        }
    }

    void memory_seq_cp(int32_t seq_id_src, int32_t seq_id_dst, int32_t p0, int32_t p1) override {
        (void) p0;
        if (seq_id_src < 0 || seq_id_dst < 0) return;
        init_once();
        const int src_sl = std::clamp(seq_id_src % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        const int dst_sl = std::clamp(seq_id_dst % DSV41_MAX_SLOTS, 0, DSV41_MAX_SLOTS - 1);
        if (src_sl == dst_sl || engine.kv_context_len() <= 0) return;

        const int src_pos = (int) std::max<int64_t>(0, slot_tx[(size_t) src_sl].committed_pos);
        const int n_copy  = (p1 > 0) ? std::min(p1, src_pos) : src_pos;
        int src_rows[4]   = {};
        compute_slot_src_rows(engine.kv_context_len(), engine.kv_max_bucket(), n_copy, /*partial_only=*/false, src_rows);
        if (!engine.copy_slot_kv(src_sl, dst_sl, DSV41_SWA_RING_SLOTS, src_rows, sched.get())) return;

        slot_tx[(size_t) dst_sl]               = slot_tx[(size_t) src_sl];
        slot_tx[(size_t) dst_sl].committed_pos = n_copy;
        slot_tx[(size_t) dst_sl].carry_pending = ((n_copy & 1) != 0);
        slot_tokens[(size_t) dst_sl]           = slot_tokens[(size_t) src_sl];
        if ((int) slot_tokens[(size_t) dst_sl].size() > n_copy) slot_tokens[(size_t) dst_sl].resize((size_t) n_copy);
        slot_seed[(size_t) dst_sl]             = {};
        if (n_copy < src_pos && (n_copy & 1) != 0) engine.reset_slot_carry(dst_sl);
    }
};

}  // namespace

std::shared_ptr<model> make_deepseek_v4_1_flash(const manifest & m) {
    return std::make_shared<dsv41_flash_model>(m);
}

}  // namespace axera

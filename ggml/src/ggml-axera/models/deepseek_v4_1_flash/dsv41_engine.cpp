#include "dsv41_internal.h"
#include "dsv41_mega_verify.h"
#include "dsv41_mega_prefill.h"

namespace axera {

dsv41_engine_config dsv41_engine_config_from_aot_manifest(const dsv41_aot_manifest & aot,
                                                          const std::string &        cache_dir,
                                                          int                        world,
                                                          bool                       prefer_axcl) {
    dsv41_engine_config cfg;
    cfg.world             = std::max(1, world);
    cfg.dir               = cache_dir;
    cfg.prefer_axcl       = prefer_axcl;
    cfg.lm_head_fmt       = dsv41_resolve_lm_head_fmt_from_env();
    cfg.precision         = dsv41_resolve_precision_from_env();
    cfg.role_files        = aot.shared_roles;
    cfg.has_neulink_fused = aot.has_neulink_fused;
    cfg.role_neulink_meta = aot.shared_neulink_meta;
    cfg.rank_role_files.resize((size_t) cfg.world);
    cfg.rank_role_neulink_meta.resize((size_t) cfg.world);
    cfg.mega_dir            = aot.mega_dir;
    cfg.mega_rep_weights_2d = aot.mega_rep_weights_2d;
    cfg.mega_rank_roles.resize((size_t) cfg.world);
    cfg.mega_rank_neulink_meta.resize((size_t) cfg.world);
    for (int r = 0; r < cfg.world; ++r) {
        if (r < (int) aot.rank_roles.size()) {
            cfg.rank_role_files[(size_t) r] = aot.rank_roles[(size_t) r];
        }
        if (r < (int) aot.rank_neulink_meta.size()) {
            cfg.rank_role_neulink_meta[(size_t) r] = aot.rank_neulink_meta[(size_t) r];
        }
        if (r < (int) aot.mega_rank_roles.size()) {
            cfg.mega_rank_roles[(size_t) r] = aot.mega_rank_roles[(size_t) r];
        }
        if (r < (int) aot.mega_rank_neulink_meta.size()) {
            cfg.mega_rank_neulink_meta[(size_t) r] = aot.mega_rank_neulink_meta[(size_t) r];
        }
    }
    return cfg;
}


dsv41_rank_engine::dsv41_rank_engine() = default;

dsv41_rank_engine::~dsv41_rank_engine() {
    release();
}

bool dsv41_rank_engine::init_runtime_only(const dsv41_engine_config & cfg) {
    release();
    cfg_ = cfg;
    if (cfg_.world <= 0) cfg_.world = 1;
    if (cfg_.hidden <= 0) cfg_.hidden = DSV41_HIDDEN;
    if (cfg_.vocab_size <= 0) cfg_.vocab_size = 129280;

    if (!rt_.init(cfg_.world, cfg_.prefer_axcl && (cfg_.world > 1 || is_mp_worker()), cfg_.device_ids)) {
        return false;
    }
    if (cfg_.world > 1 && rt_.kind() == mc_backend_kind::AXCL && !is_mp_worker() && !cfg_.has_neulink_fused) {
        if (!rt_.init_ccl_inproc()) {
            std::fprintf(stderr, "[dsv41] WARN: init_ccl_inproc failed; falling back to host AllReduce\n");
        }
    }

    kernels_.resize(cfg_.world);
    for (int s = 0; s <= DSV41_SHARED_BANK; ++s) {
        bufs_[(size_t) s].assign(cfg_.world, {});
    }
    kv_all_.assign(cfg_.world, {});
    kv_pools_.assign(cfg_.world, {});
    slot_verify_carry_.assign(cfg_.world, {});
    slot_carry_state_.fill({});
    batched_plans_.assign(cfg_.world, {});
    weights_.clear();
    weights_.resize(cfg_.world);
    mtp_bufs_.assign(cfg_.world, {});
    mtp_plans_.assign(cfg_.world, {});
    mtp_t7_bufs_.assign(cfg_.world, {});
    mtp_t7_plans_.assign(cfg_.world, {});
    mtp_bat_bufs_.assign(cfg_.world, {});
    mtp_bat_plans_.assign(cfg_.world, {});
    mtp_bat8_bufs_.assign(cfg_.world, {});
    mtp_bat8_plans_.assign(cfg_.world, {});
    mtp_logits_host_.assign(cfg_.world, {});
    mtp_t7_logits_host_.assign(cfg_.world, {});
    mtp_bat_logits_host_.assign(cfg_.world, {});
    mtp_bat8_logits_host_.assign(cfg_.world, {});
    for (int sl = 0; sl < DSV41_MAX_SLOTS; ++sl) {
        mtp_win_pos_host_[(size_t) sl].fill(-1);
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            mtp_win_kv_host_[(size_t) sl][(size_t) st].assign((size_t) DSV41_DSPARK_WIN_SIZE * 512u, 0);
            mtp_win_val_host_[(size_t) sl][(size_t) st].assign((size_t) DSV41_DSPARK_WIN_SIZE, 0);
        }
    }
    ar_host_buf_.assign(cfg_.world, {});
    ar_host_pinned_.assign(cfg_.world, nullptr);
    ar_host_pinned_bytes_.assign(cfg_.world, 0);
    neulink_dummy_io_.assign(cfg_.world, {});
    max_kv_slots_ = 1;
    return true;
}

bool dsv41_rank_engine::load_all_kernels() {
    auto lookup_nl_meta = [&](int r, const std::string & role) -> const dsv41_neulink_patch_meta * {
        if (r < (int) cfg_.rank_role_neulink_meta.size()) {
            const auto & rm = cfg_.rank_role_neulink_meta[(size_t) r];
            auto it = rm.find(role);
            if (it != rm.end() && it->second.neulink_fused) return &it->second;
        }
        auto it = cfg_.role_neulink_meta.find(role);
        if (it != cfg_.role_neulink_meta.end() && it->second.neulink_fused) return &it->second;
        return nullptr;
    };

    auto load_one_role = [&](int r, const std::string & rank_dir, const std::string & role, const std::string & file) -> bool {
        const std::string full_path = join_path(rank_dir, file);
        const auto *      nl_meta   = lookup_nl_meta(r, role);
        mc_kernel_handle  h;
        if (nl_meta && nl_meta->neulink_fused) {
            if (!rt_.shmem_active()) {
                std::fprintf(stderr, "[dsv41] ERROR: fused role '%s' requires active AXSHMEM domain\n", role.c_str());
                return false;
            }
            const bool is_both_slot = (nl_meta->sym_slot == "both") || (nl_meta->parity == "both");
            const bool is_moe_slot  = !is_both_slot && ((nl_meta->sym_slot == "moe") ||
                                      (nl_meta->sym_slot.empty() && nl_meta->parity == "odd"));
            std::ifstream in(full_path, std::ios::binary | std::ios::ate);
            if (in.good()) {
                const std::streamsize sz = in.tellg();
                if (sz <= 0) {
                    std::fprintf(stderr, "[dsv41] ERROR: empty template axmodel '%s'\n", full_path.c_str());
                    return false;
                }
                in.seekg(0, std::ios::beg);
                std::vector<uint8_t> blob(static_cast<size_t>(sz));
                if (!in.read(reinterpret_cast<char *>(blob.data()), sz)) {
                    std::fprintf(stderr, "[dsv41] ERROR: failed reading template '%s'\n", full_path.c_str());
                    return false;
                }
                if (nl_meta->patch_table.empty()) {
                    std::fprintf(stderr, "[dsv41] ERROR: missing patch_table for fused role '%s'\n", role.c_str());
                    return false;
                }
                const std::string table_path = join_path(rank_dir, nl_meta->patch_table);
                std::ifstream tf(table_path);
                if (!tf.good()) {
                    std::fprintf(stderr, "[dsv41] ERROR: failed opening patch_table '%s'\n", table_path.c_str());
                    return false;
                }
                std::ostringstream toss;
                toss << tf.rdbuf();
                const int exp_sites = (nl_meta->patch_sites >= 0)
                    ? nl_meta->patch_sites
                    : ((role.rfind("sp4_c2c_", 0) == 0) ? 0 : 36);
                const int exp_both  = (nl_meta->patch_sites >= 0)
                    ? nl_meta->patch_sites
                    : ((role == "moe_sp4_t2048" || role == "moe_sp4_t1024") ? 0 : 56);
                const bool patch_ok = is_both_slot
                    ? patch_neulink_axmodel_blob(blob, toss.str(), shard_rank(r),
                                                 rt_.shmem_patch_addrs(false), exp_both, &rt_.shmem_patch_addrs(true))
                    : patch_neulink_axmodel_blob(blob, toss.str(), shard_rank(r),
                                                 rt_.shmem_patch_addrs(is_moe_slot), exp_sites);
                if (!patch_ok) {
                    std::fprintf(stderr, "[dsv41] ERROR: SET_IMM patch failed rank=%d role='%s' table='%s'\n",
                                 shard_rank(r), role.c_str(), table_path.c_str());
                    return false;
                }
                if (!rt_.load_kernel_from_mem(r, role, full_path, blob.data(), blob.size(), /*neulink_fused=*/true, h)) {
                    return false;
                }
            } else if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                static const uint8_t kSimBlob[4] = { 1, 2, 3, 4 };
                if (!rt_.load_kernel_from_mem(r, role, full_path, kSimBlob, sizeof(kSimBlob), /*neulink_fused=*/true, h)) {
                    return false;
                }
            } else {
                std::fprintf(stderr, "[dsv41] ERROR: failed opening fused template '%s'\n", full_path.c_str());
                return false;
            }
            kernels_[r][role] = std::move(h);
            return true;
        }
        if (rt_.load_kernel(r, role, full_path, h)) {
            kernels_[r][role] = std::move(h);
        }
        return true;
    };

    for (int r = 0; r < cfg_.world; ++r) {
        const std::string rank_dir =
            (r < (int) cfg_.rank_dirs.size() && !cfg_.rank_dirs[r].empty())
                ? join_path(cfg_.dir, cfg_.rank_dirs[r])
                : cfg_.dir;
        for (const auto & [role, file] : cfg_.role_files) {
            if (!load_one_role(r, rank_dir, role, file)) return false;
        }
        if (r < (int) cfg_.rank_role_files.size()) {
            for (const auto & [role, file] : cfg_.rank_role_files[(size_t) r]) {
                if (!load_one_role(r, rank_dir, role, file)) return false;
            }
        }
    }

    if (!load_mega_verify_kernels()) return false;
    if (!load_mega_prefill_kernels()) return false;
    rebuild_dispatch_table();
    ready_ = true;
    return true;
}

bool dsv41_rank_engine::init(const dsv41_engine_config & cfg) {
    if (!init_runtime_only(cfg)) return false;
    return load_all_kernels();
}

bool dsv41_rank_engine::init_mp(const dsv41_engine_config & cfg,
                                const std::string &         aot_path,
                                const std::string &         ckpt_dir) {
    release();
    cfg_ = cfg;
    mp_  = std::make_unique<dsv41_mp_coordinator>();
    if (!mp_->spawn_and_init(cfg_, aot_path, ckpt_dir)) {
        mp_.reset();
        return false;
    }
    ready_ = true;
    return true;
}


bool dsv41_rank_engine::init_mp_shmem(uint8_t                       uid_buf[128],
                                      const std::string &           shm_ar_name,
                                      const std::function<void()> & barrier) {
    if (!rt_.initialized() || !is_mp_worker()) return false;
    return rt_.init_shmem_mp_from_uid(cfg_.global_rank, shard_world(), uid_buf, shm_ar_name, barrier);
}

bool dsv41_rank_engine::mp_active() const {
    return mp_ != nullptr && mp_->active();
}

bool dsv41_rank_engine::neulink_fused_active() const {
    if (mp_active()) return mp_->caps().neulink_fused_active != 0;
    return rt_.shmem_active();
}

int dsv41_rank_engine::kv_pool_slots() const {
    if (mp_active()) return mp_->caps().kv_pool_slots;
    return max_kv_slots_;
}

int dsv41_rank_engine::compiled_sb_carry_slots(int rank) const {
    if (mp_active()) {
        return mp_->caps().sb_carry_slots > 0 ? mp_->caps().sb_carry_slots : 8;
    }
    if (resolved_.empty()) return 8;
    const int    r   = std::clamp(rank, 0, (int) resolved_.size() - 1);
    const auto & tab = resolved_[(size_t) r];
    auto check_kh = [](const mc_kernel_handle * kh) -> int {
        if (!kh) return 0;
        for (size_t i = 0; i < kh->input_names.size() && i < kh->input_bytes.size(); ++i) {
            if (kh->input_names[i] == "carry_pool" && kh->input_bytes[i] >= DSV41_CARRY_ROW_BYTES) {
                return (int) (kh->input_bytes[i] / DSV41_CARRY_ROW_BYTES);
            }
        }
        return 0;
    };
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        if (const int n = check_kh(tab.sb_bucket[(size_t) bi][2]); n > 0) return n;
        if (const int n = check_kh(tab.attn_batched_carry_full[(size_t) bi]); n > 0) return n;
    }
    return 8;
}

void dsv41_rank_engine::rebuild_dispatch_table() {
    static const char * kSbNames[7] = {
        "sb_swa2", "sb_full_r2", "sb_carry_full_r2",
        "sb_reuse3_r2", "sb_pub_r3", "sb_reidx_r3", "sb_reidx_r3_tap",
    };
    resolved_.assign(cfg_.world, {});
    for (int r = 0; r < cfg_.world; ++r) {
        auto & t = resolved_[r];
        for (int l = 0; l < DSV41_LAYERS; ++l) {
            const std::string pfx      = dsv41_layer_role_prefix(dsv41_describe_layer(l).mode);
            const std::string mode_sfx = (pfx.rfind("attn_", 0) == 0) ? pfx.substr(5) : pfx;
            const std::string bat_pfx  = "attn_batched_" + mode_sfx;
            for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
                const std::string sfx        = "_t" + std::to_string(DSV41_BUCKET_ROWS[bi]);
                t.attn_batched_bucket[bi][l] = find_kernel(r, bat_pfx + sfx);
            }
        }
        bool any_bucket = false;
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            const std::string sfx         = "_t" + std::to_string(DSV41_BUCKET_ROWS[bi]);
            t.attn_batched_carry_full[bi] = find_kernel(r, "attn_batched_carry_full" + sfx);
            t.moe_bucket[bi]              = find_kernel(r, "moe" + sfx);
            t.lm_head_bucket[bi]          = find_kernel(r, "lm_head_fused" + sfx);
            t.lm_head_bucket_mxfp8[bi]    = find_kernel(r, "lm_head_fused_mxfp8" + sfx);
            t.dspark_main_proj[bi]        = find_kernel(r, "dspark_main_proj" + sfx);
            t.neulink_add_even_bucket[bi] = find_kernel(r, "neulink_add_even" + sfx);
            t.neulink_add_odd_bucket[bi]  = find_kernel(r, "neulink_add_odd" + sfx);
            for (int si = 0; si < 7; ++si) {
                t.sb_bucket[(size_t) bi][(size_t) si] = find_kernel(r, std::string(kSbNames[si]) + sfx);
            }
            if (t.sb_bucket[(size_t) bi][0] || t.attn_batched_bucket[bi][0] || t.moe_bucket[bi]) {
                any_bucket = true;
            }
        }
        t.moe_macro_2048_sp4      = find_kernel(r, "moe_sp4_t2048");
        t.moe_macro_1024_sp4      = find_kernel(r, "moe_sp4_t1024");
        t.sp4_emb_bcast4_512      = find_kernel(r, "sp4_emb_bcast4_t512");
        t.sp4_emb_bcast4_256      = find_kernel(r, "sp4_emb_bcast4_t256");
        t.sp4_kv_append_swa       = find_kernel(r, "sp4_kv_append_swa_t256");
        t.sp4_kv_append_full      = find_kernel(r, "sp4_kv_append_full_t256");
        t.sp4_kv_append_publish   = find_kernel(r, "sp4_kv_append_publish_t256");
        for (int l = 0; l < DSV41_LAYERS; ++l) {
            const auto lspec = dsv41_describe_layer(l);
            if (lspec.mode == dsv41_layer_mode::FULL) {
                t.sp4_attn_rep[(size_t) l] = find_kernel(r, "sp4_attn_rep_carry_full_t256");
            } else {
                const std::string pfx = dsv41_layer_role_prefix(lspec.mode);
                const std::string ms  = (pfx.rfind("attn_", 0) == 0) ? pfx.substr(5) : pfx;
                t.sp4_attn_rep[(size_t) l] = find_kernel(r, "sp4_attn_rep_" + ms + "_t256");
            }
        }
        t.neulink_add_even_2048   = find_kernel(r, "neulink_add_even_t2048");
        t.neulink_add_even_1024   = find_kernel(r, "neulink_add_even_t1024");
        t.sp4_c2c_shift           = find_kernel(r, "sp4_c2c_shift_t56");
        t.sp4_c2c_shift_32        = find_kernel(r, "sp4_c2c_shift_t32");
        t.sp4_c2c_ag_320k         = find_kernel(r, "sp4_c2c_ag_320k_t128");
        t.sp4_c2c_r3_to_r0        = find_kernel(r, "sp4_c2c_r3_to_r0_t280");
        t.sp4_c2c_r3_to_all       = find_kernel(r, "sp4_c2c_r3_to_all_t280");
        t.dspark_mtp_3l_super_t5  = find_kernel(r, "mtp_3l_super_t5");
        t.dspark_mtp_3l_super_t7  = find_kernel(r, "mtp_3l_super_t7");
        t.dspark_mtp_3l_super_t20 = find_kernel(r, "mtp_3l_super_t20");
        t.dspark_mtp_3l_super_t40 = find_kernel(r, "mtp_3l_super_t40");
        t.lm_head_fused           = find_kernel(r, "lm_head_fused");
        t.has_tribucket           = any_bucket;
    }

    auto kernel_is_tp4 = [](const mc_kernel_handle * k, size_t bank_k) -> bool {
        if (!k) return false;
        for (size_t i = 0; i < k->input_names.size() && i < k->input_bytes.size(); ++i) {
            const auto & nm = k->input_names[i];
            const size_t nb = k->input_bytes[i];
            if ((nm == "sink" || nm == "sink_b") && (nb == bank_k * 16u * 4u || nb == bank_k * 16u * 2u)) return true;
            if ((nm == "woa"  || nm == "woa_b")  && (nb == bank_k * 2048u * 4096u || nb == bank_k * 2048u * 2048u)) return true;
        }
        return false;
    };
    attn_need_rep_  = false;
    attn_need_tp4_  = false;
    macro_attn_tp4_ = false;
    bucket_attn_tp4_.fill(false);
    bool prefill_any_rep = false;
    if (!resolved_.empty()) {
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            const mc_kernel_handle * probe  = resolved_[0].sb_bucket[(size_t) bi][0];
            size_t                   bank_k = 2u;
            if (!probe) { probe = resolved_[0].attn_batched_bucket[bi][0]; bank_k = 1u; }
            if (!probe) continue;
            const bool is_tp4 = kernel_is_tp4(probe, bank_k);
            bucket_attn_tp4_[(size_t) bi] = is_tp4;
            if (is_tp4) attn_need_tp4_ = true;
            else        attn_need_rep_ = true;
            if (DSV41_BUCKET_ROWS[bi] >= 128 && !is_tp4) prefill_any_rep = true;
        }
        if (resolved_[0].sp4_attn_rep[0] != nullptr || mega_prefill_ready(/*ced_only=*/true)) {
            attn_need_rep_  = true;
            prefill_any_rep = true;
        }
        if (mb_mega_verify_any_ready()) {
            attn_need_tp4_ = true;
        }
        macro_attn_tp4_ = bucket_attn_tp4_[5];
    }
    attn_q_cols_ = (attn_need_tp4_ && !prefill_any_rep) ? 8192u : 32768u;
    if (attn_need_rep_ && attn_need_tp4_) {
        std::fprintf(stderr, "[dsv41] Auto-detected HYBRID Attention mode (tmp_q_cols=%zu)\n", attn_q_cols_);
    } else if (attn_need_tp4_) {
        std::fprintf(stderr, "[dsv41] Auto-detected TP=4 Attention mode (tmp_q_cols=%zu)\n", attn_q_cols_);
    }
    mtp_attn_tp4_ = !resolved_.empty() && kernel_is_tp4(resolved_[0].dspark_mtp_3l_super_t5, 3u);
    if (mtp_attn_tp4_) {
        std::fprintf(stderr, "[dsv41] Auto-detected TP=4 3L MTP Attention mode\n");
    }
}

void dsv41_rank_engine::release() {
    if (mp_) {
        mp_->shutdown();
        mp_.reset();
        ready_ = false;
        return;
    }
    if (!ready_ && !rt_.initialized()) return;
    release_mega_verify();
    release_mega_prefill();
    for (int r = 0; r < (int) kernels_.size(); ++r) {
        for (auto & [role, h] : kernels_[r]) rt_.unload_kernel(h);
    }
    auto free_mtp_buf_vec = [&](std::vector<dsv41_mtp_rank_buffers> & vec) {
        for (int r = (int) vec.size() - 1; r >= 0; --r) {
            auto & mb = vec[(size_t) r];
            if (!mb.allocated) continue;
            rt_.free(mb.logits_out);
            if (mb.pinned_input) {
                rt_.free_pinned_host(mb.pinned_input);
                mb.pinned_input       = nullptr;
                mb.pinned_input_bytes = 0;
            }
            rt_.free(mb.top256_idx);
            rt_.free(mb.top256_val);
            rt_.free(mb.input_slab);
            rt_.free(mb.init_comb);
            rt_.free(mb.init_post);
            rt_.free(mb.init_pre);
            rt_.free(mb.init_branch);
            rt_.free(mb.valid_mask);
            rt_.free(mb.mhc_comb_b);
            rt_.free(mb.mhc_comb_a);
            rt_.free(mb.mhc_post_b);
            rt_.free(mb.mhc_post_a);
            rt_.free(mb.mhc_pre_b);
            rt_.free(mb.mhc_pre_a);
            rt_.free(mb.ar_recv);
            rt_.free(mb.attn_full);
            rt_.free(mb.residual_alt);
            rt_.free(mb.residual);
            mb.allocated = false;
        }
        vec.clear();
    };
    for (int r = (int) sp4_2048_bufs_.size() - 1; r >= 0; --r) {
        auto & sb = sp4_2048_bufs_[(size_t) r];
        if (!sb.allocated) continue;
        rt_.free(sb.init_mhc_comb); rt_.free(sb.init_mhc_pre); rt_.free(sb.init_mhc_post);
        rt_.free(sb.tmp_q_rep);
        rt_.free(sb.dummy_comb); rt_.free(sb.dummy_post); rt_.free(sb.dummy_pre); rt_.free(sb.dummy_res);
        rt_.free(sb.zero_512);
        rt_.free(sb.swa_scale_scratch); rt_.free(sb.swa_scratch);
        sb.allocated = false;
    }
    sp4_2048_bufs_.clear();
    sp4_1024_plans_.clear();
    sp4_2048_plans_.clear();
    for (int r = (int) macro_2048_bufs_.size() - 1; r >= 0; --r) {
        auto & mb = macro_2048_bufs_[(size_t) r];
        if (!mb.allocated) continue;
        if (mb.meta_slab.ptr) {
            rt_.free(mb.meta_slab);
            mb.meta_slot_bytes = 0;
            for (int c = 7; c >= 0; --c) {
                for (int ratio = 2; ratio >= 0; --ratio) {
                    mb.meta_chunks[(size_t) c][(size_t) ratio] = {};
                }
            }
        } else {
            for (int c = 7; c >= 0; --c) {
                for (int ratio = 2; ratio >= 0; --ratio) {
                    auto & mr = mb.meta_chunks[(size_t) c][(size_t) ratio];
                    rt_.free(mr.csin); rt_.free(mr.ccos); rt_.free(mr.sin); rt_.free(mr.cos);
                    rt_.free(mr.main_write_dest); rt_.free(mr.pair_b_idx); rt_.free(mr.pair_a_idx);
                    rt_.free(mr.main_base); rt_.free(mr.swa_write_dest); rt_.free(mr.swa_base);
                    rt_.free(mr.block_counts); rt_.free(mr.ends); rt_.free(mr.slots);
                    rt_.free(mr.valid_lengths); rt_.free(mr.positions);
                }
            }
        }
        for (int fi = 2; fi >= 0; --fi) rt_.free(mb.verify_carry[(size_t) fi]);
        rt_.free(mb.blocks); rt_.free(mb.selected); rt_.free(mb.valid_mask);
        rt_.free(mb.mhc_comb_b); rt_.free(mb.mhc_comb_a);
        rt_.free(mb.mhc_post_b); rt_.free(mb.mhc_post_a);
        rt_.free(mb.mhc_pre_b);  rt_.free(mb.mhc_pre_a);
        rt_.free(mb.tmp_q); rt_.free(mb.tmp_x);
        rt_.free(mb.ar_recv); rt_.free(mb.moe_partial); rt_.free(mb.attn_full);
        if (mb.ar_pinned) { rt_.free_pinned_host(mb.ar_pinned); mb.ar_pinned = nullptr; mb.ar_pinned_bytes = 0; }
        rt_.free(mb.residual_alt); rt_.free(mb.residual);
        mb.allocated = false;
    }
    macro_2048_bufs_.clear();
    free_mtp_buf_vec(mtp_bat8_bufs_);
    mtp_bat8_plans_.clear();
    mtp_bat8_logits_host_.clear();
    free_mtp_buf_vec(mtp_bat_bufs_);
    mtp_bat_plans_.clear();
    mtp_bat_logits_host_.clear();
    free_mtp_buf_vec(mtp_t7_bufs_);
    mtp_t7_plans_.clear();
    mtp_t7_logits_host_.clear();
    free_mtp_buf_vec(mtp_bufs_);
    mtp_plans_.clear();
    mtp_logits_host_.clear();
    mtp_top256_val_host_.clear();
    mtp_top256_idx_host_.clear();
    mtp_aux_ = {};
    for (int s = DSV41_SHARED_BANK; s >= 0; --s) {
        for (auto & b : bufs_[s]) {
            if (b.pinned_res4) { rt_.free_pinned_host(b.pinned_res4); b.pinned_res4 = nullptr; b.pinned_res4_bytes = 0; }
            if (b.pinned_meta) { rt_.free_pinned_host(b.pinned_meta); b.pinned_meta = nullptr; b.pinned_meta_bytes = 0; }
            rt_.free(b.init_comb); rt_.free(b.init_post); rt_.free(b.init_pre); rt_.free(b.init_branch);
            rt_.free(b.meta_slab);
            for (int fi = 2; fi >= 0; --fi) rt_.free(b.verify_carry[(size_t) fi]);
            rt_.free(b.lm_topk_idx); rt_.free(b.lm_topk_val);
            rt_.free(b.lm_argmax); rt_.free(b.lm_max_val);
            rt_.free(b.dspark_mtp_kv); rt_.free(b.dspark_seed); rt_.free(b.dspark_taps);
            rt_.free(b.valid_mask); rt_.free(b.blocks); rt_.free(b.selected);
            for (int ri = 2; ri >= 0; --ri) {
                rt_.free(b.meta_r[(size_t) ri].csin); rt_.free(b.meta_r[(size_t) ri].ccos);
                rt_.free(b.meta_r[(size_t) ri].sin);  rt_.free(b.meta_r[(size_t) ri].cos);
                rt_.free(b.meta_r[(size_t) ri].main_write_dest);
                rt_.free(b.meta_r[(size_t) ri].pair_b_idx); rt_.free(b.meta_r[(size_t) ri].pair_a_idx);
                rt_.free(b.meta_r[(size_t) ri].main_base);
                rt_.free(b.meta_r[(size_t) ri].swa_write_dest); rt_.free(b.meta_r[(size_t) ri].swa_base);
                rt_.free(b.meta_r[(size_t) ri].block_counts); rt_.free(b.meta_r[(size_t) ri].ends);
                rt_.free(b.meta_r[(size_t) ri].slots); rt_.free(b.meta_r[(size_t) ri].valid_lengths);
                rt_.free(b.meta_r[(size_t) ri].positions);
            }
            rt_.free(b.mhc_comb_b); rt_.free(b.mhc_comb_a);
            rt_.free(b.mhc_post_b); rt_.free(b.mhc_post_a);
            rt_.free(b.mhc_pre_b);  rt_.free(b.mhc_pre_a);
            rt_.free(b.tmp_q); rt_.free(b.tmp_x);
            rt_.free(b.ar_recv); rt_.free(b.moe_partial); rt_.free(b.attn_full);
            rt_.free(b.residual_alt); rt_.free(b.residual);
            b.cap_rows = 0;
        }
        bufs_[s].clear();
    }
    for (int r = (int) weights_.size() - 1; r >= 0; --r) {
        weights_[(size_t) r].free_all(rt_);
    }
    weights_.clear();
    for (int r = (int) slot_verify_carry_.size() - 1; r >= 0; --r) {
        for (int sl = DSV41_MAX_SLOTS - 1; sl >= 0; --sl) {
            for (int fi = 2; fi >= 0; --fi) {
                rt_.free(slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi]);
            }
        }
    }
    slot_verify_carry_.clear();
    slot_carry_state_.fill({});
    auto free_kv_pool_entry = [&](dsv41_persistent_kv_pool & kp) {
        if (!kp.allocated) return;
        for (int l = DSV41_LAYERS - 1; l >= 0; --l) {
            auto & e = kp.layers[l];
            if (e.owns_main) {
                rt_.free(e.index_scale_start);
                rt_.free(e.index_start);
                rt_.free(e.main_scale_start);
                rt_.free(e.main_start);
                rt_.free(e.index_scale);
                rt_.free(e.index);
                rt_.free(e.main_scale);
                rt_.free(e.main);
                rt_.free(e.sb_carry_scratch);
                rt_.free(e.carry_pool);
            } else {
                e.index_scale_start = {};
                e.index_start       = {};
                e.main_scale_start  = {};
                e.main_start        = {};
                e.index_scale       = {};
                e.index             = {};
                e.main_scale        = {};
                e.main              = {};
                e.sb_carry_scratch  = {};
                e.carry_pool        = {};
            }
            rt_.free(e.carry);
            rt_.free(e.swa_scale_start);
            rt_.free(e.swa_start);
            if (e.owns_swa) {
                rt_.free(e.swa_scale);
                rt_.free(e.swa);
            } else {
                e.swa_scale = {};
                e.swa       = {};
            }
        }
        for (int l = DSV41_LAYERS - 1; l >= 0; --l) {
            auto & e = kp.layers[l];
            if (!e.owns_swa && e.swa_scale.ptr) {
                int idx_in = 0;
                const int g = dsv41_find_sb_group(l, idx_in);
                uint8_t * expected_alias = (g >= 0 && kp.sb_swa_scale[(size_t) g].ptr)
                    ? static_cast<uint8_t *>(kp.sb_swa_scale[(size_t) g].ptr) + (size_t) idx_in * e.swa_scale.bytes
                    : nullptr;
                if (e.swa_scale.ptr != expected_alias) {
                    rt_.free(e.swa_scale);
                }
            }
        }
        for (int g = 11; g >= 0; --g) {
            rt_.free(kp.sb_swa_scale[(size_t) g]);
            rt_.free(kp.sb_swa[(size_t) g]);
        }
        kp.allocated = false;
    };
    for (auto & rank_slots : kv_pools_) {
        for (int sl = (int) rank_slots.size() - 1; sl >= 0; --sl) {
            free_kv_pool_entry(rank_slots[(size_t) sl]);
        }
    }
    kv_pools_.clear();
    for (int r = (int) kv_all_.size() - 1; r >= 0; --r) {
        free_kv_pool_entry(kv_all_[(size_t) r]);
    }
    kv_all_.clear();
    max_kv_slots_ = 1;
    batched_plans_.clear();
    mtp_commit_bf16_.clear();
    mtp_commit_f32_.clear();
    for (size_t r = 0; r < ar_host_pinned_.size(); ++r) {
        if (ar_host_pinned_[r]) {
            rt_.free_pinned_host(ar_host_pinned_[r]);
            ar_host_pinned_[r] = nullptr;
        }
    }
    ar_host_pinned_.clear();
    ar_host_pinned_bytes_.clear();
    ar_host_buf_.clear();
    for (auto & d : neulink_dummy_io_) {
        rt_.free(d);
    }
    neulink_dummy_io_.clear();
    kernels_.clear();
    resolved_.clear();
    rt_.finalize();
    ready_       = false;
}

uint16_t * dsv41_rank_engine::ensure_ar_host_ptr(int rank, size_t elems) {
    if (rank < 0 || rank >= (int) ar_host_buf_.size()) return nullptr;
    const size_t need_bytes = elems * sizeof(uint16_t);
    if (ar_host_buf_[(size_t) rank].size() < elems) {
        ar_host_buf_[(size_t) rank].assign(elems, 0);
    }
    if (rt_.kind() == mc_backend_kind::AXCL && need_bytes > 0) {
        if (ar_host_pinned_bytes_[(size_t) rank] < need_bytes) {
            if (ar_host_pinned_[(size_t) rank]) {
                rt_.free_pinned_host(ar_host_pinned_[(size_t) rank]);
                ar_host_pinned_[(size_t) rank] = nullptr;
                ar_host_pinned_bytes_[(size_t) rank] = 0;
            }
            void * p = rt_.alloc_pinned_host(need_bytes);
            if (p) {
                ar_host_pinned_[(size_t) rank] = p;
                ar_host_pinned_bytes_[(size_t) rank] = need_bytes;
            }
        }
        if (ar_host_pinned_[(size_t) rank]) {
            return static_cast<uint16_t *>(ar_host_pinned_[(size_t) rank]);
        }
    }
    return ar_host_buf_[(size_t) rank].data();
}

uint16_t * dsv41_rank_engine::ar_host_ptr(int rank) {
    if (rank >= 0 && rank < (int) ar_host_pinned_.size() && ar_host_pinned_[(size_t) rank]) {
        return static_cast<uint16_t *>(ar_host_pinned_[(size_t) rank]);
    }
    return ar_host_buf_[(size_t) rank].data();
}

void dsv41_rank_engine::ensure_buffers_for_bank(int bank, int rows) {
    if (rows <= 0) return;
    const int    s       = std::clamp(bank, 0, DSV41_SHARED_BANK);
    const int    world   = cfg_.world;
    const size_t h_bytes = (size_t) cfg_.hidden * sizeof(uint16_t);

    for (int r = 0; r < world; ++r) {
        auto & b = bufs_[(size_t) s][(size_t) r];
        if (b.cap_rows >= rows && b.meta_r[1].slots.bytes >= (size_t) std::max(kv_slots_cap_, rows) * sizeof(int32_t)) {
            continue;
        }
        if (s == DSV41_SHARED_BANK && r < (int) batched_plans_.size()) {
            for (auto & bp : batched_plans_[(size_t) r]) bp.ready = false;
        }
        if (b.pinned_res4) { rt_.free_pinned_host(b.pinned_res4); b.pinned_res4 = nullptr; b.pinned_res4_bytes = 0; }
        if (b.pinned_meta) { rt_.free_pinned_host(b.pinned_meta); b.pinned_meta = nullptr; b.pinned_meta_bytes = 0; }
        rt_.free(b.init_comb); rt_.free(b.init_post); rt_.free(b.init_pre); rt_.free(b.init_branch);
        rt_.free(b.meta_slab);
        for (int fi = 2; fi >= 0; --fi) rt_.free(b.verify_carry[(size_t) fi]);
        rt_.free(b.lm_topk_idx); rt_.free(b.lm_topk_val);
        rt_.free(b.lm_argmax); rt_.free(b.lm_max_val);
        rt_.free(b.dspark_mtp_kv); rt_.free(b.dspark_seed); rt_.free(b.dspark_taps);
        rt_.free(b.valid_mask); rt_.free(b.blocks); rt_.free(b.selected);
        for (int ri = 2; ri >= 0; --ri) {
            rt_.free(b.meta_r[(size_t) ri].csin); rt_.free(b.meta_r[(size_t) ri].ccos);
            rt_.free(b.meta_r[(size_t) ri].sin);  rt_.free(b.meta_r[(size_t) ri].cos);
            rt_.free(b.meta_r[(size_t) ri].main_write_dest);
            rt_.free(b.meta_r[(size_t) ri].pair_b_idx); rt_.free(b.meta_r[(size_t) ri].pair_a_idx);
            rt_.free(b.meta_r[(size_t) ri].main_base);
            rt_.free(b.meta_r[(size_t) ri].swa_write_dest); rt_.free(b.meta_r[(size_t) ri].swa_base);
            rt_.free(b.meta_r[(size_t) ri].block_counts); rt_.free(b.meta_r[(size_t) ri].ends);
            rt_.free(b.meta_r[(size_t) ri].slots); rt_.free(b.meta_r[(size_t) ri].valid_lengths);
            rt_.free(b.meta_r[(size_t) ri].positions);
        }
        rt_.free(b.mhc_comb_b); rt_.free(b.mhc_comb_a);
        rt_.free(b.mhc_post_b); rt_.free(b.mhc_post_a);
        rt_.free(b.mhc_pre_b);  rt_.free(b.mhc_pre_a);
        rt_.free(b.tmp_q); rt_.free(b.tmp_x);
        rt_.free(b.ar_recv); rt_.free(b.moe_partial); rt_.free(b.attn_full);
        rt_.free(b.residual_alt); rt_.free(b.residual);

        const size_t res_bytes  = (size_t) rows * DSV41_HC_STREAMS * h_bytes;
        const size_t pre_bytes  = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
        const size_t comb_bytes = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
        const size_t rot_bytes  = (size_t) rows * 64u * sizeof(float);
        const int    tap_rows   = std::max(rows, 5);

        b.residual     = rt_.alloc(r, res_bytes);
        b.residual_alt = rt_.alloc(r, res_bytes);
        if (rt_.shmem_active() && rt_.shmem_attn_partial() && rt_.shmem_moe_partial() &&
            (size_t) rows * h_bytes <= rt_.shmem_partial_bytes()) {
            b.attn_full = { r, rt_.shmem_attn_partial(), rt_.shmem_partial_bytes() };
            b.ar_recv   = { r, rt_.shmem_moe_partial(),  rt_.shmem_partial_bytes() };
        } else {
            b.attn_full = rt_.alloc(r, (size_t) rows * h_bytes);
            b.ar_recv   = rt_.alloc(r, (size_t) rows * h_bytes);
        }
        b.moe_partial = rt_.alloc(r, (size_t) rows * h_bytes);
        b.tmp_x       = rt_.alloc(r, (size_t) rows * h_bytes);
        if (rows >= 128) b.tmp_q = rt_.alloc(r, (size_t) rows * attn_q_cols_ * sizeof(uint16_t));
        b.mhc_pre_a   = rt_.alloc(r, pre_bytes);
        b.mhc_pre_b   = rt_.alloc(r, pre_bytes);
        b.mhc_post_a  = rt_.alloc(r, pre_bytes);
        b.mhc_post_b  = rt_.alloc(r, pre_bytes);
        b.mhc_comb_a  = rt_.alloc(r, comb_bytes);
        b.mhc_comb_b  = rt_.alloc(r, comb_bytes);
        const size_t slots_cap = (size_t) std::max(kv_slots_cap_, rows);
        for (int ri = 0; ri < 3; ++ri) {
            auto & m        = b.meta_r[(size_t) ri];
            m.positions     = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.valid_lengths = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.slots         = rt_.alloc(r, slots_cap * sizeof(int32_t));
            {
                std::vector<int32_t> init_slots(slots_cap, 0);
                if (rt_.kind() == mc_backend_kind::AXCL) rt_.memcpy_h2d(r, m.slots.ptr, init_slots.data(), init_slots.size() * sizeof(int32_t), false);
                else if (m.slots.ptr) std::memcpy(m.slots.ptr, init_slots.data(), init_slots.size() * sizeof(int32_t));
            }
            m.ends            = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.block_counts    = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.swa_base        = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.swa_write_dest  = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.main_base       = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.pair_a_idx      = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.pair_b_idx      = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.main_write_dest = rt_.alloc(r, (size_t) rows * sizeof(int32_t));
            m.cos             = rt_.alloc(r, rot_bytes);
            m.sin             = rt_.alloc(r, rot_bytes);
            m.ccos            = rt_.alloc(r, rot_bytes);
            m.csin            = rt_.alloc(r, rot_bytes);
        }
        b.selected    = rt_.alloc(r, (size_t) rows * 512u * sizeof(int32_t));
        b.blocks      = rt_.alloc(r, (size_t) rows * 2048u * sizeof(int32_t));
        b.valid_mask  = rt_.alloc(r, (size_t) rows);
        b.dspark_taps   = rt_.alloc(r, 3u * (size_t) tap_rows * DSV41_HC_STREAMS * h_bytes);
        b.dspark_seed   = rt_.alloc(r, (size_t) tap_rows * h_bytes);
        b.dspark_mtp_kv = rt_.alloc(r, (size_t) DSV41_DSPARK_MTP_STAGES * (size_t) tap_rows * 512u * sizeof(uint16_t));
        b.lm_max_val  = rt_.alloc(r, (size_t) rows * 4u * sizeof(float));
        b.lm_argmax   = rt_.alloc(r, (size_t) rows * 4u * sizeof(int32_t));
        b.lm_topk_val = rt_.alloc(r, (size_t) rows * (size_t) DSV41_LM_TOPK_PER_RANK * sizeof(uint16_t));
        b.lm_topk_idx = rt_.alloc(r, (size_t) rows * (size_t) DSV41_LM_TOPK_PER_RANK * sizeof(int32_t));
        if (s == DSV41_SHARED_BANK) {
            for (int fi = 0; fi < 3; ++fi) b.verify_carry[(size_t) fi] = rt_.alloc(r, (size_t) rows * DSV41_CARRY_ROW_BYTES);
            const auto ml_cap = dsv41_meta_slab_layout::make(rows);
            b.meta_slab   = rt_.alloc(r, ml_cap.total_bytes);
            b.init_branch = rt_.alloc(r, (size_t) rows * h_bytes);
            b.init_pre    = rt_.alloc(r, pre_bytes);
            b.init_post   = rt_.alloc(r, pre_bytes);
            b.init_comb   = rt_.alloc(r, comb_bytes);
            std::vector<uint16_t> z_br((size_t) rows * (size_t) cfg_.hidden, 0);
            std::vector<float>    z_post((size_t) rows * DSV41_HC_STREAMS, 0.0f);
            std::vector<float>    i_pre((size_t) rows * DSV41_HC_STREAMS, 0.0f);
            std::vector<float>    i_comb((size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS, 0.0f);
            for (int t = 0; t < rows; ++t) {
                i_pre[(size_t) t * DSV41_HC_STREAMS] = 1.0f;
                for (int d = 0; d < DSV41_HC_STREAMS; ++d) {
                    i_comb[((size_t) t * DSV41_HC_STREAMS + (size_t) d) * DSV41_HC_STREAMS + (size_t) d] = 1.0f;
                }
            }
            if (rt_.kind() == mc_backend_kind::AXCL) {
                rt_.memcpy_h2d(r, b.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t), false);
                rt_.memcpy_h2d(r, b.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float), false);
                rt_.memcpy_h2d(r, b.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float), false);
                rt_.memcpy_h2d(r, b.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float), false);
            } else {
                if (b.init_branch.ptr) std::memcpy(b.init_branch.ptr, z_br.data(),   z_br.size() * sizeof(uint16_t));
                if (b.init_pre.ptr)    std::memcpy(b.init_pre.ptr,    i_pre.data(),  i_pre.size() * sizeof(float));
                if (b.init_post.ptr)   std::memcpy(b.init_post.ptr,   z_post.data(), z_post.size() * sizeof(float));
                if (b.init_comb.ptr)   std::memcpy(b.init_comb.ptr,   i_comb.data(), i_comb.size() * sizeof(float));
            }
            b.pinned_meta       = rt_.alloc_pinned_host(ml_cap.total_bytes);
            b.pinned_meta_bytes = ml_cap.total_bytes;
            b.pinned_res4       = rt_.alloc_pinned_host(res_bytes);
            b.pinned_res4_bytes = res_bytes;
        }
        b.cap_rows = rows;
        if (b.valid_mask.ptr) {
            if (rt_.kind() == mc_backend_kind::HOST_SIM) std::memset(b.valid_mask.ptr, 1, (size_t) rows);
            else { std::vector<uint8_t> ones((size_t) rows, 1u); rt_.memcpy_h2d(r, b.valid_mask.ptr, ones.data(), ones.size()); }
        }
    }
}

bool dsv41_rank_engine::bucket_loaded(int rank, int bucket_idx) const {
    if (mp_active()) return bucket_idx >= 0 && bucket_idx < DSV41_NUM_BUCKETS && mp_->caps().bucket_loaded[bucket_idx] != 0;
    if (!tribucket_active(rank) || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS) return false;
    const auto & rk = resolved_[(size_t) rank];
    return rk.sb_bucket[(size_t) bucket_idx][0] != nullptr ||
           rk.attn_batched_bucket[bucket_idx][0] != nullptr || rk.moe_bucket[bucket_idx] != nullptr;
}

int dsv41_rank_engine::max_loaded_bucket_rows(int rank) const {
    if (mp_active()) return mp_->caps().max_loaded_bucket_rows;
    int cap = 32;
    if (rank >= 0 && rank < (int) resolved_.size() && resolved_[(size_t) rank].has_tribucket) {
        if (bucket_loaded(rank, 5)) cap = 256;
        else if (bucket_loaded(rank, 4)) cap = 128;
        else if (bucket_loaded(rank, 3)) cap = 64;
    }
    return cap;
}

bool dsv41_rank_engine::upload_input_bf16_slot(int slot_id, const uint16_t * x_bf16, int rows,
                                               multichip_scheduler * sched) {
    if (!x_bf16 || rows <= 0) return false;
    const int    bank      = std::clamp(slot_id, 0, DSV41_SHARED_BANK);
    ensure_buffers_for_bank(bank, std::max(rows, max_loaded_bucket_rows(0)));
    const size_t h         = (size_t) cfg_.hidden;
    const size_t row_bytes = h * sizeof(uint16_t);
    const size_t bytes     = (size_t) rows * DSV41_HC_STREAMS * row_bytes;
    auto &       b0        = bufs_[(size_t) bank][0];
    std::vector<uint16_t> fallback_res4;
    uint16_t * dst_host = nullptr;
    bool       use_async = false;
    if (b0.pinned_res4 && b0.pinned_res4_bytes >= bytes) {
        dst_host  = static_cast<uint16_t *>(b0.pinned_res4);
        use_async = false;  // Fence DMA H2D before NPU Layer 0 reads residual
    } else {
        fallback_res4.resize((size_t) rows * DSV41_HC_STREAMS * h);
        dst_host  = fallback_res4.data();
        use_async = false;
    }
    for (int t = 0; t < rows; ++t) {
        const uint16_t * src = x_bf16 + (size_t) t * h;
        for (int s = 0; s < DSV41_HC_STREAMS; ++s) {
            std::memcpy(dst_host + ((size_t) t * DSV41_HC_STREAMS + (size_t) s) * h, src, row_bytes);
        }
    }
    (void) sched;
    for (int r = 0; r < cfg_.world; ++r) {
        if (!rt_.memcpy_h2d(r, bufs_[(size_t) bank][(size_t) r].residual.ptr, dst_host, bytes, use_async)) {
            return false;
        }
    }
    return true;
}

void dsv41_rank_engine::ensure_rope_tables(int need_pos) {
    if (rope_max_pos_ >= need_pos) return;
    constexpr double kPi = 3.14159265358979323846;
    for (int ratio = 0; ratio <= 2; ++ratio) {
        const double base = (ratio != 0) ? 160000.0 : 10000.0;
        double       freq[32];
        const double low  = std::floor(32.0 * std::log(65536.0 / (32.0 * 2.0 * kPi)) / std::log(base));
        const double high = std::ceil(32.0 * std::log(65536.0 / (2.0 * kPi)) / std::log(base));
        for (int d = 0; d < 32; ++d) {
            double f = std::pow(base, -static_cast<double>(2 * d) / 64.0);
            if (ratio != 0) {
                const double ramp = std::clamp((static_cast<double>(d) - low) / (high - low), 0.0, 1.0);
                f                 = f * (1.0 - ramp) + (f * ramp) / 16.0;
            }
            freq[d] = f;
        }
        auto & ctbl = rope_cos_tbl_[(size_t) ratio];
        auto & stbl = rope_sin_tbl_[(size_t) ratio];
        ctbl.resize((size_t) need_pos * 32u);
        stbl.resize((size_t) need_pos * 32u);
        for (int p = 0; p < need_pos; ++p) {
            for (int d = 0; d < 32; ++d) {
                const double ang                    = static_cast<double>(p) * freq[d];
                ctbl[(size_t) p * 32u + (size_t) d] = static_cast<float>(std::cos(ang));
                stbl[(size_t) p * 32u + (size_t) d] = static_cast<float>(std::sin(ang));
            }
        }
    }
    rope_max_pos_ = need_pos;
}


const mc_kernel_handle * dsv41_rank_engine::find_kernel(int rank, const std::string & role) const {
    if (rank < 0 || rank >= (int) kernels_.size()) return nullptr;
    auto it = kernels_[rank].find(role);
    return it == kernels_[rank].end() ? nullptr : &it->second;
}


int dsv41_rank_engine::loaded_kernel_count(int rank) const {
    if (mp_active()) return mp_->caps().loaded_kernel_count;
    if (rank < 0 || rank >= (int) kernels_.size()) return 0;
    return (int) kernels_[rank].size();
}

bool dsv41_rank_engine::tribucket_active(int rank) const {
    if (mp_active()) return mp_->caps().tribucket_active != 0;
    if (rank < 0 || rank >= (int) resolved_.size()) return false;
    return resolved_[rank].has_tribucket;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_attn_batched(int rank, int rows, int layer) const {
    if (!tribucket_active(rank) || layer < 0 || layer >= DSV41_LAYERS) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].attn_batched_bucket[ebi][layer]) return k;
    return resolved_[rank].attn_batched_bucket[dsv41_bucket_index(rows)][layer];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_attn_batched_carry(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].attn_batched_carry_full[ebi]) return k;
    return resolved_[rank].attn_batched_carry_full[dsv41_bucket_index(rows)];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_moe(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].moe_bucket[ebi]) return k;
    return resolved_[rank].moe_bucket[dsv41_bucket_index(rows)];
}

bool dsv41_rank_engine::using_mxfp8_lm_head(int rank) const {
    if (mp_active()) return mp_->caps().using_mxfp8_lm_head != 0;
    if (rank < 0 || rank >= (int) resolved_.size()) return false;
    if (cfg_.lm_head_fmt == dsv41_lm_head_fmt::BF16) return false;
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        if (resolved_[(size_t) rank].lm_head_bucket_mxfp8[bi] != nullptr) return true;
    }
    return false;
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_lm_head(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    auto pick = [&](int bi) -> const mc_kernel_handle * {
        if (cfg_.lm_head_fmt != dsv41_lm_head_fmt::BF16 && resolved_[rank].lm_head_bucket_mxfp8[bi]) {
            return resolved_[rank].lm_head_bucket_mxfp8[bi];
        }
        return resolved_[rank].lm_head_bucket[bi];
    };
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = pick(ebi)) return k;
    return pick(dsv41_bucket_index(rows));
}

const mc_kernel_handle * dsv41_rank_engine::resolve_bucket_dspark_main_proj(int rank, int rows) const {
    if (!tribucket_active(rank)) return nullptr;
    const int ebi = dsv41_exact_bucket_index(rows);
    if (const auto * k = resolved_[rank].dspark_main_proj[ebi]) return k;
    return resolved_[rank].dspark_main_proj[dsv41_bucket_index(rows)];
}

const mc_kernel_handle * dsv41_rank_engine::resolve_neulink_add(int rank, int rows, bool is_odd) const {
    if (rank < 0 || rank >= (int) resolved_.size()) return nullptr;
    if (rows == 2048) {
        return is_odd ? nullptr : resolved_[rank].neulink_add_even_2048;
    }
    if (rows == 1024) {
        return is_odd ? nullptr : resolved_[rank].neulink_add_even_1024;
    }
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        if (DSV41_BUCKET_ROWS[bi] == rows) {
            return is_odd ? resolved_[rank].neulink_add_odd_bucket[(size_t) bi]
                          : resolved_[rank].neulink_add_even_bucket[(size_t) bi];
        }
    }
    return nullptr;
}

bool dsv41_rank_engine::bind_neulink_add_call(int                      rank,
                                              const mc_kernel_handle * k,
                                              void *                   sym_ptr,
                                              size_t                   full_bytes,
                                              dsv41_kernel_call &      out_call) {
    out_call = {};
    if (!k || !sym_ptr || full_bytes == 0) return false;
    if (rank < 0 || rank >= (int) neulink_dummy_io_.size()) return false;
    if (!neulink_dummy_io_[(size_t) rank].ptr) {
        neulink_dummy_io_[(size_t) rank] = rt_.alloc(rank, 256u);
    }
    void * dummy_p = neulink_dummy_io_[(size_t) rank].ptr;

    out_call.handle = k;
    out_call.group  = 0;
    if (k->input_names.empty() && k->output_names.empty()) {
        // Pure NeuLink kernel with 0 runtime IO or HOST_SIM metadata-free handle.
        return true;
    }

    std::map<std::string, mc_io_tensor> in_m;
    std::map<std::string, mc_io_tensor> out_m;
    for (size_t i = 0; i < k->input_names.size() && i < k->input_bytes.size(); ++i) {
        const std::string & nm = k->input_names[i];
        const uint64_t      nb = k->input_bytes[i];
        if (nm == "buffer" || nm == "partial") {
            in_m[nm] = { sym_ptr, full_bytes };
        } else if (dummy_p && nb <= 256u) {
            in_m[nm] = { dummy_p, nb };
        }
    }
    for (size_t i = 0; i < k->output_names.size() && i < k->output_bytes.size(); ++i) {
        const std::string & nm = k->output_names[i];
        const uint64_t      nb = k->output_bytes[i];
        if (nm == "buffer" || nm == "partial") {
            out_m[nm] = { sym_ptr, full_bytes };
        } else if (dummy_p && nb <= 256u) {
            out_m[nm] = { dummy_p, nb };
        }
    }
    return dsv41_bind_named_io(*k, in_m, out_m, out_call, 0);
}

bool dsv41_rank_engine::lm_head_has_topk(int rank, int rows) const {
    if (!ready_ || rows <= 0) return false;
    const int r = std::clamp(rank, 0, std::max(0, cfg_.world - 1));
    const mc_kernel_handle * lm = resolve_bucket_lm_head(r, rows);
    if (!lm) lm = resolved_[(size_t) r].lm_head_fused;
    if (!lm) return false;
    bool has_v = false, has_i = false;
    for (const auto & on : lm->output_names) {
        if (on == "local_topk_val") has_v = true;
        if (on == "local_topk_idx") has_i = true;
    }
    return has_v && has_i;
}

bool dsv41_rank_engine::read_lm_head_topk_local(int rank, int bank, int rows,
                                                uint16_t * dst_val_bf16, int32_t * dst_idx_i32) {
    if (!ready_ || rows <= 0 || !dst_val_bf16 || !dst_idx_i32) return false;
    const int bidx = std::clamp(bank, 0, DSV41_SHARED_BANK);
    const int r    = std::clamp(rank, 0, std::max(0, cfg_.world - 1));
    ensure_buffers_for_bank(bidx, rows);
    auto & b = bufs_[(size_t) bidx][(size_t) r];
    if (!b.lm_topk_val.ptr || !b.lm_topk_idx.ptr) return false;
    const size_t n = (size_t) rows * (size_t) DSV41_LM_TOPK_PER_RANK;
    rt_.bind_thread(r);
    return rt_.memcpy_d2h(r, dst_val_bf16, b.lm_topk_val.ptr, n * sizeof(uint16_t), false) &&
           rt_.memcpy_d2h(r, dst_idx_i32,  b.lm_topk_idx.ptr, n * sizeof(int32_t),  false);
}

bool dsv41_rank_engine::read_lm_head_top1_all_rows(int bank, int rows, multichip_scheduler & sched,
                                                   std::vector<vocab_shard_top1> & out_top1) {
    if (!ready_ || rows <= 0) return false;
    const int bidx = std::clamp(bank, 0, DSV41_SHARED_BANK);
    ensure_buffers_for_bank(bidx, rows);
    const mc_kernel_handle * lm_fused = resolve_bucket_lm_head(0, rows);
    if (!lm_fused) lm_fused = resolved_[0].lm_head_fused;
    if (!lm_fused) return false;
    const size_t n4 = (size_t) rows * 4u;
    std::vector<std::vector<float>>   r_vals((size_t) cfg_.world, std::vector<float>(n4, -1e30f));
    std::vector<std::vector<int32_t>> r_ids((size_t) cfg_.world, std::vector<int32_t>(n4, 0));
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        auto & b = bufs_[(size_t) bidx][(size_t) rank];
        rt_.memcpy_d2h(rank, r_vals[(size_t) rank].data(), b.lm_max_val.ptr, n4 * sizeof(float), false);
        rt_.memcpy_d2h(rank, r_ids[(size_t) rank].data(),  b.lm_argmax.ptr,  n4 * sizeof(int32_t), false);
    });
    out_top1.resize((size_t) rows);
    for (int row = 0; row < rows; ++row) {
        vocab_shard_top1 gbest;
        for (int r = 0; r < cfg_.world; ++r) {
            const float *   vp = r_vals[(size_t) r].data() + (size_t) row * 4u;
            const int32_t * ip = r_ids[(size_t) r].data()  + (size_t) row * 4u;
            for (int c = 0; c < 4; ++c) {
                if (vp[c] > gbest.val) {
                    gbest.val = vp[c];
                    gbest.id  = ip[c];
                }
            }
        }
        out_top1[(size_t) row] = gbest;
    }
    return true;
}


bool dsv41_bind_named_io(const mc_kernel_handle &                    k,
                         const std::map<std::string, mc_io_tensor> & in_by_name,
                         const std::map<std::string, mc_io_tensor> & out_by_name,
                         dsv41_kernel_call &                         out,
                         uint32_t                                    group) {
    out        = {};
    out.handle = &k;
    out.group  = group;

    if (!k.input_names.empty() || !k.output_names.empty()) {
        out.inputs.resize(k.input_names.size());
        for (size_t i = 0; i < k.input_names.size(); ++i) {
            const mc_io_tensor * found = nullptr;
            if (auto it = in_by_name.find(k.input_names[i]); it != in_by_name.end() && it->second.ptr) {
                found = &it->second;
            } else if (auto oit = out_by_name.find(k.input_names[i]); oit != out_by_name.end() && oit->second.ptr) {
                found = &oit->second;
            }
            if (!found) {
                std::fprintf(stderr, "[dsv41] ERROR: bind_named_io rank=%d kernel='%s' missing input[%zu]='%s'\n",
                             k.rank, k.role.c_str(), i, k.input_names[i].c_str());
                std::fflush(stderr);
                return false;
            }
            const size_t need = (i < k.input_bytes.size()) ? k.input_bytes[i] : 0;
            if (need > 0 && found->bytes < need) {
                std::fprintf(stderr,
                             "[dsv41] ERROR: bind_named_io rank=%d kernel='%s' input[%zu]='%s' too small (got=%zu < need=%zu)\n",
                             k.rank, k.role.c_str(), i, k.input_names[i].c_str(), found->bytes, need);
                std::fflush(stderr);
                return false;
            }
            out.inputs[i] = { found->ptr, (need > 0) ? need : found->bytes };
        }
        out.outputs.resize(k.output_names.size());
        for (size_t i = 0; i < k.output_names.size(); ++i) {
            auto it = out_by_name.find(k.output_names[i]);
            if (it == out_by_name.end() || !it->second.ptr) {
                std::fprintf(stderr, "[dsv41] ERROR: bind_named_io rank=%d kernel='%s' missing output[%zu]='%s'\n",
                             k.rank, k.role.c_str(), i, k.output_names[i].c_str());
                std::fflush(stderr);
                return false;
            }
            const size_t need = (i < k.output_bytes.size()) ? k.output_bytes[i] : 0;
            if (need > 0 && it->second.bytes < need) {
                std::fprintf(stderr,
                             "[dsv41] ERROR: bind_named_io rank=%d kernel='%s' output[%zu]='%s' too small (got=%zu < need=%zu)\n",
                             k.rank, k.role.c_str(), i, k.output_names[i].c_str(), it->second.bytes, need);
                std::fflush(stderr);
                return false;
            }
            out.outputs[i] = { it->second.ptr, (need > 0) ? need : it->second.bytes };
        }
        return true;
    }

    // HOST_SIM / nameless metadata fallback: bind deterministically in map key order.
    out.inputs.reserve(in_by_name.size());
    for (const auto & [name, t] : in_by_name) {
        (void) name;
        out.inputs.push_back(t);
    }
    out.outputs.reserve(out_by_name.size());
    for (const auto & [name, t] : out_by_name) {
        (void) name;
        out.outputs.push_back(t);
    }
    return true;
}



bool dsv41_rank_engine::alloc_layer_swa_pool(int rank, int layer, int group_idx, int idx_in_group,
                                             size_t swa_rows_a, dsv41_persistent_kv_pool & ka,
                                             const std::vector<uint8_t> & init_swa_scale) {
    auto &       e            = ka.layers[layer];
    const size_t swa_layer_b  = swa_rows_a * 512u;
    const size_t swas_layer_b = swa_rows_a * 16u;
    if (ka.uses_kv_descriptors) {
        // Per-layer 4KB-aligned allocations guarantee 32B PA alignment and eliminate swa_scale_shadow.
        e.owns_swa  = true;
        e.swa       = rt_.alloc(rank, swa_layer_b);
        e.swa_scale = rt_.alloc(rank, swas_layer_b);
        if (!e.swa.ptr || !e.swa_scale.ptr) return false;
        e.swa_start       = rt_.alloc_u64_addr_u32(rank, e.swa.ptr);
        e.swa_scale_start = rt_.alloc_u64_addr_u32(rank, e.swa_scale.ptr);
        if (!e.swa_start.ptr || !e.swa_scale_start.ptr) return false;
    } else {
        e.owns_swa = false;
        e.swa = { rank, static_cast<uint8_t *>(ka.sb_swa[(size_t) group_idx].ptr) + (size_t) idx_in_group * swa_layer_b,
                  swa_layer_b };
        if (idx_in_group > 0 && (swas_layer_b % 128u) != 0u) {
            e.swa_scale = rt_.alloc(rank, swas_layer_b);
            if (!e.swa_scale.ptr) return false;
        } else {
            e.swa_scale = { rank,
                            static_cast<uint8_t *>(ka.sb_swa_scale[(size_t) group_idx].ptr) +
                                (size_t) idx_in_group * swas_layer_b,
                            swas_layer_b };
        }
    }
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memset(e.swa.ptr, 0, swa_layer_b);
        std::memset(e.swa_scale.ptr, 127, swas_layer_b);
        return true;
    }
    const std::vector<uint8_t> init_swa_zero(swa_layer_b, 0u);
    rt_.memcpy_h2d(rank, e.swa.ptr, init_swa_zero.data(), init_swa_zero.size());
    rt_.memcpy_h2d(rank, e.swa_scale.ptr, init_swa_scale.data(), init_swa_scale.size());
    if (!ka.uses_kv_descriptors) {
        uint8_t * packed_p = static_cast<uint8_t *>(ka.sb_swa_scale[(size_t) group_idx].ptr) +
                             (size_t) idx_in_group * swas_layer_b;
        if (packed_p != e.swa_scale.ptr) {
            rt_.memcpy_h2d(rank, packed_p, init_swa_scale.data(), init_swa_scale.size());
        }
    }
    return true;
}

bool dsv41_rank_engine::alloc_layer_main_pool(int rank, int layer, int eff_cap_ctx, int max_bucket,
                                              int pool_slots, bool use_trash, dsv41_persistent_kv_pool & ka) {
    const dsv41_layer_spec spec = dsv41_describe_layer(layer);
    auto &                 e    = ka.layers[layer];
    if (spec.mode == dsv41_layer_mode::REINDEX || spec.mode == dsv41_layer_mode::REUSE_R2 ||
        spec.mode == dsv41_layer_mode::REUSE_R1) {
        if (spec.kv_source < 0) return true;
        const auto & src    = ka.layers[spec.kv_source];
        e.owns_main         = false;
        e.main              = src.main;
        e.main_scale        = src.main_scale;
        e.index             = src.index;
        e.index_scale       = src.index_scale;
        e.main_start        = src.main_start;
        e.main_scale_start  = src.main_scale_start;
        e.index_start       = src.index_start;
        e.index_scale_start = src.index_scale_start;
        return true;
    }
    if (spec.mode != dsv41_layer_mode::FULL && spec.mode != dsv41_layer_mode::PUBLISH) {
        return true;
    }
    const size_t cap       = (size_t) dsv41_kv_pool_capacity(eff_cap_ctx, max_bucket, spec.ratio);
    const size_t main_rows = (size_t) pool_slots * cap + (use_trash ? 1u : 0u);
    e.owns_main            = true;
    e.main                 = rt_.alloc(rank, main_rows * 256u);
    e.main_scale           = rt_.alloc(rank, main_rows * 32u);
    e.index                = rt_.alloc(rank, main_rows * 64u);
    e.index_scale          = rt_.alloc(rank, main_rows * 4u);
    if (!e.main.ptr || !e.main_scale.ptr || !e.index.ptr || !e.index_scale.ptr) return false;
    if (ka.uses_kv_descriptors) {
        e.main_start        = rt_.alloc_u64_addr_u32(rank, e.main.ptr);
        e.main_scale_start  = rt_.alloc_u64_addr_u32(rank, e.main_scale.ptr);
        e.index_start       = rt_.alloc_u64_addr_u32(rank, e.index.ptr);
        e.index_scale_start = rt_.alloc_u64_addr_u32(rank, e.index_scale.ptr);
        if (!e.main_start.ptr || !e.main_scale_start.ptr ||
            !e.index_start.ptr || !e.index_scale_start.ptr) return false;
    }
    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
        std::memset(e.main.ptr, 0, main_rows * 256u);
        // FP8_E4M3: 0x00 = 0.0f; 0x7F (127) is NaN -> +inf in AX8860 NVFP4 dequantize.
        std::memset(e.main_scale.ptr, 0, main_rows * 32u);
        std::memset(e.index.ptr, 0, main_rows * 64u);
        std::memset(e.index_scale.ptr, 127, main_rows * 4u);  // E8M0: 127 = 1.0f
    } else if (use_trash) {
        const size_t               trash = main_rows - 1u;
        const std::vector<uint8_t> z256(256u, 0u);
        const std::vector<uint8_t> s_e8m0(4u, 127u);  // E8M0 1.0f for MXFP4 index_scale only
        rt_.memcpy_h2d(rank, static_cast<uint8_t *>(e.main.ptr) + trash * 256u, z256.data(), 256u);
        rt_.memcpy_h2d(rank, static_cast<uint8_t *>(e.main_scale.ptr) + trash * 32u, z256.data(), 32u);
        rt_.memcpy_h2d(rank, static_cast<uint8_t *>(e.index.ptr) + trash * 64u, z256.data(), 64u);
        rt_.memcpy_h2d(rank, static_cast<uint8_t *>(e.index_scale.ptr) + trash * 4u, s_e8m0.data(), 4u);
        if (spec.mode == dsv41_layer_mode::FULL && spec.ratio == 2) {
            for (int sl = 0; sl < pool_slots; ++sl) {
                const size_t r0 = (size_t) sl * cap;
                rt_.memcpy_h2d(rank, static_cast<uint8_t *>(e.main.ptr) + r0 * 256u, z256.data(), 256u);
                rt_.memcpy_h2d(rank, static_cast<uint8_t *>(e.main_scale.ptr) + r0 * 32u, z256.data(), 32u);
                rt_.memcpy_h2d(rank, static_cast<uint8_t *>(e.index.ptr) + r0 * 64u, z256.data(), 64u);
                rt_.memcpy_h2d(rank, static_cast<uint8_t *>(e.index_scale.ptr) + r0 * 4u, s_e8m0.data(), 4u);
            }
        }
    }
    if (spec.mode == dsv41_layer_mode::FULL && use_trash) {
        // Keep >= compiled 12-SB carry_pool floor (typically 8 slots = 32 KB) so dynamic pool_slots < 8 fits.
        const int    sb_cp_slots = compiled_sb_carry_slots(rank);
        const int    carry_slots = std::max(pool_slots, sb_cp_slots);
        const size_t cp_bytes    = (size_t) carry_slots * DSV41_CARRY_ROW_BYTES;
        e.carry_pool             = rt_.alloc(rank, cp_bytes);
        if (!e.carry_pool.ptr) return false;
        if (rt_.kind() == mc_backend_kind::HOST_SIM) {
            std::memset(e.carry_pool.ptr, 0, cp_bytes);
        } else {
            const std::vector<uint8_t> zcp(cp_bytes, 0u);
            rt_.memcpy_h2d(rank, e.carry_pool.ptr, zcp.data(), zcp.size());
        }
        // When pool_slots > compiled 12-SB carry_pool slots (e.g. -np 16 on 8-slot 12-SB), allocate an
        // 8-slot scratch view so 12-SB prefill & solo tail bind exact compiled byte size without recompiling 12-SB.
        if (carry_slots > sb_cp_slots) {
            const size_t sc_bytes = (size_t) sb_cp_slots * DSV41_CARRY_ROW_BYTES;
            e.sb_carry_scratch    = rt_.alloc(rank, sc_bytes);
            if (!e.sb_carry_scratch.ptr) return false;
            if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                std::memset(e.sb_carry_scratch.ptr, 0, sc_bytes);
            } else {
                const std::vector<uint8_t> zsc(sc_bytes, 0u);
                rt_.memcpy_h2d(rank, e.sb_carry_scratch.ptr, zsc.data(), zsc.size());
            }
        }
    }
    return true;
}

void dsv41_rank_engine::attach_sb_kv_inputs(const dsv41_persistent_kv_pool & ka, int group_idx, int base_layer,
                                            std::map<std::string, mc_io_tensor> & in_s) const {
    const auto & gd = kDsv41SbGroups[group_idx];
    if (ka.uses_kv_descriptors) {
        for (int li = 0; li < gd.k; ++li) {
            const auto &      le  = ka.layers[base_layer + li];
            const std::string sfx = std::to_string(li);
            in_s["swa_" + sfx]             = { le.swa.ptr, le.swa.bytes };
            in_s["swa_scale_" + sfx]       = { le.swa_scale.ptr, le.swa_scale.bytes };
            in_s["swa_start_" + sfx]       = { le.swa_start.ptr, le.swa_start.bytes };
            in_s["swa_scale_start_" + sfx] = { le.swa_scale_start.ptr, le.swa_scale_start.bytes };
        }
    } else {
        in_s["swa_b"]       = { ka.sb_swa[(size_t) group_idx].ptr, ka.sb_swa[(size_t) group_idx].bytes };
        in_s["swa_scale_b"] = { ka.sb_swa_scale[(size_t) group_idx].ptr, ka.sb_swa_scale[(size_t) group_idx].bytes };
    }
    const auto & lead = ka.layers[base_layer];
    if (ka.uses_kv_descriptors && lead.main.ptr && lead.main_start.ptr) {
        in_s["main_start_addr"]       = { lead.main_start.ptr, lead.main_start.bytes };
        in_s["main_scale_start_addr"] = { lead.main_scale_start.ptr, lead.main_scale_start.bytes };
    }
    if (ka.uses_kv_descriptors && lead.index.ptr && lead.index_start.ptr) {
        in_s["index_start_addr"]       = { lead.index_start.ptr, lead.index_start.bytes };
        in_s["index_scale_start_addr"] = { lead.index_scale_start.ptr, lead.index_scale_start.bytes };
    }
}

bool dsv41_rank_engine::init_persistent_kv_pool(int context_len, int max_bucket, int max_slots) {
    if (mp_active()) return mp_->init_persistent_kv_pool(context_len, max_bucket, max_slots);
    if (!ready_ || context_len <= 0 || max_bucket <= 0) {
        return false;
    }
    int kv_ctx = context_len;
    if (const char * env_ctx = std::getenv("GGML_AXERA_DSV41_KV_CTX"); env_ctx && env_ctx[0]) {
        const int v = std::atoi(env_ctx);
        if (v >= 1024) kv_ctx = v;
    }

    bool has_batched_attn = false;
    bool uses_kv_desc     = false;
    if (!resolved_.empty()) {
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            const mc_kernel_handle * sb0 = resolved_[0].sb_bucket[(size_t) bi][0];
            if (sb0) {
                has_batched_attn = true;
                if (std::find(sb0->input_names.begin(), sb0->input_names.end(), "swa_start_0") != sb0->input_names.end()) {
                    uses_kv_desc = true;
                }
                break;
            }
            if (resolved_[0].attn_batched_bucket[bi][0] != nullptr ||
                resolved_[0].attn_batched_carry_full[bi] != nullptr) {
                has_batched_attn = true;
            }
        }
    }
    if (mb_mega_verify_any_ready() || mega_prefill_ready(/*ced_only=*/true)) {
        has_batched_attn = true;
        uses_kv_desc     = true;
    }

    const int n_slots     = std::clamp(max_slots, 1, DSV41_MAX_SLOTS);
    max_kv_slots_         = n_slots;
    const int eff_cap_ctx = uses_kv_desc ? kv_ctx : context_len;
    kv_slots_cap_         = std::max(kv_slots_cap_, dsv41_kv_pool_capacity(eff_cap_ctx, max_bucket, 1));

    const bool use_trash   = (n_slots >= 2) || has_batched_attn;
    int        detected_ps = (n_slots > 8) ? DSV41_MAX_SLOTS : 8;
    if (!uses_kv_desc && !resolved_.empty()) {
        for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
            const mc_kernel_handle * kh = resolved_[0].sb_bucket[(size_t) bi][0];
            if (!kh) kh = resolved_[0].attn_batched_bucket[bi][0];
            if (!kh) continue;
            for (size_t ii = 0; ii < kh->input_names.size() && ii < kh->input_bytes.size(); ++ii) {
                if (kh->input_names[ii] == "swa" || kh->input_names[ii] == "swa_b") {
                    const size_t div = (kh->input_names[ii] == "swa_b") ? 2u : 1u;
                    const int    ps  = (int) (((kh->input_bytes[ii] / div) / 512u) / (size_t) DSV41_SWA_RING_SLOTS);
                    if (ps == 8 || ps == 16 || ps == 32) {
                        detected_ps = ps;
                        break;
                    }
                }
            }
            break;
        }
    }

    int pool_slots = use_trash ? std::clamp(detected_ps, 8, DSV41_MAX_SLOTS) : 1;
    if (uses_kv_desc) {
        if (const char * env_sl = std::getenv("GGML_AXERA_DSV41_KV_SLOTS"); env_sl && env_sl[0]) {
            pool_slots = std::clamp(std::atoi(env_sl), 1, DSV41_MAX_SLOTS);
        } else if (eff_cap_ctx < 262144) {
            // Dynamic context < 262K cannot use static 262K SP4 prefill; shrink slots to -np for max CMM savings.
            pool_slots = n_slots;
        } else {
            pool_slots = std::max(8, n_slots);
        }
    }
    const size_t swa_rows_1 = (size_t) DSV41_SWA_RING_SLOTS;
    const size_t swa_rows_a = (size_t) pool_slots * swa_rows_1 + (use_trash ? 1u : 0u);
    const size_t swa_b1     = swa_rows_1 * 512u;
    const size_t swa_sb1    = swa_rows_1 * 16u;
    const size_t carry_b    = 2u * 512u * sizeof(float);

    if ((int) kv_all_.size() < cfg_.world) {
        kv_all_.resize((size_t) cfg_.world);
    }
    if ((int) slot_verify_carry_.size() < cfg_.world) {
        slot_verify_carry_.resize((size_t) cfg_.world);
    }

    for (int r = 0; r < cfg_.world; ++r) {
        auto & ka = kv_all_[(size_t) r];
        if (!ka.allocated) {
            ka.context_len         = eff_cap_ctx;
            ka.max_bucket          = max_bucket;
            ka.total_slots         = pool_slots;
            ka.has_trash_row       = use_trash;
            ka.uses_kv_descriptors = uses_kv_desc;
            const std::vector<uint8_t> init_swa_scale(swa_rows_a * 16u, 127u);

            const size_t swa_layer_b  = swa_rows_a * 512u;
            const size_t swas_layer_b = swa_rows_a * 16u;
            if (!uses_kv_desc) {
                for (int g = 0; g < 12; ++g) {
                    const int k = kDsv41SbGroups[g].k;
                    ka.sb_swa[(size_t) g]       = rt_.alloc(r, (size_t) k * swa_layer_b);
                    ka.sb_swa_scale[(size_t) g] = rt_.alloc(r, (size_t) k * swas_layer_b);
                    if (!ka.sb_swa[(size_t) g].ptr || !ka.sb_swa_scale[(size_t) g].ptr) return false;
                }
            }
            for (int l = 0; l < DSV41_LAYERS; ++l) {
                int       idx_in = 0;
                const int g      = dsv41_find_sb_group(l, idx_in);
                if (!alloc_layer_swa_pool(r, l, g, idx_in, swa_rows_a, ka, init_swa_scale)) return false;
                if (!alloc_layer_main_pool(r, l, eff_cap_ctx, max_bucket, pool_slots, use_trash, ka)) return false;
            }
            if (use_trash) {
                for (int sl = 0; sl < pool_slots; ++sl) {
                    for (int fi = 0; fi < 3; ++fi) {
                        if (!slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr) {
                            const size_t svc_bytes = (size_t) DSV41_SLOT_CARRY_CAP * DSV41_CARRY_ROW_BYTES;
                            slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi] = rt_.alloc(r, svc_bytes);
                            if (!slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr) return false;
                            if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                                std::memset(slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr, 0, svc_bytes);
                            } else {
                                std::vector<uint8_t> z(svc_bytes, 0u);
                                rt_.memcpy_h2d(r, slot_verify_carry_[(size_t) r][(size_t) sl][(size_t) fi].ptr, z.data(), z.size());
                            }
                        }
                    }
                }
            }
            ka.allocated = true;
        }

        if ((int) kv_pools_[(size_t) r].size() < n_slots) {
            kv_pools_[(size_t) r].resize((size_t) n_slots);
        }
        for (int sl = 0; sl < n_slots; ++sl) {
            auto & kp = kv_pools_[(size_t) r][(size_t) sl];
            if (kp.allocated) {
                continue;
            }
            kp.context_len   = eff_cap_ctx;
            kp.max_bucket    = max_bucket;
            kp.total_slots   = 1;
            kp.has_trash_row = false;
            for (int l = 0; l < DSV41_LAYERS; ++l) {
                const dsv41_layer_spec spec = dsv41_describe_layer(l);
                const auto &           all  = ka.layers[l];
                auto &                 e    = kp.layers[l];
                e.owns_swa                  = false;
                e.owns_main                 = false;
                e.swa       = { r, static_cast<uint8_t *>(all.swa.ptr) + (size_t) sl * swa_b1, swa_b1 };
                e.swa_scale = { r, static_cast<uint8_t *>(all.swa_scale.ptr) + (size_t) sl * swa_sb1, swa_sb1 };
                if (spec.ratio == 2 && spec.mode == dsv41_layer_mode::FULL) {
                    e.carry = rt_.alloc(r, carry_b);
                    if (!e.carry.ptr) return false;
                }
                if (all.main.ptr) {
                    const size_t cap = (size_t) dsv41_kv_pool_capacity(eff_cap_ctx, max_bucket, spec.ratio);
                    e.main       = { r, static_cast<uint8_t *>(all.main.ptr) + (size_t) sl * cap * 256u, cap * 256u };
                    e.main_scale = { r, static_cast<uint8_t *>(all.main_scale.ptr) + (size_t) sl * cap * 32u, cap * 32u };
                }
                if (all.index.ptr) {
                    const size_t cap = (size_t) dsv41_kv_pool_capacity(eff_cap_ctx, max_bucket, spec.ratio);
                    e.index       = { r, static_cast<uint8_t *>(all.index.ptr) + (size_t) sl * cap * 64u, cap * 64u };
                    e.index_scale = { r, static_cast<uint8_t *>(all.index_scale.ptr) + (size_t) sl * cap * 4u, cap * 4u };
                }
            }
            kp.allocated = true;
        }
    }
    return true;
}

bool dsv41_rank_engine::batched_attn_ready(int bucket_idx) const {
    if (mp_active()) return bucket_idx >= 0 && bucket_idx < DSV41_NUM_BUCKETS && mp_->caps().batched_attn_ready[bucket_idx] != 0;
    if (!ready_ || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS || resolved_.empty()) return false;
    if (kv_all_.empty() || !kv_all_[0].allocated || !kv_all_[0].has_trash_row ||
        (!kv_all_[0].uses_kv_descriptors && kv_all_[0].total_slots < 8)) {
        return false;
    }
    const int rows = DSV41_BUCKET_ROWS[bucket_idx];
    const bool exact_lmh_ok = (rows >= 8) ||
        (cfg_.lm_head_fmt != dsv41_lm_head_fmt::BF16 && resolved_[0].lm_head_bucket_mxfp8[bucket_idx] != nullptr) ||
        (resolved_[0].lm_head_bucket[bucket_idx] != nullptr);
    if (rt_.shmem_active() && shard_world() > 1) {
        if (exact_lmh_ok) {
            bool sb_ok = true;
            for (int si = 0; si < 7; ++si) {
                if (si == 2) continue;
                if (!resolved_[0].sb_bucket[(size_t) bucket_idx][(size_t) si]) { sb_ok = false; break; }
            }
            if (sb_ok) return true;
        }
    }
    if (!resolved_[0].moe_bucket[bucket_idx]) return false;
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        if (!resolved_[0].attn_batched_bucket[bucket_idx][l]) return false;
    }
    return true;
}

bool dsv41_rank_engine::batched_attn_carry_ready(int bucket_idx) const {
    if (mp_active()) return bucket_idx >= 0 && bucket_idx < DSV41_NUM_BUCKETS && mp_->caps().batched_attn_carry_ready[bucket_idx] != 0;
    if (!ready_ || bucket_idx < 0 || bucket_idx >= DSV41_NUM_BUCKETS || resolved_.empty()) return false;
    if (kv_all_.empty() || !kv_all_[0].allocated || !kv_all_[0].has_trash_row ||
        (!kv_all_[0].uses_kv_descriptors && kv_all_[0].total_slots < 8) ||
        !kv_all_[0].layers[2].carry_pool.ptr) {
        return false;
    }
    const int rows = DSV41_BUCKET_ROWS[bucket_idx];
    const bool exact_lmh_ok = (rows >= 8) ||
        (cfg_.lm_head_fmt != dsv41_lm_head_fmt::BF16 && resolved_[0].lm_head_bucket_mxfp8[bucket_idx] != nullptr) ||
        (resolved_[0].lm_head_bucket[bucket_idx] != nullptr);
    if (rt_.shmem_active() && shard_world() > 1 && exact_lmh_ok) {
        bool sb_ok = true;
        for (int si = 0; si < 7; ++si) {
            if (si == 2 && rows < 2) continue;
            if (!resolved_[0].sb_bucket[(size_t) bucket_idx][(size_t) si]) { sb_ok = false; break; }
        }
        if (sb_ok) return true;
    }
    if (!resolved_[0].moe_bucket[bucket_idx]) return false;
    if (!resolved_[0].attn_batched_carry_full[bucket_idx]) return false;
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        if (dsv41_describe_layer(l).mode == dsv41_layer_mode::FULL) continue;
        if (!resolved_[0].attn_batched_bucket[bucket_idx][l]) return false;
    }
    return true;
}

int dsv41_rank_engine::max_batched_bucket_rows(bool need_tails, bool require_carry) const {
    if (mp_active()) return mp_->caps().max_batched_bucket_rows[need_tails ? 1 : 0][require_carry ? 1 : 0];
    int best = 0;
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        const bool ok = require_carry ? batched_attn_carry_ready(bi) : (batched_attn_ready(bi) || batched_attn_carry_ready(bi));
        if (!ok) continue;
        const int rows = DSV41_BUCKET_ROWS[bi];
        if (need_tails && !resolve_bucket_lm_head(0, rows)) continue;
        best = std::max(best, rows);
    }
    return best > 0 ? best : 32;
}

bool dsv41_rank_engine::build_batched_exec_plan(int bucket_idx, bool enable_dspark, bool use_carry_pool) {
    if (mp_active()) return mp_->build_batched_exec_plan(bucket_idx, enable_dspark, use_carry_pool);
    if (use_carry_pool ? !batched_attn_carry_ready(bucket_idx) : !batched_attn_ready(bucket_idx)) return false;
    const int    rows       = DSV41_BUCKET_ROWS[bucket_idx];
    const size_t full_elems = (size_t) rows * (size_t) cfg_.hidden;
    const size_t full_bytes = full_elems * sizeof(uint16_t);
    const size_t res_bytes  = (size_t) DSV41_HC_STREAMS * full_bytes;
    const size_t pre_bytes  = (size_t) rows * DSV41_HC_STREAMS * sizeof(float);
    const size_t comb_bytes = (size_t) rows * DSV41_HC_STREAMS * DSV41_HC_STREAMS * sizeof(float);
    const size_t i32_bytes  = (size_t) rows * sizeof(int32_t);
    const size_t rot_bytes  = (size_t) rows * 64u * sizeof(float);

    ensure_buffers_for_bank(DSV41_SHARED_BANK, std::max(rows, max_loaded_bucket_rows(0)));

    for (int r = 0; r < cfg_.world; ++r) {
        ensure_ar_host_ptr(r, full_elems);
        auto &       plan     = batched_plans_[(size_t) r][(size_t) bucket_idx];
        plan.bucket_rows      = rows;
        plan.uses_carry_pool  = use_carry_pool;
        plan.layers.assign(DSV41_LAYERS, {});
        plan.tails.clear();
        auto &       b    = bufs_[DSV41_SHARED_BANK][(size_t) r];
        auto &       ka_p = kv_all_[(size_t) r];
        const auto * rw   = (r < (int) weights_.size() && weights_[(size_t) r].loaded) ? &weights_[(size_t) r] : nullptr;

        const bool can_use_fused = rt_.shmem_active() && shard_world() > 1 &&
                                   b.attn_full.ptr != nullptr && b.attn_full.ptr == rt_.shmem_attn_partial() &&
                                   b.ar_recv.ptr != nullptr && b.ar_recv.ptr == rt_.shmem_moe_partial() &&
                                   full_bytes <= rt_.shmem_partial_bytes();

        const auto ml      = dsv41_meta_slab_layout::make(rows);
        const bool use_ms  = (b.meta_slab.ptr != nullptr && b.meta_slab.bytes >= ml.total_bytes);
        const bool use_l0i = (b.init_branch.ptr != nullptr && b.init_pre.ptr != nullptr &&
                              b.init_post.ptr != nullptr && b.init_comb.ptr != nullptr);
        // Super-Block Backbone: collapse 40 layers -> 12 Super-Block calls when superblock kernels are present.
        bool can_use_sb = can_use_fused && rw != nullptr && (ka_p.uses_kv_descriptors || ka_p.sb_swa[0].ptr != nullptr);
        if (can_use_sb) {
            for (int g = 0; g < 12; ++g) {
                const auto & gd  = kDsv41SbGroups[g];
                const int    ti  = (use_carry_pool && rows >= 2 && gd.carry_tmpl_idx >= 0) ? gd.carry_tmpl_idx : gd.tmpl_idx;
                if (!resolved_[(size_t) r].sb_bucket[(size_t) bucket_idx][(size_t) ti]) {
                    can_use_sb = false;
                    break;
                }
            }
        }
        if (can_use_sb) {
            plan.layers.assign(12, {});
            for (int g = 0; g < 12; ++g) {
                const auto & gd    = kDsv41SbGroups[g];
                const int    l     = gd.l0;
                const bool   is_cf = (use_carry_pool && rows >= 2 && gd.carry_tmpl_idx >= 0);
                const int    ti    = is_cf ? gd.carry_tmpl_idx : gd.tmpl_idx;
                const mc_kernel_handle * ksb = resolved_[(size_t) r].sb_bucket[(size_t) bucket_idx][(size_t) ti];
                const dsv41_layer_spec   spec = dsv41_describe_layer(l);
                const int                r_idx = std::clamp(spec.ratio, 0, 2);
                const int                rk_m  = (r_idx == 2) ? 1 : 0;
                const auto &             mr    = b.meta_r[(size_t) r_idx];
                void * p_valid = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.valid_mask) : b.valid_mask.ptr;
                void * p_pos   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.positions) : mr.positions.ptr;
                void * p_swab  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.swa_base) : mr.swa_base.ptr;
                void * p_swaw  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.swa_write_dest) : mr.swa_write_dest.ptr;
                void * p_cos   = use_ms ? slab_ptr_off(b.meta_slab.ptr, (r_idx == 0) ? ml.cos0 : ml.cos12) : mr.cos.ptr;
                void * p_sin   = use_ms ? slab_ptr_off(b.meta_slab.ptr, (r_idx == 0) ? ml.sin0 : ml.sin12) : mr.sin.ptr;
                void * p_mainb = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.main_base[rk_m]) : mr.main_base.ptr;
                void * p_vlen  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.valid_lengths[rk_m]) : mr.valid_lengths.ptr;
                void * p_bcnt  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.block_counts[rk_m]) : mr.block_counts.ptr;
                void * p_paira = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.pair_a_idx[rk_m]) : mr.pair_a_idx.ptr;
                void * p_pairb = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.pair_b_idx[rk_m]) : mr.pair_b_idx.ptr;
                void * p_mainw = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.main_write_dest[rk_m]) : mr.main_write_dest.ptr;
                void * p_ccos  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.ccos[rk_m]) : mr.ccos.ptr;
                void * p_csin  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.csin[rk_m]) : mr.csin.ptr;
                void * l_in_pre  = (l == 0 && use_l0i) ? b.init_pre.ptr    : b.mhc_pre_a.ptr;
                void * l_in_br   = (l == 0 && use_l0i) ? b.init_branch.ptr : b.ar_recv.ptr;
                void * l_in_post = (l == 0 && use_l0i) ? b.init_post.ptr   : b.mhc_post_a.ptr;
                void * l_in_comb = (l == 0 && use_l0i) ? b.init_comb.ptr   : b.mhc_comb_a.ptr;

                std::map<std::string, mc_io_tensor> in_s = {
                    { "residual",       { b.residual.ptr, res_bytes } },
                    { "incoming_pre",   { l_in_pre, pre_bytes } },
                    { "prev_branch",    { l_in_br, full_bytes } },
                    { "prev_post",      { l_in_post, pre_bytes } },
                    { "prev_comb",      { l_in_comb, comb_bytes } },
                    { "mid_residual",   { b.residual_alt.ptr, res_bytes } },
                    { "mid_pre",        { b.mhc_pre_b.ptr, pre_bytes } },
                    { "mid_post",       { b.mhc_post_b.ptr, pre_bytes } },
                    { "mid_comb",       { b.mhc_comb_b.ptr, comb_bytes } },
                    { "partial_attn",   { b.attn_full.ptr, full_bytes } },
                    { "positions",      { p_pos, i32_bytes } },
                    { "cos",            { p_cos, rot_bytes } },
                    { "sin",            { p_sin, rot_bytes } },
                    { "swa_base",       { p_swab, i32_bytes } },
                    { "swa_write_dest", { p_swaw, i32_bytes } },
                    { "main_base",      { p_mainb, i32_bytes } },
                    { "pair_a_idx",     { p_paira, i32_bytes } },
                    { "pair_b_idx",     { p_pairb, i32_bytes } },
                    { "main_write_dest",{ p_mainw, i32_bytes } },
                    { "ccos",           { p_ccos, rot_bytes } },
                    { "csin",           { p_csin, rot_bytes } },
                    { "valid",          { p_valid, (size_t) rows } },
                };
                attach_sb_kv_inputs(ka_p, g, l, in_s);
                if (ka_p.layers[l].main.ptr) {
                    in_s["main"]          = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                    in_s["main_scale"]    = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                    in_s["valid_lengths"] = { p_vlen, i32_bytes };
                    in_s["selected"]      = { b.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                    in_s["blocks"]        = { b.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
                    in_s["block_counts"]  = { p_bcnt, i32_bytes };
                }
                if (ka_p.layers[l].index.ptr) {
                    in_s["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                    in_s["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
                }
                const int fi = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));
                if (is_cf && fi >= 0 && ka_p.layers[l].carry_pool.ptr && b.verify_carry[(size_t) fi].ptr) {
                    const mc_buffer & cp_b = ka_p.layers[l].sb_carry_scratch.ptr
                        ? ka_p.layers[l].sb_carry_scratch : ka_p.layers[l].carry_pool;
                    in_s["carry_pool"]   = { cp_b.ptr, cp_b.bytes };
                    in_s["verify_carry"] = { b.verify_carry[(size_t) fi].ptr, (size_t) rows * DSV41_CARRY_ROW_BYTES };
                }
                for (const auto & [bk, wb] : rw->sb_banks[(size_t) g]) {
                    if (wb.ptr) in_s[bk] = { wb.ptr, wb.bytes };
                }
                for (const auto & [wn, wb] : rw->attn[(size_t) l]) {
                    if (wb.ptr && dsv41_is_src_only_attn_w(wn)) in_s[wn] = { wb.ptr, wb.bytes };
                }
                std::map<std::string, mc_io_tensor> out_s = {
                    { "partial_moe",  { b.ar_recv.ptr, full_bytes } },
                    { "next_pre",     { b.mhc_pre_a.ptr, pre_bytes } },
                    { "post",         { b.mhc_post_a.ptr, pre_bytes } },
                    { "comb",         { b.mhc_comb_a.ptr, comb_bytes } },
                    { "residual_out", { b.residual.ptr, res_bytes } },
                };
                if (gd.tmpl_idx == 6 && b.dspark_taps.ptr && 3u * res_bytes <= b.dspark_taps.bytes) {
                    uint8_t * tb = static_cast<uint8_t *>(b.dspark_taps.ptr);
                    out_s["tap0"] = { tb,                 res_bytes };
                    out_s["tap1"] = { tb + res_bytes,     res_bytes };
                    out_s["tap2"] = { tb + 2 * res_bytes, res_bytes };
                }
                if (!dsv41_bind_named_io(*ksb, in_s, out_s, plan.layers[(size_t) g].fused_layer, 0)) {
                    std::fprintf(stderr, "[dsv41] ERROR: Super-Block bind failed rank=%d group=%d role='%s' T=%d\n",
                                 r, g, ksb->role.c_str(), rows);
                    std::fflush(stderr);
                    return false;
                }
            }
            if (r == 0) {
                std::fprintf(stderr, "[dsv41] Super-Graph Backbone ACTIVE (T=%d, carry=%d: 40L -> 12 Super-Blocks)\n",
                             rows, use_carry_pool ? 1 : 0);
                std::fflush(stderr);
            }
        } else

        for (int l = 0; l < DSV41_LAYERS; ++l) {
            auto &                   slot  = plan.layers[l];
            const dsv41_layer_spec   lspec = dsv41_describe_layer(l);
            const bool               is_cf = use_carry_pool && (lspec.mode == dsv41_layer_mode::FULL);
            const int                r_idx = std::clamp(lspec.ratio, 0, 2);
            const int                rk_m  = (r_idx == 2) ? 1 : 0;
            const auto &             mr    = b.meta_r[(size_t) r_idx];
            void * p_valid  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.valid_mask) : b.valid_mask.ptr;
            void * p_pos    = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.positions) : mr.positions.ptr;
            void * p_swab   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.swa_base) : mr.swa_base.ptr;
            void * p_swaw   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.swa_write_dest) : mr.swa_write_dest.ptr;
            void * p_cos    = use_ms ? slab_ptr_off(b.meta_slab.ptr, (r_idx == 0) ? ml.cos0 : ml.cos12) : mr.cos.ptr;
            void * p_sin    = use_ms ? slab_ptr_off(b.meta_slab.ptr, (r_idx == 0) ? ml.sin0 : ml.sin12) : mr.sin.ptr;
            void * p_mainb  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.main_base[rk_m]) : mr.main_base.ptr;
            void * p_vlen   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.valid_lengths[rk_m]) : mr.valid_lengths.ptr;
            void * p_bcnt   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.block_counts[rk_m]) : mr.block_counts.ptr;
            void * p_paira  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.pair_a_idx[rk_m]) : mr.pair_a_idx.ptr;
            void * p_pairb  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.pair_b_idx[rk_m]) : mr.pair_b_idx.ptr;
            void * p_mainw  = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.main_write_dest[rk_m]) : mr.main_write_dest.ptr;
            void * p_ccos   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.ccos[rk_m]) : mr.ccos.ptr;
            void * p_csin   = use_ms ? slab_ptr_off(b.meta_slab.ptr, ml.csin[rk_m]) : mr.csin.ptr;
            void * l_in_pre  = (l == 0 && use_l0i) ? b.init_pre.ptr    : b.mhc_pre_a.ptr;
            void * l_in_br   = (l == 0 && use_l0i) ? b.init_branch.ptr : b.ar_recv.ptr;
            void * l_in_post = (l == 0 && use_l0i) ? b.init_post.ptr   : b.mhc_post_a.ptr;
            void * l_in_comb = (l == 0 && use_l0i) ? b.init_comb.ptr   : b.mhc_comb_a.ptr;
            const mc_kernel_handle * ka    = is_cf ? resolve_bucket_attn_batched_carry(r, rows)
                                                   : resolve_bucket_attn_batched(r, rows, l);
            const mc_kernel_handle * km    = resolve_bucket_moe(r, rows);
            if (!ka || !km) return false;

            std::map<std::string, mc_io_tensor> in_a = {
                { "residual",       { b.residual.ptr, res_bytes } },
                { "incoming_pre",   { l_in_pre, pre_bytes } },
                { "prev_branch",    { l_in_br, full_bytes } },
                { "prev_post",      { l_in_post, pre_bytes } },
                { "prev_comb",      { l_in_comb, comb_bytes } },
                { "positions",      { p_pos, i32_bytes } },
                { "cos",            { p_cos, rot_bytes } },
                { "sin",            { p_sin, rot_bytes } },
                { "swa_base",       { p_swab, i32_bytes } },
                { "swa_write_dest", { p_swaw, i32_bytes } },
                { "swa",            { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                { "swa_scale",      { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
                { "main_base",      { p_mainb, i32_bytes } },
                { "pair_a_idx",     { p_paira, i32_bytes } },
                { "pair_b_idx",     { p_pairb, i32_bytes } },
                { "main_write_dest",{ p_mainw, i32_bytes } },
                { "ccos",           { p_ccos, rot_bytes } },
                { "csin",           { p_csin, rot_bytes } },
            };
            const bool is_tp4_b = bucket_attn_tp4_[(size_t) bucket_idx] && shard_world() > 1;
            const size_t q_cols_b = is_tp4_b ? 8192u : 32768u;
            if (b.tmp_q.ptr) {
                in_a["tmp_q"] = { b.tmp_q.ptr, (size_t) rows * q_cols_b * sizeof(uint16_t) };
            }
            if (ka_p.layers[l].main.ptr) {
                in_a["main"]            = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                in_a["main_scale"]      = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                in_a["valid_lengths"]   = { p_vlen, i32_bytes };
                in_a["selected"]        = { b.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                in_a["blocks"]          = { b.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
                in_a["block_counts"]    = { p_bcnt, i32_bytes };
            }
            if (ka_p.layers[l].index.ptr) {
                in_a["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                in_a["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
            }
            const int fi = (l == 2) ? 0 : (l == 8 ? 1 : (l == 14 ? 2 : -1));
            if (is_cf && fi >= 0 && ka_p.layers[l].carry_pool.ptr && b.verify_carry[(size_t) fi].ptr) {
                const mc_buffer & cp_b = ka_p.layers[l].sb_carry_scratch.ptr
                    ? ka_p.layers[l].sb_carry_scratch : ka_p.layers[l].carry_pool;
                in_a["carry_pool"]   = { cp_b.ptr, cp_b.bytes };
                in_a["verify_carry"] = { b.verify_carry[(size_t) fi].ptr, (size_t) rows * DSV41_CARRY_ROW_BYTES };
            }
            if (rw) {
                for (const auto & [wn, wb] : rw->attn[l]) {
                    if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                }
                if (is_tp4_b) {
                    for (const auto & [wn, wb] : rw->attn_tp4[l]) {
                        if (wb.ptr) in_a[wn] = { wb.ptr, wb.bytes };
                    }
                }
            }
            const bool direct_tap = enable_dspark && l >= 37 && l <= 39 &&
                                    b.dspark_taps.ptr != nullptr && 3u * res_bytes <= b.dspark_taps.bytes;
            void *     attn_res_p = direct_tap
                ? static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes
                : b.residual_alt.ptr;
            std::map<std::string, mc_io_tensor> out_a = {
                { "residual_out", { attn_res_p, res_bytes } },
                { "next_pre",     { b.mhc_pre_b.ptr, pre_bytes } },
                { "partial",      { b.attn_full.ptr, full_bytes } },
                { "post",         { b.mhc_post_b.ptr, pre_bytes } },
                { "comb",         { b.mhc_comb_b.ptr, comb_bytes } },
                { "swa",          { ka_p.layers[l].swa.ptr, ka_p.layers[l].swa.bytes } },
                { "swa_scale",    { ka_p.layers[l].swa_scale.ptr, ka_p.layers[l].swa_scale.bytes } },
            };
            if (ka_p.layers[l].main.ptr) {
                out_a["main"]       = { ka_p.layers[l].main.ptr, ka_p.layers[l].main.bytes };
                out_a["main_scale"] = { ka_p.layers[l].main_scale.ptr, ka_p.layers[l].main_scale.bytes };
                out_a["selected"]   = { b.selected.ptr, (size_t) rows * 512u * sizeof(int32_t) };
                out_a["blocks"]     = { b.blocks.ptr, (size_t) rows * 2048u * sizeof(int32_t) };
            }
            if (ka_p.layers[l].index.ptr) {
                out_a["index"]       = { ka_p.layers[l].index.ptr, ka_p.layers[l].index.bytes };
                out_a["index_scale"] = { ka_p.layers[l].index_scale.ptr, ka_p.layers[l].index_scale.bytes };
            }
            if (is_cf && fi >= 0 && b.verify_carry[(size_t) fi].ptr) {
                out_a["verify_carry"] = { b.verify_carry[(size_t) fi].ptr, (size_t) rows * DSV41_CARRY_ROW_BYTES };
            }
            if (b.tmp_q.ptr) {
                out_a["tmp_q"] = { b.tmp_q.ptr, (size_t) rows * q_cols_b * sizeof(uint16_t) };
            }
            if (!dsv41_bind_named_io(*ka, in_a, out_a, slot.attn, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    std::fprintf(stderr, "[dsv41] ERROR: build_batched_exec_plan attn bind failed rank=%d layer=%d T=%d\n",
                                 r, l, rows);
                    std::fflush(stderr);
                    return false;
                }
                slot.attn.handle  = ka;
                slot.attn.group   = 0;
                slot.attn.inputs  = { { b.residual.ptr, res_bytes } };
                slot.attn.outputs = { { b.attn_full.ptr, full_bytes } };
            }

            std::map<std::string, mc_io_tensor> in_m = {
                { "residual",     { attn_res_p, res_bytes } },
                { "incoming_pre", { b.mhc_pre_b.ptr, pre_bytes } },
                { "prev_branch",  { b.attn_full.ptr, full_bytes } },
                { "prev_post",    { b.mhc_post_b.ptr, pre_bytes } },
                { "prev_comb",    { b.mhc_comb_b.ptr, comb_bytes } },
                { "valid",        { p_valid, (size_t) rows } },
                { "tmp_x",        { b.tmp_x.ptr, full_bytes } },
            };
            if (rw) {
                for (const auto & [wn, wb] : rw->moe[l]) {
                    if (wb.ptr) in_m[wn] = { wb.ptr, wb.bytes };
                }
            }
            const std::map<std::string, mc_io_tensor> out_m = {
                { "residual_out", { b.residual.ptr, res_bytes } },
                { "next_pre",     { b.mhc_pre_a.ptr, pre_bytes } },
                { "partial",      { b.ar_recv.ptr, full_bytes } },
                { "post",         { b.mhc_post_a.ptr, pre_bytes } },
                { "comb",         { b.mhc_comb_a.ptr, comb_bytes } },
                { "tmp_x",        { b.tmp_x.ptr, full_bytes } },
            };
            if (!dsv41_bind_named_io(*km, in_m, out_m, slot.moe, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) {
                    std::fprintf(stderr, "[dsv41] ERROR: build_batched_exec_plan moe bind failed rank=%d layer=%d T=%d\n",
                                 r, l, rows);
                    std::fflush(stderr);
                    return false;
                }
                slot.moe.handle  = km;
                slot.moe.group   = 0;
                slot.moe.inputs  = { { b.attn_full.ptr, full_bytes }, { b.residual_alt.ptr, res_bytes } };
                slot.moe.outputs = { { b.ar_recv.ptr, full_bytes } };
            }
            if (bucket_attn_tp4_[(size_t) bucket_idx] && shard_world() > 1) {
                slot.attn_ar_send  = b.attn_full.ptr;
                slot.attn_ar_recv  = b.attn_full.ptr;
                slot.attn_ar_count = full_elems;
            }
            slot.ar_send  = b.ar_recv.ptr;
            slot.ar_recv  = b.ar_recv.ptr;
            slot.ar_count = full_elems;
            if (rt_.shmem_active() && shard_world() > 1) {
                const bool attn_fused = ka->neulink_fused;
                const bool moe_fused  = km->neulink_fused;
                const bool attn_needs = !attn_fused && (slot.attn_ar_count > 0);
                const bool moe_needs  = !moe_fused;
                if ((attn_fused || attn_needs) && (moe_fused || moe_needs)) {
                    const mc_kernel_handle * k_even = attn_needs ? resolve_neulink_add(r, rows, false) : nullptr;
                    const mc_kernel_handle * k_odd  = moe_needs  ? resolve_neulink_add(r, rows, true)  : nullptr;
                    if ((!attn_needs || k_even) && (!moe_needs || k_odd)) {
                        if (k_even && !bind_neulink_add_call(r, k_even, b.attn_full.ptr, full_bytes, slot.neulink_attn_ar)) {
                            std::fprintf(stderr, "[dsv41] ERROR: bind neulink_add_even failed rank=%d T=%d\n", r, rows);
                            return false;
                        }
                        if (k_odd && !bind_neulink_add_call(r, k_odd, b.ar_recv.ptr, full_bytes, slot.neulink_moe_ar)) {
                            std::fprintf(stderr, "[dsv41] ERROR: bind neulink_add_odd failed rank=%d T=%d\n", r, rows);
                            return false;
                        }
                    } else if (attn_fused != moe_fused) {
                        std::fprintf(stderr, "[dsv41] ERROR: mismatched fused parity (attn_fused=%d moe_fused=%d) without standalone neulink_add T=%d\n",
                                     attn_fused ? 1 : 0, moe_fused ? 1 : 0, rows);
                        return false;
                    }
                }
            }
            if (!direct_tap && enable_dspark && l >= 37 && l <= 39) {
                slot.tap_src   = b.residual_alt.ptr;
                slot.tap_dst   = static_cast<uint8_t *>(b.dspark_taps.ptr) + (size_t) (l - 37) * res_bytes;
                slot.tap_bytes = res_bytes;
            }
        }

        const mc_kernel_handle * lm = resolve_bucket_lm_head(r, rows);
        if (!lm) lm = resolved_[r].lm_head_fused;
        if (lm) {
            std::map<std::string, mc_io_tensor> in_lm = {
                { "residual",     { b.residual.ptr, res_bytes } },
                { "incoming_pre", { b.mhc_pre_a.ptr, pre_bytes } },
                { "prev_branch",  { b.ar_recv.ptr, full_bytes } },
                { "prev_post",    { b.mhc_post_a.ptr, pre_bytes } },
                { "prev_comb",    { b.mhc_comb_a.ptr, comb_bytes } },
            };
            if (rw) {
                for (const auto & [wn, wb] : rw->lm_head) {
                    if (wb.ptr) in_lm[wn] = { wb.ptr, wb.bytes };
                }
            }
            std::map<std::string, mc_io_tensor> out_lm = {
                { "local_argmax",  { b.lm_argmax.ptr, (size_t) rows * 4u * sizeof(int32_t) } },
                { "local_max_val", { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) } },
            };
            if (b.lm_topk_val.ptr && b.lm_topk_idx.ptr) {
                out_lm["local_topk_val"] = { b.lm_topk_val.ptr, (size_t) rows * (size_t) DSV41_LM_TOPK_PER_RANK * sizeof(uint16_t) };
                out_lm["local_topk_idx"] = { b.lm_topk_idx.ptr, (size_t) rows * (size_t) DSV41_LM_TOPK_PER_RANK * sizeof(int32_t) };
            }
            dsv41_kernel_call tc_lm;
            if (!dsv41_bind_named_io(*lm, in_lm, out_lm, tc_lm, 0)) {
                if (rt_.kind() == mc_backend_kind::AXCL) return false;
                tc_lm.handle  = lm;
                tc_lm.group   = 0;
                tc_lm.inputs  = { { b.residual.ptr, res_bytes } };
                tc_lm.outputs = {
                    { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) },
                    { b.lm_argmax.ptr,  (size_t) rows * 4u * sizeof(int32_t) },
                };
            }
            plan.tails.push_back(std::move(tc_lm));
        }
        if (enable_dspark) {
            const mc_kernel_handle * mp = resolve_bucket_dspark_main_proj(r, rows);
            if (mp) {
                bool mp_has_kv = false, mp_has_rope = false;
                for (const auto & on : mp->output_names) {
                    if (on == "out_mtp_kv") { mp_has_kv = true; break; }
                }
                for (const auto & in_n : mp->input_names) {
                    if (in_n == "cos0") { mp_has_rope = true; break; }
                }
                if (!mp_has_kv || (rw && rw->mtp_super_banks.count("wkv_b"))) {
                    uint8_t * taps_base = static_cast<uint8_t *>(b.dspark_taps.ptr);
                    std::map<std::string, mc_io_tensor> in_mp = {
                        { "tap0", { taps_base,                 res_bytes } },
                        { "tap1", { taps_base + res_bytes,     res_bytes } },
                        { "tap2", { taps_base + 2 * res_bytes, res_bytes } },
                    };
                    if (mp_has_rope && b.meta_slab.ptr) {
                        const auto ml_mp = dsv41_meta_slab_layout::make(rows);
                        const size_t rot_b = (size_t) rows * 32u * sizeof(float);
                        in_mp["cos0"] = { slab_ptr_off(b.meta_slab.ptr, ml_mp.cos0), rot_b };
                        in_mp["sin0"] = { slab_ptr_off(b.meta_slab.ptr, ml_mp.sin0), rot_b };
                    }
                    if (rw) {
                        for (const auto & [wn, wb] : rw->dspark_proj) {
                            if (wb.ptr) in_mp[wn] = { wb.ptr, wb.bytes };
                        }
                        if (mp_has_kv) {
                            for (const char * bk : { "wkv_b", "skv_b", "nkv_b" }) {
                                if (auto it = rw->mtp_super_banks.find(bk); it != rw->mtp_super_banks.end() && it->second.ptr) {
                                    in_mp[bk] = { it->second.ptr, it->second.bytes };
                                }
                            }
                        }
                    }
                    std::map<std::string, mc_io_tensor> out_mp;
                    if (mp_has_kv) {
                        out_mp["out_mtp_kv"] = { b.dspark_mtp_kv.ptr, (size_t) DSV41_DSPARK_MTP_STAGES * (size_t) rows * 512u * sizeof(uint16_t) };
                    } else {
                        out_mp["out_main_x"] = { b.dspark_seed.ptr, full_bytes };
                    }
                    dsv41_kernel_call tc_mp;
                    if (!dsv41_bind_named_io(*mp, in_mp, out_mp, tc_mp, 0)) {
                        if (rt_.kind() == mc_backend_kind::AXCL) return false;
                        tc_mp.handle  = mp;
                        tc_mp.group   = 0;
                        tc_mp.inputs  = {
                            { taps_base,                 res_bytes },
                            { taps_base + res_bytes,     res_bytes },
                            { taps_base + 2 * res_bytes, res_bytes },
                        };
                        tc_mp.outputs = { mp_has_kv
                            ? mc_io_tensor{ b.dspark_mtp_kv.ptr, (size_t) DSV41_DSPARK_MTP_STAGES * (size_t) rows * 512u * sizeof(uint16_t) }
                            : mc_io_tensor{ b.dspark_seed.ptr, full_bytes } };
                    }
                    plan.tails.push_back(std::move(tc_mp));
                }
            }
        }
        plan.ready = true;
    }
    return true;
}

bool dsv41_rank_engine::prepare_batched_step_state(const std::vector<dsv41_batched_seq_item> & items,
                                                   int                                         bucket_rows,
                                                   int                                         context_len,
                                                   multichip_scheduler *                       sched,
                                                   bool                                        use_carry_pool) {
    if (!ready_ || bucket_rows <= 0) return false;
    ensure_buffers_for_bank(DSV41_SHARED_BANK, std::max(bucket_rows, max_loaded_bucket_rows(0)));

    const int kv_max_b = (!kv_all_.empty() && kv_all_[0].max_bucket > 0) ? kv_all_[0].max_bucket : 32;
    const dsv41_batched_attn_meta meta =
        dsv41_build_batched_attn_meta(items, bucket_rows, context_len, kv_max_b, use_carry_pool,
                                      kv_all_[0].total_slots, compiled_sb_carry_slots(0));

    int max_p = context_len + bucket_rows + 64;
    for (int32_t p : meta.positions) {
        if (p + 16 > max_p) max_p = p + 16;
    }
    ensure_rope_tables(max_p);

    const auto ml = dsv41_meta_slab_layout::make(bucket_rows);
    auto &     b0 = bufs_[DSV41_SHARED_BANK][0];
    std::vector<uint8_t> fallback_slab;
    uint8_t * slab_host = nullptr;
    bool      use_async_slab = false;
    if (b0.pinned_meta && b0.pinned_meta_bytes >= ml.total_bytes) {
        slab_host      = static_cast<uint8_t *>(b0.pinned_meta);
        use_async_slab = false;  // Fence single-slab DMA H2D before NPU Layer 0 reads metadata
    } else {
        fallback_slab.resize(ml.total_bytes, 0);
        slab_host      = fallback_slab.data();
        use_async_slab = false;
    }

    std::memcpy(slab_host + ml.valid_mask,     meta.valid_mask.data(),     meta.valid_mask.size());
    std::memcpy(slab_host + ml.positions,      meta.positions.data(),      meta.positions.size() * sizeof(int32_t));
    std::memcpy(slab_host + ml.swa_base,       meta.swa_base.data(),       meta.swa_base.size() * sizeof(int32_t));
    std::memcpy(slab_host + ml.swa_write_dest, meta.swa_write_dest.data(), meta.swa_write_dest.size() * sizeof(int32_t));

    float * cos0_p  = reinterpret_cast<float *>(slab_host + ml.cos0);
    float * sin0_p  = reinterpret_cast<float *>(slab_host + ml.sin0);
    float * cos12_p = reinterpret_cast<float *>(slab_host + ml.cos12);
    float * sin12_p = reinterpret_cast<float *>(slab_host + ml.sin12);
    for (int t = 0; t < bucket_rows; ++t) {
        const int p = std::clamp(meta.positions[(size_t) t], 0, rope_max_pos_ - 1);
        std::memcpy(cos0_p  + (size_t) t * 32u, rope_cos_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
        std::memcpy(sin0_p  + (size_t) t * 32u, rope_sin_tbl_[0].data() + (size_t) p * 32u, 32u * sizeof(float));
        std::memcpy(cos12_p + (size_t) t * 32u, rope_cos_tbl_[1].data() + (size_t) p * 32u, 32u * sizeof(float));
        std::memcpy(sin12_p + (size_t) t * 32u, rope_sin_tbl_[1].data() + (size_t) p * 32u, 32u * sizeof(float));
    }
    for (int ratio = 1; ratio <= 2; ++ratio) {
        const int    k  = ratio - 1;
        const auto & rm = meta.ratio_meta[(size_t) ratio];
        std::memcpy(slab_host + ml.main_base[k],       rm.main_base.data(),       rm.main_base.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.valid_lengths[k],   rm.valid_lengths.data(),   rm.valid_lengths.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.block_counts[k],    rm.block_counts.data(),    rm.block_counts.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.pair_a_idx[k],      rm.pair_a_idx.data(),      rm.pair_a_idx.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.pair_b_idx[k],      rm.pair_b_idx.data(),      rm.pair_b_idx.size() * sizeof(int32_t));
        std::memcpy(slab_host + ml.main_write_dest[k], rm.main_write_dest.data(), rm.main_write_dest.size() * sizeof(int32_t));
        float * ccos_p = reinterpret_cast<float *>(slab_host + ml.ccos[k]);
        float * csin_p = reinterpret_cast<float *>(slab_host + ml.csin[k]);
        for (int m = 0; m < rm.n_pairs; ++m) {
            const int cp = std::clamp(rm.pair_rope_pos[(size_t) m], 0, rope_max_pos_ - 1);
            std::memcpy(ccos_p + (size_t) m * 32u, rope_cos_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
            std::memcpy(csin_p + (size_t) m * 32u, rope_sin_tbl_[(size_t) ratio].data() + (size_t) cp * 32u, 32u * sizeof(float));
        }
    }

    std::atomic<bool> ok{ true };
    auto upload_rank = [&](int r) {
        rt_.bind_thread(r);
        auto & b = bufs_[DSV41_SHARED_BANK][(size_t) r];
        if (!rt_.memcpy_h2d(r, b.meta_slab.ptr, slab_host, ml.total_bytes, use_async_slab)) {
            ok.store(false, std::memory_order_relaxed);
            return;
        }
    };
    if (sched && cfg_.world > 1) {
        sched->run_ranks(upload_rank);
    } else {
        for (int r = 0; r < cfg_.world; ++r) upload_rank(r);
    }
    return ok.load(std::memory_order_acquire);
}

void dsv41_rank_engine::reset_slot_carry(int slot_id) {
    // Pass pos_from=-1 so MP workers reset ONLY carry state without wiping mtp_win_kv_host_.
    if (mp_active()) { mp_->reset_slot(slot_id, -1, true); return; }
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    slot_carry_state_[(size_t) sl] = {};
}

bool dsv41_rank_engine::slot_carry_valid(int slot_id) const {
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    return slot_carry_state_[(size_t) sl].valid;
}

namespace {

struct dsv41_kv_span {
    void * ptr        = nullptr;
    void * mirror_ptr = nullptr;
    size_t nbytes     = 0;
};

static constexpr int kDsv41KvSrcLayers[4] = { 2, 8, 14, 20 };

void dsv41_collect_slot_kv_spans(const dsv41_persistent_kv_pool & ka,
                                 const dsv41_persistent_kv_pool * kp_opt,
                                 int                              slot_id,
                                 int                              swa_rows,
                                 const int                        src_rows[4],
                                 std::vector<dsv41_kv_span> &     out) {
    out.clear();
    out.reserve(40 * 2 + 4 * 4 + 3);
    const int    sl       = std::clamp(slot_id, 0, std::max(0, ka.total_slots - 1));
    const size_t swa_r    = (size_t) std::clamp(swa_rows, 0, DSV41_SWA_RING_SLOTS);
    const size_t swa_off  = (size_t) sl * (size_t) DSV41_SWA_RING_SLOTS * 512u;
    const size_t swas_off = (size_t) sl * (size_t) DSV41_SWA_RING_SLOTS * 16u;

    for (int l = 0; l < DSV41_LAYERS; ++l) {
        const auto & e = ka.layers[l];
        out.push_back({ e.swa.ptr ? static_cast<uint8_t *>(e.swa.ptr) + swa_off : nullptr,
                        nullptr, swa_r * 512u });
        uint8_t * packed_swas = nullptr;
        uint8_t * shadow_swas = e.swa_scale.ptr ? static_cast<uint8_t *>(e.swa_scale.ptr) + swas_off : nullptr;
        int idx_in = 0;
        const int g = dsv41_find_sb_group(l, idx_in);
        if (g >= 0 && ka.sb_swa_scale[(size_t) g].ptr && e.swa_scale.bytes > 0) {
            packed_swas = static_cast<uint8_t *>(ka.sb_swa_scale[(size_t) g].ptr) +
                          (size_t) idx_in * e.swa_scale.bytes + swas_off;
        }
        if (packed_swas) {
            out.push_back({ packed_swas, (shadow_swas && shadow_swas != packed_swas) ? shadow_swas : nullptr,
                            swa_r * 16u });
        } else {
            out.push_back({ shadow_swas, nullptr, swa_r * 16u });
        }
    }

    for (int si = 0; si < 4; ++si) {
        const int              l    = kDsv41KvSrcLayers[si];
        const dsv41_layer_spec spec = dsv41_describe_layer(l);
        const auto &           e    = ka.layers[l];
        const size_t           cap  = (size_t) dsv41_kv_pool_capacity(ka.context_len, ka.max_bucket, spec.ratio);
        const size_t           nr   = (size_t) std::clamp(src_rows[si], 0, (int) cap);
        if (nr == 0) continue;
        out.push_back({ e.main.ptr ? static_cast<uint8_t *>(e.main.ptr) + (size_t) sl * cap * 256u : nullptr,
                        nullptr, nr * 256u });
        out.push_back({ e.main_scale.ptr ? static_cast<uint8_t *>(e.main_scale.ptr) + (size_t) sl * cap * 32u : nullptr,
                        nullptr, nr * 32u });
        out.push_back({ e.index.ptr ? static_cast<uint8_t *>(e.index.ptr) + (size_t) sl * cap * 64u : nullptr,
                        nullptr, nr * 64u });
        out.push_back({ e.index_scale.ptr ? static_cast<uint8_t *>(e.index_scale.ptr) + (size_t) sl * cap * 4u : nullptr,
                        nullptr, nr * 4u });
    }

    for (int fi = 0; fi < 3; ++fi) {
        const int    l      = DSV41_FULL_LAYERS[fi];
        const auto & e      = ka.layers[l];
        uint8_t *    cp     = e.carry_pool.ptr
            ? static_cast<uint8_t *>(e.carry_pool.ptr) + (size_t) sl * DSV41_CARRY_ROW_BYTES
            : nullptr;
        uint8_t *    mirror = (kp_opt && kp_opt->layers[l].carry.ptr)
            ? static_cast<uint8_t *>(kp_opt->layers[l].carry.ptr)
            : nullptr;
        out.push_back({ cp ? cp : mirror, (cp && mirror && mirror != cp) ? mirror : nullptr,
                        (size_t) DSV41_CARRY_ROW_BYTES });
    }
}

}  // namespace

int dsv41_rank_engine::kv_context_len() const {
    if (mp_active()) return mp_->caps().kv_context_len;
    return (!kv_all_.empty() && kv_all_[0].allocated) ? kv_all_[0].context_len : 0;
}

int dsv41_rank_engine::kv_max_bucket() const {
    if (mp_active()) return mp_->caps().kv_max_bucket;
    return (!kv_all_.empty() && kv_all_[0].allocated) ? kv_all_[0].max_bucket : 32;
}

size_t dsv41_rank_engine::slot_kv_payload_bytes(int swa_rows, const int src_rows[4]) {
    size_t total = (size_t) DSV41_LAYERS * (size_t) std::max(0, swa_rows) * (512u + 16u);
    for (int si = 0; si < 4; ++si) {
        total += (size_t) std::max(0, src_rows[si]) * (256u + 32u + 64u + 4u);
    }
    total += 3u * (size_t) DSV41_CARRY_ROW_BYTES;
    return total;
}

bool dsv41_rank_engine::dump_slot_kv_chunk(int slot_id, int swa_rows, const int src_rows[4],
                                           size_t byte_off, void * dst, size_t nbytes,
                                           bool * out_carry_valid, int * out_carry_committed) {
    if (mp_active()) {
        return mp_->dump_slot_kv_chunk(slot_id, swa_rows, src_rows, byte_off, dst, nbytes,
                                       out_carry_valid, out_carry_committed);
    }
    if (!ready_ || kv_all_.empty() || !kv_all_[0].allocated || (!dst && nbytes > 0)) return false;
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);
    if (out_carry_valid) *out_carry_valid = slot_carry_state_[(size_t) sl].valid;
    if (out_carry_committed) *out_carry_committed = slot_carry_state_[(size_t) sl].committed_pos;
    if (nbytes == 0) return true;

    const dsv41_persistent_kv_pool * kp0 = (!kv_pools_.empty() && sl < (int) kv_pools_[0].size())
        ? &kv_pools_[0][(size_t) sl] : nullptr;
    std::vector<dsv41_kv_span> spans;
    dsv41_collect_slot_kv_spans(kv_all_[0], kp0, sl, swa_rows, src_rows, spans);

    rt_.bind_thread(0);
    rt_.sync(0);
    uint8_t *    out_p   = static_cast<uint8_t *>(dst);
    const size_t req_end = byte_off + nbytes;
    size_t       cur_off = 0;
    std::vector<uint8_t> bounce;
    for (const auto & sp : spans) {
        const size_t sp_end = cur_off + sp.nbytes;
        if (sp_end > byte_off && cur_off < req_end) {
            const size_t lo  = std::max(cur_off, byte_off);
            const size_t hi  = std::min(sp_end, req_end);
            const size_t len = hi - lo;
            if (sp.ptr) {
                const uint8_t * src_p = static_cast<const uint8_t *>(sp.ptr) + (lo - cur_off);
                if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                    std::memcpy(out_p + (lo - byte_off), src_p, len);
                } else {
                    // Bounce D2H through private heap memory (never DMA directly into MAP_SHARED /dev/shm).
                    if (bounce.size() < len) bounce.resize(len);
                    if (!rt_.memcpy_d2h(0, bounce.data(), src_p, len, false)) return false;
                    std::memcpy(out_p + (lo - byte_off), bounce.data(), len);
                }
            } else {
                std::memset(out_p + (lo - byte_off), 0, len);
            }
        }
        cur_off = sp_end;
        if (cur_off >= req_end) break;
    }
    return true;
}

bool dsv41_rank_engine::load_slot_kv_chunk(int slot_id, int swa_rows, const int src_rows[4],
                                           size_t byte_off, const void * src, size_t nbytes,
                                           bool finalize, bool carry_valid, int carry_committed,
                                           multichip_scheduler * sched) {
    if (mp_active()) {
        return mp_->load_slot_kv_chunk(slot_id, swa_rows, src_rows, byte_off, src, nbytes,
                                       finalize, carry_valid, carry_committed);
    }
    if (!ready_ || kv_all_.empty() || !kv_all_[0].allocated || (!src && nbytes > 0)) return false;
    const int sl = std::clamp(slot_id, 0, DSV41_MAX_SLOTS - 1);

    std::atomic<bool> ok{ true };
    const uint8_t *   in_p    = static_cast<const uint8_t *>(src);
    const size_t      req_end = byte_off + nbytes;

    auto load_rank = [&](int r) {
        rt_.bind_thread(r);
        if (nbytes == 0) return;
        const dsv41_persistent_kv_pool * kpr = (r < (int) kv_pools_.size() && sl < (int) kv_pools_[(size_t) r].size())
            ? &kv_pools_[(size_t) r][(size_t) sl] : nullptr;
        std::vector<dsv41_kv_span> spans;
        dsv41_collect_slot_kv_spans(kv_all_[(size_t) r], kpr, sl, swa_rows, src_rows, spans);

        size_t cur_off = 0;
        for (const auto & sp : spans) {
            const size_t sp_end = cur_off + sp.nbytes;
            if (sp_end > byte_off && cur_off < req_end) {
                const size_t    lo    = std::max(cur_off, byte_off);
                const size_t    hi    = std::min(sp_end, req_end);
                const size_t    len   = hi - lo;
                const uint8_t * src_p = in_p + (lo - byte_off);
                auto write_one = [&](void * base_ptr) -> bool {
                    if (!base_ptr) return true;
                    uint8_t * dst_p = static_cast<uint8_t *>(base_ptr) + (lo - cur_off);
                    if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                        std::memcpy(dst_p, src_p, len);
                        return true;
                    }
                    std::vector<uint8_t> h2d_bounce(src_p, src_p + len);
                    return rt_.memcpy_h2d(r, dst_p, h2d_bounce.data(), len, false);
                };
                if (!write_one(sp.ptr) || !write_one(sp.mirror_ptr)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            cur_off = sp_end;
            if (cur_off >= req_end) break;
        }
    };

    if (sched && cfg_.world > 1) {
        sched->run_ranks(load_rank);
    } else {
        for (int r = 0; r < cfg_.world; ++r) load_rank(r);
    }
    if (!ok.load(std::memory_order_acquire)) return false;

    if (finalize) {
        slot_carry_state_[(size_t) sl] = {};
        slot_carry_state_[(size_t) sl].valid         = carry_valid;
        slot_carry_state_[(size_t) sl].committed_pos = carry_committed;
        reset_dspark_window_kv(sl, 0);
    }
    return true;
}

bool dsv41_rank_engine::copy_slot_kv(int src_slot, int dst_slot, int swa_rows, const int src_rows[4],
                                     multichip_scheduler * sched) {
    const int s_sl = std::clamp(src_slot, 0, DSV41_MAX_SLOTS - 1);
    const int d_sl = std::clamp(dst_slot, 0, DSV41_MAX_SLOTS - 1);
    if (s_sl == d_sl) return true;
    if (mp_active()) {
        return mp_->copy_slot_kv(s_sl, d_sl, swa_rows, src_rows);
    }
    if (!ready_ || kv_all_.empty() || !kv_all_[0].allocated) return false;

    std::atomic<bool> ok{ true };
    auto copy_rank = [&](int r) {
        rt_.bind_thread(r);
        const dsv41_persistent_kv_pool * kps = (r < (int) kv_pools_.size() && s_sl < (int) kv_pools_[(size_t) r].size())
            ? &kv_pools_[(size_t) r][(size_t) s_sl] : nullptr;
        const dsv41_persistent_kv_pool * kpd = (r < (int) kv_pools_.size() && d_sl < (int) kv_pools_[(size_t) r].size())
            ? &kv_pools_[(size_t) r][(size_t) d_sl] : nullptr;
        std::vector<dsv41_kv_span> src_spans, dst_spans;
        dsv41_collect_slot_kv_spans(kv_all_[(size_t) r], kps, s_sl, swa_rows, src_rows, src_spans);
        dsv41_collect_slot_kv_spans(kv_all_[(size_t) r], kpd, d_sl, swa_rows, src_rows, dst_spans);
        if (src_spans.size() != dst_spans.size()) {
            ok.store(false, std::memory_order_relaxed);
            return;
        }
        for (size_t i = 0; i < src_spans.size(); ++i) {
            const auto & ss = src_spans[i];
            const auto & ds = dst_spans[i];
            if (ss.nbytes == 0 || !ss.ptr) continue;
            auto copy_one = [&](void * dst_ptr) -> bool {
                if (!dst_ptr || dst_ptr == ss.ptr) return true;
                if (rt_.kind() == mc_backend_kind::HOST_SIM) {
                    std::memcpy(dst_ptr, ss.ptr, ss.nbytes);
                    return true;
                }
                return rt_.memcpy_d2d(r, dst_ptr, ss.ptr, ss.nbytes, false);
            };
            if (!copy_one(ds.ptr) || !copy_one(ds.mirror_ptr)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
        }
    };

    if (sched && cfg_.world > 1) {
        sched->run_ranks(copy_rank);
    } else {
        for (int r = 0; r < cfg_.world; ++r) copy_rank(r);
    }
    if (!ok.load(std::memory_order_acquire)) return false;

    slot_carry_state_[(size_t) d_sl]               = {};
    slot_carry_state_[(size_t) d_sl].valid         = slot_carry_state_[(size_t) s_sl].valid;
    slot_carry_state_[(size_t) d_sl].committed_pos = slot_carry_state_[(size_t) s_sl].committed_pos;
    reset_dspark_window_kv(d_sl, 0);
    return true;
}


bool dsv41_rank_engine::upload_ced_dec_tail_slice(int bank, int slice_off, int bucket_rows) {
    if (ced_dec_tail_.n_rows <= 0 || slice_off < 0 || slice_off >= ced_dec_tail_.n_rows || bucket_rows <= 0) {
        return false;
    }
    const int    b_idx = std::clamp(bank, 0, DSV41_SHARED_BANK);
    ensure_buffers_for_bank(b_idx, std::max(bucket_rows, max_loaded_bucket_rows(0)));
    const int    n_copy = std::min(bucket_rows, ced_dec_tail_.n_rows - slice_off);
    const size_t h      = (size_t) cfg_.hidden;
    const size_t res_rb = (size_t) DSV41_HC_STREAMS * h * sizeof(uint16_t);
    const size_t br_rb  = h * sizeof(uint16_t);
    const size_t pre_rb = (size_t) DSV41_HC_STREAMS * sizeof(float);
    const size_t cmb_rb = (size_t) DSV41_HC_STREAMS * (size_t) DSV41_HC_STREAMS * sizeof(float);
    const bool a_up = cfg_.async_stream;
    for (int r = 0; r < cfg_.world; ++r) {
        auto & b = bufs_[(size_t) b_idx][(size_t) r];
        if (!rt_.memcpy_h2d(r, b.residual.ptr,   ced_dec_tail_.residual.data() + (size_t) slice_off * DSV41_HC_STREAMS * h, (size_t) n_copy * res_rb, a_up) ||
            !rt_.memcpy_h2d(r, b.ar_recv.ptr,    ced_dec_tail_.ar_recv.data()  + (size_t) slice_off * h,                    (size_t) n_copy * br_rb,  a_up) ||
            !rt_.memcpy_h2d(r, b.mhc_pre_a.ptr,  ced_dec_tail_.pre.data()      + (size_t) slice_off * DSV41_HC_STREAMS,     (size_t) n_copy * pre_rb, a_up) ||
            !rt_.memcpy_h2d(r, b.mhc_post_a.ptr, ced_dec_tail_.post.data()     + (size_t) slice_off * DSV41_HC_STREAMS,     (size_t) n_copy * pre_rb, a_up) ||
            !rt_.memcpy_h2d(r, b.mhc_comb_a.ptr, ced_dec_tail_.comb.data()     + (size_t) slice_off * DSV41_HC_STREAMS * DSV41_HC_STREAMS, (size_t) n_copy * cmb_rb, a_up)) {
            return false;
        }
        if (a_up && !rt_.sync(r)) return false;
    }
    return true;
}

bool dsv41_rank_engine::run_batched_40l_all_ranks(const std::vector<dsv41_batched_seq_item> & items,
                                                  int                                         bucket_idx,
                                                  comm_group &                                comm,
                                                  multichip_scheduler &                       sched,
                                                  bool                                        in_graph_comm,
                                                  bool                                        run_tails,
                                                  bool                                        use_carry_pool,
                                                  bool                                        run_dspark_tail,
                                                  int                                         start_sb_group) {
    const bool ready_ok = use_carry_pool ? batched_attn_carry_ready(bucket_idx) : batched_attn_ready(bucket_idx);
    if (!ready_ok || items.empty()) return false;
    if (!batched_plans_[0][(size_t) bucket_idx].ready ||
        batched_plans_[0][(size_t) bucket_idx].uses_carry_pool != use_carry_pool) {
        if (!build_batched_exec_plan(bucket_idx, /*enable_dspark=*/true, use_carry_pool)) {
            return false;
        }
    }

    // Precompute any transactional odd-start carry commits (0 extra host syncs: queued inline on the step stream!).
    struct carry_commit_op {
        int  item_idx   = 0;
        int  slot_id    = 0;
        int  src_off    = -1;  // >= 0: stage from slot_verify_carry_[sl][src_off]; -1: read canonical carry_pool[sl]
        int  pos        = 0;
        bool to_scratch = false;
    };
    std::vector<carry_commit_op> pre_commits;
    const bool dec_only    = (start_sb_group > 0);
    const bool use_scratch = !kv_all_.empty() && kv_all_[0].layers[DSV41_FULL_LAYERS[0]].sb_carry_scratch.ptr != nullptr;
    const int  sb_cp_slots = compiled_sb_carry_slots(0);
    if (use_carry_pool && !dec_only) {
        for (size_t ii = 0; ii < items.size(); ++ii) {
            const auto & it = items[ii];
            if ((it.start_pos & 1) == 0) continue;
            const int    sl          = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
            const auto & st          = slot_carry_state_[(size_t) sl];
            const int    pos         = it.start_pos - 1;
            const int    off         = pos - st.base_pos;
            const bool   from_staged = !slot_verify_carry_.empty() && st.valid && st.committed_pos != pos &&
                                       off >= 0 && off < st.n_rows;
            const bool   need_sc     = use_scratch && (int) ii < sb_cp_slots;
            if (from_staged || need_sc) {
                pre_commits.push_back({ (int) ii, sl, from_staged ? off : -1, pos, need_sc });
            }
        }
    }

    std::atomic<bool> all_ok{ true };
    sched.run_ranks([&](int rank) {
        rt_.bind_thread(rank);
        comm.reset_step_counters(rank);
        const auto & plan = batched_plans_[(size_t) rank][(size_t) bucket_idx];
        uint16_t *   ar_h = ar_host_ptr(rank);

        // 1. Batched async D2D transactional carry_pool (+ sb_carry_scratch remap when >8 slots) + single fence before L00.
        if (!pre_commits.empty()) {
            for (const auto & cc : pre_commits) {
                for (int fi = 0; fi < 3; ++fi) {
                    const int    l   = DSV41_FULL_LAYERS[fi];
                    const auto & le  = kv_all_[(size_t) rank].layers[l];
                    const uint8_t * src = (cc.src_off >= 0)
                        ? static_cast<const uint8_t *>(slot_verify_carry_[(size_t) rank][(size_t) cc.slot_id][(size_t) fi].ptr) +
                          (size_t) cc.src_off * DSV41_CARRY_ROW_BYTES
                        : static_cast<const uint8_t *>(le.carry_pool.ptr) + (size_t) cc.slot_id * DSV41_CARRY_ROW_BYTES;
                    if (cc.src_off >= 0 && le.carry_pool.ptr) {
                        uint8_t * dst_p = static_cast<uint8_t *>(le.carry_pool.ptr) +
                                          (size_t) cc.slot_id * DSV41_CARRY_ROW_BYTES;
                        if (!rt_.memcpy_d2d(rank, dst_p, src, DSV41_CARRY_ROW_BYTES, cfg_.async_stream)) {
                            all_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                    if (cc.to_scratch && le.sb_carry_scratch.ptr) {
                        uint8_t * dst_s = static_cast<uint8_t *>(le.sb_carry_scratch.ptr) +
                                          (size_t) cc.item_idx * DSV41_CARRY_ROW_BYTES;
                        if (!rt_.memcpy_d2d(rank, dst_s, src, DSV41_CARRY_ROW_BYTES, cfg_.async_stream)) {
                            all_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
            if (cfg_.async_stream && !rt_.sync(rank)) {
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
        }

        int max_active_rows = 0;
        for (const auto & it : items) {
            max_active_rows = std::max(max_active_rows, it.dst_row_off + it.active_rows);
        }
        max_active_rows = std::clamp(max_active_rows, 1, plan.bucket_rows);
        const size_t active_elems = (size_t) max_active_rows * (size_t) cfg_.hidden;

        const bool is_sb_plan = (plan.layers.size() == 12u);
        auto sync_swa_scale_shadow = [&](bool packed_to_shadow) {
            auto & ka_s = kv_all_[(size_t) rank];
            if (!ka_s.allocated || !ka_s.sb_swa_scale[0].ptr) return;
            for (int sl_i = 0; sl_i < DSV41_LAYERS; ++sl_i) {
                int idx_in = 0;
                const int g = dsv41_find_sb_group(sl_i, idx_in);
                if (g < 0 || idx_in == 0) continue;
                auto & e = ka_s.layers[sl_i];
                uint8_t * packed_p = static_cast<uint8_t *>(ka_s.sb_swa_scale[(size_t) g].ptr) + (size_t) idx_in * e.swa_scale.bytes;
                if (e.swa_scale.ptr && e.swa_scale.ptr != packed_p) {
                    if (packed_to_shadow) rt_.memcpy_d2d(rank, e.swa_scale.ptr, packed_p, e.swa_scale.bytes, cfg_.async_stream);
                    else                  rt_.memcpy_d2d(rank, packed_p, e.swa_scale.ptr, e.swa_scale.bytes, cfg_.async_stream);
                }
            }
        };
        if (!is_sb_plan) sync_swa_scale_shadow(/*packed_to_shadow=*/true);

        const size_t l_start = (is_sb_plan && dec_only && start_sb_group < (int) plan.layers.size()) ? (size_t) start_sb_group : 0u;
        for (size_t l = l_start; l < plan.layers.size(); ++l) {
            const auto & slot = plan.layers[l];
            if (slot.fused_layer.handle) {
                if (!rt_.execute_raw(*slot.fused_layer.handle, slot.fused_layer.group,
                                     slot.fused_layer.inputs.data(), slot.fused_layer.inputs.size(),
                                     slot.fused_layer.outputs.data(), slot.fused_layer.outputs.size(),
                                     cfg_.async_stream)) {
                    std::fprintf(stderr, "[dsv41] ERROR: batched layer_fused execute_raw failed rank=%d layer=%zu T=%d carry=%d\n",
                                 rank, l, plan.bucket_rows, use_carry_pool ? 1 : 0);
                    std::fflush(stderr);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                if (run_tails && run_dspark_tail && slot.tap_bytes > 0 && slot.tap_src && slot.tap_dst) {
                    if (cfg_.async_stream) rt_.sync(rank);
                    if (!rt_.memcpy_d2d(rank, slot.tap_dst, slot.tap_src, slot.tap_bytes, false)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
                continue;
            }
            if (!rt_.execute_raw(*slot.attn.handle, slot.attn.group,
                                 slot.attn.inputs.data(), slot.attn.inputs.size(),
                                 slot.attn.outputs.data(), slot.attn.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41] ERROR: batched attn execute_raw failed rank=%d layer=%zu T=%d carry=%d\n",
                             rank, l, plan.bucket_rows, use_carry_pool ? 1 : 0);
                std::fflush(stderr);
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            const bool attn_in_graph = in_graph_comm || (slot.attn.handle && slot.attn.handle->neulink_fused);
            if (!attn_in_graph && (comm.world() > 1 || shard_world() > 1) && slot.attn_ar_count > 0 && slot.attn_ar_send && slot.attn_ar_recv) {
                if (slot.neulink_attn_ar.handle) {
                    if (!rt_.execute_raw(*slot.neulink_attn_ar.handle, slot.neulink_attn_ar.group,
                                         slot.neulink_attn_ar.inputs.data(), slot.neulink_attn_ar.inputs.size(),
                                         slot.neulink_attn_ar.outputs.data(), slot.neulink_attn_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: batched neulink_add_even failed rank=%d layer=%zu T=%d\n",
                                     rank, l, plan.bucket_rows);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    const size_t attn_elems = std::min(slot.attn_ar_count, active_elems);
                    if (rt_.kind() == mc_backend_kind::AXCL &&
                        rt_.ccl_allreduce_bf16(rank, slot.attn_ar_send, slot.attn_ar_recv, attn_elems, /*on_comm_stream=*/false)) {
                    } else {
                        const size_t nbytes = attn_elems * sizeof(uint16_t);
                        rt_.sync(rank);
                        rt_.memcpy_d2h(rank, ar_h, slot.attn_ar_send, nbytes, false);
                        comm.all_reduce_sum_bf16(rank, ar_h, attn_elems);
                        rt_.memcpy_h2d(rank, slot.attn_ar_recv, ar_h, nbytes, false);
                    }
                }
            }
            if (run_tails && run_dspark_tail && slot.tap_bytes > 0 && slot.tap_src && slot.tap_dst) {
                if (cfg_.async_stream) rt_.sync(rank);
                if (!rt_.memcpy_d2d(rank, slot.tap_dst, slot.tap_src, slot.tap_bytes, false)) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (!rt_.execute_raw(*slot.moe.handle, slot.moe.group,
                                 slot.moe.inputs.data(), slot.moe.inputs.size(),
                                 slot.moe.outputs.data(), slot.moe.outputs.size(), cfg_.async_stream)) {
                std::fprintf(stderr, "[dsv41] ERROR: batched moe execute_raw failed rank=%d layer=%zu T=%d\n",
                             rank, l, plan.bucket_rows);
                std::fflush(stderr);
                all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            const bool moe_in_graph = in_graph_comm || (slot.moe.handle && slot.moe.handle->neulink_fused);
            if (!moe_in_graph && (comm.world() > 1 || shard_world() > 1) && slot.ar_count > 0 && slot.ar_send && slot.ar_recv) {
                if (slot.neulink_moe_ar.handle) {
                    if (!rt_.execute_raw(*slot.neulink_moe_ar.handle, slot.neulink_moe_ar.group,
                                         slot.neulink_moe_ar.inputs.data(), slot.neulink_moe_ar.inputs.size(),
                                         slot.neulink_moe_ar.outputs.data(), slot.neulink_moe_ar.outputs.size(),
                                         cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: batched neulink_add_odd failed rank=%d layer=%zu T=%d\n",
                                     rank, l, plan.bucket_rows);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    const size_t moe_elems = std::min(slot.ar_count, active_elems);
                    if (rt_.kind() == mc_backend_kind::AXCL &&
                        rt_.ccl_allreduce_bf16(rank, slot.ar_send, slot.ar_recv, moe_elems, /*on_comm_stream=*/false)) {
                    } else {
                        const size_t nbytes = moe_elems * sizeof(uint16_t);
                        rt_.sync(rank);
                        rt_.memcpy_d2h(rank, ar_h, slot.ar_send, nbytes, false);
                        comm.all_reduce_sum_bf16(rank, ar_h, moe_elems);
                        rt_.memcpy_h2d(rank, slot.ar_recv, ar_h, nbytes, false);
                    }
                }
            }
        }
        if (!is_sb_plan) sync_swa_scale_shadow(/*packed_to_shadow=*/false);
        if (run_tails) {
            bufs_[DSV41_SHARED_BANK][(size_t) rank].last_dspark_rows = plan.bucket_rows;
            for (size_t ti = 0; ti < plan.tails.size(); ++ti) {
                if (ti > 0 && !run_dspark_tail) continue;
                const auto & tk = plan.tails[ti];
                if (tk.handle) {
                    if (!rt_.execute_raw(*tk.handle, tk.group,
                                         tk.inputs.data(), tk.inputs.size(),
                                         tk.outputs.data(), tk.outputs.size(), cfg_.async_stream)) {
                        std::fprintf(stderr, "[dsv41] ERROR: batched tail execute_raw failed rank=%d role='%s' T=%d\n",
                                     rank, tk.handle->role.c_str(), plan.bucket_rows);
                        std::fflush(stderr);
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }

        const bool need_carry_d2d = use_carry_pool && !dec_only && !slot_verify_carry_.empty();
        // 2. Fence NPU compute before DMA D2D staging of verify_carry (AXCL NPU & DMA engines are independent).
        if (!rt_.sync(rank)) {
            rt_.shmem_dump_signals(shard_rank(rank), "batched_sync_fail");
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
        if (need_carry_d2d) {
            const auto & b = bufs_[DSV41_SHARED_BANK][(size_t) rank];
            for (const auto & it : items) {
                if (it.active_rows <= 0) continue;
                const int  sl        = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
                const bool last_only = (it.active_rows > DSV41_SLOT_CARRY_CAP);
                const int  src_row   = last_only ? (it.dst_row_off + it.active_rows - 1) : it.dst_row_off;
                const int  n_copy    = last_only ? 1 : it.active_rows;
                for (int fi = 0; fi < 3; ++fi) {
                    const uint8_t * src = static_cast<const uint8_t *>(b.verify_carry[(size_t) fi].ptr) +
                                          (size_t) src_row * DSV41_CARRY_ROW_BYTES;
                    uint8_t * dst = static_cast<uint8_t *>(slot_verify_carry_[(size_t) rank][(size_t) sl][(size_t) fi].ptr);
                    if (!rt_.memcpy_d2d(rank, dst, src, (size_t) n_copy * DSV41_CARRY_ROW_BYTES, cfg_.async_stream)) {
                        all_ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
        if (need_carry_d2d && !rt_.sync(rank)) {
            all_ok.store(false, std::memory_order_relaxed);
            return;
        }
    });
    if (!all_ok.load(std::memory_order_acquire)) return false;

    if (use_carry_pool && !dec_only) {
        for (const auto & it : items) {
            if (it.active_rows <= 0) continue;
            const int  sl                  = std::clamp(it.slot_id, 0, DSV41_MAX_SLOTS - 1);
            const bool last_only           = (it.active_rows > DSV41_SLOT_CARRY_CAP);
            slot_carry_state_[(size_t) sl] = {
                last_only ? (it.start_pos + it.active_rows - 1) : it.start_pos,
                last_only ? 1 : it.active_rows,
                -1,
                true,
            };
        }
    }
    return true;
}


bool dsv41_rank_engine::run_batched_mega_mp(int                                           bank,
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
                                            bool                                          run_dspark_tail,
                                            std::vector<dsv41_row_topk> *                 out_topk,
                                            int                                           start_sb_group,
                                            int                                           tail_slice_off) {
    if (!mp_active()) return false;
    return mp_->run_batched_mega(bank, emb_bf16, bucket_rows, items, bucket_idx, context_len,
                                 in_graph_comm, run_tails, use_carry_pool, want_top1, seed_stages,
                                 out_top1, run_dspark_tail, out_topk, start_sb_group, tail_slice_off);
}

bool dsv41_rank_engine::run_mb_mega_verify_mp(int                                           bank,
                                              int                                           batch_b,
                                              int                                           req_rows,
                                              const uint16_t *                              req_major_emb_bf16,
                                              const std::vector<dsv41_batched_seq_item> &   items,
                                              int                                           context_len,
                                              bool                                          run_tails,
                                              bool                                          want_top1,
                                              const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                                              std::vector<vocab_shard_top1> &               out_top1,
                                              bool                                          run_dspark_tail,
                                              std::vector<dsv41_row_topk> *                 out_topk) {
    if (!mp_active()) return false;
    return mp_->run_mb_mega_verify(bank, batch_b, req_rows, req_major_emb_bf16, items, context_len,
                                   run_tails, want_top1, seed_stages, out_top1, run_dspark_tail, out_topk);
}


}  // namespace axera

#include "dsv41_mp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace axera {

namespace {

inline void cpu_pause_hint() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

void copy_str_trunc(char * dst, size_t dst_cap, const std::string & src) {
    if (!dst || dst_cap == 0) return;
    const size_t n = std::min(dst_cap - 1, src.size());
    if (n > 0) std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

void refresh_caps_from_engine(const dsv41_rank_engine & eng, dsv41_mp_caps & c) {
    c.ready                        = 1u;
    c.tribucket_active             = eng.tribucket_active(0) ? 1u : 0u;
    c.using_mxfp8_lm_head          = eng.using_mxfp8_lm_head(0) ? 1u : 0u;
    c.macro_prefill_2048_ready     = eng.macro_prefill_2048_ready() ? 1u : 0u;
    c.ced_macro_prefill_2048_ready = eng.ced_macro_prefill_2048_ready() ? 1u : 0u;
    c.dspark_mtp_ready             = eng.dspark_mtp_ready() ? 1u : 0u;
    c.dspark_mtp_batched_ready     = eng.dspark_mtp_batched_ready() ? 1u : 0u;
    c.dspark_mtp_batched8_ready    = eng.dspark_mtp_batched8_ready() ? 1u : 0u;
    c.neulink_fused_active         = eng.neulink_fused_active() ? 1u : 0u;
    c.loaded_kernel_count          = (int32_t) eng.loaded_kernel_count(0);
    c.kv_pool_slots                = eng.kv_pool_slots();
    c.kv_context_len               = eng.kv_context_len();
    c.kv_max_bucket                = eng.kv_max_bucket();
    c.max_loaded_bucket_rows       = eng.max_loaded_bucket_rows(0);
    for (int nt = 0; nt <= 1; ++nt) {
        for (int rc = 0; rc <= 1; ++rc) {
            c.max_batched_bucket_rows[nt][rc] = eng.max_batched_bucket_rows(nt != 0, rc != 0);
        }
    }
    for (int bi = 0; bi < DSV41_NUM_BUCKETS; ++bi) {
        c.bucket_loaded[bi]            = eng.bucket_loaded(0, bi) ? 1u : 0u;
        c.batched_attn_ready[bi]       = eng.batched_attn_ready(bi) ? 1u : 0u;
        c.batched_attn_carry_ready[bi] = eng.batched_attn_carry_ready(bi) ? 1u : 0u;
    }
    static constexpr int kMbModes[2]   = { 4, 8 };
    static constexpr int kMbBatches[4] = { 2, 4, 8, 16 };
    for (int mi = 0; mi < 2; ++mi) {
        for (int bi = 0; bi < 4; ++bi) {
            c.mb_mega_ready[mi][bi] = eng.mb_mega_verify_ready(kMbBatches[bi], kMbModes[mi]) ? 1u : 0u;
        }
    }
    c.sb_carry_slots           = eng.compiled_sb_carry_slots(0);
    c.mega_prefill_20l_ready      = eng.mega_prefill_ready(/*ced_only=*/true) ? 1u : 0u;
    c.mega_prefill_40l_ready      = eng.mega_prefill_ready(/*ced_only=*/false) ? 1u : 0u;
    c.mega_prefill_4096_20l_ready = eng.mega_prefill_4096_ready(/*ced_only=*/true) ? 1u : 0u;
    c.mega_prefill_4096_40l_ready = eng.mega_prefill_4096_ready(/*ced_only=*/false) ? 1u : 0u;
    c.mega_prefill_8192_20l_ready  = eng.mega_prefill_8192_ready(/*ced_only=*/true) ? 1u : 0u;
    c.mega_prefill_8192_40l_ready  = eng.mega_prefill_8192_ready(/*ced_only=*/false) ? 1u : 0u;
    c.mega_prefill_16384_20l_ready = eng.mega_prefill_16384_ready(/*ced_only=*/true) ? 1u : 0u;
    c.mega_prefill_16384_40l_ready = eng.mega_prefill_16384_ready(/*ced_only=*/false) ? 1u : 0u;
    c.mega_prefill_max_pos_ced     = eng.mega_prefill_max_pos(/*ced_only=*/true);
    c.mega_prefill_max_pos_40l    = eng.mega_prefill_max_pos(/*ced_only=*/false);
}

void collect_mp_top1_and_topk(const dsv41_mp_shm *            shm,
                              int                             world,
                              int                             n_rows,
                              std::vector<vocab_shard_top1> & out_top1,
                              std::vector<dsv41_row_topk> *   out_topk) {
    out_top1.resize((size_t) n_rows);
    for (int row = 0; row < n_rows; ++row) {
        vocab_shard_top1 best;
        for (int r = 0; r < world; ++r) {
            if (shm->top1[r][row].val > best.val) best = shm->top1[r][row];
        }
        out_top1[(size_t) row] = best;
    }
    if (!out_topk) return;
    bool all_topk = (world > 0);
    for (int r = 0; r < world; ++r) {
        if (!shm->topk_valid[r]) { all_topk = false; break; }
    }
    out_topk->resize((size_t) n_rows);
    if (!all_topk) {
        for (int row = 0; row < n_rows; ++row) (*out_topk)[(size_t) row].valid = false;
        return;
    }
    for (int row = 0; row < n_rows; ++row) {
        auto & dst  = (*out_topk)[(size_t) row];
        dst.valid   = true;
        dst.n_ranks = world;
        for (int r = 0; r < world; ++r) {
            std::memcpy(dst.val[r], shm->topk_val[r][row], sizeof(dst.val[r]));
            std::memcpy(dst.idx[r], shm->topk_idx[r][row], sizeof(dst.idx[r]));
        }
    }
}

#if defined(__linux__)
bool reap_probe_workers(const std::vector<pid_t> & probe_pids, std::chrono::steady_clock::time_point tp0) {
    bool                 all_ok = true;
    std::vector<uint8_t> reaped(probe_pids.size(), 0u);
    size_t               n_reaped = 0;
    while (n_reaped < probe_pids.size()) {
        for (size_t i = 0; i < probe_pids.size(); ++i) {
            if (reaped[i]) continue;
            int status = 0;
            if (waitpid(probe_pids[i], &status, WNOHANG) <= 0) continue;
            reaped[i] = 1u;
            ++n_reaped;
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) all_ok = false;
        }
        if (n_reaped >= probe_pids.size()) break;
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count() > 60.0) {
            for (size_t i = 0; i < probe_pids.size(); ++i) {
                if (!reaped[i]) { kill(probe_pids[i], SIGKILL); int st = 0; waitpid(probe_pids[i], &st, 0); }
            }
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return all_ok;
}

bool probe_1hop_ring(dsv41_mp_shm * shm, const char * exe_path, const std::string & shm_name, int world) {
    shm->probe_mode = 1u;
    std::vector<pid_t> probe_pids;
    probe_pids.reserve((size_t) world);
    bool spawn_ok = true;
    for (int dev = 0; dev < world; ++dev) {
        char d_str[16], w_str[16];
        std::snprintf(d_str, sizeof(d_str), "%d", dev);
        std::snprintf(w_str, sizeof(w_str), "%d", world);
        const pid_t pid = fork();
        if (pid < 0) { spawn_ok = false; break; }
        if (pid == 0) {
            char * argv_p[] = { const_cast<char *>(exe_path), const_cast<char *>("--axera-mp-worker"),
                                const_cast<char *>(shm_name.c_str()), d_str, w_str, nullptr };
            execv(exe_path, argv_p);
            _exit(127);
        }
        probe_pids.push_back(pid);
    }

    const auto tp0      = std::chrono::steady_clock::now();
    const bool probe_ok = spawn_ok && reap_probe_workers(probe_pids, tp0);
    if (!probe_ok || shm->init_failed.load(std::memory_order_acquire) != 0u) return false;

    std::vector<uint8_t> adj((size_t) world * (size_t) world, 0u);
    for (int u = 0; u < world; ++u) {
        for (int v = 0; v < world; ++v) adj[(size_t) u * (size_t) world + (size_t) v] = shm->topo_1hop[u][v];
    }
    const double probe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    const mc_hw_health_report rep = evaluate_hw_health_and_topology(adj.data(), world, shm->hw_probe);
    if (!rep.c2c_ring_ok) return false;

    for (int r = 0; r < world; ++r) shm->ring_dev[r] = rep.ring_order[(size_t) r];
    double max_hw_ms = 0.0;
    for (int d = 0; d < world; ++d) max_hw_ms = std::max(max_hw_ms, shm->hw_probe[d].probe_ms);
    std::fprintf(stderr, "[dsv41-mp] Startup HW probe (pcie+h2d=%.1f ms, ring_init=%.1f ms): 1-hop C2C ring", max_hw_ms, probe_ms);
    for (int r = 0; r < world; ++r) std::fprintf(stderr, " r%d=dev%d", r, shm->ring_dev[r]);
    std::fprintf(stderr, " (sym=%d, H2D_mean=%.0f MB/s)\n", rep.c2c_adj_symmetric ? 1 : 0, rep.h2d_mean_mbps);
    for (int d = 0; d < world; ++d) {
        const auto & hw = shm->hw_probe[d];
        if (!hw.pcie_info_ok && !hw.bw_probe_ok) continue;
        std::fprintf(stderr, "[dsv41-mp]   dev%d (%04x:%02x:%02x.%x): PCIe %.1f/%.1f GT/s x%u/x%u  H2D=%.0f MB/s\n",
                     d, hw.pcie_domain, hw.pcie_bus, hw.pcie_dev, hw.pcie_func,
                     hw.pcie_cur_speed_mts / 1000.0, hw.pcie_max_speed_mts / 1000.0,
                     hw.pcie_cur_width, hw.pcie_max_width, hw.h2d_mbps);
    }
    if (rep.pcie_degraded_any || !rep.c2c_adj_symmetric) {
        std::fprintf(stderr, "[dsv41-mp] WARNING: hardware link asymmetry/degradation detected: %s\n",
                     rep.warning_summary.c_str());
    }
    std::fflush(stderr);

    shm->probe_mode = 0u;
    shm->ready_mask.store(0u, std::memory_order_relaxed);
    shm->init_failed.store(0u, std::memory_order_relaxed);
    shm->bar_cnt.store(0u, std::memory_order_relaxed);
    shm->bar_gen.store(0u, std::memory_order_relaxed);
    std::memset(shm->shmem_uid, 0, sizeof(shm->shmem_uid));
    return true;
}
#endif

}  // namespace

void dsv41_mp_worker_barrier(dsv41_mp_shm * shm, int world) {
    if (!shm || world <= 1) return;
    const uint32_t g = shm->bar_gen.load(std::memory_order_acquire);
    if (shm->bar_cnt.fetch_add(1u, std::memory_order_acq_rel) + 1u == (uint32_t) world) {
        shm->bar_cnt.store(0u, std::memory_order_relaxed);
        shm->bar_gen.fetch_add(1u, std::memory_order_release);
    } else {
        int spins = 0;
        while (shm->bar_gen.load(std::memory_order_acquire) == g) {
            if (++spins < 4096) cpu_pause_hint();
            else std::this_thread::yield();
        }
    }
}

dsv41_mp_coordinator::~dsv41_mp_coordinator() {
    shutdown();
}

bool dsv41_mp_coordinator::spawn_and_init(const dsv41_engine_config & cfg,
                                          const std::string &         aot_path,
                                          const std::string &         ckpt_dir) {
#if !defined(__linux__)
    (void) cfg; (void) aot_path; (void) ckpt_dir;
    return false;
#else
    shutdown();
    if (cfg.world <= 1 || cfg.world > DSV41_MP_MAX_RANKS) return false;
    world_ = cfg.world;

    char name_buf[96];
    std::snprintf(name_buf, sizeof(name_buf), "/dsv41_mp_%d_%llu",
                  (int) getpid(),
                  static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count() & 0xfffffffULL));
    shm_name_ = name_buf;

    const int    emb_cap_rows = dsv41_mega_prefill_t16384_env_enabled() ? DSV41_MP_MAX_EMB_ROWS_T16384
                              : (dsv41_mega_prefill_t8192_env_enabled() ? DSV41_MP_MAX_EMB_ROWS_T8192 : DSV41_MP_MAX_EMB_ROWS);
    const size_t shm_bytes    = dsv41_mp_shm_total_bytes(emb_cap_rows);
    const int    fd           = shm_open(shm_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) return false;
    if (ftruncate(fd, (off_t) shm_bytes) != 0) { close(fd); shm_unlink(shm_name_.c_str()); return false; }
    void * mem = mmap(nullptr, shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) { shm_unlink(shm_name_.c_str()); return false; }

    shm_bytes_            = shm_bytes;
    shm_                  = new (mem) dsv41_mp_shm();
    shm_->world           = world_;
    shm_->max_slots       = std::clamp(cfg.max_slots, 1, DSV41_MAX_SLOTS);
    shm_->emb_cap_rows    = emb_cap_rows;
    shm_->shm_total_bytes = static_cast<uint64_t>(shm_bytes);
    shm_->double_buf  = cfg.double_buf ? 1u : 0u;
    shm_->prefer_axcl = cfg.prefer_axcl ? 1u : 0u;
    for (int r = 0; r < DSV41_MP_MAX_RANKS; ++r) shm_->ring_dev[r] = r;
    copy_str_trunc(shm_->shm_ar_name, sizeof(shm_->shm_ar_name), shm_name_ + "_ar");
    copy_str_trunc(shm_->aot_path, sizeof(shm_->aot_path), aot_path);
    copy_str_trunc(shm_->kernel_dir, sizeof(shm_->kernel_dir), cfg.dir);
    copy_str_trunc(shm_->ckpt_dir, sizeof(shm_->ckpt_dir), ckpt_dir);

    char exe_path[512] = {};
    const ssize_t nexe = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (nexe <= 0) { shutdown(); return false; }
    exe_path[nexe] = '\0';

    if (!probe_1hop_ring(shm_, exe_path, shm_name_, world_)) {
        std::fprintf(stderr, "[dsv41-mp] ERROR: 1-hop C2C ring probe failed\n");
        shm_unlink(shm_name_.c_str());
        shutdown();
        return false;
    }

    pids_.reserve((size_t) world_);
    for (int r = 0; r < world_; ++r) {
        char r_str[16], w_str[16];
        std::snprintf(r_str, sizeof(r_str), "%d", r);
        std::snprintf(w_str, sizeof(w_str), "%d", world_);
        const pid_t pid = fork();
        if (pid < 0) { shutdown(); return false; }
        if (pid == 0) {
            char * argv_w[] = { exe_path, const_cast<char *>("--axera-mp-worker"),
                                const_cast<char *>(shm_name_.c_str()), r_str, w_str, nullptr };
            execv(exe_path, argv_w);
            _exit(127);
        }
        pids_.push_back((int) pid);
    }

    const uint32_t want_mask = (1u << (uint32_t) world_) - 1u;
    const auto t0 = std::chrono::steady_clock::now();
    while (shm_->ready_mask.load(std::memory_order_acquire) != want_mask) {
        if (shm_->init_failed.load(std::memory_order_acquire) != 0u) {
            shm_unlink(shm_name_.c_str()); shutdown(); return false;
        }
        for (int pid : pids_) {
            int status = 0;
            if (waitpid((pid_t) pid, &status, WNOHANG) > 0) {
                std::fprintf(stderr, "[dsv41-mp] ERROR: worker pid=%d exited prematurely (status=%d)\n", pid, status);
                shm_unlink(shm_name_.c_str()); shutdown(); return false;
            }
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 180.0) {
            shm_unlink(shm_name_.c_str()); shutdown(); return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    shm_unlink((shm_name_ + "_ar").c_str());
    shm_unlink(shm_name_.c_str());
    shm_name_.clear();
    std::fprintf(stderr, "[dsv41-mp] 4-process AXSHMEM-NeuLink worker pool ready (world=%d, ring=[%d,%d,%d,%d], kernels=%d)\n",
                 world_, shm_->ring_dev[0], shm_->ring_dev[1], shm_->ring_dev[2], shm_->ring_dev[3],
                 shm_->caps.loaded_kernel_count);
    std::fflush(stderr);
    return true;
#endif
}

void dsv41_mp_coordinator::shutdown() {
#if defined(__linux__)
    if (shm_ && !pids_.empty()) {
        shm_->cmd = dsv41_mp_cmd::SHUTDOWN;
        shm_->done_mask.store(0u, std::memory_order_relaxed);
        shm_->cmd_ok_mask.store(0u, std::memory_order_relaxed);
        shm_->cmd_seq.fetch_add(1u, std::memory_order_release);
        for (int pid : pids_) {
            int status = 0;
            bool reaped = false;
            // Allow up to 25s for 4 workers to unload up to ~900 AXCL models (T=16384) and free AXSHMEM (ΔCMM = 0 B).
            for (int i = 0; i < 500 && !reaped; ++i) {
                if (waitpid((pid_t) pid, &status, WNOHANG) > 0) reaped = true;
                else std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (!reaped) {
                kill((pid_t) pid, SIGTERM);
                for (int i = 0; i < 40 && !reaped; ++i) {
                    if (waitpid((pid_t) pid, &status, WNOHANG) > 0) reaped = true;
                    else std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            if (!reaped) { kill((pid_t) pid, SIGKILL); waitpid((pid_t) pid, &status, 0); }
        }
    }
    pids_.clear();
    if (shm_) {
        munmap(shm_, shm_bytes_ > 0 ? shm_bytes_ : sizeof(dsv41_mp_shm));
        shm_       = nullptr;
        shm_bytes_ = 0;
    }
    if (!shm_name_.empty()) {
        shm_unlink((shm_name_ + "_ar").c_str());
        shm_unlink(shm_name_.c_str());
        shm_name_.clear();
    }
    world_ = 0;
#endif
}

bool dsv41_mp_coordinator::dispatch_cmd(dsv41_mp_cmd cmd) {
    if (!shm_ || world_ <= 0) return false;
    const uint32_t want_mask = (1u << (uint32_t) world_) - 1u;
    shm_->cmd = cmd;
    shm_->done_mask.store(0u, std::memory_order_relaxed);
    shm_->cmd_ok_mask.store(0u, std::memory_order_relaxed);
    shm_->cmd_seq.fetch_add(1u, std::memory_order_release);

    const bool long_cmd = (cmd == dsv41_mp_cmd::LOAD_WEIGHTS || cmd == dsv41_mp_cmd::INIT_KV_POOL ||
                           cmd == dsv41_mp_cmd::MACRO_PREFILL_2048);
    int spins = 0;
    while (shm_->done_mask.load(std::memory_order_acquire) != want_mask) {
        if (!long_cmd && ++spins < 8192) cpu_pause_hint();
        else if (!long_cmd && spins < 32768) std::this_thread::yield();
        else {
            std::this_thread::sleep_for(std::chrono::microseconds(long_cmd ? 1000 : 50));
#if defined(__linux__)
            for (int pid : pids_) {
                int status = 0;
                if (waitpid((pid_t) pid, &status, WNOHANG) > 0) {
                    std::fprintf(stderr, "[dsv41-mp] ERROR: worker pid=%d died during cmd=%u (status=%d)\n",
                                 pid, (unsigned) cmd, status);
                    return false;
                }
            }
#endif
        }
    }
    return shm_->cmd_ok_mask.load(std::memory_order_acquire) == want_mask;
}

bool dsv41_mp_coordinator::init_persistent_kv_pool(int context_len, int max_bucket, int max_slots) {
    if (!shm_) return false;
    shm_->arg_i0 = context_len; shm_->arg_i1 = max_bucket; shm_->arg_i2 = max_slots;
    return dispatch_cmd(dsv41_mp_cmd::INIT_KV_POOL);
}

bool dsv41_mp_coordinator::load_checkpoint_weights() {
    return dispatch_cmd(dsv41_mp_cmd::LOAD_WEIGHTS);
}

bool dsv41_mp_coordinator::build_batched_exec_plan(int bucket_idx, bool enable_dspark, bool use_carry_pool) {
    if (!shm_) return false;
    shm_->arg_i0 = bucket_idx;
    shm_->arg_b0 = enable_dspark ? 1u : 0u;
    shm_->arg_b1 = use_carry_pool ? 1u : 0u;
    return dispatch_cmd(dsv41_mp_cmd::BUILD_BATCHED_PLAN);
}

bool dsv41_mp_coordinator::run_macro_prefill_2048_all_ranks_slot(int slot_id, int start_pos,
                                                                 const uint16_t * emb_2048_bf16,
                                                                 int context_len, bool in_graph_comm,
                                                                 bool ced_enc_only, int sp4_flags) {
    if (!shm_ || !emb_2048_bf16) return false;
    const int chunk_rows = ((sp4_flags & DSV41_SP4_FLAG_MEGA_T16384) != 0) ? 16384
                         : (((sp4_flags & DSV41_SP4_FLAG_MEGA_T8192) != 0) ? 8192
                         : (((sp4_flags & DSV41_SP4_FLAG_MEGA_T4096) != 0) ? 4096 : 2048));
    if (chunk_rows > shm_->emb_cap_rows) return false;
    const int  raw_nv  = (sp4_flags >> 8) & 0xFFF;
    const int  n_valid = (raw_nv > 0) ? std::min(chunk_rows, raw_nv) : chunk_rows;
    uint16_t * emb_dst = shm_->emb_bf16_data();
    std::memcpy(emb_dst, emb_2048_bf16, (size_t) n_valid * (size_t) DSV41_HIDDEN * sizeof(uint16_t));
    if (n_valid < chunk_rows) {
        std::memset(emb_dst + (size_t) n_valid * (size_t) DSV41_HIDDEN, 0,
                    (size_t) (chunk_rows - n_valid) * (size_t) DSV41_HIDDEN * sizeof(uint16_t));
    }
    shm_->arg_i0 = slot_id; shm_->arg_i1 = start_pos; shm_->arg_i2 = context_len; shm_->arg_i3 = sp4_flags;
    shm_->arg_b0 = in_graph_comm ? 1u : 0u; shm_->arg_b1 = ced_enc_only ? 1u : 0u;
    return dispatch_cmd(dsv41_mp_cmd::MACRO_PREFILL_2048);
}

bool dsv41_mp_coordinator::commit_dspark_main_x(int slot_id, int src_bank, int row_start, int n_acc, int accept_start_pos) {
    if (!shm_) return false;
    shm_->arg_i0 = slot_id; shm_->arg_i1 = src_bank; shm_->arg_i2 = row_start;
    shm_->arg_i3 = n_acc;   shm_->arg_i4 = accept_start_pos;
    return dispatch_cmd(dsv41_mp_cmd::COMMIT_DSPARK_DEV);
}

bool dsv41_mp_coordinator::run_batched_mega(int bank, const uint16_t * emb_bf16, int bucket_rows,
                                            const std::vector<dsv41_batched_seq_item> & items,
                                            int bucket_idx, int context_len, bool in_graph_comm,
                                            bool run_tails, bool use_carry_pool, bool want_top1,
                                            const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                                            std::vector<vocab_shard_top1> & out_top1, bool run_dspark_tail,
                                            std::vector<dsv41_row_topk> * out_topk,
                                            int start_sb_group, int tail_slice_off) {
    if (!shm_ || items.empty() || (int) items.size() > DSV41_MAX_SLOTS ||
        bucket_rows <= 0 || bucket_rows > shm_->emb_cap_rows) return false;
    if (emb_bf16) {
        std::memcpy(shm_->emb_bf16_data(), emb_bf16, (size_t) bucket_rows * (size_t) DSV41_HIDDEN * sizeof(uint16_t));
    }
    shm_->arg_i0 = bank;        shm_->arg_i1 = bucket_rows;
    shm_->arg_i2 = bucket_idx;  shm_->arg_i3 = context_len;
    shm_->arg_i4 = (start_sb_group & 0xFF) | ((tail_slice_off & 0xFFF) << 8);
    shm_->arg_b0 = in_graph_comm ? 1u : 0u;
    shm_->arg_b1 = run_tails ? 1u : 0u;
    shm_->arg_b2 = use_carry_pool ? 1u : 0u;
    shm_->arg_b3 = ((want_top1 && run_tails) ? 1u : 0u) | ((want_top1 && run_tails && out_topk != nullptr) ? 2u : 0u);
    shm_->arg_b4 = (run_dspark_tail && run_tails) ? 1u : 0u;
    shm_->arg_b5 = emb_bf16 ? 1u : 0u;

    shm_->n_items = (int32_t) items.size();
    for (size_t i = 0; i < items.size(); ++i) shm_->items[i] = items[i];
    shm_->n_seed_stages = run_tails ? std::min<int>((int) seed_stages.size(), DSV41_MAX_SLOTS) : 0;
    for (int i = 0; i < shm_->n_seed_stages; ++i) shm_->seed_stages[i] = seed_stages[(size_t) i];

    if (!dispatch_cmd(dsv41_mp_cmd::RUN_BATCHED_MEGA)) return false;

    if (want_top1 && run_tails) {
        const int n_rows = std::min<int>(bucket_rows, DSV41_MP_MAX_TOP1_ROWS);
        collect_mp_top1_and_topk(shm_, world_, n_rows, out_top1, out_topk);
    }
    return true;
}

bool dsv41_mp_coordinator::run_mb_mega_verify(int bank, int batch_b, int req_rows, const uint16_t * req_major_emb_bf16,
                                              const std::vector<dsv41_batched_seq_item> & items, int context_len,
                                              bool run_tails, bool want_top1,
                                              const std::vector<dsv41_mp_seed_stage_desc> & seed_stages,
                                              std::vector<vocab_shard_top1> & out_top1, bool run_dspark_tail,
                                              std::vector<dsv41_row_topk> * out_topk) {
    const int rr         = (req_rows == 8) ? 8 : 4;
    const int total_rows = batch_b * rr;
    if (!shm_ || items.empty() || (int) items.size() > batch_b || total_rows <= 0 || total_rows > shm_->emb_cap_rows) {
        return false;
    }
    if (req_major_emb_bf16) {
        std::memcpy(shm_->emb_bf16_data(), req_major_emb_bf16, (size_t) total_rows * (size_t) DSV41_HIDDEN * sizeof(uint16_t));
    }
    shm_->arg_i0 = bank;
    shm_->arg_i1 = batch_b;
    shm_->arg_i2 = total_rows;
    shm_->arg_i3 = context_len;
    shm_->arg_i4 = rr;
    shm_->arg_b1 = run_tails ? 1u : 0u;
    shm_->arg_b3 = ((want_top1 && run_tails) ? 1u : 0u) | ((want_top1 && run_tails && out_topk != nullptr) ? 2u : 0u);
    shm_->arg_b4 = (run_dspark_tail && run_tails) ? 1u : 0u;
    shm_->n_items = (int32_t) items.size();
    for (size_t i = 0; i < items.size(); ++i) shm_->items[i] = items[i];
    shm_->n_seed_stages = run_tails ? std::min<int>((int) seed_stages.size(), DSV41_MAX_SLOTS) : 0;
    for (int i = 0; i < shm_->n_seed_stages; ++i) shm_->seed_stages[i] = seed_stages[(size_t) i];

    if (!dispatch_cmd(dsv41_mp_cmd::RUN_MB_MEGA_VERIFY)) return false;
    if (want_top1 && run_tails) {
        const int n_rows = std::min<int>(total_rows, DSV41_MP_MAX_TOP1_ROWS);
        collect_mp_top1_and_topk(shm_, world_, n_rows, out_top1, out_topk);
    }
    return true;
}

bool dsv41_mp_coordinator::commit_and_propose_dspark(const std::vector<dsv41_mp_commit_desc> & commits,
                                                     int n_propose, const int * slot_ids,
                                                     const int32_t * anchor_tokens, const int32_t * anchor_pos,
                                                     const int * n_max_per_seq, int32_t * const * out_drafts,
                                                     int32_t * out_n_drafts, bool allow_t6) {
    if (!shm_) return false;
    if (commits.empty() && n_propose <= 0) return true;
    if (n_propose > DSV41_MAX_SLOTS) return false;

    shm_->n_commits = std::min<int>((int) commits.size(), DSV41_MAX_SLOTS);
    for (int i = 0; i < shm_->n_commits; ++i) shm_->commits[i] = commits[(size_t) i];

    shm_->mtp_n_batch    = std::max(0, n_propose);
    shm_->mtp_allow_t6   = allow_t6 ? 1u : 0u;
    for (int i = 0; i < shm_->mtp_n_batch; ++i) {
        shm_->mtp_slots[i]   = slot_ids[i];
        shm_->mtp_anchors[i] = anchor_tokens[i];
        shm_->mtp_pos[i]     = anchor_pos[i];
        shm_->mtp_nmax[i]    = n_max_per_seq[i];
        shm_->mtp_got[i]     = 0;
    }
    if (!dispatch_cmd(dsv41_mp_cmd::COMMIT_AND_PROPOSE)) return false;

    for (int i = 0; i < shm_->mtp_n_batch; ++i) {
        const int got = std::clamp<int>(shm_->mtp_got[i], 0, std::min(n_max_per_seq[i], DSV41_DSPARK_MTP_ROWS));
        if (out_n_drafts) out_n_drafts[i] = got;
        if (out_drafts && out_drafts[i]) {
            for (int k = 0; k < got; ++k) out_drafts[i][k] = shm_->mtp_drafts[i][k];
        }
    }
    return true;
}

void dsv41_mp_coordinator::reset_slot(int slot_id, int pos_from, bool reset_carry) {
    if (!shm_) return;
    shm_->arg_i0 = slot_id; shm_->arg_i1 = pos_from; shm_->arg_b0 = reset_carry ? 1u : 0u;
    dispatch_cmd(dsv41_mp_cmd::RESET_SLOT);
}

bool dsv41_mp_coordinator::dump_slot_kv_chunk(int slot_id, int swa_rows, const int src_rows[4],
                                              size_t byte_off, void * dst, size_t nbytes,
                                              bool * out_carry_valid, int * out_carry_committed) {
    if (!shm_ || !dst) return false;
    const size_t max_chunk = shm_->emb_bf16_bytes();
    uint8_t *    out_p     = static_cast<uint8_t *>(dst);
    size_t done = 0;
    bool cv = false; int cc = -1;
    while (done < nbytes || (nbytes == 0 && done == 0)) {
        const size_t cur = std::min(max_chunk, nbytes - done);
        shm_->arg_i0 = slot_id; shm_->arg_i1 = swa_rows; shm_->arg_i3 = 0; shm_->arg_i4 = -1;
        for (int i = 0; i < 4; ++i) shm_->state_src_rows[i] = src_rows[i];
        shm_->state_byte_off = (uint64_t) (byte_off + done);
        shm_->state_nbytes   = (uint64_t) cur;
        if (!dispatch_cmd(dsv41_mp_cmd::DUMP_SLOT_KV_CHUNK)) return false;
        if (cur > 0) std::memcpy(out_p + done, shm_->emb_bf16_data(), cur);
        cv = (shm_->arg_i3 != 0); cc = shm_->arg_i4;
        done += cur;
        if (nbytes == 0) break;
    }
    if (out_carry_valid) *out_carry_valid = cv;
    if (out_carry_committed) *out_carry_committed = cc;
    return true;
}

bool dsv41_mp_coordinator::load_slot_kv_chunk(int slot_id, int swa_rows, const int src_rows[4],
                                              size_t byte_off, const void * src, size_t nbytes,
                                              bool finalize, bool carry_valid, int carry_committed) {
    if (!shm_ || (!src && nbytes > 0)) return false;
    const size_t max_chunk = shm_->emb_bf16_bytes();
    const uint8_t * in_p = static_cast<const uint8_t *>(src);
    size_t done = 0;
    while (done < nbytes || (nbytes == 0 && done == 0)) {
        const size_t cur = std::min(max_chunk, nbytes - done);
        if (cur > 0) std::memcpy(shm_->emb_bf16_data(), in_p + done, cur);
        shm_->arg_i0 = slot_id; shm_->arg_i1 = swa_rows;
        shm_->arg_i3 = carry_valid ? 1 : 0; shm_->arg_i4 = carry_committed;
        shm_->arg_b0 = (finalize && (done + cur >= nbytes)) ? 1u : 0u;
        for (int i = 0; i < 4; ++i) shm_->state_src_rows[i] = src_rows[i];
        shm_->state_byte_off = (uint64_t) (byte_off + done);
        shm_->state_nbytes   = (uint64_t) cur;
        if (!dispatch_cmd(dsv41_mp_cmd::LOAD_SLOT_KV_CHUNK)) return false;
        done += cur;
        if (nbytes == 0) break;
    }
    return true;
}

bool dsv41_mp_coordinator::copy_slot_kv(int src_slot, int dst_slot, int swa_rows, const int src_rows[4]) {
    if (!shm_) return false;
    shm_->arg_i0 = src_slot; shm_->arg_i1 = dst_slot; shm_->arg_i2 = swa_rows;
    for (int i = 0; i < 4; ++i) shm_->state_src_rows[i] = src_rows[i];
    return dispatch_cmd(dsv41_mp_cmd::COPY_SLOT_KV);
}

int dsv41_mp_worker_main(int argc, char ** argv) {
#if !defined(__linux__)
    (void) argc; (void) argv; return 1;
#else
    if (argc < 5) return 2;
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    const char * shm_name = argv[2];
    const int    rank     = std::atoi(argv[3]);
    const int    world    = std::atoi(argv[4]);
    if (rank < 0 || world <= 1 || rank >= world || world > DSV41_MP_MAX_RANKS) return 2;

    const int fd = shm_open(shm_name, O_RDWR, 0600);
    if (fd < 0) return 3;
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(dsv41_mp_shm_total_bytes(DSV41_MP_MAX_EMB_ROWS))) {
        close(fd);
        return 3;
    }
    const size_t shm_bytes = static_cast<size_t>(st.st_size);
    void * mem = mmap(nullptr, shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) return 3;
    auto * shm = static_cast<dsv41_mp_shm *>(mem);

    if (shm->probe_mode != 0u) {
        auto pb = [&]() { dsv41_mp_worker_barrier(shm, world); };
        const bool ok = mc_device_runtime::probe_shmem_1hop_peers(rank, world, shm->shmem_uid, pb, shm->topo_1hop[rank], &shm->hw_probe[rank]);
        if (!ok) shm->init_failed.store(1u, std::memory_order_release);
        munmap(shm, shm_bytes);
        return ok ? 0 : 7;
    }

    dsv41_engine_config cfg;
    dsv41_aot_manifest  aot;
    const std::string aot_path(shm->aot_path), kdir(shm->kernel_dir), ckpt_dir(shm->ckpt_dir);
    if (!aot_path.empty() && dsv41_load_aot_manifest_file(aot_path, world, aot)) {
        if (dsv41_mb_mega_env_enabled() || dsv41_mega_prefill_env_enabled()) {
            const std::string mega_dir = dsv41_resolve_mega_dir(kdir);
            if (!mega_dir.empty()) (void) dsv41_merge_mega_manifest_file(mega_dir, world, aot);
        }
        cfg = dsv41_engine_config_from_aot_manifest(aot, kdir, world, shm->prefer_axcl != 0);
    } else {
        cfg.world = world; cfg.dir = kdir; cfg.prefer_axcl = (shm->prefer_axcl != 0);
    }
    auto slice_rank = [&](auto & vec) {
        if (rank < (int) vec.size()) { auto own = std::move(vec[(size_t) rank]); vec.clear(); vec.push_back(std::move(own)); }
        else vec.clear();
    };
    slice_rank(cfg.rank_role_files);
    slice_rank(cfg.rank_role_neulink_meta);
    slice_rank(cfg.mega_rank_roles);
    slice_rank(cfg.mega_rank_neulink_meta);
    slice_rank(cfg.rank_dirs);
    cfg.world = 1; cfg.global_world = world; cfg.global_rank = rank;
    cfg.max_slots = std::clamp((int) shm->max_slots, 1, DSV41_MAX_SLOTS);
    cfg.device_ids = { shm->ring_dev[rank] }; cfg.double_buf = (shm->double_buf != 0);

    dsv41_safetensors_index ckpt_idx;
    if (!ckpt_dir.empty() && !ckpt_idx.load_dir(ckpt_dir)) {
        shm->init_failed.store(1u, std::memory_order_release);
        munmap(shm, shm_bytes); return 4;
    }

    dsv41_rank_engine eng;
    auto barrier_fn = [&]() { dsv41_mp_worker_barrier(shm, world); };
    if (!eng.init_runtime_only(cfg) ||
        !eng.init_mp_shmem(shm->shmem_uid, std::string(shm->shm_ar_name), barrier_fn) ||
        !eng.load_all_kernels()) {
        std::fprintf(stderr, "[dsv41-mp-worker r=%d dev=%d] AXSHMEM-NeuLink init failed\n", rank, shm->ring_dev[rank]);
        eng.release();
        shm->init_failed.store(1u, std::memory_order_release);
        munmap(shm, shm_bytes);
        return 5;
    }

    if (rank == 0) refresh_caps_from_engine(eng, shm->caps);
    dsv41_mp_worker_barrier(shm, world);
    shm->ready_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);

    comm_options local_comm_opts{}; local_comm_opts.world = 1;
    comm_group local_comm(local_comm_opts);
    sched_config local_sched_cfg{}; local_sched_cfg.world = 1;
    multichip_scheduler local_sched(local_sched_cfg);

    uint32_t last_seq = 0;
    for (;;) {
        int spins = 0;
        while (shm->cmd_seq.load(std::memory_order_acquire) == last_seq) {
            if (++spins < 8192) cpu_pause_hint();
            else if (spins < 32768) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        last_seq = shm->cmd_seq.load(std::memory_order_acquire);
        const dsv41_mp_cmd cmd = shm->cmd;
        if (cmd == dsv41_mp_cmd::SHUTDOWN) {
            dsv41_mp_worker_barrier(shm, world);
            eng.release();
            shm->cmd_ok_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);
            shm->done_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);
            munmap(shm, shm_bytes);
            return 0;
        }

        bool ok = true;
        switch (cmd) {
            case dsv41_mp_cmd::INIT_KV_POOL:
                ok = eng.init_persistent_kv_pool(shm->arg_i0, shm->arg_i1, shm->arg_i2);
                if (ok) ok = eng.eager_prepare_prefill_plans();
                if (rank == 0) refresh_caps_from_engine(eng, shm->caps);
                break;
            case dsv41_mp_cmd::LOAD_WEIGHTS:
                ok = ckpt_idx.loaded() ? eng.load_checkpoint_weights(ckpt_idx, false) : true;
                if (ok) ok = eng.eager_prepare_prefill_plans();
                dsv41_mp_worker_barrier(shm, world);
                if (rank == 0) refresh_caps_from_engine(eng, shm->caps);
                break;
            case dsv41_mp_cmd::BUILD_BATCHED_PLAN:
                ok = eng.build_batched_exec_plan(shm->arg_i0, shm->arg_b0 != 0, shm->arg_b1 != 0);
                if (rank == 0) refresh_caps_from_engine(eng, shm->caps);
                break;
            case dsv41_mp_cmd::MACRO_PREFILL_2048: {
                const bool ced_only = (shm->arg_b1 != 0);
                const int  pf_flags = shm->arg_i3 ? shm->arg_i3 : 3;
                if ((shm->arg_i1 & 1) != 0) {
                    ok = false;
                } else if (eng.mega_prefill_ready(ced_only)) {
                    ok = eng.run_mega_prefill_2048_mp_worker(
                        shm->arg_i0, shm->arg_i1, shm->emb_bf16_data(), shm->arg_i2, ced_only, barrier_fn, pf_flags);
                } else if (eng.sp4_prefill_2048_ready()) {
                    ok = eng.run_macro_prefill_2048_sp4_mp_worker(
                        shm->arg_i0, shm->arg_i1, shm->emb_bf16_data(), shm->arg_i2, ced_only, barrier_fn, pf_flags);
                } else {
                    ok = false;
                }
                break;
            }
            case dsv41_mp_cmd::COMMIT_DSPARK_DEV:
                if (eng.dspark_proj_outputs_kv()) {
                    ok = eng.commit_dspark_mtp_kv_dev_local(shm->arg_i0, shm->arg_i1, shm->arg_i2, shm->arg_i3, shm->arg_i4);
                } else {
                    ok = eng.commit_dspark_main_x_mp_worker(shm->arg_i0, shm->arg_i1, shm->arg_i2, shm->arg_i3,
                                                            shm->arg_i4, shm->mtp_commit_kv, barrier_fn);
                }
                break;
            case dsv41_mp_cmd::RUN_BATCHED_MEGA: {
                const int  bank = shm->arg_i0, b_rows = shm->arg_i1, b_idx = shm->arg_i2, ctx_len = shm->arg_i3;
                const bool in_g = shm->arg_b0 != 0, tails = shm->arg_b1 != 0, carry = shm->arg_b2 != 0;
                const bool want_t1 = (shm->arg_b3 & 1u) != 0, want_tk = (shm->arg_b3 & 2u) != 0;
                const bool want_st = shm->arg_b4 != 0, has_emb = shm->arg_b5 != 0;
                std::vector<dsv41_batched_seq_item> its(shm->items, shm->items + shm->n_items);
                const int start_g   = shm->arg_i4 & 0xFF;
                const int slice_off = (shm->arg_i4 >> 8) & 0xFFF;
                if (start_g > 0) {
                    ok = eng.upload_ced_dec_tail_slice(bank, slice_off, b_rows);
                } else if (has_emb) {
                    ok = eng.upload_input_bf16_slot(bank, shm->emb_bf16_data(), b_rows, &local_sched);
                }
                if (ok) ok = eng.prepare_batched_step_state(its, b_rows, ctx_len, &local_sched, carry);
                const bool run_dspark = want_st && tails;
                if (ok) ok = eng.run_batched_40l_all_ranks(its, b_idx, local_comm, local_sched, in_g, tails, carry, run_dspark, start_g);
                if (ok && want_t1 && tails) {
                    std::vector<vocab_shard_top1> t1;
                    ok = eng.read_lm_head_top1_all_rows(bank, b_rows, local_sched, t1);
                    if (ok) {
                        const int n = std::min<int>((int) t1.size(), DSV41_MP_MAX_TOP1_ROWS);
                        for (int i = 0; i < n; ++i) shm->top1[rank][i] = t1[(size_t) i];
                        if (want_tk && b_rows <= DSV41_MP_MAX_TOP1_ROWS && eng.lm_head_has_topk(0, b_rows) &&
                            eng.read_lm_head_topk_local(0, bank, b_rows, &shm->topk_val[rank][0][0], &shm->topk_idx[rank][0][0])) {
                            shm->topk_valid[rank] = 1u;
                        } else {
                            shm->topk_valid[rank] = 0u;
                        }
                    }
                }
                if (ok && want_st && tails && shm->n_seed_stages > 0) {
                    if (eng.dspark_proj_outputs_kv()) {
                        eng.stage_dspark_mtp_kv_local(bank, b_rows, shm->n_seed_stages, shm->seed_stages);
                    } else if (rank == 0) {
                        std::vector<uint16_t> snap;
                        if (eng.snapshot_dspark_main_x(bank, b_rows, snap)) {
                            const size_t h = (size_t) DSV41_HIDDEN;
                            for (int si = 0; si < shm->n_seed_stages; ++si) {
                                const auto & ss = shm->seed_stages[si];
                                const int sl = std::clamp(ss.slot_id, 0, DSV41_MAX_SLOTS - 1);
                                const int nr = std::clamp(ss.n_rows, 0, DSV41_DSPARK_MTP_ROWS);
                                const int ro = std::max(0, ss.src_row_off);
                                if (nr > 0 && (size_t) (ro + nr) * h <= snap.size()) {
                                    std::memcpy(shm->staged_seed_bf16[sl], snap.data() + (size_t) ro * h,
                                                (size_t) nr * h * sizeof(uint16_t));
                                }
                            }
                        }
                    }
                }
                break;
            }
            case dsv41_mp_cmd::RUN_MB_MEGA_VERIFY: {
                const int  bank    = shm->arg_i0, batch_b = shm->arg_i1, total_rows = shm->arg_i2, ctx_len = shm->arg_i3;
                const int  req_r   = (shm->arg_i4 == 8) ? 8 : 4;
                const bool tails   = (shm->arg_b1 != 0);
                const bool want_t1 = (shm->arg_b3 & 1u) != 0, want_tk = (shm->arg_b3 & 2u) != 0;
                const bool want_st = (shm->arg_b4 != 0);
                std::vector<dsv41_batched_seq_item> its(shm->items, shm->items + shm->n_items);
                dsv41_rank_engine::mb_tail_io tio{};
                tio.want_top1       = want_t1 && tails;
                tio.want_topk       = want_tk && tails;
                tio.want_stage      = want_st && tails;
                tio.n_seed_stages   = shm->n_seed_stages;
                tio.seed_stages     = shm->seed_stages;
                tio.out_top1        = shm->top1[rank];
                tio.out_topk_val    = &shm->topk_val[rank][0][0];
                tio.out_topk_idx    = &shm->topk_idx[rank][0][0];
                tio.out_topk_ok     = &shm->topk_valid[rank];
                tio.out_staged_seed = shm->staged_seed_bf16;
                int lm_rows = total_rows, mp_rows = total_rows;
                ok = eng.run_mb_mega_verify_mp_worker(
                    bank, batch_b, req_r, shm->emb_bf16_data(), its, ctx_len, tails, want_st && tails,
                    barrier_fn, lm_rows, mp_rows, &tio);
                break;
            }
            case dsv41_mp_cmd::COMMIT_AND_PROPOSE: {
                if (shm->n_commits > 0) {
                    if (eng.dspark_proj_outputs_kv()) {
                        ok = eng.commit_dspark_mtp_kv_batch_local(shm->n_commits, shm->commits);
                    } else {
                        ok = eng.commit_dspark_main_x_batch_mp_worker(
                            shm->n_commits, shm->commits, shm->staged_seed_bf16, shm->mtp_commit_kv, barrier_fn);
                    }
                }
                if (ok && shm->mtp_n_batch == 1) {
                    const int got = eng.propose_dspark_draft_mp_worker(
                        shm->mtp_slots[0], ckpt_idx, shm->mtp_anchors[0], shm->mtp_pos[0], shm->mtp_nmax[0],
                        local_comm, local_sched, shm->mtp_lb[0], shm->mtp_best[0], barrier_fn, shm->mtp_drafts[0],
                        shm->mtp_beam_shm, shm->mtp_allow_t6 != 0);
                    if (rank == 0) shm->mtp_got[0] = got;
                } else if (ok && shm->mtp_n_batch >= 2) {
                    ok = eng.propose_dspark_draft_batch_2pass_mp_worker(
                        shm->mtp_n_batch, shm->mtp_slots, ckpt_idx, shm->mtp_anchors, shm->mtp_pos, shm->mtp_nmax,
                        local_comm, local_sched, shm->mtp_lb, shm->mtp_best, barrier_fn, shm->mtp_drafts, shm->mtp_got);
                }
                break;
            }
            case dsv41_mp_cmd::RESET_SLOT:
                if (shm->arg_i1 >= 0) eng.reset_dspark_window_kv(shm->arg_i0, shm->arg_i1);
                if (shm->arg_b0 != 0) eng.reset_slot_carry(shm->arg_i0);
                break;
            case dsv41_mp_cmd::DUMP_SLOT_KV_CHUNK:
                if (rank == 0) {
                    bool cv = false; int cc = -1;
                    ok = eng.dump_slot_kv_chunk(shm->arg_i0, shm->arg_i1, shm->state_src_rows,
                                                (size_t) shm->state_byte_off, shm->emb_bf16_data(),
                                                (size_t) shm->state_nbytes, &cv, &cc);
                    shm->arg_i3 = cv ? 1 : 0; shm->arg_i4 = cc;
                }
                break;
            case dsv41_mp_cmd::LOAD_SLOT_KV_CHUNK:
                ok = eng.load_slot_kv_chunk(shm->arg_i0, shm->arg_i1, shm->state_src_rows,
                                            (size_t) shm->state_byte_off, shm->emb_bf16_data(),
                                            (size_t) shm->state_nbytes, shm->arg_b0 != 0,
                                            shm->arg_i3 != 0, shm->arg_i4, nullptr);
                break;
            case dsv41_mp_cmd::COPY_SLOT_KV:
                ok = eng.copy_slot_kv(shm->arg_i0, shm->arg_i1, shm->arg_i2, shm->state_src_rows, nullptr);
                break;
            default:
                break;
        }

        if (ok) shm->cmd_ok_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);
        shm->done_mask.fetch_or(1u << (uint32_t) rank, std::memory_order_release);
    }
#endif
}

}  // namespace axera

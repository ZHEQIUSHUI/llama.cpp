#pragma once

#include "dsv41_engine.h"
#include "dsv41_mp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <thread>
#include <fcntl.h>
#include <unistd.h>

namespace axera {

inline std::string join_path(const std::string & a, const std::string & b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a.back() == '/') return a + b;
    return a + "/" + b;
}

inline void * slab_ptr_off(void * base, size_t off) {
    return base ? static_cast<uint8_t *>(base) + off : nullptr;
}

inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// Deterministic 256B-aligned packed layout for all dynamic per-step batched attention/MoE metadata.
// Deduplicates positions/swa_* across ratios {0,1,2} and RoPE cos/sin across ratios {1,2}.
struct dsv41_meta_slab_layout {
    size_t valid_mask      = 0;
    size_t positions       = 0;
    size_t swa_base        = 0;
    size_t swa_write_dest  = 0;
    size_t cos0            = 0;
    size_t sin0            = 0;
    size_t cos12           = 0;
    size_t sin12           = 0;
    size_t main_base[2]       = {};
    size_t valid_lengths[2]   = {};
    size_t block_counts[2]    = {};
    size_t pair_a_idx[2]      = {};
    size_t pair_b_idx[2]      = {};
    size_t main_write_dest[2] = {};
    size_t ccos[2]            = {};
    size_t csin[2]            = {};
    size_t total_bytes        = 0;

    static dsv41_meta_slab_layout make(int rows) {
        dsv41_meta_slab_layout l;
        const size_t t_u8  = align256(std::max<size_t>(1u, (size_t) rows));
        const size_t t_i32 = align256((size_t) std::max(1, rows) * sizeof(int32_t));
        const size_t t_rot = align256((size_t) std::max(1, rows) * 32u * sizeof(float));
        size_t cur = 0;
        auto take = [&](size_t sz) -> size_t {
            const size_t off = cur;
            cur += sz;
            return off;
        };
        l.valid_mask     = take(t_u8);
        l.positions      = take(t_i32);
        l.swa_base       = take(t_i32);
        l.swa_write_dest = take(t_i32);
        l.cos0           = take(t_rot);
        l.sin0           = take(t_rot);
        l.cos12          = take(t_rot);
        l.sin12          = take(t_rot);
        for (int k = 0; k < 2; ++k) {
            l.main_base[k]       = take(t_i32);
            l.valid_lengths[k]   = take(t_i32);
            l.block_counts[k]    = take(t_i32);
            l.pair_a_idx[k]      = take(t_i32);
            l.pair_b_idx[k]      = take(t_i32);
            l.main_write_dest[k] = take(t_i32);
            l.ccos[k]            = take(t_rot);
            l.csin[k]            = take(t_rot);
        }
        l.total_bytes = cur;
        return l;
    }
};

struct dsv41_sb_group_desc {
    int l0;
    int k;
    int tmpl_idx;       // 0=swa2, 1=full_r2, 2=carry_full_r2, 3=reuse3_r2, 4=pub_r3, 5=reidx_r3, 6=reidx_r3_tap
    int carry_tmpl_idx; // -1 if none
};

static constexpr dsv41_sb_group_desc kDsv41SbGroups[12] = {
    {  0, 2, 0, -1 },
    {  2, 3, 1,  2 },
    {  5, 3, 3, -1 },
    {  8, 3, 1,  2 },
    { 11, 3, 3, -1 },
    { 14, 3, 1,  2 },
    { 17, 3, 3, -1 },
    { 20, 4, 4, -1 },
    { 24, 4, 5, -1 },
    { 28, 4, 5, -1 },
    { 32, 4, 5, -1 },
    { 36, 4, 6, -1 },
};

inline int dsv41_find_sb_group(int layer, int & out_idx_in_group) {
    for (int g = 0; g < 12; ++g) {
        if (layer >= kDsv41SbGroups[g].l0 && layer < kDsv41SbGroups[g].l0 + kDsv41SbGroups[g].k) {
            out_idx_in_group = layer - kDsv41SbGroups[g].l0;
            return g;
        }
    }
    out_idx_in_group = 0;
    return -1;
}

inline bool dsv41_is_src_only_attn_w(const std::string & wn) {
    return wn == "wc" || wn == "sc" || wn == "wg" || wn == "sg" || wn == "nc" ||
           wn == "wk" || wn == "sk" || wn == "nk" || wn == "wi" || wn == "si" ||
           wn == "wh" || wn == "sh";
}

inline bool dsv41_is_tp4_attn_w(const std::string & wn) {
    return wn == "sink" || wn == "wqb" || wn == "sqb" || wn == "woa" ||
           wn == "soa"  || wn == "wob" || wn == "sob";
}

// Deterministic 256B-aligned packed layout for dynamic DSpark MTP inputs (1 async DMA H2D/step).
// Stages 0..2 of window_kv and window_valid are packed contiguously (zero inter-stage gap) so
// window_kv[0] / window_valid[0] alias directly to [3, ...] banks for mtp_3l_super!
struct dsv41_mtp_input_slab_layout {
    size_t residual = 0;
    size_t valid_mask = 0;
    size_t cos = 0;
    size_t sin = 0;
    size_t window_kv[DSV41_DSPARK_MTP_STAGES]    = {};
    size_t window_valid[DSV41_DSPARK_MTP_STAGES] = {};
    size_t total_bytes = 0;

    static dsv41_mtp_input_slab_layout make(int rows, int max_seqs, int hidden) {
        dsv41_mtp_input_slab_layout l;
        const size_t res_b     = align256((size_t) rows * DSV41_HC_STREAMS * (size_t) hidden * sizeof(uint16_t));
        const size_t vm_b      = align256(std::max<size_t>(1u, (size_t) rows));
        const size_t rot_b     = align256((size_t) rows * 32u * sizeof(float));
        const size_t wkv_raw   = (size_t) max_seqs * (size_t) DSV41_DSPARK_WIN_SIZE * 512u * sizeof(uint16_t);
        const size_t wval_raw  = (size_t) max_seqs * (size_t) DSV41_DSPARK_WIN_SIZE;
        size_t cur = 0;
        auto take = [&](size_t sz) -> size_t {
            const size_t off = cur;
            cur += sz;
            return off;
        };
        l.residual   = take(res_b);
        l.valid_mask = take(vm_b);
        l.cos        = take(rot_b);
        l.sin        = take(rot_b);
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            l.window_kv[st] = take(wkv_raw);
        }
        cur = align256(cur);
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            l.window_valid[st] = take(wval_raw);
        }
        cur = align256(cur);
        l.total_bytes = cur;
        return l;
    }
};

}  // namespace axera

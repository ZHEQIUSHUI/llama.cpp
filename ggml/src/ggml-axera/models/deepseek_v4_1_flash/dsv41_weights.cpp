// Zero-mmap positional safetensors index & Official ModelOpt NVFP4 + 3L MTP weight loader.
#include "dsv41_internal.h"
#include <thread>
#if !defined(_WIN32)
#include <dirent.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace axera {

bool dsv41_pread_file_slice(const std::string & path, uint64_t offset, void * dst, size_t bytes) {
    if (!dst || bytes == 0) return true;
#if defined(_WIN32)
    std::ifstream in(path, std::ios::binary);
    if (!in.good()) return false;
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    return static_cast<bool>(in.read(static_cast<char *>(dst), static_cast<std::streamsize>(bytes)));
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t    got = 0;
    while (got < bytes) {
        const ssize_t n = ::pread(fd, out + got, bytes - got, static_cast<off_t>(offset + got));
        if (n <= 0) { ::close(fd); return false; }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
#endif
}

namespace {

bool st_parse_uint64_after(const std::string & s, size_t start, size_t limit, uint64_t & out, size_t & next_pos) {
    size_t p = start;
    while (p < limit && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r' || s[p] == ':' || s[p] == ',' || s[p] == '[')) {
        ++p;
    }
    if (p >= limit || s[p] < '0' || s[p] > '9') return false;
    uint64_t v = 0;
    while (p < limit && s[p] >= '0' && s[p] <= '9') {
        v = v * 10u + static_cast<uint64_t>(s[p] - '0');
        ++p;
    }
    out      = v;
    next_pos = p;
    return true;
}

bool pread_fd_exact(int fd, uint64_t offset, void * dst, size_t bytes) {
    if (fd < 0 || !dst) return false;
    if (bytes == 0) return true;
#if defined(_WIN32)
    (void) fd; (void) offset;
    return false;
#else
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t    got = 0;
    while (got < bytes) {
        const ssize_t n = ::pread(fd, out + got, bytes - got, static_cast<off_t>(offset + got));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
#endif
}

std::vector<uint16_t> f32_to_bf16_vec(const float * src, size_t n) {
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &src[i], sizeof(u));
        out[i] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    return out;
}

std::vector<uint8_t> expand_e8m0_block32(const uint8_t * src, int64_t rows, int64_t g32, int64_t srows) {
    std::vector<uint8_t> sc((size_t) rows * (size_t) g32, 127u);
    if (srows == rows) {
        std::memcpy(sc.data(), src, sc.size());
    } else {
        const int64_t rb = std::max<int64_t>(1, rows / std::max<int64_t>(1, srows));
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t sr = std::min<int64_t>(srows - 1, r / rb);
            std::memcpy(sc.data() + (size_t) r * (size_t) g32, src + (size_t) sr * (size_t) g32, (size_t) g32);
        }
    }
    return sc;
}

int64_t k_tile_size(int64_t width, int64_t max_tile) {
    const int64_t lim = (std::min(width, max_tile) / 32) * 32;
    for (int64_t t = lim; t >= 32; t -= 32) {
        if ((width % t) == 0) return t;
    }
    return std::min(width, (int64_t) 32);
}

struct host_blob {
    std::string          io_name;
    std::vector<uint8_t> data;
};

void tile_decode_pair(std::vector<host_blob> & blobs, const std::string & w_io, const std::string & s_io,
                      int64_t rows, int64_t cols, int64_t max_tile, bool is_q4, int64_t grp) {
    if (blobs.size() < 2) return;
    auto & wb = blobs[blobs.size() - 2];
    auto & sb = blobs[blobs.size() - 1];
    if (wb.io_name != w_io || sb.io_name != s_io) return;
    const int64_t tile   = k_tile_size(cols, max_tile);
    const int64_t blocks = cols / tile;
    if (blocks <= 1) return;
    const int64_t w_inner = is_q4 ? (tile / 2) : tile;
    const int64_t w_row   = is_q4 ? (cols / 2) : cols;
    const int64_t s_inner = tile / grp;
    const int64_t s_row   = cols / grp;
    std::vector<uint8_t> wt(wb.data.size()), st(sb.data.size());
    for (int64_t b = 0; b < blocks; ++b) {
        for (int64_t r = 0; r < rows; ++r) {
            std::memcpy(wt.data() + ((size_t) b * (size_t) rows + (size_t) r) * (size_t) w_inner,
                        wb.data.data() + (size_t) r * (size_t) w_row + (size_t) b * (size_t) w_inner, (size_t) w_inner);
            std::memcpy(st.data() + ((size_t) b * (size_t) rows + (size_t) r) * (size_t) s_inner,
                        sb.data.data() + (size_t) r * (size_t) s_row + (size_t) b * (size_t) s_inner, (size_t) s_inner);
        }
    }
    wb.data = std::move(wt);
    sb.data = std::move(st);
}

std::string map_bank_wname(const std::string & wn, const char * pfx) {
    if (wn == "hc" || wn == "hc_scale" || wn == "base" || wn == "gain" || wn == "norm") {
        return std::string(pfx) + wn + "_b";
    }
    return wn + "_b";
}

}  // namespace

void dsv41_safetensors_index::clear() {
#if !defined(_WIN32)
    if (embed_mmap_ptr_ && embed_mmap_len_ > 0) {
        ::munmap(embed_mmap_ptr_, embed_mmap_len_);
    }
    embed_mmap_ptr_ = nullptr;
    embed_mmap_len_ = 0;
    embed_mmap_off_ = 0;
    embed_mmap_name_.clear();
    for (int fd : open_fds_) {
        if (fd >= 0) ::close(fd);
    }
#endif
    open_fds_.clear();
    tensors_.clear();
}

bool dsv41_safetensors_index::parse_safetensors_header(const std::string & file_path) {
    std::ifstream in(file_path, std::ios::binary);
    if (!in.good()) return false;
    uint64_t hlen = 0;
    if (!in.read(reinterpret_cast<char *>(&hlen), sizeof(hlen)) || hlen == 0 || hlen > (64u << 20)) return false;
    std::string hdr(static_cast<size_t>(hlen), '\0');
    if (!in.read(hdr.data(), static_cast<std::streamsize>(hlen))) return false;
    int cached_fd = -1;
#if !defined(_WIN32)
    cached_fd = ::open(file_path.c_str(), O_RDONLY);
    if (cached_fd >= 0) open_fds_.push_back(cached_fd);
#endif
    const uint64_t data_base = 8u + hlen;
    size_t         pos       = 0;
    const size_t   n         = hdr.size();
    while (pos < n) {
        const size_t q0 = hdr.find('"', pos);
        if (q0 == std::string::npos) break;
        const size_t q1 = hdr.find('"', q0 + 1);
        if (q1 == std::string::npos) break;
        const std::string key = hdr.substr(q0 + 1, q1 - q0 - 1);
        size_t            c   = q1 + 1;
        while (c < n && (hdr[c] == ' ' || hdr[c] == '\t' || hdr[c] == '\n' || hdr[c] == '\r')) ++c;
        if (c >= n || hdr[c] != ':') { pos = q1 + 1; continue; }
        ++c;
        while (c < n && (hdr[c] == ' ' || hdr[c] == '\t' || hdr[c] == '\n' || hdr[c] == '\r')) ++c;
        if (c >= n || hdr[c] != '{') { pos = q1 + 1; continue; }
        int    depth = 0;
        size_t obj_e = c;
        for (; obj_e < n; ++obj_e) {
            if (hdr[obj_e] == '{') ++depth;
            else if (hdr[obj_e] == '}') {
                --depth;
                if (depth == 0) { ++obj_e; break; }
            }
        }
        if (depth != 0) break;
        if (key != "__metadata__") {
            dsv41_st_tensor_loc loc;
            loc.file_path = file_path;
            loc.fd        = cached_fd;
            const size_t dp = hdr.find("\"dtype\"", c);
            if (dp != std::string::npos && dp < obj_e) {
                const size_t dq0 = hdr.find('"', dp + 7);
                const size_t dq1 = (dq0 != std::string::npos && dq0 < obj_e) ? hdr.find('"', dq0 + 1) : std::string::npos;
                if (dq1 != std::string::npos && dq1 < obj_e) loc.dtype = hdr.substr(dq0 + 1, dq1 - dq0 - 1);
            }
            const size_t sp = hdr.find("\"shape\"", c);
            if (sp != std::string::npos && sp < obj_e) {
                const size_t sb = hdr.find('[', sp);
                const size_t se = (sb != std::string::npos && sb < obj_e) ? hdr.find(']', sb) : std::string::npos;
                if (se != std::string::npos && se < obj_e) {
                    size_t   p = sb + 1;
                    uint64_t v = 0;
                    while (st_parse_uint64_after(hdr, p, se, v, p)) loc.shape.push_back(static_cast<int64_t>(v));
                }
            }
            const size_t op = hdr.find("\"data_offsets\"", c);
            if (op != std::string::npos && op < obj_e) {
                const size_t ob = hdr.find('[', op);
                const size_t oe = (ob != std::string::npos && ob < obj_e) ? hdr.find(']', ob) : std::string::npos;
                if (oe != std::string::npos && oe < obj_e) {
                    size_t   p = ob + 1;
                    uint64_t b0 = 0, b1 = 0;
                    if (st_parse_uint64_after(hdr, p, oe, b0, p) && st_parse_uint64_after(hdr, p, oe, b1, p) && b1 >= b0) {
                        loc.data_offset = data_base + b0;
                        loc.nbytes      = b1 - b0;
                        tensors_[key]   = std::move(loc);
                    }
                }
            }
        }
        pos = obj_e;
    }
    return true;
}

bool dsv41_safetensors_index::load_dir(const std::string & checkpoint_dir) {
    clear();
    std::vector<std::string> files;
#if !defined(_WIN32)
    DIR * dp = ::opendir(checkpoint_dir.c_str());
    if (!dp) return false;
    while (struct dirent * ent = ::readdir(dp)) {
        const std::string name = ent->d_name;
        if (name.size() > 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0) {
            files.push_back(join_path(checkpoint_dir, name));
        }
    }
    ::closedir(dp);
#else
    (void) checkpoint_dir;
    return false;
#endif
    std::sort(files.begin(), files.end());
    for (const auto & f : files) parse_safetensors_header(f);
    return !tensors_.empty();
}

const dsv41_st_tensor_loc * dsv41_safetensors_index::find(const std::string & name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool dsv41_safetensors_index::pread_tensor(const std::string & name, void * dst, size_t bytes, uint64_t rel_offset) const {
    const auto * loc = find(name);
    if (!loc || rel_offset + bytes > loc->nbytes) return false;
    if (loc->fd >= 0) return pread_fd_exact(loc->fd, loc->data_offset + rel_offset, dst, bytes);
    return dsv41_pread_file_slice(loc->file_path, loc->data_offset + rel_offset, dst, bytes);
}

namespace {

void copy_mmap_embedding_rows(const uint8_t * base, const int32_t * token_ids,
                              int n_tokens, int hidden, int64_t vocab, uint16_t * out_bf16) {
    const size_t  row_bytes = (size_t) hidden * sizeof(uint16_t);
    const int64_t v_max     = std::max<int64_t>(0, vocab - 1);
    const int     n_thr     = (n_tokens >= 512) ? std::min(8, n_tokens / 128) : 1;
    auto copy_range = [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            const int64_t tid = std::clamp<int64_t>(token_ids[t], 0, v_max);
            std::memcpy(out_bf16 + (size_t) t * (size_t) hidden, base + (size_t) tid * row_bytes, row_bytes);
        }
    };
    if (n_thr <= 1) {
        copy_range(0, n_tokens);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t) n_thr - 1u);
    const int chunk = (n_tokens + n_thr - 1) / n_thr;
    for (int wi = 1; wi < n_thr; ++wi) {
        const int s0 = wi * chunk;
        const int s1 = std::min(n_tokens, s0 + chunk);
        if (s0 < s1) workers.emplace_back(copy_range, s0, s1);
    }
    copy_range(0, std::min(n_tokens, chunk));
    for (auto & th : workers) th.join();
}

}  // namespace

bool dsv41_safetensors_index::ensure_embed_mmap(const std::string &         embed_name,
                                                const dsv41_st_tensor_loc & loc) const {
#if !defined(_WIN32)
    if (embed_mmap_ptr_ && embed_mmap_name_ == embed_name) return true;
    if (embed_mmap_ptr_ && embed_mmap_len_ > 0) {
        ::munmap(embed_mmap_ptr_, embed_mmap_len_);
        embed_mmap_ptr_ = nullptr;
        embed_mmap_len_ = 0;
    }
    const size_t pg       = (size_t) std::max<long>(4096L, ::sysconf(_SC_PAGESIZE));
    const size_t map_base = (size_t) (loc.data_offset / pg) * pg;
    const size_t delta    = (size_t) (loc.data_offset - map_base);
    const size_t map_len  = delta + (size_t) loc.nbytes;
    void *       mp       = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, loc.fd, (off_t) map_base);
    if (mp == MAP_FAILED) return false;
    embed_mmap_ptr_  = mp;
    embed_mmap_len_  = map_len;
    embed_mmap_off_  = delta;
    embed_mmap_name_ = embed_name;
    return true;
#else
    (void) embed_name;
    (void) loc;
    return false;
#endif
}

bool dsv41_safetensors_index::pread_embedding_rows_bf16(const std::string & embed_name,
                                                        const int32_t *     token_ids,
                                                        int                 n_tokens,
                                                        int                 hidden,
                                                        uint16_t *          out_bf16) const {
    const auto * loc = find(embed_name);
    if (!loc || !token_ids || !out_bf16 || n_tokens <= 0 || hidden <= 0 || loc->shape.size() < 2) return false;
    const int64_t vocab     = loc->shape[0];
    const size_t  row_bytes = (size_t) hidden * sizeof(uint16_t);
#if !defined(_WIN32)
    if (loc->fd >= 0 && ensure_embed_mmap(embed_name, *loc)) {
        const uint8_t * base = static_cast<const uint8_t *>(embed_mmap_ptr_) + embed_mmap_off_;
        copy_mmap_embedding_rows(base, token_ids, n_tokens, hidden, vocab, out_bf16);
        return true;
    }
#endif
    for (int t = 0; t < n_tokens; ++t) {
        const int64_t tid = std::clamp<int64_t>(token_ids[t], 0, std::max<int64_t>(0, vocab - 1));
        if (!pread_tensor(embed_name, out_bf16 + (size_t) t * (size_t) hidden, row_bytes, (uint64_t) tid * row_bytes)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Official ModelOpt NVFP4 Backbone + MXFP8 LM-Head + 3L MTP Weight Loader
// ============================================================================

bool dsv41_rank_engine::load_checkpoint_weights(const dsv41_safetensors_index & idx, bool force_in_sim) {
    if (mp_active()) return mp_->load_checkpoint_weights();
    if (!ready_) return false;
    if (rt_.kind() == mc_backend_kind::HOST_SIM && !force_in_sim) return true;
    if (!idx.loaded()) return false;

    const auto t_start     = std::chrono::steady_clock::now();
    auto       elapsed_sec = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    };
    constexpr int64_t kScaleGrp = 16;  // Official ModelOpt NVFP4 group size
    bool backbone_nvfp4 = (cfg_.precision == dsv41_weight_precision::NVFP4);
    if (!resolved_.empty()) {
        const auto & rk0 = resolved_[0];
        const mc_kernel_handle * k_probe = rk0.sp4_attn_rep[0];
        for (int b = 0; !k_probe && b < DSV41_NUM_BUCKETS; ++b) {
            if (rk0.attn_batched_bucket[(size_t) b][0]) k_probe = rk0.attn_batched_bucket[(size_t) b][0];
            else if (rk0.sb_bucket[(size_t) b][0]) k_probe = rk0.sb_bucket[(size_t) b][0];
        }
        if (k_probe) {
            for (size_t i = 0; i < k_probe->input_names.size() && i < k_probe->input_bytes.size(); ++i) {
                if (k_probe->input_names[i] == "wqa") {
                    backbone_nvfp4 = (k_probe->input_bytes[i] == 1280u * 2560u);
                    break;
                }
                if (k_probe->input_names[i] == "wqa_b") {
                    backbone_nvfp4 = (k_probe->input_bytes[i] == 3u * 1280u * 2560u);
                    break;
                }
            }
        }
    }
    const int64_t dense_grp   = backbone_nvfp4 ? kScaleGrp : 32;
    const int64_t exp_grp     = backbone_nvfp4 ? kScaleGrp : 32;
    const bool use_mxfp8_head = using_mxfp8_lm_head(0);
    const int  world          = cfg_.world;
    const int  sh_w           = shard_world();
    const int  n_experts_tot  = 384;
    const int  vocab_shard    = (cfg_.vocab_size + std::max(1, sh_w) - 1) / std::max(1, sh_w);
    const int  n_threads      = dsv41_load_threads();
    const bool verbose        = (rt_.kind() == mc_backend_kind::AXCL);

    if (verbose) {
        std::fprintf(stderr, "[dsv41] loading weights (world=%d, precision=%s, lm_head=%s, threads=%d)...\n",
                     world, backbone_nvfp4 ? "nvfp4" : "native", use_mxfp8_head ? "mxfp8" : "bf16", n_threads);
        std::fflush(stderr);
    }
    for (int r = 0; r < world; ++r) weights_[(size_t) r].free_all(rt_);

    auto upload_raw = [&](int r, std::map<std::string, mc_buffer> & dst_map,
                          const std::string & io_name, const void * host_ptr, size_t nbytes) -> bool {
        if (!host_ptr || nbytes == 0) return false;
        auto & rw = weights_[(size_t) r];

        auto upload_into_bank = [&](std::map<std::string, mc_buffer> & bank_map,
                                    const std::string & bank_key, int slice_idx, int slice_cnt) -> bool {
            auto it = bank_map.find(bank_key);
            if (it == bank_map.end()) {
                mc_buffer bk = rt_.alloc(r, (size_t) slice_cnt * nbytes);
                if (!bk.ptr) return false;
                it = bank_map.emplace(bank_key, bk).first;
            }
            uint8_t * dst_p = static_cast<uint8_t *>(it->second.ptr) + (size_t) slice_idx * nbytes;
            if (!rt_.memcpy_h2d(r, dst_p, host_ptr, nbytes, false)) return false;
            if (slice_idx > 0 && (nbytes % 256u) != 0u) {
                mc_buffer mb = rt_.alloc(r, nbytes);
                if (!mb.ptr || !rt_.memcpy_h2d(r, mb.ptr, host_ptr, nbytes, false)) { rt_.free(mb); return false; }
                dst_map[io_name] = mb;
                return true;
            }
            dst_map[io_name] = { r, dst_p, nbytes };
            rw.bank_aliases.insert(dst_p);
            return true;
        };

        // Route 3L MTP & 40L Super-Block weights directly into contiguous hardware banks.
        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            if (&dst_map == &rw.mtp_attn[(size_t) st]) {
                return upload_into_bank(rw.mtp_super_banks, map_bank_wname(io_name, "a_"), st, DSV41_DSPARK_MTP_STAGES);
            }
            if (&dst_map == &rw.mtp_moe[(size_t) st]) {
                return upload_into_bank(rw.mtp_super_banks, map_bank_wname(io_name, "m_"), st, DSV41_DSPARK_MTP_STAGES);
            }
        }
        const bool tp4_active = (attn_need_tp4_ && sh_w > 1);
        for (int l = 0; l < DSV41_LAYERS; ++l) {
            const bool is_a = (&dst_map == &rw.attn[(size_t) l]);
            const bool is_t = (&dst_map == &rw.attn_tp4[(size_t) l]);
            const bool is_m = (&dst_map == &rw.moe[(size_t) l]);
            if (!is_a && !is_t && !is_m) continue;
            if ((is_a || is_t) && dsv41_is_src_only_attn_w(io_name)) break;
            if (is_a && tp4_active && dsv41_is_tp4_attn_w(io_name)) break;
            if (is_t && !tp4_active) break;
            int idx_in = 0;
            const int g = dsv41_find_sb_group(l, idx_in);
            if (g < 0) break;
            const int k = kDsv41SbGroups[g].k;
            if (is_m && io_name == "expert_gate_up") {
                if (k == 4) {
                    const std::string bk = (idx_in < 2) ? "expert_gate_up_b0" : "expert_gate_up_b1";
                    return upload_into_bank(rw.sb_banks[(size_t) g], bk, idx_in < 2 ? idx_in : idx_in - 2, 2);
                }
                return upload_into_bank(rw.sb_banks[(size_t) g], "expert_gate_up_b0", idx_in, k);
            }
            return upload_into_bank(rw.sb_banks[(size_t) g], map_bank_wname(io_name, is_m ? "m_" : "a_"), idx_in, k);
        }

        mc_buffer mb = rt_.alloc(r, nbytes);
        if (!mb.ptr || !rt_.memcpy_h2d(r, mb.ptr, host_ptr, nbytes, false)) { rt_.free(mb); return false; }
        dst_map[io_name] = mb;
        return true;
    };

    auto stage_direct = [&](std::vector<host_blob> & out, const std::string & io_name, const std::string & st_name) -> bool {
        const auto * loc = idx.find(st_name);
        if (!loc || loc->nbytes == 0) return false;
        std::vector<uint8_t> tmp(loc->nbytes);
        if (!idx.pread_tensor(st_name, tmp.data(), tmp.size())) return false;
        out.push_back({ io_name, std::move(tmp) });
        return true;
    };

    auto stage_bf16_cast = [&](std::vector<host_blob> & out, const std::string & io_name, const std::string & st_name) -> bool {
        const auto * loc = idx.find(st_name);
        if (!loc || loc->nbytes == 0) return false;
        if (loc->dtype == "F32") {
            const size_t n = loc->nbytes / sizeof(float);
            std::vector<float> f32(n);
            if (!idx.pread_tensor(st_name, f32.data(), f32.size() * sizeof(float))) return false;
            auto bf16 = f32_to_bf16_vec(f32.data(), n);
            std::vector<uint8_t> raw(n * sizeof(uint16_t));
            std::memcpy(raw.data(), bf16.data(), raw.size());
            out.push_back({ io_name, std::move(raw) });
            return true;
        }
        return stage_direct(out, io_name, st_name);
    };

    // Pack one linear weight tensor into NVFP4-G16 (when pack_nvfp4=true) or MXFP8-G32 (when pack_nvfp4=false).
    auto stage_quant_pair = [&](std::vector<host_blob> & out,
                                const std::string & w_io, const std::string & s_io,
                                const std::string & w_st, const std::string & s_st,
                                bool pack_nvfp4, int64_t decode_tile = 0) -> bool {
        const auto * wloc = idx.find(w_st);
        if (!wloc || wloc->shape.size() < 2) return false;
        // 1. Native ModelOpt NVFP4 (U8 [rows, K/2] + weight_scale F8_E4M3 [rows, K/16] + weight_scale_2 F32)
        if (wloc->dtype == "U8" && pack_nvfp4) {
            const int64_t rows = wloc->shape[0], half_cols = wloc->shape[1], cols = half_cols * 2, g16 = cols / 16;
            const std::string base = (w_st.size() > 7 && w_st.compare(w_st.size() - 7, 7, ".weight") == 0)
                                         ? w_st.substr(0, w_st.size() - 7) : w_st;
            const std::string ws_st = base + ".weight_scale", s2_st = base + ".weight_scale_2";
            const auto * sl_nv = idx.find(ws_st);
            if (rows > 0 && half_cols > 0 && (cols % 32) == 0 && sl_nv && sl_nv->nbytes == (size_t) rows * (size_t) g16) {
                std::vector<uint8_t> q((size_t) rows * (size_t) half_cols), sc_in((size_t) rows * (size_t) g16), sc_out((size_t) rows * (size_t) g16);
                if (!idx.pread_tensor(w_st, q.data(), q.size()) || !idx.pread_tensor(ws_st, sc_in.data(), sc_in.size())) return false;
                float s2 = 1.0f;
                if (idx.find(s2_st)) idx.pread_tensor(s2_st, &s2, sizeof(s2));
                dsv41_nvfp4_rescale_s2_to_fixed64(sc_in.data(), s2, sc_out.data(), rows, g16);
                out.push_back({ w_io, std::move(q) });
                out.push_back({ s_io, std::move(sc_out) });
                if (decode_tile > 0) tile_decode_pair(out, w_io, s_io, rows, cols, decode_tile, true, 16);
                return true;
            }
        }
        const int64_t rows = wloc->shape[0], cols = wloc->shape[1];
        if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return false;
        const int64_t g32 = cols / 32, g16 = cols / 16;
        // 2. BF16 / F32 -> NVFP4-G16 or MXFP8-G32
        if (wloc->dtype == "BF16" || wloc->dtype == "F32") {
            std::vector<uint16_t> bf16((size_t) rows * (size_t) cols);
            if (wloc->dtype == "F32") {
                std::vector<float> f32((size_t) rows * (size_t) cols);
                if (!idx.pread_tensor(w_st, f32.data(), f32.size() * sizeof(float))) return false;
                bf16 = f32_to_bf16_vec(f32.data(), f32.size());
            } else if (!idx.pread_tensor(w_st, bf16.data(), bf16.size() * sizeof(uint16_t))) {
                return false;
            }
            if (pack_nvfp4) {
                std::vector<uint8_t> q((size_t) rows * (size_t) (cols / 2)), sc((size_t) rows * (size_t) g16);
                dsv41_pack_bf16_to_nvfp4_g16(bf16.data(), q.data(), sc.data(), rows, cols);
                out.push_back({ w_io, std::move(q) });
                out.push_back({ s_io, std::move(sc) });
                if (decode_tile > 0) tile_decode_pair(out, w_io, s_io, rows, cols, decode_tile, true, 16);
                return true;
            }
            std::vector<uint8_t> q((size_t) rows * (size_t) cols), sc((size_t) rows * (size_t) g32);
            dsv41_pack_bf16_to_mxfp8_g32(bf16.data(), q.data(), sc.data(), rows, cols);
            out.push_back({ w_io, std::move(q) });
            out.push_back({ s_io, std::move(sc) });
            if (decode_tile > 0) tile_decode_pair(out, w_io, s_io, rows, cols, decode_tile, false, 32);
            return true;
        }
        // 3. MXFP8 (F8_E4M3 + F8_E8M0) -> NVFP4-G16 or direct MXFP8-G32
        const auto * sloc = !s_st.empty() ? idx.find(s_st) : nullptr;
        if (wloc->dtype == "F8_E4M3" && sloc && (sloc->dtype == "F8_E8M0" || sloc->dtype == "U8")) {
            std::vector<uint8_t> fp8((size_t) rows * (size_t) cols), raw_sc(sloc->nbytes);
            if (!idx.pread_tensor(w_st, fp8.data(), fp8.size()) || !idx.pread_tensor(s_st, raw_sc.data(), raw_sc.size())) return false;
            const int64_t srows = (sloc->shape.size() >= 2) ? sloc->shape[0] : std::max<int64_t>(1, rows / 32);
            auto          sc    = expand_e8m0_block32(raw_sc.data(), rows, g32, srows);
            if (!pack_nvfp4) {
                out.push_back({ w_io, std::move(fp8) });
                out.push_back({ s_io, std::move(sc) });
                if (decode_tile > 0) tile_decode_pair(out, w_io, s_io, rows, cols, decode_tile, false, 32);
                return true;
            }
            std::vector<uint8_t> q((size_t) rows * (size_t) (cols / 2)), sc4((size_t) rows * (size_t) g16);
            dsv41_mxfp8_g32_to_nvfp4_g16(fp8.data(), sc.data(), q.data(), sc4.data(), rows, cols);
            out.push_back({ w_io, std::move(q) });
            out.push_back({ s_io, std::move(sc4) });
            if (decode_tile > 0) tile_decode_pair(out, w_io, s_io, rows, cols, decode_tile, true, 16);
            return true;
        }
        return false;
    };

    auto broadcast_blobs = [&](const std::vector<host_blob> & blobs, auto && get_dst_map) {
        if (blobs.empty()) return;
        if (world == 1) {
            rt_.bind_thread(0);
            auto & dm = get_dst_map(0);
            for (const auto & b : blobs) upload_raw(0, dm, b.io_name, b.data.data(), b.data.size());
            return;
        }
        std::vector<std::thread> ths;
        ths.reserve((size_t) world);
        for (int r = 0; r < world; ++r) {
            ths.emplace_back([&, r]() {
                rt_.bind_thread(r);
                auto & dm = get_dst_map(r);
                for (const auto & b : blobs) upload_raw(r, dm, b.io_name, b.data.data(), b.data.size());
            });
        }
        for (auto & th : ths) th.join();
    };

    // ------------------------------------------------------------------------
    // 1. 40-Layer Backbone: Attention (TP4 / Rep) + TP4 Shared Experts + TP4/EP4 NVFP4 Experts
    // ------------------------------------------------------------------------
    struct exp_stage_buf { std::vector<uint8_t> gu_q, gu_s, dn_q, dn_s; };
    exp_stage_buf exp_bufs[2];

    int moe_tp = 1;  // Pure EP4 default (current optimal); env override allowed for 1/2/4
    if (const char * tp_env = std::getenv("GGML_AXERA_DSV41_MOE_TP")) {
        const int v = std::atoi(tp_env);
        if ((v == 1 || v == 2 || v == 4) && v <= sh_w) moe_tp = v;
    }
    if (moe_tp > sh_w) moe_tp = std::max(1, sh_w);
    moe_tp4_primary_ = (moe_tp == 4);

    for (int l = 0; l < DSV41_LAYERS; ++l) {
        const std::string p    = "layers." + std::to_string(l) + ".";
        const auto        spec = dsv41_describe_layer(l);
        const bool        need_tp4 = (attn_need_tp4_ && sh_w > 1);
        const bool        need_rep = (attn_need_rep_ || !need_tp4);
        const int64_t     non_swa_tile = (spec.mode != dsv41_layer_mode::SWA) ? (backbone_nvfp4 ? 1024 : 512) : 0;

        // 1a. Attention weights (NVFP4-G16 or Native MXFP8-G32)
        std::vector<host_blob> attn_blobs;
        attn_blobs.reserve(24);
        stage_direct(attn_blobs, "norm", p + "attn_norm.weight");
        stage_direct(attn_blobs, "nq",   p + "attn.q_norm.weight");
        stage_direct(attn_blobs, "nkv",  p + "attn.kv_norm.weight");
        if (need_rep) stage_direct(attn_blobs, "sink", p + "attn.attn_sink");
        stage_direct(attn_blobs, "base", p + "hc_attn_base");
        stage_direct(attn_blobs, "gain", p + "hc_attn_scale");
        stage_bf16_cast(attn_blobs, "hc", p + "hc_attn_fn");
        stage_quant_pair(attn_blobs, "wqa", "sqa", p + "attn.wq_a.weight", p + "attn.wq_a.scale", backbone_nvfp4);
        stage_quant_pair(attn_blobs, "wkv", "skv", p + "attn.wkv.weight",  p + "attn.wkv.scale",  backbone_nvfp4);
        if (need_rep) {
            stage_quant_pair(attn_blobs, "wqb", "sqb", p + "attn.wq_b.weight", p + "attn.wq_b.scale", backbone_nvfp4, non_swa_tile);
            stage_quant_pair(attn_blobs, "woa", "soa", p + "attn.wo_a.weight", p + "attn.wo_a.scale", backbone_nvfp4);
            stage_quant_pair(attn_blobs, "wob", "sob", p + "attn.wo_b.weight", p + "attn.wo_b.scale", backbone_nvfp4, non_swa_tile);
        }
        if (need_tp4) {
            std::vector<host_blob> full_sink, full_wqb, full_woa, full_wob;
            stage_direct(full_sink, "sink", p + "attn.attn_sink");
            stage_quant_pair(full_wqb, "wqb", "sqb", p + "attn.wq_b.weight", p + "attn.wq_b.scale", backbone_nvfp4, 0);
            stage_quant_pair(full_woa, "woa", "soa", p + "attn.wo_a.weight", p + "attn.wo_a.scale", backbone_nvfp4, 0);
            stage_quant_pair(full_wob, "wob", "sob", p + "attn.wo_b.weight", p + "attn.wo_b.scale", backbone_nvfp4, 0);
            const auto * l_wqb = idx.find(p + "attn.wq_b.weight");
            const auto * l_wob = idx.find(p + "attn.wo_b.weight");
            std::vector<std::thread> ths;
            ths.reserve((size_t) world);
            for (int r = 0; r < world; ++r) {
                ths.emplace_back([&, r]() {
                    rt_.bind_thread(r);
                    const int gr = shard_rank(r);
                    auto &    dm = weights_[(size_t) r].attn_tp4[l];
                    if (!full_sink.empty()) {
                        const size_t sb = full_sink[0].data.size() / (size_t) sh_w;
                        upload_raw(r, dm, "sink", full_sink[0].data.data() + (size_t) gr * sb, sb);
                    }
                    if (full_wqb.size() == 2 && l_wqb && l_wqb->shape.size() >= 2) {
                        const int64_t r_sh   = l_wqb->shape[0] / sh_w;
                        const int64_t c_full = (l_wqb->dtype == "U8") ? (l_wqb->shape[1] * 2) : l_wqb->shape[1];
                        const size_t  wb_sh  = full_wqb[0].data.size() / (size_t) sh_w;
                        const size_t  sb_sh  = full_wqb[1].data.size() / (size_t) sh_w;
                        std::vector<host_blob> sh(2);
                        sh[0] = { "wqb", { full_wqb[0].data.begin() + (ptrdiff_t) ((size_t) gr * wb_sh),
                                           full_wqb[0].data.begin() + (ptrdiff_t) ((size_t) (gr + 1) * wb_sh) } };
                        sh[1] = { "sqb", { full_wqb[1].data.begin() + (ptrdiff_t) ((size_t) gr * sb_sh),
                                           full_wqb[1].data.begin() + (ptrdiff_t) ((size_t) (gr + 1) * sb_sh) } };
                        if (non_swa_tile > 0) tile_decode_pair(sh, "wqb", "sqb", r_sh, c_full, non_swa_tile, backbone_nvfp4, dense_grp);
                        upload_raw(r, dm, "wqb", sh[0].data.data(), sh[0].data.size());
                        upload_raw(r, dm, "sqb", sh[1].data.data(), sh[1].data.size());
                    }
                    if (full_woa.size() == 2) {
                        const size_t wb_sh = full_woa[0].data.size() / (size_t) sh_w;
                        const size_t sb_sh = full_woa[1].data.size() / (size_t) sh_w;
                        upload_raw(r, dm, "woa", full_woa[0].data.data() + (size_t) gr * wb_sh, wb_sh);
                        upload_raw(r, dm, "soa", full_woa[1].data.data() + (size_t) gr * sb_sh, sb_sh);
                    }
                    if (full_wob.size() == 2 && l_wob && l_wob->shape.size() >= 2) {
                        const int64_t r_full = l_wob->shape[0];
                        const int64_t c_full = (l_wob->dtype == "U8") ? (l_wob->shape[1] * 2) : l_wob->shape[1];
                        const int64_t c_sh   = c_full / sh_w;
                        const size_t  w_row  = backbone_nvfp4 ? (size_t) (c_full / 2) : (size_t) c_full;
                        const size_t  w_sh   = backbone_nvfp4 ? (size_t) (c_sh / 2)   : (size_t) c_sh;
                        const size_t  s_row  = (size_t) (c_full / dense_grp);
                        const size_t  s_sh   = (size_t) (c_sh / dense_grp);
                        std::vector<host_blob> sh(2);
                        sh[0] = { "wob", std::vector<uint8_t>((size_t) r_full * w_sh) };
                        sh[1] = { "sob", std::vector<uint8_t>((size_t) r_full * s_sh) };
                        for (int64_t row = 0; row < r_full; ++row) {
                            std::memcpy(sh[0].data.data() + (size_t) row * w_sh, full_wob[0].data.data() + (size_t) row * w_row + (size_t) gr * w_sh, w_sh);
                            std::memcpy(sh[1].data.data() + (size_t) row * s_sh, full_wob[1].data.data() + (size_t) row * s_row + (size_t) gr * s_sh, s_sh);
                        }
                        if (non_swa_tile > 0) tile_decode_pair(sh, "wob", "sob", r_full, c_sh, non_swa_tile, backbone_nvfp4, dense_grp);
                        upload_raw(r, dm, "wob", sh[0].data.data(), sh[0].data.size());
                        upload_raw(r, dm, "sob", sh[1].data.data(), sh[1].data.size());
                    }
                });
            }
            for (auto & th : ths) th.join();
        }
        if (spec.mode == dsv41_layer_mode::FULL || spec.mode == dsv41_layer_mode::PUBLISH) {
            stage_quant_pair(attn_blobs, "wc", "sc", p + "attn.compressor.wkv.weight", "", backbone_nvfp4);
            stage_direct(attn_blobs, "nc", p + "attn.compressor.norm.weight");
            if (spec.mode == dsv41_layer_mode::FULL) stage_quant_pair(attn_blobs, "wg", "sg", p + "attn.compressor.wgate.weight", "", backbone_nvfp4);
            stage_quant_pair(attn_blobs, "wk", "sk", p + "attn.indexer.wk.weight", "", backbone_nvfp4);
            stage_direct(attn_blobs, "nk", p + "attn.indexer.k_norm.weight");
            const int64_t wi_tile = (!backbone_nvfp4 || spec.mode == dsv41_layer_mode::FULL) ? non_swa_tile : 0;
            stage_quant_pair(attn_blobs, "wi", "si", p + "attn.indexer.wq_b.weight", p + "attn.indexer.wq_b.scale", backbone_nvfp4, wi_tile);
            stage_quant_pair(attn_blobs, "wh", "sh", p + "attn.indexer.weights_proj.weight", "", backbone_nvfp4);
        } else if (spec.mode == dsv41_layer_mode::REINDEX) {
            stage_quant_pair(attn_blobs, "wi", "si", p + "attn.indexer.wq_b.weight", p + "attn.indexer.wq_b.scale", backbone_nvfp4, non_swa_tile);
            stage_quant_pair(attn_blobs, "wh", "sh", p + "attn.indexer.weights_proj.weight", "", backbone_nvfp4);
        }

        // 1b. MoE common + TP4 shared experts (MXFP8 -> NVFP4-G16)
        std::vector<host_blob> moe_common;
        moe_common.reserve(8);
        stage_direct(moe_common, "norm",        p + "ffn_norm.weight");
        stage_direct(moe_common, "base",        p + "hc_ffn_base");
        stage_direct(moe_common, "gain",        p + "hc_ffn_scale");
        stage_direct(moe_common, "router_bf16", p + "ffn.gate.weight");
        stage_direct(moe_common, "bias",        p + "ffn.gate.bias");
        stage_bf16_cast(moe_common, "hc",       p + "hc_ffn_fn");
        broadcast_blobs(attn_blobs, [&](int r) -> auto & { return weights_[(size_t) r].attn[l]; });
        broadcast_blobs(moe_common, [&](int r) -> auto & { return weights_[(size_t) r].moe[l]; });

        if (const auto * sw2 = idx.find(p + "ffn.shared_experts.w2.weight")) {
            const auto * ss2 = idx.find(p + "ffn.shared_experts.w2.scale");
            if (sw2->shape.size() >= 2 && sw2->dtype == "F8_E4M3" && ss2) {
                const int64_t r2 = sw2->shape[0], c2 = sw2->shape[1], g2 = c2 / 32;
                const int64_t sc2 = c2 / std::max(1, sh_w), sg2 = sc2 / 32;
                std::vector<uint8_t> w2_all((size_t) r2 * (size_t) c2), s2_raw(ss2->nbytes);
                idx.pread_tensor(p + "ffn.shared_experts.w2.weight", w2_all.data(), w2_all.size());
                idx.pread_tensor(p + "ffn.shared_experts.w2.scale",  s2_raw.data(), s2_raw.size());
                const int64_t sr2 = (ss2->shape.size() >= 2) ? ss2->shape[0] : std::max<int64_t>(1, r2 / 32);
                auto s2_all = expand_e8m0_block32(s2_raw.data(), r2, g2, sr2);
                for (int r = 0; r < world; ++r) {
                    const int gr = shard_rank(r);
                    std::vector<uint8_t> w2_sh((size_t) r2 * (size_t) sc2), s2_sh((size_t) r2 * (size_t) sg2);
                    for (int64_t row = 0; row < r2; ++row) {
                        std::memcpy(w2_sh.data() + (size_t) row * (size_t) sc2, w2_all.data() + (size_t) row * (size_t) c2 + (size_t) gr * (size_t) sc2, (size_t) sc2);
                        std::memcpy(s2_sh.data() + (size_t) row * (size_t) sg2, s2_all.data() + (size_t) row * (size_t) g2 + (size_t) gr * (size_t) sg2, (size_t) sg2);
                    }
                    rt_.bind_thread(r);
                    if (backbone_nvfp4) {
                        std::vector<uint8_t> w2_q4((size_t) r2 * (size_t) (sc2 / 2)), s2_q4((size_t) r2 * (size_t) (sc2 / kScaleGrp));
                        dsv41_mxfp8_g32_to_nvfp4_g16(w2_sh.data(), s2_sh.data(), w2_q4.data(), s2_q4.data(), r2, sc2);
                        upload_raw(r, weights_[(size_t) r].moe[l], "shared_down",       w2_q4.data(), w2_q4.size());
                        upload_raw(r, weights_[(size_t) r].moe[l], "shared_down_scale", s2_q4.data(), s2_q4.size());
                    } else {
                        upload_raw(r, weights_[(size_t) r].moe[l], "shared_down",       w2_sh.data(), w2_sh.size());
                        upload_raw(r, weights_[(size_t) r].moe[l], "shared_down_scale", s2_sh.data(), s2_sh.size());
                    }
                }
            }
        }
        if (const auto * sw1 = idx.find(p + "ffn.shared_experts.w1.weight")) {
            const auto * sw3 = idx.find(p + "ffn.shared_experts.w3.weight");
            const auto * ss1 = idx.find(p + "ffn.shared_experts.w1.scale");
            const auto * ss3 = idx.find(p + "ffn.shared_experts.w3.scale");
            if (sw3 && ss1 && ss3 && sw1->shape.size() >= 2 && sw1->dtype == "F8_E4M3") {
                const int64_t r1 = sw1->shape[0], c = sw1->shape[1], g32 = c / 32, r_sh = r1 / std::max(1, sh_w);
                const int64_t tile = k_tile_size(c, 1024), blocks = c / tile, c_rows = r_sh / 4;
                std::vector<uint8_t> w1_all((size_t) r1 * (size_t) c), w3_all((size_t) r1 * (size_t) c);
                std::vector<uint8_t> s1_raw(ss1->nbytes), s3_raw(ss3->nbytes);
                idx.pread_tensor(p + "ffn.shared_experts.w1.weight", w1_all.data(), w1_all.size());
                idx.pread_tensor(p + "ffn.shared_experts.w3.weight", w3_all.data(), w3_all.size());
                idx.pread_tensor(p + "ffn.shared_experts.w1.scale",  s1_raw.data(), s1_raw.size());
                idx.pread_tensor(p + "ffn.shared_experts.w3.scale",  s3_raw.data(), s3_raw.size());
                const int64_t sr1 = (ss1->shape.size() >= 2) ? ss1->shape[0] : std::max<int64_t>(1, r1 / 32);
                const int64_t sr3 = (ss3->shape.size() >= 2) ? ss3->shape[0] : std::max<int64_t>(1, r1 / 32);
                auto s1_all = expand_e8m0_block32(s1_raw.data(), r1, g32, sr1);
                auto s3_all = expand_e8m0_block32(s3_raw.data(), r1, g32, sr3);
                std::vector<uint8_t> w1_q4, s1_q4, w3_q4, s3_q4;
                if (backbone_nvfp4) {
                    w1_q4.resize((size_t) r1 * (size_t) (c / 2)); s1_q4.resize((size_t) r1 * (size_t) (c / kScaleGrp));
                    w3_q4.resize((size_t) r1 * (size_t) (c / 2)); s3_q4.resize((size_t) r1 * (size_t) (c / kScaleGrp));
                    dsv41_mxfp8_g32_to_nvfp4_g16(w1_all.data(), s1_all.data(), w1_q4.data(), s1_q4.data(), r1, c);
                    dsv41_mxfp8_g32_to_nvfp4_g16(w3_all.data(), s3_all.data(), w3_q4.data(), s3_q4.data(), r1, c);
                }
                const uint8_t * w1_src = backbone_nvfp4 ? w1_q4.data() : w1_all.data();
                const uint8_t * w3_src = backbone_nvfp4 ? w3_q4.data() : w3_all.data();
                const uint8_t * s1_src = backbone_nvfp4 ? s1_q4.data() : s1_all.data();
                const uint8_t * s3_src = backbone_nvfp4 ? s3_q4.data() : s3_all.data();
                const int64_t   w_str  = backbone_nvfp4 ? (c / 2) : c;
                const int64_t   s_str  = backbone_nvfp4 ? (c / kScaleGrp) : g32;
                const int64_t   w_tile = backbone_nvfp4 ? (tile / 2) : tile;
                const int64_t   s_tile = backbone_nvfp4 ? (tile / kScaleGrp) : (tile / 32);
                for (int r = 0; r < world; ++r) {
                    const int64_t r0 = (int64_t) shard_rank(r) * r_sh;
                    std::vector<uint8_t> pq((size_t) 4 * (size_t) blocks * 2u * (size_t) c_rows * (size_t) w_tile);
                    std::vector<uint8_t> ps((size_t) 4 * (size_t) blocks * 2u * (size_t) c_rows * (size_t) s_tile);
                    for (int64_t core = 0; core < 4; ++core) {
                        for (int64_t b = 0; b < blocks; ++b) {
                            for (int64_t ch = 0; ch < c_rows; ++ch) {
                                const int64_t sr    = r0 + core * c_rows + ch;
                                const size_t  dst_g = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + 0u) * (size_t) c_rows + (size_t) ch;
                                const size_t  dst_u = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + 1u) * (size_t) c_rows + (size_t) ch;
                                std::memcpy(pq.data() + dst_g * (size_t) w_tile, w1_src + (size_t) sr * (size_t) w_str + (size_t) b * (size_t) w_tile, (size_t) w_tile);
                                std::memcpy(pq.data() + dst_u * (size_t) w_tile, w3_src + (size_t) sr * (size_t) w_str + (size_t) b * (size_t) w_tile, (size_t) w_tile);
                                std::memcpy(ps.data() + dst_g * (size_t) s_tile, s1_src + (size_t) sr * (size_t) s_str + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                std::memcpy(ps.data() + dst_u * (size_t) s_tile, s3_src + (size_t) sr * (size_t) s_str + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                            }
                        }
                    }
                    rt_.bind_thread(r);
                    upload_raw(r, weights_[(size_t) r].moe[l], "router_shared_gate_up", pq.data(), pq.size());
                    upload_raw(r, weights_[(size_t) r].moe[l], "router_shared_scale",   ps.data(), ps.size());
                }
            }
        }

        // 1c. TP4/EP4-sharded NVFP4-G16 or Native MXFP4-G32 routed experts (overlapped CPU pack + H2D)
        const auto * probe1 = idx.find(p + "ffn.experts.0.w1.weight");
        const auto * probe2 = idx.find(p + "ffn.experts.0.w2.weight");
        if (probe1 && probe2 && probe1->shape.size() >= 2 && probe2->shape.size() >= 2) {
            const int64_t e1_rows = probe1->shape[0], e1_half = probe1->shape[1], e1_g16 = (e1_half * 2) / exp_grp;
            const int64_t e2_rows = probe2->shape[0], e2_half = probe2->shape[1], e2_g16 = (e2_half * 2) / exp_grp;
            const int     ep_groups   = std::max(1, sh_w / moe_tp);
            const int     n_exp_shard = n_experts_tot / ep_groups;
            const int64_t e1_rows_loc = e1_rows / moe_tp, e2_half_loc = e2_half / moe_tp, e2_g16_loc = e2_g16 / moe_tp;
            if (verbose && l == 0 && shard_rank(0) == 0 && moe_tp > 1) {
                std::fprintf(stderr, "[dsv41] MoE TP=%d x EP=%d ACTIVE (n_exp=%d, inter_loc=%lld)\n",
                             moe_tp, ep_groups, n_exp_shard, (long long) e1_rows_loc);
            }
            const int64_t gu_tile = k_tile_size(e1_half * 2, 1024), gu_blocks = (e1_half * 2) / gu_tile;
            const int64_t gu_w_q = gu_tile / 2, gu_w_s = gu_tile / exp_grp, gu_crows = e1_rows_loc / 4;
            const int64_t dn_tile = k_tile_size(e2_half * 2, 576), dn_blocks = (e2_half_loc * 2) / dn_tile;
            const int64_t dn_w_q = dn_tile / 2, dn_w_s = dn_tile / exp_grp, dn_crows = e2_rows / 4;

            std::thread h2d_thread;
            for (int r = 0; r < world; ++r) {
                const int     ep_rank = shard_rank(r) / moe_tp, tp_rank = shard_rank(r) % moe_tp;
                const int     e_base  = ep_rank * n_exp_shard;
                const int64_t gu_roff = (int64_t) tp_rank * e1_rows_loc, dn_boff = (int64_t) tp_rank * dn_blocks;
                auto &        eb      = exp_bufs[r & 1];
                if (h2d_thread.joinable() && r >= 2) h2d_thread.join();
                eb.gu_q.resize((size_t) n_exp_shard * 2u * (size_t) e1_rows_loc * (size_t) e1_half);
                eb.gu_s.resize((size_t) n_exp_shard * 2u * (size_t) e1_rows_loc * (size_t) e1_g16);
                eb.dn_q.resize((size_t) n_exp_shard * (size_t) e2_rows * (size_t) e2_half_loc);
                eb.dn_s.resize((size_t) n_exp_shard * (size_t) e2_rows * (size_t) e2_g16_loc);

                std::atomic<int> next_e{ 0 };
                auto pack_worker = [&]() {
                    std::vector<uint8_t> sfp8, pin, tmp_q, tmp_s;
                    auto convert_and_store = [&](const std::string & ep, const char * proj, int64_t erows, int64_t ehalf,
                                                 int64_t row_off, int64_t block_off, int64_t blocks, int64_t parts, int64_t part_idx,
                                                 int64_t crows, int64_t w_q, int64_t w_s, uint8_t * bank_q, uint8_t * bank_s) {
                        const int64_t eg16 = (ehalf * 2) / exp_grp;
                        const std::string wn = ep + proj + ".weight", sn = ep + proj + ".weight_scale",
                                          sn_mx = ep + proj + ".scale", s2 = ep + proj + ".weight_scale_2";
                        const auto * wl = idx.find(wn), * sl = idx.find(sn), * sl_mx = idx.find(sn_mx);
                        const bool    sliced_rows = (crows > 0 && (erows % 4) == 0 && blocks >= 1 && (crows * 4) < erows);
                        const int64_t r_cnt = sliced_rows ? (crows * 4) : erows, r_off = sliced_rows ? row_off : 0;
                        tmp_q.resize((size_t) r_cnt * (size_t) ehalf);
                        tmp_s.resize((size_t) r_cnt * (size_t) eg16);
                        if (!backbone_nvfp4) {
                            if (wl && sl_mx && wl->nbytes == (size_t) erows * (size_t) ehalf && sl_mx->nbytes == (size_t) erows * (size_t) eg16) {
                                idx.pread_tensor(wn,    tmp_q.data(), tmp_q.size(), (uint64_t) r_off * (uint64_t) ehalf);
                                idx.pread_tensor(sn_mx, tmp_s.data(), tmp_s.size(), (uint64_t) r_off * (uint64_t) eg16);
                            } else if (wl && sl && wl->nbytes == (size_t) erows * (size_t) ehalf) {
                                float scale2 = 1.0f;
                                if (idx.find(s2)) idx.pread_tensor(s2, &scale2, sizeof(scale2));
                                const int64_t nv_scols = (ehalf * 2) / 16;
                                pin.resize((size_t) r_cnt * (size_t) ehalf);
                                sfp8.resize((size_t) r_cnt * (size_t) nv_scols);
                                idx.pread_tensor(wn, pin.data(),  pin.size(),  (uint64_t) r_off * (uint64_t) ehalf);
                                idx.pread_tensor(sn, sfp8.data(), sfp8.size(), (uint64_t) r_off * (uint64_t) nv_scols);
                                dsv41_nvfp4_g16_to_mxfp4_g32(pin.data(), sfp8.data(), scale2, tmp_q.data(), tmp_s.data(), r_cnt, ehalf, nv_scols);
                            } else {
                                std::memset(tmp_q.data(), 0, tmp_q.size());
                                std::memset(tmp_s.data(), 0, tmp_s.size());
                            }
                        } else if (wl && sl && wl->nbytes == (size_t) erows * (size_t) ehalf && sl->nbytes == (size_t) erows * (size_t) eg16) {
                            float scale2 = 1.0f;
                            if (idx.find(s2)) idx.pread_tensor(s2, &scale2, sizeof(scale2));
                            idx.pread_tensor(wn, tmp_q.data(), tmp_q.size(), (uint64_t) r_off * (uint64_t) ehalf);
                            sfp8.resize((size_t) r_cnt * (size_t) eg16);
                            idx.pread_tensor(sn, sfp8.data(), sfp8.size(), (uint64_t) r_off * (uint64_t) eg16);
                            dsv41_nvfp4_rescale_s2_to_fixed64(sfp8.data(), scale2, tmp_s.data(), r_cnt, eg16);
                        } else if (wl && sl_mx && wl->nbytes == (size_t) erows * (size_t) ehalf && sl_mx->nbytes * 2u == (size_t) erows * (size_t) eg16) {
                            const int64_t mx_scols = (ehalf * 2) / 32;
                            idx.pread_tensor(wn, tmp_q.data(), tmp_q.size(), (uint64_t) r_off * (uint64_t) ehalf);
                            sfp8.resize((size_t) r_cnt * (size_t) mx_scols);
                            idx.pread_tensor(sn_mx, sfp8.data(), sfp8.size(), (uint64_t) r_off * (uint64_t) mx_scols);
                            dsv41_mxfp4_g32_to_nvfp4_g16_scales(sfp8.data(), tmp_s.data(), r_cnt, mx_scols);
                        } else {
                            std::memset(tmp_q.data(), 0, tmp_q.size());
                            std::memset(tmp_s.data(), 0, tmp_s.size());
                        }
                        const int64_t local_row_base = sliced_rows ? 0 : row_off;
                        for (int64_t b = 0; b < blocks; ++b) {
                            const size_t sb = (size_t) (b + block_off);
                            for (int64_t core = 0; core < 4; ++core) {
                                const size_t dst_row0 = (((size_t) b * 4u + (size_t) core) * (size_t) parts + (size_t) part_idx) * (size_t) crows;
                                for (int64_t ch = 0; ch < crows; ++ch) {
                                    const int64_t sr = local_row_base + core * crows + ch;
                                    std::memcpy(bank_q + (dst_row0 + (size_t) ch) * (size_t) w_q, tmp_q.data() + (size_t) sr * (size_t) ehalf + sb * (size_t) w_q, (size_t) w_q);
                                    std::memcpy(bank_s + (dst_row0 + (size_t) ch) * (size_t) w_s, tmp_s.data() + (size_t) sr * (size_t) eg16  + sb * (size_t) w_s, (size_t) w_s);
                                }
                            }
                        }
                    };
                    while (true) {
                        const int le = next_e.fetch_add(1, std::memory_order_relaxed);
                        if (le >= n_exp_shard) break;
                        const std::string ep = p + "ffn.experts." + std::to_string(e_base + le) + ".";
                        const size_t gu_eq = (size_t) le * 2u * (size_t) e1_rows_loc * (size_t) e1_half;
                        const size_t gu_es = (size_t) le * 2u * (size_t) e1_rows_loc * (size_t) e1_g16;
                        const size_t dn_eq = (size_t) le * (size_t) e2_rows * (size_t) e2_half_loc;
                        const size_t dn_es = (size_t) le * (size_t) e2_rows * (size_t) e2_g16_loc;
                        convert_and_store(ep, "w1", e1_rows, e1_half, gu_roff, 0, gu_blocks, 2, 0, gu_crows, gu_w_q, gu_w_s, eb.gu_q.data() + gu_eq, eb.gu_s.data() + gu_es);
                        convert_and_store(ep, "w3", e1_rows, e1_half, gu_roff, 0, gu_blocks, 2, 1, gu_crows, gu_w_q, gu_w_s, eb.gu_q.data() + gu_eq, eb.gu_s.data() + gu_es);
                        convert_and_store(ep, "w2", e2_rows, e2_half, 0, dn_boff, dn_blocks, 1, 0, dn_crows, dn_w_q, dn_w_s, eb.dn_q.data() + dn_eq, eb.dn_s.data() + dn_es);
                    }
                };
                const int p_nt = std::min(n_threads, std::max(1, n_exp_shard));
                std::vector<std::thread> workers;
                for (int t = 1; t < p_nt; ++t) workers.emplace_back(pack_worker);
                pack_worker();
                for (auto & w : workers) w.join();
                if (h2d_thread.joinable()) h2d_thread.join();
                const int slot_idx = r & 1;
                h2d_thread = std::thread([&, r, l, slot_idx]() {
                    rt_.bind_thread(r);
                    auto &       mm = weights_[(size_t) r].moe[l];
                    const auto & b  = exp_bufs[slot_idx];
                    upload_raw(r, mm, "expert_gate_up",       b.gu_q.data(), b.gu_q.size());
                    upload_raw(r, mm, "expert_gate_up_scale", b.gu_s.data(), b.gu_s.size());
                    upload_raw(r, mm, "expert_down",          b.dn_q.data(), b.dn_q.size());
                    upload_raw(r, mm, "expert_down_scale",    b.dn_s.data(), b.dn_s.size());
                });
            }
            if (h2d_thread.joinable()) h2d_thread.join();
        }
        if (verbose && (l == 0 || ((l + 1) % 5) == 0 || l == DSV41_LAYERS - 1)) {
            const double el = elapsed_sec();
            std::fprintf(stderr, "[dsv41] weights loaded layer %d/%d across %d ranks (%.1fs elapsed, %.2fs/layer)\n",
                         l + 1, DSV41_LAYERS, world, el, el / static_cast<double>(l + 1));
            std::fflush(stderr);
        }
    }
    for (int i = 0; i < 2; ++i) { exp_bufs[i] = {}; }

    // ------------------------------------------------------------------------
    // 2. Vocab-sharded LM-Head (MXFP8 or BF16) + DSpark main_proj
    // ------------------------------------------------------------------------
    {
        std::vector<host_blob> lm_norm;
        stage_direct(lm_norm, "norm_weight", "norm.weight");
        broadcast_blobs(lm_norm, [&](int r) -> auto & { return weights_[(size_t) r].lm_head; });
        if (const auto * hloc = idx.find("head.weight"); hloc && hloc->shape.size() >= 2 && hloc->dtype == "BF16") {
            const int64_t tot_v = hloc->shape[0], hdim = hloc->shape[1];
            int64_t       eff_shard = vocab_shard;
            const mc_kernel_handle * lmk = resolve_bucket_lm_head(0, 1);
            if (!lmk) lmk = resolve_bucket_lm_head(0, 8);
            if (lmk && hdim > 0) {
                bool has_sc = false;
                for (const auto & nm : lmk->input_names) if (nm == "head_scale") has_sc = true;
                const size_t eb = has_sc ? 1u : sizeof(uint16_t);
                for (size_t i = 0; i < lmk->input_names.size() && i < lmk->input_bytes.size(); ++i) {
                    if (lmk->input_names[i] == "head_weight" && lmk->input_bytes[i] > 0) {
                        const int64_t nr = static_cast<int64_t>(lmk->input_bytes[i] / ((size_t) hdim * eb));
                        if (nr >= vocab_shard) eff_shard = nr;
                        break;
                    }
                }
            }
            for (int r = 0; r < world; ++r) {
                const int64_t v_off = std::min<int64_t>(tot_v, (int64_t) shard_rank(r) * eff_shard);
                const int64_t v_take = std::min<int64_t>(eff_shard, tot_v - v_off);
                if (v_take <= 0 || hdim <= 0) continue;
                const size_t row_b = (size_t) hdim * sizeof(uint16_t);
                std::vector<uint16_t> shard_bf16((size_t) eff_shard * (size_t) hdim, 0);
                idx.pread_tensor("head.weight", shard_bf16.data(), (size_t) v_take * row_b, (uint64_t) v_off * row_b);
                rt_.bind_thread(r);
                if (use_mxfp8_head && (hdim % 32) == 0) {
                    std::vector<uint8_t> hq((size_t) eff_shard * (size_t) hdim), hs((size_t) eff_shard * (size_t) (hdim / 32));
                    dsv41_pack_bf16_to_mxfp8_g32(shard_bf16.data(), hq.data(), hs.data(), eff_shard, hdim);
                    upload_raw(r, weights_[(size_t) r].lm_head, "head_weight", hq.data(), hq.size());
                    upload_raw(r, weights_[(size_t) r].lm_head, "head_scale",  hs.data(), hs.size());
                } else {
                    upload_raw(r, weights_[(size_t) r].lm_head, "head_weight", shard_bf16.data(), shard_bf16.size() * sizeof(uint16_t));
                }
            }
        }
        std::vector<host_blob> dp_blobs;
        if (!stage_direct(dp_blobs, "norm_w", "mtp.0.main_norm.weight") && !stage_direct(dp_blobs, "norm_w", "mtp.0.hnorm.weight")) {
            stage_direct(dp_blobs, "norm_w", "norm.weight");
        }
        if (!stage_quant_pair(dp_blobs, "w_proj", "s_proj", "mtp.0.main_proj.weight", "mtp.0.main_proj.scale", false)) {
            stage_quant_pair(dp_blobs, "w_proj", "s_proj", "mtp.0.eh_proj.weight", "mtp.0.eh_proj.scale", false);
        }
        broadcast_blobs(dp_blobs, [&](int r) -> auto & { return weights_[(size_t) r].dspark_proj; });
    }

    // ------------------------------------------------------------------------
    // 3. Optional DSpark 3-Layer MTP Super-Graph + Markov Head
    // ------------------------------------------------------------------------
    const bool want_mtp = dsv41_dspark_draft_enabled() &&
                          !resolved_.empty() && resolved_[0].dspark_mtp_3l_super_t5 != nullptr &&
                          idx.find("mtp.0.attn.wq_a.weight") != nullptr;
    if (want_mtp) {
        const auto t_mtp0 = std::chrono::steady_clock::now();
        bool       mtp_ok = true;
        const mc_kernel_handle * k_mtp0 = resolved_[0].dspark_mtp_3l_super_t5;
        bool mtp_nvfp4 = false, mtp_moe_tp4 = false;
        if (k_mtp0) {
            for (size_t i = 0; i < k_mtp0->input_names.size() && i < k_mtp0->input_bytes.size(); ++i) {
                if (k_mtp0->input_names[i] == "wqa_b" && k_mtp0->input_bytes[i] == 3u * 1280u * 2560u) {
                    mtp_nvfp4 = true;
                }
                if (k_mtp0->input_names[i] == "expert_gate_up_scale_b" &&
                    k_mtp0->input_bytes[i] == 3u * 128u * 2u * 576u * 320u) {
                    mtp_moe_tp4 = true;
                }
            }
        }
        const bool skip_host_wkv = dspark_proj_outputs_kv(0);
        if (verbose && shard_rank(0) == 0) {
            std::fprintf(stderr, "[dsv41] DSpark 3L MTP format: attn=%s, moe=%s, commit_kv=%s\n",
                         mtp_nvfp4 ? "nvfp4" : "mxfp8",
                         mtp_moe_tp4 ? "nvfp4-tp4" : "mxfp4-ep4",
                         skip_host_wkv ? "npu-sink" : "cpu-avx2");
            std::fflush(stderr);
        }
        auto dequant_fp8_to_f32 = [&](const std::string & w_key, const std::string & s_key, std::vector<float> & out_f32) -> bool {
            const auto * wl = idx.find(w_key), * sl = idx.find(s_key);
            if (!wl || wl->shape.size() < 2) return false;
            const int64_t rows = wl->shape[0], cols = wl->shape[1];
            out_f32.resize((size_t) rows * (size_t) cols);
            if (wl->dtype == "BF16") {
                std::vector<uint16_t> raw((size_t) rows * (size_t) cols);
                if (!idx.pread_tensor(w_key, raw.data(), raw.size() * sizeof(uint16_t))) return false;
                for (size_t i = 0; i < raw.size(); ++i) out_f32[i] = bf16_to_f32(raw[i]);
                return true;
            }
            if (wl->dtype == "F8_E4M3" && sl && (sl->dtype == "F8_E8M0" || sl->dtype == "U8")) {
                std::vector<uint8_t> w_raw((size_t) rows * (size_t) cols), s_raw(sl->nbytes);
                if (!idx.pread_tensor(w_key, w_raw.data(), w_raw.size()) || !idx.pread_tensor(s_key, s_raw.data(), s_raw.size())) return false;
                const int64_t g32 = cols / 32, srows = (sl->shape.size() >= 2) ? sl->shape[0] : std::max<int64_t>(1, rows / 32);
                auto          s_exp = expand_e8m0_block32(s_raw.data(), rows, g32, srows);
                float f8_lut[256];
                for (int b = 0; b < 256; ++b) {
                    const uint32_t sgn = ((uint32_t) b >> 7) & 1u, exp = ((uint32_t) b >> 3) & 0xFu, man = (uint32_t) b & 0x7u;
                    float v = (exp == 0) ? std::ldexp((float) man, -9) : (!(exp == 15 && man == 7) ? std::ldexp(1.0f + (float) man / 8.0f, (int) exp - 7) : 0.0f);
                    f8_lut[b] = sgn ? -v : v;
                }
                for (int64_t r = 0; r < rows; ++r) {
                    for (int64_t g = 0; g < g32; ++g) {
                        const uint32_t sb = (uint32_t) s_exp[(size_t) r * (size_t) g32 + (size_t) g] << 23;
                        float sc = 0.0f;
                        std::memcpy(&sc, &sb, sizeof(sc));
                        const uint8_t * wp = w_raw.data() + (size_t) r * (size_t) cols + (size_t) g * 32u;
                        float *         op = out_f32.data() + (size_t) r * (size_t) cols + (size_t) g * 32u;
                        for (int k = 0; k < 32; ++k) op[k] = f8_lut[wp[k]] * sc;
                    }
                }
                return true;
            }
            return false;
        };

        for (int st = 0; st < DSV41_DSPARK_MTP_STAGES; ++st) {
            const std::string p = "mtp." + std::to_string(st) + ".";
            const bool tp4_mtp = (mtp_attn_tp4_ && sh_w > 1);
            std::vector<host_blob> ma_blobs, mm_blobs;
            stage_direct(ma_blobs, "norm", p + "attn_norm.weight");
            stage_direct(ma_blobs, "nq",   p + "attn.q_norm.weight");
            stage_direct(ma_blobs, "nkv",  p + "attn.kv_norm.weight");
            if (!tp4_mtp) stage_direct(ma_blobs, "sink", p + "attn.attn_sink");
            stage_direct(ma_blobs, "base", p + "hc_attn_base");
            stage_direct(ma_blobs, "gain", p + "hc_attn_scale");
            stage_bf16_cast(ma_blobs, "hc", p + "hc_attn_fn");
            stage_quant_pair(ma_blobs, "wqa", "sqa", p + "attn.wq_a.weight", p + "attn.wq_a.scale", mtp_nvfp4);
            stage_quant_pair(ma_blobs, "wkv", "skv", p + "attn.wkv.weight",  p + "attn.wkv.scale",  mtp_nvfp4);
            if (!tp4_mtp) {
                stage_quant_pair(ma_blobs, "wqb", "sqb", p + "attn.wq_b.weight", p + "attn.wq_b.scale", mtp_nvfp4);
                stage_quant_pair(ma_blobs, "woa", "soa", p + "attn.wo_a.weight", p + "attn.wo_a.scale", mtp_nvfp4);
                stage_quant_pair(ma_blobs, "wob", "sob", p + "attn.wo_b.weight", p + "attn.wo_b.scale", mtp_nvfp4);
            } else {
                std::vector<host_blob> full_sink, full_wqb, full_woa, full_wob;
                stage_direct(full_sink, "sink", p + "attn.attn_sink");
                stage_quant_pair(full_wqb, "wqb", "sqb", p + "attn.wq_b.weight", p + "attn.wq_b.scale", mtp_nvfp4);
                stage_quant_pair(full_woa, "woa", "soa", p + "attn.wo_a.weight", p + "attn.wo_a.scale", mtp_nvfp4);
                stage_quant_pair(full_wob, "wob", "sob", p + "attn.wo_b.weight", p + "attn.wo_b.scale", mtp_nvfp4);
                const auto * l_wob = idx.find(p + "attn.wo_b.weight");
                for (int r = 0; r < world; ++r) {
                    rt_.bind_thread(r);
                    const int gr = shard_rank(r);
                    auto & dm = weights_[(size_t) r].mtp_attn[(size_t) st];
                    if (!full_sink.empty()) { const size_t sb = full_sink[0].data.size() / (size_t) sh_w; upload_raw(r, dm, "sink", full_sink[0].data.data() + (size_t) gr * sb, sb); }
                    if (full_wqb.size() == 2) { const size_t wb = full_wqb[0].data.size() / (size_t) sh_w, sb = full_wqb[1].data.size() / (size_t) sh_w; upload_raw(r, dm, "wqb", full_wqb[0].data.data() + (size_t) gr * wb, wb); upload_raw(r, dm, "sqb", full_wqb[1].data.data() + (size_t) gr * sb, sb); }
                    if (full_woa.size() == 2) { const size_t wb = full_woa[0].data.size() / (size_t) sh_w, sb = full_woa[1].data.size() / (size_t) sh_w; upload_raw(r, dm, "woa", full_woa[0].data.data() + (size_t) gr * wb, wb); upload_raw(r, dm, "soa", full_woa[1].data.data() + (size_t) gr * sb, sb); }
                    if (full_wob.size() == 2 && l_wob && l_wob->shape.size() >= 2) {
                        const int64_t r_full = l_wob->shape[0];
                        const int64_t c_full = (l_wob->dtype == "U8") ? (l_wob->shape[1] * 2) : l_wob->shape[1];
                        const int64_t c_sh   = c_full / sh_w;
                        const size_t  w_row  = mtp_nvfp4 ? (size_t) (c_full / 2) : (size_t) c_full;
                        const size_t  w_sh   = mtp_nvfp4 ? (size_t) (c_sh / 2)   : (size_t) c_sh;
                        const size_t  s_grp  = mtp_nvfp4 ? (size_t) kScaleGrp : 32u;
                        const size_t  s_row  = (size_t) c_full / s_grp;
                        const size_t  s_sh   = (size_t) c_sh / s_grp;
                        std::vector<uint8_t> w_s((size_t) r_full * w_sh), s_s((size_t) r_full * s_sh);
                        for (int64_t row = 0; row < r_full; ++row) {
                            std::memcpy(w_s.data() + (size_t) row * w_sh, full_wob[0].data.data() + (size_t) row * w_row + (size_t) gr * w_sh, w_sh);
                            std::memcpy(s_s.data() + (size_t) row * s_sh, full_wob[1].data.data() + (size_t) row * s_row + (size_t) gr * s_sh, s_sh);
                        }
                        upload_raw(r, dm, "wob", w_s.data(), w_s.size());
                        upload_raw(r, dm, "sob", s_s.data(), s_s.size());
                    }
                }
            }
            stage_direct(mm_blobs, "norm",        p + "ffn_norm.weight");
            stage_direct(mm_blobs, "base",        p + "hc_ffn_base");
            stage_direct(mm_blobs, "gain",        p + "hc_ffn_scale");
            stage_direct(mm_blobs, "router_bf16", p + "ffn.gate.weight");
            stage_direct(mm_blobs, "bias",        p + "ffn.gate.bias");
            stage_bf16_cast(mm_blobs, "hc",       p + "hc_ffn_fn");
            broadcast_blobs(ma_blobs, [&](int r) -> auto & { return weights_[(size_t) r].mtp_attn[(size_t) st]; });
            broadcast_blobs(mm_blobs, [&](int r) -> auto & { return weights_[(size_t) r].mtp_moe[(size_t) st]; });

            // MTP TP4 shared experts (NVFP4-G16 when mtp_moe_tp4 else MXFP8)
            if (const auto * sw2 = idx.find(p + "ffn.shared_experts.w2.weight")) {
                const auto * ss2 = idx.find(p + "ffn.shared_experts.w2.scale");
                if (sw2->shape.size() >= 2 && sw2->dtype == "F8_E4M3" && ss2) {
                    const int64_t r2 = sw2->shape[0], c2 = sw2->shape[1], g2 = c2 / 32, sc2 = c2 / std::max(1, sh_w), sg2 = sc2 / 32;
                    std::vector<uint8_t> w2_all((size_t) r2 * (size_t) c2), s2_raw(ss2->nbytes);
                    idx.pread_tensor(p + "ffn.shared_experts.w2.weight", w2_all.data(), w2_all.size());
                    idx.pread_tensor(p + "ffn.shared_experts.w2.scale",  s2_raw.data(), s2_raw.size());
                    const int64_t sr2 = (ss2->shape.size() >= 2) ? ss2->shape[0] : std::max<int64_t>(1, r2 / 32);
                    auto s2_all = expand_e8m0_block32(s2_raw.data(), r2, g2, sr2);
                    for (int r = 0; r < world; ++r) {
                        const int gr = shard_rank(r);
                        std::vector<uint8_t> w2_sh((size_t) r2 * (size_t) sc2), s2_sh((size_t) r2 * (size_t) sg2);
                        for (int64_t row = 0; row < r2; ++row) {
                            std::memcpy(w2_sh.data() + (size_t) row * (size_t) sc2, w2_all.data() + (size_t) row * (size_t) c2 + (size_t) gr * (size_t) sc2, (size_t) sc2);
                            std::memcpy(s2_sh.data() + (size_t) row * (size_t) sg2, s2_all.data() + (size_t) row * (size_t) g2 + (size_t) gr * (size_t) sg2, (size_t) sg2);
                        }
                        rt_.bind_thread(r);
                        if (mtp_moe_tp4) {
                            std::vector<uint8_t> w2_q4((size_t) r2 * (size_t) (sc2 / 2)), s2_q4((size_t) r2 * (size_t) (sc2 / kScaleGrp));
                            dsv41_mxfp8_g32_to_nvfp4_g16(w2_sh.data(), s2_sh.data(), w2_q4.data(), s2_q4.data(), r2, sc2);
                            upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "shared_down",       w2_q4.data(), w2_q4.size());
                            upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "shared_down_scale", s2_q4.data(), s2_q4.size());
                        } else {
                            upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "shared_down",       w2_sh.data(), w2_sh.size());
                            upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "shared_down_scale", s2_sh.data(), s2_sh.size());
                        }
                    }
                }
            }
            if (const auto * sw1 = idx.find(p + "ffn.shared_experts.w1.weight")) {
                const auto * sw3 = idx.find(p + "ffn.shared_experts.w3.weight");
                const auto * ss1 = idx.find(p + "ffn.shared_experts.w1.scale");
                const auto * ss3 = idx.find(p + "ffn.shared_experts.w3.scale");
                if (sw3 && ss1 && ss3 && sw1->shape.size() >= 2 && sw1->dtype == "F8_E4M3") {
                    const int64_t r1 = sw1->shape[0], c = sw1->shape[1], g32 = c / 32, r_sh = r1 / std::max(1, sh_w);
                    const int64_t tile = k_tile_size(c, 1024), blocks = c / tile, c_rows = r_sh / 4;
                    std::vector<uint8_t> w1_all((size_t) r1 * (size_t) c), w3_all((size_t) r1 * (size_t) c), s1_raw(ss1->nbytes), s3_raw(ss3->nbytes);
                    idx.pread_tensor(p + "ffn.shared_experts.w1.weight", w1_all.data(), w1_all.size());
                    idx.pread_tensor(p + "ffn.shared_experts.w3.weight", w3_all.data(), w3_all.size());
                    idx.pread_tensor(p + "ffn.shared_experts.w1.scale",  s1_raw.data(), s1_raw.size());
                    idx.pread_tensor(p + "ffn.shared_experts.w3.scale",  s3_raw.data(), s3_raw.size());
                    const int64_t sr1 = (ss1->shape.size() >= 2) ? ss1->shape[0] : std::max<int64_t>(1, r1 / 32);
                    const int64_t sr3 = (ss3->shape.size() >= 2) ? ss3->shape[0] : std::max<int64_t>(1, r1 / 32);
                    auto s1_all = expand_e8m0_block32(s1_raw.data(), r1, g32, sr1);
                    auto s3_all = expand_e8m0_block32(s3_raw.data(), r1, g32, sr3);
                    std::vector<uint8_t> w1_q4, s1_q4, w3_q4, s3_q4;
                    if (mtp_moe_tp4) {
                        w1_q4.resize((size_t) r1 * (size_t) (c / 2)); s1_q4.resize((size_t) r1 * (size_t) (c / kScaleGrp));
                        w3_q4.resize((size_t) r1 * (size_t) (c / 2)); s3_q4.resize((size_t) r1 * (size_t) (c / kScaleGrp));
                        dsv41_mxfp8_g32_to_nvfp4_g16(w1_all.data(), s1_all.data(), w1_q4.data(), s1_q4.data(), r1, c);
                        dsv41_mxfp8_g32_to_nvfp4_g16(w3_all.data(), s3_all.data(), w3_q4.data(), s3_q4.data(), r1, c);
                    }
                    const int64_t w_stride = mtp_moe_tp4 ? (c / 2) : c;
                    const int64_t s_stride = mtp_moe_tp4 ? (c / kScaleGrp) : g32;
                    const int64_t w_tile   = mtp_moe_tp4 ? (tile / 2) : tile;
                    const int64_t s_tile   = mtp_moe_tp4 ? (tile / kScaleGrp) : (tile / 32);
                    const uint8_t * w1_src = mtp_moe_tp4 ? w1_q4.data() : w1_all.data();
                    const uint8_t * w3_src = mtp_moe_tp4 ? w3_q4.data() : w3_all.data();
                    const uint8_t * s1_src = mtp_moe_tp4 ? s1_q4.data() : s1_all.data();
                    const uint8_t * s3_src = mtp_moe_tp4 ? s3_q4.data() : s3_all.data();
                    for (int r = 0; r < world; ++r) {
                        std::vector<uint8_t> pw((size_t) 4u * (size_t) blocks * 2u * (size_t) c_rows * (size_t) w_tile);
                        std::vector<uint8_t> ps((size_t) 4u * (size_t) blocks * 2u * (size_t) c_rows * (size_t) s_tile);
                        const int64_t r0 = (int64_t) shard_rank(r) * r_sh;
                        for (int64_t core = 0; core < 4; ++core) {
                            for (int64_t b = 0; b < blocks; ++b) {
                                for (int64_t cr = 0; cr < c_rows; ++cr) {
                                    const int64_t sr    = r0 + core * c_rows + cr;
                                    const size_t  dst_g = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + 0u) * (size_t) c_rows + (size_t) cr;
                                    const size_t  dst_u = (((size_t) core * (size_t) blocks + (size_t) b) * 2u + 1u) * (size_t) c_rows + (size_t) cr;
                                    std::memcpy(pw.data() + dst_g * (size_t) w_tile, w1_src + (size_t) sr * (size_t) w_stride + (size_t) b * (size_t) w_tile, (size_t) w_tile);
                                    std::memcpy(pw.data() + dst_u * (size_t) w_tile, w3_src + (size_t) sr * (size_t) w_stride + (size_t) b * (size_t) w_tile, (size_t) w_tile);
                                    std::memcpy(ps.data() + dst_g * (size_t) s_tile, s1_src + (size_t) sr * (size_t) s_stride + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                    std::memcpy(ps.data() + dst_u * (size_t) s_tile, s3_src + (size_t) sr * (size_t) s_stride + (size_t) b * (size_t) s_tile, (size_t) s_tile);
                                }
                            }
                        }
                        rt_.bind_thread(r);
                        upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "router_shared_gate_up", pw.data(), pw.size());
                        upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "router_shared_scale",   ps.data(), ps.size());
                    }
                }
            }

            // MTP routed experts: NVFP4 TP4 (128 exp, inter_loc=576) or legacy MXFP4 EP4 (32 exp, inter=2304)
            const auto * mp1 = idx.find(p + "ffn.experts.0.w1.weight"), * mp2 = idx.find(p + "ffn.experts.0.w2.weight");
            if (mp1 && mp2 && mp1->shape.size() >= 2 && mp2->shape.size() >= 2) {
                const int     mtp_tp      = mtp_moe_tp4 ? std::max(1, sh_w) : 1;
                const int     ep_groups   = std::max(1, sh_w / mtp_tp);
                const int     n_mtp_exp   = 128 / ep_groups;
                const int64_t s_grp       = mtp_moe_tp4 ? kScaleGrp : 32;
                const int64_t e1_rows     = mp1->shape[0], e1_half = mp1->shape[1], e1_gs = (e1_half * 2) / s_grp;
                const int64_t e2_rows     = mp2->shape[0], e2_half = mp2->shape[1], e2_gs = (e2_half * 2) / s_grp;
                const int64_t e1_rows_loc = e1_rows / mtp_tp, e2_half_loc = e2_half / mtp_tp, e2_gs_loc = e2_gs / mtp_tp;
                const int64_t gu_tile = k_tile_size(e1_half * 2, 1024), gu_blocks = (e1_half * 2) / gu_tile, gu_w_q = gu_tile / 2, gu_w_s = gu_tile / s_grp, gu_crows = e1_rows_loc / 4;
                const int64_t dn_tile = k_tile_size(e2_half * 2, 576),  dn_blocks = (e2_half_loc * 2) / dn_tile, dn_w_q = dn_tile / 2, dn_w_s = dn_tile / s_grp, dn_crows = e2_rows / 4;
                for (int r = 0; r < world; ++r) {
                    std::vector<uint8_t> gu_q((size_t) n_mtp_exp * 2u * (size_t) e1_rows_loc * (size_t) e1_half);
                    std::vector<uint8_t> gu_s((size_t) n_mtp_exp * 2u * (size_t) e1_rows_loc * (size_t) e1_gs);
                    std::vector<uint8_t> dn_q((size_t) n_mtp_exp * (size_t) e2_rows * (size_t) e2_half_loc);
                    std::vector<uint8_t> dn_s((size_t) n_mtp_exp * (size_t) e2_rows * (size_t) e2_gs_loc);
                    const int     ep_rank = shard_rank(r) / mtp_tp, tp_rank = shard_rank(r) % mtp_tp;
                    const int     e_base  = ep_rank * n_mtp_exp;
                    const int64_t gu_roff = (int64_t) tp_rank * e1_rows_loc, dn_boff = (int64_t) tp_rank * dn_blocks;
                    std::atomic<int> next_e{ 0 };
                    auto worker = [&]() {
                        std::vector<uint8_t> pin, sfp8, qtmp, stmp;
                        for (;;) {
                            const int e = next_e.fetch_add(1, std::memory_order_relaxed);
                            if (e >= n_mtp_exp) break;
                            const std::string ep = p + "ffn.experts." + std::to_string(e_base + e) + ".";
                            auto load_exp = [&](const std::string & proj, int64_t rows, int64_t half, int64_t gs, int64_t r_off, int64_t r_cnt) {
                                qtmp.resize((size_t) r_cnt * (size_t) half);
                                stmp.resize((size_t) r_cnt * (size_t) gs);
                                if (const auto * ws_nv = idx.find(ep + proj + ".weight_scale")) {
                                    float s2 = 1.0f;
                                    idx.pread_tensor(ep + proj + ".weight_scale_2", &s2, sizeof(s2));
                                    const int64_t scols = (ws_nv->shape.size() >= 2) ? ws_nv->shape[1] : (half * 2 / 16);
                                    if (mtp_moe_tp4) {
                                        idx.pread_tensor(ep + proj + ".weight", qtmp.data(), qtmp.size(), (uint64_t) r_off * (uint64_t) half);
                                        sfp8.resize((size_t) r_cnt * (size_t) scols);
                                        idx.pread_tensor(ep + proj + ".weight_scale", sfp8.data(), sfp8.size(), (uint64_t) r_off * (uint64_t) scols);
                                        dsv41_nvfp4_rescale_s2_to_fixed64(sfp8.data(), s2, stmp.data(), r_cnt, scols);
                                    } else {
                                        pin.resize((size_t) rows * (size_t) half);
                                        sfp8.resize(ws_nv->nbytes);
                                        idx.pread_tensor(ep + proj + ".weight", pin.data(), pin.size());
                                        idx.pread_tensor(ep + proj + ".weight_scale", sfp8.data(), sfp8.size());
                                        dsv41_nvfp4_g16_to_mxfp4_g32(pin.data(), sfp8.data(), s2, qtmp.data(), stmp.data(), rows, half, scols);
                                    }
                                } else if (idx.find(ep + proj + ".scale")) {
                                    const int64_t mx_scols = (half * 2) / 32;
                                    idx.pread_tensor(ep + proj + ".weight", qtmp.data(), qtmp.size(), (uint64_t) r_off * (uint64_t) half);
                                    if (mtp_moe_tp4) {
                                        sfp8.resize((size_t) r_cnt * (size_t) mx_scols);
                                        idx.pread_tensor(ep + proj + ".scale", sfp8.data(), sfp8.size(), (uint64_t) r_off * (uint64_t) mx_scols);
                                        dsv41_mxfp4_g32_to_nvfp4_g16_scales(sfp8.data(), stmp.data(), r_cnt, mx_scols);
                                    } else {
                                        idx.pread_tensor(ep + proj + ".scale", stmp.data(), stmp.size(), (uint64_t) r_off * (uint64_t) mx_scols);
                                    }
                                }
                            };
                            for (int part = 0; part < 2; ++part) {
                                load_exp(part == 0 ? "w1" : "w3", e1_rows, e1_half, e1_gs, gu_roff, e1_rows_loc);
                                const size_t eq = (size_t) e * 2u * (size_t) e1_rows_loc * (size_t) e1_half;
                                const size_t es = (size_t) e * 2u * (size_t) e1_rows_loc * (size_t) e1_gs;
                                for (int64_t blk = 0; blk < gu_blocks; ++blk)
                                    for (int64_t core = 0; core < 4; ++core)
                                        for (int64_t ch = 0; ch < gu_crows; ++ch) {
                                            const int64_t sr = core * gu_crows + ch;
                                            const size_t  dr = (((size_t) blk * 4u + (size_t) core) * 2u + (size_t) part) * (size_t) gu_crows + (size_t) ch;
                                            std::memcpy(gu_q.data() + eq + dr * (size_t) gu_w_q, qtmp.data() + (size_t) sr * (size_t) e1_half + (size_t) blk * (size_t) gu_w_q, (size_t) gu_w_q);
                                            std::memcpy(gu_s.data() + es + dr * (size_t) gu_w_s, stmp.data() + (size_t) sr * (size_t) e1_gs   + (size_t) blk * (size_t) gu_w_s, (size_t) gu_w_s);
                                        }
                            }
                            load_exp("w2", e2_rows, e2_half, e2_gs, 0, e2_rows);
                            const size_t eq = (size_t) e * (size_t) e2_rows * (size_t) e2_half_loc;
                            const size_t es = (size_t) e * (size_t) e2_rows * (size_t) e2_gs_loc;
                            for (int64_t blk = 0; blk < dn_blocks; ++blk) {
                                const size_t sb = (size_t) (blk + dn_boff);
                                for (int64_t core = 0; core < 4; ++core)
                                    for (int64_t ch = 0; ch < dn_crows; ++ch) {
                                        const int64_t sr = core * dn_crows + ch;
                                        const size_t  dr = ((size_t) blk * 4u + (size_t) core) * (size_t) dn_crows + (size_t) ch;
                                        std::memcpy(dn_q.data() + eq + dr * (size_t) dn_w_q, qtmp.data() + (size_t) sr * (size_t) e2_half + sb * (size_t) dn_w_q, (size_t) dn_w_q);
                                        std::memcpy(dn_s.data() + es + dr * (size_t) dn_w_s, stmp.data() + (size_t) sr * (size_t) e2_gs   + sb * (size_t) dn_w_s, (size_t) dn_w_s);
                                    }
                            }
                        }
                    };
                    const int p_nt = std::min(n_threads, std::max(1, n_mtp_exp));
                    std::vector<std::thread> pths;
                    for (int t = 0; t < p_nt; ++t) pths.emplace_back(worker);
                    for (auto & th : pths) th.join();
                    rt_.bind_thread(r);
                    upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "expert_gate_up",       gu_q.data(), gu_q.size());
                    upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "expert_gate_up_scale", gu_s.data(), gu_s.size());
                    upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "expert_down",          dn_q.data(), dn_q.size());
                    upload_raw(r, weights_[(size_t) r].mtp_moe[(size_t) st], "expert_down_scale",    dn_s.data(), dn_s.size());
                }
            }
            if (!skip_host_wkv) {
                if (!dequant_fp8_to_f32(p + "attn.wkv.weight", p + "attn.wkv.scale", mtp_aux_.stage_wkv_f32[(size_t) st])) mtp_ok = false;
                const auto * kvn_l = idx.find(p + "attn.kv_norm.weight");
                if (kvn_l && kvn_l->nbytes == 512u * sizeof(uint16_t)) {
                    std::vector<uint16_t> raw(512);
                    idx.pread_tensor(p + "attn.kv_norm.weight", raw.data(), raw.size() * sizeof(uint16_t));
                    mtp_aux_.stage_kvn_f32[(size_t) st].resize(512);
                    for (int i = 0; i < 512; ++i) mtp_aux_.stage_kvn_f32[(size_t) st][(size_t) i] = bf16_to_f32(raw[(size_t) i]);
                } else {
                    mtp_ok = false;
                }
            }
        }

        if (const auto * mn = idx.find("mtp.2.norm.weight"); mn && mn->nbytes > 0) {
            std::vector<uint8_t> buf_n(mn->nbytes);
            idx.pread_tensor("mtp.2.norm.weight", buf_n.data(), buf_n.size());
            for (int r = 0; r < world; ++r) {
                rt_.bind_thread(r);
                rt_.free(weights_[(size_t) r].mtp_norm);
                weights_[(size_t) r].mtp_norm = rt_.alloc(r, buf_n.size());
                if (weights_[(size_t) r].mtp_norm.ptr) rt_.memcpy_h2d(r, weights_[(size_t) r].mtp_norm.ptr, buf_n.data(), buf_n.size(), false);
            }
        } else {
            mtp_ok = false;
        }
        const auto * memb = idx.find("mtp.2.markov_head.embed.weight"), * mhead = idx.find("mtp.2.markov_head.head.weight");
        if (memb && mhead && memb->shape.size() >= 2 && mhead->shape.size() >= 2 && memb->dtype == "BF16" && mhead->dtype == "BF16") {
            const int64_t v_tot = memb->shape[0], mrank = memb->shape[1], v_sh = v_tot / std::max(1, sh_w);
            mtp_aux_.vocab_size = (int) v_tot; mtp_aux_.markov_rank = (int) mrank; mtp_aux_.vocab_shard = (int) v_sh;
            {
                std::vector<uint16_t> raw((size_t) v_tot * (size_t) mrank);
                idx.pread_tensor("mtp.2.markov_head.embed.weight", raw.data(), raw.size() * sizeof(uint16_t));
                mtp_aux_.markov_embed_f32.resize(raw.size());
                for (size_t i = 0; i < raw.size(); ++i) mtp_aux_.markov_embed_f32[i] = bf16_to_f32(raw[i]);
            }
            {
                std::vector<uint16_t> raw((size_t) v_tot * (size_t) mrank);
                idx.pread_tensor("mtp.2.markov_head.head.weight", raw.data(), raw.size() * sizeof(uint16_t));
                mtp_aux_.markov_head_shard_f32.resize((size_t) world);
                for (int r = 0; r < world; ++r) {
                    const size_t elems = (size_t) v_sh * (size_t) mrank;
                    mtp_aux_.markov_head_shard_f32[(size_t) r].resize(elems);
                    const uint16_t * src = raw.data() + (size_t) shard_rank(r) * elems;
                    for (size_t i = 0; i < elems; ++i) mtp_aux_.markov_head_shard_f32[(size_t) r][i] = bf16_to_f32(src[i]);
                }
            }
            mtp_aux_.loaded = mtp_ok;
        } else {
            mtp_ok = false;
        }
        if (mtp_ok) {
            for (int r = 0; r < world; ++r) weights_[(size_t) r].mtp_loaded = true;
            build_mtp_exec_plan();
            const bool t7_ok  = build_mtp_t7_exec_plan();
            const bool bat_ok = build_mtp_batched_exec_plan(), bat8_ok = build_mtp_batched8_exec_plan();
            if (verbose) {
                const double mtp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_mtp0).count();
                std::fprintf(stderr, "[dsv41] DSpark 3L MTP + Markov (rank=%d, T7=%d, B4=%d, B8=%d) ready in %.1fs\n",
                             mtp_aux_.markov_rank, t7_ok ? 1 : 0, bat_ok ? 1 : 0, bat8_ok ? 1 : 0, mtp_s);
                std::fflush(stderr);
            }
        }
    }

    for (int r = 0; r < world; ++r) weights_[(size_t) r].loaded = true;
    for (int r = 0; r < world; ++r) {
        if (r < (int) batched_plans_.size()) for (auto & bp : batched_plans_[(size_t) r]) bp.ready = false;
    }
    if (verbose) {
        std::fprintf(stderr, "[dsv41] all %d ranks weights ready in %.1fs\n", world, elapsed_sec());
        std::fflush(stderr);
    }
    return true;
}

}  // namespace axera

// Direct 4-shard GGUF -> CMM weight bank builder for Qwen3.8-Flash-Next (125B-A6B, qwen38_flash).
//
// Populates files[0..4] (dense.bin, experts_seg0..2.bin, rope.bin) directly from the sharded GGUF
// using exact (file_idx, off, bytes) slices from bind.json, eliminating all 71 GB of pre-extracted
// .bin weight files while keeping peak OS RAM < 2 GiB (streaming shard pread + POSIX_FADV_DONTNEED).
//
// BSP-free so the exact production loader can be compiled and byte-verified on x86 host as well as ARM64.
#pragma once

#include "../qwen4exp/qwen4exp_gguf_banks.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace axera {
namespace q38f_gguf {

// Mirrors ggml_type values we consume (without requiring ggml.h in standalone tests).
constexpr int TTYPE_F32   = 0;
constexpr int TTYPE_Q8_0  = 8;
constexpr int TTYPE_BF16  = 30;
constexpr int TTYPE_NVFP4 = 40;
constexpr int TTYPE_MXFP8 = 43;

// Multi-shard read-only GGUF tensor index (opens each shard header only; zero mmap, zero tensor I/O on open).
struct sharded_gguf {
    std::vector<q4e_gguf::gguf_file *> shards;
    std::map<std::string, q4e_gguf::tensor_ref> tensors;

    sharded_gguf() = default;
    ~sharded_gguf();
    sharded_gguf(const sharded_gguf &) = delete;
    sharded_gguf & operator=(const sharded_gguf &) = delete;

    // Open and index all provided shard GGUF paths (skipping shards whose only tensor is per_layer_token_embd).
    void open_shards(const std::vector<std::string> & shard_paths);
    void close_all();
};

// Discover all sibling GGUF shards from any one shard path (e.g. "*-00001-of-00004.gguf" -> 00001..00004).
// For a single non-sharded GGUF file, returns { any_shard_path }.
std::vector<std::string> discover_gguf_shards(const std::string & any_shard_path);

struct build_ops {
    // Allocate (and return writable pointer to) file `file_idx` (0..4) of exact size `bytes`.
    std::function<uint8_t *(size_t file_idx, size_t bytes)> alloc_file;
    // Optional: flush [off, off + bytes) of file `file_idx` (may enqueue to an async flush worker).
    std::function<void(size_t file_idx, size_t off, size_t bytes)> flush_slice;
    // Optional: hint the OS to drop [off, off + len) of `fd` from page cache.
    std::function<void(int fd, off_t off, off_t len)> fadvise_dontneed;
    // Parallel for over [0, n).
    std::function<void(int64_t n, const std::function<void(int64_t)> & fn)> parallel_for;
    // Optional progress logger.
    std::function<void(const std::string & msg)> log_info;
};

struct build_stats {
    size_t total_cmm_bytes = 0;
    double experts_sec     = 0.0;
    double dense_sec       = 0.0;
    double embd_head_sec   = 0.0;
    double rope_sec        = 0.0;
    double total_sec       = 0.0;
};

// Parse bind.json text + sharded GGUF tensor index and materialize all 5 CMM weight banks
// (dense.bin, experts_seg0..2.bin, rope.bin) directly into caller-allocated memory.
build_stats build_all_banks(const std::string & bind_json_path,
                            const std::map<std::string, q4e_gguf::tensor_ref> & tensors,
                            int64_t context_len,
                            const build_ops & ops);

}  // namespace q38f_gguf
}  // namespace axera

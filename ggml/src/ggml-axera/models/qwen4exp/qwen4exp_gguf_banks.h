// Direct GGUF -> CMM weight bank builder for Qwen4-35B-A3B (qwen4exp).
// BSP-free so the exact production loader can be compiled and byte-verified on x86 host as well as ARM64.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <sys/types.h>
#include <vector>

namespace axera {
namespace q4e_gguf {

// Mirrors ggml_type values we consume (without requiring ggml.h in standalone tests).
constexpr int TTYPE_F32   = 0;
constexpr int TTYPE_Q8_0  = 8;
constexpr int TTYPE_BF16  = 30;
constexpr int TTYPE_NVFP4 = 40;

struct tensor_ref {
    int64_t         ne[4]  = { 1, 1, 1, 1 };
    int             type   = -1;
    size_t          nbytes = 0;
    const uint8_t * ptr    = nullptr;  // in-memory fallback (e.g., --no-mmap)
    int             fd     = -1;       // >= 0: read directly via pread at [foff, foff + nbytes)
    off_t           foff   = 0;
};

struct ple_metadata {
    bool                 valid           = false;
    int                  ngram_size      = 0;
    int                  heads_per_ngram = 0;
    int32_t              eos_token_id    = 0;
    int32_t              image_token_id  = 0;
    double               rope_theta      = 10000000.0;
    int                  ple_layer       = -1;
    std::vector<int64_t> layer_multipliers;
    std::vector<int64_t> head_offsets;
    std::vector<int64_t> head_vocab_sizes;
};

// Lightweight read-only GGUF file index + PLE/RoPE KV reader (no mmap, no tensor data read on open).
struct gguf_file {
    int                                fd       = -1;
    uint64_t                           data_off = 0;
    std::string                        path;
    std::map<std::string, tensor_ref>  tensors;
    ple_metadata                       ple;

    gguf_file() = default;
    ~gguf_file();
    gguf_file(const gguf_file &) = delete;
    gguf_file & operator=(const gguf_file &) = delete;

    // Opens the GGUF file and parses its KV header + tensor offset table. Throws std::runtime_error on failure.
    void open_index(const std::string & gguf_path);
    void close_file();
};

struct model_spec {
    int               n_layers     = 40;
    int               n_gdn        = 30;
    int               n_qsa        = 10;
    int               ple_layer    = 1;
    int               hidden       = 2048;
    int               branches     = 4;
    int               vocab        = 248320;
    bool              qsa_nvfp4    = false;
    bool              shared_nvfp4 = false;
    bool              hc_nvfp4     = false;
    std::vector<bool> layer_qsa;  // size == n_layers
};

struct build_ops {
    // Allocate (and return writable pointer to) a bank of exact size `bytes`.
    std::function<uint8_t *(const std::string & name, size_t bytes)> alloc_bank;
    // Optional: flush [off, off + bytes) of a filled bank (may queue asynchronously on a single flush thread).
    std::function<void(const std::string & name, size_t off, size_t bytes)> flush_slice;
    // Optional: hint the OS to drop [off, off + len) of `fd` from page cache (background).
    std::function<void(int fd, off_t off, off_t len)> fadvise_dontneed;
    // Parallel for over [0, n).
    std::function<void(int64_t n, const std::function<void(int64_t)> & fn)> parallel_for;
    // Optional: fast bulk chunked reader (e.g. /dev/nvme_cmm double-buffered CMM staging, zero page cache).
    // Streams [foff, foff + total_bytes) in chunks that are exact multiples of `unit_bytes`, calling
    // `on_chunk(unit_off, data, n_units)` sequentially. Returns true if handled, false to fall back to pread.
    std::function<bool(int fd, off_t foff, size_t total_bytes, size_t unit_bytes,
                       const std::function<void(size_t unit_off, const uint8_t * data, size_t n_units)> & on_chunk)> bulk_read;
    // Optional progress / diagnostic logger.
    std::function<void(const std::string & msg)> log_info;
    // Optional expected byte sizes (e.g. from compiled kernel IO descriptors) checked before allocation.
    const std::map<std::string, size_t> * expected_bytes = nullptr;
};

struct build_stats {
    size_t banks_built    = 0;
    size_t total_cmm_bytes = 0;
    double moe_sec        = 0.0;
    double dense_sec      = 0.0;
    double lm_head_sec    = 0.0;
    double total_sec      = 0.0;
};

// Compute exact byte sizes for all 80 main weight banks from the tensor map + model spec (no I/O).
std::map<std::string, size_t> compute_main_bank_sizes(const std::map<std::string, tensor_ref> & tensors,
                                                      const model_spec & spec);

// Build all 80 main model weight banks directly from GGUF tensors (in ascending file offset order).
build_stats build_main_banks(const std::map<std::string, tensor_ref> & tensors,
                             const model_spec & spec,
                             const build_ops & ops);

// Compute exact byte sizes for all 70 MTP weight banks for layer `mtp_layer` (default 40).
std::map<std::string, size_t> compute_mtp_bank_sizes(const std::map<std::string, tensor_ref> & tensors,
                                                     int mtp_layer);

// Build all 70 MTP weight banks on demand from `blk.<mtp_layer>.*` + `output.weight`.
// If `skip_lm_head` is true, caller already provides lm_head / lm_head_scale / lm_head_scale2.
build_stats build_mtp_banks(const std::map<std::string, tensor_ref> & tensors,
                            int mtp_layer,
                            const build_ops & ops,
                            bool skip_lm_head = false);

// Build standalone NVFP4 lm_head (lm_head_w / lm_head_s / lm_head_s2) directly from `output.weight`.
void build_nvfp4_lm_head(const tensor_ref & output_w,
                         uint8_t * dst_q,
                         uint8_t * dst_s,
                         float * dst_s2,
                         const build_ops & ops);

// Generate [context, rotary] cos + [context, rotary] sin float32 tables in parallel (bit-exact with rope.bin).
void generate_rope_table(float * cos_out,
                         float * sin_out,
                         int64_t context,
                         int rotary,
                         double rope_theta,
                         const std::function<void(int64_t, const std::function<void(int64_t)> &)> & parallel_for);

}  // namespace q4e_gguf
}  // namespace axera

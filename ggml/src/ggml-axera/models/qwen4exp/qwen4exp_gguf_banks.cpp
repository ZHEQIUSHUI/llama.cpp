// Direct GGUF -> CMM weight bank builder for Qwen4-35B-A3B (qwen4exp).
// Zero BSP dependency: compiles both inside ggml-axera (ARM64 NEON) and standalone on x86 host.

#include "qwen4exp_gguf_banks.h"

#include "../../core/mx.h"
#include "../../core/nvfp4_fast.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace axera {
namespace q4e_gguf {
namespace {

double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

void pread_exact(int fd, void * dst, size_t n, off_t off, const char * what) {
    uint8_t * p    = (uint8_t *) dst;
    size_t    done = 0;
    while (done < n) {
        const ssize_t r = pread(fd, p + done, n - done, off + (off_t) done);
        if (r < 0 && errno == EINTR) {
            continue;
        }
        if (r <= 0) {
            throw std::runtime_error(std::string("q4e_gguf: pread failed on ") + what + " at off=" +
                                     std::to_string((long long) (off + (off_t) done)) + ": " +
                                     (r < 0 ? strerror(errno) : "EOF"));
        }
        done += (size_t) r;
    }
}

void read_tensor_range(const tensor_ref & tr, size_t off, size_t n, void * dst, const char * what) {
    if (off + n > tr.nbytes) {
        throw std::runtime_error(std::string("q4e_gguf: out-of-range read on ") + what);
    }
    if (tr.fd >= 0) {
        pread_exact(tr.fd, dst, n, tr.foff + (off_t) off, what);
    } else {
        if (!tr.ptr) {
            throw std::runtime_error(std::string("q4e_gguf: null tensor ptr for ") + what);
        }
        memcpy(dst, tr.ptr + off, n);
    }
}

int64_t nelements(const tensor_ref & tr) {
    return tr.ne[0] * tr.ne[1] * tr.ne[2] * tr.ne[3];
}

int64_t nrows(const tensor_ref & tr) {
    return tr.ne[1] * tr.ne[2] * tr.ne[3];
}

const tensor_ref & req_tensor(const std::map<std::string, tensor_ref> & m, const std::string & name) {
    auto it = m.find(name);
    if (it == m.end()) {
        throw std::runtime_error("q4e_gguf: missing required GGUF tensor: " + name);
    }
    return it->second;
}

std::string blk_name(int il, const char * suffix) {
    return "blk." + std::to_string(il) + "." + suffix;
}

// Parallel pread (or fast /dev/nvme_cmm bulk_read) of a BF16 tensor + fused per-chunk amax calculation while L2-hot!
float read_bf16_and_amax(const tensor_ref & tr, std::vector<uint8_t> & buf, const build_ops & ops, const char * what) {
    if (tr.type != TTYPE_BF16) {
        throw std::runtime_error(std::string("q4e_gguf: expected BF16 for ") + what);
    }
    buf.resize(tr.nbytes);
    if (tr.fd >= 0 && ops.bulk_read && tr.nbytes >= (4u << 20)) {
        const size_t row_b = (size_t) tr.ne[0] * 2;
        float amax = 0.0f;
        const bool ok = ops.bulk_read(tr.fd, tr.foff, tr.nbytes, row_b,
            [&](size_t r0, const uint8_t * data, size_t nr) {
                const size_t off = r0 * row_b;
                const size_t bytes = nr * row_b;
                constexpr size_t SLICE = 2u << 20;
                const int64_t ns = std::max<int64_t>(1, (int64_t) ((bytes + SLICE - 1) / SLICE));
                std::vector<float> cmx((size_t) ns, 0.0f);
                auto work = [&](int64_t si) {
                    const size_t o = (size_t) si * SLICE;
                    const size_t k = std::min(SLICE, bytes - o);
                    memcpy(buf.data() + off + o, data + o, k);
                    cmx[(size_t) si] = axera_bf16_amax_fast((const uint16_t *) (data + o), (int64_t) (k / 2));
                };
                if (ns > 1 && ops.parallel_for) ops.parallel_for(ns, work);
                else work(0);
                for (float v : cmx) amax = std::fmax(amax, v);
            });
        if (ok) {
            return amax;
        }
    }
    constexpr size_t CHUNK = 2u << 20;  // even multiple of 2 bytes
    const int64_t    nc    = std::max<int64_t>(1, (int64_t) ((tr.nbytes + CHUNK - 1) / CHUNK));
    std::vector<float> cmx((size_t) nc, 0.0f);
    auto worker = [&](int64_t ci) {
        const size_t o = (size_t) ci * CHUNK;
        const size_t k = std::min(CHUNK, tr.nbytes - o);
        if (tr.fd >= 0) {
            pread_exact(tr.fd, buf.data() + o, k, tr.foff + (off_t) o, what);
        } else {
            memcpy(buf.data() + o, tr.ptr + o, k);
        }
        cmx[(size_t) ci] = axera_bf16_amax_fast((const uint16_t *) (buf.data() + o), (int64_t) (k / 2));
    };
    if (nc > 1 && ops.parallel_for) {
        ops.parallel_for(nc, worker);
    } else {
        worker(0);
    }
    float amax = 0.0f;
    for (float v : cmx) {
        amax = std::fmax(amax, v);
    }
    return amax;
}

// Stream a BF16 [rows, K] tensor -> MXFP8 codes [rows, K] + E8M0 scales [rows, K/32]
// using L2-hot thread_local row chunks (or double-buffered /dev/nvme_cmm staging when available).
void convert_bf16_to_mxfp8(const tensor_ref & tr, uint8_t * dst_q, uint8_t * dst_s,
                           const build_ops & ops, const char * what) {
    if (tr.type != TTYPE_BF16) {
        throw std::runtime_error(std::string("q4e_gguf: expected BF16 for MXFP8 ") + what);
    }
    const int64_t K = tr.ne[0];
    const int64_t R = nrows(tr);
    if (K % AXERA_MX_GROUP != 0) {
        throw std::runtime_error(std::string("q4e_gguf: K not multiple of 32 for ") + what);
    }
    const size_t row_b = (size_t) K * 2;
    const size_t s_row = (size_t) (K / AXERA_MX_GROUP);

    if (tr.fd >= 0 && ops.bulk_read && tr.nbytes >= (4u << 20)) {
        const bool ok = ops.bulk_read(tr.fd, tr.foff, (size_t) R * row_b, row_b,
            [&](size_t r0, const uint8_t * data, size_t nr) {
                const int64_t step = std::max<int64_t>(1, std::min<int64_t>((int64_t) nr, 256));
                const int64_t nt   = ((int64_t) nr + step - 1) / step;
                auto work = [&](int64_t ti) {
                    const int64_t b0 = ti * step;
                    const int64_t b1 = std::min<int64_t>((int64_t) nr, b0 + step);
                    for (int64_t r = b0; r < b1; ++r) {
                        axera_quantize_row_mxfp8_bf16(
                            (const uint16_t *) (data + (size_t) r * row_b),
                            dst_q + (r0 + (size_t) r) * (size_t) K,
                            dst_s + (r0 + (size_t) r) * s_row, K);
                    }
                };
                if (nt > 1 && ops.parallel_for) ops.parallel_for(nt, work);
                else for (int64_t ti = 0; ti < nt; ++ti) work(ti);
            });
        if (ok) {
            return;
        }
    }

    // Choose chunk height targeting ~2 MiB per task (fits comfortably in L2/L3 while saturating NVMe).
    const int64_t target_bytes = (tr.nbytes >= (64u << 20)) ? (4 << 20) : (1 << 20);
    const int64_t chunk_rows   = std::max<int64_t>(1, std::min<int64_t>(R, target_bytes / (int64_t) row_b));
    const int64_t n_chunks     = (R + chunk_rows - 1) / chunk_rows;

    auto worker = [&](int64_t ci) {
        const int64_t r0 = ci * chunk_rows;
        const int64_t nr = std::min(chunk_rows, R - r0);
        if (tr.fd >= 0) {
            thread_local std::vector<uint8_t> tmp;
            const size_t bytes = (size_t) nr * row_b;
            if (tmp.size() < bytes) {
                tmp.resize(bytes);
            }
            pread_exact(tr.fd, tmp.data(), bytes, tr.foff + (off_t) ((size_t) r0 * row_b), what);
            for (int64_t r = 0; r < nr; ++r) {
                axera_quantize_row_mxfp8_bf16((const uint16_t *) (tmp.data() + (size_t) r * row_b),
                                              dst_q + (size_t) (r0 + r) * (size_t) K,
                                              dst_s + (size_t) (r0 + r) * s_row, K);
            }
        } else {
            for (int64_t r = 0; r < nr; ++r) {
                const uint16_t * src_row = (const uint16_t *) (tr.ptr + (size_t) (r0 + r) * row_b);
                axera_quantize_row_mxfp8_bf16(src_row,
                                              dst_q + (size_t) (r0 + r) * (size_t) K,
                                              dst_s + (size_t) (r0 + r) * s_row, K);
            }
        }
    };

    if (n_chunks > 1 && ops.parallel_for) {
        ops.parallel_for(n_chunks, worker);
    } else {
        for (int64_t ci = 0; ci < n_chunks; ++ci) {
            worker(ci);
        }
    }
}

// Quantize a whole BF16 matrix already in `buf` (or read via read_bf16_and_amax) -> NVFP4.
float quantize_bf16_buf_to_nvfp4(const uint16_t * src, int64_t R, int64_t K, float scale2,
                                 uint8_t * dst_q, uint8_t * dst_s,
                                 const std::vector<int64_t> * row_src,
                                 const std::vector<int64_t> * blk_src,
                                 const build_ops & ops) {
    const int64_t * bperm = blk_src ? blk_src->data() : nullptr;
    const size_t    q_row = (size_t) (K / 2);
    const size_t    s_row = (size_t) (K / 16);
    const int64_t   step  = std::max<int64_t>(1, std::min<int64_t>(R, 64));
    const int64_t   ntask = (R + step - 1) / step;
    auto worker = [&](int64_t ti) {
        const int64_t r0 = ti * step;
        const int64_t r1 = std::min(R, r0 + step);
        for (int64_t d = r0; d < r1; ++d) {
            const int64_t sr = row_src ? (*row_src)[(size_t) d] : d;
            axera_quantize_nvfp4_bf16_row_fast(src + (size_t) sr * (size_t) K, K, scale2,
                                               dst_q + (size_t) d * q_row,
                                               dst_s + (size_t) d * s_row, bperm);
        }
    };
    if (ntask > 1 && ops.parallel_for) {
        ops.parallel_for(ntask, worker);
    } else {
        for (int64_t ti = 0; ti < ntask; ++ti) {
            worker(ti);
        }
    }
    return scale2;
}

float convert_bf16_tensor_to_nvfp4(const tensor_ref & tr, uint8_t * dst_q, uint8_t * dst_s,
                                   const std::vector<int64_t> * row_src,
                                   const std::vector<int64_t> * blk_src,
                                   std::vector<uint8_t> & scratch,
                                   const build_ops & ops, const char * what) {
    const float amax   = read_bf16_and_amax(tr, scratch, ops, what);
    const float scale2 = amax > 0.0f ? (amax / (448.0f * 6.0f)) : 1.0f;
    quantize_bf16_buf_to_nvfp4((const uint16_t *) scratch.data(), nrows(tr), tr.ne[0], scale2,
                               dst_q, dst_s, row_src, blk_src, ops);
    return scale2;
}

void copy_norm_f32(const tensor_ref & tr, float * dst, float delta, const char * what) {
    if (tr.type != TTYPE_F32) {
        throw std::runtime_error(std::string("q4e_gguf: expected F32 norm for ") + what);
    }
    const int64_t n = nelements(tr);
    read_tensor_range(tr, 0, (size_t) n * sizeof(float), dst, what);
    if (delta != 0.0f) {
        for (int64_t i = 0; i < n; ++i) {
            dst[i] += delta;
        }
    }
}

void copy_f32_to_bf16_rne(const tensor_ref & tr, uint16_t * dst, const char * what) {
    if (tr.type != TTYPE_F32) {
        throw std::runtime_error(std::string("q4e_gguf: expected F32 for bf16 cast ") + what);
    }
    const int64_t      n = nelements(tr);
    std::vector<float> tmp((size_t) n);
    read_tensor_range(tr, 0, (size_t) n * sizeof(float), tmp.data(), what);
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = axera_f32_to_bf16_rne(tmp[(size_t) i]);
    }
}

struct layer_range_tracker {
    int   fd  = -1;
    off_t lo  = 0;
    off_t hi  = 0;
    bool  has = false;
    void add(const tensor_ref & tr) {
        if (tr.fd < 0 || tr.nbytes == 0) {
            return;
        }
        if (!has) {
            fd  = tr.fd;
            lo  = tr.foff;
            hi  = tr.foff + (off_t) tr.nbytes;
            has = true;
        } else if (tr.fd == fd) {
            lo = std::min(lo, tr.foff);
            hi = std::max(hi, tr.foff + (off_t) tr.nbytes);
        }
    }
    void drop(const build_ops & ops) const {
        if (has && ops.fadvise_dontneed && hi > lo) {
            ops.fadvise_dontneed(fd, lo, hi - lo);
        }
    }
};

// --- GGUF header reader helpers ---
struct buf_reader {
    int                   fd  = -1;
    off_t                 pos = 0;
    std::vector<uint8_t>  buf;
    size_t                cur = 0;
    size_t                len = 0;

    explicit buf_reader(int f) : fd(f), buf(1u << 20) {}

    void read_bytes(void * dst, size_t n) {
        uint8_t * out = (uint8_t *) dst;
        while (n > 0) {
            if (cur == len) {
                const ssize_t r = pread(fd, buf.data(), buf.size(), pos);
                if (r <= 0) {
                    throw std::runtime_error("q4e_gguf: unexpected EOF while parsing GGUF header");
                }
                pos += r;
                cur = 0;
                len = (size_t) r;
            }
            const size_t k = std::min(n, len - cur);
            memcpy(out, buf.data() + cur, k);
            out += k;
            cur += k;
            n -= k;
        }
    }
    void skip_bytes(size_t n) {
        const size_t avail = len - cur;
        if (n <= avail) {
            cur += n;
            return;
        }
        n -= avail;
        cur = len = 0;
        pos += (off_t) n;
    }
    uint64_t tell() const { return (uint64_t) pos - (uint64_t) (len - cur); }

    template <typename T> T read_pod() {
        T v;
        read_bytes(&v, sizeof(T));
        return v;
    }
    std::string read_str() {
        const uint64_t n = read_pod<uint64_t>();
        std::string    s((size_t) n, '\0');
        if (n > 0) {
            read_bytes(&s[0], (size_t) n);
        }
        return s;
    }
};

size_t gguf_scalar_size(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;   // U8, I8, BOOL
        case 2: case 3: return 2;           // U16, I16
        case 4: case 5: case 6: return 4;   // U32, I32, F32
        case 10: case 11: case 12: return 8; // U64, I64, F64
        default: return 0;
    }
}

void gguf_skip_val(buf_reader & r, uint32_t vt) {
    if (vt == 8) {
        const uint64_t n = r.read_pod<uint64_t>();
        r.skip_bytes((size_t) n);
        return;
    }
    if (vt == 9) {
        const uint32_t et  = r.read_pod<uint32_t>();
        const uint64_t cnt = r.read_pod<uint64_t>();
        const size_t   sz  = gguf_scalar_size(et);
        if (sz > 0) {
            r.skip_bytes(sz * (size_t) cnt);
        } else {
            for (uint64_t i = 0; i < cnt; ++i) {
                gguf_skip_val(r, et);
            }
        }
        return;
    }
    const size_t sz = gguf_scalar_size(vt);
    if (sz == 0) {
        throw std::runtime_error("q4e_gguf: unknown GGUF value type " + std::to_string(vt));
    }
    r.skip_bytes(sz);
}

int64_t gguf_read_int_scalar(buf_reader & r, uint32_t vt) {
    switch (vt) {
        case 0: return (int64_t) r.read_pod<uint8_t>();
        case 1: return (int64_t) r.read_pod<int8_t>();
        case 2: return (int64_t) r.read_pod<uint16_t>();
        case 3: return (int64_t) r.read_pod<int16_t>();
        case 4: return (int64_t) r.read_pod<uint32_t>();
        case 5: return (int64_t) r.read_pod<int32_t>();
        case 10: return (int64_t) r.read_pod<uint64_t>();
        case 11: return r.read_pod<int64_t>();
        default:
            gguf_skip_val(r, vt);
            return 0;
    }
}

std::vector<int64_t> gguf_read_int_array(buf_reader & r, uint32_t vt) {
    if (vt != 9) {
        gguf_skip_val(r, vt);
        return {};
    }
    const uint32_t       et  = r.read_pod<uint32_t>();
    const uint64_t       cnt = r.read_pod<uint64_t>();
    std::vector<int64_t> out;
    out.reserve((size_t) cnt);
    for (uint64_t i = 0; i < cnt; ++i) {
        out.push_back(gguf_read_int_scalar(r, et));
    }
    return out;
}

size_t ggml_type_nbytes(int ty, int64_t ne) {
    switch (ty) {
        case TTYPE_F32:   return (size_t) ne * 4;
        case 1:           return (size_t) ne * 2;        // F16
        case TTYPE_Q8_0:  return (size_t) (ne / 32) * 34;
        case TTYPE_BF16:  return (size_t) ne * 2;
        case TTYPE_NVFP4: return (size_t) (ne / 64) * 36;
        case 39:          return (size_t) (ne / 32) * 17; // MXFP4
        case 43:          return (size_t) (ne / 32) * 33; // MXFP8
        default:          return 0;
    }
}

}  // namespace

gguf_file::~gguf_file() {
    close_file();
}

void gguf_file::close_file() {
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
}

void gguf_file::open_index(const std::string & gguf_path) {
    close_file();
    tensors.clear();
    ple  = ple_metadata{};
    path = gguf_path;
    fd   = open(gguf_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("q4e_gguf: cannot open " + gguf_path + ": " + strerror(errno));
    }
    buf_reader r(fd);
    char       magic[4];
    r.read_bytes(magic, 4);
    if (memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("q4e_gguf: not a GGUF file: " + gguf_path);
    }
    const uint32_t ver       = r.read_pod<uint32_t>();
    const uint64_t n_tensors = r.read_pod<uint64_t>();
    const uint64_t n_kv      = r.read_pod<uint64_t>();
    if (ver < 2 || ver > 3) {
        throw std::runtime_error("q4e_gguf: unsupported GGUF version " + std::to_string(ver));
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string k  = r.read_str();
        const uint32_t    vt = r.read_pod<uint32_t>();
        if (k == "general.alignment") {
            alignment = (uint64_t) std::max<int64_t>(1, gguf_read_int_scalar(r, vt));
        } else if (k == "qwen4exp.rope.freq_base") {
            if (vt == 6) {
                ple.rope_theta = (double) r.read_pod<float>();
            } else if (vt == 12) {
                ple.rope_theta = r.read_pod<double>();
            } else {
                gguf_skip_val(r, vt);
            }
        } else if (k == "qwen4exp.ple.ngram_size") {
            ple.ngram_size = (int) gguf_read_int_scalar(r, vt);
        } else if (k == "qwen4exp.ple.heads_per_ngram") {
            ple.heads_per_ngram = (int) gguf_read_int_scalar(r, vt);
        } else if (k == "qwen4exp.ple.eos_token_id") {
            ple.eos_token_id = (int32_t) gguf_read_int_scalar(r, vt);
        } else if (k == "qwen4exp.ple.image_token_id") {
            ple.image_token_id = (int32_t) gguf_read_int_scalar(r, vt);
        } else if (k == "qwen4exp.ple.layers") {
            const auto v = gguf_read_int_array(r, vt);
            if (!v.empty()) {
                ple.ple_layer = (int) v[0];
            }
        } else if (k == "qwen4exp.ple.layer_multipliers") {
            ple.layer_multipliers = gguf_read_int_array(r, vt);
        } else if (k == "qwen4exp.ple.head_offsets") {
            ple.head_offsets = gguf_read_int_array(r, vt);
        } else if (k == "qwen4exp.ple.head_vocab_sizes") {
            ple.head_vocab_sizes = gguf_read_int_array(r, vt);
        } else {
            gguf_skip_val(r, vt);
        }
    }
    ple.valid = ple.ngram_size > 0 && ple.heads_per_ngram > 0 &&
                !ple.layer_multipliers.empty() && !ple.head_offsets.empty() &&
                ple.head_offsets.size() == ple.head_vocab_sizes.size();

    struct raw_info {
        std::string name;
        int64_t     ne[4] = { 1, 1, 1, 1 };
        int         type  = 0;
        uint64_t    off   = 0;
    };
    std::vector<raw_info> infos;
    infos.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        raw_info ri;
        ri.name        = r.read_str();
        const uint32_t nd = r.read_pod<uint32_t>();
        for (uint32_t d = 0; d < nd; ++d) {
            const uint64_t dim = r.read_pod<uint64_t>();
            if (d < 4) {
                ri.ne[d] = (int64_t) dim;
            }
        }
        ri.type = (int) r.read_pod<uint32_t>();
        ri.off  = r.read_pod<uint64_t>();
        infos.push_back(std::move(ri));
    }
    const uint64_t hdr_end = r.tell();
    data_off               = ((hdr_end + alignment - 1) / alignment) * alignment;

    for (const raw_info & ri : infos) {
        tensor_ref tr;
        for (int d = 0; d < 4; ++d) {
            tr.ne[d] = ri.ne[d];
        }
        tr.type   = ri.type;
        tr.nbytes = ggml_type_nbytes(ri.type, tr.ne[0] * tr.ne[1] * tr.ne[2] * tr.ne[3]);
        tr.fd     = fd;
        tr.foff   = (off_t) (data_off + ri.off);
        tensors.emplace(ri.name, tr);
    }
}

// Derive all geometry dimensions from the GGUF tensors + model_spec.
struct main_geom {
    int64_t L, G, Q, ple_l;
    int64_t H, B, hc_dim, hc_lr, V;
    int64_t E, ff_exp, ff_shexp;
    int64_t gdn_k, gdn_v, gdn_vh, gdn_kh, gdn_hd, gdn_conv;
    int64_t qsa_q, qsa_kv, qsa_o_in, qsa_hd, qsa_idx_q, qsa_idx_k, qsa_idx_hd;
};

static main_geom derive_main_geom(const std::map<std::string, tensor_ref> & t, const model_spec & spec) {
    main_geom g{};
    g.L     = spec.n_layers;
    g.G     = spec.n_gdn;
    g.Q     = spec.n_qsa;
    g.ple_l = spec.ple_layer;
    g.H     = spec.hidden;
    g.B     = spec.branches;
    g.hc_dim = g.H * g.B;
    g.V     = spec.vocab;

    int first_gdn = -1, first_qsa = -1;
    for (int i = 0; i < spec.n_layers; ++i) {
        if (!spec.layer_qsa[(size_t) i] && first_gdn < 0) first_gdn = i;
        if (spec.layer_qsa[(size_t) i] && first_qsa < 0) first_qsa = i;
    }
    if (first_gdn < 0 || first_qsa < 0) {
        throw std::runtime_error("q4e_gguf: model must have both GDN and QSA layers");
    }

    const auto & hc_down = req_tensor(t, blk_name(0, "hc_attn_down.weight"));
    g.hc_lr = hc_down.ne[1];

    const auto & ed = req_tensor(t, blk_name(0, "ffn_down_exps.weight"));
    g.ff_exp = ed.ne[0];
    g.E      = ed.ne[2];

    const auto & sh_g = req_tensor(t, blk_name(0, "ffn_gate_shexp.weight"));
    g.ff_shexp = sh_g.ne[1];

    const auto & ssm_a = req_tensor(t, blk_name(first_gdn, "ssm_a"));
    const auto & ssm_n = req_tensor(t, blk_name(first_gdn, "ssm_norm.weight"));
    const auto & ssm_c = req_tensor(t, blk_name(first_gdn, "ssm_conv1d.weight"));
    const auto & gate  = req_tensor(t, blk_name(first_gdn, "attn_gate.weight"));
    const auto & qkv   = req_tensor(t, blk_name(first_gdn, "attn_qkv.weight"));
    g.gdn_vh   = ssm_a.ne[0];
    g.gdn_hd   = ssm_n.ne[0];
    g.gdn_conv = ssm_c.ne[0];
    g.gdn_v    = gate.ne[1];
    g.gdn_k    = (qkv.ne[1] - g.gdn_v) / 2;
    g.gdn_kh   = g.gdn_k / g.gdn_hd;

    const auto & qq = req_tensor(t, blk_name(first_qsa, "attn_q.weight"));
    const auto & qk = req_tensor(t, blk_name(first_qsa, "attn_k.weight"));
    const auto & qo = req_tensor(t, blk_name(first_qsa, "attn_output.weight"));
    const auto & qn = req_tensor(t, blk_name(first_qsa, "attn_q_norm.weight"));
    const auto & iq = req_tensor(t, blk_name(first_qsa, "indexer.q_proj.weight"));
    const auto & ik = req_tensor(t, blk_name(first_qsa, "indexer.k_proj.weight"));
    const auto & in = req_tensor(t, blk_name(first_qsa, "indexer.q_norm.weight"));
    g.qsa_q      = qq.ne[1];
    g.qsa_kv     = qk.ne[1];
    g.qsa_o_in   = qo.ne[0];
    g.qsa_hd     = qn.ne[0];
    g.qsa_idx_q  = iq.ne[1];
    g.qsa_idx_k  = ik.ne[1];
    g.qsa_idx_hd = in.ne[0];

    return g;
}

std::map<std::string, size_t> compute_main_bank_sizes(const std::map<std::string, tensor_ref> & t,
                                                      const model_spec & spec) {
    const main_geom g = derive_main_geom(t, spec);
    std::map<std::string, size_t> m;
    auto add = [&](const char * name, size_t bytes) { m[name] = bytes; };
    auto add_nv = [&](const char * base, int64_t count, int64_t rows, int64_t K) {
        m[base]                          = (size_t) count * (size_t) rows * (size_t) (K / 2);
        m[std::string(base) + "_scale"]  = (size_t) count * (size_t) rows * (size_t) (K / 16);
        m[std::string(base) + "_scale2"] = (size_t) count * 4;
    };

    // Final HC & lm_head
    add("final_hc_norm",        (size_t) g.hc_dim * 4);
    if (spec.hc_nvfp4) {
        add_nv("final_hc_down", 1, g.hc_lr,  g.hc_dim);
        add_nv("final_hc_up",   1, g.hc_dim, g.hc_lr);
    } else {
        add("final_hc_down",        (size_t) g.hc_lr * g.hc_dim);
        add("final_hc_down_scale",  (size_t) g.hc_lr * (g.hc_dim / 32));
        add("final_hc_up",          (size_t) g.hc_dim * g.hc_lr);
        add("final_hc_up_scale",    (size_t) g.hc_dim * (g.hc_lr / 32));
    }
    add("lm_head",              (size_t) g.V * g.H);
    add("lm_head_scale",        (size_t) g.V * (g.H / 32));

    // Per-layer HC (attn & ffn)
    add("hc_attn_norm",         (size_t) g.L * g.hc_dim * 4);
    add("hc_attn_inject",       (size_t) g.L * g.B * g.hc_dim * 2);
    add("hc_ffn_norm",          (size_t) g.L * g.hc_dim * 4);
    add("hc_ffn_inject",        (size_t) g.L * g.B * g.hc_dim * 2);
    if (spec.hc_nvfp4) {
        add_nv("hc_attn_down", g.L, g.hc_lr,  g.hc_dim);
        add_nv("hc_attn_up",   g.L, g.hc_dim, g.hc_lr);
        add_nv("hc_ffn_down",  g.L, g.hc_lr,  g.hc_dim);
        add_nv("hc_ffn_up",    g.L, g.hc_dim, g.hc_lr);
    } else {
        add("hc_attn_down",         (size_t) g.L * g.hc_lr * g.hc_dim);
        add("hc_attn_down_scale",   (size_t) g.L * g.hc_lr * (g.hc_dim / 32));
        add("hc_attn_up",           (size_t) g.L * g.hc_dim * g.hc_lr);
        add("hc_attn_up_scale",     (size_t) g.L * g.hc_dim * (g.hc_lr / 32));
        add("hc_ffn_down",          (size_t) g.L * g.hc_lr * g.hc_dim);
        add("hc_ffn_down_scale",    (size_t) g.L * g.hc_lr * (g.hc_dim / 32));
        add("hc_ffn_up",            (size_t) g.L * g.hc_dim * g.hc_lr);
        add("hc_ffn_up_scale",      (size_t) g.L * g.hc_dim * (g.hc_lr / 32));
    }

    // MoE routed experts (NVFP4) + route + shared expert (MXFP8 or NVFP4)
    add("moe_expert_down",           (size_t) g.L * g.E * g.H * (g.ff_exp / 2));
    add("moe_expert_down_scale",     (size_t) g.L * g.E * g.H * (g.ff_exp / 16));
    add("moe_expert_down_scale2",    (size_t) g.L * g.E * 4);
    add("moe_expert_gate_up",        (size_t) g.L * g.E * (2 * g.ff_exp) * (g.H / 2));
    add("moe_expert_gate_up_scale",  (size_t) g.L * g.E * (2 * g.ff_exp) * (g.H / 16));
    add("moe_expert_gate_up_scale2", (size_t) g.L * g.E * 2 * 4);
    add("moe_route",                 (size_t) g.L * g.E * g.H * 2);
    add("moe_route_scale",           (size_t) g.L * g.E * 4);
    add("moe_route_scale2",          (size_t) g.L * 4);
    add("moe_shared_gate",           (size_t) g.L * g.H * 2);
    if (spec.shared_nvfp4) {
        add_nv("moe_shared_gate_proj", g.L, g.ff_shexp, g.H);
        add_nv("moe_shared_up_proj",   g.L, g.ff_shexp, g.H);
        add_nv("moe_shared_down_proj", g.L, g.H,        g.ff_shexp);
    } else {
        add("moe_shared_gate_proj",      (size_t) g.L * g.ff_shexp * g.H);
        add("moe_shared_gate_proj_scale",(size_t) g.L * g.ff_shexp * (g.H / 32));
        add("moe_shared_up_proj",        (size_t) g.L * g.ff_shexp * g.H);
        add("moe_shared_up_proj_scale",  (size_t) g.L * g.ff_shexp * (g.H / 32));
        add("moe_shared_down_proj",      (size_t) g.L * g.H * g.ff_shexp);
        add("moe_shared_down_proj_scale",(size_t) g.L * g.H * (g.ff_shexp / 32));
    }

    // GDN (30 layers)
    add("gdn_a_log",        (size_t) g.G * g.gdn_vh * 4);
    add("gdn_dt_bias",      (size_t) g.G * g.gdn_vh * 4);
    add("gdn_o_norm",       (size_t) g.G * g.gdn_hd * 4);
    add("gdn_w_a",          (size_t) g.G * g.gdn_vh * g.H * 2);
    add("gdn_w_b",          (size_t) g.G * g.gdn_vh * g.H * 2);
    add("gdn_w_q_conv",     (size_t) g.G * g.gdn_k * g.gdn_conv * 2);
    add("gdn_w_k_conv",     (size_t) g.G * g.gdn_k * g.gdn_conv * 2);
    add("gdn_w_v_conv",     (size_t) g.G * g.gdn_v * g.gdn_conv * 2);
    add("gdn_w_q",          (size_t) g.G * g.gdn_k * (g.H / 2));
    add("gdn_w_q_scale",    (size_t) g.G * g.gdn_k * (g.H / 16));
    add("gdn_w_q_scale2",   (size_t) g.G * 4);
    add("gdn_w_k",          (size_t) g.G * g.gdn_k * (g.H / 2));
    add("gdn_w_k_scale",    (size_t) g.G * g.gdn_k * (g.H / 16));
    add("gdn_w_k_scale2",   (size_t) g.G * 4);
    add("gdn_w_v",          (size_t) g.G * g.gdn_v * (g.H / 2));
    add("gdn_w_v_scale",    (size_t) g.G * g.gdn_v * (g.H / 16));
    add("gdn_w_v_scale2",   (size_t) g.G * 4);
    add("gdn_w_z",          (size_t) g.G * g.gdn_v * (g.H / 2));
    add("gdn_w_z_scale",    (size_t) g.G * g.gdn_v * (g.H / 16));
    add("gdn_w_z_scale2",   (size_t) g.G * 4);
    add("gdn_w_o",          (size_t) g.G * g.H * (g.gdn_v / 2));
    add("gdn_w_o_scale",    (size_t) g.G * g.H * (g.gdn_v / 16));
    add("gdn_w_o_scale2",   (size_t) g.G * 4);

    // QSA (10 layers)
    add("qsa_q_norm",           (size_t) g.Q * g.qsa_hd * 4);
    add("qsa_k_norm",           (size_t) g.Q * g.qsa_hd * 4);
    add("qsa_index_q_norm",     (size_t) g.Q * g.qsa_idx_hd * 4);
    add("qsa_index_k_norm",     (size_t) g.Q * g.qsa_idx_hd * 4);
    if (spec.qsa_nvfp4) {
        add_nv("qsa_w_q", g.Q, g.qsa_q,  g.H);
        add_nv("qsa_w_k", g.Q, g.qsa_kv, g.H);
        add_nv("qsa_w_v", g.Q, g.qsa_kv, g.H);
        add_nv("qsa_w_o", g.Q, g.H,      g.qsa_o_in);
    } else {
        add("qsa_w_q",              (size_t) g.Q * g.qsa_q * g.H);
        add("qsa_w_q_scale",        (size_t) g.Q * g.qsa_q * (g.H / 32));
        add("qsa_w_k",              (size_t) g.Q * g.qsa_kv * g.H);
        add("qsa_w_k_scale",        (size_t) g.Q * g.qsa_kv * (g.H / 32));
        add("qsa_w_v",              (size_t) g.Q * g.qsa_kv * g.H);
        add("qsa_w_v_scale",        (size_t) g.Q * g.qsa_kv * (g.H / 32));
        add("qsa_w_o",              (size_t) g.Q * g.H * g.qsa_o_in);
        add("qsa_w_o_scale",        (size_t) g.Q * g.H * (g.qsa_o_in / 32));
    }
    const int64_t iqk = g.qsa_idx_q + g.qsa_idx_k;
    add("qsa_w_index_qk",       (size_t) g.Q * iqk * g.H);
    add("qsa_w_index_qk_scale", (size_t) g.Q * iqk * (g.H / 32));

    // PLE (single layer)
    add("ple_conv",        (size_t) g.hc_dim * g.gdn_conv * 2);
    add("ple_norm_conv",   (size_t) g.hc_dim * 4);
    add("ple_norm_key",    (size_t) g.hc_dim * 4);
    add("ple_norm_query",  (size_t) g.hc_dim * 4);
    add("ple_key",         (size_t) g.hc_dim * g.H);
    add("ple_key_scale",   (size_t) g.hc_dim * (g.H / 32));
    add("ple_value",       (size_t) g.H * g.H);
    add("ple_value_scale", (size_t) g.H * (g.H / 32));

    return m;
}

build_stats build_main_banks(const std::map<std::string, tensor_ref> & t,
                             const model_spec & spec,
                             const build_ops & ops) {
    const double    t_start = now_sec();
    const main_geom g       = derive_main_geom(t, spec);
    const auto      sizes   = compute_main_bank_sizes(t, spec);

    if (ops.expected_bytes) {
        for (const auto & [name, want] : *ops.expected_bytes) {
            auto it = sizes.find(name);
            if (it == sizes.end()) {
                throw std::runtime_error("q4e_gguf: expected bank not produced by GGUF builder: " + name);
            }
            if (it->second != want) {
                throw std::runtime_error("q4e_gguf: bank " + name + " computed " + std::to_string(it->second) +
                                         " B, expected " + std::to_string(want) + " B");
            }
        }
    }

    std::map<std::string, uint8_t *> ptrs;
    size_t total_cmm = 0;
    for (const auto & [name, bytes] : sizes) {
        ptrs[name] = ops.alloc_bank(name, bytes);
        total_cmm += bytes;
    }

    auto B  = [&](const char * name) -> uint8_t * { return ptrs.at(name); };
    auto BF = [&](const char * name) -> float * { return (float *) ptrs.at(name); };
    auto BU = [&](const char * name) -> uint16_t * { return (uint16_t *) ptrs.at(name); };

    if (ops.log_info) {
        char msg[256];
        snprintf(msg, sizeof(msg), "axera qwen4exp: building %zu weight banks (%.3f GiB) directly from GGUF",
                 sizes.size(), total_cmm / 1073741824.0);
        ops.log_info(msg);
    }

    // --- Pass 1: Region A (0 .. 18.12 GB) - MoE NVFP4 routed experts in ascending file offset order ---
    const double t_moe0 = now_sec();
    {
        const size_t down_layer_q = (size_t) g.E * (size_t) g.H * (size_t) (g.ff_exp / 2);
        const size_t down_layer_s = (size_t) g.E * (size_t) g.H * (size_t) (g.ff_exp / 16);
        const size_t down_exp_q   = (size_t) g.H * (size_t) (g.ff_exp / 2);
        const size_t down_exp_s   = (size_t) g.H * (size_t) (g.ff_exp / 16);
        const size_t down_exp_src = (size_t) g.H * (size_t) (g.ff_exp / 64) * 36;

        const size_t gu_layer_q   = (size_t) g.E * (size_t) (2 * g.ff_exp) * (size_t) (g.H / 2);
        const size_t gu_layer_s   = (size_t) g.E * (size_t) (2 * g.ff_exp) * (size_t) (g.H / 16);
        const size_t gu_exp_q     = (size_t) (2 * g.ff_exp) * (size_t) (g.H / 2);
        const size_t gu_exp_s     = (size_t) (2 * g.ff_exp) * (size_t) (g.H / 16);
        const size_t gu_exp_src   = (size_t) (2 * g.ff_exp) * (size_t) (g.H / 64) * 36;

        for (int il = 0; il < (int) g.L; ++il) {
            const auto & wd  = req_tensor(t, blk_name(il, "ffn_down_exps.weight"));
            const auto & wds = req_tensor(t, blk_name(il, "ffn_down_exps.scale"));
            const auto & wg  = req_tensor(t, blk_name(il, "ffn_gate_up_exps.weight"));
            const auto & wgs = req_tensor(t, blk_name(il, "ffn_gate_up_exps.scale"));
            if (wd.type != TTYPE_NVFP4 || wg.type != TTYPE_NVFP4) {
                throw std::runtime_error("q4e_gguf: layer " + std::to_string(il) + " MoE experts must be NVFP4");
            }

            layer_range_tracker rng;
            rng.add(wds);
            rng.add(wgs);

            // Down experts (256 experts x 576 KiB = 144 MiB)
            uint8_t * dq_layer = B("moe_expert_down") + (size_t) il * down_layer_q;
            uint8_t * ds_layer = B("moe_expert_down_scale") + (size_t) il * down_layer_s;
            bool down_used_bulk = false;
            if (wd.fd >= 0 && ops.bulk_read) {
                down_used_bulk = ops.bulk_read(wd.fd, wd.foff, (size_t) g.E * down_exp_src, down_exp_src,
                    [&](size_t e0, const uint8_t * data, size_t n_e) {
                        ops.parallel_for((int64_t) n_e, [&](int64_t ei) {
                            const size_t e = e0 + (size_t) ei;
                            uint8_t * dq = dq_layer + e * down_exp_q;
                            uint8_t * ds = ds_layer + e * down_exp_s;
                            const uint8_t * src = data + (size_t) ei * down_exp_src;
                            for (int64_t r = 0; r < g.H; ++r) {
                                axera_unpack_nvfp4_row_fast(src + (size_t) r * (size_t) (g.ff_exp / 64) * 36,
                                                            g.ff_exp,
                                                            dq + (size_t) r * (size_t) (g.ff_exp / 2),
                                                            ds + (size_t) r * (size_t) (g.ff_exp / 16));
                            }
                        });
                    });
            }
            if (!down_used_bulk) {
                rng.add(wd);
                ops.parallel_for(g.E, [&](int64_t e) {
                    uint8_t * dq = dq_layer + (size_t) e * down_exp_q;
                    uint8_t * ds = ds_layer + (size_t) e * down_exp_s;
                    if (wd.fd >= 0) {
                        thread_local std::vector<uint8_t> ebuf;
                        if (ebuf.size() < down_exp_src) {
                            ebuf.resize(down_exp_src);
                        }
                        pread_exact(wd.fd, ebuf.data(), down_exp_src, wd.foff + (off_t) ((size_t) e * down_exp_src),
                                    "ffn_down_exps");
                        for (int64_t r = 0; r < g.H; ++r) {
                            axera_unpack_nvfp4_row_fast(ebuf.data() + (size_t) r * (size_t) (g.ff_exp / 64) * 36,
                                                        g.ff_exp,
                                                        dq + (size_t) r * (size_t) (g.ff_exp / 2),
                                                        ds + (size_t) r * (size_t) (g.ff_exp / 16));
                        }
                    } else {
                        const uint8_t * src = wd.ptr + (size_t) e * down_exp_src;
                        for (int64_t r = 0; r < g.H; ++r) {
                            axera_unpack_nvfp4_row_fast(src + (size_t) r * (size_t) (g.ff_exp / 64) * 36,
                                                        g.ff_exp,
                                                        dq + (size_t) r * (size_t) (g.ff_exp / 2),
                                                        ds + (size_t) r * (size_t) (g.ff_exp / 16));
                        }
                    }
                });
            }
            read_tensor_range(wds, 0, (size_t) g.E * sizeof(float),
                              BF("moe_expert_down_scale2") + (size_t) il * (size_t) g.E, "ffn_down_exps.scale");
            if (ops.flush_slice) {
                ops.flush_slice("moe_expert_down",       (size_t) il * down_layer_q, down_layer_q);
                ops.flush_slice("moe_expert_down_scale", (size_t) il * down_layer_s, down_layer_s);
            }

            // Gate-Up experts (256 experts x 1152 KiB = 288 MiB)
            uint8_t * gq_layer = B("moe_expert_gate_up") + (size_t) il * gu_layer_q;
            uint8_t * gs_layer = B("moe_expert_gate_up_scale") + (size_t) il * gu_layer_s;
            bool gu_used_bulk = false;
            if (wg.fd >= 0 && ops.bulk_read) {
                gu_used_bulk = ops.bulk_read(wg.fd, wg.foff, (size_t) g.E * gu_exp_src, gu_exp_src,
                    [&](size_t e0, const uint8_t * data, size_t n_e) {
                        ops.parallel_for((int64_t) n_e, [&](int64_t ei) {
                            const size_t e = e0 + (size_t) ei;
                            uint8_t * dq = gq_layer + e * gu_exp_q;
                            uint8_t * ds = gs_layer + e * gu_exp_s;
                            const uint8_t * src = data + (size_t) ei * gu_exp_src;
                            for (int64_t r = 0; r < 2 * g.ff_exp; ++r) {
                                axera_unpack_nvfp4_row_fast(src + (size_t) r * (size_t) (g.H / 64) * 36,
                                                            g.H,
                                                            dq + (size_t) r * (size_t) (g.H / 2),
                                                            ds + (size_t) r * (size_t) (g.H / 16));
                            }
                        });
                    });
            }
            if (!gu_used_bulk) {
                rng.add(wg);
                ops.parallel_for(g.E, [&](int64_t e) {
                    uint8_t * dq = gq_layer + (size_t) e * gu_exp_q;
                    uint8_t * ds = gs_layer + (size_t) e * gu_exp_s;
                    if (wg.fd >= 0) {
                        thread_local std::vector<uint8_t> ebuf;
                        if (ebuf.size() < gu_exp_src) {
                            ebuf.resize(gu_exp_src);
                        }
                        pread_exact(wg.fd, ebuf.data(), gu_exp_src, wg.foff + (off_t) ((size_t) e * gu_exp_src),
                                    "ffn_gate_up_exps");
                        for (int64_t r = 0; r < 2 * g.ff_exp; ++r) {
                            axera_unpack_nvfp4_row_fast(ebuf.data() + (size_t) r * (size_t) (g.H / 64) * 36,
                                                        g.H,
                                                        dq + (size_t) r * (size_t) (g.H / 2),
                                                        ds + (size_t) r * (size_t) (g.H / 16));
                        }
                    } else {
                        const uint8_t * src = wg.ptr + (size_t) e * gu_exp_src;
                        for (int64_t r = 0; r < 2 * g.ff_exp; ++r) {
                            axera_unpack_nvfp4_row_fast(src + (size_t) r * (size_t) (g.H / 64) * 36,
                                                        g.H,
                                                        dq + (size_t) r * (size_t) (g.H / 2),
                                                        ds + (size_t) r * (size_t) (g.H / 16));
                        }
                    }
                });
            }
            std::vector<float> gu_sc((size_t) g.E);
            read_tensor_range(wgs, 0, (size_t) g.E * sizeof(float), gu_sc.data(), "ffn_gate_up_exps.scale");
            float * gu_s2_dst = BF("moe_expert_gate_up_scale2") + (size_t) il * (size_t) g.E * 2;
            for (int64_t e = 0; e < g.E; ++e) {
                gu_s2_dst[2 * e + 0] = gu_sc[(size_t) e];
                gu_s2_dst[2 * e + 1] = gu_sc[(size_t) e];
            }
            if (ops.flush_slice) {
                ops.flush_slice("moe_expert_gate_up",       (size_t) il * gu_layer_q, gu_layer_q);
                ops.flush_slice("moe_expert_gate_up_scale", (size_t) il * gu_layer_s, gu_layer_s);
            }
            rng.drop(ops);

            if (ops.log_info && ((il + 1) % 8 == 0 || il + 1 == (int) g.L)) {
                char msg[192];
                snprintf(msg, sizeof(msg), "axera qwen4exp: GGUF MoE NVFP4 %d/%d layers (%.2f GiB), %.1f s",
                         il + 1, (int) g.L,
                         ((double) (il + 1) * (down_layer_q + down_layer_s + gu_layer_q + gu_layer_s)) / 1073741824.0,
                         now_sec() - t_start);
                ops.log_info(msg);
            }
        }
    }
    const double t_moe1 = now_sec();

    // --- Pass 2: Region B (39.88 .. 45.02 GB) - Dense 40L in ascending layer order ---
    // Precompute GDN V-head tiled permutation tables once.
    const int64_t v_ratio = g.gdn_vh / g.gdn_kh;
    auto tiled = [&](int64_t h) -> int64_t {
        return (h % v_ratio) * g.gdn_kh + (h / v_ratio);
    };
    std::vector<int64_t> v_row_perm((size_t) g.gdn_v);
    for (int64_t r = 0; r < g.gdn_v; ++r) {
        v_row_perm[(size_t) r] = tiled(r / g.gdn_hd) * g.gdn_hd + (r % g.gdn_hd);
    }
    std::vector<int64_t> o_blk_perm((size_t) (g.gdn_v / 16));
    const int64_t        hb = g.gdn_hd / 16;
    for (int64_t b = 0; b < g.gdn_v / 16; ++b) {
        o_blk_perm[(size_t) b] = tiled(b / hb) * hb + (b % hb);
    }

    // Reused scratch buffer (max 32 MiB for attn_qkv) -> zero repeated heap allocs!
    std::vector<uint8_t> gdn_buf;
    gdn_buf.reserve((size_t) (g.gdn_k * 2 + g.gdn_v) * (size_t) g.H * 2);

    // Initialize constant route scales (1.0f)
    {
        float * rs  = BF("moe_route_scale");
        float * rs2 = BF("moe_route_scale2");
        std::fill(rs, rs + (size_t) g.L * (size_t) g.E, 1.0f);
        std::fill(rs2, rs2 + (size_t) g.L, 1.0f);
    }

    int gi = 0, qi = 0;
    for (int il = 0; il < (int) g.L; ++il) {
        layer_range_tracker rng;

        // 1. HC Attn
        {
            const auto & t_inj  = req_tensor(t, blk_name(il, "hc_attn_inject.weight"));
            const auto & t_norm = req_tensor(t, blk_name(il, "hc_attn_norm.weight"));
            const auto & t_dn   = req_tensor(t, blk_name(il, "hc_attn_down.weight"));
            const auto & t_up   = req_tensor(t, blk_name(il, "hc_attn_up.weight"));
            rng.add(t_inj); rng.add(t_norm); rng.add(t_dn); rng.add(t_up);

            read_tensor_range(t_inj, 0, (size_t) g.B * (size_t) g.hc_dim * 2,
                              B("hc_attn_inject") + (size_t) il * (size_t) g.B * (size_t) g.hc_dim * 2,
                              "hc_attn_inject");
            copy_norm_f32(t_norm, BF("hc_attn_norm") + (size_t) il * (size_t) g.hc_dim, -1.0f, "hc_attn_norm");
            if (spec.hc_nvfp4) {
                BF("hc_attn_down_scale2")[il] = convert_bf16_tensor_to_nvfp4(
                    t_dn,
                    B("hc_attn_down") + (size_t) il * (size_t) g.hc_lr * (size_t) (g.hc_dim / 2),
                    B("hc_attn_down_scale") + (size_t) il * (size_t) g.hc_lr * (size_t) (g.hc_dim / 16),
                    nullptr, nullptr, gdn_buf, ops, "hc_attn_down");
                BF("hc_attn_up_scale2")[il] = convert_bf16_tensor_to_nvfp4(
                    t_up,
                    B("hc_attn_up") + (size_t) il * (size_t) g.hc_dim * (size_t) (g.hc_lr / 2),
                    B("hc_attn_up_scale") + (size_t) il * (size_t) g.hc_dim * (size_t) (g.hc_lr / 16),
                    nullptr, nullptr, gdn_buf, ops, "hc_attn_up");
            } else {
                convert_bf16_to_mxfp8(t_dn,
                                      B("hc_attn_down") + (size_t) il * (size_t) g.hc_lr * (size_t) g.hc_dim,
                                      B("hc_attn_down_scale") + (size_t) il * (size_t) g.hc_lr * (size_t) (g.hc_dim / 32),
                                      ops, "hc_attn_down");
                convert_bf16_to_mxfp8(t_up,
                                      B("hc_attn_up") + (size_t) il * (size_t) g.hc_dim * (size_t) g.hc_lr,
                                      B("hc_attn_up_scale") + (size_t) il * (size_t) g.hc_dim * (size_t) (g.hc_lr / 32),
                                      ops, "hc_attn_up");
            }
        }

        // 2. Token mixer: GDN or QSA
        if (!spec.layer_qsa[(size_t) il]) {
            const auto & t_a     = req_tensor(t, blk_name(il, "ssm_a"));
            const auto & t_conv  = req_tensor(t, blk_name(il, "ssm_conv1d.weight"));
            const auto & t_dt    = req_tensor(t, blk_name(il, "ssm_dt.bias"));
            const auto & t_alpha = req_tensor(t, blk_name(il, "ssm_alpha.weight"));
            const auto & t_beta  = req_tensor(t, blk_name(il, "ssm_beta.weight"));
            const auto & t_qkv   = req_tensor(t, blk_name(il, "attn_qkv.weight"));
            const auto & t_gate  = req_tensor(t, blk_name(il, "attn_gate.weight"));
            const auto & t_norm  = req_tensor(t, blk_name(il, "ssm_norm.weight"));
            const auto & t_out   = req_tensor(t, blk_name(il, "ssm_out.weight"));
            rng.add(t_a); rng.add(t_conv); rng.add(t_dt); rng.add(t_alpha); rng.add(t_beta);
            rng.add(t_qkv); rng.add(t_gate); rng.add(t_norm); rng.add(t_out);

            // a_log = log(-ssm_a)[tiled]
            {
                std::vector<float> a((size_t) g.gdn_vh);
                read_tensor_range(t_a, 0, (size_t) g.gdn_vh * 4, a.data(), "ssm_a");
                float * dst = BF("gdn_a_log") + (size_t) gi * (size_t) g.gdn_vh;
                for (int64_t h = 0; h < g.gdn_vh; ++h) {
                    dst[h] = (float) std::log(-(double) a[(size_t) tiled(h)]);
                }
            }
            // dt_bias[tiled]
            {
                std::vector<float> dt((size_t) g.gdn_vh);
                read_tensor_range(t_dt, 0, (size_t) g.gdn_vh * 4, dt.data(), "ssm_dt.bias");
                float * dst = BF("gdn_dt_bias") + (size_t) gi * (size_t) g.gdn_vh;
                for (int64_t h = 0; h < g.gdn_vh; ++h) {
                    dst[h] = dt[(size_t) tiled(h)];
                }
            }
            // o_norm (RAW F32, NO -1.0f!)
            copy_norm_f32(t_norm, BF("gdn_o_norm") + (size_t) gi * (size_t) g.gdn_hd, 0.0f, "ssm_norm");

            // conv1d F32 [4, 8192] -> Q/K/V BF16 (V tiled)
            {
                const int64_t      tot_ch = g.gdn_k * 2 + g.gdn_v;
                std::vector<float> cv((size_t) tot_ch * (size_t) g.gdn_conv);
                read_tensor_range(t_conv, 0, cv.size() * 4, cv.data(), "ssm_conv1d");
                uint16_t * dq = BU("gdn_w_q_conv") + (size_t) gi * (size_t) g.gdn_k * (size_t) g.gdn_conv;
                uint16_t * dk = BU("gdn_w_k_conv") + (size_t) gi * (size_t) g.gdn_k * (size_t) g.gdn_conv;
                uint16_t * dv = BU("gdn_w_v_conv") + (size_t) gi * (size_t) g.gdn_v * (size_t) g.gdn_conv;
                for (int64_t i = 0; i < g.gdn_k * g.gdn_conv; ++i) {
                    dq[i] = axera_f32_to_bf16_rne(cv[(size_t) i]);
                    dk[i] = axera_f32_to_bf16_rne(cv[(size_t) (g.gdn_k * g.gdn_conv + i)]);
                }
                const float * v_base = cv.data() + (size_t) (2 * g.gdn_k) * (size_t) g.gdn_conv;
                for (int64_t r = 0; r < g.gdn_v; ++r) {
                    const int64_t sr = v_row_perm[(size_t) r];
                    for (int64_t c = 0; c < g.gdn_conv; ++c) {
                        dv[r * g.gdn_conv + c] = axera_f32_to_bf16_rne(v_base[(size_t) sr * (size_t) g.gdn_conv + (size_t) c]);
                    }
                }
            }

            // w_a, w_b BF16 [32, 2048] with tiled head row perm
            auto copy_ab = [&](const tensor_ref & tr, const char * bname) {
                std::vector<uint16_t> tmp((size_t) g.gdn_vh * (size_t) g.H);
                read_tensor_range(tr, 0, tmp.size() * 2, tmp.data(), bname);
                uint16_t * dst = BU(bname) + (size_t) gi * (size_t) g.gdn_vh * (size_t) g.H;
                for (int64_t h = 0; h < g.gdn_vh; ++h) {
                    memcpy(dst + (size_t) h * (size_t) g.H,
                           tmp.data() + (size_t) tiled(h) * (size_t) g.H, (size_t) g.H * 2);
                }
            };
            copy_ab(t_alpha, "gdn_w_a");
            copy_ab(t_beta,  "gdn_w_b");

            // attn_qkv (32 MiB) -> ONE shared scale2 across Q, K, V!
            {
                const float amax_qkv = read_bf16_and_amax(t_qkv, gdn_buf, ops, "attn_qkv");
                const float s2_qkv   = amax_qkv > 0.0f ? (amax_qkv / (448.0f * 6.0f)) : 1.0f;
                const uint16_t * p   = (const uint16_t *) gdn_buf.data();

                BF("gdn_w_q_scale2")[gi] = s2_qkv;
                BF("gdn_w_k_scale2")[gi] = s2_qkv;
                BF("gdn_w_v_scale2")[gi] = s2_qkv;

                quantize_bf16_buf_to_nvfp4(p, g.gdn_k, g.H, s2_qkv,
                                           B("gdn_w_q") + (size_t) gi * (size_t) g.gdn_k * (size_t) (g.H / 2),
                                           B("gdn_w_q_scale") + (size_t) gi * (size_t) g.gdn_k * (size_t) (g.H / 16),
                                           nullptr, nullptr, ops);
                quantize_bf16_buf_to_nvfp4(p + (size_t) g.gdn_k * (size_t) g.H, g.gdn_k, g.H, s2_qkv,
                                           B("gdn_w_k") + (size_t) gi * (size_t) g.gdn_k * (size_t) (g.H / 2),
                                           B("gdn_w_k_scale") + (size_t) gi * (size_t) g.gdn_k * (size_t) (g.H / 16),
                                           nullptr, nullptr, ops);
                quantize_bf16_buf_to_nvfp4(p + (size_t) (2 * g.gdn_k) * (size_t) g.H, g.gdn_v, g.H, s2_qkv,
                                           B("gdn_w_v") + (size_t) gi * (size_t) g.gdn_v * (size_t) (g.H / 2),
                                           B("gdn_w_v_scale") + (size_t) gi * (size_t) g.gdn_v * (size_t) (g.H / 16),
                                           &v_row_perm, nullptr, ops);
            }
            // attn_gate -> gdn_w_z (tiled row perm)
            {
                BF("gdn_w_z_scale2")[gi] = convert_bf16_tensor_to_nvfp4(
                    t_gate,
                    B("gdn_w_z") + (size_t) gi * (size_t) g.gdn_v * (size_t) (g.H / 2),
                    B("gdn_w_z_scale") + (size_t) gi * (size_t) g.gdn_v * (size_t) (g.H / 16),
                    &v_row_perm, nullptr, gdn_buf, ops, "attn_gate");
            }
            // ssm_out -> gdn_w_o (tiled 16-col block perm)
            {
                BF("gdn_w_o_scale2")[gi] = convert_bf16_tensor_to_nvfp4(
                    t_out,
                    B("gdn_w_o") + (size_t) gi * (size_t) g.H * (size_t) (g.gdn_v / 2),
                    B("gdn_w_o_scale") + (size_t) gi * (size_t) g.H * (size_t) (g.gdn_v / 16),
                    nullptr, &o_blk_perm, gdn_buf, ops, "ssm_out");
            }
            ++gi;
        } else {
            const auto & t_q   = req_tensor(t, blk_name(il, "attn_q.weight"));
            const auto & t_k   = req_tensor(t, blk_name(il, "attn_k.weight"));
            const auto & t_v   = req_tensor(t, blk_name(il, "attn_v.weight"));
            const auto & t_o   = req_tensor(t, blk_name(il, "attn_output.weight"));
            const auto & t_qn  = req_tensor(t, blk_name(il, "attn_q_norm.weight"));
            const auto & t_kn  = req_tensor(t, blk_name(il, "attn_k_norm.weight"));
            const auto & t_iq  = req_tensor(t, blk_name(il, "indexer.q_proj.weight"));
            const auto & t_ik  = req_tensor(t, blk_name(il, "indexer.k_proj.weight"));
            const auto & t_iqn = req_tensor(t, blk_name(il, "indexer.q_norm.weight"));
            const auto & t_ikn = req_tensor(t, blk_name(il, "indexer.k_norm.weight"));
            rng.add(t_q); rng.add(t_k); rng.add(t_v); rng.add(t_o);
            rng.add(t_qn); rng.add(t_kn); rng.add(t_iq); rng.add(t_ik); rng.add(t_iqn); rng.add(t_ikn);

            copy_norm_f32(t_qn,  BF("qsa_q_norm")       + (size_t) qi * (size_t) g.qsa_hd,     -1.0f, "qsa_q_norm");
            copy_norm_f32(t_kn,  BF("qsa_k_norm")       + (size_t) qi * (size_t) g.qsa_hd,     -1.0f, "qsa_k_norm");
            copy_norm_f32(t_iqn, BF("qsa_index_q_norm") + (size_t) qi * (size_t) g.qsa_idx_hd, -1.0f, "qsa_index_q_norm");
            copy_norm_f32(t_ikn, BF("qsa_index_k_norm") + (size_t) qi * (size_t) g.qsa_idx_hd, -1.0f, "qsa_index_k_norm");

            if (spec.qsa_nvfp4) {
                BF("qsa_w_q_scale2")[qi] = convert_bf16_tensor_to_nvfp4(
                    t_q,
                    B("qsa_w_q") + (size_t) qi * (size_t) g.qsa_q * (size_t) (g.H / 2),
                    B("qsa_w_q_scale") + (size_t) qi * (size_t) g.qsa_q * (size_t) (g.H / 16),
                    nullptr, nullptr, gdn_buf, ops, "qsa_w_q");
                BF("qsa_w_k_scale2")[qi] = convert_bf16_tensor_to_nvfp4(
                    t_k,
                    B("qsa_w_k") + (size_t) qi * (size_t) g.qsa_kv * (size_t) (g.H / 2),
                    B("qsa_w_k_scale") + (size_t) qi * (size_t) g.qsa_kv * (size_t) (g.H / 16),
                    nullptr, nullptr, gdn_buf, ops, "qsa_w_k");
                BF("qsa_w_v_scale2")[qi] = convert_bf16_tensor_to_nvfp4(
                    t_v,
                    B("qsa_w_v") + (size_t) qi * (size_t) g.qsa_kv * (size_t) (g.H / 2),
                    B("qsa_w_v_scale") + (size_t) qi * (size_t) g.qsa_kv * (size_t) (g.H / 16),
                    nullptr, nullptr, gdn_buf, ops, "qsa_w_v");
                BF("qsa_w_o_scale2")[qi] = convert_bf16_tensor_to_nvfp4(
                    t_o,
                    B("qsa_w_o") + (size_t) qi * (size_t) g.H * (size_t) (g.qsa_o_in / 2),
                    B("qsa_w_o_scale") + (size_t) qi * (size_t) g.H * (size_t) (g.qsa_o_in / 16),
                    nullptr, nullptr, gdn_buf, ops, "qsa_w_o");
            } else {
                convert_bf16_to_mxfp8(t_q,
                                      B("qsa_w_q") + (size_t) qi * (size_t) g.qsa_q * (size_t) g.H,
                                      B("qsa_w_q_scale") + (size_t) qi * (size_t) g.qsa_q * (size_t) (g.H / 32),
                                      ops, "qsa_w_q");
                convert_bf16_to_mxfp8(t_k,
                                      B("qsa_w_k") + (size_t) qi * (size_t) g.qsa_kv * (size_t) g.H,
                                      B("qsa_w_k_scale") + (size_t) qi * (size_t) g.qsa_kv * (size_t) (g.H / 32),
                                      ops, "qsa_w_k");
                convert_bf16_to_mxfp8(t_v,
                                      B("qsa_w_v") + (size_t) qi * (size_t) g.qsa_kv * (size_t) g.H,
                                      B("qsa_w_v_scale") + (size_t) qi * (size_t) g.qsa_kv * (size_t) (g.H / 32),
                                      ops, "qsa_w_v");
                convert_bf16_to_mxfp8(t_o,
                                      B("qsa_w_o") + (size_t) qi * (size_t) g.H * (size_t) g.qsa_o_in,
                                      B("qsa_w_o_scale") + (size_t) qi * (size_t) g.H * (size_t) (g.qsa_o_in / 32),
                                      ops, "qsa_w_o");
            }
            const size_t iqk_q_stride = (size_t) (g.qsa_idx_q + g.qsa_idx_k) * (size_t) g.H;
            const size_t iqk_s_stride = (size_t) (g.qsa_idx_q + g.qsa_idx_k) * (size_t) (g.H / 32);
            convert_bf16_to_mxfp8(t_iq,
                                  B("qsa_w_index_qk") + (size_t) qi * iqk_q_stride,
                                  B("qsa_w_index_qk_scale") + (size_t) qi * iqk_s_stride,
                                  ops, "qsa_index_q");
            convert_bf16_to_mxfp8(t_ik,
                                  B("qsa_w_index_qk") + (size_t) qi * iqk_q_stride + (size_t) g.qsa_idx_q * (size_t) g.H,
                                  B("qsa_w_index_qk_scale") + (size_t) qi * iqk_s_stride + (size_t) g.qsa_idx_q * (size_t) (g.H / 32),
                                  ops, "qsa_index_k");
            ++qi;
        }

        // 3. PLE (single layer, il == ple_layer)
        if (il == (int) g.ple_l) {
            const auto & t_pc  = req_tensor(t, blk_name(il, "ple_conv1d.weight"));
            const auto & t_pnc = req_tensor(t, blk_name(il, "ple_norm_conv.weight"));
            const auto & t_pnk = req_tensor(t, blk_name(il, "ple_norm_key.weight"));
            const auto & t_pnq = req_tensor(t, blk_name(il, "ple_norm_query.weight"));
            const auto & t_pk  = req_tensor(t, blk_name(il, "ple_key.weight"));
            const auto & t_pv  = req_tensor(t, blk_name(il, "ple_value.weight"));
            rng.add(t_pc); rng.add(t_pnc); rng.add(t_pnk); rng.add(t_pnq); rng.add(t_pk); rng.add(t_pv);

            read_tensor_range(t_pc, 0, (size_t) g.hc_dim * (size_t) g.gdn_conv * 2, B("ple_conv"), "ple_conv");
            copy_norm_f32(t_pnc, BF("ple_norm_conv"),  -1.0f, "ple_norm_conv");
            copy_norm_f32(t_pnk, BF("ple_norm_key"),   -1.0f, "ple_norm_key");
            copy_norm_f32(t_pnq, BF("ple_norm_query"), -1.0f, "ple_norm_query");
            convert_bf16_to_mxfp8(t_pk, B("ple_key"),   B("ple_key_scale"),   ops, "ple_key");
            convert_bf16_to_mxfp8(t_pv, B("ple_value"), B("ple_value_scale"), ops, "ple_value");
        }

        // 4. MoE router + shared expert
        {
            const auto & t_rt  = req_tensor(t, blk_name(il, "ffn_gate_inp.weight"));
            const auto & t_sg  = req_tensor(t, blk_name(il, "ffn_gate_inp_shexp.weight"));
            const auto & t_shg = req_tensor(t, blk_name(il, "ffn_gate_shexp.weight"));
            const auto & t_shu = req_tensor(t, blk_name(il, "ffn_up_shexp.weight"));
            const auto & t_shd = req_tensor(t, blk_name(il, "ffn_down_shexp.weight"));
            rng.add(t_rt); rng.add(t_sg); rng.add(t_shg); rng.add(t_shu); rng.add(t_shd);

            copy_f32_to_bf16_rne(t_rt, BU("moe_route") + (size_t) il * (size_t) g.E * (size_t) g.H, "moe_route");
            copy_f32_to_bf16_rne(t_sg, BU("moe_shared_gate") + (size_t) il * (size_t) g.H, "moe_shared_gate");
            if (spec.shared_nvfp4) {
                BF("moe_shared_gate_proj_scale2")[il] = convert_bf16_tensor_to_nvfp4(
                    t_shg,
                    B("moe_shared_gate_proj") + (size_t) il * (size_t) g.ff_shexp * (size_t) (g.H / 2),
                    B("moe_shared_gate_proj_scale") + (size_t) il * (size_t) g.ff_shexp * (size_t) (g.H / 16),
                    nullptr, nullptr, gdn_buf, ops, "moe_shared_gate_proj");
                BF("moe_shared_up_proj_scale2")[il] = convert_bf16_tensor_to_nvfp4(
                    t_shu,
                    B("moe_shared_up_proj") + (size_t) il * (size_t) g.ff_shexp * (size_t) (g.H / 2),
                    B("moe_shared_up_proj_scale") + (size_t) il * (size_t) g.ff_shexp * (size_t) (g.H / 16),
                    nullptr, nullptr, gdn_buf, ops, "moe_shared_up_proj");
                BF("moe_shared_down_proj_scale2")[il] = convert_bf16_tensor_to_nvfp4(
                    t_shd,
                    B("moe_shared_down_proj") + (size_t) il * (size_t) g.H * (size_t) (g.ff_shexp / 2),
                    B("moe_shared_down_proj_scale") + (size_t) il * (size_t) g.H * (size_t) (g.ff_shexp / 16),
                    nullptr, nullptr, gdn_buf, ops, "moe_shared_down_proj");
            } else {
                convert_bf16_to_mxfp8(t_shg,
                                      B("moe_shared_gate_proj") + (size_t) il * (size_t) g.ff_shexp * (size_t) g.H,
                                      B("moe_shared_gate_proj_scale") + (size_t) il * (size_t) g.ff_shexp * (size_t) (g.H / 32),
                                      ops, "moe_shared_gate_proj");
                convert_bf16_to_mxfp8(t_shu,
                                      B("moe_shared_up_proj") + (size_t) il * (size_t) g.ff_shexp * (size_t) g.H,
                                      B("moe_shared_up_proj_scale") + (size_t) il * (size_t) g.ff_shexp * (size_t) (g.H / 32),
                                      ops, "moe_shared_up_proj");
                convert_bf16_to_mxfp8(t_shd,
                                      B("moe_shared_down_proj") + (size_t) il * (size_t) g.H * (size_t) g.ff_shexp,
                                      B("moe_shared_down_proj_scale") + (size_t) il * (size_t) g.H * (size_t) (g.ff_shexp / 32),
                                      ops, "moe_shared_down_proj");
            }
        }

        // 5. HC FFN
        {
            const auto & t_inj  = req_tensor(t, blk_name(il, "hc_ffn_inject.weight"));
            const auto & t_norm = req_tensor(t, blk_name(il, "hc_ffn_norm.weight"));
            const auto & t_dn   = req_tensor(t, blk_name(il, "hc_ffn_down.weight"));
            const auto & t_up   = req_tensor(t, blk_name(il, "hc_ffn_up.weight"));
            rng.add(t_inj); rng.add(t_norm); rng.add(t_dn); rng.add(t_up);

            read_tensor_range(t_inj, 0, (size_t) g.B * (size_t) g.hc_dim * 2,
                              B("hc_ffn_inject") + (size_t) il * (size_t) g.B * (size_t) g.hc_dim * 2,
                              "hc_ffn_inject");
            copy_norm_f32(t_norm, BF("hc_ffn_norm") + (size_t) il * (size_t) g.hc_dim, -1.0f, "hc_ffn_norm");
            if (spec.hc_nvfp4) {
                BF("hc_ffn_down_scale2")[il] = convert_bf16_tensor_to_nvfp4(
                    t_dn,
                    B("hc_ffn_down") + (size_t) il * (size_t) g.hc_lr * (size_t) (g.hc_dim / 2),
                    B("hc_ffn_down_scale") + (size_t) il * (size_t) g.hc_lr * (size_t) (g.hc_dim / 16),
                    nullptr, nullptr, gdn_buf, ops, "hc_ffn_down");
                BF("hc_ffn_up_scale2")[il] = convert_bf16_tensor_to_nvfp4(
                    t_up,
                    B("hc_ffn_up") + (size_t) il * (size_t) g.hc_dim * (size_t) (g.hc_lr / 2),
                    B("hc_ffn_up_scale") + (size_t) il * (size_t) g.hc_dim * (size_t) (g.hc_lr / 16),
                    nullptr, nullptr, gdn_buf, ops, "hc_ffn_up");
            } else {
                convert_bf16_to_mxfp8(t_dn,
                                      B("hc_ffn_down") + (size_t) il * (size_t) g.hc_lr * (size_t) g.hc_dim,
                                      B("hc_ffn_down_scale") + (size_t) il * (size_t) g.hc_lr * (size_t) (g.hc_dim / 32),
                                      ops, "hc_ffn_down");
                convert_bf16_to_mxfp8(t_up,
                                      B("hc_ffn_up") + (size_t) il * (size_t) g.hc_dim * (size_t) g.hc_lr,
                                      B("hc_ffn_up_scale") + (size_t) il * (size_t) g.hc_dim * (size_t) (g.hc_lr / 32),
                                      ops, "hc_ffn_up");
            }
        }

        rng.drop(ops);
    }
    const double t_dense1 = now_sec();

    // --- Pass 3: output.weight (1.02 GB) + output_hc_* ---
    {
        const auto & t_out  = req_tensor(t, "output.weight");
        const auto & t_fhn  = req_tensor(t, "output_hc_norm.weight");
        const auto & t_fhd  = req_tensor(t, "output_hc_down.weight");
        const auto & t_fhu  = req_tensor(t, "output_hc_up.weight");
        layer_range_tracker rng;
        rng.add(t_out); rng.add(t_fhn); rng.add(t_fhd); rng.add(t_fhu);

        convert_bf16_to_mxfp8(t_out, B("lm_head"), B("lm_head_scale"), ops, "lm_head");
        copy_norm_f32(t_fhn, BF("final_hc_norm"), -1.0f, "final_hc_norm");
        if (spec.hc_nvfp4) {
            BF("final_hc_down_scale2")[0] = convert_bf16_tensor_to_nvfp4(
                t_fhd, B("final_hc_down"), B("final_hc_down_scale"), nullptr, nullptr, gdn_buf, ops, "final_hc_down");
            BF("final_hc_up_scale2")[0] = convert_bf16_tensor_to_nvfp4(
                t_fhu, B("final_hc_up"), B("final_hc_up_scale"), nullptr, nullptr, gdn_buf, ops, "final_hc_up");
        } else {
            convert_bf16_to_mxfp8(t_fhd, B("final_hc_down"), B("final_hc_down_scale"), ops, "final_hc_down");
            convert_bf16_to_mxfp8(t_fhu, B("final_hc_up"),   B("final_hc_up_scale"),   ops, "final_hc_up");
        }
        rng.drop(ops);
    }
    const double t_lm1 = now_sec();

    // Flush all remaining banks (everything except moe_expert_{down,gate_up}[_scale], already flushed per layer)
    if (ops.flush_slice) {
        for (const auto & [name, bytes] : sizes) {
            if (name == "moe_expert_down" || name == "moe_expert_down_scale" ||
                name == "moe_expert_gate_up" || name == "moe_expert_gate_up_scale") {
                continue;
            }
            ops.flush_slice(name, 0, bytes);
        }
    }

    build_stats st;
    st.banks_built     = sizes.size();
    st.total_cmm_bytes = total_cmm;
    st.moe_sec         = t_moe1 - t_moe0;
    st.dense_sec       = t_dense1 - t_moe1;
    st.lm_head_sec     = t_lm1 - t_dense1;
    st.total_sec       = now_sec() - t_start;
    return st;
}

// =========================================================================
// Standalone NVFP4 lm_head (for dec_head_nvfp4 without dflash2-npu-banks.bin
// or MTP lm_head)
// =========================================================================
void build_nvfp4_lm_head(const tensor_ref & output_w,
                         uint8_t * dst_q,
                         uint8_t * dst_s,
                         float * dst_s2,
                         const build_ops & ops) {
    if (output_w.type != TTYPE_BF16) {
        throw std::runtime_error("q4e_gguf: build_nvfp4_lm_head expects BF16 output.weight");
    }
    const int64_t K          = output_w.ne[0];
    const int64_t R          = nrows(output_w);
    const size_t  row_b      = (size_t) K * 2;
    const int64_t chunk_rows = 2048;  // 8 MiB per chunk
    const int64_t n_chunks   = (R + chunk_rows - 1) / chunk_rows;

    // Pass 1: parallel chunked pread + amax (zero 1 GiB host buffer!)
    std::vector<float> cmx((size_t) n_chunks, 0.0f);
    auto pass1 = [&](int64_t ci) {
        const int64_t r0 = ci * chunk_rows;
        const int64_t nr = std::min(chunk_rows, R - r0);
        if (output_w.fd >= 0) {
            thread_local std::vector<uint8_t> tmp;
            const size_t bytes = (size_t) nr * row_b;
            if (tmp.size() < bytes) tmp.resize(bytes);
            pread_exact(output_w.fd, tmp.data(), bytes, output_w.foff + (off_t) ((size_t) r0 * row_b), "lm_head_amax");
            cmx[(size_t) ci] = axera_bf16_amax_fast((const uint16_t *) tmp.data(), nr * K);
        } else {
            cmx[(size_t) ci] = axera_bf16_amax_fast((const uint16_t *) (output_w.ptr + (size_t) r0 * row_b), nr * K);
        }
    };
    if (n_chunks > 1 && ops.parallel_for) ops.parallel_for(n_chunks, pass1);
    else for (int64_t ci = 0; ci < n_chunks; ++ci) pass1(ci);

    float amax = 0.0f;
    for (float v : cmx) amax = std::fmax(amax, v);
    const float scale2 = amax > 0.0f ? (amax / (448.0f * 6.0f)) : 1.0f;
    *dst_s2            = scale2;

    // Pass 2: parallel quantize (hot in page cache from Pass 1, then immediately fadvise DONTNEED)
    auto pass2 = [&](int64_t ci) {
        const int64_t r0 = ci * chunk_rows;
        const int64_t nr = std::min(chunk_rows, R - r0);
        if (output_w.fd >= 0) {
            thread_local std::vector<uint8_t> tmp;
            const size_t bytes = (size_t) nr * row_b;
            if (tmp.size() < bytes) tmp.resize(bytes);
            pread_exact(output_w.fd, tmp.data(), bytes, output_w.foff + (off_t) ((size_t) r0 * row_b), "lm_head_nvfp4");
            for (int64_t r = 0; r < nr; ++r) {
                axera_quantize_nvfp4_bf16_row_fast((const uint16_t *) (tmp.data() + (size_t) r * row_b), K, scale2,
                                                   dst_q + (size_t) (r0 + r) * (size_t) (K / 2),
                                                   dst_s + (size_t) (r0 + r) * (size_t) (K / 16));
            }
        } else {
            for (int64_t r = 0; r < nr; ++r) {
                axera_quantize_nvfp4_bf16_row_fast((const uint16_t *) (output_w.ptr + (size_t) (r0 + r) * row_b),
                                                   K, scale2,
                                                   dst_q + (size_t) (r0 + r) * (size_t) (K / 2),
                                                   dst_s + (size_t) (r0 + r) * (size_t) (K / 16));
            }
        }
    };
    if (n_chunks > 1 && ops.parallel_for) ops.parallel_for(n_chunks, pass2);
    else for (int64_t ci = 0; ci < n_chunks; ++ci) pass2(ci);

    if (output_w.fd >= 0 && ops.fadvise_dontneed) {
        ops.fadvise_dontneed(output_w.fd, output_w.foff, (off_t) output_w.nbytes);
    }
}

// =========================================================================
// MTP (blk.<mtp_layer>.* -> 70 NVFP4/BF16/F32 banks on demand)
// =========================================================================
std::map<std::string, size_t> compute_mtp_bank_sizes(const std::map<std::string, tensor_ref> & t, int mtp_layer) {
    const auto & t_eh   = req_tensor(t, blk_name(mtp_layer, "nextn.eh_proj.weight"));
    const auto & t_en   = req_tensor(t, blk_name(mtp_layer, "nextn.enorm.weight"));
    const auto & t_hn   = req_tensor(t, blk_name(mtp_layer, "nextn.hnorm.weight"));
    const auto & t_hcd  = req_tensor(t, blk_name(mtp_layer, "hc_attn_down.weight"));
    const auto & t_hci  = req_tensor(t, blk_name(mtp_layer, "hc_attn_inject.weight"));
    const auto & t_ed   = req_tensor(t, blk_name(mtp_layer, "ffn_down_exps.weight"));
    const auto & t_shg  = req_tensor(t, blk_name(mtp_layer, "ffn_gate_shexp.weight"));
    const auto & t_qq   = req_tensor(t, blk_name(mtp_layer, "attn_q.weight"));
    const auto & t_qk   = req_tensor(t, blk_name(mtp_layer, "attn_k.weight"));
    const auto & t_qo   = req_tensor(t, blk_name(mtp_layer, "attn_output.weight"));
    const auto & t_qn   = req_tensor(t, blk_name(mtp_layer, "attn_q_norm.weight"));
    const auto & t_iq   = req_tensor(t, blk_name(mtp_layer, "indexer.q_proj.weight"));
    const auto & t_ik   = req_tensor(t, blk_name(mtp_layer, "indexer.k_proj.weight"));
    const auto & t_in   = req_tensor(t, blk_name(mtp_layer, "indexer.q_norm.weight"));
    const auto & t_out  = req_tensor(t, "output.weight");

    const int64_t H        = t_en.ne[0];
    const int64_t hc_dim   = nelements(t_hn);
    const int64_t B        = t_hci.ne[1];
    const int64_t hc_lr    = t_hcd.ne[1];
    const int64_t eh_in    = t_eh.ne[0];
    const int64_t eh_out   = t_eh.ne[1];
    const int64_t E        = t_ed.ne[2];
    const int64_t ff_exp   = t_ed.ne[0];
    const int64_t ff_shexp = t_shg.ne[1];
    const int64_t qsa_q    = t_qq.ne[1];
    const int64_t qsa_kv   = t_qk.ne[1];
    const int64_t qsa_o_in = t_qo.ne[0];
    const int64_t qsa_hd   = t_qn.ne[0];
    const int64_t idx_q    = t_iq.ne[1];
    const int64_t idx_k    = t_ik.ne[1];
    const int64_t idx_hd   = t_in.ne[0];
    const int64_t V        = t_out.ne[1];

    std::map<std::string, size_t> m;
    auto add_nv = [&](const char * base, int64_t rows, int64_t K) {
        m[base]                         = (size_t) rows * (size_t) (K / 2);
        m[std::string(base) + "_scale"] = (size_t) rows * (size_t) (K / 16);
        m[std::string(base) + "_scale2"]= 4;
    };

    add_nv("eh_proj",              eh_out, eh_in);
    m["enorm"]         = (size_t) H * 4;
    m["hnorm"]         = (size_t) hc_dim * 4;
    add_nv("final_hc_down",        hc_lr,  hc_dim);
    m["final_hc_norm"] = (size_t) hc_dim * 4;
    add_nv("final_hc_up",          hc_dim, hc_lr);
    add_nv("hc_attn_down",         hc_lr,  hc_dim);
    m["hc_attn_inject"]= (size_t) B * (size_t) hc_dim * 2;
    m["hc_attn_norm"]  = (size_t) hc_dim * 4;
    add_nv("hc_attn_up",           hc_dim, hc_lr);
    add_nv("hc_ffn_down",          hc_lr,  hc_dim);
    m["hc_ffn_inject"] = (size_t) B * (size_t) hc_dim * 2;
    m["hc_ffn_norm"]   = (size_t) hc_dim * 4;
    add_nv("hc_ffn_up",            hc_dim, hc_lr);
    add_nv("lm_head",              V,      H);

    m["moe_expert_down"]           = (size_t) E * (size_t) H * (size_t) (ff_exp / 2);
    m["moe_expert_down_scale"]     = (size_t) E * (size_t) H * (size_t) (ff_exp / 16);
    m["moe_expert_down_scale2"]    = (size_t) E * 4;
    m["moe_expert_gate_up"]        = (size_t) E * (size_t) (2 * ff_exp) * (size_t) (H / 2);
    m["moe_expert_gate_up_scale"]  = (size_t) E * (size_t) (2 * ff_exp) * (size_t) (H / 16);
    m["moe_expert_gate_up_scale2"] = (size_t) E * 2 * 4;
    m["moe_route"]                 = (size_t) E * (size_t) H * 2;
    m["moe_route_scale"]           = (size_t) E * 4;
    m["moe_route_scale2"]          = 4;
    m["moe_shared_gate"]           = (size_t) H * 2;
    add_nv("moe_shared_gate_proj", ff_shexp, H);
    add_nv("moe_shared_up_proj",   ff_shexp, H);
    add_nv("moe_shared_down_proj", H, ff_shexp);

    m["qsa_q_norm"]          = (size_t) qsa_hd * 4;
    m["qsa_k_norm"]          = (size_t) qsa_hd * 4;
    m["qsa_index_q_norm"]    = (size_t) idx_hd * 4;
    m["qsa_index_k_norm"]    = (size_t) idx_hd * 4;
    m["qsa_w_index_qk"]      = (size_t) (idx_q + idx_k) * (size_t) (H / 2);
    m["qsa_w_index_qk_scale"]= (size_t) (idx_q + idx_k) * (size_t) (H / 16);
    m["qsa_w_index_q_scale2"]= 4;
    m["qsa_w_index_k_scale2"]= 4;
    add_nv("qsa_w_q", qsa_q,  H);
    add_nv("qsa_w_k", qsa_kv, H);
    add_nv("qsa_w_v", qsa_kv, H);
    add_nv("qsa_w_o", H,      qsa_o_in);
    return m;
}

build_stats build_mtp_banks(const std::map<std::string, tensor_ref> & t,
                            int mtp_layer,
                            const build_ops & ops,
                            bool skip_lm_head) {
    const double t0    = now_sec();
    auto         sizes = compute_mtp_bank_sizes(t, mtp_layer);
    if (skip_lm_head) {
        sizes.erase("lm_head");
        sizes.erase("lm_head_scale");
        sizes.erase("lm_head_scale2");
    }

    std::map<std::string, uint8_t *> ptrs;
    size_t total_cmm = 0;
    for (const auto & [name, bytes] : sizes) {
        ptrs[name] = ops.alloc_bank(name, bytes);
        total_cmm += bytes;
    }
    auto B  = [&](const char * name) -> uint8_t * { return ptrs.at(name); };
    auto BF = [&](const char * name) -> float * { return (float *) ptrs.at(name); };
    auto BU = [&](const char * name) -> uint16_t * { return (uint16_t *) ptrs.at(name); };

    layer_range_tracker rng;
    std::vector<uint8_t> scratch;
    auto do_nv = [&](const char * bname, const char * gsuffix) {
        const auto & tr = req_tensor(t, blk_name(mtp_layer, gsuffix));
        rng.add(tr);
        BF((std::string(bname) + "_scale2").c_str())[0] = convert_bf16_tensor_to_nvfp4(
            tr, B(bname), B((std::string(bname) + "_scale").c_str()), nullptr, nullptr, scratch, ops, bname);
    };

    // NextN entry & final HC
    do_nv("eh_proj",       "nextn.eh_proj.weight");
    do_nv("final_hc_down", "nextn.hc_head_down.weight");
    do_nv("final_hc_up",   "nextn.hc_head_up.weight");
    {
        const auto & t_en  = req_tensor(t, blk_name(mtp_layer, "nextn.enorm.weight"));
        const auto & t_hn  = req_tensor(t, blk_name(mtp_layer, "nextn.hnorm.weight"));
        const auto & t_fhn = req_tensor(t, blk_name(mtp_layer, "nextn.hc_head_norm.weight"));
        rng.add(t_en); rng.add(t_hn); rng.add(t_fhn);
        copy_norm_f32(t_en,  BF("enorm"),         0.0f,  "mtp_enorm");   // raw F32!
        copy_norm_f32(t_hn,  BF("hnorm"),         0.0f,  "mtp_hnorm");   // raw F32!
        copy_norm_f32(t_fhn, BF("final_hc_norm"), -1.0f, "mtp_final_hc_norm");
    }

    // HC attn & ffn
    do_nv("hc_attn_down", "hc_attn_down.weight");
    do_nv("hc_attn_up",   "hc_attn_up.weight");
    do_nv("hc_ffn_down",  "hc_ffn_down.weight");
    do_nv("hc_ffn_up",    "hc_ffn_up.weight");
    {
        const auto & t_ai = req_tensor(t, blk_name(mtp_layer, "hc_attn_inject.weight"));
        const auto & t_an = req_tensor(t, blk_name(mtp_layer, "hc_attn_norm.weight"));
        const auto & t_fi = req_tensor(t, blk_name(mtp_layer, "hc_ffn_inject.weight"));
        const auto & t_fn = req_tensor(t, blk_name(mtp_layer, "hc_ffn_norm.weight"));
        rng.add(t_ai); rng.add(t_an); rng.add(t_fi); rng.add(t_fn);
        read_tensor_range(t_ai, 0, t_ai.nbytes, B("hc_attn_inject"), "mtp_hc_attn_inject");
        read_tensor_range(t_fi, 0, t_fi.nbytes, B("hc_ffn_inject"),  "mtp_hc_ffn_inject");
        copy_norm_f32(t_an, BF("hc_attn_norm"), -1.0f, "mtp_hc_attn_norm");
        copy_norm_f32(t_fn, BF("hc_ffn_norm"),  -1.0f, "mtp_hc_ffn_norm");
    }

    // QSA
    do_nv("qsa_w_q", "attn_q.weight");
    do_nv("qsa_w_k", "attn_k.weight");
    do_nv("qsa_w_v", "attn_v.weight");
    do_nv("qsa_w_o", "attn_output.weight");
    {
        const auto & t_qn  = req_tensor(t, blk_name(mtp_layer, "attn_q_norm.weight"));
        const auto & t_kn  = req_tensor(t, blk_name(mtp_layer, "attn_k_norm.weight"));
        const auto & t_iqn = req_tensor(t, blk_name(mtp_layer, "indexer.q_norm.weight"));
        const auto & t_ikn = req_tensor(t, blk_name(mtp_layer, "indexer.k_norm.weight"));
        const auto & t_iq  = req_tensor(t, blk_name(mtp_layer, "indexer.q_proj.weight"));
        const auto & t_ik  = req_tensor(t, blk_name(mtp_layer, "indexer.k_proj.weight"));
        rng.add(t_qn); rng.add(t_kn); rng.add(t_iqn); rng.add(t_ikn); rng.add(t_iq); rng.add(t_ik);
        copy_norm_f32(t_qn,  BF("qsa_q_norm"),       -1.0f, "mtp_qsa_q_norm");
        copy_norm_f32(t_kn,  BF("qsa_k_norm"),       -1.0f, "mtp_qsa_k_norm");
        copy_norm_f32(t_iqn, BF("qsa_index_q_norm"), -1.0f, "mtp_qsa_index_q_norm");
        copy_norm_f32(t_ikn, BF("qsa_index_k_norm"), -1.0f, "mtp_qsa_index_k_norm");

        const int64_t H     = t_iq.ne[0];
        const int64_t idx_q = t_iq.ne[1];
        BF("qsa_w_index_q_scale2")[0] = convert_bf16_tensor_to_nvfp4(
            t_iq, B("qsa_w_index_qk"), B("qsa_w_index_qk_scale"), nullptr, nullptr, scratch, ops, "mtp_index_q");
        BF("qsa_w_index_k_scale2")[0] = convert_bf16_tensor_to_nvfp4(
            t_ik,
            B("qsa_w_index_qk") + (size_t) idx_q * (size_t) (H / 2),
            B("qsa_w_index_qk_scale") + (size_t) idx_q * (size_t) (H / 16),
            nullptr, nullptr, scratch, ops, "mtp_index_k");
    }

    // Shared expert & router
    do_nv("moe_shared_gate_proj", "ffn_gate_shexp.weight");
    do_nv("moe_shared_up_proj",   "ffn_up_shexp.weight");
    do_nv("moe_shared_down_proj", "ffn_down_shexp.weight");
    {
        const auto & t_rt = req_tensor(t, blk_name(mtp_layer, "ffn_gate_inp.weight"));
        const auto & t_sg = req_tensor(t, blk_name(mtp_layer, "ffn_gate_inp_shexp.weight"));
        rng.add(t_rt); rng.add(t_sg);
        copy_f32_to_bf16_rne(t_rt, BU("moe_route"),       "mtp_moe_route");
        copy_f32_to_bf16_rne(t_sg, BU("moe_shared_gate"), "mtp_moe_shared_gate");
        const int64_t E = t_rt.ne[1];
        std::fill(BF("moe_route_scale"), BF("moe_route_scale") + E, 1.0f);
        BF("moe_route_scale2")[0] = 1.0f;
    }

    // MTP routed experts (blk.40 experts are BF16 in GGUF -> quantize per expert in parallel!)
    {
        const auto & wd = req_tensor(t, blk_name(mtp_layer, "ffn_down_exps.weight"));
        const auto & wg = req_tensor(t, blk_name(mtp_layer, "ffn_gate_up_exps.weight"));
        rng.add(wd); rng.add(wg);
        const int64_t E      = wd.ne[2];
        const int64_t ff_exp = wd.ne[0];
        const int64_t H      = wd.ne[1];

        if (wd.type == TTYPE_BF16) {
            const size_t exp_src_b = (size_t) H * (size_t) ff_exp * 2;
            const size_t exp_q_b   = (size_t) H * (size_t) (ff_exp / 2);
            const size_t exp_s_b   = (size_t) H * (size_t) (ff_exp / 16);
            ops.parallel_for(E, [&](int64_t e) {
                const uint16_t * src = nullptr;
                thread_local std::vector<uint8_t> ebuf;
                if (wd.fd >= 0) {
                    if (ebuf.size() < exp_src_b) ebuf.resize(exp_src_b);
                    pread_exact(wd.fd, ebuf.data(), exp_src_b, wd.foff + (off_t) ((size_t) e * exp_src_b), "mtp_down");
                    src = (const uint16_t *) ebuf.data();
                } else {
                    src = (const uint16_t *) (wd.ptr + (size_t) e * exp_src_b);
                }
                const float amax = axera_bf16_amax_fast(src, H * ff_exp);
                const float s2   = amax > 0.0f ? (amax / (448.0f * 6.0f)) : 1.0f;
                BF("moe_expert_down_scale2")[e] = s2;
                uint8_t * dq = B("moe_expert_down") + (size_t) e * exp_q_b;
                uint8_t * ds = B("moe_expert_down_scale") + (size_t) e * exp_s_b;
                for (int64_t r = 0; r < H; ++r) {
                    axera_quantize_nvfp4_bf16_row_fast(src + (size_t) r * (size_t) ff_exp, ff_exp, s2,
                                                       dq + (size_t) r * (size_t) (ff_exp / 2),
                                                       ds + (size_t) r * (size_t) (ff_exp / 16));
                }
            });
        } else if (wd.type == TTYPE_NVFP4) {
            const auto & wds       = req_tensor(t, blk_name(mtp_layer, "ffn_down_exps.scale"));
            const size_t exp_src_b = (size_t) H * (size_t) (ff_exp / 64) * 36;
            const size_t exp_q_b   = (size_t) H * (size_t) (ff_exp / 2);
            const size_t exp_s_b   = (size_t) H * (size_t) (ff_exp / 16);
            ops.parallel_for(E, [&](int64_t e) {
                const uint8_t * src = nullptr;
                thread_local std::vector<uint8_t> ebuf;
                if (wd.fd >= 0) {
                    if (ebuf.size() < exp_src_b) ebuf.resize(exp_src_b);
                    pread_exact(wd.fd, ebuf.data(), exp_src_b, wd.foff + (off_t) ((size_t) e * exp_src_b), "mtp_down4");
                    src = ebuf.data();
                } else {
                    src = wd.ptr + (size_t) e * exp_src_b;
                }
                for (int64_t r = 0; r < H; ++r) {
                    axera_unpack_nvfp4_row_fast(src + (size_t) r * (size_t) (ff_exp / 64) * 36, ff_exp,
                                                B("moe_expert_down") + (size_t) e * exp_q_b + (size_t) r * (size_t) (ff_exp / 2),
                                                B("moe_expert_down_scale") + (size_t) e * exp_s_b + (size_t) r * (size_t) (ff_exp / 16));
                }
            });
            read_tensor_range(wds, 0, (size_t) E * 4, BF("moe_expert_down_scale2"), "mtp_down_scale");
        }

        if (wg.type == TTYPE_BF16) {
            const size_t half_src_b = (size_t) ff_exp * (size_t) H * 2;
            const size_t exp_src_b  = 2 * half_src_b;
            const size_t exp_q_b    = (size_t) (2 * ff_exp) * (size_t) (H / 2);
            const size_t exp_s_b    = (size_t) (2 * ff_exp) * (size_t) (H / 16);
            ops.parallel_for(E, [&](int64_t e) {
                const uint16_t * src = nullptr;
                thread_local std::vector<uint8_t> ebuf;
                if (wg.fd >= 0) {
                    if (ebuf.size() < exp_src_b) ebuf.resize(exp_src_b);
                    pread_exact(wg.fd, ebuf.data(), exp_src_b, wg.foff + (off_t) ((size_t) e * exp_src_b), "mtp_gu");
                    src = (const uint16_t *) ebuf.data();
                } else {
                    src = (const uint16_t *) (wg.ptr + (size_t) e * exp_src_b);
                }
                // Gate [0..ff_exp) and Up [ff_exp..2*ff_exp) have separate scale2[e, 0] and scale2[e, 1]!
                for (int half = 0; half < 2; ++half) {
                    const uint16_t * hsrc = src + (size_t) half * (size_t) ff_exp * (size_t) H;
                    const float      amax = axera_bf16_amax_fast(hsrc, ff_exp * H);
                    const float      s2   = amax > 0.0f ? (amax / (448.0f * 6.0f)) : 1.0f;
                    BF("moe_expert_gate_up_scale2")[2 * e + half] = s2;
                    uint8_t * dq = B("moe_expert_gate_up") + (size_t) e * exp_q_b +
                                   (size_t) (half * ff_exp) * (size_t) (H / 2);
                    uint8_t * ds = B("moe_expert_gate_up_scale") + (size_t) e * exp_s_b +
                                   (size_t) (half * ff_exp) * (size_t) (H / 16);
                    for (int64_t r = 0; r < ff_exp; ++r) {
                        axera_quantize_nvfp4_bf16_row_fast(hsrc + (size_t) r * (size_t) H, H, s2,
                                                           dq + (size_t) r * (size_t) (H / 2),
                                                           ds + (size_t) r * (size_t) (H / 16));
                    }
                }
            });
        } else if (wg.type == TTYPE_NVFP4) {
            const auto & wgs       = req_tensor(t, blk_name(mtp_layer, "ffn_gate_up_exps.scale"));
            const size_t exp_src_b = (size_t) (2 * ff_exp) * (size_t) (H / 64) * 36;
            const size_t exp_q_b   = (size_t) (2 * ff_exp) * (size_t) (H / 2);
            const size_t exp_s_b   = (size_t) (2 * ff_exp) * (size_t) (H / 16);
            ops.parallel_for(E, [&](int64_t e) {
                const uint8_t * src = nullptr;
                thread_local std::vector<uint8_t> ebuf;
                if (wg.fd >= 0) {
                    if (ebuf.size() < exp_src_b) ebuf.resize(exp_src_b);
                    pread_exact(wg.fd, ebuf.data(), exp_src_b, wg.foff + (off_t) ((size_t) e * exp_src_b), "mtp_gu4");
                    src = ebuf.data();
                } else {
                    src = wg.ptr + (size_t) e * exp_src_b;
                }
                for (int64_t r = 0; r < 2 * ff_exp; ++r) {
                    axera_unpack_nvfp4_row_fast(src + (size_t) r * (size_t) (H / 64) * 36, H,
                                                B("moe_expert_gate_up") + (size_t) e * exp_q_b + (size_t) r * (size_t) (H / 2),
                                                B("moe_expert_gate_up_scale") + (size_t) e * exp_s_b + (size_t) r * (size_t) (H / 16));
                }
            });
            std::vector<float> s2((size_t) E);
            read_tensor_range(wgs, 0, (size_t) E * 4, s2.data(), "mtp_gu_scale");
            for (int64_t e = 0; e < E; ++e) {
                BF("moe_expert_gate_up_scale2")[2 * e + 0] = s2[(size_t) e];
                BF("moe_expert_gate_up_scale2")[2 * e + 1] = s2[(size_t) e];
            }
        }
    }
    rng.drop(ops);

    if (!skip_lm_head) {
        build_nvfp4_lm_head(req_tensor(t, "output.weight"),
                            B("lm_head"), B("lm_head_scale"), BF("lm_head_scale2"), ops);
    }

    if (ops.flush_slice) {
        for (const auto & [name, bytes] : sizes) {
            ops.flush_slice(name, 0, bytes);
        }
    }

    build_stats st;
    st.banks_built     = sizes.size();
    st.total_cmm_bytes = total_cmm;
    st.total_sec       = now_sec() - t0;
    return st;
}

void generate_rope_table(float * cos_out,
                         float * sin_out,
                         int64_t context,
                         int rotary,
                         double rope_theta,
                         const std::function<void(int64_t, const std::function<void(int64_t)> &)> & parallel_for) {
    std::vector<double> inv_freq((size_t) rotary);
    for (int j = 0; j < rotary; ++j) {
        inv_freq[(size_t) j] = 1.0 / std::pow(rope_theta, (2.0 * j) / (2.0 * rotary));
    }
    constexpr int64_t CHUNK = 4096;
    const int64_t     nc    = (context + CHUNK - 1) / CHUNK;
    auto worker = [&](int64_t ci) {
        const int64_t p0 = ci * CHUNK;
        const int64_t p1 = std::min(context, p0 + CHUNK);
        for (int64_t pos = p0; pos < p1; ++pos) {
            float * cd = cos_out + (size_t) pos * (size_t) rotary;
            float * sd = sin_out + (size_t) pos * (size_t) rotary;
            for (int j = 0; j < rotary; ++j) {
                const double ang = (double) pos * inv_freq[(size_t) j];
                cd[j] = (float) std::cos(ang);
                sd[j] = (float) std::sin(ang);
            }
        }
    };
    if (nc > 1 && parallel_for) {
        parallel_for(nc, worker);
    } else {
        for (int64_t ci = 0; ci < nc; ++ci) {
            worker(ci);
        }
    }
}

}  // namespace q4e_gguf
}  // namespace axera

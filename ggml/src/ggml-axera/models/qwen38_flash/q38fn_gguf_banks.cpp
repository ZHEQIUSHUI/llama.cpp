// Direct 4-shard GGUF -> CMM weight bank builder for Qwen3.8-Flash-Next (125B-A6B, qwen38_flash).
// Zero BSP dependency: compiles both inside ggml-axera (ARM64 NEON) and standalone on x86 host.

#include "q38fn_gguf_banks.h"

#include "../../core/mx.h"
#include "../../core/nvfp4_fast.h"
#include "../qwen4exp/q8_row_neon.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace axera {
namespace q38f_gguf {
namespace {

constexpr int    NL        = 48;
constexpr int    NG        = 36;
constexpr int    NQ        = 12;
constexpr int    H         = 2560;
constexpr int    BR        = 4;
constexpr int    ROT       = 32;
constexpr int    VOCAB     = 248320;
constexpr int    EXPERTS   = 512;
constexpr int    GDN_Q_W   = 2048;
constexpr int    GDN_V_W   = 6144;
constexpr int    GDN_HV    = 48;
constexpr int    GDN_D     = 128;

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
            throw std::runtime_error(std::string("q38f_gguf: pread failed on ") + what + " at off=" +
                                     std::to_string((long long) (off + (off_t) done)) + ": " +
                                     (r < 0 ? strerror(errno) : "EOF"));
        }
        done += (size_t) r;
    }
}

void read_range(const q4e_gguf::tensor_ref & tr, size_t off, size_t n, void * dst, const char * what) {
    if (off + n > tr.nbytes) {
        throw std::runtime_error(std::string("q38f_gguf: out-of-range read on ") + what);
    }
    if (tr.fd >= 0) {
        pread_exact(tr.fd, dst, n, tr.foff + (off_t) off, what);
    } else if (tr.ptr) {
        memcpy(dst, tr.ptr + off, n);
    } else {
        throw std::runtime_error(std::string("q38f_gguf: null source for ") + what);
    }
}

const q4e_gguf::tensor_ref & req_t(const std::map<std::string, q4e_gguf::tensor_ref> & m, const std::string & name) {
    auto it = m.find(name);
    if (it == m.end()) {
        throw std::runtime_error("q38f_gguf: missing GGUF tensor: " + name);
    }
    return it->second;
}

const q4e_gguf::tensor_ref & req_t(const std::map<std::string, q4e_gguf::tensor_ref> & m, const char * name) {
    return req_t(m, std::string(name));
}

std::string blk(int il, const char * suffix) {
    return "blk." + std::to_string(il) + "." + suffix;
}

int64_t t_ne(const q4e_gguf::tensor_ref & tr) {
    return tr.ne[0] * tr.ne[1] * tr.ne[2] * tr.ne[3];
}

float fp16_to_f32_scalar(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            float v = std::ldexp((float) m, -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// Fast E8M0 scale table: 2^(e - 127)
inline float e8m0_scale(uint8_t e) {
    if (e == 0) {
        return std::ldexp(1.0f, -127);
    }
    if (e == 255) {
        return 0.0f;
    }
    const uint32_t u = (uint32_t) e << 23;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// Decode n_blocks MXFP8 blocks (33 bytes each: 1B E8M0 + 32B E4M3) -> FP32 [n_blocks * 32]
void decode_mxfp8_blocks(const uint8_t * src, int64_t n_blocks, float * dst) {
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t * blk_p = src + (size_t) b * 33;
        const float     sc    = e8m0_scale(blk_p[0]);
        const uint8_t * q     = blk_p + 1;
        float *         o     = dst + (size_t) b * 32;
        for (int j = 0; j < 32; ++j) {
            o[j] = axera_e4m3_to_f32_fast(q[j]) * sc;
        }
    }
}

// Decode n_blocks Q8_0 blocks (34 bytes each: 2B fp16 scale + 32B int8) -> BF16 [n_blocks * 32]
void decode_q8_0_row_to_bf16(const uint8_t * src, int64_t n_blocks, uint16_t * dst) {
    for (int64_t b = 0; b < n_blocks; ++b, src += 34) {
        uint16_t hh;
        memcpy(&hh, src, 2);
        const float    d = fp16_to_f32_scalar(hh);
        const int8_t * q = (const int8_t *) (src + 2);
#if defined(__aarch64__) && defined(__ARM_NEON)
        q8_row_neon_32(q, d, dst + (size_t) b * 32);
#else
        for (int j = 0; j < 32; ++j) {
            dst[(size_t) b * 32 + (size_t) j] = axera_f32_to_bf16_rne(d * (float) q[j]);
        }
#endif
    }
}

// Read any small/medium GGUF tensor (F32 / BF16 / MXFP8) into contiguous FP32 vector.
void read_tensor_as_f32(const q4e_gguf::tensor_ref & tr, std::vector<float> & out,
                        const build_ops & ops, const char * what) {
    const int64_t ne = t_ne(tr);
    out.resize((size_t) ne);
    if (tr.type == TTYPE_F32) {
        read_range(tr, 0, tr.nbytes, out.data(), what);
    } else if (tr.type == TTYPE_BF16) {
        std::vector<uint16_t> raw((size_t) ne);
        read_range(tr, 0, tr.nbytes, raw.data(), what);
        for (int64_t i = 0; i < ne; ++i) {
            out[(size_t) i] = axera_bf16_to_f32(raw[(size_t) i]);
        }
    } else if (tr.type == TTYPE_MXFP8) {
        const int64_t n_blocks = ne / 32;
        std::vector<uint8_t> raw(tr.nbytes);
        read_range(tr, 0, tr.nbytes, raw.data(), what);
        constexpr int64_t BLK_CH = 4096;
        const int64_t nc = (n_blocks + BLK_CH - 1) / BLK_CH;
        auto work = [&](int64_t ci) {
            const int64_t b0 = ci * BLK_CH;
            const int64_t nb = std::min(BLK_CH, n_blocks - b0);
            decode_mxfp8_blocks(raw.data() + (size_t) b0 * 33, nb, out.data() + (size_t) b0 * 32);
        };
        if (nc > 1 && ops.parallel_for) {
            ops.parallel_for(nc, work);
        } else {
            for (int64_t ci = 0; ci < nc; ++ci) work(ci);
        }
    } else {
        throw std::runtime_error(std::string("q38f_gguf: unsupported dtype ") + std::to_string(tr.type) + " for " + what);
    }
    if (tr.fd >= 0 && ops.fadvise_dontneed) {
        ops.fadvise_dontneed(tr.fd, tr.foff, (off_t) tr.nbytes);
    }
}

void write_f32_as_bf16(const float * src, int64_t n, uint16_t * dst, const build_ops & ops) {
    constexpr int64_t CH = 65536;
    const int64_t nc = (n + CH - 1) / CH;
    auto work = [&](int64_t ci) {
        const int64_t i0 = ci * CH;
        const int64_t i1 = std::min(n, i0 + CH);
        for (int64_t i = i0; i < i1; ++i) {
            dst[i] = axera_f32_to_bf16_rne(src[i]);
        }
    };
    if (nc > 1 && ops.parallel_for) {
        ops.parallel_for(nc, work);
    } else {
        for (int64_t ci = 0; ci < nc; ++ci) work(ci);
    }
}

// Exact quantize_inputs.py::encode() in FP32 -> NVFP4 packed codes + E4M3 scales + F32 scale2.
float quantize_f32_to_nvfp4(const float * src, int64_t n, uint8_t * dst_q, uint8_t * dst_s, const build_ops & ops) {
    if (n % 16 != 0) {
        throw std::runtime_error("q38f_gguf: NVFP4 size not divisible by 16");
    }
    const int64_t ng = n / 16;
    constexpr int64_t GCH = 4096;
    const int64_t nc = (ng + GCH - 1) / GCH;
    std::vector<float> cmx((size_t) nc, 0.0f);
    auto amax_w = [&](int64_t ci) {
        const int64_t i0 = ci * GCH * 16;
        const int64_t i1 = std::min(n, i0 + GCH * 16);
        float m = 0.0f;
        for (int64_t i = i0; i < i1; ++i) {
            m = std::fmax(m, std::fabs(src[i]));
        }
        cmx[(size_t) ci] = m;
    };
    if (nc > 1 && ops.parallel_for) {
        ops.parallel_for(nc, amax_w);
    } else {
        for (int64_t ci = 0; ci < nc; ++ci) amax_w(ci);
    }
    float amax = 0.0f;
    for (float v : cmx) amax = std::fmax(amax, v);
    float s2 = amax / (6.0f * 448.0f);
    if (s2 == 0.0f) {
        s2 = 1.0f;
    }
    auto q_w = [&](int64_t ci) {
        const int64_t g0 = ci * GCH;
        const int64_t g1 = std::min(ng, g0 + GCH);
        for (int64_t g = g0; g < g1; ++g) {
            axera_nvfp4_block16_fast(src + g * 16, s2, dst_q + g * 8, dst_s + g);
        }
    };
    if (nc > 1 && ops.parallel_for) {
        ops.parallel_for(nc, q_w);
    } else {
        for (int64_t ci = 0; ci < nc; ++ci) q_w(ci);
    }
    return s2;
}

// Quantize BF16-rounded values (matching upstream quantize_inputs.py which encodes BF16 originals!).
// For FP32-original ports (norms, a_log), set round_bf16=false; for BF16-original ports, round_bf16=true.
float quantize_f32_to_nvfp4_exact(const float * src, int64_t n, bool round_bf16,
                                  uint8_t * dst_q, uint8_t * dst_s, const build_ops & ops) {
    if (!round_bf16) {
        return quantize_f32_to_nvfp4(src, n, dst_q, dst_s, ops);
    }
    const int64_t ng = n / 16;
    constexpr int64_t GCH = 4096;
    const int64_t nc = (ng + GCH - 1) / GCH;
    std::vector<float> cmx((size_t) nc, 0.0f);
    auto amax_w = [&](int64_t ci) {
        const int64_t i0 = ci * GCH * 16;
        const int64_t i1 = std::min(n, i0 + GCH * 16);
        float m = 0.0f;
        for (int64_t i = i0; i < i1; ++i) {
            const float v = axera_bf16_to_f32(axera_f32_to_bf16_rne(src[i]));
            m = std::fmax(m, std::fabs(v));
        }
        cmx[(size_t) ci] = m;
    };
    if (nc > 1 && ops.parallel_for) ops.parallel_for(nc, amax_w);
    else for (int64_t ci = 0; ci < nc; ++ci) amax_w(ci);
    float amax = 0.0f;
    for (float v : cmx) amax = std::fmax(amax, v);
    float s2 = amax / (6.0f * 448.0f);
    if (s2 == 0.0f) s2 = 1.0f;
    auto q_w = [&](int64_t ci) {
        const int64_t g0 = ci * GCH;
        const int64_t g1 = std::min(ng, g0 + GCH);
        float b[16];
        for (int64_t g = g0; g < g1; ++g) {
            for (int j = 0; j < 16; ++j) {
                b[j] = axera_bf16_to_f32(axera_f32_to_bf16_rne(src[g * 16 + j]));
            }
            axera_nvfp4_block16_fast(b, s2, dst_q + g * 8, dst_s + g);
        }
    };
    if (nc > 1 && ops.parallel_for) ops.parallel_for(nc, q_w);
    else for (int64_t ci = 0; ci < nc; ++ci) q_w(ci);
    return s2;
}

// GDN V-head permutation: GGUF stores [3, 16, inner...] -> AX8860 expects [16, 3, inner...]
void permute_gdn_v_rows(const float * src, float * dst, int64_t inner) {
    for (int g = 0; g < 16; ++g) {
        for (int s = 0; s < 3; ++s) {
            const int dst_h = g * 3 + s;
            const int src_h = s * 16 + g;
            memcpy(dst + (size_t) dst_h * (size_t) inner,
                   src + (size_t) src_h * (size_t) inner,
                   (size_t) inner * sizeof(float));
        }
    }
}

// GDN W_o permutation: GGUF [2560, 3, 16, 128] -> AX8860 [2560, 16, 3, 128]
void permute_gdn_wo_cols(const float * src, float * dst, int64_t rows, const build_ops & ops) {
    auto work = [&](int64_t r) {
        const float * sr = src + (size_t) r * GDN_V_W;
        float *       dr = dst + (size_t) r * GDN_V_W;
        for (int g = 0; g < 16; ++g) {
            for (int s = 0; s < 3; ++s) {
                memcpy(dr + (size_t) (g * 3 + s) * GDN_D,
                       sr + (size_t) (s * 16 + g) * GDN_D,
                       (size_t) GDN_D * sizeof(float));
            }
        }
    };
    if (ops.parallel_for) ops.parallel_for(rows, work);
    else for (int64_t r = 0; r < rows; ++r) work(r);
}

// QSA W_o repack: GGUF [4, 640, 6, 1024] -> AX8860 [4, 6, 640, 1024]
void repack_qsa_wo(const float * src, float * dst, const build_ops & ops) {
    auto work = [&](int64_t oc_t) {
        for (int ic_t = 0; ic_t < 6; ++ic_t) {
            for (int r = 0; r < 640; ++r) {
                const float * s = src + (((size_t) oc_t * 640 + (size_t) r) * 6 + (size_t) ic_t) * 1024;
                float *       d = dst + (((size_t) oc_t * 6 + (size_t) ic_t) * 640 + (size_t) r) * 1024;
                memcpy(d, s, 1024 * sizeof(float));
            }
        }
    };
    if (ops.parallel_for) ops.parallel_for(4, work);
    else for (int64_t oc_t = 0; oc_t < 4; ++oc_t) work(oc_t);
}

struct bind_entry {
    size_t fi  = 0;
    size_t off = 0;
    size_t sz  = 0;
};

struct bind_index {
    std::array<size_t, 5> file_sizes{};
    nlohmann::json        root;

    bool has_role(const char * role) const {
        return root.at("roles").contains(role);
    }

    bind_entry get(const char * role, size_t inst, const char * port) const {
        const auto & e = root.at("roles").at(role).at("instances").at(inst).at(port);
        return { e.at(0).get<size_t>(), e.at(1).get<size_t>(), e.at(2).get<size_t>() };
    }
};

bind_index parse_bind(const std::string & path) {
    std::ifstream f(path);
    if (!f.good()) {
        throw std::runtime_error("q38f_gguf: cannot read " + path);
    }
    bind_index bi;
    bi.root = nlohmann::json::parse(f);
    const auto & files = bi.root.at("files");
    if (files.size() != 5) {
        throw std::runtime_error("q38f_gguf: expected 5 files in bind.json");
    }
    for (auto it = bi.root.at("roles").begin(); it != bi.root.at("roles").end(); ++it) {
        for (const auto & inst : it.value().at("instances")) {
            for (auto pit = inst.begin(); pit != inst.end(); ++pit) {
                const size_t fi  = pit.value().at(0).get<size_t>();
                const size_t off = pit.value().at(1).get<size_t>();
                const size_t sz  = pit.value().at(2).get<size_t>();
                if (fi < 5 && off + sz > bi.file_sizes[fi]) {
                    bi.file_sizes[fi] = off + sz;
                }
            }
        }
    }
    return bi;
}

}  // namespace

sharded_gguf::~sharded_gguf() {
    close_all();
}

void sharded_gguf::close_all() {
    for (auto * s : shards) {
        delete s;
    }
    shards.clear();
    tensors.clear();
}

void sharded_gguf::open_shards(const std::vector<std::string> & shard_paths) {
    close_all();
    for (const auto & p : shard_paths) {
        auto * gf = new q4e_gguf::gguf_file();
        try {
            gf->open_index(p);
        } catch (...) {
            delete gf;
            close_all();
            throw;
        }
        // Skip shard 00002 if it only contains per_layer_token_embd.weight (keeps fd table clean)
        if (gf->tensors.size() == 1 && gf->tensors.count("per_layer_token_embd.weight")) {
            delete gf;
            continue;
        }
        for (const auto & [k, v] : gf->tensors) {
            tensors[k] = v;
        }
        shards.push_back(gf);
    }
}

std::vector<std::string> discover_gguf_shards(const std::string & any_shard_path) {
    static const std::regex re("^(.*-)([0-9]{5})-of-([0-9]{5})(\\.gguf)$");
    std::smatch m;
    if (!std::regex_match(any_shard_path, m, re)) {
        return { any_shard_path };
    }
    const std::string prefix = m[1].str();
    const int         total  = std::stoi(m[3].str());
    const std::string suffix = m[4].str();
    std::vector<std::string> out;
    out.reserve((size_t) total);
    for (int i = 1; i <= total; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%05d-of-%05d", i, total);
        out.push_back(prefix + buf + suffix);
    }
    return out;
}

build_stats build_all_banks(const std::string & bind_json_path,
                            const std::map<std::string, q4e_gguf::tensor_ref> & tensors,
                            int64_t context_len,
                            const build_ops & ops) {
    const double t_all0 = now_sec();
    build_stats  st{};
    const bind_index bi = parse_bind(bind_json_path);

    // Ensure rope.bin covers full context_len (cos + bcos + sin + bsin BF16)
    const size_t tb = (size_t) context_len * ROT * sizeof(uint16_t);
    const size_t bb = tb / 4;
    const size_t rope_need = 2 * (tb + bb);

    std::array<uint8_t *, 5> fptr{};
    std::array<size_t, 5>    fsz = bi.file_sizes;
    if (fsz[4] < rope_need) {
        fsz[4] = rope_need;
    }
    for (size_t fi = 0; fi < 5; ++fi) {
        fptr[fi] = ops.alloc_file(fi, fsz[fi]);
        st.total_cmm_bytes += fsz[fi];
    }

    auto slice_ptr = [&](const bind_entry & e) -> uint8_t * {
        return fptr[e.fi] + e.off;
    };
    auto flush_e = [&](const bind_entry & e) {
        if (ops.flush_slice) {
            ops.flush_slice(e.fi, e.off, e.sz);
        }
    };
    auto flush_span = [&](size_t fi, size_t off, size_t len) {
        if (ops.flush_slice && len > 0) {
            ops.flush_slice(fi, off, len);
        }
    };

    // ------------------------------------------------------------------
    // 1) Generate rope.bin in-memory (bit-exact with mk_q38flash_pkg.py)
    // ------------------------------------------------------------------
    {
        const double t0 = now_sec();
        float inv_freq[ROT];
        for (int j = 0; j < ROT; ++j) {
            inv_freq[j] = (float) std::pow(10000000.0, -double(2 * j) / 64.0);
        }
        uint16_t * cos_p  = (uint16_t *) (fptr[4] + 0);
        uint16_t * bcos_p = (uint16_t *) (fptr[4] + tb);
        uint16_t * sin_p  = (uint16_t *) (fptr[4] + tb + bb);
        uint16_t * bsin_p = (uint16_t *) (fptr[4] + 2 * tb + bb);
        constexpr int64_t RCH = 4096;
        const int64_t nrc = (context_len + RCH - 1) / RCH;
        auto work = [&](int64_t ci) {
            const int64_t p0 = ci * RCH;
            const int64_t p1 = std::min(context_len, p0 + RCH);
            for (int64_t p = p0; p < p1; ++p) {
                const float pf = (float) p;
                uint16_t * cr = cos_p + (size_t) p * ROT;
                uint16_t * sr = sin_p + (size_t) p * ROT;
                for (int j = 0; j < ROT; ++j) {
                    const float a = pf * inv_freq[j];
                    cr[j] = axera_f32_to_bf16_rne(std::cos(a));
                    sr[j] = axera_f32_to_bf16_rne(std::sin(a));
                }
                if ((p & 3) == 0) {
                    const size_t b = (size_t) (p >> 2);
                    memcpy(bcos_p + b * ROT, cr, ROT * sizeof(uint16_t));
                    memcpy(bsin_p + b * ROT, sr, ROT * sizeof(uint16_t));
                }
            }
        };
        if (ops.parallel_for) ops.parallel_for(nrc, work);
        else for (int64_t ci = 0; ci < nrc; ++ci) work(ci);
        flush_span(4, 0, fsz[4]);
        st.rope_sec = now_sec() - t0;
    }

    // ------------------------------------------------------------------
    // 2) Stream ALL 48 MoE Expert Layers (100% BIT-EXACT NVFP4 unpack!)
    //    Sort by (fd, foff) for pure sequential NVMe streaming!
    // ------------------------------------------------------------------
    {
        const double t0 = now_sec();
        struct exp_job {
            int         layer;
            bool        is_down;
            int         fd;
            off_t       foff;
            bind_entry  w_dst;
            bind_entry  s_dst;
            bind_entry  s2_dst;
            std::string w_name;
            std::string s_name;
        };
        std::vector<exp_job> jobs;
        jobs.reserve(NL * 2);
        for (int l = 0; l < NL; ++l) {
            const bool is_qsa = (l % 4 == 3);
            const char * role = is_qsa ? "moe_qsa" : "moe_gdn";
            const size_t inst = is_qsa ? (size_t) (l / 4) : (size_t) ((l / 4) * 3 + (l % 4));
            const std::string wg = blk(l, "ffn_gate_up_exps.weight");
            const std::string sg = blk(l, "ffn_gate_up_exps.scale");
            const std::string wd = blk(l, "ffn_down_exps.weight");
            const std::string sd = blk(l, "ffn_down_exps.scale");
            const auto & trg = req_t(tensors, wg);
            const auto & trd = req_t(tensors, wd);
            jobs.push_back({ l, false, trg.fd, trg.foff,
                             bi.get(role, inst, "w_gate"),
                             bi.get(role, inst, "w_scale_gate"),
                             bi.get(role, inst, "w_scale2_gate"),
                             wg, sg });
            jobs.push_back({ l, true, trd.fd, trd.foff,
                             bi.get(role, inst, "w_down"),
                             bi.get(role, inst, "w_scale_down"),
                             bi.get(role, inst, "w_scale2_down"),
                             wd, sd });
        }
        std::sort(jobs.begin(), jobs.end(), [](const exp_job & a, const exp_job & b) {
            if (a.fd != b.fd) return a.fd < b.fd;
            return a.foff < b.foff;
        });

        for (const auto & jb : jobs) {
            const auto & tw = req_t(tensors, jb.w_name);
            const auto & ts = req_t(tensors, jb.s_name);
            if (tw.type != TTYPE_NVFP4) {
                throw std::runtime_error("q38f_gguf: expected NVFP4 for " + jb.w_name);
            }
            const int64_t K          = jb.is_down ? 640 : 2560;
            const int64_t R_per_exp  = jb.is_down ? 2560 : 1280;
            const size_t  in_row_b   = (size_t) (K / 64) * 36;
            const size_t  in_exp_b   = (size_t) R_per_exp * in_row_b;
            const size_t  q_row_b    = (size_t) (K / 2);
            const size_t  s_row_b    = (size_t) (K / 16);
            const size_t  q_exp_b    = (size_t) R_per_exp * q_row_b;
            const size_t  s_exp_b    = (size_t) R_per_exp * s_row_b;

            uint8_t * dst_q = slice_ptr(jb.w_dst);
            uint8_t * dst_s = slice_ptr(jb.s_dst);

            // Process in chunks of 32 experts (~58 MiB staging -> low OS RAM, full NVMe QD)
            constexpr int ECHUNK = 32;
            std::vector<uint8_t> stage((size_t) ECHUNK * in_exp_b);
            for (int e0 = 0; e0 < EXPERTS; e0 += ECHUNK) {
                const int ne = std::min(ECHUNK, EXPERTS - e0);
                // Parallel pread + immediate NEON unpack per expert while hot in L2/L3!
                auto worker = [&](int64_t ei) {
                    const int e = e0 + (int) ei;
                    uint8_t * sbuf = stage.data() + (size_t) ei * in_exp_b;
                    read_range(tw, (size_t) e * in_exp_b, in_exp_b, sbuf, jb.w_name.c_str());
                    uint8_t * eq = dst_q + (size_t) e * q_exp_b;
                    uint8_t * es = dst_s + (size_t) e * s_exp_b;
                    for (int64_t r = 0; r < R_per_exp; ++r) {
                        axera_unpack_nvfp4_row_fast(sbuf + (size_t) r * in_row_b, K,
                                                    eq + (size_t) r * q_row_b,
                                                    es + (size_t) r * s_row_b);
                    }
                };
                if (ops.parallel_for) ops.parallel_for(ne, worker);
                else for (int64_t ei = 0; ei < ne; ++ei) worker(ei);

                flush_span(jb.w_dst.fi, jb.w_dst.off + (size_t) e0 * q_exp_b, (size_t) ne * q_exp_b);
                flush_span(jb.s_dst.fi, jb.s_dst.off + (size_t) e0 * s_exp_b, (size_t) ne * s_exp_b);
                if (tw.fd >= 0 && ops.fadvise_dontneed) {
                    ops.fadvise_dontneed(tw.fd, tw.foff + (off_t) ((size_t) e0 * in_exp_b), (off_t) ((size_t) ne * in_exp_b));
                }
            }

            // Copy scale2 (gate_up duplicates [s2, s2] per expert; down is 1:1)
            float s2_in[EXPERTS];
            read_range(ts, 0, sizeof(s2_in), s2_in, jb.s_name.c_str());
            float * s2_out = (float *) slice_ptr(jb.s2_dst);
            if (!jb.is_down) {
                for (int e = 0; e < EXPERTS; ++e) {
                    s2_out[2 * e + 0] = s2_in[e];
                    s2_out[2 * e + 1] = s2_in[e];
                }
            } else {
                memcpy(s2_out, s2_in, sizeof(s2_in));
            }
            flush_e(jb.s2_dst);
        }
        st.experts_sec = now_sec() - t0;
        if (ops.log_info) {
            char msg[160];
            std::snprintf(msg, sizeof(msg), "axera q38f_gguf: 48L NVFP4 experts unpacked in %.2f s (bit-exact)", st.experts_sec);
            ops.log_info(msg);
        }
    }

    // ------------------------------------------------------------------
    // 3) Build Dense Layer Weights (GDN 36L + QSA 12L + PLE L1 + Final GR)
    // ------------------------------------------------------------------
    {
        const double t0 = now_sec();

        auto dec_base = [&](const char * pname, int n_layers) -> std::pair<bind_entry, size_t> {
            const bind_entry e = bi.get("decode", 0, pname);
            if (e.sz % (size_t) n_layers != 0) {
                throw std::runtime_error(std::string("q38f_gguf: non-divisible decode bank ") + pname);
            }
            return { e, e.sz / (size_t) n_layers };
        };
        auto dec_layer_ptr = [&](const std::pair<bind_entry, size_t> & b, int li) -> uint8_t * {
            return fptr[b.first.fi] + b.first.off + (size_t) li * b.second;
        };

        const auto d_gdn_s2       = dec_base("gdn_nvfp4_scales2", NG);
        const auto d_qsa_s2       = dec_base("qsa_nvfp4_scales2", NQ);
        const bind_entry d_fin_s2 = bi.get("decode", 0, "final_gr_nvfp4_scales2");

        auto write_dec_packed = [&](const char * prefix, const char * name, int n_layers, int li,
                                    const std::pair<bind_entry, size_t> & s2_bank, int slot,
                                    const float * f32, int64_t ne, bool round_bf16) {
            const std::string wp = std::string(prefix) + "_" + name;
            const std::string sp = std::string(prefix) + "_nvfp4_scale_" + name;
            const auto wb = dec_base(wp.c_str(), n_layers);
            const auto sb = dec_base(sp.c_str(), n_layers);
            const float s2 = quantize_f32_to_nvfp4_exact(f32, ne, round_bf16,
                                                         dec_layer_ptr(wb, li), dec_layer_ptr(sb, li), ops);
            float * s2p = (float *) dec_layer_ptr(s2_bank, li);
            s2p[slot] = s2;
        };

        auto write_nvfp4_role = [&](const char * role, size_t inst, const char * wp, const char * sp, const char * s2p,
                                    const float * f32, int64_t ne, bool round_bf16) {
            const bind_entry ew  = bi.get(role, inst, wp);
            const bind_entry es  = bi.get(role, inst, sp);
            const bind_entry es2 = bi.get(role, inst, s2p);
            const float s2 = quantize_f32_to_nvfp4_exact(f32, ne, round_bf16, slice_ptr(ew), slice_ptr(es), ops);
            *(float *) slice_ptr(es2) = s2;
        };

        auto write_route = [&](const char * role, size_t inst, int l) {
            std::vector<float> rb;
            const std::string kn = blk(l, "ffn_gate_inp.weight");
            read_tensor_as_f32(req_t(tensors, kn), rb, ops, kn.c_str());
            write_f32_as_bf16(rb.data(), (int64_t) rb.size(), (uint16_t *) slice_ptr(bi.get(role, inst, "w_route")), ops);
            float * sr = (float *) slice_ptr(bi.get(role, inst, "w_scale_route"));
            for (int e = 0; e < EXPERTS; ++e) sr[e] = 1.0f;
            *(float *) slice_ptr(bi.get(role, inst, "w_scale2_route")) = 1.0f;
        };

        std::vector<float> buf, buf2;

        // ---- 36 GDN layers ----
        for (int gi = 0; gi < NG; ++gi) {
            const int l = (gi / 3) * 4 + (gi % 3);

            auto do_gdn_hc = [&](const char * gguf_kind, const char * dec_kind, const char * pf_role, int base_slot) {
                const std::string k_norm = blk(l, (std::string("hc_") + gguf_kind + "_norm.weight").c_str());
                const std::string k_dn   = blk(l, (std::string("hc_") + gguf_kind + "_down.weight").c_str());
                const std::string k_up   = blk(l, (std::string("hc_") + gguf_kind + "_up.weight").c_str());
                const std::string k_wr   = blk(l, (std::string("hc_") + gguf_kind + "_inject.weight").c_str());

                read_tensor_as_f32(req_t(tensors, k_norm), buf, ops, k_norm.c_str());
                for (float & v : buf) v -= 1.0f;
                memcpy(slice_ptr(bi.get(pf_role, (size_t) gi, "gr_norm")), buf.data(), buf.size() * sizeof(float));
                write_dec_packed("gdn", (std::string(dec_kind) + "_norm").c_str(), NG, gi, d_gdn_s2, base_slot + 0,
                                 buf.data(), (int64_t) buf.size(), false);

                read_tensor_as_f32(req_t(tensors, k_dn), buf, ops, k_dn.c_str());
                write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get(pf_role, (size_t) gi, "gr_down")), ops);
                write_dec_packed("gdn", (std::string(dec_kind) + "_down").c_str(), NG, gi, d_gdn_s2, base_slot + 1,
                                 buf.data(), (int64_t) buf.size(), true);

                read_tensor_as_f32(req_t(tensors, k_up), buf, ops, k_up.c_str());
                write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get(pf_role, (size_t) gi, "gr_up")), ops);
                write_dec_packed("gdn", (std::string(dec_kind) + "_up").c_str(), NG, gi, d_gdn_s2, base_slot + 2,
                                 buf.data(), (int64_t) buf.size(), true);

                read_tensor_as_f32(req_t(tensors, k_wr), buf, ops, k_wr.c_str());
                write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get(pf_role, (size_t) gi, "gr_write")), ops);
                write_dec_packed("gdn", (std::string(dec_kind) + "_write").c_str(), NG, gi, d_gdn_s2, base_slot + 3,
                                 buf.data(), (int64_t) buf.size(), true);
            };
            do_gdn_hc("attn", "attn", "gdn",     0);
            do_gdn_hc("ffn",  "mlp",  "moe_gdn", 4);

            // GDN attn_qkv [10240, 2560] -> w_q, w_k, w_v (V permuted [3,16]->[16,3])
            {
                const std::string kqkv = blk(l, "attn_qkv.weight");
                read_tensor_as_f32(req_t(tensors, kqkv), buf, ops, kqkv.c_str());
                const size_t q_ne = (size_t) GDN_Q_W * H;
                const size_t v_ne = (size_t) GDN_V_W * H;
                write_nvfp4_role("gdn", (size_t) gi, "w_q", "w_q_scale", "w_q_scale2", buf.data(), (int64_t) q_ne, true);
                write_nvfp4_role("gdn", (size_t) gi, "w_k", "w_k_scale", "w_k_scale2", buf.data() + q_ne, (int64_t) q_ne, true);
                buf2.resize(v_ne);
                permute_gdn_v_rows(buf.data() + 2 * q_ne, buf2.data(), (int64_t) GDN_D * H);
                write_nvfp4_role("gdn", (size_t) gi, "w_v", "w_v_scale", "w_v_scale2", buf2.data(), (int64_t) v_ne, true);
            }
            // GDN attn_gate [6144, 2560] -> w_z (permuted [3,16]->[16,3])
            {
                const std::string kz = blk(l, "attn_gate.weight");
                read_tensor_as_f32(req_t(tensors, kz), buf, ops, kz.c_str());
                buf2.resize(buf.size());
                permute_gdn_v_rows(buf.data(), buf2.data(), (int64_t) GDN_D * H);
                write_nvfp4_role("gdn", (size_t) gi, "w_z", "w_z_scale", "w_z_scale2", buf2.data(), (int64_t) buf2.size(), true);
            }
            // GDN ssm_alpha / ssm_beta [48, 2560] -> w_a / w_b (permuted [3,16]->[16,3])
            for (const auto & [gsuf, pname] : std::array<std::pair<const char *, const char *>, 2>{
                     { { "ssm_alpha.weight", "w_a" }, { "ssm_beta.weight", "w_b" } } }) {
                const std::string kn = blk(l, gsuf);
                read_tensor_as_f32(req_t(tensors, kn), buf, ops, kn.c_str());
                buf2.resize(buf.size());
                permute_gdn_v_rows(buf.data(), buf2.data(), H);
                const std::string sp  = std::string(pname) + "_scale";
                const std::string s2p = std::string(pname) + "_scale2";
                write_nvfp4_role("gdn", (size_t) gi, pname, sp.c_str(), s2p.c_str(), buf2.data(), (int64_t) buf2.size(), true);
            }
            // GDN ssm_out [2560, 6144] -> w_o (cols permuted [3,16]->[16,3])
            {
                const std::string ko = blk(l, "ssm_out.weight");
                read_tensor_as_f32(req_t(tensors, ko), buf, ops, ko.c_str());
                buf2.resize(buf.size());
                permute_gdn_wo_cols(buf.data(), buf2.data(), H, ops);
                write_nvfp4_role("gdn", (size_t) gi, "w_o", "w_o_scale", "w_o_scale2", buf2.data(), (int64_t) buf2.size(), true);
            }
            // GDN conv1d [10240, 4] -> w_q_conv, w_k_conv, w_v_conv (V permuted [3,16]->[16,3]) + decode NVFP4 slots 8..10
            {
                const std::string kc = blk(l, "ssm_conv1d.weight");
                read_tensor_as_f32(req_t(tensors, kc), buf, ops, kc.c_str());
                const size_t qc_ne = (size_t) GDN_Q_W * 4;
                const size_t vc_ne = (size_t) GDN_V_W * 4;
                write_f32_as_bf16(buf.data(), (int64_t) qc_ne, (uint16_t *) slice_ptr(bi.get("gdn", (size_t) gi, "w_q_conv")), ops);
                write_dec_packed("gdn", "w_q_conv", NG, gi, d_gdn_s2, 8, buf.data(), (int64_t) qc_ne, true);
                write_f32_as_bf16(buf.data() + qc_ne, (int64_t) qc_ne, (uint16_t *) slice_ptr(bi.get("gdn", (size_t) gi, "w_k_conv")), ops);
                write_dec_packed("gdn", "w_k_conv", NG, gi, d_gdn_s2, 9, buf.data() + qc_ne, (int64_t) qc_ne, true);
                buf2.resize(vc_ne);
                permute_gdn_v_rows(buf.data() + 2 * qc_ne, buf2.data(), (int64_t) GDN_D * 4);
                write_f32_as_bf16(buf2.data(), (int64_t) vc_ne, (uint16_t *) slice_ptr(bi.get("gdn", (size_t) gi, "w_v_conv")), ops);
                write_dec_packed("gdn", "w_v_conv", NG, gi, d_gdn_s2, 10, buf2.data(), (int64_t) vc_ne, true);
            }
            // GDN a_log (GGUF ssm_a = -exp(A_log) -> log(-ssm_a), permuted [3,16]->[16,3]) -> slot 11
            {
                const std::string ka = blk(l, "ssm_a");
                read_tensor_as_f32(req_t(tensors, ka), buf, ops, ka.c_str());
                for (float & v : buf) v = std::log(-v);
                buf2.resize(GDN_HV);
                permute_gdn_v_rows(buf.data(), buf2.data(), 1);
                memcpy(slice_ptr(bi.get("gdn", (size_t) gi, "a_log")), buf2.data(), GDN_HV * sizeof(float));
                write_dec_packed("gdn", "a_log", NG, gi, d_gdn_s2, 11, buf2.data(), GDN_HV, false);
            }
            // GDN dt_bias (permuted [3,16]->[16,3]) -> slot 12
            {
                const std::string kd = blk(l, "ssm_dt.bias");
                read_tensor_as_f32(req_t(tensors, kd), buf, ops, kd.c_str());
                buf2.resize(GDN_HV);
                permute_gdn_v_rows(buf.data(), buf2.data(), 1);
                write_f32_as_bf16(buf2.data(), GDN_HV, (uint16_t *) slice_ptr(bi.get("gdn", (size_t) gi, "dt_bias")), ops);
                write_dec_packed("gdn", "dt_bias", NG, gi, d_gdn_s2, 12, buf2.data(), GDN_HV, true);
            }
            // GDN o_norm_w (plain, NO -1) -> slot 13
            {
                const std::string ko = blk(l, "ssm_norm.weight");
                read_tensor_as_f32(req_t(tensors, ko), buf, ops, ko.c_str());
                write_f32_as_bf16(buf.data(), GDN_D, (uint16_t *) slice_ptr(bi.get("gdn", (size_t) gi, "o_norm_w")), ops);
                write_dec_packed("gdn", "o_norm_w", NG, gi, d_gdn_s2, 13, buf.data(), GDN_D, true);
            }
            // GDN shared_expert_gate [2560] -> slot 14 + moe_gdn.shared_expert_gate BF16
            {
                const std::string ksg = blk(l, "ffn_gate_inp_shexp.weight");
                read_tensor_as_f32(req_t(tensors, ksg), buf, ops, ksg.c_str());
                write_f32_as_bf16(buf.data(), H, (uint16_t *) slice_ptr(bi.get("moe_gdn", (size_t) gi, "shared_expert_gate")), ops);
                write_dec_packed("gdn", "shared_expert_gate", NG, gi, d_gdn_s2, 14, buf.data(), H, true);
            }
            // GDN shared_expert_mlp_{gate,up,down} (NVFP4 + dedicated scale + scale2)
            for (const auto & [gk, pk] : std::array<std::pair<const char *, const char *>, 3>{
                     { { "ffn_gate_shexp.weight", "gate" },
                       { "ffn_up_shexp.weight",   "up"   },
                       { "ffn_down_shexp.weight", "down" } } }) {
                const std::string kn = blk(l, gk);
                read_tensor_as_f32(req_t(tensors, kn), buf, ops, kn.c_str());
                const std::string wp  = std::string("w_shared_expert_mlp_") + pk;
                const std::string sp  = std::string("w_scale_shared_expert_mlp_") + pk;
                const std::string s2p = std::string("w_scale2_shared_expert_mlp_") + pk;
                write_nvfp4_role("moe_gdn", (size_t) gi, wp.c_str(), sp.c_str(), s2p.c_str(), buf.data(), (int64_t) buf.size(), true);
            }
            // GDN MoE router
            write_route("moe_gdn", (size_t) gi, l);
        }

        // ---- 12 QSA layers ----
        const char * qsa_role = bi.has_role("qsa.pm")
            ? "qsa.pm"
            : (bi.has_role("qsa.dense") ? "qsa.dense" : "qsa.sparse");
        for (int qi = 0; qi < NQ; ++qi) {
            const int l = qi * 4 + 3;

            auto do_qsa_hc = [&](const char * gguf_kind, const char * dec_kind, const char * pf_role, int base_slot) {
                const std::string k_norm = blk(l, (std::string("hc_") + gguf_kind + "_norm.weight").c_str());
                const std::string k_dn   = blk(l, (std::string("hc_") + gguf_kind + "_down.weight").c_str());
                const std::string k_up   = blk(l, (std::string("hc_") + gguf_kind + "_up.weight").c_str());
                const std::string k_wr   = blk(l, (std::string("hc_") + gguf_kind + "_inject.weight").c_str());

                read_tensor_as_f32(req_t(tensors, k_norm), buf, ops, k_norm.c_str());
                for (float & v : buf) v -= 1.0f;
                memcpy(slice_ptr(bi.get(pf_role, (size_t) qi, "gr_norm")), buf.data(), buf.size() * sizeof(float));
                write_dec_packed("qsa", (std::string(dec_kind) + "_norm").c_str(), NQ, qi, d_qsa_s2, base_slot + 0,
                                 buf.data(), (int64_t) buf.size(), false);

                read_tensor_as_f32(req_t(tensors, k_dn), buf, ops, k_dn.c_str());
                write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get(pf_role, (size_t) qi, "gr_down")), ops);
                write_dec_packed("qsa", (std::string(dec_kind) + "_down").c_str(), NQ, qi, d_qsa_s2, base_slot + 1,
                                 buf.data(), (int64_t) buf.size(), true);

                read_tensor_as_f32(req_t(tensors, k_up), buf, ops, k_up.c_str());
                write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get(pf_role, (size_t) qi, "gr_up")), ops);
                write_dec_packed("qsa", (std::string(dec_kind) + "_up").c_str(), NQ, qi, d_qsa_s2, base_slot + 2,
                                 buf.data(), (int64_t) buf.size(), true);

                read_tensor_as_f32(req_t(tensors, k_wr), buf, ops, k_wr.c_str());
                write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get(pf_role, (size_t) qi, "gr_write")), ops);
                write_dec_packed("qsa", (std::string(dec_kind) + "_write").c_str(), NQ, qi, d_qsa_s2, base_slot + 3,
                                 buf.data(), (int64_t) buf.size(), true);
            };
            do_qsa_hc("attn", "attn", qsa_role,  0);
            do_qsa_hc("ffn",  "mlp",  "moe_qsa", 4);

            // QSA w_q, w_k, w_v (slots 8, 9, 10 + BF16 prefill)
            for (const auto & [gk, pk, slot] : std::array<std::tuple<const char *, const char *, int>, 3>{
                     { { "attn_q.weight", "w_q", 8 },
                       { "attn_k.weight", "w_k", 9 },
                       { "attn_v.weight", "w_v", 10 } } }) {
                const std::string kn = blk(l, gk);
                read_tensor_as_f32(req_t(tensors, kn), buf, ops, kn.c_str());
                write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get(qsa_role, (size_t) qi, pk)), ops);
                write_dec_packed("qsa", pk, NQ, qi, d_qsa_s2, slot, buf.data(), (int64_t) buf.size(), true);
            }
            // QSA w_o (repack [4, 640, 6, 1024] -> [4, 6, 640, 1024], slot 11 + BF16 prefill)
            {
                const std::string ko = blk(l, "attn_output.weight");
                read_tensor_as_f32(req_t(tensors, ko), buf, ops, ko.c_str());
                buf2.resize(buf.size());
                repack_qsa_wo(buf.data(), buf2.data(), ops);
                write_f32_as_bf16(buf2.data(), (int64_t) buf2.size(), (uint16_t *) slice_ptr(bi.get(qsa_role, (size_t) qi, "w_o")), ops);
                write_dec_packed("qsa", "w_o", NQ, qi, d_qsa_s2, 11, buf2.data(), (int64_t) buf2.size(), true);
            }
            // QSA w_q_norm, w_k_norm (subtract 1.0f, slots 12, 13 + F32 prefill)
            for (const auto & [gk, pk, slot] : std::array<std::tuple<const char *, const char *, int>, 2>{
                     { { "attn_q_norm.weight", "w_q_norm", 12 },
                       { "attn_k_norm.weight", "w_k_norm", 13 } } }) {
                const std::string kn = blk(l, gk);
                read_tensor_as_f32(req_t(tensors, kn), buf, ops, kn.c_str());
                for (float & v : buf) v -= 1.0f;
                memcpy(slice_ptr(bi.get(qsa_role, (size_t) qi, pk)), buf.data(), buf.size() * sizeof(float));
                write_dec_packed("qsa", pk, NQ, qi, d_qsa_s2, slot, buf.data(), (int64_t) buf.size(), false);
            }
            // QSA indexer qk_proj (concat [q_proj(512,2560), k_proj(128,2560)] BF16) + indexer q/k norms (-1.0f F32)
            {
                const std::string kiq = blk(l, "indexer.q_proj.weight");
                const std::string kik = blk(l, "indexer.k_proj.weight");
                read_tensor_as_f32(req_t(tensors, kiq), buf,  ops, kiq.c_str());
                read_tensor_as_f32(req_t(tensors, kik), buf2, ops, kik.c_str());
                uint16_t * dst_iqk = (uint16_t *) slice_ptr(bi.get(qsa_role, (size_t) qi, "w_index_qk"));
                write_f32_as_bf16(buf.data(),  (int64_t) buf.size(),  dst_iqk, ops);
                write_f32_as_bf16(buf2.data(), (int64_t) buf2.size(), dst_iqk + buf.size(), ops);

                const std::string kinq = blk(l, "indexer.q_norm.weight");
                read_tensor_as_f32(req_t(tensors, kinq), buf, ops, kinq.c_str());
                for (float & v : buf) v -= 1.0f;
                memcpy(slice_ptr(bi.get(qsa_role, (size_t) qi, "w_index_q_norm")), buf.data(), buf.size() * sizeof(float));

                const std::string kink = blk(l, "indexer.k_norm.weight");
                read_tensor_as_f32(req_t(tensors, kink), buf, ops, kink.c_str());
                for (float & v : buf) v -= 1.0f;
                memcpy(slice_ptr(bi.get(qsa_role, (size_t) qi, "w_index_k_norm")), buf.data(), buf.size() * sizeof(float));
            }
            // QSA shared_expert_{gate,up,down} + shared_router (slots 14..17 + BF16 prefill)
            for (const auto & [gk, pf_pk, dec_pk, slot] : std::array<std::tuple<const char *, const char *, const char *, int>, 4>{
                     { { "ffn_gate_shexp.weight",     "w_shared_expert_mlp_gate", "w_shared_gate",   14 },
                       { "ffn_up_shexp.weight",       "w_shared_expert_mlp_up",   "w_shared_up",     15 },
                       { "ffn_down_shexp.weight",     "w_shared_expert_mlp_down", "w_shared_down",   16 },
                       { "ffn_gate_inp_shexp.weight", "shared_expert_gate",       "w_shared_router", 17 } } }) {
                const std::string kn = blk(l, gk);
                read_tensor_as_f32(req_t(tensors, kn), buf, ops, kn.c_str());
                write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get("moe_qsa", (size_t) qi, pf_pk)), ops);
                write_dec_packed("qsa", dec_pk, NQ, qi, d_qsa_s2, slot, buf.data(), (int64_t) buf.size(), true);
            }
            // QSA MoE router
            write_route("moe_qsa", (size_t) qi, l);
        }

        // ---- PLE (Layer 1) ----
        {
            read_tensor_as_f32(req_t(tensors, "blk.1.ple_key.weight"), buf, ops, "blk.1.ple_key.weight");
            write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get("decode", 0, "ple_key")), ops);
            read_tensor_as_f32(req_t(tensors, "blk.1.ple_value.weight"), buf, ops, "blk.1.ple_value.weight");
            write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get("decode", 0, "ple_value")), ops);
            for (const auto & [gk, dk] : std::array<std::pair<const char *, const char *>, 3>{
                     { { "blk.1.ple_norm_key.weight",   "ple_key_norm"   },
                       { "blk.1.ple_norm_query.weight", "ple_query_norm" },
                       { "blk.1.ple_norm_conv.weight",  "ple_conv_norm"  } } }) {
                read_tensor_as_f32(req_t(tensors, gk), buf, ops, gk);
                for (float & v : buf) v -= 1.0f;
                memcpy(slice_ptr(bi.get("decode", 0, dk)), buf.data(), buf.size() * sizeof(float));
            }
            read_tensor_as_f32(req_t(tensors, "blk.1.ple_conv1d.weight"), buf, ops, "blk.1.ple_conv1d.weight");
            write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get("decode", 0, "ple_conv_weight")), ops);
        }

        // ---- Final GR + dummy lm_norm_weight ----
        {
            float * fin_s2 = (float *) slice_ptr(d_fin_s2);
            read_tensor_as_f32(req_t(tensors, "output_hc_norm.weight"), buf, ops, "output_hc_norm.weight");
            for (float & v : buf) v -= 1.0f;
            memcpy(slice_ptr(bi.get("head", 0, "gr_norm")), buf.data(), buf.size() * sizeof(float));
            fin_s2[0] = quantize_f32_to_nvfp4_exact(buf.data(), (int64_t) buf.size(), false,
                                                    slice_ptr(bi.get("decode", 0, "final_gr_norm")),
                                                    slice_ptr(bi.get("decode", 0, "final_gr_nvfp4_scale_norm")), ops);

            read_tensor_as_f32(req_t(tensors, "output_hc_down.weight"), buf, ops, "output_hc_down.weight");
            write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get("head", 0, "gr_down")), ops);
            fin_s2[1] = quantize_f32_to_nvfp4_exact(buf.data(), (int64_t) buf.size(), true,
                                                    slice_ptr(bi.get("decode", 0, "final_gr_down")),
                                                    slice_ptr(bi.get("decode", 0, "final_gr_nvfp4_scale_down")), ops);

            read_tensor_as_f32(req_t(tensors, "output_hc_up.weight"), buf, ops, "output_hc_up.weight");
            write_f32_as_bf16(buf.data(), (int64_t) buf.size(), (uint16_t *) slice_ptr(bi.get("head", 0, "gr_up")), ops);
            fin_s2[2] = quantize_f32_to_nvfp4_exact(buf.data(), (int64_t) buf.size(), true,
                                                    slice_ptr(bi.get("decode", 0, "final_gr_up")),
                                                    slice_ptr(bi.get("decode", 0, "final_gr_nvfp4_scale_up")), ops);

            float * lmn = (float *) slice_ptr(bi.get("decode", 0, "lm_norm_weight"));
            for (int i = 0; i < H; ++i) lmn[i] = 1.0f;
        }
        st.dense_sec = now_sec() - t0;
    }

    // ------------------------------------------------------------------
    // 4) Stream token_embd (Q8_0 -> BF16) + output.weight (MXFP8 -> NVFP4)
    // ------------------------------------------------------------------
    {
        const double t0 = now_sec();
        // 4a) token_embd.weight [2560, 248320] Q8_0 -> decode.embedding_weight [248320, 2560] BF16
        {
            const auto & te = req_t(tensors, "token_embd.weight");
            const bind_entry dst_e = bi.get("decode", 0, "embedding_weight");
            uint16_t * dst_bf16 = (uint16_t *) slice_ptr(dst_e);
            constexpr int64_t RCH = 4096;
            const int64_t nrc = (VOCAB + RCH - 1) / RCH;
            if (te.type == TTYPE_Q8_0) {
                const size_t row_b = (size_t) (H / 32) * 34;
                auto work = [&](int64_t ci) {
                    const int64_t r0 = ci * RCH;
                    const int64_t nr = std::min<int64_t>(RCH, VOCAB - r0);
                    thread_local std::vector<uint8_t> raw;
                    const size_t nb = (size_t) nr * row_b;
                    if (raw.size() < nb) raw.resize(nb);
                    read_range(te, (size_t) r0 * row_b, nb, raw.data(), "token_embd.weight");
                    for (int64_t r = 0; r < nr; ++r) {
                        decode_q8_0_row_to_bf16(raw.data() + (size_t) r * row_b, H / 32,
                                                dst_bf16 + (size_t) (r0 + r) * H);
                    }
                };
                if (ops.parallel_for) ops.parallel_for(nrc, work);
                else for (int64_t ci = 0; ci < nrc; ++ci) work(ci);
            } else if (te.type == TTYPE_BF16) {
                read_range(te, 0, te.nbytes, dst_bf16, "token_embd.weight");
            } else {
                throw std::runtime_error("q38f_gguf: unsupported token_embd dtype " + std::to_string(te.type));
            }
            if (te.fd >= 0 && ops.fadvise_dontneed) {
                ops.fadvise_dontneed(te.fd, te.foff, (off_t) te.nbytes);
            }
        }

        // 4b) output.weight [2560, 248320] MXFP8 -> NVFP4 lm_head_weight + scale + scale2 (2-pass streaming!)
        {
            const auto & ow = req_t(tensors, "output.weight");
            const bind_entry ew  = bi.get("decode", 0, "lm_head_weight");
            const bind_entry es  = bi.get("decode", 0, "lm_head_scale");
            const bind_entry es2 = bi.get("decode", 0, "lm_head_scale2");
            uint8_t * dst_q = slice_ptr(ew);
            uint8_t * dst_s = slice_ptr(es);
            if (ow.type != TTYPE_MXFP8 && ow.type != TTYPE_BF16) {
                throw std::runtime_error("q38f_gguf: unsupported output.weight dtype " + std::to_string(ow.type));
            }
            constexpr int64_t RCH = 4096;
            const int64_t nrc = (VOCAB + RCH - 1) / RCH;
            const size_t  in_row_b = (ow.type == TTYPE_MXFP8) ? (size_t) (H / 32) * 33 : (size_t) H * 2;
            const size_t  q_row_b  = (size_t) (H / 2);
            const size_t  s_row_b  = (size_t) (H / 16);

            // Pass 1: find global amax over all 248,320 rows in streaming chunks (peak RAM < 40 MB!)
            std::vector<float> cmx((size_t) nrc, 0.0f);
            auto pass1 = [&](int64_t ci) {
                const int64_t r0 = ci * RCH;
                const int64_t nr = std::min<int64_t>(RCH, VOCAB - r0);
                thread_local std::vector<uint8_t> raw;
                thread_local std::vector<float>   frow;
                const size_t nb = (size_t) nr * in_row_b;
                if (raw.size() < nb) raw.resize(nb);
                if (frow.size() < (size_t) H) frow.resize((size_t) H);
                read_range(ow, (size_t) r0 * in_row_b, nb, raw.data(), "output.weight.p1");
                float m = 0.0f;
                for (int64_t r = 0; r < nr; ++r) {
                    if (ow.type == TTYPE_MXFP8) {
                        decode_mxfp8_blocks(raw.data() + (size_t) r * in_row_b, H / 32, frow.data());
                        for (int i = 0; i < H; ++i) {
                            const float v = axera_bf16_to_f32(axera_f32_to_bf16_rne(frow[(size_t) i]));
                            m = std::fmax(m, std::fabs(v));
                        }
                    } else {
                        m = std::fmax(m, axera_bf16_amax_fast((const uint16_t *) (raw.data() + (size_t) r * in_row_b), H));
                    }
                }
                cmx[(size_t) ci] = m;
            };
            if (ops.parallel_for) ops.parallel_for(nrc, pass1);
            else for (int64_t ci = 0; ci < nrc; ++ci) pass1(ci);
            float amax = 0.0f;
            for (float v : cmx) amax = std::fmax(amax, v);
            float s2 = amax / (6.0f * 448.0f);
            if (s2 == 0.0f) s2 = 1.0f;
            *(float *) slice_ptr(es2) = s2;

            // Pass 2: quantize rows -> NVFP4 codes + E4M3 scales
            auto pass2 = [&](int64_t ci) {
                const int64_t r0 = ci * RCH;
                const int64_t nr = std::min<int64_t>(RCH, VOCAB - r0);
                thread_local std::vector<uint8_t> raw;
                thread_local std::vector<float>   frow;
                const size_t nb = (size_t) nr * in_row_b;
                if (raw.size() < nb) raw.resize(nb);
                if (frow.size() < (size_t) H) frow.resize((size_t) H);
                read_range(ow, (size_t) r0 * in_row_b, nb, raw.data(), "output.weight.p2");
                for (int64_t r = 0; r < nr; ++r) {
                    uint8_t * dq = dst_q + (size_t) (r0 + r) * q_row_b;
                    uint8_t * ds = dst_s + (size_t) (r0 + r) * s_row_b;
                    if (ow.type == TTYPE_MXFP8) {
                        decode_mxfp8_blocks(raw.data() + (size_t) r * in_row_b, H / 32, frow.data());
                        for (int i = 0; i < H; ++i) {
                            frow[(size_t) i] = axera_bf16_to_f32(axera_f32_to_bf16_rne(frow[(size_t) i]));
                        }
                        for (int g = 0; g < H / 16; ++g) {
                            axera_nvfp4_block16_fast(frow.data() + g * 16, s2, dq + g * 8, ds + g);
                        }
                    } else {
                        axera_quantize_nvfp4_bf16_row_fast((const uint16_t *) (raw.data() + (size_t) r * in_row_b),
                                                           H, s2, dq, ds);
                    }
                }
            };
            if (ops.parallel_for) ops.parallel_for(nrc, pass2);
            else for (int64_t ci = 0; ci < nrc; ++ci) pass2(ci);
            if (ow.fd >= 0 && ops.fadvise_dontneed) {
                ops.fadvise_dontneed(ow.fd, ow.foff, (off_t) ow.nbytes);
            }
        }
        st.embd_head_sec = now_sec() - t0;
    }

    // Flush dense.bin non-expert region ([0, 6483963904) in 64 MiB slices; expert scales above 6.48 GB already flushed)
    {
        const bind_entry first_exp_sc = bi.get("moe_gdn", 0, "w_scale_gate");
        constexpr size_t FCH = 64u << 20;
        for (size_t off = 0; off < first_exp_sc.off; off += FCH) {
            flush_span(0, off, std::min(FCH, first_exp_sc.off - off));
        }
    }

    st.total_sec = now_sec() - t_all0;
    if (ops.log_info) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "axera q38f_gguf: built 5 banks (%.2f GiB) in %.2f s "
                      "(experts=%.2fs dense=%.2fs embd+head=%.2fs rope=%.2fs)",
                      st.total_cmm_bytes / 1073741824.0, st.total_sec,
                      st.experts_sec, st.dense_sec, st.embd_head_sec, st.rope_sec);
        ops.log_info(msg);
    }
    return st;
}

}  // namespace q38f_gguf
}  // namespace axera

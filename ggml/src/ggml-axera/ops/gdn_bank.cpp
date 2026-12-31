#include "gdn_bank.h"
#include "llm.h"
#include "../core/ax_nvme_cmm.h"

#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <regex>
#include <thread>
#include <vector>

namespace axera {

axera_cmm gdn_prefill_bank(const gdn_bank_shape & s, const std::map<std::string, ggml_tensor *> & t, const io_desc & d,
                           const rope & rp) {
    const int  L = s.L, ROT = s.ROT, VH = s.VH;
    const bool fp8   = s.fp8;
    auto       tiled = [&](int g) { return s.tiled(g); };
    static const std::regex re("b([0-3])_(attn|mlp)_(.+)");
    std::smatch             mt;
    if (!std::regex_match(d.name, mt, re)) {
        GGML_ABORT("axera %s: prefill: unexpected input %s\n", s.who, d.name.c_str());
    }
    const int         phase = std::stoi(mt[1]);
    const bool        mlp   = mt[2] == "mlp";
    const std::string n     = mt[3];
    const bool        cs    = n == "cos" || n == "sin";
    const int         nb    = (int) d.shape[0];
    GGML_ASSERT(d.shape.size() >= 2 && nb > 0 && (nb == L / 4 || cs) && d.bytes % nb == 0);
    axera_cmm     c  = axera_cmm_alloc_bank(d.bytes);
    const size_t  bb = d.bytes / nb;  // bytes per block
    std::vector<const ggml_tensor *> read;  // the GGUF tensors of one block: their mapped pages dropped right after it
    auto          T  = [&](int il, const char * g) -> ggml_tensor * {
        const std::string nm = "blk." + std::to_string(il) + "." + g;
        if (!t.count(nm)) {
            GGML_ABORT("axera %s: %s not in the graph\n", s.who, nm.c_str());
        }
        axera_page_in(t.at(nm));
        read.push_back(t.at(nm));
        return t.at(nm);
    };
    for (int b = 0; b < nb; ++b) {
        axera_mapped_drop_guard drop(read, true);
        const int il  = 4 * b + phase;
        uint8_t * dst = (uint8_t *) c->vir + (size_t) b * bb;
        auto put_f32 = [&](const std::vector<float> & v, float scale = 1.0f) {
            if (v.size() * sizeof(float) != bb && v.size() * sizeof(ggml_bf16_t) != bb) {
                GGML_ABORT("axera %s: bank %s: %zu values of dtype %d, the kernel's block takes %zu bytes (%zu / %d)\n",
                           s.who, d.name.c_str(), v.size(), d.dtype, bb, (size_t) d.bytes, nb);
            }
            for (size_t i = 0; i < v.size(); ++i) {
                if (d.dtype == 3) {
                    ((float *) dst)[i] = v[i] * scale;
                } else {
                    ((ggml_bf16_t *) dst)[i] = ggml_fp32_to_bf16(v[i] * scale);
                }
            }
        };
        auto fill = [&](float v) {  // a block's global scales / zero points: every element
            for (size_t i = 0; i < bb / (d.dtype == 3 ? 4 : 2); ++i) {
                if (d.dtype == 3) {
                    ((float *) dst)[i] = v;
                } else {
                    ((ggml_bf16_t *) dst)[i] = ggml_fp32_to_bf16(v);
                }
            }
        };
        // MX rows r0 .. of a weight (value heads of row size hr from vrow on in HF order); scales or codes
        auto rows = [&](const mx_weight & w, int64_t r0, int64_t nr, bool scales, int64_t vrow = -1, int64_t hr = 0) {
            const size_t rb = scales ? w.K / 32 : w.fp8 ? w.K : w.K / 2;
            GGML_ASSERT((size_t) nr * rb == bb);
            axera_host_pool().run(nr, [&](int64_t r) {
                int64_t src = r0 + r;
                if (vrow >= 0 && src >= vrow) {
                    const int64_t j = src - vrow;
                    src             = vrow + tiled((int) (j / hr)) * hr + j % hr;
                }
                w.row(src, scales, dst + r * rb);
            });
        };
        auto cols = [&](const mx_weight & w, bool scales) {  // value heads of the input (columns) in HF order
            const size_t rb = scales ? w.K / 32 : w.fp8 ? w.K : w.K / 2, cb = rb / VH;
            GGML_ASSERT((size_t) w.N * rb == bb);
            axera_host_pool().run(w.N, [&](int64_t r) {
                thread_local std::vector<uint8_t> src;
                src.resize(rb);
                w.row(r, scales, src.data());
                for (int g = 0; g < VH; ++g) {
                    memcpy(dst + r * rb + g * cb, src.data() + tiled(g) * cb, cb);
                }
            });
        };
        auto vec = [&](const char * g, bool heads, float scale = 1.0f) {  // a small tensor; per value head in HF order
            std::vector<float> v = f32_of(T(il, g));
            if (heads) {
                std::vector<float> u(v.size());
                for (int h = 0; h < VH; ++h) {
                    u[h] = v[tiled(h)];
                }
                v = u;
            }
            put_f32(v, scale);
        };
        if (mlp) {
            static const std::map<std::string, const char *> W = { { "1", "ffn_gate.weight" }, { "2", "ffn_up.weight" },
                                                                    { "3", "ffn_down.weight" } };
            if (n == "w_norm") {
                vec("post_attention_norm.weight", false);
            } else if (n == "input_permutation") {
                memset(dst, 0, bb);
            } else if (n.rfind("w_scale2_", 0) == 0) {
                fill(1.0f);
            } else if (n.rfind("w_zp_scale", 0) == 0) {
                fill(0.0f);
            } else if (n.size() == 2 && W.count(n.substr(1))) {
                const mx_weight w(T(il, W.at(n.substr(1))), fp8);
                rows(w, 0, w.N, false);
            } else if (n.rfind("w_scale", 0) == 0 && W.count(n.substr(7))) {
                const mx_weight w(T(il, W.at(n.substr(7))), fp8);
                rows(w, 0, w.N, true);
            } else {
                GGML_ABORT("axera %s: prefill: unexpected MLP input %s\n", s.who, d.name.c_str());
            }
            continue;
        }
        if (phase == 3) {  // gated attention
            static const std::map<std::string, const char *> W = { { "q", "attn_q.weight" }, { "k", "attn_k.weight" },
                                                                    { "v", "attn_v.weight" }, { "o", "attn_output.weight" } };
            const std::string p = n.substr(n.rfind('_') + 1);
            if (n == "w_norm_attn") {
                vec("attn_norm.weight", false);
            } else if (n == "w_norm_q") {  // the attention scale folded in
                vec("attn_q_norm.weight", false, 1.0f / std::sqrt((float) d.shape.back()));
            } else if (n == "w_norm_k") {
                vec("attn_k_norm.weight", false);
            } else if (n == "cos" || n == "sin") {  // [16384][ROT / 2] f32
                const int64_t P = d.shape[1], R = d.shape[2];
                GGML_ASSERT(R == ROT / 2 && d.dtype == 3);
                if (b > 0) {  // the same table in every block: block 0's, copied
                    memcpy(dst, c->vir, bb);
                } else {  // (a 262144-position table is 8 M cos or sin: one row per pool item, not one thread for all)
                    const bool co = n == "cos";
                    GGML_ASSERT((size_t) (P * R) * sizeof(float) == bb);
                    axera_host_pool().run(P, [&](int64_t q) {
                        for (int64_t i = 0; i < R; ++i) {
                            const double th = (double) q * rp.freq_scale * rp.inv_freq[i];
                            ((float *) dst)[q * R + i] = (float) (co ? std::cos(th) : std::sin(th));
                        }
                    });
                }
            } else if (n.rfind("w_scale2_", 0) == 0) {
                fill(1.0f);
            } else if (n.rfind("w_zeropoint_", 0) == 0) {
                fill(0.0f);
            } else if (W.count(p) && (n == "w_" + p || n == "w_scale_" + p)) {
                const mx_weight w(T(il, W.at(p)), fp8);
                rows(w, 0, w.N, n != "w_" + p);
            } else {
                GGML_ABORT("axera %s: prefill: unexpected attention input %s\n", s.who, d.name.c_str());
            }
            continue;
        }
        // gated delta net: q / k / v rows of attn_qkv (q, k: key heads; v: value heads); z, a, b, out per value head
        if (n == "input_norm_w") {
            vec("attn_norm.weight", false);
        } else if (n == "o_norm_w") {
            vec("ssm_norm.weight", false);
        } else if (n == "a_log") {
            std::vector<float> a = f32_of(T(il, "ssm_a")), u(VH);
            for (int h = 0; h < VH; ++h) {
                u[h] = logf(-a[tiled(h)]);  // GGUF ssm_a = -exp(A_log)
            }
            put_f32(u);
        } else if (n == "dt_bias") {
            vec("ssm_dt.bias", true);
        } else if (n == "w_q_conv" || n == "w_k_conv" || n == "w_v_conv") {
            // [C][1][taps] bf16 in the checkpoint's tap order: channels q, k (C each) then v (the rest, value heads)
            const ggml_tensor * w  = T(il, "ssm_conv1d.weight");
            const std::vector<float> v = f32_of(w);
            const int64_t tp = w->ne[0], C = d.shape[1], v0 = w->ne[1] - C;
            const int64_t c0 = n[2] == 'q' ? 0 : n[2] == 'k' ? C : v0;
            std::vector<float> u((size_t) C * tp);
            for (int64_t r = 0; r < C; ++r) {
                const int64_t hr  = C / VH;
                const int64_t src = n[2] == 'v' ? v0 + tiled((int) (r / hr)) * hr + r % hr : c0 + r;
                memcpy(&u[(size_t) r * tp], &v[(size_t) src * tp], tp * sizeof(float));
            }
            put_f32(u);
        } else if (n.rfind("w_", 0) == 0 && n.size() >= 3) {
            // w_<p>, w_<p>_scale, w_<p>_scale2 for p in q k v z a b o
            const char        p      = n[2];
            const std::string suffix = n.substr(3);
            if (suffix == "_scale2") {
                fill(1.0f);
                continue;
            }
            const bool scales = suffix == "_scale";
            GGML_ASSERT(suffix.empty() || scales);
            if (p == 'q' || p == 'k' || p == 'v') {
                const mx_weight     w(T(il, "attn_qkv.weight"), fp8);
                const int64_t nr = d.shape[1];  // rows q, k (nr each), then v (the rest)
                if (p == 'v') {
                    rows(w, w.N - nr, nr, scales, w.N - nr, nr / VH);
                } else {
                    rows(w, p == 'q' ? 0 : nr, nr, scales);
                }
            } else if (p == 'z') {
                const mx_weight w(T(il, "attn_gate.weight"), fp8);
                rows(w, 0, w.N, scales, 0, w.N / VH);
            } else if (p == 'a' || p == 'b') {  // small GGUF tensors: quantized to the bank's MX format like every projection
                const mx_weight w(T(il, p == 'a' ? "ssm_alpha.weight" : "ssm_beta.weight"), fp8);
                rows(w, 0, w.N, scales, 0, 1);
            } else if (p == 'o') {
                const mx_weight w(T(il, "ssm_out.weight"), fp8);
                cols(w, scales);
            } else {
                GGML_ABORT("axera %s: prefill: unexpected delta-net input %s\n", s.who, d.name.c_str());
            }
        } else {
            GGML_ABORT("axera %s: prefill: unexpected delta-net input %s\n", s.who, d.name.c_str());
        }
    }
    c->flush();
    return c;
}

namespace {

// Background CMM cache flusher so weight unpacking on CPU overlaps with AX_SYS_MflushCache ioctls.
struct async_bank_flusher {
    std::mutex                                          mu;
    std::condition_variable                             cv;
    std::deque<const ggml_backend_axera_buffer_context *> q;
    bool                                                stop = false;
    std::thread                                         th;

    async_bank_flusher() : th([this] { run(); }) {}
    ~async_bank_flusher() { finish(); }

    void enqueue(const axera_cmm & c) {
        if (!c) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push_back(c.get());
        }
        cv.notify_one();
    }

    void finish() {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (stop) {
                return;
            }
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) {
            th.join();
        }
    }

  private:
    void run() {
        for (;;) {
            const ggml_backend_axera_buffer_context * c = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (q.empty()) {
                    return;
                }
                c = q.front();
                q.pop_front();
            }
            c->flush();
        }
    }
};

struct parsed_bank_desc {
    const io_desc * d     = nullptr;
    int             phase = -1;
    bool            mlp   = false;
    std::string     n;
    int             nb    = 0;
    size_t          bb    = 0;
};

struct mx_pair_slot {
    const parsed_bank_desc * q = nullptr;
    const parsed_bank_desc * s = nullptr;
};

}  // namespace

void gdn_prefill_banks(const gdn_bank_shape & s, const std::map<std::string, ggml_tensor *> & t,
                       const std::vector<io_desc> & descs, const rope & rp,
                       std::map<std::string, axera_cmm> & out_banks) {
    const int  L = s.L, ROT = s.ROT, VH = s.VH;
    const bool fp8   = s.fp8;
    auto       tiled = [&](int g) { return s.tiled(g); };
    static const std::regex re("b([0-3])_(attn|mlp)_(.+)");

    auto alloc_bank = [](const io_desc & d) -> axera_cmm {
        axera_cmm c = axera_cmm_alloc_raw(d.bytes);
        if (c->size > d.bytes) {
            memset((char *) c->vir + d.bytes, 0, c->size - d.bytes);
        }
        return c;
    };

    // Opt-in 64 MiB 4 KiB-aligned /dev/nvme_cmm staging buffer for CPU-repacked MXFP4 weights.
    // Default OFF (CPU readback from CMM staging is slower than OS RAM pread/page_in on AX8860P).
    const bool want_nvme_staging = []() {
        const char * e = std::getenv("GGML_AXERA_NVME_CMM_STAGING");
        return e && std::atoi(e) != 0;
    }() && nvme_cmm::env_mode() != nvme_cmm::Mode::OFF;
    axera_cmm nvme_stage;
    if (want_nvme_staging && !fp8) {
        nvme_stage = axera_cmm_try_alloc_raw_aligned(((size_t) 64 << 20) + 8192u, nvme_cmm::kPageBytes);
        if (nvme_stage) {
            nvme_stage->invalidate();
            GGML_LOG_INFO("axera %s: opt-in GGML_AXERA_NVME_CMM_STAGING=1 enabled (64 MiB 4 KiB-aligned staging)\n", s.who);
        }
    }

    std::vector<parsed_bank_desc> parsed;
    parsed.reserve(descs.size());
    for (const auto & d : descs) {
        std::smatch mt;
        if (!std::regex_match(d.name, mt, re)) {
            GGML_ABORT("axera %s: prefill: unexpected input %s\n", s.who, d.name.c_str());
        }
        parsed_bank_desc p;
        p.d     = &d;
        p.phase = std::stoi(mt[1]);
        p.mlp   = mt[2] == "mlp";
        p.n     = mt[3];
        p.nb    = (int) d.shape[0];
        const bool cs = p.n == "cos" || p.n == "sin";
        GGML_ASSERT(d.shape.size() >= 2 && p.nb > 0 && (p.nb == L / 4 || cs) && d.bytes % p.nb == 0);
        p.bb = d.bytes / p.nb;
        parsed.push_back(std::move(p));
    }

    // Group MX projection banks by (phase, source GGUF tensor) so every large tensor is read & unpacked ONCE.
    // Key: (phase, group_tag) where group_tag identifies the source tensor.
    struct qkv_group {
        mx_pair_slot q, k, v;
    };
    struct conv_group {
        const parsed_bank_desc * q = nullptr;
        const parsed_bank_desc * k = nullptr;
        const parsed_bank_desc * v = nullptr;
    };
    std::map<std::pair<int, std::string>, mx_pair_slot> simple_mx;  // (phase, gguf_suffix)
    std::map<int, qkv_group>                            gdn_qkv;    // phase 0..2 -> attn_qkv.weight
    std::map<int, mx_pair_slot>                         gdn_out;    // phase 0..2 -> ssm_out.weight (cols perm)
    std::map<int, conv_group>                           gdn_conv;   // phase 0..2 -> ssm_conv1d.weight
    std::vector<const parsed_bank_desc *>               cos_sin;
    std::vector<const parsed_bank_desc *>               other;

    for (const auto & p : parsed) {
        if (p.mlp) {
            static const std::map<std::string, const char *> W = {
                { "1", "ffn_gate.weight" }, { "2", "ffn_up.weight" }, { "3", "ffn_down.weight" }
            };
            if (p.n.size() == 2 && p.n[0] == 'w' && W.count(p.n.substr(1))) {
                simple_mx[{ p.phase, W.at(p.n.substr(1)) }].q = &p;
                continue;
            }
            if (p.n.rfind("w_scale", 0) == 0 && W.count(p.n.substr(7))) {
                simple_mx[{ p.phase, W.at(p.n.substr(7)) }].s = &p;
                continue;
            }
            other.push_back(&p);
            continue;
        }
        if (p.phase == 3) {
            static const std::map<std::string, const char *> W = {
                { "q", "attn_q.weight" }, { "k", "attn_k.weight" },
                { "v", "attn_v.weight" }, { "o", "attn_output.weight" }
            };
            if (p.n == "cos" || p.n == "sin") {
                cos_sin.push_back(&p);
                continue;
            }
            const std::string tail = p.n.substr(p.n.rfind('_') + 1);
            if (W.count(tail) && (p.n == "w_" + tail || p.n == "w_scale_" + tail)) {
                auto & slot = simple_mx[{ p.phase, W.at(tail) }];
                if (p.n == "w_" + tail) {
                    slot.q = &p;
                } else {
                    slot.s = &p;
                }
                continue;
            }
            other.push_back(&p);
            continue;
        }
        // phase 0..2: GDN
        if (p.n == "w_q_conv") { gdn_conv[p.phase].q = &p; continue; }
        if (p.n == "w_k_conv") { gdn_conv[p.phase].k = &p; continue; }
        if (p.n == "w_v_conv") { gdn_conv[p.phase].v = &p; continue; }
        if (p.n.rfind("w_", 0) == 0 && p.n.size() >= 3) {
            const char        ch     = p.n[2];
            const std::string suffix = p.n.substr(3);
            if (suffix.empty() || suffix == "_scale") {
                const bool is_s = suffix == "_scale";
                if (ch == 'q') {
                    (is_s ? gdn_qkv[p.phase].q.s : gdn_qkv[p.phase].q.q) = &p;
                    continue;
                }
                if (ch == 'k') {
                    (is_s ? gdn_qkv[p.phase].k.s : gdn_qkv[p.phase].k.q) = &p;
                    continue;
                }
                if (ch == 'v') {
                    (is_s ? gdn_qkv[p.phase].v.s : gdn_qkv[p.phase].v.q) = &p;
                    continue;
                }
                if (ch == 'z') {
                    auto & slot = simple_mx[{ p.phase, "attn_gate.weight" }];
                    (is_s ? slot.s : slot.q) = &p;
                    continue;
                }
                if (ch == 'a') {
                    auto & slot = simple_mx[{ p.phase, "ssm_alpha.weight" }];
                    (is_s ? slot.s : slot.q) = &p;
                    continue;
                }
                if (ch == 'b') {
                    auto & slot = simple_mx[{ p.phase, "ssm_beta.weight" }];
                    (is_s ? slot.s : slot.q) = &p;
                    continue;
                }
                if (ch == 'o') {
                    (is_s ? gdn_out[p.phase].s : gdn_out[p.phase].q) = &p;
                    continue;
                }
            }
        }
        other.push_back(&p);
    }

    async_bank_flusher flusher;

    auto find_tensor = [&](int il, const std::string & g) -> ggml_tensor * {
        const std::string nm = "blk." + std::to_string(il) + "." + g;
        auto              it = t.find(nm);
        if (it == t.end()) {
            GGML_ABORT("axera %s: %s not in the graph\n", s.who, nm.c_str());
        }
        return it->second;
    };

    // Load one MXFP4 tensor via opt-in nvme_cmm staging (if enabled) or OS page_in; returns pointer to raw bytes.
    auto acquire_raw_mxfp4 = [&](ggml_tensor * wt, std::vector<const ggml_tensor *> & read) -> const uint8_t * {
        if (!fp8 && wt->type == GGML_TYPE_MXFP4 && nvme_stage) {
            std::string path;
            uint64_t    file_off = 0;
            size_t      nbytes   = 0;
            if (axera_tensor_file_loc(wt, path, file_off, nbytes)) {
                const size_t align_shift = (size_t) (file_off & size_t(4095));
                if (nbytes >= nvme_cmm::kPageBytes && align_shift + nbytes <= nvme_stage->size) {
                    void * dst_ptr = (char *) nvme_stage->vir + align_shift;
                    if (axera_nvme_cmm_load_file_range(path, file_off, nvme_stage.get(), dst_ptr, nbytes)) {
                        return (const uint8_t *) dst_ptr;
                    }
                }
            }
        }
        axera_page_in(wt);
        read.push_back(wt);
        return (!fp8 && wt->type == GGML_TYPE_MXFP4) ? (const uint8_t *) wt->data : nullptr;
    };

    auto unpack_rows_pair = [&](const ggml_tensor * wt, const uint8_t * raw_mxfp4, const mx_weight * mw,
                                int64_t r0, int64_t nr, uint8_t * dst_q, size_t bb_q,
                                uint8_t * dst_s, size_t bb_s, int64_t vrow = -1, int64_t hr = 0) {
        const int64_t K    = wt->ne[0];
        const size_t  rb_q = fp8 ? (size_t) K : (size_t) (K / 2);
        const size_t  rb_s = (size_t) (K / 32);
        if (dst_q) { GGML_ASSERT((size_t) nr * rb_q == bb_q); }
        if (dst_s) { GGML_ASSERT((size_t) nr * rb_s == bb_s); }
        const size_t nb1 = wt->nb[1];
        axera_host_pool().run(nr, [&](int64_t r) {
            int64_t src_r = r0 + r;
            if (vrow >= 0 && src_r >= vrow) {
                const int64_t j = src_r - vrow;
                src_r           = vrow + tiled((int) (j / hr)) * hr + j % hr;
            }
            if (raw_mxfp4) {
                const uint8_t * sp = raw_mxfp4 + (size_t) src_r * nb1;
                if (dst_q && dst_s) {
                    axera_mxfp4_rows(sp, 1, K, dst_q + (size_t) r * rb_q, dst_s + (size_t) r * rb_s);
                } else if (dst_q) {
                    thread_local std::vector<uint8_t> tmp_s;
                    tmp_s.resize(rb_s);
                    axera_mxfp4_rows(sp, 1, K, dst_q + (size_t) r * rb_q, tmp_s.data());
                } else if (dst_s) {
                    thread_local std::vector<uint8_t> tmp_q;
                    tmp_q.resize(rb_q);
                    axera_mxfp4_rows(sp, 1, K, tmp_q.data(), dst_s + (size_t) r * rb_s);
                }
            } else {
                GGML_ASSERT(mw != nullptr);
                if (dst_q) { mw->row(src_r, false, dst_q + (size_t) r * rb_q); }
                if (dst_s) { mw->row(src_r, true,  dst_s + (size_t) r * rb_s); }
            }
        });
    };

    // 1. Simple (codes, scales) pairs (MLP ffn_gate/up/down, Attn q/k/v/o, GDN z/a/b)
    for (const auto & [key, slot] : simple_mx) {
        const int           phase = key.first;
        const std::string & gname = key.second;
        const parsed_bank_desc * ref = slot.q ? slot.q : slot.s;
        if (!ref) {
            continue;
        }
        const int nb = ref->nb;
        if (slot.q) { out_banks[slot.q->d->name] = alloc_bank(*slot.q->d); }
        if (slot.s) { out_banks[slot.s->d->name] = alloc_bank(*slot.s->d); }
        axera_cmm * cq = slot.q ? &out_banks[slot.q->d->name] : nullptr;
        axera_cmm * cs = slot.s ? &out_banks[slot.s->d->name] : nullptr;

        const bool is_z  = (gname == "attn_gate.weight");
        const bool is_ab = (gname == "ssm_alpha.weight" || gname == "ssm_beta.weight");
        std::vector<const ggml_tensor *> read;
        for (int b = 0; b < nb; ++b) {
            axera_mapped_drop_guard drop(read, true);
            ggml_tensor *           wt        = find_tensor(4 * b + phase, gname);
            const uint8_t *         raw_mxfp4 = acquire_raw_mxfp4(wt, read);
            std::unique_ptr<mx_weight> mw;
            if (!raw_mxfp4) {
                mw = std::make_unique<mx_weight>(wt, fp8);
            }
            const int64_t N    = wt->ne[1];
            const int64_t vrow = (is_z || is_ab) ? 0 : -1;
            const int64_t hr   = is_z ? (N / VH) : (is_ab ? 1 : 0);
            uint8_t *     dq   = cq ? (uint8_t *) (*cq)->vir + (size_t) b * slot.q->bb : nullptr;
            uint8_t *     ds   = cs ? (uint8_t *) (*cs)->vir + (size_t) b * slot.s->bb : nullptr;
            unpack_rows_pair(wt, raw_mxfp4, mw.get(), 0, N, dq, slot.q ? slot.q->bb : 0,
                             ds, slot.s ? slot.s->bb : 0, vrow, hr);
        }
        if (cq) { flusher.enqueue(*cq); }
        if (cs) { flusher.enqueue(*cs); }
    }

    // 2. GDN attn_qkv.weight -> all 6 banks (w_q, w_q_scale, w_k, w_k_scale, w_v, w_v_scale) in ONE read per layer
    for (const auto & [phase, grp] : gdn_qkv) {
        const parsed_bank_desc * any = grp.q.q ? grp.q.q : grp.q.s ? grp.q.s :
                                       grp.k.q ? grp.k.q : grp.k.s ? grp.k.s :
                                       grp.v.q ? grp.v.q : grp.v.s;
        if (!any) {
            continue;
        }
        const int nb = any->nb;
        const parsed_bank_desc * all_d[6] = { grp.q.q, grp.q.s, grp.k.q, grp.k.s, grp.v.q, grp.v.s };
        axera_cmm *              all_c[6] = {};
        for (int i = 0; i < 6; ++i) {
            if (all_d[i]) {
                out_banks[all_d[i]->d->name] = alloc_bank(*all_d[i]->d);
                all_c[i] = &out_banks[all_d[i]->d->name];
            }
        }
        std::vector<const ggml_tensor *> read;
        for (int b = 0; b < nb; ++b) {
            axera_mapped_drop_guard drop(read, true);
            ggml_tensor *           wt        = find_tensor(4 * b + phase, "attn_qkv.weight");
            const uint8_t *         raw_mxfp4 = acquire_raw_mxfp4(wt, read);
            std::unique_ptr<mx_weight> mw;
            if (!raw_mxfp4) {
                mw = std::make_unique<mx_weight>(wt, fp8);
            }
            const int64_t N = wt->ne[1];
            if (grp.q.q || grp.q.s) {
                const int64_t nr = (grp.q.q ? grp.q.q : grp.q.s)->d->shape[1];
                unpack_rows_pair(wt, raw_mxfp4, mw.get(), 0, nr,
                                 all_c[0] ? (uint8_t *) (*all_c[0])->vir + (size_t) b * grp.q.q->bb : nullptr,
                                 grp.q.q ? grp.q.q->bb : 0,
                                 all_c[1] ? (uint8_t *) (*all_c[1])->vir + (size_t) b * grp.q.s->bb : nullptr,
                                 grp.q.s ? grp.q.s->bb : 0);
            }
            if (grp.k.q || grp.k.s) {
                const int64_t nr = (grp.k.q ? grp.k.q : grp.k.s)->d->shape[1];
                unpack_rows_pair(wt, raw_mxfp4, mw.get(), nr, nr,
                                 all_c[2] ? (uint8_t *) (*all_c[2])->vir + (size_t) b * grp.k.q->bb : nullptr,
                                 grp.k.q ? grp.k.q->bb : 0,
                                 all_c[3] ? (uint8_t *) (*all_c[3])->vir + (size_t) b * grp.k.s->bb : nullptr,
                                 grp.k.s ? grp.k.s->bb : 0);
            }
            if (grp.v.q || grp.v.s) {
                const int64_t nr = (grp.v.q ? grp.v.q : grp.v.s)->d->shape[1];
                unpack_rows_pair(wt, raw_mxfp4, mw.get(), N - nr, nr,
                                 all_c[4] ? (uint8_t *) (*all_c[4])->vir + (size_t) b * grp.v.q->bb : nullptr,
                                 grp.v.q ? grp.v.q->bb : 0,
                                 all_c[5] ? (uint8_t *) (*all_c[5])->vir + (size_t) b * grp.v.s->bb : nullptr,
                                 grp.v.s ? grp.v.s->bb : 0, N - nr, nr / VH);
            }
        }
        for (int i = 0; i < 6; ++i) {
            if (all_c[i]) {
                flusher.enqueue(*all_c[i]);
            }
        }
    }

    // 3. GDN ssm_out.weight -> w_o + w_o_scale (column head permutation) in ONE read per layer
    for (const auto & [phase, slot] : gdn_out) {
        const parsed_bank_desc * ref = slot.q ? slot.q : slot.s;
        if (!ref) {
            continue;
        }
        const int nb = ref->nb;
        if (slot.q) { out_banks[slot.q->d->name] = alloc_bank(*slot.q->d); }
        if (slot.s) { out_banks[slot.s->d->name] = alloc_bank(*slot.s->d); }
        axera_cmm * cq = slot.q ? &out_banks[slot.q->d->name] : nullptr;
        axera_cmm * cs = slot.s ? &out_banks[slot.s->d->name] : nullptr;
        std::vector<const ggml_tensor *> read;
        for (int b = 0; b < nb; ++b) {
            axera_mapped_drop_guard drop(read, true);
            ggml_tensor *           wt        = find_tensor(4 * b + phase, "ssm_out.weight");
            const uint8_t *         raw_mxfp4 = acquire_raw_mxfp4(wt, read);
            std::unique_ptr<mx_weight> mw;
            if (!raw_mxfp4) {
                mw = std::make_unique<mx_weight>(wt, fp8);
            }
            const int64_t N    = wt->ne[1];
            const int64_t K    = wt->ne[0];
            const size_t  rb_q = fp8 ? (size_t) K : (size_t) (K / 2);
            const size_t  rb_s = (size_t) (K / 32);
            const size_t  cb_q = rb_q / (size_t) VH;
            const size_t  cb_s = rb_s / (size_t) VH;
            const size_t  nb1  = wt->nb[1];
            uint8_t *     dq   = cq ? (uint8_t *) (*cq)->vir + (size_t) b * slot.q->bb : nullptr;
            uint8_t *     ds   = cs ? (uint8_t *) (*cs)->vir + (size_t) b * slot.s->bb : nullptr;
            if (dq) { GGML_ASSERT((size_t) N * rb_q == slot.q->bb); }
            if (ds) { GGML_ASSERT((size_t) N * rb_s == slot.s->bb); }
            axera_host_pool().run(N, [&](int64_t r) {
                thread_local std::vector<uint8_t> sq, ss;
                sq.resize(rb_q);
                ss.resize(rb_s);
                if (raw_mxfp4) {
                    axera_mxfp4_rows(raw_mxfp4 + (size_t) r * nb1, 1, K, sq.data(), ss.data());
                } else {
                    if (dq) { mw->row(r, false, sq.data()); }
                    if (ds) { mw->row(r, true,  ss.data()); }
                }
                for (int g = 0; g < VH; ++g) {
                    const int tg = tiled(g);
                    if (dq) { memcpy(dq + (size_t) r * rb_q + (size_t) g * cb_q, sq.data() + (size_t) tg * cb_q, cb_q); }
                    if (ds) { memcpy(ds + (size_t) r * rb_s + (size_t) g * cb_s, ss.data() + (size_t) tg * cb_s, cb_s); }
                }
            });
        }
        if (cq) { flusher.enqueue(*cq); }
        if (cs) { flusher.enqueue(*cs); }
    }

    // 4. GDN ssm_conv1d.weight -> w_q_conv, w_k_conv, w_v_conv in ONE read per layer
    for (const auto & [phase, grp] : gdn_conv) {
        const parsed_bank_desc * any = grp.q ? grp.q : grp.k ? grp.k : grp.v;
        if (!any) {
            continue;
        }
        const int nb = any->nb;
        const parsed_bank_desc * ps[3] = { grp.q, grp.k, grp.v };
        axera_cmm *              cs[3] = {};
        for (int i = 0; i < 3; ++i) {
            if (ps[i]) {
                out_banks[ps[i]->d->name] = alloc_bank(*ps[i]->d);
                cs[i] = &out_banks[ps[i]->d->name];
            }
        }
        std::vector<const ggml_tensor *> read;
        for (int b = 0; b < nb; ++b) {
            axera_mapped_drop_guard drop(read, true);
            ggml_tensor *           w = find_tensor(4 * b + phase, "ssm_conv1d.weight");
            axera_page_in(w);
            read.push_back(w);
            const std::vector<float> v  = f32_of(w);
            const int64_t            tp = w->ne[0];
            for (int kind = 0; kind < 3; ++kind) {
                if (!ps[kind]) {
                    continue;
                }
                const io_desc & d  = *ps[kind]->d;
                const int64_t   C  = d.shape[1];
                const int64_t   v0 = w->ne[1] - C;
                const int64_t   c0 = kind == 0 ? 0 : kind == 1 ? C : v0;
                uint8_t *       dst = (uint8_t *) (*cs[kind])->vir + (size_t) b * ps[kind]->bb;
                const int64_t   hr  = C / VH;
                for (int64_t r = 0; r < C; ++r) {
                    const int64_t src = kind == 2 ? v0 + tiled((int) (r / hr)) * hr + r % hr : c0 + r;
                    for (int64_t k = 0; k < tp; ++k) {
                        const float val = v[(size_t) src * tp + k];
                        if (d.dtype == 3) {
                            ((float *) dst)[(size_t) r * tp + k] = val;
                        } else {
                            ((ggml_bf16_t *) dst)[(size_t) r * tp + k] = ggml_fp32_to_bf16(val);
                        }
                    }
                }
            }
        }
        for (int i = 0; i < 3; ++i) {
            if (cs[i]) {
                flusher.enqueue(*cs[i]);
            }
        }
    }

    // 5. RoPE cos/sin tables (512 MiB each on 27B): compute block 0 in parallel, copy blocks 1..nb-1 in parallel, async flush
    for (const parsed_bank_desc * p : cos_sin) {
        const io_desc & d  = *p->d;
        const int64_t   P  = d.shape[1], R = d.shape[2];
        const bool      co = p->n == "cos";
        GGML_ASSERT(R == ROT / 2 && d.dtype == 3 && (size_t) (P * R) * sizeof(float) == p->bb);
        out_banks[d.name] = alloc_bank(d);
        axera_cmm & c     = out_banks[d.name];
        float *     dst0  = (float *) c->vir;
        axera_host_pool().run(P, [&](int64_t q) {
            for (int64_t i = 0; i < R; ++i) {
                const double th = (double) q * rp.freq_scale * rp.inv_freq[i];
                dst0[q * R + i] = (float) (co ? std::cos(th) : std::sin(th));
            }
        });
        if (p->nb > 1) {
            axera_host_pool().run(p->nb - 1, [&](int64_t bi) {
                memcpy((char *) c->vir + (size_t) (bi + 1) * p->bb, c->vir, p->bb);
            });
        }
        flusher.enqueue(c);
    }

    // 6. All remaining small banks (norms, a_log, dt_bias, global scales/zero-points, input_permutation)
    for (const parsed_bank_desc * p : other) {
        out_banks[p->d->name] = gdn_prefill_bank(s, t, *p->d, rp);
    }

    flusher.finish();
}

}  // namespace axera

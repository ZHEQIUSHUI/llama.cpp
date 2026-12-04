// x86 host-time accounting for the layer-first Qwen4 prefill.
//
// This replays the host side of the real manifest call schedule with a stub
// kernel: it performs the same memcpy/memset/bf16->f32 work the adapter does,
// counts every cache flush/invalidate, and compares three states:
//   before  : per-mixer fill_dynamic + per-row publish + full-page logits invalidate
//   after   : page-static fill_dynamic + row-selective publish_many
// It does not model NPU time or AX_SYS cache-op cost (x86 has no CMM); those
// are printed as bytes and calls so a board bandwidth can be applied.
//
// Build: g++ -O3 -std=c++17 -I vendor tools/q4a35_hostbench.cpp -o /tmp/q4a35_hostbench
// Run:   /tmp/q4a35_hostbench <manifest.json> [pages]

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

using json = nlohmann::json;
using clk  = std::chrono::steady_clock;

static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

static const std::set<std::string> FILL = {
    "x", "ple_embd", "positions", "prefix", "kv_length", "query_count", "cache_location",
    "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base", "valid_tokens",
};
static const std::set<std::string> DYNAMIC = [] {
    std::set<std::string> s = FILL;
    s.insert("pages"); s.insert("layer_index"); s.insert("gdn_index");
    s.insert("qsa_index"); s.insert("state_active");
    return s;
}();
static const char * ZERO_NAMES[] = { "mixed_attn", "injection_attn", "mixed_ffn", "injection_ffn" };

struct dims {
    int hidden = 0, branches = 0, vocab = 0, rotary = 0, compress = 4;
    int n_layers = 0, row_elems = 0, heads = 0;
    std::vector<std::string> layer_types;
    std::vector<int> ple_layers;
};

struct phase {
    double cpu_ms = 0;
    size_t bytes = 0;
    long   calls = 0;      // flush/invalidate calls
    void add(double ms, size_t b, long c = 0) { cpu_ms += ms; bytes += b; calls += c; }
};

struct run_stats {
    phase fill, zero, seed, gather, publish, invalidate;
    double publish_copy_ms = 0;
    long   calls = 0;      // kernel calls
};

static size_t input_bytes(const json & m, const std::string & role, const std::string & name) {
    const json & k = m.at("kernels").at(role);
    for (const auto & d : k.at("in")) {
        if (d.at("name").get<std::string>() == name) return d.at("bytes").get<size_t>();
    }
    return 0;
}

static size_t fill_bytes_for(const json & m, const std::string & role) {
    size_t n = 0;
    for (const auto & d : m.at("kernels").at(role).at("in")) {
        const std::string name = d.at("name").get<std::string>();
        if (FILL.count(name)) n += d.at("bytes").get<size_t>();
    }
    return n;
}

static size_t zero_bytes_for(const json & m, const std::string & role) {
    size_t n = 0;
    for (const char * name : ZERO_NAMES) n += input_bytes(m, role, name);
    return n;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <manifest.json> [pages]\n", argv[0]); return 2; }
    std::ifstream f(argv[1]);
    if (!f.good()) { std::fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    json m; f >> m;
    if (!m.contains("model_config")) { std::fprintf(stderr, "manifest has no model_config\n"); return 2; }
    const json & mc = m.at("model_config");
    const json & pc = m.at("prefill_layers");
    dims d;
    d.hidden = mc.at("hidden"); d.branches = mc.at("branches"); d.vocab = mc.at("vocab");
    d.rotary = mc.at("rotary"); d.compress = mc.at("index_compress_ratio");
    d.n_layers = mc.at("n_layers"); d.row_elems = mc.at("ngram_row_elems");
    d.layer_types = mc.at("layer_types").get<std::vector<std::string>>();
    d.ple_layers = mc.at("ple_layers").get<std::vector<int>>();
    d.heads = (int) (m.value("ngram_size", 3) - 1) * 8;  // overwritten below if qwen4exp.json absent
    if (mc.contains("ngram_size")) d.heads = (mc.at("ngram_size").get<int>() - 1) * mc.value("heads_per_ngram", 8);
    else d.heads = 16;

    const int pages = argc > 2 ? std::atoi(argv[2]) : 8;
    const size_t rows = pc.at("page_rows").get<size_t>();
    const size_t T = (size_t) pages * rows;
    const size_t row_b = (size_t) d.vocab * sizeof(float);
    const std::vector<json> & calls = pc.at("calls").get<std::vector<json>>();

    size_t page_ffn = 0;
    for (const auto & c : calls) {
        if (c.at("kernel") == "layer_gdn") { page_ffn = input_bytes(m, "layer_gdn", "mixed_attn"); break; }
    }
    if (!page_ffn) { page_ffn = rows * d.hidden * 2; }

    // Counts per page and per group.
    int gdn = 0, qsa = 0, ple = 0, moe = 0;
    for (const auto & c : calls) {
        const std::string k = c.at("kernel");
        if (k == "layer_gdn") { ++gdn; ++moe; }
        else if (k == "layer_qsa") { ++qsa; ++moe; }
        else if (k == "ple") { ++ple; }
    }

    // Allocate the buffers the host functions touch (well under 1 GiB).
    std::vector<uint8_t> dyn(64u << 20);           // per-page dynamic fill scratch
    std::vector<uint8_t> zero_buf(64u << 20);      // aux-zero scratch
    std::vector<uint8_t> token_src(T * d.branches * d.hidden * 2);
    std::vector<uint8_t> ngram_src(T * d.heads * d.row_elems * 2);
    std::vector<uint8_t> seed_src(T * d.branches * d.hidden * 2);
    std::vector<uint8_t> seed_dst(T * d.branches * d.hidden * 4);
    std::vector<uint8_t> pub_src((size_t) rows * row_b);
    std::vector<uint8_t> pub_dst((size_t) rows * row_b);
    std::memset(pub_src.data(), 1, pub_src.size());
    std::memset(pub_dst.data(), 2, pub_dst.size());

    auto fill_union_bytes = [&]() {
        std::map<std::string, size_t> u;
        for (const auto & c : calls) {
            const std::string k = c.at("kernel");
            if (k != "layer_gdn" && k != "layer_qsa" && k != "ple") continue;
            for (const auto & io : m.at("kernels").at(k).at("in")) {
                const std::string n = io.at("name").get<std::string>();
                if (FILL.count(n)) u[n] = io.at("bytes").get<size_t>();
            }
        }
        size_t n = 0; for (auto & kv : u) n += kv.second;
        return n;
    };
    const size_t fill_page_before = [&] {
        size_t n = 0;
        for (const auto & c : calls) {
            const std::string k = c.at("kernel");
            if (k == "layer_gdn" || k == "layer_qsa" || k == "ple") n += fill_bytes_for(m, k);
        }
        return n;
    }();
    const size_t fill_page_after = fill_union_bytes();

    auto run = [&](bool after, int head_rows, run_stats & s) {
        // fill_dynamic
        {
            auto t0 = clk::now();
            for (int p = 0; p < pages; ++p) {
                if (!after) {
                    for (const auto & c : calls) {
                        const std::string k = c.at("kernel");
                        if (k == "layer_gdn" || k == "layer_qsa" || k == "ple") {
                            const size_t n = fill_bytes_for(m, k);
                            std::memcpy(dyn.data(), dyn.data(), n);
                            s.fill.add(0, n, 1);
                        }
                    }
                } else {
                    std::memcpy(dyn.data(), dyn.data(), fill_page_after);
                    s.fill.add(0, fill_page_after, 1);
                }
            }
            s.fill.cpu_ms = ms_since(t0);
        }
        // zero_aux: 4 regions before every mixer call
        {
            auto t0 = clk::now();
            for (int p = 0; p < pages; ++p) {
                for (const auto & c : calls) {
                    const std::string k = c.at("kernel");
                    if (k != "layer_gdn" && k != "layer_qsa") continue;
                    size_t n = zero_bytes_for(m, k);
                    if (n > zero_buf.size()) n = zero_buf.size();
                    std::memset(zero_buf.data(), 0, n);
                    s.zero.add(0, zero_bytes_for(m, k), 4);
                }
            }
            s.zero.cpu_ms = ms_since(t0);
        }
        // seed_residual: one group
        {
            auto t0 = clk::now();
            const size_t n = seed_src.size() / 2;
            const uint16_t * src = (const uint16_t *) seed_src.data();
            float * dst = (float *) seed_dst.data();
            for (size_t i = 0; i < n; ++i) dst[i] = (float) src[i];
            s.seed.cpu_ms = ms_since(t0);
            s.seed.add(0, seed_dst.size(), 1);
        }
        // gather token rows + ngram
        {
            auto t0 = clk::now();
            std::memcpy(dyn.data(), token_src.data(), token_src.size());
            std::memcpy(dyn.data(), ngram_src.data(), ngram_src.size());
            s.gather.cpu_ms = ms_since(t0);
            s.gather.add(0, token_src.size() + ngram_src.size(), 0);
        }
        // publish + invalidate
        {
            const int head_pages = (head_rows == 256) ? pages : 1;
            for (int p = 0; p < head_pages; ++p) {
                const size_t bytes = (size_t) head_rows * row_b;
                // old host_post invalidated the whole 256-row page
                if (!after && head_rows < 256) {
                    s.invalidate.add(0, (size_t) rows * row_b, 1);
                }
                s.invalidate.add(0, bytes, 1);
                auto t0 = clk::now();
                if (!after && head_rows == 256) {
                    for (size_t r = 0; r < rows; ++r)
                        std::memcpy(pub_dst.data() + r * row_b, pub_src.data() + r * row_b, row_b);
                } else {
                    std::memcpy(pub_dst.data(), pub_src.data(), bytes);
                }
                s.publish.cpu_ms += ms_since(t0);
                s.publish.add(0, bytes, after ? 1 : (long) head_rows);
            }
        }
        s.calls = pages * (gdn + qsa + ple) + moe + (head_rows == 256 ? pages : 1);
    };

    run_stats ppl_before, ppl_after, gen_before, gen_after;
    run(false, 256, ppl_before);
    run(true, 256, ppl_after);
    run(false, 1, gen_before);
    run(true, 1, gen_after);

    auto total_b = [](const run_stats & s) {
        return s.fill.bytes + s.zero.bytes + s.seed.bytes + s.gather.bytes + s.publish.bytes + s.invalidate.bytes;
    };
    auto print = [&](const char * tag, const run_stats & s) {
        std::printf("%s traffic: fill %7.1f  zero %7.1f  seed %6.1f  gather %6.1f  publish %8.1f  inval %8.1f MiB  total %7.3f GiB\n",
                    tag, s.fill.bytes / 1048576.0, s.zero.bytes / 1048576.0, s.seed.bytes / 1048576.0,
                    s.gather.bytes / 1048576.0, s.publish.bytes / 1048576.0, s.invalidate.bytes / 1048576.0,
                    total_b(s) / 1073741824.0);
        std::printf("%s calls  : fill %4ld  zero %4ld  publish %5ld  inval %3ld  kernel %4ld\n",
                    tag, s.fill.calls, s.zero.calls, s.publish.calls, s.invalidate.calls, s.calls);
        std::printf("%s cpu ms : fill %6.2f  zero %7.2f  seed %6.2f  gather %6.2f  publish %7.2f\n",
                    tag, s.fill.cpu_ms, s.zero.cpu_ms, s.seed.cpu_ms, s.gather.cpu_ms, s.publish.cpu_ms);
    };

    std::printf("geometry: hidden=%d branches=%d vocab=%d pages=%d T=%zu layers=%d (%d GDN + %d QSA) ple=%zu moe/group=%d\n",
                d.hidden, d.branches, d.vocab, pages, T, d.n_layers, gdn, qsa, d.ple_layers.size(), moe);
    std::printf("per-page fill bytes: before %.3f MiB (%d calls) -> after %.3f MiB (1 page fill)\n",
                fill_page_before / 1048576.0, gdn + qsa + ple, fill_page_after / 1048576.0);
    std::printf("per-page zero bytes: %.1f MiB (%d mixer calls x 4 flushes)\n",
                (double) (gdn + qsa) * zero_bytes_for(m, "layer_gdn") / 1048576.0, gdn + qsa);
    std::printf("\n== perplexity prefill: 256 logits rows/page ==\n");
    print("before", ppl_before);
    print("after ", ppl_after);
    std::printf("\n== completion prefill: only the last row of the last page ==\n");
    print("before", gen_before);
    print("after ", gen_after);

    for (double gbps : {4.0, 6.0, 8.0}) {
        const double b = total_b(ppl_before) / (gbps * 1e9) * 1e3;
        const double a = total_b(ppl_after) / (gbps * 1e9) * 1e3;
        const double gb = total_b(gen_before) / (gbps * 1e9) * 1e3;
        const double ga = total_b(gen_after) / (gbps * 1e9) * 1e3;
        std::printf("model %4.1f GB/s: ppl before %7.1f -> after %7.1f ms   completion %7.1f -> %7.1f ms\n",
                    gbps, b, a, gb, ga);
    }
    std::printf("board bind+post measured 0.04+0.15 ms/call: %ld calls -> %.1f ms (unchanged)\n",
                ppl_before.calls, ppl_before.calls * 0.19);
    return 0;
}

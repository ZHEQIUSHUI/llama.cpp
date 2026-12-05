// x86 host test: the BF16 community GGUF's token_embd.weight, quantized with
// the release loader's ggml_quantize_chunk() call, must be byte-identical to
// the published fp8 GGUF's Q8_0 token_embd.weight.  The same code also checks
// that per_layer_token_embd.weight is already Q8_0 in both GGUFs.
//
// Build (x86, from a llama.cpp build tree with the ggml libraries):
//   g++ -O3 -std=c++17 -I<llama>/ggml/include test-bf16-q8.cpp \
//       -L<build>/bin -Wl,-rpath,<build>/bin -lggml -lggml-base -lggml-cpu -lpthread
// Run:
//   ./a.out bf16.gguf fp8.gguf [--compare-ple]
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

struct mapped_file {
    int      fd = -1;
    uint8_t *p  = nullptr;
    size_t   n  = 0;

    ~mapped_file() {
        if (p && p != MAP_FAILED) {
            munmap(p, n);
        }
        if (fd >= 0) {
            close(fd);
        }
    }

    void open_read(const char *path) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            perror(path);
            exit(2);
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            perror(path);
            exit(2);
        }
        n = (size_t) st.st_size;
        p = (uint8_t *) mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            perror("mmap");
            exit(2);
        }
    }
};

struct tensor_view {
    const uint8_t *data = nullptr;
    int64_t        rows = 0;
    int64_t        cols = 0;
    int64_t        row_bytes = 0;
    enum ggml_type type = GGML_TYPE_COUNT;
};

static tensor_view find_tensor(const char *path, mapped_file &file, const char *name) {
    gguf_init_params params = {};
    params.no_alloc = true;
    params.ctx      = nullptr;
    gguf_context *ctx = gguf_init_from_file(path, params);
    if (!ctx) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    const int64_t id = gguf_find_tensor(ctx, name);
    if (id < 0) {
        fprintf(stderr, "%s has no %s\n", path, name);
        exit(2);
    }
    const int64_t *ne = gguf_get_tensor_ne(ctx, id);
    const size_t   off = gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, id);
    const size_t   bytes = gguf_get_tensor_size(ctx, id);
    tensor_view v;
    v.rows = ne[1];
    v.cols = ne[0];
    v.type = gguf_get_tensor_type(ctx, id);
    v.row_bytes = (int64_t) (bytes / (size_t) v.rows);
    v.data = file.p + off;
    gguf_free(ctx);
    return v;
}

static uint64_t fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s bf16.gguf fp8.gguf [--compare-ple] [chunk_rows] [threads]\n", argv[0]);
        return 2;
    }
    bool compare_ple = false;
    int  argi = 3;
    if (argc > argi && strcmp(argv[argi], "--compare-ple") == 0) {
        compare_ple = true;
        ++argi;
    }
    const int64_t chunk   = argc > argi ? atoll(argv[argi++]) : 256;
    const int     threads = argc > argi ? atoi(argv[argi++]) : 15;

    mapped_file a, b;
    a.open_read(argv[1]);
    b.open_read(argv[2]);
    const tensor_view src = find_tensor(argv[1], a, "token_embd.weight");
    const tensor_view ref = find_tensor(argv[2], b, "token_embd.weight");
    if (src.type != GGML_TYPE_BF16 || ref.type != GGML_TYPE_Q8_0 || src.cols != ref.cols || src.rows != ref.rows) {
        fprintf(stderr, "unexpected token_embd: src %s [%lld,%lld], ref %s [%lld,%lld]\n",
                ggml_type_name(src.type), (long long) src.cols, (long long) src.rows,
                ggml_type_name(ref.type), (long long) ref.cols, (long long) ref.rows);
        return 2;
    }
    const int64_t q8_row = (int64_t) ggml_row_size(GGML_TYPE_Q8_0, src.cols);
    const int64_t q8_bytes = src.rows * q8_row;
    if (ref.row_bytes != q8_row) {
        fprintf(stderr, "fp8 token_embd row is %lld bytes, expected %lld\n",
                (long long) ref.row_bytes, (long long) q8_row);
        return 2;
    }

    std::vector<uint8_t> out((size_t) q8_bytes);
    const int64_t t0 = ggml_time_us();
    const int64_t chunks = (src.rows + chunk - 1) / chunk;
    std::atomic<int64_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            std::vector<float> f((size_t) chunk * (size_t) src.cols);
            for (;;) {
                const int64_t ci = next.fetch_add(1);
                if (ci >= chunks) {
                    break;
                }
                const int64_t r0 = ci * chunk;
                const int64_t nr = std::min<int64_t>(chunk, src.rows - r0);
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) (src.data + r0 * src.row_bytes),
                                      f.data(), nr * src.cols);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, f.data(), out.data() + r0 * q8_row,
                                    0, nr, src.cols, nullptr);
            }
        });
    }
    for (std::thread &t : pool) {
        t.join();
    }
    const double sec = (ggml_time_us() - t0) / 1e6;

    int64_t first = -1;
    size_t  bad   = 0;
    for (int64_t i = 0; i < q8_bytes; ++i) {
        if (out[(size_t) i] != ref.data[i]) {
            if (first < 0) {
                first = i;
            }
            ++bad;
        }
    }
    const uint64_t ha = fnv1a(out.data(), (size_t) q8_bytes);
    const uint64_t hb = fnv1a(ref.data, (size_t) q8_bytes);
    printf("token_embd: chunk_rows=%lld threads=%d %.3f s, %lld bytes, differing=%zu, "
           "fnv1a converted=%016llx published=%016llx %s\n",
           (long long) chunk, threads, sec, (long long) q8_bytes, bad,
           (unsigned long long) ha, (unsigned long long) hb, ha == hb && bad == 0 ? "MATCH" : "MISMATCH");
    if (first >= 0) {
        printf("first diff: row %lld col %lld converted %02x published %02x\n",
               (long long) (first / q8_row), (long long) (first % q8_row),
               out[(size_t) first], ref.data[first]);
    }

    bool ok = bad == 0;
    const tensor_view ple_a = find_tensor(argv[1], a, "per_layer_token_embd.weight");
    const tensor_view ple_b = find_tensor(argv[2], b, "per_layer_token_embd.weight");
    printf("per_layer_token_embd: bf16-gguf %s [%lld,%lld], fp8-gguf %s [%lld,%lld]\n",
           ggml_type_name(ple_a.type), (long long) ple_a.cols, (long long) ple_a.rows,
           ggml_type_name(ple_b.type), (long long) ple_b.cols, (long long) ple_b.rows);
    if (ple_a.type != GGML_TYPE_Q8_0 || ple_b.type != GGML_TYPE_Q8_0 ||
        ple_a.cols != ple_b.cols || ple_a.rows != ple_b.rows) {
        fprintf(stderr, "per_layer_token_embd is not the same Q8_0 tensor in both GGUFs\n");
        ok = false;
    } else if (compare_ple) {
        const int64_t bytes = ple_a.rows * ple_a.row_bytes;
        int64_t pfirst = -1;
        for (int64_t i = 0; i < bytes; ++i) {
            if (ple_a.data[i] != ple_b.data[i]) {
                pfirst = i;
                break;
            }
        }
        printf("per_layer_token_embd bytes: %lld, first diff %lld\n", (long long) bytes, (long long) pfirst);
        ok = ok && pfirst < 0;
    }
    return ok ? 0 : 1;
}

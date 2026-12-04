// x86-only validation of a real layered-prefill manifest and bank index.
//
// This performs the checks that otherwise happen only while starting the
// Axera adapter: parse the plan, resolve every kernel IO, compare weight bytes
// with the bank index, and bind every kernel in 1/2/4/5/8/16/17-page prefill
// batches without allocating NPU memory.  Buffer offsets and page-scoped
// dynamic input writes are checked against the exact extents the host
// allocates.  Kernel execution stops at the IO assembly boundary.

#include "qwen4exp_layers.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace axera::qwen4exp_layers;
using json = nlohmann::json;

namespace {

// Dimensions come from the manifest's model_config; the defaults keep the
// Flash-Next fixtures working when they predate that field.
int64_t HIDDEN = 2560;
int64_t BRANCHES = 4;
int64_t VOCAB = 248320;
int64_t ROTARY = 32;
int64_t COMPRESS = 4;

struct io {
    std::string          name;
    size_t               bytes = 0;
    int                  dtype = 0;
    std::vector<int64_t> shape;
};

struct kernel_io {
    std::string     role;
    std::vector<io> in;
    std::vector<io> out;

    const io * find_in(const std::string & name) const {
        for (const io & d : in) {
            if (d.name == name) return &d;
        }
        return nullptr;
    }
    const io * find_out(const std::string & name) const {
        for (const io & d : out) {
            if (d.name == name) return &d;
        }
        return nullptr;
    }
};

struct binding {
    std::string storage;
    size_t      offset = 0;
    size_t      bytes = 0;
    bool        dynamic = false;
};

[[noreturn]] void fail(const std::string & where, const std::string & what) {
    throw std::runtime_error(where + ": " + what);
}

size_t tensor_bytes(const json & j, const std::string & where) {
    if (!j.contains("bytes") ||
        (!j.at("bytes").is_number_unsigned() && !j.at("bytes").is_number_integer())) {
        fail(where, "bytes must be an integer");
    }
    const int64_t n = j.at("bytes").get<int64_t>();
    if (n < 0) fail(where, "bytes is negative");
    return (size_t) n;
}

io parse_io(const json & j, const std::string & where) {
    if (!j.is_object()) fail(where, "must be an object");
    io d;
    if (!j.contains("name") || !j.at("name").is_string()) fail(where, "name must be a string");
    d.name = j.at("name").get<std::string>();
    d.bytes = tensor_bytes(j, where + "." + d.name);
    if (j.contains("dtype")) d.dtype = j.at("dtype").get<int>();
    if (j.contains("shape")) d.shape = j.at("shape").get<std::vector<int64_t>>();
    return d;
}

std::map<std::string, kernel_io> parse_kernels(const json & root, const std::string & dir) {
    if (!root.contains("kernels") || !root.at("kernels").is_object()) {
        fail("manifest", "kernels must be an object");
    }
    std::map<std::string, kernel_io> out;
    for (auto it = root.at("kernels").begin(); it != root.at("kernels").end(); ++it) {
        const json & k = it.value();
        kernel_io d;
        d.role = it.key();
        if (!k.contains("in") || !k.at("in").is_array() ||
            !k.contains("out") || !k.at("out").is_array()) {
            fail("kernels." + d.role, "in/out must be arrays");
        }
        for (size_t i = 0; i < k.at("in").size(); ++i) {
            d.in.push_back(parse_io(k.at("in").at(i), d.role + ".in[" + std::to_string(i) + "]"));
        }
        for (size_t i = 0; i < k.at("out").size(); ++i) {
            d.out.push_back(parse_io(k.at("out").at(i), d.role + ".out[" + std::to_string(i) + "]"));
        }
        if (k.contains("file") && k.at("file").is_string()) {
            const std::string path = dir + "/" + k.at("file").get<std::string>();
            std::ifstream f(path, std::ios::binary);
            if (!f.good()) fail("kernels." + d.role, "missing axmodel " + path);
        }
        out.emplace(d.role, std::move(d));
    }
    return out;
}

void check_declared_bytes(const io & d, const std::string & where) {
    if (d.shape.empty()) return;
    int64_t elems = 1;
    for (int64_t v : d.shape) {
        if (v < 0) fail(where, "negative shape");
        if (v != 0 && elems > (int64_t) (SIZE_MAX / 16) / v) fail(where, "shape overflows");
        elems *= v;
    }
    int64_t div = 1, mul = 1;
    switch (d.dtype) {
        case 2:  mul = 1; break;   // u8
        case 3:  mul = 4; break;   // f32
        case 6:  mul = 4; break;   // i32
        case 9:  mul = 2; break;   // bf16
        case 11: mul = 1; break;   // fp8
        case 15: div = 2; break;   // packed fp4
        default: return;
    }
    if ((elems * mul) % div != 0) fail(where, "shape is not divisible by packed element size");
    const size_t packed = (size_t) (elems * mul / div);
    // The runtime axmodel models packed FP4 weights as INT32 words whose
    // leading dimensions already include the packing.  Manifest bytes are
    // authoritative and are checked against the axmodel by the Python dry-run;
    // accept either unpacked-shape half bytes or pre-packed byte count here.
    if (packed != d.bytes && (size_t) (elems * mul) != d.bytes) {
        fail(where, "declared " + std::to_string(d.bytes) + " bytes, shape implies " +
                    std::to_string(packed));
    }
}

struct bank_entry {
    size_t      off   = 0;
    size_t      bytes = 0;
    std::string file;
};

std::map<std::string, bank_entry> parse_bank_index(const std::string & path) {
    std::ifstream f(path);
    if (!f.good()) fail(path, "cannot read bank index");
    json j;
    f >> j;
    if (!j.contains("banks") || !j.at("banks").is_object()) fail(path, "banks must be an object");
    std::map<std::string, bank_entry> out;
    std::map<std::string, size_t> file_bytes;
    const std::string default_file = j.value("file", "qwen4exp-banks.bin");
    if (j.contains("bytes")) file_bytes[default_file] = (size_t) j.at("bytes").get<uint64_t>();
    if (j.contains("files")) {
        for (const auto & f : j.at("files")) {
            file_bytes[f.at("file").get<std::string>()] = (size_t) f.at("bytes").get<uint64_t>();
        }
    }
    struct range { size_t off, end; std::string file, name; };
    std::vector<range> ranges;
    for (auto it = j.at("banks").begin(); it != j.at("banks").end(); ++it) {
        const json & b = it.value();
        if (!b.contains("off") || !b.contains("bytes")) fail(path, it.key() + " lacks off/bytes");
        const size_t off = (size_t) b.at("off").get<uint64_t>();
        const size_t n = tensor_bytes(b, path + ".banks." + it.key());
        const std::string file = b.value("file", default_file);
        if (off > SIZE_MAX - n) fail(path, it.key() + " range overflows");
        auto fit = file_bytes.find(file);
        if (fit == file_bytes.end()) fail(path, it.key() + " names unknown file " + file);
        if (off + n > fit->second) fail(path, it.key() + " exceeds bank file " + file);
        if (j.contains("align")) {
            const size_t align = (size_t) j.at("align").get<uint64_t>();
            if (align && off % align) fail(path, it.key() + " is not aligned");
        }
        ranges.push_back({off, off + n, file, it.key()});
        out[it.key()] = {off, n, file};
    }
    std::sort(ranges.begin(), ranges.end(), [](const range & a, const range & b) {
        return a.file < b.file || (a.file == b.file &&
               (a.off < b.off || (a.off == b.off && a.name < b.name)));
    });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].file == ranges[i - 1].file && ranges[i].off < ranges[i - 1].end) {
            fail(path, ranges[i - 1].name + " overlaps " + ranges[i].name);
        }
    }
    return out;
}

std::string call_role(const call & c) {
    switch (c.kernel) {
        case kind::gdn:  return "pre_gdn";
        case kind::qsa:  return "pre_qsa";
        case kind::ple:  return "ple";
        case kind::head: return "head";
    }
    return {};
}

const kernel_io & get_kernel(const std::map<std::string, kernel_io> & kernels,
                             const std::string & role) {
    auto it = kernels.find(role);
    if (it == kernels.end()) fail("kernels", "missing role " + role);
    return it->second;
}

const io & require_in(const kernel_io & k, const std::string & name, size_t want) {
    const io * d = k.find_in(name);
    if (!d) fail(k.role, "missing input " + name);
    if (d->bytes != want) {
        fail(k.role, "input " + name + " is " + std::to_string(d->bytes) +
                     " bytes, expected " + std::to_string(want));
    }
    return *d;
}

const io & require_out(const kernel_io & k, const std::string & name, size_t want) {
    const io * d = k.find_out(name);
    if (!d) fail(k.role, "missing output " + name);
    if (d->bytes != want) {
        fail(k.role, "output " + name + " is " + std::to_string(d->bytes) +
                     " bytes, expected " + std::to_string(want));
    }
    return *d;
}

bool is_state(const std::string & n) {
    static const std::set<std::string> names = {
        "qsa_cache", "qsa_raw", "qsa_pooled", "gdn_state", "gdn_conv", "ple_state",
    };
    return names.count(n) != 0;
}

bool is_dynamic(const std::string & n) {
    static const std::set<std::string> names = {
        "x", "ple_embd", "positions", "prefix", "kv_length", "query_count", "cache_location",
        "pages", "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base", "valid_tokens",
        "layer_index", "gdn_index", "qsa_index", "state_active",
    };
    return names.count(n) != 0;
}

bool is_layered_io(const std::string & n) {
    static const std::set<std::string> names = {
        "res_in", "res_mid", "mixed_attn", "injection_attn", "mixed_ffn", "injection_ffn",
        "moe_out", "moe_scratch", "mixed",
    };
    return names.count(n) != 0;
}

size_t scratch_bytes(const plan & p, const std::string & name) {
    for (const tensor & t : p.scratch) {
        if (t.name == name) return t.bytes;
    }
    fail("plan.scratch", "missing " + name);
}

void collect_dynamic(const kernel_io & k, std::map<std::string, size_t> & caps) {
    for (const io & d : k.in) {
        if (!is_dynamic(d.name)) continue;
        auto it = caps.find(d.name);
        if (it == caps.end()) {
            caps.emplace(d.name, d.bytes);
        } else if (it->second != d.bytes) {
            fail("dynamic", d.name + " is declared with both " + std::to_string(it->second) +
                                " and " + std::to_string(d.bytes) + " bytes");
        }
    }
}

size_t dynamic_capacity(const std::map<std::string, size_t> & caps, const std::string & name) {
    auto it = caps.find(name);
    if (it == caps.end()) fail("dynamic", "host allocation has no " + name);
    return it->second;
}

void check_assets(const std::map<std::string, kernel_io> & kernels,
                  const std::map<std::string, bank_entry> & banks) {
    size_t checked = 0;
    for (const auto & [role, k] : kernels) {
        for (const io & d : k.in) {
            if (is_state(d.name) || is_dynamic(d.name) || is_layered_io(d.name)) continue;
            auto it = banks.find(d.name);
            if (it == banks.end()) fail(role, "input " + d.name + " is not in the bank index");
            if (it->second.bytes != d.bytes) {
                fail(role, "bank " + d.name + " is " + std::to_string(it->second.bytes) +
                           " bytes, kernel wants " + std::to_string(d.bytes));
            }
            ++checked;
        }
    }
    std::printf("  bank index: %zu weights bound across %zu kernels\n", checked, kernels.size());
}

void check_role_contract(const kernel_io & k, kind which, int pages) {
    const size_t page_res = (size_t) pages * 256 * BRANCHES * HIDDEN * sizeof(float);
    const size_t page_ffn = (size_t) pages * 256 * HIDDEN * sizeof(uint16_t);
    const size_t page_inj = (size_t) pages * 256 * BRANCHES * sizeof(uint16_t);
    const size_t logits = 256 * VOCAB * sizeof(float);
    switch (which) {
        case kind::gdn:
            require_in(k, "res_in", page_res);
            require_in(k, "mixed_attn", page_ffn);
            require_in(k, "injection_attn", page_inj);
            require_in(k, "mixed_ffn", page_ffn);
            require_in(k, "injection_ffn", page_inj);
            require_in(k, "layer_index", 4);
            require_in(k, "gdn_index", 4);
            require_in(k, "valid_tokens", 4);
            require_in(k, "state_active", 4);
            require_out(k, "res_mid", page_res);
            break;
        case kind::qsa:
            require_in(k, "res_in", page_res);
            require_in(k, "mixed_attn", page_ffn);
            require_in(k, "injection_attn", page_inj);
            require_in(k, "mixed_ffn", page_ffn);
            require_in(k, "injection_ffn", page_inj);
            require_in(k, "layer_index", 4);
            require_in(k, "qsa_index", 4);
            require_in(k, "positions", 4 * 256);
            require_in(k, "valid_tokens", 4);
            require_out(k, "res_mid", page_res);
            break;
        case kind::ple:
            require_in(k, "res_in", page_res);
            require_in(k, "ple_embd", page_ffn);
            require_out(k, "res_out", page_res);
            break;
        case kind::head:
            require_in(k, "res_in", page_res);
            require_in(k, "mixed", page_ffn);
            require_out(k, "logits", logits);
            break;
    }
}

void check_moe_contract(const kernel_io & k, int rows) {
    const size_t res = (size_t) rows * BRANCHES * HIDDEN * sizeof(float);
    const size_t ffn = (size_t) rows * HIDDEN * sizeof(uint16_t);
    const size_t inj = (size_t) rows * BRANCHES * sizeof(uint16_t);
    require_in(k, "res_mid", res);
    require_in(k, "mixed_ffn", ffn);
    require_in(k, "injection_ffn", inj);
    require_in(k, "moe_scratch", 4 * ((size_t) rows + 1) * HIDDEN * sizeof(uint16_t));
    require_in(k, "moe_out", ffn);
    require_in(k, "layer_index", 4);
    require_out(k, "res_out", res);
}

void require_dynamic(const std::map<std::string, size_t> & caps, const std::string & name,
                     size_t want, const std::string & where) {
    const size_t got = dynamic_capacity(caps, name);
    if (got != want) {
        fail(where, name + " is " + std::to_string(got) + " bytes, page fill wants " +
                        std::to_string(want));
    }
}

void check_page_dynamic(const std::map<std::string, size_t> & caps, int64_t context,
                        int64_t page_c0, int total_pages, bool check_rope) {
    const int rows = 256;
    const int pooled = (int) ((rows + COMPRESS - 1) / COMPRESS);
    constexpr size_t scalar = sizeof(int32_t);
    const size_t x_bytes = (size_t) rows * BRANCHES * HIDDEN * sizeof(uint16_t);
    const size_t ple_bytes = (size_t) rows * HIDDEN * sizeof(uint16_t);
    const std::string where = "dynamic page " + std::to_string(page_c0 / rows) + "/" +
                              std::to_string(total_pages);

    auto optional = [&](const std::string & name) {
        return caps.find(name) != caps.end();
    };
    if (optional("x")) {
        require_dynamic(caps, "x", x_bytes, where);
    }
    require_dynamic(caps, "ple_embd", ple_bytes, where);
    require_dynamic(caps, "positions", (size_t) rows * sizeof(int32_t), where);
    for (const char * name : { "prefix", "kv_length", "query_count", "cos_block_base", "valid_tokens" }) {
        require_dynamic(caps, name, scalar, where);
    }
    require_dynamic(caps, "cache_location", 2 * scalar, where);

    const size_t q_bf16 = (size_t) rows * ROTARY * sizeof(uint16_t);
    const size_t q_f32  = (size_t) rows * ROTARY * sizeof(float);
    const size_t i_bf16 = (size_t) pooled * ROTARY * sizeof(uint16_t);
    const size_t i_f32  = (size_t) pooled * ROTARY * sizeof(float);
    const size_t q_cos  = dynamic_capacity(caps, "q_cos");
    const size_t i_cos  = dynamic_capacity(caps, "index_cos");
    if (!(q_cos == q_bf16 || q_cos == q_f32)) {
        fail(where, "q_cos is neither BF16 nor FP32 for one page");
    }
    if (!(i_cos == i_bf16 || i_cos == i_f32)) {
        fail(where, "index_cos is neither BF16 nor FP32 for one page");
    }
    require_dynamic(caps, "q_sin", q_cos, where);
    require_dynamic(caps, "index_sin", i_cos, where);
    require_dynamic(caps, "layer_index", scalar, where);
    require_dynamic(caps, "gdn_index", scalar, where);
    require_dynamic(caps, "qsa_index", scalar, where);
    require_dynamic(caps, "state_active", scalar, where);
    if (optional("pages")) {
        require_dynamic(caps, "pages", 32 * sizeof(int32_t), where);
    }

    if (check_rope) {
        for (int r = 0; r < rows; ++r) {
            const int64_t a = page_c0 + r;
            if (a < 0 || a >= context) {
                fail(where, "rope position " + std::to_string(a) + " outside [0," +
                                std::to_string(context) + ")");
            }
        }
    }
}

void check_binding(const plan & p, const std::map<std::string, size_t> & dynamic,
                   int prev_page, const io & d, bool is_moe, bool output, const binding & b) {
    size_t capacity = 0;
    if (b.storage == "res0" || b.storage == "res1") {
        capacity = p.residual_bytes;
    } else if (b.storage == "logits") {
        capacity = 256 * VOCAB * sizeof(float);
    } else if (b.dynamic) {
        capacity = dynamic_capacity(dynamic, d.name);
    } else if (b.storage.rfind("external:", 0) == 0 || b.storage.rfind("bank:", 0) == 0) {
        capacity = b.bytes;
    } else {
        capacity = scratch_bytes(p, b.storage);
    }
    if (b.bytes != d.bytes) fail("binding", d.name + " byte count changed");
    if (b.offset > capacity || b.bytes > capacity - b.offset) {
        std::ostringstream ss;
        ss << d.name << " [" << b.offset << ',' << (b.offset + b.bytes) << ") exceeds "
           << b.storage << " (" << capacity << " bytes), prev_page=" << prev_page
           << " moe=" << is_moe << " output=" << output;
        fail("binding", ss.str());
    }
}

binding bind_io(const io & d, bool moe, int page, int res_in, int res_out,
                bool output) {
    const size_t page_res = (size_t) 256 * BRANCHES * HIDDEN * sizeof(float);
    const size_t page_ffn = (size_t) 256 * HIDDEN * sizeof(uint16_t);
    const size_t page_inj = (size_t) 256 * BRANCHES * sizeof(uint16_t);
    if (output) {
        if (d.name == "res_mid") return {"res_mid", (size_t) page * page_res, d.bytes};
        if (d.name == "res_out") {
            return {res_out ? "res1" : "res0", moe ? 0 : (size_t) page * page_res, d.bytes};
        }
        if (d.name == "logits") return {"logits", 0, d.bytes};
        fail("binding", "unexpected output " + d.name);
    }
    if (d.name == "res_in") {
        return {res_in ? "res1" : "res0", moe ? 0 : (size_t) page * page_res, d.bytes};
    }
    if (d.name == "res_mid") return {"res_mid", 0, d.bytes};
    if (d.name == "mixed_ffn") return {"mixed_ffn", moe ? 0 : (size_t) page * page_ffn, d.bytes};
    if (d.name == "injection_ffn") return {"injection_ffn", moe ? 0 : (size_t) page * page_inj, d.bytes};
    if (d.name == "moe_scratch" || d.name == "moe_out") return {d.name, 0, d.bytes};
    if (d.name == "mixed") return {"head_mixed", 0, d.bytes};
    if (is_dynamic(d.name)) return {"dynamic:" + d.name, 0, d.bytes, true};
    if (is_state(d.name)) return {"external:" + d.name, 0, d.bytes};
    return {"bank:" + d.name, 0, d.bytes};
}

std::vector<int> split_pages(const plan & p, int total_pages) {
    std::vector<int> chunks;
    int done = 0;
    while (done < total_pages) {
        const int remaining = total_pages - done;
        int chunk = 0;
        for (const moe_tier & t : p.moe_tiers) {
            const int pages = t.rows / p.page_rows;
            if (pages <= remaining && pages > chunk) chunk = pages;
        }
        if (!chunk) fail("schedule", "no MoE tier fits " + std::to_string(remaining) + " pages");
        chunks.push_back(chunk);
        done += chunk;
    }
    return chunks;
}

void check_batch(const plan & p, const std::map<std::string, kernel_io> & kernels,
                 const std::map<std::string, size_t> & dynamic, int64_t context,
                 int total_pages) {
    const std::vector<int> chunks = split_pages(p, total_pages);
    size_t calls = 0;
    size_t dynamic_pages = 0;
    int chunk_page = 0;
    std::string shape;
    for (int pages : chunks) {
        if (!shape.empty()) shape += "+";
        shape += std::to_string(pages);
        const std::vector<group_visit> path = layer_first_path(p, pages);
        if (path.empty()) fail("schedule", "empty path");
        for (const group_visit & v : path) {
            std::string role;
            if (v.moe) {
                role = moe_role_for(p, pages);
                if (role.empty()) fail("schedule", "missing MoE role for " + std::to_string(pages));
            } else {
                role = call_role(*v.step);
            }
            const kernel_io & k = get_kernel(kernels, role);
            if (v.moe) {
                check_moe_contract(k, pages * 256);
            } else {
                check_role_contract(k, v.step->kernel, 1);
                const int64_t page_c0 = (int64_t) (chunk_page + v.page) * 256;
                check_page_dynamic(dynamic, context, page_c0, pages, page_c0 + 256 <= context);
                ++dynamic_pages;
                if (v.res_in == v.res_out) {
                    fail("schedule", std::string("step aliases its residual buffers: ") + role);
                }
            }
            for (const io & d : k.in) {
                check_binding(p, dynamic, pages, d, v.moe, false,
                              bind_io(d, v.moe, v.page, v.res_in, v.res_out, false));
            }
            for (const io & d : k.out) {
                check_binding(p, dynamic, pages, d, v.moe, true,
                              bind_io(d, v.moe, v.page, v.res_in, v.res_out, true));
            }
            ++calls;
        }
        chunk_page += pages;
    }
    std::printf("  %2d pages -> %zu kernel calls, %zu page dynamic fills, chunks %s\n",
                total_pages, calls, dynamic_pages, shape.c_str());
}

void check_head_pages(const plan & p, int pages) {
    const int rows = pages * p.page_rows;
    std::vector<int32_t> out(rows, -1);
    auto expect = [&](const char * tag, const std::vector<int32_t> & want) {
        const std::vector<int> got = logit_pages(p, pages, out.data(), rows);
        if (got != want) {
            fail("head_pages", std::string(tag) + " returned " + std::to_string(got.size()) +
                               " pages, expected " + std::to_string(want.size()));
        }
    };

    for (int r = 0; r < rows; ++r) out[r] = r;
    std::vector<int32_t> all;
    for (int page = 0; page < pages; ++page) all.push_back(page);
    expect("all rows", all);

    std::fill(out.begin(), out.end(), -1);
    std::vector<int32_t> sparse;
    if (pages >= 3) {
        out[2 * p.page_rows] = 512;
        sparse.push_back(2);
    }
    out[(pages - 1) * p.page_rows] = 2048;
    sparse.push_back(pages - 1);
    expect("sparse pages", sparse);

    const int valid = rows - 5;
    for (int r = 0; r < rows; ++r) out[r] = r < valid ? r : -1;
    expect("non-full tail", all);

    std::fill(out.begin(), out.end(), -1);
    expect("no requested rows", {});
    std::printf("  head pages: all/sparse/non-full-tail/none OK (%d pages)\n", pages);
}

void check_manifest(const std::string & path, const std::string & bank_path) {
    std::ifstream f(path);
    if (!f.good()) fail(path, "cannot read manifest");
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const json root = json::parse(text);
    if (!root.contains("prefill_layers")) fail(path, "no prefill_layers");
    const plan p = parse_prefill(text);
    if (!p.layer_first) fail(path, "not a layer-first plan");
    HIDDEN   = p.model.hidden;
    BRANCHES = p.model.branches;
    VOCAB    = p.model.vocab;
    ROTARY   = p.model.rotary;
    COMPRESS = p.model.index_compress_ratio;
    if (HIDDEN <= 0 || BRANCHES <= 0 || VOCAB <= 0 || ROTARY <= 0 || COMPRESS <= 0) {
        fail(path, "model_config is incomplete");
    }
    if (!root.contains("context") || !root.at("context").is_number_integer()) {
        fail(path, "context must be an integer");
    }
    const int64_t context = root.at("context").get<int64_t>();
    const std::string dir = path.substr(0, path.find_last_of('/'));
    const auto kernels = parse_kernels(root, dir);
    const auto banks = parse_bank_index(bank_path);
    for (const auto & [role, k] : kernels) {
        for (const io & d : k.in) check_declared_bytes(d, role + ".in." + d.name);
        for (const io & d : k.out) check_declared_bytes(d, role + ".out." + d.name);
    }
    check_assets(kernels, banks);

    std::map<std::string, size_t> dynamic;
    collect_dynamic(get_kernel(kernels, "pre_gdn"), dynamic);
    collect_dynamic(get_kernel(kernels, "pre_qsa"), dynamic);
    for (const moe_tier & t : p.moe_tiers) {
        collect_dynamic(get_kernel(kernels, t.role), dynamic);
    }
    collect_dynamic(get_kernel(kernels, "layer_gdn"), dynamic);
    collect_dynamic(get_kernel(kernels, "layer_qsa"), dynamic);
    collect_dynamic(get_kernel(kernels, "ple"), dynamic);
    collect_dynamic(get_kernel(kernels, "head"), dynamic);

    std::printf("  plan: max_pages=%d tiers=", p.max_pages);
    for (size_t i = 0; i < p.moe_tiers.size(); ++i) {
        std::printf("%s%d/%s", i ? "," : "", p.moe_tiers[i].rows, p.moe_tiers[i].role.c_str());
    }
    std::printf(" residual=%.1f MiB scratch=%.1f MiB dynamic=%zu tensors\n",
                p.residual_bytes / 1048576.0,
                [&] { size_t n = 0; for (const tensor & t : p.scratch) n += t.bytes; return n / 1048576.0; }(),
                dynamic.size());
    for (int pages : {1, 2, 4, 5, 8, 9, 16, 17}) {
        check_batch(p, kernels, dynamic, context, pages);
    }
    check_head_pages(p, 8);
    check_head_pages(p, 1);
    std::printf("PASS %s (bank %s)\n", path.c_str(), bank_path.c_str());
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <manifest.json> <qwen4exp-banks.json>\n", argv[0]);
        return 2;
    }
    try {
        check_manifest(argv[1], argv[2]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

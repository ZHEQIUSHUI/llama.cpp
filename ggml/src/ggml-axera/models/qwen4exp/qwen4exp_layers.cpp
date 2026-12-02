#include "qwen4exp_layers.h"

#include <nlohmann/json.hpp>

#include <array>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace axera {
namespace qwen4exp_layers {
namespace {

using json = nlohmann::json;

[[noreturn]] void fail(const char * section, const std::string & where, const std::string & what) {
    throw std::invalid_argument(std::string(section) + "." + where + ": " + what);
}

const json * object(const json & j, const char * key, const char * section, const std::string & where) {
    if (!j.contains(key) || !j.at(key).is_object()) {
        fail(section, where, std::string(key) + " must be an object");
    }
    return &j.at(key);
}

int64_t integer(const json & j, const char * key, const char * section, const std::string & where) {
    if (!j.contains(key) || !j.at(key).is_number_integer()) {
        fail(section, where, std::string(key) + " must be an integer");
    }
    return j.at(key).get<int64_t>();
}

std::string string(const json & j, const char * key, const char * section, const std::string & where) {
    if (!j.contains(key) || !j.at(key).is_string()) {
        fail(section, where, std::string(key) + " must be a string");
    }
    return j.at(key).get<std::string>();
}

std::vector<int64_t> shape(const json & j, const char * section, const std::string & where) {
    if (!j.contains("shape") || !j.at("shape").is_array() || j.at("shape").empty()) {
        fail(section, where, "shape must be a non-empty integer array");
    }
    std::vector<int64_t> out;
    for (const auto & v : j.at("shape")) {
        if (!v.is_number_integer() || v.get<int64_t>() <= 0) {
            fail(section, where, "shape entries must be positive integers");
        }
        out.push_back(v.get<int64_t>());
    }
    return out;
}

tensor tensor_of(const std::string & name, const json & j, const char * section, const std::string & where) {
    tensor t;
    t.name  = name;
    t.dtype = string(j, "dtype", section, where);
    t.shape = shape(j, section, where);
    t.bytes = dtype_bytes(t.dtype);
    for (int64_t d : t.shape) {
        if (t.bytes > std::numeric_limits<size_t>::max() / (size_t) d) {
            fail(section, where, "shape overflows size_t");
        }
        t.bytes *= (size_t) d;
    }
    return t;
}

void require_scratch(const plan & p, const std::string & name, const char * dtype,
                     const char * section, std::initializer_list<int64_t> want) {
    const tensor * t = nullptr;
    for (const tensor & s : p.scratch) {
        if (s.name == name) {
            t = &s;
            break;
        }
    }
    if (!t) {
        fail(section, "scratch", "missing " + name);
    }
    if (t->dtype != dtype) {
        fail(section, "scratch." + name, "dtype is " + t->dtype + ", expected " + dtype);
    }
    if (t->shape != std::vector<int64_t>(want)) {
        std::ostringstream ss;
        ss << "shape is [";
        for (size_t i = 0; i < t->shape.size(); ++i) {
            ss << (i ? "," : "") << t->shape[i];
        }
        ss << "], expected [";
        bool first = true;
        for (int64_t d : want) {
            ss << (first ? "" : ",") << d;
            first = false;
        }
        ss << "]";
        fail(section, "scratch." + name, ss.str());
    }
}

const char * kernel_name(kind k, bool decode) {
    switch (k) {
        case kind::gdn: return decode ? "dec_gdn" : "layer_gdn";
        case kind::qsa: return decode ? "dec_qsa" : "layer_qsa";
        case kind::ple: return decode ? "dec_ple" : "ple";
        case kind::head: return decode ? "dec_head" : "head";
    }
    return "?";
}

kind parse_kind(const std::string & s, size_t at, const char * section, bool decode) {
    const char * gdn = decode ? "dec_gdn" : "layer_gdn";
    const char * qsa = decode ? "dec_qsa" : "layer_qsa";
    const char * ple = decode ? "dec_ple" : "ple";
    const char * head = decode ? "dec_head" : "head";
    if (s == gdn) {
        return kind::gdn;
    }
    if (s == qsa) {
        return kind::qsa;
    }
    if (s == ple) {
        return kind::ple;
    }
    if (s == head) {
        return kind::head;
    }
    fail(section, "calls[" + std::to_string(at) + "].kernel", "unknown kernel " + s);
}

std::vector<call> expected_calls() {
    std::vector<call> out;
    out.reserve(50);
    for (int layer = 0; layer < 48; ++layer) {
        if (layer == 1) {
            out.push_back({ kind::ple, -1, -1 });
        }
        const int phase = layer % 4;
        if (phase == 3) {
            out.push_back({ kind::qsa, layer, layer / 4 });
        } else {
            out.push_back({ kind::gdn, layer, layer - layer / 4 });
        }
    }
    out.push_back({ kind::head, -1, -1 });
    return out;
}

}  // namespace

size_t dtype_bytes(const std::string & dtype) {
    if (dtype == "f32" || dtype == "i32") {
        return 4;
    }
    if (dtype == "bf16") {
        return 2;
    }
    if (dtype == "fp8") {
        return 1;
    }
    throw std::invalid_argument("layered plan: unsupported dtype " + dtype);
}

namespace {

plan parse_plan(const std::string & manifest_json, bool decode) {
    const char * section = decode ? "decode_layers" : "prefill_layers";
    json root;
    try {
        root = json::parse(manifest_json);
    } catch (const std::exception & e) {
        throw std::invalid_argument(std::string("manifest.json: ") + e.what());
    }
    if (!root.contains(section)) {
        fail(section, "", "missing object");
    }
    const json & j = *object(root, section, section, "");

    plan p;
    p.decode  = decode;
    p.version = (int) integer(j, "version", section, "");
    p.rows    = (int) integer(j, "rows", section, "");
    p.cores   = (int) integer(j, "cores", section, "");
    if (p.version != 1) {
        fail(section, "version", "expected 1");
    }
    const int want_rows = decode ? 1 : 256;
    if (p.rows != want_rows) {
        fail(section, "rows", "expected " + std::to_string(want_rows));
    }
    if (p.cores != 4) {
        fail(section, "cores", "expected 4");
    }

    const json & residual = *object(j, "residual", section, "residual");
    p.residual_dtype = string(residual, "dtype", section, "residual");
    p.residual_shape = shape(residual, section, "residual");
    if (p.residual_dtype != "f32") {
        fail(section, "residual.dtype", "expected f32");
    }
    const std::vector<int64_t> want_residual = { p.rows, 4, 2560 };
    if (p.residual_shape != want_residual) {
        fail(section, "residual.shape", decode ? "expected [1,4,2560]" : "expected [256,4,2560]");
    }
    p.residual_bytes = dtype_bytes(p.residual_dtype);
    for (int64_t d : p.residual_shape) {
        p.residual_bytes *= (size_t) d;
    }
    if (!residual.contains("buffers") || !residual.at("buffers").is_array() ||
        residual.at("buffers").size() != 2) {
        fail(section, "residual.buffers", "expected two names");
    }
    for (const auto & v : residual.at("buffers")) {
        if (!v.is_string()) {
            fail(section, "residual.buffers", "entries must be strings");
        }
        p.residual_buffers.push_back(v.get<std::string>());
    }
    if (p.residual_buffers[0].empty() || p.residual_buffers[1].empty() ||
        p.residual_buffers[0] == p.residual_buffers[1]) {
        fail(section, "residual.buffers", "names must be distinct and non-empty");
    }
    p.residual_mid = string(residual, "mid", section, "residual");
    if (p.residual_mid.empty()) {
        fail(section, "residual.mid", "must be non-empty");
    }

    const json & scratch = *object(j, "scratch", section, "scratch");
    for (auto it = scratch.begin(); it != scratch.end(); ++it) {
        tensor t = tensor_of(it.key(), it.value(), section, "scratch." + it.key());
        p.scratch.push_back(std::move(t));
    }

    require_scratch(p, p.residual_mid, "f32", section, { p.rows, 4, 2560 });
    require_scratch(p, "mixed_attn", "bf16", section, { p.rows, 2560 });
    require_scratch(p, "injection_attn", "bf16", section, { p.rows, 4 });
    require_scratch(p, "mixed_ffn", "bf16", section, { p.rows, 2560 });
    require_scratch(p, "injection_ffn", "bf16", section, { p.rows, 4 });
    require_scratch(p, "moe_out", "bf16", section, { p.rows, 2560 });
    require_scratch(p, "head_mixed", "bf16", section, { p.rows, 2560 });

    if (!j.contains("calls") || !j.at("calls").is_array()) {
        fail(section, "calls", "must be an array");
    }
    const auto & calls = j.at("calls");
    for (size_t i = 0; i < calls.size(); ++i) {
        const json & cj = calls.at(i);
        if (!cj.is_object()) {
            fail(section, "calls[" + std::to_string(i) + "]", "must be an object");
        }
        call c;
        c.kernel = parse_kind(string(cj, "kernel", section, "calls[" + std::to_string(i) + "]"), i, section, decode);
        if (c.kernel == kind::gdn || c.kernel == kind::qsa) {
            c.layer = (int) integer(cj, "layer", section, "calls[" + std::to_string(i) + "]");
            c.index = (int) integer(cj, "index", section, "calls[" + std::to_string(i) + "]");
        }
        p.calls.push_back(c);
    }

    const std::vector<call> want = expected_calls();
    if (p.calls.size() != want.size()) {
        fail(section, "calls", "schedule has " + std::to_string(p.calls.size()) + " entries, expected " +
                          std::to_string(want.size()));
    }
    for (size_t i = 0; i < want.size(); ++i) {
        if (p.calls[i].kernel != want[i].kernel || p.calls[i].layer != want[i].layer ||
            p.calls[i].index != want[i].index) {
            std::ostringstream ss;
            ss << "entry " << i << " is " << kernel_name(p.calls[i].kernel, decode);
            if (p.calls[i].layer >= 0) {
                ss << " layer " << p.calls[i].layer << " index " << p.calls[i].index;
            }
            ss << ", expected " << kernel_name(want[i].kernel, decode);
            if (want[i].layer >= 0) {
                ss << " layer " << want[i].layer << " index " << want[i].index;
            }
            fail(section, "calls", ss.str());
        }
    }

    if (!root.contains("kernels") || !root.at("kernels").is_object()) {
        fail(section, "", "manifest has no kernels object");
    }
    const std::array<const char *, 4> roles = decode
        ? std::array<const char *, 4>{ "dec_gdn", "dec_qsa", "dec_ple", "dec_head" }
        : std::array<const char *, 4>{ "layer_gdn", "layer_qsa", "ple", "head" };
    for (const char * role : roles) {
        if (!root.at("kernels").contains(role)) {
            fail(section, "", std::string("manifest kernels has no ") + role);
        }
    }
    return p;
}

}  // namespace

plan parse_prefill(const std::string & manifest_json) {
    return parse_plan(manifest_json, false);
}

plan parse_decode(const std::string & manifest_json) {
    return parse_plan(manifest_json, true);
}

std::vector<visit> execution_path(const plan & p) {
    std::vector<visit> out;
    out.reserve(p.calls.size());
    int cur = 0, next = 1;
    for (const call & c : p.calls) {
        visit v;
        v.step = &c;
        v.res_in = cur;
        v.residual = c.kernel != kind::head;
        if (v.residual) {
            v.res_out = next;
            std::swap(cur, next);
        }
        out.push_back(v);
    }
    return out;
}

}  // namespace qwen4exp_layers
}  // namespace axera

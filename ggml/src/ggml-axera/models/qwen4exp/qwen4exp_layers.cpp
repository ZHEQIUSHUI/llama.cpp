#include "qwen4exp_layers.h"

#include <nlohmann/json.hpp>

#include <algorithm>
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

const char * kernel_name(kind k, bool decode, bool verify = false) {
    if (verify) {
        switch (k) {
            case kind::gdn: return "ver_gdn";
            case kind::qsa: return "ver_qsa";
            case kind::ple: return "ver_ple";
            case kind::head: return "ver_head";
        }
    }
    switch (k) {
        case kind::gdn: return decode ? "dec_gdn" : "layer_gdn";
        case kind::qsa: return decode ? "dec_qsa" : "layer_qsa";
        case kind::ple: return decode ? "dec_ple" : "ple";
        case kind::head: return decode ? "dec_head" : "head";
    }
    return "?";
}

kind parse_kind(const std::string & s, size_t at, const char * section, bool decode, bool verify) {
    const char * gdn = verify ? "ver_gdn" : (decode ? "dec_gdn" : "layer_gdn");
    const char * qsa = verify ? "ver_qsa" : (decode ? "dec_qsa" : "layer_qsa");
    const char * ple = verify ? "ver_ple" : (decode ? "dec_ple" : "ple");
    const char * head = verify ? "ver_head" : (decode ? "dec_head" : "head");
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

std::vector<call> expected_calls(const model_config & m) {
    std::vector<call> out;
    out.reserve((size_t) m.n_layers + m.ple_layers.size() + 1);
    int gdn = 0, qsa = 0;
    for (int layer = 0; layer < m.n_layers; ++layer) {
        for (int ple : m.ple_layers) {
            if (ple == layer) {
                out.push_back({ kind::ple, -1, -1 });
            }
        }
        if (layer >= (int) m.layer_types.size()) {
            throw std::invalid_argument("model_config.layer_types has fewer entries than n_layers");
        }
        const std::string & type = m.layer_types[(size_t) layer];
        if (type == "full_attention") {
            out.push_back({ kind::qsa, layer, qsa++ });
        } else if (type == "linear_attention") {
            out.push_back({ kind::gdn, layer, gdn++ });
        } else {
            throw std::invalid_argument("model_config.layer_types[" + std::to_string(layer) +
                                        "] is neither linear_attention nor full_attention");
        }
    }
    for (int ple : m.ple_layers) {
        if (ple >= m.n_layers) {
            throw std::invalid_argument("model_config.ple_layers has an index outside n_layers");
        }
    }
    if (gdn != m.n_gdn || qsa != m.n_qsa) {
        throw std::invalid_argument("model_config layer table gives " + std::to_string(gdn) + " GDN / " +
                                    std::to_string(qsa) + " QSA layers, expected " +
                                    std::to_string(m.n_gdn) + " / " + std::to_string(m.n_qsa));
    }
    out.push_back({ kind::head, -1, -1 });
    return out;
}

std::vector<std::string> strings(const json & j, const char * key, const char * section, const std::string & where) {
    if (!j.contains(key) || !j.at(key).is_array() || j.at(key).empty()) {
        fail(section, where, std::string(key) + " must be a non-empty string array");
    }
    std::vector<std::string> out;
    for (const auto & v : j.at(key)) {
        if (!v.is_string()) {
            fail(section, where, std::string(key) + " entries must be strings");
        }
        out.push_back(v.get<std::string>());
    }
    return out;
}

std::vector<int> ints(const json & j, const char * key, const char * section, const std::string & where) {
    if (!j.contains(key) || !j.at(key).is_array()) {
        fail(section, where, std::string(key) + " must be an integer array");
    }
    std::vector<int> out;
    for (const auto & v : j.at(key)) {
        if (!v.is_number_integer() || v.get<int64_t>() < 0) {
            fail(section, where, std::string(key) + " entries must be non-negative integers");
        }
        out.push_back((int) v.get<int64_t>());
    }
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
    if (dtype == "u8") {
        return 1;
    }
    if (dtype == "fp8") {
        return 1;
    }
    throw std::invalid_argument("layered plan: unsupported dtype " + dtype);
}

namespace {

plan parse_plan(const std::string & manifest_json, bool decode, bool verify = false) {
    const char * section = verify ? "verify_layers" : (decode ? "decode_layers" : "prefill_layers");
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
    p.decode  = decode || verify;
    p.verify  = verify;
    p.version = (int) integer(j, "version", section, "");
    p.rows    = (int) integer(j, "rows", section, "");
    p.cores   = (int) integer(j, "cores", section, "");
    if (decode || verify) {
        if (p.version != 1) {
            fail(section, "version", "expected 1 for decode/verify layers");
        }
    } else if (p.version != 1 && p.version != 2) {
        fail(section, "version", "expected 1 or 2 for prefill_layers");
    }
    const int want_rows = verify ? 4 : (decode ? 1 : 256);
    if (p.rows != want_rows) {
        fail(section, "rows", "expected " + std::to_string(want_rows));
    }
    if (p.cores != 4) {
        fail(section, "cores", "expected 4");
    }

    int group_rows = p.rows;
    if (p.version == 2) {
        p.layer_first = true;
        p.page_rows   = (int) integer(j, "page_rows", section, "");
        p.max_pages   = (int) integer(j, "max_pages", section, "");
        if (p.page_rows != 256) {
            fail(section, "page_rows", "expected 256");
        }
        if (p.max_pages <= 0) {
            fail(section, "max_pages", "must be positive");
        }
        group_rows = p.page_rows * p.max_pages;
        p.head_pages = string(j, "head_pages", section, "");
        if (p.head_pages != "last" && p.head_pages != "all") {
            fail(section, "head_pages", "expected 'last' or 'all'");
        }
        if (j.contains("tail_prefill")) {
            if (!j.at("tail_prefill").is_boolean()) {
                fail(section, "tail_prefill", "must be a boolean");
            }
            p.tail_prefill = j.at("tail_prefill").get<bool>();
        }
        if (!j.contains("moe") || !j.at("moe").is_array() || j.at("moe").empty()) {
            fail(section, "moe", "must be a non-empty array of {pages,kernel}");
        }
        for (size_t i = 0; i < j.at("moe").size(); ++i) {
            const json & m = j.at("moe").at(i);
            if (!m.is_object()) {
                fail(section, "moe[" + std::to_string(i) + "]", "must be an object");
            }
            moe_tier t;
            const int pages = (int) integer(m, "pages", section, "moe[" + std::to_string(i) + "]");
            t.role = string(m, "kernel", section, "moe[" + std::to_string(i) + "]");
            if (pages <= 0) {
                fail(section, "moe[" + std::to_string(i) + "].pages", "must be positive");
            }
            if (pages > p.max_pages) {
                fail(section, "moe[" + std::to_string(i) + "].pages",
                     "exceeds max_pages " + std::to_string(p.max_pages));
            }
            t.rows = pages * p.page_rows;
            const std::string want = "pre_moe_" + std::to_string(t.rows);
            if (t.role != want) {
                fail(section, "moe[" + std::to_string(i) + "].kernel", "expected " + want);
            }
            if (m.contains("cost_ms")) {
                if (!m.at("cost_ms").is_number() || m.at("cost_ms").get<double>() <= 0.0) {
                    fail(section, "moe[" + std::to_string(i) + "].cost_ms", "must be positive");
                }
                t.cost_ms = m.at("cost_ms").get<double>();
            }
            if (m.contains("allowed_rows")) {
                const std::string field = "moe[" + std::to_string(i) + "].allowed_rows";
                if (!m.at("allowed_rows").is_array() || m.at("allowed_rows").empty()) {
                    fail(section, field, "must be a non-empty array of positive row counts");
                }
                for (size_t ri = 0; ri < m.at("allowed_rows").size(); ++ri) {
                    const json & r = m.at("allowed_rows").at(ri);
                    if (!r.is_number_integer()) {
                        fail(section, field + "[" + std::to_string(ri) + "]", "must be an integer");
                    }
                    const int64_t rows = r.get<int64_t>();
                    if (rows <= 0 || rows > t.rows) {
                        fail(section, field + "[" + std::to_string(ri) + "]",
                             "must be in [1," + std::to_string(t.rows) + "]");
                    }
                    const int allowed = (int) rows;
                    if (std::find(t.allowed_rows.begin(), t.allowed_rows.end(), allowed) !=
                        t.allowed_rows.end()) {
                        fail(section, field + "[" + std::to_string(ri) + "]", "duplicate row count");
                    }
                    t.allowed_rows.push_back(allowed);
                }
            }
            for (const moe_tier & other : p.moe_tiers) {
                if (other.rows == t.rows) {
                    fail(section, "moe[" + std::to_string(i) + "]", "duplicate tier rows " +
                                                                  std::to_string(t.rows));
                }
            }
            p.moe_tiers.push_back(std::move(t));
        }
    }

    const json & residual = *object(j, "residual", section, "residual");
    p.residual_dtype = string(residual, "dtype", section, "residual");
    p.residual_shape = shape(residual, section, "residual");
    if (p.residual_dtype != "f32") {
        fail(section, "residual.dtype", "expected f32");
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
        c.kernel = parse_kind(string(cj, "kernel", section, "calls[" + std::to_string(i) + "]"), i,
                              section, decode, verify);
        if (c.kernel == kind::gdn || c.kernel == kind::qsa) {
            c.layer = (int) integer(cj, "layer", section, "calls[" + std::to_string(i) + "]");
            c.index = (int) integer(cj, "index", section, "calls[" + std::to_string(i) + "]");
        }
        p.calls.push_back(c);
    }

    // Model dimensions: the manifest's model_config is authoritative when it
    // is present.  Older Flash-Next manifests carry only kernel descriptors,
    // so infer the same fields from the residual, head and QSA IO shapes plus
    // the validated call order.
    model_config & m = p.model;
    if (p.residual_shape.size() != 3) {
        fail(section, "residual.shape", "expected [rows,branches,hidden]");
    }
    m.hidden   = (int) p.residual_shape[2];
    m.branches = (int) p.residual_shape[1];
    const json * mc = root.contains("model_config") ? &root.at("model_config") : nullptr;
    if (mc) {
        if (!mc->is_object()) {
            fail("model_config", "", "must be an object");
        }
        if (mc->contains("hidden"))   m.hidden   = (int) integer(*mc, "hidden", "model_config", "");
        if (mc->contains("branches")) m.branches = (int) integer(*mc, "branches", "model_config", "");
        if (mc->contains("vocab"))    m.vocab    = (int) integer(*mc, "vocab", "model_config", "");
        if (mc->contains("rotary"))   m.rotary   = (int) integer(*mc, "rotary", "model_config", "");
        if (mc->contains("index_compress_ratio")) {
            m.index_compress_ratio = (int) integer(*mc, "index_compress_ratio", "model_config", "");
        }
        if (mc->contains("n_layers")) m.n_layers = (int) integer(*mc, "n_layers", "model_config", "");
        if (mc->contains("n_gdn"))    m.n_gdn    = (int) integer(*mc, "n_gdn", "model_config", "");
        if (mc->contains("n_qsa"))    m.n_qsa    = (int) integer(*mc, "n_qsa", "model_config", "");
        if (mc->contains("layer_types")) m.layer_types = strings(*mc, "layer_types", "model_config", "");
        if (mc->contains("ple_layers"))  m.ple_layers  = ints(*mc, "ple_layers", "model_config", "");
    }

    // Derive the dimensions that were not in model_config from the calls.
    const int explicit_n_layers = m.n_layers;
    const int explicit_n_gdn = m.n_gdn;
    const int explicit_n_qsa = m.n_qsa;
    const std::vector<int> explicit_ple = m.ple_layers;
    int max_layer = -1;
    m.n_gdn = m.n_qsa = 0;
    std::vector<std::string> call_types;
    for (size_t i = 0; i < p.calls.size(); ++i) {
        const call & c = p.calls[i];
        if (c.kernel == kind::gdn || c.kernel == kind::qsa) {
            max_layer = std::max(max_layer, c.layer);
            ++(c.kernel == kind::gdn ? m.n_gdn : m.n_qsa);
        }
        if (c.kernel == kind::ple && m.ple_layers.empty()) {
            for (size_t n = i + 1; n < p.calls.size(); ++n) {
                if (p.calls[n].layer >= 0) {
                    m.ple_layers.push_back(p.calls[n].layer);
                    break;
                }
            }
        }
    }
    if (m.n_layers == 0) {
        m.n_layers = max_layer + 1;
    } else if (explicit_n_layers && explicit_n_layers != max_layer + 1) {
        fail(section, "model.n_layers", "is " + std::to_string(explicit_n_layers) +
                                        ", but the calls reach layer " + std::to_string(max_layer));
    }
    if (explicit_n_gdn && explicit_n_gdn != m.n_gdn) {
        fail(section, "model.n_gdn", "is " + std::to_string(explicit_n_gdn) +
                                     ", calls have " + std::to_string(m.n_gdn));
    }
    if (explicit_n_qsa && explicit_n_qsa != m.n_qsa) {
        fail(section, "model.n_qsa", "is " + std::to_string(explicit_n_qsa) +
                                     ", calls have " + std::to_string(m.n_qsa));
    }
    if (!explicit_ple.empty() && explicit_ple != m.ple_layers) {
        fail(section, "model.ple_layers", "do not match the PLE call positions");
    }
    if ((int) call_types.size() < m.n_layers) {
        call_types.assign((size_t) m.n_layers, std::string());
    }
    for (const call & c : p.calls) {
        if (c.kernel == kind::gdn) {
            call_types[(size_t) c.layer] = "linear_attention";
        } else if (c.kernel == kind::qsa) {
            call_types[(size_t) c.layer] = "full_attention";
        }
    }
    if (m.layer_types.empty()) {
        m.layer_types = call_types;
    } else {
        for (int layer = 0; layer < m.n_layers; ++layer) {
            if (m.layer_types[(size_t) layer] != call_types[(size_t) layer]) {
                fail(section, "model.layer_types", "layer " + std::to_string(layer) +
                                                   " disagrees with the call order");
            }
        }
    }
    if (m.vocab == 0 && root.contains("kernels") && root.at("kernels").is_object()) {
        const json & kernels = root.at("kernels");
        const char * head = decode ? (verify ? "ver_head" : "dec_head") : "head";
        if (kernels.contains(head) && kernels.at(head).is_object() && kernels.at(head).contains("out")) {
            for (const auto & o : kernels.at(head).at("out")) {
                if (o.value("name", "") == "logits" && o.contains("shape") && o.at("shape").size() == 2) {
                    m.vocab = (int) o.at("shape").at(1).get<int64_t>();
                }
            }
        }
    }
    if (m.rotary == 0 && root.contains("kernels") && root.at("kernels").is_object()) {
        const json & kernels = root.at("kernels");
        const char * qsa = decode ? (verify ? "ver_qsa" : "dec_qsa") : "layer_qsa";
        if (kernels.contains(qsa) && kernels.at(qsa).is_object() && kernels.at(qsa).contains("in")) {
            for (const auto & in : kernels.at(qsa).at("in")) {
                if (in.value("name", "") == "q_cos" && in.contains("shape") && in.at("shape").size() == 2) {
                    m.rotary = (int) in.at("shape").at(1).get<int64_t>();
                }
            }
        }
    }
    if (m.layer_types.size() != (size_t) m.n_layers) {
        fail(section, "model.layers", "layer_types has " + std::to_string(m.layer_types.size()) +
                                      " entries, n_layers is " + std::to_string(m.n_layers));
    }
    if (m.hidden <= 0 || m.branches <= 0 || m.n_layers <= 0) {
        fail(section, "model", "hidden/branches/n_layers must all be positive");
    }
    if (m.index_compress_ratio <= 0 || m.rotary <= 0) {
        fail(section, "model", "rotary and index_compress_ratio must both be positive");
    }
    const std::vector<int64_t> want_residual = { group_rows, m.branches, m.hidden };
    if (p.residual_shape != want_residual) {
        fail(section, "residual.shape", "expected [rows," + std::to_string(m.branches) + "," +
                                       std::to_string(m.hidden) + "]");
    }
    require_scratch(p, p.residual_mid, "f32", section, { group_rows, m.branches, m.hidden });
    require_scratch(p, "mixed_attn", "bf16", section, { p.rows, m.hidden });
    require_scratch(p, "injection_attn", "bf16", section, { p.rows, m.branches });
    require_scratch(p, "mixed_ffn", "bf16", section, { group_rows, m.hidden });
    require_scratch(p, "injection_ffn", "bf16", section, { group_rows, m.branches });
    require_scratch(p, "moe_out", "bf16", section, { group_rows, m.hidden });
    require_scratch(p, "head_mixed", "bf16", section, { p.rows, m.hidden });
    if (p.layer_first) {
        require_scratch(p, "moe_scratch", "bf16", section, { m.branches, group_rows + 1, m.hidden });
    }

    const std::vector<call> want = expected_calls(m);
    if (p.calls.size() != want.size()) {
        fail(section, "calls", "schedule has " + std::to_string(p.calls.size()) + " entries, expected " +
                          std::to_string(want.size()));
    }
    for (size_t i = 0; i < want.size(); ++i) {
        if (p.calls[i].kernel != want[i].kernel || p.calls[i].layer != want[i].layer ||
            p.calls[i].index != want[i].index) {
            std::ostringstream ss;
            ss << "entry " << i << " is " << kernel_name(p.calls[i].kernel, decode, verify);
            if (p.calls[i].layer >= 0) {
                ss << " layer " << p.calls[i].layer << " index " << p.calls[i].index;
            }
            ss << ", expected " << kernel_name(want[i].kernel, decode, verify);
            if (want[i].layer >= 0) {
                ss << " layer " << want[i].layer << " index " << want[i].index;
            }
            fail(section, "calls", ss.str());
        }
    }

    if (!root.contains("kernels") || !root.at("kernels").is_object()) {
        fail(section, "", "manifest has no kernels object");
    }
    const std::array<const char *, 4> roles = verify
        ? std::array<const char *, 4>{ "ver_gdn", "ver_qsa", "ver_ple", "ver_head" }
        : decode
            ? std::array<const char *, 4>{ "dec_gdn", "dec_qsa", "dec_ple", "dec_head" }
            : std::array<const char *, 4>{ "layer_gdn", "layer_qsa", "ple", "head" };
    for (const char * role : roles) {
        if (!root.at("kernels").contains(role)) {
            if (p.layer_first && (!decode) && std::string(role) == "layer_gdn") {
                continue;  // v2 layer-first uses pre_gdn/pre_qsa instead
            }
            if (p.layer_first && (!decode) && std::string(role) == "layer_qsa") {
                continue;
            }
            if (decode && (!verify) && (root.at("kernels").contains("dec_loop40") || root.at("kernels").contains("dec_loop48")) &&
                (std::string(role) == "dec_gdn" || std::string(role) == "dec_qsa" || std::string(role) == "dec_ple")) {
                continue;
            }
            fail(section, "", std::string("manifest kernels has no ") + role);
        }
    }
    if (p.layer_first) {
        const std::array<const char *, 2> mixers = { "pre_gdn", "pre_qsa" };
        for (const char * role : mixers) {
            if (!root.at("kernels").contains(role)) {
                fail(section, "", std::string("manifest kernels has no ") + role);
            }
        }
        for (const moe_tier & t : p.moe_tiers) {
            if (!root.at("kernels").contains(t.role)) {
                fail(section, "", std::string("manifest kernels has no ") + t.role);
            }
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

plan parse_verify(const std::string & manifest_json) {
    return parse_plan(manifest_json, true, true);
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

namespace {

int tier_pages(const plan & p, const moe_tier & t) {
    if (t.rows <= 0 || t.rows % p.page_rows != 0) {
        throw std::invalid_argument("MoE tier " + t.role + " rows " + std::to_string(t.rows) +
                                    " are not whole pages of " + std::to_string(p.page_rows));
    }
    return t.rows / p.page_rows;
}

double tier_cost_ms(const plan & p, const moe_tier & t) {
    if (t.cost_ms > 0.0) {
        return t.cost_ms;
    }
    switch (t.rows) {
        case 256:  return 11.0;
        case 1024: return 15.0;
        case 2048: return 17.3;
        case 4096: return 30.7;
        default:   return 11.0 * (double) tier_pages(p, t);
    }
}

const moe_tier * best_tier(const plan & p, int pages, int valid_rows) {
    const moe_tier * best = nullptr;
    double best_cost = 0.0;
    for (const moe_tier & t : p.moe_tiers) {
        if (tier_pages(p, t) < pages || !tier_allows_rows(t, valid_rows)) {
            continue;
        }
        const double cost = tier_cost_ms(p, t);
        if (!best || cost < best_cost ||
            (cost == best_cost && tier_pages(p, t) > tier_pages(p, *best))) {
            best = &t;
            best_cost = cost;
        }
    }
    return best;
}

}  // namespace

bool tier_allows_rows(const moe_tier & tier, int valid_rows) {
    if (valid_rows <= 0 || valid_rows > tier.rows) {
        return false;
    }
    return tier.allowed_rows.empty() ||
        std::find(tier.allowed_rows.begin(), tier.allowed_rows.end(), valid_rows) !=
            tier.allowed_rows.end();
}

const moe_tier & moe_tier_for(const plan & p, int pages) {
    return moe_tier_for(p, pages, pages * p.page_rows);
}

const moe_tier & moe_tier_for(const plan & p, int pages, int valid_rows) {
    if (pages <= 0) {
        throw std::invalid_argument("moe_tier_for: pages must be positive");
    }
    const moe_tier * t = best_tier(p, pages, valid_rows);
    if (!t) {
        throw std::invalid_argument("moe_tier_for: no MoE tier accepts " +
                                    std::to_string(valid_rows) + " valid rows in " +
                                    std::to_string(pages) + " pages");
    }
    return *t;
}

std::string moe_role_for(const plan & p, int pages) {
    return moe_role_for(p, pages, pages * p.page_rows);
}

std::string moe_role_for(const plan & p, int pages, int valid_rows) {
    if (pages <= 0) {
        return std::string();
    }
    const moe_tier * t = best_tier(p, pages, valid_rows);
    return t ? t->role : std::string();
}

std::vector<prefill_group> plan_prefill_groups(const plan & p, int total_pages) {
    if (p.page_rows <= 0) {
        throw std::invalid_argument("plan_prefill_groups: page_rows must be positive");
    }
    return plan_prefill_groups(p, total_pages, (int64_t) total_pages * p.page_rows);
}

std::vector<prefill_group> plan_prefill_groups(const plan & p, int total_pages, int64_t total_rows) {
    if (!p.layer_first || p.page_rows <= 0 || p.moe_tiers.empty()) {
        throw std::invalid_argument("plan_prefill_groups: not a layer-first plan with MoE tiers");
    }
    if (total_pages <= 0) {
        throw std::invalid_argument("plan_prefill_groups: total_pages must be positive");
    }
    if (total_rows <= (int64_t) (total_pages - 1) * p.page_rows ||
        total_rows > (int64_t) total_pages * p.page_rows) {
        throw std::invalid_argument("plan_prefill_groups: total_rows is outside the pages");
    }

    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> best((size_t) total_pages + 1, inf);
    std::vector<int>    calls((size_t) total_pages + 1, std::numeric_limits<int>::max());
    std::vector<int>    choice((size_t) total_pages + 1, -1);
    std::vector<int>    covered((size_t) total_pages + 1, 0);
    best[0]  = 0.0;
    calls[0] = 0;

    for (int n = 1; n <= total_pages; ++n) {
        for (size_t ti = 0; ti < p.moe_tiers.size(); ++ti) {
            const moe_tier & t = p.moe_tiers[ti];
            const int cap = tier_pages(p, t);
            const int take = std::min(cap, n);
            const int64_t rows_before = (int64_t) (n - take) * p.page_rows;
            const int64_t available = total_rows - rows_before;
            const int valid_rows = (int) std::min<int64_t>((int64_t) take * p.page_rows, available);
            if (!tier_allows_rows(t, valid_rows)) {
                continue;
            }
            const double cost = best[(size_t) (n - take)] + tier_cost_ms(p, t);
            const int next_calls = calls[(size_t) (n - take)] + 1;
            const bool better = cost < best[(size_t) n] - 1e-9 ||
                (cost <= best[(size_t) n] + 1e-9 &&
                 (next_calls < calls[(size_t) n] ||
                  (next_calls == calls[(size_t) n] && take > covered[(size_t) n])));
            if (better) {
                best[(size_t) n]  = cost;
                calls[(size_t) n] = next_calls;
                choice[(size_t) n] = (int) ti;
                covered[(size_t) n] = take;
            }
        }
        if (choice[(size_t) n] < 0) {
            throw std::invalid_argument("plan_prefill_groups: no MoE tier covers " +
                                        std::to_string(n) + " pages");
        }
    }

    std::vector<prefill_group> groups;
    for (int left = total_pages; left > 0; left -= covered[(size_t) left]) {
        const int ti = choice[(size_t) left];
        if (ti < 0 || covered[(size_t) left] <= 0) {
            throw std::invalid_argument("plan_prefill_groups: broken dynamic-programming path");
        }
        prefill_group g;
        g.pages   = covered[(size_t) left];
        g.tier    = ti;
        g.cost_ms = tier_cost_ms(p, p.moe_tiers[(size_t) ti]);
        groups.push_back(g);
    }
    return groups;
}

std::vector<prefill_run> plan_prefill_runs(const plan & p, int64_t total_rows) {
    if (total_rows <= 0) {
        throw std::invalid_argument("plan_prefill_runs: total_rows must be positive");
    }
    if (total_rows > (int64_t) std::numeric_limits<int>::max() * p.page_rows) {
        throw std::invalid_argument("plan_prefill_runs: total_rows is too large");
    }
    const int total_pages = (int) ((total_rows + p.page_rows - 1) / p.page_rows);
    const std::vector<prefill_group> groups = plan_prefill_groups(p, total_pages, total_rows);
    std::vector<prefill_run> runs;
    runs.reserve(groups.size());
    int64_t used_rows = 0;
    int used_pages = 0;
    for (const prefill_group & g : groups) {
        prefill_run r;
        r.first_page = used_pages;
        r.pages      = g.pages;
        r.rows       = (int) std::min<int64_t>((int64_t) g.pages * p.page_rows, total_rows - used_rows);
        r.valid_last = r.rows - (g.pages - 1) * p.page_rows;
        r.tier       = g.tier;
        if (r.rows <= 0 || r.valid_last <= 0 || r.valid_last > p.page_rows) {
            throw std::invalid_argument("plan_prefill_runs: inconsistent group coverage");
        }
        runs.push_back(r);
        used_rows  += r.rows;
        used_pages += g.pages;
    }
    if (used_rows != total_rows || used_pages != total_pages) {
        throw std::invalid_argument("plan_prefill_runs: groups do not cover the batch");
    }
    return runs;
}

std::vector<int> logit_pages(const plan & p, int pages, const int32_t * out_rows, int rows) {
    if (!p.layer_first) {
        throw std::invalid_argument("logit_pages: plan is not layer-first");
    }
    if (pages <= 0 || pages > p.max_pages) {
        throw std::invalid_argument("logit_pages: pages outside [1, max_pages]");
    }
    const int capacity = pages * p.page_rows;
    if (rows <= 0 || rows > capacity || rows <= (pages - 1) * p.page_rows) {
        throw std::invalid_argument("logit_pages: group rows outside its pages");
    }
    std::vector<int> out;
    for (int page = 0; page < pages; ++page) {
        const int first = page * p.page_rows;
        const int count = std::min(p.page_rows, rows - first);
        bool needed = false;
        for (int r = 0; r < count && !needed; ++r) {
            needed = !out_rows || out_rows[first + r] >= 0;
        }
        if (needed) {
            out.push_back(page);
        }
    }
    return out;
}

std::vector<group_visit> layer_first_path(const plan & p, int pages) {
    if (!p.layer_first) {
        throw std::invalid_argument("layer_first_path: plan is not layer-first");
    }
    if (pages <= 0 || pages > p.max_pages) {
        throw std::invalid_argument("layer_first_path: pages outside [1, max_pages]");
    }
    if (moe_role_for(p, pages).empty()) {
        throw std::invalid_argument("layer_first_path: manifest has no MoE tier for " +
                                    std::to_string(pages) + " pages");
    }
    std::vector<group_visit> out;
    out.reserve(p.calls.size() * (size_t) pages + 48);
    int cur = 0, next = 1;
    auto push = [&](const call * step, bool moe, int layer, int page) {
        group_visit v;
        v.step    = step;
        v.moe     = moe;
        v.layer   = layer;
        v.page    = page;
        v.res_in  = cur;
        v.res_out = next;
        out.push_back(v);
    };
    for (const call & c : p.calls) {
        if (c.kernel == kind::gdn || c.kernel == kind::qsa) {
            for (int page = 0; page < pages; ++page) {
                push(&c, false, c.layer, page);
            }
            push(nullptr, true, c.layer, -1);
            std::swap(cur, next);
        } else if (c.kernel == kind::ple) {
            for (int page = 0; page < pages; ++page) {
                push(&c, false, -1, page);
            }
            std::swap(cur, next);
        } else if (c.kernel == kind::head) {
            const int first = p.head_pages == "last" ? pages - 1 : 0;
            for (int page = first; page < pages; ++page) {
                push(&c, false, -1, page);
            }
        }
    }
    return out;
}

}  // namespace qwen4exp_layers
}  // namespace axera

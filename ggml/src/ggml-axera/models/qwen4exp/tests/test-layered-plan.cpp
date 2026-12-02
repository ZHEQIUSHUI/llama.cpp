// x86 test for the Qwen3.8-Flash-Next layered prefill and decode schedules.
// It parses the same manifest sections as the Axera adapter and runs a fake
// residual path that tags each buffer with the step that wrote it.

#include "qwen4exp_layers.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace axera::qwen4exp_layers;

static std::string make_manifest(bool decode, bool complete = true, int bad_qsa = -1,
                                 bool bad_scratch = false) {
    const char * section = decode ? "decode_layers" : "prefill_layers";
    const char * gdn = decode ? "dec_gdn" : "layer_gdn";
    const char * qsa = decode ? "dec_qsa" : "layer_qsa";
    const char * ple = decode ? "dec_ple" : "ple";
    const char * head = decode ? "dec_head" : "head";
    const int rows = decode ? 1 : 256;

    std::ostringstream s;
    std::vector<std::string> calls;
    auto add_layer = [&](int layer) {
        std::ostringstream c;
        if (layer % 4 == 3) {
            int index = layer / 4;
            if (bad_qsa >= 0 && layer == 3) {
                index = bad_qsa;
            }
            c << R"({"kernel":")" << qsa << R"(","layer":)" << layer << R"(,"index":)" << index << "}";
        } else {
            c << R"({"kernel":")" << gdn << R"(","layer":)" << layer << R"(,"index":)" << layer - layer / 4 << "}";
        }
        calls.push_back(c.str());
    };
    add_layer(0);
    calls.push_back(std::string(R"({"kernel":")") + ple + R"("})");
    for (int layer = 1; layer < 48; ++layer) {
        if (!complete && layer == 47) {
            continue;
        }
        add_layer(layer);
    }
    calls.push_back(std::string(R"({"kernel":")") + head + R"("})");

    s << R"({"kernels":{")" << gdn << R"(":{},")" << qsa << R"(":{},")" << ple << R"(":{},")"
      << head << R"(":{}},")" << section << R"(":{)"
      << R"("version":1,"rows":)" << rows << R"(,"cores":4,)"
      << R"("residual":{"dtype":"f32","shape":[)" << rows
      << R"(,4,2560],"buffers":["res0","res1"],"mid":"res_mid"},)"
      << R"("scratch":{)"
      << R"("mixed_attn":{"dtype":"bf16","shape":[)" << rows << R"(,2560]},)"
      << R"("injection_attn":{"dtype":"bf16","shape":[)" << rows << R"(,4]},)"
      << R"("mixed_ffn":{"dtype":"bf16","shape":[)" << rows << R"(,2560]},)"
      << R"("injection_ffn":{"dtype":"bf16","shape":[)" << rows << R"(,4]},)"
      << R"("moe_out":{"dtype":"bf16","shape":[)" << rows << R"(,2560]},)"
      << R"("head_mixed":{"dtype":"bf16","shape":[)" << rows << R"(,2560]},)"
      << R"("res_mid":{"dtype":"f32","shape":)"
      << (bad_scratch ? (decode ? "[1,2560]" : "[256,2560]") : (decode ? "[1,4,2560]" : "[256,4,2560]"))
      << "}},"
      << R"("calls":[)";
    for (size_t i = 0; i < calls.size(); ++i) {
        s << (i ? "," : "") << calls[i];
    }
    s << "]}}";
    return s.str();
}

static void expect_throw(const std::string & what, const std::string & json, bool decode) {
    try {
        (void) (decode ? parse_decode(json) : parse_prefill(json));
    } catch (const std::invalid_argument &) {
        std::printf("reject ok: %s\n", what.c_str());
        return;
    }
    throw std::runtime_error(what + " was accepted");
}

static void check_plan(const plan & p, bool decode) {
    if (p.decode != decode || p.calls.size() != 50 ||
        p.residual_bytes != (size_t) p.rows * 4 * 2560 * sizeof(float)) {
        throw std::runtime_error("plan constants are wrong");
    }

    const std::vector<visit> path = execution_path(p);
    if (path.size() != 50) {
        throw std::runtime_error("execution path length is wrong");
    }
    if (path[0].step->kernel != kind::gdn || path[1].step->kernel != kind::ple ||
        path[2].step->kernel != kind::gdn || path[3].step->kernel != kind::gdn ||
        path[4].step->kernel != kind::qsa || path.back().step->kernel != kind::head) {
        throw std::runtime_error("call order is wrong");
    }

    std::vector<int> layers(48, 0);
    std::vector<int> gdn_state(36, 0);
    std::vector<int> qsa_state(12, 0);
    int ple_calls = 0;
    int head_calls = 0;
    int fixed[2] = { -1, -1 };
    int head_input = -1;
    for (size_t i = 0; i < path.size(); ++i) {
        const visit & v = path[i];
        if (v.residual) {
            if (v.res_in < 0 || v.res_in > 1 || v.res_out < 0 || v.res_out > 1 || v.res_in == v.res_out) {
                throw std::runtime_error("residual buffers alias");
            }
            fixed[v.res_out] = (int) i + 1;
        } else {
            head_input = fixed[v.res_in];
            ++head_calls;
        }
        if (v.step->kernel == kind::ple) {
            ++ple_calls;
        } else if (v.step->layer >= 0) {
            const int layer = v.step->layer;
            if (layer < 0 || layer >= 48 || layers[layer]++) {
                throw std::runtime_error("physical layer repeated or out of range");
            }
            const int phase = layer % 4;
            if (phase == 3) {
                if (v.step->kernel != kind::qsa || v.step->index != layer / 4) {
                    throw std::runtime_error("QSA layer/index mismatch");
                }
                if (v.step->index < 0 || v.step->index >= (int) qsa_state.size() || qsa_state[v.step->index]++) {
                    throw std::runtime_error("QSA state rows alias or are out of range");
                }
            } else if (v.step->kernel != kind::gdn || v.step->index != layer - layer / 4) {
                throw std::runtime_error("GDN layer/index mismatch");
            } else if (v.step->index < 0 || v.step->index >= (int) gdn_state.size() ||
                       gdn_state[v.step->index]++) {
                throw std::runtime_error("GDN state rows alias or are out of range");
            }
        }
    }
    if (ple_calls != 1 || head_calls != 1) {
        throw std::runtime_error("PLE or LM head is not called exactly once");
    }
    for (int used : gdn_state) {
        if (used != 1) {
            throw std::runtime_error("not all 36 GDN state rows are used once");
        }
    }
    for (int used : qsa_state) {
        if (used != 1) {
            throw std::runtime_error("not all 12 QSA state rows are used once");
        }
    }
    if (head_input != 49) {
        throw std::runtime_error("the LM head did not read the final residual exchange");
    }
}

int main(int argc, char ** argv) {
    if (argc > 1) {
        std::ifstream f(argv[1]);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const nlohmann::json root = nlohmann::json::parse(text);
        if (root.contains("prefill_layers")) {
            const plan p = parse_prefill(text);
            std::printf("ok: %s: %zu prefill calls\n", argv[1], p.calls.size());
        }
        if (root.contains("decode_layers")) {
            const plan p = parse_decode(text);
            std::printf("ok: %s: %zu decode calls\n", argv[1], p.calls.size());
        }
        return 0;
    }

    const plan prefill = parse_prefill(make_manifest(false));
    check_plan(prefill, false);
    const plan decode = parse_decode(make_manifest(true));
    check_plan(decode, true);

    expect_throw("incomplete prefill schedule", make_manifest(false, false), false);
    expect_throw("incomplete decode schedule", make_manifest(true, false), true);
    expect_throw("bad prefill QSA index", make_manifest(false, true, 2), false);
    expect_throw("bad decode QSA index", make_manifest(true, true, 2), true);
    expect_throw("bad prefill res_mid shape", make_manifest(false, true, -1, true), false);
    expect_throw("bad decode res_mid shape", make_manifest(true, true, -1, true), true);
    expect_throw("missing prefill_layers", R"({"kernels":{}})", false);
    expect_throw("missing decode_layers", R"({"kernels":{}})", true);
    expect_throw("decode section is not prefill", make_manifest(true), false);
    expect_throw("prefill section is not decode", make_manifest(false), true);

    std::printf("ok: prefill and decode each schedule 50 calls, 49 residual swaps, "
                "36 GDN + 12 QSA state rows\n");
    return 0;
}

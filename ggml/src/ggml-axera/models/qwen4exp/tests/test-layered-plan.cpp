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

static std::string model_config_json() {
    std::ostringstream s;
    s << R"({"hidden":2560,"branches":4,"vocab":248320,"rotary":32,"n_layers":48,"n_gdn":36,"n_qsa":12,"layer_types":[)";
    for (int layer = 0; layer < 48; ++layer) {
        if (layer) s << ",";
        s << R"(")" << (layer % 4 == 3 ? "full_attention" : "linear_attention") << R"(")";
    }
    s << R"(],"ple_layers":[1]})";
    return s.str();
}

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

    s << R"({"model_config":)" << model_config_json() << R"(,"kernels":{")" << gdn << R"(":{},")" << qsa << R"(":{},")" << ple << R"(":{},")"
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


static std::string make_layer_first_manifest(int pages, bool tail_prefill = false) {
    const int group = pages * 256;
    std::ostringstream s;
    s << R"({"model_config":)" << model_config_json() << R"(,"kernels":{)";
    for (const char * name : { "pre_gdn", "pre_qsa", "pre_moe_256", "pre_moe_1024",
                               "pre_moe_4096", "layer_gdn", "layer_qsa", "ple", "head" }) {
        s << R"(")" << name << R"(":{},)";
    }
    s.seekp(-1, std::ios_base::cur);
    s << "}," << R"("prefill_layers":{)"
      << R"("version":2,"rows":256,"cores":4,"page_rows":256,)"
      << R"("max_pages":)" << pages << ","
      << R"("head_pages":"last",)"
      << (tail_prefill ? R"("tail_prefill":true,)" : "")
      << R"("moe":[{)"
      << R"("pages":)" << pages << R"(,"kernel":"pre_moe_)" << group
      << R"(","allowed_rows":[)" << group << R"(]}],)"
      << R"("residual":{"dtype":"f32","shape":[)" << group
      << R"(,4,2560],"buffers":["res0","res1"],"mid":"res_mid"},)"
      << R"("scratch":{)"
      << R"("mixed_attn":{"dtype":"bf16","shape":[256,2560]},)"
      << R"("injection_attn":{"dtype":"bf16","shape":[256,4]},)"
      << R"("mixed_ffn":{"dtype":"bf16","shape":[)" << group << R"(,2560]},)"
      << R"("injection_ffn":{"dtype":"bf16","shape":[)" << group << R"(,4]},)"
      << R"("moe_out":{"dtype":"bf16","shape":[)" << group << R"(,2560]},)"
      << R"("head_mixed":{"dtype":"bf16","shape":[256,2560]},)"
      << R"("res_mid":{"dtype":"f32","shape":[)" << group << R"(,4,2560]},)"
      << R"("moe_scratch":{"dtype":"bf16","shape":[4,)" << group + 1 << R"(,2560]})";
    s << R"(},"calls":[)";

    std::vector<std::string> calls;
    calls.push_back("{\"kernel\":\"layer_gdn\",\"layer\":0,\"index\":0}");
    calls.push_back("{\"kernel\":\"ple\"}");
    for (int layer = 1; layer < 48; ++layer) {
        std::ostringstream c;
        if (layer % 4 == 3) {
            c << R"({"kernel":"layer_qsa","layer":)" << layer << R"(,"index":)" << layer / 4 << "}";
        } else {
            c << R"({"kernel":"layer_gdn","layer":)" << layer << R"(,"index":)" << layer - layer / 4 << "}";
        }
        calls.push_back(c.str());
    }
    calls.push_back("{\"kernel\":\"head\"}");
    for (size_t i = 0; i < calls.size(); ++i) {
        s << (i ? "," : "") << calls[i];
    }
    s << "]}}";
    return s.str();
}

static void check_prefill_policy() {
    plan p;
    p.layer_first = true;
    p.page_rows = 256;
    p.max_pages = 8;
    p.moe_tiers = {
        { 256,  "pre_moe_256",  11.0, { 256 } },
        { 1024, "pre_moe_1024", 15.0, { 1024 } },
        { 2048, "pre_moe_2048", 17.3, {} },
    };

    auto groups = [&](int pages) { return plan_prefill_groups(p, pages); };
    auto shape = [](const std::vector<prefill_group> & g) {
        std::string s;
        for (const prefill_group & x : g) s += (s.empty() ? "" : "+") + std::to_string(x.pages);
        return s;
    };
    if (shape(groups(1)) != "1" || p.moe_tiers[(size_t) groups(1)[0].tier].role != "pre_moe_256") {
        throw std::runtime_error("one page did not use the full 256-row MoE tier");
    }
    if (shape(groups(2)) != "2" || p.moe_tiers[(size_t) groups(2)[0].tier].role != "pre_moe_2048") {
        throw std::runtime_error("two pages used an exact-fill tier with padding");
    }
    if (shape(groups(3)) != "3" || p.moe_tiers[(size_t) groups(3)[0].tier].role != "pre_moe_2048") {
        throw std::runtime_error("three pages did not fall around the exact-fill 1024 tier");
    }
    if (shape(groups(4)) != "4" || p.moe_tiers[(size_t) groups(4)[0].tier].role != "pre_moe_1024") {
        throw std::runtime_error("four pages did not use the full 1024-row MoE tier");
    }
    if (shape(groups(6)) != "6" || p.moe_tiers[(size_t) groups(6)[0].tier].role != "pre_moe_2048") {
        throw std::runtime_error("six pages did not merge into one 2048-row MoE call");
    }
    if (shape(groups(13)) != "8+5" ||
        p.moe_tiers[(size_t) groups(13)[0].tier].role != "pre_moe_2048" ||
        p.moe_tiers[(size_t) groups(13)[1].tier].role != "pre_moe_2048") {
        throw std::runtime_error("thirteen pages did not use two 2048-row MoE calls");
    }
    if (shape(groups(17)) != "8+8+1") {
        throw std::runtime_error("seventeen pages have the wrong minimal MoE split");
    }

    const std::vector<prefill_run> tail = plan_prefill_runs(p, 3 * 256 + 47);
    if (tail.size() != 1 || tail[0].pages != 4 || tail[0].rows != 3 * 256 + 47 ||
        tail[0].valid_last != 47 || p.moe_tiers[(size_t) tail[0].tier].role != "pre_moe_2048") {
        throw std::runtime_error("short tail did not stay in its page-sized prefill run");
    }
    const std::vector<prefill_run> exact768 = plan_prefill_runs(p, 3 * 256);
    if (exact768.size() != 1 || exact768[0].pages != 3 || exact768[0].rows != 768 ||
        exact768[0].valid_last != 256 ||
        p.moe_tiers[(size_t) exact768[0].tier].role != "pre_moe_2048") {
        throw std::runtime_error("768 rows did not avoid the exact-fill 1024 tier");
    }
    const std::vector<prefill_run> exact1024 = plan_prefill_runs(p, 4 * 256);
    if (exact1024.size() != 1 || exact1024[0].pages != 4 || exact1024[0].rows != 1024 ||
        exact1024[0].valid_last != 256 ||
        p.moe_tiers[(size_t) exact1024[0].tier].role != "pre_moe_1024") {
        throw std::runtime_error("1024 rows did not use the full 1024-row tier");
    }
    const std::vector<prefill_run> tail255 = plan_prefill_runs(p, 6 * 256 + 255);
    if (tail255.size() != 1 || tail255[0].pages != 7 || tail255[0].valid_last != 255) {
        throw std::runtime_error("255-row tail lost its valid-row count");
    }
    const std::vector<prefill_run> p3908_tail = plan_prefill_runs(p, 7 * 256 + 68);
    if (p3908_tail.size() != 1 || p3908_tail[0].pages != 8 || p3908_tail[0].rows != 1860 ||
        p3908_tail[0].valid_last != 68 ||
        p.moe_tiers[(size_t) p3908_tail[0].tier].role != "pre_moe_2048") {
        throw std::runtime_error("68-row tail was not merged into the preceding 2048-page group");
    }
    const std::vector<prefill_run> p1963_tail = plan_prefill_runs(p, 7 * 256 + 171);
    if (p1963_tail.size() != 1 || p1963_tail[0].pages != 8 || p1963_tail[0].rows != 1963 ||
        p1963_tail[0].valid_last != 171 ||
        p.moe_tiers[(size_t) p1963_tail[0].tier].role != "pre_moe_2048") {
        throw std::runtime_error("171-row tail was not merged into the preceding 2048-page group");
    }

    plan expensive;
    expensive.layer_first = true;
    expensive.page_rows = 256;
    expensive.max_pages = 8;
    expensive.moe_tiers = {
        { 256,  "pre_moe_256",  1.0, { 256 } },
        { 1024, "pre_moe_1024", 2.0, { 1024 } },
        { 2048, "pre_moe_2048", 100.0, {} },
    };
    if (shape(plan_prefill_groups(expensive, 13)) != "4+4+4+1") {
        throw std::runtime_error("manifest cost_ms did not change the MoE split");
    }
}

static void check_layer_first(const std::string & text, int pages) {
    const plan p = parse_prefill(text);
    if (!p.layer_first || p.max_pages != pages || p.page_rows != 256) {
        throw std::runtime_error("layer-first plan constants are wrong");
    }
    if (moe_role_for(p, pages) != "pre_moe_" + std::to_string(pages * 256)) {
        throw std::runtime_error("layer-first MoE role is wrong");
    }
    if (!moe_role_for(p, pages + 1).empty()) {
        throw std::runtime_error("unexpected MoE role for a group larger than every tier");
    }
    if (pages > 1 && !moe_role_for(p, 1).empty()) {
        throw std::runtime_error("an exact-fill MoE tier covered a smaller group");
    }
    const std::vector<group_visit> path = layer_first_path(p, pages);
    const size_t want = (size_t) (48 * pages + 48 + pages + 1);
    if (path.size() != want) {
        throw std::runtime_error("layer-first path length is wrong");
    }
    int cur = 0, next = 1;
    size_t at = 0;
    for (int layer = 0; layer < 48; ++layer) {
        for (int page = 0; page < pages; ++page) {
            const group_visit & v = path[at++];
            if (v.moe || v.page != page || v.layer != layer || v.res_in != cur || v.res_out != next ||
                v.step->layer != layer || v.step->kernel != (layer % 4 == 3 ? kind::qsa : kind::gdn)) {
                throw std::runtime_error("mixer step order/buffer is wrong");
            }
        }
        const group_visit & m = path[at++];
        if (!m.moe || m.step != nullptr || m.layer != layer || m.res_out != next || m.page != -1) {
            throw std::runtime_error("MoE step order/buffer is wrong");
        }
        std::swap(cur, next);
        if (layer == 0) {
            for (int page = 0; page < pages; ++page) {
                const group_visit & v = path[at++];
                if (v.moe || v.page != page || v.step->kernel != kind::ple || v.res_in != cur ||
                    v.res_out != next) {
                    throw std::runtime_error("PLE step order/buffer is wrong");
                }
            }
            std::swap(cur, next);
        }
    }
    const group_visit & h = path[at++];
    if (at != path.size() || h.moe || h.step->kernel != kind::head || h.page != pages - 1 ||
        h.res_in != cur) {
        throw std::runtime_error("head step order/buffer is wrong");
    }
    try {
        (void) layer_first_path(p, pages + 1);
        throw std::runtime_error("layer_first_path accepted more pages than max_pages");
    } catch (const std::invalid_argument &) {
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

    check_layer_first(make_layer_first_manifest(1), 1);
    check_layer_first(make_layer_first_manifest(4), 4);
    check_layer_first(make_layer_first_manifest(16), 16);
    if (!parse_prefill(make_layer_first_manifest(4, true)).tail_prefill) {
        throw std::runtime_error("tail_prefill contract was not parsed");
    }
    check_prefill_policy();
    std::printf("ok: layer-first 1/4/16 pages: mixer pages in order, then one MoE per layer, "
                "PLE after layer 0, head on the last page\n");
    std::printf("ok: capacity MoE tiers: 3->2048, 4->1024, 6->2048, 13->2048+2048, tails keep valid rows\n");

    std::printf("ok: prefill and decode each schedule 50 calls, 49 residual swaps, "
                "36 GDN + 12 QSA state rows\n");
    return 0;
}

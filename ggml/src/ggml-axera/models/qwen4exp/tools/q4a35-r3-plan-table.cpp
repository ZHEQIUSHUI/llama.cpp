// x86 dry-run table for the layer-first prefill scheduler.  This links the
// production qwen4exp_layers planner, so the rows below are exactly the runs
// qwen4exp::run_layered_prefill() will issue for a real manifest.

#include "qwen4exp_layers.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

using namespace axera::qwen4exp_layers;

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s manifest.json\n", argv[0]);
        return 2;
    }
    try {
        std::ifstream f(argv[1]);
        if (!f.good()) {
            std::fprintf(stderr, "cannot read %s\n", argv[1]);
            return 2;
        }
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const plan p = parse_prefill(text);
        if (!p.layer_first) {
            throw std::runtime_error("manifest is not layer-first");
        }
        int mixer_calls = 0;
        for (const call & c : p.calls) {
            if (c.kernel == kind::gdn || c.kernel == kind::qsa) {
                ++mixer_calls;
            }
        }
        const size_t page_res = (size_t) p.page_rows * p.model.branches * p.model.hidden * sizeof(float);
        std::printf("manifest\t%s\n", argv[1]);
        std::printf("model\thidden=%d\tbranches=%d\tmixers=%d\tmax_pages=%d\ttail_prefill=%s\n",
                    p.model.hidden, p.model.branches, mixer_calls, p.max_pages,
                    p.tail_prefill ? "true" : "false");
        std::printf("tiers");
        for (const moe_tier & t : p.moe_tiers) {
            std::printf("\t%s/%d", t.role.c_str(), t.rows);
        }
        std::printf("\n");
        std::printf("pages\ttail\ttotal_rows\truns\trun\tfirst_page\trun_pages\tvalid_rows\tvalid_last\t"
                    "moe_role\tcapacity_rows\tcapacity_pages\tmixer_res_first_off\tmixer_res_last_off\t"
                    "moe_res_mid_off\tmoe_calls_per_layer\tmoe_calls_total\n");

        const int tails[] = { 0, 1, 47, 255 };
        for (int pages = 1; pages <= 17; ++pages) {
            for (int tail : tails) {
                const int64_t rows = (int64_t) pages * p.page_rows + tail;
                const std::vector<prefill_run> runs = plan_prefill_runs(p, rows);
                const int moe_per_layer = (int) runs.size();
                const int moe_total = moe_per_layer * mixer_calls;
                for (size_t i = 0; i < runs.size(); ++i) {
                    const prefill_run & r = runs[i];
                    const moe_tier & tier = p.moe_tiers.at((size_t) r.tier);
                    const size_t first_res = 0;
                    const size_t last_res = (size_t) (r.pages - 1) * page_res;
                    std::printf("%d\t%d\t%lld\t%zu\t%zu\t%d\t%d\t%d\t%d\t%s\t%d\t%d\t%zu\t%zu\t0\t%d\t%d\n",
                                pages, tail, (long long) rows, runs.size(), i, r.first_page, r.pages,
                                r.rows, r.valid_last, tier.role.c_str(), tier.rows,
                                tier.rows / p.page_rows, first_res, last_res, moe_per_layer, moe_total);
                }
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

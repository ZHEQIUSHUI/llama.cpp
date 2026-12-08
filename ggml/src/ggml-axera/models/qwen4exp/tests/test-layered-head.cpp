// x86 test for layer-first logits publication.  Two physical layers and two
// 256-row pages stand in for the NPU kernels with plain CPU arithmetic: each
// mixer and MoE adds a distinct value to every row of its page/group.  The
// scheduler is the production layer_first_path; the head-page choice is the
// production logit_pages.  A caller that asks for both pages must get both,
// even though the manifest says head_pages=last.  This catches the R18-H
// perplexity failure without a board or real weights.

#include "qwen4exp_layers.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace axera::qwen4exp_layers;

static constexpr int PAGE_ROWS = 256;
static constexpr int HIDDEN = 1;

static void expect(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

static std::vector<float> run_fake_group(const plan & p, int pages, const std::vector<float> & seed,
                                         const int32_t * out_rows) {
    std::vector<float> res[2];
    for (auto & r : res) {
        r.assign((size_t) pages * PAGE_ROWS * HIDDEN, std::numeric_limits<float>::quiet_NaN());
    }
    res[0] = seed;
    std::vector<float> mid((size_t) pages * PAGE_ROWS * HIDDEN,
                           std::numeric_limits<float>::quiet_NaN());

    std::vector<float> published((size_t) pages * PAGE_ROWS, std::numeric_limits<float>::quiet_NaN());
    const std::vector<group_visit> path = layer_first_path(p, pages);

    const call * head_call = nullptr;
    int head_res_in = -1;
    for (const group_visit & v : path) {
        if (!v.moe && v.step->kernel == kind::head) {
            if (!head_call) {
                head_call = v.step;
                head_res_in = v.res_in;
            }
            continue;
        }
        if (v.moe) {
            const size_t n = (size_t) pages * PAGE_ROWS * HIDDEN;
            for (size_t i = 0; i < n; ++i) {
                res[v.res_out][i] = mid[i] + (float) (v.layer + 1);
            }
            continue;
        }
        const size_t off = (size_t) v.page * PAGE_ROWS * HIDDEN;
        for (int r = 0; r < PAGE_ROWS; ++r) {
            mid[off + r] = res[v.res_in][off + r] + (float) (v.step->layer * 10 + 10);
        }
    }

    const std::vector<int> head_pages = logit_pages(p, pages, out_rows, pages * PAGE_ROWS);
    expect(!head_pages.empty(), "no head page selected");
    expect(head_call && head_res_in >= 0, "no head call in path");
    for (int page : head_pages) {
        const size_t off = (size_t) page * PAGE_ROWS;
        for (int r = 0; r < PAGE_ROWS; ++r) {
            const int row = (int) off + r;
            if (!out_rows || out_rows[row] >= 0) {
                published[row] = res[head_res_in][row];
            }
        }
    }
    return published;
}

int main() {
    plan p;
    p.layer_first = true;
    p.page_rows = PAGE_ROWS;
    p.max_pages = 2;
    p.head_pages = "last";
    p.moe_tiers = { { 2 * PAGE_ROWS, "pre_moe_512", 0.0, {} } };
    p.calls = {
        { kind::gdn, 0, 0 },
        { kind::gdn, 1, 1 },
        { kind::head, -1, -1 },
    };

    std::vector<float> seed((size_t) 2 * PAGE_ROWS * HIDDEN);
    for (int r = 0; r < 2 * PAGE_ROWS; ++r) {
        seed[r] = 1000.0f + (float) r;
    }

    std::vector<int32_t> both((size_t) 2 * PAGE_ROWS);
    for (size_t r = 0; r < both.size(); ++r) {
        both[r] = (int32_t) r;
    }
    const std::vector<int> pages_both = logit_pages(p, 2, both.data(), 2 * PAGE_ROWS);
    expect(pages_both == std::vector<int>({ 0, 1 }), "both-page request did not select both pages");

    std::vector<int32_t> last_only((size_t) 2 * PAGE_ROWS, -1);
    for (int r = PAGE_ROWS; r < 2 * PAGE_ROWS; ++r) {
        last_only[r] = r - PAGE_ROWS;
    }
    const std::vector<int> pages_last = logit_pages(p, 2, last_only.data(), 2 * PAGE_ROWS);
    expect(pages_last == std::vector<int>({ 1 }), "last-page-only request selected the wrong pages");

    const std::vector<float> got = run_fake_group(p, 2, seed, both.data());
    for (int r = 0; r < 2 * PAGE_ROWS; ++r) {
        // layer 0 mixer +10, its MoE +1; layer 1 mixer +20, its MoE +2.
        const float want = seed[r] + 33.0f;
        if (!(std::fabs(got[r] - want) < 1e-4f)) {
            std::fprintf(stderr, "row %d got %.9g want %.9g\n", r, (double) got[r], (double) want);
            expect(false, "requested row was not published from its own page");
        }
    }

    plan one = p;
    one.max_pages = 1;
    one.moe_tiers = { { PAGE_ROWS, "pre_moe_256", 0.0, {} } };
    std::vector<int32_t> one_rows(PAGE_ROWS);
    for (int r = 0; r < PAGE_ROWS; ++r) {
        one_rows[r] = r;
    }
    const std::vector<float> one_got = run_fake_group(one, 1, std::vector<float>(seed.begin(), seed.begin() + PAGE_ROWS),
                                                      one_rows.data());
    for (int r = 0; r < PAGE_ROWS; ++r) {
        expect(std::fabs(one_got[r] - (seed[r] + 33.0f)) < 1e-4f, "one-page group differs");
    }

    std::printf("ok: layer-first logits select and publish every requested page (2 layers x 2 pages)\n");
    return 0;
}

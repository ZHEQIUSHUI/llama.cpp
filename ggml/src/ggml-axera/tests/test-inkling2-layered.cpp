// Host-only test of the layered Inkling-2 prefill schedule (no board, no BSP, no kernel).
//
// It compiles the same header the adapter uses.  It checks the app table, the KV cell mapping, the
// MoE page grouping (the only legal accumulation: pages of one app, never across apps), and then
// simulates one page group's call order with buffer ping-pong and the pass-1/2 snapshots.
#include "../models/inkling2/inkling2_schedule.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace axera::inkling2_sched;

static int failures = 0;

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                            \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

static void test_app_table() {
    // 0..5 layers 0..5; three 12-app passes over 6..17; 18..23.
    for (int a = 0; a < SLOTS; ++a) {
        const app_info i = get_app(a);
        CHECK(i.layer == MODULES[a]);
        CHECK(i.slot == SLOT_OF[a]);
        if (a < 6) {
            CHECK(i.layer == a && i.pass == 0);
        } else if (a < 42) {
            const int p = (a - 6) / 12;
            CHECK(i.pass == p);
            CHECK(i.layer == 6 + (a - 6) % 12);
            if (p > 0) CHECK(i.use_messages);
        } else {
            CHECK(i.layer == 18 + (a - 42) && i.pass == 0 && !i.use_messages);
        }
        CHECK(i.boundary == (a % 6 == 0));
        CHECK(i.has_attn == (a != 0));
        CHECK(i.full == (i.layer == 5 || i.layer == 11 || i.layer == 17 || i.layer == 23));
        CHECK(i.save_pre == (a == 5));
        CHECK(i.save_prev == (a == 17 || a == 29));
        CHECK(i.restore_pre == (a == 18 || a == 30));
    }
    // The loop passes restart from the app-5 hidden/blocks but take messages from 17/29.
    CHECK(get_app(18).prev_base == 17);
    CHECK(get_app(29).prev_base == 17);
    CHECK(get_app(30).prev_base == 29);
    CHECK(get_app(41).prev_base == 29);
    // The boundary apps are exactly the 8 block slots (MAX_BLOCKS).
    int blocks = 0;
    for (int a = 0; a < SLOTS; ++a) blocks += get_app(a).boundary ? 1 : 0;
    CHECK(blocks == 8);
    // The slot is unique per app.
    for (int a = 0; a < SLOTS; ++a)
        for (int b = a + 1; b < SLOTS; ++b) CHECK(SLOT_OF[a] != SLOT_OF[b]);
}

static void test_kv_cells() {
    // Global layers: cell j is absolute position j.
    CHECK(cell_pos(0, 0, true, 1024, 2048) == -1);
    CHECK(cell_pos(0, 1, true, 1024, 2048) == 0);
    CHECK(cell_pos(7, 8, true, 1024, 2048) == 7);
    CHECK(cell_pos(8, 8, true, 1024, 2048) == -1);

    // Local layers: ring of CL=1024; before the first call every cell is empty.
    for (int64_t j = 0; j < 1024; ++j) CHECK(cell_pos(j, 0, false, 1024, 2048) == -1);
    // Before a call at base, cell j holds the newest p < base with p % 1024 == j.
    CHECK(cell_pos(0, 1, false, 1024, 2048) == 0);
    CHECK(cell_pos(0, 1024, false, 1024, 2048) == 0);
    CHECK(cell_pos(1, 1024, false, 1024, 2048) == 1);
    CHECK(cell_pos(0, 1280, false, 1024, 2048) == 1024);
    CHECK(cell_pos(255, 1280, false, 1024, 2048) == 1279);
    CHECK(cell_pos(256, 1280, false, 1024, 2048) == 256);
    CHECK(cell_pos(1023, 1280, false, 1024, 2048) == 1023);

    // The sliding window really holds the last 1024 positions before base: for a page at `base`,
    // cell j is in the window iff 0 < dist < 1024.
    for (int64_t base = 1024; base <= 4096; base += 256) {
        int live = 0;
        for (int64_t j = 0; j < 1024; ++j) {
            const int64_t p = cell_pos(j, base, false, 1024, 2048);
            CHECK(p >= 0 && p < base);
            CHECK(p % 1024 == j);
            const int64_t dist = base - p;
            if (dist < 1024) ++live;
        }
        CHECK(live == 1023);  // cell j == base % 1024 holds the current position only after install
    }
}

static std::vector<group_plan> plan(int pages, int64_t n0, int ctx, const std::vector<int> & rows, int max_pages) {
    return plan_groups(pages, n0, ctx, 256, rows, max_pages);
}

static void test_moe_grouping() {
    const std::vector<int> rows = {256, 1024, 4096};

    // C=2048: two 1024-row MoE calls for 8 pages; R=4096 must never be selected.
    {
        const auto g = plan(8, 0, 2048, rows, 16);
        CHECK(g.size() == 2);
        int total = 0;
        for (const auto & p : g) {
            CHECK(p.rows == 1024 && p.pages == 4);
            CHECK(p.rows % 256 == 0);
            total += p.pages;
        }
        CHECK(total == 8);
    }
    // Pages are grouped only within one app's call, so one group is never split across apps; the
    // adapter calls plan_groups once per (app, span), and this is the 48-app page-major schedule.
    // A short span falls back to the 256-row variant rather than padding to 1024.
    {
        const auto g = plan(3, 0, 2048, rows, 16);
        CHECK(g.size() == 3);
        for (const auto & p : g) CHECK(p.rows == 256 && p.pages == 1);
    }
    // 5 pages: one 1024-row group then one 256-row group.
    {
        const auto g = plan(5, 0, 2048, rows, 16);
        CHECK(g.size() == 2);
        CHECK(g[0].rows == 1024 && g[0].pages == 4 && g[0].start_page == 0);
        CHECK(g[1].rows == 256 && g[1].pages == 1 && g[1].start_page == 4);
    }
    // C=4096 and 16 pages: one 4096-row MoE call, weights read once per expert.
    {
        const auto g = plan(16, 0, 4096, rows, 16);
        CHECK(g.size() == 1);
        CHECK(g[0].rows == 4096 && g[0].pages == 16);
    }
    // C=2048 near the end of the context: base 1024 leaves room for exactly 4 pages.
    {
        const auto g = plan(4, 1024, 2048, rows, 16);
        int total = 0;
        for (const auto & p : g) total += p.pages;
        CHECK(total == 4);
        for (const auto & p : g) CHECK(p.rows / 256 <= 4);
    }
    // 8 pages from base 1024 do not fit a 2048-cell context.
    CHECK(plan(8, 1024, 2048, rows, 16).empty());
    // Context too small for any page: the plan is empty and the adapter reports the overflow.
    {
        const auto g = plan(1, 2048, 2048, rows, 16);
        CHECK(g.empty());
    }
    // A manifest without a 256-row MOE cannot place a 1-page span.
    {
        const std::vector<int> only4096 = {4096};
        const auto g = plan(1, 0, 2048, only4096, 16);
        CHECK(g.empty());
    }
}

// One page group, exactly as run_layered_group calls it.  `ev` records the NPU call order;
// `cur`/`next` model the hidden/block ping-pong; the snapshots model app 5 / 17 / 29.
static void test_call_order(int pages) {
    std::vector<std::string> ev;
    int hid_cur = 0, hid_next = 1, blk_cur = 0, blk_next = 1;
    int hid[2] = {0, 1};
    int pre_hid = -1, pre_blk = -1, pre_count = 0;
    int prev_hid = -1, prev_count = 0;
    int count = 0, pre_saved = 0, prev_saved = 0, pre_saved_restores = 0;

    for (int app = 0; app < SLOTS; ++app) {
        const app_info ai = get_app(app);
        if (ai.restore_pre) {
            hid[hid_cur] = pre_hid;
            CHECK(pre_count >= 0);
            count = pre_count;
            ++pre_saved_restores;
        }
        for (int p = 0; p < pages; ++p) {
            ev.push_back("attn:" + std::to_string(app) + ":" + std::to_string(p));
            // attn writes residual/moe_in/new_kv/blocks_out; blocks_out is on the next buffer.
            CHECK(hid[hid_cur] >= 0);
        }
        ev.push_back("moe:" + std::to_string(app));
        // MoE runs after every page of this app and before every post of this app: never across apps.
        CHECK(ev.size() >= (size_t) pages + 1);
        for (int p = 0; p < pages; ++p) {
            ev.push_back("post:" + std::to_string(app) + ":" + std::to_string(p));
            hid[hid_next] = hid[hid_cur] + 1;
        }
        std::swap(hid_cur, hid_next);
        std::swap(blk_cur, blk_next);
        if (ai.boundary) ++count;
        if (ai.save_pre) {
            pre_hid = hid[hid_cur];
            pre_blk = blk_cur;
            pre_count = count;
            ++pre_saved;
        } else if (ai.save_prev) {
            prev_hid = hid[hid_cur];
            prev_count = 1;
            ++prev_saved;
        }
    }
    CHECK(pre_saved == 1);
    CHECK(prev_saved == 2);
    CHECK(pre_saved_restores == 2);
    // Same as tools/cpu_prefill_full_ref.py: app-5 snapshot (1 block) + app 18/30/42 (4 total).
    CHECK(count == 4);

    // Order inside every app: pages attn, one moe, pages post.
    size_t i = 0;
    for (int app = 0; app < SLOTS; ++app) {
        for (int p = 0; p < pages; ++p) CHECK(ev[i++] == "attn:" + std::to_string(app) + ":" + std::to_string(p));
        CHECK(ev[i++] == "moe:" + std::to_string(app));
        for (int p = 0; p < pages; ++p) CHECK(ev[i++] == "post:" + std::to_string(app) + ":" + std::to_string(p));
    }
    CHECK(i == ev.size());
    // 3 calls per page per app plus one MoE call per app.
    CHECK(ev.size() == (size_t) SLOTS * (2 * pages + 1));
    (void) pre_blk;
    (void) prev_hid;
    (void) prev_count;
}

// ABI v2.0: every app selects one of the four front roles from full_layer x use_messages.
static void test_attn_roles() {
    int n[4] = {0, 0, 0, 0};
    for (int app = 0; app < SLOTS; ++app) {
        const app_info ai = get_app(app);
        const std::string k = attn_role_key(ai.full, ai.use_messages);
        CHECK(k == attn_role_key(app));
        if (k == "l") ++n[0];
        else if (k == "lm") ++n[1];
        else if (k == "g") ++n[2];
        else if (k == "gm") ++n[3];
        else CHECK(false);
    }
    // apps 0..47 split: local 20+20, global 4+4.
    CHECK(n[0] == 20 && n[1] == 20 && n[2] == 4 && n[3] == 4);
    CHECK(std::string(attn_role_key(0)) == "l");
    CHECK(std::string(attn_role_key(5)) == "g");
    CHECK(std::string(attn_role_key(11)) == "g");
    CHECK(std::string(attn_role_key(18)) == "lm");
    CHECK(std::string(attn_role_key(23)) == "gm");   // layer 11, pass 1
    CHECK(std::string(attn_role_key(29)) == "gm");
    CHECK(std::string(attn_role_key(35)) == "gm");   // layer 17, pass 2
    CHECK(std::string(attn_role_key(41)) == "gm");
    CHECK(std::string(attn_role_key(42)) == "l");
    CHECK(std::string(attn_role_key(47)) == "g");
}

// v2.0 KV: [cells,NKV,HD] is a view at the app's KV rank inside the 40-local / 8-global slot bank.
static void test_v2_kv_views() {
    bool local[KV_SLOTS_LOCAL] = {};
    bool global[KV_SLOTS_GLOBAL] = {};
    for (int app = 0; app < SLOTS; ++app) {
        const app_info ai = get_app(app);
        const int cells = ai.full ? 2048 : 1024;
        const int slots = kv_slots(ai.full);
        const int idx = kv_index(app);
        CHECK(idx >= 0 && idx < slots);
        if (ai.full) global[idx] = true;
        else local[idx] = true;
        const size_t slot = (size_t) cells * 8 * 128 * sizeof(uint16_t);
        const size_t off = kv_slot_offset(app, cells, 8, 128, sizeof(uint16_t));
        CHECK(off == (size_t) idx * slot);
        CHECK(off + slot <= (size_t) slots * slot);
        // A single-layer weight view at physical layer u is in bounds of the 24-layer bank; the
        // generator test checks the actual per-pack sizes.
        const int layer = MODULES[app];
        CHECK(layer >= 0 && layer < LAYERS);
        CHECK((size_t) (layer + 1) <= (size_t) LAYERS);
    }
    for (bool b : local) CHECK(b);
    for (bool b : global) CHECK(b);
}

// v3 MoE declares an output-only moe_scratch; one buffer sized for the widest variant is reused.
static void test_moe_scratch() {
    const size_t page = (size_t) 256 * 2304 * sizeof(uint16_t);
    const size_t s256 = (size_t) 4 * (256 + 1) * 2304 * sizeof(uint16_t);
    const size_t s1024 = (size_t) 4 * (1024 + 1) * 2304 * sizeof(uint16_t);
    const size_t s4096 = (size_t) 4 * (4096 + 1) * 2304 * sizeof(uint16_t);
    CHECK(s256 == (size_t) 4 * 257 * 2304 * 2);
    auto v2 = moe_scratch_plan_for({{"moe_out", page}});
    CHECK(!v2.present && v2.bytes == 0);
    auto v3 = moe_scratch_plan_for({{"moe_out", 4 * page}, {"moe_scratch", s1024},
                                    {"moe_out", 16 * page}, {"moe_scratch", s4096}});
    CHECK(v3.present && v3.bytes == s4096);
    auto only = moe_scratch_plan_for({{"moe_out", page}, {"moe_scratch", s256}});
    CHECK(only.present && only.bytes == s256);
    // Every declared size fits the one buffer.
    CHECK(s256 <= v3.bytes && s1024 <= v3.bytes && s4096 == v3.bytes);
}

int main() {
    test_app_table();
    test_kv_cells();
    test_moe_grouping();
    test_call_order(1);
    test_call_order(4);
    test_call_order(16);
    test_attn_roles();
    test_v2_kv_views();
    test_moe_scratch();
    if (failures) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("test-inkling2-layered: ok (app table, KV ring, MoE grouping, call order, attn roles, v2 views, moe scratch)\n");
    return 0;
}

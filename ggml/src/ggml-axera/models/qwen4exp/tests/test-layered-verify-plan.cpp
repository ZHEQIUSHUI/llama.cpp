// x86 plan check for the K+1=4 verify schedule.
//
// Parses the real manifest's verify_layers section through the same
// qwen4exp_layers parser the adapter uses, checks the 50-call layer order and
// the ping-pong residual exchange, and models a greedy draft-mtp round with
// per-row state snapshots for every accepted prefix 0..3.

#include "qwen4exp_layers.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace axera::qwen4exp_layers;

static int failures = 0;

static void expect(bool cond, const char * what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

static std::string read_file(const char * path) {
    std::ifstream f(path);
    if (!f.good()) throw std::runtime_error(std::string("cannot open ") + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Four byte cells advanced one row at a time, matching the snapshot contract
// used by the real GDN/conv/PLE state tensors.
struct toy_state {
    uint8_t v[64] = {};
};

static void advance(toy_state & s, int row) {
    for (size_t i = 0; i < sizeof(s.v); ++i) {
        s.v[i] = (uint8_t) (s.v[i] * 5 + 17 + row + (int) i);
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::printf("usage: %s manifest.json\n", argv[0]);
        return 2;
    }
    const plan p = parse_verify(read_file(argv[1]));
    expect(p.verify, "plan is verify");
    expect(p.decode, "verify plan shares the decode contract");
    expect(p.rows == 4, "verify rows == K+1 == 4");
    expect(p.calls.size() == 50, "50 scheduled calls");

    const std::vector<visit> path = execution_path(p);
    expect(path.size() == p.calls.size(), "path covers every call");
    int gdn = 0, qsa = 0, ple = 0, head = 0, swaps = 0;
    int cur = 0, next = 1;
    for (size_t i = 0; i < path.size(); ++i) {
        const visit & v = path[i];
        const call & c = *v.step;
        expect(v.res_in == cur, "visit reads the current residual");
        if (c.kernel == kind::head) {
            expect(!v.residual, "head does not swap residual");
            ++head;
        } else {
            expect(v.residual && v.res_out == next, "mixer writes the other residual");
            std::swap(cur, next);
            ++swaps;
        }
        switch (c.kernel) {
            case kind::gdn: ++gdn; break;
            case kind::qsa: ++qsa; break;
            case kind::ple: ++ple; break;
            case kind::head: break;  // already counted above
        }
    }
    expect(gdn == 36, "36 GDN calls");
    expect(qsa == 12, "12 QSA calls");
    expect(ple == 1, "one PLE call");
    expect(head == 1, "one head call");
    expect(swaps == 49, "49 residual swaps");
    (void) ple;

    // The call list is layer order: GDN(0), PLE, GDN/QSA through layer 47,
    // then the head.  Check the layer/index mapping, not just counts.
    int prev_layer = -1;
    for (const call & c : p.calls) {
        if (c.kernel == kind::head) {
            expect(c.layer == -1, "head has no layer");
            continue;
        }
        if (c.kernel == kind::ple) {
            expect(c.layer == -1, "PLE has no layer");
            continue;
        }
        expect(c.layer > prev_layer, "layers are visited once, in order");
        prev_layer = c.layer;
        if (c.kernel == kind::qsa) {
            expect(c.layer % 4 == 3, "QSA sits on layer 3,7,...,47");
            expect(c.index == c.layer / 4, "QSA bank index");
        } else {
            expect(c.layer % 4 != 3, "GDN fills the other layers");
            expect(c.index == c.layer - c.layer / 4, "GDN bank index");
        }
    }

    // Greedy draft-mtp round: rows = {sampled, draft0..draft2}.  The target
    // argmax row a is the bonus token and the state after row a is committed.
    for (int accept = 0; accept <= 3; ++accept) {
        toy_state live;
        toy_state snap[4];
        for (int row = 0; row < 4; ++row) {
            advance(live, row);
            snap[row] = live;
        }
        toy_state rolled = live;
        std::memcpy(&rolled, &snap[accept], sizeof(rolled));
        toy_state ref;
        for (int row = 0; row <= accept; ++row) {
            advance(ref, row);
        }
        expect(std::memcmp(&rolled, &ref, sizeof(ref)) == 0,
               "rollback to keep_row == per-token path");
        const int64_t committed = (int64_t) accept + 1;
        expect(committed >= 1 && committed <= 4, "commit length accept+1");
    }

    std::printf("ok: verify plan rows=4 calls=%zu gdn=%d qsa=%d ple=%d head=%d swaps=%d\n",
                path.size(), gdn, qsa, ple, head, swaps);
    return failures ? 1 : 0;
}

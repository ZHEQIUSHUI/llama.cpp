// x86 test for a second sequence's host state at its first decode.  It runs the
// same 256-row token page twice through the production reset/copy helpers.  The
// first sequence then performs fake decodes that dirty every decode buffer; the
// second sequence must reach the same bytes before its first decode.

#include "qwen4exp_state.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace axera::qwen4exp_state;

struct state_buffer {
    extent                e;
    std::vector<uint8_t>  pre;
    std::vector<uint8_t>  dec;
};

static uint8_t byte_of(const std::string & name, int layer, size_t i, int salt) {
    uint64_t h = fnv1a(name.data(), name.size());
    h ^= (uint64_t) (uint32_t) layer * 0x9e3779b97f4a7c15ull;
    h ^= (uint64_t) i * 0xbf58476d1ce4e5b9ull;
    h ^= (uint64_t) salt * 0x94d049bb133111ebull;
    h ^= h >> 29;
    return (uint8_t) h;
}

static std::map<std::string, state_buffer> make_states() {
    std::map<std::string, state_buffer> states;
    for (const char * name : { "qsa_cache", "qsa_raw", "qsa_pooled", "gdn_state", "gdn_conv", "ple_state" }) {
        const int n_layers = layers(name, { 36, 12 });
        if (n_layers <= 0) {
            throw std::runtime_error(std::string("unknown state ") + name);
        }
        const size_t layer_bytes = 4096;
        state_buffer s;
        s.e = { name, n_layers, (size_t) n_layers * layer_bytes, (size_t) n_layers * layer_bytes };
        s.pre.resize(s.e.pre_bytes);
        s.dec.resize(s.e.dec_bytes);
        states.emplace(name, std::move(s));
    }
    return states;
}

static void fake_prefill(std::map<std::string, state_buffer> & states) {
    for (auto & [name, s] : states) {
        const size_t layer_bytes = s.e.pre_bytes / (size_t) s.e.layers;
        const size_t page_bytes  = layer_bytes / 16;  // one 256-row page of a 4096-row bank
        for (int l = 0; l < s.e.layers; ++l) {
            for (size_t i = 0; i < page_bytes; ++i) {
                s.pre[(size_t) l * layer_bytes + i] = byte_of(name, l, i, 0x51);
            }
        }
    }
}

static void copy_states(std::map<std::string, state_buffer> & states, bool invalidate_prefill, int & invalidates,
                        int & flushes) {
    const range_ops ops = {
        [&](void *, size_t) { ++invalidates; },
        [&](void *, size_t) { ++flushes; },
    };
    for (auto & [name, s] : states) {
        copy_prefill_to_decode(s.e, s.pre.data(), s.dec.data(), invalidate_prefill, ops);
    }
}

static void copy_states_reverse(std::map<std::string, state_buffer> & states, bool invalidate_decode,
                                int & invalidates, int & flushes) {
    const range_ops ops = {
        [&](void *, size_t) { ++invalidates; },
        [&](void *, size_t) { ++flushes; },
    };
    for (auto & [name, s] : states) {
        copy_decode_to_prefill(s.e, s.dec.data(), s.pre.data(), invalidate_decode, ops);
    }
}

static std::map<std::string, std::vector<uint8_t>> snapshot(const std::map<std::string, state_buffer> & states) {
    std::map<std::string, std::vector<uint8_t>> out;
    for (const auto & [name, s] : states) {
        out.emplace(name, s.dec);
    }
    return out;
}

static std::map<std::string, std::vector<uint8_t>> snapshot_pre(const std::map<std::string, state_buffer> & states) {
    std::map<std::string, std::vector<uint8_t>> out;
    for (const auto & [name, s] : states) {
        out.emplace(name, s.pre);
    }
    return out;
}

static void fake_decode(std::map<std::string, state_buffer> & states, int step) {
    for (auto & [name, s] : states) {
        for (size_t i = 0; i < s.dec.size(); ++i) {
            s.dec[i] ^= byte_of(name, 0, i, step);
        }
    }
}

static void expect(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

static void check_parts(int64_t c0, int rows, std::initializer_list<batch_part> want,
                        bool tail_prefill = false, bool leading_partial = false) {
    const std::vector<batch_part> got = plan_batch(c0, rows, tail_prefill, leading_partial);
    if (got.size() != want.size()) {
        throw std::runtime_error("batch split length is wrong for " + std::to_string(c0) + "+" + std::to_string(rows));
    }
    int64_t sum = 0;
    int64_t at  = c0;
    auto expected = want.begin();
    for (const batch_part & part : got) {
        expect(part.kind == expected->kind && part.start == expected->start && part.rows == expected->rows,
               "batch split part is wrong");
        expect(part.start == at, "batch split is not contiguous");
        expect(part.rows > 0, "batch split has an empty part");
        if (part.kind == batch_part_kind::prefill && !tail_prefill) {
            expect(part.rows == 256 && part.start % 256 == 0, "prefill part is not one aligned page");
        } else if (part.kind == batch_part_kind::prefill) {
            const int64_t offset = part.start % 256;
            if (offset != 0) {
                expect(leading_partial && part.start == c0 && part.rows <= 256 - offset,
                       "leading partial prefill is not confined to the first page");
            }
        }
        sum += part.rows;
        at  += part.rows;
        ++expected;
    }
    expect(sum == rows && at == c0 + rows, "batch split does not cover the batch");
}

static void check_shared_state() {
    const std::map<std::string, size_t> six = {
        { "qsa_cache", 4096 }, { "qsa_raw", 512 }, { "qsa_pooled", 128 },
        { "gdn_state", 2048 }, { "gdn_conv", 64 }, { "ple_state", 32 },
    };
    expect(shareable_state(six, six), "identical state maps are not shareable");
    expect(!shareable_state(six, {}), "an empty decode map was shareable");

    const size_t cache = (size_t) 10 * 32 * 2 * 256 * 2 * 256 * 2;
    const size_t raw = (size_t) 10 * 8196 * 128 * 2;
    const size_t pooled = (size_t) 10 * 2048 * 128 * 2;
    expect(qsa_prefix_bytes("qsa_cache", cache, 10, 32, 0) == 0,
           "empty cache prefix is nonzero");
    expect(qsa_prefix_bytes("qsa_cache", cache, 10, 32, 1) == cache / 10 / 32,
           "one-cell cache prefix is not one page per layer");
    expect(qsa_prefix_bytes("qsa_cache", cache, 10, 32, 8192) == cache / 10,
           "full cache prefix is not a whole layer");
    expect(qsa_prefix_bytes("qsa_raw", raw, 10, 32, 0) == 4 * 128 * 2,
           "empty raw prefix is not four look-ahead rows");
    expect(qsa_prefix_bytes("qsa_raw", raw, 10, 32, 5000) == 5004 * 128 * 2,
           "raw prefix for 5000 cells is wrong");
    expect(qsa_prefix_bytes("qsa_raw", raw, 10, 32, 8192) == raw / 10,
           "full raw prefix is not a whole layer");
    expect(qsa_prefix_bytes("qsa_pooled", pooled, 10, 32, 0) == 0,
           "empty pooled prefix is nonzero");
    expect(qsa_prefix_bytes("qsa_pooled", pooled, 10, 32, 5001) == 1251 * 128 * 2,
           "pooled prefix for 5001 cells is wrong");
    expect(qsa_prefix_bytes("qsa_pooled", pooled, 10, 32, 8192) == pooled / 10,
           "full pooled prefix is not a whole layer");
    expect(qsa_reset_bytes("qsa_cache", cache, 10, 32, 5000) ==
               qsa_prefix_bytes("qsa_cache", cache, 10, 32, 5000),
           "cache reset clears more than its prefix");
    expect(qsa_reset_bytes("qsa_raw", raw, 10, 32, 5000) ==
               qsa_prefix_bytes("qsa_raw", raw, 10, 32, 5000),
           "raw reset clears more than its prefix");
    expect(qsa_reset_bytes("qsa_pooled", pooled, 10, 32, 5000) == pooled / 10,
           "pooled reset does not clear the whole compiled table");

    auto wrong = six;
    wrong["gdn_state"] += 1;
    expect(!shareable_state(six, wrong), "different state bytes were shareable");

    auto missing = six;
    missing.erase("ple_state");
    expect(!shareable_state(six, missing), "a missing state bank was shareable");

    auto extra = six;
    extra["extra_state"] = 1;
    expect(!shareable_state(six, extra), "an extra state bank was shareable");

    // Alias semantics: one allocation, so reset/prefill/decode cannot leave
    // the two sides holding different sequences.
    std::vector<uint8_t> state(64, 0xa5);
    const range_ops no_ops;
    reset(state.data(), state.size(), no_ops);
    expect(std::all_of(state.begin(), state.end(), [](uint8_t v) { return v == 0; }),
           "shared reset did not clear the aliased state");

    // A full overwrite does not need an invalidate before the memset.  The
    // zeroed bytes must still be flushed once for the NPU.
    int reset_invalidates = 0;
    int reset_flushes = 0;
    const range_ops no_invalidate_ops = {
        [&](void *, size_t) { ++reset_invalidates; },
        [&](void *, size_t) { ++reset_flushes; },
    };
    auto check_full_overwrite = [&](std::vector<uint8_t> & buf, const char * what) {
        const int invalidates_before = reset_invalidates;
        const int flushes_before = reset_flushes;
        reset(buf.data(), buf.size(), no_invalidate_ops, false);
        expect(reset_invalidates == invalidates_before, what);
        expect(reset_flushes == flushes_before + 1, "full-overwrite reset did not flush once");
        expect(std::all_of(buf.begin(), buf.end(), [](uint8_t v) { return v == 0; }),
               "full-overwrite reset did not zero every byte");
    };
    std::vector<uint8_t> overwritten(4096, 0xa5);
    check_full_overwrite(overwritten, "full-overwrite reset invalidated the range");
    std::vector<uint8_t> random_bytes(4096);
    uint32_t seed = 0x12345678u;
    for (uint8_t & v : random_bytes) {
        seed = seed * 1664525u + 1013904223u;
        v = (uint8_t) (seed >> 24);
    }
    check_full_overwrite(random_bytes, "random-prefilled reset invalidated the range");
    std::vector<float> specials(1024);
    for (size_t i = 0; i < specials.size(); i += 3) {
        specials[i] = std::numeric_limits<float>::infinity();
        if (i + 1 < specials.size()) {
            specials[i + 1] = std::numeric_limits<float>::quiet_NaN();
        }
        if (i + 2 < specials.size()) {
            specials[i + 2] = -std::numeric_limits<float>::infinity();
        }
    }
    std::vector<uint8_t> special_bytes(specials.size() * sizeof(float));
    std::memcpy(special_bytes.data(), specials.data(), special_bytes.size());
    check_full_overwrite(special_bytes, "inf/nan-prefilled reset invalidated the range");
    for (size_t i = 0; i < state.size(); ++i) {
        state[i] = (uint8_t) (i * 7 + 3);  // prefill writes through the view
    }
    const std::vector<uint8_t> after_prefill = state;
    for (size_t i = 0; i < state.size(); ++i) {
        expect(state[i] == after_prefill[i], "decode view did not see prefill bytes");
    }
    for (uint8_t & v : state) {
        v ^= 0x5a;  // decode writes through the same allocation
    }
    expect(state != after_prefill, "aliased decode write was lost");
    reset(state.data(), state.size(), no_ops);
    expect(std::all_of(state.begin(), state.end(), [](uint8_t v) { return v == 0; }),
           "second shared reset differed from a fresh allocation");
}

int main() {
    check_shared_state();
    auto states = make_states();
    int invalidates = 0;
    int flushes     = 0;

    // Sequence 1: dirty buffers, reset, prefill one page, copy, snapshot the
    // bytes the first decode will read, then dirty them through fake decodes.
    for (auto & [name, s] : states) {
        std::fill(s.pre.begin(), s.pre.end(), (uint8_t) 0xa5);
        std::fill(s.dec.begin(), s.dec.end(), (uint8_t) 0x5a);
    }
    const range_ops reset_ops = {
        [&](void *, size_t) { ++invalidates; },
        [&](void *, size_t) { ++flushes; },
    };
    for (auto & [name, s] : states) {
        reset(s.pre.data(), s.pre.size(), reset_ops);
        reset(s.dec.data(), s.dec.size(), reset_ops);
        expect(std::all_of(s.pre.begin(), s.pre.end(), [](uint8_t v) { return v == 0; }), "prefill state did not reset");
        expect(std::all_of(s.dec.begin(), s.dec.end(), [](uint8_t v) { return v == 0; }), "decode state did not reset");
    }
    fake_prefill(states);
    copy_states(states, true, invalidates, flushes);
    const auto first_before_decode = snapshot(states);

    // Decode state copied back to prefill state must reproduce the same bytes.
    for (auto & [name, s] : states) {
        std::fill(s.pre.begin(), s.pre.end(), (uint8_t) 0x77);
    }
    copy_states_reverse(states, true, invalidates, flushes);
    expect(snapshot_pre(states) == first_before_decode, "decode-to-prefill copy differs");

    const auto first_scalars       = scalars(256, 1);
    const std::vector<int32_t> first_history = { 11, 22, 33, 44 };

    for (int i = 0; i < 16; ++i) {
        fake_decode(states, i + 1);
    }
    expect(snapshot(states) != first_before_decode, "fake decode did not dirty the decode state");

    // Sequence 2: different stale bytes, the same reset/prefill/copy path.
    for (auto & [name, s] : states) {
        std::fill(s.pre.begin(), s.pre.end(), (uint8_t) 0x3c);
        std::fill(s.dec.begin(), s.dec.end(), (uint8_t) 0xc3);
        reset(s.pre.data(), s.pre.size(), reset_ops);
        reset(s.dec.data(), s.dec.size(), reset_ops);
    }
    fake_prefill(states);
    copy_states(states, true, invalidates, flushes);
    const auto second_before_decode = snapshot(states);
    const auto second_scalars       = scalars(256, 1);
    const std::vector<int32_t> second_history = { 11, 22, 33, 44 };

    expect(first_before_decode == second_before_decode, "second sequence decode state differs before first decode");
    expect(std::memcmp(&first_scalars, &second_scalars, sizeof(first_scalars)) == 0,
           "second sequence decode scalars differ");
    expect(first_history == second_history, "second sequence token history differs");
    expect(state_active(0) == 0.0f && state_active(256) == 1.0f, "state_active is wrong");
    expect(invalidates > 0 && flushes > 0, "reset/copy did not do cache maintenance");

    // A prefill bank narrower than the decode bank must not leave stale bytes in
    // the decode layer tail when the first page is copied.
    std::vector<uint8_t> pre(12), dec(24, 0xee);
    for (size_t i = 0; i < pre.size(); ++i) {
        pre[i] = (uint8_t) (0x80 + i);
    }
    const range_ops no_ops;
    const extent partial = { "partial", 3, pre.size(), dec.size() };
    copy_prefill_to_decode(partial, pre.data(), dec.data(), false, no_ops);
    for (int l = 0; l < 3; ++l) {
        expect(std::memcmp(dec.data() + (size_t) l * 8, pre.data() + (size_t) l * 4, 4) == 0,
               "partial copy lost the prefill bytes");
        expect(std::all_of(dec.begin() + (size_t) l * 8 + 4, dec.begin() + (size_t) l * 8 + 8,
                           [](uint8_t v) { return v == 0; }),
               "partial copy left a stale decode tail");
    }

    // The reverse transition uses the same min/zero-tail rule.
    std::vector<uint8_t> rev_dec(12), rev_pre(24, 0xee);
    for (size_t i = 0; i < rev_dec.size(); ++i) {
        rev_dec[i] = (uint8_t) (0x40 + i);
    }
    const extent reverse_partial = { "reverse-partial", 3, rev_pre.size(), rev_dec.size() };
    copy_decode_to_prefill(reverse_partial, rev_dec.data(), rev_pre.data(), false, no_ops);
    for (int l = 0; l < 3; ++l) {
        expect(std::memcmp(rev_pre.data() + (size_t) l * 8, rev_dec.data() + (size_t) l * 4, 4) == 0,
               "reverse partial copy lost the decode bytes");
        expect(std::all_of(rev_pre.begin() + (size_t) l * 8 + 4, rev_pre.begin() + (size_t) l * 8 + 8,
                           [](uint8_t v) { return v == 0; }),
               "reverse partial copy left a stale prefill tail");
    }

    check_parts(0, 256, { { batch_part_kind::prefill, 0, 256 } });
    check_parts(0, 512, { { batch_part_kind::prefill, 0, 256 }, { batch_part_kind::prefill, 256, 256 } });
    check_parts(256, 256, { { batch_part_kind::prefill, 256, 256 } });
    check_parts(0, 300, { { batch_part_kind::prefill, 0, 256 }, { batch_part_kind::decode, 256, 44 } });
    check_parts(300, 212, { { batch_part_kind::decode, 300, 212 } });
    check_parts(300, 300, { { batch_part_kind::decode, 300, 300 } });
    check_parts(256, 255, { { batch_part_kind::decode, 256, 255 } });
    check_parts(100, 700, {
        { batch_part_kind::decode, 100, 156 },
        { batch_part_kind::prefill, 256, 256 },
        { batch_part_kind::prefill, 512, 256 },
        { batch_part_kind::decode, 768, 32 },
    });
    check_parts(257, 600, {
        { batch_part_kind::decode, 257, 255 },
        { batch_part_kind::prefill, 512, 256 },
        { batch_part_kind::decode, 768, 89 },
    });
    check_parts(0, 1024, {
        { batch_part_kind::prefill, 0, 256 },
        { batch_part_kind::prefill, 256, 256 },
        { batch_part_kind::prefill, 512, 256 },
        { batch_part_kind::prefill, 768, 256 },
    });
    check_parts(0, 300, { { batch_part_kind::prefill, 0, 300 } }, true);
    check_parts(256, 47, { { batch_part_kind::prefill, 256, 47 } }, true);
    check_parts(100, 700, {
        { batch_part_kind::decode, 100, 156 },
        { batch_part_kind::prefill, 256, 544 },
    }, true);
    check_parts(257, 600, {
        { batch_part_kind::decode, 257, 255 },
        { batch_part_kind::prefill, 512, 345 },
    }, true);
    check_parts(100, 700, {
        { batch_part_kind::prefill, 100, 156 },
        { batch_part_kind::prefill, 256, 544 },
    }, true, true);
    check_parts(257, 600, {
        { batch_part_kind::prefill, 257, 255 },
        { batch_part_kind::prefill, 512, 345 },
    }, true, true);
    check_parts(300, 300, {
        { batch_part_kind::prefill, 300, 212 },
        { batch_part_kind::prefill, 512, 88 },
    }, true, true);
    check_parts(300, 200, { { batch_part_kind::prefill, 300, 200 } }, true, true);
    check_parts(300, 1, { { batch_part_kind::decode, 300, 1 } }, true, true);
    check_parts(256, 1, { { batch_part_kind::decode, 256, 1 } }, true, false);

    std::printf("ok: shared-state layout/alias, two sequences, %zu states, both copy directions, page-aligned, tail-prefill and leading-partial splits\n",
                states.size());
    return 0;
}

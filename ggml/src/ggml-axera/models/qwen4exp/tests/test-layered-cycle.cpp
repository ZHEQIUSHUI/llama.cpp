// x86 test for a second sequence's host state at its first decode.  It runs the
// same 256-row token page twice through the production reset/copy helpers.  The
// first sequence then performs fake decodes that dirty every decode buffer; the
// second sequence must reach the same bytes before its first decode.

#include "qwen4exp_state.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
        const int n_layers = layers(name);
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

static std::map<std::string, std::vector<uint8_t>> snapshot(const std::map<std::string, state_buffer> & states) {
    std::map<std::string, std::vector<uint8_t>> out;
    for (const auto & [name, s] : states) {
        out.emplace(name, s.dec);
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

int main() {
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

    std::printf("ok: two sequences, %zu states, first-decode decode buffers byte-identical\n", states.size());
    return 0;
}

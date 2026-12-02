// Axera NPU backend: Qwen3.8-Flash-Next's host-scheduled layered plans.
//
// The manifest's top-level prefill_layers and decode_layers objects are the
// contracts between the one-layer kernels and this adapter.  This file
// contains only the plans and residual ping-pong; tests can use it without the
// Axera runtime.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace axera {
namespace qwen4exp_layers {

enum class kind {
    gdn,
    qsa,
    ple,
    head,
};

struct tensor {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    size_t               bytes = 0;
};

struct call {
    kind kernel = kind::gdn;
    int  layer  = -1;
    int  index  = -1;
};

struct plan {
    int                                   version = 0;
    bool                                  decode  = false;
    int                                   rows    = 0;
    int                                   cores   = 0;
    std::string                           residual_dtype;
    std::vector<int64_t>                  residual_shape;
    std::vector<std::string>              residual_buffers;
    std::string                           residual_mid;
    size_t                                residual_bytes = 0;
    std::vector<tensor>                   scratch;
    std::vector<call>                     calls;
};

// One scheduled kernel and the residual buffers it reads/writes.  A head call
// has residual=false and does not swap the buffers.
struct visit {
    const call * step      = nullptr;
    int          res_in    = -1;
    int          res_out   = -1;
    bool         residual  = false;
};

// Parse and fully validate one manifest.json section.  Throws
// std::invalid_argument with the offending field when the section is present
// but incomplete.  parse_prefill requires prefill_layers; parse_decode
// requires decode_layers.
plan parse_prefill(const std::string & manifest_json);
plan parse_decode(const std::string & manifest_json);

// The host exchange order derived from the validated call list.
std::vector<visit> execution_path(const plan & p);

size_t dtype_bytes(const std::string & dtype);

}  // namespace qwen4exp_layers
}  // namespace axera

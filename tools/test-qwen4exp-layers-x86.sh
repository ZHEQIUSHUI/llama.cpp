#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
out=${TMPDIR:-/tmp}/test-qwen4exp-layers
cycle=${TMPDIR:-/tmp}/test-qwen4exp-layered-cycle

g++ -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$root/llama/vendor" \
    -I "$root/llama/ggml/src/ggml-axera/models/qwen4exp" \
    "$root/llama/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_layers.cpp" \
    "$root/llama/ggml/src/ggml-axera/models/qwen4exp/tests/test-layered-plan.cpp" \
    -o "$out"
"$out"

g++ -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$root/llama/ggml/src/ggml-axera/models/qwen4exp" \
    "$root/llama/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_state.cpp" \
    "$root/llama/ggml/src/ggml-axera/models/qwen4exp/tests/test-layered-cycle.cpp" \
    -o "$cycle"
"$cycle"

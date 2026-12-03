#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
out=${TMPDIR:-/tmp}/test-qwen4exp-layers
cycle=${TMPDIR:-/tmp}/test-qwen4exp-layered-cycle
real=${TMPDIR:-/tmp}/test-qwen4exp-layered-real
head=${TMPDIR:-/tmp}/test-qwen4exp-layered-head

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

g++ -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$root/llama/vendor" \
    -I "$root/llama/ggml/src/ggml-axera/models/qwen4exp" \
    "$root/llama/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_layers.cpp" \
    "$root/llama/ggml/src/ggml-axera/models/qwen4exp/tests/test-layered-head.cpp" \
    -o "$head"
"$head"

g++ -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$root/llama/vendor" \
    -I "$root/llama/ggml/src/ggml-axera/models/qwen4exp" \
    "$root/llama/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_layers.cpp" \
    "$root/llama/ggml/src/ggml-axera/models/qwen4exp/tests/test-layered-real.cpp" \
    -o "$real"

bank=${Q38_BANK_INDEX:-$root/build/q38fn/package_sparse/qwen4exp-banks.json}
for manifest in \
    "$root/build/q38fn_layers/v5p/manifest.json" \
    "$root/build/q38fn_layers/v5p/manifest_p4.json" \
    "$root/build/q38fn_layers/v6p/manifest.json"; do
    "$real" "$manifest" "$bank"
done

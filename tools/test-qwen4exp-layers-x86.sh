#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/.." && pwd)
# The kernel worktree keeps the llama tree at its root; the release checkout
# nests it under llama/.  Resolve whichever exists.
repo=$root
if [[ -d "$root/llama/ggml" ]]; then repo=$root/llama; fi
out=${TMPDIR:-/tmp}/test-qwen4exp-layers
cycle=${TMPDIR:-/tmp}/test-qwen4exp-layered-cycle
real=${TMPDIR:-/tmp}/test-qwen4exp-layered-real
head=${TMPDIR:-/tmp}/test-qwen4exp-layered-head

g++ -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$repo/vendor" \
    -I "$repo/ggml/src/ggml-axera/models/qwen4exp" \
    "$repo/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_layers.cpp" \
    "$repo/ggml/src/ggml-axera/models/qwen4exp/tests/test-layered-plan.cpp" \
    -o "$out"
"$out"

g++ -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$repo/ggml/src/ggml-axera/models/qwen4exp" \
    "$repo/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_state.cpp" \
    "$repo/ggml/src/ggml-axera/models/qwen4exp/tests/test-layered-cycle.cpp" \
    -o "$cycle"
"$cycle"

g++ -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$repo/vendor" \
    -I "$repo/ggml/src/ggml-axera/models/qwen4exp" \
    "$repo/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_layers.cpp" \
    "$repo/ggml/src/ggml-axera/models/qwen4exp/tests/test-layered-head.cpp" \
    -o "$head"
"$head"

g++ -std=c++17 -Wall -Wextra -Wpedantic \
    -I "$repo/vendor" \
    -I "$repo/ggml/src/ggml-axera/models/qwen4exp" \
    "$repo/ggml/src/ggml-axera/models/qwen4exp/qwen4exp_layers.cpp" \
    "$repo/ggml/src/ggml-axera/models/qwen4exp/tests/test-layered-real.cpp" \
    -o "$real"

bank=${Q38_BANK_INDEX:-$root/build/q38fn_layers/v10p/qwen4exp-banks.json}
if [[ -n "${Q38_MANIFESTS:-}" ]]; then
    read -r -a manifests <<< "$Q38_MANIFESTS"
else
    manifests=(
        "$root/build/q38fn_layers/v10p/manifest.json"
    )
fi
for manifest in "${manifests[@]}"; do
    "$real" "$manifest" "$bank"
done

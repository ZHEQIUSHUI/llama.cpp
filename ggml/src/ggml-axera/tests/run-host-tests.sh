#!/bin/sh
# the ggml-axera tests that need no board and no SDK (x86 or the board alike)
set -e
d=$(cd "$(dirname "$0")" && pwd)
o=${TMPDIR:-/tmp}/ggml-axera-host-tests.$$
mkdir -p "$o"
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra -pthread "$d/../core/seqstate.cpp" "$d/test-seqstate.cpp" -o "$o/test-seqstate"
"$o/test-seqstate" "$@"
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra -pthread "$d/../core/seqstate.cpp" "$d/../core/kv_state.cpp" "$d/test-kv-state.cpp" -o "$o/test-kv-state"
"$o/test-kv-state"
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra -pthread "$d/../core/patch_embed.cpp" "$d/test-patch-embed.cpp" -o "$o/test-patch-embed"
"$o/test-patch-embed"
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra "$d/../core/affinity.cpp" "$d/test-affinity.cpp" -o "$o/test-affinity"
"$o/test-affinity"
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra -pthread "$d/../core/dflash_bridge.cpp" "$d/test-dflash-bridge.cpp" -o "$o/test-dflash-bridge"
"$o/test-dflash-bridge"
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra -pthread "$d/../core/argmax_state.cpp" "$d/test-argmax-state.cpp" -o "$o/test-argmax-state"
"$o/test-argmax-state"
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra "$d/test-mx-nvfp4.cpp" -o "$o/test-mx-nvfp4"
"$o/test-mx-nvfp4"
${CXX:-g++} -std=c++17 -O2 -Wall -Wextra "$d/test-ple-slab.cpp" -o "$o/test-ple-slab"
"$o/test-ple-slab"
rm -rf "$o"

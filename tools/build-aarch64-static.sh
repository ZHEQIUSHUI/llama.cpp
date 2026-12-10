#!/usr/bin/env bash
# Build aarch64 llama tools for the Qwen4 host.  TARGETS selects the cmake
# targets (default: llama-perplexity llama-completion); include llama-server
# to build the OpenAI-compatible server and llama-mtmd-cli for image input.
#
# The project libraries (ggml, ggml-axera, llama) are static; glibc stays
# dynamic exactly like the Flash-Next v12p binaries.  Pass --fully-static to
# also ask the linker for a fully static executable (the BSP ships .a files for
# ax_engine/ax_sys, but glibc's NSS/pthread paths can still make this fail).
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/.." && pwd)

TOOLCHAIN=${TOOLCHAIN:-/data/junda/opt/arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-linux-gnu/bin}
BSP=${GGML_AXERA_BSP_DIR:-/data/junda/work/ax8860_bsp/arm64_glibc}
BUILD=${BUILD_DIR:-/data2/qsmall/q4a35/build-aarch64-static}
JOBS=${JOBS:-2}
TARGETS=${TARGETS:-"llama-perplexity llama-completion"}
FULLY_STATIC=0
CLEAN=0
for arg in "$@"; do
    case "$arg" in
        --fully-static) FULLY_STATIC=1 ;;
        --clean) CLEAN=1 ;;
        -h|--help)
            sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

CC="$TOOLCHAIN/aarch64-none-linux-gnu-gcc"
CXX="$TOOLCHAIN/aarch64-none-linux-gnu-g++"
for f in "$CC" "$CXX"; do
    [[ -x "$f" ]] || { echo "missing toolchain compiler: $f" >&2; exit 1; }
done
[[ -f "$BSP/lib/libax_engine.a" ]] || { echo "missing $BSP/lib/libax_engine.a" >&2; exit 1; }

if [[ "$CLEAN" == 1 ]]; then
    rm -rf -- "$BUILD"
fi
mkdir -p "$BUILD"

target_server=OFF
for t in $TARGETS; do
    [[ "$t" == "llama-server" ]] && target_server=ON
done

link_flags=""
if [[ "$FULLY_STATIC" == 1 ]]; then
    link_flags="-static -static-libgcc -static-libstdc++ -Wl,--allow-multiple-definition"
fi

cmake -S "$root" -B "$BUILD" -G "Unix Makefiles" \
    -DCMAKE_SYSTEM_NAME=Linux \
    -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_CXX_COMPILER="$CXX" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXE_LINKER_FLAGS="$link_flags" \
    -DCMAKE_C_FLAGS="-ffile-prefix-map=$root=." \
    -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$root=." \
    -DCMAKE_SKIP_RPATH=ON \
    -DCMAKE_SKIP_BUILD_RPATH=ON \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_AXERA=ON \
    -DGGML_AXERA_BSP_DIR="$BSP" \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF \
    -DGGML_BLAS=OFF \
    -DGGML_CUDA=OFF \
    -DGGML_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=$target_server \
    -DLLAMA_BUILD_APP=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_CURL=OFF

cmake --build "$BUILD" --target $TARGETS -j "$JOBS"

out="$BUILD/bin"
mkdir -p "$out"
for t in $TARGETS; do
    src=$(find "$BUILD" -type f -name "$t" -perm -111 | head -1)
    [[ -n "$src" ]] || { echo "build did not produce $t" >&2; exit 1; }
    if [[ "$(realpath -- "$src")" != "$(realpath -m -- "$out/$t")" ]]; then
        cp -f -- "$src" "$out/$t"
    fi
    echo "== $t =="
    file "$out/$t"
done
echo "aarch64 binaries in $out"

# Qwen3-Omni-30B-A3B-Instruct on AX8860

This directory accompanies the integrated text and speech changes against
[ZHEQIUSHUI/llama.cpp](https://github.com/ZHEQIUSHUI/llama.cpp) at
`2f553509229a1ef77d86ace5a1276f97bbd61f50`. The base commit alone lacks the
changes. Use the complete patch or the prepared source tree. The matching graph
sources live in `ZHEQIUSHUI/ax-dsl-kernels` under `models/qwen3_omni_30b_a3b`.

Use one text instruction, one recording, one still image or a combination of
them in a single request, or serve up to 16 concurrent multimodal slots via
`llama-server`. The default output is text. Pass `--speech` to produce the text
answer and a 24 kHz mono WAV from the same generation. The Thinker uses a
128-page (32,768-position) unified BF16 KV pool (`CTX=4096..32768`,
`NP=1..16` in server mode with lazy-loaded B=4/8/16 online-argmax decode
kernels). The launcher caps images at 384 merged positions. The Talker has a
separate 2,048-row budget. See the [speech integration guide](speech/README.md)
for the tighter input bound, weight export and both backends. Video is out of
scope. Text R1 names the original single-sequence text-output benchmark only.

## Components

- `conversion/qwen3vl.py` retains three DeepStack levels from the nested Thinker
  configuration and maps the joint audio and vision projector.
- `tools/mtmd` handles the audio frontend, image decoding and resizing, packed
  embeddings and multimodal positions. The exact JPEG path checks eligibility
  and retains the standard decoder for other inputs.
- `src/llama-batch.*` and `src/llama-graph.cpp` carry mixed token and embedding
  batches. `ggml/src/ggml-axera` binds the 16 Thinker graphs (8 Prefill widths
  `256..4096`, online-argmax `decode` B=1 and lazy-loaded `decode.batch4/8/16`,
  audio encoder, and multi-resolution `vit_512/1024/1536`), manages unified
  multi-slot KV pools (`--kv-unified`, `-np 1..16`), and enables zero-copy
  greedy decoding (`argmax_state`) with automatic non-greedy fallback.
- `tools/mtmd` includes Radix-5 Winograd + 8-thread NEON audio Mel acceleration
  and parallel audio/image tokenization; `tools/server` supports fast block
  base64 decoding and zero-copy `file://` media loading (`--media-path`).
- `runner.cpp` implements `omni-text`, the persistent benchmark executable.
  Each request clears KV, runs a single packed batch, selects greedy tokens
  and records the input layout, KV positions and stage timings. Each `DONE`
  message waits for an acknowledgement from `runtime/measure.py`. The driver
  checks the output and device status before admitting the next request.
- `speech/live.cpp` connects the Thinker, Talker, Code Predictor and
  Code2Wav. The backend capture hook exposes media rows from Thinker block 23.
  [Speech weights](speech/weights/README.md) are exported from the same snapshot.
- `runtime/` contains the scripts and chat template installed at the model
  root. The model package supplies `bin/`, `kernels/`, `speech/`, both GGUFs, fixtures,
  `cases.json`, `reference.json` and checksums. Keep those files together.

## Convert the checkpoint on Linux x86-64

Use the complete local `Qwen/Qwen3-Omni-30B-A3B-Instruct` snapshot including
all 15 shards, index, tokenizer, processor and configuration files. The reference
revision is `26291f793822fb6be9555850f06dfe95f2d7e695`. Allow at least 90 GB of
free space beyond the source weights. The output path must be new. Use a host
with enough memory for the quantizer and memory-mapped tensors.

Use this repository's conversion dependencies and `gguf-py`, Python 3.13.15,
PyTorch 2.13.0+cpu, Transformers 5.12.1, NumPy 2.5.0, safetensors 0.8.0 and
AXNN 9.0. The existing NVFP4 converter also imports
`sgl_kernel_axera.quantization.quantize_nvfp4`. Set `NPU_CODEBASE` to a
prepared NPU toolchain checkout at `f52e6c1c2fda555c0fa763215a4bd5955f164fdf`.
The tested `quantization.py` has SHA-256
`1b5a048652481c7f54814b9a82063d9a09875f62cba1e686891ea897cf745123`.
The toolchain and wheels are separate development dependencies.

Run from the llama.cpp repository root after initializing the toolchain.

~~~sh
omni=tools/omni/qwen3-omni
export PYTHON=/path/to/venv/bin/python
export PYTHONPATH="$NPU_CODEBASE/sgl-kernel-axera/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash "$omni/convert.sh" "$HF_SNAPSHOT" "$NEW_OUTPUT"
~~~

`convert.sh` checks the local inputs, writes the joint BF16 projector and
intermediate BF16 Thinker, then runs `tools/axera/q3vl30_nvfp4_gguf.py`.
The token embedding is Q8_0. The output head and the quantized projections use
NVFP4 with FP32 scale metadata. The router and norms remain FP32. Keep the
intermediate and quantization report on the development host. Compare both
final GGUF digests against the model package before use.

## Cross-compile for a four-core AX8860P

Use CMake, Ninja, Bash, Arm GNU Toolchain 13.3.Rel1, a compatible AX8860 BSP
with `include/` and `lib/`, and an AArch64 PIC build of libjpeg-turbo 3.1.1
with `include/turbojpeg.h` and `lib/libturbojpeg.a`. Pick a separate build
path. The target architecture is `armv8.2-a+dotprod+fp16`.

~~~sh
export BSP=/path/to/ax8860/bsp
export JPEG_ROOT=/path/to/arm/jpeg
export CROSS_COMPILE=/path/to/bin/aarch64-none-linux-gnu-
bash tools/omni/qwen3-omni/build-arm.sh "$ARM_BUILD"
~~~

The eight front ends are `omni-text`, `llama-completion`, `llama-mtmd-cli`,
`llama-bench`, `llama-perplexity`, `llama-server`, `omni-speech` and
`omni-speech-npu`. Keep the **entire** new
`$ARM_BUILD/bin` together, including its shared libraries and SONAME links.
The build installs a copy of the callback-enabled backend under
`$ARM_BUILD/speech/lib` for the speech launcher. The standard CMake build can
generate extra `libllama-common` and `*-impl`
libraries. The benchmarked distribution used an earlier static front-end
support build of the five standard tools, updated backend, model and media
libraries, and a separately linked `omni-text`. Its hashes identify the frozen
files. A fresh build needs its own hardware acceptance before replacing them.

## Offline tests

Use Python 3.10 or newer. The first two commands need neither model weights nor
a board. For the native tests set `ARM_BUILD` and `JPEG_ROOT` as above, `QEMU`
to qemu-aarch64-static, and `MODEL` to the extracted model folder.

~~~sh
omni=tools/omni/qwen3-omni
python3 -B -m unittest discover -s "$omni/tests" -v
sh ggml/src/ggml-axera/tests/run-host-tests.sh
CXX="${CROSS_COMPILE}g++" QEMU="$QEMU" bash "$omni/tests/check-native.sh" \
    "$ARM_BUILD" "$MODEL/frame1080.jpg"
sh "$MODEL/check.sh" --files-only
sh "$MODEL/bench_warm.sh" --report "$MODEL/benchmarks"
~~~

For a native host build, unset `QEMU`, use a host compiler and the matching
host `JPEG_ROOT` with the host build directory. Additional fast-path JPEGs
can follow `frame1080.jpg`. Put images for the standard path after `--fallback`.

## Run the distributed package

Reserve the four cores, verify the SDK and run the following inside the model
directory. The fixed suite uses one warmup and eight measured passes per input.
The three media fixtures have no added question. A CLI question changes the
prompt and starts a fresh process. Use the included model card for prerequisites,
measurement definitions and the recorded device results.

~~~sh
sh check.sh
sh run.sh -f t1024.txt 64
sh run.sh -a speech30.wav -i frame1080.jpg 'Describe both inputs.' 64
sh run.sh --speech -a speech30.wav '请用一句简短的中文概括这段录音的主要内容。' 128
sh run.sh --speech --bench short voice
sh bench_warm.sh all
~~~

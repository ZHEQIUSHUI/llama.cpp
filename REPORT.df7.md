# df7 - Qwen4-35B-A3B DFlash host per-step timing breakdown

Status: complete. Profiling only; no kernel, algorithm, or logic change.

## Constraints and setup

- Worktree: `llama_df7`, branch `wip/q4a35-df7`, base `df8d853f4`.
- Board: 60 only, through `boardq`, one request at a time.
- Verify kernel: `build/me/kernels/v8cap16_static10.axmodel` (md5 `3aa97cb1388730ba7058c951239d9aca`).
- Final host binary md5: `a5dfe8220aa95b5370a354e91be3e911`.
- DFlash NPU selector: `build/df3/delivery/kernels_dflash/dflash_selector.axmodel`.
- Requests: `df7_chat4` (chat, base+df) and `df7_code1` (code, base+df); 256 new tokens,
  temperature 0, `-b 8 -ub 8`, `--spec-draft-n-max 7`, verify rows 8, single-call verify.
- Profiling is host wall-clock via the existing `GGML_AXERA_PROF=1` (axera) and
  `LLAMA_SPEC_PROF=1` (common/speculative) tables; every new counter uses the `df7 ` prefix.

## What is measured

A step is one `update_slots()` generation round. The phase totals are measured directly:
`df7 server: gen step total` = `pre_decode` + `decode` + `post_decode` + `update other`.
The decode phase contains the target `llama_process` (verify graph) and the draft-context
append; `pre_decode` contains the draft kernels; `post_decode` contains sampler/accept.

Generation-only filtering (so prompt/prefill calls do not contaminate the numbers):
a server step is generation only when the batched slot is `SLOT_STATE_GENERATING` and the
batch is at most 8 rows without embeddings. Inside `qwen4exp::compute()`,
`dflash_decode_round` is snapshotted *before* `verify_rewind()` clears it, separating a
generation verify call from a prompt-chunk verify call. A per-request latch marks the first
draft call so post-decode draft-context appends exclude prompt appends. A thread-local
marker set by the server (and by the model's own generation scopes) lets the manifest split
per-role kernel `host pre`/`runtime` timings on the base path too.

### Target verify (DFlash 8-row path)

- Preamble: token embedding gather, n-gram/PLE gather (hash, page tracking/prefetch, Q8 to
  BF16 row conversion, eviction), output-row mapping, and a measured preamble total.
- Input prep, item by item: residual seed conversion+flush, PLE row copy+flush, scalar
  writes+flush, RoPE fill+flush, `state_active`, IO binding, prefill-to-decode copy when the
  first generation step crosses sides.
- Kernels: loop submit-to-return, head submit-to-return, loop-to-head host gap, and
  per-role raw `runtime` / `host pre` from `kernel::run()`.
- Output readback, item by item: tap invalidation, tap copy+flush per tap, row select,
  h_nextn export, argmax top invalidation/pick/dense publish/value write, clean markers,
  full-logits invalidate/copy/probe/flush fallback, post-publish.
- State rewind: GDN state/conv bank swaps, PLE row copy+flush, QSA tail row copy+flush,
  history/flag update.
- Cache maintenance: request-wide flush-range and invalidate-range cumulative counters
  (category totals). They overlap the call-site timers and are reported separately.

### Draft path (four segments)

- `ctx` (post-decode target-tap append): tap BF16 conversion, tap flush, RoPE fill+flush,
  context kernel submit-to-return, K/V invalidate, K/V append, K/V flush, optional ring shift.
- `query`: embedding prep, RoPE prep, scalar flush, query kernel submit-to-return, h7 invalidate.
- `head7`: kernel submit-to-return, logits invalidate.
- `selector`: NPU selector kernel submit-to-return, id readback (host fallback instrumented,
  not used on these runs).

### Common / speculative / server

- Native DFlash process: per-call total, position validation, each target tap, ctx call.
- Draft total and dflash call; accept total; sampler sample-row / accept-token.
- Server: generation step, pre-decode, decode, post-decode, update-other, target
  `llama_process` (including synchronize), spec process call.

## Accounting rules

- Parent timers are measured but not double-counted. They are used only to derive explicit
  residuals: `ver total: fused call`, `spec process: native/total`, `spec process: dflash ctx
  call`, `spec draft: total/dflash call`, `ver rewind: total`, `tap export`, and
  `sampler: spec accept total`.
- Every row below is a leaf or an explicit residual (parent minus its measured children).
  The "未归因" row is the step total minus the sum of all listed rows.
- Rows are rounded to 0.001 ms; the "未归因" row is computed from unrounded totals, so
  adding the displayed rows can differ from it by a few 0.001 ms.
- `df7 sync: flush range` / `invalidate range` are category totals that overlap the call-site
  timers; they are shown separately and are never part of the attribution sum.
- Kernel rows are split into execution and fixed submit overhead as
  `runtime_per_call x calls` and `submit_total - execution`.

## Board results

### Run summary

| run | prompt_n | prompt_ms | pred_n | pred_ms | step_ms | tok/s | accepted | drafts | AL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| chat base | 23 | 566.2 | 256 | 6235.8 | 24.359 | 40.893 | 0 | 0 | 0.000 |
| chat df | 23 | 402.8 | 256 | 6807.2 | 55.343 | 37.460 | 131 | 123 | 2.065 |
| code base | 35 | 816.6 | 256 | 5837.3 | 22.802 | 43.685 | 0 | 0 | 0.000 |
| code df | 35 | 482.9 | 256 | 3499.0 | 54.671 | 72.878 | 191 | 64 | 3.984 |

Note: for the DFlash runs `step_ms = pred_ms / drafts`; for base `step_ms = pred_ms / pred_n`.
The `df7 server: gen step total / drafts` used inside the tables agrees with this to within 0.02 ms/step.

### Chat: base per-item timings

<!-- steps=256 drafts=0 pred_n=256 -->
| 项目 | 总 ms | 次数 | ms/次 | ms/步 |
|---|---:|---:|---:|---:|
| `df7 kernel dec_head: host pre` | 9.60 | 255 | 0.038 | 0.037 |
| `df7 kernel dec_head: runtime` | 677.00 | 255 | 2.655 | 2.645 |
| `df7 kernel dec_loop40: host pre` | 4.50 | 255 | 0.018 | 0.018 |
| `df7 kernel dec_loop40: runtime` | 4416.70 | 255 | 17.321 | 17.253 |
| `df7 server: decode` | 5962.10 | 255 | 23.381 | 23.289 |
| `df7 server: gen step total` | 6227.80 | 255 | 24.423 | 24.327 |
| `df7 server: post_decode` | 253.00 | 255 | 0.992 | 0.988 |
| `df7 server: pre_decode` | 7.70 | 255 | 0.030 | 0.030 |
| `df7 server: target llama_process` | 5960.90 | 255 | 23.376 | 23.285 |
| `df7 server: update other` | 5.00 | 255 | 0.020 | 0.020 |
| `df7 sync: flush range` | 1115.40 | 4246 | 0.263 | 4.357 |
| `df7 sync: invalidate range` | 33.20 | 514 | 0.065 | 0.130 |
| `graph_compute` | 6517.30 | 259 | 25.163 | 25.458 |

### Chat: DFlash per-item timings (step = draft round, 123)

Calls such as `dflash_ver_*` and `draft ctx` show 124 because this run had one final
no-draft plain decode round; per-step values use 123 drafts. The draft kernels show 123.

<!-- steps=123 drafts=123 pred_n=256 -->
| 项目 | 总 ms | 次数 | ms/次 | ms/步 |
|---|---:|---:|---:|---:|
| `df7 draft ctx copy: kv append` | 2.10 | 124 | 0.017 | 0.017 |
| `df7 draft ctx copy: kv flush` | 5.60 | 124 | 0.045 | 0.046 |
| `df7 draft ctx kernel: submit-return` | 142.50 | 124 | 1.150 | 1.159 |
| `df7 draft ctx prep: rope` | 2.90 | 124 | 0.024 | 0.024 |
| `df7 draft ctx prep: rope cache flush` | 1.20 | 124 | 0.010 | 0.010 |
| `df7 draft ctx prep: tap cache flush` | 4.50 | 124 | 0.037 | 0.037 |
| `df7 draft ctx prep: tap convert` | 82.80 | 124 | 0.668 | 0.673 |
| `df7 draft ctx readback: k/v invalidate` | 5.90 | 124 | 0.048 | 0.048 |
| `df7 draft head7 kernel: submit-return` | 310.20 | 123 | 2.522 | 2.522 |
| `df7 draft head7 readback: logits invalidate` | 50.10 | 123 | 0.408 | 0.407 |
| `df7 draft query kernel: submit-return` | 567.90 | 123 | 4.617 | 4.617 |
| `df7 draft query prep: embedding` | 7.90 | 123 | 0.064 | 0.064 |
| `df7 draft query prep: rope` | 3.70 | 123 | 0.030 | 0.030 |
| `df7 draft query prep: scalars+flush` | 1.10 | 123 | 0.009 | 0.009 |
| `df7 draft query readback: h7 invalidate` | 4.30 | 123 | 0.035 | 0.035 |
| `df7 draft selector kernel: submit-return` | 251.50 | 123 | 2.045 | 2.045 |
| `df7 draft selector readback: ids` | 2.30 | 123 | 0.019 | 0.019 |
| `df7 kernel dflash_ctx: runtime` | 139.50 | 124 | 1.125 | 1.134 |
| `df7 kernel dflash_head: runtime` | 308.00 | 123 | 2.504 | 2.504 |
| `df7 kernel dflash_query: runtime` | 565.70 | 123 | 4.599 | 4.599 |
| `df7 kernel dflash_selector: runtime` | 250.20 | 123 | 2.034 | 2.034 |
| `df7 kernel dflash_ver_head: runtime` | 341.40 | 124 | 2.753 | 2.776 |
| `df7 kernel dflash_ver_loop40: runtime` | 4221.50 | 124 | 34.045 | 34.321 |
| `df7 model: generation compute` | 5012.40 | 123 | 40.751 | 40.751 |
| `df7 sampler: verify accept token` | 0.80 | 254 | 0.003 | 0.007 |
| `df7 sampler: verify sample row` | 1.90 | 254 | 0.008 | 0.015 |
| `df7 server: decode` | 5565.40 | 124 | 44.882 | 45.247 |
| `df7 server: gen step total` | 6804.90 | 124 | 54.878 | 55.324 |
| `df7 server: post_decode` | 19.50 | 124 | 0.157 | 0.159 |
| `df7 server: pre_decode` | 1217.90 | 124 | 9.821 | 9.902 |
| `df7 server: spec process call` | 270.40 | 124 | 2.180 | 2.198 |
| `df7 server: target llama_process` | 5294.00 | 124 | 42.693 | 43.041 |
| `df7 server: update other` | 2.20 | 124 | 0.018 | 0.018 |
| `df7 spec process: target tap 0` | 3.10 | 127 | 0.024 | 0.025 |
| `df7 spec process: target tap 1` | 2.50 | 127 | 0.020 | 0.020 |
| `df7 spec process: target tap 2` | 2.50 | 127 | 0.020 | 0.020 |
| `df7 spec process: target tap 3` | 2.60 | 127 | 0.021 | 0.021 |
| `df7 spec process: target tap 4` | 2.60 | 127 | 0.021 | 0.021 |
| `df7 sync: flush range` | 1162.90 | 4753 | 0.245 | 9.454 |
| `df7 sync: invalidate range` | 84.80 | 1377 | 0.062 | 0.689 |
| `df7 ver host: loop-to-head gap` | 0.20 | 123 | 0.001 | 0.002 |
| `df7 ver host: pending flags` | 0.20 | 123 | 0.002 | 0.002 |
| `df7 ver host: post publish` | 0.20 | 123 | 0.002 | 0.002 |
| `df7 ver kernel: head submit-return` | 349.20 | 123 | 2.839 | 2.839 |
| `df7 ver kernel: loop submit-return` | 4190.30 | 123 | 34.067 | 34.067 |
| `df7 ver prep: bind io` | 1.30 | 123 | 0.010 | 0.011 |
| `df7 ver prep: ngram convert` | 309.60 | 123 | 2.517 | 2.517 |
| `df7 ver prep: ngram evict` | 0.40 | 123 | 0.003 | 0.003 |
| `df7 ver prep: ngram gather` | 323.90 | 123 | 2.633 | 2.633 |
| `df7 ver prep: ngram hash` | 8.30 | 123 | 0.068 | 0.067 |
| `df7 ver prep: ngram pages` | 4.80 | 123 | 0.039 | 0.039 |
| `df7 ver prep: out rows` | 0.80 | 123 | 0.006 | 0.007 |
| `df7 ver prep: ple copy+flush` | 3.90 | 123 | 0.031 | 0.032 |
| `df7 ver prep: preamble total` | 361.60 | 123 | 2.940 | 2.940 |
| `df7 ver prep: residual seed` | 33.10 | 123 | 0.269 | 0.269 |
| `df7 ver prep: rope` | 5.30 | 123 | 0.043 | 0.043 |
| `df7 ver prep: scalar writes+flush` | 4.80 | 123 | 0.039 | 0.039 |
| `df7 ver prep: state_active` | 0.70 | 123 | 0.006 | 0.006 |
| `df7 ver prep: token gather` | 13.10 | 123 | 0.106 | 0.107 |
| `df7 ver readback: clean markers` | 0.20 | 123 | 0.002 | 0.002 |
| `df7 ver readback: dense argmax` | 0.70 | 123 | 0.006 | 0.006 |
| `df7 ver readback: h_nextn export` | 13.30 | 123 | 0.108 | 0.108 |
| `df7 ver readback: row select` | 0.20 | 123 | 0.002 | 0.002 |
| `df7 ver readback: tap copy+flush` | 19.90 | 615 | 0.032 | 0.162 |
| `df7 ver readback: tap invalidate` | 9.80 | 123 | 0.080 | 0.080 |
| `df7 ver readback: top invalidation` | 3.60 | 123 | 0.029 | 0.029 |
| `df7 ver readback: top pick` | 0.20 | 123 | 0.002 | 0.002 |
| `df7 ver readback: top value write` | 1.80 | 123 | 0.015 | 0.015 |
| `df7 ver rewind: gdn bank swap` | 1.50 | 123 | 0.012 | 0.012 |
| `df7 ver rewind: hist+flags` | 0.30 | 123 | 0.002 | 0.002 |
| `df7 ver rewind: ple copy+flush` | 11.00 | 123 | 0.090 | 0.089 |
| `df7 ver rewind: qsa tail copy+flush` | 3.80 | 123 | 0.031 | 0.031 |
| `graph_compute` | 5250.10 | 127 | 41.340 | 42.684 |

### Code: base per-item timings

<!-- steps=256 drafts=0 pred_n=256 -->
| 项目 | 总 ms | 次数 | ms/次 | ms/步 |
|---|---:|---:|---:|---:|
| `df7 kernel dec_head: host pre` | 11.60 | 255 | 0.045 | 0.045 |
| `df7 kernel dec_head: runtime` | 681.60 | 255 | 2.673 | 2.663 |
| `df7 kernel dec_loop40: host pre` | 3.70 | 255 | 0.015 | 0.014 |
| `df7 kernel dec_loop40: runtime` | 4415.90 | 255 | 17.317 | 17.250 |
| `df7 server: decode` | 5566.00 | 255 | 21.827 | 21.742 |
| `df7 server: gen step total` | 5830.60 | 255 | 22.865 | 22.776 |
| `df7 server: post_decode` | 252.60 | 255 | 0.991 | 0.987 |
| `df7 server: pre_decode` | 7.20 | 255 | 0.028 | 0.028 |
| `df7 server: target llama_process` | 5564.70 | 255 | 21.822 | 21.737 |
| `df7 server: update other` | 4.90 | 255 | 0.019 | 0.019 |
| `df7 sync: flush range` | 1117.70 | 4402 | 0.254 | 4.366 |
| `df7 sync: invalidate range` | 34.20 | 514 | 0.067 | 0.134 |
| `graph_compute` | 6367.10 | 261 | 24.395 | 24.871 |

### Code: DFlash per-item timings (step = draft round, 64)

<!-- steps=64 drafts=64 pred_n=256 -->
| 项目 | 总 ms | 次数 | ms/次 | ms/步 |
|---|---:|---:|---:|---:|
| `df7 draft ctx copy: kv append` | 1.20 | 64 | 0.018 | 0.019 |
| `df7 draft ctx copy: kv flush` | 2.80 | 64 | 0.044 | 0.044 |
| `df7 draft ctx kernel: submit-return` | 72.90 | 64 | 1.139 | 1.139 |
| `df7 draft ctx prep: rope` | 1.50 | 64 | 0.023 | 0.023 |
| `df7 draft ctx prep: rope cache flush` | 0.60 | 64 | 0.009 | 0.009 |
| `df7 draft ctx prep: tap cache flush` | 2.40 | 64 | 0.038 | 0.037 |
| `df7 draft ctx prep: tap convert` | 43.80 | 64 | 0.685 | 0.684 |
| `df7 draft ctx readback: k/v invalidate` | 3.30 | 64 | 0.051 | 0.052 |
| `df7 draft head7 kernel: submit-return` | 160.90 | 64 | 2.514 | 2.514 |
| `df7 draft head7 readback: logits invalidate` | 25.40 | 64 | 0.397 | 0.397 |
| `df7 draft query kernel: submit-return` | 295.20 | 64 | 4.613 | 4.612 |
| `df7 draft query prep: embedding` | 4.10 | 64 | 0.064 | 0.064 |
| `df7 draft query prep: rope` | 1.80 | 64 | 0.029 | 0.028 |
| `df7 draft query prep: scalars+flush` | 0.70 | 64 | 0.011 | 0.011 |
| `df7 draft query readback: h7 invalidate` | 2.30 | 64 | 0.037 | 0.036 |
| `df7 draft selector kernel: submit-return` | 130.80 | 64 | 2.044 | 2.044 |
| `df7 draft selector readback: ids` | 1.20 | 64 | 0.019 | 0.019 |
| `df7 kernel dflash_ctx: runtime` | 71.10 | 64 | 1.111 | 1.111 |
| `df7 kernel dflash_head: runtime` | 160.10 | 64 | 2.501 | 2.502 |
| `df7 kernel dflash_query: runtime` | 294.00 | 64 | 4.595 | 4.594 |
| `df7 kernel dflash_selector: runtime` | 130.30 | 64 | 2.036 | 2.036 |
| `df7 kernel dflash_ver_head: runtime` | 176.50 | 64 | 2.758 | 2.758 |
| `df7 kernel dflash_ver_loop40: runtime` | 2174.70 | 64 | 33.980 | 33.980 |
| `df7 model: generation compute` | 2610.70 | 64 | 40.792 | 40.792 |
| `df7 sampler: verify accept token` | 0.60 | 255 | 0.002 | 0.009 |
| `df7 sampler: verify sample row` | 1.30 | 255 | 0.005 | 0.020 |
| `df7 server: decode` | 2854.00 | 64 | 44.593 | 44.594 |
| `df7 server: gen step total` | 3498.00 | 64 | 54.656 | 54.656 |
| `df7 server: post_decode` | 10.60 | 64 | 0.166 | 0.166 |
| `df7 server: pre_decode` | 632.30 | 64 | 9.880 | 9.880 |
| `df7 server: spec process call` | 138.90 | 64 | 2.171 | 2.170 |
| `df7 server: target llama_process` | 2714.50 | 64 | 42.414 | 42.414 |
| `df7 server: update other` | 1.10 | 64 | 0.017 | 0.017 |
| `df7 spec process: target tap 0` | 1.30 | 69 | 0.019 | 0.020 |
| `df7 spec process: target tap 1` | 1.10 | 69 | 0.016 | 0.017 |
| `df7 spec process: target tap 2` | 1.10 | 69 | 0.016 | 0.017 |
| `df7 spec process: target tap 3` | 1.20 | 69 | 0.017 | 0.019 |
| `df7 spec process: target tap 4` | 1.20 | 69 | 0.017 | 0.019 |
| `df7 sync: flush range` | 1149.80 | 2776 | 0.414 | 17.966 |
| `df7 sync: invalidate range` | 45.10 | 730 | 0.062 | 0.705 |
| `df7 ver host: loop-to-head gap` | 0.10 | 64 | 0.001 | 0.002 |
| `df7 ver host: pending flags` | 0.10 | 64 | 0.002 | 0.002 |
| `df7 ver host: post publish` | 0.10 | 64 | 0.002 | 0.002 |
| `df7 ver kernel: head submit-return` | 182.20 | 64 | 2.846 | 2.847 |
| `df7 ver kernel: loop submit-return` | 2176.40 | 64 | 34.007 | 34.006 |
| `df7 ver prep: bind io` | 0.60 | 64 | 0.010 | 0.009 |
| `df7 ver prep: ngram convert` | 166.40 | 64 | 2.600 | 2.600 |
| `df7 ver prep: ngram evict` | 0.20 | 64 | 0.003 | 0.003 |
| `df7 ver prep: ngram gather` | 174.00 | 64 | 2.719 | 2.719 |
| `df7 ver prep: ngram hash` | 4.40 | 64 | 0.069 | 0.069 |
| `df7 ver prep: ngram pages` | 2.50 | 64 | 0.040 | 0.039 |
| `df7 ver prep: out rows` | 0.40 | 64 | 0.006 | 0.006 |
| `df7 ver prep: ple copy+flush` | 1.80 | 64 | 0.028 | 0.028 |
| `df7 ver prep: preamble total` | 193.70 | 64 | 3.027 | 3.027 |
| `df7 ver prep: residual seed` | 17.10 | 64 | 0.268 | 0.267 |
| `df7 ver prep: rope` | 2.80 | 64 | 0.043 | 0.044 |
| `df7 ver prep: scalar writes+flush` | 2.60 | 64 | 0.040 | 0.041 |
| `df7 ver prep: state_active` | 0.40 | 64 | 0.007 | 0.006 |
| `df7 ver prep: token gather` | 6.70 | 64 | 0.105 | 0.105 |
| `df7 ver readback: clean markers` | 0.10 | 64 | 0.002 | 0.002 |
| `df7 ver readback: dense argmax` | 0.50 | 64 | 0.007 | 0.008 |
| `df7 ver readback: h_nextn export` | 7.30 | 64 | 0.114 | 0.114 |
| `df7 ver readback: row select` | 0.10 | 64 | 0.002 | 0.002 |
| `df7 ver readback: tap copy+flush` | 10.30 | 320 | 0.032 | 0.161 |
| `df7 ver readback: tap invalidate` | 5.30 | 64 | 0.082 | 0.083 |
| `df7 ver readback: top invalidation` | 1.90 | 64 | 0.030 | 0.030 |
| `df7 ver readback: top pick` | 0.10 | 64 | 0.002 | 0.002 |
| `df7 ver readback: top value write` | 1.10 | 64 | 0.017 | 0.017 |
| `df7 ver rewind: gdn bank swap` | 0.80 | 64 | 0.013 | 0.013 |
| `df7 ver rewind: hist+flags` | 0.10 | 64 | 0.002 | 0.002 |
| `df7 ver rewind: ple copy+flush` | 5.70 | 64 | 0.089 | 0.089 |
| `df7 ver rewind: qsa tail copy+flush` | 2.10 | 64 | 0.034 | 0.033 |
| `graph_compute` | 2864.20 | 69 | 41.511 | 44.753 |

### Cache flush / invalidate category totals (overlap, not summed)

| run | flush ms | flush calls | flush ms/step | invalidate ms | invalidate calls | invalidate ms/step |
|---|---:|---:|---:|---:|---:|---:|
| base | 1115.4 | 4246 | 4.357 | 33.2 | 514 | 0.130 |
| df | 1162.9 | 4753 | 9.454 | 84.8 | 1377 | 0.689 |
| base | 1117.7 | 4402 | 4.366 | 34.2 | 514 | 0.134 |
| df | 1149.8 | 2776 | 17.966 | 45.1 | 730 | 0.705 |

These are cumulative `flush_range()` / `invalidate_range()` calls and wall time for the
whole request (all phases, including prompt). They overlap the per-call-site timers
(for example the residual-seed, tap, K/V, and rewind copies) and are therefore not added
into the step total.

## Final attribution table: chat DFlash (descending by ms/step)

<!-- steps=123 gen_rounds=124 step_total=55.3244 sum=55.3252 unattributed=-0.0008 -->
| 项目 | ms/步 | 占比 | 属于 |
|---|---:|---:|---|
| verify loop: kernel execution | 34.045 | 61.5% | kernel 执行 |
| draft query: kernel execution | 4.599 | 8.3% | kernel 执行 |
| verify head: kernel execution | 2.753 | 5.0% | kernel 执行 |
| verify preamble: n-gram/PLE gather (Q8->BF16+pages) | 2.633 | 4.8% | host 拷贝 |
| draft head7: kernel execution | 2.504 | 4.5% | kernel 执行 |
| target llama_process 其它（残差；含末尾无草稿轮） | 2.289 | 4.1% | host 逻辑 |
| draft selector: kernel execution | 2.034 | 3.7% | kernel 执行 |
| draft ctx: kernel execution | 1.134 | 2.0% | kernel 执行 |
| draft ctx: target-tap BF16 convert | 0.673 | 1.2% | host 拷贝 |
| draft head7: logits invalidate | 0.407 | 0.7% | host 拷贝 |
| verify prep: residual seed convert+flush | 0.269 | 0.5% | host 拷贝 |
| verify readback: tap copy+flush (5 taps) | 0.162 | 0.3% | host 拷贝 |
| pre_decode 其它（残差） | 0.154 | 0.3% | host 逻辑 |
| post_decode 其它（残差） | 0.137 | 0.2% | host 逻辑 |
| verify readback: h_nextn export | 0.108 | 0.2% | host 拷贝 |
| verify preamble: token embedding gather | 0.107 | 0.2% | host 拷贝 |
| 模型 compute 其它（残差） | 0.097 | 0.2% | host 逻辑 |
| rewind: PLE row copy+flush | 0.089 | 0.2% | host 拷贝 |
| verify head: kernel submit overhead | 0.086 | 0.2% | kernel 固定提交开销 |
| verify readback: tap invalidate | 0.080 | 0.1% | host 拷贝 |
| spec process 其它（残差） | 0.078 | 0.1% | host 逻辑 |
| draft query: embedding lookup+flush | 0.064 | 0.1% | host 拷贝 |
| verify preamble 其它（残差） | 0.059 | 0.1% | host 逻辑 |
| draft ctx: K/V invalidate | 0.048 | 0.1% | host 拷贝 |
| draft ctx: K/V flush | 0.046 | 0.1% | host 拷贝 |
| verify prep: RoPE fill+flush | 0.043 | 0.1% | host 拷贝 |
| verify prep: scalar writes+flush | 0.039 | 0.1% | host 拷贝 |
| draft ctx: tap flush | 0.037 | 0.1% | host 拷贝 |
| draft query: h7 invalidate | 0.035 | 0.1% | host 拷贝 |
| verify prep: PLE row copy+flush | 0.032 | 0.1% | host 拷贝 |
| rewind: QSA tail row copy+flush | 0.031 | 0.1% | host 拷贝 |
| draft query: RoPE fill+flush | 0.030 | 0.1% | host 拷贝 |
| verify readback: argmax top invalidate | 0.029 | 0.1% | host 拷贝 |
| spec: target tap 0 copy | 0.025 | 0.0% | host 拷贝 |
| draft ctx: kernel submit overhead | 0.024 | 0.0% | kernel 固定提交开销 |
| draft ctx: RoPE fill | 0.024 | 0.0% | host 拷贝 |
| verify loop: kernel submit overhead | 0.022 | 0.0% | kernel 固定提交开销 |
| spec: target tap 4 copy | 0.021 | 0.0% | host 拷贝 |
| spec: target tap 3 copy | 0.021 | 0.0% | host 拷贝 |
| spec: target tap 2 copy | 0.020 | 0.0% | host 拷贝 |
| spec: target tap 1 copy | 0.020 | 0.0% | host 拷贝 |
| draft selector: id readback | 0.019 | 0.0% | host 拷贝 |
| draft query: kernel submit overhead | 0.018 | 0.0% | kernel 固定提交开销 |
| draft head7: kernel submit overhead | 0.018 | 0.0% | kernel 固定提交开销 |
| update_slots 其它（残差） | 0.018 | 0.0% | host 逻辑 |
| draft ctx: K/V append | 0.017 | 0.0% | host 拷贝 |
| sampler: verify sample row | 0.015 | 0.0% | host 逻辑 |
| verify readback: argmax value write | 0.015 | 0.0% | host 拷贝 |
| rewind: GDN state/conv bank swap | 0.012 | 0.0% | host 拷贝 |
| draft selector: kernel submit overhead | 0.011 | 0.0% | kernel 固定提交开销 |
| verify prep: IO address binding | 0.011 | 0.0% | host 逻辑 |
| draft ctx: RoPE flush | 0.010 | 0.0% | host 拷贝 |
| draft query: scalar writes+flush | 0.009 | 0.0% | host 拷贝 |
| decode 其它（残差） | 0.008 | 0.0% | host 逻辑 |
| verify preamble: output-row map | 0.007 | 0.0% | host 逻辑 |
| sampler: accept token | 0.007 | 0.0% | host 逻辑 |
| verify readback: dense argmax publish | 0.006 | 0.0% | host 逻辑 |
| verify prep: state_active | 0.006 | 0.0% | host 拷贝 |
| rewind: history/flag update | 0.002 | 0.0% | host 逻辑 |
| verify: post-publish bookkeeping | 0.002 | 0.0% | host 逻辑 |
| verify: pending-flag update | 0.002 | 0.0% | host 逻辑 |
| verify readback: row select | 0.002 | 0.0% | host 逻辑 |
| verify readback: clean markers | 0.002 | 0.0% | host 逻辑 |
| verify readback: argmax top pick | 0.002 | 0.0% | host 逻辑 |
| verify loop-to-head host gap | 0.002 | 0.0% | host 逻辑 |
| **未归因（算术差）** | **-0.001** | **-0.0%** | — |
| **合计** | **55.324** | **100.0%** | — |

Step total = `gen step total / 123` = 55.324 ms; sum of rows = 55.325 ms; **unattributed = -0.001 ms/step**.

## Final attribution table: code DFlash (descending by ms/step)

<!-- steps=64 gen_rounds=64 step_total=54.6562 sum=54.6562 unattributed=+0.0000 -->
| 项目 | ms/步 | 占比 | 属于 |
|---|---:|---:|---|
| verify loop: kernel execution | 33.980 | 62.2% | kernel 执行 |
| draft query: kernel execution | 4.595 | 8.4% | kernel 执行 |
| verify head: kernel execution | 2.758 | 5.0% | kernel 执行 |
| verify preamble: n-gram/PLE gather (Q8->BF16+pages) | 2.719 | 5.0% | host 拷贝 |
| draft head7: kernel execution | 2.501 | 4.6% | kernel 执行 |
| draft selector: kernel execution | 2.036 | 3.7% | kernel 执行 |
| target llama_process 其它（残差；含末尾无草稿轮） | 1.622 | 3.0% | host 逻辑 |
| draft ctx: kernel execution | 1.111 | 2.0% | kernel 执行 |
| draft ctx: target-tap BF16 convert | 0.684 | 1.3% | host 拷贝 |
| draft head7: logits invalidate | 0.397 | 0.7% | host 拷贝 |
| verify prep: residual seed convert+flush | 0.267 | 0.5% | host 拷贝 |
| verify readback: tap copy+flush (5 taps) | 0.161 | 0.3% | host 拷贝 |
| pre_decode 其它（残差） | 0.155 | 0.3% | host 逻辑 |
| post_decode 其它（残差） | 0.136 | 0.2% | host 逻辑 |
| verify readback: h_nextn export | 0.114 | 0.2% | host 拷贝 |
| verify preamble: token embedding gather | 0.105 | 0.2% | host 拷贝 |
| 模型 compute 其它（残差） | 0.095 | 0.2% | host 逻辑 |
| rewind: PLE row copy+flush | 0.089 | 0.2% | host 拷贝 |
| verify head: kernel submit overhead | 0.089 | 0.2% | kernel 固定提交开销 |
| verify readback: tap invalidate | 0.083 | 0.2% | host 拷贝 |
| spec process 其它（残差） | 0.070 | 0.1% | host 逻辑 |
| draft query: embedding lookup+flush | 0.064 | 0.1% | host 拷贝 |
| verify preamble 其它（残差） | 0.061 | 0.1% | host 逻辑 |
| draft ctx: K/V invalidate | 0.052 | 0.1% | host 拷贝 |
| verify prep: RoPE fill+flush | 0.044 | 0.1% | host 拷贝 |
| draft ctx: K/V flush | 0.044 | 0.1% | host 拷贝 |
| verify prep: scalar writes+flush | 0.041 | 0.1% | host 拷贝 |
| draft ctx: tap flush | 0.037 | 0.1% | host 拷贝 |
| draft query: h7 invalidate | 0.036 | 0.1% | host 拷贝 |
| rewind: QSA tail row copy+flush | 0.033 | 0.1% | host 拷贝 |
| verify readback: argmax top invalidate | 0.030 | 0.1% | host 拷贝 |
| verify prep: PLE row copy+flush | 0.028 | 0.1% | host 拷贝 |
| draft query: RoPE fill+flush | 0.028 | 0.1% | host 拷贝 |
| draft ctx: kernel submit overhead | 0.028 | 0.1% | kernel 固定提交开销 |
| verify loop: kernel submit overhead | 0.026 | 0.0% | kernel 固定提交开销 |
| draft ctx: RoPE fill | 0.023 | 0.0% | host 拷贝 |
| spec: target tap 0 copy | 0.020 | 0.0% | host 拷贝 |
| sampler: verify sample row | 0.020 | 0.0% | host 逻辑 |
| spec: target tap 4 copy | 0.019 | 0.0% | host 拷贝 |
| spec: target tap 3 copy | 0.019 | 0.0% | host 拷贝 |
| draft selector: id readback | 0.019 | 0.0% | host 拷贝 |
| draft ctx: K/V append | 0.019 | 0.0% | host 拷贝 |
| draft query: kernel submit overhead | 0.018 | 0.0% | kernel 固定提交开销 |
| verify readback: argmax value write | 0.017 | 0.0% | host 拷贝 |
| update_slots 其它（残差） | 0.017 | 0.0% | host 逻辑 |
| spec: target tap 2 copy | 0.017 | 0.0% | host 拷贝 |
| spec: target tap 1 copy | 0.017 | 0.0% | host 拷贝 |
| draft head7: kernel submit overhead | 0.013 | 0.0% | kernel 固定提交开销 |
| rewind: GDN state/conv bank swap | 0.013 | 0.0% | host 拷贝 |
| draft query: scalar writes+flush | 0.011 | 0.0% | host 拷贝 |
| verify prep: IO address binding | 0.009 | 0.0% | host 逻辑 |
| sampler: accept token | 0.009 | 0.0% | host 逻辑 |
| draft ctx: RoPE flush | 0.009 | 0.0% | host 拷贝 |
| decode 其它（残差） | 0.009 | 0.0% | host 逻辑 |
| verify readback: dense argmax publish | 0.008 | 0.0% | host 逻辑 |
| draft selector: kernel submit overhead | 0.008 | 0.0% | kernel 固定提交开销 |
| verify prep: state_active | 0.006 | 0.0% | host 拷贝 |
| verify preamble: output-row map | 0.006 | 0.0% | host 逻辑 |
| verify: post-publish bookkeeping | 0.002 | 0.0% | host 逻辑 |
| verify: pending-flag update | 0.002 | 0.0% | host 逻辑 |
| verify readback: row select | 0.002 | 0.0% | host 逻辑 |
| verify readback: clean markers | 0.002 | 0.0% | host 逻辑 |
| verify readback: argmax top pick | 0.002 | 0.0% | host 逻辑 |
| verify loop-to-head host gap | 0.002 | 0.0% | host 逻辑 |
| rewind: history/flag update | 0.002 | 0.0% | host 逻辑 |
| **未归因（算术差）** | **+0.000** | **0.0%** | — |
| **合计** | **54.656** | **100.0%** | — |

Step total = `gen step total / 64` = 54.656 ms; sum of rows = 54.656 ms; **unattributed = +0.000 ms/step**.

## Measured observations

- Verify loop kernel execution is 61.5% (chat) / 62.2% (code) of the step; verify head is
  5.0% in both. Draft kernel execution is 8.3% + 4.5% + 3.7% + 2.0% (chat) and
  8.4% + 4.6% + 3.7% + 2.0% (code).
- Inside `df7 model: generation compute`, the non-kernel part is now split. For chat:
  preamble 2.94 ms (of which n-gram/PLE gather 2.63 ms), verify prep 0.40 ms,
  readback 0.41 ms, loop/head submit overhead 0.11 ms, model other 0.10 ms. For code:
  preamble 3.03 ms (gather 2.72 ms), verify prep 0.40 ms, readback 0.40 ms.
- The common/speculative process around the draft-context append is 2.17-2.20 ms/step
  (including target-tap copies and its residual); the ctx call itself is ~2.01 ms/step, of
  which the ctx kernel is 1.11-1.13 ms, tap BF16 conversion 0.67-0.69 ms, K/V maintenance
  0.11-0.12 ms, and tap flush 0.037 ms.
- `target llama_process − 模型 compute` is 2.29 ms/step (chat, includes one no-draft plain
  decode round) and 1.62 ms/step (code). It is reported as an explicit measured residual
  and is not further split here.
- Cache maintenance is substantial: flush_range is 9.45 ms/step (chat DF) and
  17.97 ms/step (code DF) of cumulative call time, but it overlaps the copied-range
  call-site timers (residual seed, tap, K/V, rewind) and must not be added to the step table.
- Run-to-run board variation is visible: chat DF measured 54.41 (107 drafts), 55.34
  (123 drafts) and the code DF 54.66 ms/step (64 drafts). The detailed table above uses
  `df7_chat4`; `df7_chat3` was used only to validate the generation-only filtering.

## Optimization ideas (all unverified)

- The n-gram/PLE gather is 2.6-2.7 ms/step, almost all in Q8-to-BF16 row conversion and the
  page faults it induces on the 21.8 GiB PLE table. Reusing rows or converting only the
  requested heads may reduce it. Unverified.
- Draft ctx tap BF16 conversion is 0.67-0.69 ms/step. Unverified.
- Verify residual seed conversion is 0.27 ms/step. Unverified.
- The `target llama_process` residual (1.6-2.3 ms/step) is outside
  `df7 model: generation compute`; whether it can be reduced is unverified.
- Kernel fixed submit overhead is small (verify loop 0.02, verify head 0.09 ms/step), so it
  is not a first-order target. Unverified.

## Measurement artifacts

- `df7 sampler: verify sample row` / `accept token` count 255 calls (2.07/draft step) because
  the sampler runs per verified row, not per step.
- `df7 spec process: target tap *` show 127 calls (chat) / 69 (code): 124 or 64 generation
  appends plus 3 or 5 prompt-chunk appends that go through the same common/speculative path.
  The axera-side ctx timers are generation-only (124 / 64).
- The base run has no DFlash kernels: its generation attribution is `dec_loop40` +
  `dec_head` (17.32 + 2.65 ms/call runtime, 255 calls) and the server phase totals.
- No token, key, or credential file was read or printed; no kernel was built or replaced.


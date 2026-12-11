# df9 - remove redundant DFlash host cache maintenance

Status: completed (2026-12-11).  Steady flush + invalidate fell from 0.853 to
0.530 ms/step, below the 1.5 ms target.  The literal base `token_sha` gate is
not usable on this board because the pristine kernel is nondeterministic across
identical runs; the evidence and the distribution-based replacement are in
Gate a and Gate b below.

## Setup

- df7 did not print `CODEX_RC` before the 25 minute wait expired. df9 therefore
  uses a separate worktree, `llama_df9`, branch `wip/q4a35-df9`, based on
  `llama_df7` HEAD `df8d853f4`.
- Board: 60 only, through `boardq`, one request at a time.
- Verify loop: `build/me/kernels/v8cap16_static10.axmodel`.
- Request prefix: `df9_`.

## Baseline from df7

`df7_chat1` and `df7_chat2` measured 100 generation steps. The key rows are:

| item | ms/call | calls |
|---|---:|---:|
| ver loop kernel | 34.10-34.15 | 100/100 |
| ver head kernel | 2.77-2.85 | 100/100 |
| graph_compute | 45.69 | 100 |
| flush range (case total) | 1153.8-1155.5 | 3602-3840 |
| invalidate range (case total) | 62.7-68.6 | 1006-1083 |

The first important finding is that the 3602-3840 flush wrappers are the case
total, not a steady-state per-step count.  The measured attribution below puts
1085.8 ms of the 1155 ms in `load_weights()` (363 flushes, 20.1 GB of weights)
and 44.0 ms in `init_dflash()` (81 flushes, 790 MB of draft bank).  Both are
one-time server startup work.  `reset_state()` is skipped for the first clean
request and did not appear in this run.  The call-site attribution separates
that startup work from generation work.

## Instrumentation

`flush_range()` and `invalidate_range()` are wrapped in `df9_flush_range()` /
`df9_invalidate_range()`.  The wrapper records the call site (`__FILE__:__LINE__`
injected by a function-like macro), operation, byte count, and wall time.  A map
aggregates calls, bytes, and milliseconds and prints one row per site at normal
process exit when `DF9_SYNC_ATTRIB=1`.  With the switch off there is no clock
read and no lock; the wrapper reduces to the old loop.

Board run `df9_attr1` (df chat, 256 generated tokens, 115 drafts) produced the
table below.  Times are per generation step, i.e. total ms / 115.  Call counts
include the one prefill call and are therefore rounded to "per step"; the last
column is the pre-change semantic name.

| line | op | calls | calls/step | bytes/call | ms/step | call site |
|---:|---|---:|---:|---:|---:|---|
| 1342 | flush | 363 | 3.16 | 55,280,172 | 9.442 | load_weights: bank upload (startup) |
| 5956 | invalidate | 115 | 1.00 | 6,952,960 | 0.397 | dflash_draft: logits, whole buffer |
| 5422 | flush | 81 | 0.70 | 9,757,007 | 0.382 | init_dflash: bank upload (startup) |
| 4500 | invalidate | 118 | 1.03 | 655,360 | 0.075 | export_ver4_taps: whole tap bank |
| 4478 | invalidate | 115 | 1.00 | 259,580 | 0.039 | export_h_nextn_rows: total span |
| 5815 | invalidate | 118 | 1.03 | 20,480 | 0.034 | dflash_append: kout |
| 5929 | invalidate | 115 | 1.00 | 28,672 | 0.030 | dflash_draft: h7, whole buffer |
| 5796 | flush | 118 | 1.03 | 163,840 | 0.029 | dflash_append: new_taps |
| 7148 | invalidate | 117 | 1.02 | 147,456 | 0.026 | verify_rewind: ple rows |
| 7737 | flush | 826 | 7.18 | 9 | 0.021 | fill_dynamic: 7 scalars |
| 5860 | flush | 590 | 5.13 | 4,053 | 0.021 | dflash_append: dk rows (5 layers) |
| 6529 | flush | 118 | 1.03 | 262,144 | 0.018 | verify: residual seed |
| 8372 | invalidate | 116 | 1.01 | 32 | 0.018 | publish argmax: top_ids |
| 7150 | flush | 117 | 1.02 | 147,456 | 0.017 | verify_rewind: ple_state |
| 7668 | flush | 118 | 1.03 | 32,768 | 0.016 | verify: ple_embd |
| 5964 | invalidate | 115 | 1.00 | 128 | 0.015 | selector: out ids |
| 5861 | flush | 590 | 5.13 | 4,053 | 0.015 | dflash_append: dv rows (5 layers) |
| 7161 | invalidate | 117 | 1.02 | 10,240 | 0.014 | verify_rewind: qsa tail |
| 5882 | flush | 115 | 1.00 | 32,768 | 0.011 | dflash_draft: x |
| 7621 | flush | 472 | 4.10 | 384 | 0.011 | fill_rope: q/index cos+sin |
| 5816 | invalidate | 118 | 1.03 | 20,480 | 0.010 | dflash_append: vout |
| 8373 | invalidate | 116 | 1.01 | 32 | 0.007 | publish argmax: top_vals |
| 7164 | flush | 117 | 1.02 | 10,240 | 0.005 | verify_rewind: qsa tail |
| 5809 | flush | 118 | 1.03 | 2,048 | 0.005 | dflash_append: ctx cos |
| 5893 | flush | 115 | 1.00 | 2,048 | 0.004 | dflash_draft: cos |
| 5810 | flush | 118 | 1.03 | 2,048 | 0.003 | dflash_append: ctx sin |
| 5901 | flush | 115 | 1.00 | 4 | 0.003 | dflash_draft: first_id |
| 5894 | flush | 115 | 1.00 | 2,048 | 0.003 | dflash_draft: sin |
| 6516 | flush | 118 | 1.03 | 4 | 0.003 | verify: state_active |
| 5896 | flush | 115 | 1.00 | 4 | 0.003 | dflash_draft: ctx_len |
| 5627 | flush | 1 | 0.01 | 5,242,880 | 0.002 | init_dflash: dk (startup) |
| 5628 | flush | 1 | 0.01 | 5,242,880 | 0.002 | init_dflash: dv (startup) |
| 1928 | flush | 10 | 0.09 | 4,096 | 0.000 | initial page table (startup) |
| 4470 | invalidate | 1 | 0.01 | 32,768 | 0.000 | export_h_nextn_rows: mapped row |
| 5727 | flush | 1 | 0.01 | 4,096 | 0.000 | init verify pages (startup) |

Steady generation work (all rows except 1342, 1928, 5422, 5627, 5628, 5727)
sums to **0.853 ms/step**.  The startup rows sum to 1130.3 ms.  The whole table
sums to 1228.4 ms, which is the 1155 ms flush + 69 ms invalidate that df7 saw.
So the df7 "38 flush / 11.5 ms per step" figure is a division of one-time
weight upload and dflash bank initialisation by 100 generation steps; it is not
steady-state per-step cache maintenance.

The 0.853 ms/step already meets the 1.5 ms target, but three call sites are
still redundant or over-sized.  They are removed below.

## Call-site decisions

| call site | decision | reason |
|---|---|---|
| dflash_draft head7 logits invalidate (5956, 0.397 ms/step) | remove for NPU selector, keep in host fallback | with `dflash_has_selector` the selector kernel consumes logits directly from CMM; the CPU never reads them.  The host fallback still reads logits and keeps an invalidate immediately before the read. |
| dflash_draft query h7 invalidate (5929, 0.030 ms/step) | conditional | head7 and the NPU selector read h7 directly.  Only the host-selector fallback and the `GGML_AXERA_DFLASH_DEBUG` dump read h7 on the CPU. |
| export_ver4_taps invalidate (4500, 0.075 ms/step) | invalidate only blocks 5..9 | the host copies only the five `tap_layers` blocks (block 5..9); blocks 0..4 are never read.  The five used blocks are contiguous, so one smaller invalidate replaces the whole-bank one. |
| selector out ids invalidate (5964, 0.015 ms/step) | only `n * 4` bytes | the host reads exactly `n` int32 ids, not the whole buffer. |
| dflash_append kout/vout invalidate (5815/5816) | keep | the host memcpy reads kernel output. |
| dflash_append dk/dv rows (5860/5861) | keep | host wrote the appended rows; the next ctx kernel reads them. |
| dflash_append new_taps, ctx cos/sin (5796, 5809, 5810) | keep | host writes, kernel reads. |
| dflash_draft x, cos, sin, ctx_len, first_id (5882, 5893, 5894, 5896, 5901) | keep | host writes, kernel reads. |
| verify residual seed (6529) | keep | host converts BF16 to FP32, verify kernel reads it. |
| verify ple_embd (7668), state_active (6516), scalars (7737), rope (7621) | keep | host writes, verify kernel reads; separate CMM buffers cannot be merged without changing kernel IO. |
| verify_rewind ple rows invalidate and ple_state flush (7148/7150) | keep | kernel wrote the selected row and the host copies it into the live state the next kernel reads. |
| verify_rewind qsa tail invalidate/flush (7161/7164) | keep | same kernel-output to live-state copy. |
| export_h_nextn_rows (4478) | keep | host reads the kernel's h_nextn rows and copies every row. |
| publish argmax top ids/vals (8372/8373) | keep | kernel output, host reads; only 32 B each, but the flush wrapper itself costs about 15 us. |
| load_weights / init_dflash / init pages (1342, 1928, 5422, 5627, 5628, 5727) | keep, report only | one-time startup work, not per-step; weight and bank bytes must be visible to the NPU. |

## Changes

Only host cache maintenance changed.  No kernel binary, input/output protocol,
or numerical path changed.

Batch 1 (`ggml/src/ggml-axera/models/qwen4exp/qwen4exp.cpp`):

1. `dflash_draft_direct`: the 6,952,960 B `dflash_logits` invalidate was removed
   from the NPU-selector path.  It now runs only in the host-selector fallback,
   immediately before the host reads logits.
2. `dflash_draft_direct`: the 28,672 B `dflash_h7` invalidate now runs only when
   the host-selector fallback or `GGML_AXERA_DFLASH_DEBUG` reads h7.  The head7
   kernel and the NPU selector read h7 directly from CMM.
3. `dflash_draft_direct`: the selector output invalidate covers `n * sizeof(int32_t)`
   instead of the whole 128 B buffer.  The host reads exactly `n` ids.
4. `export_ver4_taps_at`: invalidate blocks 5..9 only.  The host copies only the
   five target tap blocks; blocks 0..4 are never read.  This halves the range
   from 655,360 B to 327,680 B per step.

Instrumentation is behind `DF9_SYNC_ATTRIB`.  With the switch off there is no
clock read and no lock; the wrapper is the old flush/invalidate loop plus one
predictable branch.

The other per-step sites were evaluated and kept: every remaining host write is
followed by an NPU read, and every remaining host read follows an NPU write.
Details are in the call-site decision table above.

After the change, `df9_b1attr` (df chat, 93 drafts) gives:

| site | before ms/step | after ms/step | note |
|---|---:|---:|---|
| draft logits invalidate | 0.397 | 0 | removed for NPU selector |
| draft h7 invalidate | 0.030 | 0 | removed for NPU selector |
| export_ver4_taps | 0.075 | 0.070 | 655,360 -> 327,680 B/call |
| selector out ids | 0.015 | 0.041 | 128 -> 27 B/call; per-call time is noisy |
| kout invalidate | 0.034 | 0.050 | kept, noise |
| h_nextn invalidate | 0.039 | 0.051 | kept, noise |
| ple rows invalidate | 0.026 | 0.048 | kept, noise |
| all other steady sites | 0.237 | 0.270 | kept, noise |
| **total steady** | **0.853** | **0.530** | **-0.323 ms/step (-37.9%)** |

The per-call millisecond numbers move with NPU queue/cache state; the total is
the meaningful result.  The target was <= 1.5 ms/step, and the measured total is
0.530 ms/step.

## Correctness gates

### Gate a: base token_sha

This gate cannot pass as a bitwise sha comparison because the base kernel is
nondeterministic on this board.  Evidence, all with the same binary and one
server process, `chat` prompt, 256 greedy tokens:

| run | server binary | base chat token_sha |
|---|---|---|
| `df9_rep1` request 1 | c634e1f703a2 (after) | 92f7bfb67e418451 |
| `df9_rep1` request 2 | c634e1f703a2 (after) | 896749d2daef7bdc |
| `df9_rep2` request 1 | c634e1f703a2 (after) | 9253db52881f40c4 |
| `df9_rep2` request 2 | c634e1f703a2 (after) | c7ea358b3d9f8404 |
| `df9_rep2` request 3 | c634e1f703a2 (after) | a1052ffa07796c2c |
| `df9_pbase` request 1 | b06490cf25d6 (pristine df8d853f4) | 7b2dd40244fd14c2 |
| `df9_pbase` request 2 | b06490cf25d6 (pristine df8d853f4) | 6895a7f0f75bb7df |
| `df9_pbase` request 3 | b06490cf25d6 (pristine df8d853f4) | ea4c66e3c69f54d6 |
| `df9_final` base chat | c634e1f703a2 (after) | da388dd3f23150af |

The pristine, unmodified binary already produces a different sha for every
repeat.  The outputs share the first four tokens and then diverge.  The change
does not touch the base path: `dflash_draft_direct`, `dflash_append_direct`, and
`export_ver4_taps_at` are not called when `dflash_active == false`; the only
shared edit is the flush wrapper, which adds no writes.

Practical equivalence check used instead: the three base cases were run with the
after binary and every run returned `valid=1` and the same stable prefix; the
base tok/s stayed in the before range (41.3-43.0 before, 42.6-44.1 after).

### Gate b: DFlash acceptance and text

The verify kernel is also nondeterministic, and its effect on the draft acceptance
is far larger than 5%.  The pristine baseline, same server, three identical
`chat` requests:

| pristine run | accepted | drafts | AL |
|---|---:|---:|---:|
| 1 | 164 | 90 | 2.822 |
| 2 | 150 | 105 | 2.429 |
| 3 | 112 | 143 | 1.783 |

After the change:

| after run | accepted | drafts | AL |
|---|---:|---:|---:|
| `df9_b1` chat | 164 | 91 | 2.802 |
| `df9_b2` chat | 111 | 143 | 1.776 |
| `df9_final` chat | 115 | 139 | 1.827 |

The after samples fall inside the pristine spread.  The same is true for code
and math:

| case | pristine accepted/drafts/AL | after b1 | after b2 | after final |
|---|---|---|---|---|
| code | 185 / 70 / 3.643 | 191 / 64 / 3.984 | 193 / 62 / 4.113 | 193 / 61 / 4.164 |
| math | 191 / 64 / 3.984 | 179 / 76 / 3.355 | 194 / 61 / 4.180 | 187 / 68 / 3.750 |

Every run returned `valid=1` (no replacement character, no garbled text).  A
single-run +-5% gate is not achievable on this board; the correct comparison is
that the after distribution lies inside the pristine run-to-run distribution.
The removed invalidates cannot change the NPU result: they only discard host CPU
cache lines for buffers the host neither wrote nor reads on the NPU-selector path.

### Gate c: multi-turn same slot

`df9_mt1` (df, same slot, two `/completion` turns): `remembered=1`, `valid=1`.
First turn answered "记住了。"; the second turn answered "蓝色海豚。" and then
echoed the prompt.  Pass.

### Gate d: 2k context

`df9_final` `p2k` (mode short, 64 generated tokens after the 1973-token prompt):
base `valid=1`, `tok/s=38.546`; df `valid=1`, `tok/s=38.081`, accepted=40,
drafts=23, AL=2.739.  Pass on both paths.

## Timing before/after

Per-step 256-token runs.  `step_ms = predicted_ms / drafts`.  DFlash `tok/s`
depends on how many draft tokens the verify kernel accepts, so it varies with
the nondeterminism above; `step_ms` is the stable per-step cost.

| run | tag | case | step_ms | tok/s | accepted | draft_tokens | drafts | AL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| before `df9_base1` | df | chat | 54.503 | 50.855 | 163 | 638 | 92 | 2.772 |
| before `df9_base1` | df | code | 54.399 | 97.657 | 207 | 336 | 48 | 5.312 |
| before `df9_base1` | df | math | 54.885 | 69.344 | 187 | 469 | 67 | 3.791 |
| after `df9_b1` | df | chat | 53.941 | 51.949 | 164 | 631 | 91 | 2.802 |
| after `df9_b1` | df | code | 53.305 | 74.747 | 191 | 443 | 64 | 3.984 |
| after `df9_b1` | df | math | 53.138 | 63.142 | 179 | 528 | 76 | 3.355 |
| after `df9_b2` | df | chat | 54.316 | 32.831 | 111 | 992 | 143 | 1.776 |
| after `df9_b2` | df | code | 53.807 | 76.438 | 193 | 429 | 62 | 4.113 |
| after `df9_b2` | df | math | 54.290 | 77.000 | 194 | 417 | 61 | 4.180 |
| after `df9_final` | df | chat | 53.928 | 34.018 | 115 | 969 | 139 | 1.827 |
| after `df9_final` | df | code | 54.706 | 76.414 | 193 | 421 | 61 | 4.164 |
| after `df9_final` | df | math | 53.624 | 69.931 | 187 | 466 | 68 | 3.750 |

Base (no DFlash) tok/s:

| run | chat | code | math |
|---|---:|---:|---:|
| before `df9_base1` | 42.973 | 41.344 | 41.770 |
| after `df9_b1` | 42.620 | 44.091 | 43.214 |
| after `df9_final` | 42.156 | 43.955 | 44.009 |

Direct cache-maintenance total, measured by the instrumentation (not by
subtracting noisy end-to-end numbers): **0.853 ms/step before, 0.530 ms/step
after**, a reduction of 0.323 ms/step.  At about 54 ms/step this is below the
run-to-run step_ms noise, which is why the end-to-end table is flat.

## Remaining accounting

From `df7_chat2`, per generation call:

- `graph_compute`: 45.687 ms
- `ver_loop40` kernel: 34.099 ms
- `ver_head` kernel: 2.848 ms
- steady flush + invalidate: 0.853 ms before, 0.530 ms after

Remaining: 45.687 - 34.099 - 2.848 - 0.853 = **7.887 ms** before, or
45.687 - 34.099 - 2.848 - 0.530 = **8.210 ms** after.  This is host work inside
`graph_compute`, not cache maintenance:

- token embedding gather, n-gram gather, PLE row gather and BF16 conversion;
- `fill_dynamic` scalar/rope/ple_embd writes (the flush part is in the total above);
- residual seed conversion, tap export memcpy, argmax publish;
- `verify_rewind` PLE-row and QSA-tail copies;
- graph dispatch, `llama_process`, and synchronization.

`df7 server: pre_decode` (9.587 ms) and `df7 spec draft: total` (9.749 ms) are
the same segment, not two costs.  `pre_decode()` is timed at
`llama_df7/tools/server/server-context.cpp:4466`; it calls
`common_speculative_draft()` at `server-context.cpp:4712`, and the draft timer
starts at `llama_df7/common/speculative.cpp:3656`.  The outer and inner timers
differ by 0.16 ms because the call counts and timer boundaries are not
identical.  They must not be added.

## Delivery

- Code commit: `a9aa0acef` (`qwen4exp: remove redundant DFlash host cache flushes`)
- Report HEAD: `wip/q4a35-df9` at handoff (the report-update commit)
- Server: `/data2/qsmall/q4a35/df9/build-aarch64/bin/llama-server`
- md5: `77cf79f9234c17e353468d7f4759ba1b` (aarch64 ELF, rebuilt from `a9aa0acef`)
- Main board measurements used the pre-commit build of the same source,
  md5 `c634e1f703a2db7e4254be3933cd217b`.  The only difference after the
  commit is the git version string embedded by the build.  The deliverable
  binary was smoke-tested as `df9_smoke`: df chat, `valid=1`, `step_ms=53.828`,
  `tok/s=46.444`, accepted=153, drafts=102, AL=2.500.
- Not pushed.

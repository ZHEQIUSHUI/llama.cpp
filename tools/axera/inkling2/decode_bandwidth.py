#!/usr/bin/env python3
"""Roofline estimate for one Inkling-2-Mini decode token on AX8860.

Point --manifest at the delivery kernels/manifest.json.  The tool counts
the packed bytes the decode kernel actually reads, not the parameter count.

Uses the delivered decode manifest (pack members + exact tensor byte counts),
not the raw GGUF: small matrices are F32/BF16 packed exactly as the kernel reads
them.  Applies the 24-layer / 48-application loop schedule, counts top-8 of 128
expert bytes, adds lm_head/global packs once, and optionally KV-cache reads.

This is a bandwidth model.  `--measured-ms` only scales the reported effective
bandwidth; it is not a substitute for a board benchmark.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

LOOP_START, LOOP_END, LOOP_PASSES = 6, 18, 3
LOCAL_IDS = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22}
KV_HEADS, HEAD_DIM, SWA = 8, 128, 1024


def applications():
    apps = list(range(24))
    for _ in range(LOOP_PASSES - 1):
        apps.extend(range(LOOP_START, LOOP_END))
    assert len(apps) == 48
    return apps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--role", default="decode")
    ap.add_argument("--ctx", type=int, default=0,
                    help="KV context to include; 0 matches the 5-12-token board smoke")
    ap.add_argument("--measured-ms", type=float, default=158.0)
    ap.add_argument("--ddr-gb-s", type=float, default=32.0)
    args = ap.parse_args()
    man = json.load(open(args.manifest))["kernels"][args.role]
    members = man["members"]

    def kind_of(pack):
        if pack.startswith(("wup", "wdn")):
            return "expert_s" if "_s" in pack else "expert_nv"
        if pack == "router_w":
            return "router"
        if pack in ("misc", "misc_bf16"):
            return "misc"
        if pack.endswith("_s") or pack.endswith("_s2"):
            return "dense_s"
        if pack == "head_s" or pack == "head_s2":
            return "head_s"
        if pack.startswith("head_w"):
            return "head_w"
        return "dense_nv"

    per = defaultdict(Counter)
    globals_ = Counter()
    for mb in members:
        layer, pack, n = int(mb["layer"]), mb["pack"], int(mb["bytes"])
        if layer < 0:
            globals_[pack] += n
            continue
        kind = kind_of(pack)
        if kind.startswith("expert"):
            assert n % 128 == 0, (pack, n)
            n = n // 128 * 8       # routed top-8 of 128 experts
        per[layer][kind] += n

    apps = applications()
    stream = Counter()
    for layer in apps:
        stream.update(per[layer])
    # Global packs that the per-token graph actually reads.  token_embd is a
    # CPU-side single-row lookup and is not part of the NPU manifest.
    for pack in ("message_input_q", "attn_res_final_q", "output_norm", "head_w", "head_s", "head_s2"):
        stream["global"] += globals_[pack]
    weights = sum(stream.values())

    local_apps = sum(1 for i in apps if i in LOCAL_IDS)
    global_apps = len(apps) - local_apps
    kv_per_global = KV_HEADS * HEAD_DIM * 2 * 2 * args.ctx  # K+V, bf16
    kv_per_local = KV_HEADS * HEAD_DIM * 2 * 2 * min(args.ctx, SWA)
    kv = local_apps * kv_per_local + global_apps * kv_per_global
    total = weights + kv
    lower_ms = total / (args.ddr_gb_s * 1e9) * 1000
    lower_weights_ms = weights / (args.ddr_gb_s * 1e9) * 1000
    eff = weights / (args.measured_ms / 1000) / 1e9
    eff_total = total / (args.measured_ms / 1000) / 1e9
    other = (stream["misc"] + stream["router"] + stream["dense_s"] + stream["expert_s"] +
             stream["head_s"] + stream["global"])

    def mb(x):
        return x / 1e6

    print(f"manifest={args.manifest} role={args.role}")
    print(f"applications={len(apps)} local={local_apps} global={global_apps} ctx={args.ctx}")
    print(f"dense_nvfp4={mb(stream['dense_nv']):.3f} MB dense_scale={mb(stream['dense_s']):.3f} MB")
    print(f"router_bf16={mb(stream['router']):.3f} MB misc_f32={mb(stream['misc']):.3f} MB")
    print(f"moe_top8={mb(stream['expert_nv'] + stream['expert_s']):.3f} MB "
          f"(codes {mb(stream['expert_nv']):.3f} + scales {mb(stream['expert_s']):.3f})")
    print(f"globals(head+norm+q)={mb(stream['global']):.3f} MB")
    print(f"weights_total={mb(weights):.3f} MB ({weights/1e9:.3f} GB)")
    print(f"non_nvfp4={mb(other):.3f} MB ({other/weights*100:.1f}% incl. scales/router/misc)")
    print(f"kv_read={mb(kv):.3f} MB")
    print(f"total_read={mb(total):.3f} MB ({total/1e9:.3f} GB)")
    print(f"lower_bound_weights_only@{args.ddr_gb_s:g}GB/s={lower_weights_ms:.1f} ms")
    print(f"lower_bound_total@{args.ddr_gb_s:g}GB/s={lower_ms:.1f} ms")
    print(f"effective_weight_stream@{args.measured_ms:g}ms={eff:.1f} GB/s "
          f"({eff/args.ddr_gb_s*100:.1f}% peak)")
    print(f"effective_total@{args.measured_ms:g}ms={eff_total:.1f} GB/s "
          f"({eff_total/args.ddr_gb_s*100:.1f}% peak)")


if __name__ == "__main__":
    main()

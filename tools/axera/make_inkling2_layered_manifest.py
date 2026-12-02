#!/usr/bin/env python3
"""Assemble a layered Inkling-2 prefill package manifest.

The attention/head kernels (A) and the MoE kernels (M) are compiled as separate axmodels, each with
its own ``manifest.json`` role entry (file, in/out tables, packs and members).  This script merges
those role manifests into one package manifest, adds the ``layered`` section read by the ggml-axera
adapter, and copies the axmodels next to the result.

Inputs (``--spec NAME=PATH``) may be either a directory containing ``manifest.json`` or the manifest
file itself.  Every kernel found in an input is merged; the layered role names select which kernels
the adapter calls.  MoE row counts are read from each ``ink_moe_*`` kernel's ``moe_in`` shape, so a
kernel's manifest is the single source of truth (the ABI's R is not duplicated on the command line).

Examples::

    make_inkling2_layered_manifest.py --out build_layers/pkg \\
        --spec ink_attn=build_layers/attn \\
        --spec ink_attn_post=build_layers/post \\
        --spec ink_head=build_layers/head \\
        --spec ink_moe_256=build_layers/moe256 \\
        --spec ink_moe_1024=build_layers/moe1024 \\
        --moe ink_moe_256 --moe ink_moe_1024 \\
        --attn ink_attn --post ink_attn_post --head ink_head \\
        --decode decode              # optional whole-model 1-row kernel for the tail
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

PAGE_ROWS = 256
SLOTS = 48
LAYERS = 24


def load_manifest(path: str) -> tuple[dict, str]:
    """Return (manifest, directory) for a manifest.json path or a directory holding one."""
    p = os.path.abspath(path)
    if os.path.isdir(p):
        d = p
        p = os.path.join(p, "manifest.json")
    else:
        d = os.path.dirname(p)
    if not os.path.exists(p):
        sys.exit(f"no manifest.json at {path}")
    return json.load(open(p)), d


def role_input(role: dict, name: str) -> dict | None:
    for d in role.get("in", []):
        if d.get("name") == name:
            return d
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output package directory")
    ap.add_argument("--spec", action="append", default=[], metavar="NAME=PATH",
                    help="a role manifest (directory or manifest.json); repeat for every kernel build")
    ap.add_argument("--attn", default="ink_attn", help="front attention role")
    ap.add_argument("--post", default="ink_attn_post", help="post-MoE attention role")
    ap.add_argument("--head", default="ink_head", help="head role")
    ap.add_argument("--moe", action="append", default=[], metavar="ROLE", help="MoE role; repeat")
    ap.add_argument("--decode", default=None, help="optional whole-model decode role for tail rows")
    ap.add_argument("--prefill", default=None, help="optional fused prefill role (kept for compatibility)")
    ap.add_argument("--context", type=int, default=None,
                    help="KV cells (default: keys_g.shape[1] of the attention kernel)")
    ap.add_argument("--page-rows", type=int, default=PAGE_ROWS)
    ap.add_argument("--slots", type=int, default=SLOTS)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--loop-start", type=int, default=6)
    ap.add_argument("--loop-end", type=int, default=42)
    ap.add_argument("--period", type=int, default=12)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--check", action="store_true", help="only validate the merged manifest")
    a = ap.parse_args()

    kernels: dict[str, dict] = {}
    params: dict = {}
    sources: dict[str, str] = {}
    format_v = model = None
    core_count = None
    for spec in a.spec:
        if "=" not in spec:
            sys.exit(f"--spec needs NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        man, d = load_manifest(path)
        if man.get("model") != "inkling2":
            sys.exit(f"{path}: model is {man.get('model')!r}, not inkling2")
        format_v = man.get("format", 1) if format_v is None else format_v
        model = man.get("model", "inkling2") if model is None else model
        core_count = man.get("cores", 4) if core_count is None else core_count
        params.update(man.get("params", {}))
        if name in man.get("kernels", {}):
            chosen = {name: man["kernels"][name]}
        else:
            chosen = man.get("kernels", {})
        if not chosen:
            sys.exit(f"{path}: no kernels")
        for role, desc in chosen.items():
            if role in kernels and kernels[role] != desc:
                sys.exit(f"role {role} has two different definitions ({sources.get(role)} and {d})")
            kernels[role] = desc
            sources[role] = d

    def need(role: str) -> dict:
        if role not in kernels:
            sys.exit(f"layered role {role!r} is not in any --spec (have: {sorted(kernels)})")
        return kernels[role]

    attn, post, head = need(a.attn), need(a.post), need(a.head)
    if a.decode:
        need(a.decode)
    if a.prefill:
        need(a.prefill)
    moes = [need(r) for r in a.moe]
    if not moes:
        sys.exit("--moe is required (at least the 256-row variant)")

    moe_rows: list[int] = []
    for role, desc in zip(a.moe, moes):
        d = role_input(desc, "moe_in")
        if d is None:
            sys.exit(f"{role}: no moe_in input")
        rows = int(d["shape"][0])
        if rows <= 0 or rows % a.page_rows != 0:
            sys.exit(f"{role}: moe_in rows {rows} is not a {a.page_rows}-row page multiple")
        moe_rows.append(rows)
    if len(set(moe_rows)) != len(moe_rows):
        sys.exit(f"duplicate MoE row variants: {moe_rows}")
    order = sorted(range(len(moe_rows)), key=lambda i: moe_rows[i])
    a.moe = [a.moe[i] for i in order]
    moes = [moes[i] for i in order]
    moe_rows = [moe_rows[i] for i in order]
    if moe_rows[0] != a.page_rows:
        sys.exit(f"the smallest MoE variant must be {a.page_rows} rows, got {moe_rows[0]}")

    ctx = a.context
    if ctx is None:
        kg = role_input(attn, "keys_g")
        if kg is None:
            sys.exit(f"{a.attn}: no keys_g input to derive the context")
        ctx = int(kg["shape"][1])
    if ctx % a.page_rows != 0:
        sys.exit(f"context {ctx} is not a page multiple")

    # The front/post/head kernels must agree on the page shape and KV layout the adapter binds.
    for role, desc in ((a.attn, attn), (a.post, post), (a.head, head)):
        x = role_input(desc, "x")
        if x is not None and int(x["shape"][0]) != a.page_rows:
            sys.exit(f"{role}: x has {x['shape'][0]} rows, page is {a.page_rows}")
    for nm in ("keys_l", "keys_g"):
        d = role_input(attn, nm)
        if d is None:
            sys.exit(f"{a.attn}: no {nm} input")
    if int(role_input(attn, "keys_l")["shape"][1]) != 1024:
        sys.exit(f"{a.attn}: keys_l must hold 1024 local ring cells")

    layered = {
        "version": 1,
        "page_rows": a.page_rows,
        "attn_front": a.attn,
        "attn_post": a.post,
        "moe": list(a.moe),
        "moe_rows": moe_rows,
        "head": a.head,
        "slots": a.slots,
        "layers": a.layers,
        "loop": {"start_app": a.loop_start, "end_app": a.loop_end,
                 "period": a.period, "passes": a.passes},
    }

    out_kernels = {}
    for role, desc in kernels.items():
        out_kernels[role] = dict(desc)
    man = {
        "format": format_v or 1,
        "model": model or "inkling2",
        "context": ctx,
        "cores": core_count or 4,
        "params": params,
        "kernels": out_kernels,
        "layered": layered,
    }

    if a.check:
        json.dumps(man)
        print("manifest valid:", len(out_kernels), "kernels, MoE rows", moe_rows, "context", ctx)
        return

    os.makedirs(a.out, exist_ok=True)
    for role, desc in out_kernels.items():
        src = os.path.join(sources[role], desc["file"])
        if not os.path.exists(src):
            sys.exit(f"{role}: axmodel not found: {src}")
        dst = os.path.join(a.out, os.path.basename(desc["file"]))
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print("wrote", os.path.join(a.out, "manifest.json"),
          {r: out_kernels[r]["file"] for r in ([a.attn, a.post, a.head] + a.moe)})


if __name__ == "__main__":
    main()

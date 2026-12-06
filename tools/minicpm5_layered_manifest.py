#!/usr/bin/env python3
"""Emit the MiniCPM5-15B-A2.5B host-scheduled manifest.

The schedule is layer-first for prefill.  Each layer runs its gated-attention
kernel once per 256-row page; layer 0 then runs the dense MLP once per page,
while layers 1..27 run one SPMD MoE call over the whole selected page group.
Decode is one attention/dense-or-MoE/head chain per token.

All dimensions come from :mod:`minicpm5_geometry` (HF config.json by default),
never from hard-coded 15B constants in the host code.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import minicpm5_geometry as geo


DTYPE_CODES = {"float32": 3, "f32": 3, "int32": 6, "i32": 6,
               "float8_e8m0fnu": 8, "e8m0": 8, "bfloat16": 9, "bf16": 9,
               "float8_e4m3fn": 11, "fp8": 11, "float4_e2m1fn_x2": 15,
               "fp4": 15}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--kernels-dir", type=Path, default=Path("."))
    ap.add_argument("--layer-first-pages", type=int, default=16,
                    choices=(1, 4, 8, 16))
    ap.add_argument("--context", type=int, default=4352)
    ap.add_argument("--align", type=int, default=128)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--bank-index-out", type=Path)
    ap.add_argument("--io-json", type=Path,
                    help="directory of role.json or one role->IO object")
    return ap.parse_args()


def normalize_io(real: dict) -> dict:
    out = {}
    for side, keys in (("in", ("inputs", "in")), ("out", ("outputs", "out"))):
        seq = next((real[k] for k in keys if isinstance(real.get(k), list)), None)
        if seq is None:
            continue
        out[side] = []
        for d in seq:
            dt = d.get("dtype")
            if isinstance(dt, str):
                dt = DTYPE_CODES[dt]
            out[side].append({"name": d["name"], "dtype": int(dt),
                              "shape": [int(x) for x in d["shape"]],
                              "bytes": int(d["bytes"])})
    return out


def merge_real_io(role: str, desc: dict, real: dict) -> None:
    norm = normalize_io(real)
    for side in ("in", "out"):
        if side not in norm:
            continue
        old = {d["name"]: d for d in desc[side]}
        for rd in norm[side]:
            if rd["name"] not in old:
                raise SystemExit(f"{role}.{side}.{rd['name']}: not in geometry ABI")
            for field in ("bytes", "dtype", "shape"):
                if old[rd["name"]][field] != rd[field]:
                    raise SystemExit(
                        f"{role}.{side}.{rd['name']}: real {field} {rd[field]!r}, "
                        f"geometry {old[rd['name']][field]!r}")
        if len(desc[side]) != len(norm[side]):
            raise SystemExit(
                f"{role}.{side}: geometry has {len(desc[side])} IO, axmodel has {len(norm[side])}")
        missing = sorted(set(old) - {d["name"] for d in norm[side]})
        if missing:
            raise SystemExit(f"{role}.{side}: geometry-only IO {missing}")
        desc[side] = norm[side]


def load_io(path: Path) -> dict:
    if path.is_dir():
        return {p.stem: json.loads(p.read_text()) for p in sorted(path.glob("*.json"))}
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict):
        raise SystemExit(f"{path}: expected role -> IO mapping")
    return obj


def role_names(g: geo.Geometry) -> list[str]:
    roles = ["pre_attn", "pre_dense", "pre_head", "dec_attn", "dec_dense",
             "dec_moe", "dec_head"]
    roles.extend(f"pre_moe_{t['pages'] * g.page_rows}" for t in g.prefill_tiers())
    return roles


def make_manifest(g: geo.Geometry, args: argparse.Namespace, real_io: dict) -> dict:
    if g.n_dense != 1:
        raise SystemExit(f"MiniCPM5 M1 expects one leading dense layer, config has {g.n_dense}")
    roles = role_names(g)
    if (args.kernels_dir / "pre_attn_nohist.axmodel").exists():
        roles.append("pre_attn_nohist")
    kernels = {}
    for role in roles:
        desc = g.kernel_descriptors(
            "pre_attn" if role == "pre_attn_nohist" else role)
        desc["file"] = os.path.relpath(
            args.kernels_dir / f"{role}.axmodel", args.output.parent)
        if role in real_io:
            merge_real_io(role, desc, real_io[role])
        kernels[role] = desc
        if not args.allow_missing and not (args.kernels_dir / f"{role}.axmodel").exists():
            raise SystemExit(f"missing {args.kernels_dir / (role + '.axmodel')}")

    max_rows = g.page_rows * args.layer_first_pages
    calls = []
    for layer, typ in enumerate(g.layer_types):
        calls.append({"kernel": "pre_attn", "layer": layer, "index": layer})
        if typ == "dense":
            calls.append({"kernel": "pre_dense", "layer": layer})
        elif typ == "moe":
            calls.append({"kernel": "pre_moe", "layer": layer})
        else:
            raise SystemExit(f"unknown layer type {typ!r}")
    calls.append({"kernel": "pre_head"})

    dec_calls = []
    for layer, typ in enumerate(g.layer_types):
        dec_calls.append({"kernel": "dec_attn", "layer": layer, "index": layer})
        dec_calls.append({"kernel": "dec_dense" if typ == "dense" else "dec_moe",
                          "layer": layer})
    dec_calls.append({"kernel": "dec_head"})

    return {
        "format": 1,
        "model": "minicpm5_moe",
        "context": g.context,
        "cores": 4,
        "params": {},
        "model_config": g.model_config(),
        "kernels": kernels,
        "prefill_layers": {
            "version": 2,
            "rows": g.page_rows,
            "cores": 4,
            "page_rows": g.page_rows,
            "max_pages": args.layer_first_pages,
            "head_pages": "all",
            "tail_prefill": True,
            "attention": {
                "page_rows": g.page_rows,
                "max_pages": g.max_pages,
                "cache": "attn_cache",
                "layout": [g.max_pages, 2, g.page_rows, g.kv_heads, g.head_dim],
                "per_layer": True,
            },
            "residual": {
                "dtype": "bf16",
                "shape": [max_rows, g.hidden],
                "buffers": ["res_a", "res_b"],
                "mid": "res_mid",
            },
            "scratch": {
                "res_mid": {"dtype": "bf16", "shape": [max_rows, g.hidden]},
                "moe_scratch": {"dtype": "bf16", "shape": [4, max_rows + 1, g.hidden]},
            },
            "moe": g.prefill_tiers(),
            "calls": calls,
        },
        "decode_layers": {
            "version": 1,
            "rows": 1,
            "cores": 4,
            "residual": {
                "dtype": "bf16",
                "shape": [1, g.hidden],
                "buffers": ["res_a", "res_b"],
                "mid": "res_mid",
            },
            "scratch": {
                "res_mid": {"dtype": "bf16", "shape": [1, g.hidden]},
                "moe_scratch": {"dtype": "bf16", "shape": [4, 2, g.hidden]},
            },
            "calls": dec_calls,
        },
    }


def main() -> None:
    args = parse_args()
    g = geo.load(args.config)
    g.context = args.context
    if g.max_pages < args.layer_first_pages:
        raise SystemExit(
            f"cache holds {g.max_pages} pages, schedule needs {args.layer_first_pages}")
    real_io = load_io(args.io_json) if args.io_json else {}
    manifest = make_manifest(g, args, real_io)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {args.output}: {len(manifest['kernels'])} kernels, "
          f"{len(manifest['prefill_layers']['calls'])} prefill layer entries")
    if args.bank_index_out:
        layout = g.bank_layout(align=args.align)
        idx = {"format": 2, "file": "minicpm5-banks.bin",
               "bytes": layout["files"]["minicpm5-banks.bin"],
               "align": layout["align"],
               "files": [{"file": k, "bytes": v} for k, v in layout["files"].items()],
               "banks": layout["banks"]}
        args.bank_index_out.parent.mkdir(parents=True, exist_ok=True)
        args.bank_index_out.write_text(json.dumps(idx, indent=1) + "\n")
        print(f"wrote {args.bank_index_out}: {len(layout['banks'])} banks, "
              f"{idx['bytes'] / 2**30:.3f} GiB")


if __name__ == "__main__":
    main()


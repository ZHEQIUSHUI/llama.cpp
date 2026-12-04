#!/usr/bin/env python3
"""Generate a Qwen4 layered manifest from the model geometry.

The old tool copied descriptors out of a fused Flash-Next manifest, which tied
every shape to 2560/48/512.  This one derives them from the HF config (or the
``flash``/``q35b`` profiles) through :mod:`qwen4exp_geometry`, so the same
script emits both ``qwen4_exp`` Flash-Next and ``qwen4_moe`` 35B-A3B packages.

The output is self-describing: the top-level ``model_config`` carries hidden,
branches, vocab, rotary, layer table, PLE position, PLE row width and vocabulary,
and every kernel's IO list is the authoritative bank descriptor for that role.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import qwen4exp_geometry as geo

PREFILL_ROLES = ("layer_gdn", "layer_qsa", "ple", "head", "pre_gdn", "pre_qsa")
DECODE_ROLES = ("dec_gdn", "dec_qsa", "dec_ple", "dec_head")
VERIFY_ROLES = ("ver_gdn", "ver_qsa", "ver_ple", "ver_head")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--config", type=Path, help="HF config.json (text_config is used)")
    src.add_argument("--profile", default="q35b", help="built-in profile: flash or q35b")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--kernels-dir", type=Path, default=Path("."),
                    help="directory holding the .axmodel files (checked unless --allow-missing)")
    ap.add_argument("--layer-first-pages", type=int, default=8,
                    help="max 256-row pages per layer-first prefill group (1/4/8/16)")
    ap.add_argument("--head-pages", choices=("last", "all"), default="all")
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--verify", action="store_true", help="emit verify_layers and ver_* roles")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--model-name", help="top-level model string (default: geometry model_type)")
    ap.add_argument("--qwen4json-out", type=Path,
                    help="also write the PLE/rope qwen4exp.json next to the manifest")
    ap.add_argument("--bank-index-out", type=Path,
                    help="also write a bank index (offsets only, no blob) for dry runs")
    ap.add_argument("--bank-align", type=int, default=128)
    ap.add_argument("--context", type=int, help="override the runtime context (default 4096)")
    ap.add_argument("--row-elems", type=int, help="PLE row width (per_layer_token_embd ne[0])")
    ap.add_argument("--ple-vocab", type=int, help="PLE table rows (per_layer_token_embd ne[1])")
    ap.add_argument("--gguf-metadata", type=Path,
                    help="read PLE row width/vocab from this GGUF instead of guessing")
    ap.add_argument("--io-json", type=Path,
                    help="merge real kernel IO (a directory of <role>.json, or one role->object JSON) "
                         "over the geometry descriptors; bytes must agree")
    return ap.parse_args()


DTYPE_CODES = {
    "float32": 3, "f32": 3,
    "int32": 6, "i32": 6,
    "float8_e8m0fnu": 8, "e8m0": 8,
    "bfloat16": 9, "bf16": 9,
    "float8_e4m3fn": 11, "fp8": 11,
    "float4_e2m1fn_x2": 15, "fp4": 15,
}


def load_io_overrides(path: Path) -> dict:
    if path.is_dir():
        out = {}
        for p in sorted(path.glob("*.json")):
            out[p.stem] = json.loads(p.read_text())
        return out
    obj = json.loads(path.read_text())
    if not isinstance(obj, dict):
        raise SystemExit(f"{path}: expected a role -> IO object mapping")
    return obj


def normalize_real_io(role: str, real: dict) -> dict:
    out = {}
    for side, keys in (("in", ("inputs", "in")), ("out", ("outputs", "out"))):
        seq = next((real[k] for k in keys if isinstance(real.get(k), list)), None)
        if seq is None:
            continue
        descs = []
        for d in seq:
            dtype = d.get("dtype")
            if isinstance(dtype, str):
                if dtype not in DTYPE_CODES:
                    raise SystemExit(f"{role}.{side}.{d.get('name')}: unknown dtype {dtype}")
                dtype = DTYPE_CODES[dtype]
            descs.append({
                "name": d["name"],
                "dtype": dtype,
                "shape": [int(x) for x in d["shape"]],
                "bytes": int(d["bytes"]),
            })
        out[side] = descs
    return out


def merge_real_io(role: str, desc: dict, real: dict) -> None:
    normalized = normalize_real_io(role, real)
    for side in ("in", "out"):
        if side not in normalized:
            continue
        by_name = {d["name"]: d for d in desc[side]}
        for rd in normalized[side]:
            old = by_name.get(rd["name"])
            if old is None:
                raise SystemExit(f"{role}.{side}.{rd['name']}: real IO name is not in the geometry/ABI")
            if old["bytes"] != rd["bytes"]:
                raise SystemExit(f"{role}.{side}.{rd['name']}: real {rd['bytes']} B != geometry "
                                 f"{old['bytes']} B")
            old["dtype"] = rd["dtype"]
            old["shape"] = rd["shape"]


def add_role(kernels: dict, g: geo.Geometry, role: str, kernels_dir: Path,
             allow_missing: bool, io_overrides: dict) -> dict:
    desc = g.role(role)
    path = kernels_dir / desc["file"]
    if not allow_missing and not path.exists():
        raise SystemExit(f"missing compiled kernel {path}")
    if role in io_overrides:
        merge_real_io(role, desc, io_overrides[role])
    kernels[role] = desc
    return desc


def write_bank_index(path: Path, g: geo.Geometry, align: int) -> None:
    layout = g.bank_layout(align=align)
    obj = {
        "format": 2,
        "file": "qwen4exp-banks.bin",
        "align": align,
        "files": [{"file": f, "bytes": n} for f, n in layout["files"].items()],
        "banks": layout["banks"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")
    total = sum(layout["files"].values())
    small = layout["files"].get("qwen4exp-gdn-nvfp4.bin", 0)
    print(f"wrote {path}: {len(layout['banks'])} banks, files {layout['files']}")
    print(f"  bank bytes total {total / 2**30:.3f} GiB (small GDN {small / 2**30:.3f} GiB)")


PLE_KV = (
    "qwen4exp.ple.ngram_size",
    "qwen4exp.ple.heads_per_ngram",
    "qwen4exp.ple.eos_token_id",
    "qwen4exp.ple.image_token_id",
    "qwen4exp.ple.layer_multipliers",
    "qwen4exp.ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes",
    "qwen4exp.embedding_length_per_layer_input",
)


def read_gguf_ple(path, g: geo.Geometry):
    """Read PLE shape + n-gram metadata from a runtime GGUF.

    Returns (row_elems, table_rows, metadata).  ``metadata`` is None when the
    GGUF predates the qwen4exp.ple.* KVs (the caller keeps the synthetic
    offsets).  If the KVs are present they must all be there and must agree
    with the geometry; anything else aborts instead of silently guessing.
    """
    try:
        import gguf
    except ImportError as e:
        raise SystemExit(f"--gguf-metadata needs the gguf package: {e}")
    reader = gguf.GGUFReader(str(path))
    tensor = next((t for t in reader.tensors if t.name.startswith("per_layer_token_embd")), None)
    if tensor is None:
        raise SystemExit(f"{path}: no per_layer_token_embd tensor")
    # gguf exposes ggml ne order: ne[0] is the row width, ne[1] the row count.
    row_elems, table_rows = int(tensor.shape[0]), int(tensor.shape[1])
    # Do not let a Flash-Next GGUF silently feed a 35B config (or vice versa):
    # the token embedding pins the model's hidden width and vocabulary.
    tok = next((t for t in reader.tensors if t.name in ("token_embd.weight", "token_embd")), None)
    if tok is not None:
        if int(tok.shape[0]) != g.hidden:
            raise SystemExit(
                f"{path}: token_embd hidden {int(tok.shape[0])} != geometry {g.hidden}")
        if int(tok.shape[1]) != g.vocab:
            raise SystemExit(
                f"{path}: token_embd vocab {int(tok.shape[1])} != geometry {g.vocab}")
    present = [k for k in PLE_KV if k in reader.fields]
    if not present:
        return row_elems, table_rows, None
    missing = [k for k in PLE_KV if k not in reader.fields]
    if missing:
        raise SystemExit(f"{path}: partial PLE metadata, missing {missing}")

    def kv(name):
        return reader.fields[name].contents()

    ngram_size = int(kv("qwen4exp.ple.ngram_size"))
    heads_per_ngram = int(kv("qwen4exp.ple.heads_per_ngram"))
    if ngram_size != g.ngram_size or heads_per_ngram != g.heads_per_ngram:
        raise SystemExit(
            f"{path}: GGUF PLE n={ngram_size}/heads={heads_per_ngram} disagrees with "
            f"geometry n={g.ngram_size}/heads={g.heads_per_ngram}")
    embed = int(kv("qwen4exp.embedding_length_per_layer_input"))
    if embed != row_elems:
        raise SystemExit(
            f"{path}: PLE row width {row_elems} != GGUF embedding_length {embed}")
    mults = [int(v) for v in kv("qwen4exp.ple.layer_multipliers")]
    offsets = [int(v) for v in kv("qwen4exp.ple.head_offsets")]
    sizes = [int(v) for v in kv("qwen4exp.ple.head_vocab_sizes")]
    heads = (ngram_size - 1) * heads_per_ngram
    if len(mults) != ngram_size:
        raise SystemExit(f"{path}: {len(mults)} layer multipliers, want {ngram_size}")
    if len(offsets) != heads or len(sizes) != heads:
        raise SystemExit(f"{path}: {len(offsets)}/{len(sizes)} head entries, want {heads}")
    if offsets[0] != 0:
        raise SystemExit(f"{path}: first head offset is {offsets[0]}, want 0")
    for i in range(heads):
        if sizes[i] <= 0:
            raise SystemExit(f"{path}: head {i} has non-positive vocab {sizes[i]}")
        if i + 1 < heads and offsets[i + 1] != offsets[i] + sizes[i]:
            raise SystemExit(
                f"{path}: head {i + 1} offset {offsets[i + 1]} is not "
                f"{offsets[i]}+{sizes[i]}")
    # The table may be padded up to ngram_base divisibility past the last head.
    if offsets[-1] + sizes[-1] > table_rows:
        raise SystemExit(
            f"{path}: last head ends at {offsets[-1] + sizes[-1]} > table rows {table_rows}")
    meta = {
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "eos_token_id": int(kv("qwen4exp.ple.eos_token_id")),
        "image_token_id": int(kv("qwen4exp.ple.image_token_id")),
        "layer_multipliers": mults,
        "head_offsets": offsets,
        "head_vocab_sizes": sizes,
    }
    return row_elems, table_rows, meta


def main() -> None:
    args = parse_args()
    g = geo.load(args.config, args.profile)
    if args.gguf_metadata:
        row, rows, meta = read_gguf_ple(args.gguf_metadata, g)
        g.row_elems_override = row
        g.ple_vocab_override = rows
        g.ple_metadata = meta
    if args.row_elems is not None:
        g.row_elems_override = args.row_elems
    if args.ple_vocab is not None:
        g.ple_vocab_override = args.ple_vocab
    if args.context is not None:
        g.context = args.context
        g.qsa_raw = [1, 2 * g.context + 4, g.idx_dim]
    if args.layer_first_pages not in (1, 4, 8, 16):
        raise SystemExit("--layer-first-pages must be 1, 4, 8 or 16")
    io_overrides = load_io_overrides(args.io_json) if args.io_json else {}

    out = {
        "format": 1,
        "model": args.model_name or g.model_type,
        "context": g.context,
        "cores": 4,
        "params": {
            "hidden": g.hidden,
            "branches": g.branches,
            "vocab": g.vocab,
            "n_layers": g.n_layers,
            "n_gdn": g.n_gdn,
            "n_qsa": g.n_qsa,
        },
        "model_config": g.model_config(),
        "kernels": {},
    }

    for role in PREFILL_ROLES:
        add_role(out["kernels"], g, role, args.kernels_dir, args.allow_missing, io_overrides)
    if not args.no_decode:
        for role in DECODE_ROLES:
            add_role(out["kernels"], g, role, args.kernels_dir, args.allow_missing, io_overrides)
    if args.verify:
        for role in VERIFY_ROLES:
            add_role(out["kernels"], g, role, args.kernels_dir, args.allow_missing, io_overrides)

    pages = args.layer_first_pages
    out["prefill_layers"] = g.section("prefill", max_pages=pages, head_pages=args.head_pages)
    # Only request MoE tiers whose axmodel exists.  The host merges a chunk into
    # the smallest-cost tier with enough capacity; a 3-page chunk therefore uses
    # pre_moe_1024 rather than three pre_moe_256 calls.
    if not args.allow_missing:
        tiers = [t for t in out["prefill_layers"]["moe"]
                 if (args.kernels_dir / f"{t['kernel']}.axmodel").exists()]
        if not tiers:
            raise SystemExit("no pre_moe_*.axmodel tiers exist")
        out["prefill_layers"]["moe"] = tiers
        for t in tiers:
            add_role(out["kernels"], g, t["kernel"], args.kernels_dir, args.allow_missing, io_overrides)
    else:
        for t in out["prefill_layers"]["moe"]:
            add_role(out["kernels"], g, t["kernel"], args.kernels_dir, True, io_overrides)

    if not args.no_decode:
        out["decode_layers"] = g.section("decode")
    if args.verify:
        out["verify_layers"] = g.section("verify")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")

    if args.qwen4json_out:
        args.qwen4json_out.parent.mkdir(parents=True, exist_ok=True)
        args.qwen4json_out.write_text(json.dumps(g.qwen4json(), indent=1) + "\n")
        print(f"wrote {args.qwen4json_out}")
    if args.bank_index_out:
        write_bank_index(args.bank_index_out, g, args.bank_align)

    calls = f"{len(out['prefill_layers']['calls'])} prefill calls"
    if "decode_layers" in out:
        calls += f", {len(out['decode_layers']['calls'])} decode calls"
    if "verify_layers" in out:
        calls += f", {len(out['verify_layers']['calls'])} verify calls"
    print(f"wrote {args.output}: model={out['model']} hidden={g.hidden} "
          f"layers={g.n_layers} ({g.n_gdn} GDN + {g.n_qsa} QSA)")
    print(f"  {calls}; kernels {', '.join(out['kernels'])}")


if __name__ == "__main__":
    main()

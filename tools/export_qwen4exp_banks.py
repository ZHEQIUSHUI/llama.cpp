#!/usr/bin/env python3
"""Export Qwen4 runtime banks from a geometry or manifest.

The exporter is configuration-driven: bank names, shapes, dtypes and byte
counts come from :mod:`qwen4exp_geometry` (or an existing manifest).  It writes
a large bank plus a small bank that holds the GDN projection slices, records
128-byte-aligned offsets in one merged index with a per-entry ``file``, and then
reads every slice back and compares it byte-for-byte with the source.

The r11q lesson is encoded literally: after recording an aligned offset, the
writer seeks to it before writing.  A sequential write would shift every bank
after the first 144-byte ``scale2`` and the host would read the wrong bytes.

Sources
-------
``--source synthetic``
    Deterministic per-bank signature; the rest of the (sparse) file is zero.
    Fast, full-size layout/alignment self-test when the weights are not down.
``--source raw --raw-dir DIR``
    One ``<bank>.bin`` file per bank, exactly the descriptor byte count.
``--loader module:function --gguf FILE``
    Call ``function(gguf_path)`` and expect a mapping bank-name -> bytes-like.
    This is how a model-specific loader (including r1's GFUP conversion) plugs
    in without this tool hard-coding its tensor names.

``--index-only`` writes the merged index without any blob, which is what the
35B x86 dry run consumes and what the size estimate uses.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4exp_geometry as geo  # noqa: E402

BIG = "qwen4exp-banks.bin"
SMALL = "qwen4exp-gdn-nvfp4.bin"
SIG_LEN = 32


def align_up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


# ---------- descriptors ----------
def descriptors_from_manifest(path: Path) -> dict[str, dict]:
    m = json.loads(path.read_text())
    out: dict[str, dict] = {}
    for role, k in m["kernels"].items():
        for d in k["in"]:
            name = d["name"]
            if name in geo.STATES or name in geo.POSITIONAL:
                continue
            rec = {"bytes": int(d["bytes"]), "dtype": geo.dtype_name(int(d.get("dtype", 0))) if d.get("dtype") else None,
                   "shape": [int(v) for v in d.get("shape", [])]}
            if rec["dtype"] is None:
                # positional slot (residual/dynamic), not a weight bank
                continue
            if name in out and out[name] != rec:
                raise SystemExit(f"manifest disagrees on {name}: {out[name]} vs {rec}")
            out[name] = rec
    return out


def descriptors_from_geometry(args) -> dict[str, dict]:
    g = geo.load(args.config, args.profile)
    w = g.weights()
    return {n: {"bytes": w[n]["bytes"], "dtype": geo.dtype_name(w[n]["dtype"]),
                "shape": w[n]["shape"]} for n in g.bank_weights()}


def descriptors_from_selftest() -> dict[str, dict]:
    g = selftest_geometry()
    w = g.weights()
    return {n: {"bytes": w[n]["bytes"], "dtype": geo.dtype_name(w[n]["dtype"]),
                "shape": list(w[n]["shape"])} for n in g.bank_weights()}


def collect(args) -> dict[str, dict]:
    if args.manifest:
        return descriptors_from_manifest(args.manifest)
    if getattr(args, "selftest_geometry", False):
        return descriptors_from_selftest()
    return descriptors_from_geometry(args)


def is_weight(desc: dict) -> bool:
    return desc.get("dtype") in geo.DTYPE_WIDTH or desc.get("dtype") == "fp4"


# ---------- layout ----------
def build_layout(descs: dict[str, dict], align: int) -> dict:
    small = sorted(n for n in descs if geo.is_small_bank(n))
    big = sorted(n for n in descs if not geo.is_small_bank(n))
    banks: dict[str, dict] = {}
    files: dict[str, int] = {}
    for fname, names in ((BIG, big), (SMALL, small)):
        off = 0
        for n in names:
            nbytes = descs[n]["bytes"]
            banks[n] = {"off": off, "bytes": nbytes, "dtype": descs[n]["dtype"],
                        "shape": descs[n]["shape"], "file": fname}
            off = align_up(off + nbytes, align)
        files[fname] = off
    return {"align": align, "files": files, "banks": banks,
            "order": {BIG: big, SMALL: small}}


def write_index(path: Path, layout: dict) -> None:
    files = [{"file": f, "bytes": n} for f, n in layout["files"].items()]
    obj = {
        "format": 2,
        "file": BIG,
        "bytes": layout["files"].get(BIG, 0),
        "align": layout["align"],
        "files": files,
        "banks": layout["banks"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


# ---------- sources ----------
class SyntheticSource:
    """Per-bank signature + zero fill.

    Writing only a signature keeps the file sparse, so a full 35B layout costs
    no disk.  Reading back the signature at the recorded offset still catches
    the 128-byte seek/shift bug because the wrong offset sees zeros.
    """

    def __init__(self, descs: dict[str, dict], full: bool = False):
        self.descs = descs
        self.full = full

    def signature(self, name: str, nbytes: int) -> bytes:
        # Small banks (a 24-byte scale2) are shorter than SIG_LEN, so the
        # signature itself is truncated to the bank size.
        if nbytes == 0:
            return b""
        h = hashlib.sha256(f"{name}:{nbytes}".encode()).digest()
        return h[: min(SIG_LEN, nbytes)]

    def write(self, f, name: str, nbytes: int) -> None:
        sig = self.signature(name, nbytes)
        if not sig:
            return
        if self.full:
            block = sig * (nbytes // len(sig) + 1)
            f.write(block[:nbytes])
        else:
            f.write(sig)
            if nbytes > len(sig):
                f.seek(nbytes - len(sig), 1)

    def check(self, data: bytes, name: str, nbytes: int) -> str | None:
        sig = self.signature(name, nbytes)
        if not sig:
            return None
        if data[: len(sig)] != sig:
            return "signature mismatch"
        if not self.full and any(data[len(sig):]):
            return "nonzero padding inside bank"
        return None


class RawSource:
    def __init__(self, directory: Path):
        self.dir = directory

    def path(self, name: str) -> Path:
        return self.dir / f"{name}.bin"

    def write(self, f, name: str, nbytes: int) -> None:
        p = self.path(name)
        if not p.exists():
            raise SystemExit(f"raw source is missing {p}")
        data = p.read_bytes()
        if len(data) != nbytes:
            raise SystemExit(f"{p}: {len(data)} bytes, descriptor wants {nbytes}")
        f.write(data)

    def check(self, data: bytes, name: str, nbytes: int) -> str | None:
        want = self.path(name).read_bytes()
        return None if data == want else "byte mismatch"


class MappingSource:
    def __init__(self, mapping: dict[str, bytes]):
        self.m = {k: bytes(v) for k, v in mapping.items()}

    def write(self, f, name: str, nbytes: int) -> None:
        data = self.get(name, nbytes)
        f.write(data)

    def get(self, name: str, nbytes: int) -> bytes:
        if name not in self.m:
            raise SystemExit(f"weight source has no {name}")
        data = self.m[name]
        if len(data) != nbytes:
            raise SystemExit(f"{name}: source {len(data)} bytes, descriptor wants {nbytes}")
        return data

    def check(self, data: bytes, name: str, nbytes: int) -> str | None:
        return None if data == self.get(name, nbytes) else "byte mismatch"


def load_mapping(args) -> dict[str, bytes]:
    if not args.loader:
        raise SystemExit("--loader is required for --source loader")
    mod_name, _, fn_name = args.loader.partition(":")
    if not fn_name:
        raise SystemExit("--loader must be module:function")
    fn = getattr(importlib.import_module(mod_name), fn_name)
    mapping = fn(str(args.gguf))
    out = {}
    for k, v in mapping.items():
        out[k] = v if isinstance(v, (bytes, bytearray, memoryview)) else bytes(v)
    return out


# ---------- export / verify ----------
def export(layout: dict, source, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    align = layout["align"]
    for fname, size in layout["files"].items():
        path = outdir / fname
        with open(path, "wb") as f:
            f.truncate(size)
            for name in layout["order"][fname]:
                b = layout["banks"][name]
                off, nbytes = b["off"], b["bytes"]
                if off % align:
                    raise SystemExit(f"{name}: recorded offset {off} is not {align}-aligned")
                f.seek(off)
                source.write(f, name, nbytes)
                if f.tell() != off + nbytes:
                    raise SystemExit(f"{name}: write ended at {f.tell()}, expected {off + nbytes}")
        print(f"wrote {path}: {size} bytes ({size / 2**30:.3f} GiB)")


def verify(layout: dict, source, outdir: Path, check_padding: bool = True) -> int:
    align = layout["align"]
    bad = 0
    checked = 0
    for fname, size in layout["files"].items():
        path = outdir / fname
        if not path.exists():
            print(f"MISSING {path}")
            bad += 1
            continue
        if path.stat().st_size != size:
            print(f"SIZE {path}: {path.stat().st_size} bytes, index says {size}")
            bad += 1
        with open(path, "rb") as f:
            order = layout["order"][fname]
            for i, name in enumerate(order):
                b = layout["banks"][name]
                off, nbytes = b["off"], b["bytes"]
                if off % align:
                    print(f"ALIGN {name}: off {off}")
                    bad += 1
                f.seek(off)
                data = f.read(nbytes)
                if len(data) != nbytes:
                    print(f"SHORT {name}: read {len(data)} of {nbytes}")
                    bad += 1
                    continue
                err = source.check(data, name, nbytes)
                if err:
                    print(f"MISMATCH {name}: {err}")
                    bad += 1
                checked += 1
                if check_padding and i + 1 < len(order):
                    nxt = layout["banks"][order[i + 1]]["off"]
                    if nxt > off + nbytes:
                        f.seek(off + nbytes)
                        pad = f.read(nxt - (off + nbytes))
                        if any(pad):
                            print(f"PADDING {name}: nonzero bytes before {order[i + 1]}")
                            bad += 1
    print(f"verify: {checked} banks checked, {bad} problems")
    return bad


# ---------- self-test ----------
def selftest_geometry() -> geo.Geometry:
    lt = ["linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "full_attention"]
    return geo.Geometry(
        model_type="qwen4_moe", hidden=128, branches=2, vocab=256, rotary=16,
        index_compress=4, n_layers=6, layer_types=lt, ple_layers=[1], hc_lowrank=32,
        head_dim=32, attn_heads=2, kv_heads=1, idx_heads=1, idx_kv=1, idx_dim=8,
        k_heads=2, k_dim=8, v_heads=2, v_dim=8, conv=4, experts=4, top_k=2,
        moe_inter=16, shared_inter=32, ngram_size=3, heads_per_ngram=2,
        ngram_base=1000, split_parts=8, ple_embed=128, context=64,
        indexer_budget=8, qsa_cache=[1, 1, 32, 1, 32], qsa_raw=[1, 36, 8],
        qsa_pooled=[1, 8, 8],
    )


def run_selftest(args) -> int:
    g = selftest_geometry()
    descs = {n: {"bytes": g.weights()[n]["bytes"], "dtype": geo.dtype_name(g.weights()[n]["dtype"]),
                 "shape": g.weights()[n]["shape"]} for n in g.bank_weights()}
    layout = build_layout(descs, args.bank_align)
    source = SyntheticSource(descs, full=True)
    outdir = args.outdir / "selftest"
    export(layout, source, outdir)
    write_index(args.outdir / "selftest-banks.json", layout)
    bad = verify(layout, source, outdir)
    # Regression: the bf16 GDN *_conv banks share the projection prefix but must
    # stay in the big file, matching Flash-Next's 15-bank NVFP4 small file.
    strays = [n for n in layout["order"][SMALL] if n.endswith("_conv")]
    if strays:
        print(f"SMALL-BANK stray conv banks: {strays}")
        bad += len(strays)
    # Regression: a bank with a non-128-multiple byte count must be followed by
    # padding, and its recorded offset must be aligned.
    odd = [n for n, b in layout["banks"].items() if b["bytes"] % layout["align"]]
    print(f"selftest: {len(layout['banks'])} banks, {len(odd)} non-aligned byte counts, "
          f"files {layout['files']}")
    if bad == 0:
        print("SELFTEST PASS")
    else:
        print("SELFTEST FAIL")
    return bad


# ---------- main ----------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, help="take descriptors from this manifest")
    ap.add_argument("--config", type=Path, help="HF config.json (with --source)")
    ap.add_argument("--profile", default="q35b")
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--bank-align", type=int, default=128)
    ap.add_argument("--source", choices=("synthetic", "raw", "loader"), default="synthetic")
    ap.add_argument("--raw-dir", type=Path)
    ap.add_argument("--loader", help="module:function(gguf_path) -> {bank: bytes}")
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--full-pattern", action="store_true",
                    help="synthetic source writes a full repeating pattern, not just a signature")
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--no-padding-check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-geometry", action="store_true",
                    help="use the compact self-test geometry for descriptors "
                         "(pairs with qwen4exp_fake_gguf.py + loader)")
    args = ap.parse_args()

    if args.selftest:
        return 1 if run_selftest(args) else 0

    descs = collect(args)
    layout = build_layout(descs, args.bank_align)
    index = args.outdir / "qwen4exp-banks.json"
    if args.index_only:
        write_index(index, layout)
        total = sum(layout["files"].values())
        print(f"wrote {index}: {len(layout['banks'])} banks, {total / 2**30:.3f} GiB "
              f"{layout['files']}")
        return 0

    if args.source == "raw":
        if not args.raw_dir:
            raise SystemExit("--source raw needs --raw-dir")
        source = RawSource(args.raw_dir)
    elif args.source == "loader":
        source = MappingSource(load_mapping(args))
    else:
        source = SyntheticSource(descs, full=args.full_pattern)

    write_index(index, layout)
    if not args.verify_only:
        export(layout, source, args.outdir)
    bad = verify(layout, source, args.outdir, check_padding=not args.no_padding_check)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Export MiniCPM5 runtime banks with aligned seeks and byte readback.

The bank index is produced by ``minicpm5_layered_manifest.py``.  This tool
never recomputes offsets: it seeks to the index's recorded offset before every
write, then reads every slice back and compares it with the source bytes.

Sources:
  synthetic  deterministic signatures; exercises the full layout sparsely
  loader     ``module:function(gguf_path) -> {bank_name: bytes}``
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path


SIG_LEN = 32


class Synthetic:
    def __init__(self):
        self.mem: dict[str, bytes] = {}

    def get(self, name: str, nbytes: int) -> bytes:
        if name not in self.mem:
            h = hashlib.sha256(f"{name}:{nbytes}".encode()).digest()
            self.mem[name] = h[:min(SIG_LEN, nbytes)]
        return self.mem[name]

    def write(self, fp, name: str, nbytes: int) -> None:
        sig = self.get(name, nbytes)
        fp.write(sig)
        if nbytes > len(sig):
            fp.seek(nbytes - len(sig), 1)

    def check(self, fp, name: str, nbytes: int) -> bool:
        sig = self.get(name, nbytes)
        if fp.read(len(sig)) != sig:
            return False
        left = nbytes - len(sig)
        while left:
            data = fp.read(min(left, 1 << 20))
            if not data or any(data):
                return False
            left -= len(data)
        return True


class Mapping:
    def __init__(self, mapping: dict[str, bytes]):
        self.mem = {k: bytes(v) for k, v in mapping.items()}

    def get(self, name: str, nbytes: int) -> bytes:
        if name not in self.mem:
            raise SystemExit(f"loader has no bank {name}")
        data = self.mem[name]
        if len(data) != nbytes:
            raise SystemExit(f"{name}: loader {len(data)} bytes, index wants {nbytes}")
        return data

    def write(self, fp, name: str, nbytes: int) -> None:
        fp.write(self.get(name, nbytes))

    def check(self, fp, name: str, nbytes: int) -> bool:
        return fp.read(nbytes) == self.get(name, nbytes)


def load_source(args):
    if args.source == "synthetic":
        return Synthetic()
    mod, _, fn = args.loader.partition(":")
    if not fn:
        raise SystemExit("--loader must be module:function")
    mapping = getattr(importlib.import_module(mod), fn)(args.gguf)
    return Mapping(mapping)


def export(idx: dict, source, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    align = int(idx["align"])
    for f in idx["files"]:
        name, size = f["file"], int(f["bytes"])
        path = outdir / name
        with open(path, "wb") as fp:
            fp.truncate(size)
            for bank, b in idx["banks"].items():
                if b.get("file", idx["file"]) != name:
                    continue
                off, n = int(b["off"]), int(b["bytes"])
                if off % align:
                    raise SystemExit(f"{bank}: offset {off} is not {align}-aligned")
                fp.seek(off)
                source.write(fp, bank, n)
                if fp.tell() != off + n:
                    raise SystemExit(f"{bank}: write ended at {fp.tell()}, want {off+n}")
        print(f"wrote {path}: {size} bytes ({size / 2**30:.3f} GiB)")


def verify(idx: dict, source, outdir: Path) -> None:
    files: dict[str, object] = {}
    for f in idx["files"]:
        path = outdir / f["file"]
        if not path.exists():
            raise SystemExit(f"missing {path}")
        if path.stat().st_size != int(f["bytes"]):
            raise SystemExit(f"{path}: size {path.stat().st_size} != {f['bytes']}")
        files[f["file"]] = path
    bad = 0
    for bank, b in idx["banks"].items():
        off, n = int(b["off"]), int(b["bytes"])
        path = files[b.get("file", idx["file"])]
        with open(path, "rb") as fp:
            fp.seek(off)
            good = source.check(fp, bank, n)
        if not good:
            print(f"MISMATCH {bank} off={off} bytes={n}")
            bad += 1
    if bad:
        raise SystemExit(f"{bad} bank slices mismatched")
    print(f"verify: {len(idx['banks'])} banks byte-identical")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--source", choices=("synthetic", "loader"), default="synthetic")
    ap.add_argument("--loader")
    ap.add_argument("--gguf")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    idx = json.loads(args.index.read_text())
    source = load_source(args) if not args.verify_only else None
    if source is None:
        mod, _, fn = (args.loader or "").partition(":")
        if not fn:
            raise SystemExit("--verify-only needs --loader")
        source = Mapping(getattr(importlib.import_module(mod), fn)(args.gguf))
        verify(idx, source, args.outdir)
    else:
        export(idx, source, args.outdir)
        verify(idx, source, args.outdir)


if __name__ == "__main__":
    main()


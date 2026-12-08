#!/usr/bin/env python3
"""Build a compact, schema-correct fake GGUF for the bank-exporter self-test.

When the real weights are still downloading the exporter must still be provable
end to end: read tensor bytes from a GGUF, write them into the aligned big/small
bank files, slice every bank back out and compare byte-for-byte.  This tool
materialises that GGUF without the 114 GiB download.

Each *bank descriptor* produced by :mod:`qwen4exp_geometry` becomes exactly one
``I8`` GGUF tensor named after the bank, holding the descriptor's byte count.
:mod:`qwen4exp_gguf_bank_loader` hands those raw bytes back to the exporter, so
the comparison really travels through GGUF tensor data.  The payload is a
deterministic per-bank repeating pattern: a bank written at the wrong offset
(e.g. a sequential write that ignores the recorded 128-byte-aligned offset) will
read a neighbouring bank's pattern and the byte compare fails.

The default geometry is the small exporter self-test geometry.  ``--config`` /
``--profile`` can target a real model, but note that ``GGUFWriter`` holds each
tensor in RAM, and the full 35B bank is ~18.7 GiB, so ``--allow-large`` gates
that.  For real 35B weights use r1's converted GGUF and its model loader.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4exp_geometry as geo  # noqa: E402
import export_qwen4exp_banks as exporter  # noqa: E402

LARGE_LIMIT = 2 << 30


def pattern(name: str, nbytes: int, seed: int) -> np.ndarray:
    """Deterministic, per-bank, non-zero byte pattern of exactly nbytes."""
    if nbytes == 0:
        return np.zeros(0, dtype=np.int8)
    block = np.frombuffer(hashlib.sha256(f"{seed}:{name}:{nbytes}".encode()).digest(),
                          dtype=np.uint8)
    reps = nbytes // block.size + 1
    return np.tile(block, reps)[:nbytes].view(np.int8)


def descriptors(args) -> dict[str, dict]:
    if args.profile or args.config:
        g = geo.load(args.config, args.profile)
    else:
        g = exporter.selftest_geometry()
    weights = g.weights()
    return {n: {"bytes": int(weights[n]["bytes"]), "shape": weights[n]["shape"]}
            for n in g.bank_weights()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, help="HF config.json")
    ap.add_argument("--profile", choices=("flash", "q35b"), help="built-in geometry")
    ap.add_argument("--seed", type=int, default=0xA35)
    ap.add_argument("--allow-large", action="store_true",
                    help="permit a fake GGUF larger than 2 GiB (GGUFWriter keeps it in RAM)")
    args = ap.parse_args()

    try:
        import gguf
    except ImportError as e:
        raise SystemExit(f"needs the gguf package (PYTHONPATH=gguf-py): {e}")

    descs = descriptors(args)
    total = sum(d["bytes"] for d in descs.values())
    if total > LARGE_LIMIT and not args.allow_large:
        raise SystemExit(
            f"fake GGUF would be {total / 2**30:.2f} GiB (> 2 GiB); GGUFWriter holds it in "
            f"RAM. Pass --allow-large, or use r1's real GGUF for a full-size export.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.out), "qwen4exp")
    for name, d in descs.items():
        writer.add_tensor(name, pattern(name, d["bytes"], args.seed))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.out}: {len(descs)} bank tensors, "
          f"{total} bytes ({total / 2**20:.3f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

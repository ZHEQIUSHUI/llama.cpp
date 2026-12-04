#!/usr/bin/env python3
"""Write Qwen4-35B-A3B's ``qwen4exp.json`` and flat RoPE sidecar from a GGUF.

For text-only Qwen4 the three mRoPE grids have identical position ids, so the
reference recomposition is the identity.  The reference duplicates the 32
frequency values to a 64-wide partial-rotary tensor; the kernel sidecar stores
only the first (non-duplicated) 32 columns, matching qwen38's existing format.
The reference emits BF16 cos/sin, so the F32 sidecar preserves those
BF16-rounded values exactly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def read_ple(gguf_path: Path) -> tuple[int, int, dict]:
    import gguf

    reader = gguf.GGUFReader(str(gguf_path))
    fields = reader.fields

    def scalar(name: str):
        return int(fields[name].contents())

    def vector(name: str) -> list[int]:
        return [int(x) for x in fields[name].contents()]

    table = next((t for t in reader.tensors if t.name.startswith("per_layer_token_embd")), None)
    if table is None:
        raise SystemExit(f"{gguf_path}: no per_layer_token_embd tensor")
    row_elems = int(table.shape[0])
    rows = int(table.shape[1])
    meta = {
        "ngram_size": scalar("qwen4exp.ple.ngram_size"),
        "heads_per_ngram": scalar("qwen4exp.ple.heads_per_ngram"),
        "eos_token_id": scalar("qwen4exp.ple.eos_token_id"),
        "image_token_id": scalar("qwen4exp.ple.image_token_id"),
        "layer_multipliers": vector("qwen4exp.ple.layer_multipliers"),
        "head_offsets": vector("qwen4exp.ple.head_offsets"),
        "head_vocab_sizes": vector("qwen4exp.ple.head_vocab_sizes"),
        "row_elems": row_elems,
    }
    return row_elems, rows, meta


def make_rope(config_path: Path, context: int) -> np.ndarray:
    cfg = json.loads(config_path.read_text())
    cfg = cfg.get("text_config", cfg)
    head_dim = int(cfg["head_dim"])
    partial = float(cfg["rope_parameters"].get("partial_rotary_factor", 1.0))
    native_rotary = int(head_dim * partial)
    rotary = native_rotary // 2
    if native_rotary != 64 or rotary != 32:
        raise SystemExit(
            f"expected native rotary 64 / sidecar 32, got {native_rotary} / {rotary}")
    if cfg["rope_parameters"].get("rope_type", "default") != "default":
        raise SystemExit("only the default RoPE scaling is implemented")
    if cfg["rope_parameters"].get("mrope_section") != [11, 11, 10]:
        raise SystemExit(f"unexpected mrope_section: {cfg['rope_parameters'].get('mrope_section')}")

    theta = float(cfg["rope_parameters"]["rope_theta"])
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, native_rotary, 2, dtype=torch.float32) / native_rotary)
    )
    freqs = torch.arange(context, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos = torch.cos(freqs).to(torch.bfloat16).float()
    sin = torch.sin(freqs).to(torch.bfloat16).float()
    # The reference cats the 32 values with themselves for a 64-wide tensor;
    # the kernel consumes only the first copy.
    cos = cos.numpy()
    sin = sin.numpy()
    if cos.shape != (context, rotary):
        raise AssertionError((cos.shape, context, rotary))
    return np.concatenate((cos.astype("<f4").reshape(-1), sin.astype("<f4").reshape(-1)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--context", type=int, default=4096)
    args = ap.parse_args()

    row, rows, meta = read_ple(args.gguf)
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "qwen4exp.json").write_text(json.dumps(meta, indent=1) + "\n")
    rope = make_rope(args.config, args.context)
    rope.tofile(args.outdir / "rope.bin")
    print(
        f"wrote {args.outdir / 'qwen4exp.json'}: row_elems={row} ple_vocab={rows} "
        f"heads={len(meta['head_offsets'])}"
    )
    print(f"wrote {args.outdir / 'rope.bin'} {rope.nbytes} bytes (context={args.context})")


if __name__ == "__main__":
    main()

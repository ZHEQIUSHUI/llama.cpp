#!/usr/bin/env python3
"""Exporter weight loader for the fake GGUF produced by qwen4exp_fake_gguf.py.

Every tensor in that GGUF is one runtime bank, named after the bank and sized to
the bank descriptor, so the loader is a plain name -> raw-bytes map.  A model
specific loader (r1's converter) replaces this when the real GGUF lands: it
slices the real tensors and returns the same mapping.
"""

from __future__ import annotations


def load(path: str) -> dict[str, bytes]:
    import gguf

    reader = gguf.GGUFReader(str(path))
    out: dict[str, bytes] = {}
    for tensor in reader.tensors:
        if tensor.name in out:
            raise SystemExit(f"{path}: duplicate tensor {tensor.name}")
        out[tensor.name] = bytes(tensor.data)
    return out

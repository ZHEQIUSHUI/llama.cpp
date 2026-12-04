#!/usr/bin/env python3
"""Exporter loader for the Qwen4-35B-A3B runtime banks.

This is the model-specific adapter expected by llama_host's
``export_qwen4exp_banks.py --loader``.  It reuses the kernel repository's
already verified GGUF -> bank slicing (expert super-block split, GDN V-head
reorder, MXFP8 code/scale split) with ``Q4_CONFIG=35b_a3b``.  The kernel tree is
only imported and never modified.

Set ``Q4A35_KERNEL_PY`` if the kernel checkout is not at its default location.
The loader converts one tensor at a time and drops the torch value immediately,
so the peak stays close to one copy of the 18.7 GiB bank set.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


DEFAULT_KERNEL_PY = Path(
    "/data/junda/work/qsmall/q4a35/npu-q38/sgl-kernel-axera/python"
)


def _kernel_python() -> Path:
    path = Path(os.environ.get("Q4A35_KERNEL_PY", DEFAULT_KERNEL_PY))
    if not path.is_dir():
        raise RuntimeError(f"Q4A35_KERNEL_PY does not exist: {path}")
    return path


def _raw_bytes(value) -> bytes:
    import torch

    if value.dtype == torch.bfloat16:
        # numpy has no native bf16 dtype; uint16 preserves the exact bit pattern.
        return value.view(torch.uint16).contiguous().numpy().tobytes()
    if value.dtype in (
        torch.float8_e4m3fn,
        torch.float8_e8m0fnu,
        torch.float4_e2m1fn_x2,
        torch.uint8,
    ):
        return value.view(torch.uint8).contiguous().numpy().tobytes()
    if value.dtype == torch.float32:
        return value.contiguous().numpy().tobytes()
    raise TypeError(f"unsupported bank dtype {value.dtype}")


def load(path: str) -> dict[str, bytes]:
    """Return ``{bank_name: exact raw bytes}`` for the 40-layer 35B text model."""

    os.environ["Q4_CONFIG"] = "35b_a3b"
    kernel_py = str(_kernel_python())
    if kernel_py not in sys.path:
        sys.path.insert(0, kernel_py)

    from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE
    from sgl_kernel_axera.models.qwen38_fn.weights import load_runtime_weights

    if ACTIVE.num_layers != 40 or ACTIVE.num_experts != 256:
        raise RuntimeError(f"wrong Q4_CONFIG geometry: {ACTIVE}")

    tensors = load_runtime_weights(
        str(path),
        layers=list(range(ACTIVE.num_layers)),
        with_moe=True,
        with_experts=True,
        with_head=True,
    )

    out: dict[str, bytes] = {}
    for name in sorted(tensors):
        value = tensors.pop(name)
        if value is None or not hasattr(value, "dtype"):
            # ``_has_all_blocks`` is a boolean marker, not a bank.
            continue
        out[name] = _raw_bytes(value)
        del value
    del tensors
    return out

#!/usr/bin/env python3
"""Verify the ModelOpt NVFP4 checkpoint layout against GGML NVFP4.

The check is byte-oriented: ModelOpt's packed nibbles and E4M3 block scales
are fed through the converter's repacker, then both the checkpoint and the
repacked GGML blocks are dequantised to FP32 and compared element by element.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gguf-py"))

from conversion.base import ModelBase  # noqa: E402
from gguf.quants import GGMLQuantizationType, NVFP4  # noqa: E402


E2M1 = np.asarray(
    [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
    dtype=np.float32,
)


def modelopt_codes(packed: np.ndarray) -> np.ndarray:
    rows, half_k = packed.shape
    if half_k % 8:
        raise ValueError(f"packed width {half_k} is not a multiple of 8")
    words = packed.reshape(rows, half_k // 8, 8)
    pairs = np.stack((words & 0x0F, words >> 4), axis=-1)
    return pairs.reshape(rows, half_k * 2)


def ggml_codes(raw: np.ndarray) -> np.ndarray:
    rows, packed_width = raw.shape
    if packed_width % 36:
        raise ValueError(f"GGML width {packed_width} is not a multiple of 36")
    blocks = raw.reshape(rows, packed_width // 36, 36)
    qs = blocks[:, :, 4:].reshape(rows, -1, 4, 8)
    lo = qs & 0x0F
    hi = qs >> 4
    return np.concatenate((lo, hi), axis=-1).reshape(rows, -1)


def ggml_scales(raw: np.ndarray) -> np.ndarray:
    rows, packed_width = raw.shape
    blocks = raw.reshape(rows, packed_width // 36, 36)
    return blocks[:, :, :4].reshape(rows, -1)


def f32_bits(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)


def ulp_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ai = f32_bits(a).astype(np.int64)
    bi = f32_bits(b).astype(np.int64)
    ai = np.where(ai & 0x80000000, 0x80000000 - ai, ai)
    bi = np.where(bi & 0x80000000, 0x80000000 - bi, bi)
    return np.abs(ai - bi)


def load_tensor(handles, name: str):
    for handle in handles.values():
        if name in handle.keys():
            return handle.get_tensor(name)
    raise KeyError(name)


def find_tensor_files(root: Path) -> dict[str, object]:
    paths = sorted(root.glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"no safetensors under {root}")
    return {str(path): safe_open(str(path), framework="pt", device="cpu") for path in paths}


def compare_one(handles, prefix: str) -> dict:
    weight = load_tensor(handles, prefix + ".weight")
    scale = load_tensor(handles, prefix + ".weight_scale")
    scale2 = load_tensor(handles, prefix + ".weight_scale_2")
    if weight.dtype != __import__("torch").uint8:
        raise TypeError(f"{prefix}: weight dtype {weight.dtype}, expected uint8")
    if scale.numel() != weight.shape[0] * (weight.shape[1] * 2 // 16):
        raise ValueError(f"{prefix}: scale shape {tuple(scale.shape)} does not match {tuple(weight.shape)}")
    if scale2.numel() != 1:
        raise ValueError(f"{prefix}: scale2 shape {tuple(scale2.shape)} is not scalar")

    packed = weight.numpy()
    scale_bytes = scale.view(__import__("torch").uint8).numpy()
    global_scale = float(scale2.float().item())

    raw, logical_shape = ModelBase._nvfp4_pack(weight, scale)
    model_codes = modelopt_codes(packed)
    packed_codes = ggml_codes(raw)
    if not np.array_equal(model_codes, packed_codes):
        raise AssertionError(f"{prefix}: ModelOpt and GGML nibble codes differ")

    model_scale_bytes = scale_bytes & 0x7F
    packed_scale_bytes = ggml_scales(raw)
    if not np.array_equal(model_scale_bytes, packed_scale_bytes):
        raise AssertionError(f"{prefix}: ModelOpt and GGML block scales differ")

    scale_f32 = scale.float().numpy()
    decoded_scale = np.repeat(scale_f32, 16, axis=1) * np.float32(global_scale)
    model_f32 = (E2M1[model_codes] * decoded_scale).astype(np.float32)
    gguf_blocks = raw.reshape(-1, 36)
    gguf_f32 = NVFP4.dequantize_blocks(gguf_blocks).astype(np.float32) * np.float32(global_scale)
    gguf_f32 = gguf_f32.reshape(logical_shape)

    diff = np.abs(model_f32.astype(np.float64) - gguf_f32.astype(np.float64))
    ulp = ulp_diff(model_f32, gguf_f32)
    n = model_f32.size
    exact = int(np.count_nonzero(diff == 0.0))
    one_ulp = int(np.count_nonzero(ulp <= 1))
    sign_bits = int(np.count_nonzero(scale_bytes & 0x80))
    return {
        "tensor": prefix,
        "weight_shape": list(packed.shape),
        "logical_shape": list(logical_shape),
        "scale_shape": list(scale_bytes.shape),
        "scale2": global_scale,
        "elements": n,
        "nibbles_exact": bool(np.array_equal(model_codes, packed_codes)),
        "block_scales_exact": bool(np.array_equal(model_scale_bytes, packed_scale_bytes)),
        "scale_sign_bits": sign_bits,
        "exact": exact,
        "within_1_ulp": one_ulp,
        "max_abs": float(diff.max(initial=0.0)),
        "max_ulp": int(ulp.max(initial=0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--layers", default="0,20,39")
    ap.add_argument("--experts", default="0,1,100,255")
    ap.add_argument("--report")
    a = ap.parse_args()

    root = Path(a.model)
    layers = [int(x) for x in a.layers.split(",") if x]
    experts = [int(x) for x in a.experts.split(",") if x]
    handles = find_tensor_files(root)
    results = []
    try:
        for layer in layers:
            for expert in experts:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    prefix = (
                        "model.language_model."
                        f"layers.{layer}.mlp.experts.{expert}.{proj}"
                    )
                    result = compare_one(handles, prefix)
                    results.append(result)
                    print(
                        f"{prefix}: shapes={result['weight_shape']}->{result['logical_shape']} "
                        f"exact={result['exact']}/{result['elements']} "
                        f"<=1ulp={result['within_1_ulp']}/{result['elements']} "
                        f"max_abs={result['max_abs']:.9g} max_ulp={result['max_ulp']}",
                        flush=True,
                    )
    finally:
        for handle in handles.values():
            handle.__exit__(None, None, None)

    bad = [r for r in results if not r["nibbles_exact"] or not r["block_scales_exact"]
           or r["within_1_ulp"] != r["elements"]]
    summary = {
        "model": str(root),
        "tensors_checked": len(results),
        "nibbles_exact": all(r["nibbles_exact"] for r in results),
        "block_scales_exact": all(r["block_scales_exact"] for r in results),
        "all_within_1_ulp": not bad,
        "exact_elements": sum(r["exact"] for r in results),
        "elements": sum(r["elements"] for r in results),
        "max_abs": max((r["max_abs"] for r in results), default=0.0),
        "max_ulp": max((r["max_ulp"] for r in results), default=0),
        "scale_sign_bits": sum(r["scale_sign_bits"] for r in results),
        "results": results,
    }
    if a.report:
        with open(a.report, "w") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=1))
    if bad:
        raise SystemExit(f"{len(bad)} tensor(s) failed the <=1 ULP requirement")


if __name__ == "__main__":
    main()

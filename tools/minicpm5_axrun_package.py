#!/usr/bin/env python3
"""Build one real-weight MiniCPM5 kernel axrun package.

The package contains the compiled axmodel, every kernel input as a raw
``.bin`` slice from the exported weight bank, a deterministic Torch
reference, and the axrun/verify/cmp scripts.  It is intentionally one
kernel: the board check is kernel arithmetic against the CPU reference,
not a model-level generation test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minicpm5_geometry as geo  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "npu-m15" / "ax-kernels"))
from ax_kernels.tests.references.qwen3.attention import ref_attn_layer  # noqa: E402


def bf16_bits(x: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype(np.uint16)


def bank_slice(idx: dict, bank_file: Path, name: str, layer: int | None,
               sub: int | None = None) -> np.ndarray:
    b = idx["banks"][name]
    dtype = b["dtype"]
    shape = list(b["shape"])
    off = int(b["off"])
    nbytes = int(b["bytes"])
    if layer is not None and len(shape) and shape[0] in (28, 27, 1):
        take = shape[0]
        if layer >= take:
            raise SystemExit(f"{name}: layer {layer} >= {take}")
        per = nbytes // take
        off += layer * per
        nbytes = per
        shape = shape[1:]
    if sub is not None:
        nbytes //= shape[0]
        off += sub * nbytes
        shape = shape[1:]
    dt = {"bf16": "<u2", "fp8": "u1", "e8m0": "u1", "f32": "<f4", "fp4": "u1"}[dtype]
    with open(bank_file, "rb") as fp:
        fp.seek(off)
        raw = fp.read(nbytes)
    if len(raw) != nbytes:
        raise SystemExit(f"{name}: short bank read {len(raw)} != {nbytes}")
    return np.frombuffer(raw, dtype=dt)


def _e4m3(values: np.ndarray) -> np.ndarray:
    import ml_dtypes
    return np.asarray(values, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)


def dequant_mx(data: np.ndarray, scale: np.ndarray, rows: int, width: int) -> torch.Tensor:
    raw = np.asarray(data, dtype=np.uint8).reshape(rows, width)
    exp = np.asarray(scale, dtype=np.uint8).reshape(rows, width // 32)
    value = _e4m3(raw) * np.exp2(exp.astype(np.float32) - 127).repeat(32, axis=1)
    return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))


def load_layer_weights(idx: dict, bank_file: Path, g: geo.Geometry, layer: int):
    def mx(prefix: str, rows: int, width: int):
        data = bank_slice(idx, bank_file, prefix, layer)
        scale = bank_slice(idx, bank_file, f"{prefix}_scale", layer)
        return dequant_mx(data, scale, rows, width), data, scale

    out = {}
    for name, rows, width in (
        ("w_q", g.q_rows, g.hidden),
        ("w_k", g.kv_rows, g.hidden),
        ("w_v", g.kv_rows, g.hidden),
        ("w_o", g.hidden, g.q_out),
    ):
        out[name], out[name + "_raw"], out[name + "_scale_raw"] = mx(name, rows, width)
        out[name + "_scale2_raw"] = bank_slice(
            idx, bank_file, name + "_scale2", layer)
    out["attn_norm"] = bank_slice(idx, bank_file, "attn_norm", layer)
    return out


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank-index", type=Path, required=True)
    ap.add_argument("--bank-file", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--axmodel", type=Path, required=True)
    ap.add_argument("--role", default="pre_attn")
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()

    if a.role != "pre_attn":
        raise SystemExit("this packager currently supports pre_attn")
    idx = json.loads(a.bank_index.read_text())
    manifest = json.loads(a.manifest.read_text())
    desc = manifest["kernels"][a.role]
    g = geo.load(a.config)
    rows = g.page_rows
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    w = load_layer_weights(idx, a.bank_file, g, a.layer)

    a.outdir.mkdir(parents=True, exist_ok=True)
    indir = a.outdir / "in"
    refdir = a.outdir / "ref"
    indir.mkdir(exist_ok=True)
    refdir.mkdir(exist_ok=True)

    cos = bank_slice(idx, a.bank_file, "cos", None).view("<f4").reshape(
        g.context, g.rotary // 2)
    sin = bank_slice(idx, a.bank_file, "sin", None).view("<f4").reshape(
        g.context, g.rotary // 2)
    attn_norm = torch.from_numpy(w["attn_norm"].reshape(g.hidden)).view(torch.bfloat16)
    x_f32 = rng.standard_normal((1, rows, g.hidden)).astype(np.float32) * 0.5
    x_bits = bf16_bits(x_f32)
    x = torch.from_numpy(x_bits.reshape(1, rows, g.hidden)).view(torch.bfloat16)
    position_ids = np.arange(g.context, dtype=np.int32)
    indices = np.zeros((g.max_pages,), dtype=np.int32)
    indptr = np.array([0, 0], dtype=np.int32)
    last_page_len = np.array([0], dtype=np.int32)
    kv_page_offset = np.array([0], dtype=np.uint32)
    q_norm = np.ones((g.head_dim,), dtype=np.float32)

    payload: dict[str, np.ndarray] = {
        "res_in": x_bits.reshape(-1),
        "attn_norm": w["attn_norm"],
        "q_norm_w": q_norm,
        "k_norm_w": q_norm,
        "cos": cos.reshape(-1),
        "sin": sin.reshape(-1),
        "position_ids": position_ids,
        "attn_cache": np.zeros(
            (g.max_pages, 2, g.page_rows, g.kv_heads, g.head_dim), dtype=np.uint16),
        "indptr": indptr,
        "indices": indices,
        "last_page_len": last_page_len,
        "kv_write_page_offset": kv_page_offset,
        "kv_page_out": np.zeros((2, g.page_rows, g.kv_heads, g.head_dim), dtype=np.uint16),
    }
    for name in ("w_q", "w_k", "w_v", "w_o"):
        payload[name] = w[name + "_raw"]
        payload[name + "_scale"] = w[name + "_scale_raw"]
        payload[name + "_scale2"] = w[name + "_scale2_raw"]

    inputs = []
    for d in desc["in"]:
        name = d["name"]
        if name not in payload:
            raise SystemExit(f"no payload for {name}")
        raw = np.ascontiguousarray(payload[name]).tobytes()
        if len(raw) != int(d["bytes"]):
            raise SystemExit(f"{name}: payload {len(raw)} != manifest {d['bytes']}")
        (indir / f"{name}.bin").write_bytes(raw)
        inputs.append({"name": name, "bytes": len(raw), "dtype": d["dtype"],
                       "shape": d["shape"]})

    ref_inputs = {
        "x": x,
        "x_norm_w": attn_norm,
        "w_q": w["w_q"], "w_scale_q": torch.ones(g.q_rows, 1),
        "w_scale2_q": torch.tensor(1.0),
        "w_k": w["w_k"], "w_scale_k": torch.ones(g.kv_rows, 1),
        "w_scale2_k": torch.tensor(1.0),
        "w_v": w["w_v"], "w_scale_v": torch.ones(g.kv_rows, 1),
        "w_scale2_v": torch.tensor(1.0),
        "w_o": w["w_o"], "w_scale_o": torch.ones(g.hidden, 1),
        "w_scale2_o": torch.tensor(1.0),
        "q_norm_w": torch.from_numpy(q_norm), "k_norm_w": torch.from_numpy(q_norm),
        "cos": torch.from_numpy(cos), "sin": torch.from_numpy(sin),
        "position_ids": torch.arange(rows, dtype=torch.int32),
    }
    ref_res, ref_k, ref_v, _ = ref_attn_layer(
        ref_inputs, attn_output_gate=True, apply_qk_norm=False,
        softmax_scale=g.head_dim ** -0.5,
    )
    ref_kv = torch.stack((ref_k[0], ref_v[0]), dim=0)
    outputs = []
    for d in desc["out"]:
        name = d["name"]
        if name == "res_out":
            value = ref_res
        elif name == "kv_page_out":
            value = ref_kv
        else:
            raise SystemExit(f"no reference for {name}")
        arr = value.contiguous().view(torch.uint16).numpy()
        (refdir / f"{name}.bin").write_bytes(arr.tobytes())
        outputs.append({"name": name, "bytes": int(d["bytes"]),
                        "dtype": d["dtype"], "shape": d["shape"]})
    (refdir / "meta.json").write_text(json.dumps(
        {"layer": a.layer, "role": a.role, "seed": a.seed, "outputs": outputs},
        indent=1) + "\n")

    axname = a.axmodel.name
    io = {
        "inputs": inputs,
        "outputs": outputs,
        "axmodel": axname,
        "axmodel_md5": md5(a.axmodel),
    }
    (a.outdir / "io.json").write_text(json.dumps(io, indent=1) + "\n")
    shutil.copy2(a.axmodel, a.outdir / axname)
    here = Path(__file__).resolve().parent.parent / "axrun"
    for name in ("verify.py", "cmp.py", "run.sh"):
        shutil.copy2(here / name, a.outdir / name)
    (a.outdir / "run.sh").chmod(0o755)
    print(f"{a.outdir}: {len(inputs)} inputs, {len(outputs)} outputs, "
          f"in {sum(d['bytes'] for d in inputs) / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()

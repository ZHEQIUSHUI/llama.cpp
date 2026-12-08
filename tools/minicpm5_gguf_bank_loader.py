#!/usr/bin/env python3
"""Load MiniCPM5 GGUF tensors into the manifest bank layout.

The loader accepts the BF16 converter output and, for already quantised GGUF,
also accepts MXFP8 dense / NVFP4 expert tensors.  It returns full layer banks
as bytes; ``minicpm5_bank_export.py`` writes and byte-verifies them.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import ml_dtypes
import numpy as np

from gguf.constants import GGMLQuantizationType as QT

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "axera"))
import minicpm5_geometry as geo  # noqa: E402


def _reader(path):
    import gguf
    return gguf.GGUFReader(path)


def _bf16(raw: np.ndarray) -> np.ndarray:
    u = np.asarray(raw).view("<u2")
    return (u.astype(np.uint32) << 16).view(np.float32)


def _f32(t) -> np.ndarray:
    return np.asarray(t.data, dtype=np.float32)


def _f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even F32 -> BF16 storage bits."""
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _norm_bf16(t) -> np.ndarray:
    if _is(t, "BF16"):
        return np.asarray(t.data, dtype=np.uint8).view("<u2").reshape(-1)
    return _f32_to_bf16_bits(_f32(t).reshape(-1))


def _mx_quant(x: np.ndarray):
    from qwen4exp_nvfp4_gguf import quant_slice_mxfp8
    packed, _ = quant_slice_mxfp8(np.ascontiguousarray(x, dtype=np.float32))
    n, k = x.shape
    b = packed.reshape(n, k // 32, 33)
    return np.ascontiguousarray(b[:, :, 1:]).reshape(n, k), \
        np.ascontiguousarray(b[:, :, 0]).reshape(n, k // 32)


def _nv_quant(x: np.ndarray):
    from qwen4exp_nvfp4_gguf import quant_slice
    if x.ndim != 2:
        raise ValueError(f"NVFP4 expert slice must be 2D, got {x.shape}")
    packed, scale2, _ = quant_slice(np.ascontiguousarray(x, dtype=np.float32))
    n, k = x.shape
    b = packed.reshape(n, k // 64, 36)
    return np.ascontiguousarray(b[:, :, 4:]).reshape(n, k // 2), \
        np.ascontiguousarray(b[:, :, :4]).reshape(n, k // 16), np.float32(scale2)


def _is(t, name: str) -> bool:
    return t.tensor_type == getattr(QT, name)


def _mx_unpack(t):
    """GGUF MXFP8 [*, rows, K/32*33] -> bank data [*, rows, K], scale [*, rows, K/32]."""
    raw = np.asarray(t.data, dtype=np.uint8)
    rows, width = int(t.data.shape[-2]), int(t.data.shape[-1])
    nblk = width // 33
    if nblk * 33 != width:
        raise SystemExit(f"{t.name}: MXFP8 row width {width} is not a multiple of 33")
    b = raw.reshape(*raw.shape[:-2], rows, nblk, 33)
    return (np.ascontiguousarray(b[..., 1:]).reshape(*raw.shape[:-2], rows, nblk * 32),
            np.ascontiguousarray(b[..., 0]).reshape(*raw.shape[:-2], rows, nblk))


def _nv_unpack(t):
    """GGUF NVFP4 [*, rows, K/64*36] -> raw bank data [*, rows, K/2] and scales.

    The data bytes keep GGUF's subgroup order: eight low-nibble values then
    eight high-nibble values.  The MiniCPM5 host loader converts this to AX's
    consecutive low/high-nibble order in memory without changing values.
    """
    raw = np.asarray(t.data, dtype=np.uint8)
    rows, width = int(t.data.shape[-2]), int(t.data.shape[-1])
    nblk = width // 36
    if nblk * 36 != width:
        raise SystemExit(f"{t.name}: NVFP4 row width {width} is not a multiple of 36")
    b = raw.reshape(*raw.shape[:-2], rows, nblk, 36)
    return (np.ascontiguousarray(b[..., 4:]).reshape(*raw.shape[:-2], rows, nblk * 32),
            np.ascontiguousarray(b[..., :4]).reshape(*raw.shape[:-2], rows, nblk * 4))


def _tensor_map(r):
    return {t.name: t for t in r.tensors}


def _layer_name(name: str) -> tuple[int, str] | None:
    m = re.match(r"blk\.(\d+)\.(.+)", name)
    return (int(m.group(1)), m.group(2)) if m else None


def _quant_dense(x: np.ndarray):
    return _mx_quant(x)


def _put(arr: np.ndarray, layer: int, dst: np.ndarray) -> None:
    dst[layer] = arr


def _rope_tables(g: geo.Geometry) -> tuple[np.ndarray, np.ndarray]:
    half = g.rotary // 2
    inv = 1.0 / (g.rope_theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / g.rotary))
    pos = np.arange(g.context, dtype=np.float64)[:, None]
    angles = pos * inv[None, :]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def load(gguf_path: str, config_path: str | None = None) -> dict[str, bytes]:
    r = _reader(gguf_path)
    g = geo.load(config_path)
    ts = _tensor_map(r)
    W = g.weights()
    out: dict[str, np.ndarray] = {n: np.zeros(tuple(d["shape"]),
        dtype={"bf16": np.uint16, "f32": np.float32, "fp8": np.uint8,
               "e8m0": np.uint8, "fp4": np.uint8}[
                   {v: k for k, v in geo.DTYPE_CODE.items()}[d["dtype"]]])
        for n, d in W.items()}

    def get(name: str):
        if name not in ts:
            raise SystemExit(f"GGUF has no {name}")
        return ts[name]

    def dense_rows(name: str, rows: int, width: int):
        t = get(name)
        if _is(t, "MXFP8"):
            data, scale = _mx_unpack(t)
            return data.reshape(rows, width), scale.reshape(rows, width // 32)
        if _is(t, "BF16"):
            x = _bf16(t.data)
        elif _is(t, "F32"):
            x = np.asarray(t.data, dtype=np.float32)
        else:
            raise SystemExit(f"{name}: expected BF16/F32/MXFP8 dense tensor, got {t.tensor_type}")
        return _quant_dense(x.reshape(rows, width))

    # Embeddings and final norm/head.
    out["output_norm"] = _norm_bf16(get("output_norm.weight"))
    out["cos"], out["sin"] = _rope_tables(g)
    hw, hs = dense_rows("output.weight", g.vocab, g.hidden)
    out["lm_head"][0], out["lm_head_scale"][0] = hw, hs
    out["lm_head_scale2"][0] = 1.0

    for layer in range(g.n_layers):
        pre = f"blk.{layer}."
        out["attn_norm"][layer] = _norm_bf16(get(pre + "attn_norm.weight"))
        out["ffn_norm"][layer] = _norm_bf16(get(pre + "ffn_norm.weight"))

        q, q_s = dense_rows(pre + "attn_q.weight", g.q_out, g.hidden)
        gate, gate_s = dense_rows(pre + "attn_gate.weight", g.q_out, g.hidden)
        packed = np.empty((g.q_rows, g.hidden), dtype=q.dtype)
        packed_s = np.empty((g.q_rows, g.hidden // 32), dtype=q_s.dtype)
        for h in range(g.attn_heads):
            a = slice(h * g.head_dim, (h + 1) * g.head_dim)
            packed[h * 2 * g.head_dim:(h * 2 + 1) * g.head_dim] = q[a]
            packed[(h * 2 + 1) * g.head_dim:(h * 2 + 2) * g.head_dim] = gate[a]
            packed_s[h * 2 * g.head_dim:(h * 2 + 1) * g.head_dim] = q_s[a]
            packed_s[(h * 2 + 1) * g.head_dim:(h * 2 + 2) * g.head_dim] = gate_s[a]
        out["w_q"][layer], out["w_q_scale"][layer] = packed, packed_s
        out["w_q_scale2"][layer] = 1.0
        for short, tensor in (("k", "attn_k.weight"), ("v", "attn_v.weight")):
            w, s = dense_rows(pre + tensor, g.kv_rows, g.hidden)
            out[f"w_{short}"][layer], out[f"w_{short}_scale"][layer] = w, s
            out[f"w_{short}_scale2"][layer] = 1.0
        w, s = dense_rows(pre + "attn_output.weight", g.hidden, g.q_out)
        out["w_o"][layer], out["w_o_scale"][layer] = w, s
        out["w_o_scale2"][layer] = 1.0

        if layer < g.dense_layers:
            for bank, tensor, rows, width in (
                ("dense_gate", "ffn_gate.weight", g.dense_inter, g.hidden),
                ("dense_up", "ffn_up.weight", g.dense_inter, g.hidden),
                ("dense_down", "ffn_down.weight", g.hidden, g.dense_inter),
            ):
                w, s = dense_rows(pre + tensor, rows, width)
                out[bank][layer], out[f"{bank}_scale"][layer] = w, s
                out[f"{bank}_scale2"][layer] = 1.0
            continue

        mi = layer - g.dense_layers
        route_t = get(pre + "ffn_gate_inp.weight")
        if _is(route_t, "MXFP8"):
            route_raw, route_scale = _mx_unpack(route_t)
            route_f32 = (
                route_raw.reshape(g.experts, g.hidden).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
                * np.exp2(route_scale.astype(np.float32) - 127).repeat(32, axis=1)
            )
            route = _f32_to_bf16_bits(route_f32)
        elif _is(route_t, "BF16"):
            route = _f32_to_bf16_bits(_bf16(route_t.data).reshape(g.experts, g.hidden))
        else:
            route = _f32_to_bf16_bits(_f32(route_t).reshape(g.experts, g.hidden))
        out["moe_route"][mi] = route
        out["moe_route_scale"][mi] = 1.0
        out["moe_route_scale2"][mi] = 1.0
        out["moe_correction_bias"][mi] = _f32(get(pre + "exp_probs_b.bias"))
        for bank, tensor, rows, width in (
            ("shared_gate", "ffn_gate_shexp.weight", g.shared_inter, g.hidden),
            ("shared_up", "ffn_up_shexp.weight", g.shared_inter, g.hidden),
            ("shared_down", "ffn_down_shexp.weight", g.hidden, g.shared_inter),
        ):
            w, s = dense_rows(pre + tensor, rows, width)
            out[bank][mi], out[f"{bank}_scale"][mi] = w, s
            out[f"{bank}_scale2"][mi] = 1.0
        gate_t = get(pre + "ffn_gate_exps.weight")
        up_t = get(pre + "ffn_up_exps.weight")
        down_t = get(pre + "ffn_down_exps.weight")
        if _is(gate_t, "NVFP4") and _is(up_t, "NVFP4") and _is(down_t, "NVFP4"):
            gate_d, gate_s = _nv_unpack(gate_t)
            up_d, up_s = _nv_unpack(up_t)
            down_d, down_s = _nv_unpack(down_t)
            out["expert_gate"][mi] = np.concatenate((gate_d, up_d), axis=1)
            out["expert_gate_scale"][mi] = np.concatenate((gate_s, up_s), axis=1)
            gate_s2 = _f32(get(pre + "ffn_gate_exps.scale"))
            up_s2 = _f32(get(pre + "ffn_up_exps.scale"))
            out["expert_gate_scale2"][mi, :, 0] = gate_s2
            out["expert_gate_scale2"][mi, :, 1] = up_s2
            out["expert_down"][mi] = down_d
            out["expert_down_scale"][mi] = down_s
            out["expert_down_scale2"][mi] = _f32(get(pre + "ffn_down_exps.scale"))
        else:
            gate = _bf16(gate_t.data).reshape(g.experts, g.moe_inter, g.hidden)
            up = _bf16(up_t.data).reshape(g.experts, g.moe_inter, g.hidden)
            down = _bf16(down_t.data).reshape(g.experts, g.hidden, g.moe_inter)
            for e in range(g.experts):
                qb, qs, s2 = _nv_quant(np.concatenate((gate[e], up[e]), axis=0))
                out["expert_gate"][mi, e] = qb
                out["expert_gate_scale"][mi, e] = qs
                out["expert_gate_scale2"][mi, e, :] = s2
                qb, qs, s2 = _nv_quant(down[e])
                out["expert_down"][mi, e] = qb
                out["expert_down_scale"][mi, e] = qs
                out["expert_down_scale2"][mi, e] = s2

    # Caches are runtime state; zero-filled bank slices are intentional.
    return {n: np.ascontiguousarray(v).tobytes() for n, v in out.items()}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--config")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    m = load(a.gguf, a.config)
    if a.list:
        for k, v in sorted(m.items()):
            print(k, len(v))
    else:
        print(f"loaded {len(m)} banks from {a.gguf}")


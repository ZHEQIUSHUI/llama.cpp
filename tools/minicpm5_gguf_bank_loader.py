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

import numpy as np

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


def _tensor_map(r):
    return {t.name: t for t in r.tensors}


def _layer_name(name: str) -> tuple[int, str] | None:
    m = re.match(r"blk\.(\d+)\.(.+)", name)
    return (int(m.group(1)), m.group(2)) if m else None


def _quant_dense(x: np.ndarray):
    return _mx_quant(x)


def _put(arr: np.ndarray, layer: int, dst: np.ndarray) -> None:
    dst[layer] = arr


def load(gguf_path: str, config_path: str | None = None) -> dict[str, bytes]:
    r = _reader(gguf_path)
    g = geo.load(config_path)
    ts = _tensor_map(r)
    W = g.weights()
    out: dict[str, np.ndarray] = {n: np.zeros(tuple(d["shape"]),
        dtype={"bf16": np.uint8, "f32": np.float32, "fp8": np.uint8,
               "e8m0": np.uint8, "fp4": np.uint8}[
                   {v: k for k, v in geo.DTYPE_CODE.items()}[d["dtype"]]])
        for n, d in W.items()}

    def get(name: str):
        if name not in ts:
            raise SystemExit(f"GGUF has no {name}")
        return ts[name]

    def dense(src: np.ndarray):
        return _quant_dense(src.astype(np.float32))

    # Embeddings and final norm/head.
    tok = get("token_embd.weight")
    out["token_embd"] = np.ascontiguousarray(tok.data).reshape(g.vocab, g.hidden * 2)
    out["output_norm"] = _f32(get("output_norm.weight"))
    head = get("output.weight")
    hw, hs = dense(_bf16(head.data).reshape(g.vocab, g.hidden))
    out["lm_head"][0], out["lm_head_scale"][0] = hw, hs
    out["lm_head_scale2"][0] = 1.0

    for layer in range(g.n_layers):
        pre = f"blk.{layer}."
        out["attn_norm"][layer] = _f32(get(pre + "attn_norm.weight"))
        out["ffn_norm"][layer] = _f32(get(pre + "ffn_norm.weight"))

        q = _bf16(get(pre + "attn_q.weight").data).reshape(g.q_out, g.hidden)
        gate = _bf16(get(pre + "attn_gate.weight").data).reshape(g.q_out, g.hidden)
        packed = np.empty((g.q_rows, g.hidden), dtype=np.float32)
        for h in range(g.attn_heads):
            a = slice(h * g.head_dim, (h + 1) * g.head_dim)
            packed[h * 2 * g.head_dim:(h * 2 + 1) * g.head_dim] = q[a]
            packed[(h * 2 + 1) * g.head_dim:(h * 2 + 2) * g.head_dim] = gate[a]
        qw, qs = dense(packed)
        out["w_q"][layer], out["w_q_scale"][layer] = qw, qs
        out["w_q_scale2"][layer] = 1.0
        for short, tensor in (("k", "attn_k.weight"), ("v", "attn_v.weight")):
            w, s = dense(_bf16(get(pre + tensor).data).reshape(g.kv_rows, g.hidden))
            out[f"w_{short}"][layer], out[f"w_{short}_scale"][layer] = w, s
            out[f"w_{short}_scale2"][layer] = 1.0
        w, s = dense(_bf16(get(pre + "attn_output.weight").data).reshape(g.hidden, g.q_out))
        out["w_o"][layer], out["w_o_scale"][layer] = w, s
        out["w_o_scale2"][layer] = 1.0

        if layer < g.dense_layers:
            for bank, tensor, rows, width in (
                ("dense_gate", "ffn_gate.weight", g.dense_inter, g.hidden),
                ("dense_up", "ffn_up.weight", g.dense_inter, g.hidden),
                ("dense_down", "ffn_down.weight", g.hidden, g.dense_inter),
            ):
                w, s = dense(_bf16(get(pre + tensor).data).reshape(rows, width))
                out[bank][layer], out[f"{bank}_scale"][layer] = w, s
                out[f"{bank}_scale2"][layer] = 1.0
            continue

        mi = layer - g.dense_layers
        route = _f32(get(pre + "ffn_gate_inp.weight"))
        rw, rs = dense(route)
        out["moe_route"][mi], out["moe_route_scale"][mi] = rw, rs
        out["moe_route_scale2"][mi] = 1.0
        out["moe_correction_bias"][mi] = _f32(get(pre + "exp_probs_b.bias"))
        for bank, tensor, rows, width in (
            ("shared_gate", "ffn_gate_shexp.weight", g.shared_inter, g.hidden),
            ("shared_up", "ffn_up_shexp.weight", g.shared_inter, g.hidden),
            ("shared_down", "ffn_down_shexp.weight", g.hidden, g.shared_inter),
        ):
            w, s = dense(_bf16(get(pre + tensor).data).reshape(rows, width))
            out[bank][mi], out[f"{bank}_scale"][mi] = w, s
            out[f"{bank}_scale2"][mi] = 1.0
        for bank, tensor, rows, width in (
            ("expert_gate", "ffn_gate_exps.weight", g.moe_inter, g.hidden),
            ("expert_up", "ffn_up_exps.weight", g.moe_inter, g.hidden),
            ("expert_down", "ffn_down_exps.weight", g.hidden, g.moe_inter),
        ):
            src = _bf16(get(pre + tensor).data).reshape(g.experts, rows, width)
            for e in range(g.experts):
                qb, qs, s2 = _nv_quant(src[e])
                out[bank][mi, e] = qb
                out[f"{bank}_scale"][mi, e] = qs
                out[f"{bank}_scale2"][mi, e] = s2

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


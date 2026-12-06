#!/usr/bin/env python3
"""Configuration-driven geometry and ABI for MiniCPM5-15B-A2.5B.

The host-scheduled MiniCPM5 path has four kernel classes: gated attention,
the layer-0 dense MLP, the SPMD MoE, and the final RMSNorm + lm_head.  This
module is the single source of truth for the manifest and the real-weight bank
exporter.  It deliberately does not import the Qwen4 geometry: MiniCPM5 has a
single residual stream, gated attention and one leading dense layer.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


DTYPE_CODE = {"f32": 3, "i32": 6, "e8m0": 8, "bf16": 9, "fp8": 11, "fp4": 15}
DTYPE_WIDTH = {"f32": 4, "i32": 4, "bf16": 2, "e8m0": 1, "fp8": 1}


def tensor_bytes(dtype: str, shape) -> int:
    n = math.prod(int(v) for v in shape)
    if dtype == "fp4":
        return n
    return n * DTYPE_WIDTH[dtype]


def entry(name: str, dtype: str, shape) -> dict:
    shape = [int(v) for v in shape]
    return {"name": name, "dtype": DTYPE_CODE[dtype], "shape": shape,
            "bytes": tensor_bytes(dtype, shape)}


def _mx_scale_shape(rows: int, hidden: int) -> list[int]:
    if hidden % 32:
        raise ValueError(f"MXFP8 row width must be a multiple of 32, got {hidden}")
    return [rows, hidden // 32]


@dataclass
class Geometry:
    model_type: str = "minicpm5_moe"
    hidden: int = 2048
    n_layers: int = 28
    vocab: int = 130560
    attn_heads: int = 32
    kv_heads: int = 2
    head_dim: int = 128
    rotary: int = 128
    dense_inter: int = 8192
    dense_layers: int = 1
    experts: int = 160
    top_k: int = 16
    moe_inter: int = 512
    shared_inter: int = 512
    routed_scale: float = 3.66
    rms_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    context: int = 4352
    page_rows: int = 256
    max_pages: int = 17
    decode_cache_rows: int = 2304
    layer_types: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | None = None) -> "Geometry":
        g = cls()
        if path is None:
            g.layer_types = ["dense"] * g.dense_layers + ["moe"] * (g.n_layers - g.dense_layers)
            return g
        c = json.loads(path.read_text())
        g.model_type = c.get("model_type", g.model_type)
        g.hidden = int(c["hidden_size"])
        g.n_layers = int(c["num_hidden_layers"])
        g.vocab = int(c["vocab_size"])
        g.attn_heads = int(c["num_attention_heads"])
        g.kv_heads = int(c["num_key_value_heads"])
        g.head_dim = int(c.get("head_dim", g.hidden // g.attn_heads))
        g.rotary = g.head_dim
        g.dense_inter = int(c["intermediate_size"])
        g.dense_layers = int(c.get("first_k_dense_replace", 1))
        g.experts = int(c["n_routed_experts"])
        g.top_k = int(c["num_experts_per_tok"])
        g.moe_inter = int(c["moe_intermediate_size"])
        g.shared_inter = g.moe_inter * int(c.get("n_shared_experts", 1))
        g.routed_scale = float(c["routed_scaling_factor"])
        g.rms_eps = float(c["rms_norm_eps"])
        g.rope_theta = float(c.get("rope_theta", 5_000_000.0))
        g.layer_types = ["dense"] * g.dense_layers + ["moe"] * (g.n_layers - g.dense_layers)
        if not c.get("use_gated_attention", False):
            raise SystemExit("MiniCPM5 MoE requires use_gated_attention=true")
        if g.dense_layers * g.dense_inter == 0:
            raise SystemExit("MiniCPM5 requires at least one leading dense layer")
        return g

    @property
    def q_rows(self) -> int:
        return 2 * self.attn_heads * self.head_dim

    @property
    def kv_rows(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def q_out(self) -> int:
        return self.attn_heads * self.head_dim

    @property
    def n_moe(self) -> int:
        return sum(t == "moe" for t in self.layer_types)

    @property
    def n_dense(self) -> int:
        return sum(t == "dense" for t in self.layer_types)

    def model_config(self) -> dict:
        return {
            "model_type": self.model_type,
            "hidden": self.hidden,
            "vocab": self.vocab,
            "rotary": self.rotary,
            "n_layers": self.n_layers,
            "attn_heads": self.attn_heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "dense_inter": self.dense_inter,
            "dense_layers": self.dense_layers,
            "experts": self.experts,
            "top_k": self.top_k,
            "moe_inter": self.moe_inter,
            "shared_inter": self.shared_inter,
            "routed_scale": self.routed_scale,
            "rms_eps": self.rms_eps,
            "rope_theta": self.rope_theta,
            "context": self.context,
            "layer_types": list(self.layer_types),
        }

    def _mx(self, prefix: str, layer_dim: int, rows: int, width: int | None = None) -> dict:
        width = self.hidden if width is None else width
        return {
            f"{prefix}": entry(f"{prefix}", "fp8", [layer_dim, rows, width]),
            f"{prefix}_scale": entry(f"{prefix}_scale", "e8m0",
                                     [layer_dim, *_mx_scale_shape(rows, width)]),
            f"{prefix}_scale2": entry(f"{prefix}_scale2", "f32", [layer_dim, 1]),
        }

    def weights(self) -> dict[str, dict]:
        L, H = self.n_layers, self.hidden
        M, D = self.n_moe, self.dense_layers
        out: dict[str, dict] = {}
        # The dense-MLP and LM-head kernels require BF16 norm weights.
        out["attn_norm"] = entry("attn_norm", "bf16", [L, H])
        out["ffn_norm"] = entry("ffn_norm", "bf16", [L, H])
        out.update(self._mx("w_q", L, self.q_rows))
        out.update(self._mx("w_k", L, self.kv_rows))
        out.update(self._mx("w_v", L, self.kv_rows))
        out.update(self._mx("w_o", L, H, self.q_out))

        out.update(self._mx("dense_gate", D, self.dense_inter))
        out.update(self._mx("dense_up", D, self.dense_inter))
        out.update(self._mx("dense_down", D, H, self.dense_inter))

        # The validated SPMD router takes a BF16 matrix with one FP32
        # per-expert scale, not MX block scales.  The bank loader dequantises
        # the quantised GGUF router into this ABI.
        out["moe_route"] = entry("moe_route", "bf16", [M, self.experts, H])
        out["moe_route_scale"] = entry("moe_route_scale", "f32", [M, self.experts])
        out["moe_route_scale2"] = entry("moe_route_scale2", "f32", [M, 1])
        out["moe_correction_bias"] = entry("moe_correction_bias", "f32", [M, self.experts])
        out.update(self._mx("shared_gate", M, self.shared_inter))
        out.update(self._mx("shared_up", M, self.shared_inter))
        out.update(self._mx("shared_down", M, H, self.shared_inter))

        # The validated SPMD kernel consumes one packed [2I,H] slice per expert;
        # down remains [H,I].  Splitting gate/up here would make the manifest
        # advertise an ABI the kernel does not have.
        for prefix, rows, width in (
            ("expert_gate", 2 * self.moe_inter, H),
            ("expert_down", H, self.moe_inter),
        ):
            shape = [M, self.experts, rows, width // 2]
            out[prefix] = entry(prefix, "fp4", shape)
            # NVFP4 stores one E4M3 scale and one global f32 per expert.
            out[f"{prefix}_scale"] = entry(
                f"{prefix}_scale", "fp8",
                [M, self.experts, rows, width // 16])
            # The packed gate/up matrix keeps one global NVFP4 scale for each
            # half (the SPMD kernel reshapes scale2 to [experts, 2]); down has
            # one global scale per expert.
            s2 = 2 if prefix == "expert_gate" else 1
            out[f"{prefix}_scale2"] = entry(
                f"{prefix}_scale2", "f32",
                [M, self.experts] if s2 == 1 else [M, self.experts, s2])

        out["output_norm"] = entry("output_norm", "bf16", [H])
        out.update(self._mx("lm_head", 1, self.vocab))

        out["attn_cache"] = entry(
            "attn_cache", "bf16",
            [L, self.max_pages, 2, self.page_rows, self.kv_heads, self.head_dim])
        out["cos"] = entry("cos", "f32", [self.context, self.rotary // 2])
        out["sin"] = entry("sin", "f32", [self.context, self.rotary // 2])
        return out

    def state_banks(self) -> set[str]:
        return {"attn_cache"}

    def prefill_tiers(self) -> list[dict]:
        tiers = []
        for pages in (1, 4, 8, 16):
            rows = pages * self.page_rows
            t = {"pages": pages, "kernel": f"pre_moe_{rows}"}
            if pages in (1, 4):
                t["allowed_rows"] = [rows]
            tiers.append(t)
        return tiers

    def _layer_slice(self, name: str, layers: int) -> dict:
        """One layer's runtime weight/state slice from ``name``'s bank."""
        d = self.weights()[name]
        if not d["shape"] or d["shape"][0] != layers:
            raise KeyError(f"{name}: expected leading layer axis {layers}, got {d['shape']}")
        shape = d["shape"][1:]
        dtype = {v: k for k, v in DTYPE_CODE.items()}[d["dtype"]]
        return entry(name, dtype, shape)

    def _named_layer_slice(self, bank_name: str, io_name: str, layers: int) -> dict:
        """A layer slice whose kernel ABI name differs from its bank key."""
        d = self._layer_slice(bank_name, layers)
        d["name"] = io_name
        return d

    def _expert_layer_slice(self, name: str, layers: int) -> dict:
        """One expert-bank slice in the kernel's unpacked FP4x2 shape.

        The bank stores two E2M1 values per byte, so its last dimension is
        half the kernel's logical width.  The axmodel ABI reports the logical
        shape and half-byte element size; both sides have the same nSize.
        """
        d = self.weights()[name]
        if not d["shape"] or d["shape"][0] != layers:
            raise KeyError(f"{name}: expected leading layer axis {layers}, got {d['shape']}")
        shape = [d["shape"][1], d["shape"][2], d["shape"][3] * 2]
        n = math.prod(shape)
        if n % 2:
            raise KeyError(f"{name}: logical FP4 shape {shape} is not byte aligned")
        return {"name": name, "dtype": DTYPE_CODE["fp4"], "shape": shape,
                "bytes": n // 2}

    def kernel_descriptors(self, role: str) -> dict:
        H = self.hidden
        L, M = self.n_layers, self.n_moe
        rows = self.page_rows if role.startswith("pre_") else 1
        W = self.weights()

        def mx(prefix: str, layers: int = L) -> list[dict]:
            if prefix in ("expert_gate", "expert_down"):
                return [self._expert_layer_slice(prefix, layers),
                        self._layer_slice(f"{prefix}_scale", layers),
                        self._layer_slice(f"{prefix}_scale2", layers)]
            return [self._layer_slice(prefix, layers),
                    self._layer_slice(f"{prefix}_scale", layers),
                    self._layer_slice(f"{prefix}_scale2", layers)]

        if role in ("pre_attn", "dec_attn"):
            ins = [entry("res_in", "bf16", [1, rows, H]),
                   self._layer_slice("attn_norm", L)]
            for p in ("w_q", "w_k", "w_v", "w_o"):
                ins.extend(mx(p))
            ins.extend([
                entry("q_norm_w", "f32", [self.head_dim]),
                entry("k_norm_w", "f32", [self.head_dim]),
                entry("cos", "f32", [self.context, self.rotary // 2]),
                entry("sin", "f32", [self.context, self.rotary // 2]),
                entry("position_ids", "i32", [self.context]),
                entry("attn_cache", "bf16",
                      [self.max_pages, 2, self.page_rows, self.kv_heads, self.head_dim]),
                entry("indptr", "i32", [2]),
                entry("indices", "i32", [self.max_pages]),
                entry("last_page_len", "i32", [1]),
            ])
            outs = [entry("res_out", "bf16", [1, rows, H])]
            if role == "pre_attn":
                ins.append(entry("kv_write_page_offset", "i32", [1]))
                outs.append(entry("kv_page_out", "bf16",
                                  [2, self.page_rows, self.kv_heads, self.head_dim]))
            else:
                outs.extend([
                    entry("k_cache_out", "bf16", [1, 1, self.kv_heads, self.head_dim]),
                    entry("v_cache_out", "bf16", [1, 1, self.kv_heads, self.head_dim]),
                ])
            return {"in": ins, "out": outs}
        if role in ("pre_dense", "dec_dense"):
            ins = [entry("res_in", "bf16", [1, rows, H]),
                   self._layer_slice("ffn_norm", L)]
            for bank_name, io_name in (("dense_gate", "w_gate"),
                                       ("dense_up", "w_up"),
                                       ("dense_down", "w_down")):
                ins.extend([
                    self._named_layer_slice(bank_name, io_name, self.dense_layers),
                    self._named_layer_slice(f"{bank_name}_scale", f"{io_name}_scale", self.dense_layers),
                    self._named_layer_slice(f"{bank_name}_scale2", f"{io_name}_scale2", self.dense_layers),
                ])
            return {"in": ins, "out": [entry("res_out", "bf16", [1, rows, H])]}
        if role.startswith("pre_moe_") or role == "dec_moe":
            r = int(role.rsplit("_", 1)[1]) if role.startswith("pre_moe_") else 1
            ins = [entry("res_in", "bf16", [r, H]),
                   self._layer_slice("ffn_norm", L),
                   entry("valid_tokens", "i32", [1]),
                   entry("moe_scratch", "bf16", [4, r + 1, H])]
            ins.extend([
                self._layer_slice("moe_route", M),
                self._layer_slice("moe_route_scale", M),
                self._layer_slice("moe_route_scale2", M),
            ])
            ins.append(self._layer_slice("moe_correction_bias", M))
            for p in ("shared_gate", "shared_up", "shared_down"):
                ins.extend(mx(p, M))
            for p in ("expert_gate", "expert_down"):
                ins.extend(mx(p, M))
            return {"in": ins, "out": [entry("res_out", "bf16", [r, H])]}
        if role in ("pre_head", "dec_head"):
            ins = [entry("res_in", "bf16", [1, rows, H]),
                   entry("output_norm", "bf16", [H]),
                   entry("lm_head", "fp8", [self.vocab, H]),
                   entry("lm_head_scale", "e8m0", [self.vocab, H // 32]),
                   entry("lm_head_scale2", "f32", [1])]
            return {"in": ins, "out": [entry("logits", "bf16", [1, rows, self.vocab])]}
        raise KeyError(role)

    def bank_layout(self, align: int = 128) -> dict:
        banks = {}
        off = 0
        for name in sorted(self.weights()):
            d = self.weights()[name]
            banks[name] = {"off": off, "bytes": d["bytes"],
                           "dtype": {v: k for k, v in DTYPE_CODE.items()}[d["dtype"]],
                           "shape": d["shape"], "file": "minicpm5-banks.bin"}
            off = (off + d["bytes"] + align - 1) // align * align
        return {"align": align,
                "files": {"minicpm5-banks.bin": off},
                "banks": banks}


def load(path: str | Path | None) -> Geometry:
    return Geometry.load(Path(path) if path else None)


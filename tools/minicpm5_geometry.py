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
    context: int = 2048
    page_rows: int = 256
    max_pages: int = 16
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
        out["token_embd"] = entry("token_embd", "bf16", [self.vocab, H])
        out["attn_norm"] = entry("attn_norm", "f32", [L, H])
        out["ffn_norm"] = entry("ffn_norm", "f32", [L, H])
        out.update(self._mx("w_q", L, self.q_rows))
        out.update(self._mx("w_k", L, self.kv_rows))
        out.update(self._mx("w_v", L, self.kv_rows))
        out.update(self._mx("w_o", L, H, self.q_out))

        out.update(self._mx("dense_gate", D, self.dense_inter))
        out.update(self._mx("dense_up", D, self.dense_inter))
        out.update(self._mx("dense_down", D, H, self.dense_inter))

        out.update(self._mx("moe_route", M, self.experts))
        out["moe_correction_bias"] = entry("moe_correction_bias", "f32", [M, self.experts])
        out.update(self._mx("shared_gate", M, self.shared_inter))
        out.update(self._mx("shared_up", M, self.shared_inter))
        out.update(self._mx("shared_down", M, H, self.shared_inter))

        # Each routing expert's gate/up is [E,512,2048]; down is [E,2048,512].
        for prefix, rows, width in (
            ("expert_gate", self.moe_inter, H),
            ("expert_up", self.moe_inter, H),
            ("expert_down", H, self.moe_inter),
        ):
            shape = [M, self.experts, rows, width // 2]
            out[prefix] = entry(prefix, "fp4", shape)
            # NVFP4 stores one E4M3 scale and one global f32 per expert.
            out[f"{prefix}_scale"] = entry(
                f"{prefix}_scale", "fp8",
                [M, self.experts, rows, width // 16])
            out[f"{prefix}_scale2"] = entry(
                f"{prefix}_scale2", "f32", [M, self.experts])

        out["output_norm"] = entry("output_norm", "f32", [H])
        out.update(self._mx("lm_head", 1, self.vocab))

        out["attn_k_cache"] = entry("attn_k_cache", "bf16", [L, 1, self.context, self.kv_heads, self.head_dim])
        out["attn_v_cache"] = entry("attn_v_cache", "bf16", [L, 1, self.context, self.kv_heads, self.head_dim])
        return out

    def state_banks(self) -> set[str]:
        return {"attn_k_cache", "attn_v_cache"}

    def prefill_tiers(self) -> list[dict]:
        tiers = []
        for pages in (1, 4, 8, 16):
            rows = pages * self.page_rows
            t = {"pages": pages, "kernel": f"pre_moe_{rows}"}
            if pages in (1, 4):
                t["allowed_rows"] = [rows]
            tiers.append(t)
        return tiers

    def kernel_descriptors(self, role: str) -> dict:
        H = self.hidden
        rows = self.page_rows if role.startswith(("pre_", "layer_")) else 1
        if role in ("pre_attn", "dec_attn", "layer_attn"):
            cache = self.context
            ins = [entry("res_in", "f32", [rows, H]),
                   entry("attn_norm", "f32", [self.n_layers, H])]
            for p in ("w_q", "w_k", "w_v", "w_o"):
                w = self.weights()[p]
                ins.extend([w, self.weights()[f"{p}_scale"], self.weights()[f"{p}_scale2"]])
            ins.extend([
                entry("cos", "f32", [cache, self.rotary // 2]),
                entry("sin", "f32", [cache, self.rotary // 2]),
                entry("positions", "i32", [rows]),
                entry("layer_index", "i32", [1]),
                entry("attn_k_cache", "bf16", [self.n_layers, 1, cache,
                                               self.kv_heads, self.head_dim]),
                entry("attn_v_cache", "bf16", [self.n_layers, 1, cache,
                                               self.kv_heads, self.head_dim]),
            ])
            outs = [entry("res_out", "f32", [rows, H])]
            return {"in": ins, "out": outs}
        if role in ("pre_dense", "dec_dense"):
            ins = [entry("res_in", "f32", [rows, H]),
                   entry("ffn_norm", "f32", [self.n_layers, H])]
            for p in ("dense_gate", "dense_up", "dense_down"):
                ins.extend([self.weights()[p], self.weights()[f"{p}_scale"],
                            self.weights()[f"{p}_scale2"]])
            ins.append(entry("layer_index", "i32", [1]))
            return {"in": ins, "out": [entry("res_out", "f32", [rows, H])]}
        if role.startswith("pre_moe_"):
            r = int(role.rsplit("_", 1)[1])
            ins = [entry("res_in", "f32", [r, H]),
                   entry("ffn_norm", "f32", [self.n_layers, H]),
                   entry("valid_tokens", "i32", [1]),
                   entry("moe_scratch", "bf16", [4, r + 1, H])]
            ins.extend([self.weights()[p] for p in ("moe_route",
                        "moe_route_scale", "moe_route_scale2", "moe_correction_bias")])
            for p in ("shared_gate", "shared_up", "shared_down"):
                ins.extend([self.weights()[p], self.weights()[f"{p}_scale"],
                            self.weights()[f"{p}_scale2"]])
            for p in ("expert_gate", "expert_up", "expert_down"):
                ins.extend([self.weights()[p], self.weights()[f"{p}_scale"],
                            self.weights()[f"{p}_scale2"]])
            return {"in": ins, "out": [entry("res_out", "f32", [r, H])]}
        if role == "dec_moe":
            ins = [entry("res_in", "f32", [1, H]),
                   entry("ffn_norm", "f32", [self.n_layers, H]),
                   entry("valid_tokens", "i32", [1]),
                   entry("moe_scratch", "bf16", [4, 2, H])]
            ins.extend([self.weights()[p] for p in ("moe_route",
                        "moe_route_scale", "moe_route_scale2", "moe_correction_bias")])
            for p in ("shared_gate", "shared_up", "shared_down"):
                ins.extend([self.weights()[p], self.weights()[f"{p}_scale"],
                            self.weights()[f"{p}_scale2"]])
            for p in ("expert_gate", "expert_up", "expert_down"):
                ins.extend([self.weights()[p], self.weights()[f"{p}_scale"],
                            self.weights()[f"{p}_scale2"]])
            return {"in": ins, "out": [entry("res_out", "f32", [1, H])]}
        if role in ("pre_head", "dec_head"):
            ins = [entry("res_in", "f32", [rows, H]),
                   entry("output_norm", "f32", [H]),
                   self.weights()["lm_head"], self.weights()["lm_head_scale"],
                   self.weights()["lm_head_scale2"]]
            return {"in": ins, "out": [entry("logits", "f32", [rows, self.vocab])]}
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


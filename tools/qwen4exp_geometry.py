#!/usr/bin/env python3
"""Geometry and descriptor generation for the Qwen4 text tower.

Both GGUF spellings (``qwen4_exp`` Flash-Next and ``qwen4_moe`` 35B-A3B) share
the same kernels; only the dimensions differ.  This module derives every
kernel IO descriptor, the layer schedule, and the bank layout from a HF
``config.json`` (or from one of the built-in profiles).  It is imported by the
manifest generator and the bank exporter so both always agree byte-for-byte.

The kernels themselves still own their arithmetic; the shapes here are the
contract described by ``LAYERED_ABI.md``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

# GGUF/axmodel dtype codes used by the manifests.
DTYPE_CODE = {"f32": 3, "i32": 6, "e8m0": 8, "bf16": 9, "fp8": 11, "fp4": 15}
DTYPE_WIDTH = {"f32": 4, "i32": 4, "bf16": 2, "e8m0": 1, "fp8": 1}
# Packed FP4 shapes already count the packed half-bytes, so their byte count is
# the product of the shape just like an 8-bit tensor.
DTYPE_NUM = {
    "float32": "f32", "int32": "i32", "bfloat16": "bf16",
    "float8_e4m3fn": "fp8", "float8_e8m0fnu": "e8m0",
    "float4_e2m1fn_x2": "fp4",
}

HC_ATTN = ("hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject")
HC_FFN = ("hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
HC = HC_ATTN + HC_FFN
GDN = (
    "gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_a", "gdn_w_b",
    "gdn_w_o", "gdn_w_q_conv", "gdn_w_k_conv", "gdn_w_v_conv",
    "gdn_a_log", "gdn_dt_bias", "gdn_o_norm", "gdn_state", "gdn_conv",
)
QSA = (
    "qsa_w_q", "qsa_w_k", "qsa_w_v", "qsa_w_o", "qsa_q_norm", "qsa_k_norm",
    "qsa_w_index_qk", "qsa_index_q_norm", "qsa_index_k_norm",
    "qsa_cache", "qsa_raw", "qsa_pooled",
)
MOE = (
    "moe_route", "moe_route_scale", "moe_route_scale2", "moe_shared_gate",
    "moe_shared_gate_proj", "moe_shared_up_proj", "moe_shared_down_proj",
    "moe_expert_gate_up", "moe_expert_gate_up_scale", "moe_expert_gate_up_scale2",
    "moe_expert_down", "moe_expert_down_scale", "moe_expert_down_scale2",
)
PLE = ("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv",
       "ple_conv", "ple_state")
HEAD = ("final_hc_norm", "final_hc_down", "final_hc_up", "lm_head")

STATES = {
    "qsa_cache", "qsa_raw", "qsa_pooled", "gdn_state", "gdn_conv", "ple_state",
}
# IO slots that are host buffers, not bank/state tensors.
POSITIONAL = {
    "res_in", "res_out", "res_mid", "mixed_attn", "injection_attn", "mixed_ffn",
    "injection_ffn", "moe_out", "moe_scratch", "head_mixed", "mixed", "ple_embd",
    "logits", "positions", "prefix", "kv_length", "query_count", "cache_location",
    "pages", "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base",
    "valid_tokens", "layer_index", "gdn_index", "qsa_index", "state_active",
    "gdn_state_rows", "gdn_conv_rows", "ple_state_rows", "state_out",
}
# GDN projection banks live in the small file (Flash-Next r25p merged index).
SMALL_BANK_PREFIXES = ("gdn_w_q", "gdn_w_k", "gdn_w_v", "gdn_w_z", "gdn_w_o")


def is_small_bank(name: str) -> bool:
    """r25p split: only the NVFP4 GDN projection weight/scale/scale2 banks.

    The bf16 ``gdn_w_*_conv`` banks happen to share the same prefix but stay in
    the big file, matching Flash-Next's 15 small banks (5 projections x 3).
    """
    return name.startswith(SMALL_BANK_PREFIXES) and not name.endswith("_conv")


def _prod(shape):
    return int(math.prod(int(v) for v in shape))


def tensor_bytes(dtype: str, shape) -> int:
    n = _prod(shape)
    if dtype == "fp4":
        return n
    if dtype not in DTYPE_WIDTH:
        raise ValueError(f"unsupported dtype {dtype}")
    return n * DTYPE_WIDTH[dtype]


def entry(name: str, dtype: str, shape) -> dict:
    shape = [int(v) for v in shape]
    return {"name": name, "dtype": DTYPE_CODE[dtype], "shape": shape,
            "bytes": tensor_bytes(dtype, shape)}


@dataclass
class Geometry:
    model_type: str = "qwen4_moe"
    hidden: int = 0
    branches: int = 4
    vocab: int = 0
    rotary: int = 32
    index_compress: int = 4
    n_layers: int = 0
    layer_types: list[str] = field(default_factory=list)
    ple_layers: list[int] = field(default_factory=list)
    hc_lowrank: int = 0
    head_dim: int = 256
    attn_heads: int = 0
    kv_heads: int = 2
    idx_heads: int = 4
    idx_kv: int = 1
    idx_dim: int = 128
    k_heads: int = 16
    k_dim: int = 128
    v_heads: int = 0
    v_dim: int = 128
    conv: int = 4
    experts: int = 0
    top_k: int = 0
    moe_inter: int = 0
    shared_inter: int = 0
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_base: int = 0
    split_parts: int = 128
    ple_embed: int = 0
    context: int = 4096
    indexer_budget: int = 2048
    qsa_cache: list[int] = field(default_factory=list)
    qsa_raw: list[int] = field(default_factory=list)
    qsa_pooled: list[int] = field(default_factory=list)
    # PLE row width/vocab are GGUF tensor properties, not HF config fields.
    # They stay None in a pure geometry and can be filled from the real GGUF.
    row_elems_override: int | None = None
    ple_vocab_override: int | None = None
    # Full PLE metadata read from a real GGUF (qwen4exp.ple.* KVs).  When set
    # it replaces the synthetic head offsets/multipliers in qwen4json().
    ple_metadata: dict | None = None

    # ----- derived -----
    @property
    def n_gdn(self) -> int:
        return sum(t == "linear_attention" for t in self.layer_types)

    @property
    def n_qsa(self) -> int:
        return sum(t == "full_attention" for t in self.layer_types)

    @property
    def hc(self) -> int:
        return self.hidden * self.branches

    @property
    def q_dim(self) -> int:  # q projection with the output gate
        return 2 * self.attn_heads * self.head_dim

    @property
    def q_out(self) -> int:  # q output projection input
        return self.attn_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def idx_dim_total(self) -> int:
        return (self.idx_heads + self.idx_kv) * self.idx_dim

    @property
    def gdn_k(self) -> int:
        return self.k_heads * self.k_dim

    @property
    def gdn_v(self) -> int:
        return self.v_heads * self.v_dim

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ngram_row_elems(self) -> int:
        if self.row_elems_override is not None:
            return int(self.row_elems_override)
        # Best-effort derivation for a synthetic package.  The real value is
        # the GGUF per_layer_token_embd row width; ``--gguf-metadata`` reads it.
        # Flash-Next: 2560 / (2 * 8) = 160.  35B-A3B: 2048 / 16 = 128.
        return self.hidden // self.ngram_heads

    @property
    def ple_vocab(self) -> int:
        if self.ple_vocab_override is not None:
            return int(self.ple_vocab_override)
        return self.ngram_heads * self.ngram_base

    def model_config(self) -> dict:
        return {
            "hidden": self.hidden,
            "branches": self.branches,
            "vocab": self.vocab,
            "rotary": self.rotary,
            "index_compress_ratio": self.index_compress,
            "ngram_row_elems": self.ngram_row_elems,
            "ple_vocab": self.ple_vocab,
            "n_layers": self.n_layers,
            "n_gdn": self.n_gdn,
            "n_qsa": self.n_qsa,
            "layer_types": list(self.layer_types),
            "ple_layers": list(self.ple_layers),
        }

    # ----- weight descriptors -----
    def hc_weights(self, ffn_only: bool = False) -> dict[str, dict]:
        n, H, HC, LR, B = self.n_layers, self.hidden, self.hc, self.hc_lowrank, self.branches
        out = {}
        for p in (("ffn",) if ffn_only else ("attn", "ffn")):
            tag = f"hc_{p}"
            out[f"{tag}_norm"] = entry(f"{tag}_norm", "f32", [n, HC])
            out[f"{tag}_down"] = entry(f"{tag}_down", "fp8", [n, LR, HC])
            out[f"{tag}_down_scale"] = entry(f"{tag}_down_scale", "e8m0", [n, LR, LR])
            out[f"{tag}_up"] = entry(f"{tag}_up", "fp8", [n, HC, LR])
            out[f"{tag}_up_scale"] = entry(f"{tag}_up_scale", "e8m0", [n, HC, LR // 32])
            out[f"{tag}_inject"] = entry(f"{tag}_inject", "bf16", [n, B, HC])
        return out

    def gdn_weights(self) -> dict[str, dict]:
        n, H, K, V = self.n_gdn, self.hidden, self.gdn_k, self.gdn_v
        out = {}
        for name, width in (("q", K), ("k", K), ("v", V), ("z", V)):
            out[f"gdn_w_{name}"] = entry(f"gdn_w_{name}", "fp4", [n, width, H // 2])
            out[f"gdn_w_{name}_scale"] = entry(f"gdn_w_{name}_scale", "fp8", [n, width, H // 16])
            out[f"gdn_w_{name}_scale2"] = entry(f"gdn_w_{name}_scale2", "f32", [n, 1])
        out["gdn_w_o"] = entry("gdn_w_o", "fp4", [n, H, V // 2])
        out["gdn_w_o_scale"] = entry("gdn_w_o_scale", "fp8", [n, H, V // 16])
        out["gdn_w_o_scale2"] = entry("gdn_w_o_scale2", "f32", [n, 1])
        for name, width in (("q", K), ("k", K), ("v", V)):
            out[f"gdn_w_{name}_conv"] = entry(f"gdn_w_{name}_conv", "bf16", [n, width, 1, self.conv])
        out["gdn_w_a"] = entry("gdn_w_a", "bf16", [n, self.v_heads, H])
        out["gdn_w_b"] = entry("gdn_w_b", "bf16", [n, self.v_heads, H])
        out["gdn_a_log"] = entry("gdn_a_log", "f32", [n, self.v_heads])
        out["gdn_dt_bias"] = entry("gdn_dt_bias", "f32", [n, self.v_heads])
        out["gdn_o_norm"] = entry("gdn_o_norm", "f32", [n, self.v_dim])
        out["gdn_state"] = entry("gdn_state", "f32", [n, 1, self.v_heads, self.k_dim, self.v_dim])
        out["gdn_conv"] = entry("gdn_conv", "bf16", [n, 1, self.conv - 1, self.hc])
        return out

    def qsa_weights(self) -> dict[str, dict]:
        n, H = self.n_qsa, self.hidden
        out = {}
        for name, width in (("q", self.q_dim), ("k", self.kv_dim), ("v", self.kv_dim),
                            ("index_qk", self.idx_dim_total)):
            out[f"qsa_w_{name}"] = entry(f"qsa_w_{name}", "fp8", [n, width, H])
            out[f"qsa_w_{name}_scale"] = entry(f"qsa_w_{name}_scale", "e8m0", [n, width, H // 32])
        out["qsa_w_o"] = entry("qsa_w_o", "fp8", [n, H, self.q_out])
        out["qsa_w_o_scale"] = entry("qsa_w_o_scale", "e8m0", [n, H, self.q_out // 32])
        out["qsa_q_norm"] = entry("qsa_q_norm", "f32", [n, self.head_dim])
        out["qsa_k_norm"] = entry("qsa_k_norm", "f32", [n, self.head_dim])
        out["qsa_index_q_norm"] = entry("qsa_index_q_norm", "f32", [n, self.idx_dim])
        out["qsa_index_k_norm"] = entry("qsa_index_k_norm", "f32", [n, self.idx_dim])
        out["qsa_cache"] = entry("qsa_cache", "bf16", [n] + self.qsa_cache)
        out["qsa_raw"] = entry("qsa_raw", "bf16", [n] + self.qsa_raw)
        out["qsa_pooled"] = entry("qsa_pooled", "bf16", [n] + self.qsa_pooled)
        return out

    def moe_weights(self) -> dict[str, dict]:
        n, H, E, MI, SMI = self.n_layers, self.hidden, self.experts, self.moe_inter, self.shared_inter
        out = {}
        out["moe_expert_gate_up"] = entry("moe_expert_gate_up", "fp4", [n, E, H // 2, 2 * MI])
        out["moe_expert_gate_up_scale"] = entry("moe_expert_gate_up_scale", "fp8",
                                                [n, E, H // 2, 2 * MI // 8])
        out["moe_expert_gate_up_scale2"] = entry("moe_expert_gate_up_scale2", "f32", [n, E, 2])
        out["moe_expert_down"] = entry("moe_expert_down", "fp4", [n, E, H, MI // 2])
        out["moe_expert_down_scale"] = entry("moe_expert_down_scale", "fp8",
                                             [n, E, H, MI // 2 // 8])
        out["moe_expert_down_scale2"] = entry("moe_expert_down_scale2", "f32", [n, E])
        out["moe_route"] = entry("moe_route", "bf16", [n, E, H])
        out["moe_route_scale"] = entry("moe_route_scale", "f32", [n, E])
        out["moe_route_scale2"] = entry("moe_route_scale2", "f32", [n, 1])
        out["moe_shared_gate"] = entry("moe_shared_gate", "bf16", [n, H, 1])
        out["moe_shared_gate_proj"] = entry("moe_shared_gate_proj", "fp8", [n, SMI, H])
        out["moe_shared_gate_proj_scale"] = entry("moe_shared_gate_proj_scale", "e8m0",
                                                  [n, SMI, H // 32])
        out["moe_shared_up_proj"] = entry("moe_shared_up_proj", "fp8", [n, SMI, H])
        out["moe_shared_up_proj_scale"] = entry("moe_shared_up_proj_scale", "e8m0",
                                                [n, SMI, H // 32])
        out["moe_shared_down_proj"] = entry("moe_shared_down_proj", "fp8", [n, H, SMI])
        out["moe_shared_down_proj_scale"] = entry("moe_shared_down_proj_scale", "e8m0",
                                                  [n, H, SMI // 32])
        return out

    def ple_weights(self) -> dict[str, dict]:
        H, HC = self.hidden, self.hc
        out = {}
        out["ple_key"] = entry("ple_key", "fp8", [HC, H])
        out["ple_key_scale"] = entry("ple_key_scale", "e8m0", [HC, H // 32])
        out["ple_value"] = entry("ple_value", "fp8", [H, H])
        out["ple_value_scale"] = entry("ple_value_scale", "e8m0", [H, H // 32])
        out["ple_conv"] = entry("ple_conv", "bf16", [HC, 1, self.conv])
        for name in ("key", "query", "conv"):
            out[f"ple_norm_{name}"] = entry(f"ple_norm_{name}", "f32", [HC])
        out["ple_state"] = entry("ple_state", "bf16", [1, 9, HC])
        return out

    def head_weights(self) -> dict[str, dict]:
        H, HC, LR, V = self.hidden, self.hc, self.hc_lowrank, self.vocab
        out = {}
        out["final_hc_norm"] = entry("final_hc_norm", "f32", [HC])
        out["final_hc_down"] = entry("final_hc_down", "fp8", [LR, HC])
        out["final_hc_down_scale"] = entry("final_hc_down_scale", "e8m0", [LR, LR])
        out["final_hc_up"] = entry("final_hc_up", "fp8", [HC, LR])
        out["final_hc_up_scale"] = entry("final_hc_up_scale", "e8m0", [HC, LR // 32])
        out["lm_head"] = entry("lm_head", "fp8", [V, H])
        out["lm_head_scale"] = entry("lm_head_scale", "e8m0", [V, H // 32])
        return out

    def weights(self) -> dict[str, dict]:
        out = {}
        out.update(self.hc_weights())
        out.update(self.gdn_weights())
        out.update(self.qsa_weights())
        out.update(self.moe_weights())
        out.update(self.ple_weights())
        out.update(self.head_weights())
        return out

    # ----- role builders -----
    def _pos(self, rows):
        H, B = self.hidden, self.branches
        return {
            "res_in": entry("res_in", "f32", [rows, B, H]),
            "res_out": entry("res_out", "f32", [rows, B, H]),
            "res_mid": entry("res_mid", "f32", [rows, B, H]),
            "mixed_attn": entry("mixed_attn", "bf16", [rows, H]),
            "injection_attn": entry("injection_attn", "bf16", [rows, B]),
            "mixed_ffn": entry("mixed_ffn", "bf16", [rows, H]),
            "injection_ffn": entry("injection_ffn", "bf16", [rows, B]),
            "moe_out": entry("moe_out", "bf16", [rows, H]),
            "moe_scratch": entry("moe_scratch", "bf16", [B, rows + 1, H]),
            "mixed": entry("mixed", "bf16", [rows, H]),
            "ple_embd": entry("ple_embd", "bf16", [1, rows, H]),
            "logits": entry("logits", "f32", [rows, self.vocab]),
            "layer_index": entry("layer_index", "i32", [1]),
            "gdn_index": entry("gdn_index", "i32", [1]),
            "qsa_index": entry("qsa_index", "i32", [1]),
            "valid_tokens": entry("valid_tokens", "i32", [1]),
            "state_active": entry("state_active", "f32", [1]),
            "positions": entry("positions", "i32", [rows]),
            "prefix": entry("prefix", "i32", [1]),
            "kv_length": entry("kv_length", "i32", [1]),
            "query_count": entry("query_count", "i32", [1]),
            "cache_location": entry("cache_location", "i32", [2]),
            "pages": entry("pages", "i32", [32]),
            "cos_block_base": entry("cos_block_base", "i32", [1]),
        }

    def _rope(self, rows, pooled):
        p = self._pos(rows)
        p["q_cos"] = entry("q_cos", "bf16", [rows, self.rotary])
        p["q_sin"] = entry("q_sin", "bf16", [rows, self.rotary])
        p["index_cos"] = entry("index_cos", "bf16", [pooled, self.rotary])
        p["index_sin"] = entry("index_sin", "bf16", [pooled, self.rotary])
        return p

    def weights_for(self, names) -> list[dict]:
        w = self.weights()
        missing = [n for n in names if n not in w]
        if missing:
            raise KeyError(f"no descriptor for {missing}")
        return [dict(w[n]) for n in sorted(set(names))]

    def weights_matching(self, prefixes, exclude=()) -> list[dict]:
        """Every weight/state bank whose name starts with one of ``prefixes``.

        This includes the ``_scale``/``_scale2`` side banks that the compile
        report appends to a role, so a role's bank set always agrees with the
        real axmodel IO.
        """
        w = self.weights()
        names = [n for n in w if n.startswith(tuple(prefixes))]
        names = [n for n in names if not n.startswith(tuple(exclude))]
        return [dict(w[n]) for n in sorted(names)]

    def role(self, role: str) -> dict:
        p = self._pos(256)
        q = self._rope(256, (256 + self.index_compress - 1) // self.index_compress)
        if role in ("pre_gdn", "layer_gdn", "dec_gdn", "ver_gdn"):
            rows = 256 if role in ("pre_gdn", "layer_gdn") else (1 if role == "dec_gdn" else 4)
            pp = self._pos(rows)
            ins = [pp["res_in"], pp["layer_index"], pp["gdn_index"]]
            if role in ("pre_gdn", "layer_gdn"):
                ins.append(pp["valid_tokens"])
            ins.append(pp["state_active"])
            if role != "pre_gdn":
                ins.append(pp["res_mid"])
            ins += [pp["mixed_attn"], pp["injection_attn"], pp["mixed_ffn"], pp["injection_ffn"]]
            if role != "pre_gdn":
                ins.append(pp["moe_out"])
            if role == "pre_gdn":
                ins += self.weights_matching(("hc_", "gdn_"))
            else:
                ins += self.weights_matching(("hc_", "gdn_", "moe_"))
            out = [pp["res_mid"]] if role == "pre_gdn" else [pp["res_out"]]
            if role == "ver_gdn":
                out += [
                    entry("gdn_state_rows", "f32", [rows, 1, self.v_heads, self.k_dim, self.v_dim]),
                    entry("gdn_conv_rows", "bf16", [rows, 1, self.conv - 1, self.hc]),
                ]
            return {"file": f"{role}.axmodel", "in": ins, "out": out}

        if role in ("pre_qsa", "layer_qsa", "dec_qsa", "ver_qsa"):
            rows = 256 if role in ("pre_qsa", "layer_qsa") else (1 if role == "dec_qsa" else 4)
            pooled = (rows + self.index_compress - 1) // self.index_compress if role in ("pre_qsa", "layer_qsa") else self.index_compress
            pp = self._rope(rows, pooled)
            ins = [pp["res_in"], pp["layer_index"], pp["qsa_index"], pp["positions"], pp["prefix"],
                   pp["kv_length"], pp["query_count"], pp["cache_location"], pp["pages"],
                   pp["q_cos"], pp["q_sin"], pp["index_cos"], pp["index_sin"], pp["cos_block_base"]]
            if role in ("pre_qsa", "layer_qsa"):
                ins.append(pp["valid_tokens"])
            if role == "pre_qsa":
                ins += [pp["mixed_attn"], pp["injection_attn"], pp["mixed_ffn"], pp["injection_ffn"]]
                ins += self.weights_matching(("hc_", "qsa_"))
            else:
                ins += [pp["res_mid"], pp["mixed_attn"], pp["injection_attn"], pp["mixed_ffn"],
                        pp["injection_ffn"], pp["moe_out"]]
                ins += self.weights_matching(("hc_", "qsa_", "moe_"))
            out = [pp["res_mid"]] if role == "pre_qsa" else [pp["res_out"]]
            return {"file": f"{role}.axmodel", "in": ins, "out": out}

        if role.startswith("pre_moe_"):
            rows = int(role.rsplit("_", 1)[1])
            pp = self._pos(rows)
            ins = [pp["res_mid"], pp["layer_index"], pp["mixed_ffn"], pp["injection_ffn"],
                   pp["moe_scratch"]]
            # The trailing MoE kernel consumes the FP8 HC FFN projections
            # without their separate scale banks (they are folded into the
            # mixer's HC output upstream); the experts and shared expert carry
            # all of their scale banks.
            w = self.weights()
            hc_ffn = ("hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
            names = list(hc_ffn) + [n for n in w if n.startswith("moe_")]
            ins += [dict(w[n]) for n in sorted(names)]
            ins.append(pp["moe_out"])
            return {"file": f"{role}.axmodel", "in": ins, "out": [pp["res_out"]]}

        if role in ("ple", "dec_ple", "ver_ple"):
            rows = 256 if role == "ple" else (1 if role == "dec_ple" else 4)
            pp = self._pos(rows)
            ins = [pp["res_in"], pp["ple_embd"]] + self.weights_matching(("ple_",))
            out = [pp["res_out"]]
            if role == "ver_ple":
                out += [
                    entry("ple_state_rows", "bf16", [1, rows, 9, self.hc]),
                    entry("state_out", "bf16", [1, 9, self.hc]),
                ]
            return {"file": f"{role}.axmodel", "in": ins, "out": out}

        if role in ("head", "dec_head", "ver_head"):
            rows = 256 if role == "head" else (1 if role == "dec_head" else 4)
            pp = self._pos(rows)
            ins = [pp["res_in"], pp["mixed"]] + self.weights_matching(("final_", "lm_head"))
            return {"file": f"{role}.axmodel", "in": ins, "out": [pp["logits"]]}

        raise KeyError(f"unknown role {role}")

    # ----- schedules -----
    def calls(self, kind: str) -> list[dict]:
        # Prefill roles drop the ``layer_`` prefix for PLE and the head.
        gdn, qsa, ple, head = {
            "prefill": ("layer_gdn", "layer_qsa", "ple", "head"),
            "decode": ("dec_gdn", "dec_qsa", "dec_ple", "dec_head"),
            "verify": ("ver_gdn", "ver_qsa", "ver_ple", "ver_head"),
        }[kind]
        out = []
        gi = qi = 0
        for layer, t in enumerate(self.layer_types):
            if layer in self.ple_layers:
                out.append({"kernel": ple})
            if t == "full_attention":
                out.append({"kernel": qsa, "layer": layer, "index": qi})
                qi += 1
            elif t == "linear_attention":
                out.append({"kernel": gdn, "layer": layer, "index": gi})
                gi += 1
            else:
                raise ValueError(f"layer {layer} has type {t}")
        out.append({"kernel": head})
        return out

    def section(self, kind: str, max_pages: int = 8, head_pages: str = "all") -> dict:
        """kind: prefill | decode | verify."""
        rows = {"prefill": 256, "decode": 1, "verify": 4}[kind]
        group = rows * (max_pages if kind == "prefill" else 1)
        sec = {
            "version": 2 if kind == "prefill" else 1,
            "rows": rows,
            "cores": 4,
            "residual": {"dtype": "f32", "shape": [group, self.branches, self.hidden],
                         "buffers": ["res0", "res1"], "mid": "res_mid"},
            "scratch": {
                "mixed_attn": {"dtype": "bf16", "shape": [rows, self.hidden]},
                "injection_attn": {"dtype": "bf16", "shape": [rows, self.branches]},
                "mixed_ffn": {"dtype": "bf16", "shape": [group, self.hidden]},
                "injection_ffn": {"dtype": "bf16", "shape": [group, self.branches]},
                "moe_out": {"dtype": "bf16", "shape": [group, self.hidden]},
                "head_mixed": {"dtype": "bf16", "shape": [rows, self.hidden]},
                "res_mid": {"dtype": "f32", "shape": [group, self.branches, self.hidden]},
            },
            "calls": self.calls(kind),
        }
        if kind == "prefill":
            costs = {1: 11.0, 4: 15.0, 8: 17.3, 16: 30.7}
            exact_rows = {1: 256, 4: 1024}
            tiers = []
            for pg in (1, 4, 8, 16):
                if pg > max_pages:
                    continue
                tier = {"pages": pg, "kernel": f"pre_moe_{256 * pg}", "cost_ms": costs[pg]}
                if pg in exact_rows:
                    tier["allowed_rows"] = [exact_rows[pg]]
                tiers.append(tier)
            sec.update({
                "page_rows": 256, "max_pages": max_pages,
                "moe": tiers,
                "head_pages": head_pages,
            })
            sec["scratch"]["moe_scratch"] = {"dtype": "bf16", "shape": [self.branches, group + 1, self.hidden]}
        return sec

    def qwen4json(self) -> dict:
        heads = self.ngram_heads
        sizes = [self.ngram_base] * heads
        offsets = []
        off = 0
        for s in sizes:
            offsets.append(off)
            off += s
        out = {
            "ngram_size": self.ngram_size,
            "heads_per_ngram": self.heads_per_ngram,
            "eos_token_id": 248044 if self.vocab == 248320 else 0,
            "image_token_id": 248056 if self.vocab == 248320 else 0,
            "layer_multipliers": [23703573157769, 20109073645365, 8052911324071][: self.ngram_size],
            "head_offsets": offsets,
            "head_vocab_sizes": sizes,
            "row_elems": self.ngram_row_elems,
        }
        if self.ple_metadata:
            out.update(self.ple_metadata)
        out["row_elems"] = self.ngram_row_elems
        return out

    # ----- bank layout -----
    def bank_weights(self) -> list[str]:
        """Every weight bank referenced by some kernel, in stable order."""
        w = self.weights()
        names = set()
        for role in ALL_ROLES:
            for d in self.role(role)["in"]:
                if d["name"] in w and d["name"] not in STATES:
                    names.add(d["name"])
        return sorted(names)

    def bank_layout(self, align: int = 128) -> dict:
        w = self.weights()
        names = self.bank_weights()
        banks = {}
        files: dict[str, int] = {}
        small_names = []
        big_names = []
        for n in names:
            if is_small_bank(n):
                small_names.append(n)
            else:
                big_names.append(n)
        for fname, group in (("qwen4exp-banks.bin", big_names),
                             ("qwen4exp-gdn-nvfp4.bin", small_names)):
            off = 0
            for n in group:
                d = w[n]
                banks[n] = {"off": off, "bytes": d["bytes"], "dtype": dtype_name(d["dtype"]),
                            "shape": d["shape"], "file": fname}
                off = (off + d["bytes"] + align - 1) // align * align
            files[fname] = off
        return {"align": align, "files": files, "banks": banks}


def dtype_name(code: int) -> str:
    return {3: "f32", 6: "i32", 8: "e8m0", 9: "bf16", 11: "fp8", 15: "fp4"}[code]


ALL_ROLES = (
    "pre_gdn", "layer_gdn", "dec_gdn", "ver_gdn",
    "pre_qsa", "layer_qsa", "dec_qsa", "ver_qsa",
    "pre_moe_256", "pre_moe_1024", "pre_moe_2048", "pre_moe_4096",
    "ple", "dec_ple", "ver_ple", "head", "dec_head", "ver_head",
)


def from_hf(config: dict, model_type: str | None = None) -> Geometry:
    cfg = config.get("text_config", config)
    lt = list(cfg["layer_types"])
    n_layers = int(cfg["num_hidden_layers"])
    lt = lt[:n_layers]
    if len(lt) != n_layers:
        raise ValueError(f"layer_types has {len(lt)} entries, expected {n_layers}")
    for t in lt:
        if t not in ("linear_attention", "full_attention"):
            raise ValueError(f"unsupported layer type {t}")
    ple_layers = []
    for v in cfg.get("ple_layer_ids", []):
        if v <= 0:
            raise ValueError(f"ple_layer_ids must be one-based, got {v}")
        ple_layers.append(v - 1)
    head_dim = int(cfg["head_dim"])
    partial = float(cfg.get("partial_rotary_factor", 0.25))
    context = int(cfg.get("max_position_embeddings", 4096))
    context = 4096 if context >= 4096 else context
    return Geometry(
        model_type=model_type or cfg.get("model_type", "qwen4_moe"),
        hidden=int(cfg["hidden_size"]), branches=int(cfg["hc_count"]),
        vocab=int(cfg["vocab_size"]), rotary=int(head_dim * partial / 2),
        index_compress=int(cfg["indexer_compress_ratio"]), n_layers=n_layers,
        layer_types=lt, ple_layers=ple_layers, hc_lowrank=int(cfg["hc_lowrank"]),
        head_dim=head_dim, attn_heads=int(cfg["num_attention_heads"]),
        kv_heads=int(cfg["num_key_value_heads"]), idx_heads=int(cfg["indexer_n_heads"]),
        idx_kv=int(cfg["indexer_kv_heads"]), idx_dim=int(cfg["indexer_head_dim"]),
        k_heads=int(cfg["linear_num_key_heads"]), k_dim=int(cfg["linear_key_head_dim"]),
        v_heads=int(cfg["linear_num_value_heads"]), v_dim=int(cfg["linear_value_head_dim"]),
        conv=int(cfg["linear_conv_kernel_dim"]), experts=int(cfg["num_experts"]),
        top_k=int(cfg["num_experts_per_tok"]), moe_inter=int(cfg["moe_intermediate_size"]),
        shared_inter=int(cfg["shared_expert_intermediate_size"]),
        ngram_size=int(cfg["ngram_size"]), heads_per_ngram=int(cfg["heads_per_ngram"]),
        ngram_base=int(cfg["ngram_vocab_size_base"]), split_parts=int(cfg.get("split_ngram_parts", 128)),
        ple_embed=int(cfg["ple_embed_dim"]), context=context,
        indexer_budget=int(cfg["indexer_budget"]),
        qsa_cache=[32, int(cfg["num_key_value_heads"]), head_dim, 2, head_dim],
        qsa_raw=[1, 2 * context + 4, int(cfg["indexer_head_dim"])],
        qsa_pooled=[1, int(cfg["indexer_budget"]), int(cfg["indexer_head_dim"])],
    )


def profile(name: str) -> Geometry:
    if name in ("flash", "flash-next", "qwen4_exp"):
        lt = (["linear_attention"] * 3 + ["full_attention"]) * 12
        return Geometry(
            model_type="qwen4_exp", hidden=2560, branches=4, vocab=248320, rotary=32,
            index_compress=4, n_layers=48, layer_types=lt, ple_layers=[1], hc_lowrank=320,
            head_dim=256, attn_heads=24, kv_heads=2, idx_heads=4, idx_kv=1, idx_dim=128,
            k_heads=16, k_dim=128, v_heads=48, v_dim=128, conv=4, experts=512, top_k=10,
            moe_inter=640, shared_inter=640, ngram_size=3, heads_per_ngram=8,
            ngram_base=20_000_000, split_parts=128, ple_embed=2560, context=4096,
            indexer_budget=2048, qsa_cache=[32, 2, 256, 2, 256],
            qsa_raw=[1, 8196, 128], qsa_pooled=[1, 2048, 128],
        )
    if name in ("q35b", "q4a35", "35b", "qwen4_moe"):
        path = Path("/data2/qsmall/models/Qwen4-35B-A3B/config.json")
        if not path.exists():
            raise SystemExit(f"profile {name} needs {path}")
        return from_hf(json.loads(path.read_text()), model_type="qwen4_moe")
    raise SystemExit(f"unknown profile {name}; use flash or q35b, or --config")


def load(path: Path | None, name: str | None) -> Geometry:
    if path is not None:
        cfg = json.loads(path.read_text())
        return from_hf(cfg)
    return profile(name or "q35b")

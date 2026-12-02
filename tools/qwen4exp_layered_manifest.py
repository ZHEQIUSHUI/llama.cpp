#!/usr/bin/env python3
"""Build a Qwen3.8-Flash-Next layered prefill/decode manifest.

The layered kernels use the same bank and state descriptors as the fused
prefill kernel.  This tool copies those descriptors from a known-good fused
manifest, adds the layered positional IO from LAYERED_ABI.md, and writes the
top-level prefill_layers and decode_layers schedules.  The optional fused
decode role is copied too, but the host prefers decode_layers when present.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DTYPE = {"f32": 3, "i32": 6, "bf16": 9}
HC = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
)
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
PLE = ("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv", "ple_state")
HEAD = ("final_hc_norm", "final_hc_down", "final_hc_up", "lm_head")
POSITIONAL = {
    "res_in", "res_mid", "mixed_attn", "injection_attn", "mixed_ffn",
    "injection_ffn", "moe_out", "ple_embd", "mixed", "logits", "positions",
    "prefix", "kv_length", "query_count", "cache_location", "pages",
    "q_cos", "q_sin", "index_cos", "index_sin", "cos_block_base",
    "valid_tokens", "layer_index", "gdn_index", "qsa_index", "state_active",
}


def call_list(decode: bool = False) -> list[dict]:
    gdn = "dec_gdn" if decode else "layer_gdn"
    qsa = "dec_qsa" if decode else "layer_qsa"
    ple = "dec_ple" if decode else "ple"
    head = "dec_head" if decode else "head"
    calls: list[dict] = [{"kernel": gdn, "layer": 0, "index": 0}, {"kernel": ple}]
    for layer in range(1, 48):
        if layer % 4 == 3:
            calls.append({"kernel": qsa, "layer": layer, "index": layer // 4})
        else:
            calls.append({"kernel": gdn, "layer": layer, "index": layer - layer // 4})
    calls.append({"kernel": head})
    return calls


def layered_section(rows: int, decode: bool) -> dict:
    return {
        "version": 1,
        "rows": rows,
        "cores": 4,
        "residual": {
            "dtype": "f32",
            "shape": [rows, 4, 2560],
            "buffers": ["res0", "res1"],
            "mid": "res_mid",
        },
        "scratch": {
            "mixed_attn": {"dtype": "bf16", "shape": [rows, 2560]},
            "injection_attn": {"dtype": "bf16", "shape": [rows, 4]},
            "mixed_ffn": {"dtype": "bf16", "shape": [rows, 2560]},
            "injection_ffn": {"dtype": "bf16", "shape": [rows, 4]},
            "moe_out": {"dtype": "bf16", "shape": [rows, 2560]},
            "head_mixed": {"dtype": "bf16", "shape": [rows, 2560]},
            "res_mid": {"dtype": "f32", "shape": [rows, 4, 2560]},
        },
        "calls": call_list(decode),
    }


def entry(name: str, dtype: str, shape: list[int], shared: dict[str, dict], force: bool = False) -> dict:
    if name in shared and not force and name not in POSITIONAL:
        return dict(shared[name])
    width = {"f32": 4, "i32": 4, "bf16": 2}[dtype]
    n = width
    for dim in shape:
        n *= dim
    return {"name": name, "bytes": n, "dtype": DTYPE[dtype], "shape": shape}


def make_role(role: str, shared: dict[str, dict], rows: int, decode: bool) -> dict:
    res_in = entry("res_in", "f32", [rows, 4, 2560], shared)
    res_mid = entry("res_mid", "f32", [rows, 4, 2560], shared)
    mixed_a = entry("mixed_attn", "bf16", [rows, 2560], shared)
    inj_a = entry("injection_attn", "bf16", [rows, 4], shared)
    mixed_f = entry("mixed_ffn", "bf16", [rows, 2560], shared)
    inj_f = entry("injection_ffn", "bf16", [rows, 4], shared)
    moe_out = entry("moe_out", "bf16", [rows, 2560], shared)
    scalar = entry("layer_index", "i32", [1], shared)
    valid = entry("valid_tokens", "i32", [1], shared)

    if role in ("layer_gdn", "dec_gdn"):
        ins = [res_in, scalar, entry("gdn_index", "i32", [1], shared)]
        if not decode:
            ins.append(valid)
        ins.extend([
            entry("state_active", "f32", [1], shared), res_mid, mixed_a, inj_a,
            mixed_f, inj_f, moe_out,
        ])
        weights = sorted(set(HC) | set(GDN) | set(MOE))
        outs = [entry("res_out", "f32", [rows, 4, 2560], shared)]
    elif role in ("layer_qsa", "dec_qsa"):
        pooled = 4 if decode else (rows + 3) // 4
        ins = [
            res_in, scalar, entry("qsa_index", "i32", [1], shared),
            entry("positions", "i32", [rows], shared), entry("prefix", "i32", [1], shared),
            entry("kv_length", "i32", [1], shared), entry("query_count", "i32", [1], shared),
            entry("cache_location", "i32", [2], shared), entry("pages", "i32", [32], shared),
            entry("q_cos", "bf16", [rows, 32], shared, True),
            entry("q_sin", "bf16", [rows, 32], shared, True),
            entry("index_cos", "bf16", [pooled, 32], shared, True),
            entry("index_sin", "bf16", [pooled, 32], shared, True),
            entry("cos_block_base", "i32", [1], shared),
        ]
        if not decode:
            ins.append(valid)
        ins.extend([res_mid, mixed_a, inj_a, mixed_f, inj_f, moe_out])
        weights = sorted(set(HC) | set(QSA) | set(MOE))
        outs = [entry("res_out", "f32", [rows, 4, 2560], shared)]
    elif role in ("ple", "dec_ple"):
        ins = [res_in, entry("ple_embd", "bf16", [1, rows, 2560], shared)]
        weights = sorted(PLE)
        outs = [entry("res_out", "f32", [rows, 4, 2560], shared)]
    elif role in ("head", "dec_head"):
        ins = [res_in, entry("mixed", "bf16", [rows, 2560], shared)]
        weights = sorted(HEAD)
        outs = [entry("logits", "f32", [rows, 248320], shared)]
    else:
        raise KeyError(role)

    for name in weights:
        if name not in shared:
            raise SystemExit(f"fused manifest has no descriptor for weight/state {name}")
        ins.append(dict(shared[name]))
    return {"file": f"{role}.axmodel", "in": ins, "out": outs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fused-manifest", type=Path,
                    default=Path("/data/junda/work/qsmall/q38fn/build/q38fn/package_r4/kernels4k/manifest.json"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--kernels-dir", type=Path, default=Path("/data/junda/work/qsmall/q38fn/build/q38fn_layers"))
    ap.add_argument("--decode-file", help="decode axmodel relative to the output manifest")
    ap.add_argument("--keep-fused-prefill", action="store_true")
    ap.add_argument("--no-decode-layers", action="store_true", help="omit decode_layers and the dec_* roles")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    fused = json.loads(args.fused_manifest.read_text())
    shared_list = fused["kernels"]["prefill"]["in"] + fused["kernels"]["prefill"]["out"]
    shared = {item["name"]: item for item in shared_list}
    out = {
        "format": 1,
        "model": "qwen4exp",
        "context": fused["context"],
        "cores": 4,
        "params": fused.get("params", {}),
        "kernels": {},
    }
    for role in ("layer_gdn", "layer_qsa", "ple", "head"):
        out["kernels"][role] = make_role(role, shared, 256, False)
        path = args.kernels_dir / out["kernels"][role]["file"]
        if not args.allow_missing and not path.exists():
            raise SystemExit(f"missing compiled kernel {path}")
    if not args.no_decode_layers:
        for role in ("dec_gdn", "dec_qsa", "dec_ple", "dec_head"):
            out["kernels"][role] = make_role(role, shared, 1, True)
            path = args.kernels_dir / out["kernels"][role]["file"]
            if not args.allow_missing and not path.exists():
                raise SystemExit(f"missing compiled kernel {path}")

    if "decode" in fused["kernels"]:
        dec = dict(fused["kernels"]["decode"])
        if args.decode_file:
            dec["file"] = args.decode_file
        out["kernels"]["decode"] = dec
    if args.keep_fused_prefill and "prefill" in fused["kernels"]:
        out["kernels"]["prefill"] = fused["kernels"]["prefill"]
    out["prefill_layers"] = layered_section(256, False)
    if not args.no_decode_layers:
        out["decode_layers"] = layered_section(1, True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    calls = f"{len(out['prefill_layers']['calls'])} prefill calls"
    if "decode_layers" in out:
        calls += f", {len(out['decode_layers']['calls'])} decode calls"
    print(f"wrote {args.output}: {calls}, kernels {', '.join(out['kernels'])}")


if __name__ == "__main__":
    main()

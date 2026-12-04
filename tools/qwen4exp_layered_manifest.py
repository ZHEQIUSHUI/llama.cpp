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


DTYPE = {"f32": 3, "i32": 6, "bf16": 9, "u8": 2}
DTYPE_NUM = {
    "float32": 3, "int32": 6, "float8_e8m0fnu": 8, "bfloat16": 9,
    "float8_e4m3fn": 11, "float4_e2m1fn_x2": 15,
}
HC = (
    "hc_attn_norm", "hc_attn_down", "hc_attn_up", "hc_attn_inject",
    "hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject",
)
HC_FFN = ("hc_ffn_norm", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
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
    "gdn_state_rows", "gdn_conv_rows", "ple_state_rows", "state_out",
}


def call_list(decode: bool = False, verify: bool = False) -> list[dict]:
    gdn = "ver_gdn" if verify else ("dec_gdn" if decode else "layer_gdn")
    qsa = "ver_qsa" if verify else ("dec_qsa" if decode else "layer_qsa")
    ple = "ver_ple" if verify else ("dec_ple" if decode else "ple")
    head = "ver_head" if verify else ("dec_head" if decode else "head")
    calls: list[dict] = [{"kernel": gdn, "layer": 0, "index": 0}, {"kernel": ple}]
    for layer in range(1, 48):
        if layer % 4 == 3:
            calls.append({"kernel": qsa, "layer": layer, "index": layer // 4})
        else:
            calls.append({"kernel": gdn, "layer": layer, "index": layer - layer // 4})
    calls.append({"kernel": head})
    return calls


def layered_section(rows: int, decode: bool, layer_first_pages: int = 0,
                    head_pages: str = "last", verify: bool = False) -> dict:
    if layer_first_pages and decode:
        raise SystemExit("layer-first scheduling is prefill-only")
    group = rows * layer_first_pages if layer_first_pages else rows
    section = {
        "version": 2 if layer_first_pages else 1,
        "rows": rows,
        "cores": 4,
        "residual": {
            "dtype": "f32",
            "shape": [group, 4, 2560],
            "buffers": ["res0", "res1"],
            "mid": "res_mid",
        },
        "scratch": {
            "mixed_attn": {"dtype": "bf16", "shape": [rows, 2560]},
            "injection_attn": {"dtype": "bf16", "shape": [rows, 4]},
            "mixed_ffn": {"dtype": "bf16", "shape": [group, 2560]},
            "injection_ffn": {"dtype": "bf16", "shape": [group, 4]},
            "moe_out": {"dtype": "bf16", "shape": [group, 2560]},
            "head_mixed": {"dtype": "bf16", "shape": [rows, 2560]},
            "res_mid": {"dtype": "f32", "shape": [group, 4, 2560]},
        },
        "calls": call_list(decode, verify),
    }
    if layer_first_pages:
        section.update({
            "page_rows": rows,
            "max_pages": layer_first_pages,
            "moe": [{"pages": layer_first_pages, "kernel": f"pre_moe_{group}"}],
            "head_pages": head_pages,
        })
        section["scratch"]["moe_scratch"] = {
            "dtype": "bf16", "shape": [4, group + 1, 2560],
        }
    return section


def entry(name: str, dtype: str, shape: list[int], shared: dict[str, dict], force: bool = False) -> dict:
    if name in shared and not force and name not in POSITIONAL:
        return dict(shared[name])
    width = {"f32": 4, "i32": 4, "bf16": 2, "u8": 1}[dtype]
    n = width
    for dim in shape:
        n *= dim
    return {"name": name, "bytes": n, "dtype": DTYPE[dtype], "shape": shape}


def compiled_entry(entry: dict) -> dict:
    dtype = str(entry["dtype"]).removeprefix("torch.")
    if dtype not in DTYPE_NUM:
        raise SystemExit(f"compile report has unsupported dtype {dtype} for {entry['name']}")
    return {
        "name": entry["name"],
        "bytes": int(entry["bytes"]),
        "dtype": DTYPE_NUM[dtype],
        "shape": [int(v) for v in entry["shape"]],
    }


def make_role(role: str, shared: dict[str, dict], rows: int, decode: bool,
              compiled: dict | None = None) -> dict:
    res_in = entry("res_in", "f32", [rows, 4, 2560], shared)
    res_mid = entry("res_mid", "f32", [rows, 4, 2560], shared)
    mixed_a = entry("mixed_attn", "bf16", [rows, 2560], shared)
    inj_a = entry("injection_attn", "bf16", [rows, 4], shared)
    mixed_f = entry("mixed_ffn", "bf16", [rows, 2560], shared)
    inj_f = entry("injection_ffn", "bf16", [rows, 4], shared)
    moe_out = entry("moe_out", "bf16", [rows, 2560], shared)
    scalar = entry("layer_index", "i32", [1], shared)
    valid = entry("valid_tokens", "i32", [1], shared)

    if role in ("layer_gdn", "dec_gdn", "ver_gdn"):
        ins = [res_in, scalar, entry("gdn_index", "i32", [1], shared)]
        if not decode:
            ins.append(valid)
        ins.extend([
            entry("state_active", "f32", [1], shared), res_mid, mixed_a, inj_a,
            mixed_f, inj_f, moe_out,
        ])
        weights = sorted(set(HC) | set(GDN) | set(MOE))
        outs = [entry("res_out", "f32", [rows, 4, 2560], shared)]
        if role == "ver_gdn":
            outs += [
                entry("gdn_state_rows", "f32", [rows, 1, 48, 128, 128], shared),
                entry("gdn_conv_rows", "bf16", [rows, 1, 3, 10240], shared),
            ]
    elif role in ("layer_qsa", "dec_qsa", "ver_qsa"):
        pooled = 4 if (decode or role == "ver_qsa") else (rows + 3) // 4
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
    elif role in ("pre_gdn", "pre_qsa"):
        res_mid_out = entry("res_mid", "f32", [rows, 4, 2560], shared, True)
        if role == "pre_gdn":
            ins = [
                res_in, scalar, entry("gdn_index", "i32", [1], shared),
                valid, entry("state_active", "f32", [1], shared),
                mixed_a, inj_a, mixed_f, inj_f,
            ]
            weights = sorted(set(HC) | set(GDN))
        else:
            ins = [
                res_in, scalar, entry("qsa_index", "i32", [1], shared),
                entry("positions", "i32", [rows], shared),
                entry("prefix", "i32", [1], shared),
                entry("kv_length", "i32", [1], shared),
                entry("query_count", "i32", [1], shared),
                entry("cache_location", "i32", [2], shared),
                entry("pages", "i32", [32], shared),
                entry("q_cos", "bf16", [rows, 32], shared, True),
                entry("q_sin", "bf16", [rows, 32], shared, True),
                entry("index_cos", "bf16", [(rows + 3) // 4, 32], shared, True),
                entry("index_sin", "bf16", [(rows + 3) // 4, 32], shared, True),
                entry("cos_block_base", "i32", [1], shared), valid,
                mixed_a, inj_a, mixed_f, inj_f,
            ]
            weights = sorted(set(HC) | set(QSA))
        outs = [res_mid_out]
    elif role in ("ple", "dec_ple", "ver_ple"):
        ins = [res_in, entry("ple_embd", "bf16", [1, rows, 2560], shared)]
        weights = sorted(PLE)
        outs = [entry("res_out", "f32", [rows, 4, 2560], shared)]
        if role == "ver_ple":
            outs += [
                entry("ple_state_rows", "bf16", [1, rows, 9, 10240], shared),
                entry("state_out", "bf16", [1, 9, 10240], shared),
            ]
    elif role in ("head", "dec_head", "ver_head"):
        ins = [res_in, entry("mixed", "bf16", [rows, 2560], shared)]
        weights = sorted(HEAD)
        outs = [entry("logits", "f32", [rows, 248320], shared)]
    elif role in ("pre_moe_256", "pre_moe_1024", "pre_moe_2048", "pre_moe_4096"):
        rows = int(role.rsplit("_", 1)[1])
        ins = [
            entry("res_mid", "f32", [rows, 4, 2560], shared, True),
            entry("layer_index", "i32", [1], shared),
            entry("mixed_ffn", "bf16", [rows, 2560], shared, True),
            entry("injection_ffn", "bf16", [rows, 4], shared, True),
            entry("moe_scratch", "bf16", [4, rows + 1, 2560], shared, True),
            entry("moe_out", "bf16", [rows, 2560], shared, True),
        ]
        weights = sorted(set(HC_FFN) | set(MOE))
        outs = [entry("res_out", "f32", [rows, 4, 2560], shared, True)]
    else:
        raise KeyError(role)

    if compiled is not None:
        # The compile report is the authoritative post-NVFP4 IO list: it
        # includes the extra *_scale/*_scale2 banks and the packed FP4 shapes.
        ins.extend(compiled_entry(item) for item in compiled.get("inputs", []))
    else:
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
    ap.add_argument("--verify-layers", action="store_true",
                    help="emit verify_layers and the ver_* 4-row roles")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--compile-report", type=Path,
                    help="use this compile_report.json as the authoritative weight/state IO list")
    ap.add_argument("--no-fused", action="store_true",
                    help="omit the old fused decode/prefill roles (required with new dense NVFP4 banks)")
    ap.add_argument("--layer-first-pages", type=int, default=0,
                    help="emit ABI v2 layer-first prefill with this many 256-row pages")
    ap.add_argument("--head-pages", choices=("last", "all"), default="last")
    args = ap.parse_args()

    fused = json.loads(args.fused_manifest.read_text())
    shared_list = fused["kernels"]["prefill"]["in"] + fused["kernels"]["prefill"]["out"]
    shared = {item["name"]: item for item in shared_list}
    report = json.loads(args.compile_report.read_text()) if args.compile_report else {}
    out = {
        "format": 1,
        "model": "qwen4exp",
        "context": fused["context"],
        "cores": 4,
        "params": fused.get("params", {}),
        "kernels": {},
    }
    for role in ("layer_gdn", "layer_qsa", "ple", "head"):
        out["kernels"][role] = make_role(
            role, shared, 256, False, compiled=report.get(role)
        )
        path = args.kernels_dir / out["kernels"][role]["file"]
        if not args.allow_missing and not path.exists():
            raise SystemExit(f"missing compiled kernel {path}")
    if not args.no_decode_layers:
        for role in ("dec_gdn", "dec_qsa", "dec_ple", "dec_head"):
            out["kernels"][role] = make_role(
                role, shared, 1, True, compiled=report.get(role)
            )
            path = args.kernels_dir / out["kernels"][role]["file"]
            if not args.allow_missing and not path.exists():
                raise SystemExit(f"missing compiled kernel {path}")
    if args.verify_layers:
        for role in ("ver_gdn", "ver_qsa", "ver_ple", "ver_head"):
            out["kernels"][role] = make_role(
                role, shared, 4, True, compiled=report.get(role)
            )
            path = args.kernels_dir / out["kernels"][role]["file"]
            if not args.allow_missing and not path.exists():
                raise SystemExit(f"missing compiled kernel {path}")

    if not args.no_fused and "decode" in fused["kernels"]:
        dec = dict(fused["kernels"]["decode"])
        if args.decode_file:
            dec["file"] = args.decode_file
        out["kernels"]["decode"] = dec
    if not args.no_fused and args.keep_fused_prefill and "prefill" in fused["kernels"]:
        out["kernels"]["prefill"] = fused["kernels"]["prefill"]
    if args.layer_first_pages:
        group = 256 * args.layer_first_pages
        if group not in (256, 1024, 2048, 4096):
            raise SystemExit("layer-first pages must give a 256/1024/2048/4096-row MoE batch")
        for role in ("pre_gdn", "pre_qsa"):
            out["kernels"][role] = make_role(
                role, shared, 256, False, compiled=report.get(role)
            )
            path = args.kernels_dir / out["kernels"][role]["file"]
            if not args.allow_missing and not path.exists():
                raise SystemExit(f"missing compiled kernel {path}")
        # Emit every MoE tier whose axmodel exists so the host can pick the
        # largest tier that fits a batch chunk.
        tiers = []
        for pages in (1, 4, 8, 16):
            if pages > args.layer_first_pages:
                break
            role = f"pre_moe_{256 * pages}"
            if not (args.kernels_dir / f"{role}.axmodel").exists():
                continue
            out["kernels"][role] = make_role(
                role, shared, 256, False, compiled=report.get(role)
            )
            tiers.append({"pages": pages, "kernel": role})
        if not any(t["pages"] == args.layer_first_pages for t in tiers):
            raise SystemExit(f"missing requested {f'pre_moe_{group}.axmodel'}")
        moe_tiers = tiers
    out["prefill_layers"] = layered_section(
        256, False, args.layer_first_pages, args.head_pages)
    if args.layer_first_pages:
        out["prefill_layers"]["moe"] = moe_tiers
    if not args.no_decode_layers:
        out["decode_layers"] = layered_section(1, True)
    if args.verify_layers:
        out["verify_layers"] = layered_section(4, True, verify=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    calls = f"{len(out['prefill_layers']['calls'])} prefill calls"
    if "decode_layers" in out:
        calls += f", {len(out['decode_layers']['calls'])} decode calls"
    if "verify_layers" in out:
        calls += f", {len(out['verify_layers']['calls'])} verify calls"
    print(f"wrote {args.output}: {calls}, kernels {', '.join(out['kernels'])}")


if __name__ == "__main__":
    main()

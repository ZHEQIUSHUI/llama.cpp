#!/usr/bin/env python3
"""Dump MiniCPM5-MoE hidden states/logits from the upstream Transformers code.

The installed Transformers does not ship minicpm5_moe, so this script loads the
upstream implementation from ``refs/transformers-minicpm5`` exactly as the M1
reference does.  Sharded HF checkpoints are assigned one shard at a time onto a
meta-device model, avoiding a second 30 GB state-dict copy.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch


def load_ref_module(ref_root: Path):
    pkg = "transformers.models.minicpm5_moe"
    parent = __import__("transformers.models", fromlist=["x"])
    p = types.ModuleType(pkg)
    p.__path__ = [str(ref_root)]
    p.__package__ = pkg
    sys.modules[pkg] = p
    setattr(parent, "minicpm5_moe", p)

    def load(name):
        spec = importlib.util.spec_from_file_location(pkg + "." + name, ref_root / (name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod

    cfgmod = load("configuration_minicpm5_moe")
    mod = load("modeling_minicpm5_moe")

    # This upstream snapshot targets a newer Transformers whose output classes
    # spell the cache field ``cache``; the installed release spells it
    # ``past_key_values``. Accept both without touching the reference source.
    from transformers.modeling_outputs import (
        MoeCausalLMOutputWithPast as _CausalOut,
        MoeModelOutputWithPast as _ModelOut,
    )

    class ModelOut(_ModelOut):
        def __init__(self, *, cache=None, **kwargs):
            cache = kwargs.pop("past_key_values", None) if cache is None else cache
            super().__init__(past_key_values=cache, **kwargs)
            self.cache = self.past_key_values

    class CausalOut(_CausalOut):
        def __init__(self, *, cache=None, **kwargs):
            cache = kwargs.pop("past_key_values", None) if cache is None else cache
            super().__init__(past_key_values=cache, **kwargs)
            self.cache = self.past_key_values

    mod.MoeModelOutputWithPast = ModelOut
    mod.MoeCausalLMOutputWithPast = CausalOut
    return cfgmod, mod


def build_model(root: Path, ref_root: Path):
    cfgmod, mod = load_ref_module(ref_root)
    orig = mod.create_causal_mask

    def compat(*args, cache=None, **kwargs):
        kwargs.setdefault("past_key_values", cache)
        return orig(*args, **kwargs)

    mod.create_causal_mask = compat

    raw = json.loads((root / "config.json").read_text())
    keys = ["vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "hidden_act",
            "max_position_embeddings", "initializer_range", "rms_norm_eps",
            "use_cache", "tie_word_embeddings", "attention_bias", "attention_dropout",
            "moe_intermediate_size", "num_experts_per_tok", "output_router_logits",
            "n_shared_experts", "n_routed_experts", "routed_scaling_factor",
            "n_group", "topk_group", "norm_topk_prob", "bos_token_id",
            "eos_token_id", "pad_token_id", "head_dim", "mlp_layer_types",
            "first_k_dense_replace", "use_gated_attention"]
    kw = {k: raw[k] for k in keys if k in raw}
    kw["rope_parameters"] = {"rope_type": "default", "rope_theta": raw.get("rope_theta", 5_000_000.0)}
    cfg = cfgmod.MiniCPM5MoeConfig(**kw)

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = mod.MiniCPM5MoeForCausalLM(cfg).eval()
    finally:
        torch.set_default_dtype(old_dtype)
    # Seed the non-persistent RoPE buffers too; weights are copied below.
    # ``to_empty`` allocates every buffer uninitialized, and the RoPE inverse
    # frequencies are not part of the checkpoint state dict.
    model.to_empty(device="cpu")
    for module in model.modules():
        if hasattr(module, "compute_default_rope_parameters") and hasattr(module, "inv_freq"):
            inv_freq, scaling = module.compute_default_rope_parameters(module.config)
            with torch.no_grad():
                module.inv_freq.copy_(inv_freq)
                if hasattr(module, "original_inv_freq"):
                    module.original_inv_freq.copy_(inv_freq)
            module.attention_scaling = scaling

    from safetensors import safe_open
    index = root / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        weight_map = None
    files = sorted((root / "model.safetensors.index.json").parent.glob("model-*.safetensors")) if index.exists() else [root / "model.safetensors"]
    if not files or not files[0].exists():
        raise SystemExit(f"no safetensors under {root}")

    def read_key(key):
        path = root / weight_map[key] if weight_map else files[0]
        with safe_open(str(path), framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def rename(key):
        if key.endswith(".self_attn.q_proj.weight"):
            return key.replace(".self_attn.q_proj.weight", ".self_attn.q_gate_proj.weight")
        return key

    expert_prefix = ".mlp.experts."
    plain = {}
    if weight_map:
        all_keys = list(weight_map)
    else:
        with safe_open(str(files[0]), framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
    for key in all_keys:
        if expert_prefix in key:
            continue
        plain[rename(key)] = read_key(key)
    missing, unexpected = model.load_state_dict(plain, strict=False)
    print("plain missing", missing, "unexpected", unexpected)
    del plain

    E = cfg.n_routed_experts
    for layer in range(cfg.num_hidden_layers):
        if raw.get("first_k_dense_replace", 0) and layer < int(raw["first_k_dense_replace"]):
            continue
        pref = f"model.layers.{layer}.mlp.experts."
        probe = pref + "0.gate_proj.weight"
        keys = weight_map if weight_map else all_keys
        if probe not in keys:
            # The tiny checkpoint stores the reference's stacked expert form.
            gu = pref + "gate_up_proj"
            dn = pref + "down_proj"
            if gu not in keys or dn not in keys:
                raise SystemExit(f"layer {layer}: neither per-expert nor stacked expert weights")
            model.load_state_dict({gu: read_key(gu), dn: read_key(dn)},
                                  strict=False)
            continue
        gs, us, ds = [], [], []
        for e in range(E):
            gs.append(read_key(pref + f"{e}.gate_proj.weight"))
            us.append(read_key(pref + f"{e}.up_proj.weight"))
            ds.append(read_key(pref + f"{e}.down_proj.weight"))
        sd = {
            f"model.layers.{layer}.mlp.experts.gate_up_proj": torch.stack(
                [torch.cat([g, u], 0) for g, u in zip(gs, us)], 0),
            f"model.layers.{layer}.mlp.experts.down_proj": torch.stack(ds, 0),
        }
        model.load_state_dict(sd, strict=False)
        del gs, us, ds, sd

    for name, p in model.named_parameters():
        if "MiniCPM5MoeTopkRouter" in name or "e_score_correction_bias" in name:
            p.data = p.data.float()
    model.eval()
    return cfg, model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ref-root", type=Path,
                    default=Path("/data2/qsmall/mcpm15/refs/transformers-minicpm5"))
    ap.add_argument("--tokens", default="0,100,101,102")
    ap.add_argument("--layers", default="0,1,2")
    ap.add_argument("--logits", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg, model = build_model(args.model_dir, args.ref_root)
    ids = torch.tensor([[int(x) for x in args.tokens.split(",")]], dtype=torch.long)
    want = {int(x) for x in args.layers.split(",") if x != ""}
    cap = {}

    def hook(layer):
        def f(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            cap[layer] = t.detach()
        return f

    for layer in want:
        model.model.layers[layer].register_forward_hook(hook(layer))
    with torch.no_grad():
        o = model(input_ids=ids, use_cache=False, output_hidden_states=True,
                  logits_to_keep=0)
    for i, h in enumerate(o.hidden_states):
        h[0].float().numpy().tofile(args.out_dir / f"hidden_{i:02d}.bin")
    for layer, h in cap.items():
        h[0].float().numpy().tofile(args.out_dir / f"layer_{layer:02d}.bin")
    if args.logits:
        o.logits[0].float().numpy().tofile(args.out_dir / "logits.bin")
    (args.out_dir / "meta.json").write_text(json.dumps({
        "layers": len(o.hidden_states) - 1, "tokens": ids.shape[1],
        "hidden": cfg.hidden_size, "vocab": cfg.vocab_size,
    }))
    print("dumped", len(o.hidden_states), "hidden states; hooks", sorted(cap))


if __name__ == "__main__":
    main()


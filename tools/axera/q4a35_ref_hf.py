#!/usr/bin/env python3
"""Layer-streamed Transformers reference for Qwen4-35B-A3B NVFP4.

The checkpoint is 336 GiB, so this script never instantiates the full model on a
device. Each decoder layer is created on the meta device, its checkpoint tensors
are loaded from safetensors, the layer is evaluated, and the layer is released.
The 50 GiB n-gram table is read by row instead of being materialized.
"""

from __future__ import annotations

import argparse
import bisect
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
)

PROMPT = "中国的首都是北京。请用一句话介绍这座城市。"


class LazyNGramEmbedding(nn.Module):
    """Gather n-gram rows from the 128 checkpoint shards."""

    def __init__(self, model_dir: Path, weight_map: dict[str, str], prefix: str):
        super().__init__()
        # The official wrapper only reads weight.device to select a load device.
        self.register_buffer("weight", torch.empty(0, device="meta"), persistent=False)
        by_index: dict[int, tuple[str, str]] = {}
        for name, shard in weight_map.items():
            if not name.startswith(prefix + ".shard_"):
                continue
            index = int(name.rpartition(".shard_")[2].partition(".")[0])
            by_index[index] = (name, shard)
        if not by_index:
            raise ValueError(f"no PLE shards under {prefix}")

        self.model_dir = model_dir
        self.rows: list[tuple[str, str]] = []
        self.row_starts: list[int] = []
        self.row_dim = 0
        total = 0
        for index in sorted(by_index):
            name, shard = by_index[index]
            with safe_open(model_dir / shard, framework="pt", device="cpu") as f:
                shape = f.get_slice(name).get_shape()
            rows, row_dim = int(shape[0]), int(shape[1])
            if self.row_dim and row_dim != self.row_dim:
                raise ValueError(f"PLE row dim changed from {self.row_dim} to {row_dim}")
            self.row_dim = row_dim
            self.rows.append((name, shard))
            self.row_starts.append(total)
            total += rows
        self.total_rows = total

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.detach().reshape(-1).cpu().tolist()
        out = torch.empty((len(flat), self.row_dim), dtype=torch.bfloat16)
        handles: dict[str, object] = {}
        try:
            for pos, row in enumerate(flat):
                shard_idx = bisect.bisect_right(self.row_starts, int(row)) - 1
                local = int(row) - self.row_starts[shard_idx]
                name, shard = self.rows[shard_idx]
                handle = handles.get(shard)
                if handle is None:
                    handle = safe_open(self.model_dir / shard, framework="pt", device="cpu")
                    handles[shard] = handle
                out[pos].copy_(handle.get_slice(name)[local : local + 1].squeeze(0))
        finally:
            for handle in handles.values():
                handle.__exit__(None, None, None)
        return out.reshape(*ids.shape, self.row_dim)


def load_weight(root: Path, shard: str, name: str) -> torch.Tensor:
    with safe_open(root / shard, framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def load_module(root: Path, weight_map: dict[str, str], prefix: str, module: nn.Module, drop: tuple[str, ...] = ()) -> None:
    state: dict[str, torch.Tensor] = {}
    grouped: dict[str, list[tuple[str, str]]] = {}
    for name, shard in weight_map.items():
        if not name.startswith(prefix):
            continue
        local = name[len(prefix) :]
        if any(local.startswith(part) for part in drop):
            continue
        grouped.setdefault(shard, []).append((local, name))
    for shard, items in grouped.items():
        with safe_open(root / shard, framework="pt", device="cpu") as f:
            for local, name in items:
                state[local] = f.get_tensor(name)
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    allowed = {
        "ple.ple_embedding.ngram_heads_vocab_sizes",
        "ple.ple_embedding.ngram_heads_offsets",
    }
    bad_missing = [name for name in missing if name not in allowed]
    if bad_missing or unexpected:
        raise RuntimeError(f"weight mismatch for {prefix}: missing={bad_missing} unexpected={unexpected}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/data/junda/hf/Qwen3.8-Flash-Next"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--prompt-tokens", type=Path, help="optional JSON/txt token id list")
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--max-layers", type=int, default=0)
    parser.add_argument(
        "--gguf", type=Path,
        help="read dequantised weights from this runtime GGUF instead of safetensors",
    )
    parser.add_argument(
        "--aux", action="store_true",
        help="dump per-layer HC/attn/MoE interface tensors for kernel packages",
    )
    parser.add_argument(
        "--aux-layers", default="0,3",
        help="comma separated layer indices to capture with --aux",
    )
    return parser.parse_args()


def read_tokens(args: argparse.Namespace, root: Path) -> list[int]:
    if args.prompt_tokens:
        text = args.prompt_tokens.read_text().strip()
        if text.startswith("["):
            return [int(v) for v in json.loads(text)]
        return [int(v) for v in text.replace(",", " ").split()]
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    return tok.encode(args.prompt, add_special_tokens=False).ids


def tensor_stats(t: torch.Tensor) -> dict[str, float | list[int] | str]:
    x = t.detach().float()
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).removeprefix("torch."),
        "mean": float(x.mean()),
        "std": float(x.std()) if x.numel() > 1 else 0.0,
        "min": float(x.min()),
        "max": float(x.max()),
    }


def _save_aux(outdir: Path, layer_idx: int, name: str, value) -> None:
    if value is None:
        return
    import numpy as np
    arr = value.detach().float().cpu().numpy()
    np.save(outdir / "aux" / f"L{layer_idx:02d}" / f"{name}.npy", arr)


def register_aux_hooks(layer, layer_idx: int, outdir: Path) -> None:
    """Capture the tensors the layered kernels consume.

    ``res_in``/``res_mid`` are the 4-branch HC residuals; ``mixed_*`` and
    ``injection_*`` are the HC-read outputs the pre_gdn/pre_qsa/pre_moe kernels
    take.  The GatedResidual returns ``(mixed, hyper_input, injection)``, so
    res_mid is recomputed exactly as the decoder layer does it.
    """
    base = outdir / "aux" / f"L{layer_idx:02d}"
    base.mkdir(parents=True, exist_ok=True)
    cap: dict = {}

    def attn_pre(module, inputs):
        cap["res_in"] = inputs[0]

    def attn_hc(module, inputs, output):
        cap["mixed_attn"] = output[0]
        cap["attn_hyper"] = output[1]
        cap["injection_attn"] = output[2]

    def attn_out(module, inputs, output):
        value = output[0] if isinstance(output, tuple) else output
        cap["attn_out"] = value
        if "attn_hyper" in cap:
            inj = cap["injection_attn"].unsqueeze(-1)
            cap["res_mid"] = cap["attn_hyper"] + (value.unsqueeze(-2) * inj).flatten(-2)

    def mlp_pre(module, inputs):
        cap["mixed_ffn"] = inputs[0]

    def mlp_hc(module, inputs, output):
        cap["injection_ffn"] = output[2]

    layer.attn_hyper_connection.register_forward_pre_hook(attn_pre)
    layer.attn_hyper_connection.register_forward_hook(attn_hc)
    attn_module = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    attn_module.register_forward_hook(attn_out)
    layer.mlp.register_forward_pre_hook(mlp_pre)
    layer.mlp_hyper_connection.register_forward_hook(mlp_hc)

    original = layer.forward

    def forward_with_dump(*a, **kw):
        cap.clear()
        result = original(*a, **kw)
        for name, value in list(cap.items()):
            if name in ("attn_hyper",):
                continue
            if name in ("res_in", "res_mid"):
                # [1, T, hc*H] -> [T, hc, H]
                arr = value.detach().float().cpu().numpy()[0]
                hc = getattr(layer.attn_hyper_connection, "hc_count", None)
                if hc:
                    arr = arr.reshape(arr.shape[0], hc, arr.shape[1] // hc)
                import numpy as np
                np.save(base / f"{name}.npy", arr)
            else:
                _save_aux(outdir, layer_idx, name, value)
        import numpy as np
        np.save(base / "res_out.npy",
                result.detach().float().cpu().numpy()[0].reshape(
                    result.shape[1],
                    getattr(layer.attn_hyper_connection, "hc_count", 4),
                    result.shape[-1] // getattr(layer.attn_hyper_connection, "hc_count", 4)))
        return result

    layer.forward = forward_with_dump


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.model

    from transformers.models.qwen4_exp import Qwen4ExpTextConfig

    raw_cfg = json.loads((root / "config.json").read_text())
    config = Qwen4ExpTextConfig(**raw_cfg["text_config"])
    config._attn_implementation = "eager"
    weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    store = None
    if args.gguf is not None:
        from q4a35_gguf_ref import GGUFReferenceWeights
        store = GGUFReferenceWeights(args.gguf)
    tokens = read_tokens(args, root)
    token_t = torch.tensor([tokens], dtype=torch.long)
    n_tokens = token_t.shape[1]
    n_layers = min(config.num_hidden_layers, args.max_layers or config.num_hidden_layers)
    (args.out / "tokens.json").write_text(json.dumps(tokens) + "\n")
    print(f"tokens={n_tokens} layers={n_layers} prompt={args.prompt!r}", flush=True)

    embed_name = "model.language_model.embed_tokens.weight"
    if store is None:
        embed = load_weight(root, weight_map[embed_name], embed_name)
        hidden = F.embedding(token_t, embed).to(torch.bfloat16)
        del embed
    else:
        hidden = store.embedding(token_t)
    np.save(args.out / "embedding.npy", hidden.float().numpy()[0])

    position_ids = torch.arange(n_tokens, dtype=torch.long).view(1, 1, -1).expand(4, 1, -1)
    text_positions = position_ids[0]
    rope_positions = position_ids[1:]
    rotary = Qwen4ExpTextRotaryEmbedding(config)
    position_embeddings = rotary(torch.empty_like(hidden), rope_positions)

    cache = __import__("transformers.cache_utils", fromlist=["DynamicCache"]).DynamicCache(config=config)
    mask_kwargs = {
        "config": config,
        "inputs_embeds": hidden,
        "attention_mask": None,
        "past_key_values": cache,
        "position_ids": text_positions,
        "allow_is_causal_skip": False,
    }
    attention_mask = create_causal_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    eos = config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    ple_input_ids = token_t
    if conv_mask is not None:
        ple_input_ids = torch.where(conv_mask.bool(), token_t, torch.full_like(token_t, int(eos)))

    hidden = hidden.repeat(1, 1, config.hc_count)
    started = time.time()
    stats = []
    for layer_idx in range(n_layers):
        t0 = time.time()
        with torch.device("meta"):
            layer = Qwen4ExpTextDecoderLayer(config, layer_idx)
        prefix = f"model.language_model.layers.{layer_idx}."
        if layer.ple is not None:
            if store is None:
                table_prefix = prefix + "ple.ple_embedding.ngram_embedding"
                layer.ple.ple_embedding.ngram_embedding = LazyNGramEmbedding(
                    root, weight_map, table_prefix
                )
            else:
                layer.ple.ple_embedding.ngram_embedding = store.ngram_embedding()
        if store is None:
            load_module(
                root, weight_map, prefix, layer,
                drop=("ple.ple_embedding.ngram_embedding.",),
            )
        else:
            from q4a35_gguf_ref import load_module_from_gguf
            load_module_from_gguf(store, layer_idx, layer)
        if args.aux and layer_idx in {int(v) for v in args.aux_layers.split(",")}:
            register_aux_hooks(layer, layer_idx, args.out)
        if layer_idx == 1 and layer.ple is not None:
            # The prefill GDN/PLE unit tests consume the layer-1 PLE input
            # embedding and the PLE delta as separate reference tensors.
            def _ple_hook(_m, _a, _kw, out):
                value = out[0] if isinstance(out, tuple) else out
                np.save(
                    args.out / "ple_out_L01.npy",
                    value.detach().float().numpy(),
                )

            def _ple_embd_hook(_m, _a, _kw, out):
                value = out[0] if isinstance(out, tuple) else out
                np.save(
                    args.out / "ple_embd_L01.npy",
                    value.detach().float().numpy(),
                )

            layer.ple.register_forward_hook(_ple_hook, with_kwargs=True)
            layer.ple.ple_embedding.register_forward_hook(
                _ple_embd_hook, with_kwargs=True
            )
        hidden = layer(
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            conv_mask=conv_mask,
            cache=cache,
            ple_input_ids=ple_input_ids,
        )
        arr = hidden.float().numpy()[0]
        np.save(args.out / f"layer_{layer_idx:02d}.npy", arr)
        stats.append({"layer": layer_idx, "seconds": time.time() - t0, **tensor_stats(hidden)})
        print(f"layer {layer_idx:02d} {time.time() - t0:.2f}s shape={tuple(hidden.shape)}", flush=True)
        del layer
        gc.collect()

    with torch.device("meta"):
        mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
    if store is None:
        load_module(
            root, weight_map,
            "model.language_model.hyper_connection_mixer.", mixer,
        )
    else:
        missing, unexpected = mixer.load_state_dict(
            store.mixer_state(), strict=False, assign=True
        )
        if missing or unexpected:
            raise RuntimeError(
                f"GGUF mixer mismatch: missing={missing} unexpected={unexpected}"
            )
    final_hidden = mixer(hidden)
    np.save(args.out / "final_norm.npy", final_hidden.float().numpy()[0])

    if store is None:
        logits_weight = load_weight(root, weight_map["lm_head.weight"], "lm_head.weight")
    else:
        logits_weight = store.lm_head()
    logits = F.linear(final_hidden, logits_weight)
    np.save(args.out / "logits.npy", logits.float().numpy()[0])
    np.save(args.out / "logits_last.npy", logits.float().numpy()[0, -1])

    meta = {
        "prompt": args.prompt,
        "n_tokens": n_tokens,
        "n_layers": n_layers,
        "seconds": time.time() - started,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "layer_stats": stats,
        "final_norm": tensor_stats(final_hidden),
        "logits": tensor_stats(logits),
        "argmax_last": int(logits[0, -1].argmax()),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("n_tokens", "n_layers", "seconds", "argmax_last")}, indent=2), flush=True)


if __name__ == "__main__":
    main()

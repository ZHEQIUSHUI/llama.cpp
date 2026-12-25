#!/usr/bin/env python3
"""Convert FunAudioLLM/Fun-ASR-Nano-2512 (model.pt + config.yaml + Qwen3-0.6B/)
into two llama.cpp GGUF files:
  1) Text LLM GGUF   (--mode text)  : Qwen3-0.6B BF16 GGUF via convert_hf_to_gguf.py
  2) Audio MMPROJ    (--mode mmproj): SenseVoiceEncoderSmall (70L SAN-M) + 2L Adaptor GGUF
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "gguf-py"))
import gguf  # noqa: E402


FUN_ASR_NANO_CHAT_TEMPLATE = (
    "{%- if messages[0].role == 'system' -%}"
    "{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' -}}"
    "{%- else -%}"
    "{{- '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' -}}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
    "{%- if not (loop.first and message.role == 'system') -%}"
    "{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\n' -}}"
    "{%- endif -%}"
)


def load_state_dict(model_dir: Path) -> dict[str, torch.Tensor]:
    sd = torch.load(model_dir / "model.pt", map_location="cpu")
    return sd.get("state_dict", sd)


def convert_text(model_dir: Path, out_file: Path, tmp_hf_dir: Path, outtype: str, model_name: str):
    sd = load_state_dict(model_dir)
    qwen_dir = model_dir / "Qwen3-0.6B"
    if tmp_hf_dir.exists():
        shutil.rmtree(tmp_hf_dir)
    tmp_hf_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("config.json", "generation_config.json", "merges.txt", "tokenizer.json", "vocab.json"):
        src = qwen_dir / fname
        if src.is_file():
            shutil.copy(src, tmp_hf_dir / fname)

    # Override chat_template in tokenizer_config.json to clean ChatML (no <think> block)
    tok_cfg = json.loads((qwen_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok_cfg["chat_template"] = FUN_ASR_NANO_CHAT_TEMPLATE
    (tmp_hf_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Extract llm.model.* tensors (verify tie_word_embeddings with llm.lm_head.weight)
    llm_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("llm.model."):
            llm_sd[k[len("llm."):]] = v.contiguous()
    if "llm.lm_head.weight" in sd and "llm.model.embed_tokens.weight" in sd:
        tied = torch.equal(sd["llm.lm_head.weight"], sd["llm.model.embed_tokens.weight"])
        print(f"[text] llm.lm_head tied to embed_tokens: {tied}", flush=True)
        if not tied:
            llm_sd["lm_head.weight"] = sd["llm.lm_head.weight"].contiguous()

    save_file(llm_sd, str(tmp_hf_dir / "model.safetensors"))
    print(f"[text] staged {len(llm_sd)} tensors to {tmp_hf_dir}", flush=True)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(HERE / "convert_hf_to_gguf.py"),
        str(tmp_hf_dir),
        "--outtype",
        outtype,
        "--model-name",
        model_name,
        "--outfile",
        str(out_file),
    ]
    print("[text] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"[text] wrote {out_file} ({out_file.stat().st_size / 1e6:.1f} MB)", flush=True)


def _map_block_suffix(rest: str) -> str:
    table = {
        "norm1.weight": "ln1.weight",
        "norm1.bias": "ln1.bias",
        "norm2.weight": "ln2.weight",
        "norm2.bias": "ln2.bias",
        "self_attn.linear_q_k_v.weight": "attn_qkv.weight",
        "self_attn.linear_q_k_v.bias": "attn_qkv.bias",
        "self_attn.fsmn_block.weight": "fsmn.weight",
        "self_attn.linear_out.weight": "attn_out.weight",
        "self_attn.linear_q.weight": "attn_q.weight",
        "self_attn.linear_q.bias": "attn_q.bias",
        "self_attn.linear_k.weight": "attn_k.weight",
        "self_attn.linear_k.bias": "attn_k.bias",
        "self_attn.linear_v.weight": "attn_v.weight",
        "self_attn.linear_v.bias": "attn_v.bias",
        "self_attn.linear_out.bias": "attn_out.bias",
        "feed_forward.w_1.weight": "ffn_up.weight",
        "feed_forward.w_1.bias": "ffn_up.bias",
        "feed_forward.w_2.weight": "ffn_down.weight",
        "feed_forward.w_2.bias": "ffn_down.bias",
    }
    if rest not in table:
        raise KeyError(f"Unexpected block tensor suffix: {rest}")
    return table[rest]


def convert_mmproj(model_dir: Path, out_file: Path, outtype: str, model_name: str):
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))
    enc_cfg = cfg["audio_encoder_conf"]
    adp_cfg = cfg["audio_adaptor_conf"]
    fe_cfg = cfg["frontend_conf"]

    num_blocks = int(enc_cfg["num_blocks"])      # 50 (1 enc0 + 49 encoders)
    tp_blocks = int(enc_cfg["tp_blocks"])        # 20
    n_enc_rest = num_blocks - 1                  # 49
    total_stack = n_enc_rest + tp_blocks         # 69
    d_model = int(enc_cfg["output_size"])        # 512
    n_heads = int(enc_cfg["attention_heads"])    # 4
    ffn_dim = int(enc_cfg["linear_units"])       # 2048
    fsmn_k = int(enc_cfg["kernel_size"])         # 11
    n_mels = int(fe_cfg["n_mels"])               # 80
    lfr_m = int(fe_cfg["lfr_m"])                 # 7
    lfr_n = int(fe_cfg["lfr_n"])                 # 6
    input_size = n_mels * lfr_m                  # 560
    adp_llm = int(adp_cfg["llm_dim"])            # 1024
    adp_layers = int(adp_cfg["n_layer"])         # 2
    adp_heads = int(adp_cfg.get("attention_heads", 8))
    adp_ffn = adp_llm // 4                       # 256
    use_lfr = bool(adp_cfg.get("use_low_frame_rate", True))

    sd = load_state_dict(model_dir)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_file), "clip")
    w.add_type(gguf.GGUFType.MMPROJ)
    w.add_name(model_name)
    w.add_clip_has_vision_encoder(False)
    w.add_clip_has_audio_encoder(True)
    w.add_clip_projector_type(gguf.VisionProjectorType.FUN_ASR_NANO)

    # Standard clip.audio.* metadata
    w.add_uint32("clip.audio.embedding_length", d_model)
    w.add_uint32("clip.audio.feed_forward_length", ffn_dim)
    w.add_uint32("clip.audio.projection_dim", adp_llm)
    w.add_uint32("clip.audio.attention.head_count", n_heads)
    w.add_float32("clip.audio.attention.layer_norm_epsilon", 1e-5)
    w.add_uint32("clip.audio.block_count", total_stack)
    w.add_uint32("clip.audio.num_mel_bins", n_mels)

    # Fun-ASR-Nano specific metadata
    w.add_uint32("clip.audio.fun_asr_nano.input_size", input_size)
    w.add_uint32("clip.audio.fun_asr_nano.num_blocks", num_blocks)
    w.add_uint32("clip.audio.fun_asr_nano.tp_blocks", tp_blocks)
    w.add_uint32("clip.audio.fun_asr_nano.fsmn_kernel_size", fsmn_k)
    w.add_uint32("clip.audio.fun_asr_nano.lfr_m", lfr_m)
    w.add_uint32("clip.audio.fun_asr_nano.lfr_n", lfr_n)
    w.add_uint32("clip.audio.fun_asr_nano.adaptor_layers", adp_layers)
    w.add_uint32("clip.audio.fun_asr_nano.adaptor_heads", adp_heads)
    w.add_uint32("clip.audio.fun_asr_nano.adaptor_ffn_dim", adp_ffn)
    w.add_bool("clip.audio.fun_asr_nano.use_low_frame_rate", use_lfr)

    if outtype == "bf16":
        w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    elif outtype == "q8_0":
        w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    else:
        w.add_file_type(gguf.LlamaFileType.ALL_F32)

    mapped: list[tuple[str, torch.Tensor]] = []
    for k, v in sd.items():
        if k.startswith("audio_encoder.encoders0.0."):
            rest = k[len("audio_encoder.encoders0.0."):]
            new_name = f"a.enc0.{_map_block_suffix(rest)}"
        elif k.startswith("audio_encoder.encoders."):
            parts = k.split(".", 3)
            idx = int(parts[2])
            new_name = f"a.blk.{idx}.{_map_block_suffix(parts[3])}"
        elif k.startswith("audio_encoder.tp_encoders."):
            parts = k.split(".", 3)
            idx = n_enc_rest + int(parts[2])
            new_name = f"a.blk.{idx}.{_map_block_suffix(parts[3])}"
        elif k.startswith("audio_encoder.after_norm."):
            new_name = "a.after_ln." + k.rsplit(".", 1)[-1]
        elif k.startswith("audio_encoder.tp_norm."):
            new_name = "a.tp_ln." + k.rsplit(".", 1)[-1]
        elif k.startswith("audio_adaptor.linear1."):
            new_name = "mm.a.mlp.1." + k.rsplit(".", 1)[-1]
        elif k.startswith("audio_adaptor.linear2."):
            new_name = "mm.a.mlp.2." + k.rsplit(".", 1)[-1]
        elif k.startswith("audio_adaptor.blocks."):
            parts = k.split(".", 3)
            idx = int(parts[2])
            new_name = f"mm.a.blk.{idx}.{_map_block_suffix(parts[3])}"
        else:
            continue
        mapped.append((new_name, v))

    print(f"[mmproj] exporting {len(mapped)} tensors (outtype={outtype}, use_lfr={use_lfr})", flush=True)
    for name, tensor in mapped:
        arr = tensor.detach().to(torch.float32).contiguous().numpy()
        if name.endswith(".fsmn.weight"):
            # (512, 1, 11) -> tap-major (11, 512) f32
            arr = np.ascontiguousarray(arr[:, 0, :].T, dtype=np.float32)
            w.add_tensor(name, arr)
            continue

        is_2d_matmul = (arr.ndim == 2) and (".ln" not in name)
        if is_2d_matmul and outtype == "bf16":
            q_arr = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.BF16)
            w.add_tensor(name, q_arr, raw_dtype=gguf.GGMLQuantizationType.BF16)
        elif is_2d_matmul and outtype == "q8_0" and (arr.shape[1] % 32 == 0):
            q_arr = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q_arr, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, arr.astype(np.float32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[mmproj] wrote {out_file} ({out_file.stat().st_size / 1e6:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--mode", choices=["text", "mmproj"], required=True)
    ap.add_argument("--outtype", choices=["bf16", "q8_0", "f32"], default="bf16")
    ap.add_argument("--model-name", default="Fun-ASR-Nano-2512")
    ap.add_argument("--tmp-hf-dir", type=Path, default=Path("/tmp/fun_asr_nano_hf_text"))
    ap.add_argument("--outfile", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "text":
        convert_text(args.model_dir, args.outfile, args.tmp_hf_dir, args.outtype, args.model_name)
    else:
        convert_mmproj(args.model_dir, args.outfile, args.outtype, args.model_name)


if __name__ == "__main__":
    main()

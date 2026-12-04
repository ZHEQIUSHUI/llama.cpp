#!/usr/bin/env python3
"""Dequantise a Qwen4Exp runtime GGUF for the CPU reference model.

The CRUN references used to be produced from the original BF16 checkpoint.
R11-Q changes several dense matrices to NVFP4, so the reference must see the
same quantised values as the runtime bank.  This module exposes the GGUF
tensors in the logical orientation and name layout expected by the
Transformers Qwen4Exp modules.  It is intentionally independent of the NPU
runtime loader: no bank packing, reordering, or AX dtype conversion happens
here beyond undoing the converter's layout transforms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import gguf
from gguf.constants import GGMLQuantizationType as QT


E2M1 = np.asarray(
    [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
    dtype=np.float32,
)


def _e4m3_to_f32(b: np.ndarray) -> np.ndarray:
    e = (b >> 3).astype(np.int32) & 15
    m = (b & 7).astype(np.float32)
    normal = (1.0 + m / 8.0) * np.exp2(e.astype(np.float32) - 7.0)
    sub = m * np.float32(2.0**-9)
    return np.where(e == 0, sub, normal).astype(np.float32)


def _decode_nvfp4_blocks(blocks: np.ndarray, scale2: np.ndarray) -> np.ndarray:
    """Decode GGML NVFP4 blocks. ``scale2`` broadcasts over ... x 1 x 1."""
    lead = blocks.shape[:-2]
    k = blocks.shape[-2] * 64
    scales = blocks[..., :4].reshape(*lead, k // 16)
    nibbles = blocks[..., 4:].reshape(*lead, k // 16, 8)
    codes = np.empty((*lead, k // 16, 16), dtype=np.uint8)
    codes[..., :8] = nibbles & 0xF
    codes[..., 8:] = nibbles >> 4
    values = E2M1[codes].reshape(*lead, k // 16, 16)
    block_scale = _e4m3_to_f32(scales) * scale2
    return (values * block_scale[..., None]).reshape(*lead, k)


def _q8_blocks_to_bf16(blocks: np.ndarray) -> np.ndarray:
    """``(rows, blocks, 34)`` Q8_0 -> ``(rows, blocks*32)`` FP32 values."""
    assert blocks.shape[-1] == 34
    scale_bits = np.ascontiguousarray(blocks[..., :2]).view("<f2")
    quants = blocks[..., 2:].view(np.int8).astype(np.float32)
    values = quants * scale_bits.astype(np.float32)
    values = values.reshape(*blocks.shape[:-2], blocks.shape[-2] * 32)
    return values


def _bf16_from_words(words: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(words).copy()).view(torch.bfloat16)


def _bf16_from_f32(values: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(values).copy()).to(torch.bfloat16)


def _grouped_v_heads(tensor: torch.Tensor, dim: int, head_dim: int) -> torch.Tensor:
    """Undo the converter's grouped-by-key-head to tiled layout."""
    keys = 16
    shape = list(tensor.shape)
    dim %= len(shape)
    assert shape[dim] % (keys * head_dim) == 0, (shape, dim, head_dim)
    per_key = shape[dim] // (keys * head_dim)
    tiled = tensor.reshape(
        shape[:dim] + [per_key, keys, head_dim] + shape[dim + 1 :]
    )
    perm = list(range(tiled.ndim))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return tiled.permute(*perm).contiguous().reshape(shape)


class GGUFReferenceWeights:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.reader = gguf.GGUFReader(self.path)
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}
        self.fields = self.reader.fields
        emb = self.tensors["token_embd.weight"]
        self.embedding_rows_count = int(emb.shape[1])
        self.embedding_width = int(emb.shape[0])

    def _tensor(self, name: str):
        try:
            return self.tensors[name]
        except KeyError as error:
            raise KeyError(f"missing GGUF tensor {name!r}") from error

    def logical_shape(self, name: str) -> tuple[int, ...]:
        return tuple(reversed(tuple(int(v) for v in self._tensor(name).shape)))

    def f32(self, name: str) -> torch.Tensor:
        tensor = self._tensor(name)
        if tensor.tensor_type != QT.F32:
            raise ValueError(f"{name}: expected F32, got {tensor.tensor_type.name}")
        return torch.from_numpy(np.asarray(tensor.data, dtype=np.float32).copy())

    def bf16(self, name: str) -> torch.Tensor:
        tensor = self._tensor(name)
        if tensor.tensor_type != QT.BF16:
            raise ValueError(f"{name}: expected BF16, got {tensor.tensor_type.name}")
        data = np.asarray(tensor.data)
        words = np.ascontiguousarray(data).view("<u2")
        return _bf16_from_words(words)

    def zero_centered(self, name: str) -> torch.Tensor:
        return _bf16_from_f32(self.f32(name).numpy() - 1.0)

    def nvfp4(self, name: str) -> torch.Tensor:
        tensor = self._tensor(name)
        if tensor.tensor_type != QT.NVFP4:
            raise ValueError(f"{name}: expected NVFP4, got {tensor.tensor_type.name}")
        logical = self.logical_shape(name)
        if len(logical) != 2:
            raise ValueError(f"{name}: dense dequant needs 2-D, got {logical}")
        data = np.asarray(tensor.data).view(np.uint8)
        if data.shape[0] != logical[0] or data.shape[1] % 36:
            raise ValueError(f"{name}: unexpected raw shape {data.shape}, logical {logical}")
        scale2 = self.f32(name[:-len(".weight")] + ".scale").numpy().reshape(())
        blocks = data.reshape(logical[0], logical[1] // 64, 36)
        return _bf16_from_f32(_decode_nvfp4_blocks(blocks, scale2))

    def mxfp8(self, name: str) -> torch.Tensor:
        tensor = self._tensor(name)
        if tensor.tensor_type != QT.MXFP8:
            raise ValueError(f"{name}: expected MXFP8, got {tensor.tensor_type.name}")
        logical = self.logical_shape(name)
        if len(logical) != 2:
            raise ValueError(f"{name}: dense dequant needs 2-D, got {logical}")
        data = np.asarray(tensor.data).view(np.uint8)
        if data.shape[0] != logical[0] or data.shape[1] % 33:
            raise ValueError(f"{name}: unexpected raw shape {data.shape}, logical {logical}")
        blocks = data.reshape(logical[0], logical[1] // 32, 33)
        e = blocks[:, :, 0].astype(np.uint32)
        scale = np.where(
            e == 0, np.uint32(0x00400000), e << np.uint32(23)
        ).view(np.float32)
        codes = torch.from_numpy(np.ascontiguousarray(blocks[:, :, 1:]))
        values = codes.view(torch.float8_e4m3fn).to(torch.float32).numpy()
        return _bf16_from_f32((values * scale[:, :, None]).reshape(logical))

    def dense(self, name: str) -> torch.Tensor:
        """Return a dense matrix in BF16 regardless of the GGUF runtime format.

        R11-Q keeps some groups (notably QSA) in BF16 while the rest of the
        dense projections are NVFP4, so the reference loader must dispatch on
        the actual GGUF tensor type instead of assuming NVFP4.
        """
        tensor = self._tensor(name)
        if tensor.tensor_type == QT.NVFP4:
            return self.nvfp4(name)
        if tensor.tensor_type == QT.MXFP8:
            return self.mxfp8(name)
        if tensor.tensor_type == QT.BF16:
            return self.bf16(name)
        raise ValueError(
            f"{name}: expected BF16, NVFP4 or MXFP8, got {tensor.tensor_type.name}"
        )

    def nvfp4_experts(self, name: str) -> torch.Tensor:
        tensor = self._tensor(name)
        if tensor.tensor_type != QT.NVFP4:
            raise ValueError(f"{name}: expected NVFP4, got {tensor.tensor_type.name}")
        logical = self.logical_shape(name)
        if len(logical) != 3:
            raise ValueError(f"{name}: expert dequant needs 3-D, got {logical}")
        data = np.asarray(tensor.data).view(np.uint8)
        blocks = data.reshape(logical[0], logical[1], logical[2] // 64, 36)
        scale2 = self.f32(name[:-len(".weight")] + ".scale").numpy()
        return _bf16_from_f32(_decode_nvfp4_blocks(blocks, scale2[:, None, None]))

    def q8(self, name: str) -> np.ndarray:
        tensor = self._tensor(name)
        if tensor.tensor_type != QT.Q8_0:
            raise ValueError(f"{name}: expected Q8_0, got {tensor.tensor_type.name}")
        rows = int(tensor.shape[1])
        row_elems = int(tensor.shape[0])
        data = np.asarray(tensor.data).view(np.uint8)
        return data.reshape(rows, row_elems // 32, 34)

    def embedding(self, token_ids: torch.Tensor) -> torch.Tensor:
        blocks = self.q8("token_embd.weight")
        flat = token_ids.detach().reshape(-1).cpu().numpy().astype(np.int64)
        values = _q8_blocks_to_bf16(blocks[flat])
        return torch.from_numpy(values).to(torch.bfloat16).reshape(
            *token_ids.shape, self.embedding_width
        )

    def ngram_embedding(self) -> "GGUFNGramEmbedding":
        return GGUFNGramEmbedding(self.q8("per_layer_token_embd.weight"))

    def ple_constants(self) -> dict[str, torch.Tensor]:
        multipliers = [int(v) for v in self.fields["qwen4exp.ple.layer_multipliers"].contents()]
        offsets = np.asarray(
            [int(v) for v in self.fields["qwen4exp.ple.head_offsets"].contents()],
            dtype=np.int64,
        )
        sizes = np.asarray(
            [int(v) for v in self.fields["qwen4exp.ple.head_vocab_sizes"].contents()],
            dtype=np.int64,
        )
        return {
            "ple.ple_embedding.layer_multipliers": torch.tensor(multipliers, dtype=torch.int64),
            "ple.ple_embedding.ngram_heads_offsets": torch.from_numpy(offsets.copy()),
            "ple.ple_embedding.ngram_heads_vocab_sizes": torch.from_numpy(sizes.copy()),
        }

    def layer_state(self, layer_idx: int) -> dict[str, torch.Tensor]:
        p = f"blk.{layer_idx}."
        state: dict[str, torch.Tensor] = {}
        if layer_idx % 4 != 3:
            qkv = self.dense(p + "attn_qkv.weight")
            gate = self.dense(p + "attn_gate.weight")
            ssm_out = self.dense(p + "ssm_out.weight")
            state["linear_attn.in_proj_qkv.weight"] = torch.cat(
                (
                    qkv[:2048],
                    qkv[2048:4096],
                    _grouped_v_heads(qkv[4096:], 0, 128),
                ),
                dim=0,
            )
            state["linear_attn.in_proj_z.weight"] = _grouped_v_heads(gate, 0, 128)
            # The runtime loader permutes the packed two-nibble rows; in the
            # dequantised tensor each head therefore spans 128 columns.
            state["linear_attn.out_proj.weight"] = _grouped_v_heads(ssm_out, 1, 128)
            state["linear_attn.in_proj_a.weight"] = _grouped_v_heads(
                self.bf16(p + "ssm_alpha.weight"), 0, 1
            )
            state["linear_attn.in_proj_b.weight"] = _grouped_v_heads(
                self.bf16(p + "ssm_beta.weight"), 0, 1
            )
            state["linear_attn.A_log"] = _grouped_v_heads(
                _bf16_from_f32(torch.log(-self.f32(p + "ssm_a")).numpy()), 0, 1
            )
            state["linear_attn.dt_bias"] = _grouped_v_heads(
                _bf16_from_f32(self.f32(p + "ssm_dt.bias").numpy()), 0, 1
            )
            conv = _bf16_from_f32(
                self.f32(p + "ssm_conv1d.weight").numpy()
            ).reshape(-1, 1, 4)
            state["linear_attn.conv1d.weight"] = torch.cat(
                (conv[:4096], _grouped_v_heads(conv[4096:], 0, 128)),
                dim=0,
            )
            state["linear_attn.norm.weight"] = _bf16_from_f32(
                self.f32(p + "ssm_norm.weight").numpy()
            )
        else:
            state["self_attn.q_proj.weight"] = self.dense(p + "attn_q.weight")
            state["self_attn.k_proj.weight"] = self.dense(p + "attn_k.weight")
            state["self_attn.v_proj.weight"] = self.dense(p + "attn_v.weight")
            state["self_attn.o_proj.weight"] = self.dense(p + "attn_output.weight")
            state["self_attn.q_norm.weight"] = self.zero_centered(p + "attn_q_norm.weight")
            state["self_attn.k_norm.weight"] = self.zero_centered(p + "attn_k_norm.weight")
            state["self_attn.indexer.index_qk_proj.weight"] = torch.cat(
                (
                    self.dense(p + "indexer.q_proj.weight"),
                    self.dense(p + "indexer.k_proj.weight"),
                ),
                dim=0,
            )
            state["self_attn.indexer.q_layernorm.weight"] = self.zero_centered(
                p + "indexer.q_norm.weight"
            )
            state["self_attn.indexer.k_layernorm.weight"] = self.zero_centered(
                p + "indexer.k_norm.weight"
            )

        state["mlp.gate.weight"] = _bf16_from_f32(
            self.f32(p + "ffn_gate_inp.weight").numpy()
        )
        state["mlp.experts.gate_up_proj"] = self.nvfp4_experts(
            p + "ffn_gate_up_exps.weight"
        )
        state["mlp.experts.down_proj"] = self.nvfp4_experts(p + "ffn_down_exps.weight")
        state["mlp.shared_expert.gate_proj.weight"] = self.dense(
            p + "ffn_gate_shexp.weight"
        )
        state["mlp.shared_expert.up_proj.weight"] = self.dense(
            p + "ffn_up_shexp.weight"
        )
        state["mlp.shared_expert.down_proj.weight"] = self.dense(
            p + "ffn_down_shexp.weight"
        )
        state["mlp.shared_expert_gate.weight"] = _bf16_from_f32(
            self.f32(p + "ffn_gate_inp_shexp.weight").numpy()
        )

        for hc, source in (
            ("attn_hyper_connection", "hc_attn"),
            ("mlp_hyper_connection", "hc_ffn"),
        ):
            state[f"{hc}.hc_norm.weight"] = self.zero_centered(p + source + "_norm.weight")
            state[f"{hc}.input_mix_weight_down.weight"] = self.dense(
                p + source + "_down.weight"
            )
            state[f"{hc}.input_mix_weight_up.weight"] = self.dense(
                p + source + "_up.weight"
            )
            state[f"{hc}.block_inject_weight.weight"] = self.bf16(
                p + source + "_inject.weight"
            )

        if layer_idx == 1:
            state["ple.key_proj.weight"] = self.dense(p + "ple_key.weight")
            state["ple.value_proj.weight"] = self.dense(p + "ple_value.weight")
            state["ple.norm_key.weight"] = self.zero_centered(p + "ple_norm_key.weight")
            state["ple.norm_query.weight"] = self.zero_centered(
                p + "ple_norm_query.weight"
            )
            state["ple.norm_conv.weight"] = self.zero_centered(
                p + "ple_norm_conv.weight"
            )
            state["ple.conv1d.weight"] = self.bf16(p + "ple_conv1d.weight").reshape(
                -1, 1, 4
            )
            state.update(self.ple_constants())
        return state

    def mixer_state(self) -> dict[str, torch.Tensor]:
        return {
            "hc_norm.weight": self.zero_centered("output_hc_norm.weight"),
            "input_mix_weight_down.weight": self.dense("output_hc_down.weight"),
            "input_mix_weight_up.weight": self.dense("output_hc_up.weight"),
        }

    def lm_head(self) -> torch.Tensor:
        return self.dense("output.weight")


class GGUFNGramEmbedding(nn.Module):
    """Thin Q8_0 row gatherer with the Transformers n-gram module interface."""

    def __init__(self, blocks: np.ndarray):
        super().__init__()
        self.register_buffer("weight", torch.empty(0, device="meta"), persistent=False)
        self._blocks = blocks
        self.row_dim = int(blocks.shape[1] * 32)
        self.total_rows = int(blocks.shape[0])

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.detach().reshape(-1).cpu().numpy().astype(np.int64)
        values = _q8_blocks_to_bf16(self._blocks[flat])
        return torch.from_numpy(values).to(torch.bfloat16).reshape(
            *ids.shape, self.row_dim
        )


def load_module_from_gguf(store: GGUFReferenceWeights, layer_idx: int,
                          module: nn.Module) -> None:
    state = store.layer_state(layer_idx)
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    allowed = {
        "ple.ple_embedding.ngram_embedding.weight",
        "ple.ple_embedding.ngram_heads_vocab_sizes",
        "ple.ple_embedding.ngram_heads_offsets",
    }
    bad_missing = [name for name in missing if name not in allowed]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"GGUF weight mismatch for layer {layer_idx}: "
            f"missing={bad_missing} unexpected={unexpected}"
        )


__all__ = [
    "GGUFNGramEmbedding", "GGUFReferenceWeights", "load_module_from_gguf",
]

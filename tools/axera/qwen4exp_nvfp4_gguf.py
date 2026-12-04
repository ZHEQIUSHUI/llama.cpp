#!/usr/bin/env python3
"""Convert a Qwen4Exp GGUF to routed-expert / dense NVFP4 and Q8_0 embeddings.

The original source is the BF16 converter output.  Passing the already
quantised ``q38fn-nvfp4-q8.gguf`` is also supported: existing NVFP4 experts and
Q8_0 embedding tables are copied byte-for-byte, so only the newly selected
dense matrices are quantised.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

import gguf
from gguf.constants import GGMLQuantizationType as QT, GGUFValueType
from sgl_kernel_axera.quantization import quantize_nvfp4


NV = QT.NVFP4
MX8 = QT.MXFP8
Q8 = QT.Q8_0
F32 = QT.F32
BF16 = QT.BF16

E2M1 = np.asarray(
    [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
    dtype=np.float32,
)


class LazyChunkedTensor:
    """A uint8 tensor produced chunk-by-chunk at write time.

    Keeps the Q8_0 embedding tables out of RAM during conversion; only the
    gguf writer's ``tofile`` materialises one chunk at a time.
    """

    def __init__(self, chunks, shape, dtype):
        self._chunks = chunks
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize

    def tofile(self, fp):
        written = 0
        for make in self._chunks:
            arr = np.ascontiguousarray(make(), dtype=self.dtype)
            arr.tofile(fp)
            written += arr.nbytes
        if written != self.nbytes:
            raise ValueError(f"lazy tensor wrote {written} bytes, expected {self.nbytes}")


class LazyFileTensor:
    """A tensor copied byte-for-byte from the source GGUF at write time.

    The writer keeps every tensor alive until the final serialisation pass.
    Returning a regular ndarray here therefore pins the source page cache and
    makes a large conversion look like it materialises the whole output in
    RAM.  This shim instead streams the already-aligned tensor bytes from the
    source file directly to the destination.
    """

    def __init__(self, path: str, offset: int, nbytes: int, shape, dtype):
        self._path = path
        self._offset = int(offset)
        self.nbytes = int(nbytes)
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)

    def tofile(self, fp) -> None:
        fd_in = os.open(self._path, os.O_RDONLY)
        try:
            fp.flush()
            try:
                fd_out = fp.fileno()
            except (AttributeError, OSError, ValueError):
                fd_out = None

            if fd_out is not None and hasattr(os, "sendfile"):
                done = 0
                while done < self.nbytes:
                    sent = os.sendfile(fd_out, fd_in, self._offset + done, self.nbytes - done)
                    if sent == 0:
                        raise EOFError(
                            f"short source tensor: {done} of {self.nbytes} bytes")
                    done += sent
                return

            done = 0
            chunk = 16 * 1024 * 1024
            while done < self.nbytes:
                want = min(chunk, self.nbytes - done)
                buf = os.pread(fd_in, want, self._offset + done)
                if not buf:
                    raise EOFError(
                        f"short source tensor: {done} of {self.nbytes} bytes")
                fp.write(buf)
                done += len(buf)
        finally:
            os.close(fd_in)


def bf16_bytes_to_f32(raw: np.ndarray) -> np.ndarray:
    u = np.asarray(raw).view("<u2")
    return (u.astype(np.uint32) << 16).view(np.float32)


def e4m3_to_f32(b: np.ndarray) -> np.ndarray:
    e = (b >> 3).astype(np.int32) & 15
    m = (b & 7).astype(np.float32)
    normal = (1.0 + m / 8.0) * np.exp2(e.astype(np.float32) - 7.0)
    sub = m * np.float32(2.0**-9)
    return np.where(e == 0, sub, normal).astype(np.float32)


def quant_slice(x: np.ndarray) -> tuple[np.ndarray, np.float32, float]:
    """[N,K] F32 -> GGML NVFP4 blocks, global scale and relative RMSE."""
    n, k = x.shape
    if n == 0 or k % 64:
        raise ValueError(f"NVFP4 slice must be [N, K % 64 == 0], got {x.shape}")
    q, sc, gs = quantize_nvfp4(torch.from_numpy(x))
    q = q.view(torch.uint8).numpy()
    sc = sc.view(torch.uint8).numpy()
    gs = np.float32(gs.item())

    codes = np.empty((n, k), dtype=np.uint8)
    codes[:, 0::2] = q & 0x0F
    codes[:, 1::2] = q >> 4
    groups = codes.reshape(n, k // 16, 16)
    groups[sc == 0] = 0
    qs = (groups[:, :, :8] | (groups[:, :, 8:] << 4)).reshape(n, k // 2)
    out = np.concatenate((sc.reshape(n, k // 64, 4), qs.reshape(n, k // 64, 32)), axis=2)
    out = out.reshape(n, k // 64 * 36)

    pred = (E2M1[groups] * (e4m3_to_f32(sc) * gs)[:, :, None]).reshape(n, k)
    rmse = float(
        np.sqrt(np.mean((pred.astype(np.float64) - x.astype(np.float64)) ** 2))
        / max(np.sqrt(np.mean(x.astype(np.float64) ** 2)), 1e-30)
    )
    return out, gs, rmse


def quant_slice_mxfp8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """[N,K] F32 -> OCP MXFP8 blocks (E4M3 + one E8M0 scale per 32 inputs).

    The scale rule matches ``axera_quantize_row_mxfp8_f32`` in
    ``ggml/src/ggml-axera/core/mx.h``: e = ceil(log2(amax / 448)).
    """
    n, k = x.shape
    if n == 0 or k % 32:
        raise ValueError(f"MXFP8 slice must be [N, K % 32 == 0], got {x.shape}")
    blocks = np.ascontiguousarray(x, dtype=np.float32).reshape(n, k // 32, 32)
    amax = np.abs(blocks).max(axis=-1)
    amax = np.maximum(amax, np.float32(2.0**-126))
    e = np.ceil(np.log2(amax / np.float32(448.0))).astype(np.int32)
    e = np.clip(e, -127, 127)
    eb = (e + 127).astype(np.uint8)
    scaled = blocks * np.exp2(-e.astype(np.float32))[:, :, None]
    codes = torch.from_numpy(scaled).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    out = np.concatenate((eb[:, :, None], codes), axis=2).reshape(n, k // 32 * 33)

    decoded = torch.from_numpy(codes).view(torch.float8_e4m3fn).to(torch.float32).numpy()
    pred = (decoded * np.exp2(e.astype(np.float32))[:, :, None]).reshape(n, k)
    rmse = float(
        np.sqrt(np.mean((pred.astype(np.float64) - x.astype(np.float64)) ** 2))
        / max(np.sqrt(np.mean(x.astype(np.float64) ** 2)), 1e-30)
    )
    return out, rmse


def is_expert(name: str) -> bool:
    return name.endswith((".ffn_gate_up_exps.weight", ".ffn_down_exps.weight",
                          ".ffn_gate_exps.weight", ".ffn_up_exps.weight"))


def is_embedding(name: str) -> bool:
    return name in ("token_embd.weight", "per_layer_token_embd.weight")


_DENSE_GROUPS = {
    # MiniCPM5-15B-A2.5B (minicpm5_moe)
    "attn": re.compile(
        r"blk\.\d+\.(?:attn_q|attn_k|attn_v|attn_output|attn_gate)\.weight$"
    ),
    "dense_mlp": re.compile(r"blk\.\d+\.ffn_(?:gate|up|down)\.weight$"),
    "route": re.compile(r"blk\.\d+\.ffn_gate_inp\.weight$"),
    # Qwen4 text tower
    "gdn": re.compile(r"blk\.\d+\.(?:attn_qkv|attn_gate|ssm_out)\.weight$"),
    "qsa": re.compile(
        r"blk\.\d+\.(?:attn_q|attn_k|attn_v|attn_output|"
        r"indexer\.q_proj|indexer\.k_proj)\.weight$"
    ),
    "hc": re.compile(
        r"(?:blk\.\d+\.(?:hc_attn|hc_ffn)_(?:down|up)|"
        r"output_hc_(?:down|up)|blk\.\d+\.nextn\.hc_head_(?:down|up))\.weight$"
    ),
    "ple": re.compile(r"blk\.\d+\.ple_(?:key|value)\.weight$"),
    "shared": re.compile(r"blk\.\d+\.ffn_(?:gate|up|down)_shexp\.weight$"),
    "lm_head": re.compile(r"output\.weight$"),
}
_DENSE_GROUP_NAMES = tuple(_DENSE_GROUPS)


def dense_group(name: str) -> str | None:
    for group, pattern in _DENSE_GROUPS.items():
        if pattern.fullmatch(name):
            return group
    return None


def scale_name(name: str) -> str:
    if not name.endswith(".weight"):
        raise ValueError(f"scale sidecar needs a .weight tensor, got {name}")
    return name[:-len(".weight")] + ".scale"


@dataclass
class Report:
    tensors: dict[str, dict] = field(default_factory=dict)

    def expert(self, name: str, rmse: list[float], scales: np.ndarray) -> None:
        self.tensors[name] = {
            "kind": "nvfp4_expert",
            "experts": len(rmse),
            "rel_rmse_mean": float(np.mean(rmse)),
            "rel_rmse_max": float(np.max(rmse)),
            "scale2_min": float(scales.min()),
            "scale2_max": float(scales.max()),
        }

    def embedding(self, name: str, rows: int, source: str) -> None:
        self.tensors[name] = {
            "kind": "q8_0",
            "rows": rows,
            "source": source,
        }

    def dense(self, name: str, group: str, rmse: float, scale: np.float32,
              source: str) -> None:
        self.tensors[name] = {
            "kind": "nvfp4_dense",
            "group": group,
            "rel_rmse": float(rmse),
            "scale2": float(scale),
            "source": source,
        }

    def dense_fp8(self, name: str, group: str, rmse: float, source: str) -> None:
        self.tensors[name] = {
            "kind": "mxfp8_dense",
            "group": group,
            "rel_rmse": float(rmse),
            "source": source,
        }

    def copied(self, name: str, kind: str) -> None:
        self.tensors[name] = {"kind": kind, "source": "copied"}


def q8_chunks(data: np.ndarray, rows: int, chunk_rows: int) -> list[Callable[[], np.ndarray]]:
    chunks: list[Callable[[], np.ndarray]] = []
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)

        def load(start=start, stop=stop) -> np.ndarray:
            x = bf16_bytes_to_f32(data[start:stop])
            return gguf.quants.quantize(x, Q8)

        chunks.append(load)
    return chunks


def add_embedding(w: gguf.GGUFWriter, t: gguf.ReaderTensor, chunk_rows: int) -> None:
    rows = int(t.data.shape[0])
    width = int(t.data.shape[1]) // 2
    chunks = q8_chunks(t.data, rows, chunk_rows)
    out = LazyChunkedTensor(
        chunks,
        shape=(rows, width // 32 * 34),
        dtype=np.uint8,
    )
    w.add_tensor(t.name, out, raw_dtype=Q8)


def add_expert(w: gguf.GGUFWriter, t: gguf.ReaderTensor, rep: Report) -> None:
    x = bf16_bytes_to_f32(t.data)
    if x.ndim != 3:
        raise ValueError(f"{t.name}: expected 3D expert tensor, got {x.shape}")
    out = np.empty((x.shape[0], x.shape[1], x.shape[2] // 64 * 36), dtype=np.uint8)
    scales = np.empty(x.shape[0], dtype=np.float32)
    rmses: list[float] = []
    for e in range(x.shape[0]):
        out[e], scales[e], rmse = quant_slice(np.ascontiguousarray(x[e]))
        rmses.append(rmse)
    w.add_tensor(t.name, out, raw_dtype=NV)
    w.add_tensor(scale_name(t.name), scales, raw_dtype=F32)
    rep.expert(t.name, rmses, scales)


def add_dense(w: gguf.GGUFWriter, t: gguf.ReaderTensor, group: str,
              rep: Report) -> None:
    x = bf16_bytes_to_f32(t.data)
    if x.ndim != 2:
        raise ValueError(f"{t.name}: expected 2D dense tensor, got {x.shape}")
    out, scale, rmse = quant_slice(np.ascontiguousarray(x))
    w.add_tensor(t.name, out, raw_dtype=NV)
    w.add_tensor(scale_name(t.name), np.asarray([scale], dtype=np.float32),
                 raw_dtype=F32)
    rep.dense(t.name, group, rmse, scale, t.tensor_type.name)


def add_dense_fp8(w: gguf.GGUFWriter, t: gguf.ReaderTensor, group: str,
                  rep: Report) -> None:
    if t.tensor_type == BF16:
        x = bf16_bytes_to_f32(t.data)
    elif t.tensor_type == F32:
        x = np.asarray(t.data, dtype=np.float32)
    else:
        raise ValueError(f"{t.name}: expected BF16/F32 dense source, got {t.tensor_type.name}")
    if x.ndim != 2:
        raise ValueError(f"{t.name}: expected 2D dense tensor, got {x.shape}")
    out, rmse = quant_slice_mxfp8(np.ascontiguousarray(x))
    w.add_tensor(t.name, out, raw_dtype=MX8)
    rep.dense_fp8(t.name, group, rmse, t.tensor_type.name)


def copy_tensor(w: gguf.GGUFWriter, t: gguf.ReaderTensor, src: str) -> None:
    out = LazyFileTensor(src, t.data_offset, t.n_bytes, t.data.shape, t.data.dtype)
    w.add_tensor(t.name, out, raw_dtype=t.tensor_type)


def parse_dense_groups(value: str) -> set[str]:
    value = value.strip()
    if value in ("", "none"):
        return set()
    if value == "all":
        return set(_DENSE_GROUP_NAMES)
    groups = {part.strip() for part in value.split(",") if part.strip()}
    unknown = groups - set(_DENSE_GROUP_NAMES)
    if unknown:
        raise ValueError(f"unknown dense groups: {sorted(unknown)}")
    return groups


def convert(src: str, dst: str, report_path: str | None, chunk_rows: int,
            dense_groups: set[str], dense_fp8_groups: set[str],
            copy_src: str | None = None) -> None:
    r = gguf.GGUFReader(src)
    copy_reader = (
        gguf.GGUFReader(copy_src) if copy_src and copy_src != src else None
    )
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(dst, arch, use_temp_file=False)
    w.data_alignment = int(r.alignment)

    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if key in ("general.file_type", "axera.nvfp4_scale2"):
            continue
        val = f.contents()
        if f.types[0] == GGUFValueType.ARRAY:
            w.add_key_value(key, val, GGUFValueType.ARRAY, sub_type=f.types[-1])
        else:
            w.add_key_value(key, val, f.types[0])
    w.add_uint32("general.file_type", int(gguf.LlamaFileType.MOSTLY_NVFP4))
    w.add_bool("axera.nvfp4_scale2", True)

    rep = Report()
    started = time.time()
    total = len(r.tensors)
    by_name = {t.name: t for t in r.tensors}
    copy_by_name = (
        {t.name: t for t in copy_reader.tensors} if copy_reader else None
    )

    def copy_pair(t: gguf.ReaderTensor) -> tuple[gguf.ReaderTensor, str]:
        if copy_by_name is None:
            return t, src
        alt = copy_by_name.get(t.name)
        if alt is None:
            raise ValueError(f"{t.name}: missing from copy source {copy_src}")
        if (
            alt.tensor_type != t.tensor_type
            or int(alt.n_bytes) != int(t.n_bytes)
            or tuple(alt.data.shape) != tuple(t.data.shape)
        ):
            raise ValueError(
                f"{t.name}: copy source layout mismatch "
                f"({alt.tensor_type.name} {alt.data.shape} {alt.n_bytes} vs "
                f"{t.tensor_type.name} {t.data.shape} {t.n_bytes})"
            )
        return alt, copy_src

    for i, t in enumerate(r.tensors):
        group = dense_group(t.name)
        if t.name.endswith(".scale"):
            # A sidecar is emitted together with its parent weight.
            kind = "scale-sidecar"
        elif is_expert(t.name):
            if t.tensor_type == BF16:
                add_expert(w, t, rep)
                kind = "nvfp4"
            elif t.tensor_type == NV:
                copy_t, copy_path = copy_pair(t)
                copy_tensor(w, copy_t, copy_path)
                sidecar = by_name.get(scale_name(t.name))
                if sidecar is None:
                    raise ValueError(f"{t.name}: missing NVFP4 scale sidecar")
                sidecar, sidecar_path = copy_pair(sidecar)
                copy_tensor(w, sidecar, sidecar_path)
                kind = "nvfp4-copy"
            else:
                raise ValueError(f"{t.name}: expected BF16/NVFP4 expert, got {t.tensor_type.name}")
        elif is_embedding(t.name):
            if t.tensor_type == BF16:
                add_embedding(w, t, chunk_rows)
                rep.embedding(t.name, int(t.data.shape[0]), "bf16")
                kind = "q8_0"
            elif t.tensor_type == Q8:
                copy_t, copy_path = copy_pair(t)
                copy_tensor(w, copy_t, copy_path)
                rep.copied(t.name, "q8_0")
                kind = "q8_0-copy"
            else:
                raise ValueError(f"{t.name}: expected BF16/Q8_0 embedding, got {t.tensor_type.name}")
        elif group is not None and group in dense_fp8_groups:
            if t.tensor_type not in (BF16, F32):
                raise ValueError(f"{t.name}: expected BF16/F32 dense source, got {t.tensor_type.name}")
            if len(t.data.shape) != 2 or int(t.data.shape[1]) % 32:
                raise ValueError(f"{t.name}: dense MXFP8 needs [N, K%32], got {t.data.shape}")
            add_dense_fp8(w, t, group, rep)
            kind = f"mxfp8-dense:{group}"
        elif group is not None and group in dense_groups:
            if t.tensor_type != BF16:
                raise ValueError(f"{t.name}: expected BF16 dense source, got {t.tensor_type.name}")
            if len(t.data.shape) != 2 or int(t.data.shape[1]) % 64:
                raise ValueError(f"{t.name}: dense NVFP4 needs [N, K%64], got {t.data.shape}")
            add_dense(w, t, group, rep)
            kind = f"nvfp4-dense:{group}"
        else:
            # A dense group that is deliberately left out of both quantised
            # sets is a BF16 keep: copy it from the primary source.  Everything
            # else (experts, norms, embeddings) is identical in the copy
            # source and can be streamed from there.
            if group is not None:
                copy_t, copy_path = t, src
            else:
                copy_t, copy_path = copy_pair(t)
            copy_tensor(w, copy_t, copy_path)
            if t.tensor_type == NV:
                sidecar = by_name.get(scale_name(t.name))
                if sidecar is None:
                    raise ValueError(f"{t.name}: missing NVFP4 scale sidecar")
                if group is not None:
                    sidecar, sidecar_path = sidecar, src
                else:
                    sidecar, sidecar_path = copy_pair(sidecar)
                copy_tensor(w, sidecar, sidecar_path)
            if group is not None:
                rep.copied(t.name, f"bf16:{group}")
            kind = t.tensor_type.name
        if i % 10 == 0 or i + 1 == total:
            print(f"{i + 1}/{total} {t.name} {kind} {time.time() - started:.1f}s", flush=True)

    print("writing GGUF header and tensors ...", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
    if report_path:
        with open(report_path, "w") as f:
            json.dump(
                {
                    "source": src,
                    "copy_source": copy_src,
                    "chunk_rows": chunk_rows,
                    "dense_groups": sorted(dense_groups),
                    "dense_fp8_groups": sorted(dense_fp8_groups),
                    "elapsed_s": time.time() - started,
                    "tensors": rep.tensors,
                },
                f,
                indent=1,
            )
    print(f"wrote {dst} in {time.time() - started:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--report")
    ap.add_argument("--chunk-rows", type=int, default=4_000_000)
    ap.add_argument(
        "--dense-groups", default="none",
        help="NVFP4 dense groups (gdn,qsa,hc,ple,shared,lm_head); 'all' or 'none'",
    )
    ap.add_argument(
        "--dense-fp8-groups", default="none",
        help="MXFP8 dense groups (gdn,qsa,hc,ple,shared,lm_head); 'all' or 'none'",
    )
    ap.add_argument(
        "--copy-source", default=None,
        help="optional second GGUF to stream unchanged tensors from; dense "
             "groups still read from src, kept-BF16 groups still read from src",
    )
    a = ap.parse_args()
    if a.chunk_rows <= 0:
        ap.error("--chunk-rows must be positive")
    try:
        dense_groups = parse_dense_groups(a.dense_groups)
        dense_fp8_groups = parse_dense_groups(a.dense_fp8_groups)
    except ValueError as exc:
        ap.error(str(exc))
    overlap = dense_groups & dense_fp8_groups
    if overlap:
        ap.error(f"dense group in both NVFP4 and FP8: {sorted(overlap)}")
    convert(a.src, a.dst, a.report, a.chunk_rows, dense_groups,
            dense_fp8_groups, a.copy_source)


if __name__ == "__main__":
    main()

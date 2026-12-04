#!/usr/bin/env python3
"""Compare GGML_AXERA_Q4E_DUMP files with a ref_qwen4exp.py reference.

The board dump contains, for the first layer-first group only:

  tokens.txt                         one token id per line
  res_out_layerLL_pagePP.bin         f32 [256,4,2560], after physical layer LL
  res_out_ple_pagePP.bin             f32 [256,4,2560], after PLE (between L0/L1)
  head_logits_pagePP.f32             f32 [N,248320], first N rows of the LM head

Generate the reference on the 4090 with the same token ids:

  python tools/ref_qwen4exp.py --model /data/junda/hf/Qwen3.8-Flash-Next \
      --gguf /path/to/q38fn-nvfp4-q8.gguf \
      --prompt-tokens <dump>/tokens.txt --out <ref>

Then:

  python llama/tools/compare-qwen4exp-layer-dump.py --dump <dump> --ref <ref>

The script prints cosine/max-abs for every dumped layer page, the first page
below --threshold, and the worst logits row.  It needs only numpy.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

PAGE = 256
BRANCHES = 4
HIDDEN = 2560
VOCAB = 248320


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den == 0.0:
        return float("nan")
    return float(np.dot(a, b) / den)


def load_f32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype="<f4")


def load_ref_layer(ref: Path, layer: int) -> np.ndarray | None:
    path = ref / f"layer_{layer:02d}.npy"
    if not path.exists():
        return None
    arr = np.load(path, mmap_mode="r")
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    return np.asarray(arr, dtype=np.float32)


def page_valid_rows(page: int, reference_rows: int, token_count: int | None) -> int:
    """Rows of a page that belong to the prompt, including a short final page."""
    first = page * PAGE
    valid = min(PAGE, max(0, reference_rows - first))
    if token_count is not None:
        valid = min(valid, max(0, token_count - first))
    return valid


def load_page(path: Path, branches: int, width: int, valid: int) -> np.ndarray:
    got = load_f32(path)
    if got.size == PAGE * branches * width:
        return got.reshape(PAGE, branches, width)
    if got.size == valid * branches * width:
        return got.reshape(valid, branches, width)
    raise SystemExit(
        f"{path}: {got.size} floats, expected {PAGE * branches * width} "
        f"(or {valid * branches * width} valid rows)"
    )


def compare_pages(dump: Path, ref: Path, threshold: float, token_count: int | None) -> tuple[int, float]:
    pattern = re.compile(r"res_out_layer(\d+)_page(\d+)\.bin$")
    items: list[tuple[int, int, Path]] = []
    for path in dump.glob("res_out_layer*_page*.bin"):
        m = pattern.match(path.name)
        if m:
            items.append((int(m.group(1)), int(m.group(2)), path))
    items.sort()

    first_bad: tuple | None = None
    worst = (float("inf"), None)
    for layer, page, path in items:
        want_all = load_ref_layer(ref, layer)
        if want_all is None:
            print(f"layer {layer:02d} page {page}  (no reference; skipped)")
            continue
        first = page * PAGE
        if first + PAGE > want_all.shape[0]:
            tail = page_valid_rows(page, want_all.shape[0], token_count)
            if tail <= 0:
                print(f"layer {layer:02d} page {page}  (reference has only {want_all.shape[0]} rows; skipped)")
                continue
        else:
            tail = page_valid_rows(page, want_all.shape[0], token_count)
        want = np.asarray(want_all[first:first + tail]).reshape(tail, BRANCHES, HIDDEN)
        got = load_page(path, BRANCHES, HIDDEN, tail)[:tail]
        if got.shape != want.shape:
            raise SystemExit(f"{path}: {got.shape} rows, expected {want.shape}")
        finite = np.isfinite(got).all() and np.isfinite(want).all()
        c = cosine(got, want) if finite else float("nan")
        max_abs = float(np.max(np.abs(got - want))) if finite else float("nan")
        tag = f"  tail_rows {tail}" if tail < PAGE else ""
        print(f"layer {layer:02d} page {page}  cos {c:.7f}  max_abs {max_abs:.6g}{tag}")
        if worst[1] is None or c < worst[0]:
            worst = (c, f"layer {layer:02d} page {page}")
        if first_bad is None and (not np.isfinite(c) or c < threshold):
            first_bad = (layer, page, c, max_abs)

    if not items:
        raise SystemExit(f"no res_out_layer*_page*.bin under {dump}")
    if first_bad:
        layer, page, c, max_abs = first_bad
        print(f"FIRST DEVIATION: layer {layer:02d} page {page}  cos {c:.7f}  max_abs {max_abs:.6g}")
    else:
        print(f"all dumped layer pages are at or above cos {threshold:.4f}")
    return len(items), worst[0]


def compare_ple(dump: Path, ref: Path, threshold: float, token_count: int | None) -> None:
    paths = sorted(dump.glob("res_out_ple_page*.bin"))
    if not paths:
        return
    base = load_ref_layer(ref, 0)
    delta_path = ref / "ple_out_L01.npy"
    if base is None or not delta_path.exists():
        print("PLE pages present, but layer_00.npy or ple_out_L01.npy is missing; skipped")
        return
    delta_all = np.load(delta_path, mmap_mode="r")
    if delta_all.ndim == 4 and delta_all.shape[0] == 1:
        delta_all = delta_all[0]
    for path in paths:
        page = int(re.search(r"page(\d+)", path.name).group(1))
        first = page * PAGE
        valid = page_valid_rows(page, min(base.shape[0], delta_all.shape[0]), token_count)
        if valid <= 0:
            print(f"PLE page {page}  (reference too short; skipped)")
            continue
        want = (np.asarray(base[first:first + PAGE], dtype=np.float32) +
                np.asarray(delta_all[first:first + PAGE], dtype=np.float32)).reshape(PAGE, BRANCHES, HIDDEN)
        want = want[:valid]
        got = load_page(path, BRANCHES, HIDDEN, valid)[:valid]
        c = cosine(got, want)
        max_abs = float(np.max(np.abs(got - want)))
        tag = f"  tail_rows {valid}" if valid < PAGE else ""
        print(f"PLE page {page}  cos {c:.7f}  max_abs {max_abs:.6g}{tag}"
              + ("  BELOW THRESHOLD" if not np.isfinite(c) or c < threshold else ""))


def compare_head(dump: Path, ref: Path, token_count: int | None) -> None:
    paths = sorted(dump.glob("head_logits_page*.f32"))
    logits_path = ref / "logits.npy"
    if not paths:
        return
    if not logits_path.exists():
        print("head logits present, but logits.npy is missing; skipped")
        return
    logits = np.load(logits_path, mmap_mode="r")
    if logits.ndim == 3 and logits.shape[0] == 1:
        logits = logits[0]
    worst = (float("inf"), None)
    for path in paths:
        page = int(re.search(r"page(\d+)", path.name).group(1))
        got = load_f32(path)
        if got.size % VOCAB:
            raise SystemExit(f"{path}: {got.size} floats is not a whole number of {VOCAB}-wide rows")
        n = got.size // VOCAB
        got = got.reshape(n, VOCAB)
        first = page * PAGE
        valid = page_valid_rows(page, logits.shape[0], token_count)
        n = min(n, valid)
        if n <= 0:
            print(f"head page {page}  (reference too short; skipped)")
            continue
        want = np.asarray(logits[first:first + n], dtype=np.float32)
        for row in range(n):
            c = cosine(got[row], want[row])
            max_abs = float(np.max(np.abs(got[row] - want[row])))
            argmax_got = int(np.argmax(got[row]))
            argmax_want = int(np.argmax(want[row]))
            print(f"head page {page} row {row:03d}  cos {c:.7f}  max_abs {max_abs:.6g}  "
                  f"argmax {argmax_got}/{argmax_want}")
            if c < worst[0]:
                worst = (c, f"page {page} row {row}")
    if worst[1] is not None:
        print(f"worst head row: {worst[1]} cos {worst[0]:.7f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.99,
                    help="report the first layer page below this cosine (default 0.99)")
    args = ap.parse_args()

    tokens = args.dump / "tokens.txt"
    token_count = None
    if tokens.exists():
        ids = [int(v) for v in tokens.read_text().split()]
        token_count = len(ids)
        print(f"tokens: {len(ids)} first={ids[:4]} last={ids[-4:]}")
    else:
        print(f"warning: {tokens} is missing; using the reference row count")

    n, worst = compare_pages(args.dump, args.ref, args.threshold, token_count)
    print(f"layer pages compared: {n}, worst cos {worst:.7f}")
    compare_ple(args.dump, args.ref, args.threshold, token_count)
    compare_head(args.dump, args.ref, token_count)


if __name__ == "__main__":
    main()

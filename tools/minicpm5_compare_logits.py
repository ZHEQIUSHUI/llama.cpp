#!/usr/bin/env python3
"""Compare two llama-perplexity ``--save-all-logits`` files.

The file stores the quantized log-probabilities used by the built-in KL
path, so this tool reports the same core metrics without a second forward
pass: PPL, KL(base||quant), KL(quant||base), delta-p RMS and top-1 agreement.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np


HEADER = b"_logits_"


def read_header(fp) -> tuple[int, int, int]:
    if fp.read(8) != HEADER:
        raise SystemExit("not a llama-perplexity logits file")
    n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", fp.read(12))
    return n_ctx, n_vocab, n_chunk


def load_file(path: Path, batch_rows: int):
    fp = open(path, "rb")
    n_ctx, n_vocab, n_chunk = read_header(fp)
    n_token = n_ctx - 1 - n_ctx // 2
    nv = 2 * ((n_vocab + 1) // 2) + 4
    tokens = np.fromfile(fp, dtype="<i4", count=n_chunk * n_ctx)
    if tokens.size != n_chunk * n_ctx:
        raise SystemExit(f"{path}: short token block")
    data = np.fromfile(fp, dtype="<u2", count=n_chunk * n_token * nv)
    if data.size != n_chunk * n_token * nv:
        raise SystemExit(f"{path}: short logits block")
    fp.close()
    return {
        "path": path,
        "n_ctx": n_ctx,
        "n_vocab": n_vocab,
        "n_chunk": n_chunk,
        "n_token": n_token,
        "nv": nv,
        "tokens": tokens.reshape(n_chunk, n_ctx),
        "data": data.reshape(n_chunk, n_token, nv),
    }


def row_logprobs(rows: np.ndarray):
    head = rows[:, :4].view("<f4")
    scale = head[:, 0:1]
    minimum = head[:, 1:2]
    codes = rows[:, 4:]
    return scale, minimum, codes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("base", type=Path)
    ap.add_argument("quant", type=Path)
    ap.add_argument("--batch-rows", type=int, default=8)
    ap.add_argument("--json-out", type=Path)
    a = ap.parse_args()

    base = load_file(a.base, a.batch_rows)
    quant = load_file(a.quant, a.batch_rows)
    for key in ("n_ctx", "n_vocab", "n_chunk", "n_token", "nv"):
        if base[key] != quant[key]:
            raise SystemExit(f"header mismatch {key}: {base[key]} vs {quant[key]}")
    if not np.array_equal(base["tokens"], quant["tokens"]):
        raise SystemExit("token streams differ")

    n_chunk = base["n_chunk"]
    n_token = base["n_token"]
    same_top = 0
    count = 0
    sum_kl_bq = 0.0
    sum_kl_qb = 0.0
    sum_pdiff2 = 0.0
    sum_nll = 0.0
    sum_nll2 = 0.0
    max_pdiff = 0.0
    max_abs_logp = 0.0

    tokens = base["tokens"]
    for chunk in range(n_chunk):
        targets = tokens[chunk, base["n_ctx"] // 2 + 1:]
        if targets.size != n_token:
            raise SystemExit(f"chunk {chunk}: {targets.size} targets != {n_token}")
        for start in range(0, n_token, a.batch_rows):
            stop = min(start + a.batch_rows, n_token)
            rows_b = base["data"][chunk, start:stop]
            rows_q = quant["data"][chunk, start:stop]
            sb, mb, cb = row_logprobs(rows_b)
            sq, mq, cq = row_logprobs(rows_q)
            lb = sb * cb.astype(np.float32) + mb
            lq = sq * cq.astype(np.float32) + mq
            pb = np.exp(lb)
            pq = np.exp(lq)
            sum_kl_bq += float(np.sum(pb * (lb - lq), dtype=np.float64))
            sum_kl_qb += float(np.sum(pq * (lq - lb), dtype=np.float64))
            top_b = np.argmax(cb, axis=1)
            top_q = np.argmax(cq, axis=1)
            same_top += int(np.sum(top_b == top_q))
            tgt = targets[start:stop]
            row = np.arange(stop - start)
            nll = -(sq[:, 0] * cq[row, tgt].astype(np.float32) + mq[:, 0])
            sum_nll += float(nll.sum(dtype=np.float64))
            sum_nll2 += float((nll.astype(np.float64) ** 2).sum())
            p_diff = pq[row, tgt] - pb[row, tgt]
            sum_pdiff2 += float(np.sum(p_diff.astype(np.float64) ** 2))
            max_pdiff = max(max_pdiff, float(np.abs(p_diff).max()))
            max_abs_logp = max(max_abs_logp,
                               float(np.abs(lb - lq).max()))
            count += stop - start

    mean_nll = sum_nll / count
    var_nll = max(0.0, sum_nll2 / count - mean_nll * mean_nll)
    result = {
        "base": str(a.base),
        "quant": str(a.quant),
        "n_ctx": base["n_ctx"],
        "n_vocab": base["n_vocab"],
        "n_chunk": n_chunk,
        "predictions": count,
        "ppl_quant_from_logits": float(np.exp(mean_nll)),
        "ppl_uncertainty_ln": float(np.sqrt(var_nll / max(1, count - 1))),
        "kl_base_to_quant": sum_kl_bq / count,
        "kl_quant_to_base": sum_kl_qb / count,
        "delta_p_rms": float(np.sqrt(sum_pdiff2 / count)),
        "max_delta_p": max_pdiff,
        "max_abs_logp_delta": max_abs_logp,
        "top1_agreement": same_top / count,
        "top1_matches": same_top,
    }
    text = json.dumps(result, indent=1) + "\n"
    print(text, end="")
    if a.json_out:
        a.json_out.write_text(text)


if __name__ == "__main__":
    main()

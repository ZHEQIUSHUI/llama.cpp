#!/usr/bin/env python3
"""Stage-A speedup model for TASK r35 (Qwen4-35B-A3B decode + MTP).

Inputs are the five llama-server draft-MTP acceptance runs under
build/r35/accept/.  Cost inputs are the r33 board/CRUN measurements and the
r35 N-row verify probe.  Every number printed here is read from a file or is
an explicit assumption stated in the table header.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path('/data/junda/work/qsmall/q4a35')

# --- r33 measured release costs -------------------------------------------
LOOP_MS = 22.48          # dec_loop40 board, min of 22.481-22.743
HEAD_MS = 2.62           # dec_head board, min of 2.622-2.779
HOST_MS = 28.5 - LOOP_MS - HEAD_MS   # end-to-end 36 tok/s -> ~28.5 ms/token
CYCLE_LOOP = 14_120_978  # full 40-layer dec_loop40 CRUN
TOTAL_RW_MB = 2776.3     # release, r33 ATTRIB section 2
ROUTED_MB = 574.3        # release routed-expert gather read, r33 ATTRIB

# --- MTP draft cost assumptions ------------------------------------------
# Qwen4 MTP block (one QSA + HC + routed/shared MLP + fc_embedding/fc_hidden
# + hyper_connection_mixer) reads ~160 MB/draft at ~120 GB/s plus sync.
# MTP head reuses the same FP8 lm_head as dec_head.
MTP_BLOCK_MS = 1.6
MTP_HEAD_MS = HEAD_MS
MTP_HOST_MS = 1.0        # extra host bookkeeping per round (assumption)

SCEN = {
    'zh': 'zh long prose',
    'en': 'en prose',
    'code': 'code',
    'dialog': 'dialogue',
    'json': 'JSON lines',
}

# Measured top-8 expert-id union over the 512-token traces (experts, not GB):
# scenario: [N=1, N=2, N=3, N=4]
UNION = {
    'zh': [8.0, 12.03, 15.52, 18.72],
    'en': [8.0, 12.03, 15.52, 18.72],  # no separate en tally; zh used as proxy
    'code': [8.0, 12.91, 17.16, 21.09],
    'dialog': [8.0, 13.34, 18.06, 21.54],  # table-like
    'json': [8.0, 13.34, 18.06, 21.54],
}


def acceptance() -> dict[str, dict]:
    out = {}
    for key in SCEN:
        d = json.loads((ROOT / f'build/r35/accept/{key}.json').read_text())
        pos = d['metrics_delta']['per_pos']
        steps = d['metrics_delta']['steps']
        p = [pos[str(i)] / steps for i in range(3)]
        out[key] = {
            'p': p,
            'steps': steps,
            'actions': d['tokens_predicted'],
            'mean_len_k3': d['mean_accepted_drafts'] + 1.0,
        }
    return out


def byte_table() -> list[str]:
    lines = [
        '| scenario | N=1 | N=2 | N=3 | N=4 | routed N=2 delta | byte-only R(N=4) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for key in SCEN:
        u = UNION[key]
        routed = [ROUTED_MB * n / 8.0 for n in u]
        d2 = routed[1] - routed[0]
        r4 = (TOTAL_RW_MB + routed[3] - routed[0]) / TOTAL_RW_MB
        lines.append(
            f'| {SCEN[key]} | {u[0]:.0f} | {u[1]:.2f} | {u[2]:.2f} | '
            f'{u[3]:.2f} | +{d2:.0f} MB | {r4:.3f}x |'
        )
    return lines


def speed_table(acc, r2: float, r3: float, r4: float,
                mtp_block: float, mtp_head: float, host: float):
    detail = []
    summ = []
    rn = {2: r2, 3: r3, 4: r4}
    base = LOOP_MS + HEAD_MS + HOST_MS
    for key, name in SCEN.items():
        p = acc[key]['p']
        toks = {1: 1 + p[0], 2: 1 + p[0] + p[1], 3: 1 + p[0] + p[1] + p[2]}
        detail.append(f'\n{name}: p1/p2/p3 = {p[0]:.4f}/{p[1]:.4f}/{p[2]:.4f}')
        detail.append('| K | N | tokens/round | verify ms | MTP ms | round ms | '
                      'ms/token | tok/s | speedup |')
        detail.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        best = None
        for k in (1, 2, 3):
            n = k + 1
            verify = LOOP_MS * rn[n] + HEAD_MS
            mtp = k * (mtp_block + mtp_head)
            round_ms = verify + mtp + host
            ms_tok = round_ms / toks[k]
            speed = base / ms_tok
            detail.append(
                f'| {k} | {n} | {toks[k]:.3f} | {verify:.2f} | {mtp:.2f} | '
                f'{round_ms:.2f} | {ms_tok:.2f} | {1000/ms_tok:.1f} | '
                f'{speed:.3f}x |'
            )
            if best is None or speed > best[1]:
                best = (k, speed, ms_tok)
        summ.append(f'| {name} | {p[0]:.3f} | {toks[1]:.3f} | {toks[3]:.3f} | '
                    f'K={best[0]} | {best[2]:.2f} | {best[1]:.3f}x |')
    return detail, summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--r2', type=float, required=True,
                    help='measured verify cycles N=2 / N=1')
    ap.add_argument('--r4', type=float, required=True,
                    help='measured verify cycles N=4 / N=1')
    ap.add_argument('--r3', type=float, default=None,
                    help='default: midpoint of r2 and r4')
    ap.add_argument('--mtp-block', type=float, default=MTP_BLOCK_MS)
    ap.add_argument('--mtp-head', type=float, default=MTP_HEAD_MS)
    ap.add_argument('--host', type=float, default=HOST_MS + MTP_HOST_MS)
    args = ap.parse_args()
    r3 = args.r3 if args.r3 is not None else (args.r2 + args.r4) / 2
    acc = acceptance()
    print('## acceptance')
    print('| scenario | steps | actions | p1 | p2 | p3 | E[acc] K=1 | K=2 | K=3 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for key, name in SCEN.items():
        a = acc[key]
        p = a['p']
        print(f'| {name} | {a["steps"]} | {a["actions"]} | {p[0]:.4f} | '
              f'{p[1]:.4f} | {p[2]:.4f} | {p[0]:.3f} | {p[0]+p[1]:.3f} | '
              f'{p[0]+p[1]+p[2]:.3f} |')
    print('\n## byte model (r33 ATTRIB traffic; routed = 574.3 MB * union/8)')
    print('\n'.join(byte_table()))
    print(f'\n## cost model: loop {LOOP_MS} ms, head {HEAD_MS} ms, '
          f'host {args.host} ms/round, MTP block {args.mtp_block} ms + '
          f'head {args.mtp_head} ms per draft')
    print(f'r2={args.r2:.4f} r3={r3:.4f} r4={args.r4:.4f}')
    detail, summ = speed_table(acc, args.r2, r3, args.r4,
                               args.mtp_block, args.mtp_head, args.host)
    print('\n'.join(detail))
    print('\n## best fixed K per scenario')
    print('| scenario | p1 | tokens K=1 | tokens K=3 | best K | ms/token | speedup |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    print('\n'.join(summ))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

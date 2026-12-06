#!/usr/bin/env python3
"""Compile/run the r35 four-row real-MoE verify probe against the real bank."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/data/junda/work/qsmall/q4a35')
NPU = ROOT / 'npu-r35'
REPRO = Path('/data2/qsmall/q4a35/kernel_repro')
TOOLS = REPRO / 'tools'

os.environ['ENABLE_CROSS_BLOCK_IDMA_PREFETCH'] = '0'
os.environ.setdefault('Q4_CONFIG', '35b_a3b')
os.environ['Q38_QSA_GATE_DDR'] = '1'
os.environ['R12_REAL_MOE'] = '1'
os.environ.setdefault('Q38_DEC_HC', 'colshard')
os.environ.pop('R12_TEMPLATE_LAYERS', None)
os.environ.pop('R12_SHARE_QSA_STATE', None)
os.environ['Q38_DENSE_NVFP4_GROUPS'] = 'gdn'
os.environ['Q38_DENSE_FP8_GROUPS'] = 'qsa,hc,ple,shared,lm_head'
os.environ['RUN_MODE'] = 'CRUN'

sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(NPU / 'sgl-kernel-axera/python'))
sys.path.insert(0, str(NPU / 'ax-kernels'))
sys.path.insert(0, str(REPRO / 'src/q38fn/v10p'))
sys.path.insert(0, str(REPRO / 'src/q38fn/v8g'))
sys.path.insert(0, str(ROOT / 'build/r35'))

NP_DT = {3: '<f4', 6: '<i4', 8: 'u1', 9: '<u2', 11: 'u1', 15: 'u1'}
BANK_NP = {
    'f32': ('<f4', 4), 'bf16': ('<u2', 2), 'fp8': ('u1', 1),
    'e8m0': ('u1', 1), 'fp4': ('u1', 1),
}
BANK_TORCH = {
    'f32': 'float32', 'bf16': 'bfloat16', 'fp8': 'float8_e4m3fn',
    'e8m0': 'float8_e8m0fnu', 'fp4': 'float4_e2m1fn_x2',
}

FILE = {
    'x': 'in/res_in.bin', 'ple_embd': 'in/ple_embd.bin',
    'positions': 'in/positions.bin', 'prefix': 'in/prefix.bin',
    'kv_length': 'in/kv_length.bin', 'query_count': 'in/query_count.bin',
    'cache_location': 'in/cache_location.bin', 'pages': 'in/pages.bin',
    'q_cos': 'in/q_cos.bin', 'q_sin': 'in/q_sin.bin',
    'index_cos': 'in/index_cos.bin', 'index_sin': 'in/index_sin.bin',
    'cos_block_base': 'in/cos_block_base.bin',
    'state_active': 'in/state_active.bin',
}


def load_case(path: Path, dtype, shape, torch):
    mm = np.memmap(str(path), dtype=np.uint8, mode='r', shape=(path.stat().st_size,))
    import nocopy_crun
    nocopy_crun.register_mmap(mm)
    arr = mm.view(dtype).reshape(shape)
    t = torch.from_numpy(arr)
    if dtype == '<u2':
        return t.view(torch.bfloat16)
    if dtype == '<f4':
        return t.view(torch.float32)
    if dtype == '<i4':
        return t.view(torch.int32)
    return t


def load_bank(bank_dir: Path, bank_index: dict, name: str, torch):
    desc = bank_index['banks'][name]
    path = bank_dir / desc.get('file', bank_index['file'])
    mm = np.memmap(str(path), dtype=np.uint8, mode='r',
                   offset=int(desc['off']), shape=(int(desc['bytes']),))
    import nocopy_crun
    nocopy_crun.register_mmap(mm)
    arr = mm.view(BANK_NP[desc['dtype']][0]).reshape(tuple(desc['shape']))
    t = torch.from_numpy(arr)
    return t.view(getattr(torch, BANK_TORCH[desc['dtype']]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', default=str(ROOT / 'build/r35/case_verify4'))
    ap.add_argument('--bank-dir', default='/data2/qsmall/q4a35/hf_stage/kernels')
    ap.add_argument('--bank-index', default=str(REPRO / 'weights/bank_index.json'))
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--rows', type=int, choices=(2, 4), default=4)
    ap.add_argument('--compile-only', action='store_true')
    ap.add_argument('--axmodel', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rss-limit-gib', type=float, default=30.0)
    args = ap.parse_args()
    os.environ['R12_TEST_BLOCKS'] = str(args.blocks)
    if args.rss_limit_gib > 0:
        lim = int(args.rss_limit_gib * 1024**3)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))

    case_dir = Path(args.case)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    case = json.loads((case_dir / 'case.json').read_text())
    io = json.loads((REPRO / 'kernels/dec_loop40/io.json').read_text())
    bank_index = json.loads(Path(args.bank_index).read_text())
    rows = args.rows
    custom = {
        'x': ((rows, 4, 2048), '<f4'),
        'ple_embd': ((1, rows, 2048), '<u2'),
        'positions': ((rows,), '<i4'),
        'prefix': ((1,), '<i4'),
        'kv_length': ((1,), '<i4'),
        'query_count': ((1,), '<i4'),
        'cache_location': ((2,), '<i4'),
        'pages': ((32,), '<i4'),
        'q_cos': ((rows, 32), '<u2'),
        'q_sin': ((rows, 32), '<u2'),
        'index_cos': ((4, 32), '<u2'),
        'index_sin': ((4, 32), '<u2'),
        'cos_block_base': ((1,), '<i4'),
        'state_active': ((1,), '<f4'),
    }

    import torch
    import nocopy_crun
    import axnn.dsl as ax
    from verify4_real_probe import verify4_real_kernel

    kernel = verify4_real_kernel[4, 4]

    sig = inspect.signature(kernel.func).parameters
    pos = [n for n, p in sig.items() if p.kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    kw = [n for n, p in sig.items() if p.kind == inspect.Parameter.KEYWORD_ONLY]
    specs = {d['name']: d for d in io['inputs']}
    inputs = {}
    for name in pos + kw:
        if name == 'res_out':
            inputs[name] = torch.empty(rows, 4, 2048, dtype=torch.float32)
            continue
        if name in custom:
            shape, dtype = custom[name]
            inputs[name] = load_case(case_dir / FILE[name], dtype, shape, torch)
            continue
        spec = specs[name]
        if name in case.get('inputs', {}):
            inputs[name] = load_case(
                case_dir / case['inputs'][name], NP_DT[int(spec['dtype_code'])],
                tuple(spec['shape']), torch)
        elif name in bank_index['banks']:
            inputs[name] = load_bank(Path(args.bank_dir), bank_index, name, torch)
        else:
            raise SystemExit(f'no input source for {name}')

    nocopy_crun.install()
    ax.init(chip_num=1)
    torch.set_grad_enabled(False)
    call_args = [inputs[n] for n in pos]
    call_kwargs = {n: inputs[n] for n in kw}
    if args.axmodel:
        dst = Path(args.axmodel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        compiled = Path(str(kernel.compile(*call_args, **call_kwargs)))
        os.replace(compiled, dst)
        print(f'axmodel {dst} {dst.stat().st_size:,} B', flush=True)
    if args.compile_only:
        if not args.axmodel:
            raise SystemExit('--compile-only requires --axmodel')
        return 0
    started = time.monotonic()
    kernel(*call_args, **call_kwargs)
    wall = time.monotonic() - started
    res = inputs['res_out'].detach().float().cpu().numpy()
    np.ascontiguousarray(res).tofile(out / 'res_out.bin')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    payload = {
        'wall_s': round(wall, 1),
        'cycles': int(kernel.simulator_cycles),
        'peak_rss_kib': int(peak),
        'blocks': args.blocks,
        'rows': rows,
        'rss_limit_gib': args.rss_limit_gib,
        'out': str(out / 'res_out.bin'),
        'axmodel': str(args.axmodel) if args.axmodel else None,
    }
    print(json.dumps(payload, indent=1), flush=True)
    (out / 'run.json').write_text(json.dumps(payload, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

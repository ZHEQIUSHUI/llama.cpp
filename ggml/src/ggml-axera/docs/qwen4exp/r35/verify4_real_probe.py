"""Four-row real-MoE verify probe for the r35 Stage-A cost point.

Rows 2 and 3 are duplicates of row 1, so the routed-expert union is that of
two distinct rows.  All arithmetic still runs on four rows, making the result
an upper bound for a true N=2 verify graph.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/data/junda/work/qsmall/q4a35')
NPU = ROOT / 'npu-r35'
for p in (
    NPU / 'sgl-kernel-axera/python',
    NPU / 'ax-kernels',
    Path('/data2/qsmall/q4a35/kernel_repro/src/q38fn/v10p'),
    Path('/data2/qsmall/q4a35/kernel_repro/src/q38fn/v8g'),
):
    sys.path.insert(0, str(p))

import axnn.dsl as ax  # noqa: E402
from axnn.dsl import parallel as axd  # noqa: E402

from sgl_kernel_axera.config import RUN_MODE  # noqa: E402
from sgl_kernel_axera.models.kernel import create_kernel  # noqa: E402
from sgl_kernel_axera.models.qwen38_fn.layered_decode import (  # noqa: E402
    _hc_read_colshard,
    _qsa_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.layered_decode_r12 import (  # noqa: E402
    _LOOP_WEIGHTS,
    _ocm_residual,
    _publish,
)
from sgl_kernel_axera.models.qwen38_fn.layered_gdn import (  # noqa: E402
    _gdn_weights_at,
    _hc_weights_at,
)
from sgl_kernel_axera.models.qwen38_fn.model import (  # noqa: E402
    BRANCHES,
    HIDDEN,
    _affine,
    _gdn_layer,
    _hc_write_tiled,
    _moe_layer,
    _ple,
    _view,
)
from sgl_kernel_axera.models.qwen38_fn.qwen4_config import ACTIVE  # noqa: E402


def _verify4_block_real(block, current, rows, ctx, weights, banks, tag, ple_embd):
    core, cores = ax.program_id(0), ax.num_programs(0)
    for phase in range(4):
        layer = _affine(block, 4, phase)
        gdn_index = _affine(block, 3, phase)
        qsa_index = block
        if ple_embd is not None and layer == ACTIVE.ple_layer_id:
            current = _ple(current, ple_embd, weights, rows, core, cores)
        suffix = f'{tag}_p{phase}'
        hc_attn, hc_ffn, moe_w = _hc_weights_at(weights, banks, layer)
        mixed = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f'q4a35_r35_v4_mixed_{suffix}',
        )
        injection = ax.dsl.create_tensor(
            (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f'q4a35_r35_v4_inj_{suffix}',
        )
        branch = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f'q4a35_r35_v4_branch_{suffix}',
        )
        scratch = ax.dsl.create_tensor(
            (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f'q4a35_r35_v4_scratch_{suffix}',
        )
        _hc_read_colshard(
            current, hc_attn, banks, rows, f'r35_v4_{suffix}_attn',
            mixed, injection, scratch,
        )
        if phase == 3:
            from sgl_kernel_axera.models.qwen38_fn.layered_decode import (
                _qsa_layer_decode,
            )
            qsa_w = _qsa_weights_at(weights, banks, qsa_index)
            for name in ('qsa_cache', 'qsa_raw', 'qsa_pooled'):
                qsa_w[name.removeprefix('qsa_')] = _view(
                    banks, weights[name], qsa_index,
                )
            _qsa_layer_decode(mixed, branch, qsa_w, banks, rows, ctx)
        else:
            gdn_w = _gdn_weights_at(weights, banks, gdn_index)
            _gdn_layer(
                mixed, branch, gdn_w, banks, rows, None,
                prior_state_scale=ctx['state_active'], fresh_prefill=False,
                chunk_size=1, name_suffix=f'_r35_v4_{suffix}',
            )
        res_mid = _ocm_residual(f'r35_v4_{suffix}_mid', rows)
        _hc_write_tiled(
            current, branch, injection, hc_attn, banks, rows,
            f'r35_v4_{suffix}_attn', out=res_mid,
        )
        _publish(res_mid)
        current = res_mid

        mixed2 = ax.dsl.create_tensor(
            (rows, HIDDEN), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f'q4a35_r35_v4_mixed_ffn_{suffix}',
        )
        injection2 = ax.dsl.create_tensor(
            (rows, BRANCHES), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f'q4a35_r35_v4_inj_ffn_{suffix}',
        )
        scratch2 = ax.dsl.create_tensor(
            (rows, ACTIVE.hc_lowrank), ax.bf16, ax.MemoryType.SHARED_OCM,
            name=f'q4a35_r35_v4_scratch_ffn_{suffix}',
        )
        _hc_read_colshard(
            current, hc_ffn, banks, rows, f'r35_v4_{suffix}_ffn',
            mixed2, injection2, scratch2,
        )
        if rows % 4 == 0:
            moe_out = ax.dsl.create_tensor(
                (rows, HIDDEN), ax.bf16, ax.MemoryType.DDR,
                name=f'q4a35_r35_v4_moe_{suffix}',
            )
            _moe_layer(mixed2, moe_out, moe_w, banks, rows)
        else:
            # ``verify_moe`` needs a row count divisible by the four cores.
            # Pad N=2 to four rows with duplicates of the last row.  The
            # routed-expert union stays exactly N-row, while the shared and
            # per-row MLP arithmetic is a conservative 4-row upper bound.
            pad = [min(i, rows - 1) for i in range(4)]
            moe_in4 = ax.dsl.index_select(
                mixed2, ax.dsl.from_numpy(np.array(pad, dtype=np.int32)), dim=0,
            )
            moe_out4 = ax.dsl.create_tensor(
                (4, HIDDEN), ax.bf16, ax.MemoryType.DDR,
                name=f'q4a35_r35_v4_moe4_{suffix}',
            )
            _moe_layer(moe_in4, moe_out4, moe_w, banks, 4)
            moe_out = ax.dsl.create_tensor(
                (rows, HIDDEN), ax.bf16, ax.MemoryType.DDR,
                name=f'q4a35_r35_v4_moe_{suffix}',
            )
            ax.dsl.index_select(
                moe_out4, ax.dsl.from_numpy(np.arange(rows, dtype=np.int32)),
                dim=0, r=moe_out,
            )
        dst = _ocm_residual(f'r35_v4_{suffix}_out', rows)
        _hc_write_tiled(
            current, moe_out, injection2, hc_ffn, banks, rows,
            f'r35_v4_{suffix}_ffn', out=dst,
        )
        _publish(dst)
        current = dst
        axd.sync_all()
    return current


def verify4_real_value(
    x, ple_embd, positions, prefix, kv_length, query_count, cache_location,
    pages, q_cos, q_sin, index_cos, index_sin, cos_block_base, state_active,
    res_out, **weights,
):
    rows = int(x.shape[0])
    assert rows in (2, 4), x.shape
    token = ax.dsl.create_tensor(
        (rows, BRANCHES, HIDDEN), ax.fp32, ax.MemoryType.SHARED_OCM,
        name='q4a35_r35_v4_token',
    )
    source = x.reshape(rows, BRANCHES, HIDDEN)
    if source.memory_type == ax.MemoryType.DDR:
        ax.dsl.load(source, r=token)
    else:
        ax.dsl.move(source, r=token)
    _publish(token)
    state_scale = ax.dsl.create_tensor(
        (1,), ax.fp32, ax.MemoryType.SHARED_OCM,
        name='q4a35_r35_v4_state_scale',
    )
    ax.dsl.load(state_active, r=state_scale)
    ctx = {
        'positions': positions, 'prefix': prefix, 'kv_length': kv_length,
        'query_count': query_count, 'cache_location': cache_location,
        'pages': pages, 'q_cos': q_cos, 'q_sin': q_sin,
        'index_cos': index_cos, 'index_sin': index_sin,
        'cos_block_base': cos_block_base, 'valid_tokens': None,
        'state_active': state_scale,
    }
    banks = {}
    token = _verify4_block_real(0, token, rows, ctx, weights, banks, 'v4_pre', ple_embd)
    blocks = int(os.environ.get('R12_TEST_BLOCKS', '10'))
    one = ax.dsl.full((1,), ax.int32, 1)
    stop = ax.dsl.full((1,), ax.int32, blocks)

    def body(block, hidden):
        return (
            _verify4_block_real(block, hidden, rows, ctx, weights, banks, 'v4_loop', None),
        )

    (token,) = ax.dsl.range(
        ax.dsl.full((1,), ax.int32, 1), one, stop, one, body, token,
        unroll_factor=1,
    )
    ax.dsl.store(token, r=res_out)
    return res_out


verify4_real_kernel = create_kernel(
    verify4_real_value, _LOOP_WEIGHTS, run_mode=RUN_MODE,
)

__all__ = ['verify4_real_kernel', 'verify4_real_value']

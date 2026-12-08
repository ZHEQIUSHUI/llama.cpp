#!/usr/bin/env python3
"""x86 dry run for the MiniCPM5 layer-first manifest.

It checks the manifest against the config-driven ABI, walks every prefill page
count 1..17 with tails {0,1,47,255}, verifies the MoE tier/allowed-rows plan,
and validates every weight bank slice against the merged 128-byte-aligned
index.  Kernel arithmetic is outside this tool; CRUN owns it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minicpm5_geometry as geo  # noqa: E402


class Checker:
    def __init__(self):
        self.checks = 0
        self.problems = 0

    def ok(self, cond: bool, where: str, what: str) -> bool:
        self.checks += 1
        if not cond:
            self.problems += 1
            print(f"FAIL {where}: {what}")
        return cond


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--bank-index", type=Path, required=True)
    ap.add_argument("--max-pages", type=int, default=17)
    return ap.parse_args()


def dtype_name(code: int) -> str:
    return {3: "f32", 6: "i32", 8: "e8m0", 9: "bf16", 11: "fp8", 15: "fp4"}[int(code)]


def shape_bytes(code: int, shape: list[int]) -> int:
    name = dtype_name(code)
    if name == "fp4":
        # Manifest expert IO uses the kernel's logical width; the bank stores
        # two E2M1 values per byte.
        return geo.math.prod(int(v) for v in shape) // 2
    return geo.tensor_bytes(name, shape)


def bank_name(io_name: str) -> str:
    """The dense kernel ABI calls its weights w_*; the bank keeps dense_*."""
    if io_name in ("w_gate", "w_gate_scale", "w_gate_scale2",
                   "w_up", "w_up_scale", "w_up_scale2",
                   "w_down", "w_down_scale", "w_down_scale2"):
        return "dense_" + io_name[2:]
    return io_name


def is_weight(desc: dict) -> bool:
    if int(desc["dtype"]) not in (8, 9, 11, 15):
        return False
    dynamic = {"res_in", "res_out", "moe_scratch", "positions", "position_ids",
               "layer_index", "valid_tokens", "cos", "sin", "logits",
               "kv_page_out", "k_cache_out", "v_cache_out", "indptr",
               "indices", "last_page_len", "kv_write_page_offset"}
    return desc["name"] not in dynamic


def expected_calls(model: dict) -> tuple[list[dict], list[dict]]:
    pre, dec = [], []
    for layer, typ in enumerate(model["layer_types"]):
        pre.append({"kernel": "pre_attn", "layer": layer, "index": layer})
        pre.append({"kernel": "pre_dense" if typ == "dense" else "pre_moe", "layer": layer})
        dec.append({"kernel": "dec_attn", "layer": layer, "index": layer})
        dec.append({"kernel": "dec_dense" if typ == "dense" else "dec_moe", "layer": layer})
    pre.append({"kernel": "pre_head"})
    dec.append({"kernel": "dec_head"})
    return pre, dec


def tier_pages(tier: dict, page_rows: int) -> int:
    return int(tier["pages"])


def allows(tier: dict, rows: int) -> bool:
    allowed = tier.get("allowed_rows")
    return allowed is None or rows in allowed


def plan_groups(tiers: list[dict], page_rows: int, total_pages: int,
                total_rows: int) -> list[tuple[int, dict]]:
    inf = float("inf")
    best = [inf] * (total_pages + 1)
    calls = [10**9] * (total_pages + 1)
    choice: list[tuple[int, int] | None] = [None] * (total_pages + 1)
    cover = [0] * (total_pages + 1)
    best[0], calls[0] = 0.0, 0
    for n in range(1, total_pages + 1):
        for ti, tier in enumerate(tiers):
            cap = tier_pages(tier, page_rows)
            take = min(cap, n)
            before = (n - take) * page_rows
            valid = min(take * page_rows, total_rows - before)
            if valid <= 0 or not allows(tier, valid):
                continue
            cost = best[n - take] + cap
            nc = calls[n - take] + 1
            if cost < best[n] - 1e-9 or (cost <= best[n] + 1e-9 and
                                         (nc < calls[n] or (nc == calls[n] and take > cover[n]))):
                best[n] = cost
                calls[n] = nc
                choice[n] = (ti, take)
                cover[n] = take
        if choice[n] is None:
            raise SystemExit(f"no MoE tier covers {n} pages / {total_rows} rows")
    out = []
    left = total_pages
    while left:
        ti, take = choice[left]  # type: ignore[misc]
        out.append((take, tiers[ti]))
        left -= take
    out.reverse()
    return out


def main() -> None:
    args = parse_args()
    ck = Checker()
    m = json.loads(args.manifest.read_text())
    idx = json.loads(args.bank_index.read_text())
    g = geo.load(args.config)
    mc = m["model_config"]
    ck.ok(m.get("model") == "minicpm5_moe", "model", "expected minicpm5_moe")
    for k, v in g.model_config().items():
        ck.ok(mc.get(k) == v, f"model_config.{k}", f"{mc.get(k)!r} != {v!r}")

    pre, dec = expected_calls(mc)
    ck.ok(m["prefill_layers"]["calls"] == pre, "prefill_layers.calls", "schedule mismatch")
    ck.ok(m["decode_layers"]["calls"] == dec, "decode_layers.calls", "schedule mismatch")
    ck.ok(m["prefill_layers"]["rows"] == 256, "prefill_layers.rows", "expected 256")
    ck.ok(m["decode_layers"]["rows"] == 1, "decode_layers.rows", "expected 1")

    # Every manifest kernel descriptor is the geometry contract, and every
    # weighted IO has a byte-identical aligned bank slice.
    files = {f["file"]: int(f["bytes"]) for f in idx["files"]}
    align = int(idx.get("align", 128))
    for role, desc in m["kernels"].items():
        want = g.kernel_descriptors(role)
        for side in ("in", "out"):
            ck.ok(desc[side] == want[side], f"{role}.{side}", "descriptor differs from geometry")
            for d in desc[side]:
                ck.ok(shape_bytes(d["dtype"], d["shape"]) == int(d["bytes"]),
                      f"{role}.{side}.{d['name']}", "shape/product bytes mismatch")
                if not is_weight(d):
                    continue
                b = idx["banks"].get(bank_name(d["name"]))
                if not ck.ok(b is not None, f"{role}.{d['name']}", "not in bank index"):
                    continue
                bank_bytes, desc_bytes = int(b["bytes"]), int(d["bytes"])
                layer_counts = (1, g.n_layers, g.n_moe, g.dense_layers)
                ck.ok(any(bank_bytes == desc_bytes * n for n in layer_counts),
                      f"{role}.{d['name']}",
                      f"bank {bank_bytes} != kernel {desc_bytes} x layer slice")
                ck.ok(int(b["off"]) % align == 0, f"{role}.{d['name']}",
                      f"offset {b['off']} not {align}-aligned")
                cap = files.get(b.get("file", idx["file"]))
                ck.ok(cap is not None and int(b["off"]) + bank_bytes <= cap,
                      f"{role}.{d['name']}", "slice exceeds bank file")

    tiers = m["prefill_layers"]["moe"]
    for tier in tiers:
        ck.ok(tier["kernel"] in m["kernels"], "prefill_layers.moe",
              f"missing kernel {tier['kernel']}")
        if "allowed_rows" in tier:
            ck.ok(bool(tier["allowed_rows"]), "prefill_layers.moe",
                  "allowed_rows must be non-empty when present")

    seen = 0
    for pages in range(1, args.max_pages + 1):
        for tail in (0, 1, 47, 255):
            total_rows = (pages - 1) * 256 + (tail or 256)
            groups = plan_groups(tiers, 256, pages, total_rows)
            covered_rows = 0
            for take, tier in groups:
                valid = min(take * 256, total_rows - covered_rows)
                ck.ok(allows(tier, valid), f"prefill {pages}+{tail}",
                      f"{tier['kernel']} rejects {valid} valid rows")
                ck.ok(valid > 0 and valid <= take * 256, f"prefill {pages}+{tail}",
                      "invalid group row count")
                covered_rows += valid
            ck.ok(covered_rows == total_rows, f"prefill {pages}+{tail}",
                  f"covered {covered_rows} of {total_rows} rows")
            seen += 1

    print(f"minicpm5 dry run: {seen} page/tail cases, {ck.checks} checks, "
          f"{ck.problems} problems; banks {len(idx['banks'])}, "
          f"file {idx['bytes'] / 2**30:.3f} GiB")
    if ck.problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


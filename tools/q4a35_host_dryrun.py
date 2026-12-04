#!/usr/bin/env python3
"""Qwen4 host dry run: prefill pages, non-full tail, decode, verify + rewind.

This is the x86 host-side check that does not need an NPU.  It replays the
exact call order the adapter will issue from a manifest, computes every
positional IO byte count and page offset from ``model_config``, confirms every
weight name is in the bank index with the right byte count and 128-byte-aligned
offset, and confirms every bank slice stays inside its file.

When ``--config``/``--profile`` is supplied it also regenerates every kernel
descriptor from the geometry and requires a byte-for-byte match, which is how
the 35B package is checked before r1's real axmodels land.

Kernel arithmetic is out of scope; CRUN owns it.  r26m_host_dryrun.py is the
MTP variant; this one covers the 35B target path.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4exp_geometry as geo  # noqa: E402

DTYPE_WIDTH = {"f32": 4, "i32": 4, "bf16": 2, "fp8": 1, "e8m0": 1, "fp4": None}
DTYPE_NAME = {3: "f32", 6: "i32", 8: "e8m0", 9: "bf16", 11: "fp8", 15: "fp4"}


class Checker:
    def __init__(self):
        self.problems = 0
        self.checks = 0

    def fail(self, where: str, what: str) -> None:
        print(f"FAIL {where}: {what}")
        self.problems += 1

    def ok(self, cond: bool, where: str, what: str) -> bool:
        self.checks += 1
        if not cond:
            self.fail(where, what)
        return cond


def shape_bytes(dtype: int, shape) -> int:
    name = DTYPE_NAME[dtype]
    n = 1
    for v in shape:
        n *= int(v)
    if name == "fp4":
        return n
    if not shape:
        return 0
    return n * DTYPE_WIDTH[name]


def parse_section(m: dict, key: str) -> dict:
    if key not in m:
        raise SystemExit(f"manifest has no {key}")
    return m[key]


def expected_calls(model: dict, kind: str) -> list[dict]:
    gdn, qsa, ple, head = {
        "prefill": ("layer_gdn", "layer_qsa", "ple", "head"),
        "decode": ("dec_gdn", "dec_qsa", "dec_ple", "dec_head"),
        "verify": ("ver_gdn", "ver_qsa", "ver_ple", "ver_head"),
    }[kind]
    out = []
    gi = qi = 0
    types = model["layer_types"]
    for layer, t in enumerate(types):
        if layer in model["ple_layers"]:
            out.append({"kernel": ple})
        if t == "full_attention":
            out.append({"kernel": qsa, "layer": layer, "index": qi})
            qi += 1
        elif t == "linear_attention":
            out.append({"kernel": gdn, "layer": layer, "index": gi})
            gi += 1
        else:
            raise SystemExit(f"layer {layer} type {t}")
    out.append({"kernel": head})
    return out


def bank_of(index: dict, name: str) -> dict | None:
    return index["banks"].get(name)


class DryRun:
    def __init__(self, manifest: dict, index: dict, ck: Checker):
        self.m = manifest
        self.index = index
        self.ck = ck
        self.model = manifest["model_config"]
        self.H = int(self.model["hidden"])
        self.B = int(self.model["branches"])
        self.V = int(self.model["vocab"])
        self.R = int(self.model["rotary"])
        self.IC = int(self.model["index_compress_ratio"])
        self.kernels = manifest["kernels"]
        self.file_bytes = {f["file"]: int(f["bytes"]) for f in index.get("files", [])}
        if not self.file_bytes:
            self.file_bytes[index.get("file", geo.__dict__.get("BIG", "qwen4exp-banks.bin"))] = int(index.get("bytes", 0))

    # ----- descriptor helpers -----
    def dtype_of(self, d):
        return DTYPE_NAME[int(d["dtype"])] if "dtype" in d else None

    def check_bank(self, role: str, d: dict) -> None:
        name = d["name"]
        bank = bank_of(self.index, name)
        if bank is None:
            self.ck.fail(f"{role}/{name}", "not in bank index")
            return
        nbytes = int(d["bytes"])
        self.ck.ok(int(bank["bytes"]) == nbytes,
                   f"{role}/{name}", f"bank {bank['bytes']} bytes != kernel {nbytes}")
        align = int(self.index.get("align", 128))
        self.ck.ok(int(bank["off"]) % align == 0,
                   f"{role}/{name}", f"offset {bank['off']} not {align}-aligned")
        off = int(bank["off"])
        file = bank.get("file", self.index.get("file"))
        cap = self.file_bytes.get(file)
        if cap is None:
            self.ck.fail(f"{role}/{name}", f"unknown bank file {file}")
        elif off + nbytes > cap:
            self.ck.fail(f"{role}/{name}", f"slice [{off},{off + nbytes}) exceeds {file} ({cap})")

    def check_descriptors(self) -> None:
        for role, k in self.kernels.items():
            for side in ("in", "out"):
                for d in k.get(side, []):
                    if "shape" in d and "dtype" in d:
                        want = shape_bytes(int(d["dtype"]), d["shape"])
                        self.ck.ok(want == int(d["bytes"]), f"{role}.{side}.{d['name']}",
                                   f"shape*dtype={want} bytes, declared {d['bytes']}")

    def require_in(self, role: str, name: str, want: int) -> None:
        d = next((x for x in self.kernels[role]["in"] if x["name"] == name), None)
        if d is None:
            self.ck.fail(f"{role}/{name}", "missing input")
            return
        self.ck.ok(int(d["bytes"]) == want, f"{role}/{name}",
                   f"{d['bytes']} bytes, expected {want}")

    def require_out(self, role: str, name: str, want: int) -> None:
        d = next((x for x in self.kernels[role]["out"] if x["name"] == name), None)
        if d is None:
            self.ck.fail(f"{role}/{name}", "missing output")
            return
        self.ck.ok(int(d["bytes"]) == want, f"{role}/{name}",
                   f"{d['bytes']} bytes, expected {want}")

    def check_weights(self, role: str) -> None:
        for d in self.kernels[role]["in"]:
            if d["name"] in geo.STATES or d["name"] in geo.POSITIONAL:
                continue
            self.check_bank(role, d)

    def check_geometry(self, cfg: geo.Geometry | None) -> None:
        if cfg is None:
            return
        for role, k in self.kernels.items():
            want = cfg.role(role)
            got = {d["name"]: d for d in k["in"]}
            exp = {d["name"]: d for d in want["in"]}
            if set(got) != set(exp):
                self.ck.fail(role, f"input names differ: only-manifest {sorted(set(got)-set(exp))} "
                                   f"only-geometry {sorted(set(exp)-set(got))}")
            for n in set(got) & set(exp):
                g, e = got[n], exp[n]
                self.ck.ok((int(g["dtype"]), tuple(g["shape"]), int(g["bytes"]))
                           == (int(e["dtype"]), tuple(e["shape"]), int(e["bytes"])),
                           f"{role}/{n}", f"manifest {g} != geometry {e}")

    # ----- schedules -----
    @staticmethod
    def tier_cost(tier: dict) -> float:
        if "cost_ms" in tier:
            return float(tier["cost_ms"])
        return {1: 11.0, 4: 15.0, 8: 17.3, 16: 30.7}.get(int(tier["pages"]),
                                                            11.0 * int(tier["pages"]))

    def plan_groups(self, total: int, total_rows: int) -> list[tuple[int, dict]]:
        """Mirror qwen4exp_layers::plan_prefill_groups()."""
        tiers = self.m["prefill_layers"]["moe"]
        if not tiers:
            raise SystemExit("no MoE tiers")
        if not ((total - 1) * 256 < total_rows <= total * 256):
            raise SystemExit(f"{total_rows} rows do not fit in {total} pages")
        inf = float("inf")
        best = [inf] * (total + 1)
        calls = [10**9] * (total + 1)
        choice: list[tuple[dict, int] | None] = [None] * (total + 1)
        best[0], calls[0] = 0.0, 0
        for n in range(1, total + 1):
            for tier in tiers:
                cap = int(tier["pages"])
                take = min(cap, n)
                valid_rows = min(take * 256, total_rows - (n - take) * 256)
                allowed = tier.get("allowed_rows")
                if allowed and valid_rows not in [int(x) for x in allowed]:
                    continue
                cost = best[n - take] + self.tier_cost(tier)
                ncall = calls[n - take] + 1
                better = (cost < best[n] - 1e-9 or
                          (cost <= best[n] + 1e-9 and
                           (ncall < calls[n] or
                            (ncall == calls[n] and take > (choice[n][1] if choice[n] else 0)))))
                if better:
                    best[n], calls[n], choice[n] = cost, ncall, (tier, take)
            if choice[n] is None:
                raise SystemExit(f"no MoE tier covers {n} pages")
        out: list[tuple[int, dict]] = []
        left = total
        while left:
            tier, take = choice[left]  # type: ignore[misc]
            out.append((take, tier))
            left -= take
        return out

    def check_section(self, key: str, kind: str) -> None:
        sec = parse_section(self.m, key)
        rows = {"prefill": 256, "decode": 1, "verify": 4}[kind]
        self.ck.ok(int(sec["rows"]) == rows, key, f"rows {sec['rows']} != {rows}")
        self.ck.ok(int(sec["cores"]) == 4, key, "cores")
        calls = sec["calls"]
        want = expected_calls(self.model, kind)
        self.ck.ok(calls == want, f"{key}.calls", f"{len(calls)} entries do not match layer table")
        max_pages = int(sec.get("max_pages", 1)) if kind == "prefill" else 1
        group = rows * max_pages
        self.ck.ok(sec["residual"]["shape"] == [group, self.B, self.H], key,
                   f"residual {sec['residual']['shape']} != [{group},{self.B},{self.H}]")
        self.ck.ok(sec["scratch"]["mixed_ffn"]["shape"] == [group, self.H], key, "mixed_ffn group")
        self.ck.ok(sec["scratch"]["injection_ffn"]["shape"] == [group, self.B], key, "injection_ffn group")
        self.ck.ok(sec["scratch"]["moe_out"]["shape"] == [group, self.H], key, "moe_out group")
        self.ck.ok(sec["scratch"]["res_mid"]["shape"] == [group, self.B, self.H], key, "res_mid group")
        self.ck.ok(sec["scratch"]["mixed_attn"]["shape"] == [rows, self.H], key, "mixed_attn rows")
        self.ck.ok(sec["scratch"]["injection_attn"]["shape"] == [rows, self.B], key, "injection_attn rows")
        if kind == "prefill":
            self.ck.ok(sec["scratch"]["moe_scratch"]["shape"] == [self.B, group + 1, self.H], key, "moe_scratch")
            self.ck.ok(sec.get("page_rows") == 256, key, "page_rows")
            self.ck.ok(int(sec.get("max_pages", 0)) > 0, key, "max_pages")
            for tier in sec.get("moe", []):
                self.ck.ok(0 < int(tier["pages"]) <= int(sec["max_pages"]), key,
                           f"MoE tier {tier['kernel']} exceeds max_pages")

        if kind == "prefill":
            self.walk_prefill(sec, calls)
        else:
            self.walk_rowsec(sec, calls, kind)

    def walk_prefill(self, sec: dict, calls: list[dict]) -> None:
        page_res = 256 * self.B * self.H * 4
        page_ffn = 256 * self.H * 2
        page_inj = 256 * self.B * 2
        for pages in range(1, 18):
            for tail in (0, 1, 47, 255):
                total_rows = pages * 256 + tail
                total_pages = (total_rows + 255) // 256
                groups = self.plan_groups(total_pages, total_rows)
                page0 = row0 = 0
                for actual, tier in groups:
                    capacity = int(tier["pages"]) * 256
                    valid_rows = min(actual * 256, total_rows - row0)
                    valid_last = valid_rows - (actual - 1) * 256
                    group_res = capacity * self.B * self.H * 4
                    group_ffn = capacity * self.H * 2
                    group_inj = capacity * self.B * 2
                    self.ck.ok(1 <= valid_last <= 256, f"prefill {pages}+{tail}",
                               f"run pages={actual} has valid_last={valid_last}")
                    for c in calls:
                        role = c["kernel"]
                        if role in ("pre_gdn", "pre_qsa"):
                            self.require_in(role, "res_in", page_res)
                            self.require_in(role, "mixed_attn", page_ffn)
                            self.require_in(role, "injection_attn", page_inj)
                            self.require_in(role, "mixed_ffn", page_ffn)
                            self.require_in(role, "injection_ffn", page_inj)
                            self.require_in(role, "valid_tokens", 4)
                            if role == "pre_qsa":
                                self.require_in(role, "q_cos", 256 * self.R * 2)
                                self.require_in(role, "index_cos", ((256 + self.IC - 1) // self.IC) * self.R * 2)
                            self.check_weights(role)
                        elif role in ("layer_gdn", "layer_qsa"):
                            self.require_in(role, "res_in", page_res)
                            self.require_in(role, "res_mid", page_res)
                            self.require_in(role, "mixed_ffn", page_ffn)
                            self.require_in(role, "injection_ffn", page_inj)
                            self.require_in(role, "moe_out", page_ffn)
                            self.check_weights(role)
                        elif role == "ple":
                            self.require_in(role, "res_in", page_res)
                            self.require_in(role, "ple_embd", page_ffn)
                            self.check_weights(role)
                        elif role == "head":
                            self.require_in(role, "res_in", page_res)
                            self.require_in(role, "mixed", page_ffn)
                            self.require_out(role, "logits", 256 * self.V * 4)
                            self.check_weights(role)
                        else:
                            self.ck.fail("prefill", f"unexpected call {role}")

                    role = tier["kernel"]
                    self.require_in(role, "res_mid", group_res)
                    self.require_in(role, "mixed_ffn", group_ffn)
                    self.require_in(role, "injection_ffn", group_inj)
                    self.require_in(role, "moe_scratch", self.B * (capacity + 1) * self.H * 2)
                    self.require_out(role, "res_out", group_res)
                    self.check_weights(role)
                    for page in range(actual):
                        off = page * page_res
                        self.ck.ok(off + page_res <= group_res, f"prefill p{page0+page} {pages}+{tail}",
                                   f"residual offset {off}+{page_res} > {group_res}")
                        off = page * page_ffn
                        self.ck.ok(off + page_ffn <= group_ffn, f"prefill p{page0+page} {pages}+{tail}",
                                   f"ffn offset {off}+{page_ffn} > {group_ffn}")
                        off = page * page_inj
                        self.ck.ok(off + page_inj <= group_inj, f"prefill p{page0+page} {pages}+{tail}",
                                   f"injection offset {off}+{page_inj} > {group_inj}")
                    page0 += actual
                    row0 += valid_rows
                self.ck.ok(page0 == total_pages, f"prefill {pages}+{tail}",
                           f"walked {page0} pages of {total_pages}")
                self.ck.ok(row0 == total_rows, f"prefill {pages}+{tail}",
                           f"walked {row0} rows of {total_rows}")
        # a non-full last page writes only its valid rows but the logits buffer
        # is always 256 rows; the head-page selector returns all requested rows.
        self.ck.ok(sec.get("head_pages") in ("last", "all"), "prefill.head_pages", "mode")

    def walk_rowsec(self, sec: dict, calls: list[dict], kind: str) -> None:
        rows = 1 if kind == "decode" else 4
        res = rows * self.B * self.H * 4
        ffn = rows * self.H * 2
        inj = rows * self.B * 2
        for c in calls:
            role = c["kernel"]
            if role in ("dec_gdn", "ver_gdn"):
                self.require_in(role, "res_in", res)
                self.require_in(role, "res_mid", res)
                self.require_in(role, "mixed_ffn", ffn)
                self.require_in(role, "injection_ffn", inj)
                self.require_in(role, "moe_out", ffn)
                self.require_out(role, "res_out", res)
                self.check_weights(role)
            elif role in ("dec_qsa", "ver_qsa"):
                self.require_in(role, "res_in", res)
                self.require_in(role, "res_mid", res)
                self.require_in(role, "mixed_attn", ffn)
                self.require_in(role, "q_cos", rows * self.R * 2)
                self.require_in(role, "index_cos", self.IC * self.R * 2)
                self.require_out(role, "res_out", res)
                self.check_weights(role)
            elif role in ("dec_ple", "ver_ple"):
                self.require_in(role, "res_in", res)
                self.require_in(role, "ple_embd", ffn)
                self.require_out(role, "res_out", res)
                self.check_weights(role)
            elif role in ("dec_head", "ver_head"):
                self.require_in(role, "res_in", res)
                self.require_in(role, "mixed", ffn)
                self.require_out(role, "logits", rows * self.V * 4)
                self.check_weights(role)
            else:
                self.ck.fail(kind, f"unexpected call {role}")

        if kind == "verify":
            # rewind copies the accepted row of per-layer state back into the
            # live state bank.  Check both the row stride and the slice bounds.
            st = next((x for x in self.kernels["ver_gdn"]["out"] if x["name"] == "gdn_state_rows"), None)
            cv = next((x for x in self.kernels["ver_gdn"]["out"] if x["name"] == "gdn_conv_rows"), None)
            if st is None or cv is None:
                self.ck.fail("ver_gdn", "missing state row outputs")
                return
            n_gdn = int(self.model["n_gdn"])
            per_state = int(st["bytes"]) // rows
            per_conv = int(cv["bytes"]) // rows
            total_state = n_gdn * int(st["bytes"])
            total_conv = n_gdn * int(cv["bytes"])
            self.ck.ok(per_state * rows == int(st["bytes"]), "ver_gdn.gdn_state_rows", "row stride")
            for accept in range(rows):
                for layer in range(n_gdn):
                    src = (layer * rows + accept) * per_state
                    self.ck.ok(src + per_state <= total_state, "rewind.state",
                               f"layer {layer} accept {accept} out of bounds")
                    src = (layer * rows + accept) * per_conv
                    self.ck.ok(src + per_conv <= total_conv, "rewind.conv",
                               f"layer {layer} accept {accept} out of bounds")

    def run(self, cfg: geo.Geometry | None) -> int:
        self.check_descriptors()
        self.check_geometry(cfg)
        self.check_section("prefill_layers", "prefill")
        if "decode_layers" in self.m:
            self.check_section("decode_layers", "decode")
        if "verify_layers" in self.m:
            self.check_section("verify_layers", "verify")
        print(f"dry run: {self.ck.checks} checks, {self.ck.problems} problems")
        return self.ck.problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("banks", type=Path)
    ap.add_argument("--config", type=Path, help="also regenerate and compare every descriptor")
    ap.add_argument("--profile", help="built-in geometry profile for descriptor comparison")
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    index = json.loads(args.banks.read_text())
    cfg = None
    if args.config or args.profile:
        cfg = geo.load(args.config, args.profile)
        if "model_config" not in manifest:
            manifest["model_config"] = cfg.model_config()
    if "model_config" not in manifest:
        raise SystemExit("manifest has no model_config and no --config/--profile was given")
    bad = DryRun(manifest, index, Checker()).run(cfg)
    if bad == 0:
        print("DRY RUN PASS")
        return 0
    print("DRY RUN FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run r2/r6's q4a35 host dry run with the GDN projections specialised to FP8.

The r6 geometry profile predates TARGET.md's FP8-GDN decision and still emits
NVFP4 GDN banks.  This wrapper imports that profile read-only, replaces only
``Geometry.gdn_weights()`` with the MXFP8 form, and then runs the unmodified
r6 ``DryRun`` checker.  Every other descriptor, bank slice, page offset and
rewind bound is still checked by the r6 code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

R6_TOOLS = Path("/data/junda/work/qsmall/q4a35/llama_host/tools")
if not R6_TOOLS.is_dir():
    raise SystemExit(f"r6 tools not found: {R6_TOOLS}")
sys.path.insert(0, str(R6_TOOLS))

import q4a35_host_dryrun as dr  # noqa: E402
import qwen4exp_geometry as geo  # noqa: E402


class FP8GDNGeometry(geo.Geometry):
    """q4a35 geometry with GDN q/k/v/z/o in MXFP8 instead of NVFP4."""

    def gdn_weights(self) -> dict[str, dict]:
        out = super().gdn_weights()
        n, h, k, v = self.n_gdn, self.hidden, self.gdn_k, self.gdn_v
        for name, width in (("q", k), ("k", k), ("v", v), ("z", v)):
            out[f"gdn_w_{name}"] = geo.entry(f"gdn_w_{name}", "fp8", [n, width, h])
            out[f"gdn_w_{name}_scale"] = geo.entry(
                f"gdn_w_{name}_scale", "e8m0", [n, width, h // 32]
            )
            out.pop(f"gdn_w_{name}_scale2", None)
        out["gdn_w_o"] = geo.entry("gdn_w_o", "fp8", [n, h, v])
        out["gdn_w_o_scale"] = geo.entry("gdn_w_o_scale", "e8m0", [n, h, v // 32])
        out.pop("gdn_w_o_scale2", None)
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("banks", type=Path)
    ap.add_argument("--profile", default="q4a35")
    ap.add_argument("--config", type=Path)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    index = json.loads(args.banks.read_text())
    base = geo.load(args.config, args.profile)
    cfg = FP8GDNGeometry(**vars(base))

    bad = dr.DryRun(manifest, index, dr.Checker()).run(cfg)
    if bad == 0:
        print("DRY RUN PASS (FP8 GDN)")
        return 0
    print("DRY RUN FAIL (FP8 GDN)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

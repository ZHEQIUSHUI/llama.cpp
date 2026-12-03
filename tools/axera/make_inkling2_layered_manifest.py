#!/usr/bin/env python3
"""Assemble a layered Inkling-2 prefill package manifest.

The attention/head kernels (A) and the MoE kernels (M) are compiled as separate axmodels, each with
its own ``manifest.json`` role entry (file, in/out tables, packs and members).  This script merges
those role manifests into one package manifest, adds the ``layered`` section read by the ggml-axera
adapter, and copies the axmodels next to the result.

Inputs (``--spec NAME=PATH``) may be either a directory containing ``manifest.json`` or the manifest
file itself (a per-role ``role.json`` is accepted too).  Every kernel found in an input is merged; the layered role names select which kernels
the adapter calls.  MoE row counts are read from each ``ink_moe_*`` kernel's ``moe_in`` shape, so a
kernel's manifest is the single source of truth (the ABI's R is not duplicated on the command line).

ABI v2.0 attention: pass the four single-layer roles with ``--attn-role l=ink_attn_l`` etc. and
``--attn-template`` pointing at the v1.3 ``ink_attn`` role.  The template's packs/members describe
the ``[24,...]`` banks the host fills; each v2 role declares only one layer, so the generator expands
its pack sizes to the full banks and attaches the template members.  The host then binds a physical
layer's slice at call time.

ABI v2.1 history windows: replace ``--attn-role`` with one ``--attn-tier KEY=HIST:ROLE`` per tier,
for example ``--attn-tier l=256:ink_attn_l_h256 --attn-tier l=0:ink_attn_l``.  hist=0 is the
full-bank fallback.  ``--spec`` may rename a role (``--spec ink_attn_l_h256=path/to/ink_attn_l``)
so several builds of the same role name can coexist in one package.

Examples::

    make_inkling2_layered_manifest.py --out build_layers/pkg \\
        --spec ink_attn=build_layers/attn \\
        --spec ink_attn_post=build_layers/post \\
        --spec ink_head=build_layers/head \\
        --spec ink_moe_256=build_layers/moe256 \\
        --spec ink_moe_1024=build_layers/moe1024 \\
        --moe ink_moe_256 --moe ink_moe_1024 \\
        --attn ink_attn --post ink_attn_post --head ink_head \\
        --decode decode              # optional whole-model 1-row kernel for the tail
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

PAGE_ROWS = 256
SLOTS = 48
LAYERS = 24
FULL_SET = {5, 11, 17, 23}
MODULES = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
ATTN_ROLE_KEYS = ("l", "lm", "g", "gm")


def attn_role_key(app: int) -> str:
    full = MODULES[app] in FULL_SET
    msg = 18 <= app < 42
    return ("g" if full else "l") + ("m" if msg else "")


def kv_cells(desc: dict, name: str) -> int:
    """Cells of keys_l/keys_g: v1.3 [slots,cells,NKV,HD], v2.0 [cells,NKV,HD]."""
    d = role_input(desc, name)
    if d is None:
        sys.exit(f"{desc.get('role')}: no {name} input")
    sh = d["shape"]
    return int(sh[1]) if len(sh) == 4 else int(sh[0])


def load_manifest(path: str) -> tuple[dict, str]:
    """Return (manifest, directory) for a manifest.json, a role.json, or a directory holding one."""
    p = os.path.abspath(path)
    if os.path.isdir(p):
        d = p
        if os.path.exists(os.path.join(p, "manifest.json")):
            p = os.path.join(p, "manifest.json")
        elif os.path.exists(os.path.join(p, "role.json")):
            p = os.path.join(p, "role.json")
        else:
            sys.exit(f"no manifest.json or role.json at {path}")
    else:
        d = os.path.dirname(p)
    if not os.path.exists(p):
        sys.exit(f"no manifest.json at {path}")
    man = json.load(open(p))
    if "kernels" not in man and "role" in man:  # a per-role role.json
        man = {"format": 1, "model": "inkling2", "context": 0, "cores": 4, "params": {},
               "kernels": {man["role"]: man}}
    return man, d


def role_input(role: dict, name: str) -> dict | None:
    for d in role.get("in", []):
        if d.get("name") == name:
            return d
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output package directory")
    ap.add_argument("--spec", action="append", default=[], metavar="NAME=PATH",
                    help="a role manifest (directory or manifest.json); repeat for every kernel build")
    ap.add_argument("--attn", default="ink_attn", help="front attention role")
    ap.add_argument("--attn-role", action="append", default=[], metavar="KEY=ROLE",
                    help="v2.0 attention role key (l/lm/g/gm) -> role; repeat for each used role")
    ap.add_argument("--attn-tier", action="append", default=[], metavar="KEY=HIST:ROLE",
                    help="v2.1 attention tier key (l/lm/g/gm) -> hist:role; hist=0 is the full bank")
    ap.add_argument("--attn-template", default=None, metavar="PATH",
                    help="v1.3 attention role whose [24,...] packs/members expand the v2.0 single-layer roles")
    ap.add_argument("--post", default="ink_attn_post", help="post-MoE attention role")
    ap.add_argument("--head", default="ink_head", help="head role")
    ap.add_argument("--head1", default=None, metavar="ROLE",
                    help="optional 1-row head role for generation-style prefill")
    ap.add_argument("--post-batch", action="append", default=[], metavar="PAGES:ROLE",
                    help="optional post role covering PAGES pages per call (page_rows*PAGES rows)")
    ap.add_argument("--moe", action="append", default=[], metavar="ROLE", help="MoE role; repeat")
    ap.add_argument("--decode", default=None, help="optional whole-model decode role for tail rows")
    ap.add_argument("--prefill", default=None, help="optional fused prefill role (kept for compatibility)")
    ap.add_argument("--context", type=int, default=None,
                    help="KV cells (default: keys_g.shape[1] of the attention kernel)")
    ap.add_argument("--page-rows", type=int, default=PAGE_ROWS)
    ap.add_argument("--slots", type=int, default=SLOTS)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--loop-start", type=int, default=6)
    ap.add_argument("--loop-end", type=int, default=42)
    ap.add_argument("--period", type=int, default=12)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--check", action="store_true", help="only validate the merged manifest")
    a = ap.parse_args()

    kernels: dict[str, dict] = {}
    params: dict = {}
    sources: dict[str, str] = {}
    format_v = model = None
    core_count = None
    for spec in a.spec:
        if "=" not in spec:
            sys.exit(f"--spec needs NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        man, d = load_manifest(path)
        if man.get("model") != "inkling2":
            sys.exit(f"{path}: model is {man.get('model')!r}, not inkling2")
        format_v = man.get("format", 1) if format_v is None else format_v
        model = man.get("model", "inkling2") if model is None else model
        core_count = man.get("cores", 4) if core_count is None else core_count
        params.update(man.get("params", {}))
        if name in man.get("kernels", {}):
            chosen = {name: man["kernels"][name]}
        else:
            chosen = man.get("kernels", {})
        if not chosen:
            sys.exit(f"{path}: no kernels")
        if len(chosen) == 1:
            # --spec NAME=PATH names the role in the package.  This lets one package hold several
            # builds with the same role field (e.g. ink_attn_l at hist=256 and hist=0).
            old_role, desc = next(iter(chosen.items()))
            if old_role != name:
                desc = dict(desc)
                desc["role"] = name
            chosen = {name: desc}
        for role, desc in chosen.items():
            if role in kernels and kernels[role] != desc:
                sys.exit(f"role {role} has two different definitions ({sources.get(role)} and {d})")
            kernels[role] = desc
            sources[role] = d

    def need(role: str) -> dict:
        if role not in kernels:
            sys.exit(f"layered role {role!r} is not in any --spec (have: {sorted(kernels)})")
        return kernels[role]

    attn_roles: dict[str, str] = {}
    for spec in a.attn_role:
        if "=" not in spec:
            sys.exit(f"--attn-role needs KEY=ROLE, got {spec!r}")
        key, role = spec.split("=", 1)
        if key not in ATTN_ROLE_KEYS:
            sys.exit(f"--attn-role key {key!r} is not one of {'/'.join(ATTN_ROLE_KEYS)}")
        if key in attn_roles:
            sys.exit(f"--attn-role key {key!r} given twice")
        attn_roles[key] = role
    attn_tiers_in: dict[str, list[tuple[int, str]]] = {}
    for spec in a.attn_tier:
        if "=" not in spec:
            sys.exit(f"--attn-tier needs KEY=HIST:ROLE, got {spec!r}")
        key, rest = spec.split("=", 1)
        if key not in ATTN_ROLE_KEYS:
            sys.exit(f"--attn-tier key {key!r} is not one of {'/'.join(ATTN_ROLE_KEYS)}")
        if ":" not in rest:
            sys.exit(f"--attn-tier needs KEY=HIST:ROLE, got {spec!r}")
        hist_s, role = rest.split(":", 1)
        try:
            hist = int(hist_s)
        except ValueError:
            sys.exit(f"--attn-tier hist {hist_s!r} is not an integer")
        if hist < 0:
            sys.exit(f"--attn-tier hist {hist} is negative")
        tiers = attn_tiers_in.setdefault(key, [])
        if any(h == hist for h, _ in tiers):
            sys.exit(f"--attn-tier key {key!r} repeats hist {hist}")
        tiers.append((hist, role))
    if attn_roles and attn_tiers_in:
        sys.exit("use either --attn-role (v2.0 map) or --attn-tier (v2.1 tiers), not both")
    tiered_attn = bool(attn_tiers_in)
    v2_attn = bool(attn_roles) or tiered_attn
    if v2_attn:
        required = {attn_role_key(app) for app in range(SLOTS)}
        if tiered_attn:
            missing = sorted(required - set(attn_tiers_in))
            if missing:
                sys.exit(f"--attn-tier lacks the role(s) the schedule uses: {missing}")
            for key in required:
                for hist, role in attn_tiers_in[key]:
                    need(role)
            attn = need(attn_tiers_in["l"][0][1])
        else:
            missing = sorted(required - set(attn_roles))
            if missing:
                sys.exit(f"--attn-role lacks the role(s) the schedule uses: {missing}")
            for key in required:
                need(attn_roles[key])
            attn = need(attn_roles["l"])
        if not a.attn_template:
            sys.exit("--attn-template is required with --attn-role/--attn-tier")
        tmpl_man, _ = load_manifest(a.attn_template)
        tk = tmpl_man.get("kernels", {})
        if "ink_attn" in tk:
            tmpl = tk["ink_attn"]
        elif len(tk) == 1:
            tmpl = next(iter(tk.values()))
        else:
            sys.exit(f"{a.attn_template}: expected the ink_attn role")

        all_roles = ([role for tiers in attn_tiers_in.values() for _, role in tiers]
                     if tiered_attn else [attn_roles[k] for k in ATTN_ROLE_KEYS if k in attn_roles])
        for role in sorted(set(all_roles)):
            desc = kernels[role]
            for name, per in list(desc.get("packs", {}).items()):
                if name not in tmpl.get("packs", {}):
                    sys.exit(f"{role}: pack {name} is not in the {a.attn_template} template")
                full = int(tmpl["packs"][name])
                if int(per) * a.layers != full:
                    sys.exit(f"{role}: pack {name} is {per} B/layer, template is {full} B "
                             f"(not {a.layers} layers)")
                desc["packs"][name] = full
            wants = set(desc.get("packs", {}))
            desc["members"] = [m for m in tmpl.get("members", []) if m.get("pack") in wants]
            inp = {d["name"]: d for d in desc.get("in", [])}
            for name, full in desc["packs"].items():
                d = inp.get(name)
                if d is None or int(d["bytes"]) * a.layers != int(full):
                    sys.exit(f"{role}: pack {name} is not {a.layers} single-layer views")
    else:
        attn = need(a.attn)
    attn_kernel_roles = sorted(set(all_roles)) if v2_attn else [a.attn]
    post, head = need(a.post), need(a.head)
    head1 = need(a.head1) if a.head1 else None
    post_batch = None
    if len(a.post_batch) > 1:
        sys.exit("--post-batch may be given at most once")
    if a.post_batch:
        spec = a.post_batch[0]
        if ":" not in spec:
            sys.exit(f"--post-batch needs PAGES:ROLE, got {spec!r}")
        pages_s, prole = spec.split(":", 1)
        try:
            pages = int(pages_s)
        except ValueError:
            sys.exit(f"--post-batch pages {pages_s!r} is not an integer")
        if pages < 2:
            sys.exit(f"--post-batch pages must be >= 2, got {pages}")
        post_batch = (pages, need(prole))
        want = (pages * a.page_rows, 2304)
        for nm, desc, direction in (("moe", post_batch[1], "in"), ("residual", post_batch[1], "in"),
                                    ("y", post_batch[1], "out")):
            d = role_input(desc, nm)
            if d is None or tuple(int(x) for x in d["shape"][:2]) != want:
                sys.exit(f"{prole}: {nm} must be {want}, got {None if d is None else d['shape']}")
    if head1 is not None:
        x1 = role_input(head1, "x")
        b1 = role_input(head1, "blocks")
        l1 = next((d for d in head1.get("out", []) if d.get("name") == "logits"), None)
        if x1 is None or tuple(int(x) for x in x1["shape"]) != (1, 2304):
            sys.exit(f"{a.head1}: head1 x must be [1,2304]")
        if b1 is None or tuple(int(x) for x in b1["shape"]) != (8, 1, 2304):
            sys.exit(f"{a.head1}: head1 blocks must be [8,1,2304]")
        if l1 is None or len(l1["shape"]) != 2 or int(l1["shape"][0]) != 1:
            sys.exit(f"{a.head1}: head1 logits must be [1,VOCAB]")
    if a.decode:
        need(a.decode)
    if a.prefill:
        need(a.prefill)
    moes = [need(r) for r in a.moe]
    if not moes:
        sys.exit("--moe is required (at least the 256-row variant)")

    moe_rows: list[int] = []
    for role, desc in zip(a.moe, moes):
        d = role_input(desc, "moe_in")
        if d is None:
            sys.exit(f"{role}: no moe_in input")
        rows = int(d["shape"][0])
        if rows <= 0 or rows % a.page_rows != 0:
            sys.exit(f"{role}: moe_in rows {rows} is not a {a.page_rows}-row page multiple")
        moe_rows.append(rows)
    if len(set(moe_rows)) != len(moe_rows):
        sys.exit(f"duplicate MoE row variants: {moe_rows}")
    order = sorted(range(len(moe_rows)), key=lambda i: moe_rows[i])
    a.moe = [a.moe[i] for i in order]
    moes = [moes[i] for i in order]
    moe_rows = [moe_rows[i] for i in order]
    if moe_rows[0] != a.page_rows:
        sys.exit(f"the smallest MoE variant must be {a.page_rows} rows, got {moe_rows[0]}")

    ctx = a.context
    if ctx is None:
        ctx = kv_cells(attn, "keys_g")
    if ctx % a.page_rows != 0:
        sys.exit(f"context {ctx} is not a page multiple")

    # The front/post/head kernels must agree on the page shape and KV layout the adapter binds.
    for role in attn_kernel_roles:
        desc = kernels[role]
        x = role_input(desc, "x")
        if x is not None and int(x["shape"][0]) != a.page_rows:
            sys.exit(f"{role}: x has {x['shape'][0]} rows, page is {a.page_rows}")
        for nm in ("keys_l", "keys_g"):
            if role_input(desc, nm) is None:
                sys.exit(f"{role}: no {nm} input")
        if kv_cells(desc, "keys_l") != 1024:
            sys.exit(f"{role}: keys_l must hold 1024 local ring cells")
        if kv_cells(desc, "keys_g") != ctx:
            sys.exit(f"{role}: keys_g holds {kv_cells(desc, 'keys_g')} cells, context is {ctx}")
    for role, desc in ((a.post, post), (a.head, head)):
        x = role_input(desc, "x")
        if x is not None and int(x["shape"][0]) != a.page_rows:
            sys.exit(f"{role}: x has {x['shape'][0]} rows, page is {a.page_rows}")
    if tiered_attn:
        for key, tiers in attn_tiers_in.items():
            for hist, role in tiers:
                if hist == 0:
                    continue
                cells = kv_cells(kernels[role], "keys_g" if key in ("g", "gm") else "keys_l")
                if hist > cells:
                    sys.exit(f"{role}: hist {hist} exceeds the {cells}-cell slot bank")

    layered = {
        "version": 1,
        "page_rows": a.page_rows,
        "attn_post": a.post,
        "moe": list(a.moe),
        "moe_rows": moe_rows,
        "head": a.head,
        "slots": a.slots,
        "layers": a.layers,
        "loop": {"start_app": a.loop_start, "end_app": a.loop_end,
                 "period": a.period, "passes": a.passes},
    }
    if post_batch:
        layered["post_batch"] = {"pages": post_batch[0], "role": prole}
    if a.head1:
        layered["head1"] = a.head1
    if tiered_attn:
        layered["attn_roles"] = {
            k: [{"hist": h, "role": r}
                for h, r in sorted(attn_tiers_in[k], key=lambda t: (t[0] == 0, t[0]))]
            for k in ATTN_ROLE_KEYS if k in attn_tiers_in
        }
    elif v2_attn:
        layered["attn_roles"] = {k: attn_roles[k] for k in ATTN_ROLE_KEYS if k in attn_roles}
    else:
        layered["attn_front"] = a.attn

    out_kernels = {}
    for role, desc in kernels.items():
        out_kernels[role] = dict(desc)
    man = {
        "format": format_v or 1,
        "model": model or "inkling2",
        "context": ctx,
        "cores": core_count or 4,
        "params": params,
        "kernels": out_kernels,
        "layered": layered,
    }

    if a.check:
        json.dumps(man)
        print("manifest valid:", len(out_kernels), "kernels, MoE rows", moe_rows, "context", ctx)
        return

    os.makedirs(a.out, exist_ok=True)
    for role, desc in out_kernels.items():
        src = os.path.join(sources[role], desc["file"])
        if not os.path.exists(src):
            sys.exit(f"{role}: axmodel not found: {src}")
        dst = os.path.join(a.out, os.path.basename(desc["file"]))
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    print("wrote", os.path.join(a.out, "manifest.json"),
          {r: out_kernels[r]["file"]
           for r in ((attn_kernel_roles if v2_attn else [a.attn])
                     + [a.post, a.head] + ([a.head1] if a.head1 else [])
                     + ([a.post_batch[0].split(":", 1)[1]] if a.post_batch else [])
                     + a.moe)})


if __name__ == "__main__":
    main()

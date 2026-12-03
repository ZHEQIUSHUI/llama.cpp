#!/usr/bin/env python3
"""x86 test: ABI v2.0 layered attention roles, slot/weight views and v3 moe_scratch.

Two parts, neither needs a board or an axmodel runtime:

1. synthetic: the generator expands four single-layer roles from the v1.3 template, emits
   layered.attn_roles, and rejects a schedule role it lacks;
2. real artifacts (when build_layers/v2a + v3 exist): for every one of the 48 apps the selected
   role, physical layer, kv_index and every CMM view (weight layer slice, KV slot) is in bounds.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

H = 2304
PAGE = 256
SLOTS = 48
LAYERS = 24
FULL_SET = {5, 11, 17, 23}
MODULES = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))
KEYS = ("l", "lm", "g", "gm")
HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "make_inkling2_layered_manifest.py")
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def role_key(app: int) -> str:
    return ("g" if MODULES[app] in FULL_SET else "l") + ("m" if 18 <= app < 42 else "")


def kv_index(app: int) -> int:
    full = MODULES[app] in FULL_SET
    return sum(1 for a in range(app) if (MODULES[a] in FULL_SET) == full)


def io(name, shape, dtype=9, es=None):
    n = 1
    for d in shape:
        n *= d
    if es is None:
        es = {3: 4, 6: 4, 9: 2, 11: 1, 15: 1}[dtype]
    return {"name": name, "bytes": n * es, "dtype": dtype, "shape": list(shape)}


def io_of(desc, name):
    return next((d for d in desc.get("in", []) if d["name"] == name), None)


def out_of(desc, name):
    return next((d for d in desc.get("out", []) if d["name"] == name), None)


def write_role(root, dirname, desc):
    d = os.path.join(root, dirname)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, desc["file"]), "wb") as f:
        f.write(b"stub")
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"format": 1, "model": "inkling2", "context": 2048, "cores": 4,
                   "params": {}, "kernels": {desc["role"]: desc}}, f)
    return d


def synthetic_role(role, ctx=2048, dense=8):
    return {"role": role, "file": role + ".axmodel", "packs": {"dense": dense},
            "members": [], "in": [io("x", [PAGE, H]), io("pos", [PAGE], 6),
                                  io("keys_l", [1024, 8, 128]), io("keys_g", [ctx, 8, 128]),
                                  io("dense", [dense], 15)],
            "out": [io("residual", [PAGE, H]), io("moe_in", [PAGE, H])]}


def post_kernel(rows=PAGE, role="ink_attn_post"):
    return {"role": role, "file": role + ".axmodel", "packs": {"mlp": 8}, "members": [],
            "in": [io("moe", [rows, H]), io("residual", [rows, H]), io("pmconv", [3, H], 3)],
            "out": [io("y", [rows, H]), io("new_pmconv", [3, H], 3)]}


def head_kernel(rows=PAGE, role="ink_head"):
    return {"role": role, "file": role + ".axmodel", "packs": {}, "members": [],
            "in": [io("x", [rows, H]), io("blocks", [8, rows, H])],
            "out": [io("final_hidden", [rows, H]), io("logits", [rows, 200058], 3)]}


def moe_kernel(R, scratch):
    outs = [io("moe_out", [R, H])]
    if scratch:
        outs.append(io("moe_scratch", [4, R + 1, H]))
    return {"role": f"ink_moe_{R}", "file": f"moe{R}.axmodel", "packs": {"experts": 8}, "members": [],
            "in": [io("moe_in", [R, H]), io("layer_id", [1], 6), io("app_id", [1], 6),
                   io("pass_id", [1], 6), io("moe_rows", [1], 6)],
            "out": outs}


def generator_args(out, role_specs, template, moes):
    cmd = [sys.executable, GEN, "--out", out,
           "--spec", "ink_attn_post=" + post_kernel_dir,
           "--spec", "ink_head=" + head_kernel_dir,
           "--attn-template", template,
           "--post", "ink_attn_post", "--head", "ink_head"]
    for key, (role, d) in role_specs.items():
        cmd += ["--spec", f"{role}={d}", "--attn-role", f"{key}={role}"]
    for R, d, _scratch in moes:
        cmd += ["--spec", f"ink_moe_{R}={d}", "--moe", f"ink_moe_{R}"]
    return cmd


def check_synthetic(td):
    global post_kernel_dir, head_kernel_dir
    root = os.path.join(td, "synth")
    os.makedirs(root, exist_ok=True)
    tdir = write_role(root, "tmpl", {"role": "ink_attn", "file": "tmpl.axmodel",
                                     "packs": {"dense": 8 * LAYERS},
                                     "members": [{"name": f"l{u}_dense", "pack": "dense", "param": f"l{u}_dense",
                                                  "kind": "", "layer": u, "offset": u * 8, "bytes": 8,
                                                  "shape": [1, 8]} for u in range(LAYERS)],
                                     "in": [io("x", [PAGE, H]), io("pos", [PAGE], 6),
                                            io("keys_l", [40, 1024, 8, 128]),
                                            io("keys_g", [8, 2048, 8, 128]), io("dense", [24, 8], 15)],
                                     "out": [io("residual", [PAGE, H])]})
    roles = {k: (f"ink_attn_{k}", write_role(root, f"a_{k}", synthetic_role(f"ink_attn_{k}"))) for k in KEYS}
    post_kernel_dir = write_role(root, "post", post_kernel())
    head_kernel_dir = write_role(root, "head", head_kernel())
    moes = [(256, write_role(root, "moe256", moe_kernel(256, False)), False),
            (1024, write_role(root, "moe1024", moe_kernel(1024, True)), True),
            (4096, write_role(root, "moe4096", moe_kernel(4096, True)), True)]
    out = os.path.join(root, "pkg")
    subprocess.run(generator_args(out, roles, tdir, moes), check=True, capture_output=True, text=True)
    man = json.load(open(os.path.join(out, "manifest.json")))
    L = man["layered"]
    assert L["attn_roles"] == {k: f"ink_attn_{k}" for k in KEYS}, L["attn_roles"]
    assert "attn_front" not in L
    for k in KEYS:
        d = man["kernels"][f"ink_attn_{k}"]
        assert d["packs"]["dense"] == 8 * LAYERS, (k, d["packs"])
        assert len(d["members"]) == LAYERS, (k, len(d["members"]))
        assert io_of(d, "dense")["bytes"] * LAYERS == d["packs"]["dense"]
    assert not any(d["name"] == "moe_scratch" for d in man["kernels"]["ink_moe_256"]["out"])
    assert any(d["name"] == "moe_scratch" for d in man["kernels"]["ink_moe_1024"]["out"])
    # A schedule role the manifest cannot select is a hard error, not a fallback.
    bad = dict(roles)
    bad.pop("gm")
    r = subprocess.run(generator_args(os.path.join(root, "bad"), bad, tdir, moes),
                       capture_output=True, text=True)
    assert r.returncode != 0 and "gm" in (r.stdout + r.stderr), (r.returncode, r.stdout, r.stderr)


def check_tiers(td):
    """v2.1: --attn-tier emits an array per key; --spec aliases let same-role builds coexist."""
    root = os.path.join(td, "tiers")
    os.makedirs(root, exist_ok=True)
    tdir = write_role(root, "tmpl", {"role": "ink_attn", "file": "tmpl.axmodel",
                                     "packs": {"dense": 8 * LAYERS},
                                     "members": [{"name": f"l{u}_dense", "pack": "dense", "param": f"l{u}_dense",
                                                  "kind": "", "layer": u, "offset": u * 8, "bytes": 8,
                                                  "shape": [1, 8]} for u in range(LAYERS)],
                                     "in": [io("x", [PAGE, H]), io("pos", [PAGE], 6),
                                            io("keys_l", [40, 1024, 8, 128]),
                                            io("keys_g", [8, 2048, 8, 128]), io("dense", [24, 8], 15)],
                                     "out": [io("residual", [PAGE, H])]})
    post = write_role(root, "post", post_kernel())
    head = write_role(root, "head", head_kernel())
    moes = [(256, write_role(root, "moe256", moe_kernel(256, False)), False),
            (1024, write_role(root, "moe1024", moe_kernel(1024, True)), True)]
    hist_tiers = [256, 1024, 0]
    cmd = [sys.executable, GEN, "--out", os.path.join(root, "pkg"),
           "--spec", "ink_attn_post=" + post, "--spec", "ink_head=" + head,
           "--attn-template", tdir, "--post", "ink_attn_post", "--head", "ink_head"]
    for key in KEYS:
        for hist in hist_tiers:
            desc = synthetic_role(f"ink_attn_{key}")
            desc["file"] = f"ink_attn_{key}_h{hist}.axmodel"  # same role name, distinct artifacts
            d = write_role(root, f"{key}_h{hist}", desc)
            alias = f"ink_attn_{key}_h{hist}"
            cmd += ["--spec", f"{alias}={d}", "--attn-tier", f"{key}={hist}:{alias}"]
    for R, d, _scratch in moes:
        cmd += ["--spec", f"ink_moe_{R}={d}", "--moe", f"ink_moe_{R}"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    man = json.load(open(os.path.join(root, "pkg", "manifest.json")))
    L = man["layered"]
    assert "attn_front" not in L
    for key in KEYS:
        assert L["attn_roles"][key] == [
            {"hist": 256, "role": f"ink_attn_{key}_h256"},
            {"hist": 1024, "role": f"ink_attn_{key}_h1024"},
            {"hist": 0, "role": f"ink_attn_{key}_h0"},
        ], L["attn_roles"][key]
        for hist in hist_tiers:
            role = f"ink_attn_{key}_h{hist}"
            d = man["kernels"][role]
            assert d["role"] == role
            assert d["packs"]["dense"] == 8 * LAYERS
            assert len(d["members"]) == LAYERS
    # Repeating one key+hist is rejected.
    bad = cmd[:-2] + ["--attn-tier", "l=256:ink_attn_l_h256"]
    r = subprocess.run(bad, capture_output=True, text=True)
    assert r.returncode != 0 and "repeats hist" in (r.stdout + r.stderr), (r.returncode, r.stdout, r.stderr)


def check_optional(td):
    """RL6-M: optional post_batch=head1 roles are emitted and shape-checked."""
    root = os.path.join(td, "optional")
    os.makedirs(root, exist_ok=True)
    tdir = write_role(root, "tmpl", {"role": "ink_attn", "file": "tmpl.axmodel",
                                     "packs": {"dense": 8 * LAYERS},
                                     "members": [{"name": f"l{u}_dense", "pack": "dense", "param": f"l{u}_dense",
                                                  "kind": "", "layer": u, "offset": u * 8, "bytes": 8,
                                                  "shape": [1, 8]} for u in range(LAYERS)],
                                     "in": [io("x", [PAGE, H]), io("pos", [PAGE], 6),
                                            io("keys_l", [40, 1024, 8, 128]),
                                            io("keys_g", [8, 2048, 8, 128]), io("dense", [24, 8], 15)],
                                     "out": [io("residual", [PAGE, H])]})
    roles = {k: (f"ink_attn_{k}", write_role(root, f"a_{k}", synthetic_role(f"ink_attn_{k}"))) for k in KEYS}
    post = write_role(root, "post", post_kernel())
    postb = write_role(root, "post4", post_kernel(4 * PAGE, "ink_attn_post_1024"))
    head = write_role(root, "head", head_kernel())
    h1 = write_role(root, "head1", head_kernel(1, "ink_head_1"))
    moes = [(256, write_role(root, "moe256", moe_kernel(256, False)), False),
            (1024, write_role(root, "moe1024", moe_kernel(1024, True)), True),
            (4096, write_role(root, "moe4096", moe_kernel(4096, True)), True)]
    out = os.path.join(root, "pkg")
    cmd = generator_args(out, roles, tdir, moes)
    cmd += ["--spec", "ink_attn_post_1024=" + postb, "--post-batch", "4:ink_attn_post_1024",
            "--spec", "ink_head_1=" + h1, "--head1", "ink_head_1"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    man = json.load(open(os.path.join(out, "manifest.json")))
    L, K = man["layered"], man["kernels"]
    assert L["post_batch"] == {"pages": 4, "role": "ink_attn_post_1024"}, L.get("post_batch")
    assert L["head1"] == "ink_head_1"
    assert "ink_attn_post_1024" in K and "ink_head_1" in K
    assert io_of(K["ink_attn_post_1024"], "moe")["shape"] == [4 * PAGE, H]
    assert io_of(K["ink_head_1"], "x")["shape"] == [1, H]
    # A post role whose rows do not match pages*PAGE is a hard error.
    bad = list(cmd)
    bad[bad.index("--post-batch") + 1] = "2:ink_attn_post"
    r = subprocess.run(bad, capture_output=True, text=True)
    assert r.returncode != 0 and "must be" in (r.stdout + r.stderr), (r.returncode, r.stdout, r.stderr)


def check_real(td):
    p = lambda *a: os.path.join(ROOT, *a)
    attn = {"l": ("ink_attn_l", p("build_layers/v2a/b256/ink_attn_l")),
            "g": ("ink_attn_g", p("build_layers/v2a/b256/ink_attn_g")),
            "lm": ("ink_attn_lm", p("build_layers/v2a/b128m/ink_attn_lm")),
            "gm": ("ink_attn_gm", p("build_layers/v2a/b128m/ink_attn_gm"))}
    template = p("build_layers/ink_attn")
    moes = [(256, p("build_layers/v2/ink_moe_256"), False),
            (1024, p("build_layers/v3/ink_moe_1024"), True),
            (4096, p("build_layers/v3/ink_moe_4096"), True)]
    if not all(os.path.exists(d) for _, d in attn.values()) or not os.path.exists(template):
        print("test-layered-v2: real artifacts absent, synthetic coverage only")
        return
    out = os.path.join(td, "real")
    subprocess.run(generator_args(out, attn, template, moes), check=True, capture_output=True, text=True)
    man = json.load(open(os.path.join(out, "manifest.json")))
    L, K = man["layered"], man["kernels"]
    assert L["attn_roles"] == {k: attn[k][0] for k in KEYS}
    assert man["context"] == 2048
    # Every role layer the schedule can run must have a filled member for each of its weight inputs
    # (layer-0 attn_input_q is the documented all-zero case).  This mirrors the host fill_weights.
    role_layers = {k: sorted({MODULES[a] for a in range(SLOTS) if role_key(a) == k}) for k in KEYS}
    for key, role in L["attn_roles"].items():
        desc = K[role]
        mem = {}
        for m in desc.get("members", []):
            mem.setdefault((m["pack"], m["layer"]), []).append(m)
        for name, full in desc["packs"].items():
            d = io_of(desc, name)
            per = full // LAYERS
            assert d["bytes"] == per, (role, name, d["bytes"], per)
            for u in role_layers[key]:
                if name == "attn_input_q" and u == 0:
                    assert (name, u) not in mem, (role, name, u)
                    continue
                assert (name, u) in mem, (role, name, u)
                for m in mem[(name, u)]:
                    assert m["offset"] == u * per, (role, name, u, m["offset"])
                    assert m["bytes"] <= d["bytes"] and m["offset"] + m["bytes"] <= full
    for app in range(SLOTS):
        key = role_key(app)
        role = L["attn_roles"][key]
        assert role in K, (app, role)
        desc = K[role]
        layer = MODULES[app]
        # Every declared weight pack is exactly 24 single-layer views; the bound view is in bounds.
        for name, full in desc["packs"].items():
            d = io_of(desc, name)
            assert d is not None and d["bytes"] * LAYERS == full, (role, name, d, full)
            assert (layer + 1) * d["bytes"] <= full, (role, name, layer)
        # The active KV bank uses kv_index (not the conv slot); the role's other bank is bound at
        # slot 0 because the kernel does not read it.  Both views must be in bounds.
        kl, kg = io_of(desc, "keys_l"), io_of(desc, "keys_g")
        assert kl and len(kl["shape"]) == 3 and kl["shape"][0] == 1024
        assert kg and len(kg["shape"]) == 3 and kg["shape"][0] == 2048
        full = MODULES[app] in FULL_SET
        ki = kv_index(app)
        li = ki if not full else 0
        gi = ki if full else 0
        assert li < 40 and gi < 8, (app, li, gi)
        assert (li + 1) * kl["bytes"] <= 40 * kl["bytes"]
        assert (gi + 1) * kg["bytes"] <= 8 * kg["bytes"]
    # moe_scratch: absent on v2, present on v3; one alloc covers every variant.
    scratch = {}
    for R in (256, 1024, 4096):
        d = out_of(K[f"ink_moe_{R}"], "moe_scratch")
        scratch[R] = None if d is None else d["bytes"]
    assert scratch[256] is None
    assert scratch[1024] == 4 * (1024 + 1) * H * 2, scratch[1024]
    assert scratch[4096] == 4 * (4096 + 1) * H * 2, scratch[4096]
    assert max(v for v in scratch.values() if v) == scratch[4096]
    # Existing v1.3 package manifest still uses the old single-role form.
    old = p("build_layers/manifest.json")
    if os.path.exists(old):
        o = json.load(open(old))["layered"]
        assert o["attn_front"] == "ink_attn" and "attn_roles" not in o


def main():
    with tempfile.TemporaryDirectory() as td:
        check_synthetic(td)
        check_tiers(td)
        check_real(td)
    print("test-layered-v2: ok (role table, tiers, view bounds, moe_scratch, old manifest)")


if __name__ == "__main__":
    main()

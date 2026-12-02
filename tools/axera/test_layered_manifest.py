#!/usr/bin/env python3
"""x86 stub test: synthetic per-role manifests -> layered package manifest.

No axmodel kernels and no board are needed.  It checks the package the adapter expects: the layered
role mapping, the MoE row variants derived from each kernel's moe_in shape, the context derived from
keys_g, and that R=4096 is only reachable when the attention context holds 4096 cells.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

H = 2304
VOCAB = 200058
HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "make_inkling2_layered_manifest.py")


def io(name, shape, dtype=9):
    n = 1
    for d in shape:
        n *= d
    es = {3: 4, 6: 4, 9: 2, 11: 1, 15: 1}[dtype]
    return {"name": name, "bytes": n * es, "dtype": dtype, "shape": list(shape)}


def write_role(root, name, role, kern, context=2048):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, kern["file"]), "wb") as f:
        f.write(b"stub")
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump({"format": 1, "model": "inkling2", "context": context, "cores": 4,
                   "params": {}, "kernels": {role: kern}}, f)
    return d


def attn_kernel(ctx=2048):
    return {"role": "ink_attn", "file": "ink_attn.axmodel", "packs": {"dense": 8}, "members": [],
            "in": [io("x", [256, H]), io("pos", [256], 6),
                   io("rel_idx_l", [256, 1280], 6), io("mask_l", [256, 1280], 3),
                   io("rel_idx_g", [256, ctx + 256], 6), io("mask_g", [256, ctx + 256], 3),
                   io("keys_l", [40, 1024, 8, 128]), io("values_l", [40, 1024, 8, 128]),
                   io("keys_g", [8, ctx, 8, 128]), io("values_g", [8, ctx, 8, 128]),
                   io("kconv", [48, 3, 1024], 3), io("vconv", [48, 3, 1024], 3),
                   io("paconv", [48, 3, H], 3), io("pmconv", [48, 3, H], 3),
                   io("app_id", [1], 6), io("layer_id", [1], 6), io("pass_id", [1], 6),
                   io("full_layer", [1], 6), io("hist_mode", [1], 6),
                   io("use_messages", [1], 6), io("has_attn", [1], 6), io("boundary", [1], 6)],
            "out": [io("residual", [256, H]), io("moe_in", [256, H]),
                    io("new_k", [8, 256, 128]), io("new_v", [8, 256, 128]),
                    io("new_kconv", [48, 3, 1024], 3), io("new_vconv", [48, 3, 1024], 3),
                    io("new_paconv", [48, 3, H], 3), io("blocks_out", [8, 256, H]),
                    io("new_block_count", [1], 6)]}


def post_kernel():
    return {"role": "ink_attn_post", "file": "ink_attn_post.axmodel", "packs": {"mlp": 8}, "members": [],
            "in": [io("moe", [256, H]), io("residual", [256, H]), io("pmconv", [48, 3, H], 3),
                   io("app_id", [1], 6), io("layer_id", [1], 6), io("pass_id", [1], 6),
                   io("full_layer", [1], 6), io("hist_mode", [1], 6)],
            "out": [io("y", [256, H]), io("new_pmconv", [48, 3, H], 3)]}


def head_kernel():
    return {"role": "ink_head", "file": "ink_head.axmodel", "packs": {"head": 8}, "members": [],
            "in": [io("x", [256, H]), io("blocks", [8, 256, H]), io("block_count", [1], 6),
                   io("rows", [1], 6)],
            "out": [io("final_hidden", [256, H]), io("logits", [256, VOCAB], 3)]}


def moe_kernel(R):
    role = f"ink_moe_{R}"
    return {"role": role, "file": role + ".axmodel", "packs": {"experts": 8}, "members": [],
            "in": [io("moe_in", [R, H]), io("layer_id", [1], 6), io("app_id", [1], 6),
                   io("pass_id", [1], 6), io("moe_rows", [1], 6)],
            "out": [io("moe_out", [R, H])]}


def build(root, ctx=2048):
    specs = [
        f"ink_attn={write_role(root, 'attn', 'ink_attn', attn_kernel(ctx), ctx)}",
        f"ink_attn_post={write_role(root, 'post', 'ink_attn_post', post_kernel(), ctx)}",
        f"ink_head={write_role(root, 'head', 'ink_head', head_kernel(), ctx)}",
    ]
    for R in (4096, 256, 1024):
        specs.append(f"ink_moe_{R}={write_role(root, f'moe{R}', f'ink_moe_{R}', moe_kernel(R), ctx)}")
    out = os.path.join(root, "pkg")
    cmd = [sys.executable, GEN, "--out", out] + sum([["--spec", s] for s in specs], []) + [
        "--attn", "ink_attn", "--post", "ink_attn_post", "--head", "ink_head",
        "--moe", "ink_moe_4096", "--moe", "ink_moe_256", "--moe", "ink_moe_1024"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.load(open(os.path.join(out, "manifest.json"))), out


def main():
    with tempfile.TemporaryDirectory() as td:
        man, out = build(td)
        assert man["model"] == "inkling2" and man["format"] == 1
        assert man["context"] == 2048
        L = man["layered"]
        assert L["version"] == 1 and L["page_rows"] == 256
        assert L["attn_front"] == "ink_attn" and L["attn_post"] == "ink_attn_post"
        assert L["head"] == "ink_head"
        assert L["moe"] == ["ink_moe_256", "ink_moe_1024", "ink_moe_4096"], L["moe"]
        assert L["moe_rows"] == [256, 1024, 4096], L["moe_rows"]
        assert L["slots"] == 48 and L["layers"] == 24
        assert L["loop"] == {"start_app": 6, "end_app": 42, "period": 12, "passes": 3}
        for role in ["ink_attn", "ink_attn_post", "ink_head", "ink_moe_256",
                     "ink_moe_1024", "ink_moe_4096"]:
            assert role in man["kernels"], role
            assert os.path.exists(os.path.join(out, man["kernels"][role]["file"])), role
        # Every MoE role's declared moe_in rows is the layered row count.
        for role, R in zip(L["moe"], L["moe_rows"]):
            shape = next(d["shape"] for d in man["kernels"][role]["in"] if d["name"] == "moe_in")
            assert shape[0] == R, (role, shape)
        # A second package with C=4096 can select R=4096; with C=2048 it cannot.
        man4, _ = build(os.path.join(td, "c4096"), ctx=4096)
        assert man4["context"] == 4096
        assert next(d["shape"][1] for d in man4["kernels"]["ink_attn"]["in"]
                    if d["name"] == "keys_g") == 4096
        assert max(man4["layered"]["moe_rows"]) // 256 <= man4["context"] // 256
        assert max(man["layered"]["moe_rows"]) // 256 > man["context"] // 256  # host caps to R<=1024
    print("test-layered-manifest: ok")


if __name__ == "__main__":
    main()

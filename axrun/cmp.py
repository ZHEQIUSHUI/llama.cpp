#!/usr/bin/env python3
import json
import os
import sys

import numpy as np


def load(path, dtype, shape):
    if dtype == 9:
        u = np.fromfile(path, dtype="<u2").astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape)
    table = {3: "<f4", 6: "<i4", 8: "u1", 11: "u1", 15: "u1"}
    return np.fromfile(path, dtype=table[dtype]).reshape(shape)


here = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
io = json.load(open(os.path.join(here, "io.json")))
meta = json.load(open(os.path.join(here, "ref", "meta.json")))
desc = {d["name"]: d for d in io["outputs"]}
ok = True
for out in meta["outputs"]:
    name = out["name"]
    shape = tuple(out["shape"])
    dtype = int(desc[name]["dtype"])
    ref = load(os.path.join(here, "ref", name + ".bin"), dtype, shape).astype(np.float64)
    path = None
    for candidate in (os.path.join(here, "out_" + name + ".bin"),
                      os.path.join(here, "out", name + ".bin"),
                      os.path.join(here, "in", "out_" + name + ".bin")):
        if os.path.exists(candidate):
            path = candidate
            break
    if path is None:
        print(name, "MISSING")
        ok = False
        continue
    got = load(path, dtype, shape).astype(np.float64)
    a, b = ref.reshape(-1), got.reshape(-1)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    cos = float(a @ b / den) if den else 1.0
    max_abs = float(np.abs(a - b).max()) if a.size else 0.0
    finite = bool(np.isfinite(got).all())
    print("%s: cos=%.7f max_abs=%.6g finite=%s" % (name, cos, max_abs, finite))
    if not finite or cos < 0.999:
        ok = False
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

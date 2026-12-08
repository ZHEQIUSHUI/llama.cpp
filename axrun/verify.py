#!/usr/bin/env python3
import hashlib
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
io = json.load(open(os.path.join(here, "io.json")))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


err = []
model = os.path.join(here, io["axmodel"])
if not os.path.exists(model):
    err.append("missing axmodel")
elif io.get("axmodel_md5") and md5(model) != io["axmodel_md5"]:
    err.append("axmodel md5 mismatch")
for d in io["inputs"]:
    path = os.path.join(here, "in", d["name"] + ".bin")
    got = os.path.getsize(path) if os.path.exists(path) else -1
    if got != int(d["bytes"]):
        err.append("%s %s!=%s" % (d["name"], got, d["bytes"]))
meta_path = os.path.join(here, "ref", "meta.json")
if not os.path.exists(meta_path):
    err.append("missing ref/meta.json")
else:
    meta = json.load(open(meta_path))
    for d in meta["outputs"]:
        path = os.path.join(here, "ref", d["name"] + ".bin")
        got = os.path.getsize(path) if os.path.exists(path) else -1
        if got != int(d["bytes"]):
            err.append("ref/%s %s!=%s" % (d["name"], got, d["bytes"]))
if err:
    print("VERIFY FAIL")
    for e in err[:20]:
        print(" ", e)
    sys.exit(2)
print("package verify OK:", len(io["inputs"]), "inputs",
      len(io["outputs"]), "outputs", io.get("axmodel_md5"))

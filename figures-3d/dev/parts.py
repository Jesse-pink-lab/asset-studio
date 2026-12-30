"""Turns art/build/NAME_parts.npz into a file art/look.py and art/sheet.py can draw: dev/parts.py NAME OUT.npz [skip,skip]"""
import sys, os
import numpy as np
n, out = sys.argv[1:3]; skip = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set(); d = np.load(f"art/build/{n}_parts.npz", allow_pickle=True); keys = sorted({k.split("/")[0] for k in d.files}); o = {}
for k in keys:
    if k in skip: continue
    V, F = d[f"{k}/V"], d[f"{k}/F"]; o[k + "_v"] = V; o[k + "_f"] = F; o[k + "_r"] = float(d[f"{k}/rough"])
    kind = str(d[f"{k}/kind"])
    if kind == "face" and k != "hair": o[k + "_uv"] = d[f"{k}/uv"]; o[k + "_img"] = f"{os.getcwd()}/art/skin/{n}.png"
    elif kind == "eye": o[k + "_uv"] = d[f"{k}/uv"]; o[k + "_img"] = f"{os.getcwd()}/art/refs/iris.png"
    else: o[k + "_c"] = d[f"{k}/cv"] if f"{k}/cv" in d.files else np.tile(d[f"{k}/c"], (len(V), 1))
np.savez(out, **o)

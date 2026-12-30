"""Draws, instances and triangles per render pass for one recorded frame: dev/passes.py FILE.jsonl [frame]"""
import json, sys, collections
want = int(sys.argv[2]) if len(sys.argv) > 2 else 700; k = 0
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    if r.get("type") != "frame": continue
    k += 1
    if k < want: continue
    g = collections.OrderedDict()
    for p in r["record"]["passes"]: q = g.setdefault((p["kind"], p["target"], p["label"], str(p.get("target_px"))), [0, 0, 0, 0]); q[0] += 1; q[1] += p["draws"]; q[2] += p["instances"]; q[3] += p["triangles"]
    for a, b in g.items(): print(f"{b[0]:4d} passes {b[1]:5d} draws {b[2]:7d} inst {b[3] / 1e6:7.2f}M tris  {a}")
    break

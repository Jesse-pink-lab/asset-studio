"""Is every tool in the village the one its movement was fitted to? python dev/tools.py

Hands are fitted to the shapes in assets/models/hand.glb; the game shows the factory's painted version of a tool (assets/models/things/held_NAME.glb) where there
is one. Once the scythe had been made 27 cm longer and the painted one had not, so that the mower swung a blade that never came near the ground.
"""
import json, struct, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]


def read(path):
    raw = open(path, "rb").read(); n = struct.unpack("<I", raw[12:16])[0]; return json.loads(raw[20:20 + n])


def box(g, start):
    lo, hi = np.full(3, 9.0), np.full(3, -9.0); todo = list(start)
    while todo:
        q = g["nodes"][todo.pop()]; todo += q.get("children", [])
        if "mesh" in q and not q.get("name", "").startswith("glow"):
            for p in g["meshes"][q["mesh"]]["primitives"]: a = g["accessors"][p["attributes"]["POSITION"]]; lo, hi = np.minimum(lo, a["min"]), np.maximum(hi, a["max"])
    return np.array([lo, hi])


hand = read(root / "assets/models/hand.glb"); wrong = 0
for f in sorted((root / "assets/models/things").glob("held_*.glb")):
    name = f.stem[5:]; at = [i for i, q in enumerate(hand["nodes"]) if q.get("name") == name]
    if not at: print(f"{name:12} is not in hand.glb"); wrong += 1; continue
    g = read(f); off = np.abs(box(g, g["scenes"][0]["nodes"]) - box(hand, at)).max() * 100; wrong += off > 2; print(f"{name:12} {off:5.1f} cm off" + ("   <-- make it again: python factory/make.py " + f.stem + " --from clay" if off > 2 else ""))
print("every tool fits its movement" if wrong == 0 else f"{wrong} tools do not fit"); sys.exit(wrong > 0)

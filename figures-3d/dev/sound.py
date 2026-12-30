"""Is every figure whole? Skin and clothes there, no face that points at a vertex that does not exist, every movement with its folds.      python dev/sound.py [NAME ...]
(On 28 December a misplaced `else` wrote the skin of whoever wears no wimple as clothes; nothing said so until the engine refused the model.)"""
import json, struct, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; bad = 0
def look(f):
    raw = f.read_bytes(); n = struct.unpack("<I", raw[12:16])[0]; G = json.loads(raw[20:20 + n]); B = raw[28 + n:]; told = []; names = [m.get("name") for m in G["meshes"]]
    if "skin" not in names: told.append("no skin")
    if not any(str(q).startswith("wear") for q in names): told.append("no clothes")
    if len(set(names)) < len(names): told.append("two meshes of one name")
    for m in G["meshes"]:
        for p in m["primitives"]:
            v = G["accessors"][p["attributes"]["POSITION"]]["count"]; a = G["accessors"][p["indices"]]; w = G["bufferViews"][a["bufferView"]]; top = int(np.frombuffer(B, {5121: "u1", 5123: "<u2", 5125: "<u4"}[a["componentType"]], a["count"], w.get("byteOffset", 0) + a.get("byteOffset", 0)).max())
            if top >= v: told.append(f"{m.get('name')} points at vertex {top} of {v}")
            for t in p.get("targets", []):
                if G["accessors"][t["POSITION"]]["count"] != v: told.append(f"{m.get('name')}: folds for other points"); break
    clips = [q["name"] for q in G.get("animations", [])]; folds = [q[5:] for q in names if str(q).startswith("wear_")]; more = [q for q in folds if q not in clips]
    if more: told.append(f"folds without a movement: {more}")
    return names, clips, told
for f in [root / f"assets/models/folk/{n}.glb" for n in sys.argv[1:]] or sorted((root / "assets/models/folk").glob("*.glb")):
    names, clips, told = look(f); bad += bool(told); print(f"{f.stem:14} {len(names):2} meshes, {len(clips)} movements  " + ("; ".join(told) + "   <--" if told else "whole"))
print(f"{bad} figures broken")

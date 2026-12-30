"""Measures the walls of every building between knee and shoulder height, in the building's own frame, and writes src/world/walls.ts.
Run it after a building was baked: third_party/venv/Scripts/python.exe dev/walls.py"""
import json, re, struct
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; ids = [i for i in re.findall(r'\{ id: "(\w+)", x:', (root / "src/world/layout.ts").read_text(encoding="utf-8")) if (root / f"assets/models/{i}.glb").exists() and i not in ("smithy", "barn")]; out = []
for i in ids:
    raw = open(root / f"assets/models/{i}.glb", "rb").read(); n = struct.unpack("<I", raw[12:16])[0]; g = json.loads(raw[20:20 + n]); body = raw[28 + n:]; P, A = [], []
    for q in g["nodes"]:
        if "mesh" not in q or q.get("name", "").split("_")[0] not in ("rubble", "oak", "daub", "timber", "board", "plaster", "stone"): continue
        for p in g["meshes"][q["mesh"]]["primitives"]:
            def acc(k): a = g["accessors"][k]; v = g["bufferViews"][a["bufferView"]]; t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]; c = {"SCALAR": 1, "VEC3": 3}[a["type"]]; return np.frombuffer(body, t, a["count"] * c, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, c)
            V = acc(p["attributes"]["POSITION"]) + np.array(q.get("translation", [0, 0, 0])); F = acc(p["indices"]).reshape(-1, 3); T = V[F]; a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; m = T.mean(1); k = (m[:, 1] > .5) & (m[:, 1] < 1.7); P.append(m[k]); A.append(a[k])
    P, A = np.concatenate(P), np.concatenate(A); box = []
    for ax in (0, 2):      # where a great share of the wall's surface stands: outermost heavy layers on both sides
        h, e = np.histogram(P[:, ax], bins=np.arange(-12, 12.05, .1), weights=A); heavy = np.nonzero(h > .10 * h.max())[0]; box.append((e[heavy[0]], e[heavy[-1] + 1]))
    out.append((i, box)); print(f"{i:12} x {box[0][0]:6.2f} to {box[0][1]:5.2f} ({box[0][1] - box[0][0]:.1f})   z {box[1][0]:6.2f} to {box[1][1]:5.2f} ({box[1][1] - box[1][0]:.1f})")
(root / "src/world/walls.ts").write_text("// Written by dev/walls.py from the baked buildings. Do not edit.\n/** Outer walls in each building's own frame: least x, greatest x, least z, greatest z. */\nexport const footprints: Record<string, number[]> = {\n" + "".join(f"    {i}: [{b[0][0]:.2f}, {b[0][1]:.2f}, {b[1][0]:.2f}, {b[1][1]:.2f}],\n" for i, b in out) + "};\n", encoding="utf-8")

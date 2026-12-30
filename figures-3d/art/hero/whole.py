"""Is the file what the note promises? python art/hero/whole.py FILE.glb [OLD.glb]
Points, faces, weights and pictures in order; the old bones unchanged in name, order, parent and place; belt and lower edge of the tunic on the hips alone; the skirt a plain grid with its place in the second coordinates."""
import json, struct, sys
import numpy as np
TYPE = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}; WIDE = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)
class File:
    def __init__(s, f): raw = open(f, "rb").read(); n = struct.unpack("<I", raw[12:16])[0]; s.g = json.loads(raw[20:20 + n]); s.b = raw[28 + n:]
    def get(s, i):
        a = s.g["accessors"][i]; v = s.g["bufferViews"][a["bufferView"]]; q = np.frombuffer(s.b, TYPE[a["componentType"]], a["count"] * WIDE[a["type"]], v.get("byteOffset", 0) + a.get("byteOffset", 0)); return q.reshape(a["count"], -1) if WIDE[a["type"]] > 1 else q
    def bones(s): j = s.g["skins"][0]["joints"]; up = {c: i for i, q in enumerate(s.g["nodes"]) for c in q.get("children", [])}; return [(s.g["nodes"][i]["name"], s.g["nodes"][up[i]]["name"], np.round(s.g["nodes"][i].get("translation", [0, 0, 0]), 5)) for i in j]
def check(f, old=None):
    F = File(f); g = F.g; told = []; say = lambda ok, t: None if ok else told.append(t); names = [q[0] for q in F.bones()]; mesh = {m["name"]: m["primitives"][0] for m in g["meshes"]}; total = 0
    for k, p in mesh.items():
        a = {q: F.get(i) for q, i in p["attributes"].items()}; n = len(a["POSITION"]); i = F.get(p["indices"]); total += n; say(i.max() < n, f"{k}: a face points at nothing"); say(all(np.isfinite(q.astype(float)).all() for q in a.values()), f"{k}: numbers that are none"); say(abs(np.linalg.norm(a["NORMAL"], axis=1) - 1).max() < .02, f"{k}: normals not of length one ({np.sum(abs(np.linalg.norm(a['NORMAL'], axis=1) - 1) > .02)})"); say(len(p.get("targets", [])) <= 16, f"{k}: more than 16 shapes"); m = g["materials"][p["material"]]; t = m.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}); say(t.get("texCoord", 0) == 0 or "TEXCOORD_1" in a, f"{k}: its colour needs second coordinates")
        if "WEIGHTS_0" not in a: continue      # rides on one bone
        say((a["WEIGHTS_0"].astype(int).sum(1) == 255).all(), f"{k}: weights do not add up"); say(a["JOINTS_0"].max() < len(names), f"{k}: bone that does not exist")
        used = {names[j]: int(a["WEIGHTS_0"][a["JOINTS_0"] == j].astype(int).sum()) for j in np.unique(a["JOINTS_0"][a["WEIGHTS_0"] > 0])}
        if k in ("belt", "buckle"): say(set(used) == {"hips"}, f"{k} also moves with {set(used) - {'hips'}}")
        if k in ("hat", "hat_band", "hair", "scalp"): say(set(used) == {"head"}, f"{k} also moves with {set(used) - {'head'}}")
        if k == "pouch": say(set(used) == {"pouch"}, f"{k} also moves with {set(used) - {'pouch'}}")
        if k == "strap": say(set(used) == {"hips", "strap1", "strap2"}, f"{k} moves with {set(used)}")
        if k == "tunic": low = (a["POSITION"][:, 1] < 1.034) & (np.abs(a["POSITION"][:, 0]) < .25); say(all((a["JOINTS_0"][low][a["WEIGHTS_0"][low] > 0] == names.index("hips")).ravel()), "lower edge of the tunic not on the hips alone")
        if k.startswith("skirt"): u = a["TEXCOORD_1"]; r, c = np.meshgrid(np.arange(37), np.arange(145), indexing="ij"); say(len(u) == 40 * 145 and np.abs(u[: 37 * 145] - np.stack([c.ravel() / 144, r.ravel() / 36], 1)).max() < 1e-5, "skirt is not the grid that was agreed"); say(np.abs(a["POSITION"][: 37 * 145].reshape(37, 145, 3)[:, 0] - a["POSITION"][: 37 * 145].reshape(37, 145, 3)[:, 144]).max() < 1e-6, "column 144 does not repeat column 0")
    if old:
        O = File(old); a, b = O.bones(), F.bones(); say(len(b) >= len(a) and all(x[0] == y[0] and x[1] == y[1] and np.abs(x[2] - y[2]).max() < 2e-4 for x, y in zip(a, b)), "the old bones are not all where they were"); s = lambda q: next(n_["scale"][0] for n_ in q.g["nodes"] if n_.get("name") == "figure"); say(abs(s(O) - s(F)) < 1e-6, "other scale")
        told_new = [q[0] for q in b[len(a):]]; print(f"   {len(a)} old bones unchanged, new at the end: {', '.join(told_new)}" if not told else "")
    print(f"{f}: {len(mesh)} meshes, {total} points, movements: {', '.join(q['name'] for q in g.get('animations', [])) or 'none'}. " + ("whole" if not told else "NOT AS PROMISED: " + "; ".join(told))); return not told
if __name__ == "__main__": sys.exit(0 if check(*sys.argv[1:3]) else 1)

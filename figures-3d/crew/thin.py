"""Thins the Clay model of the harbour's things for the page: assets/crew/pier.glb -> crew/play/assets/pier.glb. No picture coordinates (the page paints them in space); edges stay edges.
usage: python crew/thin.py [error in millimetres]"""
import json, struct, sys
from pathlib import Path
import numpy as np, fast_simplification
here = Path(__file__).resolve().parent; root = here.parent; raw = (root / "assets/crew/pier.glb").read_bytes(); jl = struct.unpack("<I", raw[12:16])[0]; g = json.loads(raw[20:20 + jl]); buf = raw[28 + jl:]
TYPE = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
def read(i): a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]; n = N[a["type"]]; t = TYPE[a["componentType"]]; o = v.get("byteOffset", 0) + a.get("byteOffset", 0); st = v.get("byteStride", 0) or np.dtype(t).itemsize * n; return np.ndarray((a["count"], n), t, buf, o, (st, np.dtype(t).itemsize)).copy()
def mat(n):
    if "matrix" in n: return np.array(n["matrix"]).reshape(4, 4).T
    M = np.eye(4); x, y, z, w = n.get("rotation", [0, 0, 0, 1]); M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(n.get("scale", [1, 1, 1])); M[:3, 3] = n.get("translation", [0, 0, 0]); return M
KEYS = ("boat_", "ring_", "case_", "lamp_", "beacon_", "bollard", "buoy", "wall_"); parts = {}
def walk(i, M, name):
    n = g["nodes"][i]; M = M @ mat(n); nm = n.get("name", ""); name = nm if nm.startswith(KEYS) and not name else name
    if "mesh" in n and name:
        for p in g["meshes"][n["mesh"]]["primitives"]: P = read(p["attributes"]["POSITION"]) @ M[:3, :3].T + M[:3, 3]; I = read(p["indices"]).ravel().astype(np.int64) if "indices" in p else np.arange(len(P)); I = I.reshape(-1, 3); I = I[:, ::-1] if np.linalg.det(M[:3, :3]) < 0 else I; parts.setdefault(name, {"m": p.get("material"), "s": []})["s"].append((P, I))
    for c in n.get("children", []): walk(c, M, name)
for i in g["scenes"][g.get("scene", 0)]["nodes"]: walk(i, np.eye(4), "")
def weld(P, I): q = np.round(P * 2e4).astype(np.int64); _, a, b = np.unique(q, axis=0, return_index=True, return_inverse=True); I = b.ravel()[I]; I = I[(I[:, 0] != I[:, 1]) & (I[:, 1] != I[:, 2]) & (I[:, 0] != I[:, 2])]; return P[a], I
def normals(P, I, crease):
    a, b, c = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]; f = np.cross(b - a, c - a); area = np.linalg.norm(f, axis=1); f = f / np.maximum(area, 1e-20)[:, None]; e = [b - a, c - b, a - c]; L = [np.linalg.norm(k, axis=1) + 1e-12 for k in e]; ang = np.stack([np.arccos(np.clip((e[k] * -e[(k + 2) % 3]).sum(1) / (L[k] * L[(k + 2) % 3]), -1, 1)) for k in range(3)], 1); by = [[] for _ in P]
    for t, tri in enumerate(I):
        for k, v in enumerate(tri): by[v].append((t, k))
    out = np.zeros((len(I), 3, 3)); C = np.cos(np.radians(crease))
    for v, lst in enumerate(by):
        t = np.array([q[0] for q in lst], int); k = np.array([q[1] for q in lst], int)
        if not len(t): continue
        F = f[t]; near = (F @ F.T) > C; n = near @ (F * ang[t, k][:, None]); out[t, k] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return out
def split(P, I, longest):
    """Edges longer than this get a point in their middle, again and again: the page works out the light of the sky for every point, and long faces would smear it."""
    P = list(map(tuple, P)); I = [tuple(t) for t in I]
    for _ in range(8):
        mid, out, more = {}, [], False; Q = np.array(P)
        def half(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid: mid[k] = len(P); P.append(tuple((Q[a] + Q[b]) / 2))
            return mid[k]
        for t in I:
            L = [np.linalg.norm(Q[t[k]] - Q[t[(k + 1) % 3]]) for k in range(3)]; k = int(np.argmax(L))
            if L[k] <= longest: out.append(t); continue
            a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]; m = half(a, b); out += [(a, m, c), (m, b, c)]; more = True
        I = out
        if not more: break
    return np.array(P), np.array(I, dtype=np.int64)
LONG = {"beacon_white": .16, "beacon_band": .16, "lamp_post": .35, "ring_post": .25, "boat_tube": .22, "boat_hull": .3, "boat_floor": .3, "boat_box": .2, "case_box": .2}
err = float(sys.argv[1]) if len(sys.argv) > 1 else .6; blob = bytearray(); views, acc, nodes, meshes, mats = [], [], [], [], []; total = [0, 0]
def put(a, comp, kind, target, norm=False, ends=False, stride=0):
    global blob; blob += b"\0" * (-len(blob) % 4); views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target, **({"byteStride": stride} if stride else {})}); blob += a.tobytes(); d = {"bufferView": len(views) - 1, "componentType": comp, "count": len(a), "type": kind, **({"normalized": True} if norm else {})}
    if ends: d["min"], d["max"] = a.min(0).tolist(), a.max(0).tolist()
    acc.append(d); return len(acc) - 1
FINE = {"beacon_white": .8, "beacon_band": .8, "beacon_glass": .12, "buoy": .4, "boat_tube": .7, "boat_hull": 1.0, "boat_seam": .7, "boat_trim": 1.6, "boat_patch": 1.2, "boat_line": 1.0, "boat_steel": .8, "boat_dark": 1.0, "boat_box": .9, "boat_black": .9, "lamp_post": .7}
for name, d in parts.items():
    Pn, In = [], []; base = 0
    for P, I in d["s"]:
        P, I = weld(P, I); total[0] += len(I); e = FINE.get(name, err) / 1000; size = np.ptp(P, 0).max(); lo, hi = 0.0, 1.0; best = (P, I)
        # as few triangles as possible without leaving the shape by more than e
        for r in (.5, .7, .8, .87, .92, .95, .97):
            if len(I) * (1 - r) < 24: break
            q, k = fast_simplification.simplify(P.astype(np.float32), I.astype(np.int32), target_reduction=r, agg=3)
            if len(k) < 12: break
            from scipy.spatial import cKDTree; s = q[k]; w = np.random.default_rng(1).dirichlet((1, 1, 1), 3); probe = np.concatenate([(s * w[j][None, :, None]).sum(1) for j in range(3)]); a = P[I]; dense = np.concatenate([P, a.mean(1), (a[:, 0] + a[:, 1]) / 2, (a[:, 1] + a[:, 2]) / 2, (a[:, 2] + a[:, 0]) / 2]); dist = cKDTree(dense).query(probe)[0]; edge = np.linalg.norm(a[:, 0] - a[:, 1], axis=1); step = np.percentile(edge, 60) * .5; back = cKDTree(np.concatenate([probe, q])).query(P)[0]; bb = np.abs(np.r_[q.min(0) - P.min(0), q.max(0) - P.max(0)]).max(); n0 = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); vol = lambda t: (t[:, 0] * np.cross(t[:, 1], t[:, 2])).sum() / 6; area = np.linalg.norm(n0, axis=1).sum() / 2; dv = abs(vol(s) - vol(a)) / max(area, 1e-9)
            if bb > e * 1.6 or dv > e * .5: break
            best = (q.astype(np.float64), k.astype(np.int64))
        P, I = best; P, I = weld(P, I); P, I = split(P, I, LONG[name]) if name in LONG else (P, I); Pn.append(P); In.append(I + base); base += len(P)
    P, I = np.concatenate(Pn), np.concatenate(In); nn = normals(P, I, 50); total[1] += len(I); V = P[I].reshape(-1, 3); Q = np.round(nn.reshape(-1, 3) * 127).astype(np.int8); key = np.concatenate([np.round(V * 1e5).astype(np.int64), Q], 1); _, a, b = np.unique(key, axis=0, return_index=True, return_inverse=True); V, Q, J = V[a].astype(np.float32), Q[a], b.ravel(); q4 = np.zeros((len(Q), 4), np.int8); q4[:, :3] = Q
    m = g["materials"][d["m"]] if d["m"] is not None else {}; pb = m.get("pbrMetallicRoughness", {}); mats.append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": pb.get("baseColorFactor", [1, 1, 1, 1]), "roughnessFactor": pb.get("roughnessFactor", 1), "metallicFactor": pb.get("metallicFactor", 1)}})
    at = {"POSITION": put(V, 5126, "VEC3", 34962, ends=True), "NORMAL": put(q4, 5120, "VEC3", 34962, True, stride=4)}; ix = J.astype(np.uint16 if len(V) < 65536 else np.uint32); meshes.append({"name": name, "primitives": [{"attributes": at, "indices": put(ix[:, None] if False else ix, 5123 if len(V) < 65536 else 5125, "SCALAR", 34963), "material": len(mats) - 1}]}); nodes.append({"name": name, "mesh": len(meshes) - 1}); print(f"{name:16s} {sum(len(i) for _, i in d['s']):7d} -> {len(I):6d} triangles, {len(V):6d} points")
o = {"asset": {"version": "2.0"}, "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"], "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "materials": mats, "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(blob) + (-len(blob) % 4)}]}; blob += b"\0" * (-len(blob) % 4); j = json.dumps(o, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
(here / "play/assets/pier.glb").write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(blob)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)); print("together", total[0], "->", total[1], "triangles,", round((28 + len(j) + len(blob)) / 1e6, 2), "MB")

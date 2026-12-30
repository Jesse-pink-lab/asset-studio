"""Lays straps round the cart horse: cuts its body where girth, back strap, noseband and headstall lie and writes the outlines, a finger's breadth of
air added, to models/lib/harness.json for models/moving.ts. Run again when the horse was made anew."""
import json, struct
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
root = Path(__file__).resolve().parents[1]; raw = open(root / "assets/models/beasts/horse.glb", "rb").read(); n = struct.unpack("<I", raw[12:16])[0]; g = json.loads(raw[20:20 + n]); body = raw[28 + n:]; N = g["nodes"]; par = {c: i for i, q in enumerate(N) for c in q.get("children", [])}
def acc(i): a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]; t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]; k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]; return np.frombuffer(body, t, a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
def joint(name):
    i, p = next(i for i, q in enumerate(N) if q.get("name") == name), np.zeros(3)
    while i is not None: p, i = p + np.array(N[i].get("translation", [0, 0, 0])), par.get(i)
    return p
m = g["meshes"][0]["primitives"][0]; V = acc(m["attributes"]["POSITION"]).astype(float); F = acc(m["indices"]).reshape(-1, 3)
def loop(o, normal, keep, bone, air, count=44):
    o, w = np.array(o, float), np.array(normal, float); w /= np.linalg.norm(w); d = (V - o) @ w; P = []
    for a, b in ((0, 1), (1, 2), (2, 0)): p, q = F[:, a], F[:, b]; k = d[p] * d[q] < 0; t = (d[p[k]] / (d[p[k]] - d[q[k]]))[:, None]; P.append(V[p[k]] + (V[q[k]] - V[p[k]]) * t)
    P = np.concatenate(P); P = P[keep(P)]; u = np.array([1.0, 0, 0]); v = np.cross(w, u); Q = np.stack([(P - o) @ u, (P - o) @ v], 1); H = Q[ConvexHull(Q).vertices]; c = H.mean(0); a = np.arctan2(H[:, 1] - c[1], H[:, 0] - c[0]); k = np.argsort(a); r = np.linalg.norm(H - c, axis=1)[k]; a = a[k]; H = H[k]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[H, H[:1]], axis=0), axis=1))]; e = np.linspace(0, s[-1], count, endpoint=False); R = np.stack([np.interp(e, s, np.r_[H[:, j], H[0, j]]) for j in (0, 1)], 1)
    for _ in range(2): R = .25 * np.roll(R, 1, 0) + .5 * R + .25 * np.roll(R, -1, 0)
    out = R - c; R = R + out / np.linalg.norm(out, axis=1, keepdims=True) * air; W = o + R[:, :1] * u + R[:, 1:] * v; return dict(bone=bone, normal=w.round(4).tolist(), points=(W - joint(bone)).round(4).tolist())
trunk = lambda P: (np.abs(P[:, 0]) < .36) & (P[:, 1] > .72); head = lambda P: (P[:, 1] > 1.12) & (P[:, 2] > .85); out = dict(girth=loop((0, 1.1, .13), (0, 0, 1), trunk, "chest", .010), pad=loop((0, 1.1, -.28), (0, 0, 1), trunk, "body", .010), noseband=loop((0, 1.44, 1.215), (0, -.88, .47), head, "head", .006, 28), headstall=loop((0, 1.64, 1.04), (0, .42, .91), head, "head", .006, 32))
(root / "models/lib/harness.json").write_text(json.dumps(out)); print({k: (np.ptp(np.array(v["points"]), 0).round(3).tolist(), v["bone"]) for k, v in out.items()}, "withers", joint("withers").tolist())

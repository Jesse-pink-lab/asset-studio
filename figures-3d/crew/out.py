"""Writes model files: art/glb.py with tangents, pictures and simple node files on top."""
import sys, json, struct; from pathlib import Path; import numpy as np
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
from glb import Glb
class File(Glb):
    def points(self, m):
        at, f = super().points(m)
        if "T" in m: at["TANGENT"] = self.put(m["T"].astype(np.float32), 34962)
        if "more" in m:
            for k, a in m["more"].items(): at[k] = self.put(a.astype(np.float32), 34962)
        return at, f
def normals(V, F, weld=True):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); at = np.unique(np.round(V * 1e6).astype(np.int64), axis=0, return_inverse=True)[1].ravel() if weld else np.arange(len(V)); N = np.stack([np.bincount(at[F].ravel(), np.repeat(n[:, k], 3), at.max() + 1) for k in range(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-20; return N[at]
def corners(V, F, uvF, *more):
    """Points that have several places in the picture are split. uvF: [faces, 3, 2]. Returns points' source numbers, faces, uv."""
    key = np.concatenate([F.reshape(-1, 1).astype(np.int64), np.round(uvF.reshape(-1, 2) * 1e6).astype(np.int64)], 1); u, i, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); return u[:, 0], inv.reshape(-1, 3), uvF.reshape(-1, 2)[i]
def tangents(V, N, uv, F):
    """The direction in which the picture runs to the right, for every point, and on which side its up lies."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; p, q, r = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]; e1, e2, d1, d2 = b - a, c - a, q - p, r - p; det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; k = np.where(np.abs(det) > 1e-14, 1 / np.where(np.abs(det) > 1e-14, det, 1), 0)[:, None]; t = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * k; s = (e2 * d1[:, :1] - e1 * d2[:, :1]) * k; ar = np.linalg.norm(np.cross(e1, e2), axis=1, keepdims=True); t = t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-20) * ar; s = s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-20) * ar
    T = np.stack([np.bincount(F.ravel(), np.repeat(t[:, k_], 3), len(V)) for k_ in range(3)], 1); S = np.stack([np.bincount(F.ravel(), np.repeat(s[:, k_], 3), len(V)) for k_ in range(3)], 1); T = T - N * (T * N).sum(1, keepdims=True); ln = np.linalg.norm(T, axis=1, keepdims=True); alt = np.cross(N, [0, 1, .01]); T = np.where(ln > 1e-12, T / (ln + 1e-20), alt / (np.linalg.norm(alt, axis=1, keepdims=True) + 1e-20)); w = np.where((np.cross(N, T) * S).sum(1) < 0, -1.0, 1.0); return np.c_[T, w]
def plain(path, meshes, pictures=None):
    """A file for looking at, without bones. meshes: dicts V F N uv [c T]; colour: [r g b] or picture: name, rough, metal, normal: name. pictures: {name: file}."""
    g = File(); mats, ms, nodes = [], [], []; pictures = pictures or {}; names = list(pictures)
    for m in meshes:
        p = dict(roughnessFactor=float(m.get("rough", .8)), metallicFactor=float(m.get("metal", 0))); mat = dict(name=m["name"], pbrMetallicRoughness=p, doubleSided=bool(m.get("both", False)))
        if "picture" in m: p["baseColorTexture"] = dict(index=names.index(m["picture"]))
        else: p["baseColorFactor"] = [*[float(q) for q in m.get("colour", (.8, .8, .8))], 1.0]
        if "normal" in m: mat["normalTexture"] = dict(index=names.index(m["normal"]))
        if "orm" in m: p["metallicRoughnessTexture"] = dict(index=names.index(m["orm"])); p["roughnessFactor"] = 1.0
        mats.append(mat); q = {k: m[k] for k in ("V", "F", "c", "T", "uv1") if k in m}; q["N"] = m.get("N") if m.get("N") is not None else normals(m["V"], m["F"]); q["uv"] = m.get("uv", np.zeros((len(m["V"]), 2))); q.update(name=m["name"], material=len(mats) - 1); ms.append(g.mesh(q)); nodes.append(dict(name=m["name"], mesh=len(ms) - 1))
    j = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=nodes, meshes=ms, materials=mats)
    if names:
        j["samplers"] = [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)]; j["textures"] = [dict(sampler=0, source=i) for i in range(len(names))]; j["images"] = []
        for n in names: d = open(pictures[n], "rb").read(); g.bin += b"\0" * (-len(g.bin) % 4); g.views.append(dict(buffer=0, byteOffset=len(g.bin), byteLength=len(d))); g.bin += d; j["images"].append(dict(bufferView=len(g.views) - 1, mimeType="image/png" if d[:4] == b"\x89PNG" else "image/jpeg"))
    g.bin += b"\0" * (-len(g.bin) % 4); j.update(accessors=g.acc, bufferViews=g.views, buffers=[dict(byteLength=len(g.bin))]); t = json.dumps(j, separators=(",", ":")).encode(); t += b" " * (-len(t) % 4)
    with open(path, "wb") as f: f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(t) + len(g.bin)) + struct.pack("<II", len(t), 0x4E4F534A) + t + struct.pack("<II", len(g.bin), 0x004E4942) + bytes(g.bin))

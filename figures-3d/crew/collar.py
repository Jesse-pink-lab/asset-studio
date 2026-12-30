"""Which points of his skin the hoodie covers while he stands at rest. Used by visage.py (they move with the cloth) and by play/tools/collarcheck.mjs (they must never be seen).

python crew/collar.py        -> crew/build/collar.json: for every point of the mesh "skin" in play/assets/rescuer.glb how far it lies from the nearest skin that can be seen, in millimetres (0: can be seen)
"""
import sys, json, struct; from pathlib import Path; import numpy as np, trimesh
from scipy.spatial import cKDTree
here = Path(__file__).resolve().parent
def sphere(n): i = np.arange(n) + .5; p = np.arccos(1 - 2 * i / n); t = np.pi * (1 + 5 ** .5) * i; return np.stack([np.cos(t) * np.sin(p), np.cos(p), np.sin(t) * np.sin(p)], 1)
def cloth():
    """Hood and vest as the page draws them."""
    h, v = np.load(here / "build/hood_low.npz") if (here / "build/hood_low.npz").exists() else np.load(here / "build/hoodie_low.npz"), np.load(here / "build/vest_low.npz"); return (h["hood/V"].astype(float), h["hood/F"].astype(int)), (v["vest/V"].astype(float), v["vest/F"].astype(int))
def buried(V, F, top=1.60, rays=260):
    """Distance from every point of the skin (V, F) to the nearest point that can be seen past cloth and skin; 0 for those and for all above `top`."""
    parts = [*cloth(), (V, F)]; o = np.cumsum([0] + [len(p[0]) for p in parts]); r = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] + k for p, k in zip(parts, o)]), process=False))
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    used = np.zeros(len(V), bool); used[F] = True; i = np.nonzero(used & (V[:, 1] < top))[0]; seen = np.zeros(len(i), bool)
    for d in sphere(rays):
        k = np.nonzero(~seen & (N[i] @ d > .05))[0]
        if len(k): seen[k] = ~r.intersects_any(V[i][k] + N[i][k] * .0006, np.repeat(d[None], len(k), 0))
    free = used & (V[:, 1] >= top); free[i[seen]] = True; far = np.zeros(len(V)); far[i] = cKDTree(V[free]).query(V[i])[0]; far[free] = 0; return far
def shoulder(V):
    """Points of the skin that lie outside the hoodie's collar band: seen from there, the band stands before the axis of the neck. In life they are under cloth."""
    (hv, hf), _ = cloth(); r = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(hv, hf, process=False)); i = np.nonzero((V[:, 1] < 1.60) & (V[:, 1] > 1.40))[0]; P = V[i]; s = np.zeros(len(i), bool)
    for up in np.radians([0, 20, 40, 55]):
        a = np.stack([0 * P[:, 0], P[:, 1], np.interp(P[:, 1], [1.46, 1.56], [-.020, -.004])], 1) - P; a[:, 1] = 0; l = np.linalg.norm(a, axis=1); d = a / l[:, None] * np.cos(up); d[:, 1] = np.sin(up); loc, ri, _ = r.intersects_location(P + d * .0008, d, multiple_hits=False); s[ri[np.linalg.norm(loc - P[ri], axis=1) < l[ri] / np.cos(up)]] = True
    out = np.zeros(len(V), bool); out[i] = s; return out
def ends(V, F, BV, BT):
    """Points of the vest that stand inside the hood: they and everything within 19 mm of them are hidden by hood and body, or can only be seen by looking down between collar and hood."""
    (hv, hf), (vv, vf) = cloth(); parts = [(hv, hf), (vv, vf), (BV, BT)]; o = np.cumsum([0] + [len(p[0]) for p in parts]); r = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] + k for p, k in zip(parts, o)]), process=False)); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    i = np.nonzero(V[:, 1] > 1.44)[0]; free = np.zeros(len(i))
    for d in sphere(300): k = np.nonzero(N[i] @ d > .02)[0]; free[k] += ~r.intersects_any(V[i][k] + N[i][k] * .0005, np.repeat(d[None], len(k), 0))
    # what can be seen only by looking down between collar band and hood is an island: it does not hang together with the outside of the vest
    import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components; ok = np.zeros(len(V), bool); ok[i[free > 2]] = True; ok[V[:, 1] <= 1.44] = True; one = np.unique(V.round(5), axis=0, return_inverse=True)[1].ravel(); lit = np.zeros(one.max() + 1, bool); np.logical_or.at(lit, one, ok); e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = one[e]; e = e[lit[e].all(1)]; part = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(lit), len(lit))), directed=False)[1]; low = np.unique(part[one[V[:, 1] <= 1.44]]); ok &= np.isin(part[one], low)
    far = np.zeros(len(V)); far[i] = cKDTree(V[ok]).query(V[i])[0]; return (far > .019) & (V[:, 1] > 1.525) & (np.abs(V[:, 0]) < .115) & (V[:, 2] > .025)      # only the two front ends: at the back one can look under the hanging hood
def glb(path, name):
    b = Path(path).read_bytes(); n = struct.unpack("<I", b[12:16])[0]; j = json.loads(b[20:20 + n]); off = 28 + n
    def acc(i): a = j["accessors"][i]; v = j["bufferViews"][a["bufferView"]]; t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]; k = {"SCALAR": 1, "VEC3": 3}[a["type"]]; return np.frombuffer(b, t, count=a["count"] * k, offset=off + v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
    p = next(m for m in j["meshes"] if m["name"] == name)["primitives"][0]; return acc(p["attributes"]["POSITION"]).astype(float), acc(p["indices"]).reshape(-1, 3).astype(int)
if __name__ == "__main__":
    V, F = glb(here / "play/assets/rescuer.glb", "skin"); _, first, inv = np.unique(V.round(6), axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); far = buried(V[first], inv[F])[inv]; (here / "build/collar.json").write_text(json.dumps((far * 1000).round(1).tolist())); low = V[:, 1] < 1.60; print(f"skin below {1.60} m: {low.sum()} points, {(far > 0).sum()} covered at rest, deepest {far.max() * 1000:.0f} mm from anything seen")

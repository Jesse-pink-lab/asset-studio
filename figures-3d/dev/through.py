"""Does a tool go through the one who carries it?      third_party/venv/Scripts/python.exe dev/through.py [NAME@JOB ...]

For every movement with something in the hands: how deep points of the tool lie inside the body, and how long a piece of its middle line runs inside cap, hood, hat or
clothes, in the worst picture. What lies within a hand's breadth of the hands does not count: there it is held.
"""
import json, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "art"), str(root / "art/motion")]
import trimesh
import rig as rg, dress
from rig import NAMES, IX
from body import GB, TRI
from wardrobe import tucked_up
SHIFT = float(__import__('os').environ.get('SHIFT', 0))      # to test the check itself: moves every tool so many metres to the figure's right
HELD = {"smith@hammer": ("hammer", "tongs2"), "miller@haul": ("sack",), "carter@chop": ("axe", "log"), "maid@browse": ("basket", "apple"), "boy@lute": ("lute",), "farmer2@tell": ("mug",), "carter@drink": ("mug",), "carter2@drink": ("mug",), "farmer3@drink": ("mug",), "woman@sweep": ("besom",), "dairywoman@churn": ("dash",), "goodwife@hoe": ("hoe",), "woman3@hoe": ("hoe",), "farmer@fish": ("rod",), "goodwife2@wash": ("wetlinen",), "woman2@basket": ("basket",), "woman2@basket_rest": ("basket",), "maid@tray": ("loaves",), "maid@tray_rest": ("loaves",), "farmer3@lean": ("crook",), "farmer@scythe": ("scythe",), "farmer@shoulder": ("scythe",), "farmer2@scythe": ("scythe",), "farmer2@shoulder": ("scythe",)}
raw = (root / "assets/models/hand.glb").read_bytes(); n = struct.unpack("<I", raw[12:16])[0]; G = json.loads(raw[20:20 + n]); BIN = raw[28 + n:]
def points(name):
    """The points of one tool in its own frame, of the version the game shows (src/life/gear.ts): the factory's where there is one."""
    for f in (root / f"assets/models/things/held_{name}.glb", root / f"assets/models/things/{name}.glb"):
        if f.exists(): q = trimesh.load(f, process=False); q = q.to_geometry() if hasattr(q, "to_geometry") else q.dump(concatenate=True) if hasattr(q, "dump") else q; return np.asarray(q.vertices, float)
    out = []
    def walk(i, M):
        q = G["nodes"][i]; T = np.eye(4)
        if "matrix" in q: T = np.array(q["matrix"], float).reshape(4, 4).T
        else:
            x, y, z, w = q.get("rotation", [0, 0, 0, 1]); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); T[:3, :3] = R * q.get("scale", [1, 1, 1]); T[:3, 3] = q.get("translation", [0, 0, 0])
        M = M @ T
        if "mesh" in q and not q.get("name", "").startswith("glow"):
            for p in G["meshes"][q["mesh"]]["primitives"]: a = G["accessors"][p["attributes"]["POSITION"]]; v = G["bufferViews"][a["bufferView"]]; o = v.get("byteOffset", 0) + a.get("byteOffset", 0); st = v.get("byteStride", 12); V = np.stack([np.frombuffer(BIN, "<f4", 3, o + k * st) for k in range(a["count"])]) if st != 12 else np.frombuffer(BIN, "<f4", a["count"] * 3, o).reshape(-1, 3); out.append(V @ M[:3, :3].T + M[:3, 3])
        for c in q.get("children", []): walk(c, M)
    i = next(k for k, q in enumerate(G["nodes"]) if q.get("name") == name); top = dict(G["nodes"][i]); [top.pop(k, None) for k in ("translation", "rotation", "scale", "matrix")]; keep = G["nodes"][i]; G["nodes"][i] = top; walk(i, np.eye(4)); G["nodes"][i] = keep; return np.concatenate(out)
def spine(V, k=28):
    """Its middle line, end to end, for anything long and thin."""
    c = V.mean(0); a = np.linalg.svd(V - c, full_matrices=False)[2][0]; t = (V - c) @ a; e = np.linspace(t.min(), t.max(), k + 1); return np.array([V[(t >= e[i] - 1e-6) & (t <= e[i + 1] + 1e-6)].mean(0) if ((t >= e[i]) & (t <= e[i + 1])).any() else c + a * (e[i] + e[i + 1]) / 2 for i in range(k)]), np.ptp(t), np.percentile(np.linalg.norm(V - c - np.outer(t, a), axis=1), 60)
def look(key):
    who, job = key.split("@"); f = root / f"art/build/clips/{who}@{job}.npz"
    if not f.exists(): return None
    c = np.load(f); R, P = c["R"].astype(float), c["P"].astype(float); r = rg.Rig(who); S = r.scale; J = r.J; d = dict(np.load(root / f"art/build/{who}_mesh.npz")); d["wear_V"], d["wear_N"] = tucked_up(who, d); keys = [str(k) for k in d["wear_keys"]]; cf = root / f"art/build/cloth/{who}.npz"; cl = np.load(cf) if cf.exists() else None
    if cl is not None and {"wimple", "veil"} <= set(keys): cl = dress.Pinned(d, J, cl)
    Jw, Ww = (cl["J"], cl["W"].astype(float)) if cl is not None and "J" in cl.files else (d["wear_J"], d["wear_W"].astype(float)); sim = cl is not None and f"shapes_{job}" in cl.files; base = d["wear_V"].astype(float) + (cl["lift"] if sim and "lift" in cl.files else 0); Sh = cl[f"shapes_{job}"].astype(float) if sim else None; Q = cl[f"w_{job}"].astype(float) if sim else None
    upper = np.isin(d["wear_pid"], [keys.index(k) for k in keys if k in ("cowl", "veil", "wimple", "coif", "hat", "main", "apron")]); Fw = d["wear_F"][upper[d["wear_F"]].all(1)]; skin = GB["skin"]; Fb = TRI[skin[TRI].all(1)]; FW = rg.FW; jb = np.argsort(-FW, 1)[:, :4]; wb = np.take_along_axis(FW, jb, 1); wb = wb / wb.sum(1, keepdims=True); hands = [i for i, q in enumerate(NAMES) if q.startswith(("hand", "thumb", "index", "middle", "ring", "pinky"))]; res = []
    for which, tool in zip(("propA", "propB"), HELD[key]):
        if f"{which}_R" not in c.files: continue
        V = points(tool) / S; V = V[np.random.default_rng(1).choice(len(V), min(len(V), 700), replace=False)]; line, long, thick = spine(points(tool) / S); worst = (0, 0, ""); run = (0, 0, ""); T = len(R)
        for t in range(0, T, max(1, T // 40)):
            M = np.concatenate([R[t], (P[t] - np.einsum("bij,bj->bi", R[t], J))[..., None]], 2); pose = lambda X, j, w: (lambda A: np.einsum("vij,vj->vi", A[:, :, :3], X) + A[:, :, 3])(np.einsum("vk,vkij->vij", w, M[j])); Rt, tt = c[f"{which}_R"][t].astype(float), c[f"{which}_t"][t].astype(float) - [SHIFT / S, 0, 0]; X = V @ Rt.T + tt; L = line @ Rt.T + tt; H = P[t][hands]; free = lambda X: np.min(np.linalg.norm(X[:, None] - H[None], axis=2), 1) > .095 / S
            B = pose(r.V.astype(float), jb, wb); near = free(X) & (np.abs(X - B.mean(0)) < 1.2).all(1)
            if near.any():
                m = trimesh.Trimesh(B, Fb, process=False); q = trimesh.ray.ray_pyembree.RayMeshIntersector(m); odd = np.ones(int(near.sum()), bool)
                # Three lines of sight have to agree: the body has openings (mouth, eyes), and a line through one of them counts wrongly.
                for way in ((.21, .93, .30), (-.55, .20, -.81), (.80, -.35, .48)): D = np.tile(np.array(way) / np.linalg.norm(way), (len(odd), 1)); loc, ir, _ = q.intersects_location(X[near], D, multiple_hits=True); odd &= np.bincount(ir, minlength=len(odd)) % 2 == 1
                if odd.any():
                    from scipy.spatial import cKDTree
                    dist, j = cKDTree(B[skin]).query(X[near][odd]); deep = dist.max() * S * 100
                    if deep > worst[0]: worst = (deep, t / float(c["fps"]), NAMES[jb[np.nonzero(skin)[0][j[dist.argmax()]], 0]])
            if long * S > .5 and thick * S < .2:
                C = pose(base + (np.tensordot(Q[t], Sh, 1) if sim else 0), Jw, Ww / 255); m = trimesh.Trimesh(C, Fw, process=False); q = trimesh.ray.ray_pyembree.RayMeshIntersector(m); a, b = L[:-1], L[1:]; u = b - a; ln = np.linalg.norm(u, axis=1); loc, ir, it = q.intersects_location(a, u / (ln[:, None] + 1e-12), multiple_hits=True)
                if len(loc):
                    way = np.r_[0, np.cumsum(ln)]; s = way[ir] + np.linalg.norm(loc - a[ir], axis=1); ok = np.linalg.norm(loc - a[ir], axis=1) <= ln[ir]; ok &= free(loc); s, tri = s[ok], it[ok]
                    if len(s): o = np.argsort(s); s, tri = s[o], tri[o]; inside = max((s[-1] - s[0]) * S * 100, .1); piece = keys[d["wear_pid"][Fw[tri[0]][0]]] + " and " + keys[d["wear_pid"][Fw[tri[-1]][0]]]; run = max(run, (inside, t / float(c["fps"]), piece))
        res.append((key, tool, worst, run))
    return res
if __name__ == "__main__":
    t0 = time.time(); todo = sys.argv[1:] or list(HELD); bad = 0
    with ThreadPoolExecutor(3) as pool:
        for out in pool.map(look, todo):
            for key, tool, w, r in out or []: wrong = w[0] > 1.5 or r[0] > 4 or r[2].startswith("hat"); bad += wrong; print(f"{key:20} {tool:9} inside the body {w[0]:4.1f} cm" + (f" ({w[2]}, {w[1]:.1f} s)" if w[0] > .1 else "") + f"; middle line runs through clothes for {r[0]:4.1f} cm" + (f" ({r[2]}, {r[1]:.1f} s)" if r[0] else "") + ("   <--" if wrong else ""), flush=True)
    print(f"{bad} go through somebody; {time.time() - t0:.0f} s")

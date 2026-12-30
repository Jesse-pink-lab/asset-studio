"""What a thing weighs, how it stands and falls, and how it meets the world.

body     weight, balance point, the simplest shape that stands for it in collisions, whether it floats or breaks
"""
import subprocess, sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
sys.path.insert(0, str(Path(__file__).resolve().parent))
from studio import root, slim

def solid(V, F):
    """Volume and balance point of a closed solid."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; v = np.einsum("nc,nc->n", a, np.cross(b, c)) / 6; t = v.sum(); return float(t), ((a + b + c) / 4 * v[:, None]).sum(0) / t
def shapes(V):
    """Box, upright drum, lying drum and ball round the points, each with its own volume."""
    lo, hi = V.min(0), V.max(0); mid, half = (lo + hi) / 2, (hi - lo) / 2; r = np.percentile(np.hypot(V[:, 0] - mid[0], V[:, 2] - mid[2]), 99.5); out = {"box": (8 * half.prod(), dict(kind="box", at=mid, half=half)), "drum": (np.pi * r * r * 2 * half[1], dict(kind="drum", at=mid, half=np.array([r, half[1], r])))}
    b = np.linalg.norm(V - mid, axis=1).max(); out["ball"] = (4 / 3 * np.pi * b ** 3, dict(kind="ball", at=mid, half=np.array([b] * 3))); return out
def corners(p, most=28):
    """The bulging hull of some points with few corners, chosen evenly over all directions."""
    p = p[ConvexHull(p).vertices]
    if len(p) <= most: return p
    k = np.arange(most * 6) + .5; a, b = np.arccos(1 - 2 * k / len(k)), np.pi * (1 + 5 ** .5) * k; d = np.stack([np.cos(b) * np.sin(a), np.cos(a), np.sin(b) * np.sin(a)], 1); c = p.mean(0); size = np.ptp(p, 0) + 1e-9; hit, count = np.unique(((p - c) / size @ d.T).argmax(0), return_counts=True); return p[hit[np.argsort(-count)[:most]]]
def hulls(V, F, folder, n=8, fine=0.09):
    """A few bulging pieces for hollow or branching things, so that something can be put into a basket or under a table."""
    np.savez(folder / "hull_in.npz", V=slim(V, F, 20000)[0], F=slim(V, F, 20000)[1]); code = f"import numpy as np, coacd; coacd.set_log_level('error'); d=np.load(r'{folder / 'hull_in.npz'}'); p=coacd.run_coacd(coacd.Mesh(d['V'],d['F']),threshold={fine},max_convex_hull={n},preprocess_resolution=30,resolution=800,mcts_iterations=60,mcts_nodes=10,mcts_max_depth=2,seed=1); np.savez(r'{folder / 'hull_out.npz'}',**{{str(i):np.asarray(v) for i,(v,f) in enumerate(p)}})"
    subprocess.run([str(root / "third_party/shape3d/.venv/Scripts/python.exe"), "-c", code], check=True, capture_output=True, timeout=600); d = np.load(folder / "hull_out.npz"); out = []
    return [corners(d[k], 24) for k in d.files]
def shares(P, mid):
    """How the weight is spread over the pieces, so that the thing balances where the real one does. With equal shares a spinning wheel tipped over its own spindle."""
    from scipy.optimize import nnls
    c, v = [], []
    for p in P: h = ConvexHull(p); q = p[h.simplices]; m = p.mean(0); w = np.abs(np.einsum("nc,nc->n", q[:, 0] - m, np.cross(q[:, 1] - m, q[:, 2] - m))) / 6; v.append(w.sum()); c.append(((q.sum(1) + m) / 4 * w[:, None]).sum(0) / w.sum())
    c, v = np.array(c), np.array(v) / sum(v); size = np.ptp(np.concatenate(P), 0).max(); A = np.concatenate([(c - mid).T / size * 60, np.ones((1, len(v))) * 60, np.eye(len(v))]); b = np.concatenate([np.zeros(3), [60], v]); w = nnls(A, b)[0]; return w / w.sum()
def body(V, F, order, matter, folder):
    vol, mid = solid(V, F); hull = ConvexHull(V[np.random.default_rng(0).choice(len(V), min(len(V), 40000), replace=False)]); full = vol * matter["weight"]; mass = float(order.get("weight", full)); hollow = vol / hull.volume; sh = shapes(V); best = min(("drum", "box", "ball"), key=lambda k: sh[k][0]); tight = hull.volume / sh[best][0]; out = dict(weight=round(mass, 3), at=[round(float(q), 4) for q in mid], solid=round(vol, 6), outside=round(float(hull.volume), 6), full=round(full, 2), floats=bool(mass / hull.volume < 980) and hollow > 0.35 or bool(matter["weight"] < 980 and mass / max(vol, 1e-9) < 980), breaks=round(matter["breaks"] * mass) if matter.get("breaks") else 0, grip=matter["grip"], bounce=matter["bounce"], sound=matter["sound"])
    want = order.get("shape") or (best if tight > 0.86 and hollow > 0.45 else "hull" if hollow > 0.52 and not order.get("hollow") else "pieces")
    low = V[V[:, 1] < 0.014 * np.ptp(V, 0).max()]; ring = None
    if order.get("stands", True) and len(low) > 8:      # what stands gets a flat, true foot; with a few corners picked at random it would rock and topple
        b = low[ConvexHull(low[:, [0, 2]]).vertices]; m = b.mean(0); a = np.arctan2(b[:, 2] - m[2], b[:, 0] - m[0]); ring = b[np.unique([np.argmin(np.abs(np.angle(np.exp(1j * (a - t))))) for t in np.linspace(-np.pi, np.pi, 10, endpoint=False)])] * [1, 0, 1]
    if want in ("hull", "pieces"):
        p = [corners(V[::max(1, len(V) // 60000)], 24)] if want == "hull" else hulls(V, F, folder, order.get("pieces", 8))
        if ring is not None: k = int(np.argmin([q[:, 1].min() + .2 * np.linalg.norm(q.mean(0)[[0, 2]] - ring.mean(0)[[0, 2]]) for q in p])); p[k] = np.concatenate([p[k][p[k][:, 1] > 0.02 * np.ptp(V[:, 1])], ring])
        out["shape"] = dict(kind="pieces", points=[[round(float(x), 4) for x in q.ravel()] for q in p], share=[round(float(x), 4) for x in shares(p, mid)])
    else: s = sh[want][1]; out["shape"] = dict(kind=want, at=[round(float(q), 4) for q in s["at"]], half=[round(float(q), 4) for q in s["half"]])
    out["tight"] = round(float(tight), 3); return out

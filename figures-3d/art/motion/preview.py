"""A movement on the dressed figure without starting the engine: a sheet of moments from two sides, drawn in a few seconds. Clothes follow the bones only.

    third_party/venv/Scripts/python.exe art/motion/preview.py OUT.png NAME@JOB[:TOOL] [--clip FILE.npz] [--times 0,1,2 | --n 8] [--views 20,-70] [--near handR 0.35]
"""
import argparse, sys
from pathlib import Path
import numpy as np, cv2
root = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(root / "art"), str(root / "art/motion"), str(root / "dev")]
import raster, rig as rg
from rig import IX, NAMES
from wardrobe import tucked_up
COL = dict(skin=(214, 160, 138), main=(150, 104, 96), collar=(225, 218, 205), wimple=(232, 226, 212), veil=(232, 226, 212), cowl=(150, 80, 60), apron=(225, 220, 208), coif=(232, 228, 216), hat=(214, 180, 110), hose=(120, 100, 90), belt=(90, 60, 45), tool=(196, 150, 90), purse=(120, 80, 60), shoeL=(80, 60, 50), shoeR=(80, 60, 50))
class Doll:
    """One villager's finished mesh, ready to be put into any pose."""
    def __init__(self, who):
        self.rig = rg.Rig(who); d = dict(np.load(root / f"art/build/{who}_mesh.npz")); d["wear_V"], d["wear_N"] = tucked_up(who, d); self.keys = [str(k) for k in d["wear_keys"]]; self.J = d["joints"]; n = len(d["skin_V"]); self.V = np.concatenate([d["skin_V"], d["wear_V"]]).astype(float); self.F = np.concatenate([d["skin_F"], d["wear_F"] + n]); self.j = np.concatenate([d["skin_J"], d["wear_J"]]); self.w = np.concatenate([d["skin_W"], d["wear_W"]]).astype(float) / 255
        self.colour = np.array([COL["skin"]] * n + [COL.get(self.keys[p], (170, 140, 120)) for p in d["wear_pid"]], float); self.S = self.rig.scale
    def pose(self, R, P):
        """World places of all points (metres) for the turns [bones,3,3] and places of one picture; a clip has the twist bones as well."""
        M = np.concatenate([R, (P - np.einsum("bij,bj->bi", R, self.J[:len(R)]))[..., None]], 2); A = np.einsum("vk,vkij->vij", self.w, M[self.j]); return (np.einsum("vij,vj->vi", A[:, :, :3], self.V) + A[:, :, 3]) * self.S
def whole(rig, L, h):
    """Local turns of the solid bones -> turns and places of every bone, twist bones included."""
    R, P = rig.fk(L, h); return rig.deform(R, P)
def draw(parts, yaw, middle, span, W=420, H=520):
    c, s = np.cos(yaw), np.sin(yaw); T, Z, K, N = [], [], [], []
    for V, F, col in parts:
        q = V - middle; X = np.stack([q[:, 0] * c - q[:, 2] * s, q[:, 1], q[:, 0] * s + q[:, 2] * c], 1); p = np.stack([W / 2 + X[:, 0] * H / span, H / 2 - X[:, 1] * H / span], 1); n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; T.append(p[F]); Z.append(X[F][:, :, 2]); K.append((col[F[:, 0]] if np.ndim(col) == 2 else np.tile(np.asarray(col, float), (len(F), 1)))); N.append(np.abs(n @ np.array([-.42, .55, .72])))
    T, Z, K, N = np.concatenate(T).astype(float), np.concatenate(Z).astype(float), np.concatenate(K), np.concatenate(N); tid, _ = raster.depth(T, Z, W, H); im = np.full((H, W, 3), 238, np.uint8); on = tid >= 0; im[on] = (K[tid[on]] * (.32 + .75 * N[tid[on]])[:, None]).clip(0, 255); return im
def sheet(out, who, R, P, fps, tool=None, props=None, times=None, n=8, views=(20, -70), near=None, turn=None):
    """R, P: every bone, picture by picture. props = (turns, places) of the tool."""
    d = Doll(who); times = times or [len(R) / fps * k / n for k in range(n)]; rows = []; TF = None
    if tool is not None: import grasp; TV, TF = (np.asarray(q) for q in grasp.tool_mesh(tool)[:2])
    for v in views:
        r = []
        for t in times:
            k = int(t * fps) % len(R); X = d.pose(R[k].astype(float), P[k].astype(float)); parts = [(X, d.F, d.colour)]
            if tool is not None: parts.append((TV.astype(float) @ props[0][k].T + props[1][k] * d.S, TF.astype(int), COL["tool"]))
            floor = np.array([[-3, 0, -3], [3, 0, -3], [3, 0, 3], [-3, 0, 3.0]]); parts.append((floor, np.array([[0, 2, 1], [0, 3, 2]]), (188, 184, 170))); mid, span = (np.array([0, .72, .12]), 1.75) if near is None else (P[k, IX[near[0]]] * d.S, near[1])
            im = draw(parts, np.radians(v), mid, span); cv2.putText(im, f"{t:.1f}", (6, 20), 0, .6, (40, 40, 40), 1, cv2.LINE_AA); r.append(im)
        rows.append(np.concatenate(r, 1))
    cv2.imwrite(str(out), np.concatenate(rows, 0)[..., ::-1])
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("what"); a.add_argument("--clip"); a.add_argument("--times"); a.add_argument("--n", type=int, default=8); a.add_argument("--views", default="20,-70"); a.add_argument("--near", nargs=2); q = a.parse_args(); what, _, tool = q.what.partition(":"); who, job = what.split("@"); c = np.load(q.clip or root / f"art/build/clips/{who}@{job}.npz")
    sheet(q.out, who, c["R"], c["P"], float(c["fps"]), tool or None, (c["propA_R"], c["propA_t"]) if tool else None, [float(x) for x in q.times.split(",")] if q.times else None, q.n, [float(x) for x in q.views.split(",")], (q.near[0], float(q.near[1])) if q.near else None)

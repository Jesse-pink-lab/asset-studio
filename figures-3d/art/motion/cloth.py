"""Real cloth on the moving villagers: python art/motion/cloth.py NAME ... [--clips FOLDER] [--out FOLDER] [--only JOB]

For every movement the garments are simulated on the moving body: weight, stretch, folds, friction, the body and the seat underneath, the
apron over the tunic. How far a point may leave the place the skeleton gives it is painted on: hardly at the belt and the shoulders, a little
on sleeves, freely below the belt. The result is boiled down to a few shapes with a curve each, which the game plays back for next to nothing.

Writes art/build/cloth/NAME.npz: shapes and normals [K, n, 3], w_JOB [T, K], and J, W (skin weights with loose parts tied to the cloth under them).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "motion")]
from rig import Rig, IX, NAMES, FW, wanted
CLOTH = ("main", "cowl", "veil", "wimple"); OVER = ("apron",); RIGID = ("buckle", "purse"); RIDE = ("collar", "rollL", "rollR", "strap", "tie", "belt", "tail", "ties")
SUB = 12
SEATED = ("fish",)
LONG = {"sweep"}      # a long movement in a deep bend: with the usual 200 pictures of warming up the apron was still bunched where the loop begins and hung free where it ends, so it shot up and down at the seam
TUCKED = ("sweep",)
# Whose cloth feels which arms and tools (radius, from, to along the tool, metres). The rest never come near it, and do not pay for it.
FEEL = dict(sweep=("besom", "R", "L"), hoe=("hoe", "R", "L"), hammer=("R", "L"), wash=("R", "L"), scythe=("R", "L"))
TOOLS = dict(besom=(.045, .12, .52), hoe=(.019, -1.0, .46))
# How many shapes a movement may use at most: memory for decoded models is limited, and somebody who stands and talks needs few.
LIVELY = dict(hammer=16, chop=16, scythe=14, sweep=16, hoe=14, ring=16, lean=14, call=14, tell=10, wash=16, sell=14, gossip=12, talk=12, chat=12, rest=10, tray_rest=14, basket_rest=14, idle=10, drink=10, walk=14, tray=14, haul=14, pray=12, lead=14, shoulder=14, basket=16, churn=14, crank=14, browse=16)

@njit(cache=True, fastmath=True)
def pull(p, w, E, L, soft, push):
    for c in range(len(E)):
        i, j = E[c, 0], E[c, 1]; ws = w[i] + w[j]
        if ws == 0: continue
        dx, dy, dz = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]; l = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9; C = l - L[c]; k = C / (l * (ws + soft)) * (1.0 if C > 0 else push); a, b = -w[i] * k, w[j] * k
        p[i, 0] += a * dx; p[i, 1] += a * dy; p[i, 2] += a * dz; p[j, 0] += b * dx; p[j, 1] += b * dy; p[j, 2] += b * dz

@njit(cache=True, fastmath=True)
def solid(kind, h, x, y, z):
    """Depth and way out of a box (0), upright drum (1) or egg (2) with half sizes h, seen from its own middle."""
    if kind == 0:
        a, b, c = h[0] - abs(x), h[1] - abs(y), h[2] - abs(z)
        if a <= 0 or b <= 0 or c <= 0: return 0.0, 0.0, 0.0, 0.0
        if b <= a and b <= c: return b, 0.0, 1.0 if y >= 0 else -1.0, 0.0
        if a <= c: return a, 1.0 if x >= 0 else -1.0, 0.0, 0.0
        return c, 0.0, 0.0, 1.0 if z >= 0 else -1.0
    if kind == 1:
        r = np.sqrt((x / h[0]) ** 2 + (z / h[2]) ** 2) + 1e-9; a, b = (1 - r) * min(h[0], h[2]), h[1] - abs(y)
        if a <= 0 or b <= 0: return 0.0, 0.0, 0.0, 0.0
        if b < a: return b, 0.0, 1.0 if y >= 0 else -1.0, 0.0
        q = np.sqrt(x * x + z * z) + 1e-9; return a, x / q, 0.0, z / q
    r = np.sqrt((x / h[0]) ** 2 + (y / h[1]) ** 2 + (z / h[2]) ** 2) + 1e-9
    if r >= 1: return 0.0, 0.0, 0.0, 0.0
    a, b, c = x / h[0] ** 2, y / h[1] ** 2, z / h[2] ** 2; q = np.sqrt(a * a + b * b + c * c) + 1e-9; return (1 - r) * min(h[0], h[1], h[2]), a / q, b / q, c / q

@njit(cache=True, fastmath=True)
def frame(x, v, w, S0, S1, far, E, EL, B, BL, es, bs, Bi, Bw, P0, P1, N1, gap, mu, kinds, half, R0, R1, t0, t1, floor, dt, air, sub, pairs, m, thick, top, carry, upto):
    """One film frame of cloth in `sub` small steps. S0, S1 skinned places now and next; far = how far each point may stray from them; Bi, Bw the
    three body points nearest to each cloth point; P0, P1, N1 body points now, next, and their outward normals."""
    n = len(x); p = np.empty_like(x); g2 = 1 / (dt * dt); q = np.zeros(3)
    for s in range(sub):
        a1 = (s + 1) / sub
        for i in range(n):
            v[i, 1] -= 9.81 * dt
            for k in range(3): u_ = carry * (S1[i, k] - S0[i, k]) / (sub * dt); v[i, k] = u_ + (v[i, k] - u_) * (1 - air * dt); p[i, k] = x[i, k] + v[i, k] * dt
        pull(p, w, E, EL, es * g2, 0.6); pull(p, w, B, BL, bs * g2, 1.0)
        for c in range(m):
            i, j = pairs[c, 0], pairs[c, 1]; dx, dy, dz = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]; l = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
            if l < thick:
                k_ = (l - thick) / (l * (w[i] + w[j])) * 0.5; a, b = -w[i] * k_, w[j] * k_; p[i, 0] += a * dx; p[i, 1] += a * dy; p[i, 2] += a * dz; p[j, 0] += b * dx; p[j, 1] += b * dy; p[j, 2] += b * dz
        for i in range(n):
            # Tether to the place the skeleton gives.
            d2 = 0.0
            for k in range(3): c_ = S0[i, k] + (S1[i, k] - S0[i, k]) * a1; q[k] = p[i, k] - c_; d2 += q[k] * q[k]
            if d2 > far[i] * far[i]:
                f = far[i] / np.sqrt(d2)
                for k in range(3): p[i, k] += q[k] * (f - 1)
            # Body underneath.
            d, nx, ny, nz, mx, my, mz, wide = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for e in range(3):
                b = Bi[i, e]; u = Bw[i, e]; ox = P0[b, 0] + (P1[b, 0] - P0[b, 0]) * a1; oy = P0[b, 1] + (P1[b, 1] - P0[b, 1]) * a1; oz = P0[b, 2] + (P1[b, 2] - P0[b, 2]) * a1
                rx, ry, rz = p[i, 0] - ox, p[i, 1] - oy, p[i, 2] - oz; d += u * (rx * N1[b, 0] + ry * N1[b, 1] + rz * N1[b, 2]); nx += u * N1[b, 0]; ny += u * N1[b, 1]; nz += u * N1[b, 2]
                mx += u * (P1[b, 0] - P0[b, 0]) / sub; my += u * (P1[b, 1] - P0[b, 1]) / sub; mz += u * (P1[b, 2] - P0[b, 2]) / sub; wide += u * np.sqrt(rx * rx + ry * ry + rz * rz)
            held = False
            if d < gap[i] and wide < 0.075:
                l = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9; nx /= l; ny /= l; nz /= l; k_ = min(gap[i] - d, 0.012); p[i, 0] += nx * k_; p[i, 1] += ny * k_; p[i, 2] += nz * k_; held = True
                dx, dy, dz = p[i, 0] - x[i, 0] - mx, p[i, 1] - x[i, 1] - my, p[i, 2] - x[i, 2] - mz; a = dx * nx + dy * ny + dz * nz; p[i, 0] -= (dx - a * nx) * mu; p[i, 1] -= (dy - a * ny) * mu; p[i, 2] -= (dz - a * nz) * mu
            # Seats, anvil block, basket; for everything but the sleeves also forearms, hands and tools.
            for o in range(upto[i]):
                R = R0[o] + (R1[o] - R0[o]) * a1; c0, c1, c2 = p[i, 0] - (t0[o, 0] + (t1[o, 0] - t0[o, 0]) * a1), p[i, 1] - (t0[o, 1] + (t1[o, 1] - t0[o, 1]) * a1), p[i, 2] - (t0[o, 2] + (t1[o, 2] - t0[o, 2]) * a1)
                lx, ly, lz = c0 * R[0, 0] + c1 * R[1, 0] + c2 * R[2, 0], c0 * R[0, 1] + c1 * R[1, 1] + c2 * R[2, 1], c0 * R[0, 2] + c1 * R[1, 2] + c2 * R[2, 2]; dep, ux, uy, uz = solid(kinds[o], half[o], lx, ly, lz)
                if dep > 0:
                    k_ = min(dep, 0.012) * (0.5 if held else 1.0); p[i, 0] += (R[0, 0] * ux + R[0, 1] * uy + R[0, 2] * uz) * k_; p[i, 1] += (R[1, 0] * ux + R[1, 1] * uy + R[1, 2] * uz) * k_; p[i, 2] += (R[2, 0] * ux + R[2, 1] * uy + R[2, 2] * uz) * k_
                    for k in range(3): p[i, k] -= (p[i, k] - x[i, k]) * (0.9 if held else 0.45)
            if p[i, 1] < floor: p[i, 1] = floor
        for i in range(n):
            sp = 0.0
            for k in range(3): v[i, k] = (p[i, k] - x[i, k]) / dt; x[i, k] = p[i, k]; sp += v[i, k] ** 2
            sp = np.sqrt(sp)
            if sp > top:
                for k in range(3): v[i, k] *= top / sp

@njit(cache=True, fastmath=True)
def near(p, rest, cell, reach, out):
    n = len(p); size = 1 << 16; head = np.full(size, -1, np.int32); nxt = np.full(n, -1, np.int32); g = np.empty((n, 3), np.int64)
    for i in range(n):
        for k in range(3): g[i, k] = int(np.floor(p[i, k] / cell))
        q = (g[i, 0] * 73856093 ^ g[i, 1] * 19349663 ^ g[i, 2] * 83492791) & (size - 1); nxt[i] = head[q]; head[q] = i
    m = 0
    for i in range(n):
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    q = ((g[i, 0] + a) * 73856093 ^ (g[i, 1] + b) * 19349663 ^ (g[i, 2] + c) * 83492791) & (size - 1); j = head[q]
                    while j >= 0:
                        if j < i and m < len(out) and (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2 < cell * cell and (rest[i, 0] - rest[j, 0]) ** 2 + (rest[i, 1] - rest[j, 1]) ** 2 + (rest[i, 2] - rest[j, 2]) ** 2 > reach * reach: out[m, 0] = i; out[m, 1] = j; m += 1
                        j = nxt[j]
    return m

def vnorm(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(fn[:, k], 3), len(V)) for k in range(3)], 1); return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def step(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
class Sheet:
    """One garment as cloth: its points without texture seams, its threads, how far each may stray."""
    def __init__(s, V, F, ids):
        u, inv = np.unique(np.round(V[ids], 5), axis=0, return_inverse=True); s.ids, s.inv = ids, inv.ravel(); m = np.full(len(V), -1); m[ids] = s.inv; first = np.full(len(u), -1); first[s.inv[::-1]] = ids[::-1]; s.pick = first; s.V = V[first].astype(np.float64); f = m[F[(m[F] >= 0).all(1)]]; s.F = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        E = np.concatenate([s.F[:, [0, 1]], s.F[:, [1, 2]], s.F[:, [2, 0]]]); opp = np.concatenate([s.F[:, 2], s.F[:, 0], s.F[:, 1]]); k = np.sort(E, 1); key = k[:, 0].astype(np.int64) * len(u) + k[:, 1]; o = np.argsort(key, kind="stable"); key = key[o]; new = np.r_[True, key[1:] != key[:-1]]; s.E = k[o][new].astype(np.int64); pr = np.nonzero(~new)[0]; b = np.stack([opp[o][pr], opp[o][pr - 1]], 1); s.B = b[b[:, 0] != b[:, 1]].astype(np.int64)
        ln = lambda e: np.linalg.norm(s.V[e[:, 0]] - s.V[e[:, 1]], axis=1); s.EL, s.BL = ln(s.E), ln(s.B); ar = np.linalg.norm(np.cross(s.V[s.F[:, 1]] - s.V[s.F[:, 0]], s.V[s.F[:, 2]] - s.V[s.F[:, 0]]), axis=1) / 6; s.mass = np.maximum(np.bincount(s.F.ravel(), np.repeat(ar, 3), len(u)), 2e-5); rng = np.random.default_rng(0); p = rng.permutation(len(s.E)); s.E, s.EL = s.E[p], s.EL[p]
    def plate(s, scale):
        """Extra threads that span 5 and 10 cm, so that hide bends in wide curves and does not fold like linen."""
        if getattr(s, "stiff", False): return
        tr = cKDTree(s.V); out = []; rng = np.random.default_rng(1)
        for d in (.05 / scale, .10 / scale):
            for i, near_ in enumerate(tr.query_ball_point(s.V, d * 1.12)):
                j = np.array([q for q in near_ if q > i and np.linalg.norm(s.V[q] - s.V[i]) > d * .88], int)
                if len(j): out += [(i, q) for q in rng.permutation(j)[:4]]
        b = np.array(out, np.int64); b = b[rng.permutation(len(b))]; s.B = np.concatenate([s.B, b]); s.BL = np.concatenate([s.BL, np.linalg.norm(s.V[b[:, 0]] - s.V[b[:, 1]], axis=1)]); s.stiff = True
def shares(J, W, names):
    k = np.isin(J, [IX[n] for n in names]); return (W * k).sum(1)
ARMS = [n for n in NAMES if n.startswith(("arm", "fore", "hand")) or n[:-2] in ("thumb", "index", "middle", "ring", "pinky")]; LEGS = [n for n in NAMES if n.startswith(("thigh", "shin", "foot", "toe"))]

class Wardrobe:
    def __init__(self, name):
        from wardrobe import WEAR, tucked_up
        self.name = name; self.rig = r = Rig(name); d = np.load(root / "build" / f"{name}_mesh.npz"); V_, N_ = tucked_up(name, d); self.V, self.F = V_.astype(np.float64), d["wear_F"]; self.N0 = N_.astype(np.float64); self.J, self.W = d["wear_J"].astype(int).copy(), d["wear_W"].astype(np.float64) / 255; self.W /= self.W.sum(1, keepdims=True); keys = [str(k) for k in d["wear_keys"]]; pid = d["wear_pid"]; self.part = np.array([keys[i] for i in pid]); g = WEAR[name]; self.belt = g["main"].get("belt", 1.0); self.hem = g["main"].get("hem", .5); self.sheets = {}
        for k in CLOTH + OVER:
            ids = np.nonzero(self.part == k)[0]
            if len(ids): self.sheets[k] = Sheet(self.V, self.F, ids)
        # A veil hangs from the head and lies on the shoulders. Where it touched the upper arms it was tied to them and went up with them like a stiff cape: what belonged to an arm goes to chest and collar bone.
        if "veil" in self.sheets:
            ids = self.sheets["veil"].ids; full = np.zeros((len(ids), len(NAMES))); [np.add.at(full, (np.arange(len(ids)), self.J[ids, e]), self.W[ids, e]) for e in range(4)]; on = [IX[n] for n in ARMS]; a = full[:, on].sum(1); full[:, on] = 0; full[:, IX["chest2"]] += .6 * a; left = self.V[ids, 0] > 0; full[left, IX["clavL"]] += .4 * a[left]; full[~left, IX["clavR"]] += .4 * a[~left]; o = np.argsort(-full, 1)[:, :4]; w = np.take_along_axis(full, o, 1); self.J[ids], self.W[ids] = o, w / w.sum(1, keepdims=True)
        base = np.concatenate([s.pick for s in self.sheets.values()]); tr = cKDTree(self.V[base]); self.ride = {}
        for k in RIDE + RIGID:
            ids = np.nonzero(self.part == k)[0]
            if len(ids) == 0: continue
            q = self.V[ids] if k in RIDE else np.repeat(self.V[ids].mean(0)[None], len(ids), 0); d_, j = tr.query(q, k=6); a = 1 / (d_ + .004) ** 2; a /= a.sum(1, keepdims=True); self.ride[k] = (ids, base[j], a); full = np.zeros((len(ids), len(NAMES)))
            for e in range(6): np.add.at(full, (np.repeat(np.arange(len(ids)), 4), self.J[base[j[:, e]]].ravel()), (self.W[base[j[:, e]]] * a[:, e, None]).ravel())
            o = np.argsort(-full, 1)[:, :4]; w = np.take_along_axis(full, o, 1); self.J[ids], self.W[ids] = o, w / w.sum(1, keepdims=True)
        self.far = {k: self.paint(k, s) for k, s in self.sheets.items()}
        skin = np.nonzero((FW[:, [IX["head"], IX["neck"]]].sum(1) < .7))[0]; arm = FW[skin][:, [IX[n] for n in ARMS]].sum(1); self.trunk, self.arm = skin[arm < .5], skin[(arm > .3) & (FW[skin][:, [IX[n] for n in NAMES if n[:-2] in ("thumb", "index", "middle", "ring", "pinky") or n in ("handL", "handR")]].sum(1) < .3)]; fn = vnorm(r.V, r.tri); self.BN = fn
    def paint(self, k, s):
        """How far each point may leave the place the skeleton gives it, in rest units."""
        J, W, y = self.J[s.pick], self.W[s.pick], s.V[:, 1]; arm = shares(J, W, ARMS); b = self.belt; r = self.rig.J; s.sleeve = arm > .5
        if k == "main":
            top = r[IX["armL"]][1]; torso = .004 + .011 * step(b + .02, b + .10, y) * step(top + .03, top - .09, y); ax = np.abs(s.V[:, 0]); down = np.clip((r[IX["armL"]] - s.V * [np.sign(1), 1, 1])[:, 1] / .5, 0, 1); sleeve = .006 + .016 * step(.10, .35, down); low = np.clip((b - .015 - y) / (b - self.hem), 0, 1.2); skirt = .004 + .75 * low ** 1.35; f = np.where(y < b - .015, skirt, torso); return f * (1 - step(.3, .7, arm)) + sleeve * step(.3, .7, arm)
        if k == "apron": low = np.clip((b - .01 - y) / .5, 0, 1.2); return np.where(y < b - .01, .004 + .8 * low ** 1.3, .004 + .008 * step(b + .02, b + .12, y) * step(1.0, .9, (y - b) / max(y.max() - b, .05)))
        if k in ("veil", "cowl", "wimple"): h = y.max(); low = np.clip((h - .10 - y) / .35, 0, 1); return .004 + (.24 if k == "veil" else .10) * low ** 1.5
        return np.full(len(y), .01)
    def body(self, R, P, f):
        """Posed body skin and normals at one frame."""
        M = R[f]; o = P[f] - np.einsum("bij,bj->bi", M, self.rig.J); return self.BWs @ np.concatenate([M, o[:, :, None]], 2).reshape(len(M), 12)
    def skinned(self, R, P, J, W, V, f):
        M = R[f]; o = P[f] - np.einsum("bij,bj->bi", M, self.rig.J); return np.einsum("vk,vkij,vj->vi", W, M[J], V, optimize=True) + np.einsum("vk,vki->vi", W, o[J])
    def rising(self, R1, P1, n):
        """The way from standing upright, as the clothes were cut, into a pose: bones turn evenly, the feet stay down."""
        from rig import PAR
        J = self.rig.J; par = np.maximum(np.asarray(PAR), 0); root_ = np.asarray(PAR) < 0; L1 = np.einsum("bji,bjk->bik", R1[par], R1); L1[root_] = R1[root_]; o1 = np.einsum("bji,bj->bi", R1[par], P1 - P1[par]); o0 = J - J[par]; axis = Rotation.from_matrix(L1).as_rotvec(); feet = [IX["footL"], IX["footR"], IX["toeL"], IX["toeR"]]; Rs, Ps = np.empty((n, len(J), 3, 3)), np.empty((n, len(J), 3))
        for k in range(n):
            u = step(0, 1, np.float64(k) / (n - 1)); L = Rotation.from_rotvec(axis * u).as_matrix()
            for b in range(len(J)):
                if root_[b]: Rs[k, b], Ps[k, b] = L[b], J[b] + (P1[b] - J[b]) * u
                else: Rs[k, b] = Rs[k, par[b]] @ L[b]; Ps[k, b] = Ps[k, par[b]] + Rs[k, par[b]] @ (o0[b] + (o1[b] - o0[b]) * u)
            Ps[k, :, 1] += (1 - u) * (J[feet, 1].min() - Ps[k, feet, 1].min())
        return Rs, Ps
    def sim(self, clip, job, warm=1, say=True, rise=0):
        """Runs every garment through one movement; returns places [T, n, 3] of all wear points (float32), loose parts included. With `rise` the clothes are put on
        standing, and in so many pictures the body goes into the movement: for deep bends, where a skirt hung straight on the pose would hang behind the shins."""
        S = self.rig.scale; R, P = clip["R"].astype(np.float64), clip["P"].astype(np.float64); T = len(R); fps = float(clip["fps"]); M = np.concatenate([R, (P - np.einsum("tbij,bj->tbi", R, self.rig.J))[..., None]], 3); out = {}; t_ = time.time(); shapes = self.solids(clip, job, T, S); under = None; films = {}; way = T if T <= 420 or warm > 1 else 200
        if rise: Rr, Pr = self.rising(R[T - way], P[T - way], rise); M = np.concatenate([M, np.concatenate([Rr, (Pr - np.einsum("tbij,bj->tbi", Rr, self.rig.J))[..., None]], 3)]); shapes = (*shapes[:2], *[np.concatenate([a, np.repeat(a[T - way][None], rise, 0)]) for a in shapes[2:]])
        for k in [q for q in (("main", "cowl", "wimple", "veil", "apron") if rise else CLOTH + OVER) if q in self.sheets]:
            s = self.sheets[k]; J, W = self.J[s.pick], self.W[s.pick]; n = len(s.V); w = s.mass.mean() / s.mass; leather = k == "apron" and self.name.startswith(("smith",)); s.plate(S) if leather else None; es, bs = 2e-7, (3e-6 if leather else 2.2e-4); pose = lambda f: np.einsum("vk,vkij->vij", W, M[f][J]); at = lambda f: (lambda m: np.einsum("vij,vj->vi", m[:, :, :3], s.V) + m[:, :, 3])(pose(f)); run = way; lead = T - run; S1 = at(T if rise else lead); x, v = S1.copy(), np.zeros((n, 3)); B1 = None; film = np.empty((T + rise, n, 3), np.float32); prev = np.empty((T, n, 3), np.float32); pairs = np.empty((n * 10, 2), np.int32); gap = np.where(s.sleeve, .0045, .006) + .004 * (s.V[:, 1] < self.belt - .05); groups = [(self.trunk, ~s.sleeve), (self.arm, s.sleeve)]
            def place(f):
                Vb, Nb = [], []
                for ids, _ in groups: m = np.einsum("vb,bij->vij", FW[ids], M[f]); Vb.append(np.einsum("vij,vj->vi", m[:, :, :3], self.rig.V[ids]) + m[:, :, 3]); nn = np.einsum("vij,vj->vi", m[:, :, :3], self.BN[ids]); Nb.append(nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9))
                return np.concatenate(Vb), np.concatenate(Nb)
            if under is not None:
                # The upper layer lies on the garment below it, not on the body.
                uV = under[0]; uF = under[1]; bare = s.V[:, 1].min() < self.hem - .03; skin_ = place; place = lambda f: (uV[f].astype(np.float64), vnorm(uV[f].astype(np.float64), uF)); gap = np.full(n, .0045); groups = [(np.arange(uV.shape[1]), np.ones(n, bool))]
                if bare:      # an apron longer than the tunic also has to pass the shins
                    over = place; low = np.nonzero(self.rig.V[self.trunk][:, 1] < self.hem + .05)[0]; place = lambda f: (lambda a, b: (np.concatenate([a[0], b[0][low]]), np.concatenate([a[1], b[1][low]])))(over(f), skin_(f)); gap = np.where(s.V[:, 1] < self.hem + .02, .014, .0045); groups = [(np.arange(uV.shape[1] + len(low)), np.ones(n, bool))]
            if rise and k in ("cowl", "wimple", "veil") and "main" in out:
                # Over a bent neck what covers the head slides on the nape, the collar and whatever is worn under it, all at once.
                worn = [q for q in ("main", "cowl", "wimple") if q in films and q != k]; F_ = [films[q][1] + sum(films[z][0].shape[1] for z in worn[:e]) for e, q in enumerate(worn)]; F_ = np.concatenate(F_); nape = np.nonzero((FW[:, [IX["head"], IX["neck"]]].sum(1) > .3) & (self.rig.V[:, 2] < self.rig.J[IX["head"], 2] + .015) & (np.abs(self.rig.V[:, 0]) < .13))[0]
                def place(f):
                    q = np.concatenate([films[z][0][f] for z in worn]).astype(np.float64); h = np.einsum("vb,bij->vij", FW[nape], M[f]); u = np.einsum("vij,vj->vi", h[:, :, :3], self.BN[nape]); return np.concatenate([q, np.einsum("vij,vj->vi", h[:, :, :3], self.rig.V[nape]) + h[:, :, 3]]), np.concatenate([vnorm(q, F_), u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)])
                gap = np.full(n, .009 if k == "veil" else .006); groups = [(np.arange(sum(films[z][0].shape[1] for z in worn) + len(nape)), np.ones(n, bool))]
            B1, N1 = place(T if rise else lead); cut = len(groups[0][0]); sits = P[:, 0, 1].mean() < .82 * self.rig.J[0, 1]; loose = 1.0 if sits else (.22 if leather else .30 if k == "apron" else .42); order = list(range(24)) + list(range(lead, T)) * warm + list(range(T))
            deep = float(step(.45, .75, np.median(1 - R[:, IX["chest2"], 1, 1]) * 1.6)); loose = 1.0 if rise and deep > .5 else loose
            far = np.where(self.far[k] > .02, .02 + (self.far[k] - .02) * loose, self.far[k])
            if rise and k in ("veil", "cowl", "wimple"): far = np.maximum(far, .004 + .17 * deep * step(.05, .30, s.V[:, 1].max() - s.V[:, 1]))      # over a deeply bent neck it slides further; who stands upright keeps it where it was laid
            def go(f, g, free, air, c):
                """One picture on, from f to g."""
                nonlocal S1, B1, N1, m
                S0 = S1; S1 = at(g); B0 = B1; B1, N1 = place(g); Bi = np.empty((n, 3), np.int64); Bw = np.empty((n, 3))
                for q, (ids, mine) in enumerate(groups):
                    if mine.any(): base = 0 if q == 0 else cut; d, j = cKDTree(B1[base: base + len(ids)]).query(x[mine] + v[mine] / fps, k=3); a = 1 / (d + .003) ** 2; Bw[mine] = a / a.sum(1, keepdims=True); Bi[mine] = j + base
                m = near(x, s.V, .009, .020, pairs) if c % 2 == 0 else m; kinds, half, Ra, ta = shapes; frame(x, v, w, S0, S1, far * free, s.E, s.EL, s.B, s.BL, es, bs, Bi, Bw, B0, B1, N1, gap, .30 if not leather else .45, kinds, half, Ra[f], Ra[g], ta[f], ta[g], .010, 1 / fps / SUB, air, SUB, pairs, m, .006, 4.0, .85 if leather else 0.0, upto)
            m = 0; upto = np.where(s.sleeve, len(shapes[0]) - self.hard, len(shapes[0])).astype(np.int64)
            for c in range(max(rise - 1, 0)):
                film[T + c] = x; go(T + c, T + c + 1, 1.0, 4.0, c)
            if rise: film[T + rise - 1] = x
            for c, f in enumerate(order):
                hold = c < 24; g = lead if hold else (f + 1) % T; go(f, g, 1.0 if rise else .15 + .85 * min(1, c / 24), 4.0 if hold else (5.0 if leather else 2.8), c)
                if c >= 24:
                    # A short loop is worn in for a whole round, a long one for its last seconds.
                    last = c - 24 >= run * warm; h = c - 24 - run * warm if last else lead + (c - 24) % run; ripe = not last and c - 24 >= run * (warm - 1)
                    if ripe and h + 1 < T: prev[h + 1] = x
                    if last and h + 1 < T: film[h + 1] = x
                    if ripe and h + 1 == T: film[0] = x
            # The end of the last round flows into the round before it, so that the loop closes.
            m_ = 26; u = step(0, 1, np.arange(1, m_ + 1) / m_)[:, None, None]; film[T - m_: T] = film[T - m_: T] * (1 - u) + prev[T - m_:] * u; out[k] = film[:T]; films[k] = (film, s.F); under = (film, s.F) if k == "main" else under
        if say: print(f"   {self.name}@{job}: cloth {time.time() - t_:.0f}s", flush=True)
        return out, M[:T]
    def solids(self, clip, job, T, S):
        """Things the cloth may touch: the set's blocks, and what is carried."""
        sets = json.loads((root.parent / "dev/sets.json").read_text()).get(job.split("_")[0], {}); kinds, half, R, t = [], [], [], []
        for b in sets.get("boxes", []): a = b.get("turn", 0); kinds.append(1 if b.get("round") else 0); half.append(np.array(b["s"]) / 2 / S + .004); R.append(np.tile(np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]), (T, 1, 1))); t.append(np.tile(np.array(b["p"]) / S, (T, 1)))
        held = {"lute": (2, (.106, .15, .075), (0, -.02, -.028)), "basket": (1, (.178, .105, .178), (0, -.305, 0))}.get(sets.get("propA"))
        if held and "propA_R" in clip.files: kinds.append(held[0]); half.append(np.array(held[1]) / S); R.append(clip["propA_R"].astype(np.float64)); t.append(clip["propA_t"] + clip["propA_R"] @ (np.array(held[2]) / S))
        self.hard = 0; feel = FEEL.get(job.split("_")[0], ())
        if feel:      # forearm, hand and tool push the cloth aside; sleeves do not feel them, for they lie on them
            Rb, Pb, J0 = clip["R"].astype(np.float64), clip["P"].astype(np.float64), self.rig.J
            for q in feel:
                if q in "LR":
                    a, b = IX["fore" + q], IX["hand" + q]; d = J0[b] - J0[a]; L = np.linalg.norm(d); y = d / L; x = np.cross(y, [0, 0, 1.0]); x /= np.linalg.norm(x); F = np.stack([x, y, np.cross(x, y)], 1); kinds.append(1); half.append(np.array([.034, L * S * .34, .034]) / S); R.append(Rb[:, a] @ F); t.append(Pb[:, a] + np.einsum("tab,b->ta", Rb[:, a], d * .66))
                    d = J0[IX["middle1" + q]] - J0[b]; L = np.linalg.norm(d); y = d / L; x = np.cross(y, [0, 0, 1.0]); x /= np.linalg.norm(x); F = np.stack([x, y, np.cross(x, y)], 1); kinds.append(2); half.append(np.array([.045, .085, .045]) / S); R.append(Rb[:, b] @ F); t.append(Pb[:, b] + np.einsum("tab,b->ta", Rb[:, b], d * .85)); self.hard += 2
                else: r_, y0, y1 = TOOLS[q]; kinds.append(1); half.append(np.array([r_, (y1 - y0) / 2, r_]) / S); R.append(clip["propA_R"].astype(np.float64)); t.append(clip["propA_t"] + clip["propA_R"] @ (np.array([0, (y0 + y1) / 2, 0]) / S)); self.hard += 1
        if not kinds: return np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros((T, 0, 3, 3)), np.zeros((T, 0, 3))
        return np.array(kinds), np.array(half), np.stack(R, 1), np.stack(t, 1).astype(np.float64)
    def to_rest(self, out, M, stride=1):
        """What has to be added to the resting garment so that the skeleton puts it where the cloth went; the same for normals."""
        T = len(M); fr = np.arange(0, T, stride); ids = np.concatenate([s.ids for s in self.sheets.values()] + [q[0] for q in self.ride.values()]); D = np.zeros((len(fr), len(self.V), 3), np.float32); ND = np.zeros((len(fr), len(self.V), 3), np.float32)
        for a, f in enumerate(fr):
            for k, s in self.sheets.items():
                m = np.einsum("vk,vkij->vij", self.W[s.pick], M[f][self.J[s.pick]]); I = np.linalg.inv(m[:, :, :3] + np.eye(3) * 1e-6); x = out[k][f].astype(np.float64); d = np.einsum("vij,vj->vi", I, x - m[:, :, 3]) - s.V; l = np.linalg.norm(d, axis=1, keepdims=True); d *= np.minimum(1, .9 / (l + 1e-9)); nn = np.einsum("vij,vj->vi", I, vnorm(x, s.F)); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9; D[a, s.ids] = d[s.inv]; ND[a, s.ids] = nn[s.inv] - self.R0[k][s.inv]
            for k, (i, j, w) in self.ride.items(): D[a, i] = np.einsum("nk,nkc->nc", w, D[a][j])
        return D, ND
def turns_round(x, F, y, c):
    """How often the level cut of a mesh at height y goes round the point c (x, z)."""
    h = x[F][:, :, 1] - y; up = h > 0; n = up.sum(1); total = 0.0
    for lone, sign in ((n == 1, 1), (n == 2, -1)):      # one corner above, or one below
        k = np.nonzero(lone)[0]
        if len(k) == 0: continue
        q = np.argmax(up[k] if sign > 0 else ~up[k], 1); r = np.arange(len(k)); T = x[F[k]]; p = [T[r, (q + e) % 3] for e in range(3)]; g = [h[k, (q + e) % 3] for e in range(3)]; s, e = [(p[0] + (p[z] - p[0]) * (g[0] / (g[0] - g[z]))[:, None])[:, [0, 2]] - c for z in (1, 2)]; total += sign * np.arctan2(s[:, 0] * e[:, 1] - s[:, 1] * e[:, 0], (s * e).sum(1)).sum()
    return abs(total) / (2 * np.pi)
def outside(W, clip, film, every=8):
    """The share of looks in which a shin stands outside the garment, for skirts that reach below the knee."""
    s, J = W.sheets["main"], W.rig.J; P = clip["P"]; bad = []
    if W.hem > J[IX["shinL"]][1] - .06: return 0.0
    for t in range(0, len(P), every):
        x = film[t].astype(np.float64); low = np.percentile(x[:, 1], 1)
        for k in "LR":
            for u in (.30, .62):
                q = P[t, IX["shin" + k]] * (1 - u) + P[t, IX["foot" + k]] * u
                if q[1] > low + .05 / W.rig.scale: bad.append(turns_round(x, s.F, q[1], q[[0, 2]]) < .5)
    return float(np.mean(bad)) if bad else 0.0
def under(x, m, F, S):
    """How deep each point x lies under the surface of the garment m (metres, 0 when on top or far from it)."""
    N = vnorm(m, F); d, j = cKDTree(m).query(x, k=3); w = 1 / (d + .002) ** 2; w /= w.sum(1, keepdims=True); deep = -((x[:, None] - m[j]) * N[j]).sum(2); deep = (deep * w).sum(1); return np.where(d[:, 0] * S < .035, np.maximum(deep, 0), 0) * S
def lift(W, played, used, room=.003, most=.016):
    """What a few shapes cannot hold exactly is made up for here. Between dress and veil there are 4 mm, but the shapes are only true to about 10, so the dress
    would show through in patches. Each point of an upper layer is moved off the cloth below it by as much as it lacks in the worst picture of all movements."""
    s = W.sheets.get("main"); S = W.rig.scale; at = np.full(len(W.V), -1); at[np.nonzero(used)[0]] = np.arange(int(used.sum())); full = np.zeros((len(W.V), 3), np.float32); tops = [k for k in ("cowl", "wimple", "veil", "apron") if k in W.sheets]
    if s is None or not tops: return full
    need = {k: np.zeros(len(W.sheets[k].V)) for k in tops}; base, Nb = cKDTree(s.V), vnorm(s.V, s.F)
    def out_of(g):      # off the dress: a veil has an inner and an outer face, so its own normals will not do
        d, j = base.query(g.V, k=6); w = 1 / (d + .004) ** 2; n = (Nb[j] * w[:, :, None]).sum(1); return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    N0 = {k: out_of(W.sheets[k]) for k in tops}; neck = W.rig.J[IX["neck"]]; nape = np.nonzero((FW[:, [IX["head"], IX["neck"]]].sum(1) > .3) & (W.rig.V[:, 2] < W.rig.J[IX["head"], 2] + .015) & (np.abs(W.rig.V[:, 0]) < .13))[0] if "veil" in tops else None
    fix = {k: 0.0 for k in tops}
    if "veil" in tops:      # round the head a veil is moved straight away from the neck; a wimple has two faces, of which the outer one counts
        g = W.sheets["veil"]; away = (g.V - neck) * [1, 0, 1]; away /= np.linalg.norm(away, axis=1, keepdims=True) + 1e-9; u = step(neck[1] - .06, neck[1] + .02, g.V[:, 1])[:, None]; N0["veil"] = N0["veil"] * (1 - u) + away * u; N0["veil"] /= np.linalg.norm(N0["veil"], axis=1, keepdims=True) + 1e-9
        if "wimple" in tops:      # what the veil hides of it at the back draws in towards the neck; only its front is ever seen, and that lies where it was sewn
            q = W.sheets["wimple"]; r = (q.V - neck) * [1, 0, 1]; outer = np.nonzero((vnorm(q.V, q.F) * r).sum(1) > 0)[0]; r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-9; back = step(neck[2] + .035, neck[2] - .015, q.V[:, 2])[:, None]; fix["wimple"] = -r * back * .016 / S; N0["wimple"] = N0["wimple"] * (1 - back)
    for k in tops:      # neighbours are lifted the same way: at the turned edge of a neckline the dress looks inwards, and there a veil was torn apart
        g = W.sheets[k]; n = len(g.V); deg = np.maximum(np.bincount(g.E.ravel(), minlength=n), 1)[:, None]
        for _ in range(14): q = N0[k].copy(); np.add.at(q, g.E[:, 0], N0[k][g.E[:, 1]]); np.add.at(q, g.E[:, 1], N0[k][g.E[:, 0]]); q /= deg + 1; N0[k] = q
        long = np.linalg.norm(N0[k], axis=1, keepdims=True); N0[k] = np.where(long > 1e-6, N0[k] / (long + 1e-9), 0) * np.clip(long / .5, 0, 1)
    before = {k: [] for k in tops}
    for round_ in range(3):
        worst = {k: np.zeros(len(need[k])) for k in tops}; seen = {k: [] for k in tops}
        for clip, shapes, Q in played:
            R, P = clip["R"].astype(np.float64), clip["P"].astype(np.float64); flat = shapes.reshape(len(shapes), -1)
            for t in range(0, len(R), max(6, len(R) // 60)):
                D = (Q[t] @ flat).reshape(-1, 3); place = lambda g, more=0.0: W.skinned(R, P, W.J[g.pick], W.W[g.pick], g.V + D[at[g.pick]] + more, t); m = place(s); N = vnorm(m, s.F); tr = cKDTree(m)
                for k in tops:
                    x = place(W.sheets[k], N0[k] * need[k][:, None] + fix[k]); d, j = tr.query(x, k=3); w = 1 / (d + .002) ** 2; w /= w.sum(1, keepdims=True); up = (((x[:, None] - m[j]) * N[j]).sum(2) * w).sum(1) * S; lack = np.where(d[:, 0] * S < .035, room - up, 0)
                    if k == "veil":
                        h = np.einsum("vb,bij->vij", FW[nape], np.concatenate([R[t], (P[t] - np.einsum("bij,bj->bi", R[t], W.rig.J))[..., None]], 2)); below = [(np.einsum("vij,vj->vi", h[:, :, :3], W.rig.V[nape]) + h[:, :, 3], np.einsum("vij,vj->vi", h[:, :, :3], W.BN[nape]))]
                        if "wimple" in need: y = place(W.sheets["wimple"], N0["wimple"] * need["wimple"][:, None] + fix["wimple"]); below.append((y[outer], vnorm(y, W.sheets["wimple"].F)[outer]))
                        for b_, n_ in below: d, j = cKDTree(b_).query(x, k=3); w = 1 / (d + .002) ** 2; w /= w.sum(1, keepdims=True); up = (((x[:, None] - b_[j]) * n_[j]).sum(2) * w).sum(1) * S; lack = np.maximum(lack, np.where(d[:, 0] * S < .025, room - up, 0))
                    worst[k] = np.maximum(worst[k], lack); seen[k].append((lack > room).mean())
        for k in tops:
            g = W.sheets[k]; before[k].append(float(np.mean(seen[k]))); more = np.clip(worst[k], 0, None) / S; n = len(more); deg = np.bincount(g.E.ravel(), minlength=n)
            for _ in range(5): more = np.maximum(more * .92, (np.bincount(g.E[:, 0], more[g.E[:, 1]], n) + np.bincount(g.E[:, 1], more[g.E[:, 0]], n)) / np.maximum(deg, 1))      # a soft rise round every place, no spikes
            need[k] = np.clip(need[k] + more, 0, most * (1.75 if k == "veil" else 1) / S)
    for k in need: g = W.sheets[k]; full[g.ids] = (N0[k] * need[k][:, None] + fix[k])[g.inv]
    for k, (i, j, w) in W.ride.items(): full[i] = np.einsum("nk,nkc->nc", w, full[j])
    print("   " + ", ".join(f"{k}: {before[k][0] * 100:.1f}% of it under the dress, now {before[k][-1] * 100:.1f}% (lifted by up to {need[k].max() * S * 1000:.0f} mm)" for k in tops), flush=True); return full
def over_legs(W, played, used, full, room=.007, most=.016):
    """The same for the lower edge of a tunic over the thighs of somebody who lifts the knees (the boy who dances): it stands off by as much as it ever sank into a leg."""
    if W.hem < .3 or "apron" in W.sheets: return full
    s = W.sheets["main"]; S = W.rig.scale; at = np.full(len(W.V), -1); at[np.nonzero(used)[0]] = np.arange(int(used.sum())); low = np.nonzero(s.V[:, 1] < W.belt - .10)[0]; legs = np.nonzero(FW[:, [IX[n] for n in LEGS]].sum(1) > .6)[0]; n = len(s.V); need = np.zeros(n); deg = np.maximum(np.bincount(s.E.ravel(), minlength=n), 1); N0 = vnorm(s.V, s.F); out = s.V * [1, 0, 1]; out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9; N0 = N0 * np.sign((N0 * out).sum(1) + 1e-9)[:, None] + out; N0 /= np.linalg.norm(N0, axis=1, keepdims=True) + 1e-9; told = []
    for round_ in range(3):
        worst, seen = np.zeros(n), []
        for clip, shapes, Q in played:
            R, P = clip["R"].astype(np.float64), clip["P"].astype(np.float64); flat = shapes.reshape(len(shapes), -1); g = s.pick[low]
            for t in range(0, len(R), max(3, len(R) // 80)):
                D = (Q[t] @ flat).reshape(-1, 3); x = W.skinned(R, P, W.J[g], W.W[g], s.V[low] + D[at[g]] + N0[low] * need[low, None], t); h = np.einsum("vb,bij->vij", FW[legs], np.concatenate([R[t], (P[t] - np.einsum("bij,bj->bi", R[t], W.rig.J))[..., None]], 2)); y = np.einsum("vij,vj->vi", h[:, :, :3], W.rig.V[legs]) + h[:, :, 3]; m = np.einsum("vij,vj->vi", h[:, :, :3], W.BN[legs]); d, j = cKDTree(y).query(x, k=3); w = 1 / (d + .002) ** 2; w /= w.sum(1, keepdims=True); up = (((x[:, None] - y[j]) * m[j]).sum(2) * w).sum(1) * S; lack = np.where(d[:, 0] * S < .03, room - up, 0); worst[low] = np.maximum(worst[low], lack); seen.append((lack > room).mean())
        told.append(float(np.mean(seen))); more = np.clip(worst, 0, None) / S
        for _ in range(5): more = np.maximum(more * .92, (np.bincount(s.E[:, 0], more[s.E[:, 1]], n) + np.bincount(s.E[:, 1], more[s.E[:, 0]], n)) / deg)
        need = np.clip(need + more, 0, most / S) * step(W.belt - .10, W.belt - .20, s.V[:, 1])
    full[s.ids] += (N0 * need[:, None]).astype(np.float32)[s.inv]; print(f"   tunic: {told[0] * 100:.1f}% of its lower part in a leg, now {told[-1] * 100:.1f}% (stands off by up to {need.max() * S * 1000:.0f} mm)", flush=True); return full
def calm(W, D, N, used):
    """Takes the trembling out. A veil that lies between collar, nape and hair is pushed to and fro many times a second; linen does not do that, and noise cannot
    be kept in a few shapes. What is slower than about a fifth of a second for a veil, a twelfth for a skirt, stays."""
    slow = np.where(np.isin(W.part[used], ("veil", "wimple", "cowl")), 6.0, 2.2); out = []
    for a in (D, N):
        a = np.array(a, np.float32)
        for s in np.unique(slow): k = slow == s; a[:, k] = gaussian_filter1d(a[:, k], s, axis=0, mode="wrap")
        out.append(a)
    return out
def iron(W, D, N, used, times=12):
    """Takes the crumples out of an apron. Its free corner is thrown about by the knees and folds over itself into tatters no broader than a finger; heavy linen falls in wide folds.
    Each point goes some way to the mean of its neighbours, the more the further below the belt. A smith's apron is hide and simulated stiff, it stays as it is."""
    if "apron" not in W.sheets or W.name.startswith("smith"): return D, N
    from scipy.sparse import csr_matrix, diags
    g = W.sheets["apron"]; n = len(g.V); at = np.full(len(W.V), -1); at[np.nonzero(used)[0]] = np.arange(int(used.sum())); i, j = np.concatenate([g.E[:, 0], g.E[:, 1]]), np.concatenate([g.E[:, 1], g.E[:, 0]]); A = csr_matrix((np.ones(len(i)), (i, j)), (n, n)); A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    w = (.6 * step(W.belt - .04, W.belt - .30, g.V[:, 1]))[:, None]; d = D[:, at[g.pick]].astype(np.float64).transpose(1, 0, 2).reshape(n, -1)
    for _ in range(times): d = d * (1 - w) + (A @ d) * w
    d = d.reshape(n, len(D), 3).transpose(1, 0, 2); D, N = D.copy(), N.copy(); D[:, at[g.ids]] = d[:, g.inv]
    for t in range(len(D)): N[t, at[g.ids]] = (vnorm(g.V + d[t], g.F) - W.R0["apron"])[g.inv]
    return D, N
def gain(W, clip, used):
    """How much of a small move of a resting point is left when the skeleton has bent it into place. In a deep bend a blend of bones squashes some places, and
    there large numbers mean little; without this they took all the shapes for themselves."""
    J, Wt = W.J[used], W.W[used]; R = clip["R"][:: max(1, len(clip["R"]) // 24)].astype(np.float64); return np.sqrt(np.mean([np.einsum("vij,vij->v", m, m) / 3 for m in (np.einsum("vk,vkij->vij", Wt, r[J]) for r in R)], 0))
def pouch(W, clip, D, used):
    """Purse and buckle lie on the cloth, never in it: each is carried stiffly by the patch of cloth under it and moved out until no fold covers it."""
    if not any(k in W.ride for k in RIGID): return D
    R, P = clip["R"].astype(np.float64), clip["P"].astype(np.float64); at = np.full(len(W.V), -1); at[np.nonzero(used)[0]] = np.arange(int(used.sum())); s = W.sheets["main"]; ids = s.pick; V, J, Wt = W.V[ids], W.J[ids], W.W[ids]; N0 = vnorm(s.V, s.F); hung = {}
    seated = P[:, 0, 1].mean() < .82 * W.rig.J[0, 1]
    for k in RIGID:
        if k not in W.ride: continue
        if seated and k == "purse":      # who sits has the purse under him or beside him: it would only stand off in the air, so it draws back into the body
            i = W.ride[k][0]; D[:, at[i]] = W.rig.J[IX["hips"]] + (W.V[i] - W.V[i].mean(0)) * .02 - W.V[i]; continue
        i = W.ride[k][0]; c = W.V[i].mean(0); rad = np.linalg.norm(W.V[i] - c, axis=1).max(); d = np.linalg.norm(s.V - c, axis=1); near_ = np.argsort(d)[:18]; n0 = N0[near_].mean(0); n0 /= np.linalg.norm(n0); up = np.array([0, 1.0, 0]) - n0 * n0[1]; up /= np.linalg.norm(up); hung[k] = (i, near_, np.nonzero(d < rad + (.14 if k == "purse" else .05))[0], s.V[near_].mean(0), np.stack([np.cross(up, n0), up, n0], 1), rad)
    for f in range(len(R)):
        M = np.concatenate([R[f], (P[f] - np.einsum("bij,bj->bi", R[f], W.rig.J))[..., None]], 2); m = np.einsum("vk,vkij->vij", Wt, M[J]); x = np.einsum("vij,vj->vi", m[:, :, :3], V + D[f][at[ids]]) + m[:, :, 3]; N = vnorm(x, s.F)
        for k, (i, near_, patch, c0, B0, rad) in hung.items():
            if k == "purse":      # it hangs from the belt by its top and stays plumb, whichever way its owner bends; before, it stood off sideways from a stooping woman
                n = N[near_].mean(0); n /= np.linalg.norm(n) + 1e-9; c = x[near_].mean(0); pu = np.einsum("ij,j->i", m[near_[0], :, :3], B0[:, 1]); pu /= np.linalg.norm(pu) + 1e-9; q = (W.V[i] - c0) @ B0; top = np.percentile(q[:, 1], 96); hook = c + (pu - n * (pu @ n)) * top; up = .12 * pu + .88 * np.array([0, 1.0, 0]); up -= n * (up @ n); up /= np.linalg.norm(up) + 1e-9; B = np.stack([np.cross(up, n), up, n], 1); c = hook - up * top
                e = (x[patch] - c) @ B; low = np.percentile(q[:, 2], 6); over = np.linalg.norm(e[:, :2] - q[:, :2].mean(0), axis=1) < rad * .82; lift_ = np.clip(e[over, 2].max() - low if over.any() else 0, 0, .045); y = c + (q + [0, 0, lift_ + .001]) @ B.T; mi = np.einsum("vk,vkij->vij", W.W[i], M[W.J[i]]); D[f][at[i]] = np.einsum("vij,vj->vi", np.linalg.inv(mi[:, :, :3] + np.eye(3) * 1e-6), y - mi[:, :, 3]) - W.V[i]; continue
            n = N[near_].mean(0); n /= np.linalg.norm(n) + 1e-9; c = x[near_].mean(0); up = np.einsum("ij,j->i", m[near_[0], :, :3], B0[:, 1]); up = .5 * up / (np.linalg.norm(up) + 1e-9) + .5 * np.array([0, 1.0, 0]); up -= n * (up @ n); up /= np.linalg.norm(up) + 1e-9; B = np.stack([np.cross(up, n), up, n], 1); q = (W.V[i] - c0) @ B0; e = (x[patch] - c) @ B; low = np.percentile(q[:, 2], 6); over = np.linalg.norm(e[:, :2] - q[:, :2].mean(0), axis=1) < rad * .82; lift_ = np.clip(e[over, 2].max() - low if over.any() else 0, 0, .045); y = c + (q + [0, 0, lift_ + .001]) @ B.T
            mi = np.einsum("vk,vkij->vij", W.W[i], M[W.J[i]]); D[f][at[i]] = np.einsum("vij,vj->vi", np.linalg.inv(mi[:, :, :3] + np.eye(3) * 1e-6), y - mi[:, :, 3]) - W.V[i]
    for k, v in hung.items():      # no twitching: the way out changes calmly
        a = at[v[0]]; D[:, a] = gaussian_filter1d(D[:, a], 2.2, axis=0, mode="wrap")
    return D
def squeeze(D, N, scale, K=0, goal=.013, most=16, care=None):
    """One movement's cloth as a few shapes with a curve each: as many as it takes to stay within `goal` metres, 16 at most (the engine's limit). `care` says how
    much a point counts: a hem may be a few centimetres off and nobody sees it, but a veil over a shoulder may not."""
    care = np.ones(D.shape[1], np.float32) if care is None else care.astype(np.float32); near_ = care > 1; X, Y = (a[::2].reshape(len(a[::2]), -1).astype(np.float32) for a in (D, N)); Z = X * np.repeat(care, 3); G = (Z @ Z.T).astype(np.float64); del Z; val, vec = np.linalg.eigh(G); order = np.argsort(-val)
    if K == 0:
        for K in [k for k in (4, 6, 8, 10, 12, 14) if k < most] + [most]:
            U = vec[:, order[:K]]; left = np.sqrt(((X - U @ (U.T @ X)).reshape(len(X), -1, 3) ** 2).sum(2)) * scale
            if np.percentile(left, 99) < goal and (not near_.any() or np.percentile(left[:, near_], 99) < goal * .6): break
    o = order[:K]; o = o[val[o] > 1e-9]; K = len(o); basis = (vec[:, o] / np.sqrt(val[o])).T @ X; size = np.abs(basis).max(1) + 1e-9; shapes = basis / size[:, None] * .1; inv = np.linalg.pinv(shapes.T); coef = X @ inv.T; nk = np.linalg.lstsq(np.concatenate([coef, np.eye(K) * 1e-3 * np.abs(coef).max()]), np.concatenate([Y, np.zeros((K, Y.shape[1]), np.float32)]), rcond=None)[0]
    Q = D.reshape(len(D), -1) @ inv.T; e_ = np.linalg.norm((D.reshape(len(D), -1) - Q @ shapes).reshape(len(D), -1, 3), axis=2) * np.minimum(care, 1); off = float(np.percentile(e_, 99)); return shapes.reshape(K, -1, 3), nk.reshape(K, -1, 3).astype(np.float32), Q.astype(np.float32), off * scale * 1000
WIDE = ("monk",)
def sleeves(W):
    """Wide sleeves are bells: with the arms down their lower edge hangs close beside the hips, and what hung there was tied to the trunk, so with folded hands it stayed behind at the belt
    like a torn rag. Whatever hangs together with the cuff below the armhole goes with the arm, upper or lower according to where it lies along it, and the deeper a point hangs below the
    arm, the freer it is to fall."""
    from scipy.sparse import csr_matrix; from scipy.sparse.csgraph import connected_components
    s, J0 = W.sheets["main"], W.rig.J; V = s.V; S = W.rig.scale; deep = np.zeros(len(V)); hangs = np.zeros(len(V), bool)
    for k, e in (("L", 1), ("R", -1)):
        a, b, c = J0[IX["arm" + k]], J0[IX["fore" + k]], J0[IX["hand" + k]]; q = lambda p, u, v: np.clip(((p - u) @ (v - u)) / ((v - u) @ (v - u)), 0, 1); x = V[:, 0] * e; split = b[1] - .165
        free = (x > .19) & ((V[:, 1] < split) | (x > .255)); E = s.E[free[s.E].all(1)]; n, lab = connected_components(csr_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(V), len(V))), directed=False); cuff = np.argmin(np.linalg.norm(V - c, axis=1)); bell = free & (lab == lab[cuff]); hangs |= bell
        mine = np.where(bell, 1.0, step(.165, .255, x) * (V[:, 1] >= split)); on = mine > 0; P = V[on]; d = np.linalg.norm(P - b - q(P, b, c)[:, None] * (c - b), axis=1); d1 = np.linalg.norm(P - a - q(P, a, b)[:, None] * (b - a), axis=1); fore = step(-.05, .05, (P - b) @ ((c - a) / np.linalg.norm(c - a)))
        deep[on] = np.maximum(deep[on], np.where(bell[on], np.minimum(d, d1), 0)); at = np.nonzero(on)[0]; rows = np.isin(s.inv, at); ids = s.ids[rows]; back = np.full(len(V), -1); back[at] = np.arange(len(at)); z_ = back[s.inv[rows]]; full = np.zeros((len(ids), len(NAMES))); [np.add.at(full, (np.arange(len(ids)), W.J[ids, z]), W.W[ids, z]) for z in range(4)]
        g = mine[on][z_]; full *= (1 - g)[:, None]; full[:, IX["arm" + k]] += g * (1 - fore[z_]); full[:, IX["fore" + k]] += g * fore[z_]; o = np.argsort(-full, 1)[:, :4]; w = np.take_along_axis(full, o, 1); W.J[ids], W.W[ids] = o, w / w.sum(1, keepdims=True); print(f"   {W.name}: {bell.sum()} points of the {k} sleeve hang free, up to {deep[bell].max() * S * 100:.0f} cm from the arm")
    W.far["main"] = np.maximum(W.paint("main", s), np.clip((deep - .065) * 1.5, 0, .40))
    # Belt and cord lie on the robe, not on the sleeves that hang beside it.
    base = np.concatenate([q.pick for n, q in W.sheets.items() if n != "main"] + [s.pick[~hangs]]); tr = cKDTree(W.V[base])
    for n, (ids, j, w) in W.ride.items():
        if n not in RIDE: continue
        d, j = tr.query(W.V[ids], k=6); w = 1 / (d + .004) ** 2; w /= w.sum(1, keepdims=True); W.ride[n] = (ids, base[j], w); full = np.zeros((len(ids), len(NAMES)))
        for z in range(6): np.add.at(full, (np.repeat(np.arange(len(ids)), 4), W.J[base[j[:, z]]].ravel()), (W.W[base[j[:, z]]] * w[:, z, None]).ravel())
        full[:, [IX[q] for q in ARMS]] = 0; o = np.argsort(-full, 1)[:, :4]; v = np.take_along_axis(full, o, 1); W.J[ids], W.W[ids] = o, v / v.sum(1, keepdims=True)
def shorter(s, belt, k):
    """A garment gathered up from below, so that it hangs only `k` times as far below the belt. Returns how it was."""
    was = s.V, s.EL, s.BL; V = s.V.copy(); low = V[:, 1] < belt; V[low, 1] = belt - (belt - V[low, 1]) * k; ln = lambda e: np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1); s.V, s.EL, s.BL = V, ln(s.E), ln(s.B); return was
def boil(name, clips, K=0, warm=1):
    """All movements of one villager: shapes_JOB, normals_JOB and w_JOB for each. Only the set of the movement that plays is ever drawn."""
    import hashlib, inspect
    W = Wardrobe(name); sleeves(W) if name in WIDE else None; W.R0 = {k: vnorm(s.V, s.F) for k, s in W.sheets.items()}; used = np.zeros(len(W.V), bool); [used.__setitem__(s.ids, True) for s in W.sheets.values()]; [used.__setitem__(q[0], True) for q in W.ride.values()]; out, most, worst, played = {}, 0, 0, []
    veiled = any(k in W.sheets for k in ("veil", "wimple")); room = W.far.get("main"); care = np.where(np.isin(W.part, ("veil", "wimple", "cowl")), 4.0, np.where((W.part == "main") & (W.V[:, 1] > W.belt + .05) & (any(k in W.sheets for k in ("veil", "wimple", "cowl"))), 3.0, 1.0))[used]
    for job, c in clips:
        # Who sits for long gets two rounds to settle and less room at the waist: a tunic that found a second way to lie there swelled up and snapped back.
        sits = job in SEATED and room is not None; turns = 2 if sits or job in LONG else warm; y = W.sheets["main"].V[:, 1]; W.far["main"] = np.where(y > W.belt - .03, np.minimum(room, .006), room) if sits else room
        # Who sweeps bent double has tucked her apron up into the belt: left long it hung before her like a sail, the broom caught it at every stroke, and the hand on the knee went through it or vanished behind it. Her veil is tied up as well; hanging down it covered face and shoulders like a sack.
        tucked = job in TUCKED and "apron" in W.far; full_ = W.far.get("apron"); W.far["apron"] = np.where(full_ > .02, .02 + (full_ - .02) * .40, full_) if tucked else full_
        if full_ is None: W.far.pop("apron")
        # Each movement is simulated once; the result is kept until the movement or the solver changes.
        code = hashlib.md5(b"".join(np.ascontiguousarray(c[k]).tobytes() for k in ("R", "P")) + inspect.getsource(Wardrobe).encode() + inspect.getsource(Sheet).encode() + frame.py_func.__code__.co_code + repr([(q, TOOLS.get(q)) for q in FEEL.get(job.split("_")[0], ())]).encode() * bool(FEEL.get(job.split("_")[0])) + str(turns).encode() + (b"waist" if sits else b"") + (b"veil" if veiled else b"") + (b"tucked40 short22 veil45" if tucked else b"") + (b"sleeves3" if name in WIDE else b"")).hexdigest()[:10]; f = root / "build/cloth_cache" / f"{name}@{job}.{code}.npz"
        if f.exists(): d = np.load(f); D, N = d["D"].astype(np.float32), d["N"].astype(np.float32)
        else:
            was = {q: shorter(W.sheets[q], y0, k) for q, y0, k in (("apron", W.belt, .22), ("veil", W.rig.J[IX["neck"]][1] + .02, .45)) if q in W.sheets} if tucked else {}; sim, M = W.sim(c, job, turns, rise=100 if veiled else 0)      # a veil has to be laid over neck and wimple with some care
            if not veiled and outside(W, c, sim["main"]) > .02: print(f"   {name}@{job}: a leg stands outside the skirt; dressed again standing up", flush=True); sim, M = W.sim(c, job, turns, rise=100)
            for q, o in was.items(): W.sheets[q].V, W.sheets[q].EL, W.sheets[q].BL = o
            D, N = W.to_rest(sim, M); D, N = D[:, used], N[:, used]; f.parent.mkdir(parents=True, exist_ok=True); [q.unlink() for q in f.parent.glob(f"{name}@{job}.*.npz")]; np.savez(f, D=D.astype(np.float16), N=N.astype(np.float16))
        D, N = iron(W, *calm(W, D, N, used), used); S, Ns, Q, off = squeeze(pouch(W, c, D, used), N, W.rig.scale, K, most=LIVELY.get(job, 8), care=care * gain(W, c, used)); played.append((c, S, Q)); W.far.update(apron=full_) if tucked else None; full, nfull = np.zeros((len(S), len(W.V), 3), np.float32), np.zeros((len(S), len(W.V), 3), np.float32); full[:, used], nfull[:, used] = S, Ns; out[f"shapes_{job}"], out[f"normals_{job}"], out[f"w_{job}"] = full, nfull, Q; most, worst = max(most, len(S)), max(worst, off)
    print(f"{name}: {len(clips)} movements in {most} shapes, 99% of points within {worst:.1f} mm of the simulation", flush=True); return dict(J=W.J.astype(np.uint8), W=np.round(W.W * 255).astype(np.uint8), lift=over_legs(W, played, used, lift(W, played, used)), **out)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("names", nargs="+"); a.add_argument("--clips", default=root / "build/clips"); a.add_argument("--out", default=root / "build/cloth"); a.add_argument("--only"); a.add_argument("--shapes", type=int, default=0, help="how many cloth shapes; 0 takes what it needs"); a.add_argument("--skip", default="", help="movements to leave out, comma separated"); q = a.parse_args(); Path(q.out).mkdir(parents=True, exist_ok=True)
    for n in q.names:
        t = time.time(); c = [(f.stem.split("@")[1], np.load(f)) for f in sorted(Path(q.clips).glob(f"{n}@*.npz")) if (f.stem.split("@")[1] == q.only if q.only else wanted(n, f.stem.split("@")[1])) and f.stem.split("@")[1] not in q.skip.split(",")]; o = boil(n, c, q.shapes); w = o["W"].astype(int); w[:, 0] += 255 - w.sum(1); o["W"] = np.clip(w, 0, 255).astype(np.uint8); np.savez_compressed(Path(q.out) / f"{n}.npz", **o); print(f"   {time.time() - t:.0f}s", flush=True)

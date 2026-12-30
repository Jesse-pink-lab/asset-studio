"""Cuts loose garments around a villager's body, ready to be draped by art/drape.py.

usage: python art/garment.py NAME [NAME ...]   ->  art/build/NAME_base.npz
Every garment is a quad sheet with pins (collar, belt, cuffs) and the places those pins are drawn to while the cloth settles.
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, gaussian_filter
from wardrobe import WEAR
root = Path(__file__).resolve().parent
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def smin(a, b, k):
    q = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return b * (1 - q) + a * q - k * q * (1 - q)

def nets(D, org, h):
    """Surface nets: one vertex per crossed cell, one quad per crossed grid edge, inside where D < 0."""
    n = np.array(D.shape) - 1; acc = np.zeros((*n, 3), np.float32); cnt = np.zeros(tuple(n), np.int16)
    cut = lambda o: D[o[0]:o[0] + n[0], o[1]:o[1] + n[1], o[2]:o[2] + n[2]]
    for ax in range(3):
        u, v = [k for k in range(3) if k != ax]
        for i in (0, 1):
            for j in (0, 1):
                a = [0, 0, 0]; a[u], a[v] = i, j; b = list(a); b[ax] = 1
                da, db = cut(a), cut(b); m = (da < 0) != (db < 0); t = da[m] / (da[m] - db[m])
                p = np.tile(np.array(a, np.float32), (len(t), 1)); p[:, ax] = t; acc[m] += p; cnt[m] += 1
    on = cnt > 0; idx = np.full(tuple(n), -1, np.int64); idx[on] = np.arange(on.sum())
    V = org + h * (np.argwhere(on) + acc[on] / cnt[on][:, None]); Q = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        lo = [slice(None)] * 3; hi = [slice(None)] * 3; lo[ax] = slice(0, -1); hi[ax] = slice(1, None)
        a, b = D[tuple(lo)] < 0, D[tuple(hi)] < 0; e = np.argwhere(a != b); inside = a[a != b]
        ok = (e[:, u] > 0) & (e[:, v] > 0) & (e[:, u] < n[u]) & (e[:, v] < n[v]); e, inside = e[ok], inside[ok]
        def c(du, dv): q = e.copy(); q[:, u] -= du; q[:, v] -= dv; return idx[q[:, 0], q[:, 1], q[:, 2]]
        f = np.stack([c(1, 1), c(0, 1), c(0, 0), c(1, 0)], 1); f[~inside] = f[~inside][:, ::-1]; Q.append(f)
    return V, np.concatenate(Q)

def neighbours(n, Q):
    e = np.concatenate([Q[:, [k, (k + 1) % Q.shape[1]]] for k in range(Q.shape[1])]); e = np.unique(np.sort(e, 1), axis=0)
    a = np.concatenate([e[:, 0], e[:, 1]]); b = np.concatenate([e[:, 1], e[:, 0]]); return a, b, np.maximum(np.bincount(a, minlength=n), 1)
def average(X, nb):
    a, b, c = nb; out = np.zeros_like(X); np.add.at(out, a, X[b]); return out / (c[:, None] if X.ndim > 1 else c)
def borders(n, Q):
    """Vertices on open edges."""
    e = np.concatenate([Q[:, [k, (k + 1) % Q.shape[1]]] for k in range(Q.shape[1])]); s = np.sort(e, 1); u, c = np.unique(s, axis=0, return_counts=True); m = np.zeros(n, bool); m[u[c == 1].ravel()] = True; return m
def trim(V, Q, keep):
    Q = Q[keep]; used = np.unique(Q); m = np.full(len(V), -1); m[used] = np.arange(len(used)); return V[used], m[Q], used
def biggest(V, Q):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    e = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]]]); _, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), False)
    return trim(V, Q, l[Q[:, 0]] == np.bincount(l[Q[:, 0]]).argmax())

class Body:
    def __init__(self, name):
        d = np.load(root / "build" / f"{name}_body.npz"); self.d = d; self.V = d["V"].astype(np.float64); self.F = d["tri"]; self.w = d["w"]; self.J = {str(n): p for n, p in zip(d["bones"], d["joints"])}
        a, b, c = (self.V[self.F[:, k]] for k in range(3)); fn = np.cross(b - a, c - a); N = np.zeros_like(self.V)
        for k in range(3): np.add.at(N, self.F[:, k], fn)
        self.N = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
        self.b = [str(n) for n in d["bones"]]; self.top = self.w.argmax(1)
    def of(self, *names): return np.isin(self.top, [self.b.index(n) for n in names])
    def distance(self, pts, mask):
        """Signed distance to part of the skin, taken from the tangent planes of the nearest points."""
        t = cKDTree(self.V[mask]); d, i = t.query(pts, k=3, workers=-1); s = np.einsum("nkc,nkc->nk", pts[:, None] - self.V[mask][i], self.N[mask][i]); near = np.abs(s).mean(1); sg = np.sign(s.sum(1)); return sg * np.where(d[:, 0] < 0.02, near, d[:, 0])
    def hull(self, ys, zc, mask):
        """Radius of the convex outline of the trunk by height and angle (angle 0 = front, towards +x)."""
        th = np.linspace(0, 2 * np.pi, 96, endpoint=False); dirs = np.stack([np.sin(th), np.cos(th)], 1); P = self.V[mask]; R = np.zeros((len(ys), len(th)))
        for k, y in enumerate(ys):
            p = P[np.abs(P[:, 1] - y) < 0.012]; q = p[:, [0, 2]] - [0, zc]; s = (q @ dirs.T).max(0)
            c = np.cos(th[:, None] - th[None]); R[k] = np.where(c > 0.05, s[None] / np.maximum(c, 0.05), 9).min(1)
        return th, R

def look(R, ys, yq, ang):
    """Bilinear lookup in a radius table wrapped in angle."""
    n = R.shape[1]; f = np.clip((yq - ys[0]) / (ys[1] - ys[0]), 0, len(ys) - 1.001); a = (ang / (2 * np.pi) * n) % n
    return map_coordinates(np.concatenate([R, R[:, :2]], 1), [f, a], order=1, mode="nearest")

def body_garment(B, g, h=0.0115):
    """Tunic, gown or habit: hull-shaped trunk, flared skirt and tapering sleeves joined into one sheet."""
    J = B.J; hem, wide, deep = g["hem"], g["wide"], g["deep"]; zc = 0.0
    trunk = B.of("hips", "spine", "chest", "thighL", "thighR") & (np.abs(B.V[:, 0]) < 0.24)
    ys = np.arange(0.80, 1.34, 0.01); th, R = B.hull(ys, zc, trunk & (B.V[:, 1] > 0.6)); R = gaussian_filter(R, (2.0, 1.2), mode=("nearest", "wrap"))
    ease = g.get("ease", 0.024); belt = g["belt"]
    lo, hi = np.array([-0.70, hem - 0.05, -0.50]), np.array([0.70, 1.56, 0.50]); n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]; X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); x, y, z = X.T
    ang = np.arctan2(x, z - zc); rho = np.hypot(x, z - zc)
    hip = 0.90; at = look(R, ys, np.maximum(y, hip), ang) + ease + g.get("full", 0.0) * smooth(1.30, 1.10, y + g.get("uneven", 0.0) * (np.sin(3 * ang + 1.0) + .7 * np.sin(5 * ang + 2.2) + .5 * np.sin(9 * ang)))      # uneven: the fullness begins higher here and lower there, or all folds start along one line as under a yoke
   
    s = np.clip((hip - y) / (hip - hem), 0, 1); el = wide * deep / np.sqrt((deep * np.sin(ang)) ** 2 + (wide * np.cos(ang)) ** 2)
    rad = at + (el - at) * (0.75 * s + 0.25 * s ** 0.5); dr = np.maximum(rho - rad, y - 1.30) * 0.95
    upper = B.of("chest", "spine", "armL", "armR") & (np.abs(B.V[:, 0]) < 0.27) & (B.V[:, 1] > 1.10)
    near = (y > 1.16); du = np.full(len(X), 0.5); q = B.distance(X[near], upper); du[near] = np.where(np.abs(q) > 0.05, np.abs(q), q) - g.get("top", ease * 0.8)    # far points can lie behind the cut end of an arm: count them as outside
    D = smin(dr, du, 0.03)
    tt = np.array([k for k, _ in g["sleeve"]]); rr = np.array([r for _, r in g["sleeve"]]); end = g["cuff"]; arms = {}
    for k in "LR":
        a, b = J["arm" + k], J["hand" + k]; L = np.linalg.norm(b - a); u = (b - a) / L; q = X - a; t = q @ u; c = np.clip(t, 0, 1.4 * L); d = np.linalg.norm(q - c[:, None] * u, axis=1) - np.interp(c / L, tt, rr); D = smin(D, d, 0.032); arms[k] = (a, u, L)
    D = gaussian_filter(D.reshape(n), 0.8); V, Q = nets(D, lo, h)
    # The neck opening is an egg-shaped hole seen from above: half width, reach to the back, reach to the front.
    nw, nb_, nf = g["neck"]; zn = J["neck"][2] - 0.004
    def hole(p): return np.sqrt((p[:, 0] / nw) ** 2 + ((p[:, 2] - zn) / np.where(p[:, 2] > zn, nf, nb_)) ** 2)
    def sleeves(p):
        """Station along each arm, and which points belong to it."""
        st, on = {}, {}
        for k, (a, u, L) in arms.items():
            q = p - a; s = q @ u; st[k] = s / L; on[k] = (np.linalg.norm(q - np.outer(s, u), axis=1) < np.interp(s / L, tt, rr) + 0.03) & (p[:, 0] * (1 if k == "L" else -1) > 0.20) & (s / L > 0.05)
        return st, on
    t, side = sleeves(V)
    out = (V[:, 1] < hem) | ((hole(V) < 1) & (V[:, 1] > 1.22))
    for k in "LR": out |= side[k] & (t[k] > end)
    V, Q, _ = biggest(*trim(V, Q, ~out[Q].any(1))[:2]); nb = neighbours(len(V), Q)
    # Even out the sheet, staying on the cut surface.
    for _ in range(12):
        V = V + 0.5 * (average(V, nb) - V); c = ((V - lo) / h).T; d = map_coordinates(D, c, order=1); G = np.stack([map_coordinates(D, c + e[:, None], order=1) - map_coordinates(D, c - e[:, None], order=1) for e in np.eye(3) * 0.5], 1) / h; V = V - G * (d / np.maximum((G ** 2).sum(1), 0.3))[:, None]
    e = borders(len(V), Q); t, side = sleeves(V)
    low = e & (V[:, 1] < hem + 0.04); V[low, 1] = hem; neck = e & (V[:, 1] > 1.22) & ~side["L"] & ~side["R"]
    q = hole(V[neck]); V[neck, 0] /= q; V[neck, 2] = zn + (V[neck, 2] - zn) / q
    pin = np.zeros(len(V)); goal = V.copy(); part = np.zeros(len(V), np.int32)      # part: 0 trunk, 1 left sleeve, 2 right sleeve
    band = np.zeros(len(V)); ring = np.zeros(len(V)); rows = np.zeros((len(V), 8))
    skin = B.of("chest", "neck", "armL", "armR", "spine"); near = neck.copy()
    for _ in range(2): near |= average(near.astype(float), nb) > 0.1
    # The collar lies on the skin.
    dn = B.distance(V[near], skin); _, i = cKDTree(B.V[skin]).query(V[near], k=6); nn = B.N[skin][i].mean(1); nn /= np.linalg.norm(nn, axis=1, keepdims=True); goal[near] -= nn * np.maximum(dn - g.get("lie", 0.0115), 0)[:, None]; pin[near] = 1
    if belt and g.get("cinch", 0.010) is not None:
        b = (np.abs(V[:, 1] - belt) < h * 1.05) & (np.hypot(V[:, 0], V[:, 2]) < 0.34) & ~side["L"] & ~side["R"]; an = np.arctan2(V[b, 0], V[b, 2] - zc)
        band[b] = 1; ring[b] = look(R, ys, np.full(b.sum(), belt), an) + g.get("cinch", 0.010); up = V[b, 1] - belt
        rows[b] = np.concatenate([np.tile([0, belt, zc, 0, 1, 0], (b.sum(), 1)), np.stack([up + g.get("lift", 0.0), up], 1)], 1)
    for q, k in enumerate("LR"):
        a, u, L = arms[k]; part[side[k]] = q + 1; m = side[k] & e & (t[k] > 0.3); V[m] += np.outer((end - t[k][m]) * L, u); goal[m] = V[m]
        if g.get("tight"):
            s1 = (V - a) @ u; m = side[k] & (s1 > end * L - 0.028); band[m] = 1; ring[m] = g["tight"]; rows[m] = np.concatenate([np.tile([*a, *u], (m.sum(), 1)), np.stack([s1[m] - g["push"], s1[m]], 1)], 1)
    return dict(V=V, Q=Q, pin=pin, goal=goal, part=part, band=band, ring=ring, rows=rows)

def field(B, h=0.010):
    """Signed distance to the whole body, as a grid the cloth can collide with."""
    lo, hi = np.array([-0.74, -0.02, -0.34]), np.array([0.74, 1.80, 0.34]); n = np.ceil((hi - lo) / h).astype(int) + 1; ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); m = ~np.isin(B.top, [B.b.index("head")]); m[17821:] = m[17821:]; d = B.distance(X, B.d["skin"] if "skin" in B.d.files else m)
    return gaussian_filter(np.clip(d, -0.08, 0.2).reshape(n), 0.7), lo, h

def make(name):
    import clothsim
    t0 = time.time(); B = Body(name); out = {}
    g = WEAR[name]["main"]; m = body_garment(B, g); t1 = time.time(); F = field(B); t2 = time.time()
    X, rest = clothsim.drape(m["V"], m["Q"], m["pin"], m["goal"], F, m["band"], m["ring"], m["rows"], **g.get("cloth", {}))
    for k, v in m.items(): out["main_" + k] = v
    np.savez_compressed(root / "build" / f"{name}_base.npz", **out); np.savez_compressed(root / "build" / f"{name}_cloth.npz", main=X)
    print(f"{name}: main {len(m['V'])} points, {int(m['pin'].sum())} pinned; cut {t1 - t0:.1f}s, field {t2 - t1:.1f}s, draped {time.time() - t2:.1f}s, still moving {rest * 100:.1f} cm/s", flush=True)
if __name__ == "__main__":
    for n in sys.argv[1:]: make(n)

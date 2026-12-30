"""Builds everything a villager wears or shows, fitted to their body: art/build/NAME_parts.npz.

usage: python art/outfit.py NAME [NAME ...]
Each part has V, F (triangles), c (flat studio colour), w (weights on the 17 bones), and a kind that tells the texturer where its colour comes from:
  photo = repainted studio views, straw / hair = tiles, hand = hand photographs, face = portrait texture, eye = iris photographs.
"""
import sys, time
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, map_coordinates, gaussian_filter1d
import clothsim
from body import GB, GH
from garment import Body, nets, neighbours, average, borders, trim, biggest, smooth, smin, body_garment, field, root
from wardrobe import WEAR
from cast import CAST, face_of
D2 = np.pi / 180
IRIS = {"blue": (0, 0), "hazel": (1, 0), "brown": (0, 1), "green": (1, 1)}      # quarter of art/refs/iris.png
tris = lambda Q: np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]) if Q.shape[1] == 4 else Q
def normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def sheet(P, wrap=False):
    """Quads for a grid of points P[row, column, 3], facing outwards for columns running anticlockwise seen from above and rows running down."""
    r, c = P.shape[:2]; i = np.arange(r * c).reshape(r, c); a = i[:-1]; b = i[1:]
    if wrap: n = np.roll(i, -1, 1); return P.reshape(-1, 3), np.stack([a, b, n[1:], n[:-1]], -1).reshape(-1, 4)
    return P.reshape(-1, 3), np.stack([a[:, :-1], b[:, :-1], b[:, 1:], a[:, 1:]], -1).reshape(-1, 4)
def relax(V, Q, n, k=0.5, keep=None):
    nb = neighbours(len(V), Q)
    for _ in range(n):
        d = k * (average(V, nb) - V); V = V + (d if keep is None else d * (1 - keep)[:, None])
    return V

class Figure:
    def __init__(self, name):
        self.name = name; self.B = B = Body(name); self.J = B.J; self.wear = WEAR[name]; self.parts = {}
        d = B.d; self.H, self.HF, self.Huv, self.Hw = d["head"].astype(np.float64), d["head_tri"], d["head_uv"], d["head_w"].astype(np.float64)
        self.skin = GB["skin"]; F = d["tri"]; self.F = F[self.skin[F].all(1)]
        # One closed skin: the body below the neck and the portrait head above it.
        hs = GH["skin_exterior"]; self.hs = hs; hf = self.HF[hs[self.HF].all(1)]; self.hf = hf; self.HN = normals(self.H, self.HF[GH["skin"][self.HF].all(1)])
        low = self.skin & ~GB["head"]; self.P = np.concatenate([B.V[low], self.H[hs]]); self.PN = np.concatenate([B.N[low], self.HN[hs]]); self.Pw = np.concatenate([B.w[low], self.Hw[hs]]); self.tree = cKDTree(self.P)
        H = self.H; ear = H[GH["ears"] & (H[:, 0] > 0)]; self.ear = ear.mean(0); self.brow = H[GH["middle_brow_region"]].mean(0); f = H[GH["forehead_region"]]; self.fore = f[f[:, 1] > np.percentile(f[:, 1], 92)].mean(0); self.chin = H[GH["chin_region"]].mean(0); self.top = H[hs][H[hs][:, 1].argmax()]; self.under = H[GH["chin_region"]][:, 1].min()
        sk = hs & (H[:, 1] > self.ear[1]); self.half = np.array([np.ptp(H[sk, 0]) / 2 - 0.012, 0, np.ptp(H[sk, 2]) / 2]); self.mid = (H[sk].min(0) + H[sk].max(0)) / 2
    def dist(self, X, far=0.06):
        """Signed distance to the skin."""
        d, i = self.tree.query(X, k=4, workers=-1); s = np.einsum("nkc,nkc->nk", X[:, None] - self.P[i], self.PN[i]).mean(1); return np.where(d[:, 0] < 0.02, s, np.sign(s) * d[:, 0])
    def grid(self, lo, hi, h, f):
        lo, hi = np.array(lo, float), np.array(hi, float); n = np.ceil((hi - lo) / h).astype(int) + 1; X = np.stack(np.meshgrid(*[lo[k] + h * np.arange(n[k]) for k in range(3)], indexing="ij"), -1); return f(X.reshape(-1, 3)).reshape(n), lo, h
    def shell(self, lo, hi, h, f, keep, blur=0.8, smoothing=8, edge=None):
        """The surface f = 0, cut down to where keep(points) > 0, with its cut edge pulled onto keep = 0."""
        D, lo, h = self.grid(lo, hi, h, f); D = gaussian_filter(D, blur); V, Q = nets(D, lo, h); V = relax(V, Q, 3); k = keep(V); V, Q, _ = biggest(*trim(V, Q, (k[Q] > 0).any(1))[:2]); e = borders(len(V), Q)
        for _ in range(4):
            q = V[e]; k = keep(q); g = np.stack([(keep(q + d) - keep(q - d)) / 0.002 for d in np.eye(3) * 0.001], 1); V[e] = q - np.clip(k / np.maximum((g ** 2).sum(1), 0.2), -h, h)[:, None] * g
        V = relax(V, Q, smoothing, 0.5, e.astype(float)); ring = V[e]; E = np.nonzero(e)[0]; t = cKDTree(ring); _, i = t.query(ring, k=5)
        for _ in range(3): V[E] = V[E] * 0.4 + V[E][i].mean(1) * 0.6 if len(E) > 6 else V[E]
        return V, Q
    def dressed(self, x):
        """Signed distance to the skin with the main garment on."""
        if not hasattr(self, "_worn"):
            low = self.P[:, 1] < self.J["neck"][1] + 0.05; P = np.concatenate([self.P[low], self.M]); self._worn = (P, np.concatenate([self.PN[low], normals(self.M, tris(self.MQ))]), cKDTree(P))
        P, N, t = self._worn; d, i = t.query(x, k=5, workers=-1); s = np.einsum("nkc,nkc->nk", x[:, None] - P[i], N[i]).mean(1); s = np.where(d[:, 0] < 0.02, s, np.sign(s) * d[:, 0]); s = np.where(d[:, 0] > 0.045, np.abs(s), s); far = x[:, 1] > self.J["neck"][1] - 0.02; out = s.copy(); out[far] = np.minimum(s[far], self.dist(x[far])); return out
    def worn_field(self, over=0.0, head=0.0):
        """Collision grid for cloth lying on the dressed body."""
        S, lo, hh = self.F0; S = S.copy(); a = np.maximum(np.floor((np.array([-0.40, 1.02, -0.32]) - lo) / hh).astype(int), 0); b = np.minimum(np.ceil((np.array([0.40, self.top[1] + 0.06, 0.32]) - lo) / hh).astype(int), np.array(S.shape)); X = np.stack(np.meshgrid(*[lo[k] + hh * np.arange(a[k], b[k]) for k in range(3)], indexing="ij"), -1); up = smooth(self.J["neck"][1] + 0.03, self.J["neck"][1] + 0.08, X[..., 1]); D = self.dressed(X.reshape(-1, 3)).reshape(X.shape[:3]); S[a[0]:b[0], a[1]:b[1], a[2]:b[2]] = np.minimum(S[a[0]:b[0], a[1]:b[1], a[2]:b[2]], D - over * (1 - up) - head * up); return S, lo, hh
    def tidy(self, V, Q, n=5):
        """Smooths the outline of a cut sheet."""
        e = borders(len(V), Q); E = np.nonzero(e)[0]; s = np.concatenate([Q[:, [k, (k + 1) % 4]] for k in range(4)]); k = np.sort(s, 1); u, c = np.unique(k, axis=0, return_counts=True); be = u[c == 1]; a = np.r_[be[:, 0], be[:, 1]]; b = np.r_[be[:, 1], be[:, 0]]; cnt = np.maximum(np.bincount(a, minlength=len(V)), 1)[:, None]; V = V.copy()
        for _ in range(n): m = np.zeros_like(V); np.add.at(m, a, V[b]); V[E] = 0.45 * V[E] + 0.55 * (m / cnt)[E]
        return V
    def weights(self, V, k=10, smoothQ=None, n=6):
        d, i = self.tree.query(V, k=k, workers=-1); a = 1 / (d + 0.004) ** 2; w = np.einsum("nk,nkb->nb", a / a.sum(1, keepdims=True), self.Pw[i])
        if smoothQ is not None:
            nb = neighbours(len(V), smoothQ)
            for _ in range(n): w = 0.5 * w + 0.5 * average(w, nb)
        return w / w.sum(1, keepdims=True)
    def bone(self, n, name): w = np.zeros((n, 17)); w[:, self.B.b.index(name)] = 1; return w
    def add(self, key, V, Q, color, w, kind="photo", rough=0.9, both=True, **extra):
        F = tris(Q); d, i = self.tree.query(V); N = normals(V, F); F = F if np.einsum("nc,nc->n", N, V - self.P[i]).sum() >= 0 or key in ("belt", "tie", "hat", "buckle", "purse") else F[:, ::-1]      # outsides face out
        self.parts[key] = dict(V=V.astype(np.float32), F=F.astype(np.int32), c=np.array(color, np.float32), w=w.astype(np.float32), kind=kind, rough=rough, both=both, **extra)
    def hem(self, V, Q, w, depth=0.012, thick=0.0028, where=None):
        """Turns open edges inwards so cloth has a visible thickness."""
        F = tris(Q); N = normals(V, F); E = np.concatenate([Q[:, [k, (k + 1) % Q.shape[1]]] for k in range(Q.shape[1])]); s = np.sort(E, 1); key = s[:, 0].astype(np.int64) * len(V) + s[:, 1]; u, inv, c = np.unique(key, return_inverse=True, return_counts=True); be = E[c[inv] == 1]
        if where is not None: be = be[where(V[be].mean(1))]
        if len(be) == 0: return V, F, w
        own = np.nonzero(c[inv] == 1)[0] % len(Q); own = own if where is None else own[where(V[E[c[inv] == 1]].mean(1))]
        ids = np.unique(be); m = np.full(len(V), -1); m[ids] = np.arange(len(ids)); inward = np.zeros((len(ids), 3)); mid = V[Q[own]].mean(1)
        for k in range(2): np.add.at(inward, m[be[:, k]], mid - V[be].mean(1))
        inward /= np.linalg.norm(inward, axis=1, keepdims=True) + 1e-9; a = V[ids] - N[ids] * thick; b = a + inward * depth - N[ids] * 0.0006; n = len(V); r1, r2 = n + m, n + len(ids) + m
        q = np.concatenate([np.stack([be[:, 1], be[:, 0], r1[be[:, 0]], r1[be[:, 1]]], 1), np.stack([r1[be[:, 1]], r1[be[:, 0]], r2[be[:, 0]], r2[be[:, 1]]], 1)])
        return np.concatenate([V, a, b]), np.concatenate([F, tris(q)]), np.concatenate([w, w[ids], w[ids]])

    # ---- Main garment ---------------------------------------------------------------------------------------------
    def main(self):
        g = self.wear["main"]; B = self.B; m = body_garment(B, g); self.F0 = field(B); X, _ = clothsim.drape(m["V"], m["Q"], m["pin"], m["goal"], self.F0, m["band"], m["ring"], m["rows"], **g.get("cloth", {}))
        X = relax(X, m["Q"], 1, 0.35); self.M, self.MQ, self.Mpart, self.M0 = X, m["Q"], m["part"], m["V"]
        w = self.garment_weights(X, m["V"], g); V, F, w2 = self.hem(X, m["Q"], w); self.add("main", V, F, g["color"], w2)
        t = trimesh.Trimesh(X, tris(m["Q"][(m["part"][m["Q"]] == 0).all(1)]), process=False); self.rays = trimesh.ray.ray_pyembree.RayMeshIntersector(t) if trimesh.ray.has_embree else t.ray
    def garment_weights(self, X, V0, g):
        """Skin weights near the body; below the hips the skirt follows both legs, more so towards the hem."""
        w = self.weights(X, 14, self.MQ, 10); b = self.B.b; hip = self.J["thighL"][1] + 0.03; hem = g["hem"]; y = X[:, 1]; low = smooth(hip + 0.05, hip - 0.12, y); s = np.clip((hip - y) / (hip - hem), 0, 1)
        side = smooth(-0.13, 0.13, X[:, 0]); long = hem < 0.3; leg = smooth(0.0, 0.75, s) * (0.52 if long else 0.66); shin = smooth(0.62, 0.15, y) * (0.5 if long else 0.0)
        k = np.zeros_like(w); k[:, b.index("hips")] = 1 - leg
        for q, f in (("L", side), ("R", 1 - side)): k[:, b.index("thigh" + q)] = leg * f * (1 - shin); k[:, b.index("shin" + q)] = leg * f * shin
        trunk = (self.Mpart == 0) if len(X) == len(self.Mpart) else np.ones(len(X), bool); low = low * trunk
        return w * (1 - low[:, None]) + k * low[:, None]
    def outline(self, y, th):
        """How far the main garment reaches from the body axis at heights y and angles th."""
        o = np.stack([np.sin(th) * 0.9, y, np.cos(th) * 0.9], 1); d = -np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], 1); loc, idx, _ = self.rays.intersects_location(o, d, multiple_hits=False); r = np.full(len(th), np.nan); r[idx] = np.hypot(loc[:, 0], loc[:, 2]); return r
    def trunk_w(self, V):
        k = cKDTree(self.M[self.Mpart == 0]); w = self.garment_weights(self.M, self.M0, self.wear["main"])[self.Mpart == 0]; d, i = k.query(V, k=8); a = 1 / (d + 0.003); return np.einsum("nk,nkb->nb", a / a.sum(1, keepdims=True), w[i])

    # ---- Belt, purse, apron ---------------------------------------------------------------------------------------
    def belt(self, color, wide=0.030, cord=False, tail=0.20, buckle=True, y=None, key="belt"):
        y = y or self.wear["main"]["belt"]; th = np.linspace(0, 2 * np.pi, 120, endpoint=False); rs = np.stack([self.outline(np.full(120, y + q), th) for q in np.linspace(-wide / 2, wide / 2, 5)]); r = np.nanmax(rs, 0); r = np.maximum(gaussian_filter1d(np.nan_to_num(r, nan=np.nanmean(r)), 3.0, mode="wrap"), 0); r = np.maximum(r, gaussian_filter1d(np.nanmin(rs, 0), 2, mode="wrap") + 0.002)
        pr = [(-1, -0.002), (-1, 0.0032), (-0.8, 0.0045), (0, 0.005), (0.8, 0.0045), (1, 0.0032), (1, -0.002)] if not cord else [(np.sin(a), 0.004 + 0.0075 * np.cos(a)) for a in np.linspace(-np.pi * 0.9, np.pi * 0.9, 9)]
        half = wide / 2 if not cord else 0.0085; sag = 0.006 * np.cos(th); P = np.stack([np.stack([np.sin(th) * (r + o), y + sag * 0 + s * half + np.zeros(120), np.cos(th) * (r + o)], 1) for s, o in pr[::-1]]); V, Q = sheet(P, True); self.add(key, V, Q, color, self.trunk_w(V), rough=0.6 if not cord else 0.9)
        front = r[0]; self.beltr = (th, r)
        if buckle:
            a, b = 0.021, wide / 2 + 0.006
            def f(p): q = np.abs(np.stack([p[:, 0], p[:, 1] - y], 1)) - [a, b]; box = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0); return np.hypot(np.abs(box), (p[:, 2] - front - 0.0075) * 0.9) - 0.0030
            D, lo, h = self.grid([-a - 0.008, y - b - 0.008, front - 0.002], [a + 0.008, y + b + 0.008, front + 0.016], 0.0018, f); V, Q = nets(D, lo, h); self.add("buckle", V, Q, (0.16, 0.15, 0.14), self.trunk_w(V), rough=0.4, both=False)
        if tail:
            # The loose end is tucked behind the belt and hangs beside the buckle.
            n = 14; t = np.linspace(0, 1, n); x = 0.05 + 0.012 * t; ys = y + 0.004 - tail * t; r2 = np.array([np.nanmax(self.outline(np.array([yy, yy - 0.01]), np.array([xx / front] * 2))) for xx, yy in zip(x, ys)]); r2 = np.maximum(gaussian_filter1d(np.nan_to_num(r2, nan=front), 1.5), r2) + 0.006; r2[0] = front + 0.007
            hw = (wide * 0.45 if not cord else 0.008) * np.where(t > 0.93, 0.6, 1); P = np.stack([np.stack([x + s * hw, ys, np.sqrt(np.maximum(r2 ** 2 - (x + s * hw) ** 2, 0.01)) + o], 1) for s, o in ((-1, -0.0015), (-1, 0.002), (1, 0.002), (1, -0.0015))], 1); V, Q = sheet(P); self.add("tail", V, Q, color, self.trunk_w(V), rough=0.6)
    def purse(self, color, at=0.95, size=(0.058, 0.064, 0.021)):
        y = self.wear["main"]["belt"] - 0.075; r = float(np.nanmax(self.outline(np.full(3, y), np.array([at - 0.1, at, at + 0.1])))) + 0.012; c = np.array([np.sin(at) * r, y, np.cos(at) * r]); R = np.array([[np.cos(at), 0, -np.sin(at)], [0, 1, 0], [np.sin(at), 0, np.cos(at)]])
        def f(p):
            q = (p - c) @ R.T; w = size[0] * (1 - 0.22 * smooth(-0.02, 0.07, q[:, 1])); bag = (np.abs(q[:, 0] / w) ** 3.2 + np.abs(q[:, 1] / size[1]) ** 3.2 + np.abs(q[:, 2] / size[2]) ** 2.4) ** (1 / 2.8); flap = np.maximum(np.maximum(np.abs(q[:, 0]) - size[0] * 0.93, np.abs(q[:, 1] - 0.026) - 0.040), np.abs(q[:, 2] - size[2] - 0.0015 + 0.12 * np.maximum(0, np.abs(q[:, 0]) - 0.03)) - 0.0035)
            return smin((bag - 1) * 0.026, flap, 0.003)
        D, lo, h = self.grid(c - 0.09, c + 0.09, 0.0045, f); V, Q = nets(gaussian_filter(D, 0.6), lo, h); self.add("purse", V, relaxQ(Q), color, self.bone(len(V), "hips"), rough=0.6, both=False)
    def apron(self, color, end=0.36, spread=0.24, top=None, bib=None, rough=0.9, tie=True):
        """A sheet hung over the front of the draped garment; `bib` = (height of its top edge, half width there)."""
        by = self.wear["main"]["belt"]; top = by + 0.012 if top is None else top; ys = np.arange(top, end, -0.012); cols = np.linspace(-1, 1, 41); P = []
        if bib: ys = np.concatenate([np.arange(bib[0], top, -0.012), ys])
        half = np.array([spread * (0.62 + 0.38 * smooth(top, end + 0.1, y)) if y <= top else bib[1] + (spread * 0.62 - bib[1]) * smooth(bib[0] - 0.05, top, y) for y in ys])
        rr = np.full((len(ys), 41), np.nan); base = self.outline(np.full(41, by), np.linspace(-1, 1, 41)); r0 = np.nanmean(base)
        TH = np.zeros((len(ys), 41))
        for i, (y, hw) in enumerate(zip(ys, half)):
            r0 = np.nanmean(self.outline(np.full(5, y), np.linspace(-0.3, 0.3, 5))) if i else r0; r0 = r0 if np.isfinite(r0) else 0.15; th = cols * min(hw / r0, 1.25); TH[i] = th; rr[i] = self.outline(np.full(41, y), th)
        gone = np.nonzero(ys < np.percentile(self.M[self.M[:, 1] < np.nanmin(self.M[:, 1]) + 0.10, 1], 50) + 0.055)[0]
        for i in gone: TH[i] = TH[gone[0] - 1]; own = self.outline(np.full(41, ys[i]), TH[i]); rr[i] = np.fmax(rr[gone[0] - 1] - 0.06 * (ys[gone[0] - 1] - ys[i]), own)
        bad = np.isnan(rr); rr[bad] = np.interp(np.nonzero(bad.ravel())[0], np.nonzero(~bad.ravel())[0], rr[~bad]); lift = gaussian_filter(rr, (2.0, 2.6), mode="nearest"); up = np.maximum(gaussian_filter(np.maximum(rr - lift, 0), (1.2, 1.2)) * 1.6, 0); r = np.maximum(lift + up, rr) + 0.006; r = gaussian_filter(r, (0.8, 0.8), mode="nearest"); r = np.maximum(r, rr + 0.0035)
        ripple = 0.004 * np.sin(cols * 11 + self.B.V[5, 0] * 90)[None] * smooth(by, end, ys)[:, None]; r += ripple; 
        # The apron presses the cloth behind it flat, so nothing pokes through.
        mp = self.parts["main"]; X = mp["V"].astype(np.float64); an, rho = np.arctan2(X[:, 0], X[:, 2]), np.hypot(X[:, 0], X[:, 2]); fy = (ys[0] - X[:, 1]) / 0.012; row = np.clip(fy, 0, len(ys) - 1.001); i0 = row.astype(int); ft = row - i0; lim = np.full(len(X), 9.0)
        for q in np.nonzero((fy > -1) & (fy < len(ys)) & (np.abs(an) < 1.3) & (rho < 0.5))[0]:
            u, v = i0[q], i0[q] + 1
            if TH[u, 0] < an[q] < TH[u, -1]: lim[q] = np.interp(an[q], TH[u], r[u]) * (1 - ft[q]) + np.interp(an[q], TH[v], r[v]) * ft[q] - 0.0045
        k = np.minimum(1, lim / np.maximum(rho, 1e-6)); X[:, 0] *= k; X[:, 2] *= k; mp["V"] = X.astype(np.float32)
        P = np.stack([np.sin(TH) * r, np.tile(ys[:, None], (1, 41)), np.cos(TH) * r], -1); V, Q = sheet(P); w = self.trunk_w(V); V, F, w = self.hem(V, Q, w, 0.010, 0.0024); self.add("apron", V, F, color, w, rough=rough)
        if tie: self.belt(color, 0.022, tail=0, buckle=False, key="tie", y=by + 0.003)
        if bib:
            # A strap round the neck, lying on the shoulders.
            a, b = P[0, 1], P[0, -2]; n = 34; t = np.linspace(0, 1, n); nk = self.J["neck"]; path = []
            for q in t: ang = (q - 0.5) * 2 * np.pi * 0.90; path.append([np.sin(ang) * 0.088, nk[1] + 0.012, nk[2] + 0.004 - np.cos(ang) * 0.075])
            path = np.array(path); k = np.clip(np.minimum(t, 1 - t) / 0.34, 0, 1); k = k * k * (3 - 2 * k); ends = np.where(t[:, None] < 0.5, a, b); L = ends * (1 - k)[:, None] + path * k[:, None]; allp = np.concatenate([self.P, self.M]); alln = np.concatenate([self.PN, normals(self.M, tris(self.MQ))]); tr = cKDTree(allp)
            for _ in range(14):
                L[1:-1] = L[1:-1] * 0.5 + (L[:-2] + L[2:]) * 0.25; d, i = tr.query(L, k=6); s = np.einsum("nkc,nkc->nk", L[:, None] - allp[i], alln[i]).max(1); nn = alln[i].mean(1); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9; L += nn * np.clip(0.013 - s, -0.004, 0.02)[:, None] * (np.minimum(t, 1 - t) > 0.02)[:, None]
            tan = np.gradient(L, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True); d, i = tr.query(L, k=8); nn = alln[i].mean(1); sd = np.cross(tan, nn); sd /= np.linalg.norm(sd, axis=1, keepdims=True) + 1e-9; nn = np.cross(sd, tan); S = np.stack([L - sd * 0.013, L - sd * 0.012 + nn * 0.0026, L + sd * 0.012 + nn * 0.0026, L + sd * 0.013], 1); V, Q = sheet(S); self.add("strap", V, Q, color, self.weights(V), rough=rough)

    # ---- Legs and feet --------------------------------------------------------------------------------------------
    def legs(self, color, top, bare=False):
        """Hose: the leg itself, a little fuller, from inside the shoe to above the hem."""
        top = max(top, 0.99) if self.wear["main"]["hem"] > 0.3 else top      # under a tunic the hose goes all the way up, so no movement can show an end
        B = self.B; m = self.skin & (B.V[:, 1] < top) & np.isin(B.top, [B.b.index(k) for k in ("thighL", "thighR", "shinL", "shinR", "footL", "footR", "hips")]); F = self.F[m[self.F].all(1)]; F = F[(B.V[F, 1].min(1) > (0.055 if not bare else -1))]; u = np.unique(F); r = np.full(len(B.V), -1); r[u] = np.arange(len(u)); V = B.V[u] + B.N[u] * (0.0035 if not bare else 0); self.add("hose", V, r[F], color, B.w[u], both=False)
    def shoes(self, color, height=0.135, sole=(0.05, 0.03, 0.02), loose=0.006):
        B = self.B; h = 0.0062
        for k, s in (("L", 1), ("R", -1)):
            m = self.skin & (B.V[:, 1] < height + 0.12) & (B.V[:, 0] * s > 0.0); P, N = B.V[m], B.N[m]; t = cKDTree(P); lo, hi = P.min(0) - 0.03, P.max(0) + 0.03; hi[1] = height + 0.03; lo[1] = -0.03
            def f(x):
                d, i = t.query(x, k=5, workers=-1); q = np.einsum("nkc,nkc->nk", x[:, None] - P[i], N[i]).mean(1); return np.where(d[:, 0] < 0.02, q, np.sign(q) * d[:, 0])
            D, lo, h = self.grid(lo, hi, h, f); D = gaussian_filter(D, 2.3) - loose - 0.0035; y = lo[1] + h * np.arange(D.shape[1])[None, :, None]; D = np.maximum(D, -(y - 0.001)); V, Q = nets(D, lo, h); V = relax(V, Q, 3); keep = lambda p: height + 0.012 * np.sin(p[:, 2] * 40) - p[:, 1]
            kk = keep(V); V, Q, _ = biggest(*trim(V, Q, (kk[Q] > 0).all(1))[:2]); e = borders(len(V), Q); V[e, 1] = height + 0.010 * np.sin(V[e, 2] * 40 + 1); V[:, 1] = np.maximum(V[:, 1], 0.0); w = np.zeros((len(V), 17)); an = smooth(0.075, 0.125, V[:, 1]); w[:, B.b.index("shin" + k)] = an; w[:, B.b.index("foot" + k)] = 1 - an
            V, F, w = self.hem(V, Q, w, 0.016, 0.003); c = np.tile(np.array(color, np.float32), (len(V), 1)); c[V[:, 1] < 0.010] = sole; self.add("shoe" + k, V, F, (0, 0, 0), w, rough=0.62, cv=c)

    # ---- Linen at the neck ----------------------------------------------------------------------------------------
    def collar(self, color, rise=0.016, low=None, neck=None):
        """The shirt or smock showing inside the neck opening."""
        J = self.J["neck"]; g = self.wear["main"]; nw, nb, nf = neck or (0.066, 0.056, 0.060); zn = J[2] - 0.004; gw, gb, gf = g["neck"]
        top = lambda p: J[1] + rise + 0.10 * np.clip(-(p[:, 2] - zn), -0.08, 0.08)
        def keep(p):
            q = np.sqrt((p[:, 0] / (gw + 0.014)) ** 2 + ((p[:, 2] - zn) / np.where(p[:, 2] > zn, gf + 0.016, gb + 0.014)) ** 2); a = (1 - q) * 0.08
            b = (np.sqrt((p[:, 0] / nw) ** 2 + ((p[:, 2] - zn) / np.where(p[:, 2] > zn, nf, nb)) ** 2) - 1) * 0.07 if neck else top(p) - p[:, 1]; b = np.minimum(b, J[1] + 0.022 - p[:, 1])
            return np.minimum(a, b)
        V, Q = self.shell([-0.17, J[1] - 0.17, -0.17], [0.17, J[1] + 0.10, 0.19], 0.0072, lambda x: self.dist(x) - 0.0026, keep, 0.5); w = self.weights(V); V, F, w = self.hem(V, Q, w, 0.010, 0.0022); self.add("collar", V, F, color, w)

    # ---- Headwear -------------------------------------------------------------------------------------------------
    def coif(self, color, thick=0.009, tie=True):
        e, f, H = self.ear, self.fore, self.H; A = np.array([f[2] + 0.004, f[1] - 0.004]); C = np.array([e[2] + 0.030, e[1] - 0.056]); low = e[1] - 0.074
        def keep(p):
            zy = p[:, [2, 1]]; d = C - A; n = np.array([d[1], -d[0]]); n /= np.linalg.norm(n); bow = 0.010 * np.sin(np.clip((zy[:, 1] - C[1]) / (A[1] - C[1]), 0, 1) * np.pi); front = (zy - A) @ n * (1 if n[0] < 0 else -1) + bow; base = zy[:, 1] - (low + (C[1] - low) * smooth(-0.02, C[0], zy[:, 0])); return np.minimum(front, base)
        lo, hi = [-0.13, low - 0.03, self.mid[2] - 0.16], [0.13, self.top[1] + 0.04, f[2] + 0.04]; puff = lambda x: 0.012 * smooth(0.0, -0.09, x[:, 2] - self.mid[2]) * smooth(e[1] - 0.09, e[1] - 0.02, x[:, 1]) + 0.0026 * np.sin(x[:, 0] * 70 + 3 * np.sin(x[:, 2] * 40)) * smooth(-0.02, -0.1, x[:, 2] - self.mid[2])
        V, Q = self.shell(lo, hi, 0.0068, lambda x: self.dist(x) - thick - puff(x), keep, 1.3, 6); w = self.weights(V); w[:] = 0; w[:, 4] = 1; V, F, w = self.hem(V, Q, w, 0.012, 0.0025); self.add("coif", V, F, color, w)
        if tie:
            K = np.array([self.chin[2] - 0.030, self.under - 0.006]); d = K - C; n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            def band(p): zy = p[:, [2, 1]]; return np.minimum(np.minimum(0.0055 - np.abs((zy - C) @ n), (zy - C) @ d / np.linalg.norm(d) + 0.012), 9)
            V, Q = self.shell([-0.12, self.under - 0.04, e[2] - 0.05], [0.12, e[1], self.chin[2] + 0.04], 0.0052, lambda x: self.dist(x) - 0.0036, band, 0.8, 3); self.add("ties", V, Q, color, self.bone(len(V), "head"))
    def hat(self, color, brim=0.150, crown=0.115, flare=(-0.018, 0.0), wave=0.010, kind="straw", tilt=-7.0, seed=1.0, rough=0.85, close=0.013, square=0.82):
        c = self.mid.copy(); rx, rz = self.half[0] + close, self.half[2] + close; base = self.fore[1] + 0.014; h = self.top[1] - base + 0.030; n = 84; th = np.linspace(0, 2 * np.pi, n, endpoint=False); P = []
        prof = [(0.02, 1.0), (0.22, 0.99), (0.42, 0.955), (0.60, 0.885), (0.75, 0.78), (0.87, 0.62), (0.95, 0.43), (0.99, 0.22), (1.01, 0.03)]
        for r, y in prof: P.append(np.stack([np.sin(th) * rx * r, np.full(n, y * h), np.cos(th) * rz * r], 1))
        for t in np.linspace(0.06, 1, 13): e = brim * t; y = flare[0] * t ** 1.5 + flare[1] * t ** 3 + wave * t ** 1.4 * (np.sin(th * 2 + seed) + 0.5 * np.sin(th * 3 + 2 * seed)); P.append(np.stack([np.sin(th) * (rx * 1.01 + e), y, np.cos(th) * (rz * 1.01 + e)], 1))
        up = np.stack(P); dn = up[::-1].copy(); dn[:, :, 1] -= 0.0032; dn[:, :, [0, 2]] *= 0.995; G = np.concatenate([up, dn[:-1]]); V, Q = sheet(G, True); a = tilt * D2; V = V @ np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]]); V += [c[0], base, c[2]]
        rad = np.repeat(np.concatenate([np.arange(len(P)), np.arange(len(P) - 1)[::-1]]), n) / (len(P) - 1); rl = np.concatenate([np.linalg.norm(up[0] - up[0], axis=1)[None]] + [np.linalg.norm(up[i + 1] - up[i], axis=1)[None] for i in range(len(P) - 1)]).cumsum(0) + 0.01; rl = np.concatenate([rl, rl[::-1][:-1]]).reshape(-1)
        self.add("hat", V, Q, color, self.bone(len(V), "head"), kind=kind, rough=rough, polar=np.stack([np.tile(th, len(G)), rl], 1).astype(np.float32))
    def veil(self, color, across=0.86, deep=0.58, over=0.010, weight=0.20):
        """A linen cloth over the head, pinned at the brow and left to fall on the shoulders."""
        f, e = self.fore, self.ear; h = 0.0115; ns, nt = int(across / h) | 1, int(deep / h); s = (np.arange(ns) - ns // 2) * h; t = np.arange(nt) * h; R = 0.118; cy = self.top[1] - R + 0.030; arc = R * np.pi / 2
        a = np.clip(s / R, -np.pi / 2, np.pi / 2); drop = np.maximum(np.abs(s) - arc, 0); X = np.sin(a) * R; Y = cy + np.cos(a) * R - drop; P = np.stack([np.tile(X, (nt, 1)), np.tile(Y, (nt, 1)), np.tile((f[2] + 0.010 - t)[:, None], (1, ns))], -1)
        # Beyond the back of the head the cloth already leans down, so it falls without folding over itself.
        back = np.maximum(t - 0.24, 0)[:, None]; P[..., 1] -= back * 0.86; P[..., 2] += back * 0.42; P[..., 0] *= 1 + 0.10 * np.sin(np.linspace(0, 1, nt))[:, None]; V, Q = sheet(P); Q = Q[:, ::-1]; ss, tt = np.tile(s, nt), np.repeat(t, ns); t0 = 0.30 * deep; inside = (np.abs(ss) / (across / 2)) ** 2.6 + (np.maximum(tt - t0, 0) / (deep - t0)) ** 2.6 < 1; Q = Q[inside[Q].all(1)]; P0 = V.copy(); V = self.tidy(V, Q, 8); front = tt < h * 1.5; V[front] = P0[front]; F = tris(Q)
        if normals(V, F)[ns // 2 + ns * 5][1] < 0: Q = Q[:, ::-1]
        S, lo, hh = self.worn_field(0.004, over)
        # The front edge follows the brow and runs down in front of the ears.
        pin = np.zeros(len(V)); goal = V.copy(); col = np.tile(np.arange(ns), nt); row = np.repeat(np.arange(nt), ns); m = (row < 2) & (np.abs(s[col]) < 0.150); u = s[col[m]] / 0.150; q = np.stack([np.sign(u) * (self.half[0] + 0.010) * np.sin(np.abs(u) ** 0.9 * np.pi / 2), f[1] + 0.006 - (f[1] - e[1] + 0.012) * np.abs(u) ** 2.0, f[2] + 0.004 - (f[2] - e[2] - 0.022) * np.abs(u) ** 1.9 - row[m] * h * 0.9], 1)
        for _ in range(12): d = self.dist(q); g = np.stack([self.dist(q + k) - self.dist(q - k) for k in np.eye(3) * 0.002], 1); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9; q -= g * (d - over)[:, None] * 0.7
        goal[m] = q; pin[m] = 1; X, _ = clothsim.drape(V, Q, pin, goal, (S, lo, hh), bend=0.10, weight=weight, gap=0.004, seconds=1.9, thick=0.006, friction=0.5, air=1.6, tight=0.25, sway=0.4)
        X, Q, _ = trim(X, Q, np.ones(len(Q), bool)); X = relax(X, Q, 1, 0.3); w = np.zeros((len(X), 17)); y = X[:, 1]; k = smooth(self.J["neck"][1] + 0.045, self.J["neck"][1] - 0.03, y); w[:, 4] = 1 - k; body = self.weights(X); body[:, 4] = 0; body /= body.sum(1, keepdims=True) + 1e-9; w += body * k[:, None]; V, F, w = self.hem(X, Q, w, 0.009, 0.0018); self.add("veil", V, F, color, w); self.veilX = X
    def wimple(self, color):
        """Linen wrapped under the chin and round the throat, loose enough to hang in swags."""
        e, J = self.ear, self.J["neck"]; A, C = np.array([self.chin[2] + 0.012, self.chin[1] + 0.004]), np.array([e[2] + 0.020, e[1] + 0.004]); d = C - A; n = np.array([-d[1], d[0]]) / np.linalg.norm(d); n *= np.sign(n[1]); bot = J[1] - 0.15; gw, gb, gf = self.wear["main"]["neck"]
        def keep(p): zy = p[:, [2, 1]]; return np.minimum(-((zy - A) @ n) + 0.006 * np.sin(np.clip((zy[:, 0] - C[0]) / (A[0] - C[0]), 0, 1) * np.pi), (1 - np.sqrt((p[:, 0] / (gw + 0.034)) ** 2 + ((p[:, 2] - J[2]) / np.where(p[:, 2] > J[2], gf + 0.050, gb + 0.034)) ** 2)) * 0.08 + 9 * np.maximum(0, p[:, 1] - J[1] - 0.03))
        full = lambda x: 0.0060 + 0.012 * smooth(J[1] + 0.09, J[1] + 0.03, x[:, 1]) * smooth(J[1] - 0.05, J[1] - 0.01, x[:, 1]) * smooth(-0.03, 0.05, x[:, 2]); V, Q = self.shell([-0.18, bot - 0.02, -0.17], [0.18, e[1] + 0.05, self.chin[2] + 0.05], 0.0072, lambda x: self.dressed(x) - full(x), keep, 1.0, 6); ed = borders(len(V), Q); nb = neighbours(len(V), Q); r = ed.astype(float)
        r = np.maximum(r, average(r, nb) > 0.1); S = self.grid([-0.24, bot - 0.05, -0.24], [0.24, e[1] + 0.12, 0.24], 0.008, self.dressed); X, _ = clothsim.drape(V, Q, r, V.copy(), S, bend=0.05, weight=0.18, gap=0.0045, seconds=0.9, thick=0.0045, friction=0.3, tight=0.3, sway=0.0); X = relax(X, Q, 1, 0.3); w = self.weights(X, smoothQ=Q); V, F, w = self.hem(X, Q, w, 0.008, 0.0018); self.add("wimple", V, F, color, w)
    def cowl(self, color, drop=0.17, tall=0.27, wide=0.152, weight=0.42, open_front=0.0):
        """A hood pushed back: a shoulder cape whose tall neck collapses into folds round the throat."""
        J, B = self.J["neck"], self.B; edge = J[1] - drop; k0 = J[1] + 0.02
        def f(p):
            s = self.dressed(p); cape = np.where(p[:, 1] > J[1] + 0.03, 0.2, s - 0.014); z = p[:, 2] - J[2] - 0.028 + 0.030 * smooth(k0, k0 + tall, p[:, 1]); tube = np.hypot(p[:, 0] / 0.98, z) - (wide - 0.035 * smooth(k0 + 0.05, k0 - 0.06, p[:, 1])); tube = np.maximum(tube, edge + 0.10 - p[:, 1]); return smin(cape, tube, 0.045)
        lo, hi = [-0.36, edge - 0.05, -0.26], [0.36, k0 + tall + 0.05, 0.27]; low = lambda p: p[:, 1] - (edge + 0.35 * np.maximum(0, 0.20 - np.hypot(p[:, 0], p[:, 2])) * 0 + 0.030 * smooth(0.05, 0.16, np.abs(p[:, 0]))); keep = lambda p: np.minimum(low(p), k0 + tall - 0.10 * smooth(-0.02, 0.12, p[:, 2]) - p[:, 1])
        D, lo, h = self.grid(lo, hi, 0.0105, f); D = gaussian_filter(D, 0.9); V, Q = nets(D, lo, h); V = relax(V, Q, 4); kk = keep(V); V, Q, _ = biggest(*trim(V, Q, (kk[Q] > 0).all(1))[:2]); V = relax(V, Q, 4); V = self.tidy(V, Q); S, l0, hh = self.worn_field(0.005)
        X, mv = clothsim.drape(V, Q, np.zeros(len(V)), V.copy(), (S, l0, hh), bend=0.45, weight=weight, gap=0.005, seconds=2.2, thick=0.0095, friction=0.75, air=1.4, tight=0.3, sway=0.5); X = relax(X, Q, 2, 0.4); w = self.weights(X, smoothQ=Q, n=12); w[:, 3] += w[:, 4]; w[:, 4] = 0; ch = smooth(0.0, 0.05, np.linalg.norm(X - J, axis=1) - 0.10)[:, None]; c = w.copy(); c[:] = 0; c[:, 2] = 1; w = w * 0.65 + c * 0.35; V, F, w = self.hem(X, Q, w, 0.012, 0.0032); self.add("cowl", V, F, color, w)

    def roll(self, color, at=0.40):
        """A sleeve rolled up into a thick, uneven band."""
        for s in "LR":
            a, b = self.J["arm" + s], self.J["hand" + s]; L = np.linalg.norm(b - a); u = (b - a) / L; c = a + u * L * at; x = np.cross(u, [0, 0, 1.0]); x /= np.linalg.norm(x); z = np.cross(x, u); n = 64; th = np.linspace(0, 2 * np.pi, n, endpoint=False); P = []
            for k in np.linspace(0, 2 * np.pi, 15, endpoint=False):
                r = 0.0605 + 0.0105 * np.cos(k) + 0.0022 * np.sin(th * 5 + 2 * np.cos(k)) + 0.0015 * np.sin(th * 9 + k); h = 0.020 * np.sin(k) + 0.0035 * np.sin(th * 2 + 1) + 0.0025 * np.sin(k * 3) * np.cos(th * 3); P.append(c + np.outer(np.sin(th) * r, x) + np.outer(np.cos(th) * r, z) + np.outer(h, u))
            P = np.stack(P + [P[0]]); V, Q = sheet(P, True); N = normals(V, tris(Q)); out = ((V - c) - np.outer((V - c) @ u, u)); Q = Q if (N * out).sum() > 0 else Q[:, ::-1]; self.add("roll" + s, V, Q, color, self.weights(V), both=False)

    def hair(self, bun=False, strands=900, long=0.060, seed=2, under=None):
        """A shell over the scalp as thick as the portrait shows, broken up by loose locks; long hair is pinned in a bun."""
        import hair as hm
        p, t, tone = hm.measure(face_of(self.name)); H = self.H; R = self.B.d["R"]; size = np.linalg.norm(R[0]); on = smooth(0.40, 0.80, p); N = hm.vnormals(H); n = N.copy()
        for _ in range(6): n = hm.avg(n)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9; low = smooth(self.ear[1] - 0.075, self.ear[1] - 0.030, H[:, 1]); th = np.clip(t, 0.003, 0.020) * size * on * (0.35 + 0.65 * low) - 0.0006; th = th if under is None else np.where(H[:, 1] > self.fore[1] + under, 0.0015, th); X = H + n * th[:, None]
        k = (p[self.HF].max(1) > 0.38) & GH["skin_exterior"][self.HF].all(1) & ~GH["ears"][self.HF].any(1); F = self.HF[k]; u = np.unique(F); r = np.full(len(H), -1); r[u] = np.arange(len(u)); lin = np.clip(tone, 0, 1) ** 2.2
        self.parts["hair"] = dict(V=X[u].astype(np.float32), F=r[F].astype(np.int32), uv=self.Huv[k].astype(np.float32), src=u, w=self.bone(len(u), "head").astype(np.float32), kind="face", c=lin.astype(np.float32), rough=0.55, both=False)
        # Loose locks lying along the comb direction.
        rng = np.random.default_rng(seed); area = np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1) * (p[F].mean(1) > 0.75) * (X[F][:, :, 2].mean(1) < self.fore[2] - 0.030) * (1 if under is None else X[F][:, :, 1].mean(1) < self.fore[1] + under - 0.012); f = rng.choice(len(F), strands, p=area / area.sum()); b = rng.dirichlet((1, 1, 1), strands); P0 = np.einsum("nk,nkc->nc", b, X[F[f]]); tr = cKDTree(X[u]); XN = n[u]; c = self.mid + [0, 0.01, 0]; seg = 6; L = np.zeros((strands, seg, 3)); L[:, 0] = P0; ln = long * rng.uniform(0.55, 1.25, strands); wob = rng.normal(0, 0.16, (strands, 1))
        for q in range(1, seg):
            g = hm.flow(L[:, q - 1], c); nn = XN[tr.query(L[:, q - 1])[1]]; sd = np.cross(nn, g); g = g + sd * wob * (1 + 0.4 * q); g /= np.linalg.norm(g, axis=1, keepdims=True); L[:, q] = L[:, q - 1] + g * (ln / (seg - 1))[:, None]; d, i = tr.query(L[:, q], k=4); nn = XN[i].mean(1); h = np.einsum("nkc,nkc->nk", L[:, q][:, None] - X[u][i], XN[i]).mean(1); lift = np.array([-0.0008, 0.0005, 0.0010, 0.0013, 0.0012, 0.0009])[q] * rng.uniform(0.6, 1.5, strands); L[:, q] -= nn * (h - lift)[:, None]
        nn = XN[tr.query(L.reshape(-1, 3))[1]].reshape(strands, seg, 3); g = np.gradient(L, axis=1); g /= np.linalg.norm(g, axis=2, keepdims=True) + 1e-9; sd = np.cross(g, nn); sd /= np.linalg.norm(sd, axis=2, keepdims=True) + 1e-9; w = np.array([0.45, 0.9, 1.0, 0.85, 0.55, 0.08]) * rng.uniform(0.0006, 0.0015, strands)[:, None]
        S = np.stack([L - sd * w[..., None], L + nn * 0.0007 * (w / w.max(1, keepdims=True))[..., None], L + sd * w[..., None]], 2); V = S.reshape(-1, 3); a = (np.arange(strands)[:, None, None] * seg + np.arange(seg - 1)[None, :, None]) * 3 + np.arange(2)[None, None]; a = a.reshape(-1); Q = np.stack([a, a + 1, a + 4, a + 3], 1); near = u[tr.query(np.repeat(P0, seg * 3, 0))[1]]; self.add("locks", V, Q, lin, self.bone(len(V), "head"), kind="lock", rough=0.5, root=near, shade=np.repeat(rng.uniform(0.80, 1.20, strands), seg * 3).astype(np.float32), along=np.tile(np.repeat(np.linspace(0, 1, seg), 3), strands).astype(np.float32), across=np.tile([0, 0.5, 1], strands * seg).astype(np.float32))
        if bun:
            back = H[GH["skin_exterior"] & (np.abs(H[:, 0]) < 0.02) & (np.abs(H[:, 1] - self.ear[1] - 0.004) < 0.012)][:, 2].min(); c = np.array([0, self.ear[1] - 0.004, back - 0.026]) ; a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 56, endpoint=False), np.linspace(0.02, np.pi - 0.02, 30)); r = 1 + 0.075 * np.sin(3 * a + 5.5 * b) + 0.02 * np.sin(17 * a + 9 * b); P = np.stack([np.sin(b) * np.cos(a) * 0.036 * r, np.sin(b) * np.sin(a) * 0.036 * r, -np.cos(b) * 0.029 * r], -1) + c; V, Q = sheet(P, True); N = normals(V, tris(Q)); Q = Q if (N * (V - c)).sum() > 0 else Q[:, ::-1]; near = np.nonzero(GH["skin_exterior"])[0]; near = near[cKDTree(H[near]).query(V)[1]]; self.add("bun", V, Q, lin, self.bone(len(V), "head"), kind="lock", rough=0.5, root=near, shade=np.tile(1 + 0.10 * np.sin(3 * a + 5.5 * b), 1).reshape(-1).astype(np.float32), along=(b / np.pi * 3 % 1).reshape(-1).astype(np.float32), across=((3 * a / 6.283 + 0.9 * b) * 3 % 1).reshape(-1).astype(np.float32))

    # ---- Skin, eyes, hair -----------------------------------------------------------------------------------------
    def bare(self, sleeve, neck_low):
        """Head and hands: only what the clothes leave visible."""
        B = self.B; H, HF = self.H, self.HF; k = GH["skin"][HF].all(1) & (H[HF, 1].min(1) > neck_low); u = np.unique(HF[k]); r = np.full(len(H), -1); r[u] = np.arange(len(u)); self.parts["head"] = dict(V=H[u].astype(np.float32), F=r[HF[k]].astype(np.int32), uv=self.Huv[k].astype(np.float32), src=u, w=self.Hw[u].astype(np.float32), kind="face", c=np.array([0.6, 0.4, 0.3], np.float32), rough=0.5, both=False)
        k = (GH["eye_interiors"][HF]).all(1); u = np.unique(HF[k]); r = np.full(len(H), -1); r[u] = np.arange(len(u)); uv = np.zeros((len(u), 2)); qx, qy = IRIS[CAST[self.name]["eyes"]]
        for sd in ("left_eye", "right_eye"):
            m = GH[sd][u]; ir = H[GH[sd] & GH["irises"]]; c = (ir.min(0) + ir.max(0)) / 2; wide = np.ptp(ir[:, 0]) / 0.455; uv[m] = np.stack([(qx + np.clip(0.5 + (H[u[m], 0] - c[0]) / wide, 0.03, 0.97)) / 2, 1 - (qy + np.clip(0.5 - (H[u[m], 1] - c[1]) / wide, 0.03, 0.97)) / 2], 1)
        self.parts["eyes"] = dict(uv=uv[r[HF[k]]].astype(np.float32), V=H[u].astype(np.float32), F=r[HF[k]].astype(np.int32), src=u, w=self.bone(len(u), "head").astype(np.float32), kind="eye", c=np.array([0.5, 0.45, 0.42], np.float32), rough=0.08, both=False)
        for s, sg in (("L", 1), ("R", -1)):
            a, b = self.J["arm" + s], self.J["hand" + s]; L = np.linalg.norm(b - a); t = (B.V - a) @ (b - a) / L / L; m = self.skin & (t > sleeve) & (B.V[:, 0] * sg > 0.2) & np.isin(B.top, [B.b.index("hand" + s), B.b.index("fore" + s), B.b.index("arm" + s)]); F = self.F[m[self.F].all(1)]; u = np.unique(F); r = np.full(len(B.V), -1); r[u] = np.arange(len(u)); self.parts["hand" + s] = dict(V=B.V[u].astype(np.float32), F=r[F].astype(np.int32), src=u, grip=B.d["G"][u].astype(np.float32), w=B.w[u].astype(np.float32), kind="hand", c=np.array([0.55, 0.34, 0.25], np.float32), rough=0.55, both=False)
def relaxQ(Q): return Q

def build(name):
    t0 = time.time(); f = Figure(name); f.main()
    for step in f.wear["steps"]:
        fn, kw = step[0], dict(step[1]) if len(step) > 1 else {}; t1 = time.time(); getattr(f, fn)(**kw)
    out = {}
    for k, p in f.parts.items():
        for a, b in p.items(): out[f"{k}/{a}"] = b
    np.savez_compressed(root / "build" / f"{name}_parts.npz", **out); print(f"{name}: " + ", ".join(f"{k} {len(p['F']) // 100 / 10}k" for k, p in f.parts.items()) + f"; {sum(len(p['F']) for p in f.parts.values()) // 1000}k triangles, {time.time() - t0:.0f}s", flush=True)
if __name__ == "__main__":
    for n in sys.argv[1:]: build(n)

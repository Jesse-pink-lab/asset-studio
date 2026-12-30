"""Animals from two photographs (side and front): solid, skeleton, movement and fur, written to assets/models/beasts/NAME.glb.

usage: python art/beasts.py NAME [NAME ...]
Points on the side photograph are given as (x, y) with x 0 = rump end, 1 = nose end and y 0 = ground, 1 = highest point.
The animal faces +Z with its left side towards +X. The side photograph shows its right side; the left is its mirror image.
"""
import sys, time
from pathlib import Path
import numpy as np, cv2, xatlas, fast_simplification, trimesh
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
import raster
from cutout import views as cut
from garment import nets, smooth
from glb import Glb, embed
root = Path(__file__).resolve().parent; out = root.parent / "assets/models/beasts"; (root / "tex").mkdir(exist_ok=True)
TAU = 2 * np.pi
def vnorm(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def seg(P, A):
    """Distance from points to a polyline, and the position along it (0 to number of pieces)."""
    best, at = np.full(len(P), 1e9), np.zeros(len(P))
    for k in range(len(A) - 1):
        a, b = A[k], A[k + 1]; d = b - a; t = np.clip(((P - a) @ d) / (d @ d + 1e-12), 0, 1); r = np.linalg.norm(P - a - t[:, None] * d, axis=1); m = r < best; best[m] = r[m]; at[m] = k + t[m]
    return best, at
def thickness(mask):
    """Signed distance to the outline, and for each point the radius of the largest disc in the shape that covers it."""
    d = edt(mask) - edt(~mask); R = np.zeros(mask.shape); top = d.max()
    for r in np.linspace(1, top, 34): core = d >= r; R[edt(~core) < r] = r if core.any() else 0
    return d, R
def smax(a, b, k): q = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1); return b * (1 - q) + a * q + k * q * (1 - q)

# Heights in metres; wide = lateral half-width as a share of the local side radius, by place: torso, neck, head, muzzle.
Q = {
 "horse": dict(H=2.05, pts=dict(head=(.854, .897), muzzle=(.945, .70), neck=(.631, .686), tail=(.115, .745), tip=(.045, .073), shoulder=(.646, .494), elbow=(.639, .40), knee=(.631, .274), fet=(.617, .111), hoof=(.639, .031), hip=(.186, .533), stifle=(.230, .437), hock=(.144, .303), hfet=(.149, .111), hhoof=(.178, .031)), belly=.375, off=0.077, half=0.2, top_off=1.45, wide=(.92, .50, .62, .70), legw=1.0, tail=(.105, .60, 0.9), ears=dict(cut=[(.845, .925), (.925, 1.02)], base=(.092, .905, .862), tip=(.105, 1.0, .885), w=.046, t=.40), tris=12000, tex=2048, stride=.33, pace=1.24, mane=True),
 "cow": dict(H=1.45, pts=dict(head=(.821, .881), muzzle=(.965, .72), neck=(.665, .787), tail=(.055, .90), tip=(.027, .192), shoulder=(.590, .554), elbow=(.583, .409), knee=(.572, .25), fet=(.563, .098), hoof=(.583, .028), hip=(.098, .671), stifle=(.136, .495), hock=(.098, .32), hfet=(.113, .098), hhoof=(.131, .028)), belly=.371, off=0.085, half=0.228, top_off=1.35, wide=(.95, .52, .66, .80), legw=1.0, tail=(.034, .52, 1.0), ears=dict(cut=None, base=(.135, .885, .805), tip=(.300, .850, .795), w=.052, t=.34, flat=True), horns=[(.075, .955, .835), (.150, .945, .845), (.205, .960, .865), (.235, 1.005, .885)], horn_cut=[(.825, .93), (.915, 1.02)], tris=12000, tex=2048, stride=.28, pace=1.42),
 "sheep": dict(H=.92, pts=dict(head=(.827, .91), muzzle=(.955, .80), neck=(.737, .77), tail=(.045, .72), tip=(.036, .27), shoulder=(.624, .51), elbow=(.616, .35), knee=(.613, .25), fet=(.613, .09), hoof=(.632, .03), hip=(.122, .49), stifle=(.138, .37), hock=(.089, .25), hfet=(.092, .09), hhoof=(.113, .03)), belly=.334, off=0.059, half=0.238, top_off=1.35, wide=(.96, .74, .60, .68), legw=1.0, tail=(.055, .52, 1.0), ears=dict(cut=None, base=(.105, .895, .815), tip=(.205, .905, .800), w=.040, t=.34, flat=True), tris=9000, tex=1024, stride=.27, pace=.98, wool=.010),
 "pig": dict(H=.85, pts=dict(head=(.781, .763), muzzle=(.945, .53), neck=(.698, .713), tail=(.025, .775), tip=(.018, .377), shoulder=(.601, .564), elbow=(.601, .426), knee=(.594, .264), fet=(.594, .102), hoof=(.612, .027), hip=(.119, .613), stifle=(.139, .439), hock=(.091, .289), hfet=(.105, .102), hhoof=(.128, .027)), belly=.396, off=0.123, half=0.218, top_off=1.0, wide=(.88, .80, .72, .62), legw=1.0, tail=(.018, .50, 1.0), ears=dict(cut=[(.80, .80), (.93, .93)], base=(.130, .875, .815), tip=(.215, .800, .895), w=.066, t=.26, flat=True), tris=8000, tex=1024, stride=.24, pace=.86),
 "dog": dict(H=.72, pts=dict(head=(.786, .879), muzzle=(.945, .800), neck=(.726, .696), tail=(.150, .666), tip=(.037, .089), shoulder=(.681, .534), elbow=(.659, .372), knee=(.647, .17), fet=(.645, .09), hoof=(.681, .032), hip=(.202, .555), stifle=(.269, .372), hock=(.154, .19), hfet=(.150, .09), hhoof=(.172, .032)), belly=.383, off=0.081, half=0.176, top_off=1.0, wide=(.66, .66, .70, .62), legw=1.0, tail=(.075, .60, 1.0), ears=dict(cut=[(.795, .95), (.88, 1.02)], base=(.085, .935, .800), tip=(.150, .955, .815), w=.040, t=.30, flat=True), tris=9000, tex=1024, stride=.34, pace=.62),
}
B = {
 "hen": dict(half=0.222, H=.46, head=(.88, .888), beak=(.998, .897), neck=(.769, .688), body=(.515, .531), tailbase=(.227, .706), legtop=(.481, .225), foot=(.49, .035), toe=(.668, .017), off=.089, wide=(.74, .70, .62, .16), comb=.955, tris=5000, legs=True),
 "cock": dict(half=0.21, H=.62, head=(.884, .813), beak=(.998, .844), neck=(.754, .616), body=(.633, .454), tailbase=(.442, .634), legtop=(.615, .215), foot=(.615, .023), toe=(.77, .02), off=.087, wide=(.78, .66, .58, .14), comb=.875, tris=6000, legs=True, tailw=.42),
 "goose": dict(half=0.2, H=.85, head=(.781, .924), beak=(.998, .891), neck=(.772, .607), body=(.494, .41), tailbase=(.10, .42), legtop=(.497, .215), foot=(.503, .024), toe=(.665, .02), off=.093, wide=(.95, .98, .92, .80), comb=None, tris=5000, legs=True),
 "duck": dict(half=0.44, H=.34, head=(.82, .84), beak=(.995, .60), neck=(.765, .60), body=(.50, .30), tailbase=(.10, .33), legtop=None, foot=None, toe=None, off=0, wide=(1.18, .92, .90, .95), comb=None, tris=5000, legs=False),
}

class Side:
    """The side silhouette at a workable scale, with everything that is read off it."""
    def __init__(self, name, H):
        (im, mk, box), (_, mf, bf) = cut(name); x, y, w, h = box; self.photo, self.box, self.fmask, self.fbox = im, box, mf, bf; self.s = H / h; self.H, self.L = H, w * self.s; self.name = name
        k = 420 / h; self.k = k; m = cv2.resize(mk[y:y + h, x:x + w].astype(np.float32), (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) > 0.5; self.pad = 24; m = np.pad(m, self.pad); self.m = m[::-1]; self.px = H / (h * k); self.rows, self.cols = m.shape      # row 0 = ground
    def yz(self):
        r, c = np.mgrid[0:self.rows, 0:self.cols]; return (r - self.pad + 0.5) * self.px, (c - self.pad + 0.5) * self.px
    def at(self, p): return np.array([p[0] * self.L, p[1] * self.H])     # metres along, metres up

def field2(d, R, wide, px):
    """Half-width squared from the outline distance: circular sections scaled by `wide`."""
    d, R = d * px, np.maximum(R * px, 1e-4); e = np.minimum(d, R); return wide ** 2 * np.where(d > 0, e * (2 * R - e), d * 2 * np.maximum(R, 0.05 * len(d) * px)) - np.where(d < 0, d * d, 0)
def lift(maps, zz, yy, px, pad, x, half=0.0):
    """Evaluates half-width maps on points: positive inside."""
    w2 = map_coordinates(maps, [yy / px + pad - 0.5, zz / px + pad - 0.5], order=1, mode="nearest"); a = np.abs(x) - half; return (w2 - a * a) / (np.sqrt(np.maximum(w2, 0)) + np.abs(a) + 0.012)
def spread(vals, pts, zz, yy, s):
    """Blends numbers given at a few places smoothly over the picture."""
    w = np.stack([np.exp(-((zz - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * s * s)) + 1e-9 for p in pts]); return np.tensordot(np.asarray(vals, float), w, 1) / w.sum(0)

def solid(sheet, parts, lo, hi, h, wool=0.0, seed=0, blend=0.02):
    """Union of the lifted parts as a mesh, plus the strength of every part at each vertex."""
    n = np.ceil((np.array(hi) - lo) / h).astype(int) + 1; ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]; X, Y, Z = np.meshgrid(*ax, indexing="ij"); P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1); D = None
    for f in parts.values(): v = f(P); D = v if D is None else smax(D, v, blend)
    D = gaussian_filter(D.reshape(n), 0.9)
    if wool: g = np.random.default_rng(seed); nz = gaussian_filter(g.normal(0, 1, n), 1.5); nz2 = gaussian_filter(g.normal(0, 1, n), 3.2); D = D + wool * (0.55 * nz / nz.std() + 0.6 * nz2 / nz2.std()) * smooth(0.36, 0.46, Y / sheet.H) * smooth(0.02, 0.0, np.abs(X) * 0) * (Z < parts_edge(sheet))
    V, F = nets(-D, np.array(lo), h); return V, np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
def parts_edge(sheet): return getattr(sheet, "face_z", 9)

def rot(ax, a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) if ax == 0 else np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) if ax == 1 else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def euler(r): return rot(0, r[0]) @ rot(1, r[1]) @ rot(2, r[2])
def quat(M):
    t = np.trace(M)
    if t > 0: s = np.sqrt(t + 1) * 2; return np.array([(M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s, s / 4])
    i = int(np.argmax(np.diag(M))); j, k = (i + 1) % 3, (i + 2) % 3; s = np.sqrt(M[i, i] - M[j, j] - M[k, k] + 1) * 2; q = np.zeros(4); q[i] = s / 4; q[j] = (M[j, i] + M[i, j]) / s; q[k] = (M[k, i] + M[i, k]) / s; q[3] = (M[k, j] - M[j, k]) / s; return q
class Rig:
    def __init__(self, bones, parents, joints): self.b, self.p, self.j = bones, parents, np.array(joints); self.zero()
    def zero(self): self.r = {n: np.zeros(3) for n in self.b}; self.move = np.zeros(3)
    def pose(self, soles=()):
        """World matrices; returns the lowest of the sole points given as (bone, offset)."""
        W, O = [], []
        for i, n in enumerate(self.b):
            M = euler(self.r[n]); p = self.p[i]; rel = self.j[i] - (self.j[p] if p >= 0 else 0)
            if p < 0: W.append(M); O.append(rel + self.move)
            else: W.append(W[p] @ M); O.append(O[p] + W[p] @ rel)
        return min((O[self.b.index(n)] + W[self.b.index(n)] @ np.array(o))[1] for n, o in soles) if soles else 0.0
    def clip(self, name, seconds, fn, soles=(), fps=24):
        n = int(round(seconds * fps)) + 1; T = np.linspace(0, seconds, n); R = {b: [] for b in self.b}; M = []
        for t in T:
            self.zero(); extra = fn(t, t / seconds * TAU) or 0.0
            if soles: self.move[1] = 0; self.move[1] = -self.pose(soles) + extra
            for b in self.b: R[b].append(quat(euler(self.r[b])))
            M.append(self.j[0] + self.move)
        tr = [(0, "translation", T, np.array(M))]
        for i, b in enumerate(self.b):
            q = np.array(R[b])
            for k in range(1, len(q)): q[k] = q[k] if q[k] @ q[k - 1] >= 0 else -q[k]
            if np.abs(q - [0, 0, 0, 1]).max() > 1e-5: tr.append((i, "rotation", T, q))
        self.zero(); return dict(name=name, tracks=tr)
def bump(x, mid, wide): d = (x - mid + np.pi) % TAU - np.pi; return np.exp(-(d * d) / (wide * wide))

def leaf(base, tip, w, t, flat, curl=0.35, n=18, m=12):
    """An ear: a tapering cupped blade from base to tip."""
    base, tip = np.array(base, float), np.array(tip, float); ax = tip - base; L = np.linalg.norm(ax); ax /= L; out_ = np.array([np.sign(base[0]), 0, 0.0]); face = np.array([0, 0.25 if flat else 0, 1.0]); sd = np.cross(face, ax); sd /= np.linalg.norm(sd); face = np.cross(ax, sd); P = []
    for k in range(n):
        q = k / (n - 1); r = w * (0.62 + 0.75 * q - 0.2 * q * q) * np.sqrt(max(1 - q ** 2.6, 0)) if k < n - 1 else 0.001; ring = []
        for a in np.linspace(0, TAU, m, endpoint=False): u, v = np.cos(a), np.sin(a); ring.append(base + ax * L * q + sd * u * r + face * (v * r * t * (0.55 if v > 0 else 1.0) - (1 - u * u) * r * curl * (v > 0)) + face * (-0.10 * L * q * q if not flat else 0) + np.array([0, -0.12 * L * q * q if flat else 0, 0]))
        P.append(ring)
    P = np.array(P); i = np.arange(n * m).reshape(n, m); a, b, c, d = i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]; F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]); V = P.reshape(-1, 3); N = vnorm(V, F); c0 = V.mean(0); return V, (F if (N * (V - c0)).sum() > 0 else F[:, ::-1])
def tube(pts, radii, m=10):
    P = np.array(pts, float); t = np.linspace(0, len(P) - 1, (len(P) - 1) * 6 + 1); C = np.stack([np.interp(t, np.arange(len(P)), P[:, k]) for k in range(3)], 1)
    for _ in range(4): C[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
    r = np.interp(t, np.arange(len(P)), radii); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); a = np.where(np.abs(T[:, 1:2]) > 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]); S = np.cross(T, a); S /= np.linalg.norm(S, axis=1, keepdims=True); U = np.cross(S, T); th = np.linspace(0, TAU, m, endpoint=False); G = C[:, None] + (S[:, None] * np.cos(th)[None, :, None] + U[:, None] * np.sin(th)[None, :, None]) * r[:, None, None]; n = len(C); i = np.arange(n * m).reshape(n, m); a, b, c, d = i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]; F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]); V = G.reshape(-1, 3); N = vnorm(V, F); return V, (F if (N * (V - np.repeat(C, m, 0))).sum() > 0 else F[:, ::-1])
def slim(V, F, n):
    if len(F) <= n: return V, F
    v, f = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=n, agg=5); return v.astype(np.float64), f.astype(np.int64)

def paint(S, meshes, tex, z0, depth_shift=1.0, lateral=None):
    """Unwraps the merged mesh and colours it from the two photographs."""
    V = np.concatenate([m[0] for m in meshes]); F, n, pid = [], 0, []
    for q, m in enumerate(meshes): F.append(m[1] + n); pid.append(np.full(len(m[0]), q)); n += len(m[0])
    F = np.concatenate(F); pid = np.concatenate(pid); N = np.concatenate([vnorm(m[0], m[1]) for m in meshes]); at = xatlas.Atlas(); at.add_mesh(V.astype(np.float32), F.astype(np.uint32), N.astype(np.float32)); co, po = xatlas.ChartOptions(), xatlas.PackOptions(); co.max_iterations = 3; co.normal_deviation_weight = 0.8; co.max_cost = 4; po.resolution = tex; po.padding = 4; at.generate(co, po); m, f, uv = at[0]; f = f.astype(np.int64)
    tid, bar = raster.fill((uv * tex)[f].astype(np.float64), tex, tex); ys, xs = np.nonzero(tid >= 0); t, w = f[tid[ys, xs]], bar[ys, xs].astype(np.float64); P = np.einsum("nk,nkc->nc", w, V[m][t]); Nn = np.einsum("nk,nkc->nc", w, N[m][t]); Nn /= np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-9; part = pid[m][t[:, 0]]
    im = S.photo.astype(np.float32) / 255; bx, by, bw, bh = S.box; s = S.s
    # Side photograph: pull samples in from the outline, and mirror the coat over the back and under the belly.
    d = edt(S.m); d = gaussian_filter(d, 2.0); gy, gx = np.gradient(gaussian_filter(edt(S.m) - edt(~S.m), 3.0)); px, pad = S.px, S.pad; look = lambda A, z, y: map_coordinates(A, [y / px + pad - 0.5, z / px + pad - 0.5], order=1, mode="nearest"); z, y = P[:, 2] + z0, P[:, 1].copy(); side = np.abs(Nn[:, 0]); want = 0.022 * S.H + 0.16 * S.H * depth_shift * np.clip((0.62 - side) / 0.62, 0, 1) ** 1.5 * np.clip(1 - np.abs(P[:, 0]) / (0.13 * S.H), 0, 1)
    if lateral is not None:
        la, on = lateral(P); want = np.where(on, 0.012 * S.H + 0.055 * S.H * np.clip((0.80 - side) / 0.80, 0, 1) * np.clip(1 - la / (0.045 * S.H), 0, 1), want)
    for _ in range(6): have = look(d, z, y) * px; step = np.clip(want - have, 0, None) * 0.7; a, b = look(gx, z, y), look(gy, z, y); r = np.hypot(a, b) + 1e-6; z, y = z + a / r * step, y + b / r * step
    u, v = bx + z / s, by + bh - y / s
    def grab(I, u, v): pad_ = -len(u) % 1024; a, b = (np.pad(q.astype(np.float32), (0, pad_), mode="edge").reshape(-1, 1024) for q in (u - 0.5, v - 0.5)); return np.concatenate([cv2.remap(I, i, j, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i, j in zip(np.array_split(a, len(a) // 8000 + 1), np.array_split(b, len(b) // 8000 + 1))]).reshape(-1, 3)[: len(u)]
    k = max(1.0, 0.8 * (S.H / S.box[3]) ** -1 / (tex * 0.8 / (S.H * 3.2))); src = cv2.GaussianBlur(im, (0, 0), 0.45 * k) if k > 1.4 else im; col = grab(src, u, v)
    # Front photograph for the face, chest and shins, where nothing stands in the way.
    fx, fy, fw, fh = S.fbox; sf = S.H * (S.__dict__.get("front_h", 1.0)) / fh; cx = fx + fw / 2; tri = np.concatenate([F]); A = np.stack([V[:, 0] / sf + cx, fy + fh - V[:, 1] / sf], 1); _, zb = raster.depth(A[tri].astype(np.float64), V[:, 2][tri].astype(np.float64), im.shape[1], im.shape[0]); zb = cv2.dilate(zb, np.ones((int(0.075 * S.H / sf) | 1, int(0.045 * S.H / sf) | 1), np.uint8)); uf, vf = P[:, 0] / sf + cx, fy + fh - P[:, 1] / sf; ui, vi = np.clip(uf.astype(int), 0, im.shape[1] - 1), np.clip(vf.astype(int), 0, im.shape[0] - 1); fd = edt(S.fmask) ; vis = (P[:, 2] > zb[vi, ui] - 0.075 * S.H) & (fd[vi, ui] > 5); wf = vis * smooth(0.55, 0.85, Nn[:, 2]) * smooth(3, 10, fd[vi, ui]); cf = grab(src, uf, vf); lab = lambda c: cv2.cvtColor(np.clip(c, 0, 1).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3); rgb = lambda c: cv2.cvtColor(c.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3); col = col * (1 - wf[:, None]) + cf * wf[:, None]
    for q, m_ in enumerate(meshes):
        if len(m_) > 2 and m_[2] is not None: g = part == q; col[g] = m_[2](P[g], Nn[g], col[g])
    img = np.zeros((tex, tex, 3), np.float32); img[ys, xs] = np.clip(col, 0, 1); from bake import dilate, bump as slopes; known = tid >= 0; full = dilate(img, known, 8); lum = full @ np.array([0.3, 0.59, 0.11], np.float32); gx, gy = slopes(lum, known, 7.0, 3.0); nn = np.stack([gx, gy, np.ones_like(gx)], -1); nn /= np.linalg.norm(nn, axis=2, keepdims=True); return m, f, uv, full, nn * 0.5 + 0.5, V, N, pid
def ao(V, N, F, reach, rays=48):
    r = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(V, F, process=False)); g = np.random.default_rng(1); o = np.zeros(len(V)); a = np.where(np.abs(N[:, :1]) > 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]]); T = np.cross(N, a); T /= np.linalg.norm(T, axis=1, keepdims=True); U = np.cross(N, T)
    for k in range(rays): u, p = (k + 0.5) / rays, 2.399963 * k + g.uniform(0, 6.28, len(V)); s = np.sqrt(u); D = T * (np.cos(p) * s)[:, None] + U * (np.sin(p) * s)[:, None] + N * np.sqrt(1 - u); hit = r.intersects_first(V + N * 0.004 + D * 0.002, D); h = hit >= 0; o += h * (np.linalg.norm(V[F[hit]].mean(1) - V, axis=1) < reach)
    return 1 - o / rays
def save(name, rig, made, W, clips, rough=0.85, bump_=0.6):
    m, f, uv, img, nrm, V, N, pid = made; F = f; o = ao(V[m], N[m], F, 0.25 * np.ptp(V[:, 1])); W = W[m]; W = W / W.sum(1, keepdims=True); W = np.pad(W, ((0, 0), (0, max(0, 4 - W.shape[1])))); j = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, j, 1); j = np.where(j < len(rig.b), j, 0); w /= w.sum(1, keepdims=True); q = np.floor(w * 255 + 0.5).astype(int); q[:, 0] += 255 - q.sum(1); c = np.ones((len(m), 4)); c[:, :3] = (0.42 + 0.58 * o)[:, None]; g = Glb(); out.mkdir(parents=True, exist_ok=True); path = out / f"{name}.glb"
    g.save(path, rig.b, rig.p, rig.j, [dict(V=V[m], N=N[m], uv=uv, F=F, c=c, J=j, W=np.clip(q, 0, 255), name="coat", material=0)], [dict(name="coat", doubleSided=False, pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=rough))], 1.0, clips)
    from PIL import Image
    for a, nm, sz in ((img, "coat", None), (nrm, "coat_n", (img.shape[0] // 2,) * 2)): i = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)); i = i.resize(sz, Image.LANCZOS) if sz else i; i.save(root / "tex" / f"beast_{name}_{nm}.jpg", quality=92, subsampling=0)
    embed(path, {0: dict(base=str(root / "tex" / f"beast_{name}_coat.jpg"), normal=str(root / "tex" / f"beast_{name}_coat_n.jpg"), strength=bump_)}); return len(F)

def quadruped(name):
    q = Q[name]; S = Side(name, q["H"]); H = S.H; p = {k: S.at(v) for k, v in q["pts"].items()}; yy, zz = S.yz(); M = S.m.copy(); px, pad = S.px, S.pad; z0 = (p["hoof"][0] + p["hhoof"][0]) / 2; G = np.stack([zz.ravel(), yy.ravel()], 1)
    for key in ("ears", "horn"):      # ears and horns are paired, so they come off the middle solid
        c = q["ears"]["cut"] if key == "ears" else q.get("horn_cut")
        if c: a, b = S.at(c[0]), S.at(c[1]); M &= ~((zz > a[0]) & (zz < b[0]) & (yy > a[1] + (zz - a[0]) * 0.0))
    # Which pixels are leg, tail or trunk.
    leg = lambda ks: np.array([p[k] for k in ks]); FL, HL = leg(("shoulder", "elbow", "knee", "fet", "hoof")), leg(("hip", "stifle", "hock", "hfet", "hhoof")); dF, tF = seg(G, FL); dH, tH = seg(G, HL); TL = np.array([p["tail"], (p["tail"] * 0.35 + p["tip"] * 0.65) + [-0.0, 0], p["tip"]]); dT, tT = seg(G, TL); tr, cutz, _ = q["tail"]; sh = M.shape; belly = q["belly"] * H
    tail = M & (dT.reshape(sh) < tr * H) & (dT.reshape(sh) < dH.reshape(sh) * cutz * 1.9) & (yy < p["tail"][1] + 0.05 * H) & (zz < p["tail"][0] + 0.10 * H); low = np.zeros(sh, bool); cols = zz[0]; bottom = np.where((M & ~tail).any(0), np.argmax(M & ~tail, 0) * px - pad * px, 9.0); legc = bottom < belly * 0.62; base = bottom.copy(); ok = ~legc & (bottom < 8) & (cols > p["hip"][0] - 0.02 * H) & (cols < p["shoulder"][0] + 0.45 * H)
    base[legc] = np.interp(cols[legc], cols[ok], bottom[ok]); base = np.where(cols < p["hhoof"][0] + 0.03 * H, np.maximum(base, p["stifle"][1] * 0.98), base); base = gaussian_filter(np.where(base > 8, 0, base), 3) if ok.any() else base; trunk = M & ~tail & (yy > base[None] - 0.004); legs = {}
    for nm, d, t, A, up in (("F", dF, tF, FL, 0.120), ("B", dH, tH, HL, 0.150)):
        d, t = d.reshape(sh), t.reshape(sh); lim = np.interp(t, [0, 1, 1.6, 2, 4], [up * 0.92 * H, up * 0.86 * H, 0.115 * H, 0.105 * H, 0.12 * H]); other = (dH if nm == "F" else dF).reshape(sh); legs[nm] = M & ~tail & (d < lim) & (d < other)
    # Lateral widths.
    w = q["wide"]; kmap = spread([w[0], w[0], w[0] * 0.96, w[1], w[2], w[3]], [p["hip"] + [0, 0.05 * H], (p["hip"] + p["shoulder"]) / 2, p["shoulder"], (p["neck"] + p["head"]) / 2, p["head"], p["muzzle"]], zz, yy, 0.13 * H); d, R = thickness(trunk); R = gaussian_filter(np.where(trunk, R, 0), 9) / np.maximum(gaussian_filter(trunk.astype(float), 9), 0.02); R = np.maximum(R, d); kmap = kmap * (1 + (q["half"] * H / np.sqrt(field2(d, R, kmap, px).max()) - 1) * smooth(p["neck"][0] + 0.06 * H, p["shoulder"][0] - 0.05 * H, zz)); mapT = field2(d, R, kmap, px); mapT = gaussian_filter(mapT, 1.6); half = np.sqrt(max(mapT.max(), 0))
    maps = {}
    for nm in "FB":
        dl, Rl = thickness(legs[nm]); Rl = gaussian_filter(np.where(legs[nm], Rl, 0), 4) / np.maximum(gaussian_filter(legs[nm].astype(float), 4), 0.02); maps[nm] = gaussian_filter(field2(dl, np.maximum(Rl, dl), q["legw"], px), 1.0)
    dt, Rt = thickness(tail); mapA = gaussian_filter(field2(dt, np.maximum(gaussian_filter(np.where(tail, Rt, 0), 4) / np.maximum(gaussian_filter(tail.astype(float), 4), 0.02), dt), 0.85, px), 1.0)
    off = q["off"] * H; toff = off * q["top_off"]; leg_x = lambda y: off + (toff - off) * smooth(0.30 * H, 0.58 * H, y); ev = lambda mp: (lambda P: lift(mp, P[:, 2] + z0, P[:, 1], px, pad, P[:, 0])); parts = dict(trunk=ev(mapT), tail=ev(mapA))
    for nm in "FB": parts["leg" + nm] = (lambda mp: lambda P: lift(mp, P[:, 2] + z0, P[:, 1], px, pad, np.abs(P[:, 0]) - leg_x(P[:, 1])))(maps[nm])
    S.face_z = p["head"][0] - z0 - 0.02 * H if name == "sheep" else 9; h = H / 118; lo, hi = [-max(half, off + 0.12 * H) - 0.06 * H, -0.03 * H, -z0 - 0.04 * H], [max(half, off + 0.12 * H) + 0.06 * H, 1.04 * H, S.L - z0 + 0.04 * H]; V, F = solid(S, parts, lo, hi, h, q.get("wool", 0) , 3, 0.022 * H); V[:, 1] = np.maximum(V[:, 1], 0); V, F = slim(V, F, q["tris"]); meshes = [(V, F, None)]
    e = q["ears"]
    ht = cKDTree(V)
    def root_(b): q_ = V[ht.query(b, k=6)[1]].mean(0); return np.array([q_[0], q_[1], q_[2]]) + (np.array([0, b[1], b[2]]) - np.array([0, q_[1], q_[2]])) * 0.15 - np.array([np.sign(b[0]) * 0.010 * H, 0.006 * H, 0])
    for sd in (1, -1): b0 = np.array([e["base"][0] * H * 0.72 * sd, e["base"][1] * H, e["base"][2] * S.L - z0]); t0_ = np.array([e["tip"][0] * H * 0.80 * sd, e["tip"][1] * H, e["tip"][2] * S.L - z0]); b = root_(b0); t = b + (t0_ - b0) * 1.05; meshes.append((*leaf(b, t, e["w"] * H * 0.62, e["t"], e.get("flat", False)), None))
    if "horns" in q:
        for sd in (1, -1): r = [0.020 * H, 0.018 * H, 0.013 * H, 0.003 * H]; pts = np.array([[a[0] * H * sd, a[1] * H, a[2] * S.L - z0] for a in q["horns"]]) * [0.92, 1, 1]; pts += root_(pts[0]) - pts[0]; top_h = pts[:, 1].max(); low_h = pts[:, 1].min(); meshes.append((*tube(pts, r), lambda P, N, c: np.array([0.80, 0.74, 0.62]) * (1 - 0.72 * smooth(low_h + 0.55 * (top_h - low_h), top_h, P[:, 1]))[:, None] * (0.9 + 0.1 * np.sin(P[:, 0] * 260))[:, None]))
    # Skeleton.
    j = lambda k, x=0.0: [x, p[k][1], p[k][0] - z0]; top = [0, (p["shoulder"][1] + p["hip"][1]) / 2 + 0.06 * H, 0.0]; bones, par, joints = ["body", "neck", "head", "tail"], [-1, 0, 1, 0], [top, j("neck"), j("head"), j("tail")]
    for f_, ks in (("F", ("shoulder", "knee", "fet")), ("B", ("stifle", "hock", "hfet"))):
        for s_, sx in (("L", 1), ("R", -1)):
            for n_, k in zip(("up", "low", "hoof"), ks): bones.append(n_ + f_ + s_); par.append(0 if n_ == "up" else len(bones) - 2); joints.append(j(k, float(leg_x(p[k][1])) * sx))
    rig = Rig(bones, par, joints); made = paint(S, meshes, q["tex"], z0, 1.0, lambda P: (np.abs(np.abs(P[:, 0]) - leg_x(P[:, 1])), P[:, 1] < belly * 0.96)); V, pid = made[5], made[7]; A = {k: f(V) for k, f in parts.items()}; s2 = 0.016 * H; ex = {k: np.exp(np.clip(v / s2, -30, 30)) for k, v in A.items()}; tot = sum(ex.values()) + 1e-12; W = np.zeros((len(V), len(bones))); ix = bones.index; zy = np.stack([V[:, 2] + z0, V[:, 1]], 1); share = {k: v / tot for k, v in ex.items()}
    nv = p["head"] - p["neck"]; ln = np.linalg.norm(nv); t = (zy - p["neck"]) @ (nv / ln) / ln; ahead = smooth(-0.35, 0.40, t) * smooth(p["shoulder"][0] - 0.02 * H, p["neck"][0] + 0.10 * H, zy[:, 0] + 0.25 * (zy[:, 1] - p["neck"][1])); hv = p["muzzle"] - p["head"]; th = (zy - p["head"]) @ (hv / np.linalg.norm(hv)) / np.linalg.norm(hv); hd = np.clip(np.maximum(smooth(0.72, 1.08, t), smooth(-0.15, 0.22, th) * (zy[:, 0] > p["neck"][0] + 0.06 * H)), 0, 1) * (ahead > 0.3); nk = ahead * (1 - hd); T = share["trunk"]; W[:, ix("head")] += T * hd; W[:, ix("neck")] += T * nk; W[:, 0] += T * np.clip(1 - hd - nk, 0, 1); W[:, ix("tail")] += share["tail"]
    for f_, A2, (a, b) in (("F", FL, (p["knee"][1], p["fet"][1])), ("B", HL, (p["hock"][1], p["hfet"][1]))):
        y = V[:, 1]; low = smooth(a + 0.05 * H, a - 0.05 * H, y); hf = smooth(b + 0.03 * H, b - 0.03 * H, y); upk = smooth(p["shoulder" if f_ == "F" else "hip"][1] + 0.05 * H, p["elbow" if f_ == "F" else "stifle"][1] - 0.02 * H, y)
        for s_, sx in (("L", 1), ("R", -1)): m = share["leg" + f_] * smooth(-0.015 * H, 0.015 * H, V[:, 0] * sx); W[:, 0] += m * (1 - upk); W[:, ix("up" + f_ + s_)] += m * upk * (1 - low); W[:, ix("low" + f_ + s_)] += m * upk * low * (1 - hf); W[:, ix("hoof" + f_ + s_)] += m * upk * low * hf
    W[pid > 0] = 0; W[pid > 0, ix("head")] = 1; soles = [("hoof" + a + b, (0, -p["fet" if a == "F" else "hfet"][1], z_)) for a in "FB" for b in "LR" for z_ in (-0.02 * H, 0.05 * H)]
    # Movement: one step pattern, four phase offsets.
    def step(l, a, reach, lift_):
        ph = a % TAU; fr = l[0] == "F"; sw = bump(ph, 1.45 * np.pi, 0.78); hip = -reach * np.cos(ph) - (0.05 if fr else -0.04) - 0.16 * sw; k = lift_ * sw * (1 if fr else -0.72) + 0.02; rig.r["up" + l][0] = hip - (0 if fr else -0.24 * sw); rig.r["low" + l][0] = k; rig.r["hoof" + l][0] = -(hip + k) * 0.8 + 0.5 * sw * (1 if fr else 0.7)
    re, pace = q["stride"], q["pace"]; r = rig.r; nj = p["neck"][1]; reachlen = ln + np.linalg.norm(hv) * 0.75; up = np.arctan2(nv[1], nv[0]); down = float(np.clip(np.arcsin(np.clip((nj - 0.05 * H) / reachlen, 0, 1)) + up, 0, 2.0))
    def walk(t, a):
        step("BL", a, re, 0.9); step("FL", a - TAU * 0.25, re, 0.95); step("BR", a - np.pi, re, 0.9); step("FR", a - TAU * 0.75, re, 0.95); rig.r["body"][:] = [0.012 * np.sin(2 * a), 0.02 * np.sin(a), 0.022 * np.sin(a)]; rig.r["neck"][:] = [0.05 + 0.055 * np.sin(2 * a + 0.6), 0.03 * np.sin(a), 0]; rig.r["head"][0] = -0.03 * np.sin(2 * a + 0.6); rig.r["tail"][:] = [0.08, 0, 0.16 * np.sin(a)]
    def graze(t, a):
        chew, pull = np.sin(a * 12), max(0, np.sin(4 * a)) ** 4; step("BL", 0.2, 0.05, 0); step("FL", 2.6, 0.12, 0); step("BR", 2.8, 0.05, 0); step("FR", 0.3, 0.12, 0); rig.r["neck"][:] = [down * 0.86 - 0.05 * pull, 0.13 * np.sin(a), 0]; rig.r["head"][:] = [-down * 0.22 + 0.03 * chew + 0.07 * pull, 0.08 * np.sin(a + 1), 0.05 * np.sin(2 * a)]; rig.r["tail"][:] = [0.04, 0, 0.42 * np.sin(5 * a) * smooth(0.2, 0.9, np.sin(a * 0.5 + 2) ** 2)]
    def idle(t, a):
        step("BL", 0.1, 0.03, 0); step("FL", 3.0, 0.03, 0); step("BR", 2.9, 0.03, 0); step("FR", 0.2, 0.03, 0); rig.r["neck"][:] = [0.05 + 0.05 * np.sin(a), 0.4 * np.sin(a) * abs(np.sin(a * 0.5 + 0.6)), 0]; rig.r["head"][:] = [0.04 * np.sin(2 * a), 0.24 * np.sin(a - 0.3), 0.05 * np.sin(2 * a)]; rig.r["tail"][:] = [0.05, 0, 0.36 * np.sin(6 * a) * smooth(0.3, 1, np.sin(a * 0.5) ** 2)]
    def trot(t, a):
        step("BL", a, re * 1.35, 1.3); step("FR", a - 0.2, re * 1.35, 1.35); step("BR", a - np.pi, re * 1.35, 1.3); step("FL", a - np.pi - 0.2, re * 1.35, 1.35); rig.r["neck"][0] = 0.04 * np.sin(2 * a); rig.r["tail"][:] = [0.5, 0, 0.35 * np.sin(2 * a)]; return H * 0.03 * (0.5 + 0.5 * np.cos(2 * a))
    clips = [rig.clip("walk", pace, walk, soles), rig.clip("graze", 8, graze, soles), rig.clip("idle", 7, idle, soles), rig.clip("trot", pace * 0.55, trot, soles)]; n = save(name, rig, made, W, clips); return n, S, half

def bird(name):
    q = B[name]; S = Side(name, q["H"]); H = S.H; p = {k: S.at(q[k]) for k in ("head", "beak", "neck", "body", "tailbase") }; yy, zz = S.yz(); M = S.m.copy(); px, pad = S.px, S.pad; z0 = p["body"][0]; w = q["wide"]
    if q["legs"]: lt, ft, toe = S.at(q["legtop"]), S.at(q["foot"]), S.at(q["toe"]); M &= ~((yy < lt[1]) & (np.abs(zz - lt[0]) < 0.40 * H)) | (yy > lt[1]); z0 = lt[0]
    pts, vals = [p["body"], p["tailbase"], p["neck"], p["head"], p["beak"]], [w[0], q.get("tailw", w[0] * 0.55), w[1], w[2], w[2] * 0.8]; kmap = spread(vals, pts, zz, yy, 0.13 * H)
    if name == "cock": kmap = np.where(zz < p["tailbase"][0], kmap * smooth(p["tailbase"][0] - 0.55 * H, p["tailbase"][0], zz) * 0.6 + 0.12, kmap)
    if q["comb"]: kmap = kmap * (1 - (1 - w[3] / w[2]) * smooth(q["comb"] * H - 0.012 * H, q["comb"] * H + 0.012 * H, yy)); wat = (yy < p["head"][1] - 0.045 * H) & (zz > p["head"][0] - 0.01 * H) & (yy > p["neck"][1]); kmap = np.where(wat, kmap * 0.55, kmap)
    d, R = thickness(M); R = gaussian_filter(np.where(M, R, 0), 7) / np.maximum(gaussian_filter(M.astype(float), 7), 0.02); kmap = gaussian_filter(kmap, 3); kmap *= 1 + (q["half"] * H / np.sqrt(field2(d, np.maximum(R, d), kmap, px).max()) - 1) * smooth(p["neck"][0] + 0.10 * H, p["body"][0], zz) * smooth(p["tailbase"][0] - 0.05 * H, p["tailbase"][0] + 0.18 * H, zz); mp = gaussian_filter(field2(d, np.maximum(R, d), kmap, px), 1.2); half = np.sqrt(mp.max()); parts = dict(core=lambda P: lift(mp, P[:, 2] + z0, P[:, 1], px, pad, P[:, 0])); h = H / 105; V, F = solid(S, parts, [-half - 0.05 * H, -0.03 * H, -z0 - 0.04 * H], [half + 0.05 * H, 1.04 * H, S.L - z0 + 0.04 * H], h, 0, 1, 0.01 * H); V, F = slim(V, F, q["tris"]); meshes = [(V, F, None)]; own = [None]
    if q["legs"]:
        im = S.photo.astype(np.float32) / 255; bx, by, bw, bh = S.box; at = (ft + lt) / 2; c = im[int(by + bh - at[1] / S.s) - 3:int(by + bh - at[1] / S.s) + 4, int(bx + at[0] / S.s) - 3:int(bx + at[0] / S.s) + 4].reshape(-1, 3).mean(0); skin = lambda P, N, col: c * (0.86 + 0.16 * np.sin(P[:, 1] * 900 / (H / 0.46)) * (np.abs(N[:, 1]) < 0.6))[:, None] * (0.8 + 0.2 * smooth(0, 0.03, P[:, 1]))[:, None]
        for sd in (1, -1):
            x = q["off"] * H * sd; r = 0.020 * H if name != "goose" else 0.017 * H; a = [x, lt[1] + 0.05 * H, 0]; f = [x * 1.03, 0.030 * H, ft[0] - lt[0]]; meshes.append((*tube([a, [x, (lt[1] + ft[1]) / 2, (ft[0] - lt[0]) * 0.4 - 0.004], f], [r * 1.9, r, r * 0.95]), skin)); own.append("L" if sd > 0 else "R"); L = toe[0] - ft[0]
            for an, l2 in ((0.0, 1.0), (0.52, 0.86), (-0.52, 0.86), (np.pi, 0.42)): meshes.append((*tube([f, [f[0] + np.sin(an) * L * l2 * 0.5, 0.020 * H, f[2] + np.cos(an) * L * l2 * 0.5], [f[0] + np.sin(an) * L * l2, 0.007 * H, f[2] + np.cos(an) * L * l2]], [r * 0.9, r * 0.72, r * 0.3], 8), skin)); own.append("L" if sd > 0 else "R")
            if name == "goose":
                an = np.linspace(-0.52, 0.52, 9); rim = np.stack([f[0] + np.sin(an) * L * 0.84, np.full(9, 0.012 * H), f[2] + np.cos(an) * L * 0.84], 1); W1 = np.concatenate([[[f[0], 0.026 * H, f[2]]], rim]); f1 = np.stack([np.zeros(8, int), np.arange(1, 9), np.arange(2, 10)], 1); W2 = W1 - [0, 0.005 * H, 0]; meshes.append((np.concatenate([W1, W2]), np.concatenate([f1, f1[:, ::-1] + 10]), skin)); own.append("L" if sd > 0 else "R")
    by_ = p["body"][1]; j = lambda k: [0, p[k][1], p[k][0] - z0]; bones, par, joints = ["body", "neck", "head"], [-1, 0, 1], [[0, by_, 0], j("neck"), j("head")]
    if q["legs"]: bones += ["legL", "legR"]; par += [0, 0]; joints += [[q["off"] * H, lt[1] + 0.04 * H, 0], [-q["off"] * H, lt[1] + 0.04 * H, 0]]
    rig = Rig(bones, par, joints); made = paint(S, meshes, 1024, z0, 0.8); V, pid = made[5], made[7]; zy = np.stack([V[:, 2] + z0, V[:, 1]], 1); nv = p["head"] - p["neck"]; ln = np.linalg.norm(nv); t = (zy - p["neck"]) @ (nv / ln) / ln; nk = smooth(-0.40, 0.45, t) * smooth(p["neck"][0] - 0.26 * H, p["neck"][0] - 0.06 * H, zy[:, 0]); hd = smooth(0.62, 1.0, np.maximum(t, (zy[:, 0] - p["head"][0]) / (0.12 * H) + 0.8 * (zy[:, 1] > p["neck"][1] + 0.5 * nv[1]))) * (nk > 0.2); W = np.zeros((len(V), len(bones))); W[:, 2] = hd; W[:, 1] = nk * (1 - hd); W[:, 0] = np.clip(1 - hd - W[:, 1], 0, 1)
    for i, o in enumerate(own):
        if o: W[pid == i] = 0; W[pid == i, bones.index("leg" + o)] = 1
    k = H; clips = []
    if q["legs"]:
        def walk(t, a): rig.r["legL"][0] = 0.62 * np.cos(a); rig.r["legR"][0] = -0.62 * np.cos(a); rig.move[1] = -0.030 * k * abs(np.cos(a)); rig.r["body"][2] = 0.06 * np.sin(a); d = np.sin(2 * a); rig.r["neck"][0] = 0.2 * d; rig.r["head"][0] = -0.2 * d
        def peck(t, a): d = max(0, np.sin(a)) ** 0.6 * (0.72 + 0.28 * max(0, np.sin(7 * a))); rig.r["body"][0] = 0.52 * d; rig.r["neck"][0] = 1.25 * d; rig.r["head"][0] = 0.2 * d; rig.r["legL"][0] = rig.r["legR"][0] = -0.52 * d
        def idle(t, a): s = np.sin(2 * a); d = np.sign(s) * min(1, abs(s) * 6); rig.r["neck"][1] = 0.5 * d; rig.r["head"][:] = [0.08 * np.sin(3 * a), 0.35 * d, 0.1 * d]
        clips = [rig.clip("walk", 0.62, walk), rig.clip("peck", 2.6, peck), rig.clip("idle", 4, idle)]
    else:
        def swim(t, a): rig.r["body"][:] = [0.025 * np.sin(2 * a), 0.03 * np.sin(a), 0.035 * np.sin(a + 1)]; rig.move[1] = 0.012 * k * np.sin(2 * a); rig.r["neck"][:] = [0.06 * np.sin(2 * a), 0.22 * np.sin(a), 0]; rig.r["head"][1] = 0.24 * np.sin(a - 0.4)
        def dabble(t, a): d = smooth(0.1, 0.6, np.sin(a)); rig.r["body"][0] = 0.32 * d; rig.r["neck"][0] = 1.5 * d + 0.08 * np.sin(9 * a) * d; rig.r["head"][0] = 0.3 * d
        clips = [rig.clip("swim", 3.2, swim), rig.clip("dabble", 3.6, dabble)]
    return save(name, rig, made, W, clips, 0.7), S, half
if __name__ == "__main__":
    for n in sys.argv[1:]:
        t0 = time.time(); c, S, half = quadruped(n) if n in Q else bird(n); print(f"{n}: {c} triangles, {S.L:.2f} x {S.H:.2f} m, {2 * half:.2f} m wide, {time.time() - t0:.0f}s", flush=True)

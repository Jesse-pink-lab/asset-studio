"""The studio: straight-on cameras round a solid, grey clay pictures of it, and contact sheets.

third_party/venv/Scripts/python.exe factory/studio.py SOLID.npz SHEET.png      looks at any .npz with V and F
"""
import sys
from pathlib import Path
import numpy as np, cv2
from numba import njit, prange
from PIL import Image
from scipy import ndimage
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "art"))
from raster import depth

def vnorm(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(fn[:, k], 3), len(V)) for k in range(3)], 1); return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def slim(V, F, n, agg=4):
    """Fewer triangles, same outline."""
    import fast_simplification
    if len(F) <= n: return V, F
    v, f = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=int(n), agg=agg)
    if len(f) > 1.15 * n:
        # A crumpled spot that cannot be thinned out eats all the triangles, and the rest is flattened for it (an apple became a shard). The solid modeller
        # goes by distance instead and keeps the shape closed; the tolerance is sought that just gives the number wanted.
        import manifold3d
        m = manifold3d.Manifold(manifold3d.Mesh64(vert_properties=np.ascontiguousarray(V, np.float64), tri_verts=np.ascontiguousarray(F, np.uint64)))
        if m.num_tri() > 0:
            size, lo, hi = np.ptp(V, 0).max(), 1 / 4000, 1 / 20
            for _ in range(10): mid = (lo * hi) ** 0.5; lo, hi = (mid, hi) if m.simplify(size * mid).num_tri() > n else (lo, mid)
            q = m.simplify(size * hi).to_mesh64(); v, f = np.asarray(q.vert_properties)[:, :3], np.asarray(q.tri_verts)
    return v.astype(np.float64), f.astype(np.int64)
def shade(V, N, F, rays=48, reach=0.35):
    """How open each point is to the sky and the room: 1 free, 0 buried. `reach` is a share of the largest side."""
    import trimesh
    r = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(V, F, process=False)); size = np.ptp(V, 0).max(); g = np.random.default_rng(1); out = np.zeros(len(V)); a = np.where(np.abs(N[:, :1]) > 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]]); T = np.cross(N, a); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12; B = np.cross(N, T); mid = V[F].mean(1); far = reach * size; eps = 2e-3 * size
    for k in range(rays):
        u, p = (k + 0.5) / rays, 2.399963 * k + g.uniform(0, 6.28, len(V)); s = np.sqrt(u); D = T * (np.cos(p) * s)[:, None] + B * (np.sin(p) * s)[:, None] + N * np.sqrt(1 - u); hit = r.intersects_first(V + N * eps, D); h = hit >= 0; d = np.linalg.norm(mid[hit] - V, axis=1); out += np.where(h, np.clip(1 - d / far, 0, 1) ** 0.5, 0)
    return 1 - out / rays

def unbury(V, F, ao, least=0.14):
    """A point that lies right under a strap or inside a joint is dark, but nobody sees it: it takes the light of its neighbours, or it would cast a wide false shadow over its board."""
    _, w = np.unique(np.round(V, 5), axis=0, return_inverse=True); w = w.ravel(); e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); a = ao.copy(); known = a >= least
    for _ in range(6):
        if known.all(): break
        q = known[e[:, 1]]; t = np.bincount(e[q, 0], a[e[q, 1]], len(V)); n = np.bincount(e[q, 0], minlength=len(V)); q = known[e[:, 0]]; t += np.bincount(e[q, 1], a[e[q, 0]], len(V)); n += np.bincount(e[q, 1], minlength=len(V)); new = ~known & (n > 0); a[new] = t[new] / n[new]; known |= new
    return a
def cutout(path):
    """Mask of the object on its plain background: what differs from the border colour, holes included."""
    im = np.asarray(Image.open(path).convert("RGB")); lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32); h, w = lab.shape[:2]; b = max(4, h // 60); edge = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    # The backdrop may shade off from one corner to the other: fit a smooth surface to the border.
    y, x = np.mgrid[0:h, 0:w] / float(max(h, w)); A = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], -1); m = np.zeros((h, w), bool); m[:b] = m[-b:] = True; m[:, :b] = m[:, -b:] = True; c, *_ = np.linalg.lstsq(A(x[m], y[m]), lab[m], rcond=None); bg = A(x, y) @ c; noise = np.linalg.norm(edge - np.median(edge, 0), axis=1); d = np.linalg.norm((lab - bg) * [0.9, 1.5, 1.5], axis=2); t = max(9.0, np.percentile(noise, 99) * 1.3); k = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 0.8) > t; k = ndimage.binary_closing(k, iterations=2)
    l, n = ndimage.label(~k); size = ndimage.sum(~k, l, range(1, n + 1)) if n else []; k |= np.isin(l, [i + 1 for i, s in enumerate(size) if s < 60])
    l, n = ndimage.label(k); size = ndimage.sum(k, l, range(1, n + 1)); k = np.isin(l, [i + 1 for i, s in enumerate(size) if s > max(size) * 0.01]); return im, k
def framed(im, k, pad=0.1, size=1024):
    """The object in the middle of a white square, as the network expects it."""
    y, x = np.nonzero(k); y0, y1, x0, x1 = y.min(), y.max() + 1, x.min(), x.max() + 1; s = int(max(y1 - y0, x1 - x0) * (1 + 2 * pad)); soft = cv2.GaussianBlur(k.astype(np.float32), (0, 0), 0.8)[..., None]; a = im * soft + 255 * (1 - soft); out = np.full((s, s, 3), 255.0); oy, ox = (s - (y1 - y0)) // 2, (s - (x1 - x0)) // 2; out[oy: oy + y1 - y0, ox: ox + x1 - x0] = a[y0:y1, x0:x1]; m = np.zeros((s, s), np.float32); m[oy: oy + y1 - y0, ox: ox + x1 - x0] = k[y0:y1, x0:x1]
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS), cv2.resize(m, (256, 256), interpolation=cv2.INTER_AREA) > 0.5

def outline(V, F, az, el, size=256, pad=0.1):
    """Silhouette from a direction, framed like the picture."""
    a, e = np.deg2rad(az), np.deg2rad(el); d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); r = np.array([np.cos(a), 0, -np.sin(a)]); u = np.cross(d, r); p = np.stack([V @ r, -(V @ u)], 1); lo, hi = p.min(0), p.max(0); s = size / ((hi - lo).max() * (1 + 2 * pad)); q = (p - (lo + hi) / 2) * s + size / 2; t, _ = depth(q[F].astype(np.float64), (V @ d)[F].astype(np.float64), size, size); return t >= 0
def alike(a, b, r=2):
    """How far two outlines agree, 0 to 1. A thin part that is off by its own width still counts, a part that is missing does not."""
    k = np.ones((2 * r + 1,) * 2, np.uint8); A, B = a.astype(np.uint8), b.astype(np.uint8); return float(((A & cv2.dilate(B, k)).sum() + (B & cv2.dilate(A, k)).sum()) / max(A.sum() + B.sum(), 1))
def fit(V, F, mask):
    """Best agreement of outlines over all directions the photograph may have been taken from: (agreement, degrees round, degrees up)."""
    v, f = slim(np.asarray(V, float), np.asarray(F), 14000, 5); best = (0, 0, 0)
    for az in range(-180, 180, 15):
        for el in (0, 10, 20, 30, 40): best = max(best, (alike(outline(v, f, az, el), mask), az, el))
    _, a0, e0 = best
    for az in range(a0 - 12, a0 + 13, 4):
        for el in range(max(e0 - 8, -5), e0 + 9, 4): best = max(best, (alike(outline(v, f, az, el), mask), az, el))
    return best
def likeness(picture, V, F): im, k = cutout(picture); return fit(V, F, framed(im, k)[1])
class Cam:
    """A straight-on (orthographic) camera. az 0 looks at the front (+Z), 90 at its left side (+X); el 90 looks down."""
    def __init__(self, az, el, W, H, V, pad=0.07, ppm=None):
        a, e = np.deg2rad(az), np.deg2rad(el); self.az, self.el, self.W, self.H = az, el, W, H; self.dir = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); self.right = np.array([np.cos(a), 0, -np.sin(a)]); self.up = np.cross(self.dir, self.right); p = np.stack([V @ self.right, V @ self.up], 1); lo, hi = p.min(0), p.max(0); self.mid = (lo + hi) / 2; self.ppm = ppm or min(W * (1 - 2 * pad) / (hi - lo)[0], H * (1 - 2 * pad) / (hi - lo)[1])
    def xy(self, P): return np.stack([self.W / 2 + (P @ self.right - self.mid[0]) * self.ppm, self.H / 2 - (P @ self.up - self.mid[1]) * self.ppm], 1)
    def see(self, V, F): p = self.xy(V); return depth(p[F].astype(np.float64), (V @ self.dir)[F].astype(np.float64), self.W, self.H)
@njit(cache=True, parallel=True)
def _mix(tid, P, F, A, out):
    """Interpolates point values over the visible triangles."""
    H, W = tid.shape
    for y in prange(H):
        for x in range(W):
            t = tid[y, x]
            if t < 0: continue
            a, b, c = F[t, 0], F[t, 1], F[t, 2]; ax, ay, bx, by, cx, cy = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]; ar = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay); px, py = x + 0.5, y + 0.5
            u = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / ar; v = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / ar; w = 1 - u - v
            for k in range(A.shape[1]): out[y, x, k] = u * A[a, k] + v * A[b, k] + w * A[c, k]
def clay(cam, V, F, N, ao, bg=150, tint=(0.66, 0.65, 0.63), over=2):
    """Grey clay picture in soft light, twice as fine as asked for and then reduced. Returns picture and which pixels belong to the object."""
    c = Cam(cam.az, cam.el, cam.W * over, cam.H * over, V, ppm=cam.ppm * over); c.mid = cam.mid; tid, _ = c.see(V, F); a = np.zeros((c.H, c.W, 4)); _mix(tid, c.xy(V), F, np.concatenate([N, ao[:, None]], 1), a); n = a[..., :3]; n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9; key = c.dir + c.up * 0.75 - c.right * 0.55; key /= np.linalg.norm(key); l = 0.30 + 0.42 * np.clip(n @ key, 0, 1) + 0.28 * (0.5 + 0.5 * (n @ np.array([0, 1.0, 0]))) + 0.10 * np.clip(n @ c.dir, 0, 1); l = l * (0.25 + 0.75 * a[..., 3]); im = np.where((tid >= 0)[..., None], np.clip(l[..., None] * np.array(tint), 0, 1) ** (1 / 2.2) * 255, bg).astype(np.float32); m = (tid >= 0).astype(np.float32); return cv2.resize(im, (cam.W, cam.H), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8), cv2.resize(m, (cam.W, cam.H), interpolation=cv2.INTER_AREA) > 0.5
def sheet(V, F, path, views=((30, 15), (120, 15), (210, 15), (300, 15), (0, 0), (90, 0), (180, 0), (0, 80)), size=480, cols=4, limit=260000):
    V, F = slim(np.asarray(V, float), np.asarray(F), limit); F = F if np.einsum("nc,nc->n", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() > 0 else F[:, ::-1]; N = vnorm(V, F); ao = shade(V, N, F, 24); ims = [clay(Cam(a, e, size, size, V), V, F, N, ao)[0] for a, e in views]; rows = [np.concatenate(ims[i:i + cols], 1) for i in range(0, len(ims), cols)]; Image.fromarray(np.concatenate(rows, 0)).save(path); return path
if __name__ == "__main__":
    d = np.load(sys.argv[1]); V, F = d["V"], d["F"]; print({k: (d[k].item() if d[k].ndim == 0 else d[k].shape) for k in d.files}, "size", np.ptp(V, 0).round(3)); print(sheet(V, F, sys.argv[2]))

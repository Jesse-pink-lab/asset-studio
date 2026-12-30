"""Grey pictures of a mesh from several sides. usage: grey.py MESH.npz OUT.jpg "az,el;az,el" [size] [--box x0,x1,y0,y1,z0,z1]"""
import sys; from pathlib import Path; import numpy as np, cv2
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "art")]
import raster
def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1); return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)
def shot(V, F, az, el, size=700, colour=None, zoom=1.0, mid=None, ppm=None, ao=True):
    a, e = np.radians(az), np.radians(el); d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); r = np.array([np.cos(a), 0, -np.sin(a)]); u = np.cross(d, r); P = np.stack([V @ r, V @ u], 1); lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2 if mid is None else np.array([mid @ r, mid @ u]); s = ppm or size * .92 / (hi - lo).max() * zoom
    q = np.stack([size / 2 + (P[:, 0] - c[0]) * s, size / 2 - (P[:, 1] - c[1]) * s], 1); Z = V @ d; tid, zb = raster.depth(q[F].astype(np.float64), Z[F].astype(np.float64), size, size); on = tid >= 0; f = F[tid[on]]; A, B, C = q[f[:, 0]], q[f[:, 1]], q[f[:, 2]]; y, x = np.nonzero(on); p = np.stack([x + .5, y + .5], 1); ar = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (C[:, 0] - A[:, 0]) * (B[:, 1] - A[:, 1]); w0 = ((B[:, 0] - p[:, 0]) * (C[:, 1] - p[:, 1]) - (C[:, 0] - p[:, 0]) * (B[:, 1] - p[:, 1])) / ar; w1 = ((C[:, 0] - p[:, 0]) * (A[:, 1] - p[:, 1]) - (A[:, 0] - p[:, 0]) * (C[:, 1] - p[:, 1])) / ar; w = np.stack([w0, w1, 1 - w0 - w1], 1)
    N = normals(V, F); n = np.einsum("nk,nkc->nc", w, N[f]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; L1, L2 = r * -.55 + u * .6 + d * .6, r * .8 + u * .1 + d * .5; L1, L2 = L1 / np.linalg.norm(L1), L2 / np.linalg.norm(L2); s1 = np.clip(n @ L1, 0, 1) * .78 + np.clip(n @ L2, 0, 1) * .22 + .10
    if ao:      # a cheap shade of hollows: how far the surface lies behind its surroundings
        z = np.where(on, zb, np.nan); fill = np.where(on, zb, zb[on].min()).astype(np.float32); m = on.astype(np.float32); sh = np.zeros((size, size), np.float32)
        for sg in (size / 160, size / 60): b = cv2.GaussianBlur(fill * m, (0, 0), sg) / np.maximum(cv2.GaussianBlur(m, (0, 0), sg), 1e-3); sh += np.clip((b - fill) * s / sg, 0, 1.5) * .28
        s1 = s1 * np.clip(1 - sh[on], .25, 1)
    im = np.full((size, size, 3), 40, np.float32); c0 = np.array([215, 215, 215.]) if colour is None else (np.einsum("nk,nkc->nc", w, colour[f]) if colour.ndim == 2 else colour); im[on] = np.clip(s1[:, None] * c0, 0, 255); return im.astype(np.uint8)
if __name__ == "__main__":
    d = np.load(sys.argv[1]); V, F = d["V"].astype(np.float64), d["F"].astype(np.int64); size = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4].isdigit() else 700; print(len(V), len(F), "box", V.min(0).round(3), V.max(0).round(3)); ims = [shot(V, F, *[float(q) for q in v.split(",")], size=size) for v in sys.argv[3].split(";")]; cv2.imwrite(sys.argv[2], np.hstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 90])

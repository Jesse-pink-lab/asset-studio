"""Overlays the fitted head on its portrait panels: shaded mesh on the left half of each panel, photo on the right."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
root = Path(__file__).resolve().parent
H = np.load(root.parent / "third_party/weights/gnm_head.npz")
tri = H["triangles"]; gn = list(H["vertex_group_names"])
def raster(pix, z, col, tri, w, h):
    """Small z-buffer rasteriser; fine for previews."""
    img = np.zeros((h, w, 3), np.float32); zb = np.full((h, w), 1e9, np.float32)
    P = pix[tri]; Z = z[tri]
    lo = np.floor(P.min(1)).astype(int); hi = np.ceil(P.max(1)).astype(int)
    ar = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    for t in np.nonzero(np.abs(ar) > 1e-6)[0]:
        x0, y0 = np.maximum(lo[t], 0); x1, y1 = min(hi[t, 0], w - 1), min(hi[t, 1], h - 1)
        if x1 < x0 or y1 < y0: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a, b, c = P[t]
        u = ((b[0] - gx) * (c[1] - gy) - (c[0] - gx) * (b[1] - gy)) / ar[t]; v = ((c[0] - gx) * (a[1] - gy) - (a[0] - gx) * (c[1] - gy)) / ar[t]; q = 1 - u - v
        m = (u >= -1e-3) & (v >= -1e-3) & (q >= -1e-3)
        d = u * Z[t, 0] + v * Z[t, 1] + q * Z[t, 2]
        s = zb[y0:y1 + 1, x0:x1 + 1]; k = m & (d < s)
        s[k] = d[k]
        for ch in range(3): img[y0:y1 + 1, x0:x1 + 1, ch][k] = (u * col[tri[t, 0], ch] + v * col[tri[t, 1], ch] + q * col[tri[t, 2], ch])[k]
    return img, zb
if __name__ == "__main__":
    rows = []
    for name in sys.argv[1:]:
        f = np.load(root / "fit" / f"{name}.npz"); cells = []
        for i in range(3):
            V, pix, im = f["posed"][i], f["pixels"][i], f["panels"][i].astype(np.float32) / 255
            a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
            fn = np.cross(b - a, c - a); N = np.zeros_like(V)
            for k in range(3): np.add.at(N, tri[:, k], fn)
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
            depth = -V[:, 2] if np.corrcoef(V[:, 2], N[:, 2])[0, 1] > 0 else V[:, 2]
            col = np.repeat((0.25 + 0.75 * np.clip(N @ np.array([-0.35, 0.45, 0.82]) * (1 if depth is not V[:, 2] else 1), 0, 1))[:, None], 3, 1)
            r, zb = raster(pix, depth, col, tri, im.shape[1], im.shape[0])
            hit = zb < 1e8; o = im.copy(); o[hit] = r[hit]
            cells.append(np.concatenate([im, o], 1))
        rows.append(np.concatenate(cells, 1))
    w = min(r.shape[1] for r in rows)
    out = np.concatenate([np.asarray(Image.fromarray((np.clip(r, 0, 1) * 255).astype("uint8")).resize((1900, int(r.shape[0] * 1900 / r.shape[1])))) for r in rows], 0)
    Image.fromarray(out).save(root.parent / ".agents/fit.png"); print(out.shape)

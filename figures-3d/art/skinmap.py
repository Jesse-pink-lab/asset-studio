"""Bakes the three portrait panels into one head texture in the GNM Head UV layout.

usage: python art/skinmap.py NAME [NAME ...]   ->  art/skin/NAME.png (1024 px)
"""
import sys, time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
root = Path(__file__).resolve().parent
S = 1024
H = np.load(root.parent / "third_party/weights/gnm_head.npz")
tri, tuv = H["triangles"], H["triangle_uvs"]
gn = list(H["vertex_group_names"]); grp = H["vertex_groups"]
skin = grp[gn.index("skin")] > 0.5
sk = np.nonzero(skin[tri].all(1))[0]
mirror = H["mirror_indices"]

def scan(P, ids, w, h, visit):
    """Calls visit(tri id, ys, xs, bary) for the pixels each triangle covers."""
    lo = np.floor(P.min(1)).astype(int); hi = np.ceil(P.max(1)).astype(int)
    ar = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    for k in np.nonzero(np.abs(ar) > 1e-9)[0]:
        x0, y0 = max(lo[k, 0], 0), max(lo[k, 1], 0); x1, y1 = min(hi[k, 0], w - 1), min(hi[k, 1], h - 1)
        if x1 < x0 or y1 < y0: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.0, np.arange(y0, y1 + 1) + 0.0)
        a, b, c = P[k]
        u = ((b[0] - gx) * (c[1] - gy) - (c[0] - gx) * (b[1] - gy)) / ar[k]; v = ((c[0] - gx) * (a[1] - gy) - (a[0] - gx) * (c[1] - gy)) / ar[k]; q = 1 - u - v
        m = (u >= -2e-3) & (v >= -2e-3) & (q >= -2e-3)
        if m.any(): visit(ids[k], gy[m].astype(int), gx[m].astype(int), np.stack([u[m], v[m], q[m]], 1))

cache = root / "skin" / "_texels.npz"
cache.parent.mkdir(exist_ok=True)
if cache.exists():
    c = np.load(cache); tid, bar = c["tid"], c["bar"]
else:
    tid = np.full((S, S), -1, np.int32); bar = np.zeros((S, S, 3), np.float32)
    P = tuv[sk].copy(); P[..., 0] *= S; P[..., 1] = (1 - P[..., 1]) * S
    def put(t, y, x, b): tid[y, x] = t; bar[y, x] = b
    scan(P - 0.5, sk, S, S, put)
    np.savez_compressed(cache, tid=tid, bar=bar)
ys, xs = np.nonzero(tid >= 0); T = tid[ys, xs]; B = bar[ys, xs]

def normals(V):
    a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    fn = np.cross(b - a, c - a); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, tri[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)

def bake(name):
    t0 = time.time()
    f = np.load(root / "fit" / f"{name}.npz")
    neutral = f["neutral"]
    acc = np.zeros((len(T), 3), np.float64); tot = np.zeros(len(T))
    for i in range(3):
        im = f["panels"][i].astype(np.float32) / 255; h, w = im.shape[:2]
        V, pix = f["posed"][i], f["pixels"][i]
        N = normals(V)
        # Nose tip is the nearest point of a face that looks at the camera: use it to find the depth direction.
        eye = np.array([0, 0, 0.0]); toward = np.sign(np.mean(V[:, 2])) or 1.0
        z = V[:, 2] * toward           # grows away from the camera at the origin
        view = -V / np.linalg.norm(V, axis=1, keepdims=True)
        face = np.einsum("ij,ij->i", N, view)
        zb = np.full((h, w), 1e9, np.float32)
        def depth(t, y, x, b):
            d = b @ z[tri[t]]; s = zb[y, x]; zb[y, x] = np.minimum(s, d)
        scan(pix[tri[sk]], sk, w, h, depth)
        edge = cv2.erode((zb < 1e8).astype(np.uint8), np.ones((7, 7), np.uint8))
        for flip, gain in ((False, 1.0), (True, 0.18)):
            idx = mirror[tri[T]] if flip else tri[T]
            q = np.einsum("ij,ijk->ik", B, pix[idx]); d = np.einsum("ij,ij->i", B, z[idx]); fc = np.einsum("ij,ij->i", B, face[idx])
            xi, yi = np.clip(np.round(q[:, 0]).astype(int), 0, w - 1), np.clip(np.round(q[:, 1]).astype(int), 0, h - 1)
            ok = (q[:, 0] > 1) & (q[:, 0] < w - 2) & (q[:, 1] > 1) & (q[:, 1] < h - 2) & (d < zb[yi, xi] + 0.006) & (fc > 0.16) & (edge[yi, xi] > 0)
            n = len(q); pad = -n % 1024
            grid = np.pad(q.astype(np.float32), ((0, pad), (0, 0)), mode="edge").reshape(-1, 1024, 2)
            col = np.concatenate([cv2.remap(im, g[..., 0], g[..., 1], cv2.INTER_CUBIC) for g in np.array_split(grid, max(1, len(grid) // 900 + 1))]).reshape(-1, 3)[:n]
            k = ok * gain * np.clip(fc, 0, 1) ** 4 * (1.25 if i == 0 else 1.0)
            k = k ** 3
            acc += col * k[:, None]; tot += k
    img = np.zeros((S, S, 3), np.float32); known = np.zeros((S, S), np.uint8)
    good = tot > 1e-7
    # Shirt and collar bones: ignore whatever lies below the throat.
    yv = np.einsum("ij,ij->i", B, neutral[tri[T], 1]); chin = np.percentile(neutral[skin, 1], 38)
    low = neutral[skin, 1].min() + 0.36 * (chin - neutral[skin, 1].min())
    good &= yv > low
    img[ys[good], xs[good]] = (acc[good] / tot[good, None]).astype(np.float32); known[ys[good], xs[good]] = 1
    # Push-pull fill for hidden skin, then a margin past the seams.
    lv = [(img * known[..., None], known.astype(np.float32))]
    while lv[-1][0].shape[0] > 2:
        a, b = lv[-1]; a2, b2 = cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.resize(b, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA); lv.append((a2, b2))
    cur = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
    for a, b in reversed(lv[:-1]):
        up = cv2.resize(cur, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR); k = np.clip(b, 0, 1)[..., None]
        cur = np.where(b[..., None] > 1e-3, a / np.maximum(b, 1e-6)[..., None] * k + up * (1 - k), up)
    fill = cur
    soft = cv2.GaussianBlur(cv2.erode(known, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 4)[..., None]
    out = np.where(known[..., None] > 0, img * soft + fill * (1 - soft), fill)
    Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(root / "skin" / f"{name}.png")
    Image.fromarray((np.clip(soft[..., 0], 0, 1) * 255).astype(np.uint8)).save(root / "skin" / f"{name}_seen.png")
    print(f"{name}: {good.mean() * 100:.0f}% of the head seen, {time.time() - t0:.0f}s", flush=True)
for n in sys.argv[1:]: bake(n)

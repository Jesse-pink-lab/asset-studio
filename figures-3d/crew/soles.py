"""Rubber soles with a tread: bake.py leaves the underside of the boots in the colour of their leather. Paints crew/build/boot_{base,normal,orm}.png (the originals are kept as *_before_soles.png); then: export.py --pictures --only-pictures boot_base boot_normal boot_orm"""
import shutil
from pathlib import Path
import numpy as np, cv2
B = Path(__file__).resolve().parent / "build"; d = np.load(B / "boot_low.npz"); V, F, uv = d["boot/V"].astype(float), d["boot/F"], d["boot/uv"].astype(float)
MARK = B / "boot_soles.txt"
def fresh(n):
    f, k = B / f"boot_{n}.png", B / f"boot_{n}_before_soles.png"
    if not k.exists() or MARK.exists() and f.stat().st_mtime > MARK.stat().st_mtime + 2: shutil.copy2(f, k)      # baked anew since the soles were painted
    return cv2.imread(str(k)).astype(np.float32) / 255
base, nor, orm = (fresh(n) for n in ("base", "normal", "orm")); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15; y0 = V[:, 1].min(); c = V[F].mean(1); under = (n[:, 1] < -.45) & (c[:, 1] < y0 + .034); low = c[:, 1] < y0 + .034
S = 2048; at = np.full((S, S, 3), np.nan, np.float32); mask = np.zeros((S, S), np.uint8)
for f in F[low]:      # where on the boot each point of the picture lies
    q = uv[f] * S; x0, y0_ = np.floor(q.min(0) - 1).astype(int); x1, y1 = np.ceil(q.max(0) + 1).astype(int); x0, y0_, x1, y1 = max(x0, 0), max(y0_, 0), min(x1, S - 1), min(y1, S - 1)
    if x1 <= x0 or y1 <= y0_: continue
    X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0_, y1) + .5); a, b, e = q; D = (b[0] - a[0]) * (e[1] - a[1]) - (e[0] - a[0]) * (b[1] - a[1])
    if abs(D) < 1e-6: continue
    w1 = ((X - a[0]) * (e[1] - a[1]) - (e[0] - a[0]) * (Y - a[1])) / D; w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / D; w0 = 1 - w1 - w2; ok = (w0 > -.08) & (w1 > -.08) & (w2 > -.08); P = w0[..., None] * V[f[0]] + w1[..., None] * V[f[1]] + w2[..., None] * V[f[2]]; at[y0_:y1, x0:x1][ok] = P[ok]
for f in F[under]: cv2.fillConvexPoly(mask, np.round(uv[f] * S).astype(np.int32), 255)
mask = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0; mask &= np.isfinite(at[..., 0]); x, z = at[..., 0], at[..., 2]; mid = (V[:, 0].min() + V[:, 0].max()) / 2; u, v = (x - mid) * 1000, (z - V[:, 2].min()) * 1000      # millimetres across and from the heel
L = (V[:, 2].max() - V[:, 2].min()) * 1000; step = lambda t, a, b: np.clip((t - a) / (b - a), 0, 1); smooth = lambda t: t * t * (3 - 2 * t)
row = lambda t, p, g: smooth(step(np.abs((t / p) % 1 - .5) * p, g / 2, g / 2 + 1.4))      # 1 on the lugs, 0 in the grooves
lug = row(v + np.abs(u) * .55, 21, 5.0) * smooth(step(np.abs(u), 1.6, 3.0)); heel = v < L * .30; shank = (v > L * .30) & (v < L * .42); lug = np.where(heel, row(v, 15, 4.2) * smooth(step(np.abs(np.abs(u) - 14), 1.4, 2.8)), lug); lug = np.where(shank, .30, lug); lug = np.nan_to_num(lug)
light = cv2.resize(base, (S, S), interpolation=cv2.INTER_CUBIC); hsv = light.reshape(-1, 3); side = np.zeros((S, S), np.uint8); [cv2.fillConvexPoly(side, np.round(uv[f] * S).astype(np.int32), 255) for f in F[low & ~under]]; g = light[(side > 0) & (light.min(-1) > .40)]; rubber = np.median(g, 0); rng = np.random.default_rng(5); dirt = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (0, 0), 14); dirt = (dirt - dirt.min()) / np.ptp(dirt); fine = cv2.GaussianBlur(rng.random((S, S)).astype(np.float32), (0, 0), 1.2)
col = rubber * (.30 + .52 * lug[..., None]) * (.78 + .34 * dirt[..., None]) * (.94 + .24 * (fine[..., None] - .5) * 4); col = col * np.array([.86, .95, 1.0]) ** (1 - lug[..., None] * .5); soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)[..., None]; out = light * (1 - soft) + np.clip(col, 0, 1) * soft
h = (lug * 1.5 + (fine - .5) * .5).astype(np.float32); gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8; N = np.stack([-gx * 4.0, gy * 4.0, np.ones_like(h)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); N = (N * .5 + .5)[..., ::-1]; nb = cv2.resize(nor, (S, S), interpolation=cv2.INTER_CUBIC); nout = nb * (1 - soft) + N * soft
ob = cv2.resize(orm, (S, S), interpolation=cv2.INTER_CUBIC); o = np.stack([np.zeros((S, S)), np.full((S, S), .88), .45 + .55 * lug], -1); oout = ob * (1 - soft) + o * soft      # OpenCV: blue = metal, green = rough, red = shade
for name, im in (("base", out), ("normal", nout), ("orm", oout)): cv2.imwrite(str(B / f"boot_{name}.png"), (np.clip(im, 0, 1) * 255 + .5).astype(np.uint8))
MARK.write_text("painted"); print("sole:", int(mask.sum()), "points of the picture, rubber", (rubber[::-1] * 255).round())

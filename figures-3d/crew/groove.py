"""Finds the groove in which the hood sits on the shoulders, all round, on the raw sculpt.

python crew/groove.py     -> crew/build/hood_groove.npz (angle round the neck, height, distance) and crew/look/groove.jpg
Rays come from outside and above in 45 degrees; what they meet is a picture (angle round the neck, place along the outline). The groove is the darkest unbroken line through it.
"""
import sys; from pathlib import Path; import numpy as np, cv2, trimesh, fast_simplification; from scipy.ndimage import gaussian_filter, gaussian_filter1d
here = Path(__file__).resolve().parent; Z0, Y0, Y1, R0 = -.04, .18, .74, .42
def find(NA=360, NS=420, y0=Y0, y1=Y1):
    d = np.load(here / "build/hoodie2_raw.npz"); v, f = fast_simplification.simplify(d["V"].astype(np.float32), d["F"].astype(np.int32), target_count=500000); m = trimesh.Trimesh(v.astype(np.float64), f, process=False); ray = trimesh.ray.ray_pyembree.RayMeshIntersector(m)
    th = np.linspace(-np.pi, np.pi, NA, endpoint=False); s = np.linspace(0, 1, NS); A, S = np.meshgrid(th, s, indexing="ij"); q = np.stack([np.sin(A), np.zeros_like(A), np.cos(A)], -1); D = (-q + [0, -1, 0]) / np.sqrt(2)
    # the ray that would pass the radius .42 at a height between y0 and y1
    aim = q * .42 + np.stack([np.zeros_like(A), y0 + S * (y1 - y0), np.zeros_like(A)], -1) + [0, 0, Z0]; o = aim - D * 1.2; loc, ri, _ = ray.intersects_location(o.reshape(-1, 3), D.reshape(-1, 3), multiple_hits=False); T = np.full(NA * NS, np.nan); T[ri] = np.linalg.norm(loc - o.reshape(-1, 3)[ri], axis=1); X = np.full((NA * NS, 3), np.nan); X[ri] = loc; T, X = T.reshape(NA, NS), X.reshape(NA, NS, 3)
    t = np.where(np.isfinite(T), T, np.nanmax(T)); wrap = lambda a: np.concatenate([a[-30:], a, a[:30]]); g = gaussian_filter(wrap(t), (2, 5)); g2 = gaussian_filter(wrap(t), (3, 26)); c = (g - g2)[30:-30]      # farther than its surroundings: a groove
    return th, s, T, X, c
def above(c):
    """How far points of the sculpt lie above the sheet that goes through the groove in 45 degrees; below 0: shoulders."""
    d = np.load(here / "build/hood_groove.npz"); a = np.arctan2(c[:, 0], c[:, 2] - Z0); r = np.hypot(c[:, 0], c[:, 2] - Z0); return c[:, 1] + R0 - r - np.interp(a, np.r_[d["th"], np.pi], np.r_[d["aim"], d["aim"][:1]])
def path(cost, start, end, reach=4):
    n, k = cost.shape; best = np.full((n, k), np.inf); came = np.zeros((n, k), int); best[0] = np.where(np.abs(np.arange(k) - start) < 12, cost[0], np.inf)
    for i in range(1, n):
        b = np.stack([np.r_[np.full(max(o, 0), np.inf), best[i - 1][max(-o, 0):k - max(o, 0)], np.full(max(-o, 0), np.inf)] + .0012 * o * o for o in range(-reach, reach + 1)]); j = b.argmin(0); best[i] = b[j, np.arange(k)] + cost[i]; came[i] = np.arange(k) - (j - reach)
    j = int(np.argmin(np.where(np.abs(np.arange(k) - end) < 12, best[-1], np.inf))); out = [j]
    for i in range(n - 1, 0, -1): j = int(came[i, j]); out.append(j)
    return np.array(out[::-1])
if __name__ == "__main__":
    th, s, T, X, c = find(); im = np.clip(c / .03 * 127 + 128, 0, 255).astype(np.uint8); y = X[..., 1]; print("angles", len(th), "height along the outline at the side:", np.nanmin(y[270]).round(3), np.nanmax(y[270]).round(3))
    j = path(-np.clip(c / .02, -1, 1.6), 205, 205); j = gaussian_filter1d(np.r_[j[-40:], j, j[:40]].astype(float), 2.5)[40:-40]; y_aim = Y0 + j / (c.shape[1] - 1) * (Y1 - Y0); np.savez(here / "build/hood_groove.npz", th=th, aim=y_aim)
    im = cv2.applyColorMap(im.T[::-1], cv2.COLORMAP_BONE); im = cv2.resize(im, None, fx=4, fy=2.4, interpolation=cv2.INTER_LINEAR)
    for i in range(len(th)): cv2.circle(im, (int(i * 4 + 2), int((c.shape[1] - 1 - j[i]) * 2.4)), 2, (60, 60, 255), -1)
    cv2.imwrite(str(here / "look/groove.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92]); print("groove", y_aim[::30].round(3))

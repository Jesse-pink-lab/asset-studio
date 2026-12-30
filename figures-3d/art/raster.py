"""Small compiled rasterisers: texel lookup for a UV layout and depth maps for a view."""
import numpy as np
from numba import njit
@njit(cache=True, fastmath=True)
def fill(P, W, H, eps=0.35):
    """Triangle id and barycentrics for every pixel centre covered by P[n, 3, 2] (pixels); edges are widened by eps pixels."""
    tid = np.full((H, W), -1, np.int32); bar = np.zeros((H, W, 3), np.float32)
    for t in range(len(P)):
        ax, ay, bx, by, cx, cy = P[t, 0, 0], P[t, 0, 1], P[t, 1, 0], P[t, 1, 1], P[t, 2, 0], P[t, 2, 1]; ar = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(ar) < 1e-9: continue
        x0, x1 = max(int(np.floor(min(ax, bx, cx) - 1)), 0), min(int(np.ceil(max(ax, bx, cx) + 1)), W - 1); y0, y1 = max(int(np.floor(min(ay, by, cy) - 1)), 0), min(int(np.ceil(max(ay, by, cy) + 1)), H - 1)
        la, lb, lc = np.hypot(cx - bx, cy - by), np.hypot(ax - cx, ay - cy), np.hypot(bx - ax, by - ay); ea, eb, ec = -eps * la / abs(ar), -eps * lb / abs(ar), -eps * lc / abs(ar)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5, y + 0.5; u = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / ar; v = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / ar; w = 1 - u - v
                if u >= ea and v >= eb and w >= ec:
                    inside = u >= 0 and v >= 0 and w >= 0
                    if tid[y, x] < 0 or inside: tid[y, x] = t; bar[y, x, 0] = u; bar[y, x, 1] = v; bar[y, x, 2] = w
    return tid, bar
@njit(cache=True, fastmath=True)
def depth(P, Z, W, H):
    """Nearest triangle and its height towards the camera for every pixel of a straight-on view."""
    tid = np.full((H, W), -1, np.int32); zb = np.full((H, W), -1e9, np.float32)
    for t in range(len(P)):
        ax, ay, bx, by, cx, cy = P[t, 0, 0], P[t, 0, 1], P[t, 1, 0], P[t, 1, 1], P[t, 2, 0], P[t, 2, 1]; ar = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(ar) < 1e-9: continue
        x0, x1 = max(int(np.floor(min(ax, bx, cx))), 0), min(int(np.ceil(max(ax, bx, cx))), W - 1); y0, y1 = max(int(np.floor(min(ay, by, cy))), 0), min(int(np.ceil(max(ay, by, cy))), H - 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5, y + 0.5; u = ((bx - px) * (cy - py) - (cx - px) * (by - py)) / ar; v = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) / ar; w = 1 - u - v
                if u >= -1e-4 and v >= -1e-4 and w >= -1e-4:
                    z = u * Z[t, 0] + v * Z[t, 1] + w * Z[t, 2]
                    if z > zb[y, x]: zb[y, x] = z; tid[y, x] = t
    return tid, zb

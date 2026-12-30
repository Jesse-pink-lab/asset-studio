"""Corrects the head by the outlines of the sharp faces. The fitter only looks at marks inside the face; skull, bridge of the nose, chin and cheeks show best against the plain wall.

usage: outline.py            measures and writes crew/build/outline.npz (places on the average head, how far they have to move) and crew/look/outline.jpg (red: the picture's edge, cyan: ours)
man.py applies it (shaped()). Run man.py afterwards; run outline.py again to see what is left. "fresh" measures the head without any correction."""
import sys; from pathlib import Path; import numpy as np, cv2; from scipy.optimize import least_squares; from scipy.spatial import cKDTree; from scipy.spatial.transform import Rotation as Ro
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
import raster, json; from body import H as HM, GH; import man
F = HM["triangles"]; EXT = GH["skin_exterior"]; T0 = HM["template_vertex_positions"].astype(np.float64); FE = F[EXT[F].all(1)]; NAMES = ("front", "portrait", "side"); FOC = 9.3 * 1448
def head():
    """His head as it is built now, in its own frame (metres, true size)."""
    d = np.load(root / "art/build/rescuer_body.npz"); s = float(d["scale"]); R = d["R"]; return (d["head_raw"] if "head_raw" in d.files and "left" not in sys.argv else d["head"]).astype(np.float64) * s, s, R
def normals(V): n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1); return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)
def project(q, V, w, h):
    """q: turn (3), place (3). The camera looks along +z, y down."""
    X = Ro.from_rotvec(q[:3]).apply(V * [1, -1, -1]) + q[3:]; return np.stack([w / 2 + FOC * X[:, 0] / X[:, 2], h / 2 + FOC * X[:, 1] / X[:, 2]], 1), X
def stand(V, pix, w, h):
    """How the head stands to the camera, from where the fit has its points in this picture (eyes, brows, nose, ears; not mouth and skull)."""
    k = np.nonzero((GH["nose_region"] | GH["left_brow_region"] | GH["right_brow_region"] | GH["middle_brow_region"] | GH["ears"] | GH["left_cheek_region"] | GH["right_cheek_region"]) & EXT)[0][::9]; c = V[k].mean(0); best = None
    for y in (0, -.4, .4, -1.3, 1.3):
        r = least_squares(lambda q: (project(q, V[k] - c, w, h)[0] - pix[k]).ravel() / 5, [0, y, 0, 0, 0, 2.6], loss="soft_l1")
        if best is None or r.cost < best.cost: best = r
    return best.x, c, np.linalg.norm(project(best.x, V[k] - c, w, h)[0] - pix[k], axis=1).mean()
def wall(im):
    """Where the picture shows the man and not the wall: colour against a smooth wall fitted to the picture's upper edge and corners."""
    L = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); h, w = L.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]; e = np.zeros((h, w), bool); e[:14] = True; e[:int(h * .30), :14] = True; e[:int(h * .30), -14:] = True; B = lambda y, x: np.stack([np.ones_like(x, float), x / w, y / h, (x / w) ** 2, (y / h) ** 2, x * y / w / h], -1); c = np.linalg.lstsq(B(yy[e], xx[e]), L[e], rcond=None)[0]; d = np.linalg.norm((L - B(yy, xx) @ c) * [1, 1.6, 1.6], axis=2); m = (cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.5) > 11).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, l, st, _ = cv2.connectedComponentsWithStats(m); m = (l == 1 + np.argmax(st[1:, 4])).astype(np.uint8); inv = 1 - m; n, l, st, _ = cv2.connectedComponentsWithStats(inv); return 1 - np.isin(l, [i for i in range(1, n) if st[i, 4] > 4000]).astype(np.uint8)
if __name__ == "__main__":
    V, s, R = head(); N = normals(V); poses = {}; field = []; fit = np.load(root / "art/fit/rescuer.npz"); rows, out = [], []
    for k, n in enumerate(NAMES):
        im = cv2.imread(str(here / f"refs/true_face_{n}.png")); h, w = im.shape[:2]; q, c, miss = stand(V, fit["pixels"][k].astype(np.float64), w, h); P, X = project(q, V - c, w, h); mm = X[:, 2] / FOC * 1000; m0 = wall(im); tid, _ = raster.depth(P[FE].astype(np.float64), -X[:, 2][FE].astype(np.float64), w, h); m1 = (tid >= 0).astype(np.uint8); m1f = m1.copy()
        c0, c1 = (max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(np.float64) for m in (m0, m1)); inside = lambda p: (p[:, 0] > 6) & (p[:, 0] < w - 7) & (p[:, 1] > 6) & (p[:, 1] < h - 7); c0 = c0[inside(c0)]; t = cKDTree(c0)
        # direction outward of our edge, smoothed; along it the picture's edge is looked for
        ii = np.arange(len(c1)); g = lambda a: cv2.GaussianBlur(np.r_[a[-60:], a, a[:60]].reshape(-1, 1).astype(np.float64), (1, 0), sigmaX=1, sigmaY=9, ksize=None)[60:-60, 0] if False else np.convolve(np.r_[a[-30:], a, a[:30]], np.hanning(41) / np.hanning(41).sum(), "same")[30:-30]; sx, sy = g(c1[:, 0]), g(c1[:, 1]); tx, ty = np.gradient(sx), np.gradient(sy); nx, ny = ty, -tx; l = np.hypot(nx, ny) + 1e-9; nx, ny = nx / l, ny / l; probe = lambda a: m1[np.clip((sy + a * ny).astype(int), 0, h - 1), np.clip((sx + a * nx).astype(int), 0, w - 1)]; flip = np.where(probe(8).astype(int) > probe(-8).astype(int), -1, 1); nx, ny = nx * flip, ny * flip
        for i in range(0, len(c1), 10):
            p = np.array([sx[i], sy[i]]); o = np.array([nx[i], ny[i]])
            if not inside(p[None])[0]: continue
            j = t.query_ball_point(p, 75); u = c0[j] - p if j else np.zeros((0, 2)); a = np.abs(u @ [-o[1], o[0]]); z = np.nonzero(a < 2.2)[0]
            if not len(z): continue
            d = (u @ o)[z]; d = d[np.argmin(np.abs(d))]; x, y = int(round(c1[i, 0])), int(round(c1[i, 1])); win = tid[max(0, y - 4):y + 5, max(0, x - 4):x + 5]; f = win[win >= 0]
            if len(f):
                v = FE[f[len(f) // 2]]; b = v[np.argmin(np.linalg.norm(P[v] - p, axis=1))]; rows.append((k, b, d * mm[b], *p, *o, *N[b]))
                # only where the picture's edge is skin, not hood; the sunny rim and the shaved hair make him look a good half millimetre wider than his skin
                if p[1] < dict(front=1190, portrait=1010, side=880 if p[0] > w * .6 else 1000)[n] and abs(d * mm[b]) < 9: z = d * mm[b] - .7; field.append((*V[b], *(Ro.from_rotvec(q[:3]).inv().apply([o[0], o[1], 0]) * [1, -1, -1] * z / 1000), k, bool(GH["ears"][b])))
        v = (im * .8 + 30).clip(0, 255).astype(np.uint8); cv2.polylines(v, [c0.astype(np.int32).reshape(-1, 1, 2)], False, (60, 60, 255), 2); cv2.polylines(v, [c1.astype(np.int32).reshape(-1, 1, 2)], True, (255, 255, 0), 2); out.append(cv2.resize(v, (750, 1000), interpolation=cv2.INTER_AREA)); D3 = np.diag([1., -1, -1]); poses[n] = dict(turn=(D3 @ Ro.from_rotvec(q[:3]).as_matrix() @ D3).tolist(), place=(D3 @ q[3:]).tolist(), middle=c.tolist(), at=[float(w / 2 + FOC * q[3] / q[5]), float(h / 2 + FOC * q[4] / q[5])], size=[w, h]); print(f"{n}: marks miss by {miss:.1f} px = {miss * mm.mean():.2f} mm, distance {q[5]:.2f} m")
    (here / "build/stand.json").write_text(json.dumps(poses, indent=1)); a = np.array(field); a = np.concatenate([a, a * np.r_[-1, 1, 1, -1, 1, 1, 1, 1]]) if len(a) else a
    if "left" not in sys.argv: np.savez(here / "build/outline.npz", P=a[:, :3], D=a[:, 3:6], ear=a[:, 7] > .5)
    r = np.array(rows); np.savez(here / "build/_outline_raw.npz", r=r); cv2.imwrite(str(here / "look/outline.jpg"), np.hstack(out), [cv2.IMWRITE_JPEG_QUALITY, 91]); ear = GH["ears"][r[:, 1].astype(int)]; y = V[r[:, 1].astype(int)]
    for k, n in enumerate(NAMES):
        for nm, z in (("skull over the ears", (y[:, 1] > 1.735)), ("cheeks and jaw", (y[:, 1] < 1.700) & (y[:, 1] > 1.605)), ("ears", ear)): q = (r[:, 0] == k) & z & (ear if nm == "ears" else ~ear); print(f"   {n:9s}{nm:22s}{q.sum():4d} places, has to move out by {np.median(r[q, 2]) if q.any() else 0:+.1f} mm (from {np.percentile(r[q, 2], 10) if q.any() else 0:+.1f} to {np.percentile(r[q, 2], 90) if q.any() else 0:+.1f})")

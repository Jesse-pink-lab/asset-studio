"""The four studio views of a villager: camera, which part each pixel shows, and the painted photograph pulled into register with the mesh."""
import numpy as np, cv2
from PIL import Image
from pathlib import Path
from raster import depth
from paint import span
from cast import base_of
root = Path(__file__).resolve().parent
VIEWS = {"front": (0, 1024, 1536), "back": (180, 1024, 1536), "left": (90, 768, 1024), "right": (-90, 768, 1024)}
class View:
    def __init__(self, name, v, V, F, part, ignore=()):
        self.ignore = list(ignore); az, self.W, self.H = VIEWS[v]; a = np.deg2rad(az); self.name = v; self.right = np.array([np.cos(a), 0, -np.sin(a)]); self.dir = np.array([np.sin(a), 0, np.cos(a)]); sp = span(base_of(name)); name = base_of(name); self.ppm = self.H / sp; self.cy = sp / 2 - 0.06
        self.xy = self.project(V); self.tid, self.z = depth(self.xy[F].astype(np.float64), (V @ self.dir)[F].astype(np.float64), self.W, self.H); self.part = np.where(self.tid >= 0, part[self.tid], -1)
        def crop(folder, pre):
            if v in ("front", "back"): return np.asarray(Image.open(root / folder / f"{pre}{name}_{v}.png").convert("RGB").resize((self.W, self.H), Image.LANCZOS) if True else None)
            im = Image.open(root / folder / f"{pre}{name}_sides.png").convert("RGB"); im = im.resize((1536, 1024), Image.LANCZOS) if im.size != (1536, 1024) else im; return np.asarray(im.crop((0 if v == "left" else 768, 0, 768 if v == "left" else 1536, 1024)))
        self.render, self.photo = crop("studio", ""), crop("refs", "dress_")
    def project(self, P): return np.stack([self.W / 2 + (P @ self.right) * self.ppm, self.H / 2 - (P[:, 1] - self.cy) * self.ppm], 1)
    def register(self, step=22, stiff=1.2):
        """One smooth warp from the render to the photograph, fitted through matching outlines and garment edges."""
        H, W = self.H, self.W; mask = (self.tid >= 0).astype(np.uint8); lab = cv2.cvtColor(self.photo, cv2.COLOR_RGB2LAB).astype(np.float32); bg = np.median(lab[: H // 40].reshape(-1, 3), 0); d = np.linalg.norm((lab - bg) * [0.8, 1.6, 1.6], axis=2); pm = (cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.0) > 9).astype(np.uint8); pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, l, st, _ = cv2.connectedComponentsWithStats(1 - pm)
        for k in range(1, n):
            if st[k, 4] < 400: pm[l == k] = 1
        n, l, st, _ = cv2.connectedComponentsWithStats(pm); pm = (l == 1 + st[1:, 4].argmax()).astype(np.uint8); self.pmask = pm
        sd = cv2.distanceTransform(pm, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - pm, cv2.DIST_L2, 5); soft = cv2.GaussianBlur(lab, (0, 0), 1.6); part = self.part; pts, nor, off, wt = [], [], [], []
        pick = lambda im, x, y: cv2.remap(im, np.float32(x), np.float32(y), cv2.INTER_LINEAR)
        s = np.arange(-15, 15.1, 0.5, dtype=np.float32)
        # The outline: step along its normal to where the photograph's own outline runs.
        g = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3); nx, ny = -cv2.Sobel(g, cv2.CV_32F, 1, 0), -cv2.Sobel(g, cv2.CV_32F, 0, 1); e = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) & mask & ~np.isin(part, self.ignore); y, x = np.nonzero(e); q = (x + 3 * y) % 5 == 0; x, y = x[q].astype(np.float32), y[q].astype(np.float32); N = np.stack([nx[y.astype(int), x.astype(int)], ny[y.astype(int), x.astype(int)]], 1); L = np.linalg.norm(N, axis=1); ok = (L > 1e-3) & (x > 3) & (y > 3) & (x < W - 4) & (y < H - 4); x, y, N = x[ok], y[ok], N[ok] / L[ok, None]
        c = pick(sd.astype(np.float32), x[:, None] + N[:, :1] * s, y[:, None] + N[:, 1:] * s); up = (c[:, :-1] > 0) & (c[:, 1:] <= 0); cost = np.where(up, np.abs(s[:-1])[None], 99); b = cost.argmin(1); hit = cost.min(1) < 14; pts.append(np.stack([x, y], 1)[hit]); nor.append(N[hit]); off.append(s[b][hit]); wt.append(np.full(hit.sum(), 1.0))
        # Edges between garments: the shift at which both sides look like the parts they should be.
        med = {k: np.median(lab[(part == k) & (cv2.erode((part == k).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)], 0) for k in np.unique(part[part >= 0]) if (cv2.erode((part == k).astype(np.uint8), np.ones((9, 9), np.uint8))).sum() > 60}
        for dx, dy in ((1, 0), (0, 1)):
            a, b2 = part[: H - dy, : W - dx], part[dy:, dx:]; yy, xx = np.nonzero((a != b2) & (a >= 0) & (b2 >= 0)); q = (xx + 3 * yy) % 6 == 0
            for X, Y in zip(xx[q], yy[q]):
                A, C = a[Y, X], b2[Y, X]
                if A not in med or C not in med or np.linalg.norm(med[A] - med[C]) < 16 or not (18 < X < W - 18 and 18 < Y < H - 18): continue
                win = (part[Y - 6:Y + 7, X - 6:X + 7] == A).astype(np.float32); n2 = np.array([-(win * np.arange(-6, 7)[None]).sum(), -(win * np.arange(-6, 7)[:, None]).sum()]); r = np.linalg.norm(n2)
                if r < 1: continue
                n2 /= r; t = s[(s > -12) & (s < 12)]; near = lambda o: soft[np.clip((Y + n2[1] * (t + o)).round().astype(int), 0, H - 1), np.clip((X + n2[0] * (t + o)).round().astype(int), 0, W - 1)]
                co = sum(np.linalg.norm(near(-o) - med[A], axis=1) + np.linalg.norm(near(o) - med[C], axis=1) for o in (3, 6)) + 0.6 * np.abs(t); m = co.argmin()
                if co[np.abs(t).argmin()] - co[m] < 0 or abs(t[m]) > 11: continue
                pts.append([[X, Y]]); nor.append([n2]); off.append([t[m]]); wt.append([0.5])
        P, N, S, w = (np.concatenate([np.asarray(q, np.float64) for q in v]) for v in (pts, nor, off, wt)); from scipy.sparse import coo_matrix, vstack, diags; from scipy.sparse.linalg import spsolve
        gw, gh = W // step + 2, H // step + 2; gi = P / step; i0 = gi.astype(int); f = gi - i0; m = len(P); r, cc, v = [], [], []
        for a in (0, 1):
            for b in (0, 1):
                k = (i0[:, 1] + b) * gw + i0[:, 0] + a; u = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1])
                for ax in (0, 1): r.append(np.arange(m)); cc.append(k + ax * gw * gh); v.append(u * N[:, ax])
        A = coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(cc))), shape=(m, 2 * gw * gh)).tocsr(); I = np.arange(gw * gh).reshape(gh, gw); rows, cols, vals, q = [], [], [], 0
        for ax in (0, 1):
            for a, b, c2 in ((I[:, :-2], I[:, 1:-1], I[:, 2:]), (I[:-2], I[1:-1], I[2:])): k = a.size; rr = q + np.arange(k); rows += [rr] * 3; cols += [a.ravel() + ax * gw * gh, b.ravel() + ax * gw * gh, c2.ravel() + ax * gw * gh]; vals += [np.ones(k), -2 * np.ones(k), np.ones(k)]; q += k
        B = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(q, 2 * gw * gh)).tocsr(); rob = np.ones(m)
        for _ in range(6):
            D = diags(w * rob); z = spsolve((A.T @ D @ A + stiff * B.T @ B + 2e-3 * diags(np.ones(2 * gw * gh))).tocsc(), A.T @ D @ S); res = A @ z - S; rob = 1 / (1 + (res / 1.5) ** 2)
        F = z.reshape(2, gh, gw).astype(np.float32); X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); self.flow = np.stack([cv2.remap(F[k], X / step, Y / step, cv2.INTER_CUBIC) for k in (0, 1)], -1)
        mx, my = X + self.flow[..., 0], Y + self.flow[..., 1]; self.warped = cv2.remap(self.photo, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); self.good = cv2.remap(pm.astype(np.float32), mx, my, cv2.INTER_LINEAR) > 0.5; mb = mask > 0
        return dict(before=round(float((mb & (pm > 0)).sum() / (mb | (pm > 0)).sum()), 3), after=round(float((mb & self.good).sum() / (mb | self.good).sum()), 3), shift=round(float(np.linalg.norm(self.flow[mb], axis=1).mean()), 1), left_over=round(float(np.median(np.abs(res))), 2))
def load(name):
    """Merged studio mesh with a part number per triangle."""
    d = np.load(root / "build" / f"{name}_parts.npz", allow_pickle=True); keys = sorted({k.split("/")[0] for k in d.files}); V, F, part, n = [], [], [], 0
    for i, k in enumerate(keys): v, f = d[f"{k}/V"], d[f"{k}/F"]; V.append(v); F.append(f + n); part.append(np.full(len(f), i)); n += len(v)
    return d, keys, np.concatenate(V).astype(np.float64), np.concatenate(F), np.concatenate(part)
if __name__ == "__main__":
    import sys
    name, v = sys.argv[1:3]; d, keys, V, F, part = load(name); w = View(name, v, V, F, part); print(v, "overlap before, after, mean shift px:", w.register())
    b = w.warped.copy(); e = np.zeros(w.part.shape, bool); e[1:] |= w.part[1:] != w.part[:-1]; e[:, 1:] |= w.part[:, 1:] != w.part[:, :-1]; b[e] = [255, 0, 255]; a = w.photo.copy(); a[e] = [255, 0, 255]; Image.fromarray(np.concatenate([a, b], 1)).save(root.parent / ".agents/reg.png")

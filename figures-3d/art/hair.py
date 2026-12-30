"""Hair volume from the portraits: which scalp points are hair, and how far the hair stands off the skull along the outlines."""
import numpy as np, cv2
from scipy.spatial import cKDTree
from body import GH, H as HM, root
MIR = HM["mirror_indices"]; TRI = HM["triangles"]; QUADS = HM["quads"]
_e = np.concatenate([QUADS[:, [k, (k + 1) % 4]] for k in range(4)]); _e = np.unique(np.sort(_e, 1), axis=0); _a = np.r_[_e[:, 0], _e[:, 1]]; _b = np.r_[_e[:, 1], _e[:, 0]]; _c = np.maximum(np.bincount(_a, minlength=17821), 1)
def avg(X): out = np.zeros_like(X); np.add.at(out, _a, X[_b]); return out / (_c[:, None] if X.ndim > 1 else _c)
def vnormals(V):
    fn = np.cross(V[TRI[:, 1]] - V[TRI[:, 0]], V[TRI[:, 2]] - V[TRI[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, TRI[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
def foreground(im):
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32); h, w = lab.shape[:2]; m = np.zeros((h, w), bool); m[:14] = True; m[: h // 3, :14] = m[: h // 3, -14:] = True; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); A = np.stack([np.ones_like(xx), xx / w, yy / h, (xx / w) ** 2], -1)
    bg = np.stack([A @ np.linalg.lstsq(A[m], lab[..., c][m], rcond=None)[0] for c in range(3)], -1); d = np.linalg.norm((lab - bg) * [0.9, 1.5, 1.5], axis=-1); f = (cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.5) > 9).astype(np.uint8); f = cv2.morphologyEx(f, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, l, s, _ = cv2.connectedComponentsWithStats(f); return l == 1 + s[1:, 4].argmax(), lab
def scalp(T=HM["template_vertex_positions"]):
    """Where hair can grow on the average head."""
    ear = T[GH["ears"] & (T[:, 0] > 0)].mean(0); fore = T[GH["forehead_region"]]; top = np.percentile(fore[:, 1], 92); y, z = T[:, 1], T[:, 2]; m = GH["skin_exterior"] & ~GH["ears"]
    behind = ((z < ear[2] - 0.006) & (y > ear[1] - 0.046 + 0.30 * np.maximum(0, z - ear[2] + 0.05))) | ((z < ear[2] + 0.030) & (y > ear[1] + 0.022)); above = y > top - 0.012 + 0.55 * np.maximum(0, np.abs(T[:, 0]) - 0.045) * -1; return m & (behind | above), ear, top
def measure(name):
    f = np.load(root / "fit" / f"{name}.npz"); N0 = f["neutral"].astype(np.float64); can, _, _ = scalp(); sure = can.copy(); face = GH["hockey_mask"] | GH["ears"]; hair = np.zeros(17821); seen = np.zeros(17821); push = np.zeros(17821); got = np.zeros(17821); tone = []
    cheek = GH["left_cheek_region"] | GH["right_cheek_region"] | GH["forehead_region"]
    for i in range(3):
        im = f["panels"][i]; fg, lab = foreground(im); h, w = fg.shape; V, p = f["posed"][i].astype(np.float64), f["pixels"][i]; N = vnormals(V); view = -V / np.linalg.norm(V, axis=1, keepdims=True); fc = np.einsum("ij,ij->i", N, view); xi, yi = np.clip(np.round(p).astype(int), 0, [w - 1, h - 1]).T; inside = fg[yi, xi]; blur = cv2.GaussianBlur(lab, (0, 0), 1.6)
        T = HM["template_vertex_positions"]; ear = T[GH["ears"]].mean(0); hs = can & (fc > 0.35) & inside & (T[:, 1] > ear[1] + 0.02) & (T[:, 2] < ear[2] + 0.02 if i else T[:, 1] > ear[1] + 0.03); ss = cheek & (fc > 0.5) & inside
        ch, cs = np.median(blur[yi[hs], xi[hs]], 0), np.median(blur[yi[ss], xi[ss]], 0); q = blur[yi, xi]; W = np.array([0.7, 1.3, 1.3]); dh, ds = np.linalg.norm((q - ch) * W, axis=1), np.linalg.norm((q - cs) * W, axis=1); pr = np.clip((ds - dh) / (np.linalg.norm((ch - cs) * W) + 1e-6) * 0.9 + 0.5, 0, 1); k = np.clip(fc, 0, 1) ** 2 * inside; hair += pr * k; seen += k; tone.append(ch)
        sc = np.ptp(p[GH["hockey_mask"]][:, 1]) / np.ptp(N0[GH["hockey_mask"]][:, 1]); e = 1e-3; n2 = N[:, :2] * np.sign(np.polyfit(V[:, 0], p[:, 0], 1)[0]) ; n2 = np.stack([N[:, 0] * np.sign(np.polyfit(V[:, 0], p[:, 0], 1)[0]), N[:, 1] * np.sign(np.polyfit(V[:, 1], p[:, 1], 1)[0])], 1); n2 /= np.linalg.norm(n2, axis=1, keepdims=True) + 1e-9
        for v in np.nonzero(can & (np.abs(fc) < 0.14))[0]:
            r = np.arange(0, 0.05 * sc); x, y = p[v, 0] + n2[v, 0] * r, p[v, 1] + n2[v, 1] * r; ok = (x >= 0) & (x < w) & (y >= 0) & (y < h); inn = np.zeros(len(r), bool); inn[ok] = fg[y[ok].astype(int), x[ok].astype(int)]
            if inn[:2].any(): out = np.argmin(inn) if not inn.all() else len(r); push[v] += min(out / sc, 0.022); got[v] += 1
    p = np.where(seen > 0.05, hair / np.maximum(seen, 1e-6), 1.0); p = np.where(can, p, p * 0); p = 0.5 * (p + p[MIR]) if True else p
    for _ in range(5): p = 0.4 * p + 0.6 * avg(p)
    # A wrinkle or a mole may look like hair; only the one great patch that covers the head is.
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    on = p > 0.25; k = on[_e].all(1); _, l = connected_components(coo_matrix((np.ones(int(k.sum())), (_e[k, 0], _e[k, 1])), shape=(len(p),) * 2), directed=False); big = np.bincount(l[on]).argmax(); keep_ = (on & (l == big)).astype(float)
    for _ in range(2): keep_ = np.maximum(keep_, (avg(keep_) > 0) * 1.0)
    p = p * keep_
    has = got > 0; t = np.where(has, push / np.maximum(got, 1), 0); t = np.where(has[MIR] & ~has, t[MIR], t); has = has | has[MIR]; mean = np.median(t[has]) if has.any() else 0.008; t = np.where(has, t, mean)
    for _ in range(120): a = avg(t); t = np.where(has, 0.75 * t + 0.25 * a, a)
    lab = np.median(np.stack(tone), 0); rgb = cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0] / 255.0; return p, t, rgb
def flow(P, c):
    """Combed back from the face, over the crown and down to the nape."""
    d = P - c; d /= np.linalg.norm(d, axis=1, keepdims=True); go = np.array([0, -0.10, -1.0]) + np.outer(np.clip(-d[:, 2], 0, 1), [0, -1.3, 0.1]) + np.stack([np.zeros(len(P)), -0.35 * np.abs(d[:, 0]), np.zeros(len(P))], 1); go -= d * np.einsum("ij,ij->i", go, d)[:, None]; return go / (np.linalg.norm(go, axis=1, keepdims=True) + 1e-9)

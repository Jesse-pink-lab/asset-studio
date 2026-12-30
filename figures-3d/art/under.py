"""Paints a dress in its own colour where another garment lies on it: python art/under.py NAME ... [--look]

The photographs show apron, veil and hood, not the dress beneath them, so the dress carried their colour there. As long as they lay still nobody saw it; when an
apron swung aside, a white one was painted on the skirt behind it. Here every point of the dress that is covered, or whose colour is that of the cloth on
top of it, takes cloth from an open place of the same dress: as near as possible in height and way round, so that folds and dirt go on.

Works on art/tex/NAME_wear.jpg and keeps the first picture as NAME_wear_first.jpg, so it can be run again at any time.
"""
import shutil, sys
from pathlib import Path
import numpy as np, cv2
from scipy.spatial import cKDTree
root = Path(__file__).resolve().parent; sys.path[:0] = [str(root)]
import raster
OVER = ("apron", "veil", "wimple", "cowl", "collar", "strap", "tie", "ties")


def mend(name, look=False):
    """The dress under apron, veil and hood; then the stockings under the dress."""
    layer(name, "main", OVER, True, look); layer(name, "hose", ("main", "apron"), False, look)
    # Inside a veil the photographs see hair and shadow: linen is linen on both sides.
    for g in ("veil", "wimple"): layer(name, g, None, False, look)
def finish(file, lab, new, need, tid, F, part, piece, uv, S):
    """Lays the new cloth over the old where it is needed. Every pixel of the pattern outside the islands takes the colour of the nearest one inside, so that no old edge shines through at a seam."""
    from scipy.ndimage import distance_transform_edt
    to, _ = raster.fill((uv * S)[F[~(part[F] == piece).all(1)]], S, S); theirs = (to >= 0) & (tid < 0); soft = np.clip(cv2.GaussianBlur(need.astype(np.float32), (0, 0), 2.0) * 1.6, 0, 1); fill = np.where(tid >= 0, np.maximum(soft, need), 0)[..., None]; res = lab * (1 - fill) + new * fill
    d_, (iy, ix) = distance_transform_edt(tid < 0, return_indices=True); rim = (tid < 0) & (d_ < 14) & (distance_transform_edt(~theirs) > np.minimum(d_, 4)) & (cv2.dilate(need, np.ones((31, 31), np.uint8)) > 0); res[rim] = res[iy[rim], ix[rim]]
    res = cv2.cvtColor(res.astype(np.float32), cv2.COLOR_LAB2BGR); cv2.imwrite(str(file), (np.clip(res, 0, 1) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
def layer(name, piece, above, fresh, look):
    d = np.load(root / "build" / f"{name}_mesh.npz"); keys = [str(k) for k in d["wear_keys"]]; part = np.array([keys[i] for i in d["wear_pid"]]); V, N, uv, F = d["wear_V"].astype(float), d["wear_N"].astype(float), d["wear_uv"].astype(float), d["wear_F"]; over = [k for k in above or () if k in keys]; far = .12 if piece == "main" else .035      # how far from the upper garment a place is surely in the open: under a gown only the ankles are
    if piece not in keys and above is None: return
    if above is not None and not over or piece not in keys: print(f"{name}: nothing lies on the {piece}"); return
    file = root / "tex" / f"{name}_wear.jpg"; first = root / "tex" / f"{name}_wear_first.jpg"
    if not first.exists(): shutil.copyfile(file, first)
    im = cv2.imread(str(first if fresh else file)); S = im.shape[0]; lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); f = F[(part[F] == piece).all(1)]
    tid, bar = raster.fill((uv * S)[f], S, S); ys, xs = np.nonzero(tid >= 0); b = bar[ys, xs].astype(float); P, n = (np.einsum("nk,nkc->nc", b, q[f[tid[ys, xs]]]) for q in (V, N)); C = lab[ys, xs]
    if above is None: own = np.median(C, 0); spread = np.maximum(np.percentile(np.abs(C - own), 60, 0), [8, 3.5, 4.5]); bad = np.linalg.norm((C - own) / spread, axis=1) > 2.8
    else:
        top = np.isin(part, over); t = cKDTree(V[top]); dist, j = t.query(P, k=1, workers=-1); on = ((V[top][j] - P) * n).sum(1) > -.004; covered = (dist < .030) & on; near = (dist < .11) & on
        # Whose colour is it? That of the open dress in the same height, or that of the garment on top.
        free = dist > far if piece == "main" else (P[:, 1] < V[top][:, 1].min() - .015) & (P[:, 1] > V[np.char.startswith(part.astype(str), "shoe")][:, 1].max() + .008)      # of a stocking: between the hem and the shoe
        if free.sum() < 800:
            if piece == "main": print(f"{name}: hardly anything of the dress is in the open"); return
            # Under a long gown no picture shows the stockings: wool of the gown's own dye, darker. Pale ones flashed whenever a step pushed the skirt aside.
            need = np.zeros((S, S), np.uint8); bad = P[:, 1] > V[np.char.startswith(part.astype(str), "shoe")][:, 1].max() - .004; need[ys[bad], xs[bad]] = 1; g = np.random.default_rng(4); fuzz = cv2.GaussianBlur(g.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 1.1) * 5.0 + cv2.GaussianBlur(g.normal(0, 1, (S, S)).astype(np.float32), (0, 0), 9) * 26.0; gown, _ = raster.fill((uv * S)[F[(part[F] == "main").all(1)]], S, S); c = np.median(lab[gown >= 0], 0); new = np.dstack([c[0] * .52 + 3 + fuzz * .55, np.full((S, S), c[1] * .8), c[2] * .8 + fuzz * .1]).astype(np.float32); finish(file, lab, new, need, tid, F, part, piece, uv, S); print(f"{name}: stockings in the gown's own dye, darker", flush=True)
            if look: cv2.imwrite(str(root.parent / f".agents/under_{name}_{piece}.jpg"), np.hstack([cv2.resize(q, (900, 900), interpolation=cv2.INTER_AREA) for q in (im, cv2.imread(str(file)))]))
            return
        own = np.median(C[free], 0); spread = np.maximum(np.percentile(np.abs(C[free] - own), 90, 0), [9, 4, 5]); foreign = np.zeros(len(P), bool)
        for k in over:
            m = part[F] == k; g = F[m.all(1)]; tk, bk = raster.fill((uv * S)[g], S, S); yk, xk = np.nonzero(tk >= 0)
            if len(yk) < 200: continue
            ck = np.median(lab[yk, xk], 0); a, o = np.linalg.norm((C - ck) / [2.2, 1, 1], axis=1), np.linalg.norm((C - own) / [2.2, 1, 1], axis=1)
            if np.linalg.norm((ck - own) / [2.2, 1, 1]) > 7: foreign |= (a < o * 1.25) & (dist < .20)
        bad = covered | foreign & near | foreign & (dist < .20)
        if piece != "main": bad = P[:, 1] > V[top][:, 1].min() - .015      # everything above the hem
    # A soft rim round it: what is left of the other cloth's edge goes too.
    mask = np.zeros((S, S), np.uint8); mask[ys, xs] = bad; mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))); bad = mask[ys, xs] > 0; good = ~bad & (np.linalg.norm((C - own) / spread, axis=1) < 3.2)
    if good.sum() < 2000: print(f"{name}: too little of the dress is open ({good.sum()})"); return
    # Where to take it from: the same height, and as little further round the body as possible. The search runs over patches, not points, so that the weave stays whole.
    mid = P[:, [0, 2]].mean(0); ang = np.arctan2(P[:, 0] - mid[0], P[:, 2] - mid[1]); key = lambda i: np.stack([P[i, 1] * 3.2, np.sin(ang[i]) * .16, np.cos(ang[i]) * .16, np.hypot(P[i, 0] - mid[0], P[i, 2] - mid[1]) * .5], 1)
    mark = np.zeros((S, S), np.uint8); mark[ys[good], xs[good]] = 1
    for size in ((48, 24, 12, 6) if piece != "hose" else (24, 12, 6)):      # the largest patch of which there are enough in the open
        solid = cv2.erode(mark, np.ones((size, size), np.uint8))
        if solid.sum() > 200: break
    if not solid.any(): print(f"{name}: no whole patch of the {piece} is in the open"); return
    index = -np.ones((S, S), int); index[ys, xs] = np.arange(len(ys)); sy, sx = np.nonzero(solid); rng = np.random.default_rng(3); pick = rng.permutation(len(sy))[:60000]; sy, sx = sy[pick], sx[pick]; tree = cKDTree(key(index[sy, sx])); last = (-9, -9); out = np.zeros((S, S, 3), np.float32); w = np.zeros((S, S), np.float32); win = np.outer(np.hanning(size + 2)[1:-1], np.hanning(size + 2)[1:-1]).astype(np.float32) + 1e-4; half = size // 2; step = size // 3
    # Only the weave itself, measured on open cloth alone: near an edge the blur must not see the other colours.
    ok = np.zeros((S, S), np.float32); ok[ys[good], xs[good]] = 1; soft_ = lambda q, s_: cv2.GaussianBlur(q, (0, 0), s_); grain = lab - soft_(lab * ok[..., None], 7) / np.maximum(soft_(ok, 7), 1e-3)[..., None]
    # Broad colour: from many open points of the same height, so that it runs smoothly from one island of the pattern to the next.
    g_ = np.nonzero(good)[0]; g_ = rng.permutation(g_)[:120000]; tg = cKDTree(key(g_)); u = np.nonzero(bad)[0]; _, q = tg.query(key(u), k=160, workers=-1); broad = np.median(C[g_][q], 1); base = np.zeros((S, S, 3), np.float32); base[ys[u], xs[u]] = broad; have = np.zeros((S, S), np.float32); have[ys[u], xs[u]] = 1; base = cv2.GaussianBlur(base, (0, 0), 9) / np.maximum(cv2.GaussianBlur(have, (0, 0), 9), 1e-4)[..., None]
    need = np.zeros((S, S), np.uint8); need[ys[u], xs[u]] = 1
    for y in range(half, S - half, step):
        for x in range(half, S - half, step):
            box = need[y - half:y + half, x - half:x + half]
            if not box.any(): continue
            yy, xx = np.nonzero(box); c = index[yy + y - half, xx + x - half]; c = c[len(c) // 2]; k = rng.integers(len(sy)) if rng.random() < .5 else np.atleast_1d(tree.query(key(np.array([c]))[0], k=600)[1])[rng.integers(min(600, len(sy)))]; a, e = sy[k], sx[k]; a, e = int(np.clip(a, half, S - half)), int(np.clip(e, half, S - half)); out[y - half:y + half, x - half:x + half] += grain[a - half:a + half, e - half:e + half] * win[..., None]; w[y - half:y + half, x - half:x + half] += win
    # Every pixel of the pattern outside the islands takes the colour of the nearest one inside, so that no old edge shines through at a seam.
    finish(file, lab, base + out / np.maximum(w, 1e-4)[..., None] * 1.15, need, tid, F, part, piece, uv, S); res = cv2.imread(str(file)); print(f"{name}: {bad.mean() * 100:.0f}% of the {piece} painted in its own cloth" + (f" ({', '.join(over)})" if over else ""), flush=True)
    if look: cv2.imwrite(str(root.parent / f".agents/under_{name}_{piece}.jpg"), np.hstack([cv2.resize(q, (900, 900), interpolation=cv2.INTER_AREA) for q in (im, res)]))


if __name__ == "__main__":
    for q in [a for a in sys.argv[1:] if a[0] != "-"]: mend(q, "--look" in sys.argv)

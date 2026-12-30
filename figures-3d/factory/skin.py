"""The paint shop: a bare solid gets its real size, a light mesh, and the surface of a photographed thing.

settle   puts the solid upright on its base at its real size and takes off specks and noise
sheets   photographs it as grey clay from six sides, two sides to a picture
ask      has Astra repaint the clay pictures as photographs, in the materials of the first picture
bake     pulls the photographs into register with the solid and lays them on it: colour, relief, gloss
"""
import hashlib, json, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from scipy.spatial import cKDTree, ConvexHull
sys.path.insert(0, str(Path(__file__).resolve().parent))
from studio import Cam, alike, clay, shade, slim, unbury, vnorm, root
import raster
from glb import Glb, embed
GREY = 150
sm = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def lab(x): return cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
def rgb(x): return cv2.cvtColor(x.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
def volume(V, F): return float(np.einsum("nc,nc->n", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6)

# ---- Upright, clean, at its real size -----------------------------------------------------------------------------------------
def pieces(V, F):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]]); n, l = connected_components(coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(len(V),) * 2), directed=False); return n, l
def keep(V, F, mask): F = F[mask[F].all(1)]; u, inv = np.unique(F, return_inverse=True); return V[u], inv.reshape(-1, 3)
def around(V, F):
    """Matrix that gives every point the mean of its neighbours."""
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr(); A.data[:] = 1; return diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def warts(V, F, small=0.05, high=0.0011, rounds=70):
    """Small bumps and pits that stand alone are faults of the generator and are pressed flat; long ones (hoops, rims, seams) are real and stay."""
    from scipy.sparse.csgraph import connected_components
    A = around(V, F); size = np.ptp(V, 0).max(); S = V.copy()
    for _ in range(rounds): S = A @ S
    h = np.abs(np.einsum("nc,nc->n", V - S, vnorm(S, F))) > high * size; ids = np.nonzero(h)[0]
    if len(ids) == 0: return V, 0
    n, l = connected_components(A[ids][:, ids], directed=False); lo, hi = np.full((n, 3), 1e9), np.full((n, 3), -1e9); np.minimum.at(lo, l, V[ids]); np.maximum.at(hi, l, V[ids]); tiny = np.linalg.norm(hi - lo, axis=1) < small * size; m = np.zeros(len(V)); m[ids[tiny[l]]] = 1
    for _ in range(4): m = np.maximum(m, (A @ m > 0) * 1.0)      # with a rim round each
    m = m > 0; out = V.copy()
    for _ in range(160): out[m] = (A @ out)[m]
    return out, int(tiny.sum())
def spikes(V, F, high=0.0065, base_max=0.025, span_max=0.12, ratio=0.72, rounds=50):
    """Thin needle-like protrusions (e.g. baked solid cheek whiskers or stray jaw spikes) are pressed flush without touching ears, horns, or toes."""
    from scipy.sparse.csgraph import connected_components
    A = around(V, F); size = float(np.ptp(V, 0).max()); S = V.copy()
    for _ in range(rounds): S = A @ S
    disp = np.linalg.norm(V - S, axis=1)
    h = disp > high * size; ids = np.nonzero(h)[0]
    if len(ids) == 0: return V, 0
    n, l = connected_components(A[ids][:, ids], directed=False)
    m = np.zeros(len(V)); count = 0
    for k in range(n):
        pts = ids[l == k]
        if len(pts) < 3: continue
        P = V[pts]; bb = float(np.linalg.norm(P.max(0) - P.min(0)))
        if bb >= span_max * size: continue
        in_p = np.zeros(len(V), dtype=bool); in_p[pts] = True
        bpts = pts[(A[pts] @ (~in_p).astype(np.float64)) > 0]
        base_d = float(np.linalg.norm(V[bpts].max(0) - V[bpts].min(0))) if len(bpts) >= 2 else 0.0
        if base_d < base_max * size and float(disp[pts].max()) > ratio * max(base_d, 1e-6):
            m[pts] = 1.0; count += 1
    if count == 0: return V, 0
    for _ in range(3): m = np.maximum(m, (A @ m > 0) * 1.0)
    mask = m > 0; out = V.copy()
    for _ in range(140): out[mask] = (A @ out)[mask]
    return out, count
def dense(V, F, hole=0.03, n=170, views=60):
    """Hay, straw and heaps come out of the generator full of holes. Carved again from outside: only what some direction can see past the surface is
    empty, everything else is body. `hole`: gaps up to this share of its size are closed."""
    from studio import Cam
    from skimage import measure
    from scipy.ndimage import gaussian_filter, label
    lo, hi = V.min(0), V.max(0); h = (hi - lo).max() / n; ax = [np.arange(lo[k] - 3 * h, hi[k] + 3.5 * h, h) for k in range(3)]; G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); solid_ = np.ones(len(G), bool); v, f = slim(V, F, 60000); k = np.arange(views) + .5; el, az = np.degrees(np.arcsin(1 - 2 * k / views)), (137.508 * k) % 360
    for a, e in zip(az, el):
        c = Cam(a, min(max(e, -89), 89), 420, 420, v); _, z = c.see(v, f); z = cv2.morphologyEx(np.where(z < -1e8, -1e3, z).astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(hole * 380) | 1,) * 2)); q = c.xy(G[solid_]); x, y = np.floor(q).astype(int).T; ok = (x >= 0) & (y >= 0) & (x < 420) & (y < 420); d = np.full(len(q), -1e3, np.float32); d[ok] = z[y[ok], x[ok]]; i = np.nonzero(solid_)[0]; solid_[i[G[solid_] @ c.dir > d + h * .5]] = False
    D = solid_.reshape([len(a) for a in ax]); l, m = label(D); D = l == 1 + np.bincount(l[l > 0] - 1).argmax(); D = gaussian_filter(D.astype(np.float32), 1.0); vv, ff, _, _ = measure.marching_cubes(D, .5); vv = vv * h + [a[0] for a in ax]; ff = ff.astype(np.int64); ff = ff if volume(vv, ff) > 0 else ff[:, ::-1]
    # The fine relief of the first solid is laid back on, where it lies close.
    d, j = cKDTree(V).query(vv, k=4); near = np.clip(1 - d[:, 0] / (2.2 * h), 0, 1)[:, None]; return vv * (1 - near) + V[j].mean(1) * near, ff
def soften(V, F, rounds, lam=0.5, mu=-0.53):
    """Takes off grain without shrinking (Taubin)."""
    A = around(V, F)
    for _ in range(rounds):
        for k in (lam, mu): V = V + k * (A @ V - V)
    return V
def settle(V, F, order):
    """The solid as the thing itself: one piece, upright, flat on its base, in metres, front towards +Z."""
    V = V.astype(np.float64); n, l = pieces(V, F)
    if n > 1:      # specks that float about
        size = np.bincount(l, minlength=n); ok = size > max(200, size.max() * order.get("specks", 0.004)); V, F = keep(V, F, ok[l])
    order["pressed"] = 0
    if order.get("dense"): V, F = dense(V, F, 0.03 if order["dense"] is True else order["dense"])
    if order.get("warts", True):      # fine ones on the full solid, broad ones on a lighter copy
        V, k = warts(V, F); V, F = slim(V, F, 320000); V, k2 = warts(V, F, 0.075, 0.0016, 60); order["pressed"] = k + k2
    if order.get("spikes", order.get("kind") == "animal"):
        V, ks = spikes(V, F); order["pressed"] = int(order.get("pressed", 0)) + ks
    V = soften(V, F, order.get("smooth", 6)); a = np.deg2rad(order.get("turn", 0)); V = V @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    if order.get("stands", True):      # the face it stands on becomes level
        p = V[np.random.default_rng(0).choice(len(V), min(len(V), 60000), replace=False)]; h = ConvexHull(p); q = h.equations[:, :3]; t = p[h.simplices]; area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2; down = np.nonzero(q[:, 1] < -np.cos(np.deg2rad(order.get("lean", 9))))[0]
        if len(down):
            c = max(down, key=lambda i: area[(q @ q[i]) > np.cos(np.deg2rad(1.2))].sum()); near = (q @ q[c]) > np.cos(np.deg2rad(1.2)); d = (q[near] * area[near, None]).sum(0); d /= np.linalg.norm(d); g = np.array([0, -1.0, 0]); v = np.cross(d, g); s, k = np.linalg.norm(v), d @ g
            if s > 1e-6: K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); V = V @ (np.eye(3) + K + K @ K * ((1 - k) / s ** 2)).T
    if "like" in order: return like(V, F, order)
    ext = np.ptp(V, 0); axis, want = next(((i, order[k]) for i, k in ((1, "height"), (0, "width"), (2, "depth")) if k in order), (None, None))
    if want is None: axis, want = int(ext.argmax()), order["longest"]
    V *= want / ext[axis]
    if "box" in order: V *= np.array(order["box"]) / np.ptp(V, 0)      # exactly as large as the thing it stands for, in all three directions
    V -= [(V[:, 0].min() + V[:, 0].max()) / 2, V[:, 1].min(), (V[:, 2].min() + V[:, 2].max()) / 2]
    if order.get("stands", True): V[V[:, 1] < 0.004 * np.ptp(V, 0).max(), 1] = 0
    return V, F

def like(V, F, order):
    """Takes the place of an older shape that hands were fitted to ("like": "assets/models/hand.glb#hammer"): same box, same origin, turned the same
    way, and wherever the old one is a slender handle, the new one is exactly as thick there and runs through the same line."""
    from studio import alike, outline
    A, B, _ = given(dict(model=order["like"], without=order.get("without", []))); lo, size = A.min(0), np.ptp(A, 0); V = V - V.mean(0)
    if size[1] > 2.5 * max(size[0], size[2]):      # long upright tools: the pole becomes plumb
        for _ in range(3):
            y = (V[:, 1] - V[:, 1].min()) / np.ptp(V[:, 1]); k = (y > .25) & (y < .75); q = np.polyfit(V[k, 1], V[k][:, [0, 2]], 1); d = np.array([q[0, 0], 1.0, q[0, 1]]); d /= np.linalg.norm(d); v = np.cross(d, [0, 1.0, 0]); sn, c = np.linalg.norm(v), d[1]
            if sn > 1e-5: K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); V = V @ (np.eye(3) + K + K @ K * ((1 - c) / sn ** 2)).T
    lv, lf = slim(V, F, 9000); views = [(0, 0), (90, 0), (45, 25), (0, 89)]; want = [outline(A, B, *w) for w in views]; best = (-1, 0)
    turned = lambda P, a: P @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]); fitted = lambda P: (P - P.min(0)) / np.ptp(P, 0) * size + lo
    for a in range(0, 360, 5): P = fitted(turned(lv, np.deg2rad(a))); best = max(best, (sum(alike(outline(P, lf, *w), o) for w, o in zip(views, want)) / len(views), a))
    V = fitted(turned(V, np.deg2rad(best[1]))); order["agrees"] = round(best[0], 3); order["turned"] = best[1]; n = 60; edge = np.linspace(lo[1], lo[1] + size[1], n + 1); rod = np.zeros(n, bool); half = np.zeros((n, 2)); mid = np.zeros((n, 2))
    # The old handle, slice by slice (faces cut by planes, because its points are few).
    tri = A[B]
    for i in range(n):
        y = (edge[i] + edge[i + 1]) / 2; P = []
        for a, b in ((0, 1), (1, 2), (2, 0)): p, q = tri[:, a], tri[:, b]; k = (p[:, 1] - y) * (q[:, 1] - y) < 0; t = ((y - p[k, 1]) / (q[k, 1] - p[k, 1]))[:, None]; P.append(p[k] + (q[k] - p[k]) * t)
        P = np.concatenate(P)
        if len(P): a, b = P[:, [0, 2]].min(0), P[:, [0, 2]].max(0); half[i], mid[i] = (b - a) / 2, (a + b) / 2; rod[i] = (half[i] < .026).all()
    if rod.sum() < 6: return V, F
    runs = np.split(np.nonzero(rod)[0], np.nonzero(np.diff(np.nonzero(rod)[0]) > 1)[0] + 1); run = max(runs, key=len); h = np.median(half[run], 0); y0, y1 = edge[run[0]], edge[run[-1] + 1]; cent = np.arange(n); yc = (edge[:-1] + edge[1:]) / 2; nh, nm = np.zeros((n, 2)), np.zeros((n, 2)); which = np.clip(((V[:, 1] - lo[1]) / size[1] * n).astype(int), 0, n - 1)
    for i in cent:
        P = V[which == i][:, [0, 2]]
        if len(P) > 8: a, b = np.percentile(P, [1, 99], axis=0); nh[i], nm[i] = (b - a) / 2, (a + b) / 2
    from scipy.ndimage import gaussian_filter1d
    ok = run[(nh[run] > 1e-4).all(1)]; g = np.interp(yc, yc[ok], np.arange(len(ok))); scale = np.stack([np.interp(yc, yc[ok], gaussian_filter1d(h[k] / nh[ok, k], 1.0, mode="nearest")) for k in (0, 1)], 1); shift = np.stack([np.interp(yc, yc[ok], gaussian_filter1d(nm[ok, k], 1.0, mode="nearest")) for k in (0, 1)], 1); to = np.median(mid[run], 0); step = size[1] / n; w = np.clip((V[:, 1] - y0 + step) / (2 * step), 0, 1) if run[0] > 0 else np.ones(len(V)); w = w * (np.clip((y1 + step - V[:, 1]) / (2 * step), 0, 1) if run[-1] < n - 1 else 1); del g
    for k, ax in ((0, 0), (1, 2)): new = (V[:, ax] - np.interp(V[:, 1], yc, shift[:, k])) * np.interp(V[:, 1], yc, scale[:, k]) + to[k]; V[:, ax] = V[:, ax] * (1 - w) + new * w
    order["handle"] = [round(float(q) * 2000, 1) for q in h]; return V, F

# ---- The clay pictures -----------------------------------------------------------------------------------------------------------
PAIRS = [("front", 0, 0, "back", 180, 0), ("left", 90, 0, "right", -90, 0), ("top", 0, 89.9, "below", 0, -89.9)]
def cams(V, order):
    """Six cameras, two to a sheet; the sheet is wide or tall as the thing is."""
    out = []; pairs = [p for p in PAIRS if not (order.get("no_below") and p[0] == "top")] + ([("into", 40, 50, "into2", 220, 50)] if order.get("hollow") and order.get("look_in", True) else [])      # hollow things are also seen from above at a slant, once from each side
    for a, az, el, b, az2, el2 in pairs:
        e = np.ptp(np.stack([V @ Cam(az, el, 8, 8, V).right, V @ Cam(az, el, 8, 8, V).up], 1), 0); wide = e[0] > 1.15 * e[1]; W, H = (1024, 768) if wide else (768, 1024)
        if order.get("fine"): W, H = W * 3 // 2, H * 3 // 2
        out.append(((a, Cam(az, el, W, H, V)), (b, Cam(az2, el2, W, H, V)), wide))
    return out
def grey(c, V, F, N, ao, order, folder):
    """The clay picture. Of a built thing it shows every seam but no soot in the corners, or the painter paints soot; iron is darker, so that he knows it from wood."""
    if "parts" in order:
        d = np.load(folder / "thing.npz"); names, of = [str(q) for q in d["names"]], d["of"]; from matter import MATTER; k = np.ones(len(V))
        for i, nm in enumerate(names):
            if MATTER[nm].get("metal"): k[F[of == i].ravel()] = 0.5
        ao = ((0.55 + 0.45 * ao) * k - 0.25) / 0.75
    return clay(c, V, F, N, ao, bg=GREY)
def sheets(V, F, N, ao, order, folder):
    folder.mkdir(parents=True, exist_ok=True); names = []
    for (a, ca), (b, cb), wide in cams(V, order):
        ims = [grey(c, V, F, N, ao, order, folder)[0] for c in (ca, cb)]; Image.fromarray(np.concatenate(ims, 0 if wide else 1)).save(folder / f"clay_{a}.png"); names.append((a, b, wide))
    return names
KEEP = "Keep both pictures of the object exactly where they are: identical outline, identical size and position in the frame, every edge, joint, hole and ridge in exactly the same place as in the render. Do not move, resize, crop, turn or straighten anything, and do not add parts that stick out beyond the outline. Same image format, same plain mid-grey background."
LIGHT = "Light: completely flat, soft, even studio light from the camera direction, no cast shadows, no strong highlights or reflections, only soft natural shading inside the hollows. Orthographic look, no perspective. Sharp focus everywhere, high detail in the surface: grain, tool marks, wear, dirt. No text, no other objects, no people."
WHERE = {"front": ("straight from the front", "straight from behind"), "left": ("straight from its left side", "straight from its right side"), "top": ("straight from above", "straight from below"), "into": ("at a slant from above, looking into it", "at a slant from above, looking into it from the opposite side")}
IRON = " Whatever is clearly darker grey in the render is iron or bronze; everything else is not metal."
def iron(order):
    if "parts" not in order: return False
    from matter import MATTER
    return any(MATTER.get(p.get("of", order.get("matter", "oak")), {}).get("metal") for p in order["parts"]) and not MATTER.get(order.get("matter", "oak"), {}).get("metal")
def ask(name, order, folder, names, thing="object"):
    """Repaints the sheets: the first with the original photograph beside it, the others with the first as well."""
    def one(a, refs, extra):
        out, mark = folder / f"photo_{a}.png", folder / f"photo_{a}.key"
        w = WHERE[a]; wide = next(x[2] for x in names if x[0] == a); place = ("above", "below") if wide else ("on the left", "on the right"); text = f"Repaint the first attached 3D render as a real photograph of a real {thing}. The render shows the same {thing} twice: {place[0]} seen {w[0]}, {place[1]} seen {w[1]}. {KEEP}{IRON if iron(order) else ""}\n\n{extra}\n\nThe {thing}: {order['what']}\n\n{LIGHT}\n"; p = folder / f"ask_{a}.txt"; key = hashlib.md5(text.encode() + b"".join(Path(q).read_bytes() for q in [folder / f"clay_{a}.png", *refs])).hexdigest()
        if out.exists() and mark.exists() and mark.read_text() == key: return True      # painted already, from the very same pictures
        p.write_text(text, encoding="utf-8")
        for _ in range(2):
            r = subprocess.run([sys.executable, "art/astra.py", f"make_{name}_{a}", str(p), str(folder / f"clay_{a}.png"), *map(str, refs)], cwd=root, capture_output=True, text=True); print("  ", (r.stdout + r.stderr[-300:]).strip(), flush=True)
            if r.returncode == 0: (root / "art/refs" / f"make_{name}_{a}.png").replace(out); mark.write_text(key); return True
        return False
    first = names[0][0]; pic = folder / "picture.png"; like = f"The second attached image is a photograph of this very {thing}: use exactly the same materials, colours, stains and wear, and continue them sensibly round the sides it does not show."
    if not one(first, [pic], like): return False
    rest = [a for a, _, _ in names if a != first]
    with ThreadPoolExecutor(2) as ex: return all(ex.map(lambda a: one(a, [pic, folder / f"photo_{first}.png"], like + " The third attached image is the finished photograph of its front and back: match it."), rest))

# ---- Photographs into register with the solid ------------------------------------------------------------------------------------------
def register(photo, clayim, mask, step=24, stiff=1.2):
    """One smooth warp that brings the photograph onto the clay picture, from the outline and from ridges and joints inside it."""
    H, W = mask.shape; L = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32); m0 = mask.astype(np.uint8); far = cv2.erode(1 - m0, np.ones((25, 25), np.uint8)) > 0; bg = np.median(L[far], 0) if far.sum() > 500 else np.median(L[: H // 40].reshape(-1, 3), 0); d = np.linalg.norm((L - bg) * [0.8, 1.6, 1.6], axis=2); t = max(8.0, np.percentile(d[far], 99.5) * 1.2 if far.sum() > 500 else 8); pm = (cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.0) > min(t, 16)).astype(np.uint8); pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n, l, st, _ = cv2.connectedComponentsWithStats(1 - pm)
    for k in range(1, n):
        if st[k, 4] < 500 and (m0[l == k].mean() > 0.6): pm[l == k] = 1      # greyish spots inside the thing
    n, l, st, _ = cv2.connectedComponentsWithStats(pm); pm = np.isin(l, 1 + np.nonzero(st[1:, 4] > st[1:, 4].max() * 0.02)[0]).astype(np.uint8); sd = cv2.distanceTransform(pm, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - pm, cv2.DIST_L2, 5); pts, nor, off, wt = [], [], [], []; pick = lambda im, x, y: cv2.remap(im, np.float32(x), np.float32(y), cv2.INTER_LINEAR); s = np.arange(-15, 15.1, 0.5, dtype=np.float32)
    g = cv2.GaussianBlur(m0.astype(np.float32), (0, 0), 3); nx, ny = -cv2.Sobel(g, cv2.CV_32F, 1, 0), -cv2.Sobel(g, cv2.CV_32F, 0, 1); e = cv2.morphologyEx(m0, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) & m0; y, x = np.nonzero(e); q = (x + 3 * y) % 5 == 0; x, y = x[q].astype(np.float32), y[q].astype(np.float32); N = np.stack([nx[y.astype(int), x.astype(int)], ny[y.astype(int), x.astype(int)]], 1); r = np.linalg.norm(N, axis=1); ok = (r > 1e-3) & (x > 3) & (y > 3) & (x < W - 4) & (y < H - 4); x, y, N = x[ok], y[ok], N[ok] / r[ok, None]; c = pick(sd.astype(np.float32), x[:, None] + N[:, :1] * s, y[:, None] + N[:, 1:] * s); up = (c[:, :-1] > 0) & (c[:, 1:] <= 0); cost = np.where(up, np.abs(s[:-1])[None], 99); b = cost.argmin(1); hit = cost.min(1) < 14; pts.append(np.stack([x, y], 1)[hit]); nor.append(N[hit]); off.append(s[b][hit]); wt.append(np.full(hit.sum(), 1.0))
    # Ridges and joints: small windows of the clay picture looked for in the photograph.
    def edges(im, k): g_ = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.6); e_ = np.hypot(cv2.Sobel(g_, cv2.CV_32F, 1, 0), cv2.Sobel(g_, cv2.CV_32F, 0, 1)); e_ *= k; return e_ / (np.sqrt(cv2.GaussianBlur(e_ * e_, (0, 0), 24)) + 3)
    ec, ep = edges(clayim, cv2.erode(m0, np.ones((3, 3), np.uint8))), edges(photo, cv2.erode(pm, np.ones((3, 3), np.uint8))); hw, reach = 26, 10
    for Y in range(hw + reach, H - hw - reach, 26):
        for X in range(hw + reach, W - hw - reach, 26):
            if not m0[Y, X] or ec[Y - hw:Y + hw, X - hw:X + hw].std() < 0.25: continue
            R = cv2.matchTemplate(ep[Y - hw - reach:Y + hw + reach, X - hw - reach:X + hw + reach].astype(np.float32), ec[Y - hw:Y + hw, X - hw:X + hw].astype(np.float32), cv2.TM_CCOEFF_NORMED); _, best, _, (bx, by) = cv2.minMaxLoc(R)
            if best < 0.42 or bx in (0, 2 * reach) or by in (0, 2 * reach): continue
            for ax, v in ((0, bx - reach), (1, by - reach)):
                line = R[by] if ax == 0 else R[:, bx]; k = bx if ax == 0 else by; sharp = 2 * line[k] - line[max(k - 3, 0)] - line[min(k + 3, 2 * reach)]
                if sharp > 0.12: pts.append([[X, Y]]); nor.append([[1.0 - ax, float(ax)]]); off.append([float(v)]); wt.append([min(best, 0.8) * 1.2])
    P, N, S, w = (np.concatenate([np.asarray(q, np.float64) for q in v]) for v in (pts, nor, off, wt)); from scipy.sparse import coo_matrix, diags; from scipy.sparse.linalg import spsolve
    gw, gh = W // step + 2, H // step + 2; gi = P / step; i0 = gi.astype(int); f = gi - i0; m = len(P); rr, cc, v = [], [], []
    for a in (0, 1):
        for b in (0, 1):
            k = (i0[:, 1] + b) * gw + i0[:, 0] + a; u = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1])
            for ax in (0, 1): rr.append(np.arange(m)); cc.append(k + ax * gw * gh); v.append(u * N[:, ax])
    A = coo_matrix((np.concatenate(v), (np.concatenate(rr), np.concatenate(cc))), shape=(m, 2 * gw * gh)).tocsr(); I = np.arange(gw * gh).reshape(gh, gw); rows, cols, vals, q = [], [], [], 0
    for ax in (0, 1):
        for a, b, c2 in ((I[:, :-2], I[:, 1:-1], I[:, 2:]), (I[:-2], I[1:-1], I[2:])): k = a.size; z = q + np.arange(k); rows += [z] * 3; cols += [a.ravel() + ax * gw * gh, b.ravel() + ax * gw * gh, c2.ravel() + ax * gw * gh]; vals += [np.ones(k), -2 * np.ones(k), np.ones(k)]; q += k
    B = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(q, 2 * gw * gh)).tocsr(); rob = np.ones(m)
    for _ in range(6): D = diags(w * rob); z = spsolve((A.T @ D @ A + stiff * B.T @ B + 2e-3 * diags(np.ones(2 * gw * gh))).tocsc(), A.T @ D @ S); res = A @ z - S; rob = 1 / (1 + (res / 1.5) ** 2)
    G = z.reshape(2, gh, gw).astype(np.float32); X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)); mx, my = X + cv2.remap(G[0], X / step, Y / step, cv2.INTER_CUBIC), Y + cv2.remap(G[1], X / step, Y / step, cv2.INTER_CUBIC); warped = cv2.remap(photo, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); good = cv2.remap(pm.astype(np.float32), mx, my, cv2.INTER_LINEAR) > 0.5; both = lambda k: round(alike(mask, k, 1), 3)
    return warped, good, dict(before=both(pm > 0), after=both(good), points=m)

# ---- Photographs onto the solid -----------------------------------------------------------------------------------------------------------
def dilate(img, known, n=10):
    """Spreads colour past the edges of the pieces so that filtering never picks up the background."""
    img = img.copy(); k = known.astype(np.float32); acc = img * k[..., None]
    for _ in range(n): a, b = cv2.blur(acc, (3, 3)), cv2.blur(k, (3, 3)); new = (k == 0) & (b > 0); acc[new] = a[new] / b[new][:, None]; k[new] = 1
    lv = [(acc, k)]
    while min(lv[-1][0].shape[:2]) > 4: a, b = lv[-1]; lv.append((cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.resize(b, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)))
    cur = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
    for a, b in reversed(lv[:-1]): cur = np.where(b[..., None] > 0.999, a, cv2.resize(cur, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR))
    return cur
def relief(lum, known, fine, broad):
    """Slopes read from the photograph's own light and dark."""
    k = known.astype(np.float32); l = lum.astype(np.float32); bl = lambda s: cv2.GaussianBlur(l * k, (0, 0), s) / np.maximum(cv2.GaussianBlur(k, (0, 0), s), 1e-3); h = ((bl(0.8) - bl(3.5)) * fine + (bl(2.5) - bl(14)) * broad) * k; gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(h, cv2.CV_32F, 0, 1, scale=0.125); e = cv2.erode(known.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; return np.where(e, -gx, 0), np.where(e, gy, 0)
def ours(order): return "model" in order or "parts" in order      # shaped by us, not read off a photograph
def given(order):
    """Points, faces and normals of a shape that exists already: "model": "assets/models/hand.glb#hammer", or is put together from "parts" (kit.py). Meshes named in "without" are left out."""
    if "parts" in order: import kit; return kit.build(order)[:3]
    path, name = order["model"].split("#"); raw = open(Path(__file__).resolve().parents[1] / path, "rb").read(); n = struct.unpack("<I", raw[12:16])[0]; g = json.loads(raw[20:20 + n]); body = raw[28 + n:]; nodes = g["nodes"]
    def acc(i): a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]; t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]; k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]; return np.frombuffer(body, t, a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
    def below(i): return [nodes[i]] + [q for c in nodes[i].get("children", []) for q in below(c)]
    V, F, N, k = [], [], [], 0
    for q in below(next(i for i, q in enumerate(nodes) if q.get("name") == name)):
        if "mesh" not in q or q.get("name", "").split("_")[0] in order.get("without", []): continue
        for p in g["meshes"][q["mesh"]]["primitives"]: v = acc(p["attributes"]["POSITION"]).astype(np.float64); V.append(v); N.append(acc(p["attributes"]["NORMAL"]).astype(np.float64)); F.append(acc(p["indices"]).reshape(-1, 3).astype(np.int64) + k); k += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(N)
def unwrap(V, F, size):
    import xatlas
    at = xatlas.Atlas(); at.add_mesh(V.astype(np.float32), F.astype(np.uint32), vnorm(V, F).astype(np.float32)); co, po = xatlas.ChartOptions(), xatlas.PackOptions(); co.max_iterations = 2; co.normal_deviation_weight = 1.2; co.max_cost = 3.0; po.resolution = size; po.padding = 5; po.bilinear = True; at.generate(co, po); m, f, uv = at[0]; return m, f.astype(np.int64), np.asarray(uv, np.float64)
def bake(V, F, N, ao, order, folder, matter):
    """V, F: the full solid with normals. Returns the light mesh and its pictures."""
    own = ours(order); v, f = (V, F) if own else slim(V, F, order.get("triangles", 6000), 5); area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2; S = order.get("texture") or int(2 ** np.clip(np.round(np.log2(np.sqrt(area / 0.62) * order.get("dots", 900))), 9, 11)); m, f2, uv = unwrap(v, f, S); P0 = v[m]; Nl0 = (N if own else vnorm(v, f))[m]; px = uv * S; tid, bar = raster.fill(px[f2].astype(np.float64), S, S); ys, xs = np.nonzero(tid >= 0); t, b = tid[ys, xs], bar[ys, xs].astype(np.float64); P = np.einsum("nk,nkc->nc", b, P0[f2[t]]); Nl = np.einsum("nk,nkc->nc", b, Nl0[f2[t]]); Nl /= np.linalg.norm(Nl, axis=1, keepdims=True) + 1e-9
    if own: Nh, open_ = Nl, np.einsum("nk,nk->n", b, ao[m][f2[t]]) > 0.22      # a shape of ours is its own fine surface; asking the nearest points would hand a board the direction of its nail heads
    else:
        d, j = cKDTree(V).query(P, k=6, workers=-1); w = 1 / (d + 3e-4 * np.ptp(V, 0).max()) ** 2; w *= np.einsum("nkc,nc->nk", N[j], Nl) > 0.1; w += 1e-9; w /= w.sum(1, keepdims=True); Nh = np.einsum("nk,nkc->nc", w, N[j]); Nh /= np.linalg.norm(Nh, axis=1, keepdims=True) + 1e-9; Ps = np.einsum("nk,nkc->nc", w, V[j]); open_ = ao[j[:, 0]] > 0.22
    C, W, stat = [], [], {}
    for (a, ca), (b_, cb), wide in cams(V, order):
        big = np.asarray(Image.open(folder / f"photo_{a}.png").convert("RGB").resize((ca.W, ca.H * 2) if wide else (ca.W * 2, ca.H), Image.LANCZOS))
        for q, (nm, c) in enumerate(((a, ca), (b_, cb))):
            half = big[q * c.H:(q + 1) * c.H] if wide else big[:, q * c.W:(q + 1) * c.W]; tz, z = c.see(V, F); cl, mk = grey(c, V, F, N, ao, order, folder); warped, good, stat[nm] = register(half.copy(), cl, tz >= 0); xy = c.xy(P); x, y = xy[:, 0].astype(np.float32), xy[:, 1].astype(np.float32); inside = (x > 2) & (y > 2) & (x < c.W - 3) & (y < c.H - 3); xi, yi = np.clip(x.astype(int), 0, c.W - 1), np.clip(y.astype(int), 0, c.H - 1); eps = 0.007 * np.ptp(V, 0).max(); near = P @ c.dir > z[yi, xi] - eps; zz = np.where(z < -1e8, z[z > -1e8].min() - 1, z).astype(np.float32); jump = (cv2.dilate(zz, np.ones((3, 3), np.uint8)) - cv2.erode(zz, np.ones((3, 3), np.uint8))) > eps * 2; rim = np.minimum(cv2.distanceTransform((~jump).astype(np.uint8), cv2.DIST_L2, 5), cv2.distanceTransform(good.astype(np.uint8), cv2.DIST_L2, 5)).astype(np.float32); n = len(x); pad = -n % 4096; gx, gy = np.pad(x - 0.5, (0, pad)).reshape(-1, 4096), np.pad(y - 0.5, (0, pad)).reshape(-1, 4096); rm = lambda im, k=cv2.INTER_LINEAR: cv2.remap(im, gx, gy, k, borderMode=cv2.BORDER_REPLICATE).reshape((-1,) + im.shape[2:])[:n]; face = np.clip(Nh @ c.dir, 0, 1); C.append(rm(warped.astype(np.float32) / 255, cv2.INTER_CUBIC)); W.append(inside * near * sm(0.12, 0.5, face) * face ** 3 * (0.004 + 0.996 * sm(1.6, 5.5, rm(rim))) * (0.8 if nm in ("top", "below") else 0.45 if nm.startswith("into") else 1.0) * (1.0 if stat[nm]["after"] >= 0.93 else 0.02))      # a photograph that does not fit its clay picture is not believed
    C, W = np.stack(C), np.stack(W)
    for r in range(1, len(C)):      # the front sets the colour; the others are shifted to agree where they overlap
        for q in range(r):
            o = (W[q] > 0.03) & (W[r] > 0.03)
            if o.sum() > 400: C[r] += np.clip(np.median(C[q][o] - C[r][o], 0), -0.10, 0.10) * 0.9; break
    k = W ** 2; tot = k.sum(0); col = np.einsum("vn,vnc->nc", k, C) / np.maximum(tot, 1e-9)[:, None]; seen = W.max(0) > 0.03; s, u = np.nonzero(seen)[0], np.nonzero(~seen)[0]
    if len(u) and "parts" in order:      # the other side of the same board or rod has the same grain; only if none of it was seen, look further
        import trimesh
        whole = np.load(folder / "thing.npz")["part"]; part = whole[tid[ys, xs]]; size = np.ptp(V, 0).max(); g = np.random.default_rng(1); rest = np.ones(len(u), bool)
        for i in np.unique(part[u]):
            a, b_ = np.nonzero(seen & (part == i))[0], np.nonzero(part[u] == i)[0]
            if len(a) < 200: continue
            tr = cKDTree(P[a]); _, j1 = tr.query(P[u[b_]] + g.normal(0, 0.0008, (len(b_), 3)), k=1, workers=-1); _, j2 = tr.query(P[u[b_]], k=min(24, len(a)), workers=-1); broad, fine = col[a][j2].mean(1), col[a][j1]; new = np.clip(broad + (fine - broad) * 0.85, 0, 1)
            # A face that no camera saw is best painted like the face straight across the same board: the nearest seen point is only its edge, and smears.
            on = whole == i; ray = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(P0, f2[on], process=False)); q_, m_ = P[u[b_]], Nl[u[b_]]; loc, k_, _ = ray.intersects_location(q_ - m_ * 3e-4, -m_, multiple_hits=False)
            if len(k_): far = 0.03; t2 = cKDTree(np.concatenate([P[a], Nh[a] * far], 1)); d_, j3 = t2.query(np.concatenate([loc, -m_[k_] * far], 1), k=1, workers=-1); ok = d_ < 0.012; new[k_[ok]] = col[a][j3[ok]]
            col[u[b_]] = new; rest[b_] = False
        u = u[rest]
    if len(u):      # what no camera saw takes the surface next to it
        g = np.random.default_rng(1); s = g.choice(s, min(len(s), 200000), replace=False); size = np.ptp(V, 0).max(); tr = cKDTree(np.concatenate([P[s] / size, Nh[s] * 0.10], 1)); q = np.concatenate([P[u] / size, Nh[u] * 0.10], 1); _, j1 = tr.query(q + np.concatenate([g.normal(0, 0.006, (len(u), 3)), np.zeros((len(u), 3))], 1), k=1, workers=-1); _, j2 = tr.query(q, k=24, workers=-1); broad, fine = col[s][j2].mean(1), col[s][j1]; col[u] = np.clip(broad + (fine - broad) * 0.75, 0, 1)
    if "parts" in order:      # a small part of another stuff keeps its own colour, whatever the painter made of it
        from matter import MATTER
        d_ = np.load(folder / "thing.npz"); names, number, part = [str(q) for q in d_["names"]], d_["of"][tid[ys, xs]], d_["part"][tid[ys, xs]]; free = np.array([9.0, 5.0, 9.0])
        for i in np.unique(part):
            q = part == i; nm = names[int(number[q][0])]
            if nm == order.get("matter", "oak") or "tone" not in MATTER[nm]: continue
            c_ = lab(col[q]); mid = np.median(c_, 0); off = np.array(MATTER[nm]["tone"], float) - mid; shift = off - np.clip(off, -free, free); calm = 1 - 0.45 * min(1, np.abs(shift).max() / 15); col[q] = np.clip(rgb(mid + shift + (c_ - mid) * calm), 0, 1)
    img = np.zeros((S, S, 3), np.float32); img[ys, xs] = np.clip(col, 0, 1); known = tid >= 0; full = dilate(img, known); lum = full @ np.array([0.3, 0.59, 0.11], np.float32); gx, gy = relief(lum, known, *matter.get("relief", (7.0, 3.5)))
    e1, e2 = P0[f2[:, 1]] - P0[f2[:, 0]], P0[f2[:, 2]] - P0[f2[:, 0]]; u1, u2 = uv[f2[:, 1]] - uv[f2[:, 0]], uv[f2[:, 2]] - uv[f2[:, 0]]; det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; det = np.where(np.abs(det) < 1e-12, 1e-12, det); T = ((e1 * u2[:, 1:] - e2 * u1[:, 1:]) / det[:, None])[t]; T -= Nl * np.einsum("nc,nc->n", T, Nl)[:, None]; T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; Bt = np.cross(Nl, T) * np.sign(-det[t])[:, None]; nx, ny = np.einsum("nc,nc->n", Nh, T), np.einsum("nc,nc->n", Nh, Bt); nz = np.maximum(np.einsum("nc,nc->n", Nh, Nl), 0.25); lim = 0.9; sl = np.zeros((S, S, 3), np.float32); sl[ys, xs, 0], sl[ys, xs, 1] = np.clip(nx / nz, -lim, lim), np.clip(ny / nz, -lim, lim); sl[..., 0] += gx; sl[..., 1] += gy; sl[..., 2] = 1; sl = np.where(known[..., None], sl, [0, 0, 1]).astype(np.float32); sl /= np.linalg.norm(sl, axis=2, keepdims=True); nor = dilate(sl * 0.5 + 0.5, known, 6); rough = np.full((S, S), matter["rough"], np.float32) + (0.5 - lum) * matter.get("sheen", 0.10); mr = np.stack([np.ones_like(rough), np.clip(rough, 0.2, 1), np.full_like(rough, 0)], 2)
    if matter.get("metal"):      # bright rubbed spots are bare metal, soot and rust are not
        L = lab(full.reshape(-1, 3)).reshape(S, S, 3); bare = sm(24, 46, L[..., 0]); mr[..., 2] = bare * matter["metal"]; mr[..., 1] = np.clip(rough + (1 - bare) * 0.22, 0.2, 1)
    if "parts" in order:      # iron next to oak: every part has the gloss of its own matter
        from matter import MATTER
        d_ = np.load(folder / "thing.npz"); names, of = [str(q) for q in d_["names"]], d_["of"]; number = of[tid[ys, xs]]; L = lab(full[ys, xs])[:, 0]
        for k, nm in enumerate(names):
            q = number == k; m = MATTER[nm]; r = m["rough"] + (0.5 - lum[ys, xs][q]) * m.get("sheen", 0.10); bare = sm(24, 46, L[q]) if m.get("metal") else np.zeros(q.sum()); mr[ys[q], xs[q], 1] = np.clip(r + (1 - bare) * (0.22 if m.get("metal") else 0), 0.2, 1); mr[ys[q], xs[q], 2] = bare * m.get("metal", 0)
        mr = dilate(mr, known, 6)
    av = shade(P0, Nl0, f2, 48); av = unbury(P0, f2, av) if "parts" in order else av
    if "parts" in order:      # straw and feathers let the light through; without this they were as dark as the floor of the crate they lie in
        from matter import MATTER
        d_ = np.load(folder / "thing.npz"); least = np.zeros(len(P0)); mine = np.array([MATTER[str(q)].get("least", 0) for q in d_["names"]])[d_["of"]]; [np.maximum.at(least, f2[:, k], mine) for k in range(3)]; av = np.maximum(av, least)
    a = 0.38 + 0.62 * av ** 0.9; return dict(V=P0, N=Nl0, uv=uv, F=f2, c=np.concatenate([np.repeat(a[:, None], 3, 1), np.ones((len(a), 1))], 1)), dict(base=grade(full, order.get("grade")), normal=nor, rough=mr), dict(size=S, area=area, seen=float(seen[open_].mean()), match=stat)

def grade(base, g):
    """A last word on the paint, for coats that came out too bright: {"hue": [from, to] in degrees, "chroma": 0.6, "light": 0.85, "turn": 8, "specks": 1}.
    Touches only colours whose hue lies in the range, with soft ends; `turn` moves the hue by so many degrees, `specks` takes out small pale spots."""
    if not g: return base
    h, w = base.shape[:2]; q = lab(base.reshape(-1, 3)).reshape(h, w, 3).astype(np.float32); c = np.hypot(q[..., 1], q[..., 2]); hue = np.degrees(np.arctan2(q[..., 2], q[..., 1])); a, b = g.get("hue", [-180, 180]); on = np.clip((hue - a) / 12 + .5, 0, 1) * np.clip((b - hue) / 12 + .5, 0, 1) * np.clip((c - 8) / 10, 0, 1); on = cv2.GaussianBlur(on.astype(np.float32), (0, 0), 1.5)
    if g.get("specks"): calm = np.dstack([cv2.medianBlur(np.ascontiguousarray(q[..., 0]), 5)] * 1); wide = cv2.GaussianBlur(q[..., 0], (0, 0), 9); pale = np.clip((q[..., 0] - wide - 4) / 5, 0, 1) * on; q[..., 0] = q[..., 0] * (1 - pale) + np.minimum(calm.reshape(h, w), wide + 2) * pale
    t = np.radians(g.get("turn", 0)); x, y = q[..., 1] * np.cos(t) - q[..., 2] * np.sin(t), q[..., 1] * np.sin(t) + q[..., 2] * np.cos(t); k = g.get("chroma", 1.0); out = np.stack([q[..., 0] * g.get("light", 1.0), x * k, y * k], -1); out = q * (1 - on[..., None]) + out * on[..., None]; return rgb(out.reshape(-1, 3)).reshape(h, w, 3)

# ---- File ------------------------------------------------------------------------------------------------------------------------------------
def save(path, parts, pictures, folder, extras=None):
    """A plain GLB: every part a mesh of its own, all sharing one set of pictures."""
    g = Glb(); ms = [g.mesh({**p, "material": 0, "name": n}) for n, p in parts.items()]; j = dict(asset=dict(version="2.0", generator="opus-settlement factory"), scene=0, scenes=[dict(nodes=list(range(len(ms))))], nodes=[dict(name=n, mesh=i, **({"translation": [float(q) for q in p["at"]]} if "at" in p else {})) for i, (n, p) in enumerate(parts.items())], meshes=ms, materials=[dict(name="made", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.8))])
    if extras: j["nodes"][0]["extras"] = extras
    g.bin += b"\0" * (-len(g.bin) % 4); j.update(accessors=g.acc, bufferViews=g.views, buffers=[dict(byteLength=len(g.bin))]); d = json.dumps(j, separators=(",", ":")).encode(); d += b" " * (-len(d) % 4); Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as o: o.write(struct.pack("<III", 0x46546C67, 2, 28 + len(d) + len(g.bin)) + struct.pack("<II", len(d), 0x4E4F534A) + d + struct.pack("<II", len(g.bin), 0x004E4942) + bytes(g.bin))
    S = pictures["base"].shape[0]; put = lambda a, n, s, q: (lambda im: (im if s == S else im.resize((s, s), Image.LANCZOS)).save(folder / f"{n}.jpg", quality=q, subsampling=0))(Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))); put(pictures["base"], "base", S, 92); put(pictures["normal"], "normal", max(S // 2, 256), 92); put(pictures["rough"], "rough", max(S // 4, 128), 90); embed(path, {0: dict(base=folder / "base.jpg", normal=folder / "normal.jpg", rough=folder / "rough.jpg", strength=0.6)})
    if pictures["rough"][..., 2].max() > 0.05:      # metal lives in the blue channel; the shared writer switches it off
        raw = open(path, "rb").read(); n = struct.unpack("<I", raw[12:16])[0]; q = json.loads(raw[20:20 + n]); q["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] = 1.0; d = json.dumps(q, separators=(",", ":")).encode(); d += b" " * (-len(d) % 4)
        with open(path, "wb") as o: o.write(struct.pack("<III", 0x46546C67, 2, len(raw) - n + len(d)) + struct.pack("<II", len(d), 0x4E4F534A) + d + raw[20 + n:])

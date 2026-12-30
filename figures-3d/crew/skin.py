"""His skin's picture. First stage: the portrait sheets are laid onto the head (crew/build/skin0.png). usage: skin.py first
The head model has one flat layout for the whole head (GNM's own), 4096 pixels wide here."""
import sys; from pathlib import Path; import numpy as np, cv2
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
import raster, man; from body import H as HM, GH
F, UV, T = HM["triangles"], HM["triangle_uvs"].astype(np.float64), HM["template_vertex_positions"].astype(np.float64); SIZE = 4096
KEEP = GH["skin_exterior"][F].all(1)
def layout(size=SIZE):
    """Which triangle every picture point belongs to, and where in it."""
    c = here / "build" / f"layout_{size}.npz"
    if c.exists(): d = np.load(c); return d["tid"], d["bar"]
    P = np.stack([UV[..., 0] * size, (1 - UV[..., 1]) * size], -1)[KEEP]; tid, bar = raster.fill(P, size, size); full = np.nonzero(KEEP)[0]; tid = np.where(tid >= 0, full[np.maximum(tid, 0)], -1).astype(np.int32); np.savez(c, tid=tid, bar=bar); return tid, bar
def mirror():
    """The point on the other half of the head for every point."""
    from scipy.spatial import cKDTree; d, j = cKDTree(T).query(T * [-1, 1, 1]); return j, d
def normals(V):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1); return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)
def blend(pics, weights, bands=7):
    """Pictures of the same place under slightly different light flow into one: coarse differences over a wide seam, fine ones over a narrow seam."""
    w = np.stack(weights); w = w / np.maximum(w.sum(0), 1e-6); best = np.argmax(w, 0); acc = np.zeros_like(pics[0]); norm = np.zeros(pics[0].shape[:2], np.float32); low = [(p * (k > 1e-3)[..., None], (k > 1e-3).astype(np.float32)) for p, k in zip(pics, weights)]
    def soft(a, m, s): b = cv2.GaussianBlur(m, (0, 0), s); return cv2.GaussianBlur(a * (m[..., None] if a.ndim == 3 else m), (0, 0), s) / np.maximum(b, 1e-4)[..., None]
    out = 0; prev = [p for p in pics]
    for b in range(bands):
        s = 1.6 * 2 ** b; sm = [soft(p, m, s) if b < bands - 1 else None for (p, m) in [(q, l[1]) for q, l in zip(pics, low)]]; ws = [cv2.GaussianBlur((best == i).astype(np.float32), (0, 0), s * 1.5) * (weights[i] > 1e-3) for i in range(len(pics))]; tot = np.maximum(sum(ws), 1e-5)
        for i in range(len(pics)): out = out + ((prev[i] - sm[i]) if b < bands - 1 else prev[i]) * (ws[i] / tot)[..., None]
        if b < bands - 1: prev = sm
    return out
def pick(im, x, y):
    """Colours at any number of places of a picture (OpenCV takes no lists longer than 32,767)."""
    n = len(x); w = 8192; m = -(-n // w) * w; a = np.zeros(m, np.float32); b = a.copy(); a[:n] = x; b[:n] = y; return cv2.remap(im, a.reshape(-1, w), b.reshape(-1, w), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).reshape(m, -1)[:n]
def man_mask(sheet):
    """Where the sheet shows the man's skin: not the grey wall, not the shirt."""
    lab = cv2.cvtColor(sheet, cv2.COLOR_BGR2LAB); c = np.hypot(lab[..., 1], lab[..., 2]); k = ((c > 9.5) | (lab[..., 0] < 32)) & ~((lab[..., 0] > 62) & (c < 13)); k = cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, l, st, _ = cv2.connectedComponentsWithStats(k); k = np.isin(l, [i for i in range(1, n) if st[i, 4] > 20000]).astype(np.uint8); return cv2.erode(k, np.ones((7, 7), np.uint8)).astype(np.float32)
def fill(im, k):
    """Colours flow into the places nobody photographed."""
    P = [(im * k[..., None], k.astype(np.float32))]
    while min(P[-1][1].shape) > 4: a, b = P[-1]; P.append((cv2.pyrDown(a), cv2.pyrDown(b)))
    x = P[-1][0] / np.maximum(P[-1][1], 1e-3)[..., None]
    for a, b in P[-2::-1]: x = cv2.pyrUp(x, dstsize=(a.shape[1], a.shape[0])); w = np.clip(b, 0, 1)[..., None]; x = a + x * (1 - w)
    return x
def first():
    f = np.load(root / "art/fit/rescuer.npz"); tid, bar = layout(); on = tid >= 0; tr = F[tid[on]]; w3 = bar[on].astype(np.float64); mir, _ = mirror(); pics, weights = [], []; sheet = cv2.imread(str(here / "refs/head.png")).astype(np.float32) / 255; h, ww = sheet.shape[:2]; skin_ = man_mask(sheet)
    for k in range(3):
        P, V = f["pixels"][k].astype(np.float64), f["posed"][k].astype(np.float64); N = normals(V); cam = np.sign(V[:, 2].mean()); eye = -V / np.linalg.norm(V, axis=1, keepdims=True); face = np.einsum("nc,nc->n", N, eye); w0, h0 = ww // 3, h; t2, zb = raster.depth(P[F[KEEP]], (-np.abs(V[:, 2]))[F[KEEP]].astype(np.float64), w0, h0); zb = cv2.dilate(-zb.astype(np.float32), np.ones((3, 3))) * -1
        for flip in ((0, 1) if k else (0,)):
            idx = mir[tr] if flip else tr; px = np.einsum("nk,nkc->nc", w3, P[idx]); z = np.einsum("nk,nk->n", w3, -np.abs(V[idx, 2])); c = np.einsum("nk,nk->n", w3, face[idx]); xi, yi = np.clip(px[:, 0], 0, w0 - 1), np.clip(px[:, 1], 0, h0 - 1); see = z > zb[yi.astype(int), xi.astype(int)] - .006; inside = (px[:, 0] > 2) & (px[:, 0] < w0 - 3) & (px[:, 1] > 2) & (px[:, 1] < h0 - 3); wt = np.clip((c - .25) / .5, 0, 1) ** 1.5 * see * inside * ([1.25, 1.0, .9][k]) * (.55 if flip else 1)
            col = pick(sheet, px[:, 0] + round(ww * k / 3), px[:, 1]); wt = wt * (pick(skin_, px[:, 0] + round(ww * k / 3), px[:, 1])[:, 0] > .9); a = np.zeros((SIZE, SIZE, 3), np.float32); a[on] = col; b = np.zeros((SIZE, SIZE), np.float32); b[on] = wt; b = cv2.erode(b, np.ones((9, 9))); b = cv2.GaussianBlur(b, (0, 0), 6) * (b > 0); pics.append(a); weights.append(b)
    s = 2; pics = [cv2.resize(p, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) for p in pics]; weights = [cv2.resize(p, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) for p in weights]; out = blend(pics, weights); cover = sum(weights) > 1e-3; return out, cover
def flow(src, dst, most=7.0):
    """Where the painter shifted something by a pixel or two: a smooth field that carries the render onto the painting."""
    g = lambda im: (lambda y: np.clip((y - cv2.GaussianBlur(y, (0, 0), 24)) * 2.2 + 128, 0, 255).astype(np.uint8))(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)); d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); f = d.calc(g(src), g(dst), None); f = np.dstack([cv2.GaussianBlur(cv2.medianBlur(f[..., k], 5), (0, 0), 14) for k in range(2)]); n = np.linalg.norm(f, axis=2, keepdims=True); return f * np.minimum(1, most / np.maximum(n, 1e-6))
def lab(im): return cv2.cvtColor(np.clip(im, 0, 1).astype(np.float32), cv2.COLOR_BGR2LAB)
def bgr(im): return np.clip(cv2.cvtColor(im.astype(np.float32), cv2.COLOR_LAB2BGR), 0, 1)
def second(size):
    """The painter's views (crew/flat.py head) and the sheet from above become one picture."""
    from flat import SETS
    d, sc = man.load(); V = d["head"].astype(np.float64) * sc; N = normals(V); tid, bar = layout(size); on = tid >= 0; tr = F[tid[on]]; w3 = bar[on].astype(np.float32); mir, _ = mirror(); KF = F[KEEP]; P3 = np.einsum("nk,nkc->nc", w3, V[tr].astype(np.float32)); N3 = np.einsum("nk,nkc->nc", w3, N[tr].astype(np.float32)); PM = np.einsum("nk,nkc->nc", w3, V[mir[tr]].astype(np.float32)); NM = np.einsum("nk,nkc->nc", w3, N[mir[tr]].astype(np.float32)); pics, weights, names = [], [], []
    def lay(im, P, Nn, az, el, at, ppm, W, H, strong, name, sharp=1.5, least=.20, field=None):
        a, e = np.radians(az), np.radians(el); dr = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); r = np.array([np.cos(a), 0, -np.sin(a)]); u = np.cross(dr, r); at = np.array(at); xy = lambda q: np.stack([W / 2 + (q - at) @ r * ppm, H / 2 - (q - at) @ u * ppm], 1)
        q = xy(V); _, zb = raster.depth(q[KF].astype(np.float64), (V @ dr)[KF].astype(np.float64), W, H); zb = cv2.erode(zb.astype(np.float32), np.ones((3, 3))); p = xy(P); c = Nn @ dr / (np.linalg.norm(Nn, axis=1) + 1e-9); inside = (p[:, 0] > 3) & (p[:, 0] < W - 4) & (p[:, 1] > 3) & (p[:, 1] < H - 4); xi, yi = np.clip(p[:, 0], 0, W - 1).astype(int), np.clip(p[:, 1], 0, H - 1).astype(int); see = P @ dr > zb[yi, xi] - .004; wt = np.clip((c - least) / .55, 0, 1) ** sharp * see * inside * strong
        x, y = p[:, 0], p[:, 1]
        if field is not None: f = pick(field.astype(np.float32), x, y); x, y = x + f[:, 0], y + f[:, 1]
        k = man_mask(im); wt = wt * (pick(k, x, y)[:, 0] > .9); A = np.zeros((size, size, 3), np.float32); A[on] = pick(im, x, y); B = np.zeros((size, size), np.float32); B[on] = wt; B = cv2.erode(B, np.ones((2 * (size // 700) + 1,) * 2)); B = cv2.GaussianBlur(B, (0, 0), size / 700) * (B > 0); pics.append(A); weights.append(B); names.append(name); print(name, round(float((B > .01).mean()), 3), flush=True)
    for v, strong in (("front", 1.35), ("right45", 1.0), ("right", .95), ("back", .60)):      # the back was painted on the first head; it only counts where no other view looks
        q = SETS["head"]["views"][v]; im = cv2.imread(str(here / f"refs/rp_head_{v}.png")).astype(np.float32) / 255; src = cv2.imread(str(here / f"build/rp_head_{v}.png")); fl = flow(src, (im * 255).astype(np.uint8)); print(v, "shift px mean", np.linalg.norm(fl, axis=2).mean().round(2), "max", np.linalg.norm(fl, axis=2).max().round(2)); a = (q["az"], q["el"], q["at"], q["ppm"], q["w"], q["h"])
        lay(im, P3, N3, *a, strong, v, field=fl)
        if v.startswith("right"): lay(im, PM, NM, *a, strong * .8, v + " mirrored", field=fl)
    sheet = cv2.imread(str(here / "refs/head_back.png")).astype(np.float32) / 255; sk = GH["skin_exterior"]; high = sk & ~GH["ears"] & (V[:, 1] > V[GH["ears"], 1].max()); ppm = 706 / (V[sk, 2].max() - V[sk, 2].min()); zc = V[sk, 2].min() + (sheet.shape[0] / 2 - 12) / ppm; xc = (sheet.shape[1] / 2 - 1644) / ppm; print("from above: skull", round(float(np.ptp(V[high, 0]) * ppm)), "px wide, 462 in the sheet"); lay(sheet, P3, N3, 0, 89.9, (xc, 1.7, zc), ppm, sheet.shape[1], sheet.shape[0], .55, "above", least=.55)
    # One tone: every view is brought to the front's colours where they overlap, one after the other.
    done = [0]; soft = [lab(p) for p in pics]; order = [names.index(n) for n in ("right45", "right45 mirrored", "right", "right mirrored", "back", "above")]
    for i in order:
        o = np.zeros(on.shape, bool); ref = np.zeros((*on.shape, 3), np.float32); tot = np.zeros(on.shape, np.float32)
        for j in done: w = weights[j]; ref += soft[j] * w[..., None]; tot += w
        o = (tot > .05) & (weights[i] > .05)
        if o.sum() > 2000: ref = ref[o] / tot[o][:, None]; sh = np.median(ref, 0) - np.median(soft[i][o], 0); soft[i] = soft[i] + (sh * [.9, .9, .9]).astype(np.float32); print(names[i], "tone moved by", sh.round(1), flush=True)
        done.append(i)
    pics = [bgr(q) for q in soft]; cover = sum(weights) > 2e-3; out = np.clip(blend(pics, weights), 0, 1).astype(np.float32); out = np.clip(fill(out, cv2.erode(cover.astype(np.uint8), np.ones((5, 5), np.uint8))), 0, 1); return out, cover
def tint():
    """The last touch, measured against the sharp faces (tone3.py, bigface.py): the tone of face and neck; red spots and most small moles that the picture does not have go; the crease between the brows, the patch under the lip and the moustache are as soft as there. -> skin2.png"""
    from rig import BALL; from body import GH as G
    im = cv2.imread(str(here / "build/skin1.png")).astype(np.float32) / 255; L = lab(im); size = im.shape[0]; tid, bar = layout(4096); k = 4096 // size; tid, bar = tid[::k, ::k], bar[::k, ::k]; d, sc = man.load(); V = d["head"].astype(np.float64) * sc; on = tid >= 0; X = np.zeros((*tid.shape, 3), np.float32); X[on] = np.einsum("nk,nkc->nc", bar[on], V[F[tid[on]]].astype(np.float32)); X = fill(X, on.astype(np.uint8)); x, y, z = np.abs(X[..., 0]), X[..., 1], X[..., 2]; e = lambda a, b, q: (lambda t: t * t * (3 - 2 * t))(np.clip((q - a) / (b - a), 0, 1)); bl = lambda q, s: cv2.GaussianBlur(q, (0, 0), s)
    face = on & (z > .10) & (y > 1.66) & (y < 1.76); mm = float(np.median(np.linalg.norm(np.diff(X, axis=1), axis=2)[:, :][face[:, 1:] & face[:, :-1]])) * 1000; u = 1 / mm; print("one point of the picture is", round(mm, 3), "mm")
    f = bl(e(1.592, 1.627, y), size / 200)[..., None]; bright = np.clip((L[..., :1] - 25) / 30, 0, 1); L = L + (np.array([-1.5, 5.0, 4.0]) * f + np.array([.0, -3.0, -1.0]) * (1 - f)) * bright
    eye = np.mean([BALL[b][0][1] for b in ("eyeL", "eyeR")]); lip0, lip1 = V[G["lower_lip"]][:, 1].min(), V[G["upper_lip"]][:, 1].max(); nose = V[G["nose_region"]][:, 1].min()
    # spots: smaller than three millimetres, redder or a little darker than the skin round them; a few dark moles stay
    sm, bg = bl(L, .35 * u), bl(L, 2.6 * u); dog = sm - bg; busy = bl(np.abs(L[..., 0] - bl(L[..., 0], .8 * u)), 3.5 * u); calm = 1 - e(1.3, 2.4, busy); parts = e(.016, .024, np.hypot(x - .031, (y - eye) * 1.3)) * (1 - e(.040, .030, x) * e(lip0 - .004, lip0 + .001, y) * e(lip1 + .004, lip1 - .001, y) * (z > .09)) * (1 - e(.062, .054, x) * e(eye + .008, eye + .012, y) * e(eye + .034, eye + .029, y) * (z > .07)); w = calm * parts
    red = np.clip((dog[..., 1] - .9) / 1.6, 0, 1) * w; left = e(-.004, .004, X[..., 0]); dark = np.clip((-dog[..., 0] - 1.0) / 2.0, 0, 1) * (1 - left * e(9, 13, -dog[..., 0])) * w;      # both halves were painted from one side: moles stay on his left only
    L[..., 1] -= dog[..., 1] * .80 * np.maximum(red, dark * .5); L[..., 0] -= dog[..., 0] * .70 * np.maximum(dark, red * .6)
    # folds and beard as soft as in the picture
    cr = e(.015, .009, x) * e(eye + .004, eye + .012, y) * e(eye + .050, eye + .038, y) * (z > .09); fold = bl(L[..., 0], .3 * u) - bl(L[..., 0], 5 * u); L[..., 0] -= np.minimum(fold, 0) * .60 * cr
    skin = bl(L[..., 0], 9 * u) + 5; patch = e(.019, .011, x) * e(lip0 - .001, lip0 - .004, y) * e(lip0 - .027, lip0 - .017, y) * (z > .09); beard = e(.040, .030, x) * e(lip1 - .001, lip1 + .002, y) * e(nose + .003, nose - .002, y) * (z > .09); L[..., 0] += np.maximum(skin - L[..., 0], 0) * (.42 * bl(patch.astype(np.float32), 1.5 * u) + .20 * bl(beard.astype(np.float32), 1.5 * u))
    warm = .55 * bl(patch.astype(np.float32), 1.5 * u) + .15 * bl(beard.astype(np.float32), 1.5 * u); hair = np.clip((skin - L[..., 0]) / 25, 0, 1); far = bl(L[..., 1:], 12 * u); L[..., 1:] += (far - L[..., 1:]) * (warm * (.35 + .65 * hair))[..., None]
    # stubble is greyer and darker than the skin under it, not redder; ears no redder than the cheeks
    full = np.zeros(tid.shape, np.float32); full[on] = np.einsum("nk,nk->n", bar[on], (G["upper_lip"] | G["lower_lip"])[F[tid[on]]].astype(np.float32)); lips = bl(full, 1.2 * u); full = np.zeros(tid.shape, np.float32); full[on] = np.einsum("nk,nk->n", bar[on], G["ears"][F[tid[on]]].astype(np.float32)); ear = bl(full, 2.0 * u)
    zone = e(nose + .006, nose - .004, y) * e(1.560, 1.590, y) * e(-.01, .03, z) * (1 - np.clip(lips * 1.6, 0, 1)); hr = np.clip((bl(L[..., 0], 9 * u) + 5 - L[..., 0]) / 25, 0, 1); near = bl(hr, 1.2 * u); L[..., 1] -= (2.5 + 8.5 * near) * zone; L[..., 2] -= (2.0 + 8.0 * near) * zone; L[..., 1] -= 5.0 * ear; L[..., 2] -= 2.0 * ear
    # round the eyes the painting was too red and under the lashes too dark; the hollow below them is deeper in the picture; lips less red; brows less solid at their inner ends, so that single hairs show
    ring = np.hypot((x - .0315) / .0215, (y - eye) / .0135); round_ = e(1.55, .85, ring) * (z > .06); near = e(1.25, .75, np.hypot((x - .0315) / .0175, (y - eye + .001) / .0095)) * (z > .06); trough = np.exp(-((y - eye + .0158) / .0042) ** 2 - ((x - .029) / .0145) ** 2) * (z > .06)
    lidup = near * e(eye + .001, eye + .005, y); L[..., 0] += 5.5 * near + 6.0 * lidup - 3.0 * trough; bag = np.exp(-((y - eye + .0165) / .0060) ** 2 - ((x - .030) / .016) ** 2) * (z > .06); crease = bl(L[..., 0], .3 * u) - bl(L[..., 0], 6 * u); L[..., 0] -= np.minimum(crease, 0) * .60 * bag; L[..., 1] -= 6.5 * round_ + 4.0 * trough; L[..., 2] -= 4.8 * round_ + 4.5 * trough; L[..., 1] -= 6.0 * lips; L[..., 0] -= 3.0 * lips
    br = e(.062, .056, x) * e(.004, .008, x) * e(eye + .007, eye + .011, y) * e(eye + .038, eye + .032, y) * (z > .06); solid = np.clip((bl(L[..., 0], 9 * u) + 8 - L[..., 0]) / 28, 0, 1) * br; L[..., 0] += solid * (4.0 + 11.0 * e(.027, .012, x)); L[..., 1:] += (far - L[..., 1:]) * (solid * .30)[..., None]
    # The painting has dark lashes on the upper lids. He has single lashes of his own, and when the lid closed over the eye that paint was drawn out into black: the lid gets the colour of the skin beside it, a little darker, with a fine dark line at its edge.
    import codes; T_ = HM["template_vertex_positions"].astype(np.float64); full = np.full(tid.shape, 9.0, np.float32); edge = np.full(tid.shape, -9.0, np.float32)
    for name, sg in (("left_eye", 1), ("right_eye", -1)):
        i = codes.rim(name)[0]; d_ = np.minimum(codes.along(i, .016), .016); m = on & (np.sign(X[..., 0]) == sg) & (np.abs(x - .031) < .024) & (np.abs(y - eye) < .020) & (z > .06); full[m] = np.einsum("nk,nk->n", bar[m], d_[F[tid[m]]].astype(np.float32)); o = np.argsort(V[i, 0]); edge[m] = y[m] - np.interp(X[..., 0][m], V[i[o], 0], V[i[o], 1])
    bag, socket = [np.median(L[on & (x > a) & (x < b) & (y > eye + c) & (y < eye + d) & (z > .05)], 0) for a, b, c, d in ((.020, .042, -.020, -.013), (.038, .046, .0015, .0055))]; tone = bag * .62 + socket * .38; print('skin under the eye', bag.round(1), 'in the socket', socket.round(1)); w = e(.0012, .0022, full) * e(.0082, .0056, full) * e(-.0002, .0006, edge) * e(.0225, .0185, np.abs(x - .031)); w = bl(w.astype(np.float32), .25 * u); fine = L - bl(L, 1.3 * u); L = L * (1 - w[..., None]) + (tone + fine * .22) * w[..., None]; line = .80 * bl((e(.0016, .0009, full) * e(-.0004, .0002, edge) * e(.0215, .0165, np.abs(x - .031))).astype(np.float32), .20 * u); L = L * (1 - line[..., None]) + np.array([15.0, 6.0, 6.0]) * line[..., None]; print("lids: skin colour", tone.round(1), "on", int((w > .5).sum()), "points")
    cv2.imwrite(str(here / "build/skin2.png"), (bgr(L) * 255 + .5).astype(np.uint8)); print("face tinted; spots softened on", round(float((np.maximum(red, dark)[on] > .3).mean() * 100), 2), "% of the skin")
SLIM = .82      # height of the painted brows against what the painting gave them: 12.3 mm on the average, the picture has 10.9, and the owner wants them a little finer still
def brows():
    """His brows were painted heavier than the picture has them. The painted band is drawn together towards its own middle line, the skin round it gives way; the hairs that grow on it follow (visage.py).
    build/skin1_wide.png (as painted) -> build/skin1.png, build/brow.npz (upper and lower edge of each brow)"""
    from rig import BALL
    wide, one = here / "build/skin1_wide.png", here / "build/skin1.png"
    if not wide.exists(): wide.write_bytes(one.read_bytes())
    im = cv2.imread(str(wide)).astype(np.float32) / 255; size = im.shape[0]; d, sc = man.load(); V = d["head"].astype(np.float64) * sc; eye = np.mean([BALL[b][0][1] for b in ("eyeL", "eyeR")]); e = lambda a, b, q: (lambda t: t * t * (3 - 2 * t))(np.clip((q - a) / (b - a), 0, 1))
    # the forehead laid out flat from the front, PP points to a millimetre: which place of the picture lies there
    PP = 12; W, Hh = 150 * PP, 60 * PP; mid = V[F].mean(1); sel = np.nonzero(KEEP & (mid[:, 2] > .045) & (np.abs(mid[:, 0]) < .080) & (mid[:, 1] > eye - .010) & (mid[:, 1] < eye + .060))[0]; P = np.stack([(V[F[sel]][..., 0] * 1000 + 75) * PP, (55 - (V[F[sel]][..., 1] - eye) * 1000) * PP], -1); tid, bar = raster.fill(P, W, Hh); on = tid >= 0; uc = np.stack([UV[..., 0], 1 - UV[..., 1]], -1) * size; at = np.zeros((Hh, W, 2), np.float32); at[on] = np.einsum("nk,nkc->nc", bar[on], uc[sel[tid[on]]]); flat = cv2.remap(im, at[..., 0] - .5, at[..., 1] - .5, cv2.INTER_CUBIC); lum = cv2.GaussianBlur(flat @ np.array([.11, .59, .30], np.float32), (0, 0), .7 * PP)
    # upper and lower edge, column by column: halfway between the darkest of the brow and the skin over it
    xs = np.arange(W) / PP - 75; ys = 55 - np.arange(Hh) / PP; top, bot = np.full(W, np.nan), np.full(W, np.nan); a, b = int((55 - 24) * PP), int((55 - 4.5) * PP)
    for i in range(W):
        if not 7 < abs(xs[i]) < 61: continue
        c = lum[a:b, i]; skin = np.percentile(lum[int((55 - 32) * PP):int((55 - 25) * PP), i], 50); j = int(np.argmin(c)); t = c[j] + .5 * (skin - c[j]); u = j
        if skin - c[j] < .12: continue
        while u > 0 and c[u] < t: u -= 1
        v = j
        while v < len(c) - 1 and c[v] < t: v += 1
        top[i], bot[i] = ys[a + u], ys[a + v]
    for q in (top, bot):
        for sg in (xs < 0, xs >= 0): k = sg & np.isfinite(q); q[sg] = np.interp(xs[sg], xs[k], q[k])
    half = W // 2; soft = lambda q: np.concatenate([cv2.GaussianBlur(h.reshape(1, -1).astype(np.float32), (0, 0), 2.2 * PP, borderType=cv2.BORDER_REPLICATE)[0] for h in (q[:half], q[half:])]); top, bot = soft(top), soft(bot); ax = np.abs(xs); k = 1 - (1 - SLIM) * e(5, 12, ax) * e(68, 60, ax) - .08 * e(42, 56, ax)
    # from below only as much as there is bare skin between the brow and the crease of the lid, the rest from above; inside the band everything comes nearer together, outside it the skin is drawn after
    room = np.clip(bot - (5.6 - 3.2 * ((ax - 31) / 16) ** 2), .8, 6.0); give = (top - bot) * (1 - k); low = np.minimum(give * .5, .28 * room); high = give - low; nt, nb = top - high, bot + low; Y = np.broadcast_to(ys[:, None], (Hh, W)); src = np.where(Y > nt, Y + high * (1 - e(0, 1, (Y - nt) / 9.0)), np.where(Y < nb, Y - low * (1 - e(0, 1, (nb - Y) / room)), bot + (Y - nb) * (top - bot) / (nt - nb))); fold = np.diff(src[::-1], axis=0).min() * PP; print("nothing is folded over:", bool(fold > .1), "least stretch", round(float(fold), 2))
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(Hh, dtype=np.float32)); there = cv2.remap(at, gx, ((55 - src) * PP).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); ok = cv2.erode(on.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0; move = (there - at) * ok[..., None]; move[np.linalg.norm(move, axis=2) > 40] = 0
    T4, B4 = layout(4096); s = 4096 // size; T4, B4 = T4[::s, ::s], B4[::s, ::s]; m = np.isin(T4, sel); X = np.einsum("nk,nkc->nc", B4[m], V[F[T4[m]]]); fx, fy = (X[:, 0] * 1000 + 75) * PP - .5, (55 - (X[:, 1] - eye) * 1000) * PP - .5; mv = pick(move, fx, fy); g = np.nonzero(m); new = im.copy(); far = np.linalg.norm(mv, axis=1) > .02; new[g[0][far], g[1][far]] = pick(im, g[1][far] + mv[far, 0], g[0][far] + mv[far, 1])
    cv2.imwrite(str(one), (np.clip(new, 0, 1) * 255 + .5).astype(np.uint8)); np.savez(here / "build/brow.npz", x=xs, top=nt, bot=nb, wide_top=top, wide_bot=bot); g = (np.abs(xs) > 14) & (np.abs(xs) < 52); print("brows", round(float((top - bot)[g].mean()), 2), "->", round(float((nt - nb)[g].mean()), 2), "mm high;", int(far.sum()), "points of the picture moved")
def creases():
    """Lines that come into a face when it smiles: crow's feet, the fold under the eye, the fold from nose to mouth. Red and green: how the skin tilts there, blue: how deep. The page lays them on as far as he smiles. -> build/crease.png"""
    size = 2048; tid, bar = layout(4096); k = 4096 // size; tid, bar = tid[::k, ::k], bar[::k, ::k]; d, sc = man.load(); V = d["head"].astype(np.float64) * sc; on = tid >= 0; X = np.zeros((*tid.shape, 3), np.float32); X[on] = np.einsum("nk,nkc->nc", bar[on], V[F[tid[on]]].astype(np.float32)); X = fill(X, on.astype(np.uint8)); x, y, z = np.abs(X[..., 0]), X[..., 1], X[..., 2]; e = lambda a, b, q: (lambda t: t * t * (3 - 2 * t))(np.clip((q - a) / (b - a), 0, 1)); from rig import BALL; import codes
    lid = V[codes.rim("left_eye")[1]]; C = lid[np.argmax(lid[:, 0])]; s = np.hypot(x - C[0], z - C[2]) * np.where((x > C[0]) | (z < C[2] - .002), 1, -1); dy = y - C[1]; h = np.zeros(tid.shape, np.float32); front = z > .03
    for ang, s0, lng, bend, deep in ((27, .0046, .0115, -9, .75), (9, .0040, .0160, -4, 1.0), (-9, .0042, .0170, -3, .95), (-28, .0052, .0130, 6, .70)): a = np.radians(ang); h = np.maximum(h, deep * np.exp(-((dy - np.tan(a) * s - bend * s * s) * np.cos(a) / .00058) ** 2) * e(s0, s0 + .0035, s) * e(s0 + lng, s0 + lng * .40, s) * front)
    h = np.maximum(h, .42 * np.exp(-((dy + .0118 - 34 * (x - .0335) ** 2) / .00090) ** 2) * e(.021, .028, x) * e(.051, .043, x) * (z > .08))
    ys, xs = np.array([1.6500, 1.6560, 1.6640, 1.6730, 1.6820, 1.6910]), np.array([.0392, .0388, .0370, .0332, .0285, .0240]); h = np.maximum(h, .80 * np.exp(-((x - np.interp(y, ys, xs)) / .00125) ** 2) * e(1.6500, 1.6600, y) * e(1.6920, 1.6830, y) * (z > .085)); h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), .8)
    px = float(np.median(np.linalg.norm(np.diff(X, axis=1), axis=2)[:, :][on[:, 1:] & on[:, :-1] & (z[:, 1:] > .09)])); g = -h * .00034; gx, gy = (np.roll(g, -1, 1) - np.roll(g, 1, 1)) / (2 * px), (np.roll(g, -1, 0) - np.roll(g, 1, 0)) / (2 * px); im = np.stack([np.clip(-gx * .5 + .5, 0, 1), np.clip(-gy * .5 + .5, 0, 1), np.clip(h, 0, 1)], -1); cv2.imwrite(str(here / "build/crease.png"), (im[..., ::-1] * 255 + .5).astype(np.uint8)); print("creases drawn, steepest", round(float(np.abs(gx).max()), 2), "points touched", int((h > .1).sum()))
if __name__ == "__main__":
    if sys.argv[1] == "tint": tint(); sys.exit()
    if sys.argv[1] == "creases": creases(); sys.exit()
    if sys.argv[1] == "brows": brows(); sys.exit()
    if sys.argv[1] == "first": out, cover = first(); out = np.clip(out, 0, 1).astype(np.float32); out = np.clip(fill(out, cv2.erode(cover.astype(np.uint8), np.ones((7, 7), np.uint8))), 0, 1); f = "skin0"
    else: out, cover = second(int(sys.argv[2]) if len(sys.argv) > 2 else 2048); f = "skin1_wide"      # brows() makes skin1 of it
    cv2.imwrite(str(here / f"build/{f}.png"), (out * 255 + .5).astype(np.uint8)); print("covered", round(float(cover.mean()), 3)); cv2.imwrite(str(here / f"look/{f}.jpg"), cv2.resize((out * 255).astype(np.uint8), (1000, 1000), interpolation=cv2.INTER_AREA))

"""Small pictures of cloth, leather and skin that repeat without a seam: red and green the relief, blue the shade (half = unchanged). -> crew/build/weave_NAME.png
SIZE: how many metres one repeat measures (the page reads it from crew/build/weave.json)."""
import json; from pathlib import Path; import numpy as np, cv2
here = Path(__file__).resolve().parent; S = 1024; g = np.random.default_rng(7); Y, X = np.mgrid[0:S, 0:S] / S; SIZE = {}
def blur(a, s):
    k = int(4 * s + 2); return cv2.GaussianBlur(np.pad(a, ((k, k), (k, k)), mode="wrap").astype(np.float32), (0, 0), s)[k:-k, k:-k]
def rough(size, seed): return (lambda a: a / a.std())(blur(np.random.default_rng(seed).normal(size=(S, S)), size))
def save(name, metres, h, shade, steep=1.0):
    """h: height in millimetres."""
    px = metres * 1000 / S; dx, dy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px), (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * px); n = np.stack([-dx * steep, -dy * steep, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); im = np.stack([n[..., 0] * .5 + .5, n[..., 1] * .5 + .5, np.clip(shade * .5, 0, 1)], -1); cv2.imwrite(str(here / f"build/weave_{name}.png"), (np.clip(im[..., ::-1], 0, 1) * 255 + .5).astype(np.uint8)); SIZE[name] = metres; print(name, "relief", round(float(np.degrees(np.arccos(n[..., 2])).mean()), 1), "degrees, shade", shade.mean().round(3), shade.std().round(3))
def strokes(n, lng, wide, curl, seed):
    """Fibres laid one over another: height and tone."""
    r = np.random.default_rng(seed); h = np.zeros((S, S), np.float32); t = np.full((S, S), 1.0, np.float32); m = 8
    for i in range(n):
        p = r.uniform(0, S, 2); a = r.uniform(0, 2 * np.pi); st = r.uniform(*lng) / m; b = r.normal(0, curl); pts = [p.copy()]
        for _ in range(m): a += b + r.normal(0, curl * .5); p = p + st * np.array([np.cos(a), np.sin(a)]); pts.append(p.copy())
        q = np.array(pts); hv = .35 + .65 * (i / n) + r.normal(0, .08); u = r.uniform(); tv = r.normal(.83, .05) if u < .10 else r.normal(1.12, .04) if u > .80 else r.normal(1.0, .045); w = int(r.integers(wide[0], wide[1] + 1)); lo, hi = q.min(0) - 4, q.max(0) + 4
        for ox in (-S, 0, S):
            for oy in (-S, 0, S):
                if hi[0] + ox < 0 or lo[0] + ox > S or hi[1] + oy < 0 or lo[1] + oy > S: continue
                k = np.round((q + [ox, oy]) * 16).astype(np.int32).reshape(-1, 1, 2); cv2.polylines(h, [k], False, float(hv), w, cv2.LINE_AA, 4); cv2.polylines(t, [k], False, float(tv), w, cv2.LINE_AA, 4)
    return h, t
import sys; WANT = sys.argv[1:]      # names of the pictures to make; none: all
if WANT: old = json.loads((here / "build/weave.json").read_text()); SIZE.update(old); save_, save = save, lambda name, *a: save_(name, *a) if name in WANT else None
def band(size, seed, wide=1.75):
    """Bumps of one size only, in no order: rough at `size` minus rough at `wide` times that."""
    n = np.random.default_rng(seed).normal(size=(S, S)); a = blur(n, size) - blur(n, size * wide); return a / a.std()
# fleece: a short pile that curls into small worms and tufts, 1.6 mm from one to the next, as in crew/refs/sharp_portrait.png and sharp_front.png; a few loose fibres on top
curl = np.tanh(.75 * band(4.7, 40, 1.7)) * 1.25; fine = band(2.2, 41); tuft = band(17, 42); h, t = strokes(2600, (14, 44), (1, 2), .30, 3); fib = blur(h, .8); fib = fib / (fib.std() + 1e-9) * .25; pile = curl * .66 + fine * .17 + tuft * .16 + fib * .08; save("fleece", .080, blur(pile, 1.1) * .150, 1 + (np.exp(curl * .115) - 1.0) + fine * .050 + tuft * .030 + (blur(t, .8) - blur(t, 40)) * .7 + rough(26, 7) * .020, .85)
# nylon: plain weave, 40 threads
def plain(n, irr, seed):
    wx, wy = blur(np.random.default_rng(seed).normal(size=(S, S)), 9) * irr, blur(np.random.default_rng(seed + 1).normal(size=(S, S)), 9) * irr; u, v = X * n + wx, Y * n + wy; i, j = np.floor(u).astype(int), np.floor(v).astype(int); fu, fv = u - i - .5, v - j - .5; over = (i + j) % 2 == 0; warp = np.sqrt(np.clip(1 - (fu * 2.05) ** 2, 0, 1)) * np.cos(fv * np.pi) ** .7; weft = np.sqrt(np.clip(1 - (fv * 2.05) ** 2, 0, 1)) * np.cos(np.clip(fu, -.5, .5) * np.pi) ** .7; a = np.where(over, warp, weft); return np.nan_to_num(a), over
def canvas(n, m, irr, seed, stand=.55):
    """Coarse canvas: threads across (n of them) stand out as rows of beads, those along (m) lie deeper between them; no bead like the next."""
    r = np.random.default_rng(seed); wx, wy = blur(r.normal(size=(S, S)), 10) * irr, blur(r.normal(size=(S, S)), 10) * irr; u, v = X * m + wx, Y * n + wy; i, j = np.floor(u).astype(int), np.floor(v).astype(int); fu, fv = u - i - .5, v - j - .5; over = (i + j) % 2 == 0; tone, size = r.normal(1, .07, (n, m)), r.normal(1, .09, (n, m)); a, b = tone[j % n, i % m], size[j % n, i % m]; bead = np.sqrt(np.clip(1 - (fu / .62) ** 2 - (fv / .56) ** 2, 0, 1)) * b; deep = np.sqrt(np.clip(1 - (fu / .50) ** 2 - (fv / .66) ** 2, 0, 1)) * stand * b; return np.where(over, bead, deep), over, a
dark = lambda h, k: (lambda s: s / s.mean())(k + (1 - k) * np.clip((h - np.percentile(h, 4)) / (np.percentile(h, 97) - np.percentile(h, 4)), 0, 1) ** .85)      # how light the cloth is between its deepest gaps (k) and the tops of its threads
h, over, tone = canvas(46, 42, 2.6, 11, .70); h = blur(h, 1.4); fibre = np.where(over, np.sin(Y * S * .95 + 2 * np.sin(X * 60)), np.sin(X * S * .95 + 2 * np.sin(Y * 60))); save("nylon", .0780, h * .46 + fibre * .008 + rough(3, 9) * .006, dark(h, .19) * (1 + (tone - 1) * .55) + rough(16, 12) * .020, .95)      # canvas as in the sharpened portrait: rows of beads, 1.7 mm apart
# webbing: ribs that run across the strap, 2.4 mm apart, each made of fine threads that change places from rib to rib
u, v = X * 20, Y * 40; rib = np.floor(u).astype(int); fu = u - rib - .5; vv = v + .5 * (rib % 2); fv = vv - np.floor(vv) - .5; R = np.sqrt(np.clip(1 - (fu * 1.92) ** 2, 0, 1)); T_ = np.sqrt(np.clip(1 - (fv * 1.9) ** 2, 0, 1)); gb = np.random.default_rng(29).normal(1, .13, (20, 40))[rib % 20, np.floor(vv).astype(int) % 40]; h = R * (.52 + .48 * T_) * (.86 + .14 * gb) + rough(5, 30) * .035; h = blur(h, 1.0); save("webbing", .0480, h * .46 + rough(3, 13) * .008, dark(h, .10) * (.80 + .20 * gb) + rough(14, 14) * .02, .95)
# binding: the same canvas, a little finer
h, over, tone = canvas(40, 36, 2.2, 31, .70); h = blur(h, 1.3); save("binding", .0560, h * .32 + rough(3, 15) * .006, dark(h, .20) * (1 + (tone - 1) * .5) + rough(18, 16) * .022, .95)
# twill of the trousers: steep diagonal ribs, paler flecks of the cross thread
n = 48; a = X * n + Y * n; f = a - np.floor(a) - .5; seg = Y * n * 1.0 - X * n * .5; h = np.sqrt(np.clip(1 - (f * 2) ** 2, 0, 1)) * (.72 + .28 * np.abs(np.sin(np.pi * seg))); fleck = (blur(np.random.default_rng(17).random((S, S)), 1.6) - .5) * 9; save("twill", .0300, h * .11 + rough(3, 18) * .006, 1 + (h - .6) * .42 + np.clip(fleck, -1, 1.6) * .10 + rough(20, 19) * .03, .9)
def cells(n, seed, k=2):
    from scipy.spatial import cKDTree
    p = np.random.default_rng(seed).random((n, 2)); q = np.concatenate([p + [a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)]); d, i = cKDTree(q).query(np.stack([X.ravel(), Y.ravel()], 1), k=k, workers=-1); return [d[:, j].reshape(S, S) for j in range(k)], (i[:, 0] % n).reshape(S, S)
# leather: grain of small cells with creases between them
(d1, d2), i = cells(2600, 20); e = np.clip((d2 - d1) * S / 6, 0, 1); (f1, f2), _ = cells(9000, 21); e2 = np.clip((f2 - f1) * S / 3.5, 0, 1); h = e ** .6 * .085 + e2 ** .7 * .022 + rough(40, 22) * .03; save("leather", .0420, h, 1 + (e - .8) * .16 + rough(30, 23) * .035, .9)
# skin: pores and the fine net of lines between them
(d1, d2), i = cells(5200, 24); e = np.clip((d2 - d1) * S / 5, 0, 1); (p1, p2), _ = cells(2100, 25); pore = np.exp(-(p1 * S / 2.6) ** 2); a = np.sin(2 * np.pi * (X * 46 + rough(26, 26) * .25)) * np.sin(2 * np.pi * (Y * 40 + rough(26, 27) * .25)); h = e ** .7 * .026 - pore * .050 + a * .004 + rough(9, 28) * .006; save("skin", .0300, blur(h, .8), 1 + (blur(e, 1) - .75) * .05 - pore * .10, 1.0)
(here / "build/weave.json").write_text(json.dumps(SIZE))

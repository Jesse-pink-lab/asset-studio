"""Pictures for the harbour -> crew/play/assets. Scans from Poly Haven (CC0): brown_planks_03, wood_planks_grey, rough_wood, rock_tile_floor, medieval_blocks_03, medieval_red_brick, corrugated_iron, rusty_metal_02, rust_coarse_01, scythian_tombs_puresky. Pictures made by Astra: refs/far_*.png, endgrain, openings, quaywall.
usage: python crew/scenery.py [boards piles stone brick metal sky far quay granite openings inside ends ripples]     without a name: everything"""
import sys
from pathlib import Path
import numpy as np, cv2
here = Path(__file__).resolve().parent; T = here.parent / "third_party/polyhaven"; out = here / "play/assets"; refs = here / "refs"
lin = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4); srgb = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
def read(f): a = cv2.imread(str(f), cv2.IMREAD_COLOR); assert a is not None, f; return a[..., ::-1].astype(np.float32) / 255
def save(name, a, q=88): a = (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8); a = a[..., [2, 1, 0, 3]] if a.shape[-1] == 4 else a[..., ::-1]; cv2.imwrite(str(out / f"{name}.webp"), a, [cv2.IMWRITE_WEBP_QUALITY, q]); print(f"{name:14s} {a.shape[1]}x{a.shape[0]}  {(out / f'{name}.webp').stat().st_size / 1e3:6.0f} kB")
def size(a, w, h): return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if w < a.shape[1] else cv2.INTER_CUBIC)
def unit(n): v = n * 2 - 1; v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6); return v * .5 + .5
def three(name, folder, res, w, tone=None, q=86, sat=1.0):
    d, n, a = (read(T / folder / f"{k}_{res}.jpg") for k in ("diff", "nor", "arm")); c = lin(size(d, w, w))
    if sat != 1: l = c @ np.array([.2126, .7152, .0722], np.float32); c = l[..., None] + (c - l[..., None]) * sat
    if tone is not None: c = c * np.array(tone, np.float32)
    save(name + "_diff", srgb(np.clip(c, 0, 1)), q); save(name + "_nor", unit(size(n, w, w)), 88); save(name + "_arm", size(a, w, w), 82); print("   mean", np.round(c.reshape(-1, 3).mean(0), 3))
def height_normal(h, strength):
    p = np.pad(h, 1, mode="wrap"); gx = (p[1:-1, 2:] - p[1:-1, :-2]) * strength; gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * strength; n = np.stack([-gx, gy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True); return n * .5 + .5
# ---------------------------------------------------------------- eight boards beside one another, each 256 points wide and 2 m long; they fit together lengthwise
def boards():
    def strips(folder, res, n):
        d, nn, a = (read(T / folder / f"{k}_{res}.jpg") for k in ("diff", "nor", "arm")); col = cv2.GaussianBlur(d.mean(-1).mean(0)[None], (0, 0), 3)[0]; w = len(col); cut = []
        for i in np.argsort(col):
            if all(min(abs(i - c), w - abs(i - c)) > w / n * .55 for c in cut): cut.append(int(i))
            if len(cut) == n: break
        cut = sorted(cut); return d, nn, a, [(cut[i], (cut[(i + 1) % n] - cut[i]) % w) for i in range(n)]
    A, B = strips("brown_planks_03", "4k", 9), strips("wood_planks_grey", "2k", 5); print("cuts", [(a, b) for a, b in A[3]], [(a, b) for a, b in B[3]]); H, W = 2048, 256; C, N, R = np.zeros((H, W * 8, 3), np.float32), np.zeros((H, W * 8, 3), np.float32), np.zeros((H, W * 8, 3), np.float32)
    pick = [(A, 1), (A, 3), (A, 6), (A, 0), (B, 2), (A, 4), (A, 7), (B, 0)]; aim = [.130, .122, .142, .110, .100, .136, .118, .106]
    for k, ((d, n, a, cut), i) in enumerate(pick):
        x, w = cut[i]; pad = round(w * .035); idx = np.arange(x + pad, x + w - pad) % d.shape[1]; get = lambda t: size(np.tile(t[:, idx], (2, 1, 1)) if d.shape[0] == 2048 else t[:, idx], W, H)
        c = lin(np.clip(get(d), 0, 1)); m = c.mean(); c = c * aim[k] / m; l = c.mean(-1, keepdims=True); c = l + (c - l) * (.95 if d.shape[0] == 4096 else .8); g = np.log(np.maximum(c.mean(-1), .004)); g = g - cv2.GaussianBlur(g, (0, 0), 14); c = c * np.exp(.62 * g)[..., None]; c = c * aim[k] / c.mean(); C[:, k * W:(k + 1) * W] = c; N[:, k * W:(k + 1) * W] = unit(np.clip(get(n), 0, 1)); R[:, k * W:(k + 1) * W] = np.clip(get(a), 0, 1)
    save("boards_diff", srgb(C), 88); save("boards_nor", N, 90); save("boards_arm", R, 82)
def piles():
    three("pile", "rough_wood", "2k", 1024, tone=(1.0, .98, .94), q=88); n = read(out / "pile_nor.webp"); n[..., 1] = .5 + (n[..., 1] - .5) * np.where(n[..., 1] > .5, .22, .22); save("pile_nor", unit(n), 88)      # two notches across the grain came round again every metre
def stone():
    three("setts", "rock_tile_floor", "2k", 1024, tone=(.86, .84, .80)); three("block", "medieval_blocks_03", "4k", 1024, tone=(1.15, 1.13, 1.08), sat=.7)
def brick(): three("brick", "medieval_red_brick", "2k", 1024, tone=(.86, .84, .80), sat=.80)
def metal():
    three("sheet", "corrugated_iron", "1k", 512, sat=.8); r = lin(size(read(T / "rusty_metal_02/diff_1k.jpg"), 512, 512)); s = size(read(T / "rust_coarse_01/diff_1k.jpg"), 512, 512); m = np.clip((r[..., 0] - r[..., 2]) / np.maximum(r.mean(-1), 1e-3) * .8, 0, 1); m = (m - m.min()) / (np.percentile(m, 99.5) - m.min()); save("rust", np.dstack([s, np.clip(m, 0, 1)]), 86)
# ---------------------------------------------------------------- the sky: the upper half of a photographed one, turned and stretched so that its sun stands where ours does
CLIP = 1.6; SKY = 101      # over 100: without loss; anything else showed its blocks in the even parts of the sky
def sky(W=6144):
    a = np.maximum(cv2.imread(str(here.parent / "third_party/polyhaven_sky/scythian_tombs_puresky_8k.hdr"), cv2.IMREAD_UNCHANGED)[:4300, :, ::-1], 0).astype(np.float32); h = 4096; w = a.shape[1]; l = cv2.GaussianBlur(np.minimum(a.mean(-1), 4000), (0, 0), 12); sy, sx = np.unravel_index(np.argmax(l), l.shape); el = 90 - (sy + .5) / h * 180
    d = np.array([-.565, .37, -.74]); d /= np.linalg.norm(d); EL = np.degrees(np.arcsin(d[1])); AZ = np.arctan2(d[0], -d[2]) / (2 * np.pi) + .5; print("its sun", round(el, 1), "ours", round(EL, 1), "azimuth", round(AZ, 3)); H = W // 4
    v = (np.arange(H) + .5) / H * 90; src = np.interp(v, [0, EL, 90], [1.2, el, 90]); k = cv2.GaussianBlur(src[None].astype(np.float32), (0, 0), H / 40)[0]; src = np.where((v > 4) & (v < 84), k, src); u = ((np.arange(W) + .5) / W - AZ) * w + sx; mx = np.tile(u[None] % w, (H, 1)).astype(np.float32); my = np.tile(((90 - src) / 180 * h)[:, None], (1, W)).astype(np.float32); a = np.concatenate([a, a[:, :8]], 1); a = cv2.GaussianBlur(a, (0, 0), .8 * w / W); o = cv2.remap(a, mx, my, cv2.INTER_LINEAR)
    # its colours are brought to the light that stands on him: grey-green, a little lighter towards the horizon
    lum = o @ np.array([.2126, .7152, .0722], np.float32); far = np.abs(((np.arange(W) + .5) / W - AZ + .5) % 1 - .5) > .2; want = np.interp(v, [0, 8, 25, 60, 90], [.465, .435, .37, .32, .30]); have = np.array([np.median(r[far]) for r in lum]); have = cv2.GaussianBlur(have[None].astype(np.float32), (0, 0), H / 14)[0]; o *= (want / have)[:, None, None]; lum = o @ np.array([.2126, .7152, .0722], np.float32)
    mean = np.array([o[i][far].mean(0) for i in range(H)]); mean /= (mean @ np.array([.2126, .7152, .0722]))[:, None]; mean = cv2.GaussianBlur(mean.astype(np.float32), (0, 0), sigmaX=.1, sigmaY=H / 14); aim = np.array([.905, 1.0, 1.085]) ; aim = aim / (aim @ np.array([.2126, .7152, .0722])); o = o * (1 + (aim / mean - 1) * .85)[:, None]; l = o @ np.array([.2126, .7152, .0722], np.float32); soft = np.where(l > .42, .42 + .42 * (1 - np.exp(-(l - .42) / 1.05)), l); o = o * (soft / np.maximum(l, 1e-4))[..., None]
    yy = np.radians(v)[:, None]; xx = (((np.arange(W) + .5) / W - .5) * 2 * np.pi)[None]; near = np.clip(np.cos(yy) * np.sin(xx) * d[0] - np.cos(yy) * np.cos(xx) * d[2] + np.sin(yy) * d[1], 0, 1).astype(np.float32); o = o * (1 + (np.array([1.08, .99, .90], np.float32) - 1) * (near ** 14)[..., None]); l = o @ np.array([.2126, .7152, .0722], np.float32); m = cv2.GaussianBlur(l, (0, 0), W / 60); o = o * (np.clip(l / m, .5, 2) ** .55)[..., None]; c = np.clip(o / CLIP, 0, 1) ** (1 / 2.2); print("light", np.round(o[far[None].repeat(H, 0)].mean(0), 3), "brightest", round(float(o.max()), 1)); c = c[::-1]; rng = np.random.default_rng(1); c = cv2.resize(c, (4096, 1024), interpolation=cv2.INTER_AREA); c = c + (rng.random(c.shape) - .5) / 255; save("heavens", c, SKY)
# ---------------------------------------------------------------- far things, cut out of their flat grey ground
def cut(name, kind, holes=500, lo=.022, hi=.075, run_=34):
    """kind: 'land' = everything under the outline is there; 'wall' = a wall runs through the whole width, what stands on it is cut by itself; 'boats' = hulls are closed. holes: gaps up to this many points inside a thing are closed."""
    from scipy import ndimage as nd
    a = read(refs / f"{name}.png"); h, w = a.shape[:2]; g = np.median(a[:40].reshape(-1, 3), 0); d = np.abs(a - g).max(-1); b = d < .02; big = cv2.GaussianBlur(np.where(b[..., None], a, 0), (0, 0), 60) / np.maximum(cv2.GaussianBlur(b.astype(np.float32), (0, 0), 60), 1e-3)[..., None]; big = np.where(np.abs(big - g).max(-1, keepdims=True) < .05, big, g); d = np.abs(a - big).max(-1); k = np.clip((d - lo) / (hi - lo), 0, 1); m = k > .5
    row = m.mean(1); foot = int(np.nonzero(row > .5)[0].max()) if kind != "boats" else None
    if kind == "land":
        k[foot:] = 0; run = np.zeros(w, int); top = np.full(w, foot)
        for y in range(foot): run = np.where(m[y], run + 1, 0); hit = (run >= run_) & (top == foot); top[hit] = y - run_ + 1
        yy = np.arange(h)[:, None]; k = np.where((yy >= top[None] + 1) & (yy < foot), 1, k)
    if kind == "wall": k[foot:] = 0; y0 = next(y for y in range(foot) if (row[y:y + 12] > .955).all()); x0 = int(np.nonzero(m[foot - 40:foot].any(0))[0].min()); inside = np.zeros((h, w), bool); edge = np.array([np.nonzero(m[y])[0].min() for y in range(y0, foot)]); [inside[y0 + i].__setitem__(slice(e, None), True) for i, e in enumerate(edge)]; k = np.where(inside, 1, k); print("   wall from row", y0, "to", foot)
    if kind == "boats":
        for f, y1 in ((0, 1), (1, 2)):
            part = slice(0, h * 58 // 100) if f == 0 else slice(h * 595 // 1000, h); r = m[part].any(1); base = part.start + int(np.nonzero(r)[0].max())
            for q in range(3):
                xs = slice(w * q // 3, w * (q + 1) // 3)
                for y in range(base - 34, base + 1):
                    e = np.nonzero(m[y, xs])[0]
                    if len(e): k[y, xs.start + e.min():xs.start + e.max() + 1] = 1
    m = k > .5; lab, n = nd.label(~m); size_ = nd.sum(np.ones_like(lab), lab, np.arange(n + 1)); small = (size_ < holes); small[0] = False; k = np.where(small[lab], 1, k); m = k > .5
    thick = nd.binary_dilation(nd.binary_opening(m, iterations=3), iterations=3); c = lin(a); G = lin(big); dark = np.array([.075, .066, .056], np.float32); line = np.clip(((G - c) / (G - dark)).max(-1), 0, 1); line = np.where((G - c).max(-1) > .012, np.clip(line * 1.25 - .02, 0, 1), 0)      # ropes and wires: dark and thin, seen against the sky
    c = np.where((k > .02)[..., None], (c - (1 - k[..., None]) * G) / np.maximum(k[..., None], .02), c); c = np.clip(c, 0, 1); full = (k > .85) & thick; idx = nd.distance_transform_edt(~full, return_distances=False, return_indices=True); near = c[idx[0], idx[1]]; c = np.where(full[..., None], c, near); wire = ~thick & ~full; bright = wire & ((lin(a) - G).max(-1) > .05); c = np.where(wire[..., None], dark, c); c = np.where(bright[..., None], lin(a), c); k = np.where(wire & ~bright, line, k)
    if foot: k[foot:] = 0
    return srgb(np.clip(c, 0, 1)), k, foot
def strip(name, w, kind, **more):
    c, k, foot = cut(name, kind, **more); H, W = k.shape; ys = np.nonzero(k.max(1) > .1)[0]; top = max(0, ys.min() - 6); s = np.dstack([c, k])[top:foot]; h = round(w * s.shape[0] / s.shape[1]); s = size(s, w, h); save(name, s, 90); print(f"   shows {W} x {foot - top}; high / wide = {(foot - top) / W:.4f}")
def far():
    strip("far_mole", 1536, "wall", holes=900); strip("far_quay", 2048, "wall", holes=1500); strip("far_hills", 2048, "land"); strip("far_hills2", 2048, "land")
    c, k, _ = cut("far_boats", "boats", holes=70); save("far_boats", np.dstack([c, k]), 90)
def quay():
    a = lin(read(refs / "quaywall.png")); h, w = a.shape[:2]; o = 150; t = np.clip((np.arange(o) + .5) / o, 0, 1); t = (t * t * (3 - 2 * t))[None, :, None]; b = a[:, o:].copy(); b[:, -o:] = a[:, -o:] * (1 - t) + a[:, :o] * t; b = np.clip(size(b, 2048, 688), 0, 1); m = cv2.GaussianBlur(b, (0, 0), 160, borderType=cv2.BORDER_WRAP if False else cv2.BORDER_REFLECT)
    l = np.log(np.maximum(b @ np.array([.2126, .7152, .0722], np.float32), .004)); l = (l - cv2.GaussianBlur(l, (0, 0), 40)); hgt = cv2.GaussianBlur(l, (0, 0), .9) * .55 + cv2.GaussianBlur(l, (0, 0), 3.5) * 2.2; save("quay_diff", srgb(b), 88); save("quay_nor", height_normal(hgt, 1.15), 86); y = np.linspace(0, 1, 688)[:, None]; wet = np.clip((y - .60) / .16, 0, 1); shine = np.dstack([np.clip(1 + cv2.GaussianBlur(l, (0, 0), 2) * .55, .25, 1), np.clip(.92 - .52 * wet * np.ones((688, 2048)), 0, 1), np.zeros((688, 2048))]); save("quay_arm", shine.astype(np.float32), 80); print("   mean", np.round(b.reshape(-1, 3).mean(0), 3))
def granite(S=1024):
    """Rough granite without joints for steps, copings and sills: pieces from the middle of the blocks of the quay wall, laid over one another until everything is covered; 1.5 m wide."""
    a = lin(read(refs / "quaywall.png")); a = cv2.resize(a, None, fx=1.9, fy=1.9, interpolation=cv2.INTER_CUBIC); k = 1.9 * 2172 / 2000; rng = np.random.default_rng(4); blocks = [(135, 615, 14, 118), (650, 900, 14, 118), (1055, 1325, 16, 118), (1360, 1590, 20, 118), (10, 265, 145, 245), (440, 570, 145, 245), (845, 1235, 145, 240), (1270, 1490, 145, 245), (1710, 1940, 145, 245)]; C = np.zeros((S, S, 3), np.float32); best = np.zeros((S, S), np.float32) - 1; W = np.zeros((S, S), np.float32)
    top = np.concatenate([a[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)].reshape(-1, 3) for x0, x1, y0, y1 in blocks]); mean = np.median(top, 0)
    for _ in range(520):
        x0, x1, y0, y1 = blocks[rng.integers(len(blocks))]; x0, x1, y0, y1 = (int(v * k) for v in (x0, x1, y0, y1)); h, w = int(rng.integers(110, min(190, y1 - y0 - 8))), int(rng.integers(150, min(300, x1 - x0 - 8))); y, x = int(rng.integers(y0 + 4, y1 - h - 3)), int(rng.integers(x0 + 4, x1 - w - 3)); q = a[y:y + h, x:x + w]; q = q[::-1] if rng.random() < .5 else q; q = q[:, ::-1] if rng.random() < .5 else q
        q = q * (mean / np.maximum(q.reshape(-1, 3).mean(0), 1e-3)) ** .7; yy, xx = np.mgrid[0:h, 0:w]; d = np.minimum(np.minimum(yy, h - 1 - yy) / (h / 2), np.minimum(xx, w - 1 - xx) / (w / 2)); m = np.clip(d / .28, 0, 1); m = (m * m * (3 - 2 * m)).astype(np.float32) ; Y, X = np.ix_((np.arange(h) + int(rng.integers(S))) % S, (np.arange(w) + int(rng.integers(S))) % S); C[Y, X] = C[Y, X] * (1 - m[..., None]) + q * m[..., None]; W[Y, X] = np.maximum(W[Y, X], m)
    print("   covered", float((W > .9).mean())); l = np.log(np.maximum(C @ np.array([.2126, .7152, .0722], np.float32), .004)); wide = lambda v, s: cv2.GaussianBlur(np.tile(v, (3, 3)), (0, 0), s)[S:2 * S, S:2 * S]; hgt = wide(l, 1.0) * .8 + (wide(l, 4) - wide(l, 30)) * 3.0; save("granite_diff", srgb(np.clip(C, 0, 1)), 88); save("granite_nor", height_normal(hgt, 1.0), 86); save("granite_arm", np.dstack([np.clip(1 + (wide(l, 2) - wide(l, 20)) * .6, .4, 1), np.clip(.86 - (l - wide(l, 20)) * .12, .5, 1), np.zeros((S, S))]).astype(np.float32), 80); print("   mean", np.round(C.reshape(-1, 3).mean(0), 3))
def openings():
    a = lin(read(refs / "openings.png")); h, w = a.shape[:2]; l = a @ np.array([.2126, .7152, .0722], np.float32); sat = a.max(-1) / np.maximum(a.min(-1), 1e-3); g = np.zeros((h, w), np.float32)
    for x0, x1, y0, y1 in ((38, 246, 36, 220), (268, 474, 36, 220), (40, 246, 242, 446), (268, 474, 242, 446), (554, 762, 36, 220), (780, 986, 36, 220), (556, 760, 242, 444), (782, 986, 242, 444), (1060, 1266, 30, 224), (1290, 1500, 30, 224), (1060, 1266, 246, 446)): g[y0:y1, x0:x1] = 1
    g = cv2.GaussianBlur(g, (0, 0), 1.2); L = np.log(np.maximum(l, .004)); L = L - cv2.GaussianBlur(L, (0, 0), 30); hgt = (cv2.GaussianBlur(L, (0, 0), .9) * .5 + cv2.GaussianBlur(L, (0, 0), 2.6) * 1.0) * (1 - g); c = a * (1 - .35 * g[..., None]); save("openings_diff", srgb(np.clip(c, 0, 1)), 88); save("openings_nor", height_normal(hgt, 1.0), 86); steel = np.zeros((h, w), np.float32); steel[512:, :512] = 1; r = np.where(g > .5, .08, np.where(steel > 0, .55, .85)); save("openings_arm", np.dstack([np.clip(1 + cv2.GaussianBlur(L, (0, 0), 2) * .4 * (1 - g), .3, 1), cv2.GaussianBlur(r.astype(np.float32), (0, 0), .8), np.zeros((h, w))]).astype(np.float32), 86)
def inside():      # the wall with its things, then the floor before it (the page folds the picture at .7597 of its height)
    a = read(refs / "store_inside.png")[40:1122, 385:1402]; h, w = a.shape[:2]; save("inside", size(a, 1024, round(1024 * h / w)), 86)
def ends():
    a = lin(read(refs / "endgrain.png")); a = size(np.clip(a, 0, 1), 768, 768); y, x = np.mgrid[0:768, 0:768]; r = np.hypot(x - 383.5, y - 383.5) / 384; l = np.log(np.maximum(a.mean(-1), .004)); l -= cv2.GaussianBlur(l, (0, 0), 30); f = np.clip((.93 - r) / .03, 0, 1)[..., None]; rim = a[(r > .82) & (r < .90)].mean(0); a = a * f + rim * (1 - f) * .8; l = l * f[..., 0]; save("ends_diff", srgb(np.clip(a * [1.0, .97, .92], 0, 1)), 88); save("ends_nor", height_normal(cv2.GaussianBlur(l, (0, 0), .8) * .8 + cv2.GaussianBlur(l, (0, 0), 3) * 1.6, 1.0), 88); print("   mean", np.round(a.reshape(-1, 3).mean(0), 3))
def ripples(S=512):
    """Many small waves in all directions that fit the edges of the picture; red and green hold the slope. Only the small mirror in his eyes still uses it."""
    g = np.random.default_rng(3); y, x = np.mgrid[0:S, 0:S] / S * 2 * np.pi; hx, hy = np.zeros((S, S)), np.zeros((S, S))
    for _ in range(150):
        kx, ky = g.integers(-15, 16, 2)
        if kx == ky == 0: continue
        k = np.hypot(kx, ky); a = k ** -1.15 * np.exp(-.5 * (np.arctan2(ky, kx) - .9) ** 2 / 1.6); p = g.uniform(0, 2 * np.pi); c = np.cos(kx * x + ky * y + p); s = 1 - np.abs(np.sin(kx * x + ky * y + p)) * .35; hx += a * kx * c * s; hy += a * ky * c * s
    m = np.percentile(np.abs(np.r_[hx.ravel(), hy.ravel()]), 99.7); save("ripples", np.stack([hx / m * .5 + .5, hy / m * .5 + .5, np.full((S, S), .5)], -1), 95)
if __name__ == "__main__":
    todo = sys.argv[1:] or ["boards", "piles", "stone", "brick", "metal", "sky", "far", "quay", "granite", "openings", "inside", "ends", "ripples"]
    for n in todo: globals()[n]()

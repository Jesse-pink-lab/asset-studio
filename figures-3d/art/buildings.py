"""Turns CC0 scans into the surfaces of the buildings, and one scanned wall into single stones.

usage: python art/buildings.py [rubble] [thatch] [daub] [oak]
Reads third_party/buildings/polyhaven (see SOURCE.txt there). Writes assets/textures/NAME.png (normal in RG, height in B, tone in A),
NAME_c.png (colour relative to the surface's average, stored as sqrt(value / 3)) and models/lib/scan.ts (outlines of the stones).
"""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

root = Path(__file__).resolve().parent.parent
scans = root / "third_party/buildings/polyhaven"
out = root / "assets/textures"
rng = np.random.default_rng(7)
LUM = np.array([0.3, 0.59, 0.11], np.float32)


def blur(a, s):
    p = int(s * 3) + 1
    w = np.pad(a, ((p, p), (p, p)) + ((0, 0),) * (a.ndim - 2), mode="wrap")
    return cv2.GaussianBlur(w, (0, 0), s)[p:-p, p:-p]


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def scan(name, size=2048):
    """Colour (linear), normal (-1..1, Y up) and height (0..1) of a scan."""
    d = scans / name
    load = lambda k: cv2.imread(str(next(d.glob(f"{k}_2k.*"))), cv2.IMREAD_UNCHANGED).astype(np.float32)
    c, n, h = load("diff")[..., 2::-1] / 255, load("nor")[..., 2::-1] / 255 * 2 - 1, load("disp")
    h = h if h.ndim == 2 else h[..., 0]
    lo, hi = np.percentile(h, 0.5), np.percentile(h, 99.5)
    h = np.clip((h - lo) / (hi - lo), 0, 1)
    fit = lambda a: a if a.shape[0] == size else cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)
    return fit(linear(c)), fit(n), fit(h)


def even(lin, sigma, amount):
    """Takes out part of the broad light and dark, so a tile repeats quietly."""
    mean = lin.reshape(-1, 3).mean(0)
    return lin * (mean / np.maximum(blur(lin, sigma), 1e-3)) ** amount


def save(name, lin, nor, height, keep=0.8, contrast=1.0, tone=None):
    rel = lin / lin.reshape(-1, 3).mean(0)
    lum = rel @ LUM
    rel = lum[..., None] ** contrast * (1 - keep) + rel ** contrast * keep
    rel /= rel.reshape(-1, 3).mean(0)
    if tone is None:
        lo, hi = np.percentile(lum, 1.5), np.percentile(lum, 98.5)
        tone = np.clip((lum - lo) / (hi - lo), 0, 1)
    nor = nor / np.maximum(np.linalg.norm(nor, axis=-1, keepdims=True), 1e-4)
    # A zero alpha would let some loaders drop the colour under it.
    pack = np.stack([nor[..., 0] * 0.5 + 0.5, nor[..., 1] * 0.5 + 0.5, height, np.clip(tone, 1 / 255, 1)], -1)
    Image.fromarray((np.clip(pack, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(out / f"{name}.png")
    Image.fromarray((np.sqrt(np.clip(rel / 3, 0, 1)) * 255 + 0.5).astype(np.uint8)).save(out / f"{name}_c.png")
    print(name, pack.shape, "tone", round(float(np.mean(tone)), 2), "height", round(float(np.mean(height)), 2), flush=True)


# ---- Rubble wall ----------------------------------------------------------------------------------------------------
WALL = 2.5  # metres across the scan


def stones(lin, h):
    """Outlines of single stones, in metres, with y up. Each: (cx, cy, w, h, points relative to the middle, inner rectangle)."""
    S, P = 1024, 190
    wrap = lambda a: np.pad(a, ((P, P), (P, P)) + ((0, 0),) * (a.ndim - 2), mode="wrap")
    c8 = (np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    c = wrap(cv2.resize(c8, (S, S), interpolation=cv2.INTER_AREA))
    hh = wrap(cv2.resize(h, (S, S), interpolation=cv2.INTER_AREA))
    lab = cv2.cvtColor(c, cv2.COLOR_RGB2LAB).astype(np.float32)
    g = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    def local(a, s=30):
        m = g(a, s)
        return (a - m) / np.sqrt(g((a - m) ** 2, s) + 1e-3)
    # Mortar is paler, yellower and lower than stone.
    mortar = 0.7 * local(g(lab[..., 0], 1.5)) + 0.7 * local(g(lab[..., 2], 1.5)) - 0.9 * local(g(hh, 1.2))
    m = ndi.binary_fill_holes(ndi.binary_opening(mortar < 0.35, iterations=2))
    d = g(ndi.distance_transform_edt(m).astype(np.float32), 2.5)
    mark, _ = ndi.label(h_maxima(d, 2.4))
    lab_ = watershed(-d, mark, mask=m)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    found = []
    px = WALL / S
    for i, sl in enumerate(ndi.find_objects(lab_)):
        if sl is None:
            continue
        r = np.pad((lab_[sl] == i + 1).astype(np.uint8), 12)
        r = cv2.morphologyEx(cv2.morphologyEx(r, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
        r = ndi.binary_fill_holes(r).astype(np.uint8)
        cs, _ = cv2.findContours(r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        q = max(cs, key=cv2.contourArea)
        area = cv2.contourArea(q)
        if area * px * px < 0.0075 or area / max(1, cv2.contourArea(cv2.convexHull(q))) < 0.88:
            continue
        x0, y0, w, hgt = cv2.boundingRect(q)
        ox, oy = sl[1].start - 12, sl[0].start - 12
        cx, cy = x0 + w / 2 + ox - P, y0 + hgt / 2 + oy - P
        if not (0 <= cx < S and 0 <= cy < S):
            continue
        # Twelve points evenly by angle keep the outline true to the stone and cheap to draw.
        p = q[:, 0, :].astype(np.float32) + [ox - P - cx, oy - P - cy]
        n = 14 if area * px * px > 0.03 else 11
        run = np.cumsum(np.r_[0, np.linalg.norm(np.diff(np.r_[p, p[:1]], axis=0), axis=1)])
        at = np.linspace(0, run[-1], n, endpoint=False)
        pts = np.stack([np.interp(at, run, np.r_[p[:, a], p[:1, a]]) for a in (0, 1)], 1)
        # Largest upright rectangle inside, for the faces of cut stones.
        e = cv2.erode(r, np.ones((5, 5), np.uint8))
        best = (0, 0, 0, 0, 0)
        for f in np.linspace(0.3, 0.95, 14):
            for t in np.linspace(0.3, 0.95, 14):
                a_, b_ = int(w * f), int(hgt * t)
                if a_ < 8 or b_ < 8 or a_ * b_ <= best[0]:
                    continue
                s = cv2.boxFilter(e.astype(np.float32), -1, (a_, b_), normalize=True, borderType=cv2.BORDER_CONSTANT)
                yy, xx = np.unravel_index(np.argmax(s), s.shape)
                if s[yy, xx] > 0.995:
                    best = (a_ * b_, xx + ox - P, yy + oy - P, a_, b_)
        found.append((cx * px, (S - cy) * px, w * px, hgt * px, (pts * [px, -px])[::-1], [best[1] * px, (S - best[2]) * px, best[3] * px, best[4] * px]))
    return found


def rubble():
    lin, n, h = scan("castle_wall_slates")
    found = stones(lin, h)
    big = blur(h, 60)
    flat = np.clip(0.55 + (h - big) * 1.1, 0, 1)
    lin = even(lin, 260, 0.75)
    # A few near-white stones would show up again in every tile; hold them back towards their neighbours.
    for wide in (26, 12):
        b = blur(lin @ LUM, wide) / float((lin @ LUM).mean())
        lin = lin * (np.where(b > 1.22, 1.22 + (b - 1.22) * 0.18, b) / b)[..., None]
    save("rubble", lin, n, flat, keep=0.95, contrast=0.92)
    f = lambda v: f"{v:.3f}".rstrip("0").rstrip(".").replace("-0.", "-.").replace("0.", ".", 1) if abs(v) < 1 else f"{v:.3f}".rstrip("0").rstrip(".")
    row = lambda s: "    [[" + ",".join(f(v) for v in s[:4]) + "],[" + ",".join(f(v) for v in s[4].ravel()) + "],[" + ",".join(f(v) for v in s[5]) + "]],"
    text = ["// Written by art/buildings.py from the wall scan behind assets/textures/rubble.png. Do not edit by hand.",
            "// Each stone: [middle x, y, width, height], outline round the middle, largest rectangle inside [middle x, y, width, height]. Metres in a wall tile WALL across, y up.",
            f"export const WALL = {WALL};", "export const SCAN: number[][][] = [", *[row(s) for s in found], "];", ""]
    (root / "models/lib/scan.ts").write_text("\n".join(text), encoding="utf8")
    a = np.array([s[2] * s[3] for s in found])
    print("stones", len(found), "wider than 25 cm:", sum(s[2] > 0.25 for s in found), "median cm2", round(float(np.median(a)) * 1e4))
    c8 = cv2.resize((np.clip(lin, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_AREA)
    k = 1024 / WALL
    for s in found:
        q = ((s[4] + [s[0], s[1]]) * [k, -k] + [0, 1024]).astype(np.int32)
        cv2.polylines(c8, [q], True, (60, 255, 60), 1, cv2.LINE_AA)
        x, y, w, t = s[5]
        cv2.rectangle(c8, (int((x - w / 2) * k), int(1024 - (y + t / 2) * k)), (int((x + w / 2) * k), int(1024 - (y - t / 2) * k)), (255, 200, 40), 1)
    Image.fromarray(c8).save(root / ".agents/houses/stones.png")


# ---- Joining pieces of a scan -----------------------------------------------------------------------------------------
def seam(a, b):
    """Mask (rows, columns) that is 1 where `b` should take over from `a`, cut along the line where the two agree best. Columns wrap."""
    cost = ((a - b) ** 2).sum(-1) + 1e-5
    rows, cols = cost.shape
    best = None
    for start in range(rows // 5, rows - rows // 5, max(1, rows // 14)):
        d = np.full((rows, cols), 1e9, np.float32)
        frm = np.zeros((rows, cols), np.int16)
        d[start, 0] = cost[start, 0]
        for x in range(1, cols):
            prev = np.pad(d[:, x - 1], 1, constant_values=1e9)
            c = np.stack([prev[:-2], prev[1:-1], prev[2:]])
            k = c.argmin(0)
            d[:, x] = c[k, np.arange(rows)] + cost[:, x]
            frm[:, x] = k - 1
        for end in (start - 1, start, start + 1):
            if best is None or d[end, -1] < best[0]:
                path = [end]
                for x in range(cols - 1, 0, -1):
                    path.append(path[-1] + frm[path[-1], x])
                best = (d[end, -1], path[::-1])
    y = np.arange(rows)[:, None]
    return np.clip((y - np.array(best[1])[None, :]) / 5 + 0.5, 0, 1).astype(np.float32)


def join(pieces, overlap, loop):
    """Stacks pieces (rows, columns, channels) top to bottom with hidden joints; `loop` also joins the last to the first."""
    key = lambda q: np.concatenate([q[..., :3] * 2, q[..., 6:7]], -1)
    acc = pieces[0]
    for q in pieces[1:]:
        m = seam(key(acc[-overlap:]), key(q[:overlap]))[..., None]
        acc = np.vstack([acc[:-overlap], acc[-overlap:] * (1 - m) + q[:overlap] * m, q[overlap:]])
    if loop:
        m = seam(key(acc[-overlap:]), key(acc[:overlap]))[..., None]
        head = acc[-overlap:] * (1 - m) + acc[:overlap] * m
        acc = np.vstack([head, acc[overlap:-overlap]])
    return acc


def stack(name, sigma=120, amount=0.6):
    """One array per scan: relative colour, normal, height."""
    lin, n, h = scan(name)
    lin = even(lin, sigma, amount)
    return np.concatenate([lin / lin.reshape(-1, 3).mean(0), n, h[..., None]], -1).astype(np.float32)


def size(a, rows, cols):
    how = cv2.INTER_AREA if rows * cols < a.shape[0] * a.shape[1] else cv2.INTER_CUBIC
    a = np.ascontiguousarray(a, dtype=np.float32)
    return np.concatenate([cv2.resize(a[..., k:k + 4], (cols, rows), interpolation=how).reshape(rows, cols, -1) for k in range(0, a.shape[-1], 4)], -1)


def flip(a, x, y):
    if x:
        a = a[:, ::-1] * np.array([1, 1, 1, -1, 1, 1, 1], np.float32)
    if y:
        a = a[::-1] * np.array([1, 1, 1, 1, -1, 1, 1], np.float32)
    return a


def quarter(a):
    """Turns a quarter, so grain that ran across runs up."""
    r = np.rot90(a).copy()
    r[..., 3], r[..., 4] = -a[..., 4][:, ::-1].T * 1.0, a[..., 3][:, ::-1].T
    return r


# ---- Thatch -----------------------------------------------------------------------------------------------------------
def thatch():
    """2.5 m across and 1.6 m down the slope. The scan's planted ridge and the smooth straw below it are left out."""
    a = stack("reed_roof_04", 170, 0.8)
    a = join([a[int(2048 * 0.27):]], 190, True)
    print("thatch rows", a.shape[0], "metres", a.shape[0] / 2048 * 2.5)
    a = size(a, 2048, 2048)
    h = np.clip(0.55 + (a[..., 6] - blur(a[..., 6], 40)) * 1.6, 0, 1)
    save("thatch", a[..., :3], a[..., 3:6], h, keep=0.85)


# ---- Clay daub and limewash ---------------------------------------------------------------------------------------------
def fractal(size_, cells, octaves, seed):
    r = np.random.default_rng(seed)
    total, amp = np.zeros((size_, size_), np.float32), 1.0
    for o in range(octaves):
        g = r.normal(size=(cells, cells)).astype(np.float32)
        total += amp * cv2.resize(np.pad(g, 2, mode="wrap"), None, fx=size_ / cells, fy=size_ / cells, interpolation=cv2.INTER_CUBIC)[2 * size_ // cells:, 2 * size_ // cells:][:size_, :size_]
        cells, amp = cells * 2, amp * 0.5
    return (total - total.mean()) / total.std()


def slope(h, depth):
    """Normal of a height field; depth in pixels."""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * depth
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5 * depth
    n = np.stack([-gx, gy, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def daub():
    """daub: cracked clay (2 m). lime: the wash over it, with the order in which it flakes off in B."""
    a = stack("yellow_plaster_02", 160, 0.7)
    # Clay shows between the scan's upright posts; two bays side by side make a tile without them.
    bay = lambda x0, x1: np.take(a, np.arange(int(x0 * 2048), int(x1 * 2048)) % 2048, axis=1)
    turn = lambda q: np.swapaxes(q, 0, 1)
    b = turn(join([turn(bay(0.42, 0.82)), turn(bay(0.92, 1.32))], 90, True))
    print("clay bay", b.shape)
    clay = size(b, 2048, 2048)
    soft = stack("clay_plaster", 200, 0.9)
    n = clay[..., 3:6] + soft[..., 3:6] * [0.8, 0.8, 0]
    save("daub", clay[..., :3], n, np.clip(0.55 + (clay[..., 6] - blur(clay[..., 6], 40)) * 1.8, 0, 1), keep=0.8)
    # Real flakes come from a scan of a peeling wall: brown where the wash has gone.
    lin, _, _ = scan("worn_plaster_wall", 1024)
    warm = lin[..., 0] / (lin[..., 2] + 0.01)
    warm = (warm - np.median(warm)) / (np.percentile(warm, 97) - np.median(warm))
    m = blur(warm.astype(np.float32), 3) > 0.42
    m[:, int(1024 * 0.63):int(1024 * 0.76)] = False
    m = ndi.binary_opening(ndi.binary_closing(m, iterations=3), iterations=4)
    big = np.tile(m, (3, 3))
    sd = (ndi.distance_transform_edt(~big) - ndi.distance_transform_edt(big))[1024:2048, 1024:2048].astype(np.float32)
    print("flakes cover", round(float(m.mean()), 3))
    sd = cv2.resize(sd, (2048, 2048), interpolation=cv2.INTER_CUBIC)
    # 0 falls first. The scan's own flakes appear at 0.5; noise frays the edge and adds small ones.
    order = 0.5 + sd / 150 + 0.05 * fractal(2048, 32, 5, 3) + 0.07 * fractal(2048, 10, 3, 4)
    crack = np.clip((blur(clay[..., 6], 9) - clay[..., 6]) * 5, 0, 1)
    order = np.clip(order - 0.25 * blur(crack, 2), 0, 1)
    grain = stack("white_plaster_rough_01", 120, 1.0) if (scans / "white_plaster_rough_01").exists() and list((scans / "white_plaster_rough_01").glob("nor_2k*")) else soft
    n = soft[..., 3:6] * [1.0, 1.0, 1] + clay[..., 3:6] * [0.32, 0.32, 0] + (grain[..., 3:6] * [0.5, 0.5, 0])
    tone = np.clip(0.62 + 0.1 * fractal(2048, 5, 5, 9) - 0.5 * crack, 0, 1)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    pack = np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5, order, np.clip(tone, 1 / 255, 1)], -1)
    Image.fromarray((np.clip(pack, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(out / "lime.png")
    print("lime order", np.percentile(order, [1, 10, 50, 90]).round(2))


# ---- Timber ------------------------------------------------------------------------------------------------------------
COL = 128  # one strip; sixteen across, 3 m long and 18.75 cm wide each


def boards(a, count, trim=0.03):
    """Finds the joints between upright boards and returns the boards."""
    dark = a[..., :3].mean(-1).mean(0) + a[..., 6].mean(0) * 1.5
    dark = dark - cv2.GaussianBlur(np.tile(dark, 3)[None], (0, 0), 60)[0][2048:4096]
    order, cuts = np.argsort(dark), []
    for x in order:
        if all(min(abs(x - c), 2048 - abs(x - c)) > 2048 / count * 0.6 for c in cuts):
            cuts.append(int(x))
        if len(cuts) == count:
            break
    cuts.sort()
    res = []
    for i, x0 in enumerate(cuts):
        x1 = cuts[(i + 1) % len(cuts)] + (2048 if i == len(cuts) - 1 else 0)
        t = int((x1 - x0) * trim) + 8
        res.append(np.take(a, np.arange(x0 + t, x1 - t) % 2048, axis=1))
    return res


def ends():
    """Sixteen sawn or axed ends, each a square cell: rings round an off-centre pith, and drying checks."""
    r, cells = np.random.default_rng(5), []
    y, x = np.mgrid[0:COL, 0:COL].astype(np.float32) / COL - 0.5
    for i in range(16):
        cx, cy = r.uniform(-0.22, 0.22, 2)
        a, d = np.arctan2(y - cy, x - cx), np.hypot(x - cx, y - cy)
        wob = sum(r.uniform(0.004, 0.014) * np.sin(k * a + r.uniform(0, 6.28)) for k in range(2, 7))
        q = d + wob * (0.4 + d)
        rings = 0.5 + 0.5 * np.sin(q * 6.2832 * r.uniform(15, 24) + 3 * np.sin(q * 9))
        crack = np.zeros_like(q)
        for _ in range(r.integers(3, 7)):
            c = r.uniform(-3.14, 3.14)
            # Checks run straight out from the pith and gape toward the bark.
            da = np.abs(np.angle(np.exp(1j * (a - c - 0.03 * np.sin(d * 9 + c)))))
            crack = np.maximum(crack, np.clip(1.4 - da * d / (0.003 + 0.022 * d * r.uniform(0.3, 1)), 0, 1) * (d > r.uniform(0, 0.12)))
        noise = r.normal(size=q.shape).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), 1.0) * 1.6
        tone = 1.0 + 0.3 * (rings - 0.5) - 0.74 * crack + 0.16 * noise + 0.22 * np.sin(q * 11 + i) - 0.25 * np.clip(d - 0.42, 0, 1) * 3
        h = 0.6 + 0.12 * (rings - 0.5) - 0.5 * crack + 0.04 * noise
        n = slope(h.astype(np.float32), 7)
        cells.append(np.concatenate([np.stack([tone * 1.03, tone, tone * 0.94], -1), n, h[..., None]], -1))
    return np.vstack(cells).astype(np.float32)


def oak():
    r = np.random.default_rng(11)
    strips = []
    # Hewn beams, 1 m of scan at twice its size, three lengths to a strip.
    beam = size(stack("rough_wood", 260, 0.9), 700, 700)
    for i in range(5):
        parts = []
        for k in range(3):
            x = int(r.integers(0, 700))
            q = np.take(beam, np.arange(x, x + COL) % 700, axis=1)
            q = np.roll(q, int(r.integers(0, 700)), axis=0)
            parts.append(flip(size(q, 760, COL), r.random() < 0.5, r.random() < 0.5))
        strips.append(size(join(parts, 60, True), 2048, COL))
    wide = [flip(size(np.roll(np.take(beam, np.arange(x, x + 84) % 700, axis=1), y, axis=0), 1080, COL), f, not f) for x, y, f in ((40, 300, True), (420, 80, False))]
    strips.append(size(join(wide, 70, True), 2048, COL))
    old = boards(stack("old_planks_02", 160, 0.8), 7, 0.1)
    strips += [size(old[1], 2048, COL), flip(size(old[4], 2048, COL), True, False)]
    wea = boards(stack("weathered_planks", 160, 0.8), 9, 0.05)
    strips += [size(wea[2], 2048, COL), size(wea[6], 2048, COL)]
    strips.append(size(boards(stack("wood_planks_grey", 160, 0.9), 5, 0.04)[2], 2048, COL))
    strips.append(size(boards(quarter(stack("dark_wooden_planks", 160, 0.8)), 9, 0.06)[3], 2048, COL))
    logs = boards(quarter(stack("beam_wall_01", 200, 0.7)), 6, 0.05)
    for i in (1, 4):
        q = size(logs[i], 1100, COL)
        strips.append(size(join([q, flip(q, False, True)], 80, True), 2048, COL))
    # Cleft oak: the lengths of an old door that carry no nails.
    med = boards(stack("medieval_wood", 160, 0.9), 5, 0.03)
    parts = []
    for i, (b, y0, y1) in enumerate([(0, 0.18, 0.405), (1, 0.53, 0.70), (2, 0.18, 0.405), (3, 0.53, 0.70), (4, 0.18, 0.405), (1, 0.18, 0.405), (0, 0.53, 0.70)]):
        q = med[b][int(y0 * 2048):int(y1 * 2048)]
        q = q[:, :q.shape[1] // 2] if i % 2 else q[:, q.shape[1] // 2:]
        parts.append(flip(size(q, int((y1 - y0) * 1900), COL), i % 3 == 0, False))
    strips.append(size(join(parts, 40, True), 2048, COL))
    strips.append(ends())
    fair = []
    for i, q in enumerate(strips):
        c = q[..., :3] / q[..., :3].reshape(-1, 3).mean(0)
        if i == 14:  # the old door's grooves are nearly black; roofs need them softer
            c, q = 1 + (c - 1) * 0.5, q * np.array([1, 1, 1, 0.6, 1, 1, 1], np.float32)
        h = q[..., 6] if i == 15 else np.clip(0.6 + (q[..., 6] - cv2.GaussianBlur(q[..., 6], (0, 0), 24)) * 1.7, 0, 1)
        fair.append(np.concatenate([c, q[..., 3:6], h[..., None]], -1))
    a = np.hstack(fair)
    save("oak", a[..., :3], a[..., 3:6], a[..., 6], keep=0.7)


if __name__ == "__main__":
    for job in sys.argv[1:] or ["rubble", "thatch", "daub", "oak"]:
        globals()[job]()

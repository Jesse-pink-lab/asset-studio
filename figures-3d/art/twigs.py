"""Makes assets/textures/sprays.png and sprays_n.png: sprays of real leaves for trees, bushes, ivy and weeds.

Leaves, needles, ferns and weeds are CC0 scans (third_party/vegetation/SOURCE.txt). Three steps, run from the project folder:
  third_party/venv/Scripts/python.exe art/twigs.py leaves     cuts every scanned leaf out, upright, into one sheet
  blender -b --factory-startup -P art/twigs.py                 grows the sprays in 3D and photographs them from the front
  third_party/venv/Scripts/python.exe art/twigs.py pack        writes the two textures and src/world/sprays.json
and on its own:
  third_party/venv/Scripts/python.exe art/twigs.py bark        bark_rough, bark_smooth, bark_scaly and bark_birch, packed like art/surfaces.py does it
  third_party/venv/Scripts/python.exe art/twigs.py ground      earth, mud, gravel, litter and sward (short turf) for the ground, packed the same way without a colour file
  third_party/venv/Scripts/python.exe art/twigs.py falling     twigs.png, older photographs that the falling leaves still use
sprays.png    colour relative to each spray's average leaf, stored as sqrt(value / 3); alpha is the outline
sprays_n.png  way each leaf faces in RG (across and along the spray), shade between leaves in B, leaf 1 .. wood 0 in A
"""
import json, math, sys
from pathlib import Path
import numpy as np
try: import bpy
except ImportError: bpy = None
root = Path(__file__).resolve().parent.parent
src, tmp = root / "third_party/vegetation", root / ".agents/veg/twigs"
LEAF, COLS, ROWS = 256, 16, 8                     # leaf sheet
CELL, WIDE, HIGH = 512, 8, 6                      # spray atlas: 4096 x 3072
# Pictures that mix leaves with blossom or straw keep their true colours against this grey, instead of against their own average.
TRUE, GREY = {"daisy", "poppy", "cornflower", "buttercup", "wheat", "reed", "ear", "clump", "herb", "thistle", "knapweed", "parsley", "rosette", "tuft", "sorrel", "straw", "litter"}, .3
# Where each picture sits, in cells from the top left: x, y, width, height. Its foot, which joins the tree, is at the bottom.
CELLS = {
    "oak": [[0, 0, 1, 1], [1, 0, 1, 1], [2, 0, 1, 1]], "beech": [[3, 0, 1, 1], [4, 0, 1, 1], [5, 0, 1, 1]], "lime": [[6, 0, 1, 1], [7, 0, 1, 1]], "ash": [[0, 1, 1, 1], [1, 1, 1, 1]], "birch": [[2, 1, 1, 1], [3, 1, 1, 1]],
    "alder": [[4, 1, 1, 1], [5, 1, 1, 1]], "apple": [[6, 1, 1, 1], [7, 1, 1, 1]], "haw": [[0, 2, 1, 1], [1, 2, 1, 1]], "ivy": [[2, 2, 1, 1], [3, 2, 1, 1]], "pine": [[4, 2, 1, 1], [5, 2, 1, 1]], "bare": [[6, 2, 1, 1], [7, 2, 1, 1]],
    "willow": [[0, 3, .5, 2], [.5, 3, .5, 2], [1, 3, .5, 2], [1.5, 3, .5, 2]], "spruce": [[2, 3, 1, 1], [3, 3, 1, 1], [2, 4, 1, 1], [3, 4, 1, 1]],
    "daisy": [[4, 3, .5, 1], [4.5, 3, .5, 1]], "poppy": [[5, 3, .5, 1], [5.5, 3, .5, 1]], "cornflower": [[6, 3, .5, 1]], "buttercup": [[6.5, 3, .5, 1]], "wheat": [[7, 3, .5, 1], [7.5, 3, .5, 1]],
    "reed": [[4, 4, .5, 1], [4.5, 4, .5, 1]], "ear": [[5, 4, .25, .5], [5.25, 4, .25, .5], [5.5, 4, .25, .5], [5.75, 4, .25, .5]], "clump": [[5, 4.5, .5, .5], [5.5, 4.5, .5, .5]], "herb": [[6, 4, .5, 1], [6.5, 4, .5, 1]], "thistle": [[7, 4, .5, 1]], "knapweed": [[7.5, 4, .5, 1]],
    "nettle": [[0, 5, .5, 1], [.5, 5, .5, 1]], "parsley": [[1, 5, .5, 1], [1.5, 5, .5, 1]], "tuft": [[2, 5, .5, 1], [2.5, 5, .5, 1]], "sorrel": [[3, 5, .25, 1]], "fern": [[3.25, 5, .25, 1], [3.5, 5, .25, 1], [3.75, 5, .25, 1]],
    "dock": [[4, 5, .25, .5], [4.25, 5, .25, .5], [4.5, 5, .25, .5], [4.75, 5, .25, .5]], "blade": [[4, 5.5, .25, .5], [4.25, 5.5, .25, .5]], "leaf": [[4.5, 5.5, .25, .25], [4.75, 5.5, .25, .25], [4.5, 5.75, .25, .25], [4.75, 5.75, .25, .25]],
    "rosette": [[5, 5, .5, .5], [5.5, 5, .5, .5], [5, 5.5, .5, .5], [5.5, 5.5, .5, .5]], "litter": [[6, 5, 1, 1]], "straw": [[7, 5, 1, 1]],
}

# ---- 1. Leaves ------------------------------------------------------------------------------------------------------
# Sets whose leaves lie one way: folder, side the stalk is on, which of the leaves found (reading order).
SETS = {
    "oak": ("acg/LeafSet016", "bottom", [0, 1, 3, 4, 5]), "beech": ("acg/LeafSet024", "bottom", [0, 1, 2, 3, 4, 5, 6]), "birch": ("acg/LeafSet014", "bottom", [0, 1, 2, 3, 4, 5]),
    "alder": ("acg/LeafSet009", "bottom", [0, 1, 2, 3, 5]), "ash": ("acg/LeafSet022", "bottom", [1, 2, 4, 5]), "ivy": ("acg/LeafSet017", "bottom", [0, 1, 2, 3, 4, 5]),
    "dry": ("acg/LeafSet030", "right", [0, 1, 4, 5, 8, 9, 12, 13]), "elm": ("acg/LeafSet005", "bottom", [1, 2]),
}
# Leaves lying every way: stalk x, y, tip x, y, width, in pixels of the 1024 px scan.
HAND = {
    "lime": ("ph/shrub_03", [[168, 260, 143, 52, 225], [435, 347, 393, 130, 205], [183, 618, 170, 327, 292], [543, 560, 537, 397, 140], [632, 910, 603, 627, 285], [153, 907, 127, 698, 202]]),
    "apple": ("ph/tree_small_02", [[423, 490, 252, 465, 96], [430, 580, 273, 602, 94], [443, 832, 273, 818, 88], [457, 943, 293, 960, 92], [205, 360, 63, 385, 90], [193, 207, 35, 273, 88]]),
    "willow": ("ph/shrub_02", [[272, 843, 238, 307, 146], [583, 860, 577, 335, 108], [797, 835, 712, 427, 84], [945, 832, 860, 393, 86], [797, 415, 783, 52, 82]]),
    "nettle": ("ph/nettle_plant", [[180, 153, 30, 158, 200], [537, 222, 358, 308, 190], [228, 380, 50, 392, 180], [558, 392, 630, 583, 160], [497, 853, 495, 647, 222], [825, 867, 980, 883, 160]]),
    "dock": ("ph/weed_plant_02", [[702, 142, 247, 117, 290], [890, 508, 918, 172, 240], [643, 367, 273, 400, 136], [677, 637, 152, 725, 285], [930, 900, 357, 975, 232], [127, 125, 138, 583, 252]]),
    "dandelion": ("ph/dandelion_01", [[138, 933, 93, 233, 156], [310, 200, 360, 797, 205], [518, 758, 977, 842, 190], [977, 950, 322, 908, 196]]),
    "bloom": ("ph/dandelion_01", [[698, 245, 698, 39, 206], [922, 225, 922, 41, 184]]),
    "fir": ("ph/fir_sapling_medium", [[311, 316, 292, 50, 245], [832, 375, 847, 45, 292], [491, 795, 512, 412, 342], [815, 850, 857, 462, 330], [582, 232, 578, 92, 70]]),
    "pine": ("ph/pine_tree_01", [[141, 446, 132, 40, 200], [672, 482, 953, 392, 175]]),
    "fern": ("ph/fern_02", [[162, 965, 190, 115, 170], [384, 785, 388, 25, 170], [619, 505, 619, 28, 146], [802, 890, 794, 115, 146]]),
}


def leaves():
    import cv2
    def scan(folder):
        d = src / folder; pick = lambda *p: next(q for w in p for q in sorted(d.glob(w)) if "dry" not in q.name and "bark" not in q.name)
        c, a = cv2.imread(str(pick("*Color.jpg", "*diff.jpg", "Diffuse.jpg"))), cv2.imread(str(pick("*Opacity.jpg", "*lpha.png")), 0)
        if "ph" in folder: a = np.where(c.max(2) > 26, a, 0).astype(np.uint8)          # the scans keep black wedges round some leaves
        return c.astype(np.float32) / 255, a.astype(np.float32) / 255
    def bleed(c, a):
        num, den = c * (a > 0.9)[..., None], (a > 0.9).astype(np.float32); lv = [(num, den)]
        while min(lv[-1][1].shape) > 2: x, y = lv[-1]; lv.append((cv2.resize(x, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.resize(y, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)))
        cur = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
        for x, y in reversed(lv[:-1]): up = cv2.resize(cur, (x.shape[1], x.shape[0])); k = np.clip(y * 1.4, 0, 1)[..., None]; cur = x / np.maximum(y, 1e-6)[..., None] * k + up * (1 - k)
        return cur
    todo = []
    for name, (folder, side, want) in SETS.items():
        c, a = scan(folder); b = cv2.morphologyEx((a > .43).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); n, _, s, _ = cv2.connectedComponentsWithStats(b)
        r = sorted((s[i, :4].tolist() for i in range(1, n) if s[i, 4] > 900), key=lambda q: (round(q[1] / 150), q[0]))
        for k in want:
            x, y, w, h = r[k]; box = {"bottom": [x + w / 2, y + h, x + w / 2, y, w * 1.04], "right": [x + w, y + h / 2, x, y + h / 2, h * 1.04]}[side]; todo.append((name, c, a, box))
    for name, (folder, boxes) in HAND.items(): c, a = scan(folder); todo += [(name, c, a, b) for b in boxes]
    sheet, info = np.zeros((ROWS * LEAF, COLS * LEAF, 4), np.float32), {}
    for i, (name, c, a, (bx, by, tx, ty, w)) in enumerate(todo):
        up = np.array([tx - bx, ty - by], np.float32); L = float(np.hypot(*up)); up /= L; right = np.array([-up[1], up[0]], np.float32); lo, hi, S = np.array([bx, by]) - up * L * .015, np.array([bx, by]) + up * L * 1.015, 2 * LEAF
        M = cv2.getAffineTransform(np.float32([lo - right * w / 2, lo + right * w / 2, hi - right * w / 2]), np.float32([[0, S], [S, S], [0, 0]])); C = cv2.warpAffine(c, M, (S, S), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); A = cv2.warpAffine(a, M, (S, S), flags=cv2.INTER_LINEAR)
        n, lab, st, _ = cv2.connectedComponentsWithStats((A > .4).astype(np.uint8))
        if n > 2: keep = 1 + int(np.argmax(st[1:, 4])); A *= cv2.dilate((lab == keep).astype(np.uint8), np.ones((5, 5), np.uint8))          # only this leaf, not its neighbours
        if name in ("apple", "willow"): yy, xx = np.mgrid[0:S, 0:S] / (S - 1.) * 2 - 1; A *= np.abs(xx) < np.sqrt(np.clip(1 - yy ** 2, 0, 1)) * (.86 if name == "apple" else 1) + .05
        C = bleed(np.clip(C, 0, 1), A); C = cv2.resize(C, (LEAF, LEAF), interpolation=cv2.INTER_AREA); A = cv2.resize(A, (LEAF, LEAF), interpolation=cv2.INTER_AREA); e = 2; A[:e] = A[-e:] = 0; A[:, :e] = A[:, -e:] = 0
        r_, k_ = divmod(i, COLS); sheet[r_ * LEAF:(r_ + 1) * LEAF, k_ * LEAF:(k_ + 1) * LEAF] = np.dstack([C, A]); info.setdefault(name, []).append([i, round(w / (L * 1.03), 4)])
    sheet[-LEAF:, -LEAF:] = 1          # solid corner for stems and berries
    tmp.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(tmp / "leaves.png"), (np.clip(sheet, 0, 1) * 255 + .5).astype(np.uint8)); (tmp / "leaves.json").write_text(json.dumps(info)); v = sheet[..., :3] * sheet[..., 3:] + .35 * (1 - sheet[..., 3:])
    cv2.imwrite(str(tmp / "leaves_view.jpg"), (cv2.resize(v, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)); print(len(todo), "leaves", {k: len(v) for k, v in info.items()})


# ---- 2. Sprays ------------------------------------------------------------------------------------------------------
class Sheet:
    """Collects leaves and twigs as plain triangles; one unit is one cell."""
    def __init__(self, seed): self.r = np.random.default_rng(seed); self.p, self.uv, self.tint, self.wood, self.f, self.n, self.stems = [], [], [], [], [], 0, []; self.info = json.loads((tmp / "leaves.json").read_text())
    def u(self, a, b): return float(self.r.uniform(a, b))
    def s(self, a): return float(self.r.uniform(-a, a))
    def leaf(self, kind, at, way, face, length, k=None, fold=.25, droop=.5, tint=None, wide=1.):
        """A leaf from its stalk at `at`, along `way`, its upper side towards `face`."""
        opts = self.info[kind]; usual = {"lime": (1, 2, 3, 4, 2, 1, 3)}.get(kind, range(len(opts))); i, asp = opts[usual[int(self.r.integers(len(usual)))] if k is None else k % len(opts)]; way = np.array(way, float); way /= np.linalg.norm(way) + 1e-9; side = np.cross(way, face); side /= np.linalg.norm(side) + 1e-9; up = np.cross(side, way); w = length * asp * wide; nv, nu = 5, 3
        p, d = np.array(at, float), way.copy(); rows = []
        for j in range(nv):
            for q in (-.5, 0, .5): rows.append(p + side * q * w + up * abs(q) * w * fold * 2 * math.sin(math.pi * min(1, .15 + j / (nv - 1) * .85)))
            a = -droop / (nv - 1) * (.5 + j / nv); d2 = d * math.cos(a) + up * math.sin(a); up = up * math.cos(a) - d * math.sin(a); d = d2; p = p + d * length / (nv - 1)
        r_, c_ = divmod(i, COLS); u0, v0 = c_ / COLS, 1 - (r_ + 1) / ROWS
        if tint is None: v = float(np.clip(self.r.normal(1, .11), .7, 1.35)); h = float(self.r.normal(0, .05)); tint = np.array([v * (1 + h), v, v * (1 - h)]) * ((1.5, 1.12, .6) if self.r.random() < .025 else (1, 1, 1))
        for j in range(nv):
            for q in range(nu): self.uv.append((u0 + (q / (nu - 1) * .985 + .0075) / COLS, v0 + (j / (nv - 1) * .985 + .0075) / ROWS)); self.tint.append(tint); self.wood.append(0.)
        self.p += rows
        for j in range(nv - 1):
            for q in range(nu - 1): a = self.n + j * nu + q; self.f.append((a, a + 1, a + nu + 1, a + nu))
        self.n += nv * nu
    def twig(self, pts, r0, r1, col=(.13, .095, .065), leafy=0.):
        """A round stem through the points."""
        pts = np.array(pts, float); self.stems.append(pts); m, sides = len(pts), 6; d = np.gradient(pts, axis=0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9; a = np.cross(d, (0, 0, 1.)); a /= np.linalg.norm(a, axis=1)[:, None] + 1e-9; b = np.cross(a, d)
        for j in range(m):
            r = r0 + (r1 - r0) * j / (m - 1); v = 1 + self.s(.12)
            for q in range(sides): t = q / sides * 2 * math.pi; self.p.append(pts[j] + (a[j] * math.cos(t) + b[j] * math.sin(t)) * r); self.uv.append((.99, .01)); self.tint.append(np.array(col) * v); self.wood.append(1. - leafy)
        for j in range(m - 1):
            for q in range(sides): x, y = self.n + j * sides + q, self.n + j * sides + (q + 1) % sides; self.f.append((x, y, y + sides, x + sides))
        self.n += m * sides
    def ball(self, at, r, col, squash=1., leafy=0.):
        n, m = 7, 4; base = self.n
        for j in range(m + 1):
            for q in range(n): a, b = q / n * 2 * math.pi, j / m * math.pi; self.p.append(np.array(at) + r * np.array([math.sin(b) * math.cos(a), math.cos(b) * squash, math.sin(b) * math.sin(a)])); self.uv.append((.99, .01)); self.tint.append(np.array(col) * (1 + self.s(.1))); self.wood.append(1. - leafy)
        for j in range(m):
            for q in range(n): self.f.append((base + j * n + q, base + j * n + (q + 1) % n, base + (j + 1) * n + (q + 1) % n, base + (j + 1) * n + q))
        self.n += (m + 1) * n
    def petal(self, at, way, face, length, wide, col, droop=.3, fold=.2, blunt=.5, leafy=1.):
        """A plain coloured petal or blade; `blunt` 0 is pointed at both ends, 1 broad at the tip."""
        way = np.array(way, float); way /= np.linalg.norm(way) + 1e-9; side = np.cross(way, face); side /= np.linalg.norm(side) + 1e-9; up = np.cross(side, way); nv = 6; p, d = np.array(at, float), way.copy(); v = 1 + self.s(.1)
        for j in range(nv):
            t = j / (nv - 1); w = wide * (max(.03, math.sin(math.pi * min(1, .1 + .86 * t))) ** .7 * (1 - blunt) + blunt * min(1, .22 + 1.5 * t) * (1 if t < .85 else .72))
            for q in (-.5, 0, .5): self.p.append(p + side * q * w + up * abs(q) * w * fold * 2); self.uv.append((.99, .01)); self.tint.append(np.array(col) * v * (.82 + .3 * t)); self.wood.append(1. - leafy)
            a = -droop / (nv - 1) * (.4 + 1.2 * t); d2 = d * math.cos(a) + up * math.sin(a); up = up * math.cos(a) - d * math.sin(a); d = d2; p = p + d * length / (nv - 1)
        for j in range(nv - 1):
            for q in range(2): a = self.n + j * 3 + q; self.f.append((a, a + 1, a + 4, a + 3))
        self.n += nv * 3
    def path(self, at, ang, length, z=0., bend=0., wander=.12, n=7):
        """A stem that starts at `at` heading `ang` radians from straight up, clockwise."""
        p, out = np.array(at, float), []; w = self.s(wander)
        for j in range(n): out.append(p.copy()); a = ang + bend * j / n + w * math.sin(j * 1.3); p = p + np.array([math.sin(a), math.cos(a), z + .06 * self.s(1)]) * length / (n - 1); w += self.s(wander * .5)
        return np.array(out)
def on(path, t): q = t * (len(path) - 1); i = min(int(q), len(path) - 2); d = path[i + 1] - path[i]; return path[i] + d * (q - i), math.atan2(d[0], d[1])
def aim(a, z=0.): return np.array([math.sin(a), math.cos(a), z])

def ranked(S, path, kind, size, gap, ang, t0=.15, tip=True, face=.35, droop=.5, start=0):
    """Leaves in two rows along a shoot, the largest in its middle."""
    L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()); n = max(1, int(L * (1 - t0) / gap)); k = start
    for i in range(n):
        t = t0 + (1 - t0) * (i + .5 * S.u(.6, 1.4)) / n; p, a = on(path, min(t, .99)); sgn = 1 if k % 2 else -1; k += 1
        S.leaf(kind, p + (0, 0, S.u(0, .012)), aim(a + sgn * (ang + S.s(.28)), S.s(.3)), (S.s(face), S.s(face), 1), size * S.u(.72, 1.12) * (.8 + .2 * math.sin(math.pi * t)), droop=droop * S.u(.4, 1.3))
    if tip: p, a = on(path, .999); S.leaf(kind, p, aim(a + S.s(.2), S.s(.2)), (S.s(face), S.s(face), 1), size * S.u(.85, 1.1), droop=droop)
def rosette(S, path, kind, size, n, spread=1.9, droop=.45):
    """A bunch of leaves at a shoot's tip, as oaks carry them."""
    p, a = on(path, .999)
    for i in range(n): o = (i / max(1, n - 1) - .5) * 2 * spread + S.s(.22); S.leaf(kind, p + aim(a) * -.012 * abs(o) + (0, 0, S.u(0, .02)), aim(a + o, S.u(-.1, .45)), (S.s(.4), S.s(.4), 1), size * S.u(.75, 1.12) * (1 - .13 * abs(o) / spread), droop=droop * S.u(.4, 1.4))
def frame(S, reach=.42, n=13, tall=.76, a0=1.12, a1=.5, order=3, sub=4, sublen=.42, thick=.007, low=.07, z=.14, col=(.13, .095, .065)):
    """The bare shape of a spray: a main shoot, side shoots in turn, and their own side shoots. Returns the shoots by order."""
    main = S.path((.5, .005, 0), S.s(.08), tall, bend=S.s(.3)); S.twig(main, thick, thick * .35, col); out = [[main], [], []]
    for i in range(n):
        if S.r.random() < .1 and i > 1: continue          # a gap where a shoot died
        t = low + (.97 - low) * (i + .5 + S.s(.3)) / n; p, a = on(main, t); sgn = 1 if i % 2 else -1; L = reach * (.42 + .62 * math.sin(math.pi * min(1, .22 + .7 * t))) * S.u(.4, 1.22) * (1 - .32 * max(0, t - .6) / .4)
        q = S.path(p, a + sgn * (a0 + (a1 - a0) * t + S.s(.2)), L, z=S.s(z), bend=-sgn * S.u(0, .45)); S.twig(q, thick * .6, thick * .22, col); out[1].append(q)
        if order > 2:
            for j in range(max(1, round(sub * L / reach + S.s(.4)))): t2 = .1 + .8 * (j + S.u(.2, .8)) / sub; p2, a2 = on(q, min(t2, .95)); s2 = 1 if j % 2 else -1; q2 = S.path(p2, a2 + s2 * S.u(.6, 1.05), L * sublen * S.u(.55, 1.15) * (1.1 - .5 * t2), z=S.s(z * 1.2)); S.twig(q2, thick * .34, thick * .18, col); out[2].append(q2)
    return out

def oak(S, v):
    f = frame(S, reach=.43, n=9, sub=3, sublen=.5, a0=1.15, a1=.45, z=.2)
    for q in f[2] + f[0]: rosette(S, q, "oak", .088, int(S.r.integers(5, 8)), spread=1.75)
    for q in f[1]: rosette(S, q, "oak", .092, 7); ranked(S, q, "oak", .078, .085, .9, t0=.3, tip=False)
def beech(S, v):
    f = frame(S, n=10, sub=4, a0=1.05, a1=.5, reach=.43, z=.1, thick=.006)
    for q in f[1]: ranked(S, q, "beech", .078, .036, .8, t0=.2, face=.25, droop=.35)
    for q in f[2]: ranked(S, q, "beech", .072, .036, .8, t0=.1, face=.25, droop=.35)
    ranked(S, f[0][0], "beech", .078, .036, .85, t0=.08, face=.25, droop=.35)
def lime(S, v):
    f = frame(S, n=9, sub=4, a0=1.1, a1=.5, reach=.41, z=.14)
    for q in f[1] + f[2]: ranked(S, q, "lime", .08, .042, .9, t0=.14, face=.45, droop=.7)
    ranked(S, f[0][0], "lime", .084, .046, .9, t0=.08, face=.45, droop=.7)
def feather(S, at, a, length, z=0.):
    """One compound leaf of an ash."""
    q = S.path(at, a, length, z=z, bend=S.s(.5), wander=.05); S.twig(q, .0022, .001, (.16, .2, .06), leafy=1); m = 5; v = float(np.clip(S.r.normal(1, .12), .72, 1.3))
    for i in range(m):
        p, b = on(q, .3 + .62 * i / m)
        for sgn in (-1, 1): S.leaf("ash", p, aim(b + sgn * S.u(.75, 1.05), S.s(.25)), (S.s(.35), S.s(.35), 1), length * .30 * S.u(.85, 1.1), droop=.4, wide=.72, tint=np.array([v, v, v]) * S.u(.92, 1.08))
    p, b = on(q, .999); S.leaf("ash", p, aim(b), (S.s(.3), S.s(.3), 1), length * .32, droop=.4, wide=.72, tint=np.array([v, v, v]))
def ash(S, v):
    main = S.path((.5, .005, 0), S.s(.06), .68, bend=S.s(.3)); S.twig(main, .009, .004); tips = [main]
    for i, t in enumerate((.24, .34, .52, .62, .8, .88)): p, a = on(main, t); q = S.path(p, a + (1 if i % 2 else -1) * S.u(.75, 1.05), S.u(.14, .3) * (1.1 - .4 * t), z=S.s(.15)); S.twig(q, .0055, .003); tips.append(q)
    for q in tips:
        p, a = on(q, .999); n = 6
        for i in range(n): o = (i / (n - 1) - .5) * 2.7 + S.s(.25); feather(S, p, a + o, S.u(.16, .25) * (1.1 - .3 * abs(o)), z=S.u(-.1, .4))
        for t in (.45, .72):
            p, a = on(q, t)
            for sgn in (-1, 1): feather(S, p, a + sgn * S.u(.9, 1.25), S.u(.15, .2), z=S.s(.3))
def birch(S, v):
    f = frame(S, n=17, sub=4, a0=.75, a1=.35, reach=.4, tall=.84, thick=.0045, sublen=.55, z=.14, col=(.1, .055, .04))
    for q in f[1]: ranked(S, q, "birch", .056, .029, .8, t0=.12, face=.6, droop=.4)
    for q in f[2] + f[0]: ranked(S, q, "birch", .052, .03, .8, t0=.08, face=.6, droop=.4)
def alder(S, v):
    f = frame(S, n=10, a0=1.05, a1=.55, reach=.41, z=.18, col=(.11, .09, .07))
    for q in f[1] + f[2]: ranked(S, q, "alder", .078, .043, .88, t0=.1, droop=.4)
    ranked(S, f[0][0], "alder", .08, .045, .88, t0=.08)
    for q in f[2][::3]:
        p, a = on(q, .6)
        for k in range(3): S.ball(p + (S.s(.02), S.s(.02), .03), .0085, (.06, .04, .028), 1.4)
def apple(S, v):
    f = frame(S, n=12, sub=5, sublen=.34, a0=1.15, a1=.7, thick=.009, reach=.4)
    for q in f[2]: rosette(S, q, "apple", .088, int(S.r.integers(4, 7)), spread=1.7)
    for q in f[1] + f[0]: rosette(S, q, "apple", .086, 5, spread=1.4); ranked(S, q, "apple", .078, .055, .9, t0=.1, tip=False)
def haw(S, v):
    f = frame(S, n=15, sub=5, sublen=.4, a0=1.2, a1=.75, thick=.007, z=.2, reach=.39)
    for q in f[2]: rosette(S, q, "oak", .062, int(S.r.integers(4, 7)), spread=1.8); ranked(S, q, "oak", .055, .036, .9, t0=.1, tip=False)
    for q in f[1] + f[0]: rosette(S, q, "oak", .06, 5); ranked(S, q, "oak", .056, .034, .95, t0=.06, tip=False)
    if v == 1:
        for q in f[2][::2]:
            p, a = on(q, .8)
            for k in range(int(S.r.integers(3, 7))): S.ball(p + (S.s(.022), S.s(.022), S.u(.03, .05)), .0082, (.42, .03, .018))
def ivy(S, v):
    for k in range(4): S.twig(S.path((.26 + .16 * k, .02, -.02), S.s(.08), .72 + S.u(0, .14), wander=.1, n=12), .006, .003, (.1, .08, .055))
    done = []
    for k in range(900):
        x, y = S.u(.05, .95), S.u(.06, .97); edge = .47 - .10 * math.sin(y * 9 + v * 2) - .08 * math.sin(y * 21 + v) - .22 * max(0, y - .62) / .38
        if abs(x - .5) > edge or any((x - a) ** 2 + (y - b) ** 2 < .049 ** 2 for a, b in done): continue
        done.append((x, y)); old = S.r.random() < .75; S.leaf("ivy", (x, y, S.u(0, .05)), (S.s(.8), -1, S.u(.05, .5)), (S.s(.45), S.u(-.1, .6), 1), S.u(.075, .115), droop=.25, fold=.12, tint=None if old else np.array([1.25, 1.2, .8]))
def pine(S, v):
    f = frame(S, n=9, sub=3, tall=.7, reach=.33, a0=1.0, a1=.5, thick=.011, z=.22, low=.14, col=(.15, .1, .065))
    for q in f[1] + f[2] + f[0]:
        p, a = on(q, .999)
        for i in range(7): o = (i / 6 - .5) * 2.9 + S.s(.15); S.leaf("pine", p - aim(a) * .03, aim(a + o, S.u(-.3, .8)), (S.s(.5), S.s(.5), 1), S.u(.13, .185), fold=0, droop=.2)
def bare(S, v):
    f = frame(S, n=12, sub=5, sublen=.5, thick=.0085, a0=.95, a1=.55, col=(.12, .1, .08))
    for q in f[2] + f[1]:
        for j in range(3): p, a = on(q, .35 + .2 * j); w = S.path(p, a + (1 if j % 2 else -1) * S.u(.5, .9), S.u(.05, .11), z=S.s(.2), n=5); S.twig(w, .0022, .0012, (.12, .1, .08))
def willow(S, v):
    for k in range(3): t0 = (.01, .2, .5)[k]; q = S.path((.25 + (.0, -.06, .07)[k], t0, .0), S.s(.05), (1.86 - .12 * v, 1.4, 1.0)[k] - .1 * v * k, wander=.05, n=26); S.twig(q, .003, .0012, (.2, .19, .07), leafy=.6)
    for q in S.stems: L = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()); m = int(L / .0165); [S.leaf("willow", on(q, min(.995, (i + S.u(0, 1)) / m))[0], aim(on(q, min(.995, i / m))[1] + (1 if i % 2 else -1) * S.u(.12, .62), S.s(.6)), (S.s(.8), S.s(.4), 1), S.u(.085, .135) * (.8 + .3 * math.sin(math.pi * i / m)), droop=S.u(-.1, .5), wide=.72) for i in range(m)]
def spruce(S, v):
    main = S.path((.5, .005, 0), S.s(.03), .84, bend=S.s(.12), wander=.04, n=9); S.twig(main, .010, .003, (.13, .085, .055)); n = 18
    for i in range(n):
        t = .06 + .9 * i / n
        for sgn in (-1, 1):
            p, a = on(main, t + S.s(.015)); L = (.47 * math.pow(1 - t, .62) * min(1, .55 + t * 2.4) + .035) * S.u(.72, 1.08); q = S.path(p, a + sgn * (1.08 - .28 * t + S.s(.1)), L, z=S.s(.16), bend=-sgn * .35, wander=.05); S.twig(q, .0045, .0018, (.14, .095, .055)); m = max(1, int(L / .05))
            for j in range(m):
                u = (j + .6) / m; b, a2 = on(q, min(u, .98)); s2 = 1 if j % 2 else -1; S.leaf("fir", b, aim(a2 + s2 * S.u(.35, .7), S.s(.35)), (S.s(.5), S.s(.5), 1), S.u(.1, .15) * (1.15 - .35 * u), k=int(S.r.integers(0, 5)), fold=0, droop=.15)
            b, a2 = on(q, .97); S.leaf("fir", b, aim(a2), (S.s(.3), S.s(.3), 1), S.u(.11, .15), k=int(S.r.integers(0, 4)), fold=0, droop=.1)
    for j in range(16): b, a = on(main, .1 + .88 * j / 16); S.leaf("fir", b + (0, 0, .02), aim(a + S.s(.5), .15), (S.s(.4), S.s(.4), 1), S.u(.12, .17), k=int(S.r.integers(0, 5)), fold=0, droop=.1)
    b, a = on(main, .99); S.leaf("fir", b, aim(a), (0, 0, 1), .1, k=0, fold=0, droop=0)
def nettle(S, v):
    """Nettles of uneven height that lean apart; toothed leaves in crossed pairs, drooping flower tassels near the top."""
    for k, (x, H, lean) in enumerate((((.24, .97, -.03), (.31, .74, .26), (.17, .6, -.3)), ((.21, .9, -.12), (.3, .97, .1), (.26, .55, .34)))[v]):
        q = keep(S.path((x, .0, S.s(.1)), lean * .5, H, bend=lean, wander=.05, n=12), room=.13); S.twig(q, .005, .0022, (.12, .15, .05), leafy=.5); n = int(6 + 8 * H); turn = S.u(0, 3)
        for i in range(n):
            t = .08 + .9 * i / n; p, a = on(q, t); L = .118 * (.5 + .62 * math.sin(math.pi * min(1, .2 + t * .8))) * (1 - .6 * max(0, t - .72) / .28); th = turn + (i % 2) * math.pi / 2 + S.s(.3)
            for sgn in (-1, 1):
                if S.r.random() < .12: continue
                d = np.array([math.cos(th) * sgn, -.3 - .3 * (1 - t) + S.s(.18) + .75 * max(0, t - .8) / .2, math.sin(th) * sgn]); S.leaf("nettle", p, d, (d[0] * .5, 1, d[2] * .5 + .35), L * S.u(.75, 1.12), droop=.8, fold=.2, tint=np.array([1, 1, 1]) * (.7 + .55 * t) * S.u(.86, 1.14))
            if .5 < t < .93:
                for sgn in (-1, 1): e = p + np.array([[math.cos(th + .8) * sgn * .05 * j / 3, -.055 * (j / 3) ** 1.6, math.sin(th + .8) * sgn * .05 * j / 3] for j in range(4)]); S.twig(e, .0032, .002, (.17, .19, .08), leafy=.4)
def parsley(S, v):
    """Cow parsley: thin forked stems with white umbels above feathery leaves."""
    green = (.11, .15, .045)
    for k in range(2):
        q = S.path((.25 + (-.05, .06)[k], 0, S.s(.1)), S.s(.08), (.8, .62)[k] - .08 * v, wander=.06, n=9); S.twig(q, .0042, .0025, green, leafy=.6); heads = [q]
        for i, t in enumerate((.5, .64, .8)): p, a = on(q, t); w = S.path(p, a + (1 if i % 2 else -1) * S.u(.35, .6), S.u(.2, .32) * (1.2 - .4 * t), z=S.s(.35), bend=S.s(.3)); w = keep(w, room=.17); S.twig(w, .0028, .0018, green, leafy=.6); heads.append(w)
        for w in heads:
            c, a = on(w, .999); R = S.u(.05, .075)
            for j in range(13):
                th, rr = j * 2.4, R * math.sqrt((j + .5) / 13); e = c + np.array([math.cos(th) * rr, .042 - rr * rr * 3 + S.s(.004), math.sin(th) * rr * .8]); S.twig([c, (c + e) / 2 + (0, .004, 0), e], .0011, .0009, green, leafy=.6)
                for m in range(6): S.ball(e + (S.s(.009), S.u(0, .005), S.s(.009)), .0042, (.72, .72, .64), .5, leafy=.7)
        for i in range(5): p, a = on(q, .06 + .09 * i); S.leaf("fern", p, (S.s(1), S.u(.1, .7), S.s(1)), (0, 1, .6), S.u(.18, .26), droop=.9, wide=1.6, fold=.1)
def tuft(S, v):
    """Tall meadow grass gone to seed: loose, pale panicles over a thin green foot."""
    for k in range(120): a = max(-1., min(1., S.r.normal(0, .42))); g = np.array((.115, .15, .046) if S.r.random() < (.75 if v else .5) else (.33, .28, .14)); S.petal((.25 + S.r.normal(0, .03), 0, S.s(.08)), (math.sin(a * .42), 1, S.s(.3)), (S.s(.7), S.s(.3), 1), S.u(.18, .6) * (1 - .2 * abs(a)), .0052 * S.u(.6, 1.3), g * S.u(.65, 1.35), droop=abs(a) * 1.3 + S.u(.1, .8), fold=.3, blunt=.04)
    for q in bed(S, 8 if v else 11, .6, .93, spread=.035, lean=.13, thick=.0018, col=(.4, .34, .19)):
        c = np.array((.5, .42, .27) if S.r.random() < .7 else (.4, .29, .24)) * S.u(.8, 1.15)
        for j in range(30):
            t = .74 + .26 * j / 30; p, a = on(q, t); d = aim(a + (1 if j % 2 else -1) * S.u(.25, .8), S.s(.7)); r = S.u(.4, 1) * .042 * (1.15 - .95 * j / 30); S.twig([p, p + d * r * .5 + (0, .004, 0), p + d * r], .0008, .0006, c, leafy=.6)
            for e in (.55, .8, 1.): S.petal(p + d * r * e, d + (0, .5, 0), (0, 0, 1), .0095, .0036, c * S.u(.85, 1.2), blunt=.1, droop=.2)
def sorrel(S, v):
    q = S.path((.125, 0, 0), S.s(.04), .96, wander=.03, n=12); S.twig(q, .0055, .002, (.24, .1, .05), leafy=.3)
    for i in range(16):
        t = .38 + .58 * i / 16; p, a = on(q, t); w = S.path(p, a + (1 if i % 2 else -1) * S.u(.2, .45), .17 * (1.25 - t), z=S.s(.3), n=5); S.twig(w, .002, .001, (.25, .1, .05))
        for j in range(16): b, _ = on(w, j / 16); S.ball(b + (S.s(.008), S.s(.004), S.s(.012)), S.u(.004, .0062), np.array((.3, .11, .05)) * S.u(.7, 1.3), .8, leafy=.3)
    for i in range(5): p, a = on(q, .05 + .06 * i); S.leaf("dock", p, (S.s(.7), S.u(.4, 1), S.s(.5)), (S.s(.6), .4, 1), S.u(.16, .25), droop=1.0)
def fern(S, v): S.leaf("fern", (.125, .005, 0), (0, 1, 0), (0, 0, 1), .97, k=(0, 2, 3)[v], fold=.05, droop=0, tint=(1, 1, 1), wide=1.05)
def dock(S, v): S.leaf("dock", (.125, .005, 0), (0, 1, 0), (0, 0, 1), .478, k=(0, 3, 4, 5)[v], fold=.1, droop=0, tint=(1, 1, 1), wide=.72)
def blade(S, v): S.leaf("dandelion", (.125, .005, 0), (0, 1, 0), (0, 0, 1), .478, k=(0, 3)[v], fold=.1, droop=0, tint=(1, 1, 1), wide=1.1)
def leaf(S, v): k, i = (("dry", 0), ("dry", 3), ("beech", 1), ("lime", 0))[v]; S.leaf(k, (.125, .008, 0), (0, 1, 0), (0, 0, 1), .235, k=i, fold=.15, droop=0, tint=(1, 1, 1))
def flat(S, c, kind, n, size, rows=2, tilt=.35, wide=1.):
    """Leaves lying round a crown on the ground, seen from above."""
    for k in range(n): a = k * 2.4 + S.s(.2); S.leaf(kind, (c[0], c[1], .02 * k / n), (math.sin(a), math.cos(a), tilt * (.3 + k / n)), (S.s(.2), S.s(.2), 1), size * S.u(.75, 1.05) * (1 - .4 * k / n), droop=.8, wide=wide)
def ros(S, v):
    c = (.25, .25)
    if v == 0:
        flat(S, c, "dandelion", 13, .23)
        for k in range(2): S.leaf("bloom", (c[0] + S.s(.06), c[1] - .04 + S.s(.06), .1), (S.s(.3), 1, 0), (0, 0, 1), .085, k=k, fold=0, droop=0, tint=(2.6, 2.4, 1.2))
    elif v == 1: flat(S, c, "dock", 9, .215, wide=.9)
    elif v == 2:
        for k in range(90):
            a, r = S.u(0, 6.28), .22 * math.sqrt(S.u(0, 1)); p = (c[0] + math.cos(a) * r, c[1] + math.sin(a) * r, S.u(0, .05)); b = S.u(0, 6.28)
            for j in range(3): S.leaf("lime", p, aim(b + j * 2.09, .1), (S.s(.2), S.s(.2), 1), S.u(.028, .038), fold=.1, droop=.2, tint=np.array([.8, 1.05, .8]) * S.u(.8, 1.2))
        for k in range(5): a, r = S.u(0, 6.28), .18 * math.sqrt(S.u(0, 1)); [S.ball((c[0] + math.cos(a) * r + S.s(.007), c[1] + math.sin(a) * r + S.s(.007), .07), .0055, (.6, .5, .45), leafy=.6) for _ in range(9)]
    else: flat(S, c, "nettle", 16, .13, tilt=.6); flat(S, (.24, .27), "dock", 6, .16, wide=.8)
def litter(S, v):
    for k in range(120): a, r = S.u(0, 6.28), .47 * math.sqrt(S.u(0, 1)) * S.u(.75, 1); kind = "dry" if S.r.random() < .72 else ("beech", "lime", "alder")[S.r.integers(3)]; b = S.u(0, 6.28); S.leaf(kind, (.5 + math.cos(a) * r, .5 + math.sin(a) * r, S.u(0, .03)), aim(b, S.s(.35)), (S.s(.5), S.s(.5), 1), S.u(.05, .085), fold=S.u(.1, .5), droop=S.s(1.0), tint=(np.array([.62, .55, .5]) if kind == "dry" else np.array([1.3, .8, .5])) * S.u(.55, 1.25))
    for k in range(22): a, r = S.u(0, 6.28), .42 * math.sqrt(S.u(0, 1)); S.twig(S.path((.5 + math.cos(a) * r, .5 + math.sin(a) * r, .02), S.u(0, 6.28), S.u(.06, .2), wander=.4, n=5), .0032, .0014, (.13, .1, .075))
def straw(S, v):
    for k in range(420): a, r = S.u(0, 6.28), .46 * S.r.random() ** .62; S.twig(S.path((.5 + math.cos(a) * r, .5 + math.sin(a) * r, S.u(0, .04)), S.u(0, 6.28), S.u(.04, .17), wander=.05, n=4), S.u(.0014, .0026), .0012, np.array((.62, .47, .2)) * S.u(.55, 1.2), leafy=.6)
def disc(way):
    """Two directions square to a flower's face."""
    w = np.array(way, float); w /= np.linalg.norm(w); a = np.cross(w, (0, 0, 1.) if abs(w[2]) < .9 else (0, 1., 0)); a /= np.linalg.norm(a); return w, a, np.cross(w, a)
STEM, BLADE = (.1, .15, .035), (.095, .155, .035)
def ray(S, at, way, r, n, col, heart, wide=.3, cup=.15, blunt=.55, core=.32):
    """A flower: petals round a heart, facing `way`."""
    w, a, b = disc(way)
    for i in range(n): t = i / n * 2 * math.pi + S.s(.08); d = a * math.cos(t) + b * math.sin(t); S.petal(np.array(at) + d * r * core * .7, d + w * (cup + S.s(.12)), w, r * (1 - core * .7) * S.u(.88, 1.08), r * wide, np.array(col) * S.u(.88, 1.08), droop=S.u(-.1, .5), fold=.12, blunt=blunt)
    for i in range(16): q, t = math.sqrt((i + .5) / 16) * r * core, i * 2.4; S.ball(np.array(at) + (a * math.cos(t) + b * math.sin(t)) * q + w * r * .1 * (1 - i / 20), r * .1, np.array(heart) * S.u(.75, 1.2), leafy=.5)
def keep(path, x=.25, room=.165):
    """Draws a stem in when it leans out of its picture."""
    far = np.abs(path[:, 0] - x).max(); path[:, 0] = x + (path[:, 0] - x) * min(1, room / max(far, 1e-6)); path[:, 1] = np.minimum(path[:, 1], .93); return path
def bed(S, n, low, high, x=.25, spread=.03, lean=.16, thick=.0035, col=STEM):
    """Stems from one root; returns their paths."""
    out = []
    for i in range(n): q = S.path((x + S.r.normal(0, spread), 0, S.s(.06)), S.r.normal(0, lean) * 1.2, S.u(low, high), z=S.s(.14), bend=S.s(.25), wander=.08, n=10); q = keep(q); S.twig(q, thick, thick * .55, col, leafy=.6); out.append(q)
    return out
def grassy(S, n, low, high, x=.25, col=BLADE, wide=.011):
    for i in range(n): a = S.r.normal(0, .42); S.petal((x + S.r.normal(0, .045), 0, S.s(.06)), (math.sin(a * .5), 1, S.s(.3)), (S.s(.5), S.s(.3), 1), S.u(low, high), wide * S.u(.7, 1.3), np.array(col) * S.u(.7, 1.3), droop=abs(a) * 1.7 + S.u(0, .5), fold=.25, blunt=.05)
def daisy(S, v):
    grassy(S, 60, .14, .4, wide=.0062)
    for q in bed(S, 4 + v, .42, .9, spread=.06):
        p, a = on(q, .999); ray(S, p, (S.s(.75), S.u(.35, 1), S.u(.35, 1.1)), S.u(.042, .054), 19, (.78, .78, .74), (.62, .38, .03), wide=.27, core=.36)
        for t in (.15, .32, .5): p, a = on(q, t); S.petal(p, aim(a + S.s(1.1), S.s(.5)), (0, .3, 1), S.u(.05, .1), .016, BLADE, droop=.6)
def poppy(S, v):
    grassy(S, 50, .13, .36, wide=.0062)
    for i in range(9): S.leaf("dandelion", (.25 + S.s(.05), S.u(0, .12), 0), (S.s(1), S.u(.4, 1.1), S.s(.5)), (S.s(.4), .3, 1), S.u(.14, .26), droop=.9, wide=1.1, tint=(.8, 1.05, 1.2))
    for i, q in enumerate(bed(S, 4 - v, .45, .92, spread=.06, thick=.003)):
        p, a = on(q, .999)
        if i % 4 == 3: S.twig([p, p + (.012, .012, 0), p + (.026, -.004, 0)], .003, .003, STEM, leafy=.6); S.ball(p + (.028, -.022, 0), .015, (.1, .13, .04), 1.5, leafy=.5); continue
        w = np.array((S.s(.8), S.u(.4, 1), S.u(.3, 1))); _, d, e = disc(w); r = S.u(.062, .08)
        for k in range(4): t = k * math.pi / 2 + (.3 if k % 2 else 0); S.petal(p, d * math.cos(t) + e * math.sin(t) + w * .5, w, r, r * 1.35, np.array((.62, .028, .012)) * S.u(.75, 1.15), droop=-.35, fold=.1, blunt=.85)
        S.ball(p + w * .012, .0125, (.05, .06, .03)); [S.ball(p + w * .012 + (d * math.cos(t) + e * math.sin(t)) * .02, .0035, (.02, .015, .025)) for t in np.linspace(0, 6.28, 12)]
def cornflower(S, v):
    grassy(S, 46, .13, .36, wide=.0062)
    for q in bed(S, 3, .5, .85, spread=.05, col=(.14, .17, .08)):
        for t in (.12, .26, .4, .54, .68): p, a = on(q, t); S.petal(p, aim(a + S.s(1.0), S.s(.5)), (0, .3, 1), S.u(.08, .16), .009, (.13, .17, .085), droop=.7, blunt=0)
        heads = [q]
        for t in (.5, .66): p, a = on(q, t); w = keep(S.path(p, a + S.s(.9), S.u(.16, .28), z=S.s(.3)), room=.19); S.twig(w, .0024, .0018, (.14, .17, .08), leafy=.6); heads.append(w)
        for w in heads:
            p, a = on(w, .999); f = np.array((S.s(.8), S.u(.4, 1), S.u(.3, 1))); S.ball(p - (0, .006, 0), .0125, (.1, .11, .05), 1.4); _, d, e = disc(f)
            for k in range(11): t = k / 11 * 6.283; S.petal(p, d * math.cos(t) + e * math.sin(t) + f * .55, f, S.u(.036, .048), .02, np.array((.085, .13, .62)) * S.u(.75, 1.2), droop=.3, blunt=1.)
            for k in range(8): S.petal(p, d * S.s(.6) + e * S.s(.6) + f, (0, 0, 1), .022, .004, (.2, .06, .4), blunt=0)
def buttercup(S, v):
    for i in range(12): S.leaf("nettle", (.25 + S.s(.07), S.u(0, .1), 0), (S.s(1), S.u(.3, 1), S.s(.6)), (S.s(.4), .4, 1), S.u(.08, .14), droop=.8, tint=(.95, 1.2, .8))
    grassy(S, 50, .13, .36, wide=.0062)
    for q in bed(S, 5, .4, .78, spread=.06, thick=.003):
        heads = [q]
        for t in (.45, .62, .78): p, a = on(q, t); w = keep(S.path(p, a + S.s(.9), S.u(.12, .26), z=S.s(.3)), room=.2); S.twig(w, .0022, .0014, STEM, leafy=.6); heads.append(w)
        for w in heads: p, a = on(w, .999); ray(S, p, (S.s(.7), S.u(.5, 1), S.u(.2, .9)), S.u(.024, .03), 5, (.72, .5, .015), (.5, .36, .03), wide=.95, cup=.5, blunt=.8, core=.25)
def spikelets(S, q, t0, size, awn, col):
    """An ear of wheat along the end of a path: two rows of fat grains, each with a long bristle."""
    n = 11
    for i in range(n):
        t = t0 + (1 - t0) * i / n; p, a = on(q, t); d = aim(a); side = np.array([d[1], -d[0], 0]); k = size * (.75 + .5 * math.sin(math.pi * min(1, .2 + i / n * .85)))
        for sgn in (-1, 0, 1):
            c = np.array(col) * S.u(.78, 1.18); e = side * sgn * k * .62 + np.array([0, 0, (.5 if sgn == 0 else 0) * k]); way = d + side * sgn * .5 + np.array([0, 0, .25 if sgn == 0 else S.s(.2)]); S.petal(p + e * .5, way, (0, 0, 1) if sgn else side, k * 2.7, k * 1.15, c, droop=.1, fold=.5, blunt=.12, leafy=.7)
            w = way / np.linalg.norm(way); f = p + e * .5 + w * k * 2.2; S.twig([f, f + w * awn * .5 + d * awn * .1, f + w * awn * .8 + d * awn * .3], size * .06, size * .03, c * 1.1, leafy=.7)
def nod(S, at, height, ear, bow, lean=.05, z=0.):
    """A stalk that stands straight and bows over near its top. Returns the path and where the ear starts on it."""
    n = 26; out, p, a = [], np.array(at, float), lean; whole = height + ear; k0 = height / whole * .72
    for j in range(n): out.append(p.copy()); t = j / (n - 1); a += (bow / (n * (1 - k0))) * (t > k0); p = p + np.array([math.sin(a), math.cos(a), z]) * whole / (n - 1)
    return np.array(out), height / whole
WHEAT = (.62, .43, .16)
def ear(S, v): q, t0 = nod(S, (.10 - .01 * v, 0, 0), .245, .16, (.75, 1.25, 1.75, .35)[v], lean=-.04); S.twig(q, .0042, .0026, (.55, .42, .18), leafy=.6); spikelets(S, q, t0, .0135, .10, WHEAT)
def wheat(S, v):
    for i in range(15):
        x = .1 + .3 * (i + S.u(.2, .8)) / 15; h = S.u(.68, .84); q, t0 = nod(S, (x, 0, S.s(.1)), h, .085, S.u(.5, 1.7) * (1 if S.r.random() < .62 else -1), lean=S.s(.05), z=S.s(.05)); S.twig(q, .0032, .002, np.array((.5, .38, .16)) * S.u(.8, 1.15), leafy=.6); spikelets(S, q, t0, .0068, .055, np.array(WHEAT) * S.u(.85, 1.15))
        for t in (.3, .5, .66): p, a = on(q, t); S.petal(p, aim(a + S.s(1.2), S.s(.5)), (S.s(.5), .3, 1), S.u(.12, .24), .011, np.array((.45, .35, .15)) * S.u(.75, 1.2), droop=S.u(.8, 2.4), blunt=.05)
def reed(S, v):
    for i in range(30): a = S.r.normal(0, .3); a = max(-.42, min(.42, a)); S.petal((.25 + max(-.09, min(.09, S.r.normal(0, .05))), 0, S.s(.1)), (math.sin(a * .45), 1, S.s(.2)), (S.s(.8), S.s(.2), 1), S.u(.5, .92), .016 * S.u(.7, 1.3), np.array((.11, .155, .05) if S.r.random() < .8 else (.32, .26, .12)) * S.u(.75, 1.25), droop=abs(a) * 1.4 + S.u(0, .35), fold=.3, blunt=.04)
    for i in range(3 + v):
        q = S.path((.25 + S.r.normal(0, .05), 0, .05), S.s(.09), S.u(.78, .95), wander=.02, n=9); S.twig(q, .004, .003, (.2, .22, .08), leafy=.5); k = S.u(.80, .84); p, a = on(q, k); e, _ = on(q, k + .115); tone = np.array((.095, .046, .021)) * S.u(.8, 1.25)
        for t0, t1, r0, r1 in ((0, .10, .0035, .0078), (.10, .90, .0078, .0074), (.90, 1.0, .0074, .0028)): S.twig([p * (1 - t0) + e * t0, p * (1 - (t0 + t1) / 2) + e * (t0 + t1) / 2, p * (1 - t1) + e * t1], r0, r1, tone)
        f, _ = on(q, .999); S.twig([e, f], .0024, .0012, (.3, .24, .1))
def clump(S, v):
    """A tussock of fine grass, fanning out and bowing over, with a few old stalks in it."""
    for i in range(300):
        a = max(-1., min(1., S.r.normal(0, .5))); g = np.array((.115, .15, .046) if S.r.random() < (.86 if v == 0 else .3) else (.27, .235, .105)); L = (.13 + .33 * S.r.random() ** .8) * (1 - .22 * abs(a))
        S.petal((.25 + max(-.1, min(.1, S.r.normal(0, .042))), 0, S.s(.08)), (math.sin(a * .5), 1, S.s(.45)), (S.s(.7), S.s(.3), 1), L, .0056 * S.u(.6, 1.4), g * S.u(.62, 1.4), droop=abs(a) * 1.5 + S.u(.05, 1.0), fold=.3, blunt=.04)
    for q in bed(S, 7 if v else 4, .3, .46, spread=.03, lean=.2, thick=.0016, col=(.38, .32, .17)): p, a = on(q, .999); [S.ball(p + (S.s(.004), -.006 * j, S.s(.004)), .0034, np.array((.42, .35, .2)) * S.u(.8, 1.2), 1.5) for j in range(8)]
def herb(S, v):
    grassy(S, 90, .14, .46, wide=.0058, col=(.115, .15, .046))
    for q in bed(S, 6, .3, .72, spread=.05, thick=.0026):
        p, a = on(q, .999); [S.ball(p + (S.s(.004), .005 * j, S.s(.004)), .0075, (.16, .12, .06), 1.1) for j in range(6)]
    for i in range(16):
        q = S.path((.25 + S.s(.13), 0, S.s(.1)), S.s(.5), S.u(.1, .34), z=S.s(.3), n=6); S.twig(q, .002, .0014, STEM, leafy=.6); p, a = on(q, .999); b = S.u(0, 6)
        for j in range(3): S.leaf("lime", p, (math.cos(b + j * 2.09), .25, math.sin(b + j * 2.09)), (0, 1, .4), S.u(.045, .06), droop=.3, tint=np.array([.75, 1.05, .75]) * S.u(.8, 1.2))
    for i in range(3 + 2 * v): q = S.path((.25 + S.s(.1), 0, .05), S.s(.3), S.u(.3, .5), n=6); S.twig(q, .0024, .0018, STEM, leafy=.6); p, a = on(q, .999); [S.petal(p, (S.s(1), S.u(-.1, 1), S.s(1)), (0, 0, 1), .024, .007, np.array((.55, .22, .4) if v else (.7, .66, .58)) * S.u(.8, 1.1), blunt=.2) for _ in range(40)]
def thistle(S, v):
    for q in bed(S, 2, .72, .93, spread=.03, lean=.05, thick=.0065, col=(.14, .16, .09)):
        for i in range(12): p, a = on(q, .05 + .8 * i / 12); S.leaf("dandelion", p, aim(a + (1 if i % 2 else -1) * S.u(.8, 1.3), S.s(.6)), (S.s(.4), .4, 1), S.u(.12, .24) * (1.15 - .06 * i), droop=.8, wide=1.2, tint=(.85, 1.1, 1.5))
        heads = [q]
        for t in (.62, .74, .85): p, a = on(q, t); w = keep(S.path(p, a + S.s(1.1), S.u(.1, .2), z=S.s(.4)), room=.18); S.twig(w, .004, .003, (.14, .16, .09), leafy=.6); heads.append(w)
        for w in heads: p, a = on(w, .999); S.ball(p, .023, (.12, .14, .08), 1.15); [S.petal(p + (0, .012, 0), aim(a + S.s(.62), S.s(.6)), (0, 0, 1), .05, .0045, np.array((.45, .11, .42)) * S.u(.75, 1.2), blunt=.1, droop=0) for _ in range(44)]
def knapweed(S, v):
    grassy(S, 50, .13, .38, wide=.0062)
    for q in bed(S, 4, .45, .85, spread=.06):
        for t in (.1, .24, .38, .52): p, a = on(q, t); S.petal(p, aim(a + S.s(1.1), S.s(.5)), (0, .3, 1), S.u(.08, .15), .016, BLADE, droop=.6)
        p, a = on(q, .999); f = np.array((S.s(.6), 1, S.u(.1, .8))); S.ball(p, .017, (.09, .07, .04), 1.1); _, d, e = disc(f)
        for k in range(46): t = k * 2.4; r = .35 + .9 * (k / 46); S.petal(p + f / np.linalg.norm(f) * .01, (d * math.cos(t) + e * math.sin(t)) * r + f * .8, f, S.u(.032, .044), .005, np.array((.5, .12, .46)) * S.u(.75, 1.2), blunt=.2, droop=.2)
MAKE = {"daisy": daisy, "poppy": poppy, "cornflower": cornflower, "buttercup": buttercup, "wheat": wheat, "reed": reed, "ear": ear, "clump": clump, "herb": herb, "thistle": thistle, "knapweed": knapweed, "oak": oak, "beech": beech, "lime": lime, "ash": ash, "birch": birch, "alder": alder, "apple": apple, "haw": haw, "ivy": ivy, "pine": pine, "bare": bare, "willow": willow, "spruce": spruce, "nettle": nettle, "parsley": parsley, "tuft": tuft, "sorrel": sorrel, "fern": fern, "dock": dock, "blade": blade, "leaf": leaf, "rosette": ros, "litter": litter, "straw": straw}

def photograph(only):
    """Builds every spray as a mesh, stands them on a grid, and renders colour, facing and shade with one camera above."""
    sc = bpy.context.scene
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    img = bpy.data.images.load(str(tmp / "leaves.png")); mat = bpy.data.materials.new("spray"); mat.use_nodes = True; T = mat.node_tree; N = T.nodes; N.clear(); link = T.links.new
    def node(kind, **kw):
        n = N.new(kind)
        for k, v in kw.items(): setattr(n, k, v)
        return n
    tex = node("ShaderNodeTexImage", image=img, interpolation="Cubic", extension="EXTEND"); tint, wood = node("ShaderNodeAttribute", attribute_name="tint"), node("ShaderNodeAttribute", attribute_name="wood"); geo = node("ShaderNodeNewGeometry")
    # Leaf: the scan times its own tint, paler underneath. Wood: the tint alone.
    mul = node("ShaderNodeVectorMath", operation="MULTIPLY"); link(tex.outputs["Color"], mul.inputs[0]); link(tint.outputs["Vector"], mul.inputs[1])
    under = node("ShaderNodeVectorMath", operation="MULTIPLY_ADD"); link(mul.outputs[0], under.inputs[0]); under.inputs[1].default_value = (.85, .82, 1.0); under.inputs[2].default_value = (.045, .05, .04)
    def blend(f, a, b): m = node("ShaderNodeMix", data_type="VECTOR", clamp_factor=True); i, o = ({q.identifier: q for q in w} for w in (m.inputs, m.outputs)); link(f, i["Factor_Float"]); link(a, i["A_Vector"]); link(b, i["B_Vector"]); return o["Result_Vector"]
    back = blend(geo.outputs["Backfacing"], mul.outputs[0], under.outputs[0]); colour = blend(wood.outputs["Fac"], back, tint.outputs["Vector"])
    face = node("ShaderNodeVectorMath", operation="MULTIPLY_ADD"); link(geo.outputs["Normal"], face.inputs[0]); face.inputs[1].default_value = face.inputs[2].default_value = (.5, .5, .5)
    ao = node("ShaderNodeAmbientOcclusion", samples=12); ao.inputs["Distance"].default_value = .11; isw = node("ShaderNodeCombineXYZ"); link(ao.outputs["AO"], isw.inputs[0]); inv = node("ShaderNodeMath", operation="SUBTRACT"); inv.inputs[0].default_value = 1; link(wood.outputs["Fac"], inv.inputs[1]); link(inv.outputs[0], isw.inputs[1])
    alpha = node("ShaderNodeMath", operation="MAXIMUM"); link(tex.outputs["Alpha"], alpha.inputs[0]); link(wood.outputs["Fac"], alpha.inputs[1]); solid = node("ShaderNodeMath", operation="GREATER_THAN"); link(alpha.outputs[0], solid.inputs[0]); solid.inputs[1].default_value = .42
    emit, clear, mix, out = node("ShaderNodeEmission"), node("ShaderNodeBsdfTransparent"), node("ShaderNodeMixShader"), node("ShaderNodeOutputMaterial"); link(solid.outputs[0], mix.inputs[0]); link(clear.outputs[0], mix.inputs[1]); link(emit.outputs[0], mix.inputs[2]); link(mix.outputs[0], out.inputs["Surface"])
    made = {}
    def mesh(name, S):
        # Balls and stems that count as leaf are opaque all the same: they point at a solid corner of the sheet.
        me = bpy.data.meshes.new(name); me.from_pydata([tuple(p) for p in S.p], [], S.f); me.polygons.foreach_set("use_smooth", [True] * len(S.f)); uv = me.uv_layers.new(name="uv"); idx = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", idx); uv.data.foreach_set("uv", np.array(S.uv, np.float32)[idx].ravel())
        a = me.attributes.new("tint", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", np.array(S.tint, np.float32).ravel()); b = me.attributes.new("wood", "FLOAT", "POINT"); b.data.foreach_set("value", np.array(S.wood, np.float32)); me.materials.append(mat); return me
    def stand(me, x, y, z=0., turn=0., lean=0., size=1.): o = bpy.data.objects.new(me.name, me); o.location = (x, y, z); o.rotation_euler = (lean, 0, turn); o.scale = (size,) * 3; sc.collection.objects.link(o); return o
    for name, spots in CELLS.items():
        for v, (cx, cy, w, h) in enumerate(spots):
            S = Sheet(sum(map(ord, name)) * 7 + v); MAKE[name](S, v); me = mesh(f"{name}{v}", S); made[(name, v)] = me; stand(me, cx, HIGH - cy - h); print(name, v, "faces", len(S.f), flush=True)
    cam = bpy.data.cameras.new("cam"); cam.type = "ORTHO"; cam.ortho_scale = WIDE; cam.clip_end = 50; co = bpy.data.objects.new("cam", cam); co.location = (WIDE / 2, HIGH / 2, 10); sc.collection.objects.link(co); sc.camera = co
    sc.render.engine = "CYCLES"; sc.cycles.use_denoising = False; sc.cycles.use_adaptive_sampling = False; sc.cycles.transparent_max_bounces = 24; sc.cycles.max_bounces = 2; sc.render.film_transparent = True; sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = WIDE * CELL, HIGH * CELL, 50 if "draft" in only else 100; sc.render.threads_mode = "FIXED"; sc.render.threads = 12; sc.cycles.pixel_filter_type = "BOX"; sc.cycles.filter_width = 1.0
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"; sc.render.image_settings.color_depth = "8"
    for what, socket, look, spp in (("colour", colour, "Standard", 24), ("face", face.outputs[0], "Raw", 12), ("shade", isw.outputs[0], "Raw", 12)):
        if [q for q in only if q in ("colour", "face", "shade")] and what not in only: continue
        for l in list(emit.inputs["Color"].links): T.links.remove(l)
        link(socket, emit.inputs["Color"]); sc.view_settings.view_transform = look; sc.cycles.samples = 8 if "draft" in only else spp; sc.render.filepath = str(tmp / f"spray_{what}.png"); bpy.ops.render.render(write_still=True); print("rendered", what, flush=True)


# ---- 3. Packing -----------------------------------------------------------------------------------------------------
def pack():
    import cv2
    get = lambda n: cv2.imread(str(tmp / f"spray_{n}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)[..., [2, 1, 0, 3]] / 255
    c, f, s = get("colour"), get("face"), get("shade"); H, W = c.shape[:2]; a = c[..., 3].copy(); lin = np.where(c[..., :3] <= .04045, c[..., :3] / 12.92, ((c[..., :3] + .055) / 1.055) ** 2.4); ao, leafy = s[..., 0], s[..., 1]
    # A few rays per pixel leave the shade grainy; smooth it inside the leaves.
    k = (a > .6).astype(np.float32); ao = cv2.GaussianBlur(ao * k, (0, 0), 1.8) / np.maximum(cv2.GaussianBlur(k, (0, 0), 1.8), 1e-3)
    out, nrm, uv, view = np.zeros((H, W, 4), np.float32), np.zeros((H, W, 4), np.float32), {}, {}
    def bleed(x, m):
        lv = [(x * m[..., None], m)]
        while min(lv[-1][1].shape) > 2: p, q = lv[-1]; lv.append((cv2.resize(p, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.resize(q, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)))
        cur = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
        for p, q in reversed(lv[:-1]): up = cv2.resize(cur, (p.shape[1], p.shape[0])); k = np.clip(q * 1.4, 0, 1)[..., None]; cur = p / np.maximum(q, 1e-6)[..., None] * k + up * (1 - k)
        return cur
    for name, spots in CELLS.items():
        uv[name] = []
        for cx, cy, w, h in spots:
            x0, y0, x1, y1 = (int(round(q * CELL)) for q in (cx, cy, cx + w, cy + h)); A = a[y0:y1, x0:x1].copy(); e = 4; A[:e] = 0; A[:, :e] = 0; A[:, -e:] = 0; A[-1:] = 0; L = lin[y0:y1, x0:x1]; g = leafy[y0:y1, x0:x1]; m = (A > .6) & (g > .55); m = m if m.sum() > 200 else A > .6; m = m if m.sum() > 50 else A > .1
            mean = np.full(3, GREY) if name in TRUE else L[m].mean(0); k = np.clip(A, 0, 1); full = (A > .9).astype(np.float32); o = ao[y0:y1, x0:x1]; rel = L / mean * (.45 + .55 * np.clip(o * 1.25, 0, 1))[..., None]; pic = bleed(rel, full); out[y0:y1, x0:x1] = np.dstack([np.sqrt(np.clip(pic / 3, 0, 1)), k])
            nrm[y0:y1, x0:x1] = bleed(np.dstack([f[y0:y1, x0:x1, 0], f[y0:y1, x0:x1, 1], o, g]), full); uv[name].append([round(q, 5) for q in (x0 / W, 1 - y1 / H, x1 / W, 1 - y0 / H)]); print(name, "cover", round(float(A.mean()), 2), "leaf", [round(float(q), 3) for q in mean])
    cv2.imwrite(str(root / "assets/textures/sprays.png"), (np.clip(out[..., [2, 1, 0, 3]], 0, 1) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 7]); small = cv2.resize(nrm, (W // 2, H // 2), interpolation=cv2.INTER_AREA); cv2.imwrite(str(root / "assets/textures/sprays_n.png"), (np.clip(small[..., [2, 1, 0, 3]], 0, 1) * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 7]); (root / "src/world/sprays.json").write_text(json.dumps(uv) + "\n")
    base = np.zeros((H, W, 3), np.float32) + np.array([.10, .15, .045], np.float32)
    for name in TRUE:
        for cx, cy, w, h in CELLS[name]: base[int(cy * CELL):int((cy + h) * CELL), int(cx * CELL):int((cx + w) * CELL)] = GREY
    v = np.clip(out[..., :3] ** 2 * 3 * base, 0, 1) ** (1 / 2.2) * out[..., 3:] + np.array([.55, .62, .7], np.float32) * (1 - out[..., 3:]); cv2.imwrite(str(tmp / "view.jpg"), (np.clip(cv2.resize(v[..., ::-1], (W // 2, H // 2), interpolation=cv2.INTER_AREA), 0, 1) * 255).astype(np.uint8))


# ---- Bark -----------------------------------------------------------------------------------------------------------
def surface(name, diff, nor, disp, keep, con, even=.6):
    """Normal in RG, height in B and tone in A of NAME.png; colour over its average as sqrt(value / 3) in NAME_c.png."""
    import cv2
    S = diff.shape[0]; lin = np.where(diff <= .04045, diff / 12.92, ((diff + .055) / 1.055) ** 2.4); k = S // 3 | 1; big = cv2.blur(np.tile(lin, (3, 3, 1)), (k, k))[S:2 * S, S:2 * S]; lin = lin * (lin.reshape(-1, 3).mean(0) / np.maximum(big, 1e-3)) ** even; rel = lin / lin.reshape(-1, 3).mean(0); lum = rel @ np.array([.3, .59, .11]); rel = lum[..., None] ** con * (1 - keep) + rel ** con * keep
    lo, hi = np.percentile(disp, 1), np.percentile(disp, 99); h = np.clip((disp - lo) / (hi - lo + 1e-6), 0, 1); lo, hi = np.percentile(lum, 1.5), np.percentile(lum, 98.5); tone = np.clip((lum - lo) / (hi - lo), 1 / 255, 1); out = np.dstack([h, nor[..., 1], nor[..., 0], tone]); cv2.imwrite(str(root / f"assets/textures/{name}.png"), (out * 255 + .5).astype(np.uint8)); cv2.imwrite(str(root / f"assets/textures/{name}_c.png"), (np.sqrt(np.clip(rel / 3, 0, 1))[..., ::-1] * 255 + .5).astype(np.uint8)); print(name, "tone", round(float(tone.mean()), 2), "height", round(float(h.mean()), 2))
def scan(folder):
    import cv2
    d = src / "ph" / folder; g = lambda n: cv2.resize(cv2.imread(str(next(d.glob(n + ".*"))), cv2.IMREAD_UNCHANGED), (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32); dp = g("disp"); dp = dp if dp.ndim == 2 else dp[..., 0]; return g("diff")[..., [2, 1, 0]] / 255, g("nor")[..., [2, 1, 0]] / 255, dp
def birch_bark():
    """White, papery bark with dark lenticels lying across it and a few black scars."""
    import cv2
    S = 1024; r = np.random.default_rng(5); wrap = lambda a: a[:S, :S] + a[S:, :S] + a[:S, S:] + a[S:, S:]
    def cloud(cx, cy, seed): q = np.random.default_rng(seed).random((cy, cx)).astype(np.float32); q = np.tile(q, (3, 3)); return cv2.resize(q, (3 * S, 3 * S), interpolation=cv2.INTER_CUBIC)[S:2 * S, S:2 * S]
    streak = .5 * cloud(6, 90, 1) + .3 * cloud(14, 240, 2) + .2 * cloud(40, 400, 3); patch = np.clip(cloud(5, 9, 4) * 1.3 - .35, 0, 1); dark, dent = np.zeros((2 * S, 2 * S), np.float32), np.zeros((2 * S, 2 * S), np.float32)
    for _ in range(240): x, y, l, t = r.integers(0, S), r.integers(0, S), int(r.gamma(2.2, 13) + 8), int(r.integers(2, 7)); v = float(r.uniform(.45, 1)); cv2.ellipse(dark, (int(x) + 60, int(y) + 60), (l, t), float(r.normal(0, 2)), 0, 360, v, -1, cv2.LINE_AA); cv2.ellipse(dent, (int(x) + 60, int(y) + 60), (l, t + 1), 0, 0, 360, v, -1, cv2.LINE_AA)
    for _ in range(7):
        x, y, w = int(r.integers(60, S)), int(r.integers(60, S)), int(r.integers(40, 95))
        for k in range(26): a = k / 25; cv2.ellipse(dark, (x + int(r.normal(0, 4)), y + int(a * w * .45)), (int(w * (1 - a) ** .7) + 2, int(r.integers(4, 9))), float(r.normal(0, 5)), 0, 360, float(r.uniform(.75, 1)), -1, cv2.LINE_AA)
    dark, dent = np.clip(wrap(dark), 0, 1), np.clip(wrap(dent), 0, 1); dark = cv2.GaussianBlur(dark, (0, 0), 1.1) * (.75 + .5 * cloud(60, 160, 6)); dark = np.clip(dark, 0, 1); white = np.dstack([.80 + .12 * streak, .78 + .12 * streak, .74 + .12 * streak]); buff = np.dstack([.78 + 0 * streak, .62 + 0 * streak, .50 + 0 * streak]); c = white * (1 - .55 * patch[..., None]) + buff * .55 * patch[..., None]; c = c * (1 - dark[..., None]) + np.array([.13, .115, .105]) * dark[..., None]
    h = .55 + .35 * streak - .4 * dark - .1 * dent; h = h + .12 * (cloud(7, 40, 8) > .72); p = np.pad(h, 1, mode="wrap"); gx, gy = (p[1:-1, 2:] - p[1:-1, :-2]) * 1.6, (p[:-2, 1:-1] - p[2:, 1:-1]) * 3.0; n = np.dstack([-gx, -gy, np.ones_like(gx)]); n /= np.linalg.norm(n, axis=2)[..., None]; return c.astype(np.float32), n * .5 + .5, h
def bark():
    surface("bark_rough", *scan("bark_willow_02"), .7, 1.05); surface("bark_smooth", *scan("japanese_sycamore"), .5, .55); surface("bark_scaly", *scan("pine_bark"), .75, 1.0); surface("bark_birch", *birch_bark(), 1., 1., even=0.)

def ground():
    surface("earth", *scan("dirt_floor"), .8, 1.1); surface("mud", *scan("brown_mud_03"), .5, 1.0); surface("gravel", *scan("stony_dirt_path"), .85, .9); surface("litter", *scan("forest_leaves_03"), .85, 1.0); surface("sward", *scan("leafy_grass"), .8, 1.15); [(root / f"assets/textures/{n}_c.png").unlink() for n in ("earth", "mud", "gravel", "litter", "sward")]


# ---- Older photographs ----------------------------------------------------------------------------------------------
def falling():
    """twigs.png: twigs cut off their magenta ground (art/refs/twigs_*.png). Only the falling leaves in src/life/air.ts still use it."""
    import cv2
    from PIL import Image
    def matte(im):
        c = im.astype(np.float32) / 255; m = np.minimum(c[..., 0], c[..., 2]) - c[..., 1]; a = 1 - np.clip((m - 0.12) / 0.36, 0, 1); a = a * a * (3 - 2 * a); solid = (a > 0.97).astype(np.float32); solid = cv2.erode(solid, np.ones((3, 3), np.uint8)); lin = c ** 2.2; num, den = lin * solid[..., None], solid.copy()
        # Leaf colour bleeds outwards, so edges and small mip levels never turn pink.
        lv = [(num, den)]
        while min(lv[-1][1].shape) > 2: x, y = lv[-1]; lv.append((cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), cv2.resize(y, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)))
        cur = lv[-1][0] / np.maximum(lv[-1][1], 1e-6)[..., None]
        for x, y in reversed(lv[:-1]): up = cv2.resize(cur, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR); k = np.clip(y * 1.4, 0, 1)[..., None]; cur = x / np.maximum(y, 1e-6)[..., None] * k + up * (1 - k)
        return cur, a
    def cells(name, cols, rows, w, h):
        im = np.asarray(Image.open(root / "art/refs" / f"{name}.png").convert("RGB")); lin, a = matte(im); H, W = a.shape; out = np.zeros((h * rows, w * cols, 4), np.float32)
        for r in range(rows):
            for c in range(cols):
                y0, y1, x0, x1 = H * r // rows, H * (r + 1) // rows, W * c // cols, W * (c + 1) // cols; L, A = lin[y0:y1, x0:x1], a[y0:y1, x0:x1]; mean = (L * A[..., None]).sum((0, 1)) / A.sum(); L = cv2.resize(L / mean, (w, h), interpolation=cv2.INTER_AREA); A = cv2.resize(A, (w, h), interpolation=cv2.INTER_AREA); e = 3; A[:e] = 0 if rows > 1 else A[:e]; A[-e:] = 0; A[:, :e] = 0; A[:, -e:] = 0; out[r * h:(r + 1) * h, c * w:(c + 1) * w] = np.concatenate([np.sqrt(np.clip(L / 3, 0, 1)), A[..., None]], 2); print(name, r, c, "cover", round(float(A.mean()), 2))
        return out
    S = np.zeros((2048, 2048, 4), np.float32); S[:1024, :1024] = cells("twigs_leaf", 2, 2, 512, 512); S[:1024, 1024:] = cells("twigs_fir", 2, 2, 512, 512); S[1024:, :1024] = cells("twigs_willow", 4, 1, 256, 1024); S[1024:, 1024:, :3] = np.sqrt(1 / 3); S[1024:, 1024:, 3] = 1
    Image.fromarray((np.clip(S, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(root / "assets/textures/twigs.png")


if bpy is not None: photograph(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
elif __name__ == "__main__": {"leaves": leaves, "pack": pack, "bark": bark, "ground": ground, "falling": falling}[sys.argv[1]]()

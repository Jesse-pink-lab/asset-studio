"""Materials that repeat without a seam, with the size their threads really have: art/hero/tex/NAME.jpg, NAME_n.jpg, NAME_r.jpg.

third_party/venv/Scripts/python.exe art/hero/tiles.py [straw wool linen leather]

The pictures they are made from (art/refs/cloth_*.png) were made with ChatGPT 6.3 Astra. SIZE says how many metres of the real thing one repeat shows.
"""
import sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
here = Path(__file__).resolve().parent; art = here.parent; OUT = here / "tex"
SIZE = dict(straw=.170, wool=.070, linen=.060, leather=.160); ROWS = 12      # rows of plait in the straw picture
def load(k): return np.asarray(Image.open(art / "refs" / f"cloth_{k}.png").convert("RGB")).astype(np.float32) / 255
def cut(a, b):
    """Two pictures that overlap: the way through the overlap where they differ least. Returns how much of b is seen (0 to 1), soft over a few pixels."""
    e = ((a - b) ** 2).sum(2); h, w = e.shape; c = e.copy()
    for y in range(1, h): q = np.pad(c[y - 1], 1, constant_values=1e9); c[y] += np.minimum(np.minimum(q[:-2], q[1:-1]), q[2:])
    at = np.zeros(h, int); at[-1] = c[-1].argmin()
    for y in range(h - 2, -1, -1): x = at[y + 1]; lo = max(x - 1, 0); at[y] = lo + c[y, lo:x + 2].argmin()
    return cv2.GaussianBlur((np.arange(w)[None] > at[:, None]).astype(np.float32), (0, 0), 1.3)[..., None]
def seamless(im, over=150, least=.70):
    """Cut to the width after which the picture repeats itself best, the join led along the threads; then the same for the height."""
    for _ in (0, 1):
        n = im.shape[1]; g = cv2.GaussianBlur(im, (0, 0), 1.2); head = g[:, :over]; best = min(range(int(n * least), n - over), key=lambda w: float(((g[::3, w:w + over:3] - head[::3, ::3]) ** 2).mean()))
        m = cut(im[:, best:best + over], im[:, :over]); out = im[:, :best].copy(); out[:, :over] = im[:, best:best + over] * (1 - m) + im[:, :over] * m; im = out.transpose(1, 0, 2)
    return im
def even(im, r=.12):
    """Takes the light and shade of the photograph out: only threads and their own spots stay."""
    n = min(im.shape[:2]); low = cv2.GaussianBlur(np.tile(im, (3, 3, 1)), (0, 0), n * r)[im.shape[0]:2 * im.shape[0], im.shape[1]:2 * im.shape[1]]; return np.clip(im / np.maximum(low, .02) * im.mean((0, 1)), 0, 1)
def relief(L, fine=1.0, wide=9.0):
    """Height from brightness: what lies high catches light. Repeats like the picture."""
    b = lambda s: cv2.GaussianBlur(np.tile(L, (3, 3)), (0, 0), s)[L.shape[0]:2 * L.shape[0], L.shape[1]:2 * L.shape[1]]; h = b(fine) - b(wide); return h / (h.std() + 1e-6)
def normal(h, strong):
    gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strong / 2, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strong / 2; n = np.stack([-gx, gy, np.ones_like(h)], 2); n /= np.linalg.norm(n, axis=2, keepdims=True); return n * .5 + .5
def store(k, im, nm, rough, px):
    OUT.mkdir(exist_ok=True); f = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).resize((px, px), Image.LANCZOS)
    f(im).save(OUT / f"{k}.jpg", quality=94, subsampling=0); q = np.asarray(f(nm)).astype(np.float32) / 127.5 - 1; q /= np.linalg.norm(q, axis=2, keepdims=True); Image.fromarray(((q * .5 + .5) * 255 + .5).astype(np.uint8)).save(OUT / f"{k}_n.jpg", quality=94, subsampling=0)
    r = np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], 2); f(r).resize((px // 2, px // 2), Image.LANCZOS).save(OUT / f"{k}_r.jpg", quality=92, subsampling=0); print(f"{k}: {px} pixels show {SIZE[k] * 100:.1f} cm, {px / SIZE[k] / 1000:.0f} pixels a millimetre; edges differ by {np.abs(im[:, 0] - im[:, -1]).mean() * 255:.0f} and {np.abs(im[0] - im[-1]).mean() * 255:.0f}, neighbours by {np.abs(np.diff(im, axis=1)).mean() * 255:.0f}")
def straw():
    """Row by row: every plait becomes a strip that joins itself, so that the hat can be sewn from one long plait."""
    im = load("straw"); L = im.mean(2).mean(1); s = np.convolve(np.pad(L, 6, "edge"), np.ones(13) / 13, "valid"); dark = [y for y in range(20, len(s) - 20) if s[y] == s[max(y - 30, 0):y + 31].min()]; rows = [(a, b) for a, b in zip(dark[:-1], dark[1:]) if 60 < b - a < 110]; print(f"   {len(rows)} whole rows, {np.mean([b - a for a, b in rows]):.0f} pixels each"); out = []
    for a, b in (rows * 2)[:ROWS]:
        q = cv2.resize(im[a + 2:b - 1], (1254, 128), interpolation=cv2.INTER_CUBIC); over = 130; best = min(range(900, 1254 - over), key=lambda w: float(((q[:, w:w + over] - q[:, :over]) ** 2).mean())); m = cut(q[:, best:best + over], q[:, :over]); w = q[:, :best].copy(); w[:, :over] = q[:, best:best + over] * (1 - m) + q[:, :over] * m; out.append(cv2.resize(w, (1536, 128), interpolation=cv2.INTER_AREA if best > 1536 else cv2.INTER_CUBIC))
    im = np.concatenate(out); L = im.mean(2); y = (np.arange(len(im)) % 128 + .5) / 128; round_ = np.sqrt(np.clip(1 - (2 * y - 1) ** 2, 0, 1))[:, None]; h = relief(L, 1.2, 14) + 1.6 * round_; k = im / im.mean() * .60; g = k.mean(2, keepdims=True); im = np.clip(g + (k - g) * .80, 0, 1)      # a little less yellow: it has seen some summers
    store("straw", im, normal(h, 1.5), np.clip(.62 + .10 * (1 - L / L.max()), 0, 1), 1536)
def fibres(n, many, long, seed=2):
    """Loose hair standing off a woollen cloth: short bent strokes, every one with its own height. Repeats like the picture."""
    g = np.random.default_rng(seed); im = np.zeros((3 * n, 3 * n), np.float32)
    for x, y, a, b, l, h in zip(g.uniform(0, n, many), g.uniform(0, n, many), g.uniform(0, 6.283, many), g.normal(0, 1.1, many), g.uniform(.4, 1, many) * long, g.uniform(.35, 1, many)):
        t = np.linspace(0, 1, 7); w = a + b * t; p = np.cumsum(np.stack([np.cos(w), np.sin(w)], 1) * l / 6, 0) + [x, y]
        for ox in (0, n, 2 * n):
            for oy in (0, n, 2 * n):
                if n - long <= x + ox <= 2 * n + long and n - long <= y + oy <= 2 * n + long: cv2.polylines(im, [np.round((p + [ox, oy]) * 8).astype(np.int32)], False, float(h), 1, cv2.LINE_AA, 3)
    return im[n:2 * n, n:2 * n]
def cloth(k, strong, rough, px=1024, grey=0.0, light=.62, hairy=0):
    im = even(seamless(load(k))); L = im.mean(2); im = im * (1 - grey) + L[..., None] * grey; im = np.clip(im / im.mean((0, 1) if grey > .9 else None) * light, 0, 1); h = relief(L, 1.0, 10)
    if hairy: f = cv2.resize(fibres(px, hairy, px * .055), im.shape[1::-1], interpolation=cv2.INTER_LINEAR); h = h * .78 + (f - f.mean()) * 1.9; im = np.clip(im * (1 - .06 * (h < -1))[..., None] + .16 * f[..., None] - .02, 0, 1)
    store(k, im, normal(h, strong), np.clip(rough - .05 * h, .3, 1), px)
if __name__ == "__main__":
    todo = sys.argv[1:] or list(SIZE)
    if "straw" in todo: straw()
    if "wool" in todo: cloth("wool", 1.25, .92, 1024, 1.0, hairy=5200)
    if "linen" in todo: cloth("linen", .9, .88, 1024, .35, .74)
    if "leather" in todo: cloth("leather", .55, .58, 1024, .45, .44)

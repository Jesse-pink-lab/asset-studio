"""Hair as strands: thin strips that carry a picture of twenty to forty single hairs each, combed the way the portrait was, over a short dense layer close to the skin.

What the hat covers lies flat. At the nape and round the ears the strips run out into single hairs of different length, so that there is no edge. One range of colour for all of it.
"""
import sys
import cv2, numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from kit import art, ease, older, noise, normals, piece, quads, unit
from tiles import OUT, normal
CARDS = 8      # different strips side by side in the picture
STYLE = dict(farmer3=dict(dark=(70, 63, 54), light=(172, 165, 153), white=.34, long=(.040, .074), nape=.026, count=1150, few=420))
def strands(name, px=1024, seed=5):
    """The picture: CARDS strips, roots above, tips below. Every hair its own width, tone, bend and length."""
    g = np.random.default_rng(seed); st = STYLE[name]; k = 2; W, H = px * k, px * k; col = np.zeros((H, W, 3), np.float32) + np.array(st["dark"], np.float32) * 1.25; alpha, hi = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32); w = W // CARDS; lo, up = np.array(st["dark"], float), np.array(st["light"], float)
    for c in range(CARDS):
        n = (46, 40, 34, 30, 26, 20, 13, 7)[c]; x0 = c * w
        for i in range(n):
            a = x0 + w * (.10 + .80 * g.uniform()); L = g.uniform(.52, .99) if c < 6 else g.uniform(.6, 1.0); m = 34; t = np.linspace(0, L, m); lean, curl, ph = g.normal(0, .10), g.normal(0, .045), g.uniform(0, 6.28); x = a + w * (lean * t + curl * np.sin(3.2 * t + ph) * t + .012 * np.sin(21 * t + ph)); x = np.clip(x, x0 + 5 * k, x0 + w - 5 * k); y = t * H * .985; tone = g.beta(1.5, 1.9) if g.uniform() > st["white"] else g.uniform(.72, 1.12); q = lo + (up - lo) * tone; thick = g.uniform(3.0, 6.2) * k / 2 * (1.25 if c < 4 else 1.0)
            for j in range(m - 1):
                u = t[j] / L; tw = max(thick * (1 - .80 * u ** 2.2), 1.0); p, r = (int(x[j] * 8), int(y[j] * 8)), (int(x[j + 1] * 8), int(y[j + 1] * 8)); shade = (.72 + .28 * min(u * 4, 1)) * (1 + .10 * np.sin(9 * u + ph)); cv2.line(col, p, r, (q * shade).tolist(), int(np.ceil(tw + 2)), cv2.LINE_AA, 3); cv2.line(alpha, p, r, 1.0, int(np.ceil(tw)), cv2.LINE_AA, 3); cv2.line(hi, p, r, float(.4 + .6 * g.uniform()), max(int(tw * .5), 1), cv2.LINE_AA, 3)
    f = lambda a: cv2.resize(a, (px, px), interpolation=cv2.INTER_AREA); col, alpha, hi = f(col), f(alpha), f(cv2.GaussianBlur(hi, (0, 0), 1.2)); fill = cv2.GaussianBlur(col * alpha[..., None], (0, 0), 5) / (cv2.GaussianBlur(alpha, (0, 0), 5)[..., None] + .02); col = np.where(alpha[..., None] > .25, col, fill * .92); OUT.mkdir(exist_ok=True)
    Image.fromarray((np.dstack([np.clip(col / 255, 0, 1), np.clip(alpha, 0, 1)]) * 255 + .5).astype(np.uint8), "RGBA").save(OUT / "hair.png"); Image.fromarray((normal(cv2.GaussianBlur(hi, (0, 0), .8), 2.2) * 255 + .5).astype(np.uint8)).save(OUT / "hair_n.jpg", quality=92); Image.fromarray(np.dstack([np.full((64, 64), 255, np.uint8), np.full((64, 64), 150, np.uint8), np.zeros((64, 64), np.uint8)])).save(OUT / "hair_r.jpg")
def haircut(who, seed=7):
    hm = older("hair")      # art/hair.py: which points of the scalp are hair, how thick it stands, which way it is combed
    st = STYLE[who.name]; strands(who.name); g = np.random.default_rng(seed); p, thick, tone = hm.measure(who.face); H, GH = who.head, who.GH; base = who.hat["base"] if hasattr(who, "hat") else 9.0; N = hm.vnormals(H); n = N.copy()
    for _ in range(6): n = hm.avg(n)
    n = unit(n); mid = np.array([0, (H[GH["skin_exterior"], 1].max() + who.ear[1]) / 2, who.ear[2] + .02]); F = hm.TRI; ok = GH["skin_exterior"][F].all(1) & ~GH["ears"][F].any(1); C = H[F].mean(1); pf = p[F].mean(1); low = C[:, 1].min()
    # How deep in the hair every place of the head lies, and how far outside it, metres: towards the hairline hair is cut shorter and lies closer, so that it thins out instead of ending like a cap
    sk = GH["skin_exterior"]; deep = cKDTree(H[sk & (p < .45)]).query(H)[0]; off = cKDTree(H[sk & (p > .55)]).query(H)[0]
    def lay(want, count, long, thin):
        f = g.choice(len(F), count, p=want / want.sum()); b = g.dirichlet((1, 1, 1), len(f)); R = np.einsum("nk,nkc->nc", b, H[F[f]]);
        seg = 8; L = np.zeros((len(R), seg, 3)); L[:, 0] = R; back = ease(who.ear[2] - .005, who.ear[2] - .045, R[:, 2]); down = ease(base, who.ear[1] - .045, R[:, 1]); din = (deep[F[f]] * b).sum(1); taper = 1 if thin else np.clip(.17 + din / .050, .17, 1); ln = g.uniform(*long, len(R)) * (1 if thin else (1 - .30 * down * back) * (1 - .45 * (1 - back)) * taper); flat = np.ones(len(R)) if thin else np.clip(.22 + din / .030, .22, 1); layer = g.uniform(0, 1, len(R)); wob = g.normal(0, .13, (len(R), 1)); curl = g.normal(0, .05, (len(R), 1)); free = np.array([0, .10, .22, .38, .56, .75, .92, 1.0])
        for q in range(1, seg):
            d, i = tr.query(L[:, q - 1], k=4); nn = unit(ns[i].mean(1)); v = hm.flow(L[:, q - 1] / who.S, mid / who.S); v = unit(v * [1, 1, 1] + np.stack([0 * back, -.95 * back * (.35 + .65 * q / seg), 0 * back], 1)); v = unit(v - nn * (v * nn).sum(1, keepdims=True)); sd = np.cross(nn, v); v = unit(v + sd * (wob + curl * q)); L[:, q] = L[:, q - 1] + v * (ln / (seg - 1))[:, None]
            d, i = tr.query(L[:, q], k=4); nn = unit(ns[i].mean(1)); hgt = np.einsum("nkc,nkc->nk", L[:, q][:, None] - Hs[i], ns[i]).mean(1); pressed = ease(base + .004, base - .022, L[:, q, 1]); lift = (.0004 if thin else 1) * 0 + (.0010 + (.0018 if thin else .0052) * layer * flat * (.25 + .75 * pressed)) * (.55 + .45 * np.sin(np.pi * min(q / seg * 1.1, 1))) + free[q] ** 2 * back * g.uniform(-.0005, .0045, len(R)) * pressed * flat; L[:, q] += nn * (lift - np.where(hgt < lift + .003, hgt, lift + .003))[:, None]
        L[:, 0] -= n[F[f, 0]] * .0012; d, i = tr.query(L.reshape(-1, 3), k=3); nn = unit(ns[i].mean(1)).reshape(len(R), seg, 3); t = unit(np.gradient(L, axis=1)); sd = unit(np.cross(t, nn)); roll = g.normal(0, .22, (len(R), 1, 1)); sd = unit(sd + nn * roll); wd = (g.uniform(*((.0036, .0060) if thin else (.0085, .0135)), len(R)) * (.62 + .38 * flat))[:, None] * np.array([.80, 1, 1.05, 1.05, 1.0, .95, .88, .78]); cup = nn * (wd * .10)[..., None]
        V = np.stack([L - sd * wd[..., None] / 2 - cup, L, L + sd * wd[..., None] / 2 - cup], 2).reshape(-1, 3); grid = quads(seg, 3); F2 = (grid[None] + (np.arange(len(R)) * seg * 3)[:, None, None]).reshape(-1, 3); edge = np.clip((p[F[f]].mean(1) - .55) / .45, 0, 1); kind = g.integers(6, CARDS, len(R)) if thin else np.clip(((1.02 - .72 * edge * flat - .25 * layer + g.normal(0, .12, len(R))) * CARDS).astype(int), 0, CARDS - 1); u = (kind[:, None, None] + np.array([.03, .5, .97])[None, None]) / CARDS; vv = np.linspace(.005, .985, seg)[None, :, None]; uv = np.stack(np.broadcast_arrays(u, vv), -1).reshape(-1, 2)
        dark = (.58 + .42 * layer)[:, None, None] * (.70 + .30 * np.linspace(0, 1, seg) ** .6)[None, :, None] * (1 - .32 * ease(base - .012, base + .006, L[:, :, 1]))[..., None] * np.exp(g.normal(0, .07, (len(R), 1, 1))); c = np.broadcast_to(dark, (len(R), seg, 3)).reshape(-1, 1) * np.array([1.0, .955, .84]) * (1.55 if thin else 1); soft_n = unit(np.repeat(nn, 3, axis=1).reshape(-1, 3) + .35 * np.tile(np.array([-1, 0, 1.0])[:, None], (len(R) * seg, 1)) * np.repeat(sd, 3, axis=1).reshape(-1, 3)); order = np.argsort(layer, kind="stable"); F2 = F2.reshape(len(R), -1, 3)[order].reshape(-1, 3)
        return V, F2, uv, c, soft_n
    # Roots: thickest where the hat ends, down to the last hairs of the nape. Then the last hairs themselves: short, few in a strip, below the hairline and before the ears
    tr = cKDTree(H[sk]); Hs, ns = H[sk], n[sk]; area = np.linalg.norm(np.cross(H[F[:, 1]] - H[F[:, 0]], H[F[:, 2]] - H[F[:, 0]]), axis=1)
    main = area * ok * (pf > .55) * ease(base + .034, base + .010, C[:, 1]) * ease(who.brow[2] - .012, who.brow[2] - .040, C[:, 2]); few = area * ok * ease(.020, .003, off[F].mean(1)) * ease(.012, .004, deep[F].mean(1)) * ease(who.ear[2] + .034, who.ear[2] + .012, C[:, 2]) * ease(base + .01, base - .01, C[:, 1]); out = [lay(want, count, long, thin) for want, count, long, thin in ((few, st["few"], (.006, .017), True), (main, st["count"], st["long"], False))]
    V = np.concatenate([q[0] for q in out]); F2 = np.concatenate([out[0][1], out[1][1] + len(out[0][0])]); uv, c, soft_n = (np.concatenate([q[k] for q in out]) for k in (2, 3, 4))
    print(f"   hair: {st['count']} + {st['few']} strips, {len(V)} points; lowest hair {V[:, 1].min():.3f} m, hairline of the nape {H[(p > .55) & (np.abs(H[:, 0]) < .03) & sk][:, 1].min():.3f} m"); return [scalp(who, hm, p, n), piece("hair", "hair", V, F2, uv, c, "head", soft_n)]
def scalp(who, hm, p, n):
    """The skin under the hair, with what is painted there (art/hero/skin.py): the head's own surface, a hair's breadth higher."""
    P = np.load(art / "build" / f"{who.name}_parts.npz", allow_pickle=True); f, uv, src = P["head/F"], P["head/uv"].astype(float), P["head/src"]; on = (p[src[f]].max(1) > .02) & who.GH["skin_exterior"][src[f]].all(1) & ~who.GH["ears"][src[f]].all(1); f, uv = f[on], uv[on]; key = np.c_[src[f].ravel(), np.round(uv.reshape(-1, 2) * 1e5).astype(int)]; _, at, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); s_ = src[f].ravel()[at]; q = uv.reshape(-1, 2)[at]
    grow = np.clip(p[s_], 0, 1)[:, None] * .0014; return piece("scalp", "skin", who.head[s_] + n[s_] * grow, inv.reshape(-1, 3), np.stack([q[:, 0] * .5, 1 - q[:, 1]], 1), np.ones(3), "head", n[s_])

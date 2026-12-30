"""What every spot of the clothes is made of: colour (linear), roughness, and a mark that tells the shader which weave lies there.

of(part, P, N, ao) -> colour [n, 3], rough [n], mark [n]      P: places in metres (body frame), N: directions
Marks: hoodie 0 fleece, 1 ribbed band. vest 0 orange nylon, 1 navy binding, .5 navy webbing. legs 0 twill. boot 0 leather, .5 sole, 1 laces, .75 brass.
"""
import sys; from pathlib import Path; import numpy as np
from scipy.spatial import cKDTree
here = Path(__file__).resolve().parent; sys.path[:0] = [str(here), str(here.parent / "art")]
def lin(*c): c = np.array(c, float) / 255; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def ease(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# read off the owner's picture where the light is even
OAT, OAT_DARK, ORANGE, NAVY, TWILL = lin(222, 191, 166), lin(192, 158, 129), lin(232, 95, 0), lin(33, 42, 64), lin(38, 44, 62)
def noise(P, size, seed=0, waves=24):
    P = np.asarray(P, np.float32); g = np.random.default_rng(seed); k = g.normal(size=(waves, 3)); k = (k / np.linalg.norm(k, axis=1, keepdims=True) * (2 * np.pi / size * g.uniform(.6, 1.6, waves))[:, None]).astype(np.float32); ph = g.uniform(0, 2 * np.pi, waves).astype(np.float32); out = np.zeros(len(P), np.float32)
    for q, a in zip(k, ph): out += np.cos(P @ q + a)
    return out * np.sqrt(2 / waves)
def line(P, L, step=.0008):
    """Distance to a line of points."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; t = np.arange(0, s[-1], step); Q = np.stack([np.interp(t, s, L[:, k]) for k in range(3)], 1); return cKDTree(Q).query(P)[0]
def of(n, P, N, ao): return globals()["_" + ("hoodie" if n in ("hood", "waist", "sleeveL", "sleeveR") else n)](n, P, N, ao)
def ribs(n, P):
    """Round the cuffs and the waistband: where a point lies across the ribs (whole numbers are the grooves), the way round, and how much it is ribbed."""
    if n == "waist": x, z = P[:, 0], P[:, 2] - .005; a = np.arctan2(x, z); r = np.hypot(x, z); way = np.stack([z / r, 0 * x, -x / r], 1); return a / (2 * np.pi) * 284, way, ease(1.0340, 1.0325, P[:, 1]), r
    if not n.startswith("sleeve"): return None
    from fit import J; A, B = J["arm" + n[-1]], J["fore" + n[-1]]; d = (B - A) / np.linalg.norm(B - A); q = P - A; t = q @ d; q = q - t[:, None] * d; u = np.cross(d, [0, 0, 1.]); u /= np.linalg.norm(u); v = np.cross(d, u); x, y = q @ u, q @ v; r = np.hypot(x, y) + 1e-9; way = (-y / r)[:, None] * u + (x / r)[:, None] * v; return np.arctan2(y, x) / (2 * np.pi) * 92, way, ease(.3332, .3347, t), r
SEAM = (-.008, 1.399)      # middle of the arch in depth and height, read from the side view crew/refs/sharp_side.png, his arm hanging down
def hanging(n, P):
    """Where the cloth of the sleeve's top lies when the arm hangs: turned in round the shoulder joint, the more the nearer it is to the arm."""
    from fit import J; sg = 1 if n[-1] == "L" else -1; A, B = J["arm" + n[-1]], J["fore" + n[-1]]; d = (B - A) / np.linalg.norm(B - A); much = ease(-.030, .055, (P - A) @ d); a = -sg * np.radians(24) * much; q = P - A; c, s = np.cos(a), np.sin(a); return np.stack([q[:, 0] * c - q[:, 1] * s, q[:, 0] * s + q[:, 1] * c, q[:, 2]], 1) + A
def seam(n, P):
    """Signed distance to the seam that runs over the shoulder in an arch, and the way across it."""
    Q = hanging(n, P); z, y = Q[:, 2] - SEAM[0], Q[:, 1] - SEAM[1]; k = 1.26; yy = np.maximum(y, 0); r = np.hypot(z, k * yy) + 1e-9; g = np.hypot(z, k * k * yy) / r + 1e-9; d = (r - .106) / g; w = np.stack([0 * r, k * k * yy / r / g, z / r / g], 1)      # an arch 21 cm wide and 8.4 high; its ends run straight down
    top = (r > .106) & (y > 0) & (np.abs(z) < np.abs(d)); d = np.where(top, z, d); w[top] = [0, 0, 1.]; return d, w, y      # and the short seam from its top up to the vest
def beside(n, P):
    """How far to the side of the arm a point lies: 1 on its outer side, 0 on its front and back. There the picture's front view shows no seam running across."""
    from fit import J; A, B = J["arm" + n[-1]], J["fore" + n[-1]]; d = (B - A) / np.linalg.norm(B - A); q = P - A; q = q - (q @ d)[:, None] * d; return ease(.80, .50, np.abs(q[:, 2]) / (np.linalg.norm(q, axis=1) + 1e-9))
def bump(n, P, K):
    """Knitted ribs are too fine for the sculpt; they are cut into the relief here."""
    R = ribs(n, P.astype(np.float64)) if n in ("waist", "sleeveL", "sleeveR") else None
    if R is None: return K
    if n != "waist":      # the seam is a shallow furrow between two soft ridges
        d, across, y = seam(n, P.astype(np.float64)); K = K + across.astype(np.float32) * (.62 * (d / .0013) * np.exp(-.5 * (d / .0013) ** 2 + .5) * ease(-.055, -.025, y) * beside(n, P.astype(np.float64)))[:, None].astype(np.float32); K = K / np.linalg.norm(K, axis=1, keepdims=True)
    c, way, much, r = R; s = np.sin(2 * np.pi * c); K = K - way.astype(np.float32) * (.85 * s * (np.abs(s) ** .3) * much)[:, None].astype(np.float32); return K / np.linalg.norm(K, axis=1, keepdims=True)
def _hoodie(n, P, N, ao):
    dirt = .5 + .5 * np.clip(noise(P, .09, 3) * .5, -1, 1); fleck = np.clip(noise(P, .0036, 21, 32) * .5, -1, 1) * .5 + np.clip(noise(P * [1, 1.9, 1], .0062, 22, 32) * .5, -1, 1) * .5; c = OAT * (1 - .05 * dirt + .075 * fleck - .05 * np.clip(-fleck - .35, 0, 1))[:, None]; hollow = ease(.75, .25, ao)[:, None]; c = c * (1 - .22 * hollow) + OAT_DARK * .22 * hollow; rib = np.zeros(len(P))
    if n in ("sleeveL", "sleeveR"): d, _, y = seam(n, P); c = c * (1 - (np.array([.30, .38, .46]) * (np.exp(-.5 * (d / .0009) ** 2) * ease(-.055, -.025, y) * beside(n, P))[:, None]))
    if n in ("waist", "sleeveL", "sleeveR"): q, _, rib, _ = ribs(n, P); c = c * (1 - .17 * rib * (.5 + .5 * np.cos(2 * np.pi * q)) ** 2)[:, None]
    return c, np.full(len(P), .95) - .04 * rib, rib
def armhole(V, sg, tube=.0085):
    """The middle line of the tube round an arm hole: the opening's edge seen from the side, moved out by the tube's half width."""
    k = V[:, 0] * sg > .128; q = V[k]; c = np.array([1.405, -.004]); a = np.arctan2(q[:, 1] - c[0], q[:, 2] - c[1]); r = np.hypot(q[:, 1] - c[0], q[:, 2] - c[1]); b = np.linspace(-np.pi, np.pi, 181); i = np.digitize(a, b) - 1; inner = np.array([np.percentile(r[i == j], .4) if (i == j).sum() > 20 else np.nan for j in range(180)]); m = (b[1:] + b[:-1]) / 2; g = np.isfinite(inner); inner = np.interp(m, m[g], inner[g], period=2 * np.pi); from scipy.ndimage import gaussian_filter1d as s1; inner = s1(inner, 3, mode="wrap"); L = []
    for j in range(180): e = (i == j) & (np.abs(r - inner[j]) < .0165); L.append([sg * (np.percentile(q[e, 0] * sg, 98) - .0115) if e.sum() > 5 else np.nan, c[0] + np.sin(m[j]) * (inner[j] + tube), c[1] + np.cos(m[j]) * (inner[j] + tube)])
    L = np.array(L); g = np.isfinite(L[:, 0]); L[:, 0] = s1(np.interp(m, m[g], L[g, 0], period=2 * np.pi), 3, mode="wrap"); return np.concatenate([L, L[:1]])
def lines():
    """Lines on the vest that colours and stitches follow (kept in crew/build/lines.npz)."""
    f = here / "build/lines.npz"; src = here / "build/vest_p.npz"
    if f.exists() and f.stat().st_mtime > src.stat().st_mtime: return dict(np.load(f))
    V = np.load(src)["V"].astype(np.float64); S = np.load(here / "build/straps.npz"); out = dict(armL=armhole(V, 1, .0118), armR=armhole(V, -1, .0118))
    for s, sg in (("L", 1), ("R", -1)): e = S["edge" + s]; out["neck" + s] = np.concatenate([e, np.array([[sg * .0885, 1.553, .058], [sg * .0905, 1.563, .030], [sg * .088, 1.567, -.030], [sg * .060, 1.558, -.072], [0, 1.548, -.083]])])
    np.savez(f, **out); return out
def under_hood(P, N):
    """1 where a fold of the hood lies over the vest at the collar's front ends: the gap between two folds must not show the vest's dark piping."""
    import trimesh, fast_simplification; k = np.nonzero((P[:, 1] > 1.525) & (np.abs(P[:, 0]) > .066) & (np.abs(P[:, 0]) < .128) & (P[:, 2] > -.020) & (P[:, 2] < .088))[0]; out = np.zeros(len(P))
    if not len(k): return out
    d = np.load(here / "build/hood_fit.npz"); v, f = fast_simplification.simplify(d["V"], d["F"], target_count=120000); ray = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(v.astype(np.float64), f, process=False)); Q = P[k].astype(np.float64); sg = np.sign(Q[:, 0]); n = 0
    for w in ((0, 1, 0), (.35, .9, .2), (.7, .6, .35), (.2, .75, .6)):
        D = np.stack([sg * w[0], np.full(len(Q), w[1]), np.full(len(Q), w[2])], 1); D /= np.linalg.norm(D, axis=1, keepdims=True); loc, ri, _ = ray.intersects_location(Q + D * .0005, D, multiple_hits=False); hit = np.zeros(len(Q)); hit[ri] = np.linalg.norm(loc - Q[ri], axis=1) < .045; n = n + hit
    out[k] = np.clip((n - 1.5) / 1.0, 0, 1); return out
def band(P):
    """Half the width of the navy edge round the arm holes, measured round the middle of its tube: broad over the shoulder and behind, a little narrower in front (crew/refs/sharp_side.png)."""
    return .0262 + .0035 * ease(1.46, 1.53, P[:, 1])      # as wide in front as behind: crew/refs/sharp_front.png
def _vest(n, P, N, ao):
    L = lines(); q = np.full(len(P), 1.0); arm = np.minimum(line(P, L["armL"]), line(P, L["armR"])); neck = np.minimum(line(P, L["neckL"]), line(P, L["neckR"])); zip_ = np.where((P[:, 2] > .05) & (P[:, 1] < 1.405), np.abs(P[:, 0]), 1.0); e = .0004; wide = band(P); navy = np.maximum.reduce([ease(wide + e, wide - e, arm), ease(.0162 + e, .0162 - e, neck), ease(.0178 + e, .0178 - e, zip_)])
    # the lining: what looks toward the man is dark navy cloth
    ax = np.stack([P[:, 0], 0 * P[:, 0], P[:, 2] - .02], 1); up = P[:, 1] > 1.47; ax[up, 1] = (P[up, 1] - 1.47) * 1.6 + .02; ax /= np.linalg.norm(ax, axis=1, keepdims=True) + 1e-9; inside = ease(-.05, -.30, (N * ax).sum(1)) * (arm > wide - .002) * (neck > .017); navy = np.maximum.reduce([navy, inside, ease(1.1310, 1.1295, P[:, 1])])
    fade = 1 - .07 * np.clip(noise(P, .12, 5) * .5, -1, 1) - .05 * np.clip(noise(P, .02, 6) * .5, -1, 1); c = ORANGE * fade[:, None]; hollow = ease(.8, .3, ao)[:, None]; c = c * (1 - hollow * np.array([.18, .30, .35])); c = c * (1 - navy[:, None]) + NAVY * (.96 + .08 * np.clip(noise(P, .03, 7), -1, 1))[:, None] * navy[:, None]; h = under_hood(P, N)[:, None]; c = c * (1 - h) + OAT * .80 * h; return c, .76 + .06 * navy, navy
def _pack(n, P, N, ao):
    from fit import raw, pack_units, PACK
    V, _ = raw("pack"); half = (V.max(0) - V.min(0)) / 2; X = pack_units(P); r = .30; hx, hy = .745, .925; dx, dy = np.abs(X[:, 0]) - (hx - r), np.abs(X[:, 1]) - (hy - r); edge = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) - r; e = .004; s = (X[:, 2] + half[2]) / (2 * half[2])      # s: 0 at his back, 1 at the outer panel
    # a broad navy band runs round the side next to the vest, the outer shell is orange, as in the side view; two navy strips on the panel
    b0 = .565 - .0100 / (2 * half[2] * PACK["t"]); band = ease(b0 + .005, b0 - .005, s) * ease(-.16, -.13, edge); strip = np.maximum(ease(.098 + e, .098 - e, np.abs(X[:, 0] + .385)), ease(.098 + e, .098 - e, np.abs(X[:, 0] - .395))) * ease(.765 + e, .765 - e, np.abs(X[:, 1] + .02)) * (s > .87); navy = np.maximum(band, strip); fade = 1 - .06 * np.clip(noise(P, .11, 8) * .5, -1, 1); c = ORANGE * fade[:, None]; hollow = ease(.8, .3, ao)[:, None]; c = c * (1 - hollow * np.array([.16, .26, .30])); c = c * (1 - navy[:, None]) + NAVY * navy[:, None]; return c, .76 + .06 * navy, np.where(strip > .5, .5, navy)
def _trousers(n, P, N, ao):
    c = TWILL * (1 + .10 * np.clip(noise(P, .06, 11) * .5, -1, 1) + .10 * ease(.35, .9, ao))[:, None]; return c, np.full(len(P), .86), np.zeros(len(P))
def _boot(n, P, N, ao):
    from fit import FLOOR; z = P[:, 2]; edge = np.interp(z, [-.095, -.050, .020, .080, .130, .175, .218], [.0368, .0360, .0338, .0292, .0300, .0330, .0360]) + FLOOR; sole = ease(edge + .0005, edge - .0005, P[:, 1]); c = lin(176, 108, 48) * (1 + .14 * np.clip(noise(P, .03, 12) * .5, -1, 1))[:, None]; c = c * (1 - .35 * ease(.8, .3, ao))[:, None]; c = c * (1 - sole[:, None]) + lin(178, 157, 124) * sole[:, None]; return c, .52 + .3 * sole, .5 * sole

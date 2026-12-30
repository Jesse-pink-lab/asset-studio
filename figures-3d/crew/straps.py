"""Everything that is strapped, sewn or hung on the vest: webbing, keepers, tabs, hem band, belt, stitches, zip, and where rings, buckles, hook, radio, eyelets and badges sit.

python crew/straps.py      -> crew/build/vest_p.npz, waist_p.npz (pressed in under the webbing), crew/build/straps.npz (pieces), crew/build/places.json (where the hard parts go)
All heights and widths are read from the owner's front picture (0.508 mm to a pixel of the sevenfold enlargement) and side picture.
"""
import json, sys; from pathlib import Path; import numpy as np, trimesh, fast_simplification
from scipy.ndimage import gaussian_filter1d as soft1
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
from fit import fy, sy, sz, TOP, K
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-15)
def ease(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
px = lambda p: (p - 610) / K          # across the front picture, from the zip; to the right of the picture is his left (+X)
BZ = .030                             # the middle of the belt in depth
ZC = .020                             # the middle of the trunk in depth
# ---------------------------------------------------------------- the lines the webbing follows
def chest_y(phi):
    """Height of the chest strap's middle line at an angle from the front: it drops toward the sides and rises a little again behind."""
    a = np.abs(phi); return 1.2875 - .0250 * ease(np.radians(18), np.radians(85), a) + .010 * ease(np.radians(110), np.radians(170), a)
CHEST_H, HEM_Y, HEM_H, BELT_Y, BELT_H, UP_W = .0440, 1.1430, .0340, 1.0670, .0470, .0400
def up_x(y): return np.interp(y, [1.03, 1.13, 1.22, 1.34, 1.42], [.0800, .0820, .0843, .0880, .0905])
class Skin:
    """A garment's outside, asked from in front or from the middle outward."""
    def __init__(s, V, F, most=160000):
        if len(F) > most: V, F = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=most); V, F = V.astype(np.float64), F.astype(np.int64)
        s.V, s.F = V, F; s.ray = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(V, F, process=False)); s.fn = unit(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))
    def cast(s, o, d):
        """First hit: distance (nan if none) and triangle."""
        o, d = np.broadcast_arrays(np.asarray(o, float), np.asarray(d, float)); o, d = o.reshape(-1, 3).copy(), unit(d.reshape(-1, 3)); loc, ri, ti = s.ray.intersects_location(o, d, multiple_hits=False); t = np.full(len(o), np.nan); f = np.full(len(o), -1); t[ri] = ((loc - o[ri]) * d[ri]).sum(1); f[ri] = ti; return t, f
    def front(s, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); t, f = s.cast(np.stack([x.ravel(), y.ravel(), np.full(x.size, 1.0)], 1), [0, 0, -1.]); return (1 - t).reshape(x.shape)
    def out(s, phi, y):
        """How far the garment reaches from the middle line at an angle and height."""
        phi, y = np.broadcast_arrays(np.asarray(phi, float), np.asarray(y, float)); d = np.stack([np.sin(phi.ravel()), np.zeros(phi.size), np.cos(phi.ravel())], 1); o = np.array([0, 0, ZC]) + np.stack([0 * y.ravel(), y.ravel(), 0 * y.ravel()], 1) + d * .6; t, f = s.cast(o, -d); return (.6 - t).reshape(phi.shape)
def nanfix(a):
    i = np.arange(len(a)); g = np.isfinite(a); return np.interp(i, i[g], a[g])
def taut(r, phi, closed):
    """A strap bridges hollows: the line round the outside is replaced by the tightest band round it."""
    x, z = r * np.sin(phi), r * np.cos(phi)
    if not closed: return np.maximum(r, soft1(r, 6))
    from scipy.spatial import ConvexHull
    h = ConvexHull(np.stack([x, z], 1)).vertices; h = h[np.argsort(np.arctan2(x[h], z[h]))]; hx, hz = np.r_[x[h], x[h[0]]], np.r_[z[h], z[h[0]]]; out = np.empty(len(r))
    for i, p in enumerate(phi):
        d = np.array([np.sin(p), np.cos(p)]); a = np.stack([hx[:-1], hz[:-1]], 1); b = np.stack([hx[1:], hz[1:]], 1); e = b - a; den = d[0] * e[:, 1] - d[1] * e[:, 0]; t = np.where(np.abs(den) > 1e-12, (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / np.where(np.abs(den) > 1e-12, den, 1), -1); u = np.where(np.abs(den) > 1e-12, (a[:, 0] * d[1] - a[:, 1] * d[0]) / np.where(np.abs(den) > 1e-12, den, 1), -1); ok = (t > 0) & (u > -1e-6) & (u < 1 + 1e-6); out[i] = t[ok].max() if ok.any() else r[i]
    return np.maximum(out, r)
# ---------------------------------------------------------------- strips of webbing
def strip(P, side, up, wide, thick, closed=False, n=4, edge=.10, u0=0.0):
    """A woven band along P with rounded edges. Returns points, faces, coordinates in metres (along, across), and for every point (across -1..1, face 1 top -1 bottom)."""
    from art_kit import ribbon
    return ribbon(P, side, up, wide, thick, 1.0, closed=closed, edge=edge, n=n, u0=u0)
def rows(P, side, up, wide, thick, closed, inset=.0042, pitch=.0050, ends=None):
    """Stitches along both edges of a band (and across its ends): place, direction, up."""
    out = []
    def run(Q, U):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; n = max(int(s[-1] / pitch), 1); t = (np.arange(n) + .5) * s[-1] / n; at = np.stack([np.interp(t, s, Q[:, k]) for k in range(3)], 1); w = np.stack([np.interp(t, s, U[:, k]) for k in range(3)], 1); h = np.stack([np.interp(t + .0006, s, Q[:, k]) - np.interp(t - .0006, s, Q[:, k]) for k in range(3)], 1); out.append((at, unit(h), unit(w)))
    Q = P if not closed else np.concatenate([P, P[:1]]); S, U = (side, up) if not closed else (np.concatenate([side, side[:1]]), np.concatenate([up, up[:1]])); wide = np.broadcast_to(wide, len(P)); wide = wide if not closed else np.r_[wide, wide[:1]]
    for sg in (-1, 1): run(Q + S * (sg * (wide / 2 - inset))[:, None] + U * (thick / 2 + .0001), U)
    for i in ([] if ends is None else ends):
        k = 0 if i == 0 else -1; step = 1 if i == 0 else -2; d = unit(Q[step] - Q[k]); c = Q[k] + d * .0045; w = wide[k] / 2 - inset; ln = np.linspace(-w, w, 12)[:, None]; run(c + S[k] * ln + U[k] * (thick / 2 + .0001), np.repeat(U[k][None], 12, 0))
    return tuple(np.concatenate(q) for q in zip(*out))
class Sheet:
    """Collects pieces of one stuff."""
    def __init__(s): s.p = {}; s.st = {}
    def add(s, stuff, V, F, uv, ride, lay=0):
        """ride: which garment it goes with (vest or waist)."""
        s.p.setdefault((stuff, ride), []).append((V, F, uv))
    def sew(s, colour, ride, st): s.st.setdefault((colour, ride), []).append(st)
def eyelets(put):
    UPV = np.array([0, 1., 0]); hd = np.load(here / "build/hood_fit.npz"); H = Skin(hd["V"].astype(np.float64), hd["F"].astype(np.int64))
    for n, sg in (("eyelet_left", 1), ("eyelet_right", -1)): x, y = sg * .0350, fy(884); e = .006; z = H.front(x, y); nx, ny = (H.front(x + e, y) - H.front(x - e, y)) / (2 * e), (H.front(x, y + e) - H.front(x, y - e)) / (2 * e); o = unit(np.array([-nx, -ny, 1.]) * [.7, .7, 1]); r_ = unit(np.cross(UPV, o)); put(n, np.array([x, y, z]) + o * .0002, r_, np.cross(o, r_), o)
def build():
    d = np.load(here / "build/vest_fit.npz"); V, F = d["V"].astype(np.float64), d["F"].astype(np.int64); w = np.load(here / "build/waist_fit.npz"); WV, WF = w["V"].astype(np.float64), w["F"].astype(np.int64); S = Skin(V, F)
    # ---- 0. The navy tube round the arm holes is a finger thick in the owner's picture, half as much again as in the sculpt.
    from colours import armhole, band, cKDTree
    for sg in (1, -1):
        L = armhole(V, sg); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; t = np.arange(0, s_[-1], .0008); Q = np.stack([np.interp(t, s_, L[:, k]) for k in range(3)], 1); dd, j = cKDTree(Q).query(V, distance_upper_bound=.034); m = np.isfinite(dd); u = unit(V[m] - Q[j[m]]); wd = band(V[m]); V[m] += u * (.0072 * ease(wd + .0020, wd - .0090, dd[m]))[:, None]
    S = Skin(V, F)
    # ---- 1. The webbing presses the padding in. Only the outside of the vest gives way.
    phi = np.arctan2(V[:, 0], V[:, 2] - ZC); r = np.hypot(V[:, 0], V[:, 2] - ZC); g = np.linspace(-np.pi, np.pi, 721); yy = np.linspace(1.12, 1.45, 100); R = S.out(*np.meshgrid(g, yy)); R = np.where(np.isfinite(R), R, 0); from scipy.interpolate import RegularGridInterpolator as RG
    outer = RG((yy, g), R, bounds_error=False, fill_value=0)(np.stack([np.clip(V[:, 1], yy[0], yy[-1]), phi], 1)); shell = ease(.024, .010, outer - r)      # 1 on the outside, 0 on the lining
    press = .0058 * ease(CHEST_H / 2 + .020, CHEST_H / 2 - .002, np.abs(V[:, 1] - chest_y(phi))) + .0030 * ease(HEM_H / 2 + .012, HEM_H / 2 - .002, np.abs(V[:, 1] - HEM_Y))
    fr = ease(.02, .06, V[:, 2] - ZC); press = np.maximum(press, .0030 * fr * ease(UP_W / 2 + .010, UP_W / 2 - .002, np.abs(np.abs(V[:, 0]) - up_x(V[:, 1]))) * ease(1.432, 1.415, V[:, 1]))
    k = (1 - press * shell / np.maximum(r, .02))[:, None]; V[:, [0, 2]] = np.array([0, ZC]) + (V[:, [0, 2]] - np.array([0, ZC])) * k; np.savez(here / "build/vest_p.npz", V=V.astype(np.float32), F=F.astype(np.int32)); S = Skin(V, F)
    # inside the vest the hoodie lies against its lining; it comes out only below the hem
    wr = np.hypot(WV[:, 0], WV[:, 2] - ZC); wp = np.arctan2(WV[:, 0], WV[:, 2] - ZC); gp = np.linspace(-np.pi, np.pi, 361); rim = np.nanmin(np.stack([nanfix(S.out(gp, q)) for q in (1.134, 1.144, 1.154)]), 0); rim = soft1(rim, 4, mode="wrap"); lim = np.interp(wp, gp, rim) - .0105 + np.clip(1.1275 - WV[:, 1], 0, None) * 1.6; k = np.minimum(1, lim / np.maximum(wr, 1e-6)); WV[:, 0] *= k; WV[:, 2] = ZC + (WV[:, 2] - ZC) * k
    # the belt draws the hoodie in
    wr = np.hypot(WV[:, 0], WV[:, 2] - BZ); wp = np.arctan2(WV[:, 0], WV[:, 2] - BZ); q = np.abs(WV[:, 1] - BELT_Y); rel = ease(BELT_H / 2 + .030, BELT_H / 2 - .004, q); lim = .1450 * .1225 / np.sqrt((.1225 * np.sin(wp)) ** 2 + (.1450 * np.cos(wp)) ** 2); tgt = np.minimum(wr, lim); hang = WV[:, 1] < BELT_Y - BELT_H / 2; k = (1 - rel) + rel * tgt / np.maximum(wr, 1e-6); WV[:, 0] *= k; WV[:, 2] = BZ + (WV[:, 2] - BZ) * k; np.savez(here / "build/waist_p.npz", V=WV.astype(np.float32), F=WF.astype(np.int32)); B = Skin(WV, WF)
    A = Sheet(); at = {}; UPV = np.array([0, 1., 0])
    def ringband(sk, ys, h, thick, lift, lo=-np.pi, hi=np.pi, n=300, closed=True, tight=True, zc=ZC):
        """A band round the trunk that lies on the garment with both of its edges."""
        ph = np.linspace(lo, hi, n, endpoint=not closed); y = ys(ph); e = []
        for s_ in (-1, 1):
            rr = nanfix(np.nanmax(np.stack([sk.out(ph, y + s_ * h * q) for q in (.22, .40)]), 0)); rr = taut(rr, ph, closed) if tight else rr
            for _ in range(3): rr = np.maximum(soft1(rr, 3.0, mode="wrap" if closed else "nearest"), rr - .0012)
            e.append(np.stack([(rr + lift) * np.sin(ph), y + s_ * h / 2, zc + (rr + lift) * np.cos(ph)], 1))
        P = (e[0] + e[1]) / 2; side = unit(e[1] - e[0]); t = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else unit(np.gradient(P, axis=0)); up = unit(np.cross(t, side)); up *= np.sign((up * (P - [0, 0, zc]) * [1, 0, 1]).sum(1))[:, None]; return ph, P, side, up
    # ---- 2. Hem band, open at the zip
    ph, P, side, up = ringband(S, lambda p: np.full_like(p, HEM_Y), HEM_H, .0024, .0014, np.radians(7.2), np.radians(352.8), 320, closed=False); a = strip(P, side, up, HEM_H, .0024); A.add("webbing", *a[:3], "vest"); A.sew("tan", "vest", rows(P, side, up, HEM_H, .0024, False, ends=(0, 1)))
    # ---- 3. Upright straps: from under the tabs down over vest, chest strap line, hem, gap and belt
    zb = B.front
    def column(sg, y0, y1, n, lift, half=UP_W / 2, ride=None):
        """A strip running down the front; lift is a function of height."""
        y = np.linspace(y0, y1, n); x = sg * up_x(y); c = np.stack([S.front(x + o * half, y) for o in (-.75, -.35, 0, .35, .75)]); wz = np.stack([zb(x + o * half, y) for o in (-.75, 0, .75)]); tilt = soft1(np.where(y > HEM_Y - HEM_H / 2, np.nan_to_num(c[4] - c[0]), np.nan_to_num(wz[2] - wz[0])) / (1.5 * half), 5)
        # the strap leans with the chest: its middle lies as low as it can without its plane cutting into the cloth anywhere across its width
        flat = lambda q, os: np.nan_to_num(q - np.array(os)[:, None] * half * tilt * .9, nan=0).max(0); z = np.where(y > HEM_Y - HEM_H / 2 + .001, flat(c, (-.75, -.35, 0, .35, .75)), flat(wz, (-.75, 0, .75))); return y, x, z, tilt
    def taut_down(y, z, lift):
        """Pulled straight between the points where it touches."""
        from scipy.spatial import ConvexHull
        zz = z + lift; pts = np.stack([y, zz], 1); h = ConvexHull(np.r_[pts, [[y.max() + .01, 0], [y.min() - .01, 0]]]).vertices; h = h[h < len(y)]; h = h[np.argsort(y[h])]; o = np.argsort(y); hull = np.interp(y, y[h], zz[h]); return np.maximum(.38 * hull + .62 * zz, zz)
    ups = {}
    for sg in (1, -1):
        y, x, z, tl = column(sg, fy(1139) + .0030 if sg > 0 else 1.395, BELT_Y + BELT_H / 2 - .014, 150, 0); lift = .0014 + .0030 * ease(HEM_Y + HEM_H / 2 + .006, HEM_Y + HEM_H / 2 - .002, y) * ease(HEM_Y - HEM_H / 2 - .022, HEM_Y - HEM_H / 2, y); over = ease(BELT_Y + BELT_H / 2 + .012, BELT_Y + BELT_H / 2 + .001, y); belt_z = BZ + .1225 * np.sqrt(np.clip(1 - (x / .1450) ** 2, 0, 1)) + .0001; z = taut_down(y, z, lift); z = z * (1 - over) + belt_z * over;      # its end goes in behind the belt
        z = soft1(z, 1.6); P = np.stack([x, y, z], 1); side = unit(np.stack([np.ones_like(x), 0 * x, tl * .9], 1)); t = unit(np.gradient(P, axis=0)); up = unit(np.cross(side, t)); up *= np.sign(up[:, 2])[:, None]; side = unit(np.cross(t, up)); side *= np.sign(side[:, 0])[:, None]; a = strip(P, side, up, UP_W, .0022); A.add("webbing", *a[:3], "vest"); A.sew("tan", "vest", rows(P, side, up, UP_W, .0022, False)); ups[sg] = (y, P, side, up)
    def on_strap(sg, y):
        """Place and directions on an upright strap at a height."""
        Y, P, sd, u = ups[sg]; o = np.argsort(Y); f = lambda q: np.array([np.interp(y, Y[o], q[o, k]) for k in range(3)]); return f(P), unit(f(sd)), unit(f(u))
    # ---- 4. Chest strap over the upright ones, closed behind the pack
    bump = lambda p: .0038 * sum(ease(UP_W / 2 + .012, UP_W / 2 - .001, np.abs(.158 * np.sin(p) - sg * .0868)) * (np.cos(p) > 0) for sg in (1, -1))
    ph, P, side, up = ringband(S, chest_y, CHEST_H, .0024, .0016, n=420); P = P + up * bump(ph)[:, None]; a = strip(P, side, up, CHEST_H, .0024, closed=True); A.add("webbing", *a[:3], "vest"); A.sew("tan", "vest", rows(P, side, up, CHEST_H, .0024, True)); chest = (ph, P, side, up)
    def on_ring(R_, p):
        ph, P, sd, u = R_; f = lambda q: np.array([np.interp(p, ph, q[:, k]) for k in range(3)]); return f(P), unit(f(sd)), unit(f(u))
    # ---- 5. Keepers: a stitched patch of lighter webbing over each crossing
    for sg in (1, -1):
        y = np.linspace(1.3155, 1.2560, 34); b = np.array([on_strap(sg, q)[0] for q in y]); su = np.array([on_strap(sg, q)[2] for q in y]); sd = np.array([on_strap(sg, q)[1] for q in y]); yc = chest_y(np.arcsin(.55)); from scipy.spatial import cKDTree; C = chest[1] + chest[3] * .0024; tc = cKDTree(C); hit, j = tc.query(b, k=6); hc = ((C[j] - b[:, None]) * su[:, None]).sum(2).max(1); over = ease(CHEST_H / 2 + .0045, CHEST_H / 2 - .0005, np.linalg.norm(C[j[:, 0]] - b - su * hc[:, None], axis=1)); e_ = np.minimum(np.arange(len(y)), np.arange(len(y))[::-1]) * abs(y[1] - y[0]); lift = .0023 + np.maximum(hc + .0006 - .0023, 0) * over * ease(.0, .006, e_)      # sewn down on the strap at both ends, lifted only where the chest strap runs under it
        P = b + su * soft1(lift, 1.0)[:, None]; t = unit(np.gradient(P, axis=0)); up = unit(np.cross(sd, t)); up *= np.sign(up[:, 2])[:, None]; a = strip(P, sd, up, UP_W + .0022, .0020); A.add("webbing_light", *a[:3], "vest"); A.sew("tan", "vest", rows(P, sd, up, UP_W + .0022, .0020, False, inset=.0036, ends=(0, 1)))
    # ---- 6. Reflective tabs with the pale patch between them, on both sides of the chest
    def across(sk, x0, x1, y, h, thick, lift, n=16):
        x = np.linspace(x0, x1, n); z = np.nanmax(np.stack([sk.front(x, y + o * h) for o in (-.4, 0, .4)]), 0); z = np.maximum(soft1(z, 3), z) + lift + thick / 2; zt = soft1(sk.front(x, y + h * .4) - sk.front(x, y - h * .4), 4) / (.8 * h); P = np.stack([x, np.full(n, y), z], 1); side = unit(np.stack([0 * x, np.ones(n), zt], 1)); t = unit(np.gradient(P, axis=0)); up = unit(np.cross(t, side)); up *= np.sign(up[:, 2])[:, None]; return P, side, up
    y1, y2 = fy(1028), fy(1097)
    for sg in (1, -1):
        P, sd, u = across(S, sg * px(735), sg * px(797), (y1 + y2) / 2, .0270, .0012, .0002); a = strip(P, sd, u, .0270, .0012); A.add("beige", *a[:3], "vest"); A.sew("tan", "vest", rows(P, sd, u, .0270, .0012, False, inset=.0026))
        for x0, x1, y, h in ((725, 812, y1, .0175), (708, 815, y2, .0185)): P, sd, u = across(S, sg * px(x0), sg * px(x1), y, h, .0034, .0008); a = strip(P, sd, u, h, .0040, edge=.42); A.add("reflective", *a[:3], "vest"); A.sew("grey", "vest", rows(P, sd, u, h, .0034, False, inset=.0024, pitch=.0030, ends=(0, 1)))
    # ---- 7. Loops that hold the D-rings, and the rings
    def loop(sg, y, wide, name, colour="webbing"):
        c, sd, u = on_strap(sg, y); dn = unit(np.cross(sd, u)); dn *= -np.sign(dn[1]); a_ = np.radians(np.linspace(-20, 200, 15)); R_ = .0052; hub = c + u * (.0030 + .0030); Q = [hub + u * (R_ * np.sin(a)) * .95 + dn * (R_ * np.cos(a)) for a in a_]; tail0 = [Q[-1] - dn * .0140 - u * .0024, Q[-1] - dn * .0070 - u * .0016]; P = np.array([*tail0, *Q[::-1]][::-1]); P = np.array([*Q, Q[-1] - dn * .0060 - u * .0012, Q[-1] - dn * .0150 - u * .0030]); t = unit(np.gradient(P, axis=0)); up = unit(np.cross(t, np.repeat(sd[None], len(P), 0))); up *= np.sign((up * (P - hub)).sum(1).mean()); a = strip(P, np.repeat(sd[None], len(P), 0), up, wide, .0019); A.add(colour, *a[:3], "vest"); A.sew("tan", "vest", rows(P[-3:], np.repeat(sd[None], 3, 0), up[-3:], wide, .0019, False, inset=.0032, ends=(1,))); at[name] = dict(p=hub.tolist(), right=sd.tolist(), up=(-dn).tolist(), out=u.tolist())
    c, sd, u = on_strap(1, fy(1139) + .0010); dn = unit(np.cross(sd, u)); dn *= -np.sign(dn[1]); at["ring_chest"] = dict(p=(c + u * .0055).tolist(), right=sd.tolist(), up=(-dn).tolist(), out=u.tolist())      # this one hangs from a brass roller, not from a loop
    loop(1, fy(1506), .0315, "ring_left"); loop(-1, fy(1506), .0315, "ring_right")
    # ---- 8. Belt, its small parts, and the straps' ends that hold it
    be = lambda p: .1450 * .1225 / np.sqrt((.1225 * np.sin(p)) ** 2 + (.1450 * np.cos(p)) ** 2)
    ph = np.linspace(-np.pi, np.pi, 360, endpoint=False); rr = np.maximum(nanfix(np.nanmax(np.stack([B.out(ph, BELT_Y + o * BELT_H) for o in (-.4, 0, .4)]), 0)) * 0 + be(ph), be(ph)) + .0030; P = np.stack([rr * np.sin(ph), np.full_like(ph, BELT_Y), BZ + rr * np.cos(ph)], 1); side = np.repeat(UPV[None], len(ph), 0); t = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)); up = unit(np.cross(t, side)); up *= np.sign((up * (P - [0, BELT_Y, BZ])).sum(1))[:, None]; a = strip(P, side, up, BELT_H, .0034, closed=True); A.add("webbing", *a[:3], "waist"); A.sew("tan", "waist", rows(P, side, up, BELT_H, .0034, True)); belt = (ph, P, side, up)
    for p0, wd in zip(np.radians([146, 180, 214, 36, -36]), (.0260, .0260, .0260, .0215, .0215)):      # stitched keepers behind; in front the loops under the upright straps
        q = [on_ring(belt, (p0 + np.pi) % (2 * np.pi) - np.pi)]; c, sd, u = q[0]; h = np.linspace(-BELT_H / 2 - .003, BELT_H / 2 + .003, 13); P = c + sd * h[:, None] + u * (.0032 - .0034 * ease(BELT_H / 2 - .001, BELT_H / 2 + .003, np.abs(h)))[:, None]; tt = unit(np.cross(sd, u)); t = unit(np.gradient(P, axis=0)); up = unit(np.cross(t, np.repeat(tt[None], 13, 0))); up *= np.sign((up @ u))[:, None]; a = strip(P, np.repeat(tt[None], 13, 0), up, wd, .0020); A.add("webbing_light", *a[:3], "waist"); A.sew("tan", "waist", rows(P, np.repeat(tt[None], 13, 0), up, wd, .0020, False, inset=.0032))
    put = lambda n, c, right, up_, out: at.__setitem__(n, dict(p=np.asarray(c).tolist(), right=np.asarray(right).tolist(), up=np.asarray(up_).tolist(), out=np.asarray(out).tolist()))
    c, sd, u = on_ring(chest, .008); put("buckle_chest", c + u * .0052, unit(np.cross(sd, u)), sd, u); c, sd, u = on_ring(belt, np.arcsin(.010 / .1450)); put("buckle_belt", c + u * .0058, unit(np.cross(sd, u)), sd, u)
    def wrap(name, bar, sg, wide, rod, ride, behind, reach=.0165):
        """The strap's end goes over a bar of the buckle and back behind it. bar: where that bar stands across the buckle (metres), sg: the side the strap comes from, behind: how far the strap lies behind the bar."""
        q = at[name]; c0, r_, u_, o_ = (np.array(q[k]) for k in ("p", "right", "up", "out")); top = rod / 2 + .0012; pts = np.array([(sg * reach, -behind + .0024), (sg * .0120, -behind + .0027), (sg * .0082, -behind + .0040), (sg * .0056, -.0012), (sg * .0036, top - .0016), (0, top), (-sg * .0034, top - .0016), (-sg * .0046, -.0010), (-sg * .0052, -behind + .0012)]); s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]; t = np.linspace(0, s_[-1], 34); xz = np.stack([soft1(np.interp(t, s_, pts[:, k]), 1.4, mode="nearest") for k in (0, 1)], 1); P = c0 + r_ * (bar + xz[:, :1]) + o_ * xz[:, 1:]; side = np.repeat(u_[None], len(P), 0); tt = unit(np.gradient(P, axis=0)); up = unit(np.cross(tt, side)); up *= np.sign(up[0] @ o_); a = strip(P, side, up, wide, .0021); A.add("webbing", *a[:3], ride); A.sew("tan", ride, rows(P[:9], side[:9], up[:9], wide, .0021, False, inset=.0036, ends=(0,)))
    wrap("buckle_chest", .0365 - .0027, 1, .0395, .0054, "vest", .0052); wrap("buckle_chest", -(.0365 - .0027), -1, .0395, .0054, "vest", .0052); wrap("buckle_belt", -(.035 - .0028), -1, .0420, .0056, "waist", .0058); wrap("buckle_belt", .026, 1, .0420, .0056, "waist", .0058, .0125)
    for p in (np.arcsin(-.0415 / .1450), np.arcsin(-.0440 / .1450)):      # two rows of stitches where the belt's end is sewn back
        c, sd, u = on_ring(belt, p); h = (np.arange(12) - 5.5) * .0034; A.sew("tan", "waist", (c + sd * h[:, None] + u * .0018, np.repeat(sd[None], 12, 0), np.repeat(u[None], 12, 0)))
    for n, sg in (("hip_left", 1), ("hip_right", -1)): c, sd, u = on_ring(belt, sg * np.radians(84)); le = np.radians(15); put(n, c + u * .0075 + sd * .001, unit(np.cross(sd, u)), np.cos(le) * sd - np.sin(le) * u, np.cos(le) * u + np.sin(le) * sd)      # leaning, the lower end away from him
    c, sd, u = on_ring(belt, -np.arcsin(.1190 / .1500)); r_ = unit(np.cross(sd, u)); le = np.radians(15); put("hook", c + sd * (fy(1742) - BELT_Y) + u * .0068, np.cos(le) * r_ - np.sin(le) * sd, np.cos(le) * sd + np.sin(le) * r_, u)
    # ---- 9. Radio: clipped to the upright strap on his right chest, leaning like the chest does
    y, x, z, tl = column(-1, 1.44, 1.36, 20, 0); rx = px(416); ry = fy(1122); zz = np.array([S.front(rx + o, ry + q) for o in (-.02, 0, .02) for q in (-.03, 0, .03)]); lean = (S.front(rx, ry + .035) - S.front(rx, ry - .035)) / .07; turn = (S.front(rx + .025, ry) - S.front(rx - .025, ry)) / .05; out = unit(np.array([.11, np.tan(np.radians(20.7)), 1.])); upv = unit(UPV - out * out[1]); rol = np.radians(5.5); right = np.cross(upv, out); up2, right2 = upv * np.cos(rol) - right * np.sin(rol), right * np.cos(rol) + upv * np.sin(rol); put("radio", np.array([rx, ry, np.nanmean(zz)]) + out * .0225, right2, up2, out)
    # ---- 10. Zip: teeth from the bottom to the slider, then along both edges of the V
    y = np.linspace(1.1275, fy(1165), 240); z = np.nanmax(np.stack([S.front(o, y) for o in (-.004, .0005, .004)]), 0); z = soft1(nanfix(z), 7) + .0010; path = np.stack([0 * y, y, z], 1); teeth = []
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; n = int(s[-1] / .00215); t = (np.arange(n) + .5) * s[-1] / n; Q = np.stack([np.interp(t, s, path[:, k]) for k in range(3)], 1); D = unit(np.gradient(Q, axis=0)); teeth.append((Q + np.array([1., 0, 0]) * (.00075 * np.where(np.arange(n) % 2, 1, -1))[:, None], np.repeat([[1., 0, 0]], n, 0), D)); put("slider", path[-1] + [0, .004, .0016], [1, 0, 0], unit(D[-1]), unit(np.cross([1., 0, 0], D[-1]))); put("stop", path[0] + [0, .0045, .0008], [1, 0, 0], unit(D[0]), unit(np.cross([1., 0, 0], D[0])))
    edges = {}
    for sg in (1, -1):
        yv = np.linspace(fy(1150), 1.540, 94); xs = np.linspace(0, .12, 481); E = []
        for q in yv: h = S.front(sg * xs, q); near = np.isfinite(h) & (h > np.interp(q, [1.40, 1.46, 1.53], [.125, .085, .035])); E.append(xs[np.argmax(near)] if near.any() else np.nan)
        xe = soft1(nanfix(np.array(E)), 3) + .0032; ze = soft1(nanfix(S.front(sg * xe, yv)), 3); Q = np.stack([sg * xe, yv, ze], 1); edges[sg] = Q; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; n = int(s[-1] / .0035); t = (np.arange(n) + .5) * s[-1] / n; q = np.stack([np.interp(t, s, Q[:, k]) for k in range(3)], 1); d_ = unit(np.gradient(q, axis=0)); o = unit(np.cross(d_, np.array([0, 0, 1.]))); teeth.append((q + [0, 0, .0009], o, d_))
    # ---- 11. Eyelets on the hood's edges (cords hang from them), badges on the sleeves
    eyelets(put)
    out = {}
    for (stuff, ride), ps in A.p.items(): o = np.cumsum([0] + [len(q[0]) for q in ps]); out[f"{stuff}@{ride}/V"] = np.concatenate([q[0] for q in ps]); out[f"{stuff}@{ride}/F"] = np.concatenate([q[1] + k for q, k in zip(ps, o)]); out[f"{stuff}@{ride}/uv"] = np.concatenate([q[2] for q in ps])
    for (colour, ride), ps in A.st.items(): out[f"thread_{colour}@{ride}/P"], out[f"thread_{colour}@{ride}/D"], out[f"thread_{colour}@{ride}/U"] = (np.concatenate(q) for q in zip(*ps))
    out["teeth/P"], out["teeth/X"], out["teeth/D"] = (np.concatenate(q) for q in zip(*teeth)); out["edgeL"], out["edgeR"] = edges[1], edges[-1]; out["zip"] = path; np.savez(here / "build/straps.npz", **out); (here / "build/places.json").write_text(json.dumps(at, indent=1)); return out, at
if __name__ == "__main__" and "eyelets" in sys.argv:      # only the hood has changed
    f = here / "build/places.json"; at = json.loads(f.read_text()); old = {n: at[n]["p"] for n in ("eyelet_left", "eyelet_right")}; eyelets(lambda n, p, r, u, o: at.__setitem__(n, dict(p=[float(x) for x in np.ravel(p)], right=[float(x) for x in np.ravel(r)], up=[float(x) for x in np.ravel(u)], out=[float(x) for x in np.ravel(o)]))); f.write_text(json.dumps(at, indent=1)); print({n: (np.round(old[n], 4).tolist(), "->", np.round(at[n]["p"], 4).tolist()) for n in old})
elif __name__ == "__main__":
    out, at = build(); print({k: v.shape for k, v in out.items() if k.endswith(("/F", "/P"))}); print({k: np.round(v["p"], 3).tolist() for k, v in at.items()})

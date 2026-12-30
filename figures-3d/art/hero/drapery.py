"""Lets tunic and skirt fall on a body until they hang still. No fold is drawn: they come from cutting the cloth larger than the body and gathering it with a belt.

third_party/venv/Scripts/python.exe art/hero/drapery.py farmer3 [--look OUT.png]        result: art/build/hero/NAME_fall.npz (kept until cut or code changes)

tunic   front, back and sleeves in one sheet, from the neckline to the belt; gathered unevenly, as a hand pushes it together under a belt (`bunch`: waves round the waist, their size in radians); `pouch` metres more cloth than the way is long (in front, at the sides and behind), so that it swells over the belt
skirt   COLUMNS x ROWS cells from the belt to the hem, gathered: `gather` metres of cloth at the belt, `sweep` at the hem
"""
import hashlib, inspect, sys, time
from pathlib import Path
import numpy as np
from kit import Who, art, ease, noise, normals, quads, unit
COLUMNS, ROWS = 144, 36
CUT = dict(farmer3=dict(belt=1.062, high=.032, hem=.502, ring=(.1725, .1355, .013), pouch=(-.012, .012), gather=1.16, sweep=1.95, spread=(.238, .198), fine=.0070, bunch=((3, .070, 1.0), (5, .045, 2.6), (8, .022, .4), (13, .012, 4.0)), tunic=dict(ease=.026, full=.020, uneven=.060, top=.012, cuff=1.05, push=.062, tight=.0345, neck=(.084, .052, .080), lie=.0070)))
OUT = art / "build/hero"
def oval(a, b, th, grow=0.0): return np.stack([(a + grow) * np.sin(th), (b + grow) * np.cos(th)], -1)
def belted(field, who, cut):
    """The belt becomes part of what the cloth collides with: the tunic hangs over its upper edge and lies on it."""
    D, lo, h = field; S = who.S; a, b, z = cut["ring"]; X = np.meshgrid(*[lo[k] + h * np.arange(D.shape[k]) for k in range(3)], indexing="ij"); a, b = (a + .001) / S, (b + .001) / S; r = (np.sqrt((X[0] / a) ** 2 + ((X[2] - z / S) / b) ** 2) - 1) * min(a, b); y = np.abs(X[1] - cut["belt"] / S) - (cut["high"] / 2 - .003) / S; return np.minimum(D, np.hypot(np.maximum(r, 0), np.maximum(y, 0)) + np.minimum(np.maximum(r, y), 0)), lo, h
def tunic(who, cut, body, field):
    from clothsim import drape
    from garment import average, body_garment, borders, biggest, neighbours, trim
    from wardrobe import WEAR
    S = who.S; g = {**WEAR[who.name]["main"], **cut["tunic"], "belt": None}; b = body_garment(body, g, cut["fine"]); V, Q = b["V"], b["Q"]; top = cut["belt"] + cut["high"] / 2 + .009; round_ = lambda p: np.arctan2(p[:, 0], p[:, 2] - cut["ring"][2] / S); low = lambda p: (top - cut["pouch"][0] - (cut["pouch"][1] - cut["pouch"][0]) * ease(.45, 1.5, np.abs(round_(p)))) / S; keep = (V[:, 1] > low(V)) | (b["part"] > 0); idx = np.arange(len(V)); V2, Q2, _ = biggest(*trim(V, Q, keep[Q].all(1))[:2]); from scipy.spatial import cKDTree
    old = cKDTree(V).query(V2)[1]; pin, goal, part, band, ring, rows = (b[k][old] for k in ("pin", "goal", "part", "band", "ring", "rows")); e = borders(len(V2), Q2); foot = e & (V2[:, 1] < low(V2) + .03) & (part == 0); th = round_(V2); V2[foot, 1] = low(V2)[foot]; a, c, z = cut["ring"]; bunch = lambda q: q + sum(A * np.sin(k * q + f) for k, A, f in cut["bunch"]); gather = oval(a, c, bunch(th[foot]), .001) / S; goal[foot] = np.stack([gather[:, 0], np.full(foot.sum(), top / S), gather[:, 1] + z / S], 1); pin[foot] = 1; t0 = time.time()
    X, left = drape(V2, Q2, pin, goal, belted(field, who, cut), band, ring, rows, stretch=6e-5, shear=5e-3, bend=.10, weight=.42, gap=.0062, seconds=1.9, thick=.0078, friction=.40, air=1.1, tight=.42, sway=1.2)
    nb = neighbours(len(X), Q2); m = (~e).astype(float)[:, None] * .22; X = X + (average(X, nb) - X) * m
    for _ in range(40): d_ = average(X, nb) - X; X = X + d_ * (ease(.0006, .0017, np.linalg.norm(d_, axis=1) * S) * .5 * ~e)[:, None]      # cloth as thick as this has no fold sharper than a finger
    print(f"      tunic: {len(X)} points fell for {time.time() - t0:.0f} s, still moving {left * 100:.1f} cm/s"); return dict(tunic_V=X * S, tunic_Q=Q2, tunic_flat=V2 * S, tunic_part=part, tunic_edge=e, tunic_foot=foot)
def skirt(who, cut, field, seed=4):
    from clothsim import drape
    S = who.S; C, R = COLUMNS, ROWS; g = np.random.default_rng(seed); th = np.arange(C) / C * 2 * np.pi; t = np.arange(R + 1) / R; a, b, z = cut["ring"]; long = (cut["belt"] - cut["hem"]) * 1.004; y = cut["belt"] - t * long
    # The cloth lies in pleats of uneven width to begin with: as deep as it takes to get its whole width onto the ring
    # and no pleat keeps its width or its depth from belt to hem: some die out, others begin
    def pleats(): w = np.cumsum(np.repeat(np.clip(np.exp(g.normal(0, .55, 16)), .38, 2.4), C // 16)[:C]); w = np.convolve(np.r_[w[-7:] - w[-1], w, w[:7] + w[-1]], np.ones(15) / 15, "valid"); return w / w[-1] * 2 * np.pi * 16
    def depth(): q = np.clip(np.exp(g.normal(0, .8, 24)), .12, 2.6); q = np.interp(np.arange(C) / C * 24, np.arange(26), np.r_[q, q[:2]]); return np.convolve(np.r_[q[-4:], q, q[:4]], np.ones(9) / 9, "valid")
    ph0, ph1, de0, de1 = pleats(), pleats(), depth(), depth(); ph1 += np.round((ph0 - ph1).mean() / (2 * np.pi)) * 2 * np.pi; wide = cut["gather"] + (cut["sweep"] - cut["gather"]) * t; base = lambda k: oval(a + (cut["spread"][0] - a) * k * .97, b + (cut["spread"][1] - b) * k * .97, th); P = np.zeros((R + 1, C, 3))
    for i in range(R + 1):
        c = base(t[i]); n = unit(np.roll(c, -1, 0) - np.roll(c, 1, 0)); n = np.stack([n[:, 1], -n[:, 0]], 1) * np.sign((np.stack([n[:, 1], -n[:, 0]], 1) * c).sum()); lo, hi = 0, .06
        for _ in range(26): A = (lo + hi) / 2; q = c + n * (A * (de0 * (1 - t[i]) + de1 * t[i]) * np.sin(ph0 * (1 - .8 * t[i]) + ph1 * .8 * t[i]))[:, None]; l = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1).sum(); lo, hi = (A, hi) if l < wide[i] else (lo, A)
        P[i] = np.stack([q[:, 0], np.full(C, y[i]), q[:, 1] + z], 1)
    # In the belt the pleats are pressed flat against one another
    squeeze = 1 - .72 * ease(.10, 0, t); mid = np.stack([np.stack([base(k)[:, 0], np.full(C, q), base(k)[:, 1] + z], 1) for k, q in zip(t, y)]); goal = mid + (P - mid) * squeeze[:, None, None]; Q = quads(R + 1, C, close_c=True); r, c = np.meshgrid(np.arange(R), np.arange(C), indexing="ij"); r, c = r.ravel(), c.ravel(); Qd = np.stack([r * C + c, r * C + (c + 1) % C, (r + 1) * C + (c + 1) % C, (r + 1) * C + c], 1); pin = np.zeros((R + 1, C)); pin[0] = 1; t0 = time.time()
    X, left = drape(P.reshape(-1, 3) / S, Qd, pin.ravel(), goal.reshape(-1, 3) / S, field, stretch=6e-5, shear=8e-3, bend=.16, weight=.42, gap=.010, seconds=1.7, thick=.0085, friction=.30, air=1.6, tight=.30, sway=.5); X = X.reshape(R + 1, C, 3) * S
    for _ in range(3): X[1:-1] += .25 * ((X[:-2] + X[2:] + np.roll(X, 1, 1)[1:-1] + np.roll(X, -1, 1)[1:-1]) / 4 - X[1:-1])
    q = X - [0, 0, z]; r = np.hypot(q[..., 0] / (a + .0004), q[..., 2] / (b + .0004)); f = np.where((X[..., 1] > cut["belt"] - cut["high"] / 2 - .004) & (r > 1), 1 / r, 1); X[..., 0] *= f; X[..., 2] = z + q[..., 2] * f
    print(f"      skirt: {C} x {R} cells fell for {time.time() - t0:.0f} s, still moving {left * 100:.1f} cm/s; hem {X[-1, :, 1].min():.3f} to {X[-1, :, 1].max():.3f} m, half widths {np.ptp(X[-1, :, 0]) / 2:.3f} x {np.ptp(X[-1, :, 2]) / 2:.3f}"); return dict(skirt_V=X, skirt_wide=wide)
def fall(who):
    """Both, from the store if nothing has changed."""
    from garment import Body, field as space
    cut = CUT[who.name]; code = hashlib.md5((inspect.getsource(tunic) + inspect.getsource(belted) + inspect.getsource(skirt) + repr(cut) + str((COLUMNS, ROWS))).encode()).hexdigest()[:10]; f = OUT / f"{who.name}_fall.npz"
    if f.exists() and str(np.load(f)["code"]) == code: return dict(np.load(f))
    body = Body(who.name); sp = space(body); d = {**tunic(who, cut, body, sp), **skirt(who, cut, sp)}; OUT.mkdir(parents=True, exist_ok=True); np.savez(f, code=code, **d); return d
def look(who, d, out):
    """Grey pictures from four sides, seconds, without the engine."""
    import cv2, trimesh
    F1 = np.concatenate([d["tunic_Q"][:, [0, 1, 2]], d["tunic_Q"][:, [0, 2, 3]]]); V2 = d["skirt_V"].reshape(-1, 3); F2 = quads(ROWS + 1, COLUMNS, close_c=True); sk = who.skin; Fs = who.d["skin_F"]; V = np.concatenate([d["tunic_V"], V2, sk]); F = np.concatenate([F1, F2 + len(d["tunic_V"]), Fs + len(d["tunic_V"]) + len(V2)]); kind = np.r_[np.zeros(len(F1)), np.ones(len(F2)), np.full(len(Fs), 2)]; m = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(V, F, process=False)); N = normals(V, F, True); W, H = 460, 640; pics = []
    for ang in (15, 100, 180, 290):
        a = np.radians(ang); fw = np.array([-np.sin(a), 0, -np.cos(a)]); rt = np.array([np.cos(a), 0, -np.sin(a)]); x, y = np.meshgrid((np.arange(W) - W / 2) / W * .92, (H / 2 - np.arange(H)) / W * .92); O = np.array([0, 1.02, 0]) - fw * 3 + x.reshape(-1, 1) * rt + y.reshape(-1, 1) * np.array([0, 1.0, 0]); loc, ir, it = m.intersects_location(O, np.tile(fw, (len(O), 1)), multiple_hits=False); im = np.full((H * W, 3), 236, float); n = np.cross(V[F[it, 1]] - V[F[it, 0]], V[F[it, 2]] - V[F[it, 0]]); w = np.stack([np.linalg.norm(np.cross(V[F[it, (k + 1) % 3]] - loc, V[F[it, (k + 2) % 3]] - loc), axis=1) for k in range(3)], 1); n = unit((N[F[it]] * w[..., None]).sum(1)); n *= -np.sign((n @ fw))[:, None]; L = np.clip(n @ unit(-fw * .55 + rt * -.62 + np.array([0, .6, 0])), 0, 1) * .80 + .20; c = np.array([[196, 182, 156], [186, 174, 150], [205, 160, 135]])[kind[it].astype(int)]; im[ir] = c * L[:, None]; pics.append(im.reshape(H, W, 3))
    cv2.imwrite(str(out), np.hstack(pics)[:, :, ::-1].astype(np.uint8))
if __name__ == "__main__":
    who = Who(sys.argv[1]); t = time.time(); d = fall(who); print(f"      {time.time() - t:.0f} s"); look(who, d, sys.argv[sys.argv.index("--look") + 1]) if "--look" in sys.argv else None

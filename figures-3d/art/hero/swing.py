"""How the skirt, the pouch and the end of the belt move in a recorded movement.

The skirt is simulated as cloth on the moving body (the solver of the villagers, art/motion/cloth.py) and boiled down to a few shapes with a curve each. Pouch and strap are weights on a string: they hang plumb,
lag behind, and lie against the cloth as it really is in that picture. For films, and for villagers who play fixed movements; in the playable village the cloth of the game does this itself.
"""
import hashlib, inspect, json, time
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
import drapery
from kit import AT, art, clip, ease, unit
SHAPES = 16      # the engine blends no more
STORE = art / "build/hero"
def skirt(who, m, job, rounds=2):
    """What is added to the skirt of the model in every picture so that the skeleton puts it where the cloth went: [T, n, 3] in rest units, the same for normals, and the cloth itself in the world (metres)."""
    from cloth import Sheet, Wardrobe, vnorm
    from rig import NAMES
    cut = drapery.CUT[who.name]; S = who.S; C, R = drapery.COLUMNS, drapery.ROWS; k = (R + 1) * (C + 1); c = clip(who.name, job); V = np.asarray(m["V"], float) / S; F = m["F"]; F = F[(F < k).all(1)]; code = hashlib.md5(c["R"].tobytes() + c["P"].tobytes() + np.round(V, 5).tobytes() + m["W"].tobytes() + (inspect.getsource(skirt) + inspect.getsource(Wardrobe) + str(rounds)).encode()).hexdigest()[:10]; f = STORE / f"{who.name}@{job}.npz"
    if f.exists() and str(np.load(f)["code"]) == code: d = np.load(f); return d["D"].astype(np.float32), d["N"].astype(np.float32), d["X"].astype(np.float32)
    t0 = time.time(); W = Wardrobe(who.name); W.V, W.F, W.J, W.W = V[:k], F, np.where(m["J"][:k] < len(NAMES), m["J"][:k], 0), m["W"][:k] / 255.0; W.part = np.full(k, "main"); s = Sheet(W.V, W.F, np.arange(k)); s.sleeve = np.zeros(len(s.V), bool); W.sheets, W.ride, W.belt, W.hem = {"main": s}, {}, cut["belt"] / S, cut["hem"] / S; low = np.clip((W.belt - (cut["high"] / 2 + .002) / S - s.V[:, 1]) / (W.belt - W.hem), 0, 1.2); W.far = {"main": np.where(low > 0, .002 + .80 * low ** 1.25, .0008)}; W.R0 = {"main": vnorm(s.V, s.F)}; W.rig.V = W.rig.V + W.BN * (.0055 / S * ease(cut["belt"] - .10, cut["belt"] - .22, W.rig.V[:, 1] * S))[:, None]      # he wears hose: legs are thicker than the skin the solver knows. Not so near the belt: there it drove the skirt out over it
    sim, M = W.sim(c, job, rounds, say=False); X = sim["main"]
    # fine jitter that a net of 15 mm cannot show as folds is evened out in time
    X = gaussian_filter1d(X, 1.2, axis=0, mode="wrap" if job != "turn" else "nearest"); D, N = W.to_rest({"main": X}, M); T = len(D); more = []
    grid = lambda a: a.reshape(T, R + 1, C + 1, 3); d, n = grid(D), grid(N); v = np.asarray(m["uv1"], float).reshape(-1, C + 1, 2)[R + 1:, 0, 1] * R; lo = np.clip(np.floor(v).astype(int), 0, R - 1); fr = v - lo; inside = lambda a: np.stack([a[:, i] * (1 - w) + a[:, i + 1] * w for i, w in zip(lo, fr)], 1); D, N = np.concatenate([d, inside(d)], 1).reshape(T, -1, 3), np.concatenate([n, -inside(n)], 1).reshape(T, -1, 3); X = (X[:, s.inv] * S).astype(np.float32); STORE.mkdir(parents=True, exist_ok=True); np.savez(f, code=code, D=D.astype(np.float16), N=N.astype(np.float16), X=X.astype(np.float16)); print(f"      {job}: skirt simulated for {T} pictures in {time.time() - t0:.0f} s; its hem strays up to {np.linalg.norm(D[:, R * (C + 1): (R + 1) * (C + 1)], axis=2).max() * S * 100:.0f} cm from the skeleton's place"); return D.astype(np.float32), N.astype(np.float32), X
def between(a, b):
    """The shortest turn from direction a to direction b, as matrices."""
    a, b = unit(a), unit(b); v = np.cross(a, b); c = (a * b).sum(-1)[..., None, None]; K = np.zeros((*v.shape[:-1], 3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -v[..., 2], v[..., 1], v[..., 2], -v[..., 0], -v[..., 1], v[..., 0]; return np.eye(3) + K + K @ K / (1 + c)
def hanging(who, X, job, rounds=4):
    """Pouch and strap in every picture: turns of their bones against the hips."""
    from girdle import GIRDLE, ring
    c = clip(who.name, job); S = who.S; R, P = c["R"][:, 0].astype(float), c["P"][:, 0].astype(float) * S; h0 = who.J["hips"]; T = len(R); L = np.einsum("tji,tkj->tki", R, X.astype(float) - P[:, None]) + h0; cut = dict(drapery.CUT[who.name], ring=GIRDLE[who.name]["ring"]); at = who.at; up = np.array([0, 1.0, 0]); dt = 1 / float(c["fps"]) / 4; out = {}      # L: the cloth as the hips see it
    def surface(p, n, t, half, depth):
        """How far the cloth stands out in front of the hips' own upright plane through p, picture by picture, at these depths below p."""
        q = L - p; s, h, y = q @ t, q @ n, -q[..., 1]; got = np.stack([np.where((np.abs(s) < half) & (np.abs(y - e) < .013) & (h > -.09), h, -.09).max(1) for e in depth], 1); return gaussian_filter1d(got, 1.5, axis=0, mode="wrap")
    def swing(chain, n, t, half, room, slack):
        """chain: resting points from the pivot down (hips' frame). Returns their directions in every picture, in the hips' frame."""
        ln = np.linalg.norm(np.diff(chain, axis=0), axis=1); m = len(ln); depth = np.linspace(.02, chain[0][1] - chain[-1][1], 9); h = surface(chain[0], n, t, half, depth) - slack + room; w = lambda f, q: P[f] + R[f] @ (q - h0); x = np.array([w(0, q) for q in chain[1:]]); v = np.zeros_like(x); D = np.zeros((T, m, 3))
        for k in range(T * rounds):
            f, g = k % T, (k + 1) % T; jump = g == 0; f_ = g if jump else f      # the loop closes: no wind from the seam
            for s in range(4):
                a = (s + 1) / 4; Rn = R[f_] * (1 - a) + R[g] * a; Pn = P[f_] * (1 - a) + P[g] * a; drag = ((P[g] - P[f_]) * float(c["fps"]) + np.zeros(3)); v += (-9.81 * up) * dt; v += (drag - v) * min(1, 5.5 * dt); xn = x + v * dt; pv = Pn + Rn @ (chain[0] - h0); prev = pv
                for i in range(m):
                    for _ in range(2):
                        d = xn[i] - prev; xn[i] = prev + d / np.linalg.norm(d) * ln[i]; q = Rn.T @ (xn[i] - Pn) + h0 - chain[0]; need = np.interp(-q[1], depth, h[f_] * (1 - a) + h[g] * a) if i == m - 1 or m == 1 else np.interp(-q[1], depth, h[f_] * (1 - a) + h[g] * a)
                        if q @ n < need: xn[i] += Rn @ (n * (need - q @ n))
                    prev = xn[i]
                v = (xn - x) / dt * .995; x = xn
            if k >= T * (rounds - 1): pts = np.concatenate([[P[g] + R[g] @ (chain[0] - h0)], x]); D[g] = np.einsum("ji,kj->ki", R[g], np.diff(pts, axis=0))
        D = gaussian_filter1d(D, 1.6, axis=0, mode="wrap"); return unit(D), unit(np.diff(chain, axis=0))
    spec = GIRDLE[who.name]
    for name, th, chain, half, room, slack in (("pouch", spec["pouch"], [at["pouch"], at["pouch_low"]], .046, 0.0, .013), ("strap", None, [at["strap1"], at["strap2"], at["strap_low"]], .017, .0045, 0.0)):
        ang = spec["pouch"] if name == "pouch" else np.arcsin(spec["strap"] / spec["ring"][0]); _, n, t = ring(cut, np.array([ang])); D, D0 = swing(np.array(chain), n[0], t[0], half, room, slack); A = between(np.broadcast_to(D0[0], D[:, 0].shape), D[:, 0])
        if name == "pouch": out["pouch"] = A
        else: out["strap1"] = A; B = between(np.broadcast_to(D0[1], D[:, 1].shape), np.einsum("tji,tj->ti", A, D[:, 1])); out["strap2"] = B
    deg = {k: np.degrees(np.arccos(np.clip((np.trace(v, axis1=1, axis2=2) - 1) / 2, -1, 1))) for k, v in out.items()}; print(f"      {job}: " + ", ".join(f"{k} swings {np.ptp(q):.0f} degrees (up to {q.max():.0f})" for k, q in deg.items())); return out
def pressed(who, m, job, D, X, turn):
    """Behind the pouch the cloth gives way, and behind the belt it stays: the same shapes, pushed in there."""
    from girdle import press
    from rig import NAMES
    c = clip(who.name, job); S = who.S; R = c["R"].astype(float); P0 = c["P"][:, 0].astype(float) * S; L = np.einsum("tji,tkj->tki", R[:, 0], X.astype(float) - P0[:, None]) + who.J["hips"]; go = press(who, L, turn)
    # and what lies behind the belt stays behind it, however far he bends
    from girdle import GIRDLE
    cut = drapery.CUT[who.name]; a, b, zc = GIRDLE[who.name]["ring"]; q = L + go; r = np.hypot(q[..., 0] / (a - .0027), (q[..., 2] - zc) / (b - .0027)); f = np.where((q[..., 1] > cut["belt"] - cut["high"] / 2 - .003) & (r > 1), 1 / r - 1, 0); go = go + np.stack([q[..., 0] * f, 0 * f, (q[..., 2] - zc) * f], -1); n = X.shape[1]; on = np.nonzero(np.abs(go).max((0, 2)) > 2e-4)[0]; J, W = np.where(m["J"][on] < len(NAMES), m["J"][on], 0), m["W"][on] / 255.0; M = np.einsum("nk,tnkij->tnij", W, R[:, J]); D = D.copy(); D[:, on] += np.einsum("tnij,tnj->tni", np.linalg.inv(M), np.einsum("tij,tnj->tni", R[:, 0], go[:, on])).astype(np.float32) / S; print(f"      {job}: the pouch presses {len(on)} points of the skirt in by up to {np.linalg.norm(go, axis=2).max() * 1000:.0f} mm"); return D
def play(who, m, jobs):
    """For every movement a skirt with its own shapes on the same points (skirt_walk, skirt_rest ...; whoever plays it shows the one that belongs to it), the curve of each shape, and the turns of pouch and strap."""
    from cloth import squeeze
    from rig import quat
    sets, curves = [], {}
    for job in jobs:
        D, N, X = skirt(who, m, job); turns = hanging(who, X, job); D = pressed(who, m, job, D, X, turns["pouch"]); S, Ns, Q, off = squeeze(D, N, who.S, most=SHAPES, goal=.008); print(f"      {job}: {len(S)} shapes, 99 of 100 points within {off:.0f} mm"); sets.append(dict(m, name=f"skirt_{job}", share="skirt", morphs={f"fold{i}": q.astype(np.float32) for i, q in enumerate(S)}, morph_normals={f"fold{i}": q.astype(np.float32) for i, q in enumerate(Ns)})); tr = [(f"skirt_{job}", "weights", Q.astype(np.float32).reshape(-1))]
        for k, R in turns.items():
            q = quat(R)
            for z in range(1, len(q)): q[z] *= 1 if q[z] @ q[z - 1] >= 0 else -1
            tr.append((AT[k], "rotation", q))
        curves[job] = tr
    return sets, curves

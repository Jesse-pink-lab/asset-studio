"""The hard parts (assets/crew/gear.glb) at their places, zip teeth, cords and badges, as plain points and faces in metres."""
import json, sys; from pathlib import Path; import numpy as np, trimesh, fast_simplification
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
from straps import unit, ease, Skin, soft1, nanfix; from fit import arm, J
def gear():
    """name -> (points in metres, x right, y up, z to the front; faces; normals)"""
    sc = trimesh.load(root / "assets/crew/gear.glb", process=False); out = {}
    for node in sc.graph.nodes_geometry:
        T, g = sc.graph[node]; m = sc.geometry[g]; V = trimesh.transform_points(m.vertices, T); N = m.vertex_normals @ T[:3, :3].T; nm = node; path = sc.graph.transforms.shortest_path(sc.graph.base_frame, node) if hasattr(sc.graph.transforms, "shortest_path") else [node]
        top = next((p for p in path if p in GROUPS), None) or next((k for k in GROUPS if str(node).startswith(k)), str(node)); a = out.setdefault(top, []); a.append((V, np.asarray(m.faces), unit(N)))
    return {k: join(v) for k, v in out.items()}
GROUPS = ("radio_body", "radio_mesh", "radio_screws", "radio_antenna", "radio_knobs", "radio_marks", "radio_frame", "radio_talk", "radio_yellow", "radio_clip", "buckle_chest", "buckle_belt", "dring", "droller", "hipring", "belthook", "ziptooth", "zipslider", "zippull", "zipstop", "eyelet", "badge_field", "badge_rim", "badge_bars")
def join(ps):
    o = np.cumsum([0] + [len(p[0]) for p in ps]); return np.concatenate([p[0] for p in ps]), np.concatenate([p[1] + k for p, k in zip(ps, o)]), np.concatenate([p[2] for p in ps])
def put(piece, at, dx=0, dy=0, dz=0, size=1.0, tilt=0.0):
    """tilt: turned about its own cross axis, degrees, lower end forward."""
    V, F, N = piece; M = np.stack([unit(np.array(at["right"], float)), unit(np.array(at["up"], float)), unit(np.array(at["out"], float))]); a = np.radians(tilt); R = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]]); return np.array(at["p"]) + (V * size @ R + [dx, dy, dz]) @ M, F, N @ R @ M
def tube(P, r, sides=10, cap=True):
    P = np.asarray(P, float); t = unit(np.gradient(P, axis=0)); a = np.array([0, 0, 1.]); u = unit(np.cross(t[0], a)); U = []
    for q in t: u = unit(u - q * (u @ q)); U.append(u)
    U = np.array(U); W = np.cross(t, U); r = np.broadcast_to(r, len(P)); g = np.arange(sides) * 2 * np.pi / sides; V = (P[:, None] + (U[:, None] * np.cos(g)[None, :, None] + W[:, None] * np.sin(g)[None, :, None]) * r[:, None, None]).reshape(-1, 3); n = len(P); i, k = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij"); i, k = i.ravel(), k.ravel(); a_, b, c, d = i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k; F = np.concatenate([np.stack([a_, b, c], 1), np.stack([a_, c, d], 1)]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; uv = np.stack([np.repeat(s, sides), np.tile(np.arange(sides) / sides * 2 * np.pi * r.mean(), n)], 1)
    if cap: V = np.concatenate([V, P[:1] - t[:1] * r[0] * .5, P[-1:] + t[-1:] * r[-1] * .5]); m = n * sides; k = np.arange(sides); F = np.concatenate([F, np.stack([np.full(sides, m), (k + 1) % sides, k], 1), np.stack([np.full(sides, m + 1), (n - 1) * sides + k, (n - 1) * sides + (k + 1) % sides], 1)]); uv = np.concatenate([uv, uv[:1], uv[-1:]])
    vol = np.einsum("nc,nc->n", V[F[:, 0]] - P.mean(0), np.cross(V[F[:, 1]] - P.mean(0), V[F[:, 2]] - P.mean(0))).sum(); return V, F if vol > 0 else F[:, ::-1], uv
def teeth(piece, S, faces=36):
    """Every tooth of the zip as one mesh."""
    V, F, N = piece; v, f = fast_simplification.simplify((V * 1000).astype(np.float32), F.astype(np.int32), target_count=faces); v = v.astype(np.float64) / 1000; P, X, D = S["teeth/P"], unit(S["teeth/X"]), unit(S["teeth/D"]); Z = unit(np.cross(X, D)); Z *= np.where(Z[:, 2:] < 0, -1, 1); W = P[:, None] + v[None, :, :1] * X[:, None] + v[None, :, 1:2] * Z[:, None] * 1.0 + v[None, :, 2:] * D[:, None]; return W.reshape(-1, 3), (f[None] + np.arange(len(P))[:, None, None] * len(v)).reshape(-1, 3)
def cords(at, hood):
    """Two cords out of the eyelets; they hang free over the chest and end there, six centimetres down."""
    H = Skin(hood[0], hood[1]); out = {}
    for n, sg, inward in (("left", 1, .0035), ("right", -1, .0065)):
        e = at["eyelet_" + n]; p, o = np.array(e["p"]), np.array(e["out"]); y = np.linspace(p[1] - .010, p[1] - .0625, 26); t = (p[1] - y) / .0625; x = p[0] - sg * inward * t ** 1.2; z = nanfix(H.front(x, y)); z = np.maximum(soft1(z, 4), z) + .0040; Q = np.concatenate([[p - o * .004, p + o * .003, p + o * .0068 + [0, -.003, 0]], np.stack([x, y, z], 1)]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = np.linspace(0, s[-1], 60); R = soft1(np.stack([np.interp(t, s, Q[:, k]) for k in range(3)], 1), 2.6, axis=0); out[n] = R
    return out
def plate(side, sleeve):
    """The bent plate a patch lies on: a smooth surface through the outside of the sleeve. Returns what is needed to lay something on it."""
    sg = 1 if side == "L" else -1; a, b = J["arm" + side], J["fore" + side]; d = unit(b - a); t0 = .084; c = a + d * t0; f = np.array([0, 0, 1.]); o0 = unit(np.cross(d, f)); o0 *= np.sign(o0[0]) * sg; S = Skin(*sleeve); lean = np.radians(20)      # turned forward by 20 degrees
    dirs = lambda ang: np.cos(ang)[..., None] * o0 + np.sin(ang)[..., None] * f; A, Y = np.meshgrid(np.linspace(-.72, .72, 41) + lean, np.linspace(-.044, .044, 37)); D = dirs(A.ravel()); t, _ = S.cast(c + Y.ravel()[:, None] * -d + D * .25, -D); R = .25 - t; g = np.isfinite(R); B = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], 1); x, y = A.ravel() - lean, Y.ravel(); w = np.ones(g.sum())
    for _ in range(12): z = np.linalg.lstsq(B(x[g], y[g]) * w[:, None], R[g] * w, rcond=None)[0]; r = R[g] - B(x[g], y[g]) @ z; w = np.where(r > 0, 1.6, .7)
    return dict(c=c, d=d, o0=o0, f=f, lean=lean, z=z + np.array([.0008, 0, 0, 0, 0, 0]), dirs=dirs, sg=sg, rad=lambda ang, yy: B(ang - lean, yy) @ (z + np.array([.0008, 0, 0, 0, 0, 0])))
def tucked(side, V):
    """What of the sleeve's cloth lies on the trunk, outside the arm hole, stays under the vest: at least a centimetre inside its outer face."""
    import colours, straps; d = np.load(here / "build/vest_p.npz"); S = Skin(d["V"].astype(np.float64), d["F"].astype(np.int64), 300000); L = colours.lines()["arm" + side]; c = L[:, 1:].mean(0); a0 = np.arctan2(L[:, 1] - c[0], L[:, 2] - c[1]); r0 = np.hypot(L[:, 1] - c[0], L[:, 2] - c[1]); o = np.argsort(a0); a = np.arctan2(V[:, 1] - c[0], V[:, 2] - c[1]); hole = np.interp(a, a0[o], r0[o], period=2 * np.pi); ax = unit(J["fore" + side] - J["arm" + side]); q = V - J["arm" + side]; along = q @ ax; q = q - along[:, None] * ax; flank = ease(.078, .092, np.linalg.norm(q, axis=1)) * ease(.100, .078, along) * (q[:, 0] * (1 if side == "L" else -1) < 0) * ease(1.40, 1.37, V[:, 1])      # cloth of his side below the arm pit, no longer sleeve
    out = ease(-.004, .012, np.hypot(V[:, 1] - c[0], V[:, 2] - c[1]) - hole) * np.maximum(ease(.178, .160, np.abs(V[:, 0])), flank) * ease(1.17, 1.20, V[:, 1])      # only on the trunk, never on the arm itself
    k = np.nonzero(out > 0)[0]; phi = np.arctan2(V[k, 0], V[k, 2] - straps.ZC); r = np.hypot(V[k, 0], V[k, 2] - straps.ZC); R = S.out(phi, V[k, 1]); lim = R - .0115; much = np.where(np.isfinite(R) & (R > .06), np.maximum(r - lim, 0), 0) * out[k]; much = np.minimum(much, .040); V = V.copy(); q = 1 - much / np.maximum(r, 1e-6); V[k, 0] *= q; V[k, 2] = straps.ZC + (V[k, 2] - straps.ZC) * q; print("sleeve", side, "tucked under the vest:", int((much > .001).sum()), "points, at most", round(float(much.max()) * 1000, 1), "mm"); return V
def press(side, V, F):
    """The sleeve under the patch gives way."""
    p = plate(side, (V, F)); q = V - p["c"]; y = -(q @ p["d"]); r = q + y[:, None] * p["d"]; x0, x1 = r @ p["o0"], r @ p["f"]; ang = np.arctan2(x1, x0); rad = np.hypot(x0, x1); R0 = p["z"][0]; far = np.hypot((ang - p["lean"]) * R0, y); lim = p["rad"](np.clip(ang, p["lean"] - .8, p["lean"] + .8), np.clip(y, -.05, .05)) - .0009; over = np.maximum(rad - lim, 0) * ease(.049, .036, far) * (np.abs(ang - p["lean"]) < 1.0); under = np.maximum(lim - rad, 0) * ease(.045, .034, far) * (rad > lim - .016) * (np.abs(ang - p["lean"]) < 1.0); return V + (r / np.maximum(rad, 1e-9)[:, None]) * (under * .85 - over)[:, None]
def badge(g, side, sleeve):
    """The patch bent round the upper arm: up along the arm, a little to the front."""
    p = plate(side, sleeve); R0 = p["z"][0]; out = {}
    for n in ("badge_field", "badge_rim", "badge_bars"):
        V, F, N = g[n]; V, F = trimesh.remesh.subdivide_to_size(*fast_simplification.simplify((V * 1000).astype(np.float32), F.astype(np.int32), target_count=900 if n == 'badge_bars' else 500), 5.5, max_iter=8) if n != "badge_rim" else (V * 1000, F); V = V / 1000; x, y, z = V.T; ang = p["lean"] - p["sg"] * x / p["rad"](np.full_like(y, p["lean"]), y)
        for _ in range(3): ang = p["lean"] - p["sg"] * x / (.5 * (p["rad"](ang, y) + p["rad"](np.full_like(y, p["lean"]), y)))
        r = p["rad"](ang, y) + z; W = p["c"] - p["d"] * y[:, None] + p["dirs"](ang) * r[:, None]; fn = np.cross(W[F[:, 1]] - W[F[:, 0]], W[F[:, 2]] - W[F[:, 0]]); m = W[F].mean(1); rad = m - (p["c"] - p["d"] * (-((m - p["c"]) @ p["d"]))[:, None]); lay = np.abs((unit(fn) * unit(rad)).sum(1)) > .5; out[n] = (W, F if (fn * rad)[lay].sum() > 0 else F[:, ::-1])
    return out
if __name__ == "__main__":
    for s in "LR": d = np.load(here / "build" / f"sleeve{s}_fit.npz"); V, F = d["V"].astype(np.float64), d["F"].astype(np.int64); np.savez(here / "build" / f"sleeve{s}_p.npz", V=tucked(s, press(s, V, F)).astype(np.float32), F=F.astype(np.int32)); print("sleeve", s, "pressed flat under the patch")

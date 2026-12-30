"""Puts the whole man into one file with bones and movements of the face -> crew/play/assets/rescuer.glb (shape, bones, weights) and crew/play/assets/*.webp (pictures).

python crew/export.py [--pictures]        --pictures: also write the pictures anew (they take the longest)
"""
import sys, json, time; from pathlib import Path; import numpy as np, cv2, trimesh
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
import rig, out as writer, hard, straps, colours, fit; from scipy.spatial import cKDTree; from rig import IX, BONES, PAR, AT, Field, four; from fit import H, GH, D, BV, BT, J; from body import H as HM
import codes
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-15); ease = colours.ease; lin = colours.lin
OUT = here / "play/assets"; ms = []; riders = []
LOOPS = dict(L=[((.1945, 1.3062, .0485), (.0150, .0020, -.0170))], R=[((-.1960, 1.3045, .0515), (-.0150, .0020, -.0170))])      # (middle of the loop, where it goes), metres
DENTS = dict(L=[((.2127, 1.4029, -.1081), .030), ((.2150, 1.3600, -.1000), .018)], R=[])
PITS = dict(L=[((.1970, 1.3262, -.0612), .017)], R=[])      # (middle, radius): notches without a patch under them that are to be closed too
PLUGS = dict(L=[((.1665, 1.3745, -.0865), (.50, .03, -.87), .017)], R=[])      # (middle, way it faces, radius): cloth behind a gap between sleeve and arm hole
def add(name, V, F, W, uv=None, uv1=None, c=None, N=None, tangents=False, morphs=None, **k):
    """W: weights [n, bones], or one row for a stiff piece, or a rider's name."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64); n = len(V)
    if isinstance(W, str): w = np.zeros((n, len(BONES))); w[:, IX[W]] = 1
    else: w = np.broadcast_to(W, (n, len(BONES)))
    q, b = four(w); N = writer.normals(V, F) if N is None else N; m = dict(name=name, V=V, F=F, N=N, uv=np.zeros((n, 2)) if uv is None else np.asarray(uv, float), J=q, W=b, material=0, **k)
    if uv1 is not None: m["uv1"] = np.asarray(uv1, float)
    if c is not None: c = np.broadcast_to(np.asarray(c, float), (n, np.shape(c)[-1])); m["c"] = np.sqrt(np.c_[c, np.ones(n)] if c.shape[1] == 3 else c)      # stored as square roots: eight bits are too coarse for navy; the page squares them
    if tangents: m["T"] = writer.tangents(V, N, m["uv"], F)
    if morphs: m["morphs"], m["morph_normals"] = morphs
    ms.append(m); return m
def group(name, *pieces):
    """Several pieces (V, F, W, extra per-point arrays) become one mesh."""
    o = np.cumsum([0] + [len(p["V"]) for p in pieces]); cat = lambda k: np.concatenate([np.broadcast_to(p[k], (len(p["V"]), np.shape(p[k])[-1])) for p in pieces]); a = dict(V=cat("V"), F=np.concatenate([p["F"] + s for p, s in zip(pieces, o)]), W=cat("W"))
    for k in ("uv", "uv1", "c", "N"):
        if all(k in p for p in pieces): a[k] = cat(k)
    return add(name, **a)
def rider(name, at, W, axis, kind, length=.03):
    """A small bone that swings: it hangs at `at`, on the mixture of bones W."""
    q, b = four(W.reshape(1, -1)); parent = BONES[int(np.argmax(W))]; rig.bone(name, parent, at); IX[name] = len(BONES) - 1; riders.append(dict(name=name, bones=[int(x) for x in q[0]], weights=[float(x) / 255 for x in b[0]], at=[float(x) for x in at], axis=[float(x) for x in axis], kind=kind, length=length))
def extend(W): return np.pad(W, ((0, 0), (0, len(BONES) - W.shape[1]))) if W.shape[1] < len(BONES) else W
def closed(V, N, F, uv, most=.080):
    """Draws the small holes of a net shut (edge shorter than `most` metres in all); seams between pieces of the picture do not count as holes."""
    import iron; one, inv = np.unique(V.round(6), axis=0, return_inverse=True); inv = inv.ravel(); f = inv[F]; u, moved, n = iron.pinch(one.astype(float), f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])], most)
    if not n: return V, N, F, uv, 0
    V = u[inv]; k = (moved > .02)[inv]; N = N.copy(); N[k] = writer.normals(V, F)[k]; return V, N, F, uv, n
def placed(V, F, uv):
    """Triangles that got no place in the picture when the cloth was laid flat take the colour of the cloth next to them."""
    lost = (np.abs(uv) < 1e-9).all(1)
    if not lost.any(): return uv
    from scipy.spatial import cKDTree; uv = uv.copy(); at = np.nonzero(lost)[0]; ok = np.nonzero(~lost)[0]; uv[at] = uv[ok[cKDTree(V[ok]).query(V[at])[1]]] + np.stack([np.arange(len(at)) % 3, np.arange(len(at)) % 2], 1) * 2e-5; print("   ", len(at), "points without a place in the picture", flush=True); return uv
def patches(V, F):
    """The round patches over the tunnels of the sculpt become a little larger and lie flush with the cloth round them, their edge just under it."""
    import iron; one, inv = np.unique(V.round(6), axis=0, return_inverse=True); inv = inv.ravel(); f = inv[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; size, l = iron.pieces(f, len(one)); used = np.zeros(len(one), bool); used[f] = True; big = f[size[f[:, 0]] > 400]; ray = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(one, big, process=False)); done = 0
    for k in np.unique(l[used & (size <= 400)]):
        i = np.nonzero((l == k) & used)[0]; P = one[i]
        if np.ptp(P, 0).max() > .030 or len(i) < 5: continue
        q = f[l[f[:, 0]] == k]; n = unit(np.cross(one[q[:, 1]] - one[q[:, 0]], one[q[:, 2]] - one[q[:, 0]]).sum(0)); m = P.mean(0); a = unit(np.cross([0, 1., 0], n)); b = np.cross(n, a); x, y = (P - m) @ a, (P - m) @ b; R = np.hypot(x, y).max(); g = np.linspace(0, 2 * np.pi, 40, endpoint=False); S = np.concatenate([np.stack([np.cos(g), np.sin(g)], 1) * R * c for c in (1.55, 1.8, 2.1, 2.4)]); o = m + S[:, :1] * a + S[:, 1:] * b + n * .012; L, ri, _ = ray.intersects_location(o, np.repeat(-n[None], len(o), 0), multiple_hits=False); h = (L - m) @ n; ok = np.abs(h) < .0075
        if ok.sum() < 40: continue
        s = S[ri][ok]; A = np.stack([np.ones(len(s)), s[:, 0], s[:, 1], s[:, 0] ** 2, s[:, 0] * s[:, 1], s[:, 1] ** 2], 1); w = np.ones(len(s))
        for _ in range(4): c = np.linalg.lstsq(A * w[:, None], h[ok] * w, rcond=None)[0]; e = np.abs(A @ c - h[ok]); w = 1 / (1 + (e / .0008) ** 2)
        x, y = x * 1.65, y * 1.65; z = np.hypot(x, y) / (R * 1.65); one[i] = m + x[:, None] * a + y[:, None] * b + (np.stack([np.ones(len(x)), x, y, x * x, x * y, y * y], 1) @ c + .0006 - .0019 * z ** 4)[:, None] * n; done += 1
    print("   ", done, "patches laid flush", flush=True) if done else None; return one[inv]
def plugged(V, N, F, uv, places):
    for c, n, r in places:
        c, n = np.array(c), unit(np.array(n)); a = unit(np.cross([0, 1., 0], n)); b = np.cross(n, a); from scipy.spatial import cKDTree; j = cKDTree(V).query(c + n * .01, k=60)[1]; j = j[np.argmax(N[j] @ n)]; g = np.linspace(0, 2 * np.pi, 20, endpoint=False); P = np.concatenate([[c], *[c + (np.cos(g)[:, None] * a + np.sin(g)[:, None] * b) * r * z - n * .004 * z ** 2 for z in (.35, .7, 1)]]); f = [(0, 1 + i, 1 + (i + 1) % 20) for i in range(20)]
        for k in range(2):
            for i in range(20): p, q, s, t = 1 + k * 20 + i, 1 + k * 20 + (i + 1) % 20, 1 + (k + 1) * 20 + (i + 1) % 20, 1 + (k + 1) * 20 + i; f += [(p, t, s), (p, s, q)]
        f = np.array(f); f = f if np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]).sum(0) @ n > 0 else f[:, ::-1]; F = np.concatenate([F, f + len(V)]); uv = np.concatenate([uv, uv[j] + np.stack([(P - c) @ a, (P - c) @ b], 1) * 2e-3]); V = np.concatenate([V, P]); N = np.concatenate([N, np.repeat(n[None], len(P), 0)])
    return V, N, F, uv
def covers(V, N, F, uv, name, R=.024):
    """Tunnels of the sculpt look like holes when light falls along the sleeve, even with a patch under them. Each is cut out, patch and lip together, and closed with a round piece of cloth that goes on with the height and slope of the cloth at its edge. Its threads come from a clean place of the same sleeve."""
    import iron; V, N, uv = V.astype(float), N.astype(float), uv.astype(float); one, inv = np.unique(V.round(6), axis=0, return_inverse=True); inv = inv.ravel(); f = inv[F]; good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0]); size, l = iron.pieces(f[good], len(one)); big = good & (size[f[:, 0]] > 400); spots = []
    for k in np.unique(l[f[good & ~big][:, 0]]):
        q = f[good & (l[f[:, 0]] == k)]; P = one[np.unique(q)]
        if np.ptp(P, 0).max() > .06 or len(P) < 5: continue
        n = unit(np.cross(one[q[:, 1]] - one[q[:, 0]], one[q[:, 2]] - one[q[:, 0]]).sum(0)); m = P.mean(0); near = [i for i, (c, _, _) in enumerate(spots) if np.linalg.norm(c - m) < .026]
        if near: i = near[0]; c, n2, r = spots[i]; spots[i] = ((c + m) / 2, unit(n + n2), R + np.linalg.norm(c - m) / 2)
        else: spots.append((m, n, R))
    for c, r in PITS[name[-1]]: c = np.array(c); i = np.linalg.norm(V - c, axis=1) < r * 1.5; spots.append((c, unit(N[i].sum(0)), r))
    keep = big.copy(); Fb = F[big]; mesh = trimesh.Trimesh(V, Fb, process=False); ray = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh); im = cv2.imread(str(here / "build/hoodie_base.png"))[..., ::-1].astype(float) / 255; im = im * (cv2.resize(cv2.imread(str(here / "build/hoodie_orm.png"))[..., 2].astype(float) / 255, im.shape[1::-1]) ** .8)[..., None]; nm = cv2.imread(str(here / "build/hoodie_normal.png"))[..., ::-1][..., :2].astype(float) / 127.5 - 1; relief = lambda t: nm[np.clip((np.nan_to_num(t)[:, 1] % 1 * nm.shape[0]).astype(int), 0, nm.shape[0] - 1), np.clip((np.nan_to_num(t)[:, 0] % 1 * nm.shape[1]).astype(int), 0, nm.shape[1] - 1)].std(0).sum(); cuff = J["hand" + name[-1]] - J["fore" + name[-1]]; end_ = ((V - J["fore" + name[-1]]) @ unit(cuff)).max(); colour = lambda t: im[np.clip((np.nan_to_num(t)[:, 1] % 1 * im.shape[0]).astype(int), 0, im.shape[0] - 1), np.clip((np.nan_to_num(t)[:, 0] % 1 * im.shape[1]).astype(int), 0, im.shape[1] - 1)]; add_V, add_N, add_F, add_uv, o = [], [], [], [], len(V); g = np.linspace(0, 2 * np.pi, 48, endpoint=False); ring = np.stack([np.cos(g), np.sin(g)], 1)
    def shoot(c, a, b, n, S, high=.016, deep=.034):
        """Heights over the plane (c, a, b), the triangle met and its place in the picture, for points S of the plane."""
        S = np.asarray(S, float); L, i, t = ray.intersects_location(c + S[:, :1] * a + S[:, 1:] * b + n * high, np.repeat(-n[None], len(S), 0), multiple_hits=False); h, u = np.full(len(S), np.nan), np.full((len(S), 2), np.nan); z = (L - c) @ n; ok = (z > high - deep) & (mesh.face_normals[t] @ n > .3); w = trimesh.triangles.points_to_barycentric(V[Fb[t[ok]]], L[ok]); h[i[ok]] = z[ok]; u[i[ok]] = (uv[Fb[t[ok]]] * w[:, :, None]).sum(1); return h, u
    for c, n, r in spots:
        for _ in range(3):      # which way the cloth faces round the hole
            a = unit(np.cross([0, 1., 0], n)); b = np.cross(n, a); S = np.concatenate([ring * r * k for k in (.95, 1.1, 1.25)]); h, _u = shoot(c, a, b, n, S); ok = np.isfinite(h)
            if ok.sum() < 70: break
            A = np.c_[np.ones(ok.sum()), S[ok]]; e = np.zeros(ok.sum())
            for _ in range(4): w = 1 / (1 + (e / .002) ** 2); q = np.linalg.lstsq(A * w[:, None], h[ok] * w, rcond=None)[0]; e = A @ q - h[ok]
            c = c + n * q[0]; n = unit(n - q[1] * a - q[2] * b)
        if ok.sum() < 70: print("    left as it is (under the vest or at an edge):", np.round(c, 3)); continue
        a = unit(np.cross([0, 1., 0], n)); b = np.cross(n, a); rim = [shoot(c, a, b, n, ring * r * k)[0] for k in (1.0, 1.08, 1.16, 1.24)]; x = np.arange(48); full = lambda z: np.interp(x, x[np.isfinite(z)], z[np.isfinite(z)], period=48); rim = np.array([full(z) for z in rim]); smooth = lambda z, k=9: (lambda Z: (Z.__setitem__(slice(k, None), 0), Z)[1])(np.fft.rfft(z)); base = smooth(rim[0]); slope = smooth((rim[2] + rim[3] - rim[0] - rim[1]) / 2 / .16, 5); k = np.arange(25); B_ = (slope - k * base) / 2; A_ = base - B_      # height(t, angle), t = 0..1, continues height and slope of the edge
        height = lambda t, der=0: np.fft.irfft((A_ + B_ * t * t) * t ** k, 48) if not der else np.fft.irfft(A_ * k * t ** np.maximum(k - 1, 0) + B_ * (k + 2) * t ** (k + 1), 48)
        turn = lambda t: np.fft.irfft((A_ + B_ * t * t) * t ** np.maximum(k - 1, 0) * (1j * k) * (k > 0), 48); T = np.r_[np.linspace(.12, 1, 9), 1.10]; P, M = [c + n * (np.fft.irfft(A_ * (k == 0), 48)[0] + .0004)], [n]
        for t in T:
            hh = height(t) + .0004 if t <= 1 else full(shoot(c, a, b, n, ring * r * t)[0]) - .0016; d, s_ = height(min(t, 1), 1) / r, turn(min(t, 1)) / r; P += list(c + ring[:, :1] * r * t * a + ring[:, 1:] * r * t * b + hh[:, None] * n); M += list(unit(n - (d * ring[:, 0] - s_ * ring[:, 1])[:, None] * a - (d * ring[:, 1] + s_ * ring[:, 0])[:, None] * b))
        P, M = np.array(P), np.array(M); S = np.concatenate([[[0, 0]], *[ring * r * t for t in T]]); fs = [(0, 1 + i, 1 + (i + 1) % 48) for i in range(48)]
        for j in range(len(T) - 1):
            for i in range(48): p_, q_, s_, t_ = 1 + j * 48 + i, 1 + j * 48 + (i + 1) % 48, 1 + (j + 1) * 48 + (i + 1) % 48, 1 + (j + 1) * 48 + i; fs += [(p_, t_, s_), (p_, s_, q_)]
        # the threads: the calmest place of the same colour anywhere on this sleeve, laid along the arm in the same way
        want = np.nanpercentile(np.concatenate([colour(shoot(c, a, b, n, ring * r * k_)[1]) for k_ in (1.1, 1.25, 1.4)]), 65, axis=0); along = unit(J["fore" + name[-1]] - J["arm" + name[-1]]); best = None; pool = np.random.default_rng(7).choice(len(Fb), 2600, replace=False); at_ = mesh.triangles_center[pool]; nn_ = unit(N[Fb[pool]].sum(1)); lay = lambda n_: (lambda e: (e, np.cross(n_, e)))(unit(along - along @ n_ * n_)); ta, tb = lay(n); turn_ = np.array([[ta @ a, tb @ a], [ta @ b, tb @ b]]); S2 = S @ turn_
        for c2, n2 in zip(at_, nn_):
            if any(np.linalg.norm(c2 - q[0]) < r + q[2] for q in spots) or abs(n2 @ along) > .75 or (c2 - J["fore" + name[-1]]) @ unit(cuff) > end_ - .062 - r: continue
            e1, e2 = lay(n2); h, u = shoot(c2, e1, e2, n2, S2[::12] if best is None else S2[::12], .02, .04)
            if not np.isfinite(h).all() or np.std(h) > .006: continue
            h, u = shoot(c2, e1, e2, n2, S2, .02, .04)
            if not np.isfinite(h).all(): continue
            du = np.linalg.norm(u[1 + 48:1 + 48 * 9] - u[1:1 + 48 * 8], axis=1); lim = np.median(du) * 2.6
            if (du > lim).any() or np.linalg.norm(u[1 + 48 * 8:1 + 48 * 9] - np.roll(u[1 + 48 * 8:1 + 48 * 9], 1, 0), axis=1).max() > lim * 2.5: continue
            G = np.c_[np.ones(len(S)), S2, S2 ** 2, S2[:, :1] * S2[:, 1:]]; rough = np.std(h - G @ np.linalg.lstsq(G, h, rcond=None)[0]); C = colour(u); cost = np.abs(C.mean(0) - want).sum() * 6 + C.std(0).sum() * 3 + rough * 300 + relief(u) * 4
            if best is None or cost < best[0]: best = (cost, u, np.linalg.norm(c2 - c), rough, C.mean(0), relief(u))
        if best is None: print("    no clean cloth for", np.round(c, 3)); continue
        q = V[Fb] - c; z = q @ n; rr = np.hypot(q @ a, q @ b); gone = ((rr < .97 * r) & (z > -.016) & (z < .012)).all(1); at = np.nonzero(big)[0]; keep[at[gone]] = False; fs = np.array(fs); fs = fs if (np.cross(P[fs[:, 1]] - P[fs[:, 0]], P[fs[:, 2]] - P[fs[:, 0]]) @ n).sum() > 0 else fs[:, ::-1]; add_V.append(P); add_N.append(M); add_uv.append(best[1]); add_F.append(fs + o); o += len(P); print(f"    hole at {np.round(c, 3)} closed: {int(gone.sum())} triangles cut out, piece of {r * 2000:.0f} mm, threads from {best[2] * 100:.1f} cm away, unevenness there {best[3] * 1000:.2f} mm, relief {best[5]:.2f}, colour {np.round(want, 2)} / {np.round(best[4], 2)}", flush=True)
    if not add_V: return V, N, F, uv
    return np.concatenate([V, *add_V]), np.concatenate([N, *add_N]), np.concatenate([F[keep | (~big & False)], *add_F]), np.concatenate([uv, *add_uv])
def settled(V, F, places):
    """Dents of the sculpt, (middle, radius): the cloth there is drawn smooth from its surroundings."""
    import iron; one, inv = np.unique(V.round(6), axis=0, return_inverse=True); inv = inv.ravel(); f = inv[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; M = iron.around(f, len(one)); w = np.zeros(len(one))
    for c, r in places: w = np.maximum(w, ease(r, .45 * r, np.linalg.norm(one - c, axis=1)))
    for _ in range(500): one = one + .6 * (w * (np.asarray(M.sum(1)).ravel() > 0))[:, None] * (M @ one - one)
    return one[inv]
def deeper(V, F, s, more=.013):
    """The sleeve's edge goes well into the arm hole all round: bites and gaps of the cut lie under the vest then."""
    import iron; sg = 1 if s == "L" else -1; one, inv = np.unique(V.round(6), axis=0, return_inverse=True); inv = inv.ravel(); f = inv[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; L = colours.lines()["arm" + s]; from scipy.spatial import cKDTree; arm = cKDTree(L); at, move = [], []
    for q in iron.loops(f, 6000):
        P = one[q]
        if len(q) < 40 or np.median(arm.query(P)[0]) > .06: continue
        a = np.arctan2(P[:, 1] - 1.415, P[:, 2]); x = P[:, 0] * sg; want = np.array([np.percentile(x[np.abs(np.angle(np.exp(1j * (a - b)))) < np.radians(24)], 25) for b in a]) - more; at.append(P); move.append(np.clip(want - x, -.045, 0))
    at, move = np.concatenate(at), np.concatenate(move); d, j = cKDTree(at).query(one, k=8); wt = 1 / (d + .0008) ** 2; m = (move[j] * wt).sum(1) / wt.sum(1); one = one.copy(); one[:, 0] += sg * m * ease(.036, .002, d[:, 0]); print(f"sleeve {s}: its edge goes {more * 1000:.0f} mm deeper into the arm hole, bites of up to {-move.min() * 1000:.0f} mm", flush=True); return one[inv]
def snug(V, s, gap=.0024):
    """The knitted cuff lies close round the forearm, as in the picture; above it the sleeve stays loose and bulges over it."""
    a, b = J["fore" + s], J["hand" + s]; d = unit(b - a); u = unit(np.cross(d, [0, 0, 1.])); w = np.cross(d, u); own = BV[rig.BODY[:, [IX[x + s] for x in ("fore", "wrist", "hand")]].sum(1) > .5]; t = (own - a) @ d; k = (t > .03) & (t < .19); own, t = own[k] - a, t[k]
    slabs = np.linspace(.045, .175, 14); mid = np.array([[(np.percentile(q, 99) + np.percentile(q, 1)) / 2 for q in ((own[np.abs(t - c) < .009] @ u), (own[np.abs(t - c) < .009] @ w))] for c in slabs]); centre = lambda x: np.stack([np.interp(x, slabs, np.polyval(np.polyfit(slabs, mid[:, k_], 2), slabs)) for k_ in (0, 1)], 1)
    c0 = centre(t); x, y = own @ u - c0[:, 0], own @ w - c0[:, 1]; g = np.arctan2(y, x); arm = cKDTree(np.stack([np.cos(g) * .035, np.sin(g) * .035, t], 1)); ra = np.hypot(x, y)
    P = V - a; tv = P @ d; c1 = centre(tv); x, y = P @ u - c1[:, 0], P @ w - c1[:, 1]; r, g = np.hypot(x, y) + 1e-9, np.arctan2(y, x); dd, j = arm.query(np.stack([np.cos(g) * .035, np.sin(g) * .035, tv], 1), k=8); wt = 1 / (dd + .002); skin = (ra[j] * wt).sum(1) / wt.sum(1); end = tv.max(); cuff = tv > end - .034
    b_ = ((g + np.pi) / (2 * np.pi) * 40).astype(int) % 40; inner = np.array([np.percentile((r - skin)[cuff & (b_ == q)], 12) if (cuff & (b_ == q)).sum() > 4 else np.nan for q in range(40)]); ok = np.isfinite(inner); inner = np.interp(np.arange(40), np.nonzero(ok)[0], inner[ok], period=40); from scipy.ndimage import gaussian_filter1d as g1; inner = g1(inner, 1.6, mode="wrap"); f_ = (g + np.pi) / (2 * np.pi) * 40 - .5; lay = np.interp(f_, np.arange(40), inner, period=40); m = ease(end - .092, end - .058, tv); r2 = np.maximum(r - m * np.maximum(lay - gap, 0), np.where(m > .5, skin + gap * .6, 0)); print(f"cuff {s}: stood off by {inner.mean() * 1000:.1f} mm on average, now {gap * 1000:.1f}", flush=True)
    return a + tv[:, None] * d + (c1[:, 0] + x / r * r2)[:, None] * u + (c1[:, 1] + y / r * r2)[:, None] * w
def gusset(vest, pack, uv0, field, w):
    """Orange cloth between vest and pack all round: in the side view of the picture the pack grows out of the vest, nothing can be seen between them."""
    (vv, vf), (pv, pf) = vest, pack; from scipy.spatial import ConvexHull; h = pv[:, :2]; q = h[ConvexHull(h).vertices]; q = np.r_[q, q[:1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; n, rows = 132, 7; t = np.linspace(0, s[-1], n, endpoint=False); ring = np.stack([np.interp(t, s, q[:, k]) for k in (0, 1)], 1); mid = ring.mean(0); ring = ring + unit(mid - ring) * .0085; out_ = unit(np.stack([np.roll(ring, -1, 0)[:, 1] - np.roll(ring, 1, 0)[:, 1], np.roll(ring, 1, 0)[:, 0] - np.roll(ring, -1, 0)[:, 0]], 1)); out_ *= np.sign(((ring - mid) * out_).sum(1))[:, None]
    ray = lambda v, f: trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(v, f, process=False)); L, i, _ = ray(vv, vf).intersects_location(np.c_[ring, np.full(n, -.6)], np.repeat([[0, 0, 1.]], n, 0), multiple_hits=False); zv = np.full(n, np.nan); zv[i] = L[:, 2]; L, i, _ = ray(pv, pf).intersects_location(np.c_[ring, np.full(n, .6)], np.repeat([[0, 0, -1.]], n, 0), multiple_hits=False); zp = np.full(n, np.nan); zp[i] = L[:, 2]; x = np.arange(n); fillin = lambda z: np.interp(x, x[np.isfinite(z)], z[np.isfinite(z)], period=n); zv, zp = fillin(zv) + .0060, fillin(zp) - .0030; print(f"pack: stands off the vest by up to {max(0, (zv - zp).max() - .009) * 1000:.0f} mm; closed with cloth", flush=True)
    k = np.linspace(0, 1, rows); V = np.concatenate([np.c_[ring - out_ * .0030 * np.sin(np.pi * a_), zp * (1 - a_) + np.maximum(zv, zp + .001) * a_] for a_ in k]); a_, b_ = np.meshgrid(np.arange(rows - 1), np.arange(n), indexing="ij"); a_, b_ = a_.ravel(), b_.ravel(); c_ = (b_ + 1) % n; F = np.concatenate([np.stack([a_ * n + b_, a_ * n + c_, (a_ + 1) * n + c_], 1), np.stack([a_ * n + b_, (a_ + 1) * n + c_, (a_ + 1) * n + b_], 1)]); N = np.tile(np.c_[out_, np.zeros(n)], (rows, 1)); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); F = F if (fn * N[F[:, 0]]).sum() > 0 else F[:, ::-1]
    m = np.stack([np.tile(np.linspace(0, s[-1], n), rows), V[:, 2]], 1); mix = np.repeat(k, n)[:, None]; return dict(V=V, N=N, F=F, uv=uv0 + m * 1e-3, uv1=m, W=np.broadcast_to(w, (len(V), len(w))) * (1 - mix) + extend(field(V)) * mix)
def clothes():
    """The baked garments; returns the fields that carry what is fixed to them."""
    import bake; fields = {}
    for g, (size, parts) in bake.GROUPS.items():
        d = np.load(here / "build" / f"{g}_low.npz")
        for n in parts:
            V, N, F, uv = d[n + "/V"], d[n + "/N"], d[n + "/F"], d[n + "/uv"]
            if n == "vest": V = V - N * sum(.0075 * ease(.017, .005, np.linalg.norm(V - [sg * .086, 1.5535, .073], axis=1)) for sg in (1, -1))[:, None]
            if n == "hood":      # its underside lies on the vest and ends behind each shoulder in a point that stuck out from under it: drawn in under the hood
                _, _, vo, vs, vt, _ = fit.vest_skin(); V = V.astype(float).copy()
                for sg in (1, -1): c = np.array([sg * .103, 1.488, -.112]); i = np.nonzero((np.linalg.norm(V - c, axis=1) < .055) & (N @ unit(np.array([sg * .41, .16, -.90])) > .0))[0]; h = fit.over_vest(V[i], vo, vs, vt)[0]; low = ease(.0095, .0065, h); V[i] += np.array([-sg * .0063, .0137, .0114]) * (low * ease(.055, .014, np.linalg.norm(V[i] - c, axis=1)))[:, None]; print("hood: rear end of its underside drawn in,", int((low > .5).sum()), "points", flush=True)
            uv = placed(V, F, uv); V, N, F, uv, holes = closed(V, N, F, uv); print(n, holes, "small holes closed", flush=True) if holes else None
            if n.startswith("sleeve"):      # loops of cloth that stand off at the front of the armpit are drawn into the sleeve
                V = V.astype(float).copy()
                for c, to in LOOPS[n[-1]]: V += np.array(to) * ease(.021, .007, np.linalg.norm(V - c, axis=1))[:, None]
                V = patches(deeper(settled(V, F, DENTS[n[-1]]), F, n[-1]), F); V = snug(V, n[-1]); N = writer.normals(V, F); V, N, F, uv = covers(V, N, F, uv, n); V, N, F, uv = plugged(V, N, F, uv, PLUGS[n[-1]])
            uv1 = bake.metres(n, V, N, F, uv)
            if n == "pack": continue
            if n == "vest":      # the ends of its collar inside the hood: when he lifts a shoulder they would show there in navy
                whole_F = F; import collar; gone = collar.ends(V, F, BV, BT); clothes.gone = V[gone], V[~gone]; F = F[~gone[F].any(1)]; u = np.unique(F); r_ = np.full(len(V), -1); r_[u] = np.arange(len(u)); Wv = rig.garment("vest", V, whole_F)[u]; V, N, uv, F = V[u], N[u], uv[u], r_[F]; uv1 = uv1[u]; print("vest inside the hood:", int(gone.sum()), "points cut", flush=True)
            for side in (("bootL", "bootR") if n == "boot" else (n,)):
                v, nn, f, t1 = (V, N, F, uv) if side != "bootR" else (V * [-1, 1, 1], N * [-1, 1, 1], F[:, ::-1], uv); W = Wv if n == "vest" else rig.garment(side, v, f); fields[side] = Field(v, W); add(side, v, f, W, uv=t1, uv1=uv1, N=nn, tangents=True)
        if g == "vest": P = (d["pack/V"], d["pack/N"], d["pack/F"], d["pack/uv"]); w = fields["vest"](np.array([[0, 1.40, -.13], [.06, 1.33, -.12], [-.06, 1.33, -.12], [0, 1.25, -.12]])).mean(0); g_ = d["vest/V"]; flat = np.nonzero((np.abs(g_[:, 0] - .050) < .012) & (np.abs(g_[:, 1] - 1.235) < .014) & (g_[:, 2] > .05) & (d["vest/N"][:, 2] > .6))[0]; uv0 = d["vest/uv"][flat[len(flat) // 2]]; w = extend(w[None])[0]; q_ = gusset((d["vest/V"].astype(float), d["vest/F"]), (P[0].astype(float), P[2]), uv0, fields["vest"], w); m_ = len(P[0]); add("pack", np.concatenate([P[0], q_["V"]]), np.concatenate([P[2], q_["F"] + m_]), np.concatenate([np.broadcast_to(w, (m_, len(w))), q_["W"]]), uv=np.concatenate([P[3], q_["uv"]]), uv1=np.concatenate([bake.metres("pack", *P), q_["uv1"]]), N=np.concatenate([P[1], q_["N"]]), tangents=True)
    return fields
def seams(S):
    """More lines of thread: round arm holes and neck, along the zip band, on both sides of the quilting seams, round the pack."""
    L = colours.lines(); d = np.load(here / "build/vest_p.npz"); V, F = d["V"].astype(np.float64), d["F"].astype(np.int64); sk = straps.Skin(V, F, 260000); ray = sk.ray; res = []; from scipy.spatial import cKDTree; vn = writer.normals(sk.V, sk.F, weld=False); tree = cKDTree(sk.V)
    def sew(Q, pitch=.0050, skip=None):
        Q = np.asarray(Q); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; n = max(int(s[-1] / pitch), 2); t = (np.arange(n) + .5) * s[-1] / n; f = lambda q: np.stack([np.interp(q, s, Q[:, k]) for k in range(3)], 1); P = f(t); Dn = unit(f(t + .0008) - f(t - .0008)); dd, j = tree.query(P, k=6); U = unit(vn[j].mean(1)); res.append((P + U * .00015, unit(Dn - U * (Dn * U).sum(1, keepdims=True)), U))
    def beside(C, dist, inward):
        """A line that runs `dist` beside a line C on the surface, on the side of the point `inward`."""
        C = np.asarray(C); t = unit(np.gradient(C, axis=0)); _, j = tree.query(C, k=12); U = unit(vn[j].mean(1)); sd = unit(np.cross(t, U)); sd *= np.sign(((inward - C) * sd).sum(1))[:, None]; R = C + sd * (dist if np.ndim(dist) == 0 else np.asarray(dist)[:, None]); from scipy.ndimage import gaussian_filter1d as g1; o = R + U * .03; tt, _ = sk.cast(o, -U); ok = np.isfinite(tt) & (np.abs(tt - .03) < .022); Q = np.where(ok[:, None], o - U * np.nan_to_num(tt)[:, None], R); Q = g1(Q, 1.2, axis=0); d_ = np.linalg.norm(Q - C, axis=1); return Q, ok
    def runs(Q, ok, **k):
        i = 0
        while i < len(Q):
            if not ok[i]: i += 1; continue
            j = i
            while j < len(Q) and ok[j]: j += 1
            if j - i > 6: sew(Q[i:j], **k)
            i = j
    dense = lambda C, n: (lambda s: np.stack([np.interp(np.linspace(0, s[-1], n), s, C[:, k]) for k in range(3)], 1))(np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    for s, sg in (("L", 1), ("R", -1)):
        C = dense(L["arm" + s], 260); mid = np.array([0, 1.35, .02])
        for dist in (.0026, .0060): Q, ok = beside(C, colours.band(C) + dist, mid); runs(Q, ok)
        C = dense(L["neck" + s], 180)[4:120]; out_ = np.array([sg * .30, 1.36, .10])
        for dist in (.0130, .0192): Q, ok = beside(C, dist, out_); runs(Q, ok)
        y = np.linspace(1.170, 1.384, 120)
        for x in (.0146, .0211): z = straps.soft1(straps.nanfix(sk.front(sg * x, y)), 1.5); sew(np.stack([np.full_like(y, sg * x), y, z], 1))
        # quilting seams of the sculpt, carried over by the same bending of space
        bend = fit.vest_map(); up = np.stack([np.linspace(.055, .585, 60) * sg, np.full(60, .168), np.linspace(.50, .42, 60)], 1); down = np.stack([np.interp(np.linspace(.12, -.80, 90), [-.8, -.3, .12], [.415, .385, .385]) * sg, np.linspace(.12, -.80, 90), np.full(90, .45)], 1)
        for C, o in ((up, (0, .0032)), (up, (0, -.0032)), (down, (.0032, 0)), (down, (-.0032, 0))):
            Q = bend(C); x, y = Q[:, 0] + sg * o[0], Q[:, 1] + o[1]; z = sk.front(x, y); g = np.isfinite(z)
            if g.sum() > 10: z = straps.soft1(straps.nanfix(z), 1.2); P = np.stack([x, y, z], 1); hide = (np.abs(y - straps.chest_y(0)) < straps.CHEST_H / 2 + .004) | (np.abs(np.abs(x) - straps.up_x(y)) < straps.UP_W / 2 + .003) | (y < straps.HEM_Y + straps.HEM_H / 2 + .002); runs(P, g & ~hide)
    return [np.concatenate(q) for q in zip(*res)]
def pack_seams():
    d = np.load(here / "build/pack_fit.npz"); m = trimesh.Trimesh(d["V"], d["F"], process=False); r = trimesh.ray.ray_pyembree.RayMeshIntersector(m); res = []
    def place(X, Y): q = fit.pack_place(np.stack([X, Y, 0 * X], 1)); return q[:, 0], q[:, 1]
    def sew(X, Y, pitch=.0050):
        x, y = place(np.asarray(X), np.asarray(Y)); s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]; n = max(int(s[-1] / pitch), 2); t = (np.arange(n) + .5) * s[-1] / n; px, py = np.interp(t, s, x), np.interp(t, s, y); o = np.stack([px, py, np.full(n, -.5)], 1); loc, ri, ti = r.intersects_location(o, np.repeat([[0, 0, 1.]], n, 0), multiple_hits=False); z = np.full(n, np.nan); z[ri] = loc[:, 2]; g = np.isfinite(z); U = np.repeat([[0, 0, -1.]], n, 0); U[ri] = m.face_normals[ti]; U = unit(U); P = np.stack([px, py, z], 1); Dn = unit(np.gradient(np.where(g[:, None], P, 0), axis=0)); res.append((P[g] + U[g] * .00015, unit(Dn[g] - U[g] * (Dn[g] * U[g]).sum(1, keepdims=True)), U[g]))
    hx, hy, rr = .745 - .125, .925 - .125, .19; an = np.linspace(0, np.pi / 2, 10); ring = np.concatenate([np.stack([sx * (hx - rr) + rr * np.cos(q), sy * (hy - rr) + rr * np.sin(q)], 1) for sx, sy, q in ((1, 1, an), (-1, 1, an + np.pi / 2), (-1, -1, an + np.pi), (1, -1, an + 1.5 * np.pi))]); ring = np.concatenate([ring, ring[:1]]); sew(ring[:, 0], ring[:, 1])
    for cx in (-.385, .395):
        for o in (-.074, .074): sew(np.full(60, cx + o), np.linspace(-.77, .73, 60))
        for y in (.735, .52, -.03, -.56, -.775): sew(np.linspace(cx - .07, cx + .07, 12), np.full(12, y))
    return [np.concatenate(q) for q in zip(*res)]
def thread(P, Dn, U, long=.00390, r=.00054):
    """Stitches as small spindles lying on the cloth."""
    X = unit(np.cross(Dn, U)); n = len(P); ring = np.array([[1, 0], [0, 1], [-1, 0], [0, -.4]]); loc = [(-.5, 0, 0)] + [(-.30, a, b) for a, b in ring] + [(.30, a, b) for a, b in ring] + [(.5, 0, 0)]; loc = np.array(loc); V = P[:, None] + Dn[:, None] * (loc[None, :, :1] * long) + X[:, None] * (loc[None, :, 1:2] * r) + U[:, None] * (loc[None, :, 2:] * r); f = []
    for k in range(4): a, b = 1 + k, 1 + (k + 1) % 4; f += [(0, b, a), (a, b, b + 4), (a, b + 4, a + 4), (a + 4, b + 4, 9)]
    F = (np.array(f)[None] + np.arange(n)[:, None, None] * 10).reshape(-1, 3); V = V.reshape(-1, 3); c = np.repeat(P, 10, 0); vol = np.einsum("nc,nc->n", V[F[:, 0]] - c[F[:, 0]], np.cross(V[F[:, 1]] - c[F[:, 0]], V[F[:, 2]] - c[F[:, 0]])).sum(); return V, F if vol > 0 else F[:, ::-1]
def without_ends(pieces):
    """Stitches and zip teeth go where the ends of the vest's collar went."""
    a, b = map(cKDTree, clothes.gone)
    for name, ps in pieces:
        if name in ("thread", "brass", "webbing"):
            for p in ps: V, F = np.asarray(p["V"], float), np.asarray(p["F"]); m = V[F].mean(1); d, e = a.query(m)[0], b.query(m)[0]; F = F[~((d < e) & (d < .009))]; k = len(p["F"]) - len(F); p["F"] = F; without_ends.n = getattr(without_ends, "n", 0) + k
    print("stitches and teeth inside the hood:", without_ends.n, "triangles cut", flush=True)
def corners(pieces):
    """Straps, metal and radio get darker where something lies close to them: under a keeper, behind a ring, in the bites of a buckle. The shade goes into the colours of their points."""
    import bake; low = [np.load(here / "build" / f"{g}_low.npz") for g in ("hoodie", "vest")]; occ = [(d[k + "/V"], d[k + "/F"]) for d in low for k in map(str, d["names"])] + [(p["V"], p["F"]) for n, ps in pieces if n != "thread" for p in ps]; o = np.cumsum([0] + [len(v) for v, _ in occ]); ray = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(np.concatenate([v for v, _ in occ]), np.concatenate([f + k for (_, f), k in zip(occ, o)]), process=False)); D = bake.sphere(72); REACH = .024
    for name, ps in pieces:
        if name in ("webbing", "reflective", "brass", "radio"):
            for p in ps:
                V = np.asarray(p["V"], float); N = p["N"] if "N" in p else writer.normals(V, p["F"]); hit, tot = np.zeros(len(V)), np.zeros(len(V))
                for d in D:
                    c = N @ d; k = np.nonzero(c > .08)[0]; loc, ri, _ = ray.intersects_location(V[k] + N[k] * .0005, np.repeat(d[None], len(k), 0), multiple_hits=False); tot[k] += c[k]; near = np.linalg.norm(loc - V[k][ri], axis=1); hit[k[ri]] += c[k[ri]] * np.clip(1 - near / REACH, 0, 1) ** .6
                ao = 1 - hit / np.maximum(tot, 1e-6); 
                if "face" in p: o_ = unit(np.array(p["face"], float)); fq = np.asarray(p["F"]); gn = unit(np.cross(V[fq[:, 1]] - V[fq[:, 0]], V[fq[:, 2]] - V[fq[:, 0]])); h_ = V @ o_; q_ = np.unique(fq[(gn @ o_ > .9995) & (h_[fq].min(1) > h_.max() - .0009)]); N = np.array(N); N[q_] = o_; p["N"] = N; ao[q_] = .97
                base = np.broadcast_to(np.asarray(p.get("c", [1., 1, 1]), float), (len(V), 3)); lo = p.get("least", dict(radio=.50, webbing=.30, reflective=.45).get(name, .30)); p["c"] = base * (lo + (1 - lo) * ao[:, None] ** 1.3)
                if name == "brass": p["uv1"] = np.stack([V[:, 0] + .7 * V[:, 2], V[:, 1] + .5 * V[:, 2]], 1)
        group(name, *ps)
def main():
    hold = lambda name, *p: hold.list.append((name, p)); hold.list = []
    t0 = time.time(); S = np.load(here / "build/straps.npz"); at = json.loads((here / "build/places.json").read_text()); G = hard.gear(); f = clothes(); print("clothes", round(time.time() - t0, 1), "s", flush=True); at_ = lambda n: np.array(at[n]["p"]); ride = lambda P, k="vest": extend(f[k](P)); one = lambda p, k="vest": extend(f[k](np.atleast_2d(p))).mean(0)
    # ---- things that swing get their own bones first
    for n, p, k in (("ringC", "ring_chest", "vest"), ("ringL", "ring_left", "vest"), ("ringR", "ring_right", "vest")): rider(n, at_(p), one(at_(p), k), at[p]["right"], "ring", .030)
    slot = at_("slider") + np.array(at["slider"]["out"]) * .0084 - np.array(at["slider"]["up"]) * .0012; rider("pull", slot, one(at_("slider")), at["slider"]["right"], "ring", .024)
    ra = at["radio"]; foot = at_("radio") + np.array(ra["right"]) * -.0102 + np.array(ra["up"]) * .0381; wr = one(at_("radio") - np.array(ra["out"]) * .02); rider("antenna", foot, wr, ra["up"], "whip", .085); hd = np.load(here / "build/hood_fit.npz"); CO = hard.cords(at, (hd["V"].astype(np.float64), hd["F"].astype(np.int64)))
    for n, k in (("cordL", "left"), ("cordR", "right")): rider(n, CO[k][4], one(CO[k][4], "hood"), [1, 0, 0], "cord", .05)
    # ---- webbing, tabs
    tone = dict(webbing=lin(33, 48, 72), webbing_light=lin(42, 61, 90), beige=lin(178, 152, 128), reflective=lin(190, 190, 188)); web, tab = [], []
    for k in sorted({k.split("/")[0] for k in S.files if k.endswith("/F")}): st, on = k.split("@"); V, F, uv = S[k + "/V"], S[k + "/F"], S[k + "/uv"]; p = dict(V=V, F=F, W=ride(V, on), uv=uv, uv1=uv, c=tone[st]); (tab if st == "reflective" else web).append(p)
    hold("webbing", *web); hold("reflective", *tab)
    # ---- thread
    st = [(S[f"thread_tan@{k}/P"], S[f"thread_tan@{k}/D"], S[f"thread_tan@{k}/U"], k, lin(196, 140, 74)) for k in ("vest", "waist")]; q = seams(S); st.append((*q, "vest", lin(206, 122, 48))); q2 = pack_seams(); ps = []
    for P, Dn, U, k, c in st: V, F = thread(P, Dn, U); ps.append(dict(V=V, F=F, W=ride(np.repeat(P, 10, 0), k), c=c))
    V, F = thread(*q2); pw = one(np.array([[0, 1.40, -.13], [.06, 1.33, -.12], [-.06, 1.33, -.12], [0, 1.25, -.12]])); ps.append(dict(V=V, F=F, W=pw, c=lin(206, 122, 48))); hold("thread", *ps); print("stitches", sum(len(p["V"]) // 10 for p in ps), round(time.time() - t0, 1), "s", flush=True)
    # ---- hard parts: every piece is stiff, so all its points share one set of weights
    stiff = lambda p, w, own=False: dict(V=p[0], F=p[1], N=p[2] if own and len(p) > 2 else writer.normals(p[0], p[1]), W=np.asarray(w)); B = np.eye(len(BONES)); brass = []
    for a, b, r in (("ring_chest", "dring", "ringC"), ("ring_left", "dring", "ringL"), ("ring_right", "dring", "ringR")): brass.append(stiff(hard.put(G[b], at[a]), B[IX[r]]))
    for a, b in (("hip_left", "hipring"), ("hip_right", "hipring"), ("hook", "belthook"), ("buckle_belt", "buckle_belt")): brass.append(dict(stiff(hard.put(G[b], at[a]), one(at_(a), "waist")), face=at[a]["out"]))
    brass.append(stiff(hard.put(G["droller"], at["ring_chest"]), one(at_("ring_chest"))))      # the roller the chest ring hangs from
    for a, b in (("buckle_chest", "buckle_chest"), ("slider", "zipslider"), ("stop", "zipstop")): brass.append(dict(stiff(hard.put(G[b], at[a]), one(at_(a))), face=at[a]["out"]))
    for a in ("eyelet_left", "eyelet_right"): brass.append(stiff(hard.put(G["eyelet"], at[a]), one(at_(a), "hood")))
    brass.append(stiff(hard.put(G["zippull"], at["slider"], 0, -.0012, .0086), B[IX["pull"]])); V, F = hard.teeth(G["ziptooth"], S, 44); k = len(V) // len(S["teeth/P"]); brass.append(dict(V=V, F=F, N=writer.normals(V, F), W=ride(np.repeat(S["teeth/P"], k, 0)), least=.72)); hold("brass", *brass)
    tone = dict(body=lin(40, 43, 49), mesh=lin(4, 4, 5), screws=lin(128, 128, 128), antenna=lin(30, 31, 35), knobs=lin(32, 33, 37), marks=lin(226, 226, 222), frame=lin(30, 31, 35), talk=lin(246, 126, 14), yellow=lin(212, 162, 48), clip=lin(24, 25, 27)); black = []
    for n, c in tone.items():
        p = hard.put(G["radio_" + n], ra, size=.96); w = np.repeat(extend(wr[None]), len(p[0]), 0)
        if n == "antenna": h = (p[0] - foot) @ unit(np.array(ra["up"])); b = ease(.011, .075, h)[:, None]; w = w * (1 - b) + B[IX["antenna"]] * b
        l = G["radio_" + n][0]; black.append(dict(stiff(p, w, True), c=c, uv1=np.stack([l[:, 0] + l[:, 2], l[:, 1] + .6 * l[:, 2]], 1)))
    hold("radio", *black); cs = []
    for n, k in (("cordL", "left"), ("cordR", "right")): V, F, uv = hard.tube(CO[k], .0036 * np.sqrt(np.clip(1 - np.clip((np.arange(len(CO[k])) - len(CO[k]) + 4.2) / 3.6, 0, .97) ** 2, 0, 1)), 14); h = np.repeat(np.arange(len(CO[k])), 14); h = np.r_[h, 0, len(CO[k]) - 1]; b = (ease(3, 30, h) * .96)[:, None]; cs.append(dict(V=V, F=F, W=ride(V, "hood") * (1 - b) + B[IX[n]] * b, uv1=uv, uv=uv, c=colours.OAT * 1.32))
    hold("cords", *cs); bd = []
    for s in "LR":
        m = np.load(here / "build" / f"sleeve{s}_mid.npz")
        for n, (V, F) in hard.badge(G, s, (m["V"].astype(np.float64), m["F"].astype(np.int64))).items(): a, b_ = J["arm" + s], J["fore" + s]; g = V @ unit(b_ - a); bd.append(dict(V=V, F=F, W=ride(V, "sleeve" + s), c=dict(badge_field=lin(24, 36, 66), badge_rim=lin(214, 158, 62), badge_bars=lin(226, 172, 70))[n], uv1=np.stack([V[:, 2], g], 1), uv=np.zeros((len(V), 2))))
    hold("badge", *bd); without_ends(hold.list); corners(hold.list); print("hard parts", round(time.time() - t0, 1), "s", flush=True)
    import visage; neck = visage.build(add, extend, f["hood"]); print('face', round(time.time() - t0, 1), 's', flush=True); hands(); under(neck); save(t0)
    if "--master" in sys.argv: master(t0)
def under(neck):
    """What lies under the vest: the hoodie's body and the tops of its sleeves, for the eye that looks in at an arm hole."""
    import fast_simplification; W = rig.BODY; own = W[:, [IX[k] for k in ("hips", "spine", "chest", "chest2", "clavL", "clavR", "armL", "armR", "rollL", "rollR")]].sum(1) > .55; keep = own & D["skin"] & (BV[:, 1] < 1.500) & (BV[:, 1] > 1.075); f = BT[keep[BT].all(1)]; N = writer.normals(BV, BT[D["skin"][BT].all(1)], weld=False); slack = np.linalg.norm(BV - J["armL"] * np.where(BV[:, :1] > 0, 1, 0) - J["armR"] * np.where(BV[:, :1] > 0, 0, 1), axis=1); keep &= (W[:, [IX[k] for k in ("armL", "armR", "rollL", "rollR")]].sum(1) < .985) | (slack < .16); from scipy.spatial import cKDTree; cover = np.zeros(len(BV), bool)
    for sd in "LR":      # where a sleeve lies, nothing is needed under it, except close to the sleeve's inner edge
        q = np.load(here / "build" / f"sleeve{sd}_mid.npz"); sv, sf = q["V"].astype(np.float64), q["F"]; e = np.sort(np.concatenate([sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]]), 1); e, c_ = np.unique(e, axis=0, return_counts=True); rim = sv[np.unique(e[c_ == 1])]; cover |= (cKDTree(sv).query(BV)[0] < .024) & (cKDTree(rim).query(BV)[0] > .016)
    L = colours.lines(); hole = np.minimum(*[cKDTree(L["arm" + sd]).query(BV)[0] for sd in "LR"]); keep &= ~cover & ((hole < .045) | ((BV[:, 1] > 1.44) & (np.abs(BV[:, 0]) < .13)))      # only round the arm holes and at the neck can anyone look in
    f = BT[keep[BT].all(1)]; V = BV - N * (.0095 + .004 * ease(.10, .02, slack))[:, None]; V = hard.tucked("L", hard.tucked("R", V)); u = np.unique(f); r = np.full(len(V), -1); r[u] = np.arange(len(u)); v, q = fast_simplification.simplify(V[u].astype(np.float32), r[f].astype(np.int32), target_count=min(6000, len(f) - 1)); v = v.astype(np.float64); j = cKDTree(BV).query(v)[1]; w = extend(W)[j]
    q = np.concatenate([q, neck["F"] + len(v)]); v = np.concatenate([v, neck["V"]]); w = np.concatenate([w, neck["W"]]); a = np.arctan2(v[:, 0], v[:, 2]) * .15; add("under", v, q, w, uv1=np.stack([a, v[:, 1]], 1), c=colours.OAT * .92)
def hands():
    """Forearms and hands of the body model, from inside the cuffs outward."""
    from body import B as BM; keep = np.zeros(len(BV), bool); UV = BM["triangle_uvs"].astype(np.float64)
    for s in "LR": a, b, c = J["arm" + s], J["fore" + s], J["hand" + s]; d = unit(c - b); own = rig.BODY[:, [IX[x + s] for x in ("arm", "roll", "fore", "wrist", "hand")] + [i for n, i in IX.items() if n[:-2] in rig.FING and n.endswith(s)]].sum(1) > .6; keep |= own & (np.linalg.norm(b - a) + (BV - b) @ d > .372)
    k = keep[BT].all(1) & D["skin"][BT].all(1); src, f, uv = writer.corners(BV, BT[k], np.stack([UV[..., 0], 1 - UV[..., 1]], -1)[k]); N = rig.unit(writer.normals(BV, BT[D["skin"][BT].all(1)], weld=False)) if hasattr(rig, "unit") else writer.normals(BV, BT[D["skin"][BT].all(1)], weld=False); under = sum(np.where(rig.BODY[:, [IX[x + s] for x in ("arm", "roll", "fore", "wrist", "hand")]].sum(1) > .5, (.0030 * ease(.1350, .1220, (BV - J["fore" + s]) @ unit(J["hand" + s] - J["fore" + s])) + .0070 * ease(.1180, .0920, (BV - J["fore" + s]) @ unit(J["hand" + s] - J["fore" + s]))), 0) for s in "LR"); BW = BV - N * under[:, None]; add("hands", BW[src], f, extend(rig.BODY)[src], uv=uv, N=N[src], tangents=True)
def save(t0):
    g = writer.File(); mats = [dict(name="plain", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.8))]; OUT.mkdir(exist_ok=True); g.save(OUT / "rescuer.glb", BONES, PAR, np.array(AT), ms, mats); ra = json.loads((here / "build/places.json").read_text())["radio"]; c2 = np.array(AT[IX["chest2"]]); d32 = np.radians(32); d = np.array([np.sin(d32), -np.cos(d32), 0]); palm = np.array([-np.cos(d32), -np.sin(d32), 0])      # how his left hand takes the radio: fingers across it to his right, palm on its face
    from scipy.spatial.transform import Rotation as Ro; fd = unit(np.array([-.90, .40, -.12])); out_ = unit(np.array(ra["out"])); pn = -out_ - fd * (-out_ @ fd); pn = unit(pn); A = np.stack([d, palm, np.cross(d, palm)], 1); B_ = np.stack([fd, pn, np.cross(fd, pn)], 1); radio = dict(p=(np.array(ra["p"]) + out_ * .0099 + fd * -.004 + unit(np.array(ra["right"])) * -.004 + unit(np.array(ra["up"])) * -.014 - c2).tolist(), q=Ro.from_matrix(B_ @ A.T).as_quat().tolist(), grip=(d * .088 + palm * .030).tolist())
    info = dict(radio=radio, bones=BONES, parents=PAR, riders=riders, rest=[[float(x) for x in a] for a in AT], floor=fit.FLOOR, weave=json.loads((here / "build/weave.json").read_text()), morphs=list(codes.NAMES), aim=list(__import__("visage").AIM)); (OUT / "rescuer.json").write_text(json.dumps(info)); print({m["name"]: len(m["F"]) for m in ms}); print("triangles", sum(len(m["F"]) for m in ms), "points", sum(len(m["V"]) for m in ms), "bones", len(BONES), "file MB", round((OUT / "rescuer.glb").stat().st_size / 1e6, 1), round(time.time() - t0, 1), "s")
def master(t0):
    """The same man for other programs: ordinary materials, pictures inside the file, colours of points in plain linear light."""
    from glb import embed; look = {"hoodie": ("hood", "sleeveL", "sleeveR", "waist"), "vest": ("vest", "pack"), "legs": ("trousers",), "boot": ("bootL", "bootR")}; mats, at_ = [], {}
    def mat(name, colour=(1, 1, 1, 1), rough=.8, metal=0.0, both=False, **k): mats.append(dict(name=name, doubleSided=both, pbrMetallicRoughness=dict(baseColorFactor=[float(c) for c in colour], metallicFactor=metal, roughnessFactor=rough), **k)); return len(mats) - 1
    for g, names in look.items(): i = mat(g, both=g in ("hoodie", "vest")); [at_.__setitem__(n, i) for n in names]
    at_["skin"] = mat("face", rough=.55); at_["hands"] = mat("arms", rough=.55); at_["webbing"] = at_["cords"] = at_["badge"] = at_["thread"] = at_["under"] = mat("cloth", rough=.8); at_["reflective"] = mat("reflective", rough=.35); at_["brass"] = mat("brass", (.80, .52, .20, 1), .33, 1.0); at_["radio"] = mat("plastic", rough=.46); at_["teeth"] = mat("teeth", rough=.3); at_["eyes"] = mat("eyes", rough=.08); at_["hair"] = at_["fuzz"] = mat("hair", rough=.55, both=True); g = writer.File(); keep = []
    for m in ms:
        if m["name"] == "shade": continue
        q = {k: v for k, v in m.items() if k not in ("c", "T")}; q["material"] = at_[m["name"]]
        if m["name"] in ("hair", "fuzz"):      # strips get their real width here; the page widens them itself
            sd = unit(np.cross(m["T"][:, :3], m["N"])); q["V"] = m["V"] + sd * (m["T"][:, 3] * m["uv"][:, 1] * 1.0)[:, None]; q["uv"] = np.zeros_like(m["uv"])
        if m["name"] == "eyes": a = np.linalg.norm(m["uv"], axis=1); r = np.minimum(a / 24.0 * .223, .49); q["uv"] = .5 + m["uv"] / np.maximum(a, 1e-6)[:, None] * r[:, None] * [1, -1]
        if "c" in m and m["name"] not in ("skin",): q["c"] = m["c"] ** 2 if m["c"].shape[1] == 4 and m["name"] != "skin" else m["c"]
        if "T" in m and m["name"] not in ("hair", "fuzz"): q["T"] = m["T"]
        keep.append(q)
    out_ = here / "play/dist"; out_.mkdir(exist_ok=True); f = out_ / "rescuer.glb"; g.save(f, BONES, PAR, np.array(AT), keep, mats); b = here / "build"; from PIL import Image
    from scipy.ndimage import distance_transform_edt; near = {}
    def wide(im, names):
        """Lets the colour run on past the edges of the cut pieces. From afar pictures are read at a smaller size, and the dark ground between the pieces would show as thin lines along the seams."""
        s = im.shape[0]
        if (names, s) not in near:
            on = np.zeros((s, s), np.uint8)
            for m in ms:
                if m["name"] in names: [cv2.fillConvexPoly(on, t, 1, cv2.LINE_8, 4) for t in np.round(m["uv"] * s * 16).astype(np.int32)[m["F"]]]
            near[names, s] = distance_transform_edt(on == 0, return_distances=False, return_indices=True)
        return im[tuple(near[names, s])]
    def jpg(n, most, q=92, names=()): im = Image.open(b / f"{n}.png").convert("RGB"); im = im.resize((most, most), Image.LANCZOS) if im.size[0] > most else im; im = Image.fromarray(wide(np.array(im), names)) if names else im; p = b / f"_m_{n}.jpg"; im.save(p, quality=q, subsampling=0); return str(p)
    embed(f, {**{at_[names[0]]: dict(base=jpg(g_ + "_base", 4096 if g_ != "boot" else 2048, names=names), normal=jpg(g_ + "_normal", 4096 if g_ in ("hoodie", "vest") else 2048, names=names), rough=jpg(g_ + "_orm", 2048, 88, names)) for g_, names in look.items()}, at_["skin"]: dict(base=jpg("skin2", 4096, names=("skin",))), at_["hands"]: dict(base=jpg("arms0", 2048, names=("hands",))), at_["eyes"]: dict(base=jpg("iris0", 512))}); print("master", round(f.stat().st_size / 1e6, 1), "MB", len(mats), "materials", round(time.time() - t0, 1), "s")
def pictures():
    from PIL import Image
    only = [x for x in sys.argv[1:] if x[0] != "-"]      # names behind the options: only these pictures
    def put(src, dst, q=90, most=None):
        if only and dst not in only: return
        im = Image.open(here / "build" / src).convert("RGB")
        if most and max(im.size) > most: im = im.resize((most, most), Image.LANCZOS)
        im.save(OUT / f"{dst}.webp", quality=q, method=4); print(dst, im.size, round((OUT / f"{dst}.webp").stat().st_size / 1e6, 2), "MB")
    for g in ("hoodie", "vest", "legs", "boot"): put(f"{g}_base.png", g + "_base", 88); put(f"{g}_normal.png", g + "_normal", 90, 4096 if g in ("hoodie", "vest") else 2048); put(f"{g}_orm.png", g + "_orm", 86, 2048)
    put("skin2.png", "face", 93); put("crease.png", "crease", 95); put("arms0.png", "arms", 92, 2048); put("iris0.png", "iris", 93)
    for n in ("fleece", "nylon", "webbing", "binding", "twill", "leather", "skin"): put(f"weave_{n}.png", "weave_" + n, 94)
if __name__ == "__main__":
    if "--pictures" in sys.argv: pictures()
    if "--only-pictures" not in sys.argv: main()

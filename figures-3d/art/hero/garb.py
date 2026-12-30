"""What he wears of cloth: a linen shirt (seen at neck and wrists), a woollen tunic down to the belt, and its skirt below.

The folds come from art/hero/drapery.py. Here the sheet is cut into the pieces a tailor would cut (front, back, two sleeves), each piece is laid flat so that the weave runs through it as it would, the pieces are
sewn together again with felled seams (a valley, the allowance lying to one side, and stitches of linen thread that are really there), and neck and cuffs are turned in so that the cloth has a thickness.

Two pictures work together: relief and gloss are the weave itself, repeated every 7 cm (first coordinates); the colour with sun, sweat, dirt and mending is painted once for the whole piece (second coordinates).
"""
import time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from PIL import Image
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import drapery
from kit import AT, BONES, ease, join, noise, normals, outward, piece, quads, unit
from tiles import OUT, SIZE
# L, a, b of the dyed wool; what sun, sweat and dirt do to it is the same for everybody
DYE = dict(farmer3=(50.0, 3.4, 13.8)); THREAD = (.62, .55, .42); LINEN = (.94, .90, .82)
ROUND = .0017      # half the thickness of a turned edge, metres
def split(A, F, f, which=None):
    """Cuts triangles along f = 0. A: everything the points carry, passed on to the new ones. which: only these triangles (their neighbours are divided along, so that nothing gapes)."""
    n = len(f); s = np.where(np.abs(f) < 1e-7, 0, np.sign(f)); E = np.concatenate([F[:, [1, 2]], F[:, [2, 0]], F[:, [0, 1]]]); cross = s[E[:, 0]] * s[E[:, 1]] < 0; cross &= True if which is None else np.tile(which, 3); key = np.sort(E, 1) @ np.array([n, 1]); hit = np.unique(key[cross]); new = np.full(len(key), -1)
    if len(hit) == 0: return A, F, np.arange(len(F))
    i = np.minimum(np.searchsorted(hit, key), len(hit) - 1); ok = hit[i] == key; new[ok] = n + i[ok]; a, b = hit // n, hit % n; t = f[a] / (f[a] - f[b]); A = {k: np.concatenate([v, v[a] * (1 - t).reshape(-1, *[1] * (v.ndim - 1)) + v[b] * t.reshape(-1, *[1] * (v.ndim - 1))]) for k, v in A.items()}
    N = new.reshape(3, -1).T; c = (N >= 0).sum(1); at = lambda M, m, k: M[m, k % 3]; m0 = np.nonzero(c == 0)[0]; m1 = np.nonzero(c == 1)[0]; k = N[m1].argmax(1); p, q, r, e = at(F, m1, k), at(F, m1, k + 1), at(F, m1, k + 2), at(N, m1, k); out = [F[m0], np.stack([p, q, e], 1), np.stack([p, e, r], 1)]; src = [m0, m1, m1]
    m2 = np.nonzero(c == 2)[0]; k = N[m2].argmin(1); p, q, r = at(F, m2, k), at(F, m2, k + 1), at(F, m2, k + 2); pq, pr = at(N, m2, k + 2), at(N, m2, k + 1); out += [np.stack([p, pq, pr], 1), np.stack([pq, q, r], 1), np.stack([pq, r, pr], 1)]; src += [m2] * 3
    return A, np.concatenate(out), np.concatenate(src)
def flatten(P, F, uv, rounds=14):
    """Lays a piece of cloth on the table: every triangle keeps its shape as well as it can (as rigid as possible)."""
    n = len(P); a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; x1 = np.linalg.norm(b - a, axis=1); ex = (b - a) / (x1[:, None] + 1e-12); x2 = ((c - a) * ex).sum(1); y2 = np.linalg.norm(c - a - x2[:, None] * ex, axis=1); X = np.zeros((len(F), 3, 2)); X[:, 1, 0], X[:, 2, 0], X[:, 2, 1] = x1, x2, y2; d = lambda q: ((q[F[:, 1], 0] - q[F[:, 0], 0]) * (q[F[:, 2], 1] - q[F[:, 0], 1]) - (q[F[:, 2], 0] - q[F[:, 0], 0]) * (q[F[:, 1], 1] - q[F[:, 0], 1])).sum(); first = uv if d(uv) > 0 else uv * [-1, 1]; uv = first; rows, cols, val, E = [], [], [], []
    for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; w = np.clip(((X[:, i] - X[:, k]) * (X[:, j] - X[:, k])).sum(1) / (x1 * y2 + 1e-12), .03, 6); I, Jj = F[:, i], F[:, j]; rows += [I, Jj, I, Jj]; cols += [I, Jj, Jj, I]; val += [w, w, -w, -w]; E.append((I, Jj, w, X[:, i] - X[:, j]))
    L = sparse.csc_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), (n, n)) + sparse.eye(n, format="csc") * 1e-8; lu = splu(L)
    for _ in range(rounds):
        M = sum(w[:, None, None] * np.einsum("ta,tb->tab", uv[I] - uv[Jj], q) for I, Jj, w, q in E); g = np.arctan2(M[:, 1, 0] - M[:, 0, 1], M[:, 0, 0] + M[:, 1, 1]); co, si = np.cos(g), np.sin(g); R = np.stack([np.stack([co, -si], 1), np.stack([si, co], 1)], 1); rhs = np.zeros((n, 2))
        for I, Jj, w, q in E: v = w[:, None] * np.einsum("tab,tb->ta", R, q); [np.add.at(rhs[:, k], I, v[:, k]) for k in (0, 1)]; [np.add.at(rhs[:, k], Jj, -v[:, k]) for k in (0, 1)]
        uv = np.stack([lu.solve(rhs[:, k] + 1e-8 * first[:, k]) for k in (0, 1)], 1)
    c0, c1 = uv.mean(0), first.mean(0); M = (first - c1).T @ (uv - c0); g = np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1]); R = np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]]); return (uv - c0) @ R.T
def chains(pairs):
    """Edges, in any order, become lines from end to end: [(points, closed)]."""
    nb = {}
    for a, b in np.unique(np.sort(pairs, 1), axis=0): nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    left = set(nb); out = []
    while left:
        ends = [q for q in left if len(nb[q]) != 2]; at = min(ends) if ends else min(left); line = [at]; left.discard(at)
        while True:
            go = [q for q in nb[line[-1]] if q in left]
            if not go: break
            line.append(go[0]); left.discard(go[0])
        out.append((np.array(line), len(line) > 3 and line[0] in nb[line[-1]] and not ends))
    return [q for q in out if len(q[0]) > 5]
def even(P, closed, step, *more):
    """A line of points with even spacing; more: whatever else the points carry."""
    if closed: P = np.concatenate([P, P[:1]]); more = [np.concatenate([q, q[:1]]) for q in more]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(int(round(s[-1] / step)), 4); t = np.linspace(0, s[-1], n + 1)[: n if closed else n + 1]; lay = lambda q: np.stack([np.interp(t, s, q[:, k]) for k in range(q.shape[1])], 1); return (lay(P), *[lay(q) for q in more])
def stitches(P, N, W, closed, long=.0056, gap=.0044, wide=.00125, high=.0008, seed=1, name="thread"):
    """Thread that goes in and out of the cloth along a line, by hand: no two stitches quite alike."""
    g = np.random.default_rng(seed); Q = np.concatenate([P, P[:1]]) if closed else P; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; k = int(s[-1] / (long + gap)); a = np.arange(k) / k * s[-1] + g.normal(0, .0005, k); b = a + long * g.uniform(.82, 1.15, k); get = lambda q, t: np.stack([np.interp(t, s, (np.concatenate([q, q[:1]]) if closed else q)[:, j]) for j in range(q.shape[1])], 1); p0, p1 = get(P, a), get(P, np.minimum(b, s[-1])); n = unit(get(N, (a + b) / 2)); t = unit(p1 - p0); side = np.cross(n, t); ang = g.normal(0, .10, k); ln = np.linalg.norm(p1 - p0, axis=1); mid = (p0 + p1) / 2 + side * g.normal(0, .0004, k)[:, None]; t = unit(t + side * ang[:, None]); side = np.cross(n, t)
    along, up, w = np.array([-.5, -.34, 0, .34, .5]), np.array([-.9, .35, 1, .35, -.9]) * high, np.array([.30, .85, 1, .85, .30]) * wide / 2; V = np.zeros((k, 5, 3, 3)); Nn = np.zeros_like(V)
    for i in range(5):
        for j, (x, y) in enumerate(((-1, -.35), (0, .55), (1, -.35))): V[:, i, j] = mid + t * (along[i] * ln)[:, None] + side * x * w[i] + n * (up[i] + y * w[i]); Nn[:, i, j] = unit(side * x * .85 + n * (.55 if x else 1) + t * along[i] * .9)
    f = np.array([(i * 3 + j, i * 3 + j + 1, i * 3 + j + 4, i * 3 + j + 3) for i in range(4) for j in range(2)]); f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]); F = (np.arange(k)[:, None, None] * 15 + f[None]).reshape(-1, 3); V, Nn = V.reshape(-1, 3), Nn.reshape(-1, 3); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); F = F if (fn * Nn[F].mean(1)).sum() > 0 else F[:, ::-1]; uv = np.stack([np.tile(np.repeat(along * long, 3), k), np.tile([0, .001, .002], 5 * k)], 1) / SIZE["linen"]; c = np.repeat(np.array(THREAD) * g.uniform(.72, 1.06, (k, 1)), 15, 0); return piece(name, "linen", V, F, uv, c, np.repeat(get(W, (a + b) / 2), 15, 0), Nn)
def spread(who, V, F, part):
    """How far each point follows each bone: like the earlier tunic at that place, evened out; at the belt the hips alone."""
    d = who.d; m = d["wear_pid"] == who.keys.index("main"); D = np.zeros((m.sum(), len(BONES))); np.add.at(D, (np.arange(m.sum())[:, None], d["wear_J"][m]), d["wear_W"][m] / 255.0); r, i = cKDTree(d["wear_V"][m] * who.S).query(V, k=8); w = 1 / (r + .006) ** 2; W = np.einsum("nk,nkb->nb", w / w.sum(1, keepdims=True), D[i]); n = len(V); e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A = sparse.csr_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)); A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(14): W = .45 * W + .55 * (A @ W)
    top = drapery.CUT[who.name]["belt"] + .016; low = (ease(top + .096, top + .014, V[:, 1]) * (part == 0) * ease(.30, .24, np.abs(V[:, 0])))[:, None]; H = np.zeros(len(BONES)); H[AT["hips"]] = 1; return W * (1 - low) + H * low
def tunic(who):
    """Front, back and sleeves, sewn. Leaves the rims of neck and cuffs in who.rim for the shirt."""
    t0 = time.time(); d = who.fall = drapery.fall(who); J = who.J; Q = d["tunic_Q"]; F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); V, flat, part = d["tunic_V"], d["tunic_flat"], d["tunic_part"]; F = outward(flat, F, np.c_[flat[:, 0] * .55, flat[:, 1], flat[:, 2] * 0]); W = spread(who, V, F, part); Nf = normals(flat, F); zs = J["armL"][2] - .004
    # ---- Where the pieces meet: the shoulder and the sides (a plane between front and back), the armholes, the line under each arm
    A = dict(V=V, flat=flat, W=W, side=flat[:, 2] - zs); arms = {}
    from wardrobe import WEAR
    tt, rr = np.array(WEAR[who.name]["main"]["sleeve"]).T
    for k, sg in (("L", 1), ("R", -1)):
        a, b = J["arm" + k], J["hand" + k]; L = np.linalg.norm(b - a); u = (b - a) / L; q = flat - a; s = q @ u; ez = unit(np.array([0, 0, 1.0]) - u * u[2]); dn = np.cross(u, ez) * 1.0; dn = dn if dn[1] < 0 else -dn; dist = np.linalg.norm(q - np.outer(s, u), axis=1); near = (flat[:, 0] * sg > 0) & (np.abs(flat[:, 2] - zs) < .022) & (Nf[:, 1] < -.55) & (s < .5 * L) & (q @ dn > .4 * np.interp(s / L, tt, rr) * who.S) & (flat[:, 1] < a[1] - .03); c = flat[near][flat[near][:, 1].argmax()]; top = np.array([a[0] + sg * .030, a[1] + .085, zs]); line = top - c; nn = unit(np.array([line[1], -line[0], 0]) * sg); nn = nn if nn[0] * sg > 0 else -nn; f1 = (flat - c) @ nn + .004; f2 = np.interp(s / L, tt, rr) * who.S + .013 - dist; m = np.clip(.5 + .5 * (f2 - f1) / .016, 0, 1); A["arm" + k] = np.where(flat[:, 0] * sg > .06, f2 * (1 - m) + f1 * m - .016 * m * (1 - m), -.2); A["under" + k] = q @ ez; A["top" + k] = -(q @ dn); A["way" + k] = s; arms[k] = (a, u, L, c)
    pits = [arms[k][3] * [sg, 1, 1] for k, sg in (("L", 1), ("R", -1))]; assert np.linalg.norm(pits[0] - pits[1]) < .025, f"the armpits were not found at the same place: {pits}"      # both sides are cut alike
    who.pit = {k: arms[k][3] for k in "LR"}; cen = lambda k: A[k][F].mean(1)
    for k in "LR":
        for at in (0, -.0100, -.0080, -.0052, -.0024, .0030): A, F, _ = split(A, F, A["arm" + k] - at); A["arm" + k][np.abs(A["arm" + k] - at) < 1e-7] = at
    for at in (0, -.0100, -.0080, -.0052, -.0024, .0030): A, F, _ = split(A, F, A["side"] - at, (np.maximum(A["armL"], A["armR"])[F].mean(1) < 0)); A["side"][np.abs(A["side"] - at) < 1e-7] = at
    for k in "LR": A, F, _ = split(A, F, A["under" + k], (cen("arm" + k) > 0) & (cen("top" + k) < 0)); A["under" + k][np.abs(A["under" + k]) < 1e-7] = 0
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; arm = np.where(cen("armL") > 0, 1, np.where(cen("armR") > 0, 2, 0)); kind = np.where(arm > 0, arm + 1, np.where(cen("side") > 0, 0, 1))      # 0 front, 1 back, 2 left sleeve, 3 right sleeve
    # ---- The seams: a valley, on one side of it the allowance, folded over and sewn down
    fold = lambda f: np.interp(f, [-.0112, -.0100, -.0080, -.0052, -.0024, 0, .0030, .0060], [0, .0003, .0012, .0009, .0012, -.0013, .0005, 0]); N = normals(A["V"], F); arm_f = np.maximum(A["armL"], A["armR"]); lift = fold(arm_f) + fold(A["side"]) * ease(.003, -.009, arm_f); V0 = A["V"].copy(); A["V"] = A["V"] + N * lift[:, None]; seams = []
    ed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); N = normals(A["V"], F)
    for k in ("armL", "armR", "side"):
        f = np.abs(A[k] + .0052) < 1e-6; f &= (arm_f < -.004) if k == "side" else True
        for line, closed in chains(ed[f[ed].all(1)]): seams.append((k, line, closed))
    # ---- The true edges of the cloth: neck, cuffs, and the lower edge under the belt
    key = np.sort(ed, 1) @ np.array([len(A["V"]), 1]); _, first, count = np.unique(key, return_index=True, return_counts=True); rim = ed[first[count == 1]]; own = np.tile(np.arange(len(F)), 3)[first[count == 1]]; loops = [(q, c) for q, c in chains(rim) if c]; name_of = {}
    for q, _ in loops: m = A["V"][q].mean(0); name_of["neck" if m[1] > 1.35 else "cuffL" if m[0] > .2 else "cuffR" if m[0] < -.2 else "foot"] = q
    edge = {k: A["V"][q] for k, q in name_of.items()}
    # ---- Every piece laid flat; where pieces meet, points are doubled
    sign = np.zeros(len(F), int)
    for j, k in ((2, "L"), (3, "R")): m = kind == j; sign[m] = np.where(cen("under" + k)[m] > 0, 1, -1)
    on = np.zeros((len(A["V"]), 2), bool); on[:, 0], on[:, 1] = (A["underL"] == 0) & (A["topL"] < 0), (A["underR"] == 0) & (A["topR"] < 0); cut = np.stack([np.where((kind == 2) & on[F[:, j], 0] | (kind == 3) & on[F[:, j], 1], sign, 0) for j in range(3)], 1); code = (F * 4 + kind[:, None]) * 3 + cut + 1; u, inv = np.unique(code, return_inverse=True); G = inv.reshape(-1, 3); src, kd, half = u // 12, u // 3 % 4, u % 3 - 1; pt = {k: v[src] for k, v in A.items()}; uv = np.zeros((len(u), 2)); box = []
    for j in range(4):
        m = kd == j; r = np.full(len(u), -1); r[m] = np.arange(m.sum()); p = pt["flat"][m]
        if j < 2: a0 = np.arctan2(p[:, 0], (p[:, 2]) * (1 if j == 0 else -1) + .10); init = np.stack([a0 * .24, p[:, 1]], 1)
        else: k = "LR"[j - 2]; ang = np.arctan2(pt["under" + k][m], pt["top" + k][m]); h = half[m]; ang = np.where(h != 0, h * np.pi, ang); init = np.stack([pt["way" + k][m], ang * .075], 1)
        uv[m] = flatten(p, r[G[kind == j]], init); box.append((uv[m].min(0), uv[m].max(0)))
    a = pt["V"]; e = G[:, [0, 1]]; real, laid = np.linalg.norm(pt["flat"][e[:, 0]] - pt["flat"][e[:, 1]], axis=1), np.linalg.norm(uv[e[:, 0]] - uv[e[:, 1]], axis=1); worst = np.percentile(np.abs(laid / np.maximum(real, 1e-4) - 1)[real > .003], [50, 95])
    # The four pieces side by side in one picture, a finger apart
    room = .012; w = [b[1][0] - b[0][0] for b in box]; h = [b[1][1] - b[0][1] for b in box]; x1 = max(w[0], w[2]) + 2 * room; y1 = max(h[0], h[1]) + 2 * room; at = [(room, room), (x1 + room, room), (room, y1 + room), (x1 + room, y1 + room)]; wide, high = x1 + max(w[1], w[3]) + 2 * room, y1 + max(h[2], h[3]) + 2 * room; big = max(wide, high); uv1 = np.zeros_like(uv)
    for j in range(4): m = kd == j; q = uv[m] - box[j][0]; uv1[m] = (np.stack([q[:, 0], h[j] - q[:, 1]], 1) + at[j]) / big
    # ---- Edges turned in: round the edge and back on the inside
    where = np.zeros(len(F), dtype=object); extra = []; Nw = normals(A["V"], F); look = cKDTree(A["V"]); who.rim = {}
    for k, r in name_of.items():
        mine = np.isin(rim, r).all(1); E, T = rim[mine], own[mine]; opp = np.array([[q for q in F[t] if q not in e_][0] for e_, t in zip(E, T)]); out = np.zeros((len(A["V"]), 3)); step = np.zeros((len(u), 2)); mid = A["V"][E].mean(1) - A["V"][opp]; [np.add.at(out, E[:, j], mid) for j in (0, 1)]
        col = {(int(F[t, j]), int(t)): int(G[t, j]) for t in T for j in range(3)}; ge = np.array([[col[(int(e_[0]), int(t))], col[(int(e_[1]), int(t))]] for e_, t in zip(E, T)]); go = np.array([col[(int(o), int(t))] for o, t in zip(opp, T)]); duv = uv[ge].mean(1) - uv[go]; [np.add.at(step, ge[:, j], duv) for j in (0, 1)]
        gs = np.unique(ge); vs = src[gs]; loop = r; back = {int(q): i for i, q in enumerate(loop)}; P = A["V"][loop]; Nn = Nw[loop]; along = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)); o = out[loop]; Nn = unit(gaussian_filter1d(Nn, 2, axis=0, mode="wrap")); o = unit(o - (o * Nn).sum(1, keepdims=True) * Nn); o = unit(o - (o * along).sum(1, keepdims=True) * along); o = unit(gaussian_filter1d(o, 2, axis=0, mode="wrap")); who.rim[k] = dict(P=P, N=Nn, T=o, W=A["W"][loop]); i = np.array([back[int(q)] for q in vs]); rows = []; way = []
        if k == "foot":      # on behind the belt
            ra, rb, rz = drapery.CUT[who.name]["ring"]; th = np.arctan2(P[:, 0] / ra, (P[:, 2] - rz) / rb); yb = drapery.CUT[who.name]["belt"]; rows = [np.stack([(ra - e_) * np.sin(th), np.full(len(th), yb + y_), (rb - e_) * np.cos(th) + rz], 1) for y_, e_ in ((.018, .0002), (.008, .0015), (-.004, .0020))]; way = [.006, .016, .026]; del who.rim[k]
        for ph in (45, 90, 135, 180) if k != "foot" else (): g = np.radians(ph); rows.append(P + o * ROUND * np.sin(g) - Nn * ROUND * (1 - np.cos(g))); way.append(ROUND * g)
        for back_ in (.006, .014, .026) if k != "foot" else (): q = P - o * back_; j = look.query(q)[1]; nn = unit(gaussian_filter1d(Nw[j], 2, axis=0, mode="wrap")); q = q - ((q - A["V"][j]) * nn).sum(1, keepdims=True) * nn - nn * ROUND * 2.1; rows.append(gaussian_filter1d(q, 1.2, axis=0, mode="wrap")); way.append(ROUND * np.pi + back_)
        R = len(rows); base = len(pt["V"]) + sum(len(q["V"]) for q in extra); uvd = unit(step[gs]); X = np.concatenate([q[i] for q in rows]); m = len(gs); num = {int(q): j for j, q in enumerate(gs)}; ring = lambda r_, q: q if r_ == 0 else base + (r_ - 1) * m + np.array([num[int(t)] for t in q]); f = []
        for r_ in range(R): a0, b0, a1, b1 = ring(r_, ge[:, 0]), ring(r_, ge[:, 1]), ring(r_ + 1, ge[:, 0]), ring(r_ + 1, ge[:, 1]); f += [np.stack([b0, a0, a1], 1), np.stack([b0, a1, b1], 1)]
        inner = np.repeat([.42, .30, .25] if k == "foot" else [1, .96, .86, .74, .62, .50, .42], m); extra.append(dict(V=X, F=np.concatenate(f), uv=np.concatenate([uv[gs] + uvd * q for q in way]), uv1=np.tile(uv1[gs], (R, 1)), W=np.tile(pt["W"][gs], (R, 1)), c=inner))
    V = np.concatenate([pt["V"]] + [q["V"] for q in extra]); G = np.concatenate([G] + [q["F"] for q in extra]); uv0 = np.concatenate([uv] + [q["uv"] for q in extra]) / SIZE["wool"]; uv1_ = np.concatenate([uv1] + [q["uv1"] for q in extra]); W = np.concatenate([pt["W"]] + [q["W"] for q in extra]); yt = drapery.CUT[who.name]["belt"] + drapery.CUT[who.name]["high"] / 2; tucked = 1 - .55 * ease(yt + .020, yt + .006, pt["V"][:, 1]) * (np.maximum(pt["armL"], pt["armR"]) < 0) * (np.abs(pt["V"][:, 0]) < .3); c = np.concatenate([tucked] + [q["c"] for q in extra]); N = normals(V, G, True); who.cloth = dict(pt=pt, uv=uv, uv1=uv1, G=G[: len(F)], kind=kind, big=big, edge=edge, arms=arms); out = [piece("tunic", "tunic", V, G, uv0, np.repeat(c[:, None], 3, 1), W, N, uv1_)]
    # ---- Thread
    Nv = normals(A["V"], F); th = []
    for i, (k, line, closed) in enumerate(seams): P, Nn, Wn = even(A["V"][line], closed, .002, Nv[line], A["W"][line]); th.append(stitches(gaussian_filter1d(P, 1.5, axis=0, mode="wrap" if closed else "nearest"), Nn, Wn, closed, seed=i))
    for i, k in enumerate(who.rim): r = who.rim[k]; P, Nn, Wn, T = even(r["P"], True, .002, r["N"], r["W"], r["T"]); q = P - T * (.0085 if k == "neck" else .0075); j = look.query(q, k=3)[1]; pl = A["V"][j].mean(1); nn = unit(Nv[j].mean(1)); q = q - ((q - pl) * nn).sum(1, keepdims=True) * nn; th.append(stitches(gaussian_filter1d(q, 1.5, axis=0, mode="wrap"), nn, Wn, True, seed=20 + i, long=.0048, gap=.0050))
    out.append(join(*th)); print(f"      tunic: {len(V)} points, {len(G)} triangles, {len(out[1]['V']) // 15} stitches; laid flat within {worst[0] * 100:.1f}% (95 of 100: {worst[1] * 100:.0f}%); one picture shows {big:.2f} m; {time.time() - t0:.1f} s"); return out
def shirt(who):
    """Linen that shows a finger's width at the neck and the wrists; it lies on the skin and closes the gap under the wool."""
    out = []; sk = who.skin; tr = who.tree; Ns = who.d["skin_N"]; d = who.d; Ws = np.zeros((len(sk), len(BONES))); np.add.at(Ws, (np.arange(len(sk))[:, None], d["skin_J"]), d["skin_W"] / 255.0)
    def lie(q, off):
        """Onto the skin, `off` above it."""
        r, j = tr.query(q, k=6); w = 1 / (r + .002) ** 2; w /= w.sum(1, keepdims=True); p = (sk[j] * w[..., None]).sum(1); n = unit((Ns[j] * w[..., None]).sum(1)); return q - ((q - p) * n).sum(1, keepdims=True) * n + n * np.reshape(off, (-1, 1)), n, (Ws[j] * w[..., None]).sum(1)
    for k, r in who.rim.items():
        P, N, T, W = even(r["P"], True, .0030, r["N"], r["T"], r["W"]); m = len(P); neck = k == "neck"; th = np.arange(m) / m; hang = noise(P, .045, 7) * .0011 + noise(P, .012, 8) * .0004; tall = (.0100 if neck else .0190) + hang * (1 if neck else 1.8); wave = noise(np.stack([np.cos(th * 6.2832), np.sin(th * 6.2832)], 1) * (.30 if neck else .12), .034, 9); rows, off = [], []; rip = .0007 if neck else .0014; base = .0030 if neck else .0052
        for s, o in ((-.026, base), (-.016, base), (-.008, base), (-.001, base), (.45, base), (.8, base), (1.0, base - .0002), (1.07, base - .0009), (1.0, base - .0019), (.6, base - .0021 if neck else .0022), (-.004, .0012), (-.014, .0008)):
            s_ = tall * s if s > .05 else np.full(m, s); fade = 1 if s <= .05 else 1 - .45 * min(s, 1); q, n, ws = lie(P + T * s_[:, None], o + rip * wave * fade * (1 if len(rows) < 8 else .4)); rows.append(gaussian_filter1d(q, .8, axis=0, mode="wrap")); off.append(ws)
        R = len(rows); X = np.stack(rows); X = np.concatenate([X, X[:, :1]], 1); w = np.stack(off) * .55 + W[None] * .45; w = np.concatenate([w, w[:, :1]], 1); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.concatenate([P, P[:1]]), axis=0), axis=1))]; v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=2).mean(1))]; uv = np.stack([np.tile(s, R), np.repeat(v, m + 1)], 1) / SIZE["linen"]
        F = quads(R, m + 1); Vv = X.reshape(-1, 3); f0 = F[(F < 5 * (m + 1)).all(1)]; out_ = lie(Vv[f0].mean(1), 0)[1]; F = F if (np.cross(Vv[f0[:, 1]] - Vv[f0[:, 0]], Vv[f0[:, 2]] - Vv[f0[:, 0]]) * out_).sum() > 0 else F[:, ::-1]
        dirt = 1 - (.10 + .10 * np.clip(noise(Vv, .02, 11), -1, 1)) * (1.0 if neck else 1.3); shade = np.repeat([.4, .5, .62, .80, .95, 1, 1, .98, .85, .6, .4, .3], m + 1); c = np.array(LINEN) * (dirt * shade)[:, None]; c[:, 2] *= .96; out.append(piece("shirt", "linen", Vv, F, uv, c, w.reshape(-1, len(BONES)), normals(Vv, F, True)))
        q, n, ws = lie(P + T * (tall * .55)[:, None], base + .0002); ps = stitches(gaussian_filter1d(q, 1.2, axis=0, mode="wrap"), n, W * .45 + ws * .55, True, long=.0026, gap=.0030, wide=.0006, high=.00035, seed=40, name="shirt"); ps["c"][:, :3] = np.minimum(ps["c"][:, :3] * 1.25, 1); out.append(ps)
    return [join(*out)]
def skirt(who):
    """The skirt of the tunic: a grid of 144 x 36 cells, column 0 in front, running to his left, row 0 under the belt. Second coordinates = place in the grid; the cloth of the game takes hold there."""
    d = who.fall; C, R = drapery.COLUMNS, drapery.ROWS; X = d["skirt_V"]; wide = d["skirt_wide"]; cut = drapery.CUT[who.name]; X = np.concatenate([X, X[:, :1]], 1); cc = np.arange(C + 1); half = np.minimum(cc, C - cc) / C; down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, :-1], axis=0), axis=2).mean(1))]; uv = np.stack([half[None] * wide[:, None], np.repeat(down[:, None], C + 1, 1)], 2) / SIZE["wool"]; uv1 = np.stack(np.broadcast_arrays(cc[None] / C, np.arange(R + 1)[:, None] / R), 2)
    F = quads(R + 1, C + 1); Vv = X.reshape(-1, 3); mid = np.array([0, 0, cut["ring"][2]]) + np.c_[Vv[:, 0] * 0, Vv[:, 1], Vv[:, 0] * 0]; F = outward(Vv, F, mid); N = normals(Vv, F, True).reshape(R + 1, C + 1, 3); n = unit(N[-1] * [1, 0, 1]); hem = X[-1]; k = 21 / 1000 / (down[-1] / R); lo = int(R - k); fr = R - k - lo; up = X[lo] * (1 - fr) + X[lo + 1] * fr
    more = [hem - n * .0016 + [0, -.0016, 0], hem - n * .0034 + [0, .0006, 0], up - unit(N[lo]) * .0036]; X = np.concatenate([X, np.stack(more)]); uv = np.concatenate([uv, np.stack([uv[-1] + [0, .0025 / SIZE["wool"]], uv[-1] + [0, .005 / SIZE["wool"]], uv[-1] + [0, .026 / SIZE["wool"]]])]); uv1 = np.concatenate([uv1, np.stack([uv1[R], uv1[R], uv1[R] * [1, 0] + [0, (R - k) / R]])]); F = quads(R + 4, C + 1); f0 = quads(R + 1, C + 1); flip = (outward(Vv, f0, mid) != f0).any(); F = F[:, ::-1] if flip else F; Vv = X.reshape(-1, 3)
    t = np.clip((cut["belt"] - Vv[:, 1]) / (cut["belt"] - cut["hem"]), 0, 1); left = ease(-.095, .095, Vv[:, 0]); W = np.zeros((len(Vv), len(BONES))); th = .86 * ease(.03, .50, t); sh = .24 * ease(.62, 1, t)
    for s, q in (("L", left), ("R", 1 - left)): W[:, AT["thigh" + s]] = th * q * (1 - sh); W[:, AT["shin" + s]] = th * q * sh
    W[:, AT["hips"]] = 1 - W.sum(1); c = np.ones(len(Vv)); c[-(C + 1):] = .5; c[-2 * (C + 1):-(C + 1)] = .75; c *= .72 + .28 * ease(0, .05, t); return [piece("skirt", "skirt", Vv, F, uv.reshape(-1, 2), np.repeat(c[:, None], 3, 1), W, normals(Vv, F, True), uv1.reshape(-1, 2))]
# ---------------------------------------------------------------- colour
def yarn(seed=5, n=1024):
    """Uneven thread: streaks along warp and weft, 40 cm of cloth, repeating."""
    g = np.random.default_rng(seed); out = 0
    for sx, sy, k in ((1.1, 60, 1.0), (55, 1.2, .9), (2.6, 110, .8), (120, 2.4, .7), (1.0, 1.0, .5)): q = np.tile(g.normal(size=(n, n)).astype(np.float32), (2, 2)); q = cv2.GaussianBlur(np.roll(q, n // 2, (0, 1)), (0, 0), sigmaX=sx, sigmaY=sy)[n // 2:n // 2 + n, n // 2:n // 2 + n]; out = out + k * q / q.std()
    return out / out.std()
def weave(u, v, px):
    """The weave and its thread at places u, v (metres) of the cloth; px: metres a point of the picture covers."""
    im = np.asarray(Image.open(OUT / "wool.jpg").convert("L")).astype(np.float32); n = int(np.clip(SIZE["wool"] / px * 1.6, 64, 1024)); im = cv2.resize(np.tile(im, (3, 3)), (3 * n, 3 * n), interpolation=cv2.INTER_AREA)[n:2 * n, n:2 * n]; im = (im - im.mean()) / im.std(); y = yarn(); look = lambda a, m: cv2.remap(np.pad(a, ((0, 1), (0, 1)), mode="wrap"), (u / m % 1 * a.shape[1]).astype(np.float32), (v / m % 1 * a.shape[0]).astype(np.float32), cv2.INTER_LINEAR); return look(im, SIZE["wool"]), look(y, .40)
def small(P, *a, k=4):
    """Noise at a quarter of the resolution, then enlarged: it is soft anyway."""
    return cv2.resize(noise(P[::k, ::k], *a).astype(np.float32), P.shape[1::-1], interpolation=cv2.INTER_LINEAR)
def dots(h, w, n, big, seed, where=None, wrap=True):
    """Splashes: n round spots with sizes up to `big` points, soft at the rim."""
    g = np.random.default_rng(seed); im = np.zeros((h, w), np.float32); r = big * g.power(.45, n) + .7; x, y = g.uniform(0, w, n), g.uniform(0, h, n)
    if where is not None: ok = g.uniform(0, 1, n) < where[y.astype(int), x.astype(int)]; x, y, r = x[ok], y[ok], r[ok]
    for a, b, c in zip(x, y, r): cv2.ellipse(im, ((float(a), float(b)), (float(2 * c * g.uniform(.7, 1)), float(2 * c * g.uniform(1, 1.7))), float(g.uniform(0, 180))), float(g.uniform(.45, 1)), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(im, (0, 0), .8)
def save(lab, f): rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB); OUT.mkdir(exist_ok=True); Image.fromarray((np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8)).save(OUT / f, quality=93, subsampling=0)
def dye_tunic(who, size=2048):
    """The colour of the tunic: wool as it grew, faded where the sun stands on it, dark where he sweats, dirty where the hands are, thin where it rubs."""
    import raster
    t0 = time.time(); c = who.cloth; G, uv, uv1, pt = c["G"], c["uv"], c["uv1"], c["pt"]; tid, bar = raster.fill(uv1[G] * size, size, size); on = tid >= 0; far, (iy, ix) = distance_transform_edt(~on, return_indices=True); idx = G[np.maximum(tid, 0)]; mix = lambda a: ((a[idx] * bar[..., None]).sum(2) if a.ndim == 2 else (a[idx] * bar).sum(2)).astype(np.float32)[iy, ix]; flat, V = mix(pt["flat"]), mix(pt["V"]); N = mix(normals(pt["V"], G, True)); q = mix(uv); tw, yr = weave(q[..., 0], q[..., 1], c["big"] / size); L0, a0, b0 = DYE[who.name]; lab = np.zeros((size, size, 3), np.float32) + np.array([L0, a0, b0], np.float32); add = lambda v, m: lab.__iadd__(np.array(v, np.float32) * m[..., None]); n = lambda s, seed: small(flat, s, seed)
    add((3.4, 0, 0), tw); add((1.15, .15, .3), yr); add((1.5, .1, .3), n(.0045, 30)); add((1.7, .2, .5), n(.13, 1)); add((1.2, .0, .3), n(.035, 2)); x, y, z = V[..., 0], V[..., 1], V[..., 2]; J = who.J
    fade = ease(.25, .95, N[..., 1]) * ease(1.28, 1.44, y); add((6.5, -.8, -1.5), fade * (.85 + .25 * n(.05, 3)))
    near = lambda k: cv2.resize(cKDTree(c["edge"][k]).query(V[::4, ::4].reshape(-1, 3))[0].reshape(V[::4, ::4].shape[:2]).astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR); neck, cuff = near("neck"), np.minimum(near("cuffL"), near("cuffR")); back = ease(.02, -.05, z)
    add((-8.0, .6, 1.0), ease(.050, .004, neck + .010 * n(.03, 4)) * (.7 + .5 * back)); add((-9.0, .4, .5), ease(.085, .0, cuff + .016 * n(.03, 5))); add((-6, .2, .5), ease(.12, .02, cuff + .03 * n(.05, 6)) * ease(-.2, 1.2, n(.012, 7)))
    for k in "LR":
        pit = np.linalg.norm(flat - who.pit[k], axis=-1); add((-6.5, .5, 1.5), ease(.105, .035, pit + .016 * n(.04, 8))); add((2.0, -.2, .0), np.exp(-((pit + .016 * n(.04, 8) - .108) / .006) ** 2) * .8)      # salt where it dried
        e = J["fore" + k] if "fore" + k in J else (J["arm" + k] + J["hand" + k]) / 2; el = np.linalg.norm(V - (e + np.array([0, -.02, -.035])), axis=-1); add((6.0, -.9, -2.0), ease(.075, .015, el + .012 * n(.02, 9))); add((-4, 0, 0), ease(.095, .06, el) * ease(.0, 1.4, n(.009, 10)) * .8)
    spine = ease(.10, .0, np.abs(x)) * back * ease(1.12, 1.22, y) * ease(1.44, 1.36, y); add((-4.0, .4, .8), spine * (.8 + .4 * n(.04, 11))); belly = ease(.0, .06, z) * ease(1.34, 1.18, y) * (np.abs(x) < .24); add((-5.0, .3, .6), belly * ease(.2, 1.7, n(.045, 12))); spots = dots(size, size, 520, 7 * size / 2048, 3, belly * .8 + .10); add((-7.0, .5, .8), spots)
    seam = np.minimum(np.abs(np.maximum(mix(pt["armL"]), mix(pt["armR"]))), np.where(np.maximum(mix(pt["armL"]), mix(pt["armR"])) < 0, np.abs(mix(pt["side"])), 1)); add((-13, 0, 0), ease(.0016, .0002, seam)); f = np.maximum(mix(pt["armL"]), mix(pt["armR"])); f2 = np.where(f < 0, mix(pt["side"]), 1); ridge = lambda q: np.exp(-((q + .0024) / .0012) ** 2) + np.exp(-((q + .0080) / .0012) ** 2); add((4.5, -.3, -.6), np.maximum(ridge(f), ridge(f2)) * (.6 + .3 * yr)); add((6.5, -.5, -1), ease(.0035, .0, np.minimum(neck, cuff)) * (.7 + .3 * tw)); pill = dots(size, size, 5200, 1.9 * size / 2048, 4, .25 + .75 * ease(.10, .02, np.min([np.linalg.norm(flat - who.pit[k], axis=-1) for k in "LR"], 0))); add((4.0, -.3, -.8), pill); lab[..., 0] = np.clip(lab[..., 0], 14, 78); save(lab, f"{who.name}_tunic.jpg"); print(f"      colour of the tunic: {size} points, {c['big'] / size * 1000:.2f} mm each, {time.time() - t0:.0f} s")
def dye_skirt(who, w=4096, h=1152):
    """The colour of the skirt, on the grid: mud thrown up from the road, hands wiped on the thighs, a worn hem. No folds: those are for the cloth itself."""
    t0 = time.time(); d = who.fall; wide = d["skirt_wide"]; X = d["skirt_V"]; long = np.linalg.norm(np.diff(X, axis=0), axis=2).mean(1).sum(); u = (np.arange(w) + .5) / w; v = (np.arange(h) + .5) / h; wd = np.interp(v, np.linspace(0, 1, len(wide)), wide); U = (np.minimum(u, 1 - u)[None] * wd[:, None]).astype(np.float32); Vv = np.repeat((v * long)[:, None], w, 1).astype(np.float32); tw, yr = weave(U, Vv, float(wd.mean() / w)); th = u * 2 * np.pi; up = long - Vv; P = np.stack([np.sin(th)[None] * wd[:, None] / 6.2832, Vv, np.cos(th)[None] * wd[:, None] / 6.2832], 2).astype(np.float32); n = lambda s, seed: small(P, s, seed); lab = np.zeros((h, w, 3), np.float32) + np.array(DYE[who.name], np.float32); add = lambda v_, m: lab.__iadd__(np.array(v_, np.float32) * m[..., None]); px = w / 2.02
    add((3.4, 0, 0), tw); add((1.15, .15, .3), yr); add((1.5, .1, .3), n(.0045, 30)); add((1.7, .2, .5), n(.13, 1)); add((1.2, 0, .3), n(.035, 2)); a = np.abs((th + np.pi) % (2 * np.pi) - np.pi)[None]; behind = ease(1.6, 2.7, a)
    hand = np.exp(-((a - .72) / .30) ** 2) * ease(.05, .14, Vv) * ease(.36, .20, Vv); add((-6.5, .4, .8), hand * ease(-.6, 1.3, small(P * np.array([1, .30, 1], np.float32), .026, 14))); add((-3.5, .3, .8), behind * ease(.03, .10, Vv) * ease(.30, .18, Vv) * (.8 + .4 * n(.05, 15)))
    soak = ease(.115, .015, up + .026 * n(.10, 16) + .010 * n(.022, 17) - .030 * behind); add((-11.5, .7, .6), soak); dry = ease(.100, .0, up + .020 * n(.07, 18) + .012 * n(.014, 19) - .020 * behind) * ease(-.7, .9, n(.017, 20)); m = (dry * .82)[..., None]; lab[:] = lab * (1 - m) + np.array([49, 4.5, 15.5], np.float32) * m + np.stack([2.2 * tw + 1.6 * n(.006, 21), 0 * tw, 0 * tw], 2) * m
    s = dots(h, w, 8200, .0052 * px, 6, np.clip(ease(.30, .0, up - .05 * behind) ** 1.6, 0, 1)); m = (s * .75)[..., None]; lab[:] = lab * (1 - m) + np.array([46, 4.5, 14.5], np.float32) * m; add((-5, .3, .5), dots(h, w, 800, .0045 * px, 7, None) * .7)
    side = np.minimum(np.abs(u - .25), np.abs(u - .75))[None] * wd[:, None]; add((-13, 0, 0), ease(.0015, .0002, side)); add((4, -.3, -.6), np.exp(-((side - .0030) / .0012) ** 2)); turn = np.abs(up - .021); add((-6, 0, 0), ease(.0018, .0003, turn)); st = (np.arange(w) / px * 1000 % 10.5 < 4.6)[None] * ease(.0011, .0004, np.abs(up - .0185)); lab[:] = lab * (1 - st[..., None] * .75) + np.array([60, 3, 13], np.float32) * st[..., None] * .75; fray = ease(.0045, .0, up + .0012 * n(.004, 22)); add((9, -.6, -1.5), fray * (.6 + .5 * yr)); lab[..., 0] = np.clip(lab[..., 0], 14, 78); save(lab, f"{who.name}_skirt.jpg"); print(f"      colour of the skirt: {w} x {h} points, {time.time() - t0:.0f} s")
def garb(who):
    import hashlib, inspect
    out = tunic(who); out += shirt(who) + skirt(who); f = OUT / f"{who.name}_dye.txt"; now = hashlib.md5("".join([inspect.getsource(q) for q in (tunic, split, flatten, dye_tunic, dye_skirt, weave, yarn, dots)] + [repr(DYE), str(who.fall["code"]) if "code" in who.fall else "", str(who.fall["tunic_V"].sum())]).encode()).hexdigest()
    if not (f.exists() and f.read_text() == now): list(ThreadPoolExecutor(2).map(lambda q: q(who), (dye_tunic, dye_skirt))); f.write_text(now)
    return out

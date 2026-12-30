"""Bends the sculpts (crew/build/*_raw.npz, from factory/shape.py) onto his body: landmarks on the sculpt are pulled to where the same places sit in the owner's picture.

python crew/fit.py PART [PART ...]     vest hoodie hood trousers boot pack     -> crew/build/PART_fit.npz  (metres, body frame: bare soles at 0, +Z ahead, his left +X)
"""
import sys; from pathlib import Path; import numpy as np
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
import man
D, S = man.load(); H, TOP, CHIN = man.heights(D, S); from body import GH, JN, ji
BV, BT = D["V"].astype(np.float64) * S, D["tri"]; J = {str(n): p * S for n, p in zip(D["bones"], D["joints"])}; J64 = {n: D["J64"][i] * S for n, i in ji.items()}
NOSE = float(D["marks"][4]) if "marks" in D else H[GH["nose_region"]][:, 2].max(); K, KS = (730 - 265) / (TOP - CHIN[1]), (730 - 262) / (TOP - CHIN[1])      # pixels of the enlarged front and side picture to a metre
fy = lambda p: TOP - (p - 265) / K; sy = lambda p: TOP - (p - 262) / KS; sz = lambda p: NOSE - (p - 138) / KS
def rbf(src, dst, soft=1e-4):
    """Smooth map of space that carries src to dst: one hump |r| at every landmark and a straight part."""
    src, dst = np.asarray(src, float), np.asarray(dst, float); n = len(src); c, s = src.mean(0), src.std(); p = (src - c) / s; A = np.zeros((n + 4, n + 4)); A[:n, :n] = -np.linalg.norm(p[:, None] - p[None], axis=2) + soft * np.eye(n) * -1; P = np.c_[np.ones(n), p]; A[:n, n:] = P; A[n:, :n] = P.T; w = np.linalg.solve(A, np.r_[dst, np.zeros((4, 3))])
    def f(V):
        out = np.empty((len(V), 3))
        for a in range(0, len(V), 12000): q = (V[a:a + 12000] - c) / s; out[a:a + 12000] = -np.linalg.norm(q[:, None] - p[None], axis=2) @ w[:n] + np.c_[np.ones(len(q)), q] @ w[n:]
        return out
    return f
def both(marks):
    """Marks with x > 0 count for his other side as well."""
    s, d = [], []
    for a, b in marks:
        s.append(a); d.append(b)
        if abs(a[0]) > 1e-6: s.append((-a[0], a[1], a[2])); d.append((-b[0], b[1], b[2]))
    return s, d
def raw(name): d = np.load(here / "build" / f"{name}_raw.npz"); return d["V"].astype(np.float64), d["F"].astype(np.int64)
def save(name, V, F, **k): np.savez(here / "build" / f"{name}_fit.npz", V=V.astype(np.float32), F=F.astype(np.int32), **k); print(f"{name}: {len(F)} triangles, box {V.min(0).round(3)} {V.max(0).round(3)}", flush=True)
DZ = np.array([0, 0, .0147])      # the marks below were read with the nose at z = .148; it is at .1627
def vest_marks():
    L = [((0, -.90, .50), (0, 1.125, .158)), ((.40, -.885, .42), (.093, 1.125, .126)), ((.65, -.86, .05), (.150, 1.128, .018)), ((.42, -.845, -.34), (.096, 1.130, -.119)), ((0, -.84, -.39), (0, 1.130, -.141)),
        ((0, -.45, .50), (0, 1.243, .168)), ((.42, -.45, .42), (.098, 1.243, .129)), ((.63, -.45, .06), (.1525, 1.243, .014)), ((.42, -.45, -.37), (.101, 1.243, -.136)), ((0, -.45, -.41), (0, 1.243, -.154)),
        ((0, -.09, .52), (0, 1.330, .169)), ((.42, -.09, .44), (.107, 1.330, .129)), ((.72, -.09, .08), (.178, 1.296, .000)), ((.42, -.09, -.41), (.106, 1.330, -.132)), ((0, -.09, -.45), (0, 1.330, -.146)),
        ((0, .16, .50), (0, fy(1135), .156)), ((.42, .17, .43), (.110, 1.404, .114)), ((.63, .28, .42), (.143, 1.405, .092)), ((.19, .45, .41), (.050, fy(1000), .131)), ((.30, .65, .27), (.081, fy(900), .096)),
        ((.36, .88, .00), (.090, 1.562, .022)), ((.33, .93, -.20), (.086, 1.568, -.060)), ((0, .91, -.28), (0, 1.548, -.098)), ((.71, .75, -.08), (.168, 1.530, -.025)), ((.53, .82, -.05), (.128, 1.551, -.020)),
        ((.68, .62, .28), (.158, 1.488, .060)), ((.66, .03, .36), (.150, 1.330, .068)), ((.68, .42, -.37), (.157, 1.410, -.126)), ((.70, .65, -.28), (.164, 1.490, -.100)), ((.70, .05, -.27), (.160, 1.320, -.088)), ((0, .50, -.50), (0, 1.440, -.150)), ((.42, .50, -.46), (.112, 1.440, -.140))]
    a, b = both(L); return a, np.array(b) + DZ
def vest_map(): return rbf(*vest_marks())
def vest(): V, F = raw("vest"); save("vest", vest_map()(V), F)
def arm(side, t):
    """A point on the line shoulder - elbow - wrist, t metres from the shoulder."""
    a, b, c = J["arm" + side], J["fore" + side], J["hand" + side]; l = np.linalg.norm(b - a); return a + (b - a) * t / l if t < l else b + (c - b) * (t - l) / np.linalg.norm(c - b)
def forearm(side, t):
    """How far the middle of the real forearm lies beside its bone, t metres from the shoulder."""
    a, b, c = J["arm" + side], J["fore" + side], J["hand" + side]; d = (c - b) / np.linalg.norm(c - b); own = D["w"][:, [i for i, n in enumerate(D["bones"]) if str(n) in ("fore" + side, "hand" + side)]].sum(1) > .5; q = BV[own] - b; s = q @ d; r = (q - s[:, None] * d)[np.abs(s - max(t - np.linalg.norm(b - a), .035)) < .009]; u = np.cross(d, [0, 0, 1.]); u /= np.linalg.norm(u); w = np.cross(d, u); mid = lambda x: (x.max() + x.min()) / 2; return mid(r @ u) * u + mid(r @ w) * w
def hoodie():
    V, F = raw("hoodie"); k = .40; L = []
    # Sleeves: rings round the sculpt's arm go to rings round his arm. (centre in the sculpt, radius there) -> (metres from the shoulder joint, radius in metres)
    ax = np.array([(.470, .330, -.005), (.560, .150, .000), (.640, -.020, .015), (.712, -.180, .045), (.775, -.315, .080), (.850, -.475, .120)]); R0 = [.205, .185, .172, .165, .150, .128]; T = [.020, .102, .180, .256, .316, .396]; R1 = [.080, .072, .068, .065, .0540, .0438]
    for s, sg in (("L", 1), ("R", -1)):
        A = ax * [sg, 1, 1]
        for i in range(len(A)):
            d0 = A[min(i + 1, len(A) - 1)] - A[max(i - 1, 0)]; d0 /= np.linalg.norm(d0); c1 = arm(s, T[i]) + ([0, 0, .004] if i < 3 else forearm(s, T[i]) * [0, 0, 0, .5, 1, 1][i]); d1 = J["fore" + s] - J["arm" + s]; d1 /= np.linalg.norm(d1); f0, f1 = np.cross(d0, [0, 0, 1.]), np.cross(d1, [0, 0, 1.]); f0, f1 = f0 / np.linalg.norm(f0) * sg, f1 / np.linalg.norm(f1) * sg; g0, g1 = np.cross(f0, d0) * sg, np.cross(f1, d1) * sg
            for a in np.radians([0, 60, 120, 180, 240, 300] if i > 1 else [0, 60, 300]): L.append((A[i] + R0[i] * (np.cos(a) * f0 + np.sin(a) * g0), c1 + R1[i] * (np.cos(a) * f1 + np.sin(a) * g1)))
    M = [((0, .53, .24), (0, 1.522, .098)), ((.37, .60, .03), (.150, 1.565, .000)), ((.25, .84, -.10), (.105, 1.622, -.045)), ((0, .87, -.26), (0, 1.628, -.108)), ((0, .55, -.44), (0, 1.530, -.186)), ((0, .43, -.37), (0, 1.480, -.158)), ((.25, .50, -.36), (.105, 1.505, -.150)), ((.30, .70, .02), (.125, 1.592, .000)),
         ((.35, .515, .02), (.135, 1.521, -.010)), ((.20, .30, .30), (.075, 1.440, .128)), ((0, .30, .315), (0, 1.440, .130)), ((0, .10, .36), (0, 1.350, .140)), ((.20, .10, .33), (.075, 1.350, .130)), ((0, .20, -.27), (0, 1.400, -.115)), ((.25, .20, -.24), (.09, 1.400, -.108)),
         ((0, -.30, .37), (0, 1.200, .130)), ((.38, -.30, .10), (.140, 1.200, .015)), ((0, -.30, -.22), (0, 1.200, -.090)), ((0, -.58, .42), (0, 1.110, .138)), ((.40, -.58, .10), (.148, 1.110, .020)), ((0, -.58, -.21), (0, 1.110, -.098)), ((0, -.70, .40), (0, 1.036, .141)), ((.40, -.70, .10), (.160, 1.036, .016)), ((0, -.70, -.19), (0, 1.036, -.112)), ((0, -.84, .40), (0, .996, .143)), ((.405, -.84, .10), (.168, .996, .012)), ((0, -.835, -.21), (0, .996, -.122)), ((.25, -.835, -.17), (.108, .996, -.115)), ((.25, -.84, .36), (.105, .996, .124))]
    s, d = both(M); d = [np.array(q) + DZ for q in d]; s += [q[0] for q in L]; d += [q[1] for q in L]; W = rbf(s, d, 2e-3)(V); c = V[F].mean(1)
    # Of this sculpt he wears the sleeves and the waist; hood and chest come from the second one (hood()).
    edge = .270 + .180 * np.clip((.115 - c[:, 1]) / .16, 0, 1)      # below the arm pit the cut runs between sleeve and flank
    vv, vf, vo, vs, vt, ray = vest_skin()
    for n, k in (("sleeveL", (c[:, 0] > edge) & (c[:, 1] < .545)), ("sleeveR", (c[:, 0] < -edge) & (c[:, 1] < .545)), ("waist", (c[:, 1] < -.40) & (np.abs(c[:, 0]) < .46))):
        v, f = part(W, F, k)
        if n != "waist":      # what lies on the vest here belongs to this sculpt's own hood, which he does not wear
            i = np.nonzero((v[:, 1] > 1.49) & (np.abs(v[:, 0]) < .150))[0]; h, _, d_ = over_vest(v[i], vo, vs, vt); bad = np.zeros(len(v), bool); bad[i] = (h > -.0015) & (d_ < .04); f = f[~bad[f].any(1)]; v, f = part(v, f, np.ones(len(f), bool)); v, f = hem(v, f); v, f = mend(v, f, n[-1]); print(n, "without", int(bad.sum()), "points that lay on the vest")
        save(n, v, f)
def ease(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def part(V, F, k):
    """Only some faces, and of those only the large connected pieces."""
    import trimesh; f = F[k]; l = trimesh.graph.connected_component_labels(np.concatenate([f[:, [0, 1]], f[:, [1, 2]]]), node_count=len(V)); n = np.bincount(l[f[:, 0]]); f = f[n[l[f[:, 0]]] > .03 * len(f)]; u = np.unique(f); r = np.full(len(V), -1); r[u] = np.arange(len(u)); return V[u], r[f]
def hem(V, F, tuck=.009, wide=.016):
    """An open sleeve top as cloth has it: small holes are closed, the cut runs in one calm line and is drawn in under the vest."""
    import trimesh, scipy.sparse as sp; from scipy.spatial import cKDTree; e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); s = np.sort(e, 1); q, inv, cnt = np.unique(s, axis=0, return_inverse=True, return_counts=True); rim = e[cnt[inv.ravel()] == 1]; nxt = dict(zip(rim[:, 1], rim[:, 0])); left = set(nxt); loops = []
    while left:
        a = left.pop(); L = [a]
        while nxt.get(L[-1]) in left: L.append(nxt[L[-1]]); left.discard(L[-1])
        loops.append(np.array(L))
    size = [float(np.linalg.norm(V[L] - np.roll(V[L], 1, 0), axis=1).sum()) for L in loops]; v, f, small = [V], [F], 0; n = len(V)
    for L, z in zip(loops, size):
        if z < .11 and len(L) > 2: v.append(V[L].mean(0, keepdims=True)); f.append(np.stack([L, np.roll(L, -1), np.full(len(L), n)], 1)); n += 1; small += 1
    V, F, add = np.concatenate(v), np.concatenate(f), []
    for L, z in zip(loops, size):
        if z < .11 or np.abs(V[L, 0]).mean() > .24: continue      # the cuff keeps its own edge
        P = V[L].copy()
        for _ in range(260): P = .5 * P + .25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        t = cKDTree(V[L]); d, j = t.query(V, distance_upper_bound=wide); g = np.isfinite(d); w = np.clip(1 - d[g] / wide, 0, 1); w = (w * w * (3 - 2 * w))[:, None]; c = V[L].mean(0); inward = c - P; inward /= np.linalg.norm(inward, axis=1, keepdims=True) + 1e-9; V[g] += ((P - V[L])[j[g]] + inward[j[g]] * (tuck if z > .30 else 0)) * w
        if z <= .30: add.append(L)      # a hole, not the sleeve's end: closed as well
    for L in add: V = np.concatenate([V, V[L].mean(0, keepdims=True)]); F = np.concatenate([F, np.stack([L, np.roll(L, -1), np.full(len(L), len(V) - 1)], 1)])
    print("   holes closed", small, "| open edges", [round(z, 2) for z in size if z >= .11]); return V, F
# Places where the sculpt of the sleeve has a small tunnel (one sees through the cloth): a point on the line of sight and its direction, found by eye in crew/look/hem.py
TUNNELS = dict(R=[([-0.1248, 1.3865, -0.0411], [-0.633, 0.1736, -0.7544]), ([-0.1588, 1.3212, -0.0276], [-0.633, 0.1736, -0.7544]), ([-0.2074, 1.2829, -0.106], [-0.8529, -0.1736, 0.4924])], L=[([0.2230, 1.3125, 0.0500], [0.0, 0.0, 1.0]), ([0.1245, 1.3855, -0.0415], [0.633, 0.1736, -0.7544]), ([0.1441, 1.3508, -0.033], [0.633, 0.1736, -0.7544]), ([0.1553, 1.3378, -0.0267], [0.633, 0.1736, -0.7544])])
def mend(V, F, side, radius=.0085):
    """Every tunnel gets a round patch just under the surface that surrounds it."""
    import trimesh, scipy.sparse as sp
    # the torn cloth round these places is calmed first: a hand's breadth at the back of the arm hole
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(V), len(V))).tocsr(); A.data[:] = 1; M = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; ray = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(V, F, process=False)); t = np.zeros(len(V))
    for c, d in TUNNELS[side]:
        c, d = np.array(c), np.array(d); r = np.cross([0, 1., 0], d); r /= np.linalg.norm(r); u = np.cross(d, r); an = np.linspace(0, 2 * np.pi, 24, endpoint=False); q = c + (np.cos(an)[:, None] * r + np.sin(an)[:, None] * u) * .0075 + d * .3; loc, _, _ = ray.intersects_location(q, np.repeat(-d[None], len(q), 0), multiple_hits=False); t = np.maximum(t, ease(.036, .016, np.linalg.norm(V - np.median(loc, 0), axis=1)))
    V = V.copy(); t = .6 * t[:, None]
    for _ in range(110): V += t * (M @ V - V)
    ray = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(V, F, process=False)); vs, fs, o = [V], [F], len(V)
    for c, d in TUNNELS[side]:
        c, d = np.array(c), np.array(d); r = np.cross([0, 1., 0], d); r /= np.linalg.norm(r); u = np.cross(d, r); an = np.linspace(0, 2 * np.pi, 24, endpoint=False); q = c + (np.cos(an)[:, None] * r + np.sin(an)[:, None] * u) * .0075 + d * .3; loc, ri, _ = ray.intersects_location(q, np.repeat(-d[None], len(q), 0), multiple_hits=False); h = (loc - c) @ d; k = np.abs(h - np.median(h)) < .006; X = loc[k]; m = X.mean(0); nn = np.linalg.svd(X - m)[2][2]; nn = nn * np.sign(nn @ d); r = np.cross([0, 1., 0], nn); r /= np.linalg.norm(r); u = np.cross(nn, r); rr = np.linspace(0, 1, 7)[1:]; P = np.concatenate([[m], *[m + (np.cos(an)[:, None] * r + np.sin(an)[:, None] * u) * radius * z - nn * (.0025 * z ** 2) for z in rr]]) - nn * .0010; f = [(0, 1 + i, 1 + (i + 1) % 24) for i in range(24)]
        for k in range(5):
            for i in range(24): a, b, e, g = 1 + k * 24 + i, 1 + k * 24 + (i + 1) % 24, 1 + (k + 1) * 24 + (i + 1) % 24, 1 + (k + 1) * 24 + i; f += [(a, g, e), (a, e, b)]
        f = np.array(f); n0 = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]).sum(0); f = f if n0 @ nn > 0 else f[:, ::-1]; vs.append(P); fs.append(f + o); o += len(P)
    return np.concatenate(vs), np.concatenate(fs)
def vest_skin():
    """The outer skin of the vest round the shoulders: places, calm directions, a tree to ask, the vest itself for rays."""
    import trimesh, fast_simplification; from scipy.spatial import cKDTree; vd = np.load(here / "build/vest_fit.npz"); vv, vf = fast_simplification.simplify(vd["V"], vd["F"], target_count=300000); vm = trimesh.Trimesh(vv.astype(np.float64), vf, process=False); vn = np.asarray(vm.vertex_normals); vo = vm.vertices.view(np.ndarray); out = (vo[:, 1] > 1.44) & ((vn[:, 1] > .15) | (vn[:, 2] > .35) | (vn[:, 2] < -.35)); vt = cKDTree(vo[out]); vn, vo = vn[out], vo[out]; ray = trimesh.ray.ray_pyembree.RayMeshIntersector(vm)
    vs = unit(vn[vt.query(vo, k=60)[1]].mean(1)); top = ~ray.intersects_any(vo + vs * .0006, vs); vo, vs = vo[top], vs[top]; return vv, vf, vo, vs, cKDTree(vo), ray
def over_vest(P, vo, vs, vt, k=12):
    """Height of points over the vest, the direction there, and how far the next place of its skin is."""
    dd, j = vt.query(P, k=k); wt = 1 / (dd + 1e-3); wt /= wt.sum(1, keepdims=True); nn = unit((vs[j] * wt[..., None]).sum(1)); return (((P[:, None] - vo[j]) * vs[j]).sum(2) * wt).sum(1), nn, dd[:, 0]
def hood():
    V, F = raw("hoodie2"); fz = lambda x, y: (sy(y), sz(x)); P = lambda x, a: (x, a[0], a[1])
    M = [((0, .475, .262), P(0, fz(243, 893))), ((.20, .53, .215), P(.076, fz(304, 862))), ((.40, .60, .02), (.147, 1.565, .010)), ((.335, .80, -.10), P(.101, fz(518, 699))), ((.20, .68, .10), P(.073, fz(350, 790))), ((0, .88, -.37), P(0, fz(682, 688))), ((.25, .87, -.30), P(.082, fz(630, 688))), ((0, .55, -.42), P(0, fz(780, 872))), ((0, .41, -.345), P(0, fz(730, 957))), ((.30, .46, -.32), P(.112, fz(704, 922))), ((.40, .56, -.21), P(.145, fz(640, 850))),
         # the groove under the lower roll lies on the vest from the neck opening round to the back
         ((.220, .509, .158), (.087, 1.534, .076)), ((.286, .542, .100), (.112, 1.545, .051)), ((.351, .570, .022), (.134, 1.551, .015)), ((.372, .559, -.079), (.139, 1.546, -.033)), ((.355, .497, -.183), (.131, 1.523, -.084)),
         ((0, .30, .315), (0, 1.440, .1447)), ((.20, .30, .30), (.075, 1.440, .1427)), ((0, .10, .36), (0, 1.350, .1547)), ((.20, .10, .33), (.075, 1.350, .1447)), ((0, .20, -.27), (0, 1.400, -.1003)), ((.25, .20, -.24), (.09, 1.400, -.0933)), ((0, -.30, .37), (0, 1.200, .1447)), ((.38, -.30, .10), (.140, 1.200, .0297)), ((0, -.30, -.22), (0, 1.200, -.0753))]
    c = V[F].mean(1); a = np.abs(c[:, 0]); import groove; k = ((c[:, 1] > .06) & (a < .37) & (c[:, 2] > .06)) | ((groove.above(c) > -.012) & (c[:, 1] > .36)); W, f = part(rbf(*both(M))(V), F, k); import scipy.sparse as sp; e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(W), len(W))).tocsr(); A.data[:] = 1; Mm = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; calm = (np.clip((1.512 - W[:, 1]) / .012, 0, 1) * np.clip((W[:, 2] - .05) / .03, 0, 1))[:, None]
    for _ in range(160): W = W + .6 * calm * (Mm @ W - W)
    # The hood lies on the vest with its thick rounded folds. Where the vest covers it by a little only, the soft hood is lifted onto it, all its layers together; what lies deeper (the shoulders of this sculpt) is cut away, loose islands go, and the clean new edge is tucked in by some millimetres.
    from scipy.spatial import cKDTree; import trimesh, fast_simplification; vv, vf, vo, vs, vt, ray = vest_skin()      # only the outer skin of the vest counts, with calm directions
    # below the collar the hoodie lies inside the vest, a good centimetre under its outer face; where the vest is open nothing changes
    own = groove.above(part(V, F, k)[0]) > -.016; i = np.nonzero(((W[:, 1] < 1.482) | (~own & (W[:, 1] < 1.545))) & (W[:, 2] > .0))[0]; ph = np.arctan2(W[i, 0], W[i, 2] - .020); r_ = np.hypot(W[i, 0], W[i, 2] - .020); dr = np.stack([np.sin(ph), 0 * ph, np.cos(ph)], 1); o_ = np.stack([0 * ph, W[i, 1], 0 * ph + .020], 1) + dr * .6; loc, ri, _ = ray.intersects_location(o_, -dr, multiple_hits=False); R_ = np.full(len(i), -1.0); R_[ri] = .6 - np.linalg.norm(loc - o_[ri], axis=1); much = np.where(R_ > .06, np.maximum(r_ - (R_ - .0130), 0), 0) * np.where(own[i], ease(1.482, 1.466, W[i, 1]), ease(1.545, 1.530, W[i, 1])); full = np.zeros(len(W)); full[i] = np.minimum(much, .045); full0 = full.copy()
    for _ in range(18): full = np.maximum(.5 * full + .5 * (Mm @ full), full0)
    W[i] -= dr * full[i][:, None]; print("hood: front tucked under the vest,", int((full > .001).sum()), "points, at most", round(float(full.max()) * 1000, 1), "mm")
    # height of every point over the vest; of what lies under it only the first layer of the hood proper is lifted, so that layers never fall together
    DEEP = .024; e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(W), len(W))).tocsr(); A.data[:] = 1; Mm = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for calm_ in (24,):
        hr = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(W, f, process=False)); i = np.nonzero(own & (W[:, 1] > 1.46) & (np.abs(W[:, 0]) > .035))[0]; dd, j = vt.query(W[i], k=12); wt = 1 / (dd + 1e-3); wt /= wt.sum(1, keepdims=True); nn = unit((vs[j] * wt[..., None]).sum(1)); hp = (((W[i][:, None] - vo[j]) * vs[j]).sum(2) * wt).sum(1)
        loc, ri, _ = hr.intersects_location(W[i] + nn * .0008, nn, multiple_hits=False); first = np.full(len(i), np.inf); first[ri] = np.linalg.norm(loc - W[i][ri], axis=1); cov = (hp < .004) & (hp > -DEEP) & (first > -hp + .0015); g = .0008 + .0030 * np.clip((hp + DEEP) / DEEP, 0, 1); new = .5 * (hp + g + np.sqrt((hp - g) ** 2 + .003 ** 2)); L_ = np.where(cov, new - hp, 0) * ease(-DEEP, -DEEP + .006, hp) * ease(1.46, 1.485, W[i, 1]) * ease(.035, .055, np.abs(W[i, 0])); full = np.zeros((len(W), 3)); full[i] = nn * L_[:, None]
        for _ in range(calm_): full = .4 * full + .6 * (Mm @ full)
        W = W + full; print("hood: lifted onto the vest by up to", round(float(np.linalg.norm(full, axis=1).max()) * 1000, 1), "mm,", int((np.linalg.norm(full, axis=1) > .001).sum()), "points")
    i = np.nonzero((W[:, 1] > 1.46) & (np.abs(W[:, 0]) > .035))[0]; dd, j = vt.query(W[i], k=24); nn = unit(vs[j].mean(1)); loc, ri, _ = ray.intersects_location(W[i] - nn * .0002, nn, multiple_hits=True); far = np.zeros(len(i)); np.maximum.at(far, ri, np.linalg.norm(loc - W[i][ri], axis=1) * (np.linalg.norm(loc - W[i][ri], axis=1) < .045)); under = np.zeros(len(W)); under[i] = (far > .0008) & own[i]      # the chest piece runs on under the vest, only the hood itself is cut
    for _ in range(40): under = .4 * under + .6 * (Mm @ under)      # a calm line instead of a frayed one
    j2 = np.nonzero(~own & (W[:, 1] > 1.45) & (np.abs(W[:, 0]) > .045))[0]; p2 = np.arctan2(W[j2, 0], W[j2, 2] - .020); d2 = np.stack([np.sin(p2), 0 * p2, np.cos(p2)], 1); lo2, r2, _ = ray.intersects_location(W[j2], -d2, multiple_hits=False); near2 = np.zeros(len(j2), bool); near2[r2] = np.linalg.norm(lo2 - W[j2][r2], axis=1) < .034; bad = np.zeros(len(W), bool); bad[j2] = near2 & ~ray.intersects_any(W[j2] + d2 * .0004, d2);      # above the vest: its cloth lies close behind and nothing of it in front
    f = f[~(under[f] > .5).all(1) & ~bad[f].any(1)]
    l = trimesh.graph.connected_component_labels(np.concatenate([f[:, [0, 1]], f[:, [1, 2]]]), node_count=len(W)); cnt = np.bincount(l[f[:, 0]]); f = f[cnt[l[f[:, 0]]] > .12 * len(f)]; u = np.unique(f); r = np.full(len(W), -1); r[u] = np.arange(len(u)); full = np.zeros((len(W), 3)); full[i] = nn; W, f, full = W[u], r[f], full[u]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); q, cnt = np.unique(e, axis=0, return_counts=True); rim = np.unique(q[cnt == 1]); rim = rim[np.linalg.norm(full[rim], axis=1) > .5]; d, k_ = cKDTree(W[rim]).query(W, distance_upper_bound=.012); g = np.isfinite(d); t = np.clip(1 - d[g] / .011, 0, 1); t = t * t * (3 - 2 * t); W[g] -= full[rim][k_[g]] * (.0075 * t)[:, None]; print("hood: cut where the vest covers it,", len(rim), "points of the new edge"); W, f = hem(W, f, tuck=0.0, wide=.010)
    # the corner where the two rolls meet: calm cloth, smooth edges; two lumps of the sculpt on the upper roll go as well
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); q, cnt = np.unique(e, axis=0, return_counts=True); rimE = q[cnt == 1]; isrim = np.zeros(len(W), bool); isrim[rimE.ravel()] = True; inner = q[~(isrim[q[:, 0]] & isrim[q[:, 1]])]
    ii = np.r_[inner[:, 0], inner[:, 1], rimE[:, 0], rimE[:, 1]]; jj = np.r_[inner[:, 1], inner[:, 0], rimE[:, 1], rimE[:, 0]]; g = ~isrim[ii] | (np.arange(len(ii)) >= 2 * len(inner)); A = sp.coo_matrix((np.ones(g.sum()), (ii[g], jj[g])), (len(W), len(W))).tocsr(); A.data[:] = 1; Mm = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A      # points of an edge follow the edge only
    spot = lambda c, r0, r1: ease(r1, r0, np.linalg.norm(W - np.asarray(c), axis=1))
    for rounds, t in ((70, np.maximum(spot((.095, 1.552, .046), .020, .038), spot((-.095, 1.552, .046), .020, .038))), (160, np.maximum(spot((.1108, 1.578, .0452), .010, .019), spot((.0665, 1.5723, .0697), .007, .014)))):
        for _ in range(rounds): W = W + .6 * t[:, None] * (Mm @ W - W)
    # and a sheet of cloth under the folds there: the eye that looks in between them sees the hood, not the vest
    from scipy import ndimage as nd; hr = trimesh.ray.ray_pyembree.RayMeshIntersector(trimesh.Trimesh(W, f, process=False)); add_v, add_f, o_ = [W], [f], len(W)
    for sg in (1, -1):
        U = unit(np.array([sg * .30, .90, .25])); A_ = unit(np.cross(U, [sg * 1., 0, 0])); B_ = np.cross(U, A_); c0 = np.array([sg * .096, 1.552, .044]); h_ = .0008; na, nb_ = 110, 90; ga, gb = np.meshgrid((np.arange(na) - na / 2) * h_, (np.arange(nb_) - nb_ / 2) * h_, indexing="ij"); G = c0 + ga[..., None] * A_ + gb[..., None] * B_; o = (G + U * .05).reshape(-1, 3); D_ = np.repeat(-U[None], len(o), 0)
        lo, ri, _ = ray.intersects_location(o, D_, multiple_hits=False); hv = np.full(len(o), np.nan); hv[ri] = .05 - np.linalg.norm(lo - o[ri], axis=1); hv[~(np.abs(hv) < .03)] = np.nan; ok = np.isfinite(hv); hv[~ok] = np.nanmin(hv); up = G.reshape(-1, 3) + U * (hv[:, None] + .0004); lo, ri, _ = hr.intersects_location(up, -D_, multiple_hits=False); roof = np.full(len(o), np.inf); roof[ri] = np.linalg.norm(lo - up[ri], axis=1); hv, roof, ok = hv.reshape(na, nb_), roof.reshape(na, nb_), ok.reshape(na, nb_)
        disk = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r; m = (roof < .045) & ok; m = nd.binary_fill_holes(nd.binary_closing(np.pad(m, 20), disk(13))[20:-20, 20:-20]) & ok; m = nd.binary_erosion(m, disk(2)); hs = nd.gaussian_filter(nd.maximum_filter(hv, 5), 4.0); rimd = nd.distance_transform_edt(m) * h_; hs = np.maximum(hs + .0022, hv + .0012); hs = hs - .0060 * ease(.0045, .0, rimd); hs = np.minimum(hs, hv + np.minimum(roof, .05) - .0014); hs = nd.gaussian_filter(hs, 1.2); idx = np.full((na, nb_), -1); idx[m] = np.arange(m.sum()); q4 = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4); q4 = q4[(q4 >= 0).all(1)]; t3 = np.concatenate([q4[:, [0, 1, 2]], q4[:, [0, 2, 3]]]); P_ = (G + U * hs[..., None])[m]; nrm = np.cross(P_[t3[:, 1]] - P_[t3[:, 0]], P_[t3[:, 2]] - P_[t3[:, 0]]) @ U; t3 = t3 if nrm.sum() > 0 else t3[:, ::-1]; add_v.append(P_); add_f.append(t3 + o_); o_ += len(P_); print("hood: sheet under the folds", len(t3), "triangles")
    W, f = np.concatenate(add_v), np.concatenate(add_f)
    save("hood", W, f)
# The pack leans on his back and bends a little with it, as in the side view: 23.5 cm wide, 30 cm high, 4.3 cm thick. bend: how much its ends curl toward him.
PACK = dict(w=.235 / (2 * .765), h=.302 / 1.90, t=.043 / .40, y=1.307, z=-.1605, a=np.radians(-4.6), bend=.342)
def rounding(X1, X2):
    """The outer shell bends in toward him at its upper and lower end (metres): soft round corners as in the side view."""
    e = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); return .0125 * e(-.06, .16, X2) * e(.70, 1.0, np.abs(X1) / .95) ** 1.4
def pack_place(X):
    """From the sculpt's own units (front panel toward +Z, counted from its middle) to his back, and pack_units the way back."""
    k = PACK; P1, P2 = X[:, 1] * k["h"], -X[:, 2] * k["t"] + k["bend"] * (X[:, 1] * k["h"]) ** 2 + rounding(X[:, 1], X[:, 2]); c, s = np.cos(k["a"]), np.sin(k["a"]); return np.stack([-X[:, 0] * k["w"], P1 * c - P2 * s + k["y"], P1 * s + P2 * c + k["z"]], 1)
def pack_units(P):
    k = PACK; y, z = P[:, 1] - k["y"], P[:, 2] - k["z"]; c, s = np.cos(k["a"]), np.sin(k["a"]); P1, P2 = y * c + z * s, z * c - y * s; X1 = P1 / k["h"]; X2 = -(P2 - k["bend"] * P1 ** 2) / k["t"]; X0 = X2
    for _ in range(12): X2 = X0 + rounding(X1, X2) / k["t"]
    return np.stack([-P[:, 0] / k["w"], X1, X2], 1)
def pack(): V, F = raw("pack"); save("pack", pack_place(V - (V.min(0) + V.max(0)) / 2), F)
def slices(P, y, h, keep):
    """Middle and half sizes of what lies between two heights."""
    q = P[(np.abs(P[:, 1] - y) < h) & keep]; lo, hi = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0); return (lo + hi) / 2, (hi - lo) / 2
FLOOR = -.031      # the ground under his boots; his bare soles are at 0
def tuck(V):
    """The seat of the trousers is drawn in at the top by two centimetres (side view); below the pockets nothing changes."""
    V = V.copy(); V[:, 2] += .021 * ease(.895, .995, V[:, 1]) * ease(.02, -.07, V[:, 2]); return V
def trousers():
    V, F = raw("trousers"); s, d = [], []; W = D["w"]; leg = {b: W[:, [i for i, n in enumerate(D["bones"]) if str(n) in (x + b for x in ("thigh", "shin", "foot"))]].sum(1) > .5 for b in "LR"}
    crotch = BV[(np.abs(BV[:, 0]) < .012) & (BV[:, 1] > .6)][:, 1].min(); print("crotch of the body", round(crotch, 3))
    for b, sg in (("L", 1), ("R", -1)):
        for y0, y1, hx, hz in ((.30, .76, .096, .112), (.08, .63, .087, .106), (-.10, .495, .077, .094), (-.35, .37, .071, .090), (-.62, .235, .066, .084), (-.91, .102, .063, .081)):
            c0, r0 = slices(V, y0, .02, V[:, 0] * sg > .02); c1, r1 = slices(BV, y1, .012, leg[b])
            if y1 < .2: c1 = np.array([J["foot" + b][0], y1, J["foot" + b][2] + .012])
            hx1, hz1 = max(hx, r1[0] + .008), max(hz, r1[2] + .008)
            for a in np.radians(np.arange(0, 360, 60)): s.append(c0 * [1, 0, 1] + [np.cos(a) * r0[0], y0, np.sin(a) * r0[2]]); d.append(c1 * [1, 0, 1] + [np.cos(a) * hx1, y1, np.sin(a) * hz1])
    M = [((0, .86, .22), (0, 1.045, .124)), ((.27, .89, .02), (.143, 1.045, .02)), ((0, .92, -.18), (0, 1.050, -.095)), ((0, .68, .215), (0, .955, .132)), ((.335, .60, .0), (.172, .930, .008)), ((0, .68, -.235), (0, .955, -.128)), ((.17, .55, -.235), (.09, .90, -.135)), ((.17, .60, .21), (.09, .925, .130)), ((0, .50, .02), (0, crotch - .012, .01)), ((0, .56, .17), (0, crotch + .035, .105)), ((0, .56, -.19), (0, crotch + .035, -.105))]
    a, b = both(M); save("trousers", tuck(rbf(s + a, d + b, 1e-3)(V)), F)
def boot():
    V, F = raw("boot"); k = .305 / 1.885; foot = BV[D["w"][:, [str(n) == "footL" for n in D["bones"]].index(True)] > .5]; heel = foot[:, 2].min(); print("foot from", heel.round(3), "to", foot[:, 2].max().round(3), "wide", np.ptp(foot[:, 0]).round(3), "middle", ((foot[:, 0].min() + foot[:, 0].max()) / 2).round(3)); P = V * k; P[:, 1] += FLOOR - P[:, 1].min(); P[:, 2] += heel - .013 - P[:, 2].min(); a = np.radians(4.0); c = J["footL"]; x, z = P[:, 0], P[:, 2] - c[2]; P = np.stack([c[0] + .002 + x * np.cos(a) + z * np.sin(a), P[:, 1], c[2] + z * np.cos(a) - x * np.sin(a)], 1); save("boot", P, F)
if __name__ == "__main__":
    print("nose", round(NOSE, 4), "top", round(TOP, 4))
    for n in sys.argv[1:]: globals()[n]()

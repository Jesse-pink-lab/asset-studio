"""From heavy sculpts to a light model: what nobody can see is taken away, the rest is reduced, laid flat, and its fine folds, hollows and colours are baked into pictures.

python crew/bake.py seen                     which points can be seen from outside, for all parts together -> crew/build/seen_PART.npz
python crew/bake.py flat GROUP               reduce and lay flat -> crew/build/GROUP_low.npz
python crew/bake.py paint GROUP              relief, hollows, colours -> crew/build/GROUP_{base,normal,orm}.png
Groups: hoodie, vest, legs, boot
"""
import sys, time; from pathlib import Path; import numpy as np, cv2, trimesh, fast_simplification, os
os.environ.setdefault("OMP_NUM_THREADS", "6")
try: import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception: pass
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-15)
def ease(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
FROM = dict(vest="p", waist="p", hood="fit", sleeveL="p", sleeveR="p", pack="fit", trousers="fit", boot="fit")
# how many triangles each part keeps, and the size of the group's pictures
GROUPS = dict(hoodie=(4096, dict(hood=34000, sleeveL=26000, sleeveR=26000, waist=12000)), vest=(4096, dict(vest=46000, pack=13000)), legs=(4096, dict(trousers=44000)), boot=(2048, dict(boot=26000)))
def high(n, most=650000):
    """A sculpt, thinned to what a picture can show at all: a third of the memory."""
    f, c = here / "build" / f"{n}_{FROM[n]}.npz", here / "build" / f"{n}_hi.npz"
    if not c.exists() or c.stat().st_mtime < f.stat().st_mtime: d = np.load(f); v, q = d["V"], d["F"]; v, q = fast_simplification.simplify(v, q, target_count=most, agg=3) if len(q) > most * 1.1 else (v, q); np.savez(c, V=v.astype(np.float32), F=q.astype(np.int32))
    d = np.load(c); return d["V"].astype(np.float64), d["F"].astype(np.int32)
def smooth(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); return unit(np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1))
def rays(m): return trimesh.ray.ray_pyembree.RayMeshIntersector(m)
def sphere(n): i = np.arange(n) + .5; z = 1 - 2 * i / n; a = np.pi * (1 + 5 ** .5) * i; r = np.sqrt(1 - z * z); return np.stack([r * np.cos(a), r * np.sin(a), z], 1)
def seen():
    """For every point of the reduced sculpts: how open it lies to the outside, 0 to 1, with all parts, straps and the man himself in the way."""
    import fit, preview; from fit import H, GH, D, BV, BT; t = time.time(); parts = {}
    for n in FROM: parts[n] = preview.mid(n, dict(vest=110000, waist=30000, hood=60000, sleeveL=40000, sleeveR=40000, pack=40000, trousers=80000, boot=50000)[n], FROM[n])
    S = np.load(here / "build/straps.npz"); others = [(S[k + "/V"], S[k + "/F"]) for k in {k.split("/")[0] for k in S.files if k.endswith("/F")}]; HT = D["head_tri"]; others.append((H, HT[GH["skin_exterior"][HT].all(1)])); limb = D["w"][:, [i for i, n in enumerate(D["bones"]) if str(n)[:4] in ("hand", "fore")]].sum(1) > .5; others.append((BV - smooth(BV, BT) * .011, BT[limb[BT].all(1)])); b = parts["boot"]; others.append((b[0] * [-1, 1, 1], b[1][:, ::-1]))
    vs, fs, o = [], [], 0
    for V, F in [*parts.values(), *others]: vs.append(np.asarray(V, float)); fs.append(np.asarray(F) + o); o += len(V)
    world = rays(trimesh.Trimesh(np.concatenate(vs), np.concatenate(fs), process=False)); d = sphere(120)
    for n, (V, F) in parts.items():
        N = smooth(V, F); hit = np.zeros(len(V)); tot = np.zeros(len(V)); far = np.zeros(len(V))
        for q in d:
            c = N @ q; k = np.nonzero(c > .05)[0]; oo = V[k] + N[k] * .0012; h = world.intersects_any(oo, np.repeat(q[None], len(k), 0)); tot[k] += c[k]; hit[k] += c[k] * h; far[k] += ~h
        ao = 1 - hit / np.maximum(tot, 1e-6); open_ = far > 0
        # what lies within two centimetres of something visible stays: clothes move
        from scipy.spatial import cKDTree; reach = .055 if n in ("vest", "sleeveL", "sleeveR") else .060 if n == "waist" else .030 if n == "hood" else .016; near = cKDTree(V[open_]).query(V, distance_upper_bound=reach)[0] < reach; np.savez(here / "build" / f"seen_{n}.npz", V=V.astype(np.float32), ao=ao.astype(np.float32), N=N.astype(np.float32), keep=near); print(n, len(V), "points, seen", round(float(open_.mean()), 2), "kept", round(float(near.mean()), 2), round(time.time() - t, 1), "s", flush=True)
def flat(group):
    import xatlas; size, parts = GROUPS[group]; t = time.time(); atlas = xatlas.Atlas(); low = []
    from scipy.spatial import cKDTree
    for n, most in parts.items():
        V, F = high(n); s = np.load(here / "build" / f"seen_{n}.npz"); k = s["keep"][cKDTree(s["V"]).query(V)[1]]; F = F[k[F].any(1)]
        if n == "trousers": F = F[V[F][:, :, 1].max(1) < 1.012]      # their waist is under the hoodie
        u = np.unique(F); r = np.full(len(V), -1); r[u] = np.arange(len(u)); v, f = fast_simplification.simplify(V[u].astype(np.float32), r[F].astype(np.int32), target_count=min(most * 3, len(F))); v, f = fast_simplification.simplify(v, f, target_count=most, agg=3); m = trimesh.Trimesh(v, f, process=True, merge_norm=True, merge_tex=True); m.update_faces(m.nondegenerate_faces()); l = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces)); cnt, big = np.bincount(l), np.bincount(l, m.area_faces); m.update_faces((cnt[l] > 60) | (big[l] > 1.2e-4)); m.remove_unreferenced_vertices(); low.append((n, m.vertices.astype(np.float64), m.faces.astype(np.int64))); atlas.add_mesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32)); print(n, len(F), "->", len(m.faces), round(time.time() - t, 1), "s", flush=True); del V, F
    co, po = xatlas.ChartOptions(), xatlas.PackOptions(); co.max_iterations = 2; co.normal_deviation_weight = 1.2; co.max_cost = 4.0; po.resolution = size; po.padding = 6 * size // 4096 + 2; po.bruteForce = False; po.rotate_charts = True; atlas.generate(co, po, verbose=False); print("laid flat", atlas.width, atlas.height, "used", round(float(atlas.utilization), 2) if np.isscalar(atlas.utilization) else atlas.utilization, "charts", atlas.chart_count, round(time.time() - t, 1), "s", flush=True); out = dict(size=size); names = []
    for i, (n, V, F) in enumerate(low):
        vm, f, uv = atlas[i]; N = smooth(V, F); out[n + "/V"], out[n + "/N"], out[n + "/F"], out[n + "/uv"] = V[vm], N[vm], f.astype(np.int64), uv.astype(np.float64) * (max(atlas.width, 1) / size if uv.max() > 1.01 else 1); names.append(n)
    np.savez(here / "build" / f"{group}_low.npz", names=np.array(names), **out)
def grain(n, V):
    """The direction of the warp at every point: down the trunk, down the arm, down the leg."""
    from fit import J
    if n.startswith("sleeve"): d = unit(J["fore" + n[-1]] - J["arm" + n[-1]]); return np.repeat(-d[None], len(V), 0)
    return np.repeat([[0, 1., 0]], len(V), 0)
def metres(n, V, N, F, uv):
    """The same flat layout once more in metres and turned so that the weave runs true: for the fine cloth pictures that repeat."""
    from scipy.sparse.csgraph import connected_components; import scipy.sparse as sp; e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]]); _, lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(V), len(V))), directed=False); a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; p, q, r = uv[F[:, 0]], uv[F[:, 1]], uv[F[:, 2]]; e1, e2, d1, d2 = b - a, c - a, q - p, r - p; det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; ok = np.abs(det) > 1e-14; k = np.where(ok, 1 / np.where(ok, det, 1), 0)[:, None]; T, B = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * k, (e2 * d1[:, :1] - e1 * d2[:, :1]) * k; A3 = np.linalg.norm(np.cross(e1, e2), axis=1); g = grain(n, a); L = lab[F[:, 0]]; m = lab.max() + 1; s = np.sqrt(np.bincount(L, A3, m) / np.maximum(np.bincount(L, np.abs(det), m), 1e-15)); gu, gv = np.bincount(L, (unit(T) * g).sum(1) * A3, m), np.bincount(L, (unit(B) * g).sum(1) * A3, m); an = np.arctan2(gu, gv); ca, sa = np.cos(an[lab]), np.sin(an[lab]); w = uv * s[lab][:, None]; return np.stack([w[:, 0] * ca - w[:, 1] * sa, w[:, 0] * sa + w[:, 1] * ca], 1)
def texels(uv, F, size):
    """Which triangle covers a picture point, and where in it. The first row of the picture is v = 0, as in glTF."""
    import raster; return raster.fill((uv[F] * size).astype(np.float64), size, size, .8)
def grow(im, k, n=10, tile=1024):
    """Colours run over the seams so that no other colour is filtered in. Tile by tile, so that it needs little memory."""
    out, m0 = im.astype(np.float32, copy=True), n + 2; H, W = k.shape
    for y in range(0, H, tile):
        for x in range(0, W, tile):
            a, b, c, d = max(0, y - m0), min(H, y + tile + m0), max(0, x - m0), min(W, x + tile + m0); q, kk = im[a:b, c:d].astype(np.float32, copy=True), k[a:b, c:d].astype(np.float32)
            if kk.all() or not kk.any(): continue
            for _ in range(n):
                s = cv2.blur(kk, (3, 3)); m = (kk == 0) & (s > 0)
                if not m.any(): break
                r = cv2.blur(q * kk[..., None], (3, 3)); q[m] = r[m] / s[m][:, None]; kk[m] = 1
            out[y:y + tile, x:x + tile] = q[y - a:y - a + tile, x - c:x - c + tile]
    return out
def paint(group):
    import out as writer, colours; d = np.load(here / "build" / f"{group}_low.npz"); size = int(d["size"]) // (1 if "--full" in sys.argv else 2); t = time.time(); base = np.zeros((size, size, 3), np.float32); nor = np.full((size, size, 3), (.5, .5, 1.), np.float32); orm = np.zeros((size, size, 3), np.float32); done = np.zeros((size, size), bool); only = [a for a in sys.argv[3:] if a[0] != "-"]; others = np.zeros((size, size), bool)      # names behind the group: only these parts, the rest of the pictures stays as it is
    for n in [str(q) for q in d["names"]]:
        if only and n not in only: others |= texels(d[n + "/uv"], d[n + "/F"], size)[0] >= 0; continue
        V, N, F, uv = d[n + "/V"], d[n + "/N"], d[n + "/F"], d[n + "/uv"]; T = writer.tangents(V, N, uv, F); tid, bar = texels(uv, F, size); on = tid >= 0; f = F[tid[on]]; w = bar[on].astype(np.float32); mix = lambda A: np.einsum("nk,nkc->nc", w, A[f].astype(np.float32)); P, Nn, Tt = mix(V), unit(mix(N)), mix(T[:, :3]); sg = T[f[:, 0], 3].astype(np.float32); Tt = unit(Tt - Nn * (Tt * Nn).sum(1, keepdims=True)); Bt = np.cross(Nn, Tt) * sg[:, None]
        HV, HF = high(n); HN = smooth(HV, HF).astype(np.float32); m = trimesh.Trimesh(HV, HF, process=False); R = rays(m); h = .0045; got = np.full(len(P), -1); X = np.zeros_like(P)
        # out from a little above the reduced surface, down to the sculpt
        for a in range(0, len(P), 2000000):
            s = slice(a, a + 2000000); loc, ri, ti = R.intersects_location((P[s] + Nn[s] * h).astype(np.float64), -Nn[s].astype(np.float64), multiple_hits=False); near = np.linalg.norm(loc - (P[s][ri] + Nn[s][ri] * h), axis=1) < 2 * h; got[a + ri[near]] = ti[near]; X[a + ri[near]] = loc[near]
        hit = got >= 0; g = HF[got[hit]]; tri = HV[g]; bc = trimesh.triangles.points_to_barycentric(tri, X[hit], method="cramer"); hn = unit(np.einsum("nk,nkc->nc", bc, HN[g])); K = Nn.copy(); K[hit] = hn; flip = (K * Nn).sum(1) < .15; K[flip] = Nn[flip]; P2 = np.where(hit[:, None], X, P); K = colours.bump(n, P2, K); ts = np.stack([(K * Tt).sum(1), (K * Bt).sum(1), (K * Nn).sum(1)], 1); del HV, HF, HN, m, R
        s = np.load(here / "build" / f"seen_{n}.npz"); from scipy.spatial import cKDTree; dd, jj = cKDTree(s["V"]).query(V, k=14); wj = np.clip(np.einsum("nkc,nc->nk", s["N"][jj], N), 0, 1) ** 3 / (dd + 4e-4) + 1e-6; ao = (s["ao"][jj] * wj).sum(1) / wj.sum(1); ao = (w * ao[f]).sum(1); ao = .34 + .66 * ao if group == "hoodie" else .12 + .88 * ao; col, rough, mask = colours.of(n, P2.astype(np.float64), K.astype(np.float64), ao); base[on] = col; nor[on] = ts * .5 + .5; orm[on] = np.stack([ao, rough, mask], 1); done |= on; print(n, on.sum(), "picture points, sculpt found for", round(float(hit.mean()), 3), round(time.time() - t, 1), "s", flush=True)
        del P, Nn, Tt, Bt, X, K, ts, P2, hn, tri, bc, got, tid, bar, w, f, col, rough, mask, ao
    base, nor, orm = (grow(q, done) for q in (base, nor, orm)); mine = done if not only else (cv2.dilate(done.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=9) > 0) & ~others
    def wr(n, a):
        f = str(here / "build" / f"{group}_{n}.png"); im = (np.clip(a[..., ::-1], 0, 1) * 255 + .5).astype(np.uint8)
        if only: was = cv2.imread(f); was[mine] = im[mine]; im = was
        cv2.imwrite(f, im)
    srgb = np.where(base <= .0031308, base * 12.92, 1.055 * np.clip(base, 0, 1) ** (1 / 2.4) - .055); wr("base", srgb); wr("normal", nor); wr("orm", orm); print(group, "painted", round(time.time() - t, 1), "s")
if __name__ == "__main__":
    if sys.argv[1] == "seen": seen()
    else: globals()[sys.argv[1]](sys.argv[2])

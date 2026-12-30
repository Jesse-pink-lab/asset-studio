"""Irons creases and small bumps of the sculpt out of the sleeves near the arm holes, on the fine net and on the reduced one alike, so that the relief picture can be painted anew without laying the cloth flat again.

python crew/iron.py        changes crew/build/sleeve{L,R}_hi.npz (kept once as *_hi_before_iron.npz) and the sleeves in crew/build/hoodie_low.npz; then: bake.py paint hoodie --full
"""
import sys, shutil; from pathlib import Path; import numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree
here = Path(__file__).resolve().parent; sys.path[:0] = [str(here), str(here.parent / "art")]
import colours, bake; from fit import J
ease = colours.ease; unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-15); B = here / "build"
def fresh(f, keep):
    """The file as the steps before made it. Ironed files carry a mark; one without it is new and becomes the original."""
    if "ironed" not in np.load(f).files: shutil.copy(f, keep)
    return {k: v for k, v in np.load(keep).items()}
def around(F, n):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A.data[:] = 1; return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
def loops(F, most_points=400):
    """The closed edges of a net, each as a list of points."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); _, first, cnt = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True); go = {}
    for a, b in e[first[cnt == 1]]: go.setdefault(a, []).append(b)
    out = []
    for a in list(go):
        while go.get(a):
            L, c = [], a
            while go.get(c) and len(L) < most_points:
                L.append(c); c = go[c].pop()
                if c == a: break
            if c == a and len(L) > 2: out.append(np.array(L))
    return out
def pieces(F, n):
    """Of every point: how many triangles its piece of the net has. Small pieces are the round patches that fit.py laid under the tunnels of the sculpt."""
    from scipy.sparse.csgraph import connected_components; e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]]); l = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1]; return np.bincount(l[F[:, 0]], minlength=l.max() + 1)[l], l
def pinch(V, F, most=.080, reach=.022):
    """Draws the small holes of a net shut: all points of the edge go to its middle, and the cloth around settles. Returns places, net, and where something moved (0..1). Points are already one per place."""
    V = V.copy(); near = np.zeros(len(V)); one = np.arange(len(V)); n = 0; size = pieces(F, len(V))[0]
    for L in loops(F):
        q = V[L]
        if size[L[0]] > 400 and np.linalg.norm(q - np.roll(q, -1, 0), axis=1).sum() < most: c = q.mean(0); r = np.linalg.norm(q - c, axis=1).max(); near = np.maximum(near, ease(r + reach, r + .3 * reach, np.linalg.norm(V - c, axis=1))); V[L] = c; one[L] = L[0]; n += 1
    if n:
        f = one[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; near = near * (size > 400); M = around(f, len(V))
        for _ in range(140): V = V + .6 * near[:, None] * (M @ V - V) * (np.asarray(M.sum(1)).ravel() > 0)[:, None]
        V = V[one]
    return V, near, n
def ironed(side):
    keep, f = B / f"sleeve{side}_hi_before_iron.npz", B / f"sleeve{side}_hi.npz"
    d = fresh(f, keep); one, inv = np.unique(d["V"].astype(np.float64).round(6), axis=0, return_inverse=True); inv = inv.ravel(); F = inv[d["F"].astype(np.int64)]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; V, shut, holes = pinch(one, F); M = around(F, len(one)); L = colours.lines()["arm" + side]; near = cKDTree(L).query(V)[0]; A_, C_ = J["arm" + side], J["fore" + side]; t = (V - A_) @ unit(C_ - A_)
    zone = ease(.085, .060, near) * ease(.115, .085, t)      # the shoulder of the sleeve, down to the badge
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); q, cnt = np.unique(e, axis=0, return_counts=True); rim = np.unique(q[cnt == 1]); free = ease(.004, .012, cKDTree(V[rim]).query(V)[0]) if len(rim) else 1.0      # open edges stay where they are
    big = [q for q in loops(F, 6000) if len(q) > 60]; rim = np.unique(np.concatenate(big)) if big else rim; free = ease(.004, .012, cKDTree(V[rim]).query(V)[0]); calm = V.copy()
    for _ in range(26): calm = calm + .55 * (M @ calm - calm)
    n = np.zeros_like(V); c = np.cross(calm[F[:, 1]] - calm[F[:, 0]], calm[F[:, 2]] - calm[F[:, 0]]); [np.add.at(n, F[:, k], c) for k in range(3)]; off = np.abs(((V - calm) * unit(n)).sum(1)); z_ = zone * free > .5; lim = np.percentile(off[z_], 98.2); print(f"  roughness near the arm hole: half under {np.median(off[z_]) * 1000:.2f} mm, limit {lim * 1000:.2f} mm, worst {off[z_].max() * 1000:.2f} mm")
    seed = np.nonzero(z_ & (off > lim))[0]; w = (zone * free * ease(.0115, .0050, cKDTree(V[seed]).query(V)[0]))[:, None]
    for _ in range(220): V = V + .6 * w * (M @ V - V)
    D = V - one; l = np.linalg.norm(D, axis=1, keepdims=True); V = one + D * np.minimum(1, np.maximum(.006, .012 * (shut > .02)[:, None]) / np.maximum(l, 1e-9)); w = np.maximum(w, shut[:, None])
    moved = V - one; print(f"sleeve {side}: {int((w > .5).sum())} of {int((zone > .5).sum())} points near the arm hole ironed, {holes} small holes drawn shut, at most {np.linalg.norm(moved, axis=1).max() * 1000:.1f} mm", flush=True); d["V"] = V[inv].astype(d["V"].dtype); np.savez(f, **d, ironed=1); return one, moved, w[:, 0]
if __name__ == "__main__":
    g = B / "hoodie_low.npz"; k0 = B / "hoodie_low_before_iron.npz"
    h = fresh(g, k0)
    for s in "LR":
        P, D, w = ironed(s); n = "sleeve" + s; v = h[n + "/V"].astype(np.float64); dd, j = cKDTree(P).query(v, k=6); q = 1 / (dd + 2e-4) ** 2; q /= q.sum(1, keepdims=True); v2 = v + np.einsum("nk,nkc->nc", q, D[j]); one, inv = np.unique(v.round(6), axis=0, return_inverse=True); inv = inv.ravel(); F = inv[h[n + "/F"]]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; M = around(F, len(one)); u = np.zeros_like(one); u[inv] = v2; ww = np.zeros(len(one)); ww[inv] = (q * w[j]).sum(1)
        u, shut, _ = pinch(u, F); ww = np.maximum(ww, shut)
        for _ in range(12): u = u + .5 * ww[:, None] * (M @ u - u)
        import out as writer; h[n + "/V"] = u[inv]; nn = writer.normals(h[n + "/V"], h[n + "/F"]); dead = np.linalg.norm(nn, axis=1) < .5; nn[dead] = nn[~dead][cKDTree(h[n + "/V"][~dead]).query(h[n + "/V"][dead])[1]] if dead.any() else nn[dead]; h[n + "/N"] = nn
        # the shade of a crease goes with the crease
        q0, q1 = B / f"seen_{n}_before_iron.npz", B / f"seen_{n}.npz"
        z = fresh(q1, q0); Z = z["V"].astype(np.float64); k = w[cKDTree(P).query(Z)[1]]; free_ = np.nonzero(k < .05)[0]; at = np.nonzero(k >= .05)[0]; dd, j = cKDTree(Z[free_]).query(Z[at], k=24); calm = np.percentile(z["ao"][free_][j], 60, axis=1); z["ao"] = z["ao"].copy(); z["ao"][at] = np.maximum(z["ao"][at], z["ao"][at] * (1 - k[at]) + calm * k[at]); np.savez(q1, **z, ironed=1)
    np.savez(g, **h, ironed=1); print("reduced sleeves follow")

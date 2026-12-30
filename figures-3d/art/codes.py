"""Sixteen movements of a face, from people who were scanned while they made them.

GNM, Google's head model, comes with a small decoder for twenty named expressions, learned from scans (gnm/shape/semantic_sampler.py): happy, snarl, squint, lips rolled in ...
Here each of them is decoded, split into the parts of the face that do it, and carried to one villager's own head:
  codes(neutral) -> {name: offsets of every point of the head}, in the head's own frame
A face is a mixture of these, as in the facial action coding system (the numbers in brackets are its action units).

third_party/venv/Scripts/python.exe art/codes.py farmer2        draws them all to .agents/look/codes_farmer2.png
"""
import sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent; sys.path[:0] = [str(root), str(root / "motion")]
from body import H as HM, GH
import faces
D = np.load(root.parent / "third_party/gnm/gnm/shape/data/semantic_sampler/expression_decoder_model.npz", allow_pickle=False)
LABEL = "surprise disgust suck compress stretch happy squint platysma blow funneler smile_wide corners_down pucker wink_left wink_right mouth_left mouth_right lips_roll_in snarl tongue".split()
E = HM["expression_basis"].astype(np.float64); T = HM["template_vertex_positions"].astype(np.float64); SK = GH["skin_exterior"]
PART = np.array([str(n).rsplit("_", 1)[0] for n in HM["expression_names"]]); EYE, LOW = np.char.endswith(PART, "eye_region"), PART == "lower_face_region"
NAMES = ("blink", "down", "up", "browIn", "browL", "browR", "frown", "squint", "smileL", "smileR", "sad", "press", "pucker", "lip", "jaw", "wide")
def decode(name):
    """The average scan of one named expression, as coefficients of the expression basis."""
    x = np.concatenate([np.zeros(int(D["latent_dim"])), np.eye(int(D["condition_dim"]))[LABEL.index(name)]])
    for i, a in enumerate(D["activations"]): x = x @ D[f"kernel_{i}"] + D[f"bias_{i}"]; x = np.maximum(x, 0) if "relu" in str(a) else x
    return x
def moved(z, part): return np.tensordot(np.where(part, z, 0), E, 1)
def side(V, s, soft=.010):
    """1 on one side of the face, 0 on the other, soft across the middle."""
    return 1 / (1 + np.exp(-s * V[:, :1] / soft * 2.2))
def ball(N, eye):
    """Middle and radius of an eyeball, from its white (the cornea bulges further out)."""
    from scipy.optimize import least_squares
    e = GH[eye] & GH["eye_exteriors"]; P = N[e & (T[:, 2] < T[e, 2].max() - .008)]; q = least_squares(lambda q: np.linalg.norm(P - q[:3], axis=1) - q[3], np.r_[P.mean(0), .0145]).x; return q[:3], float(q[3])
def ease(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def rim(eye):
    """The edge of the two lids, as the model is built: where the visible skin turns into the pocket behind it. (upper, lower), each from the inner corner to the outer one."""
    so, sk, F, s = GH["eye_sockets"], GH["skin"], HM["triangles"], 1 if eye == "left_eye" else -1; e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0); e = e[(so[e[:, 0]] != so[e[:, 1]]) & sk[e].all(1)]
    i = np.unique(np.where(so[e[:, 0]], e[:, 1], e[:, 0])); i = i[T[i, 0] * s > 0]; x = T[i, 0] * s; p, q = i[x.argmin()], i[x.argmax()]; line = T[p, 1] + (T[i, 1 - 1] * s - x.min()) / np.ptp(x) * (T[q, 1] - T[p, 1]); up = (T[i, 1] > line) | (i == p) | (i == q); low = (T[i, 1] < line) | (i == p) | (i == q); arc = lambda m: i[m][np.argsort(x[m])]; return arc(up), arc(low)
def lid(N, eye, upper, lower):
    """Lids slide over the eyeball. upper: degrees the upper lid's edge goes down in the middle (minus: up), or None to close; lower: degrees the lower one goes down.
    The lid moves as one plate; the skin above it unfolds from the crease, so the brow stays. The two corners of the eye hold still."""
    out = np.zeros_like(N); u, l = rim(eye); C, R = ball(N, eye); el = lambda P: np.arctan2(P[:, 1] - C[1], P[:, 2] - C[2]); s = 1 if eye == "left_eye" else -1; X = lambda i: N[i, 0] * s; at = lambda x, i: np.interp(x, np.maximum.accumulate(X(i)), el(N[i]))
    k = np.nonzero(GH["skin"] & (np.linalg.norm(N - C, axis=1) < .034) & (N[:, 2] > C[2] - .001) & (X(slice(None)) > X(u).min() - .001) & (X(slice(None)) < X(u).max() + .001))[0]; x, e = X(k), el(N[k]); a, b = at(x, u), at(x, l); gap = np.maximum(a - b, 0); g = np.linspace(X(u).min(), X(u).max(), 60); most = (at(g, u) - at(g, l)).max(); share = (gap / most) ** .7; up = e > (a + b) / 2
    if upper is None: tu, tl = gap * 1.02, -gap * .02
    else: tu, tl = np.minimum(np.radians(upper) * share, gap * .95), np.radians(lower) * share
    f = np.where(up, np.where(e < a + .06, 1, 1 - ease((e - a - .06) / .50)) * tu, np.where(e > b - .03, 1, 1 - ease((b - e - .03) / .36)) * tl); q = N[k] - C; cs, sn = np.cos(-f), np.sin(-f); new = np.stack([q[:, 0], q[:, 1] * cs + q[:, 2] * sn, q[:, 2] * cs - q[:, 1] * sn], 1)
    # Never through the eyeball: what was the outside of the lid stays a millimetre and a half above it, its inner side half a millimetre.
    was = np.linalg.norm(q, axis=1); ln = np.linalg.norm(new, axis=1); r = np.minimum(was, R + np.where(GH["eye_sockets"][k], .0004, .0014)); m = (np.abs(f) > .005) & (ln < r) & (was > R - .001); new[m] *= (r[m] / ln[m])[:, None]; out[k] = new - q; return out
def along(seeds, reach=.022):
    """Way over the skin from the edge of a lid to every point, metres: in a fold two points lie close together and are yet far apart for the skin."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import dijkstra
    F = HM["triangles"]; F = F[GH["skin"][F].all(1)]; e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0); w = np.linalg.norm(T[e[:, 0]] - T[e[:, 1]], axis=1); n = len(T); return dijkstra(coo_matrix((w, (e[:, 0], e[:, 1])), (n, n)).tocsr(), directed=False, indices=np.asarray(seeds), min_only=True, limit=reach)
def slide(N, eye, upper, lower):
    """Lids that go as scanned people's do: the edges are led over the eyeball, and what the skin above and below does with that comes from the model's own eye expressions. A heavy
    fold over the eye stays where it is and the lid slides out from under it; turned as one piece it bulged like a pouch.
    upper: degrees the upper edge goes down in the middle (minus: up), None to close; lower: degrees the lower one goes down."""
    u, l = rim(eye); C, R = ball(N, eye); s = 1 if eye == "left_eye" else -1; X = lambda i: N[i, 0] * s; el = lambda P: np.arctan2(P[:, 1] - C[1], P[:, 2] - C[2]); at = lambda x, i: np.interp(x, np.maximum.accumulate(X(i)), el(N[i]))
    def turned(i, f): q = N[i] - C; c, n = np.cos(f), np.sin(f); return C + np.stack([q[:, 0], q[:, 1] * c + q[:, 2] * n, q[:, 2] * c - q[:, 1] * n], 1)
    gu, gl = np.maximum(el(N[u]) - at(X(u), l), 0), np.maximum(at(X(l), u) - el(N[l]), 0); most = max(gu.max(), 1e-6); flat = .7 if upper is None or upper > 0 else .5
    fu, fl = (-gu * 1.0, gl * .015) if upper is None else (-np.minimum(np.radians(upper) * (gu / most) ** flat, gu * .95), -np.radians(lower) * (gl / most) ** flat)
    goal = np.concatenate([turned(u, fu) - N[u], turned(l, fl) - N[l]]); ids = np.concatenate([u, l]); part = PART == ("left_eye_region" if s > 0 else "right_eye_region"); e = E[part]; far = along(ids)
    still = np.nonzero(GH["skin_exterior"] & (np.linalg.norm(T - T[GH[eye]].mean(0), axis=1) < .05) & ~np.isfinite(far))[0][::3]; A = e[:, ids].transpose(1, 2, 0).reshape(-1, len(e)); H = e[:, still].transpose(1, 2, 0).reshape(-1, len(e)); M = A.T @ A / len(ids) + .05 * H.T @ H / len(still) + 4e-8 * np.eye(len(e)); d = np.tensordot(np.linalg.solve(M, A.T @ goal.reshape(-1) / len(ids)), e, 1)
    # What the expressions cannot reach is made up for close to the edge, and nothing goes through the ball.
    from scipy.spatial import cKDTree
    near = np.nonzero(np.isfinite(far))[0]
    for i, g in ((u, goal[:len(u)]), (l, goal[len(u):])):
        fa = along(i); k = np.nonzero(np.isfinite(fa))[0]; dist, j = cKDTree(T[i]).query(T[k], k=3); w = 1 / (dist + 1e-4) ** 2; w /= w.sum(1, keepdims=True); d[k] += ((g - d[i])[j] * w[:, :, None]).sum(1) * (1 - ease(fa[k] / .0085))[:, None]
    P = N[near] + d[near]; q = P - C; r = np.linalg.norm(q, axis=1); was = np.linalg.norm(N[near] - C, axis=1); least = np.minimum(was, R + np.where(GH["eye_sockets"][near], .0003, .0012)); m = (r < least) & (N[near, 2] > C[2] - .001) & (was > R - .002) & (np.linalg.norm(d[near], axis=1) > 2e-4); P[m] = C + q[m] * (least[m] / r[m])[:, None]; d[near] = P - N[near]; d[~GH["skin"]] = 0; return d
MIRROR = HM["mirror_indices"]
def even(d):
    """The same on both sides of the face: what one averaged scan does more on one side is nobody's habit here."""
    return (d + d[MIRROR] * [-1, 1, 1]) / 2
def codes(N):
    """All sixteen for the head N (points of the GNM head at rest, metres)."""
    lab = {n: decode(n) for n in ("compress", "stretch", "happy", "squint", "smile_wide", "corners_down", "pucker", "snarl", "surprise")}; out = {}
    old = faces.shapes(N); both = lambda up, low: slide(N, "left_eye", up, low) + slide(N, "right_eye", up, low); out["blink"] = both(None, 0)
    brow = np.nonzero((GH["left_brow_region"] | GH["right_brow_region"] | GH["middle_brow_region"] | GH["forehead_region"]) & SK)[0]; c = {s: T[GH[s] & GH["eye_interiors"]].mean(0) for s in ("left_eye", "right_eye")}
    lash = np.concatenate([np.concatenate(rim(s)) for s in ("left_eye", "right_eye")]); still = np.nonzero(SK & (T[:, 1] < c["left_eye"][1] - .012))[0][::9]; hold = np.concatenate([lash, lash, still])
    def brows(want): return faces.solve(brow, want, np.ones(len(brow)), 1e-7, hold, 6.0)[0]
    lift = moved(lab["stretch"], EYE)[brow] * [.5, 1.35, 1]; x = np.abs(T[brow, 0]); inner = np.clip((.040 - x) / .022, 0, 1)[:, None]; inner = inner * inner * (3 - 2 * inner)
    out["browIn"] = even(brows(lift * inner * 1.25)); wing = lift * (1 - inner) * 1.15
    wing = even(brows(wing)); out["browL"], out["browR"] = wing * side(T, 1), wing * side(T, -1)
    down = moved(lab["compress"], EYE)[brow]; q = moved(lab["squint"], EYE)[brow]; out["frown"] = even(brows((down * .5 + q * .5) * 1.1))
    # Squinting is done by the ring muscle round the eye: lids and cheek, not the brow. Half of the brow's part stays, as it does in people.
    out["squint"] = even(moved(lab["squint"], EYE)) - .6 * out["frown"]
    # Looking down and up: the lids go with the eye.
    out["down"] = both(20, 9); out["up"] = both(-13, -3.5) + .22 * (out["browL"] + out["browR"]) + .15 * out["browIn"]
    # The mouth. A smile that keeps the lips together: corners and cheeks as in the scan, the middle of the lips follows without opening.
    lips = GH["upper_lip"] | GH["lower_lip"]; ul, ll = np.nonzero(GH["upper_lip"] & SK)[0], np.nonzero(GH["lower_lip"] & SK)[0]; hap = (moved(lab["happy"], LOW) + moved(lab["smile_wide"], LOW)) / 2; cheek = np.nonzero(SK & (GH["left_cheek_region"] | GH["right_cheek_region"] | GH["left_infraorbital_region"] | GH["right_infraorbital_region"] | GH["nose_region"]))[0]
    lx = T[np.nonzero(lips & SK)[0], 0]; wide = np.abs(lx).max(); far = lambda i: np.clip(np.abs(T[i, 0]) / wide, 0, 1)[:, None] ** 1.5; shut = lambda i: hap[i] * far(i) + (hap[ul].mean(0) + hap[ll].mean(0)) / 2 * [0, .8, .8] * (1 - far(i)); chin = np.nonzero(GH["chin_region"] & SK)[0]
    ids = np.concatenate([ul, ll, cheek, chin]); want = np.concatenate([shut(ul), shut(ll), hap[cheek], hap[chin] * .3]); smile = faces.solve(ids, want, np.r_[np.full(len(ul) + len(ll), 1.6), np.ones(len(cheek)), np.full(len(chin), .4)], 2e-7)[0]; smile = smile + moved(lab["happy"], EYE) * .5
    # Where the lips meet they go the same way: pairs of points across the mouth, nearest to each other.
    from scipy.spatial import cKDTree
    d_, j_ = cKDTree(N[ul]).query(N[ll]); near = d_ < np.percentile(d_, 45); z = faces.solve(ids, want, np.r_[np.full(len(ul) + len(ll), 1.6), np.ones(len(cheek)), np.full(len(chin), .4)], 2e-7)[1]; G = (E[:, ll[near]] - E[:, ul[j_[near]]]).transpose(1, 2, 0).reshape(-1, len(E)); A = E[:, ids].transpose(1, 2, 0).reshape(-1, len(E)); w_ = np.repeat(np.r_[np.full(len(ul) + len(ll), 1.6), np.ones(len(cheek)), np.full(len(chin), .4)], 3)[:, None]
    M = (A * w_).T @ (A * w_) / len(ids) + 40 * G.T @ G / near.sum() + 2e-7 * np.eye(len(E)); z = np.linalg.solve(M, (A * w_).T @ (want.reshape(-1) * w_[:, 0]) / len(ids)); smile = even(np.tensordot(z, E, 1) + moved(lab["happy"], EYE) * .4); out["smileL"], out["smileR"] = smile * side(T, 1), smile * side(T, -1)
    out["sad"] = even(moved(lab["corners_down"], LOW)) * 1.15; out["press"] = even(moved(lab["compress"], LOW)) * .8; out["pucker"] = even(moved(lab["pucker"], LOW))
    out["lip"] = even(moved(lab["snarl"], LOW)); out["jaw"] = even(moved(lab["stretch"], LOW)) * .45 + old["talk"] * .35; out["wide"] = even(moved(lab["smile_wide"], LOW)) * .8
    return {n: out[n] for n in NAMES}
if __name__ == "__main__":
    import cv2
    from body import resting
    sys.path.insert(0, str(root.parent / ".agents")); import express_look as look
    for who in sys.argv[1:]:
        N = resting(who).astype(np.float64); C = codes(N); tiles = []; mix = dict(rest={}, **{n: {n: 1} for n in NAMES}, smile=dict(smileL=1, smileR=1, squint=.35), laugh=dict(smileL=1, smileR=1, squint=.7, jaw=.55, lip=.5), doubt=dict(browL=1, frown=.35, press=.5), wonder=dict(browIn=.8, browL=1, browR=1, up=.6, jaw=.35))
        for n, m in mix.items():
            d = sum((w * C[k] for k, w in m.items()), np.zeros_like(N)); V = N + d; pitch = np.radians(22 * m.get("down", 0) - 15 * m.get("up", 0))
            for s in ("left_eye", "right_eye"): c, _ = ball(N, s); i = GH[s]; q = V[i] - c; V[i] = c + np.stack([q[:, 0], q[:, 1] * np.cos(pitch) - q[:, 2] * np.sin(pitch), q[:, 2] * np.cos(pitch) + q[:, 1] * np.sin(pitch)], 1)
            im = look.picture(V.astype(np.float32)); cv2.putText(im, n, (6, 20), 0, .55, (0, 0, 0), 1, cv2.LINE_AA); tiles.append(im); q = np.linalg.norm(d, axis=1)[SK] * 1000
            if n in NAMES: print(f"{n:8s} most {q.max():5.1f} mm, moves {int((q > .05).sum())} points")
        cv2.imwrite(str(root.parent / f".agents/look/codes_{who}.png"), np.concatenate([np.concatenate(tiles[i:i + 7], 1) for i in range(0, len(tiles), 7)], 0)[..., ::-1])

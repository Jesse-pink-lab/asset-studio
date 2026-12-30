"""His bones, and how strongly every point hangs on which bone.

Bones: the 22 joints of the movement library (output/swarm-results/play-a, skeleton.js), three for every finger, one that lets the forearm twist, one that keeps the shoulder from twisting,
the eyes, and "riders": small bones for things that swing (rings, antenna, zip, cords, hood). A rider hangs on a mixture of bones; the page works that out in every picture (extras.riders).
"""
import sys; from pathlib import Path; import numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
import fit; from fit import D, S, H, GH, J64; from body import SW, JN, ji, H2B, B
SIDE = (("L", "left"), ("R", "right")); FING = ("thumb", "index", "middle", "ring", "pinky")
JOINTS = ["hips", "spine", "chest", "chest2", "neck", "head", "clavL", "armL", "foreL", "handL", "clavR", "armR", "foreR", "handR", "thighL", "shinL", "footL", "toeL", "thighR", "shinR", "footR", "toeR"]; PARENT = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]
GN = dict(hips="hips", spine="spine_1", chest="spine_2", chest2="spine_3", neck="neck", head="head")
for s, l in SIDE: GN.update({"clav" + s: l + "_shoulder", "arm" + s: l + "_arm", "fore" + s: l + "_elbow", "hand" + s: l + "_hand", "thigh" + s: l + "_leg", "shin" + s: l + "_knee", "foot" + s: l + "_foot", "toe" + s: l + "_toe_base"})
BONES, PAR, AT = list(JOINTS), list(PARENT), [J64[GN[n]] for n in JOINTS]
def bone(n, parent, at): BONES.append(n); PAR.append(BONES.index(parent)); AT.append(np.asarray(at, float))
for s, l in SIDE:
    for f in FING:
        for k in (1, 2, 3): bone(f"{f}{k}{s}", "hand" + s if k == 1 else f"{f}{k - 1}{s}", J64[f"{l}_hand_{f}_{k}"])
for s, l in SIDE: bone("wrist" + s, "fore" + s, J64[l + "_hand"]); bone("roll" + s, "arm" + s, J64[l + "_arm"])
import codes
BALL = {n: codes.ball(H.astype(np.float64), e) for n, e in (("eyeL", "left_eye"), ("eyeR", "right_eye"))}
for n in ("eyeL", "eyeR"): bone(n, "head", BALL[n][0])
IX = {n: i for i, n in enumerate(BONES)}
def ease(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def gnm_weights():
    """The body model's own weights on these bones. The forearm's skin takes over the hand's twist little by little, the shoulder's keeps out of the arm's twist."""
    M = np.zeros((len(JN), len(BONES)))
    for i, n in enumerate(JN):
        if n in GN.values(): M[i, IX[next(k for k, v in GN.items() if v == n)]] = 1
        elif "_hand_" in n: l, f, k = n.split("_hand_")[0], *n.split("_hand_")[1].split("_"); M[i, IX[f"{f}{min(int(k), 3)}{'L' if l == 'left' else 'R'}"]] = 1
        else: M[i, IX["head"]] = 1
    W = SW @ M; return share(W, fit.BV)
def share(W, V):
    """Splits the arm's and forearm's share by where a point lies along them."""
    W = W.copy()
    for s in "LR":
        a, b, c = AT[IX["arm" + s]], AT[IX["fore" + s]], AT[IX["hand" + s]]
        t = np.clip((V - b) @ (c - b) / ((c - b) @ (c - b)), 0, 1); k = ease(.12, .97, t); w = W[:, IX["fore" + s]].copy(); W[:, IX["wrist" + s]] += w * k; W[:, IX["fore" + s]] = w * (1 - k)
        t = np.clip((V - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1); k = 1 - ease(.02, .75, t); w = W[:, IX["arm" + s]].copy(); W[:, IX["roll" + s]] += w * k; W[:, IX["arm" + s]] = w * (1 - k)
    return W / W.sum(1, keepdims=True)
BODY = gnm_weights(); SKIN = np.nonzero(D["skin"])[0]
def spread(W, F, n, rounds, keep=None):
    """Weights flow into their neighbours: cloth has no sharp borders. Points at one place count as one."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A.data[:] = 1; M = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rounds): W = .5 * W + .5 * (M @ W)
    return W
def weld(V): return np.unique(np.round(V * 1e5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
def cloth(V, F, bones, rounds=20, cap=None, k=16, from_=None):
    """Weights for a garment: those of the nearest skin, on the allowed bones only, smoothed. cap: {bone: most}"""
    _, first, inv = weld(V); inv = inv.ravel(); v = V[first]; f = inv[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; allow = np.array([IX[b] for b in bones]); src = SKIN if from_ is None else from_; good = src[BODY[src][:, allow].sum(1) > .5]; d, j = cKDTree(fit.BV[good]).query(v, k=k); w = 1 / (d + .004) ** 2; w /= w.sum(1, keepdims=True); W = np.zeros((len(v), len(BONES))); sub = np.einsum("nk,nkb->nb", w, BODY[good[j]][:, :, allow]); W[:, allow] = sub / np.maximum(sub.sum(1, keepdims=True), 1e-9)
    for b, m in (cap or {}).items():
        i = IX[b]; over = np.maximum(W[:, i] - m, 0); W[:, i] -= over; W[:, IX["chest2" if b[:4] in ("clav", "neck") else "hips"]] += over
    W = spread(W, f, len(v), rounds); return W[inv]
PATCH = .084      # metres from the shoulder joint down to the middle of the patch (hard.plate)
TRUNK = ("hips", "spine", "chest", "chest2", "clavL", "clavR")
def arm(s): return ("chest2", "clav" + s, "arm" + s, "roll" + s, "fore" + s, "wrist" + s)
def leg(s): return ("hips", "thigh" + s, "shin" + s)
def calm_front(W, V):
    """Near the neck opening the collar bones move the cloth much less: otherwise a raised arm pushes the vest over the cords and the zip."""
    W = W.copy(); k = .20 + .80 * ease(.055, .150, np.abs(V[:, 0]))
    for b in ("clavL", "clavR"): d = W[:, IX[b]] * (1 - k); W[:, IX[b]] -= d; W[:, IX["chest2"]] += d
    return W
def on_vest(V):
    """The weights of the vest at places near it, and how far it is."""
    global VEST
    if VEST is None: d = np.load(here / "build/vest_low.npz"); v = d["vest/V"]; VEST = (cKDTree(v), Field(v, garment("vest", v, d["vest/F"])))
    return VEST[1](V), VEST[0].query(V)[0]
VEST = None
def garment(n, V, F):
    if n == "vest": return calm_front(cloth(V, F, TRUNK, 60, dict(clavL=.38, clavR=.38)), V)
    if n == "waist": return cloth(V, F, ("hips", "spine", "chest"), 30)
    if n == "hood":      # where it lies on the vest it moves exactly with the vest, so that nothing pokes through
        W = calm_front(cloth(V, F, ("chest", "chest2", "neck", "clavL", "clavR"), 40, dict(neck=.35, clavL=.30, clavR=.30)), V); vest, near = on_vest(V); t = ease(.034, .014, near)[:, None]; return W * (1 - t) + vest * t
    if n.startswith("sleeve"):      # the patch and the cloth under it move as one stiff piece, so that it stays round
        W = cloth(V, F, arm(n[-1]), 10); s = n[-1]; a, b, c_ = AT[IX["arm" + s]], AT[IX["fore" + s]], AT[IX["hand" + s]]; own = SKIN[BODY[SKIN][:, [IX[x + s] for x in ("arm", "roll", "fore", "wrist")]].sum(1) > .5]; dd, j = cKDTree(fit.BV[own]).query(V, k=6); w6 = 1 / (dd + .002) ** 2; w6 /= w6.sum(1, keepdims=True); direct = np.einsum("nk,nkb->nb", w6, BODY[own[j]]); cuff = ease(.006, .040, (V - b) @ ((c_ - b) / np.linalg.norm(c_ - b)))[:, None]; W = W * (1 - cuff) + direct * cuff      # below the elbow the sleeve has the skin's own weights, so that no arm comes through the cuff
        d = (b - a) / np.linalg.norm(b - a); c = a + d * PATCH; w = np.zeros(len(BONES)); at = (np.linalg.norm(V - c, axis=1) < .075) & ((V - c)[:, 0] * (1 if s == "L" else -1) > .02); w[[IX["arm" + s], IX["roll" + s]]] = W[at][:, [IX["arm" + s], IX["roll" + s]]].mean(0); w /= w.sum(); q = V - c; y = q @ d; r = q - y[:, None] * d; o = np.cross(d, [0, 0, 1.]); o /= np.linalg.norm(o); o *= np.sign(o[0]) * (1 if s == "L" else -1); lean = np.radians(20); m = np.cos(lean) * o + np.sin(lean) * np.array([0, 0, 1.]); u = np.cross(d, m); g = np.arctan2(r @ u, r @ m); far = np.hypot(g * np.linalg.norm(r, axis=1), y); t = ease(.068, .040, far)[:, None]; W = W * (1 - t) + w * t
        # in the arm hole the sleeve belongs to the trunk: when the arm goes up its edge stays there and the cloth stretches
        import colours; L = colours.lines()["arm" + s]; j = cKDTree(L).query(V)[1]; depth = (L[j, 0] - V[:, 0]) * (1 if s == "L" else -1); t = ease(-.048, .004, depth)[:, None]; T_ = on_vest(V)[0]; return W * (1 - t) + T_ * t
    if n == "trousers":
        names = ("hips", "thighL", "shinL", "thighR", "shinR"); W = cloth(V, F, names, 14)      # no point of one leg on the other's bones below the crotch
        soft = cloth(V, F, names, 70); m = np.exp(-((V[:, 1] - AT[IX["shinL"]][1]) / .085) ** 2)[:, None]; W = W * (1 - m) + soft * m      # round the knee the bend is spread wider, so that it stays round
        for a, b, sg in (("L", "R", 1), ("R", "L", -1)): m = ease(-.004, .012, V[:, 0] * sg) * ease(.80, .74, V[:, 1]); w = W[:, [IX["thigh" + b], IX["shin" + b]]].sum(1) * m; W[:, IX["thigh" + b]] *= 1 - m; W[:, IX["shin" + b]] *= 1 - m; W[:, IX["thigh" + a]] += w
        return W
    if n.startswith("boot"):
        s = "L" if n == "bootL" else "R"; W = np.zeros((len(V), len(BONES))); c = AT[IX["toe" + s]]; toe = ease(-.012, .030, V[:, 2] - c[2]); shaft = ease(.085, .150, V[:, 1]) * .55; W[:, IX["toe" + s]] = toe; W[:, IX["shin" + s]] = shaft * (1 - toe); W[:, IX["foot" + s]] = 1 - W[:, IX["toe" + s]] - W[:, IX["shin" + s]]; return W
    raise KeyError(n)
class Field:
    """The weights of a garment at any place near it, so that everything fixed to it goes exactly with it."""
    def __init__(s, V, W): s.t, s.W = cKDTree(V), W
    def __call__(s, P, k=8): d, j = s.t.query(np.atleast_2d(P), k=k); w = 1 / (d + .002) ** 2; w /= w.sum(1, keepdims=True); return np.einsum("nk,nkb->nb", w, s.W[j])
def head():
    """Weights of the head model: those of the body where it joins it."""
    ok = H2B >= 0; W = np.zeros((len(H), len(BONES))); W[:, IX["head"]] = 1; W[ok] = 0; W[np.ix_(np.nonzero(ok)[0], np.arange(BODY.shape[1]))] = BODY[H2B[ok]]; bad = W[:, [IX[b] for b in ("neck", "head", "chest2", "chest", "clavL", "clavR")]].sum(1) < .6; W[bad] = 0; W[bad, IX["head"]] = 1; return W / W.sum(1, keepdims=True)
def four(W):
    """The four strongest bones of every point, as bytes that add up."""
    o = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, o, 1); w = w / np.maximum(w.sum(1, keepdims=True), 1e-9); q = np.floor(w * 255 + .5).astype(int); q[:, 0] += 255 - q.sum(1); return np.where(q > 0, o, 0), q
if __name__ == "__main__":
    print(len(BONES), "bones"); off = [(np.array(AT[i]) - (AT[PAR[i]] if PAR[i] >= 0 else 0)).round(4).tolist() for i in range(22)]; print(dict(zip(JOINTS, off)))

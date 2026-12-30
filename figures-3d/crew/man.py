"""His body and head: the GNM body with his measures, the head fitted to his portraits. In metres, soles at the floor, facing +Z, his left is +X, arms 32 degrees out.

python crew/man.py            -> art/build/rescuer_body.npz and crew/look/man.jpg (the body laid over the owner's picture)
"""
import sys; from pathlib import Path; import numpy as np, cv2
try: import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)      # somebody may be playing on this computer: we wait our turn
except Exception: pass
cv2.setNumThreads(4)
root = Path(__file__).resolve().parents[1]; here = root / "crew"; sys.path[:0] = [str(root / "art"), str(here)]
from cast import CAST
NAME = "rescuer"; TALL = 1.80
CAST[NAME] = dict(eyes="brown", height=TALL, shape=dict(bust=.6, under=-.8, belly=-2.2, waist=-2.0, hip=-1.4, delt=1.2, arm=.45, neck=.4, thigh=-.3, shoulder=.2), hands=("man", NAME), head=.945)
import body
# Bones longer or shorter than the average man's (share of their length): his neck shows well above the hood, the shoulders sit low.
BONE = dict(skel_neck=.055, skel_head=.07, skel_left_shoulder=-.07, skel_right_shoulder=-.07, skel_spine_1=.0)
_solve = body.solve
def solve(shape):
    ident, got, big = _solve(shape)
    for k, v in BONE.items(): ident[body.ii[k]] += v
    return ident, got, big
body.solve = solve
# What is left to take off the trunk after the model's own measures: (height over the hip joint in metres, share of the width, share of the depth)
SLIM = [(-.20, 1, 1), (-.06, .965, .97), (.06, .885, .90), (.16, .89, .90), (.27, .955, .955), (.38, 1, 1), (.60, 1, 1)]
_pose = body.pose
def pose(V, J, world, SWv):
    """The same body with a slimmer trunk; arms and legs keep their size and only move with it."""
    out, P, M = _pose(V, J, world, SWv); h, a, b = np.array(SLIM).T; y = out[:, 1] - P[body.ji["hips"], 1]; t = SWv[:, [body.ji[n] for n in ("hips", "spine_1", "spine_2", "spine_3", "left_shoulder", "right_shoulder")]].sum(1); t = np.clip(t, 0, 1); t = t * t * (3 - 2 * t)
    from scipy.interpolate import PchipInterpolator as Pch
    z0 = P[body.ji["spine_1"], 2]; out = out.copy(); out[:, 0] *= 1 + (Pch(h, a)(np.clip(y, h[0], h[-1])) - 1) * t; out[:, 2] = z0 + (out[:, 2] - z0) * (1 + (Pch(h, b)(np.clip(y, h[0], h[-1])) - 1) * t); return out, P, M
body.pose = pose
# His strong neck lies outside what the head model was made from: its shape tears under the jaw and dents the nape. The average head is smooth there, so the difference to it is smoothed
# on neck, nape and skull; face and ears stay as they were fitted.
_resting = body.resting
def mended(N, rounds=260, ears=True):
    import scipy.sparse as sp
    from body import H, GH
    T = H["template_vertex_positions"].astype(np.float64); F = H["triangles"]; n = len(T); e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A.data[:] = 1; deg = np.asarray(A.sum(1)).ravel(); M = sp.diags(1 / np.maximum(deg, 1)) @ A
    keep = (GH["hockey_mask"] | GH["ears"] | ~GH["skin_exterior"]).astype(float); far = 1 - keep; w = far.copy()
    for _ in range(9): w = np.minimum(w, M @ w)      # eased in over nine rows of points round the face
    # the edge of the mask itself runs through the torn place under the jaw: give the jaw's corner free as well
    low = (T[:, 1] < T[GH["chin_region"], 1].mean() + .022) & (np.abs(T[:, 0]) > .036) & (T[:, 2] < .055) & GH["skin_exterior"] & ~GH["ears"]; w = np.maximum(w, np.where(low, 1.0, 0)); w = np.where(GH["skin_exterior"], w, 0)[:, None]; d = N - T; d0 = d.copy()
    for _ in range(rounds): d = d + .6 * w * (M @ d - d)
    # He is bald: the skull itself has to be smooth as well, without shrinking (one step in, one step out).
    V = T + d
    # The tops of his ears are round in the portraits; the fit left a corner there. The upper third is turned in a little, as one piece.
    for sg in ((1, -1) if ears else ()):
        e = GH["ears"] & (T[:, 0] * sg > 0); top, low = V[e, 1].max(), V[e, 1].min(); h = top - low; t = np.clip((V[:, 1] - (top - .42 * h)) / (.42 * h), 0, 1); t = t * t * (3 - 2 * t); near = np.clip((V[:, 0] * sg - (np.abs(V[e, 0]).max() - .030)) / .016, 0, 1); V[:, 0] -= sg * .0052 * t * near * e; V[:, 1] -= .0016 * t * near * e
    brow = V[GH["middle_brow_region"], 1].mean(); up = np.clip((V[:, 1] - brow - .020) / .030, 0, 1); back = np.clip((.055 - V[:, 2]) / .03, 0, 1) * np.clip((V[:, 1] - V[GH["ears"], 1].min() + .05) / .03, 0, 1); q = np.where(GH["skin_exterior"] & ~GH["ears"], np.maximum(up, back), 0)
    for _ in range(3): q = np.minimum(q, M @ q)
    q = q[:, None]
    for _ in range(90): V = V + .50 * q * (M @ V - V); V = V - .52 * q * (M @ V - V)
    return V
BACK = .0048      # metres: the side view shows the back of the skull that much further back than the fit, which has no marks there
def skull(V):
    from body import GH
    sk = GH["skin_exterior"] & ~GH["ears"]; top = V[sk][:, 1].max(); y = (top - V[:, 1]) * .240 / (top - V[GH["chin_region"]][:, 1].min()); z0 = V[GH["ears"]][:, 2].mean(); back = V[sk][:, 2].min(); t = np.clip((z0 - V[:, 2]) / (z0 - back), 0, 1); h = np.clip((y - .012) / .05, 0, 1) * np.clip((.205 - y) / .07, 0, 1); e = lambda q: q * q * (3 - 2 * q); V = V.copy(); V[:, 2] -= BACK * e(t) * e(np.clip(h, 0, 1)) * sk; return V
body.resting = lambda name: skull(mended(_resting(name))) if name == NAME else _resting(name)
# The owner's picture, enlarged seven times (crew/look/b_front.png, c_side.png): top of the head, chin, middle line; head height is 24 cm.
FRONT = dict(im="b_front.png", top=265, chin=730, mid=568); SIDE = dict(im="c_side.png", top=262, chin=730, nose=138); TALLHEAD = .240
def load():
    d = dict(np.load(root / "art/build" / f"{NAME}_body.npz")); s = float(d["scale"]); return d, s
AT = dict(top=1.8379, nose=.1629)      # where the owner's picture has the top of his head and the tip of his nose; everything he wears was laid out from there
def carry():
    """The neck grows by what is missing (about a centimetre), so that the new head sits where the picture shows it; eased in over the neck."""
    from body import GH; f = root / "art/build" / f"{NAME}_body.npz"; d = dict(np.load(f)); s = float(d["scale"]); Q = d["head"].astype(np.float64); sk = GH["skin_exterior"]; mv = np.array([0, AT["top"] / s - Q[sk][:, 1].max(), AT["nose"] / s - Q[GH["nose_region"]][:, 2].max()]); neck = d["J64"][body.ji["neck"]]
    e = lambda y: (lambda t: t * t * (3 - 2 * t))(np.clip((y - (neck[1] + .004)) / .085, 0, 1))[:, None]; Q = Q + e(Q[:, 1]) * mv
    # his neck is thicker from front to back than the fit has it: throat seven millimetres forward, nape six back, sides three out
    w = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); y = Q[:, 1] * s; axis = np.array([0, .012 / s]); a = Q[:, [0, 2]] - axis; r = np.linalg.norm(a, axis=1) + 1e-9; u = a / r[:, None]; throat = w(1.606, 1.586, y) * w(1.488, 1.535, y) * np.clip(u[:, 1], 0, 1) ** 1.5 * .0075; nape = w(1.705, 1.655, y) * w(1.515, 1.570, y) * np.clip(-u[:, 1], 0, 1) * .0062; side = w(1.625, 1.590, y) * w(1.505, 1.550, y) * np.abs(u[:, 0]) ** 2 * .0032; out = (throat + nape + side) / s * (sk & ~GH["ears"]); Q[:, [0, 2]] += u * out[:, None]; d["head"] = Q.astype(np.float32); J = d["J64"].copy(); J += np.where(J[:, 1:2] > neck[1] + .02, e(J[:, 1]), 0) * mv; d["J64"] = J; J = d["joints"].copy(); up = J[:, 1] > neck[1] + .02; J[up] += e(J[up, 1]) * mv; d["joints"] = J; np.savez_compressed(f, **d); print("head carried by", (mv * s * 1000).round(1), "mm; eased over the neck")
def shaped():
    """The last millimetres of skull, cheeks, jaw, ears and neck after the outlines of the three sharp faces (outline.py). Inside the face nothing moves: there the fit had its marks."""
    from body import GH, H as HM; from scipy.spatial import cKDTree; f = root / "art/build" / f"{NAME}_body.npz"; o = here / "build/outline.npz"; d = dict(np.load(f)); s = float(d["scale"]); H, top, chin = heights(d, s); d["marks"] = np.array([top, *chin, H[GH["nose_region"]][:, 2].max()]); d["head_raw"] = d["head"].copy()
    if o.exists():
        q = np.load(o); V = d["head"].astype(np.float64) * s; ext = GH["skin_exterior"]; ear = GH["ears"]; out = np.zeros_like(V); F = HM["triangles"]
        for part, sig in ((~ear, .017), (ear, .010)):
            k = q["ear"] if part is ear else ~q["ear"]; i = np.nonzero(ext & part)[0]; dd, j = cKDTree(q["P"][k]).query(V[i], k=min(60, int(k.sum()))); w = np.exp(-.5 * (dd / sig) ** 2); out[i] = np.einsum("nk,nkc->nc", w, q["D"][k][j]) / (w.sum(1) + 1.2)[:, None]
        # the features of the face hold still: the shift fades between the outer edge of brows and mouth and the cheekbone
        e = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1)); y = (V[:, 1] - chin[1]) * 1000; keep = e(.060, .088, V[:, 2]) * e(46, 34, np.abs(V[:, 0]) * 1000) * e(8, 24, y) * e(150, 130, y); out *= (1 - keep)[:, None]; out *= e(1.535, 1.565, V[:, 1])[:, None]
        import scipy.sparse as sp; ed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A = sp.coo_matrix((np.ones(2 * len(ed)), (np.r_[ed[:, 0], ed[:, 1]], np.r_[ed[:, 1], ed[:, 0]])), (len(V), len(V))).tocsr(); A.data[:] = 1; M = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        for _ in range(12): out = .5 * out + .5 * (M @ out)
        d["head"] = ((V + out) / s).astype(np.float32); m = np.linalg.norm(out, axis=1) * 1000; print("head shaped after its outlines: moved by up to", round(float(m.max()), 1), "mm, on average", round(float(m[ext].mean()), 1))
    np.savez_compressed(f, **d)
def heights(d, s):
    from body import GH
    if "marks" in d: m = d["marks"]; return d["head"] * s, float(m[0]), m[1:4]      # everything he wears was measured from these
    H = d["head"] * s; sk = GH["skin_exterior"]; chin = H[GH["chin_region"]]; low = chin[chin[:, 1].argmin()]; return H, H[sk][:, 1].max(), low
if __name__ == "__main__":
    body.build(NAME); carry(); shaped(); d, s = load(); H, top, chin = heights(d, s); V = d["V"] * s; J = {str(n): p * s for n, p in zip(d["bones"], d["joints"])}
    print("scale", round(s, 4), "top", round(top, 4), "chin", chin.round(4), "head height", round(top - chin[1], 4))
    if not (here / "look" / FRONT["im"]).exists(): print("body made: art/build/rescuer_body.npz (the picture to lay him over is not here)"); sys.exit(0)
    import raster
    f = cv2.imread(str(here / "look" / FRONT["im"])); g = cv2.imread(str(here / "look" / SIDE["im"])); k = (FRONT["chin"] - FRONT["top"]) / (top - chin[1]); ks = (SIDE["chin"] - SIDE["top"]) / (top - chin[1])
    def lay(im, P, tri, colour):
        h, w = im.shape[:2]; tid, _ = raster.fill(P[tri].astype(np.float64), w, h); on = (tid >= 0).astype(np.uint8); im[on > 0] = (im[on > 0] * .72 + np.array(colour) * .28).astype(np.uint8); e = cv2.morphologyEx(on, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0; im[e] = colour
    BT = d["tri"]; sk = d["skin"][BT].all(1); BT = BT[sk]; HT = d["head_tri"]; from body import GH; HT = HT[GH["skin_exterior"][HT].all(1)]
    pf = lambda P: np.stack([FRONT["mid"] + P[:, 0] * k, FRONT["top"] + (top - P[:, 1]) * k], 1)          # the picture shows his left on the right: +X to the right
    nose = H[GH["nose_region"]][:, 2].max(); ps = lambda P: np.stack([SIDE["nose"] + (nose - P[:, 2]) * ks, SIDE["top"] + (top - P[:, 1]) * ks], 1)
    lay(f, pf(V), BT, (255, 160, 0)); lay(f, pf(H), HT, (0, 220, 0)); lay(g, ps(V), BT, (255, 160, 0)); lay(g, ps(H), HT, (0, 220, 0))
    cv2.imwrite(str(here / "look/man.jpg"), np.hstack([f, g]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    trunk = d["w"][:, [0, 1, 2]].sum(1) > .6
    for y in np.arange(top - .86, top - .30, .05): q = V[(np.abs(V[:, 1] - y) < .008) & trunk]; print(f"{top - y:.2f} m below the top: wide {np.ptp(q[:, 0]):.3f} deep {np.ptp(q[:, 2]):.3f} front {q[:, 2].max():.3f} back {q[:, 2].min():.3f}")
    print({n: J[n].round(3).tolist() for n in J})

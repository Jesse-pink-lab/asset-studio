"""Puts a villager together: mesh, face shapes, simulated cloth and every movement they use, in assets/models/folk/NAME.glb.

usage: python art/dress.py NAME ... [--clips FOLDER] [--out FOLDER] [--cloth FOLDER]      (after art/bake.py made the mesh and art/motion/perform.py solved the movements)"""
import sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent; sys.path[:0] = [str(root), str(root / "motion")]
from glb import Glb, embed
from rig import NAMES, PAR, quat, wanted
from wardrobe import WEAR, tucked_up
def behind(P, axis, A, B, C, reach=.10):
    """Is there cloth (triangles A B C) in front of these points, looking level and straight away from the neck?"""
    D = (P - axis) * [1, 0, 1]; D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9; hit = np.zeros(len(P), bool); e1, e2 = B - A, C - A
    for k in range(0, len(P), 400):
        p, d = P[k:k + 400, None], D[k:k + 400, None]; h = np.cross(d, e2[None]); det = (e1 * h).sum(2); f = 1 / np.where(np.abs(det) < 1e-12, 1e-12, det); q = p - A[None]; u = f * (q * h).sum(2); g = np.cross(q, e1[None]); v = f * (d * g).sum(2); t = f * (e2 * g).sum(2); hit[k:k + 400] = ((u >= 0) & (v >= 0) & (u + v <= 1) & (t > -.002) & (t < reach)).any(1)
    return hit
def inside(d, V, N, g, axis, near=True):
    """How far inside the edge of garment g each of these points lies, in metres; 0 where it does not cover them."""
    from scipy.spatial import cKDTree
    keys = [str(k) for k in d["wear_keys"]]; out = np.zeros(len(V))
    if g not in keys: return out
    part = d["wear_pid"] == keys.index(g); W, F = d["wear_V"].astype(float), d["wear_F"]; same = np.unique(np.round(W * 5000).astype(int), axis=0, return_inverse=True)[1].ravel(); at = np.zeros(same.max() + 1, int); at[same] = np.arange(len(W)); f = F[part[F].all(1)]; s = same[f]
    e, n = np.unique(np.sort(np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]]), 1), axis=0, return_counts=True); rim = W[at[np.unique(e[n == 1])]]; top = W[part]; far, j = cKDTree(top).query(V); under = near & (far < .034) & (((top[j] - V) * N).sum(1) > -.004)
    ask = np.nonzero(~under & (far < .10) & (V[:, 1] > top[:, 1].min()))[0]; under[ask] = behind(V[ask], axis, *(W[f[:, k]] for k in range(3))); return cKDTree(rim).query(V)[0] * under
def inward(V, N, axis):
    """The way into the body from every point of a garment, the same way as its neighbours' within three centimetres. What is sewn double has an inner face as well, which already looks
    that way; and in a deep fold, where the cloth stands across, its own normal cannot tell: there two neighbours once gave way in opposite directions and tore a hole."""
    from scipy.spatial import cKDTree
    o = V - axis; o[:, 1] = np.clip(o[:, 1], -.25, .25) * .35; o /= np.linalg.norm(o, axis=1, keepdims=True) + 1e-9; c = (N * o).sum(1); way = np.where((c > 0)[:, None], -N, N) * (np.abs(c) ** 1.5 + 1e-4)[:, None]
    far, j = cKDTree(V).query(V, k=40, distance_upper_bound=.03); j = np.where(np.isfinite(far), j, len(V)); w = np.where(np.isfinite(far), np.exp(-(np.minimum(far, .03) / .014) ** 2), 0); way = (np.concatenate([way, np.zeros((1, 3))])[j] * w[:, :, None]).sum(1); return way / (np.linalg.norm(way, axis=1, keepdims=True) + 1e-9)
def sticks_out(d, m, J, clips, cloth, low, tops, axis, most=.034, reach=.035, room=.003):
    """How far points `low` of mesh m come through the garments above them in the worst picture of all movements, in metres, spread softly over their neighbours. The cloth
    step already lifts the upper layer as far as it looks natural; what is still missing in a deep bend the lower layer gives way."""
    from scipy.spatial import cKDTree
    keys = [str(k) for k in d["wear_keys"]]; Vw, Nw, Jw, Ww = d["wear_V"].astype(float), d["wear_N"].astype(float), d["wear_J"], d["wear_W"]; out = np.zeros(len(m["V"])); up = np.isin(d["wear_pid"], [keys.index(g) for g in tops if g in keys])
    if cloth is None or not up.any() or not low.any(): return out
    if "J" in cloth.files: Jw, Ww = cloth["J"], cloth["W"]
    Vw = Vw + (cloth["lift"] if "lift" in cloth.files else 0); up &= (inward(Vw, Nw, axis) * Nw).sum(1) < 0; up = np.nonzero(up)[0]; low = np.nonzero(low)[0]; worn = m["name"] == "wear"; base = (Vw if worn else m["V"].astype(float))[low]; bj, bw = (Jw[low], Ww[low] / 255) if worn else (m["J"][low], m["W"][low] / 255); need = np.zeros(len(low))
    for job, c in clips:
        if f"shapes_{job}" not in cloth.files: continue
        S, Q = cloth[f"shapes_{job}"].astype(float), cloth[f"w_{job}"].astype(float); R, P = c["R"].astype(float), c["P"].astype(float)
        for t in range(0, len(R), max(4, len(R) // 60)):
            M = np.concatenate([R[t], (P[t] - np.einsum("bij,bj->bi", R[t], J))[..., None]], 2); pose = lambda v, j, w: (lambda A: np.einsum("vij,vj->vi", A[:, :, :3], v) + A[:, :, 3])(np.einsum("vk,vkij->vij", w, M[j]))
            x = pose(base + (np.tensordot(Q[t], S[:, low], 1) if worn else 0), bj, bw); g = np.einsum("vk,vkij->vij", Ww[up] / 255, R[t][Jw[up]]); y = pose(Vw[up] + np.tensordot(Q[t], S[:, up], 1), Jw[up], Ww[up] / 255); n = np.einsum("vij,vj->vi", g, Nw[up] + np.tensordot(Q[t], cloth[f"normals_{job}"][:, up].astype(float), 1)); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
            far, j = cKDTree(y).query(x, k=3); w = 1 / (far + .002) ** 2; w /= w.sum(1, keepdims=True); need = np.maximum(need, np.where(far[:, 0] < reach, (((x[:, None] - y[j]) * n[j]).sum(2) * w).sum(1) + room, 0))
    need = np.clip(need, 0, most); near, j = cKDTree(m["V"][low]).query(m["V"][low], k=9)
    for _ in range(3): need = np.maximum(need, (need[j] * np.exp(-(near / .016) ** 2)).max(1) * .94)      # no dents, a soft hollow
    out[low] = need; return out
def below(d, m, J, clips, cloth, low, g, axis, most=.042, room=.005):
    """The same measured exactly, for a garment full of deep folds: from every point `low` a line runs the way it would give in, through both faces of garment g, and the point has to
    lie `room` metres behind the innermost of them in every picture of every movement."""
    out = np.zeros(len(m["V"])); keys = [str(k) for k in d["wear_keys"]]; low = np.nonzero(low)[0]
    if cloth is None or not len(low) or g not in keys: return out
    Jw, Ww = (cloth["J"], cloth["W"]) if "J" in cloth.files else (d["wear_J"], d["wear_W"]); V, N = d["wear_V"].astype(float), d["wear_N"].astype(float); way = inward(V, N, axis)[low]; V = V + (cloth["lift"] if "lift" in cloth.files else 0); on = d["wear_pid"] == keys.index(g); f = d["wear_F"][on[d["wear_F"]].all(1)]; top = np.unique(f); at = np.zeros(len(V), int); at[top] = np.arange(len(top)); f = at[f]; need = np.full(len(low), -1.0)
    for job, c in clips:
        if f"shapes_{job}" not in cloth.files: continue
        S, Q, R, P = cloth[f"shapes_{job}"].astype(float), cloth[f"w_{job}"].astype(float), c["R"].astype(float), c["P"].astype(float)
        for t in range(0, len(R), max(6, len(R) // 36)):
            M = np.concatenate([R[t], (P[t] - np.einsum("bij,bj->bi", R[t], J))[..., None]], 2); of = lambda i: np.einsum("vk,vkij->vij", Ww[i] / 255, M[Jw[i]]); A = of(low); B = of(top); x = np.einsum("vij,vj->vi", A[:, :, :3], V[low] + np.tensordot(Q[t], S[:, low], 1)) + A[:, :, 3]; e = np.einsum("vij,vj->vi", A[:, :, :3], way); y = np.einsum("vij,vj->vi", B[:, :, :3], V[top] + np.tensordot(Q[t], S[:, top], 1)) + B[:, :, 3]; a, u, v = y[f[:, 0]], y[f[:, 1]] - y[f[:, 0]], y[f[:, 2]] - y[f[:, 0]]; n = np.cross(u, v)
            for k in range(0, len(low), 300):
                p, q = x[k:k + 300, None], e[k:k + 300, None]; det = -(q * n).sum(2); w = 1 / np.where(np.abs(det) < 1e-13, 1e-13, det); ap = p - a; side = np.cross(ap, q); l1, l2, far = (v * side).sum(2) * w, -(u * side).sum(2) * w, (ap * n).sum(2) * w; hit = (l1 >= -.01) & (l2 >= -.01) & (l1 + l2 <= 1.01) & (far > -.05) & (far < most); need[k:k + 300] = np.maximum(need[k:k + 300], np.where(hit, far, -1).max(1))
    need = np.clip(np.where(need > -.9, need + room, 0), 0, most); from scipy.spatial import cKDTree
    near, j = cKDTree(m["V"][low]).query(m["V"][low], k=7); need = np.maximum(need, (need[j] * np.exp(-(near / .010) ** 2)).max(1) * .9); out[low] = need; return out
class Pinned:
    """The simulated folds of one person, with those parts held that are tied or pinned in real life. A wimple lies tight round chin and neck, and the veil is pinned to it along the
    face; in the simulation both were loose, so the wimple slid off the chin and the edge round the face crumpled like torn paper. There the linen now goes with head and neck alone,
    and the folds come in softly further down. Reads like the file it came from."""
    def __init__(self, d, J, cloth):
        from scipy.spatial import cKDTree
        self.c = cloth; self.files = cloth.files; keys = [str(k) for k in d["wear_keys"]]; V = d["wear_V"].astype(float); n = J[NAMES.index("neck")]; h = J[NAMES.index("head")]; ease = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1)); hold = np.ones(len(V))
        w = d["wear_pid"] == keys.index("wimple"); hold[w] = .55 * ease((n[1] + .005 - V[w, 1]) / .13)
        v = d["wear_pid"] == keys.index("veil"); F = d["wear_F"]; f = F[v[F].all(1)]; same = np.unique(np.round(V * 5000).astype(int), axis=0, return_inverse=True)[1].ravel(); at = np.zeros(same.max() + 1, int); at[same] = np.arange(len(V)); q = same[f]
        e, k = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 0]]]), 1), axis=0, return_counts=True); rim = V[at[np.unique(e[k == 1])]]; face = rim[(rim[:, 2] > h[2] - .01) & (rim[:, 1] > n[1] + .035)]      # the edge round the face, from ear over the forehead to ear
        far = cKDTree(face).query(V[v])[0]; loose = ease((far - .020) / .085); top = ease((V[v, 1] - h[1] - .035) / .05); hold[v] = np.minimum(loose, 1 - .75 * top); self.hold = hold
    def __getitem__(self, k):
        x = self.c[k]
        if k.startswith("shapes_") or k.startswith("normals_"): return (x * self.hold[None, :, None]).astype(x.dtype)
        return (x * self.hold[:, None]).astype(x.dtype) if k == "lift" else x
def veiled(d, m, J, clips=(), cloth=None):
    """Hood, wimple and veil lie so close that what is under them came through whenever somebody bent. The dress sits deeper there, and the wimple under the veil; the neckline and
    the neck under a wimple, which no eye can ever reach, are left out. Returns how much deeper each point sits, and the faces that stay."""
    V, N, F = m["V"].astype(float), m["N"].astype(float), m["F"]; keys = [str(k) for k in d["wear_keys"]]; neck = J[NAMES.index("neck")]; skin = m["name"] == "skin"
    # Under an apron, where no eye reaches, the skirt draws back from it as far as it ever came through.
    apron = inside(d, V, N, "apron", neck) * (d["wear_pid"] == keys.index("main")) if not skin and "apron" in keys else np.zeros(len(V)); skirt = np.clip(apron / .02, 0, 1) * sticks_out(d, m, J, clips, cloth, apron > .004, ("apron",), J[0], .026, .05, .006) if apron.any() else 0
    if not any(g in keys for g in ("wimple", "veil", "cowl")): return np.zeros(len(V)) + skirt, F
    wimple, veil, cowl = (inside(d, V, N, g, neck, not skin) for g in ("wimple", "veil", "cowl"))
    if skin:      # under a wimple the neck is left out; under a veil its sides are seen, so only the nape gives way
        nape = np.clip((neck[2] - .015 - V[:, 2]) / .03, 0, 1) * (V[:, 1] < neck[1] + .09); give = np.maximum(sticks_out(d, m, J, clips, cloth, (wimple > .004) & (V[:, 1] < neck[1] + .07), ("wimple",), neck, .02), nape * sticks_out(d, m, J, clips, cloth, (veil > .004) & (nape > 0), ("veil",), neck, .025)); return give, F[~(wimple > .028)[F].all(1)]
    # A veil hangs open in front, where neckline and collar are seen: there nothing is moved on its account.
    lies = veil * np.clip((neck[2] + .005 - V[:, 2]) / .03, 0, 1) * (veil > .03)
    part = np.array([keys[i] for i in d["wear_pid"]]); low = np.isin(part, ("main", "collar")); deep = np.maximum(np.maximum(wimple, lies), cowl); k = np.clip((deep - .010) / .025, 0, 1); rear = np.clip((neck[2] - .012 - V[:, 2]) / .03, 0, 1); back = (part == "wimple") & (veil > .006) & (rear > 0)      # its sides are seen between veil and neck and stay where they are
    # Against each garment on its own: beside the neck the dress may lie well inside the veil and still stand out of the wimple. The turned-in edge of the neckline goes along.
    from scipy.spatial import cKDTree
    give, turned = np.zeros(len(V)), (inward(V, N, neck) * N).sum(1) > 0; gone = low & ((wimple > .080) | (wimple > .040) & (V[:, 1] > neck[1] - .037))
    if gone.any(): gone |= low & turned & (cKDTree(V[gone]).query(V)[0] < .016)
    for g, w in (("wimple", wimple), ("veil", lies), ("cowl", cowl)):
        on = low & (w > .002)
        if not on.any(): continue
        on |= low & turned & (cKDTree(V[on]).query(V)[0] < .016); give = np.maximum(give, np.where(w > 0, np.clip(w / .008, 0, 1), 1) * np.maximum(sticks_out(d, m, J, clips, cloth, on, (g,), neck, .042, .040, .015 if g == "wimple" else .008), below(d, m, J, clips, cloth, on, g, neck) if g == "wimple" else 0) * on)
    return np.maximum(.014 * k * k * (3 - 2 * k) * low, np.maximum(give + rear * sticks_out(d, m, J, clips, cloth, back, ("veil",), neck, .024), skirt)), F[~gone[F].all(1)]
def lining(d, m, J):
    """The inside of a veil beside and behind the neck, as a layer of its own 2 mm further in. Seen from the front it looks down into its own shadow and got nothing but brown light
    from the ground; real linen glows there from the white cloth round it. Its normals look up, so that it takes light from the sky. Who bends deeply goes without: there it would come out at the back. Returns the points that were doubled."""
    keys = [str(k) for k in d["wear_keys"]]
    if "veil" not in keys: return np.zeros(0, int)
    neck, head = J[NAMES.index("neck")], J[NAMES.index("head")]; V = m["V"]; on = (d["wear_pid"] == keys.index("veil")) & (V[:, 2] < neck[2] + .07) & (V[:, 1] < head[1] + .05) & (V[:, 1] > neck[1] - .035); f = m["F"][on[m["F"]].all(1)]; u = np.unique(f); at = np.zeros(len(V), int); at[u] = len(V) + np.arange(len(u)); N = -m["N"][u] * .5 + [0, .85, 0]; N /= np.linalg.norm(N, axis=1, keepdims=True); c = m["c"][u].copy(); top = 255 if c.dtype == np.uint8 else 1.0; c[:, :3] = np.clip(np.maximum(c[:, :3], .55 * top), 0, top).astype(c.dtype)
    for k, x in dict(V=(V[u] - m["N"][u] * .002).astype(V.dtype), N=N.astype(m["N"].dtype), uv=m["uv"][u], c=c, J=m["J"][u], W=m["W"][u]).items(): m[k] = np.concatenate([m[k], x])
    m["F"] = np.concatenate([m["F"], at[f][:, ::-1].astype(m["F"].dtype)]); return u
ALIVE = {"farmer2"}      # whose eyes turn and whose face lives (face.py): one villager first
def write(name, src=root / "build/clips", dest=root.parent / "assets/models/folk", folds=root / "build/cloth", alive=None):
    if alive is None: alive = name in ALIVE
    src, dest = Path(src), Path(dest); dest.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(root / "build" / f"{name}_mesh.npz")); d["wear_V"], d["wear_N"] = tucked_up(name, d); J = d["joints"]; bones = NAMES + ["propA", "propB"]; parents = list(PAR) + [-1, -1]; joints = np.concatenate([J, np.zeros((2, 3))]); ms = []; clips = []; cloth = {}
    for f in sorted(src.glob(f"{name}@*.npz")):
        if wanted(name, f.stem.split("@")[1]) or len(list(src.glob(f"{name}@*.npz"))) == 1: clips.append((f.stem.split("@")[1], np.load(f)))
    cf = Path(folds) / f"{name}.npz"; cloth = np.load(cf) if cf.exists() else None
    if cloth is not None and {"wimple", "veil"} <= {str(k) for k in d["wear_keys"]}: cloth = Pinned(d, J, cloth)
    for i, nm in enumerate(("skin", "wear")):
        m = {k: d[f"{nm}_{k}"] for k in ("V", "N", "uv", "F", "c", "J", "W")}; m.update(name=nm, material=i)
        deeper, m["F"] = veiled(d, m, J, clips, cloth)
        if nm == "skin" and "collar" in [str(k) for k in d["wear_keys"]]:      # neck and chest give way under shirt collar and neckline: a piece of skin lay on top of the linen
            neck = J[NAMES.index("neck")]; low = (m["V"][:, 1] < neck[1] + .012) & (m["V"][:, 1] > neck[1] - .16) & (np.abs(m["V"][:, 0]) < .16); deeper = np.maximum(deeper, sticks_out(d, m, J, clips, cloth, low, ("collar", "main"), neck, .022, .030, .004))
        if nm == "wear" and cloth is not None and "J" in cloth.files: m["J"], m["W"] = cloth["J"], cloth["W"]
        if nm == "wear" and "apron" in [str(k) for k in d["wear_keys"]] and any(j in ("sweep",) for j, _ in clips):
            # The shadow of an apron is painted on the skirt below it. Whoever has the apron tucked up shows that place: it was a third too dark there, almost black.
            from scipy.spatial import cKDTree
            keys_ = [str(k) for k in d["wear_keys"]]; on = d["wear_pid"] == keys_.index("main"); near = cKDTree(d["wear_V"][d["wear_pid"] == keys_.index("apron")]).query(d["wear_V"])[0]; under = on & (near < .035) & (d["wear_V"][:, 1] < 1.0); c = m["c"].astype(np.float32); goal = np.median(c[on & ~under & (d["wear_V"][:, 1] < 1.0), :3], 0); k = (np.clip((.05 - near) / .02, 0, 1) * on * (d["wear_V"][:, 1] < 1.0))[:, None]; c[:, :3] = c[:, :3] * (1 - k) + np.maximum(c[:, :3], goal * np.clip(c[:, :3] / np.median(c[under, :3], 0), .8, 1.1)) * k; m["c"] = np.clip(c, 0, 255 if m["c"].max() > 1.5 else 1).astype(m["c"].dtype)
        if nm == "wear" and cloth is not None and "lift" in cloth.files: m["V"] = m["V"] + cloth["lift"]
        if nm == "wear":
            # Hose that touched between the legs when it was made is cut apart: no face may belong to both legs below the crotch.
            legs = [sum((m["W"].astype(float) * np.isin(m["J"], [NAMES.index(b + k) for b in ("thigh", "shin", "foot", "toe")])).sum(1) for _ in (0,)) / 255 for k in "LR"]; hose = np.isin(d["wear_pid"], [i for i, k in enumerate(d["wear_keys"]) if str(k).startswith(("hose", "shoe"))]); f = m["F"]; join = hose[f].all(1) & (legs[0][f] > .6).any(1) & (legs[1][f] > .6).any(1) & (m["V"][f][:, :, 1].max(1) < J[NAMES.index("thighL")][1] - .09); m["F"] = f[~join]
            # Under tunic or gown the legs sit deeper, so that they never show through the cloth.
            hem = WEAR[name]["main"]["hem"]; y = m["V"][:, 1]; k = np.clip((y - hem - .015) / .085, 0, 1); hidden = np.isin(d["wear_pid"], [i for i, k_ in enumerate(d["wear_keys"]) if str(k_).startswith("hose")]); most = np.clip(.014 + (y - hem) * .30, .014, .036); edge = hem - .13 if hem > .3 else hem + .008; most = np.where(y > hem + .008, most, .010 * np.clip((y - edge) / .06, 0, 1))      # round the hem of a tunic, which a lifted knee pushes up, only a little: there the leg is seen
            # And where a step still pushes one through, it gives way by as much as it lacks in the worst picture.
            m["V"] = m["V"] - m["N"] * np.maximum(.032 * k * k * (3 - 2 * k) * hidden, np.minimum(sticks_out(d, m, J, clips, cloth, hidden & (y > edge), ("main",), J[0] * [1, .6, 1], .045, .07), most))[:, None]
            if hem < .16: boots = np.isin(d["wear_pid"], [i for i, k_ in enumerate(d["wear_keys"]) if str(k_).startswith("shoe")]) & (y > hem + .010); m["V"] = m["V"] - m["N"] * np.minimum(sticks_out(d, m, J, clips, cloth, boots, ("main",), J[0] * [1, .6, 1], .045, .07), .018)[:, None]
        m["V"] = m["V"] + inward(m["V"], m["N"], J[NAMES.index("neck")]) * deeper[:, None]
        outer = m["F"]; twice = lining(d, m, J) if nm == "wear" else np.zeros(0, int)
        if nm == "skin" and alive:      # turning eyes, teeth and sixteen movements of the face (face.py)
            import face
            heads, spots, eye_mats, skin_pics, eye_pic = face.parts(name, d, m, bones + ["eyeL", "eyeR"]); bones, parents, joints = bones + list(spots), parents + [bones.index("head")] * 2, np.concatenate([joints, np.stack(list(spots.values()))]); ms += heads; continue
        if nm == "skin": m["morphs"] = {k: d[f"morph_{k}"] for k in ("blink", "smile", "talk", "brow") if f"morph_{k}" in d}
        if nm == "skin" and "wimple" in [str(k) for k in d["wear_keys"]]:
            # Linen that lies tight round the chin holds the jaw: what is under it stays, and the skin just above its edge moves only as far as it can. Speaking, the chin once came through.
            from scipy.spatial import cKDTree
            w = d["wear_pid"] == [str(k) for k in d["wear_keys"]].index("wimple"); hidden = inside(d, m["V"].astype(float), m["N"].astype(float), "wimple", J[NAMES.index("neck")], False) > 0; edge = d["wear_V"][w]; face = np.nonzero(~hidden & (m["V"][:, 2] > J[NAMES.index("head")][2]))[0]; free = np.where(hidden, 0.0, 1.0); far = cKDTree(edge).query(m["V"][face])[0]; k = np.clip((far - .003) / .020, 0, 1); free[face] = k * k * (3 - 2 * k)
            for q in ("talk", "smile"): m["morphs"][q] = (m["morphs"][q] * free[:, None]).astype(np.float32)
        if nm == "wear":
            # Every movement has its own set of folds on the same points: wear_walk, wear_rest ... The game shows the one that belongs to what is playing.
            for job, _ in clips:
                if cloth is not None and f"shapes_{job}" in cloth.files: ms.append({**m, "name": f"wear_{job}", "share": "wear", "fewer": outer if len(twice) and job in ("hoe", "wash", "sweep") else None, "morphs": {f"fold{q}": np.concatenate([x, x[twice]]) for q, x in enumerate(cloth[f"shapes_{job}"])}, "morph_normals": {f"fold{q}": np.concatenate([x, x[twice] * -.4]) for q, x in enumerate(cloth[f"normals_{job}"])}})
            if sum(q["name"].startswith("wear") for q in ms) == len(clips) and clips: continue
            m["share"] = "wear"      # plain, for movements without simulated cloth
        ms.append(m)
    an = []
    for nm, c in clips:
        t = np.arange(len(c["R"])) / float(c["fps"]); R, P = c["R"], c["P"]; tr = []
        for i, p in enumerate(parents[: len(NAMES)]):
            L = R[:, i] if p < 0 else np.einsum("tba,tbc->tac", R[:, p], R[:, i]); q = quat(L)
            for k in range(1, len(q)): q[k] *= 1 if q[k] @ q[k - 1] >= 0 else -1
            if np.abs(q - q[0]).max() > 1e-4 or np.abs(np.abs(q[0]) - [0, 0, 0, 1]).max() > 1e-4: tr.append((i, "rotation", t, q))
        tr.append((0, "translation", t, P[:, 0]))
        for k, pn in enumerate(("propA", "propB")):
            if f"{pn}_R" in c.files:
                q = quat(c[f"{pn}_R"])
                for z in range(1, len(q)): q[z] *= 1 if q[z] @ q[z - 1] >= 0 else -1
                tr += [(len(NAMES) + k, "rotation", t, q), (len(NAMES) + k, "translation", t, c[f"{pn}_t"])]
                if f"{pn}_s" in c.files: tr.append((len(NAMES) + k, "scale", t, c[f"{pn}_s"].astype(np.float32)))
        if cloth is not None and f"w_{nm}" in cloth.files: tr.append((f"wear_{nm}", "weights", t, cloth[f"w_{nm}"].reshape(-1).astype(np.float32)))
        an.append(dict(name=nm, tracks=tr))
    g = Glb(); mats = [dict(name="skin", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.55)), dict(name="wear", doubleSided=True, pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=0.9))] + (eye_mats if alive else []); path = dest / f"{name}.glb"; g.save(path, bones, parents, joints, ms, mats, float(d["scale"]), an)
    t = lambda k: str(root / "tex" / f"{name}_{k}.jpg"); embed(path, {0: {**dict(base=t("skin"), normal=t("skin_n"), rough=t("skin_r"), strength=0.7), **(skin_pics if alive else {})}, **({2: dict(base=eye_pic)} if alive else {}), 1: dict(base=t("wear"), normal=t("wear_n"), rough=t("wear_r"), strength=0.45)}); print(f"{name}: {len(an)} movements" + (f", clothes simulated for {sum(k.startswith('shapes_') for k in cloth.files)}" if cloth is not None else ""), flush=True)
if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("names", nargs="+"); a.add_argument("--clips", default=root / "build/clips"); a.add_argument("--out", default=root.parent / "assets/models/folk"); a.add_argument("--cloth", default=root / "build/cloth"); a.add_argument("--alive", action=argparse.BooleanOptionalAction, help="turning eyes, teeth, sixteen movements of the face; by itself for everybody in ALIVE"); q = a.parse_args()
    for n in q.names: write(n, q.clips, q.out, q.cloth, q.alive)

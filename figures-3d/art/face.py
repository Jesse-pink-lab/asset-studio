"""A face that lives: eyes that turn, lids that go with them, teeth, and sixteen movements from scanned people (codes.py), for one villager's file.

dress.py calls parts() for everybody named in WHOLE. The skin is cut in two: what a face moves, with all its shapes, and the rest (hair, neck, hands), which stays plain.
  face    skin that moves, teeth and tongue            shapes of place and of light and shade
  eyes    the two eyeballs, each on a bone of its own (eyeL, eyeR)
  film    the clear film over each of them: only shine; it rides on the eye's bone
  shade   the soft shadow under both lids; it goes with the lid, not with the eye
"""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from scipy.spatial import cKDTree
root = Path(__file__).resolve().parent; sys.path[:0] = [str(root), str(root / "motion")]
from body import H as HM, GH, resting
from cast import CAST
import codes
WHOLE = {"farmer2"}
EYES = (("eyeL", "left_eye"), ("eyeR", "right_eye")); FAR = 82.0      # degrees from the pupil to the edge of the eye's picture
BULGE = .0013      # how far the cornea stands out of the ball (a real one: 1.0 mm on a ball a quarter smaller)
T = HM["template_vertex_positions"].astype(np.float64); F = HM["triangles"]
def normals(V, f):
    n = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, f[:, k], n)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)
def head(name):
    """The head where the body carries it, its shapes turned the same way, and the balls of the eyes."""
    b = np.load(root / "build" / f"{name}_body.npz"); Q = b["head"].astype(np.float64); size = b["R"]; N = resting(name).astype(np.float64); C = {k: v @ size.T for k, v in codes.codes(N).items()}; return Q, C, {k: codes.ball(Q, e) for k, e in EYES}
def flat(P, c):
    """Where a point of the eyeball lies in the eye's picture: rings round the pupil stay rings."""
    q = P - c; q = q / np.linalg.norm(q, axis=1, keepdims=True); a = np.degrees(np.arccos(np.clip(q[:, 2], -1, 1))); r = np.minimum(a / FAR, 1) * .5; w = np.hypot(q[:, 0], q[:, 1]) + 1e-12; return np.stack([.5 + q[:, 0] / w * r, .5 - q[:, 1] / w * r], 1)
PUPIL = .385      # its radius as a share of the iris's
def eye_picture(name, iris, size=512):
    """Iris and white without any light on them: light belongs to the game. The iris keeps the colour it was painted in: once it was made half as bright again and lost its colour, and a
    man with brown eyes had pale amber ones. iris: degrees from the pupil's middle to the edge of the iris."""
    from outfit import IRIS
    im = np.asarray(Image.open(root / "refs/iris.png").convert("RGB")).astype(np.float32) / 255; h = im.shape[0] // 2; qx, qy = IRIS[CAST[name]["eyes"]]; im = im[qy * h:(qy + 1) * h, qx * h:(qx + 1) * h]; y, x = np.mgrid[0:size, 0:size] / (size - 1.0) - .5; r = np.hypot(x, y) * 2 * FAR; edge = .262      # radius of the painted iris in its own picture
    # He sits in the shade: the pupil is opened from three tenths of the iris to nearly four. The painted one looked into bright sun and made him stare.
    u = r / iris; s = np.where(r < iris * 1.35, np.where(u < PUPIL, u * .30 / PUPIL, np.where(u < 1, .30 + (u - PUPIL) * .70 / (1 - PUPIL), u)) * edge, 0); over = r - iris * 1.35; band = .125; z = np.abs((over / iris * edge) % (2 * band) - band); s = np.where(r < iris * 1.35, s, edge * 1.35 + (band - z)); a = np.arctan2(y, x) + np.where(r < iris * 1.35, 0, .35 * np.sin(over / 14)); e = cv2.remap(im, ((.5 + s * np.cos(a)) * h - .5).astype(np.float32), ((.5 + s * np.sin(a)) * h - .5).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    white = np.clip((r - iris * 1.0) / (iris * .10), 0, 1)[..., None]; out = np.clip((r - 42) / 36, 0, 1)[..., None]; hole = np.clip((r / iris - PUPIL) / .05, 0, 1)[..., None]; soft = e @ np.array([.3, .59, .11]); e = np.where(white > .5, e, e * (.62 + .30 * hole)); e = e * (1 - white) + e * np.array([.86, .845, .825]) * white; e = e * (1 - out * np.array([.06, .20, .22])); p = root / "tex" / f"{name}_eye.jpg"; Image.fromarray((np.clip(e, 0, 1) * 255 + .5).astype(np.uint8)).save(p, quality=95, subsampling=0); return p
def one_hair(name, im):
    """The top of a head that no photograph showed gets the colour of the hair that was seen; every strand stays where it is."""
    import raster
    P = np.load(root / "build" / f"{name}_parts.npz", allow_pickle=True)
    if "hair/uv" not in P.files: return im
    h, w = im.shape[:2]; uv = P["hair/uv"].astype(np.float64); px = np.stack([uv[..., 0] * .5 * w, (1 - uv[..., 1]) * h], -1); tid, bar = raster.fill(px, w, h); on = tid >= 0; L = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    # Only the crown and the back of the head: the forehead and the thin hair of the temples, which belong to the same part, were photographed and stay.
    lay = lambda x: (lambda q: (q.__setitem__(on, np.einsum("nk,nk->n", bar[on], x[P["hair/F"][tid[on]]])), q)[1])(np.zeros((h, w), np.float32)); y, z = lay(P["hair/V"][:, 1].astype(np.float64)), lay(P["hair/V"][:, 2].astype(np.float64)); ym, zm = P["hair/V"][:, 1].max(), P["hair/V"][:, 2].max(); e = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
    back = np.maximum(e((y - ym + .052) / .018) * e((zm - .010 - z) / .014), e((zm - .105 - z) / .025)) * on
    k = on.astype(np.float32); sg = 6 * w / 2048; soft = np.stack([cv2.GaussianBlur(L[..., c] * k, (0, 0), sg) for c in range(3)], -1) / np.maximum(cv2.GaussianBlur(k, (0, 0), sg), 1e-3)[..., None]; dark = back > .9; mid = np.median(soft[dark & (soft[..., 0] < np.percentile(soft[..., 0][dark], 60))], 0)
    much = np.clip((soft[..., 0] - mid[0] - 2.5) / 5, 0, 1) * back; g = np.random.default_rng(2); strands = cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=.8, sigmaY=5) * 7; new = mid + (L - soft) * [.8, .6, .6] + (soft - mid) * .10 + strands[..., None] * [1, .1, .2]; L = np.where(on[..., None], L * (1 - much[..., None]) + new * much[..., None], L).astype(np.float32); out = np.clip(cv2.cvtColor(L, cv2.COLOR_LAB2RGB), 0, 1)
    # Past the seam the same colours go on, so that no pale edge is filtered in.
    grow = out * k[..., None]; have = k.copy()
    for _ in range(9): b = cv2.blur(have, (3, 3)); n = (have == 0) & (b > 0); grow[n] = cv2.blur(grow, (3, 3))[n] / b[n][:, None]; have[n] = 1
    edge = (have > 0) & ~on & (cv2.dilate((back > .5).astype(np.uint8), np.ones((21, 21), np.uint8)) > 0); out[edge] = grow[edge]; return (out * 255 + .5).astype(np.uint8)
def matt(name, im):
    """Hair does not shine like a scalp: the smooth shell under the strands would throw the sun back in one pale patch."""
    import raster
    P = np.load(root / "build" / f"{name}_parts.npz", allow_pickle=True); h, w = im.shape[:2]; im = im.copy()
    if "hair/uv" not in P.files: return im
    uv = P["hair/uv"].astype(np.float64); z = P["hair/V"][:, 2]; f = P["hair/F"]; keep = z[f].max(1) < z.max() - .020; tid, _ = raster.fill(np.stack([uv[..., 0] * .5 * w, (1 - uv[..., 1]) * h], -1)[keep], w, h); on = cv2.dilate((tid >= 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32); on = cv2.GaussianBlur(on, (0, 0), 1.5)[..., None]; im = (im * (1 - on) + 244 * on + .5).astype(np.uint8); im[h * 3 // 4:, w // 2:w * 3 // 4] = np.maximum(im[h * 3 // 4:, w // 2:w * 3 // 4], 200); return im
def hollow(Q, sk):
    """How much light gets into the nostrils: 1 outside, little inside."""
    import trimesh
    i = np.nonzero(GH["nose_region"] & GH["skin"])[0]; n = normals(Q, F[sk]); t = trimesh.Trimesh(Q, F[sk], process=False); r = trimesh.ray.ray_pyembree.RayMeshIntersector(t); g = np.random.default_rng(1); a = np.where(np.abs(n[i][:, :1]) > .9, [[0, 1.0, 0]], [[1.0, 0, 0]]); T1 = np.cross(n[i], a); T1 /= np.linalg.norm(T1, axis=1, keepdims=True); B1 = np.cross(n[i], T1); hit = np.zeros(len(i))
    for k in range(48): u, p = (k + .5) / 48, 2.399963 * k + g.uniform(0, 6.28, len(i)); s = np.sqrt(u); d = T1 * (np.cos(p) * s)[:, None] + B1 * (np.sin(p) * s)[:, None] + n[i] * np.sqrt(1 - u); j = r.intersects_first(Q[i] + n[i] * .0006 + d * .0004, d); h = j >= 0; c = Q[F[sk][j]].mean(1); hit += h * (np.linalg.norm(c - Q[i], axis=1) < .02)
    out = np.ones(len(Q)); out[i] = np.clip((1 - hit / 48 - .12) / .42, .06, 1); return out
def patch(name):
    """The skin's picture with hair of one colour, and a plain white corner for teeth and tongue, whose colour comes from their points."""
    out = {}
    for k, v, q in (("skin", 255, 94), ("skin_r", 158, 90)):
        im = np.asarray(Image.open(root / "tex" / f"{name}_{k}.jpg").convert("RGB")).copy()
        if k == "skin":
            im = one_hair(name, im).copy(); px_ = im.shape[0] / 1024; y, x = np.mgrid[0:im.shape[0], 0:im.shape[0]] / px_      # no camera looked into the nostrils: they were filled with the colour of the cheek
            for cx in (491.5, 532.5): r = np.hypot((x - cx) / 11.5, (y - 484) / 9.5); w_ = np.clip((1.12 - r) / .34, 0, 1)[..., None]; w_ = w_ * w_ * (3 - 2 * w_); part = im[:, :im.shape[0]]; part[:] = (part * (1 - w_) + np.array([40, 17, 14]) * w_ + .5).astype(np.uint8)
        else: im = matt(name, im)
        h, w = im.shape[:2]; im[h * 3 // 4:, w * 7 // 8:] = v; p = root / "tex" / f"{name}_{k}_face.jpg"; Image.fromarray(im).save(p, quality=q, subsampling=0); out[k] = p
    return out
def parts(name, d, m, bones):
    """m: the skin as dress.py would write it. -> (meshes in its place, eye joints {bone: place}, pictures)."""
    Q, C, balls = head(name); at = {b: i for i, b in enumerate(bones)}; V0 = d["skin_V"]; dist, src = cKDTree(Q).query(V0); src = np.where(dist < 2e-6, src, -1); ball = np.zeros(len(Q), bool); ball[np.concatenate([np.nonzero(GH[e])[0] for _, e in EYES])] = True; isball = (src >= 0) & ball[np.maximum(src, 0)]
    sk = GH["skin"][F].all(1); n0 = normals(Q, F[sk]); move = {}; light = {}
    for k, v in C.items(): move[k] = np.where((src >= 0)[:, None], v[np.maximum(src, 0)], 0); light[k] = np.where((src >= 0)[:, None], (normals(Q + v, F[sk]) - n0)[np.maximum(src, 0)], 0)
    most = np.max([np.linalg.norm(v, axis=1) for v in move.values()], 0); live = most > 4e-5; f = m["F"]; f = f[~isball[f].any(1)]; mine = live[f].any(1); out = []
    def cut(faces, nm, more=None):
        u = np.unique(faces); r = np.full(len(V0), -1); r[u] = np.arange(len(u)); q = {k: m[k][u] for k in ("V", "N", "uv", "c", "J", "W")}; q.update(F=r[faces], name=nm, material=0); return q, u
    skin, _ = cut(f[~mine], "skin"); face, u = cut(f[mine], "face"); mv, ln = {k: v[u] for k, v in move.items()}, {k: v[u] for k, v in light.items()}
    dim = hollow(Q, sk)[np.maximum(src[u], 0)]; face["c"] = np.asarray(face["c"], np.float64).copy(); face["c"][:, :3] *= np.where(src[u] >= 0, dim, 1)[:, None]
    # ---- teeth, gums and the front of the tongue: the lower ones go with the jaw, because the scans' own shapes carry them
    tt = GH["teeth"] | GH["gums"] | GH["tongue"]; keep = tt & (T[:, 2] > .088); g = F[keep[F].all(1)]; w = np.unique(g); r = np.full(len(Q), -1); r[w] = np.arange(len(w)); g = r[g]; P = Q[w].copy(); Nn = normals(P, g)
    # In this head the upper teeth sat behind the lip and the points of the lower ones stood in every opening. Who speaks shows the edge of the upper row.
    P[:, 1] -= np.where(GH["upper_teeth_and_gums"][w], .0011, np.where(GH["lower_teeth_and_gums"][w], .0025, .0015)); P[:, 2] -= np.where(GH["upper_teeth_and_gums"][w], .0014, .0010); depth = np.clip((T[w, 2] - .085) / .034, 0, 1)[:, None];      # the back of the mouth and its corners lie in the dark
    tint = np.where(GH["teeth"][w][:, None], [.66, .52, .34], np.where(GH["gums"][w][:, None], [.42, .13, .11], [.31, .10, .085])) * (.16 + .80 * depth ** 1.3) * (1 - .90 * np.clip((np.abs(T[w, :1]) - .009) / .011, 0, 1))
    J = np.zeros((len(w), 4), int); J[:, 0] = at["head"]; W = np.zeros((len(w), 4), int); W[:, 0] = 255; n = len(face["V"]); face["F"] = np.concatenate([face["F"], g + n]); uv = np.tile([.9375, .875], (len(w), 1)) + (P[:, :2] - P[:, :2].mean(0)) * [.5, 1]
    for k, v in dict(V=P, N=Nn, uv=uv, c=np.c_[tint, np.ones(len(w))], J=J, W=W).items(): face[k] = np.concatenate([face[k], v])
    face["morphs"] = {k: np.concatenate([mv[k], C[k][w]]) for k in codes.NAMES}; face["morph_normals"] = {k: np.concatenate([ln[k], normals(P + C[k][w], g) - Nn]) for k in codes.NAMES}
    # ---- the eyeballs, the film over them and the shade under the lids
    E = dict(V=[], N=[], uv=[], c=[], J=[], W=[], F=[]); films = []; S = {k: [] for k in E}; Sm = {k: [] for k in codes.NAMES}; Sn = {k: [] for k in codes.NAMES}; joints = {}
    def add(to, V, N, uv, c, j, g): n = sum(len(q) for q in to["V"]); z = np.zeros((len(V), 4), int); z[:, 0] = j; o = np.zeros((len(V), 4), int); o[:, 0] = 255; [to[k].append(q) for k, q in dict(V=V, N=N, uv=uv, c=c, J=z, W=o, F=g + n).items()]
    iris = 0
    for bone, e in EYES:
        c, R = balls[bone]; joints[bone] = c; ins = np.nonzero(GH[e] & GH["eye_interiors"])[0]; g = F[np.isin(F, ins).all(1)]; r = np.full(len(Q), -1); r[ins] = np.arange(len(ins)); P = Q[ins]; ir = Q[GH[e] & GH["irises"]]; iris = max(iris, float(np.degrees(np.arctan2(np.ptp(ir[:, 0]) / .455 * .262, ir[:, 2].mean() - c[2]))))
        add(E, P, normals(P, r[g]), flat(P, c), np.ones((len(ins), 4)), at[bone], r[g])
        ex = np.nonzero(GH[e] & GH["eye_exteriors"] & (T[:, 2] > T[GH[e] & GH["eye_exteriors"], 2].max() - .0165))[0]; g = F[np.isin(F, ex).all(1)]; ex = np.unique(g); r[:] = -1; r[ex] = np.arange(len(ex)); P = Q[ex]; q = P - c; ln_ = np.linalg.norm(q, axis=1); up = ln_ - R; P = c + q * ((R + .00012 + np.clip(up, 0, None) * BULGE / max(up.max(), 1e-6)) / ln_)[:, None]; films.append(dict(V=P - c, N=normals(P, r[g]), uv=np.zeros((len(ex), 2)), c=np.ones((len(ex), 4)), F=r[g], name="film" + bone[-1], material=3, on=bone))
        el = lambda P: np.arctan2(P[:, 1] - c[1], P[:, 2] - c[2])
        for i, sg, rows, dark in zip(codes.rim(e), (-1, 1), ((3, 0, -3, -7, -12, -18), (3, 0, -2, -4.5, -8)), ((.74, .72, .52, .27, .10, 0), (.55, .45, .22, .08, 0))):
            k = len(i); a = el(Q[i]); ring = lambda P, a2: np.concatenate([np.stack([P[:, 0], c[1] + np.sqrt(np.maximum((R + .0006) ** 2 - (P[:, 0] - c[0]) ** 2, 1e-8)) * np.sin(a2 - sg * np.radians(q)), c[2] + np.sqrt(np.maximum((R + .0006) ** 2 - (P[:, 0] - c[0]) ** 2, 1e-8)) * np.cos(a2 - sg * np.radians(q))], 1) for q in rows]); P = ring(Q[i], a); nr = len(rows); ends = np.clip(np.minimum(np.arange(k), np.arange(k)[::-1]) / 3, 0, 1); col = np.zeros((len(P), 4)); col[:, :3] = [.10, .035, .025]; col[:, 3] = np.repeat(dark, k) * np.tile(.35 + .65 * ends, nr)
            q = (np.arange(nr - 1)[:, None] * k + np.arange(k - 1)[None]).ravel(); g = np.concatenate([np.stack([q, q + 1, q + k], 1), np.stack([q + 1, q + k + 1, q + k], 1)]); nn = (P - c) / np.linalg.norm(P - c, axis=1, keepdims=True); out_ = np.einsum("nc,nc->n", np.cross(P[g[:, 1]] - P[g[:, 0]], P[g[:, 2]] - P[g[:, 0]]), nn[g[:, 0]]); g[out_ < 0] = g[out_ < 0][:, ::-1]; add(S, P, nn, np.zeros((len(P), 2)), col, at["head"], g)
            for z in codes.NAMES: L = Q[i] + C[z][i]; P2 = ring(L, el(L)); Sm[z].append(P2 - P); Sn[z].append((P2 - c) / np.linalg.norm(P2 - c, axis=1, keepdims=True) - nn)
    done = lambda q, nm, mat: dict({k: np.concatenate(v) for k, v in q.items()}, name=nm, material=mat); eyes, shade = done(E, "eyes", 2), done(S, "shade", 4); on = [z for z in codes.NAMES if max(np.linalg.norm(q, axis=1).max() for q in Sm[z]) > 1e-4]; shade["morphs"] = {z: np.concatenate(Sm[z]) for z in on}
    pics = patch(name); mats = [dict(name="eye", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.75)), dict(name="film", alphaMode="BLEND", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.05)), dict(name="shade", alphaMode="BLEND", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=1.0))]
    size = lambda q: sum(len(q["V"]) * 12 * (1 + ("morph_normals" in q)) * len(q.get("morphs", ())) for _ in (0,)) / 1e6; print(f"{name}: face {len(face['V'])} points with {len(face['morphs'])} movements ({size(face):.1f} MB), plain skin {len(skin['V'])}, eyes {len(eyes['V'])}, film {sum(len(q['V']) for q in films)}, shade {len(shade['V'])} with {len(on)}; iris {iris:.1f} degrees", flush=True)
    return [skin, face, eyes, *films, shade], joints, mats, dict(base=str(pics["skin"]), rough=str(pics["skin_r"])), str(eye_picture(name, iris))

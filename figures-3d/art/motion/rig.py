"""The skeleton the villagers move on: GNM's own joints, with collarbones, toes, fingers and twist bones, all with world-aligned rest axes."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body import B as GN, JN, ji, SW, root
FING = ("thumb", "index", "middle", "ring", "pinky")
NAMES, PAR, GNM = [], [], []
def add(n, p, g): NAMES.append(n); PAR.append(NAMES.index(p) if p else -1); GNM.append(g)
add("hips", None, "hips"); add("spine", "hips", "spine_1"); add("chest", "spine", "spine_2"); add("chest2", "chest", "spine_3"); add("neck", "chest2", "neck"); add("head", "neck", "head")
for k, s in (("L", "left"), ("R", "right")):
    add("clav" + k, "chest2", f"{s}_shoulder"); add("arm" + k, "clav" + k, f"{s}_arm"); add("fore" + k, "arm" + k, f"{s}_elbow"); add("hand" + k, "fore" + k, f"{s}_hand")
for k, s in (("L", "left"), ("R", "right")): add("thigh" + k, "hips", f"{s}_leg"); add("shin" + k, "thigh" + k, f"{s}_knee"); add("foot" + k, "shin" + k, f"{s}_foot"); add("toe" + k, "foot" + k, f"{s}_toe_base")
BODY = len(NAMES)      # bones that are solved; fingers and twists follow
for k, s in (("L", "left"), ("R", "right")):
    for f in FING:
        for q in (1, 2, 3): add(f"{f}{q}{k}", "hand" + k if q == 1 else f"{f}{q - 1}{k}", f"{s}_hand_{f}_{q}")
SOLID = len(NAMES)     # hierarchical bones; twist bones come after and only deform the skin
for k, s in (("L", "left"), ("R", "right")):
    for q in range(4): add(f"arm_{q}{k}", "clav" + k, f"{s}_arm")
    for q in (1, 2, 3): add(f"fore_{q}{k}", "fore" + k, f"{s}_elbow")
IX = {n: i for i, n in enumerate(NAMES)}; PAR = np.array(PAR)
# Which of GNM's 88 deformation joints feeds which of our bones.
DN = [str(n) for n in GN["deformation_rig/joint_names"]]; DW = GN["deformation_rig/skinning_weights"].T.astype(np.float64)
def home(n):
    if n in ("left_eye", "right_eye"): return "head"
    for s, k in (("left", "L"), ("right", "R")):
        if n.startswith(s + "_"):
            m = n[len(s) + 1:]
            if m == "arm": return "arm_0" + k
            if m.startswith("arm_twist_"): return f"arm_{m[-1]}{k}"
            if m.startswith("elbow_twist_"): return f"fore_{m[-1]}{k}"
            if m.startswith("leg_twist"): return "thigh" + k
            if m.startswith("knee_twist"): return "shin" + k
            if m.startswith("hand_"): f, q = m.split("_")[1:]; return f"{f}{min(int(q), 3)}{k}"
            return {"shoulder": "clav", "elbow": "fore", "hand": "hand", "leg": "thigh", "knee": "shin", "foot": "foot", "toe_base": "toe"}[m] + k
    return {"hips": "hips", "spine_1": "spine", "spine_2": "chest", "spine_3": "chest2", "neck": "neck", "head": "head"}[n]
TO = np.zeros((len(DN), len(NAMES)))
for i, n in enumerate(DN): TO[i, IX[home(n)]] = 1
FW = DW @ TO           # weights of every body vertex on our bones
COARSE = ["hips", "spine", "chest", "neck", "head", "armL", "foreL", "handL", "armR", "foreR", "handR", "thighL", "shinL", "footL", "thighR", "shinR", "footR"]
def coarse(n):
    k = n[-1] if n[-1] in "LR" else ""; m = n[:-1] if k else n
    if m.startswith("arm"): return "arm" + k
    if m.startswith("fore"): return "fore" + k
    if m in ("clav", "chest2"): return "chest"
    if m == "toe": return "foot" + k
    if any(m.startswith(f) for f in FING): return "hand" + k
    return n
GROUP = np.zeros((len(NAMES), 17))
for i, n in enumerate(NAMES): GROUP[i, COARSE.index(coarse(n))] = 1
def refine(W, V, bodyV, mask, k=8):
    """Spreads weights given on the 17 building bones over the full skeleton, as the skin nearby does."""
    d, j = cKDTree(bodyV[mask]).query(V, k=k); a = 1 / (d + 0.004); a /= a.sum(1, keepdims=True); near = np.einsum("nk,nkb->nb", a, FW[mask][j]); have = near @ GROUP; out = np.zeros((len(V), len(NAMES))); main = {c: IX[c] if c[:3] != "arm" else IX["arm_1" + c[-1]] for c in COARSE}
    for c, n in enumerate(COARSE): g = GROUP[:, c] > 0; ok = have[:, c] > 0.02; out[np.ix_(ok, g)] += W[ok, c][:, None] * near[np.ix_(ok, g)] / have[ok, c][:, None]; out[~ok, main[n]] += W[~ok, c]
    return out
class Rig:
    def __init__(self, name):
        d = np.load(root / "build" / f"{name}_body.npz"); self.name = name; self.scale = float(d["scale"]); self.J = np.array([d["J64"][ji[g]] for g in GNM]); self.J[IX["hips"], 0] = 0; self.V, self.tri = d["V"].astype(np.float64), d["tri"]
        for i, n in enumerate(NAMES):
            if n.startswith("arm_"): self.J[i] = self.J[IX["arm" + n[-1]]]
            if n.startswith("fore_"): self.J[i] = self.J[IX["fore" + n[-1]]]
        self.off = self.J - np.where(PAR[:, None] >= 0, self.J[PAR], 0)
    def fk(self, L, root_):
        """World rotations and joint places from local rotations [T, SOLID, 3, 3] and hip places [T, 3]."""
        T = len(L); R = np.zeros((T, SOLID, 3, 3)); P = np.zeros((T, SOLID, 3))
        for i in range(SOLID):
            p = PAR[i]
            if p < 0: R[:, i], P[:, i] = L[:, i], root_
            else: R[:, i] = R[:, p] @ L[:, i]; P[:, i] = P[:, p] + R[:, p] @ self.off[i]
        return R, P
    def quiet_rolls(self, R, P, fps, fast=600.0, say=""):
        """Where an elbow is nearly straight, a recording can hardly tell which way the upper arm is rolled, and guesses: it spun by 90 degrees in an eighth of a second while the hand stood
        still, and the sleeve with it. There the roll follows slowly; where the elbow is bent it stays as recorded. Forearm and hand keep their places. Only arms that really spin
        (more than `fast` degrees a second) are touched."""
        from scipy.sparse import diags, eye as eye_
        from scipy.sparse.linalg import spsolve
        R = R.copy(); T = len(R)
        for k in "LR":
            a, c, f, h = (IX[n + k] for n in ("arm", "clav", "fore", "hand")); ax = self.J[f] - self.J[a]; ax = ax / np.linalg.norm(ax); psi = turning(np.einsum("tba,tbc->tac", R[:, c], R[:, a]), ax); v = np.degrees(np.abs(np.gradient(psi))) * fps
            if T < 12 or v.max() < fast: continue
            u, w = P[:, f] - P[:, a], P[:, h] - P[:, f]; bent = np.arccos(np.clip((u * w).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(w, axis=1), -1, 1)); sure = np.clip((np.sin(np.minimum(bent, np.pi / 2)) / np.sin(np.pi / 4)) ** 4, .001, 1); hard = (fps / (2 * np.pi * 5.0)) ** 4
            ring = abs(wrap(psi[-1] - psi[0])) < .25; D = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(T, T), dtype=float).tolil()
            if ring: D[0, T - 1] = D[T - 1, 0] = 1
            else: D[0], D[T - 1] = 0, 0
            D = D.tocsr(); new = spsolve((diags(sure) + hard * D.T @ D).tocsc(), sure * psi); R[:, a] = R[:, a] @ about(ax, new - psi)
            if say: print(f"   {say}: upper arm {k} rolled at up to {v.max():.0f} degrees a second where the elbow is straight, now {(np.degrees(np.abs(np.gradient(new))) * fps).max():.0f}; it leaves the recording by up to {np.degrees(np.abs(new - psi)).max():.0f} degrees, the forearm stands across its hinge by at most {np.degrees(bent * np.abs(np.sin(new - psi))).max():.0f}")
        return R
    def deform(self, R, P):
        """Adds the twist bones: the upper arm gives up its own twist towards the shoulder, the forearm shares the hand's towards the wrist."""
        T = len(R); RR = np.zeros((T, len(NAMES), 3, 3)); PP = np.zeros((T, len(NAMES), 3)); RR[:, :SOLID], PP[:, :SOLID] = R, P
        for k in "LR":
            a, c, f, h = (IX[n + k] for n in ("arm", "clav", "fore", "hand")); ax = self.J[f] - self.J[a]; ax /= np.linalg.norm(ax); L = np.einsum("tba,tbc->tac", R[:, c], R[:, a]); tw = turning(L, ax)
            for q in range(4): i = IX[f"arm_{q}{k}"]; RR[:, i] = R[:, a] @ about(ax, -(1 - q * 0.25) * tw); PP[:, i] = P[:, a]
            ax = self.J[h] - self.J[f]; ax /= np.linalg.norm(ax); L = np.einsum("tba,tbc->tac", R[:, f], R[:, h]); tw = turning(L, ax)
            for q in (1, 2, 3): i = IX[f"fore_{q}{k}"]; RR[:, i] = R[:, f] @ about(ax, q * 0.25 * tw); PP[:, i] = P[:, f]
        return RR, PP
    def skin(self, RR, PP, V, W, frame):
        M = RR[frame]; o = PP[frame] - np.einsum("bij,bj->bi", M, self.J); return np.einsum("vb,bij,vj->vi", W, M, V, optimize=True) + W @ o
def about(ax, a): a = np.asarray(a)[..., None, None]; K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def quat(M):
    """Unit quaternions (x, y, z, w) from rotation matrices, vectorised."""
    M = np.asarray(M); t = np.stack([1 + M[..., 0, 0] - M[..., 1, 1] - M[..., 2, 2], 1 - M[..., 0, 0] + M[..., 1, 1] - M[..., 2, 2], 1 - M[..., 0, 0] - M[..., 1, 1] + M[..., 2, 2], 1 + M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]], -1); i = t.argmax(-1); a, b, c = M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]; d, e, f = M[..., 0, 1] + M[..., 1, 0], M[..., 0, 2] + M[..., 2, 0], M[..., 1, 2] + M[..., 2, 1]
    Q = np.stack([np.stack([t[..., 0], d, e, a], -1), np.stack([d, t[..., 1], f, b], -1), np.stack([e, f, t[..., 2], c], -1), np.stack([a, b, c, t[..., 3]], -1)], -2); q = np.take_along_axis(Q, i[..., None, None], -2)[..., 0, :]; return q / np.linalg.norm(q, axis=-1, keepdims=True)
def twist(L, ax): q = quat(L); return 2 * np.arctan2(q[..., :3] @ ax, q[..., 3]) if True else 0
def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi
def turning(L, ax):
    """The twist of a bone through a whole movement, taken the short way round and followed from picture to picture. twist() alone may say 350 degrees for -10, and changes its mind in
    the middle of a stroke; shared out over the twist bones that is a quarter turn each, and the upper arm folded up for a few pictures (found by a judge, 28 December)."""
    a = np.unwrap(wrap(twist(L, ax)), axis=0); return a - 2 * np.pi * np.round(np.median(a) / (2 * np.pi))
def turn(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c + 1e-9)
SRC = {"hips": "Hips", "spine": "LowerBack", "chest": "Spine", "chest2": "Spine1", "neck": "Neck1", "head": "Head", **{a + k: s + b for k, s in (("L", "Left"), ("R", "Right")) for a, b in (("clav", "Shoulder"), ("arm", "Arm"), ("fore", "ForeArm"), ("hand", "Hand"), ("thigh", "UpLeg"), ("shin", "Leg"), ("foot", "Foot"), ("toe", "ToeBase"))}}
def carry(rig, b, frames):
    """Moves a recording onto our skeleton, bone by bone, using the T-pose in its first frame to line the two up. Returns local rotations and hip places."""
    T = len(frames); R = np.tile(np.eye(3), (T, SOLID, 1, 1)); d0 = lambda p, c: (lambda v: v / np.linalg.norm(v))(b.at(c)[0] - b.at(p)[0]); mine = lambda p, c: (lambda v: v / np.linalg.norm(v))(rig.J[IX[c]] - rig.J[IX[p]])
    A = {n: np.eye(3) for n in SRC}
    for k, s in (("L", "Left"), ("R", "Right")):
        A["arm" + k] = turn(mine("arm" + k, "fore" + k), d0(s + "Arm", s + "ForeArm")); A["fore" + k] = turn(mine("fore" + k, "hand" + k), d0(s + "ForeArm", s + "Hand")); A["hand" + k] = A["fore" + k]
        A["thigh" + k] = turn(mine("thigh" + k, "shin" + k), d0(s + "UpLeg", s + "Leg")); A["shin" + k] = turn(mine("shin" + k, "foot" + k), d0(s + "Leg", s + "Foot"))
    for n, src in SRC.items(): j = b.ix[src]; R[:, IX[n]] = b.R[frames, j] @ b.R[0, j].T @ A[n]
    for i in range(BODY, SOLID): R[:, i] = R[:, PAR[i]]
    if getattr(b, "living_hands", False):      # recordings that have fingers: every joint turns against the one before it as the person's did, measured from their flat hand
        for k, s_ in (("L", "Left"), ("R", "Right")):
            for i in range(BODY, SOLID):
                n = NAMES[i]
                if not n.endswith(k) or n[:-2] not in FING: continue
                f, q = n[:-2].capitalize(), int(n[-2]); j = b.ix[f"{s_}Hand{f}{q}"]; before = b.ix[s_ + "Hand"] if q == 1 else b.ix[f"{s_}Hand{f}{q - 1}"]; bent = np.einsum("tba,tbc->tac", b.R[frames, before], b.R[frames, j]); was = b.R[0, before].T @ b.R[0, j]; near = A["hand" + k]      # their hand's own frame, laid on ours
                own = np.einsum("ab,tbc,cd->tad", near.T, bent @ was.T, near); R[:, i] = R[:, PAR[i]] @ own
    L = R.copy()
    for i in range(1, SOLID): L[:, i] = np.einsum("tba,tbc->tac", R[:, PAR[i]], R[:, i])
    hip = b.at("Hips")[frames].copy(); _, P = rig.fk(L, hip); low = np.percentile(np.minimum(P[:, IX["footL"], 1], P[:, IX["footR"], 1]), 8); hip[:, 1] -= low - rig.J[IX["footL"], 1]; return L, hip
def wanted(name, job):
    """Does the village use this movement of this villager? (art/motion/village.json; whoever is not in the list keeps everything)"""
    import json
    v = json.loads((Path(__file__).resolve().parent / "village.json").read_text()); return name not in v or job in v[name]

"""Builds a villager's body from GNM Body and the head fitted to their portrait, in the animation rest pose.

usage: python art/body.py NAME [NAME ...]   ->  art/build/NAME_body.npz
Rest pose: arms straight, 32 degrees out in the XY plane, legs under the hips. 17 bones named as in models/folk/moves.ts.
"""
import sys, time
from pathlib import Path
import numpy as np
from cast import CAST, base_of, face_of
root = Path(__file__).resolve().parent
W = root.parent / "third_party/weights"
B, H = np.load(W / "gnm_body.npz"), np.load(W / "gnm_head.npz")
T, JT, PAR = B["template_vertex_positions"].astype(np.float64), B["template_joint_positions"].astype(np.float64), B["joint_parent_indices"]
JN = [str(n) for n in B["joint_names"]]; ji = {n: i for i, n in enumerate(JN)}
VB, JB = B["vertex_identity_basis"], B["joint_identity_basis"]
IN = [str(n) for n in B["identity_names"]]; ii = {n: i for i, n in enumerate(IN)}
SW = B["skinning_weights"].T.astype(np.float64)
GB = {str(n): B["vertex_groups"][i] > 0.5 for i, n in enumerate(B["vertex_group_names"])}
GH = {str(n): H["vertex_groups"][i] > 0.5 for i, n in enumerate(H["vertex_group_names"])}
TRI, HTRI, HUV = B["triangles"], H["triangles"], H["triangle_uvs"]
H2B = np.load(root / "head_to_body.npy")
BONES = ["hips", "spine", "chest", "neck", "head", "armL", "foreL", "handL", "armR", "foreR", "handR", "thighL", "shinL", "footL", "thighR", "shinR", "footR"]
PARENT = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15]
def bone_of(n):
    s = "L" if n.startswith("left") else "R"
    m = n.split("_", 1)[1] if n.startswith(("left_", "right_")) else n
    if m == "eye": return "head"
    if m.startswith("hand"): return "hand" + s
    return {"hips": "hips", "spine_1": "spine", "spine_2": "chest", "spine_3": "chest", "neck": "neck", "head": "head", "shoulder": "chest", "arm": "arm" + s, "elbow": "fore" + s, "leg": "thigh" + s, "knee": "shin" + s, "foot": "foot" + s, "toe_base": "foot" + s}[m]
TO17 = np.zeros((64, 17))
for i, n in enumerate(JN): TO17[i, BONES.index(bone_of(n))] = 1

# ---- Measurements that the build is described with, as linear functions of the body modes. ----
wmax = SW.argmax(1); trunk = np.isin(wmax, [ji[n] for n in ("hips", "spine_1", "spine_2", "spine_3", "left_shoulder", "right_shoulder", "left_leg", "right_leg")])
def pick(m): return np.nonzero(m)[0]
x, y, z = T.T
band = lambda lo, hi: (y > lo) & (y < hi)
MEAS = {
    "bust": (pick(trunk & band(1.21, 1.28) & (z > 0.09) & (abs(x) > 0.05) & (abs(x) < 0.125)), 2, 1),
    "under": (pick(trunk & band(1.10, 1.14) & (z > 0.08) & (abs(x) < 0.10)), 2, 1),
    "belly": (pick(trunk & band(0.98, 1.05) & (z > 0.07) & (abs(x) < 0.10)), 2, 1),
    "waist": (pick(trunk & band(1.04, 1.09) & (abs(x) > 0.115)), 0, 0),
    "hip": (pick(trunk & band(0.84, 0.92) & (abs(x) > 0.14)), 0, 0),
    "delt": (pick(np.isin(wmax, [ji["left_arm"], ji["right_arm"], ji["left_shoulder"], ji["right_shoulder"]]) & band(1.33, 1.39) & (abs(x) > 0.19)), 0, 0),
}
def radius(joint, nxt, lo, hi):
    """Rows measuring the mean radius of a limb between two fractions of its length."""
    a, b = JT[ji[joint]], JT[ji[nxt]]; d = (b - a) / np.linalg.norm(b - a)
    t = (T - a) @ d / np.linalg.norm(b - a); v = pick((wmax == ji[joint]) & (t > lo) & (t < hi)); r = T[v] - a; r -= np.outer(r @ d, d)
    return v, r / np.linalg.norm(r, axis=1, keepdims=True)
RAD = {"arm": radius("left_arm", "left_elbow", 0.4, 0.8), "neck": radius("neck", "head", 0.2, 0.9), "thigh": radius("left_leg", "left_knee", 0.3, 0.7)}
body_ids = [i for i, n in enumerate(IN) if n.startswith("body_")]
rows, order = [], []
for k, (v, ax, _) in MEAS.items():
    s = np.sign(T[v, 0]) if ax == 0 else 1.0
    rows.append((VB[body_ids][:, v, ax] * s).mean(1)); order.append(k)
for k, (v, d) in RAD.items(): rows.append(np.einsum("mvc,vc->mv", VB[body_ids][:, v], d).mean(1)); order.append(k)
A = np.stack(rows)
def solve(shape):
    want = np.array([shape.get(k, 0.0) for k in order]) / 100
    z = A.T @ np.linalg.solve(A @ A.T + 2e-6 * np.eye(len(A)), want)
    ident = np.zeros(352); ident[body_ids] = z
    if shape.get("shoulder"):
        for s in ("left", "right"): ident[ii[f"skel_{s}_arm"]] += shape["shoulder"] / 100 / np.linalg.norm(JT[ji[f"{s}_arm"]] - JT[ji[f"{s}_shoulder"]])
    return ident, dict(zip(order, (A @ z * 100).round(1))), np.abs(z).max()

def turn(a, b):
    """Smallest rotation taking direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b); v = np.cross(a, b); c = a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)
def spin(axis, ang):
    a = axis / np.linalg.norm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

def pose(V, J, world, SWv):
    """Linear blend skinning with a world-space rotation per joint (about its rest position)."""
    n = len(J); P = np.zeros_like(J); R = [None] * n
    for i in range(n):
        p = PAR[i]; R[i] = world.get(JN[i], R[p] if p >= 0 else np.eye(3)); P[i] = J[i] if p < 0 else P[p] + R[p] @ (J[i] - J[p])
    M = np.stack(R); off = P - np.einsum("jab,jb->ja", M, J)
    out = np.einsum("vj,jab,vb->va", SWv, M, V, optimize=True) + SWv @ off
    return out, P, M

D = np.pi / 180
REST = np.array([np.sin(32 * D), -np.cos(32 * D), 0.0])
FINGERS = ("index", "middle", "ring", "pinky")
def hands(J, base, curl, thumb):
    """World rotations for arms and hands; curl = (knuckle, middle, tip) degrees per finger, thumb = (swing, roll, bend, bend)."""
    out = dict(base)
    for side, s in (("left", 1), ("right", -1)):
        g = lambda n: J[ji[f"{side}_{n}"]]
        d = REST * np.array([s, 1, 1])
        ra, rf = turn(g("elbow") - g("arm"), d), turn(g("hand") - g("elbow"), d)
        rh = turn(rf @ (g("hand_middle_1") - g("hand")), d * 1.0 + np.array([0, 0, 0.03])) @ rf
        out[f"{side}_arm"], out[f"{side}_elbow"], out[f"{side}_hand"] = ra, rf, rh
        across = rh @ (g("hand_index_1") - g("hand_pinky_1")); across /= np.linalg.norm(across)
        fwd = rh @ (g("hand_middle_1") - g("hand")); fwd /= np.linalg.norm(fwd)
        palm = np.cross(across, fwd); palm *= np.sign(palm @ np.array([-s, 0, 0]))        # towards the thigh
        ax = across * np.sign(np.cross(across, fwd) @ palm)
        for k, f in enumerate(FINGERS):
            r = rh
            for q in range(3):
                r = spin(ax, curl[k][q] * D) @ r; out[f"{side}_hand_{f}_{q + 1}"] = r
        # Thumb: swing and roll at its root, closed towards the fingers, then bent over whatever the hand holds.
        along = lambda r: (lambda v: v / np.linalg.norm(v))(r @ (g("hand_thumb_3") - g("hand_thumb_2")))
        t = spin(fwd, thumb[1] * D * np.sign(np.cross(fwd, across) @ palm)) @ spin(ax, thumb[0] * D) @ rh
        t = spin(np.cross(along(t), fwd), (thumb[4] if len(thumb) > 4 else 0) * D) @ t; out[f"{side}_hand_thumb_1"] = t; lean = thumb[5] if len(thumb) > 5 else 1.0; goal = palm * lean + fwd * (1 - lean); r = t
        for q in (2, 3): r = spin(np.cross(along(r), goal), thumb[q] * D) @ r; out[f"{side}_hand_thumb_{q}"] = r
    return out
SOFT, SOFT_T = [(14, 20, 12), (17, 24, 14), (21, 28, 16), (25, 31, 18)], (4, 8, 10, 14, 26, 0.35)
FIST, FIST_T = [(52, 66, 34), (56, 70, 36), (60, 70, 36), (62, 66, 34)], (24, -40, 34, 46, 16, 0.15)      # closes round a 26 mm handle

def resting(name):
    """The fitted head with the portrait's own resting look (lids, brows and mouth, averaged over the three panels); relatives blend several."""
    N = 0
    for n, w in CAST[name].get("mix", {name: 1.0}).items(): f = np.load(root / "fit" / f"{n}.npz"); N = N + w * (f["neutral"].astype(np.float64) + np.tensordot(np.median(f["expression"], 0), H["expression_basis"], 1))
    return N
def build(name):
    t0 = time.time(); c = CAST[name]; ident, got, big = solve(c["shape"])
    V = T + np.tensordot(ident, VB, 1); J = JT + np.tensordot(ident, JB, 1)
    legs = {}
    for side, s in (("left", 1), ("right", -1)):
        g = lambda n: J[ji[f"{side}_{n}"]]
        a = turn(g("knee") - g("leg"), np.array([0.012 * s, -0.405, 0.0])); b = turn(g("foot") - g("knee"), np.array([0.004 * s, -0.385, -0.03]))
        legs[f"{side}_leg"], legs[f"{side}_knee"], legs[f"{side}_foot"] = a, b, spin(np.array([0, 1.0, 0]), -4 * D * s)
    soft = hands(J, legs, SOFT, SOFT_T); fist = hands(J, legs, FIST, FIST_T)
    P, JP, _ = pose(V, J, soft, SW); G, _, _ = pose(V, J, fist, SW)
    move = np.array([0, -P[GB["skin"], 1].min(), -JP[ji["hips"], 2]]); P += move; G += move; JP += move
    joints = {b: None for b in BONES}
    for b, j in (("hips", "hips"), ("spine", "spine_1"), ("chest", "spine_2"), ("neck", "neck"), ("head", "head")): joints[b] = JP[ji[j]]
    for k, s in (("L", "left"), ("R", "right")):
        for b, j in (("arm", "arm"), ("fore", "elbow"), ("hand", "hand"), ("thigh", "leg"), ("shin", "knee"), ("foot", "foot")): joints[b + k] = JP[ji[f"{s}_{j}"]]
    joints = np.stack([joints[b] for b in BONES]); w17 = SW @ TO17

    # ---- The portrait head, carried to the body's head and eased into its neck. ----
    N = resting(name)
    ok = H2B >= 0; hv, bv = np.nonzero(ok)[0], H2B[ok]
    face = GH["hockey_mask"][hv] | GH["ears"][hv]
    a, b = N[hv[face]], P[bv[face]]; ac, bc = a.mean(0), b.mean(0); U, S, Vt = np.linalg.svd((a - ac).T @ (b - bc)); R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
    # A level gaze: keep the turn to the front but not the tilt that the body's average head has.
    size = c.get("head", 1.0)
    Q = (N - ac) @ R.T * size
    base = P[bv]; chin = joints[4, 1] - 0.045
    # Sit the head so that the back of its neck meets the body's.
    nape = (base[:, 1] > joints[3, 1] + 0.03) & (base[:, 1] < joints[4, 1] - 0.01)
    shift = np.median(base[nape] - Q[hv[nape]], 0); shift[0] = 0; Q += shift
    k = np.clip((Q[hv, 1] - (joints[3, 1] + 0.005)) / 0.075, 0, 1); k = (k * k * (3 - 2 * k))[:, None]
    Q[hv] = Q[hv] * k + base * (1 - k)
    hw = np.zeros((len(Q), 17)); hw[:, 4] = 1; hw[hv] = w17[bv]
    # Expression shapes, taken from the shared expression basis in the head's own frame.
    (root / "build").mkdir(exist_ok=True); np.savez_compressed(root / "build" / f"{name}_body.npz", bones=np.array(BONES), parents=np.array(PARENT), joints=joints, J64=JP, V=P.astype(np.float32), G=G.astype(np.float32), tri=TRI, w=w17.astype(np.float32),
                        head=Q.astype(np.float32), head_tri=HTRI, head_uv=HUV.astype(np.float32), head_w=hw.astype(np.float32), skin=GB["skin"], R=R * size, scale=c["height"] / 1.70)
    print(f"{name}: measures cm {got}, largest mode {big:.1f}, head box {np.ptp(Q[GH['skin']], 0).round(3)}, top {Q[:, 1].max():.3f}, {time.time() - t0:.1f}s", flush=True)
if __name__ == "__main__":
    for n in sys.argv[1:]: build(n)

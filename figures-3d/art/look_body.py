"""Measures what the first GNM Body identity modes do, to find build, weight and sex directions."""
import numpy as np
from pathlib import Path
W = Path(__file__).resolve().parent.parent / "third_party/weights/gnm_body.npz"
d = np.load(W)
V, B = d["template_vertex_positions"], d["vertex_identity_basis"]
names = list(d["identity_names"]); J = d["template_joint_positions"]; jn = list(d["joint_names"])
print("bounds", V.min(0).round(3), V.max(0).round(3))
for n in ["hips", "spine_1", "spine_2", "spine_3", "neck", "head", "left_eye", "left_shoulder", "left_arm", "left_elbow", "left_hand", "left_hand_middle_1", "left_leg", "left_knee", "left_foot", "left_toe_base"]:
    print(f"{n:20s}", J[jn.index(n)].round(3))
gn = list(d["vertex_group_names"]); print("groups:", gn)
torso = np.abs(V[:, 0]) < 0.24
def girth(P, y, h=0.012):
    m = torso & (np.abs(P[:, 1] - y) < h)
    q = P[m][:, [0, 2]]
    return (q[:, 0].max() - q[:, 0].min()), (q[:, 1].max() - q[:, 1].min())
levels = {"chest": 1.28, "waist": 1.08, "hip": 0.92, "thigh": 0.75}
print("template", {k: tuple(round(v, 3) for v in girth(V, y)) for k, y in levels.items()})
tri = d["triangles"]
def vol(P):
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
v0 = vol(V)
for i in range(61, 75):
    row = []
    for s in (-2, 2):
        P = V + s * B[i]
        row.append(f"vol {vol(P) / v0:5.2f} " + " ".join(f"{k[:2]}{girth(P, y)[0]:.3f}/{girth(P, y)[1]:.3f}" for k, y in levels.items()))
    print(names[i], "| -2:", row[0], "| +2:", row[1])

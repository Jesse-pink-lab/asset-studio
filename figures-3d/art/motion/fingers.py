"""Hand poses as local finger rotations on our skeleton. A pose gives (knuckle, middle, tip) bend in degrees for index to pinky, and the thumb; `close` shuts a hand round an object until the fingers touch it."""
import numpy as np
from rig import IX, NAMES, PAR, BODY, SOLID, FING
import body as gb
S = gb.SOFT, gb.SOFT_T
POSES = {
    "soft": S, "fist": (gb.FIST, gb.FIST_T),
    "open": ([(6, 10, 6), (6, 10, 6), (8, 12, 7), (10, 14, 8)], (0, 4, 4, 8, 16, 0.2)),
    "flat": ([(-4, 4, 3), (-4, 4, 3), (-3, 5, 3), (-2, 6, 3)], (-4, 0, 2, 4, 8, 0.1)),
    "speak": ([(9, 17, 10), (15, 24, 13), (21, 31, 16), (26, 35, 18)], (2, 4, 8, 12, 20, 0.3)),      # somebody explaining: loose, every finger a little more bent than the one before
    "point": ([(4, 10, 6), (24, 36, 18), (32, 44, 22), (36, 46, 24)], (10, -6, 12, 16, 18, 0.4)),
    "fold": ([(25, 35, 19), (28, 40, 21), (32, 43, 23), (36, 43, 24)], (8, -2, 13, 18, 24, 0.4)),
    "lying": ([(5, 7, 4), (5, 8, 5), (6, 9, 5), (8, 10, 6)], (0, 4, 4, 8, 16, 0.2)),
    "cup": ([(34, 40, 22), (36, 42, 22), (38, 44, 24), (40, 44, 24)], (18, -26, 18, 26, 14, 0.4)),
    "wide": ([(26, 30, 18), (27, 31, 18), (28, 32, 18), (30, 32, 18)], (8, -16, 10, 18, 6, 0.4)),
    "pinch": ([(46, 40, 22), (40, 46, 26), (46, 58, 30), (52, 62, 32)], (26, -34, 22, 24, 16, 0.6)),
    "hook": ([(18, 74, 44), (20, 76, 46), (24, 76, 46), (28, 74, 44)], (4, 6, 10, 16, 24, 0.3)),
    "fret1": ([(40, 58, 40), (24, 50, 36), (34, 62, 40), (22, 44, 30)], (24, -30, 10, 14, 4, 0.7)),
    "fret2": ([(26, 48, 34), (44, 62, 40), (22, 46, 34), (40, 60, 38)], (24, -30, 10, 14, 4, 0.7)),
    "pluck1": ([(34, 34, 18), (40, 38, 20), (44, 40, 22), (46, 42, 22)], (12, -18, 6, 10, 8, 0.4)),
    "pluck2": ([(48, 44, 24), (46, 42, 22), (38, 36, 20), (34, 32, 18)], (16, -22, 14, 20, 12, 0.4)),
}
_cache = {}
def local(rig, side, pose):
    """{bone: local rotation} for one hand, relative to the rest pose the characters are built in."""
    key = (rig.name, side, pose if isinstance(pose, str) else repr(pose))
    if key in _cache: return _cache[key]
    c = gb.CAST[rig.name]; ident, _, _ = gb.solve(c["shape"]); J = gb.JT + np.tensordot(ident, gb.JB, 1); a = gb.hands(J, {}, *S); b = gb.hands(J, {}, *(POSES[pose] if isinstance(pose, str) else pose)); s = "left" if side == "L" else "right"; out = {}; up = np.eye(3)
    for f in FING:
        pa, pb = a[f"{s}_hand"], b[f"{s}_hand"]
        for q in (1, 2, 3): n = f"{s}_hand_{f}_{q}"; ra, rb = a.get(n, pa), b.get(n, pb); d = rb @ ra.T; pd = pb @ pa.T; out[f"{f}{q}{side}"] = pd.T @ d; pa, pb = ra, rb
    _cache[key] = out; return out
def put(rig, L, side, pose, when=None, blend=None):
    """Writes a hand pose into a movement; `when` is a weight per frame from the pose already there to this one."""
    from scipy.spatial.transform import Rotation as Rr, Slerp
    for n, M in local(rig, side, pose).items():
        i = IX[n]
        if when is None: L[:, i] = M
        else: v0, v1 = Rr.from_matrix(L[:, i]), Rr.from_matrix(np.tile(M, (len(L), 1, 1))); d = (v0.inv() * v1).as_rotvec(); L[:, i] = (v0 * Rr.from_rotvec(d * np.asarray(when)[:, None])).as_matrix()
    return L
def together(rig, L, side, share=.85):
    """Fingers side by side instead of spread: every knuckle turns in the plane of the palm towards the middle finger."""
    from scipy.spatial.transform import Rotation as Rr
    J = rig.J; at = lambda f, q: J[IX[f"{f}{q}{side}"]]; n = np.cross(at("index", 1) - at("pinky", 1), at("middle", 1) - J[IX["hand" + side]]); n /= np.linalg.norm(n); way = lambda f: (lambda v: v - (v @ n)[:, None] * n)(np.einsum("tab,b->ta", L[:, IX[f"{f}1{side}"]], at(f, 2) - at(f, 1))); m = way("middle")
    for f in ("index", "ring", "pinky"): v = way(f); a = np.arctan2(np.cross(v, m) @ n, (v * m).sum(1)); i = IX[f"{f}1{side}"]; L[:, i] = Rr.from_rotvec(a[:, None] * share * n).as_matrix() @ L[:, i]
    return L

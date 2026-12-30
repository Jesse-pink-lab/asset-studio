"""Lays the left hand and forearm flat in a common frame, for photographing and for projecting the photographs back.

flat(name) -> points (across, along to the fingertips, out of the back of the hand) for every body vertex, mask of hand vertices."""
import numpy as np
from body import *
STEP = 0.165                      # distance between the four views on a hand sheet, metres
SPAN = (0.66, 0.44)               # size of the sheet in metres (1536 x 1024 pixels)
VIEWS = (("back", 0), ("palm", 180), ("thumb", 90), ("little", -90))
def flat(name):
    c = CAST[name]; ident, _, _ = solve(c["shape"]); V = T + np.tensordot(ident, VB, 1); J = JT + np.tensordot(ident, JB, 1)
    P, JP, M = pose(V, J, hands(J, {}, [(-2, 4, 4), (-2, 4, 4), (-2, 4, 4), (-2, 5, 5)], (-4, -6, -4, -4)), SW)
    g = lambda n: JP[ji["left_" + n]]
    up = g("hand_middle_1") - g("elbow"); up /= np.linalg.norm(up); ac = g("hand_index_1") - g("hand_pinky_1"); ac -= up * (ac @ up); ac /= np.linalg.norm(ac); back = np.cross(ac, up); back *= np.sign(back @ np.array([1, 0, 0]))
    o = g("hand"); Q = np.stack([(P - o) @ ac, (P - o) @ up, (P - o) @ back], 1)
    m = GB["left_hand"] | GB["left_forearm"] | (np.isin(SW.argmax(1), [ji["left_elbow"]]))
    return Q, m
def view(Q, k):
    """Sheet position (x right, y up, z towards the camera) of points seen in view k."""
    a = np.deg2rad(VIEWS[k][1]); x, z = Q[:, 0] * np.cos(a) - Q[:, 2] * np.sin(a), Q[:, 0] * np.sin(a) + Q[:, 2] * np.cos(a)
    return np.stack([x + (k - 1.5) * STEP, Q[:, 1] - 0.035, z], 1)
if __name__ == "__main__":
    import sys
    for name in sys.argv[1:]:
        Q, m = flat(name); F = TRI[m[TRI].all(1)]; parts = {}
        tone = {"farmer": (0.42, 0.24, 0.16), "maid": (0.60, 0.38, 0.29), "boy": (0.58, 0.36, 0.26)}[name]
        for k in range(4): parts[f"h{k}_v"] = view(Q, k); parts[f"h{k}_f"] = F; parts[f"h{k}_c"] = np.tile(tone, (len(Q), 1))
        np.savez(root.parent / ".agents" / f"hands_{name}.npz", **parts); print(name, "reach", Q[m].min(0).round(3), Q[m].max(0).round(3))

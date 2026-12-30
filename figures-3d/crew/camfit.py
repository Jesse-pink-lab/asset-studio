"""Finds the camera of each of the three sharp views from parts whose place is known, and says how far every part lies from where the picture has it.

usage: camfit.py [write]      write: keep the cameras in crew/build/cams.json for compare.py
The three views were drawn, not photographed, and the portrait does not agree with the other two: from the eyelets of the cords to the slider of the zip it is 14 cm in the front view and only 9 in the portrait.
He was built after front and side; the portrait's camera is held level and only looks for the best compromise.
The points were read by eye from crew/refs/sharp_*.png with a grid laid over them (in the pictures' own pixels)."""
import sys, json; from pathlib import Path; import numpy as np
from scipy.optimize import least_squares
here = Path(__file__).resolve().parent; at = json.loads((here / "build/places.json").read_text()); P = {k: np.array(v["p"]) for k, v in at.items()}
r = at["radio"]; P["antenna"] = np.array(r["p"]) + .93e-3 * (-11 * np.array(r["right"]) + 124 * np.array(r["up"]) - 1 * np.array(r["out"]))
ST = json.loads((here / "build/stand.json").read_text()); CROP = json.loads((here / "look/crops.json").read_text()); BIG = dict(front=(1120, 1904), portrait=(1140, 1632), side=(910, 1904)); P["skull"] = np.array(ST["front"]["middle"])      # the middle of his face, from outline.py
SIZE = dict(portrait=(1048, 1501), front=(962, 1635), side=(867, 1815))
def face_at(v): s, c = ST[v], CROP["face_" + v]; return ((c[0] + s["at"][0] / s["size"][0] * (c[1] - c[0])) * SIZE[v][0] / BIG[v][0], (c[2] + s["at"][1] / s["size"][1] * (c[3] - c[2])) * SIZE[v][1] / BIG[v][1])
SEEN = dict(portrait=dict(eyelet_right=(700, 849), eyelet_left=(778, 875), slider=(881, 1103), radio=(724, 1088), antenna=(612, 776), ring_chest=(959, 1147), buckle_chest=(952, 1380), skull=(543, 258)),
            front=dict(radio=(352, 966), antenna=(314, 760), slider=(522, 993), eyelet_right=(443, 757), eyelet_left=(563, 757), buckle_chest=(529, 1157), buckle_belt=(541, 1530), ring_chest=(669, 984), ring_left=(666, 1288), ring_right=(378, 1288), hook=(316, 1493), stop=(524, 1418), skull=(482, 382)),
            side=dict(ring_chest=(127, 1097), ring_left=(122, 1414), buckle_chest=(76, 1274), buckle_belt=(126, 1681), radio=(118, 1062), antenna=(192, 868), skull=(380, 416)))
def axes(az, el, roll=0.0): a, e, o = np.radians(az), np.radians(el), np.radians(roll); d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); x = np.array([np.cos(a), 0, -np.sin(a)]); u = np.cross(d, x); return np.cos(o) * x + np.sin(o) * u, np.cos(o) * u - np.sin(o) * x, d
def shoot(q, X, size, z0=.05):
    """az, el (degrees), what it looks at (x, y), distance, opening upright (degrees), roll (degrees)"""
    az, el, ax, ay, d, fov, roll = q; x, u, n = axes(az, el, roll); m = np.array([ax, ay, z0]); c = m + n * d; v = X - c; depth = -(v @ n); f = size[1] / 2 / np.tan(np.radians(fov / 2)); return np.stack([size[0] / 2 + f * (v @ x) / depth, size[1] / 2 - f * (v @ u) / depth], 1), depth / f
for v_ in SEEN: SEEN[v_]["skull"] = face_at(v_)
START = dict(portrait=[-46, 3, -.07, 1.545, 2.4, 14, 0], front=[-8, 0, .0, 1.48, 6, 9, 0], side=[88, 0, .0, 1.48, 6, 9, 0])
if __name__ == "__main__":
    cams = {}
    for k, seen in SEEN.items():
        n = list(seen); X = np.array([P[i] for i in n]); want = np.array([seen[i] for i in n], float); s = np.array(START[k]); loose = np.array([.10, 2.0, 5., 5., 2., 1.0, 2.0]) if k == "portrait" else np.array([.03, .06, 5., 5., .06, .3, .06]) if k != "side" else np.array([.05, .3, 5., 5., .06, .3, .3])      # a light pull toward a sensible camera: distance and lens cannot be told apart from few points
        res = least_squares(lambda q: np.r_[((shoot(q, X, SIZE[k])[0] - want) / 6).ravel(), (q - s) * loose], s, loss="soft_l1"); got, mm = shoot(res.x, X, SIZE[k]); miss = (got - want) * mm[:, None] * 1000; print(f"{k}: camera from {res.x[0]:.1f} degrees, {res.x[1]:.1f} up, {res.x[4]:.2f} m away, lens {res.x[5]:.1f} degrees, leaning {res.x[6]:.1f}; parts miss their place by {np.linalg.norm(miss, axis=1).mean():.1f} mm on average"); print("   ", {i: f"{a:+.0f} right {-b:+.0f} up" for i, (a, b) in zip(n, miss)}); az, el, ax, ay, d, fov, roll = res.x; cams[k] = dict(roll=round(roll, 2), az=round(az, 2), el=round(el, 2), at=[round(ax, 4), round(ay, 4), .05], d=round(d, 3), fov=round(fov, 3))
    if "write" in sys.argv: (here / "build/cams.json").write_text(json.dumps(cams, indent=1))

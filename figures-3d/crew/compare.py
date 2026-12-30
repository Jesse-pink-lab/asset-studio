"""The owner's three views beside ours: same camera, same pose, same light. usage: compare.py OUT.jpg [views: abc] [soft]
The owner's side is the picture Astra redrew sharp (crew/lay.py: laid over the 518 pixels wide original, half of all places lie within a tenth of its pixels); with "soft" the original itself, enlarged."""
import sys, json, subprocess; from pathlib import Path; import numpy as np, cv2
from scipy.spatial.transform import Rotation as Ro
here = Path(__file__).resolve().parent
arms = dict(armL=[-3, 0, -23], armR=[-3, 0, 23], foreL=[-16, 0, 2], foreR=[-16, 0, -2], clavL=[0, 0, -4], clavR=[0, 0, 4], handL=[0, 0, 4], handR=[0, 0, -4])
soft = {}      # the small smile he rests with
REST_FACE = dict(squint=.08, down=-.02, jaw=-.20, smileL=.10, smileR=.09)      # REST in play/src/man.js; the solved smile counts from the bare head
grin = json.loads((here / "build/grin.json").read_text()) if (here / "build/grin.json").exists() else {}
grin.update(down=0, squint=.34, smileL=.58, smileR=.56, browL=.075, browR=.075)      # as GRIN in play/src/life.js
grin = {k: grin.get(k, 0) - REST_FACE.get(k, 0) for k in {**grin, **REST_FACE}}
C = json.loads((here / "build/cams.json").read_text())      # the three cameras, solved from the places of buckles, rings, radio and eyelets (crew/camfit.py)
ST = json.loads((here / "build/stand.json").read_text())      # how his head stands to the camera in each picture (crew/outline.py)
def held(view):
    """Turns of neck and head bone, so that the head stands to our camera as it does in the picture, and in the same place of it."""
    import camfit; from scipy.optimize import least_squares; sys.path[:0] = [str(here.parent / "art")]; import man, body; d, s = man.load(); J = d["J64"] * s; jn, jh = J[body.ji["neck"]], J[body.ji["head"]]; c, t = C[view], ST[view]; x, u, n = camfit.axes(c["az"], c["el"], c.get("roll", 0)); cam = np.stack([x, u, n], 1); eye = np.array(c["at"]) + n * c["d"]; mid, size = np.array(t["middle"]), camfit.SIZE[view]; f = size[1] / 2 / np.tan(np.radians(c["fov"] / 2)); goal = camfit.face_at(view)
    aim = lambda v: Ro.align_vectors([v / np.linalg.norm(v)], [[0, 0, -1.]])[0].as_matrix(); line = lambda p: cam.T @ (p - eye); turn = aim(np.array(t["place"])).T @ np.array(t["turn"])      # seen along the line to his face
    def place(q): N = Ro.from_euler("XYZ", [q[0], 0, q[1]], degrees=True); h = jn + N.apply(jh - jn); m = h + mid - jh; W = cam @ aim(line(m)) @ turn; m = h + W @ (mid - jh); return N, W, m
    def miss(q): v = line(place(q)[2]); return [(size[0] / 2 - f * v[0] / v[2] - goal[0]) / 6, (size[1] / 2 + f * v[1] / v[2] - goal[1]) / 6, q[0] * .02, q[1] * .02]
    q = least_squares(miss, [0, 0], bounds=(-16, 16)).x; N, W, _ = place(q); return dict(neck=[round(float(q[0]), 2), 0, round(float(q[1]), 2)], head=(N.inv() * Ro.from_matrix(W)).as_euler("XYZ", degrees=True).round(2).tolist())
light = lambda k: round(C[k]["az"] - C["front"]["az"], 1)      # the sun stands behind his shoulder in every one of the three, so it turns with the camera
V = dict(a=dict(gaze=True, **C["portrait"], light=light("portrait"), face=grin, pose={**arms, **held("portrait"), "armR": [6, 0, 20]}, ref=("true_portrait.png", "a_close.png")), b=dict(gaze=True, **C["front"], face=soft, pose={**arms, **held("front")}, ref=("true_front.png", "b_front.png")), c=dict(**C["side"], light=light("side"), face=soft, pose={**arms, **held("side")}, ref=("sharp_side.png", "c_side.png")))
SIZE = dict(a=(1140, 1632), b=(1120, 1904), c=(910, 1904))
if __name__ == "__main__":
    want = sys.argv[2] if len(sys.argv) > 2 else "abc"; old = "soft" in sys.argv; tiles = []
    for k in want:
        w, h = SIZE[k]; s = 1000 / h; W, Hh = round(w * s), 1000; v = {**V[k], "film": True}; ref = v.pop("ref"); f = here / "build/_cmp.json"; o = here / f"build/_cmp_{k}.png"; f.write_text(json.dumps(dict(models=[dict(man=True)], views=[v], w=W, h=Hh, files=[str(o)]))); subprocess.run(["node", "tools/look.mjs", str(here / "look/_c.jpg"), str(f)], cwd=here / "play", check=True, capture_output=True); r = cv2.resize(cv2.imread(str(here / ("look" if old else "refs") / ref[old])), (W, Hh), interpolation=cv2.INTER_AREA); tiles += [r, cv2.imread(str(o))]
    cv2.imwrite(sys.argv[1], np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 92]); print(np.hstack(tiles).shape)

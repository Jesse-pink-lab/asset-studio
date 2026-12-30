"""Every way a villager holds something, by name. grips.get(rig, "lute_neck_1") gives a solved Grasp (see grasp.py)."""
import numpy as np
from grasp import Grasp, rod, oval, sphere, box, cup, union, moved, guess, handle
HANDLES = dict(hammer=(.0165, .0135), axe=(.018, .0135), broom=(.0130, .0130), hoe=(.0150, .0150), rod=(.0150, .0150), crook=(.0155, .0155), scythe=(.0140, .0140), crank=(.0165, .0165), pole=(.024, .024), rope=(.013, .013))
QUILL = ((-.001, -.002, .0088), (-.34, -.24, .91))      # where the quill's tip meets the strings, and the way its feather points
def lute_shape():
    """Neck, soundboard and bowl of the little lute."""
    neck = union(rod(.0125, (.006, .145, -.0095), (.0045, .375, -.0085)), rod(.0125, (-.006, .145, -.0095), (-.0045, .375, -.0085)), box((.0185, .116, .0035), (0, .26, -.0005)))
    body = union(moved(oval(.098, .075, -.012, .012), np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]), (0, -.025, -.012)), rod(.055, (0, -.045, -.045), (0, .02, -.04)), rod(.028, (0, .10, -.028), (0, .13, -.022))); return neck, body
MORE = {}      # grips defined elsewhere: MORE["ladle"] = function(rig, side, name) returning a solved Grasp
def solve(rig, name):
    k = name.split("_"); side = k[-1] if k[-1] in "LR" else "R"
    if k[0] in MORE: return MORE[k[0]](rig, side, name)
    if k[0] in HANDLES:
        g = Grasp(rig, side); a, b = HANDLES[k[0]]; R, t = handle(g, tilt=dict(hammer=.34, rod=.40, axe=.2).get(k[0], 0.0)); e = 1 if side == "L" else -1      # the thumb closes over the forefinger instead of lying along the handle
        return g.fit(oval(a, b), touch=("index", "middle", "ring", "pinky"), at=dict(thumb=(.003 * e, .046, b + .0135)), near=.004, start=(R, t), keep=(.02, .30), palm=.0015, name=name, relax=.12, snug=("index", "middle", "ring", "pinky"))
    if k[0] == "tongs":
        # Two reins side by side, squeezed together. They stand at 64 degrees to the jaws; "flat" and "tall" are the two ends of a quarter turn of the bar,
        # of which the reins roll 40 degrees inside the easing hand.
        g = Grasp(rig, side); R, t = handle(g); Q = np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]); Y = lambda d: np.array([[np.cos(np.radians(d)), 0, np.sin(np.radians(d))], [0, 1, 0], [-np.sin(np.radians(d)), 0, np.cos(np.radians(d))]]); a = Y(dict(flat=50, tall=78).get(k[1], 64)); reins = moved(union(rod(.0052, (0, -.2, .0128), (0, .3, .0095)), rod(.0052, (0, -.2, -.0128), (0, .3, -.0095)), box((.004, .2, .012), (0, 0, 0))), Y(64)); return g.fit(reins, start=(a @ Q @ R, a @ Q @ t), keep=(.02, .16), name=name, relax=.4)
    if k[0] == "bail":
        # A basket or bucket handle, running left to right, hung in the curled fingers.
        g = Grasp(rig, side); R, t = handle(g); e = 1 if side == "L" else -1; Q = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]).T; d = Q @ R @ g.fwd; a = np.arctan2(d[2], -d[1]); c_, s_ = np.cos(a), np.sin(a); Q = np.array([[1, 0, 0], [0, c_, s_], [0, -s_, c_]]) @ Q; return g.fit(rod(.0125, (-.06, 0, 0), (.06, 0, 0)), start=(Q @ R, Q @ t), keep=(.03, .5), name=name)
    if k[0] == "apple":
        # Thumb against three fingers round the fruit's middle. The stalk (+Y) is up; the hand comes from above and behind (-Z), as over a counter.
        g = Grasp(rig, side); e = 1 if side == "L" else -1; r = .0325; c = (g.pad[0] * .5 + (g.pad[1] + g.pad[2]) * .25) * g.S; R, t = guess(g, c, g.palm, (0, -.62, .78), (0, -.78, -.62)); on = lambda x, y, z: tuple(np.array([-x * e, y, z]) / np.linalg.norm([x, y, z]) * r)
        return g.fit(sphere(r), touch=("thumb", "index", "middle", "ring"), at=dict(thumb=on(.62, -.15, -.72), index=on(.42, -.12, .9), middle=on(-.18, -.15, .97), ring=on(-.72, -.12, .68)), near=.006, start=(R, t), like=([(44, 46, 26), (42, 50, 28), (46, 54, 30), (50, 56, 32)], (20, -30, 20, 26, 14, .6)), keep=(.03, .5), name=name, facing=.7, relax=.5)
    if k[0] == "mug":
        # Hand round the side of a mug, thumb on the near side; origin in the middle of the mug.
        g = Grasp(rig, side); e = 1 if side == "L" else -1; R, t = guess(g, g.J[7] * .62 * g.S, g.palm, (.55 * -e, .05, .83), (-.8 * e, 0, -.55), (.052 * e, .0, -.018)); return g.fit(moved(cup(.0405, .124), t=(0, -.062, 0)), start=(R, t), like="wide", keep=(.05, .5), palm=.004, name=name, relax=.4)
    if k[:2] == ["lute", "neck"]:
        # Left hand: thumb behind the neck, fingertips straight down on the strings. Strings are 4, highest X lowest pitch.
        chord = {"1": dict(index=(.004, .322), middle=(-.004, .296), ring=(.0112, .272)), "2": dict(index=(-.004, .322), middle=(.0112, .296), ring=(.004, .296)), "3": dict(index=(.0112, .268), middle=(.004, .244), ring=(-.004, .222)), "0": dict()}[k[2]]
        g = Grasp(rig, "L"); neck, body = lute_shape(); c = (g.pad[0] + g.pad[1] + g.pad[2]) / 3 * g.S; R, t = guess(g, c, g.palm, (-.80, .12, .52), (-.45, 0, -.89), (0, .30 - (.052 if k[2] == "3" else 0.0), .002)); at = {d: (x, y, .0085) for d, (x, y) in chord.items()}; low = -.052 if k[2] == "3" else 0.0; at["thumb"] = (.002, .306 + low, -.0215); return g.fit(union(neck, body), touch=("thumb",), at=at, tips=("index", "middle", "ring"), start=(R, t), like=([(36, 58, 36), (32, 56, 36), (34, 60, 36), (28, 52, 32)], (24, -30, 10, 14, 4, .7)), keep=(.05, .45), spread=1.5, name=name, relax=.5)
    if k[:2] == ["lute", "pluck"]:
        # Right hand over the strings, wrist arched; "in" has the fingers on their strings, "out" just after they let go, curled away.
        g = Grasp(rig, "R"); neck, body = lute_shape(); out = k[2] == "out"; c = (g.pad[0] + g.pad[1] + g.pad[2]) / 3 * g.S; R, t = guess(g, c, g.palm, (.62, .70, -.34), (.20, .1, -.97), (0, -.005, .012)); at = dict(thumb=(-.0125, .012, .009), index=(-.004, -.012, .009), middle=(.0045, -.016, .009), ring=(.0125, -.018, .0095)); return g.fit(union(neck, body), touch=(), at=at, tips=("thumb", "index", "middle", "ring"), start=(R, t), like=([(34, 40, 22), (36, 42, 24), (38, 42, 24), (40, 40, 22)], (12, -18, 6, 10, 8, .4)), keep=(.05, .45), name=name, relax=.5)
    if k[:2] == ["lute", "quill"]:
        # Right hand with a quill between thumb and two fingers, its tip on the strings; the other fingers curl loosely above the soundboard.
        g = Grasp(rig, "R"); neck, body = lute_shape(); a = np.array(QUILL[1]) / np.linalg.norm(QUILL[1]); C = np.array(QUILL[0]) + a * .030; n = np.array([-.33, .94, 0]); n = n - a * (n @ a); n /= np.linalg.norm(n); side_ = np.cross(a, n); c = (g.pad[0] * .5 + g.pad[1] * .3 + g.pad[2] * .2) * g.S; R, t = guess(g, c, g.palm, (.60, .66, -.45), (.25, .1, -.96), C)
        return g.fit(union(neck, body, rod(.0016, tuple(C - a * .03), tuple(C + a * .09))), touch=("thumb", "index"), at=dict(thumb=tuple(C + n * .0022), index=tuple(C - n * .0022 - side_ * .001), middle=tuple(C - n * .0035 - a * .007 + side_ * .006)), near=.002, start=(R, t), like=([(36, 46, 26), (40, 50, 28), (34, 44, 26), (30, 40, 24)], (18, -24, 14, 20, 12, .5)), keep=(.05, .5), name=name, facing=.5, relax=.5)
    raise KeyError(name)
_got = {}
def get(rig, name, say=False):
    """Solved once per villager and kept in art/build/grips."""
    import pickle, hashlib, inspect
    from rig import root
    import grasp
    own = inspect.getsource(MORE[name.split("_")[0]]) if name.split("_")[0] in MORE else ""      # a grip defined elsewhere is solved again when its recipe changes
    key = (rig.name, name); code = hashlib.md5((own + inspect.getsource(solve) + inspect.getsource(grasp.Grasp.fit) + inspect.getsource(lute_shape) + repr(HANDLES)).encode()).hexdigest()[:8]; f = root / "build/grips" / f"{rig.name}@{name}.{code}.pkl"
    if key not in _got and f.exists(): _got[key] = pickle.loads(f.read_bytes())
    if key not in _got: g = solve(rig, name); g.shape = None; g.rig_name = rig.name; f.parent.mkdir(parents=True, exist_ok=True); g.x = {k: np.asarray(v) for k, v in g.x.items()}; r_ = g.rig; g.rig = None; f.write_bytes(pickle.dumps(g)); g.rig = r_; _got[key] = g
    g = _got[key]; g.rig = rig
    if say: print(f"   {rig.name} {name}: deepest skin {g.deep:.1f} mm, pads off by {g.gaps} mm, fingers {np.asarray(g.x['f']).round().astype(int).tolist()}")
    return g
if __name__ == "__main__":
    # Look at grips: python art/motion/grips.py OUT NAME@GRIP ...
    import sys
    from rig import Rig
    from grasp import show, tool_mesh
    import jobs_tools
    VIEW = dict(quill=("lute", (0, 0, 0, .7)), hammer=("hammer", (0, .02, 0, .8)), axe=("axe", (0, .02, 0, .8)), broom=("broom", (0, .02, 0, .8)), rod=("rod", (0, .02, 0, .8)), tongs=("tongs", (0, .02, 0, .8)), scythe=("scythe", (0, .02, 0, .8)), hoe=("hoe", (0, .02, 0, .8)), bail=("basket", (0, -.03, 0, .9)), apple=("apple", (0, 0, 0, .6)), mug=("mug", (0, 0, 0, .8)), lute=("lute", (0, .3, 0, .8)), logtop3=("log", (0, .10, 0, .7))); cells = []
    for a in sys.argv[2:]:
        n, k = a.split("@"); g = get(Rig(n), k, True); t, (x, y, z, d) = VIEW[k.split("_")[0]]; y = 0 if "pluck" in k else y; [cells.append(([g], tool_mesh(t), (az, el, d, x, y, z, 24))) for az, el in ((35, 15), (-60, 10), (160, 10))]
    print(show(cells, sys.argv[1], (330, 330)))

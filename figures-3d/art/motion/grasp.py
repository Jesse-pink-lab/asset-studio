"""Works out how a hand takes hold of a thing: where the hand sits on it and how far every finger closes.

The thing is given by its distance field (how far a point is from its surface, negative inside) in its own frame, plus which finger pads
must touch it and where. The solver moves the real skin of this villager's hand: pads end on the surface and face it, no skin goes in deeper
than flesh gives (1.5 mm), joints stay in their human range, and what is left over stays as relaxed as the resting hand.

    g = Grasp(rig, "R").fit(sphere(.033), touch=("thumb", "index", "middle"), start=(R, t))
    g.R, g.t     the hand bone's place in the thing's frame          g.fingers   {bone: local rotation} for fingers.put / write
All lengths given to this file are real metres; the figure's scale is taken care of here.
"""
import numpy as np, jax, jax.numpy as jnp
from rig import IX, FW, FING, NAMES
from fingers import POSES
import body as gb
from pathlib import Path

# ---- Shapes, as functions of points [n, 3] in metres ----------------------------------------------------------------------
def rod(r, a=(0, -1, 0), b=(0, 1, 0)):
    a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32); d = b - a
    return lambda p: jnp.linalg.norm(p - a - jnp.clip((p - a) @ d / (d @ d), 0, 1)[:, None] * d + 1e-9, axis=-1) - r
def oval(rx, rz, y0=-1.0, y1=1.0):
    """A handle along Y, rx by rz across."""
    def f(p): q = jnp.stack([p[:, 0] / rx, p[:, 2] / rz], -1); k = jnp.linalg.norm(q + 1e-9, axis=-1); side = (k - 1) * min(rx, rz); end = jnp.maximum(p[:, 1] - y1, y0 - p[:, 1]); return jnp.maximum(side, end)
    return f
def sphere(r, c=(0, 0, 0)): c = jnp.asarray(c, jnp.float32); return lambda p: jnp.linalg.norm(p - c + 1e-9, axis=-1) - r
def box(half, c=(0, 0, 0), r=0.0):
    h, c = jnp.asarray(half, jnp.float32) - r, jnp.asarray(c, jnp.float32)
    def f(p): q = jnp.abs(p - c) - h; return jnp.linalg.norm(jnp.maximum(q, 0) + 1e-9, axis=-1) + jnp.minimum(jnp.max(q, -1), 0) - r
    return f
def cup(r, h):
    """A mug standing on y = 0 ... h, closed."""
    def f(p): k = jnp.linalg.norm(p[:, [0, 2]] + 1e-9, axis=-1) - r; e = jnp.maximum(p[:, 1] - h, -p[:, 1]); return jnp.minimum(jnp.maximum(k, e), 0) + jnp.linalg.norm(jnp.maximum(jnp.stack([k, e], -1), 0) + 1e-9, axis=-1)
    return f
def union(*fs): return lambda p: jnp.min(jnp.stack([f(p) for f in fs]), 0)
def moved(f, R=np.eye(3), t=(0, 0, 0)): R, t = jnp.asarray(R, jnp.float32), jnp.asarray(t, jnp.float32); return lambda p: f((p - t) @ R)

def spin(ax, a):
    K = jnp.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); return jnp.eye(3) + jnp.sin(a) * K + (1 - jnp.cos(a)) * K @ K
def expm(v): a = jnp.sqrt(jnp.sum(v * v) + 1e-12); return spin(v / a, a)
nrm = lambda v: v / np.linalg.norm(v)
# Most each joint bends, degrees: knuckle, middle, tip, sideways.
LOW, HIGH = np.array([-12, 0, 0, -14.]), np.array([88, 105, 68, 14.])
class Grasp:
    cache = {}
    def __init__(s, rig, side):
        s.rig, s.side, s.S = rig, side, rig.scale; e = 1 if side == "L" else -1; s.bones = ["hand" + side] + [f"{f}{q}{side}" for f in FING for q in (1, 2, 3)]; ix = [IX[b] for b in s.bones]; o = rig.J[ix[0]]; J = rig.J[ix] - o; s.J = J; W = FW[:, ix]; near = W.sum(1) > .75; V = rig.V[near] - o; W = W[near] / W[near].sum(1, keepdims=True); s.near = near
        across = nrm(J[4] - J[13]); fwd = nrm(J[7]); palm = np.cross(across, fwd); palm = nrm(palm * np.sign(palm @ [-e, 0, 0])); ax = nrm(across * np.sign(np.cross(across, fwd) @ palm)); s.fwd, s.palm, s.ax, s.across = fwd, palm, ax, across
        s.tip, s.pad, s.out, s.flex = [], [], [], []
        for k, f in enumerate(FING):
            i = 1 + 3 * k; d = nrm(J[i + 2] - J[i + 1]); mine = W[:, i + 2] > .7; q = (V[mine] - J[i + 2]) @ d; L = q.max(); tip = J[i + 2] + d * L; mid = np.abs(q - .62 * L) < .22 * L; c = V[mine][mid] - J[i + 2]; c = c - np.outer(c @ d, d); c = c - c.mean(0)
            if f == "thumb": w, u = np.linalg.eigh(c.T @ c); n = u[:, 1] if abs(u[:, 0] @ d) > .5 else u[:, 0]; n = nrm(n - d * (n @ d)); n = n * np.sign(n @ (J[4] - J[i + 2])); a = nrm(np.cross(d, n))
            else: a = ax; n = nrm(np.cross(a, d)); n = n * np.sign(n @ palm)
            m = V[mine]; z = m - J[i + 2]; j = np.argmax((z @ n) - np.abs((z @ d) - .66 * L) * .8 - np.abs(z @ np.cross(d, n)) * .8); s.tip.append(tip); s.pad.append(m[j]); s.out.append(n); s.flex.append(a)
        s.mid = []      # the palm side of every middle joint: in a real fist it lies on the handle as well
        for k, f in enumerate(FING): i = 1 + 3 * k; d = nrm(J[i + 2] - J[i + 1]); L = np.linalg.norm(J[i + 2] - J[i + 1]); mine = W[:, i + 1] > .7; z = V[mine] - J[i + 1]; n = s.out[k] - d * (s.out[k] @ d); n = nrm(n); s.mid.append(V[mine][np.argmax((z @ n) - np.abs((z @ d) - .5 * L) * .8 - np.abs(z @ np.cross(d, n)) * .8)])
        s.mid = np.array(s.mid); s.tip, s.pad, s.out, s.flex = map(np.array, (s.tip, s.pad, s.out, s.flex)); s.rest = np.array(gb.SOFT, float)
        # Skin points spread evenly over the hand, thickest where it touches things.
        rng = np.random.default_rng(1); keep = [int(rng.integers(len(V)))]; d2 = ((V - V[keep[0]]) ** 2).sum(1)
        for _ in range(420): i = int(d2.argmax()); keep.append(i); d2 = np.minimum(d2, ((V - V[i]) ** 2).sum(1))
        s.PV, s.PW = jnp.asarray(V[keep], jnp.float32), jnp.asarray(W[keep], jnp.float32); s.V, s.W = V, W
    def pose(s, x):
        """Rotations and joints of the 16 hand bones in the hand's own frame, from finger angles x["f"] [4, 4] degrees and thumb x["t"] [5]."""
        J = jnp.asarray(s.J, jnp.float32); R, P = [jnp.eye(3)], [J[0]]; D = jnp.pi / 180; ax, palm = jnp.asarray(s.ax, jnp.float32), jnp.asarray(s.palm, jnp.float32); ta = jnp.asarray(s.flex[0], jnp.float32)
        for k in range(5):
            i = 1 + 3 * k; r = R[0]; p = P[0]
            for q in range(3):
                j = i + q; b = j - 1 if q else 0
                if k == 0: L = expm(x["t"][:3]) if q == 0 else spin(ta, x["t"][2 + q] * D)
                else: L = spin(ax, (x["f"][k - 1, q] - s.rest[k - 1][q]) * D); L = spin(palm, x["f"][k - 1, 3] * D) @ L if q == 0 else L
                P.append(P[b] + R[b] @ (J[j] - J[b])); R.append(R[b] @ L)
        return jnp.stack(R), jnp.stack(P)
    def points(s, x, V, W): R, P = s.pose(x); M = jnp.einsum("vb,bij->vij", W, R); o = P - jnp.einsum("bij,bj->bi", R, jnp.asarray(s.J, jnp.float32)); return jnp.einsum("vij,vj->vi", M, V) + W @ o
    def fit(s, shape, touch=("thumb", "index", "middle", "ring", "pinky"), at=None, press=None, start=None, like=None, keep=(.05, .35), tips=(), spread=1.0, steps=900, lr=.05, facing=.6, palm=None, name=None, say=False, relax=1.0, near=.0015, snug=(), together=None):
        """touch: digits whose pads rest on the surface. at: {digit: place in the thing's frame, metres} for pads that must meet a spot (digits in
        `tips` use the very fingertip). start: (R, t) first guess of the hand in the thing's frame. like: finger pose to stay close to. keep: how
        firmly the hand stays at the first guess (metres, radians). snug: digits whose middle joints rest on it too, so that the hand closes right round. together: how far apart neighbouring fingers may stand at tip and middle joint, metres; a fist without it left a finger's breadth of air between them. palm: a depth in metres to which the palm itself is pressed on the thing."""
        S = s.S; R0, t0 = start; R0, t0 = jnp.asarray(R0, jnp.float32), jnp.asarray(np.asarray(t0, float), jnp.float32); like = POSES[like or "fist"] if isinstance(like, (str, type(None))) else like; f0 = np.zeros((4, 4)); f0[:, :3] = like[0]; tm = s.thumb(like[1]); at = at or {}
        x = dict(r=jnp.zeros(3), p=jnp.zeros(3), f=jnp.asarray(f0, jnp.float32), t=jnp.asarray(tm, jnp.float32)); pads, outs, tipv, flex = (jnp.asarray(a, jnp.float32) for a in (s.pad, s.out, s.tip, s.flex)); ti = [FING.index(d) for d in touch]; lo, hi = jnp.asarray(LOW, jnp.float32), jnp.asarray(HIGH, jnp.float32); grad = jax.vmap(jax.grad(lambda p: shape(p[None])[0])); like_f, like_t = x["f"], x["t"]; pcs = jnp.asarray(s.palm_points(), jnp.float32)
        def place(x): return R0 @ expm(x["r"]), t0 + x["p"]
        def loss(x):
            Rh, th = place(x); R, P = s.pose(x); w = lambda v: v * S @ Rh.T + th; J = jnp.asarray(s.J, jnp.float32); end = lambda k, v: P[3 + 3 * k] + R[3 + 3 * k] @ (v - J[3 + 3 * k]); o = 0.0
            for k in ti:
                q = w(end(k, pads[k])[None]); n = grad(q)[0]; face = Rh @ (R[3 + 3 * k] @ outs[k]); d = FING[k]; o += (shape(q)[0] + .0005) ** 2 / .0012 ** 2 + jnp.maximum(facing + n @ face, 0) ** 2 / .3 ** 2 * 2
                if d not in at: continue
            for d in snug: k = FING.index(d); o += (shape(w((P[2 + 3 * k] + R[2 + 3 * k] @ (jnp.asarray(s.mid[k], jnp.float32) - J[2 + 3 * k]))[None]))[0] + .0005) ** 2 / .0016 ** 2
            if together is not None:
                tips_, mids = (jnp.concatenate([w(e[None]) for e in E]) for E in ([end(k, pads[k]) for k in range(1, 5)], [P[2 + 3 * k] + R[2 + 3 * k] @ (jnp.asarray(s.mid[k], jnp.float32) - J[2 + 3 * k]) for k in range(1, 5)])); o += sum(jnp.sum(jnp.maximum(jnp.linalg.norm(q[1:] - q[:-1] + 1e-9, axis=1) - together, 0) ** 2) for q in (tips_, mids)) / .003 ** 2
            for d, spot in at.items(): k = FING.index(d); q = w(end(k, (.55 * tipv[k] + .45 * pads[k]) if d in tips else pads[k])[None])[0]; o += jnp.sum((q - jnp.asarray(spot, jnp.float32)) ** 2) / near ** 2
            sk = w(s.points(x, s.PV, s.PW)); o += jnp.sum(jnp.maximum(-shape(sk) - .0015, 0) ** 2) / .0012 ** 2
            if palm is not None: q = w(pcs); d = shape(q); o += jnp.mean((d - palm) ** 2) / .004 ** 2
            f, t = x["f"], x["t"]; o += jnp.sum((jnp.maximum(lo - f, 0) + jnp.maximum(f - hi, 0)) ** 2) / 2.0 ** 2 + jnp.sum((f - like_f)[:, :3] ** 2) / 30 ** 2 * relax + jnp.sum((f[:, 2] - .62 * f[:, 1]) ** 2) / 14 ** 2 + jnp.sum(f[:, 3] ** 2) / (7 * spread) ** 2 + jnp.sum((f[1:, :2] - f[:-1, :2]) ** 2) / 26 ** 2 * relax
            o += jnp.sum((t[:3] - like_t[:3]) ** 2) / .45 ** 2 * relax + jnp.sum(jnp.maximum(-8 - t[3:], 0) ** 2 + jnp.maximum(t[3:] - 75, 0) ** 2) / 4 ** 2 + jnp.sum((t[3:] - like_t[3:]) ** 2) / 35 ** 2 * relax
            return o + jnp.sum(x["p"] ** 2) / keep[0] ** 2 + jnp.sum(x["r"] ** 2) / keep[1] ** 2
        rate = dict(r=.12, p=.012, f=14.0, t=jnp.array([.12, .12, .12, 14, 14]))
        @jax.jit
        def go(c, i): x, m, u = c; f, g = jax.value_and_grad(loss)(x); g = jax.tree_util.tree_map(lambda a: jnp.nan_to_num(a), g); m = jax.tree_util.tree_map(lambda a, b: .9 * a + .1 * b, m, g); u = jax.tree_util.tree_map(lambda a, b: .99 * a + .01 * b * b, u, g); r = lr * jnp.minimum(1, i / 20) * (.5 + .5 * jnp.cos(jnp.pi * i / steps)) + .001; x = {k: x[k] - r * rate[k] * (m[k] / (1 - .9 ** (i + 1))) / (jnp.sqrt(u[k] / (1 - .99 ** (i + 1))) + 1e-8) for k in x}; return (x, m, u), f
        z = jax.tree_util.tree_map(jnp.zeros_like, x); (x, _, _), h = jax.lax.scan(go, (x, z, z), jnp.arange(steps, dtype=jnp.float32)); Rh, th = place(x); s.x, s.R, s.t, s.cost = x, np.asarray(Rh, float), np.asarray(th, float), float(h[-1]); s.fingers = s.locals(x); s.shape = shape
        q = np.asarray(s.points(x, jnp.asarray(s.V, jnp.float32), jnp.asarray(s.W, jnp.float32))) * S @ s.R.T + s.t; d = np.asarray(shape(jnp.asarray(q, jnp.float32))); s.deep = float(-d.min() * 1000); s.gaps = {f: round(float(abs(np.asarray(shape(jnp.asarray((lambda v: v * S @ s.R.T + s.t)(np.asarray(s.end(x, k)))[None], jnp.float32)))[0]) * 1000), 1) for k, f in enumerate(FING) if f in touch}
        if say: print(f"   {name or 'grasp'} {s.side}: cost {s.cost:.2f}, deepest skin {s.deep:.1f} mm, pads off by {s.gaps} mm, fingers {np.asarray(x['f']).round().astype(int).tolist()}, thumb {np.asarray(x['t']).round(2).tolist()}")
        return s
    def end(s, x, k): R, P = s.pose(x); return P[3 + 3 * k] + R[3 + 3 * k] @ jnp.asarray(s.pad[k] - s.J[3 + 3 * k], jnp.float32)
    def palm_points(s):
        """Skin in the middle of the palm."""
        J = s.J; c = (J[4] + J[13]) / 2 * .72; m = s.W[:, 0] > .9; v = s.V[m]; r = v - c; side = r @ s.palm; d = np.linalg.norm(r - np.outer(side, s.palm), axis=1); i = np.argsort(d + (side < 0) * 1.0)[:14]; return v[i]
    def thumb(s, deg):
        """Turns the older thumb description into (rotation vector of its root, bends) by matching where it puts the thumb."""
        from fingers import local
        L = local(s.rig, s.side, (gb.SOFT, deg)); from scipy.spatial.transform import Rotation as Rr
        return np.r_[Rr.from_matrix(L["thumb1" + s.side]).as_rotvec(), [np.degrees(Rr.from_matrix(L[f"thumb{q}{s.side}"]).as_rotvec() @ s.flex[0]) for q in (2, 3)]]
    def locals(s, x):
        R, _ = s.pose(x); R = np.asarray(R, float); out = {}
        for k, f in enumerate(FING):
            for q in range(3): j = 1 + 3 * k + q; b = j - 1 if q else 0; out[f"{f}{q + 1}{s.side}"] = R[b].T @ R[j]
        return out
    # The hand's place seen from the thing, in the figure's rest units, and the thing's place seen from the hand.
    def seat(s): return s.R, s.t / s.S
    def tool(s): return s.R.T, -s.R.T @ s.t / s.S
    def mesh(s):
        """Skin of the hand in the thing's frame, metres, for looking at."""
        q = np.asarray(s.points(s.x, jnp.asarray(s.V, jnp.float32), jnp.asarray(s.W, jnp.float32))) * s.S @ s.R.T + s.t; m = -np.ones(len(s.near), int); m[np.where(s.near)[0]] = np.arange(s.near.sum()); f = m[s.rig.tri]; return q, f[(f >= 0).all(1)]

def write(rig, L, fingers, when=None):
    """Puts solved fingers into a movement; `when` is a weight per frame from the fingers already there."""
    from scipy.spatial.transform import Rotation as Rr
    for n, M in fingers.items():
        i = IX[n]
        if when is None: L[:, i] = M
        else: v0 = Rr.from_matrix(L[:, i]); d = (v0.inv() * Rr.from_matrix(np.tile(M, (len(L), 1, 1)))).as_rotvec(); L[:, i] = (v0 * Rr.from_rotvec(d * np.asarray(when)[:, None])).as_matrix()
    return L
def guess(g, point, palm, along, over, onto=(0, 0, 0)):
    """First guess of a hand on a thing: its fingers point `along` and its palm looks `over` (thing's frame); the hand-frame place `point` (metres) sits at `onto`."""
    f = nrm(np.asarray(along, float)); p = np.asarray(over, float); p = nrm(p - f * (p @ f)); A = np.stack([f, p, np.cross(f, p)], 1); f, p = g.fwd, nrm(g.palm - g.fwd * (g.palm @ g.fwd)); B = np.stack([f, p, np.cross(f, p)], 1); R = A @ B.T; return R, np.asarray(onto, float) - R @ np.asarray(point, float)
def handle(g, slide=0.0, roll=0.0, tilt=0.0):
    """First guess for a closed fist round a handle along +Y."""
    from grip import fist
    R, t = fist(g.rig, g.side, slide, roll, tilt); return R.T, -R.T @ t * g.S
def tool_mesh(name, path="assets/models/hand.glb"):
    """A tool's own surface in metres with colours, from the baked models."""
    import json, struct
    from rig import root
    b = (root.parent / path).read_bytes(); n = struct.unpack("<I", b[12:16])[0]; G = json.loads(b[20:20 + n]); D = b[28 + n:]
    def acc(i):
        a = G["accessors"][i]; v = G["bufferViews"][a["bufferView"]]; c = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)[a["type"]]; t = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8, 5122: np.int16, 5120: np.int8}[a["componentType"]]; o = v.get("byteOffset", 0) + a.get("byteOffset", 0); st = v.get("byteStride", 0) or np.dtype(t).itemsize * c; raw = np.frombuffer(D, np.uint8, st * (a["count"] - 1) + np.dtype(t).itemsize * c, o); q = np.lib.stride_tricks.as_strided(raw, (a["count"], np.dtype(t).itemsize * c), (st, 1)).copy().view(t).reshape(a["count"], c).astype(float); return q / np.iinfo(t).max if a.get("normalized") else q
    par = {c: i for i, x in enumerate(G["nodes"]) for c in x.get("children", [])}; V, F, C, k = [], [], [], 0
    for i, x in enumerate(G["nodes"]):
        up, q = [], i
        while q is not None: up.append(G["nodes"][q].get("name", "")); q = par.get(q)
        if "mesh" not in x or name not in up: continue
        for p in G["meshes"][x["mesh"]]["primitives"]:
            v = acc(p["attributes"]["POSITION"]); f = acc(p["indices"]).reshape(-1, 3).astype(int); c = acc(p["attributes"]["COLOR_0"])[:, :3] if "COLOR_0" in p["attributes"] else np.full((len(v), 3), .5); s = np.array(x.get("scale", [1, 1, 1.0])); v = v * s + np.array(x.get("translation", [0, 0, 0.0])); V.append(v); F.append(f + k); C.append(c); k += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(C)
def show(cells, out, size=(420, 420)):
    """Pictures of grips side by side: cells = [(grasps, tool mesh, (azimuth, height angle, distance, x, y, z, fov)), ...]."""
    import subprocess
    from rig import root
    from PIL import Image
    ims = []
    for n, (gs, tool, view) in enumerate(cells):
        o = {}
        for i, g in enumerate(gs): v, f = g.mesh(); o[f"h{i}_v"], o[f"h{i}_f"], o[f"h{i}_c"] = v, f, np.tile((.62, .42, .32) if g.side == "R" else (.50, .46, .44), (len(v), 1))
        if tool is not None: o["t_v"], o["t_f"], o["t_c"] = tool[0], tool[1], np.clip(tool[2], .05, 1)
        np.savez(f"{out}_{n}.npz", **o); subprocess.run([r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe", "-b", "--factory-startup", "-P", "art/look.py", "--", f"{out}_{n}.npz", f"{out}_{n}.png", f"{size[0]}x{size[1]}", ",".join(map(str, view))], cwd=root.parent, capture_output=True); ims.append(Image.open(f"{out}_{n}.png").convert("RGB")); Path(f"{out}_{n}.npz").unlink(); Path(f"{out}_{n}.png").unlink()
    s = Image.new("RGB", (size[0] * len(ims), size[1])); [s.paste(im, (size[0] * i, 0)) for i, im in enumerate(ims)]; s.save(out + ".png"); return out + ".png"

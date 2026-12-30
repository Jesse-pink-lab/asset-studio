"""What each job asks of the body: where the tool must be and when, what it weighs, which recording it starts from.

Lengths are real metres on the ground of the village; the solver works in the figure's rest units, so everything is divided by the figure's scale S.
"""
import numpy as np, jax.numpy as jnp
from rig import IX, NAMES, SOLID, BODY
from bvh import Bvh, CMU, take
from solve import Problem, cycle, level, smooth_ref, set_arm, unit, hinge, skinpts, expm
import grips, grasp
from grip import fist
from fingers import put
from perform import file, carried
MASS = dict(miller=92, smith=88, farmer=68, carter=74, monk=86, woman=60, maid=57, goodwife=70, boy=28, girl=25)
def mass(rig):
    """Kilograms: from the list, or for somebody ordered from the factory from their height and build."""
    n = rig.name.rstrip("23")
    if n in MASS: return MASS[n]
    from cast import CAST, ORDERED
    o = ORDERED[rig.name]; c = CAST[rig.name]["shape"]; return o.get("mass", round((21.5 if o.get("cut") == "GOWN" else 22.5) * o["height"] ** 2 + 2.2 * c.get("belly", 0) + 1.4 * c.get("waist", 0), 1))
def base(rig, clip, t0, secs, fps=60, spine=1.0, turn=0.0, tilt=1.0, blend=0.5, cut=5.0, loop=True, speed=1.0):
    """A stretch of a recording on this figure, facing +Z over the origin, closed into a loop."""
    from rig import carry
    b = take(clip); T, n = round(secs * fps), round(blend * fps) if loop else 0; fr = ((t0 + np.arange(T + n) / fps * speed) / b.dt).astype(int); assert fr[-1] < b.n, f"{clip} is only {b.n * b.dt:.1f}s"; L, h = carry(rig, b, fr); L, h = level(L, h, spine, turn, tilt)
    if loop: L, h = cycle(L, h, n)
    return smooth_ref(L, h, fps, cut, loop)
def ease(t, a, b): x = np.clip((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def pulse(T, frames, wide=0): w = np.zeros(T); [w.__setitem__(slice(f - wide, f + wide + 1), 1) for f in frames]; return w
def J(x): return jnp.asarray(np.asarray(x, float), jnp.float32)
def plant(p, L, hip, stance=None, sides="LR", weight=1 / .006 ** 2, flat=True):
    """Feet stay where they stand (or where `stance` puts them: {side: (x, z, turn in degrees)})."""
    R0, P0 = p.rig.fk(L, hip); spots = []
    for k in sides:
        if flat: [p.add(1 / .04 ** 2, (lambda n_: lambda s: s.dir(n_, (1.0, 0, 0))[:, 1])(n + k)) for n in ("foot", "toe")]      # the whole sole, not only heel and toe: no foot rolls onto its edge
        for n, off in (("foot", (0, -.079, -.05)), ("toe", (0, -.016, .03))):
            i = IX[n + k]
            if stance and k in stance: x, z, a = stance[k]; c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); q = p.rig.J[i] + off - p.rig.J[IX["foot" + k]] * [1, 0, 1]; spot = np.array([x + q[0] * c + q[2] * s, 0, z - q[0] * s + q[2] * c])
            else: spot = np.median(P0[:, i] + np.einsum("tab,b->ta", R0[:, i], np.array(off)), 0); spot[1] = 0.0
            spots.append(spot[[0, 2]]); p.add(weight, (lambda n_, o_, x_: lambda s: s.at(n_, o_) - x_)(n + k, off, J(spot)))
    s = np.array(spots); return J(s.min(0) - .025), J(s.max(0) + .035), .03
def gaze(p, target, cone=24, weight=1 / .10 ** 2, when=None, highest=None):
    """Eyes on something: the head turns until it is within `cone` degrees; `target` is a place or a function of the state. `highest` keeps the chin
    down: the face never points more than so many degrees above the horizon, whatever the recording did."""
    if highest is not None: p.add(1 / .06 ** 2, lambda s: hinge(s.dir("head", (0, -.05, 1))[:, 1], np.sin(np.radians(highest))))
    f = target if callable(target) else (lambda s, q=J(target): q); p.add(weight, lambda s: hinge(np.cos(np.radians(cone)), jnp.sum(s.dir("head", (0, -.05, 1)) * unit(f(s) - s.at("head", (0, .07, .09))), -1)), when)
def upright(p, weight=1 / .25 ** 2, lean=0.0): p.add(weight, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - np.sin(np.radians(lean)))


def rx(d): return grasp_R([1, 0, 0], d)
def ry(d): return grasp_R([0, 1, 0], d)
def rz(d): return grasp_R([0, 0, 1], d)
def grasp_R(ax, d):
    from scipy.spatial.transform import Rotation as Rr
    return Rr.from_rotvec(np.asarray(ax, float) * np.radians(d)).as_matrix()
def bend(L, bone, ax, deg):
    """Adds a small turn to one bone, `deg` per frame: breathing, nodding, swaying."""
    from scipy.spatial.transform import Rotation as Rr
    i = IX[bone]; L[:, i] = L[:, i] @ Rr.from_rotvec(np.asarray(ax, float)[None] * np.radians(np.broadcast_to(deg, len(L)))[:, None]).as_matrix(); return L
def breathe(L, fps, breaths, deep=1.0):
    """So many whole breaths in the loop: chest and collarbones rise together, the neck evens it out."""
    t = np.arange(len(L)) / len(L) * 2 * np.pi * breaths; w = (np.sin(t) + .25 * np.sin(2 * t - .6)) * deep; bend(L, "chest2", (1, 0, 0), -.9 * w); bend(L, "neck", (1, 0, 0), .8 * w); bend(L, "clavL", (0, 0, 1), .9 * w); bend(L, "clavR", (0, 0, 1), -.9 * w); return L
def seat(rig, L, hip, y, x=0.0, z=0.0, squash=.014):
    """Sets the figure down on a seat `y` metres high, with the pelvis over (x, z): bends the thighs level, finds the body's own underside and lets it
    sink in a little. The legs then reach for wherever `plant` puts the feet."""
    from rig import FW
    S = rig.scale; L, hip = L.copy(), hip.copy(); M = L[:1].copy()
    for k in "LR": t, h = IX["thigh" + k], IX["shin" + k]; d = rig.J[h] - rig.J[t]; d /= np.linalg.norm(d); Rw = L[0, 0]; M[0, t] = Rw.T @ turn_to(d, np.array([.10 if k == "L" else -.10, -.03, 1.0])); M[0, h] = rx(86)
    R, P = rig.fk(M, hip[:1]); RR, PP = rig.deform(R, P); v = FW[:, [IX["hips"], IX["thighL"], IX["thighR"]]].sum(1) > .8; V = rig.skin(RR, PP, rig.V[v], FW[v], 0); rel = V[:, 2] - (P[0, IX["thighL"], 2] + P[0, IX["thighR"], 2]) / 2; m = (rel > -.12) & (rel < .06) & (np.abs(V[:, 0] - P[0, 0, 0]) < .16); drop = hip[0, 1] - np.percentile(V[m, 1], 1); hip[:, 1] += (y - squash) / S + drop - hip[:, 1].mean()
    hip[:, 0] += x / S - hip[:, 0].mean(); hip[:, 2] += z / S - hip[:, 2].mean(); print(f"   sits with the hip joints {(P[0, IX['thighL'], 1] - P[0, 0, 1] + (y - squash) / S + drop) * S:.2f} m up on a {y:.2f} m seat"); return L, hip
def turn_to(a, b): from rig import turn; return turn(np.asarray(a, float), np.asarray(b, float))
def frame(y, z):
    """Rotation whose +Y looks along y and whose +Z looks as nearly as possible along z."""
    y = np.asarray(y, float) / np.linalg.norm(y); z = np.asarray(z, float); z = z - y * (z @ y); z /= np.linalg.norm(z); return np.stack([np.cross(y, z), y, z], 1)
def path(T, keys, fps=60):
    """A smooth way through (second, place, turn in degrees) stops that closes into a loop; stops given twice are rests."""
    from scipy.interpolate import PchipInterpolator, CubicHermiteSpline
    from scipy.spatial.transform import Rotation as Rr
    k = sorted(keys, key=lambda q: q[0]); t = np.array([q[0] for q in k], float); P = np.array([q[1] for q in k], float); R = np.array([q[2] for q in k], float); D = T / fps; t3 = np.r_[t - D, t, t + D]; X = np.concatenate([np.concatenate([P, R], 1)] * 3); f = PchipInterpolator(t3, X, axis=0); q = f(np.arange(T) / fps)
    from scipy.ndimage import gaussian_filter1d
    q = gaussian_filter1d(q, .055 * fps, axis=0, mode="wrap"); return q[:, :3], Rr.from_rotvec(np.radians(q[:, 3:])).as_matrix()
def soften(x, sec, fps=60):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(x, float), sec * fps, axis=0, mode="wrap")
def blend_grips(T, gs, w):
    """One hand place and set of fingers per frame out of several grips; w [T, n] are shares that add up to 1."""
    from scipy.spatial.transform import Rotation as Rr
    q = np.array([Rr.from_matrix(g.R).as_quat() for g in gs]); q *= np.sign(q @ q[0])[:, None]; t = np.array([g.t for g in gs]); Q = w @ q; Q /= np.linalg.norm(Q, axis=1, keepdims=True); return Rr.from_quat(Q).as_matrix(), w @ t / gs[0].S
def blend_fingers(L, gs, w):
    from scipy.spatial.transform import Rotation as Rr
    for n in gs[0].fingers: q = np.array([Rr.from_matrix(g.fingers[n]).as_quat() for g in gs]); q *= np.sign(q @ q[0] + 1e-9)[:, None]; Q = w @ q; L[:, IX[n]] = Rr.from_quat(Q / np.linalg.norm(Q, axis=1, keepdims=True)).as_matrix()
    return L
def loosen(rig, g, knuckle=0.0, middle=0.0, fingers=(0, 1, 2, 3), thumb=0.0):
    """The same grip with some fingers opened (negative) or closed further, in degrees."""
    import copy
    q = copy.copy(g); q.rig = rig; q.x = {k: np.array(v, float) for k, v in g.x.items()}
    for f in fingers: q.x["f"][f, 0] += knuckle; q.x["f"][f, 1] += middle; q.x["f"][f, 2] += middle * .5
    q.x["t"][3] += thumb; q.x["t"][4] += thumb; q.fingers = q.locals({k: jnp.asarray(v, jnp.float32) for k, v in q.x.items()}); return q
def wrist(p, deg=40, sides="LR", weight=1 / .05 ** 2):
    """Wrists bend no further than this."""
    J0 = p.rig.J
    for k in sides:
        a, h = IX["fore" + k], IX["hand" + k]; ax = J(( J0[h] - J0[a]) / np.linalg.norm(J0[h] - J0[a])); p.add(weight, lambda s, a=a, h=h, ax=ax: hinge(np.cos(np.radians(deg)), jnp.einsum("tba,a,tbc,c->t", s.R[:, a], ax, s.R[:, h], ax)))
def closest(p, pts, shape, name=None, at=0.0, firm=.003, when=None):
    """The nearest of these skin points just touches the shape."""
    S = p.rig.scale
    def f(s):
        q = s.skin(pts)
        if name is not None: R, t = s.pose(name); q = jnp.einsum("tba,tnb->tna", R, q - t[:, None])
        d = shape((q * S).reshape(-1, 3)).reshape(q.shape[:2]); return -jax.nn.logsumexp(-d / .004, axis=1) * .004 - at
    p.add(1 / firm ** 2, f, when)
import jax

def hammer(rig, job):
    """Forging at the anvil. Four blows, the bar turned a quarter while the hammer taps the anvil beside it, four more, turned back."""
    S, fps, T = rig.scale, 60, 384; hits = [27, 65, 100, 140, 214, 253, 288, 328]; taps = [176, 363]; L, hip = base(rig, "80_17", 4.4, T / fps, fps, .45, .10, .8); hip[:, 1] -= .035; L = set_arm(rig, L, "L", 24, 30, 58, 10); L = set_arm(rig, L, "R", 20, 5, 85, 14); top = .84 / S
    gh, ga, gb_ = grips.get(rig, "hammer_R"), grips.get(rig, "tongs_mid_L"), grips.get(rig, "tongs_mid_L"); p = Problem(rig, L, hip, fps, True, mass(rig)); p.pace(4.0, 2.8, 9.0, tongs=6.0, head=3.0, neck=3.0); Rh, th = gh.tool(); th = th - Rh @ [0, -.024 / S, 0]; p.hold("hammer", "handR", Rh, th, [((0, .27 / S, 0), 1.2), ((0, .10 / S, 0), .18)]); slide = .085 / S
    t = np.arange(T); q = soften(ease(t, 143, 188) - ease(t, 330, 374), .03); flat, tall = .014 / S, .026 / S; thick = flat + (tall - flat) * np.sin(np.clip(q, 0, 1) * np.pi / 2); feed = .013 / S * (ease(t, 67, 84) + ease(t, 103, 120) + ease(t, 254, 271) + ease(t, 290, 306) - 2 * ease(t, 142, 165) - 2 * ease(t, 330, 354)); across = np.array([-.74, 0, .67]); W = np.array([-.03, 0, .50 / S * 1.0]); W = np.stack([np.full(T, -.03 / S), top + thick, np.full(T, .50 / S)], 1)
    # The tongs are a thing of their own; the bar lies on the anvil and the hand turns them, reins held fast, from the forearm.
    D = unit_(np.array([-.73, -.012, .68])); u0 = unit_(np.array([0, 1.0, 0]) - D * D[1]); s0 = np.cross(D, u0); th = np.pi - q * np.pi / 2; Xt = u0 * np.cos(th)[:, None] + s0 * np.sin(th)[:, None]; Dt = np.tile(D, (T, 1)); R0 = np.stack([Xt, Dt, np.cross(Xt, Dt)], 2); lifted = .012 / S * (np.exp(-((t - 165) / 9.0) ** 2) + np.exp(-((t - 351) / 9.0) ** 2)); mid = W - np.stack([0 * t, thick / 2 - lifted, 0 * t], 1); C = np.stack([0 * t, .60 / S + feed, 0 * t], 1); p.free("tongs", R0, mid - np.einsum("tab,tb->ta", R0, C), (.05, .02)); Rg, tg = blend_grips(T, [ga, gb_], np.stack([1 - q, q], 1)); tg = tg + [0, slide, 0]; p.grip("tongs", "L", Rg, tg, firm=(.002, .05)); hb = ga.tool()[1]; p.load("handL", hb, 1.1)
    face = (0, .27 / S, .055 / S); n = len(hits); on = pulse(T, hits); k = T / n; v = np.zeros(T); v[hits] = [5.0, 6.0, 5.7, 6.5, 5.1, 6.1, 5.8, 6.6]; two = pulse(T, hits + [h + 1 for h in hits])
    p.add(k / .003 ** 2, lambda s: s.tool("hammer", face) - J(W), two); p.add(k / .09 ** 2, lambda s: s.tdir("hammer", (0, 0, 1)) - J([0, -1, 0]), two); p.add(k / .8 ** 2, lambda s: (lambda x: (x - jnp.roll(x, 1, 0)) * fps + J(np.stack([v * 0, v / S, v * 0], 1)))(s.tool("hammer", face)), on); p.add(k / .35 ** 2, lambda s: (lambda x: ((jnp.roll(x, -1, 0) - x) * fps)[:, 1] - 2.3 / S)(s.tool("hammer", face)), np.roll(on, 1))
    kt = T / len(taps); tp = pulse(T, taps); p.add(kt / .004 ** 2, lambda s: s.tool("hammer", face) - J([-.185 / S, top, .530 / S]), tp); p.add(kt / .12 ** 2, lambda s: s.tdir("hammer", (0, 0, 1)) - J([0, -1, 0]), tp); p.add(kt / .3 ** 2, lambda s: (lambda x: (x - jnp.roll(x, 1, 0))[:, 1] * fps + 1.6 / S)(s.tool("hammer", face)), tp); [p.hit(h) for h in hits + [h + 1 for h in hits] + taps]
    # Lifted beside the shoulder and clear of the face, the shaft leaning back a third of the way; the first blow of each four is the lightest.
    up = [(h - 16) % T for h in hits]; high = np.zeros(T); high[up] = [1.34, 1.42, 1.39, 1.45, 1.35, 1.43, 1.40, 1.46]; lift = pulse(T, up); fist_ = (0, -.024 / S, 0); p.add(k / .03 ** 2, lambda s: s.tool("hammer", fist_)[:, 1] - J(high / S), lift); p.add(k / .035 ** 2, lambda s: s.tool("hammer", fist_)[:, 0] + .39 / S, lift); p.add(k / .05 ** 2, lambda s: s.tool("hammer", fist_)[:, 2] - .23 / S, lift); p.add(k / .10 ** 2, lambda s: s.tdir("hammer", (0, 1, 0)) - J(unit_([.02, .82, -.56])), lift)
    coil = soften(sum(np.exp(-(((t - h + 15 + T / 2) % T - T / 2) / 9.0) ** 2) for h in hits), .02); p.add(1 / .05 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(5 - 17 * coil)))); p.add(1 / .006 ** 2, lambda s: s.P[:, 0, 1] - J(hip[:, 1].mean() - .016 + .026 * coil)); p.add(1 / .012 ** 2, lambda s: s.P[:, 0, 0] - J(.012 - .032 * coil))
    p.add(1 / .006 ** 2, lambda s: jnp.minimum(s.tool("hammer", face)[:, 1] - top, 0) * (jnp.abs(s.tool("hammer", face)[:, 2] - .5 / S) < .12))
    p.add(1 / .002 ** 2, lambda s: s.obj("tongs", C) - J(mid)); p.add(1 / .03 ** 2, lambda s: s.odir("tongs", (1, 0, 0)) - J(Xt))
    arms = skinpts(rig, ["foreL", "handL", "foreR", "handR"], 26, .004); p.apart(arms, .045); p.apart(skinpts(rig, ["armL", "armR"], 16), .012, ("chest", "spine"), .02); p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL"], 40, .05), grasp.rod(.02, (0, -.13, 0), (0, .3, 0)), "tongs"); p.add(1 / .07 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0]); p.add(1 / .10 ** 2, lambda s: s.dir("hips", (0, 1, 0))[:, 0])
    area = plant(p, L, hip, dict(L=(.165, .115, 18), R=(-.180, -.115, -36))); gaze(p, (-.03 / S, top, .5 / S), 20); wrist(p, 25, "R"); wrist(p, 58, "L"); upright(p, 1 / .08 ** 2, 17); p.add(k / .035 ** 2, lambda s: jnp.maximum(s.P[:, IX["foreR"], 1] - 1.085 / S, 0), two); p.add(k / .05 ** 2, lambda s: s.P[:, IX["foreR"], 2] - .06 / S, two); p.follow(arm=.10, fore=.04, hand=.04, clav=.4, head=.5, neck=.6, thigh=.5, shin=.4, foot=.6, hips=.6); p.build(support=area); L, hip = p.solve(2600, .02)
    f = np.asarray(p.state.tool("hammer", face)); hd = np.asarray(p.state.tool("hammer", (0, .27 / S, 0))); print("   blows miss by", [float((np.linalg.norm(f[h] - W[h]) * 1000 * S).round(1)) for h in hits], "mm at", [float((-(f[h] - f[h - 1])[1] * fps * S).round(1)) for h in hits], "m/s, lifted to", [float((hd[h, 1] * S).round(2)) for h in up])
    w = soften(sum(np.exp(-(((t - h - 7 + T / 2) % T - T / 2) / 6.0) ** 2) for h in hits + taps), .02); w = np.clip(w, 0, 1); blend_fingers(L, [gh, loosen(rig, gh, -6, -11, (2, 3))], np.stack([1 - w, w], 1)); ease_ = np.exp(-((t - 165) / 11.0) ** 2) + np.exp(-((t - 351) / 11.0) ** 2); w = np.stack([1 - q, q], 1) * (1 - ease_)[:, None]; blend_fingers(L, [ga, gb_, loosen(rig, ga, -5, -10)], np.concatenate([w, ease_[:, None]], 1))
    file(rig, job, L, hip, fps, dict(propA=carried(rig, L, hip, p.held["hammer"]), propB=thing(p, "tongs")), dict(hits=[h / fps for h in hits], taps=[h / fps for h in taps], place=[-.03, .86, .5]))
def thing(p, name): R, t = p.state.pose(name); return np.asarray(R, float), np.asarray(t, float)
def lap(rig, bone, n, grow):
    """Skin on the middle of a thigh, where things rest when somebody sits."""
    i, o = skinpts(rig, [bone], n * 3, grow); d = rig.J[IX["shin" + bone[-1]]] - rig.J[IX[bone]]; L_ = np.linalg.norm(d); a = np.asarray(o) @ d / L_ ** 2; k = np.where((a > .30) & (a < .80))[0][:n]; return i[k], o[k]
from scipy.spatial.transform import Rotation as Rr_
def unit_(v): v = np.asarray(v, float); return v / np.linalg.norm(v)

def lute(rig, job):
    """Sits on a stool and plays the little lute: two plucks a second, thumb and fingers by turns, a new chord every two seconds, a foot keeping time."""
    S, fps, T, beat = rig.scale, 60, 480, 30; t = np.arange(T); L, hip = base(rig, "14_31", 4.4, T / fps, fps, .55, 0, .5, cut=2.5); L = set_arm(rig, L, "L", 20, 34, 104, -10); L = set_arm(rig, L, "R", 36, 14, 88, 40); L, hip = seat(rig, L, hip, .34, 0, -.035); L = breathe(L, fps, 2, 1.0)
    sway = np.sin(t / T * 4 * np.pi); nod = np.cos(t / beat * np.pi); bend(L, "spine", (0, 0, 1), 1.6 * sway); bend(L, "chest", (0, 0, 1), 1.0 * sway); bend(L, "head", (1, 0, 0), 1.7 * nod + .8 * sway); bend(L, "head", (0, 0, 1), -2.2 * sway); p = Problem(rig, L, hip, fps, True, mass(rig)); p.pace(1.6, 1.2, 6.0, hand=10.0, head=3.0, neck=3.0, lute=1.6, footL=9.0, toeL=9.0)
    neck, body = grips.lute_shape(); whole = grasp.union(neck, body); up, fw = np.radians(30), np.radians(16); Y = np.array([np.cos(up) * np.cos(fw), np.sin(up), np.cos(up) * np.sin(fw)]); R0 = frame(Y, (-.22, .20, 1)); mid = np.array([-.060, .512, .165]); t0 = (mid - R0 @ [0, -.025, -.03]) / S; p.free("lute", R0, t0, (.20, .05))
    # It rests on the right thigh and against the belly, and moves with the body.
    thigh, belly = lap(rig, "thighR", 60, .008), skinpts(rig, ["hips", "spine", "chest"], 70, .010); p.clear(thigh, whole, "lute"); p.clear(belly, whole, "lute"); closest(p, thigh, body, "lute", .001);  R1, P1 = rig.fk(L, hip); c = IX["chest"]; p.extra["c_ride"] = np.einsum("ab,a->b", R1[0, c], t0 - P1[0, c]); p.add(1 / .03 ** 2, lambda s: s.at("chest", s.x["c_ride"]) - s.obj("lute", (0, 0, 0))); th_ = IX["thighR"]; p.extra["c_lap"] = np.einsum("ab,a->b", R1[0, th_], t0 - P1[0, th_]); p.add(1 / .003 ** 2, lambda s: s.at("thighR", s.x["c_lap"]) - s.obj("lute", (0, 0, 0)))
    # Left hand: chords 1 2 3 2, the fingers lifting off just before each change.
    chords = [grips.get(rig, f"lute_neck_{k}") for k in "123"]; order = [0, 1, 2, 1]; w = np.zeros((T, 3)); [w.__setitem__((slice(i * 120, i * 120 + 120), order[i]), 1) for i in range(4)]; w = np.roll(soften(w, .035), -5, 0); w /= w.sum(1, keepdims=True); off = sum(np.exp(-(((t - i * 120 + 5 + T / 2) % T - T / 2) / 4.5) ** 2) for i in range(4)); Rn, tn = blend_grips(T, chords, w); tn = tn + np.outer(off, [.003, 0, .0025]) / S; p.grip("lute", "L", Rn, tn, firm=(.0015, .03))
    # Right hand: the quill goes down across the strings on the beat and comes back up between, harder on the first of four; the wrist leads it.
    q_ = grips.get(rig, "lute_quill"); half = beat / 2; ph = 2 * np.pi * t / beat; strong = np.array([1.0, .72, .88, .66])[(t // beat) % 4]; strong = soften(strong, .06); across = -np.cos(ph) * .0225 * strong; lift_ = .0035 + .0045 * np.clip(-np.sin(ph), 0, 1) * 0 + .0075 * np.abs(across) / .0225; plucks = [int(x) for x in (np.arange(16) * beat + beat // 4)]
    swing = Rr_.from_rotvec(np.stack([0 * t, np.radians(15.0) * across / .0225, np.radians(-7.0) * across / .0225], 1)).as_matrix(); tip = np.array(grips.QUILL[0]); move = tip + np.stack([across, .006 * np.sin(ph / 4), lift_ - .0035], 1); Rq = swing @ q_.R; tq = np.einsum("tab,b->ta", swing, q_.t - tip) + move; p.grip("lute", "R", Rq, tq / S, firm=(.0015, .04)); edge = skinpts(rig, ["foreR"], 40, .008); p.clear(edge, body, "lute"); closest(p, edge, body, "lute", .004, .035)
    # Feet: the right one flat, the left keeps the beat with its toes, heel down.
    foot = dict(L=(.125, .300, 12), R=(-.125, .255, -14)); foot = {k: (a / S, b / S, c_) for k, (a, b, c_) in foot.items()}; area = plant(p, L, hip, foot, "R"); x, z, a = foot["L"]; a = np.radians(a); at = lambda o: np.array([x + o[0] * np.cos(a) + o[2] * np.sin(a), 0, z - o[0] * np.sin(a) + o[2] * np.cos(a)]); J0 = rig.J; heel = at(np.array([0, 0, -.05])); toe = at(J0[IX["toeL"]] - J0[IX["footL"]] + [0, 0, .03]); toe = np.tile(toe, (T, 1)); tap = soften(np.clip(np.sin((t / beat - .5) * 2 * np.pi - .9), 0, 1) ** .7, .018); toe[:, 1] = .046 / S * tap
    p.add(1 / .004 ** 2, lambda s: s.at("footL", (0, -.079, -.05)) - J(heel)); p.add(1 / .004 ** 2, lambda s: s.at("toeL", (0, -.016, .03)) - J(toe))
    hd = np.array([.36, .66, .52]) / S; far = np.array([.5, 1.05, 2.6]) / S; own = np.array([-.10, .50, .62]) / S; g = soften(np.where(t < 190, 1.0, 0), .16)[:, None], soften(np.where((t >= 190) & (t < 330), 1.0, 0), .16)[:, None]; look = g[0] * hd + g[1] * far + (1 - g[0] - g[1]) * own; gaze(p, lambda s: J(look), 14)
    h = hip[:, 1].mean(); p.add(1 / .004 ** 2, lambda s: s.P[:, 0, 1] - h); p.add(1 / .012 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J([0, -.035 / S])); p.apart(skinpts(rig, ["foreL", "handL", "armL", "armR"], 18), .01, ("spine", "chest")); wrist(p, 46); p.follow(arm=.06, fore=.04, hand=.03, clav=.5, thigh=.3, shin=.3, foot=.2, toe=.2, hips=2, spine=1.5, chest=1.5, chest2=1.5); lo, hi, sf = area
    p.load("handL", (0, 0, 0), .15); p.build(support=(jnp.minimum(lo, J([-.12, -.14])), jnp.maximum(hi, J([.12, .1])), sf)); L, hip = p.solve(2600, .02, say=True); blend_fingers(L, [*chords, loosen(rig, chords[1], -14, -10)], np.concatenate([w * (1 - .85 * off[:, None]), .85 * off[:, None]], 1)); grasp.write(rig, L, q_.fingers)
    Rl, tl = p.state.pose("lute"); Rl, tl = np.asarray(Rl, float), np.asarray(tl, float); hR, hP = rig.fk(L, hip); i = IX["handR"]; ax_ = np.array(grips.QUILL[1]) / np.linalg.norm(grips.QUILL[1]); Fq = frame(ax_, (1, 0, .3)); inh = q_.R.T @ Fq; ph_ = q_.R.T @ (tip + ax_ * .030 - q_.t) / S; quill = (hR[:, i] @ inh, hP[:, i] + hR[:, i] @ ph_)
    q = p.state.skin(thigh); R, tt = p.state.pose("lute"); d = np.asarray(body((jnp.einsum("tba,tnb->tna", R, q - tt[:, None]) * S).reshape(-1, 3))).reshape(q.shape[:2]).min(1); print("   lute to thigh, mm:", (d.min() * 1000).round(1), "to", (d.max() * 1000).round(1)); file(rig, job, L, hip, fps, dict(propA=thing(p, "lute"), propB=quill), dict(plucks=[q / fps for q in plucks]))

def browse(rig, job):
    """Choosing at the fruit stall: takes an apple from the tub, turns it in the light, lays it in the basket on the other arm, feels the next one."""
    S, fps, T = rig.scale, 60, 480; t = np.arange(T); L, hip = base(rig, "18_08", 3.2, T / fps, fps, .8, np.radians(30), .8, cut=2.0); L = breathe(L, fps, 2); L = set_arm(rig, L, "L", 34, 8, 118, 30); L = set_arm(rig, L, "R", 16, 30, 70, 10); p = Problem(rig, L, hip, fps, True, mass(rig)); p.pace(2.0, 1.4, 5.0, basket=2.0, apple=5.0, armL=2.0, foreL=2.0, head=3.0, neck=3.0); g = grips.get(rig, "apple_R")
    # Basket on the crook of the left arm: it hangs straight down from where the handle lies on the forearm.
    # When the apple comes, the arm swings the basket round to the front to meet it.
    yaw = ry(30); bring = soften(np.where((t > 240) & (t < 342), 1.0, 0), .27)[:, None]; fd = np.array([-.52, .10, .85]) * (1 - bring) + np.array([-.62, .10, .78]) * bring; fd = fd / np.linalg.norm(fd, axis=1, keepdims=True) @ yaw.T; Rb = np.stack([frame((0, 1, 0), [v[0], 0, v[2]]) for v in fd]); b0 = (np.array([.300, 1.208, .085]) * (1 - bring) + np.array([.262, 1.212, .150]) * bring) @ yaw.T; p.free("basket", Rb, b0 / S, (.03, .05)); fv = rig.J[IX["handL"]] - rig.J[IX["foreL"]]; ax = unit_(fv); spot = fv * .26; r = .043 / S
    def rest(s): d = s.dir("foreL", ax); n = unit(J([0, 1.0, 0]) - d * d[:, 1:2]); return s.at("foreL", spot) + n * r + J([0, .0125 / S, 0]) - s.obj("basket", (0, 0, 0))
    p.add(1 / .002 ** 2, rest); p.add(1 / .06 ** 2, lambda s: s.dir("foreL", ax) - J(fd)); p.load("foreL", spot, 3.0); rim_ = grasp.oval(.182, .182, -.41, -.212); tub = grasp.oval(.172, .172, -.41, -.20); p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL"], 40, .012), tub, "basket", firm=.010); p.add(1 / .004 ** 2, lambda s: jnp.maximum(s.obj("basket", (0, 0, 0))[:, 2] + (.178 - .315) / S, 0))
    # The way of the apple, and of the hand before and after it holds one.
    A = np.array([-.235, 1.165, .615]); look = yaw @ np.array([-.065, 1.315, .335]); B_ = np.array([-.050, -.196, .070]); lay_ = Rb[300] @ B_ + b0[300]; over = lay_ + yaw @ [-.055, .105, .115]; pick, drop = 66, 312
    keys = [(0, A + [.03, .075, -.02], (0, -10, 0)), (.95, A, (0, -10, 0)), (1.18, A, (0, -10, 0)), (1.75, A + [.05, .11, -.11], (-15, 5, 0)), (2.45, look, (-50, 40, 0)), (3.0, look + yaw @ [.025, .022, -.02], (-60, 20, 25)), (3.6, look + yaw @ [-.02, -.006, .012], (-50, 50, -10)), (4.5, over, (-8, 75, 0)), (5.05, lay_, (0, 88, 0)), (5.27, lay_, (0, 88, 0)), (5.7, over + [-.02, .02, .02], (-5, 65, 0)), (6.5, A + [.02, .11, -.06], (0, 0, 0)), (6.75, A + [-.10, .034, .02], (0, -18, 0)), (6.98, A + [-.10, .030, .02], (0, -18, 0)), (7.25, A + [-.05, .075, .05], (0, -10, 0)), (7.6, A + [.05, .034, .055], (0, -4, 0))]
    P0, Rm = path(T, keys); Rg0 = Rm; p.free("apple", Rg0, P0 / S, (.80, .06), .3); near = soften(np.where((t > 284) & (t < 322), 1.0, 0), .10); p.add(1 / .004 ** 2, lambda s: s.x["t_apple"], (1 - near) ** 2); p.add(1 / .003 ** 2, lambda s: s.obj("apple", (0, 0, 0)) - s.obj("basket", B_ / S), soften(np.where((t > 298) & (t < 318), 1.0, 0), .04)); p.grip("apple", "R", g.R, g.t / S, firm=(.002, .05)); hand = skinpts(rig, ["handR", "foreR"], 40, .004)
    p.clear(hand, grasp.union(grasp.oval(.03, .03, .885, 1.10), grasp.box((1.2, .0225, .4), (0, .8625, .72))), None); bail = grasp.union(*[grasp.rod(.016, (np.cos(a) * .166, -.262 + np.sin(a) * .253, 0), (np.cos(b) * .166, -.262 + np.sin(b) * .253, 0)) for a, b in zip(np.linspace(0, np.pi, 9)[:-1], np.linspace(0, np.pi, 9)[1:])]); p.clear(hand, bail, "basket"); p.clear(hand, rim_, "basket"); q = skinpts(rig, ["foreL", "handL"], 30, .008); mine = p.held.setdefault("_", None); del p.held["_"]
    show_ = soften(np.where((t > 138) & (t < 232), 1.0, 0), .12); tw = np.sin((t - 138) / 94 * 2 * np.pi); face_ = np.stack([.25 + .95 * tw, .62 + 0 * tw, -.75 + .1 * tw], 1); face_ = face_ / np.linalg.norm(face_, axis=1, keepdims=True) @ yaw.T; p.add(1 / .16 ** 2, lambda s: s.dir("handR", g.palm) - J(face_), show_)
    see = [(0, A), (1.6, A), (2.2, look), (3.9, look), (4.6, lay_), (5.4, lay_), (6.2, A), (7.0, A + [-.08, 0, .03])]; G, _ = path(T, [(a, b, (0, 0, 0)) for a, b in see]); gaze(p, lambda s: J(G / S), 11); fl_, fr_ = yaw @ [.095, 0, .03], yaw @ [-.105, 0, -.02]; stance = dict(L=(fl_[0] / S, fl_[2] / S, 40), R=(fr_[0] / S, fr_[2] / S, 12)); area = plant(p, L, hip, stance); lean = soften(np.where((t < 95) | (t > 385), 1.0, 0) , .2); turnto = soften(np.where((t > 265) & (t < 345), 1.0, 0), .2); p.add(1 / .015 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J(np.stack([-.034 * lean + .022 * turnto + .006 * np.sin(t / T * 6 * np.pi), .036 * lean - .014 * turnto], 1) / S)); p.add(1 / .10 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(30 - 9 * lean + 13 * turnto)))); p.add(1 / .08 ** 2, lambda s: s.dir("hips", (0, 0, 1))[:, 0] - np.sin(np.radians(30))); upright(p, 1 / .10 ** 2, 7); p.add(1 / .10 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0]); p.apart(skinpts(rig, ["foreR", "handR", "armL"], 24), .02); wrist(p, 48)
    p.follow(arm=.08, fore=.05, hand=.05, clav=.4, head=.5, neck=.6, thigh=.7, shin=.7); p.build(support=area); L, hip = p.solve(2400, .02, say=True)
    # What is loose swings: the basket is a pendulum hung on the arm, moved by the arm.
    Rb1, tb1 = thing(p, "basket"); Rb1, tb1 = hang(Rb1, dip(tb1 * S, drop, fps), fps, .29, .40, knock=(drop, .16)); own = lambda f: Rb1[f] @ lay2 + tb1[f]
    Ra, ta = thing(p, "apple"); ta = ta * S; lay2 = Rb1[drop].T @ (ta[drop] - tb1[drop]); turn2 = Rb1[drop].T @ Ra[drop]; sink = ease(t, drop + 3, drop + 26)[:, None] * np.array([.003, -.012, -.006]) + ease(t, drop + 70, drop + 150)[:, None] * np.array([.002, -.020, -.004]); tub_ = A + [0, -.020, 0]; Xa = np.where((t < pick)[:, None], 0, 0) + ta; Xa[:pick] = ta[pick]; Ra = Ra.copy(); Ra[:pick] = Ra[pick]
    for f in range(drop, T): Xa[f] = Rb1[f] @ (lay2 + sink[f]) + tb1[f]; Ra[f] = Rb1[f] @ turn2
    ready = loosen(rig, g, -13, -9, thumb=-7); shut = soften(np.where((t > pick - 10) & (t < drop + 2), 1.0, 0), .05); feel = soften(np.where((t > 412) & (t < 445), .7, 0), .06); w = np.clip(shut + feel, 0, 1); blend_fingers(L, [ready, g], np.stack([1 - w, w], 1)); put(rig, L, "L", ([(26, 34, 20), (30, 38, 22), (34, 42, 24), (38, 44, 26)], (8, -6, 14, 18, 20, .4)))
    print("   basket leans at most", round(float(np.degrees(np.arccos(np.clip(Rb1[:, 1, 1], -1, 1))).max()), 1), "degrees; apple is let go", round(float(np.linalg.norm(ta[drop] - (Rb1[drop] @ B_ + tb1[drop])) * 1000), 1), "mm from its place"); file(rig, job, L, hip, fps, dict(propA=(Rb1, tb1 / S), propB=(Ra, Xa / S)), dict(pick=pick / fps, drop=drop / fps))
def dip(x, frame, fps, deep=.008):
    """The arm gives a little when something is laid in the basket."""
    T = len(x); d = (np.arange(T) - frame + T / 2) % T - T / 2; y = x.copy(); y[:, 1] -= deep * np.where(d >= 0, np.minimum(d / 5, 1) * np.exp(-np.maximum(d - 5, 0) / 16), 0); return y
def hang(R, x, fps, length, damp, rounds=4, knock=None):
    """A hanging load as a damped pendulum driven by the place it hangs from (metres). Returns its rotation, tipped about that place."""
    from scipy.spatial.transform import Rotation as Rr
    T = len(x); X = soften(x, .03, fps); a = (np.roll(X, -1, 0) - 2 * X + np.roll(X, 1, 0)) * fps ** 2; w0 = np.sqrt(9.81 / length); q, v = np.zeros(2), np.zeros(2); out = np.zeros((T, 2)); dt = 1 / fps / 4
    for r in range(rounds):
        for f in range(T):
            if knock and f == knock[0]: v = v + [knock[1] * .5, knock[1]]
            for _ in range(4): v = v + (-w0 ** 2 * q - 2 * damp * w0 * v - a[f, [0, 2]] / length) * dt; q = q + v * dt
            out[f] = q
    return Rr.from_rotvec(np.stack([out[:, 1] * -1, 0 * out[:, 0], out[:, 0]], 1) * [1, 1, 1]).as_matrix() @ R, x

def fish(rig, job):
    """Sits on the edge of the jetty with the legs hanging, rod in both hands, eyes on the float; feels the line once."""
    S, fps, T = rig.scale, 60, 600; t = np.arange(T); L, hip = base(rig, "14_31", 4.2, T / fps, fps, 1.0, 0, 1.0, cut=2.0); U, _ = base(rig, "80_12", 10.0, T / fps, fps, 1.0, 0, 1.0, cut=2.0); [L.__setitem__((slice(None), IX[b]), U[:, IX[b]]) for b in ("neck", "head", "clavL", "clavR", "armL", "armR", "foreL", "foreR", "handL", "handR")]; L = set_arm(rig, L, "R", 14, -4, 74, 14); L = set_arm(rig, L, "L", 12, 34, 62, 24); L, hip = seat(rig, L, hip, 0, 0, -.16); L = breathe(L, fps, 3, 1.0); shift = np.sin(t / T * 2 * np.pi); bend(L, "spine", (0, 0, 1), 1.8 * shift); bend(L, "chest", (0, 0, 1), -1.0 * shift); p = Problem(rig, L, hip, fps, True, mass(rig)); p.pace(1.5, 1.8, 3.5, rod=3.0, head=2.5, neck=2.5)
    feel = np.exp(-((t - 330) / 17.0) ** 2) - .35 * np.exp(-((t - 372) / 22.0) ** 2) + .35 * np.exp(-((t - 118) / 26.0) ** 2); d0 = np.array([.110, .365, .925]); from scipy.spatial.transform import Rotation as Rr
    R0 = np.stack([Rr.from_rotvec([-np.radians(8.0 * f + .5 * np.sin(k / T * 6 * np.pi)), 0, 0]).as_matrix() @ frame(d0, (0, 1, -.4)) for k, f in enumerate(feel)]) @ ry(180)[None]; t0 = np.tile(np.array([-.085, .325, .165]), (T, 1)) + np.outer(feel, [0, .075, -.035]); p.free("rod", R0, t0 / S, (.03, .03)); a, b = grips.get(rig, "rod_R"), grips.get(rig, "rod_L"); p.grip("rod", "R", a.R, a.t / S, roll=True); p.grip("rod", "L", b.R, b.t / S + [0, .20 / S, 0], roll=True)
    p.load("handL", b.tool()[1], 2.4); p.load("handR", a.tool()[1], -1.5); p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL", "thighR"], 40, .018), grasp.rod(.015, (0, -.25, 0), (0, .8, 0)), "rod"); p.clear(skinpts(rig, ["foreL", "foreR"], 20, .012), grasp.rod(.013, (0, -.25, 0), (0, .8, 0)), "rod")
    # Seat on the boards, calves over the edge, feet loose above the water and hardly ever still.
    h = hip[:, 1].mean(); p.add(1 / .003 ** 2, lambda s: s.P[:, 0, 1] - h); p.add(1 / .008 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J(np.stack([.006 / S * shift, np.full(T, -.16 / S)], 1))); J0 = rig.J
    for k, e, ph, wide in (("L", 1, 0, .100), ("R", -1, 1.9, .115)):
        sw = 2.6 * np.sin(t / T * 6 * np.pi + ph) + 1.2 * np.sin(t / T * 10 * np.pi + 2 * ph); sd = unit_(J0[IX["foot" + k]] - J0[IX["shin" + k]]); td = unit_(J0[IX["shin" + k]] - J0[IX["thigh" + k]]); aim = np.stack([np.full(T, .06 * e), np.full(T, -1.0), .10 + np.sin(np.radians(sw))], 1); aim /= np.linalg.norm(aim, axis=1, keepdims=True); p.add(1 / .03 ** 2, lambda s, k=k, sd=sd, aim=aim: s.dir("shin" + k, sd) - J(aim)); p.add(1 / .04 ** 2, lambda s, k=k, td=td, e=e, wide=wide: s.dir("thigh" + k, td) - J(unit_([wide * e * .55, -.045, .99]))); p.add(1 / .08 ** 2, lambda s, k=k, e=e, sw=sw: s.dir("foot" + k, (0, 0, 1)) - J(np.stack([np.full(T, .16 * e), -.34 + .02 * np.sin(t / T * 6 * np.pi + e), np.full(T, .92)], 1)))
    p.clear(skinpts(rig, ["thighL", "thighR", "shinL", "shinR"], 40, .006), grasp.box((.8, .03, 1.0), (0, -.03, -.92)), None, -.012); fl = np.array([.25, -.6, 2.9]) / S; glance = soften(np.where((t > 440) & (t < 540), 1.0, 0), .2)[:, None]; look = fl * (1 - glance) + np.array([1.5, .55, 3.4]) / S * glance; gaze(p, lambda s: J(look), 13); p.add(1 / .09 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - np.sin(np.radians(9))); p.add(1 / .10 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0]); p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR", "armL", "armR"], 18), .02, ("spine", "chest")); p.clear(skinpts(rig, ["handR", "handL", "foreR", "foreL"], 22, .004), grasp.box((.32, .10, .30), (0, .10, .10)), None, .02); pl_, pr_ = b.palm, a.palm; over_ = lambda v: J(unit_(np.array(v) - unit_(d0) * (np.array(v) @ unit_(d0)))); wl, wr = over_([-1.0, -.30, 0]), over_([.9, -.5, 0]); p.add(1 / .25 ** 2, lambda s: jnp.maximum(.80 - s.dir("handL", pl_) @ wl, 0)); p.add(1 / .25 ** 2, lambda s: jnp.maximum(.75 - s.dir("handR", pr_) @ wr, 0)); wrist(p, 42); el = lambda s, k, x, y, z: s.P[:, IX["fore" + k]] - J(np.array([x, y, z]) / S); p.add(1 / .06 ** 2, lambda s: el(s, "R", -.275, .36, -.06)); p.add(1 / .07 ** 2, lambda s: el(s, "L", .29, .40, .07))
    p.follow(arm=.06, fore=.05, hand=.04, clav=.4, head=.5, thigh=.2, shin=.1, foot=.1, toe=.5, hips=1.5, spine=1.2, chest=1.2); p.build(support=(J([-.18, -.30]), J([.18, .10]), .03)); L, hip = p.solve(2400, .02, say=True); blend_fingers(L, [a], np.ones((T, 1))); blend_fingers(L, [b], np.ones((T, 1))); R, tt = thing(p, "rod"); tip = (tt + R @ (np.array([0, 2.5, .144]) / S)) * S; print("   rod tip from", tip.min(0).round(2), "to", tip.max(0).round(2)); file(rig, job, L, hip, fps, dict(propA=(R, tt)), dict(feel=[330 / fps]))

import sys, time; sys.path.insert(0, "art/motion")
import numpy as np, jax.numpy as jnp
from rig import *; from bvh import Bvh, CMU; from solve import *; from grip import fist; from strip import strip, box, capsule
rig = Rig("smith"); S = rig.scale; FPS = 60; T = 384; b = Bvh(CMU / "80_17.bvh"); step = 1 / FPS / b.dt; fr = (2.2 / b.dt + np.arange(T + 30) * step).astype(int); L, hip = carry(rig, b, fr); L, hip = level(L, hip, 0.9, 0.12, 0.9); L, hip = cycle(L, hip, 30); L, hip = smooth_ref(L, hip, FPS, 5); L = set_arm(rig, L, 'L', 14, 18, 75, 10); L = set_arm(rig, L, 'R', 16, 5, 85, 20)
top = 0.84 / S; bar = 0.018 / S; W = np.array([-0.03, top + 2 * bar, 0.50]); p = Problem(rig, L, hip, FPS, True, 88)
Rh, th = fist(rig, "R"); p.hold("hammer", "handR", Rh, th, [((0, .27, 0), 1.25), ((0, .10, 0), .18)]); Rt, tt = fist(rig, "L"); p.hold("tongs", "handL", Rt, tt, [((0, .18, 0), .7), ((0, .50, 0), .35)])
FACE = (0, .27, .055); hits = [40, 97, 154, 211, 268]; tap = 316; on = np.zeros(T); on[hits] = 1
W_ = jnp.asarray(W, jnp.float32); p.add(T / len(hits) / .003 ** 2, lambda s: s.tool("hammer", FACE) - W_, on); p.add(T / len(hits) / .10 ** 2, lambda s: s.tdir("hammer", (0, 0, 1)) - jnp.array([0, -1.0, 0]), on)
def speed(s): x = s.tool("hammer", FACE); return (x - jnp.roll(x, 1, 0)) * FPS - jnp.array([0, -5.2 / S, 0])
def back(s): x = s.tool("hammer", FACE); return ((jnp.roll(x, -1, 0) - x) * FPS)[:, 1] - 1.3 / S
p.add(T / len(hits) / .9 ** 2, speed, on); p.add(T / len(hits) / .5 ** 2, back, on); [p.hit(h) for h in hits]
ups = np.zeros(T); ups[[(h - 27) % T for h in hits]] = 1; p.add(T / len(hits) / .05 ** 2, lambda s: s.tool("hammer", (0, .27, 0))[:, 1] - 1.52 / S, ups)
# Between runs the hammer rests on the bare end of the anvil while the bar is turned and moved.
rest = np.zeros(T); rest[tap:tap + 30] = 1; R_ = jnp.asarray(np.array([-0.17, top, 0.50]), jnp.float32); p.add(T / 30 / .006 ** 2, lambda s: s.tool("hammer", FACE) - R_, rest); p.add(T / 30 / .12 ** 2, lambda s: s.tdir("hammer", (0, 0, 1)) - jnp.array([0, -1.0, 0]), rest)
low = lambda s: jnp.minimum(s.tool("hammer", FACE)[:, 1] - top, 0) * ((jnp.abs(s.tool("hammer", FACE)[:, 2] - .5) < .15)); p.add(1 / .01 ** 2, low)
# The bar lies on the anvil under the hammer; its far end is in the tongs. It is turned a quarter between blows two and three and back at the rest.
t = np.arange(T); sm = lambda a, b_: np.clip((t - a) / (b_ - a), 0, 1) ** 2 * (3 - 2 * np.clip((t - a) / (b_ - a), 0, 1)); p.extra["c_phi"] = np.zeros(1); roll = 1.35 * (sm(102, 124) - sm(322, 344)); slide = .02 * (sm(160, 180) + sm(215, 232) - 2 * sm(322, 346)); C = jnp.asarray(np.stack([np.zeros(T), .60 + slide, np.zeros(T)], 1), jnp.float32)
def bar_at(q): return lambda s: (lambda h: s.P[:, IX["handL"]] + jnp.einsum("tab,tb->ta", s.R[:, IX["handL"]], (jnp.asarray(h["R"], jnp.float32) @ (C + jnp.array([0, q, 0])).T).T + jnp.asarray(h["t"], jnp.float32)))(s.p.held["tongs"])
seat = 1 - .75 * ((t > 104) & (t < 122) | (t > 324) & (t < 344)); p.add(1 / .004 ** 2, lambda s: bar_at(0)(s) - jnp.asarray(W - [0, bar, 0], jnp.float32), seat); p.add(1 / .004 ** 2, lambda s: bar_at(-.10)(s)[:, 1] - (top + bar), seat)
cr, sr = jnp.asarray(np.cos(roll), jnp.float32), jnp.asarray(np.sin(roll), jnp.float32)
def rolled(s): y = s.tdir("tongs", (0, 1, 0)); up = jnp.array([0, 1.0, 0]) - y * y[:, 1:2]; up = unit(up); sd = jnp.cross(y, up); return (lambda a, b_: s.tdir("tongs", (0, 0, 1)) - (up * (cr * a - sr * b_)[:, None] + sd * (sr * a + cr * b_)[:, None]))(jnp.cos(s.x["c_phi"][0]), jnp.sin(s.x["c_phi"][0]))
p.add(1 / .30 ** 2, rolled)
R0, P0 = rig.fk(L, hip)
for k in "LR":
    for n, off in (("foot", (0, -.079, -.05)), ("toe", (0, -.016, .03))): i = IX[n + k]; x = np.median(P0[:, i] + np.einsum("tab,b->ta", R0[:, i], np.array(off)), 0); x[1] = 0.0; p.add(1 / .006 ** 2, (lambda n_, o_, x_: lambda s: s.at(n_, o_) - jnp.asarray(x_, jnp.float32))(n + k, off, x))
def gaze(s): e = s.at("head", (0, .07, .09)); return hinge(jnp.cos(.42), jnp.sum(s.dir("head", (0, -.05, 1)) * unit(W_ - e), -1))
p.add(1 / .10 ** 2, gaze); p.follow(arm=.12, fore=.05, hand=.05, clav=.5, head=.5, neck=.6, thigh=1.5, shin=1.5)
feet = np.concatenate([P0[:, IX[n]][:, [0, 2]].mean(0)[None] for n in ("footL", "footR", "toeL", "toeR")]); lo, hi = jnp.asarray(feet.min(0) - .02), jnp.asarray(feet.max(0) + .03)
t0 = time.time(); p.build(support=(lo, hi, .03)); L1, h1 = p.solve(2200, .02, say=True); print("solved in %.0fs" % (time.time() - t0)); R, P = rig.fk(L1, h1); np.savez("art/build/try_smith.npz", L=L1, hip=h1)
f = np.array([np.asarray(p.state.tool("hammer", FACE))])[0]; print("miss at blows (mm)", [(np.linalg.norm(f[h] - W) * 1000 * S).round(1) for h in hits], "speed", [((f[h] - f[h - 1])[1] * FPS * S).round(1) for h in hits], "top", [round(float(f[(h - 27) % T, 1] * S), 2) for h in hits]); print("peak torque arm", np.abs(np.linalg.norm(p.tau, axis=-1)).max(0).round(0).tolist(), p.names)
ham = [(*box(np.array([0, .10, 0]), np.array([.026, .36, .022])), (.35, .22, .10)), (*box(np.array([0, .27, 0]), np.array([.042, .042, .115])), (.10, .10, .11))]; tng = [(*box(np.array([0, .16, 0]), np.array([.02, .46, .03])), (.06, .06, .07)), (*box(np.array([0, .52, 0]), np.array([.03, .30, .03])), (.9, .35, .05))]
anv = [(*box(np.array([-.02, top - .07, .5]), np.array([.46, .14, .17])), (.13, .13, .14)), (*box(np.array([-.02, top / 2 - .07, .5]), np.array([.36, top - .14, .36])), (.25, .17, .10))]
strip(rig, L1, h1, [5, 14, 26, 34, 40, 45, 60, 110, 300, 330], ".agents/s_smith", dict(ham=("handR", Rh, th, ham), tng=("handL", Rt, tt, tng)), anv, views=((25, 8), (-70, 8)), size=(2000, 440))

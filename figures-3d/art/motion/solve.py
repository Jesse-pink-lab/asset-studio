"""Solves a whole movement at once so that contacts, weight and effort add up.

The recording (or generated motion) is the starting point. The solver then bends it until
  - tools, hands, feet and seat are where the job needs them, frame by frame,
  - joints stay inside human limits,
  - the muscles do as little work as possible: every limb and tool has its real mass, so torque at each joint is
    computed from gravity and acceleration (Newton-Euler) and kept low, which is what gives a swing its natural timing,
  - the body stays balanced: the point the ground must push on stays under the feet or the seat.
Loops are solved as loops, so they close without a jump.
"""
import numpy as np, jax, jax.numpy as jnp
from rig import NAMES, PAR, IX, BODY, SOLID, quat, turn
G = 9.81
# Share of body mass, and where along the segment it sits (Dempster / Winter). Each segment becomes two point masses.
SEG = {"hips": (0.142, "spine", 0.0, 0.09), "spine": (0.070, "chest", 0.5, 0.07), "chest": (0.069, "chest2", 0.5, 0.07), "chest2": (0.216, "neck", 0.45, 0.09), "head": (0.081, None, 0.0, 0.07)}
for _k in "LR": SEG.update({"arm" + _k: (0.028, "fore" + _k, 0.436, 0.09), "fore" + _k: (0.016, "hand" + _k, 0.43, 0.075), "hand" + _k: (0.006, None, 0.0, 0.05), "thigh" + _k: (0.100, "shin" + _k, 0.433, 0.13), "shin" + _k: (0.0465, "foot" + _k, 0.433, 0.12), "foot" + _k: (0.0145, "toe" + _k, 0.5, 0.06)})
# Torque each joint can comfortably give, N m.
LIMIT = {"spine": 160, "chest": 150, "chest2": 140, "neck": 25, "head": 18, "clav": 90, "arm": 60, "fore": 45, "hand": 9}
def expm(v):
    a2 = jnp.sum(v * v, -1); a = jnp.sqrt(a2 + 1e-12); s, c = jnp.where(a2 < 1e-8, 1 - a2 / 6, jnp.sin(a) / a), jnp.where(a2 < 1e-8, 0.5 - a2 / 24, (1 - jnp.cos(a)) / (a2 + 1e-12)); x, y, z = v[..., 0], v[..., 1], v[..., 2]; o = jnp.zeros_like(x)
    K = jnp.stack([jnp.stack([o, -z, y], -1), jnp.stack([z, o, -x], -1), jnp.stack([-y, x, o], -1)], -2); return jnp.eye(3) + s[..., None, None] * K + c[..., None, None] * (K @ K)
def unit(v): return v / (jnp.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
def hinge(over, lim): return jnp.maximum(over - lim, 0.0)

class State:
    """What a job's terms can look at. Positions and directions are arrays [T, 3] in the figure's own frame (feet at the origin, facing +Z)."""
    def __init__(s, prob, R, P, x): s.p, s.R, s.P, s.x = prob, R, P, x
    def at(s, bone, off=(0, 0, 0)): i = IX[bone]; return s.P[:, i] + jnp.einsum("tab,...b->ta", s.R[:, i], jnp.asarray(off, jnp.float32)) if np.ndim(off) == 1 else s.P[:, i] + jnp.einsum("tab,tb->ta", s.R[:, i], off)
    def dir(s, bone, v): return jnp.einsum("tab,b->ta", s.R[:, IX[bone]], jnp.asarray(v, jnp.float32))
    def tool(s, name, pt): h = s.p.held[name]; return s.at(h["bone"], h["R"] @ np.asarray(pt, float) + h["t"])
    def tdir(s, name, v): h = s.p.held[name]; return s.dir(h["bone"], h["R"] @ np.asarray(v, float))
    def tool_at(s, name, pts): h = s.p.held[name]; return s.at(h["bone"], jnp.asarray(np.asarray(pts) @ h["R"].T + h["t"], jnp.float32))
    # Things with a place of their own, that hands and body arrange themselves around.
    def pose(s, name): R0, t0 = s.p.objs[name]; return R0 @ expm(s.x["r_" + name]), t0 + s.x["t_" + name]
    def obj(s, name, pt): R, t = s.pose(name); q = jnp.asarray(pt, jnp.float32); return t + (jnp.einsum("tab,b->ta", R, q) if q.ndim == 1 else jnp.einsum("tab,tb->ta", R, q))
    def odir(s, name, v): R, _ = s.pose(name); q = jnp.asarray(v, jnp.float32); return jnp.einsum("tab,b->ta", R, q) if q.ndim == 1 else jnp.einsum("tab,tb->ta", R, q)
    def skin(s, pts): i, o = pts; return s.P[:, i] + jnp.einsum("tnab,nb->tna", s.R[:, i], o)

class Problem:
    def __init__(self, rig, L, hip, fps=30, loop=True, mass=70.0):
        self.rig, self.T, self.dt, self.loop, self.mass = rig, len(L), 1.0 / fps, loop, mass; self.L0 = jnp.asarray(L[:, :BODY], jnp.float32); self.h0 = jnp.asarray(hip, jnp.float32); self.off = jnp.asarray(rig.off[:BODY], jnp.float32); self.held = {}; self.objs = {}; self.terms = []; self.extra = {}; self.quiet = np.ones(self.T, np.float32); self.keep = np.full(BODY, 1.0); self.pts = []; self.blows = []; self.jolt = []; self.cut = 5.0; self.cuts = {}
        for b, (share, nxt, frac, spread) in SEG.items():
            j = rig.J[IX[b]]; a = (rig.J[IX[nxt]] - j) if nxt else np.array([0, 0.09, 0.02]) if b == "head" else (rig.J[IX["middle1" + b[-1]]] - j) * 0.9; d = a / np.linalg.norm(a); c = a * frac if nxt else a
            for e in (-1, 1): self.pts.append((b, c + d * spread * e, share * mass / 2))
    def hold(self, name, bone, R, t, points=()):
        """A tool fixed in a hand (or on the body): `R`, `t` place its frame on the bone; points = (place, kg) in the tool's frame."""
        self.held[name] = dict(bone=bone, R=np.asarray(R, float), t=np.asarray(t, float))
        for p, m in points: self.pts.append((bone, np.asarray(R) @ np.asarray(p, float) + t, m))
    def load(self, bone, off, kg):
        """Weight that a bone carries at a place on it."""
        self.pts.append((bone, np.asarray(off, float), kg))
    def pace(self, trunk=None, legs=None, arms=None, **named):
        """How fast each part may change its mind, in Hz: a heavy trunk slowly, hands quickly. Things that are free have a pace too, by name."""
        for v, names in ((trunk, ("hips", "spine", "chest", "chest2", "neck", "head", "clav")), (legs, ("thigh", "shin", "foot", "toe")), (arms, ("arm", "fore", "hand"))):
            if v is not None: self.cuts.update({n: v for n in names})
        self.cuts.update(named)
    def free(self, name, R, t, loose=(.10, .02), calm=1.0):
        """A thing with its own place: begins at R [T, 3, 3], t [T, 3] and may move from there by about `loose` (radians, rest units)."""
        T = self.T; self.objs[name] = (jnp.asarray(np.broadcast_to(R, (T, 3, 3)), jnp.float32), jnp.asarray(np.broadcast_to(t, (T, 3)), jnp.float32)); self.extra["r_" + name] = np.zeros((T, 3)); self.extra["t_" + name] = np.zeros((T, 3))
        self.add(1 / loose[0] ** 2 / 3, lambda s: s.x["r_" + name]); self.add(1 / loose[1] ** 2 / 3, lambda s: s.x["t_" + name]); self.add(calm / .02 ** 2, lambda s: self.diff2(s.x["r_" + name])); self.add(calm / .003 ** 2, lambda s: self.diff2(s.x["t_" + name]))
    def grip(self, name, side, R, t, when=None, firm=(.002, .035), roll=False, about=(0, 0, 0)):
        """The hand keeps its place on a free thing: R, t are the hand bone seen from the thing (one, or one per frame). roll leaves the hand free to turn round the
        thing's Y, or round a handle parallel to it whose middle is at `about`."""
        i = IX["hand" + side]; T = self.T; R, t = jnp.asarray(np.broadcast_to(R, (T, 3, 3)), jnp.float32), jnp.asarray(np.broadcast_to(t, (T, 3)), jnp.float32)
        if roll:
            about = jnp.asarray(np.asarray(about, float) * [1, 0, 1], jnp.float32); back = jnp.einsum("tba,tb->ta", R, (about - t) * jnp.array([1, 0, 1.0])); up = R[:, 1]      # the handle's middle and direction, seen from the hand
            self.add(1 / firm[0] ** 2, lambda s: s.P[:, i] + jnp.einsum("tab,tb->ta", s.R[:, i], back) - s.obj(name, t * jnp.array([0, 1.0, 0]) + about), when); self.add(1 / firm[1] ** 2, lambda s: jnp.einsum("tab,tb->ta", s.R[:, i], up) - s.odir(name, (0, 1, 0)), when); return
        self.add(1 / firm[0] ** 2, lambda s: s.P[:, i] - s.obj(name, t), when); self.add(1 / firm[1] ** 2, lambda s: (s.R[:, i] - jnp.einsum("tab,tbc->tac", s.pose(name)[0], R)).reshape(T, 9)[:, :6], when)
    def clear(self, pts, shape, name=None, gap=0.0, when=None, firm=.004):
        """Skin points stay out of a shape (metres): standing in the figure's frame, or moving with the free thing `name`."""
        S = self.rig.scale
        def f(s):
            q = s.skin(pts)
            if name is not None: R, t = s.pose(name); q = jnp.einsum("tba,tnb->tna", R, q - t[:, None])
            d = shape((q * S).reshape(-1, 3)).reshape(q.shape[:2]); return jnp.maximum(gap - d, 0)
        self.add(1 / firm ** 2, f, when)
    def apart(self, pts, gap=0.0, parts=("hips", "spine", "chest", "chest2"), firm=.006, when=None):
        """Skin points (arms, hands) stay out of the trunk or thighs."""
        S = self.rig.scale; tr = [trunk(self.rig, b) for b in parts]
        def f(s):
            q = s.skin(pts); out = []
            for b, c, a, lo, hi in tr: i = IX[b]; v = jnp.einsum("tba,tnb->tna", s.R[:, i], q - s.P[:, i, None]) - c; k = jnp.sqrt((v[..., 0] / a[0]) ** 2 + (v[..., 2] / a[1]) ** 2 + 1e-9); d = jnp.maximum((k - 1) * min(a), jnp.maximum(v[..., 1] - hi, lo - v[..., 1])); out.append(jnp.maximum(gap / S - d, 0))
            return jnp.concatenate(out, 1)
        self.add(1 / firm ** 2, f, when)
    def add(self, weight, fn, when=None):
        """fn(state) gives residuals [T] or [T, k]; `when` is a weight per frame."""
        self.terms.append((float(weight), fn, None if when is None else jnp.asarray(when, jnp.float32)))
    def hit(self, frame, bones=None):
        """A sudden stop at this frame. `bones` (such as ("clavR", "armR", "foreR", "handR")) keeps the jolt to the limb that strikes; without it the whole body feels it."""
        self.quiet[(frame) % self.T] = 0; self.blows.append(frame % self.T); self.jolt.append(np.ones(BODY) if bones is None else np.array([1.0 if n in bones else 0.0 for n in NAMES[:BODY]]))
    def follow(self, **bones):
        """How firmly bones keep to the recording (1 = normal)."""
        for k, v in bones.items():
            for i, n in enumerate(NAMES[:BODY]):
                if n == k or n[:-1] == k and n[-1] in "LR": self.keep[i] = v
    def fk(self, d, dp):
        L = self.L0 @ expm(d); R, P = [None] * BODY, [None] * BODY; R[0], P[0] = L[:, 0], self.h0 + dp
        for i in range(1, BODY): p = int(PAR[i]); R[i] = R[p] @ L[:, i]; P[i] = P[p] + R[p] @ self.off[i]
        return jnp.stack(R, 1), jnp.stack(P, 1)
    def curves(self):
        """Movement is described by smooth curves (nothing faster than `cut` Hz), plus a sharp change of direction at each blow."""
        n = self.T if self.loop else 2 * self.T; f = np.fft.rfftfreq(n, self.dt); H = jnp.asarray(1 / (1 + (f / self.cut) ** 4), jnp.float32); t = np.arange(self.T); kink = []
        for b in self.blows: d = np.abs((t - b + self.T / 2) % self.T - self.T / 2) * self.dt if self.loop else np.abs(t - b) * self.dt; kink.append(np.exp(-d / 0.07) - np.exp(-(d / 0.12) ** 2))
        self.kink = jnp.asarray(np.array(kink).reshape(len(kink), self.T), jnp.float32); self.limb = jnp.asarray(np.array(self.jolt).reshape(len(kink), BODY), jnp.float32)
        cuts = np.array([self.cuts.get(n, self.cuts.get(n[:-1], self.cut)) for n in NAMES[:BODY]]); Hb = jnp.asarray(1 / (1 + (f[:, None] / cuts[None]) ** 4), jnp.float32)[:, :, None]; own = {k: jnp.asarray(1 / (1 + (f / self.cuts.get(k[2:], self.cut)) ** 4), jnp.float32)[:, None] for k in self.extra if k[:2] in ("r_", "t_")}; own["dp"] = jnp.asarray(1 / (1 + (f / self.cuts.get("hips", self.cut)) ** 4), jnp.float32)[:, None]
        def soft(z, k=""):
            H_ = Hb if k == "d" else own.get(k, H.reshape((-1,) + (1,) * (z.ndim - 1)))
            if self.loop: return jnp.fft.irfft(jnp.fft.rfft(z, axis=0) * H_, n, axis=0)
            w = jnp.concatenate([z, z[::-1]], 0); return jnp.fft.irfft(jnp.fft.rfft(w, axis=0) * H_, n, axis=0)[: self.T]
        def old(z):
            if self.loop: return jnp.fft.irfft(jnp.fft.rfft(z, axis=0) * H.reshape((-1,) + (1,) * (z.ndim - 1)), n, axis=0)
            w = jnp.concatenate([z, z[::-1]], 0); return jnp.fft.irfft(jnp.fft.rfft(w, axis=0) * H.reshape((-1,) + (1,) * (z.ndim - 1)), n, axis=0)[: self.T]
        def real(v):
            out = {k: x if k.startswith("c_") else soft(x, k) for k, x in v.items() if not k.startswith("k_")}
            if len(kink): out["d"] = out["d"] + jnp.einsum("ht,hb,hbc->tbc", self.kink, self.limb, v["k_d"]); out["dp"] = out["dp"] + jnp.einsum("ht,hc->tc", self.kink, v["k_dp"])
            return out
        return real
    def diff2(self, x): return (jnp.roll(x, -1, 0) - 2 * x + jnp.roll(x, 1, 0)) if self.loop else jnp.concatenate([x[:1] * 0, x[2:] - 2 * x[1:-1] + x[:-2], x[:1] * 0])
    def build(self, support=None, effort=1.0, smooth=1.0, ref=1.0):
        rig = self.rig; nb = [IX[b] for b, _, _ in self.pts]; off = jnp.asarray(np.array([o for _, o, _ in self.pts]), jnp.float32); m = jnp.asarray(np.array([w for _, _, w in self.pts]), jnp.float32); nb = np.array(nb); below = np.zeros((BODY, len(nb)), np.float32)
        for q, b in enumerate(nb):
            i = int(b)
            while i >= 0: below[i, q] = 1; i = int(PAR[i])
        work = [i for i, n in enumerate(NAMES[:BODY]) if (n in LIMIT or n[:-1] in LIMIT)]; lim = jnp.asarray([LIMIT.get(NAMES[i], LIMIT.get(NAMES[i][:-1], 100)) for i in work], jnp.float32) * self.mass / 75; below = jnp.asarray(below[work]); work = np.array(work); quiet = jnp.asarray(self.quiet); keep = jnp.asarray(self.keep, jnp.float32); dt = self.dt; self.names = [NAMES[i] for i in work]
        J = rig.J; hinges = []
        for k, e in (("L", 1), ("R", -1)):
            d = J[IX["hand" + k]] - J[IX["fore" + k]]; d /= np.linalg.norm(d); u = np.array([0, 0, 1.0]) - d * d[2]; u /= np.linalg.norm(u); hinges.append((IX["arm" + k], IX["fore" + k], d, u, np.cross(d, u), 0.10, 0.62, 6.0)); d = J[IX["foot" + k]] - J[IX["shin" + k]]; d /= np.linalg.norm(d); u = np.array([0, 0, -1.0]) + d * d[2]; u /= np.linalg.norm(u); hinges.append((IX["thigh" + k], IX["shin" + k], d, u, np.cross(d, u), 0.03, 0.82, 4.0))
        wrists = [(IX["fore" + k], IX["hand" + k]) for k in "LR"]
        def parts(v):
            R, P = self.fk(v["d"], v["dp"]); s = State(self, R, P, v); out = {}
            out["ref"] = ref * (jnp.mean(jnp.sum(v["d"] ** 2, -1) * keep) * BODY / 0.10 + jnp.mean(jnp.sum(v["dp"] ** 2, -1)) / 0.0025 * 0.5)
            X = P[:, nb] + jnp.einsum("tnab,nb->tna", R[:, nb], off); A = self.diff2(X) / dt ** 2 * quiet[:, None, None]; F = m[None, :, None] * (A + jnp.array([0, G, 0.0])); M = jnp.cross(X, F); Pj = P[:, work]; tau = jnp.einsum("jn,tna->tja", below, M) - jnp.cross(Pj, jnp.einsum("jn,tna->tja", below, F)); out["effort"] = effort * jnp.mean(jnp.sum(tau ** 2, -1) / lim ** 2) * len(work) * 1.2; dtau = (jnp.roll(tau, -1, 0) - tau) * quiet[:, None, None] * jnp.roll(quiet, -1)[:, None, None]; out["ease"] = effort * jnp.mean(jnp.sum(dtau ** 2, -1) / lim ** 2) * len(work) * 6
            if support is not None:
                Ft, Mt = F.sum(1), M.sum(1); z = jnp.stack([Mt[:, 2] / Ft[:, 1], -Mt[:, 0] / Ft[:, 1]], -1); lo, hi, soft = support(s) if callable(support) else support; out["balance"] = jnp.mean((jnp.maximum(lo - z, 0) + jnp.maximum(z - hi, 0)) ** 2) / soft ** 2
            out["smooth"] = smooth * (jnp.mean(jnp.sum(self.diff2(v["d"]) ** 2, -1) * quiet[:, None]) * BODY / 0.03 ** 2 * 0.25 + jnp.mean(jnp.sum(self.diff2(v["dp"]) ** 2, -1)) / 0.004 ** 2 * 0.3)
            j = 0
            for a, f, d, u, h, lo, hi, w in hinges: q = jnp.einsum("tba,tbc,c->ta", R[:, a], R[:, f], jnp.asarray(d, jnp.float32)); j += w * jnp.mean((q @ jnp.asarray(h, jnp.float32)) ** 2) / 0.05 ** 2 + jnp.mean(hinge(lo, q @ jnp.asarray(u, jnp.float32)) ** 2 * ((q @ jnp.asarray(d, jnp.float32)) > 0)) / 0.05 ** 2 + jnp.mean(hinge(-(q @ jnp.asarray(d, jnp.float32)), hi) ** 2) / 0.05 ** 2
            for a, h_ in wrists: q = jnp.einsum("tba,tbc->tac", R[:, a], R[:, h_]); c = (jnp.trace(q, axis1=-2, axis2=-1) - 1) / 2; ax = J[h_] - J[a]; ax = jnp.asarray(ax / np.linalg.norm(ax), jnp.float32); bend = jnp.einsum("tab,b,a->t", q, ax, ax); j += jnp.mean(hinge(0.62, bend) ** 2) / 0.04 ** 2 + jnp.mean((1 - bend)) * 1.2
            out["joints"] = j
            for n, (w, fn, when) in enumerate(self.terms): r = fn(s); r = jnp.sum(r ** 2, -1) if r.ndim > 1 else r ** 2; out[f"t{n}"] = w * jnp.mean(r if when is None else r * when)
            return out, tau
        self.real = self.curves(); self.parts = jax.jit(parts); slow = ("effort", "ease", "balance", "smooth")
        # Contacts tighten from rough to exact while the physics fades in, so the solver never has to jump.
        def total(z, gain, firm): o = parts(self.real(z))[0]; return sum(x * (gain if k in slow else firm if k[0] == "t" and k[1:].isdigit() else 1.0) for k, x in o.items())
        self.grad = jax.jit(jax.value_and_grad(total)); return self
    def solve(self, steps=1500, lr=0.03, start=None, say=False):
        v = start or {"d": jnp.zeros((self.T, BODY, 3)), "dp": jnp.zeros((self.T, 3)), **{k: jnp.asarray(x, jnp.float32) for k, x in self.extra.items()}}
        if self.blows and "k_d" not in v: v["k_d"] = jnp.zeros((len(self.blows), BODY, 3)); v["k_dp"] = jnp.zeros((len(self.blows), 3))
        m = jax.tree_util.tree_map(jnp.zeros_like, v); u = jax.tree_util.tree_map(jnp.zeros_like, v)
        rate = {"d": 1.0, "dp": 0.35, "k_dp": 0.2}
        @jax.jit
        def go(c, i):
            v, m, u = c; f, g = self.grad(v, jnp.clip((i / steps - 0.05) / 0.35, 0.03, 1.0) ** 2, 10 ** (-3.0 * jnp.clip(1 - i / steps / 0.6, 0, 1))); g = jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x), g); size = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g))); u_ = jnp.minimum(1.0, 60.0 / (size + 1e-9)); g = jax.tree_util.tree_map(lambda x: x * u_, g); m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g); u = jax.tree_util.tree_map(lambda a, b: 0.995 * a + 0.005 * b * b, u, g); k = i / steps; r = lr * jnp.minimum(1, i / 40) * (0.5 + 0.5 * jnp.cos(jnp.pi * k)) + lr * 0.004; b1, b2 = 1 - 0.9 ** (i + 1), 1 - 0.995 ** (i + 1); v = {q: v[q] - r * (rate.get(q, 1.0) if q[:2] != "t_" else .35) * (m[q] / b1) / (jnp.sqrt(u[q] / b2) + 1e-6) for q in v}; return (v, m, u), f
        (v, _, _), hist = jax.lax.scan(go, (v, m, u), jnp.arange(steps, dtype=jnp.float32)); self.z = v; v = self.real(v); self.v = v; p, tau = self.parts(v); self.report = {k: round(float(x), 3) for k, x in p.items()}; self.tau = np.asarray(tau)
        if say:
            # The demands that are met worst, with the line of the job that makes them.
            big = sorted(self.report.items(), key=lambda q: -q[1])[:14]; print("  cost", round(float(hist[0]), 1), "->", round(float(hist[-1]), 1), "|", ", ".join(f"{k}{'@' + str(self.terms[int(k[1:])][1].__code__.co_firstlineno) + ':' + self.terms[int(k[1:])][1].__qualname__.split('.')[-1] if k[0] == 't' and k[1:].isdigit() else ''}={v:.2f}" for k, v in big))
        R, P = self.fk(v["d"], v["dp"]); self.state = State(self, R, P, v); L = np.tile(np.eye(3), (self.T, SOLID, 1, 1)); L[:, :BODY] = np.asarray(self.L0 @ expm(v["d"])); return L, np.asarray(self.h0 + v["dp"]).astype(np.float64)
def skinpts(rig, bones, n=60, grow=0.0):
    """Points on the body's skin, each riding on its own bone; `grow` (metres) moves them out, for clothes."""
    from rig import FW; I, O = [], []; tri = rig.tri; fn = np.cross(rig.V[tri[:, 1]] - rig.V[tri[:, 0]], rig.V[tri[:, 2]] - rig.V[tri[:, 0]]); N = np.zeros_like(rig.V); [np.add.at(N, tri[:, k], fn) for k in range(3)]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    for b in bones:
        k = b[-1] if b[-1] in "LR" else ""; m = b[:-1] if k else b; mine = [i for i, x in enumerate(NAMES) if x == b or m in ("arm", "fore") and x.startswith(m + "_") and x[-1] == k or m == "hand" and x[-1] == k and x[:-2] in ("thumb", "index", "middle", "ring", "pinky")]; v = np.where(FW[:, mine].sum(1) > .55)[0]
        if m == "arm": a = rig.J[IX["fore" + k]] - rig.J[IX[b]]; v = v[(rig.V[v] - rig.J[IX[b]]) @ a > .55 * (a @ a)]      # the shoulder end always touches the trunk
        V = rig.V[v] + N[v] * grow / rig.scale; keep = [0]; d = ((V - V[0]) ** 2).sum(1)
        for _ in range(min(n, len(V)) - 1): j = int(d.argmax()); keep.append(j); d = np.minimum(d, ((V - V[j]) ** 2).sum(1))
        I += [IX[b]] * len(keep); O.append(V[keep] - rig.J[IX[b]])
    return np.array(I), jnp.asarray(np.concatenate(O), jnp.float32)
_trunk = {}
def trunk(rig, b):
    """A bone of the trunk or a thigh as an oval column: (bone, middle, half widths, lowest, highest) in the bone's frame, rest units."""
    if (rig.name, b) not in _trunk:
        from rig import FW
        v = rig.V[FW[:, IX[b]] > .5] - rig.J[IX[b]]; lo, hi = np.percentile(v[:, 1], (4, 96)); c = np.array([(np.percentile(v[:, 0], 2) + np.percentile(v[:, 0], 98)) / 2, 0, (np.percentile(v[:, 2], 3) + np.percentile(v[:, 2], 97)) / 2]); a = np.array([(np.percentile(v[:, 0], 98) - np.percentile(v[:, 0], 2)) / 2, (np.percentile(v[:, 2], 97) - np.percentile(v[:, 2], 3)) / 2]); _trunk[(rig.name, b)] = (b, jnp.asarray(c, jnp.float32), tuple(float(x) for x in a), float(lo), float(hi))
    return _trunk[(rig.name, b)]
def cycle(L, hip, blend):
    """Closes a stretch of recording into a loop by cross-fading its tail into what came before its head. L and hip carry `blend` spare frames at the end."""
    from scipy.spatial.transform import Rotation as Rr
    n = len(L) - blend; w = np.linspace(0, 1, blend + 2)[1:-1]; w = w * w * (3 - 2 * w); A, H = L[:n].copy(), hip[:n].copy(); shift = hip[n:] - 0; q0, q1 = quat(L[n:]), quat(L[:blend]); s = np.sign((q0 * q1).sum(-1, keepdims=True)); q = q0 * s * (1 - w)[:, None, None] + q1 * w[:, None, None]; q /= np.linalg.norm(q, axis=-1, keepdims=True); A[:blend] = Rr.from_quat(q.reshape(-1, 4)).as_matrix().reshape(A[:blend].shape); H[:blend] = hip[n:] * (1 - w)[:, None] + hip[:blend] * w[:, None]; return A, H
def level(L, hip, spine=1.0, turn_to=0.0, tilt=1.0):
    """Faces the figure along +Z, puts it over the origin and scales how far it stoops (`spine`) and how far the pelvis tips (`tilt`)."""
    from scipy.spatial.transform import Rotation as Rr
    R0 = L[:, 0]; f = R0[:, :, 2].mean(0); a = np.arctan2(f[0], f[2]) - turn_to; c, s = np.cos(-a), np.sin(-a); Y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]); L = L.copy(); L[:, 0] = Y @ R0; h = hip - [hip[:, 0].mean(), 0, hip[:, 2].mean()]; h = h @ Y.T
    if tilt != 1.0:
        up = L[:, 0, :, 1]; ax = np.cross([0, 1.0, 0], up); n = np.linalg.norm(ax, axis=1, keepdims=True); a = np.arctan2(n[:, 0], up[:, 1]); L[:, 0] = Rr.from_rotvec(-ax / np.maximum(n, 1e-9) * (a * (1 - tilt))[:, None]).as_matrix() @ L[:, 0]
    if spine != 1.0:
        for b in ("spine", "chest", "chest2", "neck"): i = IX[b]; L[:, i] = Rr.from_rotvec(Rr.from_matrix(L[:, i]).as_rotvec() * spine).as_matrix()
    return L, h
def smooth_ref(L, hip, fps, cut=7.0, loop=True):
    """Takes camera noise out of a recording."""
    from scipy.signal import butter, sosfiltfilt; from scipy.spatial.transform import Rotation as Rr
    q = quat(L); 
    for t in range(1, len(q)): q[t] *= np.where((q[t] * q[t - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    sos = butter(2, cut / (fps / 2), output="sos"); n = min(len(q) - 1, 40); w = lambda x: np.concatenate([x[-n:], x, x[:n]]) if loop else x
    if loop: e = np.where((q[0] * q[-1]).sum(-1, keepdims=True) < 0, -1, 1); Q = np.concatenate([q[-n:] * e, q, q[:n] * e])
    else: Q = q
    Q = sosfiltfilt(sos, Q, axis=0); H = sosfiltfilt(sos, w(hip), axis=0)
    if loop: Q, H = Q[n:-n], H[n:-n]
    Q /= np.linalg.norm(Q, axis=-1, keepdims=True); return Rr.from_quat(Q.reshape(-1, 4)).as_matrix().reshape(L.shape), H
def set_arm(rig, L, side, out=12, fwd=12, flex=80, inward=25):
    """Gives one arm a plain working pose to start from: upper arm near the body, elbow bent (degrees)."""
    from scipy.spatial.transform import Rotation as Rr
    e = 1 if side == "L" else -1; a, f, h, c = (IX[n + side] for n in ("arm", "fore", "hand", "clav")); J = rig.J; d = J[h] - J[f]; d /= np.linalg.norm(d); u = np.array([0, 0, 1.0]) - d * d[2]; u /= np.linalg.norm(u); ax = np.cross(d, u); L[:, c] = np.eye(3); L[:, a] = (Rr.from_rotvec([-np.radians(fwd), 0, 0]) * Rr.from_rotvec([0, 0, -np.radians(32 - out) * e]) * Rr.from_rotvec(-d * np.radians(inward) * -e)).as_matrix(); L[:, f] = Rr.from_rotvec(ax * np.radians(flex)).as_matrix(); L[:, h] = np.eye(3); return L

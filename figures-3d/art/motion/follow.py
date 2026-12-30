"""The recording leads. A real person's movement goes onto a villager as it is: steps, hips, shifting weight, turning trunk, head, hesitations.
Only three things are corrected, and the correction itself is smooth and as small as possible:
  - the hands really hold the tool, and the tool does its work (the blade runs along the ground, the hammer lands on the iron),
  - a foot that stands does not slide, and nothing goes through the ground,
  - tool and hands stay out of the body.
Nothing here saves effort, calms the trunk or slows anything down: that is what made the first movements look dead.

    f = Film(rig, "film_scythe_a")                    a movement read out of a film (watch.py) or a recording, on this villager's skeleton
    f.loops(4, 9)                                     which stretches close into a loop by themselves
    L, h, go = f.stretch(2.1, 6.4)                    one of them, closed; `go` is how far the person gets each time round
    p = Lead(rig, L, h, go); p.stand(); ...; L, h = p.settle()
"""
import json
import numpy as np, jax, jax.numpy as jnp
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation as Rr
from rig import IX, NAMES, SOLID, BODY, PAR, quat, carry
from bvh import take, Dream
from solve import Problem, State, hinge, unit, skinpts
TRUNK = ("hips", "spine", "chest", "chest2", "neck", "head"); HEEL, BALL = np.array((0, -.079, -.05)), np.array((0, -.016, .03))
def flow(q):
    """Quaternions without sudden changes of sign along time."""
    q = q.copy(); s = np.sign((q[1:] * q[:-1]).sum(-1)); s[s == 0] = 1; q[1:] *= np.cumprod(s, 0)[..., None]; return q
def yaw(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def deg(R): return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
class Film:
    last = ""
    def __init__(self, rig, name, fps=60, calm=9.0, trunk=7.0):
        """`calm`: anything faster than this many Hz is the camera's noise, not the person (hands and feet; `trunk` for the rest)."""
        if name.startswith(("film_", "dream:")): d = Dream(name.replace("dream:", ""), 1)
        else: d = take(name)
        every = max(1, int(1 / d.dt / 60 + .01)); fr = np.arange(1, d.n, every); n = len(fr); L, h = carry(rig, d, fr); src = 1 / d.dt / every; q = flow(quat(L)); w = lambda x, c: sosfiltfilt(butter(2, min(c, src * .45) / (src / 2), output="sos"), x, axis=0)
        slow = [IX[k] for k in TRUNK + ("clavL", "clavR")]; Q = w(q, calm); Q[:, slow] = w(q[:, slow], trunk); H = w(h, trunk); t = np.arange(n) / src; self.fps, self.rig, self.name = fps, rig, name; T = int((n - 1) / src * fps) + 1; u = np.arange(T) / fps
        Q = CubicSpline(t, Q, axis=0)(u); Q /= np.linalg.norm(Q, axis=-1, keepdims=True); self.L = Rr.from_quat(Q.reshape(-1, 4)).as_matrix().reshape(T, SOLID, 3, 3); self.h = CubicSpline(t, H, axis=0)(u); self.T = T; self.secs = T / fps; self.sure = None
        if name.startswith("film_"): z = np.load(__import__("pathlib").Path(__file__).resolve().parents[1] / "build/dreams" / f"{name}.npz"); self.sure = np.stack([np.interp(u, t, z["stand"][:, k]) for k in range(4)], 1)
        if name.startswith("film_"): self.nape()
        elif not name.startswith(("dream:", "craft:", "hold:")): self.unbend()
        self.soles(); Film.last = name
    def nape(self, share=.5):
        """From a single camera the reader pushes necks 15 to 35 degrees too far forward while the face still looks the right way: a turtle's neck. Nobody in a motion-capture suit
        holds it so. The head keeps its direction against the chest, and the neck takes `share` of the bend between them, as necks do."""
        i, j = IX["neck"], IX["head"]; H = self.L[:, i] @ self.L[:, j]; lean = lambda M: np.degrees(np.arctan2(M[:, 2, 1], M[:, 2, 2])); was = np.median(lean(self.L[:, i])); N = Rr.from_rotvec(Rr.from_matrix(H).as_rotvec() * share).as_matrix()
        self.L[:, j] = np.einsum("tba,tbc->tac", N, H); self.L[:, i] = N; print(f"   {self.name}: neck bent {was:.0f} degrees against the chest, now {np.median(lean(N)):.0f}; the head stays at {np.median(lean(H)):.0f}")
    def unbend(self, walk=14.0, stand=8.0):
        """The converted recordings of several people never straighten a knee: waiting for a bus subject 40 has both bent by 25 degrees, and others walk with 30 where a standing leg has
        10 to 15 when the other one passes. That is the zero position of their suit, not the person, and it made everybody look a little crouched. The surplus is measured where the leg
        ought to be nearly straight and taken off every knee; the way from hip to ankle keeps its direction and becomes longer, and the hips rise by as much. Who sits stays as he is."""
        from scipy.ndimage import gaussian_filter1d
        rig, S, f = self.rig, self.rig.scale, self.fps; R, P = rig.fk(self.L, self.h); knee, axis = {}, {}; tall = np.clip((self.h[:, 1] / rig.J[IX["hips"]][1] - .78) / .10, 0, 1)
        for k in "LR":
            u, v = P[:, IX["shin" + k]] - P[:, IX["thigh" + k]], P[:, IX["foot" + k]] - P[:, IX["shin" + k]]; u /= np.linalg.norm(u, axis=1, keepdims=True); v /= np.linalg.norm(v, axis=1, keepdims=True); knee[k] = np.degrees(np.arccos(np.clip((u * v).sum(1), -1, 1))); n = np.cross(u, v) + R[:, IX["thigh" + k], :, 0] * .02 * np.sign((np.cross(u, v) * R[:, IX["thigh" + k], :, 0]).sum(1).mean()); axis[k] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
        way = np.gradient(gaussian_filter1d(self.h, 6, axis=0), 1 / f, axis=0) * [1, 0, 1] * S; v = np.linalg.norm(way, axis=1); go = way / (v[:, None] + 1e-6); A, B = P[:, IX["footL"]], P[:, IX["footR"]]; gap = ((A - B) * go).sum(1); pass_ = [t for t in np.flatnonzero(np.sign(gap[1:]) != np.sign(gap[:-1])) if v[t] > .35]; on_ = [knee["L"][t] if A[t, 1] < B[t, 1] else knee["R"][t] for t in pass_]
        slow = lambda X: np.linalg.norm(np.gradient(X, 1 / f, axis=0), axis=1) * S < .10; calm = slow(A) & slow(B) & (v < .15) & (tall > .9); told = []
        if len(on_) >= 3: told.append(np.median(on_) - walk)
        if calm.sum() > f: told.append(np.median(np.minimum(knee["L"], knee["R"])[calm]) - stand)
        more = float(np.clip(np.mean(told), 0, 24)) if told else 0.0
        if more < 3: return self
        foot = lambda R, P: np.min([P[:, IX[b + k]][:, 1] + (R[:, IX[b + k]] @ o)[:, 1] for k in "LR" for b, o in (("foot", HEEL), ("toe", BALL))], 0); low = foot(R, P); hips = R[:, IX["hips"]]
        for k in "LR":
            q = knee[k]; less = more * q ** 2 / (q ** 2 + (.6 * more) ** 2) * tall; a = np.radians(less / 2)[:, None]; th = Rr.from_rotvec(axis[k] * a).as_matrix() @ R[:, IX["thigh" + k]]; sh = Rr.from_rotvec(-axis[k] * a).as_matrix() @ R[:, IX["shin" + k]]; t_ = lambda A, B: np.einsum("tba,tbc->tac", A, B); self.L[:, IX["thigh" + k]], self.L[:, IX["shin" + k]], self.L[:, IX["foot" + k]] = t_(hips, th), t_(th, sh), t_(sh, R[:, IX["foot" + k]])
        R, P = rig.fk(self.L, self.h); up = gaussian_filter1d(low - foot(R, P), 2.0, mode="nearest"); self.h = self.h.copy(); self.h[:, 1] += up; print(f"   {self.name}: knees never straight, {more:.0f} degrees taken off; the hips rise by {np.median(up) * S * 100:.1f} cm"); return self
    def soles(self, still=.16):
        """Every recording has its own idea of how a foot lies on its bone. While a foot really stands, its sole is made to lie level; the same small turn is
        then given to it all the time, so that nobody walks on tiptoe or on their heels and the hips need not make up for it."""
        S = self.rig.scale; self.level = {}
        for k in "LR":
            for bone, pts in (("foot", (("foot", HEEL), ("toe", BALL))), ("toe", (("toe", BALL),))):
                R, P = self.rig.fk(self.L, self.h); on = np.ones(self.T, bool)
                for b, o in pts: X = P[:, IX[b + k]] + R[:, IX[b + k]] @ o; v = np.linalg.norm(np.gradient(X, 1 / self.fps, axis=0), axis=1) * S; on &= v < still
                if on.sum() < 12: continue
                i = IX[bone + k]; m = np.einsum("tba,b->ta", R[on, i], np.array([0, 1.0, 0])); m = np.median(m, 0); m /= np.linalg.norm(m); a = np.degrees(np.arccos(np.clip(m[1], -1, 1))); self.level[bone + k] = round(float(a), 1)
                if a > 32: continue
                from rig import turn; Q = turn(np.array([0, 1.0, 0]), m); self.L[:, i] = self.L[:, i] @ Q
                if bone == "foot": j = IX["toe" + k]; self.L[:, j] = Q.T @ self.L[:, j]
    def rises(self, bone, L=None, h=None):
        """How far the front of a bone points above the horizon, in degrees, frame by frame."""
        R, _ = self.rig.fk(self.L if L is None else L, self.h if h is None else h); return np.degrees(np.arcsin(np.clip(R[:, IX[bone], 1, 2], -1, 1)))
    def upright(self, t0, t1, lean=2.0, gaze=-3.0):
        """Every recorded person has a zero position of their own, and with some it is off: a whole walk leaning back and looking at the sky. If the trunk leans back or the
        face points up on average between t0 and t1, both are set right by a constant angle; everything they do remains. The arms keep their direction."""
        s = slice(int(t0 * self.fps), int(t1 * self.fps)); rx = lambda a: Rr.from_rotvec([np.radians(a), 0, 0]).as_matrix(); c = np.median(self.rises("chest2")[s])
        if c > 6:
            R, _ = self.rig.fk(self.L, self.h); arms = {k: R[:, IX["arm" + k]].copy() for k in "LR"}
            for b in ("spine", "chest", "chest2"): self.L[:, IX[b]] = self.L[:, IX[b]] @ rx((c - lean) / 3)
            R, _ = self.rig.fk(self.L, self.h)
            for k in "LR": self.L[:, IX["arm" + k]] = np.einsum("tba,tbc->tac", R[:, IX["clav" + k]], arms[k])
        u = np.median(self.rises("head")[s])
        if u > 5 or gaze < -5:
            for b in ("neck", "head"): self.L[:, IX[b]] = self.L[:, IX[b]] @ rx((u - gaze) / 2)
        if c > 6 or u > 5: print(f"   {self.name}: set right, trunk leant back {c:.0f} degrees, face pointed up {u:.0f}, now {np.median(self.rises('chest2')[s]):.0f} and {np.median(self.rises('head')[s]):.0f}")
        return self
    def bridge(self, bones, t0, t1):
        """Where an arm is hidden behind the body the reader invents something, and a stroke turned into a whip. From t0 to t1 these bones take the shortest smooth way from what
        they did before to what they do afterwards."""
        from scipy.interpolate import CubicHermiteSpline
        a, b, n = int(t0 * self.fps), int(t1 * self.fps), 5
        for k in bones:
            i = IX[k]; q = flow(quat(self.L[:, i:i + 1]))[:, 0]; q = CubicHermiteSpline([a, b], [q[a], q[b]], [(q[a] - q[a - n]) / n * .7, (q[b + n] - q[b]) / n * .7], axis=0)(np.arange(a, b + 1)); self.L[a:b + 1, i] = Rr.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
        return self
    def turned(self, a):
        """Turns the whole recording about the vertical (radians)."""
        Y = yaw(a); self.L[:, 0] = Y @ self.L[:, 0]; self.h = self.h @ Y.T; return self
    def soothe(self, bones, t0, t1, cut=2.5, edge=.3):
        """Where the camera lost sight of an arm the reader guesses, and the guess jumps: slower there, between t0 and t1."""
        t = np.arange(self.T) / self.fps; w = np.clip(np.minimum(t - t0 + edge, t1 + edge - t) / edge, 0, 1); w = (w * w * (3 - 2 * w))[:, None]; sos = butter(2, cut / (self.fps / 2), output="sos")
        for b in bones: i = IX[b]; q = flow(quat(self.L[:, i:i + 1]))[:, 0]; q = q * (1 - w) + sosfiltfilt(sos, q, axis=0) * w; self.L[:, i] = Rr.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
        return self
    def floor(self, calm=.35):
        """Levels the ground: the reader lets people rise and sink by a few centimetres when they walk about."""
        R, P = self.rig.fk(self.L, self.h); low = np.min([P[:, IX[b]][:, 1] + (R[:, IX[b]] @ BALL)[:, 1] for b in ("toeL", "toeR")], 0); from scipy.ndimage import gaussian_filter1d
        self.h = self.h.copy(); self.h[:, 1] -= gaussian_filter1d(low, calm * self.fps, mode="nearest"); return self
    def facing(self, t0=None, t1=None):
        """Which way the hips face on average (radians from +Z)."""
        s = slice(None if t0 is None else int(t0 * self.fps), None if t1 is None else int(t1 * self.fps)); f = self.L[s, 0, :, 2].mean(0); return np.arctan2(f[0], f[2])
    def loops(self, lo, hi, step=3, n=8, say=True, within=None):
        """Pairs of moments that look alike, in place and in speed, so that the stretch between them closes by itself. Prints (from, to, how far off)."""
        R, P = self.rig.fk(self.L, self.h); ix = [IX[b] for b in ("chest2", "head", "armL", "foreL", "handL", "armR", "foreR", "handR", "thighL", "shinL", "footL", "thighR", "shinR", "footR")]; X = P[:, ix] - self.h[:, None] * [1, 0, 1]; V = np.gradient(X, 1 / self.fps, axis=0); F = np.concatenate([X, V * .18], -1).reshape(self.T, -1); k = np.arange(0, self.T, step); a0, a1 = within or (0, self.secs); found = []
        for i in k:
            if not a0 <= i / self.fps <= a1: continue
            j = k[(k >= i + lo * self.fps) & (k <= min(i + hi * self.fps, a1 * self.fps, self.T - 1))]
            if len(j): e = np.sqrt(((F[j] - F[i]) ** 2).reshape(len(j), len(ix), 6).sum(-1).mean(-1)); found += [(float(e_), i / self.fps, j_ / self.fps) for e_, j_ in zip(e, j)]
        found.sort(); out = []
        for e, a, b in found:
            if all(abs(a - x) + abs(b - y) > .35 for _, x, y in out): out.append((e, a, b))
            if len(out) == n: break
        if say: print("   closes by itself:", ", ".join(f"{a:.2f}-{b:.2f} ({b - a:.1f}s, off {e * 100:.0f} cm)" for e, a, b in out))
        return out
    def strides(self, lo=1.6, hi=3.4, within=None, say=True):
        """The best stretch of walking or running: it repeats, goes straight and keeps its heading. Turns the film so that it leads along +Z; returns (from, to)."""
        best = None
        for e, a, b in self.loops(lo, hi, step=1, n=60, say=False, within=within):
            i, j = int(a * self.fps), int(b * self.fps); d = (self.h[j] - self.h[i]) * [1, 0, 1]; way = np.linalg.norm(d); u = d / (way + 1e-9); f = self.L[i:j, 0, :, 2].mean(0) * [1, 0, 1]; f /= np.linalg.norm(f); off = np.abs((self.h[i:j] - self.h[i]) @ np.array([u[2], 0, -u[0]])); cost = e * 100 + 60 * (1 - f @ u) + off.max() * 40 - 1.2 * (b - a) + 100 * (way < .5)
            if best is None or cost < best[0]: best = (cost, a, b, e, way, np.degrees(np.arccos(np.clip(f @ u, -1, 1))), np.arctan2(u[0], u[2]))
        if best is None: raise SystemExit(f"{self.name}: nobody walks there")
        _, a, b, e, way, aslant, turn = best; self.turned(-turn)
        if say: print(f"   {self.name} {a:.2f}-{b:.2f}: {way * self.rig.scale / (b - a):.2f} m/s, off by {e * 100:.0f} cm, {aslant:.0f} degrees aslant")
        return a, b
    def slower(self, k):
        """The same movement in `k` times the time: for somebody whose tool is longer than the recorded person's. Never use it to make anybody faster."""
        n = int(round(self.T * k)); x = np.linspace(0, self.T - 1, n); i = np.minimum(x.astype(int), self.T - 2); u = x - i; D = Rr.from_matrix(np.einsum("tnba,tnbc->tnac", self.L[:-1], self.L[1:]).reshape(-1, 3, 3)).as_rotvec().reshape(self.T - 1, SOLID, 3)
        self.L = self.L[i] @ Rr.from_rotvec((D[i] * u[:, None, None]).reshape(-1, 3)).as_matrix().reshape(n, SOLID, 3, 3); self.h = CubicSpline(np.arange(self.T), self.h, axis=0)(x); self.sure = None if self.sure is None else self.sure[np.round(x).astype(int)]; self.T, self.secs = n, n / self.fps
    def leave_out(self, a0, a1, b0, b1, fade=.4):
        """Cuts a piece out of the middle of a recording: from somewhere between a0 and a1 seconds on to somewhere between b0 and b1, where pose and movement fit best. For somebody who
        stands; over `fade` seconds the one flows into the other. Returns the two moments."""
        f, n = self.fps, int(fade * self.fps); use = [IX[k] for k in ("hips", "spine", "chest", "chest2", "neck", "head", "clavL", "armL", "foreL", "clavR", "armR", "foreR", "handR", "thighL", "shinL", "thighR", "shinR")]; q = lambda t: self.L[t:t + n:4][:, use]
        A, B = range(int(a0 * f), int(a1 * f), 2), range(int(b0 * f), int(b1 * f), 2); qa, qb = {t: q(t) for t in A}, {t: q(t) for t in B}; far = lambda X, Y: float(np.mean(deg(np.einsum("tnba,tnbc->tnac", X, Y)))); cost, a, b = min((far(qa[i], qb[j]), i, j) for i in A for j in B)
        u = (np.arange(n) + .5) / n; u = u * u * (3 - 2 * u); D = Rr.from_matrix(np.einsum("tnba,tnbc->tnac", self.L[a:a + n], self.L[b:b + n]).reshape(-1, 3, 3)).as_rotvec().reshape(n, SOLID, 3); mix = self.L[a:a + n] @ Rr.from_rotvec((D * u[:, None, None]).reshape(-1, 3)).as_matrix().reshape(n, SOLID, 3, 3)
        self.L = np.concatenate([self.L[:a], mix, self.L[b + n:]]); self.h = np.concatenate([self.h[:a], self.h[a:a + n] * (1 - u[:, None]) + self.h[b:b + n] * u[:, None], self.h[b + n:]]); self.sure = None if self.sure is None else np.concatenate([self.sure[:a], self.sure[b:]]); self.T = len(self.L); self.secs = self.T / f; print(f"   {self.name}: {a / f:.2f} to {b / f:.2f} s left out; the two ends differ by {cost:.0f} degrees a joint"); return a / f, b / f
    def stretch(self, t0, t1, blend=.4, travel=True, home=False):
        """From t0 to t1 as a loop. Its end runs over into what came before its beginning. Returns L, hips and how far one round takes the person."""
        f = self.fps; a, T, n = round(t0 * f), round((t1 - t0) * f), round(blend * f); assert a + T <= self.T, f"{self.name} is only {self.secs:.1f}s"; n = min(n, a); L, h = self.L[a:a + T].copy(), self.h[a:a + T].copy()
        go = (self.h[a + T - 1] - self.h[a - 1 if a else 0]) * [1, 0, 1] if travel else np.zeros(3)
        if home:      # who waits wanders about and ends somewhere else. Way and turn back are shared out over all the steps he takes anyway; drawn back in half a second he slid
            D = (h[-1] - self.h[max(a - 1, 0)]) * [1, 0, 1]; f0, f1 = L[-1, 0][:, 2], self.L[max(a - 1, 0), 0][:, 2]; turn_ = np.arctan2(f0[0], f0[2]) - np.arctan2(f1[0], f1[2]); turn_ = np.arctan2(np.sin(turn_), np.cos(turn_)); v = np.linalg.norm(np.gradient(h * [1, 0, 1], axis=0), axis=1); v = np.convolve(np.pad(v, 9, "edge"), np.hanning(21)[1:-1] / np.hanning(21).sum(), "valid"); s = np.cumsum(v + .15 * v.mean()); s = (s / s[-1])[:, None]; h -= D * s; L[:, 0] = Rr.from_rotvec(-turn_ * s * [0, 1.0, 0]).as_matrix() @ L[:, 0]; print(f"   {self.name}: {np.linalg.norm(D) * self.rig.scale * 100:.0f} cm and {abs(np.degrees(turn_)):.0f} degrees back home, step by step")
        if n > 1:      # the last `n` frames lean over to the frames that led up to the beginning
            w = np.linspace(0, 1, n + 2)[1:-1]; w = (w * w * (3 - 2 * w))[:, None]; q0, q1 = quat(L[-n:]), quat(self.L[a - n:a]); s = np.sign((q0 * q1).sum(-1, keepdims=True)); q = q0 * (1 - w[..., None]) + q1 * s * w[..., None]; q /= np.linalg.norm(q, axis=-1, keepdims=True); L[-n:] = Rr.from_quat(q.reshape(-1, 4)).as_matrix().reshape(n, SOLID, 3, 3); h[-n:] = h[-n:] * (1 - w) + (self.h[a - n:a] + go) * w
        self.cut, self.over = (a, T), n; return L, h, go
    def stretch_both(self, t0, t1, blend, tail):
        """The same for a loop that must turn round quickly: the seam is shared between its end, which leans over to what came before the beginning, and its beginning, which still comes out of what
        followed the end. So it has the time of both and jerks half as hard."""
        f = self.fps; a, T = round(t0 * f), round((t1 - t0) * f); n, m = min(round(blend * f), a), min(round(tail * f), self.T - a - T); L, h = self.L[a:a + T].copy(), self.h[a:a + T].copy(); w = np.linspace(0, 1, n + m + 2)[1:-1]; w = w * w * (3 - 2 * w)
        def mix(A, B, ha, hb, w): q0, q1 = quat(A), quat(B); s = np.sign((q0 * q1).sum(-1, keepdims=True)); w = w[:, None]; q = q0 * (1 - w[..., None]) + q1 * s * w[..., None]; q /= np.linalg.norm(q, axis=-1, keepdims=True); return Rr.from_quat(q.reshape(-1, 4)).as_matrix().reshape(len(A), SOLID, 3, 3), ha * (1 - w) + hb * w
        L[-n:], h[-n:] = mix(L[-n:], self.L[a - n:a], h[-n:], self.h[a - n:a], w[:n])
        if m: L[:m], h[:m] = mix(self.L[a + T:a + T + m], L[:m], self.h[a + T:a + T + m], h[:m], w[n:])
        self.cut, self.over = (a, T), n; return L, h, np.zeros(3)
    def part(self, x):
        """Any other curve over the recording, cut and closed in the same way."""
        (a, T), n = self.cut, self.over; y = np.array(x[a:a + T], float)
        if n > 1: w = np.linspace(0, 1, n + 2)[1:-1]; w = (w * w * (3 - 2 * w)).reshape((-1,) + (1,) * (y.ndim - 1)); y[-n:] = y[-n:] * (1 - w) + x[a - n:a] * w
        return y
    def fingers(self, L, sides="LR", when=None, more=1.0):
        """The fingers as the film shows them: how far every joint is bent, between a flat hand and a fist. `when` is a weight per frame."""
        from fingers import local, POSES; from rig import FING; z = np.load(__import__("pathlib").Path(__file__).resolve().parents[1] / "build/dreams" / f"{self.name}.npz"); nm = [str(k) for k in z["names"]]; R = z["R"].astype(float); src = float(z["fps"]); t = np.arange(len(R)) / src; u = np.arange(self.T) / self.fps; bent = lambda a, b: np.degrees(np.arccos(np.clip((np.einsum("tab,tab->t", R[:, nm.index(a)], R[:, nm.index(b)]) - 1) / 2, -1, 1))); sos = butter(2, 5 / (src / 2), output="sos")
        for k in sides:
            s_ = "Left" if k == "L" else "Right"; flat, fist = local(self.rig, k, "flat"), local(self.rig, k, "fist"); lo, hi = POSES["flat"][0], POSES["fist"][0]
            for i, f in enumerate(FING):
                chain = [s_ + "Hand"] + [f"{s_}Hand{f.capitalize()}{q}" for q in ((1, 2, 3) if f == "thumb" else (1, 2, 3, 4))]; chain = chain if f == "thumb" else [chain[1], chain[2], chain[3], chain[4]]
                for q in range(3):
                    a = bent(chain[q], chain[q + 1]); a = np.interp(u, t, sosfiltfilt(sos, a)); w = ((a - 8) / 45 if f == "thumb" else (a * more - lo[i - 1][q]) / (hi[i - 1][q] - lo[i - 1][q])); w = np.clip(self.part(w[:, None])[:, 0], -.1, 1.0); n = f"{f}{q + 1}{k}"; q0, q1 = Rr.from_matrix(flat[n]), Rr.from_matrix(fist[n]); d = (q0.inv() * q1).as_rotvec(); M = (q0 * Rr.from_rotvec(d[None] * w[:, None])).as_matrix(); i_ = IX[n]
                    if when is None: L[:, i_] = M
                    else: v = Rr.from_matrix(L[:, i_]); e = (v.inv() * Rr.from_matrix(M)).as_rotvec(); L[:, i_] = (v * Rr.from_rotvec(e * np.asarray(when)[:, None])).as_matrix()
        return L
    def surely(self): a, T = self.cut; return None if self.sure is None else self.sure[a:a + T]
class Lead(Problem):
    """Keeps to the recording and bends it only where something real asks for it."""
    def __init__(self, rig, L, hip, go=(0, 0, 0), fps=60, loop=True, trunk=40.0, legs=5.0, arms=.7, clav=6.0, treadmill=False):
        """`treadmill`: the hips are given on the spot and the ground runs away under them by `go` each round."""
        super().__init__(rig, L, hip, fps, loop, 70.0); self.go = np.asarray(go, float); self.trend = np.arange(len(L))[:, None] / len(L) * self.go * (1.0 if treadmill else 0.0); self.L_, self.h_ = L, hip; self.cut = 6.0; self.pace(3.0, 6.0, 8.0, clav=5.0)
        self.follow(**{**{b: trunk for b in TRUNK}, "neck": trunk, "head": trunk}, clav=clav, thigh=legs, shin=legs, foot=legs * .4, toe=legs, arm=arms, fore=arms, hand=arms * 1.5); self.firm = []
    def rounds(self, X):
        """The path of a point over three rounds of the loop: before, this one, after."""
        return np.concatenate([X - self.go, X, X + self.go]) if self.loop else X
    def stand(self, sure=None, still=.22, off=.42, least=.14, say=True, soft=.004, low=None):
        """Finds out when heel and ball of each foot rest on the ground in the recording, and keeps them from sliding or sinking for just that long.
        `low`: whatever is lower than so many metres stands as well, unless it still travels fast; some recordings let the foot slide on for half a step after it has landed."""
        S, T, fps = self.rig.scale, self.T, 1 / self.dt; R, P = self.rig.fk(self.L_, self.h_); told = []; self.steps = {}
        for k, o in (("L", 0), ("R", 2)):
            tops = []
            for n, off_, c in (("foot", HEEL, 0), ("toe", BALL, 1)):
                i = IX[n + k]; X = P[:, i] + np.einsum("tab,b->ta", R[:, i], off_) + self.trend; X3 = self.rounds(X); v = np.linalg.norm(np.gradient(X3[:, [0, 2]], self.dt, axis=0), axis=1) * S; g = np.hanning(9); g /= g.sum(); v = np.convolve(np.pad(v, 4, "edge"), g, "valid"); p3 = np.tile(sure[:, o + c], 3 if self.loop else 1) if sure is not None else np.ones(len(v)); on = np.zeros(len(v), bool); now = False
                for t in range(len(v)): now = (v[t] < (off if now else still)) and p3[t] > (.15 if now else .35); on[t] = now
                if low is not None: on |= (X3[:, 1] * S < low) & (v < .95)
                tops.append((n, i, off_, X3, on))
            for n, i, off_, X3, on in tops:
                e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); runs = [[a, b] for a, b in zip(e[::2], e[1::2])]; joined = []
                for r in runs:      # a foot that only trembles has not been lifted
                    if joined and r[0] - joined[-1][1] < .10 * fps and np.linalg.norm(X3[joined[-1][0]:joined[-1][1], ::2].mean(0) - X3[r[0]:r[1], ::2].mean(0)) * S < .05: joined[-1][1] = r[1]
                    else: joined.append(r)
                for r in joined:      # a heel that is already coming up, or not quite down yet, is not on the ground, however slowly it travels
                    y = X3[r[0]:r[1], 1]; near = np.flatnonzero(y < np.percentile(y, 40) + .008 / S)
                    if len(near): r[1] = r[0] + int(near[-1]) + 1; r[0] += int(near[0])
                runs = [r for r in joined if r[1] - r[0] >= least * fps]; w3, goal = np.zeros(len(X3)), np.zeros((len(X3), 2))
                for a, b in runs: m = X3[a:b, ::2]; goal[a:b] = np.median(m, 0); ramp = np.minimum(np.minimum(np.arange(b - a) + 1, np.arange(b - a)[::-1] + 1) / 4, 1); w3[a:b] = np.maximum(w3[a:b], ramp)
                s_ = slice(T, 2 * T) if self.loop else slice(None); w, goal = w3[s_], goal[s_] - self.trend[:, ::2]; self.add(1 / soft ** 2, (lambda n_, o_, g_: lambda s: s.at(n_, o_)[:, jnp.array([0, 2])] - g_)(n + k, off_, jnp.asarray(goal, jnp.float32)), w); self.add(1 / soft ** 2, (lambda n_, o_: lambda s: s.at(n_, o_)[:, 1])(n + k, off_), w); self.add(1 / .003 ** 2, (lambda n_, o_: lambda s: jnp.minimum(s.at(n_, o_)[:, 1], 0))(n + k, off_)); told.append(f"{n}{k} {w.mean() * 100:.0f}%"); self.steps[n + k] = (w, goal)
            # Where a leg is a little too long, the knee bends. Without this the solver tipped the foot onto its edge instead, up to 36 degrees.
            both = np.minimum(self.steps["foot" + k][0], self.steps["toe" + k][0]); self.add(1 / .03 ** 2, (lambda n_: lambda s: jnp.maximum(jnp.abs(s.dir(n_, (1.0, 0, 0))[:, 1]) - .14, 0))("foot" + k), both)
        if say: print("   on the ground:", ", ".join(told)); return self
    def build(self, smooth=1.0, ref=1.0):
        rig = self.rig; keep = jnp.asarray(self.keep, jnp.float32); J = rig.J; hinges = []
        for k in "LR":
            d = J[IX["hand" + k]] - J[IX["fore" + k]]; d /= np.linalg.norm(d); u = np.array([0, 0, 1.0]) - d * d[2]; u /= np.linalg.norm(u); hinges.append((IX["arm" + k], IX["fore" + k], d, u, np.cross(d, u), 0.06, 0.70, 6.0)); d = J[IX["foot" + k]] - J[IX["shin" + k]]; d /= np.linalg.norm(d); u = np.array([0, 0, -1.0]) + d * d[2]; u /= np.linalg.norm(u); hinges.append((IX["thigh" + k], IX["shin" + k], d, u, np.cross(d, u), 0.01, 0.85, 2.0))
        wrists = [(IX["fore" + k], IX["hand" + k]) for k in "LR"]
        def parts(v):
            R, P = self.fk(v["d"], v["dp"]); s = State(self, R, P, v); out = {}
            out["ref"] = ref * (jnp.mean(jnp.sum(v["d"] ** 2, -1) * keep) * BODY / 0.10 + jnp.mean(jnp.sum(v["dp"] ** 2, -1)) / 0.0025 * 2.0)
            # What must be smooth is the correction, never the movement.
            out["smooth"] = smooth * (jnp.mean(jnp.sum(self.diff2(v["d"]) ** 2, -1)) * BODY / 0.03 ** 2 * 0.25 + jnp.mean(jnp.sum(self.diff2(v["dp"]) ** 2, -1)) / 0.004 ** 2 * 0.3); j = 0
            for a, f, d, u, h, lo, hi, w in hinges: q = jnp.einsum("tba,tbc,c->ta", R[:, a], R[:, f], jnp.asarray(d, jnp.float32)); j += w * jnp.mean((q @ jnp.asarray(h, jnp.float32)) ** 2) / 0.05 ** 2 * .3 + jnp.mean(hinge(lo, q @ jnp.asarray(u, jnp.float32)) ** 2 * ((q @ jnp.asarray(d, jnp.float32)) > 0)) / 0.05 ** 2 + jnp.mean(hinge(-(q @ jnp.asarray(d, jnp.float32)), hi) ** 2) / 0.05 ** 2
            for a, h_ in wrists: q = jnp.einsum("tba,tbc->tac", R[:, a], R[:, h_]); ax = J[h_] - J[a]; ax = jnp.asarray(ax / np.linalg.norm(ax), jnp.float32); bend = jnp.einsum("tab,b,a->t", q, ax, ax); j += jnp.mean(hinge(0.55, bend) ** 2) / 0.04 ** 2
            out["joints"] = j
            for n, (w, fn, when) in enumerate(self.terms): r = fn(s); r = jnp.sum(r ** 2, -1) if r.ndim > 1 else r ** 2; out[f"t{n}"] = w * jnp.mean(r if when is None else r * when)
            return out, jnp.zeros(1)
        self.real = self.curves(); self.parts = jax.jit(parts)
        def total(z, gain, firm): o = parts(self.real(z))[0]; return sum(x * (firm if k[0] == "t" and k[1:].isdigit() else 1.0) for k, x in o.items())
        self.grad = jax.jit(jax.value_and_grad(total)); return self
    def settle(self, steps=1500, lr=.02, say=True, smooth=1.0, ref=1.0):
        self.build(smooth, ref); L, h = self.solve(steps, lr, say=say); return L, h
def in_place(X, go):
    """Takes the walking out of a path: the village moves the person along instead."""
    return X - np.arange(len(X))[:, None] / len(X) * go
def likeness(rig, L0, h0, L, h, fps, go=0.0):
    """How much of the real movement is left: the villager's against the recording's. 1.00 means as lively as the real person."""
    out = {}; S = rig.scale; (R0, P0), (R, P) = rig.fk(L0, h0), rig.fk(L, h); w = lambda R_, b: deg(np.einsum("tba,tbc->tac", R_[:-1, IX[b]], R_[1:, IX[b]])).mean() * fps; v = lambda P_, b: np.linalg.norm(np.diff(P_[:, IX[b]], axis=0), axis=1).mean() * fps * S
    for k, f in (("hips", v), ("handL", v), ("handR", v), ("footL", v), ("footR", v)): out[k] = (f(P, k), f(P0, k))
    for k in ("chest2", "head"): out[k + "°"] = (w(R, k), w(R0, k))
    out["bent"] = max(float(np.percentile(deg(np.einsum("tba,tbc->tac", R0[:, IX[b]], R[:, IX[b]])), 95)) for b in ("hips", "chest2", "head")); return out
def tell(rig, like):
    tell.last = like
    print("   alive (villager / real person): " + ", ".join(f"{k} {a:.2f}/{b:.2f}" if b < 10 else f"{k} {a:.0f}/{b:.0f}" for k, (a, b) in ((k, v) for k, v in like.items() if k != "bent")) + f"; trunk and head bent by at most {like['bent']:.0f}° against the recording")

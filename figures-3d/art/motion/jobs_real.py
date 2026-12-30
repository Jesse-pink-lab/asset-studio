"""Work taken from films of people who really do it (watch.py reads the film, follow.py keeps to it). Whatever stands here goes before the older, invented versions.

FILMS says which film and which stretch, so that dev/beside.py can show the villager next to the real person.
"""
import numpy as np, jax.numpy as jnp
from rig import IX, SOLID
from jobs import J, wrist, blend_fingers, thing, ease
from solve import skinpts, hinge
from follow import Film, Lead, in_place, likeness, tell, yaw, BALL, HEEL
import perform
def file(rig, job, L, H, fps, props=(), events=None):
    """Files the clip together with where it comes from and how much of the real movement is left in it; art/motion/alive.py judges that."""
    ev = dict(events or {}); like = getattr(tell, "last", None)
    if like is not None: ev["like"] = {k: [round(float(x), 3) for x in v] if isinstance(v, tuple) else round(float(v), 1) for k, v in like.items()}
    ev["from"] = Film.last; tell.last = None; perform.file(rig, job, L, H, fps, props, ev)
import grips, grasp, jobs_tools      # (its grips are used too)
FILMS = {}
def lay(rig, f, L, h, go, sure=None):
    """Puts a stretch where the village wants it: the way the person gets along is +Z, the middle of the path over the origin, the soles on the ground."""
    R, P = rig.fk(L, h); low = np.minimum(*[(P[:, IX[b]] + np.einsum("tab,b->ta", R[:, IX[b]], o))[:, 1] for b, o in (("toeL", BALL), ("toeR", BALL))]); h = h.copy(); h[:, 1] -= np.percentile(low, 30); c = in_place(h, go).mean(0) * [1, 0, 1]; return h - c
def straight(f, t0, t1):
    """Turns the film so that the person advances along +Z."""
    a, b = int(t0 * f.fps), min(int(t1 * f.fps), f.T - 1); d = f.h[b] - f.h[a]; way = np.arctan2(d[0], d[2]); f.turned(-way); return way
def outward(rig):
    """Which way the skin looks at every point of the standing figure."""
    fn = np.cross(rig.V[rig.tri[:, 1]] - rig.V[rig.tri[:, 0]], rig.V[rig.tri[:, 2]] - rig.V[rig.tri[:, 0]]); N = np.stack([np.bincount(rig.tri.ravel(), np.repeat(fn[:, k], 3), len(rig.V)) for k in range(3)], 1); return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def close(rig, L, held, w=None):
    """Closes the fingers round what the hands hold."""
    for g in held: blend_fingers(L, [g], np.ones((len(L), 1)) if w is None else w)
    return L

# ---- The mower -----------------------------------------------------------------------------
FILMS["scythe"] = dict(film="film_scythe_b", at=(1.30, 7.85))
def snath(y):
    """Where the middle of the scythe's shaft is, y metres from the lower grip (models/hand.ts)."""
    return np.array([0, y, -.038 - .022 * np.sin((y + 1.1) * 1.83)])
MOWERS = {"farmer": (3.10, 7.50)}      # two men mow side by side: the second has other strokes of the same film
def scythe(rig, job):
    """Mowing, from the film of an old man who cuts a high meadow with an old scythe: a quick cut from the right to the left out of hips and trunk, a slower way back over the
    stubble, now and then a small step ahead. The first version came from a teacher who showed the stroke without grass, and it looked like a dance.
    The camera stood behind him, where the line from hand to hand is seen well, but his grips stand off from the shaft; so the shaft keeps his rhythm but turns between
    the ends a mower's shaft has. One camera cannot tell how far ahead the hands are either: the trunk carries the scythe, and the right hand goes where the turning chest takes it.
    The blade begins beside him with its tip ahead and ends in front of him to the left, never behind his heels."""
    S, fps = rig.scale, 60; F = FILMS["scythe"]; span = MOWERS.get(rig.name, F["at"]); f = Film(rig, F["film"], calm=9, trunk=7); f.floor(.6); way = straight(f, *span); L, h, go = f.stretch(*span, blend=.5); h = lay(rig, f, L, h, go); T = len(L); R, P = rig.fk(L, h)
    p = Lead(rig, L, h, go, fps, trunk=50.0, arms=.4, clav=5.0); p.stand(f.surely(), low=.022)
    # High grass hides his feet in the film, and what the reader guessed there was a runner's kick, 37 cm up. Nobody lifts a foot over stubble while the blade goes round: it is pushed on, low.
    from follow import HEEL, BALL
    for k in "LR":
        for n, off, top in (("foot", HEEL, .075), ("toe", BALL, .045)): p.add(1 / .008 ** 2, lambda s, i=IX[n + k], o=off, top=top: jnp.maximum(s.P[:, i, 1] + jnp.einsum("tab,b->ta", s.R[:, i], J(o))[:, 1] - top / S, 0))
    gR, gL = grips.get(rig, "scythe_R"), grips.get(rig, "crook_L"); palm = lambda k, g: P[:, IX["hand" + k]] + np.einsum("tab,b->ta", R[:, IX["hand" + k]], -np.asarray(g.R).T @ (np.asarray(g.t) * [1, 0, 1]) / S); a, b = palm("R", gR), palm("L", gL); u = (b - a) * [1, 0, 1]
    from scipy.ndimage import gaussian_filter1d; soft = lambda x, n=4: gaussian_filter1d(np.concatenate([x - (x[-1:] - x[:1]) * 0, x, x]), n, axis=0)[len(x):2 * len(x)]
    turn = np.unwrap(np.arctan2(u[:, 0], u[:, 2])); k = np.fft.rfftfreq(T, 1 / fps); turn = np.fft.irfft(np.fft.rfft(turn) / (1 + (k / 4.0) ** 6), T); lo, hi = np.percentile(turn, [2, 98]); turn = np.radians(84) + (turn - lo) / (hi - lo) * np.radians(104); lean = np.radians(51); blade_y = .012 / S; print(f"   the shaft turns from {np.degrees(turn.min()):.0f} to {np.degrees(turn.max()):.0f} degrees")
    speed = np.gradient(turn) * fps; back = np.clip(-speed / np.abs(speed).max() * 3.0, 0, 1); back = gaussian_filter1d(back, 5, mode="wrap"); high = blade_y + .060 / S * back
    up = np.stack([np.sin(turn) * np.sin(lean), np.full(T, np.cos(lean)), np.cos(turn) * np.sin(lean)], 1); x = np.cross(up, [0, 1.0, 0]); x /= np.linalg.norm(x, axis=1, keepdims=True); R0 = np.stack([x, up, np.cross(x, up)], 2); yaw_ = 1.25 * soft(np.unwrap(np.arctan2(R[:, IX["chest2"], 0, 2], R[:, IX["chest2"], 2, 2]))); gx, gz = -.15 / S, .50 / S; t0 = P[:, 0] + np.stack([gx * np.cos(yaw_) + gz * np.sin(yaw_), 0 * yaw_, gz * np.cos(yaw_) - gx * np.sin(yaw_)], 1); t0[:, 1] = high + (1.10 * np.cos(lean) + .038 * np.sin(lean)) / S
    p.free("scythe", R0, t0, loose=(.20, .06), calm=.3); p.cuts["scythe"] = 7.0; p.add(1 / .07 ** 2, lambda s: s.odir("scythe", (0, 1.0, 0)) - J(up))
    p.grip("scythe", "R", gR.R, gR.t / S, firm=(.002, .05), roll=True); p.grip("scythe", "L", gL.R, gL.t / S + snath(.47) / S, firm=(.002, .05), roll=True, about=snath(.47) / S)
    heel, tip = J(np.array([0, -1.10, -.038]) / S), J(np.array([.78, -1.10 + .10 * np.sin(np.radians(47)), -.038 - .10 * np.cos(np.radians(47))]) / S)
    for q in (heel, tip): p.add(1 / .006 ** 2, lambda s, q=q: s.obj("scythe", q)[:, 1] - J(high)); p.add(1 / .002 ** 2, lambda s, q=q: jnp.minimum(s.obj("scythe", q)[:, 1] - .004 / S, 0)); p.add(1 / .03 ** 2, lambda s, q=q: jnp.minimum(s.obj("scythe", q)[:, 2] - s.P[:, 0, 2] + .06 / S, 0))
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), .015); p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL", "thighR", "shinL", "shinR"], 44, .030), grasp.rod(.018, (0, -1.05, -.040), (0, .60, -.044)), "scythe"); p.clear(skinpts(rig, ["head", "neck", "chest2"], 26, .03), grasp.rod(.02, (0, .05, -.058), (0, .60, -.040)), "scythe"); p.clear(skinpts(rig, ["shinL", "shinR", "footL", "footR", "toeL", "toeR"], 60, .040), grasp.union(grasp.rod(.020, (0, -1.10, -.038), (0, .10, -.054)), grasp.rod(.022, (0, -1.10, -.038), (.40, -1.066, -.088))), "scythe", firm=.0025); wrist(p, 62)      # boots are thicker than feet
    L, H = p.settle(1800); Rs, ts = thing(p, "scythe"); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); w = lambda q: (ts + np.einsum("tab,b->ta", Rs, np.asarray(q))) * S; he, ti = w(heel), w(tip); v = np.linalg.norm(np.diff(ti, axis=0), axis=1) * fps; cut = speed[1:] > .5; print(f"   blade {he[:, 1].min() * 100:.1f} to {he[:, 1].max() * 100:.1f} cm at the heel, {ti[:, 1].min() * 100:.1f} to {ti[:, 1].max() * 100:.1f} at the tip; the tip cuts at up to {v[cut].max():.1f} m/s and comes back at up to {v[speed[1:] < -.3].max():.1f}; heel at most {(H[:, 2] * S - he[:, 2]).max() * 100:.0f} cm behind the hips; gets ahead {np.linalg.norm(go) * S:.2f} m in {T / fps:.2f}s")
    close(rig, L, (gL, gR)); file(rig, job, L, in_place(H, go), fps, dict(propA=(Rs, in_place(ts, go))), dict(speed=float(np.linalg.norm(go) * S / (T / fps)), way=float(way)))

# ---- The smith -----------------------------------------------------------------------------
FILMS["hammer"] = dict(film="film_smith_round", at=(1.25, 34.0))
# Where his things stand, in metres from the spot where he works the fire, seen so that he strikes facing the open side of the smithy (+Z, a little to his left).
FORGE = dict(kerb=-.32, high=.70, fire=(-1.10, .76, -.28), face=.86, strike=(.285, .60), turn=15.0, rest=(-.215, .755, -.235), rests=(-.62, 0, .78))
BLOWS = [7.42, 8.08, 8.73, 9.35, 9.97, 10.57, 11.13, 12.62, 13.18, 16.80, 17.40, 18.00, 18.55, 19.10]; LIGHT = [14.80, 20.98, 21.53, 22.03, 22.57, 23.03, 23.57, 24.07, 24.67, 25.57, 26.10, 26.63, 27.20]; TURNS = [(11.45, 11.95, 1), (13.55, 14.15, 0), (19.55, 20.15, 1), (24.85, 25.35, 0)]
def letting_go(x, tight, loose=.4):
    """Weight per frame for something that is let go while x falls from 1 to 0: from `tight` metres of play to `loose` ones, evenly. Faded out linearly it holds on until
    the last hundredth and then everything jumps."""
    return np.where(x > 1e-4, (tight / loose) ** (2 * (1 - np.clip(x, 0, 1))), 0)
def hammer(rig, job):
    """A smith's whole round, from one uninterrupted film: he lets go of the bellows, draws the iron from the fire, turns, picks up the hammer on the way, strikes
    seven times, turns the iron, taps, strikes again, smooths it with a dozen light blows, puts the hammer back, and is at the fire again with his hand at the bellows."""
    S, fps = rig.scale, 60; F = FILMS["hammer"]; t0, t1 = F["at"]; f = Film(rig, F["film"], calm=12, trunk=8); f.soothe(("clavR", "armR", "foreR", "handR"), 29.15, 29.9, 2.0); f.floor(); f.turned(np.pi); L, h, go = f.stretch(t0, t1, blend=1.2, travel=False); T = len(L); R, P = rig.fk(L, h); t = np.arange(T) / fps + t0; at = lambda x: int(round((x - t0) * fps)) % T
    between = lambda a, b, e=.18: ease(t, a - e, a) - ease(t, b, b + e); p = Lead(rig, L, h, go, fps, trunk=30.0, arms=.5, clav=4.0); p.pace(3.0, 5.0, 9.0, clav=6.0, tongs=6.0); p.stand(f.surely())
    gh, gt, gp = grips.get(rig, "hammer_R"), grips.get(rig, "tongs_mid_L"), grips.get(rig, "toggle1_R"); Rh, th = gh.tool(); th = th - Rh @ [0, -.024 / S, 0]; p.hold("hammer", "handR", Rh, th); face, head = (0, .27 / S, .055 / S), (0, .27 / S, 0); palm = lambda k: P[:, IX["hand" + k]] + np.einsum("tab,b->ta", R[:, IX["hand" + k]], (rig.J[IX["middle1" + k]] - rig.J[IX["hand" + k]]) * .8); PL, PR = palm("L"), palm("R")
    # The iron: on the anvil under the hammer, or in the coals; on the way between them the tongs point where his hand points them.
    top, thick = FORGE["face"] / S, .014 / S; side = sum((1 if to else -1) * ease(t, a, b) for a, b, to in TURNS); on = ease(t, 5.55, 6.25) - ease(t, 27.55, 28.45); hot = np.clip(1 - ease(t, 1.70, 2.15) + ease(t, 31.15, 31.75), 0, 1); hits = [at(x) - 2 for x in BLOWS]; taps = [at(x) - 1 for x in LIGHT]; every = sorted(hits + taps); deep = .014 / S + (.026 - .014) / S * np.sin(np.clip(side, 0, 1) * np.pi / 2)
    fore = PR - P[:, IX["foreR"]]; fore[:, 1] = 0; fore /= np.linalg.norm(fore, axis=1, keepdims=True); reach = PR + fore * .262 / S; Q0 = np.array(FORGE["strike"]) / S; Q = np.array([reach[i][[0, 2]] for i in every]); print("   the recorded hammer lands round", (Q.mean(0) * S).round(3), "give or take", (Q.std(0) * S).round(3)); Q = Q0 + (Q - Q.mean(0)) * .35; from scipy.interpolate import PchipInterpolator
    spot = PchipInterpolator(np.r_[every[0] - 300, every, every[-1] + 300], np.r_[Q[:1], Q, Q[-1:]], axis=0)(np.arange(T)); W = np.stack([spot[:, 0], top + deep, spot[:, 1]], 1); mid = W - np.stack([0 * t, deep / 2, 0 * t], 1); fire = np.array(FORGE["fire"]) / S
    rec = np.einsum("tab,bc->tac", R[:, IX["handL"]], gt.tool()[0])[:, :, 1]; rec = rec * [1, 0, 1] + np.outer(np.clip(rec[:, 1], -.45, .12), [0, 1.0, 0]); rec /= np.linalg.norm(rec, axis=1, keepdims=True); goal = np.where(hot[:, None] > .5, fire, mid); aim = goal - PL; far = np.linalg.norm(aim, axis=1); aim /= far[:, None]; level = aim * [1, 0, 1]; level /= np.linalg.norm(level, axis=1, keepdims=True); level[:, 1] = -.035; aim = np.where(hot[:, None] > .5, aim, level); w = np.maximum(on, hot)[:, None]; D = rec * (1 - w) + aim * w; from scipy.ndimage import gaussian_filter1d; D = gaussian_filter1d(D, 5, axis=0, mode="wrap"); D /= np.linalg.norm(D, axis=1, keepdims=True)
    u0 = np.array([0, 1.0, 0]) - D * D[:, 1:2]; u0 /= np.linalg.norm(u0, axis=1, keepdims=True); s0 = np.cross(D, u0); a = np.pi - np.clip(side, 0, 1) * np.pi / 2; X = u0 * np.cos(a)[:, None] + s0 * np.sin(a)[:, None]; R0 = np.stack([X, D, np.cross(X, D)], 2); slide = .115 / S; tip = np.clip(gaussian_filter1d(far, 20, mode="wrap") + slide, .50 / S, .605 / S); C = np.stack([0 * t, tip, 0 * t], 1); start = np.where((on > .5)[:, None], mid - D * tip[:, None], PL - D * slide); start = gaussian_filter1d(start, 6, axis=0, mode="wrap")
    p.free("tongs", R0, start, (.25, .06), calm=.3); p.grip("tongs", "L", gt.R, gt.t / S + [0, slide, 0], firm=(.0025, .07)); above = mid + np.outer(1 - on, [0, .16 / S, 0]); p.add(1 / .003 ** 2, lambda s: s.obj("tongs", C) - J(above), letting_go(on, .003)); p.add(1 / .015 ** 2, lambda s: s.odir("tongs", (0, 1.0, 0))[:, 1] + .035, letting_go(on, .015, .6))
    def off_anvil(s):      # tongs and iron over the block of the anvil: not below its face
        out = []
        for y in (.34, .40, .46, .52, .58, .64): q = s.obj("tongs", (0, y / S, 0)) * S; over = jnp.clip((.275 - jnp.abs(q[:, 0] - FORGE["strike"][0])) / .02, 0, 1) * jnp.clip((.09 - jnp.abs(q[:, 2] - FORGE["strike"][1])) / .02, 0, 1); out.append(over * jnp.minimum(q[:, 1] - FORGE["face"] - .006, 0))
        return jnp.stack(out, 1)
    p.add(1 / .003 ** 2, off_anvil); p.add(1 / .10 ** 2, lambda s: s.odir("tongs", (1, 0, 0)) - J(X), on); p.add(1 / .03 ** 2, lambda s: s.obj("tongs", (0, .62 / S, 0)) - J(fire), letting_go(hot, .03))
    kerb = FORGE["high"] / S; p.add(1 / .006 ** 2, lambda s: jnp.minimum(s.obj("tongs", (0, .30 / S, 0))[:, 1] - kerb - .03 / S, 0) * (s.obj("tongs", (0, .30 / S, 0))[:, 0] < FORGE["kerb"] / S), 1 - on)
    # The blows: at the moments of the film, face flat, as hard as his hand came down; it springs back a little.
    n = len(every); k = T / n; two = np.zeros(T); two[[q % T for h_ in every for q in (h_, h_ + 1)]] = 1; first = np.zeros(T); first[every] = 1; v = np.zeros(T); fast = np.gradient(PR[:, 1]) * fps * S
    for h_ in every: v[h_] = np.clip(-fast[max(0, h_ - 14):h_ + 1].min() * 1.6, 1.8, 6.4)
    # Every blow is a fall: from as high as his fist went, evenly faster until it hits. Read from the fist alone the head was fastest three pictures too early and braked before the iron.
    # A light tap comes from the wrist, half as high.
    fall_, mine, above_, roof = np.zeros(T), np.zeros(T), np.zeros(T), np.full(T, 9.0)
    for h_ in every:
        up_ = PR[np.arange(h_ - 30, h_ + 1) % T, 1] * S; hard = h_ in hits; H_, N_ = float(np.ptp(up_)) + (.42 if hard else .22), 13 if hard else 12; q = np.arange(1, N_ + 1); k_ = (h_ - q) % T; fall_[k_] = W[h_ % T, 1] + H_ * (1 - (1 - q / N_) ** 2) / S; mine[k_] = np.where(q <= 7, 1.0, np.clip(1 - (q - 7) / (N_ - 6), .1, 1)); above_[k_] = np.where(q <= 3, 1.0, np.where(q <= 6, .08, 0)); v[h_] = 2 * H_ / N_ * fps; k_ = (h_ - np.arange(1, 22)) % T; roof[k_] = W[h_ % T, 1] * S + H_ + .04
    p.add(k / .003 ** 2, lambda s: s.tool("hammer", face) - J(W), two); p.add(k / .08 ** 2, lambda s: s.tdir("hammer", (0, 0, 1)) - J([0, -1, 0]), two); p.add(k / .8 ** 2, lambda s: (lambda x: ((x - jnp.roll(x, 1, 0)) * fps)[:, 1] + J(v / S))(s.tool("hammer", face)), first); p.add(k / .35 ** 2, lambda s: (lambda x: ((jnp.roll(x, -1, 0) - x) * fps)[:, 1] - J(np.roll(v, 1) * .30 / S))(s.tool("hammer", face)), np.roll(first, 1)); limb = ("clavR", "armR", "foreR", "handR"); [p.hit(q, limb) for h_ in every for q in (h_, h_ + 1)]
    p.add(k / .018 ** 2, lambda s: s.tool("hammer", face)[:, 1] - J(fall_), mine); p.add(k / .035 ** 2, lambda s: (s.tool("hammer", face) - J(W)) * J([1.0, 0, 1.0]), above_);      # it comes in an arc and is over the iron only at the end
    p.add(1 / .03 ** 2, lambda s: jnp.maximum(s.tool("hammer", face)[:, 1] - J(roof / S), 0))
    p.add(1 / .7 ** 2, lambda s: (lambda x: jnp.maximum((x - jnp.roll(x, 1, 0))[:, 1] * fps * S - 3.6, 0))(s.tool("hammer", face)))
    held = between(4.80, 28.62, .02); busy = between(5.6, 28.0, .3); p.add(1 / .006 ** 2, lambda s: jnp.minimum(s.tool("hammer", face)[:, 1] - top - .004 / S, 0), busy * (1 - np.clip(sum(np.exp(-((np.arange(T) - h_) / 3.0) ** 2) for h_ in every), 0, 1)))
    # Picking the hammer up from the kerb of the hearth and putting it back there, standing on its face.
    y = np.array(FORGE["rests"], float); y /= np.linalg.norm(y); z = np.array([0, -1.0, 0]); H0 = np.stack([np.cross(y, z), y, z], 1); g0 = np.array(FORGE["rest"]) / S - H0 @ np.array([0, 0, 0]); take_ = sum(np.exp(-((t - x) / .10) ** 2) for x in (4.80, 28.62)); kk = T / take_.sum()
    p.add(kk / .004 ** 2, lambda s: s.tool("hammer", (0, 0, 0)) - J(g0), take_); p.add(kk / .05 ** 2, lambda s: s.tdir("hammer", (0, 1, 0)) - J(y), take_); p.add(kk / .07 ** 2, lambda s: s.tdir("hammer", (0, 0, 1)) - J(z), take_)
    # The bellows' handle: a wooden toggle on a chain. The fist lies level round it, whichever way it turns.
    pull = np.clip(1 - ease(t, 1.62, 1.80) + ease(t, 29.85, 30.05), 0, 1); bar = np.asarray(gp.R).T @ np.array([1.0, 0, 0]); p.add(1 / .10 ** 2, lambda s: s.dir("handR", bar)[:, 1], pull); mid_ = (rig.J[IX["middle1R"]] - rig.J[IX["handR"]]) * .8; p.add(1 / .015 ** 2, lambda s: s.at("handR", J(mid_)) - J(PR), pull); p.add(1 / .025 ** 2, lambda s: s.P[:, IX["foreR"]] - J(P[:, IX["foreR"]]), pull)      # he reaches up beside his head and draws the cord down to his shoulder, elbow out: hand and elbow stay where the film has them
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 24, .004), .03); p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL", "thighR"], 40, .05), grasp.rod(.02, (0, -.13, 0), (0, .3, 0)), "tongs"); wrist(p, 62)
    L, H = p.settle(2200); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); q = np.asarray(p.state.tool("hammer", face)); print("   blows miss by", [float((np.linalg.norm(q[i] - W[i]) * 1000 * S).round(1)) for i in every], "mm at", [float((-(q[i] - q[i - 1])[1] * fps * S).round(1)) for i in every], "m/s")
    Rs, ts = thing(p, "tongs"); from perform import carried; Rm, tm = carried(rig, L, H, p.held["hammer"]); away = np.linalg.norm(tm[[at(4.80), at(28.62)]] - g0, axis=1) * S * 1000; on_ = (held > .5); Rm, tm = np.where(on_[:, None, None], Rm, H0), np.where(on_[:, None], tm, g0); print(f"   hammer taken and laid down within {away.round(1)} mm; iron on the anvil within {np.abs((ts + np.einsum('tab,tb->ta', Rs, C) - mid)[on > .99] * S * 1000).max():.1f} mm")
    w3 = np.stack([held * (1 - pull), pull, np.clip(1 - held - pull, 0, 1)], 1); w3 = gaussian_filter1d(w3, 4, axis=0, mode="wrap"); from jobs import loosen; blend_fingers(L, [gh, gp, loosen(rig, gh, -26, -40, thumb=-14)], w3 / w3.sum(1, keepdims=True)); close(rig, L, (gt,)); place = np.einsum("tab,b->ta", rig.fk(L, H)[0][:, IX["handR"]], np.asarray(gp.tool()[1])) + rig.fk(L, H)[1][:, IX["handR"]]
    file(rig, job, L, H, fps, dict(propA=(Rm, tm), propB=(Rs, ts)), dict(hits=[i / fps for i in hits], taps=[i / fps for i in taps], place=[FORGE["strike"][0], FORGE["face"], FORGE["strike"][1]], way=float(np.pi) * -1, film="hammer", pull=[float(x) for x in np.where(pull > .5, place[:, 1] * S, 0)[::6].round(3)]))

# ---- The storyteller -----------------------------------------------------------------------
FILMS["tell"] = dict(film="film_story_a", at=(2.50, 20.85))
def tell_(rig, job, seat_=.46):
    """Telling a story, sitting: from the film of a real storyteller before his listeners. One hand draws the story in the air, the other rests on the thigh;
    he holds a microphone there, our man his mug. Eighteen seconds without a repeat."""
    from jobs import seat
    S, fps = rig.scale, 60; F = FILMS["tell"]; t0, t1 = F["at"]; f = Film(rig, F["film"], calm=9, trunk=7); way = f.facing(t0, t1); f.turned(-way); L, h, go = f.stretch(t0, t1, blend=.7, travel=False); T = len(L); L, h = seat(rig, L, h, seat_); R, P = rig.fk(L, h)
    p = Lead(rig, L, h, go, fps, trunk=60.0, arms=2.0, clav=12.0, legs=2.0); p.stand(f.part(f.sure) > .3, soft=.006)
    gm = grips.get(rig, "mug_L"); c = np.asarray(gm.tool()[1]); i = IX["handL"]; at0 = P[:, i] + np.einsum("tab,b->ta", R[:, i], c); up = np.einsum("tab,b->ta", R[:, i], np.asarray(gm.tool()[0])[:, 0]); a = np.arctan2(-up[:, 2], up[:, 0]); from scipy.ndimage import gaussian_filter1d; a = np.unwrap(a); m_ = np.median(a); a = m_ + np.clip(gaussian_filter1d(a, 14, mode="wrap") - m_, -.6, .6); print(f"   the mug turns with his hand, by {np.degrees(np.ptp(a)):.0f} degrees in all"); R0 = np.stack([yaw(q) for q in a])
    from scipy.signal import find_peaks; ur = np.arange(T) / fps; near_ = lambda x: (ur - x + T / fps / 2) % (T / fps) - T / fps / 2; vr = gaussian_filter1d(np.linalg.norm(np.gradient(P[:, IX["handR"]], axis=0), axis=1) * fps * S, 12, mode="wrap"); pk = find_peaks(vr, distance=int(3.6 * fps))[0]; pk = np.sort(pk[np.argsort(-vr[pk])[:3]]) / fps; w_ = np.clip(sum(ease(near_(x), -.55, -.10) - ease(near_(x), .25, .85) for x in pk), 0, 1); print("   lifts the mug a little at", pk.round(1), "s")
    at0 = at0 + w_[:, None] * np.array([0, .040, .016]) / S; tilt_ = np.radians(9) * w_; o_, c1, s1 = 0 * tilt_, np.cos(tilt_), np.sin(tilt_); R0 = np.einsum("tab,tbc->tac", R0, np.stack([np.stack([o_ + 1, o_, o_], 1), np.stack([o_, c1, -s1], 1), np.stack([o_, s1, c1], 1)], 1)); two_ = np.clip(sum(ease(near_(x + 2.1), -.7, 0) - ease(near_(x + 2.1), .7, 1.5) for x in pk), 0, 1); turns_ = 2 * np.pi * ur / (T / fps)
    for k, ph, sg in (("L", .6, 1), ("R", 2.1, -1)):
        goal_ = P[:, IX["shin" + k], 0] + (sg * .030 * two_ + .011 * np.sin(4 * turns_ + ph) + .007 * np.sin(9 * turns_ + 2 * ph)) / S; p.add(1 / .008 ** 2, lambda s, k=k, goal_=goal_: s.P[:, IX["shin" + k], 0] - J(goal_))
    p.free("mug", R0, at0, (.12, .03), calm=.4); p.grip("mug", "L", gm.R, gm.t / S, firm=(.003, .08)); p.add(1 / .05 ** 2, lambda s: s.odir("mug", (0, 1, 0)) - J(R0[:, :, 1]))
    hands = skinpts(rig, ["foreL", "handL", "foreR", "handR"], 40, .004); p.apart(hands, .004, ("hips", "spine", "chest", "chest2")); p.apart(hands, .012, ("thighL", "thighR"), .004); foot = skinpts(rig, ["thighL"], 40, .012); p.clear(foot, grasp.moved(grasp.cup(.043, .125), t=(0, -.062, 0)), "mug", gap=.004); wrist(p, 62)
    L, H = p.settle(1500); told = likeness(rig, p.L_, p.h_, L, H, fps); tell(rig, told); f.fingers(L, "R"); close(rig, L, (gm,)); Rm, tm = thing(p, "mug"); print(f"   mug tilts by at most {np.degrees(np.arccos(np.clip(Rm[:, 1, 1], -1, 1))).max():.0f} degrees")
    file(rig, "tell" if job.startswith("tell") else job, L, H, fps, dict(propA=(Rm, tm)), dict(way=float(way), film="tell"))

# ---- People who stand, wait and talk -------------------------------------------------------
# Every villager gets somebody else's way of standing. Waiting for a bus is waiting for anything; the two who talk in 18_08 and 19_08 really talked with each
# other and stay in step here too. (recording, from, to)
STANDING = {
    ("farmer2", "rest"): ("40_11", 19.80, 31.55), ("carter2", "rest"): ("40_10", 40.50, 50.40), ("carter", "rest"): ("40_10", 15.35, 24.20), ("goodwife", "rest"): ("40_11", 36.60, 50.00), ("farmer3", "rest"): ("40_10", 35.35, 45.75), ("monk", "rest"): ("40_11", 22.45, 30.55), ("miller", "rest"): ("40_11", 36.50, 46.50),
    ("carter2", "idle"): ("40_10", 15.35, 24.20), ("monk", "idle"): ("40_11", 22.45, 30.55), ("maid", "idle"): ("40_10", 37.90, 45.95),
    ("woman2", "talk"): ("19_08", 1.05, 16.80), ("goodwife", "gossip"): ("18_08", 1.05, 16.80), ("carter", "talk"): ("80_48", 4.10, 16.95), ("farmer", "talk"): ("26_06", 12.80, 24.80), ("woman3", "talk"): ("18_08", 2.70, 16.00), ("carter", "gossip"): ("80_14", 13.50, 24.80),
    ("miller", "call"): ("27_09", 19.20, 31.20), ("potter", "call"): ("27_08", 18.00, 27.00), ("fisherwoman", "chat"): ("29_04", 19.50, 31.50),
}
OTHERWISE = {"rest": [("40_10", 40.50, 50.40), ("40_11", 19.80, 31.55), ("40_10", 35.35, 45.75), ("40_11", 36.60, 50.00)], "chat": [("19_08", 3.35, 10.45), ("18_08", 2.70, 13.00), ("80_48", 4.10, 16.95)], "idle": [("40_11", 22.45, 30.55), ("40_10", 15.35, 24.20)], "talk": [("19_08", 1.05, 16.80), ("80_48", 4.10, 16.95)], "gossip": [("18_08", 1.05, 16.80)], "call": [("80_14", 13.50, 24.80)]}
def source(rig, job):
    """Whose movement this villager borrows; somebody new gets one by the letters of the name, always the same."""
    if (rig.name, job) in STANDING: return STANDING[(rig.name, job)]
    l = OTHERWISE[job.split("_")[0]]; return l[sum(map(ord, rig.name)) % len(l)]
def hands_at_ease(rig, L, H, sides="LR", open_=1.0):
    """Recordings without fingers: half closed at rest, opening loosely as a hand comes up to say something, each finger a little differently. Never a flat board and never still."""
    from fingers import put, together; from scipy.ndimage import gaussian_filter1d; R, P = rig.fk(L, H); T = len(L); t = np.arange(T) / T * 2 * np.pi; turns = max(1, round(T / 60 / 4.5))
    for n, k in enumerate(sides):
        low = P[:, IX["arm" + k], 1] - P[:, IX["hand" + k], 1]; up = np.clip((.46 - low) / .22, 0, 1); fast = np.linalg.norm(np.gradient(P[:, IX["hand" + k]], 1 / 60, axis=0), axis=1); w = gaussian_filter1d(np.clip(up * open_ * (.55 + .5 * np.clip(fast / .8, 0, 1)), 0, 1), 7, axis=0, mode="wrap"); sway = lambda f, a: .5 + .5 * np.sin(f * turns * t + a + n * 1.9)
        put(rig, L, k, "soft"); put(rig, L, k, "fold", np.clip((1 - w) * (.15 + .50 * sway(1, .4)), 0, 1)); put(rig, L, k, "speak", np.clip(w * (.70 + .30 * sway(2, 1.1)), 0, 1)); put(rig, L, k, "point", .60 * w * sway(1, 2.6) ** 2); put(rig, L, k, "open", .40 * w ** 2 * sway(2, 4.0)); together(rig, L, k, .5)
    return L
def uncross(p, rig, sleeve=.012):
    """Arms that cross lie on each other, not in each other, and hands stay out of the face."""
    p.apart(skinpts(rig, ["handL", "handR"], 24, .004), .012, ("head",)); r = (.034 + sleeve) / rig.scale
    for a, b in ("LR", "RL"):
        q = skinpts(rig, ["hand" + a, "fore" + a], 26, .004)
        def off(s, q=q, i=IX["fore" + b], j=IX["hand" + b]): x, u, v = s.skin(q), s.P[:, i, None], s.P[:, j, None]; k = jnp.clip(jnp.sum((x - u) * (v - u), -1, keepdims=True) / jnp.sum((v - u) ** 2, -1, keepdims=True), 0, 1); return jnp.maximum(r - jnp.sqrt(jnp.sum((x - u - (v - u) * k) ** 2, -1) + 1e-10), 0)
        p.add(1 / .006 ** 2, off)
def level_eyes(rig, f, L, h, most=7.0, share=.4):
    """Talking to people one does not look into the sky for seconds: what the recording has beyond `most` degrees up is kept only in part."""
    from scipy.ndimage import gaussian_filter1d; from scipy.spatial.transform import Rotation as Rr; e = f.rises("head", L, h); e = gaussian_filter1d(e - np.where(e > most, most + (e - most) * share, e), 6, mode="wrap"); Q = Rr.from_rotvec(np.outer(np.radians(e / 2), [1.0, 0, 0])).as_matrix(); L = L.copy()
    for b in ("neck", "head"): L[:, IX[b]] = L[:, IX[b]] @ Q
    return L
def standing(rig, job, clip, t0, t1, blend=.6, more=None, props=None, events=None, steps=900, ease_hands="LR", counter=None):
    """Somebody on the spot, as recorded. `more(p, L, h)` adds what this one has to hold or lean on."""
    S, fps = rig.scale, 60; f = Film(rig, clip, calm=10, trunk=8); f.turned(-f.facing(t0, t1)); f.upright(t0, t1); L, h, go = f.stretch(t0, t1, blend=min(.9, t0), travel=False, home=True); L = level_eyes(rig, f, L, h); h = lay(rig, f, L, h, go); p = Lead(rig, L, h, go, fps, trunk=80.0, legs=5.0, arms=3.0, clav=12.0); p.stand(f.surely(), say=False); arms = skinpts(rig, ["foreL", "handL", "foreR", "handR"], 30, .004); p.apart(arms, .010, ("hips", "spine", "chest", "chest2")); p.apart(arms, .010, ("thighL", "thighR"), .008); uncross(p, rig)
    if counter is not None:      # over the counter hands stay above it, and above the wares further in; before it they may hang down. A solid box threw them through its edge.
        top, z0, wares, z1 = counter
        def over(s): q = s.skin(arms) * S; return jnp.maximum(top + (wares - top) * jnp.clip((q[..., 2] - z1) / .08, 0, 1) + .006 - q[..., 1], 0) * jnp.clip((q[..., 2] - z0 + .025) / .04, 0, 1) / S
        p.add(1 / .008 ** 2, over)
    held = more(p, L, h) if more else None; L, H = p.settle(steps, say=False); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); hands_at_ease(rig, L, H, ease_hands); pr = props(p, L, H) if props else {}; file(rig, job, L, H, fps, pr, events or {}); return p
def rest(rig, job): standing(rig, job, *source(rig, job))
def idle(rig, job): standing(rig, job, *source(rig, job))
def talk(rig, job): standing(rig, job, *source(rig, job))
def gossip(rig, job): standing(rig, job, *source(rig, job))
def chat(rig, job): standing(rig, job, *source(rig, job))
def call(rig, job): standing(rig, job, *source(rig, job), counter=COUNTER, steps=1200)
COUNTER = (.885, .30, 1.08, .50)      # its height, where it begins, how high the wares are and where they begin

# ---- People on their way -------------------------------------------------------------------
# Everybody has their own walk, taken from somebody else: (recording, from and to if only a part of it will do)
WALKERS = {("carter2", "walk"): "16_15", ("farmer2", "walk"): "35_01", ("goodwife", "walk"): "91_27", ("farmer3", "walk"): "05_01", ("woman2", "basket"): "08_04", ("maid", "tray"): "91_29", ("monk", "pray"): "91_10", ("miller", "haul"): "111_35", ("carter", "lead"): "104_19", ("dairywoman", "walk"): "91_34", ("fisherwoman", "walk"): "49_01", ("potter", "walk"): "111_35", ("boy", "walk"): "113_25"}
ANYBODY = ["91_31", "35_01", "05_01", "16_15", "104_19", "49_01", "111_35", "113_25"]
def tread(rig, L, h, go, fps=60):
    """How fast the ground has to run under a walk on the spot: as fast as the standing foot really goes back on these legs, not as fast as the recording
    travelled on other ones. Returns the way of one round."""
    R, P = rig.fk(L, h); T = len(L); v = np.linalg.norm(go) / T * fps; back = []
    for k in "LR":
        X = P[:, IX["toe" + k]] + np.einsum("tab,b->ta", R[:, IX["toe" + k]], BALL); w = np.gradient(np.concatenate([X, X, X]), 1 / fps, axis=0)[T:2 * T]; low = X[:, 1] < np.percentile(X[:, 1], 30) + .02; on = low & (np.abs(w[:, 2] + v) < .35 * v); back += list(-w[on, 2])
    f = float(np.median(back)) / v if len(back) > 10 else 1.0; print(f"   ground at {f * 100:.0f}% of the recording's pace"); return go * np.clip(f, .8, 1.2)
def going(rig, job, clip=None, t0=0.0, extra=None, arms=None, hands="soft", **old):
    """A walk as recorded; `extra(p, L, h, v, T, S)` adds a load as the loaded walks of jobs_walk.py do. NAME_rest is the same load while standing about."""
    from solve import set_arm; from fingers import put
    S, fps = rig.scale, 60; still = job.endswith("_rest")
    if still: c, a, b = source(rig, "rest"); f = Film(rig, c, calm=10, trunk=8); f.turned(-f.facing(a, b)); L, h, go = f.stretch(a, b, blend=min(.9, a), travel=False, home=True); h = lay(rig, f, L, h, go)
    else: f = Film(rig, WALKERS.get((rig.name, job), ANYBODY[sum(map(ord, rig.name)) % len(ANYBODY)]), calm=10, trunk=8); a, b = f.strides(); a, b = f.strides(within=(.30, f.secs)) if a < .12 else (a, b); f.upright(a, b, gaze=-15.0 if job.startswith("pray") else -8.0); f.floor(.5); L, h, go = f.stretch(a, b, blend=min(.42, a)); h = in_place(h, go); h = lay(rig, f, L, h, go * 0); go = tread(rig, L, h, go)      # without a run-up before it the loop could not close
    T = len(L); v = float(np.linalg.norm(go)) / T * fps; L = L.copy(); L0 = L.copy()
    if not still:
        # How far a body goes from side to side in a stride: 7.0 cm at 0.7 m/s, 4.1 at 1.2 and 3.9 at 1.6 (Orendurff and others 2004, J Rehabil Res Dev 41). One of the recorded people
        # swayed twice as much, and in the village monk and baker rolled along like sailors.
        side = h[:, 0] - h[:, 0].mean(); wide, most = float(np.ptp(side)) * S, float(np.interp(v * S, [.7, 1.2, 1.6], [.070, .041, .039])) * 1.2
        if wide > most: h = h.copy(); h[:, 0] = h[:, 0].mean() + side * most / wide; print(f"   sways {wide * 100:.1f} cm at {v * S:.2f} m/s: taken back to {most * 100:.1f}")
    for s, q in (arms or {}).items(): L = set_arm(rig, L, s, *q)
    p = Lead(rig, L, h, go, fps, trunk=300.0 if job.startswith("pray") else 60.0, legs=6.0, arms=3.0, clav=10.0, treadmill=not still); p.stand(f.surely(), say=False, least=.10, low=None if still else .017); p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), .012, ("hips", "spine", "chest", "thighL", "thighR"), firm=.010)
    for s in arms or {}: p.follow(**{"arm" + s: .4, "fore" + s: .3, "hand" + s: .3, "clav" + s: 3.0})
    got = extra(p, L, h, v, T, S) if extra else None; props, after = got if got else ({}, None); p.pace(3.0, 6.0, 8.0, clav=5.0, head=3.0, neck=3.0); L, H = p.settle(1300 if extra else 900, say=False); tell(rig, likeness(rig, L0, h, L, H, fps))
    for s in "LR": put(rig, L, s, hands)
    free = "".join(k for k in "LR" if k not in (arms or {}))      # the hand that carries nothing
    if hands == "soft" and free: hands_at_ease(rig, L, H, free, .05)
    if after: q = after(L, H); L = q if q is not None else L
    q = {k: (g(L, H) if callable(g) else g) for k, g in (props or {}).items()}; print(f"   {v * S:.2f} m/s, {T / fps:.2f}s"); file(rig, job, L, H, fps, q, dict(speed=v * S) if v else {})
def loaded(job):
    """The loads, grips and swinging of jobs_walk.py, on a real walk."""
    import jobs_walk
    def f(rig, name): old = jobs_walk.go; jobs_walk.go = going; getattr(jobs_walk, job)(rig, name); jobs_walk.go = old
    f.__name__ = job; f.__module__ = __name__; return f
def walk(rig, job): going(rig, job)
haul, basket, tray, lead, pray = (loaded(k) for k in ("haul", "basket", "tray", "lead", "pray"))

# ---- The woodcutter ------------------------------------------------------------------------
FILMS["chop"] = dict(film="film_split_a", at=(4.55, 13.80))
# Chopping block straight ahead of him; the next log stands by his foot, a little to the right. Metres in his own frame.
SIDE = .108      # so far above its middle a log is held
WOOD = dict(block=(0.0, .95), top=.508, log=(-.21, .155, .55), half=.155, wide=.048)
def follow_grip(p, name, side, g, y, when, back=False, firm=(.0025, .05)):
    """A fist on a shaft that may slide along it: `y` metres from the origin, frame by frame. `back`: the thumb points to the shaft's other end."""
    i, S = IX["hand" + side], p.rig.scale; R, t = np.asarray(g.R), np.asarray(g.t) / S; mid, up = J(R.T @ (-t * [1, 0, 1])), J(R[1]); at = J(np.stack([0 * y, y / S, 0 * y], 1)); e = -1.0 if back else 1.0
    p.add(1 / firm[0] ** 2, lambda s: s.at("hand" + side, mid) - s.obj(name, at), when); p.add(1 / firm[1] ** 2, lambda s: s.dir("hand" + side, up) - e * s.odir(name, (0, 1, 0)), when)
def rooted(p, foot, when, sure=None, seen=None):
    """Both ends of a foot stay where they are on average while `when` (0 to 1 per frame) lasts, flat on the ground: for moments in which the film shows a planted
    foot and the reader, who cannot see it well, lets it rock. Takes the frames out of `sure`, so that nothing else pulls at the foot."""
    R, P = p.rig.fk(p.L_, p.h_); w = when if seen is None else seen; w = w / max(w.sum(), 1e-6)      # `seen`: the moments whose average place counts, if not all of them
    for n, o in (("foot", HEEL), ("toe", BALL)):
        i = IX[n + foot]; c = ((P[:, i] + np.einsum("tab,b->ta", R[:, i], o)) * w[:, None]).sum(0); c[1] = 0; p.add(1 / .004 ** 2, lambda s, n=n, o=o, c=c: s.at(n + foot, o) - J(c), when)
    if sure is not None: k = 0 if foot == "L" else 2; sure[when > .05, k:k + 2] = False
    return sure
def bow(rig, L, h, angle, back, drop):
    """Bends a recording further forward from the hips (radians, metres per frame; the figure faces +Z): the thighs keep their direction, the hips go back and down. For
    moments in which the film shows somebody bending but cuts off how deep."""
    from scipy.spatial.transform import Rotation as Rr
    L, h = L.copy(), h.copy(); i = IX["hips"]; H0 = L[:, i].copy(); H1 = Rr.from_rotvec(np.outer(angle, [1.0, 0, 0])).as_matrix() @ H0; L[:, i] = H1
    for k in "LR": j = IX["thigh" + k]; L[:, j] = np.einsum("tba,tbc,tcd->tad", H1, H0, L[:, j])
    h[:, 2] -= back / rig.scale; h[:, 1] -= drop / rig.scale; return L, h
def table(near, rows):
    """A curve through (seconds from the event, value ...) for every frame; `near` is each frame's distance from its nearest event in seconds."""
    from scipy.interpolate import PchipInterpolator
    q = np.array(rows, float); return PchipInterpolator(q[:, 0], q[:, 1:], axis=0)(np.clip(near, q[0, 0], q[-1, 0]))
def chop(rig, job):
    """Splitting firewood, from a film of a man filling his woodshed: the left hand stands a log on the block while the axe hangs in the right, the left takes
    the shaft by the head, up over the shoulder, down, and on to the next. Two logs in nine seconds, no two blows alike."""
    from scipy.ndimage import gaussian_filter1d; from scipy.signal import find_peaks
    S, fps = rig.scale, 60; F = FILMS["chop"]; t0, t1 = F["at"]; f = Film(rig, F["film"], calm=12, trunk=8); f.floor(.6); way = f.facing(6.0, 9.0) + np.radians(43); f.turned(-way); L, h, go = f.stretch(t0, t1, blend=.5, travel=False); T = len(L); R, P = rig.fk(L, h); h = h - P[:, 0].mean(0) * [1, 0, 1]; R, P = rig.fk(L, h); t = np.arange(T) / fps
    palm = lambda k: P[:, IX["hand" + k]] + np.einsum("tab,b->ta", R[:, IX["hand" + k]], (rig.J[IX["middle1" + k]] - rig.J[IX["hand" + k]]) * .85); A, B = palm("R") * S, palm("L") * S; wrap = lambda x: np.concatenate([x, x, x]); fall = np.gradient(wrap(B[:, 1]), 1 / fps)[T:2 * T]
    # When things happen: he bends for a log (left hand lowest), sets it down (furthest out), strikes (just after the hand falls fastest).
    hit = [int(q) for q in find_peaks(-fall, height=2.2, distance=100)[0]]; hit = [h_ + int(np.argmin(B[np.arange(h_, h_ + 14) % T, 1])) - 2 for h_ in hit]; low = wrap(B[:, 1]); pick, put_ = [], []
    for h_ in hit: a = h_ + T - int(3.9 * fps); q = a + int(np.argmin(low[a:a + int(1.6 * fps)])); r = np.linalg.norm(wrap(B)[q:q + int(1.7 * fps), ::2] - 0, axis=1); pick.append((q - T)); put_.append(q - T + int(np.argmax(r)))
    print("   picks up at", [round(x / fps, 2) for x in pick], "sets down at", [round(x / fps, 2) for x in put_], "strikes at", [round(x / fps, 2) for x in hit]); near = lambda x: (np.arange(T) - x + T / 2) % T - T / 2
    def during(a, b, e=7): return np.clip(sum(ease(near((x + y) / 2) + (y - x) / 2, -e, 0) * (1 - ease(near((x + y) / 2) - (y - x) / 2, 0, e)) for x, y in zip(a, b)), 0, 1)
    sec = lambda l, d: [x + int(d * fps) for x in l]; logL = during(pick, put_, 6); axeL = during(sec(hit, -1.42), sec(hit, .80), 8); swing = during(sec(hit, -1.28), sec(hit, .42), 8); carry = np.clip(1 - during(sec(hit, -1.60), sec(hit, .74), 8), 0, 1); way_ = gaussian_filter1d(during(sec(hit, -1.44), sec(hit, .62), 10), 4, mode="wrap")
    # The axe as his hands had it: hanging head down from the right hand, or lying from the right hand to the left.
    d = B - A; apart = np.linalg.norm(d, axis=1); d /= apart[:, None]; hang = np.array([.32, -.90, .28]); hang /= np.linalg.norm(hang); over = np.array([-.55, .25, .80]); Y = d * way_[:, None] + hang * (1 - way_)[:, None] + over * (4 * way_ * (1 - way_))[:, None] * .5; Y = gaussian_filter1d(Y, 3, axis=0, mode="wrap"); Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    # In the swing one hand leaves the picture, and there the reader only guesses. What the film shows of the axe itself is certain: how steep the shaft stands and how
    # high the right hand is, seconds before and after the blow.
    since = np.stack([near(h_) / fps for h_ in hit]); since = since[np.abs(since).argmin(0), np.arange(T)]; steep, aside, hy, hz, hx = table(since, [(-1.50, -6, .36, .95, .06, -.36), (-1.32, 3, .34, .95, .10, -.33), (-1.10, 18, .28, .95, .14, -.28), (-.90, 42, .18, 1.00, .24, -.20), (-.70, 86, .06, 1.24, .40, -.12), (-.50, 108, 0, 1.52, .48, -.06), (-.30, 94, 0, 1.33, .56, -.05), (-.15, 52, 0, 1.02, .53, -.05), (-.05, 18, 0, .82, .45, -.06), (0, -2, .02, .74, .40, -.07), (.16, -2, .05, .75, .36, -.10), (.45, 3, .25, .92, .10, -.30)]).T
    a_ = np.radians(steep); fw_ = np.stack([aside, 0 * a_, np.sqrt(1 - aside ** 2)], 1); Ys = fw_ * np.cos(a_)[:, None] + np.array([0, 1.0, 0]) * np.sin(a_)[:, None]; seen = np.clip(ease(since, -1.50, -1.28) * (1 - ease(since, .20, .45)), 0, 1); Y = Y * (1 - seen)[:, None] + Ys * seen[:, None]; Y /= np.linalg.norm(Y, axis=1, keepdims=True); up_ = np.clip(ease(since, -1.05, -.80) * (1 - ease(since, -.12, -.03)), 0, 1)
    z = np.array([0, -.7, .7]) - Y * (Y @ np.array([0, -.7, .7]))[:, None]; z /= np.linalg.norm(z, axis=1, keepdims=True); R0 = np.stack([np.cross(Y, z), Y, z], 2); yR = gaussian_filter1d(.40 * (1 - way_) + .02 * way_, 3, mode="wrap"); yL = np.clip(gaussian_filter1d(apart, 3, mode="wrap") + .02, .20, .46); t_ = A - Y * yR[:, None]
    p = Lead(rig, L, h, go, fps, trunk=30.0, arms=.5, clav=4.0, legs=5.0); p.pace(3.0, 5.0, 9.0, clav=6.0, axe=8.0, log=6.0); sure = f.part(f.sure) > .3; root_ = np.clip(ease(since, -1.75, -1.55) * (1 - ease(since, .45, .65)), 0, 1); sure = rooted(p, "L", root_, sure); sure = rooted(p, "R", np.clip(ease(since, -1.45, -1.25) * (1 - ease(since, .45, .65)), 0, 1), sure); p.stand(sure); p.free("axe", R0, t_ / S, (.35, .10), calm=.25); gR, gL, gl = grips.get(rig, "axe_R"), grips.get(rig, "axe_L"), grips.get(rig, "logside_L")
    p.add(1 / .10 ** 2, lambda s: s.odir("axe", (0, 1.0, 0)) - J(Y), np.clip(seen - .9 * pulse_(T, hit), 0, 1)); mid_ = (rig.J[IX["middle1R"]] - rig.J[IX["handR"]]) * .85; p.add(1 / .045 ** 2, lambda s: s.at("handR", J(mid_)) - J(np.stack([hx, hy, hz], 1) / S), up_)
    p.add(1 / .14 ** 2, lambda s: s.odir("axe", (0, 1.0, 0)) - J(hang), carry * (1 - seen)); p.clear(skinpts(rig, ["armR", "clavR"], 26, .03), grasp.rod(.022, (0, -.06, 0), (0, .30, 0)), "axe")      # while he sets the log it hangs outside his arm
    follow_grip(p, "axe", "R", gR, yR, swing); follow_grip(p, "axe", "R", gR, yR, carry, back=True, firm=(.004, .10)); follow_grip(p, "axe", "L", gL, yL, axeL)
    loose_ = np.clip(1 - swing - carry, 0, 1); p.add(1 / .022 ** 2, lambda s: (lambda q: jnp.maximum(jnp.linalg.norm(q - jnp.einsum("ta,ta->t", q, s.odir("axe", (0, 1.0, 0)))[:, None] * s.odir("axe", (0, 1.0, 0)), axis=1) - .03 / S, 0))(s.at("handR", J(mid_)) - s.obj("axe", (0, 0, 0))), loose_)      # the open hand slides along it
    bx, bz = WOOD["block"]; spot = np.array([bx, WOOD["top"] + WOOD["half"], bz]); wait_ = np.array(WOOD["log"]); on_block = during(put_, hit, 1); lp = np.tile(wait_, (T, 1)); w = np.clip(during(sec(pick, .10), hit, 1), 0, 1)
    # Between floor and block the log goes where the man's hand goes, under his palm; it only has to begin and end in the right place and to pass over the block's edge.
    for a, b in zip(pick, put_):
        k = np.arange(a, b + 1); u = np.linspace(0, 1, len(k))[:, None]; q = B[k % T] - [.055, SIDE, 0]; q = q + (wait_ - q[0]) * (1 - u) + (spot - q[-1]) * u; e_ = np.minimum(1, np.minimum(u, 1 - u) / .08); q = q * e_ + (wait_ * (1 - u) + spot * u) * (1 - e_); off = np.hypot(q[:, 0] - bx, q[:, 2] - bz); high = WOOD["top"] + WOOD["half"] + .05; need = np.clip((.315 + WOOD["wide"] + .065 - off) / .055, 0, 1) * np.clip((1 - u[:, 0]) / .10, 0, 1); q[:, 1] = np.maximum(q[:, 1], wait_[1] + (high - wait_[1]) * need); q[:, 1] = np.maximum(gaussian_filter1d(q[:, 1], 5, mode="nearest"), wait_[1]); lp[k % T] = q
    for b, h_ in zip(put_, hit): lp[np.arange(b, h_) % T] = spot
    p.free("log", np.tile(np.eye(3), (T, 1, 1)), lp / S, (.20, .05), calm=.4); p.grip("log", "L", gl.R, gl.t / S + [0, SIDE / S, 0], when=logL, firm=(.003, .08), roll=True); p.add(1 / .002 ** 2, lambda s: s.obj("log", (0, 0, 0)) - J(lp / S), np.clip(1 - logL * 1.0, 0, 1) + pulse_(T, pick + put_)); p.add(1 / .02 ** 2, lambda s: s.odir("log", (0, 1, 0)) - J([0, 1.0, 0]), np.clip(1 - logL, 0, 1) + pulse_(T, pick + put_)); p.add(1 / .30 ** 2, lambda s: s.odir("log", (0, 1, 0)) - J([0, 1.0, 0]))
    # The blow goes through the log into the block.
    edge = J(np.array([0, .69, .105]) / S); n = len(hit); two = pulse_(T, hit + [h_ + 1 for h_ in hit]); one = pulse_(T, hit); k = T / n; p.add(k / .004 ** 2, lambda s: s.obj("axe", edge) - J(np.array([bx, WOOD["top"], bz]) / S), two); p.add(k / .10 ** 2, lambda s: s.odir("axe", (1.0, 0, 0))[:, 1], two); p.add(k / 1.2 ** 2, lambda s: (lambda x: (x - jnp.roll(x, 1, 0))[:, 1] * fps + 8.5 / S)(s.obj("axe", edge)), one); [p.hit(q, ("clavL", "clavR", "armL", "armR", "foreL", "foreR", "handL", "handR")) for h_ in hit for q in (h_, h_ + 1)]      # the jolt stays in the arms: with the trunk in it his head nodded down a hand's breadth at every blow
    drop, mine_ = np.zeros(T), np.zeros(T)
    for h_ in hit:
        y_ = WOOD["top"]
        for q, v_ in enumerate((8.2, 8.0, 7.6, 7.0, 6.2, 5.3), 1): y_ += v_ / fps; drop[(h_ - q) % T], mine_[(h_ - q) % T] = y_, 1.0
    p.add(k / .015 ** 2, lambda s: s.obj("axe", edge)[:, 1] - J(drop / S), mine_); p.add(k / .008 ** 2, lambda s: (s.obj("axe", edge) - J(np.array([bx, 0, bz]) / S)) * J([1.0, 0, 1.0]), pulse_(T, [h_ - q for h_ in hit for q in (1, 2, 3)])); p.add(k / .03 ** 2, lambda s: (s.obj("axe", edge) - J(np.array([bx, 0, bz + .03]) / S)) * J([1.0, 0, 1.0]), pulse_(T, [h_ - q for h_ in hit for q in (4, 5)]))
    before = during(sec(hit, -.10), sec(hit, -.02), 2); p.add(1 / .05 ** 2, lambda s: s.obj("axe", edge)[:, 0] - bx / S, before); stay = during(sec(hit, .04), sec(hit, .16), 2); p.add(1 / .012 ** 2, lambda s: s.obj("axe", edge) - J(np.array([bx, WOOD["top"] + .004, bz]) / S), stay)
    legs = skinpts(rig, ["thighL", "thighR", "shinL", "shinR"], 28, .015); p.clear(legs, grasp.moved(grasp.oval(.315, .315, 0, .505), t=(bx, 0, bz)), None); p.clear(skinpts(rig, ["head", "neck"], 26, .05), grasp.rod(.025, (0, -.05, 0), (0, .78, 0)), "axe"); p.clear(skinpts(rig, ["chest2", "chest", "clavR", "clavL", "armR"], 44, .045), grasp.rod(.022, (0, -.06, 0), (0, .72, 0)), "axe"); p.clear(skinpts(rig, ["thighR", "shinR", "footR", "hips"], 28, .03), grasp.rod(.04, (0, -.05, .0), (0, .76, .03)), "axe"); p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), .012); wrist(p, 62)
    L, H = p.settle(2400); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); Ra, ta = thing(p, "axe"); Rl, tl = thing(p, "log"); e = (ta + np.einsum("tab,b->ta", Ra, np.asarray(edge))) * S; print("   edge misses the block by", [round(float(np.linalg.norm(e[q] - [bx, WOOD["top"], bz]) * 1000), 1) for q in hit], "mm at", [round(float(-(e[q] - e[q - 1])[1] * fps), 1) for q in hit], "m/s")
    # Cleft: at the blow the log is gone (two halves fly off in its place) and the next one stands ready.
    for a, h_ in zip(pick, hit): prev = [x for x in hit]; k = np.arange(h_ + 1, h_ + T); k = k[: min(((q - h_ - 1) % T) for q in pick) + 1]; tl[k % T] = wait_ / S; Rl[k % T] = np.eye(3)
    from jobs import loosen; wL = np.stack([logL, axeL, np.clip(1 - logL - axeL, 0, 1)], 1); wL = gaussian_filter1d(wL, 3, axis=0, mode="wrap"); blend_fingers(L, [gl, gL, loosen(rig, gL, -24, -34, thumb=-14)], wL / wL.sum(1, keepdims=True)); held = np.clip(swing + carry, 0, 1); wR = gaussian_filter1d(np.stack([held, 1 - held], 1), 3, axis=0, mode="wrap"); blend_fingers(L, [gR, loosen(rig, gR, -20, -30, thumb=-12)], wR)
    file(rig, job, L, H, fps, dict(propA=(Ra, ta), propB=(Rl, tl)), dict(hits=sorted(h_ / fps for h_ in hit), way=float(way), film="chop"))
def pulse_(T, frames): w = np.zeros(T); w[np.asarray(frames) % T] = 1; return w

# ---- The sweeper ---------------------------------------------------------------------------
FILMS["sweep"] = dict(film="craft:MCSWS01G01R03", at=(.35, 10.50))
def hand_on_besom(rig, side, name):
    """A thin shaft lying well aslant in the palm, from the root of the forefinger to the heel of the hand: how the recorded farmer must have held the brush, for only so do hand and
    ground fit together (49 degrees from straight across, with 8 degrees left over; a fist straight round it was 41 off)."""
    g = grasp.Grasp(rig, side); R, t = grasp.handle(g, tilt=-.40); e = 1 if side == "L" else -1
    r = .0184; return g.fit(grasp.oval(r, r), touch=grasp.FING, at=dict(thumb=((r + .010) * np.sin(-e * 2.09), .050, (r + .010) * np.cos(2.09))), near=.012, start=(R, t), keep=(.02, .16), palm=.0015, name=name, relax=.16, snug=("index", "middle", "ring", "pinky"), together=.019)      # the bundle of twigs is 37 mm thick; the thumb closes over it and meets the forefinger
grips.MORE["besom"] = hand_on_besom
def hand_frame(rig, side):
    """In the figure at rest: where the palm looks, where the fingers point, where the thumb is, and the way of the forearm."""
    G = grasp.Grasp(rig, side); palm, fwd = (np.asarray(q, float) / np.linalg.norm(q) for q in (G.palm, G.fwd)); thumb = np.cross(palm, fwd); thumb *= np.sign(thumb @ (rig.J[IX["index1" + side]] - rig.J[IX["pinky1" + side]])) / np.linalg.norm(thumb); ax = rig.J[IX["hand" + side]] - rig.J[IX["fore" + side]]; return palm, fwd, thumb, ax / np.linalg.norm(ax)
def wrist_is(M, frame):
    """A hand seen from its forearm, the way a doctor says it: how far turned (the forearm's own turning, palm up or down), how far bent towards the palm, how far towards the thumb."""
    from scipy.spatial.transform import Rotation as Rr
    palm, fwd, thumb, ax = frame; q = Rr.from_matrix(M).as_quat(); tw = np.c_[(q[:, :3] @ ax)[:, None] * ax, q[:, 3]]; tw /= np.linalg.norm(tw, axis=1, keepdims=True); T = Rr.from_quat(tw).as_matrix(); d = np.einsum("tab,b->ta", M, fwd); return (np.degrees(2 * np.arctan2(tw[:, :3] @ ax, tw[:, 3])) + 180) % 360 - 180, np.degrees(np.arctan2((d * (T @ palm)).sum(1), d @ ax)), np.degrees(np.arctan2((d * (T @ thumb)).sum(1), d @ ax))
def seen(rig, L, h, side): R, _ = rig.fk(L, h); return np.einsum("tba,tbc->tac", R[:, IX["fore" + side]], R[:, IX["hand" + side]])
def straighten(rig, L, h, side, palm=8.0, thumb=-6.0, looks=None):
    """A suit of sensors does not know when a wrist is straight: the farmer's idle hand is on record as bent back by 33 degrees and sideways by 54, all the time, which no wrist can do;
    a photograph from the same day shows it straight. The person's movement about the middle stays as it was; only the middle goes to where a loose hand hangs. looks: which way the palm
    faces on the photograph (+x the figure's left, +z ahead); without it the forearm's turning stays as recorded."""
    from scipy.spatial.transform import Rotation as Rr
    frame = hand_frame(rig, side); p_, f_, t_, ax = frame; M = seen(rig, L, h, side); was = wrist_is(M, frame); mid = Rr.from_matrix(M).mean().as_matrix(); tw = np.radians(np.median(was[0])); F_ = Rr.from_matrix(rig.fk(L, h)[0][:, IX["fore" + side]]).mean().as_matrix(); q_ = p_ - ax * (p_ @ ax); tw = tw if looks is None else np.arctan2((F_ @ np.cross(ax, q_)) @ looks, (F_ @ q_) @ looks); T = Rr.from_rotvec(ax * tw).as_matrix(); goal = Rr.from_rotvec(np.radians(palm) * np.cross(ax, T @ p_) + np.radians(thumb) * np.cross(ax, T @ t_)).as_matrix() @ T
    L = L.copy(); i = IX["hand" + side]; L[:, i] = L[:, i] @ mid.T @ goal; now = wrist_is(seen(rig, L, h, side), frame); told = lambda w: " ".join(f"{np.median(q):.0f}" for q in w); print(f"   the {side} wrist (turned, towards the palm, towards the thumb): {told(was)} on record, now {told(now)}"); return L
def deeper(rig, L, h, pelvis, upper):
    """Bends the trunk further forward (degrees): the pelvis by one amount, everything above by another. The hip joints stay where they are, legs and arms keep their directions, and the
    head keeps looking where it looked. Our spine stands four degrees further back than the suit's stick figure, and in a deep stoop that lifted the shoulders by nine centimetres."""
    R, P = rig.fk(L, h); mid = lambda P: (P[:, IX["thighL"]] + P[:, IX["thighR"]]) / 2; ax = ((P[:, IX["thighL"]] - P[:, IX["thighR"]]) * [1, 0, 1]).mean(0); ax /= np.linalg.norm(ax); from scipy.spatial.transform import Rotation as Rr
    turn_ = lambda d: Rr.from_rotvec(ax * np.radians(d)).as_matrix(); W = R.copy(); W[:, IX["hips"]] = turn_(pelvis) @ R[:, IX["hips"]]
    for b in ("spine", "chest", "chest2", "clavL", "clavR"): W[:, IX[b]] = turn_(upper) @ R[:, IX[b]]
    W[:, IX["neck"]] = turn_(upper / 2) @ R[:, IX["neck"]]; L2 = L.copy()
    from rig import PAR
    for b in ("hips", "spine", "chest", "chest2", "neck", "head", "clavL", "clavR", "armL", "armR", "thighL", "thighR"): i = IX[b]; L2[:, i] = W[:, i] if PAR[i] < 0 else np.einsum("tba,tbc->tac", W[:, PAR[i]], W[:, i])
    _, P2 = rig.fk(L2, h); return L2, h + (mid(P) - mid(P2))
def stoop(P):
    """How far the shoulders lie ahead of the hips, in degrees from upright (90: level with them)."""
    v = (P[:, IX["armL"]] + P[:, IX["armR"]] - P[:, IX["thighL"]] - P[:, IX["thighR"]]) / 2; l = (P[:, IX["thighL"]] - P[:, IX["thighR"]]) * [1, 0, 1]; l /= np.linalg.norm(l, axis=1, keepdims=True); return np.degrees(np.arctan2((v * np.cross(l, [0, 1.0, 0])).sum(1), v[:, 1]))
def heed(rig, L, h, aim, look=.7, flat=.45, calm=.45, fps=60):
    """Whoever works looks at the work, with the eyes more or less level. `aim`: where the work is, picture by picture. The face is turned there by `look` of the way, slowly (`calm`
    seconds), and then the head rolls back about the line of sight by `flat` of what it lacks to be level; the neck does half of both. A farmer in a deep stoop who looks past his broom
    to the side has his eyes 66 degrees out of level, and on our figure that looked like a broken neck."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation as Rr
    from rig import PAR
    S = rig.scale; n, k = IX["neck"], IX["head"]; R, P = rig.fk(L, h); unit = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9); eyes = P[:, k] + np.einsum("tab,b->ta", R[:, k], np.array([0, .08, .09]) / S); want = unit(gaussian_filter1d(aim, calm * fps, axis=0, mode="wrap") - eyes)
    def roll(W): g, e = W[:, k, :, 2], W[:, k, :, 0]; e0 = unit(np.cross([0, 1.0, 0], g)); return np.arctan2((np.cross(e, e0) * g).sum(1), (e * e0).sum(1))
    def turned(W, v): Q = W.copy(); Q[:, k] = Rr.from_rotvec(v).as_matrix() @ W[:, k]; Q[:, n] = Rr.from_rotvec(v / 2).as_matrix() @ W[:, n]; return Q
    g = R[:, k, :, 2]; x = np.cross(g, want); a = np.arctan2(np.linalg.norm(x, axis=1), (g * want).sum(1)); W = turned(R, gaussian_filter1d(unit(x) * a[:, None], 6, axis=0, mode="wrap") * look); r0, r1 = roll(R), roll(W); W = turned(W, W[:, k, :, 2] * (gaussian_filter1d(r1, 6, mode="wrap") * flat)[:, None]); r2 = roll(W); L = L.copy(); L[:, n] = np.einsum("tba,tbc->tac", R[:, PAR[n]], W[:, n]); L[:, k] = np.einsum("tba,tbc->tac", W[:, n], W[:, k])
    m = lambda q: f"{np.degrees(np.median(q)):.0f}"; e = Rr.from_matrix(np.einsum("tba,tbc->tac", W[:, IX["chest2"]], W[:, k])).as_euler("YXZ", degrees=True); print(f"   the face looked {m(a)} degrees past the work; eyes out of level by {m(r0)} on record, {m(r1)} looking at it, {m(r2)} now; head against chest turned {np.percentile(e[:, 0], [2, 98]).round(0)}, bent {np.percentile(e[:, 1], [2, 98]).round(0)}, tilted {np.percentile(e[:, 2], [2, 98]).round(0)}"); return L
def suit_zero(rig, L, h, side, y, at, length, ground=.012, middle=(-5, -8, 0), want=(.30, .30, .02), most=(40, -36, 18, 75), say=True):
    """The same for a hand that holds a shaft to the ground (direction y and place `at` in the hand's frame): finds the one constant turn that lets the shaft reach the ground `length`
    metres away as nearly all the time as possible while the wrist works about its comfortable middle. The person's own movement stays as large as it was."""
    from scipy.optimize import minimize; from scipy.spatial.transform import Rotation as Rr
    S, i, frame = rig.scale, IX["hand" + side], hand_frame(rig, side); R, P = rig.fk(L, h); M = seen(rig, L, h, side)
    def look(v):
        Q = Rr.from_rotvec(v).as_matrix(); H = R[:, i] @ Q; w = np.einsum("tab,b->ta", H, y); c = P[:, i] + np.einsum("tab,b->ta", H, at); down = np.clip((c[:, 1] * S - ground) / length, .05, .97); f = w * [1, 0, 1]; f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9; return (np.degrees(np.arccos(np.clip((w * (f * np.sqrt(1 - down ** 2)[:, None] - np.array([0, 1.0, 0]) * down[:, None])).sum(1), -1, 1))), *wrist_is(M @ Q, frame), np.degrees(np.arcsin(down)))
    def cost(v): o, t, a, b, _ = look(v); over = lambda q, m: np.maximum(q - m, 0); hard = over(np.abs(a), most[0]) + over(most[1], b) + over(b, most[2]) + over(np.abs(t), most[3]); return (o ** 2).mean() + 4 * (hard ** 2).mean() + want[0] * ((a - middle[0]) ** 2).mean() + want[1] * ((b - middle[1]) ** 2).mean() + want[2] * ((t - middle[2]) ** 2).mean()
    best = min((minimize(cost, q, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-3, fatol=1e-2)) for q in ([0, 0, 0.0], [.3, 0, .3], [0, .4, -.3], [-.3, 0, .3], [.6, .3, 0], [0, -.6, .3])), key=lambda q: q.fun); v = best.x; o, t, a, b, down = look(v); pc = lambda q: "/".join(f"{x:.0f}" for x in np.percentile(q, [2, 50, 98]))
    if say: print(f"   the {side} wrist's zero turned by {np.degrees(np.linalg.norm(v)):.0f} degrees: a shaft of {length:.2f} m lies {pc(down)} degrees aslant and misses the ground by {look(np.zeros(3))[0].mean():.0f} before, {o.mean():.0f} after; wrist turned {pc(t)}, towards the palm {pc(a)}, towards the thumb {pc(b)}")
    L = L.copy(); L[:, i] = L[:, i] @ Rr.from_rotvec(v).as_matrix(); suit_zero.cost = float(best.fun); return L
BESOM = dict(reach=.52, half=.066, cut=.9)      # as models/hand.ts builds it: from the grip to the twigs' ends, half its breadth there, and how much longer the upper side is
def propped(rig, R, P, side, cloth=.005):
    """A hand propped on the knee of somebody who bends over: the heel of the hand on the kneecap, the fingers hanging down over it in front of the shin. Takes the knee as it is bent on
    average, closes the hand on it with some room for the gown, and returns the solved hand and its place seen from the thigh."""
    from scipy.spatial.transform import Rotation as Rr
    from rig import FW
    S = rig.scale; tk, kk, fk_ = IX["thigh" + side], IX["shin" + side], IX["foot" + side]; way = lambda a, b: unit_((P[:, a] - P[:, b]).mean(0)); up, down = way(tk, kk), way(fk_, kk); front = unit_(-(up + down)); left = np.array([1.0 if side == "L" else -1.0, 0, 0]); t = int(np.argmin(np.linalg.norm(P[:, tk] - P[:, kk] - (P[:, tk] - P[:, kk]).mean(0), axis=1)))
    v = np.nonzero(FW[:, [tk, kk]].sum(1) > .5)[0]; RR, PP = rig.deform(R[t:t + 1], P[t:t + 1]); V = (rig.skin(RR, PP, rig.V[v], FW[v], 0) - P[t, kk]) * S
    def far(c, n): q = V - c; h = q @ n; o = np.linalg.norm(q - h[:, None] * n, axis=1); return float(h[o < .020].max())
    flat = lambda n, d: unit_(n - d * (n @ d)); r0 = far(np.zeros(3), front); r1, r2 = far(up * .07, flat(front, up)), far(down * .10, flat(front, down)); knee = grasp.sphere(r0 + cloth); thigh, shin = grasp.rod(r1 + cloth, (0, 0, 0), up * .20), grasp.rod(r2 + cloth, (0, 0, 0), down * .26); shape = lambda q: jnp.minimum(jnp.minimum(knee(q), thigh(q)), shin(q))
    # The hand lies round the thigh just above the kneecap: palm in front, fingers slanting inwards over the knee, all of it touching. With hanging fingers nobody believed that it carried.
    g = grasp.Grasp(rig, side); n = flat(front, up); f0 = flat(unit_(-.8 * left - .9 * up), n); A, B = (np.stack([x, y, np.cross(x, y)], 1) for x, y in ((unit_(g.fwd), flat(g.palm, unit_(g.fwd))), (f0, -n)))
    g.fit(shape, touch=("index", "middle", "ring", "pinky", "thumb"), start=(B @ A.T, n * (r1 + cloth + .018) + up * .060 - f0 * .060), like="wide", keep=(.030, .22), palm=.002, name="propped", relax=.35, say=True); T_ = Rr.from_matrix(R[:, tk]).mean().as_matrix(); print(f"   the propped hand: knee {r0 * 100:.1f} cm, thigh {r1 * 100:.1f} and shin {r2 * 100:.1f} cm thick in front; wrist {(g.t @ front) * 100:.1f} cm ahead of the knee's middle and {(g.t @ up) * 100:.1f} up the thigh"); return g, T_.T @ g.R, T_.T @ (g.t / S) + rig.J[kk] - rig.J[tk]
def sweep(rig, job):
    """Sweeping the ground with a short broom, recorded on a farmer who sweeps under the trees before the harvest: bent over from the hips, feet wide apart, the left hand propped on the
    knee with the elbow out, the right hand going from side to side, no two strokes alike. Collarbones, the wrists' movement and the small movements of the free fingers are the
    farmer's own; the hand on the broom is closed round it, the other one rests on the knee, and the twigs brush the ground. (Take 3 of six. In take 4, the first one used, he leaned on
    his forearm and hardly moved: nobody saw what held her up, and a judge liked the old sweeper better.)"""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation as Rr
    from rig import BODY, NAMES, SOLID
    S, fps = rig.scale, 60; F = FILMS["sweep"]; a, b = F["at"]; f = Film(rig, F["film"], calm=14, trunk=9); f.leave_out(4.5, 4.8, 8.45, 8.75); f.slower(1.1); a, b = .47, 5.67; way = f.facing(a, b); f.turned(-way);      # in the middle he sweeps far behind himself, the palm under the handle and the neck askew
    L, h, go = f.stretch(a, b, blend=.45, travel=False); T = len(L); h = h - h.mean(0) * [1, 0, 1]      # the round closes where hand and body fit themselves best (.agents/sweep/ends.py)
    R, P = rig.fk(L, h); low = np.min([(P[:, IX[n + k]] + np.einsum("tab,b->ta", R[:, IX[n + k]], o))[:, 1] for k in "LR" for n, o in (("foot", HEEL), ("toe", BALL))], 0); h = h - [0, np.median(low), 0]
    was = np.median(stoop(rig.fk(L, h)[1])); L, h = deeper(rig, L, h, 4, 2); print(f"   shoulders {was:.0f} degrees ahead of the hips by the bones' turning alone, now {np.median(stoop(rig.fk(L, h)[1])):.0f}; 91 on record")
    reach, half, cut = BESOM["reach"] / S, BESOM["half"] / S, BESOM["cut"]; g = grips.get(rig, "besom_R"); Rh, th = (np.asarray(q) for q in g.tool()); L = suit_zero(rig, L, h, "R", Rh[:, 1], th, reach * S); R, P = rig.fk(L, h)
    i = IX["handR"]; at0 = P[:, i] + np.einsum("tab,b->ta", R[:, i], th); y = np.einsum("tab,b->ta", R[:, i], Rh[:, 1]); down = np.clip((at0[:, 1] - .012 / S) / reach, .05, .95); flat = gaussian_filter1d(y * [1, 0, 1], 3, axis=0, mode="wrap"); flat /= np.linalg.norm(flat, axis=1, keepdims=True); Y = flat * np.sqrt(1 - down ** 2)[:, None] - np.array([0, 1.0, 0]) * down[:, None]; x = np.array([0, 1.0, 0]) - Y * Y[:, 1:2]; x /= np.linalg.norm(x, axis=1, keepdims=True); R0 = np.stack([x, Y, np.cross(x, Y)], 2)
    L = heed(rig, L, h, at0 + Y * reach); R, P = rig.fk(L, h)
    p = Lead(rig, L, h, go, fps, trunk=60.0, arms=3.0, clav=8.0, legs=6.0); [rooted(p, k, np.ones(T)) for k in "LR"]      # he never takes a step
    [p.add(1 / .02 ** 2, lambda s, k=k: jnp.maximum(jnp.abs(s.dir("foot" + k, (1.0, 0, 0))[:, 1]) - .09, 0)) for k in "LR"]      # and stands on his soles, not on their edges
    # The left hand rests on the knee: it carries the trunk, and the elbow gives and stretches as the trunk works.
    kneed, Rk, tk = propped(rig, R, P, "L"); hl, tl = IX["handL"], IX["thighL"]; p.follow(armL=.6, foreL=.6, handL=.2, clavL=4.0); p.add(1 / .004 ** 2, lambda s: s.P[:, hl] - s.at("thighL", J(tk))); p.add(1 / .06 ** 2, lambda s: (s.R[:, hl] - s.R[:, tl] @ J(Rk)).reshape(p.T, 9)[:, :6])
    # The broom goes where the hand points it, broad side to the stroke, and its worn edge lies on the ground.
    p.free("besom", R0, at0, (.20, .03), calm=.3); p.cuts["besom"] = 9.0; p.grip("besom", "R", g.R, g.t / S, firm=(.002, .06), roll=True); tip, ends = J([0, reach, 0]), [J([e * half, reach + e * half * cut, 0]) for e in (-1, 1)]
    # Pressed to the ground the one way, clearly lifted the other: which is which, the height of the real hand says.
    side = np.gradient((at0 + Y * reach)[:, 0]) * fps * S; side = gaussian_filter1d(side, 3, mode="wrap"); work = np.sign(np.mean(at0[side > .2, 1]) - np.mean(at0[side < -.2, 1])) or 1.0; back = np.clip(work * side / .8, 0, 1); high = .006 + .048 * gaussian_filter1d(back, 3, mode="wrap")
    p.add(1 / .010 ** 2, lambda s: s.obj("besom", tip)[:, 1] - J(high / S)); [p.add(1 / .004 ** 2, lambda s, e=e: jnp.minimum(s.obj("besom", e)[:, 1] - .002 / S, 0)) for e in ends]; p.add(1 / .10 ** 2, lambda s: s.odir("besom", (0, 0, 1.0))[:, 1])
    p.clear(skinpts(rig, ["shinL", "shinR", "footL", "footR", "toeL", "toeR", "handL", "foreL"], 24, .02), grasp.rod(.045, (0, -.10, 0), (0, .50, 0)), "besom"); p.apart(skinpts(rig, ["foreL", "foreR", "handR"], 30, .004), .012)
    # The sweeping hand passes in front of the one on the knee, never through it.
    mid = lambda s, k: jnp.stack([s.at("fore" + k, J((rig.J[IX["hand" + k]] - rig.J[IX["fore" + k]]) * q)) for q in (.4, .7, 1.0)] + [s.at("hand" + k, J(np.asarray(hand_frame(rig, k)[1]) * q / S)) for q in (.06, .12)], 1)
    p.add(1 / .010 ** 2, lambda s: jnp.maximum(.095 / S - jnp.sqrt(((mid(s, "L")[:, :, None] - mid(s, "R")[:, None]) ** 2).sum(-1) + 1e-9).reshape(p.T, -1), 0)); wrist(p, 62)
    # The palm never has to come underneath the handle: the hand would rather roll round it.
    pm, _, _, fx = hand_frame(rig, "R"); pp = unit_(pm - fx * (pm @ fx)); pq = np.cross(fx, pp); hr, fr = IX["handR"], IX["foreR"]
    def over(s): v = jnp.einsum("tba,tbc,c->ta", s.R[:, fr], s.R[:, hr], J(pp)); return jnp.maximum(jnp.abs(jnp.arctan2(v @ J(pq), v @ J(pp))) - np.radians(48), 0)
    p.add(1 / .10 ** 2, over)
    L, H = p.settle(1500, say=True); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); Rb, tb = thing(p, "besom"); at_ = lambda q: (tb + np.einsum("tab,b->ta", Rb, np.asarray(q))) * S; e, lo = at_(tip), np.minimum(*(at_(q)[:, 1] for q in ends)); go_ = work * side; print(f"   twigs {np.median(lo[go_ < -.4]) * 100:.1f} cm above the ground on the working stroke, {np.median(lo[go_ > .4]) * 100:.1f} on the way back, up to {np.linalg.norm(np.diff(e, axis=0), axis=1).max() * fps:.1f} m/s (at {np.linalg.norm(np.diff(e, axis=0), axis=1).argmax() / fps:.1f} s), {np.ptp(e[:, 0]) * 100:.0f} cm from side to side")
    R, P = rig.fk(L, H); d = np.linalg.norm(P[:, hl] - P[:, tl] - np.einsum("tab,b->ta", R[:, tl], tk), axis=1) * S; A, B = P[:, IX["armL"]] - P[:, IX["foreL"]], P[:, hl] - P[:, IX["foreL"]]; el = np.degrees(np.arccos((A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1))); print(f"   the propped hand stays within {d.max() * 1000:.0f} mm of its place on the knee; its elbow is open {np.percentile(el, [2, 50, 98]).round(0)} degrees; the shoulders are {np.median(stoop(P)):.0f} degrees ahead of the hips")
    for k in "LR": print(f"   {k} wrist turned/towards the palm/towards the thumb:", "  ".join("/".join(f"{x:.0f}" for x in np.percentile(q, [2, 50, 98])) for q in wrist_is(seen(rig, L, H, k), hand_frame(rig, k))))
    # The solver knows no fingers. The propped hand lies on the knee and has the farmer's own small movements on top.
    for i in range(BODY, SOLID):
        if NAMES[i].endswith("L"): M = p.L_[:, i]; L[:, i] = kneed.fingers[NAMES[i]] @ Rr.from_matrix(M).mean().as_matrix().T @ M
    close(rig, L, (g,)); file(rig, job, L, H, fps, dict(propA=(Rb, tb)), dict(way=float(way)))

# ---- The washerwoman -----------------------------------------------------------------------
FILMS["wash"] = dict(film="film_wash", at=(.65, 14.90)); TUB = dict(at=(-.09, .56), r=.262, rim=.345, water=.262)
def gathered(R, t, name, broad=None):
    """Wet linen is no board: inside the tub it is pressed together until it fits between the staves, and under water it folds up on the bottom. Returns its size along its own
    three axes, picture by picture. broad: how wide the fists hold it, if that is given."""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d
    V = np.asarray(grasp.tool_mesh(name)[0], float); V = V[V[:, 1] < -.03]; mid = np.array([TUB["at"][0], 0, TUB["at"][1]]); wide, tall = np.ones(len(t)), np.clip((t[:, 1] - .07) / (-V[:, 1].min()), .15, 1.0); tall = gaussian_filter1d(minimum_filter1d(tall, 7, mode="wrap"), 3, mode="wrap"); broad = np.ones(len(t)) if broad is None else broad
    for k in range(len(t)):
        for w in np.arange(1.0, .14, -.04):
            q = (V * [broad[k] * min(1, w * 1.15), tall[k], w]) @ R[k].T + t[k]; low = q[:, 1] < TUB["rim"] + .01; far = np.linalg.norm((q - mid)[low][:, [0, 2]], axis=1) - (.221 + .030 * np.clip(q[low, 1] / .34, 0, 1) - .012); wide[k] = w
            if not low.any() or np.percentile(far, 99.6) <= 0: break
    wide = gaussian_filter1d(minimum_filter1d(wide, 11, mode="wrap"), 4, mode="wrap"); print(f"   {name}: gathered to {wide.min() * 100:.0f} to {wide.max() * 100:.0f}% of its width, {tall.min() * 100:.0f}% of its length when it dips"); return np.stack([broad * np.minimum(1, wide * 1.15), tall, wide], 1)
def linen(rig, R, P, c):
    """One cloth between both fists: it follows them, turns when one hand rubs against the other, and hangs straight down. When the right hand goes for water the cloth stays behind
    in the left one; it was once pulled out between the two like rubber and came through the wall of the tub. (turn, place, size) of the cloth."""
    from scipy.ndimage import gaussian_filter1d
    S = rig.scale; fist = {k: P[:, IX["hand" + k]] + np.einsum("tab,b->ta", R[:, IX["hand" + k]], c[k]) for k in "LR"}; x = fist["L"] - fist["R"]; far = np.linalg.norm(x, axis=1) * S; held = np.minimum(far, .104); x = x * [1, .35, 1] * np.clip((far - .10) / .05, 0, 1)[:, None] + x * (1 - np.clip((far - .10) / .05, 0, 1))[:, None]; x = gaussian_filter1d(x, 2, axis=0, mode="wrap"); x /= np.linalg.norm(x, axis=1, keepdims=True); u = np.array([0, 1.0, 0]) - x * x[:, 1:2]; u /= np.linalg.norm(u, axis=1, keepdims=True); frame = np.stack([x, u, np.cross(x, u)], 2)
    held = gaussian_filter1d(held, 2, mode="wrap"); at = fist["L"] - x * (held / 2 / S)[:, None]; print(f"   fists {far.min() * 100:.0f} to {far.max() * 100:.0f} cm apart; the cloth at most {held.max() * 100:.0f} cm"); return frame, at, gathered(frame, at * S, "wetlinen", held / .094)
def wash(rig, job):
    """Washing linen by hand over a tub, from a film: the cloth is rubbed between the fists, wrung, pulled up, and now and then one hand dips for water."""
    from scipy.ndimage import gaussian_filter1d
    S, fps = rig.scale, 60; F = FILMS["wash"]; f = Film(rig, F["film"], calm=11, trunk=7); way = f.facing(); f.turned(-way); f.floor(.6); L, h, go = f.stretch(*F["at"], blend=.6, travel=False); T = len(L); h = h - h.mean(0) * [1, 0, 1]; R, P = rig.fk(L, h); low = np.percentile(np.minimum(*[(P[:, IX["toe" + k]] + np.einsum("tab,b->ta", R[:, IX["toe" + k]], BALL))[:, 1] for k in "LR"]), 30); h = h - [0, low, 0]
    p = Lead(rig, L, h, go, fps, trunk=60.0, arms=2.0, clav=8.0); p.stand(f.part(f.sure) > .3); g = {k: grips.get(rig, "hoe_" + k) for k in "LR"}; c = {k: np.asarray(g[k].tool()[1]) for k in "LR"}
    # Fist on fist, with the cloth between them and the rest of it hanging down into the tub: so the film shows it from the side, where the reader cannot tell how far
    # the arms reach. The hands work over the middle of the tub and rub quickly against each other, except when one dips for water.
    PL, PR = (P[:, IX["hand" + k]] + np.einsum("tab,b->ta", R[:, IX["hand" + k]], c[k]) for k in "LR"); dip_ = gaussian_filter1d(np.clip((np.abs(PL[:, 1] - PR[:, 1]) * S - .05) / .05, 0, 1), 6, mode="wrap"); busy = 1 - dip_; tt = np.arange(T) / T; beat = 2 * np.pi * (37 * tt + .30 * np.sin(2 * np.pi * 3 * tt) + .22 * np.sin(2 * np.pi * 7 * tt + 1)); push = np.clip(.62 + .38 * np.sin(2 * np.pi * 5 * tt + .6) + .25 * np.sin(2 * np.pi * 11 * tt), .15, 1); rub = .029 * np.sin(beat) * push
    way2 = np.array([.30, .42, .86]); way2 /= np.linalg.norm(way2); mid_ = gaussian_filter1d((PL + PR) / 2 * S, 10, axis=0, mode="wrap"); mid_ = mid_ - mid_.mean(0) + [TUB["at"][0] + .01, 0, TUB["at"][1] - .045] + [0, mid_[:, 1].mean() + .02, 0]; apart_ = np.array([.094, 0, 0]) + np.outer(2 * rub, way2)
    p.add(1 / .012 ** 2, lambda s: s.at("handL", J(c["L"])) - s.at("handR", J(c["R"])) - J(apart_ / S), busy); p.add(1 / .025 ** 2, lambda s: (s.at("handL", J(c["L"])) + s.at("handR", J(c["R"]))) / 2 - J(mid_ / S), busy); p.add(1 / .05 ** 2, lambda s: ((s.at("handR", J(c["R"])) - J(np.array([TUB["at"][0], 0, TUB["at"][1] - .02]) / S)) * J([1.0, 0, 1.0])), dip_)
    p.add(1 / .006 ** 2, lambda s: jnp.minimum(jnp.linalg.norm(s.at("handL", J(c["L"])) - s.at("handR", J(c["R"])), axis=-1) - .080 / S, 0)); arms = skinpts(rig, ["foreL", "handL", "foreR", "handR"], 30, .006); rim = lambda q: jnp.sqrt((jnp.linalg.norm(q[:, [0, 2]] - jnp.asarray(TUB["at"]), axis=-1) - TUB["r"]) ** 2 + (jnp.maximum(q[:, 1] - TUB["rim"], 0)) ** 2 + 1e-9) - .012; p.clear(arms, rim, None, gap=.004); p.apart(arms, .014, ("thighL", "thighR", "hips", "spine")); legs = skinpts(rig, ["shinL", "shinR", "footL", "footR", "toeL", "toeR", "thighL", "thighR"], 26, .015); p.clear(legs, grasp.moved(grasp.oval(TUB["r"] + .01, TUB["r"] + .01, 0, TUB["rim"]), t=(TUB["at"][0], 0, TUB["at"][1])), None, gap=.01)
    L, H = p.settle(1300); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); R, P = rig.fk(L, H); props = {}
    props["propA"] = linen(rig, R, P, c)
    close(rig, L, (g["L"], g["R"])); dip = P[:, IX["handR"], 1] * S; file(rig, job, L, H, fps, props, dict(way=float(way), hits=[float(x) / fps for x in np.flatnonzero((dip < .30) & (np.roll(dip, 1) >= .30))]))

# ---- People who sit ------------------------------------------------------------------------
def seated(rig, clip, t0, t1, high, blend=.6, x=0.0, z=-.02):
    """A stretch of somebody sitting, on a seat of our height; the way they face is +Z."""
    from jobs import seat
    f = Film(rig, clip, calm=9, trunk=7); f.turned(-f.facing(t0, t1)); L, h, go = f.stretch(t0, t1, blend=blend, travel=False); L, h = seat(rig, L, h, high, x, z); return f, L, h
def resample(L, T):
    """The same loop in another length."""
    from scipy.spatial.transform import Rotation as Rr; from rig import quat; from follow import flow
    n = len(L); u = np.arange(T) * n / T; i = u.astype(int); w = (u - i)[:, None, None]; q = quat(L); a, b = q[i], q[(i + 1) % n]; b = b * np.sign((a * b).sum(-1, keepdims=True) + 1e-12); q = a * (1 - w) + b * w; q /= np.linalg.norm(q, axis=-1, keepdims=True); return Rr.from_quat(q.reshape(-1, 4)).as_matrix().reshape(T, SOLID, 3, 3)
def at_times(L, h, x):
    """The loop at other moments: x are places between its frames."""
    from scipy.spatial.transform import Rotation as Rr; from rig import quat
    n = len(L); i = np.floor(x).astype(int) % n; j = (i + 1) % n; w = (x - np.floor(x))[:, None]; q = quat(L); a, b = q[i], q[j]; b = b * np.sign((a * b).sum(-1, keepdims=True) + 1e-12); q = a * (1 - w[..., None]) + b * w[..., None]; q /= np.linalg.norm(q, axis=-1, keepdims=True); return Rr.from_quat(q.reshape(-1, 4)).as_matrix().reshape(len(x), SOLID, 3, 3), h[i] * (1 - w) + h[j] * w
UPPER = ("spine", "chest", "chest2", "neck", "head", "clavL", "clavR", "armL", "armR", "foreL", "foreR", "handL", "handR")
DRINKERS = {"carter2": ("13_09", .55, 9.15, ("18_12", 3.0, 9.0)), "farmer3": ("79_38", .60, 8.90, ("13_05", 18.6, 24.0)), "carter": ("79_33", 1.0, 9.3, ("18_12", 3.0, 9.0))}
TABLE = ((1.05, .03, .43), (0, .74, .78))
def drink(rig, job):
    """At the tavern table: the way of drinking comes from people who drank before the cameras, the way of sitting from others who sat. Between two draughts
    the mug stands on the table in the hand."""
    from scipy.ndimage import gaussian_filter1d; S, fps = rig.scale, 60; clip, t0, t1, low = DRINKERS.get(rig.name, DRINKERS["carter2"]); f = Film(rig, clip, calm=10, trunk=8); f.turned(-f.facing(t0, t1)); U, hu, _ = f.stretch(t0, t1, blend=.5, travel=False); T = len(U); _, B, h = seated(rig, *low, .46); h = np.stack([np.interp(np.arange(T) * len(h) / T, np.arange(len(h) + 1), np.r_[h[:, k], h[:1, k]]) for k in range(3)], 1); L = resample(B, T)
    # The pelvis sits, the trunk leans as the drinker's did, a little further forward over the table.
    for b in UPPER: L[:, IX[b]] = U[:, IX[b]]
    from scipy.spatial.transform import Rotation as Rr; Lm = L.copy(); rx_ = lambda a: Rr.from_rotvec(np.outer(np.radians(a), [1.0, 0, 0])).as_matrix()
    # The seat's pelvis tips back; the trunk above it still stands as the drinker's did. And a mug is emptied with the head at 45 degrees, a bottle at 80.
    e_ = gaussian_filter1d(f.rises("chest2", L, h) - (f.rises("chest2", U, hu) - 6.0), 10, mode="wrap"); [L.__setitem__((slice(None), IX[b]), L[:, IX[b]] @ rx_(e_ / 2)) for b in ("spine", "chest")]
    e_ = f.rises("head", L, h); e_ = gaussian_filter1d(e_ - np.where(e_ > 15, 15 + (e_ - 15) * .42, e_), 3, mode="wrap"); [L.__setitem__((slice(None), IX[b]), L[:, IX[b]] @ rx_(e_ / 2)) for b in ("neck", "head")]; R, P = rig.fk(L, h); g = grips.get(rig, "mug_R"); c = np.asarray(g.tool()[1]); i = IX["handR"]; at = P[:, i] + np.einsum("tab,b->ta", R[:, i], c); y = at[:, 1] * S; top = np.percentile(y, 97); sip = np.clip((y - (top - .16)) / .08, 0, 1); sip = gaussian_filter1d(sip, 4, mode="wrap"); rest_ = np.array([-.17, .77 + .064, .50]); way_ = np.clip((y - (top - .42)) / .26, 0, 1); way_ = gaussian_filter1d(way_ * way_ * (3 - 2 * way_), 6, mode="wrap")
    at = at * way_[:, None] + rest_ / S * (1 - way_)[:, None]; at[:, 1] = np.maximum(at[:, 1], rest_[1] / S * (at[:, 2] > .30 / S)); tip = np.radians(34) * sip; R0 = np.stack([np.stack([np.ones(T), 0 * tip, 0 * tip], 1), np.stack([0 * tip, np.cos(tip), -np.sin(tip)], 1), np.stack([0 * tip, np.sin(tip), np.cos(tip)], 1)], 2)
    p = Lead(rig, L, h, (0, 0, 0), fps, trunk=40.0, arms=1.2, clav=6.0, legs=1.5); p.pace(3.0, 5.0, 7.0, clav=5.0, mug=6.0); p.stand(np.ones((T, 4)), say=False); p.free("mug", R0, at, (.16, .04), calm=.4); p.grip("mug", "R", g.R, g.t / S, firm=(.002, .05)); rim = J(np.array([0, .060, -.036]) / S); p.add(1 / .008 ** 2, lambda s: s.obj("mug", rim) - s.at("head", (0.0, .010, .125)), sip); p.add(1 / .10 ** 2, lambda s: s.odir("mug", (0, 1, 0))[:, jnp.array([0, 2])], 1 - np.clip(way_ * 1.5, 0, 1)); foot_ = J(np.array([0, -.062, 0]) / S); p.add(1 / .003 ** 2, lambda s: jnp.minimum(s.obj("mug", foot_)[:, 1] - .770 / S, 0) * (s.obj("mug", foot_)[:, 2] > .34 / S)); down = (way_ < .04).astype(float); p.add(1 / .002 ** 2, lambda s: s.obj("mug", (0, 0, 0)) - J(rest_ / S), down)
    arms = skinpts(rig, ["foreL", "handL", "foreR", "handR"], 34, .004); p.apart(arms, .010, ("hips", "spine", "chest", "chest2"))
    def above(s): q = s.skin(arms); return jnp.maximum(.773 / S - q[..., 1], 0) * jnp.clip((q[..., 2] - .335 / S) / (.02 / S), 0, 1)      # whatever reaches over the table is above it; a box would have held an arm from below
    p.add(1 / .004 ** 2, above); p.clear(skinpts(rig, ["thighL", "thighR"], 30, .01), grasp.box(*TABLE), None); p.follow(armL=.5, foreL=.4, handL=.3); gl_ = grasp.Grasp(rig, "L"); flat_ = J((rig.J[IX["middle1L"]] - rig.J[IX["handL"]]) * .8); u_ = np.arange(T) / T * 2 * np.pi; there_ = np.array([.165, .770 + .021, .515]) + np.stack([.012 * np.sin(u_ + 1), 0 * u_, .016 * np.sin(2 * u_)], 1)
    p.add(1 / .006 ** 2, lambda s: s.at("handL", flat_) - J(there_ / S)); p.add(1 / .08 ** 2, lambda s: s.dir("handL", gl_.palm)[:, 1] + .98); p.add(1 / .30 ** 2, lambda s: s.dir("handL", gl_.fwd) - J(np.array([-.55, -.02, .83]))); wrist(p, 62)
    L, H = p.settle(1500, say=False); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); from fingers import put as put_, together; put_(rig, L, "L", "lying"); together(rig, L, "L", .5); close(rig, L, (g,)); Rm, tm = thing(p, "mug"); m = np.linalg.norm((np.asarray(p.state.obj("mug", rim)) - np.asarray(p.state.at("head", (0.0, .010, .125))))[sip > .9], axis=1).max() * S * 1000 if (sip > .9).any() else -1; print(f"   drinks {np.sum((sip[1:] > .5) & (sip[:-1] <= .5))} times, rim at the lips within {m:.0f} mm"); setdown = [int(x) for x in np.flatnonzero((down[1:] > .5) & (down[:-1] <= .5))]; file(rig, job, L, H, fps, dict(propA=(Rm, tm)), dict(hits=[x / fps for x in setdown[:3]]))
def listen(rig, job):
    """A child on a tree stump, listening: fidgets, puts the chin in the hands, sits up again. From somebody who had to wait on a low stool."""
    S, fps = rig.scale, 60; t0, t1 = 17.6, 24.0; f, L, h = seated(rig, "13_05", t0, t1, .34 / S * S, blend=.8); p = Lead(rig, L, h, (0, 0, 0), fps, trunk=60.0, arms=3.0, clav=10.0, legs=1.5); p.stand(np.ones((len(L), 4)), say=False); arms = skinpts(rig, ["foreL", "handL", "foreR", "handR"], 34, .004); p.apart(arms, .008, ("hips", "spine", "chest", "chest2")); p.apart(arms, .012, ("thighL", "thighR"), .005); L, H = p.settle(1200, say=False); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); hands_at_ease(rig, L, H); file(rig, job, L, H, fps, {}, {})

# ---- Shepherd, traders, children -----------------------------------------------------------
def lean(rig, job):
    """Resting on a crook: it stands before his right foot, both hands on it one above the other; the man shifts from leg to leg and looks about. The crook gives a little with him."""
    S = rig.scale; foot = np.array([-.25, 0, .37]); g, gl = grips.get(rig, "crook_R"), grips.get(rig, "crook_L"); low, high = .02, .135
    def more(p, L, h):
        T = p.T; R, P = rig.fk(L, h); mid = (P[:, IX["armR"]] + P[:, IX["armL"]]) / 2 * S; top = np.array([-.275, 1.04 + low, .41]) + (mid - mid.mean(0)) * [.55, 0, .55]; Y = top - foot; Y /= np.linalg.norm(Y, axis=1, keepdims=True); z = np.array([.45, 0, 1.0]) - Y * (Y @ np.array([.45, 0, 1.0]))[:, None]; z /= np.linalg.norm(z, axis=1, keepdims=True); R0 = np.stack([np.cross(Y, z), Y, z], 2); p.free("crook", R0, (foot + Y * 1.02) / S, (.08, .04), calm=.6); p.cuts["crook"] = 2.5; p.add(1 / .0015 ** 2, lambda s: s.obj("crook", (0.0, -1.02 / S, 0.0)) - J(foot / S))
        for k, q, y in (("R", g, low), ("L", gl, high)): p.grip("crook", k, q.R, q.t / S + np.array([0, y / S, 0]), firm=(.002, .06), roll=True); p.follow(**{"arm" + k: .3, "fore" + k: .2, "hand" + k: .2, "clav" + k: 3.0})
        p.clear(skinpts(rig, ["hips", "spine", "chest", "chest2", "neck", "head", "thighR", "thighL", "shinR"], 80, .040), grasp.rod(.018, (0, -1.02, 0), (0, .60, 0)), "crook", gap=.02); p.clear(skinpts(rig, ["head"], 40, .13), grasp.rod(.03, (0, .35, 0), (0, .62, 0)), "crook", gap=.02); p.add(1 / .05 ** 2, lambda s: s.dir("chest2", (0, 1.0, 0))[:, 2] - .13); wrist(p, 60)
    def props(p, L, H): close(rig, L, (g, gl)); return dict(propA=thing(p, "crook"))
    standing(rig, job, *LEANS, more=more, props=props, steps=1500, ease_hands="")
LEANS = ("18_08", 7.90, 16.60)
def sell(rig, job):
    """Behind the counter: the old woman explains her fruit to a customer, the young one counts the money. Nobody here borrows gestures from somebody else in the village."""
    c = dict(goodwife2=("80_14", 13.50, 24.80), woman3=("80_06", 1.20, 14.80)).get(rig.name, ("80_14", 8.50, 18.30)); standing(rig, job, *c, counter=COUNTER, steps=1200)
RING = dict(at=(.25, 5.22), scale=None)
def ring(rig, job):
    """Two children link elbows and swing round each other, change arms and swing back: `girl2` and `boy2` share one centre. From two people who really did."""
    from bvh import take; from follow import flow; from rig import carry, quat; from scipy.signal import butter, sosfiltfilt; from scipy.interpolate import CubicSpline; from scipy.spatial.transform import Rotation as Rr
    S, fps = rig.scale, 60; pair = {"girl2": "20_09", "boy2": "21_09"}; both = {}
    for n, c in pair.items():
        from rig import Rig; r = Rig(n); f = Film(r, c, calm=11, trunk=9); b = take(c); both[n] = (r, f, b.unit)
    # One room for both: the same middle, the same size of step.
    a, b = both["girl2"], both["boy2"]; u = a[2]; mid = None; paths = {n: q[1].h / q[2] * u for n, q in both.items()}; i0, i1 = [int(x * fps) for x in RING["at"]]; mid = ((paths["girl2"] + paths["boy2"]) / 2)[i0:i1].mean(0) * [1, 0, 1]; f = both[rig.name][1]; f.h = (paths[rig.name] - mid) * [1, 0, 1] + f.h * [0, 1, 0]; L, h, _ = f.stretch_both(*RING["at"], .23, .18); h = h + (np.array(0.0)); R, P = rig.fk(L, h); low = np.minimum(*[(P[:, IX["toe" + k]] + np.einsum("tab,b->ta", R[:, IX["toe" + k]], BALL))[:, 1] for k in "LR"]); h[:, 1] -= np.percentile(low, 12)
    T = len(L); p = Lead(rig, L, h, (0, 0, 0), fps, trunk=60.0, legs=6.0, arms=2.0, clav=8.0); p.stand(None, say=False, least=.07, still=.5, off=.9); p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), .010, ("hips", "spine", "chest"))
    # The elbows that are linked meet where both arms already are, half way between.
    other = "boy2" if rig.name == "girl2" else "girl2"; ro, fo, _ = both[other]; fo.h = (paths[other] - mid) * [1, 0, 1] + fo.h * [0, 1, 0]; Lo, ho, _ = fo.stretch_both(*RING["at"], .23, .18); Ro, Po = ro.fk(Lo, ho); ho[:, 1] -= np.percentile(np.minimum(*[(Po[:, IX["toe" + k]] + np.einsum("tab,b->ta", Ro[:, IX["toe" + k]], BALL))[:, 1] for k in "LR"]), 12); Ro, Po = ro.fk(Lo, ho); t = np.arange(T) / fps + RING["at"][0]; R, P = rig.fk(L, h); knob = lambda r_, R_, P_, k: P_[:, IX["hand" + k]] + np.einsum("tab,b->ta", R_[:, IX["hand" + k]], (r_.J[IX["middle1" + k]] - r_.J[IX["hand" + k]]) * .8)
    for k, x, y in (("R", .55, 2.45), ("L", 3.12, 5.16)):
        w = ease(t, x - .10, x + .08) - ease(t, y - .06, y + .10); i = IX["fore" + k]; a_, b_ = P[:, i] * S, Po[:, i] * ro.scale; d_ = b_ - a_; n_ = np.linalg.norm(d_, axis=1, keepdims=True); m = (a_ + b_) / 2 - d_ / n_ * np.clip(n_, .085, .12) / 2; p.add(1 / .010 ** 2, lambda s, i=i, m=m: s.P[:, i] - J(m / S), w)
        q = skinpts(rig, ["fore" + k, "hand" + k], 26, .006); u_, v_ = Po[:, i] * ro.scale / S, Po[:, IX["arm" + k]] * ro.scale / S; near_ = J(u_), J(v_)      # forearm and hand lie round the other one's upper arm, not in it
        def round_(s, q=q, near_=near_): X, u, v = s.skin(q), near_[0][:, None], near_[1][:, None]; e = jnp.clip(jnp.sum((X - u) * (v - u), -1, keepdims=True) / jnp.sum((v - u) ** 2, -1, keepdims=True), 0, 1); return jnp.maximum(.042 / S - jnp.sqrt(jnp.sum((X - u - (v - u) * e) ** 2, -1) + 1e-10), 0)
        p.add(1 / .008 ** 2, round_, w)
    L, H = p.settle(1300, say=False); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); hands_at_ease(rig, L, H, open_=.6)
    file(rig, job, L, H, fps, {}, {})

# ---- At the fruit stall --------------------------------------------------------------------
from jobs import breathe, soften, path, frame, ry, unit_, gaze, upright, hang, dip, loosen, bend      # small helpers of the older jobs
from solve import set_arm, unit
from fingers import put
def browse(rig, job):
    """Choosing at the fruit stall: takes an apple from the tub, turns it in the light, lays it in the basket on the other arm, feels the next one."""
    S, fps, T = rig.scale, 60, 480; t = np.arange(T); f = Film(rig, "80_19", calm=9, trunk=7); f.turned(-f.facing(9.80, 17.80) + np.radians(20)); L, hip, _ = f.stretch(9.80, 17.80, blend=.6, travel=False, home=True); hip = lay(rig, f, L, hip, np.zeros(3)); hip = hip - hip.mean(0) * [1, 0, 1]; T = len(L); t = np.arange(T); reach = soften(np.where((t < 84) | (t > 392), 1.0, 0), .22); L = L.copy(); [L.__setitem__((slice(None), IX[b_]), L[:, IX[b_]] @ Rr_l.from_rotvec(np.outer(np.radians(a_) * reach, ax_)).as_matrix()) for b_, a_, ax_ in (("spine", 4.5, (.94, 0, .34)), ("chest", 4.5, (.94, 0, .34)))]; hip = hip + np.outer(reach, [-.035, -.010, .055]) / S; L0 = L.copy(); L = set_arm(rig, L, "L", 24, 2, 98, 22); L = set_arm(rig, L, "R", 16, 30, 70, 10); p = Lead(rig, L, hip, (0, 0, 0), fps, trunk=40.0, arms=.5, clav=3.0, legs=5.0); p.pace(3.0, 5.0, 6.0, clav=4.0, basket=2.0, apple=5.0, armL=2.5, foreL=2.5); g = grips.get(rig, "apple_R")
    # Basket on the crook of the left arm: it hangs straight down from where the handle lies on the forearm.
    # When the apple comes, the arm swings the basket round to the front to meet it.
    yaw = ry(30); bring = soften(np.where((t > 240) & (t < 342), 1.0, 0), .27)[:, None]; fd = np.array([-.52, .10, .85]) * (1 - bring) + np.array([-.62, .10, .78]) * bring; fd = fd / np.linalg.norm(fd, axis=1, keepdims=True) @ yaw.T; Rb = np.stack([frame((0, 1, 0), [v[0], 0, v[2]]) for v in fd]); b0 = (np.array([.310, 1.120, .085]) * (1 - bring) + np.array([.275, 1.125, .150]) * bring) @ yaw.T; p.free("basket", Rb, b0 / S, (.03, .05)); fv = rig.J[IX["handL"]] - rig.J[IX["foreL"]]; ax = unit_(fv); spot = fv * .26; r = .043 / S
    def rest(s): d = s.dir("foreL", ax); n = unit(J([0, 1.0, 0]) - d * d[:, 1:2]); return s.at("foreL", spot) + n * r + J([0, .0125 / S, 0]) - s.obj("basket", (0, 0, 0))
    p.add(1 / .002 ** 2, rest); p.add(1 / .06 ** 2, lambda s: s.dir("foreL", ax) - J(fd)); p.load("foreL", spot, 3.0); rim_ = grasp.oval(.182, .182, -.41, -.212); tub = grasp.oval(.172, .172, -.41, -.20); p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL"], 40, .012), tub, "basket", firm=.010); p.add(1 / .004 ** 2, lambda s: jnp.maximum(s.obj("basket", (0, 0, 0))[:, 2] + (.178 - .315) / S, 0))
    # The way of the apple, and of the hand before and after it holds one.
    A = np.array([-.235, 1.165, .615]); look = yaw @ np.array([-.065, 1.315, .335]); B_ = np.array([-.050, -.196, .070]); lay_ = Rb[300] @ B_ + b0[300]; over = lay_ + yaw @ [-.055, .105, .115]; pick, drop = 66, 312
    keys = [(0, A + [.03, .075, -.02], (0, -10, 0)), (.95, A, (0, -10, 0)), (1.18, A, (0, -10, 0)), (1.75, A + [.05, .11, -.11], (-15, 5, 0)), (2.45, look, (-50, 40, 0)), (3.0, look + yaw @ [.025, .022, -.02], (-60, 20, 25)), (3.6, look + yaw @ [-.02, -.006, .012], (-50, 50, -10)), (4.5, over, (-8, 75, 0)), (5.05, lay_, (0, 88, 0)), (5.27, lay_, (0, 88, 0)), (5.7, over + [-.02, .02, .02], (-5, 65, 0)), (6.5, A + [.02, .11, -.06], (0, 0, 0)), (6.75, A + [-.10, .034, .02], (0, -18, 0)), (6.98, A + [-.10, .030, .02], (0, -18, 0)), (7.25, A + [-.05, .075, .05], (0, -10, 0)), (7.6, A + [.05, .034, .055], (0, -4, 0))]
    P0, Rm = path(T, keys); Rg0 = Rm; p.free("apple", Rg0, P0 / S, (.80, .06), .3); near = soften(np.where((t > 284) & (t < 322), 1.0, 0), .10); p.add(1 / .004 ** 2, lambda s: s.x["t_apple"], (1 - near) ** 2); p.add(1 / .003 ** 2, lambda s: s.obj("apple", (0, 0, 0)) - s.obj("basket", B_ / S), soften(np.where((t > 298) & (t < 318), 1.0, 0), .04)); p.grip("apple", "R", g.R, g.t / S, firm=(.002, .05)); hand = skinpts(rig, ["handR", "foreR"], 40, .004)
    p.clear(hand, grasp.union(grasp.oval(.03, .03, .885, 1.10), grasp.box((1.2, .0225, .4), (0, .8625, .72))), None); bail = grasp.union(*[grasp.rod(.016, (np.cos(a) * .166, -.262 + np.sin(a) * .253, 0), (np.cos(b) * .166, -.262 + np.sin(b) * .253, 0)) for a, b in zip(np.linspace(0, np.pi, 9)[:-1], np.linspace(0, np.pi, 9)[1:])]); p.clear(hand, bail, "basket"); p.clear(hand, rim_, "basket"); q = skinpts(rig, ["foreL", "handL"], 30, .008); mine = p.held.setdefault("_", None); del p.held["_"]
    show_ = soften(np.where((t > 138) & (t < 232), 1.0, 0), .12); tw = np.sin((t - 138) / 94 * 2 * np.pi); face_ = np.stack([.25 + .95 * tw, .62 + 0 * tw, -.75 + .1 * tw], 1); face_ = face_ / np.linalg.norm(face_, axis=1, keepdims=True) @ yaw.T; p.add(1 / .16 ** 2, lambda s: s.dir("handR", g.palm) - J(face_), show_)
    see = [(0, A), (1.6, A), (2.2, look), (3.9, look), (4.6, lay_), (5.4, lay_), (6.2, A), (7.0, A + [-.08, 0, .03])]; G, _ = path(T, [(a, b, (0, 0, 0)) for a, b in see]); p.follow(neck=6.0, head=3.0); gaze(p, lambda s: J(G / S), 12, 1 / .05 ** 2); p.stand(say=False); p.apart(skinpts(rig, ["foreR", "handR", "armL"], 24), .02); wrist(p, 48)
    L, hip = p.settle(2000); tell(rig, likeness(rig, L0, p.h_, L, hip, fps))
    # What is loose swings: the basket is a pendulum hung on the arm, moved by the arm.
    Rb1, tb1 = thing(p, "basket"); Rb1, tb1 = hang(Rb1, dip(tb1 * S, drop, fps), fps, .29, .40, knock=(drop, .16)); own = lambda f: Rb1[f] @ lay2 + tb1[f]
    Ra, ta = thing(p, "apple"); ta = ta * S; lay2 = Rb1[drop].T @ (ta[drop] - tb1[drop]); turn2 = Rb1[drop].T @ Ra[drop]; sink = ease(t, drop + 3, drop + 26)[:, None] * np.array([.003, -.012, -.006]) + ease(t, drop + 70, drop + 150)[:, None] * np.array([.002, -.020, -.004]); tub_ = A + [0, -.020, 0]; Xa = np.where((t < pick)[:, None], 0, 0) + ta; Xa[:pick] = ta[pick]; Ra = Ra.copy(); Ra[:pick] = Ra[pick]
    for f in range(drop, T): Xa[f] = Rb1[f] @ (lay2 + sink[f]) + tb1[f]; Ra[f] = Rb1[f] @ turn2
    ready = loosen(rig, g, -13, -9, thumb=-7); shut = soften(np.where((t > pick - 10) & (t < drop + 2), 1.0, 0), .05); feel = soften(np.where((t > 412) & (t < 445), .7, 0), .06); w = np.clip(shut + feel, 0, 1); blend_fingers(L, [ready, g], np.stack([1 - w, w], 1)); put(rig, L, "L", ([(50, 60, 34), (55, 64, 36), (59, 66, 38), (62, 66, 38)], (14, -10, 20, 26, 22, .5)))
    print("   basket leans at most", round(float(np.degrees(np.arccos(np.clip(Rb1[:, 1, 1], -1, 1))).max()), 1), "degrees; apple is let go", round(float(np.linalg.norm(ta[drop] - (Rb1[drop] @ B_ + tb1[drop])) * 1000), 1), "mm from its place"); file(rig, job, L, hip, fps, dict(propA=(Rb1, tb1 / S), propB=(Ra, Xa / S)), dict(pick=pick / fps, drop=drop / fps))

# ---- The angler ----------------------------------------------------------------------------
def fish(rig, job):
    """On the edge of the jetty with the legs hanging. How he sits, shifts and looks about comes from somebody who sat waiting for a friend; every now and then
    he lifts the rod to feel whether something is there."""
    from jobs import seat, rz; from scipy.spatial.transform import Rotation as Rr
    S, fps = rig.scale, 60; f = Film(rig, "18_12", calm=9, trunk=7); t0, t1 = .30, 9.30; f.turned(-f.facing(t0, t1)); L, hip, _ = f.stretch(t0, t1, blend=.28, travel=False); T = len(L); t = np.arange(T); L0 = L.copy(); L = set_arm(rig, L, "R", 14, -4, 74, 14); L = set_arm(rig, L, "L", 12, 34, 62, 24); L, hip = seat(rig, L, hip, 0, 0, -.16); p = Lead(rig, L, hip, (0, 0, 0), fps, trunk=40.0, arms=.5, clav=3.0, legs=.3); p.pace(3.0, 3.0, 5.0, clav=4.0, rod=4.0)
    at = lambda f_, w: np.exp(-(((t - f_ + T / 2) % T - T / 2) / w) ** 2); feel = at(300, 20) + .55 * at(338, 16) - .20 * at(372, 22) + .30 * at(96, 26); d0 = np.array([.110, .365, .925]); R0 = np.stack([Rr.from_rotvec([-np.radians(15.0 * f_ + .7 * np.sin(k / T * 6 * np.pi)), np.radians(1.5 * np.sin(k / T * 4 * np.pi)), 0]).as_matrix() @ frame(d0, (0, 1, -.4)) for k, f_ in enumerate(feel)]) @ ry(180)[None]; tr = np.tile(np.array([-.085, .325, .165]), (T, 1)) + np.outer(feel, [0, .095, -.045]); p.free("rod", R0, tr / S, (.06, .04), calm=.5); a, b = grips.get(rig, "rod_R"), grips.get(rig, "rod_L"); p.grip("rod", "R", a.R, a.t / S, roll=True); p.grip("rod", "L", b.R, b.t / S + [0, .20 / S, 0], roll=True)
    p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL", "thighR"], 40, .018), grasp.rod(.015, (0, -.25, 0), (0, .8, 0)), "rod"); p.clear(skinpts(rig, ["foreL", "foreR"], 20, .012), grasp.rod(.013, (0, -.25, 0), (0, .8, 0)), "rod"); h = J(hip); p.add(1 / .004 ** 2, lambda s: s.P[:, 0] - h); J0 = rig.J
    for k, e, ph, wide in (("L", 1, 0, .100), ("R", -1, 1.9, .115)):      # the legs hang and swing a little, each in its own time
        sw = 5.0 * np.sin(t / T * 6 * np.pi + ph) + 2.0 * np.sin(t / T * 10 * np.pi + 2 * ph); sd = unit_(J0[IX["foot" + k]] - J0[IX["shin" + k]]); td = unit_(J0[IX["shin" + k]] - J0[IX["thigh" + k]]); aim = np.stack([np.full(T, .06 * e), np.full(T, -1.0), .10 + np.sin(np.radians(sw))], 1); aim /= np.linalg.norm(aim, axis=1, keepdims=True); p.add(1 / .03 ** 2, lambda s, k=k, sd=sd, aim=aim: s.dir("shin" + k, sd) - J(aim)); p.add(1 / .04 ** 2, lambda s, k=k, td=td, e=e, wide=wide: s.dir("thigh" + k, td) - J(unit_([wide * e * .55, -.045, .99]))); p.add(1 / .08 ** 2, lambda s, k=k, e=e: s.dir("foot" + k, (0, 0, 1)) - J(np.stack([np.full(T, .16 * e), -.34 + .05 * np.sin(t / T * 6 * np.pi + e), np.full(T, .92)], 1)))
    p.clear(skinpts(rig, ["thighL", "thighR", "shinL", "shinR"], 40, .006), grasp.box((.8, .03, 1.0), (0, -.03, -.92)), None, -.012); p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), .02, ("spine", "chest")); p.clear(skinpts(rig, ["handR", "handL", "foreR", "foreL"], 22, .004), grasp.box((.32, .10, .30), (0, .10, .10)), None, .02); wrist(p, 46); el = lambda s, k, x, y, z: s.P[:, IX["fore" + k]] - J(np.array([x, y, z]) / S); p.add(1 / .08 ** 2, lambda s: el(s, "R", -.275, .36, -.06)); p.add(1 / .09 ** 2, lambda s: el(s, "L", .29, .40, .07))
    L, H = p.settle(1800); tell(rig, likeness(rig, L0, p.h_, L, H, fps)); close(rig, L, (a, b)); R, tt = thing(p, "rod"); tip = (tt + R @ (np.array([0, 2.5, .144]) / S)) * S; print("   rod tip from", tip.min(0).round(2), "to", tip.max(0).round(2)); file(rig, job, L, H, fps, dict(propA=(R, tt)), dict(feel=[300 / fps]))

# ---- Butter --------------------------------------------------------------------------------
FILMS["churn"] = dict(film="film_churn_b", at=(2.10, 8.25)); CHURN = (.03, .75, .36)      # middle of the hole in the lid; src/life/folk.ts puts the churn there
def churn(rig, job):
    """Churning butter, from a film of an old countrywoman: quick short strokes with the right hand, the left on the lid, and all the time she turns to her
    neighbour, listens and laughs."""
    from scipy.ndimage import gaussian_filter1d; from scipy.signal import find_peaks
    S, fps = rig.scale, 60; F = FILMS["churn"]; f = Film(rig, F["film"], calm=12, trunk=7); f.floor(.6); way = f.facing(*F["at"]); f.turned(-way); L, h, go = f.stretch(*F["at"], blend=.4, travel=False); T = len(L); h = lay(rig, f, L, h, go); R, P = rig.fk(L, h); gR = grips.get(rig, "broom_R"); i = IX["handR"]; y = (P[:, i] + np.einsum("tab,b->ta", R[:, i], np.asarray(gR.tool()[1])))[:, 1] * S; slow = gaussian_filter1d(y, 40, mode="wrap")
    # In the film her whole trunk goes into every stroke and shakes when she laughs; the reader smoothed that away. It is given back, in time with her own hand.
    from scipy.spatial.transform import Rotation as Rr; rot = lambda a, ax: Rr.from_rotvec(np.outer(np.radians(a), ax)).as_matrix(); beat = gaussian_filter1d((y - slow) / max(np.ptp(y - slow) / 2, 1e-6), 3, mode="wrap"); u_ = np.arange(T) / fps; glad = np.clip(ease(u_, 3.45, 3.85) - ease(u_, 4.95, 5.45), 0, 1); shake = glad * np.sin(2 * np.pi * 4.6 * u_)
    for b_, a_, ax_ in (("spine", -2.4 * beat, (1.0, 0, 0)), ("chest", -2.2 * beat + .9 * shake, (1.0, 0, 0)), ("chest2", -1.5 * beat + 1.2 * shake - 2.5 * glad, (1.0, 0, 0)), ("chest2", 1.6 * beat, (0, 0, 1.0)), ("clavR", 3.0 * beat, (0, 0, -1.0)), ("neck", 2.2 * beat - 3 * glad, (1.0, 0, 0)), ("head", 2.0 * beat - 4 * glad + 1.0 * shake, (1.0, 0, 0))): L[:, IX[b_]] = L[:, IX[b_]] @ rot(a_, ax_)
    h = h + np.stack([0 * beat, .013 * beat / S, -.008 * beat / S], 1); R, P = rig.fk(L, h); p = Lead(rig, L, h, go, fps, trunk=60.0, arms=1.0, clav=8.0); p.stand(f.part(f.sure) > .3, say=False); up = np.clip(1.02 + (y - slow) * 2.7, .90, 1.155); cx, cy, cz = CHURN; hold = .80
    p.free("dash", np.eye(3), np.stack([np.full(T, cx), up - hold, np.full(T, cz)], 1) / S, (.05, .02), calm=.3); p.cuts["dash"] = 8.0; hole = J(np.array([cx, cy, cz]) / S)
    def through(s): d = s.odir("dash", (0, 1.0, 0)); q = hole - s.obj("dash", (0, 0, 0)); return q - d * jnp.sum(q * d, -1, keepdims=True)
    p.add(1 / .002 ** 2, through); p.add(1 / .006 ** 2, lambda s: s.obj("dash", (0, 0, 0))[:, 1] - J((up - hold) / S)); p.grip("dash", "R", gR.R, gR.t / S + [0, hold / S, 0], roll=True, firm=(.002, .06)); c = (rig.J[IX["middle1L"]] - rig.J[IX["handL"]]) * .75; j = IX["handL"]; PL = P[:, j] + np.einsum("tab,b->ta", R[:, j], c); spot = np.array([cx + .085, cy + .030, cz - .075]) / S + (PL - PL.mean(0)) * [.15, 0, .15] + np.stack([.007 * gaussian_filter1d(beat, 6, mode="wrap") + .010 * np.sin(2 * np.pi * u_ / (T / fps)), .003 * np.maximum(beat, 0), -.006 * gaussian_filter1d(beat, 9, mode="wrap")], 1) / S; g = grasp.Grasp(rig, "L"); p.add(1 / .006 ** 2, lambda s: s.at("handL", J(c)) - J(spot)); p.add(1 / .20 ** 2, lambda s: s.dir("handL", g.palm)[:, 1] + .9)
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 24), .014); p.clear(skinpts(rig, ["thighL", "thighR", "shinL", "shinR", "footL", "footR", "toeL", "toeR"], 34, .02), grasp.rod(.15, (cx, 0, cz), (cx, .72, cz)), None); wrist(p, 60); L, H = p.settle(1500); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); close(rig, L, (gR,)); put(rig, L, "L", "soft"); Rd, td = thing(p, "dash"); beats = find_peaks(-up, distance=18, prominence=.03)[0]; print(f"   {len(beats)} strokes of {np.ptp(td[:, 1]) * S * 100:.0f} cm in {T / fps:.1f}s"); file(rig, job, L, H, fps, dict(propA=(Rd, td)), dict(taps=[float(b) / fps for b in beats], way=float(way), film="churn"))

# ---- Home from the field -------------------------------------------------------------------
WALKERS.update({("farmer", "shoulder"): "38_01", ("farmer2", "shoulder"): "35_01"}); STANDING.update({("woman", "rest"): ("40_10", 37.90, 45.95)})
def shoulder(rig, job):
    """Walking with the scythe over the right shoulder, the blade behind, one hand on the wood in front. The handle that stands off from the wood lies in front of the shoulder; it once lay in it."""
    from perform import carried
    def extra(p, L, h, v, T, S):
        c, a = IX["chest2"], IX["armR"]; J0 = rig.J; back = unit_([-.10, .30, -.95]); up = -back; x = unit_(np.cross(up, [0, 1.0, 0]) * -1.0); R = np.stack([x, up, np.cross(x, up)], 1); on = np.array([J0[a][0] + .010 / S, J0[a][1] + .084 / S, J0[a][2] - .005 / S]); t = on - R @ (snath(-.24) / S) - J0[c]; p.hold("scythe", "chest2", R, t); g = grips.get(rig, "hoe_R"); mid = J(np.asarray(g.R).T @ (-np.asarray(g.t) * [1, 0, 1]) / S); hold = snath(.115) / S; p.add(1 / .003 ** 2, lambda s: s.at("handR", mid) - s.tool("scythe", hold)); u = J(np.asarray(g.R)[1]); p.add(1 / .06 ** 2, lambda s: s.dir("handR", u) - s.tdir("scythe", (0, 1.0, 0))); wrist(p, 66)
        return dict(propA=lambda L_, h_: carried(rig, L_, h_, p.held["scythe"])), lambda L_, h_: close(rig, L_, (g,))
    going(rig, job, extra=extra, arms=dict(R=(18, 42, 96, 6)))

# ---- The lute player -----------------------------------------------------------------------
FILMS["lute"] = dict(film="film_lute_a", at=(7.10, 15.10))
from jobs import base, seat, lap, closest, blend_grips
from scipy.spatial.transform import Rotation as Rr_l
def lute(rig, job):
    """Plays the little lute, sitting on a log. Trunk, head and both arms are those of a player of medieval lutes, from a film of one tune without a cut, and so
    is the way the lute is held, its neck nearly level; the fingers play our own tune: two plucks a second, a new chord every two seconds, a foot keeping time."""
    S, fps, T, beat = rig.scale, 60, 480, 30; t = np.arange(T); L, hip = base(rig, "14_31", 4.4, T / fps, fps, .55, 0, .5, cut=2.5); F = FILMS["lute"]; f = Film(rig, F["film"], calm=9, trunk=7); way = f.facing(*F["at"]); f.turned(-way); G, _, _ = f.stretch(*F["at"], blend=.6, travel=False); G = G[:T]
    for b_ in ("hips", "spine", "chest", "chest2", "neck", "head", "clavL", "clavR", "armL", "armR", "foreL", "foreR", "handL", "handR"): L[:, IX[b_]] = G[:, IX[b_]]
    L0 = L.copy(); L, hip = seat(rig, L, hip, .34, 0, -.035); p = Lead(rig, L, hip, (0, 0, 0), fps, trunk=60.0, arms=1.2, clav=6.0, legs=.6); p.pace(3.0, 3.0, 7.0, clav=4.0, hand=10.0, lute=3.0, footL=9.0, toeL=9.0)
    neck, body = grips.lute_shape(); whole = grasp.union(neck, body); up, fw = np.radians(10), np.radians(14); Y = np.array([np.cos(up) * np.cos(fw), np.sin(up), np.cos(up) * np.sin(fw)]); R0 = frame(Y, (-.22, .20, 1)); mid = hip.mean(0) * S + [-.070, .150, .165]; t0 = (mid - R0 @ [0, -.025, -.03]) / S; p.free("lute", R0, t0, (.05, .04))
    # It rests on the right thigh and against the belly, and moves with the body.
    thigh, belly = lap(rig, "thighR", 60, .008), skinpts(rig, ["hips", "spine", "chest"], 70, .010); p.clear(thigh, whole, "lute"); p.clear(belly, whole, "lute"); closest(p, thigh, body, "lute", .001);  R1, P1 = rig.fk(L, hip); c = IX["chest"]; p.extra["c_ride"] = np.einsum("ab,a->b", R1[0, c], t0 - P1[0, c]); p.add(1 / .03 ** 2, lambda s: s.at("chest", s.x["c_ride"]) - s.obj("lute", (0, 0, 0))); th_ = IX["thighR"]; p.extra["c_lap"] = np.einsum("ab,a->b", R1[0, th_], t0 - P1[0, th_]); p.add(1 / .003 ** 2, lambda s: s.at("thighR", s.x["c_lap"]) - s.obj("lute", (0, 0, 0)))
    # The right elbow hangs beside the ribs and the forearm lies on the rim, as the man in the film has it; the lute is smaller than his, so without this it rose.
    RF, PF = rig.fk(G, h_ if False else hip); drop_ = (PF[:, IX["foreR"]] - PF[:, IX["armR"]]).mean(0); drop_ /= np.linalg.norm(drop_); p.add(1 / .10 ** 2, lambda s: (lambda q: q / jnp.linalg.norm(q, axis=1, keepdims=True))(s.P[:, IX["foreR"]] - s.P[:, IX["armR"]]) - J(drop_ + np.array([0, -.12, 0]))); p.add(1 / .03 ** 2, lambda s: jnp.maximum(s.P[:, IX["foreR"], 1] - s.P[:, IX["armR"], 1] + .115 / S, 0))
    # Left hand: chords 1 2 3 2, the fingers lifting off just before each change.
    chords = [grips.get(rig, f"lute_neck_{k}") for k in "123"]; order = [0, 1, 2, 1]; w = np.zeros((T, 3)); [w.__setitem__((slice(i * 120, i * 120 + 120), order[i]), 1) for i in range(4)]; w = np.roll(soften(w, .035), -5, 0); w /= w.sum(1, keepdims=True); off = sum(np.exp(-(((t - i * 120 + 5 + T / 2) % T - T / 2) / 4.5) ** 2) for i in range(4)); Rn, tn = blend_grips(T, chords, w); tn = tn + np.outer(off, [.003, 0, .0025]) / S; p.grip("lute", "L", Rn, tn, firm=(.0015, .03))
    # Right hand: the quill goes down across the strings on the beat and comes back up between, harder on the first of four; the wrist leads it.
    q_ = grips.get(rig, "lute_quill"); half = beat / 2; ph = 2 * np.pi * t / beat; strong = np.array([1.0, .72, .88, .66])[(t // beat) % 4]; strong = soften(strong, .06); across = -np.cos(ph) * .0225 * strong; lift_ = .0035 + .0045 * np.clip(-np.sin(ph), 0, 1) * 0 + .0075 * np.abs(across) / .0225; plucks = [int(x) for x in (np.arange(16) * beat + beat // 4)]
    swing = Rr_l.from_rotvec(np.stack([0 * t, np.radians(15.0) * across / .0225, np.radians(-7.0) * across / .0225], 1)).as_matrix(); tip = np.array(grips.QUILL[0]); move = tip + np.stack([across, .006 * np.sin(ph / 4), lift_ - .0035], 1); Rq = swing @ q_.R; tq = np.einsum("tab,b->ta", swing, q_.t - tip) + move; p.grip("lute", "R", Rq, tq / S, firm=(.0015, .04)); edge = skinpts(rig, ["foreR"], 40, .008); p.clear(edge, body, "lute"); closest(p, edge, body, "lute", .004, .035)
    # Feet: the right one flat, the left keeps the beat with its toes, heel down.
    foot = dict(L=(.125, .300, 12), R=(-.125, .255, -14)); foot = {k: (a / S, b / S, c_) for k, (a, b, c_) in foot.items()}; from jobs import plant; plant(p, L, hip, foot, "R"); x, z, a = foot["L"]; a = np.radians(a); at = lambda o: np.array([x + o[0] * np.cos(a) + o[2] * np.sin(a), 0, z - o[0] * np.sin(a) + o[2] * np.cos(a)]); J0 = rig.J; heel = at(np.array([0, 0, -.05])); toe = at(J0[IX["toeL"]] - J0[IX["footL"]] + [0, 0, .03]); toe = np.tile(toe, (T, 1)); tap = soften(np.clip(np.sin((t / beat - .5) * 2 * np.pi - .9), 0, 1) ** .7, .018); toe[:, 1] = .046 / S * tap
    p.add(1 / .004 ** 2, lambda s: s.at("footL", (0, -.079, -.05)) - J(heel)); p.add(1 / .004 ** 2, lambda s: s.at("toeL", (0, -.016, .03)) - J(toe))
    for k in "LR": p.add(1 / .10 ** 2, lambda s, k=k: s.dir("foot" + k, (1.0, 0, 0))[:, 1])      # both soles level from side to side, also while the toes tap
    h = hip[:, 1].mean(); p.add(1 / .004 ** 2, lambda s: s.P[:, 0, 1] - h); p.add(1 / .012 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J([0, -.035 / S])); p.apart(skinpts(rig, ["foreL", "handL", "armL", "armR"], 18), .01, ("spine", "chest")); wrist(p, 46); L, hip = p.settle(2200); tell(rig, likeness(rig, L0, p.h_, L, hip, fps)); blend_fingers(L, [*chords, loosen(rig, chords[1], -14, -10)], np.concatenate([w * (1 - .85 * off[:, None]), .85 * off[:, None]], 1)); grasp.write(rig, L, q_.fingers)
    Rl, tl = p.state.pose("lute"); Rl, tl = np.asarray(Rl, float), np.asarray(tl, float); hR, hP = rig.fk(L, hip); i = IX["handR"]; ax_ = np.array(grips.QUILL[1]) / np.linalg.norm(grips.QUILL[1]); Fq = frame(ax_, (1, 0, .3)); inh = q_.R.T @ Fq; ph_ = q_.R.T @ (tip + ax_ * .030 - q_.t) / S; quill = (hR[:, i] @ inh, hP[:, i] + hR[:, i] @ ph_)
    q = p.state.skin(thigh); R, tt = p.state.pose("lute"); d = np.asarray(body((jnp.einsum("tba,tnb->tna", R, q - tt[:, None]) * S).reshape(-1, 3))).reshape(q.shape[:2]).min(1); print("   lute to thigh, mm:", (d.min() * 1000).round(1), "to", (d.max() * 1000).round(1)); file(rig, job, L, hip, fps, dict(propA=thing(p, "lute"), propB=quill), dict(plucks=[q / fps for q in plucks], way=float(way), film="lute"))

# ---- Hoeing --------------------------------------------------------------------------------
FILMS["hoe"] = dict(film="film_hoe_a", at=(.60, 6.55))
def hoe(rig, job):
    """Hoeing, from a film of a farmer on his field: hacks, draws the earth towards him, bends for a weed and throws it aside while the hoe leans in his left
    hand, looks up, goes on. Our ground is flat and the gardener lifts the hoe less high than he does on his slope."""
    from scipy.ndimage import gaussian_filter1d; from scipy.optimize import brentq
    S, fps = rig.scale, 60; F = FILMS["hoe"]; f = Film(rig, F["film"], calm=11, trunk=7); f.floor(.6); way = f.facing(*F["at"]); f.turned(-way); f.bridge(("clavL", "armL", "foreL", "handL"), F["at"][0] + 4.42, F["at"][0] + 5.50); L, h, go = f.stretch(*F["at"], blend=.5, travel=False); T = len(L); h = lay(rig, f, L, h, go); u_ = np.arange(T) / fps; whole = T / fps
    # An old woman needs longer to come up again than the farmer in the film. From the grip to the throw her clock runs slower; u_ is the time of the film, frame by frame.
    slow = 1 - .42 * np.clip(ease(u_, 2.55, 2.95) - ease(u_, 3.95, 4.40), 0, 1); clock = np.r_[0, np.cumsum(1 / slow)] / fps; T = int(round(clock[-1] * fps)); u_ = np.interp(np.arange(T) / T * clock[-1], clock, np.arange(len(clock)) / fps); L, h = at_times(L, h, u_ * fps); t = u_ + F["at"][0]; idx = lambda x: int(np.searchsorted(u_, x))
    # Between the strokes he bends for a weed. The picture ends at his belt there; one sees him go down, his arm come up again and fling something behind him.
    down = np.clip(ease(u_, 2.62, 3.20) - ease(u_, 3.56, 4.02), 0, 1); L, h = bow(rig, L, h, np.radians(36) * down, .17 * down, .23 * down); R, P = rig.fk(L, h)
    palm = lambda k: (P[:, IX["hand" + k]] + np.einsum("tab,b->ta", R[:, IX["hand" + k]], (rig.J[IX["middle1" + k]] - rig.J[IX["hand" + k]]) * .8)) * S; A, B = palm("R"), palm("L"); away = np.clip(ease(t, 3.42, 3.62) - ease(t, 4.78, 5.0), 0, 1)
    # While the right hand is away the hoe stands where it was, its blade on the ground.
    still = A.copy(); a_, b_ = idx(3.40 - F["at"][0]), idx(5.02 - F["at"][0]); u = np.linspace(0, 1, b_ - a_)[:, None]; still[a_:b_] = A[a_] * (1 - u) + A[b_] * u; still = gaussian_filter1d(still, 3, axis=0, mode="wrap"); still[:, 1] -= .17 * down; lift = table(u_, [(0, .40), (.10, .30), (.32, -.018), (1.00, -.016), (1.10, .08), (1.32, .76), (1.40, .74), (1.62, -.018), (1.98, -.016), (2.06, .06), (2.24, .52), (2.30, .51), (2.52, -.018), (4.70, -.016), (5.30, -.012), (5.62, .04), (whole - .02, .39), (whole + 1, .40)])[:, 0]; flat = (B - still) * [1, 0, 1]
    # Where the blade goes, seen from above (x, z). The film looks at him from in front and cannot tell how far ahead he strikes; read from his hands alone the blade slid away from her.
    # It comes down an arm's length ahead and is drawn towards the feet, a hand's breadth further to the side each time, and rests while she weeds.
    way_ = table(u_, [(0, -.50, 1.10), (.32, -.49, 1.06), (.62, -.45, .92), (1.00, -.42, .80), (1.10, -.41, .82), (1.36, -.35, 1.04), (1.62, -.34, 1.08), (1.98, -.32, .87), (2.06, -.33, .88), (2.27, -.50, 1.02), (2.52, -.56, 1.05), (2.95, -.51, .90), (4.70, -.50, .89), (5.30, -.50, .90), (5.62, -.50, .95), (whole - .02, -.50, 1.10), (whole + 1, -.50, 1.10)]); near_hip = np.array([.20 + (.06 if rig.name == "woman3" else 0), .15]) + .25 * ((B - B[away < .1].mean(0))[:, [0, 2]]).clip(-.12, .12); flat = (near_hip - way_) @ np.array([[1.0, 0, 0], [0, 0, 1]]); flat = gaussian_filter1d(flat, 5, axis=0, mode="wrap"); flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    up = np.array([brentq(lambda e: still[k, 1] - 1.06 * np.sin(e) - .19 * np.cos(e) - lift[k], -.35, 1.3) if (still[k, 1] - 1.06 * np.sin(-.35) - .19 * np.cos(-.35) - lift[k]) * (still[k, 1] - 1.06 * np.sin(1.3) - .19 * np.cos(1.3) - lift[k]) < 0 else .5 for k in range(T)]); Y = flat * np.cos(up)[:, None] + np.array([0, 1.0, 0]) * np.sin(up)[:, None]; z = np.array([0, -1.0, 0]) + Y * Y[:, 1:2]; z /= np.linalg.norm(z, axis=1, keepdims=True); R0 = np.stack([np.cross(Y, z), Y, z], 2); apart = np.clip(gaussian_filter1d(np.linalg.norm(B - still, axis=1), 6, mode="wrap"), .28, .50)
    p = Lead(rig, L, h, go, fps, trunk=50.0, arms=.7, clav=6.0, legs=5.0); p.pace(3.0, 5.0, 9.0, clav=6.0, hoe=8.0); [rooted(p, k, np.ones(T), seen=1 - np.clip(down * 3, 0, 1)) for k in "LR"]; t0 = np.stack([way_[:, 0], lift, way_[:, 1]], 1) + 1.06 * Y - .19 * z; p.free("hoe", R0, t0 / S, (.25, .10), calm=.3); print(f"   the right hand works {np.linalg.norm(t0 - A, axis=1)[away < .1].mean() * 100:.0f} cm from where the film has it"); gR, gL = grips.get(rig, "hoe_R"), grips.get(rig, "hoe_L"); follow_grip(p, "hoe", "R", gR, 0 * apart, 1 - away, back=True, firm=(.002, .10)); follow_grip(p, "hoe", "L", gL, apart, np.ones(T), back=True, firm=(.002, .10)); edge = J(np.array([0, -1.06, .19]) / S); p.add(1 / .010 ** 2, lambda s: s.obj("hoe", edge)[:, 1] - J(lift / S)); p.add(1 / .025 ** 2, lambda s: s.obj("hoe", edge)[:, jnp.array([0, 2])] - J(way_ / S)); p.add(1 / .003 ** 2, lambda s: jnp.minimum(s.obj("hoe", edge)[:, 1] + .025 / S, 0))
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 24), .012); p.clear(skinpts(rig, ["thighL", "thighR", "shinL", "shinR", "footL", "footR", "hips"], 34, .02), grasp.rod(.018, (0, -1.0, 0), (0, .60, 0)), "hoe"); p.clear(skinpts(rig, ["hips", "spine", "chest"], 50, .070 if rig.name == "woman3" else .035), grasp.rod(.018, (0, -1.0, 0), (0, .60, 0)), "hoe"); wrist(p, 60)
    # The weed: where it grows, the hand closing on it, the tug, and out it comes.
    grows = np.array([-.17, 0, .47]); gw = grasp.Grasp(rig, "R"); mid_ = (rig.J[IX["middle1R"]] - rig.J[IX["handR"]]) * .80 + np.asarray(gw.palm) * .034 / S; LOW = .046; grab = np.clip(ease(u_, 3.06, 3.24) - ease(u_, 3.60, 3.74), 0, 1); tug = .055 * np.clip(ease(u_, 3.44, 3.52), 0, 1); p.add(1 / .012 ** 2, lambda s: s.at("handR", J(mid_)) - J((grows + np.stack([0 * u_, LOW + tug, 0 * u_], 1)) / S), grab); p.add(1 / .35 ** 2, lambda s: s.dir("handR", gw.palm)[:, 1] + .75, grab); p.clear(skinpts(rig, ["handR", "foreR"], 20, .004), lambda q: q[:, 1], None, gap=.006)
    # He works on a slope and looks straight ahead at it; on flat ground the eyes have to go down to the blade, then to the weed. Between the rounds she looks about as he does.
    look = np.stack([way_[:, 0], 0 * u_, way_[:, 1]], 1); w_ = np.clip(ease(u_, 2.6, 3.0) - ease(u_, 3.75, 4.05), 0, 1)[:, None]; look = look * (1 - w_) + grows * w_; at_it = np.clip(1 - ease(u_, 4.05, 4.45) + ease(u_, 5.15, 5.55), 0, 1); p.follow(neck=10.0, head=5.0); gaze(p, lambda s: J(look / S), 20, 1 / .07 ** 2, at_it)
    L, H = p.settle(1900); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); Rh, th = thing(p, "hoe"); e = (th + np.einsum("tab,b->ta", Rh, np.asarray(edge))) * S; hits = [k for k in range(T) if lift[k] < .02 and lift[k - 1] >= .02]; print(f"   blade {e[:, 1].min() * 100:.0f} to {e[:, 1].max() * 100:.0f} cm high, works from {np.percentile(e[:, 2], 5):.2f} to {np.percentile(e[:, 2], 95):.2f} m ahead and {np.median(e[:, 0]):.2f} m aside, strikes at {[round(k / fps, 2) for k in hits]}")
    from jobs import loosen; fist_ = np.clip(ease(u_, 3.24, 3.36) - ease(u_, 4.02, 4.12), 0, 1); w = gaussian_filter1d(np.stack([1 - away, away * (1 - fist_), away * fist_], 1), 3, axis=0, mode="wrap"); blend_fingers(L, [gR, loosen(rig, gR, -18, -26, thumb=-10), loosen(rig, gR, 32, 42, thumb=16)], w / w.sum(1, keepdims=True)); blend_fingers(L, [gL], np.ones((T, 1)))
    # The weed stands in its tuft until she pulls it. In the fist it turns with the hand, then it flies off tumbling, lies there for a while, and the next one grows in its place.
    from scipy.spatial.transform import Rotation as Rr
    R, P = rig.fk(L, H); i = IX["handR"]; hand_ = (P[:, i] + np.einsum("tab,b->ta", R[:, i], mid_)) * S; a = idx(3.36); b = idx(3.70) + int(np.linalg.norm(np.gradient(hand_, axis=0), axis=1)[idx(3.70):idx(4.05)].argmax()) + 2
    Rw = np.tile(np.eye(3), (T, 1, 1)); tw = np.tile(grows, (T, 1)); Rw[a:b] = np.einsum("tab,cb->tac", R[a:b, i], R[a, i]); k_ = ease(np.arange(b - a) / fps, 0, .16)[:, None]; tw[a:b] = hand_[a:b] + np.einsum("tab,tb->ta", Rw[a:b], (grows - hand_[a]) * (1 - k_) + np.array([0, -LOW, 0]) * k_)
    v = (hand_[b - 1] - hand_[b - 4]) / (3 / fps); q_ = np.hypot(v[0], v[2]); v = v * min(1, 2.3 / q_) * [1, 0, 1] + [0, np.clip(v[1], .2, 1.2) + .5, 0]; k = np.arange(1, T - b + 1) / fps; fly = tw[b - 1] + np.outer(k, v) - np.outer(k ** 2, [0, 4.9, 0]); land = int(np.argmax(fly[:, 1] < .022)) if (fly[:, 1] < .022).any() else len(k) - 1; fly[land:] = fly[land] * [1, 0, 1] + [0, .022, 0]; tw[b:] = fly
    spin = np.array([v[2], 0, -v[0]]) / np.hypot(v[0], v[2]); Rw[b:] = Rr.from_rotvec(np.outer(np.minimum(np.arange(1, T - b + 1), land) / max(land, 1) * np.radians(230), spin)).as_matrix() @ Rw[b - 1]
    tw[:, 1] -= .16 * ease(u_, 5.35, 5.58); c_ = idx(5.60); tw[c_:] = grows - np.outer(1 - ease(u_[c_:], 5.60, 5.93), [0, .20, 0]); Rw[c_:] = np.eye(3); print(f"   weed flies {np.linalg.norm((fly[land] - hand_[b - 1])[[0, 2]]):.2f} m; its stalk {np.linalg.norm(hand_[a] - grows - [0, LOW, 0]) * 100:.1f} cm from the middle of the fist, lowest hand {hand_[:, 1].min() * 100:.0f} cm")
    file(rig, job, L, H, fps, dict(propA=(Rh, th), propB=(Rw, tw / S)), dict(hits=[k / fps for k in hits], way=float(way), film="hoe", clock=[round(float(x), 3) for x in u_[::6]], works=[float(np.median(e[:, 0])), float(np.median(e[:, 2]))]))

# ---- At the well ---------------------------------------------------------------------------
def crank(rig, job):
    """Winding the bucket up. No film of this was to be had, so the body's part comes from NVIDIA's Kimodo, which learned it from people; the hands run round
    with the crank, in the rhythm the movement itself has: slower when it is heavy, never twice the same."""
    from jobs_tools import grip_x; from jobs_water import get_grip; from scipy.spatial.transform import Rotation as Rr; from scipy.ndimage import gaussian_filter1d
    S, fps = rig.scale, 60; f = Film(rig, "dream:crank_2", calm=8, trunk=6); f.turned(-f.facing()); L, h, _ = f.stretch(1.00, 5.25, blend=.5, travel=False); T = len(L); n = 2; k = np.arange(T) / T * 2 * np.pi
    # The rhythm: heavy while the handle comes up towards her, easy over the top, and the second turn slower than the first.
    ph = n * k + .30 * np.sin(k + .8) - .36 * (np.cos(n * k + .30 * np.sin(k + .8)) - 1); d = np.gradient(ph) * fps; print(f"   {n} turns in {T / fps:.1f}s, from {2 * np.pi / d.max():.1f} to {2 * np.pi / d.min():.1f} s a turn")
    h = lay(rig, f, L, h, np.zeros(3)); L = L.copy(); [L.__setitem__((slice(None), IX["thigh" + s_]), L[:, IX["thigh" + s_]] @ Rr.from_rotvec([np.radians(a_), 0, 0]).as_matrix()) for s_, a_ in (("L", -8.0), ("R", 8.0))]; h = h + np.array([.02, 0, .13]) / S + np.stack([0 * ph, -.030 - .022 * np.cos(ph - 2.0), 0 * ph], 1) / S; t0 = np.stack([np.zeros(T), 1.12 + .28 * np.cos(ph), .58 + .28 * np.sin(ph)], 1); R0 = Rr.from_rotvec(np.stack([ph, 0 * ph, 0 * ph], 1)).as_matrix(); p = Lead(rig, L, h, (0, 0, 0), fps, trunk=10.0, arms=.4, clav=2.0, legs=2.0); p.pace(3.0, 5.0, 8.0, clav=5.0, crank=9.0); p.stand(say=False); p.free("crank", R0, t0 / S, loose=(.0005, .0005), calm=.1); gL, gR = get_grip(rig, "crankbar_L"), get_grip(rig, "crankbar_R"); grip_x(p, "crank", "L", gL.R, (gL.t + [.050, 0, 0]) / S, firm=(.002, .05), roll=True); grip_x(p, "crank", "R", gR.R, (gR.t + [-.012, 0, 0]) / S, firm=(.002, .05), roll=True)
    want = unit_(np.array([0.0, -.78, .62])); [p.add(1 / .18 ** 2, lambda s, k=k, g=g: hinge(.45, s.dir("hand" + k, g.palm) @ J(want))) for k, g in (("L", gL), ("R", gR))]; post = grasp.union(grasp.box((.075, .55, .075), (-.27, .55, .58)), grasp.box((.055, .085, .085), (-.27, 1.12, .58))); p.clear(skinpts(rig, ["foreR", "handR", "armR", "thighR", "shinR"], 34, .010), post, None, .02); p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 24, .006), .018); wrist(p, 58); lean_ = J(np.sin(np.radians(17 + 11 * np.sin(ph - .25)))); p.add(1 / .10 ** 2, lambda s: s.P[:, 0, 2] - J(h[:, 2].mean() + .055 / S * np.sin(ph - .15))) if False else None; p.add(1 / .07 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - lean_)
    L, H = p.settle(1800); tell(rig, likeness(rig, p.L_, p.h_, L, H, fps)); blend_fingers(L, [gL], np.ones((T, 1))); blend_fingers(L, [gR], np.ones((T, 1))); Rc, tc = thing(p, "crank"); file(rig, job, L, H, fps, dict(propA=(Rc, tc)), dict(turns=int(n)))

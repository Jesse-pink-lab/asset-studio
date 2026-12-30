"""Everything that gets a villager from one place to another. The figure walks on the spot and the ground runs away under it; the speed is filed with
the movement so that the game can move it exactly as fast as its feet push."""
from jobs import *
from scipy.spatial.transform import Rotation as Rr
OFF = {"heel": ("foot", (0, -.079, -.05)), "toe": ("toe", (0, -.016, .03))}
def stride(rig, clip, t0=0.0, strides=2, fps=60, spine=1.0, tilt=1.0, cut=7.0, secs=None, blend=14, say=False):
    """Cuts whole double steps out of a recording: from one furthest-forward left foot to a later one, where the path is straightest, the body looks
    where it goes and the pose repeats best. Returns the loop on the spot, its speed (rest units a second)."""
    from rig import carry
    b = take(clip); D = secs or (b.n - 1) * b.dt - t0 - .02; fr = np.minimum(((t0 + np.arange(int(D * fps)) / fps) / b.dt).astype(int) + 1, b.n - 1); L, hip = carry(rig, b, fr); L, hip = smooth_ref(L, hip, fps, cut, False); _, P = rig.fk(L, hip); n = len(L); f = soften_open(L[:, 0, :, 2], 8); f[:, 1] = 0; f /= np.linalg.norm(f, axis=1, keepdims=True); reach = soften_open(((P[:, IX["footL"]] - P[:, IX["footR"]]) * f).sum(1), 2.5); peak = [i for i in range(5, n - 5) if reach[i] == reach[i - 5:i + 6].max() and reach[i] > .45 * np.percentile(reach, 97)]; best = None
    for a, s in enumerate(peak):
        if a + strides >= len(peak) or peak[a + strides] + blend >= n: continue
        e = peak[a + strides]; d = hip[e] - hip[s]; d[1] = 0; way = np.linalg.norm(d); u = d / (way + 1e-9); off = np.abs((hip[s:e] - hip[s]) @ np.array([u[2], 0, -u[0]])).max(); turn_ = np.degrees(np.arccos(np.clip((f[s:e] @ u), -1, 1))).mean(); gap = deg_(L[s, :BODY], L[e, :BODY]).mean(); st = np.diff(peak[a:a + strides + 1]); mid = [k for k in range(s + 4, e - 4) if reach[k] == reach[k - 4:k + 5].min()]; limp = np.std(np.diff(np.sort(np.r_[peak[a:a + strides + 1], mid]))) / max(np.mean(st) / 2, 1) if len(mid) == strides else 1.0; cost = gap + .5 * turn_ + 120 * off + 25 * limp + (0 if way > .5 else 50)
        if best is None or cost < best[0]: best = (cost, s, e, u, dict(gap=round(float(gap), 1), turned=round(float(turn_)), bend_cm=round(float(off) * 100, 1), limp=round(float(limp), 2)))
    assert best, f"{clip}: only {len(peak)} steps in {D:.1f}s"
    cost, s, e, u, why = best; a = np.arctan2(u[0], u[2]); Y = Rr.from_rotvec([0, -a, 0]).as_matrix(); L, hip = L.copy(), hip @ Y.T; L[:, 0] = Y @ L[:, 0]; T = e - s; v = (hip[e] - hip[s]) / T * fps; k = np.arange(T + blend)
    if say: print(f"   {clip}: from {t0 + s / fps:.1f} s, {why}, cost {cost:.1f}")
    L, hip = L[s:e + blend], hip[s:e + blend] - np.outer(k / fps, [v[0], 0, v[2]]); hip = hip - [hip[:T, 0].mean(), 0, hip[:T, 2].mean()]; L, hip = cycle(L, hip, blend); L, hip = smooth_ref(L, hip, fps, cut, True)
    if spine != 1.0 or tilt != 1.0: from solve import level as lv; keep = hip.copy(); g = L[:, 0, :, 2].mean(0); L, _ = lv(L, hip, spine, float(np.arctan2(g[0], g[2])), tilt); hip = keep
    stride.cost, stride.why = cost, why; return L, hip, float(v[2])
def soften_open(x, n): from scipy.ndimage import gaussian_filter1d; return gaussian_filter1d(x, n, axis=0)
def quat_gap(A, B): return deg_(A[:BODY], B[:BODY])
def deg_(A, B): return np.degrees(np.arccos(np.clip((np.einsum("...ab,...ab->...", A, B) - 1) / 2, -1, 1)))
def tread(p, L, hip, v, fps, high=.035, slow=.45):
    """Feet that stand move with the ground, to the millimetre. Returns the patch of ground under the standing feet for every frame."""
    rig = p.rig; S = rig.scale; R, P = rig.fk(L, hip); T = len(L); lo, hi = np.full((T, 2), 9.0), np.full((T, 2), -9.0); share = {}
    for s in "LR":
        for part, (bone, off) in OFF.items():
            i = IX[bone + s]; q = P[:, i] + R[:, i] @ np.array(off); vz = (np.roll(q[:, 2], -1) - np.roll(q[:, 2], 1)) * fps / 2 + v; ground = np.percentile(q[:, 1], 4); on = (q[:, 1] < ground + high / S) & (np.abs(vz) < slow * v); on = close(on, 5, 4); share[part + s] = on.mean(); want = q.copy(); want[:, 1] = 0
            for a, n in runs(on): k = (a + np.arange(n)) % T; m = q[k]; t = np.arange(n) / fps; z0 = np.mean(m[:, 2] + v * t); want[k, 0] = m[:, 0].mean(); want[k, 2] = z0 - v * t; lo[k] = np.minimum(lo[k], want[k][:, [0, 2]] - .045); hi[k] = np.maximum(hi[k], want[k][:, [0, 2]] + .045)
            w = np.clip(soften(on.astype(float), .012), 0, 1) * on; p.add(1 / .06 ** 2, (lambda b_: lambda s_: s_.dir(b_, (1.0, 0, 0))[:, 1])(bone + s), w); p.add(1 / .003 ** 2, (lambda b_, o_, w_: lambda s_: s_.at(b_, o_) - w_)(bone + s, off, J(want)), w); p.add(1 / .004 ** 2, (lambda b_, o_: lambda s_: jnp.minimum(s_.at(b_, o_)[:, 1] - .002, 0))(bone + s, off))
    # In the air (running) nothing holds the body; there the balance is not asked for.
    fly = lo[:, 0] > 8; lo[fly], hi[fly] = -3, 3; print("   feet stand for", {k: round(float(x), 2) for k, x in share.items()}, "of the time"); return J(lo), J(hi), .03
def runs(on):
    """Unbroken stretches of a ring of flags as (start, length)."""
    T = len(on)
    if on.all(): return [(0, T)]
    if not on.any(): return []
    s = [i for i in range(T) if on[i] and not on[i - 1]]; out = []
    for a in s:
        n = 0
        while on[(a + n) % T] and n < T: n += 1
        out.append((a, n))
    return out
def close(on, gap, least):
    on = on.copy()
    for a, n in runs(~on):
        if n <= gap: on[(a + np.arange(n)) % len(on)] = True
    for a, n in runs(on):
        if n < least: on[(a + np.arange(n)) % len(on)] = False
    return on
def go(rig, job, clip, t0, extra=None, strides=2, spine=1.0, tilt=1.0, arms=None, look=(0, 1.35, 6.0), hands="soft", legs=1.0, pace=(5.0, 7.0, 6.0), secs=None, breath=0, slow=.45, high=.035):
    """A plain walk or run; `extra(p, L, hip, v, T, S)` adds a load and may return (props, after) with after(L, hip) for the fingers."""
    S, fps = rig.scale, 60; stands = job.endswith("_rest")      # the same load, but waiting on the spot
    if stands: L, hip = base(rig, pick(rig, ["dream:gossip_0", "dream:gossip_3", "18_08"]), .55, 6.4, fps, .9, 0, .9, cut=3.0, blend=.8); v = 0.0; breath = 2; pace = (1.6, 1.2, 4.0)
    else: L, hip, v = stride(rig, clip, t0, strides, fps, spine, tilt, secs=secs)
    T = len(L)
    if breath: L = breathe(L, fps, breath)
    for s, a in (arms or {}).items(): L = set_arm(rig, L, s, *a)
    p = Problem(rig, L, hip, fps, True, mass(rig)); p.pace(*pace, head=3.0, neck=3.0); area = plant(p, L, hip) if stands else tread(p, L, hip, v, fps, high, slow); p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 18), .03, ("hips", "spine", "chest", "thighL", "thighR"), firm=.012)
    if look is not None: gaze(p, np.array(look) / S, 9, 1 / .15 ** 2)
    p.follow(thigh=legs, shin=legs, foot=legs, toe=.6, hips=1.5); got = extra(p, L, hip, v, T, S) if extra else None; props, after = got if got else ({}, None); props = props or {}; p.build(support=area); L, hip = p.solve(1800, .02)
    for s in "LR": put(rig, L, s, hands)
    if after:
        got = after(L, hip); L = got if got is not None else L
    q = {k: (f(L, hip) if callable(f) else f) for k, f in props.items()}; print(f"   {v * S:.2f} m/s, {T / fps:.2f}s, {0 if stands else strides * 120 / (T / fps):.0f} steps a minute"); file(rig, job, L, hip, fps, q, dict(speed=v * S) if v else {}); return p, L, hip, v

def sack_shape():
    """The sack that hangs over a shoulder, as a chain of fat links."""
    z = np.linspace(-.26, .20, 6); y = .1 - .95 * z ** 2; return grasp.union(*[grasp.rod(.138, (0, y[k], z[k]), (0, y[k + 1], z[k + 1])) for k in range(5)])
def hand_on_sack(rig, side, name):
    """Hand laid over the front end of the sack from outside, fingers on top, thumb towards the neck of the bag."""
    g = grasp.Grasp(rig, side); e = 1 if side == "L" else -1; R, t = grasp.guess(g, g.J[7] * .70 * g.S, g.palm, (-.45 * e, .62, -.50), (-.75 * e, -.45, -.40), (.120 * e, .150, .165)); return g.fit(sack_shape(), start=(R, t), like="wide", keep=(.05, .5), palm=.004, name=name, relax=.6)
def hand_on_tray(rig, side, name):
    """Hand flat against the side of a round bread basket, fingers forward under its belly."""
    g = grasp.Grasp(rig, side); e = 1 if side == "L" else -1; R, t = grasp.guess(g, g.J[7] * .75 * g.S, g.palm, (-.18 * e, -.12, .97), (-.93 * e, .32, -.10), (.188 * e, .085, .02)); shape = grasp.union(grasp.oval(.170, .170, 0, .07), grasp.oval(.196, .196, .07, .15), grasp.oval(.212, .212, .15, .22)); return g.fit(shape, touch=("index", "middle", "ring", "pinky"), start=(R, t), like="wide", keep=(.05, .5), palm=.004, name=name, relax=.6)
def hand_under(rig, side, name):
    """Hand under the edge of a round bread basket: the palm carries it from below and outside, the fingers reach forward under the bottom."""
    g = grasp.Grasp(rig, side); e = 1 if side == "L" else -1; R, t = grasp.guess(g, g.J[7] * .72 * g.S, g.palm, (-.42 * e, .10, .90), (-.60 * e, .79, -.08), (.158 * e, .006, .03)); shape = grasp.union(grasp.oval(.170, .170, 0, .07), grasp.oval(.196, .196, .07, .15), grasp.oval(.212, .212, .15, .22)); return g.fit(shape, touch=("index", "middle", "ring", "pinky"), start=(R, t), like="wide", keep=(.05, .5), palm=.004, name=name, relax=.6)
grips.MORE.update(sack=hand_on_sack, tray=hand_on_tray, under=hand_under)
def lagging(x, gain, late): x = np.asarray(x); return np.roll(gain * (x - x.mean(0)), late, axis=0)      # a load answers every step a little later and further than the body

WALKS = dict(carter2="dream:walk_1", farmer2="dream:walk_0", goodwife="35_01", farmer3="dream:walk_3", woman2="35_01", monk="dream:walk_3", miller="dream:walk_0", carter="dream:walk_2", maid="35_01")
def walk(rig, job): go(rig, job, WALKS.get(rig.name, "dream:walk_0"), 0.0, look=(0, 1.35, 6.0))
def stroll(rig, job): go(rig, job, "82_11", 0.0, look=(.4, 1.1, 5.0))
def run(rig, job): go(rig, job, "dream:run_2" if rig.name.endswith("2") else "dream:run_0", 0.0, look=(0, 1.0, 5.0), pace=(6.0, 9.0, 7.0), slow=.40, high=.045)
def pray(rig, job):
    """Walks with folded hands and bowed head."""
    def extra(p, L, hip, v, T, S):
        g = {s: grasp.Grasp(rig, s) for s in "LR"};  pads = {s: (g[s].J[7] * .80 + g[s].palm * .019 / S) for s in "LR"}; c = IX["chest2"]; J_ = rig.J[IX["armL"]] * S; R1, P1 = rig.fk(L, hip); at_ = np.array([0, J_[1] - .115, J_[2] + .300]) / S; tie = J(at_ - rig.J[c])
        p.add(1 / .010 ** 2, lambda s: s.at("handL", pads["L"]) - s.at("chest2", tie)); p.add(1 / .004 ** 2, lambda s: s.at("handL", pads["L"]) - s.at("handR", pads["R"])); p.add(1 / .10 ** 2, lambda s: s.dir("handL", g["L"].palm) + s.dir("handR", g["R"].palm)); p.add(1 / .06 ** 2, lambda s: s.dir("handR", g["R"].fwd) - s.dir("handL", g["L"].fwd)); p.add(1 / .10 ** 2, lambda s: s.dir("handL", g["L"].fwd) - s.dir("chest2", unit_([0, .80, .60]))); p.add(1 / .10 ** 2, lambda s: s.dir("handL", g["L"].palm) + s.dir("chest2", (1.0, 0, 0))); wrist(p, 72)
        from fingers import together; return None, lambda L_, h_: [together(rig, L_, k, .95) for k in "LR"] and L_
    go(rig, job, "dream:pray_2", 0.0, extra, arms=dict(L=(16, 26, 98, 40), R=(16, 26, 98, 40)), look=(0, .55, 3.0), hands="flat")
def haul(rig, job):
    """A sack of grain on the right shoulder, held in front by the right hand; the trunk gives way to the other side."""
    def extra(p, L, hip, v, T, S):
        c, a = IX["chest2"], IX["armR"]; J0 = rig.J; from rig import FW; top = rig.V[(np.abs(rig.V[:, 0] - (J0[a][0] + .035)) < .03) & (np.abs(rig.V[:, 2] - J0[a][2]) < .05) & (rig.V[:, 1] > J0[a][1])][:, 1].max(); at = np.array([J0[a][0] - .062 / S, top - .022 / S, J0[a][2] + .010 / S]); R = frame((-.30, 1, .02), (-.16, 0, 1)); p.hold("sack", "chest2", R, at - J0[c], [((0, .10 / S, z / S), 11.0) for z in (-.24, 0, .22)]); g = grips.get(rig, "sack_R"); i = IX["handR"]; hold = p.held["sack"]; cheek = skinpts(rig, ["head"], 70, .006); _, P1 = rig.fk(L, hip)
        spot = hold["t"] + hold["R"] @ (g.t / S); turn = hold["R"] @ g.R; p.add(1 / .003 ** 2, lambda s: s.P[:, i] - s.at("chest2", spot)); p.add(1 / .05 ** 2, lambda s: (s.R[:, i] - jnp.einsum("tab,bc->tac", s.R[:, c], J(turn))).reshape(T, 9)[:, :6]); p.add(1 / .08 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0] - J(np.sin(np.radians(7.5)) + lagging(P1[:, 0, 0] * S, 1.1, 5))); p.add(1 / .06 ** 2, lambda s: s.dir("head", (0, 1, 0))[:, 0] - .25); p.add(1 / .008 ** 2, lambda s: jnp.maximum(.012 - sack_shape()((jnp.einsum("tba,tnb->tna", s.R[:, c], s.skin(cheek) - s.P[:, c, None]) - J(hold["t"])).reshape(-1, 3) @ J(hold["R"]) * S).reshape(T, -1), 0)); wrist(p, 55, "R"); p.follow(arm=.4, fore=.4, hand=.2, thigh=.8, shin=.8)
        return dict(propA=lambda L_, h_: carried(rig, L_, h_, p.held["sack"])), lambda L_, h_: grasp.write(rig, L_, g.fingers)
    go(rig, job, "dream:sack_3" if rig.name == "miller" else "dream:sack_1", 0.0, extra, look=(.2, 1.0, 5.0), arms=dict(R=(62, 40, 128, 10)))
def basket(rig, job):
    """A full basket hung on the left forearm; it swings with the steps, the free arm swings against it."""
    keep = {}
    def extra(p, L, hip, v, T, S):
        fd = unit_([-.34, .10, .93]); Zb = unit_([fd[0], 0, fd[2]]); Rb = frame((0, 1, 0), Zb); R1, P1 = rig.fk(L, hip); c = IX["chest2"]; sh = rig.J[IX["armL"]] * S; b0 = np.array([sh[0] + .135, sh[1] - .235, sh[2] + .175]); path_ = np.tile(b0, (T, 1)) + (P1[:, c] - P1[:, c].mean(0)) * S + np.stack([lagging(P1[:, 0, 0] * S, .35, 6), lagging(P1[:, 0, 1] * S, 1.3, 5), lagging((P1[:, IX["handR"], 2] - P1[:, c, 2]) * S, -.16, 3)], 1); p.free("basket", Rb, path_ / S, (.05, .07)); fv = rig.J[IX["handL"]] - rig.J[IX["foreL"]]; ax = unit_(fv); spot = fv * .42; r = .043 / S
        def rest(s): d = s.dir("foreL", ax); n = unit(J([0, 1.0, 0]) - d * d[:, 1:2]); return s.at("foreL", spot) + n * r + J([0, .0125 / S, 0]) - s.obj("basket", (0, 0, 0))
        p.add(1 / .002 ** 2, rest); p.add(1 / .10 ** 2, lambda s: s.dir("foreL", ax) - J(fd)); p.load("foreL", spot, 3.0); p.clear(skinpts(rig, ["hips", "spine", "chest", "chest2", "thighL"], 60, .014), grasp.oval(.183, .183, -.41, -.16), "basket", firm=.004); p.pace(*((5.0, 7.0, 6.0) if v else (1.6, 1.2, 4.0)), basket=4.0 if v else 1.6, head=3.0, neck=3.0, armL=4.0 if v else 1.6, foreL=4.0 if v else 1.6); p.add(1 / .10 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0] + np.sin(np.radians(2.5))); keep["p"] = p
        def props(L_, h_): R, t = thing(p, "basket"); R, t = hang(R, t * S, 60, .29, .20, 14 if v else 4); keep["b"] = (R, t / S); return keep["b"]
        return dict(propA=props), lambda L_, h_: put(rig, L_, "L", ([(50, 60, 34), (55, 64, 36), (59, 66, 38), (62, 66, 38)], (14, -10, 20, 26, 22, .5)))
    go(rig, job, "dream:basket_0" if rig.name != "goodwife" else "dream:basket_1", 0.0, extra, arms=dict(L=(16, 10, 84, 12)))
def tray(rig, job):
    """A round basket of bread carried in front against the belly, a hand on each side."""
    def extra(p, L, hip, v, T, S):
        R1, P1 = rig.fk(L, hip); c = IX["chest"]; at = np.array([0, rig.J[IX["foreL"]][1] * S - .165, .315]); path_ = np.tile(at, (T, 1)) + (P1[:, c] - P1[:, c].mean(0)) * S + np.stack([lagging(P1[:, 0, 0] * S, .30, 6), lagging(P1[:, 0, 1] * S, 1.1, 5), 0 * P1[:, 0, 0]], 1); side_ = lagging(P1[:, 0, 0] * S, 1.0, 7); up_ = lagging(np.gradient(P1[:, 0, 1] * S, axis=0) * 60, .10, 4); p.free("tray", Rr.from_rotvec(np.stack([up_, 0 * up_, -side_ * 1.1], 1)).as_matrix(), path_ / S, (.05, .05)); p.pace(*((5.0, 7.0, 6.0) if v else (1.6, 1.2, 2.0)), tray=4.0 if v else 1.6, head=3.0, neck=3.0, arm=4.0 if v else 2.0, fore=4.0 if v else 2.0, hand=4.0 if v else 2.0); got = {}
        for s in "LR": g = got[s] = grips.get(rig, f"under_{s}"); p.grip("tray", s, g.R, g.t / S, firm=(.003, .06)); p.load("hand" + s, g.tool()[1], 2.0)
        body = skinpts(rig, ["hips", "spine", "chest"], 60, .018); round_ = grasp.oval(.212, .212, 0, .22); p.clear(body, round_, "tray", firm=.006); closest(p, body, round_, "tray", .004, .010); wrist(p, 66)
        p.clear(skinpts(rig, ["chest", "chest2", "clavL", "clavR", "neck", "head"], 90, .016), grasp.union(grasp.oval(.232, .232, .08, .21), grasp.oval(.190, .190, .20, .335)), "tray", firm=.003)      # the bread is heaped higher than the rim: it once lay in her chest
        return dict(propA=lambda L_, h_: thing(p, "tray")), lambda L_, h_: [grasp.write(rig, L_, got[s].fingers) for s in "LR"] and L_
    go(rig, job, WALKS.get(rig.name, "35_01"), 0.0, extra, arms=dict(L=(16, 20, 84, 4), R=(16, 20, 84, 4)))
def lead(rig, job):
    """Walks at the horse's left cheek, the right hand half an arm's length below its chin on the halter rope."""
    def extra(p, L, hip, v, T, S):
        g = grips.get(rig, "rope_R"); i = IX["handR"]; t = np.arange(T) / T * 2 * np.pi; nod = np.stack([.018 * np.sin(2 * t), .036 * np.sin(4 * t + .6), .034 * np.cos(4 * t)], 1); at = J((np.array([-.36, 1.03, .30]) + nod) / S); R, tt = g.tool(); p.add(1 / .010 ** 2, lambda s: s.at("handR", tt) - at); p.add(1 / .30 ** 2, lambda s: s.dir("handR", R @ np.array([0, 1.0, 0])) - J(unit_([-.82, .43, .37]))); p.load("handR", tt, .8); wrist(p, 45, "R"); p.follow(arm=.3, fore=.3, hand=.3)
        return None, lambda L_, h_: grasp.write(rig, L_, g.fingers)
    go(rig, job, "dream:lead_1", 0.0, extra, arms=dict(R=(22, 10, 80, -8)), look=(-.3, 1.3, 5.0))

# ---- Standing about: takes chosen by person, so that no two in the village stand alike -----------------------------------------
def stand(rig, job, clip, t0, secs, look, cone=16, turn=0.0):
    S, fps = rig.scale, 60; L, hip = base(rig, clip, t0, secs, fps, .9, turn, .9, cut=3.5, blend=.8); L = breathe(L, fps, max(1, round(secs / 3.6)), .8); p = Problem(rig, L, hip, fps, True, mass(rig)); p.pace(1.6, 1.2, 4.0, head=2.6, neck=2.6); area = plant(p, L, hip); gaze(p, lambda s: J(np.tile(np.array(look) / S, (len(L), 1))), cone, 1 / .12 ** 2); p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 20), .03, ("hips", "spine", "chest", "thighL", "thighR"), firm=.010); wrist(p, 50); p.follow(thigh=.8, shin=.8); p.build(support=area); L, hip = p.solve(1500, .02); [put(rig, L, s, "soft") for s in "LR"]; file(rig, job, L, hip, fps)
def pick(rig, takes): return takes[sum(map(ord, rig.name)) % len(takes)]
def rest(rig, job): stand(rig, job, pick(rig, ["dream:gossip_0", "dream:gossip_2", "dream:gossip_3", "18_08"]), .6, 6.4, (.3, 1.4, 3.5), 24)
def chat(rig, job): stand(rig, job, pick(rig, ["dream:talk_0", "dream:talk_1", "dream:talk_2", "dream:talk_3"]), .8, 6.2, (0, 1.5, 1.4), 14)

"""Water and village jobs: maid@crank, goodwife2@wash, farmer2@pump."""
from jobs import *
import hashlib, inspect, pickle
from rig import root


# ---- Custom grips (registered in grips.MORE) -----------------------------------------------------------------------------

def _grip_crankbar(rig, side, name):
    """Overhand fist grip on a 3.4 cm horizontal bar running along X, palm over it, thumb wrapped underneath."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    # Start from the natural closed fist along +Y, rotate its handle axis onto -e*X (thumb pointing inward),
    # then roll around X so fingers point forward (+Z) and palm faces down (-Y).
    R, t = grasp.handle(g)
    Q = np.array([[0, -e, 0], [e, 0, 0], [0, 0, 1.0]])  # maps +Y -> (-e, 0, 0)
    R1, t1 = Q @ R, Q @ t
    d = R1 @ g.fwd
    a = np.arctan2(-d[1], d[2])  # rotate around X so g.fwd points toward +Z
    c_, s_ = np.cos(a), np.sin(a)
    Rx = np.array([[1, 0, 0], [0, c_, -s_], [0, s_, c_]])
    R2, t2 = Rx @ R1, Rx @ t1
    # Check palm points down (-Y); if flipped, rotate 180 about X.
    if (R2 @ g.palm)[1] > 0:
        F = np.diag([1.0, -1.0, -1.0])
        R2, t2 = F @ R2, F @ t2
    bar = grasp.rod(.017, (-.15, 0, 0), (.15, 0, 0))
    return g.fit(bar, start=(R2, t2), like="fist", keep=(.022, .35), palm=.0025, name=name, relax=.4)


def _grip_toggle(rig, side, name):
    """Overhand grip on the bellows toggle (22 cm bar along X, rope going up +Y at x=0), hand beside the rope."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    c = (g.J[7] * .62 + g.pad[0] * .20) * g.S
    x0 = .056 * e
    R, t = grasp.guess(g, c, g.palm, (0, 0, 1), (0, -1, 0), (x0, .014, -.005))
    shape = grasp.union(
        grasp.rod(.0145, (-.11, 0, 0), (.11, 0, 0)),
        grasp.rod(.0135, (0, 0, 0), (0, .75, 0)),
    )
    return g.fit(shape, start=(R, t), like="fist", keep=(.022, .35), palm=.0025, name=name, relax=.45)


def _linen_shape():
    """Exact two-slab surface of the wet linen bundle in metres (matching tool_mesh('linen'))."""
    bot = grasp.box((.185, .030, .208), (-0.002, -0.013, 0.048), r=.016)
    top = grasp.box((.160, .025, .184), (0.028, 0.061, 0.025), r=.014)
    return grasp.union(bot, top)


def _grip_linen(rig, side, name):
    """Flat-cupped hand pressing down on the top of the wet linen bundle for scrubbing."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    c = (g.J[7] * .65 + (g.pad[1] + g.pad[2]) * .175) * g.S
    x0 = .105 if side == "L" else -.065
    R, t = grasp.guess(g, c, g.palm, (-.15 * e, -.08, .98), (-.05 * e, -.99, -.08), (x0, .092, .030))
    return g.fit(
        _linen_shape(),
        touch=("thumb", "index", "middle", "ring", "pinky"),
        start=(R, t),
        like="open",
        keep=(.025, .30),
        palm=.0025,
        facing=.6,
        name=name,
        relax=.45,
    )


def _grip_linenwring(rig, side, name):
    """Side-edge grip on the wet linen bundle for dipping, lifting, and wringing."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    c = (g.J[7] * .60 + g.pad[0] * .25) * g.S
    x0 = .160 if side == "L" else -.120
    R, t = grasp.guess(g, c, g.palm, (-.55 * e, -.75, .36), (-.82 * e, .50, .26), (x0, .062, .025))
    return g.fit(
        _linen_shape(),
        touch=("thumb", "index", "middle", "ring", "pinky"),
        start=(R, t),
        like="cup",
        keep=(.030, .35),
        palm=.004,
        facing=.5,
        name=name,
        relax=.45,
    )


grips.MORE["crankbar"] = _grip_crankbar
grips.MORE["toggle"] = _grip_toggle
grips.MORE["linen"] = _grip_linen
grips.MORE["linenwring"] = _grip_linenwring


def get_grip(rig, name, say=False):
    """Cached custom grip that hashes the MORE implementation as well."""
    k0 = name.split("_")[0]
    fn = grips.MORE[k0]
    src = inspect.getsource(fn) + (inspect.getsource(_linen_shape) if k0 in ("linen", "linenwring") else "")
    code = hashlib.md5(src.encode()).hexdigest()[:8]
    f = root / "build/grips" / f"{rig.name}@{name}.w{code}.pkl"
    if f.exists():
        g = pickle.loads(f.read_bytes())
        g.rig = rig
    else:
        side = name.split("_")[-1] if name.split("_")[-1] in "LR" else "R"
        g = fn(rig, side, name)
        g.shape = None
        g.rig_name = rig.name
        g.x = {k: np.asarray(v) for k, v in g.x.items()}
        r_ = g.rig
        g.rig = None
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(g))
        g.rig = r_
    if say:
        print(f"   {rig.name} {name}: deep {g.deep:.1f}mm, gaps {g.gaps}, t={np.round(g.t, 3)}")
    return g


# ---- Helper: roll grip around a horizontal bar running along the prop's +X axis ------------------------------------------

def grip_x(p, name, side, R, t, when=None, firm=(.002, .035), roll=True):
    """Like Problem.grip, but `roll=True` allows rolling freely around the prop's +X axis (crank handle, toggle)."""
    i = IX["hand" + side]
    T = p.T
    R = jnp.asarray(np.broadcast_to(R, (T, 3, 3)), jnp.float32)
    t = jnp.asarray(np.broadcast_to(t, (T, 3)), jnp.float32)
    if roll:
        back = jnp.einsum("tba,tb->ta", R, -t * jnp.array([0.0, 1.0, 1.0]))
        along = R[:, 0]
        p.add(1 / firm[0] ** 2, lambda s: s.P[:, i] + jnp.einsum("tab,tb->ta", s.R[:, i], back) - s.obj(name, t * jnp.array([1.0, 0.0, 0.0])), when)
        p.add(1 / firm[1] ** 2, lambda s: jnp.einsum("tab,tb->ta", s.R[:, i], along) - s.odir(name, (1, 0, 0)), when)
        return
    p.add(1 / firm[0] ** 2, lambda s: s.P[:, i] - s.obj(name, t), when)
    p.add(1 / firm[1] ** 2, lambda s: (s.R[:, i] - jnp.einsum("tab,tbc->tac", s.pose(name)[0], R)).reshape(T, 9)[:, :6], when)


# ---- Job 1: maid@crank ---------------------------------------------------------------------------------------------------

def crank(rig, job):
    """Winding a heavy bucket up a well: 4 s, two full turns over the top away from the body and back along the bottom."""
    S, fps, T = rig.scale, 60, 240
    t = np.arange(T)
    L, hip = base(rig, "dream:crankw_2", 1.0, T / fps, fps, spine=.85, turn=0.0, tilt=.8, cut=2.2)
    L = set_arm(rig, L, "L", 16, 42, 62, 16)
    L = set_arm(rig, L, "R", 16, 42, 62, 16)
    L = breathe(L, fps, 2, 1.1)

    # Exact crank trajectory: 2 full turns in 4 s, slower pulling UP against the heavy bucket, faster pushing over/down.
    ph = 2 * np.pi * t / (T / 2)
    ph1 = 2 * np.pi * t / T  # subtle 1-loop breathing/variation so turn 1 and turn 2 aren't robotic clones
    a = ph - 0.24 * (np.cos(ph) - 1.0)
    t0 = np.stack([np.zeros(T), 1.12 + 0.28 * np.cos(a), 0.58 + 0.28 * np.sin(a)], 1)
    R0 = Rr_.from_rotvec(np.stack([a, np.zeros(T), np.zeros(T)], 1)).as_matrix()

    # Whole-body rock targets: forward weight shift into the push, tall over top, leg/back drive on the heavy pull-up.
    hip_x_m = 0.015 + 0.032 * np.sin(a) + 0.006 * np.sin(ph1)
    hip_y_m = 0.834 + 0.044 * np.cos(a - 0.35) + 0.005 * np.cos(ph1)
    hip_z_m = 0.110 + 0.132 * np.sin(a - 0.10) + 0.008 * np.sin(ph1)

    hip = hip.copy()
    hip[:, 0] += hip_x_m / S - hip[:, 0].mean()
    hip[:, 1] += hip_y_m / S - hip[:, 1].mean()
    hip[:, 2] += hip_z_m / S - hip[:, 2].mean()

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(2.0, 1.5, 4.8, hand=7.5, head=2.5, neck=2.5, crank=6.0)
    p.free("crank", R0, t0 / S, loose=(.0005, .0005), calm=1.0)

    gL = get_grip(rig, "crankbar_L")
    gR = get_grip(rig, "crankbar_R")
    # Center both hands cleanly on the 30 cm wooden grip (gL.t[0]=+0.051, gR.t[0]=-0.051 -> wrists at +0.101 and -0.063).
    grip_x(p, "crank", "L", gL.R, (gL.t + [0.050, 0, 0]) / S, firm=(.0018, .035), roll=True)
    grip_x(p, "crank", "R", gR.R, (gR.t + [-0.012, 0, 0]) / S, firm=(.0018, .035), roll=True)

    # Keep palms over the bar throughout all 360 deg while letting wrists roll smoothly.
    want_palm = unit_(np.array([0.0, -0.78, 0.62]))
    p.add(1 / .18 ** 2, lambda s: hinge(.52, s.dir("handL", gL.palm) @ J(want_palm)))
    p.add(1 / .18 ** 2, lambda s: hinge(.52, s.dir("handR", gR.palm) @ J(want_palm)))

    # Bucket resistance felt through both hands.
    p.load("handL", gL.tool()[1], 4.2)
    p.load("handR", gR.tool()[1], 4.2)

    # Staggered planted stance: left foot forward to lean over the push, right foot back to drive the heavy lift.
    stance = dict(L=(0.14 / S, 0.27 / S, 10), R=(-0.14 / S, -0.06 / S, -22))
    area = plant(p, L, hip, stance)

    p.add(1 / .020 ** 2, lambda s: s.P[:, 0, 0] - J(hip_x_m / S))
    p.add(1 / .016 ** 2, lambda s: s.P[:, 0, 1] - J(hip_y_m / S))
    p.add(1 / .020 ** 2, lambda s: s.P[:, 0, 2] - J(hip_z_m / S))

    # Trunk leans strongly forward pushing over top/front (~35 deg), pulls back nearly upright (~6 deg) hauling up.
    lean = np.sin(np.radians(20.5 + 14.5 * np.sin(a - 0.25) + 1.5 * np.sin(ph1)))
    p.add(1 / .085 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(lean))
    p.add(1 / .09 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0])
    p.add(1 / .10 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - np.sin(np.radians(-4)))
    p.add(1 / .12 ** 2, lambda s: s.dir("hips", (0, 0, 1))[:, 0] - np.sin(np.radians(-8)))

    # Keep elbows slightly relaxed (avoid hyperextension on push) and gently down near top of stroke.
    for k in "LR":
        u_ = unit_(rig.J[IX["fore" + k]] - rig.J[IX["arm" + k]])
        f_ = unit_(rig.J[IX["hand" + k]] - rig.J[IX["fore" + k]])
        p.add(1 / .12 ** 2, lambda s, k=k, u_=u_, f_=f_: hinge(jnp.sum(s.dir("arm" + k, u_) * s.dir("fore" + k, f_), -1), np.cos(np.radians(18))))
        p.add(1 / .07 ** 2, lambda s, k=k: hinge(s.P[:, IX["fore" + k], 1], 1.24 / S))

    # Natural gaze following down into the well, dipping slightly with the push.
    look = np.stack([np.zeros(T), 1.06 - 0.08 * np.sin(a), np.full(T, 0.70)], 1) / S
    gaze(p, lambda s: J(look), 16)
    wrist(p, 42)

    # Clearances: arms out of trunk, right arm/body cleanly clear of well post and iron hub.
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 24, .006), .024)
    p.apart(skinpts(rig, ["armL", "armR"], 14), .012, ("chest", "spine"))
    post = grasp.union(
        grasp.box((.075, .55, .075), (-.27, .55, .58)),
        grasp.box((.055, .085, .085), (-.27, 1.12, .58)),
    )
    p.clear(skinpts(rig, ["foreR", "handR", "armR", "thighR", "shinR"], 34, .010), post, None, .024)

    p.follow(arm=.06, fore=.04, hand=.03, clav=.55, head=.5, neck=.5, thigh=.35, shin=.35, foot=.5, hips=.4, spine=.5, chest=.5, chest2=.5)
    p.build(support=area)
    L, hip = p.solve(2400, .02, say=True)

    blend_fingers(L, [gL], np.ones((T, 1)))
    blend_fingers(L, [gR], np.ones((T, 1)))

    Rc, tc = thing(p, "crank")
    err_mm = np.linalg.norm(tc * S - t0, axis=1).max() * 1000
    print(f"   crank axle drift max {err_mm:.2f} mm, turns={((a[-1]-a[0])/(2*np.pi)):.3f}")
    file(rig, job, L, hip, fps, dict(propA=(Rc, tc)), dict(turns=2))


# ---- Job 2: goodwife2@wash -----------------------------------------------------------------------------------------------

def wash(rig, job):
    """Kneeling at the water: rubs wet linen on a flat stone (~45 rubs/min), dips it in the water beyond, lifts & wrings it, rubs again."""
    S, fps, T = rig.scale, 60, 480
    t = np.arange(T)
    sec = t / fps

    # Start from dream:wash_3 (symmetrical two-knee kneeling), slowed slightly so the 8s loop stays inside the kneeling stretch.
    L, hip = base(rig, "dream:wash_3", 1.5, T / fps, fps, spine=.9, turn=0.0, tilt=.9, cut=2.0, speed=.72)
    L = set_arm(rig, L, "L", 16, 48, 52, 16)
    L = set_arm(rig, L, "R", 16, 48, 52, 16)
    L = breathe(L, fps, 3, 1.0)

    # Linen trajectory (origin in metres; bottom of mesh at local y=-0.044, stone top y=0.10, stone z=[0.34, 0.76], water y=-0.05).
    on_stone = 0.144
    keys = [
        (0.00, (0.00, on_stone, 0.46), (-2, 0, 0)),
        (0.55, (0.00, on_stone, 0.65), (3, 0, 0)),
        (1.15, (0.00, on_stone, 0.44), (-3, 0, 0)),
        (1.75, (0.00, on_stone, 0.66), (3, 0, 0)),
        (2.35, (0.00, on_stone, 0.44), (-3, 0, 0)),
        (2.95, (0.00, on_stone, 0.65), (3, 0, 0)),
        (3.40, (0.00, on_stone, 0.50), (0, 0, 0)),
        # Lift clearly over far edge of stone (z=0.76) and pitch steeply (+52 deg) so front dips deep in water while back stays above stone
        (3.85, (0.00, 0.21, 0.68), (26, 0, 0)),
        (4.25, (0.00, 0.115, 0.80), (52, -4, 0)),
        (4.55, (0.022, 0.105, 0.81), (54, 6, 0)),
        (4.85, (0.00, 0.22, 0.70), (24, 0, 0)),
        # Lift in front of chest and wring vigorously twice
        (5.28, (0.00, 0.45, 0.40), (-24, 0, -4)),
        (5.60, (-0.012, 0.47, 0.38), (-30, 7, 18)),
        (5.92, (0.010, 0.44, 0.40), (-22, -5, -10)),
        (6.24, (-0.012, 0.47, 0.38), (-32, 8, 19)),
        (6.55, (0.00, 0.38, 0.45), (-12, 0, 0)),
        # Lay back onto stone and finish with one full scrub into loop start
        (7.00, (0.00, on_stone, 0.46), (-2, 0, 0)),
        (7.50, (0.00, on_stone, 0.64), (3, 0, 0)),
    ]
    P0, R0 = path(T, keys, fps)

    wring_hold = soften(np.where((sec >= 3.55) & (sec <= 6.85), 1.0, 0.0), .24, fps)
    wring_act = soften(np.where((sec >= 5.20) & (sec <= 6.55), 1.0, 0.0), .13, fps)
    dip_act = soften(np.where((sec >= 3.85) & (sec <= 4.85), 1.0, 0.0), .13, fps)

    rub_drive = np.clip((P0[:, 2] - 0.54) / 0.11, -1.0, 1.0) * (1.0 - wring_hold)
    hip_z_m = 0.068 + 0.072 * rub_drive + 0.095 * dip_act - 0.088 * wring_act
    hip_y_m = 0.444 + 0.018 * rub_drive + 0.008 * dip_act - 0.048 * wring_act
    hip_x_m = 0.008 * np.sin(2 * np.pi * t / T)

    hip = hip.copy()
    hip[:, 0] += hip_x_m / S - hip[:, 0].mean()
    hip[:, 1] += hip_y_m / S - hip[:, 1].mean()
    hip[:, 2] += hip_z_m / S - hip[:, 2].mean()

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.8, 1.4, 4.5, hand=6.5, head=2.5, neck=2.5, linen=4.0)
    p.free("linen", R0, P0 / S, loose=(.07, .016), calm=1.0)

    gLs = get_grip(rig, "linen_L")
    gRs = get_grip(rig, "linen_R")
    gLw = get_grip(rig, "linenwring_L")
    gRw = get_grip(rig, "linenwring_R")

    w_blend = np.stack([1.0 - wring_hold, wring_hold], 1)
    RL, tL = blend_grips(T, [gLs, gLw], w_blend)
    RR, tR = blend_grips(T, [gRs, gRw], w_blend)

    # Clean opposing wrist twist during the two wringing squeezes without pushing hands inside the cloth edge.
    twist_wave = wring_act * (
        np.exp(-((sec - 5.60) / 0.22) ** 2) + 1.06 * np.exp(-((sec - 6.24) / 0.22) ** 2)
    )
    RL = Rr_.from_rotvec(np.stack([np.radians(30.0) * twist_wave, np.zeros(T), np.zeros(T)], 1)).as_matrix() @ RL
    RR = Rr_.from_rotvec(np.stack([np.radians(-30.0) * twist_wave, np.zeros(T), np.zeros(T)], 1)).as_matrix() @ RR
    tL = tL + np.outer(twist_wave, [-0.005, 0.005, 0.003]) / S
    tR = tR + np.outer(twist_wave, [0.005, -0.005, -0.003]) / S

    p.grip("linen", "L", RL, tL, firm=(.003, .055))
    p.grip("linen", "R", RR, tR, firm=(.003, .055))

    # Opposing elbow lift/drop makes the wringing wrench clearly visible in silhouette.
    p.add(1 / .055 ** 2, lambda s: (s.P[:, IX["foreL"], 1] - 0.56 / S) * J(twist_wave))
    p.add(1 / .055 ** 2, lambda s: (s.P[:, IX["foreR"], 1] - 0.45 / S) * J(twist_wave))

    p.load("handL", gLw.tool()[1], 1.0)
    p.load("handR", gRw.tool()[1], 1.0)

    # Both knees and toes cleanly planted on the ground without sliding or sinking.
    for k, e in (("L", 1), ("R", -1)):
        knee_spot = J([0.145 * e / S, 0.058 / S, 0.205 / S])
        toe_spot = J([0.105 * e / S, 0.002 / S, -0.185 / S])
        p.add(1 / .008 ** 2, lambda s, k=k, q=knee_spot: s.at("shin" + k, (0, 0, 0)) - q)
        p.add(1 / .005 ** 2, lambda s, k=k, q=toe_spot: s.at("toe" + k, (0, -.016, .03)) - q)
        p.clear(skinpts(rig, ["shin" + k, "thigh" + k], 28, .003), grasp.box((2.0, .20, 2.0), (0, -.20, 0)), None, .001)

    p.add(1 / .020 ** 2, lambda s: s.P[:, 0, 0] - J(hip_x_m / S))
    p.add(1 / .018 ** 2, lambda s: s.P[:, 0, 1] - J(hip_y_m / S))
    p.add(1 / .020 ** 2, lambda s: s.P[:, 0, 2] - J(hip_z_m / S))

    lean_deg = 49.0 + 10.5 * rub_drive + 6.5 * dip_act - 28.0 * wring_act
    p.add(1 / .085 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))
    p.add(1 / .09 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0] - J(0.08 * twist_wave))
    p.add(1 / .10 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0])
    p.add(1 / .12 ** 2, lambda s: s.dir("hips", (0, 0, 1))[:, 0])

    stone = grasp.box((.26, .05, .21), (0, .05, .55))
    p.clear(skinpts(rig, ["handL", "handR", "foreL", "foreR"], 28, .004), stone, None, .005)
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22, .006), .018)
    for pt in ((0.0, -0.044, -0.15), (0.0, -0.044, 0.0), (0.0, -0.044, 0.14)):
        q_pt = J(np.array(pt) / S)
        p.add(1 / .004 ** 2, lambda s, q=q_pt: hinge(.100 / S, s.obj("linen", q)[:, 1]) * (s.obj("linen", q)[:, 2] < .765 / S) * (s.obj("linen", q)[:, 2] > .33 / S))

    gaze(p, lambda s: s.obj("linen", (0, 0.03 / S, 0)), 14)
    wrist(p, 48)

    p.follow(arm=.05, fore=.04, hand=.03, clav=.4, head=.4, neck=.4, thigh=.25, shin=.25, foot=.2, toe=.2, hips=.3, spine=.35, chest=.35, chest2=.35)
    p.build(support=(J([-.20 / S, -.21 / S]), J([.20 / S, .45 / S]), .04))
    L, hip = p.solve(2400, .02, say=True)

    gLw_tight = loosen(rig, gLw, 8, 10, thumb=5)
    gRw_tight = loosen(rig, gRw, 8, 10, thumb=5)
    tw = np.clip(twist_wave, 0, 1)
    w_f = np.stack([1.0 - wring_hold, wring_hold * (1.0 - tw), wring_hold * tw], 1)
    blend_fingers(L, [gLs, gLw, gLw_tight], w_f)
    blend_fingers(L, [gRs, gRw, gRw_tight], w_f)

    Rl, tl = thing(p, "linen")
    front_tip = (tl + Rl @ (np.array([0.0, -0.044, 0.25]) / S)) * S
    print(f"   linen origin y: {(tl[:,1]*S).min():.3f}..{(tl[:,1]*S).max():.3f} m; front tip minY={front_tip[:,1].min():.3f} m at z={front_tip[front_tip[:,1].argmin(), 2]:.3f} m")
    file(rig, job, L, hip, fps, dict(propA=(Rl, tl)), dict(dip=4.4, wring=[5.60, 6.24]))


# ---- Job 3: farmer2@pump -------------------------------------------------------------------------------------------------

def pump(rig, job):
    """Pulling an overhead bellows toggle: 5.4 s, three 1.8 s pulls (y 1.62 -> 1.22 -> 1.62 at x 0.08, z 0.42).
    Right hand pulls overhand, body sinks with it, bellows draw it back up so the hand gives way; left hand rests on hip and helps on pull 2."""
    S, fps, T = rig.scale, 60, 324
    t = np.arange(T)
    sec = t / fps

    # Start from dream:pumpw_2 (left hand on hip, right arm reaching overhead and pulling down repeatedly).
    L, hip = base(rig, "dream:pumpw_2", 0.65, T / fps, fps, spine=.85, turn=np.radians(14), tilt=.85, cut=2.0)
    L = set_arm(rig, L, "R", 20, 62, 65, 45)
    L = set_arm(rig, L, "L", 22, 8, 72, 30)
    L = breathe(L, fps, 3, 1.0)

    # Toggle trajectory: 3 pulls of 1.8 s each (0.0, 1.8, 3.6 s).
    # Each beat: decisive downward pull (0.00 -> 0.68 s), brief compressed dwell (0.68 -> 0.90 s), smooth passive rise pulled by bellows (0.90 -> 1.72 s).
    keys = []
    for k in range(3):
        b = k * 1.8
        tilt_z = 0.0 if k == 1 else -3.0
        keys += [
            (b + 0.00, (0.08, 1.62, 0.42), (0, 0, tilt_z * 0.4)),
            (b + 0.14, (0.08, 1.60, 0.42), (0, 0, tilt_z * 0.7)),
            (b + 0.68, (0.08, 1.22, 0.42), (0, 0, tilt_z)),
            (b + 0.90, (0.08, 1.22, 0.42), (0, 0, tilt_z)),
            (b + 1.38, (0.08, 1.48, 0.42), (0, 0, tilt_z * 0.6)),
            (b + 1.72, (0.08, 1.62, 0.42), (0, 0, tilt_z * 0.4)),
        ]
    P0, R0 = path(T, keys, fps)
    y_norm = np.clip((1.62 - P0[:, 1]) / 0.40, 0.0, 1.0)  # 0 at top (1.62), 1 at bottom (1.22)
    P0[:, 0] = 0.08
    P0[:, 2] = 0.42
    P0[:, 1] = 1.62 - 0.40 * y_norm

    pull_vel = np.gradient(y_norm, 1.0 / fps)
    pulling = soften(np.clip(pull_vel / 1.0, 0.0, 1.0), .09, fps)
    yielding = soften(np.clip(-pull_vel / 0.8, 0.0, 1.0), .09, fps)

    # Compactly-supported smoothstep masks (zero Gaussian tail leak!) give a clean ~0.45 s glide between hip and toggle.
    help_on = ease(sec, 1.64, 1.82) * (1.0 - ease(sec, 2.66, 2.84))
    on_hip = (1.0 - ease(sec, 0.98, 1.20)) + ease(sec, 3.28, 3.52)
    on_hip = np.clip(on_hip, 0.0, 1.0)

    # Body sinks noticeably with each pull (~6 cm single-hand, ~7.5 cm two-hand), rises gently as the bellows lift the rope.
    sink_scale = 1.0 + 0.24 * help_on
    hip_x_m = 0.025 + 0.012 * y_norm
    hip_y_m = 0.938 - 0.060 * y_norm * sink_scale
    hip_z_m = 0.022 + 0.038 * y_norm * sink_scale

    hip = hip.copy()
    hip[:, 0] += hip_x_m / S - hip[:, 0].mean()
    hip[:, 1] += hip_y_m / S - hip[:, 1].mean()
    hip[:, 2] += hip_z_m / S - hip[:, 2].mean()

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.8, 1.4, 4.0, hand=5.5, armL=2.6, foreL=2.6, handL=3.8, head=2.5, neck=2.5, pull=4.5)
    p.free("pull", R0, P0 / S, loose=(.018, .0025), calm=1.0)

    gR = get_grip(rig, "toggle_R")
    gL = get_grip(rig, "toggle_L")

    # Right hand: crisp overhand grip rolling gently around X (-10 deg at top to +10 deg at bottom, slight upward yield on return).
    roll_R = np.radians(-10.0 + 20.0 * y_norm - 5.0 * yielding)
    Rx_R = Rr_.from_rotvec(np.stack([roll_R, np.zeros(T), np.zeros(T)], 1)).as_matrix()
    RR = Rx_R @ gR.R
    tR_off = np.array([gR.t[0], 0.0, 0.0]) + np.einsum("tab,b->ta", Rx_R, np.array([0.0, gR.t[1], gR.t[2]]))
    p.grip("pull", "R", RR, tR_off / S, firm=(.0018, .038))

    # Left hand: crisp overhand grip on the left side of the toggle during Pull 2.
    roll_L = np.radians(-10.0 + 20.0 * y_norm)
    Rx_L = Rr_.from_rotvec(np.stack([roll_L, np.zeros(T), np.zeros(T)], 1)).as_matrix()
    RL = Rx_L @ gL.R
    tL_off = np.array([gL.t[0], 0.0, 0.0]) + np.einsum("tab,b->ta", Rx_L, np.array([0.0, gL.t[1], gL.t[2]]))
    p.grip("pull", "L", RL, tL_off / S, when=help_on, firm=(.0028, .048))

    # Keep both elbows comfortably below shoulders.
    p.add(1 / .06 ** 2, lambda s: hinge(s.P[:, IX["foreL"], 1], 1.32 / S))
    p.add(1 / .06 ** 2, lambda s: hinge(s.P[:, IX["foreR"], 1], 1.38 / S))

    # Left hand rests solidly ON the left hip/belt during Pulls 1 and 3 (0.195m is right on the tunic belt; no apart-from-hips fight!).
    palm_L = gL.J[7] * 0.55
    p.add(1 / .012 ** 2, lambda s: s.at("handL", palm_L) - s.at("hips", (0.194 / S, 0.045 / S, 0.025 / S)), on_hip)
    p.add(1 / .18 ** 2, lambda s: s.dir("handL", gL.palm) - J(unit_([-0.92, -0.35, 0.15])), on_hip)
    p.add(1 / .065 ** 2, lambda s: s.at("foreL", (0, 0, 0)) - s.at("hips", (0.31 / S, 0.15 / S, -0.09 / S)), on_hip)

    p.load("handR", gR.tool()[1], 3.8)

    stance = dict(L=(0.16 / S, -0.03 / S, 24), R=(-0.14 / S, 0.10 / S, 4))
    area = plant(p, L, hip, stance)

    p.add(1 / .018 ** 2, lambda s: s.P[:, 0, 0] - J(hip_x_m / S))
    p.add(1 / .016 ** 2, lambda s: s.P[:, 0, 1] - J(hip_y_m / S))
    p.add(1 / .018 ** 2, lambda s: s.P[:, 0, 2] - J(hip_z_m / S))

    # Trunk leans into each downward pull with subtle right-shoulder commitment, straightens smoothly on passive bellows lift.
    lean_deg = 6.5 + 8.5 * y_norm * sink_scale + 2.8 * pulling
    p.add(1 / .085 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))
    p.add(1 / .09 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0] - J(-0.055 * pulling * (1.0 - help_on)))
    p.add(1 / .09 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(14.0 - 5.5 * y_norm))))
    p.add(1 / .10 ** 2, lambda s: s.dir("hips", (0, 0, 1))[:, 0] - np.sin(np.radians(14.0)))

    p.add(1 / .07 ** 2, lambda s: s.P[:, IX["foreR"], 0] - J(-0.23 / S - 0.04 / S * yielding))

    look = np.stack([np.full(T, 0.08), 1.48 - 0.12 * y_norm, np.full(T, 0.95)], 1) / S
    gaze(p, lambda s: J(look), 16)
    wrist(p, 38)

    # Keep right arm clear of full trunk, and left arm clear of upper trunk (chest/spine) while allowing left palm to rest on hip!
    p.apart(skinpts(rig, ["foreR", "handR"], 24, .006), .018)
    p.apart(skinpts(rig, ["foreL", "handL"], 24, .006), .014, ("spine", "chest", "chest2"))
    p.apart(skinpts(rig, ["armR", "armL"], 14), .010, ("chest", "spine"))

    p.follow(arm=.06, fore=.04, hand=.03, clav=.45, head=.5, neck=.5, thigh=.35, shin=.35, foot=.5, hips=.4, spine=.5, chest=.5, chest2=.5)
    p.build(support=area)
    L, hip = p.solve(2400, .02, say=True)

    # Fingers: right hand grips firmly on pulls and yields slightly looser as the bellows lift the handle.
    gR_yield = loosen(rig, gR, -10, -12, thumb=-6)
    w_r = np.clip(yielding * 0.85, 0, 1)
    blend_fingers(L, [gR, gR_yield], np.stack([1.0 - w_r, w_r], 1))

    # Left hand: relaxed soft curve resting on hip, closes firmly around toggle during pull 2.
    gL_hip = loosen(rig, gL, -22, -26, thumb=-12)
    w_l = np.clip(help_on, 0, 1)
    blend_fingers(L, [gL_hip, gL], np.stack([1.0 - w_l, w_l], 1))

    Rp, tp = thing(p, "pull")
    print(f"   toggle y: {(tp[:,1]*S).min():.3f}..{(tp[:,1]*S).max():.3f} m; x: {(tp[:,0]*S).mean():.3f}; z: {(tp[:,2]*S).mean():.3f}")
    file(rig, job, L, hip, fps, dict(propA=(Rp, tp)), dict(pulls=[0.68, 2.48, 4.28]))

"""Seven villager tool jobs: chop, sweep, scythe, hoe, crank, wash, pump.

All lengths given to the solver are in rest units (metres divided by S = rig.scale).
"""
from jobs import *
import numpy as np, jax, jax.numpy as jnp
from scipy.spatial.transform import Rotation as Rr


def _rx_mat(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry_mat(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rz_mat(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def grip_x(p, name, side, R, t, x_off=0.0, when=None, firm=(0.002, 0.035), roll=True):
    """Hand grips a horizontal handle running along the prop's +X axis.

    When roll=True, the hand is free to roll around the prop's +X axis (unlike
    Problem.grip(roll=True), which hardcodes rolling around +Y).
    """
    i = IX["hand" + side]
    T = p.T
    R = jnp.asarray(np.broadcast_to(R, (T, 3, 3)), jnp.float32)
    t_arr = np.broadcast_to(np.asarray(t, float), (T, 3)).copy()
    if np.ndim(x_off) == 0:
        t_arr[:, 0] += float(x_off)
    else:
        t_arr[:, 0] += np.asarray(x_off, float)
    t = jnp.asarray(t_arr, jnp.float32)
    if roll:
        # Vector from hand bone to handle centerline (y=0, z=0 in prop frame), expressed in hand frame
        back = jnp.einsum("tba,tb->ta", R, -t * jnp.array([0.0, 1.0, 1.0]))
        along = R[:, 0]  # prop +X axis seen from hand frame
        p.add(
            1 / firm[0] ** 2,
            lambda s: s.P[:, i]
            + jnp.einsum("tab,tb->ta", s.R[:, i], back)
            - s.obj(name, t * jnp.array([1.0, 0.0, 0.0])),
            when,
        )
        p.add(
            1 / firm[1] ** 2,
            lambda s: jnp.einsum("tab,tb->ta", s.R[:, i], along)
            - s.odir(name, (1.0, 0.0, 0.0)),
            when,
        )
        return
    p.add(1 / firm[0] ** 2, lambda s: s.P[:, i] - s.obj(name, t), when)
    p.add(
        1 / firm[1] ** 2,
        lambda s: (s.R[:, i] - jnp.einsum("tab,tbc->tac", s.pose(name)[0], R)).reshape(T, 9)[:, :6],
        when,
    )


# ---- Custom grips registered in grips.MORE ------------------------------------------------

def _grip_crankx(rig, side, name):
    """Hand around a horizontal crank handle running along X (radius 0.017m).
    Palm faces forward/down (+Z/-Y) as pushing over top; thumbs point inward toward x=0."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    # Start from standard Y-handle fist, then map +Y (thumb direction) -> -e * X (thumbs inward)
    R0, t0 = grasp.handle(g, tilt=0.05)
    # Map handle +Y -> (-e, 0, 0), +Z -> (0, 0, 1)
    if side == "L":
        # +Y -> -X, +Z -> +Z => +X -> +Y
        Q = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    else:
        # +Y -> +X, +Z -> +Z => +X -> -Y
        Q = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    bar = grasp.rod(0.017, (-0.16, 0.0, 0.0), (0.15, 0.0, 0.0))
    return g.fit(
        bar,
        start=(Q @ R0, Q @ t0),
        keep=(0.025, 0.25),
        palm=0.0025,
        name=name,
        relax=0.45,
    )


def _grip_toggle(rig, side, name):
    """Hand around a wooden pull toggle along X (radius 0.0145m) with vertical rope along +Y."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    R0, t0 = grasp.handle(g, tilt=0.0)
    # For right hand pulling downward from behind (-Z) facing +Z:
    # Thumb points inward (+X for R, -X for L), knuckles/fingers curl forward (+Z) and under/over bar.
    if side == "R":
        # +Y -> +X, +Z -> -Y (pulling down), +X -> -Z
        Q = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    else:
        # +Y -> -X, +Z -> -Y, +X -> +Z
        Q = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    bar = grasp.rod(0.0145, (-0.11, 0.0, 0.0), (0.11, 0.0, 0.0))
    return g.fit(
        bar,
        start=(Q @ R0, Q @ t0),
        keep=(0.025, 0.25),
        palm=0.0025,
        name=name,
        relax=0.45,
    )


def _grip_logtop(rig, side, name):
    """Hand grasping the upper barrel/rim of a 15.2cm diameter firewood round (y in [-0.174, 0.174]).
    Palm sits near the upper rim (+Y end), thumb across top edge, fingers spread down the side."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    r, h = 0.076, 0.174
    log_shape = grasp.oval(r, r, -h, h)
    # Place palm center over top-side edge of the log, fingers reaching across +Z/-X side
    c = (g.pad[0] * 0.4 + (g.pad[1] + g.pad[2]) * 0.3) * g.S
    # Hand approaches from above (+Y) and slightly back/left (+X, -Z) for left hand
    R0, t0 = grasp.guess(
        g,
        c,
        g.palm,
        along=(-0.35 * e, -0.55, 0.75),
        over=(-0.25 * e, -0.82, -0.50),
        onto=(0.01 * e, h + 0.015, 0.0),
    )
    at = dict(
        thumb=(0.035 * e, h - 0.012, -0.065),
        index=(0.048 * e, h - 0.045, 0.058),
        middle=(0.005 * e, h - 0.055, 0.075),
        ring=(-0.038 * e, h - 0.050, 0.064),
        pinky=(-0.064 * e, h - 0.040, 0.040),
    )
    return g.fit(
        log_shape,
        touch=("thumb", "index", "middle", "ring", "pinky"),
        at=at,
        near=0.012,
        start=(R0, t0),
        like="wide",
        keep=(0.06, 0.55),
        palm=0.006,
        facing=0.5,
        spread=1.8,
        name=name,
        relax=0.35,
    )


def _grip_linen(rig, side, name):
    """Hand pressing/bunching wet linen on a washing stone (origin near cloth center).
    Left hand on +X side (~+0.095), right hand on -X side (~-0.095), palms down into cloth."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    # Approximate bunched linen mound on stone
    cloth_shape = grasp.box((0.17, 0.045, 0.16), (0.0, 0.025, 0.02), r=0.035)
    c = (g.pad[1] + g.pad[2]) * 0.5 * g.S
    R0, t0 = grasp.guess(
        g,
        c,
        g.palm,
        along=(-0.22 * e, -0.25, 0.94),
        over=(-0.12 * e, -0.96, -0.24),
        onto=(0.088 * e, 0.055, 0.02),
    )
    at = dict(
        thumb=(0.052 * e, 0.052, -0.025),
        index=(0.075 * e, 0.050, 0.065),
        middle=(0.098 * e, 0.048, 0.068),
        ring=(0.118 * e, 0.044, 0.055),
        pinky=(0.135 * e, 0.038, 0.035),
    )
    return g.fit(
        cloth_shape,
        touch=("thumb", "index", "middle", "ring", "pinky"),
        at=at,
        near=0.012,
        start=(R0, t0),
        like="wide",
        keep=(0.06, 0.55),
        palm=0.005,
        facing=0.4,
        spread=1.4,
        name=name,
        relax=0.4,
    )


def _grip_logtop2(rig, side, name):
    """Hand firmly grasping the upper side/rim of a 15.2cm firewood round (y in [-0.174, 0.174]).
    Palm hugs the upper outer rim, thumb hooks over the top edge, fingers curl down the curved side."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    r, h = 0.076, 0.174
    log_shape = grasp.oval(r, r, -h, h)
    c = (g.pad[0] * 0.35 + (g.pad[1] + g.pad[2]) * 0.325) * g.S
    R0, t0 = grasp.guess(
        g,
        c,
        g.palm,
        along=(-0.55 * e, -0.78, 0.28),
        over=(-0.78 * e, -0.58, -0.22),
        onto=(0.068 * e, h - 0.025, 0.0),
    )
    at = dict(
        thumb=(0.020 * e, h + 0.002, -0.048),
        index=(0.045 * e, h - 0.065, 0.062),
        middle=(0.070 * e, h - 0.075, 0.032),
        ring=(0.075 * e, h - 0.072, -0.008),
        pinky=(0.064 * e, h - 0.062, -0.042),
    )
    return g.fit(
        log_shape,
        touch=("thumb", "index", "middle", "ring", "pinky"),
        at=at,
        near=0.010,
        start=(R0, t0),
        like=([(26, 36, 22), (28, 38, 24), (28, 38, 24), (26, 36, 22)], (22, -26, 8, 16, 12, 0.6)),
        keep=(0.05, 0.45),
        palm=0.004,
        facing=0.55,
        spread=1.5,
        name=name,
        relax=0.45,
    )


def _grip_logtop3(rig, side, name):
    """A thin log (10 cm through) taken from above, as the man in the film does it: the hand arches over its sawn end, four fingers reach well down the far side, the
    thumb down the near one, and they pinch it between them."""
    g = grasp.Grasp(rig, side)
    e = 1 if side == "L" else -1
    r, h = 0.048, 0.155
    on = lambda deg, y: (r * np.sin(np.radians(deg)) * e, h - y, r * np.cos(np.radians(deg)))
    c = (np.asarray(g.J[7]) * 0.60 + np.asarray(g.J[4] + g.J[13]) * 0.10) * g.S
    R0, t0 = grasp.guess(g, c + np.asarray(g.palm) * 0.024, g.palm, along=(0.0, -0.34, 0.94), over=(0.0, -0.94, -0.34), onto=(0.0, h + 0.002, 0.004))
    return g.fit(
        grasp.oval(r, r, -h, h),
        touch=("thumb", "index", "middle", "ring", "pinky"),
        at=dict(thumb=on(-118, 0.052), index=on(-34, 0.058), middle=on(-4, 0.066), ring=on(26, 0.062), pinky=on(56, 0.050)),
        near=0.009, start=(R0, t0), like=([(62, 50, 28), (64, 54, 30), (64, 52, 30), (62, 48, 28)], (30, -34, 22, 26, 18, 0.6)), keep=(0.04, 0.40), palm=0.014, facing=0.5, spread=1.3, name=name, relax=0.35,
    )


grips.MORE["crankx1"] = _grip_crankx
def _grip_logside(rig, side, name):
    """The same log held round its side, near the upper end: palm against the bark, four fingers round the far side, the thumb against them."""
    g = grasp.Grasp(rig, side); r, e = .048, 1 if side == "L" else -1; R, t = grasp.handle(g); t = np.asarray(t, float) * np.array([1, 0, 1]); t = t / np.linalg.norm(t) * (np.linalg.norm(t) + .030) + np.array([0, float(np.asarray(grasp.handle(g)[1])[1]), 0])
    return g.fit(grasp.oval(r, r, -.30, .30), touch=("thumb", "index", "middle", "ring", "pinky"), near=.006, start=(R, t), like=([(34, 40, 24), (36, 42, 26), (38, 42, 26), (40, 40, 24)], (18, -30, 14, 18, 12, .5)), keep=(.04, .45), palm=.002, facing=.6, name=name, relax=.35)
grips.MORE["logtop3"] = _grip_logtop3
grips.MORE["logside"] = _grip_logside
grips.MORE["toggle1"] = _grip_toggle
grips.MORE["logtop1"] = _grip_logtop
grips.MORE["logtop2"] = _grip_logtop2
grips.MORE["linen1"] = _grip_linen


# ---- 2. woman@sweep (5.14 s, 6 strokes) ---------------------------------------------------

def sweep(rig, job):
    """Sweeping with a besom: 4 unhurried strokes in 5.14s (~47/min), nearly upright back (12-18 deg),
    upper hand at 1.06-1.15 m in front of breastbone, lower hand 0.38 m down at ~0.78 m,
    broom 25-33 deg from upright, 60 cm drag on the ground with 6 cm lift on return."""
    S, fps, T = rig.scale, 60, 308
    t = np.arange(T)
    # Upright standing base (low stoop) so geometry starts at ~15 deg forward lean instead of folded over
    L, hip = base(rig, "14_16", 1.8, T / fps, fps, spine=0.30, turn=0.0, tilt=0.40, cut=2.0)
    L = set_arm(rig, L, "L", 16, 26, 72, 22)
    L = set_arm(rig, L, "R", 18, 28, 56, 18)
    L = breathe(L, fps, 2, 0.7)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.5, 1.0, 4.8, broom=4.0, head=2.0, neck=2.0)

    # 4 strokes in 5.14 s (~47 strokes/min); drags right (-X) to left (+X) along ground, lifts 6 cm on return
    n_strokes = 4
    phi = 2.0 * np.pi * n_strokes * t / T
    amp = 1.0 + 0.07 * np.sin(2.0 * np.pi * t / T + 0.5)
    # Smooth, unhurried sweeping stroke with slightly firmer drag (-1 -> +1) and relaxed lifted return
    s_raw = -np.cos(phi) + 0.14 * np.sin(2.0 * phi)
    s_norm = s_raw / np.abs(s_raw).max()
    ret = np.clip(-np.sin(phi), 0.0, 1.0)
    lift_h = 0.062 * (ret ** 1.3)
    drag_w = np.clip(np.sin(phi) + 0.12, 0.0, 1.0)

    # Broom head sweeps ~64 cm in front of toes (z ~ 0.76..0.82) and slightly to the right/center
    tip_x = -0.04 + 0.32 * amp * s_norm
    tip_z = 0.80 - 0.05 * (s_norm ** 2) + 0.025 * np.sin(phi)
    tip_y = 0.005 + lift_h
    tip_p = np.stack([tip_x, tip_y, tip_z], 1)

    # Exact broomstick geometry for upright sweeping:
    # Lower hand R at y_lo = -0.22 (0.88 m above tip -> world y ~ 0.78 m)
    # Upper hand L at y_hi = +0.16 (0.38 m above R, 1.26 m above tip -> world y ~ 1.08..1.14 m in front of breastbone)
    y_lo, y_hi = -0.22, 0.16
    L_hi = y_hi - (-1.10)  # 1.26 m rigid length from twig tip to upper hand
    top_x = 0.12 + 0.095 * amp * s_norm
    top_z = 0.28 + 0.025 * s_norm
    horiz2 = (top_x - tip_x) ** 2 + (top_z - tip_z) ** 2
    top_y = tip_y + np.sqrt(np.maximum(L_hi ** 2 - horiz2, 0.40))
    top_p = np.stack([top_x, top_y, top_z], 1)

    vec = top_p - tip_p
    y_ax = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    R0 = np.stack([frame(y_ax[k], (0.0, 0.0, 1.0)) for k in range(T)])
    t0 = tip_p + 1.10 * y_ax

    p.free("broom", R0, t0 / S, loose=(0.14, 0.045), calm=1.0)

    gL = grips.get(rig, "broom_L")
    gR = grips.get(rig, "broom_R")
    p.grip("broom", "L", gL.R, gL.t / S + [0.0, y_hi / S, 0.0], firm=(0.002, 0.035), roll=True)
    p.grip("broom", "R", gR.R, gR.t / S + [0.0, y_lo / S, 0.0], firm=(0.002, 0.035), roll=True)
    p.load("handR", gR.tool()[1], 0.9)
    p.load("handL", gL.tool()[1], 0.4)

    # Keep broomstick gently oriented (no pointless spinning in hands)
    p.add(1 / 0.25 ** 2, lambda s: s.odir("broom", (0, 0, 1))[:, 0])

    # Twig tip brushes within 1 cm on drag, lifts 4-8 cm on return, never sinks below ground
    tip_local = J([0.0, -1.10 / S, 0.0])
    p.add(1 / 0.004 ** 2, lambda s: s.obj("broom", tip_local)[:, 1] - J(tip_y / S), drag_w)
    p.add(1 / 0.012 ** 2, lambda s: s.obj("broom", tip_local)[:, 1] - J(tip_y / S), 1.0 - drag_w)
    p.add(1 / 0.022 ** 2, lambda s: s.obj("broom", tip_local)[:, jnp.array([0, 2])] - J(tip_p[:, [0, 2]] / S))
    p.add(1 / 0.004 ** 2, lambda s: jnp.minimum(s.obj("broom", tip_local)[:, 1] - 0.002 / S, 0.0))

    # Guide upper hand along exact rigid-length arc in front of breastbone
    p.add(1 / 0.05 ** 2, lambda s: s.obj("broom", J([0.0, y_hi / S, 0.0])) - J(top_p / S))
    # Elbows stay comfortably low below shoulders
    p.add(1 / 0.05 ** 2, lambda s: hinge(s.P[:, IX["foreL"], 1], s.P[:, IX["armL"], 1] - 0.16 / S))
    p.add(1 / 0.05 ** 2, lambda s: hinge(s.P[:, IX["foreR"], 1], s.P[:, IX["armR"], 1] - 0.16 / S))

    # Upright working posture: straight back tilted 14 to 17 deg forward from hips, turning with the stroke
    lean_deg = 14.5 + 2.5 * drag_w
    p.add(1 / 0.045 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))
    p.add(1 / 0.06 ** 2, lambda s: s.dir("spine", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg * 0.85))))
    p.add(1 / 0.055 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0] - J(np.sin(np.radians(2.5 * s_norm))))
    yaw_deg = 2.0 + 13.0 * amp * s_norm
    p.add(1 / 0.065 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(yaw_deg))))

    # Weight shift foot-to-foot with soft knees (natural upright hip height)
    hip_x = 0.055 * amp * s_norm
    hip_y = rig.J[0, 1] - 0.015 / S - 0.008 / S * drag_w
    p.add(1 / 0.015 ** 2, lambda s: s.P[:, 0, 0] - J(hip_x / S))
    p.add(1 / 0.012 ** 2, lambda s: s.P[:, 0, 1] - J(hip_y))

    stance = dict(L=(0.155 / S, 0.075 / S, 16.0), R=(-0.155 / S, -0.050 / S, -20.0))
    area = plant(p, L, hip, stance)
    gaze(p, lambda s: s.obj("broom", tip_local), 15)
    wrist(p, 42)
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), 0.025)
    p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL", "thighR"], 36, 0.018), grasp.rod(0.016, (0, -0.55, 0), (0, 0.58, 0)), "broom")
    p.clear(skinpts(rig, ["head", "neck", "chest2"], 30, 0.090), grasp.rod(0.022, (0, -0.10, 0), (0, 0.60, 0)), "broom")

    p.follow(arm=0.06, fore=0.04, hand=0.03, clav=0.35, head=0.35, neck=0.35, spine=0.30, chest=0.30, chest2=0.30, hips=0.40, thigh=0.45, shin=0.45, foot=0.5)
    p.build(support=area)
    L, hip = p.solve(2400, 0.02, say=True)

    blend_fingers(L, [gL], np.ones((T, 1)))
    blend_fingers(L, [gR], np.ones((T, 1)))

    Rb, tb = thing(p, "broom")
    tip_w = (tb + np.einsum("tab,b->ta", Rb, np.array([0.0, -1.10 / S, 0.0]))) * S
    R_w, P_w = rig.fk(L, hip)
    ch_up = R_w[:, IX["chest2"], :, 1]
    lean_meas = np.degrees(np.arcsin(np.clip(ch_up[:, 2], -1, 1)))
    hL_y = P_w[:, IX["handL"], 1] * S
    hR_y = P_w[:, IX["handR"], 1] * S
    hdist = np.linalg.norm((P_w[:, IX["handL"]] - P_w[:, IX["handR"]]) * S, axis=1)
    print(f"   sweep tip Y drag: {tip_w[drag_w > 0.5, 1].min()*1000:.1f}..{tip_w[drag_w > 0.5, 1].max()*1000:.1f} mm, lift max: {tip_w[:, 1].max()*1000:.1f} mm, swath X: {tip_w[:, 0].min():.2f}..{tip_w[:, 0].max():.2f} m, lean: {lean_meas.min():.1f}..{lean_meas.max():.1f} deg, hL_y: {hL_y.min():.2f}..{hL_y.max():.2f} m, hR_y: {hR_y.min():.2f}..{hR_y.max():.2f} m, apart: {hdist.mean():.2f}m")
    file(rig, job, L, hip, fps, dict(propA=(Rb, tb)))


# ---- 1. carter@chop (9.0 s, firewood splitting) -------------------------------------------

def chop(rig, job):
    """Splitting firewood: left hand takes a round from the pile while right holds the axe low
    at the right side (clear of the block), stands it on the block, steps hands onto the axe,
    full swing over the right shoulder (upper hand slides up for the lift and down during the
    0.45s downswing), splits the log onto the block (held 2 frames + brief bite before freeing),
    frees the axe, breathes, and returns to the pile."""
    S, fps, T = rig.scale, 60, 540
    t = np.arange(T)
    sec = t / fps

    L, hip = base(rig, "dream:chop_0", 0.3, T / fps, fps, spine=0.75, turn=0.0, tilt=0.75, cut=2.4, speed=0.78)
    L = set_arm(rig, L, "L", 18, 22, 55, 15)
    L = set_arm(rig, L, "R", 18, 8, 36, 12)
    L = breathe(L, fps, 2, 1.2)
    # Extra visible breath during the 7.05..7.85s recovery pause
    breath_w = np.exp(-((sec - 7.38) / 0.24) ** 2)
    bend(L, "chest2", (1, 0, 0), -2.2 * breath_w)
    bend(L, "clavL", (0, 0, 1), 1.8 * breath_w)
    bend(L, "clavR", (0, 0, 1), -1.8 * breath_w)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    # Slow pace on trunk & legs so only arms, hands and props are quick
    p.pace(1.6, 1.2, 6.8, axe=7.5, log=5.0, head=2.2, neck=2.2)

    # Key frame indices (fps=60, T=540 = 9.0s)
    f_pick = 66     # 1.10s: left hand grabs log on pile
    f_set = 165     # 2.75s: log stands upright on chopping block
    f_top = 342     # 5.70s: axe at full overhead peak behind right shoulder
    f_hit = 369     # 6.15s: impact blow (0.45s downswing), held at 369 & 370

    # ---- Log (propB) path in metres ----
    pile_pos = np.array([0.76, 0.494, 0.30])
    block_pos = np.array([0.00, 0.674, 0.80])
    log_keys = [
        (0.00, pile_pos, (0, 0, 0)),
        (1.00, pile_pos, (0, 0, 0)),
        (1.16, pile_pos + [0.0, 0.05, 0.0], (0, 0, 4)),
        (1.65, np.array([0.46, 0.78, 0.48]), (4, -10, 8)),
        (2.20, np.array([0.14, 0.82, 0.72]), (2, -5, 3)),
        (2.68, block_pos, (0, 0, 0)),
        (2.95, block_pos, (0, 0, 0)),
        (6.15, block_pos, (0, 0, 0)),
        (7.70, block_pos, (0, 0, 0)),
        (8.40, pile_pos, (0, 0, 0)),
    ]
    P_log0, R_log0 = path(T, log_keys, fps)
    P_log0[:62] = pile_pos
    R_log0[:62] = np.eye(3)
    P_log0[162:385] = block_pos
    R_log0[162:385] = np.eye(3)
    p.free("log", R_log0, P_log0 / S, loose=(0.12, 0.03), calm=1.5)

    on_pile = soften(np.where((t < 64) | (t > 490), 1.0, 0.0), 0.03)
    on_block = soften(np.where((t >= 162) & (t <= 385), 1.0, 0.0), 0.03)
    p.add(1 / 0.003 ** 2, lambda s: s.obj("log", (0, 0, 0)) - J(pile_pos / S), on_pile)
    p.add(1 / 0.03 ** 2, lambda s: s.odir("log", (0, 1, 0)) - J([0, 1, 0]), on_pile)
    p.add(1 / 0.003 ** 2, lambda s: s.obj("log", (0, 0, 0)) - J(block_pos / S), on_block)
    p.add(1 / 0.03 ** 2, lambda s: s.odir("log", (0, 1, 0)) - J([0, 1, 0]), on_block)

    # ---- Axe (propA) reference path in metres ----
    def axe_R(y_dir, z_dir):
        return frame(y_dir, z_dir)

    # Low right-side carry: hangs cleanly outside right thigh/leg (-X), clear of boot, block, and log!
    R_carry = axe_R((-0.26, -0.93, 0.25), (0.06, 0.24, 0.97))
    p_carry = np.array([-0.32, 0.95, -0.04])
    R_carry_pile = axe_R((-0.34, -0.92, 0.20), (0.04, 0.20, 0.98))
    p_carry_pile = np.array([-0.24, 0.90, -0.04])
    # Stepping hands onto axe in front of waist/hips (well back from log at z=0.80!)
    R_ready = axe_R((-0.44, 0.68, 0.58), (0.14, -0.58, 0.80))
    p_ready = np.array([0.12, 0.86, 0.14])
    # Wide wind-up sweep over right side (-X)
    R_sweepR = axe_R((-0.78, 0.58, 0.22), (0.20, -0.18, 0.96))
    p_sweepR = np.array([-0.16, 1.12, 0.14])
    # Rising high past right shoulder (arms extending up!)
    R_riseR = axe_R((-0.36, 0.90, -0.24), (0.12, 0.26, 0.96))
    p_riseR = np.array([-0.16, 1.58, 0.08])
    # FULL ATHLETIC OVERHEAD PEAK: hands high above head, axe cocked back cleanly!
    R_top = axe_R((-0.08, 0.66, -0.75), (0.03, 0.75, 0.66))
    p_top = np.array([-0.05, 1.80, 0.02])
    # Fast mid-downswing whipping continuously over top (no pause before impact!)
    R_mid = axe_R((-0.02, 0.74, 0.67), (0.0, -0.67, 0.74))
    p_mid = np.array([0.00, 1.38, 0.24])
    # Impact blow: blade edge (0, 0.69, 0.105) bites solidly ONTO the block at (0.0, 0.508, 0.80)!
    R_hit = axe_R((0.0, -0.22, 0.975), (0.0, -0.975, -0.22))
    p_hit = np.array([0.00, 0.762, 0.150])
    # Rock/pry axe slightly upward to free blade from block
    R_pry = axe_R((0.0, -0.06, 0.998), (0.0, -0.998, -0.06))
    p_pry = np.array([-0.02, 0.78, 0.14])
    # Free axe lifted clear above block before lowering to right side
    R_free = axe_R((-0.26, 0.24, 0.93), (0.06, -0.93, 0.24))
    p_free = np.array([-0.06, 0.88, 0.16])
    # Relaxed breathe stance with axe hanging safely low outside right leg
    R_rest = axe_R((-0.28, -0.92, 0.28), (0.06, 0.28, 0.96))
    p_rest = np.array([-0.32, 0.95, -0.02])

    axe_kf = [
        (0.00, p_carry_pile, R_carry_pile),
        (1.10, p_carry_pile + [0.04, -0.06, 0.04], R_carry_pile),
        (1.90, p_carry + [0.02, 0.0, 0.02], R_carry),
        (2.80, p_carry + [0.02, -0.03, 0.04], R_carry),
        (3.45, np.array([-0.14, 0.84, 0.08]), axe_R((-0.62, 0.22, 0.75), (0.12, -0.74, 0.66))),
        (3.90, p_ready, R_ready),
        (4.55, p_sweepR, R_sweepR),
        (5.15, p_riseR, R_riseR),
        (5.70, p_top, R_top),
        (5.94, p_mid, R_mid),
        (6.15, p_hit, R_hit),
        (6.17, p_hit, R_hit),
        (6.38, p_hit + [0.0, 0.008, -0.004], R_hit),
        (6.62, p_pry, R_pry),
        (6.95, p_free, R_free),
        (7.55, p_rest, R_rest),
        (8.35, p_carry_pile, R_carry_pile),
    ]
    axe_t = np.array([k[0] for k in axe_kf])
    axe_P = np.array([k[1] for k in axe_kf])
    from scipy.interpolate import PchipInterpolator
    D = T / fps
    t3 = np.r_[axe_t - D, axe_t, axe_t + D]
    P3 = np.concatenate([axe_P] * 3)
    q_kf = np.array([Rr.from_matrix(k[2]).as_quat() for k in axe_kf])
    for i in range(1, len(q_kf)):
        if q_kf[i] @ q_kf[i - 1] < 0:
            q_kf[i] = -q_kf[i]
    q0_sign = 1.0 if (q_kf[0] @ q_kf[-1]) >= 0 else -1.0
    q3 = np.concatenate([q_kf * q0_sign, q_kf, q_kf * q0_sign])
    for i in range(1, len(q3)):
        if q3[i] @ q3[i - 1] < 0:
            q3[i] = -q3[i]
    P_axe0 = PchipInterpolator(t3, P3, axis=0)(sec)
    Q_axe0 = PchipInterpolator(t3, q3, axis=0)(sec)
    Q_axe0 /= np.linalg.norm(Q_axe0, axis=1, keepdims=True)
    R_axe0 = Rr.from_quat(Q_axe0).as_matrix()

    p.free("axe", R_axe0, P_axe0 / S, loose=(0.28, 0.08), calm=0.8)

    # ---- Grips & Sliding Upper Hand ----
    gAxeL = grips.get(rig, "axe_L")
    gAxeR = grips.get(rig, "axe_R")
    gLogL = grips.get(rig, "logtop2_L")

    # Lower hand L fixed near origin (y_L = 0.02m);
    # Upper hand R holds balance point (0.34m) during carry, slides up to 0.36m for lift,
    # slides smoothly DOWN to 0.18m during the 0.45s downswing (0.34m apart at top -> 0.16m at end!),
    # then slides back up to 0.34m as he frees and lowers the axe!
    y_L = 0.02
    y_R = 0.34 + 0.03 * ease(sec, 4.4, 5.5) - 0.19 * ease(sec, 5.72, 6.13) + 0.16 * ease(sec, 6.75, 7.45)
    t_axeR = np.tile(gAxeR.t / S, (T, 1))
    t_axeR[:, 1] += y_R / S
    p.grip("axe", "R", gAxeR.R, t_axeR, firm=(0.0025, 0.04), roll=True)
    p.load("handR", gAxeR.tool()[1], 1.6)

    # Left hand switches cleanly: log (1.00..2.78s) -> axe butt (3.65..6.85s) -> free
    w_log_grip = np.clip(ease(sec, 0.94, 1.10) * (1.0 - ease(sec, 2.72, 2.92)), 0.0, 1.0)
    w_axeL = np.clip(ease(sec, 3.60, 3.92) * (1.0 - ease(sec, 6.75, 7.08)), 0.0, 1.0)
    p.grip("log", "L", gLogL.R, gLogL.t / S, when=w_log_grip, firm=(0.003, 0.055))
    p.grip("axe", "L", gAxeL.R, gAxeL.t / S + [0.0, y_L / S, 0.0], when=w_axeL, firm=(0.0025, 0.04), roll=True)
    p.load("handL", gAxeL.tool()[1], 0.5)

    # ---- Axe key constraints ----
    edge_local = J([0.0, 0.69 / S, 0.105 / S])
    head_local = J([0.0, 0.69 / S, 0.0])

    # Mid-lift over right shoulder (frame 309 = 5.15s) keeps arc wide outside right shoulder
    w_rise = pulse(T, [309], wide=3)
    p.add((T / 7.0) / 0.06 ** 2, lambda s: s.obj("axe", head_local) - J([-0.42 / S, 2.20 / S, -0.06 / S]), w_rise)

    # Full athletic overhead peak high above/behind head (frame 342 = 5.70s)
    w_top = pulse(T, [f_top], wide=3)
    p.add((T / 7.0) / 0.045 ** 2, lambda s: s.obj("axe", head_local) - J([-0.11 / S, 2.24 / S, -0.46 / S]), w_top)

    # Single-frame guide through top of log right before blow (3 frames = 50ms before impact -> zero hesitation!)
    w_pass = pulse(T, [f_hit - 3], wide=0)
    p.add(T / 0.035 ** 2, lambda s: s.obj("axe", edge_local) - J([0.0, 0.85 / S, 0.80 / S]), w_pass)

    # Impact blow HELD FOR TWO FRAMES (f_hit=369 and f_hit+1=370) right ON the block (y=0.508)!
    w_hit = pulse(T, [f_hit, f_hit + 1], wide=0)
    k_hit = T / 2.0
    p.add(k_hit / 0.004 ** 2, lambda s: s.obj("axe", edge_local) - J([0.0, 0.508 / S, 0.80 / S]), w_hit)
    p.add(k_hit / 0.08 ** 2, lambda s: s.odir("axe", (0, 0, 1)) - J([0.0, -0.975, -0.22]), w_hit)
    p.add(k_hit / 0.10 ** 2, lambda s: s.odir("axe", (0, 1, 0))[:, 0], w_hit)
    # Crisp downward velocity right into frame 369 (~9.5 m/s)
    w_hit0 = pulse(T, [f_hit], wide=0)
    p.add(T / 1.2 ** 2, lambda s: (lambda x: (x - jnp.roll(x, 1, 0))[:, 1] * fps + 9.5 / S)(s.obj("axe", edge_local)), w_hit0)
    # Keep blade embedded/resting on the block for a brief heavy beat (6.18..6.42s) before freeing it!
    w_bite = soften(np.where((t >= f_hit + 2) & (t <= f_hit + 15), 1.0, 0.0), 0.02)
    p.add(1 / 0.012 ** 2, lambda s: s.obj("axe", edge_local) - J([0.0, 0.512 / S, 0.80 / S]), w_bite)
    p.hit(f_hit)
    p.hit(f_hit + 1)

    # Keep blade vertical during the downswing and follow-through (5.60..6.75s)
    w_down = ease(sec, 5.55, 5.75) * (1.0 - ease(sec, 6.65, 6.95))
    p.add(1 / 0.12 ** 2, lambda s: s.odir("axe", (1, 0, 0))[:, 1], w_down)
    # Never let axe edge dip below chopping block top surface
    p.add(1 / 0.005 ** 2, lambda s: jnp.minimum(s.obj("axe", edge_local)[:, 1] - 0.502 / S, 0.0) * (jnp.abs(s.obj("axe", edge_local)[:, 2] - 0.80 / S) < 0.34 / S))

    # Keep axe hanging cleanly at right side (clear of block & log) when not chopping
    w_carry = np.clip(1.0 - ease(sec, 3.15, 3.75) + ease(sec, 7.15, 7.75), 0.0, 1.0)
    p.add(1 / 0.055 ** 2, lambda s: s.obj("axe", (0, 0, 0)) - J(P_axe0 / S), w_carry)
    p.add(1 / 0.12 ** 2, lambda s: s.odir("axe", (0, 1, 0)) - J(R_axe0[:, :, 1]), w_carry)

    # ---- Stance, Footwork & Body Mechanics ----
    r_foot = (-0.17 / S, -0.14 / S, -22.0)
    plant(p, L, hip, dict(R=r_foot), sides="R", weight=1 / 0.005 ** 2)

    step_chop = ease(sec, 1.55, 2.20) * (1.0 - ease(sec, 7.85, 8.50))
    step_lift = (
        np.exp(-((sec - 1.88) / 0.16) ** 2)
        + np.exp(-((sec - 8.18) / 0.16) ** 2)
    )
    lx = (0.34 * (1.0 - step_chop) + 0.17 * step_chop) / S
    lz = (0.16 * (1.0 - step_chop) + 0.04 * step_chop) / S
    la = np.radians(36.0 * (1.0 - step_chop) + 18.0 * step_chop)
    ly_step = 0.065 * step_lift / S
    w_lplant = np.clip(1.0 - 1.2 * step_lift, 0.0, 1.0)
    for nm, off in (("footL", (0, -0.079, -0.05)), ("toeL", (0, -0.016, 0.03))):
        i = IX[nm]
        q = rig.J[i] + off - rig.J[IX["footL"]] * [1, 0, 1]
        sx = lx + q[0] * np.cos(la) + q[2] * np.sin(la)
        sz = lz - q[0] * np.sin(la) + q[2] * np.cos(la)
        sy = ly_step
        spot = np.stack([sx, sy, sz], 1)
        p.add(1 / 0.006 ** 2, lambda s, nm_=nm, off_=off, sp_=J(spot): s.at(nm_, off_) - sp_, w_lplant)
        p.add(1 / 0.020 ** 2, lambda s, nm_=nm, off_=off, sp_=J(spot): s.at(nm_, off_) - sp_, 1.0 - w_lplant)

    for nm in ("footL", "toeL"):      # the whole sole, not only heel and toe: the foot does not roll onto its edge while she or he bends for the log
        p.add(1 / 0.04 ** 2, lambda s, nm_=nm: s.dir(nm_, (1.0, 0, 0))[:, 1], w_lplant)

    pick_w = np.exp(-((sec - 1.05) / 0.45) ** 2)
    set_w = np.exp(-((sec - 2.75) / 0.45) ** 2)
    top_w = np.exp(-((sec - 5.65) / 0.48) ** 2)
    hit_w = np.exp(-((sec - 6.20) / 0.28) ** 2)

    hx = (0.14 * (1.0 - step_chop) + 0.08 * pick_w - 0.03 * top_w) / S
    hz = (0.04 * (1.0 - step_chop) + 0.14 * set_w - 0.10 * step_chop - 0.06 * top_w + 0.04 * hit_w) / S
    hy = rig.J[0, 1] - (0.14 * pick_w + 0.06 * set_w + 0.09 * hit_w + 0.02 * step_chop) / S + 0.028 * top_w / S
    p.add(1 / 0.032 ** 2, lambda s: s.P[:, 0, 0] - J(hx))
    p.add(1 / 0.032 ** 2, lambda s: s.P[:, 0, 2] - J(hz))
    p.add(1 / 0.024 ** 2, lambda s: s.P[:, 0, 1] - J(hy))

    # Trunk coils right (-22 deg) as axe sweeps over right shoulder, then drives squarely forward into blow
    coil_r = np.exp(-((sec - 5.15) / 0.50) ** 2)
    yaw_deg = 42.0 * (1.0 - step_chop) + 12.0 * pick_w - 22.0 * coil_r - 8.0 * top_w
    lean_deg = 9.0 + 25.0 * pick_w + 20.0 * set_w - 14.0 * top_w + 21.0 * hit_w
    p.add(1 / 0.09 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(yaw_deg))))
    p.add(1 / 0.085 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))
    p.add(1 / 0.10 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0])

    gaze_pile = np.clip(1.0 - ease(sec, 1.4, 2.0) + ease(sec, 7.6, 8.3), 0.0, 1.0)[:, None]
    gaze_pt = gaze_pile * (pile_pos / S) + (1.0 - gaze_pile) * (np.array([0.0, 0.80, 0.80]) / S)
    gaze(p, lambda s: J(gaze_pt), 16)

    # Clearances: legs clear of block & pile, head/face clear of axe!
    block_moved = grasp.moved(grasp.oval(0.315, 0.315, 0.0, 0.505), t=(0.0, 0.0, 0.80))
    pile_shape = grasp.box((0.23, 0.165, 0.185), (0.85, 0.16, 0.30))
    p.clear(skinpts(rig, ["thighL", "thighR", "shinL", "shinR"], 28, 0.015), block_moved, None)
    p.clear(skinpts(rig, ["thighL", "shinL", "footL"], 24, 0.015), pile_shape, None)
    p.clear(skinpts(rig, ["head", "neck"], 26, 0.055), grasp.rod(0.025, (0, -0.05, 0), (0, 0.78, 0)), "axe")
    p.clear(skinpts(rig, ["thighR", "shinR", "footR"], 24, 0.025), grasp.rod(0.045, (0, 0.45, 0.03), (0, 0.76, 0.03)), "axe")
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), 0.025)
    wrist(p, 46)

    lo_x = np.minimum(-0.17 / S, lx) - 0.09
    hi_x = np.maximum(-0.17 / S, lx) + 0.09
    lo_z = np.minimum(-0.14 / S, lz) - 0.14
    hi_z = np.maximum(-0.14 / S, lz) + 0.14
    lo_sup = J(np.stack([lo_x, lo_z], 1))
    hi_sup = J(np.stack([hi_x, hi_z], 1))

    p.follow(arm=0.05, fore=0.04, hand=0.03, clav=0.35, head=0.35, neck=0.35, spine=0.25, chest=0.25, chest2=0.25, hips=0.25, thigh=0.30, shin=0.30, foot=0.4)
    p.build(support=lambda s: (lo_sup, hi_sup, 0.04))
    L, hip = p.solve(2600, 0.02, say=True)

    # ---- Finger poses ----
    slide_w = np.clip(np.exp(-((sec - 5.92) / 0.15) ** 2) + np.exp(-((sec - 7.10) / 0.25) ** 2), 0.0, 0.7)
    blend_fingers(L, [gAxeR, loosen(rig, gAxeR, -7, -10)], np.stack([1.0 - slide_w, slide_w], 1))

    openL = loosen(rig, gAxeL, -22, -28, thumb=-14)
    wL_log = ease(sec, 0.92, 1.10) * (1.0 - ease(sec, 2.72, 2.92))
    wL_axe = ease(sec, 3.65, 3.92) * (1.0 - ease(sec, 6.75, 7.05))
    wL_open = np.clip(1.0 - wL_log - wL_axe, 0.0, 1.0)
    wL_sum = wL_log + wL_axe + wL_open + 1e-9
    blend_fingers(L, [gLogL, gAxeL, openL], np.stack([wL_log, wL_axe, wL_open], 1) / wL_sum[:, None])

    # ---- Final prop poses: sink propB out of sight into block at f_hit, reset to pile at 7.8s ----
    Ra, ta = thing(p, "axe")
    Rl, tl = thing(p, "log")
    tl_m = tl * S
    sink = ease(t, f_hit, f_hit + 5)
    for f in range(f_hit, 470):
        tl_m[f] = block_pos - np.array([0.0, 0.46 * sink[f], 0.0])
        Rl[f] = np.eye(3)
    for f in list(range(0, 62)) + list(range(470, T)):
        tl_m[f] = pile_pos
        Rl[f] = np.eye(3)

    edge_w = (ta + np.einsum("tab,b->ta", Ra, np.array([0.0, 0.69 / S, 0.105 / S]))) * S
    head_w = (ta + np.einsum("tab,b->ta", Ra, np.array([0.0, 0.69 / S, 0.0]))) * S
    v_hit = -(edge_w[f_hit, 1] - edge_w[f_hit - 1, 1]) * fps
    print(f"   chop peak head={head_w[f_top].round(2).tolist()}, hit edge={edge_w[f_hit].round(3).tolist()} (f+1={edge_w[f_hit+1].round(3).tolist()}) at {v_hit:.1f} m/s")
    file(rig, job, L, hip, fps, dict(propA=(Ra, ta), propB=(Rl, tl_m / S)), dict(hits=[f_hit / fps]))


# ---- 3. farmer2@scythe (5.6 s, 2 mowing strokes) ------------------------------------------

def scythe(rig, job):
    """Mowing with a scythe: 2 strokes in 5.6s, trunk nearly upright (5-12 deg), knees bent,
    feet 46 cm apart with right foot slightly ahead. Snath leans ~30 deg back and outside the
    LEFT shoulder (never in front of face); whole upper body turns ~45 deg each way from the hips
    with arms quiet relative to chest. Blade hugs ground (0-2 cm) on the 40% cut across ~1.7 m
    and returns 4-5 cm above ground."""
    S, fps, T = rig.scale, 60, 336
    t = np.arange(T)

    # Upright standing base so back stays straight (5-12 deg) and head stays clear
    L, hip = base(rig, "18_08", 3.2, T / fps, fps, spine=0.40, turn=0.0, tilt=0.45, cut=2.0)
    L = set_arm(rig, L, "L", 16, 26, 62, 18)
    L = set_arm(rig, L, "R", 16, 30, 28, 12)
    L = breathe(L, fps, 2, 0.8)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    # Slow pace on trunk & legs so the hip-driven rotation feels heavy and steady
    p.pace(1.5, 1.0, 4.4, scythe=3.6, head=1.8, neck=1.8)

    # 2 strokes over 5.6s: brisk ~40% cutting sweep right (-X) -> left (+X), relaxed ~60% return
    n_strokes = 2
    phi = 2.0 * np.pi * n_strokes * t / T
    # Asymmetric waveform: -1 (coiled right) -> +1 (finished left) in ~40% of cycle, relaxed return in ~60%
    s_raw = -np.cos(phi) + 0.24 * np.sin(2.0 * phi)
    s_norm = s_raw / np.abs(s_raw).max()
    cut_vel = np.gradient(s_norm)
    cut_w = np.clip(cut_vel / (np.abs(cut_vel).max() + 1e-9) * 1.5 + 0.12, 0.0, 1.0)
    ret_w = np.clip(-cut_vel / (np.abs(cut_vel).max() + 1e-9), 0.0, 1.0)

    # Body yaw driven from the hips: ~46 deg to each side!
    # The arms & scythe ride quietly with the turning chest — that turning IS the stroke.
    body_yaw_deg = 46.0 * s_norm
    body_yaw = np.radians(body_yaw_deg)

    # Local mid-stroke scythe geometry in the mower's body frame (facing +Z):
    # Snath leans 30 deg from upright, tilted back (-Z) AND left (+X, az=+34 deg) so its upper end
    # passes BESIDE AND OUTSIDE THE LEFT SHOULDER (x ~ +0.20, y ~ 1.25), never in front of face!
    # Horizontal blade (+X of prop) = cross(u, up) stays 100% FLAT & LEVEL on the ground!
    tilt_deg, az_deg = 30.0, 34.0
    tl, az = np.radians(tilt_deg), np.radians(az_deg)
    u_loc = np.array([np.sin(tl) * np.sin(az), np.cos(tl), -np.sin(tl) * np.cos(az)])
    xb_loc = np.array([np.cos(az), 0.0, np.sin(az)])   # horizontal blade axis pointing forward-left!
    zb_loc = np.cross(xb_loc, u_loc)
    zb_loc /= np.linalg.norm(zb_loc)
    R_loc = np.stack([xb_loc, u_loc, zb_loc], 1)       # det = +1, +X horizontal, +Y along snath

    # Place L hand at (+0.18, y_L, +0.22) in body frame -> top of snath at (+0.21, 1.24, +0.18) outside left shoulder!
    # R hand (0.46m down snath) sits at (+0.04, 0.77, +0.41), blade heel (0.865m below R) at (-0.21, y_blade, +0.77).
    # Note: slight extra wrist/arm lead (+6 deg on scythe vs chest) widens blade tip arc to ~1.75 m while keeping arms quiet!
    scythe_yaw_deg = body_yaw_deg + 7.0 * s_norm
    blade_y = 0.012 + 0.036 * (ret_w ** 1.35)  # 1.2 cm hugging ground on cut, ~4.8 cm on return
    y_L_loc = blade_y + 1.325 * u_loc[1]

    R0 = np.stack([_ry_mat(scythe_yaw_deg[k]) @ R_loc for k in range(T)])
    # Rotate body-frame L_pos into world by scythe_yaw (plus slight hip shift) so arms stay quiet relative to chest!
    hip_x_m = 0.085 * s_norm
    L_loc = np.stack([np.full(T, 0.18), y_L_loc, np.full(T, 0.24)], 1)
    L_world = np.einsum("tab,tb->ta", np.stack([_ry_mat(scythe_yaw_deg[k]) for k in range(T)]), L_loc)
    L_world[:, 0] += hip_x_m * 0.65
    # Scythe origin (right hand grip at y_prop = 0.0): L_world - 0.46 * u_world
    t0 = L_world - 0.46 * R0[:, :, 1]

    p.free("scythe", R0, t0 / S, loose=(0.14, 0.05), calm=1.2)

    gR = grips.get(rig, "scythe_R")
    gL = grips.get(rig, "scythe_L")
    p.grip("scythe", "R", gR.R, gR.t / S, firm=(0.002, 0.035), roll=True)
    p.grip("scythe", "L", gL.R, gL.t / S + [0.0, 0.46 / S, 0.0], firm=(0.002, 0.035), roll=True)
    p.load("handR", gR.tool()[1], 1.2)
    p.load("handL", gL.tool()[1], 0.9)

    # Blade hugs the ground (0 to 2 cm, target 1.2 cm) on the cut, 2 to 6 cm on return — FLAT & LEVEL!
    heel_loc = J([0.0, -0.865 / S, 0.0])
    tip_loc = J([0.78 / S, -0.875 / S, 0.05 / S])
    p.add(1 / 0.004 ** 2, lambda s: s.obj("scythe", heel_loc)[:, 1] - J(blade_y / S), cut_w)
    p.add(1 / 0.004 ** 2, lambda s: s.obj("scythe", tip_loc)[:, 1] - J(blade_y / S), cut_w)
    p.add(1 / 0.012 ** 2, lambda s: s.obj("scythe", heel_loc)[:, 1] - J(blade_y / S), 1.0 - cut_w)
    p.add(1 / 0.012 ** 2, lambda s: s.obj("scythe", tip_loc)[:, 1] - J(blade_y / S), 1.0 - cut_w)
    # Never dig underground
    p.add(1 / 0.003 ** 2, lambda s: jnp.minimum(s.obj("scythe", heel_loc)[:, 1] - 0.004 / S, 0.0))
    p.add(1 / 0.003 ** 2, lambda s: jnp.minimum(s.obj("scythe", tip_loc)[:, 1] - 0.004 / S, 0.0))

    # Guide scythe along the smooth body-rotated arc and hold the 30 deg snath lean outside left shoulder!
    heel_target = L_world - 1.325 * R0[:, :, 1]
    p.add(1 / 0.045 ** 2, lambda s: s.obj("scythe", heel_loc)[:, jnp.array([0, 2])] - J(heel_target[:, [0, 2]] / S))
    p.add(1 / 0.075 ** 2, lambda s: s.odir("scythe", (0, 1, 0)) - J(R0[:, :, 1]))
    p.add(1 / 0.085 ** 2, lambda s: s.odir("scythe", (1, 0, 0)) - J(R0[:, :, 0]))

    # Nearly upright straight back (5 to 12 deg forward lean), bent knees, whole upper body turning from hips!
    lean_deg = 8.0 + 3.0 * cut_w
    p.add(1 / 0.045 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))
    p.add(1 / 0.055 ** 2, lambda s: s.dir("spine", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg * 0.85))))
    p.add(1 / 0.06 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0] - J(np.sin(np.radians(3.0 * s_norm))))
    # Hips rotate ~26 deg, chest rotates ~46 deg to each side!
    p.add(1 / 0.065 ** 2, lambda s: s.dir("hips", (0, 0, 1))[:, 0] - J(np.sin(np.radians(26.0 * s_norm))))
    p.add(1 / 0.055 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(body_yaw_deg))))

    # Knees bent (hips down ~9.5 cm), weight shifts right (-X) to left (+X)
    hip_z_m = 0.02 + 0.015 * (1.0 - s_norm ** 2)
    hip_y = rig.J[0, 1] - 0.095 / S - 0.010 / S * (1.0 - s_norm ** 2)
    p.add(1 / 0.018 ** 2, lambda s: s.P[:, 0, 0] - J(hip_x_m / S))
    p.add(1 / 0.022 ** 2, lambda s: s.P[:, 0, 2] - J(hip_z_m / S))
    p.add(1 / 0.014 ** 2, lambda s: s.P[:, 0, 1] - J(hip_y))

    # Feet 46 cm apart, RIGHT foot slightly ahead!
    stance = dict(L=(0.23 / S, -0.04 / S, 18.0), R=(-0.23 / S, 0.06 / S, -18.0))
    area = plant(p, L, hip, stance)

    # Gaze follows the blade cutting edge across the grass ahead, keeping chin down (highest=5)
    mid_blade = J([0.38 / S, -0.87 / S, 0.0])
    gaze(p, lambda s: s.obj("scythe", mid_blade), 18, highest=5)
    wrist(p, 44)
    # Keep elbows low and relaxed
    p.add(1 / 0.05 ** 2, lambda s: hinge(s.P[:, IX["foreL"], 1], s.P[:, IX["armL"], 1] - 0.14 / S))
    p.add(1 / 0.05 ** 2, lambda s: hinge(s.P[:, IX["foreR"], 1], s.P[:, IX["armR"], 1] - 0.14 / S))
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), 0.025)
    p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL", "thighR", "shinL", "shinR"], 40, 0.018), grasp.rod(0.018, (0, -0.86, -0.10), (0, 0.56, -0.10)), "scythe")
    p.clear(skinpts(rig, ["head", "neck", "chest2"], 26, 0.085), grasp.rod(0.024, (0, 0.05, -0.10), (0, 0.58, -0.10)), "scythe")

    p.follow(arm=0.05, fore=0.04, hand=0.03, clav=0.30, head=0.35, neck=0.35, spine=0.25, chest=0.25, chest2=0.25, hips=0.25, thigh=0.30, shin=0.30, foot=0.5)
    p.build(support=area)
    L, hip = p.solve(2400, 0.02, say=True)

    blend_fingers(L, [gL], np.ones((T, 1)))
    blend_fingers(L, [gR], np.ones((T, 1)))

    Rs, ts = thing(p, "scythe")
    heel_w = (ts + np.einsum("tab,b->ta", Rs, np.array([0.0, -0.865 / S, 0.0]))) * S
    tip_w = (ts + np.einsum("tab,b->ta", Rs, np.array([0.78 / S, -0.875 / S, 0.05 / S]))) * S
    R_w, P_w = rig.fk(L, hip)
    lean_meas = np.degrees(np.arcsin(np.clip(R_w[:, IX["chest2"], 2, 1], -1, 1)))
    snath_tilt = np.degrees(np.arccos(np.clip(Rs[:, 1, 1], -1, 1)))
    hL_y = P_w[:, IX["handL"], 1] * S
    hR_y = P_w[:, IX["handR"], 1] * S
    tip_arc = np.linalg.norm(tip_w[cut_w > 0.5, :3][None] - tip_w[cut_w > 0.5, :3][:, None], axis=-1).max()
    print(f"   scythe cut heelY={heel_w[cut_w>0.5,1].min()*1000:.1f}..{heel_w[cut_w>0.5,1].max()*1000:.1f}mm tipY={tip_w[cut_w>0.5,1].min()*1000:.1f}..{tip_w[cut_w>0.5,1].max()*1000:.1f}mm, snathTilt={snath_tilt.min():.0f}..{snath_tilt.max():.0f}deg, tipArc={tip_arc:.2f}m, lean={lean_meas.min():.1f}..{lean_meas.max():.1f}deg, hL_y={hL_y.min():.2f}..{hL_y.max():.2f}m, hR_y={hR_y.min():.2f}..{hR_y.max():.2f}m")
    file(rig, job, L, hip, fps, dict(propA=(Rs, ts)))


# ---- 4. goodwife@hoe (6.0 s, 4 strokes + brief glance) ------------------------------------

def hoe(rig, job):
    """Draw-hoeing the garden: 4 strokes in 6.0s (~40/min) with a brief pause to look ahead
    after the fourth pull. Straight back 22-27 deg from the hips, both hands thumbs-up 40 cm
    apart on the handle, blade drops from knee height (~0.40 m), bites the earth ahead, pulls
    ~28 cm toward the feet, lifts and reaches out again."""
    S, fps, T = rig.scale, 60, 360
    t = np.arange(T)
    sec = t / fps

    # Calm upright base scaled to ~24 deg straight forward lean (scales cleanly to goodwife & woman3)
    L, hip = base(rig, "18_08", 3.2, T / fps, fps, spine=0.55, turn=0.0, tilt=0.60, cut=2.0)
    L = set_arm(rig, L, "L", 16, 30, 62, 18)
    L = set_arm(rig, L, "R", 16, 40, 42, 14)
    L = breathe(L, fps, 2, 0.8)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    # Slow pace on trunk & legs so only arms, hands and hoe move crisply without wrist snap
    p.pace(1.5, 1.0, 4.8, hoe=4.8, head=2.0, neck=2.0)

    # 4 strokes across 0.0..5.36s (~1.34s each) + 0.64s brief pause/look ahead after stroke 4!
    starts = [0.00, 1.34, 2.68, 4.02]
    x_var = [-0.13, -0.06, -0.11, -0.05]
    keys = []
    bite_frames = []
    drag_mask = np.zeros(T)

    for idx, t0_s in enumerate(starts):
        xv = x_var[idx]
        t_peak = t0_s + 0.28
        t_bite = t0_s + 0.56
        t_pull = t0_s + 1.04
        fb = int(round(t_bite * fps)) % T
        bite_frames.append(fb)
        # Blade lifts to knee height (0.37 m), drops by gravity to bite at z=0.82, pulls 26 cm to z=0.56!
        keys.append((t_peak, np.array([xv, 0.37, 0.84]), 0.0))
        keys.append((t_bite, np.array([xv, 0.005, 0.82]), 1.0))
        keys.append((t_bite + 0.03, np.array([xv, 0.005, 0.82]), 1.0))
        keys.append((t_pull, np.array([xv * 0.75, 0.008, 0.56]), 1.0))
        f0 = int(round(t_bite * fps))
        f1 = int(round(t_pull * fps))
        drag_mask[f0:f1 + 1] = 1.0
    keys.append((5.58, np.array([-0.07, 0.008, 0.57]), 1.0))
    keys.append((5.85, np.array([-0.10, 0.20, 0.72]), 0.0))

    from scipy.interpolate import PchipInterpolator
    D = T / fps
    kt = np.array([k[0] for k in keys])
    kP = np.array([k[1] for k in keys])
    t3 = np.r_[kt - D, kt, kt + D]
    P3 = np.concatenate([kP] * 3)
    edge_p = PchipInterpolator(t3, P3, axis=0)(sec)
    edge_p[:, 1] = np.maximum(edge_p[:, 1], 0.004)
    drag_w = soften(drag_mask, 0.025)
    pause_w = soften(np.where((sec > 5.05) & (sec < 5.75), 1.0, 0.0), 0.10)

    # Hands 0.40 m apart, thumbs up (+Y along handle)
    y_lo, y_hi = -0.16, 0.24
    L_edge_hi = np.hypot(y_hi - (-1.05), 0.185)  # 1.303 m
    alpha_edge = np.arctan2(0.185, y_hi - (-1.05))  # ~8.2 deg

    # Lever action: rear hand L pivots gently back/outside left hip so handle butt stays well below & clear of veil!
    pull_phase = np.clip((0.82 - edge_p[:, 2]) / 0.26, 0.0, 1.0)
    lift_norm = np.clip(edge_p[:, 1] / 0.37, 0.0, 1.0)
    hi_x = 0.19 + 0.03 * lift_norm + 0.02 * pull_phase
    hi_z = 0.10 - 0.14 * pull_phase - 0.13 * lift_norm
    horiz2 = (hi_x - edge_p[:, 0]) ** 2 + (hi_z - edge_p[:, 2]) ** 2
    hi_y = edge_p[:, 1] + np.sqrt(np.maximum(L_edge_hi ** 2 - horiz2, 0.30))
    hi_p = np.stack([hi_x, hi_y, hi_z], 1)

    R0 = np.zeros((T, 3, 3))
    t0 = np.zeros((T, 3))
    for k in range(T):
        d = hi_p[k] - edge_p[k]
        d_u = d / np.linalg.norm(d)
        x_ax = np.cross(d_u, np.array([0.0, -1.0, 0.0]))
        if np.linalg.norm(x_ax) < 1e-6:
            x_ax = np.array([-1.0, 0.0, 0.0])
        else:
            x_ax /= np.linalg.norm(x_ax)
        if x_ax[0] > 0:
            x_ax = -x_ax
        perp = np.cross(x_ax, d_u)
        y_ax = np.cos(alpha_edge) * d_u + np.sin(alpha_edge) * perp
        y_ax /= np.linalg.norm(y_ax)
        z_ax = np.cross(x_ax, y_ax)
        z_ax /= np.linalg.norm(z_ax)
        R0[k] = np.stack([x_ax, y_ax, z_ax], 1)
        t0[k] = edge_p[k] - R0[k] @ np.array([0.0, -1.05, 0.185])

    p.free("hoe", R0, t0 / S, loose=(0.16, 0.05), calm=1.0)

    gL = grips.get(rig, "hoe_L")
    gR = grips.get(rig, "hoe_R")
    p.grip("hoe", "L", gL.R, gL.t / S + [0.0, y_hi / S, 0.0], firm=(0.002, 0.035), roll=True)
    p.grip("hoe", "R", gR.R, gR.t / S + [0.0, y_lo / S, 0.0], firm=(0.002, 0.035), roll=True)
    p.load("handR", gR.tool()[1], 1.1)
    p.load("handL", gL.tool()[1], 0.5)

    edge_loc = J([0.0, -1.05 / S, 0.185 / S])
    p.add(1 / 0.005 ** 2, lambda s: s.obj("hoe", edge_loc)[:, 1] - J(edge_p[:, 1] / S), drag_w)
    p.add(1 / 0.016 ** 2, lambda s: s.obj("hoe", edge_loc)[:, 1] - J(edge_p[:, 1] / S), 1.0 - drag_w)
    p.add(1 / 0.024 ** 2, lambda s: s.obj("hoe", edge_loc)[:, jnp.array([0, 2])] - J(edge_p[:, [0, 2]] / S))
    p.add(1 / 0.004 ** 2, lambda s: jnp.minimum(s.obj("hoe", edge_loc)[:, 1] - 0.002 / S, 0.0))

    bite_all = []
    for fb in bite_frames:
        bite_all += [fb, (fb + 1) % T]
        p.hit(fb, bones=("clavL", "armL", "foreL", "handL", "clavR", "armR", "foreR", "handR"))
        p.hit((fb + 1) % T, bones=("clavL", "armL", "foreL", "handL", "clavR", "armR", "foreR", "handR"))
    w_bites = pulse(T, bite_all, wide=0)
    k_b = T / len(bite_all)
    p.add(k_b / 0.005 ** 2, lambda s: s.obj("hoe", edge_loc) - J(edge_p / S), w_bites)
    w_bite0 = pulse(T, bite_frames, wide=0)
    p.add((T / len(bite_frames)) / 0.9 ** 2, lambda s: (lambda x: (x - jnp.roll(x, 1, 0))[:, 1] * fps + 2.6 / S)(s.obj("hoe", edge_loc)), w_bite0)

    p.add(1 / 0.14 ** 2, lambda s: s.odir("hoe", (1, 0, 0))[:, 1])
    p.add(1 / 0.14 ** 2, lambda s: s.odir("hoe", (0, 0, 1)) - J(R0[:, :, 2]))
    p.add(1 / 0.055 ** 2, lambda s: s.obj("hoe", J([0.0, y_hi / S, 0.0])) - J(hi_p / S))

    # Straight back 22 to 27 deg forward from hips (easing gently to ~17 deg on brief look pause)
    lean_deg = 25.5 - 2.5 * pull_phase - 8.0 * pause_w
    p.add(1 / 0.038 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))
    p.add(1 / 0.045 ** 2, lambda s: s.dir("spine", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg * 0.92))))
    p.add(1 / 0.055 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0])
    yaw_deg = 4.0 - 10.0 * pull_phase
    p.add(1 / 0.075 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(yaw_deg))))

    # Weight shifts gently forward on bite, back onto rear foot on pull; soft knees
    hip_z = (0.04 - 0.055 * pull_phase - 0.02 * pause_w) / S
    hip_y = rig.J[0, 1] - (0.028 + 0.012 * drag_w - 0.014 * pause_w) / S
    p.add(1 / 0.018 ** 2, lambda s: s.P[:, 0, 2] - J(hip_z))
    p.add(1 / 0.015 ** 2, lambda s: s.P[:, 0, 1] - J(hip_y))

    stance = dict(L=(0.14 / S, 0.11 / S, 14.0), R=(-0.15 / S, -0.10 / S, -22.0))
    area = plant(p, L, hip, stance)

    look_far = J([0.12 / S, 1.25 / S, 3.2 / S])
    gaze(p, lambda s: s.obj("hoe", edge_loc) * (1.0 - J(pause_w)[:, None]) + look_far * J(pause_w)[:, None], 16, highest=8)
    wrist(p, 44)
    p.add(1 / 0.05 ** 2, lambda s: hinge(s.P[:, IX["foreL"], 1], s.P[:, IX["armL"], 1] - 0.12 / S))
    p.add(1 / 0.05 ** 2, lambda s: hinge(s.P[:, IX["foreR"], 1], s.P[:, IX["armR"], 1] - 0.12 / S))
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR"], 22), 0.025)
    p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL", "thighR"], 36, 0.020), grasp.rod(0.018, (0, -0.82, 0), (0, 0.44, 0)), "hoe")
    # Generous clearance around head, veil/wimple, and left shoulder so handle butt NEVER clips cloth!
    p.clear(skinpts(rig, ["head", "neck", "chest2", "armL"], 30, 0.095), grasp.rod(0.024, (0, 0.0, 0), (0, 0.46, 0)), "hoe")

    p.follow(arm=0.05, fore=0.04, hand=0.03, clav=0.35, head=0.35, neck=0.35, spine=0.25, chest=0.25, chest2=0.25, hips=0.30, thigh=0.35, shin=0.35, foot=0.5)
    p.build(support=area)
    L, hip = p.solve(2400, 0.02, say=True)

    blend_fingers(L, [gL], np.ones((T, 1)))
    blend_fingers(L, [gR], np.ones((T, 1)))

    Rh, th = thing(p, "hoe")
    edge_w = (th + np.einsum("tab,b->ta", Rh, np.array([0.0, -1.05 / S, 0.185 / S]))) * S
    R_w, P_w = rig.fk(L, hip)
    lean_meas = np.degrees(np.arcsin(np.clip(R_w[:, IX["chest2"], 2, 1], -1, 1)))
    hdist = np.linalg.norm((P_w[:, IX["handL"]] - P_w[:, IX["handR"]]) * S, axis=1)
    print(f"   hoe edge Y peak={edge_w[:,1].max():.2f}m, biteY={[round(float(edge_w[fb,1]*1000),1) for fb in bite_frames]}mm, pull Z={edge_w[:,2].min():.2f}..{edge_w[:,2].max():.2f}m, lean={lean_meas.min():.1f}..{lean_meas.max():.1f}deg, hands apart={hdist.mean():.2f}m")
    file(rig, job, L, hip, fps, dict(propA=(Rh, th)), dict(hits=[fb / fps for fb in bite_frames]))





"""Nine everyday village movements: sell, call, drink, tell, talk, gossip, listen, idle, lean.

Every job scales from the figure's own measures (rig.scale, rig.J) so it works across villagers.
"""
from jobs import *
from scipy.spatial.transform import Rotation as Rr

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _hand_frame(rig, side):
    """Returns (palm_center_rest, palm_normal, finger_fwd) in hand bone local rest units."""
    g = grasp.Grasp(rig, side)
    c = (g.J[4] + g.J[13]) / 2 * 0.72
    return c, g.palm, g.fwd

def _counter_clear(p, rig, pts, top=0.885, z0=0.19, z1=0.99):
    """Keeps skin points out of the market counter slab."""
    cz = 0.5 * (z0 + z1)
    hz = 0.5 * (z1 - z0)
    slab = grasp.box((1.22, 0.030, hz + 0.008), (0.0, top - 0.025, cz))
    p.clear(pts, slab, None, gap=0.004)

def _table_bench_clear(p, rig):
    """Clearances for seated tavern jobs: hands/arms above table, knees/thighs under table, torso behind table."""
    S = rig.scale
    arms = skinpts(rig, ["handL", "foreL", "handR", "foreR"], 34, 0.005)
    # Table top at y=0.77, thickness 0.06 (y in 0.71..0.77), z in 0.35..1.21
    table_slab = grasp.box((1.06, 0.032, 0.435), (0.0, 0.74, 0.78))
    p.clear(arms, table_slab, None, gap=0.003)
    # Keep knees/shins/thighs below the table underside (y <= 0.705) when z > 0.34
    legs = skinpts(rig, ["thighL", "thighR", "shinL", "shinR"], 36, 0.006)
    p.clear(legs, table_slab, None, gap=0.004)
    # Keep torso behind the near edge of the table (z < 0.34)
    torso = skinpts(rig, ["hips", "spine", "chest", "chest2"], 36, 0.012)
    p.clear(torso, table_slab, None, gap=0.008)

def _seat_feet(rig, x_l=0.135, z_l=0.25, a_l=10, x_r=-0.145, z_r=0.22, a_r=-12):
    """Comfortable seated foot stance scaled to rig."""
    S = rig.scale
    return dict(L=(x_l, z_l, a_l), R=(x_r, z_r, a_r))

def _stand_feet(rig, x_l=0.125, z_l=0.03, a_l=14, x_r=-0.130, z_r=-0.04, a_r=-16):
    """Comfortable standing stance in rest units (already scales cleanly with rig.scale)."""
    return dict(L=(x_l, z_l, a_l), R=(x_r, z_r, a_r))

def _blend_poses(rig, L, side, poses_and_weights):
    """Smoothly blends multiple named finger poses on `side` across frames.
    poses_and_weights: list of (pose_name_or_dict, weight_array_T) whose weights sum to ~1.
    """
    from fingers import local
    mats = [local(rig, side, p) if not isinstance(p, dict) else p for p, _ in poses_and_weights]
    W = np.stack([np.asarray(w, float) for _, w in poses_and_weights], 1)
    W = np.maximum(W, 0.0)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    for n in mats[0]:
        q = np.array([Rr.from_matrix(m[n]).as_quat() for m in mats])
        q *= np.sign(q @ q[0] + 1e-9)[:, None]
        Q = W @ q
        L[:, IX[n]] = Rr.from_quat(Q / np.linalg.norm(Q, axis=1, keepdims=True)).as_matrix()
    return L


# ===========================================================================
# 1. sell (10 s) — goodwife2@sell (also woman3, farmer3)
# ===========================================================================
def sell(rig, job):
    """Behind a market counter: picks an apple from the tub on the left, holds it up at chest/shoulder
    height out over the counter between the two tubs on a half-open hand, turns it once in the light
    while making eye contact with the customer and praising it, then lays it back among the apples."""
    S, fps, T = rig.scale, 60, 600
    t = np.arange(T)
    sec = t / fps
    Jm = rig.J * S
    chestY = float(Jm[IX["chest2"], 1])
    headY = float(Jm[IX["head"], 1])
    shY = float(Jm[IX["armR"], 1])

    L, hip = base(rig, "dream:p_sell_1", 0.25, T / fps, fps, spine=0.68, turn=0.0, tilt=0.68, cut=2.0, speed=0.80)
    L = breathe(L, fps, 3, 0.9)
    L = set_arm(rig, L, "R", 16, 26, 72, 14)
    L = set_arm(rig, L, "L", 22, 22, 68, 12)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.8, 1.2, 4.6, hand=6.0, handL=4.0, foreL=3.8, apple=4.6, head=2.4, neck=2.4)

    g = grips.get(rig, "apple_R")

    # Counter top y=0.885, z=0.19..0.99. tubPears at (-0.32, 0.56), tubApples at (0.35, 0.60), rims 1.125.
    # Apple starts nestled among the near-right apples in tubApples; held UP at shoulder/upper-chest height
    # and OUT over the counter between the two tubs so a customer across the counter (eyes ~1.55m, z~1.5m) clearly sees it!
    A = np.array([0.215, 1.162, 0.455])
    lift_a = np.array([0.19, 1.31, 0.45])
    show_y = float(np.clip(shY + 0.035, 1.32, 1.44))
    show = np.array([0.01, show_y, 0.57])
    show_turn1 = np.array([0.03, show_y + 0.035, 0.60])
    show_turn2 = np.array([-0.02, show_y + 0.010, 0.58])

    pick, drop = 82, 508  # 1.37s and 8.47s
    # Same spot & orientation at pick and drop -> zero seam jump, hidden among the other apples!
    # Roll ~138 deg supinates right hand palm-up/half-open; yaw sweeps +38 -> -24 -> +12 to turn the apple once in the light!
    keys = [
        (0.00, A + [0.00, 0.070, -0.05], (0, 20, 0)),
        (1.15, A, (0, 22, 0)),
        (1.45, A, (0, 22, 0)),
        (2.15, lift_a, (-14, 16, 35)),
        (3.05, show, (-16, 8, 136)),
        (4.10, show_turn1, (-22, 42, 152)),
        (5.25, show_turn2, (-14, -22, 124)),
        (6.30, show + [0.02, 0.015, 0.01], (-18, 14, 140)),
        (7.35, lift_a + [0.01, 0.00, 0.00], (-12, 18, 30)),
        (8.30, A, (0, 22, 0)),
        (8.60, A, (0, 22, 0)),
        (9.35, A + [-0.04, 0.085, -0.09], (0, 12, 0)),
    ]
    P0, R0 = path(T, keys, fps)
    p.free("apple", R0, P0 / S, loose=(0.24, 0.045), calm=1.2)
    at_tub = soften(np.where(((t >= pick - 8) & (t <= pick + 8)) | ((t >= drop - 8) & (t <= drop + 8)), 1.0, 0.0), 0.04, fps)
    p.add(1 / 0.004 ** 2, lambda s: s.obj("apple", (0, 0, 0)) - J(A / S), at_tub)
    p.grip("apple", "R", g.R, g.t / S, firm=(0.002, 0.05))

    # Left hand: rests comfortably clear of counter/tub while picking, then rises ABOVE the tubs to gesture warmly toward the apple!
    l_rest = np.array([0.14, max(0.98, chestY - 0.22), 0.22])
    l_hi = float(max(1.23, chestY + 0.02))
    l_gest1 = np.array([0.22, l_hi, 0.34])
    l_gest2 = np.array([0.17, l_hi + 0.05, 0.40])
    l_gest3 = np.array([0.25, l_hi - 0.02, 0.34])
    l_keys = [
        (0.00, l_rest, (0, 0, 0)),
        (2.35, l_rest, (0, 0, 0)),
        (3.35, l_gest1, (0, 0, 0)),
        (4.50, l_gest2, (0, 0, 0)),
        (5.65, l_gest3, (0, 0, 0)),
        (6.85, l_rest + [0.02, 0.04, 0.03], (0, 0, 0)),
        (8.20, l_rest, (0, 0, 0)),
    ]
    Lp, _ = path(T, l_keys, fps)
    p.add(1 / 0.040 ** 2, lambda s: s.at("handL") - J(Lp / S))
    _, palmL, _ = _hand_frame(rig, "L")
    praise = soften(np.where((sec > 2.9) & (sec < 6.6), 1.0, 0.0), 0.26, fps)
    p.add(1 / 0.34 ** 2, lambda s: s.dir("handL", palmL) - J(unit_([-0.38, 0.82, 0.42])), praise)

    # Clearances: hands/forearms clear of counter, tubPears, and tubApples rim
    arms_r = skinpts(rig, ["handR", "foreR"], 34, 0.005)
    arms_l = skinpts(rig, ["handL", "foreL"], 30, 0.005)
    _counter_clear(p, rig, arms_r)
    _counter_clear(p, rig, arms_l)
    tub_pears = grasp.moved(grasp.oval(0.255, 0.255, 0.885, 1.15), t=(-0.32, 0.0, 0.56))
    tub_apples_rim = grasp.moved(grasp.oval(0.255, 0.255, 0.885, 1.120), t=(0.35, 0.0, 0.60))
    p.clear(arms_r, tub_pears, None, gap=0.008)
    p.clear(arms_r, tub_apples_rim, None, gap=0.005)
    p.clear(arms_l, tub_pears, None, gap=0.008)
    p.clear(arms_l, tub_apples_rim, None, gap=0.010)
    torso = skinpts(rig, ["hips", "spine", "chest"], 32, 0.015)
    _counter_clear(p, rig, torso)
    p.add(1 / 0.006 ** 2, lambda s: jnp.maximum(s.P[:, 0, 2] - 0.06 / S, 0.0))

    # Posture: turn slightly toward apple tub when picking/laying back, lean slightly forward offering apple to customer
    reach_w = soften(np.where((sec < 2.2) | (sec > 7.4), 1.0, 0.0), 0.26, fps)
    offer_w = soften(np.where((sec >= 2.8) & (sec <= 6.6), 1.0, 0.0), 0.26, fps)
    stance = dict(L=(0.14, 0.02, 16), R=(-0.11, -0.05, -12))
    area = plant(p, L, hip, stance)
    p.add(1 / 0.018 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J(np.stack([0.045 + 0.025 * reach_w - 0.025 * offer_w, -0.02 + 0.035 * reach_w + 0.025 * offer_w], 1) / S))
    p.add(1 / 0.12 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(24 * reach_w - 3 * offer_w))))
    p.add(1 / 0.12 ** 2, lambda s: s.dir("hips", (0, 0, 1))[:, 0] - J(np.sin(np.radians(10 * reach_w))))
    upright(p, 1 / 0.12 ** 2, lean=7.0)
    p.add(1 / 0.12 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0])
    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL"], 24), 0.022)
    wrist(p, 48)

    # Gaze: watch apple tub -> look customer right in the eye (level warm eye contact) -> glance proudly at the turning apple -> customer -> apple tub!
    cust = np.array([0.0, max(headY - 0.03, 1.46), 1.65])
    g_keys = [
        (0.00, A, (0, 0, 0)),
        (1.65, A, (0, 0, 0)),
        (2.65, cust, (0, 0, 0)),
        (3.55, cust, (0, 0, 0)),
        (4.30, show_turn1, (0, 0, 0)),
        (5.15, show_turn2, (0, 0, 0)),
        (5.90, cust, (0, 0, 0)),
        (6.75, cust, (0, 0, 0)),
        (7.65, A, (0, 0, 0)),
        (9.20, A, (0, 0, 0)),
    ]
    G, _ = path(T, g_keys, fps)
    gaze(p, lambda s: J(G / S), cone=8, weight=1 / 0.07 ** 2)

    p.follow(arm=0.07, fore=0.05, hand=0.05, clav=0.4, head=0.25, neck=0.35, thigh=0.6, shin=0.6)
    p.build(support=area)
    L, hip = p.solve(2400, 0.02, say=True)

    # Apple sits still in tub before pick and after drop (hidden among other apples, zero seam jump)
    Ra, ta = thing(p, "apple")
    Ra = Ra.copy(); ta = ta.copy()
    Ra[:pick] = Ra[pick]; ta[:pick] = ta[pick]
    Ra[drop:] = Ra[pick]; ta[drop:] = ta[pick]

    # Finger poses: open reaching -> gripping apple -> half-open cradling palm when presenting -> gripping -> open leaving
    g_reach = loosen(rig, g, -18, -16, thumb=-10)
    g_show = loosen(rig, g, -11, -12, thumb=-6)
    hold_w = soften(np.where((t >= pick - 8) & (t <= drop + 4), 1.0, 0.0), 0.06, fps)
    show_w = soften(np.where((sec >= 2.8) & (sec <= 6.7), 1.0, 0.0), 0.14, fps) * hold_w
    grip_w = np.clip(hold_w - show_w, 0.0, 1.0)
    open_w = np.clip(1.0 - hold_w, 0.0, 1.0)
    blend_fingers(L, [g_reach, g, g_show], np.stack([open_w, grip_w, show_w], 1))
    _blend_poses(rig, L, "L", [("soft", 1.0 - praise), ("open", praise)])

    file(rig, job, L, hip, fps, dict(propA=(Ra, ta)), dict(pick=pick / fps, drop=drop / fps))


# ===========================================================================
# 2. call (8 s) — miller@call
# ===========================================================================
def call(rig, job):
    """Behind the market counter: leans on it with left hand, cups right hand beside mouth to call out,
    looks round for customers at eye level, waves someone nearer with an inviting inward beckon."""
    S, fps, T = rig.scale, 60, 480
    t = np.arange(T)
    sec = t / fps
    Jm = rig.J * S
    chestY = float(Jm[IX["chest2"], 1])
    headY = float(Jm[IX["head"], 1])

    L, hip = base(rig, "dream:p_call_1", 0.20, T / fps, fps, spine=0.62, turn=0.0, tilt=0.68, cut=2.0, speed=0.90)
    L = breathe(L, fps, 2, 1.0)
    L = set_arm(rig, L, "L", 16, 26, 48, 8)
    L = set_arm(rig, L, "R", 18, 26, 86, 14)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.8, 1.2, 4.6, hand=5.5, armL=2.5, foreL=2.5, handL=2.5, head=2.6, neck=2.6)

    cL, palmL, fwdL = _hand_frame(rig, "L")
    cR, palmR, fwdR = _hand_frame(rig, "R")

    # Left hand leans naturally on the counter top (y=0.885 -> palm center ~0.918 clears solver slab cleanly for both thick and thin arms!)
    lean_spot = np.array([0.21, 0.918, 0.30])
    p.add(1 / 0.014 ** 2, lambda s: s.at("handL", cL) - J(lean_spot / S))
    p.add(1 / 0.20 ** 2, lambda s: s.dir("handL", palmL) - J([0.0, -1.0, 0.0]))
    p.add(1 / 0.30 ** 2, lambda s: s.dir("handL", fwdL) - J(unit_([-0.15, 0.0, 0.98])))

    # Strictly non-overlapping windows with generous free travel gaps so head & counter targets NEVER fight!
    rest_w = soften(np.where((sec <= 0.80) | (sec >= 7.20), 1.0, 0.0), 0.08, fps)
    cup_w = soften(np.where((sec >= 1.65) & (sec <= 3.70), 1.0, 0.0), 0.09, fps)
    wave_w = soften(np.where((sec >= 4.55) & (sec <= 6.35), 1.0, 0.0), 0.09, fps)

    # Calling out: right hand cupped gently beside right side of mouth (never touching/pulling head!)
    p.add(1 / 0.015 ** 2, lambda s: s.at("handR", cR) - s.at("head", (-0.105, 0.005, 0.145)), cup_w)
    p.add(1 / 0.24 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([0.82, 0.05, 0.56])), cup_w)
    p.add(1 / 0.30 ** 2, lambda s: s.dir("handR", fwdR) - J(unit_([0.22, 0.35, 0.91])), cup_w)

    # Beckoning wave: two warm, readable inward-scooping waves ("come on over!")
    ph = (sec - 4.55) * 2.0 * np.pi / 0.92
    wave_y = float(np.clip(chestY + 0.05, 1.24, 1.44)) + 0.055 * np.sin(ph)
    wave_x = -0.22 + 0.06 * np.cos(ph)
    wave_z = 0.44 - 0.11 * np.cos(ph)  # reaches forward-out then scoops warmly back toward chest!
    wave_pos = np.stack([wave_x, wave_y, wave_z], 1)
    p.add(1 / 0.022 ** 2, lambda s: s.at("handR", cR) - J(wave_pos / S), wave_w)
    # Palm faces back/downward toward self while beckoning (not a stiff stop sign!)
    p.add(1 / 0.28 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([0.35, -0.45, -0.82])), wave_w)
    p.add(1 / 0.32 ** 2, lambda s: s.dir("handR", fwdR) - J(unit_([0.10, 0.55, 0.82])), wave_w)

    # Resting right hand lightly on counter edge at start/end of loop
    rest_pos = np.array([-0.22, 0.915, 0.30])
    p.add(1 / 0.020 ** 2, lambda s: s.at("handR", cR) - J(rest_pos / S), rest_w)
    p.add(1 / 0.24 ** 2, lambda s: s.dir("handR", palmR) - J([0.0, -1.0, 0.0]), rest_w)

    # Clearances: arms/hands above counter, head clear of right hand, torso behind counter
    _counter_clear(p, rig, skinpts(rig, ["handL", "foreL", "handR", "foreR"], 32, 0.004))
    _counter_clear(p, rig, skinpts(rig, ["hips", "spine", "chest"], 30, 0.014))
    p.add(1 / 0.008 ** 2, lambda s: jnp.maximum(s.P[:, 0, 2] - 0.05 / S, 0.0))
    p.add(1 / 0.006 ** 2, lambda s: jnp.maximum(0.115 - jnp.linalg.norm(s.at("handR", cR) - s.at("head", (0.0, 0.04, 0.02)), axis=-1), 0.0))

    # Grounded stance leaning slightly forward over the counter
    stance = dict(L=(0.15, 0.02, 12), R=(-0.15, -0.05, -16))
    area = plant(p, L, hip, stance)
    lean_fwd = 9.0 + 3.5 * cup_w - 1.5 * wave_w
    p.add(1 / 0.10 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_fwd))))
    p.add(1 / 0.018 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J(np.stack([0.025 * (1 - wave_w) - 0.015 * wave_w, -0.03 + 0.020 * cup_w], 1) / S))
    yaw_deg = 12.0 * soften(np.where((sec > 1.3) & (sec < 3.0), 1.0, 0.0), 0.25, fps) - 14.0 * soften(np.where((sec > 3.3) & (sec < 6.5), 1.0, 0.0), 0.25, fps)
    p.add(1 / 0.14 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(yaw_deg))))
    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL"], 24), 0.022)
    wrist(p, 48)

    # Gaze at real passerby eye level (NEVER up at the sky!): scans left -> right while calling, locks onto customer while waving!
    eye_y = headY - 0.06
    g_keys = [
        (0.00, np.array([0.3, eye_y, 2.6]), (0, 0, 0)),
        (1.65, np.array([1.7, eye_y, 2.4]), (0, 0, 0)),
        (2.80, np.array([1.1, eye_y, 2.6]), (0, 0, 0)),
        (3.85, np.array([-1.5, eye_y, 2.4]), (0, 0, 0)),
        (5.45, np.array([-1.0, eye_y - 0.04, 2.3]), (0, 0, 0)),
        (6.85, np.array([-0.2, eye_y, 2.6]), (0, 0, 0)),
    ]
    G, _ = path(T, g_keys, fps)
    gaze(p, lambda s: J(G / S), cone=10, weight=1 / 0.08 ** 2)
    # Keep head upright/level (prevents gazing up at the sky!)
    p.add(1 / 0.18 ** 2, lambda s: s.dir("head", (0, 0, 1))[:, 1])

    p.follow(arm=0.06, fore=0.04, hand=0.04, clav=0.35, head=0.25, neck=0.35, thigh=0.6, shin=0.6)
    p.build(support=area)
    L, hip = p.solve(2400, 0.02, say=True)

    # Finger poses: left hand flat/open on counter; right hand cupped at mouth -> warm open beckon -> soft on counter
    put(rig, L, "L", "open")
    r_soft = np.clip(1.0 - cup_w - wave_w, 0.0, 1.0)
    _blend_poses(rig, L, "R", [("cup", cup_w), ("open", wave_w), ("soft", r_soft)])

    file(rig, job, L, hip, fps)


# ===========================================================================
# 3. drink (10 s) — carter2@drink (also farmer3, carter)
# ===========================================================================
def drink(rig, job):
    """Seated on bench at tavern table: takes wooden mug, raises it, drinks with head tipped back a little,
    sets it down with a small knock (event 'set'), wipes mouth with back of hand, elbow on table."""
    S, fps, T = rig.scale, 60, 600
    t = np.arange(T)
    sec = t / fps
    Jm = rig.J * S

    L, hip = base(rig, "dream:p_drink_1", 0.25, T / fps, fps, spine=0.72, turn=0.0, tilt=0.70, cut=2.0, speed=0.80)
    L, hip = seat(rig, L, hip, 0.46, 0.0, -0.02)
    L = breathe(L, fps, 3, 0.9)
    L = set_arm(rig, L, "L", 22, 34, 86, 18)
    L = set_arm(rig, L, "R", 20, 32, 82, 16)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.6, 1.2, 4.6, hand=6.0, mug=4.6, head=2.4, neck=2.4)

    g = grips.get(rig, "mug_R")
    cR, palmR, fwdR = _hand_frame(rig, "R")
    cL, palmL, fwdL = _hand_frame(rig, "L")

    # Seated hips pinned to bench (top 0.46, z=-0.02)
    h_mean = hip[:, 1].mean()
    p.add(1 / 0.004 ** 2, lambda s: s.P[:, 0, 1] - h_mean)
    p.add(1 / 0.014 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J([0.0, -0.02 / S]))

    area = plant(p, L, hip, _seat_feet(rig))

    # Left elbow & forearm resting cleanly ON top of the tavern table (top=0.77 -> bone centers ~0.835 / 0.818 clear skin above 0.77!)
    elL_spot = np.array([0.24, 0.836, 0.43])
    haL_spot = np.array([0.11, 0.818, 0.60])
    p.add(1 / 0.020 ** 2, lambda s: s.at("foreL") - J(elL_spot / S))
    p.add(1 / 0.024 ** 2, lambda s: s.at("handL", cL) - J(haL_spot / S))
    p.add(1 / 0.25 ** 2, lambda s: s.dir("handL", palmL) - J(unit_([-0.35, -0.92, 0.15])))

    R_init, P_init = rig.fk(L[:1], hip[:1])
    head_y0 = float(P_init[0, IX["head"], 1] * S)
    head_z0 = float(P_init[0, IX["head"], 2] * S)
    M0 = np.array([-0.20, 0.832, 0.52])
    sip_pos = np.array([-0.03, head_y0 - 0.035, head_z0 + 0.175])
    lift_mid = np.array([-0.14, 0.96, 0.44])

    take_f = 78    # 1.30s: hand wraps tightly around mug while mug is still sitting on table!
    lift_f = 88    # 1.47s: mug begins lifting only after hand is fully closed!
    set_f = 390    # 6.50s: mug sets down with a crisp knock!
    m_keys = [
        (0.00, M0, (0, 0, 0)),
        (1.48, M0, (0, 0, 0)),
        (2.25, lift_mid, (-12, 8, -4)),
        (3.15, sip_pos, (-30, 10, -4)),
        (3.90, sip_pos + [0.0, 0.012, -0.010], (-42, 10, -4)),
        (4.70, sip_pos + [0.0, 0.010, -0.008], (-38, 10, -4)),
        (5.50, lift_mid + [-0.03, -0.02, 0.03], (-10, 6, -2)),
        (6.48, M0, (0, 0, 0)),
        (6.65, M0, (0, 0, 0)),
        (9.50, M0, (0, 0, 0)),
    ]
    Pm, Rm = path(T, m_keys, fps)
    p.free("mug", Rm, Pm / S, loose=(0.18, 0.04), calm=1.2)

    hold_w = soften(np.where((t >= take_f - 4) & (t <= set_f + 8), 1.0, 0.0), 0.03, fps)
    still_w = soften(np.where((t < lift_f - 2) | (t > set_f + 2), 1.0, 0.0), 0.03, fps)
    p.add(1 / 0.002 ** 2, lambda s: s.x["t_mug"], still_w)
    p.add(1 / 0.01 ** 2, lambda s: s.x["r_mug"], still_w)
    # Crisp knock on set_f (without full-body p.hit kink so neck/chest never twitch!)
    on_set = pulse(T, [set_f], wide=1)
    p.add((T / 3.0) / 0.0025 ** 2, lambda s: s.obj("mug", (0, 0, 0)) - J(M0 / S), on_set)
    p.add((T / 3.0) / 0.04 ** 2, lambda s: s.odir("mug", (0, 1, 0)) - J([0.0, 1.0, 0.0]), on_set)
    p.add((T / 1.0) / 0.25 ** 2, lambda s: ((s.obj("mug", (0, 0, 0)) - jnp.roll(s.obj("mug", (0, 0, 0)), 1, 0))[:, 1] * fps) + 0.30 / S, pulse(T, [set_f]))

    # Rim meets lips during sip regardless of character height
    sip_w = soften(np.where((sec >= 3.20) & (sec <= 4.75), 1.0, 0.0), 0.16, fps)
    rim_pt = np.array([0.0, 0.060, -0.036]) / S
    p.add(1 / 0.010 ** 2, lambda s: s.obj("mug", rim_pt) - s.at("head", (0.0, 0.010, 0.125)), sip_w)

    # Right hand grips mug tightly during take..set (locked on at every moving frame!)
    p.grip("mug", "R", g.R, g.t / S, when=hold_w, firm=(0.0015, 0.03))
    p.load("handR", g.tool()[1], 0.55)

    # Strictly non-overlapping windows for mouth wipe (7.15..8.10s) and table rest (0..0.75s, 8.95..10.0s)!
    # Zero overlap -> smooth free return, zero head dip, zero wrist snap!
    wipe_w = soften(np.where((sec >= 7.15) & (sec <= 8.05), 1.0, 0.0), 0.10, fps)
    pre_w = soften(np.where((sec <= 0.72) | (sec >= 8.95), 1.0, 0.0), 0.10, fps)
    sweep = np.clip((sec - 7.20) / 0.78, 0.0, 1.0)
    wipe_x = 0.040 - 0.100 * sweep
    wipe_off = np.stack([wipe_x, np.full(T, 0.008), np.full(T, 0.145)], 1)
    p.add(1 / 0.014 ** 2, lambda s: s.at("handR", cR) - s.at("head", J(wipe_off)), wipe_w)
    # Back of hand/forearm sweeps across mouth -> palm angled slightly out & down
    p.add(1 / 0.25 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([0.20, -0.35, 0.91])), wipe_w)

    # Resting right hand clearly to the RIGHT of the mug (never touching/clipping mug wall at x=-0.24!)
    r_rest = np.array([-0.36, 0.812, 0.44])
    p.add(1 / 0.022 ** 2, lambda s: s.at("handR", cR) - J(r_rest / S), pre_w)
    p.add(1 / 0.24 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([0.25, -0.95, 0.15])), pre_w)
    p.add(1 / 0.032 ** 2, lambda s: s.at("foreR") - J(np.array([-0.32, 0.825, 0.34]) / S), pre_w)

    # Head tips back naturally during sip
    tip_w = soften(np.where((sec >= 3.25) & (sec <= 4.75), 1.0, 0.0), 0.22, fps)
    p.add(1 / 0.08 ** 2, lambda s: s.dir("head", (0, 0, 1))[:, 1] - np.sin(np.radians(16.0)), tip_w)
    g_keys = [
        (0.0, M0 + [0.0, 0.06, 0.15], (0, 0, 0)),
        (1.4, M0, (0, 0, 0)),
        (2.6, np.array([0.0, head_y0 + 0.02, 2.0]), (0, 0, 0)),
        (4.2, np.array([0.0, head_y0 + 0.55, 2.0]), (0, 0, 0)),
        (6.2, M0, (0, 0, 0)),
        (7.7, np.array([0.1, head_y0 - 0.04, 2.0]), (0, 0, 0)),
        (9.3, np.array([0.0, head_y0 - 0.08, 1.8]), (0, 0, 0)),
    ]
    G, _ = path(T, g_keys, fps)
    gaze(p, lambda s: J(G / S), cone=16, when=1.0 - tip_w)

    # Clearances: table, bench, mug wall whenever not grasping/releasing
    _table_bench_clear(p, rig)
    mug_shape = grasp.moved(grasp.cup(0.046, 0.130), t=(M0[0], 0.77, M0[2]))
    clear_mug_w = soften(np.where((t < take_f - 10) | (t > set_f + 12), 1.0, 0.0), 0.04, fps)
    p.clear(skinpts(rig, ["handR", "foreR"], 28, 0.005), mug_shape, None, gap=0.008, when=clear_mug_w)
    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL"], 24), 0.018)
    lean_deg = 9.0 - 7.0 * tip_w
    p.add(1 / 0.10 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))
    p.add(1 / 0.12 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0])
    wrist(p, 48)

    p.follow(arm=0.07, fore=0.05, hand=0.05, clav=0.4, head=0.35, neck=0.45, thigh=0.5, shin=0.5, foot=0.5, hips=1.5)
    lo, hi, sf = area
    p.build(support=(jnp.minimum(lo, J([-0.22, -0.18])), jnp.maximum(hi, J([0.22, 0.25])), sf))
    L, hip = p.solve(2400, 0.02, say=True)

    # Mug stands rock-solid upright on table whenever nobody holds it!
    Rm1, tm1 = thing(p, "mug")
    Rm1 = Rm1.copy(); tm1 = tm1.copy()
    Rm1[:lift_f] = np.eye(3); tm1[:lift_f] = M0 / S
    Rm1[set_f:] = np.eye(3); tm1[set_f:] = M0 / S

    # Fingers: completely closed around mug BEFORE lift_f and until AFTER set_f!
    # Relaxed half-curled ("cup"/"soft") during back-of-hand mouth wipe and table rest.
    g_open = loosen(rig, g, -14, -22, thumb=-8)
    gw = soften(np.where((t >= take_f - 2) & (t <= set_f + 5), 1.0, 0.0), 0.03, fps)
    blend_fingers(L, [g_open, g], np.stack([1.0 - gw, gw], 1))
    put(rig, L, "R", "cup", when=wipe_w)
    put(rig, L, "R", "soft", when=pre_w)
    put(rig, L, "L", "soft")

    file(rig, job, L, hip, fps, dict(propA=(Rm1, tm1)), dict(set=set_f / fps))


# ===========================================================================
# 4. tell (10 s) — farmer2@tell
# ===========================================================================
def tell(rig, job):
    """Seated on bench at tavern table: tells a story with both hands asymmetrically, leans in,
    ends with a warm laugh (head back, chuckle bounces, hand patting table). Mug stays still."""
    S, fps, T = rig.scale, 60, 600
    t = np.arange(T)
    sec = t / fps

    L, hip = base(rig, "dream:p_tell_2", 0.25, T / fps, fps, spine=0.76, turn=0.0, tilt=0.72, cut=2.2, speed=0.80)
    L, hip = seat(rig, L, hip, 0.46, 0.0, -0.02)
    L = breathe(L, fps, 3, 1.0)

    # Clear hearty laugh at 7.3..8.9s: rocks back, 3 rhythmic chest/shoulder/head chuckles!
    laugh_env = np.exp(-((sec - 8.10) / 0.58) ** 2)
    chuckle = np.sin((sec - 7.30) * 2.0 * np.pi * 3.4) * laugh_env
    bend(L, "chest2", (1, 0, 0), -7.5 * laugh_env + 3.4 * chuckle)
    bend(L, "head", (1, 0, 0), -8.0 * laugh_env + 4.2 * chuckle)
    bend(L, "clavL", (0, 0, 1), 4.5 * chuckle)
    bend(L, "clavR", (0, 0, 1), -4.5 * chuckle)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(2.0, 1.2, 4.2, hand=4.5, head=2.8, neck=2.8)

    cL, palmL, _ = _hand_frame(rig, "L")
    cR, palmR, _ = _hand_frame(rig, "R")

    h_mean = hip[:, 1].mean()
    p.add(1 / 0.004 ** 2, lambda s: s.P[:, 0, 1] - h_mean)
    p.add(1 / 0.015 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J([0.0, -0.02 / S]))
    area = plant(p, L, hip, _seat_feet(rig, x_l=0.145, z_l=0.25, a_l=12, x_r=-0.150, z_r=0.22, a_r=-14))

    R_init, P_init = rig.fk(L[:1], hip[:1])
    head_y0 = float(P_init[0, IX["head"], 1] * S)

    # Stationary mug on table to his right
    M0 = np.array([-0.28, 0.832, 0.56])
    mug_shape = grasp.moved(grasp.cup(0.048, 0.135), t=(M0[0], 0.77, M0[2]))
    p.clear(skinpts(rig, ["handR", "foreR", "handL", "foreL"], 30, 0.006), mug_shape, None, gap=0.012)

    # Lean in clearly during the heart of the story (2.4..6.6s), rock back heartily on the laugh (7.4..8.8s)
    lean_in = soften(np.where((sec >= 2.2) & (sec <= 6.7), 1.0, 0.0), 0.30, fps)
    lean_deg = 7.0 + 11.5 * lean_in - 16.0 * laugh_env
    p.add(1 / 0.08 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))

    # Asymmetric, lively storytelling beats:
    # 0..1.2s: forearms/hands resting comfortably ON the table (y~0.812)
    # 1.5..3.0s: right hand lifts explaining while left stays lower near table
    # 3.2..5.0s: leans in, BOTH hands spread wide ("this big!") then draw together on a point
    # 5.2..6.8s: left hand sweeps out explaining, right punctuates lower
    # 7.4..8.7s: laugh! Left hand pats/slaps down onto table twice, right hand opens up in amusement
    # 9.1..10s: settles hands back onto table
    r_keys = [
        (0.00, np.array([-0.14, 0.815, 0.45]), (0, 0, 0)),
        (1.00, np.array([-0.14, 0.818, 0.45]), (0, 0, 0)),
        (2.10, np.array([-0.12, 0.945, 0.50]), (0, 0, 0)),
        (3.35, np.array([-0.29, 0.975, 0.50]), (0, 0, 0)),
        (4.50, np.array([-0.07, 0.945, 0.53]), (0, 0, 0)),
        (5.75, np.array([-0.19, 0.880, 0.46]), (0, 0, 0)),
        (6.75, np.array([-0.11, 0.955, 0.49]), (0, 0, 0)),
        (7.95, np.array([-0.23, 0.985, 0.34]), (0, 0, 0)),
        (9.15, np.array([-0.14, 0.815, 0.45]), (0, 0, 0)),
    ]
    l_keys = [
        (0.00, np.array([0.16, 0.812, 0.47]), (0, 0, 0)),
        (1.30, np.array([0.16, 0.815, 0.48]), (0, 0, 0)),
        (2.35, np.array([0.18, 0.840, 0.48]), (0, 0, 0)),
        (3.40, np.array([0.30, 0.965, 0.51]), (0, 0, 0)),
        (4.55, np.array([0.09, 0.935, 0.53]), (0, 0, 0)),
        (5.70, np.array([0.27, 0.985, 0.50]), (0, 0, 0)),
        (6.75, np.array([0.15, 0.885, 0.48]), (0, 0, 0)),
        (7.70, np.array([0.20, 0.812, 0.48]), (0, 0, 0)),
        (8.15, np.array([0.21, 0.875, 0.46]), (0, 0, 0)),
        (8.55, np.array([0.20, 0.812, 0.48]), (0, 0, 0)),
        (9.25, np.array([0.16, 0.812, 0.47]), (0, 0, 0)),
    ]
    Rp, _ = path(T, r_keys, fps)
    Lp, _ = path(T, l_keys, fps)
    p.add(1 / 0.045 ** 2, lambda s: s.at("handR", cR) - J(Rp / S))
    p.add(1 / 0.045 ** 2, lambda s: s.at("handL", cL) - J(Lp / S))

    # Varied palm orientations: palms down on table at rest/pat, open inward during story beats
    rest_tab = soften(np.where((sec <= 1.1) | (sec >= 9.0), 1.0, 0.0), 0.16, fps)
    gest_r = soften(np.where((sec >= 1.8) & (sec <= 7.0), 1.0, 0.0), 0.22, fps)
    gest_l = soften(np.where((sec >= 3.0) & (sec <= 6.8), 1.0, 0.0), 0.22, fps)
    p.add(1 / 0.30 ** 2, lambda s: s.dir("handR", palmR) - J([0.0, -1.0, 0.0]), rest_tab)
    p.add(1 / 0.30 ** 2, lambda s: s.dir("handL", palmL) - J([0.0, -1.0, 0.0]), np.clip(rest_tab + laugh_env, 0.0, 1.0))
    p.add(1 / 0.36 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([0.75, 0.55, 0.36])), gest_r)
    p.add(1 / 0.36 ** 2, lambda s: s.dir("handL", palmL) - J(unit_([-0.75, 0.55, 0.36])), gest_l)

    # Level eye contact with seated friends across the table; head lifts warmly on the laugh!
    eye_y = head_y0 - 0.10
    g_keys = [
        (0.0, np.array([0.15, eye_y, 1.8]), (0, 0, 0)),
        (2.4, np.array([0.55, eye_y, 1.7]), (0, 0, 0)),
        (4.5, np.array([-0.45, eye_y, 1.7]), (0, 0, 0)),
        (6.4, np.array([0.25, eye_y, 1.7]), (0, 0, 0)),
        (8.1, np.array([0.05, head_y0 + 0.35, 1.8]), (0, 0, 0)),
        (9.3, np.array([0.15, eye_y, 1.8]), (0, 0, 0)),
    ]
    G, _ = path(T, g_keys, fps)
    gaze(p, lambda s: J(G / S), cone=10, weight=1 / 0.08 ** 2)
    # Keep chin level while leaning in telling the story (only lift head during the laugh!)
    p.add(1 / 0.16 ** 2, lambda s: s.dir("head", (0, 0, 1))[:, 1] + 0.06, 1.0 - laugh_env)

    _table_bench_clear(p, rig)
    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL"], 24), 0.020)
    wrist(p, 48)

    p.follow(arm=0.10, fore=0.08, hand=0.08, clav=0.4, head=0.35, neck=0.4, thigh=0.5, shin=0.5, foot=0.5, hips=1.5)
    lo, hi, sf = area
    p.build(support=(jnp.minimum(lo, J([-0.22, -0.18])), jnp.maximum(hi, J([0.22, 0.25])), sf))
    L, hip = p.solve(2400, 0.02, say=True)

    open_r = np.clip(gest_r + 0.6 * laugh_env, 0.0, 1.0)
    open_l = np.clip(gest_l, 0.0, 1.0)
    _blend_poses(rig, L, "R", [("soft", 1.0 - open_r), ("open", open_r)])
    _blend_poses(rig, L, "L", [("soft", 1.0 - open_l), ("open", open_l)])

    Rm = np.tile(np.eye(3), (T, 1, 1))
    tm = np.tile(M0 / S, (T, 1))
    file(rig, job, L, hip, fps, dict(propA=(Rm, tm)))


# ===========================================================================
# 5. talk (8 s) — carter@talk (also woman2, farmer, woman3)
# ===========================================================================
def talk(rig, job):
    """Standing, explains something to a friend: right hand does expressive, punctuated talking
    while left arm hangs naturally relaxed; weight shifts smoothly between legs."""
    S, fps, T = rig.scale, 60, 480
    t = np.arange(T)
    sec = t / fps
    Jm = rig.J * S
    chestY = float(Jm[IX["chest2"], 1])
    hipY = float(Jm[IX["hips"], 1])
    headY = float(Jm[IX["head"], 1])

    L, hip = base(rig, "dream:talk_1", 0.15, T / fps, fps, spine=0.72, turn=0.0, tilt=0.72, cut=2.2, speed=0.88)
    L = breathe(L, fps, 2, 1.0)
    # Subtle natural emphasis nods while making points at 2.3s and 5.0s
    nod = 0.8 * np.exp(-((sec - 2.3) / 0.22) ** 2) + 0.9 * np.exp(-((sec - 5.0) / 0.22) ** 2)
    bend(L, "head", (1, 0, 0), 5.5 * nod)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.8, 1.2, 5.0, hand=6.5, head=2.8, neck=2.8)

    cR, palmR, fwdR = _hand_frame(rig, "R")
    cL, palmL, _ = _hand_frame(rig, "L")

    stance = _stand_feet(rig, x_l=0.140, z_l=0.050, a_l=16, x_r=-0.130, z_r=-0.045, a_r=-14)
    area = plant(p, L, hip, stance)

    # Readable, grounded hip weight shift across the 8s loop
    shift = np.sin(sec / 8.0 * 2.0 * np.pi - 0.6)
    p.add(1 / 0.014 ** 2, lambda s: s.P[:, 0, 0] - J(0.042 * shift))
    p.add(1 / 0.12 ** 2, lambda s: s.dir("hips", (0, 0, 1))[:, 0] - J(np.sin(np.radians(8.0 + 5.0 * shift))))
    p.add(1 / 0.14 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(4.0 + 4.0 * shift))))
    upright(p, 1 / 0.12 ** 2, lean=2.0)

    # Right hand: clear, punctuated explanation beats (rest -> point 1 -> pause dip -> wide point 2 -> beat 3 -> relaxed rest)
    r_keys = [
        (0.00, np.array([-0.19 * S, hipY - 0.08 * S, 0.09 * S]), (0, 0, 0)),
        (1.05, np.array([-0.14 * S, chestY - 0.14 * S, 0.27 * S]), (0, 0, 0)),
        (2.15, np.array([-0.24 * S, chestY - 0.03 * S, 0.34 * S]), (0, 0, 0)),
        (3.15, np.array([-0.15 * S, hipY + 0.12 * S, 0.22 * S]), (0, 0, 0)),
        (4.10, np.array([-0.10 * S, chestY - 0.06 * S, 0.36 * S]), (0, 0, 0)),
        (5.15, np.array([-0.28 * S, chestY - 0.01 * S, 0.31 * S]), (0, 0, 0)),
        (6.25, np.array([-0.17 * S, hipY + 0.08 * S, 0.20 * S]), (0, 0, 0)),
        (7.20, np.array([-0.20 * S, hipY - 0.08 * S, 0.09 * S]), (0, 0, 0)),
    ]
    Rp, _ = path(T, r_keys, fps)
    p.add(1 / 0.042 ** 2, lambda s: s.at("handR", cR) - J(Rp / S))
    # Vary palm orientation between inward-chopping emphasis (1..3.2s) and open palm-up presentation (3.8..6.0s)
    beat1 = soften(np.where((sec >= 0.9) & (sec <= 3.0), 1.0, 0.0), 0.18, fps)
    beat2 = soften(np.where((sec >= 3.8) & (sec <= 6.0), 1.0, 0.0), 0.18, fps)
    p.add(1 / 0.30 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([0.85, 0.35, 0.38])), beat1)
    p.add(1 / 0.30 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([0.45, 0.80, 0.38])), beat2)

    # Left arm hangs naturally relaxed at side (no hovering at belt height!), subtle breathing follow-through
    l_rest = np.stack([np.full(T, 0.21 * S) + 0.015 * S * shift, np.full(T, hipY - 0.15 * S), np.full(T, 0.04 * S)], 1) / S
    p.add(1 / 0.055 ** 2, lambda s: s.at("handL", cL) - J(l_rest))

    # Gaze on friend at eye level, with one brief thoughtful glance aside
    eye_y = headY - 0.04
    g_keys = [
        (0.0, np.array([0.10, eye_y, 2.2]), (0, 0, 0)),
        (2.2, np.array([0.12, eye_y, 2.2]), (0, 0, 0)),
        (3.5, np.array([-0.38, eye_y - 0.05, 2.0]), (0, 0, 0)),
        (4.7, np.array([0.12, eye_y, 2.2]), (0, 0, 0)),
        (7.0, np.array([0.10, eye_y, 2.2]), (0, 0, 0)),
    ]
    G, _ = path(T, g_keys, fps)
    gaze(p, lambda s: J(G / S), cone=11, weight=1 / 0.08 ** 2)

    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL", "armL", "armR"], 24), 0.024, ("hips", "spine", "chest", "chest2", "thighL", "thighR"))
    wrist(p, 46)

    p.follow(arm=0.14, fore=0.10, hand=0.10, clav=0.45, head=0.35, neck=0.45, thigh=0.6, shin=0.6)
    p.build(support=area)
    L, hip = p.solve(2200, 0.02, say=True)

    open_r = np.clip(beat1 * 0.75 + beat2, 0.0, 1.0)
    _blend_poses(rig, L, "R", [("soft", 1.0 - open_r), ("open", open_r)])
    put(rig, L, "L", "soft")

    file(rig, job, L, hip, fps)


# ===========================================================================
# 6. gossip (8 s) — goodwife@gossip (also woman2, carter)
# ===========================================================================
def gossip(rig, job):
    """Standing, listens attentively with steady eye contact, nods, puts a hand to her chest
    in surprised delight, laughs warmly."""
    S, fps, T = rig.scale, 60, 480
    t = np.arange(T)
    sec = t / fps
    Jm = rig.J * S
    chestY = float(Jm[IX["chest2"], 1])
    hipY = float(Jm[IX["hips"], 1])
    headY = float(Jm[IX["head"], 1])

    L, hip = base(rig, "dream:gossip_0", 0.15, T / fps, fps, spine=0.68, turn=0.0, tilt=0.68, cut=2.2, speed=0.88)
    L = breathe(L, fps, 2, 1.0)

    # Clear attentive nods at 1.15s and 2.35s, warm laugh at 5.7..7.0s
    nod = np.exp(-((sec - 1.15) / 0.18) ** 2) + 0.85 * np.exp(-((sec - 2.35) / 0.20) ** 2)
    laugh_env = np.exp(-((sec - 6.30) / 0.56) ** 2)
    chuckle = np.sin((sec - 5.55) * 2.0 * np.pi * 3.5) * laugh_env
    bend(L, "head", (1, 0, 0), 9.0 * nod - 5.5 * laugh_env + 3.4 * chuckle)
    bend(L, "neck", (1, 0, 0), 3.0 * nod)
    bend(L, "chest2", (1, 0, 0), -4.5 * laugh_env + 2.5 * chuckle)
    bend(L, "clavL", (0, 0, 1), 3.2 * chuckle)
    bend(L, "clavR", (0, 0, 1), -3.2 * chuckle)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.8, 1.2, 3.0, hand=3.4, head=3.0, neck=2.8)

    cR, palmR, fwdR = _hand_frame(rig, "R")
    cL, palmL, _ = _hand_frame(rig, "L")

    stance = _stand_feet(rig, x_l=0.125, z_l=0.035, a_l=14, x_r=-0.125, z_r=-0.045, a_r=-12)
    area = plant(p, L, hip, stance)

    shift = np.sin(sec / 8.0 * 2.0 * np.pi + 0.4)
    p.add(1 / 0.016 ** 2, lambda s: s.P[:, 0, 0] - J(0.030 * shift))
    upright(p, 1 / 0.12 ** 2, lean=2.0)

    # Measure front of chest & hip width dynamically so arm travel never fights trunk clearance on any villager!
    from rig import FW
    cv = rig.V[FW[:, IX["chest2"]] > 0.5] - rig.J[IX["chest2"]]
    chest_z = float(np.percentile(cv[:, 2], 98)) + 0.052
    hv = rig.V[FW[:, IX["hips"]] > 0.5] - rig.J[IX["hips"]]
    hip_x = float(np.percentile(np.abs(hv[:, 0]), 98)) + 0.075

    # Right hand: hangs naturally relaxed low (0..2.3s & 7.2..8.0s) -> rises smoothly out & onto upper chest (3.25..5.85s)
    chest_w = soften(np.where((sec >= 3.25) & (sec <= 5.85), 1.0, 0.0), 0.20, fps)
    low_w = soften(np.where((sec <= 2.25) | (sec >= 7.20), 1.0, 0.0), 0.20, fps)
    p.add(1 / 0.018 ** 2, lambda s: s.at("handR", cR) - s.at("chest2", (0.02, 0.055, chest_z)), chest_w)
    p.add(1 / 0.24 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([-0.15, -0.20, -0.96])), chest_w)
    p.add(1 / 0.30 ** 2, lambda s: s.dir("handR", fwdR) - J(unit_([0.85, 0.45, -0.25])), chest_w)

    # Relaxed low arms clearly outside hips (prevents trunk-clearance oscillation on wider-hipped figures!)
    r_low = np.array([-hip_x * S, hipY - 0.10 * S, 0.11 * S])
    p.add(1 / 0.045 ** 2, lambda s: s.at("handR", cR) - J(r_low / S), low_w)
    l_low = np.array([hip_x * S, hipY - 0.10 * S, 0.11 * S])
    p.add(1 / 0.050 ** 2, lambda s: s.at("handL", cL) - J(l_low / S))

    # Warm, steady eye contact at friend's eye level (prevents skyward chin tilt near 0s/8s!)
    eye_y = headY - 0.05
    gaze(p, np.array([0.0, eye_y, 2.0]) / S, cone=9, weight=1 / 0.08 ** 2, when=np.clip(1.0 - 0.75 * nod - 0.75 * laugh_env, 0.15, 1.0))
    p.add(1 / 0.14 ** 2, lambda s: s.dir("head", (0, 0, 1))[:, 1], np.clip(1.0 - nod - laugh_env, 0.0, 1.0))

    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL", "armL", "armR"], 26), 0.015, ("hips", "spine", "chest", "chest2", "thighL", "thighR"))
    wrist(p, 46)

    p.follow(arm=0.12, fore=0.09, hand=0.09, clav=0.45, head=0.28, neck=0.35, thigh=0.6, shin=0.6)
    p.build(support=area)
    L, hip = p.solve(2200, 0.02, say=True)

    _blend_poses(rig, L, "R", [("soft", 1.0 - 0.7 * chest_w), ("open", 0.7 * chest_w)])
    put(rig, L, "L", "soft")

    file(rig, job, L, hip, fps)


# ===========================================================================
# 7. listen (8 s) — girl@listen
# ===========================================================================
def listen(rig, job):
    """Child standing in front of a lute player: watches the player intently, sways gently in time,
    and claps softly at 2 beats/sec (palms clearly meeting with a real soft dwell) for part of the loop."""
    S, fps, T = rig.scale, 60, 480
    t = np.arange(T)
    sec = t / fps
    Jm = rig.J * S
    chestY = float(Jm[IX["chest2"], 1])
    hipY = float(Jm[IX["hips"], 1])
    headY = float(Jm[IX["head"], 1])

    L, hip = base(rig, "dream:p_listen_0", 0.15, T / fps, fps, spine=0.65, turn=0.0, tilt=0.65, cut=2.2, speed=0.92)
    L = breathe(L, fps, 2, 0.8)

    # Gentle musical sway (1 full sway per 2 seconds) and soft head bob at 2 beats/sec
    sway = np.sin(sec / 2.0 * 2.0 * np.pi)
    bob = np.sin(sec * 2.0 * np.pi * 2.0)
    bend(L, "spine", (0, 0, 1), 2.6 * sway)
    bend(L, "chest", (0, 0, 1), 2.0 * sway)
    bend(L, "head", (0, 0, 1), -3.0 * sway)
    bend(L, "head", (1, 0, 0), 1.8 * bob)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(2.0, 1.4, 6.4, hand=6.8, head=3.0, neck=2.8)

    cL, palmL, fwdL = _hand_frame(rig, "L")
    cR, palmR, fwdR = _hand_frame(rig, "R")

    stance = _stand_feet(rig, x_l=0.115, z_l=0.02, a_l=12, x_r=-0.115, z_r=-0.02, a_r=-12)
    area = plant(p, L, hip, stance)
    p.add(1 / 0.012 ** 2, lambda s: s.P[:, 0, 0] - J(0.028 * sway))

    # 8 soft claps at 2 beats/sec (every 30 frames = 0.50s) from 2.0s to 5.5s!
    # Each clap dwells softly together for 5 frames (~83ms) so the palms clearly, visibly meet (no 1-frame spike!).
    claps = [120 + 30 * k for k in range(8)]
    mids = [c + 15 for c in claps[:-1]]
    clap_env = soften(np.where((t >= 106) & (t <= 346), 1.0, 0.0), 0.11, fps)
    idle_env = soften(np.where((t <= 82) | (t >= 372), 1.0, 0.0), 0.12, fps)

    clap_y = chestY - 0.10 * S
    clap_z = 0.25 * S
    cx = 0.024 * S * sway
    on_clap = pulse(T, claps, wide=2)   # 5-frame soft contact dwell!
    on_mid = pulse(T, mids, wide=1)     # 3-frame open peak between claps!
    k_c = T / on_clap.sum()
    k_m = T / on_mid.sum()
    # Left & Right palm centers separated by exact palm thickness (0.019*S) on every clap!
    CL = np.stack([cx + 0.0095 * S, np.full(T, clap_y), np.full(T, clap_z)], 1) / S
    CR = np.stack([cx - 0.0095 * S, np.full(T, clap_y), np.full(T, clap_z)], 1) / S
    ML = np.stack([cx + 0.068 * S, np.full(T, clap_y + 0.010 * S), np.full(T, clap_z - 0.01 * S)], 1) / S
    MR = np.stack([cx - 0.068 * S, np.full(T, clap_y - 0.010 * S), np.full(T, clap_z - 0.01 * S)], 1) / S

    p.add(k_c / 0.0025 ** 2, lambda s: s.at("handL", cL) - J(CL), on_clap)
    p.add(k_c / 0.0025 ** 2, lambda s: s.at("handR", cR) - J(CR), on_clap)
    p.add(k_m / 0.010 ** 2, lambda s: s.at("handL", cL) - J(ML), on_mid)
    p.add(k_m / 0.010 ** 2, lambda s: s.at("handR", cR) - J(MR), on_mid)
    p.add(1 / 0.14 ** 2, lambda s: s.dir("handL", palmL) - J(unit_([-0.94, 0.22, -0.25])), clap_env)
    p.add(1 / 0.14 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([0.94, -0.22, -0.25])), clap_env)
    p.add(1 / 0.22 ** 2, lambda s: s.dir("handL", fwdL) - J(unit_([-0.22, 0.72, 0.66])), clap_env)
    p.add(1 / 0.22 ** 2, lambda s: s.dir("handR", fwdR) - J(unit_([0.22, 0.72, 0.66])), clap_env)
    # Never interpenetrate palms
    p.add(1 / 0.004 ** 2, lambda s: jnp.maximum(0.016 - (s.at("handL", cL)[:, 0] - s.at("handR", cR)[:, 0]), 0.0), clap_env)

    # Relaxed childlike arms hanging softly beside her front skirt when not clapping (no backward swing!)
    l_idle = np.stack([0.175 * S + 0.022 * S * sway, np.full(T, hipY - 0.10 * S), np.full(T, 0.095 * S)], 1) / S
    r_idle = np.stack([-0.175 * S + 0.022 * S * sway, np.full(T, hipY - 0.10 * S), np.full(T, 0.095 * S)], 1) / S
    p.add(1 / 0.028 ** 2, lambda s: s.at("handL", cL) - J(l_idle), idle_env)
    p.add(1 / 0.028 ** 2, lambda s: s.at("handR", cR) - J(r_idle), idle_env)

    # Eyes focused warmly on the seated lute player ahead (head around 0.90m, lute ~0.55m -> never staring at the clouds!)
    gaze(p, np.array([0.0, 0.86, 1.8]) / S, cone=8, weight=1 / 0.07 ** 2)
    p.add(1 / 0.16 ** 2, lambda s: s.dir("head", (0, 0, 1))[:, 1] + 0.10)  # gentle level/slight downward look toward seated player
    upright(p, 1 / 0.12 ** 2, lean=2.0)
    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL", "armL", "armR"], 24), 0.022, ("hips", "spine", "chest", "chest2", "thighL", "thighR"))
    wrist(p, 46)

    p.follow(arm=0.09, fore=0.06, hand=0.05, clav=0.45, head=0.22, neck=0.30, thigh=0.6, shin=0.6)
    p.build(support=area)
    L, hip = p.solve(2400, 0.02, say=True)

    _blend_poses(rig, L, "L", [("soft", 1.0 - clap_env), ("open", clap_env)])
    _blend_poses(rig, L, "R", [("soft", 1.0 - clap_env), ("open", clap_env)])

    R_out, P_out = rig.fk(L, hip)
    pl = (P_out[:, IX["handL"]] + np.einsum("tab,b->ta", R_out[:, IX["handL"]], cL)) * S
    pr = (P_out[:, IX["handR"]] + np.einsum("tab,b->ta", R_out[:, IX["handR"]], cR)) * S
    gaps = [round(float(np.linalg.norm(pl[c] - pr[c]) * 1000), 1) for c in claps]
    mid_gaps = [round(float(np.linalg.norm(pl[m] - pr[m]) * 1000), 1) for m in mids]
    print("   clap palm-center distances (mm):", gaps, "open peaks (mm):", mid_gaps)

    file(rig, job, L, hip, fps, events=dict(hits=[c / fps for c in claps]))


# ===========================================================================
# 8. idle (8 s) — monk@idle (also carter2, miller, maid)
# ===========================================================================
def idle(rig, job):
    """Waits calmly with hands folded gently at waist/belly height, breathes steadily, looks round once."""
    S, fps, T = rig.scale, 60, 480
    t = np.arange(T)
    sec = t / fps
    Jm = rig.J * S
    headY = float(Jm[IX["head"], 1])

    L, hip = base(rig, "dream:p_idle_3", 0.15, T / fps, fps, spine=0.70, turn=0.0, tilt=0.70, cut=1.6, speed=0.92)
    L = breathe(L, fps, 2, 1.1)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.3, 1.0, 2.5, hand=3.4, head=2.0, neck=2.0)

    cL, palmL, fwdL = _hand_frame(rig, "L")
    cR, palmR, fwdR = _hand_frame(rig, "R")

    stance = _stand_feet(rig, x_l=0.115, z_l=0.015, a_l=10, x_r=-0.115, z_r=-0.015, a_r=-10)
    area = plant(p, L, hip, stance)

    shift = np.sin(sec / 8.0 * 2.0 * np.pi)
    p.add(1 / 0.016 ** 2, lambda s: s.P[:, 0, 0] - J(0.022 * shift))

    # Measure front of belly/spine in rest units so folded hands stay clear of clothes on monk, miller, carter2 & maid
    from rig import FW
    bv = rig.V[FW[:, [IX["spine"], IX["chest"]]].sum(1) > 0.5] - rig.J[IX["spine"]]
    belly_z = float(np.percentile(bv[:, 2], 97))
    fold_z = belly_z + 0.062

    # Folded slightly lower at natural waist/belt level so elbows hang relaxed!
    p.add(1 / 0.012 ** 2, lambda s: s.at("handL", cL) - s.at("spine", (-0.015, -0.040, fold_z)))
    p.add(1 / 0.010 ** 2, lambda s: s.at("handR", cR) - s.at("handL", cL + np.array([-0.012, 0.010, 0.026])))
    p.add(1 / 0.20 ** 2, lambda s: s.dir("handL", palmL) - J(unit_([0.05, -0.30, -0.95])))
    p.add(1 / 0.20 ** 2, lambda s: s.dir("handR", palmR) - J(unit_([-0.10, -0.38, -0.92])))
    p.add(1 / 0.25 ** 2, lambda s: s.dir("handL", fwdL) - J(unit_([-0.92, 0.14, -0.36])))
    p.add(1 / 0.25 ** 2, lambda s: s.dir("handR", fwdR) - J(unit_([0.92, 0.12, -0.37])))

    # Calm unhurried look around once: ahead -> unhurried look to left (~45 deg) -> gentle return ahead
    eye_y = headY - 0.03
    g_keys = [
        (0.0, np.array([0.0, eye_y, 3.0]), (0, 0, 0)),
        (1.9, np.array([0.0, eye_y, 3.0]), (0, 0, 0)),
        (3.4, np.array([2.5, eye_y - 0.04, 1.7]), (0, 0, 0)),
        (4.5, np.array([2.4, eye_y - 0.05, 1.8]), (0, 0, 0)),
        (6.0, np.array([-1.0, eye_y - 0.03, 2.6]), (0, 0, 0)),
        (7.2, np.array([0.0, eye_y, 3.0]), (0, 0, 0)),
    ]
    G, _ = path(T, g_keys, fps)
    gaze(p, lambda s: J(G / S), cone=10, weight=1 / 0.08 ** 2)
    look_l = soften(np.where((sec >= 2.6) & (sec <= 4.8), 1.0, 0.0), 0.35, fps)
    p.add(1 / 0.14 ** 2, lambda s: s.dir("chest2", (0, 0, 1))[:, 0] - J(np.sin(np.radians(8.5 * look_l))))

    upright(p, 1 / 0.10 ** 2, lean=1.5)
    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL", "armL", "armR"], 26), 0.026, ("hips", "spine", "chest", "chest2"))
    wrist(p, 44)

    p.follow(arm=0.14, fore=0.10, hand=0.08, clav=0.5, head=0.35, neck=0.45, thigh=0.8, shin=0.8)
    p.build(support=area)
    L, hip = p.solve(2200, 0.02, say=True)

    put(rig, L, "L", "soft")
    put(rig, L, "R", "soft")

    file(rig, job, L, hip, fps)


# ===========================================================================
# 9. lean (10 s) — farmer3@lean
# ===========================================================================
def lean(rig, job):
    """Shepherd resting on a crook (foot planted on ground at y=-1.02 of crook, ~0.37m ahead,
    shaft tilted gently away from hat brim so the hook clears cleanly, both hands stacked one above
    the other at chest height), looks calmly over the flock, shifts weight naturally."""
    S, fps, T = rig.scale, 60, 600
    t = np.arange(T)
    sec = t / fps
    Jm = rig.J * S
    chestY = float(Jm[IX["chest2"], 1])
    headY = float(Jm[IX["head"], 1])

    L, hip = base(rig, "dream:p_lean_1", 0.25, T / fps, fps, spine=0.72, turn=0.0, tilt=0.72, cut=1.8, speed=0.80)
    L = breathe(L, fps, 3, 1.0)
    L = set_arm(rig, L, "L", 16, 28, 78, 22)
    L = set_arm(rig, L, "R", 16, 30, 82, 22)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.5, 1.1, 3.6, hand=5.0, crook=1.6, head=2.2, neck=2.2)

    gl = grips.get(rig, "crook_L")
    gr = grips.get(rig, "crook_R")

    # Plant crook foot slightly right-of-center & ~0.37m ahead, tilted +4.5 deg forward (away from hat brim!)
    # and slightly right (-4 deg) so the top hook (y~1.72m) stands cleanly in front & clear of his straw hat!
    foot_c = np.array([-0.08, 0.0, 0.36])
    shift = np.sin(sec / 10.0 * 2.0 * np.pi)
    R0 = np.stack([
        Rr.from_rotvec([np.radians(4.8 - 1.0 * np.cos(k / T * 2 * np.pi)), np.radians(-22.0), np.radians(4.0 - 1.8 * shift[k])]).as_matrix()
        for k in range(T)
    ])
    t0 = foot_c[None] - np.einsum("tab,b->ta", R0, np.array([0.0, -1.02, 0.0]))
    p.free("crook", R0, t0 / S, loose=(0.06, 0.03), calm=2.0)

    # Pin crook foot rigidly to the ground (zero slip!)
    p.add(1 / 0.0015 ** 2, lambda s: s.obj("crook", (0.0, -1.02 / S, 0.0)) - J(foot_c / S))

    # Both hands stacked cleanly one above the other at chest height on the shaft, firm grip (<=4 mm drift!)
    yL = float(np.clip(chestY - 0.11 - 1.02, -0.05, 0.32))
    yR = float(np.clip(yL + 0.105, 0.06, 0.42))
    p.grip("crook", "L", gl.R, gl.t / S + np.array([0.0, yL / S, 0.0]), firm=(0.0010, 0.025), roll=True)
    p.grip("crook", "R", gr.R, gr.t / S + np.array([0.0, yR / S, 0.0]), firm=(0.0010, 0.025), roll=True)
    # Keep staff & hook clear of torso, legs, and wide straw hat!
    p.clear(skinpts(rig, ["hips", "spine", "chest", "chest2", "thighL", "thighR"], 42, 0.015), grasp.rod(0.018, (0, -1.02, 0), (0, 0.56, 0)), "crook", gap=0.012)
    # Head + straw hat brim clearance (hat radius ~0.24m around head top y+0.13)
    p.add(1 / 0.010 ** 2, lambda s: jnp.maximum(0.27 / S - jnp.linalg.norm(s.obj("crook", (0.0, 0.62 / S, 0.05 / S))[:, jnp.array([0, 2])] - s.at("head", (0.0, 0.13, 0.0))[:, jnp.array([0, 2])], axis=-1), 0.0))
    # Relaxed dropped elbows
    p.add(1 / 0.07 ** 2, lambda s: s.P[:, IX["foreL"], 1] - (chestY - 0.18) / S)
    p.add(1 / 0.07 ** 2, lambda s: s.P[:, IX["foreR"], 1] - (chestY - 0.14) / S)

    # Relaxed asymmetric shepherd stance + clear, weighted hip transfer leaning into the crook
    stance = _stand_feet(rig, x_l=0.160, z_l=0.085, a_l=18, x_r=-0.150, z_r=-0.085, a_r=-22)
    area = plant(p, L, hip, stance)
    p.add(1 / 0.014 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J(np.stack([0.072 * shift, 0.038 + 0.028 * shift], 1) / S))
    p.add(1 / 0.09 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(11.0 + 2.5 * shift))))
    p.add(1 / 0.12 ** 2, lambda s: s.dir("hips", (0, 0, 1))[:, 0] - J(np.sin(np.radians(5.0 + 6.5 * shift))))

    # Looks calmly & widely across the pasture over his flock
    g_keys = [
        (0.0, np.array([2.0, headY - 0.12, 3.0]), (0, 0, 0)),
        (2.4, np.array([2.2, headY - 0.14, 2.8]), (0, 0, 0)),
        (4.9, np.array([-2.2, headY - 0.12, 2.8]), (0, 0, 0)),
        (7.0, np.array([-1.7, headY - 0.16, 3.0]), (0, 0, 0)),
        (8.9, np.array([1.0, headY - 0.12, 3.2]), (0, 0, 0)),
    ]
    G, _ = path(T, g_keys, fps)
    gaze(p, lambda s: J(G / S), cone=12, weight=1 / 0.08 ** 2)

    p.apart(skinpts(rig, ["foreR", "handR", "foreL", "handL"], 24), 0.022)
    wrist(p, 44)

    p.follow(arm=0.06, fore=0.05, hand=0.05, clav=0.4, head=0.35, neck=0.4, thigh=0.5, shin=0.5, hips=0.7)
    lo, hi, sf = area
    p.build(support=(jnp.minimum(lo, J([-0.20, -0.15])), jnp.maximum(hi, J([0.20, 0.40 / S])), sf))
    L, hip = p.solve(2400, 0.02, say=True)

    blend_fingers(L, [gl], np.ones((T, 1)))
    blend_fingers(L, [gr], np.ones((T, 1)))

    Rc, tc = thing(p, "crook")
    foot_pos = (tc + np.einsum("tab,b->ta", Rc, np.array([0.0, -1.02 / S, 0.0]))) * S
    print("   crook foot drift (mm):", round(float(np.linalg.norm(foot_pos - foot_c[None], axis=1).max() * 1000), 1))
    file(rig, job, L, hip, fps, dict(propA=(Rc, tc)))

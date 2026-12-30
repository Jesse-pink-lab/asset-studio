"""Neon's polished angler (farmer@fish v3), built directly from art/motion/jobs.py `fish`.

Keeps:
- Both hands on the rod with real spacing (~21 cm along the shaft), shared lever load (+2.4 kg L, -1.5 kg R)
- Lift from arms and trunk with dangling legs swinging in natural Newton-Euler counterbalance
- Brief hold to feel the line + damped settling + glances to the float and out over the water
- Relaxed seated posture on the jetty edge with calm heavy slouch in waiting beats (0-3.5 s, 6.5-9.5 s)

Fixes:
1. Left hand (whole loop): solved on the real curved rod shaft at y=+0.21 m (z=+0.0034 m, r=14.3 mm)
   with neutral/slightly overhand forearm (palm facing inward -X and slightly down -Y, NEVER palm-up!),
   thumb closed snugly over forefinger/rod, every finger pad seated cleanly on the shaft without slicing.
2. Right-hip belt pouch clearance (whole loop, esp. 4.4-6.8 s): rod carried 5.5 cm further forward and
   slightly angled outward, PLUS explicit pouch-box SDF clearance (`p.clear`-style on `hips` frame) for
   both the rod butt/shaft and right wrist/forearm so the butt passes cleanly outside and in front of the
   belt pouch with generous margin through the entire lift.
3. Tunic roll above left hip & calm heavy slouch: eliminated lateral waist pinch to the left (minimized
   spine/chest Z-bend) and added calm heavy angler slouch (~15 deg forward lean in waiting beats 0-3.5 s
   and 6.5-9.5 s, lifting smoothly to ~7 deg during the 4.5-6.2 s line-feel check).
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

_MOTION = Path(__file__).resolve().parent
_ROOT = _MOTION.parents[1]
if str(_MOTION) not in sys.path:
    sys.path.insert(0, str(_MOTION))
if str(_ROOT / "art" / "neon") not in sys.path:
    sys.path.insert(0, str(_ROOT / "art" / "neon"))

from jobs import *  # noqa: F401,F403
from rig import Rig
from scipy.spatial.transform import Rotation as Rr

OUT_NEON = _ROOT / "art" / "build" / "clips_neon"
CACHE_NEON = _ROOT / "art" / "neon" / "cache"


def _real_rod_center_r(y: float) -> tuple[float, float]:
    """Exact real rod mesh centerline Z and radius (metres) around y in [-0.25, +0.40]."""
    u = float(np.clip((y + 0.25) / 0.45, 0.0, 1.0))
    cz = -0.0008 * (1.0 - u) + 0.0034 * u
    r = 0.0146 * (1.0 - u) + 0.0143 * u
    return cz, r


def get_rod_right_grip(rig, say: bool = True):
    """Solve right-hand grip on real rod shaft at y=0 with thumb closed snugly over forefinger/rod."""
    import hashlib
    import pickle

    CACHE_NEON.mkdir(parents=True, exist_ok=True)
    sig = f"{rig.name}_rodR_closed_v1"
    h = hashlib.md5(sig.encode()).hexdigest()[:8]
    cf = CACHE_NEON / f"{rig.name}@rodR_real.{h}.pkl"
    if cf.exists():
        g = pickle.loads(cf.read_bytes())
        g.rig = rig
        return g

    cz0, _ = _real_rod_center_r(-0.15)
    cz1, _ = _real_rod_center_r(+0.15)
    cz_m, r_m = _real_rod_center_r(0.0)
    shaft_sdf = grasp.rod(r_m, (0.0, -0.15, cz0 - cz_m), (0.0, 0.15, cz1 - cz_m))

    g = grasp.Grasp(rig, "R")
    R0, t0 = grasp.handle(g, tilt=0.34)
    g.fit(
        shaft_sdf,
        touch=("thumb", "index", "middle", "ring", "pinky"),
        at=dict(thumb=(-0.008, 0.036, r_m + 0.009)),
        near=0.005,
        start=(R0, t0),
        like=([(62, 72, 44), (64, 74, 45), (62, 70, 42), (58, 66, 40)], (22, -32, 24, 34, 22, 0.30)),
        keep=(0.02, 0.22),
        palm=0.002,
        name="rod_R_real",
        relax=0.35,
        say=say,
    )
    g.y_pos = 0.0
    g.cz_m = float(cz_m)
    g.shaft_dir = np.array([0.0, 0.30, cz1 - cz0], float)
    g.shaft_dir /= np.linalg.norm(g.shaft_dir)
    g.shape = None
    g.x = {k: np.asarray(v) for k, v in g.x.items()}
    g.rig = None
    cf.write_bytes(pickle.dumps(g))
    g.rig = rig
    return g


def get_rod_left_grip(rig, y_pos: float = 0.185, say: bool = True):
    """Solve left-hand grip directly on the real curved rod shaft at y=y_pos (cached in art/neon/cache)."""
    import hashlib
    import pickle

    CACHE_NEON.mkdir(parents=True, exist_ok=True)
    sig = f"{rig.name}_rodL_real_y{y_pos:.3f}_v2"
    h = hashlib.md5(sig.encode()).hexdigest()[:8]
    cf = CACHE_NEON / f"{rig.name}@rodL_real.{h}.pkl"
    if cf.exists():
        g = pickle.loads(cf.read_bytes())
        g.rig = rig
        return g

    cz0, r0 = _real_rod_center_r(y_pos - 0.15)
    cz1, r1 = _real_rod_center_r(y_pos + 0.15)
    cz_m, r_m = _real_rod_center_r(y_pos)
    shaft_sdf = grasp.rod(r_m, (0.0, -0.15, cz0 - cz_m), (0.0, 0.15, cz1 - cz_m))

    g = grasp.Grasp(rig, "L")
    R0, t0 = grasp.handle(g, tilt=0.34)
    g.fit(
        shaft_sdf,
        touch=("thumb", "index", "middle", "ring", "pinky"),
        at=dict(thumb=(0.006, 0.038, r_m + 0.010)),
        near=0.005,
        start=(R0, t0),
        like=([(62, 72, 44), (64, 74, 45), (62, 70, 42), (58, 66, 40)], (22, -32, 24, 34, 22, 0.30)),
        keep=(0.02, 0.22),
        palm=0.002,
        name="rod_L_real",
        relax=0.35,
        say=say,
    )
    g.y_pos = float(y_pos)
    g.cz_m = float(cz_m)
    g.shaft_dir = np.array([0.0, 0.30, cz1 - cz0], float)
    g.shaft_dir /= np.linalg.norm(g.shaft_dir)
    g.shape = None
    g.x = {k: np.asarray(v) for k, v in g.x.items()}
    g.rig = None
    cf.write_bytes(pickle.dumps(g))
    g.rig = rig
    return g


def fish(rig, job="fish", out=OUT_NEON):
    """Seated angler on jetty edge: two-handed rod, neutral/overhand left grip, clean belt-pouch clearance, calm heavy slouch."""
    t_wall = time.time()
    S, fps, T = rig.scale, 60, 600
    t = np.arange(T)
    tm = t / float(fps)

    # Base recordings (same sitting + calm upper-body base as jobs.py)
    L, hip = base(rig, "14_31", 4.2, T / fps, fps, 1.0, 0, 1.0, cut=2.0)
    U, _ = base(rig, "80_12", 10.0, T / fps, fps, 1.0, 0, 1.0, cut=2.0)
    for b in ("neck", "head", "clavL", "clavR", "armL", "armR", "foreL", "foreR", "handL", "handR"):
        L[:, IX[b]] = U[:, IX[b]]

    # Neutral / slightly overhand starting arm poses (avoid supinated palm-up left wrist!)
    L = set_arm(rig, L, "R", 16, 10, 68, 12)
    L = set_arm(rig, L, "L", 18, 28, 60, 14)
    L, hip = seat(rig, L, hip, 0, 0, -0.16)
    L = breathe(L, fps, 3, 1.1)

    # Very gentle torso sway (eliminated heavy left waist bend that caused tunic roll above left hip!)
    shift = np.sin(t / T * 2.0 * np.pi)
    bend(L, "spine", (0, 0, 1), 0.35 * shift)
    bend(L, "chest", (0, 0, 1), -0.25 * shift)

    p = Problem(rig, L, hip, fps, True, mass(rig))
    p.pace(1.5, 1.8, 3.5, rod=2.8, head=2.4, neck=2.4)

    # Feel-the-line lift (4.5-6.6 s, peak at 5.5 s = f=330) + brief hold + damped settling!
    # Waiting beats (0-3.5 s and 6.5-9.5 s) stay calm, heavy, and quiet!
    feel = (
        0.92 * np.exp(-((t - 322) / 18.0) ** 2)
        + 0.42 * np.exp(-((t - 348) / 15.0) ** 2)   # brief hold to feel the line!
        - 0.28 * np.exp(-((t - 384) / 22.0) ** 2)   # damped settling overshoot!
        + 0.12 * np.exp(-((t - 118) / 28.0) ** 2)   # tiny quiet line check in waiting beat
    )
    feel = feel / max(feel.max(), 1e-6)  # peak = 1.0 around t = 5.45 s

    # Rod orientation & position:
    # Carried 6.5 cm further forward (z=0.232) and 2 cm higher (y=0.355), angled slightly outward (x=-0.112, d0_x=0.165)
    # so the rod butt (y=-0.25 m) stays cleanly ABOVE his lap tunic and 6+ cm OUTSIDE and IN FRONT OF the belt pouch!
    d0 = np.array([0.165, 0.350, 0.922])
    d0 = d0 / np.linalg.norm(d0)
    R0 = np.stack([
        Rr.from_rotvec([-np.radians(8.5 * f + 0.45 * np.sin(k / T * 6.0 * np.pi)), 0.0, 0.0]).as_matrix()
        @ frame(d0, (0, 1, -0.4))
        for k, f in enumerate(feel)
    ]) @ ry(180)[None]
    t0 = np.tile(np.array([-0.112, 0.355, 0.232]), (T, 1)) + np.outer(feel, [0.012, 0.075, 0.012])
    p.free("rod", R0, t0 / S, (0.035, 0.035))

    # Grips on the real curved rod shaft:
    # - Right hand (rear, y=0.00 m): closed thumb over forefinger, locked on real shaft centerline!
    # - Left hand (forward, y=+0.185 m): real two-hand spacing, locked on real curved shaft centerline!
    a = get_rod_right_grip(rig, say=True)
    b = get_rod_left_grip(rig, y_pos=0.185, say=True)
    for side, g_ in (("R", a), ("L", b)):
        back_ = J(g_.R.T @ (-g_.t * np.array([1.0, 0.0, 1.0])) / S)
        up_ = J(g_.R.T @ g_.shaft_dir)
        spot_ = J(np.array([0.0, g_.y_pos + g_.t[1], g_.cz_m]) / S)
        sdir_ = J(g_.shaft_dir)
        p.add(1 / 0.0018 ** 2, lambda s, side=side, back_=back_, spot_=spot_: s.at("hand" + side, back_) - s.obj("rod", spot_))
        p.add(1 / 0.028 ** 2, lambda s, side=side, up_=up_, sdir_=sdir_: s.dir("hand" + side, up_) - s.odir("rod", sdir_))

    # Shared 0.9 kg lever load (+2.4 kg lift on forward handL, -1.5 kg counter-press on rear handR)
    p.load("handL", b.tool()[1], 2.4)
    p.load("handR", a.tool()[1], -1.5)

    # Clear trunk, thighs, and forearms from the rod shaft
    p.clear(skinpts(rig, ["hips", "spine", "chest", "thighL", "thighR"], 40, 0.018), grasp.rod(0.015, (0, -0.25, 0), (0, 0.8, 0)), "rod")
    p.clear(skinpts(rig, ["foreL", "foreR"], 20, 0.012), grasp.rod(0.013, (0, -0.25, 0), (0, 0.8, 0)), "rod")

    # FIX #2: Explicit belt-pouch box clearance (measured from farmer_mesh.npz wear_part 'purse' in hips frame:
    # center=(-0.1653, +0.0435, +0.1182) m, half=(0.0453, 0.0663, 0.0542) m; padded slightly for cloth thickness).
    pouch_sdf = grasp.box((0.052, 0.072, 0.060), (-0.165, 0.044, 0.118))
    rod_butt_pts = J(np.stack([np.zeros(14), np.linspace(-0.25, 0.08, 14) / S, np.zeros(14)], 1))

    def clear_rod_pouch(s):
        Rr_w, tr_w = s.pose("rod")
        pts_w = tr_w[:, None, :] + jnp.einsum("tab,nb->tna", Rr_w, rod_butt_pts)
        # Transform rod butt points into hips local frame (metres)
        pts_hip_m = jnp.einsum("tba,tnb->tna", s.R[:, 0], pts_w - s.P[:, 0, None]) * S
        d = pouch_sdf(pts_hip_m.reshape(-1, 3)).reshape(T, len(rod_butt_pts))
        return jnp.maximum(0.032 - d, 0.0)   # at least 32 mm outside the padded pouch box (rod radius 15mm + 17mm air!)

    p.add(1 / 0.004 ** 2, clear_rod_pouch)

    # Also keep right hand & right forearm skin points clear of the belt pouch box on hips!
    pts_hand_fore_R = skinpts(rig, ["handR", "foreR"], 24, 0.008)

    def clear_armR_pouch(s):
        pts_w = s.skin(pts_hand_fore_R)
        pts_hip_m = jnp.einsum("tba,tnb->tna", s.R[:, 0], pts_w - s.P[:, 0, None]) * S
        d = pouch_sdf(pts_hip_m.reshape(-1, 3)).reshape(pts_w.shape[:2])
        return jnp.maximum(0.020 - d, 0.0)

    p.add(1 / 0.005 ** 2, clear_armR_pouch)

    # Seat on the jetty boards: keep pelvis calmly level (+3 deg pitch, 0 deg roll!) so the waist NEVER crunches
    # 33 deg at the belt (which previously poked the belt through the left lap and flipped the right-hip pouch!).
    h = hip[:, 1].mean()
    p.add(1 / 0.003 ** 2, lambda s: s.P[:, 0, 1] - h)
    p.add(1 / 0.008 ** 2, lambda s: s.P[:, 0, jnp.array([0, 2])] - J(np.stack([0.004 / S * shift, np.full(T, -0.16 / S)], 1)))
    p.add(1 / 0.040 ** 2, lambda s: s.dir("hips", (0, 1, 0))[:, 2] - J(np.sin(np.radians(3.0))))
    p.add(1 / 0.045 ** 2, lambda s: s.dir("hips", (0, 1, 0))[:, 0])
    J0 = rig.J
    for k, e, ph, wide in (("L", 1, 0.0, 0.100), ("R", -1, 1.9, 0.115)):
        # Subtle lazy leg sway + natural counter-swing against the trunk lift!
        sw = 2.4 * np.sin(t / T * 6.0 * np.pi + ph) + 1.1 * np.sin(t / T * 10.0 * np.pi + 2.0 * ph) - 3.2 * feel
        sd = unit_(J0[IX["foot" + k]] - J0[IX["shin" + k]])
        td = unit_(J0[IX["shin" + k]] - J0[IX["thigh" + k]])
        aim = np.stack([np.full(T, 0.06 * e), np.full(T, -1.0), 0.10 + np.sin(np.radians(sw))], 1)
        aim /= np.linalg.norm(aim, axis=1, keepdims=True)
        p.add(1 / 0.03 ** 2, lambda s, k=k, sd=sd, aim=aim: s.dir("shin" + k, sd) - J(aim))
        p.add(1 / 0.04 ** 2, lambda s, k=k, td=td, e=e, wide=wide: s.dir("thigh" + k, td) - J(unit_([wide * e * 0.55, -0.045, 0.99])))
        p.add(1 / 0.08 ** 2, lambda s, k=k, e=e: s.dir("foot" + k, (0, 0, 1)) - J(np.stack([np.full(T, 0.16 * e), -0.34 + 0.02 * np.sin(t / T * 6.0 * np.pi + e), np.full(T, 0.92)], 1)))

    # Clear legs from jetty plank
    p.clear(skinpts(rig, ["thighL", "thighR", "shinL", "shinR"], 40, 0.006), grasp.box((0.8, 0.03, 1.0), (0, -0.03, -0.92)), None, -0.012)

    # Gaze: eyes on float, calm glance out over the water (7.3-9.0 s)
    fl = np.array([0.25, -0.60, 2.90]) / S
    glance = soften(np.where((t > 440) & (t < 540), 1.0, 0.0), 0.22)[:, None]
    look = fl * (1.0 - glance) + np.array([1.50, 0.55, 3.40]) / S * glance
    gaze(p, lambda s: J(look), 13)

    # FIX #3: Calm heavy slouch in waiting beats (14 deg forward in 0-3.5 s & 6.5-9.5 s),
    # straightening smoothly to ~7.5 deg during the lift! Keep lateral chest tilt near ZERO (no left waist bunching!)
    lean_deg = 14.0 - 6.5 * feel + 0.9 * np.sin(t / T * 6.0 * np.pi)
    p.add(1 / 0.06 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 2] - J(np.sin(np.radians(lean_deg))))
    p.add(1 / 0.045 ** 2, lambda s: s.dir("chest2", (0, 1, 0))[:, 0])
    p.add(1 / 0.055 ** 2, lambda s: s.dir("spine", (0, 1, 0))[:, 0])

    # Clear arms from torso and lap/thighs
    p.apart(skinpts(rig, ["foreL", "handL", "foreR", "handR", "armL", "armR"], 18), 0.02, ("spine", "chest"))
    p.clear(skinpts(rig, ["handR", "handL", "foreR", "foreL"], 22, 0.004), grasp.box((0.32, 0.10, 0.30), (0, 0.10, 0.10)), None, 0.02)

    # FIX #1 (CRITICAL!): Firm neutral-to-overhand orientation for LEFT hand (palm facing inward -X and DOWN -Y,
    # NEVER palm-up +Y!) and comfortable neutral/slightly-overhand RIGHT hand!
    pl_, pr_ = b.palm, a.palm
    over_ = lambda v: J(unit_(np.array(v) - d0 * (np.array(v) @ d0)))
    wl = over_([-0.82, -0.57, 0.0])   # LEFT palm inward & downward (neutral-overhand!)
    wr = over_([+0.92, -0.38, 0.0])   # RIGHT palm inward & slightly down (natural rod hold!)
    p.add(1 / 0.07 ** 2, lambda s: jnp.maximum(0.88 - s.dir("handL", pl_) @ wl, 0.0))
    p.add(1 / 0.06 ** 2, lambda s: jnp.maximum(s.dir("handL", pl_)[:, 1] + 0.12, 0.0))
    p.add(1 / 0.10 ** 2, lambda s: jnp.maximum(0.82 - s.dir("handR", pr_) @ wr, 0.0))

    wrist(p, 35)
    el = lambda s, k, x, y, z: s.P[:, IX["fore" + k]] - J(np.array([x, y, z]) / S)
    # Right elbow comfortable outside right hip/pouch; left elbow soft & forward so left wrist stays straight!
    p.add(1 / 0.055 ** 2, lambda s: el(s, "R", -0.295, 0.40, +0.02))
    p.add(1 / 0.055 ** 2, lambda s: el(s, "L", +0.265, 0.46, +0.16))

    p.follow(arm=0.06, fore=0.05, hand=0.04, clav=0.4, head=0.5, thigh=0.2, shin=0.1, foot=0.1, toe=0.5, hips=1.5, spine=1.1, chest=1.1)
    p.build(support=(J([-0.18, -0.30]), J([0.18, 0.10]), 0.03))
    L, hip = p.solve(2400, 0.02, say=True)

    blend_fingers(L, [a], np.ones((T, 1)))
    blend_fingers(L, [b], np.ones((T, 1)))
    R_rod, tt_rod = thing(p, "rod")
    tip = (tt_rod + R_rod @ (np.array([0.0, 2.5, 0.144]) / S)) * S
    print(f"   rod tip from {tip.min(0).round(2)} to {tip.max(0).round(2)} (solved in {time.time() - t_wall:.1f}s)", flush=True)

    file(rig, job, L, hip, fps, dict(propA=(R_rod, tt_rod)), dict(feel=[330 / fps]), out=out)

    # Quantitative audit of all 3 requested angler fixes!
    _audit_fish(rig, out / f"{rig.name}@{job}.npz", a, b)


def _audit_fish(rig, clip_path: Path, a, b):
    import json
    import metrics
    from rig import FING, FW

    S = rig.scale
    c = np.load(clip_path)
    R, P = c["R"].astype(float), c["P"].astype(float)
    pA_R, pA_t = c["propA_R"].astype(float), c["propA_t"].astype(float) * S
    T = len(R)

    # 1. Left hand palm orientation & every finger distance to REAL curved shaft!
    pl_w = np.einsum("tij,j->ti", R[:, IX["handL"]], b.palm)
    print(f"   handL palm_w mean={np.round(pl_w.mean(0), 2)}  palm_y range=[{pl_w[:,1].min():+.2f}, {pl_w[:,1].max():+.2f}] (<=0 is overhand/neutral!)")
    for side in ("L", "R"):
        bones = ["hand" + side] + [f"{f}{q}{side}" for f in FING for q in (1, 2, 3)]
        ix = [IX[nm] for nm in bones]
        near = FW[:, ix].sum(1) > 0.75
        V0 = rig.skin(R, P, rig.V[near], FW[near], 0) * S
        Vl = (V0 - pA_t[0]) @ pA_R[0]
        u = np.clip((Vl[:, 1] + 0.25) / 0.45, 0.0, 1.0)
        cz = -0.0008 * (1.0 - u) + 0.0034 * u
        rr = 0.0146 * (1.0 - u) + 0.0143 * u
        dist = np.hypot(Vl[:, 0], Vl[:, 2] - cz) - rr
        f_rep = {}
        for fn in FING:
            f_ix = [IX[f"{fn}{q}{side}"] for q in (1, 2, 3)]
            m = FW[near][:, f_ix].sum(1) > 0.5
            f_rep[fn] = round(float(dist[m].min() * 1000.0), 1)
        print(f"   hand{side} finger min dist to real shaft surface (mm, 0=touch, -2=2mm compress): {f_rep}")

    # 2. Belt pouch clearance (exact purse vertices vs rod shaft & handR/foreR!)
    m_npz = np.load(_ROOT / "art" / "build" / "farmer_mesh.npz")
    wV = m_npz["wear_V"].astype(float)
    keys = [str(k) for k in m_npz["wear_keys"]]
    pid = m_npz["wear_pid"]
    p_rel = (wV[pid == keys.index("purse")] - rig.J[IX["hips"]]) * S
    p_c = 0.5 * (p_rel.min(0) + p_rel.max(0))
    p_h = 0.5 * (p_rel.max(0) - p_rel.min(0))
    ys = np.linspace(-0.25, 0.15, 25)
    rod_pts = np.stack([np.zeros_like(ys), ys, np.zeros_like(ys)], 1)
    min_d, worst_t = 1e9, 0.0
    for f in range(T):
        rw = pA_t[f][None] + (pA_R[f] @ rod_pts.T).T
        rl = (rw - P[f, 0] * S) @ R[f, 0]
        q = np.abs(rl - p_c) - p_h
        d = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0) - 0.015
        if d.min() < min_d:
            min_d = float(d.min())
            worst_t = f / 60.0
    print(f"   rod-to-purse min clearance: {min_d*1000:+.1f} mm at t={worst_t:.2f}s (>0 = completely clear!)")

    # 3. Pelvis & trunk forward slouch & lateral lean
    hip_fwd = np.rad2deg(np.arcsin(np.clip(R[:, 0, 2, 1], -1, 1)))
    ch_up = R[:, IX["chest2"], :, 1]
    fwd = np.rad2deg(np.arcsin(np.clip(ch_up[:, 2], -1, 1)))
    lat = np.rad2deg(np.arcsin(np.clip(ch_up[:, 0], -1, 1)))
    print(f"   hips pitch: {hip_fwd.min():+.1f} to {hip_fwd.max():+.1f} deg | chest2 forward lean: {fwd.min():.1f} to {fwd.max():.1f} deg | lateral (+left): {lat.min():+.1f} to {lat.max():+.1f} deg")
    print(json.dumps(metrics.evaluate_clip("farmer", "fish", clip_path.parent), indent=2))


if __name__ == "__main__":
    fish(Rig("farmer"), "fish", out=OUT_NEON)

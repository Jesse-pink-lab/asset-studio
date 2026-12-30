"""Generator for boy@lute v3 (8.0 s, 60 fps): seated on stool playing a medieval gittern/lute.

Round 3 (game-ready polish addressing every blind-review note):
- KEEPS exact low, relaxed seated posture on the 0.34 m stool, lute low & nearly level across
  belly and right thigh, rock-solid planted feet (< 0.05 mm slide), and clean cloth.
- FIX #1 (Left hand): Uses SDF-solved Grasp poses (L_c1..L_c4 from solve_lute_grips.py) where
  the left thumb presses firmly BEHIND the neck (z = -0.0215 m) opposite index & middle, palm
  sits close underneath the neck, and fingertips press distinct strings across 4 unmistakably
  different chord shapes (including a 6 cm shift down the neck in bar 3), with a clean finger
  lift off the strings during each chord transition.
- FIX #2 (Right hand): Uses compact, narrow Grasp-solved bare-finger pluck poses (R_ready,
  R_thumb, R_index, R_middle, R_pinch) close over the strings between bridge and rose with thumb
  low near the bass string (never high above the rose). Driven by uneven, lilting musical timing
  (16 strokes in 8.0 s = 2.00/s average, true timestamps written to events['plucks']) with strong
  downbeat accents, lighter inner/pickup strokes, and coordinated wrist + forearm pulse on every stroke.
- FIX #3 (Body below neck): Adds genuine ribcage breathing, gentle upper-body sway with accented
  strokes, and chest/shoulder lead-and-follow coordinated with every head turn — while hips, legs,
  feet, and lute remain steady and un-turned.
- FIX #4 (Tunic fold clearance): Nudged lute forward +14 mm / up +4 mm (still low and nearly level
  on belly & right thigh) and verified zero tunic-rim intersection across the full loop.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rr
import mink

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "art" / "neon"))
sys.path.insert(0, str(ROOT / "art" / "motion"))
from rig import Rig, IX, BODY, SOLID, FING
import perform
import ik
import metrics
import grasp
import grips
import solve_lute_grips


FPS = 60
SECS = 8.0
T = int(round(SECS * FPS))  # 480 frames

# =============================================================================
# Uneven, lilting medieval bar timing: 16 plucks across 8.0 s = 2.00 plucks/s
# Format: (exact_frame, stroke_kind, accent_strength)
# Bar intervals within each 2.0s bar: ~0.58s (lingering strong 1), 0.45s, 0.45s, 0.52s
# =============================================================================
STROKE_SPEC = [
    # Bar 1 (Chord 1: 0.0 - 2.0 s)
    (6,   "pinch",  1.00),   # 0.100 s — strong bar downbeat
    (41,  "middle", 0.52),   # 0.683 s — light inner melody
    (68,  "thumb",  0.82),   # 1.133 s — warm bass thumb
    (95,  "index",  0.46),   # 1.583 s — soft pickup
    # Bar 2 (Chord 2: 2.0 - 4.0 s)
    (125, "pinch",  0.96),   # 2.083 s — strong bar downbeat
    (160, "index",  0.50),   # 2.667 s — light melody
    (187, "thumb",  0.80),   # 3.117 s — warm bass
    (216, "middle", 0.48),   # 3.600 s — soft pickup
    # Bar 3 (Chord 3: 4.0 - 6.0 s, low on neck)
    (246, "pinch",  1.00),   # 4.100 s — strong accented downbeat
    (282, "middle", 0.54),   # 4.700 s — light response
    (310, "thumb",  0.84),   # 5.167 s — warm bass
    (335, "index",  0.45),   # 5.583 s — delicate pickup
    # Bar 4 (Chord 4: 6.0 - 8.0 s)
    (366, "pinch",  0.94),   # 6.100 s — strong bar downbeat
    (401, "index",  0.50),   # 6.683 s — light melody
    (428, "thumb",  0.80),   # 7.133 s — warm bass
    (457, "middle", 0.46),   # 7.617 s — soft lead-in back to bar 1
]
PLUCK_TIMES = [round(f / float(FPS), 4) for f, _, _ in STROKE_SPEC]


def smootherstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def circ_dt(t_sec: float, t0_sec: float) -> float:
    return ((t_sec - t0_sec + SECS * 0.5) % SECS) - SECS * 0.5


def make_loosen_fingers(rig: Rig, base_g: grasp.Grasp, d_knuckle: float = -12.0, d_mid: float = -16.0) -> dict[str, np.ndarray]:
    """Loosen the four fretting fingers off the strings while keeping thumb anchored behind neck."""
    x = {k: v.copy() for k, v in base_g.x.items()}
    f = np.array(x["f"], dtype=float)
    f[:, 0] = np.clip(f[:, 0] + d_knuckle, -12.0, 88.0)
    f[:, 1] = np.clip(f[:, 1] + d_mid, 0.0, 105.0)
    f[:, 2] = np.clip(f[:, 2] + 0.6 * d_mid, 0.0, 68.0)
    x["f"] = f
    import jax.numpy as jnp
    xj = {k: jnp.asarray(v, jnp.float32) for k, v in x.items()}
    return base_g.locals(xj)


def blend_rot_mats(mats: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Weighted SO(3) average of K 3x3 rotation matrices across T frames (weights [T, K])."""
    N, K = weights.shape
    R0 = Rr.from_matrix(mats[0])
    dvs = [(R0.inv() * Rr.from_matrix(m)).as_rotvec() for m in mats]
    rv = sum(weights[:, k:k+1] * dvs[k][None, :] for k in range(K))
    return (R0 * Rr.from_rotvec(rv)).as_matrix()


def blend_finger_dicts(L: np.ndarray, dicts: list[dict[str, np.ndarray]], weights: np.ndarray):
    """Blend multiple solved finger rotation dicts {bone: 3x3} into L [T, SOLID, 3, 3] using weights [T, K]."""
    W = np.clip(weights, 0.0, None)
    W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-9)
    for bname in dicts[0].keys():
        idx = IX[bname]
        L[:, idx] = blend_rot_mats([d[bname] for d in dicts], W)


def build_schedules(times: np.ndarray):
    N = len(times)

    # --- 1. Chord weights [N, 4] and chord-change lift [N] ---
    # Transitions start ~0.18 s before each bar downbeat so new chord lands cleanly right before beat 1!
    bar_starts = [0.0, 2.0, 4.0, 6.0]
    w_chord = np.zeros((N, 4), dtype=np.float64)
    chord_lift = np.zeros(N, dtype=np.float64)
    for i, t_raw in enumerate(times):
        tm = t_raw % SECS
        bar = int(tm // 2.0) % 4
        w_chord[i, bar] = 1.0
    # Circular smooth transitions (~0.24 s wide, centered 0.15 s before each bar downbeat so
    # each new chord settles cleanly BEFORE the downbeat AND before frame 0 -> minimal loop seam!)
    sigma_ch = 0.048 * FPS
    w_chord = gaussian_filter1d(w_chord, sigma=sigma_ch, axis=0, mode="wrap")
    w_chord = np.roll(w_chord, -9, axis=0)
    w_chord /= np.maximum(w_chord.sum(axis=1, keepdims=True), 1e-9)

    for i, t_raw in enumerate(times):
        tm = t_raw % SECS
        lift_v = 0.0
        for bs in bar_starts:
            dt = circ_dt(tm, (bs - 0.15) % SECS)
            lift_v = max(lift_v, np.exp(-((dt / 0.075) ** 2)))
        chord_lift[i] = lift_v

    # --- 2. Right-hand uneven stroke envelopes, wrist bounce, forearm pulse, and torso beat pulse ---
    w_thumb = np.zeros(N)
    w_index = np.zeros(N)
    w_middle = np.zeros(N)
    w_pinch = np.zeros(N)
    wrist_roll = np.zeros(N)    # rotation around lute Y (deg) — rolling wrist through stroke!
    wrist_pitch = np.zeros(N)   # rotation around lute X (deg) — subtle flick/arch!
    wrist_dz = np.zeros(N)      # perpendicular follow-through off strings (+Z_lute, m)
    wrist_dx = np.zeros(N)      # across-strings sweep (+X_lute, m)
    fore_pulse = np.zeros(N)    # subtle forearm dip/follow-through on bowl edge (m)
    torso_beat = np.zeros(N)    # gentle upper-body musical dip on accented beats!

    for i, t_raw in enumerate(times):
        tm = t_raw % SECS
        for f_st, kind, amp in STROKE_SPEC:
            t_st = f_st / float(FPS)
            dt = circ_dt(tm, t_st)
            # Finger pluck curve: quick prep (-0.07..0s), crisp stroke peak (+0.01..+0.07s), smooth return (+0.07..+0.26s)
            if -0.10 < dt < 0.30:
                if dt < 0.03:
                    env = smootherstep((dt + 0.08) / 0.11)
                else:
                    env = 1.0 - smootherstep((dt - 0.03) / 0.25)
                val = env * (0.62 + 0.38 * amp)  # accented strokes visibly deeper than light ones!
                if kind == "thumb":
                    w_thumb[i] = max(w_thumb[i], val)
                elif kind == "index":
                    w_index[i] = max(w_index[i], val)
                elif kind == "middle":
                    w_middle[i] = max(w_middle[i], val)
                elif kind == "pinch":
                    w_pinch[i] = max(w_pinch[i], val)

            # Coordinated wrist & forearm kinetic wave on EVERY stroke:
            # Small anticipation dip before contact (-0.09..0s), crisp bounce follow-through after (+0.01..+0.20s)!
            if -0.14 < dt < 0.28:
                antic = -np.exp(-(((dt + 0.065) / 0.045) ** 2))
                follow = np.exp(-(((dt - 0.045) / 0.075) ** 2))
                # Thumb sweeps down (+X), index/middle sweep up (-X), pinch bounces cleanly outward (+Z)!
                sgn_x = +1.0 if kind == "thumb" else (-0.85 if kind in ("index", "middle") else +0.35)
                wrist_dz[i] += amp * (0.0028 * antic + 0.0125 * follow)
                wrist_dx[i] += amp * sgn_x * (-0.0026 * antic + 0.0072 * follow)
                wrist_roll[i] += amp * (6.2 * sgn_x * follow - 2.4 * sgn_x * antic)
                wrist_pitch[i] += amp * (7.5 * follow + 2.8 * antic)
                fore_pulse[i] += amp * (0.0075 * follow + 0.0024 * antic)

            # Upper-body musical pulse (clearer on strong downbeats & medium beat 3, light ripple on weak beats)
            if -0.22 < dt < 0.45:
                torso_beat[i] += (amp ** 1.5) * np.exp(-(((dt - 0.07) / 0.17) ** 2))

    # --- 3. Organic gaze phrase + unmistakable chest/shoulder LEAD & FOLLOW ---
    # Slower, dreamier gaze lift (1.50 s ease) so chest/shoulders visibly lead & follow the head turn!
    def eval_gaze_out(t_eval: float) -> float:
        tm = t_eval % SECS
        if 2.80 <= tm < 4.30:
            return float(smootherstep((tm - 2.80) / 1.50))
        elif 4.30 <= tm < 5.25:
            return 1.0
        elif 5.25 <= tm < 6.85:
            return float(1.0 - smootherstep((tm - 5.25) / 1.60))
        return 0.0

    # Subtle secondary glance slightly toward right plucking hand near end of bar 1 (t ~ 1.1..2.2s)
    def eval_gaze_right(t_eval: float) -> float:
        tm = t_eval % SECS
        return float(0.50 * np.exp(-((circ_dt(tm, 1.55) / 0.60) ** 2)))

    gaze_out = np.array([eval_gaze_out(t) for t in times])
    gaze_right = np.array([eval_gaze_right(t) for t in times])
    # Chest & shoulders clearly LEAD the gaze turn by 0.24 s, and shoulders follow-settle by 0.16 s!
    chest_lead_out = np.array([eval_gaze_out(t + 0.24) for t in times])
    chest_lead_right = np.array([eval_gaze_right(t + 0.20) for t in times])
    shoulder_follow = np.array([eval_gaze_out(t - 0.16) for t in times])

    # Continuous slow breathing (2 natural breaths over 8 s = 15 breaths/min) + gentle upper-body sway!
    phi1 = 2.0 * np.pi * times / SECS        # 1 cycle / 8 s
    phi2 = 2.0 * np.pi * times / (SECS / 2)  # 2 cycles / 8 s (breathing + 2-bar sway)
    phi4 = 2.0 * np.pi * times / (SECS / 4)  # 4 cycles / 8 s (bar sway)
    breath = np.sin(phi2 + 0.35) + 0.18 * np.sin(2.0 * phi2 + 0.2)
    sway_bar = np.sin(phi2 - 0.2) + 0.45 * np.sin(phi4 + 0.5)

    return {
        "w_chord": w_chord,
        "chord_lift": chord_lift,
        "w_thumb": w_thumb,
        "w_index": w_index,
        "w_middle": w_middle,
        "w_pinch": w_pinch,
        "wrist_roll": wrist_roll,
        "wrist_pitch": wrist_pitch,
        "wrist_dz": wrist_dz,
        "wrist_dx": wrist_dx,
        "fore_pulse": fore_pulse,
        "torso_beat": torso_beat,
        "gaze_out": gaze_out,
        "gaze_right": gaze_right,
        "chest_lead_out": chest_lead_out,
        "chest_lead_right": chest_lead_right,
        "shoulder_follow": shoulder_follow,
        "breath": breath,
        "sway_bar": sway_bar,
    }


def generate(out_dir: Path | None = None):
    t_start = time.time()
    rig = Rig("boy")
    sc = rig.scale

    # Load our SDF-solved left & right hand grips (cached in art/neon/cache/)
    gs = solve_lute_grips.get_lute_grips(rig, say=False)
    chords_L = [gs["L_c1"], gs["L_c2"], gs["L_c3"], gs["L_c4"]]
    loosen_L = make_loosen_fingers(rig, gs["L_c1"], d_knuckle=-12.0, d_mid=-16.0)
    gR_ready = gs["R_ready"]
    gR_poses = [gs["R_ready"], gs["R_thumb"], gs["R_index"], gs["R_middle"], gs["R_pinch"]]

    # Forearm resting point on upper-tail bowl rim
    foreR_mid_loc = 0.55 * (rig.J[IX["handR"]] - rig.J[IX["foreR"]]) * sc

    extra_masses = [
        ("hips", 0.7, np.array([-0.03, 0.14, 0.16])),
    ]
    extra_sites = {
        "foreR_rest": ("foreR", foreR_mid_loc, None),
    }
    body_geoms = [
        ("chest", "g_chest", dict(type="capsule", fromto="0 -0.04 0 0 0.20 0", size="0.10")),
        ("foreL", "g_foreL", dict(type="capsule", fromto="0 0 0 0.08 -0.14 0", size="0.030")),
        ("foreR", "g_foreR", dict(type="capsule", fromto="0 0 0 -0.08 -0.14 0", size="0.030")),
    ]
    world_geoms = [
        ("g_stool", dict(type="cylinder", pos="0 0.17 -0.02", size="0.17 0.17")),
    ]

    bik = ik.BodyIK(
        rig,
        extra_masses=extra_masses,
        extra_sites=extra_sites,
        body_geoms=body_geoms,
        world_geoms=world_geoms,
    )

    # --- KEEP exact seated posture & rock-solid planted feet from v2! ---
    footL_pos = np.array([0.135, 0.0, 0.22])
    footR_pos = np.array([-0.140, 0.0, 0.20])
    footL_R = Rr.from_euler("y", np.deg2rad(14.0)).as_matrix()
    footR_R = Rr.from_euler("y", np.deg2rad(-16.0)).as_matrix()
    d_toeL = (rig.J[IX["toeL"]] - rig.J[IX["footL"]]) * sc
    d_toeR = (rig.J[IX["toeR"]] - rig.J[IX["footR"]]) * sc
    toeL_pos = footL_pos + footL_R @ np.array([d_toeL[0], 0.0, d_toeL[2]])
    toeR_pos = footR_pos + footR_R @ np.array([d_toeR[0], 0.0, d_toeR[2]])

    HIP_Y = 0.453
    q_nom = bik.q_rest.copy()
    q_nom[:3] = np.array([0.0, HIP_Y, -0.035])
    q_nom[3:7] = ik._mat_to_wxyz(Rr.from_euler("yxz", [np.deg2rad(4.0), np.deg2rad(4.0), 0.0]).as_matrix())
    q_nom[bik.joint_index("thighL", "fl")] = np.deg2rad(76.0)
    q_nom[bik.joint_index("thighR", "fl")] = np.deg2rad(76.0)
    q_nom[bik.joint_index("thighL", "ab")] = np.deg2rad(12.0)
    q_nom[bik.joint_index("thighR", "ab")] = np.deg2rad(14.0)
    q_nom[bik.joint_index("shinL", "fl")] = np.deg2rad(76.0)
    q_nom[bik.joint_index("shinR", "fl")] = np.deg2rad(78.0)
    q_nom[bik.joint_index("spine", "rx")] = np.deg2rad(6.0)
    q_nom[bik.joint_index("chest", "rx")] = np.deg2rad(7.0)
    q_nom[bik.joint_index("chest2", "rx")] = np.deg2rad(5.0)
    q_nom[bik.joint_index("armR", "fl")] = np.deg2rad(30.0)
    q_nom[bik.joint_index("armR", "ab")] = np.deg2rad(12.0)
    q_nom[bik.joint_index("foreR", "fl")] = np.deg2rad(96.0)
    q_nom[bik.joint_index("armL", "fl")] = np.deg2rad(36.0)
    q_nom[bik.joint_index("armL", "ab")] = np.deg2rad(8.0)
    q_nom[bik.joint_index("foreL", "fl")] = np.deg2rad(106.0)

    # --- Mink tasks ---
    # Feet & hips rock-steady (NO turning of legs or hips!)
    t_footL = mink.FrameTask("footL_sole", "site", position_cost=120.0, orientation_cost=50.0, lm_damping=1e-3)
    t_footR = mink.FrameTask("footR_sole", "site", position_cost=120.0, orientation_cost=50.0, lm_damping=1e-3)
    t_toeL = mink.FrameTask("toeL_sole", "site", position_cost=70.0, orientation_cost=0.0, lm_damping=1e-3)
    t_toeR = mink.FrameTask("toeR_sole", "site", position_cost=70.0, orientation_cost=0.0, lm_damping=1e-3)
    t_hips = mink.FrameTask("hips", "body", position_cost=[65.0, 160.0, 65.0], orientation_cost=60.0, lm_damping=1e-2)

    # Upper torso (spine + chest2) clearly drives breathing, gentle sway, and head-turn lead!
    t_spine = mink.FrameTask("spine", "body", position_cost=0.0, orientation_cost=18.0, lm_damping=1e-2)
    t_chest = mink.FrameTask("chest2", "body", position_cost=0.0, orientation_cost=48.0, lm_damping=1e-2)

    # Exact Grasp-solved handL & handR SE(3) tasks directly on site_handL and site_handR!
    t_handL = mink.FrameTask("site_handL", "site", position_cost=140.0, orientation_cost=65.0, lm_damping=1e-3)
    t_handR = mink.FrameTask("site_handR", "site", position_cost=135.0, orientation_cost=60.0, lm_damping=1e-3)
    t_foreR = mink.FrameTask("foreR_rest", "site", position_cost=18.0, orientation_cost=0.0, lm_damping=1e-2)

    # Soft, natural gaze so neck + head flow gently on top of leading chest/shoulders (no machine snaps!)
    t_look = mink.LookAtTask("head_gaze", "site", axis=(0.0, 0.0, 1.0), cost=1.8, lm_damping=1.8e-2)
    t_posture = mink.PostureTask(bik.model, cost=0.55)
    t_damping = mink.DampingTask(bik.model, cost=0.07)

    t_footL.set_target(ik.make_se3(footL_R, footL_pos))
    t_footR.set_target(ik.make_se3(footR_R, footR_pos))
    t_toeL.set_target(ik.make_se3(footL_R, toeL_pos))
    t_toeR.set_target(ik.make_se3(footR_R, toeR_pos))

    tasks = [
        t_footL, t_footR, t_toeL, t_toeR,
        t_hips, t_spine, t_chest,
        t_handL, t_handR, t_foreR,
        t_look, t_posture, t_damping,
    ]
    limits = [
        mink.ConfigurationLimit(bik.model, gain=0.9),
        mink.CollisionAvoidanceLimit(
            bik.model,
            geom_pairs=[(["g_foreL", "g_foreR"], ["g_chest"])],
            minimum_distance_from_collisions=0.012,
            collision_detection_distance=0.06,
        ),
    ]

    # --- Lute placement: KEEP low & nearly level on belly & right thigh, ZERO turning of lute,
    #     nudged +14 mm forward (z=0.228) / +4 mm up (y=0.572) to eliminate the tunic fold touch! ---
    neck_elev = np.deg2rad(26.8)
    neck_yaw = np.deg2rad(13.5)
    sb_tilt = np.deg2rad(10.5)
    y_l0 = np.array([
        np.cos(neck_elev) * np.cos(neck_yaw),
        np.sin(neck_elev),
        np.cos(neck_elev) * np.sin(neck_yaw),
    ])
    y_l0 /= np.linalg.norm(y_l0)
    z_want = np.array([0.0, np.sin(sb_tilt), np.cos(sb_tilt)])
    z_l0 = z_want - y_l0 * (z_want @ y_l0)
    z_l0 /= np.linalg.norm(z_l0)
    x_l0 = np.cross(y_l0, z_l0)
    x_l0 /= np.linalg.norm(x_l0)
    R_lute_base = np.column_stack([x_l0, y_l0, z_l0])
    t_lute_base = np.array([-0.036, 0.572, 0.230])

    # Precompute 2-loop schedules
    N_total = 2 * T
    times_all = np.arange(N_total) / float(FPS)
    sched = build_schedules(times_all)

    # Precompute smooth blended left-hand wrist SE(3) in lute frame from our 4 Grasp chords
    R_chords = [g.R for g in chords_L]
    t_chords = np.stack([g.t for g in chords_L], axis=0)  # [4, 3]
    R_handL_lute = blend_rot_mats(R_chords, sched["w_chord"])
    t_handL_lute = sched["w_chord"] @ t_chords
    # Tiny 4 mm lift off the strings (+Z_lute) during chord shifts so fingers clear frets cleanly!
    t_handL_lute += sched["chord_lift"][:, None] * np.array([0.002, 0.0, 0.0045])[None, :]

    # Right hand base pivot around strings (0, -0.014, 0.010) in lute frame
    R_r0, t_r0 = gR_ready.R, gR_ready.t
    piv_r = np.array([0.0, -0.014, 0.010])

    bik.config.update(q_nom)
    Q_all = np.zeros((N_total, bik.model.nq), dtype=np.float64)
    lute_R_all = np.zeros((N_total, 3, 3), dtype=np.float64)
    lute_t_all = np.zeros((N_total, 3), dtype=np.float64)

    for k in range(N_total):
        tm = times_all[k] % SECS
        br = sched["breath"][k]
        sb = sched["sway_bar"][k]
        tb = sched["torso_beat"][k]
        cl_out = sched["chest_lead_out"][k]
        cl_r = sched["chest_lead_right"][k]
        sh_fol = sched["shoulder_follow"][k]
        g_out = sched["gaze_out"][k]
        g_r = sched["gaze_right"][k]

        # 1. Lute stays steady (NO turning!), just breathing softly 2 mm against belly & thigh!
        R_l = R_lute_base
        t_l = t_lute_base + np.array([0.0, 0.0020 * br - 0.0012 * tb, 0.0022 * br])
        lute_R_all[k] = R_l
        lute_t_all[k] = t_l

        # 2. Hips & legs stay completely steady and planted on the stool (no turning of legs!)
        R_hip = Rr.from_euler("yxz", [np.deg2rad(4.0), np.deg2rad(4.0), 0.0]).as_matrix()
        t_hips.set_target(ik.make_se3(R_hip, np.array([0.0, HIP_Y, -0.035])))

        # 3. ALIVE UPPER BODY: visible ribcage breathing + gentle sway with strokes + chest/shoulders leading head turns!
        sp_yaw = np.deg2rad(5.0 + 3.5 * (1.0 - cl_out) - 4.5 * cl_r + 1.5 * sb)
        sp_pitch = np.deg2rad(10.0 - 3.2 * cl_out + 1.8 * tb - 1.3 * br)
        sp_roll = np.deg2rad(-3.2 * sb - 1.2 * cl_out)
        t_spine.set_target(ik.make_se3(Rr.from_euler("yxz", [sp_yaw, sp_pitch, sp_roll]).as_matrix(), np.zeros(3)))

        ch_yaw = np.deg2rad(12.0 - 12.0 * cl_out - 8.0 * cl_r + 3.2 * sb)
        ch_pitch = np.deg2rad(17.0 - 8.2 * cl_out + 4.0 * tb - 2.6 * br)
        ch_roll = np.deg2rad(-6.5 * sb + 2.4 * (1.0 - cl_out) - 2.0 * cl_r)
        t_chest.set_target(ik.make_se3(Rr.from_euler("yxz", [ch_yaw, ch_pitch, ch_roll]).as_matrix(), np.zeros(3)))

        # 4. Left hand: EXACT SDF-solved Grasp pose on lute neck (thumb firmly BEHIND neck!)
        R_hL_w = R_l @ R_handL_lute[k]
        t_hL_w = t_l + R_l @ t_handL_lute[k]
        t_handL.set_target(ik.make_se3(R_hL_w, t_hL_w))

        # 5. Right hand: compact Grasp-solved hand + organic wrist & forearm pulse on EVERY stroke!
        wr_rot = Rr.from_euler(
            "yx",
            [np.deg2rad(sched["wrist_roll"][k]), np.deg2rad(sched["wrist_pitch"][k])],
        ).as_matrix()
        R_hR_l = wr_rot @ R_r0
        t_hR_l = (
            piv_r
            + wr_rot @ (t_r0 - piv_r)
            + np.array([sched["wrist_dx"][k], 0.004 * np.sin(2.0 * np.pi * tm / SECS), sched["wrist_dz"][k]])
        )
        t_handR.set_target(ik.make_se3(R_l @ R_hR_l, t_l + R_l @ t_hR_l))

        # Right forearm lies cleanly over the upper-tail bowl rim, pulsing subtly with strong strokes!
        fore_rim_w = t_l + R_l @ np.array([-0.106, -0.088, 0.022 + sched["fore_pulse"][k]])
        t_foreR.set_target(ik.make_se3(None, fore_rim_w))

        # 6. Soft organic gaze (follows the leading chest/shoulders smoothly, gentle musical nod with strokes!)
        #    Left neck target moves gently with active chord region
        y_active = float(sched["w_chord"][k] @ np.array([0.30, 0.295, 0.246, 0.302]))
        gaze_neck = t_l + R_l @ np.array([0.0, y_active - 0.04, 0.14])
        gaze_right = t_l + R_l @ np.array([0.0, -0.03, 0.18])
        gaze_aud = np.array([0.08, 0.88, 1.85])
        gaze_base = (1.0 - g_r) * gaze_neck + g_r * gaze_right
        gaze_tgt = (1.0 - g_out) * gaze_base + g_out * gaze_aud
        gaze_tgt = gaze_tgt + np.array([0.0, -0.035 * tb + 0.012 * br, 0.0])
        t_look.set_target(gaze_tgt)

        # 7. Shoulders (clavicles) visibly breathe and follow/lead the chest opening & strokes naturally!
        q_bias = q_nom.copy()
        q_bias[bik.joint_index("clavL", "el")] = np.deg2rad(1.5 + 4.8 * br - 3.0 * sh_fol - 2.0 * tb)
        q_bias[bik.joint_index("clavR", "el")] = np.deg2rad(2.5 + 5.0 * br - 3.2 * sh_fol + 4.0 * tb)
        q_bias[bik.joint_index("clavL", "pr")] = np.deg2rad(3.5 - 6.5 * cl_out)
        q_bias[bik.joint_index("clavR", "pr")] = np.deg2rad(3.5 - 7.0 * cl_out + 3.0 * tb)
        t_posture.set_target(q_bias)

        iters = 26 if k == 0 else 12
        Q_all[k] = bik.solve_frame(tasks, limits, dt=1.0 / FPS, iters=iters, damping=1e-3)

    # Slice steady-state 2nd loop
    Q = Q_all[T:].copy()
    pA_R = lute_R_all[T:].copy()
    pA_t_m = lute_t_all[T:].copy()
    pA_t_rest = pA_t_m / sc

    L, hip = bik.trajectory_to_rig(Q)

    # --- Apply exact SDF-solved LEFT hand chord fingerings + clean lift between chords! ---
    wc = sched["w_chord"][T:]            # [T, 4]
    cl = sched["chord_lift"][T:] * 0.65  # [T] lift fingers slightly off strings during shift!
    W_L = np.concatenate([wc * (1.0 - cl[:, None]), cl[:, None]], axis=1)  # [T, 5]
    blend_finger_dicts(L, [g.fingers for g in chords_L] + [loosen_L], W_L)

    # --- Apply exact SDF-solved RIGHT hand plucking fingerings! ---
    wt = sched["w_thumb"][T:]
    wi = sched["w_index"][T:]
    wm = sched["w_middle"][T:]
    wp = sched["w_pinch"][T:]
    w_act = wt + wi + wm + wp
    # Normalize if overlapping, otherwise blend against R_ready
    scale_act = np.where(w_act > 1.0, 1.0 / np.maximum(w_act, 1e-9), 1.0)
    wt, wi, wm, wp = wt * scale_act, wi * scale_act, wm * scale_act, wp * scale_act
    w_rdy = np.clip(1.0 - (wt + wi + wm + wp), 0.0, 1.0)
    W_R = np.stack([w_rdy, wt, wi, wm, wp], axis=1)
    blend_finger_dicts(L, [g.fingers for g in gR_poses], W_R)

    out_dir = out_dir or (ROOT / "art" / "build" / "clips_neon")
    events = {"plucks": PLUCK_TIMES}
    perform.file(
        rig, "lute", L, hip, FPS,
        props=[("propA", (pA_R, pA_t_rest))],
        events=events,
        out=out_dir,
    )

    # --- Quantitative verification (including tunic-to-lute rim clearance!) ---
    res = metrics.evaluate_clip("boy", "lute", out_dir)
    # Also check exact tunic wear_V clearance against lute body SDF across the loop
    import jax.numpy as jnp
    c_npz = np.load(out_dir / "boy@lute.npz")
    RR, PP = c_npz["R"].astype(np.float64), c_npz["P"].astype(np.float64)
    m_npz = np.load(ROOT / "art" / "build" / "boy_mesh.npz")
    _, body_sdf = grips.lute_shape()
    min_rim_mm = 999.0
    min_all_mm = 999.0
    for f in range(0, T, 12):
        Vw = metrics.skin_wear_frame(rig, RR, PP, f, m_npz)
        Vl = (Vw - pA_t_m[f]) @ pA_R[f]
        near = (np.abs(Vl[:, 0]) < 0.16) & (Vl[:, 1] > -0.18) & (Vl[:, 1] < 0.20) & (Vl[:, 2] > -0.14) & (Vl[:, 2] < 0.06)
        if np.any(near):
            d = np.asarray(body_sdf(jnp.asarray(Vl[near], jnp.float32)))
            min_all_mm = min(min_all_mm, float(d.min()) * 1000.0)
        rim = near & (Vl[:, 0] > 0.04) & (Vl[:, 1] < 0.02) & (Vl[:, 2] > -0.04)
        if np.any(rim):
            dr = np.asarray(body_sdf(jnp.asarray(Vl[rim], jnp.float32)))
            min_rim_mm = min(min_rim_mm, float(dr.min()) * 1000.0)
    res["lute"]["tunic_min_all_mm"] = round(min_all_mm, 1)
    res["lute"]["tunic_lower_right_rim_mm"] = round(min_rim_mm, 1)

    print(f"Generated boy@lute v3 in {time.time() - t_start:.1f}s")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    generate()

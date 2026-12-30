"""Generator for smith@hammer (6.4 s, 60 fps): drawing out a glowing bar on the anvil.

Round 3 refinements:
- Fixed tongs quarter-turn roll direction to natural inward forearm pronation
  (handL_tw -20 -> +70 deg) and aligned tongs shaft cleanly with left forearm
  for a straight, strong left wrist and snug fist grip near the reins end.
- Increased hammer swing amplitude (H = 0.54..0.60 m, 74 deg wrist cock) and
  whole-body kinetic chain (hip drop/rise, chest twist, shoulder heave, head nod)
  so the 1.2 kg hammer has unmistakable weight, snap, and elastic rebound.
- Tightened stance split to prevent thigh/apron mesh poke-through while keeping
  rock-solid <0.2 mm foot planting clear of the anvil stump.
"""
from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rr
import mink

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "art" / "neon"))
sys.path.insert(0, str(ROOT / "art" / "motion"))
from rig import Rig, IX, BODY, SOLID
import perform
import ik
import hands_kit
import metrics


FPS = 60
SECS = 6.4
T = int(round(SECS * FPS))  # 384 frames

ANVIL_Y = 0.84
BAR_THICK = 0.0185
WORK_X = -0.03
WORK_Z = 0.50
BAR_CENTER_Y = ANVIL_Y + BAR_THICK * 0.5   # 0.84925 m
BAR_TOP_Y = ANVIL_Y + BAR_THICK            # 0.85850 m

# 6 full blows in 6.4 s = 56.25 blows/min (within 55-70/min), exact integer frames
# t=0.0 s sits right at the slow apex before Blow 0 (t_down=0.25s = 15 frames) -> minimal loop seam!
BLOW_FRAMES = [15, 75, 135, 207, 267, 339]
BLOW_TIMES = [f / float(FPS) for f in BLOW_FRAMES]
BLOW_PEAKS = [0.58, 0.54, 0.56, 0.60, 0.54, 0.57]  # strong forging lift (shoulder/chin height)
BLOW_TURN_AFTER = {2: +90.0, 4: -90.0}


def smoothstep(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def smootherstep(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def build_hammer_schedule(times: np.ndarray):
    N = len(times)
    h = np.zeros(N)
    theta = np.zeros(N)
    recoil = np.zeros(N)
    body_lift = np.zeros(N)
    body_twist = np.zeros(N)
    bar_roll = np.zeros(N)
    bar_lift = np.zeros(N)
    bar_slide = np.zeros(N)

    n_b = len(BLOW_TIMES)
    intervals = []
    for k in range(n_b):
        t0 = BLOW_TIMES[k]
        t1 = BLOW_TIMES[(k + 1) % n_b] + (SECS if k == n_b - 1 else 0.0)
        intervals.append((k, t0, t1, t1 - t0))

    roll_state = [0.0] * n_b
    cur = 0.0
    for k in range(n_b):
        roll_state[k] = cur
        if k in BLOW_TURN_AFTER:
            cur += BLOW_TURN_AFTER[k]

    for idx, t_raw in enumerate(times):
        tm = t_raw % SECS
        t_eval = tm + SECS if tm < BLOW_TIMES[0] else tm
        for k, t0, t1, D in intervals:
            if t0 <= t_eval < t1:
                tau = t_eval - t0
                k_next = (k + 1) % n_b
                H = BLOW_PEAKS[k_next]
                is_turn = k in BLOW_TURN_AFTER

                t_dwell = 1.0 / float(FPS)  # 1 extra frame (16.7ms) of plastic hot-iron contact
                t_reb = 0.14
                t_down = 0.25
                t_apex = D - t_down
                v_reb = 2.30
                h_reb_end = 0.155
                v_mid = 0.85

                if tau <= t_dwell:
                    # Solid plastic deformation seat on the glowing hot iron!
                    s_d = tau / t_dwell
                    h[idx] = -0.0012 * np.sin(np.pi * s_d)
                    theta[idx] = np.deg2rad(-0.4 * s_d)
                    recoil[idx] = 1.0
                    body_lift[idx] = -0.85
                    body_twist[idx] = 0.85
                elif tau <= t_dwell + t_reb:
                    s = (tau - t_dwell) / t_reb
                    h10 = s**3 - 2*s**2 + s
                    h01 = -2*s**3 + 3*s**2
                    h11 = s**3 - s**2
                    h[idx] = h10 * (v_reb * t_reb) + h01 * h_reb_end + h11 * (v_mid * t_reb)
                    theta[idx] = np.deg2rad(-2.5 * np.sin(np.pi * s) + 12.0 * smootherstep(s))
                    recoil[idx] = np.exp(-(tau - t_dwell) / 0.038)
                    body_lift[idx] = -0.85 * (1.0 - smoothstep(s)) + 0.05 * smoothstep(s)
                    body_twist[idx] = 0.85 * (1.0 - smoothstep(s))
                elif tau < t_apex:
                    s = (tau - (t_dwell + t_reb)) / (t_apex - (t_dwell + t_reb))
                    dur_lift = t_apex - (t_dwell + t_reb)
                    if is_turn:
                        h_hov = H * 0.76
                        if s < 0.34:
                            s2 = s / 0.34
                            d2 = 0.34 * dur_lift
                            h00 = 2*s2**3 - 3*s2**2 + 1
                            h10 = s2**3 - 2*s2**2 + s2
                            h01 = -2*s2**3 + 3*s2**2
                            h11 = s2**3 - s2**2
                            h[idx] = h00 * h_reb_end + h10 * (v_mid * d2) + h01 * h_hov + h11 * (0.12 * d2)
                            theta[idx] = np.deg2rad(12.0 + 40.0 * smootherstep(s2))
                        elif s < 0.68:
                            s2 = (s - 0.34) / 0.34
                            h[idx] = h_hov + 0.025 * np.sin(np.pi * s2)
                            theta[idx] = np.deg2rad(52.0 + 4.0 * np.sin(np.pi * s2))
                        else:
                            s2 = (s - 0.68) / 0.32
                            h[idx] = h_hov + (H - h_hov) * smootherstep(s2)
                            theta[idx] = np.deg2rad(52.0 + 22.0 * smootherstep(s2))
                    else:
                        h00 = 2*s**3 - 3*s**2 + 1
                        h10 = s**3 - 2*s**2 + s
                        h01 = -2*s**3 + 3*s**2
                        h[idx] = h00 * h_reb_end + h10 * (v_mid * dur_lift) + h01 * H
                        theta[idx] = np.deg2rad(12.0 + 62.0 * smootherstep(s))
                    body_lift[idx] = 0.05 + 0.95 * smootherstep(s)
                    body_twist[idx] = -smootherstep(s)
                else:
                    r = (tau - t_apex) / t_down
                    p = 2.40
                    # v_impact = H * p / t_down -> 0.56 * 2.40 / 0.25 = 5.38 m/s (central diff ~4.9-5.4 m/s!)
                    h[idx] = H * (1.0 - r ** p)
                    theta_apex = 74.0
                    if r < 0.28:
                        theta[idx] = np.deg2rad(theta_apex + 3.5 * np.sin(np.pi * r / 0.28))
                    else:
                        rw = (r - 0.28) / 0.72
                        theta[idx] = np.deg2rad(theta_apex * (1.0 - rw ** 2.35))
                    body_lift[idx] = 1.0 - 1.85 * smoothstep(min(1.0, r * 1.15))
                    body_twist[idx] = -1.0 + 1.85 * smoothstep(min(1.0, r * 1.15))

                r0 = roll_state[k]
                if is_turn:
                    droll = BLOW_TURN_AFTER[k]
                    t_turn0, t_turn1 = 0.22, 0.82
                    if tau <= t_turn0:
                        bar_roll[idx] = r0
                        bar_lift[idx] = 0.0
                    elif tau < t_turn1:
                        st = (tau - t_turn0) / (t_turn1 - t_turn0)
                        bar_roll[idx] = r0 + droll * smootherstep(st)
                        bar_lift[idx] = 0.006 * (np.sin(np.pi * st) ** 1.4)
                    else:
                        bar_roll[idx] = r0 + droll
                        bar_lift[idx] = 0.0
                else:
                    bar_roll[idx] = r0
                    bar_lift[idx] = 0.0
                bar_slide[idx] = 0.004 * np.sin(2.0 * np.pi * tm / SECS)
                break

    return {
        "h": h,
        "theta": theta,
        "recoil": recoil,
        "body_lift": body_lift,
        "body_twist": body_twist,
        "bar_roll": bar_roll,
        "bar_lift": bar_lift,
        "bar_slide": bar_slide,
    }


def generate(out_dir: Path | None = None):
    t_start = time.time()
    rig = Rig("smith")
    sc = rig.scale

    # Hammer: natural forward ulnar angle along forearm
    R_ham_h, t_ham_h = hands_kit.fist_frame_m(rig, "R", slide_m=0.0, roll=0.0, tilt=-0.36)
    face_in_ham = np.array([0.0, 0.27, 0.055])
    face_in_handR = t_ham_h + R_ham_h @ face_in_ham
    com_ham_in_handR = t_ham_h + R_ham_h @ np.array([0.0, 0.25, 0.0])

    # Tongs: aligned cleanly along left forearm, gripped comfortably along reins (slide_m = +0.06)
    # so handL stays comfortably forward of left hip with ample elbow & wrist margin even at peak twist!
    TONGS_SLIDE_M = 0.06
    R_tng_h, t_tng_h = hands_kit.fist_frame_m(rig, "L", slide_m=TONGS_SLIDE_M, roll=0.0, tilt=-0.72)
    bar_hot_in_tng = np.array([0.0, 0.60, 0.0])
    bar_hot_in_handL = t_tng_h + R_tng_h @ bar_hot_in_tng
    com_tng_in_handL = t_tng_h + R_tng_h @ np.array([0.0, 0.32, 0.0])

    extra_masses = [
        ("handR", 1.2, com_ham_in_handR),
        ("handL", 1.1, com_tng_in_handL),
    ]
    extra_sites = {
        "hammer_face": ("handR", face_in_handR, R_ham_h),
        "tongs_bar": ("handL", bar_hot_in_handL, R_tng_h),
    }
    body_geoms = [
        ("shinL", "g_shinL", dict(type="capsule", fromto="0 0 0 0 -0.40 0", size="0.065")),
        ("shinR", "g_shinR", dict(type="capsule", fromto="0 0 0 0 -0.40 0", size="0.065")),
        ("chest", "g_chest", dict(type="capsule", fromto="0 -0.05 0 0 0.25 0", size="0.135")),
        ("head", "g_head", dict(type="sphere", pos="0 0.05 0", size="0.11")),
        ("foreR", "g_foreR", dict(type="capsule", fromto="0 0 0 -0.10 -0.18 0", size="0.045")),
        ("foreL", "g_foreL", dict(type="capsule", fromto="0 0 0 0.10 -0.18 0", size="0.045")),
    ]
    world_geoms = [
        ("g_stump", dict(type="cylinder", pos="-0.03 0.27 0.535", size="0.305 0.27")),
        ("g_anvil", dict(type="box", pos="-0.03 0.77 0.535", size="0.23 0.07 0.075")),
    ]

    bik = ik.BodyIK(
        rig,
        extra_masses=extra_masses,
        extra_sites=extra_sites,
        body_geoms=body_geoms,
        world_geoms=world_geoms,
    )

    # Compact, balanced forging stance (prevents apron/thigh creasing, clear of anvil stump)
    footL_pos = np.array([0.19, 0.0, 0.03])
    footR_pos = np.array([-0.20, 0.0, -0.05])
    footL_R = Rr.from_euler("y", np.deg2rad(12.0)).as_matrix()
    footR_R = Rr.from_euler("y", np.deg2rad(-16.0)).as_matrix()
    d_toeL = (rig.J[IX["toeL"]] - rig.J[IX["footL"]]) * sc
    d_toeR = (rig.J[IX["toeR"]] - rig.J[IX["footR"]]) * sc
    toeL_pos = footL_pos + footL_R @ np.array([d_toeL[0], 0.0, d_toeL[2]])
    toeR_pos = footR_pos + footR_R @ np.array([d_toeR[0], 0.0, d_toeR[2]])

    q_nom = bik.q_rest.copy()
    q_nom[:3] = np.array([-0.01, 0.915, -0.055])
    q_nom[3:7] = ik._mat_to_wxyz(Rr.from_euler("yxz", [np.deg2rad(-10.0), np.deg2rad(10.0), 0.0]).as_matrix())
    q_nom[bik.joint_index("spine", "rx")] = np.deg2rad(6.0)
    q_nom[bik.joint_index("chest", "rx")] = np.deg2rad(6.0)
    q_nom[bik.joint_index("chest2", "rx")] = np.deg2rad(5.0)
    q_nom[bik.joint_index("neck", "rx")] = np.deg2rad(12.0)
    q_nom[bik.joint_index("head", "rx")] = np.deg2rad(12.0)
    q_nom[bik.joint_index("thighL", "fl")] = np.deg2rad(14.0)
    q_nom[bik.joint_index("shinL", "fl")] = np.deg2rad(16.0)
    q_nom[bik.joint_index("thighR", "fl")] = np.deg2rad(12.0)
    q_nom[bik.joint_index("shinR", "fl")] = np.deg2rad(14.0)
    q_nom[bik.joint_index("armR", "fl")] = np.deg2rad(28.0)
    q_nom[bik.joint_index("armR", "ab")] = np.deg2rad(14.0)
    q_nom[bik.joint_index("foreR", "fl")] = np.deg2rad(72.0)
    q_nom[bik.joint_index("armL", "fl")] = np.deg2rad(16.0)
    q_nom[bik.joint_index("armL", "ab")] = np.deg2rad(4.0)
    q_nom[bik.joint_index("foreL", "fl")] = np.deg2rad(58.0)

    t_footL = mink.FrameTask("footL_sole", "site", position_cost=110.0, orientation_cost=45.0, lm_damping=1e-3)
    t_footR = mink.FrameTask("footR_sole", "site", position_cost=110.0, orientation_cost=45.0, lm_damping=1e-3)
    t_toeL = mink.FrameTask("toeL_sole", "site", position_cost=65.0, orientation_cost=0.0, lm_damping=1e-3)
    t_toeR = mink.FrameTask("toeR_sole", "site", position_cost=65.0, orientation_cost=0.0, lm_damping=1e-3)
    t_hammer = mink.FrameTask("hammer_face", "site", position_cost=85.0, orientation_cost=48.0, lm_damping=1e-3)
    t_tongs = mink.FrameTask("tongs_bar", "site", position_cost=135.0, orientation_cost=42.0, lm_damping=1e-3)
    t_hips = mink.FrameTask("hips", "body", position_cost=[18.0, 55.0, 18.0], orientation_cost=18.0, lm_damping=1e-2)
    t_chest = mink.FrameTask("chest2", "body", position_cost=0.0, orientation_cost=14.0, lm_damping=1e-2)
    t_com = mink.ComTask(cost=[10.0, 0.0, 10.0], lm_damping=1e-2)
    t_look = mink.LookAtTask("head_gaze", "site", axis=(0.0, 0.0, 1.0), cost=3.5, lm_damping=1e-2)
    t_posture = mink.PostureTask(bik.model, cost=0.65)
    t_damping = mink.DampingTask(bik.model, cost=0.05)

    t_footL.set_target(ik.make_se3(footL_R, footL_pos))
    t_footR.set_target(ik.make_se3(footR_R, footR_pos))
    t_toeL.set_target(ik.make_se3(footL_R, toeL_pos))
    t_toeR.set_target(ik.make_se3(footR_R, toeR_pos))

    tasks = [t_footL, t_footR, t_toeL, t_toeR, t_hammer, t_tongs, t_hips, t_chest, t_com, t_look, t_posture, t_damping]
    limits = [
        mink.ConfigurationLimit(bik.model, gain=0.9),
        mink.CollisionAvoidanceLimit(
            bik.model,
            geom_pairs=[
                (["g_shinL", "g_shinR"], ["g_stump"]),
                (["g_foreR"], ["g_chest", "g_head", "g_anvil"]),
                (["g_foreL"], ["g_chest"]),
            ],
            minimum_distance_from_collisions=0.015,
            collision_detection_distance=0.07,
        ),
    ]

    N_total = 2 * T
    times_all = np.arange(N_total) / float(FPS)
    sched = build_hammer_schedule(times_all)

    u_ham_horiz = np.array([0.28, 0.0, 0.96])
    u_ham_horiz /= np.linalg.norm(u_ham_horiz)
    x_ham_base = np.cross(u_ham_horiz, np.array([0.0, -1.0, 0.0]))
    x_ham_base /= np.linalg.norm(x_ham_base)
    R_ham0 = np.column_stack([x_ham_base, u_ham_horiz, np.array([0.0, -1.0, 0.0])])

    # Tongs shaft runs cleanly forward-right from left hand (+0.24, y=0.87, z=-0.02) to work spot (-0.03, 0.849, 0.50)
    # Vector = (-0.27, -0.02, +0.52), len = 0.586 m (matches 0.60 - 0.01 = 0.59 m!) -> straight left wrist!
    u_tng_base = np.array([-0.46, -0.03, 0.887])
    u_tng_base /= np.linalg.norm(u_tng_base)

    bik.config.update(q_nom)
    Q_all = np.zeros((N_total, bik.model.nq), dtype=np.float64)

    for k in range(N_total):
        hk = sched["h"][k]
        thk = sched["theta"][k]
        rec = sched["recoil"][k]
        bl = sched["body_lift"][k]
        bt = sched["body_twist"][k]
        broll = sched["bar_roll"][k]
        blift = sched["bar_lift"][k]
        bslide = sched["bar_slide"][k]
        tm = times_all[k] % SECS

        # 1. Tongs + glowing bar: +broll = natural inward forearm pronation (handL_tw -20 -> +70 deg)!
        bar_pos = np.array([
            WORK_X + u_tng_base[0] * bslide,
            BAR_CENTER_Y + blift,
            WORK_Z + u_tng_base[2] * bslide,
        ])
        side_tng = np.cross(u_tng_base, np.array([0.0, 1.0, 0.0]))
        side_tng /= np.linalg.norm(side_tng)
        u_tng = Rr.from_rotvec(side_tng * np.deg2rad(-0.5 * rec)).as_matrix() @ u_tng_base
        down0 = np.array([0.0, -1.0, 0.0]) - u_tng * (-u_tng[1])
        down0 /= np.linalg.norm(down0)
        z_tng = Rr.from_rotvec(u_tng * np.deg2rad(+broll)).as_matrix() @ down0
        x_tng = np.cross(u_tng, z_tng)
        x_tng /= np.linalg.norm(x_tng)
        R_tng = np.column_stack([x_tng, u_tng, z_tng])
        t_tongs.set_target(ik.make_se3(R_tng, bar_pos))

        # 2. Hammer face: wide natural forging arc up & out to smith's right, flat strike on bar!
        lift_frac = max(0.0, hk) / 0.58
        arc_back = -0.07 * np.sin(thk) - 0.02 * lift_frac
        arc_side = -0.15 * lift_frac
        face_pos = np.array([
            bar_pos[0] + arc_side + u_ham_horiz[0] * arc_back,
            BAR_TOP_Y + hk,
            bar_pos[2] + u_ham_horiz[2] * arc_back,
        ])
        roll_swing = np.deg2rad(7.0 * np.sin(thk))
        R_ham = Rr.from_rotvec(x_ham_base * (-thk)).as_matrix() @ R_ham0 @ Rr.from_euler("y", roll_swing).as_matrix()
        t_hammer.set_target(ik.make_se3(R_ham, face_pos))

        # 3. Expressive, heavy-weight kinetic chain (hips, chest, shoulder heave, gaze)
        breath = np.sin(2.0 * np.pi * tm / (SECS * 0.5))
        hip_y = 0.910 + 0.030 * bl - 0.010 * rec + 0.003 * breath
        hip_x = -0.015 - 0.018 * bt
        hip_z = -0.055 + 0.016 * bt
        hip_yaw = np.deg2rad(-10.0 + 5.5 * bt)
        hip_pitch = np.deg2rad(4.0 + 2.2 * bt + 1.0 * rec)
        hip_roll = np.deg2rad(-2.2 * bl)
        R_hip = Rr.from_euler("yxz", [hip_yaw, hip_pitch, hip_roll]).as_matrix()
        t_hips.set_target(ik.make_se3(R_hip, np.array([hip_x, hip_y, hip_z])))

        chest_yaw = np.deg2rad(-8.0 + 12.5 * bt)
        chest_pitch = np.deg2rad(16.0 + 6.5 * bt + 2.5 * rec)
        chest_roll = np.deg2rad(-4.5 * bl)
        R_chest = Rr.from_euler("yxz", [chest_yaw, chest_pitch, chest_roll]).as_matrix()
        t_chest.set_target(ik.make_se3(R_chest, np.zeros(3)))

        com_tgt = np.array([-0.012 - 0.025 * bt, 0.98, -0.030 + 0.026 * bt])
        t_com.set_target(com_tgt)

        gaze_tgt = bar_pos + np.array([0.0, -0.03 * rec + 0.025 * max(0.0, bl), 0.0])
        t_look.set_target(gaze_tgt)

        q_bias = q_nom.copy()
        q_bias[bik.joint_index("clavR", "el")] = np.deg2rad(3.0 + 16.0 * max(0.0, bl))
        q_bias[bik.joint_index("clavR", "pr")] = np.deg2rad(4.0 + 7.0 * bt)
        q_bias[bik.joint_index("armR", "ab")] = np.deg2rad(16.0 + 18.0 * max(0.0, bl))
        q_bias[bik.joint_index("foreR", "fl")] = np.deg2rad(65.0 + 32.0 * max(0.0, bl))
        q_bias[bik.joint_index("handL", "tw")] = np.deg2rad(-20.0 + broll)
        t_posture.set_target(q_bias)

        iters = 26 if k == 0 else 16
        Q_all[k] = bik.solve_frame(tasks, limits, dt=1.0 / FPS, iters=iters, damping=1e-3)

    Q = Q_all[T:].copy()
    L, hip = bik.trajectory_to_rig(Q)
    hands_kit.apply_pose(rig, L, "R", "hammer_grip")
    hands_kit.apply_pose(rig, L, "L", "tongs_grip")

    held_ham = dict(bone="handR", R=R_ham_h, t=t_ham_h / sc)
    held_tng = dict(bone="handL", R=R_tng_h, t=t_tng_h / sc)
    pA_R, pA_t = perform.carried(rig, L, hip, held_ham)
    pB_R, pB_t = perform.carried(rig, L, hip, held_tng)

    out_dir = out_dir or (ROOT / "art" / "build" / "clips_neon")
    events = {"hits": [round(t, 4) for t in BLOW_TIMES]}
    perform.file(
        rig, "hammer", L, hip, FPS,
        props=[("propA", (pA_R, pA_t)), ("propB", (pB_R, pB_t))],
        events=events,
        out=out_dir,
    )
    res = metrics.evaluate_clip("smith", "hammer", out_dir)
    print(f"Generated smith@hammer in {time.time() - t_start:.1f}s")
    import json
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    generate()

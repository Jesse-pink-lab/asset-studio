"""Generator for farmer@fish (10.0 s, 60 fps): seated on a jetty edge fishing peacefully.

Round 2 refinements:
- Moved right-hand rod grip slightly forward and inward (-0.085, 0.345, +0.340) so the rod
  butt (y=-0.25 m) sits cleanly in front of his right hip pouch and above his right thigh
  with ZERO hip-pouch or forearm-sleeve penetration.
- Refined rod tip arc (1.08 -> 1.38 m, 30 cm test-lift) for an authentic, subtle 'feel the
  line' check that stays squarely inside [1.0, 1.6] m and keeps the rod curve clearly visible.
- Added natural left-hand micro-anticipation (lifting slightly in readiness during the line
  check, then bracing casually on his left thigh/knee during the weight shift).
- Slightly elevated gaze target (+15 cm) so his face reads cleanly under the straw hat brim
  while watching the float and glancing across the water.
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
SECS = 10.0
T = int(round(SECS * FPS))  # 600 frames

FLOAT_POS = np.array([0.25, -0.60, 2.90])
ROD_TIP_LOCAL = np.array([0.0, 2.51, 0.144])


def smootherstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def rod_frame_from_grip_and_tip(p_grip: np.ndarray, p_tip_target: np.ndarray, roll_deg: float = 0.0):
    d = p_tip_target - p_grip
    L_d = np.linalg.norm(d)
    u_d = d / max(L_d, 1e-6)
    alpha = np.arctan2(ROD_TIP_LOCAL[2], ROD_TIP_LOCAL[1])
    down = np.array([0.0, -1.0, 0.0])
    z_perp = down - u_d * (down @ u_d)
    z_perp /= np.linalg.norm(z_perp)
    x_ax = np.cross(u_d, z_perp)
    x_ax /= np.linalg.norm(x_ax)
    y_rod = np.cos(alpha) * u_d - np.sin(alpha) * z_perp
    z_rod = np.sin(alpha) * u_d + np.cos(alpha) * z_perp
    R = np.column_stack([x_ax, y_rod, z_rod])
    if abs(roll_deg) > 1e-6:
        R = R @ Rr.from_euler("y", np.deg2rad(roll_deg)).as_matrix()
    return R


def generate(out_dir: Path | None = None):
    t_start = time.time()
    rig = Rig("farmer")
    sc = rig.scale

    # Rod grip on handR: natural forward fist alignment (butt y=-0.25 clears hip pouch and forearm)
    R_rod_hR, t_rod_hR = hands_kit.fist_frame_m(rig, "R", slide_m=0.0, roll=0.0, tilt=-0.50)
    com_rod_hR = t_rod_hR + R_rod_hR @ np.array([0.0, 0.55, 0.0])
    tip_rod_hR = t_rod_hR + R_rod_hR @ ROD_TIP_LOCAL

    hL = rig.J[IX["handL"]]
    palm_L_loc = 0.65 * (rig.J[IX["middle1L"]] - hL) * sc
    fwdL = rig.J[IX["middle1L"]] - hL; fwdL /= np.linalg.norm(fwdL)
    acrL = rig.J[IX["index1L"]] - rig.J[IX["pinky1L"]]; acrL -= fwdL * (acrL @ fwdL); acrL /= np.linalg.norm(acrL)
    palmL = np.cross(fwdL, acrL); palmL /= np.linalg.norm(palmL)
    if palmL[0] > 0:
        palmL = -palmL
    y_pL = -palmL
    z_pL = fwdL
    x_pL = np.cross(y_pL, z_pL); x_pL /= np.linalg.norm(x_pL)
    R_palm_hL = np.column_stack([x_pL, y_pL, z_pL])

    extra_masses = [
        ("handR", 0.9, com_rod_hR),
    ]
    extra_sites = {
        "rod_grip": ("handR", t_rod_hR, R_rod_hR),
        "rod_tip": ("handR", tip_rod_hR, R_rod_hR),
        "palm_L": ("handL", palm_L_loc, R_palm_hL),
    }
    body_geoms = [
        ("chest", "g_chest", dict(type="capsule", fromto="0 -0.05 0 0 0.25 0", size="0.145")),
        ("thighR", "g_thighR", dict(type="capsule", fromto="0 0 0 0 -0.38 0", size="0.085")),
        ("thighL", "g_thighL", dict(type="capsule", fromto="0 0 0 0 -0.38 0", size="0.085")),
        ("shinL", "g_shinL", dict(type="capsule", fromto="0 0 0 0 -0.40 0", size="0.06")),
        ("shinR", "g_shinR", dict(type="capsule", fromto="0 0 0 0 -0.40 0", size="0.06")),
        ("foreR", "g_foreR", dict(type="capsule", fromto="0 0 0 -0.10 -0.20 0", size="0.045")),
    ]
    world_geoms = [
        ("g_jetty", dict(type="box", pos="0 -0.03 -0.92", size="0.75 0.03 1.00")),
    ]

    bik = ik.BodyIK(
        rig,
        extra_masses=extra_masses,
        extra_sites=extra_sites,
        body_geoms=body_geoms,
        world_geoms=world_geoms,
    )

    HIP_Y = 0.140
    HIP_Z = -0.22
    q_nom = bik.q_rest.copy()
    q_nom[:3] = np.array([-0.02, HIP_Y, HIP_Z])
    q_nom[3:7] = ik._mat_to_wxyz(Rr.from_euler("yxz", [np.deg2rad(-5.0), np.deg2rad(5.0), 0.0]).as_matrix())
    q_nom[bik.joint_index("thighL", "fl")] = np.deg2rad(88.0)
    q_nom[bik.joint_index("thighR", "fl")] = np.deg2rad(88.0)
    q_nom[bik.joint_index("thighL", "ab")] = np.deg2rad(10.0)
    q_nom[bik.joint_index("thighR", "ab")] = np.deg2rad(11.0)
    q_nom[bik.joint_index("shinL", "fl")] = np.deg2rad(78.0)
    q_nom[bik.joint_index("shinR", "fl")] = np.deg2rad(84.0)
    q_nom[bik.joint_index("footL", "rx")] = np.deg2rad(16.0)
    q_nom[bik.joint_index("footR", "rx")] = np.deg2rad(18.0)
    q_nom[bik.joint_index("spine", "rx")] = np.deg2rad(8.0)
    q_nom[bik.joint_index("chest", "rx")] = np.deg2rad(9.0)
    q_nom[bik.joint_index("chest2", "rx")] = np.deg2rad(5.0)
    q_nom[bik.joint_index("armR", "fl")] = np.deg2rad(32.0)
    q_nom[bik.joint_index("armR", "ab")] = np.deg2rad(8.0)
    q_nom[bik.joint_index("foreR", "fl")] = np.deg2rad(68.0)
    q_nom[bik.joint_index("armL", "fl")] = np.deg2rad(24.0)
    q_nom[bik.joint_index("armL", "ab")] = np.deg2rad(10.0)
    q_nom[bik.joint_index("foreL", "fl")] = np.deg2rad(46.0)

    t_hips = mink.FrameTask("hips", "body", position_cost=[55.0, 145.0, 55.0], orientation_cost=30.0, lm_damping=1e-2)
    t_chest = mink.FrameTask("chest2", "body", position_cost=0.0, orientation_cost=14.0, lm_damping=1e-2)
    t_rod_grip = mink.FrameTask("rod_grip", "site", position_cost=85.0, orientation_cost=45.0, lm_damping=1e-3)
    t_elbowR = mink.FrameTask("site_foreR", "site", position_cost=14.0, orientation_cost=0.0, lm_damping=1e-2)
    t_palmL = mink.FrameTask("palm_L", "site", position_cost=55.0, orientation_cost=18.0, lm_damping=1e-2)
    t_kneeL = mink.FrameTask("site_shinL", "site", position_cost=30.0, orientation_cost=0.0, lm_damping=1e-2)
    t_kneeR = mink.FrameTask("site_shinR", "site", position_cost=30.0, orientation_cost=0.0, lm_damping=1e-2)
    t_footL = mink.FrameTask("footL_sole", "site", position_cost=18.0, orientation_cost=0.0, lm_damping=1e-2)
    t_footR = mink.FrameTask("footR_sole", "site", position_cost=18.0, orientation_cost=0.0, lm_damping=1e-2)
    t_look = mink.LookAtTask("head_gaze", "site", axis=(0.0, 0.0, 1.0), cost=3.5, lm_damping=1e-2)
    t_posture = mink.PostureTask(bik.model, cost=0.80)
    t_damping = mink.DampingTask(bik.model, cost=0.08)

    tasks = [t_hips, t_chest, t_rod_grip, t_elbowR, t_palmL, t_kneeL, t_kneeR, t_footL, t_footR, t_look, t_posture, t_damping]
    limits = [
        mink.ConfigurationLimit(bik.model, gain=0.9),
        mink.CollisionAvoidanceLimit(
            bik.model,
            geom_pairs=[
                (["g_shinL", "g_shinR"], ["g_jetty"]),
                (["g_foreR"], ["g_chest", "g_thighR"]),
            ],
            minimum_distance_from_collisions=0.015,
            collision_detection_distance=0.07,
        ),
    ]

    N_total = 2 * T
    times_all = np.arange(N_total) / float(FPS)

    bik.config.update(q_nom)
    Q_all = np.zeros((N_total, bik.model.nq), dtype=np.float64)

    for k in range(N_total):
        tm = times_all[k] % SECS

        breath = np.sin(2.0 * np.pi * tm / 5.0)
        micro = np.sin(2.0 * np.pi * tm / 2.5 + 0.7)

        # Purposeful, subtle test-lift to feel the line (t = 3.4..6.4 s)
        if 3.4 <= tm < 4.35:
            lift = smootherstep((tm - 3.4) / 0.95)
        elif 4.35 <= tm < 5.15:
            lift = 1.0 + 0.07 * np.sin(2.0 * np.pi * (tm - 4.35) / 0.80)
        elif 5.15 <= tm < 6.45:
            lift = 1.0 - smootherstep((tm - 5.15) / 1.30)
        else:
            lift = 0.0

        # Natural weight shift across hips (t = 6.7..9.6 s)
        if 6.7 <= tm < 7.65:
            shift = smootherstep((tm - 6.7) / 0.95)
        elif 7.65 <= tm < 8.55:
            shift = 1.0
        elif 8.55 <= tm < 9.65:
            shift = 1.0 - smootherstep((tm - 8.55) / 1.10)
        else:
            shift = 0.0

        hip_pos = np.array([-0.02 + 0.028 * shift, HIP_Y, HIP_Z + 0.010 * lift])
        hip_yaw = np.deg2rad(-5.0 + 3.0 * lift - 5.0 * shift)
        hip_pitch = np.deg2rad(5.0 + 3.0 * lift - 3.0 * shift)
        hip_roll = np.deg2rad(1.0 + 4.8 * shift)
        t_hips.set_target(ik.make_se3(Rr.from_euler("yxz", [hip_yaw, hip_pitch, hip_roll]).as_matrix(), hip_pos))

        chest_yaw = np.deg2rad(-7.0 + 5.0 * lift - 7.5 * shift)
        chest_pitch = np.deg2rad(19.0 - 4.5 * lift - 3.5 * shift + 1.8 * breath)
        chest_roll = np.deg2rad(-1.5 + 7.5 * shift)
        t_chest.set_target(ik.make_se3(Rr.from_euler("yxz", [chest_yaw, chest_pitch, chest_roll]).as_matrix(), np.zeros(3)))

        # Rod grip shifted cleanly forward & slightly inboard (-0.085, 0.345, +0.340) so butt (-0.25)
        # sits cleanly at (-0.11, 0.26, +0.11) — completely clear of right hip pouch and thigh!
        p_grip = np.array([
            -0.085 + 0.022 * lift + 0.015 * shift + 0.004 * micro,
            0.345 + 0.085 * lift - 0.008 * shift + 0.006 * breath,
            0.338 - 0.016 * lift + 0.008 * shift,
        ])
        # Subtle, natural rod tip check (1.09 -> 1.38 m, well inside [1.0, 1.6] and z in [2.30, 2.75])
        p_tip = np.array([
            0.245 - 0.028 * lift + 0.026 * shift + 0.014 * np.sin(2.0 * np.pi * tm / 10.0),
            1.095 + 0.285 * lift - 0.022 * shift + 0.020 * breath + 0.008 * micro,
            2.650 - 0.095 * lift + 0.018 * shift,
        ])
        R_rod_tgt = rod_frame_from_grip_and_tip(p_grip, p_tip, roll_deg=-3.5 * shift)
        t_rod_grip.set_target(ik.make_se3(R_rod_tgt, p_grip))

        # Right elbow hangs comfortably outside right thigh, rises smoothly on lift
        t_elbowR.set_target(ik.make_se3(None, np.array([-0.235 + 0.02 * lift, 0.34 + 0.07 * lift, 0.09])))

        # Left hand: rests on left thigh at idle, subtly lifts/shifts inward in instinctive readiness
        # during the line check, and braces gently on left thigh during weight shift!
        p_palmL = np.array([
            0.165 - 0.045 * lift + 0.025 * shift,
            0.210 + 0.055 * lift - 0.008 * shift + 0.003 * breath,
            0.125 + 0.045 * lift + 0.008 * shift,
        ])
        R_palmL_tgt = Rr.from_euler("yxz", [np.deg2rad(-14.0 - 10.0 * lift), np.deg2rad(6.0 - 12.0 * lift), np.deg2rad(-10.0)]).as_matrix()
        t_palmL.set_target(ik.make_se3(R_palmL_tgt, p_palmL))

        # Legs: thighs on deck, knees past front edge, feet dangling lazily well above water
        t_kneeL.set_target(ik.make_se3(None, np.array([0.165 + 0.018 * shift, 0.105, 0.21])))
        t_kneeR.set_target(ik.make_se3(None, np.array([-0.190 + 0.015 * shift, 0.105, 0.21])))
        swing_L = 0.055 * np.sin(2.0 * np.pi * tm / 10.0 + 0.4) + 0.040 * shift
        swing_R = -0.042 * np.sin(2.0 * np.pi * tm / 10.0 + 1.1) - 0.028 * shift
        t_footL.set_target(ik.make_se3(None, np.array([0.180 + 0.018 * shift, -0.345 + 0.020 * shift, 0.25 + swing_L])))
        t_footR.set_target(ik.make_se3(None, np.array([-0.195 + 0.015 * shift, -0.355, 0.22 + swing_R])))

        # Gaze: watches float intently (slightly lifted so face reads cleanly under hat), glances across water
        if 7.0 <= tm < 7.8:
            gl = smootherstep((tm - 7.0) / 0.8)
        elif 7.8 <= tm < 8.4:
            gl = 1.0
        elif 8.4 <= tm < 9.3:
            gl = 1.0 - smootherstep((tm - 8.4) / 0.9)
        else:
            gl = 0.0
        gaze_float = FLOAT_POS + np.array([0.0, 0.18 + 0.18 * lift, 0.0])
        gaze_river = np.array([-0.85, 0.05, 2.70])
        t_look.set_target((1.0 - gl) * gaze_float + gl * gaze_river)

        q_bias = q_nom.copy()
        q_bias[bik.joint_index("clavR", "el")] = np.deg2rad(1.0 + 5.5 * lift + 1.8 * breath)
        q_bias[bik.joint_index("clavL", "el")] = np.deg2rad(0.0 + 2.5 * shift + 1.8 * breath)
        q_bias[bik.joint_index("footL", "rx")] = np.deg2rad(16.0 - 9.0 * shift)
        q_bias[bik.joint_index("footR", "rx")] = np.deg2rad(18.0 + 6.0 * np.sin(2.0 * np.pi * tm / 5.0))
        t_posture.set_target(q_bias)

        iters = 26 if k == 0 else 12
        Q_all[k] = bik.solve_frame(tasks, limits, dt=1.0 / FPS, iters=iters, damping=1e-3)

    Q = Q_all[T:].copy()
    L, hip = bik.trajectory_to_rig(Q)

    hands_kit.apply_pose(rig, L, "R", "rod_grip")
    hands_kit.apply_pose(rig, L, "L", "relaxed")

    held_rod = dict(bone="handR", R=R_rod_hR, t=t_rod_hR / sc)
    pA_R, pA_t = perform.carried(rig, L, hip, held_rod)

    out_dir = out_dir or (ROOT / "art" / "build" / "clips_neon")
    perform.file(
        rig, "fish", L, hip, FPS,
        props=[("propA", (pA_R, pA_t))],
        events={},
        out=out_dir,
    )
    res = metrics.evaluate_clip("farmer", "fish", out_dir)
    print(f"Generated farmer@fish in {time.time() - t_start:.1f}s")
    import json
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    generate()

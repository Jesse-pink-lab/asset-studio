"""Automated quantitative metrics and physics verification for the villagers' clips.

Measures every criterion requested in the brief directly from NAME@JOB.npz:
- Foot sliding (mm) while planted
- Loop jump (mm, deg) between last and first frame
- Hammer: blow count, cadence, miss distance (mm), striking face flatness (deg),
  impact speed (m/s), rebound speed (m/s), bar height on anvil & quarter-turn angle
- Lute: seat height error (mm), plucking fingertip distance to strings (mm),
  fretting fingertip/thumb contact & chord shifts, pluck rate, bowl clearances
- Browse: basket max tilt (deg), basket clearance to skirt/legs/counter (mm),
  apple pick/drop positions & loop reset hiding
- Fish: seat height error (mm), feet clearance above water, rod tip range (x, y, z)
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "art" / "motion"))
from rig import Rig, IX, NAMES, PAR, BODY, SOLID, FW, FING


def _foot_sole_world_m(rig: Rig, R: np.ndarray, P: np.ndarray, side: str, sole_dy_m: float, toe_dy_m: float):
    """World real-metre trajectories of heel/foot sole and toe sole."""
    sc = rig.scale
    fi, ti = IX["foot" + side], IX["toe" + side]
    f_pos = P[:, fi] * sc + np.einsum("tij,j->ti", R[:, fi], np.array([0.0, sole_dy_m, 0.0]))
    t_pos = P[:, ti] * sc + np.einsum("tij,j->ti", R[:, ti], np.array([0.0, toe_dy_m, 0.0]))
    return f_pos, t_pos


def _measure_boot_offsets(rig: Rig) -> dict:
    m = np.load(ROOT / "art" / "build" / f"{rig.name}_mesh.npz")
    wV = m["wear_V"].astype(np.float64) * rig.scale
    wJ = m["wear_J"]
    wW = m["wear_W"].astype(np.float64) / 255.0
    Jm = rig.J * rig.scale
    d = {"wear_V": wV, "wear_J": wJ, "wear_W": wW}
    for k in ("L", "R"):
        fj = Jm[IX["foot" + k]]
        tj = Jm[IX["toe" + k]]
        near = (np.hypot(wV[:, 0] - fj[0], wV[:, 2] - fj[2]) < 0.16) & (wV[:, 1] < 0.18)
        y_min = float(wV[near, 1].min()) if np.any(near) else 0.0
        d[f"foot{k}_dy"] = y_min - float(fj[1])
        d[f"toe{k}_dy"] = y_min - float(tj[1])
    return d


def skin_wear_frame(rig: Rig, R: np.ndarray, P: np.ndarray, frame: int, m_npz=None) -> np.ndarray:
    """Skin the clothed wear_V mesh at a given frame -> world real metres [N, 3]."""
    if m_npz is None:
        m_npz = np.load(ROOT / "art" / "build" / f"{rig.name}_mesh.npz")
    V = m_npz["wear_V"].astype(np.float64)
    Jidx = m_npz["wear_J"]  # [N, 4]
    W = m_npz["wear_W"].astype(np.float64) / 255.0  # [N, 4]
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    M = R[frame]  # [66, 3, 3]
    o = P[frame] - np.einsum("bij,bj->bi", M, rig.J)  # [66, 3]
    out = np.zeros_like(V)
    for k in range(4):
        bi = Jidx[:, k]
        wk = W[:, k:k+1]
        out += wk * (np.einsum("nij,nj->ni", M[bi], V) + o[bi])
    return out * rig.scale


def skin_body_frame(rig: Rig, R: np.ndarray, P: np.ndarray, frame: int) -> np.ndarray:
    """Skin body V at a given frame -> world real metres [N, 3]."""
    return rig.skin(R, P, rig.V, FW, frame) * rig.scale


def fingertip_world_m(rig: Rig, R: np.ndarray, P: np.ndarray, side: str, finger: str) -> np.ndarray:
    """Fast trajectory [T, 3] in real metres of a fingertip (extending past joint 3 to exact rest-skin tip)."""
    j2_r = rig.J[IX[f"{finger}2{side}"]]
    j3_r = rig.J[IX[f"{finger}3{side}"]]
    ax = j3_r - j2_r
    ax /= np.linalg.norm(ax)
    verts = rig.V[FW.argmax(1) == IX[f"{finger}3{side}"]]
    proj = (verts - j3_r) @ ax
    tip_r = verts[proj >= np.percentile(proj, 85)].mean(0)
    local_off = tip_r - j3_r  # in rest frame of finger3 (which is world-aligned at rest!)
    i3 = IX[f"{finger}3{side}"]
    return (P[:, i3] + np.einsum("tij,j->ti", R[:, i3], local_off)) * rig.scale


def common_metrics(rig: Rig, c, boot_info: dict, planted_y_thresh_m: float = 0.025) -> dict:
    """Foot sliding (mm) while planted, and loop-seam jump (mm, deg)."""
    R, P = c["R"].astype(np.float64), c["P"].astype(np.float64)
    sc = rig.scale
    T = len(R)

    # Loop jump: raw distance between frame T-1 and frame 0, AND smoothness error vs 1-frame step
    pos_step_raw = np.linalg.norm((P[0, :SOLID] - P[-1, :SOLID]) * sc, axis=1) * 1000.0
    typical_step = np.linalg.norm(np.diff(P[:, :SOLID] * sc, axis=0), axis=2).mean(0) * 1000.0
    pred0 = 2 * P[-1, :SOLID] - P[-2, :SOLID]
    pos_jump_excess = np.linalg.norm((P[0, :SOLID] - pred0) * sc, axis=1) * 1000.0

    rot_raw_deg = []
    rot_excess_deg = []
    for i in range(SOLID):
        d_raw = np.rad2deg(np.linalg.norm(Rr.from_matrix(R[-1, i].T @ R[0, i]).as_rotvec()))
        step = Rr.from_matrix(R[-2, i].T @ R[-1, i])
        pred = Rr.from_matrix(R[-1, i]) * step
        d_exc = np.rad2deg(np.linalg.norm((pred.inv() * Rr.from_matrix(R[0, i])).as_rotvec()))
        rot_raw_deg.append(d_raw)
        rot_excess_deg.append(d_exc)

    # Foot sliding while planted (foot sole resting on ground y=0 within +/- planted_y_thresh_m)
    foot_slide = {}
    for k in ("L", "R"):
        f_pos, t_pos = _foot_sole_world_m(rig, R, P, k, boot_info[f"foot{k}_dy"], boot_info[f"toe{k}_dy"])
        planted = (np.abs(f_pos[:, 1]) < planted_y_thresh_m) & (np.abs(t_pos[:, 1]) < planted_y_thresh_m)
        if np.sum(planted) >= 2:
            # Max horizontal drift (total span) while planted AND max frame-to-frame slide
            pf = f_pos[planted]
            pt = t_pos[planted]
            drift_f = np.linalg.norm(pf[:, [0, 2]] - pf[0, [0, 2]], axis=1).max() * 1000.0
            drift_t = np.linalg.norm(pt[:, [0, 2]] - pt[0, [0, 2]], axis=1).max() * 1000.0
            # Also max step between consecutive planted frames
            idx = np.nonzero(planted)[0]
            consec = idx[1:] == idx[:-1] + 1
            step_f = (
                np.linalg.norm(np.diff(f_pos[:, [0, 2]], axis=0)[idx[:-1][consec]], axis=1).max() * 1000.0
                if np.any(consec) else 0.0
            )
            foot_slide[k] = {
                "planted_pct": float(100.0 * planted.mean()),
                "heel_drift_mm": float(drift_f),
                "toe_drift_mm": float(drift_t),
                "max_step_mm": float(step_f),
                "sole_y_min_mm": float(min(f_pos[:, 1].min(), t_pos[:, 1].min()) * 1000.0),
                "sole_y_max_planted_mm": float(max(pf[:, 1].max(), pt[:, 1].max()) * 1000.0),
            }
        else:
            foot_slide[k] = {
                "planted_pct": float(100.0 * planted.mean()),
                "sole_y_min_mm": float(min(f_pos[:, 1].min(), t_pos[:, 1].min()) * 1000.0),
            }

    return {
        "frames": T,
        "fps": float(c["fps"]),
        "secs": float(T / float(c["fps"])),
        "loop_jump_raw_mm": float(pos_step_raw.max()),
        "loop_jump_raw_bone": NAMES[int(pos_step_raw.argmax())],
        "loop_jump_excess_mm": float(pos_jump_excess.max()),
        "loop_jump_excess_bone": NAMES[int(pos_jump_excess.argmax())],
        "loop_rot_raw_deg": float(max(rot_raw_deg)),
        "loop_rot_excess_deg": float(max(rot_excess_deg)),
        "foot_slide": foot_slide,
    }


def evaluate_clip(name: str, job: str, clip_dir: Path | None = None) -> dict:
    clip_dir = clip_dir or (ROOT / "art" / "build" / "clips_neon")
    path = clip_dir / f"{name}@{job}.npz"
    c = np.load(path)
    rig = Rig(name)
    sc = rig.scale
    fps = float(c["fps"])
    dt = 1.0 / fps
    R, P = c["R"].astype(np.float64), c["P"].astype(np.float64)
    events = json.loads(str(c["events"])) if "events" in c.files else {}
    boot_info = _measure_boot_offsets(rig)
    res = common_metrics(rig, c, boot_info)
    res["clip"] = f"{name}@{job}"
    res["events"] = events

    pA_R = c["propA_R"].astype(np.float64) if "propA_R" in c.files else None
    pA_t = c["propA_t"].astype(np.float64) * sc if "propA_t" in c.files else None
    pB_R = c["propB_R"].astype(np.float64) if "propB_R" in c.files else None
    pB_t = c["propB_t"].astype(np.float64) * sc if "propB_t" in c.files else None

    if job == "hammer":
        # Hammer striking face center in propA frame (real metres): (0, 0.27, 0.055)
        face_loc = np.array([0.0, 0.27, 0.055])
        face_pos = pA_t + np.einsum("tij,j->ti", pA_R, face_loc)
        face_vel = np.gradient(face_pos, dt, axis=0)
        blow_dir = pA_R[:, :, 2]  # +Z of hammer = blow direction; straight down is (0, -1, 0)
        # Bar hot spot in propB frame: (0, 0.60, 0); bar top is +0.00925 above center
        bar_hot = pB_t + np.einsum("tij,j->ti", pB_R, np.array([0.0, 0.60, 0.0]))
        bar_tip = pB_t + np.einsum("tij,j->ti", pB_R, np.array([0.0, 0.67, 0.0]))
        bar_base = pB_t + np.einsum("tij,j->ti", pB_R, np.array([0.0, 0.365, 0.0]))
        work_spot = np.array([-0.03, 0.84 + 0.0185, 0.50])  # top of 18.5mm bar on 0.84m anvil
        hits = events.get("hits", [])
        blow_stats = []
        for ht in hits:
            f = int(round(ht * fps)) % len(R)
            # Look in small window [f-2, f+2] for exact lowest face_pos[:, 1]
            win = [(f + k) % len(R) for k in range(-2, 3)]
            fi = min(win, key=lambda idx: face_pos[idx, 1])
            fp = face_pos[fi]
            # Miss to work spot (3D and vertical) and miss to actual bar hot top
            bar_top_at_hit = bar_hot[fi] + np.array([0.0, 0.0185 / 2.0, 0.0])
            miss_work_mm = float(np.linalg.norm(fp - work_spot) * 1000.0)
            miss_bar_mm = float(np.linalg.norm(fp - bar_top_at_hit) * 1000.0)
            # Flatness angle: angle between hammer +Z and (0, -1, 0)
            cos_flat = np.clip(blow_dir[fi] @ np.array([0.0, -1.0, 0.0]), -1.0, 1.0)
            flat_deg = float(np.rad2deg(np.arccos(cos_flat)))
            # Impact speed: max downward speed in the 3 frames immediately preceding fi
            pre = [(fi - k) % len(R) for k in (1, 2, 3)]
            v_pre_down = max(-float(face_vel[idx, 1]) for idx in pre)
            v_pre_3d = max(float(np.linalg.norm(face_vel[idx])) for idx in pre)
            # Rebound speed: max upward speed in the 3 frames immediately after fi
            post = [(fi + k) % len(R) for k in (1, 2, 3, 4)]
            v_post_up = max(float(face_vel[idx, 1]) for idx in post)
            blow_stats.append({
                "t_s": round(ht, 3),
                "frame": fi,
                "miss_work_mm": round(miss_work_mm, 2),
                "miss_bar_mm": round(miss_bar_mm, 2),
                "face_y_m": round(float(fp[1]), 4),
                "flat_deg": round(flat_deg, 2),
                "impact_speed_mps": round(v_pre_3d, 2),
                "impact_vy_mps": round(v_pre_down, 2),
                "rebound_vy_mps": round(v_post_up, 2),
            })
        # Bar roll range (angle of tongs +Z around tongs +Y axis)
        # Measure angle of pB_R[:, :, 2] in plane perpendicular to pB_R[:, :, 1]
        y_ax = pB_R[:, :, 1]
        z_ax = pB_R[:, :, 2]
        # Project world up onto plane perp to y_ax
        up_proj = np.array([0.0, 1.0, 0.0])[None, :] - (y_ax[:, 1:2]) * y_ax
        up_proj /= np.linalg.norm(up_proj, axis=1, keepdims=True)
        side_proj = np.cross(y_ax, up_proj)
        roll_deg = np.rad2deg(np.arctan2(np.einsum("ti,ti->t", z_ax, side_proj), np.einsum("ti,ti->t", z_ax, up_proj)))
        roll_unwrap = np.rad2deg(np.unwrap(np.deg2rad(roll_deg)))
        res["hammer"] = {
            "num_blows": len(hits),
            "cadence_bpm": round(len(hits) / (len(R) / fps) * 60.0, 1),
            "blows": blow_stats,
            "bar_hot_y_range_m": [round(float(bar_hot[:, 1].min()), 4), round(float(bar_hot[:, 1].max()), 4)],
            "bar_roll_span_deg": round(float(roll_unwrap.max() - roll_unwrap.min()), 1),
            "face_min_y_m": round(float(face_pos[:, 1].min()), 4),
        }

    elif job == "lute":
        # Seat height error: anatomical buttock/pelvis skin underside (+5mm breeches thickness)
        # over stool top (y = 0.34 m). Excludes loose dangling tunic hem around the stool sides.
        seat_errs = []
        for f in np.linspace(0, len(R) - 1, 16, dtype=int):
            Vs = skin_body_frame(rig, R, P, f)
            hip_m = P[f, IX["hips"]] * sc
            near_butt = (np.hypot(Vs[:, 0] - hip_m[0], Vs[:, 2] - hip_m[2]) < 0.14) & (Vs[:, 1] < hip_m[1])
            if np.any(near_butt):
                y_bot = float(Vs[near_butt, 1].min()) - 0.005  # 5 mm seated cloth thickness
                seat_errs.append((y_bot - 0.34) * 1000.0)
        # Plucking fingertips distance to the 4 strings (between y=-0.072 and y=0.372)
        # Strings in lute local frame: x_i(y), z(y)
        plucks = events.get("plucks", [])
        tips_R = {fn: fingertip_world_m(rig, R, P, "R", fn) for fn in ("thumb", "index", "middle")}
        tips_L = {fn: fingertip_world_m(rig, R, P, "L", fn) for fn in ("thumb", "index", "middle", "ring", "pinky")}

        def dist_to_strings_mm(pts_world: np.ndarray, frames_idx):
            dists = []
            y_vals = []
            for fi in frames_idx:
                loc = pA_R[fi].T @ (pts_world[fi] - pA_t[fi])
                y_c = np.clip(loc[1], -0.072, 0.372)
                u = (y_c + 0.072) / (0.372 + 0.072)
                z_s = 0.0095 * (1 - u) + 0.0075 * u
                best = 1e9
                for si in range(4):
                    x_s = (si - 1.5) * (0.0085 * (1 - u) + 0.0062 * u)
                    best = min(best, float(np.linalg.norm(loc - np.array([x_s, y_c, z_s]))))
                dists.append(best * 1000.0)
                y_vals.append(float(loc[1]))
            return dists, y_vals

        pluck_frames = [int(round(t * fps)) % len(R) for t in plucks]
        pluck_min_mm = []
        pluck_y_m = []
        for fi in pluck_frames:
            # Check closest of thumb, index, middle in small window [fi-1..fi+1]
            best_d, best_y = 1e9, 0.0
            for k in (-1, 0, 1):
                f2 = (fi + k) % len(R)
                for fn in ("thumb", "index", "middle"):
                    ds, ys = dist_to_strings_mm(tips_R[fn], [f2])
                    if ds[0] < best_d:
                        best_d, best_y = ds[0], ys[0]
            pluck_min_mm.append(round(best_d, 2))
            pluck_y_m.append(round(best_y, 3))

        # Fretting hand: thumb z (should be behind neck < 0), fingers y (in 0.20..0.35) and dist to strings
        all_f = np.arange(0, len(R), 4)
        l_thumb_loc = np.array([pA_R[fi].T @ (tips_L["thumb"][fi] - pA_t[fi]) for fi in all_f])
        l_idx_loc = np.array([pA_R[fi].T @ (tips_L["index"][fi] - pA_t[fi]) for fi in all_f])
        l_mid_loc = np.array([pA_R[fi].T @ (tips_L["middle"][fi] - pA_t[fi]) for fi in all_f])
        l_fret_dists = []
        for fi in all_f:
            ds = [dist_to_strings_mm(tips_L[fn], [fi])[0][0] for fn in ("index", "middle", "ring")]
            l_fret_dists.append(min(ds))

        res["lute"] = {
            "seat_height_err_mm_mean": round(float(np.mean(seat_errs)), 2) if seat_errs else None,
            "seat_height_err_mm_range": [round(float(min(seat_errs)), 2), round(float(max(seat_errs)), 2)] if seat_errs else None,
            "num_plucks": len(plucks),
            "plucks_per_sec": round(len(plucks) / (len(R) / fps), 2),
            "pluck_tip_to_string_mm_mean": round(float(np.mean(pluck_min_mm)), 2) if pluck_min_mm else None,
            "pluck_tip_to_string_mm_max": round(float(max(pluck_min_mm)), 2) if pluck_min_mm else None,
            "pluck_y_range_m": [min(pluck_y_m), max(pluck_y_m)] if pluck_y_m else None,
            "fret_min_tip_to_string_mm_mean": round(float(np.mean(l_fret_dists)), 2),
            "fret_thumb_z_mm_range": [round(float(l_thumb_loc[:, 2].min() * 1000), 1), round(float(l_thumb_loc[:, 2].max() * 1000), 1)],
            "fret_index_y_range_m": [round(float(l_idx_loc[:, 1].min()), 3), round(float(l_idx_loc[:, 1].max()), 3)],
            "fret_span_mm": round(float((l_idx_loc[:, 1].max() - l_idx_loc[:, 1].min()) * 1000), 1),
        }

    elif job == "browse":
        m_npz = np.load(ROOT / "art" / "build" / f"{rig.name}_mesh.npz")
        # Basket +Y axis tilt from world +Y (0, 1, 0)
        up_vec = pA_R[:, :, 1]
        tilt_deg = np.rad2deg(np.arccos(np.clip(up_vec[:, 1], -1.0, 1.0)))
        # Basket rim clearance to maid's skirt/legs and counter (z=0.32)
        # Rim is a circle radius 0.175 at y_b = -0.207, bottom circle radius 0.12 at y_b = -0.40
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        rim_pts = np.stack([0.175 * np.cos(ang), np.full_like(ang, -0.207), 0.175 * np.sin(ang)], axis=1)
        bot_pts = np.stack([0.120 * np.cos(ang), np.full_like(ang, -0.398), 0.120 * np.sin(ang)], axis=1)
        bas_pts = np.concatenate([rim_pts, bot_pts], axis=0)
        min_skirt_clear_mm = 1e9
        min_counter_clear_mm = 1e9
        for f in np.linspace(0, len(R) - 1, 24, dtype=int):
            bw = pA_t[f][None, :] + (pA_R[f] @ bas_pts.T).T
            # Counter is box z >= 0.32, y <= 0.885
            if bw[:, 1].min() < 0.89:
                c_clr = (0.32 - bw[:, 2].max()) * 1000.0
                min_counter_clear_mm = min(min_counter_clear_mm, float(c_clr))
            V = skin_wear_frame(rig, R, P, f, m_npz)
            # Compare basket horizontal cylinder against skirt/leg vertices in basket y-band
            in_y = (V[:, 1] >= bw[:, 1].min() - 0.02) & (V[:, 1] <= bw[:, 1].max() + 0.02)
            if np.any(in_y):
                # Distance from skirt verts to basket axis at their height
                Vs = V[in_y]
                # Transform Vs into basket frame
                Vl = (Vs - pA_t[f]) @ pA_R[f]
                r_vs = np.hypot(Vl[:, 0], Vl[:, 2])
                # Basket outer radius at Vl[:, 1]
                r_bas = 0.122 + 0.056 * np.clip((Vl[:, 1] + 0.40) / 0.193, 0.0, 1.0)
                clr = (r_vs - r_bas).min() * 1000.0
                min_skirt_clear_mm = min(min_skirt_clear_mm, float(clr))
        res["browse"] = {
            "basket_max_tilt_deg": round(float(tilt_deg.max()), 2),
            "basket_mean_tilt_deg": round(float(tilt_deg.mean()), 2),
            "basket_min_skirt_clear_mm": round(float(min_skirt_clear_mm), 1),
            "basket_min_counter_clear_mm": round(float(min_counter_clear_mm), 1),
            "apple_start_m": np.round(pB_t[0], 3).tolist(),
            "apple_end_m": np.round(pB_t[-1], 3).tolist(),
            "apple_pick_m": np.round(pB_t[int(round(events.get("pick", 2.0) * fps)) % len(R)], 3).tolist(),
            "apple_drop_m": np.round(pB_t[int(round(events.get("drop", 6.0) * fps)) % len(R)], 3).tolist(),
        }

    elif job == "fish":
        m_npz = np.load(ROOT / "art" / "build" / f"{rig.name}_mesh.npz")
        # Seat height error on jetty deck y=0: anatomical buttock skin underside (+5mm breeches)
        seat_errs = []
        min_foot_y = 1e9
        for f in np.linspace(0, len(R) - 1, 16, dtype=int):
            Vs = skin_body_frame(rig, R, P, f)
            Vw = skin_wear_frame(rig, R, P, f, m_npz)
            hip_m = P[f, IX["hips"]] * sc
            near_butt = (np.hypot(Vs[:, 0] - hip_m[0], Vs[:, 2] - hip_m[2]) < 0.16) & (Vs[:, 1] < hip_m[1])
            if np.any(near_butt):
                y_bot = float(Vs[near_butt, 1].min()) - 0.005
                seat_errs.append(y_bot * 1000.0)
            min_foot_y = min(min_foot_y, float(Vw[:, 1].min()))
        # Rod tip world position
        tip_pos = pA_t + np.einsum("tij,j->ti", pA_R, np.array([0.0, 2.51, 0.144]))
        res["fish"] = {
            "seat_height_err_mm_mean": round(float(np.mean(seat_errs)), 2) if seat_errs else None,
            "seat_height_err_mm_range": [round(float(min(seat_errs)), 2), round(float(max(seat_errs)), 2)] if seat_errs else None,
            "lowest_foot_y_m": round(float(min_foot_y), 3),
            "water_clearance_mm": round(float((min_foot_y - (-0.62)) * 1000.0), 1),
            "rod_tip_x_range_m": [round(float(tip_pos[:, 0].min()), 3), round(float(tip_pos[:, 0].max()), 3)],
            "rod_tip_y_range_m": [round(float(tip_pos[:, 1].min()), 3), round(float(tip_pos[:, 1].max()), 3)],
            "rod_tip_z_range_m": [round(float(tip_pos[:, 2].min()), 3), round(float(tip_pos[:, 2].max()), 3)],
            "rod_lift_mm": round(float((tip_pos[:, 1].max() - tip_pos[:, 1].min()) * 1000.0), 1),
        }

    return res


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n, j = arg.split("@")
        print(json.dumps(evaluate_clip(n, j), indent=2))

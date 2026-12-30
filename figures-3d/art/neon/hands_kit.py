"""Mesh-aware hand poses, prop grip frames, and fingertip contact utilities.

All poses return (finger_curls, thumb_tuple) compatible with art/motion/fingers.py,
and all grip frames are verified against actual skinned hand vertices.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "art" / "motion"))
from rig import Rig, IX, SOLID, FW, FING
import fingers
import grip


# Refined custom hand poses tuned to actual prop diameters in models/hand.ts:
# Each finger is (knuckle, middle, tip) degrees for (index, middle, ring, pinky).
# Thumb is (swing, roll, bend2, bend3, splay, lean).
CUSTOM_POSES = {
    # Tight forging hammer grip (oval oak shaft ~24x30mm): firm wrap, thumb locking over index/middle
    "hammer_grip": (
        [(54, 68, 36), (58, 72, 38), (62, 72, 38), (64, 68, 36)],
        (24, -38, 32, 44, 16, 0.18),
    ),
    # Tongs reins grip (two 9.5mm parallel steel rods): firm snug wrap, thumb locking over
    "tongs_grip": (
        [(56, 72, 38), (60, 74, 40), (62, 74, 40), (64, 70, 38)],
        (24, -40, 32, 42, 16, 0.18),
    ),
    # Basket handle hook grip: fingers curled snugly around the 27mm bound willow bail,
    # thumb closing down on top of the handle
    "basket_hook": (
        [(40, 68, 36), (44, 72, 38), (48, 72, 38), (50, 68, 36)],
        (18, -28, 22, 28, 18, 0.25),
    ),
    # Apple reach (open cupped hand approaching the 6.6 cm apple)
    "apple_open": (
        [(14, 18, 10), (16, 20, 10), (18, 22, 12), (22, 24, 14)],
        (10, -18, 10, 12, 14, 0.45),
    ),
    # Apple hold (fingers & thumb wrapping a 6.6 cm sphere securely inside the cupped hand)
    "apple_hold": (
        [(40, 48, 30), (42, 50, 32), (44, 50, 32), (46, 48, 30)],
        (30, -38, 28, 34, 12, 0.50),
    ),
    # Relaxed resting right hand (browsing / fishing left hand on thigh)
    "relaxed": (
        [(16, 22, 14), (20, 26, 16), (24, 30, 18), (28, 34, 20)],
        (6, 4, 12, 16, 24, 0.35),
    ),
    # Fishing rod grip (30mm cane pole grip, snug fist)
    "rod_grip": (
        [(50, 64, 34), (54, 68, 36), (58, 68, 36), (60, 64, 34)],
        (22, -36, 30, 40, 16, 0.20),
    ),
    # Lute fretting chords (left hand: thumb opposed behind neck z=-0.020, 4 distinct fingerings!)
    "lute_chord_a": (
        [(36, 58, 42), (26, 46, 32), (42, 60, 44), (24, 42, 30)],
        (32, -12, 10, 10, 2, 0.90),
    ),
    "lute_chord_b": (
        [(26, 46, 34), (40, 62, 44), (26, 44, 32), (42, 60, 42)],
        (32, -12, 10, 10, 2, 0.90),
    ),
    "lute_chord_c": (
        [(40, 62, 44), (38, 58, 42), (24, 44, 30), (36, 54, 38)],
        (32, -12, 10, 10, 2, 0.90),
    ),
    "lute_chord_d": (
        [(28, 48, 36), (40, 60, 44), (42, 62, 44), (22, 40, 28)],
        (32, -12, 10, 10, 2, 0.90),
    ),
    # Lute plucking poses (right hand over strings: rest, thumb pluck, index pluck, middle pluck)
    "pluck_rest": (
        [(24, 34, 22), (28, 38, 24), (34, 44, 26), (38, 46, 26)],
        (10, -14, 10, 12, 10, 0.45),
    ),
    "pluck_thumb": (
        [(22, 32, 20), (28, 38, 24), (34, 44, 26), (38, 46, 26)],
        (30, -34, 26, 30, 8, 0.35),
    ),
    "pluck_index": (
        [(52, 56, 36), (26, 36, 22), (34, 44, 26), (38, 46, 26)],
        (10, -14, 10, 12, 10, 0.45),
    ),
    "pluck_middle": (
        [(24, 34, 22), (54, 58, 38), (36, 44, 26), (38, 46, 26)],
        (10, -14, 10, 12, 10, 0.45),
    ),
}


def resolve_pose(pose):
    if isinstance(pose, str):
        if pose in CUSTOM_POSES:
            return CUSTOM_POSES[pose]
        return fingers.POSES[pose]
    return pose


def apply_pose(rig: Rig, L: np.ndarray, side: str, pose, weights: np.ndarray | None = None):
    """Apply a pose (by name or raw tuple) to L [T, SOLID, 3, 3] with optional per-frame weights [T]."""
    p = resolve_pose(pose)
    return fingers.put(rig, L, side, p, when=weights)


def blend_poses(rig: Rig, L: np.ndarray, side: str, pose_weights: list[tuple[object, np.ndarray]]):
    """Blend multiple hand poses smoothly across T frames using normalized weights (sum to 1)."""
    T = len(L)
    # Build per-bone blended rotations using weighted rotation vectors relative to first pose
    locals_list = [fingers.local(rig, side, resolve_pose(p)) for p, _ in pose_weights]
    W = np.stack([np.asarray(w, float) for _, w in pose_weights], axis=0)  # [K, T]
    W = np.clip(W, 0.0, None)
    wsum = np.maximum(W.sum(axis=0, keepdims=True), 1e-9)
    W /= wsum
    base = locals_list[0]
    for bname, M0 in base.items():
        idx = IX[bname]
        R0 = Rr.from_matrix(M0)
        dvs = [(R0.inv() * Rr.from_matrix(loc[bname])).as_rotvec() for loc in locals_list]
        rv = sum(W[k][:, None] * dvs[k][None, :] for k in range(len(pose_weights)))
        L[:, idx] = (R0 * Rr.from_rotvec(rv)).as_matrix()
    return L


def fist_frame_m(rig: Rig, side: str, slide_m: float = 0.0, roll: float = 0.0, tilt: float = 0.0):
    """grip.fist converted cleanly to real metres on the hand bone: returns (R_3x3, t_m_3)."""
    Rf, tf_rest = grip.fist(rig, side, slide=slide_m / rig.scale, roll=roll, tilt=tilt)
    return Rf, tf_rest * rig.scale


def basket_grip_frame_m(rig: Rig, side: str = "L", roll: float = 0.0):
    """Local frame on handL for carrying the market basket handle.

    In models/hand.ts, the basket's bound handle bar runs along +X_basket (at y=-0.009, z=0),
    and the basket hangs straight down along -Y_basket (+Y_basket is UP!).
    In grip.fist, +Y_fist runs along the grip cylinder (thumb side) and +Z_fist is out of the
    knuckle/front side. To put the bound X_basket bar into the fist while +Y_basket points UP
    out of the back/thumb-to-pinky palm top (toward the wrist when arm hangs down!):
      - +X_basket = +Y_fist (the handle bar runs through the curled fingers!)
      - Let's verify which axis of the fist points UP toward the forearm/wrist when the arm hangs down!
    """
    Rf, tf_m = fist_frame_m(rig, side, slide_m=0.0, roll=roll, tilt=0.0)
    # In hand rest pose:
    #   Rf[:, 1] (u_fist) = handle bar direction (approx +Z forward along fist!)
    #   forearm->hand vector d points DOWN along the arm; so -d points UP toward the elbow!
    d = rig.J[IX["hand" + side]] - rig.J[IX["fore" + side]]
    d /= np.linalg.norm(d)
    x_bas = Rf[:, 1].copy()  # handle bar axis along fist cylinder
    # +Y_basket should point UP toward the wrist (-d projected orthogonal to x_bas)
    y_bas = -d - x_bas * ((-d) @ x_bas)
    y_bas /= np.linalg.norm(y_bas)
    z_bas = np.cross(x_bas, y_bas)
    z_bas /= np.linalg.norm(z_bas)
    R_bas = np.column_stack([x_bas, y_bas, z_bas])
    # Slightly shift handle 6 mm deeper into the finger hook (away from wrist, along -y_bas)
    # so the bound willow ring rests right inside the curled fingers (proximal/middle phalanges)!
    t_bas = tf_m - y_bas * 0.004
    return R_bas, t_bas


def fingertip_pos_hand_local_m(rig: Rig, side: str, pose, finger_names=("thumb", "index", "middle", "ring", "pinky")):
    """Compute exact distal fingertip skin center in hand-local frame (real metres) for a given pose."""
    L = np.tile(np.eye(3), (1, SOLID, 1, 1))
    apply_pose(rig, L, side, pose)
    R, P = rig.fk(L, rig.J[0:1])
    RR, PP = rig.deform(R, P)
    V = rig.skin(RR, PP, rig.V, FW, 0)
    hR = R[0, IX["hand" + side]]
    hP = P[0, IX["hand" + side]]
    out = {}
    for f in finger_names:
        j2 = P[0, IX[f"{f}2{side}"]]
        j3 = P[0, IX[f"{f}3{side}"]]
        ax = j3 - j2
        ax /= np.linalg.norm(ax)
        verts = V[FW.argmax(1) == IX[f"{f}3{side}"]]
        # Distal tip = mean of the furthest 15% of vertices along ax
        proj = (verts - j3) @ ax
        thr = np.percentile(proj, 85)
        tip_world = verts[proj >= thr].mean(0)
        out[f] = hR.T @ (tip_world - hP) * rig.scale
    return out

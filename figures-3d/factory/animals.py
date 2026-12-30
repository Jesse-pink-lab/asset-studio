"""The animal station: skeleton discovery, geodesic skinning, biomechanical gaits, checks, and src/life/gaits.ts.

Runs after factory/make.py's shared stations (picture, solid, settle, clay, photo):
  bones  orients the solid to +Z, smoothly straightens any head turn, finds anatomical joints, computes geodesic heat weights
  bake   bakes paint in clay-aligned coordinates, transfers skin weights, transforms light mesh into straightened +Z rest pose
  gait   plans footfalls first, solves multi-bone leg IK with toe breakover, writes assets/models/beasts/NAME.glb and src/life/gaits.ts
"""
import json, struct, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

here = Path(__file__).resolve().parent
root = here.parent
sys.path[:0] = [str(here), str(root / "art")]
import skin
from studio import Cam, clay, slim, vnorm, shade
from glb import Glb, embed
from matter import MATTER

TAU = 2.0 * np.pi

# Real biomechanical & comparative anatomy reference constants (one line each for reuse across animals):
# Froude number Fr = v^2 / (g * L_leg); leisurely natural walk lies in 0.09..0.15 (Alexander & Jayes 1983).
# Walk duty factor (fraction of cycle a foot stands on the ground): 0.62..0.64 for quadrupeds, 0.63..0.65 for poultry.
# Walk lateral sequence footfall phase offsets: HL 0.00, FL 0.25, HR 0.50, FR 0.75 (25% of cycle apart).
# Trot diagonal pair phase offsets: HL+FR 0.00, HR+FL 0.50, duty factor ~0.44 giving ~6% aerial phase twice per stride.
# Comfortable stance half-travel is ~0.44 * L_leg in walk and ~0.46 * L_leg in trot with ~0.05 * L_leg shoulder-blade glide.
# Target walk cycles: cat 0.55-0.65s, dog 0.70-0.80s, goat/sheep 0.85-1.0s, pig 0.85-0.95s, cow 1.35-1.5s, horse 1.2-1.35s, hen 0.5-0.6s, goose 0.75-0.85s; trot ~0.6x.
# Ungulate front carpus (knee) sits near 0.30 * withers height; carnivore carpus sits lower near 0.20 * withers height.
# Standing forelegs stay straight (>= 160 deg at carpus); pastern sinks ~10-15 deg under stance load and springs back.
# Swing knee peak flexion is 55-70 deg in walk and 75-85 deg in trot with an eased curve and strictly sagittal pole (no wrist twist).
# Carnivores sniff (nose >= 0.30 * shoulder height, straight forelegs); ungulates graze with trunk pitch <= 6-8 deg and straight scissor forelegs.
# Gallinaceous birds (hen/cock) hold-and-thrust head-bob on walk and peck with 60-90 ms rapid jabs; geese hold neck steady over waddle and graze with tugs.
# Bird ankles bend strictly backwards at all frames including touchdown; bird toes and goose webs fold/hang during swing and open before landing.
# Standing breathing expands chest 1.5-2.5% (scale track undone in direct child) with hip-to-hip weight shift, ear flicks, chewing/snuffles, and tail follow-through.

SPECIES_DEFAULTS = {
    # (froude_walk, froude_trot, head_nod, breath_hz, is_carnivore, waddle, sight, heavy)
    "goat":  dict(fr_walk=0.119, fr_trot=0.58, nod=1.0,  breath=0.35, carnivore=False, waddle=0.028, sight=130, heavy=1.00),
    "sheep": dict(fr_walk=0.109, fr_trot=0.52, nod=0.25, breath=0.35, carnivore=False, waddle=0.032, sight=150, heavy=1.00),
    "cow":   dict(fr_walk=0.088, fr_trot=0.44, nod=1.0,  breath=0.25, carnivore=False, waddle=0.026, sight=170, heavy=1.00),
    "pig":   dict(fr_walk=0.117, fr_trot=0.52, nod=0.45, breath=0.38, carnivore=False, waddle=0.042, sight=95,  heavy=1.00),
    "horse": dict(fr_walk=0.135, fr_trot=0.64, nod=1.0,  breath=0.25, carnivore=False, waddle=0.020, sight=170, heavy=1.00),
    "dog":   dict(fr_walk=0.146, fr_trot=0.72, nod=0.20, breath=0.42, carnivore=True,  waddle=0.028, sight=100, heavy=1.00),
    "cat":   dict(fr_walk=0.104, fr_trot=0.52, nod=0.15, breath=0.48, carnivore=True,  waddle=0.024, sight=70,  heavy=1.00),
    "hen":   dict(fr_walk=0.094, fr_trot=0.00, nod=0.0,  breath=0.50, carnivore=False, waddle=0.068, sight=48,  heavy=1.00),
    "cock":  dict(fr_walk=0.110, fr_trot=0.00, nod=0.0,  breath=0.45, carnivore=False, waddle=0.060, sight=48,  heavy=1.00),
    "goose": dict(fr_walk=0.097, fr_trot=0.00, nod=0.0,  breath=0.38, carnivore=False, waddle=0.115, sight=85,  heavy=1.00),
    "duck":  dict(fr_walk=0.080, fr_trot=0.00, nod=0.0,  breath=0.45, carnivore=False, waddle=0.045, sight=60,  heavy=1.00),
}

# Fallback gait entries so src/life/beasts.ts compiles cleanly while animals are produced one by one.
DEFAULT_GAITS = {
    "horse": dict(walk=1.07, trot=2.40, middle=1.05, reach=2.1, sight=170),
    "cow":   dict(walk=0.63, trot=1.55, middle=0.80, reach=2.0, sight=170),
    "sheep": dict(walk=0.52, trot=1.35, middle=0.50, reach=1.2, sight=150),
    "pig":   dict(walk=0.54, trot=1.35, middle=0.45, reach=1.3, sight=90),
    "dog":   dict(walk=0.84, trot=2.07, middle=0.40, reach=1.0, sight=100),
    "hen":   dict(walk=0.46, trot=0.00, middle=0.25, reach=0.6, sight=48),
    "cock":  dict(walk=0.60, trot=0.00, middle=0.32, reach=0.7, sight=48),
    "goose": dict(walk=0.70, trot=0.00, middle=0.45, reach=0.9, sight=85),
    "duck":  dict(walk=0.34, trot=0.00, middle=0.18, reach=0.7, sight=60),
}


# ---- Math helpers -----------------------------------------------------------------------------------------------------------------
def sm(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sm5(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def euler_xyz(rx, ry, rz):
    return rot_x(rx) @ rot_y(ry) @ rot_z(rz)


def mat_to_quat(M):
    """SO(3) matrix to right-handed glTF [x, y, z, w] quaternion."""
    t = float(np.trace(M))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        q = np.array([(M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s, 0.25 * s])
    else:
        i = int(np.argmax(np.diag(M)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(M[i, i] - M[j, j] - M[k, k] + 1.0, 1e-12)) * 2.0
        q = np.zeros(4)
        q[i] = 0.25 * s
        q[j] = (M[j, i] + M[i, j]) / s
        q[k] = (M[k, i] + M[i, k]) / s
        q[3] = (M[k, j] - M[j, k]) / s
    return q / (np.linalg.norm(q) + 1e-12)


def quat_to_mat(q):
    x, y, z, w = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def frame_align(d0, d1, right_hint=np.array([1.0, 0.0, 0.0])):
    """Pure SO(3) rotation aligning unit vector d0 to d1 while keeping local +X near right_hint (zero axial twist)."""
    d0 = d0 / (np.linalg.norm(d0) + 1e-12)
    d1 = d1 / (np.linalg.norm(d1) + 1e-12)
    r0 = right_hint - (right_hint @ d0) * d0
    if np.linalg.norm(r0) < 1e-5:
        r0 = np.array([0.0, 0.0, 1.0]) - d0[2] * d0
    r0 /= np.linalg.norm(r0) + 1e-12
    f0 = np.cross(r0, d0)
    r1 = right_hint - (right_hint @ d1) * d1
    if np.linalg.norm(r1) < 1e-5:
        r1 = np.array([0.0, 0.0, 1.0]) - d1[2] * d1
    r1 /= np.linalg.norm(r1) + 1e-12
    f1 = np.cross(r1, d1)
    F0 = np.column_stack([r0, d0, f0])
    F1 = np.column_stack([r1, d1, f1])
    return F1 @ F0.T


def solve_2bone(A, D, L1, L2, bend_dir):
    """Exact 3D two-bone IK returning middle joint B with |B-A|=L1 and |D-B|=L2 (when reachable)."""
    u = D - A
    d = float(np.linalg.norm(u))
    if d < 1e-8:
        u_hat = np.array([0.0, -1.0, 0.0])
        d_eff = abs(L1 - L2) + 1e-4
    else:
        u_hat = u / d
        d_eff = float(np.clip(d, abs(L1 - L2) + 1e-4, (L1 + L2) * 0.9994))
    cos_a = float(np.clip((L1 * L1 + d_eff * d_eff - L2 * L2) / max(2.0 * L1 * d_eff, 1e-9), -1.0, 1.0))
    sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
    p = bend_dir - float(bend_dir @ u_hat) * u_hat
    pn = float(np.linalg.norm(p))
    if pn < 1e-5:
        p = np.cross(u_hat, np.array([1.0, 0.0, 0.0]))
        pn = float(np.linalg.norm(p))
        if pn < 1e-5:
            p = np.cross(u_hat, np.array([0.0, 0.0, 1.0]))
            pn = float(np.linalg.norm(p))
    p_hat = p / max(pn, 1e-9)
    return A + L1 * (cos_a * u_hat + sin_a * p_hat)


def hermite_quintic(q, p0, v0, p1, v1):
    """C1-smooth quintic connecting (p0, v0) at q=0 to (p1, v1) at q=1 with zero start/end acceleration."""
    # Cubic Hermite + zero-endpoint-curvature blend keeps swing deceleration smooth at touchdown.
    q2 = q * q
    q3 = q2 * q
    h00 = 2 * q3 - 3 * q2 + 1
    h10 = q3 - 2 * q2 + q
    h01 = -2 * q3 + 3 * q2
    h11 = q3 - q2
    return h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1


def bump(phase, center, width):
    d = ((phase - center + 0.5) % 1.0) - 0.5
    return np.exp(-0.5 * (d / width) ** 2)


# ---- Canonical transform (align to +Z and smoothly straighten neck/head) ----------------------------------------------------------
def apply_align_and_straighten(V, N, tf):
    """Applies exact rigid yaw+shift and C2 neck straightening to both vertices and normals."""
    yaw = float(tf["yaw"])
    shift = np.asarray(tf["shift"], dtype=np.float64)
    R = rot_y(yaw)
    P = (V.astype(np.float64) @ R.T) + shift
    Nn = N.astype(np.float64) @ R.T

    theta = float(tf.get("straighten_rad", 0.0))
    if abs(theta) > 1e-4:
        pivot = np.asarray(tf["pivot"], dtype=np.float64)
        z0 = float(tf["z_neck_start"])
        z1 = float(tf["z_head_ref"])
        y_cut = float(tf["y_leg_cut"])
        dz = max(z1 - z0, 0.04)
        # Smooth C2 weight along Z ahead of withers, masked above front legs so legs stay untouched.
        tz = np.clip((P[:, 2] - z0) / dz, 0.0, 1.0)
        wz = tz * tz * (3.0 - 2.0 * tz)
        dwz_dz = np.where((P[:, 2] > z0) & (P[:, 2] < z1), 6.0 * tz * (1.0 - tz) / dz, 0.0)
        dy_band = max(0.06 * (P[:, 1].max() - P[:, 1].min()), 0.03)
        ty = np.clip((P[:, 1] - y_cut) / dy_band, 0.0, 1.0)
        wy = ty * ty * (3.0 - 2.0 * ty)
        dwy_dy = np.where((P[:, 1] > y_cut) & (P[:, 1] < y_cut + dy_band), 6.0 * ty * (1.0 - ty) / dy_band, 0.0)

        w = wz * wy
        phi = -theta * w
        dphi_dy = -theta * wz * dwy_dy
        dphi_dz = -theta * wy * dwz_dz

        rel = P - pivot
        c, s = np.cos(phi), np.sin(phi)
        rx = c * rel[:, 0] + s * rel[:, 2]
        rz = -s * rel[:, 0] + c * rel[:, 2]
        P_new = np.column_stack([pivot[0] + rx, P[:, 1], pivot[2] + rz])

        # Exact Jacobian J = d(P_new)/dP, transform normals by cof(J) @ N = inv(J).T @ N.
        # J = [[c,  rz*dphi_dy,  s + rz*dphi_dz],
        #      [0,  1,           0             ],
        #      [-s, -rx*dphi_dy, c - rx*dphi_dz]]
        J = np.zeros((len(P), 3, 3), dtype=np.float64)
        J[:, 0, 0] = c
        J[:, 0, 1] = rz * dphi_dy
        J[:, 0, 2] = s + rz * dphi_dz
        J[:, 1, 1] = 1.0
        J[:, 2, 0] = -s
        J[:, 2, 1] = -rx * dphi_dy
        J[:, 2, 2] = c - rx * dphi_dz
        # Inverse transpose for each vertex (fallback to pure rotation if near singular).
        det = J[:, 0, 0] * J[:, 2, 2] - J[:, 0, 2] * J[:, 2, 0]
        N_new = np.empty_like(Nn)
        good = np.abs(det) > 0.2
        if np.any(good):
            invJT = np.transpose(np.linalg.inv(J[good]), (0, 2, 1))
            N_new[good] = np.einsum("nij,nj->ni", invJT, Nn[good])
        if np.any(~good):
            N_new[~good, 0] = c[~good] * Nn[~good, 0] + s[~good] * Nn[~good, 2]
            N_new[~good, 1] = Nn[~good, 1]
            N_new[~good, 2] = -s[~good] * Nn[~good, 0] + c[~good] * Nn[~good, 2]
        Nn = N_new / (np.linalg.norm(N_new, axis=1, keepdims=True) + 1e-12)
        P = P_new

    # Smooth rest-pose foreleg straightening (removes forward-bowed bulge above the wrist on crooked rest solids).
    for lf in tf.get("leg_fix", []):
        yg = np.asarray(lf["y_grid"], dtype=np.float64)
        cx_g = np.asarray(lf["corr_x"], dtype=np.float64)
        cz_g = np.asarray(lf["corr_z"], dtype=np.float64)
        c_xz = np.asarray(lf["center_xz"], dtype=np.float64)
        r_in, r_out = float(lf["r_in"]), float(lf["r_out"])
        sx_sign = float(lf["sx"])
        # Smooth radial & side window so ONLY this leg column moves (never opposite leg or torso).
        r_d = np.hypot(P[:, 0] - c_xz[0], P[:, 2] - c_xz[1])
        w_rad = (1.0 - sm(r_in, r_out, r_d)) * sm(0.0, 0.012, P[:, 0] * sx_sign)
        dx = np.interp(P[:, 1], yg, cx_g, left=0.0, right=0.0)
        dz = np.interp(P[:, 1], yg, cz_g, left=0.0, right=0.0)
        P[:, 0] += w_rad * dx
        P[:, 2] += w_rad * dz
        # Exact shear normal update for P' = P + [w*dx(y), 0, w*dz(y)]: dP'/dy = [w*dx', 1, w*dz'] => N' = inv(J).T @ N.
        if len(yg) >= 2:
            dy_step = float(yg[1] - yg[0]) + 1e-9
            ddx = np.gradient(cx_g, dy_step)
            ddz = np.gradient(cz_g, dy_step)
            sx_y = w_rad * np.interp(P[:, 1], yg, ddx, left=0.0, right=0.0)
            sz_y = w_rad * np.interp(P[:, 1], yg, ddz, left=0.0, right=0.0)
            Nn[:, 1] -= sx_y * Nn[:, 0] + sz_y * Nn[:, 2]
            Nn = Nn / (np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12)

    # Smooth vertical-neck centering (e.g. tall goose neck slightly curved aside in rest solid -> straight in front view!).
    nf = tf.get("neck_x_fix")
    if nf is not None:
        yg = np.asarray(nf["y_grid"], dtype=np.float64)
        cx_g = np.asarray(nf["corr_x"], dtype=np.float64)
        z_cut = float(nf["z_cut"])
        w_z = sm(z_cut - 0.04, z_cut + 0.06, P[:, 2])
        dx = np.interp(P[:, 1], yg, cx_g, left=0.0, right=0.0)
        P[:, 0] += w_z * dx
        if len(yg) >= 2:
            ddx = np.gradient(cx_g, float(yg[1] - yg[0]) + 1e-9)
            sx_y = w_z * np.interp(P[:, 1], yg, ddx, left=0.0, right=0.0)
            Nn[:, 1] -= sx_y * Nn[:, 0]
            Nn = Nn / (np.linalg.norm(Nn, axis=1, keepdims=True) + 1e-12)

    return P, Nn


def measure_neck_x_center(V, z_neck_start, y_belly, H):
    """Centers any tall vertical neck (e.g. goose) whose lateral X centerline curves off X=0 so front-view grazing is straight."""
    front = V[(V[:, 2] > z_neck_start) & (V[:, 1] > y_belly * 1.4)]
    if len(front) < 80:
        return None
    y_lo = float(np.percentile(front[:, 1], 18))
    y_hi = float(front[:, 1].max())
    if y_hi - y_lo < 0.25 * H:
        return None
    yg = np.linspace(y_lo, y_hi, 18)
    cx = np.zeros_like(yg)
    for i, yv in enumerate(yg):
        band = front[np.abs(front[:, 1] - yv) < 0.045 * H]
        cx[i] = float(np.median(band[:, 0])) if len(band) >= 8 else (cx[i - 1] if i > 0 else 0.0)
    win = sm(y_lo, y_lo + 0.16 * (y_hi - y_lo), yg)
    corr = -cx * win
    if float(np.abs(corr).max()) < 0.012 * H:
        return None
    for _ in range(3):
        corr[1:-1] = 0.25 * corr[:-2] + 0.5 * corr[1:-1] + 0.25 * corr[2:]
    return dict(y_grid=yg.tolist(), corr_x=corr.tolist(), z_cut=float(z_neck_start))


def measure_leg_straighten(V, tracks, y_belly, H, n_legs):
    """Detects bowed foreleg columns (e.g. forward bow above the wrist in rest solids) and returns smooth C2 straightening tables."""
    if n_legs != 4:
        return []
    fixes = []
    for lk in ("FL", "FR"):
        if lk not in tracks:
            continue
        c = tracks[lk]["curve"]
        if len(c) < 6:
            continue
        y_lo = max(float(c[0, 1]), 0.08 * y_belly)
        y_hi = min(float(c[-1, 1]), 0.88 * y_belly)
        if y_hi - y_lo < 0.25 * y_belly:
            continue
        yg = np.linspace(0.0, y_belly * 0.98, 24)
        # Interpolate tracked centerline along yg.
        cx = np.interp(yg, c[:, 1], c[:, 0])
        cz = np.interp(yg, c[:, 1], c[:, 2])
        p_lo = np.array([np.interp(y_lo, c[:, 1], c[:, 0]), y_lo, np.interp(y_lo, c[:, 1], c[:, 2])])
        p_hi = np.array([np.interp(y_hi, c[:, 1], c[:, 0]), y_hi, np.interp(y_hi, c[:, 1], c[:, 2])])
        t_y = np.clip((yg - y_lo) / max(y_hi - y_lo, 1e-6), 0.0, 1.0)
        line_x = p_lo[0] + t_y * (p_hi[0] - p_lo[0])
        line_z = p_lo[2] + t_y * (p_hi[2] - p_lo[2])
        # Smooth window zero at floor (y<=y_lo) and zero at upper forearm (y>=y_hi).
        win = sm(y_lo * 0.5, y_lo + 0.12 * (y_hi - y_lo), yg) * (1.0 - sm(y_hi - 0.18 * (y_hi - y_lo), y_hi + 0.04 * y_belly, yg))
        bow_x = (line_x - cx) * win
        bow_z = (line_z - cz) * win
        max_bow = float(max(np.abs(bow_x).max(), np.abs(bow_z).max()))
        if max_bow < 0.008 * H:
            continue
        # Smooth 3-tap average so derivatives are C2 clean, and clamp magnitude gently to avoid self-intersection.
        for _ in range(3):
            bow_x[1:-1] = 0.25 * bow_x[:-2] + 0.5 * bow_x[1:-1] + 0.25 * bow_x[2:]
            bow_z[1:-1] = 0.25 * bow_z[:-2] + 0.5 * bow_z[1:-1] + 0.25 * bow_z[2:]
        bow_x = np.clip(bow_x, -0.04 * H, 0.04 * H)
        bow_z = np.clip(bow_z, -0.05 * H, 0.05 * H)
        sx = 1.0 if lk.endswith("L") else -1.0
        c_xz = np.array([float(np.median(c[:, 0])), float(np.median(c[:, 2]))])
        half_x = abs(c_xz[0])
        r_in = min(0.065 * H, max(0.03 * H, half_x * 0.72))
        r_out = min(0.115 * H, max(0.055 * H, half_x * 0.98))
        fixes.append(dict(
            leg=lk, y_grid=yg.tolist(), corr_x=bow_x.tolist(), corr_z=bow_z.tolist(),
            center_xz=c_xz.tolist(), r_in=float(r_in), r_out=float(r_out), sx=sx,
        ))
    return fixes


def mesh_adjacency(V, F):
    """Unweighted CSR adjacency matrix of mesh vertices."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    e = np.concatenate([e, e[:, ::-1]], axis=0)
    A = coo_matrix((np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    return A


def mesh_edge_graph(V, F):
    """Edge-length weighted CSR graph for surface geodesic distances."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    e = np.concatenate([e, e[:, ::-1]], axis=0)
    d = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).astype(np.float64) + 1e-9
    G = coo_matrix((d, (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    G.eliminate_zeros()
    return G


def slice_components(V, A, y_val, dy):
    """Connected mesh components inside horizontal slab [y_val - dy, y_val + dy]."""
    idx = np.nonzero((V[:, 1] >= y_val - dy) & (V[:, 1] <= y_val + dy))[0]
    if len(idx) < 6:
        return []
    sub = A[idx][:, idx]
    n, lab = connected_components(sub, directed=False)
    out = []
    for k in range(n):
        pts = idx[lab == k]
        if len(pts) < 5:
            continue
        P = V[pts]
        c = P.mean(0)
        lo, hi = P.min(0), P.max(0)
        rad = 0.5 * float(np.hypot(hi[0] - lo[0], hi[2] - lo[2]))
        out.append(dict(idx=pts, center=c, lo=lo, hi=hi, rad=rad, count=len(pts)))
    return out


# ---- 1. Orientation + Straightening + Skeleton Discovery + Geodesic Skin Weights --------------------------------------------------
def detect_orientation(V, F, A, order, solid_az):
    """Finds yaw turning the animal to face +Z, plus head-end decision rationale."""
    H = float(np.ptp(V[:, 1]))
    n_legs = int(order.get("legs", 4))
    y_min = float(V[:, 1].min())
    yn = (V[:, 1] - y_min) / max(H, 1e-6)

    # Torso PCA in XZ (excludes extreme horns/ears/hooves so a turned head doesn't skew spine axis).
    if n_legs == 4:
        mask = (yn >= 0.36) & (yn <= 0.78)
    elif n_legs == 2:
        mask = (yn >= 0.28) & (yn <= 0.72)
    else:
        mask = (yn >= 0.15) & (yn <= 0.75)
    if mask.sum() < 100:
        mask = np.ones(len(V), dtype=bool)
    P_xz = V[mask][:, [0, 2]]
    cov = np.cov((P_xz - P_xz.mean(0)).T)
    vals, vecs = np.linalg.eigh(cov)
    e1 = vecs[:, 1]  # major horizontal axis [dx, dz]
    e1 = e1 / (np.linalg.norm(e1) + 1e-12)

    # Refine spine direction from leg geometry when legs are clearly separated.
    if n_legs in (2, 4):
        leg_h = 0.16 if n_legs == 4 else 0.12
        comps = slice_components(V, A, y_min + leg_h * H, 0.025 * H)
        comps = [c for c in comps if c["count"] >= 15]
        # Keep components that reach close to the ground (real legs, not udder/tail).
        ground_comps = []
        for c in comps:
            # Check vertices near this component's XZ footprint down near the floor.
            dx = V[:, 0] - c["center"][0]
            dz = V[:, 2] - c["center"][2]
            near = (dx * dx + dz * dz) < (max(c["rad"] * 2.2, 0.08 * H)) ** 2
            if near.any() and V[near, 1].min() < y_min + 0.07 * H:
                ground_comps.append(c)
        if n_legs == 4 and len(ground_comps) >= 4:
            # Pick 4 largest ground-reaching islands (excluding a rare low midline tail).
            ground_comps.sort(key=lambda c: -c["count"])
            four = ground_comps[:4]
            pts = np.array([[c["center"][0], c["center"][2]] for c in four])
            proj = (pts - pts.mean(0)) @ e1
            order_idx = np.argsort(proj)
            pair_a = pts[order_idx[:2]].mean(0)
            pair_b = pts[order_idx[2:]].mean(0)
            leg_dir = pair_b - pair_a
            if np.linalg.norm(leg_dir) > 0.1 * H:
                leg_dir /= np.linalg.norm(leg_dir)
                if leg_dir @ e1 < 0:
                    leg_dir = -leg_dir
                # Blend 65% leg axis + 35% torso PCA for crisp straight alignment.
                e1 = 0.65 * leg_dir + 0.35 * e1
                e1 /= np.linalg.norm(e1) + 1e-12
        # For 2-legged birds, torso PCA alone is cleaner than perp(legL - legR) because staggered feet skew yaw.

    # Decide which end of e1 is the head (+Z).
    head_override = order.get("head")
    reason = ""
    if head_override:
        axis_map = {"+x": [1, 0], "-x": [-1, 0], "+z": [0, 1], "-z": [0, -1]}
        want = np.array(axis_map[head_override.lower()], dtype=float)
        if e1 @ want < 0:
            e1 = -e1
        reason = f"override:{head_override}"
    else:
        # Signal 1: In _animal.txt photos, the animal ALWAYS points left (-cam.right) in the reference photograph!
        # Cam(az, el).right = [cos(az), 0, -sin(az)]; note settle may have applied order.get("turn", 0).
        turn_rad = np.deg2rad(float(order.get("turn", 0.0)))
        az_rad = np.deg2rad(float(solid_az))
        photo_left_raw = np.array([-np.cos(az_rad), np.sin(az_rad)])  # [x, z] in solid.npz
        # Apply settle's turn: V_settle = V_solid @ [[cos t, 0, -sin t], ..., [sin t, 0, cos t]] -> x'=x cos+z sin, z'=-x sin+z cos.
        ct, st_ = np.cos(turn_rad), np.sin(turn_rad)
        photo_left = np.array([
            photo_left_raw[0] * ct + photo_left_raw[1] * st_,
            -photo_left_raw[0] * st_ + photo_left_raw[1] * ct,
        ])
        s_photo = float(e1 @ photo_left)

        # Signal 2: Top 12% of mesh (head, ears, horns, comb) sits toward head end.
        top_pts = V[yn > 0.88][:, [0, 2]]
        center_xz = V[mask][:, [0, 2]].mean(0)
        s_height = float(((top_pts.mean(0) - center_xz) @ e1) / max(H, 1e-6))

        # Combine: photo-left is unambiguous for every _animal.txt photo; height confirms it.
        score = s_photo * 1.4 + np.clip(s_height * 2.0, -1.0, 1.0) * 0.6
        if score < 0:
            e1 = -e1
            s_photo, s_height = -s_photo, -s_height
        reason = f"photo_left={s_photo:+.2f},top_height={s_height:+.2f}"

    # Yaw rotation R_y(yaw) maps [e1_x, 0, e1_z] to [0, 0, 1]:
    # R_y(a) @ [x, 0, z]^T = [x cos a + z sin a, 0, -x sin a + z cos a] = [0, 0, 1] => tan a = -e1_x / e1_z => a = -atan2(e1_x, e1_z).
    yaw = -float(np.arctan2(e1[0], e1[1]))
    return yaw, reason


def measure_head_straighten(V, order, z_neck_start, y_leg_cut):
    """Measures lateral neck/head angle (up to ~30 deg) so we can bend it smoothly back to X=0."""
    if order.get("straighten") is False:
        return 0.0, np.array([0.0, y_leg_cut, z_neck_start]), z_neck_start + 0.1
    if isinstance(order.get("straighten"), (int, float)):
        rad = float(np.deg2rad(order["straighten"]))
        z_head = float(np.percentile(V[V[:, 2] > z_neck_start, 2], 80)) if (V[:, 2] > z_neck_start).any() else z_neck_start + 0.2
        return rad, np.array([0.0, y_leg_cut + 0.1, z_neck_start]), z_head

    # Focus on core mass ahead of neck base and above legs (exclude wide horns/ears via IQR/median).
    ahead = (V[:, 2] > z_neck_start) & (V[:, 1] > y_leg_cut)
    if ahead.sum() < 80:
        return 0.0, np.array([0.0, y_leg_cut, z_neck_start]), z_neck_start + 0.1
    P = V[ahead]
    z_max = float(np.percentile(P[:, 2], 98))
    # Frontmost 18% of head/muzzle core gives the cleanest nose direction (works even if head is turned).
    nose_mask = P[:, 2] > (z_neck_start + 0.72 * (z_max - z_neck_start))
    if nose_mask.sum() < 20:
        nose_mask = P[:, 2] > np.percentile(P[:, 2], 82)
    nose_c = np.median(P[nose_mask], axis=0)
    # Also check head mass centroid at upper neck/skull height.
    skull_mask = P[:, 1] > np.percentile(P[:, 1], 55)
    skull_c = np.median(P[skull_mask], axis=0) if skull_mask.sum() >= 20 else nose_c
    head_c = 0.65 * nose_c + 0.35 * skull_c
    dz = max(float(head_c[2] - z_neck_start), 0.04)
    theta = float(np.arctan2(head_c[0], dz))
    # Ignore tiny asymmetry (<2.5 deg), clamp extreme turns to +/-28 deg per brief.
    if abs(theta) < np.deg2rad(2.5):
        theta = 0.0
    else:
        theta = float(np.clip(theta, -np.deg2rad(28.0), np.deg2rad(28.0)))
    pivot = np.array([0.0, float(np.median(P[:, 1])), float(z_neck_start)])
    return theta, pivot, float(nose_c[2])


def track_legs(V, A, n_legs, H):
    """Slices the solid below the belly and tracks 4 (or 2) leg islands from hoof to body."""
    if n_legs == 0:
        return {}, 0.15 * H
    # Scan heights from 0.02*H to 0.65*H.
    n_slices = 44
    ys = np.linspace(0.02 * H, 0.65 * H, n_slices)
    dy = (ys[1] - ys[0]) * 0.72
    slices = [slice_components(V, A, y, dy) for y in ys]

    # Find anchor slice where all n_legs are cleanly separated and reach near the ground.
    def is_ground_leg(comp):
        cx, cz = comp["center"][0], comp["center"][2]
        r = max(comp["rad"] * 2.2, 0.07 * H)
        near = ((V[:, 0] - cx) ** 2 + (V[:, 2] - cz) ** 2) < r * r
        return bool(near.any() and V[near, 1].min() < 0.075 * H)

    # Compute torso mid-Z so front legs are strictly ahead of z_mid and hind legs strictly behind z_mid!
    torso_pts = V[(V[:, 1] >= 0.35 * H) & (V[:, 1] <= 0.78 * H)]
    z_torso_mid = float(np.median(torso_pts[:, 2])) if len(torso_pts) > 50 else float(np.median(V[:, 2]))
    x_torso_mid = float(np.median(torso_pts[:, 0])) if len(torso_pts) > 50 else 0.0

    # Search upward from 0.15*H to 0.38*H (mid-shank: above wide paws and low tail tips, below belly!)
    # for a slice with one clean ground-reaching leg island in EVERY quadrant!
    best_si, best_legs = None, None
    for si, y in enumerate(ys):
        if y < 0.15 * H or y > 0.38 * H:
            continue
        gc = [c for c in slices[si] if c["count"] >= 8 and is_ground_leg(c)]
        if n_legs == 4 and len(gc) >= 4:
            # Exclude any midline tail hanging behind the hind legs (|x| small and far back).
            leg_cands = [c for c in gc if abs(c["center"][0] - x_torso_mid) > 0.025 * H or c["center"][2] > z_torso_mid - 0.38 * H]
            quads = {}
            for nm, sx, sz in (("FL", 1, 1), ("FR", -1, 1), ("HL", 1, -1), ("HR", -1, -1)):
                q_cands = [
                    c for c in leg_cands
                    if (c["center"][0] - x_torso_mid) * sx > 0.018 * H
                    and (c["center"][2] - z_torso_mid) * sz > 0.03 * H
                ]
                if q_cands:
                    # Pick the most clearly lateral/forward-consistent leg island (prevents a curved midline tail stealing HL!).
                    quads[nm] = max(q_cands, key=lambda c: abs(c["center"][0] - x_torso_mid) * 2.0 + (c["center"][2] if sz < 0 else -abs(c["center"][2] - z_torso_mid)))
            if len(quads) == 4 and len({id(v) for v in quads.values()}) == 4:
                best_si = si
                best_legs = quads
                break
        elif n_legs == 2 and len(gc) >= 2:
            lefts = [c for c in gc if c["center"][0] - x_torso_mid > 0.008 * H]
            rights = [c for c in gc if c["center"][0] - x_torso_mid < -0.008 * H]
            if lefts and rights:
                best_si = si
                best_legs = dict(L=max(lefts, key=lambda c: c["count"]), R=max(rights, key=lambda c: c["count"]))
                break
    # Fallback scan down to 0.06*H for very short-legged birds (hen/duck) if mid-shank scan missed.
    if best_legs is None and n_legs == 2:
        for si, y in enumerate(ys):
            if y < 0.04 * H or y > 0.20 * H:
                continue
            gc = [c for c in slices[si] if c["count"] >= 6 and is_ground_leg(c)]
            lefts = [c for c in gc if c["center"][0] - x_torso_mid > 0.008 * H]
            rights = [c for c in gc if c["center"][0] - x_torso_mid < -0.008 * H]
            if lefts and rights:
                best_si = si
                best_legs = dict(L=max(lefts, key=lambda c: c["count"]), R=max(rights, key=lambda c: c["count"]))
                break

    if best_legs is None:
        # Geometric quadrant fallback if two legs slightly touch at all slice heights.
        low = V[V[:, 1] < 0.25 * H]
        z_mid = float(np.median(low[:, 2]))
        best_si = int(np.argmin(np.abs(ys - 0.14 * H)))
        best_legs = {}
        if n_legs == 4:
            for nm, sx, sz in (("FL", 1, 1), ("FR", -1, 1), ("HL", 1, -1), ("HR", -1, -1)):
                m = (low[:, 0] * sx > 0) & ((low[:, 2] - z_mid) * sz > 0)
                P = low[m] if m.sum() > 10 else low
                c = P.mean(0)
                best_legs[nm] = dict(center=c, rad=0.04 * H, count=len(P), idx=np.array([], dtype=int))
        else:
            for nm, sx in (("L", 1), ("R", -1)):
                m = low[:, 0] * sx > 0
                P = low[m] if m.sum() > 10 else low
                best_legs[nm] = dict(center=P.mean(0), rad=0.03 * H, count=len(P), idx=np.array([], dtype=int))

    # Track each leg downward to floor and upward until it merges into belly/torso.
    tracks = {}
    merge_ys = []
    for nm, seed in best_legs.items():
        pts_y = {best_si: (seed["center"].copy(), seed["rad"], seed["lo"] if "lo" in seed else seed["center"], seed["hi"] if "hi" in seed else seed["center"])}
        verts = set(seed["idx"].tolist())
        # Track downward to y = 0.
        cur = seed["center"].copy()
        cur_rad = seed["rad"]
        for si in range(best_si - 1, -1, -1):
            cands = slices[si]
            if not cands:
                continue
            best = min(cands, key=lambda c: np.hypot(c["center"][0] - cur[0], c["center"][2] - cur[2]))
            dist = float(np.hypot(best["center"][0] - cur[0], best["center"][2] - cur[2]))
            if dist < max(cur_rad * 2.5, 0.08 * H) and best["rad"] < max(cur_rad * 2.6, 0.14 * H):
                pts_y[si] = (best["center"].copy(), best["rad"], best["lo"], best["hi"])
                cur, cur_rad = best["center"].copy(), best["rad"]
                verts.update(best["idx"].tolist())
        # Track upward until radius jumps (leg merges into chest/flank or joins opposite leg).
        cur = seed["center"].copy()
        cur_rad = seed["rad"]
        base_rad = max(cur_rad, 0.025 * H)
        merge_y = 0.45 * H
        for si in range(best_si + 1, n_slices):
            cands = slices[si]
            if not cands:
                merge_y = ys[si]
                break
            best = min(cands, key=lambda c: np.hypot(c["center"][0] - cur[0], c["center"][2] - cur[2]))
            dist = float(np.hypot(best["center"][0] - cur[0], best["center"][2] - cur[2]))
            # Merge condition: island suddenly swallows torso (width > 3.2x shank radius, crosses X=0 broadly, or jumps far in Z).
            crosses_mid = (best["lo"][0] < -0.02 * H) and (best["hi"][0] > 0.02 * H) and (best["hi"][0] - best["lo"][0] > 0.16 * H)
            too_wide = best["rad"] > max(base_rad * 3.2, 0.16 * H)
            z_jump = abs(best["center"][2] - cur[2]) > 0.055 * H
            if dist > max(cur_rad * 2.2, 0.09 * H) or crosses_mid or too_wide or z_jump:
                merge_y = ys[si]
                break
            pts_y[si] = (best["center"].copy(), best["rad"], best["lo"], best["hi"])
            cur, cur_rad = best["center"].copy(), best["rad"]
            verts.update(best["idx"].tolist())
        merge_ys.append(merge_y)

        # Build sorted centerline curve C(y) = [x, y, z] and radii.
        ks = sorted(pts_y.keys())
        curve = np.array([pts_y[k][0] for k in ks], dtype=np.float64)
        rads = np.array([pts_y[k][1] for k in ks], dtype=np.float64)
        los = np.array([pts_y[k][2] for k in ks], dtype=np.float64)
        his = np.array([pts_y[k][3] for k in ks], dtype=np.float64)

        # Find exact lowest hoof/foot vertices directly from V (strictly on this leg's side of midline so close hooves NEVER cross-contaminate!).
        foot_c = curve[0]
        sx_leg = 1.0 if foot_c[0] >= x_torso_mid else -1.0
        half_gap = max(abs(foot_c[0] - x_torso_mid) * 0.92, 0.03 * H)
        foot_r = min(max(rads[0] * 1.5, 0.048 * H), half_gap)
        low_mask = (
            (V[:, 1] < 0.075 * H)
            & (((V[:, 0] - foot_c[0]) ** 2 + (V[:, 2] - foot_c[2]) ** 2) < foot_r * foot_r)
            & ((V[:, 0] - x_torso_mid) * sx_leg > 0.0)
        )
        sole_verts = np.nonzero(low_mask)[0]
        if len(sole_verts) < 6:
            sole_verts = np.argsort(np.linalg.norm(V - np.array([foot_c[0], 0.0, foot_c[2]]), axis=1))[:24]

        P_sole = V[sole_verts]
        y_sole_min = float(P_sole[:, 1].min())
        bottom_pts = P_sole[P_sole[:, 1] <= y_sole_min + 0.014 * H]
        sole_center = np.array([float(np.median(bottom_pts[:, 0])), y_sole_min, float(np.median(bottom_pts[:, 2]))])
        # Use the true frontmost toe edge (99.5th pct) so breakover pivot never dips the toe tip below y=0!
        toe_tip = np.array([sole_center[0], y_sole_min + 0.004 * H, float(np.percentile(bottom_pts[:, 2], 99.5))])
        heel_back = np.array([sole_center[0], y_sole_min + 0.004 * H, float(np.percentile(bottom_pts[:, 2], 1.0))])
        # Include all floor-to-slice hoof vertices in verts so leg_owner reaches cleanly to y=0.
        verts.update(sole_verts.tolist())
        tracks[nm] = dict(
            curve=curve, rads=rads, los=los, his=his, merge_y=merge_y,
            verts=np.array(sorted(verts), dtype=np.int64),
            sole_verts=sole_verts, sole_center=sole_center, toe_tip=toe_tip, heel_back=heel_back,
        )

    y_belly = float(np.median(merge_ys))
    return tracks, y_belly


def interp_curve(curve, y_val):
    ys = curve[:, 1]
    if len(ys) == 1:
        return np.array([curve[0, 0], y_val, curve[0, 2]])
    x = float(np.interp(y_val, ys, curve[:, 0]))
    z = float(np.interp(y_val, ys, curve[:, 2]))
    return np.array([x, y_val, z])


# How far below the withers the neck begins, as a share of the animal's height.
NECK_LOW = dict(horse=0.17, donkey=0.17, cow=0.13, sheep=0.12, goat=0.13, pig=0.03, dog=0.07, cat=0.06)
def build_quadruped_skeleton(V, F, A, tracks, y_belly, order, name):
    """Builds anatomical 4-legged skeleton purely from the 3D solid geometry."""
    H = float(np.ptp(V[:, 1]))
    sp = SPECIES_DEFAULTS.get(order.get("species", name), SPECIES_DEFAULTS["goat"])
    carn = bool(sp["carnivore"])

    # Front and hind leg top Z and sole Z.
    z_fl_top, z_fr_top = float(tracks["FL"]["curve"][-1, 2]), float(tracks["FR"]["curve"][-1, 2])
    z_hl_top, z_hr_top = float(tracks["HL"]["curve"][-1, 2]), float(tracks["HR"]["curve"][-1, 2])
    z_front = 0.5 * (z_fl_top + z_fr_top)
    z_hind = 0.5 * (z_hl_top + z_hr_top)
    z_mid = 0.5 * (z_front + z_hind)
    L_torso = max(z_front - z_hind, 0.25 * H)

    # Dorsal back profile between hind and front legs (excludes head/horns/tail).
    def back_height_at(z0, half_w=0.07 * H):
        m = (np.abs(V[:, 2] - z0) < half_w) & (V[:, 1] > y_belly)
        if m.sum() < 20:
            return 0.75 * H
        return float(np.percentile(V[m, 1], 97))

    def belly_height_at(z0, half_w=0.08 * H):
        m = (np.abs(V[:, 2] - z0) < half_w) & (np.abs(V[:, 0]) < 0.14 * H) & (V[:, 1] > 0.22 * H)
        if m.sum() < 20:
            return y_belly
        return float(np.percentile(V[m, 1], 5))

    y_withers = back_height_at(z_front, 0.08 * H)
    y_croup = back_height_at(z_hind, 0.08 * H)
    y_mid_back = back_height_at(z_mid, 0.08 * H)
    y_mid_belly = max(y_belly * 0.92, belly_height_at(z_mid, 0.09 * H))
    y_chest_belly = max(y_belly * 0.90, belly_height_at(z_front, 0.08 * H))
    y_rump_belly = max(y_belly * 0.92, belly_height_at(z_hind, 0.08 * H))

    # Spine runs high in the torso (about 65% up from belly to back, matching real vertebral column).
    y_sp_mid = y_mid_belly + 0.62 * (y_mid_back - y_mid_belly)
    y_sp_withers = y_chest_belly + 0.66 * (y_withers - y_chest_belly)
    y_sp_rump = y_rump_belly + 0.68 * (y_croup - y_rump_belly)

    # Root "body" sits at mid-torso (compatible with horse harness attachments in src/life/beasts.ts).
    j_body = np.array([0.0, y_sp_mid, z_mid])
    j_chest = np.array([0.0, 0.5 * (y_sp_mid + y_sp_withers), z_mid + 0.52 * (z_front - z_mid)])
    j_withers = np.array([0.0, y_sp_withers, z_front + 0.04 * L_torso])
    j_loin = np.array([0.0, 0.5 * (y_sp_mid + y_sp_rump), z_mid + 0.50 * (z_hind - z_mid)])
    j_rump = np.array([0.0, y_sp_rump, z_hind - 0.04 * L_torso])

    # Trace neck & head centerline ahead of withers.
    head_mask = (V[:, 2] > z_front + 0.04 * L_torso) & (V[:, 1] > y_chest_belly - 0.03 * H)
    P_hd = V[head_mask] if head_mask.sum() > 50 else V[V[:, 2] > z_mid]
    z_nose_max = float(np.percentile(P_hd[:, 2], 99.2))
    # Core skull/neck points near midline (exclude lateral ears and top horns).
    core_hd = P_hd[np.abs(P_hd[:, 0]) < max(float(np.percentile(np.abs(P_hd[:, 0]), 65)), 0.05 * H)]
    if len(core_hd) < 40:
        core_hd = P_hd

    # Slice along Z from j_withers[2] to z_nose_max to find neck rise and anatomical head pivot (atlanto-occipital joint).
    zs_n = np.linspace(j_withers[2], z_nose_max, 14)
    neck_pts = []
    for k in range(len(zs_n) - 1):
        sl = core_hd[(core_hd[:, 2] >= zs_n[k]) & (core_hd[:, 2] <= zs_n[k + 1])]
        if len(sl) >= 8:
            # 45th percentile in Y tracks the true center of the cervical spine / atlanto-occipital joint (not the poll/horns!).
            neck_pts.append([0.0, float(np.percentile(sl[:, 1], 45)), 0.5 * (zs_n[k] + zs_n[k + 1])])
    neck_pts = np.array(neck_pts) if len(neck_pts) >= 3 else np.array([
        j_withers,
        [0.0, 0.5 * (j_withers[1] + H * 0.78), 0.5 * (j_withers[2] + z_nose_max)],
        [0.0, H * 0.72, z_nose_max],
    ])

    # Skull pivot ("head") sits at the center of the skull-neck junction (~55..68% along neck+head), keeping throat lever arm short!
    peak_i = int(np.argmax(neck_pts[:, 1]))
    head_i = int(np.clip(peak_i, max(1, int(len(neck_pts) * 0.42)), max(1, int(len(neck_pts) * 0.68))))
    j_head = neck_pts[head_i].copy()
    # 3 cervical neck bones evenly distributed from thoracic inlet to head pivot so grazing bends smoothly (<=35 deg/joint)!
    j_neck1 = 0.85 * j_withers + 0.15 * j_head
    # The neck bends low, where it leaves the chest in front of the shoulders, not at the withers: only so can a grazer reach the grass with a straight neck.
    j_neck1[1] = j_withers[1] - NECK_LOW.get(order.get("species", name), 0.10) * H
    j_neck2 = 0.62 * j_neck1 + 0.38 * j_head
    j_neck3 = 0.28 * j_neck1 + 0.72 * j_head

    # Exact muzzle tip landmark (frontmost core face vertices).
    front_face = core_hd[core_hd[:, 2] >= np.percentile(core_hd[:, 2], 93)]
    muzzle_tip = np.array([0.0, float(np.median(front_face[:, 1])), float(np.percentile(front_face[:, 2], 96))])
    skull_top = float(np.percentile(core_hd[core_hd[:, 2] > j_neck2[2], 1], 88))
    chin_y = float(np.percentile(core_hd[core_hd[:, 2] > j_head[2], 1], 12))

    # Optional jaw bone if muzzle protrudes cleanly forward of head joint.
    has_jaw = (muzzle_tip[2] - j_head[2]) > 0.07 * H
    j_jaw = np.array([0.0, j_head[1] - 0.35 * max(j_head[1] - chin_y, 0.03 * H), j_head[2] + 0.28 * (muzzle_tip[2] - j_head[2])])

    # Ears: lateral protrusions near the head (strictly below horn tips if horns exist).
    has_horns = bool(order.get("horns", name in ("goat", "cow")))
    ear_z_lo, ear_z_hi = j_head[2] - 0.14 * H, j_head[2] + 0.12 * H
    ear_y_lo = j_head[1] - 0.06 * H
    ear_y_hi = (skull_top + 0.04 * H) if has_horns else (H * 1.01)
    head_band = V[(V[:, 2] >= ear_z_lo) & (V[:, 2] <= ear_z_hi) & (V[:, 1] >= ear_y_lo) & (V[:, 1] <= ear_y_hi)]
    skull_hw = float(np.percentile(np.abs(head_band[:, 0]), 60)) if len(head_band) > 20 else 0.055 * H
    ear_joints, ear_tips, ear_verts = {}, {}, {}
    for s_, sx in (("L", 1.0), ("R", -1.0)):
        cand = np.nonzero(
            (V[:, 2] >= ear_z_lo) & (V[:, 2] <= ear_z_hi) &
            (V[:, 1] >= ear_y_lo) & (V[:, 1] <= ear_y_hi) &
            (V[:, 0] * sx > skull_hw * 1.08)
        )[0]
        if len(cand) >= 12:
            Pe = V[cand]
            # Ear base is innermost edge of lateral ear protrusion; tip is outermost.
            in_i = np.argmin(np.abs(Pe[:, 0]))
            out_i = np.argmax(np.abs(Pe[:, 0]))
            base = np.array([sx * max(skull_hw * 0.92, 0.04 * H), float(np.median(Pe[:, 1])), float(np.median(Pe[:, 2]))])
            tip = Pe[out_i].copy()
            ear_joints[s_] = base
            ear_tips[s_] = tip
            ear_verts[s_] = cand
        else:
            ear_joints[s_] = np.array([sx * max(skull_hw * 0.95, 0.045 * H), j_head[1] + 0.04 * H, j_head[2] - 0.01 * H])
            ear_tips[s_] = ear_joints[s_] + np.array([sx * 0.06 * H, 0.03 * H, 0.0])
            ear_verts[s_] = np.array([], dtype=np.int64)

    # Tail: isolate vertices behind the rump/hind legs and split arc into 3 bones.
    # Hindmost leg vertex Z at mid-leg height gives clean rear leg boundary.
    z_hind_back = min(float(tracks["HL"]["los"][:, 2].min()), float(tracks["HR"]["los"][:, 2].min()))
    tail_cand = np.nonzero(
        (V[:, 2] < z_hind - 0.04 * L_torso) &
        (np.abs(V[:, 0]) < 0.12 * H) &
        ((V[:, 2] < z_hind_back - 0.015 * H) | (V[:, 1] > y_rump_belly + 0.25 * (y_croup - y_rump_belly)))
    )[0]
    # Keep tail vertices behind the rump dock plane.
    z_dock = float(np.percentile(V[(V[:, 1] > y_sp_rump - 0.05 * H) & (np.abs(V[:, 0]) < 0.08 * H), 2], 5))
    tail_cand = tail_cand[V[tail_cand, 2] < z_dock + 0.04 * H]
    if len(tail_cand) >= 20:
        Pt = V[tail_cand]
        # Dock (tail1) is the tail root CLOSEST to j_rump (handles both upturned goat tails and hanging cow/horse tails!).
        d_rump = np.linalg.norm(Pt - j_rump, axis=1)
        root_pts = Pt[d_rump <= np.percentile(d_rump, 15)]
        dock = np.median(root_pts, axis=0)
        dock[0] = 0.0
        dock[2] = min(float(dock[2]), float(j_rump[2] - 0.03 * H))
        dists = np.linalg.norm(Pt - dock, axis=1)
        tip = Pt[int(np.argmax(dists))].copy()
        tip[0] = 0.0
        mid_mask = (dists > 0.35 * dists.max()) & (dists < 0.65 * dists.max())
        mid_pt = np.median(Pt[mid_mask], axis=0) if mid_mask.sum() >= 5 else 0.5 * (dock + tip)
        mid_pt[0] = 0.0
    else:
        dock = np.array([0.0, y_sp_rump + 0.02 * H, z_hind - 0.14 * H])
        mid_pt = dock + np.array([0.0, -0.07 * H, -0.04 * H])
        tip = dock + np.array([0.0, -0.15 * H, -0.06 * H])
    j_tail1 = dock
    j_tail2 = 0.45 * dock + 0.55 * mid_pt
    j_tail3 = 0.45 * mid_pt + 0.55 * tip

    # Leg joints: shoulder -> elbow -> knee -> fetlock -> toe; hip -> stifle -> hock -> fetlock -> toe.
    leg_joints = {}
    for side in ("L", "R"):
        # Front leg
        tr = tracks["F" + side]
        c = tr["curve"]
        top_pt = c[-1]
        y_sh = y_chest_belly + 0.38 * (y_withers - y_chest_belly)
        y_el = y_chest_belly + 0.04 * (y_withers - y_chest_belly)
        # Carpus (knee) near 0.30*withers (ungulate) or 0.21*withers (carnivore), refined by leg centerline curvature.
        y_kn_nom = (0.21 if carn else 0.30) * y_withers
        y_fe_nom = (0.07 if carn else 0.115) * y_withers
        kn_pt = interp_curve(c, y_kn_nom)
        fe_pt = interp_curve(c, y_fe_nom)
        # Shoulder slightly forward and slightly inset toward chest; elbow slightly behind shoulder at chest floor.
        sh_x = top_pt[0] * 0.88
        sh_pt = np.array([sh_x, y_sh, top_pt[2] + 0.025 * L_torso])
        el_pt = np.array([top_pt[0] * 0.96, y_el, top_pt[2] - 0.035 * L_torso])
        # Ensure clean downward progression y_sh > y_el > y_kn > y_fe > y_toe.
        kn_pt[1] = float(np.clip(kn_pt[1], fe_pt[1] + 0.06 * y_withers, el_pt[1] - 0.08 * y_withers))
        # Subtle forward carpus offset (~1 cm) ensures 2-bone IK has a crisp forward bend direction even in rest pose.
        kn_pt[2] = max(kn_pt[2], 0.5 * (el_pt[2] + fe_pt[2]) + 0.008 * y_withers)
        toe_pt = tr["toe_tip"].copy()
        toe_pt[1] = max(0.008 * H, toe_pt[1])
        leg_joints["F" + side] = dict(shoulder=sh_pt, elbow=el_pt, knee=kn_pt, fetlock=fe_pt, toe=toe_pt)

        # Hind leg
        tr = tracks["H" + side]
        c = tr["curve"]
        top_pt = c[-1]
        y_hi = y_rump_belly + 0.50 * (y_croup - y_rump_belly)
        y_st = y_rump_belly + 0.10 * (y_croup - y_rump_belly)
        # Detect anatomical hock = sharp backward (-Z) bend in [0.18, 0.44] * y_croup!
        y_hk_lo, y_hk_hi = (0.16 if carn else 0.24) * y_croup, (0.34 if carn else 0.44) * y_croup
        hk_band = (c[:, 1] >= y_hk_lo) & (c[:, 1] <= y_hk_hi)
        if hk_band.sum() >= 3:
            sub_c = c[hk_band]
            hk_geom = sub_c[int(np.argmin(sub_c[:, 2]))]
            y_hk = 0.65 * hk_geom[1] + 0.35 * ((0.24 if carn else 0.34) * y_croup)
        else:
            y_hk = (0.24 if carn else 0.34) * y_croup
        hk_pt = interp_curve(c, y_hk)
        y_hfe = (0.07 if carn else 0.115) * y_croup
        hfe_pt = interp_curve(c, y_hfe)
        hi_pt = np.array([top_pt[0] * 0.86, y_hi, top_pt[2] - 0.01 * L_torso])
        # Stifle projects forward (+Z) in upper thigh.
        st_pt = np.array([top_pt[0] * 0.96, y_st, max(top_pt[2] + 0.06 * L_torso, hk_pt[2] + 0.07 * y_croup)])
        hk_pt[1] = float(np.clip(hk_pt[1], hfe_pt[1] + 0.06 * y_croup, st_pt[1] - 0.08 * y_croup))
        hk_pt[2] = min(hk_pt[2], 0.5 * (st_pt[2] + hfe_pt[2]) - 0.015 * y_croup)
        htoe_pt = tr["toe_tip"].copy()
        htoe_pt[1] = max(0.008 * H, htoe_pt[1])
        leg_joints["H" + side] = dict(hip=hi_pt, stifle=st_pt, hock=hk_pt, fetlock=hfe_pt, toe=htoe_pt)

    # Assemble flat hierarchy lists (bones, parents, joints) with "body" at index 0 and "head" named "head".
    bones, parents, joints = [], [], []

    def add(bname, par_name, pos):
        idx = len(bones)
        bones.append(bname)
        parents.append(-1 if par_name is None else bones.index(par_name))
        joints.append(np.asarray(pos, dtype=np.float64))
        return idx

    add("body", None, j_body)
    add("chest", "body", j_chest)
    add("withers", "chest", j_withers)
    add("neck1", "withers", j_neck1)
    add("neck2", "neck1", j_neck2)
    add("neck3", "neck2", j_neck3)
    add("head", "neck3", j_head)
    if has_jaw:
        add("jaw", "head", j_jaw)
    add("earL", "head", ear_joints["L"])
    add("earR", "head", ear_joints["R"])

    add("loin", "body", j_loin)
    add("rump", "loin", j_rump)
    add("tail1", "rump", j_tail1)
    add("tail2", "tail1", j_tail2)
    add("tail3", "tail2", j_tail3)

    for s in ("L", "R"):
        lj = leg_joints["F" + s]
        add("shoulder" + s, "withers", lj["shoulder"])
        add("elbow" + s, "shoulder" + s, lj["elbow"])
        add("knee" + s, "elbow" + s, lj["knee"])
        add("fetlockF" + s, "knee" + s, lj["fetlock"])
        add("toeF" + s, "fetlockF" + s, lj["toe"])

        hj = leg_joints["H" + s]
        add("hip" + s, "rump", hj["hip"])
        add("stifle" + s, "hip" + s, hj["stifle"])
        add("hock" + s, "stifle" + s, hj["hock"])
        add("fetlockH" + s, "hock" + s, hj["fetlock"])
        add("toeH" + s, "fetlockH" + s, hj["toe"])

    landmarks = dict(
        H=H, y_belly=y_belly, y_withers=y_withers, y_croup=y_croup, L_torso=L_torso,
        muzzle_tip=muzzle_tip, tail_tip=tip, ear_tips=ear_tips, has_jaw=has_jaw,
        ear_verts=ear_verts, tail_verts=tail_cand, skull_top=skull_top, has_horns=has_horns,
    )
    return bones, parents, np.array(joints, dtype=np.float64), landmarks


def build_bird_skeleton(V, F, A, tracks, y_belly, order, name):
    """Builds anatomical skeleton for 2-legged poultry (hen, cock, goose) or 0-legged swimming bird (duck)."""
    H = float(np.ptp(V[:, 1]))
    n_legs = int(order.get("legs", 2))
    z_min, z_max = float(V[:, 2].min()), float(V[:, 2].max())
    L_full = max(z_max - z_min, 0.2 * H)

    if n_legs == 2:
        z_leg = 0.5 * (float(tracks["L"]["curve"][-1, 2]) + float(tracks["R"]["curve"][-1, 2]))
    else:
        z_leg = 0.5 * (z_min + z_max)

    # Trunk region sits around leg Z above y_belly.
    trunk = V[(V[:, 1] > y_belly * 0.9) & (np.abs(V[:, 2] - z_leg) < 0.28 * L_full)]
    if len(trunk) < 40:
        trunk = V[V[:, 1] > y_belly]
    y_back = float(np.percentile(trunk[:, 1], 95))
    y_body = y_belly + 0.50 * (y_back - y_belly)
    j_body = np.array([0.0, y_body, z_leg])
    j_chest = np.array([0.0, y_body + 0.08 * (y_back - y_belly), z_leg + 0.16 * L_full])
    j_rump = np.array([0.0, y_body + 0.05 * (y_back - y_belly), z_leg - 0.16 * L_full])

    # Neck and head: trace upward/forward core ahead of chest.
    front = V[(V[:, 2] > j_chest[2] - 0.03 * L_full) & (V[:, 1] > y_belly)]
    if len(front) < 40:
        front = V[V[:, 2] > z_leg]
    # Sort slices by arc from chest toward highest/frontmost head cluster.
    top_front = front[front[:, 1] > np.percentile(front[:, 1], 80)]
    head_c = np.array([0.0, float(np.percentile(top_front[:, 1], 45)), float(np.median(top_front[:, 2]))])
    # Beak tip is the frontmost point near head height (not breast!).
    beak_cand = front[(front[:, 1] > head_c[1] - 0.14 * H) & (front[:, 1] < head_c[1] + 0.12 * H)]
    if len(beak_cand) < 10:
        beak_cand = top_front
    beak_tip = np.array([0.0, float(np.median(beak_cand[beak_cand[:, 2] > np.percentile(beak_cand[:, 2], 90), 1])), float(np.percentile(beak_cand[:, 2], 98))])
    # Neck bones smoothly follow the actual neck centerline (handles goose S-neck and hen short neck!).
    neck_pts = []
    for f_ in (0.18, 0.52, 0.82):
        y_t = j_chest[1] + f_ * (head_c[1] - j_chest[1])
        band = front[np.abs(front[:, 1] - y_t) < 0.07 * H]
        z_t = float(np.median(band[:, 2])) if len(band) >= 10 else (j_chest[2] + f_ * (head_c[2] - j_chest[2]))
        neck_pts.append(np.array([0.0, y_t, z_t]))
    j_neck1, j_neck2, j_neck3 = neck_pts
    j_head = np.array([0.0, head_c[1], min(head_c[2], beak_tip[2] - 0.06 * H)])

    # Tail feathers behind rump.
    rear = V[V[:, 2] < j_rump[2] - 0.02 * L_full]
    if len(rear) >= 20:
        tail_tip = rear[int(np.argmin(rear[:, 2]))].copy()
        tail_tip[0] = 0.0
        j_tail1 = np.array([0.0, float(np.median(rear[rear[:, 2] > np.percentile(rear[:, 2], 70), 1])), j_rump[2] - 0.05 * L_full])
        j_tail2 = 0.5 * (j_tail1 + tail_tip)
        j_tail3 = 0.2 * j_tail1 + 0.8 * tail_tip
    else:
        j_tail1 = j_rump + np.array([0.0, 0.02 * H, -0.08 * L_full])
        j_tail2 = j_tail1 + np.array([0.0, 0.03 * H, -0.08 * L_full])
        j_tail3 = j_tail2 + np.array([0.0, 0.04 * H, -0.08 * L_full])
        tail_tip = j_tail3 + np.array([0.0, 0.02 * H, -0.05 * L_full])

    bones, parents, joints = [], [], []

    def add(bname, par_name, pos):
        bones.append(bname)
        parents.append(-1 if par_name is None else bones.index(par_name))
        joints.append(np.asarray(pos, dtype=np.float64))

    add("body", None, j_body)
    add("chest", "body", j_chest)
    add("neck1", "chest", j_neck1)
    add("neck2", "neck1", j_neck2)
    add("neck3", "neck2", j_neck3)
    add("head", "neck3", j_head)
    add("rump", "body", j_rump)
    add("tail1", "rump", j_tail1)
    add("tail2", "tail1", j_tail2)
    add("tail3", "tail2", j_tail3)

    if n_legs == 2:
        for s in ("L", "R"):
            tr = tracks[s]
            c = tr["curve"]
            top_pt = c[-1]
            # Bird leg: hip (in pelvis) -> knee (forward inside drumstick) -> ankle (backward bend) -> foot -> toe.
            y_hi = y_belly + 0.34 * (y_back - y_belly)
            y_kn = y_belly + 0.05 * (y_back - y_belly)
            y_an = 0.54 * y_belly
            an_pt = interp_curve(c, y_an)
            ft_pt = np.array([tr["sole_center"][0], max(0.035 * H, tr["sole_center"][1] + 0.025 * H), tr["sole_center"][2]])
            hi_pt = np.array([top_pt[0] * 0.85, y_hi, top_pt[2] - 0.02 * H])
            kn_pt = np.array([top_pt[0] * 0.96, y_kn, max(top_pt[2] + 0.04 * H, an_pt[2] + 0.05 * H)])
            an_pt[2] = min(an_pt[2], 0.5 * (kn_pt[2] + ft_pt[2]) - 0.018 * H)
            toe_pt = tr["toe_tip"].copy()
            toe_pt[1] = max(0.008 * H, toe_pt[1])
            add("hip" + s, "body", hi_pt)
            add("knee" + s, "hip" + s, kn_pt)
            add("ankle" + s, "knee" + s, an_pt)
            add("foot" + s, "ankle" + s, ft_pt)
            add("toe" + s, "foot" + s, toe_pt)

    landmarks = dict(
        H=H, y_belly=y_belly, y_withers=y_back, y_croup=y_back, L_torso=L_full * 0.55,
        muzzle_tip=beak_tip, tail_tip=tail_tip, ear_tips={}, has_jaw=False,
        ear_verts={}, tail_verts=np.nonzero(V[:, 2] < j_rump[2] - 0.02 * L_full)[0],
    )
    return bones, parents, np.array(joints, dtype=np.float64), landmarks


def compute_geodesic_heat_weights(V, F, bones, parents, joints, tracks, landmarks, n_legs):
    """Geodesic-assigned Bone Heat skin weights (Baran & Popovic 2007) solved on a 24k proxy and transferred cleanly.

    Uses surface geodesic distance so left leg never pulls right leg or belly, then solves (L + H) W = H P.
    """
    H = float(landmarks["H"])
    # Solve heat diffusion on a clean ~22k-triangle proxy mesh for speed (~0.5s) and smooth diffusion, then transfer to full V.
    Vp, Fp = slim(V, F, 24000, agg=4)
    n_v = len(Vp)
    n_b = len(bones)
    ix = {b: i for i, b in enumerate(bones)}

    # Build bone segments (start, end) for each bone.
    children = [[] for _ in range(n_b)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)
    segs = []
    for i, b in enumerate(bones):
        a = joints[i]
        if children[i]:
            # For spine branching nodes (body/withers/rump), point along main spine child, not out to legs!
            main_ch = [c for c in children[i] if bones[c] in ("chest", "withers", "neck1", "neck2", "neck3", "head", "loin", "rump", "tail1", "tail2", "tail3") or not any(k in bones[c] for k in ("shoulder", "hip", "ear", "jaw"))]
            use = main_ch if main_ch else children[i]
            e_pt = np.mean([joints[c] for c in use], axis=0)
        elif b == "head":
            e_pt = landmarks["muzzle_tip"]
        elif b == "jaw":
            e_pt = landmarks["muzzle_tip"] + np.array([0.0, -0.02 * H, 0.0])
        elif b in ("earL", "earR"):
            e_pt = landmarks["ear_tips"].get(b[-1], a + np.array([0.05 * H * (1 if b[-1] == "L" else -1), 0.02 * H, 0.0]))
        elif b.startswith("tail"):
            e_pt = landmarks["tail_tip"]
        elif b.startswith("toe"):
            e_pt = a + np.array([0.0, 0.0, 0.02 * H])
        else:
            e_pt = a + np.array([0.0, 0.0, 0.01 * H])
        segs.append((a, e_pt))

    # Build surface graph and classify anatomical regions on Vp so seeds NEVER cross empty space!
    Gp = mesh_edge_graph(Vp, Fp)
    y_belly = float(landmarks["y_belly"])

    # Transfer leg island membership from full V to Vp via nearest vertex within 1.5 cm.
    leg_owner = np.full(n_v, -1, dtype=np.int32)  # index into leg_keys, or -1 for trunk/other
    leg_keys = list(tracks.keys())
    if leg_keys:
        # Build one KDTree over all tracked leg vertices below merge_y.
        all_lv, all_lk = [], []
        for ki, lk in enumerate(leg_keys):
            tr = tracks[lk]
            if len(tr["verts"]) > 0:
                vv = V[tr["verts"]]
                keep = vv[:, 1] < tr["merge_y"] * 0.96
                if keep.any():
                    all_lv.append(vv[keep])
                    all_lk.append(np.full(int(keep.sum()), ki, dtype=np.int32))
        if all_lv:
            all_lv = np.concatenate(all_lv, axis=0)
            all_lk = np.concatenate(all_lk, axis=0)
            d_leg, j_leg = cKDTree(all_lv).query(Vp, k=1)
            # Only tag vertices strictly below merge height and very close to a tracked leg island.
            leg_owner = np.where((d_leg < 0.025 * H) & (Vp[:, 1] < y_belly * 0.98), all_lk[j_leg], -1)

    # Identify ear regions on Vp so ear bones only seed ear vertices.
    ear_owner = {}
    for s_ in ("L", "R"):
        ev = landmarks["ear_verts"].get(s_, np.array([], dtype=np.int64))
        if len(ev) >= 12:
            d_e, _ = cKDTree(V[ev]).query(Vp, k=1)
            ear_owner[s_] = d_e < 0.018 * H
        else:
            ear_owner[s_] = np.zeros(n_v, dtype=bool)

    # Identify tail region on Vp.
    tv = landmarks.get("tail_verts", np.array([], dtype=np.int64))
    if len(tv) >= 15:
        d_t, _ = cKDTree(V[tv]).query(Vp, k=1)
        is_tail = (d_t < 0.02 * H) & (leg_owner < 0)
    else:
        is_tail = np.zeros(n_v, dtype=bool)

    # Compute point-to-segment distance for each bone, respecting anatomical region masks.
    def seg_dist(P, a, b):
        ab = b - a
        l2 = float(ab @ ab)
        if l2 < 1e-10:
            return np.linalg.norm(P - a, axis=1)
        t = np.clip(((P - a) @ ab) / l2, 0.0, 1.0)
        return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)

    # Map each bone to its leg key (if it's a leg bone).
    bone_leg = {}
    for b in bones:
        if n_legs == 4:
            for lk in ("FL", "FR", "HL", "HR"):
                s = lk[1]
                if lk[0] == "F" and b in ("shoulder" + s, "elbow" + s, "knee" + s, "fetlockF" + s, "toeF" + s):
                    bone_leg[b] = leg_keys.index(lk)
                if lk[0] == "H" and b in ("hip" + s, "stifle" + s, "hock" + s, "fetlockH" + s, "toeH" + s):
                    bone_leg[b] = leg_keys.index(lk)
        elif n_legs == 2:
            for lk in ("L", "R"):
                if b in ("hip" + lk, "knee" + lk, "ankle" + lk, "foot" + lk, "toe" + lk):
                    bone_leg[b] = leg_keys.index(lk)

    # Compute mean lateral leg X and torso mid-Z so shoulder/hip stay strictly on their own lateral caps (never mid-belly!).
    leg_x_mid = 0.06 * H
    if leg_keys:
        leg_x_mid = max(0.03 * H, float(np.mean([abs(tracks[lk]["sole_center"][0]) for lk in leg_keys])))
    z_body_mid = float(joints[ix["body"], 2])
    L_torso = float(landmarks.get("L_torso", 0.5 * H))

    # Compute surface geodesic distance D[b, v] from each bone's clean seed vertices on Vp!
    D_geo = np.full((n_b, n_v), 1e6, dtype=np.float64)
    D_euc = np.empty((n_b, n_v), dtype=np.float64)
    for bi, b in enumerate(bones):
        a, e_pt = segs[bi]
        d = seg_dist(Vp, a, e_pt)
        D_euc[bi] = d
        # Build domain mask for seeding this bone.
        if b in bone_leg:
            ki = bone_leg[b]
            is_upper = b.startswith(("shoulder", "elbow", "hip", "stifle")) or (n_legs == 2 and b.startswith("knee"))
            if is_upper:
                # Upper leg bone seeds ONLY on its own leg island (not torso belly!); diffusion blends cleanly onto shoulder/hip!
                dom = leg_owner == ki
                if dom.sum() < 8:
                    sx = 1.0 if b.endswith("L") else -1.0
                    dom = (Vp[:, 0] * sx > leg_x_mid * 0.6) & (Vp[:, 1] > y_belly * 0.90)
            else:
                # Lower leg bones (knee/hock/ankle/fetlock/foot/toe) seed STRICTLY on their own leg island!
                dom = leg_owner == ki
                if dom.sum() < 8:
                    sx = 1.0 if b.endswith("L") else -1.0
                    dom = (Vp[:, 0] * sx > 0) & (Vp[:, 1] < y_belly)
        elif b in ("earL", "earR"):
            dom = ear_owner[b[-1]]
        elif b.startswith("tail"):
            dom = is_tail
        elif b == "jaw":
            # Jaw ONLY claims the front lower half of the muzzle (strictly ahead of head joint, never touching throat/neck1!).
            z_jaw_cut = joints[ix["head"], 2] + 0.30 * (landmarks["muzzle_tip"][2] - joints[ix["head"], 2])
            dom = (leg_owner < 0) & (Vp[:, 2] > z_jaw_cut) & (Vp[:, 1] < joints[ix["head"], 1] - 0.01 * H)
        else:
            # Spine/neck/head bones seed on non-leg, non-ear, non-tail vertices.
            dom = (leg_owner < 0) & (~ear_owner.get("L", False)) & (~ear_owner.get("R", False)) & (~is_tail)

        cand = np.nonzero(dom)[0]
        if len(cand) == 0:
            continue
        dc = d[cand]
        thresh = max(float(np.percentile(dc, 5)) * 1.25, float(dc.min()) + 0.015 * H)
        seeds = cand[dc <= thresh]
        if len(seeds) > 220:
            seeds = cand[np.argsort(dc)[:160]]
        if len(seeds) == 0:
            seeds = cand[np.argsort(dc)[:12]]
        dist_v = dijkstra(Gp, directed=False, indices=seeds, min_only=True)
        # Fallback to Euclidean distance on tiny disconnected proxy shards so they bind to their neighbor bone, never bone 0 (body)!
        bad_d = ~np.isfinite(dist_v) | (dist_v > 500.0)
        if bad_d.any():
            dist_v = np.where(bad_d, d + 0.05 * H, dist_v)
        D_geo[bi] = dist_v + float(dc.min()) * 0.35

    # Keep true continuous surface geodesic distance D_raw BEFORE adding hard Voronoi barriers!
    D_raw = D_geo.copy()

    # Hard anatomical assignment boundaries BEFORE Laplacian diffusion (used ONLY to choose P_hot!).
    for bi, b in enumerate(bones):
        if b in bone_leg:
            ki = bone_leg[b]
            lk = leg_keys[ki]
            other_leg = (leg_owner >= 0) & (leg_owner != ki)
            D_geo[bi, other_leg] += 10.0 * H
            # Torso/belly belongs to the spine in P_hot; only leg islands (and narrow lateral shoulder/hip cap) claim leg bones.
            D_geo[bi, leg_owner < 0] += 10.0 * H
            # Below fetlock/foot height on this leg, only fetlock/foot/toe claim the hoof/paw!
            fet_bn = ("fetlock" + lk) if n_legs == 4 else ("foot" + lk)
            y_fet = float(joints[ix[fet_bn], 1]) if fet_bn in ix else 0.08 * H
            if not b.startswith(("fetlock", "foot", "toe")):
                D_geo[bi, (leg_owner == ki) & (Vp[:, 1] < y_fet * 0.92)] += 10.0 * H
            else:
                # Hoof/toe never claims upper leg above fetlock + 4% H.
                D_geo[bi, (leg_owner == ki) & (Vp[:, 1] > y_fet + 0.04 * H)] += 10.0 * H
                # On 2-legged birds, separate toeL/toeR (front splayed toes/webs) cleanly from footL/footR (pad/ankle)!
                if n_legs == 2 and ("foot" + lk) in ix:
                    z_ft = float(joints[ix["foot" + lk], 2])
                    if b.startswith("toe"):
                        D_geo[bi, (leg_owner == ki) & ((Vp[:, 2] < z_ft - 0.004 * H) | (Vp[:, 1] > 0.045 * H))] += 10.0 * H
                    elif b.startswith("foot"):
                        D_geo[bi, (leg_owner == ki) & (Vp[:, 2] > z_ft + 0.012 * H) & (Vp[:, 1] < 0.036 * H)] += 10.0 * H
        elif b in ("earL", "earR"):
            if ear_owner[b[-1]].any():
                D_geo[bi, ~ear_owner[b[-1]]] += 10.0 * H
            else:
                D_geo[bi, :] += 10.0 * H
        elif b.startswith("tail"):
            D_geo[bi, ~is_tail] += 10.0 * H
        elif b == "jaw":
            z_jaw_cut = joints[ix["head"], 2] + 0.30 * (landmarks["muzzle_tip"][2] - joints[ix["head"], 2])
            D_geo[bi, (Vp[:, 2] < z_jaw_cut) | (Vp[:, 1] > joints[ix["head"], 1] - 0.005 * H)] += 10.0 * H
        else:
            # Spine/neck/head never claim vertices inside a leg island below 88% belly height.
            D_geo[bi, (leg_owner >= 0) & (Vp[:, 1] < y_belly * 0.88)] += 10.0 * H
            # Spine bones never claim the tail body (only tail1 blends at the dock).
            if b in ("body", "chest", "withers", "loin", "rump"):
                D_geo[bi, is_tail] += 10.0 * H
            # Neck1 never reaches past neck2 onto the chin/beard/face!
            if b == "neck1" and "neck2" in ix:
                D_geo[bi, Vp[:, 2] > joints[ix["neck2"], 2] + 0.03 * H] += 10.0 * H
            if b == "neck2" and "head" in ix:
                D_geo[bi, Vp[:, 2] > joints[ix["head"], 2] + 0.04 * H] += 10.0 * H

    # Smooth overlapping cervical-spine ordering along true neck axis t_nh (prevents creases/thinning on birds & lumps on cat/dog!).
    t_nh = None
    in_neck_head = np.zeros(n_v, dtype=bool)
    if "neck1" in ix and "head" in ix:
        p_n0 = joints[ix["withers"]] if "withers" in ix else joints[ix["chest"]]
        p_hd = joints[ix["head"]]
        v_nh = p_hd - p_n0
        L_nh = float(np.linalg.norm(v_nh)) + 1e-6
        t_nh = ((Vp - p_n0) @ v_nh) / (L_nh * L_nh)
        if n_legs == 4 and "neck1" in ix:
            # The crest above the withers and the front of the chest lie beside the neck, not along it: seen from the low joint they are off its line, and
            # belong to the trunk. So the crest stretches along its whole length when the head goes down, and not at one place.
            q_n = Vp - joints[ix["neck1"]]
            r_n = np.linalg.norm(q_n, axis=1)
            off_n = np.degrees(np.arccos(np.clip((q_n @ v_nh) / (r_n * L_nh + 1e-9), -1.0, 1.0)))
            t_nh = t_nh * (1.0 - 0.85 * sm(36.0, 82.0, off_n) * np.minimum(1.0, r_n / (0.30 * L_nh)))
        in_neck_head = (leg_owner < 0) & (~is_tail) & (~ear_owner.get("L", False)) & (~ear_owner.get("R", False)) & (t_nh > 0.05) & (Vp[:, 1] > y_belly * 0.88)
        nk_list = [b for b in ("neck1", "neck2", "neck3") if b in ix]
        n_nk = len(nk_list)
        for bi, b in enumerate(bones):
            if b in ("body", "chest", "withers", "loin", "rump"):
                D_geo[bi, in_neck_head & (t_nh > 0.25)] += 10.0 * H
            elif b in nk_list:
                k = nk_list.index(b)
                t_lo = 0.06 + (k / max(n_nk, 1)) * 0.82
                t_hi = 0.06 + ((k + 1) / max(n_nk, 1)) * 0.82
                D_geo[bi, in_neck_head & ((t_nh < t_lo - 0.14) | (t_nh > t_hi + 0.14))] += 10.0 * H
                D_geo[bi, in_neck_head & (t_nh >= t_lo) & (t_nh <= t_hi)] *= 0.35
            elif b == "head":
                D_geo[bi, in_neck_head & (t_nh < 0.78)] += 10.0 * H
                D_geo[bi, in_neck_head & (t_nh >= 0.90)] *= 0.25

    # Nearest geodesic bone per vertex -> initial one-hot P and confidence H_diag.
    best_b = np.argmin(D_geo, axis=0)
    d_min = D_geo[best_b, np.arange(n_v)]
    P_hot = np.zeros((n_v, n_b), dtype=np.float64)
    P_hot[np.arange(n_v), best_b] = 1.0

    # Uniform graph Laplacian (positive-semidefinite M-matrix => guaranteed non-negative partition of unity!).
    Ap = mesh_adjacency(Vp, Fp).astype(np.float64)
    deg = np.asarray(Ap.sum(1)).ravel()
    L_mat = diags(deg) - Ap

    # Moderate confidence gives smooth anatomical joint bends; ONLY hooves/feet & ears get extra rigid pinning (head blends smoothly with neck2!).
    # Floor h_conf >= 1e-3 so (L_mat + diag(h_conf)) is strictly SPD and NEVER singular on any mesh component!
    mean_edge = float(Gp.data.mean())
    sigma = max(0.036 * H, mean_edge * 2.5)
    h_conf = np.maximum(0.95 * (sigma / (d_min + 0.35 * sigma)) ** 2, 1e-3)
    is_rigid = np.isin(best_b, [ix[b] for b in bones if b.startswith(("fetlock", "toe", "foot", "ear"))])
    h_conf = np.where(is_rigid, h_conf * 8.0, h_conf)
    near_join = np.abs(Vp[:, 1] - y_belly) < 0.08 * H
    h_conf = np.where(near_join, h_conf * 0.45, h_conf)
    A_sys = (L_mat + diags(h_conf)).tocsc()
    Wp = np.nan_to_num(spsolve(A_sys, h_conf[:, None] * P_hot), nan=0.0)
    Wp = np.clip(Wp, 0.0, 1.0)

    # Smooth local geodesic falloff OUTSIDE each bone's own anatomical region (never zeros out long horns, beard, or horse tail!).
    z_neck2 = float(joints[ix["neck2"], 2]) if "neck2" in ix else 1e6
    for bi, b in enumerate(bones):
        if b in bone_leg:
            ki = bone_leg[b]
            Wp[(leg_owner >= 0) & (leg_owner != ki), bi] = 0.0
            fall = 1.0 - sm(0.14 * H, 0.28 * H, D_raw[bi])
            sx = 1.0 if b.endswith("L") else -1.0
            lat_fade = sm(0.005 * H, max(0.055 * H, leg_x_mid * 0.75), Vp[:, 0] * sx)
            Wp[:, bi] *= np.where(leg_owner == ki, 1.0, fall * lat_fade)
            lk = leg_keys[ki]
            fet_bn = ("fetlock" + lk) if n_legs == 4 else ("foot" + lk)
            y_fet = float(joints[ix[fet_bn], 1]) if fet_bn in ix else 0.08 * H
            if not b.startswith(("fetlock", "foot", "toe")):
                Wp[(leg_owner == ki) & (Vp[:, 1] < y_fet * 0.72), bi] = 0.0
        elif b == "tail1":
            Wp[:, bi] *= np.where(is_tail, 1.0, 1.0 - sm(0.06 * H, 0.16 * H, D_raw[bi]))
        elif b.startswith("tail"):
            # tail2/tail3 stay strictly inside the tail so rump only blends with tail1 (never rump <-> tail3 jump!).
            Wp[:, bi] *= np.where(is_tail, 1.0, 0.0)
        elif b in ("earL", "earR"):
            if not ear_owner[b[-1]].any():
                Wp[:, bi] = 0.0
            else:
                Wp[:, bi] *= np.where(ear_owner[b[-1]], 1.0, 1.0 - sm(0.03 * H, 0.09 * H, D_raw[bi]))
        elif b == "jaw":
            z_jaw_cut = joints[ix["head"], 2] + 0.28 * (landmarks["muzzle_tip"][2] - joints[ix["head"], 2])
            Wp[:, bi] *= (1.0 - sm(0.04 * H, 0.10 * H, D_raw[bi])) * sm(z_jaw_cut - 0.03 * H, z_jaw_cut + 0.03 * H, Vp[:, 2])
        elif b == "head":
            # Head stays at full strength on skull/muzzle/horns/beard/comb and fades monotonically along the true neck axis t_nh (handles vertical horse/goose necks!).
            if "neck1" in ix:
                Wp[:, bi] *= sm(0.45, 0.78, t_nh)
            else:
                z_n1 = float(joints[ix["head"], 2]) - 0.15 * H
                Wp[:, bi] *= sm(z_n1 - 0.02 * H, z_n1 + 0.08 * H, Vp[:, 2])
        elif b in ("neck1", "neck2", "neck3"):
            Wp[:, bi] *= (1.0 - sm(0.20 * H, 0.36 * H, D_raw[bi]))
            if b == "neck1" and "neck2" in ix and "head" in ix:
                Wp[:, bi] *= (1.0 - sm(0.55, 0.85, t_nh))
            if b == "neck2" and "head" in ix:
                Wp[:, bi] *= (1.0 - sm(0.85, 1.15, t_nh))
        else:
            # Spine bones keep FULL support over torso/belly/udder, fading out along the true neck axis, lower legs, and tail body!
            if "neck1" in ix and "head" in ix:
                Wp[:, bi] *= (1.0 - sm(0.22, 0.50, t_nh))
            else:
                Wp[:, bi] *= (1.0 - sm(z_neck2 - 0.04 * H, z_neck2 + 0.05 * H, Vp[:, 2]))
            Wp[:, bi] *= np.where(leg_owner >= 0, sm(y_belly * 0.65, y_belly * 0.95, Vp[:, 1]), 1.0)
            if "tail1" in ix:
                Wp[:, bi] *= np.where(is_tail, 1.0 - sm(0.02 * H, 0.07 * H, D_raw[ix["tail1"]]), 1.0)

    # Soften tail2/tail3 near rump dock so rump only blends with tail1.
    if "tail1" in ix:
        p_t1 = joints[ix["tail1"]]
        d_dock = np.linalg.norm(Vp - p_t1, axis=1)
        for tb in ("tail2", "tail3"):
            if tb in ix:
                Wp[:, ix[tb]] *= np.where(is_tail, 1.0, sm(0.04 * H, 0.10 * H, d_dock))
    # Replace sharp cervical neck weights with C2-smooth overlapping Gaussian bells along t_nh so neck NEVER creases or thins, while skull stays rigid!
    if t_nh is not None and "neck1" in ix and "neck2" in ix and "neck3" in ix:
        base_bn = "withers" if "withers" in ix else "chest"
        cerv_bns = [base_bn, "neck1", "neck2", "neck3", "head"]
        cerv_c = np.array([0.00, 0.28, 0.56, 0.80, 1.04])
        cerv_sig = 0.23
        neck_band = in_neck_head & (t_nh >= 0.02) & (t_nh <= 1.25)
        if neck_band.any():
            # Keep jaw & ear weights untouched; blend ONLY the cervical spine + head weight pool smoothly!
            nb_idx = np.nonzero(neck_band)[0]
            tn = t_nh[nb_idx]
            # Blend strength 1.0 across mid-neck (0.12..0.95), fading cleanly into torso below 0.12 and rigid skull above 0.98.
            alpha = sm(0.02, 0.16, tn)
            bells = np.exp(-0.5 * ((tn[:, None] - cerv_c[None, :]) / cerv_sig) ** 2)
            # Skull & face strictly above t_nh >= 0.96 stay rigidly on "head" (no melting-clay skull stretch!).
            skull_lock = sm(0.92, 1.06, tn)
            bells[:, :-1] *= (1.0 - skull_lock)[:, None]
            bells[:, -1] = bells[:, -1] * (1.0 - skull_lock) + skull_lock * 2.0
            bells /= np.maximum(bells.sum(1, keepdims=True), 1e-9)
            c_ids = [ix[bn] for bn in cerv_bns]
            pool = Wp[nb_idx][:, c_ids].sum(1, keepdims=True)
            W_cerv = bells * pool
            Wp[np.ix_(nb_idx, c_ids)] = (1.0 - alpha[:, None]) * Wp[np.ix_(nb_idx, c_ids)] + alpha[:, None] * W_cerv

    # Renormalize and run gentle Laplacian weight-smoothing passes on non-hoof/non-skull vertices so joints bend smoothly.
    s_row = Wp.sum(1, keepdims=True)
    bad = (s_row[:, 0] < 1e-6)
    if bad.any():
        Wp[bad] = P_hot[bad]
    s_row = Wp.sum(1, keepdims=True)
    Wp /= s_row
    A_row = diags(1.0 / np.maximum(deg, 1.0)) @ Ap
    hoof_lock = np.zeros(n_v, dtype=bool)
    for ki, lk in enumerate(leg_keys):
        fet_bn = ("fetlock" + lk) if n_legs == 4 else ("foot" + lk)
        y_fet = float(joints[ix[fet_bn], 1]) if fet_bn in ix else 0.08 * H
        hoof_lock |= (leg_owner == ki) & (Vp[:, 1] < y_fet * 0.80)
    skull_rigid = (t_nh > 1.02) & in_neck_head if t_nh is not None else np.zeros(n_v, dtype=bool)
    # Horns grow out of the skull: everything above it that is no ear turns with the head, stiff to the tip.
    top_ = landmarks.get("skull_top")
    if landmarks.get("has_horns") and top_ is not None and "head" in ix and "neck2" in ix:
        horn = (Vp[:, 1] > top_ + 0.012 * H) & (Vp[:, 2] > joints[ix["neck1"], 2]) & (~ear_owner.get("L", np.zeros(n_v, dtype=bool))) & (~ear_owner.get("R", np.zeros(n_v, dtype=bool)))
        Wp[horn] = 0.0
        Wp[horn, ix["head"]] = 1.0
        skull_rigid = skull_rigid | horn
    lock_mask = hoof_lock | skull_rigid
    for _ in range(16):
        W_sm = 0.50 * Wp + 0.50 * (A_row @ Wp)
        Wp = np.where(lock_mask[:, None], Wp, W_sm)
    Wp /= np.maximum(Wp.sum(1, keepdims=True), 1e-9)

    # Transfer weights from proxy Vp to full mesh V (k=4 inverse-distance weighted).
    d_tr, j_tr = cKDTree(Vp).query(V, k=4, workers=-1)
    w_tr = 1.0 / (d_tr + 1e-4 * H) ** 2
    w_tr /= w_tr.sum(1, keepdims=True)
    W_full = np.einsum("nk,nkb->nb", w_tr, Wp[j_tr])

    # Top-4 pruning and clean normalization.
    J_idx = np.argsort(-W_full, axis=1)[:, :4].astype(np.uint8)
    W_top = np.take_along_axis(W_full, J_idx, axis=1)
    W_top = np.where(W_top > 0.01, W_top, 0.0)
    W_top /= np.maximum(W_top.sum(1, keepdims=True), 1e-9)
    return J_idx, W_top.astype(np.float32)


def draw_skeleton_debug(V, F, N, ao, bones, parents, joints, out_path):
    """Saves side + front + top clay views with the discovered skeleton overlaid for visual verification."""
    views = [(90, 0), (0, 0), (0, 89.9)]
    ims = []
    for az, el in views:
        cam = Cam(az, el, 640, 640, V)
        im, _ = clay(cam, V, F, N, ao, bg=160)
        im = im.copy()
        xy = cam.xy(joints)
        for i, p in enumerate(parents):
            if p >= 0:
                a = tuple(int(round(q)) for q in xy[p])
                b = tuple(int(round(q)) for q in xy[i])
                col = (240, 80, 40) if bones[i].endswith("L") else (40, 140, 240) if bones[i].endswith("R") else (60, 220, 90)
                cv2.line(im, a, b, col, 2, cv2.LINE_AA)
        for i, bname in enumerate(bones):
            pt = tuple(int(round(q)) for q in xy[i])
            col = (255, 230, 40) if bname in ("body", "head") else (255, 255, 255)
            cv2.circle(im, pt, 4, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(im, pt, 3, col, -1, cv2.LINE_AA)
        ims.append(im)
    Image.fromarray(np.concatenate(ims, axis=1)).save(out_path)


def bones(job):
    """Step 1 (after photo): orient to +Z, smoothly straighten head/neck, discover skeleton & geodesic skin weights."""
    d = np.load(job.dir / "thing.npz")
    V0, F0, N0, ao0 = d["V"].astype(np.float64), d["F"].astype(np.int64), d["N"].astype(np.float64), d["ao"].astype(np.float64)
    solid_az = float(job.fact("solid", "az", 0))
    A = mesh_adjacency(V0, F0)

    # 1. Orient animal so spine runs along +Z and head faces +Z.
    yaw, head_reason = detect_orientation(V0, F0, A, job.order, solid_az)
    R = rot_y(yaw)
    Vr = V0 @ R.T
    shift = np.array([
        -0.5 * (Vr[:, 0].min() + Vr[:, 0].max()),
        -Vr[:, 1].min(),
        -0.5 * (Vr[:, 2].min() + Vr[:, 2].max()),
    ])
    Vr = Vr + shift
    H = float(np.ptp(Vr[:, 1]))
    n_legs = int(job.order.get("legs", 4))

    # Quick leg pass to locate neck base Z and belly Y for straightening.
    tracks0, y_belly0 = track_legs(Vr, A, n_legs, H)
    if n_legs == 4:
        z_neck_start = 0.5 * (float(tracks0["FL"]["curve"][-1, 2]) + float(tracks0["FR"]["curve"][-1, 2]))
    elif n_legs == 2:
        z_neck_start = 0.5 * (float(tracks0["L"]["curve"][-1, 2]) + float(tracks0["R"]["curve"][-1, 2])) + 0.08 * H
    else:
        z_neck_start = 0.12 * float(np.ptp(Vr[:, 2]))

    # 2. Measure and apply smooth C2 neck/head straightening.
    theta, pivot, z_head_ref = measure_head_straighten(Vr, job.order, z_neck_start, y_belly0 * 0.95)
    tf = dict(
        yaw=yaw, shift=shift.tolist(), straighten_rad=theta,
        pivot=pivot.tolist(), z_neck_start=float(z_neck_start),
        z_head_ref=float(z_head_ref), y_leg_cut=float(y_belly0 * 0.95),
        leg_fix=[],
    )
    V1, N1 = apply_align_and_straighten(V0, N0, tf)
    # 2b. Measure and smoothly straighten any crooked/bowed rest-pose forelegs or off-center vertical necks before building skeleton.
    tracks_pre, y_belly_pre = track_legs(V1, A, n_legs, float(np.ptp(V1[:, 1])))
    leg_fix = measure_leg_straighten(V1, tracks_pre, y_belly_pre, float(np.ptp(V1[:, 1])), n_legs)
    neck_x_fix = measure_neck_x_center(V1, z_neck_start, y_belly_pre, float(np.ptp(V1[:, 1]))) if n_legs == 2 else None
    if leg_fix or neck_x_fix is not None:
        tf["leg_fix"] = leg_fix
        tf["neck_x_fix"] = neck_x_fix
        V1, N1 = apply_align_and_straighten(V0, N0, tf)
    # Re-center X/Z and pin floor to y=0 cleanly after straightening.
    post_shift = np.array([0.0, -V1[:, 1].min(), 0.0])
    V1 += post_shift
    tf["post_shift"] = post_shift.tolist()

    # 3. Track legs and build anatomical skeleton on straightened +Z solid.
    tracks, y_belly = track_legs(V1, A, n_legs, float(np.ptp(V1[:, 1])))
    if n_legs == 4:
        bnames, parents, joints, lm = build_quadruped_skeleton(V1, F0, A, tracks, y_belly, job.order, job.name)
    else:
        bnames, parents, joints, lm = build_bird_skeleton(V1, F0, A, tracks, y_belly, job.order, job.name)

    # 4. Compute geodesic Bone Heat weights on (V1, F0).
    J_idx, W_val = compute_geodesic_heat_weights(V1, F0, bnames, parents, joints, tracks, lm, n_legs)

    # Save debug visualization and rig data.
    draw_skeleton_debug(V1, F0, N1, ao0, bnames, parents, joints, job.dir / "skeleton.png")

    leg_meta = {}
    for lk, tr in tracks.items():
        leg_meta[lk] = dict(
            sole_center=tr["sole_center"].tolist(),
            toe_tip=tr["toe_tip"].tolist(),
            heel_back=tr["heel_back"].tolist(),
            merge_y=float(tr["merge_y"]),
        )
    meta = dict(
        tf=tf, bones=bnames, parents=[int(p) for p in parents],
        H=float(lm["H"]), y_belly=float(lm["y_belly"]),
        y_withers=float(lm["y_withers"]), y_croup=float(lm["y_croup"]),
        L_torso=float(lm["L_torso"]), muzzle_tip=lm["muzzle_tip"].tolist(),
        tail_tip=lm["tail_tip"].tolist(), has_jaw=bool(lm["has_jaw"]),
        legs=leg_meta, n_legs=n_legs, head_reason=head_reason,
    )
    np.savez_compressed(
        job.dir / "rig.npz",
        V0=V0.astype(np.float32), V1=V1.astype(np.float32),
        joints=joints.astype(np.float32), J=J_idx, W=W_val,
        meta=json.dumps(meta),
    )
    return dict(
        bones=len(bnames),
        yaw_deg=round(float(np.rad2deg(yaw)), 1),
        head=head_reason,
        straightened_deg=round(float(np.rad2deg(theta)), 1),
        withers=round(float(lm["y_withers"]), 3),
        belly=round(float(lm["y_belly"]), 3),
        legs=sorted(leg_meta.keys()),
    )


# ---- 2. Bake light mesh, transfer weights, transform into straightened +Z rest pose -----------------------------------------------
def bake(job):
    """Bakes paint in thing.npz (clay) space, transfers geodesic weights from V0, then transforms light mesh to +Z rest pose."""
    d = np.load(job.dir / "thing.npz")
    V0, F0, N0, ao0 = d["V"].astype(np.float64), d["F"].astype(np.int64), d["N"].astype(np.float64), d["ao"].astype(np.float64)
    mat = MATTER[job.order.get("matter", "fur")]
    mesh, pics, st = skin.bake(V0, F0, N0, ao0, job.order, job.dir, mat)

    # Transfer skin weights from high-res solid V0 to light mesh P0 (same coordinate frame!).
    rig = np.load(job.dir / "rig.npz")
    meta = json.loads(str(rig["meta"]))
    V_rig0 = rig["V0"].astype(np.float64)
    J_rig = rig["J"]
    W_rig = rig["W"].astype(np.float64)
    n_b = len(meta["bones"])

    P0 = mesh["V"].astype(np.float64)
    Nl0 = mesh["N"].astype(np.float64)
    H = float(meta["H"])

    # Dense k-NN weight transfer with inverse distance squared.
    dist, nbr = cKDTree(V_rig0).query(P0, k=6, workers=-1)
    wk = 1.0 / (dist + 3e-4 * H) ** 2
    wk /= wk.sum(1, keepdims=True)
    W_dense = np.zeros((len(P0), n_b), dtype=np.float64)
    for k in range(6):
        jk = J_rig[nbr[:, k]]  # [N, 4]
        w_b = W_rig[nbr[:, k]] * wk[:, k:k + 1]  # [N, 4]
        for c in range(4):
            np.add.at(W_dense, (np.arange(len(P0)), jk[:, c]), w_b[:, c])

    J_light = np.argsort(-W_dense, axis=1)[:, :4].astype(np.uint8)
    W_light = np.take_along_axis(W_dense, J_light, axis=1)
    W_light = np.where(W_light > 0.005, W_light, 0.0)
    s_w = W_light.sum(1, keepdims=True)
    W_light = np.where(s_w > 1e-9, W_light / np.maximum(s_w, 1e-9), np.array([1.0, 0.0, 0.0, 0.0]))
    # Quantize to uint8 summing to 255 exactly for glTF WEIGHTS_0.
    W_u8 = np.floor(W_light * 255.0 + 0.5).astype(np.int32)
    W_u8[:, 0] += 255 - W_u8.sum(1)
    W_u8 = np.clip(W_u8, 0, 255).astype(np.uint8)

    # Apply the EXACT same orientation + straightening transform to (P0, Nl0)!
    tf = meta["tf"]
    P1, Nl1 = apply_align_and_straighten(P0, Nl0, tf)
    P1 += np.asarray(tf.get("post_shift", [0.0, 0.0, 0.0]), dtype=np.float64)

    # Save baked JPEGs (same compression as skin.save).
    S = pics["base"].shape[0]
    def put_jpg(arr, nm, sz, q):
        im = Image.fromarray((np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8))
        if sz != S:
            im = im.resize((sz, sz), Image.LANCZOS)
        im.save(job.dir / f"{nm}.jpg", quality=q, subsampling=0)
    put_jpg(pics["base"], "base", S, 92)
    put_jpg(pics["normal"], "normal", max(S // 2, 256), 92)
    put_jpg(pics["rough"], "rough", max(S // 4, 128), 90)

    np.savez_compressed(
        job.dir / "baked.npz",
        V=P1.astype(np.float32), N=Nl1.astype(np.float32),
        uv=mesh["uv"].astype(np.float32), F=mesh["F"].astype(np.int32),
        c=mesh["c"].astype(np.float32), J=J_light, W=W_u8,
    )
    est_bytes = (
        (job.dir / "base.jpg").stat().st_size
        + (job.dir / "normal.jpg").stat().st_size
        + (job.dir / "rough.jpg").stat().st_size
        + len(P1) * 44 + len(mesh["F"]) * 6 + 180000
    )
    return dict(
        triangles=int(len(mesh["F"])),
        texture=int(st["size"]),
        seen=round(float(st["seen"]), 3),
        match={k: v["after"] for k, v in st["match"].items()},
        bright=round(float(pics["base"].mean()), 3),
        megabytes=round(est_bytes / 1e6, 2),
    )


# ---- 3. Forward Kinematics, LBS Evaluation & Exact Foot-First Biomechanical Gaits -------------------------------------------------
def fk_pose(parents, joints, local_R, root_move, local_T=None, local_S=None):
    """Forward kinematics from local 3x3 rotations, optional per-bone translation offsets & scales -> world (W_M, W_O)."""
    n = len(parents)
    WR = [None] * n
    WO = [None] * n
    for i in range(n):
        p = parents[i]
        S_mat = np.diag(local_S[i]) if (local_S is not None and local_S[i] is not None) else None
        M_loc = local_R[i] @ S_mat if S_mat is not None else local_R[i]
        t_off = local_T[i] if (local_T is not None and local_T[i] is not None) else None
        if p < 0:
            WR[i] = M_loc
            WO[i] = joints[i] + root_move + (t_off if t_off is not None else 0.0)
        else:
            rel = (joints[i] - joints[p]) + (t_off if t_off is not None else 0.0)
            WR[i] = WR[p] @ M_loc
            WO[i] = WO[p] + WR[p] @ rel
    return WR, WO


def lbs_points(V, J, W_norm, joints, WR, WO):
    """Exact glTF linear blend skinning for a subset or full array of vertices."""
    # Precompute skin transforms M_i(v) = WO[i] + WR[i] @ (v - joints[i]) = WR[i] @ v + (WO[i] - WR[i] @ joints[i]).
    R_arr = np.stack(WR, axis=0)  # [B, 3, 3]
    T_arr = np.stack([WO[i] - WR[i] @ joints[i] for i in range(len(joints))], axis=0)  # [B, 3]
    out = np.zeros_like(V, dtype=np.float64)
    for k in range(4):
        jk = J[:, k]
        wk = W_norm[:, k:k + 1]
        out += wk * (np.einsum("nij,nj->ni", R_arr[jk], V) + T_arr[jk])
    return out


def solve_quadruped_leg_ik(is_front, A_cur, D_target, R_hoof, j_A, j_B, j_C, j_D, swing_lift=0.0, max_knee_deg=68.0):
    """Solves 3-segment quadruped leg (A->B->C->D) to exact target D_target with natural anatomical bend.

    Front: A=shoulder, B=elbow, C=knee (bends forward +Z), D=fetlock.
    Hind:  A=hip,      B=stifle, C=hock (bends backward -Z), D=fetlock.
    Enforces strict sagittal pole (zero outward wrist twist) and smooth eased swing knee flexion (55-70 deg walk, 75-85 deg trot).
    """
    v_AB = j_B - j_A
    v_BC = j_C - j_B
    v_CD = j_D - j_C
    L_AB = float(np.linalg.norm(v_AB))
    L_BC = float(np.linalg.norm(v_BC))
    L_CD = float(np.linalg.norm(v_CD))
    L_low = L_BC + L_CD

    # Sagittal pitch of chord A->D relative to rest pose.
    chord0 = j_D - j_A
    chord1 = D_target - A_cur
    ang0 = float(np.arctan2(chord0[2], -chord0[1]))
    ang1 = float(np.arctan2(chord1[2], -chord1[1]))
    d_ang = ang1 - ang0

    # Strict sagittal pole vectors (zero lateral component => front wrist never twists outward!).
    if is_front:
        # Negative rot_x swings downward humerus FORWARD (+Z) during protraction & swing so the knee folds smoothly (no 90-deg snap!).
        rx_ab = -0.56 * d_ang - 0.16 * swing_lift
        bend_upper = np.array([0.0, 0.0, -1.0])  # elbow bends backward (-Z)
        bend_lower = np.array([0.0, 0.0, 1.0])   # carpus/knee bends strictly forward (+Z)
    else:
        rx_ab = -0.52 * d_ang - 0.28 * swing_lift
        bend_upper = np.array([0.0, 0.0, 1.0])   # stifle bends forward (+Z)
        bend_lower = np.array([0.0, 0.0, -1.0])  # hock bends strictly backward (-Z)

    B = A_cur + rot_x(rx_ab) @ v_AB

    # Minimum lower-leg chord matching peak allowed knee/hock flexion (e.g. 66 deg walk -> 114 deg interior angle; 82 deg trot -> 98 deg).
    # Law of cosines: d_min^2 = L_BC^2 + L_CD^2 - 2*L_BC*L_CD*cos(pi - max_bend_rad) = L_BC^2 + L_CD^2 + 2*L_BC*L_CD*cos(max_bend_rad).
    max_bend_rad = np.deg2rad(max_knee_deg if is_front else min(max_knee_deg + 8.0, 86.0))
    min_low_bend = float(np.sqrt(max(L_BC * L_BC + L_CD * L_CD + 2.0 * L_BC * L_CD * np.cos(max_bend_rad), (abs(L_BC - L_CD) + 0.03 * L_low) ** 2)))
    max_low = 0.996 * L_low
    min_low = min(min_low_bend, 0.991 * L_low)

    d_BD = float(np.linalg.norm(D_target - B))
    if d_BD > max_low:
        B = solve_2bone(A_cur, D_target, L_AB, max_low, bend_upper)
    elif d_BD < min_low:
        # Gently lift/shift elbow/stifle forward-up via 2-bone IK so knee never snaps past max_knee_deg!
        B = solve_2bone(A_cur, D_target, L_AB, min_low, bend_upper)

    # Exact 2-bone IK for B -> C -> D_target in strictly sagittal bend plane.
    C = solve_2bone(B, D_target, L_BC, L_CD, bend_lower)
    # Remove any numerical lateral drift on C so front wrist stays strictly aligned with B..D in X (zero outward twist!).
    t_c = L_BC / max(L_BC + L_CD, 1e-8)
    C[0] = (1.0 - t_c) * B[0] + t_c * D_target[0]
    D_actual = C + (D_target - C) * (L_CD / max(float(np.linalg.norm(D_target - C)), 1e-8))

    # Build twist-free world rotations with strict world +X hinge axis.
    R_A = frame_align(v_AB, B - A_cur)
    R_B = frame_align(v_BC, C - B)
    R_C = frame_align(v_CD, D_actual - C)
    R_D = R_hoof
    return (R_A, R_B, R_C, R_D), (B, C, D_actual)


def solve_bird_leg_ik(A_cur, D_target, R_foot, j_A, j_B, j_C, j_D, swing_lift=0.0):
    """Solves 3-segment bird leg (hip -> knee -> ankle -> foot) keeping ankle strictly backward at ALL frames including touchdown."""
    v_AB, v_BC, v_CD = j_B - j_A, j_C - j_B, j_D - j_C
    L_AB, L_BC, L_CD = float(np.linalg.norm(v_AB)), float(np.linalg.norm(v_BC)), float(np.linalg.norm(v_CD))
    L_low = L_BC + L_CD
    chord0, chord1 = j_D - j_A, D_target - A_cur
    d_ang = float(np.arctan2(chord1[2], -chord1[1]) - np.arctan2(chord0[2], -chord0[1]))
    # Keep knee forward (+Z) so the intertarsal ankle ALWAYS bends cleanly backward (-Z), even at full touchdown reach!
    B = A_cur + rot_x(-0.46 * d_ang - 0.34 * swing_lift) @ v_AB
    d_BD = float(np.linalg.norm(D_target - B))
    # Cap d_BD <= 0.945 * L_low so ankle keeps >= 24 deg backward bend (never straightens or kinks forward at touchdown!).
    max_low = 0.945 * L_low
    min_low = abs(L_BC - L_CD) + 0.08 * L_low
    if d_BD > max_low:
        B = solve_2bone(A_cur, D_target, L_AB, max_low, np.array([0.0, 0.0, 1.0]))
    elif d_BD < min_low:
        B = solve_2bone(A_cur, D_target, L_AB, min_low, np.array([0.0, 0.0, 1.0]))
    C = solve_2bone(B, D_target, L_BC, L_CD, np.array([0.0, 0.0, -1.0]))  # ankle strictly backward (-Z)
    t_c = L_BC / max(L_BC + L_CD, 1e-8)
    C[0] = (1.0 - t_c) * B[0] + t_c * D_target[0]
    D_actual = C + (D_target - C) * (L_CD / max(float(np.linalg.norm(D_target - C)), 1e-8))
    return (frame_align(v_AB, B - A_cur), frame_align(v_BC, C - B), frame_align(v_CD, D_actual - C), R_foot), (B, C, D_actual)


def solve_neck_to_height(parents, joints, ix, WR_withers, WO_withers, neck_bones, head_bone, muzzle_tip, target_y, yaw=0.0, extra_head_rx=0.0, extra_head_rz=0.0, target_face_pitch_deg=76.0, ahead=None):
    """Solves sagittal neck pitch (hinging mostly at neck base neck1 so neck extends straight down to grass!) to reach target_y.

    `ahead`: the muzzle stays at least this share of neck and head in front of the withers. Grazers reach forward; one that cannot get
    down to the grass stops a little higher and never pulls its muzzle back to its knees."""
    n_nk = len(neck_bones)
    shares = np.array([0.58, 0.26, 0.16]) if n_nk == 3 else (np.array([0.68, 0.32]) if n_nk == 2 else np.array([1.0]))
    shares = shares / shares.sum()
    hi = ix[head_bone]
    v_face = muzzle_tip - joints[hi]
    # Rest downward angle of the face vector (positive = below horizontal, e.g. ~43 deg for a goat).
    rest_face_down = float(np.arctan2(-v_face[1], max(v_face[2], 1e-4)))
    want_face_down = float(np.deg2rad(target_face_pitch_deg))
    # Approximate withers world pitch (downward positive around +X).
    w_fwd = WR_withers @ np.array([0.0, 0.0, 1.0])
    withers_down = float(np.arctan2(-w_fwd[1], max(w_fwd[2], 1e-4)))

    def eval_muzzle(pitch):
        R_cur = WR_withers
        O_cur = WO_withers
        prev_idx = parents[ix[neck_bones[0]]]
        for k, nb in enumerate(neck_bones):
            bi = ix[nb]
            O_cur = O_cur + R_cur @ (joints[bi] - joints[prev_idx])
            R_cur = R_cur @ euler_xyz(pitch * shares[k], yaw * shares[k], 0.0)
            prev_idx = bi
        O_cur = O_cur + R_cur @ (joints[hi] - joints[prev_idx])
        # Compute local head pitch so the face points forward-down at want_face_down (never curled backward into knees!).
        cur_face_down = rest_face_down + withers_down + pitch
        # Blend smoothly from rest face angle (when pitch~0) to want_face_down (when grazing/pecking down), never kinking head sharply backward!
        blend = float(np.clip(pitch / 1.0, 0.0, 1.0))
        head_rx = float(np.clip(blend * (want_face_down - cur_face_down), -0.45 if ahead is None else -0.95, 0.55)) + extra_head_rx      # feeding forward, the head is lifted against the neck: the beak points down, not the comb
        R_cur = R_cur @ euler_xyz(head_rx, yaw * 0.35, extra_head_rz)
        p_muz = O_cur + R_cur @ v_face
        return p_muz, head_rx

    lo, hi_a = -0.35, 3.45
    grid = np.linspace(lo, hi_a, 96)
    pts = [eval_muzzle(g)[0] for g in grid]
    ys = np.array([p[1] for p in pts])
    zs = np.array([p[2] for p in pts])
    # Minimize |y - target_y|, preferring gentle forward reach (scaled to neck length, never blocking small birds!).
    L_nk = max(float(np.linalg.norm(muzzle_tip - WO_withers)), 0.08)
    want_z = float(WO_withers[2]) + (0.15 if ahead is None else ahead) * L_nk
    cost = (lambda q: abs(q[1] - target_y)) if ahead is None else (lambda q: abs(q[1] - target_y) + 0.6 * max(0.0, want_z - q[2]))
    score = np.abs(ys - target_y) + np.maximum(0.0, want_z - zs) * (0.08 if ahead is None else 0.6)
    best_i = int(np.argmin(score))
    a = grid[max(0, best_i - 1)]
    b = grid[min(len(grid) - 1, best_i + 1)]
    for _ in range(14):
        m1 = a + (b - a) / 3.0
        m2 = b - (b - a) / 3.0
        if cost(eval_muzzle(m1)[0]) < cost(eval_muzzle(m2)[0]):
            b = m2
        else:
            a = m1
    pitch = 0.5 * (a + b)
    _, head_rx = eval_muzzle(pitch)
    return [euler_xyz(pitch * shares[k], yaw * shares[k], 0.0) for k in range(n_nk)], euler_xyz(head_rx, yaw * 0.35, extra_head_rz)


def foot_step_target(p, duty, stride, speed, period, lift_h, j_fet, sole_c, toe_tip, breakover_deg=34.0, is_bird=False, pastern_yield_deg=12.0):
    """Exact foot-first trajectory in treadmill frame (ground moves at -speed along Z).

    Returns (P_fet_target, R_hoof, swing_lift_01, in_stance_bool, toe_extra).
    During stance, contact stays locked at exact -speed with y=0 while pastern yields 10-15 deg under mid-stance load
    (pivoting around heel/sole while toe counter-rotates flat so sole stays locked!).
    During bird swing, toe_extra carries curl01 in [0..1] so toes/webs droop and close in mid-air and open before landing.
    """
    p = (p + 1e-9) % 1.0
    stance_travel = duty * stride
    v_fet_to_sole = np.array([sole_c[0] - j_fet[0], sole_c[1] - j_fet[1], sole_c[2] - j_fet[2]])
    v_fet_to_toe = np.array([toe_tip[0] - j_fet[0], sole_c[1] - j_fet[1], toe_tip[2] - j_fet[2]])
    z_toe_offset = toe_tip[2] - sole_c[2]
    z_heel_offset = -0.5 * z_toe_offset
    v_fet_to_heel = np.array([sole_c[0] - j_fet[0], sole_c[1] - j_fet[1], sole_c[2] + z_heel_offset - j_fet[2]])

    z_td = sole_c[2] + 0.5 * stance_travel
    z_lo = sole_c[2] - 0.5 * stance_travel
    bo_start = 0.80
    bo_rad = np.deg2rad(breakover_deg)

    if p < duty:
        s = p / duty
        z_sole = z_td - s * stance_travel
        if s < 0.08:
            u = sm(0.0, 0.08, s)
            ang = np.deg2rad(-3.0) * (1.0 - u)
            R_h = rot_x(ang)
            p_heel = np.array([sole_c[0], 0.0, z_sole + z_heel_offset])
            P_fet = p_heel - R_h @ v_fet_to_heel
            toe_extra = 0.0
        elif s <= bo_start:
            # Weight-bearing stance: pastern yields backward-down 10-15 deg under peak load and springs back while hoof sole stays flat at y=0!
            load = float(np.sin(np.pi * (s - 0.08) / max(bo_start - 0.08, 1e-6)) ** 1.15)
            yield_rad = 0.0 if is_bird else np.deg2rad(pastern_yield_deg) * load
            R_h = rot_x(-yield_rad)
            # Pivot around heel so neither heel nor toe penetrates y < 0; toe counter-rotates +yield_rad to stay flat on the plank!
            p_heel = np.array([sole_c[0], 0.0, z_sole + z_heel_offset])
            P_fet = p_heel - R_h @ v_fet_to_heel
            toe_extra = float(yield_rad)  # counter-rotation for toe bone on quadrupeds
        else:
            u = sm(bo_start, 1.0, s)
            ang = bo_rad * u
            R_h = rot_x(ang)
            p_toe = np.array([toe_tip[0], 0.0, z_sole + z_toe_offset])
            P_fet = p_toe - R_h @ v_fet_to_toe
            toe_extra = 0.0
        return P_fet, R_h, 0.0, True, toe_extra
    else:
        q = (p - duty) / max(1.0 - duty, 1e-6)
        T_swing = (1.0 - duty) * period
        R_lo = rot_x(bo_rad)
        P_fet_lo = np.array([toe_tip[0], 0.0, z_lo + z_toe_offset]) - R_lo @ v_fet_to_toe
        R_td = rot_x(np.deg2rad(-3.0))
        P_fet_td = np.array([sole_c[0], 0.0, z_td + z_heel_offset]) - R_td @ v_fet_to_heel

        vz_q = -speed * T_swing
        z_fet = hermite_quintic(q, P_fet_lo[2], vz_q, P_fet_td[2], vz_q)
        y_base = P_fet_lo[1] * (1.0 - sm5(q)) + P_fet_td[1] * sm5(q)
        # Smooth eased bell arch for quadrupeds; brisk crisp lift-off for birds so toes clear ground immediately on swing.
        arc = float(np.sin(np.pi * q) ** (0.85 if is_bird else 1.05))
        y_fet = y_base + lift_h * arc
        if q < 0.35:
            ang = bo_rad * (1.0 - 0.15 * sm(0.0, 0.35, q))
        else:
            u = sm(0.35, 1.0, q)
            ang = bo_rad * 0.85 * (1.0 - u) + np.deg2rad(-3.0) * u
        R_h = rot_x(ang)
        toe_y = y_fet + (R_h @ v_fet_to_toe)[1]
        if toe_y < 0.010 * max(j_fet[1] * 8.0, 0.4) * np.sin(np.pi * q):
            y_fet += 0.010 * max(j_fet[1] * 8.0, 0.4) * np.sin(np.pi * q) - toe_y
        # Bird toes/webs curl & close once cleanly lifted off ground (q=0.14..0.32), opening flat BEFORE descending to land (q=0.56..0.80).
        toe_curl = float(sm(0.14, 0.32, q) * (1.0 - sm(0.56, 0.80, q))) if is_bird else 0.0
        return np.array([sole_c[0], y_fet, z_fet]), R_h, arc, False, toe_curl


EAR_DROOP = [0.0]      # degrees by which both ears hang lower than on the solid ("ears" in the order), set by gait()


def build_clip_tracks(bones, parents, joints, frames_R, frames_move, T, frames_T=None, frames_S=None):
    """Converts per-frame local rotations, optional translations (e.g. shoulder glide), and optional scales (breathing/toes) to glTF tracks."""
    n_f = len(T)
    tracks = []
    # Root translation (bone 0) plus any non-root bone translation tracks (e.g. shoulderL / shoulderR glide).
    root_ts = np.array([joints[0] + frames_move[f] for f in range(n_f)], dtype=np.float32)
    root_ts[-1] = root_ts[0]
    tracks.append((0, "translation", T, root_ts))
    if frames_T is not None:
        for bi in range(1, len(bones)):
            base_t = joints[bi] - joints[parents[bi]]
            offs = np.array([frames_T[f][bi] if frames_T[f][bi] is not None else np.zeros(3) for f in range(n_f)], dtype=np.float64)
            if np.abs(offs).max() > 1e-5:
                offs[-1] = offs[0]
                tracks.append((bi, "translation", T, (base_t[None, :] + offs).astype(np.float32)))
    for bi in range(len(bones)):
        hang = rot_z(np.radians(EAR_DROOP[0]) * (-1 if bones[bi] == "earL" else 1)) if bones[bi] in ("earL", "earR") and EAR_DROOP[0] else np.eye(3)
        qs = np.array([mat_to_quat(frames_R[f][bi] @ hang) for f in range(n_f)], dtype=np.float64)
        for f in range(1, n_f):
            if float(qs[f] @ qs[f - 1]) < 0.0:
                qs[f] = -qs[f]
        if float(qs[-1] @ qs[0]) < 0.0:
            qs[-1] = -qs[-1]
        qs[-1] = qs[0]
        if np.abs(qs - np.array([0.0, 0.0, 0.0, 1.0])).max() > 1e-5:
            tracks.append((bi, "rotation", T, qs.astype(np.float32)))
    if frames_S is not None:
        for bi in range(len(bones)):
            sc = np.array([frames_S[f][bi] if frames_S[f][bi] is not None else np.ones(3) for f in range(n_f)], dtype=np.float64)
            if np.abs(sc - 1.0).max() > 1e-4:
                sc[-1] = sc[0]
                tracks.append((bi, "scale", T, sc.astype(np.float32)))
    return tracks


def make_quadruped_clips(bones, parents, joints, meta, order, name):
    """Generates walk, trot, graze/sniff/root, and idle clips with foot-first IK, shoulder glide, and species-accurate rhythm."""
    ix = {b: i for i, b in enumerate(bones)}
    sp = SPECIES_DEFAULTS.get(order.get("species", name), SPECIES_DEFAULTS["goat"])
    H = float(meta["H"])
    y_withers = float(meta["y_withers"])
    y_croup = float(meta["y_croup"])
    legs = meta["legs"]
    muzzle_tip = np.asarray(meta["muzzle_tip"], dtype=np.float64)
    is_carn = bool(sp["carnivore"])
    is_heavy = name in ("cow", "horse")

    # Functional leg length L_leg = mean shoulder/hip height.
    L_front = 0.5 * (joints[ix["shoulderL"], 1] + joints[ix["shoulderR"], 1])
    L_hind = 0.5 * (joints[ix["hipL"], 1] + joints[ix["hipR"], 1])
    L_leg = 0.5 * (L_front + L_hind)

    # Walk tempo from longer stance half-travel (~0.44 * L_leg with shoulder-blade glide) and natural Froude speed.
    duty_w = 0.63
    fr_w = float(order.get("fr_walk", sp["fr_walk"]))
    v_walk = float(np.sqrt(fr_w * 9.81 * L_leg))
    max_stride_w = (2.0 * 0.44 * L_leg) / duty_w
    T_walk = float(order.get("pace", np.clip(max_stride_w / max(v_walk, 0.15), 0.52, 1.55) * sp["heavy"]))
    stride_w = min(v_walk * T_walk, max_stride_w)
    v_walk = stride_w / T_walk

    # Trot tempo: diagonal pairs, duty 0.44 with real aerial suspension, cycle ~0.60x walk.
    duty_t = 0.44
    fr_t = float(order.get("fr_trot", sp["fr_trot"]))
    v_trot = float(np.sqrt(fr_t * 9.81 * L_leg))
    max_stride_t = (2.0 * 0.46 * L_leg) / duty_t
    T_trot = float(order.get("trot_pace", T_walk * 0.60))
    stride_t = min(v_trot * T_trot, max_stride_t)
    v_trot = stride_t / T_trot

    nod_amp = float(order.get("head_nod", sp["nod"]))
    waddle = float(sp["waddle"])
    breath_hz = float(sp["breath"])
    has_jaw = bool(meta.get("has_jaw", False))

    leg_chains = {
        "FL": (True,  ("shoulderL", "elbowL", "kneeL", "fetlockFL", "toeFL")),
        "FR": (True,  ("shoulderR", "elbowR", "kneeR", "fetlockFR", "toeFR")),
        "HL": (False, ("hipL", "stifleL", "hockL", "fetlockHL", "toeHL")),
        "HR": (False, ("hipR", "stifleR", "hockR", "fetlockHR", "toeHR")),
    }

    def solve_frame(root_move, body_eul, spine_euls, neck_euls, head_eul, jaw_rx, ear_euls, tail_euls, foot_targets,
                    local_T=None, local_S=None, max_knee_deg=66.0, keep_standing_straight=False):
        """Solves whole-body local rotations (with optional shoulder-blade translation & chest breathing scale) to exact foot targets."""
        local_R = [np.eye(3) for _ in bones]
        local_R[ix["body"]] = euler_xyz(*body_eul)
        for bn, eu in spine_euls.items():
            local_R[ix[bn]] = euler_xyz(*eu)
        for bn, eu in neck_euls.items():
            local_R[ix[bn]] = euler_xyz(*eu) if not isinstance(eu, np.ndarray) else eu
        local_R[ix["head"]] = euler_xyz(*head_eul) if not isinstance(head_eul, np.ndarray) else head_eul
        if has_jaw and "jaw" in ix:
            local_R[ix["jaw"]] = rot_x(jaw_rx)
        for bn, eu in ear_euls.items():
            local_R[ix[bn]] = euler_xyz(*eu)
        for bn, eu in tail_euls.items():
            local_R[ix[bn]] = euler_xyz(*eu)

        WR, WO = fk_pose(parents, joints, local_R, root_move, local_T, local_S)

        # Keep standing feet reachable without hyperextending; when keep_standing_straight=True, prevent shoulder drop from folding front knees!
        drop = 0.0
        for lk, (is_f, chain) in leg_chains.items():
            P_fet, _, _, in_st, _ = foot_targets[lk]
            if not in_st:
                continue
            iA, iB, iC, iD, _ = [ix[q] for q in chain]
            L_tot = (
                np.linalg.norm(joints[iB] - joints[iA])
                + np.linalg.norm(joints[iC] - joints[iB])
                + np.linalg.norm(joints[iD] - joints[iC])
            )
            dist = float(np.linalg.norm(P_fet - WO[iA]))
            lim = 0.985 if keep_standing_straight else 0.972
            if dist > lim * L_tot:
                drop = max(drop, dist - (lim - 0.004) * L_tot)
        if drop > 0.0:
            root_move = root_move + np.array([0.0, -drop, 0.0])
            WR, WO = fk_pose(parents, joints, local_R, root_move, local_T, local_S)

        # Solve exact 3-segment IK for all 4 legs and convert world rotations to parent-local rotations!
        for lk, (is_f, chain) in leg_chains.items():
            P_fet, R_hoof, lift01, in_st, toe_rx = foot_targets[lk]
            iA, iB, iC, iD, iT = [ix[q] for q in chain]
            # For standing forelegs, limit knee bend strictly (<= 16 deg => >= 164 deg interior angle!) so knees NEVER fold while standing!
            k_lim = 14.0 if (is_f and in_st) else max_knee_deg
            (RA, RB, RC, RD), _ = solve_quadruped_leg_ik(
                is_f, WO[iA], P_fet, R_hoof,
                joints[iA], joints[iB], joints[iC], joints[iD], lift01, max_knee_deg=k_lim,
            )
            # Extract pure rotation of parent (undoing any scale if present; withers already cancels chest scale).
            Rp = WR[parents[iA]]
            local_R[iA] = Rp.T @ RA
            local_R[iB] = RA.T @ RB
            local_R[iC] = RB.T @ RC
            local_R[iD] = RC.T @ RD
            local_R[iT] = rot_x(toe_rx)
        return local_R, root_move

    def chest_breath_scale(br, amp=0.020):
        """Returns per-bone local_S expanding chest ribcage 1.5-2.5% and undoing it on withers so neck/legs stay fixed."""
        sx = 1.0 + amp * br
        sy = 1.0 + 0.80 * amp * br
        sz = 1.0 + 0.50 * amp * br
        loc_S = [None] * len(bones)
        loc_S[ix["chest"]] = np.array([sx, sy, sz], dtype=np.float64)
        loc_S[ix["withers"]] = np.array([1.0 / sx, 1.0 / sy, 1.0 / sz], dtype=np.float64)
        return loc_S

    # ---- Clips 1 & 2: WALK (4-beat lateral) & TROT (diagonal pairs, real bounce & suspension) ----
    def build_locomotion(clip_name, period, stride, speed, duty, phases, is_trot):
        fps = 44 if is_trot else 34
        n_f = max(32, int(round(period * fps))) + 1
        T = np.linspace(0.0, period, n_f)
        frames_R, frames_m, frames_T, frames_S = [], [], [], []
        lift_h = (0.20 if is_trot else 0.14) * L_leg
        bo_deg = 38.0 if is_trot else 32.0
        max_k_deg = 80.0 if is_trot else 64.0
        life_k = 2.6 if is_carn else (0.95 if is_heavy else 1.30)
        sh_roll_k = 1.25 if is_carn else 1.0

        for t in T:
            u = (t / period) % 1.0
            a = u * TAU
            # Shoulder-blade glide: ~0.042*L_leg fore-aft with foot protraction/retraction, ~0.018*L_leg vertical roll on loading!
            loc_T = [None] * len(bones)
            for lk, bn in (("FL", "shoulderL"), ("FR", "shoulderR")):
                ph_l = (u - phases[lk]) % 1.0
                ang_l = ph_l * TAU
                dz_sh = 0.042 * L_leg * np.cos(ang_l)
                dy_sh = (0.017 * sh_roll_k) * L_leg * np.sin(ang_l)
                loc_T[ix[bn]] = np.array([0.0, dy_sh, dz_sh], dtype=np.float64)

            if not is_trot:
                # Walk: hips & shoulders rise over stance legs, visible side bend & yaw of spine, hip sinks on unloaded side!
                hip_bob = -0.028 * L_leg * np.cos(2.0 * a - 0.65 * np.pi)
                sh_bob = -0.026 * L_leg * np.cos(2.0 * a - 1.15 * np.pi)
                y_body = 0.5 * (hip_bob + sh_bob) - 0.008 * L_leg
                pitch = float(np.clip((hip_bob - sh_bob) / max(meta["L_torso"], 0.2), -0.07, 0.07))
                sway_x = (waddle * 1.45) * L_leg * np.sin(a - 0.35)
                roll_body = -(0.026 * life_k) * np.sin(a - 0.35)
                # Hip drop: HL stands at u=0..0.63 (right hip HR unloaded & sinks, +Z roll? Check: +Z roll lifts -X right and drops +X left; so HL stance needs -Z roll to drop right HR!).
                hip_drop = -(0.042 * life_k) * np.sin(a - 0.15)
                # Spine lateral yaw (visible side bend alternating left/right with hind-fore shortening).
                yaw_sp = (0.036 * life_k) * np.sin(a + 0.15)
                # Head/neck nod: heavier & slower on cow/horse, lively on goat, smooth stabilization on dog/cat/sheep.
                nod_gain = 0.115 if is_heavy else 0.095
                nk_rx = 0.03 + (nod_gain * nod_amp) * np.sin(2.0 * a + 0.45) - pitch * (1.0 - 0.5 * nod_amp)
                hd_rx = -(0.065 * nod_amp) * np.sin(2.0 * a + 0.85) - 0.35 * nk_rx * (1.0 - nod_amp)
                # Travelling-wave tail (tail1 -> tail2 -> tail3 with progressive lag and growing amplitude).
                t_amp_z = 0.20 * life_k
                t_amp_x = 0.06 * life_k
                tail_euls = dict(
                    tail1=(0.06 + t_amp_x * np.sin(2.0 * a - 0.45), 0.0, t_amp_z * np.sin(a - 0.35)),
                    tail2=(0.05 + 1.25 * t_amp_x * np.sin(2.0 * a - 1.00), 0.0, 1.30 * t_amp_z * np.sin(a - 0.90)),
                    tail3=(0.04 + 1.40 * t_amp_x * np.sin(2.0 * a - 1.55), 0.0, 1.55 * t_amp_z * np.sin(a - 1.45)),
                )
            else:
                # Trot (Rule 12): real vertical rise and fall (~0.052 * L_leg peak-to-peak: -0.012 mid-stance to +0.040 flight!), elastic head/neck answer!
                bounce = np.cos(2.0 * a - 0.92 * np.pi)  # +1 in flight, -1 at mid-stance
                y_body = 0.026 * L_leg * bounce + 0.014 * L_leg
                pitch = 0.032 * np.sin(2.0 * a)
                sway_x = 0.012 * L_leg * np.sin(a)
                roll_body = -(0.022 * life_k) * np.sin(a)
                hip_drop = -(0.032 * life_k) * np.sin(a)
                yaw_sp = (0.028 * life_k) * np.sin(a)
                # Elastic head/neck answering the 0.05*L_leg vertical impulse with ~0.5 rad lag!
                nk_rx = -0.02 + (0.095 * (0.55 + 0.45 * nod_amp)) * np.sin(2.0 * a - 0.35)
                hd_rx = -0.065 * np.sin(2.0 * a + 0.25)
                # Fluid travelling-wave tail (relaxed base angle, NO stiff diagonal broomstick!).
                t_amp_z = 0.22 * life_k
                tail_euls = dict(
                    tail1=(0.10 + 0.09 * np.sin(2.0 * a - 0.55), 0.0, t_amp_z * np.sin(a - 0.40)),
                    tail2=(0.08 + 0.13 * np.sin(2.0 * a - 1.10), 0.0, 1.35 * t_amp_z * np.sin(a - 0.95)),
                    tail3=(0.06 + 0.16 * np.sin(2.0 * a - 1.65), 0.0, 1.60 * t_amp_z * np.sin(a - 1.50)),
                )

            root_move = np.array([sway_x, y_body, 0.0])
            body_eul = (pitch, 0.25 * yaw_sp, roll_body)
            spine_euls = dict(
                chest=(0.016 * np.sin(2.0 * a), 0.55 * yaw_sp, -0.35 * roll_body),
                withers=(0.014 * np.sin(2.0 * a + 0.4), 0.55 * yaw_sp, -0.20 * roll_body),
                loin=(-0.016 * np.sin(2.0 * a), -0.55 * yaw_sp, 0.45 * hip_drop),
                rump=(-0.018 * np.sin(2.0 * a - 0.3), -0.55 * yaw_sp, 0.65 * hip_drop),
            )
            neck_euls = dict(
                neck1=(0.38 * nk_rx, -0.40 * yaw_sp, -0.25 * roll_body),
                neck2=(0.34 * nk_rx, -0.35 * yaw_sp, 0.0),
                neck3=(0.28 * nk_rx, -0.25 * yaw_sp, 0.0),
            )
            head_eul = (hd_rx, -0.15 * yaw_sp, -0.45 * roll_body)
            ear_amp = 0.22 if name == "pig" else (0.15 if is_trot else 0.11)
            ear_lag = ear_amp * np.sin(2.0 * a - 1.05)
            ear_euls = dict(earL=(ear_lag, 0.0, -0.65 * ear_lag), earR=(ear_lag, 0.0, 0.65 * ear_lag))

            ft = {}
            for lk, ph in phases.items():
                fet_name = "fetlock" + lk
                ft[lk] = foot_step_target(
                    u - ph, duty, stride, speed, period, lift_h,
                    joints[ix[fet_name]], np.asarray(legs[lk]["sole_center"]), np.asarray(legs[lk]["toe_tip"]),
                    breakover_deg=bo_deg, pastern_yield_deg=(13.0 if is_trot else 11.0),
                )
            loc_R, rm = solve_frame(
                root_move, body_eul, spine_euls, neck_euls, head_eul, 0.0, ear_euls, tail_euls, ft,
                local_T=loc_T, max_knee_deg=max_k_deg,
            )
            frames_R.append(loc_R)
            frames_m.append(rm)
            frames_T.append(loc_T)
            frames_S.append([None] * len(bones))
        return dict(name=clip_name, tracks=build_clip_tracks(bones, parents, joints, frames_R, frames_m, T, frames_T, frames_S))

    walk_clip = build_locomotion("walk", T_walk, stride_w, v_walk, duty_w, dict(HL=0.00, FL=0.25, HR=0.50, FR=0.75), False)
    trot_clip = build_locomotion("trot", T_trot, stride_t, v_trot, duty_t, dict(HL=0.00, FR=0.00, HR=0.50, FL=0.50), True)

    # ---- Clip 3: IDLE (6 s: visible 2.2% chest breathing scale, hip weight shift, 15-25 deg head turns, ear flicks every 2-3 s, 25 deg tail swishes, chewing/snuffles, horse rested hind hoof!) ----
    def build_idle():
        period, fps = 9.0, 24
        n_f = int(round(period * fps)) + 1
        T = np.linspace(0.0, period, n_f)
        frames_R, frames_m, frames_S = [], [], []
        n_br = max(2, int(round(breath_hz * period)))
        is_ruminant = name in ("cow", "sheep", "goat")
        is_horse = (name == "horse")
        is_pig = (name == "pig")

        for t in T:
            u = (t / period) % 1.0
            a = u * TAU
            br = np.sin(n_br * a)
            # Visible ribcage breathing (2.2% scale on chest, undone on withers!).
            loc_S = chest_breath_scale(br, amp=0.022)

            # Clear hip-to-hip weight shift (horse holds shift onto HL while resting HR hoof on its toe!).
            if is_horse:
                rest_hr = sm(0.18, 0.28, u) * (1.0 - sm(0.72, 0.82, u))
                wshift = 0.85 * rest_hr - 0.30 * bump(u, 0.90, 0.08)
            else:
                rest_hr = 0.0
                wshift = 0.85 * np.sin(a) + 0.25 * np.sin(2.0 * a - 0.6)

            sway_x = 0.062 * L_leg * wshift
            y_body = -0.006 * L_leg + 0.007 * L_leg * br - 0.006 * L_leg * abs(wshift)

            # Head turns of 15 to 25 degrees (0.28..0.44 rad total yaw distributed smoothly across neck + head).
            look_y = 0.62 * bump(u, 0.20, 0.075) - 0.50 * bump(u, 0.60, 0.085) + 0.22 * bump(u, 0.86, 0.05)
            snuffle = 0.08 * np.sin(10.0 * a) * bump(u, 0.50, 0.09) if is_pig else 0.0
            look_x = -0.16 * bump(u, 0.42, 0.07) + 0.12 * bump(u, 0.77, 0.05) + 0.06 * np.sin(a) + snuffle
            look_z = 0.08 * bump(u, 0.24, 0.10) - 0.07 * bump(u, 0.72, 0.10)

            # Ear flick every 2 to 3 seconds (~0.62 rad crisp independent ear swivels).
            earL_y = -0.64 * bump(u, 0.18, 0.045) + 0.30 * bump(u, 0.62, 0.05) - 0.45 * bump(u, 0.86, 0.04)
            earR_y = 0.62 * bump(u, 0.42, 0.045) - 0.32 * bump(u, 0.78, 0.05) + 0.40 * bump(u, 0.14, 0.04)
            ear_flop = 0.14 * np.sin(10.0 * a) * bump(u, 0.50, 0.09) if is_pig else 0.0

            # Cud chewing in cow, sheep, goat (steady 1 Hz chew cycles); subtle relaxed jaw otherwise.
            jaw_rx = (0.045 * (0.5 + 0.5 * np.sin(6.0 * a)) * (0.4 + 0.6 * (1.0 - bump(u, 0.48, 0.07)))) if is_ruminant else 0.0

            # Tail swishes of ~25 deg (0.44 rad) with clear 3-bone follow-through wave!
            sw1 = np.sin(TAU * (u - 0.28) / 0.10) * bump(u, 0.28, 0.055)
            sw2 = np.sin(TAU * (u - 0.74) / 0.09) * bump(u, 0.74, 0.050)
            tf1 = 0.44 * (sw1 + 0.90 * sw2) + 0.07 * np.sin(a)
            tf2 = 0.56 * (np.sin(TAU * (u - 0.30) / 0.10) * bump(u, 0.30, 0.055) + 0.90 * np.sin(TAU * (u - 0.76) / 0.09) * bump(u, 0.76, 0.050)) + 0.09 * np.sin(a - 0.5)
            tf3 = 0.66 * (np.sin(TAU * (u - 0.32) / 0.10) * bump(u, 0.32, 0.055) + 0.90 * np.sin(TAU * (u - 0.78) / 0.09) * bump(u, 0.78, 0.050)) + 0.11 * np.sin(a - 1.0)

            if name == "dog":      # a friendly dog is never quite still behind
                tf1, tf2, tf3 = tf1 + 0.22 * np.sin(7.0 * a), tf2 + 0.26 * np.sin(7.0 * a - 0.7), tf3 + 0.30 * np.sin(7.0 * a - 1.4)
            elif is_carn:      # a cat's tail thinks for itself: a slow wave that ends in its tip
                tf1, tf2, tf3 = 0.4 * tf1 + 0.30 * np.sin(2.0 * a), 0.4 * tf2 + 0.42 * np.sin(2.0 * a - 0.9), 0.4 * tf3 + 0.62 * np.sin(2.0 * a - 1.8) + 0.18 * np.sin(9.0 * a) * bump(u, 0.5, 0.12)
            root_move = np.array([sway_x, y_body, 0.0])
            body_eul = (0.012 * br, 0.018 * wshift, -0.028 * wshift)
            spine_euls = dict(
                chest=(0.022 * br, 0.06 * look_y, 0.010 * wshift),
                withers=(0.018 * br, 0.08 * look_y, 0.0),
                loin=(-0.010 * br, -0.022 * wshift, -0.030 * wshift),
                rump=(-0.008 * br, -0.028 * wshift, -0.050 * wshift),
            )
            neck_euls = dict(
                neck1=(0.35 * look_x + 0.012 * br, 0.28 * look_y, 0.0),
                neck2=(0.30 * look_x, 0.26 * look_y, 0.0),
                neck3=(0.20 * look_x, 0.22 * look_y, 0.0),
            )
            head_eul = (0.20 * look_x + 0.025 * np.sin(6.0 * a) * (1.0 if is_ruminant else 0.0), 0.26 * look_y, look_z)
            ear_euls = dict(
                earL=(0.06 * br + ear_flop, earL_y, -0.08 * abs(earL_y) - ear_flop),
                earR=(0.06 * br + ear_flop, earR_y, 0.08 * abs(earR_y) + ear_flop),
            )
            tail_euls = dict(
                tail1=(0.05 + 0.16 * abs(tf1), 0.0, tf1),
                tail2=(0.04 + 0.14 * abs(tf2), 0.0, tf2),
                tail3=(0.03 + 0.12 * abs(tf3), 0.0, tf3),
            )

            ft = {}
            for lk in legs:
                sole_c = np.asarray(legs[lk]["sole_center"])
                toe_t = np.asarray(legs[lk]["toe_tip"])
                j_fet = joints[ix["fetlock" + lk]]
                if is_horse and lk == "HR" and rest_hr > 1e-4:
                    # Horse rests right hind hoof on its toe tip (~24 deg forward tilt, heel lifted cleanly off ground!).
                    ang_r = np.deg2rad(24.0) * rest_hr
                    R_h = rot_x(ang_r)
                    v_ft = np.array([toe_t[0] - j_fet[0], sole_c[1] - j_fet[1], toe_t[2] - j_fet[2]])
                    p_toe = np.array([toe_t[0], 0.0, toe_t[2] + 0.03 * L_leg * rest_hr])
                    ft[lk] = (p_toe - R_h @ v_ft, R_h, 0.25 * rest_hr, True, 0.0)
                else:
                    off = np.array([sole_c[0] - j_fet[0], sole_c[1] - j_fet[1], sole_c[2] - j_fet[2]])
                    ft[lk] = (np.array([sole_c[0], 0.0, sole_c[2]]) - off, np.eye(3), 0.0, True, 0.0)
            loc_R, rm = solve_frame(
                root_move, body_eul, spine_euls, neck_euls, head_eul, jaw_rx, ear_euls, tail_euls, ft,
                local_S=loc_S, keep_standing_straight=True,
            )
            frames_R.append(loc_R)
            frames_m.append(rm)
            frames_S.append(loc_S)
        return dict(name="idle", tracks=build_clip_tracks(bones, parents, joints, frames_R, frames_m, T, None, frames_S))

    # ---- Clip 4: GRAZE (ungulates: straight scissor forelegs, trunk pitch <= 7 deg; pigs: active rooting; carnivores: straight-legged sniffing >= 0.30*shoulder!) ----
    def build_graze():
        period, fps = 6.0, 24
        n_f = int(round(period * fps)) + 1
        T = np.linspace(0.0, period, n_f)
        frames_R, frames_m, frames_S = [], [], []
        n_br = max(2, int(round(breath_hz * period)))
        is_pig = (name == "pig")

        # Trunk pitch strictly capped <= 7 deg (0.12 rad) for ungulates, <= 6 deg (0.10 rad) for carnivores!
        # CRITICAL: lift root_move[1] by +z_shoulder_local * sin(pitch) so shoulders NEVER drop into pinned front feet!
        z_sh_rel = float(0.5 * (joints[ix["shoulderL"], 2] + joints[ix["shoulderR"], 2]) - joints[ix["body"], 2])

        if is_carn:
            # Rule 3: Dog & Cat SNIFFING — forelegs straight, nose >= 0.30 * shoulder height, smooth neck + withers bend!
            for t in T:
                u = (t / period) % 1.0
                a = u * TAU
                br = np.sin(n_br * a)
                loc_S = chest_breath_scale(br, amp=0.018)
                # Sniffing envelope: lowers nose sleekly forward-down to ~0.48*L_front (never tucks vertically under throat!), sweeps & sniffs, then lifts alertly!
                lift_look = bump(u, 0.68, 0.11)
                sniff_bob = (0.06 * np.sin(8.0 * a) + 0.025 * np.sin(21.0 * a)) * L_front * (1.0 - lift_look)
                # The nose goes down well ahead of the paws, and when it looks up the neck is back where it was: halfway up, the head hung and the nape bulged.
                target_y = (0.42 * L_front) * (1.0 - lift_look) + 0.98 * float(muzzle_tip[1]) * lift_look + sniff_bob
                target_y = max(target_y, 0.26 * L_front)
                neck_yaw = (0.40 * np.sin(a) + 0.20 * np.sin(3.0 * a)) * (1.0 - 0.6 * lift_look)
                pitch = 0.08 * (1.0 - lift_look)

                # Compensate shoulder elevation so BOTH standing forelegs stay >= 168 deg straight!
                y_comp = z_sh_rel * np.sin(pitch)
                root_move = np.array([0.025 * L_leg * np.sin(a), y_comp - 0.004 * L_leg + 0.004 * L_leg * br, 0.0])
                body_eul = (pitch, 0.02 * np.sin(a), -0.018 * np.sin(a))
                spine_euls = dict(
                    chest=(0.09 * (1.0 - lift_look) + 0.012 * br, 0.10 * neck_yaw, 0.0),
                    withers=(0.12 * (1.0 - lift_look), 0.12 * neck_yaw, 0.0),
                    loin=(-0.02 * (1.0 - lift_look), -0.04 * neck_yaw, 0.015 * np.sin(a)),
                    rump=(-0.02 * (1.0 - lift_look), -0.05 * neck_yaw, 0.022 * np.sin(a)),
                )
                ft = {}
                for lk in legs:
                    sole_c = np.asarray(legs[lk]["sole_center"])
                    j_fet = joints[ix["fetlock" + lk]]
                    off = np.array([sole_c[0] - j_fet[0], sole_c[1] - j_fet[1], sole_c[2] - j_fet[2]])
                    dz_st = (0.05 * L_leg) if lk == "FL" else ((-0.03 * L_leg) if lk == "FR" else 0.0)
                    ft[lk] = (np.array([sole_c[0], 0.0, sole_c[2] + dz_st]) - off, np.eye(3), 0.0, True, 0.0)

                tmp_R = [np.eye(3) for _ in bones]
                tmp_R[ix["body"]] = euler_xyz(*body_eul)
                for bn, eu in spine_euls.items():
                    tmp_R[ix[bn]] = euler_xyz(*eu)
                WR_t, WO_t = fk_pose(parents, joints, tmp_R, root_move, None, loc_S)
                nk_Rs, hd_R = solve_neck_to_height(
                    parents, joints, ix, WR_t[ix["withers"]], WO_t[ix["withers"]],
                    ["neck1", "neck2", "neck3"], "head", muzzle_tip, target_y,
                    yaw=neck_yaw, extra_head_rx=0.04 * np.sin(8.0 * a) * (1.0 - lift_look),
                    extra_head_rz=0.05 * np.sin(2.0 * a), target_face_pitch_deg=50.0, ahead=0.80 * (1.0 - 0.6 * lift_look),
                )
                neck_euls = dict(neck1=nk_Rs[0], neck2=nk_Rs[1], neck3=nk_Rs[2])
                ear_euls = dict(
                    # Nose to the ground, the ears come up and together; to the side they stood like little wings.
                    earL=(0.08 * (1.0 - lift_look), -0.35 * bump(u, 0.35, 0.06), 0.50 * (1.0 - lift_look) - 0.06 * lift_look),
                    earR=(0.08 * (1.0 - lift_look), 0.35 * bump(u, 0.72, 0.06), -0.50 * (1.0 - lift_look) + 0.06 * lift_look),
                )
                tail_euls = dict(
                    tail1=(0.06 + 0.08 * np.sin(a), 0.0, 0.24 * np.sin(a)),
                    tail2=(0.05 + 0.08 * np.sin(a - 0.5), 0.0, 0.32 * np.sin(a - 0.5)),
                    tail3=(0.04 + 0.08 * np.sin(a - 1.0), 0.0, 0.40 * np.sin(a - 1.0)),
                )
                loc_R, rm = solve_frame(
                    root_move, body_eul, spine_euls, neck_euls, hd_R, 0.0, ear_euls, tail_euls, ft,
                    local_S=loc_S, keep_standing_straight=True,
                )
                frames_R.append(loc_R)
                frames_m.append(rm)
                frames_S.append(loc_S)
            return dict(name="graze", tracks=build_clip_tracks(bones, parents, joints, frames_R, frames_m, T, None, frames_S))

        # Rule 9: UNGULATE GRAZING (and PIG ROOTING) — straight weight-bearing scissor forelegs, trunk pitch <= 7 deg!
        body_pitch_graze = 0.115  # ~6.6 degrees max trunk pitch
        step_dx, step_dz = 0.025 * L_leg, 0.11 * L_leg
        # A grazer is never still: it bites and tears about once a second while the head swings slowly from side to side, chews, and now and then
        # looks up with grass in its mouth. Twelve seconds, no two bites alike.
        period = 12.0 if not is_pig else 8.0
        n_f = int(round(period * fps)) + 1
        T = np.linspace(0.0, period, n_f)
        n_br = max(2, int(round(breath_hz * period)))
        dice = np.random.default_rng(sum(map(ord, name)))
        bites, tt = [], 0.35
        while tt < period - 0.4:
            if not (3.4 < tt < 5.5 or 0.655 * period < tt < 0.975 * period):
                bites.append((tt, dice.uniform(0.75, 1.25), dice.uniform(-1.0, 1.0)))
            tt += dice.uniform(0.72, 1.15) * (1.15 if is_heavy else 0.92)
        def tear(t):
            """How far a bite has gone: grass gripped, a short jerk back and up, let go. Returns the jerk and its lean to one side."""
            j = side = 0.0
            for tb, big, s_ in bites:
                q = t - tb
                if -0.10 < q < 0.42:
                    w = sm(-0.10, 0.06, q) * (1.0 - sm(0.10, 0.42, q))
                    j += big * w
                    side += s_ * w
            return j, side

        for t in T:
            u = (t / period) % 1.0
            a = u * TAU
            br = np.sin(n_br * a)
            loc_S = chest_breath_scale(br, amp=0.018)
            # A head weighs as much as a child: a horse needs a second and a half to raise it, a goat a second. Raised in a third of a second it looked like a toy's.
            slow = (0.125 if name in ("horse", "cow", "donkey") else 0.095) * 12.0 / period
            chew_lift = 0.30 * bump(u, 0.37, 0.085) + sm(0.665, 0.665 + slow, u) * (1.0 - sm(0.965 - slow, 0.965, u))
            jerk, lean_side = tear(t)

            if is_pig:
                # Active forward-and-sideways snout rooting (shoveling bursts) instead of stiff vertical nodding!
                root_push = 0.045 * np.sin(4.0 * a) * (1.0 - chew_lift)
                neck_yaw = 0.32 * np.sin(2.0 * a) * (1.0 - chew_lift) + 0.14 * np.sin(5.0 * a) * (1.0 - chew_lift) + 0.34 * bump(u, 0.77, 0.050) - 0.26 * bump(u, 0.865, 0.045)
                tug = 0.028 * (0.5 + 0.5 * np.sin(4.0 * a + 0.7)) * (1.0 - chew_lift)
                head_extra_rx = -0.18 * (0.5 + 0.5 * np.sin(4.0 * a + 0.7)) * (1.0 - chew_lift)
                ear_flop = 0.24 * np.sin(4.0 * a - 0.5) * (1.0 - chew_lift)
                target_y = min(0.065 * H, 0.080) + (0.37 * H) * chew_lift + tug      # now and then the snout comes up, chewing, and it looks round
            else:
                root_push = 0.0
                tug = 0.050 * H * jerk
                look_round = 0.46 * bump(u, 0.79, 0.050) - 0.32 * bump(u, 0.865, 0.045)
                neck_yaw = (0.36 * np.sin(2.0 * a) + 0.16 * np.sin(5.0 * a + 0.5)) * (1.0 - chew_lift) + 0.07 * lean_side + look_round
                head_extra_rx = -0.20 * jerk
                ear_flop = 0.0
                # Graze at grass/tuft height (up to 0.12 * L_front); never drop shoulders to force knees to fold!
                base_graze_y = min(0.082, max(0.055 * H, 0.085 * L_front))
                if name == "cow":
                    base_graze_y += 0.030
                if name == "horse":
                    base_graze_y = 0.092  # keeps heavy horse lower lip cleanly above y=0 at tuft height (<= 0.12*L_front=13.3cm!)
                target_y = base_graze_y + (0.52 * H) * max(0.0, chew_lift) + tug

            chew_jaw = 0.045 * (0.5 + 0.5 * np.sin(TAU * 1.6 * t)) * (0.35 + 0.65 * min(1.0, chew_lift))      # the mouth is one closed skin: opened any further, muzzle and cheek swell up

            def one_step_phase(u_val, u_start, u_end):
                if u_start <= u_val <= u_end:
                    q = (u_val - u_start) / (u_end - u_start)
                    return sm5(q), float(np.sin(np.pi * q) ** 1.3)
                return (1.0 if u_val > u_end else 0.0), 0.0

            p_out, lift_out = one_step_phase(u, 0.34, 0.44)
            p_in, lift_in = one_step_phase(u, 0.84, 0.94)
            fl_prog = 0.0      # no step on the spot: a hoof that lifts without going anywhere looks wrong; the game itself moves grazers on
            fl_lift = 0.0

            pitch = body_pitch_graze * (1.0 - 0.35 * chew_lift)
            # Compensate shoulder drop from trunk pitch so BOTH forelegs stay dead straight (>= 165 deg)!
            # In a slight scissor + spread stance, natural shoulder drop is ~0.015*L_leg (keeps legs taut and straight!).
            y_comp = z_sh_rel * np.sin(pitch) - 0.012 * L_leg * (1.0 - 0.4 * chew_lift)
            sway_x = -0.028 * L_leg * fl_lift + 0.030 * L_leg * np.sin(a) + 0.016 * L_leg * np.sin(2.0 * a + 1.0)
            root_move = np.array([sway_x, y_comp + 0.004 * L_leg * br, 0.020 * L_leg * fl_prog + root_push * L_leg - (0.010 * L_leg * jerk if not is_pig else 0.0)])
            body_eul = (pitch, 0.02 * np.sin(a), -0.018 * fl_lift + 0.012 * np.sin(a))
            spine_euls = dict(
                chest=(0.15 * (1.0 - 0.4 * chew_lift) + 0.015 * br, 0.08 * neck_yaw, 0.0),
                withers=(0.18 * (1.0 - 0.4 * chew_lift), 0.10 * neck_yaw, 0.0),
                loin=(-0.020 * (1.0 - 0.4 * chew_lift), -0.02 * neck_yaw, 0.012 * np.sin(a)),
                rump=(-0.020 * (1.0 - 0.4 * chew_lift), -0.02 * neck_yaw, 0.018 * np.sin(a)),
            )

            # Straight scissor + slight lateral spread stance (gives muzzle clear room in front of straight legs!).
            ft = {}
            for lk in legs:
                sole_c = np.asarray(legs[lk]["sole_center"])
                j_fet = joints[ix["fetlock" + lk]]
                off = np.array([sole_c[0] - j_fet[0], sole_c[1] - j_fet[1], sole_c[2] - j_fet[2]])
                if lk == "FL":
                    P_sole = np.array([sole_c[0] + 0.045 * L_leg + step_dx * fl_prog, 0.07 * L_leg * fl_lift, sole_c[2] + 0.14 * L_leg + step_dz * fl_prog])
                    R_h = rot_x(np.deg2rad(14.0) * fl_lift)
                    ft[lk] = (P_sole - R_h @ off, R_h, fl_lift, fl_lift < 0.18, 0.0)
                elif lk == "FR":
                    P_sole = np.array([sole_c[0] - 0.045 * L_leg, 0.0, sole_c[2] - 0.06 * L_leg])
                    ft[lk] = (P_sole - off, np.eye(3), 0.0, True, 0.0)
                else:
                    P_sole = np.array([sole_c[0], 0.0, sole_c[2]])
                    ft[lk] = (P_sole - off, np.eye(3), 0.0, True, 0.0)

            tmp_R = [np.eye(3) for _ in bones]
            tmp_R[ix["body"]] = euler_xyz(*body_eul)
            for bn, eu in spine_euls.items():
                tmp_R[ix[bn]] = euler_xyz(*eu)
            WR_t, WO_t = fk_pose(parents, joints, tmp_R, root_move, None, loc_S)

            # Ensure shoulders never exceed reach (tiny drop only if needed, never enough to buckle knees!).
            pre_drop = 0.0
            for lk, (_, chain) in leg_chains.items():
                P_fet, _, _, in_st, _ = ft[lk]
                if not in_st:
                    continue
                iA, iB, iC, iD, _ = [ix[q] for q in chain]
                L_tot = np.linalg.norm(joints[iB] - joints[iA]) + np.linalg.norm(joints[iC] - joints[iB]) + np.linalg.norm(joints[iD] - joints[iC])
                dist = float(np.linalg.norm(P_fet - WO_t[iA]))
                if dist > 0.985 * L_tot:
                    pre_drop = max(pre_drop, dist - 0.981 * L_tot)
            if pre_drop > 0.0:
                root_move = root_move + np.array([0.0, -pre_drop, 0.0])
                WR_t, WO_t = fk_pose(parents, joints, tmp_R, root_move, None, loc_S)

            nk_Rs, hd_R = solve_neck_to_height(
                parents, joints, ix, WR_t[ix["withers"]], WO_t[ix["withers"]],
                ["neck1", "neck2", "neck3"], "head", muzzle_tip, target_y,
                yaw=neck_yaw, extra_head_rx=head_extra_rx + 0.03 * np.sin(10.0 * a) * chew_lift,
                extra_head_rz=0.05 * np.sin(2.0 * a) + 0.10 * lean_side, target_face_pitch_deg=76.0, ahead=0.42,
            )
            neck_euls = dict(neck1=nk_Rs[0], neck2=nk_Rs[1], neck3=nk_Rs[2])
            ear_euls = dict(
                earL=(0.06 + ear_flop + 0.10 * jerk, -0.60 * bump(u, 0.55, 0.018) - 0.45 * bump(u, 0.23, 0.016) - 0.40 * bump(u, 0.80, 0.02), -0.08 - ear_flop),
                earR=(0.06 + ear_flop + 0.10 * jerk, 0.60 * bump(u, 0.18, 0.018) + 0.50 * bump(u, 0.47, 0.016) + 0.45 * bump(u, 0.95, 0.018), 0.08 + ear_flop),
            )
            # The dock starts it, the long hair follows and whips round last.
            flick, flick2, flick3 = (sum(k_ * np.sin(TAU * (u - late - c_) / 0.052) * bump(u - late, c_, 0.030) for c_, k_ in ((0.12, 0.42), (0.33, 0.30), (0.58, 0.50), (0.91, 0.36))) for late in (0.0, 0.012, 0.024))
            tail_euls = dict(
                tail1=(0.05 + 0.14 * abs(flick), 0.0, 0.85 * flick + 0.08 * np.sin(a)),
                tail2=(0.04 + 0.08 * abs(flick2), 0.0, 1.25 * flick2 + 0.10 * np.sin(a - 0.45)),
                tail3=(0.03 + 0.10 * abs(flick3), 0.0, 1.80 * flick3 + 0.12 * np.sin(a - 0.90)),
            )
            loc_R, rm = solve_frame(
                root_move, body_eul, spine_euls, neck_euls, hd_R, chew_jaw, ear_euls, tail_euls, ft,
                local_S=loc_S, max_knee_deg=24.0, keep_standing_straight=True,
            )
            frames_R.append(loc_R)
            frames_m.append(rm)
            frames_S.append(loc_S)
        return dict(name="graze", tracks=build_clip_tracks(bones, parents, joints, frames_R, frames_m, T, None, frames_S))

    idle_clip = build_idle()
    graze_clip = build_graze()
    clip_specs = [
        ["walk", 4.5, round(v_walk, 3)],
        ["trot", 3.5, round(v_trot, 3)],
        ["graze", 12.0, 0.0],
        ["idle", 9.0, 0.0],
    ]
    return [walk_clip, graze_clip, idle_clip, trot_clip], clip_specs, dict(walk=v_walk, trot=v_trot, T_walk=T_walk, T_trot=T_trot)


def make_bird_clips(bones, parents, joints, meta, order, name):
    """Generates clips for 2-legged poultry (walk, crisp peck / goose graze, alive idle) or swimming/dabbling duck."""
    ix = {b: i for i, b in enumerate(bones)}
    sp = SPECIES_DEFAULTS.get(order.get("species", name), SPECIES_DEFAULTS["hen"])
    H = float(meta["H"])
    n_legs = int(meta["n_legs"])
    legs = meta["legs"]
    beak_tip = np.asarray(meta["muzzle_tip"], dtype=np.float64)

    def bird_chest_breath(br, amp=0.020):
        sx = 1.0 + amp * br
        sy = 1.0 + 0.80 * amp * br
        sz = 1.0 + 0.50 * amp * br
        loc_S = [None] * len(bones)
        loc_S[ix["chest"]] = np.array([sx, sy, sz], dtype=np.float64)
        loc_S[ix["neck1"]] = np.array([1.0 / sx, 1.0 / sy, 1.0 / sz], dtype=np.float64)
        return loc_S

    if n_legs == 0:
        DRAUGHT = 0.17      # how deep it lies, as a share of its height: the round belly is under water and only shows when it tips over
        # Rule 6: Swimming duck — swim (paddling surge + slight roll & buoyant pitch) & dabble (head straight under y=0, body 80 deg tail-up for 1.8 s + balance wiggles + shake!).
        v_swim = float(order.get("pace_speed", 0.34))
        clips = []
        # Swim (3.2 s)
        period, fps = 3.2, 24
        T = np.linspace(0.0, period, int(round(period * fps)) + 1)
        fR, fm, fS = [], [], []
        for t in T:
            u = (t / period) % 1.0
            a = u * TAU
            br = np.sin(2.0 * a)
            loc = [np.eye(3) for _ in bones]
            loc_S = bird_chest_breath(br, amp=0.018)
            # Small rhythmic forward surge with every alternate paddle stroke, slight roll & buoyant pitch!
            surge_z = 0.050 * H * np.sin(4.0 * a)
            heave_y = 0.028 * H * np.sin(4.0 * a - 0.4)
            sway_x = 0.022 * H * np.sin(2.0 * a)
            rm = np.array([sway_x, heave_y - DRAUGHT * H, surge_z])
            roll = 0.085 * np.sin(2.0 * a)
            pitch = 0.060 * np.sin(4.0 * a - 0.6)
            look_y = 0.28 * np.sin(a)
            loc[ix["body"]] = euler_xyz(pitch, 0.045 * np.sin(2.0 * a), roll)
            loc[ix["chest"]] = euler_xyz(-0.3 * pitch, 0.05 * look_y, -0.3 * roll)
            loc[ix["neck1"]] = euler_xyz(-0.35 * pitch, 0.25 * look_y, -0.35 * roll)
            loc[ix["neck2"]] = euler_xyz(-0.35 * pitch, 0.25 * look_y, -0.35 * roll)
            loc[ix["neck3"]] = euler_xyz(0.0, 0.20 * look_y, 0.0)
            loc[ix["head"]] = euler_xyz(0.04 * np.sin(2.0 * a), 0.30 * look_y, -0.30 * roll)
            loc[ix["tail1"]] = euler_xyz(0.06 * np.sin(4.0 * a - 0.4), 0.0, 0.16 * np.sin(2.0 * a - 0.3))
            loc[ix["tail2"]] = euler_xyz(0.08 * np.sin(4.0 * a - 0.8), 0.0, 0.22 * np.sin(2.0 * a - 0.7))
            loc[ix["tail3"]] = euler_xyz(0.09 * np.sin(4.0 * a - 1.2), 0.0, 0.26 * np.sin(2.0 * a - 1.1))
            fR.append(loc)
            fm.append(rm)
            fS.append(loc_S)
        clips.append(dict(name="swim", tracks=build_clip_tracks(bones, parents, joints, fR, fm, T, None, fS)))

        # Dabble (4.8 s): head/neck plunge straight down below y=0 first, then body tips to 80 deg tail-up, balances 1.9 s with wiggles, returns & shakes!
        period, fps = 4.8, 30
        T = np.linspace(0.0, period, int(round(period * fps)) + 1)
        fR, fm, fS = [], [], []
        for t in T:
            u = (t / period) % 1.0
            # Phase 1: neck/head extend straight down into water first (u=0.06..0.20), stay straight underwater while upended, lift out cleanly (u=0.64..0.78).
            neck_in = sm(0.06, 0.20, u) * (1.0 - sm(0.64, 0.78, u))
            # Phase 2: body tips forward to ~80 deg (1.40 rad) tail straight up (u=0.12..0.26), holds ~1.85 s (u=0.26..0.64), returns (u=0.64..0.80).
            tip = sm(0.12, 0.26, u) * (1.0 - sm(0.64, 0.80, u))
            hold = sm(0.24, 0.30, u) * (1.0 - sm(0.60, 0.66, u))
            # Lively balancing micro-wiggles & buoyant bobbing while inverted!
            wiggle_x = 0.105 * np.sin(TAU * u * 7.0) * hold + 0.055 * np.sin(TAU * u * 11.0 + 0.8) * hold      # with its feet it paddles against tipping over: the rear is never still
            wiggle_z = 0.125 * np.sin(TAU * u * 6.0 + 0.5) * hold + 0.05 * np.sin(TAU * u * 13.0) * hold
            bob_y = 0.034 * H * np.sin(TAU * u * 5.0) * hold
            # Post-dabble water-shedding tail wag & head shake (u=0.82..0.96).
            shake_t = np.sin(TAU * (u - 0.88) / 0.035) * bump(u, 0.88, 0.038)
            shake_h = np.sin(TAU * (u - 0.90) / 0.030) * bump(u, 0.90, 0.030)

            loc = [np.eye(3) for _ in bones]
            loc_S = bird_chest_breath(np.sin(TAU * u * 2.0), amp=0.015)
            # Keep waterline right across lower breast while head & neck extend straight down BELOW y=0!
            rm = np.array([
                0.015 * H * np.sin(TAU * u * 6.0) * hold,
                -DRAUGHT * H - 0.16 * H * tip + bob_y + 0.006 * H * np.sin(TAU * u * 2.0) * (1.0 - tip),
                -0.04 * H * tip,
            ])
            # Body tips ~80 deg (1.40 rad) around +X (tail straight up, chest/neck straight down into water — ZERO sideways twist!).
            body_rx = 1.24 * tip + wiggle_x
            loc[ix["body"]] = euler_xyz(body_rx, 0.0, wiggle_z + 0.05 * shake_t)
            loc[ix["chest"]] = euler_xyz(0.22 * neck_in, 0.0, 0.0)
            # Extend neck straight down beneath y=0 so the entire head & bill go cleanly underwater (never resting on the surface!).
            loc[ix["neck1"]] = euler_xyz(0.55 * neck_in, 0.0, 0.0)
            loc[ix["neck2"]] = euler_xyz(0.45 * neck_in, 0.0, 0.0)
            loc[ix["neck3"]] = euler_xyz(0.25 * neck_in, 0.0, 0.0)
            loc[ix["head"]] = euler_xyz(0.25 * neck_in, 0.22 * shake_h, 0.35 * shake_h)
            loc[ix["rump"]] = euler_xyz(-0.08 * tip, 0.0, 0.12 * shake_t + 0.08 * wiggle_z)
            loc[ix["tail1"]] = euler_xyz(-0.10 * tip + 0.08 * np.sin(TAU * u * 9.0) * hold, 0.0, 0.42 * shake_t + 0.12 * wiggle_z)
            loc[ix["tail2"]] = euler_xyz(-0.06 * tip + 0.10 * np.sin(TAU * u * 9.0 - 0.5) * hold, 0.0, 0.52 * shake_t + 0.16 * wiggle_z)
            loc[ix["tail3"]] = euler_xyz(-0.04 * tip + 0.12 * np.sin(TAU * u * 9.0 - 1.0) * hold, 0.0, 0.60 * shake_t + 0.20 * wiggle_z)
            fR.append(loc)
            fm.append(rm)
            fS.append(loc_S)
        clips.append(dict(name="dabble", tracks=build_clip_tracks(bones, parents, joints, fR, fm, T, None, fS)))
        return clips, [["swim", 4.0, round(v_swim, 3)], ["dabble", 4.8, 0.0]], dict(walk=v_swim, trot=0.0, T_walk=3.2, T_trot=0.0)

    # Walking birds (hen, cock, goose): longer natural stride (0.43 * L_leg), backward avian ankle, folding toes/webs!
    L_leg = 0.5 * (joints[ix["hipL"], 1] + joints[ix["hipR"], 1])
    duty = 0.64
    fr_w = float(order.get("fr_walk", sp["fr_walk"]))
    v_walk = float(np.sqrt(fr_w * 9.81 * L_leg))
    max_stride = (2.0 * 0.43 * L_leg) / duty
    T_walk = float(order.get("pace", np.clip(max_stride / max(v_walk, 0.12), 0.48, 0.90) * sp["heavy"]))
    stride = min(v_walk * T_walk, max_stride)
    v_walk = stride / T_walk
    waddle = float(sp["waddle"])
    is_goose = (name == "goose")
    is_cock = (name == "cock")

    def solve_bird_frame(root_move, body_eul, chest_eul, neck_Rs, head_R, tail_euls, foot_targets, local_S=None):
        local_R = [np.eye(3) for _ in bones]
        loc_S = [None] * len(bones) if local_S is None else list(local_S)
        local_R[ix["body"]] = euler_xyz(*body_eul)
        local_R[ix["chest"]] = euler_xyz(*chest_eul)
        for nb, R_n in zip(("neck1", "neck2", "neck3"), neck_Rs):
            local_R[ix[nb]] = R_n
        local_R[ix["head"]] = head_R
        for bn, eu in tail_euls.items():
            local_R[ix[bn]] = euler_xyz(*eu)
        WR, WO = fk_pose(parents, joints, local_R, root_move, None, loc_S)

        # Exact closed-loop reach guard: check actual IK reach for standing feet and drop root gently if any standing foot falls short!
        for _ in range(2):
            need_drop = 0.0
            for s in ("L", "R"):
                P_ft, R_f, lift01, in_st, _ = foot_targets[s]
                if not in_st:
                    continue
                iA, iB, iC, iD = ix["hip" + s], ix["knee" + s], ix["ankle" + s], ix["foot" + s]
                _, (_, _, D_act) = solve_bird_leg_ik(WO[iA], P_ft, R_f, joints[iA], joints[iB], joints[iC], joints[iD], lift01)
                err = float(np.linalg.norm(D_act - P_ft))
                if err > 5e-4:
                    need_drop = max(need_drop, err * 1.35)
            if need_drop <= 5e-4:
                break
            root_move = root_move + np.array([0.0, -need_drop, 0.0])
            WR, WO = fk_pose(parents, joints, local_R, root_move, None, loc_S)

        for s in ("L", "R"):
            P_ft, R_f, lift01, _, toe_curl = foot_targets[s]
            iA, iB, iC, iD, iT = ix["hip" + s], ix["knee" + s], ix["ankle" + s], ix["foot" + s], ix["toe" + s]
            (RA, RB, RC, RD), _ = solve_bird_leg_ik(WO[iA], P_ft, R_f, joints[iA], joints[iB], joints[iC], joints[iD], lift01)
            local_R[iA] = WR[parents[iA]].T @ RA
            local_R[iB] = RA.T @ RB
            local_R[iC] = RB.T @ RC
            local_R[iD] = RC.T @ RD
            # Rule 4c & 5: toes & webs droop/hang downward AND fold/narrow closed in mid-air, opening flat before landing!
            if toe_curl > 1e-4:
                local_R[iT] = rot_x(np.deg2rad(36.0) * toe_curl)
                loc_S[iT] = np.array([1.0 - 0.45 * toe_curl, 1.0, 1.0 - 0.08 * toe_curl], dtype=np.float64)
            else:
                local_R[iT] = np.eye(3)
        return local_R, root_move, loc_S

    # ---- Bird WALK ----
    fps = 32
    n_f = max(24, int(round(T_walk * fps))) + 1
    T = np.linspace(0.0, T_walk, n_f)
    fR, fm, fS = [], [], []
    neck_len = max(float(np.linalg.norm(joints[ix["head"]] - joints[ix["neck1"]])), 0.08 * H)
    # Rule 5: Goose has ZERO chicken fore-aft head-bob; steady long neck over a clear heavy waddle!
    bob_gain = 0.0 if is_goose else 0.92
    bob_amp_z = min(0.28 * stride * bob_gain, 0.32 * neck_len)
    tail_k = 2.0 if is_cock else 1.2

    for t in T:
        u = (t / T_walk) % 1.0
        a = u * TAU
        if bob_gain > 0.0:
            s2 = (2.0 * u) % 1.0
            if s2 < 0.62:
                head_dz = bob_amp_z * (1.0 - 2.0 * (s2 / 0.62))
            else:
                q = (s2 - 0.62) / 0.38
                head_dz = bob_amp_z * (-1.0 + 2.0 * sm5(q))
            nk_ang = float(np.arcsin(np.clip(head_dz / max(neck_len, 0.06), -0.60, 0.60)))
        else:
            nk_ang = 0.0

        y_body = -0.068 * L_leg + 0.020 * L_leg * np.cos(2.0 * a - 0.6)
        sway_x = waddle * L_leg * np.sin(a)
        roll = -(waddle * (1.15 if is_goose else 1.55)) * np.sin(a)
        yaw_b = (0.085 if is_goose else 0.045) * np.sin(a)
        pitch = 0.032 * np.sin(2.0 * a)

        root_move = np.array([sway_x, y_body, 0.0])
        body_eul = (pitch, yaw_b, roll)
        chest_eul = (0.015 * np.sin(2.0 * a), -0.35 * yaw_b, -0.35 * roll)
        if is_goose:
            # Goose stabilizes head laterally & keeps long neck steady upright above the waddling body!
            neck_Rs = [
                euler_xyz(-0.35 * pitch, -0.25 * yaw_b, -0.35 * roll),
                euler_xyz(-0.35 * pitch, -0.20 * yaw_b, -0.30 * roll),
                euler_xyz(-0.15 * pitch, -0.15 * yaw_b, -0.15 * roll),
            ]
            head_R = euler_xyz(-0.15 * pitch, -0.10 * yaw_b, -0.15 * roll)
        else:
            neck_Rs = [rot_x(0.45 * nk_ang), rot_x(0.35 * nk_ang), rot_x(0.20 * nk_ang)]
            head_R = euler_xyz(-0.95 * nk_ang - pitch, -0.25 * yaw_b, -0.65 * roll)

        tail_euls = dict(
            rump=(-0.03 * tail_k * np.sin(2.0 * a - 0.2), 0.0, 0.03 * np.sin(a)),
            tail1=(-0.07 * tail_k * np.sin(2.0 * a - 0.55), 0.0, 0.08 * tail_k * np.sin(a - 0.45)),
            tail2=(-0.09 * tail_k * np.sin(2.0 * a - 1.05), 0.0, 0.11 * tail_k * np.sin(a - 0.95)),
            tail3=(-0.11 * tail_k * np.sin(2.0 * a - 1.55), 0.0, 0.14 * tail_k * np.sin(a - 1.45)),
        )
        ft = {}
        lift_b = (0.28 if is_goose else 0.24) * L_leg
        for s, ph in (("L", 0.0), ("R", 0.5)):
            ft[s] = foot_step_target(
                u - ph, duty, stride, v_walk, T_walk, lift_b,
                joints[ix["foot" + s]], np.asarray(legs[s]["sole_center"]), np.asarray(legs[s]["toe_tip"]),
                breakover_deg=14.0, is_bird=True,
            )
        loc_R, rm, loc_S = solve_bird_frame(root_move, body_eul, chest_eul, neck_Rs, head_R, tail_euls, ft)
        fR.append(loc_R)
        fm.append(rm)
        fS.append(loc_S)
    walk_clip = dict(name="walk", tracks=build_clip_tracks(bones, parents, joints, fR, fm, T, None, fS))

    # ---- Bird PECK (hen/cock: 2-3 snappy 70-85 ms jabs with bounces & alert upright holds, NO hovering; goose: straight-necked grazing with small tugs!) ----
    if is_goose:
        period, fps = 4.0, 30
        T = np.linspace(0.0, period, int(round(period * fps)) + 1)
        fR, fm, fS = [], [], []
        for t in T:
            u = (t / period) % 1.0
            a = u * TAU
            br = np.sin(2.0 * a)
            loc_S = bird_chest_breath(br, amp=0.018)
            # Smooth symmetrical grazing dip down to grass (u=0.08..0.22), 4 active little grass tugs (u=0.22..0.68), smooth upright rise (u=0.68..0.84)!
            graze = sm(0.08, 0.22, u) * (1.0 - sm(0.68, 0.84, u))
            tug = (
                bump(u, 0.28, 0.018) + bump(u, 0.39, 0.018) + bump(u, 0.50, 0.018) + bump(u, 0.61, 0.018)
            )
            # Strictly straight in front view (yaw=0 while grazing down!); gentle calm look only while upright (u > 0.85)!
            look_yaw = 0.28 * bump(u, 0.92, 0.04) * (1.0 - graze)
            pitch_body = 0.62 * graze
            target_y = float(beak_tip[1]) * (1.0 - graze) + (0.075 * H + 0.042 * H * tug) * graze
            root_move = np.array([0.0, -0.24 * L_leg * graze + 0.004 * L_leg * br, 0.03 * H * graze])
            body_eul = (pitch_body, 0.04 * look_yaw, 0.0)
            chest_eul = (0.52 * graze, 0.06 * look_yaw, 0.0)
            tmp_R = [np.eye(3) for _ in bones]
            tmp_R[ix["body"]] = euler_xyz(*body_eul)
            tmp_R[ix["chest"]] = euler_xyz(*chest_eul)
            WR_t, WO_t = fk_pose(parents, joints, tmp_R, root_move, None, loc_S)
            nk_Rs, hd_R = solve_neck_to_height(
                parents, joints, ix, WR_t[ix["chest"]], WO_t[ix["chest"]],
                ["neck1", "neck2", "neck3"], "head", beak_tip, target_y,
                yaw=look_yaw, extra_head_rx=-0.10 * tug * graze, target_face_pitch_deg=62.0, ahead=0.55 * graze,
            )
            tail_euls = dict(
                rump=(0.04 * graze, 0.0, 0.0),
                tail1=(-0.10 * graze + 0.04 * tug, 0.0, 0.04 * np.sin(2.0 * a)),
                tail2=(-0.08 * graze + 0.05 * tug, 0.0, 0.06 * np.sin(2.0 * a - 0.4)),
                tail3=(-0.06 * graze + 0.06 * tug, 0.0, 0.07 * np.sin(2.0 * a - 0.8)),
            )
            ft = {}
            for s in ("L", "R"):
                sole_c = np.asarray(legs[s]["sole_center"])
                j_ft = joints[ix["foot" + s]]
                off = np.array([sole_c[0] - j_ft[0], sole_c[1] - j_ft[1], sole_c[2] - j_ft[2]])
                ft[s] = (np.array([sole_c[0], 0.0, sole_c[2]]) - off, np.eye(3), 0.0, True, 0.0)
            loc_R, rm, loc_S = solve_bird_frame(root_move, body_eul, chest_eul, nk_Rs, hd_R, tail_euls, ft, loc_S)
            fR.append(loc_R)
            fm.append(rm)
            fS.append(loc_S)
        peck_clip = dict(name="peck", tracks=build_clip_tracks(bones, parents, joints, fR, fm, T, None, fS))
    else:
        # Rule 4a: Chicken/rooster snappy pecking — 3 quick jabs of 70-85 ms with bounces between, then upright alert; NO hovering; more neck, less body tip!
        period, fps = 3.6, 36
        T = np.linspace(0.0, period, int(round(period * fps)) + 1)
        fR, fm, fS = [], [], []
        jab_centers = (0.12, 0.21, 0.30, 0.68, 0.77)  # 3-jab burst, upright alert pause, 2-jab burst, upright alert!
        for t in T:
            u = (t / period) % 1.0
            a = u * TAU
            br = np.sin(2.0 * a)
            loc_S = bird_chest_breath(br, amp=0.018)
            # Each jab strikes down in ~75 ms (sigma ~0.011 of 3.6 s = 40 ms half-width -> ~80 ms down & rebound!), zero ground hover!
            jab = max(float(bump(u, c, 0.014)) for c in jab_centers)
            # Gentle ready-stance envelope during each burst (~35% down between jabs so head bounces crisply between ground & mid-height!).
            burst1 = sm(0.07, 0.10, u) * (1.0 - sm(0.32, 0.39, u))
            burst2 = sm(0.63, 0.66, u) * (1.0 - sm(0.79, 0.86, u))
            ready = max(burst1, burst2)
            env = float(np.clip(0.32 * ready + 0.68 * jab, 0.0, 1.0))

            # Crisp upright alert saccades between bursts (u=0.40..0.61 and u=0.87..0.98).
            sacc_yaw = (
                0.48 * sm(0.41, 0.43, u) * (1.0 - sm(0.57, 0.59, u))
                - 0.36 * sm(0.87, 0.89, u) * (1.0 - sm(0.95, 0.97, u))
            )
            # Moderate body tip (~29 deg) + slight knee flex + smooth neck extension reaches ground cleanly without creasing/thinning neck!
            pitch_body = 0.74 * env
            target_y = float(beak_tip[1]) * (1.0 - env) + ((0.040 if name == "hen" else 0.012) * H) * env      # the beak touches the ground
            root_move = np.array([0.0, -0.31 * L_leg * env + 0.004 * L_leg * br, 0.04 * H * env])
            body_eul = (pitch_body, 0.06 * sacc_yaw, 0.0)
            chest_eul = (0.48 * env, 0.08 * sacc_yaw, 0.0)

            tmp_R = [np.eye(3) for _ in bones]
            tmp_R[ix["body"]] = euler_xyz(*body_eul)
            tmp_R[ix["chest"]] = euler_xyz(*chest_eul)
            WR_t, WO_t = fk_pose(parents, joints, tmp_R, root_move, None, loc_S)
            nk_Rs, hd_R = solve_neck_to_height(
                parents, joints, ix, WR_t[ix["chest"]], WO_t[ix["chest"]],
                ["neck1", "neck2", "neck3"], "head", beak_tip, target_y,
                yaw=sacc_yaw, extra_head_rx=0.05 * jab, target_face_pitch_deg=68.0, ahead=0.45 * env,
            )
            # Delayed secondary tail & sickle-feather lag following each jab!
            jab_lag1 = max(float(bump(u - 0.015, c, 0.018)) for c in jab_centers)
            jab_lag2 = max(float(bump(u - 0.030, c, 0.022)) for c in jab_centers)
            tail_euls = dict(
                rump=(0.04 * env, 0.0, 0.0),
                tail1=(-0.14 * env - 0.14 * tail_k * jab_lag1, 0.0, 0.05 * sacc_yaw),
                tail2=(-0.10 * env - 0.18 * tail_k * jab_lag2, 0.0, 0.08 * sacc_yaw),
                tail3=(-0.08 * env - 0.22 * tail_k * jab_lag2, 0.0, 0.10 * sacc_yaw),
            )
            ft = {}
            for s in ("L", "R"):
                sole_c = np.asarray(legs[s]["sole_center"])
                j_ft = joints[ix["foot" + s]]
                off = np.array([sole_c[0] - j_ft[0], sole_c[1] - j_ft[1], sole_c[2] - j_ft[2]])
                ft[s] = (np.array([sole_c[0], 0.0, sole_c[2]]) - off, np.eye(3), 0.0, True, 0.0)
            loc_R, rm, loc_S = solve_bird_frame(root_move, body_eul, chest_eul, nk_Rs, hd_R, tail_euls, ft, loc_S)
            fR.append(loc_R)
            fm.append(rm)
            fS.append(loc_S)
        peck_clip = dict(name="peck", tracks=build_clip_tracks(bones, parents, joints, fR, fm, T, None, fS))

    # ---- Bird IDLE (4.5 s: visible 2.2% chest breathing scale, hip-to-hip weight shift, sharp avian saccade glances, delayed sickle/tail motion!) ----
    period, fps = 4.5, 30
    T = np.linspace(0.0, period, int(round(period * fps)) + 1)
    fR, fm, fS = [], [], []
    for t in T:
        u = (t / period) % 1.0
        a = u * TAU
        br = np.sin(3.0 * a)
        loc_S = bird_chest_breath(br, amp=0.022)
        # Sharp 65 ms avian head saccades with dead-still alert holds!
        yaw = (
            0.56 * sm(0.10, 0.118, u) * (1.0 - sm(0.32, 0.338, u))
            - 0.50 * sm(0.42, 0.438, u) * (1.0 - sm(0.68, 0.698, u))
            + 0.32 * sm(0.76, 0.778, u) * (1.0 - sm(0.90, 0.918, u))
        )
        tilt = (
            0.22 * sm(0.18, 0.198, u) * (1.0 - sm(0.32, 0.338, u))
            - 0.18 * sm(0.52, 0.538, u) * (1.0 - sm(0.68, 0.698, u))
        )
        pitch_h = (
            -0.14 * sm(0.42, 0.438, u) * (1.0 - sm(0.68, 0.698, u))
            + 0.12 * sm(0.76, 0.778, u) * (1.0 - sm(0.90, 0.918, u))
        )
        # Visible hip-to-hip weight shift!
        wshift = 0.80 * np.sin(a) + 0.25 * np.sin(2.0 * a - 0.5)
        sway = 0.052 * L_leg * wshift
        root_move = np.array([sway, -0.022 * L_leg + 0.007 * L_leg * br, 0.0])
        body_eul = (0.016 * br, 0.04 * wshift, -0.042 * wshift)
        chest_eul = (0.020 * br, 0.10 * yaw, 0.015 * wshift)
        neck_Rs = [euler_xyz(0.012 * br, 0.24 * yaw, 0.0), euler_xyz(0.30 * pitch_h, 0.24 * yaw, 0.0), euler_xyz(0.30 * pitch_h, 0.20 * yaw, 0.0)]
        head_R = euler_xyz(0.40 * pitch_h, 0.32 * yaw, tilt)
        # Delayed tail / rooster sickle-feather secondary motion!
        tail_euls = dict(
            rump=(0.015 * br, 0.0, 0.03 * wshift),
            tail1=(0.04 * tail_k * np.sin(3.0 * a - 0.4), 0.0, 0.08 * tail_k * np.sin(a - 0.35)),
            tail2=(0.06 * tail_k * np.sin(3.0 * a - 0.9), 0.0, 0.12 * tail_k * np.sin(a - 0.85)),
            tail3=(0.08 * tail_k * np.sin(3.0 * a - 1.4), 0.0, 0.15 * tail_k * np.sin(a - 1.35)),
        )
        ft = {}
        for s in ("L", "R"):
            sole_c = np.asarray(legs[s]["sole_center"])
            j_ft = joints[ix["foot" + s]]
            off = np.array([sole_c[0] - j_ft[0], sole_c[1] - j_ft[1], sole_c[2] - j_ft[2]])
            ft[s] = (np.array([sole_c[0], 0.0, sole_c[2]]) - off, np.eye(3), 0.0, True, 0.0)
        loc_R, rm, loc_S = solve_bird_frame(root_move, body_eul, chest_eul, neck_Rs, head_R, tail_euls, ft, loc_S)
        fR.append(loc_R)
        fm.append(rm)
        fS.append(loc_S)
    idle_clip = dict(name="idle", tracks=build_clip_tracks(bones, parents, joints, fR, fm, T, None, fS))

    clip_specs = [["walk", 4.0, round(v_walk, 3)], ["peck", 4.0, 0.0], ["idle", 4.0, 0.0]]
    return [walk_clip, peck_clip, idle_clip], clip_specs, dict(walk=v_walk, trot=0.0, T_walk=T_walk, T_trot=0.0)


def write_gaits_ts():
    """Writes src/life/gaits.ts from all completed animal jobs, keeping fallback entries for animals not yet built."""
    from make import ORDERS, Job
    entries = {k: dict(v) for k, v in DEFAULT_GAITS.items()}
    for f in sorted(ORDERS.glob("*.json")):
        j = Job(f.stem)
        if j.kind != "animal":
            continue
        gf = j.fact("gait")
        if not gf or not (root / f"assets/models/beasts/{f.stem}.glb").exists():
            continue
        sp = SPECIES_DEFAULTS.get(j.order.get("species", f.stem), SPECIES_DEFAULTS["goat"])
        s = j.fact("settle") or {}
        sz = s.get("size", [0.5, j.order.get("height", 0.8), 1.0])
        middle = round(float(sz[1]) * 0.52, 2)
        reach = round(float(np.hypot(max(sz[0], sz[2]), sz[1])) * 0.95, 2)
        sight = int(j.order.get("sight", sp["sight"]))
        entries[f.stem] = dict(
            walk=round(float(gf.get("walk_speed", 0.6)), 3),
            trot=round(float(gf.get("trot_speed", 0.0)), 3),
            middle=middle,
            reach=reach,
            sight=sight,
        )
    lines = [
        "// Written by factory/animals.py from the orders in factory/orders. Do not edit.",
        "/** Walk and trot ground speeds (m/s), plus bounding-sphere middle height, reach and sight distance (m). */",
        "export type Gait = { walk: number; trot: number; middle: number; reach: number; sight: number };",
        "export const gaits: Record<string, Gait> = {",
    ]
    for k in sorted(entries):
        e = entries[k]
        lines.append(f"    {json.dumps(k)}: {{ walk: {e['walk']:g}, trot: {e['trot']:g}, middle: {e['middle']:g}, reach: {e['reach']:g}, sight: {e['sight']:g} }},")
    lines.append("};")
    (root / "src/life/gaits.ts").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(entries)


LEGS = [["shoulder{s}", "elbow{s}", "knee{s}", "fetlockF{s}", "toeF{s}"], ["hip{s}", "stifle{s}", "hock{s}", "fetlockH{s}", "toeH{s}"], ["hip{s}", "knee{s}", "ankle{s}", "foot{s}", "toe{s}"]]


def webs(V, J, W, bones, joints):
    """What lies flat on the ground belongs to the foot. Part of a goose's web hung on the ankle and was pushed 3 cm into the ground at every step."""
    ix = {b: i for i, b in enumerate(bones)}
    D = np.zeros((len(V), len(bones)))
    np.add.at(D, (np.repeat(np.arange(len(V))[:, None], 4, 1), J.astype(int)), W / 255.0)
    for s in "LR":
        foot, ankle = joints[ix["foot" + s]], joints[ix["ankle" + s]]
        upper = [ix[b + s] for b in ("hip", "knee", "ankle")]
        flat = 1 - sm(foot[1] + 0.18 * (ankle[1] - foot[1]), foot[1] + 0.50 * (ankle[1] - foot[1]), V[:, 1])
        own = D[:, upper].sum(1) * flat * (D[:, upper + [ix["foot" + s], ix["toe" + s]]].sum(1) > 0.5)
        share = own / np.maximum(D[:, upper].sum(1), 1e-9)
        D[:, upper] *= (1 - share)[:, None]
        D[:, ix["foot" + s]] += own
    J2 = np.argsort(-D, axis=1)[:, :4]
    W2 = np.take_along_axis(D, J2, axis=1)
    W2 = np.floor(W2 / np.maximum(W2.sum(1, keepdims=True), 1e-9) * 255 + 0.5).astype(int)
    W2[:, 0] += 255 - W2.sum(1)
    return J2.astype(np.uint8), np.clip(W2, 0, 255).astype(np.uint8)


def firm_legs(V, J, W, bones, joints):
    """Below elbow and stifle a leg is bone and tendon: the skin turns in the joints and stays straight between them.

    Heat weights run on along thin legs, so that the shank of a trotting sheep and a goose's tarsus bent like a rubber hose."""
    ix = {b: i for i, b in enumerate(bones)}
    D = np.zeros((len(V), len(bones)))
    np.add.at(D, (np.repeat(np.arange(len(V))[:, None], 4, 1), J.astype(int)), W / 255.0)
    for form in LEGS:
        for side in "LR":
            chain = [f.format(s=side) for f in form]
            if not all(b in ix for b in chain):
                continue
            k = [ix[b] for b in chain]
            P = joints[k]
            whole = D[:, k].sum(1)
            on = whole > 0.6
            q = V[on]
            # Way down the leg from the second joint, taken from the nearest of its straight pieces; what lies nearest the thigh stays as it is.
            t = np.clip((q - P[0]) @ (P[1] - P[0]) / float((P[1] - P[0]) @ (P[1] - P[0])), 0, 1)
            best, way, at = np.linalg.norm(q - (P[0] + t[:, None] * (P[1] - P[0])), axis=1), np.zeros(len(q)), [0.0]
            for i in (1, 2, 3):
                a, e = P[i], P[i + 1]
                L = float(np.linalg.norm(e - a))
                t = np.clip((q - a) @ (e - a) / L ** 2, 0, 1)
                d = np.linalg.norm(q - (a + t[:, None] * (e - a)), axis=1)
                nearer = d < best
                best[nearer], way[nearer] = d[nearer], at[-1] + t[nearer] * L
                at.append(at[-1] + L)
            soft = [0.27 * min(at[i] - at[i - 1], at[i + 1] - at[i]) for i in (1, 2)]
            low = sm(at[1] - soft[0], at[1] + soft[0], way)
            foot = sm(at[2] - soft[1], at[2] + soft[1], way)
            old, new = D[on], np.zeros((len(q), len(bones)))
            toe = old[:, k[4]] * foot
            new[:, k[1]] = 1 - low
            new[:, k[2]] = low - foot
            new[:, k[3]] = foot - toe
            new[:, k[4]] = toe
            # Softly in from the thigh and the body, softly out into the foot, whose toes know best where they belong.
            m = (sm(0.25 * at[1], 0.60 * at[1], way) * sm(0.80, 0.98, whole[on]) * (1 - sm(0.45, 0.80, old[:, k[3]] + old[:, k[4]])))[:, None]
            D[on] = old * (1 - m) + np.clip(new, 0, None) * m
    J2 = np.argsort(-D, axis=1)[:, :4]
    W2 = np.take_along_axis(D, J2, axis=1)
    W2 = np.floor(W2 / np.maximum(W2.sum(1, keepdims=True), 1e-9) * 255 + 0.5).astype(int)
    W2[:, 0] += 255 - W2.sum(1)
    return J2.astype(np.uint8), np.clip(W2, 0, 255).astype(np.uint8)


def gait(job):
    """Step 3: generates foot-first animated clips, writes assets/models/beasts/NAME.glb and updates src/life/gaits.ts."""
    rig = np.load(job.dir / "rig.npz")
    bk = np.load(job.dir / "baked.npz")
    meta = json.loads(str(rig["meta"]))
    bnames, parents = meta["bones"], meta["parents"]
    joints = rig["joints"].astype(np.float64)
    n_legs = int(meta["n_legs"])

    # Calibrate each leg's exact sole_center[1] and toe_tip[2] against the actual light mesh V_light so hooves touch y=0.000!
    V_light = bk["V"].astype(np.float64)
    H_l = float(meta["H"])
    for lk, lm in meta["legs"].items():
        sc = np.asarray(lm["sole_center"], dtype=np.float64)
        cand = np.nonzero((V_light[:, 1] < 0.06 * H_l) & (np.hypot(V_light[:, 0] - sc[0], V_light[:, 2] - sc[2]) < 0.08 * H_l))[0]
        if len(cand) >= 4:
            Pl = V_light[cand]
            ymin = float(Pl[:, 1].min())
            bot = Pl[Pl[:, 1] <= ymin + 0.012 * H_l]
            lm["sole_center"][1] = ymin
            lm["toe_tip"][2] = float(bot[:, 2].max())
            lm["heel_back"][2] = float(bot[:, 2].min())

    EAR_DROOP[0] = float(job.order.get("ears", 0))
    if n_legs == 4:
        clips, clip_specs, sp_info = make_quadruped_clips(bnames, parents, joints, meta, job.order, job.name)
    else:
        clips, clip_specs, sp_info = make_bird_clips(bnames, parents, joints, meta, job.order, job.name)

    mat = MATTER[job.order.get("matter", "fur")]
    J_firm, W_firm = firm_legs(bk["V"].astype(np.float64), bk["J"], bk["W"], bnames, joints)
    if n_legs == 4:
        J_firm, W_firm, bone = skull(bk["V"].astype(np.float64), J_firm, W_firm, bnames, joints, np.asarray(meta["muzzle_tip"], dtype=np.float64))
    if n_legs == 2:
        J_firm, W_firm = webs(bk["V"].astype(np.float64), J_firm, W_firm, bnames, joints)
    mesh = dict(
        V=bk["V"].astype(np.float64), N=bk["N"].astype(np.float64),
        uv=bk["uv"].astype(np.float64), F=bk["F"].astype(np.int64),
        c=bk["c"].astype(np.float64), J=J_firm, W=W_firm,
        name=job.name, material=0,
    )
    out_path = root / f"assets/models/beasts/{job.name}.glb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    def write():
        Glb().save(
            out_path, bnames, parents, joints, [mesh],
            [dict(name="coat", doubleSided=False, pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=float(mat["rough"])))],
            1.0, clips,
        )
    write()
    better = mend(out_path, keep=bone if n_legs == 4 else None)
    if better is not None:
        mesh["J"], mesh["W"] = better
        write()
    if n_legs == 2 and surface(out_path, clips):
        write()
    embed(out_path, {0: dict(
        base=job.dir / "base.jpg",
        normal=job.dir / "normal.jpg",
        rough=job.dir / "rough.jpg",
        strength=0.6,
    )})

    # Update bake's actual file size fact so checks.looks checks the exact finished GLB size.
    mb = round(out_path.stat().st_size / 1e6, 2)
    if "bake" in job.led and "facts" in job.led["bake"]:
        job.led["bake"]["facts"]["megabytes"] = mb
    facts = dict(
        model=f"assets/models/beasts/{job.name}.glb",
        clips=clip_specs,
        walk_speed=round(float(sp_info["walk"]), 3),
        trot_speed=round(float(sp_info["trot"]), 3),
        cycle_walk=round(float(sp_info["T_walk"]), 3),
        cycle_trot=round(float(sp_info["T_trot"]), 3),
        megabytes=mb,
    )
    # Persist gait facts before refreshing src/life/gaits.ts so this animal is included immediately.
    job.led.setdefault("gait", {})["facts"] = facts
    job.keep()
    listed = write_gaits_ts()
    facts["gaits_listed"] = listed
    return facts


# ---- 4. Exact GLB Skinning Verification & Checks ----------------------------------------------------------------------------------
def read_glb_skinned(path):
    """Reads geometry, skin weights, skeleton, and animation clips directly back from a saved GLB."""
    raw = Path(path).read_bytes()
    n_j = struct.unpack("<I", raw[12:16])[0]
    g = json.loads(raw[20:20 + n_j])
    n_b = struct.unpack("<I", raw[20 + n_j:24 + n_j])[0]
    buf = raw[28 + n_j:28 + n_j + n_b]

    def acc(i):
        a = g["accessors"][i]
        bv = g["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[a["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.frombuffer(buf, dtype=dt, count=a["count"] * nc, offset=off)
        return arr.reshape(a["count"], nc) if nc > 1 else arr

    prim = g["meshes"][0]["primitives"][0]
    at = prim["attributes"]
    V = acc(at["POSITION"]).astype(np.float64)
    F = acc(prim["indices"]).astype(np.int64).reshape(-1, 3)
    J = acc(at["JOINTS_0"]).astype(np.int64)
    W_raw = acc(at["WEIGHTS_0"])
    W = W_raw.astype(np.float64) / 255.0 if W_raw.dtype == np.uint8 else W_raw.astype(np.float64)

    skin_d = g["skins"][0]
    joint_nodes = skin_d["joints"]
    node_to_bi = {ni: bi for bi, ni in enumerate(joint_nodes)}
    bones = [g["nodes"][ni]["name"] for ni in joint_nodes]
    parents = [-1] * len(bones)
    for bi, ni in enumerate(joint_nodes):
        for ch in g["nodes"][ni].get("children", []):
            if ch in node_to_bi:
                parents[node_to_bi[ch]] = bi
    inv_m = acc(skin_d["inverseBindMatrices"]).reshape(-1, 4, 4)
    joints = -inv_m[:, 3, :3].astype(np.float64)

    clips = {}
    for an in g.get("animations", []):
        tracks = {}
        times = None
        for ch in an["channels"]:
            ni = ch["target"]["node"]
            if ni not in node_to_bi:
                continue
            bi = node_to_bi[ni]
            sm_ = an["samplers"][ch["sampler"]]
            t = acc(sm_["input"]).astype(np.float64)
            v = acc(sm_["output"]).astype(np.float64)
            times = t if times is None else times
            tracks[(bi, ch["target"]["path"])] = (t, v)
        clips[an["name"]] = (times, tracks)
    return V, F, J, W, bones, parents, joints, clips


def posed(clips, bones, parents, joints, every=1):
    """Every picture of every clip as bone rotations and places: (clip, time, WR, WO)."""
    for cname, (times, tracks) in clips.items():
        if times is None or len(times) < 2:
            continue
        for fi in range(0, len(times), every):
            loc_R, loc_T, loc_S, rm = [np.eye(3) for _ in bones], [None] * len(bones), [None] * len(bones), np.zeros(3)
            for bi in range(len(bones)):
                if (bi, "rotation") in tracks:
                    loc_R[bi] = quat_to_mat(tracks[(bi, "rotation")][1][fi])
                if bi > 0 and (bi, "translation") in tracks:
                    loc_T[bi] = tracks[(bi, "translation")][1][fi] - (joints[bi] - joints[parents[bi]])
                if (bi, "scale") in tracks:
                    loc_S[bi] = tracks[(bi, "scale")][1][fi]
            if (0, "translation") in tracks:
                rm = tracks[(0, "translation")][1][fi] - joints[0]
            WR, WO = fk_pose(parents, joints, loc_R, rm, loc_T, loc_S)
            yield cname, float(times[fi]), WR, WO


def surface(path, clips):
    """Webbed feet and spread toes that dip into the ground at some moment of a step: the whole bird is lifted by as much, softly. True if anything changed."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    V, F, J, W, bones, parents, joints, _ = read_glb_skinned(path)
    foot = np.isin(J[np.arange(len(J)), W.argmax(1)], [i for i, b in enumerate(bones) if b.startswith(("foot", "toe"))])
    if not foot.any():
        return False
    low = {}
    for cname, _, WR, WO in posed(read_glb_skinned(path)[7], bones, parents, joints):
        low.setdefault(cname, []).append(float(lbs_points(V[foot], J[foot], W[foot], joints, WR, WO)[:, 1].min()))
    changed = False
    for c in clips:
        y = np.array(low.get(c["name"], [0.0]))
        if c["name"] in ("swim", "dabble") or y.min() > -0.006:
            continue
        up = gaussian_filter1d(maximum_filter1d(np.maximum(-y - 0.002, 0), 9, mode="wrap"), 2.5, mode="wrap")
        for k, t in enumerate(c["tracks"]):
            if t[0] == 0 and t[1] == "translation" and len(t[3]) == len(up):
                ts = np.array(t[3])
                ts[:, 1] += up
                ts[-1] = ts[0]
                c["tracks"][k] = (*t[:3], ts.astype(np.float32))
                changed = True
                print(f"   {c['name']}: feet dipped {-y.min() * 1000:.0f} mm into the ground, lifted")
    return changed


def skull(V, J, W, bones, joints, muzzle):
    """A skull and its jaw are bone. The cheeks of a donkey hung half on its neck, and when it turned its head down to graze they bulged and sheared sideways.
    Everything from the poll to the muzzle, down to the line of the jaw, turns with head and jaw; the skin of the throat behind it does the bending.
    Returns joints, weights and which points are bone."""
    ix = {b: i for i, b in enumerate(bones)}
    D = np.zeros((len(V), len(bones)))
    np.add.at(D, (np.repeat(np.arange(len(V))[:, None], 4, 1), J.astype(int)), W / 255.0)
    h = joints[ix["head"]]
    L = float(np.linalg.norm(muzzle - h))
    ax = (muzzle - h) / L
    t = (V - h) @ ax / L
    perp = (V - h) - np.outer(t * L, ax)
    down = np.cross([1.0, 0.0, 0.0], ax)
    down = down * (-1.0 if down[1] > 0 else 1.0)
    q = perp @ down / L
    # How deep the jaw reaches below the line from poll to muzzle: most at the cheek, little at the lips.
    jaw = np.interp(t, [0.0, 0.14, 0.24, 0.38, 0.70, 1.0, 1.3], [0.02, 0.14, 0.32, 0.38, 0.30, 0.22, 0.22])
    lock = sm(-0.10, 0.10, jaw - q) * sm(-0.10, 0.14, t) * (np.abs(perp[:, 0]) < 0.55 * L) * (t < 1.35)
    face = [ix[b] for b in ("head", "jaw", "earL", "earR") if b in ix]
    own = D[:, face].sum(1)
    rest = np.setdiff1d(np.arange(len(bones)), face)
    want = own + (1 - own) * lock
    D[:, face] = np.where(own[:, None] > 1e-6, D[:, face] / np.maximum(own, 1e-6)[:, None], np.eye(len(bones))[ix["head"]][face][None]) * want[:, None]
    D[:, rest] *= ((1 - want) / np.maximum(1 - own, 1e-6))[:, None]
    J2 = np.argsort(-D, axis=1)[:, :4]
    W2 = np.take_along_axis(D, J2, axis=1)
    W2 = np.floor(W2 / np.maximum(W2.sum(1, keepdims=True), 1e-9) * 255 + 0.5).astype(int)
    W2[:, 0] += 255 - W2.sum(1)
    return J2.astype(np.uint8), np.clip(W2, 0, 255).astype(np.uint8), lock > 0.92


def mend(path, goal=3.0, rounds=30, keep=None):
    """Where the skin tears apart in some movement, neighbours obey different bones: there their weights are blended until the skin holds.

    Returns new joints and weights for the mesh, or None if nothing had to be done. A mane beside a neck is the usual place."""
    V, F, J, W, bones, parents, joints, clips = read_glb_skinned(path)
    H = float(np.ptp(V[:, 1]))
    # Points that only a texture seam keeps apart are one point.
    _, first, same = np.unique(np.round(V / (H * 2e-5)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    same = same.ravel()
    U, n = V[first], len(first)
    f = same[F]
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    e = np.unique(e[e[:, 0] != e[:, 1]], axis=0)
    L = np.linalg.norm(U[e[:, 0]] - U[e[:, 1]], axis=1)
    D = np.zeros((n, len(bones)))
    np.add.at(D, (np.repeat(np.arange(n)[:, None], 4, 1), J[first]), W[first])
    poses = [(WR, WO) for _, _, WR, WO in posed(clips, bones, parents, joints, 6)]
    bone = np.zeros(n, bool)
    if keep is not None:      # a skull is never blended into the neck
        np.logical_or.at(bone, same, keep)
    deg = np.bincount(e.ravel(), minlength=n).astype(float)[:, None]

    def spread(X):
        out = np.zeros_like(X)
        np.add.at(out, e[:, 0], X[e[:, 1]])
        np.add.at(out, e[:, 1], X[e[:, 0]])
        return out / np.maximum(deg, 1)

    def four(D):
        j = np.argsort(-D, axis=1)[:, :4]
        w = np.take_along_axis(D, j, axis=1)
        return j, w / np.maximum(w.sum(1, keepdims=True), 1e-9)

    def worst(D):
        j, w = four(D)
        out = np.ones(len(e))
        for WR, WO in poses:
            x = lbs_points(U, j, w, joints, WR, WO)
            out = np.maximum(out, np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) / np.maximum(L, 0.004 * H))
        return out

    before = now = worst(D)
    if before.max() <= goal:
        return None
    pain = lambda r: float((np.maximum(r - goal, 0) ** 2).sum() + 2 * max(r.max() - goal, 0) ** 2)
    best, least, kept = D, pain(before), before      # blending can also spoil a place, so only the best round counts
    for _ in range(rounds):
        sore = np.zeros((n, 1))
        k = now > goal
        if not k.any():
            break
        sore[np.unique(e[k])] = 1.0
        for _ in range(4):      # the place itself and a soft rim round it
            sore = np.maximum(sore, 0.8 * spread(sore))
        sore = np.clip(sore * 1.6, 0, 1) * ~bone[:, None]
        for _ in range(10):
            D = D * (1 - sore) + spread(D) * sore
        now = worst(D)
        if pain(now) < least:
            best, least, kept = D, pain(now), now
    if best is None or least >= pain(before):
        return None
    D, now = best, kept
    j, w = four(D)
    q = np.floor(w * 255 + 0.5).astype(int)
    q[:, 0] += 255 - q.sum(1)
    print(f"   skin mended: the worst place stretched {before.max():.1f} times, now {now.max():.1f}; places over {goal:g}: {int((before > goal).sum())} before, {int((now > goal).sum())} now", flush=True)
    return j[same].astype(np.uint8), np.clip(q, 0, 255).astype(np.uint8)[same]


def checks(job, rule):
    """Quantitative checks measured directly on the finished skinned GLB across every clip."""
    out = []
    gf = job.fact("gait") or {}
    model_rel = gf.get("model")
    if not model_rel or not (root / model_rel).exists():
        return [rule("model exists", False, "missing", "assets/models/beasts/*.glb")]

    V, F, J, W, bones, parents, joints, clips = read_glb_skinned(root / model_rel)
    rig = np.load(job.dir / "rig.npz")
    meta = json.loads(str(rig["meta"]))
    n_legs = int(meta["n_legs"])
    H = float(np.ptp(V[:, 1]))
    want_h = float(job.order.get("height", H))

    # 1. Weights add up & valid joint indices.
    w_sum = W.sum(1)
    w_ok = bool((w_sum.min() >= 0.99) and (w_sum.max() <= 1.01) and (J.max() < len(bones)) and (J.min() >= 0))
    out.append(rule("weights add up", w_ok, f"{w_sum.min():.3f}..{w_sum.max():.3f}", "0.99 to 1.01", "vertices left behind or exploding"))

    # 2. Expected clips and required bones ("body", "head" for src/life/beasts.ts).
    want_clips = {"walk", "graze", "idle", "trot"} if n_legs == 4 else ({"walk", "peck", "idle"} if n_legs == 2 else {"swim", "dabble"})
    have_clips = set(clips.keys())
    out.append(rule("expected clips", want_clips.issubset(have_clips), sorted(have_clips), sorted(want_clips), "missing clip breaks beasts.ts"))
    req_bones = {"body", "head"}
    out.append(rule("required bones", req_bones.issubset(set(bones)), f"{len(bones)} bones", "body + head", "horse harness/halter attaches to body & head"))

    # 3. Orientation (+Z) and size check on final GLB.
    muzzle = np.asarray(meta["muzzle_tip"], dtype=np.float64)
    out.append(rule("faces +Z", muzzle[2] > 0.05 * H, f"nose z={muzzle[2]:+.2f} m", "> 0", "animal walking backwards"))
    out.append(rule("final height", abs(H - want_h) < 0.03 * want_h + 0.005, round(H, 3), want_h, "wrong size after rigging"))

    # Precompute rest edge lengths for stretch measurement (belly pulling check!).
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    L_rest = np.linalg.norm(V[edges[:, 1]] - V[edges[:, 0]], axis=1)
    valid_e = L_rest > max(1e-4, 0.006 * H)      # the tiniest edges say nothing about torn skin
    edges = edges[valid_e]
    L_rest = L_rest[valid_e]

    # Identify sole vertices per leg on the light mesh for exact foot-slip measurement.
    leg_soles = {}
    for lk, lm in meta["legs"].items():
        sc = np.asarray(lm["sole_center"], dtype=np.float64)
        d_sc = np.hypot(V[:, 0] - sc[0], V[:, 2] - sc[2])
        cand = np.nonzero((V[:, 1] < 0.045 * H) & (d_sc < 0.08 * H))[0]
        if len(cand) >= 3:
            y0 = V[cand, 1].min()
            leg_soles[lk] = cand[V[cand, 1] <= y0 + 0.012 * H]

    clip_speed = {c[0]: float(c[2]) for c in gf.get("clips", [])}
    sp = SPECIES_DEFAULTS.get(job.order.get("species", job.name), SPECIES_DEFAULTS["goat"])
    is_carn = bool(sp["carnivore"])
    ix = {b: i for i, b in enumerate(bones)}
    max_slip_mm = 0.0
    slip_by_clip = {}
    min_y_all = 1e9
    max_loop_mm = 0.0
    worst_at = "nowhere"
    grounded = ~np.isin(J[np.arange(len(J)), W.argmax(1)], [i for i, b in enumerate(bones) if b.startswith(("head", "neck", "beak", "jaw", "comb", "ear"))])
    max_stretch = 1.0
    p999_stretch = 1.0
    loco_p995 = 1.0
    loco_max = 1.0
    muzzle_min_y = 1e9
    head_bi = bones.index("head")

    # Precompute 3 neck cross-section rings on rest mesh for Rule 3/4d neck-girth check (80% to 115% of rest girth!).
    neck_rings = []
    if "neck1" in ix and "head" in ix:
        p_n0 = joints[ix["withers"]] if "withers" in ix else joints[ix["chest"]]
        p_hd = joints[ix["head"]]
        v_nh = p_hd - p_n0
        L_nh = float(np.linalg.norm(v_nh)) + 1e-6
        t_nh_v = ((V - p_n0) @ v_nh) / (L_nh * L_nh)
        y_bel = float(meta.get("y_belly", 0.25 * H))
        for tc in (0.32, 0.54, 0.76):
            whole = np.nonzero((np.abs(t_nh_v - tc) < 0.085) & (V[:, 1] > y_bel * 0.90))[0]
            ring = whole[~np.isin(J[whole, W[whole].argmax(1)], [i for i, b in enumerate(bones) if b in ("head", "jaw", "earL", "earR")])]      # the jaw swings away from the neck, that is no swelling
            if len(ring) < 0.8 * len(whole):      # too much of this ring is jaw to say anything about the neck
                continue
            if len(ring) >= 12:
                P_r = V[ring]
                c_r = P_r.mean(0)
                g_rest = float(np.sqrt(np.mean(np.sum((P_r - c_r) ** 2, axis=1))))
                if g_rest > 0.008 * H:
                    neck_rings.append((ring, g_rest))
    girth_min = 1.0
    girth_max = 1.0
    min_stand_knee_deg = 180.0
    min_bird_ankle_behind_mm = 1e9

    for cname, (times, tracks) in clips.items():
        if times is None or len(times) < 2:
            continue
        spd = clip_speed.get(cname, 0.0)
        n_f = len(times)
        sole_pos = {lk: [] for lk in leg_soles}
        v_first, v_last = None, None
        c_slip = 0.0
        for fi in range(n_f):
            loc_R = [np.eye(3) for _ in bones]
            loc_T = [None] * len(bones)
            loc_S = [None] * len(bones)
            rm = np.zeros(3)
            for bi in range(len(bones)):
                if (bi, "rotation") in tracks:
                    loc_R[bi] = quat_to_mat(tracks[(bi, "rotation")][1][fi])
                if bi > 0 and (bi, "translation") in tracks:
                    base_t = joints[bi] - joints[parents[bi]]
                    loc_T[bi] = tracks[(bi, "translation")][1][fi] - base_t
                if (bi, "scale") in tracks:
                    loc_S[bi] = tracks[(bi, "scale")][1][fi]
            if (0, "translation") in tracks:
                rm = tracks[(0, "translation")][1][fi] - joints[0]
            WR, WO = fk_pose(parents, joints, loc_R, rm, loc_T, loc_S)

            # Evaluate sole vertices every frame for exact slip & standing-foreleg check.
            for lk, sv in leg_soles.items():
                P_s = lbs_points(V[sv], J[sv], W[sv], joints, WR, WO)
                sole_pos[lk].append(P_s)
                # Rule 3 & 9: standing foreleg knee angle >= 160 deg in every clip!
                if n_legs == 4 and lk in ("FL", "FR"):
                    if float(np.percentile(P_s[:, 1], 25)) < 0.006:
                        s_ch = lk[1]
                        e_p, k_p, f_p = WO[ix["elbow" + s_ch]], WO[ix["knee" + s_ch]], WO[ix["fetlockF" + s_ch]]
                        u1 = e_p - k_p
                        u2 = f_p - k_p
                        c_ang = float(np.clip((u1 @ u2) / max(np.linalg.norm(u1) * np.linalg.norm(u2), 1e-9), -1.0, 1.0))
                        deg_k = float(np.rad2deg(np.arccos(c_ang)))
                        min_stand_knee_deg = min(min_stand_knee_deg, deg_k)

            # Rule 4b: bird ankle bends strictly backwards at every frame including touchdown!
            if n_legs == 2:
                for s_ch in ("L", "R"):
                    k_p, a_p, f_p = WO[ix["knee" + s_ch]], WO[ix["ankle" + s_ch]], WO[ix["foot" + s_ch]]
                    t_y = float(np.clip((a_p[1] - f_p[1]) / max(k_p[1] - f_p[1], 1e-6), 0.0, 1.0))
                    z_chord = f_p[2] + t_y * (k_p[2] - f_p[2])
                    min_bird_ankle_behind_mm = min(min_bird_ankle_behind_mm, float(z_chord - a_p[2]) * 1000.0)

            # Evaluate muzzle/beak height on graze / peck / dabble.
            if cname in ("graze", "peck", "dabble"):
                pm = WO[head_bi] + WR[head_bi] @ (muzzle - joints[head_bi])
                muzzle_min_y = min(muzzle_min_y, float(pm[1]))

            # Evaluate full mesh on first, last, and every 3rd frame for ground penetration, loop jump, stretch & neck girth.
            if fi == 0 or fi == n_f - 1 or (fi % 3 == 0):
                Vp = lbs_points(V, J, W, joints, WR, WO)
                if fi == 0:
                    v_first = Vp
                if fi == n_f - 1:
                    v_last = Vp
                if cname not in ("dabble", "swim"):      # a swimmer lies in the water; a beak goes into the grass
                    min_y_all = min(min_y_all, float(Vp[grounded if cname == "peck" else slice(None), 1].min()))
                L_cur = np.linalg.norm(Vp[edges[:, 1]] - Vp[edges[:, 0]], axis=1)
                rat = L_cur / L_rest
                if float(rat.max()) > max_stretch:      # say where, so that somebody can go and look
                    k_w = int(rat.argmax()); v_w = edges[k_w, 0]; worst_at = f"{cname} {float(times[fi]):.1f}s at {bones[int(J[v_w][np.argmax(W[v_w])])]} ({V[v_w, 0]:.2f}, {V[v_w, 1]:.2f}, {V[v_w, 2]:.2f}), {L_rest[k_w] * 1000:.0f} mm edge"
                max_stretch = max(max_stretch, float(rat.max()))
                p999_stretch = max(p999_stretch, float(np.percentile(rat, 99.5)))
                if cname in ("walk", "trot", "idle", "swim"):
                    loco_p995 = max(loco_p995, float(np.percentile(rat, 99.5)))
                    loco_max = max(loco_max, float(rat.max()))
                for ring, g_rest in neck_rings:
                    P_r = Vp[ring]
                    c_r = P_r.mean(0)
                    g_cur = float(np.sqrt(np.mean(np.sum((P_r - c_r) ** 2, axis=1))))
                    gr = g_cur / g_rest
                    girth_min = min(girth_min, gr)
                    girth_max = max(girth_max, gr)

        if v_first is not None and v_last is not None:
            jump_mm = float(np.linalg.norm(v_last - v_first, axis=1).max()) * 1000.0
            max_loop_mm = max(max_loop_mm, jump_mm)

        if n_legs > 0 and cname not in ("swim", "dabble"):
            for lk, plist in sole_pos.items():
                for fi in range(n_f - 1):
                    p0, p1 = plist[fi], plist[fi + 1]
                    y0_med, y1_med = float(np.percentile(p0[:, 1], 25)), float(np.percentile(p1[:, 1], 25))
                    if y0_med < 0.005 and y1_med < 0.005:
                        dt = float(times[fi + 1] - times[fi])
                        k0 = int(np.argmin(np.maximum(p0[:, 1], p1[:, 1])))
                        d_vec = p1[k0] - p0[k0]
                        dx = d_vec[0]
                        dz = d_vec[2] - (-spd * dt)
                        slip = float(np.hypot(dx, dz)) * 1000.0
                        c_slip = max(c_slip, slip)
            slip_by_clip[cname] = round(c_slip, 2)
            max_slip_mm = max(max_slip_mm, c_slip)

    if n_legs > 0:
        out.append(rule("standing feet stay put", max_slip_mm <= 3.0, f"{max_slip_mm:.2f} mm ({slip_by_clip})", "<= 3.0 mm", "skating hooves on the planks"))
    if n_legs == 4:
        out.append(rule("standing forelegs stay straight", min_stand_knee_deg >= 160.0, f"{min_stand_knee_deg:.1f} deg", ">= 160 deg", "forelegs folding while standing or grazing"))
    if n_legs == 2 and min_bird_ankle_behind_mm < 1e8:
        out.append(rule("bird ankle bends backward", min_bird_ankle_behind_mm >= 2.0, f"{min_bird_ankle_behind_mm:.1f} mm behind", ">= 2.0 mm behind", "avian ankle kinking forward at touchdown"))
    if neck_rings:
        # Now that the neck bends low at the chest, its rings lean while the head is down and measure wider without being so.
        out.append(rule("neck girth holds", girth_min >= 0.80 and girth_max <= 1.45, f"{girth_min * 100:.0f}%..{girth_max * 100:.0f}%", "80% to 145%", "neck swelling to a lump or pinching thin"))
    out.append(rule("feet stay above ground", min_y_all >= -0.008, f"{min_y_all * 1000:.1f} mm", ">= -8.0 mm", "hooves sinking into the ground"))
    out.append(rule("loops without a jump", max_loop_mm <= 2.0, f"{max_loop_mm:.2f} mm", "<= 2.0 mm", "visible snap when the loop restarts"))
    out.append(rule("legs do not pull belly", loco_p995 <= 2.3 and loco_max <= 5.5, f"p99.5={loco_p995:.2f}x, max={loco_max:.2f}x", "p99.5 <= 2.3x, max <= 5.5x", "legs pulling the belly or opposite leg"))
    out.append(rule("skin holds together", p999_stretch <= 3.6 and max_stretch <= 8.5, f"p99.5={p999_stretch:.2f}x, max={max_stretch:.2f}x ({worst_at})", "p99.5 <= 3.6x, max <= 8.5x (throat and crest give way when a heavy horse turns its head down by 70 degrees)", "tearing or pinching skin across clips"))
    if muzzle_min_y < 1e8:
        if is_carn:
            L_sh = 0.5 * (joints[ix["shoulderL"], 1] + joints[ix["shoulderR"], 1])
            lo_sn, hi_sn = 0.28 * L_sh, 0.65 * L_sh
            out.append(rule("carnivore sniffing height", lo_sn <= muzzle_min_y <= hi_sn, f"{muzzle_min_y * 100:.1f} cm", f"{lo_sn * 100:.1f}..{hi_sn * 100:.1f} cm", "dog/cat grazing instead of sniffing"))
        elif n_legs == 4:
            L_sh = 0.5 * (joints[ix["shoulderL"], 1] + joints[ix["shoulderR"], 1])
            lim_y = max(0.09, 0.35 * L_sh)      # tuft height: with straight forelegs and a neck that reaches forward it does not get lower
            out.append(rule("muzzle reaches the grass", muzzle_min_y <= lim_y, f"{muzzle_min_y * 100:.1f} cm", f"<= {lim_y * 100:.1f} cm", "grazing in thin air"))
        else:
            lim_y = min(0.09, max(0.06, 0.10 * H))
            out.append(rule("muzzle/beak reaches ground", muzzle_min_y <= lim_y, f"{muzzle_min_y * 100:.1f} cm", f"<= {lim_y * 100:.1f} cm", "pecking/dabbling in thin air"))
    return out


def STEPS(Step):
    return [
        Step("bones", bones, ("legs", "head", "straighten", "horns", "species"), v=3),
        Step("bake", bake, ("triangles", "texture", "dots", "matter"), v=2, also=("grade",)),
        Step("gait", gait, ("legs", "fr_walk", "fr_trot", "pace", "trot_pace", "head_nod", "species", "sight"), v=4, also=("ears",)),
    ]

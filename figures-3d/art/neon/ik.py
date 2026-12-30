"""MuJoCo + Mink whole-body biomechanical IK engine for the villagers.

Builds a scaled, anatomically-limited MuJoCo humanoid model matching Rig(name)
in real metres, with anthropometric segment masses (plus optional tool masses),
exact boot-sole and seated-pelvis contact sites, tool-frame end-effector sites,
and exact conversion back to Rig local rotations L [T, SOLID, 3, 3] and hip [T, 3].
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rr, Slerp
import mujoco
import mink

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "art" / "motion"))
from rig import Rig, IX, NAMES, PAR, BODY, SOLID, FW, carry
from bvh import Bvh, CMU


def _norm(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _mat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> MuJoCo quaternion (w, x, y, z)."""
    q = Rr.from_matrix(R).as_quat()  # x, y, z, w
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _fmt(arr) -> str:
    return " ".join(f"{float(x):.6f}" for x in arr)


def measure_contacts(rig: Rig) -> dict:
    """Measure boot sole, toe sole, and clothed pelvis/thigh surface offsets (real metres)."""
    m = np.load(ROOT / "art" / "build" / f"{rig.name}_mesh.npz")
    wV = m["wear_V"].astype(np.float64) * rig.scale
    sV = m["skin_V"].astype(np.float64) * rig.scale
    Jm = rig.J * rig.scale
    out = {"wear_V": wV, "skin_V": sV, "J_m": Jm}
    for k in ("L", "R"):
        fj = Jm[IX["foot" + k]]
        tj = Jm[IX["toe" + k]]
        near = (np.hypot(wV[:, 0] - fj[0], wV[:, 2] - fj[2]) < 0.16) & (wV[:, 1] < 0.18)
        y_min = float(wV[near, 1].min()) if np.any(near) else 0.0
        out[f"foot{k}_sole_dy"] = y_min - float(fj[1])  # negative offset below foot joint
        out[f"toe{k}_sole_dy"] = y_min - float(tj[1])
        out[f"boot{k}_y_min"] = y_min
    # Seated thickness: when thighs bend forward 90 deg, back of pelvis/thigh becomes the bottom.
    # Measure posterior thigh/buttock radius (in -Z) at hips & upper thigh in wear_V and skin_V.
    hj = Jm[IX["hips"]]
    thR = Jm[IX["thighR"]]
    shR = Jm[IX["shinR"]]
    band_butt = (np.abs(wV[:, 1] - thR[1]) < 0.06) & (np.abs(wV[:, 0]) < 0.14)
    butt_z_back = float(wV[band_butt, 2].min()) if np.any(band_butt) else float(hj[2] - 0.10)
    # Posterior thigh surface below thigh axis when flexed forward 90 deg:
    # In standing pose, posterior thigh is at min Z around mid-upper thigh.
    y_up = 0.72 * thR[1] + 0.28 * shR[1]
    band_th = (np.abs(wV[:, 1] - y_up) < 0.05) & (wV[:, 0] < -0.01) & (wV[:, 0] > -0.22)
    th_back_z = float(wV[band_th, 2].min()) if np.any(band_th) else float(thR[2] - 0.08)
    out["butt_back_dist"] = float(thR[2] - butt_z_back)
    out["thigh_back_dist"] = float(thR[2] - th_back_z)
    return out


# Approximate Winter anthropometric mass fractions for each of the 22 BODY bones
MASS_FRAC = {
    "hips": 0.14, "spine": 0.12, "chest": 0.12, "chest2": 0.10,
    "neck": 0.02, "head": 0.068,
    "clavL": 0.012, "armL": 0.028, "foreL": 0.016, "handL": 0.006,
    "clavR": 0.012, "armR": 0.028, "foreR": 0.016, "handR": 0.006,
    "thighL": 0.10, "shinL": 0.046, "footL": 0.013, "toeL": 0.002,
    "thighR": 0.10, "shinR": 0.046, "footR": 0.013, "toeR": 0.002,
}


def _joint_specs(rig: Rig) -> dict[str, list[tuple[str, np.ndarray, tuple[float, float]]]]:
    """Return anatomical hinge specs (suffix, axis_in_rest, (lo_deg, hi_deg)) per bone."""
    J = rig.J
    specs: dict[str, list[tuple[str, np.ndarray, tuple[float, float]]]] = {}
    specs["spine"] = [
        ("rx", np.array([1, 0, 0]), (-20, 38)),
        ("ry", np.array([0, 1, 0]), (-25, 25)),
        ("rz", np.array([0, 0, 1]), (-20, 20)),
    ]
    specs["chest"] = [
        ("rx", np.array([1, 0, 0]), (-18, 32)),
        ("ry", np.array([0, 1, 0]), (-28, 28)),
        ("rz", np.array([0, 0, 1]), (-18, 18)),
    ]
    specs["chest2"] = [
        ("rx", np.array([1, 0, 0]), (-15, 28)),
        ("ry", np.array([0, 1, 0]), (-25, 25)),
        ("rz", np.array([0, 0, 1]), (-15, 15)),
    ]
    specs["neck"] = [
        ("rx", np.array([1, 0, 0]), (-32, 42)),
        ("ry", np.array([0, 1, 0]), (-42, 42)),
        ("rz", np.array([0, 0, 1]), (-24, 24)),
    ]
    specs["head"] = [
        ("rx", np.array([1, 0, 0]), (-28, 38)),
        ("ry", np.array([0, 1, 0]), (-38, 38)),
        ("rz", np.array([0, 0, 1]), (-22, 22)),
    ]
    for k, s in (("L", 1.0), ("R", -1.0)):
        u_arm = _norm(J[IX["fore" + k]] - J[IX["arm" + k]])
        u_fore = _norm(J[IX["hand" + k]] - J[IX["fore" + k]])
        flex_ax = _norm(np.cross(u_fore, np.array([0.0, 0.0, 1.0])))
        # Perpendicular abduction axis in arm plane (orthogonal to u_arm and flex_ax -> approx +Z)
        abd_ax = _norm(np.cross(flex_ax, u_arm)) * s
        # Verify abd_ax moves arm outward (+s in X): abd_ax x u_arm
        if np.cross(abd_ax, u_arm)[0] * s < 0:
            abd_ax = -abd_ax

        # Clavicle: elevation (+ moves arm up +Y) & protraction (+ moves arm forward +Z)
        specs["clav" + k] = [
            ("el", np.array([0, 0, s]), (-12, 26)),
            ("pr", np.array([0, -s, 0]), (-18, 26)),
        ]
        # Shoulder: flex (+ forward/up), abd (+ outward, - across chest), axial twist
        specs["arm" + k] = [
            ("fl", flex_ax, (-60, 168)),
            ("ab", abd_ax, (-52, 138)),
            ("tw", u_arm, (-95, 95)),
        ]
        # Elbow: primary flexion ONLY (>= 2 deg to avoid hyperextension; tiny carrying angle)
        specs["fore" + k] = [
            ("fl", flex_ax, (2, 142)),
            ("ca", np.array([0, 0, s]), (-6, 6)),
        ]
        # Wrist / hand: forearm pronation/supination (drives rig.deform twist bones!) + wrist flex + rad/ulnar dev
        # Hand across (pinky -> index) and palm normal
        idx1 = J[IX["index1" + k]]
        pnk1 = J[IX["pinky1" + k]]
        h_acr = _norm(idx1 - pnk1)
        h_acr = _norm(h_acr - u_fore * (h_acr @ u_fore))
        h_nrm = _norm(np.cross(u_fore, h_acr))
        specs["hand" + k] = [
            ("tw", u_fore, (-105, 105)),
            ("fl", h_acr, (-78, 78)),
            ("dv", h_nrm, (-45, 45)),
        ]
        # Hip (thigh): flexion (+ forward toward +Z is around -X), abduction (+ outward), axial rotation
        specs["thigh" + k] = [
            ("fl", np.array([-1, 0, 0]), (-32, 128)),
            ("ab", np.array([0, 0, s]), (-25, 58)),
            ("tw", np.array([0, -1, 0]), (-48, 48)),
        ]
        # Knee (shin): flexion (+ backward toward -Z is around +X), NEVER hyperextends!
        specs["shin" + k] = [
            ("fl", np.array([1, 0, 0]), (1, 142)),
            ("tw", np.array([0, -1, 0]), (-8, 8)),
        ]
        # Ankle (foot)
        specs["foot" + k] = [
            ("rx", np.array([1, 0, 0]), (-42, 55)),
            ("rz", np.array([0, 0, 1]), (-28, 28)),
            ("ry", np.array([0, 1, 0]), (-22, 22)),
        ]
        # Toe
        specs["toe" + k] = [
            ("rx", np.array([1, 0, 0]), (-42, 24)),
        ]
    return specs


class BodyIK:
    """Whole-body MuJoCo + Mink differential IK solver for a villager's Rig."""

    def __init__(
        self,
        rig: Rig,
        extra_masses: list[tuple[str, float, np.ndarray]] | None = None,
        extra_sites: dict[str, tuple[str, np.ndarray, np.ndarray | None]] | None = None,
        body_geoms: list[tuple[str, str, dict]] | None = None,
        world_geoms: list[tuple[str, dict]] | None = None,
    ):
        """
        extra_masses: list of (bone_name, mass_kg, local_pos_m) added to inertial mass of bone
        extra_sites:  {site_name: (bone_name, local_pos_m, local_R_3x3_or_None)}
        body_geoms:   list of (bone_name, geom_name, attrs_dict) for collision avoidance
        world_geoms:  list of (geom_name, attrs_dict) static obstacles in worldbody
        """
        self.rig = rig
        self.scale = rig.scale
        self.contacts = measure_contacts(rig)
        self.specs = _joint_specs(rig)
        self.total_mass = 70.0 * (rig.scale ** 2.6)
        self.xml = self._build_xml(extra_masses or [], extra_sites or {}, body_geoms or [], world_geoms or [])
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.config = mink.Configuration(self.model)
        self.body_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, NAMES[i]) for i in range(BODY)]
        # Initialize standing rest pose
        self.q_rest = self.model.qpos0.copy()
        self.q_rest[:3] = rig.J[0] * self.scale
        self.q_rest[3:7] = [1, 0, 0, 0]
        self.config.update(self.q_rest)

    def _build_xml(self, extra_masses, extra_sites, body_geoms, world_geoms) -> str:
        Jm = self.rig.J * self.scale
        off = np.zeros_like(Jm[:BODY])
        for i in range(BODY):
            off[i] = Jm[i] if PAR[i] < 0 else (Jm[i] - Jm[PAR[i]])

        children: dict[int, list[int]] = {i: [] for i in range(BODY)}
        for i in range(1, BODY):
            children[int(PAR[i])].append(i)

        sites_by_bone: dict[str, list[tuple[str, np.ndarray, np.ndarray | None]]] = {}
        # Built-in sites for every bone + foot soles + head gaze
        for i in range(BODY):
            nm = NAMES[i]
            sites_by_bone.setdefault(nm, []).append((f"site_{nm}", np.zeros(3), None))
        for k in ("L", "R"):
            sites_by_bone["foot" + k].append(
                (f"foot{k}_sole", np.array([0.0, self.contacts[f"foot{k}_sole_dy"], 0.0]), None)
            )
            sites_by_bone["toe" + k].append(
                (f"toe{k}_sole", np.array([0.0, self.contacts[f"toe{k}_sole_dy"], 0.0]), None)
            )
        # Head gaze site (local +Z is forward gaze in rest pose)
        sites_by_bone["head"].append(("head_gaze", np.array([0.0, 0.05 * self.scale, 0.09 * self.scale]), None))
        for sname, (bname, lpos, lR) in extra_sites.items():
            sites_by_bone.setdefault(bname, []).append((sname, np.asarray(lpos, float), lR))

        masses_by_bone: dict[str, list[tuple[float, np.ndarray]]] = {}
        for bname, mass_kg, lpos in extra_masses:
            masses_by_bone.setdefault(bname, []).append((float(mass_kg), np.asarray(lpos, float)))

        geoms_by_bone: dict[str, list[tuple[str, dict]]] = {}
        for bname, gname, attrs in body_geoms:
            geoms_by_bone.setdefault(bname, []).append((gname, attrs))

        def emit_body(i: int, indent: str) -> str:
            nm = NAMES[i]
            pos = np.zeros(3) if i == 0 else off[i]
            lines = [f'{indent}<body name="{nm}" pos="{_fmt(pos)}">']
            # Inertial: segment mass centered halfway toward first child (or small offset)
            m_seg = self.total_mass * MASS_FRAC[nm]
            c_seg = 0.5 * off[children[i][0]] if children[i] else np.zeros(3)
            # Combine any attached extra masses on this bone
            m_tot = m_seg
            com = m_seg * c_seg
            for em, ep in masses_by_bone.get(nm, []):
                m_tot += em
                com = com + em * ep
            com = com / max(m_tot, 1e-6)
            I_diag = max(1e-4, m_tot * 0.008)
            lines.append(
                f'{indent}  <inertial pos="{_fmt(com)}" mass="{m_tot:.4f}" '
                f'diaginertia="{I_diag:.5f} {I_diag:.5f} {I_diag:.5f}"/>'
            )
            if i == 0:
                lines.append(f'{indent}  <freejoint name="root"/>')
            else:
                for suf, ax, (lo, hi) in self.specs[nm]:
                    ax = _norm(ax)
                    lines.append(
                        f'{indent}  <joint name="{nm}_{suf}" type="hinge" axis="{_fmt(ax)}" '
                        f'limited="true" range="{np.deg2rad(lo):.5f} {np.deg2rad(hi):.5f}"/>'
                    )
            for sname, spos, sR in sites_by_bone.get(nm, []):
                qstr = f' quat="{_fmt(_mat_to_wxyz(sR))}"' if sR is not None else ""
                lines.append(f'{indent}  <site name="{sname}" pos="{_fmt(spos)}"{qstr} size="0.01"/>')
            for gname, attrs in geoms_by_bone.get(nm, []):
                astr = " ".join(f'{k}="{v}"' for k, v in attrs.items())
                lines.append(f'{indent}  <geom name="{gname}" {astr}/>')
            for ch in children[i]:
                lines.append(emit_body(ch, indent + "  "))
            lines.append(f"{indent}</body>")
            return "\n".join(lines)

        w_geoms = []
        for gname, attrs in world_geoms:
            astr = " ".join(f'{k}="{v}"' for k, v in attrs.items())
            w_geoms.append(f'    <geom name="{gname}" {astr}/>')
        w_geoms_str = "\n".join(w_geoms)

        return f"""<mujoco model="{self.rig.name}">
  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 -9.81 0"/>
  <worldbody>
{w_geoms_str}
{emit_body(0, "    ")}
  </worldbody>
</mujoco>
"""

    def fk_q(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics for one qpos -> world R [BODY, 3, 3], P_m [BODY, 3]."""
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        R = self.data.xmat[self.body_ids].reshape(BODY, 3, 3).copy()
        P = self.data.xpos[self.body_ids].copy()
        return R, P

    def site_pose(self, q: np.ndarray, site_name: str) -> tuple[np.ndarray, np.ndarray]:
        """World (R [3,3], pos_m [3]) of a named site at configuration q."""
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        return self.data.site_xmat[sid].reshape(3, 3).copy(), self.data.site_xpos[sid].copy()

    def com(self, q: np.ndarray) -> np.ndarray:
        """Whole-body + attached-tool center of mass (real metres)."""
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.subtree_com[1].copy()

    def q_from_rig_pose(self, L_frame: np.ndarray, hip_rest: np.ndarray) -> np.ndarray:
        """Project a Rig pose (L [SOLID,3,3], hip_rest [3]) onto this model's anatomical qpos."""
        q = self.q_rest.copy()
        q[:3] = np.asarray(hip_rest, float) * self.scale
        q[3:7] = _mat_to_wxyz(L_frame[0])
        # Fit each bone's 1..3 hinge angles to L_frame[i] by fast Gauss-Newton on SO(3)
        for i in range(1, BODY):
            nm = NAMES[i]
            R_tgt = L_frame[i]
            hspecs = self.specs[nm]
            jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{nm}_{s}") for s, _, _ in hspecs]
            qadrs = [int(self.model.jnt_qposadr[j]) for j in jids]
            axes = [_norm(ax) for _, ax, _ in hspecs]
            bounds = [(np.deg2rad(lo), np.deg2rad(hi)) for _, _, (lo, hi) in hspecs]
            ang = np.zeros(len(hspecs))
            for _ in range(8):
                # Forward product R = R_0(a0) @ R_1(a1) @ ...
                Rs = [Rr.from_rotvec(ax * a).as_matrix() for ax, a in zip(axes, ang)]
                Rcur = np.eye(3)
                prefix = []
                for Rm in Rs:
                    prefix.append(Rcur.copy())
                    Rcur = Rcur @ Rm
                err = Rr.from_matrix(R_tgt @ Rcur.T).as_rotvec()  # world-frame error of Rcur -> R_tgt
                if np.linalg.norm(err) < 1e-5:
                    break
                # Jacobian columns: world axis of joint k is prefix[k] @ axes[k]
                Jmat = np.column_stack([prefix[k] @ axes[k] for k in range(len(axes))])
                da, *_ = np.linalg.lstsq(Jmat, err, rcond=None)
                ang = np.clip(ang + da, [b[0] for b in bounds], [b[1] for b in bounds])
            for qa, a in zip(qadrs, ang):
                q[qa] = a
        return q

    def solve_frame(
        self,
        tasks: list,
        limits: list,
        dt: float = 1.0 / 60.0,
        iters: int = 12,
        damping: float = 1e-3,
        max_step: float = 0.5,
    ) -> np.ndarray:
        """Iterate Mink QP IK from current self.config until converged."""
        for _ in range(iters):
            vel = mink.solve_ik(
                self.config, tasks, dt, solver="daqp", damping=damping, limits=limits
            )
            vn = np.linalg.norm(vel)
            if vn > max_step / dt:
                vel = vel * ((max_step / dt) / vn)
            self.config.integrate_inplace(vel, dt)
            if vn * dt < 1e-4:
                break
        return self.config.q.copy()

    def trajectory_to_rig(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert qpos sequence [T, nq] -> Rig (L [T, SOLID, 3, 3], hip_rest [T, 3])."""
        T = len(Q)
        R_world = np.zeros((T, BODY, 3, 3), dtype=np.float64)
        P_world = np.zeros((T, BODY, 3), dtype=np.float64)
        for t in range(T):
            R_world[t], P_world[t] = self.fk_q(Q[t])
        L = np.tile(np.eye(3), (T, SOLID, 1, 1))
        L[:, 0] = R_world[:, 0]
        for i in range(1, BODY):
            p = int(PAR[i])
            L[:, i] = np.einsum("tba,tbc->tac", R_world[:, p], R_world[:, i])
        hip_rest = P_world[:, 0] / self.scale
        return L, hip_rest

    def joint_index(self, bone: str, suffix: str) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{bone}_{suffix}")
        return int(self.model.jnt_qposadr[jid])


def make_se3(R: np.ndarray | None = None, t: np.ndarray | None = None) -> mink.SE3:
    """Create mink.SE3 from 3x3 matrix and 3-vector."""
    rot = mink.SO3.from_matrix(np.eye(3) if R is None else np.asarray(R, float))
    tr = np.zeros(3) if t is None else np.asarray(t, float)
    return mink.SE3.from_rotation_and_translation(rot, tr)


def smooth_periodic_q(Q: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Circular Gaussian smooth on qpos (handles root quaternion cleanly)."""
    from scipy.ndimage import gaussian_filter1d
    T = len(Q)
    out = Q.copy()
    # Positions and hinge angles: circular filter
    out[:, :3] = gaussian_filter1d(Q[:, :3], sigma=sigma, axis=0, mode="wrap")
    out[:, 7:] = gaussian_filter1d(Q[:, 7:], sigma=sigma, axis=0, mode="wrap")
    # Root quaternion: ensure hemisphere continuity, smooth, re-normalize
    qu = Q[:, 3:7].copy()
    for t in range(1, T):
        if qu[t] @ qu[t - 1] < 0:
            qu[t] = -qu[t]
    # Check wrap-around hemisphere
    if qu[0] @ qu[-1] < 0:
        # Unwrap linearly in rotvec if large, otherwise flip doesn't happen on small yaw
        pass
    qu = gaussian_filter1d(qu, sigma=sigma, axis=0, mode="wrap")
    qu /= np.linalg.norm(qu, axis=1, keepdims=True)
    out[:, 3:7] = qu
    return out


def periodic_close_L_hip(L: np.ndarray, hip: np.ndarray, blend_frames: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Ensure C1 periodic seam by distributing any tiny T->0 residual smoothly across the loop."""
    T = len(L)
    hip = hip.copy()
    L = L.copy()
    # Expected next frame after T-1 is frame 0; residual = (hip[T-1] + (hip[T-1]-hip[T-2])) vs hip[0]
    # Simpler & exact: smooth cosine taper of (frame[0] - frame[T-1]) across the tail
    # Wait: for a periodic signal sampled at t=0..T-1 of period T, frame[T] == frame[0].
    # Compute discrepancy between extrapolated frame[T] and frame[0].
    dh = hip[0] - (2 * hip[-1] - hip[-2])
    if np.linalg.norm(dh) > 1e-6:
        w = np.zeros(T)
        k = min(blend_frames, T // 4)
        u = np.linspace(0, 1, k)
        ramp = 0.5 - 0.5 * np.cos(np.pi * u)
        w[-k:] = ramp
        hip += w[:, None] * dh[None, :]
    # Rotations for BODY bones
    k = min(blend_frames, T // 4)
    u = np.linspace(0, 1, k)
    ramp = 0.5 - 0.5 * np.cos(np.pi * u)
    for b in range(BODY):
        # Delta from L[-1] to L[0], minus 1-frame step (L[-1] from L[-2])
        step = Rr.from_matrix(L[-2, b].T @ L[-1, b])
        pred0 = Rr.from_matrix(L[-1, b]) * step
        err = (pred0.inv() * Rr.from_matrix(L[0, b])).as_rotvec()
        if np.linalg.norm(err) > 1e-5:
            for idx, r_val in enumerate(ramp):
                ti = T - k + idx
                L[ti, b] = L[ti, b] @ Rr.from_rotvec(err * r_val).as_matrix()
    return L, hip


def load_bvh_prior(rig: Rig, name: str, t0: float, t1: float, T: int, yaw_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Load a CMU BVH segment, carry onto Rig, resample cleanly to T frames, and rotate by yaw_deg."""
    b = Bvh(CMU / f"{name}.bvh")
    f0 = max(1, int(round(t0 / b.dt)))
    f1 = min(b.n - 1, int(round(t1 / b.dt)))
    src_idx = np.arange(f0, f1 + 1)
    L_src, hip_src = carry(rig, b, src_idx)
    # Resample to T frames with SLERP on each bone
    ts_src = np.linspace(0.0, 1.0, len(src_idx))
    ts_dst = np.linspace(0.0, 1.0, T, endpoint=False)
    L_out = np.tile(np.eye(3), (T, SOLID, 1, 1))
    for i in range(BODY):
        sl = Slerp(ts_src, Rr.from_matrix(L_src[:, i]))
        L_out[:, i] = sl(ts_dst).as_matrix()
    hip_out = np.column_stack([np.interp(ts_dst, ts_src, hip_src[:, c]) for c in range(3)])
    # Center facing yaw using mean hip forward vector, then apply yaw_deg
    fw = L_out[:, 0, :, 2].mean(0)
    cur_yaw = np.arctan2(fw[0], fw[2])
    Ry = Rr.from_euler("y", np.deg2rad(yaw_deg) - cur_yaw).as_matrix()
    L_out[:, 0] = np.einsum("ij,tjk->tik", Ry, L_out[:, 0])
    hip_xz_mean = hip_out[:, [0, 2]].mean(0)
    hip_out[:, 0] -= hip_xz_mean[0]
    hip_out[:, 2] -= hip_xz_mean[1]
    hip_out = (Ry @ hip_out.T).T
    return L_out, hip_out

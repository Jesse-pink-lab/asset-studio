"""Blink, smile, speech and brow shapes for a fitted head, solved from GNM's expression basis so the whole face moves together.

shapes(neutral) -> {name: vertex offsets in the head's own frame}"""
import numpy as np
from body import H as HM, GH
E = HM["expression_basis"].astype(np.float64); TRI = HM["triangles"]; T = HM["template_vertex_positions"].astype(np.float64)
SK = GH["skin_exterior"]
def solve(ids, want, weight, lam=3e-7, hold=None, hold_w=0.25):
    """Expression coefficients that move points `ids` by `want`, while the points in `hold` stay put."""
    A = E[:, ids].transpose(1, 2, 0).reshape(-1, len(E)); w = np.repeat(weight, 3); b = want.reshape(-1); M = (A * w[:, None]).T @ (A * w[:, None]) / len(ids); r = (A * w[:, None]).T @ (b * w) / len(ids)
    if hold is not None: C = E[:, hold].transpose(1, 2, 0).reshape(-1, len(E)); M += hold_w * C.T @ C / len(hold)
    z = np.linalg.solve(M + lam * np.eye(len(E)), r); return np.tensordot(z, E, 1), z
def lids(side):
    """Vertices along the upper and lower lid edge, matched by position across the eye."""
    s = 1 if side == "left_eye" else -1; eye = GH[side] & GH["eye_interiors"]; c = (T[eye].min(0) + T[eye].max(0)) / 2; rad = np.ptp(T[eye][:, 1]) / 2; orb = np.nonzero(GH["left_orbital_region" if s > 0 else "right_orbital_region"] | (SK & (np.abs(T[:, 0] - c[0]) < 0.022) & (np.abs(T[:, 1] - c[1]) < 0.013)))[0]; d = np.abs(np.linalg.norm(T[orb] - c, axis=1) - rad); near = orb[(d < 0.0022) & (T[orb, 2] > c[2])]; x = T[near, 0] - c[0]; up, lo = [], []
    for k in np.linspace(-0.0105, 0.0105, 15):
        m = near[np.abs(x - k) < 0.0011]; y = T[m, 1] - c[1]
        if (y > 0.0005).any() and (y < -0.0005).any(): up.append(m[y > 0.0005][y[y > 0.0005].argmin()]); lo.append(m[y < -0.0005][y[y < -0.0005].argmax()])
    return np.array(up), np.array(lo)
def shapes(N):
    out = {}; blink = np.zeros_like(N)
    for sd in ("left_eye", "right_eye"):
        # The upper lid rolls down over the eyeball until its edge meets the lower lid.
        u, l = lids(sd); eye = GH[sd] & GH["eye_interiors"]; c = (N[eye].min(0) + N[eye].max(0)) / 2; el = lambda P: np.arctan2(P[:, 1] - c[1], P[:, 2] - c[2]); ou, ol = np.argsort(N[u, 0]), np.argsort(N[l, 0]); xu, eu, xl, elo = N[u, 0][ou], el(N[u])[ou], N[l, 0][ol], el(N[l])[ol]
        k = np.nonzero(GH["skin"] & (np.abs(N[:, 0] - c[0]) < 0.020) & (np.linalg.norm(N - c, axis=1) < 0.030) & (N[:, 2] > c[2] - 0.002))[0]; x, e = N[k, 0], el(N[k]); a, b = np.interp(x, xu, eu), np.interp(x, xl, elo); side = np.clip(1 - (np.maximum(xu[0] - x, x - xu[-1]) - 0.001) / 0.004, 0, 1); upper = e > 0.5 * (a + b); f = np.clip(1 - (e - a) / 0.62, 0, 1); f = np.where(e < a, 1, f * f * (3 - 2 * f)); turn = np.where(upper, (a - b) * 0.96 * f, -(a - b) * 0.04 * np.clip(1 - (b - e) / 0.4, 0, 1)) * side
        q = N[k] - c; cs, sn = np.cos(-turn), np.sin(-turn); y2, z2 = q[:, 1] * cs + q[:, 2] * sn, q[:, 2] * cs - q[:, 1] * sn; new = np.stack([q[:, 0], y2, z2], 1); r = np.ptp(N[eye][:, 1]) / 2 + 0.0009; ln = np.linalg.norm(new, axis=1); m = upper & (e < a + 0.25) & (e > a - 0.02) & (ln < r); new[m] *= (r / ln[m])[:, None]; blink[k] += new - q
        out[f"_gap_{sd}"] = (np.linalg.norm(N[u] - N[l], axis=1).max(), np.linalg.norm(N[u] + blink[u] - N[l] - blink[l], axis=1).max())
    out["blink"] = blink
    ll, ul = GH["lower_lip"] & SK, GH["upper_lip"] & SK; ll, ul = np.nonzero(ll)[0], np.nonzero(ul)[0]; ch = np.nonzero(GH["chin_region"])[0]; lips = np.concatenate([ll, ul]); corner = lambda s: lips[np.argsort(-s * N[lips, 0])[:6]]; cl, cr = corner(1), corner(-1); hold = np.nonzero(SK & (N[:, 1] > N[GH["eye_interiors"], 1].min() - 0.012))[0][::9]
    mid = lambda ids: np.exp(-((N[ids, 0] - N[lips, 0].mean()) / 0.016) ** 2)[:, None]
    ids = np.concatenate([ll, ch, ul]); want = np.concatenate([np.array([0, -0.0100, -0.0020]) * mid(ll), np.tile([0, -0.0085, -0.0030], (len(ch), 1)), np.array([0, 0.0014, 0.0004]) * mid(ul)]); out["talk"], _ = solve(ids, want, np.ones(len(ids)), 2e-7, hold)
    ids = np.concatenate([cl, cr, ch]); want = np.concatenate([np.tile([0.0062, 0.0056, -0.0034], (6, 1)), np.tile([-0.0062, 0.0056, -0.0034], (6, 1)), np.zeros((len(ch), 3))]); out["smile"], _ = solve(ids, want, np.r_[np.ones(12), np.full(len(ch), 0.3)], 2e-7, np.nonzero(SK & (N[:, 1] > N[GH["eye_interiors"], 1].max() + 0.012))[0][::9])
    # The brows go up, the inner ends a little less and slightly apart; lids and everything below stay.
    bl, br = (np.nonzero(GH[f"{k}_brow_region"] & SK)[0] for k in ("left", "right")); still = np.nonzero(SK & (N[:, 1] < N[GH["eye_interiors"], 1].max() - 0.002))[0][::7]; ids = np.concatenate([bl, br]); cx = N[ids, 0].mean(); far = np.clip((np.abs(N[ids, 0] - cx) - 0.012) / 0.030, 0, 1); want = np.stack([np.sign(N[ids, 0] - cx) * 0.0008 * (1 - far), 0.0042 + 0.0030 * np.sin(far * np.pi * 0.75), np.zeros(len(ids))], 1); out["brow"], _ = solve(ids, want, np.ones(len(ids)), 2e-7, still, 0.6)
    return out
if __name__ == "__main__":
    import sys
    from body import root
    for n in sys.argv[1:]:
        f = np.load(root / "fit" / f"{n}.npz"); N = f["neutral"].astype(np.float64) + np.tensordot(np.median(f["expression"], 0), E, 1); s = shapes(N); print(n, {k: (np.round(np.array(v) * 1000, 2).tolist() if k[0] == "_" else round(float(np.linalg.norm(v, axis=1).max() * 1000), 1)) for k, v in s.items()})

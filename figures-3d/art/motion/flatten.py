"""Sets rolled feet flat in finished movements: python art/motion/flatten.py NAME@JOB ...

For files solved before `plant` held the whole sole down. Only the ankle turns, and only while the foot stands; up to 16 degrees that moves the sole by
less than 3 mm. What stands further on its edge is reported and has to be solved again. Simulated clothes stay valid and keep their place in the cache."""
import hashlib, inspect, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from rig import Rig, IX, root
def about(ax, a): K = np.zeros((len(a), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]; return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * K @ K
def tag(c, job): import cloth as m; sits = job in m.SEATED; return hashlib.md5(b"".join(np.ascontiguousarray(c[k]).tobytes() for k in ("R", "P")) + inspect.getsource(m.Wardrobe).encode() + inspect.getsource(m.Sheet).encode() + m.frame.py_func.__code__.co_code + str(2 if sits else 1).encode() + (b"waist" if sits else b"")).hexdigest()[:10]
for a in sys.argv[1:]:
    f = root / "build/clips" / f"{a}.npz"; name, job = a.split("@"); old = dict(np.load(f)); r = Rig(name); S = r.scale; R, P = old["R"].astype(np.float64).copy(), old["P"].astype(np.float64).copy(); told = []
    for s in "LR":
        i, j = IX["foot" + s], IX["toe" + s]; heel = (P[:, i] + R[:, i] @ np.array([0, -.079, -.05]))[:, 1] * S; toe = (P[:, j] + R[:, j] @ np.array([0, -.016, .03]))[:, 1] * S; down = np.clip((.045 - np.minimum(heel, toe)) / .035, 0, 1); down = gaussian_filter1d(down, 2.5, mode="wrap"); roll = np.arcsin(np.clip(R[:, i, 1, 0], -1, 1)); worst = np.degrees(np.abs(roll[down > .9]).max()) if (down > .9).any() else 0
        if worst > 17: told.append(f"foot{s} {worst:.0f} degrees: solve again"); continue
        ax = R[:, i, :, 2] * [1, 0, 1]; ax /= np.linalg.norm(ax, axis=1, keepdims=True); Q = about(ax, -roll * down); chk = (Q @ R[:, i])[:, 1, 0]
        if np.abs(chk).mean() > np.abs(R[:, i, 1, 0]).mean(): Q = about(ax, roll * down)
        P[:, j] = P[:, i] + np.einsum("tab,tb->ta", Q, P[:, j] - P[:, i]); R[:, i], R[:, j] = Q @ R[:, i], Q @ R[:, j]; told.append(f"foot{s} {worst:.0f} -> {np.degrees(np.arcsin(np.clip(np.abs(R[:, i, 1, 0])[down > .9], 0, 1))).max():.0f} degrees")
    new = {**old, "R": R.astype(np.float32), "P": P.astype(np.float32)}; c = root / "build/cloth_cache"; was = c / f"{a}.{tag(old, job)}.npz"; np.savez_compressed(f, **new); now = c / f"{a}.{tag(np.load(f), job)}.npz"
    if was.exists() and was != now: was.rename(now)
    print(a, "; ".join(told), "clothes kept" if now.exists() else "clothes have to be simulated")

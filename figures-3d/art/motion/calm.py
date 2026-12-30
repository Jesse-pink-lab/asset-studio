"""Takes tremble and flicks out of heads and feet: python art/motion/calm.py NAME@JOB ...

Recordings carry a shake of 8 to 14 Hz in the neck that no living head has: it is held steady in space while the body moves under it. Some also flick
the front of the foot forward for a tenth of a second while it is in the air. Neck and head are smoothed over a twentieth of a second, the leg over a
tenth, but only while its foot travels; where it stands nothing changes. Simulated clothes stay valid."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
args, sys.argv = sys.argv[1:], sys.argv[:1]
from flatten import about, tag
from rig import IX, Rig, root
def soft(R, s): M = gaussian_filter1d(R, s, axis=0, mode="wrap"); U, _, V = np.linalg.svd(M); D = np.broadcast_to(np.eye(3), M.shape).copy(); D[:, 2, 2] = np.sign(np.linalg.det(U @ V)); return U @ D @ V
for a in args:
    f = root / "build/clips" / f"{a}.npz"; job = a.split("@")[1]; old = dict(np.load(f)); R, P = old["R"].astype(np.float64).copy(), old["P"].astype(np.float64).copy(); n, h = IX["neck"], IX["head"]; arm = np.einsum("tba,tb->ta", R[:, n], P[:, h] - P[:, n]).mean(0); was_ = R[:, h].copy()
    R[:, n], R[:, h] = soft(R[:, n], 3.2), soft(R[:, h], 3.2); P[:, h] = P[:, n] + R[:, n] @ arm; turn = np.degrees(np.arccos(np.clip((np.einsum("tab,tab->t", R[:, h], was_) - 1) / 2, -1, 1))).max()
    S = Rig(a.split("@")[0]).scale; flick = 0; v = float(json.loads(str(old["events"])).get("speed", 0)) if "events" in old else 0.0
    for k in "LR":      # the whole leg, but only while its foot travels over the ground
        chain = [IX[n_ + k] for n_ in ("thigh", "shin", "foot", "toe")]; up = [IX["hips"], *chain[:3]]; heel = P[:, chain[2]] + R[:, chain[2]] @ np.array([0, -.079, -.05]); go = (np.roll(heel, -1, 0) - np.roll(heel, 1, 0)) * S * 30; go[:, 2] += v; fast = np.linalg.norm(go, axis=1) > .7; fast = fast & np.roll(fast, 3) & np.roll(fast, -3); air = np.minimum(gaussian_filter1d(fast.astype(float), 2.0, mode="wrap"), fast)
        if air.max() < .5: continue
        T = np.swapaxes; L_ = [T(R[:, u], 1, 2) @ R[:, c] for u, c in zip(up, chain)]; off = [np.einsum("tba,tb->ta", R[:, u], P[:, c] - P[:, u]).mean(0) for u, c in zip(up, chain)]; before = P[:, chain[3]].copy(); U = lambda M: (lambda u, _, w: u @ w)(*np.linalg.svd(M)); w = air[:, None, None]
        for u, c, l, o in zip(up, chain, L_, off): P[:, c] = np.where(air[:, None] > 0, P[:, u] + R[:, u] @ o, P[:, c]); R[:, c] = np.where(w > 0, R[:, u] @ U(soft(l, 4.0) * w + l * (1 - w)), R[:, c])
        f_, t = chain[2:]
        for _ in range(4):      # a softer swing carries the toes lower: the ankle lifts them clear of the ground again
            tip = np.minimum((P[:, t] + R[:, t] @ np.array([0, -.016, .03]))[:, 1], (P[:, t] + R[:, t] @ np.array([0, -.016, .05]))[:, 1]) * S; need = np.clip(.014 - tip, 0, None) * (air > 0)
            if need.max() < .002: break
            need = gaussian_filter1d(maximum_filter1d(need, 5, mode="wrap"), 2.0, mode="wrap") * np.clip(air * 3, 0, 1); Q = about(R[:, f_, :, 0], -need / .17); P[:, t] = P[:, f_] + np.einsum("tab,tb->ta", Q, P[:, t] - P[:, f_]); R[:, f_], R[:, t] = Q @ R[:, f_], Q @ R[:, t]
        flick = max(flick, np.linalg.norm(P[:, chain[3]] - before, axis=1).max() * S * 1000)
    new = {**old, "R": R.astype(np.float32), "P": P.astype(np.float32)}; c = root / "build/cloth_cache"; was = c / f"{a}.{tag(old, job)}.npz"; np.savez_compressed(f, **new); now = c / f"{a}.{tag(np.load(f), job)}.npz"
    if was.exists() and was != now: was.rename(now)
    print(a, f"head moved by up to {turn:.1f} degrees, foot in the air by up to {flick:.0f} mm,", "clothes kept" if now.exists() else "clothes have to be simulated")

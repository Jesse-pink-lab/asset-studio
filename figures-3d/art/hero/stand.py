"""A quiet way of standing, made of a moment of the recorded rest: python art/hero/stand.py farmer3 [middle] [reach] [seconds]

The recording is played to and fro round one moment, so slowly that only weight and arms move a little; the head comes back to the middle. For turning somebody round and for close looks.
Written to art/build/clips_hero/NAME@stand.npz (his walk is copied beside it)."""
import shutil, sys
import numpy as np
from scipy.spatial.transform import Rotation
from kit import art
from rig import IX, PAR, Rig
def stand(name, middle=.92, reach=.14, long=9.0, back=.72):
    c = np.load(art / f"build/clips/{name}@rest.npz"); fps = float(c["fps"]); n = int(long * fps); T = len(c["R"]); t = (middle + reach * np.sin(np.arange(n) / n * 2 * np.pi)) * fps; a = np.floor(t).astype(int); f = t - a; J = Rig(name).J; R = np.zeros((n, *c["R"].shape[1:])); P = np.zeros((n, *c["P"].shape[1:])); root = c["P"][a % T, 0] * (1 - f)[:, None] + c["P"][(a + 1) % T, 0] * f[:, None]
    for b, p in enumerate(PAR):
        L = c["R"][:, b] if p < 0 else np.einsum("tba,tbc->tac", c["R"][:, p], c["R"][:, b]); A, B = Rotation.from_matrix(L[a % T]), Rotation.from_matrix(L[(a + 1) % T]); l = A * Rotation.from_rotvec((A.inv() * B).as_rotvec() * f[:, None])
        if b in (IX["neck"], IX["head"]): l = Rotation.from_rotvec(l.as_rotvec() * np.array([1 - .35 * back, 1 - back, 1 - back]))
        R[:, b] = l.as_matrix() if p < 0 else R[:, p] @ l.as_matrix(); P[:, b] = root if p < 0 else P[:, p] + R[:, p] @ (J[b] - J[p])
    out = art / "build/clips_hero"; out.mkdir(parents=True, exist_ok=True); np.savez(out / f"{name}@stand.npz", R=R.astype(np.float32), P=P.astype(np.float32), fps=fps, events="{}"); shutil.copy(art / f"build/clips/{name}@walk.npz", out); sole = P[:, [IX["footL"], IX["footR"]]]; print(f"{name}@stand: {n} pictures; ankles move {np.ptp(sole, axis=0).max() * 1000:.0f} mm")
if __name__ == "__main__": stand(sys.argv[1], *map(float, sys.argv[2:]))

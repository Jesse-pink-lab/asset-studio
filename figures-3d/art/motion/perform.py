"""Solves the villagers' movements and files them for the game: python art/motion/perform.py NAME@JOB ...   (see jobs.py)

Each file art/build/clips/NAME@JOB.npz holds, frame by frame: R [T, 66, 3, 3] world rotation of every bone from the rest pose, P [T, 66, 3] where each
bone's joint is, fps, and the tools' own places propA_R/propA_t and propB_R/propB_t. All in the figure's rest units, feet at the origin, facing +Z.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from rig import Rig, root, IX
OUT = root / "build/clips"
def file(rig, job, L, hip, fps, props=(), events=None, out=OUT, quiet=False):
    R, P = rig.fk(L, hip); R = rig.quiet_rolls(R, P, fps, say=f"{rig.name}@{job}"); RR, PP = rig.deform(R, P); extra = {}
    for nm, (r, t, *s) in dict(props).items():
        extra[nm + "_R"], extra[nm + "_t"] = r, t
        if s: extra[nm + "_s"] = s[0]      # soft things may also be gathered up: a size along each of their own axes, frame by frame
    out.mkdir(parents=True, exist_ok=True); np.savez_compressed(out / f"{rig.name}@{job}.npz", R=RR.astype(np.float32), P=PP.astype(np.float32), fps=float(fps), events=json.dumps(events or {}), **{k: np.asarray(v, np.float32) for k, v in extra.items()})
    if not quiet: print(f"{rig.name}@{job}: {len(L) / fps:.1f}s, {len(L)} frames", flush=True)
def carried(rig, L, hip, held):
    """Where a tool fixed in a hand is, frame by frame."""
    R, P = rig.fk(L, hip); i = IX[held["bone"]]; return R[:, i] @ held["R"], P[:, i] + R[:, i] @ held["t"]
def job(name):
    """The function for a job, from jobs.py or any jobs_*.py beside it."""
    import importlib
    for f in ["jobs_real", "jobs"] + sorted(q.stem for q in Path(__file__).parent.glob("jobs_*.py")):      # what was filmed goes before what was invented
        m = importlib.import_module(f); fn = getattr(m, name.split("_")[0] + "_", None) if f == "jobs_real" and hasattr(m, name.split("_")[0] + "_") else getattr(m, name.split("_")[0], None)
        if callable(fn) and getattr(fn, "__module__", "") == f: return fn
    raise SystemExit(f"no job called {name}")
if __name__ == "__main__":
    for a in sys.argv[1:]: n, j = a.split("@"); t = time.time(); job(j)(Rig(n), j); print(f"   {time.time() - t:.0f}s", flush=True)

"""Clothes for everybody whose movements changed, several at a time.

third_party/venv/Scripts/python.exe dev/dress_all.py [NAME ...] [--lanes 5] [--sims-only] [--jobs NAME@JOB ...]

First every movement is simulated on its own, `lanes` side by side (the results are kept, so nothing is done twice), then each villager is put together.
"""
import argparse, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root = Path(__file__).resolve().parent.parent; PY = str(root / "third_party/venv/Scripts/python.exe"); sys.path[:0] = [str(root / "art/motion"), str(root / "art")]
a = argparse.ArgumentParser(); a.add_argument("names", nargs="*"); a.add_argument("--lanes", type=int, default=5); a.add_argument("--sims-only", action="store_true"); a.add_argument("--jobs", nargs="*", default=[]); q = a.parse_args()
want = json.loads((root / "art/motion/village.json").read_text()); clips = root / "art/build/clips"; t0 = time.time()
def sh(*c):
    r = subprocess.run([PY, *map(str, c)], cwd=root, capture_output=True, text=True, encoding="utf8", errors="replace"); return r.returncode, (r.stdout + r.stderr).strip()
pairs = [tuple(j.split("@")) for j in q.jobs] or [(f.stem.split("@")[0], f.stem.split("@")[1]) for f in sorted(clips.glob("*@*.npz")) if (not q.names or f.stem.split("@")[0] in q.names) and f.stem.split("@")[1] in want.get(f.stem.split("@")[0], [f.stem.split("@")[1]])]
def sim(p):
    out = root / ".agents/clothtmp" / f"{p[0]}_{p[1]}"; out.mkdir(parents=True, exist_ok=True); c, s = sh("art/motion/cloth.py", p[0], "--only", p[1], "--out", out); print(f"{time.time() - t0:5.0f}s {p[0]}@{p[1]}: {s.splitlines()[-1][:150] if s else ''}" if c == 0 else f"FAILED {p}: {s[-600:]}", flush=True); return c
# The longest first, so that no lane is left with a long one at the end.
pairs.sort(key=lambda p: -(clips / f"{p[0]}@{p[1]}.npz").stat().st_size)
with ThreadPoolExecutor(q.lanes) as ex: bad = sum(1 for c in ex.map(sim, pairs) if c)
if q.sims_only: sys.exit(bad)
def dress(n): c, s = sh("art/motion/cloth.py", n); c2, s2 = sh("art/dress.py", n) if c == 0 else (1, ""); print(f"{time.time() - t0:5.0f}s {n}: {(s2 or s).splitlines()[-1][:160] if (s2 or s) else ''}" if not (c or c2) else f"FAILED {n}: {s[-500:]} {s2[-500:]}", flush=True)
with ThreadPoolExecutor(3) as ex: list(ex.map(dress, sorted({p[0] for p in pairs})))
print(f"done in {time.time() - t0:.0f}s")

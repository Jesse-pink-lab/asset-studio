"""Films a villager's job from two sides: python dev/film_job.py NAME CLIP OUT.mp4 [--model GLB] [--secs S] [--sheet SHEET.png]"""
import json, subprocess, sys, argparse, os, time, atexit
from pathlib import Path
root = Path(__file__).resolve().parent.parent; CLAY = os.environ.get("CLAY", "clay")
SETS = json.loads((root / "dev/sets.json").read_text())
a = argparse.ArgumentParser(); a.add_argument("name"); a.add_argument("clip"); a.add_argument("out"); a.add_argument("--model"); a.add_argument("--secs", type=float); a.add_argument("--sheet"); a.add_argument("--set"); a.add_argument("--propA"); a.add_argument("--propB"); a.add_argument("--size", default="1280x720"); a.add_argument("--clips", default=str(root / "art/build/clips")); a.add_argument("--view", help="one view instead of the usual ones: angle,distance,x,y,z,rise"); a.add_argument("--more", type=int, default=0, help="so many pictures more at the end"); a.add_argument("--views", help="several views, one after the other, separated by ;"); a.add_argument("--fov", type=float); a.add_argument("--times", help="only these moments, as one picture (OUT.jpg): 0.5,1.2,... for every view"); a.add_argument("--cols", type=int, default=6); q = a.parse_args(); HOLD = 9; times = [float(x) for x in q.times.split(",")] if q.times else []
s = SETS.get(q.set or q.clip.split("_")[0], {}); secs = q.secs or s.get("secs", 6); clip_ = Path(q.clips) / f"{q.name}@{q.clip}.npz"; speed = 0.0; hits_ = []
if clip_.exists():
    import numpy as np
    ev_ = json.loads(str(np.load(clip_)["events"])); speed = float(ev_.get("speed", 0.0)); hits_ = ev_.get("hits", []) if q.clip == "chop" else []
w_, h_ = map(int, q.size.split("x")); spec = dict(times=times or [-1.0], hold=HOLD, splits=[float(h) for h in hits_] or [-1.0], pull=s.get("pull", [0.0]), rope=s.get("rope", [0.0]), aspect=w_ / h_, speed=speed, lift=float(s.get("lift", 0)), line=s.get("line", [0.0]), things=[dict(name=t["name"], p=t["p"], turn=t.get("turn", 0.0), size=t.get("size", 1.0)) for t in s.get("things", [])] or [dict(name="", p=[0, 0, 0], turn=0.0, size=1.0)], model=q.model or f"assets/models/folk/{q.name}.glb", clip=q.clip, propA=q.propA or s.get("propA", ""), propB=q.propB or s.get("propB", ""), hour=s.get("hour", 16.2), fov=q.fov or s.get("fov", 30), secs=secs, views=[[float(x) for x in v.split(",")] for v in (q.views or q.view).split(";")] if q.views or q.view else s.get("views", [[25, 4.2, 0, 0.95, 0.15, 0.25], [-75, 4.2, 0, 0.95, 0.15, 0.25]]), boxes=[dict(p=b["p"], s=b["s"], round=b.get("round", False), iron=b.get("iron", False), turn=b.get("turn", 0)) for b in s.get("boxes", [])] or [dict(p=[0, -5, 0], s=[.1, .1, .1], round=False, iron=False, turn=0)])
Path(q.out).parent.mkdir(parents=True, exist_ok=True); [Path(f).unlink(missing_ok=True) for f in (q.out, q.sheet) if f]
# Up to three films at a time: each stage has its own copy of the settings, because the engine builds them in.
SLOTS = 3; t0 = time.time(); slot = None
def room():      # free memory in GB: a stage takes about one
    import ctypes
    class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("total", "free", "ptotal", "pfree", "vtotal", "vfree", "x")]
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.free / 2 ** 30
while slot is None:
    for k in range(SLOTS):
        lock = root / f"dev/stage_{k}.lock"
        if k and room() - 1.7 * sum(time.time() - f.stat().st_mtime < 5 for f in (root / 'dev').glob('stage_*.lock')) < 2.9: break
        try: os.close(os.open(lock, os.O_CREAT | os.O_EXCL)); slot = k; break
        except FileExistsError:
            if time.time() - lock.stat().st_mtime > 240: lock.unlink(missing_ok=True)
    else: k = None
    if slot is None:
        if time.time() - t0 > 600: sys.exit("the stage is busy")
        time.sleep(.5)
atexit.register(lambda: (root / f"dev/stage_{slot}.lock").unlink(missing_ok=True))
entry = f"dev/stage_{slot}.ts"; (root / entry).write_text((root / "dev/stage.ts").read_text(encoding="utf-8").replace("./stage.json", f"./stage_{slot}.json"), encoding="utf-8")
(root / f"dev/stage_{slot}.json").write_text(json.dumps(spec)); n = len(times) * len(spec["views"]) * HOLD + 6 if times else int(round(secs * 60)) * len(spec["views"]) + q.more; film = q.out + ".mp4" if times else q.out
r = subprocess.run([CLAY, "run", entry, "--headless", "--size", q.size, "--fixed-fps", "60", "--wait-for-assets", "1", "--frames", str(n), "--capture-video", film], cwd=root, capture_output=True, text=True); print((r.stdout + r.stderr)[-260:] if r.returncode else f"{q.out}: {n / 60:.1f}s")
if times:
    import cv2, numpy as np
    v = cv2.VideoCapture(film); first = v.read()[1].astype(int); pics = []; late = None; k = 0
    while True:
        ok, im = v.read(); k += 1
        if not ok: break
        if late is None:
            if np.abs(im.astype(int) - first).mean() < .4: continue
            late = k
        if (k - late) % HOLD == HOLD - 2 and len(pics) < len(times) * len(spec["views"]): t = times[len(pics) % len(times)]; [cv2.putText(im, f"{t:.2f}", (8, 28), 0, .9, c, w) for c, w in (((0, 0, 0), 5), ((0, 255, 255), 2))]; pics.append(im)
    rows = [pics[i:i + len(times)] for i in range(0, len(pics), len(times))]; rows = [r[i:i + q.cols] for r in rows for i in range(0, len(r), q.cols)]; wide = max(map(len, rows)); cv2.imwrite(q.out, np.vstack([np.hstack(r + [r[0] * 0] * (wide - len(r))) for r in rows]), [1, 88]); v.release(); Path(film).unlink()
if q.sheet: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", q.out, "-vf", f"fps={24 / (n / 60):.4f},scale=480:-1,tile=6x4", "-frames:v", "1", q.sheet])

"""Old and new movement of one villager side by side at normal speed: the whole body above, shoulders and hands close below.

third_party/venv/Scripts/python.exe dev/before_after.py OUT.mp4 NAME JOB --old-model GLB --old-clips DIR [--old-tool besomold] [--secs 24.9] [--whole VIEW] [--close VIEW] [--stills]

A view is angle, distance, x, y, z, rise (as in film_job.py), the same for both. The old model has to lie under assets/. Both films are recorded one after the other: one heavy job at a time.
"""
import argparse, subprocess, sys
from pathlib import Path
import cv2, numpy as np
root = Path(__file__).resolve().parent.parent; PY = sys.executable
a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("name"); a.add_argument("job"); a.add_argument("--old-model", required=True); a.add_argument("--old-clips", required=True); a.add_argument("--old-tool"); a.add_argument("--secs", type=float, default=24.9); a.add_argument("--whole", default="30,3.6,0,.55,.25,.45"); a.add_argument("--close", default="-35,2.0,-.05,.62,.25,.25"); a.add_argument("--stills", action="store_true"); a.add_argument("--only", choices=("old", "new")); a.add_argument("--reuse", action="store_true", help="take the films recorded last time and only put them together"); a.add_argument("--titles", default="before|now"); q = a.parse_args()
W, H, FPS = 960, 720, 60; out = root / q.out; tmp = root / ".agents/before_after" / out.stem; tmp.mkdir(parents=True, exist_ok=True)
def film(which):
    more = ["--model", q.old_model, "--clips", q.old_clips] + (["--propA", q.old_tool] if q.old_tool else []) if which == "old" else []; f = tmp / f"{which}.{'jpg' if q.stills else 'mp4'}"; f.unlink(missing_ok=True)
    r = subprocess.run([PY, "dev/film_job.py", q.name, q.job, str(f), "--size", f"{W}x{H}", f"--views={q.whole};{q.close}", "--fov", "30", "--more", "4", *more, *(["--times", "0,1,2,3", "--cols", "4"] if q.stills else ["--secs", str(q.secs)])], cwd=root, capture_output=True, text=True); print((r.stdout + r.stderr).strip()[-300:], flush=True); return f
def late(f):
    c = cv2.VideoCapture(str(f)); first = c.read()[1].astype(int); return next((k for k in range(1, 14) if np.abs(c.read()[1].astype(int) - first).mean() > .4), 1) / FPS      # nobody is there before the model is loaded
made = {w: tmp / f"{w}.mp4" for w in ("old", "new")} if q.reuse else {w: film(w) for w in ((q.only,) if q.only else ("old", "new"))}
if q.stills or q.only: sys.exit()
def text(name, t): (tmp / name).write_text(t, encoding="utf-8"); return name
font = "fontfile='C\\:/Windows/Fonts/arial.ttf':fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8:fontsize=28"; ta, tb = q.titles.split("|"); g = []
for i, (w, t) in enumerate((("old", ta), ("new", tb))):
    s = late(made[w]); g.append(f"[{i}:v]split=2[p{i}][r{i}];[p{i}]trim={s}:{s + q.secs},setpts=PTS-STARTPTS,drawtext={font}:x=18:y=16:textfile={text(w + '.txt', t)}[a{i}];[r{i}]trim={s + q.secs}:{s + 2 * q.secs},setpts=PTS-STARTPTS[b{i}]")
g = ";".join(g) + ";[a0][a1]hstack[top];[b0][b1]hstack[low];[top][low]vstack,format=yuv420p[v]"; out.parent.mkdir(parents=True, exist_ok=True)
r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(made["old"]), "-i", str(made["new"]), "-filter_complex", g, "-map", "[v]", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(out)], cwd=tmp, capture_output=True, text=True); print(r.stderr[-300:] or f"{out}: {q.secs} s")

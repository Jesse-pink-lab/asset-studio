"""Prepares a film for a careful viewer: the film with its own time written in, and the same film ten times slower.
python dev/review_cut.py IN.mp4 OUTBASE [--slow 10] [--crop w:h:x:y]   ->  OUTBASE.mp4, OUTBASE_slow.mp4"""
import argparse, subprocess
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("src"); a.add_argument("out"); a.add_argument("--slow", type=float, default=10); a.add_argument("--crop"); q = a.parse_args(); Path(q.out).parent.mkdir(parents=True, exist_ok=True)
font = "fontfile='C\\:/Windows/Fonts/consola.ttf'"; stamp = f"drawtext={font}:text='%{{pts\\:flt}} s':x=12:y=12:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=6"; crop = f"crop={q.crop},scale=1280:-2," if q.crop else ""
for out, vf in ((q.out + ".mp4", f"{crop}{stamp}"), (q.out + "_slow.mp4", f"{crop}{stamp},setpts={q.slow}*PTS,fps=12")):
    Path(out).unlink(missing_ok=True); r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", q.src, "-an", "-vf", vf, "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out], capture_output=True, text=True); print(out, "ok" if r.returncode == 0 else r.stderr[-300:])

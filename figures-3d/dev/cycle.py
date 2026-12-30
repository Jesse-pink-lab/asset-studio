"""A stretch of a film as a sheet of evenly spaced frames: python dev/cycle.py FILM OUT.png FROM TO COUNT [COLUMNS] [CROP w:h:x:y] [WIDTH]"""
import subprocess, sys
from pathlib import Path
f, out, a, b, n = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); c = int(sys.argv[6]) if len(sys.argv) > 6 else 6; crop = sys.argv[7] if len(sys.argv) > 7 and ":" in sys.argv[7] else ""; w = int(sys.argv[8]) if len(sys.argv) > 8 else 330
Path(out).unlink(missing_ok=True); r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(a), "-t", str(b - a), "-i", f, "-vf", (f"crop={crop}," if crop else "") + f"fps={n / (b - a):.5f},drawtext=fontfile='C\\:/Windows/Fonts/consola.ttf':text='%{{pts\\:flt}}':x=6:y=6:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.4,scale={w}:-1,tile={c}x{-(-n // c)}", "-frames:v", "1", out], capture_output=True, text=True); print(out if r.returncode == 0 else r.stderr[-300:])

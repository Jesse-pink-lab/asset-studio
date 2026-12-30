"""Cuts the film of the worst moments out of the take that dev/live.ts made, at normal speed, each with what was measured under it.

    third_party/venv/Scripts/python.exe dev/live_film.py .agents/live/take.mp4 captures/live_worst.mp4
"""
import json, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]; take, out = sys.argv[1:3]; cuts = json.loads((root / ".agents/live/cuts.json").read_text()); SETTLE = 300 / 60
NAMES = dict(teller="storyteller", farmer2="man on the bridge road", farmer3="man on the meadow road", carter2="man over the bridge", dairywoman="woman over the bridge", shopper="shopper", baker="baker", monk="monk", miller="miller with a sack", driver="carter with the horse", farmer="mower going home", woman="sweeper")
def say(e):
    k = e["kind"]; n = NAMES.get(e["who"], e["who"])
    if k == "stopping": return f"{n}: stops from {e['speed']:.2f} m/s, the feet slide {e['slide']:.0f} cm"
    if k == "setting off": return f"{n}: sets off, the feet slide {e['slide']:.0f} cm"
    if k == "corner": return f"{n}: turns {e['angle']:.0f} degrees with {e['steps']} step{'s' if e['steps'] != 1 else ''}, at up to {e['peak']:.0f} degrees a second"
    if k == "turning on the spot": return f"{n}: turns {e['angle']:.0f} degrees on the spot, the feet turn along like on a turntable"
    if k == "pushed aside": return f"{n}: is pushed aside while {e['note']}, the feet slide {e['slide']:.0f} cm"
    deep = float(e["note"].split()[0]); return f"{n}: a standing foot is {abs(deep):.0f} cm {'under' if deep < 0 else 'above'} the ground"
esc = lambda s: s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "").replace(",", "\\,").replace("%", "\\%"); parts, labels = [], []
for i, c in enumerate(cuts):
    a, b = c["from"] + SETTLE, c["to"] + SETTLE; e = c["event"]; font = "fontfile='C\\:/Windows/Fonts/segoeui.ttf'"
    box = f"drawbox=x=0:y=ih-64:w=iw:h=64:color=black@0.55:t=fill,drawtext={font}:text='{esc(say(e))}':fontsize=27:fontcolor=white:x=24:y=h-46"
    # While the measured moment lasts a red bar runs over the picture.
    s0, s1 = e["t"][0] - c["from"], e["t"][1] - c["from"]; bar = f"drawbox=x=0:y=ih-70:w=iw:h=6:color=red:t=fill:enable='between(t,{s0:.2f},{s1:.2f})'"
    parts.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS,{box},{bar}[v{i}]"); labels.append(f"[v{i}]")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", take, "-filter_complex", ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(cuts)}:v=1[o]", "-map", "[o]", "-r", "60", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)
for c in cuts: print(f"{c['from']:7.1f} s  {say(c['event'])}")

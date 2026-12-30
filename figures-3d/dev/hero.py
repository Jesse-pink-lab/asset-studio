"""Old and new model of one villager side by side, in the village: python dev/hero.py OUT.mp4 [--stills] [--only old|new] [--reuse] [--titles "before|now"] [--hour H] [--at X Z HEADING]

--stills: for every shot three moments as one sheet instead of the film. Each model is recorded by itself, one after the other (dev/hero.ts)."""
import argparse, json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
root = Path(__file__).resolve().parent.parent; a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--old", default="assets/models/try/farmer3_old.glb"); a.add_argument("--new", default="assets/models/try/hero.glb"); a.add_argument("--stills", action="store_true"); a.add_argument("--only", choices=("old", "new")); a.add_argument("--reuse", action="store_true"); a.add_argument("--titles", default="before|now"); a.add_argument("--hour", type=float, default=16.0); a.add_argument("--open", type=float, default=1.22); a.add_argument("--at", type=float, nargs=3, default=(-40.3, 64.5, 155.6)); a.add_argument("--shots", help="only these, by number"); q = a.parse_args()
W, H, FPS, SETTLE = 960, 1080, 60, 300; TMP = root / ".agents/farmer3/film"; TMP.mkdir(parents=True, exist_ok=True)
S = lambda name, secs, clip, joint, up, ahead, aside, f, t, turn: {"name": name, "secs": secs, "clip": clip, "joint": joint, "up": up, "ahead": ahead, "aside": aside, "from": f, "to": t, "turn": turn}
SHOTS = [S("turn", 7.6, "stand", "hips", .03, 0, 0, [0, 4.7, .25, 27], [0, 4.7, .25, 27], [20, 380]),
         S("face", 4.4, "stand", "head", .085, .02, 0, [-24, 1.75, -.10, 19], [-4, 1.45, -.10, 19], [0, 0]),
         S("neck", 1.8, "stand", "neck", .045, 0, 0, [-150, 1.15, .14, 22], [-112, 1.10, .12, 22], [0, 0]),
         S("cuff", 1.8, "stand", "handR", .035, 0, 0, [-62, .80, .05, 20], [-34, .74, .04, 20], [0, 0]),
         S("belt", 1.8, "stand", "hips", .085, .12, -.02, [-26, 1.10, .04, 24], [12, 1.0, .02, 24], [0, 0]),
         S("walk", 10.0, "walk", "hips", .02, 0, 0, [12, 4.6, .15, 28], [-172, 4.6, .30, 28], [0, 0])]
if q.shots: SHOTS = [SHOTS[int(i)] for i in q.shots.split(",")]
total = sum(s["secs"] for s in SHOTS); speed = json.loads(str(np.load(root / "art/build/clips_hero/farmer3@walk.npz")["events"]))["speed"]
def film(which):
    f = TMP / f"{which}.mp4"
    if q.reuse: return f
    json.dump(dict(model=getattr(q, which), hour=q.hour, open=q.open, at=list(q.at[:2]), heading=float(np.radians(q.at[2])), speed=speed, shots=SHOTS), open(root / "dev/hero.json", "w")); f.unlink(missing_ok=True); r = subprocess.run(["sh", "dev/clay.sh", "run", "dev/hero.ts", "--headless", "--size", f"{W}x{H}", "--fixed-fps", str(FPS), "--wait-for-assets", "1", "--frames", str(SETTLE + int(total * FPS) + 4), "--capture-video", str(f)], cwd=root, capture_output=True, text=True); 
    if not f.exists() or "did not load" in r.stdout + r.stderr: print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Physics" not in l)[-1500:]); sys.exit(1)
    return f
which = [q.only] if q.only else ["old", "new"]; made = {w: film(w) for w in which}; out = root / q.out
if q.stills:
    rows = []
    for w in which:
        c = cv2.VideoCapture(str(made[w])); t = 0
        for s in SHOTS:
            for u in ((.02, .2, .4, .6, .8, .98) if s["name"] in ("turn", "walk") else (.05, .5, .95)): c.set(cv2.CAP_PROP_POS_FRAMES, SETTLE + int((t + u * s["secs"]) * FPS)); ok, im = c.read(); im = im if ok else np.zeros((H, W, 3), np.uint8); rows.append((w, s["name"], cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA)))
            t += s["secs"]
    for w in which: cells = [r[2] for r in rows if r[0] == w]; n = 6; cells += [np.zeros_like(cells[0])] * (-len(cells) % n); cv2.imwrite(str(out.with_name(out.stem + f"_{w}.jpg")), np.vstack([np.hstack(cells[i:i + n]) for i in range(0, len(cells), n)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("stills beside", out); sys.exit()
if q.only: print(made); sys.exit()
font = "fontfile='C\\:/Windows/Fonts/arial.ttf':fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=9:fontsize=30"; names = q.titles.split("|"); [(TMP / f"{w}.txt").write_text(n, encoding="utf-8") for w, n in zip(which, names)]; g = ";".join(f"[{i}:v]trim=start_frame={SETTLE}:end_frame={SETTLE + int(total * FPS)},setpts=PTS-STARTPTS" + (f",drawtext={font}:x=22:y=20:textfile={w}.txt" if names[i].strip() else "") + f"[v{i}]" for i, w in enumerate(which)) + ";[v0][v1]hstack,format=yuv420p[v]"
out.parent.mkdir(parents=True, exist_ok=True); r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(made["old"]), "-i", str(made["new"]), "-filter_complex", g, "-map", "[v]", "-r", str(FPS), "-c:v", "libx264", "-preset", "fast", "-crf", "18", str(out)], cwd=TMP, capture_output=True, text=True); print(r.stderr[-400:] or f"{out}: {total:.1f} s")

"""Everybody at work, one after the other, so that their movement can be judged without cuts: front and side next to each other, whole body, first at normal
speed (at least two rounds of the work), then slowed down to a quarter, plus a strip of key moments.

third_party/venv/Scripts/python.exe dev/people_video.py [NAME ...] [--out captures/people] [--join]      names as in the first column; --join only puts the finished parts together

captures/people/NN_NAME.mp4, captures/people/strips/NN_NAME.jpg and captures/people/all.mp4 (everybody, with a table of contents in all.txt)
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
root = Path(__file__).resolve().parent.parent; PY = sys.executable; CLAY = os.environ.get("CLAY", "clay")
# name, what is written on the film, figure@movement, stage set, rounds, front view, side view, slow part in seconds, key moments (none: spread evenly over a round)
# a view is: angle, distance, looks at x, y, z (metres, his feet are the middle, he faces z), how much higher the eye is
F, S = "10,4.25,0,.88,.1,.35", "90,4.25,0,.88,.1,.35"
WHO = [
    ("mower", "Mower", "farmer2@scythe", "scythe", 2, "10,5.78,0,.80,.3,.5", "90,5.78,0,.80,.3,.5", (0, 5.75), None),
    ("smith", "Smith", "smith@hammer", "hammer_real", 1, "20,4.25,.1,.95,.1,.35", "100,4.25,.1,.95,.1,.35", (4.4, 9.4), (.2, 1.5, 3.7, 6.0, 6.13, 6.5, 13.5, 27.4, 29.2, 31.8)),
    ("woodcutter", "Woodcutter", "carter@chop", "chop_real", 1, "40,5.27,0,.95,.5,.5", "90,5.27,0,.95,.5,.5", (.5, 5.0), (.5, .95, 1.6, 2.2, 3.0, 3.6, 4.0, 4.12, 4.3, 5.2)),
    ("gardener", "Gardener", "goodwife@hoe", "hoe", 2, "10,4.93,-.2,.80,.4,.45", "-90,4.93,-.2,.80,.4,.45", (0, 6.9), (.1, .3, .9, 1.4, 1.6, 2.9, 3.4, 3.8, 4.2, 5.6)),
    ("sweeper", "Woman sweeping", "woman@sweep", "sweep", 3, "25,3.5,0,.52,.25,.45", "-80,3.5,0,.52,.25,.45", (0, 4.2), None),
    ("washerwoman", "Washerwoman", "goodwife2@wash", "wash_real", 1, "10,3.91,0,.75,.2,.45", "90,3.91,0,.75,.2,.45", (0, 5.0), None),
    ("dairywoman", "Woman churning butter", "dairywoman@churn", "churn", 2, "10,3.91,0,.88,.1,.3", "90,3.91,0,.88,.1,.3", (0, 6.15), None),
    ("miller", "Miller carrying a sack", "miller@haul", "haul", 5, "10,4.25,0,.95,.0,.3", "-90,4.25,0,.95,.0,.3", (0, 3.2), None),
    ("baker", "Maid carrying bread", "maid@tray", "tray", 3, F, S, (0, 2.5), None),
    ("shopper", "Woman with a basket", "woman2@basket", "basket", 3, F, S, (0, 2.5), None),
    ("carter", "Carter leading a horse by a rope (horse not shown)", "carter@lead", "lead", 3, F, "-90,4.25,0,.88,.1,.35", (0, 2.4), None),
    ("scythe_home", "Farmer carrying his scythe home", "farmer@shoulder", "shoulder", 3, "10,5.44,0,.95,-.3,.35", "-90,5.44,0,.95,-.3,.35", (0, 2.2), None),
    ("monk", "Monk walking in prayer", "monk@pray", "pray", 3, F, S, (0, 2.1), None),
    ("walker_man", "Man walking", "carter2@walk", "walk", 3, F, S, (0, 2.6), None),
    ("walker_woman", "Woman walking", "dairywoman@walk", "walk", 3, F, S, (0, 2.4), None),
    ("well", "Maid winding up the bucket", "maid@crank", "crank", 2, "-20,4.08,0,.88,.2,.35", "90,4.08,0,.88,.2,.35", (0, 4.25), None),
    ("apples", "Maid choosing apples", "maid@browse", "browse", 2, "10,4.25,0,.88,.3,.6", "90,4.25,0,.88,.3,.35", (.6, 6.0), (.9, 1.3, 2.4, 3.2, 4.2, 4.8, 5.1, 5.5, 6.6, 7.4)),
    ("seller_old", "Market woman", "goodwife2@sell", "sell", 1, "10,4.25,0,.90,.3,.6", "90,4.25,0,.90,.3,.35", (2.0, 6.5), None),
    ("seller_young", "Young market woman counting money", "woman3@sell", "sell", 1, "10,4.25,0,.90,.3,.6", "90,4.25,0,.90,.3,.35", (3.0, 7.0), None),
    ("potter", "Potter at his stall", "potter@call", "call", 1, "10,4.25,0,.90,.3,.6", "90,4.25,0,.90,.3,.35", (3.0, 7.0), None),
    ("talker_1", "Man talking", "carter@talk", "talk", 1, F, S, (3.0, 7.0), None),
    ("talker_2", "Farmer talking", "farmer@talk", "talk", 1, F, S, (4.0, 8.0), None),
    ("talker_3", "Woman talking", "woman2@talk", "talk", 1, F, S, (3.0, 7.0), None),
    ("listener", "Old woman listening", "goodwife@gossip", "gossip", 1, F, S, (4.0, 8.0), None),
    ("storyteller", "Storyteller", "farmer2@tell", "tell_real", 1, "10,3.40,0,.66,.1,.35", "90,3.40,0,.66,.1,.35", (5.5, 10.0), None),
    ("drinker_1", "Man drinking", "carter2@drink", "drink", 1, "10,4.08,0,.72,.3,.75", "-90,4.08,0,.72,.3,.35", (1.5, 6.5), None),
    ("drinker_2", "Shepherd drinking", "farmer3@drink", "drink", 1, "10,4.08,0,.72,.3,.75", "-90,4.08,0,.72,.3,.35", (1.5, 6.5), None),
    ("lute_player", "Boy playing the lute", "boy@lute", "lute", 2, "10,2.80,0,.52,.1,.3", "90,2.80,0,.52,.1,.3", (0, 4.0), None),
    ("shepherd", "Shepherd resting on his crook", "farmer3@lean", "lean", 1, F, S, (1.0, 5.0), None),
    ("angler", "Angler on a jetty", "farmer@fish", "fish", 1, "10,3.91,0,.30,.2,.4", "90,3.91,0,.30,.2,.35", (.2, 4.2), None),
    ("dance", "Two children dancing", "girl2+boy2@ring", "", 2, "20,4.08,0,.70,0,.5", "110,4.08,0,.70,0,.5", (0, 4.95), None),
]
W, H, FPS = 960, 1080, 60
def secs_of(who, job): c = np.load(root / f"art/build/clips/{who.split('+')[0]}@{job}.npz"); return len(c["R"]) / float(c["fps"])
PAIR = __import__("threading").Lock()
def film(who, job, set_, secs, front, side, out, models=None, again=False):
    """One film: the front view for `secs` seconds, then the same seconds again from the side."""
    out.unlink(missing_ok=True)      # an old take must not pass for a new one that failed
    if "+" in who and not again: PAIR.acquire()
    if "+" in who:
        v = lambda q: (lambda a, d, x, y, z, r: [a, d, y, r])(*map(float, q.split(","))); (root / "dev/pair.json").write_text(json.dumps(dict(models=models or [f"assets/models/folk/{n}.glb" for n in who.split("+")], clip=job, secs=secs, fov=30, aspect=W / H, views=[v(front), v(side)])))
        r = subprocess.run([CLAY, "run", "dev/pair.ts", "--headless", "--size", f"{W}x{H}", "--fixed-fps", str(FPS), "--wait-for-assets", "1", "--frames", str(int(round(secs * FPS)) * 2 + 4), "--capture-video", str(out)], cwd=root, capture_output=True, text=True)
    else: r = subprocess.run([PY, "dev/film_job.py", who, job, str(out), "--secs", str(secs), "--size", f"{W}x{H}", f"--views={front};{side}", "--fov", "30", "--more", "4"] + (["--set", set_] if set_ else []) + (["--model", models[0]] if models else []), cwd=root, capture_output=True, text=True)
    if not out.exists() and not again: __import__("time").sleep(20); return film(who, job, set_, secs, front, side, out, models, True)      # short of memory? once more
    if "+" in who: PAIR.release()
    if not out.exists(): raise SystemExit((r.stdout + r.stderr)[-800:])
def make(k, row, out):
    key, title, clip, set_, rounds, front, side, slow, keys = row[:9]; more = row[9] if len(row) > 9 else {}; who, job = clip.split("@"); one = more.get("secs") or secs_of(who, job); secs = round(one * rounds * FPS) / FPS; name = f"{k:02d}_{key}"; raw = out / "raw" / f"{name}.mp4"; raw.parent.mkdir(parents=True, exist_ok=True); (out / "strips").mkdir(exist_ok=True)
    film(who, job, set_, secs, front, side, raw, more.get("models"))
    c = cv2.VideoCapture(str(raw)); first = c.read()[1].astype(int); late = next((k for k in range(1, 12) if np.abs(c.read()[1].astype(int) - first).mean() > .4), 1) / FPS      # nobody is there before the model is loaded
    for w, text in (("n", "normal speed"), ("s", "quarter speed")): (out / f"{name}_{w}.txt").write_text(f"{title}  |  {text}  |  second %{{eif:t:d}}.%{{eif:mod(t*100,100):d:2}}", encoding="utf-8")
    font = "fontfile='C\\:/Windows/Fonts/arial.ttf':fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"; label = lambda w: f"drawtext={font}:fontsize=30:x=18:y=16:textfile={name}_{w}.txt"; sides = f"drawtext={font}:fontsize=24:x=18:y={H - 46}:text='front',drawtext={font}:fontsize=24:x={W + 18}:y={H - 46}:text='side'"
    half = f"[0:v]split=2[p][q];[p]trim={late}:{late + secs},setpts=PTS-STARTPTS[a];[q]trim={late + secs}:{late + 2 * secs},setpts=PTS-STARTPTS[b];[a][b]hstack,{sides},split=2[n][s]"
    g = f"{half};[n]{label('n')}[n1];[s]trim={slow[0]}:{slow[1]},{label('s')},setpts=4*(PTS-STARTPTS),fps={FPS}[s1];[n1][s1]concat=n=2:v=1,format=yuv420p[v]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw.resolve()), "-filter_complex", g, "-map", "[v]", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", f"{name}.mp4"], cwd=out, check=True); [(out / f"{name}_{w}.txt").unlink() for w in "ns"]
    c = cv2.VideoCapture(str(raw)); n = int(secs * FPS); keys = keys or [one * q / 10 for q in range(10)]; rows = []
    for v in (0, 1):
        r = []
        for t in keys: c.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(round(t * FPS))) + v * n + int(round(late * FPS))); ok, im = c.read(); im = cv2.resize(im, (384, 432), interpolation=cv2.INTER_AREA); cv2.putText(im, f"{t:.2f} s", (6, 24), 0, .75, (0, 0, 0), 4); cv2.putText(im, f"{t:.2f} s", (6, 24), 0, .75, (0, 255, 255), 2); r.append(im)
        rows += [np.hstack(r[:5]), np.hstack(r[5:])]
    cv2.imwrite(str(out / "strips" / f"{name}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(f"{name}: a round lasts {one:.2f} s, {rounds} shown", flush=True)
def join(out):
    parts = sorted(out.glob("[0-9][0-9]_*.mp4")); (out / "parts.txt").write_text("".join(f"file '{p.name}'\n" for p in parts)); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "parts.txt", "-c", "copy", "all.mp4"], cwd=out, check=True); at, lines = 0.0, []
    for p in parts: c = cv2.VideoCapture(str(p)); d = c.get(7) / c.get(5); lines.append(f"{int(at // 60)}:{at % 60:04.1f}  {p.stem}"); at += d
    (out / "all.txt").write_text("\n".join(lines) + "\n"); (out / "parts.txt").unlink(); print(f"all.mp4: {len(parts)} people, {at / 60:.1f} minutes")
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("names", nargs="*"); a.add_argument("--out", default="captures/people"); a.add_argument("--join", action="store_true"); q = a.parse_args(); out = root / q.out; out.mkdir(parents=True, exist_ok=True)
    if not q.join:
        # Two at a time: each stage takes 1.7 GB, and film_job.py waits when there is no room for a second one. The longest first.
        from concurrent.futures import ThreadPoolExecutor
        todo = [(k, row) for k, row in enumerate(WHO, 1) if not q.names or row[0] in q.names]; todo.sort(key=lambda w: -secs_of(*w[1][2].split("@")) * w[1][4])
        with ThreadPoolExecutor(2) as ex: list(ex.map(lambda w: make(*w, out), todo))
    join(out)

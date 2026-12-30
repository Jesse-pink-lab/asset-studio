"""The villager next to the real person: same moment, same side, same size.

third_party/venv/Scripts/python.exe dev/beside.py NAME@JOB OUT.mp4 [--rounds 2] [--dressed] [--size 720x900] [--far 5.2]

Left the film the movement was read from, right the villager in the game, seen from where the film's camera stood. Without --dressed the villager is dressed
for this one movement in a folder of its own (assets/dev/try), so nothing in the village changes. Also writes OUT.png with moments of both side by side.
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np, cv2
root = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(root / "art/motion"), str(root / "art")]; PY = str(root / "third_party/venv/Scripts/python.exe")
a = argparse.ArgumentParser(); a.add_argument("clip"); a.add_argument("out"); a.add_argument("--rounds", type=int, default=2); a.add_argument("--dressed", action="store_true"); a.add_argument("--size", default="720x900"); a.add_argument("--far", type=float, default=5.2); a.add_argument("--side", type=float, default=0, help="look from this many degrees further round instead"); a.add_argument("--clips", default=str(root / "art/build/clips")); a.add_argument("--set"); a.add_argument("--at", default="0,0", help="look at this place instead of the villager's feet: x to the left, z ahead (metres)"); a.add_argument("--rough", action="store_true", help="without simulated clothes, for a quick look"); q = a.parse_args(); name, job = q.clip.split("@"); W, H = map(int, q.size.split("x")); clip = Path(q.clips) / f"{q.clip}.npz"
d = np.load(clip); secs = len(d["R"]) / float(d["fps"]); ev = json.loads(str(d["events"])); import jobs_real; F = jobs_real.FILMS[ev.get("film", job)]; film = np.load(root / f"art/build/dreams/{F['film']}.npz"); t0, t1 = F["at"]; cut = root / f"third_party/gemx/cuts/{F['film'][5:]}.mp4"
model = f"assets/models/folk/{name}.glb"
if not q.dressed:
    tmp = root / (".agents/rough" if q.rough else ".agents/try"); tmp.mkdir(parents=True, exist_ok=True); out = root / ("assets/dev/rough" if q.rough else "assets/dev/try"); out.mkdir(parents=True, exist_ok=True); glb = out / f"{name}.glb"; ready = (tmp / clip.name).exists() and glb.exists() and glb.stat().st_mtime > clip.stat().st_mtime
    if not ready: [f.unlink() for f in tmp.glob(f"{name}@*.npz")]; (tmp / clip.name).write_bytes(clip.read_bytes())
    (tmp / "cloth").mkdir(exist_ok=True); sims = [] if q.rough else [["art/motion/cloth.py", name, "--clips", str(tmp), "--out", str(tmp / "cloth")]]
    for c in () if ready else (*sims, ["art/dress.py", name, "--clips", str(tmp), "--out", str(out), "--cloth", str(tmp / "cloth")]):
        r = subprocess.run([PY, *c], cwd=root, capture_output=True, text=True, encoding="utf8", errors="replace")
        if r.returncode: raise SystemExit(r.stdout[-800:] + r.stderr[-1500:])
    model = f"assets/dev/{'rough' if q.rough else 'try'}/{name}.glb"
way = float(ev.get("way", 0)); look = film["cam"][int(t0 * 30):int(t1 * 30), :, 2].mean(0); az = np.degrees(np.arctan2(-look[0], -look[2]) - way) + q.side; rise = float(-look[1] / np.hypot(look[0], look[2])) * q.far; right = Path(q.out).with_suffix(".right.mp4")
ax, az_ = q.at.split(","); view = f"{az:.1f},{q.far},{ax},.92,{az_},{rise:.2f}"; r = subprocess.run([PY, "dev/film_job.py", name, job, str(right), "--model", model, "--secs", str(secs * q.rounds), "--size", q.size, f"--view={view}", "--fov", "27", "--clips", q.clips] + (["--set", q.set] if q.set else []), cwd=root, capture_output=True, text=True); print(r.stdout.strip()[-300:], r.stderr[-600:])
# The real person, followed by the picture, at the same pace.
box = film["box"]; i0, i1 = int(t0 * 30), min(int(t1 * 30), len(box) - 1); k = np.ones(31) / 31; cx = np.convolve(np.pad((box[:, 0] + box[:, 2]) / 2, 15, "edge"), k, "valid"); tall = np.median(box[i0:i1, 3] - box[i0:i1, 1]) * (1.12 if job != "hammer" else 1.0); base = np.convolve(np.pad(box[:, 3], 15, "edge"), k, "valid"); hh = tall * 1.22; ww = hh * W / H; cap = cv2.VideoCapture(str(cut)); frames = []; right_ = cv2.VideoCapture(str(right)); n = int(round(secs * q.rounds * 60)); w_ = cv2.VideoWriter(str(Path(q.out).with_suffix(".tmp.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W * 2 + 6, H)); fps = cap.get(cv2.CAP_PROP_FPS); real = []
cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
while cap.get(cv2.CAP_PROP_POS_MSEC) <= t1 * 1000 + 40:
    ok, im = cap.read()
    if not ok: break
    real.append(im)
tiles = []; marks = set(np.linspace(0, min(n, secs * 60) - 2, 10).astype(int) // 2)
for m in range(n // 2):
    t = (m / 30) % secs; t = float(np.interp(t, np.arange(len(ev["clock"])) * .1, ev["clock"])) if ev.get("clock") else t; src = real[min(int(t * fps), len(real) - 1)]; b = min(i0 + int(t * 30), len(cx) - 1); x0, y1 = cx[b] - ww / 2, base[b] + hh * .06; M = np.array([[W / ww, 0, -x0 * W / ww], [0, H / hh, -(y1 - hh) * H / hh]]); left = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_AREA if W < ww else cv2.INTER_CUBIC, borderValue=(20, 20, 20)); ok, im = right_.read(); ok2, im2 = right_.read()
    if not ok: break
    if not m: continue      # the very first picture is still empty
    f = np.hstack([left, np.full((H, 6, 3), 235, np.uint8), im]); w_.write(f)
    if m in marks: tiles.append(cv2.resize(f, (f.shape[1] // 3, f.shape[0] // 3), interpolation=cv2.INTER_AREA))
w_.release(); right_.release(); subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(Path(q.out).with_suffix(".tmp.mp4")), "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", q.out], check=True); Path(q.out).with_suffix(".tmp.mp4").unlink()
while len(tiles) % 5: tiles.append(tiles[0] * 0)
cv2.imwrite(str(Path(q.out).with_suffix(".png")), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])); print(f"{q.out}: {n / 60:.1f}s, camera {az:.0f} degrees round, {q.far} m away")

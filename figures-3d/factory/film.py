"""Films a made thing or animal in the game's light: python factory/film.py MODEL.glb OUT.mp4 --size W H D [--clips walk:6:0.6,graze:6]

A thing is shown once round in the afternoon, once from close by, and once at dusk. An animal shows each movement from the side and from the front.
"""
import argparse, atexit, json, os, subprocess, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[1]; CLAY = os.environ.get("CLAY", "clay")
def film(model, out, size, clips=(), man=True, sheet=None, px="1280x720", lift=0.0):
    one = lambda clip, secs, a, b, up, far, hour, look, pace=0.0, alone=False: dict(clip=clip, secs=secs, **{"from": a, "to": b}, up=up, far=far, hour=hour, look=look, pace=pace, alone=alone)
    calm = next((c for c in clips if c[0] in ("idle", "rest")), clips[0] if clips else None)      # the round is filmed while it stands still
    if clips: takes = [t for c, s, p in clips for t in (one(c, s, 90, 90, 6, 1.35, 15.5, 0.5, p), one(c, s, 24, 24, 8, 1.35, 15.5, 0.5, p))] + [one(calm[0], 5, 200, 560, 14, 1.2, 15.5, 0.5, 0.0, True)]
    else: takes = [one("", 7, 20, 380, 16, 1.6, 15.5, 0.5), one("", 4, 60, 10, 28, 0.85, 15.5, 0.6), one("", 3, -30, -60, 6, 1.1, 19.2, 0.5)]
    return shoot(model, out, size, takes, man, sheet, px, lift)
def shoot(model, out, size, takes, man=True, sheet=None, px="1280x720", lift=0.0):
    """Films a list of takes one after the other."""
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); LOCK = root / "dev/stage.lock"; t0 = time.time()
    while True:      # one film at a time
        try: os.close(os.open(LOCK, os.O_CREAT | os.O_EXCL)); break
        except FileExistsError:
            if time.time() - LOCK.stat().st_mtime > 240: LOCK.unlink(missing_ok=True)
            elif time.time() - t0 > 900: raise RuntimeError("the stage is busy")
            time.sleep(1)
    for t in takes: t.setdefault("alone", False)
    try:
        (root / "dev/yard.json").write_text(json.dumps(dict(model=str(model).replace("\\", "/"), size=[float(q) for q in size], man=bool(man), lift=float(lift), takes=takes))); n = int(sum(t["secs"] for t in takes) * 60); out.unlink(missing_ok=True)
        r = subprocess.run([CLAY, "run", "dev/yard.ts", "--headless", "--size", px, "--fixed-fps", "60", "--wait-for-assets", "1", "--frames", str(n), "--capture-video", str(out)], cwd=root, capture_output=True, text=True)
        if r.returncode: raise RuntimeError((r.stdout + r.stderr)[-700:])
    finally: LOCK.unlink(missing_ok=True)
    if sheet: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf", f"fps={12 / (n / 60):.4f},scale=640:-1,tile=4x3", "-frames:v", "1", "-update", "1", str(sheet)])
    return n / 60
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("model"); a.add_argument("out"); a.add_argument("--size", type=float, nargs=3, required=True); a.add_argument("--clips", default=""); a.add_argument("--sheet"); a.add_argument("--no-man", action="store_true"); q = a.parse_args(); print(film(q.model, q.out, q.size, [(c.split(":")[0], float(c.split(":")[1]), float((c.split(":") + ["0", "0"])[2])) for c in q.clips.split(",") if c], not q.no_man, q.sheet), "seconds")

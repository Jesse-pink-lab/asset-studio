"""People: one order becomes a villager with a face, a body, clothes that hang, and the movements everybody needs.

portrait   three-view photograph of a face that does not exist
head       Google GNM fitted to it, and its skin
figure     body of the ordered build, clothes cut round it and draped
clay       studio pictures of the dressed figure; photo: the same as photographs, front, back and sides
bake       the photographs on the figure
moves      the movements in "does", solved for this very body (a load, a tool or a trade of their own is ordered as a "movement")
cloth      the clothes simulated in every movement; dress puts all of it in one file and enters it in the game's list
"""
import json, re, shutil, sys
from pathlib import Path
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art"), str(root / "art/motion")]
ART = root / "art"
def orders():
    """Everybody who was ordered. art/cast.py, art/wardrobe.py and art/paint.py read this too."""
    out = {}
    for f in sorted((here / "orders").glob("*.json")):
        o = json.loads(f.read_text(encoding="utf-8"))
        if o.get("kind") == "person": out[f.stem] = o
    return out
def _sh(): import make; return make.sh, make.PY
def portrait(job):
    sh, PY = _sh(); p = job.dir / "portrait.txt"; p.write_text((ART / "prompts/_head.txt").read_text(encoding="utf-8").strip() + " " + job.order["face"] + "\n", encoding="utf-8"); sh([PY, "art/astra.py", f"head_{job.name}", p], timeout=1200); shutil.copyfile(ART / f"refs/head_{job.name}.png", job.dir / "picture.png"); return dict(source="ChatGPT 6.3 Astra")
def heads(jobs):
    """All waiting portraits in one go: the detectors are large and slow to load."""
    sh, PY = _sh(); names = [j.name for j in jobs]; say = sh([PY, "art/fit_heads.py", *names], timeout=7200); sh([PY, "art/skinmap.py", *names], timeout=1800)
    for j in jobs: m = re.search(rf"{j.name}: landmark error \[([^\]]+)\]", say); j._err = [float(q) for q in m.group(1).split()] if m else []
def head(job): return dict(landmarks_off_px=getattr(job, "_err", []))
def figure(job):
    sh, PY = _sh(); sh([PY, "art/body.py", job.name], timeout=1800); say = sh([PY, "art/outfit.py", job.name], timeout=3600); return dict(parts=next((q for q in say.splitlines() if q.startswith(job.name + ":")), "")[-160:])
def clay(job): sh, PY = _sh(); sh([PY, "art/paint.py", "sheets", job.name], timeout=1800); return {}
def photo(job):
    sh, PY = _sh(); import hashlib
    for v, need in (("front", ("front",)), ("back", ("back", "front")), ("sides", ("sides", "front"))):      # only what was made from other pictures is asked for again
        r = ART / f"refs/dress_{job.name}_{v}.png"; k = job.dir / f"photo_{v}.key"; key = hashlib.md5(b"".join((ART / f"studio/{job.name}_{q}.png").read_bytes() for q in need) + (ART / f"prompts/dress_{job.name}_{v}.txt").read_bytes()).hexdigest()
        if r.exists() and not (k.exists() and k.read_text() == key): r.unlink()
        k.write_text(key)
    say = sh([PY, "art/paint.py", "paint", job.name], timeout=3600)
    for v in ("front", "back", "sides"):
        if not (ART / f"refs/dress_{job.name}_{v}.png").exists(): raise RuntimeError("Astra gave no picture: " + say[-300:])
    return dict(paint="ChatGPT 6.3 Astra")
def bake(job):
    sh, PY = _sh(); say = sh([PY, "art/bake.py", job.name], timeout=3600).strip().splitlines()[-1]; m = re.search(r"(\d+) \+ (\d+) triangles, (\d+)% of the cloth photographed, match \[([^\]]+)\]", say); return dict(triangles=int(m[1]) + int(m[2]), seen=int(m[3]) / 100, match=[float(q) for q in m[4].split(",")]) if m else dict(said=say[-200:])
def moves(job):
    """Solved one after the other; what exists already for this body is kept."""
    sh, PY = _sh(); done = {}
    for d in job.order.get("does", ["walk", "rest", "chat"]): say = sh([PY, "art/motion/perform.py", f"{job.name}@{d}"], timeout=3000); done[d] = next((q for q in say.splitlines() if "@" in q), "")[-60:]
    return dict(moves=done)
def cloth(job): sh, PY = _sh(); say = sh([PY, "art/motion/cloth.py", job.name], timeout=7200); m = re.search(r"in (\d+) shapes, 99% of points within ([\d.]+) mm", say); return dict(cloth_shapes=int(m[1]), cloth_off_mm=float(m[2])) if m else {}
def dress(job):
    sh, PY = _sh(); sh([PY, "art/dress.py", job.name], timeout=1800); sh([PY, "dev/moves.py"], timeout=600); enter(); p = root / f"assets/models/folk/{job.name}.glb"; return dict(model=f"assets/models/folk/{job.name}.glb", megabytes=round(p.stat().st_size / 1e6, 1))
def enter():
    """src/life/newfolk.ts: the ordered people, for src/life/folk.ts."""
    have = [n for n in orders() if (root / f"assets/models/folk/{n}.glb").exists()]; (root / "src/life/newfolk.ts").write_text('// Written by factory/people.py from the orders in factory/orders. Do not edit.\nimport { assets } from "clay";\n\nexport const newfolk: Record<string, ReturnType<typeof assets.gltf>> = {\n' + "".join(f'    {json.dumps(n)}: assets.gltf("assets/models/folk/{n}.glb"),\n' for n in have) + "};\n", encoding="utf-8")
def film(job):
    import film as f
    tall = job.order["height"]; clips = [q.stem.split("@")[1] for q in (ART / "build/clips").glob(f"{job.name}@*.npz")]; pace = 0.0
    if "walk" in clips: import numpy as np; pace = float(json.loads(str(np.load(ART / f"build/clips/{job.name}@walk.npz")["events"])).get("speed", 0.0))
    one = lambda clip, secs, a, b, up, far, look, p=0.0: dict(clip=clip, secs=secs, **{"from": a, "to": b}, up=up, far=far, hour=15.5, look=look, pace=p); takes = [one("rest" if "rest" in clips else clips[0], 7, 20, 380, 4, 1.25, 0.5), one("rest" if "rest" in clips else clips[0], 5, 35, -25, 2, 0.30, 0.90)] + ([one("walk", 4, 90, 90, 4, 1.35, 0.5, pace), one("walk", 4, 20, 20, 4, 1.35, 0.5, pace)] if "walk" in clips else []) + ([one("chat", 5, 30, 10, 4, 0.75, 0.75)] if "chat" in clips else []); s = f.shoot(f"assets/models/folk/{job.name}.glb", job.dir / "film.mp4", [0.6, tall, 0.45], takes, False, job.dir / "film.png"); return dict(film=round(s, 1))
def checks(job, rule):
    import subprocess
    e, b, c = job.fact("head", "landmarks_off_px", []), job.fact("bake"), job.fact("cloth"); out = [rule("face fits the portrait", e and max(e) < 9, e, "under 9 px in every view", "a face that looked like somebody else"), rule("clothes seen by a camera", b.get("seen", 0) >= 0.62, b.get("seen"), "0.62 or more", "smeared cloth"), rule("paint sits on the figure", min(b.get("match", [0])) >= 0.94, b.get("match"), "0.94 or more", "colour that ran over the edge"), rule("cloth follows its simulation", c.get("cloth_off_mm", 99) <= 32, c.get("cloth_off_mm"), "32 mm or less", "thighs that showed through the tunic")]
    for d in job.order.get("does", []):
        # Compared with the real person it was read from: real people shift their feet and roll them off, which an older rule called sliding.
        r = subprocess.run([sys.executable, "art/motion/alive.py", f"{job.name}@{d}"], cwd=root, capture_output=True, text=True, encoding="utf8", errors="replace"); t = (r.stdout + r.stderr).strip(); out.append(rule(f"{d}: moves like the recording", r.returncode == 0, "as the real person" if r.returncode == 0 else t.splitlines()[-2][-120:] if len(t.splitlines()) > 1 else t[-120:], "hips, trunk, head and feet do as much as theirs", "villagers who looked dead"))
        r = subprocess.run([sys.executable, "dev/feet.py", f"{job.name}@{d}"], cwd=root, capture_output=True, text=True, encoding="utf8", errors="replace"); t = (r.stdout + r.stderr).strip(); out.append(rule(f"{d}: soles flat, loop closed", r.returncode == 0, "yes" if r.returncode == 0 else t.splitlines()[0][24:160] if t else "no answer", "yes", "a man standing on the edge of his foot, a head that jerked at the end of the loop"))
    return out
def STEPS(Step):
    return [Step("portrait", portrait, ("face",), lanes=3), Step("head", head, (), batch=heads), Step("figure", figure, ("height", "shape", "cut", "main", "steps", "eyes", "hands", "head")), Step("clay", clay), Step("photo", photo, ("what",), lanes=2), Step("bake", bake, ("soot",)), Step("moves", moves, ("does",)), Step("cloth", cloth), Step("dress", dress)]

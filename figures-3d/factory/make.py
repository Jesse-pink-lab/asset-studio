"""The front door of the asset factory.

third_party/venv/Scripts/python.exe factory/make.py NAME ...            makes what factory/orders/NAME.json asks for
                                                    --all                everything that is missing or whose order changed
                                                    --status             what stands where
                                                    NAME --from STEP     does this step and all after it again
                                                    NAME --brief         writes the question for the reviewer
                                                    NAME --until STEP    stops after a step, to have a look

An order is a few lines of JSON; factory/README.md explains them. Every step remembers what it was made from, so a changed order only redoes
what depends on the change. Pictures and paint are ordered three at a time, solids are made one after the other on the graphics card.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art"), str(root / "art/motion")]
PY = str(root / "third_party/venv/Scripts/python.exe"); PY3D = str(root / "third_party/shape3d/.venv/Scripts/python.exe"); ORDERS, OUT = here / "orders", here / "out"
def sh(cmd, **k):
    r = subprocess.run([str(c) for c in cmd], cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", **k)
    if r.returncode: raise RuntimeError((r.stdout + r.stderr).strip()[-900:])
    return r.stdout + r.stderr

class Job:
    """One order on its way through the stations."""
    def __init__(self, name):
        f = ORDERS / f"{name}.json"
        if not f.exists(): raise SystemExit(f"no order {f}")
        self.name, self.order = name, json.loads(f.read_text(encoding="utf-8")); self.kind = self.order["kind"]; self.dir = OUT / name; self.dir.mkdir(parents=True, exist_ok=True); self.file = self.dir / "ledger.json"; self.led = json.loads(self.file.read_text()) if self.file.exists() else {}
    def keep(self): self.file.write_text(json.dumps(self.led, indent=1))
    def fact(self, step, key=None, default=None): f = self.led.get(step, {}).get("facts", {}); return f if key is None else f.get(key, default)
    def facts(self): return {k: v for s in self.led.values() for k, v in s.get("facts", {}).items()}
class Step:
    """`uses`: the lines of the order it depends on; `also`: newer ones, which only count where they are given, so that old work stays valid. `v` goes up when the station itself changes enough to redo old work."""
    def __init__(self, name, fn, uses=(), v=1, lanes=1, batch=None, also=()): self.name, self.fn, self.uses, self.v, self.lanes, self.batch, self.also = name, fn, uses, v, lanes, batch, also
    def key(self, job, before): return hashlib.md5(json.dumps([self.name, self.v, before, {**{u: job.order.get(u) for u in self.uses}, **{u: job.order[u] for u in self.also if u in job.order}}], sort_keys=True).encode()).hexdigest()[:12]

# ---- Stations every kind shares -----------------------------------------------------------------------------------------------------
def picture(job):
    """The reference photograph."""
    o, out = job.order, job.dir / "picture.png"
    if o.get("picture"): shutil.copyfile(root / o["picture"], out); return dict(source=o["picture"])
    if "model" in o or "parts" in o:      # the photographer gets to see the shape
        import numpy as np, skin
        from studio import Cam, clay as grey
        from PIL import Image
        V, F, N = skin.given(o); az, el = o.get("seen_from", [35, 20]); Image.fromarray(grey(Cam(az, el, 1024, 1024, V), V, F, N, skin.shade(V, N, F, 32), bg=235)[0]).save(job.dir / "shape.png")
        p = job.dir / "picture.txt"; p.write_text(f"Repaint the attached grey 3D render as a photograph of the real thing it stands for. Keep outline, size, position and every edge exactly as in the render. Plain flat very light grey background, no ground, no shadow, no hands, no text. Soft even studio light, sharp focus everywhere. Photographic realism: real European handwork of about the year 1340 with honest signs of use.\nThe object: {o['what']}\n", encoding="utf-8"); say = sh([PY, "art/astra.py", f"make_{job.name}", p, job.dir / "shape.png"], timeout=1200); (root / f"art/refs/make_{job.name}.png").replace(out); return dict(source="ChatGPT 6.3 Astra, over our own shape")
    text = (root / f"art/prompts/_{job.kind}.txt").read_text(encoding="utf-8").strip() + " " + o["what"] + "\n" + (o.get("picture_note", "") + "\n" if o.get("picture_note") else ""); p = job.dir / "picture.txt"; p.write_text(text, encoding="utf-8"); say = sh([PY, "art/astra.py", f"make_{job.name}", p], timeout=1200); (root / f"art/refs/make_{job.name}.png").replace(out); return dict(source="ChatGPT 6.3 Astra", said=say.strip()[-60:])
def solids(jobs):
    """All waiting photographs become closed solids, with the network loaded once; the best of a few attempts is kept."""
    jobs = [j for j in jobs if "model" not in j.order and "parts" not in j.order]
    if not jobs: return
    # The graphics card has room for one such network at a time; other factory runs wait here.
    ask_ = ["powershell", "-NoProfile", "-Command", "@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*factory/shape.py*' }).Count"]
    while int((subprocess.run(ask_, capture_output=True, text=True).stdout.strip() or "0")) > 0: time.sleep(15)
    [(j.dir / "solid.npz").unlink(missing_ok=True) for j in jobs]; print(sh([PY3D, "factory/shape.py", *[f"{j.dir / 'picture.png'}={j.dir / 'solid.npz'}={j.order.get('seeds', 2)}" for j in jobs]], timeout=20000).split("network ready")[-1], flush=True)
def solid(job):
    import numpy as np
    if "model" in job.order: return dict(outline=None, given=job.order["model"])
    if "parts" in job.order:
        import kit
        bad, facts = kit.look_over(job.order)
        if bad: raise RuntimeError("the parts do not fit: " + "; ".join(bad))
        return dict(outline=None, built=len(job.order["parts"]), **facts)
    d = np.load(job.dir / "solid.npz"); return dict(outline=round(float(d["fit"]), 3), seed=int(d["seed"]), az=int(d["az"]), el=int(d["el"]))
def matter(job):
    from matter import MATTER
    return MATTER[job.order.get("matter", "fur" if job.kind == "animal" else "oak")]
def settle(job):
    """Upright, clean, at its real size."""
    import numpy as np, skin
    if "model" in job.order or "parts" in job.order:      # a shape of our own keeps its measures and its origin, so that hands still fit it
        more = {}
        if "parts" in job.order: import kit; V, F, N, part, of = kit.build(job.order); names = sorted(set(of)); more = dict(of=np.searchsorted(names, of).astype(np.int16), names=np.array(names), part=part.astype(np.int16))
        else: V, F, N = skin.given(job.order)
        ao = skin.shade(V, N, F, 32); ao = skin.unbury(V, F, ao) if more else ao; np.savez_compressed(job.dir / "thing.npz", V=V.astype(np.float32), F=F.astype(np.int32), N=N.astype(np.float32), ao=ao.astype(np.float32), **more); return dict(size=[round(float(q), 3) for q in np.ptp(V, 0)], warts=0, litres=round(skin.volume(V, F) * 1000, 2), open_edges=0)
    d = np.load(job.dir / "solid.npz"); V, F = d["V"], d["F"].astype(np.int64); F = F if skin.volume(V.astype(float), F) > 0 else F[:, ::-1]; o = {"smooth": matter(job)["smooth"], **job.order}; V, F = skin.settle(V, F, o); V, F = skin.slim(V, F, 260000); vol = skin.volume(V, F); e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); _, c = np.unique(e, axis=0, return_counts=True); N = skin.vnorm(V, F); ao = skin.shade(V, N, F, 32); np.savez_compressed(job.dir / "thing.npz", V=V.astype(np.float32), F=F.astype(np.int32), N=N.astype(np.float32), ao=ao.astype(np.float32)); return dict(size=[round(float(q), 3) for q in np.ptp(V, 0)], **{k: o[k] for k in ("agrees", "turned", "handle") if k in o}, warts=int(o.get("pressed", 0)), litres=round(vol * 1000, 2), open_edges=int((c == 1).sum()))
def thing(job): import numpy as np; d = np.load(job.dir / "thing.npz"); return d["V"].astype(np.float64), d["F"].astype(np.int64), d["N"].astype(np.float64), d["ao"].astype(np.float64)
def clay(job):
    """Grey clay pictures from six sides."""
    import skin
    [f.unlink() for f in job.dir.glob("clay_*.png")]; n = skin.sheets(*thing(job), job.order, job.dir); return dict(sheets=[[a, b, bool(w)] for a, b, w in n])
def photo(job):
    """The clay pictures come back as photographs."""
    import skin
    if not skin.ask(job.name, job.order, job.dir, job.fact("clay", "sheets"), job.order.get("call_it", job.kind)): raise RuntimeError("Astra gave no picture")
    return dict(paint="ChatGPT 6.3 Astra")

# ---- Objects ------------------------------------------------------------------------------------------------------------------------------
def bake(job):
    import skin
    V, F, N, ao = thing(job); mesh, pics, st = skin.bake(V, F, N, ao, job.order, job.dir, matter(job)); p = root / f"assets/models/things/{job.name}.glb"; skin.save(p, {"made_" + job.name: mesh}, pics, job.dir); import cap; cap.close(p) if "model" in job.order else None; base = pics["base"]; return dict(triangles=len(mesh["F"]), texture=st["size"], seen=round(st["seen"], 3), match={k: v["after"] for k, v in st["match"].items()}, bright=round(float(base.mean()), 3), megabytes=round(p.stat().st_size / 1e6, 2), model=str(p.relative_to(root)).replace("\\", "/"))
def body(job):
    """Weight, balance, collision shape."""
    import life
    V, F, N, ao = thing(job)
    if "model" in job.order or "like" in job.order:      # held in a hand, never loose: its box is enough
        m, lo, hi = matter(job), V.min(0), V.max(0); return dict(weight=job.order.get("weight", 1), at=[0, 0, 0], full=1e9, floats=False, breaks=0, grip=m["grip"], bounce=m["bounce"], sound=m["sound"], shape=dict(kind="box", at=[round(float(q), 4) for q in (lo + hi) / 2], half=[round(float(q), 4) for q in (hi - lo) / 2]))
    r = life.body(V, F, job.order, matter(job), job.dir)
    if "parts" in job.order: import kit; r["full"] = round(kit.weigh(job.order), 3)
    return r
def enter(job):
    """Writes src/life/made.ts, the list the game reads."""
    # Only what the village names is loaded: everything listed counts against the engine's 2 GB (dev/budget.py).
    code = "\n".join(p.read_text(encoding="utf-8") for p in (root / "src").rglob("*.ts") if p.name != "made.ts"); lines = []
    for f in sorted(ORDERS.glob("*.json")):
        if f'"{f.stem}"' not in code and not f.stem.startswith("held_") and f"made.{f.stem}" not in code: continue
        j = Job(f.stem)
        if j.kind != "object" or not j.fact("body") or not (root / f"assets/models/things/{f.stem}.glb").exists(): continue
        b, s = j.fact("body"), j.fact("settle"); sh_ = b["shape"]; num = lambda a: "[" + ", ".join(f"{q:g}" for q in a) + "]"; lines.append(f'    {json.dumps(f.stem)}: {{ model: assets.gltf("assets/models/things/{f.stem}.glb"), size: {num(s["size"])}, weight: {b["weight"]:g}, shape: "{sh_["kind"]}", at: {num(sh_.get("at", [0, 0, 0]))}, half: {num(sh_.get("half", [0, 0, 0]))}, pieces: [{", ".join(num(p) for p in sh_.get("points", []))}], share: {num(sh_.get("share", [1 / max(1, len(sh_.get("points", []))) for _ in sh_.get("points", [])]))}, floats: {str(b["floats"]).lower()}, breaks: {b["breaks"]}, grip: {b["grip"]}, bounce: {b["bounce"]}, sound: "{b["sound"]}" }},')
    (root / "src/life/made.ts").write_text('// Written by factory/make.py from the orders in factory/orders. Do not edit.\nimport { assets } from "clay";\n\n/** Things the factory made: picture, real size in metres, weight in kilograms, and how each behaves when it is pushed, dropped or thrown. */\nexport type Made = { model: ReturnType<typeof assets.gltf>; size: number[]; weight: number; shape: string; at: number[]; half: number[]; pieces: number[][]; share: number[]; floats: boolean; breaks: number; grip: number; bounce: number; sound: string };\nexport const made: Record<string, Made> = {\n' + "\n".join(lines) + "\n};\n", encoding="utf-8"); return dict(listed=len(lines))
def check(job):
    import checks
    r = checks.run(job); bad = [c for c in r if not c["ok"]]
    for c in r: print(f"   {'ok  ' if c['ok'] else 'FAIL'} {c['name']}: {c['value']} (wanted {c['want']})")
    return dict(checks=r, failed=len(bad))
def film(job):
    import film as f
    clips = [tuple(c) for c in job.fact("gait", "clips", [])] if job.kind == "animal" else (); m = job.fact("bake", "model") if job.kind == "object" else job.fact("gait", "model"); s = f.film(m, job.dir / "film.mp4", job.fact("settle", "size"), clips, True, job.dir / "film.png", lift=-float(thing(job)[0][:, 1].min()) if "model" in job.order or "like" in job.order else 0.0); return dict(film=round(s, 1))

# ---- Movements: a job somebody does --------------------------------------------------------------------------------------------------------
def solve(job): o = job.order; say = sh([PY, "art/motion/perform.py", f"{o['who']}@{o['job']}"], timeout=3000); return dict(solver=say.strip().splitlines()[-1][:300])
def cloth(job): return dict(cloth=sh([PY, "art/motion/cloth.py", job.order["who"]], timeout=6000).strip().splitlines()[-2][:200])
def dress(job): return dict(model=f"assets/models/folk/{job.order['who']}.glb", dressed=sh([PY, "art/dress.py", job.order["who"]]).strip()[:200])
def act(job): o = job.order; sh([PY, "dev/film_job.py", o["who"], o["job"], job.dir / "film.mp4", "--sheet", job.dir / "film.png", *(["--set", o["set"]] if o.get("set") else [])], timeout=3000); return dict(film=1)

SHARED = [Step("picture", picture, ("what", "picture", "picture_note"), lanes=3, also=("model", "without", "seen_from", "parts")), Step("solid", solid, ("seeds",), batch=solids, also=("parts",)), Step("settle", settle, ("height", "width", "depth", "longest", "turn", "stands", "lean", "smooth", "warts", "specks", "matter", "axis"), also=("box", "model", "without", "like", "dense")), Step("clay", clay, ("fine", "no_below"), also=("hollow", "look_in")), Step("photo", photo, ("what", "call_it"), lanes=3)]
KINDS = {
    "object": SHARED + [Step("bake", bake, ("triangles", "texture", "dots", "matter"), also=("grade",)), Step("body", body, ("weight", "shape", "pieces", "matter")), Step("enter", enter), Step("check", check, ("expect",)), Step("film", film)],
    "movement": [Step("solve", solve, ("who", "job")), Step("cloth", cloth), Step("dress", dress), Step("check", check, ("expect",)), Step("film", act, ("set",))],
}
try:
    import animals; KINDS["animal"] = SHARED + animals.STEPS(Step) + [Step("check", check, ("expect",)), Step("film", film)]
except ImportError: pass
try:
    import people; KINDS["person"] = people.STEPS(Step) + [Step("check", check, ("expect",)), Step("film", people.film)]
except ImportError: pass

HEAVY = threading.Semaphore(1)      # this PC does one heavy thing at a time; waiting for pictures costs nothing
def run(names, first=None, until=None):
    """Up to the solids everybody walks in step, because the network that makes them is loaded once for all. After that each asset goes on by itself."""
    jobs = [Job(n) for n in names]; dead = set(); gates = {s.name: threading.Semaphore(s.lanes) for j in jobs for s in KINDS[j.kind]}; redo = set()
    def stale(j, i):
        steps = KINDS[j.kind]; s = steps[i]; k = s.key(j, j.led.get(steps[i - 1].name, {}).get("key", "") if i else "")
        if s.name == first: redo.add(j.name)
        return s, k, j.led.get(s.name, {}).get("key") != k or j.name in redo
    def do(j, s, k):
        with gates[s.name]:
            with (HEAVY if s.lanes == 1 else gates.setdefault("-", threading.Semaphore(99))):
                t = time.time()
                try: f = s.fn(j) or {}; j.led[s.name] = dict(key=k, facts=f, secs=round(time.time() - t, 1), when=time.strftime("%Y-%m-%d %H:%M")); j.keep(); print(f"{j.name}: {s.name} {time.time() - t:.0f}s {json.dumps({q: v for q, v in f.items() if q not in ('checks', 'shape', 'said')})[:260]}", flush=True); return True
                except Exception as e: dead.add(j.name); print(f"{j.name}: {s.name} STOPPED: {e}\n{traceback.format_exc()[-600:]}", flush=True); return False
    last = max([i for j in jobs for i, s in enumerate(KINDS[j.kind]) if s.batch] or [-1])
    for i in range(last + 1):
        todo = [(j, *stale(j, i)) for j in jobs if i < len(KINDS[j.kind]) and j.name not in dead]; todo = [(j, s, k) for j, s, k, old in todo if old]
        for b in {s.batch for _, s, _ in todo if s.batch}: b([j for j, s, _ in todo if s.batch is b])
        with ThreadPoolExecutor(8) as ex: list(ex.map(lambda a: do(*a), todo))
        if until and any(i < len(KINDS[j.kind]) and KINDS[j.kind][i].name == until for j in jobs): return not dead
    def walk(j):
        for i in range(last + 1, len(KINDS[j.kind])):
            s, k, old = stale(j, i)
            if old and not do(j, s, k): return
            if s.name == until: return
    with ThreadPoolExecutor(max(len(jobs), 1)) as ex: list(ex.map(walk, [j for j in jobs if j.name not in dead]))
    return not dead
def status():
    print(f"{'name':16}{'kind':10}{'stands at':10}{'checks':10}{'mark':6}")
    for f in sorted(ORDERS.glob("*.json")):
        j = Job(f.stem); steps = KINDS.get(j.kind, []); at = "-"
        for s in steps:
            if s.name in j.led: at = s.name
        c = j.fact("check", "checks", []); m = j.dir / "marks.json"; mark = json.loads(m.read_text(encoding="utf-8")).get("overall", "?") if m.exists() else "-"; print(f"{j.name:16}{j.kind:10}{at:10}{(str(sum(q['ok'] for q in c)) + '/' + str(len(c))) if c else '-':10}{mark}")
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("names", nargs="*"); a.add_argument("--all", action="store_true"); a.add_argument("--status", action="store_true"); a.add_argument("--brief", action="store_true"); a.add_argument("--from", dest="first"); a.add_argument("--until"); q = a.parse_args(); os.chdir(root); names = q.names or ([f.stem for f in sorted(ORDERS.glob("*.json"))] if q.all else [])
    if q.status: status()
    elif q.brief: import review; print(review.brief(names))
    elif names: sys.exit(0 if run(names, q.first, q.until) else 1)
    else: a.print_help()

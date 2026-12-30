"""Downloads the scans of Poly Haven (CC0) that the harbour is made of -> third_party/polyhaven, polyhaven_models, polyhaven_sky. Checks the size and md5 that the site gives. usage: python crew/fetch_scans.py; then scenery.py and scans.py"""
import json, hashlib, sys, urllib.request, concurrent.futures as cf
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "third_party"; L = R / "polyhaven_look"; L.mkdir(exist_ok=True); T = R / "polyhaven"; M = R / "polyhaven_models"; H = R / "polyhaven_sky"; UA = {"User-Agent": "Mozilla/5.0 (asset fetch)"}
op = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=300).read()
def info(n):
    j = L / f"{n}.json"
    if not j.exists(): j.write_bytes(op(f"https://api.polyhaven.com/files/{n}"))
    return json.loads(j.read_text(encoding="utf-8"))
def put(f, d):
    if f.exists() and f.stat().st_size == d["size"]: return 0
    b = op(d["url"]); assert len(b) == d["size"] and hashlib.md5(b).hexdigest() == d["md5"], d["url"]; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(b); return len(b)
jobs = []
for n, res in {"brown_planks_03": "4k", "wood_planks_grey": "2k", "rough_wood": "2k", "medieval_blocks_03": "4k", "rock_tile_floor": "2k", "medieval_red_brick": "2k", "rusty_metal_02": "1k", "rust_coarse_01": "1k", "corrugated_iron": "1k"}.items():
    d = info(n)
    for k, o in (("Diffuse", "diff"), ("nor_gl", "nor"), ("arm", "arm"), ("Displacement", "disp")):
        if k in d and res in d[k]: jobs.append((T / n / f"{o}_{res}.jpg", d[k][res]["jpg"]))
for n in "ocean_buoy lateral_sea_marker lifebuoy old_tyre plastic_crate_02 wooden_crate_01 Barrel_02 barrel_03 hand_truck metal_jerrycan utility_box_02".split():
    g = info(n)["gltf"]["1k"]["gltf"]; jobs.append((M / n / f"{n}.gltf", g)); jobs += [(M / n / p, d) for p, d in g["include"].items()]
s = info("scythian_tombs_puresky")["hdri"]; jobs.append((H / "scythian_tombs_puresky_8k.hdr", s["8k"]["hdr"]))
with cf.ThreadPoolExecutor(6) as p: got = list(p.map(lambda a: put(*a), jobs))
print(len(jobs), "files,", round(sum(got) / 1e6, 1), "MB new")

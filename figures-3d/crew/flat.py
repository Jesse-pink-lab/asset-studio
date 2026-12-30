"""Flat views for the painter and back again. usage: flat.py shoot SET | views.py paint SET
A SET is a line in SETS: model file, and for every view its direction, middle, pixels per metre and size."""
import sys, json, subprocess; from pathlib import Path
here = Path(__file__).resolve().parent
SETS = dict(head=dict(man=["skin", "eyes"], prompt=["rp_head2"], refs=["refs/sharp_face_front.png", "refs/sharp_face_portrait.png", "refs/sharp_face_side.png"], views=dict(
    front=dict(az=0, el=0, at=[0, 1.690, .03], ppm=3700, w=1024, h=1536), right45=dict(az=-50, el=0, at=[0, 1.690, .035], ppm=3700, w=1024, h=1536), right=dict(az=-90, el=0, at=[0, 1.690, .035], ppm=3700, w=1024, h=1536), back=dict(az=180, el=8, at=[0, 1.690, .03], ppm=3700, w=1024, h=1536), top=dict(az=0, el=78, at=[0, 1.72, .035], ppm=3700, w=1024, h=1536))))
if __name__ == "__main__":
    what, name = sys.argv[1:3]; S = SETS[name]; only = sys.argv[3:] or list(S["views"])
    if what == "shoot":
        groups = {}
        for v in only: q = S["views"][v]; groups.setdefault((q["w"], q["h"]), []).append(v)
        for (w, h), vs in groups.items(): spec = dict(models=[dict(man=True, only=S["man"], plain=True) if "man" in S else dict(url=S["model"])], views=[S["views"][v] for v in vs], w=w, h=h, files=[str(here / "build" / f"rp_{name}_{v}.png") for v in vs]); f = here / "build/_spec.json"; f.write_text(json.dumps(spec)); subprocess.run(["node", "tools/look.mjs", str(here / "look" / f"rp_{name}.jpg"), str(f)], cwd=here / "play", check=True)
    else:
        j = json.loads((here / "jobs.json").read_text(encoding="utf-8"))
        for v in only: j[f"rp_{name}_{v}"] = dict(prompt=S["prompt"], refs=[f"build/rp_{name}_{v}.png", *S["refs"]])
        (here / "jobs.json").write_text(json.dumps(j, indent=1), encoding="utf-8"); subprocess.run([sys.executable, str(here / "astra.py"), *[f"rp_{name}_{v}" for v in only]], check=True)

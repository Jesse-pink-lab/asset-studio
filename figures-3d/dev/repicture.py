"""Puts the pictures into finished files again, at the sizes that art/glb.py allows: python dev/repicture.py [things] [beasts] [folk]"""
import json, struct, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "art"))
from glb import embed
def factory(kind):
    for p in sorted((root / "assets/models" / kind).glob("*.glb")):
        d = root / "factory/out" / p.stem
        if not (d / "base.jpg").exists(): print("no pictures for", p.stem); continue
        raw = p.read_bytes(); n = struct.unpack("<I", raw[12:16])[0]; m = json.loads(raw[20:20 + n])["materials"][0]; embed(str(p), {0: dict(base=d / "base.jpg", normal=d / "normal.jpg", **({"rough": d / "rough.jpg"} if (d / "rough.jpg").exists() else {}), keep=True, strength=m.get("normalTexture", {}).get("scale", .6))})
def folk():
    t = lambda n, k: str(root / "art/tex" / f"{n}_{k}.jpg")
    for p in sorted((root / "assets/models/folk").glob("*.glb")):
        if not Path(t(p.stem, "skin")).exists(): print("no pictures for", p.stem); continue
        embed(str(p), {0: dict(base=t(p.stem, "skin"), normal=t(p.stem, "skin_n"), rough=t(p.stem, "skin_r"), strength=.7), 1: dict(base=t(p.stem, "wear"), normal=t(p.stem, "wear_n"), rough=t(p.stem, "wear_r"), strength=.45)})
for k in sys.argv[1:] or ["things", "beasts", "folk"]: folk() if k == "folk" else factory(k)

"""Who the villagers are: portrait, build and clothes. Lengths in metres; `shape` gives changes to body measurements in centimetres."""
WOMAN = dict(bust=2.1, under=-0.4, waist=-2.2, belly=-1.0, hip=1.6, arm=-0.9, neck=-0.7, shoulder=-1.6, thigh=0.4, delt=-1.0)
def woman(**k): return {**WOMAN, **{a: WOMAN.get(a, 0) + b for a, b in k.items()}}
CAST = {
    "miller":   dict(eyes="blue", height=1.72, shape=dict(belly=6.5, waist=3.6, under=2.4, bust=1.6, hip=2.0, arm=1.0, neck=1.2, thigh=0.8)),
    "smith":    dict(soot=0.30, eyes="brown", height=1.82, shape=dict(bust=2.6, delt=2.0, arm=1.7, neck=1.5, shoulder=1.6, waist=0.8, belly=0.6, thigh=0.8)),
    "farmer":   dict(eyes="hazel", height=1.77, shape=dict(belly=-1.4, waist=-1.2, arm=-0.3, bust=-0.5, shoulder=0.4)),
    "carter":   dict(eyes="green", height=1.75, shape=dict(belly=0.4, waist=0.0, arm=0.3, bust=0.5, shoulder=0.6)),
    "monk":     dict(hands=("woman", "maid"), eyes="brown", height=1.70, shape=dict(belly=5.5, waist=3.0, under=2.0, bust=1.0, hip=2.0, neck=0.8)),
    "woman":    dict(hands=("woman", "maid"), eyes="brown", height=1.64, shape=woman()),
    "maid":     dict(hands=("woman", "maid"), eyes="green", height=1.65, shape=woman(waist=-0.8, belly=-0.8, arm=-0.2)),
    "goodwife": dict(hands=("woman", "maid"), eyes="blue", height=1.60, shape=woman(waist=4.2, belly=3.4, hip=1.6, bust=0.6, under=2.0, arm=0.8)),
    "boy":      dict(hands=("young", "boy"), eyes="blue", height=1.30, head=1.23, shape=dict(belly=-1.0, waist=-1.6, arm=-1.2, neck=-1.4, shoulder=-1.4, delt=-1.6, bust=-1.6, hip=-1.0)),
    "girl":     dict(hands=("young", "boy"), eyes="brown", height=1.24, head=1.25, shape=dict(belly=-1.0, waist=-1.8, arm=-1.4, neck=-1.6, shoulder=-1.8, delt=-1.8, bust=-1.6, hip=-0.6)),
}

# Relatives: the clothes and build of `base`, a face shape mixed from several portraits, the skin of `face`, and cloth re-dyed.
# `dye` gives the average CIELAB colour each garment is moved to; `hair` shifts hair the same way (lightness, red, yellow).
COUSINS = {
    "farmer2": dict(base="farmer", face="carter", mix={"carter": 0.6, "smith": 0.4}, eyes="brown", drop=("hat",), hair=(-9, -4, -6), dye={"main": (36, 11, 20), "hose": (44, 1, 6)}),
    "farmer3": dict(base="farmer", face="miller", mix={"miller": 0.5, "farmer": 0.5}, eyes="blue", dye={"main": (52, 2, 12), "hose": (32, 5, 10)}),
    "carter2": dict(base="carter", face="farmer", mix={"farmer": 0.6, "monk": 0.4}, eyes="green", hair=(4, 3, 8), dye={"cowl": (36, -8, 17), "main": (50, 9, 35)}),
    "woman2": dict(base="woman", face="maid", mix={"maid": 0.5, "woman": 0.5}, eyes="hazel", dye={"main": (40, -9, 14)}),
    "woman3": dict(base="maid", face="woman", mix={"woman": 0.7, "goodwife": 0.3}, eyes="brown", dye={"main": (52, 9, 38)}),
    "goodwife2": dict(base="goodwife", face="goodwife", mix={"goodwife": 0.45, "woman": 0.55}, eyes="green", dye={"main": (37, -3, -11)}),
    "boy2": dict(base="boy", face="boy", mix={"boy": 0.55, "girl": 0.45}, eyes="brown", hair=(-16, 3, -6), dye={"main": (42, -9, -8)}),
    "girl2": dict(base="girl", face="girl", mix={"girl": 0.6, "boy": 0.4}, eyes="blue", hair=(8, 2, 10), dye={"main": (40, 1, -20)}),
}
for _n, _c in COUSINS.items(): CAST[_n] = {**CAST[_c["base"]], **_c}
# People ordered from the factory (factory/orders/*.json with "kind": "person").
import json as _json
from pathlib import Path as _Path
ORDERED = {f.stem: o for f in sorted((_Path(__file__).resolve().parents[1] / "factory/orders").glob("*.json")) for o in [_json.loads(f.read_text(encoding="utf-8"))] if o.get("kind") == "person"}
for _n, _o in ORDERED.items(): CAST[_n] = dict(eyes=_o.get("eyes", "brown"), height=_o["height"], shape=(woman(**_o.get("shape", {})) if _o.get("cut") == "GOWN" else dict(_o.get("shape", {}))), hands=tuple(_o["hands"]) if "hands" in _o else ("woman", "maid") if _o.get("cut") == "GOWN" else ("man", "farmer"), **({"head": _o["head"]} if "head" in _o else {}), **({"soot": _o["soot"]} if "soot" in _o else {}))
def base_of(n): return CAST[n].get("base", n)
def face_of(n): return CAST[n].get("face", n)

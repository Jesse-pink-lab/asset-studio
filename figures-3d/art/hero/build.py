"""Puts a villager together from his parts and writes the file.

third_party/venv/Scripts/python.exe art/hero/build.py farmer3 [--out FILE.glb] [--moves rest walk] [--parts hat hair ...]

Without --moves the file holds no movement at all: that is the master, free of anything that may not be sold (assets/models/hero/farmer3.licences.md).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit
from kit import AT, BONES, NEW, Who, art, root
from glb import Glb, embed
from rig import NAMES, PAR, quat
TEX = Path(__file__).resolve().parent / "tex"
# Material: picture, strength of its relief, how rough where there is no picture, both sides, more
STUFF = dict(straw=dict(tex="straw", strong=1.0, both=True), linen=dict(tex="linen", strong=.9, both=True), tunic=dict(tex="wool", strong=1.0, both=True, own=True), skirt=dict(tex="wool", strong=1.0, both=True, own=True), leather=dict(tex="leather", strong=.8), iron=dict(colour=[.60, .58, .56], metal=.82, rough=.40), hair=dict(tex="hair", png=True, both=True, mask=.42, strong=.6))
HERO = dict(farmer3=dict(parts=("hat", "haircut", "garb", "girdle"), gone=("hat", "main", "collar", "belt", "buckle", "purse", "tail"), alive=True))      # own: the colour is one picture for the whole piece, tex/NAME_KIND.jpg, laid out by the second coordinates
def make(who, part):
    t = time.time(); out = getattr(__import__(part), part)(who); print(f"   {part}: {time.time() - t:.1f} s"); return out
def old_wear(who, gone):
    """What is still worn from the earlier model."""
    d = who.d; stay = ~np.isin(d["wear_pid"], [who.keys.index(k) for k in gone if k in who.keys]); f = d["wear_F"]; f = f[stay[f].all(1)]; u = np.unique(f); r = np.full(len(stay), -1); r[u] = np.arange(len(u))
    return dict(name="wear", material="wear", V=d["wear_V"][u] * who.S, N=d["wear_N"][u], uv=d["wear_uv"][u], c=d["wear_c"][u], J=d["wear_J"][u], W=d["wear_W"][u], F=r[f], at=u) if len(u) else None
def under(who, m, hem=.502, far=.17):
    """Hose and shins as they were; what the skirt always covers draws in towards the bone, so that no thigh comes through where the cloth only follows the skeleton."""
    V = m["V"]; J = who.J; hose = np.zeros(len(V), bool)
    for s in "LR":
        a, b = J["thigh" + s], J["shin" + s]; d = b - a; t = ((V - a) @ d) / (d @ d); axis = a + np.clip(t, -.2, 1.05)[:, None] * d; near = np.linalg.norm(V - axis, axis=1) < .16; q = near & (V[:, 1] > hem - .05) & (V[:, 1] < a[1] + .10) & (V[:, 0] * (1 if s == "L" else -1) > -.004) & (np.abs(V[:, 0]) < .30); k = kit.ease(hem - .05, hem + .02, V[:, 1]) * .05 + kit.ease(hem + .04, hem + far, V[:, 1]) * .21; V = np.where(q[:, None], V + (axis - V) * k[:, None], V)
    # Madder that has been washed out many times instead of new red, and mud up to the calf
    c = np.asarray(m["c"], float).copy(); leg = np.isin(who.d["wear_pid"][m["at"]], [who.keys.index("hose")]); mud = kit.ease(.34, .10, V[:, 1] + .05 * kit.noise(V, .05, 3) + .02 * kit.noise(V, .014, 4)); tint = np.array([.50, .60, .58]) * (1 + .10 * kit.noise(V, .06, 5))[:, None]; tint = tint * (1 - mud[:, None]) + np.array([.40, .56, .50]) * mud[:, None]; c[leg, :3] *= tint[leg]; return {**m, "V": V, "c": np.clip(c, 0, 1)}
def living(who):
    """The skin with a face that moves (art/face.py): eyes on bones of their own, teeth, sixteen movements. The loose locks of the earlier model are left out."""
    import face
    from scipy.spatial import cKDTree
    d = who.d; P = np.load(art / "build" / f"{who.name}_parts.npz", allow_pickle=True); own = cKDTree(P["head/V"]).query(d["skin_V"])[0] < 1e-6; lock = (cKDTree(P["locks/V"]).query(d["skin_V"])[0] < 1e-6) | ((cKDTree(P["hair/V"]).query(d["skin_V"])[0] < 1e-6) & ~own); F = d["skin_F"]; m = dict(V=d["skin_V"], N=d["skin_N"], uv=d["skin_uv"], c=d["skin_c"], J=d["skin_J"], W=d["skin_W"], F=F[~lock[F].any(1)], name="skin", material=0); ms, spots, _, _, eye = face.parts(who.name, d, m, BONES); who.at = {**getattr(who, "at", {}), **{k: v * who.S for k, v in spots.items()}}; who.eye = eye
    for q in ms:
        if q["name"] in ("skin", "face"):      # Under the brim no blue sky reaches him, only light from the ground and through the straw. No engine knows that: there his face went violet beside an orange neck.
            V = np.asarray(q["V"], float) * who.S; k = kit.ease(who.J["head"][1] - .05, who.J["head"][1] + .06, V[:, 1]) * (np.abs(V[:, 0]) < .2); c = np.asarray(q["c"], float).copy(); c = c / (255 if c.max() > 1.5 else 1); c[:, 1] *= 1 - .02 * k; c[:, 2] *= 1 - .06 - .15 * k; q["c"] = c
    for q in ms: q["V"] = np.asarray(q["V"], float) * who.S; q["material"] = ["skin", "wear", "eye", "film", "shade"][q["material"]]
    return ms
def old_skin(who): d = who.d; return dict(name="skin", material="skin", V=d["skin_V"] * who.S, N=d["skin_N"], uv=d["skin_uv"], c=d["skin_c"], J=d["skin_J"], W=d["skin_W"], F=d["skin_F"])
def moves(who, jobs, curves={}):
    """His recorded movements; curves: what cloth, pouch and strap do in each (swing.py)."""
    out = []
    for job in jobs:
        c = kit.clip(who.name, job); R, P = c["R"], c["P"]; t = np.arange(len(R)) / float(c["fps"]); tr = []
        for i, p in enumerate(PAR):
            L = R[:, i] if p < 0 else np.einsum("tba,tbc->tac", R[:, p], R[:, i]); q = quat(L)
            for k in range(1, len(q)): q[k] *= 1 if q[k] @ q[k - 1] >= 0 else -1
            if np.abs(q - q[0]).max() > 1e-4 or np.abs(np.abs(q[0]) - [0, 0, 0, 1]).max() > 1e-4: tr.append((i, "rotation", t, q))
        for k, pn in enumerate(("propA", "propB")):      # what he holds
            if f"{pn}_R" in c.files:
                q = quat(c[f"{pn}_R"])
                for z in range(1, len(q)): q[z] *= 1 if q[z] @ q[z - 1] >= 0 else -1
                tr += [(len(NAMES) + k, "rotation", t, q), (len(NAMES) + k, "translation", t, c[f"{pn}_t"])] + ([(len(NAMES) + k, "scale", t, c[f"{pn}_s"].astype(np.float32))] if f"{pn}_s" in c.files else [])
        out.append(dict(name=job, tracks=tr + [(0, "translation", t, P[:, 0])] + [(n, way, t, v) for n, way, v in curves.get(job, ())]))
    return out
def build(name, out, jobs=(), parts=None):
    who = Who(name); spec = HERO[name]; got = [p for q in (parts or spec["parts"]) for p in make(who, q)]; same = {}; [same.setdefault((p["name"], p["material"]), []).append(p) for p in got]; got = [kit.join(*q) if len(q) > 1 else q[0] for q in same.values()]
    for m in got:
        if m["name"] == "skirt" and hasattr(who, "pouch"): import girdle; m["V"] = m["V"] + girdle.press(who, m["V"]); m["N"] = kit.normals(m["V"], m["F"], True)
    meshes = (living(who) if spec.get("alive") else [old_skin(who)]) + [under(who, m) for m in [old_wear(who, spec["gone"])] if m] + got; order = list(dict.fromkeys(m["material"] for m in meshes)); mats, looks = [], {}
    for i, k in enumerate(order):
        s = STUFF.get(k); m = dict(name=k, pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.9)); t = lambda e, x="jpg", s=s: str(TEX / f"{s['tex']}{e}.{x}")
        own = TEX / f"{name}_{k}.jpg"      # own colour
        if k == "eye": m["pbrMetallicRoughness"]["roughnessFactor"] = .22; looks[i] = dict(base=who.eye)
        elif k in ("film", "shade"): m.update(alphaMode="BLEND"); m["pbrMetallicRoughness"].update(roughnessFactor=.05 if k == "film" else 1.0, baseColorFactor=[1, 1, 1, .06 if k == "film" else 1])      # the engine here draws its own film; elsewhere this one is all but clear
        elif s is None and own.exists(): e = lambda q: str(TEX / f"{name}_{k}{q}.jpg"); looks[i] = dict(base=e(""), normal=e("_n"), rough=e("_r"), strength=.9)
        elif s is None: m["doubleSided"] = k == "wear"; f = lambda e: str(art / "tex" / f"{name}_{k}{e}.jpg"); looks[i] = dict(base=f(""), normal=f("_n"), rough=f("_r"), strength=.7 if k == "skin" else .45)
        else:
            if s.get("both"): m["doubleSided"] = True
            if "mask" in s: m.update(alphaMode="MASK", alphaCutoff=s["mask"])
            if "tex" in s: looks[i] = dict(base=str(own) if s.get("own") else t("", "png" if s.get("png") else "jpg"), normal=t("_n"), rough=t("_r"), strength=s["strong"], second=bool(s.get("own")))
            else: m["pbrMetallicRoughness"] = dict(baseColorFactor=[*s["colour"], 1], metallicFactor=s["metal"], roughnessFactor=s["rough"])
        mats.append(m)
    curves = {}; i = next((i for i, m in enumerate(meshes) if m["name"] == "skirt"), -1)
    if jobs and i >= 0: import swing; ms, curves = swing.play(who, meshes[i], jobs); meshes[i:i + 1] = ms
    places = [np.zeros(3) if n in ("propA", "propB") else who.d["joints"][i] if i < len(NAMES) else np.asarray(getattr(who, "at", {}).get(n, who.J["head" if n.startswith("eye") else "hips"])) / who.S for i, n in enumerate(BONES)]; parents = list(PAR) + [-1, -1] + [AT[p] for _, p in NEW]
    for m in meshes: l = np.linalg.norm(m["N"], axis=1); m["N"] = np.where((l > 1e-6)[:, None], m["N"] / np.maximum(l, 1e-6)[:, None], [0, 1.0, 0])      # a straw no thicker than nothing has no direction of its own
    for m in meshes: m["V"] = np.asarray(m["V"], float) / who.S; m["material"] = order.index(m["material"])
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); Glb().save(str(out), BONES, parents, np.array(places), meshes, mats, who.S, moves(who, jobs, curves)); embed(str(out), looks); print(f"{name}: {len(meshes)} meshes, {sum(len(m['V']) for m in meshes)} points, {sum(len(m['F']) for m in meshes)} triangles, {out.stat().st_size / 1e6:.1f} MB, movements {list(jobs) or 'none'}: {out}", flush=True)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("name"); a.add_argument("--out"); a.add_argument("--moves", nargs="*", default=[]); a.add_argument("--parts", nargs="*"); q = a.parse_args(); build(q.name, q.out or root / f"assets/models/hero/{q.name}.glb", q.moves, q.parts)

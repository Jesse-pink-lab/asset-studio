"""The whole man in plain colours -> crew/build/preview.glb"""
import sys; from pathlib import Path; import numpy as np, json, fast_simplification, time
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
import out, hard, fit; from fit import *; from body import H as HM
from concurrent.futures import ThreadPoolExecutor
def mid(n, most, src="fit"):
    f, m = here / "build" / f"{n}_{src}.npz", here / "build" / f"{n}_mid.npz"
    if not m.exists() or m.stat().st_mtime < f.stat().st_mtime: d = np.load(f); v, q = fast_simplification.simplify(d["V"], d["F"], target_count=most); np.savez(m, V=v, F=q)
    d = np.load(m); return d["V"].astype(np.float64), d["F"].astype(np.int64)
if __name__ == "__main__":
    t = time.time(); L = dict(vest=("p", 110000), waist=("p", 30000), hood=("fit", 60000), sleeveL=("p", 40000), sleeveR=("p", 40000), pack=("fit", 40000), trousers=("fit", 80000), boot=("fit", 50000))
    with ThreadPoolExecutor(1) as ex: M = dict(zip(L, ex.map(lambda k: mid(k, L[k][1], L[k][0]), L)))
    C = dict(vest=((.80, .20, .015), .62), waist=((.62, .55, .46), .95), hood=((.62, .55, .46), .95), sleeveL=((.62, .55, .46), .95), sleeveR=((.62, .55, .46), .95), pack=((.80, .20, .015), .62), trousers=((.022, .028, .052), .85), boot=((.36, .13, .025), .5)); ms = []
    for n, (V, F) in M.items():
        ms.append(dict(name=n, V=V, F=F, colour=C[n][0], rough=C[n][1], both=True))
        if n == "boot": ms.append(dict(name="bootR", V=V * [-1, 1, 1], F=F[:, ::-1], colour=C[n][0], rough=C[n][1], both=True))
    S = np.load(here / "build/straps.npz"); at = json.loads((here / "build/places.json").read_text()); W = dict(webbing=((.012, .018, .036), .8), webbing_light=((.022, .034, .064), .8), beige=((.50, .42, .32), .9), reflective=((.62, .62, .60), .45))
    for k in {k.split("/")[0] for k in S.files if k.endswith("/F")}: st = k.split("@")[0]; ms.append(dict(name=k, V=S[k + "/V"], F=S[k + "/F"], colour=W[st][0], rough=W[st][1]))
    g = hard.gear(); brass = dict(colour=(.78, .50, .16), rough=.3, metal=1); black = dict(colour=(.012, .013, .015), rough=.5); add = lambda n, p, **k: ms.append(dict(name=n, V=p[0], F=p[1], **(dict(N=p[2]) if len(p) > 2 else {}), **k))
    for a, b in (("ring_chest", "dring"), ("ring_left", "dring"), ("ring_right", "dring"), ("hip_left", "hipring"), ("hip_right", "hipring"), ("hook", "belthook"), ("buckle_chest",) * 2, ("buckle_belt",) * 2, ("slider", "zipslider"), ("stop", "zipstop"), ("eyelet_left", "eyelet"), ("eyelet_right", "eyelet")): add(a, hard.put(g[b], at[a]), **brass)
    add("pull", hard.put(g["zippull"], at["slider"], 0, -.0012, .0086, tilt=0), **brass); add("teeth", hard.teeth(g["ziptooth"], S), **brass)
    for n, c in (("body", black), ("mesh", dict(colour=(.004, .004, .005), rough=.95)), ("screws", dict(colour=(.4, .4, .42), rough=.35, metal=1)), ("antenna", black), ("knobs", black), ("marks", dict(colour=(.8, .8, .78), rough=.6)), ("frame", black), ("talk", dict(colour=(.90, .20, .005), rough=.45)), ("yellow", dict(colour=(.82, .42, .01), rough=.45)), ("clip", black)): add("radio_" + n, hard.put(g["radio_" + n], at["radio"]), **c)
    for n, P in hard.cords(at, M["hood"]).items(): V, F, uv = hard.tube(P, .0028); ms.append(dict(name="cord" + n, V=V, F=F, colour=(.62, .54, .43), rough=.9))
    for s in "LR":
        for n, p in hard.badge(g, s, M["sleeve" + s]).items(): add(n + s, p, colour=dict(badge_field=(.012, .020, .045), badge_rim=(.66, .38, .09), badge_bars=(.70, .41, .10))[n], rough=.8, both=True)
    ht = HM["triangles"]; UV = HM["triangle_uvs"].astype(np.float64); k = GH["skin_exterior"][ht].all(1); src, f, uv = out.corners(H.astype(np.float64), ht[k], np.stack([UV[..., 0], 1 - UV[..., 1]], -1)[k]); N = out.normals(H.astype(np.float64), ht[k]); ms.append(dict(name="head", V=H.astype(np.float64)[src], N=N[src], F=f, uv=uv, picture="skin", rough=.55))
    import codes; e = GH["eye_interiors"]; uve = np.zeros((len(H), 2))
    for nm in ("left_eye", "right_eye"): c, r = codes.ball(H.astype(np.float64), nm); i = np.nonzero(GH[nm] & e)[0]; q = H[i] - c; q = q / np.linalg.norm(q, axis=1, keepdims=True); a = np.arccos(np.clip(q[:, 2], -1, 1)); rr = np.minimum(a / np.radians(25.5) * .225, .49); w = np.hypot(q[:, 0], q[:, 1]) + 1e-9; uve[i] = np.stack([.5 + q[:, 0] / w * rr, .5 - q[:, 1] / w * rr], 1)
    ms.append(dict(name="eyes", V=H.astype(np.float64), F=ht[e[ht].all(1)], uv=uve, picture="iris", rough=.2)); hand = D["w"][:, [i for i, n in enumerate(D["bones"]) if str(n) in ("handL", "handR", "foreL", "foreR")]].sum(1) > .6; ms.append(dict(name="hands", V=BV, F=BT[hand[BT].all(1) & D["skin"][BT].all(1)], colour=(.52, .25, .13), rough=.55))
    out.plain(here / "build/preview.glb", ms, dict(skin=str(here / "build/_look.jpg"), iris=str(here / "build/_iris.jpg"))); print(sum(len(m["F"]) for m in ms), "triangles", round(time.time() - t, 1), "s")

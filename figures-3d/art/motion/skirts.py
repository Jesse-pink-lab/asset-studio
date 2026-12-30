"""Are the legs inside the skirt? python art/motion/skirts.py [NAME ...]

Looks at the finished cloth of every movement (art/build/cloth_cache). At two heights between knee and ankle the garment is cut level, and the shin has to
stand inside the cut: going once round the cut, one goes once round the shin. A skirt that hangs behind the legs, or a leg that has come through the cloth,
gives none. Tunics that end above the knee have nothing to check.
"""
import sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "motion")]
from rig import IX, wanted
import cloth


def look(name, jobs=None, folder=root / "build/clips", every=8):
    """For each movement: the share of pictures in which a shin stands outside, and the worst one."""
    W = cloth.Wardrobe(name); s = W.sheets.get("main"); r = W.rig; knee = r.J[IX["shinL"]][1]
    if s is None or W.hem > knee - .06: return {}
    used = np.zeros(len(W.V), bool); [used.__setitem__(q.ids, True) for q in W.sheets.values()]; [used.__setitem__(q[0], True) for q in W.ride.values()]; at = np.full(len(W.V), -1); at[np.nonzero(used)[0]] = np.arange(int(used.sum())); out = {}
    for f in sorted((root / "build/cloth_cache").glob(f"{name}@*.npz")):
        job = f.stem.split("@")[1].split(".")[0]
        if (jobs and job not in jobs) or not wanted(name, job): continue
        c = np.load(Path(folder) / f"{name}@{job}.npz"); R, P = c["R"].astype(np.float64), c["P"].astype(np.float64); D = np.load(f)["D"]
        if len(D) != len(R): continue
        bad = []; ids = s.pick; frames = range(0, len(R), every)
        for t in frames:
            x = W.skinned(R, P, W.J[ids], W.W[ids], s.V + D[t][at[ids]].astype(np.float64), t); low = np.percentile(x[:, 1], 1)
            for k in "LR":
                a, b = P[t, IX["shin" + k]], P[t, IX["foot" + k]]
                for u in (.30, .62):
                    q = a + (b - a) * u
                    if q[1] > low + .05 / r.scale: bad.append((cloth.turns_round(x, s.F, q[1], q[[0, 2]]) < .5, t))
        if bad: share = np.mean([q for q, _ in bad]); out[job] = (share, next((t for q, t in bad if q), None), len(bad))
    return out


def through(name, jobs=None, every=16):
    """For each movement and each upper layer: the share of its points that lie under the dress they should lie on, and how deep the deepest twentieth is, in mm."""
    W = cloth.Wardrobe(name); s = W.sheets.get("main"); tops = [k for k in ("veil", "wimple", "cowl", "apron") if k in W.sheets]
    if s is None or not tops: return {}
    used = np.zeros(len(W.V), bool); [used.__setitem__(q.ids, True) for q in W.sheets.values()]; [used.__setitem__(q[0], True) for q in W.ride.values()]; at = np.full(len(W.V), -1); at[np.nonzero(used)[0]] = np.arange(int(used.sum())); out = {}; S = W.rig.scale
    for f in sorted((root / "build/cloth_cache").glob(f"{name}@*.npz")):
        job = f.stem.split("@")[1].split(".")[0]
        if (jobs and job not in jobs) or not wanted(name, job): continue
        c = np.load(root / f"build/clips/{name}@{job}.npz"); R, P = c["R"].astype(np.float64), c["P"].astype(np.float64); D = np.load(f)["D"]
        if len(D) != len(R): continue
        for k in tops:
            q = W.sheets[k]; got = []
            for t in range(0, len(R), every):
                place = lambda g: W.skinned(R, P, W.J[g.pick], W.W[g.pick], g.V + D[t][at[g.pick]].astype(np.float64), t); got.append(cloth.under(place(q), place(s), s.F, S))
            d = np.concatenate(got); out[f"{job} {k}"] = (float((d > .003).mean()), float(np.percentile(d, 95) * 1000))
    return out


if __name__ == "__main__":
    if "--through" in sys.argv:
        names = [a for a in sys.argv[1:] if a[0] != "-"] or sorted({f.stem.split("@")[0] for f in (root / "build/cloth_cache").glob("*.npz")})
        for n in names:
            for k, (share, deep) in through(n).items(): print(f"{n + '@' + k:32}{share * 100:5.1f}% of its points lie under the dress, the deepest twentieth from {deep:4.1f} mm" + ("   <-- shows" if share > .03 else ""), flush=True)
        sys.exit()
    names = sys.argv[1:] or sorted({f.stem.split("@")[0] for f in (root / "build/cloth_cache").glob("*.npz")}); wrong = 0
    for n in names:
        for job, (share, first, of) in look(n).items(): wrong += share > .02; print(f"{n + '@' + job:24}{share * 100:5.0f}% of {of:3} looks have a shin outside the skirt" + (f", first at picture {first}" if share > 0 else "") + ("   <-- wrong" if share > .02 else ""), flush=True)
    print(f"{wrong} movements to be done again")

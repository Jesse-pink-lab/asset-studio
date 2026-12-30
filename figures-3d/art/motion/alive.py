"""Is it still the real person's movement? Compares every clip in the village with the recording it was made from: python art/motion/alive.py [NAME@JOB ...]

The first villagers moved correctly by every other measure and still looked dead: hips, trunk and feet hardly moved. So this is asked before anything goes
into the village: hips, trunk, head and feet must move about as much as the real person's did, and the trunk may not be bent far from the recording.
Hands are only shown: they have to meet our tools. Exit code 1 if something fails.

And no arm may fold up: the twist bones that spread the turning of an arm over its skin may not jump by more than 45 degrees from one picture to the next. On 28 December they did, by
180, in six movements; every joint was right and the upper arm still collapsed for a few pictures. A judge saw it, no number of ours did.

Then the limbs that recordings leave frozen. In the CMU conversion the collarbones never turn at all, and it has no fingers worth the name:
  collarbone  its share of an arm raise above 30 degrees. With people about a third of it comes from the shoulder girdle, 15 percent is the least that passes
  wrist       how far a hand turns about its middle pose against the forearm: 3 degrees at least, 1.5 when it holds something
  fingers     the same for a hand that holds nothing: 5 degrees at least. A closed fist round a tool may keep still
These are listed as FROZEN and counted; they make the script fail only with --strict, until the shoulder layer is in.
"""
import json, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; WANT = json.loads((Path(__file__).parent / "village.json").read_text())
# measure: (least and most share of the real movement, difference that never matters)
RULE = {"hips": (.70, 1.60, .05), "chest2\u00b0": (.75, 1.45, 8.0), "head\u00b0": (.70, 1.50, 9.0), "footL": (.60, 1.50, .08), "footR": (.60, 1.50, .08)}; BENT = 26.0
# What cannot follow a recording everywhere, and why. Anything else that breaks a rule is a fault.
KNOWN = {("woman", "sweep"): "her feet stay where they are; the suit lets his drift by 5 cm", ("maid", "crank"): "no film of a crank; the trunk follows our handle", ("maid", "browse"): "bends over our counter for the apple", ("boy", "lute"): "the player sat on a chair with crossed legs", ("dairywoman", "churn"): "the lady in the film churned in a small pot", ("goodwife", "hoe"): "his feet are outside the picture", ("woman3", "hoe"): "his feet are outside the picture", ("carter", "chop"): "his planted foot is hidden by the block, and the reader let it rock", ("smith", "hammer"): "his blows go into the trunk a little more"}
GIRDLE, WRIST, FINGERS = .15, (3.0, 1.5), 5.0
def spread(R):
    """How far a joint turns away from its middle pose, in degrees; 95 percent of the time it is less."""
    u, _, v = np.linalg.svd(R.mean(0)); m = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v; return float(np.percentile(np.degrees(np.arccos(np.clip((np.einsum("tij,ij->t", R, m) - 1) / 2, -1, 1))), 95))
def limbs(f):
    """For each arm: how high it is raised, the collarbone's share of that, how much wrist and fingers move, and whether the hand holds something."""
    sys.path[:0] = [str(Path(__file__).parent)]; from rig import IX, Rig
    d = np.load(f); R, P = d["R"].astype(float), d["P"].astype(float); J = Rig(Path(f).stem.split("@")[0]).J; rel = lambda a, b: np.einsum("tji,tjk->tik", R[:, IX[a]], R[:, IX[b]]); unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True); out = {}
    for s in "LR":
        down = R[:, IX["chest2"], :, 1]; arm = unit(P[:, IX["fore" + s]] - P[:, IX["arm" + s]]); high = np.degrees(np.arccos(np.clip(-(arm * down).sum(1), -1, 1)))      # 0 hanging along the trunk, 90 straight out
        bone = unit(J[IX["arm" + s]] - J[IX["clav" + s]]); was = unit(np.array([0, 0, 0]) + bone); now = np.einsum("tij,j->ti", rel("chest2", "clav" + s), bone); girdle = np.degrees(np.arcsin(np.clip(now[:, 1], -1, 1)) - np.arcsin(np.clip(was[1], -1, 1))); up = high > 45; rest = float(np.median(girdle[high < 30])) if (high < 30).any() else 0.0
        share = float(np.median((girdle[up] - rest) / (high[up] - 30))) if up.sum() > 5 else None; bent = [np.degrees(np.arccos(np.clip((np.trace(rel(a, b), axis1=1, axis2=2) - 1) / 2, -1, 1))).mean() for g in ("index", "middle", "ring") for a, b in ((g + "1" + s, g + "2" + s), (g + "2" + s, g + "3" + s))]
        out[s] = dict(high=float(np.percentile(high, 95)), share=share, wrist=spread(rel("fore" + s, "hand" + s)), fingers=max(spread(rel(a, b)) for g in ("index", "middle", "ring", "pinky") for a, b in (("hand" + s, g + "1" + s), (g + "1" + s, g + "2" + s))), holds=float(np.mean(bent)) > 38)
        if any(k.startswith("prop") for k in d.files) and out[s]["fingers"] < .5: out[s]["holds"] = True      # a mug, a basket or tongs: the grip was solved once and stays
    return out
def frozen(q):
    bad = []
    for s, z in q.items():
        if z["share"] is not None and z["share"] < GIRDLE: bad.append(f"collarbone {s} {z['share'] * 100:.0f}% of a raise to {z['high']:.0f}")
        if z["wrist"] < WRIST[z["holds"]]: bad.append(f"wrist {s} {z['wrist']:.1f}")
        if not z["holds"] and z["fingers"] < FINGERS: bad.append(f"fingers {s} {z['fingers']:.1f}")
    return bad
FOLD = 45.0
def folds(d):
    """The worst jump of a twist bone against its own limb between two pictures, in degrees: (how much, which bone, when)."""
    sys.path[:0] = [str(Path(__file__).parent)]; from rig import IX, NAMES
    R = d["R"].astype(float); worst = (0.0, "", 0.0)
    for n in NAMES:
        if not n.startswith(("arm_", "fore_")) or IX[n] >= R.shape[1]: continue
        M = np.einsum("tba,tbc->tac", R[:, IX[n.split("_")[0] + n[-1]]], R[:, IX[n]]); step = np.degrees(np.arccos(np.clip((np.einsum("tij,tij->t", M[:-1], M[1:]) - 1) / 2, -1, 1))); k = int(step.argmax()); worst = max(worst, (float(step[k]), n, k / float(d["fps"])))
    return worst
def judge(f):
    d = np.load(f); e = json.loads(str(d["events"])); like = e.get("like")
    if like is None: return None, ["not made from a recording"], e
    bad = []
    for k, (lo, hi, small) in RULE.items():
        a, b = like[k]
        if abs(a - b) > small and not lo <= a / max(b, 1e-6) <= hi: bad.append(f"{k} {a:.2f} instead of {b:.2f}")
    jump, bone, when = folds(d)
    if jump > FOLD: bad.append(f"arm folds up: {bone} jumps {jump:.0f} degrees at {when:.2f} s")
    if like["bent"] > BENT: bad.append(f"trunk or head bent {like['bent']:.0f} degrees away")
    return like, bad, e
if __name__ == "__main__":
    strict = "--strict" in sys.argv; want = [a for a in sys.argv[1:] if a != "--strict"] or [f"{n}@{j}" for n, js in WANT.items() for j in js] + [f.stem for f in sorted((root / "build/clips").glob("*@*.npz")) if f.stem.split("@")[0] not in WANT]; fails = 0
    print(f"{'':24}{'made from':18}{'hips m/s':>12}{'trunk deg/s':>14}{'head deg/s':>13}{'feet m/s':>12}{'bent':>6}")
    for w in want:
        f = root / "build/clips" / f"{w}.npz"
        if not f.exists(): print(f"{w:24}missing"); fails += 1; continue
        like, bad, e = judge(f); known = KNOWN.get(tuple(w.split("@"))) if bad else None; known = None if any(b.startswith("arm folds") for b in bad) else known; fails += bool(bad and not known);      # nothing excuses an arm that folds up
        q = lambda k, n: f"{like[k][0]:.{n}f}/{like[k][1]:.{n}f}"
        print(f"{w:24}{e.get('from', ''):18}" + (f"{q('hips', 2):>12}{q('chest2\u00b0', 0):>14}{q('head\u00b0', 0):>13}{q('footL', 2):>12}{like['bent']:6.0f}" if like else " " * 57) + ("  ok" if not bad else f"  ({known})" if known else "  FAULT: " + "; ".join(bad)))
    print(f"{len(want)} movements, {fails} with faults")
    print(f"\n{'':24}{'arm raised to':>16}{'collarbone share':>18}{'wrist':>12}{'fingers':>12}   (left/right, degrees)"); count = dict(collarbone=0, wrist=0, fingers=0); ice = 0
    for w in want:
        f = root / "build/clips" / f"{w}.npz"
        if not f.exists(): continue
        q = limbs(f); bad = frozen(q); ice += bool(bad); [count.__setitem__(k, count[k] + any(b.startswith(k) for b in bad)) for k in count]; two = lambda k, n=0: "/".join("-" if q[s][k] is None else f"{q[s][k]:.{n}f}" for s in "LR"); part = "/".join("-" if q[s]["share"] is None else f"{q[s]['share'] * 100:.0f}%" for s in "LR")
        print(f"{w:24}{two('high'):>16}{part:>18}{two('wrist', 1):>12}{two('fingers', 1):>12}" + ("  ok" if not bad else "  FROZEN: " + "; ".join(bad)))
    print(f"{len(want)} movements, {ice} with something frozen: " + ", ".join(f"{k} {n}" for k, n in count.items())); sys.exit(1 if fails or strict and ice else 0)

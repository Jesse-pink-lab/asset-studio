"""Do standing feet lie flat, and does every movement close without a jump? python dev/feet.py [NAME@JOB ...]

A foot stands when heel and ball are both near the ground and slow. Then its sole may lean sideways a little, but not stand on its edge. At the seam of a loop no
joint may turn much faster than it does anywhere else in the movement. An ankle pulls the toes up by some 30 degrees; where a marker had slipped it was 76. The fisherwoman's head once jerked at every second step, and nobody had noticed because she only walks when nobody looks.
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "art/motion"), str(root / "art")]
import rig as rg
from rig import IX, NAMES
from follow import BALL, HEEL
want = json.loads((root / "art/motion/village.json").read_text()); clips = root / "art/build/clips"
names = sys.argv[1:] or [f"{n}@{j}" for n, js in want.items() for j in js] + [f.stem for f in sorted(clips.glob("*@*.npz")) if f.stem.split("@")[0] not in want]
body = [IX[b] for b in ("hips", "chest2", "head", "armL", "armR", "foreL", "foreR", "handL", "handR", "thighL", "thighR", "shinL", "shinR", "footL", "footR")]; rigs, wrong = {}, 0
for w in names:
    n = w.split("@")[0]; rigs.setdefault(n, rg.Rig(n)); S = rigs[n].scale; d = np.load(clips / f"{w}.npz"); R, P, fps = d["R"].astype(float), d["P"].astype(float), float(d["fps"]); told = []
    Q = np.concatenate([R, R[:1]]); a = np.degrees(np.arccos(np.clip((np.einsum("tbij,tbij->tb", Q[1:], Q[:-1]) - 1) / 2, -1, 1)))[:, body] * fps; seam, most = a[-1], np.percentile(a[:-1], 99, axis=0); k = int((seam / np.maximum(most, 60)).argmax())
    if seam[k] > 2.5 * max(most[k], 60): told.append(f"jumps at its seam: {NAMES[body[k]]} {seam[k]:.0f} degrees a second, elsewhere at most {most[k]:.0f}")
    for s in "LR":
        h, b = (P[:, IX[q + s]] + np.einsum("tab,b->ta", R[:, IX[q + s]], o) for q, o in (("foot", HEEL), ("toe", BALL))); v = np.linalg.norm(np.gradient(h, 1 / fps, axis=0), axis=1) * S; on = (h[:, 1] * S < .035) & (b[:, 1] * S < .035) & (v < .10); roll = np.degrees(np.arcsin(np.clip(R[:, IX["foot" + s], 1, 0], -1, 1)))
        if on.sum() > 10 and np.percentile(np.abs(roll[on]), 95) > 15: told.append(f"foot {s} stands on its edge: {np.percentile(np.abs(roll[on]), 95):.0f} degrees for {(on & (np.abs(roll) > 15)).mean() * 100:.0f}% of the time")
        rel = np.einsum("tba,tbc->tac", R[:, IX["shin" + s]], R[:, IX["foot" + s]]); up = np.degrees(np.arcsin(np.clip(rel[:, 1, 2], -1, 1)))
        if np.percentile(up, 97) > 38: told.append(f"toes of foot {s} pulled up by {up.max():.0f} degrees, more than an ankle can do")
    wrong += bool(told)
    if told: print(f"{w:24}{'; '.join(told)}")
print(f"{len(names)} movements, {wrong} to be looked at"); sys.exit(wrong > 0)

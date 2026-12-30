"""Measures a finished movement: python art/motion/check.py NAME@JOB ... [--clips FOLDER]

Prints what a viewer would trip over: a jump where the loop closes, feet that slide while they stand, joints that twitch, hands that drift on
what they hold, a tool that shoots about. Lengths in millimetres on the ground of the village.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from rig import Rig, IX, NAMES, BODY, root
def deg(A, B): return np.degrees(np.arccos(np.clip((np.einsum("...ab,...ab->...", A, B) - 1) / 2, -1, 1)))
def look(f):
    n, j = f.stem.split("@"); r = Rig(n); S = r.scale; c = np.load(f); R, P, fps = c["R"].astype(float), c["P"].astype(float) * S, float(c["fps"]); T = len(R); bad = []; ev = json.loads(str(c["events"])); hits = [int(round(h * fps)) % T for k in ("hits", "taps") for h in ev.get(k, [])]; calm = np.ones(T, bool); [calm.__setitem__([(h + d) % T for d in range(-3, 4)], False) for h in hits]; body = list(range(BODY)); st = deg(np.roll(R, -1, 0)[:, body], R[:, body]) * fps; print(f"{n}@{j}: {T / fps:.1f}s, {T} frames, events {ev}")
    seam = st[-1]; usual = np.percentile(st[:-1], 99, axis=0); k = int((seam - usual).argmax()); print(f"   loop: fastest turn over the seam {seam[k]:.0f} deg/s at {NAMES[k]} (its own 99% is {usual[k]:.0f})"); bad += ["the loop jumps"] if seam[k] > 1.6 * usual[k] + 25 else []
    for s in "LR":
        toe = P[:, IX["toe" + s]] + R[:, IX["toe" + s]] @ (np.array([0, -.016, .03]) * S); heel = P[:, IX["foot" + s]] + R[:, IX["foot" + s]] @ (np.array([0, -.079, -.05]) * S)
        for nm, q in (("toe", toe), ("heel", heel)):
            if ev.get("speed"):
                # On the move: whenever this end of the foot is down it has to stay on one spot of the ground, and between steps it must not scrape along.
                k0 = int(q[:, 1].argmax()); w = np.roll(q, -k0, 0) + np.outer(np.arange(T) / fps * ev["speed"], [0, 0, 1.0]); vel = np.linalg.norm(np.diff(w[:, [0, 2]], axis=0, append=w[-1:, [0, 2]]), axis=1) * fps; still = (w[:, 1] < .022) & (vel < .35); e = np.diff(np.r_[0, still.astype(int), 0]); on = [(a_, b_) for a_, b_ in zip(np.nonzero(e > 0)[0], np.nonzero(e < 0)[0]) if b_ - a_ >= 5]; slip = max([np.linalg.norm(w[a_:b_, [0, 2]] - np.median(w[a_:b_, [0, 2]], 0), axis=1).max() for a_, b_ in on] or [0]) * 1000; scrape = ((w[:, 1] < .002) & (vel > .6)).mean(); print(f"   {nm}{s}: stands {len(on)} times, moves {slip:.0f} mm while it stands, scrapes {scrape * 100:.0f}% of the time, lowest {q[:, 1].min() * 1000:.0f} mm"); bad += [f"{nm}{s} slides {slip:.0f} mm"] if slip > 22 else []; bad += [f"{nm}{s} scrapes the ground"] if scrape > .06 else []; bad += [f"{nm}{s} is {-q[:, 1].min() * 1000:.0f} mm in the ground"] if q[:, 1].min() < -.010 else []; continue
            step = (np.roll(q, -1, 0) - q)[:, [0, 2]] * fps + [0, ev.get("speed", 0.0)]; v = np.linalg.norm(step, axis=1); down = q[:, 1] < (.012 if not ev.get("speed") else .005)
            if down.mean() > .05: sl = np.percentile(v[down], 95); print(f"   {nm}{s}: down {down.mean() * 100:.0f}% of the time, 95% of that under {sl * 1000 / fps:.2f} mm a frame, lowest {q[:, 1].min() * 1000:.0f} mm") if sl > .02 or q[:, 1].min() < -.008 else None; bad += [f"{nm}{s} slides"] if sl > .06 else []; bad += [f"{nm}{s} is {-q[:, 1].min() * 1000:.0f} mm in the ground"] if q[:, 1].min() < -.010 else []
    for s in "LR":
        i, on = IX["foot" + s], None; heel = (P[:, i] + R[:, i] @ (np.array([0, -.079, -.05]) * S))[:, 1]; on = heel < .012
        if on.mean() > .3:
            tilt = np.degrees(np.arcsin(np.clip(R[on][:, i, 1, 0], -1, 1))); tilt = float(np.percentile(np.abs(tilt), 90)); bad += [f"foot{s} stands on its edge, {tilt:.0f} degrees"] if tilt > 9 else []
    top = sorted(((round(float(np.where(calm, st[:, i], 0).max())), NAMES[i], int(np.where(calm, st[:, i], 0).argmax())) for i in body), reverse=True)[:5]; print("   fastest turns away from blows, deg/s (bone, frame):", top)
    X = P[:, body]; A = np.fft.rfft((np.roll(X, -1, 0) - 2 * X + np.roll(X, 1, 0)) * calm[:, None, None], axis=0); fr = np.fft.rfftfreq(T, 1 / fps); e = (np.abs(A) ** 2).sum(-1); tw = e[(fr > 8) & (fr < 14)].sum(0) / (e.sum(0) + 1e-12); amp = np.sqrt(((np.roll(X, -1, 0) - 2 * X + np.roll(X, 1, 0)) ** 2).sum(-1)[calm].mean(0)) * fps ** 2; mm = np.sqrt(tw) * amp / (2 * np.pi * 11) ** 2 * 1000; k = int(np.where(tw > .2, mm, 0).argmax()); print(f"   twitching (8 to 14 Hz) worst at {NAMES[k]}: {tw[k] * 100:.0f}% of its shaking, {mm[k]:.2f} mm"); bad += [f"{NAMES[k]} twitches by {mm[k]:.1f} mm"] if tw[k] > .30 and mm[k] > .8 else []      # below that nobody sees it, however large its share
    for p in ("propA", "propB"):
        if p + "_R" not in c.files: continue
        Rp, tp = c[p + "_R"].astype(float), c[p + "_t"].astype(float) * S; v = np.linalg.norm(np.roll(tp, -1, 0) - tp, axis=1) * fps; print(f"   {p}: fastest {v[:-1].max():.1f} m/s, over the seam {v[-1]:.1f} m/s, turns up to {(deg(np.roll(Rp, -1, 0), Rp) * fps)[:-1].max():.0f} deg/s, +Y leans {np.degrees(np.arccos(np.clip(Rp[:, 1, 1], -1, 1))).min():.0f} to {np.degrees(np.arccos(np.clip(Rp[:, 1, 1], -1, 1))).max():.0f} deg from upright")
        for s in "LR":
            h = np.einsum("tba,tb->ta", Rp, P[:, IX["hand" + s]] - tp); near = np.linalg.norm(h, axis=1); m = np.median(h, 0); d = np.linalg.norm(h - m, axis=1); print(f"      hand{s} sits {np.round(m, 3).tolist()} on it, drifts {np.percentile(d, 95) * 1000:.0f} mm (95%)") if near.min() < 1.2 and np.percentile(d, 50) < .05 else None
    print("   " + ("LOOK AT: " + "; ".join(bad) if bad else "nothing stands out")); return bad
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("names", nargs="+"); a.add_argument("--clips", default=root / "build/clips"); q = a.parse_args(); [look(Path(q.clips) / f"{n}.npz") for n in q.names]

"""What is wrong with the way people get about in the running village?

    third_party/venv/Scripts/python.exe dev/live.py [--cuts 10]      reads .agents/live (dev/live.ts), writes .agents/live/report.txt and events.json; --cuts lists the worst moments for the film

Every look belongs to one phase: setting off, stopping, a corner, turning on the spot, being pushed aside, or steady walking. For each phase:
  slide    how fast even the better of the two feet slides over the ground while it should stand (the lower bound: if one foot rests, this is nothing)
  twist    how far a standing foot turns on the ground like on a turntable
  turning  how fast the body turns, and how many degrees for each step taken. People turn 30 to 60 degrees with a step
  balance  where the ground would have to push for this movement to be possible (zero moment point, from the weight of all limbs and how it speeds up), and how far that lies outside the soles
  joints   wrist, elbow, neck and spine against what people can do
"""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation as Rr
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "art/motion"), str(root / "art")]
import rig as rg
from rig import IX
D = root / ".agents/live"; HZ = 30.0; GAITS = {"walk", "haul", "basket", "tray", "lead", "pray", "shoulder", "sweep", "scythe"}; PHASES = ("setting off", "stopping", "corner", "turning on the spot", "pushed aside", "steady walking", "standing", "set back")
who = json.loads((D / "who.json").read_text()); parts = sorted((p for p in D.glob("*.json") if p.stem.isdigit()), key=lambda p: int(p.stem)); store = D / "all.npz"
if not store.exists() or store.stat().st_mtime < max(p.stat().st_mtime for p in parts):
    rows, clips = [], []
    for p in parts: q = json.loads(p.read_text()); rows += q["rows"]; clips = q["clips"] if len(q["clips"]) > len(clips) else clips
    np.savez(store, A=np.array(rows, np.float32), clips=np.array(clips))
A = np.load(store)["A"].astype(float); clips = [str(k) for k in np.load(store)["clips"]]; nj, nt = len(who["joints"]), len(who["turns"]); JX = {n: i for i, n in enumerate(who["joints"])}; TX = {n: i for i, n in enumerate(who["turns"])}
SEG = [("hips", "neck", .50, .497), ("neck", "head", 1.6, .081)] + [q for s in "LR" for q in (("arm" + s, "fore" + s, .436, .028), ("fore" + s, "hand" + s, .43, .016), ("hand" + s, "hand" + s, 0, .006), ("thigh" + s, "shin" + s, .433, .100), ("shin" + s, "foot" + s, .433, .0465), ("foot" + s, "toe" + s, .5, .0145))]
MODEL = {"driver": "carter", "drawer": "maid", "baker": "maid", "shopper": "woman2", "guest": "carter"}
def low(x, hz=5.0): return sosfiltfilt(butter(2, hz / (HZ / 2), output="sos"), x, axis=0)
def runs(on, gap=3):
    """(first, last) of every stretch of True, small gaps closed."""
    k = np.flatnonzero(on); out = []
    for i in k:
        if out and i - out[-1][1] <= gap: out[-1][1] = i
        else: out.append([i, i])
    return out
def outside(p, pts, sole=.045):
    """How far p lies outside the soles whose points these are (metres; negative: well inside)."""
    if len(pts) == 0: return np.nan
    if len(pts) >= 3:
        try:
            h = ConvexHull(pts); d = (h.equations[:, :2] @ p + h.equations[:, 2]).max()
            if d <= 0: return d - sole
            pts = pts[h.vertices]
        except QhullError: pass
    best = min(np.linalg.norm(p - q) for q in pts); n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]; e = b - a; l = e @ e
        if l > 1e-9: best = min(best, np.linalg.norm(p - a - np.clip((p - a) @ e / l, 0, 1) * e))
    return best - sole
def one(i):
    """Everything about one person."""
    kind = who["who"][i]; events, table = [], {k: dict(n=0, slide=[], out=[], turn=[], sink=[]) for k in PHASES}; limits = {}; sway = {}
    B = A[A[:, 1] == i]
    if len(B) < 90: return None
    f = B[:, 0]; t = (f - f[0]) / 60 + (f[0] - 300) / 60; x = B[:, 2:4] / 1000; head = np.unwrap(B[:, 4] / 1000); gait = np.array([clips[int(c)] in GAITS for c in B[:, 7]]); clip = np.array([clips[int(c)] for c in B[:, 7]]); J = B[:, 8:8 + 3 * nj].reshape(len(B), nj, 3) / 1000; Q = B[:, 8 + 3 * nj:8 + 3 * nj + 4 * nt].reshape(len(B), nt, 4) / 10000; F = B[:, 8 + 3 * nj + 4 * nt:].reshape(len(B), 4, 4) / 1000      # heel L, ball L, heel R, ball R: x, y, z, ground
    if np.ptp(x, axis=0).max() < .1 and np.ptp(head) < .1: return None
    name = kind; way = np.gradient(x, 1 / HZ, axis=0); fwd = np.stack([np.sin(head), np.cos(head)], 1); v = (way * fwd).sum(1); side = way[:, 0] * fwd[:, 1] - way[:, 1] * fwd[:, 0]; om = np.degrees(np.gradient(head, 1 / HZ)); n = len(B); phase = np.where(gait, 5, 6)
    leap = np.zeros(n, bool)
    for k in np.flatnonzero(np.linalg.norm(np.diff(x, axis=0), axis=1) * HZ > 2.6): leap[max(0, k - 12):k + 14] = True
    # ---- phases, the stronger one wins
    change = np.flatnonzero(gait[1:] != gait[:-1]) + 1; aside = np.zeros(n, bool)
    for a, b in runs(np.abs(side) > .06): aside[a:b + 1] = b - a >= 3
    phase[aside] = 4; corner = runs(gait & (np.abs(om) > 40)); spot = runs(~gait & (np.abs(om) > 15))
    for a, b in corner: phase[max(0, a - 3):b + 4] = 2
    for a, b in spot: phase[a:b + 1] = 3
    for c in change:
        a, b = (c - 6, c + 36) if gait[c] else (c - 9, c + 24); k = np.arange(max(0, a), min(n, b)); k = k[(phase[k] != 2) & (phase[k] != 3) | (np.abs(k - c) < 9)]; phase[k] = 0 if gait[c] else 1
    phase[leap] = 7
    # ---- feet
    H = F[:, :, 1] - F[:, :, 3]; sp = np.linalg.norm(np.diff(F[:, :, [0, 2]], axis=0), axis=2) * HZ; down = (H[1:] < .028) & (H[:-1] < .028); sp = np.where(down, sp, np.inf); foot = np.stack([sp[:, :2].min(1), sp[:, 2:].min(1)], 1); best = foot.min(1); stands = foot.argmin(1); best = np.r_[best, best[-1]]; stands = np.r_[stands, stands[-1]]; none = ~np.isfinite(best); best[none] = 0
    fy = np.stack([np.unwrap(np.arctan2(*(F[:, 2 * k + 1, [0, 2]] - F[:, 2 * k, [0, 2]]).T)) for k in (0, 1)], 1); tw = np.degrees(np.abs(np.gradient(fy, 1 / HZ, axis=0)))[np.arange(n), stands]; tw[best > .8] = 0
    an = np.stack([J[:, JX["footL"]], J[:, JX["footR"]]], 1); av = np.linalg.norm(np.gradient(an[:, :, [0, 2]], 1 / HZ, axis=0), axis=2); land = np.zeros(n)
    for k in (0, 1):
        for a, b in runs(av[:, k] > .45, 1):
            if b - a >= 3: land[min(b, n - 1)] = 1
    sole = np.stack([H[:, :2].min(1), H[:, 2:].min(1)], 1)[np.arange(n), stands]      # how far the standing foot is above (or below) its own ground
    # ---- weight
    m = sum(w for *_, w in SEG); com = sum(w * (J[:, JX[a]] + (J[:, JX[b]] - J[:, JX[a]]) * u) for a, b, u, w in SEG) / m; ok = np.r_[np.diff(f) == 2, True]; cs = low(com); acc = np.gradient(np.gradient(cs, 1 / HZ, axis=0), 1 / HZ, axis=0); g0 = F[:, :, 3].mean(1); push = cs[:, [0, 2]] - (cs[:, 1] - g0)[:, None] / np.maximum(9.81 + acc[:, 1], 3)[:, None] * acc[:, [0, 2]]; off = np.full(n, np.nan)
    for k in range(n):
        if phase[k] == 5 and k % 3: continue      # steady steps are looked at ten times a second, everything else thirty
        pts = []
        for z in (0, 1):
            h_, b_ = F[k, 2 * z], F[k, 2 * z + 1]
            if H[k, 2 * z] < .03: pts.append(h_[[0, 2]])
            if H[k, 2 * z + 1] < .03: d = b_[[0, 2]] - h_[[0, 2]]; pts += [b_[[0, 2]], b_[[0, 2]] + d / (np.linalg.norm(d) + 1e-9) * .07]
        off[k] = outside(push[k], np.array(pts)) if pts else np.nan
    # ---- joints
    rig = rg.Rig(MODEL.get(kind, kind)); J0 = rig.J; R = {q: Rr.from_quat(Q[:, TX[q]] / np.linalg.norm(Q[:, TX[q]], axis=1, keepdims=True)) for q in TX}; ang = {}
    for s in "LR":
        ax = J0[IX["hand" + s]] - J0[IX["fore" + s]]; ax /= np.linalg.norm(ax); w = R["fore" + s].inv() * R["hand" + s]; ang["wrist " + s] = np.degrees(np.arccos(np.clip(w.apply(ax) @ ax, -1, 1)))
        d1, d2 = J[:, JX["fore" + s]] - J[:, JX["arm" + s]], J[:, JX["hand" + s]] - J[:, JX["fore" + s]]; d1 /= np.linalg.norm(d1, axis=1, keepdims=True); d2 /= np.linalg.norm(d2, axis=1, keepdims=True); u = np.array([0, 0, 1.0]) - ax * ax[2]; hinge = np.cross(ax, u / np.linalg.norm(u)); c = np.cross(d1, d2); sign = np.sign((c * R["arm" + s].apply(hinge)).sum(1)); e = np.degrees(np.arccos(np.clip((d1 * d2).sum(1), -1, 1))); ang["elbow " + s] = np.where((sign < 0) & (e > 4), -e, e)
    for q, (a, b) in dict(neck=("chest2", "head"), spine=("hips", "chest2")).items(): y, p_, r_ = (R[a].inv() * R[b]).as_euler("YXZ", degrees=True).T; ang[q + " turn"], ang[q + " bend"], ang[q + " tilt"] = y, p_, r_
    lim = {"wrist L": (-90, 80), "wrist R": (-90, 80), "elbow L": (-8, 150), "elbow R": (-8, 150), "neck turn": (-80, 80), "neck bend": (-65, 60), "neck tilt": (-45, 45), "spine turn": (-50, 50), "spine bend": (-35, 85), "spine tilt": (-35, 35)}
    for q, (a, b) in lim.items():
        x_ = ang[q]; k = int(np.argmax(np.maximum(x_ - b, a - x_))); over = max(x_[k] - b, a - x_[k]); limits.setdefault(q, []).append((round(float(over), 1), name, round(float(x_[k]), 0), round(float(t[k]), 1), PHASES[phase[k]], clip[k], round(float(np.mean((x_ > b) | (x_ < a)) * 100), 1)))
    # ---- side sway in steady walking on a straight line
    on = (phase == 5) & (np.abs(om) < 6)
    if on.sum() > 90 and clip[on][0] not in ("sweep", "scythe"):
        rel = ((J[:, 0, [0, 2]] - x) * np.stack([fwd[:, 1], -fwd[:, 0]], 1)).sum(1); good = [rel[a:b + 1] for a, b in runs(on, 1) if b - a > 45]; sway[name] = float(np.median([np.ptp(q[-75:]) for q in good]) * 100) if good else 0
    for k, ph in enumerate(PHASES): on = phase == k; T = table[ph]; T["n"] += int(on.sum()); T["slide"] += list(best[on]); T["out"] += list(off[on][np.isfinite(off[on])]); T["turn"] += list(np.abs(om[on])); T["sink"] += list(sole[on & ~none])
    def add(kind_, a, b, note=""):
        a, b = max(0, a), min(n - 1, b)
        if leap[a:b + 1].any(): return
        s_ = slice(a, b + 1); st = int(land[max(0, a - 3): b + 7].sum()); ang_ = float(np.degrees(np.abs(head[b] - head[a]))); o = off[s_]; o = o[np.isfinite(o)]
        events.append(dict(kind=kind_, who=name, index=who["index"][i], clip=str(clip[a]), t=[round(float(t[a]), 2), round(float(t[b]), 2)], slide=round(float(best[s_].sum() / HZ * 100), 1), twist=round(float(tw[s_].sum() / HZ), 0), angle=round(ang_, 0), peak=round(float(np.abs(om[s_]).max()), 0), steps=st, per_step=round(ang_ / max(st, 1), 0), out=round(float(np.percentile(o, 95) * 100), 0) if len(o) else None, x=round(float(x[a, 0]), 1), z=round(float(x[a, 1]), 1), speed=round(float(np.abs(v[max(0, a - 6): b + 1]).max()), 2), note=note))
    for c in change: add("setting off" if gait[c] else "stopping", *((c - 1, c + 30) if gait[c] else (c - 6, c + 18)))
    for a, b in corner:
        if np.degrees(abs(head[b] - head[a])) > 20: add("corner", a, b)
    for a, b in spot:
        if np.degrees(abs(head[b] - head[a])) > 15: add("turning on the spot", a, b)
    for a, b in runs(aside & ((phase == 4) | (phase == 6))):
        if b - a > 6: add("pushed aside", a, b, "standing" if not gait[a] else "walking")
    g_ = F[:, :, 3]; tilt = np.abs(g_[:, 0] - g_[:, 1]) / .2; slope = [(a, b) for a, b in runs((np.abs(sole) > .02) & ~none, 2) if b - a > 5]
    for a, b in slope: k = a + int(np.argmax(np.abs(sole[a:b + 1]))); add("foot off its ground", a, b, f"{sole[k] * 100:+.1f} cm")
    return events, table, limits, sway
def together(parts):
    events, table, limits, sway = [], {k: dict(n=0, slide=[], out=[], turn=[], sink=[]) for k in PHASES}, {}, {}
    for r in parts:
        if r is None: continue
        events += r[0]; sway.update(r[3])
        for k in PHASES: table[k]["n"] += r[1][k]["n"]; [table[k][q].extend(r[1][k][q]) for q in ("slide", "out", "turn", "sink")]
        for k, z in r[2].items(): limits.setdefault(k, []).extend(z)
    return events, table, limits, sway
def main():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool: events, table, limits, sway = together(pool.map(one, range(len(who["who"]))))
    L = []; say = lambda s="": (L.append(s), print(s))
    say(f"{len(A) / HZ / 60:.0f} person-minutes of {len({int(q) for q in A[:, 1]})} people, {A[:, 0].max() / 60 - 5:.0f} seconds of the village\n")
    say(f"{'phase':22}{'seconds':>8}{'standing foot slides, cm/s':>30}{'body turns, deg/s':>20}{'push outside the soles, cm':>30}"); say(f"{'':22}{'':>8}{'usual':>16}{'95%':>8}{'most':>6}{'95%':>14}{'most':>6}{'usual':>16}{'95%':>8}")
    for ph in PHASES[:-1]:
        T = table[ph]
        if T["n"] > 10: s_, o, u = np.array(T["slide"]) * 100, np.array(T["out"]) * 100, np.array(T["turn"]); say(f"{ph:22}{T['n'] / HZ:8.0f}{np.median(s_):16.1f}{np.percentile(s_, 95):8.0f}{s_.max():6.0f}{np.percentile(u, 95):14.0f}{u.max():6.0f}{max(np.median(o), 0):16.0f}{max(np.percentile(o, 95), 0):8.0f}")
    say("\nworst of each kind (slide: how far the better foot slid; twist: how far a standing foot turned on the ground)")
    for kind_ in ("setting off", "stopping", "corner", "turning on the spot", "pushed aside", "foot off its ground"):
        E = [e for e in events if e["kind"] == kind_]
        if not E: say(f"\n{kind_}: none"); continue
        key = dict(corner=lambda e: e["per_step"] + e["slide"], **{"turning on the spot": lambda e: e["twist"], "foot off its ground": lambda e: abs(float(e["note"].split()[0]))}).get(kind_, lambda e: e["slide"]); E.sort(key=key, reverse=True); g = lambda q: np.array([e[q] for e in E if e[q] is not None], float); say(f"\n{kind_}: {len(E)} times; slides {np.median(g('slide')):.0f} cm usually, turns {np.median(g('angle')):.0f} degrees with {np.median(g('steps')):.0f} steps, fastest {np.median(g('peak')):.0f} degrees a second; push outside the soles by {np.median(g('out')) if len(g('out')) else 0:.0f} cm")
        for e in E[:5]: say(f"   {e['who']:11} at {e['t'][0]:6.1f} s ({e['x']}, {e['z']}) {e['clip']:8} slides {e['slide']:5.1f} cm, foot twists {e['twist']:4.0f}, body turns {e['angle']:4.0f} degrees with {e['steps']} steps, at most {e['peak']:4.0f} degrees a second, {e['speed']:.2f} m/s, push outside by {e['out']} cm {e['note']}")
    say("\njoints: furthest beyond what people can do (minus: that much room left)")
    for q, z in limits.items(): z.sort(reverse=True); o, n_, val, t_, ph, c_, share = z[0]; say(f"   {q:11}{o:+6.0f} degrees: {n_} {val:.0f} at {t_} s ({ph}, {c_}), {share}% of the time")
    say("\nside sway of the hips in steady walking, cm from edge to edge: " + ", ".join(f"{k} {q:.1f}" for k, q in sorted(sway.items(), key=lambda w: -w[1])))
    (D / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8"); (D / "events.json").write_text(json.dumps(events))
    if "--cuts" in sys.argv:
        # The worst of every kind, each person once a kind, no two at the same time.
        want, cuts = int(sys.argv[sys.argv.index("--cuts") + 1]), []; pools = {k: [e for e in events if e["kind"] == k] for k in ("stopping", "corner", "setting off", "turning on the spot", "pushed aside", "foot off its ground")}; keys = {"corner": lambda e: e["per_step"] + e["slide"], "turning on the spot": lambda e: e["twist"], "foot off its ground": lambda e: abs(float(e["note"].split()[0]))}
        for r in range(3):
            for k, E in pools.items():
                for e in sorted(E, key=keys.get(k, lambda e: e["slide"]), reverse=True):
                    a, b = e["t"][0] - 1.1, e["t"][1] + 1.0
                    if len(cuts) < want and a > 0 and sum(c["kind"] == k for c in cuts) <= r and all(c["kind"] != k or c["name"] != e["who"] for c in cuts) and all(b < c["from"] - .1 or a > c["to"] + .1 for c in cuts): cuts.append({"who": e["index"], "from": round(a, 2), "to": round(b, 2), "kind": k, "name": e["who"], "event": e}); break
        if not cuts: return
    cuts.sort(key=lambda c: c["from"]); (root / "dev/live_cuts.json").write_text(json.dumps(dict(cuts=[dict(who=c["who"], **{"from": c["from"], "to": c["to"]}) for c in cuts]))); (D / "cuts.json").write_text(json.dumps(cuts, indent=1)); print(len(cuts), "moments for the film, the last ends at", cuts[-1]["to"], "s")
if __name__ == "__main__": main()

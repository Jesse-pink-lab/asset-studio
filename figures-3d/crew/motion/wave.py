"""His greeting: a man's wave made for games, from Microsoft's Rocketbox library (MIT licence, third_party/rocketbox/LICENSE.md), on his bones.

node tools/fbxread.mjs ../build/rb/NAME.json ../../third_party/rocketbox/NAME.fbx 60      (in crew/play) reads the library's files: m_wave_01 and, for the way its bones stand, Male_Adult_01
python crew/motion/wave.py look            the wave in numbers: when the hand goes up, how often and how far it swings, how fast
python crew/motion/wave.py                 -> crew/play/assets/wave.json (60 pictures a second; turns of every joint towards its parent)

Looked at as well and left aside: Carnegie Mellon's waves (hands without fingers, flapping wrists), waves made from words by NVIDIA Kimodo (elbow too high, stiff hand), and three films of people waving
(Natural Hand Gestures, CC BY 4.0) that show how it goes at close range: elbow low, palm to the other one, two or three sweeps, over in two seconds.
"""
import json, sys; from pathlib import Path; import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp
from scipy.ndimage import gaussian_filter1d as soft
here = Path(__file__).resolve().parent; crew = here.parent; root = crew.parent; sys.path[:0] = [str(here)]
import build as hold
from build import JOINTS, PARENT, ID, unit
def between(a, b):
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float)); ax = np.cross(a, b); s = np.linalg.norm(ax); return Ro.from_rotvec(ax / s * np.arctan2(s, a @ b)) if s > 1e-8 else Ro.identity()
BIP = dict(hips="Pelvis", spine="Spine", chest="Spine1", chest2="Spine2", neck="Neck", head="Head", **{a + s: f"{s}_{b}" for s in "LR" for a, b in (("clav", "Clavicle"), ("arm", "UpperArm"), ("fore", "Forearm"), ("hand", "Hand"), ("thigh", "Thigh"), ("shin", "Calf"), ("foot", "Foot"), ("toe", "Toe0"))})
def rocket(name):
    """A movement of Microsoft's Rocketbox library (MIT), read out by play/tools/fbxread.mjs. How its bones stand against the body comes from one of the library's own figures, in the pose it was bound in."""
    d = json.loads((crew / "build/rb" / f"{name}.json").read_text()); a = json.loads((crew / "build/rb/Male_Adult_01.json").read_text())["bind"]; ix = {n: i for i, n in enumerate(d["names"])}; Q = np.array(d["Q"]).reshape(len(d["Q"]), -1, 4); P = np.array(d["P"]).reshape(len(d["P"]), -1, 3); REST, FLOOR = hold.body()
    at = lambda j: np.array(a["Bip01_" + BIP[j]][0]); left = unit(at("armL") - at("armR")); up = unit(at("neck") - at("hips")); up = unit(up - left * (up @ left)); fwd = np.cross(left, up); M = Ro.from_matrix(np.stack([left, up, fwd]))      # their axes as they stand bound -> ours (his left, up, ahead)
    mine = lambda b, c: REST[ID[c]] - REST[ID[b]]; A = {n: Ro.identity() for n in JOINTS}; their = lambda b, c: M.apply(at(c) - at(b))
    for s in "LR":
        A["arm" + s] = between(mine("arm" + s, "fore" + s), their("arm" + s, "fore" + s)); A["fore" + s] = between(mine("fore" + s, "hand" + s), their("fore" + s, "hand" + s)); A["hand" + s] = A["fore" + s]; A["thigh" + s] = between(mine("thigh" + s, "shin" + s), their("thigh" + s, "shin" + s)); A["shin" + s] = between(mine("shin" + s, "foot" + s), their("shin" + s, "foot" + s))
    n = len(Q); W = np.zeros((n, 22, 4))
    for i, j in enumerate(JOINTS): b = "Bip01_" + BIP[j]; W[:, i] = (M * Ro.from_quat(Q[:, ix[b]]) * Ro.from_quat(a[b][1]).inv() * M.inv() * A[j]).as_quat()
    unit_ = np.linalg.norm(REST[ID["shinL"]] - REST[ID["thighL"]]) / np.linalg.norm(at("shinL") - at("thighL")); hip = M.apply(P[:, ix["Bip01_Pelvis"]]) * unit_; f = Ro.from_quat(W[:, 0]).apply([0, 0, 1.]) + Ro.from_quat(W[:, 3]).apply([0, 0, 1.]); turn = Ro.from_rotvec([0, -np.median(np.unwrap(np.arctan2(f[:, 0], f[:, 2]))), 0])
    for i in range(22): W[:, i] = (turn * Ro.from_quat(W[:, i])).as_quat()
    return W, turn.apply(hip - hip[0]) + hip[0], REST
def places(W, REST):
    off = REST - np.where(np.array(PARENT)[:, None] >= 0, REST[np.maximum(PARENT, 0)], 0); P = np.zeros((len(W), 22, 3))
    for i in range(1, 22): P[:, i] = P[:, PARENT[i]] + Ro.from_quat(W[:, PARENT[i]]).apply(off[i])
    return P
def look():
    names = sys.argv[2:] or ["m_wave_01"]
    for n in names:
        W, hip, REST = rocket(n); P = places(W, REST); T = len(W); sh, el, ha = P[:, ID["armR"]], P[:, ID["foreR"]], P[:, ID["handR"]]; shL, haL = P[:, ID["armL"]], P[:, ID["handL"]]
        for s, a, h in (("R", sh, ha), ("L", shL, haL)):
            up = h[:, 1] - a[:, 1]; high = up > -.12
            if high.sum() < 10: continue
            t0, t1 = np.nonzero(high)[0][[0, -1]]; x = (h[:, 0] - a[:, 0]) * (-1 if s == "R" else 1); xs = soft(x, 1.5); d = np.sign(np.gradient(xs)); ch = [i for i in range(t0 + 1, t1) if d[i] != d[i - 1]]; sw = [round(float(abs(xs[b] - xs[a_]) * 100)) for a_, b in zip(ch[:-1], ch[1:])]; per = [round((b - a_) / 60, 2) for a_, b in zip(ch[:-1], ch[1:])]
            v = np.linalg.norm(np.gradient(soft(h, 1, axis=0), axis=0), axis=1) * 60; drift = np.linalg.norm((hip[-1] - hip[0])[[0, 2]])
            print(f"{n} {T / 60:4.1f} s  hand {s} up {t0 / 60:.2f}-{t1 / 60:.2f} s  highest {up.max() * 100:+.0f} cm over the shoulder  swings cm {sw}  s {per}  fastest {v.max():.1f} m/s  he moves {drift:.2f} m", flush=True)
def local(W):
    """Turns towards the parent."""
    q = W.copy()
    for i in range(1, 22): q[:, i] = (Ro.from_quat(W[:, PARENT[i]]).inv() * Ro.from_quat(W[:, i])).as_quat()
    for t in range(1, len(q)): q[t] *= np.where((q[t] * q[t - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    return q
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
def fingers(name):
    """How far every joint of the right hand's fingers is bent, picture by picture, in degrees from our man's resting hand: [T, 5, 3]. Measured as angles between the bones, so that the two hands need not be built alike."""
    d = json.loads((crew / "build/rb" / f"{name}.json").read_text()); ix = {n: i for i, n in enumerate(d["names"])}; P = np.array(d["P"]).reshape(len(d["P"]), -1, 3); j = json.loads((crew / "play/assets/rescuer.json").read_text()); own = {n: np.array(p) for n, p in zip(j["bones"], j["rest"])}
    def bends(w, K, side):      # w: wrist, K: per finger the places of knuckle, middle joint, last joint and (theirs only) the tip; side: from the little finger's knuckle to the index finger's
        out = []
        for f, p in enumerate(K):
            dirs = [unit(p[0] - w)] + [unit(b - a) for a, b in zip(p[:-1], p[1:])]; ax = unit(side - dirs[0] * (side * dirs[0]).sum(-1, keepdims=True)); out.append([np.degrees(np.arctan2((np.cross(a, b) * ax).sum(-1), (a * b).sum(-1))) for a, b in zip(dirs[:-1], dirs[1:])])
        return out
    at = lambda n: P[:, ix["Bip01_R_" + n]]; theirs = bends(at("Hand"), [[at(f"Finger{f}"), at(f"Finger{f}1"), at(f"Finger{f}2"), at(f"Finger{f}Nub")] for f in range(5)], unit(at("Finger1") - at("Finger4"))); ours = bends(own["handR"], [[own[f"{f}{k}R"] for k in (1, 2, 3)] for f in FINGERS], unit(own["index1R"] - own["pinky1R"])); out = np.zeros((len(P), 5, 3)); s = np.sign(np.mean([t[1].mean() for t in theirs[1:]]) or 1)
    for f in range(5):
        for k in range(3): out[:, f, k] = s * theirs[f][k] - (np.sign(np.mean([o[1] for o in ours[1:]]) or 1) * ours[f][k] if k < 2 else 14)      # our bones end at the last joint: its rest bend is taken as fourteen degrees
    return out
def main(name="m_wave_01", a=.12, b=2.55, lower=20.0):
    """Cut out from hanging arm to hanging arm. The elbow comes down by some degrees while the arm is up: he greets somebody three metres away, not across a harbour."""
    W, hip, REST = rocket(name); P = places(W, REST); el, sh = P[:, ID["foreR"]], P[:, ID["armR"]]; ua = unit(el - sh); off = np.degrees(np.arccos(np.clip(-ua[:, 1], -1, 1))); k = np.clip((off - 35) / 55, 0, 1); k = soft(k * k * (3 - 2 * k), 4); ax = np.cross(np.tile([0, -1., 0], (len(ua), 1)), ua); ax = unit(ax); W = W.copy(); W[:, ID["armR"]] = (Ro.from_rotvec(ax * np.radians(-lower * k)[:, None]) * Ro.from_quat(W[:, ID["armR"]])).as_quat(); q = local(W); F = fingers(name); q = soft(q, 1.0, axis=0); hip = soft(hip, 2.0, axis=0); F = soft(F, 1.2, axis=0)
    # He sweeps twice and then holds the hand still for half a second. What the arm does slowly (up, held, down) stays as recorded; what it does quickly, the sweep, is taken off, and its best stretch, from one inward turn to the next,
    # goes on through the hold, a little slower than he did it (2.8 instead of 3.5 a second: people greet with 1.5 to 3) and dying away.
    n = len(q); t = np.arange(n) / 60; arm = [ID[j] for j in ("clavR", "armR", "foreR", "handR")]; T0, T1, SLOW = .76, 1.04, .355; END = T0 + 2.5 * SLOW + .02; slow = soft(q, 8, axis=0); slow /= np.linalg.norm(slow, axis=2, keepdims=True); at = lambda A, x: np.stack([np.interp(x * 60, np.arange(n), c) for c in A.reshape(n, -1).T], 1).reshape(-1, *A.shape[1:]); ease = lambda z: (lambda z: z * z * (3 - 2 * z))(np.clip(z, 0, 1)); go = ease((t - T0 + .03) / .06) * (1 - ease((t - END + .06) / .16)); phase = np.clip(t - T0, 0, None) / SLOW; die = 1 - .30 * np.clip((t - T0) / (END - T0), 0, 1)
    for j in arm:
        fast = (Ro.from_quat(slow[:, j]).inv() * Ro.from_quat(q[:, j])).as_rotvec(); c = np.linspace(T0, T1, 41); one = at(fast, c); one = one - np.linspace(0, 1, 41)[:, None] * (one[-1] - one[0]); one = one - (one.max(0) + one.min(0)) / 2 * .5; again = np.stack([np.interp(phase % 1, np.linspace(0, 1, 41), one[:, k]) for k in range(3)], 1) * die[:, None]; mix = fast * (1 - go[:, None]) + again * go[:, None]; q[:, j] = (Ro.from_quat(slow[:, j]) * Ro.from_rotvec(soft(mix, 1.0, axis=0))).as_quat()
    # The elbow is no hinge: it gives way against the hand, by three degrees, and the shoulder goes along a little
    give = go * die * np.cos(2 * np.pi * phase - .55); q[:, ID["armR"]] = (Ro.from_rotvec(np.stack([0 * give, .035 * give, -.055 * give], 1)) * Ro.from_quat(q[:, ID["armR"]])).as_quat(); q[:, ID["clavR"]] = (Ro.from_rotvec(np.stack([0 * give, 0 * give, -.020 * give], 1)) * Ro.from_quat(q[:, ID["clavR"]])).as_quat()
    # The fingers open together on the way up and stay open: all of them as he holds them on the average, with a third of his own play. (His ring and little finger came late, which looked like a sign, and curled to a claw on the way down.)
    up = ease((t - .28) / .26) * (1 - ease((t - 1.72) / .50)); held = F[int(.75 * 60):int(1.55 * 60)].mean(0) + [[0, 0, 0], [5, 5, 3], [4, 7, 4], [6, 8, 5], [8, 9, 5]]; rest_ = np.array([[0, 0, 0], [2, 5, 3], [6, 9, 5], [11, 13, 7], [15, 16, 9]], float); play = soft(F - soft(F, 9, axis=0), 1, axis=0) * .33; F = rest_ + (held + play - rest_) * up[:, None, None]
    # ... and they trail a little behind the hand: degrees to the side
    wd = [Ro.from_quat(q[:, 0])]
    for i in range(1, 22): wd.append(wd[PARENT[i]] * Ro.from_quat(q[:, i]))
    tip = wd[ID["handR"]].apply(unit(REST[ID["handR"]] - REST[ID["foreR"]])); tilt = np.degrees(np.arctan2(tip[:, 0], np.maximum(tip[:, 1], .2))); drag = np.clip((tilt - np.interp(t - .055, t, tilt)) * .42, -8, 8) * up; s = slice(int(a * 60), int(b * 60) + 1); q, hip, F, drag = q[s], hip[s], F[s], soft(drag, 1.5)[s]; q /= np.linalg.norm(q, axis=2, keepdims=True); print("hand leans inward, degrees, every 0.05 s from 0.6 s:", tilt[36:108:3].round().astype(int).tolist()); use = ["hips", "spine", "chest", "chest2", "neck", "head", "clavL", "armL", "foreL", "handL", "clavR", "armR", "foreR", "handR"]; out = dict(fps=60, n=len(q), joints=use, q=[[round(float(x), 4) for x in t.ravel()] for t in q[:, [ID[j] for j in use]]], hip=(hip - hip[0]).round(4).tolist(), fingers=F.reshape(len(F), -1).round(1).tolist(), drag=drag.round(2).tolist(), source="Microsoft Rocketbox, m_wave_01, MIT licence"); (crew / "play/assets/wave.json").write_text(json.dumps(out)); wd = [Ro.from_quat(q[:, 0])]; 
    for i in range(1, 22): wd.append(wd[PARENT[i]] * Ro.from_quat(q[:, i]))
    P = places(np.stack([r.as_quat() for r in wd], 1), REST); h = P[:, ID["handR"]] - P[:, ID["armR"]]; v = np.linalg.norm(np.diff(h, axis=0), axis=1) * 60; tip = wd[ID["handR"]].apply([-.08, -.13, 0]); print("fastest hand", round(float(v.max()), 2), "m/s; hand leans in, by tenths of a second:", (tip[::6, 0] * 100).round(1).tolist()); print(name, len(q), "pictures,", round((crew / "play/assets/wave.json").stat().st_size / 1e3), "kB; hand at most", round(float(h[:, 1].max() * 100)), "cm over the shoulder; fingers bent, degrees, arm up:", F[len(F) // 2].round().tolist(), "hanging:", F[0].round().tolist()); return W, hip, REST
def raw():
    """Candidates as they are, for tools/wavelook.mjs -> crew/build/waves/NAME.json"""
    out = crew / "build/waves"; out.mkdir(exist_ok=True)
    for n in sys.argv[2:]: W, hip, REST = rocket(n); q = local(W); (out / f"{n}.json").write_text(json.dumps(dict(n=len(q), q=q.round(5).tolist(), hip=(hip - hip[0]).round(4).tolist()))); print(n, len(q))
if __name__ == "__main__":
    if "look" in sys.argv: look()
    if "raw" in sys.argv: raw()
    if len(sys.argv) == 1: main()

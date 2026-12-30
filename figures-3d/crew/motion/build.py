"""Carries HOLD's recordings (third_party/hold, CC BY 4.0) over to his bones and packs them for the controller.

python crew/motion/build.py look            what is in the takes: speeds, turns, stretches of standing
python crew/motion/build.py                 -> crew/play/assets/moves.bin and moves.json (60 pictures a second; layout: root x z yaw, hips, 22 turns, contacts)

HOLD stands in a T-pose with all joint axes along the world's (X right, Y ahead, Z up), so a joint's turn in the world can be taken over as it is; only the arms start 58 degrees higher than ours.
"""
import json, sys; from pathlib import Path; import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp
from scipy.ndimage import gaussian_filter1d as soft, median_filter
here = Path(__file__).resolve().parent; crew = here.parent; root = crew.parent; BVH = root / "third_party/hold/bvh"; CACHE = crew / "build"
JOINTS = ["hips", "spine", "chest", "chest2", "neck", "head", "clavL", "armL", "foreL", "handL", "clavR", "armR", "foreR", "handR", "thighL", "shinL", "footL", "toeL", "thighR", "shinR", "footR", "toeR"]; PARENT = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 3, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20]; ID = {n: i for i, n in enumerate(JOINTS)}
FROM = dict(hips="Hips", spine="Spine1", chest="Spine2", chest2="Spine3", neck="Neck1", head="Head", clavL="LeftShoulder", armL="LeftArm", foreL="LeftForeArm", handL="LeftHand", clavR="RightShoulder", armR="RightArm", foreR="RightForeArm", handR="RightHand", thighL="LeftUpLeg", shinL="LeftLeg", footL="LeftFoot", toeL="LeftToeBase", thighR="RightUpLeg", shinR="RightLeg", footR="RightFoot", toeR="RightToeBase")
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True); wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
def body():
    """His bones as the page has them: written by crew/export.py."""
    j = json.loads((crew / "play/assets/rescuer.json").read_text()); return np.array(j["rest"])[:22], j["floor"]
def read(name):
    c = CACHE / f"hold_{name}.npz"
    if c.exists(): d = np.load(c, allow_pickle=True); return d["G"], d["P"], list(d["names"])
    head, move = (BVH / f"{name}.bvh").read_text().split("MOTION"); names, par, off, ch, st, end = [], [], [], [], [], False
    for l in head.splitlines():
        w = l.split()
        if not w: continue
        if w[0] in ("ROOT", "JOINT"): names.append(w[1]); par.append(st[-1] if st else -1); off.append([0, 0, 0]); ch.append([])
        elif w[0] == "End": end = True
        elif w[0] == "{": st.append(-9 if end else len(names) - 1)
        elif w[0] == "}": st.pop(); end = False
        elif w[0] == "OFFSET" and not end: off[-1] = [float(q) for q in w[1:4]]
        elif w[0] == "CHANNELS": ch[-1] = w[2:]
    m = move.split("\n", 3); n = int(m[1].split()[1]); dt = float(m[2].split()[2]); X = np.fromstring(m[3], sep=" ", dtype=np.float64).reshape(n, -1); step = round(1 / 60 / dt); X = X[::step]; n = len(X); G = np.zeros((n, len(names), 4)); P = np.zeros((n, len(names), 3)); col = 0
    for j in range(len(names)):
        R = Ro.identity(n); p = np.tile(np.array(off[j], float), (n, 1))
        for k in ch[j]:
            v = X[:, col]; col += 1
            if k.endswith("position"): p[:, "XYZ".index(k[0])] = v
            else: a = np.zeros((n, 3)); a[:, "XYZ".index(k[0])] = np.radians(v); R = R * Ro.from_rotvec(a)
        if par[j] < 0: Gr, P[:, j] = R, p
        else: up = Ro.from_quat(G[:, par[j]]); Gr = up * R; P[:, j] = P[:, par[j]] + up.apply(p)
        G[:, j] = Gr.as_quat()
    np.savez_compressed(c, G=G.astype(np.float32), P=P.astype(np.float32), names=np.array(names)); return G, P, names
M = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0.]])      # theirs (right, ahead, up) -> ours (his left, up, ahead)
def carry(name, REST, FLOOR):
    """One take on his bones: hips' place, turns of all joints towards the parent, everything in the world."""
    G, P, names = read(name); ix = {n: i for i, n in enumerate(names)}; n = len(G); Mr = Ro.from_matrix(M); W = {}
    for k in JOINTS: W[k] = Mr * Ro.from_quat(G[:, ix[FROM[k]]]) * Mr.inv()
    mid = lambda a, b: Ro.from_quat(unit(Ro.from_quat(G[:, ix[a]]).as_quat() * np.sign((G[:, ix[a]] * G[:, ix[b]]).sum(1, keepdims=True)) + G[:, ix[b]]))
    W["spine"] = Mr * mid("Spine", "Spine1") * Mr.inv(); W["neck"] = Mr * mid("Neck", "Neck1") * Mr.inv(); off = REST - np.where(np.array(PARENT)[:, None] >= 0, REST[np.maximum(PARENT, 0)], 0)
    for s, sg in (("L", 1), ("R", -1)):      # our arms rest 32 degrees from the plumb line, theirs lie level
        a = Ro.from_euler("z", sg * 58, degrees=True)
        for k in ("arm", "fore", "hand"): W[k + s] = W[k + s] * a
        for k, c in (("thigh", "shin"), ("shin", "foot")): v = unit(off[ID[c + s]]); down = np.array([0, -1., 0]); ax = np.cross(v, down); W[k + s] = W[k + s] * Ro.from_rotvec(unit(ax) * np.arccos(np.clip(v @ down, -1, 1)) if np.linalg.norm(ax) > 1e-6 else ax * 0)
    # Their soles lie tilted in the rest pose: what the foot does while it stands still is what flat means.
    for s in "LR":
        still = np.linalg.norm(np.gradient(P[:, ix[FROM["foot" + s]]], axis=0), axis=1) * 60 < .12; still = still if still.sum() > 30 else np.ones(n, bool)
        for k in ("foot", "toe"):
            for _ in range(2): f = W[k + s].apply([0, 0, 1.])[still]; r = W[k + s].apply([1., 0, 0])[still]; W[k + s] = W[k + s] * Ro.from_rotvec([-np.median(np.arcsin(np.clip(-f[:, 1], -1, 1))), 0, 0]) * Ro.from_rotvec([0, 0, -np.median(np.arcsin(np.clip(r[:, 1], -1, 1)))])
    # Standing at ease is upright for him; their spine joints read some degrees of stoop then, always the same.
    z = ease_(REST, FLOOR)
    for k in ("hips", "spine", "chest", "chest2"): W[k] = W[k] * Ro.from_rotvec([-z[k], 0, 0])
    # the gaze is level on the whole
    f = W["head"].apply([0, 0, 1.]); pit = np.degrees(np.arcsin(-f[:, 1])); W["head"] = W["head"] * Ro.from_euler("x", -np.median(pit) + 4, degrees=True); f = W["neck"].apply([0, 0, 1.]); pit = np.degrees(np.arcsin(-f[:, 1])); W["neck"] = W["neck"] * Ro.from_euler("x", (-np.median(pit) + 14) * .6, degrees=True)
    leg = np.linalg.norm(off[ID["shinL"]]) + np.linalg.norm(off[ID["footL"]]); theirs = .43841 + .41267; k = leg / theirs; hj = (P[:, ix["LeftUpLeg"]] + P[:, ix["RightUpLeg"]]) / 2 @ M.T * k; hoff = (off[ID["thighL"]] + off[ID["thighR"]]) / 2; hip = hj - W["hips"].apply(hoff); return hip, W, off
EASE = {}
def ease_(REST, FLOOR):
    if not EASE:
        G, P, names = read("shuffle_start"); ix = {n: i for i, n in enumerate(names)}; Mr = Ro.from_matrix(M)
        for k, js in (("hips", ["Hips"]), ("spine", ["Spine", "Spine1"]), ("chest", ["Spine2"]), ("chest2", ["Spine3"])): EASE[k] = float(np.mean([np.median(np.arcsin(-(Mr * Ro.from_quat(G[:, ix[j]]) * Mr.inv()).apply([0, 0, 1.])[:, 1])) for j in js])) - dict(hips=0, spine=0, chest=.01, chest2=.03)[k]
        print("stoop taken out, degrees", {k: round(float(np.degrees(v)), 1) for k, v in EASE.items()})
    return EASE
def fk(hip, W, off):
    P = {JOINTS[0]: hip}
    for i in range(1, 22): p = JOINTS[PARENT[i]]; P[JOINTS[i]] = P[p] + W[p].apply(off[i])
    return P
def legs(P, W, off, s, goal):
    """The leg reaches for a new place of the ankle and keeps its bend."""
    a, b, c = P["thigh" + s], P["shin" + s], P["foot" + s]; l1, l2 = np.linalg.norm(off[ID["shin" + s]]), np.linalg.norm(off[ID["foot" + s]]); d = goal - a; L = np.linalg.norm(d, axis=1); mx = (l1 + l2) * .9985; L2 = np.minimum(L, mx); u = d / L[:, None]; bend = (b - a) - ((b - a) * u).sum(1, keepdims=True) * u; fw = W["thigh" + s].apply([0, 0, 1.]); fw = fw - (fw * u).sum(1, keepdims=True) * u; bend = unit(bend + fw * .02); ca = np.clip((l1 ** 2 + L2 ** 2 - l2 ** 2) / (2 * l1 * L2), -1, 1); sa = np.sqrt(1 - ca ** 2); nb = a + l1 * (ca[:, None] * u + sa[:, None] * bend); nc = a + u * L2[:, None]
    def turn(v, w): v, w = unit(v), unit(w); ax = np.cross(v, w); an = np.arctan2(np.linalg.norm(ax, axis=1), (v * w).sum(1)); return Ro.from_rotvec(ax / (np.linalg.norm(ax, axis=1, keepdims=True) + 1e-12) * an[:, None])
    r1 = turn(b - a, nb - a); W["thigh" + s] = r1 * W["thigh" + s]; r2 = turn(r1.apply(c - b), nc - nb); W["shin" + s] = r2 * r1 * W["shin" + s]
def runs(c, val, most):
    """Short gaps close, short flickers go."""
    c = c.copy(); i = 0
    while i < len(c):
        if c[i] == val:
            j = i
            while j < len(c) and c[j] == val: j += 1
            if j - i <= most and i > 0 and j < len(c): c[i:j] = not val
            i = j
        else: i += 1
    return c
def take(name, REST, FLOOR, SOLE):
    hip, W, off = carry(name, REST, FLOOR); n = len(hip); hip = np.stack([soft(median_filter(hip[:, k], 3), .8) for k in range(3)], 1)
    P = fk(hip, W, off); drop = SOLE["heel"][1]; spot = dict(heel=lambda P, s: P["foot" + s] + W["foot" + s].apply([0, drop, SOLE["heel"][2]]), ball=lambda P, s: P["toe" + s] + W["toe" + s].apply([0, drop - off[ID["toeL"]][1], 0]))
    low = np.minimum.reduce([spot[w](P, s)[:, 1] for w in spot for s in "LR"]); hip[:, 1] -= np.percentile(low, 30); P = fk(hip, W, off); con = {}
    for s in "LR":
        for w in spot: q = spot[w](P, s); v = np.linalg.norm(np.gradient(q, axis=0), axis=1) * 60; c = (v < .42) & (q[:, 1] < .045); con[w + s] = runs(runs(c, False, 3), True, 4)
    # A foot that stands, stands still: the drift of a stance is taken out, and nothing of a sole goes below the ground.
    for s in "LR":
        h, b = con["heel" + s], con["ball" + s]; st = h | b; O = np.full((n, 3), np.nan); H, Bq = spot["heel"](P, s), spot["ball"](P, s); i = 0
        while i < n:
            if not st[i]: i += 1; continue
            j = i
            while j < n and st[j]: j += 1
            for q, k in ((Bq, b[i:j]), (H, h[i:j] & ~b[i:j])):
                if k.any():
                    t = np.nonzero(k)[0] + i; w = 40 if j - i > 80 else 10 ** 9
                    for u in t: near = t[np.abs(t - u) <= w]; m = q[near].mean(0); O[u] = [m[0] - q[u, 0], -q[u, 1], m[2] - q[u, 2]]
            i = j
        g = np.isfinite(O[:, 0])
        if not g.any(): continue
        t = np.arange(n); O = np.stack([soft(np.interp(t, t[g], O[g, k]), 2.2) for k in range(3)], 1); goal = P["foot" + s] + O; lo = np.minimum(H[:, 1], Bq[:, 1]) + O[:, 1]; goal[:, 1] += np.maximum(-lo, 0); legs(P, W, off, s, goal)
    P = fk(hip, W, off); return hip, W, P, con
def rooted(hip, W):
    """The point on the ground he moves by, and his heading: smooth, without the sway of the steps."""
    f = W["hips"].apply([0, 0, 1.]) + W["chest2"].apply([0, 0, 1.]); y = np.unwrap(np.arctan2(f[:, 0], f[:, 2])); return soft(hip[:, 0], 9), soft(hip[:, 2], 9), soft(y, 9)
def look():
    REST, FLOOR = body()
    for f in sorted(BVH.glob("*.bvh")):
        G, P, names = read(f.stem); ix = {n: i for i, n in enumerate(names)}; h = P[:, ix["Hips"]] @ M.T; v = np.linalg.norm(np.gradient(soft(h, 6, axis=0), axis=0)[:, [0, 2]], axis=1) * 60; q = Ro.from_quat(G[:, ix["Hips"]]).apply([0, 1., 0]); y = np.unwrap(np.arctan2(-q[:, 0], q[:, 1])); w = np.degrees(np.abs(np.gradient(soft(y, 6)))) * 60; still = v < .06; i, best = 0, []
        while i < len(v):
            if not still[i]: i += 1; continue
            j = i
            while j < len(v) and still[j]: j += 1
            if j - i > 90: best.append((round(i / 60, 1), round(j / 60, 1)))
            i = j
        print(f"{f.stem:42s} {len(v) / 60:6.1f} s  speed {np.percentile(v, [10, 50, 90]).round(2)}  turning {np.percentile(w, [50, 95]).round()} deg/s  stands {best[:7]}", flush=True)
def even_arms(q, kind):
    """The recorded people carry one hand 4 to 8 cm higher than the other, all the time. Both arms get the same middle posture; the swing itself stays as it was recorded."""
    flip = lambda r: Ro.from_quat(r.as_quat() * [1, -1, -1, 1]); q = q.copy(); share = .35 if kind == "run" else .5      # running, the hands stay nearer to the higher one
    for j in ("clav", "arm", "fore", "hand"):
        l, r = ID[j + "L"], ID[j + "R"]; L, R = Ro.from_quat(q[:, l]), Ro.from_quat(q[:, r]); a, b = L.mean(), R.mean(); m = Ro.concatenate([a, flip(b)]).mean(weights=[1 - share, share]); g = 1.0 if j == "hand" else dict(go=1.35, run=1.12).get(kind, 1.0); more = lambda D: Ro.from_rotvec(D.as_rotvec() * g); q[:, l], q[:, r] = (m * more(a.inv() * L)).as_quat(), (flip(m) * more(b.inv() * R)).as_quat()      # the recorded people walk slowly and hardly swing their arms: a third more
    return q
# take, from, to (seconds), what it is good for
PLAN = json.loads((here / "plan.json").read_text()) if (here / "plan.json").exists() else []
def main():
    REST, FLOOR = body(); off = REST - np.where(np.array(PARENT)[:, None] >= 0, REST[np.maximum(PARENT, 0)], 0); foot = REST[ID["footL"]]; SOLE = dict(heel=[0.0, FLOOR - foot[1], -.058], ball=[off[ID["toeL"]][0], FLOOR - foot[1], off[ID["toeL"]][2]], tip=[off[ID["toeL"]][0], FLOOR - foot[1], .222]); clips, RT, HP, QT, CN = [], [], [], [], []; done = {}; n = 0
    for name, a, b, kind in PLAN:
        if name not in done: done[name] = take(name, REST, FLOOR, SOLE)
        hip, W, P, con = done[name]; x, z, y = rooted(hip, W); a, b = int(a * 60), min(int(b * 60), len(x)); s = slice(a, b); inv = Ro.from_rotvec(np.stack([0 * y[s], -y[s], 0 * y[s]], 1)); q = []; L = {k: W[k][s] for k in JOINTS}
        for i, k in enumerate(JOINTS): q.append((inv * L[k] if PARENT[i] < 0 else L[JOINTS[PARENT[i]]].inv() * L[k]).as_quat())
        q = even_arms(np.stack(q, 1), kind); rel = np.stack([hip[s, 0] - x[s], hip[s, 1] - FLOOR * 0, hip[s, 2] - z[s]], 1); rel = inv.apply(rel); q = q * np.where(q[..., 3:] < 0, -1, 1); fast = (np.linalg.norm(Ro.from_quat((Ro.from_quat(q[:-1].reshape(-1, 4)).inv() * Ro.from_quat(q[1:].reshape(-1, 4))).as_quat()).as_rotvec(), axis=1) * 60 > 25).sum(); clips.append(dict(name=name, set=kind, start=n, len=b - a)); n += b - a; RT.append(np.stack([x[s], z[s], y[s]], 1)); HP.append(rel); QT.append(q[..., :3]); CN.append(sum((con[w + d][s].astype(np.uint8) << k) for k, (w, d) in enumerate((("heel", "L"), ("ball", "L"), ("heel", "R"), ("ball", "R")))))
        if fast: print(name, "fast joints", fast)
    rt = np.concatenate(RT).astype(np.float32); hp = np.round(np.concatenate(HP) * 16000).astype(np.int16); qt = np.round(np.concatenate(QT) * 32767).astype(np.int16); cn = np.concatenate(CN).astype(np.uint8); out = crew / "play/assets"; (out / "moves.bin").write_bytes(rt.tobytes() + hp.tobytes() + qt.reshape(len(qt), -1).tobytes() + cn.tobytes()); leg = np.linalg.norm(off[ID["shinL"]]) + np.linalg.norm(off[ID["footL"]]); (out / "moves.json").write_text(json.dumps(dict(fps=60, n=n, clips=clips, off=off.round(5).tolist(), sole=SOLE, legLen=float(leg)))); by = {}
    for c in clips: by[c["set"]] = by.get(c["set"], 0) + c["len"] / 60
    print(n, "pictures", {k: round(v, 1) for k, v in by.items()}, "seconds,", round((out / "moves.bin").stat().st_size / 1e6, 2), "MB; standing height of the hips", round(float(np.median(np.concatenate(HP)[:, 1])), 3), "his", round(float(REST[0][1] - FLOOR), 3))
if __name__ == "__main__": look() if "look" in sys.argv else main()

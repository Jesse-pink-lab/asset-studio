"""Reads a BVH recording and carries its movement over to our skeleton. Everything is in metres, Y up."""
import numpy as np
from pathlib import Path
CMU = Path(__file__).resolve().parents[2] / "third_party/cmu"
SLOW = ("62_", "79_", "80_", "143_")      # recorded at 60 frames a second, but the files claim 120
def axis(i, a):
    c, s = np.cos(a), np.sin(a); R = np.zeros(a.shape + (3, 3)); j, k = (i + 1) % 3, (i + 2) % 3; R[..., i, i] = 1; R[..., j, j] = c; R[..., k, k] = c; R[..., j, k] = -s; R[..., k, j] = s; return R
class Bvh:
    def __init__(self, path):
        tok = Path(path).read_text().split(); i = 0; self.names, self.par, self.off, ch = [], [], [], []; stack = []; end = False
        while tok[i] != "MOTION":
            t = tok[i]
            if t in ("ROOT", "JOINT"): self.names.append(tok[i + 1]); self.par.append(stack[-1] if stack else -1); self.off.append([0, 0, 0]); ch.append([]); cur = len(self.names) - 1; i += 2; continue
            if t == "End": end = True; i += 2; continue
            if t == "{": stack.append(-9 if end else len(self.names) - 1); i += 1; continue
            if t == "}": end = False; stack.pop(); i += 1; continue
            if t == "OFFSET":
                if not end: self.off[-1] = [float(v) for v in tok[i + 1:i + 4]]
                i += 4; continue
            if t == "CHANNELS": n = int(tok[i + 1]); ch[-1] = tok[i + 2:i + 2 + n]; i += 2 + n; continue
            i += 1
        n = int(tok[i + 2]); self.dt = float(tok[i + 5]) * (2 if Path(path).name.startswith(SLOW) else 1); D = np.array(tok[i + 6:], float).reshape(n, -1); self.n = n; self.off = np.array(self.off); T = n; self.R = np.zeros((T, len(self.names), 3, 3)); self.P = np.zeros((T, len(self.names), 3)); c = 0
        for j, names in enumerate(ch):
            L = np.tile(np.eye(3), (T, 1, 1)); p = np.tile(self.off[j], (T, 1)).astype(float)
            for nm in names:
                v = D[:, c]; c += 1; k = "XYZ".index(nm[0])
                if nm.endswith("position"): p[:, k] = v
                else: L = L @ axis(k, np.radians(v))
            q = self.par[j]
            if q < 0: self.R[:, j], self.P[:, j] = L, p
            else: self.R[:, j] = self.R[:, q] @ L; self.P[:, j] = self.P[:, q] + np.einsum("tab,tb->ta", self.R[:, q], p)
        self.ix = {n: k for k, n in enumerate(self.names)}; leg = sum(np.linalg.norm(self.off[self.ix[k]]) for k in ("LeftLeg", "LeftFoot")); self.unit = 0.80 / leg; self.P *= self.unit      # scaled so that thigh plus shin is as long as ours
    def at(self, name): return self.P[:, self.ix[name]]
class Dream(Bvh):
    """A movement made from words by dream.py, with the face of a recording: frame 0 is the T-pose."""
    NAME = {"Hips": "Hips", "LowerBack": "Spine1", "Spine": "Spine2", "Spine1": "Chest", "Neck": "Neck1", "Neck1": "Neck2", "Head": "Head", **{s + a: s + b for s in ("Left", "Right") for a, b in (("Shoulder", "Shoulder"), ("Arm", "Arm"), ("ForeArm", "ForeArm"), ("Hand", "Hand"), ("HandIndex1", "HandIndex1"), ("UpLeg", "Leg"), ("Leg", "Shin"), ("Foot", "Foot"), ("ToeBase", "ToeBase"))}}
    PARENT = {"LowerBack": "Hips", "Spine": "LowerBack", "Spine1": "Spine", "Neck": "Spine1", "Neck1": "Neck", "Head": "Neck1", **{s + a: (s + b if b[0] != "=" else b[1:]) for s in ("Left", "Right") for a, b in (("Shoulder", "=Spine1"), ("Arm", "Shoulder"), ("ForeArm", "Arm"), ("Hand", "ForeArm"), ("HandIndex1", "Hand"), ("UpLeg", "=Hips"), ("Leg", "UpLeg"), ("Foot", "Leg"), ("ToeBase", "Foot"))}}
    def __init__(self, name, finer=4):
        from scipy.spatial.transform import Rotation as Rr
        d = np.load(Path(__file__).resolve().parents[1] / "build/dreams" / f"{name}.npz"); all_ = [str(n) for n in d["names"]]; use = list(self.NAME); j = [all_.index(self.NAME[n]) for n in use]; R, P = d["R"][:, j].astype(float), d["P"][:, j].astype(float); T = len(R); t = np.arange((T - 1) * finer + 1) / finer; i = np.minimum(t.astype(int), T - 2); a = (t - i)[:, None, None]
        q = Rr.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(T, -1, 4)
        for k in range(1, T): q[k] *= np.where((q[k] * q[k - 1]).sum(-1, keepdims=True) < 0, -1, 1)
        q = q[i] * (1 - a) + q[i + 1] * a; R = Rr.from_quat(q.reshape(-1, 4)).as_matrix().reshape(len(t), -1, 3, 3); P = P[i] * (1 - a) + P[i + 1] * a; self.ix = {n: k for k, n in enumerate(use)}; self.names = use; rest = np.zeros((len(use), 3))
        for n in use[1:]: c, b = self.ix[n], self.ix[self.PARENT[n]]; rest[c] = rest[b] + np.einsum("tab,ta->tb", R[:, b], P[:, c] - P[:, b]).mean(0)
        self.R = np.concatenate([np.tile(np.eye(3), (1, len(use), 1, 1)), R]); self.P = np.concatenate([rest[None] + [0, 1, 0], P]); self.dt = 1 / float(d["fps"]) / finer; self.n = len(self.R); self.text = str(d["text"]); leg = sum(np.linalg.norm(rest[self.ix[a_]] - rest[self.ix[b_]]) for a_, b_ in (("LeftLeg", "LeftUpLeg"), ("LeftFoot", "LeftLeg"))); self.unit = .80 / leg; self.P *= self.unit
class Living(Bvh):
    """Recordings that have what CMU's do not: collarbones that move, wrists, and in one set every finger. Laid out like a CMU take (picture 0 is the T-pose, CMU's joint names lead to
    the right places, legs scaled to ours), and .own holds the joints under their real names as well.
        Crafts("MCSWS01G01R04")   people at their craft, Zenodo 6472155 (third_party/crafts/SOURCE.txt): collarbone of two bones, joined; suit starts in a T-pose at the origin
        Hold("S0_normal_walk_0")  walking, turning, reaching, carrying: https://github.com/rai-opensource/hold (third_party/hold/SOURCE.txt): metres, Z up, fingers still"""
    SAME = dict(LowerBack="Spine", Spine="Spine1", Spine1="Spine3", Neck1="Neck")
    def read(self, path):
        head, move = Path(path).read_text(errors="replace").split("MOTION"); names, par, off, ch, st, end = [], [], [], [], [], False
        for l in head.splitlines():
            w = l.split()
            if not w: continue
            if w[0] in ("ROOT", "JOINT"): names.append(w[1]); par.append(st[-1] if st else -1); off.append([0, 0, 0]); ch.append([])
            elif w[0] == "End": end = True
            elif w[0] == "{": st.append(-9 if end else len(names) - 1)
            elif w[0] == "}": st.pop(); end = False
            elif w[0] == "OFFSET" and not end: off[-1] = [float(x) for x in w[1:4]]
            elif w[0] == "CHANNELS": ch[-1] = w[2:]
        lines = move.strip().splitlines(); n = sum(len(q) for q in ch); D = np.array([q for q in (l.split() for l in lines[2:]) if len(q) == n], float)      # a file that was fetched in part ends in half a line
        self.dt = float(lines[1].split()[-1]); T = len(D); R = np.zeros((T, len(names), 3, 3)); P = np.zeros((T, len(names), 3)); off = np.array(off, float); c = 0
        for j, q in enumerate(ch):
            A = np.tile(np.eye(3), (T, 1, 1)); p = np.tile(off[j], (T, 1))
            for k in q:
                v = D[:, c]; c += 1; i = "XYZ".index(k[0])
                if k.endswith("position"): p[:, i] = v
                else: A = A @ axis(i, np.radians(v))
            b = par[j]
            if b < 0: R[:, j], P[:, j] = A, p
            else: R[:, j] = R[:, b] @ A; P[:, j] = P[:, b] + np.einsum("tab,tb->ta", R[:, b], p)
        return names, par, off, R, P
    def lay(self, name, names, par, off, R, P, R0, P0):
        """R0, P0: the T-pose, facing +Z, left is +X."""
        o = {n: i for i, n in enumerate(names)}; leg = sum(np.linalg.norm(P[:, o["Left" + a]] - P[:, o["Left" + b]], axis=1).mean() for a, b in (("UpLeg", "Leg"), ("Leg", "Foot"))); self.unit = .80 / leg; self.R, self.P = np.concatenate([R0[None], R]), np.concatenate([P0[None], P]) * self.unit; self.names, self.par, self.off, self.own, self.n, self.text = names, par, off, o, len(R) + 1, name
        self.ix = dict(o); self.ix.update({k: o[v] for k, v in self.SAME.items() if v in o})
class Crafts(Living):
    SAME = dict(Living.SAME, LeftShoulder="LeftShoulder2", RightShoulder="RightShoulder2")
    living_hands = True
    def __init__(self, name):
        names, par, off, R, P = self.read(Path(__file__).resolve().parents[2] / "third_party/crafts" / f"{name}.bvh"); jump = np.flatnonzero(np.linalg.norm(np.diff(P[:, 0], axis=0), axis=1) > 6); a = int(jump.max() + 1 + .1 / self.dt) if len(jump) else 1      # everything up to the last jump of the hips goes
        self.cut = a * self.dt; self.lay(name, names, par, off, R[a:], P[a:], R[0], P[0])
class Hold(Living):
    def __init__(self, name):
        names, par, off, R, P = self.read(Path(__file__).resolve().parents[2] / "third_party/hold" / f"{name}.bvh"); o = {n: i for i, n in enumerate(names)}; J = np.zeros((len(names), 3))
        for j, b in enumerate(par): J[j] = off[j] + (J[b] if b >= 0 else 0)
        # The file's own directions, read from its skeleton at rest: left from hip to hip, up along the spine, and ahead is what stands across both.
        left = J[o["LeftUpLeg"]] - J[o["RightUpLeg"]]; up = J[o["Head"]] - J[o["Hips"]]; left /= np.linalg.norm(left); up -= left * (up @ left); up /= np.linalg.norm(up); C = np.stack([left, up, np.cross(left, up)]); self.cut = 0.0
        self.lay(name, names, par, off, C @ R[1:] @ C.T, P[1:] @ C.T, np.tile(np.eye(3), (len(names), 1, 1)), J @ C.T)
def take(name):
    """A recording ("18_08", "craft:MCSWS01G01R04", "hold:S0_normal_walk_0") or a dreamed movement ("dream:sweep_1")."""
    if name.startswith("craft:"): return Crafts(name[6:])
    if name.startswith("hold:"): return Hold(name[5:])
    return Dream(name[6:]) if name.startswith("dream:") else Bvh(CMU / f"{name}.bvh")
LINKS = [("Hips", "LowerBack"), ("LowerBack", "Spine"), ("Spine", "Spine1"), ("Spine1", "Neck"), ("Neck", "Neck1"), ("Neck1", "Head"), ("Spine1", "LeftArm"), ("LeftArm", "LeftForeArm"), ("LeftForeArm", "LeftHand"), ("LeftHand", "LeftHandIndex1"), ("Spine1", "RightArm"), ("RightArm", "RightForeArm"), ("RightForeArm", "RightHand"), ("RightHand", "RightHandIndex1"), ("Hips", "LeftUpLeg"), ("LeftUpLeg", "LeftLeg"), ("LeftLeg", "LeftFoot"), ("LeftFoot", "LeftToeBase"), ("Hips", "RightUpLeg"), ("RightUpLeg", "RightLeg"), ("RightLeg", "RightFoot"), ("RightFoot", "RightToeBase")]
if __name__ == "__main__":
    # Contact sheet of stick figures: python art/motion/bvh.py OUT.png NAME[:from:to] ...   (seconds; dream:sweep_1 for a dreamed one)
    import sys
    from PIL import Image, ImageDraw
    rows = []
    for a in sys.argv[2:]:
        q = a.replace("dream:", "dream=").replace("craft:", "craft=").replace("hold:", "hold=").split(":"); b = take(q[0].replace("=", ":")); t0, t1 = (float(q[1]), float(q[2])) if len(q) > 2 else (0.02, b.n * b.dt - 0.02); F = np.linspace(t0 / b.dt, t1 / b.dt, 16).astype(int).clip(1, b.n - 1); W = 118; im = Image.new("RGB", (16 * W, 268), (24, 26, 30)); d = ImageDraw.Draw(im); d.text((4, 2), f"{q[0]}  {b.n * b.dt:.1f}s total, showing {t0:.1f}-{t1:.1f}s", fill=(255, 220, 120))
        for k, f in enumerate(F):
            h = b.at("Hips")[f]; fw = np.cross(b.at("LeftUpLeg")[f] - b.at("RightUpLeg")[f], [0, 1.0, 0]); fw[1] = 0; fw /= np.linalg.norm(fw) + 1e-9; sd = np.cross([0, 1.0, 0], fw)
            for r, (u, y0) in enumerate(((fw * 0.75 + sd * 0.35, 128), (sd * -1.0, 256))):
                P = lambda n: (lambda v: (W * k + W / 2 + (v - h) @ u * 70, y0 - v[1] * 70))(b.at(n)[f])
                for x, y in LINKS: c = (255, 130, 100) if x.startswith("Right") or y.startswith("Right") else (110, 190, 255) if x.startswith("Left") or y.startswith("Left") else (230, 230, 230); d.line([P(x), P(y)], fill=c, width=2)
            d.text((W * k + 3, 256), f"{f * b.dt:.1f}", fill=(150, 150, 150))
        rows.append(im)
    s = Image.new("RGB", (16 * 118, 268 * len(rows)));
    for i, r in enumerate(rows): s.paste(r, (0, 268 * i))
    s.save(sys.argv[1]); print(s.size)

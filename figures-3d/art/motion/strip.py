"""Draws moments of a solved movement side by side as a jointed wooden figure, with its tools: strip(rig, L, hip, frames, props, out, views)."""
import subprocess, sys
import numpy as np
from pathlib import Path
from rig import NAMES, PAR, IX, BODY, SOLID, root
W = {"hips": .105, "spine": .10, "chest": .11, "chest2": .115, "neck": .05, "head": .09, "clav": .05, "arm": .045, "fore": .036, "hand": .03, "thigh": .072, "shin": .05, "foot": .036, "toe": .03}
def capsule(a, b, r, n=10):
    d = b - a; L = np.linalg.norm(d); d = d / L if L > 1e-6 else np.array([0, 1.0, 0]); x = np.cross(d, [0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0]); x /= np.linalg.norm(x); y = np.cross(d, x); V, F = [], []; prof = [(-r, .05), (-r * .7, .7), (0, 1), (L, 1), (L + r * .7, .7), (L + r, .05)]
    for h, k in prof: V += [a + d * h + (x * np.cos(t) + y * np.sin(t)) * r * k for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    for i in range(len(prof) - 1):
        for j in range(n): p, q = i * n + j, i * n + (j + 1) % n; F += [[p, q, q + n], [p, q + n, p + n]]
    return np.array(V), np.array(F)
def box(c, s, R=np.eye(3)): v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]) * s; F = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]; return v @ np.asarray(R).T + c, np.array(F)
def merge(parts): V, F, n = [], [], 0; [(V.append(v), F.append(f + sum(len(q[0]) for q in parts[:i]))) for i, (v, f) in enumerate(parts)]; return np.concatenate(V), np.concatenate(F)
def strip(rig, L, hip, frames, out, held={}, fixed=(), gap=1.15, views=((0, 6), (70, 6)), size=(2000, 460), zoom=1.0, mid=0.9):
    """held = {name: (bone, R, t, [(V, F, color), ...])}; fixed = [(V, F, color), ...] in the figure's frame, or a function of the frame."""
    R, P = rig.fk(L, hip); o = {}; n = len(frames); k = 0; kids = {i: [j for j in range(BODY) if PAR[j] == i] for i in range(BODY)}
    rows = []
    for vi, (az, el) in enumerate(views):
        o = {}; a = np.radians(az); right = np.array([np.cos(a), 0, -np.sin(a)])
        for q, f in enumerate(frames):
            sh = right * (q - (n - 1) / 2) * gap; body, left = [], []
            for i in range(BODY):
                nm = NAMES[i]; w = W[nm] if nm in W else W[nm[:-1]]; ends = [P[f, j] for j in kids[i]] or [P[f, i] + R[f, i] @ (rig.J[IX["middle2" + nm[-1]]] - rig.J[i] if nm.startswith("hand") else np.array([0, .10, .03]) if nm == "head" else np.array([0, 0, .06]))]
                for e in ends: (left if nm[-1] == "L" else body).append(capsule(P[f, i], e, w))
            for s_ in "LR":
                for g in ("thumb", "index", "middle", "ring", "pinky"):
                    c = [IX[f"{g}{u}{s_}"] for u in (1, 2, 3)]; tip = P[f, c[2]] + R[f, c[2]] @ (rig.J[c[2]] - rig.J[c[1]]) * .9
                    for x, y in ((P[f, c[0]], P[f, c[1]]), (P[f, c[1]], P[f, c[2]]), (P[f, c[2]], tip)): (left if s_ == "L" else body).append(capsule(x, y, .0085, 6))
            for nm, parts, col in (("b", body, (.55, .40, .26)), ("l", left, (.30, .42, .55))): v, fc = merge(parts); o[f"{nm}{q}_v"] = v + sh; o[f"{nm}{q}_f"] = fc; o[f"{nm}{q}_c"] = np.tile(col, (len(v), 1))
            for h, (bone, Rt, tt, ms) in held.items():
                i = IX[bone]
                for u, (v, fc, col) in enumerate(ms): p = (v @ np.asarray(Rt).T + tt) @ R[f, i].T + P[f, i]; o[f"{h}{u}_{q}_v"] = p + sh; o[f"{h}{u}_{q}_f"] = fc; o[f"{h}{u}_{q}_c"] = np.tile(col, (len(v), 1))
            for u, (v, fc, col) in enumerate(fixed(f) if callable(fixed) else fixed): o[f"x{u}_{q}_v"] = v + sh; o[f"x{u}_{q}_f"] = fc; o[f"x{u}_{q}_c"] = np.tile(col, (len(v), 1))
        v, fc = box(np.array([0, -.011, 0.0]), np.array([40, .02, 40])); o["floor_v"], o["floor_f"], o["floor_c"] = v, fc, np.tile((.20, .20, .19), (len(v), 1)); np.savez(f"{out}_{vi}.npz", **o); wide = n * gap / zoom; fov = 14; dist = wide / 2 / np.tan(np.radians(fov / 2)); subprocess.run([r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe", "-b", "--factory-startup", "-P", "art/look.py", "--", f"{out}_{vi}.npz", f"{out}_{vi}.png", f"{size[0]}x{size[1]}", f"{az},{el},{dist},0,{mid},0,{fov}"], cwd=root.parent, capture_output=True); rows.append(f"{out}_{vi}.png")
    from PIL import Image
    im = [Image.open(r).convert("RGB") for r in rows]; s = Image.new("RGB", (size[0], sum(i.height for i in im))); y = 0
    for i in im: s.paste(i, (0, y)); y += i.height
    s.save(f"{out}.png")

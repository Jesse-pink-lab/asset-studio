"""Tells the game about the solved movements: how long, how fast over the ground, when the hammer lands. Writes src/life/moves.ts."""
import json
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent.parent; out = {}
def track(n, j, d):
    """What the machinery has to follow: the crank's angle, or how high the bellows' handle is (0 down, 1 up; for the smith metres above the floor, 0 while he does not hold it)."""
    if j == "scythe": S = float(np.load(root / "art/build" / f"{n}_body.npz")["scale"]); q = np.radians(47); p = d["propA_t"].astype(float) * S + d["propA_R"].astype(float) @ np.array([.78, -1.10 + .10 * np.sin(q), -.038 - .10 * np.cos(q)]); return [round(float(v), 3) for v in np.unwrap(np.arctan2(p[:, 0], p[:, 2]))[::4]]
    if j == "hammer": return json.loads(str(d["events"])).get("pull", [])
    if j not in ("crank", "pump"): return []
    S = float(np.load(root / "art/build" / f"{n}_body.npz")["scale"]); t = d["propA_t"].astype(float) * S; k = np.r_[np.arange(0, len(t), 4), 0]
    if j == "pump": y = t[k, 1]; return [round(float(v), 3) for v in (y - y.min()) / (np.ptp(y) + 1e-9)]
    a = np.unwrap(np.arctan2(t[:, 2] - .58, t[:, 1] - 1.12)); full = 2 * np.pi * round((a[-1] - a[0]) / (2 * np.pi)); return [round(float(v), 3) for v in np.r_[a[::4], a[0] + full]]
for f in sorted((root / "art/build/clips").glob("*@*.npz")):
    n, j = f.stem.split("@"); d = np.load(f); e = json.loads(str(d["events"])); out.setdefault(n, {})[j] = dict(secs=round(len(d["R"]) / float(d["fps"]), 4), speed=round(float(e.get("speed", 0)), 4), hits=[round(float(x), 4) for x in (e.get("hits") or e.get("set") or [])] if not isinstance(e.get("set"), (int, float)) else [round(float(e["set"]), 4)], taps=[round(float(x), 4) for x in e.get("taps", [])], track=track(n, j, d))
L = ["// Written by dev/moves.py from the solved movements. Do not edit.", "export type Move = { secs: number; speed: number; hits: number[]; taps: number[]; track: number[] };", "export const moves: Record<string, Record<string, Move>> = {"]
for n, js in out.items(): L.append(f"    {n}: {{"); L += [f"        {j}: {{ secs: {m['secs']}, speed: {m['speed']}, hits: [{', '.join(map(str, m['hits']))}], taps: [{', '.join(map(str, m['taps']))}], track: [{', '.join(map(str, m['track']))}] }}," for j, m in js.items()]; L.append("    },")
L += ["};", "/** Height of each figure against the 1.70 m it was built at. */", "export const tall: Record<string, number> = {"] + [f"    {f.stem[:-5]}: {float(np.load(f)['scale']):.4f}," for f in sorted((root / "art/build").glob("*_body.npz"))]
(root / "src/life/moves.ts").write_text("\n".join(L + ["};", ""])); print({n: list(j) for n, j in out.items()})

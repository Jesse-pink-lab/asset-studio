"""Do two villagers move like the same person? python dev/borrowed.py

Lists everybody who has the same stretch of the same recording as somebody else (art/motion/jobs_real.py: STANDING, OTHERWISE, WALKERS, sell). Three people once argued with the very
same gestures, two of them at one market. Talkers and sellers must not share; two who wait or walk may, if they are never seen side by side."""
import json, sys, types
from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "art/motion"), str(root / "art")]
import jobs_real as J
want = json.loads((root / "art/motion/village.json").read_text()); [want.setdefault(n, js) for n, js in (("dairywoman", ["walk"]), ("fisherwoman", ["chat"]), ("potter", ["call"]))]; rows = []
for n, jobs in want.items():
    rig = types.SimpleNamespace(name=n)
    for j in jobs:
        if j == "sell": got = []; keep = J.standing; J.standing = lambda r, job, *c, **k: got.append(c); J.sell(rig, j); J.standing = keep; rows.append((n, j, *got[0][:3]))
        elif j in ("rest", "idle", "talk", "gossip", "call", "chat") or j.endswith("_rest"): rows.append((n, j, *J.source(rig, "rest" if j.endswith("_rest") else j)))
        elif j in ("walk", "haul", "basket", "tray", "lead", "pray", "shoulder"): rows.append((n, j, J.WALKERS.get((n, j), J.ANYBODY[sum(map(ord, n)) % len(J.ANYBODY)]), 0, 1e9))
bad = 0
for i, a in enumerate(rows):
    for b in rows[i + 1:]:
        if a[0] != b[0] and a[2] == b[2] and min(a[4], b[4]) - max(a[3], b[3]) > 2:
            loud = any(q[1] in ("talk", "sell", "call", "gossip", "chat") for q in (a, b)); bad += loud; print(f"{'SAME GESTURES' if loud else 'same ' + ('walk' if a[4] > 1e8 else 'waiting')}: {a[0]}@{a[1]} and {b[0]}@{b[1]} ({a[2]})")
print(f"{len(rows)} movements from recordings, {bad} pairs with the same gestures"); sys.exit(bad > 0)

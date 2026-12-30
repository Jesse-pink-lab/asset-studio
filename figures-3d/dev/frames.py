"""Median cost of each phase in a `clay run --diagnostics-record` file: dev/frames.py FILE.jsonl [skip]"""
import json, sys, statistics as st, collections
acc = collections.defaultdict(list); skip = int(sys.argv[2]) if len(sys.argv) > 2 else 200; n = 0; kinds = collections.Counter()
def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict): yield from flat(v, p + k + ".")
        elif isinstance(v, (int, float)) and not isinstance(v, bool): yield p + k, v
for l in open(sys.argv[1], encoding="utf-8"):
    try: r = json.loads(l)
    except Exception: continue
    kinds[r.get("type")] += 1; q = r.get("record")
    if not isinstance(q, dict): continue
    n += 1
    if n < skip: continue
    for k, v in flat(q): acc[k].append(v)
print(dict(kinds)); med = {k: st.median(v) for k, v in acc.items()}
for m, k in sorted(((v, k) for k, v in med.items() if "_ms" in k or k.endswith("ms")), reverse=True)[:34]: print(f"{m:9.3f}  {k}")
for k in med:
    if any(q in k for q in ("draws", "shadow_map", "work.", "uploads.")) and med[k]: print(k, med[k])

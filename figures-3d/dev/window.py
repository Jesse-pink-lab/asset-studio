"""Frame rate of a windowed run: dev/window.py FILE.jsonl"""
import json, sys
F = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]; F = [r["record"] for r in F if r.get("type") == "frame"]; G = [q for q in F if q["work"]["draws"] > 250][60:]
def m(f): v = sorted(x for x in (f(q) for q in G) if x is not None); return [round(v[int(len(v) * p)], 2) for p in (.05, .5, .95)] if v else None
i = m(lambda q: q.get("presentation_interval_ms")); print(len(G), "frames; interval ms 5/50/95%", i, "=", round(1000 / i[1], 1) if i else None, "fps"); [print(" ", k, m(lambda q: q["wall_ms"].get(k))) for k in ("render_worker", "offscreen_encode_submit", "offscreen_render_preparation", "render_queue", "scene_update")]; print("  draws", m(lambda q: q["work"]["draws"]), "passes", m(lambda q: len(q.get("passes") or [])))

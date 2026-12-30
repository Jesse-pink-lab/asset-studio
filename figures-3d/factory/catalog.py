"""The catalogue: factory/catalog/index.html shows every asset with its picture, size, checks, marks and where it came from.

third_party/venv/Scripts/python.exe factory/catalog.py
"""
import html, json, subprocess, sys, time
from pathlib import Path
here = Path(__file__).resolve().parent; root = here.parent; sys.path.insert(0, str(here))
from PIL import Image
CSS = """
:root{--paper:#f4efe4;--ink:#2a2620;--soft:#6d6455;--line:#d8cfbd;--card:#fbf8f1;--good:#4c6b3c;--bad:#9c3b26;--wait:#8a6d2f}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--paper:#1c1a17;--ink:#ece5d6;--soft:#a89d89;--line:#3a352d;--card:#25221d;--good:#9dbb86;--bad:#e08a70;--wait:#d6b465}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 Georgia,'Times New Roman',serif}main{max-width:1240px;margin:0 auto;padding:40px 16px 80px}
h1{font-size:38px;font-weight:400;margin:0 0 6px}h2{font-size:22px;font-weight:400;margin:44px 0 14px;border-bottom:1px solid var(--line);padding-bottom:6px}p.lead{color:var(--soft);margin:0 0 10px;max-width:68ch}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:18px}figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:4px;overflow:hidden}
figure img,figure video{display:block;width:100%;aspect-ratio:16/10;object-fit:cover;background:#777}figcaption{padding:12px 14px 14px}figcaption b{font-size:18px;font-weight:400}.mark{float:right;font-size:20px}.good{color:var(--good)}.bad{color:var(--bad)}.wait{color:var(--wait)}
dl{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;margin:8px 0 0;font:13px/1.45 system-ui,sans-serif;color:var(--soft)}dt{opacity:.8}dd{margin:0;color:var(--ink)}ul{margin:6px 0 0;padding-left:18px;font:13px/1.45 system-ui,sans-serif;color:var(--bad)}
"""
def still(job, out):
    """A picture from the film, taken where the thing is shown close."""
    f = job.dir / "film.mp4"; p = out / f"{job.name}.jpg"
    if not f.exists(): return p if p.exists() else None      # the films were cleared away on 29 December 2026; film.py makes them again
    if not p.exists() or p.stat().st_mtime < f.stat().st_mtime: subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "9" if job.kind == "object" else "1.5", "-i", str(f), "-frames:v", "1", "-vf", "scale=960:-1", "-q:v", "3", str(p)])
    return p if p.exists() else None
def card(job, out):
    f, o = job.facts(), job.order; pic = still(job, out); c = f.get("checks", []); bad = [q for q in c if not q["ok"]]; m = job.dir / "marks.json"; m = json.loads(m.read_text(encoding="utf-8")) if m.exists() else None; mark = m and m.get("overall"); cls = "wait" if mark is None else "good" if mark >= 7 else "bad"; rows = []
    if f.get("size"): rows.append(("Size", " × ".join(f"{q:.2f}" for q in f["size"]) + " m"))
    if "weight" in f: rows.append(("Weight", f"{f['weight']:g} kg, " + ("floats" if f.get("floats") else "sinks") + (", breaks" if f.get("breaks") else "")))
    if "triangles" in f: rows.append(("Detail", f"{f['triangles']} triangles, {f.get('texture', '')} px, {f.get('megabytes', 0):g} MB"))
    rows.append(("Checks", f"{len(c) - len(bad)} of {len(c)} passed" if c else "not checked yet")); rows.append(("Made with", {"object": "Built from " + str(len(o["parts"])) + " lines of parts, painted by ChatGPT 6.3 Astra" if "parts" in o else "Our own shape, painted by ChatGPT 6.3 Astra" if "model" in o else "ChatGPT 6.3 Astra pictures, TripoSG solid (MIT)", "animal": "ChatGPT 6.3 Astra pictures, TripoSG solid (MIT)", "person": "Google GNM (Apache 2.0), ChatGPT 6.3 Astra pictures", "movement": "own solver; " + str(o.get("source", "recordings and Kimodo"))}.get(job.kind, "")))
    return f'<figure>{f"<img src={json.dumps(pic.name)} alt={json.dumps(html.escape(job.name))} loading=lazy>" if pic else ""}<figcaption><span class="mark {cls}">{mark if mark is not None else "–"}</span><b>{html.escape(o.get("title", job.name.replace("_", " ").capitalize()))}</b><dl>' + "".join(f"<dt>{a}</dt><dd>{html.escape(str(b))}</dd>" for a, b in rows) + "</dl>" + ("<ul>" + "".join(f"<li>{html.escape(q['name'])}: {html.escape(str(q['value']))}</li>" for q in bad) + "</ul>" if bad else "") + "</figcaption></figure>"
def build():
    from make import Job, ORDERS
    out = here / "catalog"; out.mkdir(exist_ok=True); jobs = [Job(f.stem) for f in sorted(ORDERS.glob("*.json"))]; groups = [("person", "People"), ("animal", "Animals"), ("object", "Objects"), ("movement", "Movements")]; body = "".join(f"<h2>{t}</h2><div class=grid>" + "".join(card(j, out) for j in jobs if j.kind == k) + "</div>" for k, t in groups if any(j.kind == k for j in jobs)); n = len(jobs)
    (out / "index.html").write_text(f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Village asset catalogue</title><style>{CSS}</style><main><h1>Village asset catalogue</h1><p class=lead>{n} orders, written {time.strftime('%d %B %Y, %H:%M')}. The number on each card is the mark of a reviewer who did not make the asset, 1 to 10. A dash means that it has not been judged yet. 7 or more goes into the game.</p>{body}</main></html>", encoding="utf-8"); return out / "index.html"
if __name__ == "__main__": print(build())

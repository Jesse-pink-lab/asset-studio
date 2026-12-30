"""One sentence in, an order out, and the factory starts:

third_party/venv/Scripts/python.exe factory/new.py "a wooden bird cage with a goldfinch, hangs under a roof"
third_party/venv/Scripts/python.exe factory/new.py "old fisherwoman, thin, blue headscarf" --only-order
third_party/venv/Scripts/python.exe factory/new.py --rebuild chest          an order that failed as a photograph is written again as a list of parts, with the judge's complaints

ChatGPT (through the signed-in Codex program, the same way the pictures are made) writes the order after the rules below; this script checks it, files it
under factory/orders and runs factory/make.py. Read the order before you let it run if the thing is expensive to make (people take about 25 minutes).
"""
import argparse, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]
from matter import MATTER
import kit
RULES = """You write orders for a workshop that makes 3D models for a realistic village in northern Europe about the year 1340. Answer with one JSON object and nothing else.

First decide the kind: "object", "animal" or "person".

Every order has "name" (one short lower-case English word or two joined by _, not in the list of names in use) and "title" (two or three words for a catalogue).

An OBJECT has:
- "what": 40 to 80 words, as you would tell a photographer: the parts and how many there are, how they are joined, material, colour, wear and dirt, size in centimetres. Only what existed about 1340. One single object, or things that belong together in one container. Say what is NOT there if somebody might add it (no lid, no handle). Nothing thinner than one centimetre if it can be avoided.
- exactly one real measure in metres: "height", "width", "depth" or "longest"; "longest" for things that lie or hang.
- "matter": one of {matter}
- "weight": real weight in kilograms, contents included.
- "triangles": 1000 to 2500 for something as small as a hand, 3000 to 6000 for something like a bucket or a chair, 8000 to 12000 for furniture, machines and woven things, 20000 for a basket full of single fruits.
- "stands": false if it lies, hangs or leans. "hollow": true if somebody can look into it.
- "picture_note": only if the thing must be photographed from a special side.
- "parts": ONLY for things that are put together from thin or repeated pieces, or full of single things: wickerwork, cages, ladders, racks, spoked wheels, looms, stools and
  tables with legs, carts, frames, nets of cord, baskets of fruit. A photograph cannot show how such pieces run on behind each other, so they are built from your list, exactly.
  Never for solid or soft things (pots, sacks, loaves, saddles, chests, shoes): those are read off a photograph and need no "parts".
  With "parts" leave out "triangles". Think it through like a joiner: how many pieces, how thick, how they are joined, where each one stands. The list:
{guide}

An ANIMAL has "what" (an old small landrace: build, coat, colours, horns, ears, tail, sex, age), "legs" (2 or 4), "height" (metres to the highest point of the standing animal, horns and ears included), "matter" ("fur" or "feather"), "triangles" (9000 to 14000), "texture": 2048.

A PERSON has:
- "face": 30 to 50 words for a portrait: sex, age, shape of the face, nose, eyes, skin, hair and beard. Hair combed back, ears visible.
- "what": 60 to 100 words for the clothed figure, starting with "a ... of about ... around the year 1340": every garment with cloth, colour, seams, wear. Children are always fully clothed.
- "eyes": blue, hazel, brown or green. "height" in metres. "cut": "TUNIC" (men, boys), "GOWN" (women, girls) or "HABIT" (monks).
- "shape": centimetres more or less than average for any of bust, under, waist, belly, hip, arm, neck, shoulder, thigh, delt (numbers from -3 to 7).
- "main": {{"color": [r, g, b] in linear light 0 to 1, optional "hem", "cuff"}}. "steps": garments in the order they are put on, taken from the examples. "does": ["walk", "rest", "chat"].

Examples:
{examples}

Names in use: {names}

The wish: {wish}"""
def ask(text, *pictures):
    work = Path(tempfile.mkdtemp(prefix="order_")); see = [q for f in pictures for q in ("-i", str(f))]; r = subprocess.run([shutil.which("codex.cmd") or shutil.which("codex"), "exec", "--skip-git-repo-check", "--json", *see, "-"], input=text, text=True, encoding="utf-8", errors="replace", capture_output=True, cwd=work, timeout=600); said = ""
    for line in r.stdout.splitlines():
        try: e = json.loads(line)
        except ValueError: continue
        i = e.get("item") or {}
        if i.get("type") in ("agent_message", "assistant_message") and i.get("text"): said = i["text"]
    m = re.search(r"\{.*\}", said, re.S)
    if not m: raise SystemExit("no order came back: " + (said or r.stdout[-400:] + r.stderr[-400:]))
    return json.loads(m.group(0))
def look_over(o, names):
    """What would stop the workshop later is found here."""
    bad = []; k = o.get("kind")
    if k not in ("object", "animal", "person"): bad.append("kind")
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,23}", o.get("name", "")) or o["name"] in names: bad.append("name")
    if len(o.get("what", "")) < 60: bad.append("what is too short")
    if k == "object":
        if len([q for q in ("height", "width", "depth", "longest") if q in o]) != 1: bad.append("needs exactly one measure")
        if o.get("matter") not in MATTER: bad.append("matter")
        if not 0 < o.get("weight", 0) < 5000: bad.append("weight")
        if "parts" in o and not bad: bad += kit.look_over(o)[0]
    if k == "person" and not all(q in o for q in ("face", "eyes", "height", "cut", "main", "steps", "does")): bad.append("a line is missing")
    return bad
AGAIN = """This is an order of a workshop that makes 3D models for a realistic village in northern Europe about the year 1340:
{order}

It was read off a photograph, and thin, repeated or movable pieces came out wrong. A judge found:
{faults}

Write the same order again with "parts", so that every piece is built exactly: same name, kind, title, measure, matter and weight; "what" may be made more precise (40 to 80 words, only what the
parts really have, all counts right, nothing of a later time than 1340); leave out "triangles", "picture", "picture_note" and "seeds". Think it through like a joiner and a smith: how many pieces,
how thick, how they are joined, what has to open and therefore must not be nailed shut. Any part's "of" is one of {matter}. How parts are written:
{guide}

Answer with one JSON object and nothing else."""
def talk(text, names):
    """Asks until the order holds, and lets the author of a parts list look once at what was built from it."""
    shown = False
    for go in range(7):
        o = ask(text); bad = look_over(o, names)
        if not bad and "parts" in o and not shown:
            import studio
            V, F, N, _, _ = kit.build(o); grey = Path(tempfile.mkdtemp(prefix="order_")) / "built.png"; studio.sheet(V, F, grey, size=480); shown = True; print(f"built {len(o['parts'])} parts, {len(F)} triangles; its author looks at it", flush=True)
            better = ask(text + "\n\nYour last answer:\n" + json.dumps(o, ensure_ascii=False) + "\n\nThe attached picture shows what the workshop built from it, from eight sides. Compare it with the wish: missing or wrong parts, wrong proportions, things that float or stick through each other, parts too thick or too thin, contents that were ordered and are missing.{ends} Answer with the corrected JSON, or with the same JSON if nothing is wrong.".replace("{ends}", " Is this meant? " + "; ".join(kit.free_ends(o)[:8]) + "." if kit.free_ends(o) else ""), grey)
            again = look_over(better, names); o = better if not again else o
        if not bad: return o
        text += "\n\nYour last answer:\n" + json.dumps(o, ensure_ascii=False) + f"\n\nIt had these faults: {'; '.join(bad)}. Answer again with the whole corrected JSON."
    raise SystemExit("the order kept these faults: " + "; ".join(bad))
def file(n, o):
    parts = o.pop("parts", None); t = json.dumps({"kind": o.pop("kind"), "title": o.pop("title", n), **o}, indent=2, ensure_ascii=False); t = t if parts is None else t[:-2] + ',\n  "parts": [\n    ' + ",\n    ".join(json.dumps(p) for p in parts) + "\n  ]\n}\n"; f = here / "orders" / f"{n}.json"; f.write_text(t, encoding="utf-8"); print(f"order written: {f}\n{t}", flush=True)
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("wish", nargs="?"); a.add_argument("--rebuild", metavar="NAME"); a.add_argument("--only-order", action="store_true"); q = a.parse_args(); O = here / "orders"; names = sorted(f.stem for f in O.glob("*.json")); guide = "\n".join("  " + l for l in kit.GUIDE.splitlines())
    if q.rebuild:
        old = json.loads((O / f"{q.rebuild}.json").read_text(encoding="utf-8")); m = here / "out" / q.rebuild / "marks.json"; faults = "\n".join("- " + x["what"] for x in json.loads(m.read_text(encoding="utf-8"))["faults"]) if m.exists() else "- thin pieces torn, melted or miscounted"
        o = talk(AGAIN.format(order=json.dumps({"name": q.rebuild, **old}, ensure_ascii=False), faults=faults, matter=", ".join(MATTER), guide=guide), [x for x in names if x != q.rebuild]); n = o.pop("name")
        if "parts" not in o: raise SystemExit("it came back without parts")
    else:
        show = "\n".join((O / f"{n}.json").read_text(encoding="utf-8") for n in ("jug", "cheese", "birdcage", "goat", "potter", "dairywoman") if (O / f"{n}.json").exists()); o = talk(RULES.format(matter=", ".join(MATTER), examples=show, names=", ".join(names), wish=q.wish, guide=guide), names); n = o.pop("name")
    file(n, o)
    if not q.only_order: sys.exit(subprocess.run([sys.executable, "factory/make.py", n], cwd=root).returncode)

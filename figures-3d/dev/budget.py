"""How much of the engine's 2 GB for decoded assets the game uses: python dev/budget.py [--top 30]

Counts every file the source code names: geometry as it lies in the file (points that several meshes share count for each of them, as in the engine), pictures as four bytes a pixel, sound as it is stored."""
import io, json, re, struct, sys
from pathlib import Path
from PIL import Image
root = Path(__file__).resolve().parents[1]; Image.MAX_IMAGE_PIXELS = None
code = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in [root / "main.ts", *(root / "src").rglob("*.ts")]); names = sorted(set(re.findall(r'"(assets/[^"]+\.(?:glb|png|jpg|wav|hdr))"', code))); rows = []
for n in names:
    p = root / n
    if not p.exists(): print("missing", n); continue
    geo = pic = 0; note = ""
    if n.endswith(".glb"):
        raw = p.read_bytes(); k = struct.unpack("<I", raw[12:16])[0]; g = json.loads(raw[20:20 + k]); body = raw[28 + k:]; used = set()
        for i in g.get("images", []):
            v = g["bufferViews"][i["bufferView"]]; used.add(i["bufferView"]); o = v.get("byteOffset", 0); w, h = Image.open(io.BytesIO(body[o:o + v["byteLength"]])).size; pic += w * h * 4; note += f" {w}x{h}"
        geo = sum(v["byteLength"] for i, v in enumerate(g["bufferViews"]) if i not in used); mor = sum(g["bufferViews"][g["accessors"][a]["bufferView"]]["byteLength"] for m in g.get("meshes", []) for q in m["primitives"] for t in q.get("targets", []) for a in t.values()); note += f" shapes {mor / 1e6:.0f}"
        # Coats that share their points in the file are taken apart by the engine: every mesh gets its own copy.
        size = lambda i: g["bufferViews"][g["accessors"][i]["bufferView"]]["byteLength"]; each = [i for m in g.get("meshes", []) for q in m["primitives"] for i in [*q["attributes"].values(), *([q["indices"]] if "indices" in q else [])]]; geo += sum(size(i) for i in each) - sum(size(i) for i in set(each))
    elif n.endswith((".png", ".jpg")): w, h = Image.open(p).size; pic = w * h * 4; note = f" {w}x{h}"
    else: geo = p.stat().st_size
    rows.append((geo + pic, geo, pic, n, note))
rows.sort(reverse=True); top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 25; total = sum(r[0] for r in rows); print(f"{len(rows)} files, {total / 1e6:.0f} MB of 2147 MB: pictures {sum(r[2] for r in rows) / 1e6:.0f}, geometry and sound {sum(r[1] for r in rows) / 1e6:.0f}")
for key in ("models/folk", "models/beasts", "models/things", "assets/models/", "assets/textures", "assets/audio"): s = [r for r in rows if key in r[3] and not (key == "assets/models/" and any(q in r[3] for q in ("folk", "beasts", "things")))]; print(f"  {key:18} {len(s):3} files {sum(r[0] for r in s) / 1e6:6.0f} MB, pictures {sum(r[2] for r in s) / 1e6:6.0f}")
for r in rows[:top]: print(f"{r[0] / 1e6:7.1f} MB  geometry {r[1] / 1e6:6.1f}  pictures {r[2] / 1e6:6.1f}  {r[3]}{r[4]}")

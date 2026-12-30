"""Downloads the CC0 scans that art/twigs.py uses into acg/ (ambientCG) and ph/ (Poly Haven). Run from this folder; files already there are kept."""
import io, json, os, urllib.request, zipfile
UA = {"User-Agent": "texture-fetch/1.0"}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=180).read()
LEAVES = ["LeafSet005", "LeafSet009", "LeafSet014", "LeafSet016", "LeafSet017", "LeafSet022", "LeafSet024", "LeafSet030"]
PLANTS = {"fir_sapling_medium": ["twigs_alpha", "twigs_diff"], "pine_tree_01": ["twig_alpha", "twig_diff"], "tree_small_02": ["leaves_alpha", "leaves_diff"], "nettle_plant": ["Alpha", "Diffuse"], "weed_plant_02": ["Alpha", "Diffuse"],
          "dandelion_01": ["Alpha", "Diffuse"], "fern_02": ["Alpha", "Diffuse"], "shrub_02": ["Alpha", "Diffuse"], "shrub_03": ["Alpha", "Diffuse"]}
SURFACES = ["bark_willow_02", "japanese_sycamore", "pine_bark", "dirt_floor", "brown_mud_03", "stony_dirt_path", "forest_leaves_03", "leafy_grass"]
def keep(path, load):
    if not os.path.exists(path): os.makedirs(os.path.dirname(path), exist_ok=True); open(path, "wb").write(load()); print(path, flush=True)
for a in LEAVES:
    names = [f"acg/{a}/{a}_1K-JPG_{m}.jpg" for m in ("Color", "Opacity")]
    if all(map(os.path.exists, names)): continue
    z = zipfile.ZipFile(io.BytesIO(get(f"https://ambientcg.com/get?file={a}_1K-JPG.zip")))
    for n in names: keep(n, lambda: z.read(next(q for q in z.namelist() if os.path.basename(q) == os.path.basename(n))))
for m in list(PLANTS) + SURFACES:
    j = json.loads(get(f"https://api.polyhaven.com/files/{m}")); want = {k: k for k in PLANTS[m]} if m in PLANTS else {"Diffuse": "diff", "nor_gl": "nor", "Displacement": "disp"}
    for k, name in want.items(): f = j[k]["1k"]; f = (f.get("png") or f["jpg"]) if "lpha" in k else (f.get("jpg") or f["png"]); keep(f"ph/{m}/{name}{os.path.splitext(f['url'])[1]}", lambda: get(f["url"]))
print("all there")

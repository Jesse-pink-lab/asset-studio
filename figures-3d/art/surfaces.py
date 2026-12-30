"""Fetches CC0 scanned surfaces from Poly Haven and packs them for the game's materials.

usage: python art/surfaces.py [NAME ...]
assets/textures/NAME.png    normal in RG, height in B, tone in A   (the layout every surface shader already reads)
assets/textures/NAME_c.png  colour relative to the surface's average, stored as sqrt(value / 3)
"""
import json, sys, urllib.request
from pathlib import Path
import numpy as np, cv2
from PIL import Image
root = Path(__file__).resolve().parent.parent; store = root / "third_party/polyhaven"; UA = {"User-Agent": "texture-fetch/1.0"}
# game name: (Poly Haven id, how strongly its colour is kept, contrast)
SETS = {"wood": ("rough_wood", 0.75, 1.0), "plaster": ("white_rough_plaster", 0.55, 0.75), "thatch": ("reed_roof_04", 0.7, 1.0), "stone": ("worn_rock_natural_01", 0.6, 1.0), "bark": ("bark_brown_02", 0.8, 1.0), "cloth": ("hessian_230", 0.5, 0.9), "rock": ("rock_boulder_dry", 0.6, 1.0)}
def fetch(id_, res="1k"):
    d = store / id_; d.mkdir(parents=True, exist_ok=True); out = {}
    if len(list(d.glob("*"))) < 3:
        j = json.load(urllib.request.urlopen(urllib.request.Request(f"https://api.polyhaven.com/files/{id_}", headers=UA), timeout=60))
        for key, names in (("diff", ("Diffuse", "diffuse", "col_01", "col_1", "coll1")), ("nor", ("nor_gl",)), ("disp", ("Displacement", "disp"))):
            k = next(n for n in names if n in j); f = j[k][res]; f = f.get("jpg") or f.get("png"); p = d / (key + Path(f["url"]).suffix); p.write_bytes(urllib.request.urlopen(urllib.request.Request(f["url"], headers=UA), timeout=120).read())
    for key in ("diff", "nor", "disp"): out[key] = np.asarray(Image.open(next(d.glob(key + ".*")))).astype(np.float32)
    return out
def pack(name):
    id_, keep, con = SETS[name]; m = fetch(id_); S = 1024; rs = lambda a: cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA) if a.shape[0] != S else a
    c = rs(m["diff"][..., :3]) / 255; lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4); big = cv2.blur(np.tile(lin, (3, 3, 1)), (S // 3 | 1, S // 3 | 1))[S:2 * S, S:2 * S]; mean = lin.reshape(-1, 3).mean(0); lin = lin * (mean / np.maximum(big, 1e-3)) ** 0.6      # even out broad light and dark so the tile repeats quietly
    rel = lin / lin.reshape(-1, 3).mean(0); lum = rel @ np.array([0.3, 0.59, 0.11], np.float32); rel = lum[..., None] ** con * (1 - keep) + rel ** con * keep; n = rs(m["nor"][..., :3]) / 255; h = m["disp"]; h = h if h.ndim == 2 else h[..., 0]; h = rs(h); lo, hi = np.percentile(h, 1), np.percentile(h, 99); h = np.clip((h - lo) / (hi - lo + 1e-6), 0, 1); lo, hi = np.percentile(lum, 1.5), np.percentile(lum, 98.5); tone = np.clip((lum - lo) / (hi - lo), 0, 1)
    out = np.stack([n[..., 0], n[..., 1], h, np.clip(tone, 1 / 255, 1)], -1); Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(root / "assets/textures" / f"{name}.png"); Image.fromarray((np.sqrt(np.clip(rel / 3, 0, 1)) * 255 + 0.5).astype(np.uint8)).save(root / "assets/textures" / f"{name}_c.png"); print(name, "from", id_, "tone mean", round(float(tone.mean()), 2), "height mean", round(float(h.mean()), 2), flush=True)
if __name__ == "__main__":
    for n in sys.argv[1:] or SETS: pack(n)

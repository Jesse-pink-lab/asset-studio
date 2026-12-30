"""A second look for a villager without a second body: python art/sister.py maid baker --dress 58,3,13 --hair -15,-9,-13

Two maids in the same red dress stood in one picture. A sister has the same shape and movements and costs no geometry, only two pictures: her dress dyed
(CIELAB: lightness, red, yellow) and her hair shifted. Writes assets/textures/folk/NEW_wear.jpg and NEW_skin.jpg; `sister(...)` in src/life/folk.ts puts them on.
The pictures lie upside down in the files, because the engine turns loose pictures over and those inside a model not.
"""
import argparse, sys
from pathlib import Path
import numpy as np, cv2
from scipy.ndimage import distance_transform_edt
root = Path(__file__).resolve().parent; sys.path[:0] = [str(root), str(root / "motion")]
import raster
a = argparse.ArgumentParser(); a.add_argument("old"); a.add_argument("new"); a.add_argument("--dress", required=True, type=lambda s: [float(q) for q in s.strip().split(",")]); a.add_argument("--also", nargs="*", default=[], help="other garments, for example cowl=38,4,12"); a.add_argument("--size", type=int, default=1536); a.add_argument("--hair", type=lambda s: [float(q) for q in s.strip().split(",")]); q = a.parse_args(); out = root.parent / "assets/textures/folk"; out.mkdir(parents=True, exist_ok=True)
d = np.load(root / "build" / f"{q.old}_mesh.npz"); part = np.array([str(d["wear_keys"][i]) for i in d["wear_pid"]]); F, uv = d["wear_F"], d["wear_uv"].astype(float); im = cv2.imread(str(root / "tex" / f"{q.old}_wear.jpg")); S = im.shape[0]; lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
for piece, goal in [("main", q.dress)] + [(k, [float(x) for x in v.split(",")]) for k, v in (o.strip().split("=") for o in q.also)]:
    of = (part[F] == piece).all(1); mine, _ = raster.fill((uv * S)[F[of]], S, S); other, _ = raster.fill((uv * S)[F[~of]], S, S); on = mine >= 0; (far, (iy, ix)), off = distance_transform_edt(~on, return_indices=True), distance_transform_edt(other < 0); rim = ~on & (far < 26) & (far < off)      # what lies between the islands takes the colour of the nearest one
    mid = np.median(lab[mine >= 0], 0); lab[on] = np.array(goal) + (lab[on] - mid) * [1.0, .12, .12]; lab[rim] = lab[iy[rim], ix[rim]]
res = (np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0, 1) * 255 + .5).astype(np.uint8); cv2.imwrite(str(out / f"{q.new}_wear.jpg"), cv2.resize(res, (q.size, q.size), interpolation=cv2.INTER_AREA)[::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
if q.hair:
    from cast import CAST
    CAST[q.old]["hair"] = tuple(q.hair); import bake; b = bake.Baker(q.old); b.skin(); s = (np.clip(b.skin_c, 0, 1) * 255 + .5).astype(np.uint8)[:, :, ::-1]
    cv2.imwrite(str(out / f"{q.new}_skin.jpg"), s[::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
print(q.new, "looks different from", q.old)

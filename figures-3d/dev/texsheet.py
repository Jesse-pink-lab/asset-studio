"""Lights each baked map with its own normals so the set can be judged on one sheet."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
root = Path(__file__).resolve().parent.parent
names = sys.argv[1:] or ["wood", "plaster", "stone", "thatch", "rock", "dirt", "pebble", "turf", "bark", "cloth", "water", "puff"]
S = 460
cols = 4
rows = (len(names) + cols - 1) // cols
sheet = Image.new("RGB", (cols * S, rows * S))
for i, n in enumerate(names):
    a = np.asarray(Image.open(root / "assets/textures" / f"{n}.png").convert("RGBA").resize((S, S), Image.LANCZOS) if False else Image.open(root / "assets/textures" / f"{n}.png").convert("RGBA").crop((0, 0, 640, 640)).resize((S, S), Image.LANCZOS)).astype(float) / 255
    nx, ny = a[..., 0] * 2 - 1, a[..., 1] * 2 - 1
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    l = np.array([-0.6, 0.45, 0.66]); l /= np.linalg.norm(l)
    d = np.clip(nx * l[0] + ny * l[1] + nz * l[2], 0, 1)
    v = (a[..., 3] if n != "puff" else np.ones_like(d) * a[..., 3]) * (0.25 + 1.1 * d)
    im = Image.fromarray((np.clip(v, 0, 1) ** (1 / 1.5) * 255).astype("uint8")).convert("RGB")
    ImageDraw.Draw(im).text((8, 8), n, fill=(255, 220, 80))
    sheet.paste(im, ((i % cols) * S, (i // cols) * S))
out = root / ".agents" / "texsheet.png"
out.parent.mkdir(exist_ok=True)
sheet.save(out)
print(out)

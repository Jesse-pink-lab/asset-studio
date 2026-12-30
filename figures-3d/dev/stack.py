"""Stacks previews into one sheet: dev/stack.py OUT.png COLUMNS a.png b.png ..."""
import sys
from PIL import Image
out, cols, f = sys.argv[1], int(sys.argv[2]), [Image.open(p).convert("RGB") for p in sys.argv[3:]]
rows = [f[i:i + cols] for i in range(0, len(f), cols)]; W = max(sum(i.width for i in r) for r in rows); H = sum(max(i.height for i in r) for r in rows); s = Image.new("RGB", (W, H)); y = 0
for r in rows:
    x = 0
    for i in r: s.paste(i, (x, y)); x += i.width
    y += max(i.height for i in r)
k = min(1, 2000 / max(s.size)); s = s.resize((int(s.width * k), int(s.height * k)), Image.LANCZOS); s.save(out); print(s.size)

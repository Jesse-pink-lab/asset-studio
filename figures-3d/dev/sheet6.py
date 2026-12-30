"""Puts pictures side by side: python dev/sheet6.py OUT.png COLUMNS IN.png ..."""
import sys
from PIL import Image
o, c, fs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; ims = [Image.open(f).convert("RGB") for f in fs]; w = 1980 // c; ims = [i.resize((w, int(i.height * w / i.width)), Image.LANCZOS) for i in ims]; h = max(i.height for i in ims); s = Image.new("RGB", (w * c, h * -(-len(ims) // c))); [s.paste(i, ((k % c) * w, (k // c) * h)) for k, i in enumerate(ims)]; s.save(o); print(s.size)

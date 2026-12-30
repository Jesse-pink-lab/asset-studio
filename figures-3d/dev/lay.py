"""Lays the pictures of a test side by side: python dev/lay.py TEST OUT.png [COLUMNS] [WIDTH]"""
import sys; from pathlib import Path; from PIL import Image
L = sorted(Path(".agents/test/dev", sys.argv[1]).glob("*.png")); c = int(sys.argv[3]) if len(sys.argv) > 3 else 3; w = int(sys.argv[4]) if len(sys.argv) > 4 else 640; h = w * 9 // 16; s = Image.new("RGB", (c * w, -(-len(L) // c) * h))
for i, p in enumerate(L): s.paste(Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS), ((i % c) * w, (i // c) * h))
s.save(sys.argv[2]); print(len(L), [p.stem for p in L])

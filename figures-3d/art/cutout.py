"""Separates the side and front views of an animal sheet from their backdrop."""
from pathlib import Path
import numpy as np
import cv2
root = Path(__file__).resolve().parent

def views(name):
    im = cv2.cvtColor(cv2.imread(str(root / "refs" / f"beast_{name}.png")), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype(np.float32)
    # The backdrop is a slow gradient: fit it from the border and subtract.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); m = np.zeros((h, w), bool); b = 14; m[:b] = m[-b:] = True; m[:, :b] = m[:, -b:] = True
    A = np.stack([np.ones_like(xx), xx / w, yy / h, (xx / w) ** 2, (yy / h) ** 2, xx * yy / w / h], -1)
    bg = np.stack([A @ np.linalg.lstsq(A[m], lab[..., c][m], rcond=None)[0] for c in range(3)], -1)
    d = np.linalg.norm((lab - bg) * np.array([0.8, 1.5, 1.5]), axis=-1)
    g = np.full((h, w), cv2.GC_PR_BGD, np.uint8); g[d > 11] = cv2.GC_PR_FGD; g[cv2.GaussianBlur(d, (0, 0), 3) > 26] = cv2.GC_FGD; g[cv2.GaussianBlur(d, (0, 0), 2) < 3.0] = cv2.GC_BGD
    cv2.grabCut(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    fg = ((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lb, st, ce = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    big = sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA])[:2]; big.sort(key=lambda i: ce[i][0])
    out = []
    for i in big:
        x, y, ww, hh = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        mk = (lb == i).astype(np.uint8)
        # Fill pinholes but keep real gaps such as the space between legs.
        inv, k = 1 - mk, 0
        nn, l2, s2, _ = cv2.connectedComponentsWithStats(inv)
        for j in range(1, nn):
            if s2[j, cv2.CC_STAT_AREA] < 260: mk[l2 == j] = 1
        out.append((im, mk, (x, y, ww, hh)))
    return out

if __name__ == "__main__":
    import sys
    from PIL import Image, ImageDraw
    cells = []
    for n in sys.argv[1:]:
        (im, mk, (x, y, w, h)), (_, mf, bf) = views(n)
        o = np.where(mk[..., None] | mf[..., None], im, (im * 0.25 + np.array([150, 40, 160]) * 0.75)).astype(np.uint8)
        p = Image.fromarray(o); d = ImageDraw.Draw(p)
        for k in range(21):
            c = (255, 255, 0) if k % 2 == 0 else (120, 120, 120)
            d.line([(x + w * k / 20, y), (x + w * k / 20, y + h)], fill=c, width=1); d.line([(x, y + h * k / 20), (x + w, y + h * k / 20)], fill=c, width=1)
            if k % 2 == 0: d.text((x + w * k / 20 + 2, y - 12 if y > 14 else y + 1), f"{k / 20:.1f}", fill=(255, 60, 60)); d.text((x - 20 if x > 22 else x + 1, y + h * k / 20 - 5), f"{1 - k / 20:.1f}", fill=(255, 60, 60))
        d.rectangle([bf[0], bf[1], bf[0] + bf[2], bf[1] + bf[3]], outline=(0, 255, 255))
        p = p.crop((max(0, x - 24), max(0, y - 16), min(p.width, bf[0] + bf[2] + 10), min(p.height, y + h + 10))); cells.append(p.resize((980, int(p.height * 980 / p.width))))
    H = max(c.height for c in cells); s = Image.new("RGB", (1960, H * ((len(cells) + 1) // 2)))
    for k, c in enumerate(cells): s.paste(c, ((k % 2) * 980, (k // 2) * H))
    s.save(root.parent / ".agents/grid.png"); print(s.size)

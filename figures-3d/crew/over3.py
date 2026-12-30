"""Our outlines (cyan) over the sharp pictures, all three views, large. usage: over3.py OUT.jpg   (after compare.py)"""
import sys, cv2, numpy as np; from pathlib import Path
h = Path(__file__).resolve().parent; T = []
for k, r in (("a", "refs/true_portrait.png"), ("b", "refs/true_front.png"), ("c", "refs/sharp_side.png")):
    o = cv2.imread(str(h / f"build/_cmp_{k}.png")); H, W = o.shape[:2]; r = cv2.resize(cv2.imread(str(h / r)), (W, H), interpolation=cv2.INTER_AREA); L = cv2.bilateralFilter(o, 9, 40, 9); e = cv2.Canny(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), 45, 110); lab = cv2.cvtColor(L, cv2.COLOR_BGR2LAB); e |= cv2.Canny(lab[..., 1], 25, 60) | cv2.Canny(lab[..., 2], 25, 60); x = (r * .82 + 30).clip(0, 255).astype(np.uint8); x[e > 0] = (255, 255, 0); T.append(x)
cv2.imwrite(sys.argv[1], np.hstack(T), [cv2.IMWRITE_JPEG_QUALITY, 92]); print(np.hstack(T).shape)

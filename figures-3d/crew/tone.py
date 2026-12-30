"""Average colours of the same places in the owner's front view and in ours. usage: tone.py (after compare.py x.jpg b)"""
import cv2, numpy as np
from pathlib import Path
h = Path(__file__).resolve().parent; a = cv2.resize(cv2.imread(str(h / "look/b_front.png")), (588, 1000), interpolation=cv2.INTER_AREA); b = cv2.imread(str(h / "build/_cmp_b.png")); L = lambda im: cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
# places by eye, in both pictures at 588 x 1000: (name, theirs x0 x1 y0 y1, ours x0 x1 y0 y1)
P = [("orange chest", (165, 185, 610, 660), (150, 175, 610, 660)), ("orange belly", (262, 296, 760, 820), (255, 290, 760, 820)), ("fleece sleeve", (60, 110, 560, 640), (40, 90, 560, 640)), ("fleece lit", (45, 70, 700, 740), (25, 50, 700, 740)), ("navy strap", (160, 200, 700, 722), (150, 185, 700, 722)), ("forehead", (270, 330, 170, 205), (265, 325, 160, 195)), ("cheek", (240, 262, 265, 285), (235, 257, 262, 282)), ("neck", (275, 335, 400, 430), (270, 330, 400, 430)), ("wall", (30, 120, 60, 200), (30, 120, 60, 200))]
la, lb = L(a), L(b)
for n, p, q in P: u, v = np.median(la[p[2]:p[3], p[0]:p[1]].reshape(-1, 3), 0), np.median(lb[q[2]:q[3], q[0]:q[1]].reshape(-1, 3), 0); print(f"{n:14s} theirs {u.round(0)} ours {v.round(0)} difference {(v - u).round(0)}")
k = np.hstack([a, b])
for n, p, q in P: cv2.rectangle(k, (p[0], p[2]), (p[1], p[3]), (0, 255, 0), 2); cv2.rectangle(k, (q[0] + 588, q[2]), (q[1] + 588, q[3]), (0, 255, 0), 2)
cv2.imwrite(str(h / "look/tone_places.jpg"), k)

"""Colours of deck, sky, water and stone in the page beside the target photographs: python tones.py (after cmp.sh, in crew/look)"""
import cv2, numpy as np
lin = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
def load(p, k=None):
    a = cv2.imread(p)[..., ::-1].astype(np.float32) / 255
    if k is not None: h = a.shape[0] // 2; a = a[k * h:(k + 1) * h]
    return cv2.resize(a, (1536, 1024), interpolation=cv2.INTER_AREA)
T = [load(f"../refs/target_{i}.png") for i in range(4)]; M = [load("_t1.jpg", 0), load("_t1.jpg", 1), load("_t2.jpg", 0), load("_t2.jpg", 1)]
R = {"0 deck left, to the sun": (0, 60, 520, 600, 840), "0 deck right": (0, 1000, 1500, 640, 960), "0 sky up": (0, 500, 1400, 20, 200), "0 sky low left": (0, 20, 500, 200, 330), "0 water right of him": (0, 1150, 1330, 400, 520), "1 deck": (1, 60, 600, 720, 860), "1 water middle": (1, 900, 1300, 250, 420), "1 water near": (1, 950, 1250, 500, 620), "2 deck": (2, 200, 640, 640, 860), "2 water": (2, 500, 900, 180, 300), "2 water near right": (2, 1230, 1450, 430, 560), "3 deck": (3, 850, 1450, 640, 980), "3 deck left low": (3, 60, 560, 860, 1000), "3 steps": (3, 200, 640, 450, 530)}
f = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
for n, (i, x0, x1, y0, y1) in R.items():
    t, m = (lin(a[i][y0:y1, x0:x1]).reshape(-1, 3) for a in (T, M)); g = lambda a: (f(a.mean(0)) * 255).round().astype(int); s = lambda a: a.mean(1).std() / a.mean()
    print(f"{n:26s} target {str(g(t)):16s} mine {str(g(m)):16s} light x{m.mean() / t.mean():.2f}   red/blue {t.mean(0)[0] / t.mean(0)[2]:.2f} / {m.mean(0)[0] / m.mean(0)[2]:.2f}   unevenness {s(t):.2f} / {s(m):.2f}")

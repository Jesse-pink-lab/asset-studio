"""How dark his shadow on the deck is beside the target photograph: python shade_ratio.py (after cmp.sh, in crew/look)"""
import cv2, numpy as np
lin = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4); f = lambda c: (255 * np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)).round().astype(int)
t = cv2.resize(cv2.imread("../refs/target_3.png"), (1536, 1024))[..., ::-1] / 255.; m = cv2.imread("_t2.jpg"); h = m.shape[0] // 2; m = cv2.resize(m[h:], (1536, 1024), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.
for n, a in (("target", t), ("mine", m)):
    L = lin(a); g = cv2.GaussianBlur(L.mean(-1).astype(np.float32), (0, 0), 5); S, R = [], []
    for x in range(260, 560, 30): y = int(np.argmin(g[660:930, x])) + 660; S.append(L[y - 5:y + 6, x - 14:x + 15].reshape(-1, 3).mean(0)); R.append(np.concatenate([L[y - 75:y - 50, x - 14:x + 15].reshape(-1, 3), L[y + 55:y + 80, x - 14:x + 15].reshape(-1, 3)]).mean(0))
    s, r = np.mean(S, 0), np.mean(R, 0); print(f"{n:7s} shadow {f(s)}  lit {f(r)}  light in the shadow {s.mean() / r.mean():.3f}   red/blue in it {s[0] / s[2]:.2f}, in the light {r[0] / r[2]:.2f}")

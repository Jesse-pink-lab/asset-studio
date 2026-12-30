"""Colours of the same materials in the owner's three views and in ours (after compare.py). Places by eye at 1000 pixels height. usage: tone3.py"""
import cv2, numpy as np; from pathlib import Path
h = Path(__file__).resolve().parent; L = lambda im: cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); REF = dict(a="../refs/true_portrait.png", b="../refs/true_front.png", c="../refs/sharp_side.png"); W = dict(a=699, b=588, c=478)
P = [("a", "fleece shoulder", (120, 230, 590, 660), (90, 200, 640, 720)), ("a", "fleece hood", (110, 200, 430, 470), (110, 230, 420, 460)), ("a", "orange breast", (355, 395, 700, 790), (350, 400, 700, 790)), ("a", "orange shoulder", (240, 330, 500, 530), (190, 290, 530, 570)), ("a", "navy strap", (490, 530, 850, 900), (470, 520, 850, 930)), ("a", "forehead", (290, 400, 110, 150), (290, 400, 110, 160)), ("a", "cheek", (330, 360, 235, 265), (345, 375, 235, 265)),
     ("b", "fleece sleeve", (60, 110, 560, 640), (40, 90, 560, 640)), ("b", "fleece hood", (175, 215, 405, 425), (160, 200, 405, 425)), ("b", "fleece forearm", (45, 95, 800, 860), (45, 95, 800, 860)), ("b", "orange chest", (165, 185, 610, 660), (150, 175, 610, 660)), ("b", "orange belly", (262, 296, 760, 820), (255, 290, 760, 820)), ("b", "navy strap", (160, 200, 700, 722), (150, 185, 700, 722)), ("b", "forehead", (270, 330, 170, 205), (265, 325, 160, 195)), ("b", "neck", (275, 335, 400, 430), (270, 330, 400, 430)), ("b", "wall", (30, 120, 60, 200), (30, 120, 60, 200)),
     ("c", "fleece sleeve", (190, 300, 500, 575), (180, 280, 500, 590)), ("c", "fleece lower", (170, 230, 720, 800), (170, 230, 720, 800)), ("c", "fleece hood", (270, 330, 395, 430), (270, 330, 385, 420)), ("c", "orange pack", (370, 400, 600, 740), (385, 410, 600, 740)), ("c", "skull", (190, 250, 180, 230), (190, 250, 170, 220))]
if __name__ == "__main__":
    A = {k: cv2.resize(cv2.imread(str(h / "look" / REF[k])), (W[k], 1000), interpolation=cv2.INTER_AREA) for k in REF}; B = {k: cv2.imread(str(h / f"build/_cmp_{k}.png")) for k in REF}
    for v, n, p, q in P:
        a, b = L(A[v])[p[2]:p[3], p[0]:p[1]], L(B[v])[q[2]:q[3], q[0]:q[1]]; fine = lambda x: float((x[..., 0] - cv2.GaussianBlur(x[..., 0], (0, 0), 6)).std()); u, w = np.median(a.reshape(-1, 3), 0), np.median(b.reshape(-1, 3), 0); print(f"{v} {n:16s} theirs {u.round(0)} ours {w.round(0)} difference {(w - u).round(0)}   grain {fine(a):.1f} / {fine(b):.1f}")
    T = []
    for v in "abc":
        x, y = A[v].copy(), B[v].copy()
        for k, n, p, q in P:
            if k == v: cv2.rectangle(x, (p[0], p[2]), (p[1], p[3]), (0, 255, 0), 2); cv2.rectangle(y, (q[0], q[2]), (q[1], q[3]), (0, 255, 0), 2)
        T += [x, y]
    cv2.imwrite(str(h / "look/tone_places.jpg"), np.hstack(T))

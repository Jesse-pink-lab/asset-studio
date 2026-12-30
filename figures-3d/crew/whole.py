"""The fitted parts together in grey beside Astra's full-length pictures. usage: whole.py OUT.jpg part ... [--h 1100]"""
import sys, numpy as np, cv2; import fit; from fit import *; from grey import shot
COL = dict(sleeveL=(200, 215, 225), sleeveR=(200, 215, 225), waist=(200, 215, 225), vest=(40, 120, 235), hoodie=(200, 215, 225), hood=(200, 215, 225), pack=(40, 120, 235), trousers=(90, 65, 50), boot=(60, 110, 180)); h = 1100; names = [a for a in sys.argv[2:] if not a.startswith("--")]; Vs, Fs, Cs = [], [], []; at = 0
def add(V, F, c):
    global at
    Vs.append(V); Fs.append(F + at); Cs.append(np.tile(np.array(c, float), (len(V), 1))); at += len(V)
for n in names:
    d = np.load(here / "build" / f"{n}_fit.npz"); V, F = d["V"].astype(np.float64), d["F"].astype(np.int64); add(V, F, COL[n])
    if n == "boot": add(V * [-1, 1, 1], F[:, ::-1], COL[n])
ht = D["head_tri"]; ht = ht[GH["skin_exterior"][ht].all(1)]; add(H, ht, (150, 180, 225)); hand = D["w"][:, [i for i, n in enumerate(D["bones"]) if str(n) in ("handL", "handR", "foreL", "foreR")]].sum(1) > .6; f = BT[hand[BT].all(1) & D["skin"][BT].all(1)]; add(BV, f, (150, 180, 225))
V, F, C = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs); ppm = h * .95 / (TOP - FLOOR); mid = np.array([0, (TOP + FLOOR) / 2, 0]); out = []
for v, ref, top, bot, cx in ((0, "front", 18, 1612, 481), (90, "side", 18, 1510, 700), (180, "back", 15, 1605, 479)):
    im = shot(V, F, v, 0, h, C, mid=mid, ppm=ppm)[:, h // 2 - 330:h // 2 + 330]; r = cv2.imread(str(here / "refs" / f"{ref}.png")); k = h * .95 / (bot - top); r = cv2.resize(r, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); y0 = int(top * k - h * .025); r = cv2.copyMakeBorder(r, max(-y0, 0), 200, 400, 400, cv2.BORDER_REPLICATE); y0 = max(y0, 0); x = int(cx * k) + 400; out += [r[y0:y0 + h, x - 330:x + 330], im]
cv2.imwrite(sys.argv[1], np.hstack(out), [cv2.IMWRITE_JPEG_QUALITY, 90]); print(np.hstack(out).shape)

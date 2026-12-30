"""Where does a film shimmer? Each picture is compared with its two neighbours after both have been moved onto it (optical flow); what then still differs is flicker.
usage: python flicker.py OUT.jpg FILM.mp4 seconds [seconds ...]     lengths of the takes"""
import sys, cv2, numpy as np
out, film, cuts = sys.argv[1], sys.argv[2], [float(v) for v in sys.argv[3:]]; cap = cv2.VideoCapture(film); F = []
while True:
    ok, f = cap.read()
    if not ok: break
    F.append(f)
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); H, W = F[0].shape[:2]; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); rows, i = [], 0
def bring(a, b):  # a moved onto b
    fl = dis.calc(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None); return cv2.remap(a, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_CUBIC)
for s in cuts:
    n = round(s * 60); T = F[i:i + n]; i += n; S = np.zeros((H, W), np.float32); k = 0
    for t in range(12, len(T) - 1, 5): b = T[t]; e = (bring(T[t - 1], b).astype(np.float32) + bring(T[t + 1], b)) / 2 - b; S += np.abs(e).mean(-1); k += 1
    S /= k; S = cv2.GaussianBlur(S, (0, 0), 2); heat = cv2.applyColorMap(np.clip(S * 9, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO); print(f"mean {S.mean():.2f}  worst 1 % {np.percentile(S, 99):.1f}  of 255"); rows.append(np.hstack([cv2.resize(T[len(T) // 2], (960, 540), interpolation=cv2.INTER_AREA), cv2.resize(heat, (960, 540), interpolation=cv2.INTER_AREA)]))
cv2.imwrite(out, np.vstack(rows), [1, 90])

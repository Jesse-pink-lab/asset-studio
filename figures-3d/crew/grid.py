"""Grey pictures with a measuring grid in the mesh's own units. usage: grid.py MESH.npz OUT.jpg "az,el;..." [size] [step] [zoom] [midx,midy,midz]"""
import sys, numpy as np, cv2; from grey import shot
d = np.load(sys.argv[1]); V, F = d["V"].astype(np.float64), d["F"].astype(np.int64); size = int(sys.argv[4]) if len(sys.argv) > 4 else 900; step = float(sys.argv[5]) if len(sys.argv) > 5 else .2; zoom = float(sys.argv[6]) if len(sys.argv) > 6 else 1; mid = np.array([float(q) for q in sys.argv[7].split(",")]) if len(sys.argv) > 7 else (V.min(0) + V.max(0)) / 2
ppm = size * .94 / np.ptp(V, axis=0).max() * zoom; out = []
for v in sys.argv[3].split(";"):
    az, el = [float(q) for q in v.split(",")]; im = shot(V, F, az, el, size, mid=mid, ppm=ppm).copy(); a, e = np.radians(az), np.radians(el); r = np.array([np.cos(a), 0, -np.sin(a)]); dd = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); u = np.cross(dd, r); lay = im.copy(); H = size / ppm / 2; ax = "x" if abs(r[0]) > .7 else "z"; sg = np.sign(r[0] if ax == "x" else r[2])
    for k in np.arange(np.ceil((mid @ r - H) / step), (mid @ r + H) / step): p = int(size / 2 + (k * step - mid @ r) * ppm); cv2.line(lay, (p, 0), (p, size), (90, 200, 90) if round(k) else (80, 80, 255), 1); cv2.putText(lay, f"{ax}{k * step * sg:.2f}", (p + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, .36, (140, 255, 140), 1, cv2.LINE_AA)
    for k in np.arange(np.ceil((mid @ u - H) / step), (mid @ u + H) / step): p = int(size / 2 - (k * step - mid @ u) * ppm); cv2.line(lay, (0, p), (size, p), (200, 160, 60) if round(k) else (80, 80, 255), 1); cv2.putText(lay, f"{k * step:.2f}", (2, p - 2), cv2.FONT_HERSHEY_SIMPLEX, .36, (255, 220, 120), 1, cv2.LINE_AA)
    out.append(cv2.addWeighted(lay, .55, im, .45, 0))
cv2.imwrite(sys.argv[2], np.hstack(out), [cv2.IMWRITE_JPEG_QUALITY, 90])

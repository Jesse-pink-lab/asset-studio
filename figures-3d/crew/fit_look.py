"""Shows the fitted head beside the photographs it was fitted to: grey head, outline over the photograph."""
import sys; from pathlib import Path; import numpy as np, cv2
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root / "art")]
import raster; from body import H, GH
name = sys.argv[1]; f = np.load(root / "art/fit" / f"{name}.npz"); F = H["triangles"]; sk = GH["skin_exterior"] if "skin_exterior" in GH else GH["skin"]; F = F[sk[F].all(1) | GH["eye_interiors"][F].all(1) | GH["eyes"][F].all(1) if "eyes" in GH else sk[F].all(1)]
rows = []
for k in range(3):
    im = f["panels"][k]; h, w = im.shape[:2]; P, V = f["pixels"][k], f["posed"][k]; T = P[F]
    # nearest triangle wins: raster.fill keeps the last one drawn, so draw from far to near
    z = V[F][:, :, 2].mean(1); o = np.argsort(-np.abs(z)); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    tid, bar = raster.fill(T[o].astype(np.float64), w, h); on = tid >= 0; N = np.zeros_like(V); [np.add.at(N, F[:, c], n) for c in range(3)]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    nn = np.einsum("nk,nkc->nc", bar[on], N[F[o][tid[on]]]); nn /= np.linalg.norm(nn, axis=1, keepdims=True); L = np.array([-.35, -.5, -.8]); L /= np.linalg.norm(L); s = np.clip(np.abs(nn @ L), 0, 1); g = np.full((h, w, 3), 90, np.uint8); g[on] = (s[:, None] * 200 + 30).astype(np.uint8)
    e = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0; a = im.copy(); a[e] = [0, 255, 0]; lm, ft = f["landmarks"][k], f["fitted"][k]
    for p, q in zip(lm, ft):
        if np.isfinite(p).all(): cv2.circle(a, (int(p[0]), int(p[1])), 1, (255, 40, 40), -1); cv2.circle(a, (int(q[0]), int(q[1])), 1, (40, 160, 255), -1)
    rows.append(np.vstack([im, g, a]))
cv2.imwrite(sys.argv[2], cv2.cvtColor(np.hstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

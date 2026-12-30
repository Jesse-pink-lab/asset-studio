"""The bare head with a given picture, for looking at. usage: head_look.py PICTURE.png OUT.glb"""
import sys; sys.path[:0] = ["crew", "art"]; import numpy as np, cv2, man, out; from body import H as HM, GH; import codes
d, s = man.load(); V = d["head"].astype(np.float64) * s; F = HM["triangles"]; UV = HM["triangle_uvs"].astype(np.float64); k = GH["skin_exterior"][F].all(1); src, f, uv = out.corners(V, F[k], np.stack([UV[..., 0], 1 - UV[..., 1]], -1)[k]); N = np.zeros_like(V); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[k]; [np.add.at(N, F[k][:, c], n) for c in range(3)]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-20
im = cv2.imread(sys.argv[1]); cv2.imwrite("crew/build/_look.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 94]); e = GH["eye_interiors"]; ef = F[e[F].all(1)]; rest = F[(GH["mouth_sock"] | GH["skin"] | GH["eye_sockets"])[F].all(1) & ~k]
iris = cv2.imread("art/refs/iris.png"); h = iris.shape[0] // 2; iris = iris[h:, :h]; cv2.imwrite("crew/build/_iris.jpg", iris, [cv2.IMWRITE_JPEG_QUALITY, 94]); uve = np.zeros((len(V), 2))
for nm in ("left_eye", "right_eye"): c, r = codes.ball(V, nm); i = np.nonzero(GH[nm] & e)[0]; q = V[i] - c; q /= np.linalg.norm(q, axis=1, keepdims=True); a = np.arccos(np.clip(q[:, 2], -1, 1)); rr = np.minimum(a / np.radians(25.5) * .225, .49); w = np.hypot(q[:, 0], q[:, 1]) + 1e-9; uve[i] = np.stack([.5 + q[:, 0] / w * rr, .5 - q[:, 1] / w * rr], 1)
ms = [dict(name="head", V=V[src], N=N[src], F=f, uv=uv, picture="skin", rough=.55), dict(name="eyes", V=V, F=ef, uv=uve, picture="iris", rough=.2)]
if len(rest): ms.append(dict(name="inside", V=V, F=rest, colour=(.045, .015, .012), rough=.9, both=True))
out.plain(sys.argv[2], ms, {"skin": "crew/build/_look.jpg", "iris": "crew/build/_iris.jpg"})

"""Lays Astra's sharp pictures over the owner's small original: how far has anything moved? Then bends the sharp picture back by what is left.

usage: lay.py NAME [NAME ...]     faces: face_front face_portrait face_side; whole views: portrait front side
-> crew/look/lay_NAME.jpg (original | sharp picture made as soft as the original | both in turn as a chessboard | sharp), crew/refs/true_NAME.png (sharp, every feature where the original has it)
"""
import sys, json; from pathlib import Path; import numpy as np, cv2
h = Path(__file__).resolve().parent; C = json.loads((h / "look/crops.json").read_text()); IM = dict(face_front="b_front", face_side="c_side", face_portrait="a_close", portrait="a_close", front="b_front", side="c_side")
def lay(n):
    o = cv2.imread(str(h / f"look/{IM[n]}.png")); 
    if n in C: x0, x1, y0, y1 = C[n]; o = o[y0:y1, x0:x1]
    s = cv2.imread(str(h / f"refs/sharp_{n}.png")); H, W = o.shape[:2]; m = cv2.resize(s, (W, H), interpolation=cv2.INTER_AREA)
    # the original's true pixels are seven of these wide: make the sharp picture equally soft
    small = lambda q: cv2.resize(cv2.resize(q, (round(W / 7), round(H / 7)), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_CUBIC); a, b = small(o), small(m); L = lambda q: cv2.cvtColor(q, cv2.COLOR_BGR2LAB)[..., 0]
    # first a common shift and size, then what every place still moved on its own
    warp = np.eye(2, 3, dtype=np.float32); 
    try: cc, warp = cv2.findTransformECC(L(a).astype(np.float32), L(b).astype(np.float32), warp, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error: cc = 0
    sx, sy = np.hypot(warp[0, 0], warp[1, 0]), np.hypot(warp[0, 1], warp[1, 1]); c = warp @ [W / 2, H / 2, 1] - [W / 2, H / 2]; b2 = cv2.warpAffine(b, warp, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    flow = cv2.calcOpticalFlowFarneback(L(a), L(b2), None, .5, 4, 41, 6, 7, 1.5, cv2.OPTFLOW_FARNEBACK_GAUSSIAN); flow = cv2.GaussianBlur(flow, (0, 0), 7); g = cv2.GaussianBlur(np.hypot(cv2.Sobel(L(a).astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(L(a).astype(np.float32), cv2.CV_32F, 0, 1)), (0, 0), 6); on = g > np.percentile(g, 55); mag = np.hypot(flow[..., 0], flow[..., 1])[on]
    print(f"{n}: common shift {c.round(1)} px, size x {sx:.3f} y {sy:.3f}, agreement {cc:.3f}; then single places move by (in pixels of the owner's screenshot) half under {np.median(mag) / 7:.2f}, nine of ten under {np.percentile(mag, 90) / 7:.2f}, worst {mag.max() / 7:.2f}")
    k = s.shape[1] / W; yy, xx = np.mgrid[0:s.shape[0], 0:s.shape[1]].astype(np.float32); u, v = (xx + .5) / k - .5, (yy + .5) / (s.shape[0] / H) - .5; f = cv2.resize(flow, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_CUBIC); u2, v2 = u + f[..., 0], v + f[..., 1]; X, Y = warp[0, 0] * u2 + warp[0, 1] * v2 + warp[0, 2], warp[1, 0] * u2 + warp[1, 1] * v2 + warp[1, 2]; t = cv2.remap(s, (X + .5) * k - .5, (Y + .5) * (s.shape[0] / H) - .5, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE); cv2.imwrite(str(h / f"refs/true_{n}.png"), t)
    t0 = small(cv2.resize(t, (W, H), interpolation=cv2.INTER_AREA)); ch = (np.add.outer(np.arange(H) // 40, np.arange(W) // 40) % 2 == 0)[..., None]; board = np.where(ch, a, t0); R = lambda q: cv2.resize(q, (round(W * 900 / H), 900), interpolation=cv2.INTER_AREA); cv2.imwrite(str(h / f"look/lay_{n}.jpg"), np.hstack([R(o), R(t0), R(board), R(t)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
if __name__ == "__main__":
    for n in sys.argv[1:]: lay(n)

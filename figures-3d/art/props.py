"""Simulated grain sacks and split boulders, written as shapes the model scripts can place: models/lib/sacks.ts and models/lib/stones.ts."""
from pathlib import Path
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter, map_coordinates
from garment import nets, neighbours, average
root = Path(__file__).resolve().parent.parent
def vnorm(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
@njit(cache=True)
def settle(p, E, L, S, SL, F, tie, steps, dt, fill, push, lean, seed):
    """A bag of cloth pushed out by the grain in it, resting on the ground, its neck drawn in by a cord."""
    n = len(p); v = np.zeros((n, 3)); np.random.seed(seed)
    for s in range(steps):
        t = min(1.0, s / (steps * 0.35)); f = np.zeros((n, 3))
        for q in range(len(F)):
            a, b, c = F[q, 0], F[q, 1], F[q, 2]; e1, e2 = p[b] - p[a], p[c] - p[a]; nx, ny, nz = e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]; y = (p[a, 1] + p[b, 1] + p[c, 1]) / 3; pr = max(0.0, fill - y) * push * t / 6
            for k in (a, b, c): f[k, 0] += nx * pr; f[k, 1] += ny * pr; f[k, 2] += nz * pr
        x = p.copy(); g = 9.8 * min(1.0, max(0.0, (s / steps - 0.30) / 0.25)); v += f * dt; v[:, 1] -= g * dt; v *= 1 - 3.0 * dt; p = p + v * dt
        for r in range(6):
            for C, LL, k in ((E, L, 0.9), (S, SL, 0.25)):
                for q in range(len(C)):
                    i, j = C[q, 0], C[q, 1]; d = p[i] - p[j]; l = np.sqrt((d * d).sum()) + 1e-9; g = (l - LL[q]) / l * 0.5 * (k if l > LL[q] else k * 0.35); p[i] -= d * g; p[j] += d * g
            m = np.zeros(3); w = 0
            for i in range(n):
                if tie[i] > 0: m += p[i]; w += 1
            if w: m /= w
            sx, sz = (lean * t - m[0]) * 0.25, -m[2] * 0.25
            for i in range(n):
                if p[i, 1] > fill * 0.8:      # the loose top follows the neck, which stays over the base
                    k2 = min(1.0, (p[i, 1] - fill * 0.8) / 0.15); p[i, 0] += sx * k2; p[i, 2] += sz * k2
                if tie[i] > 0:
                    d0, d2 = p[i, 0] - m[0], p[i, 2] - m[2]; l = np.sqrt(d0 * d0 + d2 * d2) + 1e-9; big = 0.034 + (1 - t) * 0.3
                    if l > big: p[i, 0] = m[0] + d0 / l * big; p[i, 2] = m[2] + d2 / l * big
                    p[i, 1] += (m[1] - p[i, 1]) * 0.3
                if p[i, 1] < 0: p[i, 1] = 0; p[i, 0] = p[i, 0] * 0.3 + x[i, 0] * 0.7; p[i, 2] = p[i, 2] * 0.3 + x[i, 2] * 0.7
        c0, c2 = p[:, 0].mean(), p[:, 2].mean(); p[:, 0] -= c0 * 0.05; p[:, 2] -= c2 * 0.05; v = (p - x) / dt
    return p
def sack(seed, fill, wide=0.52, tall=0.98, lean=0.0, n=44, m=34):
    a = np.linspace(0, 1, n, endpoint=False); rest = []; pos = []; g = np.random.default_rng(seed)
    for j in range(m):
        y = tall * j / (m - 1); o = min(1, j / 6)
        for q in a:
            side = q * 2; f = side < 1; u = side if f else 2 - side; x = (u - 0.5) * wide; rest.append((q * 2 * wide, y)); th = q * 2 * np.pi; r = 0.5 * wide * (0.62 + 0.38 * o); pos.append(((-np.cos(th) * r) * o + x * (1 - o), y + g.normal(0, 0.002), (np.sin(th) * 0.13 * (1 if True else 1)) * o + (0.012 if f else -0.012) * (1 - o)))
    P = np.array(pos); R = np.array(rest); i = np.arange(n * m).reshape(m, n); A, B, C, D = i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]; Q = np.stack([A, B, C, D], -1).reshape(-1, 4); F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); dx, dy = 2 * wide / n, tall / (m - 1)
    E = np.concatenate([np.stack([A, B], -1).reshape(-1, 2), np.stack([A, D], -1).reshape(-1, 2), np.stack([i[-1], np.roll(i[-1], -1)], -1)]); L = np.concatenate([np.full(A.size, dx), np.full(A.size, dy), np.full(n, dx)]); S = np.concatenate([np.stack([A, C], -1).reshape(-1, 2), np.stack([B, D], -1).reshape(-1, 2)]); SL = np.full(len(S), np.hypot(dx, dy)); seam = np.stack([i[0][: n // 2], i[0][::-1][: n // 2]], 1); E = np.concatenate([E, seam]); L = np.concatenate([L, np.full(len(seam), 0.004)])
    if (vnorm(P, F) * (P - [0, tall / 2, 0])).sum() < 0: F = F[:, ::-1]
    tie = np.zeros(n * m); tie[i[int(m * 0.80)]] = 1; tie[i[int(m * 0.80) + 1]] = 1
    X = settle(P, E.astype(np.int64), L, S.astype(np.int64), SL, F.astype(np.int64), tie, 1500, 1 / 400, fill, 7.0e5, lean, seed); X[:, [0, 2]] -= X[:, [0, 2]].mean(0); X[:, 1] -= X[:, 1].min(); neck = X[tie > 0].mean(0); return X, F, np.stack([R[:, 0], R[:, 1]], 1), neck
def stone(seed, h=0.062):
    g = np.random.default_rng(seed); N = np.concatenate([g.normal(0, 1, (12, 3)), np.eye(3), -np.eye(3)]); N /= np.linalg.norm(N, axis=1, keepdims=True); d = g.uniform(0.60, 0.98, 18); ax = np.arange(-1.8, 1.81, h); X = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1); D = np.full(X.shape[:3], -9.0); k = 0.05
    for a, b in zip(N, d): e = X @ a - b; q = np.clip(0.5 + 0.5 * (D - e) / k, 0, 1); D = e * (1 - q) + D * q + k * q * (1 - q)
    nz = sum(w * (lambda z: z / z.std())(gaussian_filter(g.normal(0, 1, D.shape), s)) for w, s in ((0.018, 1.1), (0.035, 2.6), (0.05, 6.0))); V, Q = nets(D + nz, np.full(3, -1.8), h); F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); import fast_simplification as fs; v, f = fs.simplify(V.astype(np.float32), F.astype(np.int32), target_count=620, agg=4); v = v.astype(float); return v / np.abs(v).max(0), f
def ts(path, name, shapes, extra=""):
    r = lambda a, k=4: "[" + ",".join(f"{x:.{k}f}".rstrip("0").rstrip(".") if "." in f"{x:.{k}f}" else str(x) for x in np.asarray(a).ravel()) + "]"
    body = ",\n".join("    { pos: " + r(V) + ", nor: " + r(N, 3) + ", uv: " + r(U, 3) + ", idx: [" + ",".join(map(str, np.asarray(F).ravel())) + "] }" for V, N, U, F in shapes)
    path.write_text(f"// Written by art/props.py. Do not edit by hand.\nimport type {{ Shape }} from \"./kit\";\nexport const {name}: Shape[] = [\n{body},\n];\n{extra}", encoding="utf-8")
if __name__ == "__main__":
    out, necks, laid = [], [], []
    for seed, fill, lean in ((1, 0.62, 0.02), (2, 0.56, 0.09), (5, 0.66, -0.05)):
        X, F, U, neck = sack(seed, fill, lean=lean); print("sack", X.min(0).round(2), X.max(0).round(2), "neck", neck.round(2)); w, h = 0.5, 0.80; laid.append((X, vnorm(X, F), U, F))
        # The same sack stood on its base: turned until the neck is on top, its foot flattened.
        base = X[:44].mean(0); a = neck - base; a /= np.linalg.norm(a); k = np.cross(a, [0, 1, 0]); c = a[1]; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); R = np.eye(3) + K + K @ K / (1 + c); X = (X - base) @ R.T; neck = (neck - base) @ R.T; X[:, 1] = np.where(X[:, 1] < 0.06, 0.06 + (X[:, 1] - 0.06) * 0.35, X[:, 1]); y0 = X[:, 1].min(); X[:, 1] -= y0; neck[1] -= y0; mid = X[X[:, 1] < 0.4][:, [0, 2]].mean(0); X[:, [0, 2]] -= mid; neck[[0, 2]] -= mid; V = X / [w, h, w]; out.append((V, vnorm(X, F), U, F)); necks.append(neck / [w, h, w])
    ts(root / "models/lib/sacks.ts", "SACKS", out, "/** Where the cord ties each sack, in the same unit frame. */\nexport const NECKS: number[][] = " + str([list(map(lambda q: round(float(q), 3), n)) for n in necks]) + ";\n"); ts(root / "models/lib/laid.ts", "LAID", laid)
    st = []
    for k in range(8): v, f = stone(20 + k); n = vnorm(v, f); a = np.abs(n); U = np.where((a[:, :1] > a[:, 1:2]) & (a[:, :1] > a[:, 2:]), v[:, [2, 1]], np.where(a[:, 1:2] > a[:, 2:], v[:, [0, 2]], v[:, [0, 1]])); st.append((v * 0.5 + [0, 0.5, 0], n, U * 0.6, f))
    ts(root / "models/lib/stones.ts", "STONES", st); print("stones", [len(s[3]) for s in st])

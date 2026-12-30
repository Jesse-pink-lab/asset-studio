"""Finds which body vertex each GNM Head vertex corresponds to. Writes art/head_to_body.npy."""
from pathlib import Path
import numpy as np
from collections import defaultdict, deque
from scipy.spatial import cKDTree
root = Path(__file__).resolve().parent
W = root.parent / "third_party/weights"
b, h = np.load(W / "gnm_body.npz"), np.load(W / "gnm_head.npz")
gn = list(b["vertex_group_names"]); idx = np.nonzero(b["vertex_groups"][gn.index("head")] > 0)[0]
Eb = b["expression_basis"][:, idx].transpose(1, 0, 2).reshape(len(idx), -1); Eh = h["expression_basis"].transpose(1, 0, 2).reshape(17821, -1)
sb, sh = np.linalg.norm(Eb, axis=1), np.linalg.norm(Eh, axis=1)
print("expression energy body/head", sb.sum(), sh.sum(), "expressive", (sh > 1e-3).sum())
rng = np.random.default_rng(0); R = rng.standard_normal((Eb.shape[1], 24)).astype(np.float32)
strong = np.nonzero(sh > np.percentile(sh, 60))[0]
d, j = cKDTree(Eb @ R).query(Eh[strong] @ R, k=2)
sure = d[:, 0] < 0.02 * d[:, 1] + 1e-6
print("fingerprint matches", sure.sum(), "of", len(strong), "median dist", np.median(d[:, 0]))
m = np.full(17821, -1, np.int64); m[strong[sure]] = idx[j[sure, 0]]
Qb, Qh = b["quads"], h["quads"]
edge = {}
for q in Qb:
    for k in range(4): edge[(q[k], q[(k + 1) % 4])] = (q[(k + 2) % 4], q[(k + 3) % 4])
at = defaultdict(list)
for qi, q in enumerate(Qh):
    for v in q: at[v].append(qi)
todo = deque(range(len(Qh))); idle = 0; clash = 0
while todo and idle <= len(todo):
    qi = todo.popleft(); q = Qh[qi]; done = False
    for k in range(4):
        a, c = m[q[k]], m[q[(k + 1) % 4]]
        if a >= 0 and c >= 0 and (a, c) in edge:
            e, f = edge[(a, c)]
            for v, t in ((q[(k + 2) % 4], e), (q[(k + 3) % 4], f)):
                if m[v] >= 0 and m[v] != t: clash += 1
                m[v] = t
            done = True; break
    if done: idle = 0
    else: todo.append(qi); idle += 1
print("matched", (m >= 0).sum(), "clashes", clash, "unique", len(np.unique(m[m >= 0])))
ok = m >= 0
P, Q = h["template_vertex_positions"][ok], b["template_vertex_positions"][m[ok]]
Pc, Qc = P - P.mean(0), Q - Q.mean(0); U, S, Vt = np.linalg.svd(Pc.T @ Qc); R = (U @ Vt).T; s = S.sum() / (Pc ** 2).sum()
e = np.linalg.norm(s * Pc @ R.T - Qc, axis=1) * 1000
print("template residual: scale", round(float(s), 4), "mean mm", e.mean().round(2), "95% mm", np.percentile(e, 95).round(2))
np.save(root / "head_to_body.npy", m)

"""A small position-based cloth solver (XPBD with many tiny steps), compiled with numba."""
import numpy as np
from numba import njit

def springs(V, Q):
    """Edges, diagonals and two-apart bending pairs of a quad sheet, with their rest lengths."""
    E = np.concatenate([Q[:, [k, (k + 1) % 4]] for k in range(4)]); own = np.tile(np.arange(len(Q)), 4); at = np.repeat(np.arange(4), len(Q))
    s = np.sort(E, 1); key = s[:, 0].astype(np.int64) * len(V) + s[:, 1]; o = np.argsort(key, kind="stable"); key = key[o]
    first = np.r_[True, key[1:] != key[:-1]]; edges = s[o][first]
    pair = np.nonzero(key[1:] == key[:-1])[0]; a, b = o[pair], o[pair + 1]
    def across(e, v):  # the neighbour of v on the far side of edge e's quad
        q, k = own[e], at[e]; p0, p1, p2, p3 = Q[q, k], Q[q, (k + 1) % 4], Q[q, (k + 2) % 4], Q[q, (k + 3) % 4]
        return np.where(p0 == v, p3, p2)
    v0, v1 = s[o][pair][:, 0], s[o][pair][:, 1]
    skip = np.unique(np.sort(np.concatenate([np.stack([across(a, v0), across(b, v0)], 1), np.stack([across(a, v1), across(b, v1)], 1)]), 1), axis=0); skip = skip[skip[:, 0] != skip[:, 1]]
    diag = np.concatenate([Q[:, [0, 2]], Q[:, [1, 3]]])
    ln = lambda p: np.linalg.norm(V[p[:, 0]] - V[p[:, 1]], axis=1)
    return edges, ln(edges), diag, ln(diag), skip, ln(skip)

@njit(cache=True, fastmath=True)
def sample(D, lo, h, x, y, z):
    fx, fy, fz = (x - lo[0]) / h, (y - lo[1]) / h, (z - lo[2]) / h
    i, j, k = int(np.floor(fx)), int(np.floor(fy)), int(np.floor(fz))
    if i < 0 or j < 0 or k < 0 or i >= D.shape[0] - 1 or j >= D.shape[1] - 1 or k >= D.shape[2] - 1: return 1.0, 0.0, 0.0, 0.0
    u, v, w = fx - i, fy - j, fz - k
    a, b, c, d = D[i, j, k], D[i, j, k + 1], D[i, j + 1, k], D[i, j + 1, k + 1]
    e, f, g, q = D[i + 1, j, k], D[i + 1, j, k + 1], D[i + 1, j + 1, k], D[i + 1, j + 1, k + 1]
    x0 = (a * (1 - w) + b * w) * (1 - v) + (c * (1 - w) + d * w) * v; x1 = (e * (1 - w) + f * w) * (1 - v) + (g * (1 - w) + q * w) * v
    y0 = (a * (1 - w) + b * w) * (1 - u) + (e * (1 - w) + f * w) * u; y1 = (c * (1 - w) + d * w) * (1 - u) + (g * (1 - w) + q * w) * u
    z0 = (a * (1 - v) + c * v) * (1 - u) + (e * (1 - v) + g * v) * u; z1 = (b * (1 - v) + d * v) * (1 - u) + (f * (1 - v) + q * v) * u
    return x0 * (1 - u) + x1 * u, (x1 - x0) / h, (y1 - y0) / h, (z1 - z0) / h

@njit(cache=True, fastmath=True)
def pull(p, w, E, L, soft, push):
    """Distance constraints; `push` is how much of the correction applies when a spring is squeezed."""
    for c in range(len(E)):
        i, j = E[c, 0], E[c, 1]; ws = w[i] + w[j]
        if ws == 0: continue
        dx, dy, dz = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]; l = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9; C = l - L[c]
        k = C / (l * (ws + soft)) * (1.0 if C > 0 else push)
        a, b = -w[i] * k, w[j] * k
        p[i, 0] += a * dx; p[i, 1] += a * dy; p[i, 2] += a * dz; p[j, 0] += b * dx; p[j, 1] += b * dy; p[j, 2] += b * dz

@njit(cache=True, fastmath=True)
def near(p, rest, cell, reach, out, cap):
    """Pairs that are close now but apart in the rest sheet."""
    n = len(p); size = 1 << 17; head = np.full(size, -1, np.int32); nxt = np.full(n, -1, np.int32); g = np.empty((n, 3), np.int64)
    for i in range(n):
        for k in range(3): g[i, k] = int(np.floor(p[i, k] / cell))
        q = (g[i, 0] * 73856093 ^ g[i, 1] * 19349663 ^ g[i, 2] * 83492791) & (size - 1); nxt[i] = head[q]; head[q] = i
    m = 0
    for i in range(n):
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    q = ((g[i, 0] + a) * 73856093 ^ (g[i, 1] + b) * 19349663 ^ (g[i, 2] + c) * 83492791) & (size - 1); j = head[q]
                    while j >= 0:
                        if j < i:
                            d = (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2
                            if d < cell * cell:
                                r = (rest[i, 0] - rest[j, 0]) ** 2 + (rest[i, 1] - rest[j, 1]) ** 2 + (rest[i, 2] - rest[j, 2]) ** 2
                                if r > reach * reach and m < cap: out[m, 0] = i; out[m, 1] = j; m += 1
                        j = nxt[j]
    return m

@njit(cache=True, fastmath=True)
def run(rest, goal, pin, band, ring, rows, E, EL, S, SL, B, BL, es, ss, bs, inv, D, lo, h, gap, steps, dt, thick, mu, air, tight, gx, seed):
    """pin 1 = follows goal. band 1 = held in a ring: may slide round but not leave ring radius `ring[i]` about axis row rows[i] (point, direction, station)."""
    n = len(rest); x = rest.copy(); np.random.seed(seed)
    for i in range(n):
        for k in range(3): x[i, k] += (np.random.random() - 0.5) * 0.003 if pin[i] == 0 else 0.0
    v = np.zeros((n, 3)); w = np.where(pin > 0, 0.0, inv); p = x.copy(); pairs = np.empty((n * 14, 2), np.int32); m = 0; g2 = 1 / (dt * dt)
    for s in range(steps):
        t = min(1.0, s / (steps * tight)); t = t * t * (3 - 2 * t); calm = air if s < steps * 0.75 else air * 5
        sway = gx * np.sin(6.283 * s / steps * 3) * max(0.0, 1 - s / (steps * 0.6))
        for i in range(n):
            if w[i] == 0:
                for k in range(3): p[i, k] = rest[i, k] + (goal[i, k] - rest[i, k]) * t
            else:
                v[i, 1] -= 9.8 * dt; v[i, 0] += sway * dt; v[i, 2] += sway * 0.6 * dt
                for k in range(3): v[i, k] *= 1 - calm * dt; p[i, k] = x[i, k] + v[i, k] * dt
        pull(p, w, E, EL, es * g2, 0.55); pull(p, w, S, SL, ss * g2, 0.35); pull(p, w, B, BL, bs * g2, 1.0)
        if thick > 0:
            if s % 6 == 0: m = near(p, rest, thick * 1.5, thick * 1.9, pairs, len(pairs))
            for c in range(m):
                i, j = pairs[c, 0], pairs[c, 1]; ws = w[i] + w[j]
                if ws == 0: continue
                dx, dy, dz = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]; l = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
                if l < thick:
                    k = (l - thick) / (l * ws) * 0.6; a, b = -w[i] * k, w[j] * k
                    p[i, 0] += a * dx; p[i, 1] += a * dy; p[i, 2] += a * dz; p[j, 0] += b * dx; p[j, 1] += b * dy; p[j, 2] += b * dz
        for i in range(n):
            if w[i] == 0: continue
            if band[i] > 0:
                r = rows[i]; q0, q1, q2 = p[i, 0] - r[0], p[i, 1] - r[1], p[i, 2] - r[2]; a = q0 * r[3] + q1 * r[4] + q2 * r[5]; q0 -= a * r[3]; q1 -= a * r[4]; q2 -= a * r[5]; l = np.sqrt(q0 * q0 + q1 * q1 + q2 * q2) + 1e-9
                keep = r[7] + (r[6] - r[7]) * t; big = ring[i] + (1 - t) * 0.16; f = min(l, big) / l
                p[i, 0] = r[0] + r[3] * keep + q0 * f; p[i, 1] = r[1] + r[4] * keep + q1 * f; p[i, 2] = r[2] + r[5] * keep + q2 * f
            d, nx, ny, nz = sample(D, lo, h, p[i, 0], p[i, 1], p[i, 2])
            if d < gap:
                l = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9; nx /= l; ny /= l; nz /= l; k = min(gap - d, 0.01)
                p[i, 0] += nx * k; p[i, 1] += ny * k; p[i, 2] += nz * k
                dx, dy, dz = p[i, 0] - x[i, 0], p[i, 1] - x[i, 1], p[i, 2] - x[i, 2]; a = dx * nx + dy * ny + dz * nz; dx -= a * nx; dy -= a * ny; dz -= a * nz
                p[i, 0] -= dx * mu; p[i, 1] -= dy * mu; p[i, 2] -= dz * mu
            if p[i, 1] < 0.012: p[i, 1] = 0.012
        for i in range(n):
            for k in range(3): v[i, k] = (p[i, k] - x[i, k]) / dt; x[i, k] = p[i, k]
            sp = np.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2)
            if sp > 4: v[i] *= 4 / sp
    e = 0.0
    for i in range(n): e += np.sqrt(v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2)
    return x, e / n

def drape(V, Q, pin, goal, field, band=None, ring=None, rows=None, stretch=1e-4, shear=6e-3, bend=0.25, weight=0.36, gap=0.006, seconds=1.7, dt=1 / 800, thick=0.0075, friction=0.35, air=1.2, tight=0.45, sway=1.5, seed=3):
    n = len(V); D, lo, h = field; e, el, s, sl, b, bl = springs(V, Q)
    a = np.linalg.norm(np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]]), axis=1).sum() / 2; inv = n / (a * weight)
    band = np.zeros(n) if band is None else band; ring = np.zeros(n) if ring is None else ring; rows = np.zeros((n, 8)) if rows is None else rows
    return run(V.astype(np.float64), goal.astype(np.float64), pin.astype(np.float64), band.astype(np.float64), ring.astype(np.float64), rows.astype(np.float64), e.astype(np.int64), el, s.astype(np.int64), sl, b.astype(np.int64), bl,
               stretch, shear, bend, inv, D.astype(np.float64), np.asarray(lo, np.float64), float(h), gap, int(seconds / dt), dt, thick, friction, air, tight, sway, seed)

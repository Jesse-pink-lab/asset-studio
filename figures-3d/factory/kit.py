"""The second way to a shape: what is put together from rods, boards, rings, cords and wickerwork is built part by part.

A photograph does not tell the network how bars, spokes or withies run on behind each other. It guesses, and they come out torn, melted or miscounted
(marks: bird cage 5, basket of apples 4, stocks 5, spinning wheel 4). An order with "parts" is built here instead. Everything after that, from the
clay pictures to paint, weight and film, is the same for both ways.

third_party/venv/Scripts/python.exe factory/kit.py NAME [PICTURE.png]      builds an order's parts, checks them and shows them as grey clay
"""
import itertools, json, sys, zlib
from pathlib import Path
import numpy as np
here = Path(__file__).resolve().parent; root = here.parent; sys.path[:0] = [str(here), str(root / "art")]

GUIDE = """Metres; y is up and the ground is y = 0; the middle of the thing stands over the origin, its front looks towards +z, x runs to the right as seen from the front.
Every part is one JSON object with exactly one of these shapes:
 {"rod": [[x,y,z], ...], "d": 0.012}   round rod, withy, pole or leg in a smooth line through the points; "d" may be a list, one diameter per point
 {"cord": [[x,y,z], ...], "d": 0.004}   string or rope, straight from point to point; "closed": true ties the ends together
 {"belt": [[x,y,z,radius], [x,y,z,radius]], "d": 0.004, "axis": [0,0,1]}   cord running round two wheels
 {"board": [width x, height y, depth z], "at": [x,y,z]}   board, beam or block with worn edges, "at" is its middle; "turn": [degrees about x, y, z]; "round": radius of the edges;
     "holes": [{"at": [x,y], "d": 0.1}]   round holes through its depth z, measured from its middle; {"at": [x,y], "size": [w,h]} for square ones
 {"turned": [[radius, height], ...], "at": [x,y,z]}   whatever is round about an axis: hubs, knobs, whorls, bowls, turned legs; "axis": [0,1,0] is the way its height runs; "holes" as for boards, "at" measured from the axis, run along it
 {"hoop": radius, "at": [x,y,z], "axis": [0,0,1], "d": 0.02}   ring; "d": [along the axis, outwards] makes a flat band; "arc": [from, to] in degrees leaves a gap
 {"basket": [diameter below, diameter above], "high": 0.28}   wickerwork with stakes and braided rim; "deep": the same two in the other direction if it is oval; "withy": 0.008; "stakes": 26; "handle": how far a bow handle rises above the rim; "full": true if something lies in it
 {"heap": "apple", "at": [x,y,z], "across": 0.42, "size": [0.05, 0.07], "high": 0.1, "leaves": 4}   fruit or other things that have an order of their own, heaped up round; "at" is the middle of the lowest layer
 {"leaf": [length, width], "at": [x,y,z], "turn": [degrees about x, y, z]}   also a feather, with "of": "feather" and a small width
 {"coil": radius, "at": [x,y,z], "axis": [0,1,0], "turns": 3, "d": 0.005}   cord wound tightly round a joint; the radius is that of what it goes round, "across": [r1, r2] if that is oval
 {"lash": [x,y,z], "turns": 3, "d": 0.0045}   hemp cord wound tight round whatever rods or beams cross at that point, two or three of them, and knotted. Take this for every tied joint; it finds their thickness itself
 {"straw": [width x, depth z], "at": [x,y,z], "high": 0.03, "count": 120, "long": 0.12}   loose straw, hay or chips lying on a floor at y
Any part may also have
 "of": the matter it is made of, where that is not the main one
 "times": 9, "step": [dx,dy,dz]   that many copies in a row
 "times": 12, "spin": [0,0,30], "about": [x,y,z]   that many copies, each turned that many degrees further about that point
 "mirror": "x" or "z"   and all of it once more on the other side
 "rough": 0 to 1, how unevenly it is worked (0.3 is usual, 0 for ironwork and turned pieces)
Rods that cross are tied with a lash or run through each other, every crossing that carries something, not only the outer ones; rods end 15 to 20 mm behind the joint; what lies in a thing (a perch, a lid) must rest on something.
Where parts are joined they run 5 to 10 mm into each other. Nothing floats, nothing lies exactly in the plane of something else."""

unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def rot(deg):
    x, y, z = np.radians(deg); cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
def towards(axis):
    """Turns +y to this direction."""
    y = unit(np.asarray(axis, float)); a = np.array([0, 0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0, 0]); x = unit(np.cross(y, a)); return np.stack([x, y, np.cross(x, y)], 1)
def smooth(P, step):
    """A soft line through points (Catmull-Rom), with no more points than its bends need."""
    P = np.asarray(P, float)
    if len(P) == 2: n = max(1, int(np.ceil(np.linalg.norm(P[1] - P[0]) / max(step * 3, 1e-6)))); t = np.linspace(0, 1, n + 1)[:, None]; return P[0] * (1 - t) + P[1] * t, np.linspace(0, 1, n + 1)
    Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]); out, at = [], []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1:i + 3]; turn = np.degrees(np.arccos(np.clip(unit(b - a) @ unit(c - b), -1, 1))) + np.degrees(np.arccos(np.clip(unit(c - b) @ unit(d - c), -1, 1))); n = int(np.clip(np.ceil(max(turn / 24, np.linalg.norm(c - b) / (step * 4))), 1, 12))
        for k in range(n + (i == len(Q) - 3)): t = k / n; out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - 3 * c + d - a) * t ** 3)); at.append((i - 1 + t) / (len(P) - 1))
    return np.array(out), np.array(at)
def tube(P, D, sides, closed=False, flat=None):
    """Skin round a line. `flat`: a band, given as a frame of two directions per point and half sizes, instead of a round section."""
    P = np.asarray(P, float); n = len(P); D = np.broadcast_to(np.asarray(D, float), n)
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else unit(np.gradient(P, axis=0))
    if flat is None:
        u = np.zeros((n, 3)); a = np.array([0, 1.0, 0]) if abs(T[0, 1]) < 0.9 else np.array([1.0, 0, 0]); u[0] = unit(np.cross(T[0], a))
        for i in range(1, n): u[i] = unit(u[i - 1] - T[i] * (u[i - 1] @ T[i]))
        w = np.cross(T, u); ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        if closed:      # the turn left over after one round is shared out along the ring
            e = unit(u[-1] - T[0] * (u[-1] @ T[0])); left = np.arctan2(e @ w[0], e @ u[0]); s = -left * np.arange(n) / n; u, w = u * np.cos(s)[:, None] + w * np.sin(s)[:, None], w * np.cos(s)[:, None] - u * np.sin(s)[:, None]
        V = P[:, None] + (u[:, None] * np.cos(ang)[None, :, None] + w[:, None] * np.sin(ang)[None, :, None]) * (D / 2)[:, None, None]
    else: A, B, sec = flat; V = P[:, None] + A[:, None] * sec[None, :, :1] + B[:, None] * sec[None, :, 1:]; sides = len(sec)
    F = []; m = n if closed else n - 1; k = np.arange(sides); k1 = (k + 1) % sides
    for i in range(m): a, b = i * sides, ((i + 1) % n) * sides; F += [np.stack([a + k, a + k1, b + k1], 1), np.stack([a + k, b + k1, b + k], 1)]
    V = V.reshape(-1, 3); F = np.concatenate(F)
    if not closed: V = np.concatenate([V, P[:1], P[-1:]]); F = np.concatenate([F, np.stack([np.full(sides, n * sides), k1, k], 1), np.stack([np.full(sides, n * sides + 1), (n - 1) * sides + k, (n - 1) * sides + k1], 1)])
    return V, F
def out(V, F):
    """Faces looking outwards."""
    vol = np.einsum("nc,nc->n", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum(); return (V, F) if vol > 0 else (V, F[:, ::-1])
def wobble(n, rng, soft=3):
    a = rng.normal(0, 1, (n + 4 * soft, 3)); k = np.hanning(2 * soft + 3); k /= np.sqrt((k ** 2).sum()); return np.stack([np.convolve(a[:, i], k, "same") for i in range(3)], 1)[2 * soft:2 * soft + n]

# ---- The shapes ---------------------------------------------------------------------------------------------------------------------------
def rod(p, rng, straight=False):
    P = np.asarray(p["cord" if straight else "rod"], float); d = p.get("d", 0.01); D = np.asarray(d if isinstance(d, list) else [d] * len(P), float); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); big = D.max(); r = p.get("rough", 0.0 if straight else 0.3)
    if straight: Q, at = P, np.linspace(0, 1, len(P))
    else: Q, at = smooth(P, max(L / 14, big * 1.5))
    S = np.interp(at, np.linspace(0, 1, len(D)), D); n = len(Q)
    if r and n > 2 or r and L > 6 * big and n == 2:
        if n < 5: t = np.linspace(0, 1, 5); Q = np.stack([np.interp(t, np.linspace(0, 1, n), Q[:, k]) for k in range(3)], 1); S = np.interp(t, np.linspace(0, 1, n), S); n = 5
        away = np.sin(np.linspace(0, np.pi, n))[:, None] ** 0.5; Q = Q + wobble(n, rng) * away * min(0.10 * big, 0.004 * L) * r * 3; S = S * (1 + 0.10 * r * wobble(n, rng, 1)[:, 0])
    return out(*tube(Q, S, p.get("sides", 6 if big < 0.009 else 8 if big < 0.03 else 12), p.get("closed", False)))
def belt(p, rng):
    a, b = np.asarray(p["belt"], float); ax = towards(p.get("axis", [0, 0, 1])); x, z = ax[:, 0], ax[:, 2]; d = p.get("d", 0.004); ra, rb = a[3] + d / 2, b[3] + d / 2; w = b[:3] - a[:3]; w = w - ax[:, 1] * (w @ ax[:, 1]); L = np.linalg.norm(w); g = np.arctan2(w @ z, w @ x); c = np.arccos(np.clip((ra - rb) / L, -1, 1)); P = []
    for m, r, f, t in ((a, ra, g + c, g + 2 * np.pi - c), (b, rb, g - c, g + c)):
        n = max(6, int(np.ceil((t - f) / 0.26)))
        for s in np.linspace(f, t, n): P.append(m[:3] + (x * np.cos(s) + z * np.sin(s)) * r)
    Q = []      # points along the straight runs too: shade is only known at points, and a run with none but its dark ends turned black
    for i, q in enumerate(P): e = P[(i + 1) % len(P)]; k = int(np.linalg.norm(e - q) / 0.045) + 1 if np.linalg.norm(e - q) > 0.3 * L else 1; Q += [q + (e - q) * j / k for j in range(k)]
    P = Q
    return out(*tube(P, d, 5, True))
def board(p, rng):
    """A beam as a row of eight-cornered sections along its longest side, so that its edges are broken and its faces are not dead flat."""
    s = np.asarray(p["board"], float); k = int(np.argmax(s)); a, b = [i for i in range(3) if i != k]; L, wa, wb = s[k], s[a], s[b]; r = min(p.get("round", 0.006), 0.35 * min(wa, wb), 0.3 * L); q = p.get("rough", 0.3); n = int(np.clip(round(L / 0.07), 1, 18))
    ka, kb = (int(np.clip(np.ceil(x / 0.07), 1, 8)) for x in (wa, wb)); M = 2 * (ka + kb + 2); line = lambda a, b, k: np.array(a) + (np.array(b, float) - a) * np.linspace(0, 1, k + 1)[:, None]      # wide faces get points inside them, or shade would only be known at the corners
    sec = lambda w, h, c: np.concatenate([line([-w + c, h], [w - c, h], ka), line([w, h - c], [w, -h + c], kb), line([w - c, -h], [-w + c, -h], ka), line([-w, -h + c], [-w, h - c], kb)]); rows, at = [], []
    for i, t in enumerate(np.concatenate([[-L / 2], np.linspace(-L / 2 + r, L / 2 - r, n + 1), [L / 2]])):
        end = i in (0, n + 2); c = sec(wa / 2 - (r if end else 0), wb / 2 - (r if end else 0), r); rows.append(c); at.append(t)
    rows = np.array(rows); at = np.array(at); m = len(at); g = wobble(m, rng, 1) * q; rows[:, :, 0] *= 1 + 0.02 * g[:, :1]; rows[:, :, 1] *= 1 + 0.02 * g[:, 1:2]; bend = wobble(m, rng, 2) * q * min(0.0035 * L, 0.08 * min(wa, wb)) * np.sin(np.linspace(0, np.pi, m))[:, None]
    V = np.zeros((m, M, 3)); V[:, :, a] = rows[:, :, 0] + bend[:, :1]; V[:, :, b] = rows[:, :, 1] + bend[:, 1:2]; V[:, :, k] = at[:, None]; F = []; i = np.arange(M); i1 = (i + 1) % M
    for j in range(m - 1): u, w = j * M, (j + 1) * M; F += [np.stack([u + i, u + i1, w + i1], 1), np.stack([u + i, w + i1, w + i], 1)]
    q = np.arange(M - 2)
    for u in (0, (m - 1) * M): F.append(np.stack([np.full(M - 2, u), u + 1 + q, u + 2 + q], 1) if u else np.stack([np.zeros(M - 2, int), 2 + q, 1 + q], 1))
    V, F = out(V.reshape(-1, 3), np.concatenate(F))
    if p.get("holes"): V, F = drill(V, F, p["holes"], s[2] * 1.5 + 0.02)
    return V, F
def drill(V, F, holes, deep, up=False):
    """Holes right through: along z, or for something turned (`up`) along its axis."""
    import trimesh
    solid = trimesh.Trimesh(V, F, process=False)
    for h in holes:
        c = trimesh.creation.box((h["size"][0], h["size"][1], deep)) if "size" in h else trimesh.creation.cylinder(h["d"] / 2, deep, sections=int(np.clip(h["d"] / 0.0022, 16, 48)))
        c.apply_translation([h["at"][0], h["at"][1], 0])
        if up: c.apply_transform([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        solid = trimesh.boolean.difference([solid, c], engine="manifold")
    return np.asarray(solid.vertices, float), np.asarray(solid.faces, np.int64)
def turned(p, rng):
    q = np.asarray(p["turned"], float); q = q if q[0, 1] <= q[-1, 1] else q[::-1]; n = p.get("sides", int(np.clip(np.ceil(q[:, 0].max() * 2 * np.pi / 0.012), 12, 30))); a = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = lambda r, y: np.stack([r * np.sin(a), np.full(n, y), r * np.cos(a)], 1); r = p.get("rough", 0.0)
    V = np.concatenate([ring(max(r_, 1e-4) * (1 + 0.03 * r * rng.normal()), y) for r_, y in q] + [[[0, q[0, 1], 0], [0, q[-1, 1], 0]]]); i = np.arange(n); i1 = (i + 1) % n; F = []
    for j in range(len(q) - 1): u, w = j * n, (j + 1) * n; F += [np.stack([u + i, u + i1, w + i1], 1), np.stack([u + i, w + i1, w + i], 1)]
    e = len(q) * n; F += [np.stack([np.full(n, e), i1, i], 1), np.stack([np.full(n, e + 1), e - n + i, e - n + i1], 1)]; V, F = out(V, np.concatenate(F))
    if p.get("holes"): V, F = drill(V, F, p["holes"], 2 * np.ptp(q[:, 1]) + 2 * np.abs(q[:, 1]).max() + 0.02, True)
    return V @ towards(p.get("axis", [0, 1, 0])).T, F
def hoop(p, rng):
    R = p["hoop"]; ax = towards(p.get("axis", [0, 1, 0])); x, y, z = ax.T; arc = p.get("arc"); whole = arc is None; n = int(np.clip(np.ceil((2 * np.pi if whole else np.radians(abs(arc[1] - arc[0]))) * R / 0.03), 14, 64)); a = np.linspace(0, 2 * np.pi, n, endpoint=False) if whole else np.radians(np.linspace(arc[0], arc[1], n + 1)); C = x * np.cos(a)[:, None] + z * np.sin(a)[:, None]; d = p.get("d", 0.01); q = p.get("rough", 0.0); P = C * R * (1 + 0.006 * q * np.sin(a * 3 + rng.uniform(0, 6)))[:, None]
    if not isinstance(d, list): return out(*tube(P, d, 8 if d > 0.012 else 6, whole))
    h, w = d[0] / 2, d[1] / 2; c = min(h, w) * 0.35; sec = np.array([[-h + c, w], [h - c, w], [h, w - c], [h, -w + c], [h - c, -w], [-h + c, -w], [-h, -w + c], [-h, w - c]]); return out(*tube(P, 0, 8, whole, (np.repeat(y[None], len(P), 0), C, sec)))
def basket(p, rng):
    """Stakes, withies that go before one and behind the next, a braided rim, a woven bottom where it can be seen, a bow handle."""
    b0, b1 = np.asarray(p["basket"], float) / 2; e0, e1 = np.asarray(p.get("deep", p["basket"]), float) / 2; H = p["high"]; w = p.get("withy", 0.008); S = 2 * (p.get("stakes", 26) // 2); full = p.get("full", False); bits = []
    belly = lambda t: 1 + 0.05 * np.sin(np.pi * np.clip(t, 0, 1)); half = lambda t: ((b0 + (b1 - b0) * t ** 0.8) * belly(t), (e0 + (e1 - e0) * t ** 0.8) * belly(t)); y0 = w * 0.8
    wall = lambda a, t, o=0.0: np.stack([(half(t)[0] + o) * np.sin(a), np.broadcast_to(y0 + (H - y0) * t, np.shape(a)), (half(t)[1] + o) * np.cos(a)], -1)
    for i in range(S):      # stakes, a little thicker than what is woven round them
        a = 2 * np.pi * i / S; bits.append(tube(np.array([wall(np.array(a), t) for t in np.linspace(0.0, 1.0, 5)]), w * 1.25 * rng.uniform(0.9, 1.1), 5))
    rows = int((H - 2.2 * w) / (w * 0.92)); n = S * 2; a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for r in range(rows):
        t = (r + 0.6) / (rows + 0.6); o = np.cos(a * S / 2 + np.pi * r) * w * 0.72 + rng.normal(0, 0.06 * w); P = wall(a, t, o); P[:, 1] += rng.normal(0, 0.10 * w) + np.sin(a * 2 + rng.uniform(0, 6)) * 0.14 * w; bits.append(tube(P, w * rng.uniform(0.86, 1.08), 5, True))
    m = 72; b = np.linspace(0, 2 * np.pi, m, endpoint=False); X, Z = half(1.0)
    for k in range(3): f = b * 18 + 2 * np.pi * k / 3; g = w * 1.05; bits.append(tube(np.stack([(X + g * np.cos(f)) * np.sin(b), H + g * np.sin(f) * 0.9, (Z + g * np.cos(f)) * np.cos(b)], -1), w * 1.5, 5, True))
    b0_, e0_ = half(0.0)
    if full: V = np.concatenate([wall(a, 0.02, -w * 0.5), [[0, y0, 0]]]); i = np.arange(n); bits.append((np.concatenate([V, V - [0, w * 0.5, 0]]), np.concatenate([np.stack([i, (i + 1) % n, np.full(n, n)], 1), np.stack([n + 1 + (i + 1) % n, n + 1 + i, np.full(n, 2 * n + 1)], 1)])))
    else:
        for i in range(4): c = np.pi * i / 4 + 0.1; q = np.array([np.sin(c) * b0_, 0, np.cos(c) * e0_]); bits.append(tube(np.stack([-q, q]) + [0, y0, 0], w * 1.2, 5))
        for r in range(int(min(b0_, e0_) / (w * 1.02))): s = (r + 0.7) * w * 1.02 / min(b0_, e0_); c = np.linspace(0, 2 * np.pi, 32, endpoint=False); bits.append(tube(np.stack([np.sin(c) * b0_ * s, y0 + np.cos(c * 4 + np.pi * r) * w * 0.5, np.cos(c) * e0_ * s], -1), w * 0.95, 4, True))
    if p.get("handle"):
        h = p["handle"]; c = np.linspace(0, np.pi, 15); core = np.stack([np.cos(c) * (X + w * 0.5), H * 0.86 + np.sin(c) ** 0.75 * (h + H * 0.14), np.zeros(15)], -1); bits.append(tube(core, w * 1.6, 7)); c = np.linspace(0, np.pi, 40); mid = np.stack([np.cos(c) * (X + w * 0.5), H * 0.86 + np.sin(c) ** 0.75 * (h + H * 0.14), np.zeros(40)], -1); T = unit(np.gradient(mid, axis=0)); u = np.array([[0, 0, 1.0]]); v = np.cross(T, u)
        for k in range(2): f = c * 9 + np.pi * k; bits.append(tube(mid + (u * np.sin(f)[:, None] + v * np.cos(f)[:, None]) * w * 1.1, w * 0.8, 5))
    return join([out(np.asarray(V, float), np.asarray(F)) for V, F in bits])
def heap(p, rng):
    """Single things lying in a heap: they push each other aside, a few roll into the hollows on top, then each is let down until its own surface touches something."""
    import trimesh
    from studio import slim
    d = np.load(here / "out" / p["heap"] / "thing.npz"); V, F = slim(d["V"].astype(float), d["F"].astype(np.int64), p.get("each", 300), 5); V = V - (V.min(0) + V.max(0)) / 2; long = np.ptp(V, 0).max(); V = V / long; R = p["across"] / 2; h = p.get("high", 0.1); lo, hi = p.get("size", [0.05, 0.07])
    fat = float((abs(np.einsum("nc,nc->n", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()) / np.pi) ** (1 / 3)); mean = (lo + hi) / 2 * fat      # as thick as a ball of the same volume: stalks and roots do not keep the neighbours away
    dome = lambda x, z: h * (1 - np.clip((x * x + z * z) / R ** 2, 0, 1)); n = int(1.22 * np.pi * (R - 0.30 * mean) ** 2 / (0.866 * mean ** 2)); S = rng.uniform(lo, hi, n) * fat; r = (R - 0.5 * S) * np.sqrt(rng.uniform(size=n)); f = rng.uniform(0, 2 * np.pi, n); Q = np.stack([r * np.sin(f), r * np.cos(f)], 1)
    for _ in range(400):
        D = Q[:, None] - Q[None]; L = np.linalg.norm(D, axis=2) + np.eye(n); want = 0.475 * (S[:, None] + S[None]); push = np.clip(want - L, 0, None) * (1 - np.eye(n)); Q = Q + (D / L[..., None] * push[..., None]).sum(1) * 0.35; q = np.linalg.norm(Q, axis=1); most = R - 0.52 * S; Q *= np.minimum(1, most / np.maximum(q, 1e-9))[:, None]
    P = np.stack([Q[:, 0], dome(*Q.T), Q[:, 1]], 1); more = []
    def rests(c, w): g = np.linalg.norm(Q - c, axis=1); t = 0.47 * (S + w); q = g < t; return (P[q, 1] + np.sqrt(t[q] ** 2 - g[q] ** 2)).max() if q.any() else dome(*c)
    for i in rng.permutation(n):
        if len(more) >= n // 8 or np.linalg.norm(Q[i]) > 0.5 * R: continue
        c, w = Q[i] + rng.normal(0, 0.45 * mean, 2), rng.uniform(lo, hi) * fat; y = rests(c, w)
        for _ in range(160):
            e = c + rng.normal(0, 0.10 * mean, 2); z = rests(e, w)
            if z < y and np.linalg.norm(e) < 0.66 * R: c, y = e, z
        if all(np.hypot(*(c - m[:2])) > 0.98 * mean for m in more): more.append((c[0], c[1], y, w))
    P = np.concatenate([P, [[a, c, b] for a, b, c, _ in more]]) if more else P; S = np.concatenate([S, [m[3] for m in more]]); m_ = 28; a = np.linspace(0, 2 * np.pi, m_, endpoint=False); ring = [np.stack([np.sin(a) * R * k * 0.99, np.full(m_, h * (1 - k * k) - 0.62 * mean), np.cos(a) * R * k * 0.99], 1) for k in (1, 0.8, 0.55, 0.28)]; W = np.concatenate(ring + [[[0, h - 0.62 * mean, 0], [0, -0.9 * mean, 0]]]); i = np.arange(m_); i1 = (i + 1) % m_; G = []
    for j in range(3): G += [np.stack([j * m_ + i, j * m_ + i1, (j + 1) * m_ + i1], 1), np.stack([j * m_ + i, (j + 1) * m_ + i1, (j + 1) * m_ + i], 1)]
    G += [np.stack([3 * m_ + i, 3 * m_ + i1, np.full(m_, 4 * m_)], 1), np.stack([i1, i, np.full(m_, 4 * m_ + 1)], 1)]; bits = [out(W, np.concatenate(G))]      # what lies below, so that nobody looks through
    ax = int(np.ptp(V, 0).argmax()); stretched = np.ptp(V, 0).max() / np.median(np.ptp(V, 0)) > 1.18; down = np.array([0, -1.0, 0])
    for q, w in sorted(zip(P, S), key=lambda t: t[0][1]):
        best = None
        for _ in range(12):      # near the rim a long thing lies along it and does not stick through the basket
            t = rng.uniform(-80, 80, 2) * (1 - p.get("upright", 0)); v = V @ rot([t[0], rng.uniform(0, 360), t[1]]).T * w / fat; far = np.hypot(v[:, 0] + q[0], v[:, 2] + q[2]).max()
            if best is None or far < best[0]: best = (far, v)
            if far < R * 1.0 or not stretched: break
        far, v = best; q = q.copy()
        if far > R * 1.02: g = np.hypot(q[0], q[2]); q[[0, 2]] *= max(0, g - (far - R * 1.02)) / max(g, 1e-9)
        v = v + q; T = trimesh.Trimesh(*join(bits), process=False); I = trimesh.Trimesh(v, F, process=False); gap = []      # how far it can fall: its own points downwards, and the points under it upwards
        for mesh, pts, way in ((T, v + [0, 0.5, 0], down), (I, T.vertices[np.hypot(T.vertices[:, 0] - q[0], T.vertices[:, 2] - q[2]) < 0.6 * w / fat] - [0, 0.5, 0], -down)):
            if not len(pts): continue
            loc, ri, _ = mesh.ray.intersects_location(pts, np.tile(way, (len(pts), 1)), multiple_hits=False)
            if len(ri): gap.append(((pts[ri, 1] - 0.5) - loc[:, 1]) if way[1] < 0 else (loc[:, 1] - (pts[ri, 1] + 0.5)))
        fall = float(np.concatenate(gap).min()) if gap else 0.0
        if fall > 0: v = v - [0, fall + 0.04 * w, 0]      # only down: what already leans against its neighbours stays
        bits.append((v, F))
    top = trimesh.Trimesh(*join(bits), process=False)
    for _ in range(p.get("leaves", 0)):
        r, f = 0.8 * R * np.sqrt(rng.uniform()), rng.uniform(0, 6.28); c = np.array([r * np.sin(f), r * np.cos(f)]); v, k = leaf({"leaf": [rng.uniform(0.9, 1.15) * mean, rng.uniform(0.5, 0.65) * mean]}, rng); v = v @ rot([rng.uniform(-28, 28), rng.uniform(0, 360), rng.uniform(-28, 28)]).T; loc, ri, _ = top.ray.intersects_location([[c[0], 1, c[1]]], [[0, -1.0, 0]], multiple_hits=False)
        if len(loc): bits.append((v + [c[0], loc[0, 1] + 0.003 - np.median(v[:, 1]), c[1]], k))
    return join(bits)
def coil(p, rng):
    """A few turns of cord pulled tight round a joint."""
    r = p["coil"]; ra, rb = p.get("across", [r, r]); d = p.get("d", 0.005); n = p.get("turns", 3); ax = towards(p.get("axis", [0, 1, 0])); a = np.linspace(0, 2 * np.pi * n, int(11 * n) + 1); y = (np.linspace(0, 1, len(a)) - 0.5) * n * d * 1.04; Q = np.stack([np.cos(a) * (ra + d * 0.42), y, np.sin(a) * (rb + d * 0.42)], 1) + rng.normal(0, 0.03 * d, (len(a), 3)); return out(*tube(Q @ ax.T, d, 5))
def lash(p, rng, solids, c):
    """Cord pulled tight round things that cross at c. Every turn is the shortest way round the cut through them, so there is no air under it.
    `solids`: (points, faces, direction) of everything built so far."""
    import trimesh
    from scipy.spatial import ConvexHull
    d = p.get("d", 0.0045); c = np.asarray(c, float); near = []
    for v, f, u in solids:
        if ((v.min(0) - c) > 0.03).any() or ((c - v.max(0)) > 0.03).any(): continue
        g = np.linalg.norm(trimesh.triangles.closest_point(v[f], np.repeat(c[None], len(f), 0)) - c, axis=1).min()
        if g < p.get("reach", 0.014): near.append((g, v, f, u))
    near = sorted(near, key=lambda t: t[0])[: p.get("round", 3)]
    if not near: raise ValueError(f"nothing to tie at {np.round(c, 3).tolist()}")
    if len(near) == 3: post = max(near, key=lambda t: np.linalg.svd(t[1] - t[1].mean(0), compute_uv=False)[1] / len(t[1]) ** 0.5); pairs = [[post, t] for t in near if t is not post]      # at a corner each rail is tied to the post by itself
    else: pairs = [near]
    todo = []
    for pair in pairs:
        U = [t[3] for t in pair]; ways = [unit(U[0] + sum(k * u for k, u in zip(q, U[1:]))) for q in itertools.product((1, -1), repeat=len(U) - 1)]; ways = [n for n in ways if min(abs(n @ u) for u in U) > 0.30][: p.get("ways", 2)] or [U[0]]; todo += [(pair, n) for n in ways]      # slantwise over the crossing, one way and the other
    bits = []; turns = p.get("turns", 3)
    for w, (pair, n) in enumerate(todo):
        a = unit(np.cross(n, [0, 1.0, 0] if abs(n[1]) < 0.9 else [1.0, 0, 0])); b = np.cross(n, a); c_ = np.mean([trimesh.triangles.closest_point(v[f], np.repeat(c[None], len(f), 0))[np.linalg.norm(trimesh.triangles.closest_point(v[f], np.repeat(c[None], len(f), 0)) - c, axis=1).argmin()] for _, v, f, _ in pair], 0)
        for k in range(turns):
            h = n @ c_ + (k - (turns - 1) / 2) * d * 1.02 + rng.normal(0, 0.05 * d); cut = []
            for _, v, f, _ in pair:
                e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); s = v @ n - h; x, y = s[e[:, 0]], s[e[:, 1]]; q = x * y < 0; t = (x[q] / (x[q] - y[q]))[:, None]; cut.append(v[e[q, 0]] * (1 - t) + v[e[q, 1]] * t)
            Q = np.concatenate(cut); Q = Q[np.linalg.norm(Q - c, axis=1) < p.get("within", 0.12)]
            if len(Q) < 3: continue
            Q = np.stack([Q @ a, Q @ b], 1); H = Q[ConvexHull(Q).vertices]; e = np.roll(H, -1, 0) - H; L = np.linalg.norm(e, axis=1); m = np.stack([e[:, 1], -e[:, 0]], 1) / L[:, None]; bend = np.arccos(np.clip((m * np.roll(m, 1, 0)).sum(1), -1, 1)); O = H + unit(m + np.roll(m, 1, 0)) * d * (0.42 + 0.16 * w); keep, acc = [], 0.0
            for i in range(len(H)):      # a point wherever the cord has turned by a fifth of a right angle, and at both ends of a straight run
                acc += bend[i]
                if acc > 0.34 or L[i] > 2.2 * d or L[i - 1] > 2.2 * d: keep.append(i); acc = 0.0
            if len(keep) < 4: keep = list(range(len(H)))
            P = O[keep]; bits.append(tube(P[:, :1] * a + P[:, 1:] * b + n * h, d * rng.uniform(0.93, 1.05), 4, True))
            if w == len(todo) - 1 and k == turns - 1:      # the knot, and its two ends
                i = keep[int(rng.integers(len(keep)))]; q = O[i, 0] * a + O[i, 1] * b + n * h; o = unit((O[i, 0] - H[:, 0].mean()) * a + (O[i, 1] - H[:, 1].mean()) * b); bits.append(tube(np.array([q - n * 1.3 * d, q - n * 0.6 * d, q, q + n * 0.6 * d, q + n * 1.3 * d]) + o * 0.35 * d, np.array([0.7, 1.7, 2.1, 1.7, 0.7]) * d, 6))
                for s in (1, -1): r = rng.uniform(3.5, 6.0) * d; bits.append(tube(np.array([q, q + o * 0.6 * d + n * s * 0.4 * r, q + o * 0.5 * d + n * s * 0.75 * r - [0, 0.45 * r, 0]]), d * 0.8, 4))
    return join([out(np.asarray(v, float), np.asarray(f)) for v, f in bits])
def straw(p, rng):
    w, d = p["straw"]; bits = []
    for _ in range(int(p.get("count", 120))):
        L = p.get("long", 0.12) * rng.uniform(0.5, 1.15); a = rng.uniform(0, np.pi); u = np.array([np.cos(a), rng.normal(0, 0.10), np.sin(a)]); room = np.maximum(np.array([w, d]) / 2 - np.abs(u[[0, 2]]) * L / 2, 0); c = np.array([rng.uniform(-1, 1) * room[0], p.get("high", 0.03) * rng.uniform(0.05, 1) ** 1.5 + 0.002, rng.uniform(-1, 1) * room[1]]); bow = np.array([0, rng.normal(0, 0.03) * L, 0]); Q = np.array([c - u * L / 2, c + bow, c + u * L / 2]); Q[:, 1] = np.maximum(Q[:, 1], 0.001); bits.append(tube(Q, p.get("d", 0.0032) * rng.uniform(0.7, 1.2), 3))
    return join(bits)
def leaf(p, rng):
    L, W = p["leaf"]; n, m = 7, 4; u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(-1, 1, m), indexing="ij"); wide = W / 2 * np.sin(np.pi * np.clip(u * 0.96 + 0.02, 0, 1) ** 0.8) ** 0.8; top = np.stack([v * wide, 0.10 * L * np.sin(np.pi * u) - 0.25 * wide * (1 - np.abs(v)) + 0.02 * L * np.sin(9 * u + 4 * v), (u - 0.5) * L], -1).reshape(-1, 3); q = np.arange(n * m).reshape(n, m); a, b, c, d = q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel(); F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]); k = n * m; V = np.concatenate([top, top - [0, 0.0012, 0]]); rim = np.concatenate([q[:, 0], q[-1, 1:], q[::-1, -1][1:], q[0, ::-1][1:-1]]); r1 = np.roll(rim, -1)
    return out(V, np.concatenate([F, F[:, ::-1] + k, np.stack([rim, rim + k, r1 + k], 1), np.stack([rim, r1 + k, r1], 1)]))
MAKE = {"rod": rod, "cord": lambda p, g: rod(p, g, True), "belt": belt, "board": board, "turned": turned, "hoop": hoop, "basket": basket, "heap": heap, "leaf": leaf, "coil": coil, "straw": straw, "lash": lash}
ROUND = ("rod", "cord", "belt", "basket", "coil", "turned", "heap", "leaf", "straw", "lash")      # shaded as round, however few sides they have

# ---- Putting together ----------------------------------------------------------------------------------------------------------------------
def join(bits):
    V, F, k = [], [], 0
    for v, f in bits: V.append(v); F.append(f + k); k += len(v)
    return np.concatenate(V), np.concatenate(F)
def crease(V, F, deg=38):
    """Smooth normals inside a rounded surface, a break wherever two faces meet at more than `deg`."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); keep = np.linalg.norm(n, axis=1) > 1e-14; F, n = F[keep], n[keep]; u = unit(n); order = np.argsort(F.ravel(), kind="stable"); at = F.ravel()[order]; face = order // 3; first = np.searchsorted(at, np.arange(len(V) + 1)); N = np.zeros((len(F), 3, 3)); c = np.cos(np.radians(deg))
    big = np.diff(first).max(); pad = np.full((len(V), big), -1); pad[at, np.arange(len(at)) - first[at]] = face
    for k in range(3): q = pad[F[:, k]]; w = (np.einsum("fjc,fc->fj", u[q], u) > c) & (q >= 0); N[:, k] = unit(np.einsum("fj,fjc->fc", w.astype(float), n[q]))
    key = np.concatenate([F.reshape(-1, 1), np.round(N.reshape(-1, 3) * 400).astype(np.int64)], 1); _, i, j = np.unique(key, axis=0, return_index=True, return_inverse=True); return V[F.ravel()[i]], j.reshape(-1, 3), N.reshape(-1, 3)[i]
def shape_of(p): return [k for k in p if k in MAKE]
def build(order):
    """Points, faces, normals and, per face, the part's number and its matter."""
    V, F, N, part, of, k = [], [], [], [], [], 0; solids = []
    for i, p in sorted(enumerate(order["parts"]), key=lambda t: "lash" in t[1]):      # what is tied has to stand first
        s = shape_of(p)
        if len(s) != 1: raise ValueError(f"part {i + 1} needs exactly one of {', '.join(MAKE)}: {json.dumps(p)[:120]}")
        for c in range(int(p.get("times", 1))):
            rng = np.random.default_rng([zlib.crc32(json.dumps(p, sort_keys=True).encode()), c]); 
            if s[0] == "lash": v, f = lash(p, rng, solids, np.asarray(p["lash"], float) + np.asarray(p.get("step", [0, 0, 0]), float) * c)
            else:
                v, f = MAKE[s[0]](p, rng); v = v @ rot(p["turn"]).T if "turn" in p else v; v = v + np.asarray(p.get("at", [0, 0, 0]), float) if s[0] != "belt" else v
                if "step" in p: v = v + np.asarray(p["step"], float) * c
            if "spin" in p: o = np.asarray(p.get("about", [0, 0, 0]), float); v = (v - o) @ rot(np.asarray(p["spin"], float) * c).T + o
            both = [(v, f)]
            for ax in p.get("mirror", ""): m = np.ones(3); m["xyz".index(ax)] = -1; both += [(a * m, b[:, ::-1]) for a, b in both]
            if s[0] in ("rod", "board"): solids += [(a, b, np.linalg.svd(a - a.mean(0), full_matrices=False)[2][0]) for a, b in both]
            for v, f in both: v, f, n = crease(v, f, 50 if s[0] == "turned" else 80 if s[0] in ROUND or s[0] == "hoop" and not isinstance(p.get("d"), list) else 38); V.append(v); F.append(f + k); N.append(n); k += len(v); part += [i] * len(f); of += [p.get("of", order.get("matter", "oak"))] * len(f)
    V = np.concatenate(V); low = V[:, 1].min()
    if order.get("stands", True) and abs(low) < 0.02: V[:, 1] -= low      # a leg set at a slant dips a little below its last point
    return V, np.concatenate(F), np.concatenate(N), np.array(part), np.array(of)
def weigh(order):
    """Kilograms if every part is solid: iron counts as iron, and a full basket is full of what lies on top."""
    from matter import MATTER
    V, F, _, part, of = build(order); v = np.einsum("nc,nc->n", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) / 6; t = sum(abs(v[of == m].sum()) * MATTER[m]["weight"] for m in set(of)); heaps = [p for p in order["parts"] if "heap" in p]
    for p in order["parts"]:
        if p.get("full") and heaps: a, b = np.array(p["basket"]) / 2; t += np.pi * (a * a + a * b + b * b) / 3 * p["high"] * 0.62 * MATTER[heaps[0].get("of", "fruit")]["weight"]
    return float(t)
def look_over(order):
    """What would be wrong with it, in words that its author can use."""
    import trimesh
    bad = []
    try: V, F, N, part, of = build(order)
    except Exception as e: return [f"it cannot be built: {e}"], None
    from matter import MATTER
    bad += [f"unknown matter {m}" for m in set(of) if m not in MATTER]; lo, hi = V.min(0), V.max(0); size = hi - lo
    for ax, key in ((1, "height"), (0, "width"), (2, "depth")):
        if key in order and abs(size[ax] - order[key]) > 0.06 * order[key]: bad.append(f"its {key} is {size[ax]:.3f} m instead of {order[key]} m")
    if "longest" in order and abs(size.max() - order["longest"]) > 0.06 * order["longest"]: bad.append(f"its longest side is {size.max():.3f} m instead of {order['longest']} m")
    if order.get("stands", True) and abs(lo[1]) > 0.004: bad.append(f"its lowest point lies at y = {lo[1]:.3f} instead of 0")
    # Every piece must touch the rest: samples of its surface within a few millimetres of another piece. Nails and feathers get points of their own.
    from scipy.sparse.csgraph import connected_components; from scipy.sparse import coo_matrix; from scipy.spatial import cKDTree
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]]); q = np.unique(np.round(V, 6), axis=0, return_inverse=True)[1].ravel(); n, lab = connected_components(coo_matrix((np.ones(len(e)), (q[e[:, 0]], q[e[:, 1]])), shape=(q.max() + 1,) * 2), directed=False); lab = lab[q]; T = trimesh.Trimesh(V, F, process=False); g = np.random.default_rng(2); area = T.area_faces; pts = g.choice(len(F), 60000, p=area / area.sum()); b = g.dirichlet([1, 1, 1], 60000); P = np.einsum("nk,nkc->nc", b, V[F[pts]]); small = np.bincount(lab[F[:, 0]], area, minlength=n) < 0.004; f = np.nonzero(small[lab[F[:, 0]]])[0]; f = np.repeat(f, 3) if len(f) < 60000 else f; b2 = g.dirichlet([1, 1, 1], len(f)); P = np.concatenate([P, np.einsum("nk,nkc->nc", b2, V[F[f]])]); pts = np.concatenate([pts, f]); who = lab[F[pts, 0]]; pairs = cKDTree(P).query_pairs(0.0045, output_type="ndarray"); pairs = pairs[who[pairs[:, 0]] != who[pairs[:, 1]]]; m, isl = connected_components(coo_matrix((np.ones(len(pairs)), (who[pairs[:, 0]], who[pairs[:, 1]])), shape=(n, n)), directed=False)
    if m > 1:
        main = np.bincount(isl[lab]).argmax(); island = isl[lab[F[:, 0]]]; loose = [i for i in sorted(set(part[island != main].tolist())) if not {"heap", "straw"} & set(order["parts"][i]) or not (island[part == i] == main).any()]      # an apple on top may lie a hair above the others
        fixed = np.isin(isl[who], [main]); tree = cKDTree(P[fixed])
        for i in loose[:6]: q = P[part[pts] == i]; d, j = tree.query(q); k = int(d.argmin()); gap = (P[fixed][j[k]] - q[k]) * 1000; bad.append(f"part {i + 1} {json.dumps(order['parts'][i])[:90]} touches nothing: the nearest other part is {d[k] * 1000:.0f} mm away, at ({gap[0]:+.0f}, {gap[1]:+.0f}, {gap[2]:+.0f}) mm from it")
    if len(F) > 60000: bad.append(f"{len(F)} triangles are too many")
    solids = {}      # cords that cut through wood
    for i, q in enumerate(order["parts"]):
        if shape_of(q)[0] not in ("belt", "cord"): continue
        mine = V[np.unique(F[part == i])]; mine = mine[:: max(1, len(mine) // 400)]
        for j in set(part.tolist()) - {i}:
            if shape_of(order["parts"][j])[0] not in (("board",) if "belt" in q else ("board", "turned")): continue
            if j not in solids: f = F[part == j]; u, k = np.unique(f, return_inverse=True); w = np.unique(np.round(V[u], 6), axis=0, return_inverse=True); solids[j] = trimesh.Trimesh(w[0], w[1].ravel()[k.reshape(-1, 3)], process=False)
            near = (mine > solids[j].vertices.min(0)).all(1) & (mine < solids[j].vertices.max(0)).all(1)
            if near.sum() < 3: continue
            _, ray = solids[j].ray.intersects_id(mine[near], np.tile([0.0123, 1.0, 0.0077], (near.sum(), 1)), multiple_hits=True); inside = np.bincount(ray, minlength=near.sum()) % 2 == 1
            if inside.mean() * near.mean() > 0.02 and inside.sum() >= 4: c = mine[near][inside].mean(0); bad.append(f"part {i + 1} (a cord) runs through part {j + 1} {json.dumps(order['parts'][j])[:70]} near ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}); it has to pass beside it")
    return bad, dict(size=[round(float(s), 3) for s in size], triangles=len(F), pieces=n)
def free_ends(order):
    """Ends of rods that touch nothing. Handles and feet may, perches may not: a question to the author, not a fault."""
    from scipy.spatial import cKDTree
    V, F, _, part, _ = build(order); told = []; g = np.random.default_rng(3); T = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); area = np.linalg.norm(T, axis=1); pick = g.choice(len(F), 80000, p=area / area.sum()); P = np.einsum("nk,nkc->nc", g.dirichlet([1, 1, 1], len(pick)), V[F[pick]]); who = part[pick]
    for i, p in enumerate(order["parts"]):
        if "rod" not in p or int(p.get("times", 1)) > 1 and "spin" in p: continue
        d = p.get("d", 0.01); tree = cKDTree(P[who != i])
        for e, name in ((p["rod"][0], "first"), (p["rod"][-1], "last")):
            e = np.asarray(e, float); e = e @ rot(p["turn"]).T if "turn" in p else e; e = e + np.asarray(p.get("at", [0, 0, 0]), float); r = (max(d) if isinstance(d, list) else d) / 2
            if e[1] > 0.03 and tree.query(e)[0] > r + 0.010: told.append(f"the {name} end of part {i + 1}, at ({e[0]:.2f}, {e[1]:.2f}, {e[2]:.2f}), touches nothing")
    return told
if __name__ == "__main__":
    import studio
    name = sys.argv[1]; o = json.loads((here / "orders" / f"{name}.json").read_text(encoding="utf-8")); bad, facts = look_over(o); print(name, facts, "\n  " + "\n  ".join(bad) if bad else "nothing stands out"); V, F, N, _, _ = build(o); studio.sheet(V, F, sys.argv[2] if len(sys.argv) > 2 else here / "out" / f"kit_{name}.png", size=640)

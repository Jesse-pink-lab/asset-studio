"""What all parts of a villager share: his measurements, pieces of mesh, ribbons, noise and colours. Everything here is in metres, feet at the origin, facing +Z, his left is +X."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
here = Path(__file__).resolve().parent; art = here.parent; root = art.parent
for q in (art / "motion", art): sys.path.insert(0, str(q)) if str(q) not in sys.path else None
from rig import NAMES
NEW = [("eyeL", "head"), ("eyeR", "head"), ("strap1", "hips"), ("strap2", "strap1"), ("pouch", "hips")]      # bones added at the end of the list, as in assets/models/hero/farmer3.md
BONES = NAMES + ["propA", "propB"] + [n for n, _ in NEW]; AT = {n: i for i, n in enumerate(BONES)}
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def ease(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def noise(P, size, seed=0, waves=28):
    """Soft unevenness without a grid or a seam, about -2 to 2, for points of any dimension. size: how far apart hills are, metres."""
    P = np.asarray(P, float); g = np.random.default_rng(seed); k = unit(g.normal(size=(waves, P.shape[-1]))) * (2 * np.pi / size * g.uniform(.6, 1.5, waves))[:, None]; return np.cos(P @ k.T + g.uniform(0, 2 * np.pi, waves)).sum(-1) * np.sqrt(2 / waves)
def normals(V, F, weld=False):
    """Smooth normals. weld: points at one place count as one, so that a seam in the picture is no edge in the light."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if weld: at = np.unique(np.round(V * 20000).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    else: at = np.arange(len(V))
    N = np.stack([np.bincount(at[F].ravel(), np.repeat(n[:, k], 3), at.max() + 1) for k in range(3)], 1); return unit(N)[at]
def quads(rows, cols, close_r=False, close_c=False):
    """Triangles of a grid whose points lie row by row."""
    r, c = np.meshgrid(np.arange(rows - (not close_r)), np.arange(cols - (not close_c)), indexing="ij"); r, c = r.ravel(), c.ravel(); a, b = r * cols + c, r * cols + (c + 1) % cols; d, e = ((r + 1) % rows) * cols + c, ((r + 1) % rows) * cols + (c + 1) % cols; return np.concatenate([np.stack([a, b, e], 1), np.stack([a, e, d], 1)])
def outward(V, F, mid):
    """Turns all faces the same way if they look towards `mid`(points) on the whole."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); m = np.asarray(mid, float); m = m[F].mean(1) if m.ndim > 1 else m; return F if (n * (V[F].mean(1) - m)).sum() > 0 else F[:, ::-1]
def piece(name, material, V, F, uv, c, bone, N=None, uv1=None):
    """One mesh. c: linear colour that is multiplied in, [n, 3] or [n, 4] or one colour. bone: a name (rigid), or weights [n, len(BONES)]."""
    V = np.asarray(V, float); n = len(V); c = np.broadcast_to(np.asarray(c, float), (n, np.shape(c)[-1])); c = np.c_[c, np.ones(n)] if c.shape[1] == 3 else c
    if isinstance(bone, str): J = np.zeros((n, 4), int); J[:, 0] = AT[bone]; W = np.zeros((n, 4), int); W[:, 0] = 255
    else: o = np.argsort(-bone, 1)[:, :4]; w = np.take_along_axis(bone, o, 1); w = w / w.sum(1, keepdims=True); W = np.floor(w * 255 + .5).astype(int); W[:, 0] += 255 - W.sum(1); J = np.where(W > 0, o, 0)
    p = dict(name=name, material=material, V=V, F=np.asarray(F, int), N=normals(V, np.asarray(F, int)) if N is None else N, uv=np.asarray(uv, float), c=np.clip(c, 0, 1), J=J, W=W)
    if uv1 is not None: p["uv1"] = np.asarray(uv1, float)
    return p
def join(*ps):
    """Pieces of one material become one mesh."""
    out = dict(ps[0]); at = 0; F = []
    for p in ps: F.append(p["F"] + at); at += len(p["V"])
    for k in ("V", "N", "uv", "c", "J", "W") + (("uv1",) if all("uv1" in p for p in ps) else ()): out[k] = np.concatenate([p[k] for p in ps])
    out["F"] = np.concatenate(F); return out
def frames(P, up, closed=False):
    """Along a line of points: its direction, the way across, and up."""
    d = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0); t = unit(d); side = unit(np.cross(np.broadcast_to(up, P.shape), t)); return t, side, np.cross(t, side)
def ribbon(P, side, up, wide, thick, tile, closed=False, edge=.35, n=3, v0=0.0, u0=0.0):
    """A strip of cloth or leather with thickness: along P, `wide` across `side`, `thick` along `up` (each one number or one per point). Its edges are rounded. Returns V, F, uv, and for every
    point where it lies across (-1 to 1) and on which face (1 top, -1 bottom, 0 edge). tile: metres of one repeat of the picture."""
    a = np.linspace(-1, 1, 2 * n + 1) * (1 - 1e-9); h = 1 - np.clip((np.abs(a) - (1 - edge)) / edge, 0, 1) ** 2; ring = [(x, y) for x, y in zip(a, np.sqrt(h))] + [(x, -y) for x, y in zip(a[::-1][1:-1], np.sqrt(h)[::-1][1:-1])]; ring = np.array(ring); m, k = len(P), len(ring); wide, thick = np.broadcast_to(wide, m), np.broadcast_to(thick, m)
    V = P[:, None] + side[:, None] * (ring[None, :, 0:1] * wide[:, None, None] / 2) + up[:, None] * (ring[None, :, 1:2] * thick[:, None, None] / 2); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if closed: V = np.concatenate([V, V[:1]]); s = np.r_[s, s[-1] + np.linalg.norm(P[0] - P[-1])]; m += 1; wide = np.r_[wide, wide[:1]]
    uv = np.stack([np.repeat(s, k) / tile + u0, (ring[None, :, 0] * wide[:, None] / 2 / tile + v0).ravel()], 1); F = quads(m, k, close_c=True); V = V.reshape(-1, 3); F = outward(V, F, np.repeat(np.concatenate([P, P[:1]]) if closed else P, k, 0))
    return V, F, uv, np.tile(ring[:, 0], m), np.tile(np.sign(np.round(ring[:, 1], 3)), m)
def clip(name, job):
    """A recorded movement; those made only for looking at him (stand.py) come first."""
    f = art / f"build/clips_hero/{name}@{job}.npz"; return np.load(f if f.exists() else art / f"build/clips/{name}@{job}.npz")
def older(name):
    """A tool from art/ that has the same name as one here."""
    import importlib.util as u
    if "art_" + name not in sys.modules: m = u.spec_from_file_location("art_" + name, art / f"{name}.py"); sys.modules["art_" + name] = u.module_from_spec(m); m.loader.exec_module(sys.modules["art_" + name])
    return sys.modules["art_" + name]
class Who:
    """A villager as he was fitted: body, head, joints."""
    def __init__(s, name):
        s.name = name; s.d = d = dict(np.load(art / "build" / f"{name}_mesh.npz")); s.S = float(d["scale"]); s.keys = [str(k) for k in d["wear_keys"]]; s.J = {n: q * s.S for n, q in zip([str(k) for k in d["names"]], d["joints"])}
        s.skin = d["skin_V"] * s.S; s.tree = cKDTree(s.skin)
        from body import GH; from cast import face_of
        s.face = face_of(name)
        H = np.load(art / "build" / f"{name}_body.npz")["head"] * s.S; s.head, s.GH = H, GH; e = H[GH["ears"]]; s.ear_top, s.ear = float(e[:, 1].max()), H[GH["ears"] & (H[:, 0] > 0)].mean(0); s.brow = H[GH["middle_brow_region"]].mean(0)
    def old(s, key): m = s.d["wear_pid"] == s.keys.index(key); return s.d["wear_V"][m] * s.S
    def ring(s, y, y1=None, grow=0.0, least=0.0):
        """Half widths and middle of the head or trunk between two heights, arms left out: (ax, az, cx, cz)."""
        q = s.skin; y1 = y + .012 if y1 is None else y1; q = q[(q[:, 1] > y) & (q[:, 1] < y1) & (np.abs(q[:, 0]) < .24)]; return np.ptp(q[:, 0]) / 2 + grow, np.ptp(q[:, 2]) / 2 + grow, (q[:, 0].max() + q[:, 0].min()) / 2, (q[:, 2].max() + q[:, 2].min()) / 2
